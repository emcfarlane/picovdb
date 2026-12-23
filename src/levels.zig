//! Coarser levels of a grid, each with half the resolution of the one before.
//! Sample i of a level lies on sample 2i of the finer one.
//!
//! Each region of a level is made from the finer grid alone, so they can be
//! made side by side. Values that need others around them have a margin of
//! leaves for that, and come out as if all of the level was there.

const std = @import("std");
const testing = std.testing;
const Allocator = std.mem.Allocator;
const picovdb = @import("picovdb.zig");
const color = @import("color.zig");
const codecs = @import("codec.zig");
const areas = @import("area.zig");
const jobs_file = @import("jobs.zig");
const LeafMap = @import("leaf_map.zig").LeafMap;
const Jobs = jobs_file.Jobs;
const Area = areas.Area;
const Block = areas.Block;
const Eight = areas.Eight;
const Planes = codecs.Planes;
const Codec = codecs.Codec;
const Error = picovdb.Builder.Error;
const lesser = picovdb.lesser;
const greater = picovdb.greater;

/// A grid that is at most this many voxels across gets no coarser level.
pub const SMALLEST = 128;

/// Adds coarser levels to every grid of a file that has none, until they are
/// small or there are max_levels of them. Jobs that run side by side allocate
/// too, so `gpa` has to allow that. After an error the file is as it was.
pub fn addLevels(gpa: Allocator, jobs: Jobs, file: *picovdb.File, max_levels: u32) Error!void {
    return addLevelsAbove(gpa, jobs, file, max_levels, SMALLEST);
}

fn addLevelsAbove(gpa: Allocator, jobs: Jobs, file: *picovdb.File, max_levels: u32, smallest: i64) Error!void {
    const before = file.*; // for the sizes of its arrays
    errdefer takeBack(gpa, file, &before);
    // The next level of every grid, then the one after that, as in a file
    // that was read.
    var first: usize = 0;
    for (0..max_levels) |_| {
        const end = file.grids.items.len;
        if (first == end) break;
        for (first..end) |i| {
            const fine = file.grids.items[i]; // a copy, as the array grows
            if (fine.coarser != picovdb.NONE or across(&fine) <= smallest) continue;
            const next = std.math.cast(u32, file.grids.items.len) orelse return error.GridTooLarge;
            try file.grids.ensureUnusedCapacity(gpa, 1);
            file.grids.appendAssumeCapacity(try coarsen(gpa, jobs, file, &fine, i) orelse continue);
            file.grids.items[i].coarser = next;
        }
        first = end;
    }
}

/// Removes what was added to a file since.
fn takeBack(gpa: Allocator, file: *picovdb.File, before: *const picovdb.File) void {
    while (file.channels.items.len > before.channels.items.len) {
        var channel = file.channels.pop().?;
        channel.deinit(gpa);
    }
    inline for (.{ "grids", "roots", "uppers", "lowers", "leaves", "values" }) |array| {
        @field(file, array).shrinkRetainingCapacity(@field(before, array).items.len);
    }
    for (file.grids.items) |*grid| {
        if (grid.coarser != picovdb.NONE and grid.coarser >= file.grids.items.len) grid.coarser = picovdb.NONE;
    }
}

/// The longest side of a grid, in voxels.
fn across(grid: *const picovdb.Grid) i64 {
    var longest: i64 = 0;
    for (grid.bounds_min, grid.bounds_max) |min, max| longest = @max(longest, @as(i64, max) - min + 1);
    return longest;
}

/// Adds the nodes and values of a grid at half the resolution. Returns null
/// if nothing would be left of it, or if the narrow band is too narrow.
fn coarsen(gpa: Allocator, jobs: Jobs, file: *picovdb.File, fine: *const picovdb.Grid, index: usize) Error!?picovdb.Grid {
    const values: picovdb.Values = .of(fine);
    const is_distance = values.kind == .distance;
    // Two samples with the surface between them must both be in the band.
    if (is_distance and @min(fine.outside, -fine.inside) <= 2) return null;

    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var channels: std.ArrayList(picovdb.Channel) = .empty;
    for (file.channels.items) |channel| if (channel.grid == index) try channels.append(arena, channel);

    const reach: Reach = if (is_distance) .of(@max(fine.outside, -fine.inside)) else .{ .voxels = 1, .passes = 0 };
    const origins = try regionsOf(arena, file, fine, reach.voxels);
    const parts = try arena.alloc(Part, origins.len);
    for (parts, origins) |*part, origin| part.* = .{ .origin = origin, .channels = try arena.alloc(std.ArrayList(u8), channels.items.len) };
    for (parts) |*part| @memset(part.channels, .empty);
    defer for (parts) |*part| part.deinit(gpa);
    const lanes = try arena.alloc(Lane, jobs.count);
    @memset(lanes, .{ .fine = .init(file, fine) });
    defer for (lanes) |*lane| lane.area.deinit(gpa);
    jobs.each(parts.len, 1, Maker{ .gpa = gpa, .file = file, .fine = fine, .channels = channels.items, .reach = reach, .parts = parts, .lanes = lanes });

    var box: picovdb.Box = .empty;
    // Without an inside every part was thinner than a voxel.
    var any_inside = !is_distance;
    for (parts) |*part| {
        if (part.failed) return error.OutOfMemory;
        box.add(part.box.min, part.box.max);
        any_inside = any_inside or part.any_inside;
    }
    if (box.min[0] > box.max[0] or !any_inside) return null;

    var builder: picovdb.Builder = try .init(gpa, file, values, box.min, box.max);
    builder.grid.value_scale = fine.value_scale; // not rounded again
    const first_value = try builder.nextValue();
    var next: usize = 0;
    while (next < parts.len) {
        const upper = upperOf(parts[next].origin);
        var end = next;
        while (end < parts.len and std.mem.eql(i32, &upperOf(parts[end].origin), &upper)) end += 1;
        try addUpper(&builder, lanes[0].fine, upper, parts[next..end]);
        next = end;
    }
    if (fine.colors != picovdb.NONE) {
        var colors = try builder.paint();
        for (parts) |*part| {
            @memcpy(colors[0..part.colors.items.len], part.colors.items);
            colors = colors[part.colors.items.len..];
        }
    }
    for (channels.items, 0..) |*from, i| {
        var channel = try from.like(gpa, file.grids.items.len, first_value);
        errdefer channel.deinit(gpa);
        for (parts) |*part| try channel.data.appendSlice(gpa, part.channels[i].items);
        try file.channels.append(gpa, channel);
    }
    return builder.grid;
}

/// How far the band of a level goes on from the samples, which only fill half
/// of it.
const Reach = struct {
    /// The furthest that a voxel in the band is from a sample, along an axis.
    voxels: i32,
    /// How often each value is worked out from those around it.
    passes: i32,

    fn of(half_width: f32) Reach {
        // Half the band, and a voxel at both ends may be off by half its diagonal.
        const furthest = half_width / 2 + @sqrt(3.0);
        // A pass goes one step along an axis. The way to the furthest voxel has
        // no more steps than this.
        return .{ .voxels = @intFromFloat(furthest), .passes = @intFromFloat(@ceil(furthest * @sqrt(3.0))) };
    }

    /// The voxels around a region that its values can come from, in whole leaves.
    fn margin(self: Reach) i32 {
        return (self.passes + 7) & ~@as(i32, 7);
    }
};

/// The regions of a level that may have values, depth first.
fn regionsOf(arena: Allocator, file: *const picovdb.File, fine: *const picovdb.Grid, reach: i32) Error![]const [3]i32 {
    var regions: std.AutoArrayHashMapUnmanaged([3]i32, void) = .empty;
    for (file.roots.items[fine.upper_start..][0..fine.upper_count], file.uppers.items[fine.upper_start..][0..fine.upper_count]) |root, *upper| {
        const origin = picovdb.keyToCoord(root.key);
        // So that no place of a voxel overflows.
        for (origin) |v| if (v < -1 << 30 or v >= 1 << 30) return error.GridTooLarge;
        for (&upper.words, 0..) |word, w| {
            var bits = word.value; // children and constant values
            while (bits != 0) : (bits &= bits - 1) {
                const at = half(picovdb.slotOrigin(origin, @intCast(w * 32 + @ctz(bits)), 7, 5));
                var near = nodesOf(.{ at[0] - reach, at[1] - reach, at[2] - reach }, .{ at[0] + 63 + reach, at[1] + 63 + reach, at[2] + 63 + reach }, 7);
                while (near.next()) |region| try regions.put(arena, region, {});
            }
        }
    }
    std.mem.sort([3]i32, regions.keys(), {}, struct {
        fn isBefore(_: void, a: [3]i32, b: [3]i32) bool {
            return switch (std.mem.order(i32, &upperOf(a), &upperOf(b))) {
                .lt => true,
                .gt => false,
                .eq => std.mem.order(i32, &a, &b) == .lt,
            };
        }
    }.isBefore);
    return regions.keys();
}

fn upperOf(ijk: [3]i32) [3]i32 {
    return .{ ijk[0] & ~@as(i32, 4095), ijk[1] & ~@as(i32, 4095), ijk[2] & ~@as(i32, 4095) };
}

/// The nodes of 2^bits voxels per axis that hold a box of voxels.
fn nodesOf(min: [3]i32, max: [3]i32, comptime bits: u5) picovdb.Walk {
    const mask = ~@as(i32, (1 << bits) - 1);
    return .init(.{ min[0] & mask, min[1] & mask, min[2] & mask }, .{ max[0] & mask, max[1] & mask, max[2] & mask }, null, 0, 1 << bits);
}

fn half(ijk: [3]i32) [3]i32 {
    return .{ ijk[0] >> 1, ijk[1] >> 1, ijk[2] >> 1 };
}

fn twice(ijk: [3]i32) [3]i32 {
    return .{ ijk[0] * 2, ijk[1] * 2, ijk[2] * 2 };
}

/// If a voxel of the level is inside, going by the finer grid.
fn isInside(fine: *picovdb.Accessor, ijk: [3]i32) bool {
    return fine.getValue(twice(ijk)) < 0;
}

/// Adds an upper node of a level with its regions.
fn addUpper(builder: *picovdb.Builder, from: picovdb.Accessor, origin: [3]i32, parts: []const Part) Error!void {
    var fine = from;
    // Appending to the file moves its arrays.
    var children: picovdb.UpperMask = .empty;
    var state: picovdb.UpperMask = .empty;
    for (parts) |*part| {
        if (!part.isEmpty()) children.set(picovdb.upperCoordToOffset(part.origin));
    }
    if (children.count() == 0) return;
    state = children;
    // It covers eight nodes of the finer grid. Without one all is outside.
    for (0..8) |octant| {
        const corner = picovdb.slotOrigin(origin, @intCast(octant), 11, 1);
        _ = fine.get(twice(corner));
        if (fine.upper == picovdb.NONE) continue;
        for (0..16 * 16 * 16) |n| {
            const child = picovdb.slotOrigin(corner, @intCast(n), 7, 4);
            if (isInside(&fine, .{ child[0] + 64, child[1] + 64, child[2] + 64 })) state.set(picovdb.upperCoordToOffset(child));
        }
    }
    try builder.upper(origin, &state.masks, &children.masks);
    const file = builder.file;
    for (parts) |*part| {
        if (part.isEmpty()) continue;
        const lower: u32 = @intCast(file.lowers.items.len);
        try builder.lower(picovdb.upperCoordToOffset(part.origin), &part.state, &part.value);
        const first_value = try builder.nextValue();
        for (try file.leaves.addManyAsSlice(builder.gpa, part.leaves.items.len), part.leaves.items) |*leaf, own| {
            leaf.* = own;
            leaf.lower = lower;
            leaf.value_base += first_value;
            leaf.surface_base += builder.surface;
        }
        try file.values.appendSlice(builder.gpa, part.values.items);
        builder.surface = std.math.add(u32, builder.surface, part.surface) catch return error.GridTooLarge;
    }
}

/// What a level has in one region.
const Part = struct {
    origin: [3]i32,
    state: [128]u32 = @splat(0),
    value: [128]u32 = @splat(0),
    /// Their indices count from the start of the part.
    leaves: std.ArrayList(picovdb.Leaf) = .empty,
    values: std.ArrayList(u8) = .empty,
    surface: u32 = 0,
    colors: std.ArrayList(picovdb.Color) = .empty,
    channels: []std.ArrayList(u8),
    box: picovdb.Box = .empty,
    any_inside: bool = false,
    failed: bool = false,

    fn deinit(self: *Part, gpa: Allocator) void {
        self.leaves.deinit(gpa);
        self.values.deinit(gpa);
        self.colors.deinit(gpa);
        for (self.channels) |*channel| channel.deinit(gpa);
    }

    fn isEmpty(self: *const Part) bool {
        return self.values.items.len == 0;
    }
};

/// What a job keeps from region to region.
const Lane = struct {
    fine: picovdb.Accessor,
    /// The leaves of the region, and those around it that its values come from.
    /// `rest` is 1 for voxels with a value of their own, and else 0.
    area: Area = .{},
};

/// Makes regions of a level.
const Maker = struct {
    gpa: Allocator,
    file: *const picovdb.File,
    fine: *const picovdb.Grid,
    channels: []const picovdb.Channel,
    reach: Reach,
    parts: []Part,
    lanes: []Lane,

    pub fn run(self: Maker, lane: usize, first: usize, end: usize) void {
        for (self.parts[first..end]) |*part| self.make(&self.lanes[lane], part) catch {
            part.failed = true;
        };
    }

    fn make(self: *const Maker, lane: *Lane, part: *Part) Allocator.Error!void {
        const format: picovdb.Format = @fromBackingInt(@intCast(self.fine.format));
        const kind: picovdb.Kind = @fromBackingInt(@intCast(self.fine.kind));
        lane.area.clearRetainingCapacity();
        switch (format) {
            _ => unreachable,
            inline else => |f| if (kind == .distance) try self.makeDistances(f, lane, part) else try self.makeDensities(f, lane, part),
        }
        try self.carry(lane, part);
    }

    fn makeDistances(self: *const Maker, comptime f: picovdb.Format, lane: *Lane, part: *Part) Allocator.Error!void {
        const area = &lane.area;
        const codec: Codec(f) = .init(self.fine);
        const limit = @max(codec.outside, -codec.inside);
        try self.findLeaves(lane, part.origin);
        if (area.leaves.items.len == 0) return;
        try area.reserve(self.gpa);
        for (area.leaves.items, area.values.items, area.rest.items) |*place, *values, *is_sample| {
            takeSamples(f, &codec, &lane.fine, place.leaf, limit, values, is_sample);
            place.around = area.around(place);
            for (&place.around, 0..) |*block, n| {
                if (block.* != Area.NOTHING) continue;
                const leaf = Area.nextTo(place.leaf, n);
                block.* = if (isInside(&lane.fine, .{ leaf[0] + 4, leaf[1] + 4, leaf[2] + 4 })) Area.INSIDE else Area.OUTSIDE;
            }
        }
        try self.widen(area, limit);

        const planes = try self.gpa.alloc(Planes, area.leaves.items.len);
        defer self.gpa.free(planes);
        for (planes, area.values.items, 0..) |*to, *values, block| to.* = codec.pack(values, values, storedIn(f, area, block)).planes;
        try self.emit(f, lane, part, planes, true);
    }

    /// Lists the leaves that may have values in the band.
    fn findLeaves(self: *const Maker, lane: *Lane, origin: [3]i32) Allocator.Error!void {
        const margin = self.reach.margin();
        const first: [3]i32 = .{ origin[0] - margin, origin[1] - margin, origin[2] - margin };
        const last: [3]i32 = .{ origin[0] + 127 + margin, origin[1] + 127 + margin, origin[2] + 127 + margin };
        const Add = struct {
            gpa: Allocator,
            area: *Area,
            first: [3]i32,
            last: [3]i32,
            reach: i32,

            pub fn visit(own: @This(), leaf: FineLeaf) Allocator.Error!void {
                var samples: [8]u64 = leaf.active;
                for (&samples, 0..) |*plane, x| plane.* &= if (x & 1 == 0) 0x0055_0055_0055_0055 else 0;
                var box: picovdb.Box = .empty;
                box.addVoxels(leaf.origin, &samples);
                if (box.min[0] > box.max[0]) return;
                var low = half(box.min);
                var high = half(box.max);
                for (&low, &high, own.first, own.last) |*from, *to, min, max| {
                    from.* = @max(from.* - own.reach, min);
                    to.* = @min(to.* + own.reach, max);
                    if (from.* > to.*) return;
                }
                var leaves = nodesOf(low, high, 3);
                while (leaves.next()) |at| {
                    if (own.area.blockAt(at) == Area.NOTHING) try own.area.add(own.gpa, at, true);
                }
            }
        };
        // Samples from further out have no part in the region.
        try self.eachFineLeaf(lane, first, last, Add{ .gpa = self.gpa, .area = &lane.area, .first = first, .last = last, .reach = self.reach.voxels });
    }

    const FineLeaf = struct {
        origin: [3]i32,
        /// Null if all of it has the value with this index.
        leaf: ?*const picovdb.Leaf,
        value: u32,
        active: [8]u64,
    };

    /// Calls `visitor.visit` for each leaf of the finer grid that has values near
    /// a box of the level. A constant slot with a value counts as leaves.
    fn eachFineLeaf(self: *const Maker, lane: *Lane, first: [3]i32, last: [3]i32, visitor: anytype) Allocator.Error!void {
        // A value of a level has some from the voxels around it.
        const low = [3]i32{ first[0] * 2 - 1, first[1] * 2 - 1, first[2] * 2 - 1 };
        const high = [3]i32{ last[0] * 2 + 1, last[1] * 2 + 1, last[2] * 2 + 1 };
        var regions = nodesOf(low, high, 7);
        while (regions.next()) |region| {
            const tile = lane.fine.get(region);
            if (lane.fine.lower == picovdb.NONE) {
                if (tile.index < 2) continue;
                for (0..picovdb.LowerMask.bit_length) |slot| {
                    const origin = picovdb.slotOrigin(region, @intCast(slot), 3, 4);
                    if (isNear(origin, low, high)) try visitor.visit(.{ .origin = origin, .leaf = null, .value = tile.index, .active = @splat(~@as(u64, 0)) });
                }
                continue;
            }
            const lower = &self.file.lowers.items[lane.fine.lower];
            var next_leaf = lower.leaf_base;
            var next_value = lower.tile_base;
            for (&lower.words, 0..) |word, w| {
                var bits = word.value;
                while (bits != 0) : (bits &= bits - 1) {
                    const origin = picovdb.slotOrigin(region, @intCast(w * 32 + @ctz(bits)), 3, 4);
                    const is_child = word.state & bits & -%bits != 0;
                    defer if (is_child) {
                        next_leaf += 1;
                    } else {
                        next_value += 1;
                    };
                    if (!isNear(origin, low, high)) continue;
                    const leaf = &self.file.leaves.items[next_leaf];
                    try visitor.visit(if (is_child)
                        .{ .origin = origin, .leaf = leaf, .value = 0, .active = codecs.storedOf(leaf) }
                    else
                        .{ .origin = origin, .leaf = null, .value = next_value, .active = @splat(~@as(u64, 0)) });
                }
            }
        }
    }

    fn isNear(leaf: [3]i32, low: [3]i32, high: [3]i32) bool {
        for (leaf, low, high) |v, min, max| if (v + 7 < min or v > max) return false;
        return true;
    }

    /// Works out the distances from half the limit up to it, going outward from
    /// the samples: each pass goes one voxel further.
    fn widen(self: *const Maker, area: *Area, limit: f32) Allocator.Error!void {
        const has_changed = try self.gpa.alloc(bool, area.leaves.items.len);
        defer self.gpa.free(has_changed);
        try area.listWork(self.gpa);
        for (0..@intCast(self.reach.passes)) |_| {
            area.pass(.{}, limit, -limit, Outward{ .limit = limit });
            // The next pass does nothing to a leaf without a change in or next to it.
            @memset(has_changed, false);
            for (area.work.items) |block| has_changed[block] = !std.mem.eql(u8, std.mem.asBytes(&area.values.items[block]), std.mem.asBytes(&area.next.items[block]));
            area.work.clearRetainingCapacity();
            for (area.leaves.items, 0..) |*place, block| {
                for ([_]usize{ 13, 4, 10, 12, 14, 16, 22 }) |n| {
                    const near = place.around[n];
                    if (near >= Area.INSIDE or !has_changed[near]) continue;
                    area.work.appendAssumeCapacity(@intCast(block));
                    break;
                }
            }
            if (area.work.items.len == 0) break;
        }
    }

    /// Writes the nodes and values of the region from the planes of the leaves,
    /// whose values are in storedIn.
    fn emit(self: *const Maker, comptime f: picovdb.Format, lane: *Lane, part: *Part, planes: []const Planes, has_surface: bool) Allocator.Error!void {
        const gpa = self.gpa;
        const area = &lane.area;
        const blocks = &area.blocks.items[area.regions.getIndex(part.origin) orelse return];
        var count: usize = 0;
        var leaves: usize = 0;
        for (blocks, 0..) |block, slot| {
            const bit = @as(u32, 1) << @intCast(slot & 31);
            const at = picovdb.slotOrigin(part.origin, @intCast(slot), 3, 4);
            const own = if (block == Area.NOTHING) null else &planes[block];
            if (own) |leaf| {
                part.any_inside = part.any_inside or !std.mem.allEqual(u64, &leaf.negative, 0);
                const stored = countOf(leaf);
                if (stored > 0) {
                    part.value[slot >> 5] |= bit;
                    part.box.addVoxels(at, &leaf.stored);
                    if (isConstant(f, storedIn(f, area, block), stored)) {
                        // A leaf with the same value everywhere is a constant slot.
                        count += 1;
                    } else {
                        part.state[slot >> 5] |= bit;
                        count += stored;
                        leaves += 1;
                    }
                    continue;
                }
            }
            if (isInside(&lane.fine, .{ at[0] + 4, at[1] + 4, at[2] + 4 })) part.state[slot >> 5] |= bit;
        }
        if (count == 0) return;
        try part.values.ensureTotalCapacityPrecise(gpa, count * @sizeOf(picovdb.Stored(f)));
        try part.leaves.ensureTotalCapacityPrecise(gpa, leaves);
        for (part.state, part.value, 0..) |state, value, w| {
            var bits = value & ~state;
            while (bits != 0) : (bits &= bits - 1) part.values.appendSliceAssumeCapacity(std.mem.asBytes(&storedIn(f, area, blocks[w * 32 + @ctz(bits)])[0]));
        }
        var next_value: u32 = @intCast(part.values.items.len / @sizeOf(picovdb.Stored(f)));
        for (part.state, part.value, 0..) |state, value, w| {
            var bits = value & state;
            while (bits != 0) : (bits &= bits - 1) {
                const slot: u32 = @intCast(w * 32 + @ctz(bits));
                const block = blocks[slot];
                const surface: [8]u64 = if (has_surface) surfaceOf(area, planes, block) else @splat(0);
                const words, const counts = planes[block].words(&surface);
                part.leaves.appendAssumeCapacity(.{ .surface_base = part.surface, .lower = 0, .value_base = next_value, .slot = slot, .words = words });
                part.values.appendSliceAssumeCapacity(std.mem.sliceAsBytes(storedIn(f, area, block)[0..counts.values]));
                part.surface += counts.children;
                next_value += counts.values;
            }
        }
    }

    /// Adds what fog there is in the region: the mean of each voxel and its
    /// neighbors, which count half as much per axis. This keeps the total.
    fn makeDensities(self: *const Maker, comptime f: picovdb.Format, lane: *Lane, part: *Part) Allocator.Error!void {
        const area = &lane.area;
        const codec: Codec(f) = .init(self.fine);
        const last: [3]i32 = .{ part.origin[0] + 127, part.origin[1] + 127, part.origin[2] + 127 };
        try self.eachFineLeaf(lane, part.origin, last, Spread(f){ .gpa = self.gpa, .file = self.file, .fine = self.fine, .codec = codec, .area = area, .region = part.origin });

        const planes = try self.gpa.alloc(Planes, area.leaves.items.len);
        defer self.gpa.free(planes);
        try area.next.resize(self.gpa, area.leaves.items.len);
        for (planes, area.values.items, area.rest.items, 0..) |*to, *values, *has_value, block| {
            const stored = storedIn(f, area, block);
            var count: usize = 0;
            to.* = .outside;
            for (values, has_value, 0..) |value, is_active, n| {
                if (is_active == 0) continue;
                to.stored[n >> 6] |= @as(u64, 1) << @intCast(n & 63);
                stored[count] = codec.values.store(f, 1, .{value})[0];
                count += 1;
            }
        }
        try self.emit(f, lane, part, planes, false); // densities have no surface
    }

    /// Gives the voxels of the region what the finer grid has for them.
    fn carry(self: *const Maker, lane: *Lane, part: *Part) Allocator.Error!void {
        const is_painted = self.fine.colors != picovdb.NONE;
        if (part.isEmpty() or !is_painted and self.channels.len == 0) return;
        const value_size = picovdb.formatSize(@fromBackingInt(@intCast(self.fine.format)));
        if (is_painted) try part.colors.ensureTotalCapacityPrecise(self.gpa, part.surface);
        var any_active = false;
        for (self.channels, part.channels) |*from, *to| {
            const voxels = if (from.on == .active) part.values.items.len / value_size else part.surface;
            try to.ensureTotalCapacityPrecise(self.gpa, voxels * from.size());
            any_active = any_active or from.on == .active;
        }
        // A constant slot has what its first voxel has.
        if (any_active) for (part.state, part.value, 0..) |state, value, w| {
            var bits = value & ~state;
            while (bits != 0) : (bits &= bits - 1) self.carryTo(lane, part, picovdb.slotOrigin(part.origin, @intCast(w * 32 + @ctz(bits)), 3, 4), .active);
        };
        for (part.leaves.items) |*leaf| {
            const origin = picovdb.slotOrigin(part.origin, leaf.slot, 3, 4);
            for (leaf.words, 0..) |word, w| {
                var bits = if (any_active) word.value else word.value & word.state;
                while (bits != 0) : (bits &= bits - 1) {
                    const at = picovdb.slotOrigin(origin, @intCast(w * 32 + @ctz(bits)), 0, 3);
                    if (any_active) self.carryTo(lane, part, at, .active);
                    if (word.state & bits & -%bits != 0) self.carryTo(lane, part, at, .surface);
                }
            }
        }
    }

    /// Gives a voxel the data of one that it covers, or zeros. Nothing is known
    /// about the numbers, so they are not averaged. A color is.
    fn carryTo(self: *const Maker, lane: *Lane, part: *Part, ijk: [3]i32, on: picovdb.Voxels) void {
        var indices: [8]u32 = undefined;
        var count: usize = 0;
        if (on == .surface) {
            // At least one of the eight is on the surface too, as the corners of
            // the cell are samples of the finer grid.
            for (0..8) |corner| {
                _ = lane.fine.get(picovdb.slotOrigin(twice(ijk), @intCast(corner), 0, 1));
                indices[count] = lane.fine.surfaceIndex() orelse continue;
                count += 1;
            }
            if (self.fine.colors != picovdb.NONE) part.colors.appendAssumeCapacity(self.meanColor(indices[0..count]));
        } else {
            indices[0] = lane.fine.get(twice(ijk)).index;
            count = @intFromBool(indices[0] >= 2);
        }
        for (self.channels, part.channels) |*from, *to| {
            if (from.on != on) continue;
            if (count > 0) to.appendSliceAssumeCapacity(from.run(indices[0], 1)) else to.appendNTimesAssumeCapacity(0, from.size());
        }
    }

    fn meanColor(self: *const Maker, surface: []const u32) picovdb.Color {
        // Light adds up, so the mean is of linear colors. Bare voxels don't
        // darken it, they make the paint thinner.
        var light: @Vector(3, f32) = @splat(0);
        var paint: f32 = 0;
        for (surface) |index| {
            const r, const g, const b, const a = self.file.colorsOf(self.fine, index, 1)[0];
            const alpha = @as(f32, @floatFromInt(a)) / 255;
            light += @Vector(3, f32){ color.LINEAR[r], color.LINEAR[g], color.LINEAR[b] } * @as(@Vector(3, f32), @splat(alpha));
            paint += alpha;
        }
        if (paint == 0) return @splat(0);
        light /= @splat(paint);
        return .{ color.toSrgb(light[0]), color.toSrgb(light[1]), color.toSrgb(light[2]), @intFromFloat(@round(paint / @as(f32, @floatFromInt(surface.len)) * 255)) };
    }
};

/// The values of a leaf as they are stored. The passes are done with this block.
fn storedIn(comptime f: picovdb.Format, area: *Area, block: usize) *[512]picovdb.Stored(f) {
    return @ptrCast(&area.next.items[block]);
}

fn countOf(planes: *const Planes) u32 {
    var count: u32 = 0;
    for (planes.stored) |plane| count += @popCount(plane);
    return count;
}

/// True if every voxel is stored with the same value, up to rounding.
fn isConstant(comptime f: picovdb.Format, stored: *const [512]picovdb.Stored(f), count: u32) bool {
    if (count < 512) return false;
    const min, const max = std.mem.minMax(picovdb.Stored(f), stored);
    if (@typeInfo(picovdb.Stored(f)) == .int) return min == max;
    return max - min <= @max(@abs(min), @abs(max)) * 1e-6;
}

fn surfaceOf(area: *const Area, planes: []const Planes, block: u32) [8]u64 {
    const around = &area.leaves.items[block].around;
    var near: [8]*const Planes = undefined;
    for (&near, [8]usize{ 13, 14, 16, 17, 22, 23, 25, 26 }) |*to, n| to.* = switch (around[n]) {
        Area.OUTSIDE => &Planes.outside,
        Area.INSIDE => &Planes.inside,
        else => |other| &planes[other],
    };
    return Planes.surface(&near);
}

/// Takes every second value of the finer grid for a leaf, in voxels of the
/// level. The narrow band that this gives has half the width. The other voxels
/// are at the limit, on the side that they have there.
fn takeSamples(comptime f: picovdb.Format, codec: *const Codec(f), fine: *picovdb.Accessor, leaf: [3]i32, limit: f32, values: *Block, is_sample: *Block) void {
    const Four = @Vector(4, f32);
    for (0..8) |octant| {
        const found = fine.get(picovdb.slotOrigin(twice(leaf), @intCast(octant), 3, 1));
        const start = (octant >> 2) * 256 + (octant >> 1 & 1) * 32 + (octant & 1) * 4;
        const from = if (fine.leaf == picovdb.NONE) null else &fine.file.leaves.items[fine.leaf];
        var all: Block = undefined;
        if (from) |own| codec.unpack(fine.file, own, &all) else all = @splat(fine.file.getValue(fine.grid, found.index));
        for (0..4) |x| for (0..4) |y| {
            const row: Eight = all[(x * 16 + y * 2) * 8 ..][0..8].*;
            const even: Four = @shuffle(f32, row, undefined, [4]i32{ 0, 2, 4, 6 });
            const active: u32 = if (from) |own| own.words[x * 4 + y / 2].value >> @intCast(y % 2 * 16) else if (found.index < 2) 0 else 0xff;
            const samples = (@as(@Vector(4, u32), @splat(active)) & @Vector(4, u32){ 1, 4, 16, 64 }) != @as(@Vector(4, u32), @splat(0));
            const end = @select(f32, even < @as(Four, @splat(0)), @as(Four, @splat(-limit)), @as(Four, @splat(limit)));
            const to = start + x * 64 + y * 8;
            values[to..][0..4].* = @select(f32, samples, even * @as(Four, @splat(0.5)), end);
            is_sample[to..][0..4].* = @select(f32, samples, @as(Four, @splat(1)), @as(Four, @splat(0)));
        };
    }
}

/// The distance of a voxel from those of its neighbors: the one that makes the
/// slope of the field 1. Samples keep theirs.
const Outward = struct {
    limit: f32,

    pub fn next(self: Outward, value: Eight, near: *const [3][2]Eight, is_sample: Eight) Eight {
        const limit: Eight = @splat(self.limit);
        const zero: Eight = @splat(0);
        const one: Eight = @splat(1);
        const two: Eight = @splat(2);
        const three: Eight = @splat(3);
        const x = lesser(8, @abs(near[0][0]), @abs(near[0][1]));
        const y = lesser(8, @abs(near[1][0]), @abs(near[1][1]));
        const z = lesser(8, @abs(near[2][0]), @abs(near[2][1]));
        const a = lesser(8, lesser(8, x, y), z);
        if (@reduce(.Min, a) >= self.limit) return value; // no neighbor has a distance yet
        const c = greater(8, greater(8, x, y), z);
        const b = greater(8, lesser(8, x, y), lesser(8, greater(8, x, y), z));

        var distance = a + one;
        const of_two = (a + b + @sqrt(two - (a - b) * (a - b))) / two;
        distance = @select(f32, distance > b, of_two, distance);
        const sum = a + b + c;
        const of_three = (sum + @sqrt(sum * sum - three * (a * a + b * b + c * c - one))) / three;
        distance = lesser(8, @select(f32, distance > c, of_three, distance), limit);
        return @select(f32, is_sample != zero, value, @select(f32, value < zero, -distance, distance));
    }
};

/// Adds the densities of leaves of the finer grid to the samples around them.
fn Spread(comptime f: picovdb.Format) type {
    return struct {
        gpa: Allocator,
        file: *const picovdb.File,
        fine: *const picovdb.Grid,
        codec: Codec(f),
        area: *Area,
        region: [3]i32,

        pub fn visit(self: @This(), leaf: Maker.FineLeaf) Allocator.Error!void {
            const background = self.fine.outside;
            var values: Block = undefined;
            if (leaf.leaf) |own| self.codec.unpack(self.file, own, &values) else values = @splat(self.file.getValue(self.fine, leaf.value));
            // An even voxel adds to one sample per axis, an odd one to two. So the
            // leaf adds to five samples per axis.
            var sums: [5][5][5]f32 = @splat(@splat(@splat(0)));
            var reached: [5][5][5]bool = @splat(@splat(@splat(false)));
            for (leaf.active, 0..) |plane, x| {
                var bits = plane;
                while (bits != 0) : (bits &= bits - 1) {
                    const y: usize = @ctz(bits) / 8;
                    const z: usize = @ctz(bits) % 8;
                    const odd = (x & 1) + (y & 1) + (z & 1);
                    const share = (values[(x * 8 + y) * 8 + z] - background) / @as(f32, @floatFromInt(@as(u32, 8) << @intCast(odd)));
                    for (x / 2..(x + 1) / 2 + 1) |i| {
                        for (y / 2..(y + 1) / 2 + 1) |j| {
                            for (z / 2..(z + 1) / 2 + 1) |k| {
                                sums[i][j][k] += share;
                                reached[i][j][k] = true;
                            }
                        }
                    }
                }
            }
            const start = half(leaf.origin);
            for (sums, reached, 0..) |plane, plane_reached, i| {
                for (plane, plane_reached, 0..) |row, row_reached, j| {
                    for (row, row_reached, 0..) |sum, is_reached, k| {
                        if (!is_reached) continue;
                        const at: [3]i32 = .{ start[0] + @as(i32, @intCast(i)), start[1] + @as(i32, @intCast(j)), start[2] + @as(i32, @intCast(k)) };
                        if (((at[0] ^ self.region[0]) | (at[1] ^ self.region[1]) | (at[2] ^ self.region[2])) & ~@as(i32, 127) != 0) continue;
                        const block = try self.blockOf(at);
                        const n = picovdb.leafCoordToOffset(at);
                        self.area.values.items[block][n] += sum;
                        self.area.rest.items[block][n] = 1;
                    }
                }
            }
        }

        fn blockOf(self: @This(), ijk: [3]i32) Allocator.Error!u32 {
            const area = self.area;
            const leaf: [3]i32 = .{ ijk[0] & ~@as(i32, 7), ijk[1] & ~@as(i32, 7), ijk[2] & ~@as(i32, 7) };
            const known = area.blockAt(leaf);
            if (known != Area.NOTHING) return known;
            try area.add(self.gpa, leaf, true);
            try area.values.append(self.gpa, @splat(self.fine.outside));
            try area.rest.append(self.gpa, @splat(0));
            return @intCast(area.values.items.len - 1);
        }
    };
}

const Ball = struct {
    center: [3]f32,
    radius: f32,

    fn distance(self: *const Ball, ijk: [3]i32) f32 {
        var sum: f32 = 0;
        for (ijk, self.center) |v, c| sum += (@as(f32, @floatFromInt(v)) - c) * (@as(f32, @floatFromInt(v)) - c);
        return @sqrt(sum) - self.radius;
    }

    pub fn isInside(self: *const Ball, ijk: [3]i32) bool {
        return self.distance(ijk) < 0;
    }

    /// Adds the ball to a file as distances, or as a fog of density 1.
    fn add(self: *const Ball, file: *picovdb.File, values: picovdb.Values) !void {
        var arena: std.heap.ArenaAllocator = .init(testing.allocator);
        defer arena.deinit();
        var map: LeafMap = .{ .arena = arena.allocator() };
        const reach: i32 = @intFromFloat(self.radius / 8 + 2);
        const middle: [3]i32 = .{ @intFromFloat(self.center[0] / 8), @intFromFloat(self.center[1] / 8), @intFromFloat(self.center[2] / 8) };
        var x = middle[0] - reach;
        while (x <= middle[0] + reach) : (x += 1) {
            var y = middle[1] - reach;
            while (y <= middle[1] + reach) : (y += 1) {
                var z = middle[2] - reach;
                while (z <= middle[2] + reach) : (z += 1) {
                    const origin: [3]i32 = .{ x * 8, y * 8, z * 8 };
                    const to_center = self.distance(.{ origin[0] + 4, origin[1] + 4, origin[2] + 4 });
                    if (to_center > 12 or values.kind == .distance and to_center < -12) continue;
                    const leaf = try map.getOrAdd(origin, 0);
                    for (&leaf.values, 0..) |*value, n| {
                        const d = self.distance(picovdb.slotOrigin(origin, @intCast(n), 0, 3));
                        const active = if (values.kind == .distance) @abs(d) < values.outside else d < 0;
                        leaf.active.setValue(n, active);
                        value.* = if (values.kind == .density) @floatFromInt(@intFromBool(active)) else std.math.clamp(d, values.inside, values.outside);
                    }
                }
            }
        }
        var builder = (try map.write(testing.allocator, file, values, NotInside{ .ball = if (values.kind == .distance) self else null })).?;
        try builder.finish("ball");
    }

    const NotInside = struct {
        ball: ?*const Ball,
        pub fn isInside(self: NotInside, ijk: [3]i32) bool {
            return if (self.ball) |ball| ball.isInside(ijk) else false;
        }
    };
};

test "levels of a ball have its distances" {
    const gpa = testing.allocator;
    var prng: std.Random.DefaultPrng = .init(1);
    const random = prng.random();
    for ([_]picovdb.Format{ .f32, .u8 }) |format| {
        var file: picovdb.File = .{};
        defer file.deinit(gpa);
        const ball: Ball = .{ .center = .{ -20.3, 5.1, 11.7 }, .radius = 50 };
        try ball.add(&file, .distance(format, 3));
        try addLevelsAbove(gpa, .{}, &file, 10, 32);
        try testing.expectEqual(3, file.grids.items.len); // 106, 54 and 30 voxels across

        const rounding: f32 = if (format == .u8) 0.024 else 0;
        for (file.grids.items, 0..) |*grid, k| {
            const scale: f32 = @floatFromInt(@as(u32, 1) << @intCast(k));
            const level: Ball = .{ .center = .{ ball.center[0] / scale, ball.center[1] / scale, ball.center[2] / scale }, .radius = ball.radius / scale };
            var accessor: picovdb.Accessor = .init(&file, grid);
            for (0..20_000) |_| {
                // Around the surface, and past both edges of the band.
                var direction: [3]f32 = undefined;
                var length: f32 = 0;
                for (&direction) |*v| {
                    v.* = random.floatNorm(f32);
                    length += v.* * v.*;
                }
                const at = (level.radius + random.float(f32) * 16 - 8) / @sqrt(length);
                var ijk: [3]i32 = undefined;
                for (&ijk, direction, level.center) |*v, d, c| v.* = @intFromFloat(@round(c + d * at));
                const expected = std.math.clamp(level.distance(ijk), -3, 3);
                // The first two levels take these from the full resolution.
                const near = @abs(expected) < 0.7;
                try testing.expectApproxEqAbs(expected, accessor.getValue(ijk), rounding + @as(f32, if (near) 1e-4 else 0.15));
            }
        }
    }
}

/// The values of a level in a box of 96^3 voxels, worked out as a whole.
const Whole = struct {
    values: []f32,
    is_sample: []bool,

    const SIDE = 96;

    fn init(fine: *picovdb.Accessor) !Whole {
        const values = try testing.allocator.alloc(f32, SIDE * SIDE * SIDE);
        errdefer testing.allocator.free(values);
        const is_sample = try testing.allocator.alloc(bool, values.len);
        const limit = fine.grid.outside;
        for (values, is_sample, 0..) |*value, *own, n| {
            const at = fine.getValue(twice(place(n)));
            own.* = fine.get(twice(place(n))).index >= 2;
            value.* = if (own.*) at / 2 else if (at < 0) -limit else limit;
        }
        return .{ .values = values, .is_sample = is_sample };
    }

    fn deinit(self: Whole) void {
        testing.allocator.free(self.values);
        testing.allocator.free(self.is_sample);
    }

    /// The box is around the origin, where eight regions meet.
    fn place(n: usize) [3]i32 {
        return .{ @as(i32, @intCast(n / (SIDE * SIDE))) - SIDE / 2, @as(i32, @intCast(n / SIDE % SIDE)) - SIDE / 2, @as(i32, @intCast(n % SIDE)) - SIDE / 2 };
    }

    fn widen(self: Whole, limit: f32) !void {
        const before = try testing.allocator.dupe(f32, self.values);
        defer testing.allocator.free(before);
        for (self.values, self.is_sample, 0..) |*value, is_sample, n| {
            const ijk = place(n);
            if (is_sample or @max(@abs(ijk[0]), @max(@abs(ijk[1]), @abs(ijk[2]))) >= SIDE / 2 - 1) continue;
            var near: [3]f64 = undefined;
            for (&near, [3]usize{ SIDE * SIDE, SIDE, 1 }) |*to, away| to.* = @min(@abs(before[n - away]), @abs(before[n + away]));
            std.mem.sort(f64, &near, {}, std.sort.asc(f64));
            // The least distance for which the slopes to those that are nearer make 1.
            var distance = near[0] + 1;
            if (distance > near[1]) distance = (near[0] + near[1] + @sqrt(2 - (near[1] - near[0]) * (near[1] - near[0]))) / 2;
            if (distance > near[2]) {
                const sum = near[0] + near[1] + near[2];
                distance = (sum + @sqrt(sum * sum - 3 * (near[0] * near[0] + near[1] * near[1] + near[2] * near[2] - 1))) / 3;
            }
            value.* = std.math.copysign(@min(@as(f32, @floatCast(distance)), limit), value.*);
        }
    }
};

test "a region of a level has the values of the whole level" {
    const gpa = testing.allocator;
    for ([_]f32{ 2.5, 3, 7 }) |half_width| {
        var file: picovdb.File = .{};
        defer file.deinit(gpa);
        // Its surface is close to where regions meet, and the end of the widest
        // band just gets to the leaves beyond.
        const ball: Ball = .{ .center = .{ 33.7, 3.2, -1.7 }, .radius = 38.6 };
        try ball.add(&file, .distance(.f32, half_width));
        var fine: picovdb.Accessor = .init(&file, &file.grids.items[0]);
        const whole: Whole = try .init(&fine);
        defer whole.deinit();
        for (0..@intCast(Reach.of(half_width).passes)) |_| try whole.widen(half_width);

        try addLevelsAbove(gpa, .{}, &file, 1, 32);
        var level: picovdb.Accessor = .init(&file, &file.grids.items[1]);
        var band: usize = 0;
        for (whole.values, 0..) |expected, n| {
            try testing.expectApproxEqAbs(expected, level.getValue(Whole.place(n)), 1e-4); // rounding adds up
            band += @intFromBool(@abs(expected) < half_width);
            var below: u32 = 0;
            for (0..8) |corner| below += @intFromBool(level.getValue(picovdb.slotOrigin(Whole.place(n), @intCast(corner), 0, 1)) < 0);
            _ = level.get(Whole.place(n));
            try testing.expectEqual(below > 0 and below < 8, level.surfaceIndex() != null);
        }
        try testing.expect(band > 20_000);
        // More passes would hardly change them.
        const before = try gpa.dupe(f32, whole.values);
        defer gpa.free(before);
        for (0..3) |_| try whole.widen(half_width);
        for (before, whole.values) |a, b| try testing.expectApproxEqAbs(a, b, 5e-3);
    }
}

test "a band that ends where a leaf does has no surface there" {
    const gpa = testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    // All is inside from x = 9.2 on, so the last value of the level is at x = 7.
    const Wall = struct {
        fn distance(ijk: [3]i32, scale: f32) f32 {
            return 9.2 / scale - @as(f32, @floatFromInt(ijk[0]));
        }
        pub fn isInside(_: @This(), ijk: [3]i32) bool {
            return distance(ijk, 1) < 0;
        }
    };
    var map: LeafMap = .{ .arena = arena.allocator() };
    for (0..2 * 8 * 8) |i| {
        const origin: [3]i32 = .{ @intCast(i / 64 * 8), @intCast(i / 8 % 8 * 8), @intCast(i % 8 * 8) };
        const leaf = try map.getOrAdd(origin, 0);
        for (&leaf.values, 0..) |*value, n| {
            const d = Wall.distance(picovdb.slotOrigin(origin, @intCast(n), 0, 3), 1);
            leaf.active.setValue(n, @abs(d) < 2.5);
            value.* = std.math.clamp(d, -2.5, 2.5);
        }
    }
    var file: picovdb.File = .{};
    defer file.deinit(gpa);
    var builder = (try map.write(gpa, &file, .distance(.f32, 2.5), Wall{})).?;
    try builder.finish("");
    try addLevelsAbove(gpa, .{}, &file, 1, 32);
    var level: picovdb.Accessor = .init(&file, &file.grids.items[1]);
    for (0..20) |x| {
        const ijk: [3]i32 = .{ @intCast(x), 12, 12 }; // away from the sides
        try testing.expectApproxEqAbs(std.math.clamp(Wall.distance(ijk, 2), -2.5, 2.5), level.getValue(ijk), 1e-4);
        try testing.expectEqual(x == 4, level.surfaceIndex() != null);
    }
}

test "a level has every sample, and what is inside without any" {
    const gpa = testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    var map: LeafMap = .{ .arena = arena.allocator() };
    // Each voxel is alone in its leaf. One that is odd is not in the level.
    const places = [_][3]i32{ .{ 0, 0, 0 }, .{ 70, 6, 2 }, .{ -34, 12, 60 }, .{ 101, 0, 0 } };
    for (places) |ijk| {
        const leaf = try map.getOrAdd(ijk, 3);
        leaf.values[picovdb.leafCoordToOffset(ijk)] = -0.5;
        leaf.active.set(picovdb.leafCoordToOffset(ijk));
    }
    var file: picovdb.File = .{};
    defer file.deinit(gpa);
    const Far = struct {
        pub fn isInside(_: @This(), ijk: [3]i32) bool {
            return ijk[0] >= 512;
        }
    };
    var builder = (try map.write(gpa, &file, .distance(.f32, 3), Far{})).?;
    try builder.finish("");
    try addLevelsAbove(gpa, .{}, &file, 1, 32);
    var level: picovdb.Accessor = .init(&file, &file.grids.items[1]);
    for (places[0..3]) |ijk| try testing.expectEqual(-0.25, level.getValue(half(ijk)));
    try testing.expectEqual(3, level.getValue(half(places[3])));
    try testing.expectEqual(3, level.getValue(.{ 250, 40, 40 }));
    try testing.expectEqual(-3, level.getValue(.{ 260, 40, 40 }));
    try testing.expectEqual(-3, level.getValue(.{ 1700, 2000, 2000 }));
}

test "fog of a level is the mean of the voxels around each" {
    const gpa = testing.allocator;
    var file: picovdb.File = .{};
    defer file.deinit(gpa);
    const ball: Ball = .{ .center = .{ 2, -1, 3 }, .radius = 30 };
    try ball.add(&file, .init(.density, .f32, 0, 1, 0, 1));
    // Differs from voxel to voxel.
    var fine: picovdb.Accessor = .init(&file, &file.grids.items[0]);
    for (0..70 * 70 * 70) |n| {
        const index = fine.get(.{ @as(i32, @intCast(n / 4900)) - 35, @as(i32, @intCast(n / 70 % 70)) - 35, @as(i32, @intCast(n % 70)) - 35 }).index;
        if (fine.leaf != picovdb.NONE and index >= 2) file.valuesAs(.f32, index, 1)[0] = @as(f32, @floatFromInt(n * 7919 % 100)) / 100;
    }
    try addLevelsAbove(gpa, .{}, &file, 1, 32);
    fine = .init(&file, &file.grids.items[0]);
    var level: picovdb.Accessor = .init(&file, &file.grids.items[1]);
    for (0..40 * 40 * 40) |n| {
        const ijk: [3]i32 = .{ @as(i32, @intCast(n / 1600)) - 20, @as(i32, @intCast(n / 40 % 40)) - 20, @as(i32, @intCast(n % 40)) - 20 };
        var mean: f32 = 0;
        for (0..27) |k| {
            const away: [3]i32 = .{ @as(i32, @intCast(k / 9)) - 1, @as(i32, @intCast(k / 3 % 3)) - 1, @as(i32, @intCast(k % 3)) - 1 };
            const share: f32 = 1 / @as(f32, @floatFromInt(@as(u32, 8) << @intCast(@abs(away[0]) + @abs(away[1]) + @abs(away[2]))));
            mean += share * fine.getValue(.{ ijk[0] * 2 + away[0], ijk[1] * 2 + away[1], ijk[2] * 2 + away[2] });
        }
        try testing.expectApproxEqAbs(mean, level.getValue(ijk), 1e-5);
    }
}

test "levels are the same with any number of threads" {
    const gpa = testing.allocator;
    var files: [3]picovdb.File = @splat(.{});
    defer for (&files) |*file| file.deinit(gpa);
    for (&files, [_]Jobs{ .{}, jobs_file.threads(1), jobs_file.threads(5) }) |*file, jobs| {
        try (Ball{ .center = .{ 5, 2, -7 }, .radius = 90 }).add(file, .distance(.u16, 3));
        try (Ball{ .center = .{ 0, 130, 0 }, .radius = 30 }).add(file, .init(.density, .u8, 0, 1, 0, 1));
        try addLevelsAbove(gpa, jobs, file, 4, 32);
        try testing.expect(file.grids.items.len >= 5);
        try @import("file.zig").expectSameFile(&files[0], file);
    }
}

test "a file is as it was after an error" {
    const gpa = testing.allocator;
    const Two = struct {
        fn add(file: *picovdb.File) !void {
            for ([_]i32{ 5, -200 }, 0..) |x, i| {
                try (Ball{ .center = .{ @floatFromInt(x), 2, -7 }, .radius = 10 }).add(file, .distance(.u16, 3));
                var gloss: picovdb.Channel = .{ .grid = @intCast(i), .name = try gpa.dupe(u8, "gloss"), .on = .surface, .format = .u8, .components = 1 };
                errdefer gloss.deinit(gpa);
                const last = file.leaves.items[file.leaves.items.len - 1];
                try gloss.data.appendNTimes(gpa, 9, last.surface_base + picovdb.countWords(&last.words).children);
                try file.channels.append(gpa, gloss);
            }
        }
    };
    var before: picovdb.File = .{};
    defer before.deinit(gpa);
    try Two.add(&before);
    var after: picovdb.File = .{};
    defer after.deinit(gpa);
    try Two.add(&after);
    try addLevelsAbove(gpa, .{}, &after, 2, 8);
    try testing.expectEqual(6, after.grids.items.len);
    try testing.expectEqual(6, after.channels.items.len);
    var failures: usize = 0;
    var fail_at: usize = 0;
    while (true) : (fail_at += 1 + fail_at / 8) {
        var file: picovdb.File = .{};
        defer file.deinit(gpa);
        try Two.add(&file);
        var failing: testing.FailingAllocator = .init(gpa, .{ .fail_index = fail_at });
        addLevelsAbove(failing.allocator(), .{}, &file, 2, 8) catch |err| {
            try testing.expectEqual(error.OutOfMemory, err);
            try @import("file.zig").expectSameFile(&before, &file);
            try addLevelsAbove(gpa, .{}, &file, 2, 8);
            try @import("file.zig").expectSameFile(&after, &file);
            failures += 1;
            continue;
        };
        try @import("file.zig").expectSameFile(&after, &file);
        break;
    }
    try testing.expect(failures > 20);
}

test "flat faces between two samples" {
    // Slabs whose faces are on, or half way between, samples of the level.
    const gpa = testing.allocator;
    for ([_]f32{ 0, 0.5, 1 }) |shift| {
        const Slab = struct {
            low: f32,
            fn distance(self: @This(), ijk: [3]i32, scale: f32) f32 {
                const x = @as(f32, @floatFromInt(ijk[0]));
                return @max(self.low / scale - x, x - (self.low + 20) / scale);
            }
            pub fn isInside(self: @This(), ijk: [3]i32) bool {
                return self.distance(ijk, 1) < 0;
            }
        };
        const slab: Slab = .{ .low = 8 + shift };
        var arena: std.heap.ArenaAllocator = .init(gpa);
        defer arena.deinit();
        var map: LeafMap = .{ .arena = arena.allocator() };
        for (0..6 * 8 * 8) |i| {
            const origin: [3]i32 = .{ @intCast(i / 64 * 8), @intCast(i / 8 % 8 * 8), @intCast(i % 8 * 8) };
            const leaf = try map.getOrAdd(origin, 0);
            for (&leaf.values, 0..) |*value, n| {
                const d = slab.distance(picovdb.slotOrigin(origin, @intCast(n), 0, 3), 1);
                leaf.active.setValue(n, @abs(d) < 3);
                value.* = std.math.clamp(d, -3, 3);
            }
        }
        var file: picovdb.File = .{};
        defer file.deinit(gpa);
        var builder = (try map.write(gpa, &file, .distance(.f32, 3), slab)).?;
        try builder.finish("slab");
        try addLevelsAbove(gpa, .{}, &file, 1, 32);
        var level: picovdb.Accessor = .init(&file, &file.grids.items[1]);
        for (0..24) |x| {
            const ijk: [3]i32 = .{ @intCast(x), 16, 16 }; // away from the sides
            try testing.expectApproxEqAbs(std.math.clamp(slab.distance(ijk, 2), -3, 3), level.getValue(ijk), 1e-4);
        }
    }
}

test "a level has every second sample of the finer one" {
    const gpa = testing.allocator;
    var file: picovdb.File = .{};
    defer file.deinit(gpa);
    const ball: Ball = .{ .center = .{ 4090, 0.5, -4100 }, .radius = 30 }; // in eight upper nodes
    try ball.add(&file, .distance(.f32, 3));
    try addLevelsAbove(gpa, .{}, &file, 1, 32);
    const fine = file.grids.items[0];
    try testing.expectEqual(1, fine.coarser);
    var from: picovdb.Accessor = .init(&file, &file.grids.items[0]);
    var to: picovdb.Accessor = .init(&file, &file.grids.items[1]);
    var seen: u32 = 0;
    var x = fine.bounds_min[0] & ~@as(i32, 1);
    while (x <= fine.bounds_max[0]) : (x += 2) {
        var y = fine.bounds_min[1] & ~@as(i32, 1);
        while (y <= fine.bounds_max[1]) : (y += 2) {
            var z = fine.bounds_min[2] & ~@as(i32, 1);
            while (z <= fine.bounds_max[2]) : (z += 2) {
                const value = from.getValue(.{ x, y, z });
                if (@abs(value) >= 3) continue;
                try testing.expectEqual(value / 2, to.getValue(.{ x >> 1, y >> 1, z >> 1 }));
                seen += 1;
            }
        }
    }
    try testing.expect(seen > 7_000);
}

test "levels of fog keep the total density, and its constant slots" {
    const gpa = testing.allocator;
    var file: picovdb.File = .{};
    defer file.deinit(gpa);
    const ball: Ball = .{ .center = .{ 30, -30, 3 }, .radius = 36 };
    try ball.add(&file, .init(.density, .f32, 0, 1, 0, 1));
    try addLevelsAbove(gpa, .{}, &file, 1, 32);
    try testing.expectEqual(2, file.grids.items.len);
    var totals: [2]f64 = undefined;
    for (&totals, file.grids.items) |*total, *grid| {
        total.* = 0;
        var constants: u32 = 0;
        for (file.uppers.items[grid.upper_start..][0..grid.upper_count]) |*upper| {
            for (file.lowers.items[upper.lower_base..][0..picovdb.countWords(&upper.words).children]) |*lower| {
                const counts = picovdb.countWords(&lower.words);
                for (0..counts.values) |i| total.* += 512 * file.getValue(grid, lower.tile_base + @as(u32, @intCast(i)));
                constants += counts.values;
                for (file.leaves.items[lower.leaf_base..][0..counts.children]) |*leaf| {
                    for (0..picovdb.countWords(&leaf.words).values) |i| total.* += file.getValue(grid, leaf.value_base + @as(u32, @intCast(i)));
                }
            }
        }
        try testing.expect(constants > 10);
    }
    try testing.expectApproxEqRel(totals[0], totals[1] * 8, 1e-5);
}

test "a level has the mean paint of the voxels it covers" {
    const gpa = testing.allocator;
    var file: picovdb.File = .{};
    defer file.deinit(gpa);
    const ball: Ball = .{ .center = .{ 0.3, 0.2, 0.1 }, .radius = 40 };
    try ball.add(&file, .distance(.f32, 3));
    // Red where x is negative, checkered black and white elsewhere, and bare
    // above y = 0. Colors follow the last values of the grid.
    var fine: picovdb.Accessor = .init(&file, &file.grids.items[0]);
    var builder: picovdb.Builder = .{ .gpa = gpa, .file = &file, .values = .of(fine.grid), .grid = fine.grid.*, .surface = 0 };
    const last = file.leaves.lastPtr().?;
    builder.surface = last.surface_base + picovdb.countWords(&last.words).children;
    const colors = try builder.paint();
    file.grids.items[0].colors = builder.grid.colors;
    var painted: usize = 0;
    var x = fine.grid.bounds_min[0];
    while (x <= fine.grid.bounds_max[0]) : (x += 1) {
        var y = fine.grid.bounds_min[1];
        while (y <= fine.grid.bounds_max[1]) : (y += 1) {
            var z = fine.grid.bounds_min[2];
            while (z <= fine.grid.bounds_max[2]) : (z += 1) {
                _ = fine.get(.{ x, y, z });
                const index = fine.surfaceIndex() orelse continue;
                colors[index] = if (y >= 0) @splat(0) else if (x < 0) .{ 200, 10, 0, 255 } else if ((x ^ y ^ z) & 1 == 0) .{ 0, 0, 0, 255 } else .{ 255, 255, 255, 255 };
                painted += 1;
            }
        }
    }
    try testing.expectEqual(colors.len, painted);

    try addLevelsAbove(gpa, .{}, &file, 1, 32);
    var level: picovdb.Accessor = .init(&file, &file.grids.items[1]);
    var gray: f64 = 0;
    var grays: f64 = 0;
    x = level.grid.bounds_min[0];
    while (x <= level.grid.bounds_max[0]) : (x += 1) {
        var y = level.grid.bounds_min[1];
        while (y <= level.grid.bounds_max[1]) : (y += 1) {
            var z = level.grid.bounds_min[2];
            while (z <= level.grid.bounds_max[2]) : (z += 1) {
                _ = level.get(.{ x, y, z });
                const mean = file.colorsOf(level.grid, level.surfaceIndex() orelse continue, 1)[0];
                if (y >= 0) {
                    try testing.expectEqual(picovdb.Color{ 0, 0, 0, 0 }, mean);
                } else if (x < 0) {
                    try testing.expectEqual(picovdb.Color{ 200, 10, 0, 255 }, mean);
                } else {
                    try testing.expectEqual(255, mean[3]);
                    gray += color.LINEAR[mean[0]];
                    grays += 1;
                }
            }
        }
    }
    // Half black and half white is half the light.
    try testing.expect(grays > 500);
    try testing.expectApproxEqAbs(0.5, gray / grays, 0.02);
}

test "a level takes its channels from the voxels it covers" {
    const gpa = testing.allocator;
    var file: picovdb.File = .{};
    defer file.deinit(gpa);
    const ball: Ball = .{ .center = .{ 0.3, 0.2, 0.1 }, .radius = 40 };
    // Each voxel has its place, those of the second grid 1000 further on.
    for (0..2) |i| {
        try ball.add(&file, .distance(.u16, 3));
        const grid = &file.grids.items[i];
        const first = file.uppers.items[grid.upper_start].tile_base;
        const last = file.leaves.lastPtr().?;
        const counts = picovdb.countWords(&last.words);
        for ([_]picovdb.Voxels{ .active, .surface }) |on| {
            const like: picovdb.Channel = .{ .grid = 0, .name = "place", .on = on, .format = .f32, .components = 3 };
            var own = try like.like(gpa, i, first);
            errdefer own.deinit(gpa);
            const voxels = if (on == .active) last.value_base + counts.values - first else last.surface_base + counts.children;
            try testing.expect(voxels > 10_000);
            @memset(try own.data.addManyAsSlice(gpa, @as(usize, voxels) * own.size()), 0);
            var accessor: picovdb.Accessor = .init(&file, grid);
            for (0..90 * 90 * 90) |n| {
                const ijk: [3]i32 = .{ @as(i32, @intCast(n / 8100)) - 45, @as(i32, @intCast(n / 90 % 90)) - 45, @as(i32, @intCast(n % 90)) - 45 };
                const value = accessor.get(ijk).index;
                const index = if (on == .surface) accessor.surfaceIndex() orelse continue else if (value >= 2) value else continue;
                var place: [3]f32 = undefined;
                for (&place, ijk) |*to, v| to.* = @floatFromInt(v + @as(i32, @intCast(i)) * 1000);
                @memcpy(own.run(index, 1), std.mem.asBytes(&place));
            }
            try file.channels.append(gpa, own);
        }
    }
    try addLevelsAbove(gpa, .{}, &file, 1, 32);
    try testing.expectEqual(8, file.channels.items.len);
    for (file.channels.items[4..], 0..) |*channel, i| {
        try testing.expectEqual(2 + i / 2, channel.grid);
        const grid = &file.grids.items[channel.grid];
        const shift: f32 = @floatFromInt(i / 2 * 1000);
        var fine: picovdb.Accessor = .init(&file, &file.grids.items[i / 2]);
        var level: picovdb.Accessor = .init(&file, grid);
        var checked: usize = 0;
        var x = grid.bounds_min[0];
        while (x <= grid.bounds_max[0]) : (x += 1) {
            var y = grid.bounds_min[1];
            while (y <= grid.bounds_max[1]) : (y += 1) {
                var z = grid.bounds_min[2];
                while (z <= grid.bounds_max[2]) : (z += 1) {
                    const value = level.get(.{ x, y, z }).index;
                    if (value < 2) continue;
                    const index = if (channel.on == .active) value else level.surfaceIndex() orelse continue;
                    const place = std.mem.bytesToValue([3]f32, channel.run(index, 1));
                    checked += 1;
                    if (channel.on == .active and fine.get(.{ 2 * x, 2 * y, 2 * z }).index < 2) {
                        try testing.expectEqual([3]f32{ 0, 0, 0 }, place); // new in this level
                        continue;
                    }
                    const furthest: f32 = if (channel.on == .active) 0 else 2;
                    for (place, [3]i32{ x, y, z }) |at, v| try testing.expect(@abs(at - shift - @as(f32, @floatFromInt(2 * v))) <= furthest);
                }
            }
        }
        try testing.expect(checked > 3000);
    }
}

test "a file with levels reads back, and keeps the levels that it has" {
    const gpa = testing.allocator;
    var file: picovdb.File = .{};
    defer file.deinit(gpa);
    const small: Ball = .{ .center = .{ 0, 0, 0 }, .radius = 10 };
    const large: Ball = .{ .center = .{ 50, 0, 0 }, .radius = 20 };
    const larger: Ball = .{ .center = .{ 0, 0, 0 }, .radius = 40 };
    try larger.add(&file, .distance(.u8, 3));
    try small.add(&file, .distance(.f32, 3));
    try large.add(&file, .distance(.u16, 2.5));
    try large.add(&file, .distance(.f16, 2)); // too narrow
    try addLevelsAbove(gpa, .{}, &file, 0, 32);
    try testing.expectEqual(4, file.grids.items.len);
    try addLevelsAbove(gpa, .{}, &file, 10, 32);
    const coarser = [_]u32{ 4, picovdb.NONE, 5, picovdb.NONE, 6, picovdb.NONE, picovdb.NONE };
    try testing.expectEqual(coarser.len, file.grids.items.len);
    for (coarser, file.grids.items) |expected, grid| try testing.expectEqual(expected, grid.coarser);

    const file_format = @import("file.zig");
    const bytes = try file_format.encode(gpa, &file, .gzip);
    defer gpa.free(bytes);
    var read = try file_format.decode(gpa, bytes);
    defer read.deinit(gpa);
    try file_format.expectSameFile(&file, &read);
    try addLevelsAbove(gpa, .{}, &read, 10, 32);
    try file_format.expectSameFile(&file, &read);
}
