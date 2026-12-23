//! Makes a grid region by region. Each region is a part that is made on its
//! own, so they can be made side by side. `join` puts them in a file.

const std = @import("std");
const Allocator = std.mem.Allocator;
const picovdb = @import("picovdb.zig");
const codecs = @import("codec.zig");
const Area = @import("area.zig").Area;
const Planes = codecs.Planes;
const Error = picovdb.Builder.Error;

/// What a grid has in one region: a lower node and its leaves.
pub const Part = struct {
    origin: [3]i32,
    state: [128]u32 = @splat(0),
    value: [128]u32 = @splat(0),
    /// Their indices count from the start of the part.
    leaves: std.ArrayList(picovdb.Leaf) = .empty,
    values: std.ArrayList(u8) = .empty,
    surface: u32 = 0,
    /// Voxels with a value, also those of constant slots.
    active: u32 = 0,
    box: picovdb.Box = .empty,
    /// If a leaf has a voxel that is inside.
    any_inside: bool = false,
    /// There was no memory for it.
    failed: bool = false,

    pub fn deinit(self: *Part, gpa: Allocator) void {
        self.leaves.deinit(gpa);
        self.values.deinit(gpa);
    }

    pub fn isEmpty(self: *const Part) bool {
        return self.values.items.len == 0;
    }

    /// Takes the leaves of the region from an area: their planes, and their
    /// values from storedIn. `sides.isInside` tells about the slots without values.
    pub fn fill(self: *Part, comptime f: picovdb.Format, gpa: Allocator, area: *Area, planes: []const Planes, has_surface: bool, sides: anytype) Allocator.Error!void {
        const blocks = &area.blocks.items[area.regions.getIndex(self.origin) orelse return];
        var count: usize = 0;
        var leaves: usize = 0;
        for (blocks, 0..) |block, slot| {
            const bit = @as(u32, 1) << @intCast(slot & 31);
            const at = picovdb.slotOrigin(self.origin, @intCast(slot), 3, 4);
            const own = if (block == Area.NOTHING) null else &planes[block];
            if (own) |leaf| {
                self.any_inside = self.any_inside or !std.mem.allEqual(u64, &leaf.negative, 0);
                const stored = countOf(leaf);
                if (stored > 0) {
                    self.value[slot >> 5] |= bit;
                    self.active += stored;
                    self.box.addVoxels(at, &leaf.stored);
                    if (isConstant(f, storedIn(f, area, block), stored)) {
                        // A leaf with the same value everywhere is a constant slot.
                        count += 1;
                    } else {
                        self.state[slot >> 5] |= bit;
                        count += stored;
                        leaves += 1;
                    }
                    continue;
                }
            }
            if (sides.isInside(.{ at[0] + 4, at[1] + 4, at[2] + 4 })) self.state[slot >> 5] |= bit;
        }
        if (count == 0) return;
        try self.values.ensureTotalCapacityPrecise(gpa, count * @sizeOf(picovdb.Stored(f)));
        try self.leaves.ensureTotalCapacityPrecise(gpa, leaves);
        for (self.state, self.value, 0..) |state, value, w| {
            var bits = value & ~state;
            while (bits != 0) : (bits &= bits - 1) self.values.appendSliceAssumeCapacity(std.mem.asBytes(&storedIn(f, area, blocks[w * 32 + @ctz(bits)])[0]));
        }
        var next_value: u32 = @intCast(self.values.items.len / @sizeOf(picovdb.Stored(f)));
        for (self.state, self.value, 0..) |state, value, w| {
            var bits = value & state;
            while (bits != 0) : (bits &= bits - 1) {
                const slot: u32 = @intCast(w * 32 + @ctz(bits));
                const block = blocks[slot];
                const surface: [8]u64 = if (has_surface) surfaceOf(area, planes, block) else @splat(0);
                const words, const counts = planes[block].words(&surface);
                self.leaves.appendAssumeCapacity(.{ .surface_base = self.surface, .lower = 0, .value_base = next_value, .slot = slot, .words = words });
                self.values.appendSliceAssumeCapacity(std.mem.sliceAsBytes(storedIn(f, area, block)[0..counts.values]));
                self.surface += counts.children;
                next_value += counts.values;
            }
        }
    }
};

/// The values of a leaf as they are stored. They take the place of `next`, once
/// no pass needs it.
pub fn storedIn(comptime f: picovdb.Format, area: *Area, block: usize) *[512]picovdb.Stored(f) {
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

/// The box of all values, or an error if a part has none for want of memory.
pub fn boxOf(parts: []const Part) Allocator.Error!picovdb.Box {
    var box: picovdb.Box = .empty;
    for (parts) |*part| {
        if (part.failed) return error.OutOfMemory;
        box.add(part.box.min, part.box.max);
    }
    return box;
}

/// An empty part for each region, in the order that `join` needs: depth first.
pub fn partsOf(gpa: Allocator, regions: []const [3]i32) Allocator.Error![]Part {
    const parts = try gpa.alloc(Part, regions.len);
    errdefer gpa.free(parts);
    // Parts are too large to sort, which has some of them on the stack.
    const order = try gpa.dupe([3]i32, regions);
    defer gpa.free(order);
    std.mem.sort([3]i32, order, {}, struct {
        fn isBefore(_: void, a: [3]i32, b: [3]i32) bool {
            return switch (std.mem.order(i32, &upperOf(a), &upperOf(b))) {
                .lt => true,
                .gt => false,
                .eq => std.mem.order(i32, &a, &b) == .lt,
            };
        }
    }.isBefore);
    for (parts, order) |*part, origin| part.* = .{ .origin = origin };
    return parts;
}

pub fn free(gpa: Allocator, parts: []Part) void {
    for (parts) |*part| part.deinit(gpa);
    gpa.free(parts);
}

fn upperOf(ijk: [3]i32) [3]i32 {
    return .{ ijk[0] & ~@as(i32, 4095), ijk[1] & ~@as(i32, 4095), ijk[2] & ~@as(i32, 4095) };
}

/// Adds all parts to the file of a builder. `sides.isInside` tells about the
/// regions that have no values.
pub fn join(builder: *picovdb.Builder, parts: []const Part, sides: anytype) Error!void {
    var next: usize = 0;
    while (next < parts.len) {
        const upper = upperOf(parts[next].origin);
        var end = next;
        while (end < parts.len and std.mem.eql(i32, &upperOf(parts[end].origin), &upper)) end += 1;
        try addUpper(builder, upper, parts[next..end], sides);
        next = end;
    }
}

fn addUpper(builder: *picovdb.Builder, origin: [3]i32, parts: []const Part, sides: anytype) Error!void {
    var children: picovdb.UpperMask = .empty;
    for (parts) |*part| {
        if (!part.isEmpty()) children.set(picovdb.upperCoordToOffset(part.origin));
    }
    if (children.count() == 0) return;
    var state = children;
    for (0..picovdb.UpperMask.bit_length) |slot| {
        const child = picovdb.slotOrigin(origin, @intCast(slot), 7, 5);
        if (sides.isInside(.{ child[0] + 64, child[1] + 64, child[2] + 64 })) state.set(slot);
    }
    try builder.upper(origin, &state.masks, &children.masks);
    const file = builder.file;
    for (parts) |*part| {
        if (part.isEmpty()) continue;
        const lower: u32 = @intCast(file.lowers.items.len);
        try builder.lower(picovdb.upperCoordToOffset(part.origin), &part.state, &part.value);
        const first_value = try builder.nextValue();
        if (part.active > std.math.maxInt(u32) - first_value) return error.GridTooLarge;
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

/// Adds a field to a file as a grid, for tests. `field.valueAt` gives the value
/// of a voxel or null, in the leaves that hold a box of voxels, and
/// `field.isInside` the side of any voxel without a value.
pub fn addField(file: *picovdb.File, values: picovdb.Values, first: [3]i32, last: [3]i32, field: anytype) !void {
    const gpa = std.testing.allocator;
    var area: Area = .{};
    defer area.deinit(gpa);
    var leaves = picovdb.nodesOf(first, last, 3);
    while (leaves.next()) |leaf| try area.add(gpa, leaf, true);
    try area.reserve(gpa);
    const planes = try gpa.alloc(Planes, area.leaves.items.len);
    defer gpa.free(planes);
    const parts = try partsOf(gpa, area.regions.keys());
    defer free(gpa, parts);
    switch (values.format) {
        _ => unreachable,
        inline else => |f| {
            for (planes, area.leaves.items, 0..) |*to, *place, block| {
                area.findAround(place, field);
                to.* = .outside;
                var count: usize = 0;
                for (0..512) |n| {
                    const ijk = picovdb.slotOrigin(place.leaf, @intCast(n), 0, 3);
                    const bit = @as(u64, 1) << @intCast(n & 63);
                    if (field.valueAt(ijk)) |value| {
                        to.stored[n >> 6] |= bit;
                        if (value < 0) to.negative[n >> 6] |= bit;
                        if (value <= 0) to.not_positive[n >> 6] |= bit;
                        storedIn(f, &area, block)[count] = values.store(f, 1, .{value})[0];
                        count += 1;
                    } else if (field.isInside(ijk)) {
                        to.negative[n >> 6] |= bit;
                        to.not_positive[n >> 6] |= bit;
                    }
                }
            }
            for (parts) |*part| try part.fill(f, gpa, &area, planes, values.kind == .distance, field);
        },
    }
    const box = try boxOf(parts);
    var builder: picovdb.Builder = try .init(gpa, file, values, box.min, box.max);
    try join(&builder, parts, field);
    try builder.finish("");
}
