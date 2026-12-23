//! Coarser levels of a grid, each with half the resolution of the one before.
//! Sample i of a level lies on sample 2i of the finer one.

const std = @import("std");
const testing = std.testing;
const picovdb = @import("picovdb.zig");
const color = @import("color.zig");
const LeafMap = @import("leaf_map.zig").LeafMap;

/// A grid that is at most this many voxels across gets no coarser level.
pub const SMALLEST = 128;

/// Adds coarser levels to every grid of a file that has none, until they are
/// small or there are max_levels of them. After an error the file has parts
/// of a level that no grid uses.
pub fn addLevels(gpa: std.mem.Allocator, file: *picovdb.File, max_levels: u32) picovdb.Builder.Error!void {
    return addLevelsAbove(gpa, file, max_levels, SMALLEST);
}

fn addLevelsAbove(gpa: std.mem.Allocator, file: *picovdb.File, max_levels: u32, smallest: i64) picovdb.Builder.Error!void {
    // The next level of every grid, then the one after that, as in a file
    // that was read.
    var first: usize = 0;
    for (0..max_levels) |_| {
        const end = file.grids.items.len;
        if (first == end) break;
        for (first..end) |i| {
            const fine = file.grids.items[i]; // a copy, as the array grows
            if (fine.coarser != picovdb.NONE or across(&fine) <= smallest) continue;
            const level = try coarsen(gpa, file, &fine, i) orelse continue;
            file.grids.items[i].coarser = std.math.cast(u32, file.grids.items.len) orelse return error.GridTooLarge;
            try file.grids.append(gpa, level);
        }
        first = end;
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
fn coarsen(gpa: std.mem.Allocator, file: *picovdb.File, fine: *const picovdb.Grid, index: usize) picovdb.Builder.Error!?picovdb.Grid {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    var level: Level = .{ .fine = .init(file, fine), .map = .{ .arena = arena.allocator() } };
    const values: picovdb.Values = .of(fine);
    switch (values.kind) {
        .distance => {
            // Two samples with the surface between them must both be in the band.
            if (@min(fine.outside, -fine.inside) <= 2) return null;
            try level.addLeaves(Level.addDistances);
            try level.widen(@max(fine.outside, -fine.inside));
            if (!level.sign()) return null;
        },
        else => try level.addLeaves(Level.addDensities),
    }
    var builder = try level.map.write(gpa, file, values, &level) orelse return null;
    builder.grid.value_scale = fine.value_scale; // not rounded again
    // Those of the finer grid, then its own.
    const channels = file.channels.items.len;
    for (0..channels) |i| {
        if (file.channels.items[i].grid != index) continue;
        var channel = try file.channels.items[i].like(gpa, file.grids.items.len, file.uppers.items[builder.grid.upper_start].tile_base);
        errdefer channel.deinit(gpa);
        try file.channels.append(gpa, channel);
    }
    if (fine.colors != picovdb.NONE) try level.paint(&builder);
    var own = channels;
    for (0..channels) |i| {
        if (file.channels.items[i].grid != index) continue;
        const from = &file.channels.items[i];
        const to = &file.channels.items[own];
        own += 1;
        try level.visit(&builder, Carry{ .gpa = gpa, .from = from, .to = to });
    }
    return builder.grid;
}

const Level = struct {
    fine: picovdb.Accessor,
    map: LeafMap,

    pub fn isInside(self: *Level, ijk: [3]i32) bool {
        return self.fine.getValue(.{ ijk[0] *| 2, ijk[1] *| 2, ijk[2] *| 2 }) < 0;
    }

    /// Calls add for each leaf of the finer grid, with its first voxel, values
    /// and active voxels. A constant slot with a value counts as leaves.
    fn addLeaves(self: *Level, comptime add: fn (*Level, [3]i32, *const [512]f32, picovdb.LeafMask) std.mem.Allocator.Error!void) !void {
        const file = self.fine.file;
        const grid = self.fine.grid;
        for (file.roots.items[grid.upper_start..][0..grid.upper_count], file.uppers.items[grid.upper_start..][0..grid.upper_count]) |root, *upper| {
            const upper_origin = picovdb.keyToCoord(root.key);
            var tiles: Tiles = .init(&upper.words, upper.tile_base);
            while (tiles.next()) |tile| {
                const values: [512]f32 = @splat(file.getValue(grid, tile.index));
                const origin = picovdb.slotOrigin(upper_origin, tile.slot, 7, 5);
                for (0..picovdb.LowerMask.bit_length) |slot| try add(self, picovdb.slotOrigin(origin, @intCast(slot), 3, 4), &values, .full);
            }
            for (file.lowers.items[upper.lower_base..][0..picovdb.countWords(&upper.words).children]) |*lower| {
                const lower_origin = picovdb.slotOrigin(upper_origin, lower.slot, 7, 5);
                tiles = .init(&lower.words, lower.tile_base);
                while (tiles.next()) |tile| {
                    const values: [512]f32 = @splat(file.getValue(grid, tile.index));
                    try add(self, picovdb.slotOrigin(lower_origin, tile.slot, 3, 4), &values, .full);
                }
                for (file.leaves.items[lower.leaf_base..][0..picovdb.countWords(&lower.words).children]) |*leaf| {
                    var active: picovdb.LeafMask = undefined;
                    for (&active.masks, leaf.words) |*mask, word| mask.* = word.value;
                    var values: [512]f32 = undefined;
                    var index = leaf.value_base;
                    var it = active.iterator(.{});
                    while (it.next()) |n| : (index += 1) values[n] = file.getValue(grid, index);
                    try add(self, picovdb.slotOrigin(lower_origin, leaf.slot, 3, 4), &values, active);
                }
            }
        }
    }

    /// Takes every second sample, in voxels of this level. The narrow band
    /// that this gives has half the width.
    fn addDistances(self: *Level, origin: [3]i32, values: *const [512]f32, active: picovdb.LeafMask) !void {
        const leaf = try self.map.getOrAdd(half(origin), std.math.inf(f32));
        var it = active.iterator(.{});
        while (it.next()) |n| {
            if (n & 0o111 != 0) continue; // x, y or z is odd
            const to = picovdb.leafCoordToOffset(half(picovdb.slotOrigin(origin, @intCast(n), 0, 3)));
            leaf.values[to] = values[n] / 2;
            leaf.active.set(to);
        }
    }

    /// Works out the distances from half the limit up to it, going outward
    /// from the samples. These voxels don't become active yet, and their
    /// distances have no sign.
    fn widen(self: *Level, limit: f32) !void {
        const arena = self.map.arena;
        var front: std.ArrayList([3]i32) = .empty;
        var next: std.ArrayList([3]i32) = .empty;
        var it = self.map.leaves.iterator();
        while (it.next()) |entry| {
            var samples = entry.value_ptr.*.active.iterator(.{});
            while (samples.next()) |n| try front.append(arena, picovdb.slotOrigin(entry.key_ptr.*, @intCast(n), 0, 3));
        }
        // A distance can still shrink after its neighbors used it, so they
        // follow again until nothing changes.
        while (front.items.len > 0) {
            next.clearRetainingCapacity();
            for (front.items) |ijk| {
                for (0..3) |axis| {
                    for ([2]i32{ -1, 1 }) |step| {
                        var at = ijk;
                        at[axis] += step;
                        const n = picovdb.leafCoordToOffset(at);
                        const leaf = self.map.get(at);
                        if (leaf != null and leaf.?.active.isSet(n)) continue;
                        const distance = self.distanceFrom(at);
                        if (distance >= limit or leaf != null and distance > leaf.?.values[n] - 1e-4) continue;
                        const to = leaf orelse try self.map.getOrAdd(at, std.math.inf(f32));
                        to.values[n] = distance;
                        try next.append(arena, at);
                    }
                }
            }
            std.mem.swap(std.ArrayList([3]i32), &front, &next);
        }
    }

    /// The distance at a voxel from those of its neighbors: the one that makes
    /// the slope of the field 1.
    fn distanceFrom(self: *const Level, ijk: [3]i32) f32 {
        var near: [3]f32 = undefined;
        for (&near, 0..) |*distance, axis| {
            var below = ijk;
            var above = ijk;
            below[axis] -= 1;
            above[axis] += 1;
            distance.* = @min(self.distanceAt(below), self.distanceAt(above));
        }
        std.mem.sort(f32, &near, {}, std.sort.asc(f32));
        const a, const b, const c = near;
        var distance = a + 1;
        if (distance > b) distance = (a + b + @sqrt(2 - (a - b) * (a - b))) / 2;
        if (distance > c) {
            const sum = a + b + c;
            distance = (sum + @sqrt(sum * sum - 3 * (a * a + b * b + c * c - 1))) / 3;
        }
        return distance;
    }

    fn distanceAt(self: *const Level, ijk: [3]i32) f32 {
        const leaf = self.map.get(ijk) orelse return std.math.inf(f32);
        return @abs(leaf.values[picovdb.leafCoordToOffset(ijk)]);
    }

    /// Gives the other voxels of each leaf the sign of the finer grid. Those
    /// that widen reached become active. Returns false if no voxel is inside:
    /// every part was thinner than a voxel.
    fn sign(self: *Level) bool {
        const outside = self.fine.grid.outside;
        const inside = self.fine.grid.inside;
        var any_inside = false;
        var it = self.map.leaves.iterator();
        while (it.next()) |entry| {
            const leaf = entry.value_ptr.*;
            for (&leaf.values, 0..) |*value, n| {
                if (!leaf.active.isSet(n)) {
                    const background, const signed = if (self.isInside(picovdb.slotOrigin(entry.key_ptr.*, @intCast(n), 0, 3))) .{ inside, -value.* } else .{ outside, value.* };
                    const in_band = @abs(signed) < @abs(background);
                    leaf.active.setValue(n, in_band);
                    value.* = if (in_band) signed else background;
                }
                any_inside = any_inside or value.* < 0;
            }
        }
        return any_inside;
    }

    /// Gives each surface voxel the mean color of the eight voxels that it
    /// covers. At least one of them is on the surface too, as the corners of
    /// the cell are samples of the finer grid.
    fn paint(self: *Level, builder: *picovdb.Builder) !void {
        try self.visit(builder, Paint{ .colors = try builder.paint() });
    }

    const Paint = struct {
        colors: []picovdb.Color,

        fn visit(self: Paint, level: *Level, voxel: Voxel) !void {
            if (voxel.surface) |i| self.colors[i] = level.colorAt(voxel.ijk);
        }
    };

    const Voxel = struct {
        ijk: [3]i32,
        /// Its index among the surface voxels of the level, if it is one.
        surface: ?u32,
    };

    /// Calls `visitor.visit` for each voxel of the level that has a value, in
    /// the order of the values. A constant slot counts as its first voxel.
    fn visit(self: *Level, builder: *const picovdb.Builder, visitor: anytype) !void {
        const file = builder.file;
        const start = builder.grid.upper_start;
        for (file.roots.items[start..], file.uppers.items[start..]) |root, *upper| {
            const upper_origin = picovdb.keyToCoord(root.key);
            var tiles: Tiles = .init(&upper.words, upper.tile_base);
            while (tiles.next()) |tile| try visitor.visit(self, .{ .ijk = picovdb.slotOrigin(upper_origin, tile.slot, 7, 5), .surface = null });
            for (file.lowers.items[upper.lower_base..][0..picovdb.countWords(&upper.words).children]) |*lower| {
                const lower_origin = picovdb.slotOrigin(upper_origin, lower.slot, 7, 5);
                tiles = .init(&lower.words, lower.tile_base);
                while (tiles.next()) |tile| try visitor.visit(self, .{ .ijk = picovdb.slotOrigin(lower_origin, tile.slot, 3, 4), .surface = null });
                for (file.leaves.items[lower.leaf_base..][0..picovdb.countWords(&lower.words).children]) |*leaf| {
                    const origin = picovdb.slotOrigin(lower_origin, leaf.slot, 3, 4);
                    var next = leaf.surface_base;
                    for (leaf.words, 0..) |word, w| {
                        var bits = word.value;
                        while (bits != 0) : (bits &= bits - 1) {
                            const on_surface = word.state & bits & -%bits != 0;
                            try visitor.visit(self, .{ .ijk = picovdb.slotOrigin(origin, @intCast(w * 32 + @ctz(bits)), 0, 3), .surface = if (on_surface) next else null });
                            next += @intFromBool(on_surface);
                        }
                    }
                }
            }
        }
    }

    /// The indices of the voxels that a surface voxel covers and that are on
    /// the surface of the finer grid.
    fn covered(self: *Level, ijk: [3]i32) struct { [8]u32, u32 } {
        var indices: [8]u32 = undefined;
        var count: u32 = 0;
        for (0..8) |corner| {
            _ = self.fine.get(picovdb.slotOrigin(.{ ijk[0] * 2, ijk[1] * 2, ijk[2] * 2 }, @intCast(corner), 0, 1));
            indices[count] = self.fine.surfaceIndex() orelse continue;
            count += 1;
        }
        return .{ indices, count };
    }

    fn colorAt(self: *Level, ijk: [3]i32) picovdb.Color {
        const fine = self.fine.grid;
        // Light adds up, so the mean is of linear colors. Bare voxels don't
        // darken it, they make the paint thinner.
        var light: @Vector(3, f32) = @splat(0);
        var paint_sum: f32 = 0;
        const indices, const count = self.covered(ijk);
        for (indices[0..count]) |index| {
            const r, const g, const b, const a = self.fine.file.colorsOf(fine, index, 1)[0];
            const alpha = @as(f32, @floatFromInt(a)) / 255;
            light += @Vector(3, f32){ color.LINEAR[r], color.LINEAR[g], color.LINEAR[b] } * @as(@Vector(3, f32), @splat(alpha));
            paint_sum += alpha;
        }
        if (paint_sum == 0) return @splat(0);
        light /= @splat(paint_sum);
        return .{ color.toSrgb(light[0]), color.toSrgb(light[1]), color.toSrgb(light[2]), @intFromFloat(@round(paint_sum / @as(f32, @floatFromInt(count)) * 255)) };
    }

    /// Averages each sample with its neighbors, which count half as much per
    /// axis. This keeps the total density of the grid.
    fn addDensities(self: *Level, origin: [3]i32, values: *const [512]f32, active: picovdb.LeafMask) !void {
        const background = self.fine.grid.outside;
        // An even voxel adds to one sample per axis, an odd one to two. So the
        // leaf adds to five samples per axis.
        var sums: [5][5][5]f32 = @splat(@splat(@splat(0)));
        var reached: [5][5][5]bool = @splat(@splat(@splat(false)));
        var it = active.iterator(.{});
        while (it.next()) |n| {
            const x, const y, const z = .{ n >> 6, (n >> 3) & 7, n & 7 };
            const part = (values[n] - background) / @as(f32, @floatFromInt(@as(u32, 8) << @intCast(@popCount(n & 0o111))));
            for (x / 2..(x + 1) / 2 + 1) |i| {
                for (y / 2..(y + 1) / 2 + 1) |j| {
                    for (z / 2..(z + 1) / 2 + 1) |k| {
                        sums[i][j][k] += part;
                        reached[i][j][k] = true;
                    }
                }
            }
        }
        const start = half(origin);
        for (sums, reached, 0..) |plane, plane_reached, i| {
            for (plane, plane_reached, 0..) |row, row_reached, j| {
                for (row, row_reached, 0..) |sum, is_reached, k| {
                    if (!is_reached) continue;
                    const at: [3]i32 = .{ start[0] + @as(i32, @intCast(i)), start[1] + @as(i32, @intCast(j)), start[2] + @as(i32, @intCast(k)) };
                    const leaf = try self.map.getOrAdd(at, background);
                    const to = picovdb.leafCoordToOffset(at);
                    leaf.values[to] += sum;
                    leaf.active.set(to);
                }
            }
        }
    }
};

fn half(ijk: [3]i32) [3]i32 {
    return .{ ijk[0] >> 1, ijk[1] >> 1, ijk[2] >> 1 };
}

/// Gives the voxels of a level what the finer grid has in one of its channels.
/// Nothing is known about the numbers, so they are not averaged: a voxel gets
/// those of one that it covers, or zeros.
const Carry = struct {
    gpa: std.mem.Allocator,
    from: *const picovdb.Channel,
    to: *picovdb.Channel,

    fn visit(self: Carry, level: *Level, voxel: Level.Voxel) !void {
        if (self.to.on == .surface and voxel.surface == null) return;
        const index: ?u32 = if (self.to.on == .surface) index: {
            const indices, const count = level.covered(voxel.ijk);
            break :index if (count > 0) indices[0] else null;
        } else index: {
            const found = level.fine.get(.{ voxel.ijk[0] *| 2, voxel.ijk[1] *| 2, voxel.ijk[2] *| 2 }).index;
            break :index if (found < 2) null else found;
        };
        const to = try self.to.data.addManyAsSlice(self.gpa, self.to.size());
        if (index) |i| @memcpy(to, self.from.run(i, 1)) else @memset(to, 0);
    }
};

/// The constant slots of a node that have a value.
const Tiles = struct {
    words: []const picovdb.MaskWord,
    index: u32,
    word: u32 = 0,
    bits: u32,

    fn init(words: []const picovdb.MaskWord, base: u32) Tiles {
        return .{ .words = words, .index = base, .bits = words[0].value & ~words[0].state };
    }

    fn next(self: *Tiles) ?struct { slot: u32, index: u32 } {
        while (self.bits == 0) {
            self.word += 1;
            if (self.word >= self.words.len) return null;
            self.bits = self.words[self.word].value & ~self.words[self.word].state;
        }
        defer {
            self.bits &= self.bits - 1;
            self.index += 1;
        }
        return .{ .slot = self.word * 32 + @ctz(self.bits), .index = self.index };
    }
};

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
        try addLevelsAbove(gpa, &file, 10, 32);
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
        try addLevelsAbove(gpa, &file, 1, 32);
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
    try addLevelsAbove(gpa, &file, 1, 32);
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
    try addLevelsAbove(gpa, &file, 1, 32);
    try testing.expectEqual(2, file.grids.items.len);
    var totals: [2]f64 = undefined;
    for (&totals, file.grids.items) |*total, *grid| {
        total.* = 0;
        var constants: u32 = 0;
        for (file.uppers.items[grid.upper_start..][0..grid.upper_count]) |*upper| {
            for (file.lowers.items[upper.lower_base..][0..picovdb.countWords(&upper.words).children]) |*lower| {
                var tiles: Tiles = .init(&lower.words, lower.tile_base);
                while (tiles.next()) |tile| : (constants += 1) total.* += 512 * file.getValue(grid, tile.index);
                const counts = picovdb.countWords(&lower.words);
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

    try addLevelsAbove(gpa, &file, 1, 32);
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
        for ([_]picovdb.Voxels{ .active, .surface }) |on| {
            const like: picovdb.Channel = .{ .grid = 0, .name = "place", .on = on, .format = .f32, .components = 3 };
            var own = try like.like(gpa, i, first);
            errdefer own.deinit(gpa);
            var level: Level = .{ .fine = undefined, .map = undefined };
            var count: u32 = 0;
            try level.visit(&.{ .gpa = gpa, .file = &file, .values = .of(grid), .grid = grid.*, .surface = 0 }, Places{ .channel = &own, .shift = @floatFromInt(i * 1000), .count = &count });
            try testing.expect(count > 10_000);
            try file.channels.append(gpa, own);
        }
    }
    try addLevelsAbove(gpa, &file, 1, 32);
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

/// Gives each voxel of a channel its place.
const Places = struct {
    channel: *picovdb.Channel,
    shift: f32,
    count: *u32,

    fn visit(self: Places, _: *Level, voxel: Level.Voxel) !void {
        if (self.channel.on == .surface and voxel.surface == null) return;
        var place: [3]f32 = undefined;
        for (&place, voxel.ijk) |*to, v| to.* = @as(f32, @floatFromInt(v)) + self.shift;
        try self.channel.data.appendSlice(testing.allocator, std.mem.asBytes(&place));
        self.count.* += 1;
    }
};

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
    try addLevelsAbove(gpa, &file, 0, 32);
    try testing.expectEqual(4, file.grids.items.len);
    try addLevelsAbove(gpa, &file, 10, 32);
    const coarser = [_]u32{ 4, picovdb.NONE, 5, picovdb.NONE, 6, picovdb.NONE, picovdb.NONE };
    try testing.expectEqual(coarser.len, file.grids.items.len);
    for (coarser, file.grids.items) |expected, grid| try testing.expectEqual(expected, grid.coarser);

    const file_format = @import("file.zig");
    const bytes = try file_format.encode(gpa, &file, .gzip);
    defer gpa.free(bytes);
    var read = try file_format.decode(gpa, bytes);
    defer read.deinit(gpa);
    try file_format.expectSameFile(&file, &read);
    try addLevelsAbove(gpa, &read, 10, 32);
    try file_format.expectSameFile(&file, &read);
}
