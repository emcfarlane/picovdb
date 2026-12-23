//! Smooths distances. A voxel gets the mean of those around it, which moves the
//! surface to where it bends less. The values are then no longer distances, so
//! some passes pull them back: at the surface each value is divided by the
//! slope, which keeps where it crosses zero, and further out it follows from
//! the voxels nearer to the surface.
//!
//! No grid holds distances exactly, and a brush smooths many times a second.
//! To pull all voxels every time would move the surface around a brush that is
//! held still. So a pass leaves out what it would do to the values before,
//! by as much as the brush leaves them alone.

const std = @import("std");
const testing = std.testing;
const Allocator = std.mem.Allocator;
const picovdb = @import("picovdb.zig");
const lesser = picovdb.lesser;
const greater = picovdb.greater;
const Dab = @import("model.zig").Dab;

/// More passes don't make better distances, and move the surface more.
pub const PASSES = 3;
/// Voxels further from a brush than this keep their value, as a pass takes a
/// change one voxel further.
pub const REACH = PASSES;
/// Values further from zero than this follow from the others. The mean of one
/// that is nearer has nothing from beyond a band of 3.
pub const FURTHEST = 1.3;

/// How much a brush smooths each of n voxels, from 0 to 1: most in the middle
/// of a dab, and nothing at its end.
pub fn weights(comptime n: comptime_int, dabs: []const Dab, strength: f32, at: [3]@Vector(n, f32)) @Vector(n, f32) {
    const one: @Vector(n, f32) = @splat(1);
    var nearest = one;
    for (dabs) |*dab| nearest = lesser(n, nearest, one + dab.distance(n, at) / @as(@Vector(n, f32), @splat(dab.radius)));
    const rest = one - nearest * nearest;
    return rest * rest * @as(@Vector(n, f32), @splat(strength));
}

/// Four times the mean of a voxel and its neighbors on an axis. It counts twice.
pub fn blend(comptime n: comptime_int, below: @Vector(n, f32), value: @Vector(n, f32), above: @Vector(n, f32)) @Vector(n, f32) {
    return below + value + value + above;
}

/// If the surface passes between a voxel and one of its neighbors, which are
/// the one below and the one above it on each axis.
pub fn isNear(comptime n: comptime_int, value: @Vector(n, f32), around: *const [3][2]@Vector(n, f32)) @Vector(n, bool) {
    const zero: @Vector(n, f32) = @splat(0);
    var near = value == zero;
    for (around) |pair| for (pair) |other| {
        near = near | ((other < zero) != (value < zero));
    };
    return near;
}

/// What a value lacks to be a distance, going by its neighbors.
pub fn pull(comptime n: comptime_int, value: @Vector(n, f32), around: *const [3][2]@Vector(n, f32)) @Vector(n, f32) {
    const Many = @Vector(n, f32);
    const zero: Many = @splat(0);
    const one: Many = @splat(1);
    const side = @select(f32, value > zero, one, -one);
    var slope = zero;
    var rise = zero;
    for (around) |pair| {
        const across = (pair[1] - pair[0]) * @as(Many, @splat(0.5));
        slope += across * across;
        // Only the neighbors nearer to the surface count.
        const most = greater(n, greater(n, side * (value - pair[0]), side * (value - pair[1])), zero);
        rise += most * most;
    }
    // At an edge the slope says little.
    const at_surface = value / lesser(n, greater(n, @sqrt(slope), @splat(0.7)), @splat(1.4)) - value;
    const further = value / @sqrt(value * value + one) * (one - @sqrt(rise));
    return @select(f32, isNear(n, value, around), at_surface, further);
}

/// What a pass leaves out: the pull on the value before, by as much as the
/// brush leaves it alone. A value at the end of the band may be any distance
/// from there on, so only a pull to the surface counts.
pub fn restOf(comptime n: comptime_int, value: @Vector(n, f32), before: @Vector(n, f32), weight: @Vector(n, f32), outside: f32, inside: f32) @Vector(n, f32) {
    const zero: @Vector(n, f32) = @splat(0);
    var rest = @select(f32, value >= @as(@Vector(n, f32), @splat(outside)), lesser(n, before, zero), before);
    rest = @select(f32, value <= @as(@Vector(n, f32), @splat(inside)), greater(n, before, zero), rest);
    return rest * (@as(@Vector(n, f32), @splat(1)) - weight);
}

pub fn step(comptime n: comptime_int, value: @Vector(n, f32), around: *const [3][2]@Vector(n, f32), rest: @Vector(n, f32), outside: f32, inside: f32) @Vector(n, f32) {
    const next = value + (pull(n, value, around) - rest) * @as(@Vector(n, f32), @splat(0.5));
    return lesser(n, greater(n, next, @splat(inside)), @splat(outside));
}

pub const Block = [512]f32;

/// The leaves of a region that a brush smooths or moves, with a border of one leaf. The
/// values at the end of the border are wrong, but each pass takes that only one
/// voxel further.
pub const Tile = struct {
    /// The block of each leaf, or a side. One more leaf around the border has
    /// nothing in it.
    blocks: std.ArrayList(u32) = .empty,
    values: std.ArrayList(Block) = .empty,
    next: std.ArrayList(Block) = .empty,
    /// What the passes need to know about each voxel besides its value.
    rest: std.ArrayList(Block) = .empty,
    /// The blocks to change. The others are only read.
    work: std.ArrayList(Work) = .empty,

    pub const SIDE = 20;
    pub const OUTSIDE = std.math.maxInt(u32);
    pub const INSIDE = OUTSIDE - 1;
    pub const Work = struct { place: u32, block: u32 };

    const Eight = @Vector(8, f32);
    /// A leaf with a border of one voxel.
    const Wide = [10 * 10 * 10]f32;

    pub fn deinit(self: *Tile, gpa: Allocator) void {
        self.blocks.deinit(gpa);
        self.values.deinit(gpa);
        self.next.deinit(gpa);
        self.rest.deinit(gpa);
        self.work.deinit(gpa);
    }

    pub fn clearRetainingCapacity(self: *Tile) void {
        self.blocks.clearRetainingCapacity();
        self.values.clearRetainingCapacity();
        self.rest.clearRetainingCapacity();
        self.work.clearRetainingCapacity();
    }

    /// Starts with all leaves outside.
    pub fn reset(self: *Tile, gpa: Allocator) Allocator.Error!void {
        self.clearRetainingCapacity();
        try self.blocks.appendNTimes(gpa, OUTSIDE, SIDE * SIDE * SIDE);
    }

    /// Where a leaf is in blocks, from -1 to 16 leaves from the first one of the region.
    pub fn placeOf(leaf: [3]i32) u32 {
        return @intCast(((leaf[0] + 2) * SIDE + leaf[1] + 2) * SIDE + leaf[2] + 2);
    }

    /// The first voxel of the leaf at a place, from that of the region.
    pub fn leafAt(region: [3]i32, place: u32) [3]i32 {
        var leaf = region;
        for (&leaf, [3]u32{ place / (SIDE * SIDE), place / SIDE % SIDE, place % SIDE }) |*v, at| v.* += (@as(i32, @intCast(at)) - 2) * 8;
        return leaf;
    }

    /// The places next to one, and itself: z counts fastest, then y, then x.
    pub fn around(place: u32) [27]u32 {
        var places: [27]u32 = undefined;
        for (&places, 0..) |*to, i| {
            const n: u32 = @intCast(i);
            to.* = place + n / 9 * SIDE * SIDE + n / 3 % 3 * SIDE + n % 3 - (SIDE * SIDE + SIDE + 1);
        }
        return places;
    }

    /// Smooths the work. `region` is the first voxel of the region.
    pub fn smooth(self: *Tile, gpa: Allocator, region: [3]i32, dabs: []const Dab, strength: f32, outside: f32, inside: f32) Allocator.Error!void {
        try self.rest.resize(gpa, self.values.items.len);
        try self.prepare(gpa);
        var wide: Wide = undefined;
        for (self.work.items) |work| {
            self.widen(work.place, outside, inside, &wide);
            first(&wide, leafAt(region, work.place), dabs, strength, outside, inside, &self.next.items[work.block], &self.rest.items[work.block]);
        }
        std.mem.swap(std.ArrayList(Block), &self.values, &self.next);
        self.passes(step, outside, inside);
    }

    /// Makes sure that the blocks that are only read are in `next` too.
    pub fn prepare(self: *Tile, gpa: Allocator) Allocator.Error!void {
        try self.next.resize(gpa, self.values.items.len);
        @memcpy(self.next.items, self.values.items);
    }

    /// Each pass gives a voxel the value that `next_value` works out from it,
    /// its neighbors and `rest`.
    pub fn passes(self: *Tile, comptime next_value: anytype, outside: f32, inside: f32) void {
        var wide: Wide = undefined;
        for (0..PASSES) |_| {
            for (self.work.items) |work| {
                self.widen(work.place, outside, inside, &wide);
                const next = &self.next.items[work.block];
                const rest = &self.rest.items[work.block];
                for (0..64) |row| {
                    const at = rowOf(row);
                    next[row * 8 ..][0..8].* = next_value(8, wide[at..][0..8].*, &neighbors(&wide, at), rest[row * 8 ..][0..8].*, outside, inside);
                }
            }
            std.mem.swap(std.ArrayList(Block), &self.values, &self.next);
        }
    }

    /// Writes the smoothed values of a leaf, and what the passes leave out.
    fn first(wide: *const Wide, leaf: [3]i32, dabs: []const Dab, strength: f32, outside: f32, inside: f32, next: *Block, rest: *Block) void {
        // One axis after the other.
        var along_z: [10 * 10]Eight = undefined;
        for (&along_z, 0..) |*to, row| to.* = blend(8, wide[row * 10 ..][0..8].*, wide[row * 10 + 1 ..][0..8].*, wide[row * 10 + 2 ..][0..8].*);
        var along_y: [10 * 8]Eight = undefined;
        for (&along_y, 0..) |*to, i| {
            const row = i / 8 * 10 + i % 8;
            to.* = blend(8, along_z[row], along_z[row + 1], along_z[row + 2]);
        }
        for (0..64) |row| {
            const mean = blend(8, along_y[row], along_y[row + 8], along_y[row + 16]) * @as(Eight, @splat(1.0 / 64.0));
            const at = rowOf(row);
            const value: Eight = wide[at..][0..8].*;
            const z: Eight = .{ 0, 1, 2, 3, 4, 5, 6, 7 };
            const weight = weights(8, dabs, strength, .{
                @splat(@floatFromInt(leaf[0] + @as(i32, @intCast(row / 8)))),
                @splat(@floatFromInt(leaf[1] + @as(i32, @intCast(row % 8)))),
                @as(Eight, @splat(@floatFromInt(leaf[2]))) + z,
            });
            next[row * 8 ..][0..8].* = smoothed(8, value, mean, &neighbors(wide, at), weight);
            rest[row * 8 ..][0..8].* = restOf(8, value, pull(8, value, &neighbors(wide, at)), weight, outside, inside);
        }
    }

    fn rowOf(row: usize) usize {
        return ((row / 8 + 1) * 10 + row % 8 + 1) * 10 + 1;
    }

    fn neighbors(wide: *const Wide, at: usize) [3][2]Eight {
        var pairs: [3][2]Eight = undefined;
        for (&pairs, [3]usize{ 100, 10, 1 }) |*pair, away| pair.* = .{ wide[at - away ..][0..8].*, wide[at + away ..][0..8].* };
        return pairs;
    }

    fn widen(self: *const Tile, place: u32, outside: f32, inside: f32, wide: *Wide) void {
        const sides = [2]Block{ @splat(outside), @splat(inside) };
        var blocks: [27]*const Block = undefined;
        for (&blocks, around(place)) |*to, from| to.* = switch (self.blocks.items[from]) {
            OUTSIDE => &sides[0],
            INSIDE => &sides[1],
            else => |block| &self.values.items[block],
        };
        for (0..10) |x| for (0..10) |y| {
            const near = blocks[((x + 7) / 8 * 3 + (y + 7) / 8) * 3 ..][0..3];
            const from = ((x + 7) % 8 * 8 + (y + 7) % 8) * 8;
            const row = wide[(x * 10 + y) * 10 ..][0..10];
            row[0] = near[0][from + 7];
            row[1..9].* = near[1][from..][0..8].*;
            row[9] = near[2][from];
        };
    }
};

/// A value before the passes, from the mean around it.
pub fn smoothed(comptime n: comptime_int, value: @Vector(n, f32), mean: @Vector(n, f32), around: *const [3][2]@Vector(n, f32), weight: @Vector(n, f32)) @Vector(n, f32) {
    const counts = (@abs(value) < @as(@Vector(n, f32), @splat(FURTHEST))) | isNear(n, value, around);
    return @select(f32, counts, value + weight * (mean - value), value);
}

/// 32³ voxels around the origin, all of them under the brush or none.
const Box = struct {
    tile: Tile = .{},

    const REGION = [3]i32{ -64, -64, -64 };

    fn init(distance: anytype) !Box {
        var self: Box = .{};
        errdefer self.deinit();
        try self.tile.reset(testing.allocator);
        for (0..64) |i| {
            const n: i32 = @intCast(i);
            const leaf = [3]i32{ @divFloor(n, 16) * 8 - 16, @mod(@divFloor(n, 4), 4) * 8 - 16, @mod(n, 4) * 8 - 16 };
            const place = Tile.placeOf(.{ @divExact(leaf[0] + 64, 8), @divExact(leaf[1] + 64, 8), @divExact(leaf[2] + 64, 8) });
            try testing.expectEqual(leaf, Tile.leafAt(REGION, place));
            const block: u32 = @intCast(i);
            self.tile.blocks.items[place] = block;
            try self.tile.work.append(testing.allocator, .{ .place = place, .block = block });
            const values = try self.tile.values.addOne(testing.allocator);
            for (values, 0..) |*value, v| value.* = std.math.clamp(distance.at(pointOf(leaf, v)), -3, 3);
        }
        return self;
    }

    fn deinit(self: *Box) void {
        self.tile.deinit(testing.allocator);
    }

    fn pointOf(leaf: [3]i32, voxel: usize) [3]f32 {
        return .{ @floatFromInt(leaf[0] + @as(i32, @intCast(voxel / 64))), @floatFromInt(leaf[1] + @as(i32, @intCast(voxel / 8 % 8))), @floatFromInt(leaf[2] + @as(i32, @intCast(voxel % 8))) };
    }

    fn smooth(self: *Box, times: usize, radius: f32) !void {
        const dab: Dab = .{ .from = @splat(0), .to = @splat(0), .radius = radius };
        for (0..times) |_| try self.tile.smooth(testing.allocator, REGION, &.{dab}, 1, 3, -3);
    }

    /// The mean distance of the surface from the origin.
    fn radiusOf(self: *const Box) f32 {
        var sum: f32 = 0;
        var count: f32 = 0;
        for (self.tile.work.items) |work| {
            const leaf = Tile.leafAt(REGION, work.place);
            for (self.tile.values.items[work.block], 0..) |value, v| {
                if (@abs(value) > 0.7) continue;
                sum += Ball.at(.{ .radius = 0 }, pointOf(leaf, v)) - value;
                count += 1;
            }
        }
        return sum / count;
    }

    /// The furthest that a value nearer than 2 to the surface is from a distance.
    fn worst(self: *const Box, distance: anytype) f32 {
        var most: f32 = 0;
        for (self.tile.work.items) |work| {
            const leaf = Tile.leafAt(REGION, work.place);
            for (self.tile.values.items[work.block], 0..) |value, v| {
                const p = pointOf(leaf, v);
                // The end of the box is next to nothing.
                if (@max(@abs(p[0]), @max(@abs(p[1]), @abs(p[2]))) > 10 or @abs(distance.at(p)) > 2) continue;
                most = @max(most, @abs(value - distance.at(p)));
            }
        }
        return most;
    }
};

const Ball = struct {
    radius: f32,
    noise: ?std.Random = null,

    fn at(self: Ball, p: [3]f32) f32 {
        const away = @sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]) - self.radius;
        return if (self.noise) |random| away + 2 * random.float(f32) - 1 else away;
    }
};

test "a brush fades to nothing at its end" {
    const dabs = [_]Dab{
        .{ .from = .{ 0, 0, 0 }, .to = .{ 10, 0, 0 }, .radius = 4 },
        .{ .from = .{ 5, 0, 0 }, .to = .{ 5, 0, 0 }, .radius = 2 },
    };
    const x: @Vector(8, f32) = .{ -5, -4, -3.9, -2, 0, 5, 10, 13.9 };
    const weight: [8]f32 = weights(8, &dabs, 0.5, .{ x, @splat(0), @splat(0) });
    for ([_]f32{ 0, 0, 0.0012, 0.2813, 0.5, 0.5, 0.5, 0.0012 }, weight) |expected, actual| try testing.expectApproxEqAbs(expected, actual, 1e-4);
}

test "a flat wall stays where it is" {
    const Wall = struct {
        normal: [3]f32,

        fn at(self: @This(), p: [3]f32) f32 {
            return p[0] * self.normal[0] + p[1] * self.normal[1] + p[2] * self.normal[2] + 0.3;
        }
    };
    for ([_][3]f32{ .{ 0, 0, 1 }, .{ 0.6, 0, -0.8 }, .{ 2.0 / 7.0, 3.0 / 7.0, 6.0 / 7.0 }, @splat(@sqrt(1.0 / 3.0)) }) |normal| {
        const wall: Wall = .{ .normal = normal };
        var box: Box = try .init(wall);
        defer box.deinit();
        try box.smooth(20, 9);
        try testing.expect(box.worst(wall) < 1e-3);
    }
}

test "a ball shrinks as fast as it bends" {
    var box: Box = try .init(Ball{ .radius = 9 });
    defer box.deinit();
    try box.smooth(30, 1000);
    // Each call moves the surface in by half of 1 / radius. The passes add a little.
    const radius = box.radiusOf();
    try testing.expectApproxEqAbs(@sqrt(81.0 - 30.0), radius, 0.3);
    try testing.expect(box.worst(Ball{ .radius = radius }) < 0.2);
}

test "a rough surface gets smooth" {
    var prng: std.Random.DefaultPrng = .init(1);
    var box: Box = try .init(Ball{ .radius = 9, .noise = prng.random() });
    defer box.deinit();
    const ball: Ball = .{ .radius = 9 };
    try testing.expect(box.worst(ball) > 0.9);
    try box.smooth(4, 1000);
    try testing.expect(box.worst(ball) < 0.6);
}
