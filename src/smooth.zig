//! Smooths distances. A voxel gets the mean of those around it, which moves the
//! surface to where it bends less. The values are then no longer distances, so
//! some passes pull them back: at the surface each value is divided by the
//! slope, which keeps where it crosses zero, and further out it follows from
//! the voxels nearer to the surface.
//!
//! The mean only takes off ridges and fills dents that are a few voxels wide.
//! With a radius over 12 voxels, a brush also moves the surface as melt.zig
//! finds, before the passes. That does the same to wider ones.
//!
//! No grid holds distances exactly, and a brush smooths many times a second.
//! To pull all voxels every time would move the surface around a brush that is
//! held still. So a pass leaves out what it would do to the values before,
//! by as much as the brush leaves them alone.

const std = @import("std");
const testing = std.testing;
const Allocator = std.mem.Allocator;
const picovdb = @import("picovdb.zig");
const Jobs = @import("jobs.zig").Jobs;
const areas = @import("area.zig");
const Area = areas.Area;
const Block = areas.Block;
const Eight = areas.Eight;
const lesser = picovdb.lesser;
const greater = picovdb.greater;
const Dab = @import("model.zig").Dab;
const Melt = @import("melt.zig").Melt;
const FacingDab = @import("melt.zig").FacingDab;

/// More passes don't make better distances, and move the surface more.
pub const PASSES = 3;
/// Voxels further from a brush than this keep their value, as a pass takes a
/// change one voxel further.
pub const REACH = PASSES;
/// Values further from zero than this follow from the others. The mean of one
/// that is nearer has nothing from beyond a band of 3.
pub const FURTHEST = 1.3;

/// Returns how much a brush smooths each of n voxels: `strength` in the middle
/// of a dab, and less further out, down to 0 at its radius. Where dabs overlap,
/// the one that does the most counts.
pub fn weights(comptime n: comptime_int, dabs: []const FacingDab, strength: f32, at: [3]@Vector(n, f32)) @Vector(n, f32) {
    var most: @Vector(n, f32) = @splat(0);
    for (dabs) |*dab| most = greater(n, most, dab.fade(n, at));
    return most * @as(@Vector(n, f32), @splat(strength));
}

/// Returns four times the mean of a voxel and its neighbors on an axis, in
/// which the voxel counts twice. The neighbors are added first, so that
/// mirrored voxels get exactly the same value.
pub fn blend(comptime n: comptime_int, below: @Vector(n, f32), value: @Vector(n, f32), above: @Vector(n, f32)) @Vector(n, f32) {
    return (below + above) + (value + value);
}

/// The least and the greatest of the neighbors of a voxel, which are the one
/// below and the one above it on each axis.
fn rangeOf(comptime n: comptime_int, around: *const [3][2]@Vector(n, f32)) [2]@Vector(n, f32) {
    var low = lesser(n, around[0][0], around[0][1]);
    var high = greater(n, around[0][0], around[0][1]);
    for (around[1..]) |pair| {
        low = lesser(n, low, lesser(n, pair[0], pair[1]));
        high = greater(n, high, greater(n, pair[0], pair[1]));
    }
    return .{ low, high };
}

/// If the surface passes between a voxel and one of its neighbors.
pub fn isNear(comptime n: comptime_int, value: @Vector(n, f32), around: *const [3][2]@Vector(n, f32)) @Vector(n, bool) {
    const zero: @Vector(n, f32) = @splat(0);
    const low, const high = rangeOf(n, around);
    // The one that is most likely on the other side.
    const other = @select(f32, value < zero, high, low);
    return (value == zero) | ((other < zero) != (value < zero));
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
        const nearer = lesser(n, side * pair[0], side * pair[1]);
        const most = greater(n, side * value - nearer, zero);
        rise += most * most;
    }
    // At an edge the slope says little.
    const at_surface = value / lesser(n, greater(n, @sqrt(slope), @splat(0.7)), @splat(1.4)) - value;
    const further = pullAway(n, value) * (one - @sqrt(rise));
    return @select(f32, isNear(n, value, around), at_surface, further);
}

/// What pulls a value away from the surface if no neighbor is nearer to it.
fn pullAway(comptime n: comptime_int, value: @Vector(n, f32)) @Vector(n, f32) {
    return value / @sqrt(value * value + @as(@Vector(n, f32), @splat(1)));
}

/// If a voxel and all around it are at the same end of the band. A pass leaves
/// it there if no more than pullAway is left out.
fn isFlat(comptime n: comptime_int, value: @Vector(n, f32), around: *const [3][2]@Vector(n, f32), outside: f32, inside: f32) bool {
    const low, const high = rangeOf(n, around);
    const Many = @Vector(n, f32);
    return @reduce(.And, lesser(n, low, value) >= @as(Many, @splat(outside))) or @reduce(.And, greater(n, high, value) <= @as(Many, @splat(inside)));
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

/// Smooths the work of an area. `melt` finds what a wide brush does, and keeps
/// its memory for the next call.
pub fn apply(gpa: Allocator, area: *Area, melt: *Melt, jobs: Jobs, dabs: []const Dab, strength: f32, outside: f32, inside: f32) Allocator.Error!void {
    try melt.find(gpa, area, jobs, dabs, outside, inside);
    jobs.each(area.work.items.len, Area.PART, First{ .melt = melt, .area = area, .strength = strength, .outside = outside, .inside = inside });
    std.mem.swap(std.ArrayList(Block), &area.values, &area.next);
    // In a flat row, a pass pulls the values away from the surface by
    // `pullAway`. If `rest` takes back no more than that, they stay at the end
    // of the band.
    passes(area, jobs, step, outside, inside, @min(pullAway(1, @splat(outside))[0], -pullAway(1, @splat(inside))[0]));
}

/// Turns the values of the work back into distances. Each pass gives a voxel
/// what `next_value` returns for its value, its neighbors, and its `rest`. The
/// parameters of `next_value` are those of `step`, but what `rest` means is up
/// to it. A row stays as it is if `isFlat` is true for it and no `rest` in it
/// is further from 0 than `most`.
pub fn passes(area: *Area, jobs: Jobs, comptime next_value: anytype, outside: f32, inside: f32, most: f32) void {
    const Pull = struct {
        outside: f32,
        inside: f32,
        most: f32,

        pub fn next(self: @This(), value: Eight, near: *const [3][2]Eight, rest: Eight) Eight {
            // Many rows are out of the band, and stay as they are.
            if (isFlat(8, value, near, self.outside, self.inside) and @reduce(.And, @abs(rest) <= @as(Eight, @splat(self.most)))) return value;
            return next_value(8, value, near, rest, self.outside, self.inside);
        }
    };
    for (0..PASSES) |_| area.pass(jobs, outside, inside, Pull{ .outside = outside, .inside = inside, .most = most });
}

/// Writes the smoothed values of leaves, and what the passes leave out.
const First = struct {
    melt: *const Melt,
    area: *Area,
    strength: f32,
    outside: f32,
    inside: f32,

    pub fn run(self: First, _: usize, first: usize, end: usize) void {
        const sides: Area.Sides = .{ @splat(self.outside), @splat(self.inside) };
        var wide: Area.Wide = undefined;
        for (self.area.work.items[first..end]) |block| {
            self.area.widen(self.area.values.items, block, &sides, &wide);
            self.leaf(block, &wide, self.area.leaves.items[block].leaf, &self.area.next.items[block], &self.area.rest.items[block]);
        }
    }

    /// Smooths a leaf. `wide` has its values with a border, and `origin` is its
    /// first voxel.
    fn leaf(self: First, block: u32, wide: *const Area.Wide, origin: [3]i32, next: *Block, rest: *Block) void {
        var buffer: [16]FacingDab = undefined;
        const dabs = dabsNear(FacingDab, self.melt.dabs.items, origin, 0, &buffer);
        // The leaf blended along z and y. The first row that needs this fills
        // it.
        var along_y: [10 * 8]Eight = undefined;
        var is_known = false;
        // A bit for each row that may change. Many rows are out of the band,
        // and stay as they are. With a band narrower than FURTHEST, `smoothed`
        // changes those too.
        var rows: u64 = 0;
        for (0..64) |row| {
            const at = Area.rowOf(row);
            const value: Eight = wide[at..][0..8].*;
            next[row * 8 ..][0..8].* = value;
            rest[row * 8 ..][0..8].* = @splat(0);
            const is_same = @min(self.outside, -self.inside) >= FURTHEST and isFlat(8, value, &Area.neighbors(wide, at), self.outside, self.inside);
            rows |= @as(u64, @intFromBool(!is_same)) << @intCast(row);
        }
        const is_wide = self.melt.isWide() and dabs.len > 0;
        const moves: Melt.Moves = if (is_wide) self.melt.movesOf(self.area, block, wide, rows, dabs, self.strength, self.outside, self.inside) else undefined;
        while (rows != 0) : (rows &= rows - 1) {
            const row: usize = @ctz(rows);
            const at = Area.rowOf(row);
            const value: Eight = wide[at..][0..8].*;
            const around = Area.neighbors(wide, at);
            const share = if (is_wide) moves.weight[row] else weights(8, dabs, self.strength, Area.placesOf(origin, @splat(0), row));
            if (@reduce(.Or, share > @as(Eight, @splat(0)))) {
                if (!is_known) blendAlongZAndY(wide, &along_y);
                is_known = true;
                const mean = blend(8, along_y[row], along_y[row + 8], along_y[row + 16]) * @as(Eight, @splat(1.0 / 64.0));
                var after = smoothed(8, value, mean, &around, if (is_wide) moves.mean_weight[row] else share);
                if (is_wide) after = moved(8, value, after, moves.shift[row], self.outside, self.inside);
                next[row * 8 ..][0..8].* = after;
            }
            rest[row * 8 ..][0..8].* = restOf(8, value, pull(8, value, &around), share, self.outside, self.inside);
        }
    }

    /// Blends the voxels of a leaf along z and then along y.
    fn blendAlongZAndY(wide: *const Area.Wide, along_y: *[10 * 8]Eight) void {
        var along_z: [10 * 10]Eight = undefined;
        for (&along_z, 0..) |*to, row| to.* = blend(8, wide[row * 10 ..][0..8].*, wide[row * 10 + 1 ..][0..8].*, wide[row * 10 + 2 ..][0..8].*);
        for (along_y, 0..) |*to, i| {
            const row = i / 8 * 10 + i % 8;
            to.* = blend(8, along_z[row], along_z[row + 1], along_z[row + 2]);
        }
    }
};

/// Returns the dabs that voxels of a leaf may be nearer to than `reach`, or all
/// `dabs` if those are too many for the buffer. `T` is `Dab` or `Side`.
pub fn dabsNear(comptime T: type, dabs: []const T, leaf: [3]i32, reach: f32, buffer: *[16]T) []const T {
    var middle: [3]@Vector(1, f32) = undefined;
    for (&middle, leaf) |*to, v| to.* = @splat(@as(f32, @floatFromInt(v)) + 3.5);
    var count: usize = 0;
    for (dabs) |*dab| {
        if (dab.distance(1, middle)[0] >= reach + 3.5 * @sqrt(3.0) + 0.1) continue;
        if (count == buffer.len) return dabs;
        buffer[count] = dab.*;
        count += 1;
    }
    return buffer[0..count];
}

/// A value before the passes, from the mean around it.
pub fn smoothed(comptime n: comptime_int, value: @Vector(n, f32), mean: @Vector(n, f32), around: *const [3][2]@Vector(n, f32), weight: @Vector(n, f32)) @Vector(n, f32) {
    const counts = (@abs(value) < @as(@Vector(n, f32), @splat(FURTHEST))) | isNear(n, value, around);
    return @select(f32, counts, value + weight * (mean - value), value);
}

/// Returns the smoothed values `mild` with the surface also moved out by
/// `shift`, in voxels. `value` is what the voxels had before.
pub fn moved(comptime n: comptime_int, value: @Vector(n, f32), mild: @Vector(n, f32), shift: @Vector(n, f32), outside: f32, inside: f32) @Vector(n, f32) {
    const Many = @Vector(n, f32);
    // At an end of the band the distance isn't known, so nothing moves.
    const is_known = (value < @as(Many, @splat(outside))) & (value > @as(Many, @splat(inside)));
    return @select(f32, is_known, lesser(n, greater(n, mild - shift, @splat(inside)), @splat(outside)), mild);
}

/// 32³ voxels around the origin, all of them under the brush or none.
const Box = struct {
    area: Area = .{},
    melt: Melt = .{},

    fn init(distance: anytype) !Box {
        var self: Box = .{};
        errdefer self.deinit();
        for (0..64) |i| {
            const n: i32 = @intCast(i);
            const leaf = [3]i32{ @divFloor(n, 16) * 8 - 16, @mod(@divFloor(n, 4), 4) * 8 - 16, @mod(n, 4) * 8 - 16 };
            try self.area.add(testing.allocator, leaf, true);
        }
        try self.area.reserve(testing.allocator);
        try self.area.listWork(testing.allocator);
        for (self.area.leaves.items, self.area.values.items) |*place, *values| {
            for (values, 0..) |*value, v| value.* = std.math.clamp(distance.at(pointOf(place.leaf, v)), -3, 3);
            place.around = self.area.around(place);
            for (&place.around, 0..) |*block, n| {
                if (block.* == Area.NOTHING) block.* = Area.OUTSIDE else try testing.expectEqual(Area.nextTo(place.leaf, n), self.area.leaves.items[block.*].leaf);
            }
        }
        return self;
    }

    fn deinit(self: *Box) void {
        self.area.deinit(testing.allocator);
        self.melt.deinit(testing.allocator);
    }

    fn pointOf(leaf: [3]i32, voxel: usize) [3]f32 {
        return .{ @floatFromInt(leaf[0] + @as(i32, @intCast(voxel / 64))), @floatFromInt(leaf[1] + @as(i32, @intCast(voxel / 8 % 8))), @floatFromInt(leaf[2] + @as(i32, @intCast(voxel % 8))) };
    }

    fn smooth(self: *Box, times: usize, radius: f32) !void {
        const dab: Dab = .{ .from = @splat(0), .to = @splat(0), .radius = radius };
        for (0..times) |_| try apply(testing.allocator, &self.area, &self.melt, .{}, &.{dab}, 1, 3, -3);
    }

    /// The mean distance of the surface from the origin.
    fn radiusOf(self: *const Box) f32 {
        var sum: f32 = 0;
        var count: f32 = 0;
        for (self.area.leaves.items, self.area.values.items) |*place, *values| {
            const leaf = place.leaf;
            for (values, 0..) |value, v| {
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
        for (self.area.leaves.items, self.area.values.items) |*place, *values| {
            const leaf = place.leaf;
            for (values, 0..) |value, v| {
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

test "a pass gives each voxel what step gives it" {
    // Rough around the surface, and with much left out also where it is flat.
    var random: std.Random.DefaultPrng = .init(2);
    const r = random.random();
    var box: Box = try .init(Ball{ .radius = 9, .noise = r });
    defer box.deinit();
    const area = &box.area;
    for (area.rest.items) |*rest| for (rest) |*v| {
        v.* = 4 * r.float(f32) - 2;
    };
    // With a border of one voxel.
    const SIDE = 34;
    const AWAY = [3]usize{ SIDE * SIDE, SIDE, 1 };
    var values: [SIDE * SIDE * SIDE]f32 = @splat(3);
    var rests: [SIDE * SIDE * SIDE]f32 = undefined;
    for (area.leaves.items, area.values.items, area.rest.items) |*place, *from, *rest| {
        for (from, rest, 0..) |value, left, v| {
            const n = indexOf(place.leaf, v);
            values[n] = value;
            rests[n] = left;
        }
    }
    for (0..PASSES) |_| {
        const before = values;
        for (area.leaves.items) |*place| for (0..512) |v| {
            const n = indexOf(place.leaf, v);
            var around: [3][2]@Vector(1, f32) = undefined;
            for (&around, AWAY) |*pair, away| pair.* = .{ @splat(before[n - away]), @splat(before[n + away]) };
            values[n] = step(1, @splat(before[n]), &around, @splat(rests[n]), 3, -3)[0];
        };
    }
    passes(area, .{}, step, 3, -3, 0);
    for (area.leaves.items, area.values.items) |*place, *actual| {
        for (actual, 0..) |value, v| try testing.expectEqual(values[indexOf(place.leaf, v)], value);
    }
}

fn indexOf(leaf: [3]i32, voxel: usize) usize {
    var n: usize = 0;
    for (leaf, [3]usize{ voxel / 64, voxel / 8 % 8, voxel % 8 }) |from, v| n = n * 34 + @as(usize, @intCast(from + 17)) + v;
    return n;
}

test "a brush fades to nothing at its end" {
    const dabs = [_]FacingDab{
        .{ .dab = .{ .from = .{ 0, 0, 0 }, .to = .{ 10, 0, 0 }, .radius = 4 } },
        .{ .dab = .{ .from = .{ 5, 0, 0 }, .to = .{ 5, 0, 0 }, .radius = 2 } },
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
