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
const Jobs = @import("jobs.zig").Jobs;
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
    return @reduce(.Min, lesser(n, low, value)) >= outside or @reduce(.Max, greater(n, high, value)) <= inside;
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

/// The leaves that a brush smooths or moves, and those next to them, which are
/// only read.
pub const Area = struct {
    /// The block of each leaf of a region, or NOTHING, for each region here.
    regions: std.AutoArrayHashMapUnmanaged([3]i32, void) = .empty,
    blocks: std.ArrayList([16 * 16 * 16]u32) = .empty,
    /// The leaf of each block.
    leaves: std.ArrayList(Place) = .empty,
    values: std.ArrayList(Block) = .empty,
    next: std.ArrayList(Block) = .empty,
    /// What the passes need to know about each voxel besides its value.
    rest: std.ArrayList(Block) = .empty,
    /// The blocks to change.
    work: std.ArrayList(u32) = .empty,

    pub const NOTHING = std.math.maxInt(u32);
    pub const OUTSIDE = NOTHING - 1;
    pub const INSIDE = NOTHING - 2;
    /// Leaves that a thread takes at a time.
    pub const PART = 16;

    pub const Place = struct {
        /// The first voxel.
        leaf: [3]i32,
        region: u32,
        /// If its values may change.
        is_work: bool,
        /// If it has values of more than one kind.
        is_mixed: bool = false,
        /// The blocks of the leaves around it and its own, or a side: z counts
        /// fastest, then y, then x. Only for work.
        around: [27]u32 = undefined,
    };

    const Eight = @Vector(8, f32);
    /// A leaf with a border of one voxel.
    const Wide = [10 * 10 * 10]f32;

    pub fn deinit(self: *Area, gpa: Allocator) void {
        inline for (comptime std.meta.fieldNames(Area)) |name| @field(self, name).deinit(gpa);
    }

    pub fn clearRetainingCapacity(self: *Area) void {
        inline for (comptime std.meta.fieldNames(Area)) |name| @field(self, name).clearRetainingCapacity();
    }

    pub fn clearAndFree(self: *Area, gpa: Allocator) void {
        self.deinit(gpa);
        self.* = .{};
    }

    /// The index of a region, which joins if it isn't here.
    pub fn regionOf(self: *Area, gpa: Allocator, region: [3]i32) Allocator.Error!u32 {
        const entry = try self.regions.getOrPut(gpa, region);
        if (!entry.found_existing) {
            errdefer _ = self.regions.pop();
            try self.blocks.append(gpa, @splat(NOTHING));
        }
        return @intCast(entry.index);
    }

    pub fn add(self: *Area, gpa: Allocator, leaf: [3]i32, is_work: bool) Allocator.Error!void {
        const region = try self.regionOf(gpa, regionAt(leaf));
        const block = &self.blocks.items[region][picovdb.lowerCoordToOffset(leaf)];
        try self.leaves.append(gpa, .{ .leaf = leaf, .region = region, .is_work = is_work });
        block.* = @intCast(self.leaves.items.len - 1);
    }

    /// The block of a leaf, or NOTHING.
    pub fn blockAt(self: *const Area, leaf: [3]i32) u32 {
        const region = self.regions.getIndex(regionAt(leaf)) orelse return NOTHING;
        return self.blocks.items[region][picovdb.lowerCoordToOffset(leaf)];
    }

    /// The blocks around a leaf and its own, or NOTHING.
    pub fn around(self: *const Area, place: *const Place) [27]u32 {
        var found: [27]u32 = undefined;
        const slot = picovdb.lowerCoordToOffset(place.leaf);
        const x, const y, const z = .{ slot >> 8, slot >> 4 & 15, slot & 15 };
        if (x -% 1 < 14 and y -% 1 < 14 and z -% 1 < 14) {
            const blocks = &self.blocks.items[place.region];
            for (&found, 0..) |*to, n| to.* = blocks[slot + n / 9 * 256 + n / 3 % 3 * 16 + n % 3 - (256 + 16 + 1)];
        } else {
            for (&found, 0..) |*to, n| to.* = self.blockAt(nextTo(place.leaf, n));
        }
        return found;
    }

    /// The leaf that is number n of those around one.
    pub fn nextTo(leaf: [3]i32, n: usize) [3]i32 {
        return .{ leaf[0] + (@as(i32, @intCast(n / 9)) - 1) * 8, leaf[1] + (@as(i32, @intCast(n / 3 % 3)) - 1) * 8, leaf[2] + (@as(i32, @intCast(n % 3)) - 1) * 8 };
    }

    fn regionAt(leaf: [3]i32) [3]i32 {
        return .{ leaf[0] & ~@as(i32, 127), leaf[1] & ~@as(i32, 127), leaf[2] & ~@as(i32, 127) };
    }

    /// Makes room for the values of all leaves.
    pub fn reserve(self: *Area, gpa: Allocator) Allocator.Error!void {
        inline for (.{ "values", "next", "rest" }) |name| try @field(self, name).resize(gpa, self.leaves.items.len);
    }

    /// Lists the work, once it is known.
    pub fn listWork(self: *Area, gpa: Allocator) Allocator.Error!void {
        try self.work.ensureTotalCapacity(gpa, self.leaves.items.len);
        for (self.leaves.items, 0..) |*place, block| if (place.is_work) self.work.appendAssumeCapacity(@intCast(block));
    }

    /// Smooths the work.
    pub fn smooth(self: *Area, jobs: Jobs, dabs: []const Dab, strength: f32, outside: f32, inside: f32) void {
        jobs.each(self.work.items.len, PART, First{ .area = self, .dabs = dabs, .strength = strength, .outside = outside, .inside = inside });
        std.mem.swap(std.ArrayList(Block), &self.values, &self.next);
        self.passes(jobs, step, outside, inside);
    }

    /// Each pass gives a voxel the value that `next_value` works out from it,
    /// its neighbors and `rest`. Blocks that are only read have to be in `next` too.
    pub fn passes(self: *Area, jobs: Jobs, comptime next_value: anytype, outside: f32, inside: f32) void {
        const Pass = struct {
            area: *Area,
            outside: f32,
            inside: f32,

            pub fn run(pass: @This(), _: usize, first: usize, end: usize) void {
                const area = pass.area;
                const least = @min(pullAway(1, @splat(pass.outside))[0], -pullAway(1, @splat(pass.inside))[0]);
                var wide: Wide = undefined;
                for (area.work.items[first..end]) |block| {
                    area.widen(block, pass.outside, pass.inside, &wide);
                    const next = &area.next.items[block];
                    const rest = &area.rest.items[block];
                    for (0..64) |row| {
                        const at = rowOf(row);
                        const value: Eight = wide[at..][0..8].*;
                        const near = neighbors(&wide, at);
                        const left_out: Eight = rest[row * 8 ..][0..8].*;
                        // Many rows are out of the band, and stay as they are.
                        const stays = isFlat(8, value, &near, pass.outside, pass.inside) and @reduce(.Max, @abs(left_out)) <= least;
                        next[row * 8 ..][0..8].* = if (stays) value else next_value(8, value, &near, left_out, pass.outside, pass.inside);
                    }
                }
            }
        };
        for (0..PASSES) |_| {
            jobs.each(self.work.items.len, PART, Pass{ .area = self, .outside = outside, .inside = inside });
            std.mem.swap(std.ArrayList(Block), &self.values, &self.next);
        }
    }

    /// Writes the smoothed values of leaves, and what the passes leave out.
    const First = struct {
        area: *Area,
        dabs: []const Dab,
        strength: f32,
        outside: f32,
        inside: f32,

        pub fn run(self: First, _: usize, first: usize, end: usize) void {
            var wide: Wide = undefined;
            for (self.area.work.items[first..end]) |block| {
                self.area.widen(block, self.outside, self.inside, &wide);
                self.leaf(&wide, self.area.leaves.items[block].leaf, &self.area.next.items[block], &self.area.rest.items[block]);
            }
        }

        fn leaf(self: First, wide: *const Wide, origin: [3]i32, next: *Block, rest: *Block) void {
            // One axis after the other.
            var along_z: [10 * 10]Eight = undefined;
            for (&along_z, 0..) |*to, row| to.* = blend(8, wide[row * 10 ..][0..8].*, wide[row * 10 + 1 ..][0..8].*, wide[row * 10 + 2 ..][0..8].*);
            var along_y: [10 * 8]Eight = undefined;
            for (&along_y, 0..) |*to, i| {
                const row = i / 8 * 10 + i % 8;
                to.* = blend(8, along_z[row], along_z[row + 1], along_z[row + 2]);
            }
            var buffer: [16]Dab = undefined;
            const near = dabsNear(self.dabs, origin, 0, &buffer);
            for (0..64) |row| {
                const mean = blend(8, along_y[row], along_y[row + 8], along_y[row + 16]) * @as(Eight, @splat(1.0 / 64.0));
                const at = rowOf(row);
                const value: Eight = wide[at..][0..8].*;
                const z: Eight = .{ 0, 1, 2, 3, 4, 5, 6, 7 };
                const weight = weights(8, near, self.strength, .{
                    @splat(@floatFromInt(origin[0] + @as(i32, @intCast(row / 8)))),
                    @splat(@floatFromInt(origin[1] + @as(i32, @intCast(row % 8)))),
                    @as(Eight, @splat(@floatFromInt(origin[2]))) + z,
                });
                next[row * 8 ..][0..8].* = smoothed(8, value, mean, &neighbors(wide, at), weight);
                rest[row * 8 ..][0..8].* = restOf(8, value, pull(8, value, &neighbors(wide, at)), weight, self.outside, self.inside);
            }
        }
    };

    fn rowOf(row: usize) usize {
        return ((row / 8 + 1) * 10 + row % 8 + 1) * 10 + 1;
    }

    fn neighbors(wide: *const Wide, at: usize) [3][2]Eight {
        var pairs: [3][2]Eight = undefined;
        for (&pairs, [3]usize{ 100, 10, 1 }) |*pair, away| pair.* = .{ wide[at - away ..][0..8].*, wide[at + away ..][0..8].* };
        return pairs;
    }

    fn widen(self: *const Area, own: u32, outside: f32, inside: f32, wide: *Wide) void {
        const sides = [2]Block{ @splat(outside), @splat(inside) };
        var blocks: [27]*const Block = undefined;
        for (&blocks, self.leaves.items[own].around) |*to, from| to.* = switch (from) {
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

/// The dabs that voxels of a leaf may be nearer to than `reach`, or all of them
/// if they are too many for the buffer.
pub fn dabsNear(dabs: []const Dab, leaf: [3]i32, reach: f32, buffer: *[16]Dab) []const Dab {
    if (dabs.len == 1) return dabs;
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

/// 32³ voxels around the origin, all of them under the brush or none.
const Box = struct {
    area: Area = .{},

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
    }

    fn pointOf(leaf: [3]i32, voxel: usize) [3]f32 {
        return .{ @floatFromInt(leaf[0] + @as(i32, @intCast(voxel / 64))), @floatFromInt(leaf[1] + @as(i32, @intCast(voxel / 8 % 8))), @floatFromInt(leaf[2] + @as(i32, @intCast(voxel % 8))) };
    }

    fn smooth(self: *Box, times: usize, radius: f32) void {
        const dab: Dab = .{ .from = @splat(0), .to = @splat(0), .radius = radius };
        for (0..times) |_| self.area.smooth(.{}, &.{dab}, 1, 3, -3);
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
    area.passes(.{}, step, 3, -3);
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
        box.smooth(20, 9);
        try testing.expect(box.worst(wall) < 1e-3);
    }
}

test "a ball shrinks as fast as it bends" {
    var box: Box = try .init(Ball{ .radius = 9 });
    defer box.deinit();
    box.smooth(30, 1000);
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
    box.smooth(4, 1000);
    try testing.expect(box.worst(ball) < 0.6);
}
