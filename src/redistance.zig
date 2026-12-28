//! Passes that turn values back into distances after an edit has changed them. At the
//! surface each value is divided by the slope, which keeps where it crosses zero. Further
//! out it follows from the voxels nearer to the surface.
//!
//! This is for any edit that `Model.changeSurface` or `Model.moveSurface` applies, and
//! knows of no brush.

const std = @import("std");
const picovdb = @import("picovdb.zig");
const Jobs = @import("jobs.zig").Jobs;
const areas = @import("area.zig");
const Area = areas.Area;
const Eight = areas.Eight;
const lesser = picovdb.lesser;
const greater = picovdb.greater;

/// More passes don't make better distances, and move the surface more.
pub const PASSES = 3;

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
pub fn pullAway(comptime n: comptime_int, value: @Vector(n, f32)) @Vector(n, f32) {
    return value / @sqrt(value * value + @as(@Vector(n, f32), @splat(1)));
}

/// If a voxel and all around it are at the same end of the band. A pass leaves
/// it there if no more than pullAway is left out.
pub fn isFlat(comptime n: comptime_int, value: @Vector(n, f32), around: *const [3][2]@Vector(n, f32), outside: f32, inside: f32) bool {
    const low, const high = rangeOf(n, around);
    const Many = @Vector(n, f32);
    return @reduce(.And, lesser(n, low, value) >= @as(Many, @splat(outside))) or @reduce(.And, greater(n, high, value) <= @as(Many, @splat(inside)));
}

/// How much of a pass a voxel needs. One that only moved is still a distance.
pub fn shareOf(comptime n: comptime_int, stretch: @Vector(n, f32)) @Vector(n, f32) {
    return lesser(n, stretch * @as(@Vector(n, f32), @splat(4)), @splat(1));
}

/// Returns the values after a pass, for `passes`. A voxel stays at the
/// end of the band if all voxels around it are there too, whatever its share
/// is.
pub fn step(comptime n: comptime_int, value: @Vector(n, f32), around: *const [3][2]@Vector(n, f32), share: @Vector(n, f32), outside: f32, inside: f32) @Vector(n, f32) {
    const next = value + pull(n, value, around) * share * @as(@Vector(n, f32), @splat(0.5));
    return lesser(n, greater(n, next, @splat(inside)), @splat(outside));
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

/// Returns the dabs that voxels of a leaf may be nearer to than `reach`, or all
/// `dabs` if those are too many for the buffer. `T` is `Dab` or `FacingDab`.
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
