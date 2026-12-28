//! Works out the outer part of a narrow band, where only the distances nearer to
//! the surface are known.

const std = @import("std");
const Allocator = std.mem.Allocator;
const picovdb = @import("picovdb.zig");
const areas = @import("area.zig");
const Area = areas.Area;
const Eight = areas.Eight;
const Jobs = @import("jobs.zig").Jobs;
const lesser = picovdb.lesser;
const greater = picovdb.greater;

/// How far the band goes on from the voxels that have a distance.
pub const Reach = struct {
    /// The furthest that a voxel in the band is from one of them, along an axis.
    voxels: i32,
    /// How often each value is worked out from those around it.
    passes: i32,

    /// All voxels that are no further than `known` from the surface have a distance.
    pub fn of(limit: f32, known: f32) Reach {
        // A voxel at both ends may be off by half its diagonal.
        const furthest = limit - known + @sqrt(3.0);
        // A pass goes one step along an axis. The way to the furthest voxel has
        // no more steps than this.
        return .{ .voxels = @intFromFloat(furthest), .passes = @intFromFloat(@ceil(furthest * @sqrt(3.0))) };
    }

    /// The voxels around a region that its values can come from, in whole leaves.
    pub fn margin(self: Reach) i32 {
        return (self.passes + 7) & ~@as(i32, 7);
    }
};

/// Works out the distances of an area, going outward from the voxels that have
/// one. Each pass goes one voxel further. A voxel that has a distance has a
/// `rest` other than 0, and keeps its value. The others have to start with a
/// `rest` of 0 and a value of `limit` outside or `-limit` inside.
///
/// A leaf without `is_work` keeps all its values. They have to be the same in
/// `values` and in `next`, as each pass exchanges the two.
pub fn widen(gpa: Allocator, jobs: Jobs, area: *Area, limit: f32, passes: i32) Allocator.Error!void {
    const has_changed = try gpa.alloc(bool, area.leaves.items.len);
    defer gpa.free(has_changed);
    try area.listWork(gpa);
    for (0..@intCast(passes)) |_| {
        area.pass(jobs, limit, -limit, Outward{ .limit = limit });
        @memset(has_changed, false);
        for (area.work.items) |block| has_changed[block] = !isSame(&area.values.items[block], &area.next.items[block]);
        area.listChanged(has_changed);
        if (area.work.items.len == 0) break;
    }
}

/// std.mem.eql goes byte by byte in the wasm module, which took a third of the
/// time to turn a model.
fn isSame(a: *const areas.Block, b: *const areas.Block) bool {
    for (0..64) |row| {
        const own: Eight = a[8 * row ..][0..8].*;
        const other: Eight = b[8 * row ..][0..8].*;
        if (@reduce(.Or, own != other)) return false;
    }
    return true;
}

/// The distance of a voxel from those of its neighbors: the one that makes the
/// slope of the field 1. Those that are known stay as they are.
const Outward = struct {
    limit: f32,

    pub fn next(self: Outward, value: Eight, near: *const [3][2]Eight, is_known: Eight) Eight {
        const limit: Eight = @splat(self.limit);
        const zero: Eight = @splat(0);
        const one: Eight = @splat(1);
        const two: Eight = @splat(2);
        const three: Eight = @splat(3);
        const x = lesser(8, @abs(near[0][0]), @abs(near[0][1]));
        const y = lesser(8, @abs(near[1][0]), @abs(near[1][1]));
        const z = lesser(8, @abs(near[2][0]), @abs(near[2][1]));
        const a = lesser(8, lesser(8, x, y), z);
        if (@reduce(.And, a >= limit)) return value; // no neighbor has a distance yet
        const c = greater(8, greater(8, x, y), z);
        const b = greater(8, lesser(8, x, y), lesser(8, greater(8, x, y), z));

        var distance = a + one;
        const of_two = (a + b + @sqrt(two - (a - b) * (a - b))) / two;
        distance = @select(f32, distance > b, of_two, distance);
        const sum = a + b + c;
        const of_three = (sum + @sqrt(sum * sum - three * (a * a + b * b + c * c - one))) / three;
        distance = lesser(8, @select(f32, distance > c, of_three, distance), limit);
        return @select(f32, is_known != zero, value, @select(f32, value < zero, -distance, distance));
    }
};
