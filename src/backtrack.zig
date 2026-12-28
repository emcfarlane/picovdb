//! Finds what was at a point between voxels before the surface moved: the value there,
//! and the voxel whose paint it has. `Model.moveSurface` uses this.

const std = @import("std");
const picovdb = @import("picovdb.zig");
const windows = @import("window.zig");
const Block = @import("area.zig").Block;

/// No voxel that valueAt reads is further from the point.
pub const STENCIL = 2 * @sqrt(3.0);

/// The value at a point between voxels. `source.rowsAt(first)` returns the rows of
/// the 4³ around it, for windows.between.
pub fn valueAt(source: anytype, point: [3]f32, outside: f32, inside: f32) f32 {
    const v: @Vector(4, f32) = point ++ .{0};
    const below = @floor(v);
    const cell: @Vector(4, i32) = @intFromFloat(below);
    return windows.between(source.rowsAt(.{ cell[0] - 1, cell[1] - 1, cell[2] - 1 }), v - below, outside, inside);
}

/// About where the surface is in the cell of a voxel, from the voxel, going by
/// the values of its leaf.
pub fn surfaceIn(values: *const Block, voxel: usize) [3]f32 {
    var rises: [3]f32 = undefined;
    var middle = values[voxel];
    var steepness: f32 = 0;
    for (&rises, [3]usize{ 64, 8, 1 }) |*rise, away| {
        rise.* = if (voxel / away % 8 < 7) values[voxel + away] - values[voxel] else values[voxel] - values[voxel - away];
        middle += rise.* / 2;
        steepness += rise.* * rise.*;
    }
    var at: [3]f32 = undefined;
    for (&at, rises) |*v, rise| v.* = std.math.clamp(0.5 - rise * middle / @max(steepness, 0.25), 0, 1);
    return at;
}

/// The voxel whose data a point has: the one of those that have some that is
/// nearest to it. The data of surface voxels is in the middle of their cells.
pub fn sourceOf(voxels: anytype, point: [3]f32, on: picovdb.Voxels) @TypeOf(voxels.indexAt(.{ 0, 0, 0 }, on)) {
    const middle: f32 = if (on == .surface) 0.5 else 0;
    var at: [3]i32 = undefined;
    for (&at, point) |*to, v| to.* = @intFromFloat(@floor(v - middle + 0.5));
    if (voxels.indexAt(at, on)) |index| return index;
    var source: @TypeOf(voxels.indexAt(at, on)) = null;
    var least = std.math.inf(f32);
    for (0..27) |n| {
        const other = picovdb.slotOrigin(.{ at[0] - 1, at[1] - 1, at[2] - 1 }, @intCast(n / 9 * 16 + n / 3 % 3 * 4 + n % 3), 0, 2);
        var away: f32 = 0;
        for (other, point) |v, to| away += (@as(f32, @floatFromInt(v)) + middle - to) * (@as(f32, @floatFromInt(v)) + middle - to);
        if (away >= least) continue;
        source = voxels.indexAt(other, on) orelse continue;
        least = away;
    }
    return source;
}
