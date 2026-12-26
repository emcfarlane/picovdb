//! Where a ray meets a surface: the same place as picovdbTrace in the shader
//! finds at full resolution. Distances are linear between voxels, so along a
//! ray they are a cubic in each cell.

const std = @import("std");
const testing = std.testing;

pub const Hit = extern struct {
    /// Along the ray, in voxels. To the closest place it is negative inside.
    distance: f32,
    /// The voxel whose cell this place of the surface is in, and its index among
    /// the surface voxels.
    voxel: [3]i32,
    surface: u32,
    /// Out of the surface, with a length of 1. For the closest place it is the
    /// way from there to the point, or from the point if that is inside.
    normal: [3]f32,
};

/// Follows a ray from `start` to `end`, in lengths of the direction. These are
/// the functions of `voxels`:
///
///     sizeAt(ijk) i32       how wide the node is that has nothing in it here, or 1
///     surfaceAt(ijk) ?u32   the index of a surface voxel, where the size is 1
///     valueAt(ijk) f32      the distance
pub fn trace(voxels: anytype, origin: [3]f64, direction: [3]f64, start: f64, end: f64) ?Hit {
    var t = start;
    var voxel: [3]i32 = undefined;
    for (&voxel, origin, direction) |*to, from, along| to.* = @intFromFloat(@floor(from + along * t));
    while (true) {
        const size = voxels.sizeAt(voxel);
        // Where the ray leaves the node.
        var next = std.math.inf(f64);
        var across: usize = 0;
        for (voxel, origin, direction, 0..) |v, from, along, axis| {
            if (along == 0) continue;
            const low: f64 = @floatFromInt(v & ~(size - 1));
            const at = ((if (along > 0) low + @as(f64, @floatFromInt(size)) else low) - from) / along;
            if (at < next) {
                next = at;
                across = axis;
            }
        }
        next = @max(next, t);
        if (size == 1) if (voxels.surfaceAt(voxel)) |surface| {
            const cell: Cell = .init(voxels, voxel, origin, direction, t);
            if (cell.meet(@min(next, end) - t)) |away| {
                return .{ .distance = @floatCast(t + away), .voxel = voxel, .surface = surface, .normal = cell.normal(away) };
            }
        };
        if (next >= end) return null;
        // Rounding never takes the ray back, or out of the side that it leaves by.
        for (&voxel, origin, direction, 0..) |*v, from, along, axis| {
            const low = v.* & ~(size - 1);
            if (axis == across) {
                v.* = if (along > 0) low + size else low - 1;
            } else if (along != 0) {
                const at = std.math.clamp(@floor(from + along * next), @as(f64, @floatFromInt(low)), @as(f64, @floatFromInt(low + (size - 1))));
                v.* = if (along > 0) @max(v.*, @as(i32, @intFromFloat(at))) else @min(v.*, @as(i32, @intFromFloat(at)));
            }
        }
        t = next;
    }
}

/// The distances in the cell of a voxel, along a ray from where it comes in.
const Cell = struct {
    /// The distance is k[0] + k[1] x + k[2] y + k[3] z + k[4] xy + k[5] xz + k[6] yz + k[7] xyz.
    k: [8]f64,
    from: [3]f64,
    along: [3]f64,
    /// And c[0] + c[1] t + c[2] t² + c[3] t³.
    c: [4]f64,

    fn init(voxels: anytype, voxel: [3]i32, origin: [3]f64, direction: [3]f64, t: f64) Cell {
        var v: [8]f64 = undefined;
        for (&v, 0..) |*value, n| value.* = voxels.valueAt(.{ voxel[0] + @as(i32, @intCast(n >> 2)), voxel[1] + @as(i32, @intCast(n >> 1 & 1)), voxel[2] + @as(i32, @intCast(n & 1)) });
        const k = [8]f64{
            v[0],
            v[4] - v[0],
            v[2] - v[0],
            v[1] - v[0],
            v[6] - v[4] - v[2] + v[0],
            v[5] - v[4] - v[1] + v[0],
            v[3] - v[2] - v[1] + v[0],
            v[7] - v[6] - v[5] - v[3] + v[4] + v[2] + v[1] - v[0],
        };
        var from: [3]f64 = undefined;
        for (&from, origin, direction, voxel) |*to, o, d, corner| to.* = std.math.clamp(o + d * t - @as(f64, @floatFromInt(corner)), 0, 1);
        const x, const y, const z = from;
        const dx, const dy, const dz = direction;
        return .{ .k = k, .from = from, .along = direction, .c = .{
            k[0] + k[1] * x + k[2] * y + k[3] * z + k[4] * x * y + k[5] * x * z + k[6] * y * z + k[7] * x * y * z,
            k[1] * dx + k[2] * dy + k[3] * dz + k[4] * (x * dy + y * dx) + k[5] * (x * dz + z * dx) + k[6] * (y * dz + z * dy) + k[7] * (x * y * dz + x * z * dy + y * z * dx),
            k[4] * dx * dy + k[5] * dx * dz + k[6] * dy * dz + k[7] * (x * dy * dz + y * dx * dz + z * dx * dy),
            k[7] * dx * dy * dz,
        } };
    }

    fn at(self: *const Cell, t: f64) f64 {
        return ((self.c[3] * t + self.c[2]) * t + self.c[1]) * t + self.c[0];
    }

    /// How far the surface is, or null if the ray is out of the cell before.
    /// Behind the surface that is nowhere, as in the shader.
    fn meet(self: *const Cell, length: f64) ?f64 {
        if (self.c[0] < 0) return 0;
        // The distance only rises or only falls between these.
        var turns = [4]f64{ 0, length, length, length };
        const a = 3 * self.c[3];
        const b = self.c[2];
        const root = b * b - a * self.c[1];
        if (root > 0) {
            const q = -(b + std.math.copysign(@sqrt(root), b));
            for (turns[1..3], [2]f64{ q / a, self.c[1] / q }) |*turn, t| {
                if (t > 0 and t < length) turn.* = t;
            }
            if (turns[1] > turns[2]) std.mem.swap(f64, &turns[1], &turns[2]);
        }
        for (turns[0..3], turns[1..4]) |first, last| {
            if (self.at(first) < 0 or self.at(last) >= 0) continue;
            // Newton's steps, and half of the way where one goes out of it.
            var low = first;
            var high = last;
            var t = (low + high) / 2;
            for (0..32) |_| {
                const value = self.at(t);
                if (value < 0) high = t else low = t;
                const slope = (3 * self.c[3] * t + 2 * self.c[2]) * t + self.c[1];
                const next = t - value / slope;
                const last_t = t;
                t = if (next >= low and next <= high) next else (low + high) / 2;
                if (@abs(t - last_t) < 1e-9) break;
            }
            return t;
        }
        return null;
    }

    fn normal(self: *const Cell, t: f64) [3]f32 {
        var p: [3]f64 = undefined;
        for (&p, self.from, self.along) |*to, from, along| to.* = from + along * t;
        const k = self.k;
        const x, const y, const z = p;
        var slope = [3]f64{
            k[1] + k[4] * y + k[5] * z + k[7] * y * z,
            k[2] + k[4] * x + k[6] * z + k[7] * x * z,
            k[3] + k[5] * x + k[6] * y + k[7] * x * y,
        };
        var length = lengthOf(slope);
        if (length == 0) { // the middle of something thin
            for (&slope, self.along) |*to, along| to.* = -along;
            length = lengthOf(slope);
        }
        return .{ @floatCast(slope[0] / length), @floatCast(slope[1] / length), @floatCast(slope[2] / length) };
    }
};

pub fn lengthOf(v: [3]f64) f64 {
    return @sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
}
