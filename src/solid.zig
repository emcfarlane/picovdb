//! A second solid for an edit of a whole model: a shape, a grid that is scaled,
//! turned and moved, or one that is grown. It gives its distances at the voxels of
//! the model, one region at a time, so that regions can be made side by side.

const std = @import("std");
const Allocator = std.mem.Allocator;
const picovdb = @import("picovdb.zig");
const areas = @import("area.zig");
const bands = @import("band.zig");
const codecs = @import("codec.zig");
const levels = @import("levels.zig");
const Grown = @import("grown.zig").Grown;
const nearest = @import("nearest.zig");
const windows = @import("window.zig");
const Dab = @import("model.zig").Dab;
const Jobs = @import("jobs.zig").Jobs;
const Area = areas.Area;
const Block = areas.Block;
const Eight = areas.Eight;
const Four = @Vector(4, f32);
const LowerMask = picovdb.LowerMask;
const NONE = picovdb.NONE;
const Planes = codecs.Planes;
const Reach = bands.Reach;
const greater = picovdb.greater;
const lesser = picovdb.lesser;

pub const Error = error{ OutOfMemory, GridTooLarge, BadShape, BadPlacement, Stopped };
pub const Regions = std.AutoArrayHashMapUnmanaged([3]i32, void);

/// From the middle of a voxel to its corners, and from the middle of a leaf to
/// its furthest voxels and a little more.
pub const HALF_VOXEL = @sqrt(3.0) / 2.0;
const HALF_LEAF = 3.5 * @sqrt(3.0) + 0.01;
/// No place of a voxel is further out, so that none overflows.
pub const FURTHEST = 1 << 30;
/// A solid that reaches more regions takes too long.
pub const MOST_REGIONS = 1 << 20;

/// A solid as a function that gives distances. Threads call it side by side.
pub const Shape = extern struct {
    distances: *const Distances,
    /// For the function.
    context: ?*anyopaque = null,
    args: [8]f32 = @splat(0),
    /// A box that the surface is in. Further out the function isn't asked. It may
    /// be infinite for a cut or an intersection.
    min: [3]f32,
    max: [3]f32,

    /// Fills the distances in voxels, negative inside, at origin + step * (x, y, z)
    /// for x, y and z from 0 to 7. z counts fastest. They can be too near to
    /// zero, but not too far from it. Returns 0, or something else to stop.
    pub const Distances = fn (shape: *const Shape, origin: *const [3]f32, step: f32, out: *Block) callconv(.c) i32;

    pub fn sphere(center: [3]f32, radius: f32) Shape {
        return capsule(center, center, radius);
    }

    /// Half the size along each axis, and how round the edges are, which adds
    /// to that.
    pub fn box(center: [3]f32, half: [3]f32, radius: f32) Shape {
        var shape: Shape = .{ .distances = &boxDistance, .args = center ++ half ++ .{ radius, 0 }, .min = undefined, .max = undefined };
        for (&shape.min, &shape.max, center, half) |*low, *high, c, h| {
            low.* = c - h - radius;
            high.* = c + h + radius;
        }
        return shape;
    }

    /// A ball moved from one point to another.
    pub fn capsule(from: [3]f32, to: [3]f32, radius: f32) Shape {
        return between(&capsuleDistance, from, to, radius);
    }

    /// With flat ends, along the line between two points.
    pub fn cylinder(from: [3]f32, to: [3]f32, radius: f32) Shape {
        return between(&cylinderDistance, from, to, radius);
    }

    fn between(distances: *const Distances, from: [3]f32, to: [3]f32, radius: f32) Shape {
        var shape: Shape = .{ .distances = distances, .args = from ++ to ++ .{ radius, 0 }, .min = undefined, .max = undefined };
        for (&shape.min, &shape.max, from, to) |*low, *high, a, b| {
            low.* = @min(a, b) - radius;
            high.* = @max(a, b) + radius;
        }
        return shape;
    }

    fn fill(self: *const Shape, origin: [3]f32, step: f32, out: *Block) Error!void {
        if (self.distances(self, &origin, step, out) != 0) return error.Stopped;
        for (0..64) |row| {
            const values: Eight = out[row * 8 ..][0..8].*;
            if (@reduce(.Or, values != values)) return error.BadShape; // not a number
        }
    }
};

fn capsuleArgs(args: *const [8]f32, at: [3]Eight) Eight {
    const dab: Dab = .{ .from = args[0..3].*, .to = args[3..6].*, .radius = args[6] };
    return dab.distance(8, at);
}

fn boxArgs(args: *const [8]f32, at: [3]Eight) Eight {
    const zero: Eight = @splat(0);
    var out = zero;
    var in: Eight = @splat(-std.math.inf(f32));
    for (at, args[0..3], args[3..6]) |v, center, half| {
        const away = @abs(v - @as(Eight, @splat(center))) - @as(Eight, @splat(half));
        const past = greater(8, away, zero);
        out += past * past;
        in = greater(8, in, away);
    }
    return @sqrt(out) + lesser(8, in, zero) - @as(Eight, @splat(args[6]));
}

fn cylinderArgs(args: *const [8]f32, at: [3]Eight) Eight {
    var axis: [3]f32 = undefined;
    var length: f32 = 0;
    for (&axis, args[0..3], args[3..6]) |*to, a, b| {
        to.* = b - a;
        length += to.* * to.*;
    }
    length = @sqrt(length);
    // Without a length it is a flat disk that faces up.
    axis = if (length > 0) .{ axis[0] / length, axis[1] / length, axis[2] / length } else .{ 0, 1, 0 };
    const zero: Eight = @splat(0);
    var along = zero;
    for (at, args[0..3], axis) |v, from, a| along += (v - @as(Eight, @splat(from))) * @as(Eight, @splat(a));
    var across = zero;
    for (at, args[0..3], axis) |v, from, a| {
        const away = v - @as(Eight, @splat(from)) - along * @as(Eight, @splat(a));
        across += away * away;
    }
    const half: Eight = @splat(length / 2);
    const past_side = @sqrt(across) - @as(Eight, @splat(args[6]));
    const past_end = @abs(along - half) - half;
    const x = greater(8, past_side, zero);
    const y = greater(8, past_end, zero);
    return @sqrt(x * x + y * y) + lesser(8, greater(8, past_side, past_end), zero);
}

/// Makes the function of a shape from one that takes eight points.
fn Rows(comptime distance: fn (args: *const [8]f32, at: [3]Eight) Eight) type {
    return struct {
        fn fill(shape: *const Shape, origin: *const [3]f32, step: f32, out: *Block) callconv(.c) i32 {
            const z = @as(Eight, @splat(origin[2])) + @as(Eight, @splat(step)) * Eight{ 0, 1, 2, 3, 4, 5, 6, 7 };
            for (0..64) |row| {
                const x = origin[0] + step * @as(f32, @floatFromInt(row / 8));
                const y = origin[1] + step * @as(f32, @floatFromInt(row % 8));
                out[row * 8 ..][0..8].* = distance(&shape.args, .{ @splat(x), @splat(y), z });
            }
            return 0;
        }
    };
}

/// The args are the center, half the size along each axis, and how round the edges are.
pub const boxDistance = Rows(boxArgs).fill;
/// The args are both ends and the radius.
pub const capsuleDistance = Rows(capsuleArgs).fill;
pub const cylinderDistance = Rows(cylinderArgs).fill;

/// Where a grid goes: it is scaled, then turned, then moved.
pub const Placement = extern struct {
    /// The same along all axes.
    scale: f32 = 1,
    /// A quaternion with a length of 1: x, y, z, w.
    rotation: [4]f32 = .{ 0, 0, 0, 1 },
    /// In voxels.
    move: [3]f32 = @splat(0),
};

/// A grid of distances with its placement.
pub const Placed = struct {
    gpa: Allocator,
    file: *const picovdb.File,
    /// The index of the grid, and the grid.
    index: usize = 0,
    grid: *const picovdb.Grid,
    /// Has the grid at a lower resolution, if it gets much smaller.
    smaller: picovdb.File = .{},
    scale: f64,
    /// The rows of the rotation.
    axes: [3][3]f64,
    move: [3]f64,
    /// If each voxel lands on one of the model at the same size.
    is_exact: bool,
    /// The end of its band, and up to where the distances between its voxels
    /// are right. Both are in its own voxels.
    band: f32,
    known: f32,

    /// The longest that the box of a leaf is in the grid: its voxels are at most
    /// two apart, along a diagonal, and those around them count too.
    const SIDE = 30;

    /// It stays where it is, as it may refer to itself.
    pub fn init(self: *Placed, gpa: Allocator, jobs: Jobs, file: *const picovdb.File, placement: *const Placement) Error!void {
        const grid = &file.grids.items[0];
        self.* = .{ .gpa = gpa, .file = file, .grid = grid, .scale = placement.scale, .axes = undefined, .move = undefined, .is_exact = placement.scale == 1, .band = @min(grid.outside, -grid.inside), .known = undefined };
        errdefer self.deinit();
        if (!(placement.scale > 0) or !std.math.isFinite(placement.scale)) return error.BadPlacement;
        for (&self.move, placement.move) |*to, v| {
            if (!(@abs(v) <= FURTHEST)) return error.BadPlacement;
            to.* = v;
            self.is_exact = self.is_exact and v == @round(v);
        }
        self.axes = try axesOf(placement.rotation);
        for (self.axes) |row| for (row) |v| {
            self.is_exact = self.is_exact and v == @round(v);
        };
        // A corner of a cell further out than this may be past the end of the
        // band, where the grid only has the end.
        self.known = if (self.is_exact) self.band else self.band - 0.5;
        if (self.scale < 0.5) try self.shrink(jobs);
        for (self.box(0)) |corner| for (corner) |v| if (!(@abs(v) < FURTHEST)) return error.GridTooLarge;
        for (self.grid.bounds_min ++ self.grid.bounds_max) |v| if (v <= -FURTHEST or v >= FURTHEST) return error.GridTooLarge;
    }

    pub fn deinit(self: *Placed) void {
        self.smaller.deinit(self.gpa);
    }

    /// The rows of a rotation. One by quarter turns has only ones and zeros.
    fn axesOf(rotation: [4]f32) error{BadPlacement}![3][3]f64 {
        var length: f64 = 0;
        for (rotation) |v| length += @as(f64, v) * v;
        length = @sqrt(length);
        if (!(@abs(length - 1) < 1e-3)) return error.BadPlacement;
        const x, const y, const z, const w = .{ rotation[0] / length, rotation[1] / length, rotation[2] / length, rotation[3] / length };
        var axes: [3][3]f64 = .{
            .{ 1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w) },
            .{ 2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w) },
            .{ 2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y) },
        };
        var furthest: f64 = 0;
        for (axes) |row| for (row) |v| {
            furthest = @max(furthest, @abs(v - @round(v)));
        };
        if (furthest < 1e-6) for (&axes) |*row| for (row) |*v| {
            v.* = @round(v.*);
        };
        return axes;
    }

    /// Takes a coarser level of the grid, so that no detail falls between the
    /// voxels of the model.
    fn shrink(self: *Placed, jobs: Jobs) Error!void {
        if (self.band <= 2) return error.BadPlacement; // it has no levels
        try picovdb.copyGrid(self.gpa, &self.smaller, self.file, self.index, "", null);
        self.file = &self.smaller;
        self.index = 0;
        var count: u32 = 0;
        while (self.scale < 0.5) : (self.scale *= 2) count += 1;
        try levels.addLevelsAbove(self.gpa, jobs, &self.smaller, count, 0);
        for (0..count) |_| {
            self.index = self.smaller.grids.items[self.index].coarser;
            if (self.index != NONE) continue;
            // Nothing is left of it.
            const values: picovdb.Values = .of(&self.smaller.grids.items[0]);
            self.smaller.deinit(self.gpa);
            self.smaller = .{};
            var builder: picovdb.Builder = try .init(self.gpa, &self.smaller, values, @splat(0), @splat(-1));
            try builder.finish("");
            self.index = 0;
            break;
        }
        self.grid = &self.smaller.grids.items[self.index];
    }

    /// Where a point of the grid is in the model.
    fn here(self: *const Placed, point: [3]f64) [3]f64 {
        var to = self.move;
        for (&to, self.axes) |*v, row| for (row, point) |a, from| {
            v.* += a * from * self.scale;
        };
        return to;
    }

    /// Where a point of the model is in the grid.
    pub fn there(self: *const Placed, point: [3]f64) [3]f64 {
        var to: [3]f64 = @splat(0);
        for (self.axes, point, self.move) |row, v, moved| for (&to, row) |*sum, a| {
            sum.* += a * (v - moved) / self.scale;
        };
        return to;
    }

    /// The box in the model that has this much around a box of voxels.
    fn boxHere(self: *const Placed, own: picovdb.Box, margin: f64) [2][3]f64 {
        var middle: [3]f64 = undefined;
        var half: [3]f64 = undefined;
        for (&middle, &half, own.min, own.max) |*m, *h, low, high| {
            m.* = (@as(f64, @floatFromInt(low)) + @as(f64, @floatFromInt(high))) / 2;
            h.* = (@as(f64, @floatFromInt(high)) - @as(f64, @floatFromInt(low))) / 2;
        }
        const at = self.here(middle);
        var corners: [2][3]f64 = undefined;
        for (&corners[0], &corners[1], at, self.axes) |*low, *high, v, row| {
            var reach = margin;
            for (row, half) |a, h| reach += @abs(a) * h * self.scale;
            low.* = v - reach;
            high.* = v + reach;
        }
        return corners;
    }

    /// The box in the model that has this much around all of the grid.
    fn box(self: *const Placed, margin: f64) [2][3]f64 {
        const own: picovdb.Box = .{ .min = self.grid.bounds_min, .max = self.grid.bounds_max };
        if (own.min[0] > own.max[0]) return .{ @splat(1), @splat(-1) };
        return self.boxHere(own, margin);
    }

    /// Returns how far a voxel of the model can be from the nearest voxel of the grid
    /// with a value, if it is within `limit` of the surface. The result and `limit` are
    /// in voxels of the model.
    fn around(self: *const Placed, limit: f32) f64 {
        if (self.is_exact) return if (self.band >= limit) 0 else limit - self.band + 2 * HALF_VOXEL;
        return @max(limit - (self.band - HALF_VOXEL) * self.scale, 0) + HALF_VOXEL * self.scale;
    }

    /// The passes that work out the rest of the band.
    pub fn passes(self: *const Placed, limit: f32) error{BadPlacement}!i32 {
        const known: f32 = @floatCast(self.known * self.scale);
        if (known >= limit) return 0;
        // Two voxels with the surface between them must not both be unknown.
        if (known < 1) return error.BadPlacement;
        return Reach.of(limit, known).passes;
    }

    /// Lists the regions of the model that the grid reaches.
    fn addRegions(self: *const Placed, gpa: Allocator, limit: f32, found: *Regions) Error!void {
        const reach = self.around(limit);
        for (self.file.roots.items[self.grid.upper_start..][0..self.grid.upper_count], self.file.uppers.items[self.grid.upper_start..][0..self.grid.upper_count]) |root, *upper| {
            for (&upper.words, 0..) |word, w| {
                var bits = word.value | word.state; // not those that are outside
                while (bits != 0) : (bits &= bits - 1) {
                    const from = picovdb.slotOrigin(picovdb.keyToCoord(root.key), @intCast(w * 32 + @ctz(bits)), 7, 5);
                    const low, const high = self.boxHere(.{ .min = from, .max = .{ from[0] + 127, from[1] + 127, from[2] + 127 } }, reach);
                    var regions = picovdb.nodesOf(voxelOf(low, .down), voxelOf(high, .up), 7);
                    while (regions.next()) |region| {
                        try found.put(gpa, region, {});
                        if (found.count() > MOST_REGIONS) return error.GridTooLarge;
                    }
                }
            }
        }
    }

    /// Marks the leaves of the lane that may have voxels within `limit` of the surface.
    fn findLeaves(self: *const Placed, lane: *Lane, limit: f32) void {
        const accessor = &lane.leaves.accessor;
        const reach = self.around(limit);
        const voxels: f64 = @floatFromInt(lane.side * 8 - 1);
        const middle = self.there(pointOf(lane.first, voxels / 2));
        var low: [3]f64 = undefined;
        var high: [3]f64 = undefined;
        for (0..3) |b| {
            var half: f64 = 0;
            for (self.axes) |row| half += @abs(row[b]) * (voxels / 2 + reach) / self.scale;
            low[b] = middle[b] - half;
            high[b] = middle[b] + half;
        }
        const first = voxelOf(low, .down);
        const last = voxelOf(high, .up);
        var regions = picovdb.nodesOf(first, last, 7);
        while (regions.next()) |region| {
            for (leavesOf(accessor, region)) |*leaf| {
                const origin = picovdb.slotOrigin(region, leaf.slot, 3, 4);
                if (!Area.isIn(origin, first, last)) continue;
                var voxel_box: picovdb.Box = .empty;
                voxel_box.addLeaf(origin, leaf);
                const from, const to = self.boxHere(voxel_box, reach);
                lane.markNear(from, to);
            }
        }
        // Of a grid that gets larger, most of the band is past the one here.
        if (self.known * self.scale > limit + HALF_LEAF) for (lane.states.items, 0..) |*state, i| {
            if (state.* != .near) continue;
            const distance = self.distanceAt(lane, self.there(pointOf(lane.leafAt(i), 3.5)));
            // What the values between voxels may be off by.
            if (@abs(distance) < self.known and @abs(distance) - 0.5 < (limit + HALF_LEAF) / self.scale) continue;
            state.* = if (distance < 0) .inside else .outside;
        };
    }

    /// The side of a leaf without voxels in the band.
    fn isInside(self: *const Placed, lane: *Lane, leaf: [3]i32) bool {
        const point = self.there(pointOf(leaf, 3.5));
        // The band is wider than the diagonal of a cell, so if a corner of the
        // cell is past it, the point is on the same side.
        const index = lane.leaves.accessor.get(voxelOf(point, .down));
        if (index < 2 and self.band > 2 * HALF_VOXEL) return index == 1;
        return self.distanceAt(lane, point) < 0;
    }

    fn distanceAt(self: *const Placed, lane: *Lane, point: [3]f64) f32 {
        const cell = voxelOf(point, .down);
        const first: [3]i32 = .{ cell[0] - 1, cell[1] - 1, cell[2] - 1 };
        var part: [4]f32 = @splat(0);
        for (part[0..3], point, cell) |*to, v, c| to.* = @floatCast(v - @as(f64, @floatFromInt(c)));
        return windows.between(lane.window.rowsAt(first, &lane.leaves), part, self.band, -self.band);
    }

    /// Fills the distances of a leaf, and which of them are right.
    fn fill(self: *const Placed, lane: *Lane, leaf: [3]i32, limit: f32, values: *Block, is_known: *Block) void {
        const window = &lane.window;
        const from = self.there(pointOf(leaf, 0));
        // How far it is in the grid to the next voxel of the model along each axis.
        var steps: [3][3]f64 = self.axes;
        var low = from;
        var high = from;
        for (&steps) |*step| for (step, &low, &high) |*v, *least, *most| {
            v.* /= self.scale;
            least.* += @min(v.* * 7, 0);
            most.* += @max(v.* * 7, 0);
        };
        const scale: f32 = @floatCast(self.scale);
        if (self.is_exact) {
            const first = voxelOf(from, .down);
            const all = window.fill(voxelOf(low, .down), voxelOf(high, .down), &lane.leaves);
            var away: [3]isize = @splat(0);
            for (&away, steps) |*to, step| for (step, @TypeOf(window.*).AWAY) |v, stride| {
                to.* += @as(isize, @intFromFloat(v)) * @as(isize, @intCast(stride));
            };
            const start: isize = if (all == null) @intCast(window.indexOf(first)) else 0;
            for (values, is_known, 0..) |*value, *known, n| {
                const x: isize, const y: isize, const z: isize = .{ @intCast(n / 64), @intCast(n / 8 % 8), @intCast(n % 8) };
                self.keep(all orelse window.values[@intCast(start + x * away[0] + y * away[1] + z * away[2])], limit, 1, value, known);
            }
            return;
        }
        var first = voxelOf(low, .down);
        var last = voxelOf(high, .down);
        for (&first, &last) |*a, *b| {
            a.* -= 1;
            b.* += 2;
        }
        if (window.fill(first, last, &lane.leaves)) |all| {
            for (values, is_known) |*value, *known| self.keep(all, limit, scale, value, known);
            return;
        }
        // From the first voxel that is at hand.
        var start: [4]f32 = @splat(0);
        for (start[0..3], from, first) |*to, v, a| to.* = @floatCast(v - @as(f64, @floatFromInt(a)));
        var along: [3][4]f32 = @splat(@splat(0));
        for (&along, steps) |*to, step| for (to[0..3], step) |*a, v| {
            a.* = @floatCast(v);
        };
        const furthest: Four = @floatFromInt(@as(@Vector(4, i32), window.size ++ .{4}) - @as(@Vector(4, i32), @splat(3)));
        const away: @Vector(4, i32) = .{ SIDE * SIDE, SIDE, 1, 0 };
        for (values, is_known, 0..) |*value, *known, n| {
            const x: f32, const y: f32, const z: f32 = .{ @floatFromInt(n / 64), @floatFromInt(n / 8 % 8), @floatFromInt(n % 8) };
            const at = @as(Four, start) + splat(x) * @as(Four, along[0]) + splat(y) * @as(Four, along[1]) + splat(z) * @as(Four, along[2]);
            const cell = lesser(4, greater(4, @floor(at), splat(1)), furthest);
            const row = @reduce(.Add, (@as(@Vector(4, i32), @intFromFloat(cell)) - @as(@Vector(4, i32), @splat(1))) * away);
            const rows: @TypeOf(window.*).Rows = .{ .values = window.values[@intCast(row)..] };
            self.keep(windows.between(rows, at - cell, self.band, -self.band), limit, scale, value, known);
        }
    }

    /// Takes over a distance of the grid.
    fn keep(self: *const Placed, distance: f32, limit: f32, scale: f32, value: *f32, is_known: *f32) void {
        const is_near = @abs(distance) < self.known;
        const own = distance * scale;
        value.* = if (is_near and @abs(own) < limit) own else if (distance < 0) -limit else limit;
        is_known.* = @floatFromInt(@intFromBool(is_near));
    }

    /// Finds the voxel whose data one of the model gets, or null if there is
    /// none near. It is the nearest one. The data of surface voxels is in the
    /// middle of their cells.
    pub fn sourceOf(self: *const Placed, accessor: *picovdb.Accessor, ijk: [3]i32, on: picovdb.Voxels) ?u32 {
        const point = self.there(pointOf(ijk, middleOf(on)));
        // All cells that the one of the voxel is in, or the voxels around the point.
        var reach: [3]f64 = @splat(0.5 + 1e-6);
        for (&reach, 0..) |*to, b| {
            if (on == .surface) {
                for (self.axes) |row| to.* += @abs(row[b]) / self.scale / 2;
            } else to.* += 0.5;
        }
        // Between voxels a wall that is thinner than one of them can end up in a
        // cell that it isn't in, so the paint is a little further off.
        return nearestTo(accessor, point, reach, on, if (on == .surface) 4 else 1);
    }
};

/// The grid that a solid is made from, for what its voxels have besides values.
pub const Source = struct {
    file: *const picovdb.File,
    index: usize,

    pub fn grid(self: Source) *const picovdb.Grid {
        return &self.file.grids.items[self.index];
    }

    /// The channel of the grid with the same kind of data as another one, if any.
    pub fn channelLike(self: Source, other: *const picovdb.Channel) ?*const picovdb.Channel {
        for (self.file.channels.items) |*own| {
            if (own.grid != self.index or own.on != other.on or own.format != other.format or own.components != other.components) continue;
            if (std.mem.eql(u8, own.name, other.name)) return own;
        }
        return null;
    }
};

/// How far a voxel's data is up from its first corner: that of surface voxels is
/// in the middle of their cells.
fn middleOf(on: picovdb.Voxels) f64 {
    return if (on == .surface) 0.5 else 0;
}

/// The index of the data of a voxel, if it has any.
pub fn dataAt(accessor: *picovdb.Accessor, ijk: [3]i32, on: picovdb.Voxels) ?u32 {
    const index = accessor.get(ijk);
    return if (on == .surface) accessor.surfaceIndex() else if (index > 1) index else null;
}

/// The voxel with data that is nearest to a point, of those at most this far from
/// it on each axis. If there is none it looks a voxel further, so many times.
pub fn nearestTo(accessor: *picovdb.Accessor, point: [3]f64, first_reach: [3]f64, on: picovdb.Voxels, times: usize) ?u32 {
    const middle = middleOf(on);
    // No other one can be nearer than this. Of two as near the lower one counts.
    var closest: [3]f64 = undefined;
    for (&closest, point) |*to, v| to.* = v - middle - 0.5;
    if (dataAt(accessor, voxelOf(closest, .up), on)) |source| return source;
    var reach = first_reach;
    for (0..times) |_| {
        var low: [3]f64 = undefined;
        var high: [3]f64 = undefined;
        for (&low, &high, point, reach) |*a, *b, v, r| {
            a.* = v - middle - r;
            b.* = v - middle + r;
        }
        var source: ?u32 = null;
        var least = std.math.inf(f64);
        var walk: picovdb.Walk = .init(voxelOf(low, .up), voxelOf(high, .down), null, 0, 1);
        while (walk.next()) |at| {
            var away: f64 = 0;
            for (pointOf(at, middle), point) |v, to| away += (v - to) * (v - to);
            if (away >= least) continue;
            source = dataAt(accessor, at, on) orelse continue;
            least = away;
        }
        if (source != null) return source;
        for (&reach) |*r| r.* += 1;
    }
    return null;
}

/// The leaves of a region of a grid.
pub fn leavesOf(accessor: *picovdb.Accessor, region: [3]i32) []const picovdb.Leaf {
    _ = accessor.get(region);
    if (accessor.lower == NONE) return &.{};
    const lower = &accessor.file.lowers.items[accessor.lower];
    return accessor.file.leaves.items[lower.leaf_base..][0..picovdb.countWords(&lower.words).children];
}

pub fn pointOf(ijk: [3]i32, off: f64) [3]f64 {
    return .{ @as(f64, @floatFromInt(ijk[0])) + off, @as(f64, @floatFromInt(ijk[1])) + off, @as(f64, @floatFromInt(ijk[2])) + off };
}

pub fn voxelOf(point: [3]f64, way: enum { down, up }) [3]i32 {
    var ijk: [3]i32 = undefined;
    for (&ijk, point) |*to, v| to.* = @intFromFloat(std.math.clamp(if (way == .down) @floor(v) else @ceil(v), -FURTHEST, FURTHEST));
    return ijk;
}

/// What a job keeps from region to region.
pub const Lane = struct {
    /// Of the leaves that were asked for, those with voxels in the band, and
    /// those that are all inside.
    near: LowerMask,
    inside: LowerMask,
    /// Has the distances of the near ones, and of some around them.
    area: Area,
    /// Those of each block of the area, if the surface matters.
    planes: std.ArrayList(Planes),
    /// The surface of a grid that grows, and which voxels know a disk of it.
    disks: std.ArrayList(Grown.Disk),
    marks: std.ArrayList(nearest.Marks),
    /// The region and the leaves around it that it needs: the first voxel, how
    /// many leaves there are along an axis, and what is known about each.
    first: [3]i32,
    side: usize,
    states: std.ArrayList(State),
    /// For `Solid.findLeast`: the square of how far each leaf is from the surface.
    squares: std.ArrayList(f32),
    leaves: windows.Leaves,
    window: windows.Window(Placed.SIDE),

    const State = enum { unknown, outside, inside, near };

    /// It is too large to copy.
    pub fn init(self: *Lane, solid: *const Solid) void {
        self.area = .{};
        self.planes = .empty;
        self.disks = .empty;
        self.marks = .empty;
        self.states = .empty;
        self.squares = .empty;
        self.window.init();
        if (solid.what.source()) |source| self.leaves.init(source.file, source.grid());
    }

    pub fn deinit(self: *Lane, gpa: Allocator) void {
        self.area.deinit(gpa);
        self.planes.deinit(gpa);
        self.disks.deinit(gpa);
        self.marks.deinit(gpa);
        self.states.deinit(gpa);
        self.squares.deinit(gpa);
    }

    fn leafAt(self: *const Lane, i: usize) [3]i32 {
        const at = [3]usize{ i / self.side / self.side, i / self.side % self.side, i % self.side };
        var leaf = self.first;
        for (&leaf, at) |*v, n| v.* += @intCast(8 * n);
        return leaf;
    }

    fn has(self: *const Lane, leaf: [3]i32) bool {
        for (leaf, self.first) |v, from| if (v < from or v - from >= 8 * self.side) return false;
        return true;
    }

    fn stateAt(self: *Lane, leaf: [3]i32) *State {
        var at: usize = 0;
        for (leaf, self.first) |v, from| at = at * self.side + @as(usize, @intCast(@divExact(v - from, 8)));
        return &self.states.items[at];
    }

    /// Marks the leaves that have voxels in a box.
    pub fn markNear(self: *Lane, low: [3]f64, high: [3]f64) void {
        const end: i32 = @intCast(8 * self.side - 1);
        var from = voxelOf(low, .up);
        var to = voxelOf(high, .down);
        for (&from, &to, self.first) |*a, *b, v| {
            a.* = @max(a.*, v);
            b.* = @min(b.*, v + end);
            if (a.* > b.*) return;
        }
        var walk = picovdb.nodesOf(from, to, 3);
        while (walk.next()) |leaf| self.stateAt(leaf).* = .near;
    }
};

/// A solid that is ready to be joined with a model.
pub const Solid = struct {
    what: What,
    /// How far from the surface distances matter, in voxels: to the end of the
    /// model's band, or further for a round seam.
    limit: f32,
    /// If the lanes have to say where the surface is.
    has_surface: bool,
    /// How many voxels away the values of one can come from.
    margin: i32,
    /// The distances, if they were worked out before.
    ready: ?Ready = null,

    /// The leaves that `find` listed for some regions. Those that `isNeeded` come
    /// first, and have values.
    pub const Ready = struct { area: *const Area, values: []const Block };

    pub const What = union(enum) {
        shape: *const Shape,
        grid: *const Placed,
        grown: *const Grown,

        pub fn source(self: What) ?Source {
            return switch (self) {
                .shape => null,
                inline .grid, .grown => |own| .{ .file = own.file, .index = own.index },
            };
        }
    };

    pub fn init(what: What, limit: f32, has_surface: bool) Error!Solid {
        switch (what) {
            .shape => |shape| for (shape.min, shape.max) |low, high| if (!(low <= high)) return error.BadShape,
            .grid, .grown => {},
        }
        return .{ .what = what, .limit = limit, .has_surface = has_surface, .margin = switch (what) {
            .shape => 0,
            .grid => |grid| try grid.passes(limit),
            .grown => |grown| grown.margin(limit),
        } };
    }

    /// The box in the model that has all voxels within the limit.
    fn box(self: *const Solid) [2][3]f64 {
        switch (self.what) {
            .grown => unreachable, // it takes the place of the model
            .grid => |grid| return grid.box(grid.around(self.limit)),
            .shape => |shape| {
                var corners: [2][3]f64 = undefined;
                for (&corners[0], &corners[1], shape.min, shape.max) |*low, *high, a, b| {
                    low.* = a - self.limit;
                    high.* = b + self.limit;
                }
                return corners;
            },
        }
    }

    /// Returns true if a region can have voxels inside the solid or within the limit.
    pub fn reaches(self: *const Solid, region: [3]i32) bool {
        const low, const high = self.box();
        for (low, high, region) |a, b, v| if (@as(f64, @floatFromInt(v)) + 127 < a or @as(f64, @floatFromInt(v)) > b) return false;
        return true;
    }

    /// Lists the regions that it reaches.
    pub fn addRegions(self: *const Solid, gpa: Allocator, found: *Regions) Error!void {
        switch (self.what) {
            inline .grid, .grown => |own| try own.addRegions(gpa, self.limit, found),
            .shape => {
                const low, const high = self.box();
                var count: f64 = 1;
                for (low, high) |a, b| {
                    if (!(@abs(a) <= Dab.FURTHEST and @abs(b) <= Dab.FURTHEST)) return error.BadShape;
                    count *= (b - a) / 128 + 1;
                }
                if (count > MOST_REGIONS) return error.GridTooLarge;
                var regions = picovdb.nodesOf(voxelOf(low, .down), voxelOf(high, .up), 7);
                while (regions.next()) |region| try found.put(gpa, region, {});
            },
        }
    }

    /// If a leaf is of a region, or its values say where the surface of one is: a
    /// cell has its corners one up.
    pub fn isNeeded(self: *const Solid, leaf: [3]i32, region: [3]i32) bool {
        const end: i32 = if (self.has_surface) 128 else 127;
        for (leaf, region) |v, from| if (v < from or v > from + end) return false;
        return true;
    }

    /// Finds which leaves of a region it has voxels in, of those that are wanted.
    /// Lists them in the area of the lane, with those around them that it needs.
    pub fn find(self: *const Solid, gpa: Allocator, lane: *Lane, region: [3]i32, wanted: *const LowerMask) Error!void {
        lane.near = .empty;
        lane.inside = .empty;
        lane.area.clearRetainingCapacity();
        if (wanted.findFirstSet() == null) return;
        // Passes take values from all around.
        const down: usize = @intCast(@divFloor(self.margin + 7, 8));
        const up = @max(down, @intFromBool(self.has_surface));
        lane.side = 16 + down + up;
        for (&lane.first, region) |*to, v| to.* = v - 8 * @as(i32, @intCast(down));
        try lane.states.resize(gpa, lane.side * lane.side * lane.side);
        switch (self.what) {
            .shape => |shape| try self.findLeaves(shape, lane),
            inline .grid, .grown => |own| {
                @memset(lane.states.items, .unknown);
                own.findLeaves(lane, self.limit);
            },
        }
        var slots = wanted.iterator(.{});
        while (slots.next()) |slot| switch (self.stateOf(lane, picovdb.slotOrigin(region, @intCast(slot), 3, 4))) {
            .unknown => unreachable,
            .outside => {},
            .inside => lane.inside.set(slot),
            .near => lane.near.set(slot),
        };
        if (lane.near.findFirstSet() == null) return;
        for (lane.states.items, 0..) |state, i| {
            if (state != .near) continue;
            const leaf = lane.leafAt(i);
            const from = 8 * @as(i32, @intCast(up));
            const to = 8 * @as(i32, @intCast(down));
            var near: picovdb.Walk = .init(.{ leaf[0] - from, leaf[1] - from, leaf[2] - from }, .{ leaf[0] + to, leaf[1] + to, leaf[2] + to }, region, 16, 8);
            while (near.next()) |own| if (lane.near.isSet(picovdb.lowerCoordToOffset(own))) {
                try lane.area.add(gpa, leaf, true);
                break;
            };
        }
    }

    /// Finds the leaves of a region, and their distances.
    pub fn fill(self: *const Solid, gpa: Allocator, lane: *Lane, region: [3]i32, wanted: *const LowerMask) Error!void {
        try self.find(gpa, lane, region, wanted);
        const area = &lane.area;
        if (area.leaves.items.len == 0) return;
        try area.reserve(gpa);
        if (self.has_surface or self.margin > 0) for (area.leaves.items) |*place| area.findAround(place, Sides{ .solid = self, .lane = lane });
        if (self.ready) |ready| {
            for (area.leaves.items, area.values.items) |*place, *values| values.* = ready.values[ready.area.blockAt(place.leaf)];
        } else switch (self.what) {
            .shape => |shape| for (area.leaves.items, area.values.items) |*place, *values| try shape.fill(floatsOf(place.leaf, 0), 1, values),
            .grid => |grid| {
                for (area.leaves.items, area.values.items, area.rest.items) |*place, *values, *is_known| grid.fill(lane, place.leaf, self.limit, values, is_known);
                if (self.margin > 0) try bands.widen(gpa, .{}, area, self.limit, self.margin);
            },
            .grown => |grown| try grown.fill(gpa, lane, region, self.limit),
        }
        if (!self.has_surface) return;
        try lane.planes.resize(gpa, area.leaves.items.len);
        for (lane.planes.items, area.values.items) |*planes, *values| planes.* = .of(values);
    }

    /// Fills `values` with the distances of a leaf from the surface. A grid gives
    /// `-limit` or `limit` for those that it doesn't know or that are further out.
    /// A shape can give distances past the limit. The solid can't be `grown`.
    pub fn measure(self: *const Solid, lane: *Lane, leaf: [3]i32, values: *Block) Error!void {
        switch (self.what) {
            .shape => |shape| {
                if (!isIn(leaf, self.box())) values.* = @splat(self.limit) else try shape.fill(floatsOf(leaf, 0), 1, values);
            },
            .grid => |grid| {
                var is_known: Block = undefined;
                grid.fill(lane, leaf, self.limit, values, &is_known);
            },
            .grown => unreachable, // it takes the place of the model
        }
    }

    /// Finds a lower bound for how far each leaf of a region is from the surface,
    /// in voxels. It is infinite only if all voxels of the leaf are further away
    /// than the limit. The solid can't be `grown`.
    pub fn findLeast(self: *const Solid, gpa: Allocator, lane: *Lane, region: [3]i32, least: *[16 * 16 * 16]f32) Error!void {
        const inf = std.math.inf(f32);
        const grid = switch (self.what) {
            .grown => unreachable,
            .grid => |grid| grid,
            .shape => |shape| {
                const corners = self.box();
                var parts: picovdb.Walk = .init(region, .{ region[0] + 127, region[1] + 127, region[2] + 127 }, null, 0, 64);
                while (parts.next()) |first| {
                    var values: Block = undefined;
                    try shape.fill(floatsOf(first, 3.5), 8, &values);
                    for (values, 0..) |distance, n| {
                        const leaf = picovdb.slotOrigin(first, @intCast(n), 3, 3);
                        least[picovdb.lowerCoordToOffset(leaf)] = if (isIn(leaf, corners)) @max(@abs(distance) - HALF_LEAF, 0) else inf;
                    }
                }
                return;
            },
        };
        // First find the leaves that may have voxels within 1 voxel of the surface.
        const around: usize = @intFromFloat(@ceil(self.limit / 8));
        const side = 16 + 2 * around;
        lane.side = side;
        for (&lane.first, region) |*to, v| to.* = v - 8 * @as(i32, @intCast(around));
        try lane.states.resize(gpa, side * side * side);
        @memset(lane.states.items, .unknown);
        grid.findLeaves(lane, 1);
        least.* = @splat(inf);
        if (std.mem.findScalar(Lane.State, lane.states.items, .near) == null) return;
        // Then find how far each leaf of the region is from the nearest of those.
        // The square of a distance is a sum over the axes, so each pass adds one
        // axis. After it, only the leaves of the region are left along that axis.
        try lane.squares.resize(gpa, 2 * side * side * side);
        var from = lane.squares.items[0 .. side * side * side];
        var to = lane.squares.items[side * side * side ..];
        for (from, lane.states.items) |*square, state| square.* = if (state == .near) 0 else inf;
        var rows = side * side;
        for (0..3) |axis| {
            // A pass reads along the first axis and writes that axis as the last
            // one. After three passes the order is the same again.
            @memset(to, inf);
            for (0..2 * around + 1) |j| {
                const away: f32 = @floatFromInt(@max(8 * (@max(j, around) - @min(j, around)), 7) - 7);
                for (0..rows) |row| for (0..16) |i| {
                    const own = &to[row * 16 + i];
                    own.* = @min(own.*, from[(i + j) * rows + row] + away * away);
                };
            }
            std.mem.swap([]f32, &from, &to);
            rows = if (axis == 0) side * 16 else 16 * 16;
        }
        for (least, from[0..least.len]) |*distance, square| {
            const away = @max(@sqrt(square) - 1, 0);
            if (away <= self.limit) distance.* = away;
        }
    }

    /// Returns true if a leaf has voxels in a box.
    fn isIn(leaf: [3]i32, corners: [2][3]f64) bool {
        for (leaf, corners[0], corners[1]) |v, low, high| if (@as(f64, @floatFromInt(v)) + 7 < low or @as(f64, @floatFromInt(v)) > high) return false;
        return true;
    }

    /// Asks a shape about the middle of each leaf.
    fn findLeaves(self: *const Solid, shape: *const Shape, lane: *Lane) Error!void {
        const corners = self.box();
        var walk: picovdb.Walk = .init(@splat(0), @splat(@intCast(lane.side - 1)), null, 0, 8);
        while (walk.next()) |part| {
            var values: Block = undefined;
            const first: [3]i32 = .{ lane.first[0] + 8 * part[0], lane.first[1] + 8 * part[1], lane.first[2] + 8 * part[2] };
            try shape.fill(floatsOf(first, 3.5), 8, &values);
            for (values, 0..) |distance, n| {
                const leaf = picovdb.slotOrigin(first, @intCast(n), 3, 3);
                if (!lane.has(leaf)) continue;
                lane.stateAt(leaf).* = if (!isIn(leaf, corners)) .outside else if (@abs(distance) < self.limit + HALF_LEAF) .near else if (distance < 0) .inside else .outside;
            }
        }
    }

    fn stateOf(self: *const Solid, lane: *Lane, leaf: [3]i32) Lane.State {
        const state = lane.stateAt(leaf);
        if (state.* == .unknown) state.* = if (self.isInside(lane, leaf)) .inside else .outside;
        return state.*;
    }

    /// The side of a leaf that has no voxels in the band.
    pub fn isInside(self: *const Solid, lane: *Lane, leaf: [3]i32) bool {
        return switch (self.what) {
            .shape => unreachable, // it is asked about all leaves before
            inline .grid, .grown => |own| own.isInside(lane, leaf),
        };
    }

    /// Tells an area about the leaves that it doesn't have.
    const Sides = struct {
        solid: *const Solid,
        lane: *Lane,

        pub fn isInside(self: Sides, ijk: [3]i32) bool {
            const leaf = picovdb.leafOrigin(ijk);
            // Others are too far from the region for their values to matter.
            return self.lane.has(leaf) and self.solid.stateOf(self.lane, leaf) == .inside;
        }
    };
};

inline fn splat(v: f32) Four {
    return @splat(v);
}

pub fn floatsOf(ijk: [3]i32, off: f32) [3]f32 {
    return .{ @as(f32, @floatFromInt(ijk[0])) + off, @as(f32, @floatFromInt(ijk[1])) + off, @as(f32, @floatFromInt(ijk[2])) + off };
}
