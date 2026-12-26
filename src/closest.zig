//! The place on a surface that is closest to a point: how far it is, and which
//! way. It needs nothing but the tree, so it is right after every edit, and
//! any number of threads can ask at once.
//!
//!   1. Near the surface, the values around the point tell which way it is.
//!      What is met there is only the first place: after edits a nearer one can
//!      be somewhere else.
//!   2. Go through the tree, outward from the point. The masks of the nodes tell
//!      which cells the surface passes through, and the values at the corners of
//!      a cell how near it can be there. If that is nearer than the best place
//!      so far, look at the eight parts of the cell.
//!   3. Move each new best place along the surface until it faces the point.
//!
//! Distances are linear between voxels, as for rays. The surface that both find
//! is the one that is drawn.

const std = @import("std");
const testing = std.testing;
const picovdb = @import("picovdb.zig");
const ray = @import("ray.zig");
const lengthOf = ray.lengthOf;

/// The search stops when no surface can be nearer than the best place by more
/// than this, in voxels.
const EXACT = 0.01;
/// How far the search looks at first, in voxels. Then twice as far each time.
const FIRST = 6;
/// How often a way turns at most.
const TURNS = 4;
/// How much further than its value a point looks for the surface at first.
const SLACK = 0.05;

/// Points can be this far from the origin along each axis.
pub const FURTHEST = 1 << 30;

/// Finds it in a grid of distances, no further than `furthest`. If there is
/// none, the hit has that as its distance, a normal of 0, and NONE for the
/// surface. The point has to be within FURTHEST.
pub fn closest(file: *const picovdb.File, grid: *const picovdb.Grid, point: [3]f64, furthest: f64) ray.Hit {
    var accessor: picovdb.Accessor = .init(file, grid);
    const here: Cell = .at(&accessor, point);
    var way: Way = .{ .accessor = &accessor, .from = point, .is_inside = here.value < 0 };
    // All of the surface is between these.
    var most: f64 = 0;
    for (point, grid.bounds_min, grid.bounds_max) |v, min, max| {
        const far = @max(v - @as(f64, @floatFromInt(min)), @as(f64, @floatFromInt(max)) + 1 - v);
        most += far * far;
    }
    most = @min(@sqrt(most), furthest) + EXACT;
    var search: Search = .{ .file = file, .grid = grid, .way = &way };
    if (here.value > grid.inside and here.value < grid.outside and way.meets(scaled(here.slope, -way.sideOf()), @abs(here.value) + SLACK)) {
        way.turn();
        search.is_found = way.length <= most;
    }
    var reach: f64 = FIRST;
    while (true) : (reach *= 2) {
        if (!search.is_found) way.length = @min(reach, most);
        search.run();
        if (search.is_found) return way.hitWithin(furthest);
        if (reach >= most) return way.nothing(furthest);
    }
}

/// A straight way from the point to the surface.
const Way = struct {
    accessor: *picovdb.Accessor,
    from: [3]f64,
    is_inside: bool,
    /// With a length of 1.
    to: [3]f64 = undefined,
    length: f64 = undefined,
    /// How the distance grows at the end.
    slope: [3]f64 = undefined,
    /// The surface voxel at the end, and its index.
    voxel: [3]i32 = undefined,
    surface: u32 = picovdb.NONE,

    fn at(self: *const Way, to: [3]f64, length: f64) [3]f64 {
        return .{ self.from[0] + to[0] * length, self.from[1] + to[1] * length, self.from[2] + to[2] * length };
    }

    /// Goes in this direction instead if that meets the surface. After `most`
    /// voxels it has to be on the other side.
    fn meets(self: *Way, direction: [3]f64, most: f64) bool {
        const long = lengthOf(direction);
        if (long == 0) return false;
        const to = scaled(direction, 1 / long);
        var low: f64 = 0;
        var high = most;
        var length = most;
        var end: Cell = .at(self.accessor, self.at(to, length));
        if ((end.value < 0) == self.is_inside) return false;
        for (0..64) |i| {
            if (@abs(end.value) < EXACT / 10.0) break;
            // Along the slope if that stays between the two sides, and halfway if it takes long.
            const next = length - end.value / dot(end.slope, to);
            length = if (i < 6 and next > low and next < high) next else (low + high) / 2;
            end = .at(self.accessor, self.at(to, length));
            if ((end.value < 0) == self.is_inside) low = length else high = length;
        } else return false;
        // The surface is between the end and the point as far on its other side, so it can be in the
        // cell of either. Cells that no mask marks aren't drawn.
        const step = 2 * end.value / @max(dot(end.slope, end.slope), 1e-30);
        const place = self.at(to, length);
        if (!self.endsIn(voxelOf(place)) and !self.endsIn(voxelOf(.{ place[0] - step * end.slope[0], place[1] - step * end.slope[1], place[2] - step * end.slope[2] }))) return false;
        self.to = to;
        self.length = length;
        self.slope = end.slope;
        return true;
    }

    /// False if this is no surface voxel.
    fn endsIn(self: *Way, voxel: [3]i32) bool {
        _ = self.accessor.get(voxel);
        self.surface = self.accessor.surfaceIndex() orelse return false;
        self.voxel = voxel;
        return true;
    }

    /// Turns to where the surface is nearer, until it faces the point.
    fn turn(self: *Way) void {
        var most: f64 = 1;
        for (0..TURNS) |_| {
            // The part of the way back that is along the surface.
            const out = dot(self.to, self.slope) / dot(self.slope, self.slope);
            var along: [3]f64 = undefined;
            for (&along, self.to, self.slope) |*a, t, s| a.* = (out * s - t) * self.length;
            const length = lengthOf(along);
            if (!(length > @min(0.01 * self.length, 0.05) + 1e-3)) return;
            const step = @min(1, most / length);
            var next = scaled(self.to, self.length);
            for (&next, along) |*n, a| n.* += a * step;
            // Past an edge the surface can be further away.
            if (!self.meets(next, self.length)) most = @min(most, length) / 2;
        }
    }

    fn sideOf(self: *const Way) f64 {
        return if (self.is_inside) -1 else 1;
    }

    fn nothing(self: *const Way, furthest: f64) ray.Hit {
        return .{ .distance = @floatCast(self.sideOf() * furthest), .voxel = voxelOf(self.from), .surface = picovdb.NONE, .normal = @splat(0) };
    }

    fn hitWithin(self: *const Way, furthest: f64) ray.Hit {
        if (self.length > furthest) return self.nothing(furthest);
        const side = self.sideOf();
        var hit: ray.Hit = .{ .distance = @floatCast(side * self.length), .voxel = self.voxel, .surface = self.surface, .normal = undefined };
        for (&hit.normal, self.to) |*to, v| to.* = @floatCast(-side * v);
        return hit;
    }
};

/// The distance between voxels, and how it grows along each axis.
const Cell = struct {
    value: f64,
    slope: [3]f64,

    fn at(accessor: *picovdb.Accessor, point: [3]f64) Cell {
        const low = voxelOf(point);
        var v: [8]f64 = undefined;
        for (&v, 0..) |*value, n| value.* = accessor.getValue(cornerOf(low, n));
        const x = point[0] - @floor(point[0]);
        const y = point[1] - @floor(point[1]);
        const z = point[2] - @floor(point[2]);
        const c = [4]f64{ mix(v[0], v[4], x), mix(v[1], v[5], x), mix(v[2], v[6], x), mix(v[3], v[7], x) };
        const d = [2]f64{ mix(c[0], c[2], y), mix(c[1], c[3], y) };
        return .{ .value = mix(d[0], d[1], z), .slope = .{
            mix(mix(v[4] - v[0], v[6] - v[2], y), mix(v[5] - v[1], v[7] - v[3], y), z),
            mix(c[2] - c[0], c[3] - c[1], z),
            d[1] - d[0],
        } };
    }
};

/// Looks for the place that is nearest.
const Search = struct {
    file: *const picovdb.File,
    grid: *const picovdb.Grid,
    /// The shortest one so far. Its length is how far to look until there is one.
    way: *Way,
    is_found: bool = false,
    /// The square of how near a cell has to be.
    limit: f32 = undefined,

    fn run(self: *Search) void {
        self.shorten();
        const start = self.grid.upper_start;
        const count = self.grid.upper_count;
        for (self.file.roots.items[start..][0..count], self.file.uppers.items[start..][0..count]) |root, *upper| {
            self.node(5, 7, &upper.words, picovdb.keyToCoord(root.key), upper.lower_base);
        }
    }

    fn shorten(self: *Search) void {
        // A bit more, as the squares are rounded.
        const most: f32 = @floatCast(@max(0, self.way.length - EXACT) * 1.000001);
        self.limit = most * most;
    }

    /// Goes through the children of a node, outward from the point.
    fn node(self: *Search, comptime bits: u5, comptime child_bits: u5, words: []const picovdb.MaskWord, origin: [3]i32, base: u32) void {
        const row_bits: u32 = @intCast((@as(u64, 1) << (1 << bits)) - 1);
        const x_axis: Axis(1 << bits, 1 << child_bits) = .init(self.way.from[0], origin[0]);
        const y_axis: Axis(1 << bits, 1 << child_bits) = .init(self.way.from[1], origin[1]);
        const z_axis: Axis(1 << bits, 1 << child_bits) = .init(self.way.from[2], origin[2]);
        var xs = row_bits;
        while (xs != 0) {
            const x = x_axis.takeNearest(&xs);
            if (x_axis.squares[x] >= self.limit) break;
            var ys = row_bits;
            while (ys != 0) {
                const y = y_axis.takeNearest(&ys);
                const square = x_axis.squares[x] + y_axis.squares[y];
                if (square >= self.limit) break;
                const first = (x << bits | y) << bits;
                const word = &words[first >> 5];
                var children = (word.state & word.value) >> @intCast(first & 31) & row_bits;
                while (children != 0) {
                    const z = z_axis.takeNearest(&children);
                    if (square + z_axis.squares[z] >= self.limit) break;
                    const slot = first + z;
                    const index = base + (word.counts >> 16) + @popCount(word.state & word.value & ((@as(u32, 1) << @intCast(slot & 31)) - 1));
                    const at = picovdb.slotOrigin(origin, slot, child_bits, bits);
                    if (bits == 5) {
                        const lower = &self.file.lowers.items[index];
                        self.node(4, 3, &lower.words, at, lower.leaf_base);
                    } else {
                        self.voxels(&self.file.leaves.items[index], at);
                    }
                }
            }
        }
    }

    fn voxels(self: *Search, leaf: *const picovdb.Leaf, origin: [3]i32) void {
        const x_axis: Axis(8, 1) = .init(self.way.from[0], origin[0]);
        const y_axis: Axis(8, 1) = .init(self.way.from[1], origin[1]);
        const z_axis: Axis(8, 1) = .init(self.way.from[2], origin[2]);
        for (&leaf.words, 0..) |*word, w| {
            var surface = word.state & word.value;
            while (surface != 0) : (surface &= surface - 1) {
                const n: u32 = @ctz(surface);
                if (x_axis.squares[w >> 1] + y_axis.squares[(w & 1) << 2 | n >> 3] + z_axis.squares[n & 7] >= self.limit) continue;
                const voxel = picovdb.slotOrigin(origin, @intCast(w << 5 | n), 0, 3);
                var values: [8]f64 = undefined;
                for (&values, 0..) |*value, corner| value.* = self.way.accessor.getValue(cornerOf(voxel, corner));
                var low: [3]f64 = undefined;
                for (&low, voxel, self.way.from) |*to, v, from| to.* = @as(f64, @floatFromInt(v)) - from;
                self.part(voxel, values, low, 1);
            }
        }
    }

    /// Looks for a nearer place in a cell, or in a part of one. It has these
    /// values at its corners, and starts at `low`, counted from the point.
    fn part(self: *Search, voxel: [3]i32, values: [8]f64, low: [3]f64, size: f64) void {
        const Many = @Vector(8, f64);
        const v: Many = values;
        const is_below = v < @as(Many, @splat(0));
        if (@reduce(.And, is_below) or !@reduce(.Or, is_below)) return;

        const most = self.way.length - EXACT;
        var square: f64 = 0;
        for (low) |l| {
            const gap = @max(0, l, -l - size);
            square += gap * gap;
        }
        if (@sqrt(square) >= most) return;

        const middle = [3]f64{ low[0] + size / 2, low[1] + size / 2, low[2] + size / 2 };
        const slope = [3]f64{
            @reduce(.Add, v * @as(Many, .{ -1, -1, -1, -1, 1, 1, 1, 1 })) / (4 * size),
            @reduce(.Add, v * @as(Many, .{ -1, -1, 1, 1, -1, -1, 1, 1 })) / (4 * size),
            @reduce(.Add, v * @as(Many, .{ -1, 1, -1, 1, -1, 1, -1, 1 })) / (4 * size),
        };
        // How far a place is in some direction, less a multiple of its value, is linear along each
        // axis. So it is nowhere less than at one of the corners. On the surface the value is 0, so
        // the surface isn't nearer than that either. This holds for any direction and multiple. The
        // ones here tell the most: to the cell, and against the slope for a flat surface.
        const steep = @max(lengthOf(slope), 1e-30);
        for ([_][3]f64{ scaled(middle, 1 / @max(lengthOf(middle), 1e-30)), scaled(slope, -self.way.sideOf() / steep) }) |to| {
            var far = v * @as(Many, @splat(-dot(to, slope) / (steep * steep)));
            far += @splat(dot(to, low));
            far += @as(Many, .{ 0, 0, 0, 0, 1, 1, 1, 1 }) * @as(Many, @splat(to[0] * size));
            far += @as(Many, .{ 0, 0, 1, 1, 0, 0, 1, 1 }) * @as(Many, @splat(to[1] * size));
            far += @as(Many, .{ 0, 1, 0, 1, 0, 1, 0, 1 }) * @as(Many, @splat(to[2] * size));
            if (@reduce(.And, far >= @as(Many, @splat(most)))) return;
        }

        // The surface passes through each edge that has an end on either side.
        var is_nearer = false;
        for (0..12) |edge| {
            const bit = @as(usize, 4) >> @intCast(edge / 4);
            const n = ([_]usize{ 0, 1, 2, 3, 0, 1, 4, 5, 0, 2, 4, 6 })[edge];
            if ((values[n] < 0) == (values[n + bit] < 0)) continue;
            var place = low;
            for (&place, 0..) |*to, i| to.* += size * @as(f64, @floatFromInt(n >> @intCast(2 - i) & 1));
            place[edge / 4] += size * values[n] / (values[n] - values[n + bit]);
            const length = lengthOf(place);
            if (!(length < self.way.length)) continue;
            self.way.length = length;
            self.way.to = if (length > 0) scaled(place, 1 / length) else scaled(slope, -self.way.sideOf() / steep);
            is_nearer = true;
        }
        if (is_nearer) {
            self.way.slope = slope;
            _ = self.way.endsIn(voxel);
            self.way.turn();
            self.is_found = true;
            self.shorten();
        }

        // What is smaller doesn't matter.
        if (size < EXACT / 2.0) return;
        // The values in the middle between two others, along one axis after the other.
        var all: [27]f64 = undefined;
        for (values, 0..) |value, n| all[(n >> 2) * 18 + (n >> 1 & 1) * 6 + (n & 1) * 2] = value;
        for ([_]usize{ 0, 2, 6, 8 }) |n| all[n + 9] = (all[n] + all[n + 18]) / 2;
        for ([_]usize{ 0, 2, 9, 11, 18, 20 }) |n| all[n + 3] = (all[n] + all[n + 6]) / 2;
        for ([_]usize{ 0, 3, 6, 9, 12, 15, 18, 21, 24 }) |n| all[n + 1] = (all[n] + all[n + 2]) / 2;
        // The nearest part first.
        const nearest = @as(usize, @intFromBool(middle[0] < 0)) << 2 | @as(usize, @intFromBool(middle[1] < 0)) << 1 | @intFromBool(middle[2] < 0);
        for (0..8) |i| {
            const n = i ^ nearest;
            const first = (n >> 2) * 9 + (n >> 1 & 1) * 3 + (n & 1);
            var own: [8]f64 = undefined;
            for (&own, [_]usize{ 0, 1, 3, 4, 9, 10, 12, 13 }) |*value, next| value.* = all[first + next];
            var from = low;
            for (&from, 0..) |*to, axis| to.* += size / 2 * @as(f64, @floatFromInt(n >> @intCast(2 - axis) & 1));
            self.part(voxel, own, from, size / 2);
        }
    }
};

/// The children of a node along one axis.
fn Axis(comptime count: comptime_int, comptime size: comptime_int) type {
    return struct {
        /// How far the nearest cell of each one is, squared.
        squares: [count]f32,
        /// How many start before the point.
        before: u6,

        const Self = @This();

        fn init(point: f64, origin: i32) Self {
            const Many = @Vector(count, f32);
            const from = point - @as(f64, @floatFromInt(origin));
            const first = @as(Many, @floatFromInt(std.simd.iota(i32, count))) * @as(Many, @splat(size));
            const here: Many = @splat(@floatCast(from));
            const gap = picovdb.greater(count, picovdb.greater(count, first - here, here - first - @as(Many, @splat(size))), @splat(0));
            return .{ .squares = gap * gap, .before = @intFromFloat(std.math.clamp(@floor(from / size) + 1, 0, count)) };
        }

        /// Takes the nearest one out of those that have a bit.
        inline fn takeNearest(self: *const Self, bits: *u32) u32 {
            const above: u32 = @truncate(@as(u64, bits.*) >> self.before << self.before);
            const below = bits.* & ~above;
            // One of the two can be 32, for none.
            const up: u32 = @ctz(above);
            const down: u32 = 31 -% @as(u32, @clz(below));
            const nearest = if (below == 0 or above != 0 and self.squares[up] < self.squares[down]) up else down;
            bits.* &= ~(@as(u32, 1) << @intCast(nearest));
            return nearest;
        }
    };
}

/// A way can end past the last voxel there is.
fn voxelOf(point: [3]f64) [3]i32 {
    var voxel: [3]i32 = undefined;
    for (&voxel, point) |*to, v| to.* = @intFromFloat(std.math.clamp(@floor(v), std.math.minInt(i32), std.math.maxInt(i32)));
    return voxel;
}

/// The corners of a cell in the order of the voxels in a leaf. After the last
/// voxel there is comes the first.
fn cornerOf(voxel: [3]i32, n: usize) [3]i32 {
    return .{ voxel[0] +% @as(i32, @intCast(n >> 2)), voxel[1] +% @as(i32, @intCast(n >> 1 & 1)), voxel[2] +% @as(i32, @intCast(n & 1)) };
}

fn mix(a: f64, b: f64, t: f64) f64 {
    return a + (b - a) * t;
}

fn dot(a: [3]f64, b: [3]f64) f64 {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

fn scaled(v: [3]f64, by: f64) [3]f64 {
    return .{ v[0] * by, v[1] * by, v[2] * by };
}

const model = @import("model.zig");
const Model = model.Model;
const Shape = model.Shape;

/// Where the surface passes between two voxels next to each other. These places
/// are exactly on it.
fn placesOn(of: *const Model) ![]const [3]f64 {
    const grid = &of.file.grids.items[0];
    var accessor: picovdb.Accessor = .init(&of.file, grid);
    var places: std.ArrayList([3]f64) = .empty;
    errdefer places.deinit(testing.allocator);
    var x = grid.bounds_min[0] - 1;
    while (x <= grid.bounds_max[0]) : (x += 1) {
        var y = grid.bounds_min[1] - 1;
        while (y <= grid.bounds_max[1]) : (y += 1) {
            var z = grid.bounds_min[2] - 1;
            while (z <= grid.bounds_max[2]) : (z += 1) {
                const here: f64 = accessor.getValue(.{ x, y, z });
                for ([_][3]i32{ .{ x + 1, y, z }, .{ x, y + 1, z }, .{ x, y, z + 1 } }, 0..) |next, axis| {
                    const there: f64 = accessor.getValue(next);
                    if ((here < 0) == (there < 0)) continue;
                    var place: [3]f64 = .{ @floatFromInt(x), @floatFromInt(y), @floatFromInt(z) };
                    place[axis] += here / (here - there);
                    try places.append(testing.allocator, place);
                }
            }
        }
    }
    return places.toOwnedSlice(testing.allocator);
}

/// The place is on the surface, and none of the others is nearer.
fn checkHit(of: *const Model, places: []const [3]f64, point: [3]f32, hit: ray.Hit) !void {
    errdefer std.debug.print("at {any}: {any}\n", .{ point, hit });
    const p: [3]f64 = .{ point[0], point[1], point[2] };
    var accessor: picovdb.Accessor = .init(&of.file, &of.file.grids.items[0]);
    var place: [3]f64 = undefined;
    for (&place, p, hit.normal) |*to, v, n| to.* = v - @as(f64, n) * hit.distance;
    try testing.expectApproxEqAbs(0, Cell.at(&accessor, place).value, 0.02);
    _ = accessor.get(hit.voxel);
    try testing.expectEqual(accessor.surfaceIndex(), hit.surface);
    for (place, hit.voxel) |v, first| try testing.expectApproxEqAbs(@as(f64, @floatFromInt(first)) + 0.5, v, 0.51);
    var length: f32 = 0;
    for (hit.normal) |n| length += n * n;
    try testing.expectApproxEqAbs(1, length, 1e-5);
    try testing.expectEqual(hit.distance < 0, Cell.at(&accessor, p).value < 0);
    var least = std.math.inf(f64);
    for (places) |q| least = @min(least, lengthOf(.{ q[0] - p[0], q[1] - p[1], q[2] - p[2] }));
    try testing.expect(@abs(hit.distance) <= least + 2 * EXACT);
}

test "the closest place on a ball" {
    var prng: std.Random.DefaultPrng = .init(5);
    const random = prng.random();
    for ([_]picovdb.Format{ .u8, .u16, .f16, .f32 }) |format| for ([_]f32{ 2, 3, 6 }) |half_width| {
        const c = [3]f32{ 4090.3, -0.4, 5.1 - 4096 };
        var ball: Model = try .create(testing.allocator, format, half_width);
        defer ball.deinit();
        try ball.combineShape(&.sphere(c, 40), @splat(0), .@"union");
        const places = try placesOn(&ball);
        defer testing.allocator.free(places);
        for (0..80) |i| {
            var way: [3]f64 = undefined;
            for (&way) |*v| v.* = random.floatNorm(f64);
            way = scaled(way, 1 / lengthOf(way));
            const away = random.float(f32) * @as(f32, if (i % 2 == 0) 44 else 400);
            var point: [3]f32 = undefined;
            for (&point, c, way) |*to, v, w| to.* = v + @as(f32, @floatCast(w)) * away;
            const hit = try ball.closest(point, std.math.inf(f32));
            errdefer std.debug.print("{t}, {d} from the middle: {any}\n", .{ format, away, hit });
            try testing.expectApproxEqAbs(away - 40, hit.distance, 0.06);
            try checkHit(&ball, places, point, hit);
            const nothing = try ball.closest(point, @abs(hit.distance) * 0.99);
            try testing.expectEqual(hit.distance * 0.99, nothing.distance);
            try testing.expectEqual(picovdb.NONE, nothing.surface);
            // Near the middle, all ways are as good.
            const normal: [3]f64 = .{ hit.normal[0], hit.normal[1], hit.normal[2] };
            if (away > 10) try testing.expect(dot(normal, way) > 0.99);
            // The surface faces the point there. The steps of u8 make it a bit rough.
            if (format == .u8 or @abs(hit.distance) < 1) continue;
            var accessor: picovdb.Accessor = .init(&ball.file, &ball.file.grids.items[0]);
            const slope = Cell.at(&accessor, .{ point[0] - normal[0] * hit.distance, point[1] - normal[1] * hit.distance, point[2] - normal[2] * hit.distance }).slope;
            try testing.expect(dot(normal, slope) / lengthOf(slope) > 0.996);
        }
    };
}

test "the closest place is on the surface, not where solids were joined" {
    // The face of the one is inside of the other.
    var two: Model = try .create(testing.allocator, .u16, 3);
    defer two.deinit();
    try two.combineShape(&.box(.{ -30, 0, 0 }, .{ 30.5, 30, 30 }, 0), @splat(0), .@"union");
    try two.combineShape(&.box(.{ 30, 0, 0 }, .{ 30.2, 30, 30 }, 0), @splat(0), .@"union");
    for ([_]f32{ -3, -0.4, 0, 0.3, 2 }) |x| {
        const hit = try two.closest(.{ x, 12.2, 0 }, std.math.inf(f32));
        try testing.expectApproxEqAbs(-17.8, hit.distance, 0.01);
        try testing.expectApproxEqAbs(1, hit.normal[1], 1e-3);
    }
}

test "the closest place on a box, also with a limit" {
    // Its faces are on the voxels, or between them.
    for ([_]picovdb.Format{ .u8, .u16, .f16, .f32 }) |format| for ([_][3]f32{ .{ 12, 8, 20 }, .{ 12.3, 8.1, 20.6 } }) |half| {
        var prng: std.Random.DefaultPrng = .init(3);
        const random = prng.random();
        var box: Model = try .create(testing.allocator, format, 3);
        defer box.deinit();
        try box.combineShape(&.box(@splat(0), half, 0), @splat(0), .@"union");
        const places = try placesOn(&box);
        defer testing.allocator.free(places);
        for (0..400) |i| {
            var point: [3]f32 = undefined;
            for (&point, half) |*v, h| {
                v.* = (random.float(f32) * 2 - 1) * (h + @as(f32, if (i % 3 == 0) 1 else 30));
                if (i % 2 == 0) v.* = @round(v.*);
            }
            const hit = try box.closest(point, std.math.inf(f32));
            try checkHit(&box, places, point, hit);
            // Over a face there is no edge to be rounded off.
            var over: u32 = 0;
            for (point, half) |v, h| over += @intFromBool(@abs(v) < h - 2);
            if (over == 2) for (point, half) |v, h| if (@abs(v) > h) try testing.expectApproxEqAbs(@abs(v) - h, hit.distance, 0.05);
            // A limit hides nothing that is nearer.
            const length = @abs(hit.distance);
            for ([_]f32{ 0.03, 0.2, 1, 9 }) |more| {
                const same = try box.closest(point, length + more);
                errdefer std.debug.print("{t}, {any}, {any}: {any}, not {any}\n", .{ format, half, point, same, hit });
                try testing.expectApproxEqAbs(hit.distance, same.distance, 0.03);
                try testing.expect(same.surface != picovdb.NONE);
            }
        }
    };
}

test "the closest place on a wall that is thinner than a voxel" {
    var wall: Model = try .create(testing.allocator, .u16, 3);
    defer wall.deinit();
    try wall.combineShape(&.box(.{ 0, 0.1, 0 }, .{ 40, 0.45, 40 }, 0), @splat(0), .@"union");
    for ([_]f32{ -20, -2.5, -0.6, 0.1, 0.2, 0.8, 3, 60 }) |y| {
        const hit = try wall.closest(.{ 3.3, y, -7.6 }, std.math.inf(f32));
        try testing.expectApproxEqAbs(@abs(y - 0.1) - 0.45, hit.distance, 0.15);
    }

    // The place is at the rim, and only a small part of a cell has it.
    var plate: Model = try .create(testing.allocator, .u16, 3);
    defer plate.deinit();
    try plate.combineShape(&.box(@splat(0), .{ 0.05, 20, 20 }, 0), @splat(0), .@"union");
    try testing.expectApproxEqAbs(6.48, (try plate.closest(.{ -1.62, 25.7, 22.59 }, std.math.inf(f32))).distance, 0.05);
}

test "the closest place after many strokes" {
    var prng: std.Random.DefaultPrng = .init(9);
    const random = prng.random();
    // The move brush leaves values that are too large, and a wide band has many of them.
    for ([_]picovdb.Format{ .u8, .u16, .f32 }, [_]f32{ 3, 3, 8 }) |format, half_width| {
        var many: Model = try .create(testing.allocator, format, half_width);
        defer many.deinit();
        for (0..60) |i| {
            var dab: model.Dab = undefined;
            for (&dab.from, &dab.to) |*from, *to| {
                from.* = random.float(f32) * 40 - 20;
                to.* = from.* + random.float(f32) * 20 - 10;
            }
            dab.radius = 4 + random.float(f32) * 6;
            const kinds = [_]model.Brush.Kind{ .add, .add, .carve, .smooth, .move };
            try many.stroke(.{ .kind = kinds[i % kinds.len], .strength = if (i % 2 == 0) 1 else 0.5 }, &.{dab});
            many.endStroke();
            if (i % 9 == 8) _ = try many.undo();
            if (i % 7 != 6) continue;
            const places = try placesOn(&many);
            defer testing.allocator.free(places);
            for (0..100) |_| {
                var point: [3]f32 = undefined;
                for (&point) |*v| v.* = random.float(f32) * 100 - 50;
                try checkHit(&many, places, point, try many.closest(point, std.math.inf(f32)));
            }
        }
    }
}

test "the closest place is not always where the values lead" {
    for ([_]picovdb.Format{ .u8, .u16, .f16, .f32 }) |format| {
        // The plate is thinner after the stroke, but the values in it don't tell.
        var plate: Model = try .create(testing.allocator, format, 3);
        defer plate.deinit();
        try plate.combineShape(&.box(@splat(0), .{ 7, 1.3, 7 }, 0), @splat(0), .@"union");
        try plate.stroke(.{ .kind = .move }, &.{.{ .from = .{ -1, -2, 1 }, .to = .{ 0, -1, -3 }, .radius = 4 }});
        for ([_]f32{ 1, std.math.inf(f32) }) |furthest| try testing.expectApproxEqAbs(-0.893, (try plate.closest(@splat(0), furthest)).distance, 0.01);
        // The corner is nearer than the three faces that the values count from.
        var corner: Model = try .create(testing.allocator, format, 3);
        defer corner.deinit();
        try corner.combineShape(&.box(@splat(9.4), @splat(10), 0), @splat(0), .@"union");
        const hit = try corner.closest(@splat(0), std.math.inf(f32));
        const onto = (try corner.trace(@splat(-5), @splat(1), 100, .now)).?;
        try testing.expectApproxEqAbs(onto.distance - 5 * @sqrt(3.0), hit.distance, 0.02);
    }
}

test "a model with nothing in it has no closest place" {
    var none: Model = try .create(testing.allocator, .u16, 3);
    defer none.deinit();
    for (0..2) |i| {
        for ([_]f32{ 0, 7, std.math.inf(f32) }) |furthest| {
            const hit = try none.closest(.{ 1, 2, 3 }, furthest);
            try testing.expectEqual(ray.Hit{ .distance = furthest, .voxel = .{ 1, 2, 3 }, .surface = picovdb.NONE, .normal = @splat(0) }, hit);
        }
        if (i == 0) {
            try none.combineShape(&.sphere(@splat(0), 9), @splat(0), .@"union");
            try none.combineShape(&.sphere(@splat(0), 19), @splat(0), .subtract);
        }
    }
}

test "the closest place from very far away" {
    var ball: Model = try .create(testing.allocator, .u16, 3);
    defer ball.deinit();
    try ball.combineShape(&.sphere(@splat(0), 9), @splat(0), .@"union");
    for ([_]f32{ 1e4, 1e6, FURTHEST }) |x| {
        const hit = try ball.closest(.{ -x, 0, 0 }, std.math.inf(f32));
        try testing.expectApproxEqRel(x - 9, hit.distance, 1e-6);
        try testing.expectApproxEqAbs(-1, hit.normal[0], 1e-3);
        const slanted = try ball.closest(.{ -0.17 * x, 0.75 * x, 0.89 * x }, std.math.inf(f32));
        try testing.expect(slanted.surface != picovdb.NONE);
    }
    // The surface of a thin disk is easy to go past.
    var disk: Model = try .create(testing.allocator, .u8, 3);
    defer disk.deinit();
    try disk.combineShape(&.cylinder(.{ -1.98, 1.59, 1.59 }, .{ 1.98, -1.59, -1.59 }, 50), @splat(0), .@"union");
    const far = try disk.closest(.{ 1073038976, 1059051264, 1060845120 }, std.math.inf(f32));
    try testing.expectApproxEqRel(1.8434734e9, far.distance, 1e-6);
    for ([_]f32{ 2 * FURTHEST, std.math.inf(f32), std.math.nan(f32) }) |bad| try testing.expectError(error.BadPoint, ball.closest(.{ 0, 0, bad }, 1));
    for ([_]f32{ -1, std.math.nan(f32) }) |bad| try testing.expectError(error.BadPoint, ball.closest(@splat(0), bad));
}
