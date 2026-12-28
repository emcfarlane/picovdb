//! Finds how far voxels are from a surface, much further out than a band reaches.
//! The way of a voxel is the vector from it to a point of the surface, the nearest
//! one found so far. The voxels near the surface find their points from the
//! distances that are known there. The others take the points of the voxels next to
//! them, until none finds a nearer one. Such a point can be a little to the side of
//! the nearest one, so the way can be a little too long. The further away the voxel
//! is, the smaller this error is. `Surface` corrects it.

const std = @import("std");
const picovdb = @import("picovdb.zig");
const areas = @import("area.zig");
const Area = areas.Area;
const Block = areas.Block;
const Eight = areas.Eight;
const Jobs = @import("jobs.zig").Jobs;
const greater = picovdb.greater;
const lesser = picovdb.lesser;

const Short = @Vector(8, i16);
const Squares = @Vector(8, u32);
const Which = @Vector(8, bool);

/// The ways of the voxels of a leaf.
pub const Ways = struct {
    /// How far the point is from the voxel along each axis, in parts of a voxel
    /// (`partsFor`). A voxel without a point has NOTHING, which is further than all
    /// others.
    along: [3][512]i16,
    /// Which voxels are inside: one word for each x, with a byte for each y and a
    /// bit for each z.
    inside: [8]u64,
    /// The rows with new ways that the leaves next to this one haven't read, and the
    /// rows that may find nearer points, with a bit for each.
    fresh: u64,
    due: u64,

    const NOTHING = std.math.maxInt(i16);

    /// Stands for a leaf that isn't there.
    const none: Ways = .{ .along = @splat(@splat(NOTHING)), .inside = @splat(0), .fresh = 0, .due = 0 };

    /// Finds the points of the voxels near the surface from the distances of the
    /// leaf. `near.widen(wide)` gives these with a border of one voxel, which has to
    /// be infinite where there is no leaf, and negative inside. `near.isInside(ijk)`
    /// tells the side of a voxel in this leaf or one next to it, counted from the
    /// first voxel of this one.
    pub fn init(self: *Ways, values: *const Block, parts: i16, near: anytype) void {
        self.* = none;
        var has_near = false;
        for (0..64) |row| {
            const value: Eight = values[row * 8 ..][0..8].*;
            self.inside[row / 8] |= @as(u64, @as(u8, @bitCast(value < splat(0)))) << @intCast(row % 8 * 8);
            has_near = has_near or @reduce(.Or, @abs(value) <= splat(KNOWN));
        }
        if (!has_near) return;
        var wide: Area.Wide = undefined;
        near.widen(&wide);
        for (0..64) |row| {
            const way, const has_way = pointsOf(&wide, row, near);
            if (!@reduce(.Or, has_way)) continue;
            for (&self.along, way) |*to, along| {
                const scaled = @select(f32, has_way, along * splat(@floatFromInt(parts)), splat(0));
                to[row * 8 ..][0..8].* = @select(i16, has_way, @as(Short, @intFromFloat(@round(scaled))), @as(Short, @splat(NOTHING)));
            }
            self.fresh |= @as(u64, 1) << @intCast(row);
        }
        self.due = rowsNear(self.fresh);
    }

    /// How far the voxels of a row are from the surface, in voxels and at most the
    /// limit. Negative inside.
    pub fn distances(self: *const Ways, row: usize, parts: i16, limit: f32) Eight {
        const length = @sqrt(@as(Eight, @floatFromInt(squaresOf(self.rowAt(row * 8))))) / splat(@floatFromInt(parts));
        const far = lesser(8, length, splat(limit));
        return @select(f32, self.insideOf(row), -far, far);
    }

    /// The way of a voxel, in voxels, or null if it has none.
    pub fn wayOf(self: *const Ways, n: usize, parts: i16) ?[3]f32 {
        if (self.along[0][n] == NOTHING) return null;
        var way: [3]f32 = undefined;
        for (&way, &self.along) |*to, *along| to.* = @as(f32, @floatFromInt(along[n])) / @as(f32, @floatFromInt(parts));
        return way;
    }

    fn rowAt(self: *const Ways, at: usize) [3]Short {
        return .{ self.along[0][at..][0..8].*, self.along[1][at..][0..8].*, self.along[2][at..][0..8].* };
    }

    fn insideOf(self: *const Ways, row: usize) Which {
        return @bitCast(@as(u8, @truncate(self.inside[row / 8] >> @intCast(row % 8 * 8))));
    }
};

/// Voxels that are at most this many voxels from the surface can find their points
/// from the distances.
const KNOWN = 2;

/// Values count as distances if their slope is no further from 1 than this. Near an
/// edge the slope between voxels is lower.
const SLACK = 0.2;

/// How many parts to divide a voxel into, so that ways of up to `furthest` voxels
/// fit in an i16: 256, or fewer for long ways.
pub fn partsFor(furthest: f32) i16 {
    var parts: i16 = 256;
    while ((furthest + 2) * @as(f32, @floatFromInt(parts)) > Ways.NOTHING and parts > 1) parts = @divExact(parts, 2);
    return parts;
}

/// The ways of a row of voxels near the surface, in voxels, and which of them have
/// one.
fn pointsOf(wide: *const Area.Wide, row: usize, near: anytype) struct { [3]Eight, Which } {
    const zero = splat(0);
    const one = splat(1);
    const at = Area.rowOf(row);
    const value: Eight = wide[at..][0..8].*;
    const is_inside = value < zero;
    const pairs = Area.neighbors(wide, at);
    // How often the distance to the surface along each axis fits in a voxel,
    // negative if the surface is below. 0 if it isn't within a voxel there.
    var steep: [3]Eight = undefined;
    var slope: [3]Eight = undefined;
    var sum = zero;
    var most = zero;
    var steepness = zero;
    for (&steep, &slope, pairs) |*to, *half, pair| {
        to.* = zero;
        for (pair, [2]f32{ -1, 1 }) |other, side| {
            const crosses = (is_inside != (other < zero)) & (@abs(other) < splat(std.math.inf(f32)));
            const times = lesser(8, (@abs(value) + @abs(other)) / @abs(value), splat(1000));
            to.* = @select(f32, crosses & (times > @abs(to.*)), times * splat(side), to.*);
        }
        sum += to.* * to.*;
        most = greater(8, most, @abs(to.*));
        half.* = (pair[1] - pair[0]) * splat(0.5);
        steepness += half.* * half.*;
    }
    // Next to the surface, take the nearest point of the plane through the places
    // where the axes meet the surface. In a corner that plane is in front of both
    // sides, so take the nearest of those places. It is a corner if the value is
    // closer to the distance of that place than to the distance of the plane.
    const is_next = sum > zero;
    const flat = one / @sqrt(greater(8, sum, one));
    const single = one / greater(8, most, one);
    const is_corner = @abs(@abs(value) - flat) > @abs(@abs(value) - single);
    var way: [3]Eight = undefined;
    for (&way, steep) |*to, times| {
        to.* = @select(f32, is_corner, @select(f32, @abs(times) == most, one / times, zero), times * flat * flat);
    }

    // Other voxels, and those that are more than 0.5 from the surface, follow the
    // slope to it. Only the slope leads to the points on an edge.
    const length = @sqrt(greater(8, steepness, splat(1e-6)));
    const is_known = (@abs(value) <= splat(KNOWN)) & (@abs(length - one) < splat(SLACK)) & (~is_next | (@abs(value) > splat(0.5)));
    if (!@reduce(.Or, is_known)) return .{ way, is_next };
    var ways: [3][8]f32 = .{ way[0], way[1], way[2] };
    var down: [3][8]f32 = undefined;
    var below: [3][8]f32 = undefined;
    const half = @select(f32, is_inside, splat(-0.5), splat(0.5));
    for (&down, &below, slope) |*to, *deeper, part| {
        to.* = -part * value / length;
        deeper.* = -part * (value + half) / length;
    }
    var has_way: [8]bool = is_next;
    for (@as([8]bool, is_known), &has_way, 0..) |is_one, *has, z| {
        if (!is_one) continue;
        // Where solids were joined, some values are the distance to a surface that
        // is gone. So half a voxel past the point there has to be a cell with voxels
        // on both sides.
        var cell: [3]i32 = undefined;
        for (&cell, &below, [3]usize{ row / 8, row % 8, z }) |*to, *along, from| to.* = @as(i32, @intCast(from)) + @as(i32, @intFromFloat(@floor(along[z])));
        if (!hasSurface(near, cell)) continue;
        for (&ways, &down) |*to, *along| to[z] = along[z];
        has.* = true;
    }
    return .{ .{ ways[0], ways[1], ways[2] }, has_way };
}

/// If the surface goes through the cell that has a voxel as its first corner.
fn hasSurface(near: anytype, cell: [3]i32) bool {
    const is_inside = near.isInside(cell);
    return for (1..8) |corner| {
        if (near.isInside(picovdb.slotOrigin(cell, @intCast(corner), 0, 1)) != is_inside) break true;
    } else false;
}

/// The given rows of a leaf and the ones next to them, a bit for each.
fn rowsNear(rows: u64) u64 {
    const last: u64 = 0x8080_8080_8080_8080; // y = 7
    return rows | rows << 8 | rows >> 8 | (rows & ~last) << 1 | (rows & ~(last >> 7)) >> 1;
}

fn squaresOf(way: [3]Short) Squares {
    var sum: Squares = @splat(0);
    for (way) |along| {
        const long: @Vector(8, i32) = along;
        sum += @as(Squares, @bitCast(long * long));
    }
    return sum;
}

/// Passes the points on from voxel to voxel, until none finds a nearer one.
/// `with.furthest(block, row, inside)` returns the longest that the ways of a row
/// can be, in voxels. Voxels further away get no point.
///
/// A leaf only reads the six that share a side with it. So every other leaf, as on a
/// checkerboard, can change in place at the same time, and the result doesn't depend
/// on the jobs.
pub fn passOn(jobs: Jobs, area: *const Area, ways: []Ways, parts: i16, with: anytype) void {
    var front: f32 = 0;
    var is_first = true;
    var is_open: std.atomic.Value(bool) = .init(true);
    while (is_open.raw) {
        is_open.raw = false;
        for ([2]i32{ 0, 1 }) |parity| {
            front += STEP;
            jobs.each(ways.len, Area.PART, Pass(@TypeOf(with)){ .area = area, .ways = ways, .parts = parts, .with = with, .front = front, .parity = parity, .is_first = is_first, .is_open = &is_open });
            is_first = false;
        }
    }
}

/// How much longer the ways can get in each pass, in voxels. Without this limit many
/// voxels would get points that nearer ones then replace.
const STEP = 8;

fn Pass(comptime With: type) type {
    return struct {
        area: *const Area,
        ways: []Ways,
        parts: i16,
        with: With,
        /// No way can be longer than this yet, in voxels.
        front: f32,
        parity: i32,
        is_first: bool,
        is_open: *std.atomic.Value(bool),

        const Self = @This();

        pub fn run(self: Self, _: usize, first: usize, end: usize) void {
            for (self.area.leaves.items[first..end], first..) |*place, block| {
                if ((place.leaf[0] ^ place.leaf[1] ^ place.leaf[2]) >> 3 & 1 == self.parity) self.leaf(place, block);
            }
        }

        fn leaf(self: *const Self, place: *const Area.Place, block: usize) void {
            const own = &self.ways[block];
            var near: [6]*const Ways = undefined;
            for (&near, [6]usize{ 4, 22, 10, 16, 12, 14 }, 0..) |*to, n, side| {
                const other = place.around[n];
                to.* = if (other < Area.INSIDE) &self.ways[other] else &Ways.none;
                const fresh = to.*.fresh;
                // The rows of a leaf go along z, and y counts faster than x.
                own.due |= switch (side) {
                    0 => fresh >> 56,
                    1 => fresh << 56,
                    2 => fresh >> 7 & 0x0101_0101_0101_0101,
                    3 => fresh << 7 & 0x8080_8080_8080_8080,
                    else => fresh,
                };
            }
            // After the first pass, the leaves next to this one have read all that
            // is in `fresh`.
            if (!self.is_first) own.fresh = 0;
            var later = own.due;
            if (later == 0) return;
            own.due = 0;
            // Go through the rows up and down in turn, until none changes. Those
            // with ways that are longer than `front` stay due.
            var is_up = true;
            while (later != 0) : (is_up = !is_up) {
                var now = later;
                later = 0;
                while (now != 0) {
                    const n: u6 = @intCast(if (is_up) @ctz(now) else 63 - @clz(now));
                    const bit = @as(u64, 1) << n;
                    now ^= bit;
                    const is_new, const waits = self.row(own, &near, block, n);
                    if (waits) own.due |= bit;
                    if (!is_new) continue;
                    own.fresh |= bit;
                    const others = rowsNear(bit) ^ bit;
                    const ahead = if (is_up) ~(bit | (bit - 1)) else bit - 1;
                    now |= others & ahead;
                    later |= others & ~ahead;
                }
            }
            if (own.due | own.fresh != 0) self.is_open.store(true, .monotonic);
        }

        /// Lets a row try the points of the voxels next to it. Returns if it took
        /// one, and if one has to wait for a later pass.
        fn row(self: *const Self, own: *Ways, near: *const [6]*const Ways, block: usize, n: usize) [2]bool {
            const at = n * 8;
            var best = own.rowAt(at);
            var least = squaresOf(best);
            const before = least;
            self.attempt(&best, &least, if (n >= 8) own.rowAt(at - 64) else near[0].rowAt(at + 448), 0, false);
            self.attempt(&best, &least, if (n < 56) own.rowAt(at + 64) else near[1].rowAt(at - 448), 0, true);
            self.attempt(&best, &least, if (n % 8 > 0) own.rowAt(at - 8) else near[2].rowAt(at + 56), 1, false);
            self.attempt(&best, &least, if (n % 8 < 7) own.rowAt(at + 8) else near[3].rowAt(at - 56), 1, true);
            self.alongZ(&best, &least, near, at);
            if (!@reduce(.Or, least < before)) return .{ false, false };

            const parts = splat(@floatFromInt(self.parts));
            const furthest = greater(8, self.with.furthest(block, n, own.insideOf(n)), splat(0)) * parts;
            const most: Squares = @intFromFloat(furthest * furthest);
            const front = splat(self.front) * parts;
            const ready: Squares = @intFromFloat(front * front);
            const wanted = (least < before) & (least <= most);
            const is_new = wanted & (least <= ready);
            const waits = @reduce(.Or, wanted & (least > ready));
            if (!@reduce(.Or, is_new)) return .{ false, waits };
            for (&own.along, best) |*to, along| to[at..][0..8].* = @select(i16, is_new, along, @as(Short, to[at..][0..8].*));
            return .{ true, waits };
        }

        /// Passes the points on along the row, until none finds a nearer one.
        inline fn alongZ(self: *const Self, best: *[3]Short, least: *Squares, near: *const [6]*const Ways, at: usize) void {
            while (true) {
                const before = least.*;
                var down: [3]Short = undefined;
                var up: [3]Short = undefined;
                for (&down, &up, best, 0..) |*a, *b, along, axis| {
                    a.* = @shuffle(i16, along, @as(@Vector(1, i16), .{near[4].along[axis][at + 7]}), [8]i32{ -1, 0, 1, 2, 3, 4, 5, 6 });
                    b.* = @shuffle(i16, along, @as(@Vector(1, i16), .{near[5].along[axis][at]}), [8]i32{ 1, 2, 3, 4, 5, 6, 7, -1 });
                }
                self.attempt(best, least, down, 2, false);
                self.attempt(best, least, up, 2, true);
                if (!@reduce(.Or, least.* < before)) return;
            }
        }

        /// Takes the points of eight voxels that are next to those of a row, where
        /// they are nearer.
        inline fn attempt(self: *const Self, best: *[3]Short, least: *Squares, from: [3]Short, comptime axis: usize, comptime is_up: bool) void {
            var way = from;
            way[axis] = if (is_up) way[axis] +| @as(Short, @splat(self.parts)) else way[axis] -| @as(Short, @splat(self.parts));
            const squares = squaresOf(way);
            const is_less = squares < least.*;
            least.* = @select(u32, is_less, squares, least.*);
            for (best, way) |*to, along| to.* = @select(i16, is_less, along, to.*);
        }
    };
}

/// Corrects the distances that the ways give, by those that are known near the
/// surface.
pub const Surface = struct {
    area: *const Area,
    /// The distances of each block. Those that aren't known are at least as far from
    /// zero as the limit.
    values: []const Block,
    limit: f32,

    /// How far a voxel is from the surface, negative inside, and the slope there.
    pub const Far = struct { distance: f32, slope: [3]f32 };

    /// The corrected distance of a voxel, and the slope there. `way` leads to a
    /// point of the surface near the nearest one. One or two voxels near that point,
    /// about a voxel from the surface, tell where the surface is, which direction it
    /// faces and how much it bends. The distance to the nearest point follows from
    /// these. If the way is shorter than KNOWN, the voxel tells it by itself. Where
    /// that fails, as in a corner, the distance is the length of `way`.
    pub fn from(self: *const Surface, ijk: [3]i32, way: [3]f32, is_inside: bool) Far {
        const side: f32 = if (is_inside) -1 else 1;
        const length = @sqrt(dot(way, way));
        var far: Far = .{ .distance = side * length, .slope = undefined };
        for (&far.slope, way) |*to, along| to.* = -side * along / @max(length, 1e-6);

        if (length < KNOWN) {
            const own = self.footBelow(ijk, @splat(0)) orelse return far;
            return .{ .distance = own.height, .slope = own.slope };
        }

        const part = 1 - 1 / length;
        const first = self.footBelow(ijk, .{ way[0] * part, way[1] * part, way[2] * part }) orelse return far;
        var foot = first;
        var flat: f32 = 1;
        const aside = @sqrt(dot(first.aside, first.aside));
        if (aside > 0.1) {
            var next: [3]f32 = undefined;
            for (&next, first.at, first.aside, first.slope) |*to, a, off, b| to.* = a + off / aside + side * b;
            const second = self.footBelow(ijk, next) orelse return far;
            if (dot(first.slope, second.slope) < 0.9) return far;
            const moved = minus(second.at, first.at);
            const gained = minus(first.aside, second.aside);
            // On a plane both are the same. Outside of a ball `gained` is longer,
            // and more so the further out the voxel is. In a hollow it is shorter.
            flat = std.math.clamp(dot(moved, gained) / @max(dot(gained, gained), 1e-6), 0, 2);
            if (dot(second.aside, second.aside) < aside * aside) foot = second;
        }
        // Past an edge this gives a point where the surface would be without the
        // edge. If the surface does go through the point, the voxel right below it
        // is on the other side.
        var below: [3]f32 = undefined;
        for (&below, foot.at, foot.aside, foot.slope) |*to, a, off, b| to.* = a + off * flat - side * b;
        const deeper = nearestTo(ijk, below);
        const value = self.valueAt(self.area.blockAt(picovdb.leafOrigin(deeper)), picovdb.leafCoordToOffset(deeper)) orelse return far;
        if ((value < 0) == is_inside or side * foot.height < 1) return far;
        const bend = (1 - flat) / foot.height;
        far.distance = foot.height + dot(foot.aside, foot.aside) * bend / 2;
        for (&far.slope, foot.slope, foot.aside) |*to, b, off| to.* = b + off * bend;
        return far;
    }

    /// A point of the surface, with `at` counted from a voxel.
    const Foot = struct {
        at: [3]f32,
        slope: [3]f32,
        /// The vector from the point to the voxel: how far it goes along the slope,
        /// negative inside, and the rest of it.
        height: f32,
        aside: [3]f32,
    };

    /// The point of the surface that is nearest to the voxel at `at`. Both are
    /// counted from the voxel `first`. Null if the distances there aren't known, or
    /// their slope is further from 1 than SLACK.
    fn footBelow(self: *const Surface, first: [3]i32, at: [3]f32) ?Foot {
        const ijk = nearestTo(first, at);
        const block = self.area.blockAt(picovdb.leafOrigin(ijk));
        const n: usize = picovdb.leafCoordToOffset(ijk);
        const value = self.valueAt(block, n) orelse return null;
        const around = &self.area.leaves.items[block].around;
        var foot: Foot = undefined;
        for (&foot.slope, [3]usize{ 64, 8, 1 }, [3]usize{ 9, 3, 1 }) |*to, step, side| {
            const down = if (n / step % 8 > 0) self.valueAt(block, n - step) else self.valueAt(around[13 - side], n + 7 * step);
            const up = if (n / step % 8 < 7) self.valueAt(block, n + step) else self.valueAt(around[13 + side], n - 7 * step);
            to.* = ((up orelse return null) - (down orelse return null)) / 2;
        }
        const length = @sqrt(dot(foot.slope, foot.slope));
        if (@abs(length - 1) > SLACK) return null;
        for (&foot.at, &foot.slope, ijk, first) |*to, *along, a, b| {
            along.* /= length;
            to.* = @as(f32, @floatFromInt(a - b)) - value * along.*;
        }
        foot.height = -dot(foot.at, foot.slope);
        for (&foot.aside, foot.at, foot.slope) |*to, a, b| to.* = -a - foot.height * b;
        return foot;
    }

    /// The voxel that is nearest to a point, which is counted from the voxel
    /// `first`.
    fn nearestTo(first: [3]i32, at: [3]f32) [3]i32 {
        var ijk: [3]i32 = undefined;
        for (&ijk, first, at) |*to, a, b| to.* = a + @as(i32, @intFromFloat(@round(b)));
        return ijk;
    }

    /// The distance of a voxel of a block, or null if the block isn't there or the
    /// distance isn't known.
    fn valueAt(self: *const Surface, block: u32, n: usize) ?f32 {
        if (block >= Area.INSIDE) return null;
        const value = self.values[block][n];
        return if (@abs(value) < self.limit) value else null;
    }
};

fn dot(a: [3]f32, b: [3]f32) f32 {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

fn minus(a: [3]f32, b: [3]f32) [3]f32 {
    return .{ a[0] - b[0], a[1] - b[1], a[2] - b[2] };
}

inline fn splat(v: f32) Eight {
    return @splat(v);
}
