//! Moves a part of a surface along a path. A voxel follows the path back to
//! where it came from, and gets the value from there.
//!
//! A brush moves the surface a little in each call, many times a second. To
//! take the values of the call before each time would wear off all detail, and
//! paint would stay behind, as it can't move by a part of a voxel. So the path
//! of a whole stroke is kept, and all values come from before it. They are
//! taken from between voxels only once, however many calls there are.
//!
//! Where the surface is stretched or squeezed the values are no longer
//! distances. Some passes pull them back, like those of smooth.zig.

const std = @import("std");
const testing = std.testing;
const Allocator = std.mem.Allocator;
const picovdb = @import("picovdb.zig");
const smooth = @import("smooth.zig");
const windows = @import("window.zig");
const lesser = picovdb.lesser;
const greater = picovdb.greater;
const Dab = @import("model.zig").Dab;
const Block = @import("area.zig").Block;

/// No voxel that valueAt reads is further from the point.
pub const STENCIL = 2 * @sqrt(3.0);

pub const PASSES = smooth.PASSES;

/// The way that a brush went, in legs that are short next to its radius. With two
/// sides the legs come in pairs, one for each side, and both legs of a pair move the
/// surface at the same time.
pub const Path = struct {
    legs: std.ArrayList(Leg) = .empty,
    sides: usize = 1,
    /// The dab that the last leg of each side is from, if the next dab may join it.
    last: ?[2]Dab = null,
    strength: f32 = 0,
    /// The area between the last leg of each side and the dabs that it stands for.
    area: [2]f32 = @splat(0),

    /// Following a path takes longer the more legs it has. From here on it is
    /// better to start another one.
    const MANY = 32;
    /// The most legs of a path on a side. No hand moves a brush by 256 of its radii in
    /// a call.
    const MOST = 1024;
    /// How far off a voxel may be because dabs were joined to a leg.
    const TOLERANCE = 0.02;

    const Leg = struct {
        /// The middle of the brush at the end of the leg, and halfway.
        end: [3]f32,
        half: [3]f32,
        /// How far the surface in the middle of the brush moves.
        shift: [3]f32,
        radius: f32,
        /// The length of the shift, in radii.
        length: f32,
        /// With two sides, how much of its shift a leg gives to a point halfway
        /// between the middles of both, from 0 to 1. Only the first leg of a pair
        /// has it.
        halfway: f32 = 0,
    };

    pub fn deinit(self: *Path, gpa: Allocator) void {
        self.legs.deinit(gpa);
    }

    pub fn clear(self: *Path) void {
        self.legs.clearRetainingCapacity();
        self.last = null;
    }

    /// If the next dabs need a new path: this one has at least MANY legs on a side,
    /// or another number of sides.
    pub fn isOver(self: *const Path, sides: usize) bool {
        return self.sides != sides or self.legs.items.len >= MANY * self.sides;
    }

    /// Goes on along a dab, or along one dab for each side. Adds to `swept` the
    /// dabs that the new legs stand for. If these dabs join the last legs, the
    /// joined dabs take the place of the last ones in `swept`. A point that a leg
    /// moves comes from inside its dab: at the end of the brush it moves by next to
    /// nothing. Returns false if the path would have more than MOST legs on a side.
    pub fn add(self: *Path, gpa: Allocator, dabs: []const Dab, strength: f32, swept: *std.ArrayList(Dab)) Allocator.Error!bool {
        if (furthest(dabs) == 0) return true;
        if (self.legs.items.len == 0) self.sides = dabs.len;
        std.debug.assert(self.sides == dabs.len);
        var whole: [2]Dab = undefined;
        @memcpy(whole[0..dabs.len], dabs);
        const joined: ?[2]f32 = if (self.last) |*last| self.join(last, dabs, strength) else null;
        if (joined != null) {
            for (whole[0..dabs.len], self.last.?[0..dabs.len]) |*dab, *last| dab.from = last.from;
            self.legs.items.len -= dabs.len;
            swept.items.len -= @min(swept.items.len, dabs.len);
        }
        try swept.appendSlice(gpa, whole[0..dabs.len]);
        self.area = joined orelse @splat(0);
        self.last = whole;
        self.strength = strength;
        // Both sides get the same number of legs, however long their dabs are.
        var count: f32 = 1;
        for (whole[0..dabs.len]) |*dab| count = @max(count, @ceil(lengthOf(dab) / (dab.radius / 4)));
        if (!(count <= @as(f32, @floatFromInt(MOST - @min(self.legs.items.len / dabs.len, MOST))))) return false;
        try self.legs.ensureUnusedCapacity(gpa, @as(usize, @intFromFloat(count)) * dabs.len);
        for (0..@intFromFloat(count)) |i| {
            const end = @as(f32, @floatFromInt(i + 1)) / count;
            const legs = self.legs.addManyAsSliceAssumeCapacity(dabs.len);
            for (legs, whole[0..dabs.len]) |*leg, *dab| {
                leg.* = .{ .end = undefined, .half = undefined, .shift = undefined, .radius = dab.radius, .length = lengthOf(dab) / count * strength / dab.radius };
                for (&leg.end, &leg.half, &leg.shift, dab.from, dab.to) |*to, *half, *shift, a, b| {
                    to.* = a + (b - a) * end;
                    half.* = a + (b - a) * (end - 0.5 / count);
                    shift.* = (b - a) / count * strength;
                }
            }
            if (dabs.len == 2) {
                const away = lengthOf(&.{ .from = legs[0].half, .to = legs[1].half, .radius = 0 }) / 2 / legs[0].radius;
                legs[0].halfway = falloff(1, .{away * away})[0];
            }
        }
        return true;
    }

    /// If one leg on each side can stand for the last dabs and these, the area
    /// between each leg and its dabs. Null if these dabs need legs of their own.
    fn join(self: *const Path, last: *const [2]Dab, dabs: []const Dab, strength: f32) ?[2]f32 {
        var areas = self.area;
        if (self.strength != strength) return null;
        for (dabs, last[0..dabs.len], areas[0..dabs.len]) |*dab, *before, *area| {
            area.* += areaBetween(before, dab);
            const whole: Dab = .{ .from = before.from, .to = dab.to, .radius = dab.radius };
            const joins = std.meta.eql(before.to, dab.from) and before.radius == dab.radius and
                lengthOf(&whole) <= dab.radius / 4 and area.* <= TOLERANCE * dab.radius;
            if (!joins) return null;
        }
        return areas;
    }

    /// Where the points were before the path, and how much the surface was
    /// stretched on the way: 0 if it only moved.
    pub fn trace(self: *const Path, comptime n: comptime_int, points: [3]@Vector(n, f32)) Before(n) {
        return if (self.sides == 1) self.traceSides(n, 1, points) else self.traceSides(n, 2, points);
    }

    fn Before(comptime n: comptime_int) type {
        return struct { at: [3]@Vector(n, f32), stretch: @Vector(n, f32) };
    }

    fn traceSides(self: *const Path, comptime n: comptime_int, comptime sides: usize, points: [3]@Vector(n, f32)) Before(n) {
        const none: @Vector(n, f32) = @splat(0);
        var before: Before(n) = .{ .at = points, .stretch = none };
        var i = self.legs.items.len;
        while (i > 0) {
            i -= sides;
            const legs = self.legs.items[i..][0..sides];
            var rest: [sides]@Vector(n, f32) = undefined;
            var is_under: [sides]bool = undefined;
            // One side can move a point under the brush of the other.
            const further = if (sides == 1) 0 else @max(@abs(legs[0].length) * legs[0].radius, @abs(legs[1].length) * legs[1].radius);
            for (&rest, &is_under, legs) |*to, *is, *leg| {
                to.* = restAt(n, leg.end, leg.radius, before.at);
                // A point may be under the brush only at the end of the leg, or only
                // halfway.
                is.* = @reduce(.Or, to.* > none) or @reduce(.Or, restAt(n, leg.half, leg.radius + further, before.at) > none);
            }
            if (sides == 2 and is_under[0] != is_under[1]) {
                // Most points that one side moves are out of reach of the other.
                const side = @intFromBool(is_under[1]);
                before = beforeLegs(n, 1, legs[side..][0..1], rest[side..][0..1].*, before);
            } else if (is_under[0]) before = beforeLegs(n, sides, legs, rest, before);
        }
        return before;
    }

    /// Where points were before a leg of each side. `ends` has the values of restAt
    /// at the ends of the legs.
    fn beforeLegs(comptime n: comptime_int, comptime sides: usize, legs: *const [sides]Leg, ends: [sides]@Vector(n, f32), after: Before(n)) Before(n) {
        const Many = @Vector(n, f32);
        const halfway = back(n, sides, legs, ends, sharesAt(n, sides, legs, ends), 0.5, after.at);
        var rest: [sides]Many = undefined;
        for (&rest, legs) |*to, *leg| to.* = restAt(n, leg.half, leg.radius, halfway);
        const shares = sharesAt(n, sides, legs, rest);
        var stretched: Many = @splat(0);
        for (rest, shares, legs) |own, share, *leg| stretched += own * @sqrt(@as(Many, @splat(1)) - own) * @as(Many, @splat(4 * leg.length)) * share;
        return .{ .at = back(n, sides, legs, rest, shares, 1, after.at), .stretch = after.stretch + stretched };
    }

    fn sharesAt(comptime n: comptime_int, comptime sides: usize, legs: *const [sides]Leg, rest: [sides]@Vector(n, f32)) [sides]@Vector(n, f32) {
        if (sides == 1) return .{@splat(1)};
        return sharesOf(n, .{ rest[0] * rest[0], rest[1] * rest[1] }, legs[0].halfway);
    }

    /// Where points were before the last `part` of each leg. A `part` of 1 is the
    /// whole leg.
    fn back(comptime n: comptime_int, comptime sides: usize, legs: *const [sides]Leg, rest: [sides]@Vector(n, f32), shares: [sides]@Vector(n, f32), part: f32, at: [3]@Vector(n, f32)) [3]@Vector(n, f32) {
        var out = at;
        for (&out, 0..) |*v, axis| {
            var moved: @Vector(n, f32) = @splat(0);
            for (rest, shares, legs) |own, share, *leg| moved += own * own * @as(@Vector(n, f32), @splat(part * leg.shift[axis])) * share;
            v.* -= moved;
        }
        return out;
    }

    fn falloff(comptime n: comptime_int, squared: @Vector(n, f32)) @Vector(n, f32) {
        const rest = greater(n, @as(@Vector(n, f32), @splat(1)) - squared, @splat(0));
        return rest * rest;
    }

    /// The square root of how much the brush moves each point: 1 in its middle,
    /// and 0 at its end and further out.
    fn restAt(comptime n: comptime_int, middle: [3]f32, radius: f32, at: [3]@Vector(n, f32)) @Vector(n, f32) {
        const Many = @Vector(n, f32);
        var sum: Many = @splat(0);
        for (middle, at) |from, v| {
            const off = v - @as(Many, @splat(from));
            sum += off * off;
        }
        return greater(n, @as(Many, @splat(1)) - sum * @as(Many, @splat(1 / (radius * radius))), @splat(0));
    }
};

/// How much the shift of each of two sides counts at n points, from 0 to 1. `there`
/// is how much of its shift each side gives to a point, and `halfway` is
/// `Leg.halfway`. Two sides at the same place do as much together as one. Sides that
/// don't meet count in full. In between, both together do at most a few percent more
/// than one side does in its middle, and there is no crease.
fn sharesOf(comptime n: comptime_int, there: [2]@Vector(n, f32), halfway: f32) [2]@Vector(n, f32) {
    const Many = @Vector(n, f32);
    const zero: Many = @splat(0);
    const one: Many = @splat(1);
    const all = there[0] * there[0] + there[1] * there[1];
    var shares: [2]Many = undefined;
    for (&shares, there) |*to, own| {
        const part = @select(f32, all > zero, own * own / all, zero);
        to.* = one - @as(Many, @splat(halfway)) * (one - part);
    }
    return shares;
}

/// The length of the longest of some dabs.
pub fn furthest(dabs: []const Dab) f32 {
    var most: f32 = 0;
    for (dabs) |*dab| most = @max(most, lengthOf(dab));
    return most;
}

pub fn lengthOf(dab: *const Dab) f32 {
    var sum: f32 = 0;
    for (dab.from, dab.to) |from, to| sum += (to - from) * (to - from);
    return @sqrt(sum);
}

/// The area of the triangle of two dabs that follow each other.
fn areaBetween(a: *const Dab, b: *const Dab) f32 {
    var sum: f32 = 0;
    for (0..3) |x| {
        const y = (x + 1) % 3;
        const z = (x + 2) % 3;
        const across = (a.to[y] - a.from[y]) * (b.to[z] - b.from[z]) - (a.to[z] - a.from[z]) * (b.to[y] - b.from[y]);
        sum += across * across;
    }
    return @sqrt(sum) / 2;
}

/// The value at a point between voxels. `source.rowsAt(first)` returns the rows of
/// the 4³ around it, for windows.between.
pub fn valueAt(source: anytype, point: [3]f32, outside: f32, inside: f32) f32 {
    const v: @Vector(4, f32) = point ++ .{0};
    const below = @floor(v);
    const cell: @Vector(4, i32) = @intFromFloat(below);
    return windows.between(source.rowsAt(.{ cell[0] - 1, cell[1] - 1, cell[2] - 1 }), v - below, outside, inside);
}

/// How much of a pass a voxel needs. One that only moved is still a distance.
pub fn shareOf(comptime n: comptime_int, stretch: @Vector(n, f32)) @Vector(n, f32) {
    return lesser(n, stretch * @as(@Vector(n, f32), @splat(4)), @splat(1));
}

/// A pass, for smooth.passes. With any share, a voxel stays at the end of the band
/// if all voxels around it are there too.
pub fn step(comptime n: comptime_int, value: @Vector(n, f32), around: *const [3][2]@Vector(n, f32), share: @Vector(n, f32), outside: f32, inside: f32) @Vector(n, f32) {
    const next = value + smooth.pull(n, value, around) * share * @as(@Vector(n, f32), @splat(0.5));
    return lesser(n, greater(n, next, @splat(inside)), @splat(outside));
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

const One = @Vector(1, f32);

fn traceOne(path: *const Path, p: [3]f32) [3]f32 {
    const back = path.trace(1, .{ @splat(p[0]), @splat(p[1]), @splat(p[2]) });
    return .{ back.at[0][0], back.at[1][0], back.at[2][0] };
}

test "the middle of a brush takes the surface along" {
    const gpa = testing.allocator;
    var path: Path = .{};
    defer path.deinit(gpa);
    var swept: std.ArrayList(Dab) = .empty;
    defer swept.deinit(gpa);
    const from = [3]f32{ 3, -2, 7 };
    const to = [3]f32{ 20, 11, -4 };
    try testing.expect(try path.add(gpa, &.{.{ .from = from, .to = to, .radius = 9 }}, 1, &swept));
    try testing.expectEqual(11, path.legs.items.len);
    for (from, traceOne(&path, to)) |expected, actual| try testing.expectApproxEqAbs(expected, actual, 1e-4);
    // What the brush never reaches stays.
    for ([_][3]f32{ .{ 3, -2, 16.1 }, .{ 30, 11, -4 }, .{ -7, -2, 7 } }) |p| try testing.expectEqual(p, traceOne(&path, p));
    // With half the strength it falls behind.
    path.clear();
    try testing.expect(try path.add(gpa, &.{.{ .from = from, .to = to, .radius = 9 }}, 0.5, &swept));
    const behind = traceOne(&path, to);
    try testing.expect(behind[0] > 6 and behind[0] < 19);

    // It has an end.
    path.clear();
    try testing.expect(!try path.add(gpa, &.{.{ .from = from, .to = .{ 1e4, 0, 0 }, .radius = 2 }}, 1, &swept));
}

test "a value comes from inside what was swept" {
    const gpa = testing.allocator;
    var random: std.Random.DefaultPrng = .init(5);
    const r = random.random();
    for (0..200) |_| {
        var path: Path = .{};
        defer path.deinit(gpa);
        var swept: std.ArrayList(Dab) = .empty;
        defer swept.deinit(gpa);
        const strength = if (r.boolean()) 1 else r.float(f32);
        // The second side starts a little away from the first.
        var both: [2]Dab = @splat(.{ .from = @splat(0), .to = @splat(0), .radius = 10 });
        for (&both[1].to) |*v| v.* = 12 * r.float(f32) - 6;
        const dabs = both[0..if (r.boolean()) 1 else 2];
        for (0..12) |_| {
            // Some are short enough to be joined.
            const length: f32 = if (r.boolean()) 2 else 20;
            for (dabs) |*dab| {
                dab.from = dab.to;
                for (&dab.to) |*v| v.* += length * (r.float(f32) - 0.5);
            }
            try testing.expect(try path.add(gpa, dabs, strength, &swept));
            for (path.legs.items) |*leg| {
                for (swept.items) |*own| {
                    const is_on = for ([_][3]f32{ leg.half, leg.end }) |p| {
                        if (own.distance(1, .{ @splat(p[0]), @splat(p[1]), @splat(p[2]) })[0] > 1e-3 - own.radius) break false;
                    } else true;
                    if (is_on) break;
                } else return error.TestLegIsMissing;
            }
            for (0..50) |_| {
                // Mostly at the end of the brush, where it is closest.
                const dab = &swept.items[swept.items.len - 1 - r.uintLessThan(usize, dabs.len)];
                const along = r.float(f32);
                var way: [3]f32 = undefined;
                var sum: f32 = 0;
                for (&way) |*v| {
                    v.* = r.floatNorm(f32);
                    sum += v.* * v.*;
                }
                const away = dab.radius * @sqrt(r.float(f32)) * 0.9999 / @sqrt(sum);
                var p: [3]f32 = undefined;
                for (&p, dab.from, dab.to, way) |*v, from, to, w| v.* = from + (to - from) * along + w * away;
                const from = traceOne(&path, p);
                var nearest = std.math.inf(f32);
                for (swept.items) |*own| nearest = @min(nearest, own.distance(1, .{ @splat(from[0]), @splat(from[1]), @splat(from[2]) })[0]);
                try testing.expect(nearest < 1e-3);
            }
        }
    }
}

test "dabs that are joined move the surface as they do one by one" {
    const gpa = testing.allocator;
    var joined: Path = .{};
    defer joined.deinit(gpa);
    var apart: Path = .{};
    defer apart.deinit(gpa);
    var swept: std.ArrayList(Dab) = .empty;
    defer swept.deinit(gpa);
    var dab: Dab = .{ .from = @splat(0), .to = @splat(0), .radius = 18 };
    for (1..201) |i| {
        // A spiral, and small jumps to the side.
        const t: f32 = @as(f32, @floatFromInt(i)) / 40;
        dab.from = dab.to;
        dab.to = .{ 9 * @sin(t), 9 * (1 - @cos(t)), t + 0.05 * @as(f32, @floatFromInt(i % 2)) };
        try testing.expect(try joined.add(gpa, &.{dab}, 1, &swept));
        apart.last = null;
        try testing.expect(try apart.add(gpa, &.{dab}, 1, &swept));
    }
    try testing.expectEqual(200, apart.legs.items.len);
    try testing.expect(joined.legs.items.len < 60);
    var prng: std.Random.DefaultPrng = .init(1);
    const random = prng.random();
    var moved: usize = 0;
    for (0..2000) |_| {
        var p: [3]f32 = undefined;
        for (&p) |*v| v.* = 40 * random.float(f32) - 20;
        const expected = traceOne(&apart, p);
        moved += @intFromBool(!std.meta.eql(expected, p));
        for (expected, traceOne(&joined, p)) |a, b| try testing.expectApproxEqAbs(a, b, 0.25);
    }
    try testing.expect(moved > 1000);
}

test "two sides move the surface at the same time" {
    const gpa = testing.allocator;
    var prng: std.Random.DefaultPrng = .init(3);
    const random = prng.random();
    for (0..20) |_| {
        var one: Path = .{};
        defer one.deinit(gpa);
        var twice: Path = .{};
        defer twice.deinit(gpa);
        var sides: Path = .{};
        defer sides.deinit(gpa);
        var swept: std.ArrayList(Dab) = .empty;
        defer swept.deinit(gpa);
        var dab: Dab = .{ .from = @splat(0), .to = .{ 12 * random.float(f32), 0, 0 }, .radius = 10 };
        for (0..8) |_| {
            dab.from = dab.to;
            for (&dab.to) |*v| v.* += 6 * random.float(f32) - 3;
            var other = dab;
            other.from[0] = -dab.from[0];
            other.to[0] = -dab.to[0];
            try testing.expect(try one.add(gpa, &.{dab}, 1, &swept));
            try testing.expect(try twice.add(gpa, &.{ dab, dab }, 1, &swept));
            try testing.expect(try sides.add(gpa, &.{ dab, other }, 1, &swept));
        }
        for (0..200) |_| {
            var p: [3]f32 = undefined;
            for (&p) |*v| v.* = 40 * random.float(f32) - 20;
            // Two sides with the same dabs do the same as one side.
            try testing.expectEqual(traceOne(&one, p), traceOne(&twice, p));
            // The two sides mirror each other to the last bit, and points on the
            // plane between them stay on it.
            const back = traceOne(&sides, p);
            try testing.expectEqual([3]f32{ -back[0], back[1], back[2] }, traceOne(&sides, .{ -p[0], p[1], p[2] }));
            try testing.expectEqual(0, traceOne(&sides, .{ 0, p[1], p[2] })[0]);
            // There is no tear between the sides: points next to each other stay
            // close.
            const next = traceOne(&sides, .{ p[0] + 0.01, p[1], p[2] });
            for (back, next) |a, b| try testing.expect(@abs(a - b) < 0.1);
        }
    }
}

test "values between voxels follow a curve through them" {
    const Curve = struct {
        fn at(p: [3]f32) f32 {
            return 0.3 * p[0] - 0.2 * p[1] + 0.1 * p[2] + 0.02 * p[0] * p[2] - 0.01 * p[1] * p[1];
        }
        const Rows = struct {
            first: [3]i32,
            pub fn row(self: Rows, x: usize, y: usize) @Vector(4, f32) {
                var out: [4]f32 = undefined;
                for (0..4) |z| {
                    var p: [3]f32 = undefined;
                    for (&p, self.first, [3]usize{ x, y, z }) |*v, from, away| v.* = @floatFromInt(from + @as(i32, @intCast(away)));
                    out[z] = std.math.clamp(at(p), -3, 3);
                }
                return out;
            }
        };
        fn rowsAt(_: @This(), first: [3]i32) Rows {
            return .{ .first = first };
        }
    };
    var prng: std.Random.DefaultPrng = .init(1);
    const random = prng.random();
    for (0..200) |_| {
        var p: [3]f32 = undefined;
        for (&p) |*v| v.* = 8 * random.float(f32) - 4;
        if (@abs(Curve.at(p)) > 2) continue;
        try testing.expectApproxEqAbs(Curve.at(p), valueAt(Curve{}, p, 3, -3), 1e-4);
    }
    // On a voxel it is that of the voxel, and further out the end of the band.
    try testing.expectEqual(Curve.at(.{ 2, -1, 3 }), valueAt(Curve{}, .{ 2, -1, 3 }, 3, -3));
    try testing.expectEqual(3, valueAt(Curve{}, .{ 20.5, 0.5, 0.5 }, 3, -3));
    try testing.expectEqual(-3, valueAt(Curve{}, .{ -20.5, 0.5, 0.5 }, 3, -3));
}
