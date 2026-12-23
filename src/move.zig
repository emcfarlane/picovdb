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
const lesser = picovdb.lesser;
const greater = picovdb.greater;
const Dab = @import("model.zig").Dab;
const Block = @import("area.zig").Block;

/// No voxel that valueAt reads is further from the point.
pub const STENCIL = 2 * @sqrt(3.0);

pub const PASSES = smooth.PASSES;

/// The way that a brush went, in legs that are short next to its radius.
pub const Path = struct {
    legs: std.ArrayList(Leg) = .empty,
    /// The dab that the last leg is from, if the next one may join it.
    last: ?Dab = null,
    strength: f32 = 0,
    /// The area between the last leg and the dabs that it stands for.
    area: f32 = 0,
    /// The legs from here on are new since the last takeNew.
    known: usize = 0,

    /// Following a path takes longer the more legs it has. From here on it is
    /// better to start another one.
    const MANY = 32;
    /// The most legs of a path. No hand moves a brush by 256 of its radii in a call.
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
    };

    pub fn deinit(self: *Path, gpa: Allocator) void {
        self.legs.deinit(gpa);
    }

    pub fn clear(self: *Path) void {
        self.legs.clearRetainingCapacity();
        self.last = null;
        self.known = 0;
    }

    pub fn isLong(self: *const Path) bool {
        return self.legs.items.len >= MANY;
    }

    /// Goes on along a dab. Returns false if it is too long.
    pub fn add(self: *Path, gpa: Allocator, dab: *const Dab, strength: f32) Allocator.Error!bool {
        var whole = dab.*;
        const length = lengthOf(dab);
        if (length == 0) return true;
        if (self.last) |*last| {
            const area = self.area + areaBetween(last, dab);
            whole.from = last.from;
            const joins = std.meta.eql(last.to, dab.from) and last.radius == dab.radius and self.strength == strength and
                lengthOf(&whole) <= dab.radius / 4 and area <= TOLERANCE * dab.radius;
            if (joins) {
                self.legs.items.len -= 1;
                self.known = @min(self.known, self.legs.items.len);
                self.area = area;
            } else whole.from = dab.from;
        }
        if (std.meta.eql(whole.from, dab.from)) self.area = 0;
        self.last = whole;
        self.strength = strength;
        const count = @max(@ceil(lengthOf(&whole) / (dab.radius / 4)), 1);
        if (!(count <= @as(f32, @floatFromInt(MOST - @min(self.legs.items.len, MOST))))) return false;
        try self.legs.ensureUnusedCapacity(gpa, @intFromFloat(count));
        for (0..@intFromFloat(count)) |i| {
            const end = @as(f32, @floatFromInt(i + 1)) / count;
            var leg: Leg = .{ .end = undefined, .half = undefined, .shift = undefined, .radius = dab.radius, .length = lengthOf(&whole) / count * strength / dab.radius };
            for (&leg.end, &leg.half, &leg.shift, whole.from, whole.to) |*to, *half, *shift, a, b| {
                to.* = a + (b - a) * end;
                half.* = a + (b - a) * (end - 0.5 / count);
                shift.* = (b - a) / count * strength;
            }
            self.legs.appendAssumeCapacity(leg);
        }
        return true;
    }

    /// Lists the new legs, as dabs. A point that a leg moves comes from inside
    /// its dab: at the end of the brush it moves by next to nothing.
    pub fn takeNew(self: *Path, gpa: Allocator, dabs: *std.ArrayList(Dab)) Allocator.Error!void {
        for (self.legs.items[self.known..]) |*leg| {
            var dab: Dab = .{ .from = undefined, .to = leg.end, .radius = leg.radius };
            for (&dab.from, leg.half, leg.end) |*from, half, end| from.* = 2 * half - end;
            try dabs.append(gpa, dab);
        }
        self.known = self.legs.items.len;
    }

    /// Where the points were before the path, and how much the surface was
    /// stretched on the way: 0 if it only moved.
    pub fn trace(self: *const Path, comptime n: comptime_int, points: [3]@Vector(n, f32)) struct { at: [3]@Vector(n, f32), stretch: @Vector(n, f32) } {
        const Many = @Vector(n, f32);
        var at = points;
        var stretch: Many = @splat(0);
        var i = self.legs.items.len;
        while (i > 0) {
            i -= 1;
            const leg = &self.legs.items[i];
            const rest = restAt(n, leg.end, leg.radius, at);
            // A point may be under the brush only at one of the two.
            if (@reduce(.Max, rest) == 0 and @reduce(.Max, restAt(n, leg.half, leg.radius, at)) == 0) continue;
            var halfway = at;
            for (&halfway, leg.shift) |*v, shift| v.* -= rest * rest * @as(Many, @splat(0.5 * shift));
            const half_rest = restAt(n, leg.half, leg.radius, halfway);
            for (&at, leg.shift) |*v, shift| v.* -= half_rest * half_rest * @as(Many, @splat(shift));
            stretch += half_rest * @sqrt(@as(Many, @splat(1)) - half_rest) * @as(Many, @splat(4 * leg.length));
        }
        return .{ .at = at, .stretch = stretch };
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

/// The value at a point between voxels, from the 4³ around it by a cubic
/// spline through them. `source.rowsAt(first)` returns something whose
/// `row(x, y)` is four voxels along z.
pub fn valueAt(source: anytype, point: [3]f32, outside: f32, inside: f32) f32 {
    var first: [3]i32 = undefined;
    var weights: [3][4]f32 = undefined;
    for (&first, &weights, point) |*to, *weight, v| {
        const below = @floor(v);
        to.* = @as(i32, @intFromFloat(below)) - 1;
        const t = v - below;
        weight.* = .{ ((-0.5 * t + 1) * t - 0.5) * t, (1.5 * t - 2.5) * t * t + 1, ((-1.5 * t + 2) * t + 0.5) * t, (0.5 * t - 0.5) * t * t };
    }
    const rows = source.rowsAt(first);
    // Between voxels at the end of the band it is at the end too.
    var low: @Vector(4, f32) = @splat(outside);
    var high: @Vector(4, f32) = @splat(inside);
    for ([_][2]usize{ .{ 1, 1 }, .{ 1, 2 }, .{ 2, 1 }, .{ 2, 2 } }) |xy| {
        const row = rows.row(xy[0], xy[1]);
        low = lesser(4, low, row);
        high = greater(4, high, row);
    }
    if (low[1] >= outside and low[2] >= outside) return outside;
    if (high[1] <= inside and high[2] <= inside) return inside;
    var sum: @Vector(4, f32) = @splat(0);
    for (0..4) |x| {
        var by_y: @Vector(4, f32) = @splat(0);
        for (0..4) |y| by_y += rows.row(x, y) * @as(@Vector(4, f32), @splat(weights[1][y]));
        sum += by_y * @as(@Vector(4, f32), @splat(weights[0][x]));
    }
    return @min(@max(@reduce(.Add, sum * @as(@Vector(4, f32), weights[2])), inside), outside);
}

/// How much of a pass a voxel needs. One that only moved is still a distance.
pub fn shareOf(comptime n: comptime_int, stretch: @Vector(n, f32)) @Vector(n, f32) {
    return lesser(n, stretch * @as(@Vector(n, f32), @splat(4)), @splat(1));
}

/// A pass, for smooth.Tile.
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
    const from = [3]f32{ 3, -2, 7 };
    const to = [3]f32{ 20, 11, -4 };
    try testing.expect(try path.add(gpa, &.{ .from = from, .to = to, .radius = 9 }, 1));
    try testing.expectEqual(11, path.legs.items.len);
    for (from, traceOne(&path, to)) |expected, actual| try testing.expectApproxEqAbs(expected, actual, 1e-4);
    // What the brush never reaches stays.
    for ([_][3]f32{ .{ 3, -2, 16.1 }, .{ 30, 11, -4 }, .{ -7, -2, 7 } }) |p| try testing.expectEqual(p, traceOne(&path, p));
    // With half the strength it falls behind.
    path.clear();
    try testing.expect(try path.add(gpa, &.{ .from = from, .to = to, .radius = 9 }, 0.5));
    const behind = traceOne(&path, to);
    try testing.expect(behind[0] > 6 and behind[0] < 19);

    // It has an end.
    path.clear();
    try testing.expect(!try path.add(gpa, &.{ .from = from, .to = .{ 1e4, 0, 0 }, .radius = 2 }, 1));
}

test "a value comes from inside the dabs or a leg" {
    const gpa = testing.allocator;
    var random: std.Random.DefaultPrng = .init(5);
    const r = random.random();
    for (0..200) |_| {
        var path: Path = .{};
        defer path.deinit(gpa);
        var swept: std.ArrayList(Dab) = .empty;
        defer swept.deinit(gpa);
        const strength = if (r.boolean()) 1 else r.float(f32);
        var dab: Dab = .{ .from = @splat(0), .to = @splat(0), .radius = 10 };
        for (0..12) |_| {
            // Some are short enough to be joined.
            const length: f32 = if (r.boolean()) 2 else 20;
            dab.from = dab.to;
            for (&dab.to) |*v| v.* += length * (r.float(f32) - 0.5);
            try testing.expect(try path.add(gpa, &dab, strength));
            try swept.append(gpa, dab);
            try path.takeNew(gpa, &swept);
            for (path.legs.items) |*leg| {
                for (swept.items) |*own| {
                    if (std.meta.eql(own.to, leg.end) and own.distance(1, .{ @splat(leg.half[0]), @splat(leg.half[1]), @splat(leg.half[2]) })[0] < 1e-3 - own.radius) break;
                } else return error.TestLegIsMissing;
            }
            for (0..50) |_| {
                // Mostly at the end of the brush, where it is closest.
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
    var dab: Dab = .{ .from = @splat(0), .to = @splat(0), .radius = 18 };
    for (1..201) |i| {
        // A spiral, and small jumps to the side.
        const t: f32 = @as(f32, @floatFromInt(i)) / 40;
        dab.from = dab.to;
        dab.to = .{ 9 * @sin(t), 9 * (1 - @cos(t)), t + 0.05 * @as(f32, @floatFromInt(i % 2)) };
        try testing.expect(try joined.add(gpa, &dab, 1));
        apart.last = null;
        try testing.expect(try apart.add(gpa, &dab, 1));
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

test "values between voxels follow a curve through them" {
    const Curve = struct {
        fn at(p: [3]f32) f32 {
            return 0.3 * p[0] - 0.2 * p[1] + 0.1 * p[2] + 0.02 * p[0] * p[2] - 0.01 * p[1] * p[1];
        }
        const Rows = struct {
            first: [3]i32,
            fn row(self: Rows, x: usize, y: usize) @Vector(4, f32) {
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
