//! A brush of the program. A function says how much of its amount each tip does at each
//! place. All the rest is as for clay, also how the brush falls to its edge. clay.zig turns
//! the dabs into tips, finds the surface around them, and turns the values back into
//! distances after each round.
//!
//! The function gets one tip at a time. So what it gives can't depend on which tips share
//! a round, and `curves.sharesOf` can weigh the two sides of a mirrored brush against each
//! other, place by place, as it does for clay.

const std = @import("std");
const testing = std.testing;
const picovdb = @import("picovdb.zig");
const threads = @import("jobs.zig").threads;
const Jobs = @import("jobs.zig").Jobs;
const areas = @import("area.zig");
const Area = areas.Area;
const Block = areas.Block;
const Eight = areas.Eight;
const lesser = picovdb.lesser;
const greater = picovdb.greater;
const smooth = @import("smooth.zig");
const clay = @import("clay.zig");
const curves = @import("curve.zig");
const Curve = curves.Curve;
const Dab = @import("model.zig").Dab;

/// The brush at one place, for the function. Lengths are in voxels.
pub const Tip = extern struct {
    center: [3]f32,
    radius: f32,
    /// How far this tip moves the surface in its middle where the function gives 1. It is
    /// only a part of what the stroke does there, and has the sign of `Brush.amount`.
    amount: f32,
    /// The mean direction that the surface around the tip faces, with a length of 1.
    up: [3]f32,
    /// The mean height of the surface around the tip, along `up` from `center`.
    height: f32,
    /// The direction in which the brush moves, with a length of 1, or zeros for a tap.
    direction: [3]f32,
    /// How far the brush has come on this side without a break. It goes on from call to
    /// call. It starts at 0 where a dab doesn't start exactly where the last one ended, and
    /// after a dab with a radius of 0.
    along: f32,
    /// 0, or 1 for the second side of a mirrored brush.
    side: u32,
};

/// Fills `out` with how much of its amount a tip does at each voxel of a leaf. With 1 the
/// surface moves by `Tip.amount` times the curve of the brush. Below zero it goes the other
/// way. z counts fastest, then y, then x.
///
/// `origin` is the first voxel, and `values` has the distances from the surface, negative
/// inside. `normals` has x, y, and z of the direction away from the surface, with a length
/// of 1, or less where that isn't clear. The surface that belongs to a voxel is at
/// `voxel - value * normal`.
///
/// It gets the far side of a thin wall too. Times `max(dot(normal, up), 0)`, a brush leaves
/// that side alone, as clay does.
///
/// What it gives counts only where that place is less than a radius from the middle of the
/// tip, and only next to the surface. `out` comes with 1 there and 0 elsewhere, so it can
/// skip the others. Jobs call it side by side, and it must not use the model. It returns 0,
/// or something else to stop.
pub const Factors = fn (context: ?*anyopaque, tip: *const Tip, origin: *const [3]f32, values: *const Block, normals: *const [3]Block, out: *Block) callconv(.c) i32;

pub const Brush = extern struct {
    factors: *const Factors,
    context: ?*anyopaque = null,
    /// How far a stroke moves the surface along its middle where the function gives 1, in
    /// radii, from -1 to 1. A tap does about 0.7 of that, and at most 64 voxels.
    amount: f32,
    /// The most that the function gives, above or below zero, from 1 to 8. More than that
    /// counts as this much. The surface can move only a voxel at a time, so with a larger
    /// factor the tips do less each, and there are more of them.
    largest_factor: f32 = 1,
    /// Whether the dabs come in pairs, as in `model.Brush`. Any value but 0 means yes.
    pairs: u32 = 0,
    /// Whether `curve` counts. Any value but 0 means yes. With 0 the brush has the curve
    /// that clay has by default.
    has_curve: u32 = 0,
    /// How the brush falls from its middle to its edge, as in `model.Brush`.
    curve: [2]f32 = @splat(0),

    const LARGEST_FACTOR = 8;
    /// The furthest that a round moves the surface, in voxels. Where the sides of a mirrored
    /// brush meet, it can be a tenth more. The pass after a round finds distances for one
    /// more voxel. If rounds went further than that, those voxels could run out in a few
    /// rounds, and the surface would get nicks.
    const MOST = 1;

    /// Returns the number of sides, which is also how many dabs belong together.
    pub fn sides(self: *const Brush) usize {
        return if (self.pairs != 0) 2 else 1;
    }

    /// Returns whether all numbers are in range.
    pub fn isValid(self: *const Brush) bool {
        if (self.has_curve != 0) for (self.curve) |v| {
            if (!(v >= 0 and v <= 1)) return false;
        };
        return self.amount >= -1 and self.amount <= 1 and self.largest_factor >= 1 and self.largest_factor <= LARGEST_FACTOR;
    }

    /// Splits the dabs of a call into parts, as `clay.partsOf` does.
    pub fn partsOf(self: *const Brush, dabs: []const Dab, outside: f32, last: [2]?clay.End) clay.Parts {
        const curve: Curve = if (self.has_curve != 0) .init(self.curve) else .wide;
        return .{ .dabs = dabs, .sides = self.sides(), .curve = curve, .amount = .{ .of_radius = self.amount }, .most = @min(clay.furthestInRound(outside), MOST) / self.largest_factor, .last = last };
    }

    /// Applies a part to the work of an area, as `clay.apply` does. After an error the
    /// values of the area are of no use.
    pub fn apply(self: *const Brush, area: *Area, jobs: Jobs, part: *const clay.Part, facing: *[2]?[3]f32, outside: f32, inside: f32) Failure!void {
        for (0..part.count) |i| {
            const tips = part.round(i);
            const planes = clay.planesOf(tips, part.sides, facing, clay.Surface{ .area = area, .jobs = jobs, .outside = outside, .inside = inside });
            var is_moved: std.atomic.Value(bool) = .init(false);
            var failure: std.atomic.Value(u16) = .init(0);
            jobs.each(area.work.items.len, Area.PART, Round{ .brush = self, .area = area, .part = part, .tips = tips, .planes = planes[0..tips.len], .outside = outside, .inside = inside, .is_moved = &is_moved, .failure = &failure });
            const failed = failure.load(.monotonic);
            if (failed != 0) return @errorCast(@errorFromInt(failed));
            // A pass would still change some values, and wear off edges.
            if (!is_moved.load(.monotonic)) continue;
            std.mem.swap(std.ArrayList(Block), &area.values, &area.next);
            smooth.passes(area, jobs, clay.step, outside, inside, 1);
        }
    }
};

/// Why a round has ended early.
const Failure = error{ Stopped, BadBrush };

/// A job that writes the same as the one of clay.zig: the values after a round to
/// `area.next`, and how much a pass does at each voxel to `area.rest`.
const Round = struct {
    brush: *const Brush,
    area: *Area,
    part: *const clay.Part,
    tips: []const clay.Tip,
    planes: []const ?clay.Plane,
    outside: f32,
    inside: f32,
    /// Whether any value has changed.
    is_moved: *std.atomic.Value(bool),
    /// The number of a `Failure`, or 0.
    failure: *std.atomic.Value(u16),

    /// The voxels of a leaf, and what the tips do there.
    const Work = struct {
        origin: [3]i32,
        values: *const Block,
        /// Zeros in rows without a known distance.
        normals: [3]Block,
        /// Which values are distances, for each row.
        known: [64]@Vector(8, bool),
        /// What the tip of each side does alone.
        own: [2]Block,
    };

    pub fn run(self: Round, _: usize, first: usize, end: usize) void {
        const sides: Area.Sides = .{ @splat(self.outside), @splat(self.inside) };
        var wide: Area.Wide = undefined;
        var work: Work = undefined;
        for (self.area.work.items[first..end]) |block| {
            if (self.failure.load(.monotonic) != 0) return;
            work.origin = self.area.leaves.items[block].leaf;
            work.values = &self.area.values.items[block];
            const next = &self.area.next.items[block];
            const rest = &self.area.rest.items[block];
            const is_near = for (self.tips) |*tip| {
                if (clay.isNear(work.origin, tip.center, tip.radius + self.outside)) break true;
            } else false;
            next.* = work.values.*;
            if (!is_near) {
                rest.* = @splat(0);
                continue;
            }
            var is_any = false;
            for (&work.known, 0..) |*known, row| {
                const share = clay.shareOf(8, self.part.curve, self.tips, self.planes, Area.placesOf(work.origin, @splat(0), row), self.outside);
                // The function can multiply what a tip does by up to `largest_factor`.
                rest[row * 8 ..][0..8].* = lesser(8, share * @as(Eight, @splat(self.brush.largest_factor)), @splat(1));
                known.* = clay.isKnown(8, work.values[row * 8 ..][0..8].*, self.outside, self.inside);
                is_any = is_any or @reduce(.Or, known.*);
            }
            if (!is_any) continue;
            self.area.widen(self.area.values.items, block, &sides, &wide);
            for (work.known, 0..) |known, row| {
                const is_row = @reduce(.Or, known);
                const normal = if (is_row) clay.normalOf(8, &Area.neighbors(&wide, Area.rowOf(row))) else clay.splat(8, @splat(0));
                for (&work.normals, normal) |*to, v| to[row * 8 ..][0..8].* = v;
            }
            self.move(&work, next) catch |err| return self.failure.store(@intFromError(err), .monotonic);
            if (!self.is_moved.load(.monotonic) and !std.mem.eql(f32, work.values, next)) self.is_moved.store(true, .monotonic);
        }
    }

    /// Moves the surface in a leaf. `next` has its values already.
    fn move(self: Round, work: *Work, next: *Block) Failure!void {
        const zero: Eight = @splat(0);
        var sum: Block = @splat(0);
        var first: usize = 0;
        while (first < self.tips.len) : (first += self.part.sides) {
            var is_there: [2]bool = @splat(false);
            for (0..self.part.sides) |side| is_there[side] = try self.ask(work, first + side, &work.own[side]);
            if (!is_there[0] and !is_there[1]) continue;
            for (0..64) |row| {
                var own: [2]Eight = @splat(zero);
                for (&own, &work.own, is_there) |*to, *from, there| if (there) {
                    to.* = from[row * 8 ..][0..8].*;
                };
                const shares = curves.sharesOf(8, own, self.tips[first].as_one);
                const all = sum[row * 8 ..][0..8];
                all.* = @as(Eight, all.*) + (own[0] * shares[0] + own[1] * shares[1]);
            }
        }
        for (0..64) |row| {
            const to = next[row * 8 ..][0..8];
            to.* = lesser(8, greater(8, @as(Eight, to.*) - @as(Eight, sum[row * 8 ..][0..8].*), @splat(self.inside)), @splat(self.outside));
        }
    }

    /// Asks the function what a tip does in a leaf. Returns false if that is nothing. `out`
    /// gets 0 where it doesn't count.
    fn ask(self: Round, work: *const Work, index: usize, out: *Block) Failure!bool {
        const tip = &self.tips[index];
        const plane = self.planes[index] orelse return false;
        if (!clay.isNear(work.origin, tip.center, tip.radius + self.outside)) return false;
        var origin: [3]f32 = undefined;
        for (&origin, work.origin) |*to, v| to.* = @floatFromInt(v);
        var counts: [64]@Vector(8, bool) = undefined;
        // How far the tip moves the surface where the function gives 1.
        var amounts: Block = undefined;
        var is_any = false;
        for (&counts, work.known, 0..) |*to, known, row| {
            var normal: [3]Eight = undefined;
            for (&normal, &work.normals) |*v, *from| v.* = from[row * 8 ..][0..8].*;
            const foot = clay.footOf(8, tip, Area.placesOf(work.origin, @splat(0), row), work.values[row * 8 ..][0..8].*, &normal);
            const squared = clay.dot(8, foot, foot);
            to.* = known & (squared < @as(Eight, @splat(1)));
            out[row * 8 ..][0..8].* = @select(f32, to.*, @as(Eight, @splat(1)), @as(Eight, @splat(0)));
            amounts[row * 8 ..][0..8].* = @as(Eight, @splat(tip.amount)) * self.part.curve.at(8, squared);
            is_any = is_any or @reduce(.Or, to.*);
        }
        if (!is_any) return false;
        const given: Tip = .{ .center = tip.center, .radius = tip.radius, .amount = tip.amount, .up = plane.up, .height = plane.height, .direction = tip.direction, .along = tip.along, .side = @intCast(index % self.part.sides) };
        if (self.brush.factors(self.brush.context, &given, &origin, work.values, &work.normals, out) != 0) return error.Stopped;
        for (counts, 0..) |here, row| {
            const most: Eight = @splat(self.brush.largest_factor);
            const own = @select(f32, here, @as(Eight, out[row * 8 ..][0..8].*), @as(Eight, @splat(0)));
            if (!@reduce(.And, own == own)) return error.BadBrush;
            out[row * 8 ..][0..8].* = @as(Eight, amounts[row * 8 ..][0..8].*) * lesser(8, greater(8, own, -most), most);
        }
        return true;
    }
};

const models = @import("model.zig");
const Model = models.Model;

/// Where the surface is that belongs to eight voxels, in radii from the middle of a tip,
/// and the direction that it faces.
fn footAt(tip: *const Tip, origin: *const [3]f32, values: *const Block, normals: *const [3]Block, row: usize) [2][3]Eight {
    var foot: [3]Eight = undefined;
    var normal: [3]Eight = undefined;
    for (&foot, &normal, normals, Area.placesOf(@splat(0), @splat(0), row), origin, tip.center) |*to, *along, *from, at, first, center| {
        along.* = from[row * 8 ..][0..8].*;
        to.* = (at + @as(Eight, @splat(first)) - @as(Eight, values[row * 8 ..][0..8].*) * along.* - @as(Eight, @splat(center))) / @as(Eight, @splat(tip.radius));
    }
    return .{ foot, normal };
}

/// The clay brush as a function.
fn clayFactors(_: ?*anyopaque, tip: *const Tip, origin: *const [3]f32, values: *const Block, normals: *const [3]Block, out: *Block) callconv(.c) i32 {
    const up = clay.splat(8, tip.up);
    for (0..64) |row| {
        const foot, const normal = footAt(tip, origin, values, normals, row);
        const over = clay.dot(8, foot, up) - @as(Eight, @splat(tip.height / tip.radius));
        const wanted = @as(Eight, @splat(1)) - @as(Eight, @splat(std.math.sign(tip.amount))) * over / @as(Eight, @splat(0.15));
        const level = lesser(8, greater(8, wanted, @splat(0)), @splat(2));
        out[row * 8 ..][0..8].* = level * greater(8, clay.dot(8, normal, up), @splat(0));
    }
    return 0;
}

/// Digs a groove. The context is how much it pulls the surface towards the line of the
/// stroke, as a multiple of the amount.
fn creaseFactors(context: ?*anyopaque, tip: *const Tip, origin: *const [3]f32, values: *const Block, normals: *const [3]Block, out: *Block) callconv(.c) i32 {
    const pinch: *const f32 = @ptrCast(@alignCast(context.?));
    const along = clay.splat(8, tip.direction);
    const up = clay.splat(8, tip.up);
    for (0..64) |row| {
        const foot, const normal = footAt(tip, origin, values, normals, row);
        const far = clay.dot(8, foot, along);
        const high = clay.dot(8, foot, up);
        // How far it is to the side of the line, and how much the surface faces away from it.
        var squared: Eight = @splat(0);
        var away: Eight = @splat(0);
        for (foot, along, up, normal) |v, a, b, n| {
            const across = v - far * a - high * b;
            squared += across * across;
            away += across * n;
        }
        const rest = greater(8, @as(Eight, @splat(1)) - @sqrt(squared), @splat(0));
        out[row * 8 ..][0..8].* = rest * rest * rest * (@as(Eight, @splat(1)) + away * @as(Eight, @splat(pinch.*)));
    }
    return 0;
}

/// A block with its top at z = 0, or a ball, with a surface that isn't level.
fn solidOf(format: picovdb.Format, is_ball: bool) !Model {
    var model: Model = try .create(testing.allocator, format, 3);
    errdefer model.deinit();
    if (is_ball) {
        try model.combineShape(&.sphere(.{ 0, 0, -40 }, 40), .{ 200, 10, 10, 255 }, .@"union", 0);
    } else {
        try model.combineShape(&.box(.{ 0, 0, -20 }, .{ 60, 40, 20 }, 0), .{ 200, 10, 10, 255 }, .@"union", 0);
    }
    model.endStroke();
    return model;
}

fn heightAt(model: *const Model, x: f32, y: f32) !f32 {
    return 100 - (try model.trace(.{ x, y, 100 }, .{ 0, 0, -1 }, 1000, .now)).?.distance;
}

/// Strokes over the top along x, with one call for each dab. With two sides, the second
/// one is the mirror image across x = 0.
fn strokeOver(model: *Model, brush: *const Brush, y: f32, radius: f32) !void {
    var last: ?[3]f32 = null;
    for (0..17) |i| {
        const x = @as(f32, @floatFromInt(i)) * 2.5 - 25;
        const to = [3]f32{ x, y, try heightAt(model, x, y) };
        if (last) |from| {
            const pair = [2]Dab{ .{ .from = from, .to = to, .radius = radius }, .{ .from = .{ -from[0], from[1], from[2] }, .to = .{ -to[0], to[1], to[2] }, .radius = radius } };
            try model.strokeCustom(brush, pair[0..brush.sides()]);
        }
        last = to;
    }
    model.endStroke();
}

test "clay through a function does the same as clay" {
    const Case = struct { format: picovdb.Format = .u16, is_ball: bool = true, strength: f32, curve: ?[2]f32 = null, pairs: bool = false, jobs: Jobs = .{}, radius: f32 = 16 };
    for ([_]Case{
        .{ .strength = 1 },
        .{ .strength = 0.7, .pairs = true, .jobs = threads(4) },
        .{ .strength = -0.8, .curve = .{ 0, 0 }, .pairs = true, .is_ball = false },
        .{ .strength = 0.4, .format = .f32, .curve = .{ 1, 1 }, .jobs = threads(3), .radius = 30 },
        .{ .strength = -1, .format = .u8, .is_ball = false, .radius = 5 },
    }) |case| {
        const brush: Brush = .{ .factors = clayFactors, .amount = case.strength * 0.3, .largest_factor = 2, .pairs = @intFromBool(case.pairs), .has_curve = @intFromBool(case.curve != null), .curve = case.curve orelse @splat(0) };
        var own = try solidOf(case.format, case.is_ball);
        defer own.deinit();
        var given = try solidOf(case.format, case.is_ball);
        defer given.deinit();
        given.jobs = case.jobs;
        var prng: std.Random.DefaultPrng = .init(5);
        const random = prng.random();
        var last: ?[3]f32 = null;
        for (0..12) |i| {
            const x = @as(f32, @floatFromInt(i)) * 4 - 24;
            const y = random.float(f32) * 8 - 4;
            const to = [3]f32{ x, y, try heightAt(&own, x, y) };
            const from = last orelse to;
            last = to;
            const pair = [2]Dab{ .{ .from = from, .to = to, .radius = case.radius }, .{ .from = .{ -from[0], from[1], from[2] }, .to = .{ -to[0], to[1], to[2] }, .radius = case.radius } };
            const dabs = pair[0..brush.sides()];
            try own.stroke(.{ .kind = .clay, .strength = case.strength, .pairs = case.pairs, .curve = case.curve }, dabs);
            try given.strokeCustom(&brush, dabs);
        }
        // The function gets more rounds, and each does less.
        try expectNearValues(&own, &given, 0.1);
        try testing.expect(@abs(try heightAt(&own, 0, 0)) > 0.5);
    }
}

/// How deep the groove of a crease is in its middle, and how wide at half of that.
fn grooveOf(pinch: f32) ![2]f32 {
    var model = try solidOf(.u16, false);
    defer model.deinit();
    const brush: Brush = .{ .factors = creaseFactors, .context = @constCast(&pinch), .amount = -0.4, .largest_factor = 2 };
    for (0..3) |_| try strokeOver(&model, &brush, 0, 16);
    const deep = -try heightAt(&model, 0, 0);
    var last = deep;
    for (1..17) |y| {
        const next = -try heightAt(&model, 0, @floatFromInt(y));
        try testing.expect(next < last + 0.02);
        try testing.expectApproxEqAbs(next, -try heightAt(&model, 0, -@as(f32, @floatFromInt(y))), 0.1);
        last = next;
    }
    try testing.expectApproxEqAbs(0, last, 0.02);
    var half: f32 = 0;
    while (-try heightAt(&model, 0, half) > deep / 2) half += 0.05;
    return .{ deep, 2 * half };
}

test "a crease is deepest in its middle, and narrower if it pinches" {
    const plain = try grooveOf(0);
    const pinched = try grooveOf(3);
    try testing.expect(plain[0] > 3 and pinched[0] > 3);
    try testing.expect(pinched[1] < 0.9 * plain[1]);
}

test "a mirrored brush keeps a symmetric model symmetric, and jobs change nothing" {
    const pinch: f32 = 2;
    const brush: Brush = .{ .factors = creaseFactors, .context = @constCast(&pinch), .amount = -0.4, .largest_factor = 2, .pairs = 1 };
    var both: [2]Model = .{ try solidOf(.u16, true), try solidOf(.u16, true) };
    defer for (&both) |*model| model.deinit();
    both[1].jobs = threads(8);
    for (&both) |*model| for ([_]f32{ 0, 7 }) |y| try strokeOver(model, &brush, y, 14);
    try models.expectSameBytes(&both[0], &both[1]);
    var here: picovdb.Accessor = .init(&both[0].file, &both[0].file.grids.items[0]);
    var there: picovdb.Accessor = .init(&both[0].file, &both[0].file.grids.items[0]);
    for (0..45) |a| for (0..60) |b| for (0..40) |c| {
        const at = [3]i32{ @intCast(a), @as(i32, @intCast(b)) - 30, @as(i32, @intCast(c)) - 35 };
        try testing.expectEqual(here.getValue(at), there.getValue(.{ -at[0], at[1], at[2] }));
    };
    try testing.expect(try heightAt(&both[0], 0, 0) < -1);
}

/// Remembers the tips that a function gets, and can end the call at one of them.
const Seen = struct {
    tips: [4096]Tip = undefined,
    count: usize = 0,
    /// Ends the call after so many tips.
    left: usize = std.math.maxInt(usize),
    ends: enum { stop, nan } = .stop,

    fn factors(context: ?*anyopaque, tip: *const Tip, _: *const [3]f32, _: *const Block, _: *const [3]Block, out: *Block) callconv(.c) i32 {
        const self: *Seen = @ptrCast(@alignCast(context.?));
        self.tips[self.count] = tip.*;
        self.count += 1;
        const is_last = self.count > self.left;
        out.* = @splat(if (is_last and self.ends == .nan) std.math.nan(f32) else 0.5);
        return @intFromBool(is_last and self.ends == .stop);
    }
};

test "the way along a stroke goes on from call to call, on each side" {
    var model = try solidOf(.u16, false);
    defer model.deinit();
    var seen: Seen = .{};
    const brush: Brush = .{ .factors = Seen.factors, .context = &seen, .amount = 0.05, .pairs = 1 };
    // The second side goes half as far, and across. Each stroke has 3 calls of 2 dabs. The
    // short ones share a place.
    for (0..2) |_| {
        seen.count = 0;
        var most: [2]f32 = @splat(0);
        for (0..3) |i| {
            var dabs: [4]Dab = undefined;
            for (&dabs, 0..) |*dab, n| {
                const from = @as(f32, @floatFromInt(i * 2 + n / 2)) * 2;
                dab.* = if (n % 2 == 0) .{ .from = .{ from, 0, 0 }, .to = .{ from + 2, 0, 0 }, .radius = 16 } else .{ .from = .{ -20, from / 2, 0 }, .to = .{ -20, from / 2 + 1, 0 }, .radius = 16 };
            }
            const first = seen.count;
            try model.strokeCustom(&brush, &dabs);
            try testing.expect(seen.count > first);
            const middle = @as(f32, @floatFromInt(i)) * 4 + 2;
            for (seen.tips[first..seen.count]) |*tip| {
                try testing.expectApproxEqAbs(if (tip.side == 0) middle else middle / 2, tip.along, 1e-5);
                try testing.expectApproxEqAbs(@as(f32, if (tip.side == 0) tip.center[0] else tip.center[1]), tip.along, 1e-5);
                try testing.expectEqual(if (tip.side == 0) [3]f32{ 1, 0, 0 } else [3]f32{ 0, 1, 0 }, tip.direction);
                try testing.expect(tip.up[2] > 0.99 and tip.amount > 0);
                most[tip.side] = tip.along;
            }
        }
        try testing.expect(most[0] > 9 and most[1] > 4);
        model.endStroke();
    }
}

test "a stroke of a function is one step to undo" {
    var model = try solidOf(.u16, false);
    defer model.deinit();
    var before = try model.copy();
    defer before.deinit();
    const pinch: f32 = 1;
    const brush: Brush = .{ .factors = creaseFactors, .context = @constCast(&pinch), .amount = -0.4 };
    const steps = model.history().current;
    try strokeOver(&model, &brush, 0, 12);
    try testing.expectEqual(steps + 1, model.history().current);
    var after = try model.copy();
    defer after.deinit();
    try testing.expect(try model.undo());
    try expectSameValues(&before, &model);
    try testing.expect(try model.redo());
    try expectSameValues(&after, &model);
    const hit = (try model.trace(.{ 0, 0, 100 }, .{ 0, 0, -1 }, 1000, .now)).?;
    try testing.expectEqual([4]u8{ 200, 10, 10, 255 }, model.file.colorsOf(&model.file.grids.items[0], hit.surface, 1)[0]);
}

fn expectSameValues(a: *const Model, b: *const Model) !void {
    try expectNearValues(a, b, 0);
}

/// Compares the values near the top of two models.
fn expectNearValues(a: *const Model, b: *const Model, most: f32) !void {
    var one: picovdb.Accessor = .init(&a.file, &a.file.grids.items[0]);
    var other: picovdb.Accessor = .init(&b.file, &b.file.grids.items[0]);
    for (0..130) |x| for (0..50) |y| for (0..24) |z| {
        const at = [3]i32{ @as(i32, @intCast(x)) - 65, @as(i32, @intCast(y)) - 25, @as(i32, @intCast(z)) - 14 };
        try testing.expectApproxEqAbs(one.getValue(at), other.getValue(at), most);
    };
}

test "a function that stops leaves a model that is whole" {
    const dab: Dab = .{ .from = .{ -20, 0, 0 }, .to = .{ 20, 0, 0 }, .radius = 16 };
    for ([_]@FieldType(Seen, "ends"){ .stop, .nan }) |ends| for ([_]usize{ 0, 1, 40, 300 }) |left| {
        var model = try solidOf(.u16, false);
        defer model.deinit();
        var before = try model.copy();
        defer before.deinit();
        const steps = model.history().current;
        var seen: Seen = .{ .left = left, .ends = ends };
        var brush: Brush = .{ .factors = Seen.factors, .context = &seen, .amount = 0.4 };
        try testing.expectError(if (ends == .stop) error.Stopped else error.BadBrush, model.strokeCustom(&brush, &.{dab}));
        try testing.expectEqual(left + 1, seen.count);
        // Early on nothing has changed. Later the stroke has a part of the changes.
        try testing.expectEqual(steps + @intFromBool(left == 300), model.history().current);
        if (left < 300) try expectSameValues(&before, &model);
        // The stroke can go on, and one undo takes all of it back.
        brush.factors = clayFactors;
        try model.strokeCustom(&brush, &.{dab});
        try testing.expectEqual(steps + 1, model.history().current);
        try testing.expect(try heightAt(&model, 0, 0) > 3);
        try testing.expect(try model.undo());
        try expectSameValues(&before, &model);
    };
}

/// Fills all of `out` with the number that the context has.
fn sameFactors(context: ?*anyopaque, _: *const Tip, _: *const [3]f32, _: *const Block, _: *const [3]Block, out: *Block) callconv(.c) i32 {
    const factor: *const f32 = @ptrCast(@alignCast(context.?));
    out.* = @splat(factor.*);
    return 0;
}

test "a factor of 1 moves the surface by the amount, and falls to the edge" {
    for ([_]?[2]f32{ null, .{ 0, 0 }, .{ 1, 1 } }) |points| for ([_]f32{ 0.3, -0.3 }) |amount| {
        var model = try solidOf(.u16, false);
        defer model.deinit();
        const factor: f32 = 1;
        try model.strokeCustom(&.{ .factors = sameFactors, .context = @constCast(&factor), .amount = amount, .has_curve = @intFromBool(points != null), .curve = points orelse @splat(0) }, &.{.{ .from = .{ -40, 0, 0 }, .to = .{ 40, 0, 0 }, .radius = 16 }});
        try testing.expectApproxEqAbs(amount * 16, try heightAt(&model, 0, 0), 0.5);
        var last = @abs(try heightAt(&model, 0, 0));
        for (1..18) |y| {
            const next = @abs(try heightAt(&model, 0, @floatFromInt(y)));
            try testing.expect(next < last + 0.02 and last - next < 1.5);
            last = next;
        }
        try testing.expectApproxEqAbs(0, last, 0.02);
    };
}

test "a factor counts up to the largest one" {
    // What the function gives, and the largest factor of the brush.
    const Case = struct { f32, f32 };
    var models_of: [3]Model = undefined;
    var count: usize = 0;
    defer for (models_of[0..count]) |*model| model.deinit();
    for (&models_of, [_]Case{ .{ 1, 1 }, .{ 4, 1 }, .{ 4, 4 } }) |*model, case| {
        model.* = try solidOf(.u16, false);
        count += 1;
        try model.strokeCustom(&.{ .factors = sameFactors, .context = @constCast(&case[0]), .amount = 0.1, .largest_factor = case[1] }, &.{.{ .from = .{ -40, 0, 0 }, .to = .{ 40, 0, 0 }, .radius = 20 }});
    }
    try models.expectSameBytes(&models_of[0], &models_of[1]);
    try testing.expectApproxEqAbs(0.1 * 20, try heightAt(&models_of[0], 0, 0), 0.3);
    try testing.expectApproxEqAbs(4 * 0.1 * 20, try heightAt(&models_of[2], 0, 0), 1);
}

test "a stroke with many dabs in a call leaves no nicks" {
    // With a larger factor and a smaller amount, it is the same stroke.
    for ([_]f32{ 1, 8 }) |factor| for ([_]f32{ -0.12, 0.12, -0.3 }) |amount| {
        const radius: f32 = if (amount == -0.3) 10 else 40;
        var model = try solidOf(.u16, false);
        defer model.deinit();
        for (0..4) |i| {
            var dabs: [5]Dab = undefined;
            for (&dabs, i * dabs.len..) |*dab, n| {
                const x = @as(f32, @floatFromInt(n)) * 4 - 40;
                const z = try heightAt(&model, x, 0);
                dab.* = .{ .from = .{ x, 0, z }, .to = .{ x + 4, 0, z }, .radius = radius };
            }
            try model.strokeCustom(&.{ .factors = sameFactors, .context = @constCast(&factor), .amount = amount / factor, .largest_factor = factor }, &dabs);
        }
        var heights: [51]f32 = undefined;
        for (0..4) |y| {
            for (&heights, 0..) |*height, n| height.* = try heightAt(&model, @as(f32, @floatFromInt(n)) - 25, @floatFromInt(y));
            for (heights[0..49], heights[1..50], heights[2..]) |a, b, c| try testing.expect(@abs(a - 2 * b + c) < 0.15);
        }
    };
}

test "a factor of 0 changes nothing" {
    const factor: f32 = 0;
    for ([_]picovdb.Format{ .u8, .u16, .f32 }) |format| {
        // Its edges lie exactly on voxels.
        var model = try solidOf(format, false);
        defer model.deinit();
        var before = try solidOf(format, false);
        defer before.deinit();
        const steps = model.history().current;
        try model.strokeCustom(&.{ .factors = sameFactors, .context = @constCast(&factor), .amount = 0.3 }, &.{.{ .from = .{ -20, 40, 0 }, .to = .{ 20, 40, 0 }, .radius = 12 }});
        try testing.expectEqual(steps, model.history().current);
        try models.expectSameBytes(&before, &model);
    }
}

/// Gives a number only where `out` comes with 1. It stops if there is no surface next to such
/// a voxel, or if that is further than a radius away.
fn markedFactors(_: ?*anyopaque, tip: *const Tip, origin: *const [3]f32, values: *const Block, normals: *const [3]Block, out: *Block) callconv(.c) i32 {
    for (0..64) |row| {
        const foot, _ = footAt(tip, origin, values, normals, row);
        const value: Eight = values[row * 8 ..][0..8].*;
        const is_marked = @as(Eight, out[row * 8 ..][0..8].*) == @as(Eight, @splat(1));
        const is_there = (clay.dot(8, foot, foot) < @as(Eight, @splat(1.0001))) & (@abs(value) < @as(Eight, @splat(3)));
        if (@reduce(.Or, is_marked & !is_there)) return 1;
        out[row * 8 ..][0..8].* = @select(f32, is_marked, @as(Eight, @splat(0.5)), @as(Eight, @splat(std.math.nan(f32))));
    }
    return 0;
}

test "a function finds a 1 where it counts" {
    const half: f32 = 0.5;
    for ([_]bool{ false, true }) |is_ball| {
        var all = try solidOf(.u16, is_ball);
        defer all.deinit();
        var marked = try solidOf(.u16, is_ball);
        defer marked.deinit();
        const dab: Dab = .{ .from = .{ -10, 0, 0 }, .to = .{ 10, 0, 0 }, .radius = 16 };
        try all.strokeCustom(&.{ .factors = sameFactors, .context = @constCast(&half), .amount = 0.3 }, &.{dab});
        try marked.strokeCustom(&.{ .factors = markedFactors, .amount = 0.3 }, &.{dab});
        try models.expectSameBytes(&all, &marked);
    }
}

test "a brush with numbers that make no sense is refused" {
    var model = try solidOf(.u16, false);
    defer model.deinit();
    const good: Brush = .{ .factors = clayFactors, .amount = 0.1 };
    const dab: Dab = .{ .from = @splat(0), .to = @splat(0), .radius = 9 };
    for ([_]f32{ std.math.nan(f32), 1.1, -1.1, 9 }) |bad| {
        var brush = good;
        brush.amount = bad;
        try testing.expectError(error.BadBrush, model.strokeCustom(&brush, &.{dab}));
        brush = good;
        brush.has_curve = 1;
        brush.curve[1] = bad;
        try testing.expectError(error.BadBrush, model.strokeCustom(&brush, &.{dab}));
    }
    for ([_]f32{ std.math.nan(f32), 0, 0.9, 8.1 }) |bad| {
        var brush = good;
        brush.largest_factor = bad;
        try testing.expectError(error.BadBrush, model.strokeCustom(&brush, &.{dab}));
    }
    var pairs = good;
    pairs.pairs = 1;
    try testing.expectError(error.BadDab, model.strokeCustom(&pairs, &.{dab}));
    try testing.expectError(error.BadDab, model.strokeCustom(&good, &.{.{ .from = @splat(0), .to = .{ 3000, 0, 0 }, .radius = 9 }}));
}
