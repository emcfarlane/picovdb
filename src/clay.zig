//! The clay brush. It lays a layer on the surface, or digs one off if its strength is
//! negative. It raises low places the most, and leaves places that are high above the
//! rest. So hollows fill first, and strokes over each other build up. When it digs, it
//! lowers high places the most.
//!
//! `partsOf` turns dabs into tips. A tip is the brush at one place. It moves the surface
//! along the mean direction that the surface faces there. Voxels have distances only near
//! the surface, so the tips act in rounds of small steps. All tips of a round act at the
//! same time. Then some passes turn the values back into distances.
//!
//! A part is a few rounds near each other. For each part, `Model.stroke` finds the leaves
//! near the tips, calls `apply`, and takes the paint along. flatten.zig and custom.zig use
//! the same parts and rounds.

const std = @import("std");
const builtin = @import("builtin");
const testing = std.testing;
const picovdb = @import("picovdb.zig");
const Jobs = @import("jobs.zig").Jobs;
const areas = @import("area.zig");
const Area = areas.Area;
const Block = areas.Block;
const Eight = areas.Eight;
const lesser = picovdb.lesser;
const greater = picovdb.greater;
const smooth = @import("smooth.zig");
const move = @import("move.zig");
const melt = @import("melt.zig");
const curves = @import("curve.zig");
const Curve = curves.Curve;
const Dab = @import("model.zig").Dab;

/// The height of a stroke of full strength in its middle, in radii.
const RISE = 0.3;
/// How far above the mean height around a tip the surface stops rising, in radii. For a
/// tip that digs, it is how far below that height the surface stops going down.
const LIMIT = 0.15;
/// How far from the middle of a tip the surface counts for that mean height, in radii.
const AROUND = 0.6;
/// The length of a stroke that does as much as a tap, in radii.
const TAP = 1.0;
/// The greatest distance between the places along a stroke where the brush acts, in
/// radii.
const SPACING = 0.25;

/// `End.direction` is a mean over about this much of the end of a stroke, in radii. The
/// single dabs of a hand that trembles go in many directions.
const STEADY = 0.5;
/// The furthest that a round moves the surface, in voxels.
pub const MOST = 1.4;
/// The most rounds in a part.
const ROUNDS = 3;
/// The greatest distance of a tip from the first tip of the part on its side, in radii.
const REACH = 2;
/// The furthest that a part moves the surface, in voxels. Paint could get lost if this
/// were more than `FURTHEST_SOURCE` of model.zig.
pub const FURTHEST_IN_PART = MOST * ROUNDS;
/// The longest dab that a clay or flatten brush takes, in radii.
pub const LONGEST_DAB = 256;
/// The most that the amounts of the tips of one side add up to at one place, in voxels.
/// This limits how many rounds a very large brush takes.
const MOST_AT_PLACE = 64;
/// Next to the surface, a pass leaves a value as it is if it differs from its neighbors
/// by no more than this. Exact distances differ by at most 1.
const STEEPEST = 1.3;

/// The brush at one place. Lengths are in voxels.
pub const Tip = struct {
    center: [3]f32,
    radius: f32,
    /// How far the tip raises a level surface in its middle. The amount is negative for a
    /// clay brush that digs. For a flatten brush it is positive, and says how far the tip
    /// lowers surface that is high above its plane.
    amount: f32,
    /// The direction in which the brush moves at this tip, with a length of 1, or zeros
    /// if it doesn't move. Unlike `End.direction`, this isn't a mean over the end of the
    /// stroke.
    direction: [3]f32 = @splat(0),
    /// How far the stroke has come up to here on this side, in voxels. Only custom.zig
    /// needs it.
    along: f32 = 0,
    /// True if the stroke comes here from the tip before on the same side. Both tips are
    /// then on the same face of a thin solid.
    goes_on: bool,
    /// How much this tip and the one of the other side count as one, for
    /// `curves.sharesOf`. Only the tips of the first side have it.
    as_one: f32 = 0,

    /// Returns how far from the middle of the tip the surface counts for
    /// `Goal.direction`.
    fn directionReach(self: *const Tip) f32 {
        return self.radius * 0.5 + 8;
    }
};

/// A few rounds of tips near each other. The tips of a round act at the same time.
pub const Part = struct {
    /// 1, or 2 for a mirrored brush.
    sides: usize,
    curve: Curve,
    /// The tips of all rounds, one round after the other. With two sides, each tip of the
    /// first side is followed by the tip of the second side.
    tips: [ROUNDS * TIPS]Tip = undefined,
    /// Each tip as a tap. The model finds the leaves near these.
    dabs: [ROUNDS * TIPS]Dab = undefined,
    /// Where each round ends in `tips`.
    ends: [ROUNDS]usize = undefined,
    /// The number of rounds.
    count: usize = 0,

    /// The most tips in a round on one side.
    const TIPS_OF_SIDE = 8;
    /// The most tips in a round on both sides together.
    pub const TIPS = 2 * TIPS_OF_SIDE;

    /// Returns the tips of round `i`.
    pub fn round(self: *const Part, i: usize) []const Tip {
        return self.tips[if (i == 0) 0 else self.ends[i - 1]..self.ends[i]];
    }

    /// Returns all tips of the part, each as a tap.
    pub fn places(self: *const Part) []const Dab {
        return self.dabs[0..self.ends[self.count - 1]];
    }

    /// Returns how far past the radius of its tips a part needs values, in voxels.
    /// `outside` is the end of the band. A small tip needs values from further out than
    /// the voxels that it changes, to find the direction that the surface faces.
    pub fn reach(self: *const Part, outside: f32) f32 {
        var most = outside;
        for (self.tips[0..self.places().len]) |*tip| most = @max(most, tip.directionReach() + 1 - tip.radius);
        return most;
    }
};

/// How much a stroke does in its middle. That is the sum of the amounts of its tips, each
/// times the strength of the curve there. It is negative for a clay brush that digs.
pub const Amount = struct {
    /// The amount in radii.
    of_radius: f32,
    /// The least amount, in voxels. It replaces `of_radius` for a brush that is so small
    /// that `of_radius` would give less.
    least: f32 = 0,

    /// Returns the amount in voxels, times the length of `way` in radii. `way` itself is
    /// in voxels. Divided by `Curve.area`, the result is the sum of the amounts of all
    /// tips along `way`. The division is needed because the tips overlap: a place in the
    /// middle of a stroke gets `Curve.area` times the amounts along one radius of it.
    fn over(self: Amount, way: f32, radius: f32) f32 {
        const far = self.of_radius * radius;
        return (if (@abs(far) > self.least) far else self.least) * way / radius;
    }
};

/// How far a stroke has got on one side.
pub const End = struct {
    at: [3]f32,
    /// The mean direction of the stroke up to here. Places further back count less. The
    /// length is at most 1, and less after a short stroke or one that goes back and
    /// forth.
    direction: [3]f32,
    /// How far the stroke has come, in voxels.
    along: f32 = 0,

    /// Returns the end of a stroke after one more dab. `before` is null if the stroke
    /// starts with this dab. This leaves out `along`.
    fn after(before: ?End, dab: *const Dab) End {
        var end: End = .{ .at = dab.to, .direction = if (before) |own| own.direction else @splat(0) };
        const length = move.lengthOf(dab);
        if (length == 0) return end;
        const old = @exp(-length / (dab.radius * STEADY));
        for (&end.direction, dab.from, dab.to) |*way, a, b| way.* = way.* * old + (b - a) / length * (1 - old);
        return end;
    }
};

/// Splits the dabs of one call into parts. Call `next` until it returns null. Then keep
/// `last` for the next call of the stroke.
pub const Parts = struct {
    /// The dabs that are left. With two sides, each dab of the first side is followed by
    /// the dab of the second side. A radius of 0 stands for no dab on that side.
    dabs: []const Dab,
    sides: usize,
    curve: Curve,
    amount: Amount,
    /// The most that the amounts of one round add up to, in voxels.
    most: f32,
    /// The end of the stroke on each side, or null if the stroke isn't on that side. A
    /// dab that stays at this point does nothing.
    last: [2]?End,
    /// The leg that the next tip is from, or null if the next leg has to be found first.
    leg: ?Leg = null,

    /// A dab of each side, which can stand for several short ones.
    const Leg = struct {
        dabs: [2]Dab,
        /// How far each side goes, in voxels. A tap counts as `TAP` radii, and a side
        /// that does nothing counts as 0.
        ways: [2]f32 = @splat(0),
        /// The same without the length that a tap counts as.
        lengths: [2]f32 = @splat(0),
        /// The end of the stroke before this leg, or null if the stroke starts here.
        before: [2]?End = @splat(null),
        /// The number of places where the brush acts. It is the same on both sides, even
        /// if one side goes further.
        places: usize = 0,
        /// The number of tips at each place, on each side.
        at_place: usize = 0,
        /// The amount of each tip on each side.
        amounts: [2]f32 = @splat(0),
        /// The index of the next tip, below `places * at_place`.
        tip: usize = 0,

        /// Returns the way of a side from the start of the leg to a place, as a dab.
        fn upTo(self: *const Leg, side: usize, place: usize) Dab {
            const along = (@as(f32, @floatFromInt(place)) + 0.5) / @as(f32, @floatFromInt(self.places));
            // A side without a dab gets the places of the other side, with amounts of 0.
            var dab = self.dabs[if (self.dabs[side].radius > 0) side else 1 - side];
            for (&dab.to, dab.from) |*to, from| to.* = from + (to.* - from) * along;
            return dab;
        }

        /// Returns how far the stroke has come on a side at a place, in voxels.
        fn alongAt(self: *const Leg, side: usize, place: usize) f32 {
            const part = (@as(f32, @floatFromInt(place)) + 0.5) / @as(f32, @floatFromInt(self.places));
            return (if (self.before[side]) |before| before.along else 0) + self.lengths[side] * part;
        }

        /// Returns how much both sides go the same way at a place of the leg, as
        /// `sameWay` does. Both sides need a dab.
        fn sameAt(self: *const Leg, place: usize) f32 {
            var ways: [2][3]f32 = undefined;
            for (&ways, self.before, 0..) |*way, before, side| way.* = End.after(before, &self.upTo(side, place)).direction;
            return sameWay(ways[0], ways[1]);
        }

        /// Adds the next dab of each side to the leg. Returns false if the dabs need a
        /// leg of their own. Short dabs share a leg of up to `SPACING` radii, and the
        /// brush acts at one place in it. So the number of dabs makes little difference.
        fn join(self: *Leg, dabs: []const Dab) bool {
            var ways = self.ways;
            var lengths = self.lengths;
            for (self.dabs[0..dabs.len], dabs, ways[0..dabs.len], lengths[0..dabs.len]) |*own, *dab, *way, *length| {
                if (own.radius != dab.radius) return false;
                if (dab.radius == 0) continue;
                way.* += move.lengthOf(dab);
                length.* += move.lengthOf(dab);
                if (way.* > dab.radius * SPACING or !std.meta.eql(own.to, dab.from)) return false;
            }
            self.ways = ways;
            self.lengths = lengths;
            for (self.dabs[0..dabs.len], dabs) |*own, *dab| own.to = dab.to;
            return true;
        }
    };

    /// Returns the next part, or null after the last one.
    pub fn next(self: *Parts) ?Part {
        var part: Part = .{ .sides = self.sides, .curve = self.curve };
        var count: usize = 0;
        for (&part.ends) |*end| {
            const first = count;
            var sum: f32 = 0;
            while (count - first < self.sides * Part.TIPS_OF_SIDE) {
                if (self.leg == null) self.leg = self.nextLeg() orelse break;
                const leg = &self.leg.?;
                const place = leg.tip / leg.at_place;
                var most: f32 = 0;
                var least: f32 = std.math.inf(f32);
                var is_far = false;
                for (0..self.sides) |side| {
                    const tip = &part.tips[count + side];
                    const dab = leg.upTo(side, place);
                    tip.* = .{ .center = dab.to, .radius = dab.radius, .amount = leg.amounts[side], .along = leg.alongAt(side, place), .goes_on = leg.tip > 0 or leg.before[side] != null };
                    const length = move.lengthOf(&dab);
                    if (length > 0) for (&tip.direction, dab.from, dab.to) |*way, a, b| {
                        way.* = (b - a) / length;
                    };
                    part.dabs[count + side] = .{ .from = tip.center, .to = tip.center, .radius = tip.radius };
                    most = @max(most, @abs(tip.amount));
                    least = @min(least, @abs(tip.amount));
                    const start = &part.tips[side];
                    is_far = is_far or move.lengthOf(&.{ .from = start.center, .to = tip.center, .radius = 0 }) > REACH * start.radius;
                }
                if (least > 0 and self.sides == 2) {
                    // Sides that go the same way lay one layer together where both reach.
                    // Sides that cross pass the same places one after the other, and each
                    // lays its own layer there. If their tips counted as one where the
                    // sides meet, there would be a notch.
                    const first_side, const second_side = .{ &part.tips[count], &part.tips[count + 1] };
                    const near = curves.asOne(self.curve, first_side.center, second_side.center, @max(first_side.radius, second_side.radius));
                    const same = leg.sameAt(place);
                    first_side.as_one = near * same;
                    most += least * near * (1 - same);
                }
                if (count > first and sum + most > self.most or is_far) break;
                sum += most;
                count += self.sides;
                leg.tip += 1;
                if (leg.tip == leg.places * leg.at_place) self.leg = null;
            }
            if (count == first) break;
            end.* = count;
            part.count += 1;
        }
        return if (count > 0) part else null;
    }

    /// Returns the next leg on which the brush does something, or null if there is none.
    fn nextLeg(self: *Parts) ?Leg {
        while (self.dabs.len > 0) {
            var leg: Leg = .{ .dabs = undefined };
            for (self.dabs[0..self.sides], 0..) |*dab, side| {
                leg.dabs[side] = dab.*;
                if (dab.radius == 0) continue;
                if (self.last[side]) |last| if (std.meta.eql(last.at, dab.from)) {
                    leg.before[side] = last;
                };
                const length = move.lengthOf(dab);
                leg.lengths[side] = length;
                leg.ways[side] = if (length > 0) length else if (leg.before[side] != null) 0 else dab.radius * TAP;
            }
            self.dabs = self.dabs[self.sides..];
            while (self.dabs.len > 0 and leg.join(self.dabs[0..self.sides])) self.dabs = self.dabs[self.sides..];
            // The stroke has ended on a side without a dab.
            for (self.last[0..self.sides], leg.dabs[0..self.sides], leg.before[0..self.sides], leg.lengths[0..self.sides]) |*last, *dab, before, length| {
                last.* = if (dab.radius > 0) .after(before, dab) else null;
                if (last.*) |*end| end.along = length + if (before) |own| own.along else 0;
            }
            var places: f32 = 0;
            for (leg.dabs[0..self.sides], leg.ways[0..self.sides]) |*dab, way| {
                if (way > 0) places = @max(places, @ceil(move.lengthOf(dab) / (dab.radius * SPACING)), 1);
            }
            if (places == 0 or self.amount.of_radius == 0) continue;
            var most: f32 = 0;
            var least: f32 = std.math.inf(f32);
            for (leg.dabs[0..self.sides], leg.ways[0..self.sides], leg.amounts[0..self.sides]) |*dab, way, *amount| {
                // Every curve is 1 in the middle of a tap. So a tap uses one area for all
                // curves, and gets equally high with each.
                const area = if (move.lengthOf(dab) > 0) self.curve.area() else Curve.wide.area();
                if (way > 0) amount.* = std.math.clamp(self.amount.over(way, dab.radius) / places / area, -MOST_AT_PLACE, MOST_AT_PLACE);
                most = @max(most, @abs(amount.*));
                least = @min(least, @abs(amount.*));
            }
            leg.places = @intFromFloat(places);
            // Where the sides cross, the amounts of both add up.
            if (self.sides == 2 and least > 0 and closest(&leg.dabs) < 2 * @max(leg.dabs[0].radius, leg.dabs[1].radius)) {
                var same: f32 = 1;
                for (0..leg.places) |place| same = @min(same, leg.sameAt(place));
                most += least * (1 - same);
            }
            const at_place = @max(@ceil(most / self.most), 1);
            for (&leg.amounts) |*amount| amount.* /= at_place;
            leg.at_place = @intFromFloat(at_place);
            return leg;
        }
        return null;
    }
};

/// Splits the dabs of a call of the clay brush into parts. `strength` is from -1 to 1,
/// and `outside` is the end of the band, in voxels. `last` is `Parts.last` from the call
/// before, or nulls for a new stroke.
pub fn partsOf(dabs: []const Dab, sides: usize, curve: Curve, strength: f32, outside: f32, last: [2]?End) Parts {
    // In a hollow, a tip moves the surface by up to twice its amount.
    return .{ .dabs = dabs, .sides = sides, .curve = curve, .amount = .{ .of_radius = strength * RISE }, .most = furthestInRound(outside) / 2, .last = last };
}

/// Returns how much two sides go the same way, from 0 to 1. `a` and `b` are the
/// `End.direction` of each side. If both have a length of 1, the result is the cosine of
/// the angle between them, or 0 if that is negative. The shorter they are, the closer the
/// result is to 1, as a short vector says little about where a side goes. So both sides
/// count as one for a tap, and for a pen that is held still or goes back and forth.
fn sameWay(a: [3]f32, b: [3]f32) f32 {
    const u = splat(1, a);
    const v = splat(1, b);
    const lengths = @sqrt(dot(1, u, u)[0]) * @sqrt(dot(1, v, v)[0]);
    return std.math.clamp(1 - lengths + @max(dot(1, u, v)[0], 0), 0, 1);
}

/// Returns how close two brushes get while they go along their dabs at the same time,
/// from middle to middle, in voxels.
fn closest(dabs: *const [2]Dab) f32 {
    var apart: [3]f32 = undefined;
    var change: [3]f32 = undefined;
    for (&apart, &change, dabs[0].from, dabs[0].to, dabs[1].from, dabs[1].to) |*to, *by, a, b, c, d| {
        to.* = c - a;
        by.* = (d - b) - (c - a);
    }
    const squared = dot(1, splat(1, change), splat(1, change))[0];
    const part = if (squared > 0) std.math.clamp(-dot(1, splat(1, apart), splat(1, change))[0] / squared, 0, 1) else 0;
    for (&apart, change) |*to, by| to.* += by * part;
    return @sqrt(dot(1, splat(1, apart), splat(1, apart))[0]);
}

/// Returns the furthest that a round may move the surface, in voxels. With a thin band
/// that is less than `MOST`, as the voxels next to the surface need a distance after the
/// round too.
pub fn furthestInRound(outside: f32) f32 {
    return @min(MOST, @max(outside - 1, 0.2));
}

/// The surface around a tip. `up` is the mean direction that the surface faces, with a
/// length of 1. `height` is the mean height of the surface along `up`, in voxels from the
/// middle of the tip.
pub const Plane = struct { up: [3]f32, height: f32 };

/// Sums over voxels at the surface. They are whole numbers, so the order in which jobs
/// add them makes no difference.
pub const Sums = struct {
    /// The sum of the weights of the voxels.
    weight: i64 = 0,
    /// The sum of the feet, each times the weight of its voxel.
    point: [3]i64 = @splat(0),
    /// The sum of the normals, each times the weight of its voxel.
    normal: [3]i64 = @splat(0),

    /// The whole number that stands for 1. A voxel weighs at most that much.
    pub const ONE = 1 << 24;

    /// Adds n voxels.
    fn add(self: *Sums, comptime n: comptime_int, weight: @Vector(n, f32), foot: *const [3]@Vector(n, f32), normal: *const [3]@Vector(n, f32)) void {
        self.weight += sumOf(n, weight);
        for (&self.point, foot) |*to, v| to.* += sumOf(n, weight * v);
        for (&self.normal, normal) |*to, v| to.* += sumOf(n, weight * v);
    }

    /// Returns the sum of n values as a whole number, in which `ONE` stands for 1. The
    /// values are from -1 to 1.
    pub fn sumOf(comptime n: comptime_int, values: @Vector(n, f32)) i64 {
        const whole: @Vector(n, i32) = @intFromFloat(values * @as(@Vector(n, f32), @splat(ONE)));
        return @reduce(.Add, @as(@Vector(n, i64), whole));
    }

    /// Returns the mean direction of the normals, with a length of 1. Returns null if
    /// there are none, or if they cancel each other out.
    pub fn direction(self: *const Sums) ?[3]f32 {
        var sum: [3]f64 = undefined;
        var squared: f64 = 0;
        for (&sum, self.normal) |*to, v| {
            to.* = @floatFromInt(v);
            squared += to.* * to.*;
        }
        if (squared < 1 << 20) return null;
        var unit: [3]f32 = undefined;
        for (&unit, sum) |*to, v| to.* = @floatCast(v / @sqrt(squared));
        return unit;
    }

    /// Returns the surface around a tip, or null if `direction` returns null. The sums
    /// have to be those of `Goal.plane`.
    pub fn plane(self: *const Sums, tip: *const Tip) ?Plane {
        const up = self.direction() orelse return null;
        var height: f64 = 0;
        for (self.point, up) |v, along| height += @as(f64, @floatFromInt(v)) * along;
        return .{ .up = up, .height = @floatCast(height / @as(f64, @floatFromInt(self.weight)) * tip.radius) };
    }
};

/// Returns the foot of each of n voxels, in radii from the middle of a tip. The foot is
/// the nearest place on the surface. It follows from the value and the normal of the
/// voxel.
pub fn footOf(comptime n: comptime_int, tip: *const Tip, at: [3]@Vector(n, f32), value: @Vector(n, f32), normal: *const [3]@Vector(n, f32)) [3]@Vector(n, f32) {
    var foot: [3]@Vector(n, f32) = undefined;
    for (&foot, at, normal, tip.center) |*to, v, along, c| to.* = (v - value * along - @as(@Vector(n, f32), @splat(c))) / @as(@Vector(n, f32), @splat(tip.radius));
    return foot;
}

/// Returns the direction in which the values around n voxels rise. It has a length of 1,
/// and less where the values hardly rise. `around` has the values below and above each
/// voxel on each axis, as from `Area.neighbors`.
pub fn normalOf(comptime n: comptime_int, around: *const [3][2]@Vector(n, f32)) [3]@Vector(n, f32) {
    var normal: [3]@Vector(n, f32) = undefined;
    for (&normal, around) |*to, pair| to.* = pair[1] - pair[0];
    const length = greater(n, @sqrt(dot(n, normal, normal)), @splat(1e-3));
    for (&normal) |*to| to.* /= length;
    return normal;
}

/// Returns the dot product of each of n pairs of vectors.
pub fn dot(comptime n: comptime_int, a: [3]@Vector(n, f32), b: [3]@Vector(n, f32)) @Vector(n, f32) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

/// Returns n copies of a vector.
pub fn splat(comptime n: comptime_int, v: [3]f32) [3]@Vector(n, f32) {
    return .{ @splat(v[0]), @splat(v[1]), @splat(v[2]) };
}

/// Returns the sums over the surface near a tip that `goal` needs. `surface` is as for
/// `planesOf`. With a `side`, surface that faces 90 degrees or more away from that
/// direction doesn't count.
pub fn sumsOf(surface: anytype, tip: *const Tip, goal: Goal, side: ?[3]f32) Sums {
    const reach = switch (goal) {
        .direction => tip.directionReach(),
        .plane => tip.radius * AROUND,
    };
    return surface.total(Sums, tip, reach, Measure{ .goal = goal, .side = side });
}

/// What the sums of a tip are for.
pub const Goal = enum {
    /// The direction that the surface faces next to the middle of the tip. The nearest
    /// surface counts most.
    direction,
    /// The mean direction and height of the surface up to `AROUND` radii from the middle.
    plane,
};

/// Adds voxels to the sums of a tip, for `sumsOf`.
const Measure = struct {
    goal: Goal,
    side: ?[3]f32,

    /// Adds n voxels. The parameter without a name is an `Under`, which only flatten.zig
    /// needs.
    pub fn add(self: Measure, comptime n: comptime_int, sums: *Sums, tip: *const Tip, at: [3]@Vector(n, f32), value: @Vector(n, f32), around: *const [3][2]@Vector(n, f32), _: anytype) void {
        const one: @Vector(n, f32) = @splat(1);
        const zero: @Vector(n, f32) = @splat(0);
        // With `1 - |value|` as the weight, equal areas of the surface count the same,
        // wherever they are between voxels.
        const here = one - @abs(value);
        if (!@reduce(.Or, here > zero)) return;
        const normal = normalOf(n, around);
        const foot = footOf(n, tip, at, value, &normal);
        const squared = dot(n, foot, foot);
        var weight = greater(n, here, zero);
        if (self.side) |up| weight = @select(f32, dot(n, normal, splat(n, up)) > zero, weight, zero);
        switch (self.goal) {
            .direction => {
                const away = squared * @as(@Vector(n, f32), @splat(tip.radius * tip.radius));
                const near = greater(n, one - away / @as(@Vector(n, f32), @splat(tip.directionReach() * tip.directionReach())), zero);
                // The direction doesn't need the feet. Those of far voxels would be too
                // large for the sums.
                sums.add(n, weight * near * near / (one + away), &splat(n, @splat(0)), &normal);
            },
            .plane => {
                const rest = greater(n, one - squared / @as(@Vector(n, f32), @splat(AROUND * AROUND)), zero);
                sums.add(n, weight * rest * rest, &foot, &normal);
            },
        }
    }
};

/// Returns the surface around each tip of a round, or null for a tip that does nothing or
/// finds no surface. `surface` is a `Surface`, or has a `total` that does the same.
///
/// `facing` is the direction that the surface faced at the last tip of each side. Each
/// tip updates it. It keeps a stroke on one face of a thin solid, even if the tips before
/// have moved that face further away than the other one.
pub fn planesOf(tips: []const Tip, sides: usize, facing: *[2]?[3]f32, surface: anytype) [Part.TIPS]?Plane {
    var planes: [Part.TIPS]?Plane = @splat(null);
    for (planes[0..tips.len], tips, 0..) |*plane, *tip, i| {
        if (tip.amount == 0) continue;
        const last = &facing[i % sides];
        const way = if (tip.goes_on) last.* else null;
        last.* = sumsOf(surface, tip, .direction, way).direction() orelse
            if (way != null) sumsOf(surface, tip, .direction, null).direction() else null;
        if (last.*) |up| plane.* = sumsOf(surface, tip, .plane, up).plane(tip);
    }
    return planes;
}

/// Returns how much a pass does at n voxels after a round, from 0 to 1. Tips without a
/// plane don't count.
pub fn shareOf(comptime n: comptime_int, curve: Curve, tips: []const Tip, planes: anytype, at: [3]@Vector(n, f32), outside: f32) @Vector(n, f32) {
    const Many = @Vector(n, f32);
    const zero: Many = @splat(0);
    // Adds up each side on its own, so that rounding does the same to both.
    var shares: [2]Many = @splat(zero);
    for (tips, planes, 0..) |*tip, plane, i| if (plane != null) {
        // This goes by the place of a voxel and not by its value, as voxels above a
        // surface that moves may have no distance yet.
        var away = zero;
        for (at, tip.center) |v, c| away += (v - @as(Many, @splat(c))) * (v - @as(Many, @splat(c)));
        const near = greater(n, @sqrt(away) - @as(Many, @splat(outside)), zero) / @as(Many, @splat(tip.radius));
        shares[i % 2] += @abs(@as(Many, @splat(tip.amount))) * curve.at(n, near * near);
    };
    return move.shareOf(n, shares[0] + shares[1]);
}

/// Returns which values are distances. A value at an end of the band only says that the
/// surface is at least that far away.
pub fn isKnown(comptime n: comptime_int, value: @Vector(n, f32), outside: f32, inside: f32) @Vector(n, bool) {
    return (value < @as(@Vector(n, f32), @splat(outside))) & (value > @as(@Vector(n, f32), @splat(inside)));
}

/// Returns how much of its amount a tip does where the surface is turned from its plane.
/// `faces` is the cosine of the angle between them. On the far face of a thin solid the
/// cosine is negative, so that face stays.
fn turned(comptime n: comptime_int, faces: @Vector(n, f32)) @Vector(n, f32) {
    return greater(n, faces, @splat(0));
}

/// Returns the values of n voxels after a round, and how much a pass does there, from
/// `shareOf`. The voxels follow each other along z. The parameter without a name is an
/// `Under`, which only flatten.zig needs.
pub fn moved(comptime n: comptime_int, part: *const Part, tips: []const Tip, planes: []const ?Plane, at: [3]@Vector(n, f32), value: @Vector(n, f32), around: *const [3][2]@Vector(n, f32), _: anytype, outside: f32, inside: f32) [2]@Vector(n, f32) {
    const Many = @Vector(n, f32);
    const one: Many = @splat(1);
    const zero: Many = @splat(0);
    const share = shareOf(n, part.curve, tips, planes, at, outside);
    const is_known = isKnown(n, value, outside, inside);
    if (!@reduce(.Or, is_known)) return .{ value, share };
    const normal = normalOf(n, around);
    var sum = zero;
    var first: usize = 0;
    while (first < tips.len) : (first += part.sides) {
        // What the tip of each side does.
        var own: [2]Many = @splat(zero);
        for (own[0..part.sides], tips[first..][0..part.sides], planes[first..][0..part.sides]) |*to, *tip, found| {
            const plane = found orelse continue;
            const amount: Many = @splat(tip.amount);
            const foot = footOf(n, tip, at, value, &normal);
            const up = splat(n, plane.up);
            const over = dot(n, foot, up) - @as(Many, @splat(plane.height / tip.radius));
            const wanted = one - std.math.sign(amount) * over / @as(Many, @splat(LIMIT));
            const level = lesser(n, greater(n, wanted, zero), @splat(2));
            to.* = amount * level * part.curve.at(n, dot(n, foot, foot)) * turned(n, dot(n, normal, up));
        }
        const shares = curves.sharesOf(n, own, tips[first].as_one);
        sum += own[0] * shares[0] + own[1] * shares[1];
    }
    const most: Many = @splat(MOST);
    const next = value - lesser(n, greater(n, @select(f32, is_known, sum, zero), -most), most);
    return .{ lesser(n, greater(n, next, @splat(inside)), @splat(outside)), share };
}

/// Returns the values of n voxels after a pass, for `smooth.passes`. Next to the surface
/// a pass only scales values that differ too much from their neighbors, which happens
/// where two surfaces have met. The other values there have moved with the surface. To
/// scale them too would wear off small detail with each call. Further out the pass is
/// that of `move.step`.
pub fn step(comptime n: comptime_int, value: @Vector(n, f32), around: *const [3][2]@Vector(n, f32), share: @Vector(n, f32), outside: f32, inside: f32) @Vector(n, f32) {
    const Many = @Vector(n, f32);
    var rise: Many = @splat(STEEPEST);
    for (around) |pair| for (pair) |other| {
        rise = greater(n, rise, @abs(other - value));
    };
    const near = value + (value * @as(Many, @splat(STEEPEST)) / rise - value) * share;
    return @select(f32, smooth.isNear(n, value, around), near, move.step(n, value, around, share, outside, inside));
}

/// Applies a part to the work of an area. `brush` is this file or flatten.zig. Its
/// `planesOf` finds the surface around the tips of a round, and its `moved` returns the
/// new values. Start each call of a stroke with nulls in `facing`, and pass the same
/// `facing` for all parts of the call.
pub fn apply(comptime brush: type, area: *Area, jobs: Jobs, part: *const Part, facing: *[2]?[3]f32, outside: f32, inside: f32) void {
    for (0..part.count) |i| {
        const tips = part.round(i);
        const planes = brush.planesOf(tips, part.sides, facing, Surface{ .area = area, .jobs = jobs, .outside = outside, .inside = inside });
        jobs.each(area.work.items.len, Area.PART, Round(brush){ .area = area, .part = part, .tips = tips, .planes = planes[0..tips.len], .outside = outside, .inside = inside });
        std.mem.swap(std.ArrayList(Block), &area.values, &area.next);
        smooth.passes(area, jobs, step, outside, inside, 1);
    }
}

/// The voxels of an area, as `planesOf` and `melt.FacingDab.of` read them.
pub const Surface = struct {
    area: *const Area,
    jobs: Jobs,
    outside: f32,
    inside: f32,

    /// Calls `measure.add` for the voxels up to `reach` from the middle of a tip, and
    /// returns the sums. `measure.add` also gets the other voxels of the same leaves, and
    /// has to leave them out. `Total` can hold nothing but `i64` values, with 0 as their
    /// default.
    pub fn total(self: Surface, comptime Total: type, tip: *const Tip, reach: f32, measure: anytype) Total {
        var sums: Total = .{};
        self.jobs.each(self.area.work.items.len, Area.PART, Adder(Total, @TypeOf(measure)){ .surface = self, .tip = tip, .reach = reach, .measure = measure, .sums = &sums });
        return sums;
    }
};

/// A job that adds up the voxels of some leaves, for `Surface.total`.
fn Adder(comptime Total: type, comptime MeasureType: type) type {
    return struct {
        surface: Surface,
        tip: *const Tip,
        reach: f32,
        measure: MeasureType,
        sums: *Total,

        pub fn run(self: @This(), _: usize, first: usize, end: usize) void {
            const area = self.surface.area;
            const sides: Area.Sides = .{ @splat(self.surface.outside), @splat(self.surface.inside) };
            var wide: Area.Wide = undefined;
            var sums: Total = .{};
            for (area.work.items[first..end]) |block| {
                const place = &area.leaves.items[block];
                if (!isNear(place.leaf, self.tip.center, self.reach + 1)) continue;
                area.widen(area.values.items, block, &sides, &wide);
                for (0..64) |row| {
                    const at = Area.rowOf(row);
                    const under: Under = .{ .area = area, .around = &place.around, .row = row, .outside = self.surface.outside, .inside = self.surface.inside };
                    self.measure.add(8, &sums, self.tip, Area.placesOf(place.leaf, @splat(0), row), wide[at..][0..8].*, &Area.neighbors(&wide, at), under);
                }
            }
            // Other jobs add to the sums at the same time. The build for wasm has no
            // atomics of this size, but it has no threads and so no other jobs.
            const Whole = [@divExact(@sizeOf(Total), @sizeOf(i64))]i64;
            for (@as(*Whole, @ptrCast(self.sums)), @as(*const Whole, @ptrCast(&sums))) |*to, v| {
                if (builtin.single_threaded) to.* += v else _ = @atomicRmw(i64, to, .Add, v, .monotonic);
            }
        }
    };
}

/// Returns whether a leaf may have voxels up to `reach` from a point.
pub fn isNear(leaf: [3]i32, point: [3]f32, reach: f32) bool {
    var away: f32 = 0;
    for (leaf, point) |v, p| away += (@as(f32, @floatFromInt(v)) + 3.5 - p) * (@as(f32, @floatFromInt(v)) + 3.5 - p);
    const most = reach + 3.5 * @sqrt(3.0) + 0.1;
    return away < most * most;
}

/// The values around a row of eight voxels. flatten.zig measures with them how thick the
/// solid is there.
const Under = struct {
    area: *const Area,
    /// The `Area.Place.around` of the leaf.
    around: *const [27]u32,
    /// The index of the row in the leaf.
    row: usize,
    outside: f32,
    inside: f32,

    /// Returns where the voxels of the row are, from the first voxel of their leaf.
    pub fn places(self: Under) [3]Eight {
        return Area.placesOf(@splat(0), @splat(0), self.row);
    }

    /// Returns the values of eight voxels. `at` counts the voxels as `melt.nearestTo`
    /// does.
    pub fn valuesAt(self: Under, at: [3]@Vector(8, u32)) Eight {
        return melt.Melt.valuesAt(self.area, self.around, at, self.outside, self.inside);
    }
};

/// A job that writes the values after a round to `area.next`, and how much a pass does at
/// each voxel to `area.rest`.
fn Round(comptime brush: type) type {
    return struct {
        area: *Area,
        part: *const Part,
        tips: []const Tip,
        planes: []const ?brush.Plane,
        outside: f32,
        inside: f32,

        pub fn run(self: @This(), _: usize, first: usize, end: usize) void {
            const sides: Area.Sides = .{ @splat(self.outside), @splat(self.inside) };
            var wide: Area.Wide = undefined;
            for (self.area.work.items[first..end]) |block| {
                const place = &self.area.leaves.items[block];
                const next = &self.area.next.items[block];
                const rest = &self.area.rest.items[block];
                const is_near = for (self.tips) |*tip| {
                    if (isNear(place.leaf, tip.center, tip.radius + self.outside)) break true;
                } else false;
                if (!is_near) {
                    next.* = self.area.values.items[block];
                    rest.* = @splat(0);
                    continue;
                }
                self.area.widen(self.area.values.items, block, &sides, &wide);
                for (0..64) |row| {
                    const at = Area.rowOf(row);
                    const under: Under = .{ .area = self.area, .around = &place.around, .row = row, .outside = self.outside, .inside = self.inside };
                    next[row * 8 ..][0..8].*, rest[row * 8 ..][0..8].* = brush.moved(8, self.part, self.tips, self.planes, Area.placesOf(place.leaf, @splat(0), row), wide[at..][0..8].*, &Area.neighbors(&wide, at), under, self.outside, self.inside);
                }
            }
        }
    };
}

const Model = @import("model.zig").Model;

/// A wall with its front at z = 0. The strokes on it go along x.
const Wall = struct {
    model: Model,

    const RADIUS = 16;

    fn init(thickness: f32) !Wall {
        var self: Wall = .{ .model = try .create(testing.allocator, .u16, 3) };
        errdefer self.model.deinit();
        try self.model.combineShape(&.box(.{ 0, 0, -thickness / 2 }, .{ 60, 40, thickness / 2 }, 0), @splat(0), .@"union", 0);
        return self;
    }

    fn deinit(self: *Wall) void {
        self.model.deinit();
    }

    /// Taps the middle of the front.
    fn tap(self: *Wall, strength: f32, radius: f32) !void {
        const at = [3]f32{ 0, 0, try self.heightAt(0, 0) };
        try self.model.stroke(.{ .kind = .clay, .strength = strength }, &.{.{ .from = at, .to = at, .radius = radius }});
        self.model.endStroke();
    }

    /// Makes a stroke with a number of dabs, and one call for each. Each dab ends on the
    /// surface that the dabs before it have left.
    fn stroke(self: *Wall, strength: f32, dabs: usize) !void {
        var from: ?[3]f32 = null;
        for (0..dabs + 1) |i| {
            const x = -40 + 80 * @as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(dabs));
            const to = [3]f32{ x, 0, try self.heightAt(x, 0) };
            if (from) |a| try self.model.stroke(.{ .kind = .clay, .strength = strength }, &.{.{ .from = a, .to = to, .radius = RADIUS }});
            from = to;
        }
        self.model.endStroke();
    }

    fn heightAt(self: *const Wall, x: f32, y: f32) !f32 {
        return 100 - (try self.model.trace(.{ x, y, 100 }, .{ 0, 0, -1 }, 1000, .now)).?.distance;
    }

    fn backAt(self: *const Wall, x: f32, y: f32) !f32 {
        return (try self.model.trace(.{ x, y, -200 }, .{ 0, 0, 1 }, 1000, .now)).?.distance - 200;
    }
};

test "a stroke is as high as it is strong, and fades to its sides" {
    var wall: Wall = try .init(20);
    defer wall.deinit();
    try wall.stroke(1, 20);
    const height = try wall.heightAt(0, 0);
    try testing.expectApproxEqAbs(RISE * Wall.RADIUS, height, 0.4);
    var last = height;
    for ([_]f32{ 6, 9, 12, 15 }) |y| {
        const next = try wall.heightAt(0, y);
        try testing.expect(next < last and last - next < 0.6 * height);
        try testing.expectApproxEqAbs(next, try wall.heightAt(0, -y), 0.1);
        last = next;
    }
    try testing.expectApproxEqAbs(0, try wall.heightAt(0, Wall.RADIUS + 1), 0.01);
}

test "two sides that go the same way lay one layer, and two that cross lay two" {
    // The way of the first side, and the most layers that both sides lay at one place.
    // The second side mirrors the way in the plane x = 0.
    const Way = struct { from: [2]f32, to: [2]f32, layers: f32 = 1 };
    const apart = struct {
        fn at(x: f32) Way {
            return .{ .from = .{ x, -32 }, .to = .{ x, 32 } };
        }
    }.at;
    // These go along the plane, across it, up to it, and away from it. Those that go
    // across have two layers, as each side passes where the other one was.
    for ([_]Way{
        apart(0),
        apart(2),
        apart(5),
        apart(8),
        apart(11),
        .{ .from = .{ -36, 0 }, .to = .{ 36, 0 }, .layers = 2 },
        .{ .from = .{ -36, 4 }, .to = .{ 36, -4 }, .layers = 2 },
        .{ .from = .{ -34, -12 }, .to = .{ 34, 12 }, .layers = 2 },
        .{ .from = .{ -25, -25 }, .to = .{ 25, 25 }, .layers = 2 },
        .{ .from = .{ -36, 0 }, .to = .{ 0, 0 } },
        .{ .from = .{ 0, 0 }, .to = .{ 34, 12 } },
    }) |way| {
        var walls: [2]Wall = .{ try .init(20), try .init(20) };
        defer for (&walls) |*wall| wall.deinit();
        const dabs = 24;
        for (&walls, [_]bool{ false, true }) |*wall, pairs| {
            var last: ?[3]f32 = null;
            for (0..dabs + 1) |i| {
                const part = @as(f32, @floatFromInt(i)) / dabs;
                var to: [3]f32 = .{ way.from[0] + (way.to[0] - way.from[0]) * part, way.from[1] + (way.to[1] - way.from[1]) * part, undefined };
                to[2] = try wall.heightAt(to[0], to[1]);
                if (last) |from| {
                    var pair: [2]Dab = @splat(.{ .from = from, .to = to, .radius = Wall.RADIUS });
                    pair[1].from[0] = -from[0];
                    pair[1].to[0] = -to[0];
                    try wall.model.stroke(.{ .kind = .clay, .strength = 0.5, .pairs = pairs }, pair[0..if (pairs) 2 else 1]);
                }
                last = to;
            }
            wall.model.endStroke();
        }
        const one, const both = .{ &walls[0], &walls[1] };
        var most: f32 = 0;
        var off: f32 = 0;
        var bend: f32 = 0;
        for (0..31) |a| for (0..51) |b| {
            const x = @as(f32, @floatFromInt(a));
            const y = @as(f32, @floatFromInt(b)) - 25;
            const height = try both.heightAt(x, y);
            try testing.expectEqual(height, try both.heightAt(-x, y));
            most = @max(most, height);
            // Nowhere is there much less than one side alone would leave.
            off = @max(off, @max(try one.heightAt(x, y), try one.heightAt(-x, y)) - height);
            bend = @max(bend, @abs(try both.heightAt(x - 1, y) + try both.heightAt(x + 1, y) - 2 * height));
        };
        const layer = 0.5 * RISE * Wall.RADIUS;
        try testing.expect(most < 1.1 * way.layers * layer);
        try testing.expect(off < 0.15 * layer);
        // There is no crease between the sides, and no notch where they cross.
        try testing.expect(bend < 0.25);
    }
}

test "strokes at an angle across the plane between two sides leave no marks" {
    // Two strokes over each other with many dabs. The hand presses more and less.
    for ([_]f32{ 0.12, 0.5 }) |slope| for ([_]f32{ 1, -1 }) |sign| {
        var bends: [2]f32 = @splat(0);
        for (&bends, [_]bool{ false, true }) |*bend, pairs| {
            var wall: Wall = try .init(40);
            defer wall.deinit();
            for (0..2) |_| {
                var last: ?[3]f32 = null;
                for (0..49) |i| {
                    const x = @as(f32, @floatFromInt(i)) * 1.5 - 36;
                    const to = [3]f32{ x, x * slope, try wall.heightAt(x, x * slope) };
                    if (last) |from| {
                        var pair: [2]Dab = @splat(.{ .from = from, .to = to, .radius = Wall.RADIUS });
                        pair[1].from[0] = -from[0];
                        pair[1].to[0] = -to[0];
                        const strength = sign * (0.4 + 0.2 * @sin(@as(f32, @floatFromInt(i)) * 0.8));
                        try wall.model.stroke(.{ .kind = .clay, .strength = strength, .pairs = pairs }, pair[0..if (pairs) 2 else 1]);
                    }
                    last = to;
                }
                wall.model.endStroke();
            }
            for (0..41) |a| for (0..9) |b| {
                const x = @as(f32, @floatFromInt(a)) - 20;
                const y = x * slope + @as(f32, @floatFromInt(b)) - 4;
                const height = try wall.heightAt(x, y);
                bend.* = @max(bend.*, @abs(try wall.heightAt(x - 1, y) + try wall.heightAt(x + 1, y) - 2 * height));
                bend.* = @max(bend.*, @abs(try wall.heightAt(x, y - 1) + try wall.heightAt(x, y + 1) - 2 * height));
            };
        }
        // With two sides there are two layers near the plane, so the surface bends more.
        try testing.expect(bends[0] < 0.05 and bends[1] < 0.2);
    };
}

test "a brush acts at one place in a quarter of its radius, however many dabs that is" {
    var dabs: [2 * 100]Dab = undefined;
    for (&dabs, 0..) |*dab, i| {
        const x: f32 = @floatFromInt(i / 2);
        dab.* = .{ .from = .{ x, 0, 0 }, .to = .{ x + 1, 0, 0 }, .radius = 100 };
        // The second side has no dabs in the first half of the stroke.
        if (i % 2 == 1) dab.* = if (i < 100) .{ .from = @splat(0), .to = @splat(0), .radius = 0 } else .{ .from = .{ -x, 0, 0 }, .to = .{ -x - 1, 0, 0 }, .radius = 100 };
    }
    var parts = partsOf(&dabs, 2, .wide, 0.05, 3, @splat(null));
    var count: usize = 0;
    var sums: [2]f32 = @splat(0);
    while (parts.next()) |*part| for (part.tips[0..part.places().len], 0..) |*tip, i| {
        count += 1;
        sums[i % 2] += tip.amount;
    };
    try testing.expectEqual(2 * 4, count);
    // The whole length of the stroke counts, also that of dabs that share a place.
    try testing.expectApproxEqAbs(0.05 * RISE * 100 / Curve.wide.area(), sums[0], 1e-4);
    try testing.expectApproxEqAbs(sums[0] / 2, sums[1], 1e-4);
    for (parts.last, [2]f32{ 1, -1 }) |last, sign| {
        try testing.expectEqual([3]f32{ sign * 100, 0, 0 }, last.?.at);
        // The first side has gone half a radius further, so its mean is closer to 1.
        try testing.expectApproxEqAbs(sign * (1 - @exp(-@as(f32, if (sign > 0) 1 else 0.5) / STEADY)), last.?.direction[0], 1e-4);
    }
    // The direction of an earlier stroke doesn't count for one that starts somewhere
    // else.
    var again = partsOf(&dabs, 2, .wide, 0.05, 3, .{ .{ .at = @splat(9), .direction = .{ 0, 1, 0 } }, null });
    while (again.next()) |_| {}
    try testing.expectEqual(parts.last, again.last);
}

test "each face of something thin between two sides gets a whole layer" {
    var heights: [2][3]f32 = undefined;
    for (&heights, [_]bool{ false, true }) |*height, pairs| {
        // A wall that stands along the plane between the sides.
        var model: Model = try .create(testing.allocator, .u16, 3);
        defer model.deinit();
        try model.combineShape(&.box(@splat(0), .{ 4, 60, 40 }, 0), @splat(0), .@"union", 0);
        const faceAt = struct {
            fn at(of: *const Model, y: f32, z: f32) !f32 {
                return 100 - (try of.trace(.{ 100, y, z }, .{ -1, 0, 0 }, 1000, .now)).?.distance;
            }
        }.at;
        var last: ?[3]f32 = null;
        for (0..21) |i| {
            const y = @as(f32, @floatFromInt(i)) * 4 - 40;
            const to = [3]f32{ try faceAt(&model, y, 0), y, 0 };
            if (last) |from| {
                const dab: Dab = .{ .from = from, .to = to, .radius = 16 };
                const other: Dab = .{ .from = .{ -from[0], from[1], from[2] }, .to = .{ -to[0], to[1], to[2] }, .radius = 16 };
                try model.stroke(.{ .kind = .clay, .strength = 0.5, .pairs = pairs }, if (pairs) &.{ dab, other } else &.{dab});
            }
            last = to;
        }
        for (height, [_]f32{ 0, 5, 11 }) |*to, z| to.* = try faceAt(&model, 0, z) - 4;
    }
    try testing.expect(heights[0][0] > 2);
    for (heights[0], heights[1]) |one, both| try testing.expectApproxEqAbs(one, both, 0.05);
}

test "two sides that cross move the surface as evenly as two strokes" {
    // Long dabs or full strength, so that each round moves the surface as far as it can.
    // `groove` is the radius of a groove along the stroke.
    const Case = struct { groove: f32, reach: f32, dabs: usize, strength: f32, other_radius: f32 = Wall.RADIUS };
    for ([_]Case{
        .{ .groove = 0, .reach = 30, .dabs = 20, .strength = 1 },
        .{ .groove = 5, .reach = 30, .dabs = 20, .strength = 1 },
        .{ .groove = 5, .reach = 40, .dabs = 1, .strength = 0.4 },
        .{ .groove = 3, .reach = 40, .dabs = 1, .strength = 0.4 },
        .{ .groove = 0, .reach = 30, .dabs = 1, .strength = 0.4, .other_radius = 64 },
    }) |case| {
        var wall: Wall = try .init(40);
        defer wall.deinit();
        if (case.groove > 0) try wall.model.combineShape(&.capsule(.{ -70, 0, 0 }, .{ 70, 0, 0 }, case.groove), @splat(0), .subtract, 0);
        var last: ?[3]f32 = null;
        for (0..case.dabs + 1) |i| {
            const x = case.reach * (2 * @as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(case.dabs)) - 1);
            const to = [3]f32{ x, 0, if (case.dabs > 1) try wall.heightAt(x, 0) else 0 };
            if (last) |from| {
                var pair: [2]Dab = @splat(.{ .from = from, .to = to, .radius = Wall.RADIUS });
                pair[1].from[0] = -from[0];
                pair[1].to[0] = -to[0];
                pair[1].radius = case.other_radius;
                try wall.model.stroke(.{ .kind = .clay, .strength = case.strength, .pairs = true }, &pair);
            }
            last = to;
        }
        for (0..25) |i| {
            const x: f32 = @floatFromInt(i);
            const bend = try wall.heightAt(x - 1, 0) + try wall.heightAt(x + 1, 0) - 2 * try wall.heightAt(x, 0);
            try testing.expect(@abs(bend) < 0.12);
        }
    }
}

test "two sides lay one layer also if the hand trembles" {
    // The pen goes along the plane between the sides, rubs back and forth over a short
    // way, or is held still. In each case it is up to a voxel off the plane.
    for ([_]enum { along, rub, still }{ .along, .rub, .still }) |hand| {
        var walls: [2]Wall = .{ try .init(20), try .init(20) };
        defer for (&walls) |*wall| wall.deinit();
        for (&walls, 1..) |*wall, sides| {
            var prng: std.Random.DefaultPrng = .init(7);
            const random = prng.random();
            var last: ?[3]f32 = null;
            for (0..50) |i| {
                const x = random.float(f32) * 2 - 1;
                const y: f32 = switch (hand) {
                    .along => @as(f32, @floatFromInt(i)) - 25,
                    .rub => @abs(@as(f32, @floatFromInt(i % 8)) - 4) - 2,
                    .still => random.float(f32) * 2 - 1,
                };
                const to = [3]f32{ x, y, try wall.heightAt(x, y) };
                if (last) |from| {
                    const pair = [2]Dab{ .{ .from = from, .to = to, .radius = Wall.RADIUS }, .{ .from = .{ -from[0], from[1], from[2] }, .to = .{ -x, y, to[2] }, .radius = Wall.RADIUS } };
                    try wall.model.stroke(.{ .kind = .clay, .strength = 0.25, .pairs = sides == 2 }, pair[0..sides]);
                }
                last = to;
            }
        }
        const one = try walls[0].heightAt(0, 0);
        try testing.expectApproxEqAbs(one, try walls[1].heightAt(0, 0), 0.1 * one);
    }
}

test "at a corner between two sides the number of dabs makes little difference" {
    // Straight to the plane between the sides, and then along it.
    const corner = [3][2]f32{ .{ -32, 0 }, .{ 0, 0 }, .{ 0, 32 } };
    var walls: [2]Wall = .{ try .init(20), try .init(20) };
    defer for (&walls) |*wall| wall.deinit();
    for (&walls, [_]usize{ 1, 32 }) |*wall, dabs| {
        for (corner[0..2], corner[1..3]) |a, b| for (0..dabs) |i| {
            var pair: [2]Dab = @splat(.{ .from = @splat(0), .to = @splat(0), .radius = Wall.RADIUS });
            for (0..2) |axis| {
                pair[0].from[axis] = a[axis] + (b[axis] - a[axis]) * @as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(dabs));
                pair[0].to[axis] = a[axis] + (b[axis] - a[axis]) * @as(f32, @floatFromInt(i + 1)) / @as(f32, @floatFromInt(dabs));
            }
            pair[1] = .{ .from = .{ -pair[0].from[0], pair[0].from[1], 0 }, .to = .{ -pair[0].to[0], pair[0].to[1], 0 }, .radius = Wall.RADIUS };
            try wall.model.stroke(.{ .kind = .clay, .strength = 0.3, .pairs = true }, &pair);
        };
    }
    for (0..11) |a| for (0..13) |b| {
        const x = 2 * @as(f32, @floatFromInt(a));
        const y = 4 * @as(f32, @floatFromInt(b)) - 16;
        try testing.expectApproxEqAbs(try walls[0].heightAt(x, y), try walls[1].heightAt(x, y), 0.1);
    };
}

test "a tap on two sides is as high as one" {
    for ([_]f32{ 0, 2, 5 }) |x| {
        var walls: [2]Wall = .{ try .init(20), try .init(20) };
        defer for (&walls) |*wall| wall.deinit();
        const pair = [2]Dab{ .{ .from = .{ x, 0, 0 }, .to = .{ x, 0, 0 }, .radius = Wall.RADIUS }, .{ .from = .{ -x, 0, 0 }, .to = .{ -x, 0, 0 }, .radius = Wall.RADIUS } };
        try walls[0].model.stroke(.{ .kind = .clay, .strength = 0.5 }, pair[0..1]);
        try walls[1].model.stroke(.{ .kind = .clay, .strength = 0.5, .pairs = true }, &pair);
        const one = try walls[0].heightAt(x, 0);
        try testing.expectApproxEqAbs(one, try walls[1].heightAt(x, 0), 0.1 * one);
    }
}

test "a curve changes how wide a stroke is, and not how high" {
    for ([_]f32{ 1, -1 }) |sign| {
        var last: f32 = 0;
        var tap: ?f32 = null;
        for ([_]?[2]f32{ .{ 0, 0 }, .{ 0.5, 1.0 / 6.0 }, null, .{ 1, 1 } }) |points| {
            var wall: Wall = try .init(40);
            defer wall.deinit();
            var from: ?[3]f32 = null;
            for (0..21) |i| {
                const x = @as(f32, @floatFromInt(i)) * 4 - 40;
                const to = [3]f32{ x, 0, try wall.heightAt(x, 0) };
                if (from) |a| try wall.model.stroke(.{ .kind = .clay, .strength = sign, .curve = points }, &.{.{ .from = a, .to = to, .radius = Wall.RADIUS }});
                from = to;
            }
            const height = sign * try wall.heightAt(0, 0);
            try testing.expectApproxEqAbs(RISE * Wall.RADIUS, height, 0.15 * RISE * Wall.RADIUS);
            var half: f32 = 0;
            while (sign * try wall.heightAt(0, half) > height / 2) half += 0.1;
            try testing.expect(half > last + 0.3);
            last = half;
            var level: Wall = try .init(40);
            defer level.deinit();
            try level.model.stroke(.{ .kind = .clay, .strength = sign, .curve = points }, &.{.{ .from = @splat(0), .to = @splat(0), .radius = Wall.RADIUS }});
            tap = tap orelse try level.heightAt(0, 0);
            try testing.expectApproxEqAbs(tap.?, try level.heightAt(0, 0), 0.2 * @abs(tap.?));
        }
    }
}

test "the number of dabs makes little difference" {
    var heights: [3]f32 = undefined;
    for (&heights, [_]usize{ 8, 40, 160 }) |*height, dabs| {
        var wall: Wall = try .init(20);
        defer wall.deinit();
        try wall.stroke(0.5, dabs);
        height.* = try wall.heightAt(0, 0);
    }
    for (heights) |height| try testing.expectApproxEqAbs(heights[1], height, 0.05 * heights[1]);
}

test "strokes over each other build up, and dig as much" {
    var wall: Wall = try .init(60);
    defer wall.deinit();
    var last: f32 = 0;
    for (0..4) |_| {
        try wall.stroke(0.5, 20);
        const height = try wall.heightAt(0, 0);
        try testing.expectApproxEqAbs(0.5 * RISE * Wall.RADIUS, height - last, 0.4);
        last = height;
    }
    var other: Wall = try .init(60);
    defer other.deinit();
    for (0..4) |_| try other.stroke(-0.5, 20);
    try testing.expectApproxEqAbs(-last, try other.heightAt(0, 0), 0.2);
}

test "the back of a thin wall stays where it is" {
    for ([_]f32{ 4, 6 }) |thickness| for ([_]f32{ 1, -0.5 }) |strength| {
        var wall: Wall = try .init(thickness);
        defer wall.deinit();
        const before = try wall.backAt(0, 0);
        try wall.stroke(strength, 20);
        try testing.expect(@abs(try wall.heightAt(0, 0)) > 2);
        for ([_]f32{ 0, 5, 10, 15 }) |y| try testing.expectApproxEqAbs(before, try wall.backAt(0, y), 0.05);
    };
}

test "a strong tap leaves what is behind something thin, or over it" {
    for ([_]f32{ 2, 3, 5 }) |thickness| for ([_]f32{ 16, 30, 60 }) |radius| {
        var wall: Wall = try .init(thickness);
        defer wall.deinit();
        const back = try wall.backAt(0, 0);
        try wall.tap(1, radius);
        try testing.expect(try wall.heightAt(0, 0) > 0.18 * radius);
        for ([_]f32{ 0, 5, 10, 15 }) |y| try testing.expectApproxEqAbs(back, try wall.backAt(0, y), 0.05);
    };
    // Now the brush digs. The bottom of another wall above the surface stays.
    var wall: Wall = try .init(30);
    defer wall.deinit();
    try wall.model.combineShape(&.box(.{ 0, 0, 13 }, .{ 60, 40, 10 }, 0), @splat(0), .@"union", 0);
    try wall.model.stroke(.{ .kind = .clay, .strength = -1 }, &.{.{ .from = @splat(0), .to = @splat(0), .radius = 30 }});
    const up = (try wall.model.trace(.{ 0, 0, 1 }, .{ 0, 0, 1 }, 1000, .now)).?.distance + 1;
    const down = (try wall.model.trace(.{ 0, 0, 1 }, .{ 0, 0, -1 }, 1000, .now)).?.distance - 1;
    try testing.expectApproxEqAbs(3, up, 0.05);
    try testing.expect(down > 4);
}

test "a pen that is held still adds nothing" {
    var wall: Wall = try .init(20);
    defer wall.deinit();
    var last: ?[3]f32 = null;
    var first: f32 = 0;
    for (0..30) |i| {
        const at = [3]f32{ 0, 0, try wall.heightAt(0, 0) };
        try wall.model.stroke(.{ .kind = .clay, .strength = 0.5 }, &.{.{ .from = last orelse at, .to = at, .radius = Wall.RADIUS }});
        last = at;
        if (i == 0) first = try wall.heightAt(0, 0);
    }
    try testing.expect(first > 1 and try wall.heightAt(0, 0) < 1.2 * first);
    // The next stroke starts with a tap again.
    wall.model.endStroke();
    const before = try wall.heightAt(0, 0);
    try wall.tap(0.5, Wall.RADIUS);
    try testing.expect(try wall.heightAt(0, 0) > before + 0.8 * first);
}

test "one long dab does as much as many short ones" {
    var heights: [2]f32 = undefined;
    for (&heights, [_]usize{ 1, 20 }) |*height, count| {
        var model: Model = try .create(testing.allocator, .u16, 3);
        defer model.deinit();
        try model.combineShape(&.box(.{ 0, 0, -10 }, .{ 320, 24, 10 }, 0), @splat(0), .@"union", 0);
        var dabs: [20]Dab = undefined;
        for (dabs[0..count], 0..) |*dab, i| {
            const way = 600 / @as(f32, @floatFromInt(count));
            const x = way * @as(f32, @floatFromInt(i)) - 300;
            dab.* = .{ .from = .{ x, 0, 0 }, .to = .{ x + way, 0, 0 }, .radius = 16 };
        }
        try model.stroke(.{ .kind = .clay }, dabs[0..count]);
        height.* = 100 - (try model.trace(.{ 40, 0, 100 }, .{ 0, 0, -1 }, 1000, .now)).?.distance;
    }
    try testing.expectApproxEqAbs(RISE * 16.0, heights[1], 0.5);
    try testing.expectApproxEqAbs(heights[1], heights[0], 0.1);
}

test "the paint comes along, however far the surface goes" {
    for ([_]f32{ 1, -1 }) |strength| {
        var wall: Wall = try .init(40);
        defer wall.deinit();
        try wall.model.combineShape(&.box(.{ 0, 0, -20 }, .{ 60, 40, 20 }, 0), .{ 200, 10, 10, 255 }, .@"union", 0);
        try wall.model.paintDabs(&.{.{ .from = @splat(0), .to = @splat(0), .radius = 100 }}, .{ 200, 10, 10, 255 });
        try wall.tap(strength, 60);
        try testing.expect(@abs(try wall.heightAt(0, 0)) > 11);
        var x: f32 = -58;
        while (x < 60) : (x += 4) {
            var y: f32 = -38;
            while (y < 40) : (y += 4) {
                const hit = (try wall.model.trace(.{ x, y, 100 }, .{ 0, 0, -1 }, 1000, .now)).?;
                try testing.expectEqual([4]u8{ 200, 10, 10, 255 }, wall.model.file.colorsOf(&wall.model.file.grids.items[0], hit.surface, 1)[0]);
            }
        }
    }
}

test "a gap closes without a hollow in it" {
    var wall: Wall = try .init(30);
    defer wall.deinit();
    // Another wall, 6 voxels above the front.
    try wall.model.combineShape(&.box(.{ 0, 0, 16 }, .{ 60, 40, 10 }, 0), @splat(0), .@"union", 0);
    var last: f32 = 0;
    for (0..8) |_| {
        const down = try wall.model.trace(.{ 0, 0, 5.9 }, .{ 0, 0, -1 }, 5.9, .now);
        const at = [3]f32{ 0, 0, if (down) |hit| 5.9 - hit.distance else last };
        last = at[2];
        try wall.model.stroke(.{ .kind = .clay }, &.{.{ .from = at, .to = at, .radius = Wall.RADIUS }});
        wall.model.endStroke();
    }
    var accessor: picovdb.Accessor = .init(&wall.model.file, &wall.model.file.grids.items[0]);
    for (0..12) |z| try testing.expect(accessor.getValue(.{ 0, 0, @as(i32, @intCast(z)) - 3 }) < 0);
}

test "a thin band has no holes after strong clay" {
    var model: Model = try .create(testing.allocator, .u16, 1.5);
    defer model.deinit();
    try model.combineShape(&.box(.{ 0, 0, -20 }, .{ 60, 40, 20 }, 0), @splat(0), .@"union", 0);
    for (0..10) |i| {
        const x = @as(f32, @floatFromInt(i)) * 6 - 30;
        try model.stroke(.{ .kind = .clay }, &.{.{ .from = .{ x, 0, 0 }, .to = .{ x + 6, 0, 0 }, .radius = 16 }});
    }
    var x: f32 = -50;
    while (x <= 50) : (x += 2.5) {
        var y: f32 = -30;
        while (y <= 30) : (y += 2.5) {
            const hit = (try model.trace(.{ x, y, 100 }, .{ 0, 0, -1 }, 1000, .now)).?;
            try testing.expect(hit.distance < 100.1);
        }
    }
}

test "a groove fills before the wall around it rises" {
    var wall: Wall = try .init(40);
    defer wall.deinit();
    const deep = 4;
    try wall.model.combineShape(&.capsule(.{ -60, 0, 0 }, .{ 60, 0, 0 }, deep), @splat(0), .subtract, 0);
    for (0..3) |_| try wall.stroke(0.5, 20);
    const middle = try wall.heightAt(0, 0);
    const beside = try wall.heightAt(0, deep + 1);
    try testing.expect(middle > 2 and beside - middle < 0.35 * deep);
}

test "small dabs wear off no detail but what they fill" {
    // Ripples, and a brush so large that they are all under its middle.
    var wall: Wall = try .init(40);
    defer wall.deinit();
    for (0..13) |i| {
        const x = @as(f32, @floatFromInt(i)) * 8 - 48;
        try wall.model.combineShape(&.capsule(.{ x, -40, -1 }, .{ x, 40, -1 }, 2.5), @splat(0), .@"union", 0);
    }
    const before = try wall.heightAt(0, 0) - try wall.heightAt(4, 0);
    try testing.expect(before > 1.2);
    // First the surface goes out, and then back in.
    for (0..40) |i| {
        const z = (try wall.heightAt(0, 0) + try wall.heightAt(4, 0)) / 2;
        try wall.model.stroke(.{ .kind = .clay, .strength = if (i < 20) 0.05 else -0.05 }, &.{.{ .from = .{ -2, 0, z }, .to = .{ 2, 0, z }, .radius = 100 }});
    }
    const after = try wall.heightAt(0, 0) - try wall.heightAt(4, 0);
    try testing.expectApproxEqAbs(before, after, 0.15 * before);
}

test "a brush of no strength changes nothing, and what it made are distances" {
    var wall: Wall = try .init(20);
    defer wall.deinit();
    try wall.stroke(1, 20);
    const steps = wall.model.steps.items.len;
    try wall.stroke(0, 20);
    try testing.expectEqual(steps, wall.model.steps.items.len);
    var accessor: picovdb.Accessor = .init(&wall.model.file, &wall.model.file.grids.items[0]);
    var worst: f32 = 0;
    for (0..40) |x| for (0..40) |y| for (0..20) |z| {
        const at = [3]i32{ @as(i32, @intCast(x)) - 20, @as(i32, @intCast(y)) - 20, @as(i32, @intCast(z)) - 8 };
        if (@abs(accessor.getValue(at)) > 1.5) continue;
        var squared: f32 = 0;
        for (0..3) |axis| {
            var above = at;
            var below = at;
            above[axis] += 1;
            below[axis] -= 1;
            const rise = (accessor.getValue(above) - accessor.getValue(below)) / 2;
            squared += rise * rise;
        }
        worst = @max(worst, @abs(@sqrt(squared) - 1));
    };
    try testing.expect(worst < 0.15);
}
