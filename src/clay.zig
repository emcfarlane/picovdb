//! Lays clay on a surface, or digs it off. Each tip of the brush moves the
//! surface a little along the way it faces on average there: most where it is
//! low, and not at all once it is high enough over the rest. So hollows fill
//! first, the top gets flat, and strokes over each other build up.
//!
//! Only distances near the surface are any good, so it moves by less than a voxel
//! at a time, in rounds of some tips, and the distances are made anew after each.
//! A few rounds next to each other are a part. The model looks for the surface
//! again before each part, and takes its paint along after it.

const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;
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
const Dab = @import("model.zig").Dab;

/// How high a stroke of full strength gets in its middle, of the radius.
const RISE = 0.3;
/// How high the surface may be over its mean around a tip, of the radius, before
/// it gets nothing more.
const LIMIT = 0.15;
/// How far around a tip that mean goes, of the radius.
const AROUND = 0.6;
/// How long a stroke is that does as much as a tap, of the radius.
const TAP = 1.0;
/// What a stroke does at a place that it goes over, of what it does in a way of the radius:
/// the area under `falloff`.
const PASSING = 2 * (1 - 2.0 / 5.0 + 1.0 / 9.0);
/// The way between two places where the brush acts, of the radius.
const SPACING = 0.25;
/// The most that a round moves the surface, in voxels.
const MOST = 1.4;
/// The rounds of a part.
const ROUNDS = 3;
/// How far the tips of a part are from its first one, of the radius.
const REACH = 2;
/// The most that a part moves the surface, in voxels.
pub const FURTHEST_IN_PART = MOST * ROUNDS;
/// How long a dab can be, of its radius.
pub const FURTHEST = 256;
/// A brush that would do more than this at a place does as much, in voxels.
const MOST_AT_PLACE = 64;
/// Values next to the surface that rise by more than this from one voxel to the
/// next are no distances.
const STEEPEST = 1.3;

/// The brush at one place.
pub const Tip = struct {
    center: [3]f32,
    radius: f32,
    /// How far it moves a level surface in its middle, in voxels. For `flatten` it is
    /// one that is far over its plane.
    amount: f32,
    /// The way the stroke goes, of length 1, or 0 if it stays where it is.
    way: [3]f32 = @splat(0),
    /// If it is next to the tip before it, on the same side of something thin.
    goes_on: bool,

    /// How far around it the surface tells which way it faces.
    fn nextTo(self: *const Tip) f32 {
        return self.radius * 0.5 + 8;
    }
};

/// Some rounds of tips. Those of a round act at the same time. With two sides every
/// tip is followed by the one on the other side.
pub const Part = struct {
    sides: usize,
    tips: [ROUNDS * TIPS]Tip = undefined,
    /// The tips again, for what needs to know where the brush was.
    dabs: [ROUNDS * TIPS]Dab = undefined,
    /// Where the rounds end.
    ends: [ROUNDS]usize = undefined,
    count: usize = 0,

    /// The most tips of a round on a side, and in all.
    const TIPS_OF_SIDE = 8;
    pub const TIPS = 2 * TIPS_OF_SIDE;

    pub fn round(self: *const Part, i: usize) []const Tip {
        return self.tips[if (i == 0) 0 else self.ends[i - 1]..self.ends[i]];
    }

    pub fn places(self: *const Part) []const Dab {
        return self.dabs[0..self.ends[self.count - 1]];
    }

    /// How far from its places the voxels are that it needs. A small tip finds out which way
    /// the surface faces by more of it than it moves.
    pub fn reach(self: *const Part, outside: f32) f32 {
        var most = outside;
        for (self.tips[0..self.places().len]) |*tip| most = @max(most, tip.nextTo() + 1 - tip.radius);
        return most;
    }
};

/// How far a brush moves the surface while it goes as far as its radius, or down if it
/// is less than nothing.
pub const Amount = struct {
    of_radius: f32,
    /// In voxels, for a brush that is so small that this is more.
    least: f32 = 0,

    fn over(self: Amount, way: f32, radius: f32) f32 {
        const far = self.of_radius * radius;
        return (if (@abs(far) > self.least) far else self.least) * way / radius;
    }
};

/// The parts of a call.
pub const Parts = struct {
    /// With two sides every dab is followed by the one on the other side, which has no radius
    /// if there is nothing.
    dabs: []const Dab,
    sides: usize,
    amount: Amount,
    /// The most that the tips of a round do together.
    most: f32,
    /// Where the brush was on each side before these dabs, if the stroke has begun. If it
    /// is still there it does nothing.
    last: [2]?[3]f32,
    leg: ?Leg = null,

    /// Where the brush goes on each side: along a dab, or some that are short.
    const Leg = struct {
        dabs: [2]Dab,
        /// How far it goes, or that a tap does as much as. 0 for a side that does nothing.
        ways: [2]f32 = @splat(0),
        /// If it was there before.
        goes_on: [2]bool = @splat(false),
        /// How many places it acts at, how often at each, and how much it does each time. The
        /// sides go in step, however long their ways are.
        places: usize = 0,
        at_place: usize = 0,
        amounts: [2]f32 = @splat(0),
        /// The next of all those times.
        tip: usize = 0,

        /// Goes on along the next dabs. Returns false if that needs another place: a brush acts
        /// at one in a quarter of its radius, however many dabs that is.
        fn join(self: *Leg, dabs: []const Dab) bool {
            var ways = self.ways;
            for (self.dabs[0..dabs.len], self.goes_on[0..dabs.len], dabs, ways[0..dabs.len]) |*own, goes_on, *dab, *way| {
                if (own.radius != dab.radius) return false;
                if (dab.radius == 0) continue;
                way.* += move.lengthOf(dab);
                if (way.* > dab.radius * SPACING or !std.meta.eql(own.to, dab.from)) return false;
                // A tap that is no part of the stroke so far.
                if (way.* == 0 and !goes_on) return false;
            }
            self.ways = ways;
            for (self.dabs[0..dabs.len], dabs) |*own, *dab| own.to = dab.to;
            return true;
        }
    };

    pub fn next(self: *Parts) ?Part {
        var part: Part = .{ .sides = self.sides };
        var count: usize = 0;
        for (&part.ends) |*end| {
            const first = count;
            var sum: f32 = 0;
            while (count - first < self.sides * Part.TIPS_OF_SIDE) {
                if (self.leg == null) self.leg = self.nextLeg() orelse break;
                const leg = &self.leg.?;
                const along = (@as(f32, @floatFromInt(leg.tip / leg.at_place)) + 0.5) / @as(f32, @floatFromInt(leg.places));
                // Both sides together do no more than one.
                var most: f32 = 0;
                var is_far = false;
                for (0..self.sides) |side| {
                    const tip = &part.tips[count + side];
                    // A side with nothing goes with the other one, and does nothing.
                    const dab = &leg.dabs[if (leg.dabs[side].radius > 0) side else 1 - side];
                    tip.* = .{ .center = undefined, .radius = dab.radius, .amount = leg.amounts[side], .goes_on = leg.tip > 0 or leg.goes_on[side] };
                    const length = move.lengthOf(dab);
                    for (&tip.center, &tip.way, dab.from, dab.to) |*to, *way, a, b| {
                        to.* = a + (b - a) * along;
                        if (length > 0) way.* = (b - a) / length;
                    }
                    part.dabs[count + side] = .{ .from = tip.center, .to = tip.center, .radius = tip.radius };
                    most = @max(most, @abs(tip.amount));
                    const start = &part.tips[side];
                    is_far = is_far or move.lengthOf(&.{ .from = start.center, .to = tip.center, .radius = 0 }) > REACH * start.radius;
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

    /// The next way on which the brush does something.
    fn nextLeg(self: *Parts) ?Leg {
        while (self.dabs.len > 0) {
            var leg: Leg = .{ .dabs = undefined };
            for (self.dabs[0..self.sides], 0..) |*dab, side| {
                leg.dabs[side] = dab.*;
                if (dab.radius == 0) continue;
                leg.goes_on[side] = if (self.last[side]) |last| std.meta.eql(last, dab.from) else false;
                const length = move.lengthOf(dab);
                leg.ways[side] = if (length > 0) length else if (leg.goes_on[side]) 0 else dab.radius * TAP;
            }
            self.dabs = self.dabs[self.sides..];
            while (self.dabs.len > 0 and leg.join(self.dabs[0..self.sides])) self.dabs = self.dabs[self.sides..];
            // A side that has no more dabs is over.
            self.last = @splat(null);
            for (self.last[0..self.sides], leg.dabs[0..self.sides]) |*last, *dab| {
                if (dab.radius > 0) last.* = dab.to;
            }
            var places: f32 = 0;
            for (leg.dabs[0..self.sides], leg.ways[0..self.sides]) |*dab, way| {
                if (way > 0) places = @max(places, @ceil(move.lengthOf(dab) / (dab.radius * SPACING)), 1);
            }
            if (places == 0 or self.amount.of_radius == 0) continue;
            var most: f32 = 0;
            for (leg.dabs[0..self.sides], leg.ways[0..self.sides], leg.amounts[0..self.sides]) |*dab, way, *amount| {
                if (way == 0) continue;
                amount.* = std.math.clamp(self.amount.over(way, dab.radius) / places / PASSING, -MOST_AT_PLACE, MOST_AT_PLACE);
                most = @max(most, @abs(amount.*));
            }
            const at_place = @max(@ceil(most / self.most), 1);
            for (&leg.amounts) |*amount| amount.* /= at_place;
            leg.places = @intFromFloat(places);
            leg.at_place = @intFromFloat(at_place);
            return leg;
        }
        return null;
    }
};

/// The parts of a clay brush.
pub fn partsOf(dabs: []const Dab, sides: usize, strength: f32, outside: f32, last: [2]?[3]f32) Parts {
    // In a hollow a tip does twice as much as on a level surface.
    return .{ .dabs = dabs, .sides = sides, .amount = .{ .of_radius = strength * RISE }, .most = mostOf(outside) / 2, .last = last };
}

/// The most that a round may move the surface, in voxels. Those next to it need a distance
/// after that too, so with a thin band it is less.
pub fn mostOf(outside: f32) f32 {
    return @min(MOST, @max(outside - 1, 0.2));
}

/// How much a tip does at a distance from its middle, of which the square is
/// given in radii: all at first, and less and less towards the end.
pub fn falloff(comptime n: comptime_int, squared: @Vector(n, f32)) @Vector(n, f32) {
    const one: @Vector(n, f32) = @splat(1);
    const rest = greater(n, one - squared * squared, @splat(0));
    return rest * rest;
}

/// The surface around a tip: its mean height over the middle of the tip along
/// `up`, which is the way that it faces.
pub const Plane = struct { up: [3]f32, height: f32 };

/// Sums over voxels at the surface. They are whole numbers, so that it makes no
/// difference in which order the voxels come.
pub const Sums = struct {
    weight: i64 = 0,
    point: [3]i64 = @splat(0),
    normal: [3]i64 = @splat(0),

    /// What a voxel can weigh at most.
    pub const ONE = 1 << 24;

    fn add(self: *Sums, comptime n: comptime_int, weight: @Vector(n, f32), foot: *const [3]@Vector(n, f32), normal: *const [3]@Vector(n, f32)) void {
        self.weight += sumOf(n, weight);
        for (&self.point, foot) |*to, v| to.* += sumOf(n, weight * v);
        for (&self.normal, normal) |*to, v| to.* += sumOf(n, weight * v);
    }

    /// Of numbers up to 1.
    pub fn sumOf(comptime n: comptime_int, values: @Vector(n, f32)) i64 {
        const whole: @Vector(n, i32) = @intFromFloat(values * @as(@Vector(n, f32), @splat(ONE)));
        return @reduce(.Add, @as(@Vector(n, i64), whole));
    }

    /// The way that the normals go on average, or null if there are none.
    pub fn direction(self: *const Sums) ?[3]f32 {
        var sum: [3]f64 = undefined;
        var squared: f64 = 0;
        for (&sum, self.normal) |*to, v| {
            to.* = @floatFromInt(v);
            squared += to.* * to.*;
        }
        // Next to nothing is no direction.
        if (squared < 1 << 20) return null;
        var unit: [3]f32 = undefined;
        for (&unit, sum) |*to, v| to.* = @floatCast(v / @sqrt(squared));
        return unit;
    }

    pub fn plane(self: *const Sums, tip: *const Tip) ?Plane {
        const up = self.direction() orelse return null;
        var height: f64 = 0;
        for (self.point, up) |v, along| height += @as(f64, @floatFromInt(v)) * along;
        return .{ .up = up, .height = @floatCast(height / @as(f64, @floatFromInt(self.weight)) * tip.radius) };
    }
};

/// Where the surface is next to some voxels, from the middle of a tip in radii,
/// and which way it faces.
pub fn footOf(comptime n: comptime_int, tip: *const Tip, at: [3]@Vector(n, f32), value: @Vector(n, f32), normal: *const [3]@Vector(n, f32)) [3]@Vector(n, f32) {
    var foot: [3]@Vector(n, f32) = undefined;
    for (&foot, at, normal, tip.center) |*to, v, along, c| to.* = (v - value * along - @as(@Vector(n, f32), @splat(c))) / @as(@Vector(n, f32), @splat(tip.radius));
    return foot;
}

/// Which way the values rise, with a length of 1. It is shorter where they don't.
pub fn normalOf(comptime n: comptime_int, around: *const [3][2]@Vector(n, f32)) [3]@Vector(n, f32) {
    var normal: [3]@Vector(n, f32) = undefined;
    for (&normal, around) |*to, pair| to.* = pair[1] - pair[0];
    const length = greater(n, @sqrt(dot(n, normal, normal)), @splat(1e-3));
    for (&normal) |*to| to.* /= length;
    return normal;
}

pub fn dot(comptime n: comptime_int, a: [3]@Vector(n, f32), b: [3]@Vector(n, f32)) @Vector(n, f32) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

pub fn splat(comptime n: comptime_int, v: [3]f32) [3]@Vector(n, f32) {
    return .{ @splat(v[0]), @splat(v[1]), @splat(v[2]) };
}

/// The sums of a tip, of voxels that `surface.total` adds up.
pub fn sumsOf(surface: anytype, tip: *const Tip, what: What, side: ?[3]f32) Sums {
    const reach = switch (what) {
        .direction => tip.nextTo(),
        .plane => tip.radius * AROUND,
    };
    return surface.total(Sums, tip, reach, Measure{ .what = what, .side = side });
}

/// What to add up for a tip.
pub const What = enum {
    /// Which way the surface next to its middle faces.
    direction,
    /// Where the surface around it is.
    plane,
};

/// Adds voxels to the sums of a tip: those of a surface that faces about the same way
/// as `side`, or all if there is none.
const Measure = struct {
    what: What,
    side: ?[3]f32,

    pub fn add(self: Measure, comptime n: comptime_int, sums: *Sums, tip: *const Tip, at: [3]@Vector(n, f32), value: @Vector(n, f32), around: *const [3][2]@Vector(n, f32), _: anytype) void {
        const one: @Vector(n, f32) = @splat(1);
        const zero: @Vector(n, f32) = @splat(0);
        // As much for each part of the surface, wherever it is between voxels.
        const here = one - @abs(value);
        if (@reduce(.Max, here) <= 0) return;
        const normal = normalOf(n, around);
        const foot = footOf(n, tip, at, value, &normal);
        const squared = dot(n, foot, foot);
        var weight = greater(n, here, zero);
        if (self.side) |up| weight = @select(f32, dot(n, normal, splat(n, up)) > zero, weight, zero);
        switch (self.what) {
            .direction => {
                const away = squared * @as(@Vector(n, f32), @splat(tip.radius * tip.radius));
                const near = greater(n, one - away / @as(@Vector(n, f32), @splat(tip.nextTo() * tip.nextTo())), zero);
                // A point far off is of no use here, and too large for the sums.
                sums.add(n, weight * near * near / (one + away), &splat(n, @splat(0)), &normal);
            },
            .plane => {
                const rest = greater(n, one - squared / @as(@Vector(n, f32), @splat(AROUND * AROUND)), zero);
                sums.add(n, weight * rest * rest, &foot, &normal);
            },
        }
    }
};

/// The surface around each tip of a round. `facing` is the way that it faces at the
/// last one of each side, on the side of something thin that the brush is on: what the
/// tips before have moved may be further away by now than the other side. `surface.total`
/// adds up all voxels.
pub fn planesOf(tips: []const Tip, sides: usize, facing: *[2]?[3]f32, surface: anytype) [Part.TIPS]?Plane {
    var planes: [Part.TIPS]?Plane = @splat(null);
    for (planes[0..tips.len], tips, 0..) |*plane, *tip, i| {
        if (tip.amount == 0) continue; // it does nothing
        const last = &facing[i % sides];
        const way = if (tip.goes_on) last.* else null;
        last.* = sumsOf(surface, tip, .direction, way).direction() orelse
            if (way != null) sumsOf(surface, tip, .direction, null).direction() else null;
        if (last.*) |up| plane.* = sumsOf(surface, tip, .plane, up).plane(tip);
    }
    return planes;
}

/// What the two sides of a brush have laid in a stroke, so that they lay one layer where
/// both come by, be it at the same time or one after the other. It is known at places in
/// space that are about a third of the radius apart, with a smooth curve between them.
pub const Laid = struct {
    /// The voxels from one place to the next. It is odd, and the places are in the middle
    /// between its multiples, so none is at a voxel. Then a voxel is in the same cell seen
    /// from both sides of a plane.
    spacing: i32 = 0,
    bricks: std.AutoHashMapUnmanaged([3]i32, *Brick) = .empty,
    /// The places near the tips of each side in the last round.
    near: [2]Near = @splat(.{}),
    /// Whether there was anything of both sides at one of them.
    meets: bool = false,

    /// For each side how much it lays, times the way that the surface faces there: what is
    /// on the other face of something thin is no part of this layer.
    const Dose = [2 * 3]f32;
    const Doses = @Vector(2 * 3, f32);
    const NOTHING: Dose = @splat(0);
    const Brick = [8 * 8 * 8]Dose;

    /// A box of places: what there was before a round, and what its tips do.
    const Near = struct {
        first: [3]i32 = @splat(0),
        size: [3]i32 = @splat(0),
        before: std.ArrayList(Dose) = .empty,
        round: std.ArrayList(Dose) = .empty,

        fn indexOf(self: *const Near, place: [3]i32) usize {
            var index: i32 = 0;
            for (place, self.first, self.size) |v, low, size| index = index * size + v - low;
            return @intCast(index);
        }

        fn placeOf(self: *const Near, index: usize) [3]i32 {
            const y: i32, const z: i32 = .{ self.size[1], self.size[2] };
            const i: i32 = @intCast(index);
            return .{ self.first[0] + @divFloor(i, y * z), self.first[1] + @mod(@divFloor(i, z), y), self.first[2] + @mod(i, z) };
        }

        /// If it has all places from one to another.
        fn has(self: *const Near, first: [3]i32, last: [3]i32) bool {
            for (first, last, self.first, self.size) |a, b, low, size| if (a < low or b >= low + size) return false;
            return true;
        }
    };

    /// A voxel between the places around it.
    const Between = struct {
        /// The first of four.
        first: i32,
        weights: [4]f32,

        fn init(v: i32, spacing: i32) Between {
            const cell = @divFloor(2 * v - spacing, 2 * spacing);
            const from: f32 = @floatFromInt(2 * v - (2 * cell + 1) * spacing);
            const to: f32 = @floatFromInt((2 * cell + 3) * spacing - 2 * v);
            const a = from / @as(f32, @floatFromInt(2 * spacing));
            const b = to / @as(f32, @floatFromInt(2 * spacing));
            return .{ .first = cell - 1, .weights = .{ b * b * b / 6, (4 + a * a * (3 * a - 6)) / 6, (4 + b * b * (3 * b - 6)) / 6, a * a * a / 6 } };
        }

        /// The outer two first, and then the inner two, so that it is the same from both ends.
        fn at(self: *const Between, doses: [4]Dose) Dose {
            var parts: [4]Doses = undefined;
            for (&parts, doses, self.weights) |*to, dose, weight| to.* = dose * @as(Doses, @splat(weight));
            return (parts[0] + parts[3]) + (parts[1] + parts[2]);
        }
    };

    pub fn deinit(self: *Laid, gpa: Allocator) void {
        self.clear(gpa);
        for (&self.near) |*near| {
            near.before.deinit(gpa);
            near.round.deinit(gpa);
        }
    }

    /// For the next stroke.
    pub fn clear(self: *Laid, gpa: Allocator) void {
        var bricks = self.bricks.valueIterator();
        while (bricks.next()) |brick| gpa.destroy(brick.*);
        self.bricks.clearAndFree(gpa);
        self.spacing = 0;
    }

    /// Adds a round, for voxels that are less than `outside` from the surface. The planes are
    /// those of the tips.
    pub fn add(self: *Laid, gpa: Allocator, tips: []const Tip, planes: anytype, outside: f32) Allocator.Error!void {
        const wanted = 2 * @as(i32, @intFromFloat(tips[0].radius / 6)) + 1;
        // A brush that gets much larger or smaller begins again.
        if (wanted > 2 * self.spacing or 2 * wanted < self.spacing) {
            self.clear(gpa);
            self.spacing = wanted;
        }
        self.meets = false;
        for (&self.near, 0..) |*near, side| {
            try self.reset(gpa, near, tips, side, outside);
            for (tips, planes, 0..) |*tip, plane, i| if (plane) |found| self.addTip(near, tip, found.up, i % 2);
            for (near.before.items, near.round.items) |before, round| {
                const all = @as(Doses, before) != @as(Doses, @splat(0));
                const more = @as(Doses, round) != @as(Doses, @splat(0));
                const has: [2 * 3]bool = all | more;
                if ((has[0] or has[1] or has[2]) and (has[3] or has[4] or has[5])) self.meets = true;
            }
        }
        for (&self.near, 0..) |*near, side| try self.keep(gpa, near, side);
    }

    /// Makes the box hold all places around the voxels that the tips of a side reach, with what
    /// there was.
    fn reset(self: *Laid, gpa: Allocator, near: *Near, tips: []const Tip, side: usize, outside: f32) Allocator.Error!void {
        near.before.clearRetainingCapacity();
        near.round.clearRetainingCapacity();
        var count: usize = 1;
        for (&near.first, &near.size, 0..) |*first, *size, axis| {
            var least = std.math.inf(f32);
            var most = -std.math.inf(f32);
            var i = side;
            while (i < tips.len) : (i += 2) {
                if (tips[i].amount == 0) continue;
                least = @min(least, tips[i].center[axis] - tips[i].radius);
                most = @max(most, tips[i].center[axis] + tips[i].radius);
            }
            if (least > most) {
                near.size = @splat(0);
                return; // there is nothing on this side
            }
            // And of all their rows.
            const more: i32 = if (axis == 2) 7 else 0;
            first.* = Between.init(@as(i32, @intFromFloat(@floor(least - outside))) - more, self.spacing).first;
            size.* = Between.init(@as(i32, @intFromFloat(@ceil(most + outside))) + more, self.spacing).first + 4 - first.*;
            count *= @intCast(size.*);
        }
        try near.before.resize(gpa, count);
        try near.round.resize(gpa, count);
        @memset(near.round.items, NOTHING);
        const row: usize = @intCast(near.size[2]);
        for (0..count / row) |i| self.read(near.before.items[i * row ..][0..row], near.placeOf(i * row));
    }

    /// The places in a row along z, a brick at a time.
    fn read(self: *const Laid, to: []Dose, first: [3]i32) void {
        var i: usize = 0;
        while (i < to.len) {
            const place = [3]i32{ first[0], first[1], first[2] + @as(i32, @intCast(i)) };
            const at = inBrick(place);
            const count = @min(8 - at % 8, to.len - i);
            if (self.bricks.get(brickOf(place))) |brick| @memcpy(to[i..][0..count], brick[at..][0..count]) else @memset(to[i..][0..count], NOTHING);
            i += count;
        }
    }

    /// Adds what a tip does to the places of a box that it reaches.
    fn addTip(self: *const Laid, near: *Near, tip: *const Tip, up: [3]f32, side: usize) void {
        const spacing: f32 = @floatFromInt(self.spacing);
        var low: [3]i32 = undefined;
        var high: [3]i32 = undefined;
        for (&low, &high, tip.center, near.first, near.size) |*from, *to, c, first, size| {
            from.* = @max(@as(i32, @intFromFloat(@floor((c - tip.radius) / spacing))) - 1, first);
            to.* = @min(@as(i32, @intFromFloat(@ceil((c + tip.radius) / spacing))) + 1, first + size);
        }
        var place = low;
        while (place[0] < high[0]) : (place[0] += 1) {
            place[1] = low[1];
            while (place[1] < high[1]) : (place[1] += 1) {
                place[2] = low[2];
                while (place[2] < high[2]) : (place[2] += 1) {
                    var squared: f32 = 0;
                    for (place, tip.center) |v, c| {
                        const off = @as(f32, @floatFromInt((2 * v + 1) * self.spacing)) / 2 - c;
                        squared += off * off;
                    }
                    const much = @abs(tip.amount) * falloff(1, .{squared / (tip.radius * tip.radius)})[0];
                    if (much == 0) continue;
                    for (near.round.items[near.indexOf(place)][side * 3 ..][0..3], up) |*to, v| to.* += much * v;
                }
            }
        }
    }

    /// Adds what a side did to what there was.
    fn keep(self: *Laid, gpa: Allocator, near: *const Near, side: usize) Allocator.Error!void {
        for (near.round.items, 0..) |*round, i| {
            const own = round[side * 3 ..][0..3];
            if (own[0] == 0 and own[1] == 0 and own[2] == 0) continue;
            const place = near.placeOf(i);
            const entry = try self.bricks.getOrPut(gpa, brickOf(place));
            if (!entry.found_existing) {
                errdefer self.bricks.removeByPtr(entry.key_ptr);
                entry.value_ptr.* = try gpa.create(Brick);
                entry.value_ptr.*.* = @splat(NOTHING);
            }
            for (entry.value_ptr.*[inBrick(place)][side * 3 ..][0..3], own) |*to, v| to.* += v;
        }
    }

    fn brickOf(place: [3]i32) [3]i32 {
        return .{ place[0] >> 3, place[1] >> 3, place[2] >> 3 };
    }

    fn inBrick(place: [3]i32) usize {
        return @intCast((place[0] & 7) * 64 + (place[1] & 7) * 8 + (place[2] & 7));
    }

    /// How much of what the tips of the last round would do counts, from 0 to 1, at voxels
    /// that follow each other along z. `normal` is the way that the surface faces there.
    pub fn partAt(self: *const Laid, comptime brush: type, comptime n: comptime_int, at: [3]@Vector(n, f32), normal: *const [3]@Vector(n, f32)) @Vector(n, f32) {
        const Many = @Vector(n, f32);
        const one: Many = @splat(1);
        if (!self.meets) return one;
        const x: Between = .init(@intFromFloat(at[0][0]), self.spacing);
        const y: Between = .init(@intFromFloat(at[1][0]), self.spacing);
        var zs: [n]Between = undefined;
        for (&zs, 0..) |*z, i| z.* = .init(@as(i32, @intFromFloat(at[2][0])) + @as(i32, @intCast(i)), self.spacing);
        const first = [3]i32{ x.first, y.first, zs[0].first };
        const last = zs[n - 1].first + 3;
        const near = for (&self.near) |*near| {
            if (near.has(first, .{ x.first + 3, y.first + 3, last })) break near;
        } else return one; // no tip reaches them
        // What there was and what comes, along z.
        var lines: [2][n + 3]Dose = undefined;
        for (&lines, [2][]const Dose{ near.before.items, near.round.items }) |*line, doses| {
            for (line[0..@intCast(last - first[2] + 1)], 0..) |*to, k| {
                var rows: [4]Dose = undefined;
                for (&rows, 0..) |*row, j| {
                    var own: [4]Dose = undefined;
                    for (&own, 0..) |*dose, i| dose.* = doses[near.indexOf(.{ first[0] + @as(i32, @intCast(i)), first[1] + @as(i32, @intCast(j)), first[2] + @as(i32, @intCast(k)) })];
                    row.* = x.at(own);
                }
                to.* = y.at(rows);
            }
        }
        var much: [2][2]Many = undefined;
        for (&much, &lines) |*sides, *line| {
            var doses: [2 * 3][n]f32 = undefined;
            for (&zs, 0..) |*z, i| {
                for (&doses, z.at(line[@intCast(z.first - first[2])..][0..4].*)) |*to, v| to[i] = v;
            }
            for (sides, [2]*const [3][n]f32{ doses[0..3], doses[3..6] }) |*to, dose| {
                const way: [3]Many = .{ dose[0], dose[1], dose[2] };
                const length = @sqrt(dot(n, way, way));
                to.* = length * brush.turned(n, dot(n, way, normal.*) / greater(n, length, @splat(1e-12)));
            }
        }
        const was, const comes = much;
        const all = comes[0] + comes[1];
        const grows = together(n, was[0] + comes[0], was[1] + comes[1]) - together(n, was[0], was[1]);
        // Where next to nothing comes there are not enough digits to tell.
        return @select(f32, all > @as(Many, @splat(1e-6)), lesser(n, greater(n, grows / all, @splat(0)), one), one);
    }

    /// What there is of both sides together: about as much as there is of the one that did more.
    /// It never gets less, and has no bend where both did as much.
    fn together(comptime n: comptime_int, a: @Vector(n, f32), b: @Vector(n, f32)) @Vector(n, f32) {
        const Many = @Vector(n, f32);
        const most = greater(n, a, b);
        const part = lesser(n, a, b) / greater(n, most, @splat(1e-12));
        const squared = part * part;
        return most * @sqrt(@sqrt(@as(Many, @splat(1)) + squared * squared));
    }
};

/// How much a pass is to do at voxels after a round, for the tips that have found a surface.
pub fn shareOf(comptime n: comptime_int, tips: []const Tip, planes: anytype, is_paired: bool, at: [3]@Vector(n, f32), outside: f32) @Vector(n, f32) {
    const Many = @Vector(n, f32);
    const zero: Many = @splat(0);
    // Each side by itself, so that rounding does the same to both.
    var shares: [2]Many = @splat(zero);
    for (tips, planes, 0..) |*tip, plane, i| if (plane != null) {
        // Of all voxels over what moves, also those that have no distance yet.
        var away = zero;
        for (at, tip.center) |v, c| away += (v - @as(Many, @splat(c))) * (v - @as(Many, @splat(c)));
        const near = greater(n, @sqrt(away) - @as(Many, @splat(outside)), zero) / @as(Many, @splat(tip.radius));
        shares[i % 2] += @abs(@as(Many, @splat(tip.amount))) * falloff(n, near * near);
    };
    return move.shareOf(n, if (is_paired) greater(n, shares[0], shares[1]) else shares[0] + shares[1]);
}

/// Which voxels have a distance. One at the end of the band may be any from there on.
pub fn isKnown(comptime n: comptime_int, value: @Vector(n, f32), outside: f32, inside: f32) @Vector(n, bool) {
    return (value < @as(@Vector(n, f32), @splat(outside))) & (value > @as(@Vector(n, f32), @splat(inside)));
}

/// How much a tip does where the surface is turned from its plane, by the cosine. The far
/// side of something thin faces away.
pub fn turned(comptime n: comptime_int, faces: @Vector(n, f32)) @Vector(n, f32) {
    return greater(n, faces, @splat(0));
}

/// The value of voxels after a round, and how much a pass is to do there. With two sides
/// `laid` has what they did before. The voxels follow each other along z. Clay has no use
/// for what is under them.
pub fn moved(comptime n: comptime_int, tips: []const Tip, planes: []const ?Plane, laid: ?*const Laid, at: [3]@Vector(n, f32), value: @Vector(n, f32), around: *const [3][2]@Vector(n, f32), _: anytype, outside: f32, inside: f32) [2]@Vector(n, f32) {
    const Many = @Vector(n, f32);
    const one: Many = @splat(1);
    const zero: Many = @splat(0);
    const share = shareOf(n, tips, planes, laid != null, at, outside);
    const is_known = isKnown(n, value, outside, inside);
    if (!@reduce(.Or, is_known)) return .{ value, share };
    const normal = normalOf(n, around);
    const part: Many = if (laid) |both| both.partAt(@This(), n, at, &normal) else one;
    var sums: [2]Many = @splat(zero);
    for (tips, planes, 0..) |*tip, found, i| {
        const plane = found orelse continue;
        const amount: Many = @splat(tip.amount);
        const foot = footOf(n, tip, at, value, &normal);
        const up = splat(n, plane.up);
        const over = dot(n, foot, up) - @as(Many, @splat(plane.height / tip.radius));
        const wanted = one - std.math.sign(amount) * over / @as(Many, @splat(LIMIT));
        const level = lesser(n, greater(n, wanted, zero), @splat(2));
        const fade = falloff(n, dot(n, foot, foot));
        sums[i % 2] += amount * level * fade * turned(n, dot(n, normal, up));
    }
    const sum = (sums[0] + sums[1]) * part;
    const most: Many = @splat(MOST);
    const next = value - lesser(n, greater(n, @select(f32, is_known, sum, zero), -most), most);
    return .{ lesser(n, greater(n, next, @splat(inside)), @splat(outside)), share };
}

/// A pass, which leaves the voxels next to the surface as they are. They moved with
/// it, and to scale them would wear off small detail, a bit with each call. Only where
/// two surfaces have met they are too steep.
pub fn step(comptime n: comptime_int, value: @Vector(n, f32), around: *const [3][2]@Vector(n, f32), share: @Vector(n, f32), outside: f32, inside: f32) @Vector(n, f32) {
    const Many = @Vector(n, f32);
    var rise: Many = @splat(STEEPEST);
    for (around) |pair| for (pair) |other| {
        rise = greater(n, rise, @abs(other - value));
    };
    const near = value + (value * @as(Many, @splat(STEEPEST)) / rise - value) * share;
    return @select(f32, smooth.isNear(n, value, around), near, move.step(n, value, around, share, outside, inside));
}

/// Does a part of a brush on the work of an area. The brush says where the surface is
/// around the tips of a round, and what they make of the voxels: this one lays clay, or
/// digs it off if its tips do less than nothing. `facing` is for `planesOf`, from one
/// part of a call to the next, and `laid` from one call to the next.
pub fn apply(comptime brush: type, gpa: Allocator, area: *Area, jobs: Jobs, part: *const Part, facing: *[2]?[3]f32, laid: *Laid, outside: f32, inside: f32) Allocator.Error!void {
    for (0..part.count) |i| {
        const tips = part.round(i);
        const planes = brush.planesOf(tips, part.sides, facing, Surface{ .area = area, .jobs = jobs, .outside = outside, .inside = inside });
        if (part.sides == 2) try laid.add(gpa, tips, planes[0..tips.len], outside);
        jobs.each(area.work.items.len, Area.PART, Round(brush){ .area = area, .tips = tips, .planes = planes[0..tips.len], .laid = if (part.sides == 2) laid else null, .outside = outside, .inside = inside });
        std.mem.swap(std.ArrayList(Block), &area.values, &area.next);
        smooth.passes(area, jobs, step, outside, inside, 1);
    }
}

/// The voxels of an area, for `planesOf` and `melt.Side`.
pub const Surface = struct {
    area: *const Area,
    jobs: Jobs,
    outside: f32,
    inside: f32,

    /// What `measure.add` adds to some sums for the voxels up to a reach from a tip. All
    /// that is in the sums is i64.
    pub fn total(self: Surface, comptime Total: type, tip: *const Tip, reach: f32, measure: anytype) Total {
        var sums: Total = .{};
        self.jobs.each(self.area.work.items.len, Area.PART, Adder(Total, @TypeOf(measure)){ .surface = self, .tip = tip, .reach = reach, .measure = measure, .sums = &sums });
        return sums;
    }
};

fn Adder(comptime Total: type, comptime Which: type) type {
    return struct {
        surface: Surface,
        tip: *const Tip,
        reach: f32,
        measure: Which,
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
            // Other jobs add to them as well. Without threads there are none, and in wasm no
            // atomics of this size either.
            const Whole = [@divExact(@sizeOf(Total), @sizeOf(i64))]i64;
            for (@as(*Whole, @ptrCast(self.sums)), @as(*const Whole, @ptrCast(&sums))) |*to, v| {
                if (builtin.single_threaded) to.* += v else _ = @atomicRmw(i64, to, .Add, v, .monotonic);
            }
        }
    };
}

/// If voxels of a leaf may be this near to a point.
fn isNear(leaf: [3]i32, point: [3]f32, reach: f32) bool {
    var away: f32 = 0;
    for (leaf, point) |v, p| away += (@as(f32, @floatFromInt(v)) + 3.5 - p) * (@as(f32, @floatFromInt(v)) + 3.5 - p);
    const most = reach + 3.5 * @sqrt(3.0) + 0.1;
    return away < most * most;
}

/// What is under a row of voxels, for a brush that leaves what is thin.
const Under = struct {
    area: *const Area,
    around: *const [27]u32,
    row: usize,
    outside: f32,
    inside: f32,

    /// Where the voxels are, from the first one of their leaf.
    pub fn places(self: Under) [3]Eight {
        return Area.placesOf(@splat(0), @splat(0), self.row);
    }

    /// The values of some voxels, counted over the leaf and the ones around it.
    pub fn valuesAt(self: Under, at: [3]@Vector(8, u32)) Eight {
        return melt.Melt.valuesAt(self.area, self.around, at, self.outside, self.inside);
    }
};

/// Writes what a round makes of the voxels.
fn Round(comptime brush: type) type {
    return struct {
        area: *Area,
        tips: []const Tip,
        planes: []const ?brush.Plane,
        laid: ?*const Laid,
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
                    next[row * 8 ..][0..8].*, rest[row * 8 ..][0..8].* = brush.moved(8, self.tips, self.planes, self.laid, Area.placesOf(place.leaf, @splat(0), row), wide[at..][0..8].*, &Area.neighbors(&wide, at), under, self.outside, self.inside);
                }
            }
        }
    };
}

const Model = @import("model.zig").Model;

/// A wall that is this thick, with its front at 0, and a stroke along it.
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

    /// A tap, with its middle on the front as it is before the stroke.
    fn tap(self: *Wall, strength: f32, radius: f32) !void {
        const at = [3]f32{ 0, 0, try self.heightAt(0, 0) };
        try self.model.stroke(.{ .kind = .clay, .strength = strength }, &.{.{ .from = at, .to = at, .radius = radius }});
        self.model.endStroke();
    }

    /// Follows the surface in so many dabs, one call for each.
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

test "two sides lay one layer, wherever they meet" {
    // The way of one side, from the plane between them.
    const Way = struct { from: [2]f32, to: [2]f32 };
    const apart = struct {
        fn at(x: f32) Way {
            return .{ .from = .{ x, -32 }, .to = .{ x, 32 } };
        }
    }.at;
    // Next to it, across it, straight or not, and only up to it or from it.
    for ([_]Way{
        apart(0),
        apart(2),
        apart(5),
        apart(8),
        apart(11),
        .{ .from = .{ -36, 0 }, .to = .{ 36, 0 } },
        .{ .from = .{ -36, 4 }, .to = .{ 36, -4 } },
        .{ .from = .{ -34, -12 }, .to = .{ 34, 12 } },
        .{ .from = .{ -25, -25 }, .to = .{ 25, 25 } },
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
            // Nowhere is there less than one of them would leave.
            off = @max(off, @max(try one.heightAt(x, y), try one.heightAt(-x, y)) - height);
            bend = @max(bend, @abs(try both.heightAt(x - 1, y) + try both.heightAt(x + 1, y) - 2 * height));
        };
        // Where both have been it is up to a fifth higher, so that there is no crease.
        const layer = 0.5 * RISE * Wall.RADIUS;
        try testing.expect(most < 1.25 * layer);
        try testing.expect(off < 0.1 * layer);
        try testing.expect(bend < 0.2);
    }
}

test "strokes at an angle across the plane between two sides leave no marks" {
    // By a hand that goes there and back and presses more and less, with many dabs.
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
        try testing.expect(bends[1] < bends[0] + 0.05);
    };
}

test "a brush acts at one place in a quarter of its radius, however many dabs that is" {
    var dabs: [2 * 100]Dab = undefined;
    for (&dabs, 0..) |*dab, i| {
        const x: f32 = @floatFromInt(i / 2);
        dab.* = .{ .from = .{ x, 0, 0 }, .to = .{ x + 1, 0, 0 }, .radius = 100 };
        // Nothing on the other side for the first half.
        if (i % 2 == 1) dab.* = if (i < 100) .{ .from = @splat(0), .to = @splat(0), .radius = 0 } else .{ .from = .{ -x, 0, 0 }, .to = .{ -x - 1, 0, 0 }, .radius = 100 };
    }
    var parts = partsOf(&dabs, 2, 0.05, 3, @splat(null));
    var count: usize = 0;
    var sums: [2]f32 = @splat(0);
    while (parts.next()) |*part| for (part.tips[0..part.places().len], 0..) |*tip, i| {
        count += 1;
        sums[i % 2] += tip.amount;
    };
    try testing.expectEqual(2 * 4, count);
    // All of the way counts.
    try testing.expectApproxEqAbs(0.05 * RISE * 100 / PASSING, sums[0], 1e-4);
    try testing.expectApproxEqAbs(sums[0] / 2, sums[1], 1e-4);
    try testing.expectEqual([2]?[3]f32{ .{ 100, 0, 0 }, .{ -100, 0, 0 } }, parts.last);
}

test "each face of something thin between two sides gets a whole layer" {
    var heights: [2][3]f32 = undefined;
    for (&heights, [_]bool{ false, true }) |*height, pairs| {
        // It stands in the plane between the sides.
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
    // Digging, the surface gets further from the bottom of another wall.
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
        try wall.model.stroke(.{ .kind = .paint, .color = .{ 200, 10, 10, 255 } }, &.{.{ .from = @splat(0), .to = @splat(0), .radius = 100 }});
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
    // Another wall, 6 over the front.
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
    // Out and in again.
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
