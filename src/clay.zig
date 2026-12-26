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
const TAP = 1;
/// The way between two places where the brush acts, of the radius.
const SPACING = 0.25;
/// The most that the tips of a round add to a level surface, in voxels.
const MOST = 0.7;
/// The rounds of a part.
const ROUNDS = 3;
/// How far the tips of a part are from its first one, of the radius.
const REACH = 2;
/// The most that a part moves the surface, in voxels. In a hollow a tip does twice
/// as much as on a level surface.
pub const FURTHEST_IN_PART = 2 * MOST * ROUNDS;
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
    /// The way that the brush goes here, or nothing for a tap.
    way: [3]f32 = @splat(0),
    /// If it is next to the tip before it, on the same side of something thin.
    goes_on: bool,

    /// How far around it the surface tells which way it faces.
    fn nextTo(self: *const Tip) f32 {
        return self.radius * 0.5 + 8;
    }
};

/// Some rounds of tips. Those of a round act at the same time.
pub const Part = struct {
    tips: [ROUNDS * TIPS]Tip = undefined,
    /// The tips again, for what needs to know where the brush was.
    dabs: [ROUNDS * TIPS]Dab = undefined,
    /// Where the rounds end.
    ends: [ROUNDS]usize = undefined,
    count: usize = 0,

    /// The most tips of a round.
    pub const TIPS = 8;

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
pub const Amount = union(enum) {
    of_radius: f32,
    voxels: f32,

    fn over(self: Amount, way: f32, radius: f32) f32 {
        return switch (self) {
            .of_radius => |part| part * way,
            .voxels => |far| far * way / radius,
        };
    }
};

/// The parts of a call.
pub const Parts = struct {
    dabs: []const Dab,
    amount: Amount,
    /// The most that a round adds. The voxels next to the surface need a distance after
    /// it too, so with a thin band it is less.
    most: f32,
    /// Where the brush was before these dabs, if the stroke has begun. If it is still
    /// there it does nothing.
    last: ?[3]f32,
    /// The next tip of the first dab.
    tip: usize = 0,

    pub fn init(dabs: []const Dab, amount: Amount, outside: f32, last: ?[3]f32) Parts {
        return .{ .dabs = dabs, .amount = amount, .most = @min(MOST, @max(outside - 1, 0.2) / 2), .last = last };
    }

    pub fn next(self: *Parts) ?Part {
        var part: Part = .{};
        var count: usize = 0;
        for (&part.ends) |*end| {
            const first = count;
            var sum: f32 = 0;
            while (self.dabs.len > 0 and count - first < Part.TIPS) {
                const dab = &self.dabs[0];
                const tips = self.tipsOf(dab);
                if (self.tip == tips.places * tips.at_place) {
                    self.last = dab.to;
                    self.dabs = self.dabs[1..];
                    self.tip = 0;
                    continue;
                }
                const tip = &part.tips[count];
                const along = (@as(f32, @floatFromInt(self.tip / tips.at_place)) + 0.5) / @as(f32, @floatFromInt(tips.places));
                tip.* = .{
                    .center = undefined,
                    .radius = dab.radius,
                    .amount = tips.amount,
                    .goes_on = self.tip > 0 or if (self.last) |last| std.meta.eql(last, dab.from) else false,
                };
                for (&tip.center, &tip.way, dab.from, dab.to) |*to, *way, a, b| {
                    way.* = b - a;
                    to.* = a + way.* * along;
                }
                if (count > first and sum + @abs(tip.amount) > self.most) break;
                const start = &part.tips[0];
                if (count > 0 and move.lengthOf(&.{ .from = start.center, .to = tip.center, .radius = 0 }) > REACH * start.radius) break;
                part.dabs[count] = .{ .from = tip.center, .to = tip.center, .radius = tip.radius };
                sum += @abs(tip.amount);
                count += 1;
                self.tip += 1;
            }
            if (count == first) break;
            end.* = count;
            part.count += 1;
        }
        return if (count > 0) part else null;
    }

    /// How many places of a dab the brush acts at, how often at each, and how much it
    /// does each time.
    fn tipsOf(self: *const Parts, dab: *const Dab) struct { places: usize, at_place: usize, amount: f32 } {
        const way = move.lengthOf(dab);
        const is_still = way == 0 and if (self.last) |last| std.meta.eql(last, dab.from) else false;
        const full = self.amount.over(if (way > 0) way else dab.radius * TAP, dab.radius);
        if (is_still or full == 0) return .{ .places = 0, .at_place = 1, .amount = 0 };
        const places = @max(@ceil(way / (dab.radius * SPACING)), 1);
        // What passes by a point is the area under `falloff`.
        const wanted = full / places / (2 * (1 - 2.0 / 5.0 + 1.0 / 9.0));
        const amount = std.math.clamp(wanted, -MOST_AT_PLACE, MOST_AT_PLACE);
        const at_place = @max(@ceil(@abs(amount) / self.most), 1);
        return .{ .places = @intFromFloat(places), .at_place = @intFromFloat(at_place), .amount = amount / at_place };
    }
};

/// The parts of a clay brush.
pub fn partsOf(dabs: []const Dab, strength: f32, outside: f32, last: ?[3]f32) Parts {
    return .init(dabs, .{ .of_radius = strength * RISE }, outside, last);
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
/// last one, on the side of something thin that the brush is on: what the tips before
/// have moved may be further away by now than the other side. `surface.total` adds up
/// all voxels.
pub fn planesOf(tips: []const Tip, facing: *?[3]f32, surface: anytype) [Part.TIPS]?Plane {
    var planes: [Part.TIPS]?Plane = @splat(null);
    for (planes[0..tips.len], tips) |*plane, *tip| {
        const side = if (tip.goes_on) facing.* else null;
        facing.* = sumsOf(surface, tip, .direction, side).direction() orelse
            if (side != null) sumsOf(surface, tip, .direction, null).direction() else null;
        if (facing.*) |up| plane.* = sumsOf(surface, tip, .plane, up).plane(tip);
    }
    return planes;
}

/// How much a pass is to do at voxels after a round, for the tips that have found a
/// surface.
pub fn shareOf(comptime n: comptime_int, tips: []const Tip, planes: anytype, at: [3]@Vector(n, f32), outside: f32) @Vector(n, f32) {
    const Many = @Vector(n, f32);
    const zero: Many = @splat(0);
    var share = zero;
    for (tips, planes) |*tip, plane| if (plane != null) {
        // Of all voxels over what moves, also those that have no distance yet.
        var away = zero;
        for (at, tip.center) |v, c| away += (v - @as(Many, @splat(c))) * (v - @as(Many, @splat(c)));
        const near = greater(n, @sqrt(away) - @as(Many, @splat(outside)), zero) / @as(Many, @splat(tip.radius));
        share += @abs(@as(Many, @splat(tip.amount))) * falloff(n, near * near);
    };
    return move.shareOf(n, share);
}

/// Which voxels have a distance. One at the end of the band may be any from there on.
pub fn isKnown(comptime n: comptime_int, value: @Vector(n, f32), outside: f32, inside: f32) @Vector(n, bool) {
    return (value < @as(@Vector(n, f32), @splat(outside))) & (value > @as(@Vector(n, f32), @splat(inside)));
}

/// The value of voxels after a round, and how much a pass is to do there. Clay has no
/// use for what is under them.
pub fn moved(comptime n: comptime_int, tips: []const Tip, planes: []const ?Plane, at: [3]@Vector(n, f32), value: @Vector(n, f32), around: *const [3][2]@Vector(n, f32), _: anytype, outside: f32, inside: f32) [2]@Vector(n, f32) {
    const Many = @Vector(n, f32);
    const one: Many = @splat(1);
    const zero: Many = @splat(0);
    const share = shareOf(n, tips, planes, at, outside);
    const is_known = isKnown(n, value, outside, inside);
    if (!@reduce(.Or, is_known)) return .{ value, share };
    const normal = normalOf(n, around);
    var sum = zero;
    for (tips, planes) |*tip, found| {
        const plane = found orelse continue;
        const amount: Many = @splat(tip.amount);
        const foot = footOf(n, tip, at, value, &normal);
        const up = splat(n, plane.up);
        const over = dot(n, foot, up) - @as(Many, @splat(plane.height / tip.radius));
        const wanted = one - std.math.sign(amount) * over / @as(Many, @splat(LIMIT));
        const level = lesser(n, greater(n, wanted, zero), @splat(2));
        // The far side of something thin faces away.
        sum += amount * level * falloff(n, dot(n, foot, foot)) * greater(n, dot(n, normal, up), zero);
    }
    const most: Many = @splat(2 * MOST);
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
/// part of a call to the next.
pub fn apply(comptime brush: type, area: *Area, jobs: Jobs, part: *const Part, facing: *?[3]f32, outside: f32, inside: f32) void {
    for (0..part.count) |i| {
        const tips = part.round(i);
        const planes = brush.planesOf(tips, facing, Surface{ .area = area, .jobs = jobs, .outside = outside, .inside = inside });
        jobs.each(area.work.items.len, Area.PART, Round(brush){ .area = area, .tips = tips, .planes = &planes, .outside = outside, .inside = inside });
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

    /// How thick the solid is from this far down from the voxels on.
    pub fn thicknessAt(self: Under, away: Eight, up: *const [3]Eight) Eight {
        const foot = melt.footOf(8, @splat(0), Area.placesOf(@splat(0), @splat(0), self.row), away, up);
        return melt.Melt.thicknessAt(self.area, self.around, foot, up, self.outside, self.inside);
    }
};

/// Writes what a round makes of the voxels.
fn Round(comptime brush: type) type {
    return struct {
        area: *Area,
        tips: []const Tip,
        planes: *const [Part.TIPS]?brush.Plane,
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
                    next[row * 8 ..][0..8].*, rest[row * 8 ..][0..8].* = brush.moved(8, self.tips, self.planes[0..self.tips.len], Area.placesOf(place.leaf, @splat(0), row), wide[at..][0..8].*, &Area.neighbors(&wide, at), under, self.outside, self.inside);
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
