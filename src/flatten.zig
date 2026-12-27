//! Takes off what stands over a plane through the surface under the brush, as a
//! scraper does. The bumps of a scan and the round of a ball become a flat facet.
//! Where two of them meet there is a sharp edge, as nothing here mixes the surface on
//! one side of an edge with that on the other. It never fills: that would also pull the
//! walls next to a border out.
//!
//! The brush goes in the rounds of clay, and does as much as it goes. Each tip measures
//! its plane over all that is under it, so that the plane is steady on rough ground and
//! follows a form. It bends along the way of the brush as the surface does. A flat one
//! would take more off the back of a limb with each stroke, for ever. This one ends with
//! a strip that is flat across.

const std = @import("std");
const testing = std.testing;
const picovdb = @import("picovdb.zig");
const lesser = picovdb.lesser;
const greater = picovdb.greater;
const clay = @import("clay.zig");
const melt = @import("melt.zig");
const Tip = clay.Tip;
const Part = clay.Part;
const Dab = @import("model.zig").Dab;

/// What is this high over the plane goes down as fast as what is higher: so much of the
/// radius, or in voxels if the brush is small. With less, all that is under a wide brush on a
/// round form would go down as fast, and the end of the brush would show as a groove.
const HIGHEST = 0.08;
const LEAST_HIGHEST = 4;
/// How often over a stroke of full strength could take off all of that, if a tip didn't
/// go by what the ones before have left.
const RATE = 4;
/// A plane goes by the surface that faces up this much at least, and most by what is
/// level. All that is steeper is another face.
const SAME_FACE = 0.87;
/// What faces up less than the first stays where it is, and more than the second goes
/// down. The border of a plate and the sides of a bump are in between.
const OTHER_FACE = [2]f32{ 0.5, 0.8 };
/// Between those a slope goes down slower the steeper it is, and that makes steps of the
/// small waves on it, which the way that a voxel faces doesn't tell. So this times what goes
/// down there, a voxel comes nearer to the mean of those around it.
const EVENS = 2;
/// A wave is no further off that mean than this, times 6 and in voxels. An edge is, and
/// stays sharp.
const WAVE = 0.25;
/// How steep the values are where they tell nothing about the surface, and where they
/// do. In the edge of a blade they rise to both sides of a voxel.
const SLOPES = [2]f32{ 0.4, 0.8 };
/// What is no higher over the plane than this stays, of the radius. No plane fits a
/// strip on a small ball exactly, and it would never be done.
const CLOSE = 0.004;
/// How much a plane holds against a tilt or a bend, of the weight of its surface. One
/// on a narrow ridge could tilt either way.
const STIFFNESS = 0.00005;
/// How often what is over the plane has to be there to spare for all of it to go down. Twice
/// is enough for two faces that go down in the same round. But where little is left to take
/// off, one voxel would go and the next one not, which makes dents in what is thin.
const SPARE = 6;
/// How far from a voxel it looks for what is below the surface, at most. The leaves around the
/// first voxel of a leaf end 8 below it.
const REACH = 7;

/// The parts of a brush that flattens.
pub fn partsOf(dabs: []const Dab, sides: usize, strength: f32, outside: f32, last: [2]?[3]f32) clay.Parts {
    const amount: clay.Amount = .{ .of_radius = strength * RATE * HIGHEST, .least = strength * RATE * LEAST_HIGHEST };
    return .{ .dabs = dabs, .sides = sides, .amount = amount, .most = clay.mostOf(outside), .last = last };
}

/// What a tip flattens the surface to, from its middle in radii.
pub const Plane = struct {
    up: [3]f32,
    axes: Axes,
    /// How much of each term its height is.
    parts: [4]f32,

    /// How high some places are over it.
    fn heightOf(self: *const Plane, comptime n: comptime_int, places: [3]@Vector(n, f32)) @Vector(n, f32) {
        var height = clay.dot(n, places, clay.splat(n, self.up));
        for (self.axes.termsOf(n, places), self.parts) |term, part| height -= term * @as(@Vector(n, f32), @splat(part));
        return height;
    }
};

/// Two ways along a surface.
const Axes = struct {
    along: [3]f32,
    across: [3]f32,
    /// If `along` is where the brush goes. A tap goes nowhere.
    has_way: bool,

    fn init(up: [3]f32, way: [3]f32) Axes {
        var self: Axes = .{ .along = undefined, .across = undefined, .has_way = true };
        self.across = unit(cross(up, way)) orelse across: {
            self.has_way = false;
            break :across unit(cross(up, if (@abs(up[0]) < 0.6) .{ 1, 0, 0 } else .{ 0, 1, 0 })).?;
        };
        self.along = cross(self.across, up);
        return self;
    }

    /// 1, how far some places are along and across, and the square of the first for the bend.
    fn termsOf(self: *const Axes, comptime n: comptime_int, places: [3]@Vector(n, f32)) [4]@Vector(n, f32) {
        const along = clay.dot(n, places, clay.splat(n, self.along));
        const across = clay.dot(n, places, clay.splat(n, self.across));
        return .{ @splat(1), along, across, along * along };
    }
};

fn cross(a: [3]f32, b: [3]f32) [3]f32 {
    return .{ a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0] };
}

/// Null for next to nothing.
fn unit(v: [3]f32) ?[3]f32 {
    const length = @sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    return if (length > 1e-3) .{ v[0] / length, v[1] / length, v[2] / length } else null;
}

/// Sums over the surface around a tip of the terms and of its height, times each other, as
/// whole numbers like those of clay. The plane with the least squares follows from them.
const Fit = struct {
    products: [5][5]i64 = @splat(@splat(0)),

    fn plane(self: *const Fit, up: [3]f32, axes: Axes) ?Plane {
        var rows: [5][5]f64 = undefined;
        for (&rows, 0..) |*row, i| for (row, 0..) |*to, j| {
            to.* = @as(f64, @floatFromInt(self.products[@min(i, j)][@max(i, j)])) / clay.Sums.ONE;
        };
        const weight = rows[0][0];
        // Next to no surface.
        if (weight < 0.5) return null;
        const count: usize = if (axes.has_way) 4 else 3;
        for (1..count) |i| rows[i][i] += STIFFNESS * weight;
        for (0..count) |i| for (0..5) |j| {
            const times = rows[j][i] / rows[i][i];
            if (j != i) for (&rows[j], rows[i]) |*to, v| {
                to.* -= times * v;
            };
        };
        var parts: [4]f32 = @splat(0);
        var squares = rows[4][4];
        for (parts[0..count], 0..) |*part, i| {
            const own = rows[i][4] / rows[i][i];
            part.* = @floatCast(own);
            if (i > 0) squares -= STIFFNESS * weight * own * own;
        }
        // Down by how rough it is, or the last bumps would take many strokes.
        parts[0] += CLOSE - @as(f32, @floatCast(@sqrt(@max(squares, 0) / weight)));
        return .{ .up = up, .axes = axes, .parts = parts };
    }
};

/// Adds voxels to the fit of a tip.
const Measure = struct {
    up: [3]f32,
    axes: Axes,

    pub fn add(self: Measure, comptime n: comptime_int, fit: *Fit, tip: *const Tip, at: [3]@Vector(n, f32), value: @Vector(n, f32), around: *const [3][2]@Vector(n, f32), under: anytype) void {
        const Many = @Vector(n, f32);
        const here = @as(Many, @splat(1)) - @abs(value);
        if (@reduce(.Max, here) <= 0) return;
        const normal = clay.normalOf(n, around);
        const foot = clay.footOf(n, tip, at, value, &normal);
        const faces = ramp(n, clay.dot(n, normal, clay.splat(n, self.up)), .{ SAME_FACE, 1 });
        var weight = greater(n, here, @splat(0)) * clay.falloff(n, clay.dot(n, foot, foot)) * faces * steepness(n, around);
        if (@reduce(.Max, weight) <= 0) return;
        // What is too thin to move would count as rough for ever, and the plane beside it
        // would go deeper with each stroke.
        var below: [3]Many = undefined;
        for (&below, normal) |*to, v| to.* = -(v * (value + @as(Many, @splat(melt.THIN))));
        weight *= freeOf(n, depthAt(n, below, under), @splat(1), under.outside);
        const terms = self.axes.termsOf(n, foot) ++ .{clay.dot(n, foot, clay.splat(n, self.up))};
        for (&fit.products, terms, 0..) |*sums, a, i| {
            for (sums[i..], terms[i..]) |*sum, b| sum.* += clay.Sums.sumOf(n, weight * a * b);
        }
    }
};

/// How far a value is from one to another, from 0 to 1.
fn ramp(comptime n: comptime_int, value: @Vector(n, f32), ends: [2]f32) @Vector(n, f32) {
    const Many = @Vector(n, f32);
    return lesser(n, greater(n, (value - @as(Many, @splat(ends[0]))) / @as(Many, @splat(ends[1] - ends[0])), @splat(0)), @splat(1));
}

fn unitOf(comptime n: comptime_int, v: [3]@Vector(n, f32)) [3]@Vector(n, f32) {
    const length = greater(n, @sqrt(clay.dot(n, v, v)), @splat(1e-9));
    return .{ v[0] / length, v[1] / length, v[2] / length };
}

/// How much voxels tell about the surface next to them.
fn steepness(comptime n: comptime_int, around: *const [3][2]@Vector(n, f32)) @Vector(n, f32) {
    var slope: [3]@Vector(n, f32) = undefined;
    for (&slope, around) |*to, pair| to.* = (pair[1] - pair[0]) * @as(@Vector(n, f32), @splat(0.5));
    return ramp(n, @sqrt(clay.dot(n, slope, slope)), SLOPES);
}

/// How much of its way down the surface goes, by how much there is to spare below it. The other
/// face may go down in the same round, so each takes half of that at most.
fn freeOf(comptime n: comptime_int, spare: @Vector(n, f32), over: @Vector(n, f32), outside: f32) @Vector(n, f32) {
    const Many = @Vector(n, f32);
    const enough = lesser(n, over * @as(Many, @splat(SPARE)), @splat(2 * clay.mostOf(outside)));
    return ramp(n, spare / greater(n, enough, @splat(1e-9)), .{ 0, 1 });
}

/// How far inside of the solid it is this far from some voxels.
fn depthAt(comptime n: comptime_int, away: [3]@Vector(n, f32), under: anytype) @Vector(n, f32) {
    const Many = @Vector(n, f32);
    var near: [3]Many = undefined;
    for (&near, under.places(), away) |*to, v, off| to.* = v + @round(off);
    const at = melt.nearestTo(n, near);
    const nearest = under.valuesAt(at);
    // Deep in the solid all values are the same, and that is so nearly everywhere.
    const is_between = clay.isKnown(n, nearest, under.outside, under.inside);
    if (!@reduce(.Or, is_between)) return -nearest;
    // The nearest one alone would leave steps on what is thin. From there it goes on to the
    // next one, and not up from the one below, so that it is the same on both sides of a plane.
    var next = near;
    var parts: [2][3]Many = undefined;
    for (&next, &parts[0], &parts[1], away) |*to, *first, *second, off| {
        const rest = off - @round(off);
        to.* += @select(f32, rest < @as(Many, @splat(0)), @as(Many, @splat(-1)), @as(Many, @splat(1)));
        second.* = @abs(rest);
        first.* = @as(Many, @splat(1)) - second.*;
    }
    const voxels = [2][3]@Vector(n, u32){ at, melt.nearestTo(n, next) };
    var there = parts[0][0] * parts[0][1] * parts[0][2] * nearest;
    for (1..8) |corner| {
        const x, const y, const z = .{ corner >> 2, corner >> 1 & 1, corner & 1 };
        there += parts[x][0] * parts[y][1] * parts[z][2] * under.valuesAt(.{ voxels[x][0], voxels[y][1], voxels[z][2] });
    }
    return -@select(f32, is_between, there, nearest);
}

/// The plane of each tip of a round, as `clay.planesOf`. That finds which way the
/// surface faces, and this one how it lies.
pub fn planesOf(tips: []const Tip, sides: usize, facing: *[2]?[3]f32, surface: anytype) [Part.TIPS]?Plane {
    var planes: [Part.TIPS]?Plane = @splat(null);
    const levels = clay.planesOf(tips, sides, facing, surface);
    for (planes[0..tips.len], levels[0..tips.len], tips) |*plane, level, *tip| {
        const up = (level orelse continue).up;
        const axes: Axes = .init(up, tip.way);
        plane.* = surface.total(Fit, tip, tip.radius, Measure{ .up = up, .axes = axes }).plane(up, axes);
    }
    return planes;
}

/// How much a tip does where the surface is turned from its plane, by the cosine.
pub fn turned(comptime n: comptime_int, faces: @Vector(n, f32)) @Vector(n, f32) {
    return ramp(n, faces, OTHER_FACE) * faces;
}

/// What the tips of a side do to some voxels.
fn Lowering(comptime n: comptime_int) type {
    const zero: @Vector(n, f32) = @splat(0);
    return struct {
        down: @Vector(n, f32) = zero,
        /// How much of that is less than if the surface was level.
        tilted: @Vector(n, f32) = zero,
        /// Sums of the way up from the planes, and of how far the surface is over them.
        up: [3]@Vector(n, f32) = @splat(zero),
        over: @Vector(n, f32) = zero,
    };
}

/// The value of voxels after a round, and how much a pass is to do there, as
/// `clay.moved`.
pub fn moved(comptime n: comptime_int, tips: []const Tip, planes: []const ?Plane, laid: ?*const clay.Laid, at: [3]@Vector(n, f32), value: @Vector(n, f32), around: *const [3][2]@Vector(n, f32), under: anytype, outside: f32, inside: f32) [2]@Vector(n, f32) {
    const Many = @Vector(n, f32);
    const zero: Many = @splat(0);
    const one: Many = @splat(1);
    const share = clay.shareOf(n, tips, planes, laid != null, at, outside);
    const is_known = clay.isKnown(n, value, outside, inside);
    if (!@reduce(.Or, is_known)) return .{ value, share };
    const normal = clay.normalOf(n, around);
    // Each side by itself, so that rounding does the same to both.
    var sides: [2]Lowering(n) = @splat(.{});
    for (tips, planes, 0..) |*tip, found, i| {
        const plane = found orelse continue;
        const side = &sides[i % 2];
        const foot = clay.footOf(n, tip, at, value, &normal);
        const over = plane.heightOf(n, foot) * @as(Many, @splat(tip.radius));
        const faces = clay.dot(n, normal, clay.splat(n, plane.up));
        const own = @as(Many, @splat(tip.amount)) * ramp(n, over, .{ 0, @max(LEAST_HIGHEST, HIGHEST * tip.radius) }) * clay.falloff(n, clay.dot(n, foot, foot)) * turned(n, faces);
        side.down += own;
        side.tilted += own * (@as(Many, @splat(1)) - ramp(n, faces, OTHER_FACE));
        side.over += own * over;
        for (&side.up, plane.up) |*to, v| to.* += own * @as(Many, @splat(v));
    }
    const all = sides[0].down + sides[1].down;
    var down = @select(f32, is_known, all, zero);
    const tells = steepness(n, around);
    // It goes no deeper than to where the solid is as thin as a smooth brush leaves it, so
    // that a blade keeps its edge. How thick it is it finds halfway between straight in from
    // the surface and straight down from the planes. Next to an edge the first way goes out
    // through its end, and the other one into what gets thick there. A burr is thin as well,
    // but it goes, as there is a plate below the plane.
    if (@reduce(.Or, down > zero)) {
        var up: [3]Many = undefined;
        for (&up, sides[0].up, sides[1].up) |*to, a, b| to.* = a + b;
        up = unitOf(n, up);
        var halfway: [3]Many = undefined;
        for (&halfway, normal, up) |*to, a, b| to.* = a + b;
        halfway = unitOf(n, halfway);
        const over = (sides[0].over + sides[1].over) / greater(n, all, @splat(1e-9));
        const to_plane = lesser(n, over, @as(Many, @splat(REACH - melt.THIN)) - greater(n, value, zero));
        var below: [2][3]Many = undefined;
        for (&below[0], &below[1], normal, up, halfway) |*under_surface, *under_plane, a, b, c| {
            under_surface.* = -(value * a + c * @as(Many, @splat(melt.THIN)));
            under_plane.* = under_surface.* - b * to_plane;
        }
        // Under the plane it has to look only where it is thin.
        var free = freeOf(n, depthAt(n, below[0], under), over, outside);
        var is_burr = (free < one) & (down > zero);
        if (@reduce(.Or, is_burr)) {
            // What is past a gap there is no plate below a burr, but another blade. This one is
            // about THIN thick, so the gap begins that far down.
            for (melt.THIN..REACH) |steps| {
                const deep: Many = @splat(@as(f32, @floatFromInt(steps)) + 0.5);
                var near: [3]Many = undefined;
                for (&near, under.places(), normal, up) |*to, v, a, b| to.* = v - (value + one) * a - (deep - one) * b;
                is_burr &= (under.valuesAt(melt.nearestTo(n, near)) < zero) | (deep > to_plane + @as(Many, @splat(melt.THIN)));
            }
            free = @select(f32, is_burr, greater(n, free, freeOf(n, depthAt(n, below[1], under), over, outside)), free);
        }
        down *= tells * free;
        // What the other side has done in passing is not done again.
        if (laid) |both| down *= both.partAt(@This(), n, at, &normal);
    }
    // Where the surface stays, the distances to it do too: more passes would only round
    // the edges of what is flat already. But the middle of something thin faces neither way,
    // and comes nearer to a side that goes down. Left as it was, it would tell that there is
    // more to take off.
    const stays = is_known & (down == zero) & (tells > zero);
    const tilted = (sides[0].tilted + sides[1].tilted) / greater(n, all, @splat(1e-9));
    var bend = @as(Many, @splat(-6)) * value;
    for (around) |pair| bend += pair[0] + pair[1];
    bend = lesser(n, greater(n, bend, @splat(-WAVE)), @splat(WAVE));
    // Further off, a voxel may have a neighbor on one side of a plane and none on the other.
    const next_to = lesser(n, greater(n, @as(Many, @splat(2)) - @abs(value), zero), @splat(1));
    down += lesser(n, down * tilted * @as(Many, @splat(EVENS)), @splat(1.0 / 6.0)) * bend * next_to;
    return .{ lesser(n, value + down, @splat(outside)), @select(f32, stays, zero, share) };
}

const Model = @import("model.zig").Model;
const Brush = @import("model.zig").Brush;

/// What is below some planes, each of them a way of length 1 and how far it is along
/// that. The surface of the first few is rough.
const Body = struct {
    planes: []const [4]f32,
    rough: f32 = 0,
    rough_count: usize = 0,
    /// How close together its bumps are, in radians a voxel.
    bumps: f32 = 0.7,
    /// How far to both sides of y it is rough.
    rough_to: f32 = 1000,
    /// What is below either of the first two is in it.
    has_corner: bool = false,

    fn model(self: *const Body, size: [3]f32) !Model {
        var out: Model = try .create(testing.allocator, .u16, 3);
        errdefer out.deinit();
        const least = [3]f32{ -size[0], -size[1], -size[2] };
        try out.combineShape(&.{ .distances = &distances, .context = @constCast(self), .min = least, .max = size }, @splat(0), .@"union", 0);
        return out;
    }

    fn distances(shape: *const @import("model.zig").Shape, origin: *const [3]f32, step: f32, out: *[512]f32) callconv(.c) i32 {
        const self: *const Body = @ptrCast(@alignCast(shape.context.?));
        for (out, 0..) |*to, n| {
            var at = origin.*;
            for (&at, [3]usize{ n / 64, n / 8 % 8, n % 8 }) |*v, i| v.* += step * @as(f32, @floatFromInt(i));
            to.* = -1000;
            for (self.planes, 0..) |plane, i| {
                const rough = if (i < self.rough_count) self.rough * std.math.clamp((self.rough_to - @abs(at[1])) / 12, 0, 1) else 0;
                const bump = rough * (@sin(at[0] * self.bumps) + @sin((at[1] * 9 + at[0] * 2) / 7 * self.bumps)) / 2;
                const over = plane[0] * at[0] + plane[1] * at[1] + plane[2] * at[2] - plane[3] - bump;
                to.* = if (i == 1 and self.has_corner) @min(to.*, over) else @max(to.*, over);
            }
        }
        return 0;
    }
};

const TOP: [3]f32 = .{ 0, 0, 1 };

/// How far the surface is along one of the axes, seen from its end.
fn distanceTo(model: *const Model, from: [3]f32, way: [3]f32) !f32 {
    return if (try model.trace(from, way, 2000, .now)) |hit| hit.distance else error.TestUnexpectedResult;
}

fn heightAt(model: *const Model, x: f32, y: f32) !f32 {
    return 500 - try distanceTo(model, .{ x, y, 500 }, .{ 0, 0, -1 });
}

/// Follows the surface from -end to end of x, in so many dabs with a call for each.
fn stroke(model: *Model, brush: Brush, radius: f32, y: f32, end: f32, dabs: usize) !void {
    var from: ?[3]f32 = null;
    for (0..dabs + 1) |i| {
        const x = end * (2 * @as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(dabs)) - 1);
        const to = [3]f32{ x, y, try heightAt(model, x, y) };
        if (from) |a| try model.stroke(brush, &.{.{ .from = a, .to = to, .radius = radius }});
        from = to;
    }
    model.endStroke();
}

/// How far apart the highest and the lowest place are.
fn rangeOf(model: *const Model, half: [2]f32) !f32 {
    var ends = [2]f32{ 1000, -1000 };
    var x = -half[0];
    while (x <= half[0]) : (x += 1.5) {
        var y = -half[1];
        while (y <= half[1]) : (y += 1.5) {
            const height = try heightAt(model, x, y);
            ends = .{ @min(ends[0], height), @max(ends[1], height) };
        }
    }
    return ends[1] - ends[0];
}

test "a stroke makes a flat strip on a ball, and more of them come to an end" {
    var model: Model = try .create(testing.allocator, .u16, 3);
    defer model.deinit();
    const radius = 60;
    try model.combineShape(&.sphere(@splat(0), radius), @splat(0), .@"union", 0);
    try testing.expect(try rangeOf(&model, .{ 0, 8 }) > 0.5);
    var heights: [31]f32 = undefined;
    for (&heights, 0..) |*height, i| {
        if (i > 0) try stroke(&model, .{ .kind = .flatten, .strength = 0.5 }, 20, 0, 30, 12);
        height.* = try heightAt(&model, 0, 0);
        if (i > 0) try testing.expect(try rangeOf(&model, .{ 0, 8 }) < 0.1);
    }
    try testing.expect(heights[0] - heights[1] > 0.8);
    // A ball under a brush of this size stands no higher than this over the end of it.
    const most = radius - @sqrt(@as(f32, radius * radius - 20 * 20));
    try testing.expect(heights[0] - heights[30] < 0.7 * most);
    try testing.expect(heights[20] - heights[30] < 0.05);
}

test "a rough plate gets flat, and its border stays" {
    const plate: Body = .{ .planes = &.{ .{ 0, 0, 1, 0 }, .{ 0, 0, -1, 16 }, .{ 1, 0, 0, 40 }, .{ -1, 0, 0, 40 }, .{ 0, 1, 0, 40 }, .{ 0, -1, 0, 40 } }, .rough = 2, .rough_count = 1 };
    var ranges: [2]f32 = undefined;
    var drop: f32 = 0;
    for (&ranges, [_]Brush.Kind{ .flatten, .smooth }) |*range, kind| {
        var model = try plate.model(.{ 40, 40, 20 });
        defer model.deinit();
        try testing.expect(try rangeOf(&model, .{ 30, 30 }) > 3.5);
        for (0..3) |_| {
            var y: f32 = -38;
            while (y <= 38) : (y += 9.5) try stroke(&model, .{ .kind = kind, .strength = 0.5 }, 20, y, 39, 12);
        }
        range.* = try rangeOf(&model, .{ 30, 30 });
        if (kind == .smooth) continue;
        var x: f32 = -36;
        while (x <= 36) : (x += 3) {
            for ([2]f32{ -1, 1 }) |side| {
                try testing.expectApproxEqAbs(500 - 40, try distanceTo(&model, .{ side * 500, x, -6 }, .{ -side, 0, 0 }), 0.02);
                try testing.expectApproxEqAbs(500 - 40, try distanceTo(&model, .{ x, side * 500, -6 }, .{ 0, -side, 0 }), 0.02);
                for ([2]f32{ try heightAt(&model, side * 39, x), try heightAt(&model, x, side * 39) }) |height| drop = @max(drop, @abs(height - try heightAt(&model, 0, 0)));
            }
        }
    }
    try testing.expect(ranges[0] < 0.9);
    try testing.expect(ranges[0] < 0.7 * ranges[1]);
    // Up to its border, as far as the bumps let it.
    try testing.expect(drop < 1.3);
}

test "a blade keeps its edge and its other side" {
    // 10 thick, with an edge of 1 in 6 to each side, and rough from above.
    const long: f32 = @sqrt(37.0);
    var planes: [8][4]f32 = undefined;
    for ([2]f32{ 1, -1 }, 0..) |up, i| {
        planes[i * 3] = .{ 0, 0, up, 5 };
        for ([2]f32{ 1, -1 }, 1..) |side, k| planes[i * 3 + k] = .{ 0, side / long, up * 6 / long, 40 / long };
        planes[6 + i] = .{ up, 0, 0, 80 };
    }
    const blade: Body = .{ .planes = &planes, .rough = 2, .rough_count = 3, .rough_to = 38 };
    var model = try blade.model(.{ 80, 40, 8 });
    defer model.deinit();
    var before = try model.copy();
    defer before.deinit();
    for (0..4) |_| for ([_]f32{ -38, -30, -20, -10, 0, 10, 20, 30, 38 }) |y| {
        try stroke(&model, .{ .kind = .flatten }, 20, y, 60, 20);
    };
    try testing.expect(try rangeOf(&model, .{ 50, 9 }) < 0.4 * try rangeOf(&before, .{ 50, 9 }));
    var x: f32 = -50;
    while (x <= 50) : (x += 2) {
        for ([2]f32{ -1, 1 }) |side| {
            const from = [3]f32{ x, side * 500, -0.2 };
            const way = [3]f32{ 0, -side, 0 };
            try testing.expectApproxEqAbs(try distanceTo(&before, from, way), try distanceTo(&model, from, way), 0.1);
        }
        var y: f32 = -34;
        while (y <= 34) : (y += 4) {
            const from = [3]f32{ x, y, -500 };
            try testing.expectApproxEqAbs(try distanceTo(&before, from, TOP), try distanceTo(&model, from, TOP), 0.02);
        }
    }
}

test "a burr on the border of a very rough plate goes too" {
    // The burrs of the second one are only 3 wide, and a few of them may stay.
    for ([_]f32{ 0.7, 0.95 }) |bumps| {
        const plate: Body = .{ .planes = &.{ .{ 0, 0, 1, 0 }, .{ 0, 0, -1, 20 }, .{ 1, 0, 0, 60 }, .{ -1, 0, 0, 60 }, .{ 0, 1, 0, 40 }, .{ 0, -1, 0, 40 } }, .rough = 2.5, .rough_count = 1, .bumps = bumps };
        var model = try plate.model(.{ 60, 40, 24 });
        defer model.deinit();
        for (0..3) |_| for ([_]f32{ 39, -39, 34, -34, 25, -25, 12, -12, 0 }) |y| {
            try stroke(&model, .{ .kind = .flatten }, 24, y, 59, 20);
        };
        const middle = try heightAt(&model, 0, 0);
        var high: usize = 0;
        var x: f32 = -45;
        while (x <= 45) : (x += 1) {
            var y: f32 = -39;
            while (y <= 39) : (y += 1) high += @intFromBool(try heightAt(&model, x, y) > middle + 2);
        }
        try testing.expect(high <= @as(usize, if (bumps < 0.8) 0 else 20));
        x = -45;
        while (x <= 45) : (x += 1.5) for ([2]f32{ -1, 1 }) |side| {
            try testing.expectApproxEqAbs(500 - 40, try distanceTo(&model, .{ x, side * 500, -8 }, .{ 0, -side, 0 }), 0.02);
        };
    }
}

test "a high step goes down the same wherever the leaves lie" {
    var first: [11]f32 = undefined;
    for (0..8) |moved_by| {
        const up: f32 = @floatFromInt(moved_by);
        // A floor at 0, and next to it one at 14.
        const step: Body = .{ .planes = &.{ .{ 0, 0, 1, up }, .{ 0, 1, 0, 0 }, .{ 0, 0, 1, 14 + up }, .{ 0, 0, -1, 20 - up }, .{ 1, 0, 0, 60 }, .{ -1, 0, 0, 60 }, .{ 0, 1, 0, 40 }, .{ 0, -1, 0, 40 } }, .has_corner = true };
        var model = try step.model(.{ 60, 40, 40 });
        defer model.deinit();
        for (0..2) |_| try stroke(&model, .{ .kind = .flatten }, 24, -4, 40, 16);
        for (&first, 0..) |*height, i| {
            const here = try heightAt(&model, 0, -2.5 * @as(f32, @floatFromInt(i))) - up;
            if (moved_by == 0) height.* = here else try testing.expectApproxEqAbs(height.*, here, 0.02);
        }
    }
}

test "a slope that goes down gets no steps" {
    // It stands up from a floor, steeper than what goes down as fast as the level.
    const tilt = 55 * std.math.pi / 180.0;
    const slope: Body = .{ .planes = &.{ .{ 0, 0, 1, 0 }, .{ 0, -@sin(tilt), @cos(tilt), 25 * @sin(tilt) }, .{ 0, 0, -1, 10 }, .{ 1, 0, 0, 50 }, .{ -1, 0, 0, 50 }, .{ 0, 1, 0, 30 }, .{ 0, -1, 0, 50 } }, .has_corner = true, .rough = 0.3, .rough_count = 2, .bumps = 1.5 };
    var model = try slope.model(.{ 50, 50, 90 });
    defer model.deinit();
    for (0..10) |_| try stroke(&model, .{ .kind = .flatten, .strength = 0.5 }, 50, -38, 40, 16);
    var most: f32 = 0;
    for ([_]f32{ -8, 0, 7 }) |x| {
        // Bends that go up, down and up again within a few voxels.
        var bends: [3]f32 = @splat(0);
        var y: f32 = -22;
        while (y < 0) : (y += 1.5) {
            const mean = (try heightAt(&model, x, y - 1.5) + try heightAt(&model, x, y + 1.5)) / 2;
            bends = .{ bends[1], bends[2], (try heightAt(&model, x, y) - mean) * @cos(tilt) };
            if (bends[0] * bends[1] < 0 and bends[1] * bends[2] < 0) most = @max(most, @min(@abs(bends[0]), @abs(bends[1]), @abs(bends[2])));
        }
    }
    try testing.expect(most < 0.03);
}

test "a blade that is rubbed for long gets no hollow next to its edge" {
    const long: f32 = @sqrt(37.0);
    for ([2]f32{ 0, 2 }) |rough| {
        const blade: Body = .{ .planes = &.{ .{ 0, 0, 1, 5 }, .{ 0, 1 / long, 6 / long, 40 / long }, .{ 0, 0, -1, 5 }, .{ 0, 1 / long, -6 / long, 40 / long }, .{ 0, -1, 0, 40 }, .{ 1, 0, 0, 60 }, .{ -1, 0, 0, 60 } }, .rough = rough, .rough_count = 2, .rough_to = 38 };
        var model = try blade.model(.{ 60, 40, 8 });
        defer model.deinit();
        for (0..12) |_| for ([_]f32{ -10, 0, 10, 20, 30, 38 }) |y| try stroke(&model, .{ .kind = .flatten }, 20, y, 50, 20);
        // It goes down all the way to the edge, or to the bumps that stay next to that.
        const end: f32 = if (rough == 0) 36 else 24;
        var y: f32 = -4;
        while (y < end) : (y += 2) try testing.expect(try heightAt(&model, 0, y) > try heightAt(&model, 0, y + 2) + 0.04);
    }
}

/// Follows both faces of a blade that lies in the plane z = 0 from -end to end of x, in one
/// stroke or in one for each.
fn strokeBoth(model: *Model, pairs: bool, radius: f32, y: f32, end: f32, dabs: usize) !void {
    for (0..if (pairs) 1 else 2) |face| {
        const up: f32 = if (face == 0) 1 else -1;
        var from: ?[3]f32 = null;
        for (0..dabs + 1) |i| {
            const x = end * (2 * @as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(dabs)) - 1);
            const to = [3]f32{ x, y, up * (500 - try distanceTo(model, .{ x, y, 500 * up }, .{ 0, 0, -up })) };
            if (from) |a| {
                const pair = [2]Dab{ .{ .from = a, .to = to, .radius = radius }, .{ .from = .{ a[0], a[1], -a[2] }, .to = .{ to[0], to[1], -to[2] }, .radius = radius } };
                try model.stroke(.{ .kind = .flatten, .pairs = pairs }, pair[0..if (pairs) 2 else 1]);
            }
            from = to;
        }
        model.endStroke();
    }
}

/// How far the two faces of a blade are apart, and how far up the upper one is.
fn thicknessAt(model: *const Model, x: f32, y: f32) ![2]f32 {
    const up = try heightAt(model, x, y);
    return .{ up - try distanceTo(model, .{ x, y, -500 }, TOP) + 500, up };
}

test "a blade that is cut from both faces for long stays whole, up to its edge" {
    // 20 thick, with slopes of 30 degrees down to 5 at its edges.
    const flat, const steep = .{ @sqrt(0.75), 0.5 };
    const slope = 2.5 * flat + 30 * steep;
    const blade: Body = .{ .planes = &.{
        .{ 0, 0, 1, 10 },            .{ 0, 0, -1, 10 },            .{ 0, steep, flat, slope }, .{ 0, steep, -flat, slope },
        .{ 0, -steep, flat, slope }, .{ 0, -steep, -flat, slope }, .{ 1, 0, 0, 60 },           .{ -1, 0, 0, 60 },
        .{ 0, 1, 0, 30 },            .{ 0, -1, 0, 30 },
    } };
    for ([2]bool{ true, false }) |pairs| {
        var model = try blade.model(.{ 60, 30, 10 });
        defer model.deinit();
        for (0..8) |_| for ([_]f32{ 22, 16, -22, -16 }) |y| try strokeBoth(&model, pairs, 34, y, 30, 8);
        var values: picovdb.Accessor = .init(&model.file, &model.file.grids.items[0]);
        var x: f32 = -20;
        while (x <= 20) : (x += 2) {
            var y: f32 = -29;
            while (y <= 29) : (y += 1) {
                const thick, const up = try thicknessAt(&model, x, y);
                try testing.expect(thick > @as(f32, if (@abs(y) > 27) 3.6 else 3.9));
                if (@abs(y) > 24) continue;
                // It has come down to that, and the voxels in its middle know it.
                try testing.expect(thick < 5);
                const deep = @min(up, thick - up, 3);
                try testing.expectApproxEqAbs(-deep, values.getValue(.{ @round(x), @round(y), 0 }), 0.1);
            }
        }
    }
}

test "two blades that lie close together stay whole" {
    // The one below is so near that what is looked for under a plane lies in it.
    for ([_]f32{ 1, 1.5, 2.5 }) |gap| {
        const upper: Body = .{ .planes = &.{ .{ 0, 0, 1, gap / 2 + 6 }, .{ 0, 0, -1, -gap / 2 }, .{ 1, 0, 0, 40 }, .{ -1, 0, 0, 40 }, .{ 0, 1, 0, 20 }, .{ 0, -1, 0, 20 } } };
        const lower: Body = .{ .planes = &.{ .{ 0, 0, 1, -gap / 2 }, .{ 0, 0, -1, gap / 2 + 6 }, .{ 1, 0, 0, 40 }, .{ -1, 0, 0, 40 }, .{ 0, 1, 0, 20 }, .{ 0, -1, 0, 20 } } };
        var model = try upper.model(.{ 40, 20, 9 });
        defer model.deinit();
        var other = try lower.model(.{ 40, 20, 9 });
        defer other.deinit();
        try model.combine(&other, &.{}, .@"union", 0);
        // Over its border, which bends the plane down into it.
        for (0..10) |_| for ([_]f32{ 12, -12 }) |y| try strokeBoth(&model, true, 14, y, 38, 12);
        var x: f32 = -34;
        while (x <= 34) : (x += 2) {
            var y: f32 = -16;
            while (y <= 16) : (y += 2) {
                const thick = try heightAt(&model, x, y) - gap / 2;
                try testing.expect(thick > 3.7);
            }
        }
    }
}

test "the bumps of a thin blade go down on both faces" {
    // Its thinnest places are as thin as it may get.
    const blade: Body = .{ .planes = &.{ .{ 0, 0, 1, 4 }, .{ 0, 0, -1, 4 }, .{ 1, 0, 0, 40 }, .{ -1, 0, 0, 40 }, .{ 0, 1, 0, 30 }, .{ 0, -1, 0, 30 } }, .rough = 2, .rough_count = 2 };
    for ([2]bool{ true, false }) |pairs| {
        var model = try blade.model(.{ 40, 30, 6 });
        defer model.deinit();
        for (0..5) |_| for ([_]f32{ -16, 0, 16 }) |y| try strokeBoth(&model, pairs, 20, y, 30, 12);
        var x: f32 = -20;
        while (x <= 20) : (x += 1) {
            var y: f32 = -10;
            while (y <= 10) : (y += 1) {
                const thick, _ = try thicknessAt(&model, x, y);
                try testing.expect(thick > 3.95 and thick < 4.5);
            }
        }
    }
}

test "two faces that go down together leave enough between them" {
    const outside = 3;
    var spare: f32 = 0;
    while (spare < 4) : (spare += 0.1) {
        var over: f32 = 0;
        while (over < 8) : (over += 0.1) {
            const down = clay.mostOf(outside) * @min(over / LEAST_HIGHEST, 1) * freeOf(1, @splat(spare), @splat(over), outside)[0];
            try testing.expect(2 * down <= spare + 1e-4);
        }
    }
}

test "it makes the same of a ball in a wide band, and in a narrow one" {
    var heights: [3]f32 = undefined;
    for (&heights, [_]f32{ 3, 2, 12 }) |*height, band| {
        var model: Model = try .create(testing.allocator, .f32, band);
        defer model.deinit();
        try model.combineShape(&.sphere(@splat(0), 40), @splat(0), .@"union", 0);
        for (0..3) |_| try stroke(&model, .{ .kind = .flatten, .strength = 0.5 }, 20, 0, 24, 12);
        height.* = try heightAt(&model, 0, 0);
    }
    try testing.expect(heights[0] < 38);
    for (heights[1..]) |height| try testing.expectApproxEqAbs(heights[0], height, 0.02);
}

test "the ridge between two flat sides stays sharp, and the corner of two walls" {
    // The surface turns by so many degrees, up or down.
    for ([_]f32{ 40, 90, -60, -90 }) |angle| {
        const half = @abs(angle) * std.math.pi / 360.0;
        const sides = [2][4]f32{ .{ 0, @sin(half), @cos(half), 0 }, .{ 0, -@sin(half), @cos(half), 0 } };
        const ends = [_][4]f32{ .{ 1, 0, 0, 70 }, .{ -1, 0, 0, 70 }, .{ 0, 1, 0, 50 }, .{ 0, -1, 0, 50 }, .{ 0, 0, -1, 50 } };
        const roof: Body = .{ .planes = &(sides ++ ends), .has_corner = angle < 0 };
        var model = try roof.model(.{ 70, 50, 60 });
        defer model.deinit();
        for (0..4) |_| for ([2]f32{ -14, 14 }) |y| try stroke(&model, .{ .kind = .flatten, .strength = 0.5 }, 24, y, 50, 20);
        var x: f32 = -30;
        while (x <= 30) : (x += 5) {
            try testing.expectApproxEqAbs(0, try heightAt(&model, x, 0), 0.1);
            for ([2]f32{ -10, 10 }) |y| try testing.expectApproxEqAbs(-10 * @tan(half) * std.math.sign(angle), try heightAt(&model, x, y), 0.1);
        }
    }
}

test "the number of dabs makes little difference, and a weaker brush does less" {
    var heights: [6]f32 = undefined;
    for (&heights, [_]usize{ 1, 6, 40, 160, 40, 40 }, [_]f32{ 0.5, 0.5, 0.5, 0.5, 0.2, 1 }) |*height, dabs, strength| {
        var model: Model = try .create(testing.allocator, .u16, 3);
        defer model.deinit();
        try model.combineShape(&.capsule(.{ -80, 0, 0 }, .{ 80, 0, 0 }, 40), @splat(0), .@"union", 0);
        try stroke(&model, .{ .kind = .flatten, .strength = strength }, 20, 0, 60, dabs);
        height.* = try heightAt(&model, 0, 0);
    }
    for (heights[0..4]) |height| try testing.expectApproxEqAbs(heights[2], height, 0.05);
    try testing.expect(heights[4] > heights[2] + 0.3 and heights[2] > heights[5] + 0.1);
}

test "a flat side stays as it is, up to its border" {
    var model: Model = try .create(testing.allocator, .u16, 3);
    defer model.deinit();
    try model.combineShape(&.box(@splat(0), .{ 60, 40, 10 }, 0), @splat(0), .@"union", 0);
    var before = try model.copy();
    defer before.deinit();
    for ([_]f32{ 0, 30, 39 }) |y| try stroke(&model, .{ .kind = .flatten }, 16, y, 59, 20);
    var values: [2]picovdb.Accessor = undefined;
    for (&values, [_]*const Model{ &before, &model }) |*to, own| to.* = .init(&own.file, &own.file.grids.items[0]);
    for (0..124) |x| for (0..84) |y| for (0..24) |z| {
        const at = [3]i32{ @as(i32, @intCast(x)) - 62, @as(i32, @intCast(y)) - 42, @as(i32, @intCast(z)) - 12 };
        const was = values[0].getValue(at);
        if (@abs(was) < 1.5) try testing.expectEqual(was, values[1].getValue(at));
    };
}

test "a blade between two sides gets flat on both, as with a stroke on each" {
    var left: [2]f32 = undefined;
    for (&left, [_]bool{ false, true }) |*thick, pairs| {
        // Two balls make a round blade, which stands in the plane between the sides.
        var model: Model = try .create(testing.allocator, .u16, 3);
        defer model.deinit();
        try model.combineShape(&.sphere(.{ 90, 0, 0 }, 97), @splat(0), .@"union", 0);
        try model.combineShape(&.sphere(.{ -90, 0, 0 }, 97), @splat(0), .intersect, 0);
        var last: ?[2]f32 = null;
        for (0..13) |i| {
            const y = @as(f32, @floatFromInt(i)) * 3 - 18;
            const to = [2]f32{ 100 - try distanceTo(&model, .{ 100, y, 0 }, .{ -1, 0, 0 }), y };
            if (last) |from| {
                const dab: Dab = .{ .from = .{ from[0], from[1], 0 }, .to = .{ to[0], to[1], 0 }, .radius = 20 };
                const other: Dab = .{ .from = .{ -from[0], from[1], 0 }, .to = .{ -to[0], to[1], 0 }, .radius = 20 };
                try model.stroke(.{ .kind = .flatten, .strength = 0.5, .pairs = pairs }, if (pairs) &.{ dab, other } else &.{dab});
            }
            last = to;
        }
        thick.* = 14 - (200 - try distanceTo(&model, .{ 100, 0, 0 }, .{ -1, 0, 0 }) - try distanceTo(&model, .{ -100, 0, 0 }, .{ 1, 0, 0 }));
    }
    try testing.expect(left[0] > 0.5);
    try testing.expectApproxEqAbs(2 * left[0], left[1], 0.02);
}

test "a wide brush leaves no groove between two strokes" {
    var model: Model = try .create(testing.allocator, .u16, 3);
    defer model.deinit();
    try model.combineShape(&.sphere(@splat(0), 160), @splat(0), .@"union", 0);
    for ([_]f32{ -25, 25 }) |y| try stroke(&model, .{ .kind = .flatten, .strength = 0.5 }, 100, y, 50, 8);
    var heights: [101]f32 = undefined;
    for (&heights, 0..) |*height, i| height.* = try heightAt(&model, 0, @as(f32, @floatFromInt(i)) - 50);
    try testing.expect(heights[50] < 155);
    for (heights[0..61], heights[20..81], heights[40..]) |a, middle, b| try testing.expect((a + b) / 2 - middle < 0.05);
}

test "two sides flatten as much as one, wherever they meet" {
    const radius = 60;
    // The way of one side, from the plane between them: on it, next to it, across it, and only
    // up to it.
    for ([_][2][2]f32{
        .{ .{ 0, -30 }, .{ 0, 30 } },
        .{ .{ 4, -30 }, .{ 4, 30 } },
        .{ .{ 9, -30 }, .{ 9, 30 } },
        .{ .{ -36, 0 }, .{ 36, 0 } },
        .{ .{ -30, -12 }, .{ 30, 12 } },
        .{ .{ -36, 0 }, .{ 0, 0 } },
    }) |way| {
        var models: [2]Model = .{ try .create(testing.allocator, .u16, 3), try .create(testing.allocator, .u16, 3) };
        defer for (&models) |*model| model.deinit();
        const dabs = 24;
        for (&models, [_]bool{ false, true }) |*model, pairs| {
            try model.combineShape(&.sphere(@splat(0), radius), @splat(0), .@"union", 0);
            var last: ?[3]f32 = null;
            for (0..dabs + 1) |i| {
                const part = @as(f32, @floatFromInt(i)) / dabs;
                var to: [3]f32 = undefined;
                for (to[0..2], way[0], way[1]) |*v, a, b| v.* = a + (b - a) * part;
                to[2] = try heightAt(model, to[0], to[1]);
                if (last) |from| {
                    var pair: [2]Dab = @splat(.{ .from = from, .to = to, .radius = 20 });
                    pair[1].from[0] = -from[0];
                    pair[1].to[0] = -to[0];
                    try model.stroke(.{ .kind = .flatten, .strength = 0.5, .pairs = pairs }, pair[0..if (pairs) 2 else 1]);
                }
                last = to;
            }
            model.endStroke();
        }
        var most: [2]f32 = @splat(0);
        for (0..41) |a| for (0..27) |b| {
            const x: f32 = @floatFromInt(a);
            const y = @as(f32, @floatFromInt(b)) * 3 - 39;
            const round = @sqrt(@max(radius * radius - x * x - y * y, 0));
            const height = try heightAt(&models[1], x, y);
            try testing.expectEqual(height, try heightAt(&models[1], -x, y));
            const one = @min(try heightAt(&models[0], x, y), try heightAt(&models[0], -x, y));
            // Nowhere is there more left than one of them would leave.
            try testing.expect(height - one < 0.2);
            for (&most, [2]f32{ one, height }) |*to, v| to.* = @max(to.*, round - v);
        };
        // Two that cross each make a facet of their own.
        try testing.expect(most[0] > 1 and most[1] < 1.3 * most[0]);
    }
}
