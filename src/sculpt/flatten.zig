//! The flatten brush. It lowers what is above a plane through the surface under the
//! brush, as a scraper does. The bumps of a scan and the curve of a ball become a flat
//! facet. Two facets meet in a sharp edge, as surface that faces another way doesn't
//! count for a plane. The brush never fills a hollow, as that would also pull out the
//! walls next to it.
//!
//! The brush goes in rounds of tips, as in clay.zig, and lowers the surface more the
//! further it goes. Each tip fits its plane to the surface within its radius, so the
//! plane is steady on rough ground and follows the form of the solid.
//!
//! The plane bends along the stroke as the surface does. A flat plane would lower the
//! back of a limb with each stroke, without end. With the bend, strokes over the same
//! place stop once the strip under them is flat across its width. They also hardly dig a
//! hollow deeper, as a tip leaves alone what is below it. See HOLLOW.
//!
//! Next to a ridge or a step, the surface has two levels. One plane through both would be
//! tilted and cut into the lower one. So each tip fits its plane twice, and the second
//! time only to the surface near the first plane. That leaves one of the levels. If there
//! is too little surface near the first plane, the tip keeps that plane. A tip also does
//! less if much of what it would lower isn't part of its fit and lies on one side of it.

const std = @import("std");
const testing = std.testing;
const any_brush = @import("../any_brush.zig");
const picovdb = @import("../picovdb.zig");
const lesser = picovdb.lesser;
const greater = picovdb.greater;
const clay = @import("clay.zig");
const melt = @import("melt.zig");
const curves = @import("curve.zig");
const Curve = curves.Curve;
const Tip = clay.Tip;
const Part = clay.Part;
const Dab = @import("../model.zig").Dab;

/// The surface goes down faster the higher it is over the plane, up to this height, as a
/// part of the radius. With a lower limit, all of a round form under a wide brush would
/// go down at the same speed, and the edge of the brush would leave a groove.
const HIGHEST = 0.08;
/// The least that this height can be, in voxels, for a small brush.
const LEAST_HIGHEST = 4;
/// How far a stroke of full strength would lower a place that stays at least HIGHEST over
/// the plane, as a multiple of HIGHEST. A stroke does less, as each tip goes by the
/// height that the tips before it have left.
const RATE = 4;
/// Surface counts for a plane only if the cosine of the angle between its normal and
/// `Plane.up` is more than this. Level surface counts most. Steeper surface is another
/// face.
const SAME_FACE = 0.87;
/// How far from the previous plane the surface still counts for a fit, in radii. The
/// first number is for the first fit, which starts from the level that clay.zig finds. It
/// takes in both levels of a low ridge, so that the ridge goes down. The second number
/// leaves only the surface around the plane of the first fit.
const WINDOWS = [2]f32{ 0.8, 0.16 };
/// The least that a window can be, in voxels, for a small brush.
const LEAST_WINDOW = 4;
/// How much of the surface under a tip its plane has to fit. This is the weight of the
/// fit, divided by the sum of that weight and the part of `Fit.left_out` that counts by
/// ONE_SIDE. Up to the first number the tip does nothing, and from the second on it does
/// its full amount. At the foot of a wall, a plane halfway between floor and wall fits
/// little, and would cut into both.
const FITTED = [2]f32{ 0.4, 0.7 };
/// Surface that the fit left out counts in full for FITTED if its mean place is at least
/// this far from the middle of the tip, in radii. The nearer that place is to the middle,
/// the less the surface counts. A wall lies on one side of the tip, so it counts. The
/// bumps of a rough plate lie all around the tip, and the walls of a valley on both sides
/// of it. They have to go down, so they count little or not at all.
const ONE_SIDE = 0.2;
/// Two values of the cosine that SAME_FACE explains, for how much a tip lowers the
/// surface. Up to the first the surface stays, and between the two it goes down slower
/// the steeper it is. The border of a plate and the sides of a bump are in between.
const OTHER_FACE = [2]f32{ 0.5, 0.8 };
/// How far the middle of a tip can be over a place of the surface, along the normal of
/// that place, in radii. From the first number on the place stays, and up to the second
/// it goes down at full speed. The plane of a tip on the wall of a hollow runs below the
/// bottom, but the tip is over the bottom, so the bottom stays. Without this, each stroke
/// would dig the hollow deeper. The top of a bump is over the tips next to it, so it goes
/// down. With a smaller first number, the walls of a flat valley go down too slowly, and
/// its floor sinks a little with each stroke.
const HOLLOW = [2]f32{ 0.35, 0 };
/// Where OTHER_FACE or HOLLOW slows a tip down, small waves would grow into steps, as
/// their steeper sides go down slower. The normals of the voxels show too little of
/// such short waves. So a voxel that goes down there also moves toward the mean of its
/// six neighbors. It moves by up to this, times how far it goes down, times the sum of
/// its differences to them.
const SMOOTHING = 2;
/// The sum of those differences counts only up to this, in voxels. A small wave stays
/// below it. An edge is above it, so it moves little and stays sharp.
const WAVE = 0.25;
/// The length of the gradient of the values, which is 1 for exact distances. Up to the
/// first, a voxel tells nothing about the surface, and from the second on it counts in
/// full. In the edge of a blade the values rise on both sides of a voxel, so the gradient
/// is short.
const SLOPES = [2]f32{ 0.4, 0.8 };
/// How far the plane is raised, as a part of the radius. No plane fits a strip on a small
/// ball exactly, so without this each stroke would lower it further.
const RAISE = 0.004;
/// How much the fit resists a tilt or a bend of the plane, as a part of the weight of the
/// surface. Without this, a plane on a narrow ridge could tilt to either side.
const STIFFNESS = 0.00005;
/// The surface goes down at full speed where the `spare` of `freeOf` is at least this
/// many times the height over the plane, or at least twice `clay.furthestInRound`. For
/// two faces that go down in the same round, 2 would be enough. But where little is left
/// to lower, one voxel would then go down and the next one not, which makes dents in thin
/// parts.
const SPARE = 6;
/// The furthest that the brush looks down into the solid from a voxel, in voxels. Only
/// the leaves around the leaf of that voxel are at hand, and they end 8 voxels past it.
const REACH = 7;

/// Returns the parts of a flatten stroke, as `clay.partsOf` does for clay.
pub fn partsOf(dabs: []const Dab, sides: usize, curve: Curve, strength: f32, outside: f32, last: [2]?clay.End) clay.Parts {
    const amount: clay.Amount = .{ .of_radius = strength * RATE * HIGHEST, .least = strength * RATE * LEAST_HIGHEST };
    return .{ .dabs = dabs, .sides = sides, .curve = curve, .amount = amount, .most = clay.furthestInRound(outside), .last = last };
}

/// What a tip flattens the surface to: a plane that can bend along the stroke. Lengths
/// are in radii, from the middle of the tip.
pub const Plane = struct {
    /// The direction that the surface faces.
    up: [3]f32,
    axes: Axes,
    /// The height of the plane is the sum of the terms of `axes`, each times one of
    /// these.
    factors: [4]f32,
    /// How much of its amount the tip does, from 0 to 1. See FITTED.
    share: f32 = 1,

    /// Returns how high some places are over the plane.
    fn heightOf(self: *const Plane, comptime n: comptime_int, places: [3]@Vector(n, f32)) @Vector(n, f32) {
        var height = clay.dot(n, places, clay.splat(n, self.up));
        for (self.axes.termsOf(n, places), self.factors) |term, factor| height -= term * @as(@Vector(n, f32), @splat(factor));
        return height;
    }
};

/// Two directions along a surface, at right angles.
const Axes = struct {
    along: [3]f32,
    across: [3]f32,
    /// Whether `along` is the direction of the stroke. A tap has none.
    has_direction: bool,

    /// `way` is the direction of the stroke, or zeros.
    fn init(up: [3]f32, way: [3]f32) Axes {
        var self: Axes = .{ .along = undefined, .across = undefined, .has_direction = true };
        self.across = unit(cross(up, way)) orelse across: {
            self.has_direction = false;
            break :across unit(cross(up, if (@abs(up[0]) < 0.6) .{ 1, 0, 0 } else .{ 0, 1, 0 })).?;
        };
        self.along = cross(self.across, up);
        return self;
    }

    /// Returns the terms of a plane at some places: 1, how far each place is along and
    /// across, and the square of how far it is along, for the bend.
    fn termsOf(self: *const Axes, comptime n: comptime_int, places: [3]@Vector(n, f32)) [4]@Vector(n, f32) {
        const along = clay.dot(n, places, clay.splat(n, self.along));
        const across = clay.dot(n, places, clay.splat(n, self.across));
        return .{ @splat(1), along, across, along * along };
    }
};

fn cross(a: [3]f32, b: [3]f32) [3]f32 {
    return .{ a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0] };
}

/// Returns the direction of a vector, or null if it is too short to have one.
fn unit(v: [3]f32) ?[3]f32 {
    const length = @sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    return if (length > 1e-3) .{ v[0] / length, v[1] / length, v[2] / length } else null;
}

/// Sums over the surface around a tip.
const Fit = struct {
    /// Each place has five numbers: the terms of `Axes.termsOf`, and its height. This has
    /// the sum of the product of every two of them, as whole numbers like those of
    /// `clay.Sums`. Only `products[i][j]` with `i <= j` is filled, as the order of the
    /// two makes no difference. The plane with the least squares follows from these sums.
    products: [5][5]i64 = @splat(@splat(0)),
    /// The weight of the surface that the tip would lower although it is neither level
    /// with the plane nor near it. See FITTED.
    left_out: i64 = 0,
    /// The sums of how far that surface is along and across from the middle of the tip,
    /// in radii, each times its weight. Its mean place follows from them. See ONE_SIDE.
    left_out_at: [2]i64 = @splat(0),

    /// A plane through the middle of the surface, and how rough the surface is: the root
    /// of the mean square of its heights over the plane, in radii.
    const Result = struct { plane: Plane, rough: f32 };

    /// Returns null if there is too little surface.
    fn result(self: *const Fit, up: [3]f32, axes: Axes) ?Result {
        var rows: [5][5]f64 = undefined;
        for (&rows, 0..) |*row, i| for (row, 0..) |*to, j| {
            to.* = @as(f64, @floatFromInt(self.products[@min(i, j)][@max(i, j)])) / clay.Sums.ONE;
        };
        const weight = rows[0][0];
        if (weight < 0.5) return null;
        const count: usize = if (axes.has_direction) 4 else 3;
        for (1..count) |i| rows[i][i] += STIFFNESS * weight;
        for (0..count) |i| for (0..5) |j| {
            const times = rows[j][i] / rows[i][i];
            if (j != i) for (&rows[j], rows[i]) |*to, v| {
                to.* -= times * v;
            };
        };
        var factors: [4]f32 = @splat(0);
        var squares = rows[4][4];
        for (factors[0..count], 0..) |*factor, i| {
            const own = rows[i][4] / rows[i][i];
            factor.* = @floatCast(own);
            if (i > 0) squares -= STIFFNESS * weight * own * own;
        }
        const along: f64 = @floatFromInt(self.left_out_at[0]);
        const across: f64 = @floatFromInt(self.left_out_at[1]);
        const on_one_side = @sqrt(along * along + across * across) / ONE_SIDE;
        const left_out = @min(@as(f64, @floatFromInt(self.left_out)), on_one_side) / clay.Sums.ONE;
        const share = ramp(1, @splat(@floatCast(weight / (weight + left_out))), FITTED)[0];
        return .{
            .plane = .{ .up = up, .axes = axes, .factors = factors, .share = share },
            .rough = @floatCast(@sqrt(@max(squares, 0) / weight)),
        };
    }
};

/// Adds voxels to the fit of a tip. This is a `measure` for `clay.Surface.total`.
const Measure = struct {
    /// Surface counts by how close it is to this plane, and how level with it.
    near: Plane,
    /// Surface that is further from the plane than this doesn't count, in radii.
    window: f32,

    /// Adds n voxels to the fit of a tip. `under` is an `Under` of clay.zig. It has the
    /// values around the voxels, which `depthAt` needs.
    pub fn add(self: Measure, comptime n: comptime_int, fit: *Fit, tip: *const Tip, at: [3]@Vector(n, f32), value: @Vector(n, f32), around: *const [3][2]@Vector(n, f32), under: anytype) void {
        const Many = @Vector(n, f32);
        const zero: Many = @splat(0);
        const one: Many = @splat(1);
        const here = one - @abs(value);
        if (!@reduce(.Or, here > zero)) return;
        const normal = clay.normalOf(n, around);
        const foot = clay.footOf(n, tip, at, value, &normal);
        const weight = greater(n, here, zero) * Curve.wide.at(n, clay.dot(n, foot, foot)) * steepness(n, around);
        if (!@reduce(.Or, weight > zero)) return;
        const cosine = clay.dot(n, normal, clay.splat(n, self.near.up));
        const faces = ramp(n, cosine, .{ SAME_FACE, 1 });
        const over = self.near.heightOf(n, foot);
        const rest = greater(n, one - over * over / @as(Many, @splat(self.window * self.window)), zero);
        const inside = rest * rest;
        const left_out = weight * @select(f32, over > zero, (one - faces) * (one - inside) * ramp(n, cosine, OTHER_FACE) * cosine, zero);
        fit.left_out += clay.Sums.sumOf(n, left_out);
        const terms = self.near.axes.termsOf(n, foot);
        for (&fit.left_out_at, terms[1..3]) |*sum, away| sum.* += clay.Sums.sumOf(n, left_out * away);
        // A part that is too thin to go down doesn't count. It would stay rough, and the
        // plane next to it would get lower with each stroke.
        var below: [3]Many = undefined;
        for (&below, normal) |*to, v| to.* = -(v * (value + @as(Many, @splat(melt.THIN))));
        const counted = weight * faces * inside * freeOf(n, depthAt(n, below, under), one, under.outside);
        if (!@reduce(.Or, counted > zero)) return;
        const numbers = terms ++ .{clay.dot(n, foot, clay.splat(n, self.near.up))};
        for (&fit.products, numbers, 0..) |*sums, a, i| {
            for (sums[i..], numbers[i..]) |*sum, b| sum.* += clay.Sums.sumOf(n, counted * a * b);
        }
    }
};

/// Returns how far a value is on the way from the first end to the second, from 0 to 1.
fn ramp(comptime n: comptime_int, value: @Vector(n, f32), ends: [2]f32) @Vector(n, f32) {
    const Many = @Vector(n, f32);
    return lesser(n, greater(n, (value - @as(Many, @splat(ends[0]))) / @as(Many, @splat(ends[1] - ends[0])), @splat(0)), @splat(1));
}

/// Returns the directions of some vectors.
fn unitOf(comptime n: comptime_int, v: [3]@Vector(n, f32)) [3]@Vector(n, f32) {
    const length = greater(n, @sqrt(clay.dot(n, v, v)), @splat(1e-9));
    return .{ v[0] / length, v[1] / length, v[2] / length };
}

/// Returns how much voxels tell about the surface next to them, from 0 to 1 over SLOPES.
fn steepness(comptime n: comptime_int, around: *const [3][2]@Vector(n, f32)) @Vector(n, f32) {
    var slope: [3]@Vector(n, f32) = undefined;
    for (&slope, around) |*to, pair| to.* = (pair[1] - pair[0]) * @as(@Vector(n, f32), @splat(0.5));
    return ramp(n, @sqrt(clay.dot(n, slope, slope)), SLOPES);
}

/// Returns how much of the way down the surface goes, from 0 to 1. `spare` is how much of
/// the solid is left below a depth of melt.THIN, and `over` is how high the surface is
/// over the plane, both in voxels. The other face may go down in the same round, so each
/// face takes at most half of `spare`.
fn freeOf(comptime n: comptime_int, spare: @Vector(n, f32), over: @Vector(n, f32), outside: f32) @Vector(n, f32) {
    const Many = @Vector(n, f32);
    const enough = lesser(n, over * @as(Many, @splat(SPARE)), @splat(2 * clay.furthestInRound(outside)));
    return ramp(n, spare / greater(n, enough, @splat(1e-9)), .{ 0, 1 });
}

/// Returns how deep in the solid the places are that lie `away` from the voxels of a row,
/// in voxels. The depth is negative outside, and at most as large as the band is deep.
fn depthAt(comptime n: comptime_int, away: [3]@Vector(n, f32), under: anytype) @Vector(n, f32) {
    const Many = @Vector(n, f32);
    var near: [3]Many = undefined;
    for (&near, under.places(), away) |*to, v, off| to.* = v + @round(off);
    const at = melt.nearestTo(n, near);
    const nearest = under.valuesAt(at);
    // At an end of the band the nearest value will do. That is so nearly everywhere.
    const is_between = clay.isKnown(n, nearest, under.outside, under.inside);
    if (!@reduce(.Or, is_between)) return -nearest;
    // The nearest value alone would leave steps on thin parts, so this takes the value
    // between voxels. It goes from the nearest voxel to the next one, and not from the
    // lower one up, so that the result is the same on both sides of a mirror plane.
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

/// Returns the plane of each tip of a round. The parameters are as for `clay.planesOf`,
/// and so is what null means. That function finds the direction that the surface faces,
/// and the level to start from. The fits find the height, the tilts, and the bend.
pub fn planesOf(tips: []const Tip, sides: usize, facing: *[2]?[3]f32, surface: anytype) [Part.TIPS]?Plane {
    var planes: [Part.TIPS]?Plane = @splat(null);
    const levels = clay.planesOf(tips, sides, facing, surface);
    for (planes[0..tips.len], levels[0..tips.len], tips) |*plane, found, *tip| {
        const level = found orelse continue;
        var fitted: Plane = .{ .up = level.up, .axes = .init(level.up, tip.direction), .factors = .{ level.height / tip.radius, 0, 0, 0 } };
        var rough: f32 = 0;
        // The first plane can lie between two levels, with too little surface near it for
        // the second fit. The tip then keeps the first plane.
        for (WINDOWS) |window| {
            const measure: Measure = .{ .near = fitted, .window = @max(window, LEAST_WINDOW / tip.radius) };
            const result = surface.total(Fit, tip, tip.radius, measure).result(fitted.up, fitted.axes) orelse break;
            fitted = result.plane;
            rough = result.rough;
            plane.* = fitted;
        }
        // The rougher the surface is, the lower the plane goes. Otherwise the last bumps
        // would take many strokes.
        if (plane.*) |*to| to.factors[0] += RAISE - rough;
    }
    return planes;
}

/// What some tips do to some voxels.
fn Lowering(comptime n: comptime_int) type {
    const zero: @Vector(n, f32) = @splat(0);
    return struct {
        /// How far the surface goes down, in voxels.
        down: @Vector(n, f32) = zero,
        /// Like `down`, but what each tip adds is multiplied by how much OTHER_FACE and
        /// HOLLOW slow that tip down there, from 0 to 1.
        slowed: @Vector(n, f32) = zero,
        /// Sums of the `up` of the planes, and of how high the surface is over them, each
        /// times what the tip does.
        up: [3]@Vector(n, f32) = @splat(zero),
        over: @Vector(n, f32) = zero,
    };
}

/// Returns the values of n voxels after a round, and how much a pass does there, as
/// `clay.moved` does for clay.
pub fn moved(comptime n: comptime_int, part: *const Part, tips: []const Tip, planes: []const ?Plane, at: [3]@Vector(n, f32), value: @Vector(n, f32), around: *const [3][2]@Vector(n, f32), under: anytype, outside: f32, inside: f32) [2]@Vector(n, f32) {
    const Many = @Vector(n, f32);
    const zero: Many = @splat(0);
    const one: Many = @splat(1);
    const share = clay.shareOf(n, part.curve, tips, planes, at, outside);
    const is_known = clay.isKnown(n, value, outside, inside);
    if (!@reduce(.Or, is_known)) return .{ value, share };
    const normal = clay.normalOf(n, around);
    // Adds up each side on its own, so that rounding does the same to both.
    var sides: [2]Lowering(n) = @splat(.{});
    var first: usize = 0;
    while (first < tips.len) : (first += part.sides) {
        const found = planes[first..][0..part.sides];
        // What the tip of each side does, how high the surface is over its plane, and
        // how much of its speed is left by OTHER_FACE and HOLLOW.
        var own: [2]Many = @splat(zero);
        var over: [2]Many = @splat(zero);
        var speed: [2]Many = @splat(zero);
        for (tips[first..][0..part.sides], found, 0..) |*tip, plane, i| {
            const to = &(plane orelse continue);
            const foot = clay.footOf(n, tip, at, value, &normal);
            over[i] = to.heightOf(n, foot) * @as(Many, @splat(tip.radius));
            const faces = clay.dot(n, normal, clay.splat(n, to.up));
            const middle_over = faces * @as(Many, @splat(to.factors[0])) - clay.dot(n, normal, foot);
            speed[i] = ramp(n, faces, OTHER_FACE) * ramp(n, middle_over, HOLLOW);
            own[i] = @as(Many, @splat(tip.amount * to.share)) * ramp(n, over[i], .{ 0, @max(LEAST_HIGHEST, HIGHEST * tip.radius) }) * part.curve.at(n, clay.dot(n, foot, foot)) * faces * speed[i];
        }
        const shares = curves.sharesOf(n, own, tips[first].as_one);
        for (sides[0..part.sides], found, 0..) |*side, plane, i| {
            const down = own[i] * shares[i];
            side.down += down;
            side.slowed += down * (one - speed[i]);
            side.over += down * over[i];
            for (&side.up, (plane orelse continue).up) |*to, v| to.* += down * @as(Many, @splat(v));
        }
    }
    const all = sides[0].down + sides[1].down;
    var down = @select(f32, is_known, all, zero);
    const tells = steepness(n, around);
    // The surface stops where the solid is melt.THIN thick, so that a blade keeps its
    // edge. The thickness is measured in the direction halfway between straight in from
    // the surface and straight down from the planes. Next to an edge, straight in leads
    // out through the end of the blade, and straight down leads to where the blade gets
    // thicker. A burr is thin as well, but it goes down, as there is a plate below the
    // plane.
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
        // Only where the solid is thin does it matter what is below the plane.
        var free = freeOf(n, depthAt(n, below[0], under), over, outside);
        var is_burr = (free < one) & (down > zero);
        if (@reduce(.Or, is_burr)) {
            // If there is a gap on the way down, the solid below the gap is another
            // blade, and not the plate that a burr stands on. The solid above the gap is
            // about THIN thick, so the search for a gap starts that far down.
            for (melt.THIN..REACH) |steps| {
                const deep: Many = @splat(@as(f32, @floatFromInt(steps)) + 0.5);
                var near: [3]Many = undefined;
                for (&near, under.places(), normal, up) |*to, v, a, b| to.* = v - (value + one) * a - (deep - one) * b;
                is_burr &= (under.valuesAt(melt.nearestTo(n, near)) < zero) | (deep > to_plane + @as(Many, @splat(melt.THIN)));
            }
            free = @select(f32, is_burr, greater(n, free, freeOf(n, depthAt(n, below[1], under), over, outside)), free);
        }
        down *= tells * free;
    }
    // Where the surface stays, the distances stay too. More passes would only round the
    // edges of what is flat already. The middle of a thin part does need the passes: it
    // faces neither way, and gets nearer to a side that goes down. With its old distance
    // the part would look thicker than it is.
    const stays = is_known & (down == zero) & (tells > zero);
    const slowed = (sides[0].slowed + sides[1].slowed) / greater(n, all, @splat(1e-9));
    var bend = @as(Many, @splat(-6)) * value;
    for (around) |pair| bend += pair[0] + pair[1];
    bend = lesser(n, greater(n, bend, @splat(-WAVE)), @splat(WAVE));
    // Only voxels next to the surface count. Further off, a voxel on one side of a mirror
    // plane may have a neighbor with a distance where its mirror image has none.
    const next_to = lesser(n, greater(n, @as(Many, @splat(2)) - @abs(value), zero), @splat(1));
    down += lesser(n, down * slowed * @as(Many, @splat(SMOOTHING)), @splat(1.0 / 6.0)) * bend * next_to;
    return .{ lesser(n, value + down, @splat(outside)), @select(f32, stays, zero, share) };
}

const Model = @import("../model.zig").Model;
const Brush = any_brush.Brush;

/// The solid below some planes. Each plane is a direction with a length of 1, and how far
/// the plane is along it. The first few planes are rough.
const Body = struct {
    planes: []const [4]f32,
    rough: f32 = 0,
    rough_count: usize = 0,
    /// How close together the bumps are, in radians per voxel.
    bumps: f32 = 0.7,
    /// The planes are rough up to this far from y = 0.
    rough_to: f32 = 1000,
    /// If the solid is below either of the first two planes, and not only below both.
    has_corner: bool = false,

    fn model(self: *const Body, size: [3]f32) !Model {
        var out: Model = try .create(testing.allocator, .u16, 3);
        errdefer out.deinit();
        const least = [3]f32{ -size[0], -size[1], -size[2] };
        try out.combineShape(&.{ .distances = &distances, .context = @constCast(self), .min = least, .max = size }, @splat(0), .@"union", 0);
        return out;
    }

    fn distances(shape: *const @import("../model.zig").Shape, origin: *const [3]f32, step: f32, out: *[512]f32) callconv(.c) i32 {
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

/// How far the surface is from a point in one direction.
fn distanceTo(model: *const Model, from: [3]f32, way: [3]f32) !f32 {
    return if (try model.trace(from, way, 2000, .now)) |hit| hit.distance else error.TestUnexpectedResult;
}

fn heightAt(model: *const Model, x: f32, y: f32) !f32 {
    return 500 - try distanceTo(model, .{ x, y, 500 }, .{ 0, 0, -1 });
}

/// Strokes along the surface from x = -end to x = end, with one call for each dab.
fn stroke(model: *Model, brush: Brush, radius: f32, y: f32, end: f32, dabs: usize) !void {
    var from: ?[3]f32 = null;
    for (0..dabs + 1) |i| {
        const x = end * (2 * @as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(dabs)) - 1);
        const to = [3]f32{ x, y, try heightAt(model, x, y) };
        if (from) |a| try any_brush.stroke(model, brush, &.{.{ .from = a, .to = to, .radius = radius }});
        from = to;
    }
    model.endStroke();
}

/// How far apart the highest and the lowest place are, up to `half` from the middle.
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
    // How high the top of the ball is over the end of the brush.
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
    // Next to the border the plate is nearly as low as in the middle.
    try testing.expect(drop < 1.3);
}

test "a blade keeps its edge and its other side" {
    // 10 thick, with slopes of 1 in 6 down to an edge on each side, and rough on top.
    const long: f32 = @sqrt(37.0);
    var planes: [8][4]f32 = undefined;
    for ([2]f32{ 1, -1 }, 0..) |up, i| {
        planes[i * 3] = .{ 0, 0, up, 5 };
        for ([2]f32{ 1, -1 }, 1..) |side, k| planes[i * 3 + k] = .{ 0, side / long, up * 6 / long, 40 / long };
        planes[6 + i] = .{ up, 0, 0, 40 };
    }
    const blade: Body = .{ .planes = &planes, .rough = 2, .rough_count = 3, .rough_to = 38 };
    var model = try blade.model(.{ 40, 40, 8 });
    defer model.deinit();
    var before = try model.copy();
    defer before.deinit();
    for (0..4) |_| for ([_]f32{ -38, -30, -20, -10, 0, 10, 20, 30, 38 }) |y| {
        try stroke(&model, .{ .kind = .flatten }, 20, y, 30, 10);
    };
    try testing.expect(try rangeOf(&model, .{ 20, 9 }) < 0.4 * try rangeOf(&before, .{ 20, 9 }));
    var x: f32 = -20;
    while (x <= 20) : (x += 2) {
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
    // The burrs of the second plate are only 3 voxels wide, and a few of them may stay.
    for ([_]f32{ 0.7, 0.95 }) |bumps| {
        const plate: Body = .{ .planes = &.{ .{ 0, 0, 1, 0 }, .{ 0, 0, -1, 20 }, .{ 1, 0, 0, 40 }, .{ -1, 0, 0, 40 }, .{ 0, 1, 0, 40 }, .{ 0, -1, 0, 40 } }, .rough = 2.5, .rough_count = 1, .bumps = bumps };
        var model = try plate.model(.{ 40, 40, 24 });
        defer model.deinit();
        for (0..3) |_| for ([_]f32{ 39, -39, 34, -34, 25, -25, 12, -12, 0 }) |y| {
            try stroke(&model, .{ .kind = .flatten }, 24, y, 39, 13);
        };
        const middle = try heightAt(&model, 0, 0);
        var high: usize = 0;
        var x: f32 = -25;
        while (x <= 25) : (x += 1) {
            var y: f32 = -39;
            while (y <= 39) : (y += 1) high += @intFromBool(try heightAt(&model, x, y) > middle + 2);
        }
        try testing.expect(high <= @as(usize, if (bumps < 0.8) 0 else 11));
        x = -25;
        while (x <= 25) : (x += 1.5) for ([2]f32{ -1, 1 }) |side| {
            try testing.expectApproxEqAbs(500 - 40, try distanceTo(&model, .{ x, side * 500, -8 }, .{ 0, -side, 0 }), 0.02);
        };
    }
}

test "a high step goes down the same wherever the leaves lie" {
    var first: [11]f32 = undefined;
    for (0..8) |moved_by| {
        const up: f32 = @floatFromInt(moved_by);
        // A floor, and next to it one that is 14 higher.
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
    // The slope rises from a floor. It is so steep that it goes down slower than level
    // surface.
    const tilt = 55 * std.math.pi / 180.0;
    const slope: Body = .{ .planes = &.{ .{ 0, 0, 1, 0 }, .{ 0, -@sin(tilt), @cos(tilt), 25 * @sin(tilt) }, .{ 0, 0, -1, 10 }, .{ 1, 0, 0, 50 }, .{ -1, 0, 0, 50 }, .{ 0, 1, 0, 30 }, .{ 0, -1, 0, 50 } }, .has_corner = true, .rough = 0.3, .rough_count = 2, .bumps = 1.5 };
    var model = try slope.model(.{ 50, 50, 90 });
    defer model.deinit();
    for (0..10) |_| try stroke(&model, .{ .kind = .flatten, .strength = 0.5 }, 50, -38, 40, 16);
    var most: f32 = 0;
    for ([_]f32{ -8, 0, 7 }) |x| {
        // Bends that go up, down and up again within a few voxels, or the other way
        // around.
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
        const blade: Body = .{ .planes = &.{ .{ 0, 0, 1, 5 }, .{ 0, 1 / long, 6 / long, 40 / long }, .{ 0, 0, -1, 5 }, .{ 0, 1 / long, -6 / long, 40 / long }, .{ 0, -1, 0, 40 }, .{ 1, 0, 0, 40 }, .{ -1, 0, 0, 40 } }, .rough = rough, .rough_count = 2, .rough_to = 38 };
        var model = try blade.model(.{ 40, 40, 8 });
        defer model.deinit();
        for (0..12) |_| for ([_]f32{ -10, 0, 10, 20, 30, 38 }) |y| try stroke(&model, .{ .kind = .flatten }, 20, y, 35, 14);
        // The height falls all the way to the edge, or to the bumps that stay next to it.
        const end: f32 = if (rough == 0) 36 else 24;
        var y: f32 = -4;
        while (y < end) : (y += 2) try testing.expect(try heightAt(&model, 0, y) > try heightAt(&model, 0, y + 2) + 0.04);
    }
}

/// Strokes along both faces of a blade in the plane z = 0, from x = -end to x = end: in
/// one stroke with pairs of dabs, or in one stroke for each face.
fn strokeBoth(model: *Model, pairs: bool, radius: f32, y: f32, end: f32, dabs: usize) !void {
    for (0..if (pairs) 1 else 2) |face| {
        const up: f32 = if (face == 0) 1 else -1;
        var from: ?[3]f32 = null;
        for (0..dabs + 1) |i| {
            const x = end * (2 * @as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(dabs)) - 1);
            const to = [3]f32{ x, y, up * (500 - try distanceTo(model, .{ x, y, 500 * up }, .{ 0, 0, -up })) };
            if (from) |a| {
                const pair = [2]Dab{ .{ .from = a, .to = to, .radius = radius }, .{ .from = .{ a[0], a[1], -a[2] }, .to = .{ to[0], to[1], -to[2] }, .radius = radius } };
                try any_brush.stroke(model, .{ .kind = .flatten, .pairs = pairs }, pair[0..if (pairs) 2 else 1]);
            }
            from = to;
        }
        model.endStroke();
    }
}

/// How thick a blade is, and how high its upper face is.
fn thicknessAt(model: *const Model, x: f32, y: f32) ![2]f32 {
    const up = try heightAt(model, x, y);
    return .{ up - try distanceTo(model, .{ x, y, -500 }, TOP) + 500, up };
}

test "a blade that is cut from both faces for long stays whole, up to its edge" {
    // 20 thick, with slopes of 30 degrees that leave 5 at its edges.
    const flat, const steep = .{ @sqrt(0.75), 0.5 };
    const slope = 2.5 * flat + 30 * steep;
    const blade: Body = .{ .planes = &.{
        .{ 0, 0, 1, 10 },            .{ 0, 0, -1, 10 },            .{ 0, steep, flat, slope }, .{ 0, steep, -flat, slope },
        .{ 0, -steep, flat, slope }, .{ 0, -steep, -flat, slope }, .{ 1, 0, 0, 50 },           .{ -1, 0, 0, 50 },
        .{ 0, 1, 0, 30 },            .{ 0, -1, 0, 30 },
    } };
    for ([2]bool{ true, false }) |pairs| {
        var model = try blade.model(.{ 50, 30, 10 });
        defer model.deinit();
        for (0..8) |_| for ([_]f32{ 22, 16, -22, -16 }) |y| try strokeBoth(&model, pairs, 34, y, 22.5, 6);
        var values: picovdb.Accessor = .init(&model.file, &model.file.grids.items[0]);
        var x: f32 = -14;
        while (x <= 14) : (x += 2) {
            var y: f32 = -29;
            while (y <= 29) : (y += 1) {
                const thick, const up = try thicknessAt(&model, x, y);
                try testing.expect(thick > @as(f32, if (@abs(y) > 27) 3.6 else 3.9));
                if (@abs(y) > 24) continue;
                // The blade is about THIN thick now, and the distances in its middle fit
                // that.
                try testing.expect(thick < 5);
                const deep = @min(up, thick - up, 3);
                try testing.expectApproxEqAbs(-deep, values.getValue(.{ @round(x), @round(y), 0 }), 0.1);
            }
        }
    }
}

test "a blade stays whole above a plate that is close to it" {
    // The search below a plane of the blade ends in the plate. But the blade isn't a burr
    // of that plate, as there is a gap between them.
    for ([_]f32{ 1, 1.5, 2.5 }) |gap| {
        const blade: Body = .{ .planes = &.{ .{ 0, 0, 1, 6 }, .{ 0, 0, -1, 0 }, .{ 1, 0, 0, 24 }, .{ -1, 0, 0, 24 }, .{ 0, 1, 0, 20 }, .{ 0, -1, 0, 20 } }, .rough = 1.5, .rough_count = 1 };
        const plate: Body = .{ .planes = &.{ .{ 0, 0, 1, -gap }, .{ 0, 0, -1, gap + 12 }, .{ 1, 0, 0, 24 }, .{ -1, 0, 0, 24 }, .{ 0, 1, 0, 20 }, .{ 0, -1, 0, 20 } } };
        var model = try blade.model(.{ 24, 20, 16 });
        defer model.deinit();
        var other = try plate.model(.{ 24, 20, 16 });
        defer other.deinit();
        try model.combine(&other, &.{}, .@"union", 0);
        for (0..6) |_| for ([_]f32{ 17, -17, 8, -8 }) |y| try stroke(&model, .{ .kind = .flatten }, 10, y, 20, 8);
        var x: f32 = -18;
        while (x <= 18) : (x += 2) {
            var y: f32 = -18;
            while (y <= 18) : (y += 2) try testing.expect(try heightAt(&model, x, y) > 3.4);
        }
    }
}

test "the bumps of a thin blade go down on both faces" {
    // The thinnest places are THIN thick, so they can't go down.
    const blade: Body = .{ .planes = &.{ .{ 0, 0, 1, 4 }, .{ 0, 0, -1, 4 }, .{ 1, 0, 0, 28 }, .{ -1, 0, 0, 28 }, .{ 0, 1, 0, 30 }, .{ 0, -1, 0, 30 } }, .rough = 2, .rough_count = 2 };
    for ([2]bool{ true, false }) |pairs| {
        var model = try blade.model(.{ 28, 30, 6 });
        defer model.deinit();
        for (0..5) |_| for ([_]f32{ -16, 0, 16 }) |y| try strokeBoth(&model, pairs, 20, y, 20, 8);
        var x: f32 = -10;
        while (x <= 10) : (x += 1) {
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
            const down = clay.furthestInRound(outside) * @min(over / LEAST_HIGHEST, 1) * freeOf(1, @splat(spare), @splat(over), outside)[0];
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
    // How many degrees the surface turns by: over a ridge, or below zero in a corner.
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

test "a sharper brush flattens a narrower strip" {
    // With more strength each of them gets down to its plane, over about the same width.
    var last: f32 = 0;
    for ([_]?[2]f32{ .{ 0, 0 }, .{ 0.5, 1.0 / 6.0 }, null }) |points| {
        var model: Model = try .create(testing.allocator, .u16, 3);
        defer model.deinit();
        try model.combineShape(&.capsule(.{ -80, 0, 0 }, .{ 80, 0, 0 }, 40), @splat(0), .@"union", 0);
        try stroke(&model, .{ .kind = .flatten, .strength = 0.1, .curve = points }, 20, 0, 60, 40);
        var width: f32 = 0;
        while (@sqrt(1600 - width * width) - try heightAt(&model, 0, width) > 0.1) width += 0.1;
        try testing.expect(40 - try heightAt(&model, 0, 0) > 0.3);
        try testing.expect(width > last);
        last = width;
    }
}

/// A plate with a flat top at z = 0, and a box on it.
fn plateWithBox(center: [3]f32, half: [3]f32) !Model {
    var model: Model = try .create(testing.allocator, .u16, 3);
    errdefer model.deinit();
    try model.combineShape(&.box(.{ 0, 0, -20 }, .{ 50, 50, 20 }, 0), @splat(0), .@"union", 0);
    try model.combineShape(&.box(center, half, 0), @splat(0), .@"union", 0);
    return model;
}

/// Returns the least and the greatest height across y = 0, up to `end` from x = 0.
fn heightsAcross(model: *const Model, end: f32) ![2]f32 {
    var ends = [2]f32{ 1000, -1000 };
    var x = -end;
    while (x <= end) : (x += 1) {
        const height = try heightAt(model, x, 0);
        ends = .{ @min(ends[0], height), @max(ends[1], height) };
    }
    return ends;
}

test "a high ridge goes down, and the floor next to it stays" {
    // One plane through the floor and the top of the ridge would be tilted. It would cut
    // into the floor on one side, and leave a thin blade of the ridge on the other.
    var model = try plateWithBox(.{ 0, 0, 0 }, .{ 4, 50, 10 });
    defer model.deinit();
    for (0..10) |_| try stroke(&model, .{ .kind = .flatten }, 15, 0, 24, 24);
    const ends = try heightsAcross(&model, 15);
    try testing.expect(ends[0] > -5);
    try testing.expect(ends[1] < 0);
}

test "strokes over a place where a ridge was don't dig" {
    // The strokes that lower the ridge leave a shallow hollow in the floor next to it.
    var model = try plateWithBox(.{ 0, 0, 0 }, .{ 4, 50, 8 });
    defer model.deinit();
    for (0..12) |_| try stroke(&model, .{ .kind = .flatten }, 15, 0, 24, 24);
    const ends = try heightsAcross(&model, 15);
    try testing.expect(ends[0] > -4);
    try testing.expect(ends[1] < 0);
}

test "a stroke along a low ridge lowers it to the floor" {
    // The first window has to reach from the top of the ridge to the floor. With a
    // smaller one the ridge would stay.
    var model = try plateWithBox(.{ 0, 0, 0 }, .{ 50, 4, 5 });
    defer model.deinit();
    for (0..4) |_| try stroke(&model, .{ .kind = .flatten }, 15, 0, 24, 24);
    for ([_]f32{ -12, -8, -4, 0, 4, 8, 12 }) |y| {
        try testing.expectApproxEqAbs(0, try heightAt(&model, 0, y), 1.6);
    }
}

test "a stroke next to a step leaves the floor, and one above it leaves both levels" {
    for ([_]f32{ -6, 6 }, [_][]const f32{ &.{ -14, -8, -2 }, &.{ -14, -8, -2, 2, 8, 14 } }) |y, places| {
        var model = try plateWithBox(.{ 0, 25, 0 }, .{ 50, 25, 8 });
        defer model.deinit();
        for (0..6) |_| try stroke(&model, .{ .kind = .flatten }, 15, y, 24, 24);
        for (places) |to| try testing.expectApproxEqAbs(@as(f32, if (to < 0) 0 else 8), try heightAt(&model, 0, to), 1);
    }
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
        // What is in both balls is a blade with round faces, in the plane between the
        // sides.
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
                try any_brush.stroke(&model, .{ .kind = .flatten, .strength = 0.5, .pairs = pairs }, if (pairs) &.{ dab, other } else &.{dab});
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

test "two sides flatten about as much as one, and more where they cross" {
    const radius = 60;
    // The path of one side, from and to an x and a y. The plane between the sides is at
    // x = 0. The paths go along it, next to it, across it, and only up to it.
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
                    try any_brush.stroke(model, .{ .kind = .flatten, .strength = 0.5, .pairs = pairs }, pair[0..if (pairs) 2 else 1]);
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
            // Nowhere do two sides leave more than one side would.
            try testing.expect(height - one < 0.2);
            for (&most, [2]f32{ one, height }) |*to, v| to.* = @max(to.*, round - v);
        };
        // Sides that cross come by twice, but go no deeper than their planes.
        const crosses = way[0][0] != way[1][0];
        try testing.expect(most[0] > 1 and most[1] < @as(f32, if (crosses) 1.7 else 1.3) * most[0]);
    }
}

test "steep bumps go down" {
    // The sides of these bumps are so steep that little surface counts for a plane.
    for ([_]f32{ 0.25, 0.6 }, [_]f32{ 5, 3 }) |bumps, rough| {
        const plate: Body = .{ .planes = &.{ .{ 0, 0, 1, 0 }, .{ 0, 0, -1, 20 }, .{ 1, 0, 0, 60 }, .{ -1, 0, 0, 60 }, .{ 0, 1, 0, 40 }, .{ 0, -1, 0, 40 } }, .rough = rough, .rough_count = 1, .bumps = bumps };
        var model = try plate.model(.{ 60, 40, 24 });
        defer model.deinit();
        const before = try rangeOf(&model, .{ 12, 10 });
        for (0..4) |_| try stroke(&model, .{ .kind = .flatten, .strength = 0.5 }, 25, 0, 28, 12);
        try testing.expect(try rangeOf(&model, .{ 12, 10 }) < 0.5 * before);
    }
}

test "a stroke along a valley lowers both of its walls" {
    const slope = 30 * std.math.pi / 180.0;
    const valley: Body = .{ .planes = &.{ .{ 0, @sin(slope), @cos(slope), 0 }, .{ 0, -@sin(slope), @cos(slope), 0 }, .{ 0, 0, -1, 20 }, .{ 1, 0, 0, 50 }, .{ -1, 0, 0, 50 }, .{ 0, 1, 0, 40 }, .{ 0, -1, 0, 40 } }, .has_corner = true };
    var model = try valley.model(.{ 50, 40, 30 });
    defer model.deinit();
    const before = [2]f32{ try heightAt(&model, 0, -5), try heightAt(&model, 0, 5) };
    try stroke(&model, .{ .kind = .flatten, .strength = 0.5 }, 20, 0, 24, 16);
    for ([2]f32{ -5, 5 }, before) |y, height| try testing.expect(height - try heightAt(&model, 0, y) > 1);
}

test "taps take a knob off a plate" {
    var model: Model = try .create(testing.allocator, .u16, 3);
    defer model.deinit();
    try model.combineShape(&.box(.{ 0, 0, -15 }, .{ 50, 50, 15 }, 0), @splat(0), .@"union", 0);
    try model.combineShape(&.sphere(@splat(0), 12.5), @splat(0), .@"union", 0);
    for (0..4) |_| {
        const at = [3]f32{ 0, 0, try heightAt(&model, 0, 0) };
        try any_brush.stroke(&model, .{ .kind = .flatten, .strength = 0.5 }, &.{.{ .from = at, .to = at, .radius = 25 }});
        model.endStroke();
    }
    try testing.expectApproxEqAbs(0, try heightAt(&model, 0, 0), 1);
}
