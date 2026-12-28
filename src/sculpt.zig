//! Brushes to sculpt a model with. They are made only of what `Model` offers to any tool:
//! `changeSurface`, `moveSurface`, `toolOf`, and tracing. So an app can leave this file
//! out, or have brushes of its own beside these.

const std = @import("std");
const Allocator = std.mem.Allocator;
const models = @import("model.zig");
const Model = models.Model;
const Dab = models.Dab;
const Motion = models.Motion;
const Area = @import("area.zig").Area;
const Eight = @import("area.zig").Eight;
const Jobs = @import("jobs.zig").Jobs;
const PASSES = @import("redistance.zig").PASSES;
const smooth = @import("sculpt/smooth.zig");
const melt = @import("sculpt/melt.zig");
const clay = @import("sculpt/clay.zig");
const flatten = @import("sculpt/flatten.zig");
const move = @import("sculpt/move.zig");
const Curve = @import("sculpt/curve.zig").Curve;

comptime {
    std.debug.assert(clay.FURTHEST_IN_PART <= models.FURTHEST_SOURCE);
}

/// What a stroke does to the surface.
pub const Brush = struct {
    kind: Kind,
    /// How strong the brush is. What it means depends on `kind`:
    /// - `smooth`: how much one call smooths, from 0 to 1.
    /// - `move`: how far the surface follows the brush, from 0 to 1.
    /// - `clay`: how thick the layer is, from -1 to 1. At 1, each pass over a
    ///   flat surface adds about 0.3 of the radius along its middle. Below 0,
    ///   the brush digs.
    /// - `flatten`: how fast the surface gets flat, from 0 to 1.
    ///
    /// The strength and the radius can change from call to call, for example
    /// with the pressure of a pen. The `clay` and `flatten` brushes work as they
    /// move. If you hold one still, it soon stops changing the surface.
    strength: f32 = 1,
    /// Whether the dabs come in pairs, as for a mirrored stroke. The first dab
    /// of each pair is for one side, and the second is for the other. Work out
    /// the mirrored dabs yourself. The plane between the sides can be anywhere.
    /// If one side has nothing to do, give its dab a radius of 0.
    ///
    /// Where both sides overlap and go the same way, they do about as much as
    /// one side alone, and leave no crease. Where the sides of a `clay` or
    /// `flatten` brush cross, each does its own part, so a `clay` stroke
    /// straight across the middle lays about twice as much. For a `smooth`
    /// brush, the result is the same as without pairs.
    ///
    /// If the solid and the dabs are mirror images across the plane x = 0, so
    /// is the result. Across another plane, the sides can differ by a small
    /// part of a voxel. A `smooth` brush with a radius over 12 voxels is an
    /// exception: next to small detail, its sides can differ by about a voxel
    /// after one call, and by more after many.
    pairs: bool = false,
    /// How the strength of a `move`, `clay`, or `flatten` brush falls from its
    /// middle to its edge. The two numbers, each from 0 to 1, raise it in
    /// between: the first mostly at about half the radius, and the second
    /// mostly at about 0.7 of it. Zeros give a narrow brush that acts mostly in
    /// its middle. Ones give a wide brush that stays strong until close to its
    /// edge. A `smooth` brush ignores it.
    ///
    /// To draw the curve, let s be the square of the distance from the middle,
    /// in radii, and a and b the two numbers. The part of the strength that is
    /// left there is `(1 - s)^4 + 4 a s (1 - s)^3 + 6 b s^2 (1 - s)^2`.
    ///
    /// If it is null, `clay` and `flatten` use 1 and 2/3, and `move` uses 1/2
    /// and 1/6.
    curve: ?[2]f32 = null,

    pub const Kind = enum {
        /// Removes ridges and fills dents that are narrower than about half its
        /// radius, a little more with each call. With a radius of 12 voxels or
        /// less, it only evens out detail that is a few voxels wide.
        smooth,
        /// Drags the surface from one end of a dab to the other.
        move,
        /// Adds a layer to the surface, or digs one off if `strength` is
        /// negative. It fills hollows before it raises what is already high,
        /// and adds another layer each time it passes. Use it to sculpt.
        clay,
        /// Lowers what stands out from the surface under the brush, and never
        /// fills a hollow. A stroke leaves a strip that is flat across its
        /// width and follows the surface along its length. On a ball, the strip
        /// is still round from end to end. Clear edges stay sharp. Next to a
        /// step or a high ridge, the brush flattens only one of the two levels,
        /// so a stroke along the top of the ridge leaves it as it is. To take
        /// it down, stroke across it with a radius of at least twice its width
        /// and twice its height.
        flatten,
    };

    /// Returns the number of sides, which is also how many dabs belong together.
    pub fn sides(self: *const Brush) usize {
        return if (self.pairs) 2 else 1;
    }

    /// Returns the curve of the brush, or the default of its kind.
    pub fn curveOf(self: *const Brush) Curve {
        return if (self.curve) |points| .init(points) else if (self.kind == .move) .round else .wide;
    }

    /// Returns whether the strength and the curve are in range. The curve of a
    /// `smooth` brush can be anything.
    fn isValid(self: *const Brush) bool {
        if (self.curve) |points| switch (self.kind) {
            .move, .clay, .flatten => for (points) |v| {
                if (!(v >= 0 and v <= 1)) return false;
            },
            .smooth => {},
        };
        const least: f32 = if (self.kind == .clay) -1 else 0;
        return self.strength >= least and self.strength <= 1;
    }
};

/// Returns the file that implements a clay or flatten brush. These two turn dabs
/// into tips. A tip is the brush at one place.
pub fn TipBrush(comptime kind: Brush.Kind) type {
    return switch (kind) {
        .clay => clay,
        .flatten => flatten,
        else => unreachable,
    };
}

/// What the brushes keep from one call of a stroke to the next.
pub const Sculptor = struct {
    /// The way of a move brush, while `Model.isMoving`.
    path: move.Path = .{},
    /// The end of a clay or flatten stroke so far, for each side of the brush.
    /// A dab that starts there continues the stroke. Null for a side that the
    /// stroke isn't on.
    tip_ends: [2]?clay.End = @splat(null),
    /// What a smooth brush finds out about the surface under it.
    melt: melt.Melt = .{},
    /// The dabs that `withBothSides` returns.
    pairs: std.ArrayList(Dab) = .empty,
    /// The dabs of a move brush. Short ones that its path joins to one leg are
    /// one dab here.
    swept: std.ArrayList(Dab) = .empty,

    pub fn deinit(self: *Sculptor, gpa: Allocator) void {
        self.path.deinit(gpa);
        self.melt.deinit(gpa);
        self.pairs.deinit(gpa);
        self.swept.deinit(gpa);
    }

    pub fn endStroke(self: *Sculptor, gpa: Allocator) void {
        self.tip_ends = @splat(null);
        // It holds memory for each leaf under a wide brush.
        self.melt.deinit(gpa);
        self.melt = .{};
    }

    /// Returns a copy of the dabs, with the other dab of the pair in place of
    /// each one that has a radius of 0. Two equal dabs do as much as one.
    fn withBothSides(self: *Sculptor, gpa: Allocator, dabs: []const Dab) Allocator.Error![]const Dab {
        self.pairs.clearRetainingCapacity();
        try self.pairs.appendSlice(gpa, dabs);
        for (self.pairs.items, 0..) |*dab, i| if (dab.radius == 0) {
            dab.* = dabs[i ^ 1];
        };
        return self.pairs.items;
    }
};

/// Applies a brush along some dabs. Call it each time the pointer moves,
/// and call `Model.endStroke` when it lifts. All calls until then are one step to
/// undo.
///
/// A `smooth` brush treats the dabs of a call as one shape. The other brushes
/// take them in order and go on from the last call. So pass the path since then, and
/// start it exactly where the last dab ended. If you trace that point
/// again, a `clay` brush that is held still adds another layer with each
/// call.
///
/// The number of dabs that a path is cut into makes little difference. A
/// dab of a `clay` or `flatten` brush can be at most 256 times as long as
/// its radius, and so can the whole path of a call with a `move` brush.
///
/// Where to place the dabs depends on the brush:
/// - `clay`, `flatten`, and `smooth`: on the surface as it is now.
/// - `move`: on the surface when the stroke starts. After that, keep the
///   same distance from the camera, and the surface follows the pointer. If
///   you trace again for each call, the brush slides along the surface
///   instead.
///
/// Returns `error.BadBrush` if the strength or the curve is out of its
/// range, and `error.BadDab` if a dab is too long or has no radius. With
/// `pairs`, the number of dabs must be even, or this returns `error.BadDab`
/// too. Only one dab of each pair needs a radius.
///
/// After an error the model is as it was before the call, with one
/// exception. A `clay` or `flatten` call that fails partway, such as when
/// memory runs out, can leave a part of its changes. They belong to the
/// stroke, so `undo` takes back the whole stroke. If the stroke has changed
/// nothing yet, `undo` takes back the step before it.
pub fn stroke(model: *Model, brush: Brush, given: []const Dab) (models.Error || error{ BadDab, BadBrush })!void {
    const gpa = model.gpa;
    if (!brush.isValid()) return error.BadBrush;
    const sides = brush.sides();
    if (given.len % sides != 0) return error.BadDab;
    const has_tips = brush.kind == .clay or brush.kind == .flatten;
    for (given, 0..) |*dab, i| {
        if (sides == 2 and dab.radius == 0 and given[i ^ 1].radius > 0) continue; // nothing on this side
        if (!dab.isValid()) return error.BadDab;
        if (has_tips and !(move.lengthOf(dab) <= clay.LONGEST_DAB * dab.radius)) return error.BadDab;
    }
    const own = try model.toolOf(Sculptor);
    const dabs = if (sides == 1 or has_tips) given else try own.withBothSides(gpa, given);
    if (brush.kind != .move) model.endMove();
    switch (brush.kind) {
        .smooth => {
            own.melt.clearRetainingCapacity();
            try model.changeSurface(dabs, Smoothing{ .gpa = gpa, .melt = &own.melt, .dabs = dabs, .strength = brush.strength });
        },
        inline .clay, .flatten => |kind| {
            const tips = TipBrush(kind);
            var facing: [2]?[3]f32 = @splat(null);
            var parts = tips.partsOf(dabs, sides, brush.curveOf(), brush.strength, model.band(), own.tip_ends);
            // Each part starts from the surface of the one before.
            while (parts.next()) |*part| try model.changeSurface(part.places(), Tipping(tips){ .part = part, .facing = &facing });
            own.tip_ends = parts.last;
        },
        .move => {
            errdefer model.endMove();
            const curve = brush.curveOf();
            if (!model.isMoving() or own.path.isOver(sides, curve)) {
                model.startMove();
                own.path.clear();
                own.path.curve = curve;
            }
            own.swept.clearRetainingCapacity();
            var length: f32 = 0;
            for (0..dabs.len / sides) |i| {
                const step = dabs[i * sides ..][0..sides];
                if (!try own.path.add(gpa, step, brush.strength, &own.swept)) return error.BadDab;
                length += move.longestOf(step);
            }
            if (length == 0 or brush.strength == 0) return;
            try model.moveSurface(own.swept.items, length, &.{ .context = &own.path, .trace = trace });
        },
    }
}

/// `Motion.trace` for a `move.Path`.
fn trace(context: *const anyopaque, points: [3]Eight) Motion.Before {
    const path: *const move.Path = @ptrCast(@alignCast(context));
    const before = path.trace(8, points);
    return .{ .at = before.at, .stretch = before.stretch };
}

/// A smooth brush, for `Model.changeSurface`.
const Smoothing = struct {
    gpa: Allocator,
    melt: *melt.Melt,
    dabs: []const Dab,
    strength: f32,

    /// How far values can spread from the voxels that have one, in voxels.
    pub const SPREAD = PASSES;

    /// Returns how far from the dabs voxels can change, in voxels.
    pub fn reach(_: Smoothing, _: f32) f32 {
        return smooth.REACH;
    }

    pub fn apply(self: Smoothing, area: *Area, jobs: Jobs, outside: f32, inside: f32) Allocator.Error!void {
        try smooth.apply(self.gpa, area, self.melt, jobs, self.dabs, self.strength, outside, inside);
    }
};

/// One part of a clay or flatten brush, for `Model.changeSurface`. A part is a few
/// rounds of tips, as in clay.zig. `tips` is the file of the brush, from
/// `TipBrush`.
fn Tipping(comptime tips: type) type {
    return struct {
        part: *const clay.Part,
        /// The direction that the surface faces at the last tip of each side,
        /// or null before the first one. All parts of a call share it.
        facing: *[2]?[3]f32,

        /// As in `Smoothing`, but the tips also move the surface.
        pub const SPREAD: comptime_int = @ceil(clay.FURTHEST_IN_PART + smooth.REACH);

        /// Returns how far from the tips the part needs voxels, in voxels.
        pub fn reach(self: @This(), outside: f32) f32 {
            return self.part.reach(outside);
        }

        pub fn apply(self: @This(), area: *Area, jobs: Jobs, outside: f32, inside: f32) Allocator.Error!void {
            clay.apply(tips, area, jobs, self.part, self.facing, outside, inside);
        }
    };
}
