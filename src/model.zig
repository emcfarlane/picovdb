//! A grid that can be edited. Nodes, values and paint are in any order in its
//! arrays, with free room between them, so that an edit only touches what it
//! changes. Shaders and the file writer read them as they are.
//!
//! An edit works on leaves and writes regions. A region is a lower node with
//! its leaves. For each leaf near a dab the edit works out new values, then
//! which voxels the surface now passes through, and writes both to free room.
//! Undo keeps copies of the leaves that a stroke changes. Their values and paint
//! are still there, as nothing is written over them.

const std = @import("std");
const testing = std.testing;
const any_brush = @import("any_brush.zig");
const Allocator = std.mem.Allocator;
const picovdb = @import("picovdb.zig");
const blends = @import("blend.zig");
const color = @import("color.zig");
const room = @import("room.zig");
const smooth = @import("smooth.zig");
const melt = @import("melt.zig");
const clay = @import("clay.zig");
const Curve = @import("curve.zig").Curve;
const flatten = @import("flatten.zig");
const custom = @import("custom.zig");
const move = @import("move.zig");
const ray = @import("ray.zig");
const nearby = @import("closest.zig");
const Jobs = @import("jobs.zig").Jobs;
const areas = @import("area.zig");
const Area = areas.Area;
const Block = areas.Block;
const codecs = @import("codec.zig");
const windows = @import("window.zig");
const solids = @import("solid.zig");
const Grown = @import("grown.zig").Grown;
const paints = @import("paint.zig");
const Codec = codecs.Codec;
const Planes = codecs.Planes;
const storedOf = codecs.storedOf;
const surfaceOf = codecs.surfaceOf;
const storedIn = @import("regions.zig").storedIn;
const Room = room.Room;
const Format = picovdb.Format;
const Stored = picovdb.Stored;
const Leaf = picovdb.Leaf;
const Lower = picovdb.Lower;
const LowerMask = picovdb.LowerMask;
const Walk = picovdb.Walk;
const NONE = picovdb.NONE;
const lesser = picovdb.lesser;
const greater = picovdb.greater;

pub const Error = error{ OutOfMemory, GridTooLarge };
pub const Shape = solids.Shape;
pub const Placement = solids.Placement;
pub const Paint = paints.Paint;
pub const Image = paints.Image;
/// A brush whose effect comes from a function of the program.
pub const CustomBrush = custom.Brush;
pub const CustomTip = custom.Tip;

/// A ball moved from one point to another, in voxels.
pub const Dab = extern struct {
    from: [3]f32,
    /// The same as from for a ball that stays where it is.
    to: [3]f32,
    radius: f32,

    /// Voxels further out than this from the middle of the grid are too far
    /// for a float to tell apart well.
    pub const FURTHEST = 1 << 22;

    pub fn isValid(self: *const Dab) bool {
        for (self.from ++ self.to) |v| {
            if (!(@abs(v) + self.radius <= FURTHEST)) return false;
        }
        return self.radius > 0;
    }

    /// The distance from the surface at n points, negative inside.
    pub fn distance(self: *const Dab, comptime n: comptime_int, at: [3]@Vector(n, f32)) @Vector(n, f32) {
        const Many = @Vector(n, f32);
        const zero: Many = @splat(0);
        var along: Many = zero;
        var length: f32 = 0;
        for (self.from, self.to, at) |from, to, v| {
            along += (v - @as(Many, @splat(from))) * @as(Many, @splat(to - from));
            length += (to - from) * (to - from);
        }
        if (length > 0) along = lesser(n, greater(n, along / @as(Many, @splat(length)), zero), @splat(1));
        var sum = zero;
        for (self.from, self.to, at) |from, to, v| {
            const off = (v - @as(Many, @splat(from))) - @as(Many, @splat(to - from)) * along;
            sum += off * off;
        }
        return @sqrt(sum) - @as(Many, @splat(self.radius));
    }
};

/// What a stroke does to the surface. The brushes keep the paint that is there,
/// and `move` takes it along. For exact shapes and for paint, see `Model.stamp`
/// and `Model.paintDabs`.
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
    fn sides(self: *const Brush) usize {
        return if (self.pairs) 2 else 1;
    }

    /// Returns the curve of the brush, or the default of its kind.
    fn curveOf(self: *const Brush) Curve {
        return if (self.curve) |points| .init(points) else if (self.kind == .move) .round else .wide;
    }

    /// Returns whether the strength and the curve are in range. A value that the
    /// kind of brush doesn't read can be anything.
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
fn TipBrush(comptime kind: Brush.Kind) type {
    return switch (kind) {
        .clay => clay,
        .flatten => flatten,
        else => unreachable,
    };
}

/// What becomes of a model and another solid.
pub const Op = enum(u32) {
    /// What is in either of them.
    @"union",
    /// What is in the model and not in the other one.
    subtract,
    /// What is in both.
    intersect,

    /// If it has a use for a part of the model that is all on one side.
    fn wants(self: Op, side: Side) bool {
        return side != @as(Side, if (self == .@"union") .inside else .outside);
    }

    /// What the other solid makes of all that is on one side of it, or null if
    /// that stays as it is.
    fn sideOf(self: Op, is_inside: bool) ?Side {
        return switch (self) {
            .@"union" => if (is_inside) .inside else null,
            .subtract => if (is_inside) .outside else null,
            .intersect => if (is_inside) null else .outside,
        };
    }

    fn apply(self: Op, own: @Vector(8, f32), other: @Vector(8, f32)) @Vector(8, f32) {
        return switch (self) {
            .@"union" => lesser(8, own, other),
            .subtract => greater(8, own, -other),
            .intersect => greater(8, own, other),
        };
    }
};

/// The arrays of a model. The data of its channels comes after these.
pub const Array = enum(u32) { grids, roots, uppers, lowers, leaves, values, _ };

/// The number of the first channel's array.
const CHANNELS = std.enums.values(Array).len;

/// Bytes of an array that changed.
pub const Range = extern struct { array: u32, offset: usize, len: usize };

/// A leaf with a surface, for ray tracing hardware: the box around the surface
/// in it, and its index. Vulkan and Direct3D want a multiple of 8 bytes.
pub const SurfaceLeaf = extern struct { min: [3]f32, max: [3]f32, index: u32, pad: u32 = 0 };

/// How many leaves look for their surface voxels at a time.
const MOST_LOOKS = 4096;

/// The most bytes that steps to undo take, if the caller doesn't say.
pub const UNDO_LIMIT = 64 << 20;

pub const Model = struct {
    gpa: Allocator,
    /// The arrays, with one grid. Only this file writes to them, as changes are
    /// kept track of. The data of the channels is an exception.
    file: picovdb.File = .{},
    /// What a new voxel has in each channel.
    fills: std.ArrayList([]u8) = .empty,

    /// Room for the values, for what surface voxels have, and for leaves.
    values: Room = .{ .step = 16 },
    surface: Room = .{ .step = 8 },
    leaves: room.Runs = .{ .step = 32 },
    /// Lower nodes in use. The array holds more.
    lower_count: u32 = 0,

    changes: std.ArrayList(room.Changes) = .empty,
    /// The regions whose shape changed, by their first voxel.
    changed_regions: std.AutoArrayHashMapUnmanaged([3]i32, void) = .empty,

    /// The strokes that can be undone, then those that can be redone.
    steps: std.ArrayList(Step) = .empty,
    done: usize = 0,
    /// The strokes that the undo limit dropped, of those that were done.
    dropped: u32 = 0,
    /// The last step that was done gets more.
    in_stroke: bool = false,
    /// The next step is part of the same stroke as the last one.
    splits: bool = false,
    /// The way of a move brush in this stroke, and what was there before it.
    /// If there is a path, the step that gets more has nothing else in it, so
    /// its nodes and those of the regions that it hasn't changed are from
    /// before the path.
    path: move.Path = .{},
    past: Area = .{},
    /// The end of a clay, flatten, or custom stroke so far, for each side of the brush.
    /// A dab that starts there continues the stroke. Null for a side that the
    /// stroke isn't on.
    tip_ends: [2]?clay.End = @splat(null),
    /// Bytes that only the steps need, and how many they may.
    kept: usize = 0,
    undo_limit: usize = UNDO_LIMIT,

    /// Shares the work of brushes, and of edits of the whole model, between
    /// threads. The bytes of the model are the same with any number of jobs.
    jobs: Jobs = .{},
    /// How many fills need the tree to stay as it is.
    fills_open: u32 = 0,

    edit: Edit = .{},

    /// A model with nothing in it.
    pub fn create(gpa: Allocator, value_format: Format, half_width: f32) Error!Model {
        var self: Model = .{ .gpa = gpa };
        errdefer self.deinit();
        var builder: picovdb.Builder = try .init(gpa, &self.file, .distance(value_format, half_width), @splat(0), @splat(-1));
        try builder.finish("");
        try self.start();
        return self;
    }

    /// A model of a grid of a file, which stores its values in another format
    /// if one is given. The file can go once it returns.
    pub fn open(gpa: Allocator, file: *const picovdb.File, index: usize, value_format: ?Format) (Error || error{UnsupportedGrid})!Model {
        const source = &file.grids.items[index];
        if (source.kind != @backingInt(picovdb.Kind.distance) or !(source.outside > 0) or !(source.inside < 0)) return error.UnsupportedGrid;
        var self: Model = .{ .gpa = gpa };
        errdefer self.deinit();
        const converts = value_format != null and @backingInt(value_format.?) != source.format;
        try picovdb.copyGrid(gpa, &self.file, file, index, "", if (converts) values: {
            // Zero is in the middle of the range, so every value keeps its sign.
            const half_width = @max(source.outside, -source.inside);
            break :values .init(.distance, value_format.?, -half_width, half_width, source.outside, source.inside);
        } else null);
        // A distance is never the same all through a slot.
        for (self.file.uppers.items) |*upper| if (picovdb.countWords(&upper.words).values > 0) return error.UnsupportedGrid;
        for (self.file.lowers.items) |*lower| if (picovdb.countWords(&lower.words).values > 0) return error.UnsupportedGrid;
        try self.start();
        return self;
    }

    /// Another model like this one, with nothing to undo.
    pub fn copy(self: *const Model) Error!Model {
        var other = open(self.gpa, &self.file, 0, null) catch |err| switch (err) {
            error.UnsupportedGrid => unreachable,
            error.OutOfMemory, error.GridTooLarge => |e| return e,
        };
        for (other.fills.items, self.fills.items) |to, from| @memcpy(to, from);
        other.undo_limit = self.undo_limit;
        other.jobs = self.jobs;
        return other;
    }

    pub fn deinit(self: *Model) void {
        const gpa = self.gpa;
        self.file.deinit(gpa);
        for (self.fills.items) |fill| gpa.free(fill);
        self.fills.deinit(gpa);
        self.values.deinit(gpa);
        self.surface.deinit(gpa);
        self.leaves.deinit(gpa);
        for (self.changes.items) |*changes| changes.deinit(gpa);
        self.changes.deinit(gpa);
        self.changed_regions.deinit(gpa);
        for (self.steps.items) |*step| step.deinit(gpa);
        self.steps.deinit(gpa);
        self.path.deinit(gpa);
        self.past.deinit(gpa);
        self.edit.deinit(gpa);
        self.* = undefined;
    }

    /// Adds the model to a file as a grid. Coarser levels are up to the caller.
    pub fn save(self: *const Model, gpa: Allocator, file: *picovdb.File, name: []const u8) Error!void {
        try picovdb.copyGrid(gpa, file, &self.file, 0, name, null);
    }

    /// Applies a brush along some dabs. Call it each time the pointer moves,
    /// and call `endStroke` when it lifts. All calls until then are one step to
    /// undo.
    ///
    /// The `add`, `carve`, `paint`, and `smooth` brushes treat the dabs of a
    /// call as one shape. The `move`, `clay`, and `flatten` brushes take them
    /// in order and go on from the last call. So pass the path since then, and
    /// start it exactly where the last dab ended. If you trace that point
    /// again, a `clay` brush that is held still adds another layer with each
    /// call.
    ///
    /// The number of dabs that a path is cut into makes little difference. A
    /// dab of a `clay` or `flatten` brush can be at most 256 times as long as
    /// its radius, and so can the whole path of a call with a `move` brush.
    ///
    /// Where to place the dabs depends on the brush:
    /// - `clay`, `flatten`, `smooth`, and `paint`: on the surface as it is now.
    /// - `add` and `carve`: on the surface from before the stroke
    ///   (`.before_stroke`). Otherwise `add` climbs up what it adds, and
    ///   `carve` digs deeper with each call.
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
    pub fn stroke(self: *Model, brush: Brush, given: []const Dab) (Error || error{ BadDab, BadBrush })!void {
        if (!brush.isValid()) return error.BadBrush;
        const sides = brush.sides();
        const has_tips = brush.kind == .clay or brush.kind == .flatten;
        try checkDabs(given, sides, has_tips);
        if (brush.kind != .move or self.path.isOver(sides, brush.curveOf())) self.endPath();
        errdefer self.endPath();
        defer self.edit.clear();
        errdefer self.abandon();
        const dabs = if (sides == 1 or has_tips) given else try self.edit.withBothSides(self.gpa, given);
        switch (self.format()) {
            _ => unreachable,
            inline else => |f| switch (brush.kind) {
                .smooth => {
                    try self.changeSurface(f, dabs, Smoothing{ .model = self, .dabs = dabs, .strength = brush.strength });
                    try self.resurface(f, .{ .keeps_paint = true }, dabs, null);
                },
                inline .clay, .flatten => |kind| {
                    const tips = TipBrush(kind);
                    const parts = tips.partsOf(dabs, sides, brush.curveOf(), brush.strength, self.band(), self.tip_ends);
                    try self.strokeParts(f, parts, OwnTips(tips){});
                },
                .move => {
                    if (self.path.legs.items.len == 0) {
                        self.splitStroke();
                        self.path.curve = brush.curveOf();
                    }
                    const swept = &self.edit.swept;
                    var length: f32 = 0;
                    for (0..dabs.len / sides) |i| {
                        const step = dabs[i * sides ..][0..sides];
                        if (!try self.path.add(self.gpa, step, brush.strength, swept)) return error.BadDab;
                        length += move.longestOf(step);
                    }
                    if (length == 0 or brush.strength == 0) return;
                    try self.moveSurface(f, swept.items, length);
                    try self.resurface(f, .{ .keeps_paint = true, .is_moved = true }, swept.items, null);
                },
            },
        }
        try self.commit(true);
    }

    /// Fills the dabs with solid, also in empty space (`union`), or empties them
    /// (`subtract`). Use it to start a solid, to draw a tube, or to cut a hole. The
    /// dabs give the exact shape, and count as one. The new surface has the color, and
    /// is bare if that covers nothing. `intersect` is `error.BadOp`.
    ///
    /// This is part of a stroke, as `stroke` is. While the pointer moves, place the
    /// dabs on the surface from before the stroke. Otherwise the solid climbs up what
    /// it adds, or gets deeper with each call. After an error the model is as it was.
    pub fn stamp(self: *Model, op: Op, dabs: []const Dab, with: picovdb.Color) (Error || error{ BadDab, BadOp })!void {
        if (op == .intersect) return error.BadOp;
        try checkDabs(dabs, 1, false);
        self.endPath();
        defer self.edit.clear();
        errdefer self.abandon();
        switch (self.format()) {
            _ => unreachable,
            inline else => |f| {
                try self.eachLeaf(dabs, self.band(), Reshape(f){ .is_add = op == .@"union", .codec = .init(self.grid()) });
                try self.resurface(f, .{ .color = if (with[3] == 0) @splat(0) else with }, dabs, null);
            },
        }
        try self.commit(true);
    }

    /// Paints the surface inside the dabs, as a part of a stroke. Place them on the
    /// surface as it is now. After an error the model is as it was.
    pub fn paintDabs(self: *Model, dabs: []const Dab, with: picovdb.Color) (Error || error{BadDab})!void {
        try checkDabs(dabs, 1, false);
        self.endPath();
        defer self.edit.clear();
        errdefer self.abandon();
        try self.eachLeaf(dabs, 1, PaintDabs{ .color = if (with[3] == 0) @splat(0) else with });
        try self.commit(false);
    }

    /// Does the same as `stroke` with a brush of the program. `CustomBrush` says
    /// what its function gets and returns. The brush goes over the surface as a
    /// `clay` brush does. So place the dabs on the surface as it is now, pass the
    /// path since the last call, and start it exactly where the last dab ended.
    ///
    /// Returns `error.BadBrush` if a number of the brush is out of its range, or
    /// if the function gives something that isn't a number. Returns
    /// `error.Stopped` if the function stops the call. Both can leave a part of
    /// the changes of the call, as when a `clay` call fails partway. The tree is
    /// whole then, and `undo` takes back the whole stroke. If the stroke has
    /// changed nothing yet, `undo` takes back the step before it. To find out,
    /// compare `history().current` with the one from before the stroke.
    pub fn strokeCustom(self: *Model, brush: *const CustomBrush, dabs: []const Dab) (Error || error{ BadDab, BadBrush, Stopped })!void {
        if (!brush.isValid()) return error.BadBrush;
        try checkDabs(dabs, brush.sides(), true);
        self.endPath();
        defer self.edit.clear();
        errdefer self.abandon();
        const parts = brush.partsOf(dabs, self.band(), self.tip_ends);
        switch (self.format()) {
            _ => unreachable,
            inline else => |f| try self.strokeParts(f, parts, brush),
        }
    }

    /// Returns `error.BadDab` if a brush can't take the dabs of a call. With
    /// `has_tips` it is a brush that limits how long they are.
    fn checkDabs(dabs: []const Dab, sides: usize, has_tips: bool) error{BadDab}!void {
        if (dabs.len % sides != 0) return error.BadDab;
        for (dabs, 0..) |*dab, i| {
            if (sides == 2 and dab.radius == 0 and dabs[i ^ 1].radius > 0) continue; // nothing on this side
            if (!dab.isValid()) return error.BadDab;
            if (has_tips and !(move.lengthOf(dab) <= clay.LONGEST_DAB * dab.radius)) return error.BadDab;
        }
    }

    /// Applies the parts of a call, one after the other. `tips` is as for
    /// `Tipping`. They keep the paint.
    fn strokeParts(self: *Model, comptime f: Format, all: clay.Parts, tips: anytype) !void {
        var facing: [2]?[3]f32 = @splat(null);
        var parts = all;
        while (parts.next()) |*part| {
            const places = part.places();
            try self.changeSurface(f, places, Tipping(@TypeOf(tips)){ .tips = tips, .part = part, .facing = &facing });
            try self.resurface(f, .{ .keeps_paint = true }, places, null);
            // The next part starts from the surface of this one.
            try self.commit(true);
            self.edit.clear();
        }
        self.tip_ends = parts.last;
    }

    /// Joins the model with another one, cuts the other one off, or keeps only
    /// what is in both. New surface has the paint and the channels of the solid
    /// that made it. A channel that only the other model has is left out. The
    /// call ends the stroke, and is one step to undo. After an error the model
    /// is as it was before the call.
    ///
    /// `blend` is the radius of the round seam between the two solids, in
    /// voxels. It can be up to 64, and 0 leaves a sharp edge. A union fills the
    /// corner where the surfaces meet. A cut or an intersection rounds off the
    /// edge there. The seam has exactly this radius where the surfaces meet at
    /// a right angle, and it reaches at most this far from each of them. A
    /// voxel on the seam takes the paint and the channels of the nearer
    /// surface, or those of the model if both are equally near.
    ///
    /// In a union, the solids don't have to touch. Where the gap between them
    /// is smaller than the blend, their surfaces bulge toward each other. Where
    /// it is less than about 0.6 of the blend, they join.
    ///
    /// Thin walls change too. A cut or an intersection thins a wall that it
    /// would leave thinner than the blend, and removes one that it would leave
    /// thinner than about 0.6 of the blend. A wall that the other solid only
    /// comes near can also get thinner or go away. A union thickens the back of
    /// a wall that is thinner than the blend.
    pub fn combine(self: *Model, other: *const Model, placement: *const Placement, op: Op, blend: f32) CombineError!void {
        self.endStroke();
        var placed: solids.Placed = undefined;
        try placed.init(self.gpa, self.jobs, &other.file, placement);
        defer placed.deinit();
        try self.combineWith(.{ .grid = &placed }, @splat(0), op, blend, .{ .placement = placement.*, .op = op, .blend = blend, .other = other.extent() });
    }

    /// Does the same as `combine` with a shape. The surface that it makes gets
    /// one color. `reblend` can't change the blend of such a step.
    pub fn combineShape(self: *Model, shape: *const Shape, with: picovdb.Color, op: Op, blend: f32) CombineError!void {
        self.endStroke();
        try self.combineWith(.{ .shape = shape }, if (with[3] == 0) @splat(0) else with, op, blend, null);
    }

    /// `BadBlend` is for a blend that isn't from 0 to 64.
    pub const CombineError = solids.Error || error{BadBlend};

    /// Changes the blend of the last step, for example while the user drags a
    /// slider. The result is the same as if that `combine` had used this blend,
    /// and it stays one step to undo. Only the seam is computed again, so this
    /// is faster than an undo and a new join if the solids are large.
    ///
    /// The last step must be a `combine`, and undo must still have it. Pass the
    /// same model as `other`, unchanged since then. This returns
    /// `error.NotCombined` if there is no such step, or if the bounds or the
    /// number of surface voxels of `other` changed. It doesn't notice other
    /// changes, and the result can then be wrong. After an error the model is
    /// as it was before the call.
    ///
    /// A `combine` that changes nothing makes no step, so the last step is then
    /// an earlier one. To find out, compare `history().current` before and
    /// after the `combine`. If it is the same, call `combine` again with the
    /// new blend instead of this.
    ///
    /// Returns true if the step now has this blend. Returns false if the step
    /// would change nothing with it, and keeps the old blend. After a change,
    /// steps that were undone can't be redone.
    pub fn reblend(self: *Model, other: *const Model, blend: f32) (CombineError || error{NotCombined})!bool {
        self.endStroke();
        if (!isBlend(blend)) return error.BadBlend;
        const last = try self.lastCombined();
        if (!std.meta.eql(last.other, other.extent())) return error.NotCombined;
        if (blend == last.blend) return true;
        var placed: solids.Placed = undefined;
        try placed.init(self.gpa, self.jobs, &other.file, &last.placement);
        defer placed.deinit();

        var subset: Subset = .{ .tree = try self.treeBefore() };
        defer subset.deinit(self.gpa);
        var join: Join = undefined;
        {
            // Work out the edit on the tree from before the step.
            subset.tree.swap(self);
            defer subset.tree.swap(self);
            try join.init(self, .{ .grid = &placed }, @splat(0), last.op);
            errdefer join.deinit();
            // The larger of both seams reaches all leaves that change.
            try join.keepTo(&subset, @max(blend, last.blend));
            if (blend > 0) try join.reshapeRound(blend) else try join.reshape(&join.solid, join.regions.keys());
            try join.resurface();
            try self.restore(&subset);
        }
        defer join.deinit();
        if (!self.changesAnything(&subset)) return false;
        try self.commitAgain();
        self.steps.items[self.done - 1].combined.?.blend = blend;
        self.edit.clear();
        self.endStroke();
        return true;
    }

    /// Returns a copy of the model from before its last step, with nothing to
    /// undo. That step must be a `combine`, and undo must still have it.
    /// Otherwise this returns `error.NotCombined`. The call ends the stroke.
    pub fn copyBeforeCombine(self: *Model) (Error || error{NotCombined})!Model {
        self.endStroke();
        _ = try self.lastCombined();
        var tree = try self.treeBefore();
        defer tree.deinit(self.gpa);
        tree.swap(self);
        defer tree.swap(self);
        return self.copy();
    }

    /// Returns what the last step kept for `reblend`. Fails if that step isn't
    /// from `combine`.
    fn lastCombined(self: *const Model) error{NotCombined}!Combined {
        if (self.done == 0) return error.NotCombined;
        return self.steps.items[self.done - 1].combined orelse error.NotCombined;
    }

    /// Moves all of the surface out by so many voxels, or in if it is below zero.
    /// Each part of it keeps its paint and what else it has. A large amount takes
    /// longer. It is a step to undo of its own. After an error the model is as it
    /// was before the call.
    pub fn offset(self: *Model, amount: f32) (solids.Error || error{BadAmount})!void {
        self.endStroke();
        var rounds: Rounds = try .init(self, amount);
        defer rounds.deinit();
        while (try rounds.next()) |round| try round.model.replace(&round.grown);
    }

    /// Large offsets go a part of the way at a time. All rounds but the last are for
    /// a copy, so that the model is changed once.
    pub const Rounds = struct {
        model: *Model,
        made: ?Model = null,
        /// How far the surface goes in one, and how many are left.
        step: f32,
        left: f32,

        pub const Round = struct {
            /// What to change, and what takes the place of it.
            model: *Model,
            grown: Grown,
        };

        /// It stays where it is, as the rounds refer to it.
        pub fn init(model: *Model, amount: f32) (solids.Error || error{BadAmount})!Rounds {
            if (!std.math.isFinite(amount)) return error.BadAmount;
            const own = model.grid();
            var count: f64 = 1;
            for (own.bounds_min, own.bounds_max) |low, high| count *= @max(@as(f64, @floatFromInt(high)) - @as(f64, @floatFromInt(low)) + 1 + 2 * @as(f64, amount), 0) / 128 + 1;
            if (count > solids.MOST_REGIONS) return error.GridTooLarge;
            const rounds = @ceil(@abs(amount) / Grown.FURTHEST_STEP);
            return .{ .model = model, .step = if (amount == 0) 0 else amount / rounds, .left = rounds };
        }

        pub fn deinit(self: *Rounds) void {
            if (self.made) |*made| made.deinit();
        }

        pub fn next(self: *Rounds) solids.Error!?Round {
            if (self.left == 0) return null;
            if (self.left > 1 and self.made == null) {
                self.made = try self.model.copy();
                self.made.?.undo_limit = 0;
            }
            const source = if (self.made) |*made| made else self.model;
            // Once nothing is left of it, further rounds change nothing.
            const is_last = self.left == 1 or source.leaves.used() == 0;
            self.left = if (is_last) 0 else self.left - 1;
            return .{ .model = if (is_last) self.model else source, .grown = try .init(&source.file, self.step) };
        }
    };

    /// Paints all of the surface. It is a step to undo of its own. After an error
    /// the model is as it was before the call.
    pub fn paint(self: *Model, with: *const Paint) (Error || error{Stopped})!void {
        self.endStroke();
        defer self.endStroke();
        defer self.edit.clear();
        errdefer self.abandon();
        try self.paintSurface(with);
        try self.commit(false);
    }

    /// Ends a stroke, which is one to undo. The next edit starts another.
    pub fn endStroke(self: *Model) void {
        const is_open = self.in_stroke or self.splits;
        self.endPath();
        self.endStep();
        self.tip_ends = @splat(null);
        self.splits = false;
        self.edit.release(self.gpa);
        if (self.past.leaves.capacity >= 2048) self.past.clearAndFree(self.gpa);
        // Not after an undo: a step can take more once it is undone, and then
        // going back would drop steps that are still to undo.
        if (is_open) self.trim();
    }

    /// Ends a step, but not the stroke.
    fn splitStroke(self: *Model) void {
        self.splits = self.splits or self.in_stroke;
        self.endStep();
    }

    fn endStep(self: *Model) void {
        if (!self.in_stroke) return;
        self.in_stroke = false;
        self.measure(&self.steps.items[self.done - 1]);
    }

    fn endPath(self: *Model) void {
        self.path.clear();
        self.past.clearRetainingCapacity();
    }

    /// Undoes a stroke. Returns false if there is none.
    pub fn undo(self: *Model) Error!bool {
        self.endStroke();
        if (self.done == 0) return false;
        try self.goTo(self.lastStroke());
        return true;
    }

    /// Returns false if there is nothing to redo.
    pub fn redo(self: *Model) Error!bool {
        self.endStroke();
        const steps = self.steps.items;
        if (self.done == steps.len) return false;
        var end = self.done + 1;
        while (end < steps.len and steps[end].goes_on) end += 1;
        try self.goTo(end);
        return true;
    }

    /// Numbers of strokes, 1 for the first one that changes the model.
    pub const History = extern struct {
        /// The last one that can't be undone any more, or 0.
        oldest: u32,
        /// The last one that is done. A stroke that changes nothing gets no number.
        current: u32,
        /// The last one that can be redone.
        newest: u32,
    };

    pub fn history(self: *const Model) History {
        var numbers: History = .{ .oldest = self.dropped, .current = self.dropped, .newest = self.dropped };
        for (self.steps.items, 0..) |*step, i| {
            if (step.goes_on) continue;
            numbers.newest += 1;
            if (i < self.done) numbers.current += 1;
        }
        return numbers;
    }

    /// The most bytes that strokes to undo may take. The oldest go first, but
    /// not before a stroke has ended.
    pub fn setUndoLimit(self: *Model, bytes: usize) void {
        self.undo_limit = bytes;
        self.trim();
    }

    /// Finds the channel of surface voxels with a name, or adds it. New surface
    /// gets `fill`. Returns its array. Its data is in the order of the surface
    /// indices, and the caller can write to it.
    pub fn channel(self: *Model, name: []const u8, channel_format: Format, components: u8, fill: []const u8) (Error || error{BadChannel})!u32 {
        if (components == 0 or fill.len != picovdb.formatSize(channel_format) * components) return error.BadChannel;
        for (self.file.channels.items, 0..) |*own, i| {
            if (!std.mem.eql(u8, own.name, name)) continue;
            if (own.on != .surface or own.format != channel_format or own.components != components) return error.BadChannel;
            @memcpy(self.fills.items[i], fill);
            return @intCast(CHANNELS + i);
        }
        const like: picovdb.Channel = .{ .grid = 0, .name = name, .on = .surface, .format = channel_format, .components = components };
        try self.file.channels.ensureUnusedCapacity(self.gpa, 1);
        try self.fills.ensureUnusedCapacity(self.gpa, 1);
        try self.changes.ensureUnusedCapacity(self.gpa, 1);
        var own = try like.like(self.gpa, 0, 0);
        errdefer own.deinit(self.gpa);
        const data = try own.data.addManyAsSlice(self.gpa, @as(usize, self.surface.len) * fill.len);
        for (0..self.surface.len) |i| @memcpy(data[i * fill.len ..][0..fill.len], fill);
        var changes: room.Changes = .{};
        errdefer changes.deinit(self.gpa);
        try changes.reserve(self.gpa, data.len);
        changes.all(data.len);
        self.fills.appendAssumeCapacity(try self.gpa.dupe(u8, fill));
        self.file.channels.appendAssumeCapacity(own);
        self.changes.appendAssumeCapacity(changes);
        return @intCast(CHANNELS + self.file.channels.items.len - 1);
    }

    /// An array, or null if there is none with this number. It moves when it
    /// grows, so ask again after each edit.
    pub fn bytesOf(self: *const Model, array: Array) ?[]align(4) u8 {
        return switch (array) {
            .grids => std.mem.sliceAsBytes(self.file.grids.items),
            .roots => std.mem.sliceAsBytes(self.file.roots.items),
            .uppers => std.mem.sliceAsBytes(self.file.uppers.items),
            .lowers => std.mem.sliceAsBytes(self.file.lowers.items),
            .leaves => std.mem.sliceAsBytes(self.file.leaves.items),
            .values => self.file.values.items,
            _ => if (@backingInt(array) < self.changes.items.len) self.file.channels.items[@backingInt(array) - CHANNELS].data.items else null,
        };
    }

    /// Reports what changed in the arrays since the last call. If it fills
    /// `out`, there may be more, for another call.
    pub fn takeChanges(self: *Model, out: []Range) usize {
        var count: usize = 0;
        for (self.changes.items, 0..) |*changes, array| {
            const len = self.bytesOf(@fromBackingInt(@intCast(array))).?.len;
            while (count < out.len) : (count += 1) {
                const part = changes.take(len) orelse break;
                out[count] = .{ .array = @intCast(array), .offset = part.offset, .len = part.len };
            }
        }
        return count;
    }

    /// Reports the regions whose shape changed since the last call, by their
    /// first voxel. At first that is all of them. If it fills `out`, there may
    /// be more, for another call.
    pub fn takeChangedRegions(self: *Model, out: [][3]i32) usize {
        for (out, 0..) |*origin, i| origin.* = (self.changed_regions.pop() orelse return i).key;
        return out.len;
    }

    /// Lists the leaves of a region that have a surface. The region is given by
    /// its first voxel. The list is right until the shape of the region changes,
    /// which takeChangedRegions reports.
    pub fn surfaceLeaves(self: *const Model, region: [3]i32, out: *[4096]SurfaceLeaf) usize {
        const run = runOf(&self.file.lowers.items[self.regionAt(region).node() orelse return 0]);
        const Point = @Vector(3, f32);
        var count: usize = 0;
        for (self.file.leaves.items[run.start..][0..run.count], run.start..) |*leaf, index| {
            var box: picovdb.Box = .empty;
            box.addVoxels(picovdb.slotOrigin(region, leaf.slot, 3, 4), &surfaceOf(leaf));
            if (box.min[0] > box.max[0]) continue;
            const first: Point = @floatFromInt(@as(@Vector(3, i32), box.min));
            const last: Point = @floatFromInt(@as(@Vector(3, i32), box.max));
            // The cell of a voxel ends at the next one.
            out[count] = .{ .min = first, .max = last + @as(Point, @splat(1)), .index = @intCast(index) };
            count += 1;
        }
        return count;
    }

    /// The surface that a model has now, or had when the stroke that hasn't
    /// ended began.
    pub const When = enum { now, before_stroke };

    /// Finds the first surface along a ray, no further than so many voxels. A
    /// ray that starts behind the surface hits where it comes to it. What a
    /// surface index stands for stays in the arrays until the stroke ends.
    pub fn trace(self: *const Model, origin: [3]f32, direction: [3]f32, furthest: f32, when: When) error{BadRay}!?ray.Hit {
        var from: [3]f64 = undefined;
        var along: [3]f64 = undefined;
        for (origin, direction, &from, &along) |o, d, *a, *b| {
            if (!std.math.isFinite(o) or !std.math.isFinite(d)) return error.BadRay;
            a.* = o;
            b.* = d;
        }
        const length = ray.lengthOf(along);
        if (length == 0 or !(furthest >= 0)) return error.BadRay;
        // The surface was never outside of the bounds, as they only grow in a stroke.
        var first: f64 = 0;
        var end: f64 = furthest;
        for (from, &along, self.grid().bounds_min, self.grid().bounds_max) |o, *d, min, max| {
            d.* /= length;
            const a = @as(f64, @floatFromInt(min)) - o;
            const b = @as(f64, @floatFromInt(max)) + 1 - o;
            if (d.* != 0) {
                first = @max(first, @min(a / d.*, b / d.*));
                end = @min(end, @max(a / d.*, b / d.*));
            } else if (a > 0 or b < 0) return null;
        }
        if (first > end) return null;
        var view: View = .{ .model = self, .first = if (when == .now or !self.in_stroke and !self.splits) self.done else self.lastStroke() };
        return ray.trace(&view, from, along, first, end);
    }

    /// Finds the place on the surface that is closest to a point. The distance is
    /// negative inside. If nothing is within `furthest`, the distance is
    /// `furthest`, or `-furthest` inside. The normal is 0 and the surface is NONE.
    pub fn closest(self: *const Model, point: [3]f32, furthest: f32) error{BadPoint}!ray.Hit {
        for (point) |v| if (!(@abs(v) <= nearby.FURTHEST)) return error.BadPoint;
        if (!(furthest >= 0)) return error.BadPoint;
        return nearby.closest(&self.file, self.grid(), .{ point[0], point[1], point[2] }, furthest);
    }

    /// The first step of the last stroke that is done, or that hasn't ended.
    fn lastStroke(self: *const Model) usize {
        var first = self.done - 1;
        while (self.steps.items[first].goes_on) first -= 1;
        return first;
    }

    /// The voxels before a step, for ray.trace and move.sourceOf.
    const View = struct {
        model: *const Model,
        first: usize,
        /// The last leaf that was looked at.
        origin: [3]i32 = @splat(1), // none
        slot: SlotOf(*const Leaf) = undefined,

        fn slotAt(self: *View, ijk: [3]i32) SlotOf(*const Leaf) {
            const origin = picovdb.leafOrigin(ijk);
            if (!std.mem.eql(i32, &origin, &self.origin)) {
                self.origin = origin;
                self.slot = self.model.leafBefore(self.first, origin);
            }
            return self.slot;
        }

        pub fn sizeAt(self: *View, ijk: [3]i32) i32 {
            if (self.slotAt(ijk).node() != null) return 1;
            // A region that a step changed has a node.
            if (self.model.regionAt(regionOf(ijk)).node() != null) return 8;
            return if (self.model.upperAt(ijk) != null) 128 else 4096;
        }

        pub fn surfaceAt(self: *View, ijk: [3]i32) ?u32 {
            return self.indexAt(ijk, .surface);
        }

        pub fn indexAt(self: *View, ijk: [3]i32, on: picovdb.Voxels) ?u32 {
            return indexIn(self.slotAt(ijk).node() orelse return null, ijk, on);
        }

        pub fn valueAt(self: *View, ijk: [3]i32) f32 {
            const own = self.model.grid();
            const leaf = switch (self.slotAt(ijk)) {
                .outside => return own.outside,
                .inside => return own.inside,
                .child => |leaf| leaf,
            };
            if (indexIn(leaf, ijk, .active)) |index| return self.model.file.getValue(own, index);
            const n = picovdb.leafCoordToOffset(ijk);
            return if (leaf.words[n >> 5].state >> @intCast(n & 31) & 1 != 0) own.inside else own.outside;
        }
    };

    // The arrays

    fn grid(self: *const Model) *picovdb.Grid {
        return &self.file.grids.items[0];
    }

    fn format(self: *const Model) Format {
        return @fromBackingInt(@intCast(self.grid().format));
    }

    /// No distance is further from zero than this.
    fn band(self: *const Model) f32 {
        return @max(self.grid().outside, -self.grid().inside);
    }

    /// Makes room in arrays that are as a file has them.
    fn start(self: *Model) Error!void {
        const gpa = self.gpa;
        const file = &self.file;
        const size = picovdb.formatSize(self.format());
        const painted = self.grid().colors != NONE;
        const values_end = if (painted) self.grid().colors * 4 / size else file.values.items.len / size;
        const surface_end = if (file.leaves.getLastOrNull()) |last| last.surface_base + picovdb.countWords(&last.words).children else 0;
        for (file.channels.items) |*own| {
            // An index is that of the value, as the grid has nothing before it.
            const before = @as(usize, own.first) * own.size();
            @memset(try own.data.addManyAt(gpa, 0, before), 0);
            own.first = 0;
            try self.fills.ensureUnusedCapacity(gpa, 1);
            const fill = try gpa.alloc(u8, own.size());
            @memset(fill, 0);
            self.fills.appendAssumeCapacity(fill);
        }
        try self.changes.appendNTimes(gpa, .{}, CHANNELS + file.channels.items.len);
        try self.changes.items[@backingInt(Array.grids)].reserve(gpa, @sizeOf(picovdb.Grid));
        self.changes.items[@backingInt(Array.grids)].all(@sizeOf(picovdb.Grid));
        self.lower_count = @intCast(file.lowers.items.len);
        for (file.lowers.items) |*lower| try self.changed_regions.put(gpa, self.originOf(lower), {});

        // The runs of a file have no room between them. Here each one starts
        // at a step.
        var ends: [3]u64 = .{ picovdb.VALUES_START, 0, 0 };
        for (file.leaves.items) |*leaf| {
            const counts = picovdb.countWords(&leaf.words);
            ends[0] = std.mem.alignForward(u64, ends[0], self.values.step) + counts.values;
            ends[1] = std.mem.alignForward(u64, ends[1], self.surface.step) + counts.children;
        }
        for (file.lowers.items) |*lower| ends[2] = std.mem.alignForward(u64, ends[2], self.leaves.step) + childCount(lower);
        // A quarter more than there is, so that the first edits needn't grow anything.
        self.values.end = std.math.cast(u32, values_end) orelse return error.GridTooLarge;
        self.surface.end = surface_end;
        try self.layOut(try room.atStep(ends[0] + ends[0] / 4, self.values.step), try room.atStep(ends[1] + ends[1] / 4, self.surface.step), painted);
        try self.growLeaves(try room.atStep(ends[2] + ends[2] / 4, self.leaves.step));
        self.spread(ends);
        try self.growItems(Lower, .lowers, &file.lowers, self.lower_count + self.lower_count / 4 + 1);
        try self.growItems(picovdb.Upper, .uppers, &file.uppers, file.uppers.items.len + 1);
        try self.growItems(picovdb.Root, .roots, &file.roots, file.uppers.items.len);
    }

    /// Moves the runs that a file has to where they are in a model. `ends` is
    /// where the last ones end then.
    fn spread(self: *Model, ends: [3]u64) void {
        const file = &self.file;
        self.values.end = @intCast(std.mem.alignForward(u64, ends[0], self.values.step));
        self.surface.end = @intCast(std.mem.alignForward(u64, ends[1], self.surface.step));
        const size = picovdb.formatSize(self.format());
        // From the last one down, as every run moves up.
        var value = self.values.end;
        var surface = self.surface.end;
        const leaf_count = if (self.lower_count == 0) 0 else file.lowers.items[self.lower_count - 1].leaf_base + childCount(&file.lowers.items[self.lower_count - 1]);
        var i = leaf_count;
        while (i > 0) {
            i -= 1;
            const leaf = &file.leaves.items[i];
            const counts = picovdb.countWords(&leaf.words);
            value -= std.mem.alignForward(u32, counts.values, self.values.step);
            surface -= std.mem.alignForward(u32, counts.children, self.surface.step);
            moveRun(file.values.items, size, leaf.value_base, value, counts.values);
            if (self.grid().colors != NONE) moveRun(file.values.items[@as(usize, self.grid().colors) * 4 ..], 4, leaf.surface_base, surface, counts.children);
            for (file.channels.items) |*own| {
                if (own.on == .active) moveRun(own.data.items, own.size(), leaf.value_base, value, counts.values) else moveRun(own.data.items, own.size(), leaf.surface_base, surface, counts.children);
            }
            leaf.value_base = value;
            leaf.surface_base = surface;
        }
        var end: u32 = @intCast(std.mem.alignForward(u64, ends[2], self.leaves.step));
        _ = self.leaves.take(end);
        i = self.lower_count;
        while (i > 0) {
            i -= 1;
            const lower = &file.lowers.items[i];
            const count = childCount(lower);
            end -= std.mem.alignForward(u32, count, self.leaves.step);
            moveRun(std.mem.sliceAsBytes(file.leaves.items), @sizeOf(Leaf), lower.leaf_base, end, count);
            lower.leaf_base = end;
        }
    }

    fn moveRun(bytes: []u8, size: usize, from: u32, to: u32, count: u32) void {
        @memmove(bytes[to * size ..][0 .. count * size], bytes[from * size ..][0 .. count * size]);
    }

    /// Lets arrays that are nearly full grow, which takes longest where a stroke
    /// has the least time for it. Returns false if all have enough room.
    pub fn makeRoom(self: *Model) Error!bool {
        const values_len = try self.values.roomier();
        const surface_len = try self.surface.roomier();
        const leaves_len = try self.leaves.roomier();
        const lowers = &self.file.lowers;
        const has_lowers = lowers.items.len - self.lower_count >= self.lower_count / 4;
        if (values_len != null or surface_len != null) try self.layOut(values_len orelse self.values.len, surface_len orelse self.surface.len, self.grid().colors != NONE);
        if (leaves_len) |len| try self.growLeaves(len);
        if (!has_lowers) try self.growItems(Lower, .lowers, lowers, 2 * self.lower_count);
        return values_len != null or surface_len != null or leaves_len != null or !has_lowers;
    }

    /// Makes room for this many values and surface voxels. The colors follow
    /// the values.
    fn layOut(self: *Model, values_len: u32, surface_len: u32, painted: bool) Error!void {
        const gpa = self.gpa;
        const size = picovdb.formatSize(self.format());
        const colors = std.mem.alignForward(usize, @as(usize, values_len) * size, 4);
        const len = colors + if (painted) @as(usize, surface_len) * 4 else 0;
        if (len / 4 >= NONE) return error.GridTooLarge;

        try self.values.reserve(gpa, values_len);
        try self.surface.reserve(gpa, surface_len);
        const changes = self.changes.items;
        try changes[@backingInt(Array.values)].reserve(gpa, len);
        for (self.file.channels.items, changes[CHANNELS..]) |*own, *own_changes| {
            const own_len = own.size() * @as(usize, if (own.on == .active) values_len else surface_len);
            try own.data.ensureTotalCapacityPrecise(gpa, own_len);
            try own_changes.reserve(gpa, own_len);
        }
        var values: @FieldType(picovdb.File, "values") = try .initCapacity(gpa, len);

        const old = &self.file.values;
        values.items.len = len;
        const kept = @min(self.values.end * @as(usize, size), old.items.len);
        @memcpy(values.items[0..kept], old.items[0..kept]);
        @memset(values.items[kept..], 0);
        if (self.grid().colors != NONE) {
            const old_colors = old.items[@as(usize, self.grid().colors) * 4 ..];
            const kept_colors = @min(@as(usize, self.surface.end) * 4, old_colors.len);
            @memcpy(values.items[colors..][0..kept_colors], old_colors[0..kept_colors]);
        }
        old.deinit(gpa);
        old.* = values;
        if (painted) self.grid().colors = @intCast(colors / 4);
        self.mark(.grids, 0, 1, @sizeOf(picovdb.Grid));
        changes[@backingInt(Array.values)].all(len);
        for (self.file.channels.items, changes[CHANNELS..]) |*own, *own_changes| {
            const own_len = own.size() * @as(usize, if (own.on == .active) values_len else surface_len);
            if (own_len == own.data.items.len) continue;
            const used = own.data.items.len;
            own.data.items.len = own_len;
            @memset(own.data.items[used..], 0);
            own_changes.all(own_len);
        }
        self.values.grow(values_len);
        self.surface.grow(surface_len);
    }

    fn growLeaves(self: *Model, len: u32) Error!void {
        try self.leaves.reserve(self.gpa, len);
        try self.growItems(Leaf, .leaves, &self.file.leaves, len);
        self.leaves.grow(len);
    }

    fn growItems(self: *Model, comptime T: type, array: Array, items: *std.ArrayList(T), len: usize) Error!void {
        const changes = &self.changes.items[@backingInt(array)];
        try changes.reserve(self.gpa, len * @sizeOf(T));
        const used = items.items.len;
        try items.resize(self.gpa, len);
        @memset(std.mem.sliceAsBytes(items.items[used..]), 0);
        changes.all(len * @sizeOf(T));
    }

    fn takeValues(self: *Model, count: u32) Error!u32 {
        return self.values.take(count) orelse {
            try self.layOut(try self.values.grown(count), self.surface.len, self.grid().colors != NONE);
            return self.values.take(count).?;
        };
    }

    fn takeSurface(self: *Model, count: u32) Error!u32 {
        return self.surface.take(count) orelse {
            try self.layOut(self.values.len, try self.surface.grown(count), self.grid().colors != NONE);
            return self.surface.take(count).?;
        };
    }

    /// Finds a run for the leaves that a lower node has, and for this many. It
    /// is the caller's until moveLeaves, and then too long until it is dropped.
    fn resizeLeaves(self: *Model, index: u32, count: u32) Error!room.Runs.Run {
        const run = runOf(&self.file.lowers.items[index]);
        const most = @max(run.count, count);
        const first = self.leaves.resize(run, most) orelse grown: {
            try self.growLeaves(try self.leaves.grown(most));
            break :grown self.leaves.resize(run, most).?;
        };
        return .{ .start = first, .count = most };
    }

    fn moveLeaves(self: *Model, index: u32, to: room.Runs.Run) void {
        const lower = &self.file.lowers.items[index];
        const run = runOf(lower);
        if (run.start == to.start) return;
        const leaves = self.file.leaves.items;
        @memcpy(leaves[to.start..][0..run.count], leaves[run.start..][0..run.count]);
        self.mark(.leaves, to.start, run.count, @sizeOf(Leaf));
        self.leaves.give(run.start, run.count);
        lower.leaf_base = to.start;
    }

    /// Takes back what a run has more than the leaves of its lower node need,
    /// or all of it if they haven't moved there.
    fn dropLeaves(self: *Model, index: u32, run: room.Runs.Run) void {
        self.leaves.drop(run, runOf(&self.file.lowers.items[index]));
    }

    fn mark(self: *Model, array: Array, first: usize, count: usize, size: usize) void {
        self.changes.items[@backingInt(array)].mark(first * size, count * size);
    }

    // The tree

    fn upperAt(self: *const Model, ijk: [3]i32) ?u32 {
        const key = picovdb.coordToKey(ijk);
        for (self.file.roots.items[0..self.grid().upper_count], 0..) |root, i| {
            if (std.mem.eql(u32, &root.key, &key)) return @intCast(i);
        }
        return null;
    }

    /// The lower node of a region, or the side that all of the region is on.
    fn regionAt(self: *const Model, origin: [3]i32) Slot {
        const upper = &self.file.uppers.items[self.upperAt(origin) orelse return .outside];
        return slotIn(&upper.words, upper.lower_base, picovdb.upperCoordToOffset(origin));
    }

    /// The first voxel of a region.
    fn originOf(self: *const Model, lower: *const Lower) [3]i32 {
        return picovdb.slotOrigin(picovdb.keyToCoord(self.file.roots.items[lower.upper].key), lower.slot, 7, 5);
    }

    /// Adds lower nodes to regions that have none. The regions after a new one
    /// move, and the leaves in them get a new link to them.
    fn addRegions(self: *Model, origins: []const [3]i32) Error!void {
        if (origins.len == 0) return;
        const file = &self.file;
        const count = self.lower_count + @as(u32, @intCast(origins.len));
        if (file.lowers.items.len < count) try self.growItems(Lower, .lowers, &file.lowers, @max(count, 2 * self.lower_count));
        for (origins) |origin| {
            if (self.upperAt(origin) != null) continue;
            const i = self.grid().upper_count;
            if (file.uppers.items.len == i) {
                try self.growItems(picovdb.Upper, .uppers, &file.uppers, 2 * i);
                try self.growItems(picovdb.Root, .roots, &file.roots, 2 * i);
            }
            file.roots.items[i] = .{ .key = picovdb.coordToKey(origin) };
            file.uppers.items[i] = .{ .lower_base = self.lower_count, .tile_base = 0, .words = @splat(.{ .state = 0, .value = 0, .counts = 0 }) };
            self.grid().upper_count += 1;
            self.mark(.roots, i, 1, @sizeOf(picovdb.Root));
            self.mark(.grids, 0, 1, @sizeOf(picovdb.Grid));
        }

        // From the last one down, as every node moves up.
        var from = self.lower_count;
        var to = count;
        var u = self.grid().upper_count;
        while (u > 0) {
            u -= 1;
            const upper = &file.uppers.items[u];
            var new: picovdb.UpperMask = .empty;
            for (origins) |origin| {
                if (std.mem.eql(u32, &picovdb.coordToKey(origin), &file.roots.items[u].key)) new.set(picovdb.upperCoordToOffset(origin));
            }
            var w = upper.words.len;
            while (w > 0) {
                w -= 1;
                const word = &upper.words[w];
                const old = word.state & word.value;
                var bits = old | new.masks[w];
                while (bits != 0) {
                    const n = 31 - @clz(bits);
                    const bit = @as(u32, 1) << @intCast(n);
                    bits ^= bit;
                    to -= 1;
                    if (old & bit != 0) {
                        from -= 1;
                        if (from == to) continue;
                        file.lowers.items[to] = file.lowers.items[from];
                        self.linkLeaves(to);
                    } else {
                        const state: u32 = if (word.state & bit != 0) ~@as(u32, 0) else 0;
                        file.lowers.items[to] = .{ .leaf_base = 0, .upper = u, .tile_base = 0, .slot = @intCast(w * 32 + n), .words = @splat(.{ .state = state, .value = 0, .counts = 0 }) };
                    }
                    self.mark(.lowers, to, 1, @sizeOf(Lower));
                }
                word.state |= new.masks[w];
                word.value |= new.masks[w];
            }
            upper.lower_base = to;
            _ = countSlots(&upper.words);
            self.mark(.uppers, u, 1, @sizeOf(picovdb.Upper));
        }
        self.lower_count = count;
    }

    /// Tells the leaves of a lower node where it is.
    fn linkLeaves(self: *Model, index: u32) void {
        const lower = &self.file.lowers.items[index];
        const count = childCount(lower);
        if (count == 0 or self.file.leaves.items[lower.leaf_base].lower == index) return;
        for (self.file.leaves.items[lower.leaf_base..][0..count]) |*leaf| leaf.lower = index;
        self.mark(.leaves, lower.leaf_base, count, @sizeOf(Leaf));
    }

    // Edits

    /// The leaves that an edit changes. Nothing is in the tree until commit.
    const Edit = struct {
        regions: std.AutoArrayHashMapUnmanaged([3]i32, Region) = .empty,
        leaves: std.ArrayList(NewLeaf) = .empty,
        /// The dabs that `withBothSides` returns.
        pairs: std.ArrayList(Dab) = .empty,
        /// Dabs near to a region or a leaf.
        near: std.ArrayList(Dab) = .empty,
        /// Regions without a lower node.
        missing: std.ArrayList([3]i32) = .empty,
        /// The leaves that a smooth, move, clay, flatten, or custom brush
        /// changes, and those next to them.
        area: Area = .{},
        /// What a smooth brush finds out about the surface under it.
        melt: melt.Melt = .{},
        /// What the leaves of `area.work` become, in the same order.
        results: std.ArrayList(Result) = .empty,
        /// The leaves that the surface may move to.
        close: std.AutoArrayHashMapUnmanaged([3]i32, LowerMask) = .empty,
        /// The dabs of a move brush. Short ones that its path joins to one leg
        /// are one dab here.
        swept: std.ArrayList(Dab) = .empty,
        /// The leaves that look for their surface voxels, and where those had
        /// their data. If active voxels have data too, a second part has theirs.
        looks: std.ArrayList(Look) = .empty,
        sources: std.ArrayList([512]u32) = .empty,
        /// The leaves that a region is about to have.
        list: std.ArrayList(Leaf) = .empty,

        fn deinit(self: *Edit, gpa: Allocator) void {
            inline for (comptime std.meta.fieldNames(Edit)) |name| @field(self, name).deinit(gpa);
        }

        fn clear(self: *Edit) void {
            inline for (comptime std.meta.fieldNames(Edit)) |name| @field(self, name).clearRetainingCapacity();
        }

        /// Gives back the memory of a large brush. It has to be cleared before.
        fn release(self: *Edit, gpa: Allocator) void {
            if (@max(self.area.leaves.capacity, self.sources.capacity) < 2048) return;
            self.deinit(gpa);
            self.* = .{};
        }

        /// Returns a copy of the dabs, with the other dab of the pair in place of
        /// each one that has a radius of 0. Two equal dabs do as much as one.
        fn withBothSides(self: *Edit, gpa: Allocator, dabs: []const Dab) Allocator.Error![]const Dab {
            try self.pairs.appendSlice(gpa, dabs);
            for (self.pairs.items, 0..) |*dab, i| if (dab.radius == 0) {
                dab.* = dabs[i ^ 1];
            };
            return self.pairs.items;
        }

        /// Marks the leaves at most so many from this one.
        fn markClose(self: *Edit, gpa: Allocator, leaf: [3]i32, steps: i32) Allocator.Error!void {
            var low = leaf;
            var high = leaf;
            for (&low, &high) |*from, *to| {
                from.* -= 8 * steps;
                to.* += 8 * steps;
            }
            var regions: Walk = .init(regionOf(low), regionOf(high), null, 0, 128);
            while (regions.next()) |region| {
                const mask = (try self.close.getOrPutValue(gpa, region, .empty)).value_ptr;
                var first: [3]usize = undefined;
                var last: [3]usize = undefined;
                for (&first, &last, region, low, high) |*from, *to, corner, a, b| {
                    from.* = @intCast(@divExact(@max(a - corner, 0), 8));
                    to.* = @intCast(@divExact(@min(b - corner, 120), 8));
                }
                for (first[0]..last[0] + 1) |x| for (first[1]..last[1] + 1) |y| {
                    const row = x << 8 | y << 4;
                    mask.setRangeValue(.{ .start = row | first[2], .end = (row | last[2]) + 1 }, true);
                };
            }
        }
    };

    const Region = struct {
        /// What the tree has here.
        old: Slot,
        cells: [LowerMask.bit_length]Cell = @splat(.unknown),
        /// The leaves with other values, those whose surface may have changed,
        /// and those that have to be written.
        changed: LowerMask = .empty,
        look: LowerMask = .empty,
        write: LowerMask = .empty,
        /// The leaves that `reblend` takes back to what they were before the last
        /// step.
        back: LowerMask = .empty,
        /// The node to be, and the run for its leaves.
        words: [128]picovdb.MaskWord = undefined,
        run: ?room.Runs.Run = null,
    };

    /// What a leaf is after the edit.
    const Cell = enum(u32) {
        outside,
        inside,
        /// The same as in the tree.
        unknown = std.math.maxInt(u32),
        /// 2 more than the index of the new leaf.
        _,

        fn of(new_leaf: usize) Cell {
            return @fromBackingInt(@intCast(new_leaf + 2));
        }

        fn leaf(self: Cell) ?u32 {
            return switch (self) {
                .outside, .inside => null,
                .unknown => unreachable,
                _ => @backingInt(self) - 2,
            };
        }
    };

    const NewLeaf = struct {
        planes: Planes,
        /// The voxels that have another value.
        moved: [8]u64 = @splat(0),
        /// The voxels whose cell the surface of another solid passes through.
        crossed: [8]u64 = @splat(0),
        old: ?u32,
        /// The number of the round seam in this leaf, for `Blend.seamAt`. NONE if
        /// there is no seam, or if its voxels need no data.
        seam: u32 = NONE,
        /// If the values, and what the surface voxels have, are in new runs.
        has_values: bool = false,
        has_surface: bool = false,
        record: Leaf,
    };

    /// What a leaf becomes.
    const Result = struct {
        is: enum { same, outside, inside, mixed },
        /// If it is mixed, and how many values it has then.
        new: NewLeaf,
        count: u32,
    };

    /// A new leaf that looks for its surface voxels.
    const Look = struct {
        /// Indices in the edit.
        region: u32,
        leaf: u32,
        slot: u32,
        /// What is at it and up from it: z counts fastest, then y, then x.
        cells: [8]Cell,
        /// If it differs from the leaf in the tree, and if its surface voxels
        /// have other data. How many voxels there are with either.
        is_new: bool = false,
        moves_surface: bool = false,
        counts: picovdb.Counts = undefined,
    };

    /// Where a leaf is, for a visitor of eachLeaf.
    const Place = struct {
        region: [3]i32,
        slot: u32,
        origin: [3]i32,
        old: Slot,
        /// From the middle of the leaf to the nearest dab.
        distance: f32,
        near: []const Dab,
    };

    /// Calls the visitor for each leaf that has voxels closer to a dab than
    /// `reach`, and maybe for some others.
    fn eachLeaf(self: *Model, dabs: []const Dab, reach: f32, visitor: anytype) !void {
        const near = &self.edit.near;
        var regions = self.regionsNear(dabs, reach, visitor.wants(.outside));
        while (regions.next()) |region| {
            const old = self.regionAt(region);
            if (old.node() == null and !visitor.wants(old)) continue;
            try self.findNear(region, dabs, reach);
            const first, const last = nodesNear(near.items, reach, 3) orelse continue;
            var leaves: Walk = .init(first, last, region, 16, 8);
            while (leaves.next()) |leaf| {
                const slot = picovdb.lowerCoordToOffset(leaf);
                const old_leaf = self.leafIn(old, slot);
                if (!visitor.wants(old_leaf)) continue;
                const distance = nearest(1, near.items, middleOf(leaf, 8))[0];
                if (distance >= reach + LEAF_RADIUS) continue;
                try visitor.visit(self, .{ .region = region, .slot = slot, .origin = leaf, .old = old_leaf, .distance = distance, .near = near.items });
            }
        }
    }

    /// The regions that may have voxels this near to a dab: all of them, or
    /// only those of the upper nodes.
    fn regionsNear(self: *const Model, dabs: []const Dab, reach: f32, everywhere: bool) Walk {
        var low, var high = nodesNear(dabs, reach, 7) orelse return .init(@splat(0), @splat(-1), null, 0, 128);
        if (everywhere) return .init(low, high, null, 0, 128);
        var box: picovdb.Box = .empty;
        for (self.file.roots.items[0..self.grid().upper_count]) |*root| {
            const upper = picovdb.keyToCoord(root.key);
            box.add(upper, .{ upper[0] + 4095, upper[1] + 4095, upper[2] + 4095 });
        }
        for (&low, &high, box.min, box.max) |*from, *to, min, max| {
            from.* = @max(from.*, min);
            to.* = @min(to.*, max);
        }
        return .init(low, high, null, 0, 128);
    }

    /// Keeps the dabs that may have voxels of a region this near.
    fn findNear(self: *Model, region: [3]i32, dabs: []const Dab, reach: f32) Error!void {
        const near = &self.edit.near;
        near.clearRetainingCapacity();
        for (dabs) |dab| {
            if (dab.distance(1, middleOf(region, 128))[0] < reach + 63.5 * @sqrt(3.0) + 0.1) try near.append(self.gpa, dab);
        }
    }

    /// What the tree has at a leaf.
    fn leafAt(self: *const Model, leaf: [3]i32) Slot {
        return self.leafIn(self.regionAt(leaf), picovdb.lowerCoordToOffset(leaf));
    }

    /// What a region has in a slot.
    fn leafIn(self: *const Model, region: Slot, slot: u32) Slot {
        const lower = &self.file.lowers.items[region.node() orelse return region];
        return slotIn(&lower.words, lower.leaf_base, slot);
    }

    /// The index of a region in the edit, which it joins if it isn't there.
    fn editRegion(self: *Model, origin: [3]i32) Error!usize {
        const entry = try self.edit.regions.getOrPut(self.gpa, origin);
        if (!entry.found_existing) entry.value_ptr.* = .{ .old = self.regionAt(origin) };
        return entry.index;
    }

    /// Gives the leaves near a dab new values.
    fn Reshape(comptime f: Format) type {
        return struct {
            is_add: bool,
            codec: Codec(f),

            fn wants(self: @This(), old: Slot) bool {
                return old != @as(Side, if (self.is_add) .inside else .outside);
            }

            fn visit(self: @This(), model: *Model, at: Place) !void {
                if (at.distance <= -(model.band() + LEAF_RADIUS)) {
                    const index = try model.editRegion(at.region);
                    const region = &model.edit.regions.values()[index];
                    region.cells[at.slot] = if (self.is_add) .inside else .outside;
                    region.changed.set(at.slot);
                    return;
                }
                const Eight = @Vector(8, f32);
                var before: [512]f32 = undefined;
                var after: [512]f32 = undefined;
                model.unpackSlot(f, self.codec, at.old, &before);
                for (0..64) |row| {
                    const distance = nearest(8, at.near, Area.placesOf(at.origin, @splat(0), row));
                    const old: Eight = before[row * 8 ..][0..8].*;
                    after[row * 8 ..][0..8].* = if (self.is_add) lesser(8, old, distance) else greater(8, old, -distance);
                }
                var stored: [512]Stored(f) = undefined;
                const result = packLeaf(f, self.codec, at.old, &before, &after, false, &stored);
                try model.setLeaf(f, at.region, at.slot, &result, &stored);
            }
        };
    }

    /// Puts the leaves with values near the dabs in the area: those that may have
    /// voxels nearer than `reach`, and those next to one that has.
    fn findLeaves(self: *Model, dabs: []const Dab, reach: f32, is_work: bool) Error!void {
        const gpa = self.gpa;
        const area = &self.edit.area;
        const near = &self.edit.near;
        const further = reach + 8 * @sqrt(3.0);
        const first, const last = nodesNear(dabs, reach + 8, 3) orelse return;
        var regions = self.regionsNear(dabs, reach + 8, false);
        while (regions.next()) |region| {
            const old = self.regionAt(region);
            if (old.node() == null) continue;
            try self.findNear(region, dabs, further);
            if (near.items.len == 0) continue;
            const index = try area.regionOf(gpa, region);
            var leaves: Walk = .init(first, last, region, 16, 8);
            while (leaves.next()) |leaf| {
                const slot = picovdb.lowerCoordToOffset(leaf);
                switch (self.leafIn(old, slot)) {
                    .outside => area.blocks.items[index][slot] = Area.OUTSIDE,
                    .inside => area.blocks.items[index][slot] = Area.INSIDE,
                    .child => {
                        const distance = nearest(1, near.items, middleOf(leaf, 8))[0];
                        if (distance < further + LEAF_RADIUS) try area.add(gpa, leaf, is_work and distance < reach + LEAF_RADIUS);
                    },
                }
            }
        }
    }

    /// The side of a leaf that has no surface, for `Area.findAround`. Others are too
    /// far from the dabs to matter.
    pub fn isInside(self: *const Model, ijk: [3]i32) bool {
        return self.leafAt(ijk) == .inside;
    }

    /// A smooth brush, for `changeSurface`.
    const Smoothing = struct {
        model: *Model,
        dabs: []const Dab,
        strength: f32,

        /// How far values can spread from the voxels that have one, in voxels.
        const SPREAD = smooth.PASSES;

        /// Returns how far from the dabs voxels can change, in voxels.
        fn reach(_: Smoothing, _: f32) f32 {
            return smooth.REACH;
        }

        fn apply(self: Smoothing, area: *Area, jobs: Jobs, outside: f32, inside: f32) Allocator.Error!void {
            try smooth.apply(self.model.gpa, area, &self.model.edit.melt, jobs, self.dabs, self.strength, outside, inside);
        }
    };

    /// A clay or flatten brush, for `Tipping`. `tips` is the file of the brush,
    /// from `TipBrush`.
    fn OwnTips(comptime tips: type) type {
        return struct {
            pub fn apply(_: @This(), area: *Area, jobs: Jobs, part: *const clay.Part, facing: *[2]?[3]f32, outside: f32, inside: f32) error{}!void {
                clay.apply(tips, area, jobs, part, facing, outside, inside);
            }
        };
    }

    /// One part of a clay, flatten, or custom brush, for `changeSurface`. A part
    /// is a few rounds of tips, as in clay.zig. `Tips` is an `OwnTips` or a
    /// `*const CustomBrush`.
    fn Tipping(comptime Tips: type) type {
        return struct {
            tips: Tips,
            part: *const clay.Part,
            /// The direction that the surface faces at the last tip of each side,
            /// or null before the first one. All parts of a call share it.
            facing: *[2]?[3]f32,

            /// As in `Smoothing`, but the tips also move the surface.
            const SPREAD: comptime_int = @ceil(clay.FURTHEST_IN_PART + smooth.REACH);

            /// Returns how far from the tips the part needs voxels, in voxels.
            fn reach(self: @This(), outside: f32) f32 {
                return self.part.reach(outside);
            }

            fn apply(self: @This(), area: *Area, jobs: Jobs, outside: f32, inside: f32) !void {
                try self.tips.apply(area, jobs, self.part, self.facing, outside, inside);
            }
        };
    }

    /// Gives the leaves near the dabs new values. `with` is a `Smoothing` or a
    /// `Tipping`. This finds the leaves that its `reach` and `SPREAD` ask for,
    /// reads their values into the area, and has its `apply` change them.
    fn changeSurface(self: *Model, comptime f: Format, dabs: []const Dab, with: anytype) !void {
        const Read = struct {
            model: *Model,
            codec: Codec(f),

            pub fn run(own: @This(), _: usize, first: usize, end: usize) void {
                const area = &own.model.edit.area;
                for (area.leaves.items[first..end], first..) |*place, i| {
                    const values = &area.values.items[i];
                    own.model.unpackSlot(f, own.codec, own.model.leafAt(place.leaf), values);
                    if (place.is_work) area.findAround(place, own.model) else area.next.items[i] = values.*;
                }
            }
        };
        const gpa = self.gpa;
        const area = &self.edit.area;
        const codec: Codec(f) = .init(self.grid());
        const reach = with.reach(codec.outside);
        try self.findLeaves(dabs, reach, true);
        // The surface can move into a leaf that has no values yet. Add each such
        // leaf that is within SPREAD of voxels with values.
        const SPREAD = @TypeOf(with).SPREAD;
        var first: usize = 0;
        for (0..(SPREAD + 7) / 8) |_| {
            var region: ?u32 = null;
            const end = area.leaves.items.len;
            for (first..end) |i| {
                const place = area.leaves.items[i]; // a copy, as the list can move
                if (place.region != region) {
                    region = place.region;
                    try self.findNear(area.regions.keys()[place.region], dabs, reach + 16);
                }
                const box = if (self.leafAt(place.leaf).node()) |leaf| boxOf(&storedOf(&self.file.leaves.items[leaf])) else [2][3]usize{ @splat(0), @splat(7) };
                for (area.around(&place), 0..) |block, n| {
                    if (block < Area.INSIDE or !isNextTo(box, n, SPREAD)) continue;
                    const leaf = Area.nextTo(place.leaf, n);
                    if (nearest(1, self.edit.near.items, middleOf(leaf, 8))[0] < reach + LEAF_RADIUS) try area.add(gpa, leaf, true);
                }
            }
            first = end;
        }
        try area.reserve(gpa);
        try area.listWork(gpa);
        self.jobs.each(area.leaves.items.len, Area.PART, Read{ .model = self, .codec = codec });
        try with.apply(area, self.jobs, codec.outside, codec.inside);
        try self.setLeaves(f, codec, false);
    }

    /// Moves the leaves near the dabs, which the path has already.
    fn moveSurface(self: *Model, comptime f: Format, dabs: []const Dab, length: f32) Error!void {
        const Sample = struct {
            model: *Model,
            codec: Codec(f),
            dabs: []const Dab,

            pub fn run(own: @This(), _: usize, first: usize, end: usize) void {
                const area = &own.model.edit.area;
                var source: PastValues(f) = undefined;
                source.init(own.model, own.codec);
                for (area.leaves.items[first..end], first..) |*place, i| {
                    const values = &area.values.items[i];
                    const slot = own.model.leafAt(place.leaf);
                    own.model.unpackSlot(f, own.codec, slot, values);
                    if (place.is_work) place.is_work = own.model.moveLeaf(f, &source, place.leaf, own.dabs, values, &area.rest.items[i]);
                    place.is_mixed = slot.node() != null or (place.is_work and !std.mem.allEqual(f32, values, if (slot == .inside) own.codec.inside else own.codec.outside));
                    area.next.items[i] = values.*;
                }
            }
        };
        // The passes take a surface into the leaves next to it, but not further.
        const Border = struct {
            model: *Model,

            pub fn run(own: @This(), _: usize, first: usize, end: usize) void {
                const places = own.model.edit.area.leaves.items;
                for (places[first..end]) |*place| {
                    if (!place.is_work) continue;
                    own.model.edit.area.findAround(place, own.model);
                    place.is_work = for (place.around) |block| {
                        if (block < Area.INSIDE and places[block].is_mixed) break true;
                    } else false;
                }
            }
        };
        const gpa = self.gpa;
        const area = &self.edit.area;
        const codec: Codec(f) = .init(self.grid());
        try self.findPast(f, codec, dabs);
        try self.findLeaves(dabs, 0, false);
        // Only voxels under the brush change, and only this near to the surface.
        try self.findClose(dabs, length + move.PASSES);
        const first, const last = nodesNear(dabs, 0, 3).?;
        for (self.edit.close.keys(), self.edit.close.values()) |region, *close| {
            try self.findNear(region, dabs, 0);
            if (self.edit.near.items.len == 0) continue;
            const index = try area.regionOf(gpa, region);
            var leaves: Walk = .init(first, last, region, 16, 8);
            while (leaves.next()) |leaf| {
                const slot = picovdb.lowerCoordToOffset(leaf);
                if (!close.isSet(slot) or nearest(1, self.edit.near.items, middleOf(leaf, 8))[0] >= LEAF_RADIUS) continue;
                const block = area.blocks.items[index][slot];
                if (block < Area.INSIDE) area.leaves.items[block].is_work = true else try area.add(gpa, leaf, true);
            }
        }
        try area.reserve(gpa);
        self.jobs.each(area.leaves.items.len, 4, Sample{ .model = self, .codec = codec, .dabs = dabs });
        self.jobs.each(area.leaves.items.len, 64, Border{ .model = self });
        try area.listWork(gpa);
        smooth.passes(area, self.jobs, move.step, codec.outside, codec.inside, 1);
        const has_data = self.hasPaint() or self.hasChannel(.active);
        try self.setLeaves(f, codec, has_data);
    }

    /// Marks the leaves that a surface near the dabs is this near to.
    fn findClose(self: *Model, dabs: []const Dab, reach: f32) Error!void {
        const gpa = self.gpa;
        const edit = &self.edit;
        const steps: i32 = @intFromFloat(@ceil(reach / 8));
        // Further than this it takes longer to find them than to look at all.
        const is_far = steps > 4;
        const away = 128 * @as(i32, @intFromFloat(@ceil(reach / 128)));
        const first, const last = nodesNear(dabs, reach + 8, 3) orelse return;
        var regions = self.regionsNear(dabs, reach + 8, false);
        while (regions.next()) |region| {
            const old = self.regionAt(region);
            if (old.node() == null) continue;
            if (is_far) {
                var around: Walk = .init(.{ region[0] - away, region[1] - away, region[2] - away }, .{ region[0] + away, region[1] + away, region[2] + away }, null, 0, 128);
                while (around.next()) |other| try edit.close.put(gpa, other, .full);
                continue;
            }
            const furthest = 8 * @sqrt(3.0) * @as(f32, @floatFromInt(steps)) + LEAF_RADIUS;
            try self.findNear(region, dabs, furthest);
            if (edit.near.items.len == 0) continue;
            var leaves: Walk = .init(first, last, region, 16, 8);
            while (leaves.next()) |leaf| {
                if (self.leafIn(old, picovdb.lowerCoordToOffset(leaf)).node() == null) continue;
                if (nearest(1, edit.near.items, middleOf(leaf, 8))[0] < furthest) try edit.markClose(gpa, leaf, steps);
            }
        }
    }

    /// Adds the leaves near the dabs to `past`, with their values from before the
    /// path. All voxels under the dabs get their new values from these.
    fn findPast(self: *Model, comptime f: Format, codec: Codec(f), dabs: []const Dab) Error!void {
        const Unpack = struct {
            model: *Model,
            codec: Codec(f),
            known: usize,

            pub fn run(own: @This(), _: usize, first: usize, end: usize) void {
                const past = &own.model.past;
                for (past.leaves.items[own.known..][first..end], past.values.items[own.known..][first..end]) |*place, *values| {
                    own.codec.unpack(&own.model.file, own.model.pastLeaf(place.leaf).node().?, values);
                }
            }
        };
        const gpa = self.gpa;
        const past = &self.past;
        const known = past.leaves.items.len;
        const first, const last = nodesNear(dabs, move.STENCIL, 3) orelse return;
        var regions = self.regionsNear(dabs, move.STENCIL, false);
        while (regions.next()) |region| {
            // Without leaves there are none to add: those that the path took away
            // were under its earlier dabs. A wide brush has many such regions.
            const lower = self.regionAt(region).node() orelse continue;
            if (childCount(&self.file.lowers.items[lower]) == 0) continue;
            try self.findNear(region, dabs, move.STENCIL);
            if (self.edit.near.items.len == 0) continue;
            const index = try past.regionOf(gpa, region);
            var leaves: Walk = .init(first, last, region, 16, 8);
            while (leaves.next()) |leaf| {
                const block = &past.blocks.items[index][picovdb.lowerCoordToOffset(leaf)];
                if (block.* != Area.NOTHING) continue;
                switch (self.pastLeaf(leaf)) {
                    .outside => block.* = Area.OUTSIDE,
                    .inside => block.* = Area.INSIDE,
                    .child => if (nearest(1, self.edit.near.items, middleOf(leaf, 8))[0] < move.STENCIL + LEAF_RADIUS) try past.add(gpa, leaf, false),
                }
            }
        }
        try past.values.resize(gpa, past.leaves.items.len);
        self.jobs.each(past.leaves.items.len - known, Area.PART, Unpack{ .model = self, .codec = codec, .known = known });
    }

    /// Takes the values of the voxels under the brush from before the path.
    /// Returns false if there are none.
    fn moveLeaf(self: *const Model, comptime f: Format, source: *PastValues(f), leaf: [3]i32, dabs: []const Dab, values: *Block, shares: *Block) bool {
        var buffer: [16]Dab = undefined;
        const near = smooth.dabsNear(Dab, dabs, leaf, 0, &buffer);
        const none: [8]bool = @splat(false);
        var under: [64][8]bool = @splat(none);
        var points: [64][3][8]f32 = undefined;
        var lows: [3]@Vector(8, f32) = @splat(@splat(std.math.inf(f32)));
        var highs: [3]@Vector(8, f32) = @splat(@splat(-std.math.inf(f32)));
        shares.* = @splat(0);
        for (&under, &points, 0..) |*is_under, *from, row| {
            const at = Area.placesOf(leaf, @splat(0), row);
            is_under.* = nearest(8, near, at) < @as(@Vector(8, f32), @splat(0));
            if (std.meta.eql(is_under.*, none)) continue;
            const back = self.path.trace(8, at);
            for (from, &lows, &highs, back.at) |*to, *least, *most, axis| {
                to.* = axis;
                least.* = lesser(8, least.*, axis);
                most.* = greater(8, most.*, axis);
            }
            const share: [8]f32 = move.shareOf(8, back.stretch);
            for (shares[row * 8 ..][0..8], share, is_under.*) |*to, v, is| to.* = if (is) v else 0;
        }
        var low: [3]f32 = undefined;
        var high: [3]f32 = undefined;
        for (&low, &high, lows, highs) |*least, *most, a, b| {
            least.* = @reduce(.Min, a);
            most.* = @reduce(.Max, b);
        }
        if (low[0] > high[0]) return false;

        // All that move.valueAt reads. Most leaves are far from the surface.
        const side = source.window.fill(.{ floorOf(low[0]) - 1, floorOf(low[1]) - 1, floorOf(low[2]) - 1 }, .{ floorOf(high[0]) + 2, floorOf(high[1]) + 2, floorOf(high[2]) + 2 }, source);
        for (&under, &points, 0..) |*is_under, *from, row| {
            for (values[row * 8 ..][0..8], is_under, 0..) |*value, is, i| {
                if (is) value.* = side orelse move.valueAt(source, .{ from[0][i], from[1][i], from[2][i] }, source.codec.outside, source.codec.inside);
            }
        }
        return true;
    }

    /// Values from before the path, for move.valueAt.
    fn PastValues(comptime f: Format) type {
        return struct {
            model: *const Model,
            codec: Codec(f),
            /// The values at hand: enough for a leaf, unless its voxels came
            /// from far apart.
            window: windows.Window(24),

            const Self = @This();

            fn init(self: *Self, model: *const Model, codec: Codec(f)) void {
                self.model = model;
                self.codec = codec;
                self.window.init();
            }

            pub fn rowsAt(self: *Self, first: [3]i32) @TypeOf(self.window).Rows {
                return self.window.rowsAt(first, self);
            }

            pub fn valuesOf(self: *const Self, leaf: [3]i32) windows.Values {
                const past = &self.model.past;
                return switch (past.blockAt(leaf)) {
                    Area.OUTSIDE => .{ .all = self.codec.outside },
                    Area.INSIDE => .{ .all = self.codec.inside },
                    // Regions without leaves aren't in the past. A leaf that isn't
                    // there is too far from the dabs for any point.
                    Area.NOTHING => .{ .all = if (self.model.pastLeaf(leaf) == .inside) self.codec.inside else self.codec.outside },
                    else => |block| .{ .each = &past.values.items[block] },
                };
            }
        };
    }

    /// What was at a leaf before the path.
    fn pastLeaf(self: *const Model, leaf: [3]i32) SlotOf(*const Leaf) {
        return self.leafBefore(self.done - @intFromBool(self.in_stroke), leaf);
    }

    /// What was at a leaf before a step that is done, or now for the next one.
    fn leafBefore(self: *const Model, first: usize, leaf: [3]i32) SlotOf(*const Leaf) {
        const region = regionOf(leaf);
        const slot = picovdb.lowerCoordToOffset(leaf);
        for (self.steps.items[first..self.done]) |*step| {
            if (step.regions.getPtr(region)) |kept| if (kept.find(slot)) |found| return found;
        }
        return switch (self.leafIn(self.regionAt(region), slot)) {
            .outside => .outside,
            .inside => .inside,
            .child => |index| .{ .child = &self.file.leaves.items[index] },
        };
    }

    /// Puts what the passes made of the leaves in the edit. Those that have a
    /// leaf already are written even if all values stay the same, if `always` is set.
    fn setLeaves(self: *Model, comptime f: Format, codec: Codec(f), always: bool) Error!void {
        const Pack = struct {
            model: *Model,
            codec: Codec(f),
            always: bool,

            pub fn run(own: @This(), _: usize, first: usize, end: usize) void {
                const edit = &own.model.edit;
                for (edit.area.work.items[first..end], edit.results.items[first..end]) |block, *result| {
                    const old = own.model.leafAt(edit.area.leaves.items[block].leaf);
                    // Many leaves have no surface before or after the edit.
                    if (old.node() == null and std.mem.allEqual(f32, &edit.area.values.items[block], if (old == .inside) own.codec.inside else own.codec.outside)) {
                        result.is = .same;
                        continue;
                    }
                    var before: [512]f32 = undefined;
                    own.model.unpackSlot(f, own.codec, old, &before);
                    result.* = packLeaf(f, own.codec, old, &before, &edit.area.values.items[block], own.always and old.node() != null, storedIn(f, &edit.area, block));
                }
            }
        };
        const edit = &self.edit;
        try edit.results.resize(self.gpa, edit.area.work.items.len);
        self.jobs.each(edit.results.items.len, Area.PART, Pack{ .model = self, .codec = codec, .always = always });
        for (edit.area.work.items, edit.results.items) |block, *result| {
            const leaf = edit.area.leaves.items[block].leaf;
            try self.setLeaf(f, regionOf(leaf), picovdb.lowerCoordToOffset(leaf), result, storedIn(f, &edit.area, block));
        }
    }

    /// What a leaf becomes with other values, which go to `out` as they are
    /// stored. It is the same if none of them differs, unless `always` is set.
    fn packLeaf(comptime f: Format, codec: Codec(f), old: Slot, before: *const [512]f32, after: *const [512]f32, always: bool, out: *[512]Stored(f)) Result {
        const new = codec.pack(before, after, out);
        const is_same = !always and std.mem.allEqual(u64, &new.moved, 0);
        return .{
            .is = if (is_same) .same else if (new.planes.side()) |side| switch (side) {
                .outside => .outside,
                .inside => .inside,
            } else .mixed,
            .new = .{ .planes = new.planes, .moved = new.moved, .old = old.node(), .record = undefined },
            .count = new.count,
        };
    }

    /// All values of a slot of a lower node.
    fn unpackSlot(self: *const Model, comptime f: Format, codec: Codec(f), slot: Slot, out: *[512]f32) void {
        switch (slot) {
            .outside => out.* = @splat(codec.outside),
            .inside => out.* = @splat(codec.inside),
            .child => |leaf| codec.unpack(&self.file, &self.file.leaves.items[leaf], out),
        }
    }

    /// Puts what a leaf becomes in the edit, with the values that it stores.
    fn setLeaf(self: *Model, comptime f: Format, region_origin: [3]i32, slot: u32, result: *const Result, values: []const Stored(f)) Error!void {
        if (result.is == .same) return;
        const index = try self.editRegion(region_origin);
        const region = &self.edit.regions.values()[index];
        region.cells[slot] = switch (result.is) {
            .same => unreachable,
            .outside => .outside,
            .inside => .inside,
            .mixed => mixed: {
                const new = try self.edit.leaves.addOne(self.gpa);
                new.* = result.new;
                new.record.value_base = try self.takeValues(result.count);
                new.has_values = true;
                @memcpy(self.file.valuesAs(f, new.record.value_base, result.count), values[0..result.count]);
                self.mark(.values, new.record.value_base, result.count, @sizeOf(Stored(f)));
                break :mixed .of(self.edit.leaves.items.len - 1);
            },
        };
        region.changed.set(slot);
    }

    /// What gives new surface its paint and its channels.
    const Given = struct {
        /// The color of a stamp or a shape. It covers nothing if they have none.
        color: picovdb.Color = @splat(0),
        /// Whether it takes them from the surface next to it.
        keeps_paint: bool = false,
        /// Whether it takes them from where the path of a move brush began.
        is_moved: bool = false,
    };

    /// Finds the surface voxels of the changed leaves. A voxel looks at its
    /// neighbors one up on each axis, so the leaves below look again too. If
    /// `join` has a `subset`, only the leaves in it look.
    fn resurface(self: *Model, comptime f: Format, given: Given, dabs: []const Dab, join: ?*const Join) Error!void {
        const edit = &self.edit;
        const codec: Codec(f) = .init(self.grid());
        const subset = if (join) |own| own.subset else null;
        if (subset) |own| try self.lookInSubset(f, codec, own) else for (0..edit.regions.count()) |r| {
            const changed = edit.regions.values()[r].changed;
            var slots = changed.iterator(.{});
            while (slots.next()) |slot| {
                const origin = picovdb.slotOrigin(edit.regions.keys()[r], @intCast(slot), 3, 4);
                for (0..8) |corner| {
                    const below = picovdb.slotOrigin(.{ origin[0] - 8, origin[1] - 8, origin[2] - 8 }, @intCast(corner), 3, 1);
                    const region = try self.editedRegionOf(below, r); // the regions may move
                    edit.regions.values()[region].look.set(picovdb.lowerCoordToOffset(below));
                }
            }
        }
        for (0..edit.regions.count()) |r| {
            const look = edit.regions.values()[r].look;
            var slots = look.iterator(.{});
            while (slots.next()) |slot| {
                const origin = picovdb.slotOrigin(edit.regions.keys()[r], @intCast(slot), 3, 4);
                const index = (try self.cellAt(f, codec, r, @intCast(slot))).leaf() orelse continue;
                var cells: [8]Cell = undefined;
                for (&cells, 0..) |*cell, corner| {
                    const at = picovdb.slotOrigin(origin, @intCast(corner), 3, 1);
                    cell.* = try self.cellAt(f, codec, try self.editedRegionOf(at, r), picovdb.lowerCoordToOffset(at));
                }
                try edit.looks.append(self.gpa, .{ .region = @intCast(r), .leaf = index, .slot = @intCast(slot), .cells = cells });
            }
        }
        if (edit.looks.items.len == 0) return;
        const has_color = given.color[3] > 0 or if (join) |own| if (own.solid.what.source()) |from| from.grid().colors != NONE else false else false;
        if (has_color and self.grid().colors == NONE) try self.layOut(self.values.len, self.surface.len, true);

        const has_paint = self.hasPaint();
        const has_active = self.hasChannel(.active);
        // The sources take more memory than the leaves, so only some at a time have them.
        var first: usize = 0;
        while (first < edit.looks.items.len) : (first += MOST_LOOKS) {
            const looks = edit.looks.items[first..@min(first + MOST_LOOKS, edit.looks.items.len)];
            try edit.sources.resize(self.gpa, looks.len * (1 + @as(usize, @intFromBool(has_active))));
            self.jobs.each(looks.len, 8, NewRecords(f){ .model = self, .codec = codec, .looks = looks, .given = given, .dabs = dabs, .join = join, .has_paint = has_paint, .has_active = has_active });
            for (looks) |*look| {
                if (!look.is_new) continue;
                const new = &edit.leaves.items[look.leaf];
                if (look.moves_surface) {
                    new.record.surface_base = try self.takeSurface(look.counts.children);
                    new.has_surface = true;
                    self.markData(.surface, new.record.surface_base, look.counts.children);
                }
                if (new.has_values) self.markData(.active, new.record.value_base, look.counts.values);
                edit.regions.values()[look.region].write.set(look.slot);
            }
            if (has_paint or has_active) self.jobs.each(looks.len, 16, MoveData{ .model = self, .looks = looks, .color = given.color, .join = join });
        }
    }

    /// Makes the leaves of `subset` look for their surface voxels. The cells of
    /// these voxels can end in leaves that aren't in `subset`. `reblend` keeps
    /// those as they are after the last step, so this takes them from
    /// `subset.tree`.
    fn lookInSubset(self: *Model, comptime f: Format, codec: Codec(f), subset: *const Subset) Error!void {
        const edit = &self.edit;
        for (subset.regions.keys(), subset.regions.values()) |origin, *leaves| {
            const r = try self.editRegion(origin);
            edit.regions.values()[r].look = leaves.*;
            var slots = leaves.iterator(.{});
            while (slots.next()) |slot| {
                const leaf = picovdb.slotOrigin(origin, @intCast(slot), 3, 4);
                for (1..8) |corner| {
                    const next = picovdb.slotOrigin(leaf, @intCast(corner), 3, 1);
                    const region = regionOf(next);
                    const at = picovdb.lowerCoordToOffset(next);
                    if (subset.has(region, at)) continue;
                    const index = try self.editedRegionOf(next, r);
                    const cell = &edit.regions.values()[index].cells[at];
                    if (cell.* != .unknown) continue;
                    // A region has the same lower node in both trees, but its
                    // leaves can differ.
                    const lower = &subset.tree.lowers.items[
                        edit.regions.values()[index].old.node() orelse {
                            cell.* = if (edit.regions.values()[index].old == .inside) .inside else .outside;
                            continue;
                        }
                    ];
                    cell.* = switch (slotIn(&lower.words, lower.leaf_base, at)) {
                        .outside => .outside,
                        .inside => .inside,
                        .child => |now| new: {
                            try edit.leaves.append(self.gpa, .{ .planes = codec.planesOf(&self.file, &subset.tree.leaves.items[now]), .old = null, .record = undefined });
                            break :new .of(edit.leaves.items.len - 1);
                        },
                    };
                }
            }
        }
    }

    /// Copies the data of voxels to the runs of the new leaves.
    const MoveData = struct {
        model: *Model,
        looks: []const Look,
        color: picovdb.Color,
        join: ?*const Join,

        pub fn run(self: MoveData, _: usize, first: usize, end: usize) void {
            const edit = &self.model.edit;
            for (self.looks[first..end], first..) |*look, i| {
                if (!look.is_new) continue;
                const new = &edit.leaves.items[look.leaf];
                if (look.moves_surface) self.copy(look, .surface, edit.sources.items[i][0..look.counts.children], new.record.surface_base);
                if (new.has_values and edit.sources.items.len > self.looks.len) self.copy(look, .active, edit.sources.items[self.looks.len + i][0..look.counts.values], new.record.value_base);
            }
        }

        fn copy(self: MoveData, look: *const Look, on: picovdb.Voxels, from: []const u32, to: u32) void {
            self.model.copyData(on, from, to, self.color);
            if (self.join) |join| if (join.solid.what.source() != null) self.model.copyOther(join, look, on, from, to);
        }
    };

    /// The region that holds a leaf. It is mostly the one with index r.
    fn editedRegionOf(self: *Model, leaf: [3]i32, r: usize) Error!usize {
        const origin = regionOf(leaf);
        return if (std.mem.eql(i32, &origin, &self.edit.regions.keys()[r])) r else self.editRegion(origin);
    }

    /// What a leaf is after the edit, with its planes.
    fn cellAt(self: *Model, comptime f: Format, codec: Codec(f), r: usize, slot: u32) Error!Cell {
        const region = &self.edit.regions.values()[r];
        const cell = &region.cells[slot];
        if (cell.* != .unknown) return cell.*;
        switch (self.leafIn(region.old, slot)) {
            .outside => cell.* = .outside,
            .inside => cell.* = .inside,
            .child => |leaf| {
                cell.* = .of(self.edit.leaves.items.len);
                try self.edit.leaves.append(self.gpa, .{ .planes = codec.planesOf(&self.file, &self.file.leaves.items[leaf]), .old = leaf, .record = undefined });
            },
        }
        return cell.*;
    }

    /// Makes the records of new leaves, and finds where their voxels had their
    /// data. The runs for that data are still to be taken.
    fn NewRecords(comptime f: Format) type {
        return struct {
            model: *Model,
            codec: Codec(f),
            looks: []Look,
            given: Given,
            dabs: []const Dab,
            join: ?*const Join,
            has_paint: bool,
            has_active: bool,

            pub fn run(self: @This(), _: usize, first: usize, end: usize) void {
                const sources = self.model.edit.sources.items;
                for (self.looks[first..end], first..) |*look, i| {
                    self.make(look, &sources[i], if (self.has_active) &sources[self.looks.len + i] else null);
                }
            }

            fn make(self: @This(), look: *Look, of_surface: *[512]u32, of_active: ?*[512]u32) void {
                const model = self.model;
                const edit = &model.edit;
                const new = &edit.leaves.items[look.leaf];
                const origin = picovdb.slotOrigin(edit.regions.keys()[look.region], look.slot, 3, 4);
                var near_planes: [8]*const Planes = undefined;
                for (look.cells, &near_planes) |cell, *planes| planes.* = if (cell.leaf()) |i| &edit.leaves.items[i].planes else if (cell == .inside) &Planes.inside else &Planes.outside;
                const surface = Planes.surface(&near_planes);

                const old = if (new.old) |leaf| &model.file.leaves.items[leaf] else null;
                const was: [8]u64 = if (old) |leaf| surfaceOf(leaf) else @splat(0);
                const same_surface = std.mem.eql(u64, &was, &surface);
                look.is_new = new.has_values or !same_surface;
                if (!look.is_new) return;

                // New surface has the paint of the brush or the other solid. So has
                // a voxel that was on the surface before, if they gave it its value
                // and their surface passes through its cell.
                var painted: [8]u64 = undefined;
                for (&painted, surface, was) |*plane, now, before| plane.* = now & ~before;
                // On a round seam a voxel has the paint of the nearer surface.
                const seam: ?Seam = if (new.seam != NONE) self.join.?.blend.?.seamAt(new.seam) else null;
                if (seam) |own| for (&painted, surface, own.others) |*plane, now, others| {
                    plane.* = now & others;
                };
                // A leaf under a move brush always has new values.
                const is_moved = self.given.is_moved and new.has_values;
                var buffer: [16]Dab = undefined;
                const near = smooth.dabsNear(Dab, self.dabs, origin, 2, &buffer);
                if (seam == null and !self.given.keeps_paint and self.has_paint) {
                    for (&painted, surface, was, new.moved, new.crossed, 0..) |*plane, now, before, moved, crossed, x| {
                        plane.* |= now & before & moved & crossed;
                        var bits = if (near.len == 0) 0 else now & before & moved;
                        while (bits != 0) : (bits &= bits - 1) {
                            if (passesThrough(near, picovdb.slotOrigin(origin, @intCast(x * 64 + @ctz(bits)), 0, 3))) plane.* |= bits & -%bits;
                        }
                    }
                }

                const record = &new.record;
                record.slot = look.slot;
                if (!new.has_values) record.value_base = old.?.value_base;
                record.words, look.counts = new.planes.words(&surface);
                record.surface_base = if (old) |leaf| leaf.surface_base else 0;
                look.moves_surface = !same_surface or !std.mem.allEqual(u64, &painted, 0) or (is_moved and self.has_paint);

                var values: Block = undefined;
                if (is_moved) self.codec.unpackPlanes(&model.file, &new.planes, new.record.value_base, &values);
                if (look.moves_surface and self.has_paint) {
                    findSources(of_surface, &surface, &was, &painted, record.surface_base);
                    if (is_moved) model.findMovedSources(of_surface, &surface, near, origin, &values, .surface);
                    if (self.given.keeps_paint) model.findNearSources(of_surface, &surface, origin, .surface);
                    if (seam) |*own| self.join.?.blend.?.findSources(own, of_surface, &surface, origin, .surface);
                }
                if (new.has_values) if (of_active) |from| {
                    const had: [8]u64 = if (old) |leaf| storedOf(leaf) else @splat(0);
                    findSources(from, &new.planes.stored, &had, if (seam) |*own| &own.others else &@splat(0), if (old) |leaf| leaf.value_base else 0);
                    if (is_moved) model.findMovedSources(from, &new.planes.stored, near, origin, &values, .active);
                    if (self.given.keeps_paint) model.findNearSources(from, &new.planes.stored, origin, .active);
                    if (seam) |*own| self.join.?.blend.?.findSources(own, from, &new.planes.stored, origin, .active);
                };
            }
        };
    }

    /// Finds where the voxels of a leaf under a move brush had their data
    /// before the path. If nothing near there had any, they keep what they have.
    fn findMovedSources(self: *const Model, from: *[512]u32, now: *const [8]u64, near: []const Dab, origin: [3]i32, values: *const Block, on: picovdb.Voxels) void {
        var points: [3][512]f32 = @splat(@splat(0));
        var which: [512]*u32 = undefined;
        var count: usize = 0;
        var next: usize = 0;
        for (now, 0..) |plane, x| {
            var bits = plane;
            while (bits != 0) : (bits &= bits - 1) {
                const n = x * 64 + @ctz(bits);
                const at = pointOf(picovdb.slotOrigin(origin, @intCast(n), 0, 3));
                const own = &from[next];
                next += 1;
                if (nearest(1, near, at)[0] >= 0) continue;
                const inner: [3]f32 = if (on == .surface) move.surfaceIn(values, n) else @splat(0);
                for (&points, at, inner) |*axis, v, add| axis[count] = v[0] + add;
                which[count] = own;
                count += 1;
            }
        }
        var data: View = .{ .model = self, .first = self.done - @intFromBool(self.in_stroke) };
        var i: usize = 0;
        while (i < count) : (i += 8) {
            const back = self.path.trace(8, .{ points[0][i..][0..8].*, points[1][i..][0..8].*, points[2][i..][0..8].* }).at;
            const before = [3][8]f32{ back[0], back[1], back[2] };
            for (which[i..@min(i + 8, count)], 0..) |own, k| {
                if (move.sourceOf(&data, .{ before[0][k], before[1][k], before[2][k] }, on)) |index| own.* = index;
            }
        }
    }

    /// Finds a source for the voxels of a leaf that have none.
    fn findNearSources(self: *const Model, from: *[512]u32, now: *const [8]u64, origin: [3]i32, on: picovdb.Voxels) void {
        var accessor: picovdb.Accessor = .init(&self.file, self.grid());
        var had: ?DataMask = null;
        var count: usize = 0;
        for (now, 0..) |plane, x| {
            var bits = plane;
            while (bits != 0) : (bits &= bits - 1) {
                defer count += 1;
                if (from[count] != NONE) continue;
                if (had == null) had = .init(&accessor, origin, on);
                from[count] = had.?.nearestSource(&accessor, @intCast(x * 64 + @ctz(bits)));
            }
        }
    }

    /// If surface voxels have anything besides the shape.
    fn hasPaint(self: *const Model) bool {
        return self.grid().colors != NONE or self.hasChannel(.surface);
    }

    fn hasChannel(self: *const Model, on: picovdb.Voxels) bool {
        for (self.file.channels.items) |*own| if (own.on == on) return true;
        return false;
    }

    /// Copies the data of voxels to a run. NONE stands for a new one.
    fn copyData(self: *Model, on: picovdb.Voxels, from: []const u32, to: u32, new: picovdb.Color) void {
        if (on == .surface and self.grid().colors != NONE) {
            const all = self.file.colorsOf(self.grid(), 0, self.surface.len);
            for (all[to..][0..from.len], from) |*own, source| own.* = if (source == NONE) new else all[source];
        }
        for (self.file.channels.items, self.fills.items) |*own, fill| {
            if (own.on != on) continue;
            for (from, to..) |source, i| @memcpy(own.run(@intCast(i), 1), if (source == NONE) fill else own.run(source, 1));
        }
    }

    /// Gives the new voxels of a run what the grid that they came from has.
    fn copyOther(self: *Model, join: *const Join, look: *const Look, on: picovdb.Voxels, from: []const u32, to: u32) void {
        if (std.mem.findScalar(u32, from, NONE) == null) return;
        const what = join.solid.what;
        const source = what.source().?;
        var accessor: picovdb.Accessor = .init(source.file, source.grid());
        const new = &self.edit.leaves.items[look.leaf];
        const words = &new.record.words;
        const seam: ?Seam = if (new.seam != NONE) join.blend.?.seamAt(new.seam) else null;
        const origin = picovdb.slotOrigin(self.edit.regions.keys()[look.region], look.slot, 3, 4);
        // The surface as it is now tells the way back to where it was.
        var window: windows.Window(9) = undefined;
        if (what == .grown) {
            var values: NewValues = .{ .model = self, .look = look, .origin = origin };
            window.init();
            if (window.fill(origin, .{ origin[0] + 8, origin[1] + 8, origin[2] + 8 }, &values)) |value| window.values = @splat(value);
        }
        var next: usize = 0;
        for (words, 0..) |word, w| {
            var bits = if (on == .surface) word.value & word.state else word.value;
            while (bits != 0) : (bits &= bits - 1) {
                const i = next;
                next += 1;
                if (from[i] != NONE) continue;
                const ijk = picovdb.slotOrigin(origin, @intCast(w * 32 + @ctz(bits)), 0, 3);
                const found = switch (what) {
                    .shape => unreachable,
                    .grid => |grid_| grid_.sourceOf(&accessor, if (seam) |*own| own.foot(ijk) else ijk, on),
                    .grown => |grown| grown.sourceOf(&accessor, ijk, paints.surfaceAt(&window, ijk), on),
                } orelse continue;
                const index: u32 = to + @as(u32, @intCast(i));
                if (on == .surface and source.grid().colors != NONE) self.file.colorsOf(self.grid(), index, 1)[0] = source.file.colorsOf(source.grid(), found, 1)[0];
                for (self.file.channels.items) |*own| {
                    if (own.on != on) continue;
                    if (source.channelLike(own)) |theirs| @memcpy(own.run(index, 1), theirs.run(found, 1));
                }
            }
        }
    }

    /// The values that a leaf of the edit and those one up from it are about to
    /// have, for a window.
    const NewValues = struct {
        model: *const Model,
        look: *const Look,
        /// The first voxel of the leaf.
        origin: [3]i32,
        block: Block = undefined,

        pub fn valuesOf(self: *NewValues, leaf: [3]i32) windows.Values {
            const model = self.model;
            var corner: usize = 0;
            for (leaf, self.origin) |v, from| corner = corner * 2 + @intFromBool(v > from);
            const cell = self.look.cells[corner];
            const new = &model.edit.leaves.items[cell.leaf() orelse return .{ .all = if (cell == .inside) model.grid().inside else model.grid().outside }];
            const first = if (new.has_values) new.record.value_base else model.file.leaves.items[new.old.?].value_base;
            switch (model.format()) {
                _ => unreachable,
                inline else => |f| Codec(f).init(model.grid()).unpackPlanes(&model.file, &new.planes, first, &self.block),
            }
            return .{ .each = &self.block };
        }
    };

    fn markData(self: *Model, on: picovdb.Voxels, first: u32, count: u32) void {
        if (on == .surface and self.grid().colors != NONE) self.mark(.values, @as(usize, self.grid().colors) + first, count, 4);
        for (self.file.channels.items, CHANNELS..) |*own, array| {
            if (own.on == on) self.mark(@fromBackingInt(@intCast(array)), first, count, own.size());
        }
    }

    /// Paints the surface voxels near a dab.
    const PaintDabs = struct {
        color: picovdb.Color,

        fn wants(_: PaintDabs, old: Slot) bool {
            return old.node() != null;
        }

        fn visit(self: PaintDabs, model: *Model, at: Place) !void {
            const leaf = at.old.node().?;
            const old = model.file.leaves.items[leaf]; // a copy, as the array may grow
            const surface = surfaceOf(&old);
            var colors: [512]picovdb.Color = undefined;
            var any = false;
            var i: u32 = 0;
            for (surface, 0..) |plane, x| {
                var bits = plane;
                while (bits != 0) : (bits &= bits - 1) {
                    const ijk = picovdb.slotOrigin(at.origin, @intCast(x * 64 + @ctz(bits)), 0, 3);
                    const below = if (model.grid().colors == NONE) @as(picovdb.Color, @splat(0)) else model.file.colorsOf(model.grid(), old.surface_base + i, 1)[0];
                    // The edge of a dab fades over one voxel.
                    const cover = std.math.clamp(0.5 - nearest(1, at.near, pointOf(ijk))[0], 0, 1);
                    colors[i] = if (cover > 0) color.over(below, self.color, cover) else below;
                    any = any or !std.mem.eql(u8, &colors[i], &below);
                    i += 1;
                }
            }
            if (any) try model.setColors(at.region, leaf, &colors);
        }
    };

    /// Puts new colors of the surface voxels of a leaf in the edit.
    fn setColors(self: *Model, region_origin: [3]i32, leaf: u32, colors: *const [512]picovdb.Color) Error!void {
        const old = self.file.leaves.items[leaf];
        if (self.grid().colors == NONE) try self.layOut(self.values.len, self.surface.len, true);
        const region = try self.editRegion(region_origin);
        try self.edit.leaves.ensureUnusedCapacity(self.gpa, 1);
        var new: NewLeaf = .{ .planes = undefined, .old = leaf, .has_surface = true, .record = old };
        const count = picovdb.countWords(&old.words).children;
        new.record.surface_base = try self.takeSurface(count);
        var from: [512]u32 = undefined;
        for (from[0..count], old.surface_base..) |*source, k| source.* = @intCast(k);
        self.copyData(.surface, from[0..count], new.record.surface_base, undefined);
        self.markData(.surface, new.record.surface_base, count);
        @memcpy(self.file.colorsOf(self.grid(), new.record.surface_base, count), colors[0..count]);
        self.edit.regions.values()[region].cells[old.slot] = .of(self.edit.leaves.items.len);
        self.edit.regions.values()[region].write.set(old.slot);
        self.edit.leaves.appendAssumeCapacity(new);
    }

    // Edits of the whole model

    // Without an op the other solid takes the place of the model.

    /// The regions with something that an op can change.
    fn findRegions(self: *const Model, solid: *const Solid, op: ?Op, found: *solids.Regions) solids.Error!void {
        if (op == null or op == .@"union") try solid.addRegions(self.gpa, found);
        if (op == .@"union") return;
        for (self.file.roots.items[0..self.grid().upper_count], self.file.uppers.items[0..self.grid().upper_count]) |root, *upper| {
            for (&upper.words, 0..) |word, w| {
                var bits = word.state | word.value; // not those that are outside
                while (bits != 0) : (bits &= bits - 1) {
                    const region = picovdb.slotOrigin(picovdb.keyToCoord(root.key), @intCast(w * 32 + @ctz(bits)), 7, 5);
                    if (op != .subtract or solid.reaches(region)) try found.put(self.gpa, region, {});
                }
            }
        }
    }

    /// Combines the model with another solid, as one step to undo. `combined` is
    /// what the step keeps for `reblend`, or null if it can't get another blend.
    fn combineWith(self: *Model, what: Solid.What, new_color: picovdb.Color, op: Op, blend: f32, combined: ?Combined) CombineError!void {
        if (!isBlend(blend)) return error.BadBlend;
        var join: Join = undefined;
        try join.init(self, what, new_color, op);
        defer join.deinit();
        join.combined = combined;
        if (blend > 0) try join.reshapeRound(blend) else try join.reshape(&join.solid, join.regions.keys());
        try join.finish();
    }

    fn isBlend(blend: f32) bool {
        return blend >= 0 and blend <= blends.FURTHEST;
    }

    /// Puts a grown grid in the place of the model, as one step to undo.
    fn replace(self: *Model, grown: *const Grown) solids.Error!void {
        var join: Join = undefined;
        try join.init(self, .{ .grown = grown }, @splat(0), null);
        defer join.deinit();
        try join.reshape(&join.solid, join.regions.keys());
        try join.finish();
    }

    /// An edit of the whole model. The regions can be given their distances some at
    /// a time. The tree stays as it is until the end.
    pub const Join = struct {
        model: *Model,
        /// There is a lane for each.
        jobs: Jobs,
        solid: Solid,
        new_color: picovdb.Color,
        op: ?Op,
        /// Those with something to change.
        regions: solids.Regions,
        lanes: []solids.Lane,
        /// Makes the seam round. Null if the edit has no blend.
        blend: ?Blend = null,
        /// The leaves that the edit is limited to, or null for all.
        subset: ?*const Subset = null,
        /// What the step keeps for `reblend`, or null if that can't change it.
        combined: ?Combined = null,

        /// It is too large to copy.
        pub fn init(self: *Join, model: *Model, what: Solid.What, new_color: picovdb.Color, op: ?Op) solids.Error!void {
            const gpa = model.gpa;
            const source = what.source();
            const has_paint = model.hasPaint() or new_color[3] > 0 or if (source) |from| from.grid().colors != NONE else false;
            self.* = .{ .model = model, .jobs = model.jobs, .solid = try .init(what, model.band(), has_paint), .new_color = new_color, .op = op, .regions = .empty, .lanes = &.{} };
            errdefer self.regions.deinit(gpa);
            try model.findRegions(&self.solid, op, &self.regions);
            self.lanes = try gpa.alloc(solids.Lane, self.jobs.count);
            for (self.lanes) |*lane| lane.init(&self.solid);
        }

        /// The model stays as it was if the edit isn't finished.
        pub fn deinit(self: *Join) void {
            const gpa = self.model.gpa;
            self.model.abandon();
            self.model.edit.clear();
            for (self.lanes) |*lane| lane.deinit(gpa);
            gpa.free(self.lanes);
            if (self.blend) |*blend| blend.deinit();
            self.regions.deinit(gpa);
        }

        /// The slots of a region that the edit can change.
        pub fn wantedIn(self: *const Join, region: [3]i32) LowerMask {
            const all: LowerMask = if (self.subset) |subset| subset.regions.get(region) orelse .empty else .full;
            const old = self.model.regionAt(region);
            const index = old.node() orelse return if (self.op == null or self.op.?.wants(old)) all else .empty;
            const op = self.op orelse return all;
            var wanted = all;
            for (&wanted.masks, &self.model.file.lowers.items[index].words) |*mask, word| {
                mask.* &= if (op == .@"union") ~(word.state & ~word.value) else word.state | word.value;
            }
            return wanted;
        }

        /// Limits the edit to the leaves that a seam with a blend of up to `most`
        /// can change, and puts them in `subset`. This includes the leaves below
        /// each such leaf, as the cells of their last voxels end in it.
        fn keepTo(self: *Join, subset: *Subset, most: f32) solids.Error!void {
            const model = self.model;
            const gpa = model.gpa;
            var seam: Blend = undefined;
            try seam.init(gpa, self.jobs, &model.file, model.band(), self.solid.what, self.op.?, most, .nothing);
            defer seam.deinit();
            try seam.find();
            for (seam.regions.keys(), seam.near) |region, *near| {
                var slots = near.leaves.iterator(.{});
                while (slots.next()) |slot| {
                    const leaf = picovdb.slotOrigin(region, @intCast(slot), 3, 4);
                    for (0..8) |corner| {
                        const below = picovdb.slotOrigin(.{ leaf[0] - 8, leaf[1] - 8, leaf[2] - 8 }, @intCast(corner), 3, 1);
                        const own = try subset.regions.getOrPutValue(gpa, regionOf(below), .empty);
                        own.value_ptr.set(picovdb.lowerCoordToOffset(below));
                    }
                }
            }
            self.regions.clearRetainingCapacity();
            for (subset.regions.keys()) |region| try self.regions.put(gpa, region, {});
            self.subset = subset;
        }

        /// Gives the leaves of some regions new values. The solid is that of the
        /// edit, or has distances that were worked out before.
        pub fn reshape(self: *Join, solid: *const Solid, regions: []const [3]i32) solids.Error!void {
            switch (self.model.format()) {
                _ => unreachable,
                inline else => |f| try self.reshapeAs(f, solid, regions),
            }
        }

        /// Gives the leaves of all regions new values, with a round seam.
        /// `radius` is the blend, in voxels.
        fn reshapeRound(self: *Join, radius: f32) solids.Error!void {
            const model = self.model;
            const has_paint = self.solid.has_surface;
            self.blend = @as(Blend, undefined);
            const blend = &self.blend.?;
            blend.init(model.gpa, self.jobs, &model.file, model.band(), self.solid.what, self.op.?, radius, if (model.hasChannel(.active)) .all else if (has_paint) .surface else .nothing) catch |err| {
                self.blend = null;
                return err;
            };
            try blend.find();
            // The regions with a seam come first, in the order of
            // `blend.regions`, so that the numbers that `blend.make` takes and
            // returns count for both lists. Some regions aren't in `self.regions`
            // yet, as a seam can be further out than the bands of both solids.
            var all = try blend.regions.clone(model.gpa);
            for (self.regions.keys()) |region| all.put(model.gpa, region, {}) catch |err| {
                all.deinit(model.gpa);
                return err;
            };
            self.regions.deinit(model.gpa);
            self.regions = all;
            const seams = blend.regions.count();
            var first: usize = 0;
            while (first < seams) {
                const end = try blend.make(first);
                try self.reshape(&self.solid, self.regions.keys()[first..end]);
                first = end;
            }
            try self.reshape(&self.solid, self.regions.keys()[seams..]);
        }

        fn reshapeAs(self: *Join, comptime f: Format, solid: *const Solid, regions: []const [3]i32) solids.Error!void {
            if (regions.len == 0) return;
            const model = self.model;
            const gpa = model.gpa;
            const Work = Reshaped(f);
            // Some regions at a time, so that few have their values twice.
            const parts = try gpa.alloc(Work.Part, @min(regions.len, 4 * @as(usize, self.jobs.count)));
            defer gpa.free(parts);
            @memset(parts, .{});
            defer for (parts) |*part| part.deinit(gpa);
            var first: usize = 0;
            while (first < regions.len) : (first += parts.len) {
                const some = regions[first..@min(first + parts.len, regions.len)];
                self.jobs.each(some.len, 1, Work{ .join = self, .solid = solid, .codec = .init(model.grid()), .regions = some, .parts = parts });
                for (some, parts[0..some.len]) |region, *part| try part.put(model, region);
            }
        }

        /// Finds the surface voxels of the leaves that have new values, and gives
        /// them their data.
        fn resurface(self: *Join) solids.Error!void {
            switch (self.model.format()) {
                _ => unreachable,
                inline else => |f| try self.model.resurface(f, .{ .color = self.new_color }, &.{}, self),
            }
        }

        /// Puts it in the tree.
        pub fn finish(self: *Join) solids.Error!void {
            const model = self.model;
            try self.resurface();
            try model.commit(true);
            // If the edit changed nothing, there is no step.
            if (model.in_stroke) model.steps.items[model.done - 1].combined = self.combined;
            model.edit.clear();
            model.endStroke();
        }
    };

    /// The leaves that `reblend` works out again, and the tree that it
    /// exchanges with that of the model to do so.
    const Subset = struct {
        /// The leaves of each region, by its first voxel.
        regions: std.AutoArrayHashMapUnmanaged([3]i32, LowerMask) = .empty,
        /// The tree from before the last step. `reblend` exchanges it with that
        /// of the model while it works out the edit. Then this is the tree from
        /// after the step.
        tree: Tree,

        fn deinit(self: *Subset, gpa: Allocator) void {
            self.regions.deinit(gpa);
            self.tree.deinit(gpa);
        }

        fn has(self: *const Subset, region: [3]i32, slot: u32) bool {
            const leaves = self.regions.getPtr(region) orelse return false;
            return leaves.isSet(slot);
        }
    };

    /// The lower nodes, leaves, and bounds of a model before or after a step. The
    /// upper nodes are the same in both, and the data of the voxels stays in the
    /// model.
    const Tree = struct {
        lowers: std.ArrayList(Lower) = .empty,
        leaves: std.ArrayList(Leaf) = .empty,
        bounds: picovdb.Box,

        fn deinit(self: *Tree, gpa: Allocator) void {
            self.lowers.deinit(gpa);
            self.leaves.deinit(gpa);
        }

        /// Exchanges this tree with that of the model.
        fn swap(self: *Tree, model: *Model) void {
            std.mem.swap(std.ArrayList(Lower), &self.lowers, &model.file.lowers);
            std.mem.swap(std.ArrayList(Leaf), &self.leaves, &model.file.leaves);
            std.mem.swap([3]i32, &self.bounds.min, &model.grid().bounds_min);
            std.mem.swap([3]i32, &self.bounds.max, &model.grid().bounds_max);
        }
    };

    /// Returns a copy of the tree as it was before the last step.
    fn treeBefore(self: *Model) Error!Tree {
        const gpa = self.gpa;
        const step = &self.steps.items[self.done - 1];
        const lowers = self.file.lowers.items[0..self.lower_count];
        var tree: Tree = .{ .bounds = step.bounds };
        errdefer tree.deinit(gpa);
        try tree.lowers.appendSlice(gpa, lowers);
        var count: usize = 0;
        for (tree.lowers.items) |*lower| {
            if (step.regions.getPtr(self.originOf(lower))) |kept| {
                lower.words = kept.words;
                _ = countSlots(&lower.words);
            }
            count += childCount(lower);
        }
        try tree.leaves.ensureTotalCapacityPrecise(gpa, count);
        try self.edit.list.ensureTotalCapacity(gpa, LowerMask.bit_length);
        for (tree.lowers.items, lowers, 0..) |*lower, *now, i| {
            const leaves = if (step.regions.getPtr(self.originOf(now))) |kept| leaves: {
                self.listLeaves(@intCast(i), &lower.words, &kept.changed, kept);
                break :leaves self.edit.list.items;
            } else self.file.leaves.items[now.leaf_base..][0..childCount(now)];
            lower.leaf_base = @intCast(tree.leaves.items.len);
            tree.leaves.appendSliceAssumeCapacity(leaves);
        }
        return tree;
    }

    /// Makes the edit undo what the last step did to the leaves of `subset` that
    /// the edit itself doesn't change. The model has to have the tree from before
    /// the step.
    fn restore(self: *Model, subset: *const Subset) Error!void {
        const step = &self.steps.items[self.done - 1];
        for (subset.regions.keys(), subset.regions.values()) |origin, *leaves| {
            const kept = step.regions.getPtr(origin) orelse continue;
            const index = try self.editRegion(origin);
            const region = &self.edit.regions.values()[index];
            var slots = leaves.intersectWith(kept.changed).differenceWith(region.changed).differenceWith(region.write).iterator(.{});
            while (slots.next()) |slot| {
                region.cells[slot] = switch (self.leafIn(region.old, @intCast(slot))) {
                    .outside => .outside,
                    .inside => .inside,
                    .child => |leaf| new: {
                        try self.edit.leaves.append(self.gpa, .{ .planes = undefined, .old = leaf, .record = self.file.leaves.items[leaf] });
                        break :new .of(self.edit.leaves.items.len - 1);
                    },
                };
                region.back.set(slot);
            }
        }
    }

    /// Returns whether the last step and the edit together change the model.
    fn changesAnything(self: *const Model, subset: *const Subset) bool {
        for (self.edit.regions.values()) |*region| {
            if (region.changed.findFirstSet() != null or region.write.findFirstSet() != null) return true;
        }
        const step = &self.steps.items[self.done - 1];
        for (step.regions.keys(), step.regions.values()) |origin, *kept| {
            const lower = &self.file.lowers.items[self.regionAt(origin).node().?];
            var slots = kept.changed.iterator(.{});
            while (slots.next()) |slot| {
                if (subset.has(origin, @intCast(slot))) continue;
                switch (kept.find(@intCast(slot)).?) {
                    .outside => if (slotIn(&lower.words, 0, @intCast(slot)) != .outside) return true,
                    .inside => if (slotIn(&lower.words, 0, @intCast(slot)) != .inside) return true,
                    .child => |before| {
                        const now = self.leafOf(lower, @intCast(slot)) orelse return true;
                        // Leaves with the same base have the same data, as no
                        // other leaf gets what a step keeps. A base without data
                        // says nothing, so compare the words too.
                        if (now.value_base != before.value_base or now.surface_base != before.surface_base or !std.meta.eql(now.words, before.words)) return true;
                    },
                }
            }
        }
        return false;
    }

    /// Puts the edit in the tree as a part of the last step, and drops the steps
    /// that were undone.
    fn commitAgain(self: *Model) Error!void {
        for (self.edit.regions.values()) |*region| region.write.setUnion(region.back);
        // Open the last step again. Its size is measured again when it ends.
        self.kept -= self.steps.items[self.done - 1].size;
        self.in_stroke = true;
        errdefer self.endStep();
        try self.commit(true);
        while (self.steps.items.len > self.done) self.forget(self.steps.items.len - 1);
        const step = &self.steps.items[self.done - 1];
        // `commit` only makes the bounds larger. They can get smaller here, as
        // the edit can take away what was furthest out.
        var bounds: picovdb.Box = if (step.bounds.min[0] <= step.bounds.max[0]) step.bounds else .empty;
        for (step.regions.keys(), step.regions.values()) |origin, *kept| {
            const lower = &self.file.lowers.items[self.regionAt(origin).node().?];
            var slots = kept.changed.iterator(.{});
            while (slots.next()) |slot| {
                if (self.leafOf(lower, @intCast(slot))) |leaf| bounds.addLeaf(picovdb.slotOrigin(origin, @intCast(slot), 3, 4), leaf);
            }
        }
        self.setBounds(if (bounds.min[0] <= bounds.max[0]) bounds else step.bounds);
    }

    /// Joins regions of the model with another solid.
    fn Reshaped(comptime f: Format) type {
        return struct {
            join: *const Join,
            solid: *const Solid,
            codec: Codec(f),
            regions: []const [3]i32,
            parts: []Part,

            const Part = struct {
                /// The leaves that end up all on one side, and those with values.
                outside: LowerMask = .empty,
                inside: LowerMask = .empty,
                leaves: std.ArrayList(struct { slot: u32, result: Result }) = .empty,
                values: std.ArrayList(Stored(f)) = .empty,
                failed: ?solids.Error = null,

                fn deinit(self: *Part, gpa: Allocator) void {
                    self.leaves.deinit(gpa);
                    self.values.deinit(gpa);
                }

                /// Puts it in the edit of the model.
                fn put(self: *const Part, model: *Model, origin: [3]i32) solids.Error!void {
                    if (self.failed) |err| return err;
                    for ([_]*const LowerMask{ &self.outside, &self.inside }, [_]Cell{ .outside, .inside }) |slots, cell| {
                        if (slots.findFirstSet() == null) continue;
                        const index = try model.editRegion(origin);
                        const region = &model.edit.regions.values()[index];
                        var each = slots.iterator(.{});
                        while (each.next()) |slot| region.cells[slot] = cell;
                        region.changed.setUnion(slots.*);
                    }
                    var next: usize = 0;
                    for (self.leaves.items) |*leaf| {
                        if (leaf.result.is == .same) {
                            // The leaf keeps its values, but it can get new surface
                            // voxels. The seam says where those get their data from.
                            const cell = try model.cellAt(f, .init(model.grid()), try model.editRegion(origin), leaf.slot);
                            model.edit.leaves.items[cell.leaf().?].seam = leaf.result.new.seam;
                            continue;
                        }
                        const count = leaf.result.count;
                        try model.setLeaf(f, origin, leaf.slot, &leaf.result, self.values.items[next..][0..count]);
                        next += count;
                    }
                }
            };

            pub fn run(self: @This(), lane: usize, first: usize, end: usize) void {
                for (self.regions[first..end], self.parts[first..end]) |region, *part| {
                    part.failed = null;
                    self.make(&self.join.lanes[lane], region, part) catch |err| {
                        part.failed = err;
                    };
                }
            }

            fn make(self: @This(), lane: *solids.Lane, origin: [3]i32, part: *Part) solids.Error!void {
                const model = self.join.model;
                const gpa = model.gpa;
                part.outside = .empty;
                part.inside = .empty;
                part.leaves.clearRetainingCapacity();
                part.values.clearRetainingCapacity();
                const old = model.regionAt(origin);
                const wanted = self.join.wantedIn(origin);
                try self.solid.fill(gpa, lane, origin, &wanted);

                // Leaves on a seam get values, even far from the other solid.
                const seams: LowerMask = if (self.join.blend) |*blend| blend.leavesIn(origin) else .empty;
                const outside = wanted.differenceWith(lane.inside).differenceWith(lane.near).differenceWith(seams);
                const inside = lane.inside.differenceWith(seams);
                for ([_]*const LowerMask{ &outside, &inside }, 0..) |there, side| {
                    const is_inside = side == 1;
                    const to: Side = if (self.join.op) |op| op.sideOf(is_inside) orelse continue else if (is_inside) .inside else .outside;
                    const slots = if (to == .inside) &part.inside else &part.outside;
                    slots.* = there.*;
                    if (self.join.op != null) continue;
                    // Most of them were on that side already.
                    var each = there.iterator(.{});
                    while (each.next()) |slot| if (model.leafIn(old, @intCast(slot)) == to) slots.unset(slot);
                }
                const mixed = lane.near.unionWith(seams);
                var near = mixed.iterator(.{});
                while (near.next()) |slot| {
                    const leaf = picovdb.slotOrigin(origin, @intCast(slot), 3, 4);
                    const is_near = lane.near.isSet(slot);
                    const block = if (is_near) lane.area.blockAt(leaf) else undefined;
                    const values: *const Block = if (is_near) &lane.area.values.items[block] else if (lane.inside.isSet(slot)) &@splat(-self.solid.limit) else &@splat(self.solid.limit);
                    const old_leaf = model.leafIn(old, @intCast(slot));
                    var before: Block = undefined;
                    var after: Block = undefined;
                    model.unpackSlot(f, self.codec, old_leaf, &before);
                    if (self.join.op) |op| {
                        for (0..64) |row| after[row * 8 ..][0..8].* = op.apply(before[row * 8 ..][0..8].*, values[row * 8 ..][0..8].*);
                    } else after = values.*;
                    if (seams.isSet(slot)) self.join.blend.?.apply(leaf, &after);
                    var stored: [512]Stored(f) = undefined;
                    var result = packLeaf(f, self.codec, old_leaf, &before, &after, false, &stored);
                    if (seams.isSet(slot)) result.new.seam = self.join.blend.?.numberOf(leaf);
                    switch (result.is) {
                        // The leaf can still get surface voxels, as the cells of
                        // its last voxels end in other leaves.
                        .same => if (result.new.seam != NONE and result.new.old != null) try part.leaves.append(gpa, .{ .slot = @intCast(slot), .result = result }),
                        .outside => part.outside.set(slot),
                        .inside => part.inside.set(slot),
                        .mixed => {
                            if (!seams.isSet(slot) and self.solid.has_surface) result.new.crossed = @import("regions.zig").surfaceOf(&lane.area, lane.planes.items, block);
                            try part.leaves.append(gpa, .{ .slot = @intCast(slot), .result = result });
                            try part.values.appendSlice(gpa, stored[0..result.count]);
                        },
                    }
                }
            }
        };
    }

    /// Gives all surface voxels new colors.
    fn paintSurface(self: *Model, with: *const Paint) (Error || error{Stopped})!void {
        const gpa = self.gpa;
        var leaves: std.ArrayList(PaintAll.Leaf) = .empty;
        defer leaves.deinit(gpa);
        for (self.file.lowers.items[0..self.lower_count]) |*lower| {
            const region = self.originOf(lower);
            for (lower.leaf_base..lower.leaf_base + childCount(lower)) |index| {
                if (picovdb.countWords(&self.file.leaves.items[index].words).children > 0) try leaves.append(gpa, .{ .region = region, .index = @intCast(index) });
            }
        }
        if (leaves.items.len == 0) return;

        const lanes = try gpa.alloc(PaintAll.Lane, self.jobs.count);
        defer gpa.free(lanes);
        for (lanes) |*lane| {
            lane.leaves.init(&self.file, self.grid());
            lane.window.init();
        }
        const colors = try gpa.alloc([512]picovdb.Color, @min(leaves.items.len, 1024));
        defer gpa.free(colors);
        var first: usize = 0;
        while (first < leaves.items.len) : (first += colors.len) {
            const some = leaves.items[first..@min(first + colors.len, leaves.items.len)];
            self.jobs.each(some.len, 8, PaintAll{ .model = self, .with = with, .leaves = some, .lanes = lanes, .colors = colors });
            for (some, colors[0..some.len]) |*leaf, *new| switch (leaf.is) {
                .same => {},
                .new => try self.setColors(leaf.region, leaf.index, new),
                .stopped => return error.Stopped,
            };
        }
    }

    const PaintAll = struct {
        model: *const Model,
        with: *const Paint,
        leaves: []PaintAll.Leaf,
        lanes: []Lane,
        colors: [][512]picovdb.Color,

        const Leaf = struct {
            region: [3]i32,
            /// The index of the leaf in the tree.
            index: u32,
            is: enum { same, new, stopped } = undefined,
        };

        const Lane = struct {
            leaves: windows.Leaves,
            /// A leaf with the voxels one up from it.
            window: windows.Window(9),
            points: [512][3]f32,
            normals: [512][3]f32,
        };

        pub fn run(self: PaintAll, lane: usize, first: usize, end: usize) void {
            for (self.leaves[first..end], self.colors[first..end]) |*leaf, *colors| self.make(&self.lanes[lane], leaf, colors);
        }

        fn make(self: PaintAll, lane: *Lane, at: *PaintAll.Leaf, colors: *[512]picovdb.Color) void {
            const model = self.model;
            const leaf = &model.file.leaves.items[at.index];
            const origin = picovdb.slotOrigin(at.region, leaf.slot, 3, 4);
            const window = &lane.window;
            _ = window.fill(origin, .{ origin[0] + 8, origin[1] + 8, origin[2] + 8 }, &lane.leaves); // never null, as the surface is here
            var count: u32 = 0;
            for (surfaceOf(leaf), 0..) |plane, x| {
                var bits = plane;
                while (bits != 0) : (bits &= bits - 1) {
                    const n = x * 64 + @ctz(bits);
                    const ijk = picovdb.slotOrigin(origin, @intCast(n), 0, 3);
                    lane.points[count], lane.normals[count] = paints.surfaceAt(window, ijk);
                    count += 1;
                }
            }
            if (self.with.colors(self.with.context, count, &lane.points, &lane.normals, colors) != 0) {
                at.is = .stopped;
                return;
            }
            at.is = .same;
            for (colors[0..count], leaf.surface_base..) |*own, i| {
                const below: picovdb.Color = if (model.grid().colors == NONE) @splat(0) else model.file.colorsOf(model.grid(), @intCast(i), 1)[0];
                own.* = color.over(below, own.*, 1);
                if (!std.mem.eql(u8, own, &below)) at.is = .new;
            }
        }
    };

    /// Gives back what an edit took, after an error.
    fn abandon(self: *Model) void {
        for (self.edit.leaves.items) |*new| {
            if (new.has_values) {
                self.values.give(new.record.value_base, new.planes.count());
            }
            if (new.has_surface) self.surface.give(new.record.surface_base, picovdb.countWords(&new.record.words).children);
        }
        for (self.edit.regions.keys(), self.edit.regions.values()) |origin, *region| {
            if (region.run) |run| self.dropLeaves(self.regionAt(origin).node().?, run);
        }
    }

    /// Puts the edit in the tree.
    fn commit(self: *Model, is_shape: bool) Error!void {
        const gpa = self.gpa;
        const regions = &self.edit.regions;
        var count: usize = 0;
        for (regions.keys(), regions.values()) |origin, *region| {
            region.write.setUnion(region.changed);
            if (region.write.findFirstSet() == null) continue;
            count += 1;
            if (region.old.node() == null) try self.edit.missing.append(gpa, origin);
        }
        if (count == 0) return;

        try self.steps.ensureUnusedCapacity(gpa, 1);
        var new_step: Step = .{ .goes_on = self.splits, .bounds = .{ .min = self.grid().bounds_min, .max = self.grid().bounds_max } };
        errdefer new_step.deinit(gpa);
        const open_step = if (self.in_stroke) &self.steps.items[self.done - 1] else &new_step;
        try open_step.regions.ensureUnusedCapacity(gpa, count);
        try self.changed_regions.ensureUnusedCapacity(gpa, count);
        try self.addRegions(self.edit.missing.items);
        for (regions.keys(), regions.values()) |origin, *region| {
            if (region.write.findFirstSet() == null) continue;
            const index = self.regionAt(origin).node().?;
            region.words = self.file.lowers.items[index].words;
            var slots = region.write.iterator(.{});
            while (slots.next()) |slot| {
                const word = &region.words[slot >> 5];
                const bit = @as(u32, 1) << @intCast(slot & 31);
                const cell = region.cells[slot];
                const is_leaf = cell.leaf() != null;
                word.value = if (is_leaf) word.value | bit else word.value & ~bit;
                word.state = if (is_leaf or cell == .inside) word.state | bit else word.state & ~bit;
            }
            const leaf_count = countSlots(&region.words);
            try self.edit.list.ensureTotalCapacity(gpa, leaf_count);
            const kept = open_step.regions.getOrPutAssumeCapacity(origin);
            if (!kept.found_existing) kept.value_ptr.* = .{ .words = self.file.lowers.items[index].words };
            try kept.value_ptr.reserve(gpa, &region.write);
            region.run = try self.resizeLeaves(index, leaf_count);
        }

        // Nothing fails from here on.
        if (!self.in_stroke) {
            while (self.steps.items.len > self.done) self.forget(self.steps.items.len - 1);
            self.steps.appendAssumeCapacity(new_step);
            self.done += 1;
            self.in_stroke = true;
            self.splits = false;
        }
        const step = &self.steps.items[self.done - 1];
        step.is_shape = step.is_shape or is_shape;
        var bounds: picovdb.Box = if (self.grid().bounds_min[0] <= self.grid().bounds_max[0]) .{ .min = self.grid().bounds_min, .max = self.grid().bounds_max } else .empty;
        for (regions.keys(), regions.values()) |origin, *region| {
            if (region.write.findFirstSet() == null) continue;
            self.writeRegion(step, origin, region, &bounds);
            if (is_shape) self.changed_regions.putAssumeCapacity(origin, {});
        }
        if (bounds.min[0] <= bounds.max[0]) self.setBounds(bounds);
    }

    fn setBounds(self: *Model, bounds: picovdb.Box) void {
        self.grid().bounds_min = bounds.min;
        self.grid().bounds_max = bounds.max;
        self.mark(.grids, 0, 1, @sizeOf(picovdb.Grid));
    }

    fn writeRegion(self: *Model, step: *Step, origin: [3]i32, region: *const Region, bounds: *picovdb.Box) void {
        const index = self.regionAt(origin).node().?;
        const lower = &self.file.lowers.items[index];
        self.moveLeaves(index, region.run.?);
        const kept = step.regions.getPtr(origin).?;
        self.keep(kept, lower, &region.write);
        var slots = region.write.iterator(.{});
        while (slots.next()) |slot| {
            const after = if (region.cells[slot].leaf()) |new| &self.edit.leaves.items[new].record else null;
            if (after) |leaf| bounds.addLeaf(picovdb.slotOrigin(origin, @intCast(slot), 3, 4), leaf);
            // The step may still need what the leaf has, and the new one may have it too.
            if (self.leafOf(lower, @intCast(slot))) |before| self.giveLeaf(before, .{ after, kept.find(@intCast(slot)).?.node() });
        }
        self.listLeaves(index, &region.words, &region.write, NewLeaves{ .edit = &self.edit, .region = region });
        self.putLeaves(index, &region.words);
        self.dropLeaves(index, region.run.?);
    }

    /// The leaves of an edit, for listLeaves.
    const NewLeaves = struct {
        edit: *const Edit,
        region: *const Region,

        fn leafAt(self: NewLeaves, slot: u32) *const Leaf {
            return &self.edit.leaves.items[self.region.cells[slot].leaf().?].record;
        }
    };

    /// Lists the leaves that a region is about to have: those of `source` in
    /// the slots that changed, and its own in the others.
    fn listLeaves(self: *Model, index: u32, words: *const [128]picovdb.MaskWord, changed: *const LowerMask, source: anytype) void {
        const list = &self.edit.list;
        list.clearRetainingCapacity();
        const lower = &self.file.lowers.items[index];
        const leaves = self.file.leaves.items[lower.leaf_base..][0..childCount(lower)];
        for (words, &lower.words, changed.masks, 0..) |word, old, change, w| {
            var bits = word.state & word.value;
            while (bits != 0) : (bits &= bits - 1) {
                const bit = bits & -%bits;
                const leaf = list.addOneAssumeCapacity();
                leaf.* = if (change & bit != 0) source.leafAt(@intCast(w * 32 + @ctz(bits))).* else leaves[(old.counts >> 16) + @popCount(old.state & old.value & (bit - 1))];
                leaf.lower = index;
            }
        }
    }

    /// Gives a region the leaves of the list.
    fn putLeaves(self: *Model, index: u32, words: *const [128]picovdb.MaskWord) void {
        const lower = &self.file.lowers.items[index];
        const list = self.edit.list.items;
        lower.words = words.*;
        self.mark(.lowers, index, 1, @sizeOf(Lower));
        for (self.file.leaves.items[lower.leaf_base..][0..list.len], list, lower.leaf_base..) |*to, *from, i| {
            if (std.mem.eql(u8, std.mem.asBytes(to), std.mem.asBytes(from))) continue;
            to.* = from.*;
            self.mark(.leaves, i, 1, @sizeOf(Leaf));
        }
    }

    /// The leaf of a lower node in a slot, if it has one.
    fn leafOf(self: *const Model, lower: *const Lower, slot: u32) ?*const Leaf {
        return &self.file.leaves.items[slotIn(&lower.words, lower.leaf_base, slot).node() orelse return null];
    }

    /// Takes back the values and surface voxels of a leaf that none of the others has.
    fn giveLeaf(self: *Model, leaf: *const Leaf, others: [2]?*const Leaf) void {
        const counts = picovdb.countWords(&leaf.words);
        const a = sharedOf(leaf, others[0]);
        const b = sharedOf(leaf, others[1]);
        if (!a.values and !b.values) self.values.give(leaf.value_base, counts.values);
        if (!a.surface and !b.surface) self.surface.give(leaf.surface_base, counts.children);
    }

    /// What two versions of a leaf both have. The base of an empty run says nothing.
    fn sharedOf(leaf: *const Leaf, maybe: ?*const Leaf) struct { values: bool, surface: bool } {
        const other = maybe orelse return .{ .values = false, .surface = false };
        const counts = picovdb.countWords(&other.words);
        return .{
            .values = counts.values > 0 and other.value_base == leaf.value_base,
            .surface = counts.children > 0 and other.surface_base == leaf.surface_base,
        };
    }

    // Undo

    const Step = struct {
        /// What the step changed.
        regions: std.AutoArrayHashMapUnmanaged([3]i32, Kept) = .empty,
        bounds: picovdb.Box,
        /// If it did more than paint.
        is_shape: bool = false,
        /// If it is of the same stroke as the one before it, and goes with it.
        goes_on: bool,
        /// What `combine` did, for `reblend`. Null for all other steps.
        combined: ?Combined = null,
        /// Bytes that only the step needs, once it has ended.
        size: usize = 0,

        fn deinit(self: *Step, gpa: Allocator) void {
            for (self.regions.values()) |*kept| kept.leaves.deinit(gpa);
            self.regions.deinit(gpa);
        }
    };

    /// The arguments of a `combine`. `other` is the extent of the other model.
    const Combined = struct { placement: Placement, op: Op, blend: f32, other: Extent };

    /// The box around the voxels of a model, and how many leaves and surface
    /// voxels it has. `reblend` compares it to check that it gets the same model
    /// as `combine` did. Two models can have the same extent, and paint makes no
    /// difference to it.
    const Extent = struct { bounds: picovdb.Box, leaves: usize = 0, surface: usize = 0 };

    /// Measures the extent of the model.
    fn extent(self: *const Model) Extent {
        const own = &self.file.grids.items[0];
        var found: Extent = .{ .bounds = .{ .min = own.bounds_min, .max = own.bounds_max } };
        for (self.file.lowers.items[0..self.lower_count]) |*lower| {
            const leaves = self.file.leaves.items[lower.leaf_base..][0..childCount(lower)];
            found.leaves += leaves.len;
            for (leaves) |*leaf| for (codecs.surfaceOf(leaf)) |plane| {
                found.surface += @popCount(plane);
            };
        }
        return found;
    }

    /// What a region doesn't have now: the slots that a step changed as they
    /// were before it, or as they were after it once the step is undone.
    const Kept = struct {
        /// All slots of the region. The counts are those of `leaves`.
        words: [128]picovdb.MaskWord,
        changed: LowerMask = .empty,
        /// The leaves in the slots that changed, in order.
        leaves: std.ArrayList(KeptLeaf) = .empty,

        /// Makes room for more slots, also for the leaves that they have on
        /// the other side of the step.
        fn reserve(self: *Kept, gpa: Allocator, slots: *const LowerMask) Allocator.Error!void {
            try self.leaves.ensureTotalCapacityPrecise(gpa, self.changed.unionWith(slots.*).count());
        }

        /// What was in a slot, or null if the step didn't change it.
        fn find(self: *const Kept, slot: u32) ?SlotOf(*const Leaf) {
            if (!self.changed.isSet(slot)) return null;
            return switch (slotIn(&self.words, 0, slot)) {
                .outside => .outside,
                .inside => .inside,
                .child => .{ .child = self.leafAt(slot) },
            };
        }

        /// Also for listLeaves.
        fn leafAt(self: *const Kept, slot: u32) *const Leaf {
            const word = self.words[slot >> 5];
            const index = word.counts + @popCount(word.state & word.value & self.changed.masks[slot >> 5] & ((@as(u32, 1) << @intCast(slot & 31)) - 1));
            return &self.leaves.items[index].leaf;
        }
    };

    const KeptLeaf = struct {
        leaf: Leaf,
        /// If the version of the leaf on the other side of the step has other
        /// values, and other data of surface voxels. Known once the step has ended.
        has_values: bool = false,
        has_surface: bool = false,
    };

    /// Adds what a region has in some slots, but not in those that changed before.
    fn keep(self: *const Model, kept: *Kept, lower: *const Lower, slots: *const LowerMask) void {
        const before = kept.changed;
        var from = kept.leaves.items.len;
        kept.changed.setUnion(slots.*);
        var to: u32 = 0;
        for (&kept.words, kept.changed.masks) |*word, changed| {
            word.counts = to;
            to += @popCount(word.state & word.value & changed);
        }
        kept.leaves.items.len = to;
        // From the last one down, as they move up.
        var changed = kept.changed.iterator(.{ .direction = .reverse });
        while (changed.next()) |slot| {
            const word = kept.words[slot >> 5];
            if (word.state & word.value & @as(u32, 1) << @intCast(slot & 31) == 0) continue;
            to -= 1;
            if (before.isSet(slot)) {
                from -= 1;
                kept.leaves.items[to] = kept.leaves.items[from];
            } else kept.leaves.items[to] = .{ .leaf = self.leafOf(lower, @intCast(slot)).?.* };
        }
    }

    /// Undoes or redoes steps until this many are done, or none of them.
    fn goTo(self: *Model, done: usize) Error!void {
        const gpa = self.gpa;
        // Each region gets one run for all the leaves that it has on the way.
        var runs: std.AutoArrayHashMapUnmanaged(u32, room.Runs.Run) = .empty;
        defer runs.deinit(gpa);
        var most: u32 = 0;
        for (self.steps.items[@min(self.done, done)..@max(self.done, done)]) |*step| {
            for (step.regions.keys(), step.regions.values()) |origin, *kept| {
                const run = try runs.getOrPutValue(gpa, self.regionAt(origin).node().?, .{ .start = 0, .count = 0 });
                run.value_ptr.count = @max(run.value_ptr.count, countOf(&kept.words));
                most = @max(most, run.value_ptr.count);
            }
        }
        try self.edit.list.ensureTotalCapacity(gpa, most);
        try self.changed_regions.ensureUnusedCapacity(gpa, runs.count());
        {
            var count: usize = 0;
            errdefer for (runs.keys()[0..count], runs.values()[0..count]) |index, run| self.dropLeaves(index, run);
            for (runs.keys(), runs.values()) |index, *run| {
                run.* = try self.resizeLeaves(index, run.count);
                count += 1;
            }
        }

        // Nothing fails from here on.
        for (runs.keys(), runs.values()) |index, run| self.moveLeaves(index, run);
        while (self.done > done) {
            self.done -= 1;
            self.exchange(self.done);
        }
        while (self.done < done) : (self.done += 1) self.exchange(self.done);
        for (runs.keys(), runs.values()) |index, run| self.dropLeaves(index, run);
    }

    /// Undoes or redoes a step. It must be next to the current state.
    fn exchange(self: *Model, index: usize) void {
        const step = &self.steps.items[index];
        const bounds: picovdb.Box = .{ .min = self.grid().bounds_min, .max = self.grid().bounds_max };
        self.setBounds(step.bounds);
        step.bounds = bounds;
        for (step.regions.keys(), step.regions.values()) |origin, *kept| {
            const i = self.regionAt(origin).node().?;
            const lower = &self.file.lowers.items[i];
            var words = kept.words;
            _ = countSlots(&words);
            const changed = kept.changed;
            self.listLeaves(i, &words, &changed, kept);
            kept.words = lower.words;
            kept.changed = .empty;
            kept.leaves.clearRetainingCapacity();
            self.keep(kept, lower, &changed);
            self.putLeaves(i, &words);
            if (step.is_shape) self.changed_regions.putAssumeCapacity(origin, {});
        }
        self.kept -= step.size;
        self.measure(step);
    }

    /// Finds what a step needs for itself. It must be next to the current state.
    fn measure(self: *Model, step: *Step) void {
        var per_value: usize = picovdb.formatSize(self.format());
        var per_surface: usize = if (self.grid().colors == NONE) 0 else @sizeOf(picovdb.Color);
        for (self.file.channels.items) |*own| {
            const to = if (own.on == .active) &per_value else &per_surface;
            to.* += own.size();
        }
        step.size = 0;
        for (step.regions.keys(), step.regions.values()) |origin, *kept| {
            const lower = &self.file.lowers.items[self.regionAt(origin).node().?];
            step.size += @sizeOf(Kept) + kept.leaves.items.len * @sizeOf(KeptLeaf);
            for (kept.leaves.items) |*own| {
                const counts = picovdb.countWords(&own.leaf.words);
                const shared = sharedOf(&own.leaf, self.leafOf(lower, own.leaf.slot));
                own.has_values = !shared.values;
                own.has_surface = !shared.surface;
                if (own.has_values) step.size += counts.values * per_value;
                if (own.has_surface) step.size += counts.children * per_surface;
            }
        }
        self.kept += step.size;
    }

    fn trim(self: *Model) void {
        if (self.in_stroke or self.splits) return;
        while (self.kept > self.undo_limit) {
            if (self.done > 0) {
                self.forget(0);
                self.done -= 1;
                self.dropped += 1;
                while (self.done > 0 and self.steps.items[0].goes_on) : (self.done -= 1) self.forget(0);
            } else while (true) {
                const goes_on = self.steps.getLast().goes_on;
                self.forget(self.steps.items.len - 1);
                if (!goes_on) break;
            }
        }
    }

    /// Drops the first or the last step, and takes back what only it needs.
    fn forget(self: *Model, index: usize) void {
        var step = self.steps.orderedRemove(index);
        for (step.regions.values()) |*kept| {
            for (kept.leaves.items) |*own| {
                const counts = picovdb.countWords(&own.leaf.words);
                if (own.has_values) self.values.give(own.leaf.value_base, counts.values);
                if (own.has_surface) self.surface.give(own.leaf.surface_base, counts.children);
            }
        }
        self.kept -= step.size;
        step.deinit(self.gpa);
    }
};

/// From the middle of a leaf to its furthest voxels, and a little more.
const LEAF_RADIUS = 3.5 * @sqrt(3.0) + 0.01;

/// What a node has in a slot. No slot of a model has a constant value.
fn SlotOf(comptime Child: type) type {
    return union(enum) {
        outside,
        inside,
        child: Child,

        fn node(self: @This()) ?Child {
            return switch (self) {
                .child => |child| child,
                else => null,
            };
        }
    };
}

const Slot = SlotOf(u32);
const Side = std.meta.Tag(Slot);
const Solid = solids.Solid;
const Blend = blends.Blend;
const Seam = blends.Seam;

fn slotIn(words: []const picovdb.MaskWord, base: u32, slot: u32) Slot {
    const word = words[slot >> 5];
    const bit = @as(u32, 1) << @intCast(slot & 31);
    if (word.value & bit == 0) return if (word.state & bit != 0) .inside else .outside;
    return .{ .child = base + (word.counts >> 16) + @popCount(word.value & word.state & (bit - 1)) };
}

/// The index of a voxel of a leaf among those with a value or on the surface,
/// or null if it is not one of them.
fn indexIn(leaf: *const Leaf, ijk: [3]i32, on: picovdb.Voxels) ?u32 {
    const n = picovdb.leafCoordToOffset(ijk);
    const word = leaf.words[n >> 5];
    const bit = @as(u32, 1) << @intCast(n & 31);
    const own = if (on == .surface) word.value & word.state else word.value;
    if (own & bit == 0) return null;
    const before = if (on == .surface) leaf.surface_base + (word.counts >> 16) else leaf.value_base + (word.counts & 0xffff);
    return before + @popCount(own & (bit - 1));
}

fn childCount(lower: *const Lower) u32 {
    return picovdb.countWords(&lower.words).children;
}

fn runOf(lower: *const Lower) room.Runs.Run {
    return .{ .start = lower.leaf_base, .count = childCount(lower) };
}

/// How many children the words of a node have, whatever their counts are.
fn countOf(words: []const picovdb.MaskWord) u32 {
    var children: u32 = 0;
    for (words) |word| children += @popCount(word.state & word.value);
    return children;
}

/// Counts the children of an upper or lower node.
fn countSlots(words: []picovdb.MaskWord) u32 {
    var children: u32 = 0;
    for (words) |*word| {
        word.counts = children << 16;
        children += @popCount(word.state & word.value);
    }
    return children;
}

/// Which voxels of a leaf and of the leaves around it had data before the edit.
const DataMask = struct {
    /// The first voxel of the leaf.
    origin: [3]i32,
    /// The kind of data: that of surface voxels or that of active voxels.
    on: picovdb.Voxels,
    /// The masks of 24 voxels on each axis, starting 8 below `origin`.
    /// `rows[x][y]` has a bit for each z.
    rows: [24][24]u32,

    /// Reads the masks from the tree, which has nothing of the edit yet.
    fn init(accessor: *picovdb.Accessor, origin: [3]i32, on: picovdb.Voxels) DataMask {
        var self: DataMask = .{ .origin = origin, .on = on, .rows = @splat(@splat(0)) };
        var leaves: Walk = .init(@splat(0), @splat(16), null, 0, 8);
        while (leaves.next()) |at| {
            _ = accessor.get(.{ origin[0] + at[0] - 8, origin[1] + at[1] - 8, origin[2] + at[2] - 8 });
            if (accessor.leaf == NONE) continue;
            const leaf = &accessor.file.leaves.items[accessor.leaf];
            const planes = if (on == .surface) surfaceOf(leaf) else storedOf(leaf);
            for (planes, self.rows[@intCast(at[0])..][0..8]) |plane, *rows| {
                for (rows[@intCast(at[1])..][0..8], 0..) |*row, y| row.* |= @as(u32, @as(u8, @truncate(plane >> @intCast(y * 8)))) << @intCast(at[2]);
            }
        }
        return self;
    }

    /// Returns the index of the data that a voxel of the leaf gets when the
    /// surface moves to it. `voxel` is its number in the leaf. The data comes
    /// from a neighbor that had some. Of several, it is the one closest to the
    /// line along the slope of the distances, so that paint doesn't move sideways
    /// on the surface. If no neighbor had data, this looks further, up to
    /// FURTHEST_SOURCE. Returns NONE if it finds nothing.
    fn nearestSource(self: *const DataMask, accessor: *picovdb.Accessor, voxel: u32) u32 {
        const ijk = picovdb.slotOrigin(self.origin, voxel, 0, 3);
        var slope: [3]f32 = undefined;
        for (&slope, 0..) |*to, axis| {
            var at = ijk;
            at[axis] += 1;
            const above = accessor.getValue(at);
            at[axis] -= 2;
            to.* = above - accessor.getValue(at);
        }
        const steepness = slope[0] * slope[0] + slope[1] * slope[1] + slope[2] * slope[2];
        const middle = picovdb.slotOrigin(@splat(8), voxel, 0, 3);
        var source: ?[3]i32 = null;
        var least = std.math.inf(f32);
        for (1..FURTHEST_SOURCE + 1) |reach| {
            const r: i32 = @intCast(reach);
            const near = (@as(u32, 2) << @intCast(2 * reach)) - 1;
            var x = -r;
            while (x <= r) : (x += 1) {
                var y = -r;
                while (y <= r) : (y += 1) {
                    var bits = self.rows[@intCast(middle[0] + x)][@intCast(middle[1] + y)] >> @intCast(middle[2] - r) & near;
                    while (bits != 0) : (bits &= bits - 1) {
                        const away = [3]i32{ x, y, @as(i32, @ctz(bits)) - r };
                        var length: f32 = 0;
                        var along: f32 = 0;
                        for (away, slope) |v, rise| {
                            const far: f32 = @floatFromInt(v);
                            length += far * far;
                            along += far * rise;
                        }
                        // The square of the distance from the line along the slope,
                        // times `steepness`. The small numbers let the nearer of two
                        // voxels on the line win.
                        const off = length * (1.01 * steepness + 0.01) - along * along;
                        if (off < least) {
                            least = off;
                            source = away;
                        }
                    }
                }
            }
            if (source) |away| return solids.dataAt(accessor, .{ ijk[0] + away[0], ijk[1] + away[1], ijk[2] + away[2] }, self.on).?;
        }
        return NONE;
    }
};

/// How far from a voxel `nearestSource` looks for data, in voxels on each axis.
/// It can't be more than 8, as `DataMask` only has a leaf and those next to it.
/// If one edit of a smooth, clay, flatten, or custom brush moves the surface further,
/// paint gets lost.
const FURTHEST_SOURCE = 8;
comptime {
    std.debug.assert(clay.FURTHEST_IN_PART <= FURTHEST_SOURCE);
}

/// Where each voxel of `now` had its data: from `base` on for those of `was`
/// in order, or NONE for those that weren't there or are in `new`.
fn findSources(out: *[512]u32, now: *const [8]u64, was: *const [8]u64, new: *const [8]u64, base: u32) void {
    var count: usize = 0;
    var before = base;
    for (now, was, new) |plane, old, fresh| {
        var bits = plane;
        while (bits != 0) : (bits &= bits - 1) {
            const bit = bits & -%bits;
            out[count] = if (old & ~fresh & bit != 0) before + @popCount(old & (bit - 1)) else NONE;
            count += 1;
        }
        before += @popCount(old);
    }
}

/// Returns the least and the greatest x, y, and z of the voxels in `planes`, the
/// mask of a leaf.
fn boxOf(planes: *const [8]u64) [2][3]usize {
    // A bit for each x, y, and z that has a voxel.
    var on: [3]u8 = @splat(0);
    var all: u64 = 0;
    for (planes, 0..) |plane, x| {
        on[0] |= @as(u8, @intFromBool(plane != 0)) << @intCast(x);
        all |= plane;
    }
    for (0..8) |y| {
        const row: u8 = @truncate(all >> @intCast(y * 8));
        on[1] |= @as(u8, @intFromBool(row != 0)) << @intCast(y);
        on[2] |= row;
    }
    var box: [2][3]usize = undefined;
    for (&box[0], &box[1], on) |*first, *last, bits| {
        first.* = @ctz(bits);
        last.* = 7 - @as(usize, @min(@clz(bits), 7));
    }
    return box;
}

/// Returns whether leaf number `n` around another one (see `Area.nextTo`) can have
/// voxels within `reach` voxels of a box in that other leaf.
fn isNextTo(box: [2][3]usize, n: usize, reach: usize) bool {
    for (box[0], box[1], [3]usize{ n / 9, n / 3 % 3, n % 3 }) |first, last, side| switch (side) {
        0 => if (first >= reach) return false,
        2 => if (last + reach < 8) return false,
        else => {},
    };
    return true;
}

fn pointOf(ijk: [3]i32) [3]@Vector(1, f32) {
    return .{ @splat(@floatFromInt(ijk[0])), @splat(@floatFromInt(ijk[1])), @splat(@floatFromInt(ijk[2])) };
}

fn middleOf(origin: [3]i32, comptime side: comptime_int) [3]@Vector(1, f32) {
    var middle = pointOf(origin);
    for (&middle) |*v| v.* += @splat((side - 1.0) / 2.0);
    return middle;
}

fn nearest(comptime n: comptime_int, dabs: []const Dab, at: [3]@Vector(n, f32)) @Vector(n, f32) {
    var distance: @Vector(n, f32) = @splat(std.math.inf(f32));
    for (dabs) |*dab| distance = lesser(n, distance, dab.distance(n, at));
    return distance;
}

/// If the surface of the dabs passes through the cell of a voxel.
fn passesThrough(dabs: []const Dab, ijk: [3]i32) bool {
    var inside: u32 = 0;
    for (0..8) |corner| inside += @intFromBool(nearest(1, dabs, pointOf(picovdb.slotOrigin(ijk, @intCast(corner), 0, 1)))[0] < 0);
    return inside != 0 and inside != 8;
}

fn floorOf(v: f32) i32 {
    return @intFromFloat(@floor(v));
}

const regionOf = Area.regionAt;

/// The first and the last node of 2^bits voxels per axis that can have voxels
/// this near to a dab, by their first voxels.
fn nodesNear(dabs: []const Dab, reach: f32, comptime bits: u5) ?[2][3]i32 {
    if (dabs.len == 0) return null;
    var low: [3]f32 = @splat(std.math.inf(f32));
    var high: [3]f32 = @splat(-std.math.inf(f32));
    for (dabs) |*dab| {
        for (0..3) |axis| {
            low[axis] = @min(low[axis], @min(dab.from[axis], dab.to[axis]) - dab.radius - reach);
            high[axis] = @max(high[axis], @max(dab.from[axis], dab.to[axis]) + dab.radius + reach);
        }
    }
    var nodes: [2][3]i32 = undefined;
    for (&nodes, [_][3]f32{ low, high }) |*node, corner| {
        for (node, corner) |*to, v| to.* = @as(i32, @intFromFloat(@floor(v))) >> bits << bits;
    }
    return nodes;
}

/// A model as plain voxels, with the same edits one voxel at a time.
const Slow = struct {
    /// What is in a box around a point.
    voxels: []Voxel,
    middle: [3]i32,
    way: ?*Way = null,

    const SIDE = 48;
    /// The corner of eight upper nodes.
    const UPPERS = [3]i32{ 4096, 0, -4096 };
    /// The corner of eight regions of one upper node.
    const REGIONS = [3]i32{ 256, 384, -128 };

    /// What a move, clay, or flatten brush keeps from one call of a stroke to the
    /// next. `before` and `middle` are the box as it was before `path`.
    const Way = struct {
        path: move.Path = .{},
        /// The dabs of the last call, as `move.Path.add` joins them.
        swept: std.ArrayList(Dab) = .empty,
        before: []Voxel = &.{},
        middle: [3]i32 = undefined,
        /// How far a clay or flatten brush has got on each side, as in `Model`.
        tip_ends: [2]?clay.End = @splat(null),

        fn deinit(self: *Way) void {
            self.path.deinit(testing.allocator);
            self.swept.deinit(testing.allocator);
            testing.allocator.free(self.before);
        }

        /// For move.valueAt. Past the end of the box it goes on as it is there.
        pub fn rowsAt(self: *const Way, first: [3]i32) struct {
            way: *const Way,
            first: [3]i32,

            pub fn row(rows: @This(), x: usize, y: usize) @Vector(4, f32) {
                var out: [4]f32 = undefined;
                for (&out, 0..) |*value, z| {
                    var n: usize = 0;
                    for (rows.first, [3]usize{ x, y, z }, rows.way.middle) |from, away, m| n = n * SIDE + @as(usize, @intCast(std.math.clamp(from + @as(i32, @intCast(away)) - m + SIDE / 2, 0, SIDE - 1)));
                    value.* = rows.way.before[n].value;
                }
                return out;
            }
        } {
            return .{ .way = self, .first = first };
        }

        /// For move.sourceOf.
        pub fn indexAt(self: *const Way, ijk: [3]i32, on: picovdb.Voxels) ?usize {
            var n: usize = 0;
            for (ijk, self.middle) |v, m| {
                const at = v - m + SIDE / 2;
                if (at < 0 or at >= SIDE) return null;
                n = n * SIDE + @as(usize, @intCast(at));
            }
            return if (if (on == .surface) self.before[n].surface else self.before[n].stored) n else null;
        }
    };

    const Voxel = struct {
        value: f32,
        stored: bool = false,
        surface: bool = false,
        color: picovdb.Color = @splat(0),
        /// Channels of surface voxels and of voxels with a value.
        rough: [2]u8 = @splat(0),
        heat: u16 = 0,
    };

    fn read(model: *const Model, middle: [3]i32) !Slow {
        const self: Slow = .{ .voxels = try testing.allocator.alloc(Voxel, SIDE * SIDE * SIDE), .middle = middle };
        const grid = &model.file.grids.items[0];
        var accessor: picovdb.Accessor = .init(&model.file, grid);
        for (self.voxels, 0..) |*voxel, n| {
            const at = accessor.get(self.position(n));
            voxel.* = .{ .value = model.file.getValue(grid, at), .stored = at > 1 };
            const surface = accessor.surfaceIndex();
            voxel.surface = surface != null;
            if (surface) |i| if (grid.colors != NONE) {
                voxel.color = model.file.colorsOf(grid, i, 1)[0];
            };
            for (model.file.channels.items) |*own| switch (own.on) {
                .surface => if (surface) |i| @memcpy(&voxel.rough, own.run(i, 1)),
                .active => if (voxel.stored) @memcpy(std.mem.asBytes(&voxel.heat), own.run(at, 1)),
                _ => unreachable,
            };
        }
        return self;
    }

    fn deinit(self: Slow) void {
        testing.allocator.free(self.voxels);
    }

    /// Compares rays with a search of every cell that the surface passes
    /// through.
    fn checkRays(self: Slow, model: *const Model, when: Model.When, random: std.Random) !void {
        var cells: std.ArrayList(usize) = .empty;
        defer cells.deinit(testing.allocator);
        for (self.voxels, 0..) |voxel, n| if (voxel.surface) try cells.append(testing.allocator, n);
        for (0..4) |_| {
            // From around the box to a point in it. Some are along an axis or a
            // plane, and on the faces between voxels.
            var origin: [3]f32 = undefined;
            var direction: [3]f32 = undefined;
            const is_even = random.boolean();
            for (&origin, &direction, self.middle) |*from, *along, m| {
                const at = @as(f32, @floatFromInt(m)) + (random.float(f32) - 0.5) * SIDE;
                from.* = at + (random.float(f32) - 0.5) * 3 * SIDE;
                along.* = at - from.*;
                if (random.uintLessThan(u32, 4) == 0) along.* = 0;
                if (is_even) {
                    from.* = @round(from.*);
                    along.* = @round(along.* / 32);
                }
                if (along.* == 0) from.* = if (is_even) @round(at) else at;
            }
            if (std.mem.eql(f32, &direction, &.{ 0, 0, 0 })) direction[random.uintLessThan(usize, 3)] = -2;
            const furthest = if (random.boolean()) std.math.inf(f32) else 4 * SIDE * random.float(f32);
            const actual = try model.trace(origin, direction, furthest, when);

            var unit: [3]f64 = undefined;
            for (&unit, direction) |*to, v| to.* = v / ray.lengthOf(.{ direction[0], direction[1], direction[2] });
            var expected: f64 = std.math.inf(f64);
            for (cells.items) |n| {
                const first, const in_cell = self.cellSpan(n, origin, unit);
                const last = @min(in_cell, furthest, expected);
                // A ray from inside the solid may only touch an edge of a cell. Then
                // rounding decides if the model finds a hit there, and both results
                // are right.
                if (last - first < 1e-9) continue;
                for (0..33) |i| {
                    const t = first + (last - first) * @as(f64, @floatFromInt(i)) / 32;
                    if (self.distanceAt(n, origin, unit, t) >= 0) continue;
                    expected = t;
                    break;
                }
            }
            const hit = actual orelse {
                try testing.expectEqual(std.math.inf(f64), expected);
                continue;
            };
            // The search takes steps, so it comes a little late.
            try testing.expect(hit.distance <= expected + 1e-3 and hit.distance <= furthest);
            if (hit.distance > 1e-2) try testing.expectEqual(null, try model.trace(origin, direction, hit.distance - 1e-2, when));
            var n: usize = 0;
            for (hit.voxel, self.middle) |v, m| n = n * SIDE + @as(usize, @intCast(v - m + SIDE / 2));
            const voxel = self.voxels[n];
            try testing.expect(voxel.surface);
            if (model.grid().colors != NONE) try testing.expectEqual(voxel.color, model.file.colorsOf(model.grid(), hit.surface, 1)[0]);
            const value = self.distanceAt(n, origin, unit, hit.distance);
            // Behind the surface it is where the ray comes into the cell.
            if (value < -1e-3) {
                try testing.expectApproxEqAbs(self.cellSpan(n, origin, unit)[0], hit.distance, 1e-3);
            } else try testing.expect(value < 1e-3);
            try testing.expectApproxEqAbs(1, ray.lengthOf(.{ hit.normal[0], hit.normal[1], hit.normal[2] }), 1e-5);
        }
    }

    /// Returns how far along a ray the cell of a voxel starts and ends. If the ray
    /// misses the cell, the end is less than the start.
    fn cellSpan(self: Slow, n: usize, origin: [3]f32, direction: [3]f64) [2]f64 {
        var ends = [2]f64{ 0, std.math.inf(f64) };
        for (self.position(n), origin, direction) |v, from, along| {
            const low = @as(f64, @floatFromInt(v)) - from;
            if (along != 0) {
                ends[0] = @max(ends[0], @min(low / along, (low + 1) / along));
                ends[1] = @min(ends[1], @max(low / along, (low + 1) / along));
            } else if (low > 0 or low <= -1) ends[1] = -1;
        }
        return ends;
    }

    /// The distance at a point of a ray, between the voxels of a cell.
    fn distanceAt(self: Slow, n: usize, origin: [3]f32, direction: [3]f64, t: f64) f64 {
        var sum: f64 = 0;
        for (0..8) |corner| {
            const away = [3]usize{ corner >> 2, corner >> 1 & 1, corner & 1 };
            var weight: f64 = 1;
            for (away, origin, direction, self.position(n)) |is_far, from, along, v| {
                const part = std.math.clamp(from + along * t - @as(f64, @floatFromInt(v)), 0, 1);
                weight *= if (is_far == 1) part else 1 - part;
            }
            sum += weight * self.voxels[n + (away[0] * SIDE + away[1]) * SIDE + away[2]].value;
        }
        return sum;
    }

    fn position(self: Slow, n: usize) [3]i32 {
        var ijk = self.middle;
        for (&ijk, [3]usize{ n / SIDE / SIDE, n / SIDE % SIDE, n % SIDE }) |*v, at| v.* += @as(i32, @intCast(at)) - SIDE / 2;
        return ijk;
    }

    /// Applies a brush to the voxels, as `Model.stroke` does to a model. `fill` is
    /// the fill of the `rough` channel, as for `Model.channel`.
    fn stroke(self: Slow, grid: *const picovdb.Grid, brush: any_brush.Brush, dabs: []const Dab, fill: [2]u8) !void {
        var once: Way = .{};
        defer once.deinit();
        const way = self.way orelse &once;
        var facing: [2]?[3]f32 = @splat(null);
        var parts = switch (brush.kind) {
            inline .clay, .flatten => |kind| TipBrush(@field(Brush.Kind, @tagName(kind))).partsOf(dabs, brush.sides(), brush.own().?.curveOf(), brush.strength, grid.outside, way.tip_ends),
            else => {
                // The other dab of the pair takes the place of one with a radius
                // of 0, as in `Edit.withBothSides`.
                var both: [3]Dab = undefined;
                for (dabs, both[0..dabs.len], 0..) |dab, *to, i| to.* = if (dab.radius > 0) dab else dabs[i ^ 1];
                return self.strokeWith(grid, brush, both[0..dabs.len], fill, null);
            },
        };
        while (parts.next()) |*part| try self.strokeWith(grid, brush, part.places(), fill, .{ .part = part, .facing = &facing });
        way.tip_ends = parts.last;
    }

    /// A part of a clay or flatten brush. `facing` is as for `clay.planesOf`.
    const Tipping = struct { part: *const clay.Part, facing: *[2]?[3]f32 };

    /// Does the work of `stroke`. For a clay or flatten brush it does one part, and
    /// `tipping` says which.
    fn strokeWith(self: Slow, grid: *const picovdb.Grid, brush: any_brush.Brush, dabs: []const Dab, fill: [2]u8, tipping: ?Tipping) !void {
        const before = try testing.allocator.dupe(Voxel, self.voxels);
        defer testing.allocator.free(before);
        const smoothed = try testing.allocator.alloc(f32, self.voxels.len);
        defer testing.allocator.free(smoothed);
        if (brush.kind == .smooth) try self.smoothInto(grid, brush.strength, dabs, smoothed);
        switch (brush.kind) {
            inline .clay, .flatten => |kind| try self.tipsInto(TipBrush(@field(Brush.Kind, @tagName(kind))), grid, tipping.?, smoothed),
            else => {},
        }
        if (brush.kind == .move) {
            if (!try self.moveInto(grid, &brush, dabs, smoothed)) return;
        } else if (self.way) |way| way.path.clear();
        if (brush.kind != .paint) {
            for (self.voxels, 0..) |*voxel, n| {
                const after = std.math.clamp(switch (brush.kind) {
                    .add => @min(voxel.value, nearest(1, dabs, pointOf(self.position(n)))[0]),
                    .carve => @max(voxel.value, -nearest(1, dabs, pointOf(self.position(n)))[0]),
                    .smooth, .move, .clay, .flatten => smoothed[n],
                    .paint => unreachable,
                }, grid.inside, grid.outside);
                setValue(voxel, grid, after);
                if (voxel.stored and (brush.own() != null)) {
                    if (self.movedFrom(brush, n, .active)) |from| {
                        voxel.heat = self.way.?.before[from].heat;
                    } else if (!before[n].stored) {
                        if (nextTo(before, n, .active)) |from| voxel.heat = before[from].heat;
                    }
                }
            }
            for (self.voxels, before, 0..) |*voxel, *was, n| {
                if (!isAtEnd(n)) voxel.surface = voxel.stored and self.isCrossed(n);
                if (brush.own() != null) {
                    if (if (voxel.surface) self.movedFrom(brush, n, .surface) else null) |from| {
                        voxel.color = self.way.?.before[from].color;
                        voxel.rough = self.way.?.before[from].rough;
                    } else if (voxel.surface and !was.surface) {
                        const from = nextTo(before, n, .surface);
                        voxel.color = if (from) |i| before[i].color else @splat(0);
                        voxel.rough = if (from) |i| before[i].rough else fill;
                    }
                } else if (voxel.surface and (!was.surface or voxel.value != was.value and passesThrough(dabs, self.position(n)))) {
                    voxel.color = brush.color;
                    voxel.rough = fill;
                }
                if (!voxel.surface) {
                    voxel.color = @splat(0);
                    voxel.rough = @splat(0);
                }
            }
        } else {
            for (self.voxels, 0..) |*voxel, n| {
                const cover = std.math.clamp(0.5 - nearest(1, dabs, pointOf(self.position(n)))[0], 0, 1);
                if (voxel.surface and cover > 0) voxel.color = color.over(voxel.color, brush.color, cover);
            }
        }
    }

    /// Gives a voxel a value as the grid stores it.
    fn setValue(voxel: *Voxel, grid: *const picovdb.Grid, after: f32) void {
        const values: picovdb.Values = .of(grid);
        const seen: f32 = switch (values.format) {
            _ => unreachable,
            inline else => |f| seen: {
                const stored = values.store(f, 1, @splat(std.math.clamp(after, grid.inside, grid.outside)))[0];
                break :seen grid.value_min + grid.value_scale * @as(f32, if (@typeInfo(@TypeOf(stored)) == .float) @floatCast(stored) else @floatFromInt(stored));
            },
        };
        voxel.value = if (@max(after, seen) >= grid.outside) grid.outside else if (@min(after, seen) <= grid.inside) grid.inside else seen;
        voxel.stored = voxel.value < grid.outside and voxel.value > grid.inside;
        if (!voxel.stored) voxel.heat = 0;
    }

    /// Joins the voxels with another solid. It gives the value of a voxel, if its
    /// surface passes through the cell of one, and the data of a new voxel.
    fn combine(self: Slow, grid: *const picovdb.Grid, op: Op, other: anytype) !void {
        const before = try testing.allocator.dupe(Voxel, self.voxels);
        defer testing.allocator.free(before);
        for (self.voxels, 0..) |*voxel, n| {
            const value = other.valueAt(self.position(n));
            setValue(voxel, grid, switch (op) {
                .@"union" => @min(voxel.value, value),
                .subtract => @max(voxel.value, -value),
                .intersect => @max(voxel.value, value),
            });
            if (voxel.stored and !before[n].stored) voxel.heat = other.dataAt(self.position(n), .active).heat;
        }
        for (self.voxels, before, 0..) |*voxel, *was, n| {
            if (isAtEnd(n)) continue;
            voxel.surface = voxel.stored and self.isCrossed(n);
            const is_new = voxel.surface and (!was.surface or voxel.value != was.value and isCellCrossed(other, self.position(n)));
            const from: Voxel = if (is_new) other.dataAt(self.position(n), .surface) else was.*;
            voxel.color = if (voxel.surface) from.color else @splat(0);
            voxel.rough = if (voxel.surface) from.rough else @splat(0);
        }
    }

    /// If the surface of a solid passes through the cell of a voxel.
    fn isCellCrossed(solid: anytype, ijk: [3]i32) bool {
        var negative: usize = 0;
        var not_positive: usize = 0;
        for (0..8) |corner| {
            const value = solid.valueAt(picovdb.slotOrigin(ijk, @intCast(corner), 0, 1));
            negative += @intFromBool(value < 0);
            not_positive += @intFromBool(value <= 0);
        }
        return negative % 8 != 0 or not_positive % 8 != 0;
    }

    /// Another model at a place where each voxel lands on one.
    const Other = struct {
        model: *const Model,
        /// The rows of the rotation.
        turn: [3][3]i32,
        by: [3]i32,
        fill: [2]u8,

        /// Where a point is in the other model. It counts in half voxels.
        fn there(self: *const Other, ijk: [3]i32, half: i32) [3]i32 {
            var to: [3]i32 = @splat(0);
            for (self.turn, ijk, self.by) |row, v, off| {
                for (&to, row) |*sum, a| sum.* += a * (2 * (v - off) + half);
            }
            for (&to) |*v| v.* = @divExact(v.* - half, 2);
            return to;
        }

        fn valueAt(self: *const Other, ijk: [3]i32) f32 {
            const grid = self.model.grid();
            var accessor: picovdb.Accessor = .init(&self.model.file, grid);
            return self.model.file.getValue(grid, accessor.get(self.there(ijk, 0)));
        }

        fn dataAt(self: *const Other, ijk: [3]i32, on: picovdb.Voxels) Voxel {
            const file = &self.model.file;
            const grid = self.model.grid();
            var accessor: picovdb.Accessor = .init(file, grid);
            const middle = self.there(ijk, if (on == .surface) 1 else 0);
            var found: Voxel = .{ .value = 0, .stored = false, .rough = self.fill };
            var least: i32 = std.math.maxInt(i32);
            for ([_]i32{ 1, 2 }) |reach| {
                if (reach == 2 and on == .active) break;
                var walk: Walk = .init(.{ middle[0] - reach, middle[1] - reach, middle[2] - reach }, .{ middle[0] + reach, middle[1] + reach, middle[2] + reach }, null, 0, 1);
                while (walk.next()) |near| {
                    var away: i32 = 0;
                    for (near, middle) |a, b| away += (a - b) * (a - b);
                    if (away >= least) continue;
                    const index = accessor.get(near);
                    const surface = accessor.surfaceIndex();
                    if (if (on == .surface) surface == null else index < 2) continue;
                    least = away;
                    if (surface) |i| {
                        if (grid.colors != NONE) found.color = file.colorsOf(grid, i, 1)[0];
                    }
                    for (file.channels.items) |*own| {
                        if (own.on != on) continue;
                        if (on == .surface) @memcpy(&found.rough, own.run(surface.?, 1)) else @memcpy(std.mem.asBytes(&found.heat), own.run(index, 1));
                    }
                }
                if (least != std.math.maxInt(i32)) break;
            }
            return found;
        }
    };

    /// A shape.
    const Stamp = struct {
        shape: *const Shape,
        color: picovdb.Color,
        fill: [2]u8,

        fn valueAt(self: *const Stamp, ijk: [3]i32) f32 {
            var values: Block = undefined;
            const at = pointOf(ijk);
            _ = self.shape.distances(self.shape, &.{ at[0][0], at[1][0], at[2][0] }, 1, &values);
            return values[0];
        }

        fn dataAt(self: *const Stamp, _: [3]i32, _: picovdb.Voxels) Voxel {
            return .{ .value = 0, .stored = false, .color = self.color, .rough = self.fill };
        }
    };

    const AWAY = [3]usize{ SIDE * SIDE, SIDE, 1 };

    fn isAtEnd(n: usize) bool {
        for ([3]usize{ n / SIDE / SIDE, n / SIDE % SIDE, n % SIDE }) |at| if (at == 0 or at == SIDE - 1) return true;
        return false;
    }

    /// The values that a smooth brush gives all voxels. Nothing changes at the end of the box.
    fn smoothInto(self: Slow, grid: *const picovdb.Grid, strength: f32, dabs: []const Dab, out: []f32) !void {
        const gpa = testing.allocator;
        const values = try gpa.alloc(f32, out.len);
        defer gpa.free(values);
        const rest = try gpa.alloc(f32, out.len);
        defer gpa.free(rest);
        // Where all is on one side nothing changes, and a pass takes a change
        // one voxel further.
        const from_band = try gpa.alloc(u8, out.len);
        defer gpa.free(from_band);
        for (values, from_band, self.voxels) |*value, *steps, voxel| {
            value.* = voxel.value;
            steps.* = if (voxel.stored) 0 else 255;
        }
        for (0..smooth.PASSES + 1) |i| {
            for (from_band, 0..) |*steps, n| {
                if (steps.* != 255 or isAtEnd(n)) continue;
                for (AWAY) |away| if (from_band[n - away] == i or from_band[n + away] == i) {
                    steps.* = @intCast(i + 1);
                };
            }
        }
        var buffer: [8]melt.FacingDab = undefined;
        const facing = buffer[0..dabs.len];
        for (facing, dabs) |*to, *dab| to.* = .of(dab, Surface{ .slow = self, .values = values, .grid = grid });
        var patches: Patches = try .init(self, facing, dabs[0].to, values);
        defer patches.deinit();
        @memcpy(out, values);
        for (values, out, rest, 0..) |value, *to, *left, n| {
            if (from_band[n] == 255 or isAtEnd(n)) continue;
            const at = pointOf(self.position(n));
            var by_x: [3]f32 = undefined;
            for (&by_x, 0..) |*sum_y, x| {
                var by_y: [3]f32 = undefined;
                for (&by_y, 0..) |*sum, y| {
                    const m = n + x * AWAY[0] + y * AWAY[1] - AWAY[0] - AWAY[1];
                    sum.* = (values[m - 1] + values[m + 1]) + 2 * values[m];
                }
                sum_y.* = (by_y[0] + by_y[2]) + 2 * by_y[1];
            }
            const mean = ((by_x[0] + by_x[2]) + 2 * by_x[1]) / 64;
            var share = smooth.weights(1, facing, strength, at);
            var mild = share;
            var shift: @Vector(1, f32) = .{0};
            if (patches.isWide()) {
                const normal = clay.normalOf(1, &around(values, n));
                const all, const own = melt.weights(1, facing, at, &normal);
                const wide: @Vector(1, f32) = if (value < grid.outside and value > grid.inside) own else .{0};
                share = all * @as(@Vector(1, f32), @splat(strength));
                mild = (all - wide / @as(@Vector(1, f32), @splat(2))) * @as(@Vector(1, f32), @splat(strength));
                shift = try patches.shiftAt(n, wide, strength, &normal, grid);
            }
            const after = smooth.smoothed(1, @splat(value), @splat(mean), &around(values, n), mild);
            to.* = (if (patches.isWide()) smooth.moved(1, @splat(value), after, shift, grid.outside, grid.inside) else after)[0];
            left.* = smooth.restOf(1, @splat(value), smooth.pull(1, @splat(value), &around(values, n)), share, grid.outside, grid.inside)[0];
        }
        for (0..smooth.PASSES) |_| {
            @memcpy(values, out);
            for (values, out, rest, 0..) |value, *to, left, n| {
                if (from_band[n] != 255 and !isAtEnd(n)) to.* = smooth.step(1, @splat(value), &around(values, n), @splat(left), grid.outside, grid.inside)[0];
            }
        }
    }

    /// How many leaves the box has along each axis.
    const LEAVES = SIDE / 8;

    /// The patches of the surface that a wide smooth brush moves. A patch is a
    /// connected part of the surface in one leaf. This finds the same as `melt.Melt`,
    /// but compares each patch with every other one. The box has to start at the first
    /// voxel of a leaf.
    const Patches = struct {
        slow: Slow,
        dabs: []const melt.FacingDab,
        /// The places in the sums are measured from here.
        origin: [3]f32,
        values: []const f32,
        /// The patch of each voxel, or NONE.
        of: []u32,
        list: std.ArrayList(Patch) = .empty,
        /// The item at `a * list.items.len + b` says if patches a and b are
        /// connected. `meet` fills it in.
        is_near: []bool = &.{},

        /// `means` are the means of the surface around the patch, and `next` is what a
        /// pass writes.
        const Patch = struct { leaf: usize, sums: melt.PatchSums = @splat(0), means: melt.PatchSums = undefined, next: melt.PatchSums = undefined, pull: melt.Pull = undefined };

        fn init(slow: Slow, dabs: []const melt.FacingDab, origin: [3]f32, values: []const f32) !Patches {
            const gpa = testing.allocator;
            var self: Patches = .{ .slow = slow, .dabs = dabs, .origin = origin, .values = values, .of = try gpa.alloc(u32, values.len) };
            errdefer self.deinit();
            @memset(self.of, NONE);
            if (!self.isWide()) return self;
            for (0..LEAVES * LEAVES * LEAVES) |leaf| try self.find(leaf);
            try self.meet();
            try self.spread();
            return self;
        }

        fn deinit(self: *Patches) void {
            self.list.deinit(testing.allocator);
            testing.allocator.free(self.is_near);
            testing.allocator.free(self.of);
        }

        fn isWide(self: *const Patches) bool {
            for (self.dabs) |*dab| if (dab.melting > 0) return true;
            return false;
        }

        /// Adds the patches of a leaf to the list, with their sums.
        fn find(self: *Patches, leaf: usize) !void {
            var sums: [512][8]f32 = undefined;
            for (&sums, 0..) |*to, voxel| {
                const n = voxelOf(leaf, voxel);
                to.* = @splat(0);
                if (isAtEnd(n)) continue;
                const own = melt.patchSumsOf(1, self.dabs, self.origin, pointOf(self.slow.position(n)), @splat(self.values[n]), &clay.normalOf(1, &around(self.values, n)));
                if (own[0][0] > 1e-6) for (to, own) |*sum, v| {
                    sum.* = v[0];
                };
            }
            for (0..melt.Patches.MOST_PATCHES) |i| {
                const patch: u32 = @intCast(self.list.items.len);
                var lanes: [8][8]f32 = @splat(@splat(0));
                var has_more = true;
                while (has_more) {
                    has_more = false;
                    for (&sums, 0..) |*own, voxel| {
                        const n = voxelOf(leaf, voxel);
                        if (own[0] == 0 or self.of[n] != NONE) continue;
                        // A patch starts with the first voxel that is in no patch
                        // yet, and takes the voxels next to its own. The last patch
                        // takes all that are left.
                        var is_in = patch == self.list.items.len or i == melt.Patches.MOST_PATCHES - 1;
                        for (AWAY) |away| for ([2]usize{ n - away, n + away }) |next| {
                            is_in = is_in or (leafOf(next) == leaf and self.of[next] == patch);
                        };
                        if (!is_in) continue;
                        if (patch == self.list.items.len) try self.list.append(testing.allocator, .{ .leaf = leaf });
                        self.of[n] = patch;
                        has_more = true;
                    }
                }
                if (patch == self.list.items.len) break;
                // Adds up the voxels of each z first, and then these eight sums.
                // Rounding depends on the order, so it has to be that of melt.zig.
                for (&sums, 0..) |*own, voxel| if (self.of[voxelOf(leaf, voxel)] == patch) for (&lanes, own) |*lane, v| {
                    lane[voxel % 8] += v;
                };
                var all: [8]f32 = @splat(0);
                for (&all, lanes) |*to, lane| for (lane) |v| {
                    to.* += v;
                };
                self.list.items[patch].sums = all;
            }
        }

        /// Finds which patches are connected: those with a chain of patches from one
        /// to the other in which each touches the next. Along each axis the chain
        /// goes to another leaf at most once.
        fn meet(self: *Patches) !void {
            const gpa = testing.allocator;
            const count = self.list.items.len;
            const touches = try gpa.alloc(bool, count * count);
            defer gpa.free(touches);
            @memset(touches, false);
            for (self.of, 0..) |a, n| if (a != NONE) for (AWAY) |away| {
                const b = self.of[n + away];
                if (b == NONE) continue;
                touches[a * count + b] = true;
                touches[b * count + a] = true;
            };
            self.is_near = try gpa.alloc(bool, count * count);
            for (0..count) |a| for (0..count) |b| {
                self.is_near[a * count + b] = self.hasChain(touches, a, b);
            };
        }

        /// Returns whether a chain as in `meet` leads from one patch to another. Each
        /// patch of the chain is in a leaf that differs from the leaf of `to` along
        /// fewer axes than the leaf before.
        fn hasChain(self: *const Patches, touches: []const bool, from: usize, to: usize) bool {
            if (from == to) return true;
            const target = self.list.items[to].leaf;
            const away = apart(self.list.items[from].leaf, target) orelse return false;
            for (self.list.items, 0..) |*other, i| {
                if (!touches[from * self.list.items.len + i]) continue;
                if ((apart(other.leaf, target) orelse continue) < away and self.hasChain(touches, i, to)) return true;
            }
            return false;
        }

        /// Returns along how many axes two leaves differ, from 0 for the same leaf to
        /// 3 for leaves that share only a corner. Null if they don't touch.
        fn apart(a: usize, b: usize) ?usize {
            var count: usize = 0;
            for ([3]usize{ LEAVES * LEAVES, LEAVES, 1 }) |step| {
                const from = a / step % LEAVES;
                const to = b / step % LEAVES;
                if (@max(from, to) - @min(from, to) > 1) return null;
                count += @intFromBool(from != to);
            }
            return count;
        }

        /// Spreads the means from patch to patch in passes, and works out the pull of
        /// each patch.
        fn spread(self: *Patches) !void {
            const gpa = testing.allocator;
            const patches = self.list.items;
            const shares = try gpa.alloc(f32, patches.len * patches.len);
            defer gpa.free(shares);
            @memset(shares, 0);
            const passes: melt.SpreadPasses = .of(self.dabs);
            for (patches) |*patch| patch.means = patch.sums / @as(melt.PatchSums, @splat(patch.sums[0]));
            for (patches, 0..) |*patch, i| {
                const own = shares[i * patches.len ..][0..patches.len];
                var all: f32 = 0;
                for (0..27) |away| for (patches, own, 0..) |*other, *share, j| {
                    if (nextLeaf(patch.leaf, away) != other.leaf or !self.is_near[i * patches.len + j]) continue;
                    var squared: f32 = 0;
                    for (@as([8]f32, patch.means)[1..4], @as([8]f32, other.means)[1..4]) |a, b| squared += (a - b) * (a - b);
                    share.* = melt.nearness(squared) * other.sums[0];
                    all += share.*;
                };
                for (own) |*share| share.* *= passes.share / all;
                own[i] += 1 - passes.share;
            }
            for (0..passes.count) |_| {
                for (patches, 0..) |*patch, i| {
                    patch.next = @splat(0);
                    for (0..27) |away| for (patches, 0..) |*other, j| {
                        if (nextLeaf(patch.leaf, away) != other.leaf or !self.is_near[i * patches.len + j]) continue;
                        patch.next += other.means * @as(melt.PatchSums, @splat(shares[i * patches.len + j]));
                    };
                }
                for (patches) |*patch| patch.means = patch.next;
            }
            for (patches) |*patch| patch.pull = melt.pullOf(patch.sums, patch.means);
        }

        /// Returns how far a voxel moves out, in voxels. Only the patches of one
        /// sheet move it: the one that the surface next to the voxel is on. A sheet
        /// is all patches in a leaf and the 26 around it that are connected to each
        /// other.
        fn shiftAt(self: *const Patches, n: usize, weight: @Vector(1, f32), strength: f32, normal: *const [3]@Vector(1, f32), grid: *const picovdb.Grid) !@Vector(1, f32) {
            if (weight[0] == 0) return .{0};
            const gpa = testing.allocator;
            const patches = self.list.items;
            const leaf = leafOf(n);
            const at = pointOf(self.slow.position(n));
            const value: @Vector(1, f32) = @splat(self.values[n]);
            const foot = melt.footOf(1, @splat(0), inLeaf(n), value, normal);
            // The sheet of each patch in these leaves, as the number of the first
            // patch in the sheet.
            const sheets = try gpa.alloc(?usize, patches.len);
            defer gpa.free(sheets);
            for (sheets, patches, 0..) |*sheet, *patch, i| sheet.* = if (apart(leaf, patch.leaf) != null) i else null;
            var has_more = true;
            while (has_more) {
                has_more = false;
                for (sheets, 0..) |*a, i| for (sheets, 0..) |b, j| {
                    if (a.* == null or b == null or b.? >= a.*.? or !self.is_near[i * patches.len + j]) continue;
                    a.* = b;
                    has_more = true;
                };
            }
            const first = for (sheets) |sheet| {
                if (sheet) |i| break i;
            } else return .{0};
            const is_one = for (sheets) |sheet| {
                if (sheet) |i| if (i != first) break false;
            } else true;
            const wanted = if (is_one) first else wanted: {
                const there = voxelAt(leaf, melt.nearestTo(1, foot)) orelse return .{0};
                if (self.of[there] == NONE) return .{0};
                break :wanted sheets[self.of[there]].?;
            };
            // Adds up along x first, then y, then z, as melt.zig does.
            var by_z: melt.Pull = @splat(0);
            for (0..3) |z| {
                var by_y: melt.Pull = @splat(0);
                for (0..3) |y| {
                    var by_x: melt.Pull = @splat(0);
                    for (0..3) |x| {
                        var pull: melt.Pull = @splat(0);
                        for (patches, sheets) |*patch, sheet| if (sheet == wanted and patch.leaf == nextLeaf(leaf, (x * 3 + y) * 3 + z)) {
                            pull += patch.pull;
                        };
                        by_x += pull * @as(melt.Pull, @splat(melt.BLEND[x][n / SIDE / SIDE % 8]));
                    }
                    by_y += by_x * @as(melt.Pull, @splat(melt.BLEND[y][n / SIDE % 8]));
                }
                by_z += by_y * @as(melt.Pull, @splat(melt.BLEND[z][n % 8]));
            }
            var pull: [9]@Vector(1, f32) = undefined;
            for (&pull, @as([12]f32, by_z)[0..9]) |*to, v| to.* = .{v};
            const shift = melt.shiftOf(1, weight, strength, &pull, self.origin, at, value, normal);
            if (shift[0] >= 0) return shift;
            return shift * melt.freeOf(1, thicknessAt(self.values, leaf, foot, normal, grid.outside), grid.inside);
        }
    };

    /// Returns how thick the solid is under `foot`, as `melt.Melt.thicknessAt` does.
    /// `foot` is measured from the first voxel of the leaf.
    fn thicknessAt(values: []const f32, leaf: usize, foot: [3]@Vector(1, f32), normal: *const [3]@Vector(1, f32), outside: f32) @Vector(1, f32) {
        const below, const depth = melt.belowOf(1, foot, normal);
        const under = if (voxelAt(leaf, below)) |there| values[there] else outside;
        return depth - @as(@Vector(1, f32), @splat(under));
    }

    /// Returns the index of the voxel at a place that is counted as in
    /// `melt.nearestTo`, or null if it isn't in the box.
    fn voxelAt(leaf: usize, at: [3]@Vector(1, u32)) ?usize {
        var n: usize = 0;
        for (at) |v| n = n * 3 + v[0] / 8;
        const near = nextLeaf(leaf, n) orelse return null;
        return voxelOf(near, (at[0][0] % 8 * 8 + at[1][0] % 8) * 8 + at[2][0] % 8);
    }

    /// Returns the place of a voxel, measured from the first voxel of its leaf.
    fn inLeaf(n: usize) [3]@Vector(1, f32) {
        return pointOf(.{ @intCast(n / SIDE / SIDE % 8), @intCast(n / SIDE % SIDE % 8), @intCast(n % SIDE % 8) });
    }

    /// Returns the number of the leaf that a voxel is in. The leaves of the box are
    /// numbered like its voxels: z counts fastest, then y, then x.
    fn leafOf(n: usize) usize {
        return (n / SIDE / SIDE / 8 * LEAVES + n / SIDE % SIDE / 8) * LEAVES + n % SIDE / 8;
    }

    /// Returns the index of the first voxel of a leaf.
    fn firstOf(leaf: usize) usize {
        return ((leaf / LEAVES / LEAVES * SIDE + leaf / LEAVES % LEAVES) * SIDE + leaf % LEAVES) * 8;
    }

    /// Returns the index in the box of the voxel that has the index `voxel` in its
    /// leaf.
    fn voxelOf(leaf: usize, voxel: usize) usize {
        return firstOf(leaf) + (voxel / 64 * SIDE + voxel / 8 % 8) * SIDE + voxel % 8;
    }

    /// Returns the leaf that is number `away` of those around another one, as
    /// `Area.nextTo` counts them, or null if it isn't in the box.
    fn nextLeaf(leaf: usize, away: usize) ?usize {
        var near: usize = 0;
        for ([3]usize{ leaf / LEAVES / LEAVES, leaf / LEAVES % LEAVES, leaf % LEAVES }, [3]usize{ away / 9, away / 3 % 3, away % 3 }) |at, step| {
            if (at + step < 1 or at + step > LEAVES) return null;
            near = near * LEAVES + at + step - 1;
        }
        return near;
    }

    /// The voxels of the box, for `clay.planesOf` and `melt.FacingDab`. This takes the
    /// place of `clay.Surface`.
    const Surface = struct {
        slow: Slow,
        values: []const f32,
        grid: *const picovdb.Grid,

        /// Adds up all voxels of the box. It has no use for the reach, as
        /// `measure.add` leaves out the voxels that are further away.
        pub fn total(own: @This(), comptime Total: type, tip: *const clay.Tip, _: f32, measure: anytype) Total {
            var sums: Total = .{};
            for (own.values, 0..) |value, n| {
                // No measure counts voxels that aren't next to the surface.
                if (@abs(value) >= 1 or isAtEnd(n)) continue;
                const under: Under = .{ .values = own.values, .n = n, .outside = own.grid.outside, .inside = own.grid.inside };
                measure.add(1, &sums, tip, pointOf(own.slow.position(n)), @splat(value), &around(own.values, n), under);
            }
            return sums;
        }
    };

    /// The values around a voxel, for `moved` and `Measure` of flatten.zig. They tell
    /// the flatten brush how thick the solid is there.
    const Under = struct {
        values: []const f32,
        n: usize,
        outside: f32,
        inside: f32,

        pub fn places(self: Under) [3]@Vector(1, f32) {
            return inLeaf(self.n);
        }

        pub fn valuesAt(self: Under, at: [3]@Vector(1, u32)) @Vector(1, f32) {
            return @splat(if (voxelAt(leafOf(self.n), at)) |there| self.values[there] else self.outside);
        }
    };

    /// Writes to `out` the values that a part of a clay or flatten brush gives all
    /// voxels.
    fn tipsInto(self: Slow, comptime brush: type, grid: *const picovdb.Grid, with: Tipping, out: []f32) !void {
        const gpa = testing.allocator;
        const part = with.part;
        const values = try gpa.alloc(f32, out.len);
        defer gpa.free(values);
        const shares = try gpa.alloc(f32, out.len);
        defer gpa.free(shares);
        for (out, self.voxels) |*to, voxel| to.* = voxel.value;
        for (0..part.count) |i| {
            const tips = part.round(i);
            @memcpy(values, out);
            const planes = brush.planesOf(tips, part.sides, with.facing, Surface{ .slow = self, .values = values, .grid = grid });
            for (values, out, shares, 0..) |value, *to, *share, n| {
                if (isAtEnd(n)) continue;
                const under: Under = .{ .values = values, .n = n, .outside = grid.outside, .inside = grid.inside };
                const next, const own = brush.moved(1, part, tips, planes[0..tips.len], pointOf(self.position(n)), @splat(value), &around(values, n), under, grid.outside, grid.inside);
                to.* = next[0];
                share.* = own[0];
            }
            for (0..smooth.PASSES) |_| {
                @memcpy(values, out);
                for (values, out, shares, 0..) |value, *to, share, n| {
                    if (share > 0 and !isAtEnd(n)) to.* = clay.step(1, @splat(value), &around(values, n), @splat(share), grid.outside, grid.inside)[0];
                }
            }
        }
    }

    /// Writes to `out` the values that a move brush gives all voxels. Returns false
    /// if the brush moves nothing, and then writes nothing.
    fn moveInto(self: Slow, grid: *const picovdb.Grid, brush: *const any_brush.Brush, dabs: []const Dab, out: []f32) !bool {
        const gpa = testing.allocator;
        const way = self.way.?;
        const sides = brush.sides();
        if (way.path.isOver(sides, brush.own().?.curveOf())) way.path.clear();
        if (way.path.legs.items.len == 0) {
            way.path.curve = brush.own().?.curveOf();
            gpa.free(way.before);
            way.before = &.{};
            way.before = try gpa.dupe(Voxel, self.voxels);
            way.middle = self.middle;
        }
        way.swept.clearRetainingCapacity();
        var length: f32 = 0;
        for (0..dabs.len / sides) |i| {
            const step = dabs[i * sides ..][0..sides];
            try testing.expect(try way.path.add(gpa, step, brush.strength, &way.swept));
            length += move.longestOf(step);
        }
        if (length == 0 or brush.strength == 0) return false;

        // Only leaves close to one with values can change. A leaf has values if it is
        // neither all outside nor all inside.
        var has_leaf: [LEAVES][LEAVES][LEAVES][2]bool = @splat(@splat(@splat(@splat(false))));
        for (self.voxels, 0..) |voxel, n| {
            const own = &has_leaf[n / SIDE / SIDE / 8][n / SIDE % SIDE / 8][n % SIDE / 8];
            if (voxel.value < grid.outside) own[0] = true;
            if (voxel.value > grid.inside) own[1] = true;
        }
        const steps: usize = @intFromFloat(@ceil((length + move.PASSES) / 8));
        const values = try gpa.alloc(f32, out.len);
        defer gpa.free(values);
        const shares = try gpa.alloc(f32, out.len);
        defer gpa.free(shares);
        for (self.voxels, out, shares, 0..) |voxel, *to, *share, n| {
            to.* = voxel.value;
            share.* = 0;
            if (!self.isUnder(way.swept.items, n)) continue;
            var is_close = steps > 2;
            for (&has_leaf, 0..) |*plane, x| for (plane, 0..) |*row, y| for (row, 0..) |own, z| {
                const away = @max(@abs(@as(i64, @intCast(x)) - @as(i64, @intCast(n / SIDE / SIDE / 8))), @abs(@as(i64, @intCast(y)) - @as(i64, @intCast(n / SIDE % SIDE / 8))), @abs(@as(i64, @intCast(z)) - @as(i64, @intCast(n % SIDE / 8))));
                is_close = is_close or away <= steps and own[0] and own[1];
            };
            if (!is_close) continue;
            const back = way.path.trace(1, pointOf(self.position(n)));
            to.* = move.valueAt(way, .{ back.at[0][0], back.at[1][0], back.at[2][0] }, grid.outside, grid.inside);
            share.* = move.shareOf(1, back.stretch)[0];
        }
        for (0..move.PASSES) |_| {
            @memcpy(values, out);
            for (values, out, shares, 0..) |value, *to, share, n| {
                if (share > 0 and !isAtEnd(n)) to.* = move.step(1, @splat(value), &around(values, n), @splat(share), grid.outside, grid.inside)[0];
            }
        }
        return true;
    }

    fn isUnder(self: Slow, dabs: []const Dab, n: usize) bool {
        return nearest(1, dabs, pointOf(self.position(n)))[0] < 0;
    }

    /// The voxel that one under a move brush had its data from before the path.
    fn movedFrom(self: Slow, brush: any_brush.Brush, n: usize, on: picovdb.Voxels) ?usize {
        if (brush.kind != .move or !self.isUnder(self.way.?.swept.items, n)) return null;
        const at = [3]usize{ n / SIDE / SIDE, n / SIDE % SIDE, n % SIDE };
        var offset: [3]f32 = @splat(0);
        if (on == .surface) {
            var leaf: Block = undefined;
            for (&leaf, 0..) |*value, i| value.* = self.voxels[((at[0] / 8 * 8 + i / 64) * SIDE + at[1] / 8 * 8 + i / 8 % 8) * SIDE + at[2] / 8 * 8 + i % 8].value;
            offset = move.surfaceIn(&leaf, (at[0] % 8 * 8 + at[1] % 8) * 8 + at[2] % 8);
        }
        var point = pointOf(self.position(n));
        for (&point, offset) |*v, part| v.* += @splat(part);
        const back = self.way.?.path.trace(1, point).at;
        return move.sourceOf(self.way.?, .{ back[0][0], back[1][0], back[2][0] }, on);
    }

    fn around(values: []const f32, n: usize) [3][2]@Vector(1, f32) {
        var pairs: [3][2]@Vector(1, f32) = undefined;
        for (&pairs, AWAY) |*pair, away| pair.* = .{ @splat(values[n - away]), @splat(values[n + away]) };
        return pairs;
    }

    /// Returns the voxel that voxel `n` gets its data from when the surface moves to it,
    /// by the same rule as `DataMask.nearestSource`. Of the neighbors with data, it is
    /// the one closest to the line along the slope. If no neighbor has data, this looks
    /// further, up to `FURTHEST_SOURCE`. Returns null if it finds nothing.
    fn nextTo(voxels: []const Voxel, n: usize, on: picovdb.Voxels) ?usize {
        var slope: [3]f32 = undefined;
        for (&slope, AWAY) |*to, away| to.* = voxels[n + away].value - voxels[n - away].value;
        const steepness = slope[0] * slope[0] + slope[1] * slope[1] + slope[2] * slope[2];
        var best: ?usize = null;
        var least = std.math.inf(f32);
        for (1..FURTHEST_SOURCE + 1) |reach| {
            const r: f32 = @floatFromInt(reach);
            var x = -r;
            while (x <= r) : (x += 1) {
                var y = -r;
                while (y <= r) : (y += 1) {
                    var z = -r;
                    while (z <= r) : (z += 1) {
                        const at = neighborOf(n, .{ x, y, z }) orelse continue;
                        if (!(if (on == .surface) voxels[at].surface else voxels[at].stored)) continue;
                        const along = x * slope[0] + y * slope[1] + z * slope[2];
                        const off = (x * x + y * y + z * z) * (1.01 * steepness + 0.01) - along * along;
                        if (off < least) {
                            least = off;
                            best = at;
                        }
                    }
                }
            }
            if (best != null) break;
        }
        return best;
    }

    /// Returns the index of the voxel that is `by` away from another one, or null if
    /// it isn't in the box.
    fn neighborOf(n: usize, by: [3]f32) ?usize {
        var to: usize = 0;
        for ([3]usize{ n / SIDE / SIDE, n / SIDE % SIDE, n % SIDE }, by) |at, v| {
            const own = @as(f32, @floatFromInt(at)) + v;
            if (own < 0 or own >= SIDE) return null;
            to = to * SIDE + @as(usize, @intFromFloat(own));
        }
        return to;
    }

    fn isCrossed(self: Slow, n: usize) bool {
        const value = self.voxels[n].value;
        for (1..8) |corner| {
            const at = n + (corner >> 2) * SIDE * SIDE + (corner >> 1 & 1) * SIDE + (corner & 1);
            const other = self.voxels[at].value;
            if ((value < 0) != (other < 0) or (value <= 0) != (other <= 0)) return true;
        }
        return false;
    }

    fn expectEqual(expected: Slow, actual: Slow) !void {
        for (expected.voxels, actual.voxels, 0..) |a, b, n| {
            if (std.meta.eql(a, b)) continue;
            std.debug.print("{any} is {any} at {any}\n", .{ b, a, expected.position(n) });
            return error.TestExpectedEqual;
        }
    }

    /// Checks that a model has these voxels, and that its links are right.
    fn expectModel(expected: Slow, model: *const Model) !void {
        const actual: Slow = try .read(model, expected.middle);
        defer actual.deinit();
        try expected.expectEqual(actual);
        try checkModel(model);
    }
};

/// Checks that the links and counts of a model are right, and that it uses
/// no run twice and none that is free.
fn checkModel(model: *const Model) !void {
    const gpa = testing.allocator;
    const file = &model.file;
    const grid = &file.grids.items[0];
    var lowers: u32 = 0;
    var box: picovdb.Box = .empty;
    for (file.uppers.items[0..grid.upper_count], 0..) |*upper, u| {
        const upper_origin = picovdb.keyToCoord(file.roots.items[u].key);
        try testing.expectEqual(u, model.upperAt(upper_origin).?);
        var words = upper.words;
        const count = countSlots(&words);
        try testing.expectEqual(words, upper.words);
        try testing.expectEqual(lowers, upper.lower_base);
        for (file.lowers.items[lowers..][0..count], lowers..) |*lower, l| {
            try testing.expectEqual(u, lower.upper);
            try testing.expectEqual(l, slotIn(&upper.words, upper.lower_base, lower.slot).node().?);
            var lower_words = lower.words;
            const leaf_count = countSlots(&lower_words);
            try testing.expectEqual(lower_words, lower.words);
            for (file.leaves.items[lower.leaf_base..][0..leaf_count], lower.leaf_base..) |*leaf, i| {
                try testing.expectEqual(l, leaf.lower);
                try testing.expectEqual(i, slotIn(&lower.words, lower.leaf_base, leaf.slot).node().?);
                box.addLeaf(picovdb.slotOrigin(picovdb.slotOrigin(upper_origin, lower.slot, 7, 5), leaf.slot, 3, 4), leaf);
            }
        }
        lowers += count;
    }
    try testing.expectEqual(lowers, model.lower_count);
    if (box.min[0] <= box.max[0]) {
        for (grid.bounds_min, grid.bounds_max, box.min, box.max) |low, high, min, max| try testing.expect(low <= min and high >= max);
    }

    // The owner of each place: 0 for nobody, 1 if it is free, else the run.
    var owners: [3][]u32 = undefined;
    for (&owners, [_]u32{ model.values.len, model.surface.len, model.leaves.len }) |*own, len| {
        own.* = try gpa.alloc(u32, len);
        @memset(own.*, 0);
    }
    defer for (owners) |own| gpa.free(own);
    for ([_]*const Room{ &model.values, &model.surface }, owners[0..2]) |of, own| {
        for (of.first, 0..) |first, steps| {
            var run = first;
            while (run != NONE) : (run = of.next.items[run]) try claimFree(own, run * of.step, @intCast(steps * of.step));
        }
    }
    for (model.leaves.free.items) |run| try claimFree(owners[2], run.start, run.count);

    for (file.lowers.items[0..model.lower_count]) |*lower| {
        const count = childCount(lower);
        try claim(owners[2], lower.leaf_base, count, lower.leaf_base + 2);
        for (file.leaves.items[lower.leaf_base..][0..count]) |*leaf| try claimLeaf(&owners, leaf);
    }
    for (model.steps.items) |*step| for (step.regions.values()) |*kept| {
        var slots = kept.changed.iterator(.{});
        var count: usize = 0;
        while (slots.next()) |slot| {
            const leaf = kept.find(@intCast(slot)).?.node() orelse continue;
            try testing.expectEqual(slot, leaf.slot);
            try testing.expectEqual(leaf, &kept.leaves.items[count].leaf);
            try claimLeaf(&owners, leaf);
            count += 1;
        }
        try testing.expectEqual(kept.leaves.items.len, count);
        try testing.expect(kept.leaves.capacity >= kept.changed.count());
    };
}

fn claimLeaf(owners: *const [3][]u32, leaf: *const Leaf) !void {
    const counts = picovdb.countWords(&leaf.words);
    try claim(owners[0], leaf.value_base, counts.values, leaf.value_base + 2);
    try claim(owners[1], leaf.surface_base, counts.children, leaf.surface_base + 2);
}

fn claimFree(owners: []u32, start: u32, count: u32) !void {
    try testing.expect(std.mem.allEqual(u32, owners[start..][0..count], 0));
    @memset(owners[start..][0..count], 1);
}

fn claim(owners: []u32, start: u32, count: u32, owner: u32) !void {
    if (count == 0) return;
    for (owners[start..][0..count]) |*own| {
        if (own.* != 0) try testing.expectEqual(owner, own.*);
        own.* = owner;
    }
}

/// Checks that without its history a model has only the runs that it needs.
fn checkUsed(model: *Model) !void {
    model.setUndoLimit(0);
    model.endStroke();
    try testing.expectEqual(0, model.steps.items.len);
    try testing.expectEqual(0, model.kept);
    try checkModel(model);
    var used = [3]u32{ model.values.step, 0, 0 }; // no index is of the first values
    for (model.file.lowers.items[0..model.lower_count]) |*lower| {
        used[2] += std.mem.alignForward(u32, childCount(lower), model.leaves.step);
        for (model.file.leaves.items[lower.leaf_base..][0..childCount(lower)]) |*leaf| {
            const counts = picovdb.countWords(&leaf.words);
            used[0] += std.mem.alignForward(u32, counts.values, model.values.step);
            used[1] += std.mem.alignForward(u32, counts.children, model.surface.step);
        }
    }
    try testing.expectEqual(used, .{ model.values.used(), model.surface.used(), model.leaves.used() });
}

/// Leaves only as much free room as the leaves of one region ever need.
fn leaveRoom(model: *Model, origin: [3]i32) !void {
    while (model.leaves.take(1)) |_| {}
    var most: u32 = 0;
    for (model.steps.items) |*step| most = @max(most, countOf(&(step.regions.getPtr(origin) orelse continue).words));
    try model.growLeaves(try room.atStep(model.leaves.len + most, model.leaves.step));
}

/// Copies of the arrays that get only the changes, as on a GPU.
const Mirror = struct {
    arrays: std.ArrayList([]u8) = .empty,

    fn deinit(self: *Mirror) void {
        for (self.arrays.items) |bytes| testing.allocator.free(bytes);
        self.arrays.deinit(testing.allocator);
    }

    fn follow(self: *Mirror, model: *Model) !void {
        const gpa = testing.allocator;
        for (0..model.changes.items.len) |i| {
            const len = model.bytesOf(@fromBackingInt(@intCast(i))).?.len;
            if (i == self.arrays.items.len) try self.arrays.append(gpa, &.{});
            const own = &self.arrays.items[i];
            if (own.len == len) continue;
            gpa.free(own.*);
            own.* = &.{};
            own.* = try gpa.alloc(u8, len);
        }
        var ranges: [3]Range = undefined;
        while (true) {
            const count = model.takeChanges(&ranges);
            for (ranges[0..count]) |range| {
                const from = model.bytesOf(@fromBackingInt(@intCast(range.array))).?;
                @memcpy(self.arrays.items[range.array][range.offset..][0..range.len], from[range.offset..][0..range.len]);
            }
            if (count < ranges.len) break;
        }
        for (self.arrays.items, 0..) |own, i| try testing.expectEqualSlices(u8, model.bytesOf(@fromBackingInt(@intCast(i))).?, own);
    }
};

/// What surfaceLeaves lists for each region.
const SurfaceLeaves = std.AutoArrayHashMapUnmanaged([3]i32, struct { count: usize, leaves: [4096]SurfaceLeaf });

/// Lists only the regions again that changed, and checks that all lists are what
/// the voxels say.
fn checkSurfaceLeaves(lists: *SurfaceLeaves, model: *const Model, changed: []const [3]i32, voxels: Slow) !void {
    const gpa = testing.allocator;
    for (changed) |region| {
        const list = (try lists.getOrPut(gpa, region)).value_ptr;
        list.count = model.surfaceLeaves(region, &list.leaves);
    }
    // By the index of the leaf.
    var boxes: std.AutoArrayHashMapUnmanaged(u32, picovdb.Box) = .empty;
    defer boxes.deinit(gpa);
    for (voxels.voxels, 0..) |voxel, n| {
        if (!voxel.surface) continue;
        const at = voxels.position(n);
        const box = try boxes.getOrPutValue(gpa, model.leafAt(at).node().?, .empty);
        box.value_ptr.add(at, .{ at[0] + 1, at[1] + 1, at[2] + 1 });
    }
    for (lists.values()) |*list| for (list.leaves[0..list.count]) |leaf| {
        const box = boxes.fetchSwapRemove(leaf.index).?.value;
        for (box.min ++ box.max, leaf.min ++ leaf.max) |expected, is| try testing.expectEqual(@as(f32, @floatFromInt(expected)), is);
    };
    try testing.expectEqual(0, boxes.count());
}

fn randomDabs(random: std.Random, around: [3]i32, out: *[3]Dab) []Dab {
    const dabs = out[0..random.intRangeAtMost(usize, 1, 3)];
    for (dabs) |*dab| {
        dab.radius = if (random.boolean()) 1 + 5 * random.float(f32) else 4 + 14 * random.float(f32);
        for (0..3) |axis| {
            // So that its band stays in the box.
            const reach = Slow.SIDE / 2 - 5 - dab.radius;
            const middle: f32 = @floatFromInt(around[axis]);
            dab.from[axis] = middle + reach * (2 * random.float(f32) - 1);
            dab.to[axis] = middle + reach * (2 * random.float(f32) - 1);
        }
        if (random.uintLessThan(u32, 3) == 0) dab.to = dab.from;
        if (random.uintLessThan(u32, 4) == 0) {
            // Values of exactly zero are on neither side.
            dab.radius = @round(dab.radius);
            for (0..3) |axis| dab.from[axis] = @round(dab.from[axis]);
            dab.to = dab.from;
        }
    }
    return dabs;
}

fn randomBrush(random: std.Random) any_brush.Brush {
    const kinds = [_]any_brush.Brush.Kind{ .add, .add, .carve, .carve, .paint, .smooth, .move, .move, .move, .clay, .clay, .flatten, .flatten };
    var brush: any_brush.Brush = .{ .kind = kinds[random.uintLessThan(usize, kinds.len)] };
    if (random.boolean()) brush.strength = random.float(f32);
    if (brush.kind == .clay and random.boolean()) brush.strength = -brush.strength;
    if (random.boolean()) brush.curve = .{ random.float(f32), random.float(f32) };
    if (random.boolean()) {
        random.bytes(&brush.color);
        brush.color[3] |= 1;
    }
    return brush;
}

fn testEdits(format: Format, seed: u64) !void {
    const gpa = testing.allocator;
    var prng: std.Random.DefaultPrng = .init(seed);
    const random = prng.random();
    var model: Model = try .create(gpa, format, if (seed % 2 == 0) 3 else 1.5 + random.float(f32) * 2);
    defer model.deinit();
    var mirror: Mirror = .{};
    defer mirror.deinit();
    var lists: SurfaceLeaves = .empty;
    defer lists.deinit(gpa);
    const has_channel = seed % 3 == 0;
    const middle = if (seed % 4 < 2) Slow.UPPERS else Slow.REGIONS;
    var fill = [2]u8{ 7, 200 };
    if (has_channel) _ = try model.channel("rough", .u8, 2, &fill);

    // The voxels after each step, and those of the stroke that hasn't ended.
    var states: std.ArrayList(Slow) = .empty;
    defer states.deinit(gpa);
    defer for (states.items) |state| state.deinit();
    try states.append(gpa, try .read(&model, middle));
    var now: usize = 0;
    var in_stroke = false;
    var actual: Slow = try .read(&model, middle);
    defer actual.deinit();
    var way: Slow.Way = .{};
    defer way.deinit();
    var dabs_buffer: [3]Dab = undefined;
    var regions: [2][3]i32 = undefined;
    for (0..24) |_| {
        const before = actual;
        const action = random.uintLessThan(u32, 13);
        // Undo, redo, and endStroke all end the stroke.
        if (action < 3) {
            way.path.clear();
            way.tip_ends = @splat(null);
        }
        switch (action) {
            0 => {
                const could = try model.undo();
                try testing.expectEqual(now > 0, could);
                now -= @intFromBool(could);
                in_stroke = false;
            },
            1 => {
                const could = try model.redo();
                try testing.expectEqual(now + 1 < states.items.len, could);
                now += @intFromBool(could);
                in_stroke = false;
            },
            2 => {
                model.endStroke();
                in_stroke = false;
            },
            3 => {
                // Once is enough, also in a stroke.
                _ = try model.makeRoom();
                try testing.expect(!try model.makeRoom());
            },
            else => {
                var brush = randomBrush(random);
                if (states.items.len == 1) brush.kind = .add; // nothing else does anything yet
                const dabs = randomDabs(random, middle, &dabs_buffer);
                brush.pairs = dabs.len == 2 and random.boolean();
                // Some dabs go on from where the last one on their side ended.
                for (way.tip_ends[0..brush.sides()], dabs[0..brush.sides()]) |last, *dab| if (last) |end| {
                    var is_inside = random.boolean();
                    for (end.at, middle) |v, m| is_inside = is_inside and @abs(v - @as(f32, @floatFromInt(m))) <= Slow.SIDE / 2 - 5 - dab.radius;
                    if (is_inside) dab.from = end.at;
                };
                if (brush.pairs and random.uintLessThan(u32, 4) == 0) dabs[random.uintLessThan(usize, 2)].radius = 0;
                random.bytes(&fill);
                if (has_channel) _ = try model.channel("rough", .u8, 2, &fill);
                const next: Slow = .{ .voxels = try gpa.dupe(Slow.Voxel, before.voxels), .middle = middle, .way = &way };
                {
                    errdefer next.deinit();
                    try next.stroke(model.grid(), brush, dabs, if (has_channel) fill else @splat(0));
                    try any_brush.stroke(&model, brush, dabs);
                }
                // An edit without an effect is no step.
                if (!in_stroke and !model.in_stroke) {
                    next.deinit();
                } else if (in_stroke) {
                    states.items[now].deinit();
                    states.items[now] = next;
                } else {
                    in_stroke = true;
                    now += 1;
                    for (states.items[now..]) |state| state.deinit();
                    states.items.len = now;
                    try states.append(gpa, next);
                }
            },
        }
        actual = try .read(&model, middle);
        defer before.deinit();
        try states.items[now].expectEqual(actual);
        try checkModel(&model);
        try mirror.follow(&model);
        try testing.expectEqual(Model.History{ .oldest = 0, .current = @intCast(now), .newest = @intCast(states.items.len - 1) }, model.history());
        try actual.checkRays(&model, .now, random);
        try states.items[now - @intFromBool(in_stroke)].checkRays(&model, .before_stroke, random);

        // Each region with another shape is reported, once.
        var changed: std.AutoArrayHashMapUnmanaged([3]i32, void) = .empty;
        defer changed.deinit(gpa);
        while (true) {
            const count = model.takeChangedRegions(&regions);
            for (regions[0..count]) |region| try testing.expectEqual(null, try changed.fetchPut(gpa, region, {}));
            if (count < regions.len) break;
        }
        for (before.voxels, actual.voxels, 0..) |was, is, n| {
            if (was.value == is.value and was.surface == is.surface) continue;
            const at = before.position(n);
            try testing.expect(changed.contains(regionOf(at)));
        }
        try checkSurfaceLeaves(&lists, &model, changed.keys(), actual);
    }

    try checkUsed(&model);

    // A saved model opens as it was.
    var file: picovdb.File = .{};
    defer file.deinit(gpa);
    try model.save(testing.allocator, &file, "model");
    var again: Model = try .open(gpa, &file, 0, null);
    defer again.deinit();
    try states.items[now].expectModel(&again);
    var all: [8][3]i32 = undefined;
    lists.clearRetainingCapacity();
    try checkSurfaceLeaves(&lists, &again, all[0..again.takeChangedRegions(&all)], actual);
}

test "edits of u8 values match the same edits one voxel at a time" {
    for (0..4) |seed| try testEdits(.u8, seed);
}

test "edits of u16 values match the same edits one voxel at a time" {
    for (4..8) |seed| try testEdits(.u16, seed);
}

test "edits of f16 values match the same edits one voxel at a time" {
    for (8..12) |seed| try testEdits(.f16, seed);
}

test "edits of f32 values match the same edits one voxel at a time" {
    for (12..16) |seed| try testEdits(.f32, seed);
}

test "a pair of mirrored dabs keeps a symmetric model symmetric" {
    const Brushed = struct { kind: any_brush.Brush.Kind, strength: f32, radius: f32 };
    var prng: std.Random.DefaultPrng = .init(9);
    const random = prng.random();
    var model: Model = try .create(testing.allocator, .u16, 3);
    defer model.deinit();
    try model.combineShape(&.sphere(@splat(0), 40), @splat(0), .@"union", 0);
    for ([_]Brushed{
        .{ .kind = .clay, .strength = 0.6, .radius = 14 },
        .{ .kind = .smooth, .strength = 0.7, .radius = 10 },
        .{ .kind = .move, .strength = 1, .radius = 18 },
        .{ .kind = .clay, .strength = -0.6, .radius = 9 },
        .{ .kind = .flatten, .strength = 0.5, .radius = 14 },
        .{ .kind = .smooth, .strength = 1, .radius = 12 },
    }) |brushed| for ([_][2]f32{ .{ 25, 28 }, .{ 5, 6 }, .{ -12, 12 }, .{ 0, 0 } }) |x| {
        var dab: Dab = .{ .from = undefined, .to = .{ x[0], -6, 38 }, .radius = brushed.radius };
        for (1..9) |i| {
            dab.from = dab.to;
            dab.to = .{ x[0] + (x[1] - x[0]) * @as(f32, @floatFromInt(i)) / 8, dab.to[1] + 2 * random.float(f32), dab.to[2] + random.float(f32) - 0.3 };
            var other = dab;
            other.from[0] = -dab.from[0];
            other.to[0] = -dab.to[0];
            try any_brush.stroke(&model, .{ .kind = brushed.kind, .strength = brushed.strength, .pairs = true }, &.{ dab, other });
        }
        model.endStroke();
        var here: picovdb.Accessor = .init(&model.file, model.grid());
        var there: picovdb.Accessor = .init(&model.file, model.grid());
        var count: usize = 0;
        var at: [3]i32 = undefined;
        for (0..60) |a| for (0..100) |b| for (0..60) |c| {
            at = .{ @intCast(a), @as(i32, @intCast(b)) - 50, @as(i32, @intCast(c)) + 10 };
            const value = here.getValue(at);
            count += @intFromBool(@abs(value) < 3);
            try testing.expectEqual(value, there.getValue(.{ -at[0], at[1], at[2] }));
        };
        try testing.expect(count > 1000);
    };
    // If one dab of a pair has a radius of 0, the brush does the same as with only
    // the other dab.
    var once: Model = try model.copy();
    defer once.deinit();
    var twice: Model = try model.copy();
    defer twice.deinit();
    const none: Dab = .{ .from = @splat(0), .to = @splat(0), .radius = 0 };
    for ([_]any_brush.Brush.Kind{ .add, .smooth, .move, .clay, .flatten, .carve }) |kind| {
        const dabs = [_]Dab{ .{ .from = .{ 5, 3, 40 }, .to = .{ 7, 9, 41 }, .radius = 15 }, .{ .from = .{ 7, 9, 41 }, .to = .{ 8, 20, 42 }, .radius = 15 } };
        try any_brush.stroke(&once, .{ .kind = kind }, &dabs);
        try any_brush.stroke(&twice, .{ .kind = kind, .pairs = true }, if (kind == .clay) &.{ none, dabs[0], none, dabs[1] } else &.{ dabs[0], none, dabs[1], none });
        var a: picovdb.Accessor = .init(&once.file, once.grid());
        var b: picovdb.Accessor = .init(&twice.file, twice.grid());
        for (0..50) |x| for (0..60) |y| for (0..40) |z| {
            const at = [3]i32{ @as(i32, @intCast(x)) - 15, @as(i32, @intCast(y)) - 20, @as(i32, @intCast(z)) + 20 };
            try testing.expectEqual(a.getValue(at), b.getValue(at));
        };
    }
    // A pair needs two dabs, and at least one of them needs a radius above 0.
    // Without pairs, every dab needs one.
    const dab: Dab = .{ .from = @splat(0), .to = @splat(0), .radius = 5 };
    for ([_][]const Dab{ &.{dab}, &.{ none, none } }) |dabs| try testing.expectError(error.BadDab, any_brush.stroke(&model, .{ .kind = .clay, .pairs = true }, dabs));
    try testing.expectError(error.BadDab, any_brush.stroke(&model, .{ .kind = .clay }, &.{ dab, none }));
}

/// Near the corner of eight upper nodes.
fn ball(offset: f32, radius: f32) Dab {
    var dab: Dab = .{ .from = undefined, .to = undefined, .radius = radius };
    for (&dab.from, Slow.UPPERS) |*v, middle| v.* = @as(f32, @floatFromInt(middle)) + offset;
    dab.to = dab.from;
    return dab;
}

/// A ball with paint, and with a channel of both kinds.
fn fileWithChannels() !picovdb.File {
    const gpa = testing.allocator;
    var prng: std.Random.DefaultPrng = .init(1);
    const random = prng.random();
    var file: picovdb.File = .{};
    errdefer file.deinit(gpa);
    {
        var model: Model = try .create(gpa, .u16, 3);
        defer model.deinit();
        try any_brush.stroke(&model, .{ .kind = .add, .color = .{ 1, 2, 3, 255 } }, &.{ball(-4, 9)});
        try model.save(testing.allocator, &file, "");
    }
    try addChannels(&file);
    for (file.channels.items) |*own| random.bytes(own.data.items);
    return file;
}

/// Adds two channels to a file with one grid: `heat` for the voxels with a value,
/// and `rough` for those of the surface. Their data is undefined.
fn addChannels(file: *picovdb.File) !void {
    const gpa = testing.allocator;
    const last = file.leaves.getLast();
    for ([_]picovdb.Channel{
        .{ .grid = 0, .name = "heat", .on = .active, .format = .f16, .components = 1 },
        .{ .grid = 0, .name = "rough", .on = .surface, .format = .u8, .components = 2 },
    }) |like| {
        var own = try like.like(gpa, 0, file.leaves.items[0].value_base);
        errdefer own.deinit(gpa);
        const counts = picovdb.countWords(&last.words);
        const count = if (own.on == .active) last.value_base + counts.values - own.first else last.surface_base + counts.children;
        _ = try own.data.addManyAsSlice(gpa, count * own.size());
        try file.channels.append(gpa, own);
    }
}

test "a smooth brush wider than the solid matches the same edit one voxel at a time" {
    const gpa = testing.allocator;
    var prng: std.Random.DefaultPrng = .init(5);
    const random = prng.random();
    for ([_]Format{ .u16, .f32, .u8 }, [_]f32{ 25, 60, 200 }) |format, widest| {
        var model: Model = try .create(gpa, format, 3);
        defer model.deinit();
        var buffer: [3]Dab = undefined;
        for ([_]any_brush.Brush.Kind{ .add, .add, .carve, .clay }) |kind| try any_brush.stroke(&model, .{ .kind = kind }, randomDabs(random, Slow.UPPERS, &buffer));
        var slow: Slow = try .read(&model, Slow.UPPERS);
        defer slow.deinit();
        for (0..3) |i| {
            // One dab is wide, and the others keep their radius.
            const dabs = randomDabs(random, Slow.UPPERS, &buffer);
            dabs[i % dabs.len].radius = widest;
            const brush: any_brush.Brush = .{ .kind = .smooth, .strength = 1 - 0.3 * @as(f32, @floatFromInt(i)) };
            try slow.stroke(model.grid(), brush, dabs, @splat(0));
            try any_brush.stroke(&model, brush, dabs);
            try slow.expectModel(&model);
        }
    }
}

test "channels of a file stay with their voxels" {
    const gpa = testing.allocator;
    var file = try fileWithChannels();
    defer file.deinit(gpa);
    var model: Model = try .open(gpa, &file, 0, null);
    defer model.deinit();
    var slow: Slow = try .read(&model, Slow.UPPERS);
    defer slow.deinit();
    var way: Slow.Way = .{};
    defer way.deinit();
    slow.way = &way;
    for ([_]any_brush.Brush.Kind{ .carve, .add, .move, .move, .paint, .move, .move, .move, .smooth, .move, .carve, .smooth, .clay, .flatten }, [_]f32{ 3, 5, -2, 0, 0, 3, -4, -9, -1, -4, -9, -3, 2, 1 }) |kind, offset| {
        const brush: any_brush.Brush = .{ .kind = kind, .color = .{ 9, 8, 7, 100 } };
        var dabs = [_]Dab{ball(offset, 7)};
        if (kind == .move) dabs[0].to[1] += 4;
        try slow.stroke(model.grid(), brush, &dabs, @splat(0));
        try any_brush.stroke(&model, brush, &dabs);
        try slow.expectModel(&model);
    }

    // They are in a saved file too.
    var saved: picovdb.File = .{};
    defer saved.deinit(gpa);
    try model.save(testing.allocator, &saved, "");
    var again: Model = try .open(gpa, &saved, 0, null);
    defer again.deinit();
    try slow.expectModel(&again);

    // A channel is found by its name, but not as another kind.
    const channels = model.file.channels.items.len;
    try testing.expectEqual(7, try model.channel("rough", .u8, 2, "ab"));
    try testing.expectError(error.BadChannel, model.channel("rough", .u8, 1, "a"));
    try testing.expectError(error.BadChannel, model.channel("heat", .f16, 1, "ab"));
    try testing.expectError(error.BadChannel, model.channel("new", .f16, 1, "a"));
    try testing.expectEqual(channels, model.file.channels.items.len);
}

test "a model opens with its values in another format" {
    const gpa = testing.allocator;
    for ([_]Format{ .u8, .u16, .f16, .f32 }) |from| for ([_]Format{ .u8, .u16, .f16, .f32 }) |to| {
        var file: picovdb.File = .{};
        defer file.deinit(gpa);
        var before: Slow = undefined;
        {
            var model: Model = try .create(gpa, from, 2.5);
            defer model.deinit();
            _ = try model.channel("rough", .u8, 2, "ab");
            try any_brush.stroke(&model, .{ .kind = .add, .color = .{ 1, 2, 3, 255 } }, &.{ball(-4, 9.3)});
            _ = try model.channel("rough", .u8, 2, "cd");
            try any_brush.stroke(&model, .{ .kind = .carve, .color = .{ 4, 5, 6, 200 } }, &.{ball(5, 7.1)});
            try model.save(testing.allocator, &file, "");
            before = try .read(&model, Slow.UPPERS);
        }
        defer before.deinit();
        var model: Model = try .open(gpa, &file, 0, to);
        defer model.deinit();
        try testing.expectEqual(to, model.format());
        try testing.expectEqual(2.5, model.band());
        try checkModel(&model);
        var after: Slow = try .read(&model, Slow.UPPERS);
        defer after.deinit();
        // Half a step of the new format, or none if that has all the old values.
        const most: f32 = switch (to) {
            .u8 => if (from == .u8) 0 else 2.5 / 255.0,
            .u16 => if (from == .u8 or from == .u16) 0 else 2.5 / 65535.0,
            .f16 => if (from == .f16) 0 else 0.001,
            else => 0,
        };
        for (before.voxels, after.voxels) |was, *is| {
            try testing.expect(@abs(was.value - is.value) <= most + 1e-6);
            try testing.expectEqual(was.value < 0, is.value < 0);
            is.value = was.value;
            try testing.expectEqual(was, is.*);
        }
    };
}

test "edits give the same bytes however many jobs share them" {
    const threads = @import("jobs.zig").threads;
    const gpa = testing.allocator;
    var file = try fileWithChannels();
    defer file.deinit(gpa);
    var models: [2]Model = undefined;
    var count: usize = 0;
    defer for (models[0..count]) |*model| model.deinit();
    for ([_]Jobs{ .{}, threads(8) }) |jobs| {
        models[count] = try .open(gpa, &file, 0, null);
        models[count].jobs = jobs;
        count += 1;
    }
    var prng: std.Random.DefaultPrng = .init(3);
    const random = prng.random();
    for (0..40) |i| {
        // Across the corner of eight regions.
        var dabs: [3]Dab = undefined;
        for (&dabs) |*dab| {
            dab.* = ball(0, 6 + 24 * random.float(f32));
            for (&dab.from, &dab.to) |*from, *to| {
                from.* += 40 * random.float(f32) - 20;
                to.* = from.* + 12 * random.float(f32) - 6;
            }
        }
        const brush: any_brush.Brush = .{ .kind = random.enumValue(any_brush.Brush.Kind), .color = .{ random.int(u8), 7, 9, 255 }, .strength = random.float(f32) };
        const ends = random.uintLessThan(u32, 3) == 0;
        const goes_back = random.uintLessThan(u32, 6) == 0;
        for (&models) |*model| {
            try any_brush.stroke(model, brush, dabs[0 .. 1 + i % 3]);
            if (ends) model.endStroke();
            if (goes_back) _ = try model.undo();
        }
        try expectSameBytes(&models[0], &models[1]);
    }
    try checkModel(&models[1]);
}

test "an edit that runs out of memory changes nothing" {
    // The first grows every array, and is the first one with paint.
    try testFailures(.{ .kind = .add, .color = .{ 9, 8, 7, 255 } }, ball(1, 14));
    try testFailures(.{ .kind = .smooth }, ball(5, 5));
    try testFailures(.{ .kind = .smooth }, ball(5, 20));
    var dab = ball(5, 5);
    dab.to[2] += 6;
    try testFailures(.{ .kind = .move }, dab);
    try testFailures(.{ .kind = .clay }, dab);
    try testFailures(.{ .kind = .flatten }, dab);
}

fn testFailures(brush: any_brush.Brush, dab: Dab) !void {
    const gpa = testing.allocator;
    const dabs = [_]Dab{dab};
    var failures: usize = 0;
    while (true) : (failures += 1) {
        var model: Model = try .create(gpa, .u16, 3);
        defer model.deinit();
        _ = try model.channel("rough", .u8, 2, "ab");
        try any_brush.stroke(&model, .{ .kind = .add }, &.{ball(5, 4)});
        // Half of the time it is part of a stroke.
        if (failures % 2 == 0) model.endStroke();
        var before: Slow = try .read(&model, Slow.UPPERS);
        defer before.deinit();
        var way: Slow.Way = .{};
        defer way.deinit();
        before.way = &way;
        const used = [_]u32{ model.values.used(), model.surface.used(), model.leaves.used() };

        var failing: std.testing.FailingAllocator = .init(gpa, .{ .fail_index = failures });
        model.gpa = failing.allocator();
        const result = any_brush.stroke(&model, brush, &dabs);
        model.gpa = gpa;
        if (result) |_| break else |err| try testing.expectEqual(error.OutOfMemory, err);
        try before.expectModel(&model);
        try testing.expectEqual(used, .{ model.values.used(), model.surface.used(), model.leaves.used() });
        try testing.expectEqual(1, model.steps.items.len);

        // It works the next time.
        if (failures % 8 != 0) continue;
        try before.stroke(model.grid(), brush, &dabs, "ab".*);
        try any_brush.stroke(&model, brush, &dabs);
        try before.expectModel(&model);
    }
    try testing.expect(failures > 10);
}

fn sizesOf(model: *const Model) [4]usize {
    return .{ model.values.len, model.surface.len, model.leaves.len, model.file.lowers.items.len };
}

test "room that is made in time is enough for the next stroke" {
    const gpa = testing.allocator;
    var model: Model = try .create(gpa, .u16, 3);
    defer model.deinit();
    _ = try model.channel("rough", .u8, 2, "ab");
    var grew: usize = 0;
    for (0..60) |i| {
        const dab: Dab = ball(@as(f32, @floatFromInt(i)) * 2.5, 12);
        const sizes = sizesOf(&model);
        try any_brush.stroke(&model, .{ .kind = if (i % 5 == 4) .carve else .add, .color = .{ 1, 2, 3, 255 } }, &.{dab});
        model.endStroke();
        // At first there is so little that one stroke needs more than there is.
        if (i > 12) try testing.expectEqual(sizes, sizesOf(&model));
        const before: Slow = try .read(&model, Slow.UPPERS);
        defer before.deinit();
        grew += @intFromBool(try model.makeRoom());
        try before.expectModel(&model);
    }
    try testing.expect(grew > 3 and grew < 40);

    // Without memory all stays as it was.
    while (try model.values.roomier() == null) {
        // The undo steps keep what each of them replaces.
        try any_brush.stroke(&model, .{ .kind = .carve }, &.{ball(100, 12)});
        try any_brush.stroke(&model, .{ .kind = .add }, &.{ball(100, 12)});
        model.endStroke();
        try any_brush.stroke(&model, .{ .kind = .carve }, &.{ball(100, 12)});
        model.endStroke();
    }
    var failures: usize = 0;
    while (true) : (failures += 1) {
        const before: Slow = try .read(&model, Slow.UPPERS);
        defer before.deinit();
        // Linux grows large blocks in place, which would leave fewer allocations to fail.
        var failing: std.testing.FailingAllocator = .init(gpa, .{ .fail_index = failures, .resize_fail_index = 0 });
        model.gpa = failing.allocator();
        const result = model.makeRoom();
        model.gpa = gpa;
        try before.expectModel(&model);
        if (result) |_| break else |err| try testing.expectEqual(error.OutOfMemory, err);
    }
    try testing.expect(failures > 1);
}

test "an undo that runs out of memory changes nothing" {
    const gpa = testing.allocator;
    var model: Model = try .create(gpa, .u16, 3);
    defer model.deinit();
    var states: [4]Slow = undefined;
    var count: usize = 0;
    defer for (states[0..count]) |state| state.deinit();
    // The last stroke has steps that shrink a list of leaves and let it grow again,
    // in one region and in the one next to it.
    var dab = ball(30, 14);
    dab.to[0] += 9;
    var beside = dab;
    beside.from[0] += 128;
    beside.to[0] += 128;
    const strokes = [states.len][]const struct { any_brush.Brush.Kind, f32 }{
        &.{.{ .add, 4 }},
        &.{.{ .add, 24 }},
        &.{.{ .carve, 20 }},
        &.{ .{ .add, 25 }, .{ .move, 14 }, .{ .carve, 28 }, .{ .move, 14 }, .{ .add, 26 }, .{ .move, 14 } },
    };
    for (strokes) |stroke| {
        for (stroke) |part| {
            var dabs = [2]Dab{ dab, beside };
            for (&dabs) |*d| {
                d.radius = part[1];
                if (part[0] != .move) d.to = d.from;
            }
            try any_brush.stroke(&model, .{ .kind = part[0] }, &dabs);
        }
        model.endStroke();
        states[count] = try .read(&model, Slow.UPPERS);
        count += 1;
    }
    try testing.expect(model.steps.items.len > states.len);

    var failures: usize = 0;
    var at: usize = states.len - 1;
    for ([_]bool{ true, true, true, false, false, false }) |is_undo| {
        const next = if (is_undo) at - 1 else at + 1;
        var i: usize = 0;
        while (true) : (i += 1) {
            // There is room for the leaves of one region, but not for both.
            try leaveRoom(&model, .{ 4096, 0, -4096 });
            const done = model.done;
            const used = model.leaves.used();
            var failing: std.testing.FailingAllocator = .init(gpa, .{ .fail_index = i });
            model.gpa = failing.allocator();
            const result = if (is_undo) model.undo() else model.redo();
            model.gpa = gpa;
            const actual: Slow = try .read(&model, Slow.UPPERS);
            defer actual.deinit();
            try checkModel(&model);
            if (result) |is_done| {
                try testing.expect(is_done);
                try states[next].expectEqual(actual);
                break;
            } else |err| try testing.expectEqual(error.OutOfMemory, err);
            failures += 1;
            try testing.expectEqual(done, model.done);
            try testing.expectEqual(used, model.leaves.used());
            try states[at].expectEqual(actual);
        }
        at = next;
    }
    try testing.expect(failures > 3);
}

test "a region grows back after another one took its room" {
    const gpa = testing.allocator;
    var model: Model = try .create(gpa, .u8, 3);
    defer model.deinit();
    const Part = struct { any_brush.Brush.Kind, f32, f32 };
    // Two balls, each in a region. A stroke makes the first one small and the
    // other one large, and then the reverse. The move starts a second step.
    const strokes = [2][]const Part{
        &.{ .{ .add, 64, 50 }, .{ .add, 192, 10 } },
        &.{ .{ .carve, 64, 58 }, .{ .add, 64, 10 }, .{ .add, 192, 40 }, .{ .move, 64, 6 }, .{ .add, 64, 51 }, .{ .carve, 192, 48 }, .{ .add, 192, 10 } },
    };
    var counts: [2][2]u32 = undefined;
    for (strokes, &counts) |parts, *count| {
        for (parts) |part| {
            const from = [3]f32{ part[1], 64, 64 };
            const to = [3]f32{ part[1], if (part[0] == .move) 65 else 64, 64 };
            try any_brush.stroke(&model, .{ .kind = part[0] }, &.{.{ .from = from, .to = to, .radius = part[2] }});
        }
        model.endStroke();
        for (count, model.file.lowers.items[0..2]) |*n, *lower| n.* = childCount(lower);
    }
    try testing.expectEqual(2, model.lower_count);
    try testing.expectEqual(3, model.steps.items.len);
    for (counts) |count| try testing.expect(count[0] > 10 * count[1]);
    for ([_]bool{ true, false, true, false }) |is_undo| {
        // There is only as much free room as the second ball needs when it is large.
        try leaveRoom(&model, .{ 128, 0, 0 });
        const is_used = try gpa.alloc(bool, model.leaves.len);
        defer gpa.free(is_used);
        @memset(is_used, false);
        for (model.file.lowers.items[0..2]) |*lower| @memset(is_used[lower.leaf_base..][0..childCount(lower)], true);
        const marker: Leaf = std.mem.bytesToValue(Leaf, &@as([@sizeOf(Leaf)]u8, @splat(0xaa)));
        for (is_used, model.file.leaves.items) |used, *leaf| {
            if (!used) leaf.* = marker;
        }
        for (model.leaves.free.items) |run| @memset(is_used[run.start..][0..run.count], true);
        try testing.expect(if (is_undo) try model.undo() else try model.redo());
        for (counts[@intFromBool(!is_undo)], model.file.lowers.items[0..2]) |n, *lower| try testing.expectEqual(n, childCount(lower));
        // Nothing went to room that the model doesn't know to be free.
        for (is_used, model.file.leaves.items[0..is_used.len]) |used, leaf| {
            if (!used) try testing.expectEqualDeep(marker, leaf);
        }
        try checkModel(&model);
    }
}

test "many strokes take little more room for leaves than the model needs" {
    const gpa = testing.allocator;
    var model: Model = try .create(gpa, .u8, 3);
    defer model.deinit();
    var prng: std.Random.DefaultPrng = .init(1);
    const random = prng.random();
    var mirror: Mirror = .{};
    defer mirror.deinit();
    // The model grows from nothing, and most of it stays the same in each stroke.
    for (0..300) |i| {
        var dab: Dab = .{ .from = undefined, .to = undefined, .radius = 4 };
        for (&dab.from) |*v| v.* = 100 * random.float(f32);
        dab.to = dab.from;
        const kinds = [_]any_brush.Brush.Kind{ .add, .add, .carve, .paint };
        try any_brush.stroke(&model, .{ .kind = kinds[i % 4], .color = .{ 1, 2, 3, 255 } }, &.{dab});
        model.endStroke();
        try mirror.follow(&model);
    }
    var count: u32 = 0;
    for (model.file.lowers.items[0..model.lower_count]) |*lower| count += childCount(lower);
    try testing.expect(count > 1000);
    // Most are of one region, whose list is there twice when it has to move.
    try testing.expect(model.leaves.len < 3 * count);
    // A dab is in at most 27 leaves, and changes the surface in some around it.
    try testing.expect(model.kept / model.steps.items.len < 40_000);
    try checkModel(&model);
    while (try model.undo()) {}
    for (model.file.lowers.items[0..model.lower_count]) |*lower| try testing.expectEqual(0, childCount(lower));
    try testing.expectEqual(0, model.leaves.used());
    try mirror.follow(&model);
    try checkUsed(&model);
}

test "a leaf that loses its surface gives back its room" {
    const gpa = testing.allocator;
    var model: Model = try .create(gpa, .u16, 3);
    defer model.deinit();
    // The surface moves out of the first leaf, which still has values then.
    for ([_]f32{ 1.5, 8.5 }) |radius| {
        try any_brush.stroke(&model, .{ .kind = .add }, &.{.{ .from = @splat(3.5), .to = @splat(3.5), .radius = radius }});
        model.endStroke();
        const leaf = &model.file.leaves.items[model.leafIn(model.regionAt(@splat(0)), 0).node().?];
        try testing.expect(picovdb.countWords(&leaf.words).values > 0);
        try testing.expectEqual(radius > 2, picovdb.countWords(&leaf.words).children == 0);
    }
    try checkUsed(&model);
}

test "the oldest steps go when the limit is reached" {
    const gpa = testing.allocator;
    var model: Model = try .create(gpa, .u16, 3);
    defer model.deinit();
    for (0..12) |i| {
        try any_brush.stroke(&model, .{ .kind = .add }, &.{ball(@floatFromInt(i), 5)});
        model.endStroke();
    }
    try testing.expectEqual(12, model.steps.items.len);
    var sum: usize = 0;
    for (model.steps.items) |*step| {
        try testing.expect(step.size > 0);
        sum += step.size;
    }
    try testing.expectEqual(sum, model.kept);
    for (0..5) |_| try testing.expect(try model.undo());
    const limit = model.kept / 2;
    model.setUndoLimit(limit);
    try testing.expect(model.kept <= limit and model.kept > 0);
    try checkModel(&model);
    var numbers = model.history();
    try testing.expect(numbers.oldest > 0 and numbers.oldest < 7);
    try testing.expectEqual(7, numbers.current);
    try testing.expectEqual(12, numbers.newest);
    var count = numbers.newest - numbers.current;
    while (try model.redo()) count -= 1;
    try testing.expectEqual(0, count);
    count = model.history().current - numbers.oldest;
    while (try model.undo()) : (count -= 1) try checkModel(&model);
    try testing.expectEqual(0, count);
    try testing.expect(model.steps.items.len < 12);
    // One that changes nothing has no number.
    try any_brush.stroke(&model, .{ .kind = .carve }, &.{ball(100, 5)});
    model.endStroke();
    try testing.expectEqual(Model.History{ .oldest = numbers.oldest, .current = numbers.oldest, .newest = 12 }, model.history());
    // Steps that are undone take room too.
    model.setUndoLimit(0);
    try testing.expectEqual(0, model.steps.items.len);
    try testing.expectEqual(Model.History{ .oldest = numbers.oldest, .current = numbers.oldest, .newest = numbers.oldest }, model.history());
    try checkModel(&model);
    // A stroke of more steps than one is dropped as one.
    try any_brush.stroke(&model, .{ .kind = .add }, &.{ball(2, 7)});
    try any_brush.stroke(&model, .{ .kind = .move }, &.{.{ .from = .{ 4096, 0, -4096 }, .to = .{ 4096, 3, -4096 }, .radius = 8 }});
    try testing.expectEqual(2, model.steps.items.len);
    numbers.current = numbers.oldest + 1;
    numbers.newest = numbers.current;
    try testing.expectEqual(numbers, model.history());
    model.endStroke();
    numbers.oldest += 1;
    try testing.expectEqual(numbers, model.history());
}

test "a shape larger than a region is inside all through" {
    const gpa = testing.allocator;
    var model: Model = try .create(gpa, .u16, 3);
    defer model.deinit();
    // Regions in it that are all inside have a node, as they may be edited more.
    const dab: Dab = .{ .from = .{ 60, 70, 80 }, .to = .{ 60, 70, 300 }, .radius = 150 };
    try any_brush.stroke(&model, .{ .kind = .add }, &.{dab});
    try checkModel(&model);
    var accessor: picovdb.Accessor = .init(&model.file, model.grid());
    var prng: std.Random.DefaultPrng = .init(1);
    const random = prng.random();
    for (0..50_000) |_| {
        const ijk = [3]i32{ random.intRangeAtMost(i32, -120, 240), random.intRangeAtMost(i32, -120, 240), random.intRangeAtMost(i32, -100, 480) };
        const d = std.math.clamp(dab.distance(1, pointOf(ijk))[0], -3, 3);
        try testing.expectApproxEqAbs(d, accessor.getValue(ijk), 1e-4);
    }
    // Carving all of it leaves nothing in the file.
    var larger = dab;
    larger.radius += 7; // clear of the band on both sides
    try any_brush.stroke(&model, .{ .kind = .carve }, &.{larger});
    var file: picovdb.File = .{};
    defer file.deinit(gpa);
    try model.save(testing.allocator, &file, "");
    try testing.expectEqual(0, file.leaves.items.len);
    try testing.expectEqual(0, file.lowers.items.len);
    try testing.expectEqual(0, file.uppers.items.len);
}

test "a region that is added moves those after it" {
    const gpa = testing.allocator;
    var model: Model = try .create(gpa, .u16, 3);
    defer model.deinit();
    var mirror: Mirror = .{};
    defer mirror.deinit();
    // Twice in one region, then in one before it, and in one of another upper node.
    const places = [_]f32{ 300, 310, 60, -60, 180 };
    for (places) |place| {
        try any_brush.stroke(&model, .{ .kind = .add }, &.{.{ .from = @splat(place), .to = @splat(place), .radius = 8 }});
        model.endStroke();
        try checkModel(&model);
        try mirror.follow(&model);
    }
    try testing.expectEqual(4, model.lower_count);
    for (0..2) |_| {
        for (places) |_| {
            try testing.expect(try model.undo());
            try checkModel(&model);
            try mirror.follow(&model);
        }
        for (places) |_| {
            try testing.expect(try model.redo());
            try checkModel(&model);
            try mirror.follow(&model);
        }
    }
}

test "a surface goes across a whole leaf in one call" {
    const gpa = testing.allocator;
    for (0..24) |i| {
        // Along each axis, from each voxel of a leaf.
        const offset = @as(f32, @floatFromInt(i / 3)) - 12;
        var model: Model = try .create(gpa, .u16, 3);
        defer model.deinit();
        try any_brush.stroke(&model, .{ .kind = .add }, &.{ball(offset, 7)});
        var slow: Slow = try .read(&model, Slow.UPPERS);
        defer slow.deinit();
        var way: Slow.Way = .{};
        defer way.deinit();
        slow.way = &way;
        var dabs = [_]Dab{ball(offset, 12)};
        // The surface is in the middle of the brush, where it moves furthest.
        dabs[0].from[i % 3] += 7;
        dabs[0].to[i % 3] += 7 + 12;
        try slow.stroke(model.grid(), .{ .kind = .move }, &dabs, @splat(0));
        try any_brush.stroke(&model, .{ .kind = .move }, &dabs);
        try slow.expectModel(&model);
    }
}

test "a leaf goes from outside to inside, or back, in one call" {
    for ([_]f32{ 30, -30 }) |way| {
        var model: Model = try .create(testing.allocator, .u16, 3);
        defer model.deinit();
        try model.combineShape(&.box(.{ 0, 0, -40 }, .{ 80, 80, 40 }, 0), @splat(0), .@"union", 0);
        const leaf = [3]i32{ 0, 0, if (way > 0) 8 else -16 };
        const before: Slot, const after: Slot = if (way > 0) .{ .outside, .inside } else .{ .inside, .outside };
        try testing.expectEqual(before, model.leafAt(leaf));
        try any_brush.stroke(&model, .{ .kind = .move }, &.{.{ .from = .{ 4, 4, 0 }, .to = .{ 4, 4, way }, .radius = 60 }});
        try testing.expectEqual(after, model.leafAt(leaf));
    }
}

test "isNextTo finds the leaves that have voxels near a box" {
    var prng: std.Random.DefaultPrng = .init(6);
    const random = prng.random();
    for (0..200) |i| {
        var planes: [8]u64 = @splat(0);
        var least: [3]usize = @splat(7);
        var most: [3]usize = @splat(0);
        for (0..1 + i % 3) |_| {
            const voxel = [3]usize{ random.uintLessThan(usize, 8), random.uintLessThan(usize, 8), random.uintLessThan(usize, 8) };
            planes[voxel[0]] |= @as(u64, 1) << @intCast(voxel[1] * 8 + voxel[2]);
            for (&least, &most, voxel) |*low, *high, v| {
                low.* = @min(low.*, v);
                high.* = @max(high.*, v);
            }
        }
        const box = boxOf(&planes);
        try testing.expectEqual([2][3]usize{ least, most }, box);
        for (0..27) |n| for ([_]usize{ 1, 3, 5 }) |reach| {
            var is_near = true;
            const to = Area.nextTo(@splat(0), n);
            for (to, least, most) |first, low, high| {
                // The distance along this axis from the box to the nearest voxel of
                // the other leaf.
                if (first < 0 and @as(i32, @intCast(low)) - (first + 7) > reach) is_near = false;
                if (first > 0 and first - @as(i32, @intCast(high)) > reach) is_near = false;
            }
            try testing.expectEqual(is_near, isNextTo(box, n, reach));
        };
    }
}

test "smoothing takes the surface into a region that was inside all through" {
    const gpa = testing.allocator;
    var file: picovdb.File = .{};
    defer file.deinit(gpa);
    const corner = Slow.REGIONS;
    {
        // The region from the corner up, and the corner of a solid around it.
        var solid: Model = try .create(gpa, .u16, 3);
        defer solid.deinit();
        var middle: [3]f32 = undefined;
        for (&middle, corner) |*v, at| v.* = @floatFromInt(at + 64);
        try any_brush.stroke(&solid, .{ .kind = .add }, &.{.{ .from = middle, .to = middle, .radius = 118 }});
        for (0..3) |axis| {
            var at: [3]f32 = undefined;
            for (&at, corner) |*v, c| v.* = @floatFromInt(c);
            at[axis] -= 1003.2;
            try any_brush.stroke(&solid, .{ .kind = .carve }, &.{.{ .from = at, .to = at, .radius = 1000 }});
        }
        try solid.save(testing.allocator, &file, "");
    }
    var model: Model = try .open(gpa, &file, 0, null);
    defer model.deinit();
    try testing.expectEqual(Slot.inside, model.regionAt(corner));
    // At the corner, then at a face with leaves behind it that are inside.
    for ([_]i32{ 0, 32 }, [_]f32{ 17, 14 }) |along, radius| {
        const middle = [3]i32{ corner[0], corner[1] + along, corner[2] + along };
        var slow: Slow = try .read(&model, middle);
        defer slow.deinit();
        var at: [3]f32 = undefined;
        for (&at, middle) |*v, m| v.* = @floatFromInt(m);
        const dabs = [_]Dab{.{ .from = at, .to = at, .radius = radius }};
        for (0..4) |_| {
            try slow.stroke(model.grid(), .{ .kind = .smooth }, &dabs, @splat(0));
            try any_brush.stroke(&model, .{ .kind = .smooth }, &dabs);
        }
        try slow.expectModel(&model);
    }
    try testing.expect(model.regionAt(corner).node() != null);
}

test "paint moves with the surface, and a long stroke is still one to undo" {
    const gpa = testing.allocator;
    var model: Model = try .create(gpa, .u8, 3);
    defer model.deinit();
    // A spot of paint on a nearly flat surface at z = 0.
    try any_brush.stroke(&model, .{ .kind = .add }, &.{.{ .from = .{ 0, 0, -400 }, .to = .{ 0, 0, -400 }, .radius = 400 }});
    const spot: Dab = .{ .from = @splat(0), .to = @splat(0), .radius = 6 };
    try any_brush.stroke(&model, .{ .kind = .paint, .color = .{ 1, 2, 3, 255 } }, &.{spot});
    model.endStroke();
    var states: [3]Slow = undefined;
    for (&states, 0..) |*state, stroke| {
        if (stroke > 0) {
            // By less than half a voxel a call, so none of them moves paint by a whole one.
            var dab: Dab = .{ .from = @splat(0), .to = @splat(0), .radius = if (stroke == 1) 15 else 3 };
            for (0..60) |i| {
                dab.from = dab.to;
                dab.to[0] += 0.2;
                dab.to[1] += if (stroke == 1) 0 else if (i % 4 < 2) 0.8 else -0.8;
                try any_brush.stroke(&model, .{ .kind = .move }, &.{dab});
            }
            if (stroke == 1) {
                // A voxel is painted if it came from the spot.
                try testing.expectEqual(2, model.steps.items.len);
                var accessor: picovdb.Accessor = .init(&model.file, model.grid());
                var painted: usize = 0;
                for (0..48 * 48) |n| {
                    var ijk = [3]i32{ @as(i32, @intCast(n / 48)) - 20, @as(i32, @intCast(n % 48)) - 24, 2 };
                    while (ijk[2] > -6) : (ijk[2] -= 1) {
                        _ = accessor.get(ijk);
                        const index = accessor.surfaceIndex() orelse continue;
                        var middle = pointOf(ijk);
                        for (&middle) |*v| v.* += @splat(0.5);
                        const away = spot.distance(1, model.path.trace(1, middle).at)[0];
                        const is_painted = model.file.colorsOf(model.grid(), index, 1)[0][3] > 0;
                        painted += @intFromBool(is_painted);
                        if (@abs(away) > 1.8) try testing.expectEqual(away < 0, is_painted);
                    }
                }
                try testing.expect(painted > 80);
            }
            model.endStroke();
        }
        state.* = try .read(&model, @splat(0));
    }
    defer for (states) |state| state.deinit();
    try testing.expect(model.steps.items.len > 3); // the second one has several steps
    try testing.expect(!std.mem.eql(u8, std.mem.sliceAsBytes(states[1].voxels), std.mem.sliceAsBytes(states[2].voxels)));
    for ([_]bool{ true, false, true, false }) |is_undo| {
        for (0..2) |i| {
            try testing.expect(if (is_undo) try model.undo() else try model.redo());
            try states[if (is_undo) 1 - i else i + 1].expectModel(&model);
        }
    }
    // Its steps go together too.
    model.setUndoLimit(model.kept - 1);
    try testing.expect(try model.undo());
    try testing.expect(try model.undo());
    try testing.expect(!try model.undo());
    model.setUndoLimit(model.kept - 1);
    try testing.expect(try model.redo());
    try testing.expect(!try model.redo());
    try checkModel(&model);
}

test "one long move is like many short ones" {
    const gpa = testing.allocator;
    var models: [2]Model = undefined;
    for (&models, [_]usize{ 1, 20 }, 0..) |*model, calls, i| {
        errdefer for (models[0..i]) |*other| other.deinit();
        model.* = try .create(gpa, .f32, 3);
        errdefer model.deinit();
        try any_brush.stroke(model, .{ .kind = .add }, &.{.{ .from = @splat(0), .to = @splat(0), .radius = 20 }});
        var dab: Dab = .{ .from = undefined, .to = .{ 20, 0, 0 }, .radius = 16 };
        for (0..calls) |_| {
            dab.from = dab.to;
            dab.to[0] += 40 / @as(f32, @floatFromInt(calls));
            try any_brush.stroke(model, .{ .kind = .move }, &.{dab});
        }
        try checkModel(model);
    }
    defer for (&models) |*model| model.deinit();
    var long: picovdb.Accessor = .init(&models[0].file, models[0].grid());
    var short: picovdb.Accessor = .init(&models[1].file, models[1].grid());
    // The tip is past the leaves next to those that had a surface.
    try testing.expect(short.getValue(.{ 55, 0, 0 }) < 0);
    for (0..80) |x| for (0..20) |y| for (0..20) |z| {
        const ijk = [3]i32{ @intCast(x), @intCast(y), @intCast(z) };
        try testing.expectApproxEqAbs(short.getValue(ijk), long.getValue(ijk), 0.3);
    };
}

test "paint changes no shape, and a wide brush stays with the model" {
    const gpa = testing.allocator;
    var model: Model = try .create(gpa, .u16, 3);
    defer model.deinit();
    var regions: [20][3]i32 = undefined;
    const wide: Dab = .{ .from = @splat(0), .to = .{ 0, 1, 0 }, .radius = 1 << 21 };
    for ([_]any_brush.Brush.Kind{ .carve, .paint, .smooth, .move, .clay, .flatten }) |kind| {
        try any_brush.stroke(&model, .{ .kind = kind, .color = .{ 1, 2, 3, 255 } }, &.{wide});
        try testing.expectEqual(0, model.steps.items.len);
    }
    try any_brush.stroke(&model, .{ .kind = .add, .color = .{ 9, 9, 9, 0 } }, &.{ball(0, 9)});
    try testing.expectEqual(NONE, model.grid().colors); // no paint
    model.endStroke();
    try testing.expectEqual(8, model.takeChangedRegions(&regions));
    try any_brush.stroke(&model, .{ .kind = .paint, .color = .{ 1, 2, 3, 255 } }, &.{wide});
    try testing.expect(try model.undo());
    try testing.expect(try model.redo());
    try testing.expectEqual(0, model.takeChangedRegions(&regions));
    const slow: Slow = try .read(&model, Slow.UPPERS);
    defer slow.deinit();
    for (slow.voxels) |voxel| try testing.expectEqual(voxel.surface, std.mem.eql(u8, &voxel.color, &.{ 1, 2, 3, 255 }));
    for ([_]any_brush.Brush.Kind{ .smooth, .move }) |kind| {
        try any_brush.stroke(&model, .{ .kind = kind }, &.{wide});
        try testing.expectEqual(8, model.takeChangedRegions(&regions));
    }
    try any_brush.stroke(&model, .{ .kind = .carve }, &.{wide});
    try testing.expectEqual(8, model.takeChangedRegions(&regions));
    for (model.file.lowers.items[0..model.lower_count]) |*lower| try testing.expectEqual(0, childCount(lower));
}

test "a move takes values from regions without leaves" {
    const gpa = testing.allocator;
    var model: Model = try .create(gpa, .u16, 3);
    defer model.deinit();
    // It fills the first region, and its surface is right behind the last corner.
    const middle: [3]f32 = @splat(64);
    try any_brush.stroke(&model, .{ .kind = .add }, &.{.{ .from = middle, .to = middle, .radius = 114 }});
    model.endStroke();
    const first: [3]i32 = @splat(0);
    try testing.expectEqual(0, childCount(&model.file.lowers.items[model.regionAt(first).node().?]));
    const eye: [3]f32 = @splat(200);
    const before = (try model.trace(eye, @splat(-1), 500, .now)).?.distance;
    var at: [3]f32 = @splat(130);
    // Out and in again, so the surface comes into the regions around and goes.
    for ([_]f32{ 3, 3, -3, -3 }, 0..) |way, i| {
        const from = at;
        for (&at) |*v| v.* += way;
        try any_brush.stroke(&model, .{ .kind = .move, .strength = 1 }, &.{.{ .from = from, .to = at, .radius = 40 }});
        try testing.expect(!model.past.regions.contains(first));
        var accessor: picovdb.Accessor = .init(&model.file, model.grid());
        for (120..129) |v| try testing.expect(accessor.getValue(@splat(@intCast(v))) < 0);
        const now = (try model.trace(eye, @splat(-1), 500, .now)).?.distance;
        if (i == 1) try testing.expect(now < before - 6);
        if (i == 3) try testing.expectApproxEqAbs(before, now, 1);
    }
}

test "bad dabs, brushes and grids are refused" {
    const gpa = testing.allocator;
    var model: Model = try .create(gpa, .u8, 3);
    defer model.deinit();
    const good = ball(0, 5);
    for ([_]f32{ 0, -1, std.math.inf(f32), std.math.nan(f32), 1e9 }) |bad| {
        var dab = good;
        dab.radius = bad;
        try testing.expectError(error.BadDab, any_brush.stroke(&model, .{ .kind = .add }, &.{ good, dab }));
        dab = good;
        dab.to[1] = if (bad == 0 or bad == -1) -1e9 else bad;
        try testing.expectError(error.BadDab, any_brush.stroke(&model, .{ .kind = .add }, &.{ good, dab }));
    }
    for ([_]f32{ -0.1, 1.1, std.math.nan(f32) }) |bad| {
        for ([_]any_brush.Brush.Kind{ .smooth, .move, .flatten }) |kind| try testing.expectError(error.BadBrush, any_brush.stroke(&model, .{ .kind = kind, .strength = bad }, &.{good}));
        try testing.expectError(error.BadBrush, any_brush.stroke(&model, .{ .kind = .clay, .strength = bad * 11 }, &.{good}));
    }
    for ([_][2]f32{ .{ -0.1, 0 }, .{ 0, 1.1 }, .{ std.math.nan(f32), 0 }, .{ 0, std.math.inf(f32) } }) |bad| {
        for ([_]any_brush.Brush.Kind{ .move, .clay, .flatten }) |kind| try testing.expectError(error.BadBrush, any_brush.stroke(&model, .{ .kind = kind, .curve = bad }, &.{good}));
        // The other brushes don't read the curve.
        try any_brush.stroke(&model, .{ .kind = .paint, .curve = bad }, &.{good});
    }
    var far = good;
    far.to[0] += 257 * far.radius;
    for ([_]any_brush.Brush.Kind{ .move, .clay, .flatten }) |kind| {
        try testing.expectError(error.BadDab, any_brush.stroke(&model, .{ .kind = kind }, &.{ good, far }));
        try testing.expectError(error.BadDab, any_brush.stroke(&model, .{ .kind = kind, .pairs = true }, &.{ good, far }));
    }
    // Each side of a pair can go as far as a single dab.
    far.to[0] -= 2 * far.radius;
    for ([_]any_brush.Brush.Kind{ .move, .clay, .flatten }) |kind| {
        try any_brush.stroke(&model, .{ .kind = kind }, &.{far});
        try any_brush.stroke(&model, .{ .kind = kind, .pairs = true }, &.{ far, far });
    }
    try testing.expectEqual(0, model.steps.items.len);
    try any_brush.stroke(&model, .{ .kind = .add }, &.{});
    try testing.expect(!try model.undo());
    try testing.expect(!try model.redo());

    var file: picovdb.File = .{};
    defer file.deinit(gpa);
    try model.save(testing.allocator, &file, "");
    file.grids.items[0].kind = @backingInt(picovdb.Kind.density);
    try testing.expectError(error.UnsupportedGrid, Model.open(gpa, &file, 0, null));
}

test "a value that is read and stored again stays the same" {
    for ([_]f32{ 0.7, 1.5, 2.9, 3, 4.1, 10 }) |half_width| {
        inline for ([_]Format{ .u8, .u16 }) |format| {
            const gpa = testing.allocator;
            var model: Model = try .create(gpa, format, half_width);
            defer model.deinit();
            const codec: Codec(format) = .init(model.grid());
            for (0..@as(u32, std.math.maxInt(Stored(format))) + 1) |i| {
                const stored: @Vector(1, Stored(format)) = @splat(@intCast(i));
                try testing.expectEqual(codec.load(1, stored), codec.load(1, codec.store(1, codec.load(1, stored))));
            }
        }
    }
}

/// The quarter turn number n of 24 as a quaternion, and its rows.
fn quarterTurn(n: usize) struct { [4]f32, [3][3]i32 } {
    var turns: [24]struct { [4]f32, [3][3]i32 } = undefined;
    var count: usize = 0;
    for (0..81) |i| {
        // All with parts of 0, 1 or -1, made as long as 1.
        const parts = [4]i32{ @as(i32, @intCast(i % 3)) - 1, @as(i32, @intCast(i / 3 % 3)) - 1, @as(i32, @intCast(i / 9 % 3)) - 1, @as(i32, @intCast(i / 27 % 3)) - 1 };
        var length: i32 = 0;
        for (parts) |v| length += v * v;
        if (length == 0 or length == 3) continue;
        const x, const y, const z, const w = parts;
        const rows: [3][3]i32 = .{
            .{ length - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w) },
            .{ 2 * (x * y + z * w), length - 2 * (x * x + z * z), 2 * (y * z - x * w) },
            .{ 2 * (x * z - y * w), 2 * (y * z + x * w), length - 2 * (x * x + y * y) },
        };
        var turn: [3][3]i32 = undefined;
        for (&turn, rows) |*to, row| for (to, row) |*v, a| {
            v.* = @divExact(a, length);
        };
        for (turns[0..count]) |known| {
            if (std.meta.eql(known[1], turn)) break;
        } else {
            const by = 1 / @sqrt(@as(f32, @floatFromInt(length)));
            var rotation: [4]f32 = undefined;
            for (&rotation, parts) |*to, v| to.* = @as(f32, @floatFromInt(v)) * by;
            turns[count] = .{ rotation, turn };
            count += 1;
        }
    }
    std.debug.assert(count == 24);
    return turns[n];
}

/// A model with some paint and rough parts around the middle of a test's box.
fn blob(format: Format, middle: [3]i32, seed: u64) !Model {
    var prng: std.Random.DefaultPrng = .init(seed);
    const random = prng.random();
    var model: Model = try .create(testing.allocator, format, 3);
    errdefer model.deinit();
    if (seed % 3 != 0) {
        var bytes: [2]u8 = undefined;
        for (0..3) |_| {
            random.bytes(&bytes);
            _ = try model.channel("rough", .u8, 2, &bytes);
            try any_brush.stroke(&model, .{ .kind = .add, .color = if (seed % 3 == 1) @splat(0) else .{ random.int(u8), random.int(u8), 7, 255 } }, &.{dabAround(random, middle, 10, 7)});
        }
    } else for (0..3) |_| try any_brush.stroke(&model, .{ .kind = .add }, &.{dabAround(random, middle, 10, 7)});
    try any_brush.stroke(&model, .{ .kind = .carve, .color = if (seed % 3 == 2) .{ 1, random.int(u8), 200, 255 } else @splat(0) }, &.{dabAround(random, middle, 8, 4)});
    model.endStroke();
    return model;
}

fn dabAround(random: std.Random, middle: [3]i32, spread: f32, radius: f32) Dab {
    var dab: Dab = .{ .from = undefined, .to = undefined, .radius = radius * (0.6 + 0.4 * random.float(f32)) };
    for (&dab.from, &dab.to, middle) |*from, *to, v| {
        from.* = @as(f32, @floatFromInt(v)) + (random.float(f32) - 0.5) * spread;
        to.* = from.* + (random.float(f32) - 0.5) * 4;
    }
    return dab;
}

/// Checks an edit of a whole model against the voxels that it should make, that
/// undo and redo bring back both, and that a copy of the arrays keeps up.
fn checkEdit(model: *Model, before: Slow, expected: Slow, mirror: *Mirror) !void {
    const after: Slow = try .read(model, before.middle);
    defer after.deinit();
    try expected.expectEqual(after);
    try checkModel(model);
    try mirror.follow(model);
    const now = model.history().current;
    var is_same = true;
    for (before.voxels, after.voxels) |a, b| is_same = is_same and std.meta.eql(a, b);
    if (is_same) return;
    try testing.expect(!model.in_stroke);
    for ([_]Slow{ before, after }, 0..) |state, i| {
        try testing.expect(if (i == 0) try model.undo() else try model.redo());
        try state.expectModel(model);
        try mirror.follow(model);
    }
    try testing.expectEqual(now, model.history().current);
}

test "models join as their voxels do, at any quarter turn" {
    for (0..72) |i| {
        const middle = if (i % 2 == 0) Slow.UPPERS else Slow.REGIONS;
        const format: Format = switch (i % 5) {
            0 => .f32,
            1 => .u8,
            2 => .f16,
            else => .u16,
        };
        var model = try blob(format, middle, i);
        defer model.deinit();
        var other = try blob(if (i % 4 == 3) .u8 else .f32, .{ 3, -5, 130 }, i * 7 + i / 9);
        defer other.deinit();
        var mirror: Mirror = .{};
        defer mirror.deinit();
        try mirror.follow(&model);
        const rotation, const turn = quarterTurn(i % 24);
        // The middle of the other one lands near that of the model.
        var by = middle;
        for (&by, turn) |*v, row| v.* += 2 - (row[0] * 3 + row[1] * -5 + row[2] * 130);
        const op: Op = @fromBackingInt(@intCast(i / 24));

        const before: Slow = try .read(&model, middle);
        defer before.deinit();
        const expected: Slow = try .read(&model, middle);
        defer expected.deinit();
        const has_channel = model.file.channels.items.len > 0;
        try expected.combine(model.grid(), op, &Slow.Other{ .model = &other, .turn = turn, .by = by, .fill = if (has_channel) model.fills.items[0][0..2].* else @splat(0) });
        if (!has_channel) for (expected.voxels) |*voxel| {
            voxel.rough = @splat(0);
        };
        try model.combine(&other, &.{ .rotation = rotation, .move = .{ @floatFromInt(by[0]), @floatFromInt(by[1]), @floatFromInt(by[2]) } }, op, 0);
        checkEdit(&model, before, expected, &mirror) catch |err| {
            std.debug.print("number {}\n", .{i});
            return err;
        };
    }
}

/// A shape near the middle of a test's box.
fn randomShape(random: std.Random, middle: [3]i32) Shape {
    const dab = dabAround(random, middle, 12, 7);
    return switch (random.uintLessThan(u32, 4)) {
        0 => .sphere(dab.from, dab.radius),
        1 => .box(dab.from, .{ dab.radius, 1 + 5 * random.float(f32), 3 }, 2 * random.float(f32)),
        2 => .capsule(dab.from, dab.to, dab.radius),
        else => .cylinder(dab.from, dab.to, dab.radius),
    };
}

test "shapes join as their distances at each voxel do" {
    const gpa = testing.allocator;
    var prng: std.Random.DefaultPrng = .init(5);
    const random = prng.random();
    for (0..48) |i| {
        const middle = if (i % 2 == 0) Slow.UPPERS else Slow.REGIONS;
        const format: Format = switch (i % 4) {
            0 => .u8,
            1 => .f16,
            2 => .f32,
            else => .u16,
        };
        var model = if (i % 7 == 0) try Model.create(gpa, format, 3) else try blob(format, middle, i);
        defer model.deinit();
        var mirror: Mirror = .{};
        defer mirror.deinit();
        try mirror.follow(&model);
        var shape = randomShape(random, middle);
        const op: Op = @fromBackingInt(@intCast(i / 2 % 3));
        // Only what is added has to end somewhere.
        if (op != .@"union" and i % 5 == 0) {
            shape.min = @splat(-std.math.inf(f32));
            shape.max = @splat(std.math.inf(f32));
        }
        const paint: picovdb.Color = if (random.boolean()) .{ 9, 8, random.int(u8), 255 } else @splat(0);
        const has_channel = model.file.channels.items.len > 0;

        const before: Slow = try .read(&model, middle);
        defer before.deinit();
        const expected: Slow = try .read(&model, middle);
        defer expected.deinit();
        try expected.combine(model.grid(), op, &Slow.Stamp{ .shape = &shape, .color = paint, .fill = if (has_channel) model.fills.items[0][0..2].* else @splat(0) });
        try model.combineShape(&shape, paint, op, 0);
        checkEdit(&model, before, expected, &mirror) catch |err| {
            std.debug.print("number {}\n", .{i});
            return err;
        };
    }
}

pub fn expectSameBytes(a: *const Model, b: *const Model) !void {
    for (0..a.changes.items.len) |array| {
        const which: Array = @fromBackingInt(@intCast(array));
        try testing.expect(std.mem.eql(u8, a.bytesOf(which).?, b.bytesOf(which).?));
    }
}

test "a capsule gives the same bytes as a dab" {
    for ([_]Op{ .@"union", .subtract, .@"union" }, [_]f32{ 6, 9, 150 }) |op, radius| {
        const dab: Dab = .{ .from = .{ 4100.3, 7.1, -4090.7 }, .to = .{ 4080.9, -9.4, -4085.2 }, .radius = radius };
        var models: [2]Model = undefined;
        for (&models) |*model| model.* = try blob(.u16, Slow.UPPERS, 2);
        defer for (&models) |*model| model.deinit();
        try any_brush.stroke(&models[0], .{ .kind = if (op == .@"union") .add else .carve, .color = .{ 5, 6, 7, 255 } }, &.{dab});
        models[0].endStroke();
        try models[1].combineShape(&.capsule(dab.from, dab.to, dab.radius), .{ 5, 6, 7, 255 }, op, 0);
        try expectSameBytes(&models[0], &models[1]);
    }
}

/// Red where x is above zero, and blue elsewhere. The blue is thin.
fn halves(_: ?*anyopaque, count: u32, points: [*]const [3]f32, _: [*]const [3]f32, out: [*]picovdb.Color) callconv(.c) i32 {
    for (points[0..count], out[0..count]) |p, *to| to.* = if (p[0] > 0) .{ 255, 0, 0, 255 } else .{ 0, 0, 255, 128 };
    return 0;
}

test "a model that is turned and scaled keeps its shape and its paint" {
    const gpa = testing.allocator;
    const Case = struct { scale: f32, radius: f32 = 9, other_band: f32 = 3, band: f32 = 3 };
    for ([_]Case{
        .{ .scale = 1 },
        .{ .scale = 0.6 },
        .{ .scale = 0.45, .radius = 14 },
        .{ .scale = 0.11, .radius = 50 },
        .{ .scale = 1.9 },
        .{ .scale = 7.3, .radius = 5 },
        .{ .scale = 1, .band = 5 },
        .{ .scale = 1.3, .other_band = 2, .band = 6 },
    }, 0..) |case, i| {
        const size = case.radius / 9;
        const dab: Dab = .{ .from = .{ -14 * size, 5 * size, 130 }, .to = .{ 15 * size, -4 * size, 125 }, .radius = case.radius };
        var other: Model = try .create(gpa, if (i % 2 == 0) .u16 else .f32, case.other_band);
        defer other.deinit();
        try any_brush.stroke(&other, .{ .kind = .add }, &.{dab});
        try other.paint(&.{ .colors = halves });

        const placement: Placement = .{ .scale = case.scale, .rotation = .{ 0.1, -0.7, 0.5, 0.5 }, .move = .{ 120.3, -7.6, 250.1 } };
        var there: solids.Placed = undefined;
        try there.init(gpa, .{}, &other.file, &placement);
        defer there.deinit();
        var here: Dab = .{ .from = undefined, .to = undefined, .radius = dab.radius * case.scale };
        for ([_][3]f32{ dab.from, dab.to }, [_]*[3]f32{ &here.from, &here.to }) |from, to| {
            for (to, there.axes, placement.move) |*v, row, by| {
                v.* = by;
                for (row, from) |a, b| v.* += @as(f32, @floatCast(a)) * b * case.scale;
            }
        }

        var model: Model = try .create(gpa, .f32, case.band);
        defer model.deinit();
        try model.combine(&other, &placement, .@"union", 0);
        try checkModel(&model);
        var accessor: picovdb.Accessor = .init(&model.file, model.grid());
        const margin: i32 = @intFromFloat(case.band + 3);
        const low, const high = nodesNear(&.{here}, case.band, 0).?;
        var walk: Walk = .init(.{ low[0] - margin, low[1] - margin, low[2] - margin }, .{ high[0] + margin, high[1] + margin, high[2] + margin }, null, 0, 1);
        var worst: [2]f32 = @splat(0);
        var painted: [2]usize = @splat(0);
        while (walk.next()) |ijk| {
            const distance = std.math.clamp(here.distance(1, pointOf(ijk))[0], -case.band, case.band);
            const value = accessor.getValue(ijk);
            const off = @abs(value - distance);
            worst[0] = @max(worst[0], off);
            if (@abs(distance) < 1) worst[1] = @max(worst[1], off);
            const surface = accessor.surfaceIndex() orelse continue;
            const x = placed: {
                var x: f64 = 0;
                for (there.axes, ijk, placement.move) |row, v, by| x += row[0] * (@as(f64, @floatFromInt(v)) + 0.5 - by) / case.scale;
                break :placed x;
            };
            const paint = model.file.colorsOf(model.grid(), surface, 1)[0];
            if (@abs(x) < 1.5 + 1.5 / case.scale) continue;
            try testing.expectEqual(if (x > 0) picovdb.Color{ 255, 0, 0, 255 } else .{ 0, 0, 255, 128 }, paint);
            painted[@intFromBool(x > 0)] += 1;
        }
        errdefer std.debug.print("number {}: {any}, painted {any}\n", .{ i, worst, painted });
        // What is off between the voxels of the other model grows with it.
        try testing.expect(worst[0] < 0.4 and worst[1] < 0.08 * @max(case.scale, 1));
        try testing.expect(painted[0] > 5 and painted[1] > 5);
    }
}

test "a wall thinner than a voxel keeps its paint when it is turned" {
    const red: picovdb.Color = .{ 255, 0, 0, 255 };
    var wall: Model = try .create(testing.allocator, .u16, 3);
    defer wall.deinit();
    try wall.combineShape(&.sphere(@splat(0), 17), red, .@"union", 0);
    try wall.combineShape(&.sphere(@splat(0), 16.3), red, .subtract, 0);
    for ([_]f32{ 0.7, 1, 1.4 }) |scale| {
        var turned: Model = try .create(testing.allocator, .u16, 3);
        defer turned.deinit();
        try turned.combine(&wall, &.{ .scale = scale, .rotation = .{ 0.1, 0.7, 0.1, 0.7 } }, .@"union", 0);
        var count: usize = 0;
        for (turned.file.leaves.items) |*leaf| {
            const own = picovdb.countWords(&leaf.words).children;
            count += own;
            for (turned.file.colorsOf(turned.grid(), leaf.surface_base, own)) |color_| try testing.expectEqual(red, color_);
        }
        try testing.expect(count > 1000);
    }
}

test "a model joins with itself, and with a copy of itself" {
    for (0..3) |i| {
        var model = try blob(.u16, Slow.UPPERS, 1 + i);
        defer model.deinit();
        var other = try model.copy();
        defer other.deinit();
        const start: Slow = try .read(&model, Slow.UPPERS);
        defer start.deinit();
        try start.expectModel(&other);
        try testing.expectEqual(0, other.history().newest);

        // They act alike from here on, and one doesn't change the other.
        var first = try other.copy();
        defer first.deinit();
        const rotation, const turn = quarterTurn(5 + i);
        var placement: Placement = .{ .rotation = rotation };
        for (&placement.move, turn, Slow.UPPERS) |*v, row, middle| {
            var there: i32 = 0;
            for (row, Slow.UPPERS) |a, b| there += a * b;
            v.* = @floatFromInt(middle - there + 3);
        }
        const op: Op = @fromBackingInt(@intCast(i));
        try other.combine(&model, &placement, op, 0);
        try first.combine(&first, &placement, op, 0);
        try expectSameBytes(&other, &first);
        try start.expectModel(&model);
        try testing.expect(other.history().newest == 1);
    }
}

test "a whole model joins with the same bytes however many jobs share it" {
    const gpa = testing.allocator;
    var other: Model = try .create(gpa, .u16, 3);
    defer other.deinit();
    try any_brush.stroke(&other, .{ .kind = .add }, &.{.{ .from = .{ 0, 0, 0 }, .to = .{ 90, 40, -70 }, .radius = 40 }});
    try other.paint(&.{ .colors = halves });
    var one: Model = try .create(gpa, .u16, 4);
    defer one.deinit();
    for ([_]u32{ 1, 3, 8 }) |count| {
        var model: Model = try .create(gpa, .u16, 4);
        defer model.deinit();
        model.jobs = @import("jobs.zig").threads(count);
        const placement: Placement = .{ .scale = 1.2, .rotation = .{ 0, 0.6, 0, 0.8 }, .move = .{ 10, 20.5, 30 } };
        try model.combine(&other, &.{}, .@"union", 0);
        try model.combine(&other, &placement, .subtract, 0);
        try model.combineShape(&.box(.{ 30, 20, -20 }, .{ 60, 70, 30 }, 5), .{ 1, 2, 3, 255 }, .intersect, 0);
        try model.paint(&.{ .colors = halves });
        for ([_]f32{ 2.5, -10 }) |amount| try model.offset(amount);
        try checkModel(&model);
        if (count == 1) std.mem.swap(Model, &one, &model) else try expectSameBytes(&one, &model);
    }
}

/// A box with a flat top and a ball at that top, to test the round seam between them.
/// All lengths are in voxels.
const Sunk = struct {
    op: Op,
    blend: f32,
    /// How far the middle of the ball is above the top of the box.
    height: f32,
    radius: f32 = 14,
    what: What = .shape,

    /// What the ball is: one of our own shapes, a model, or a shape of a caller.
    /// `short` and `low` are shapes of a caller, with distances that are right only
    /// near the surface. Further away, those of `short` stop at 4 voxels, and those
    /// of `low` are too close to zero.
    const What = enum { shape, model, short, low };

    /// The top of the box, along y.
    const TOP = 4100.3;

    fn ball(self: Sunk) Shape {
        return .sphere(.{ 0.4, TOP + self.height, -4096.2 }, self.radius);
    }

    /// Returns the box. Its other sides are too far from the ball to matter.
    fn box(self: Sunk) Shape {
        const half = self.radius + self.blend + 8;
        const depth = @max(self.radius - self.height, self.blend + 8);
        return .box(.{ 0.4, TOP - depth, -4096.2 }, .{ half + 8, depth, half + 8 }, 0);
    }

    /// Returns a model that has only the box.
    fn model(self: Sunk, jobs: Jobs) !Model {
        var own: Model = try .create(testing.allocator, .f32, 3);
        errdefer own.deinit();
        try own.combineShape(&self.box(), .{ 255, 0, 0, 255 }, .@"union", 0);
        own.jobs = jobs;
        return own;
    }

    /// Combines a model of the box with the ball.
    fn join(self: Sunk, own: *Model) !void {
        var shape = self.ball();
        switch (self.what) {
            .shape => {},
            .model => {
                var other: Model = try .create(testing.allocator, .u16, 3);
                defer other.deinit();
                try other.combineShape(&shape, @splat(0), .@"union", 0);
                return own.combine(&other, &.{}, self.op, self.blend);
            },
            .short => shape.distances = shortDistance,
            .low => shape.distances = lowDistance,
        }
        try own.combineShape(&shape, @splat(0), self.op, self.blend);
    }

    fn shortDistance(shape: *const Shape, origin: *const [3]f32, step: f32, out: *Block) callconv(.c) i32 {
        const result = solids.capsuleDistance(shape, origin, step, out);
        for (out) |*v| v.* = std.math.clamp(v.*, -4, 4);
        return result;
    }

    fn lowDistance(shape: *const Shape, origin: *const [3]f32, step: f32, out: *Block) callconv(.c) i32 {
        const result = solids.capsuleDistance(shape, origin, step, out);
        for (out) |*v| v.* = std.math.clamp(v.*, v.* / 2 - 1.5, v.* / 2 + 1.5);
        return result;
    }

    const Distances = struct {
        /// How far a point is from the top of the box and from the ball. Both are
        /// negative inside what is joined. As in blend.zig, a subtraction joins the
        /// ball with the outside of the box, and an intersection joins the outsides
        /// of both.
        box: f32,
        ball: f32,
        /// The two distances joined to one value, which is zero on the arc, and the
        /// length of the gradient of that value.
        round: f32,
        steepness: f32,
    };

    /// Works out the exact distances at a point.
    fn distances(self: Sunk, at: [3]f32) Distances {
        const center = self.ball().args[0..3];
        const away = [3]f32{ at[0] - center[0], at[1] - center[1], at[2] - center[2] };
        const length = @sqrt(away[0] * away[0] + away[1] * away[1] + away[2] * away[2]);
        const sign: [2]f32 = .{ if (self.op == .@"union") 1 else -1, if (self.op == .intersect) -1 else 1 };
        const a = sign[0] * (at[1] - TOP);
        const b = sign[1] * (length - self.radius);
        const p = @max(self.blend - a, 0);
        const q = @max(self.blend - b, 0);
        const round = @max(self.blend, @min(a, b)) - @sqrt(p * p + q * q);
        const steepness = if (p * q > 0) @sqrt(1 + 2 * sign[0] * sign[1] * away[1] / length * p * q / (p * p + q * q)) else 1;
        return .{ .box = a, .ball = b, .round = round, .steepness = steepness };
    }

    const Off = struct {
        /// The furthest that the surface is from where it should be.
        most: f32,
        /// The largest difference between the errors of two voxels next to each
        /// other. Even a small one shows when the surface is lit.
        step: f32,
        /// How many places of the surface were measured.
        count: usize,
    };

    /// Measures how far the surface of a joined model is from the exact one.
    fn offFromArc(self: Sunk, own: *const Model) Off {
        var accessor: picovdb.Accessor = .init(&own.file, own.grid());
        const sign: f32 = if (self.op == .@"union") 1 else -1;
        var off: Off = .{ .most = 0, .step = 0, .count = 0 };
        var voxels = self.walk();
        while (voxels.next()) |ijk| {
            const value = accessor.getValue(ijk);
            if (@abs(value) >= 1) continue;
            const at = solids.floatsOf(ijk, 0);
            const here = self.distances(at);
            for (0..3) |axis| {
                var next = ijk;
                next[axis] += 1;
                const other = accessor.getValue(next);
                if ((value < 0) == (other < 0)) continue;
                const there = self.distances(solids.floatsOf(next, 0));
                off.step = @max(off.step, @abs(sign * (value - other) - here.round / here.steepness + there.round / there.steepness));
                var between = at;
                between[axis] += value / (value - other);
                const surface = self.distances(between);
                off.most = @max(off.most, @abs(surface.round) / surface.steepness);
                off.count += 1;
            }
        }
        return off;
    }

    /// Returns the voxels around the ball, up to a little past the end of the blend.
    fn walk(self: Sunk) Walk {
        const reach = self.radius + self.blend + 4;
        var low: [3]i32 = undefined;
        var high: [3]i32 = undefined;
        for (&low, &high, self.ball().args[0..3]) |*from, *to, v| {
            from.* = floorOf(v - reach);
            to.* = floorOf(v + reach);
        }
        return .init(low, high, null, 0, 1);
    }
};

test "a round seam is an arc between both surfaces at any angle" {
    for ([_]Sunk{
        // The surfaces meet at a right angle.
        .{ .op = .@"union", .blend = 4, .height = 0 },
        .{ .op = .@"union", .blend = 10, .height = 0 },
        .{ .op = .@"union", .blend = 16, .height = 0 },
        .{ .op = .@"union", .blend = 32, .height = 0, .radius = 9 },
        .{ .op = .subtract, .blend = 4, .height = 0 },
        .{ .op = .subtract, .blend = 10, .height = 0 },
        .{ .op = .subtract, .blend = 16, .height = 0 },
        .{ .op = .subtract, .blend = 32, .height = 0, .radius = 9 },
        .{ .op = .intersect, .blend = 4, .height = 0 },
        .{ .op = .intersect, .blend = 10, .height = 0, .radius = 20 },
        // Only a little of the ball is above the top, or only a little is below it.
        .{ .op = .@"union", .blend = 4, .height = -11 },
        .{ .op = .@"union", .blend = 16, .height = -11 },
        .{ .op = .@"union", .blend = 32, .height = -11 },
        .{ .op = .@"union", .blend = 4, .height = 11 },
        .{ .op = .@"union", .blend = 16, .height = 11 },
        .{ .op = .@"union", .blend = 32, .height = 22, .radius = 24 },
        .{ .op = .subtract, .blend = 4, .height = 11 },
        .{ .op = .subtract, .blend = 16, .height = 11 },
        .{ .op = .subtract, .blend = 4, .height = -11 },
        .{ .op = .subtract, .blend = 16, .height = -11 },
    }) |case| {
        var model = try case.model(.{});
        defer model.deinit();
        try case.join(&model);
        try checkModel(&model);
        const off = case.offFromArc(&model);
        errdefer std.debug.print("{}: {}\n", .{ case, off });
        try testing.expect(off.count > 500 and off.most < 0.1);
    }
}

test "a round seam between models is as smooth as one between shapes" {
    // A grid has distances only in its band. Further out, each voxel searches for
    // the nearest point of the surface, and may find one a little beside it.
    for ([_]Sunk{
        .{ .what = .model, .op = .@"union", .blend = 4, .height = 0 },
        .{ .what = .model, .op = .@"union", .blend = 12, .height = 11 },
        .{ .what = .model, .op = .subtract, .blend = 12, .height = 0 },
        .{ .what = .model, .op = .intersect, .blend = 12, .height = 0, .radius = 20 },
        // These blends are so large that the search goes through other regions.
        .{ .what = .model, .op = .@"union", .blend = 40, .height = 11 },
        .{ .what = .model, .op = .subtract, .blend = 40, .height = 0 },
        .{ .what = .model, .op = .@"union", .blend = 64, .height = 0, .radius = 9 },
    }) |case| {
        var model = try case.model(.{});
        defer model.deinit();
        try case.join(&model);
        try checkModel(&model);
        const off = case.offFromArc(&model);
        errdefer std.debug.print("{}: {}\n", .{ case, off });
        try testing.expect(off.count > 500 and off.most < 0.03 and off.step < 0.01);
    }
}

test "a round seam around a model matches the one around the same shape" {
    const c = [3]f32{ 4096.3, 0.2, -4095.6 };
    const floor: Shape = .box(.{ c[0], c[1] - 30, c[2] }, .{ 50, 30, 50 }, 0);
    const post: Shape = .box(.{ c[0], c[1] + 10, c[2] }, .{ 14, 30, 11 }, 0);
    for (std.enums.values(Op)[0..2]) |op| {
        var models: [2]Model = undefined;
        for (&models) |*model| model.* = try .create(testing.allocator, .f32, 3);
        defer for (&models) |*model| model.deinit();
        for (&models) |*model| try model.combineShape(&floor, @splat(0), .@"union", 0);
        var other: Model = try .create(testing.allocator, .f32, 3);
        defer other.deinit();
        try other.combineShape(&post, @splat(0), .@"union", 0);
        try models[0].combineShape(&post, @splat(0), op, 12);
        try models[1].combine(&other, &.{}, op, 12);
        var accessors: [2]picovdb.Accessor = undefined;
        for (&accessors, &models) |*accessor, *model| accessor.* = .init(&model.file, model.grid());
        var count: usize = 0;
        var off: f32 = 0;
        var walk: Walk = .init(.{ 4096 - 30, -30, -4096 - 30 }, .{ 4096 + 30, 30, -4096 + 30 }, null, 0, 1);
        while (walk.next()) |ijk| {
            const value = accessors[0].getValue(ijk);
            if (@abs(value) >= 1) continue;
            off = @max(off, @abs(value - accessors[1].getValue(ijk)));
            count += 1;
        }
        errdefer std.debug.print("{t}: off by {d}\n", .{ op, off });
        try testing.expect(count > 5000 and off < 0.1);
    }
}

test "a round seam goes around a sharp edge of a model" {
    // The intersection of two balls is a lens with a sharp edge. The distances near
    // the edge look as if the surface went on past it.
    const top = 0.3;
    const radius = 20;
    const aside = 19;
    const blend = 24;
    const c = [3]f32{ 0.4, top + 7, 0.2 };
    const axis = [3]f32{ 0.8, 0.6, 0 };
    var lens: Model = try .create(testing.allocator, .f32, 3);
    defer lens.deinit();
    try lens.combineShape(&.sphere(.{ c[0] - aside * axis[0], c[1] - aside * axis[1], c[2] }, radius), @splat(0), .@"union", 0);
    try lens.combineShape(&.sphere(.{ c[0] + aside * axis[0], c[1] + aside * axis[1], c[2] }, radius), @splat(0), .intersect, 0);
    var model: Model = try .create(testing.allocator, .f32, 3);
    defer model.deinit();
    try model.combineShape(&.box(.{ 0, top - 40, 0 }, .{ 70, 40, 70 }, 0), @splat(0), .@"union", 0);
    try model.combine(&lens, &.{}, .@"union", blend);
    var accessor: picovdb.Accessor = .init(&model.file, model.grid());
    const edge = @sqrt(@as(f32, radius * radius - aside * aside));
    var walk: Walk = .init(@splat(-40), @splat(40), null, 0, 1);
    while (walk.next()) |ijk| {
        const at = solids.floatsOf(ijk, 0);
        const away = [3]f32{ at[0] - c[0], at[1] - c[1], at[2] - c[2] };
        const along = @abs(away[0] * axis[0] + away[1] * axis[1]);
        const out = @sqrt(@max(away[0] * away[0] + away[1] * away[1] + away[2] * away[2] - along * along, 0));
        const is_past = (out - edge) * aside > along * edge;
        const distance = if (is_past) std.math.hypot(along, out - edge) else std.math.hypot(along + aside, out) - radius;
        const p = @max(blend - distance, 0);
        const q = @max(blend - (at[1] - top), 0);
        const round = @max(blend, @min(distance, at[1] - top)) - @sqrt(p * p + q * q);
        if (@abs(round) > 0.5) try testing.expectEqual(round < 0, accessor.getValue(ijk) < 0);
    }
}

test "a round seam doesn't depend on where it is in its leaves" {
    var models: [2]Model = undefined;
    for (&models) |*model| model.* = try .create(testing.allocator, .f32, 3);
    defer for (&models) |*model| model.deinit();
    const places = [2][3]i32{ .{ 0, 0, 0 }, .{ 67, 5, -58 } };
    for (&models, places) |*model, place| {
        const c = solids.floatsOf(place, 0);
        try model.combineShape(&.box(.{ c[0], c[1] - 10, c[2] }, .{ 50, 10, 50 }, 0), @splat(0), .@"union", 0);
        var post: Model = try .create(testing.allocator, .f32, 3);
        defer post.deinit();
        try post.combineShape(&.cylinder(.{ c[0] + 0.5, c[1] - 5, c[2] + 0.25 }, .{ c[0] + 0.5, c[1] + 40, c[2] + 0.25 }, 12), @splat(0), .@"union", 0);
        try model.combine(&post, &.{}, .subtract, 9);
    }
    var accessors: [2]picovdb.Accessor = undefined;
    for (&accessors, &models) |*accessor, *model| accessor.* = .init(&model.file, model.grid());
    var walk: Walk = .init(.{ -30, -20, -30 }, .{ 30, 5, 30 }, null, 0, 1);
    while (walk.next()) |ijk| {
        var values: [2]f32 = undefined;
        for (&values, &accessors, places) |*value, *accessor, place| value.* = accessor.getValue(.{ ijk[0] + place[0], ijk[1] + place[1], ijk[2] + place[2] });
        if (@abs(values[0]) < 1) try testing.expectApproxEqAbs(values[0], values[1], 0.1);
    }
}

test "a round seam needs exact distances of a shape only near its surface" {
    for ([_]Sunk.What{ .short, .low }) |what| for (std.enums.values(Op)[0..2]) |op| {
        const case: Sunk = .{ .what = what, .op = op, .blend = 12, .height = 0 };
        var model = try case.model(.{});
        defer model.deinit();
        try case.join(&model);
        try checkModel(&model);
        const off = case.offFromArc(&model);
        errdefer std.debug.print("{}: {}\n", .{ case, off });
        try testing.expect(off.count > 500 and off.most < 0.03);
    };
}

test "a round seam goes into a region that neither solid is near to" {
    // A floor and a wall end `gap` voxels before the regions that start at
    // x = y = 4096. Their seam fills the corner between them, and reaches into these
    // regions. With a gap of 12, the solids don't reach the leaves next to these
    // regions either.
    for ([_]bool{ false, true }) |is_model| for ([_][2]f32{ .{ 5, 20 }, .{ 12, 40 } }) |case| {
        const gap, const blend = case;
        const floor: Shape = .box(.{ 4096, 4096 - gap - 30, -4096 }, .{ 60, 30, 40 }, 0);
        const wall: Shape = .box(.{ 4096 - gap - 30, 4096, -4096 }, .{ 30, 60, 40 }, 0);
        var model: Model = try .create(testing.allocator, .f32, 3);
        defer model.deinit();
        try model.combineShape(&floor, @splat(0), .@"union", 0);
        if (is_model) {
            var other: Model = try .create(testing.allocator, .f32, 3);
            defer other.deinit();
            try other.combineShape(&wall, @splat(0), .@"union", 0);
            try model.combine(&other, &.{}, .@"union", blend);
        } else try model.combineShape(&wall, @splat(0), .@"union", blend);
        try checkModel(&model);
        var accessor: picovdb.Accessor = .init(&model.file, model.grid());
        var count: usize = 0;
        // The center of the arc is `blend` voxels from both surfaces.
        const from: i32 = @intFromFloat(gap);
        const to: i32 = @intFromFloat(blend - gap);
        var walk: Walk = .init(.{ 4096 - from, 4096 - from, -4096 - 8 }, .{ 4096 + to, 4096 + to, -4096 + 8 }, null, 0, 1);
        while (walk.next()) |ijk| {
            const away = [2]f32{ @floatFromInt(4096 + to - ijk[0]), @floatFromInt(4096 + to - ijk[1]) };
            const value = accessor.getValue(ijk);
            if (@abs(value) < 1 and @min(away[0], away[1]) > 1) {
                try testing.expectApproxEqAbs(std.math.hypot(away[0], away[1]) - blend, -value, 0.02);
                count += 1;
            }
        }
        try testing.expect(count > 500);
    };
}

test "a round seam ignores the small distances that a removed solid leaves" {
    // This adds a ball and cuts all of it off again. That leaves small distances
    // where the ball was, right above the seam.
    const case: Sunk = .{ .op = .@"union", .blend = 16, .height = 0 };
    var models: [2]Model = undefined;
    for (&models) |*model| model.* = try case.model(.{});
    defer for (&models) |*model| model.deinit();
    const gone = [3]f32{ case.radius + 14, Sunk.TOP + 14, -4096.2 };
    try models[1].combineShape(&.sphere(gone, 6), @splat(0), .@"union", 0);
    try models[1].combineShape(&.sphere(gone, 6.4), @splat(0), .subtract, 0);
    var accessors: [2]picovdb.Accessor = undefined;
    for (&accessors, &models) |*accessor, *model| accessor.* = .init(&model.file, model.grid());
    var left: usize = 0;
    var walk = case.walk();
    while (walk.next()) |ijk| {
        const value = accessors[1].getValue(ijk);
        left += @intFromBool(value > 0 and value < 0.5 and accessors[0].getValue(ijk) == 3);
    }
    try testing.expect(left > 50);
    for (&models) |*model| try case.join(model);
    for (&accessors, &models) |*accessor, *model| accessor.* = .init(&model.file, model.grid());
    walk = case.walk();
    while (walk.next()) |ijk| {
        const value = accessors[0].getValue(ijk);
        if (value < 1) try testing.expectApproxEqAbs(value, accessors[1].getValue(ijk), 0.01);
    }
}

test "a round seam changes nothing further away than the blend" {
    for (std.enums.values(Op)) |op| {
        const case: Sunk = .{ .op = op, .blend = 7, .height = 3 };
        var first = try case.model(.{});
        defer first.deinit();
        // The copies have their leaves and values at the same places in the arrays.
        var before = try first.copy();
        defer before.deinit();
        var plain = try first.copy();
        defer plain.deinit();
        try plain.combineShape(&case.ball(), .{ 0, 0, 255, 255 }, op, 0);
        var round = try first.copy();
        defer round.deinit();
        try round.combineShape(&case.ball(), .{ 0, 0, 255, 255 }, op, case.blend);

        var a: picovdb.Accessor = .init(&plain.file, plain.grid());
        var b: picovdb.Accessor = .init(&round.file, round.grid());
        var changed: usize = 0;
        var filled: usize = 0;
        var walk: Walk = .init(before.grid().bounds_min, before.grid().bounds_max, null, 0, 1);
        while (walk.next()) |ijk| {
            const value = a.getValue(ijk);
            const new = b.getValue(ijk);
            const at = case.distances(solids.floatsOf(ijk, 0));
            if (@max(at.box, at.ball) > case.blend + 0.1) {
                try testing.expectEqual(value, new);
                const from = a.surfaceIndex();
                const to = b.surfaceIndex();
                // The cell of a voxel can have new surface in it even if the voxel
                // keeps its value.
                if (@max(at.box, at.ball) < case.blend + 2) continue;
                try testing.expectEqual(from == null, to == null);
                if (from) |index| try testing.expectEqual(plain.file.colorsOf(plain.grid(), index, 1)[0], round.file.colorsOf(round.grid(), to.?, 1)[0]);
                continue;
            }
            if (value == new) continue;
            changed += 1;
            // The blend only adds to what is joined, and only between the two
            // surfaces.
            const sign: f32 = if (op == .@"union") 1 else -1;
            if ((value < 0) == (new < 0)) continue;
            try testing.expect(sign * new < 0 and at.box + at.ball < case.blend + 0.1);
            filled += 1;
        }
        try testing.expect(changed > 1000 and filled > 300);

        // The records of leaves further away stay the same, so their values are
        // still in the same place.
        var kept: usize = 0;
        if (op != .intersect) for (before.file.lowers.items[0..before.lower_count]) |*lower| {
            const region = before.originOf(lower);
            for (0..4096) |slot| {
                const origin = picovdb.slotOrigin(region, @intCast(slot), 3, 4);
                const own = before.leafAt(origin).node() orelse continue;
                if (case.distances(solids.floatsOf(origin, 3.5)).ball < case.blend + 3 + LEAF_RADIUS) continue;
                const now = round.leafAt(origin).node().?;
                try testing.expectEqual(before.file.leaves.items[own], round.file.leaves.items[now]);
                kept += 1;
            }
        };
        try testing.expect(kept > 50 or op == .intersect);
        try testing.expect(try round.undo());
        try expectSameValues(&before, &round);
    }
}

/// Checks that two models have the same bounds, voxels, and colors. These can be at
/// different places in the arrays.
fn expectSameValues(a: *const Model, b: *const Model) !void {
    try testing.expectEqual(a.grid().bounds_min, b.grid().bounds_min);
    try testing.expectEqual(a.grid().bounds_max, b.grid().bounds_max);
    var one: picovdb.Accessor = .init(&a.file, a.grid());
    var two: picovdb.Accessor = .init(&b.file, b.grid());
    var walk: Walk = .init(a.grid().bounds_min, a.grid().bounds_max, null, 0, 1);
    while (walk.next()) |ijk| {
        try testing.expectEqual(one.getValue(ijk), two.getValue(ijk));
        const first = one.surfaceIndex();
        const second = two.surfaceIndex();
        try testing.expectEqual(first == null, second == null);
        if (first) |index| if (a.grid().colors != NONE) try testing.expectEqual(a.file.colorsOf(a.grid(), index, 1)[0], b.file.colorsOf(b.grid(), second.?, 1)[0]);
    }
}

test "solids that are further apart than the blend stay as they are" {
    const gpa = testing.allocator;
    const case: Sunk = .{ .op = .@"union", .blend = 9, .height = 14 + 9.1 };
    for (std.enums.values(Op)) |op| for ([_]bool{ false, true }) |is_model| {
        var plain = try case.model(.{});
        defer plain.deinit();
        // For a subtraction and an intersection the ball is inside the box, and
        // further from its top than the blend.
        var other = case.ball();
        if (op != .@"union") other = .sphere(.{ 0.4, Sunk.TOP - 9.1 - 5, -4096.2 }, 5);
        var round = try plain.copy();
        defer round.deinit();
        for ([_]*Model{ &plain, &round }, [_]f32{ 0, case.blend }) |model, blend| {
            if (is_model) {
                var solid: Model = try .create(gpa, .f32, 3);
                defer solid.deinit();
                try solid.combineShape(&other, .{ 0, 0, 255, 255 }, .@"union", 0);
                try model.combine(&solid, &.{}, op, blend);
            } else try model.combineShape(&other, .{ 0, 0, 255, 255 }, op, blend);
        }
        try expectSameValues(&plain, &round);
    };
    // A ball inside a slightly larger one. Their surfaces are further apart than the
    // blend everywhere.
    var outer: Model = try .create(gpa, .f32, 3);
    defer outer.deinit();
    try outer.combineShape(&.sphere(.{ 0.311, 0.264, 0.53 }, 8.402), @splat(0), .@"union", 0);
    var inner: Model = try .create(gpa, .f32, 3);
    defer inner.deinit();
    try inner.combineShape(&.sphere(.{ 0.312, 0.276, 0.545 }, 8.083), @splat(0), .@"union", 0);
    var both: [2]Model = undefined;
    for (&both) |*model| model.* = try outer.copy();
    defer for (&both) |*model| model.deinit();
    for (&both, [2]f32{ 0, 0.295 }) |*model, blend| try model.combine(&inner, &.{}, .@"union", blend);
    try expectSameValues(&both[0], &both[1]);
    // An intersection with a ball that is outside of the box leaves nothing.
    var none = try case.model(.{});
    defer none.deinit();
    try none.combineShape(&case.ball(), @splat(0), .intersect, case.blend);
    try testing.expectEqual(0, none.leaves.used());
    // A union with an empty model has no seam.
    var alone: [2]Model = undefined;
    for (&alone, [2]f32{ 0, 20 }) |*model, blend| {
        model.* = try .create(gpa, .u16, 3);
        try model.combineShape(&case.ball(), @splat(0), .@"union", blend);
    }
    defer for (&alone) |*model| model.deinit();
    try expectSameBytes(&alone[0], &alone[1]);
}

test "a round seam has the same bytes however many jobs share it" {
    const gpa = testing.allocator;
    var other: Model = try .create(gpa, .u16, 3);
    defer other.deinit();
    try any_brush.stroke(&other, .{ .kind = .add }, &.{.{ .from = .{ 0, 0, 0 }, .to = .{ 50, 20, -30 }, .radius = 20 }});
    try other.paint(&.{ .colors = halves });
    var one: Model = try .create(gpa, .u16, 4);
    defer one.deinit();
    for ([_]u32{ 1, 3, 8 }) |count| {
        var model: Model = try .create(gpa, .u16, 4);
        defer model.deinit();
        model.jobs = @import("jobs.zig").threads(count);
        const placement: Placement = .{ .scale = 1.2, .rotation = .{ 0, 0.6, 0, 0.8 }, .move = .{ 10, 20.5, 30 } };
        try model.combine(&other, &.{}, .@"union", 3);
        try model.combine(&other, &placement, .@"union", 12);
        try model.combineShape(&.box(.{ 30, 20, -20 }, .{ 9, 90, 9 }, 2), .{ 1, 2, 3, 255 }, .subtract, 5);
        try model.combineShape(&.sphere(.{ 30, 20, 0 }, 50), .{ 1, 2, 3, 255 }, .intersect, 8);
        try checkModel(&model);
        if (count == 1) std.mem.swap(Model, &one, &model) else try expectSameBytes(&one, &model);
    }
}

test "a round seam ignores the walls that joins leave inside a model" {
    // The box of the second model is joined from two parts. That leaves distances
    // near zero inside, where the parts touch.
    const case: Sunk = .{ .op = .subtract, .blend = 10, .height = 2 };
    const box = case.box();
    var models: [2]Model = undefined;
    models[0] = try case.model(.{});
    models[1] = try .create(testing.allocator, .f32, 3);
    defer for (&models) |*model| model.deinit();
    for ([2][2]f32{ .{ box.min[0], 0.15 }, .{ 0.15, box.max[0] } }) |ends| {
        const middle = [3]f32{ (ends[0] + ends[1]) / 2, box.args[1], box.args[2] };
        try models[1].combineShape(&.box(middle, .{ (ends[1] - ends[0]) / 2, box.args[4], box.args[5] }, 0), .{ 255, 0, 0, 255 }, .@"union", 0);
    }
    for (&models) |*model| try model.combineShape(&case.ball(), @splat(0), .subtract, case.blend);
    var one: picovdb.Accessor = .init(&models[0].file, models[0].grid());
    var two: picovdb.Accessor = .init(&models[1].file, models[1].grid());
    var count: usize = 0;
    var walk = case.walk();
    while (walk.next()) |ijk| {
        const value = one.getValue(ijk);
        const at = case.distances(solids.floatsOf(ijk, 0));
        // Only the arc counts. The flat top is a little off where the two parts
        // touch.
        if (@abs(value) >= 1 or at.box < 1.5 or at.ball < 1.5) continue;
        try testing.expectApproxEqAbs(value, two.getValue(ijk), 0.15);
        count += 1;
    }
    try testing.expect(count > 500);
}

test "on a round seam a voxel has the paint and channels of the nearer surface" {
    const colors = [2]picovdb.Color{ .{ 255, 0, 0, 255 }, .{ 0, 0, 255, 255 } };
    for (std.enums.values(Op)) |op| for ([_]bool{ false, true }) |is_model| {
        const case: Sunk = .{ .op = op, .blend = 12, .height = 0, .radius = 20 };
        var model = try case.model(.{});
        defer model.deinit();
        if (is_model) {
            var other: Model = try .create(testing.allocator, .u16, 3);
            defer other.deinit();
            try other.combineShape(&.sphere(@splat(0), case.radius), colors[1], .@"union", 0);
            // Neither model has zeros in its channels, so a voxel that got no data
            // would show.
            for ([_]*Model{ &model, &other }, 1..) |own, byte| try fillChannels(own, @intCast(byte));
            try model.combine(&other, &.{ .rotation = .{ 0, 0.6, 0, 0.8 }, .move = case.ball().args[0..3].* }, op, case.blend);
        } else try model.combineShape(&case.ball(), colors[1], op, case.blend);
        try checkModel(&model);
        var accessor: picovdb.Accessor = .init(&model.file, model.grid());
        for (std.enums.values(picovdb.Voxels)) |on| {
            if (on == .active and !is_model) continue;
            var counts: [2]usize = @splat(0);
            var walk = case.walk();
            while (walk.next()) |ijk| {
                const index = solids.dataAt(&accessor, ijk, on) orelse continue;
                const at = case.distances(solids.floatsOf(ijk, if (on == .surface) 0.5 else 0));
                if (@max(@abs(at.box), @abs(at.ball)) > case.blend or @abs(@abs(at.box) - @abs(at.ball)) < 2) continue;
                const nearer: u8 = @intFromBool(@abs(at.ball) < @abs(at.box));
                if (on == .surface) try testing.expectEqual(colors[nearer], model.file.colorsOf(model.grid(), index, 1)[0]);
                for (model.file.channels.items) |*own| if (own.on == on) {
                    for (own.run(index, 1)) |byte| try testing.expectEqual(nearer + 1, byte);
                };
                counts[nearer] += 1;
            }
            try testing.expect(counts[0] > 300 and counts[1] > 300);
        }
    };
}

test "the surface keeps its paint where a round seam ends" {
    // The top of the floor is exactly on voxels. The arcs around the post end close to
    // the side of a leaf, and lift the surface into the last cells of that leaf.
    const red: [4]u8 = .{ 255, 0, 0, 255 };
    const blue: [4]u8 = .{ 0, 0, 255, 255 };
    const post: Shape = .box(.{ 0, 0, 0 }, .{ 25, 40, 25 }, 0);
    for ([_]bool{ false, true }) |is_model| {
        var model: Model = try .create(testing.allocator, .u16, 3);
        defer model.deinit();
        try model.combineShape(&.box(.{ 0, -40, 0 }, .{ 60, 30, 60 }, 0), red, .@"union", 0);
        if (is_model) {
            var other: Model = try .create(testing.allocator, .u16, 3);
            defer other.deinit();
            try other.combineShape(&post, blue, .@"union", 0);
            try model.combine(&other, &.{}, .@"union", 8);
        } else try model.combineShape(&post, blue, .@"union", 8);
        try checkModel(&model);
        var accessor: picovdb.Accessor = .init(&model.file, model.grid());
        var count: usize = 0;
        var walk: Walk = .init(.{ -59, -12, -59 }, .{ 58, -9, 58 }, null, 0, 1);
        while (walk.next()) |ijk| {
            const index = solids.dataAt(&accessor, ijk, .surface) orelse continue;
            const away = @max(@abs(ijk[0]), @abs(ijk[2]));
            if (away < 30) continue;
            try testing.expectEqual(red, model.file.colorsOf(model.grid(), index, 1)[0]);
            count += 1;
        }
        try testing.expect(count > 5000);
    }
}

test "a voxel of the surface has the paint of the other solid where that is nearer" {
    // The first voxels next to the post are 0.9 voxels below the top of the floor and
    // 0.6 voxels from the post.
    const colors = [2]picovdb.Color{ .{ 255, 0, 0, 255 }, .{ 0, 0, 255, 255 } };
    const post: Shape = .box(.{ 0, 0, 0 }, .{ 25.4, 40, 25.4 }, 0);
    for ([_]bool{ false, true }) |is_model| {
        var model: Model = try .create(testing.allocator, .f32, 3);
        defer model.deinit();
        try model.combineShape(&.box(.{ 0, -39.1, 0 }, .{ 60, 30, 60 }, 0), colors[0], .@"union", 0);
        if (is_model) {
            var other: Model = try .create(testing.allocator, .f32, 3);
            defer other.deinit();
            try other.combineShape(&post, colors[1], .@"union", 0);
            try model.combine(&other, &.{}, .@"union", 2);
        } else try model.combineShape(&post, colors[1], .@"union", 2);
        var accessor: picovdb.Accessor = .init(&model.file, model.grid());
        var z: i32 = -20;
        while (z < 20) : (z += 1) for ([_]i32{ 26, 27 }, [_]picovdb.Color{ colors[1], colors[0] }) |x, own| {
            const index = solids.dataAt(&accessor, .{ x, -10, z }, .surface).?;
            try testing.expectEqual(own, model.file.colorsOf(model.grid(), index, 1)[0]);
        };
    }
}

test "a voxel keeps its paint where both surfaces are the same" {
    const way = [3]f32{ 0.8, 0.36, 0.48 };
    var ends: [4][3]f32 = undefined;
    for (&ends, [4]f32{ -60, 20, -20, 60 }) |*to, at| to.* = .{ at * way[0] + 0.3, at * way[1] + 0.2, at * way[2] + 0.1 };
    const own: [4]u8 = .{ 255, 0, 0, 255 };
    // Two bars overlap along the same line, so their surfaces are the same in the
    // middle.
    const bars = [2]Shape{ .capsule(ends[0], ends[1], 15), .capsule(ends[2], ends[3], 15) };
    for ([_]Format{ .f32, .u16, .u8 }) |format| for ([_]f32{ 1, 6 }) |blend| for ([_]bool{ false, true }) |is_model| {
        var model: Model = try .create(testing.allocator, format, 3);
        defer model.deinit();
        try model.combineShape(&bars[0], own, .@"union", 0);
        if (is_model) {
            var other: Model = try .create(testing.allocator, format, 3);
            defer other.deinit();
            try other.combineShape(&bars[1], .{ 0, 0, 255, 255 }, .@"union", 0);
            try model.combine(&other, &.{}, .@"union", blend);
        } else try model.combineShape(&bars[1], .{ 0, 0, 255, 255 }, .@"union", blend);
        var accessor: picovdb.Accessor = .init(&model.file, model.grid());
        var counts: [2]usize = @splat(0);
        // Only the middle, away from the round ends of the bars.
        var walk: Walk = .init(.{ -6, -40, -40 }, .{ 6, 40, 40 }, null, 0, 1);
        while (walk.next()) |ijk| {
            const index = solids.dataAt(&accessor, ijk, .surface) orelse continue;
            counts[@intFromBool(std.mem.eql(u8, &own, &model.file.colorsOf(model.grid(), index, 1)[0]))] += 1;
        }
        errdefer std.debug.print("{t} {d} {}: {any}\n", .{ format, blend, is_model, counts });
        // Leaves that aren't near the arc are joined as without a blend. There,
        // rounding decides which of two equal distances is less.
        try testing.expect(counts[1] > 2000 and counts[0] * 200 < counts[1]);
    };
}

/// Replaces a model with one that also has the channels of `addChannels`, with this
/// byte everywhere. It goes through a file, as `Model.channel` can't add channels of
/// voxels with a value.
fn fillChannels(model: *Model, byte: u8) !void {
    const gpa = testing.allocator;
    var file: picovdb.File = .{};
    defer file.deinit(gpa);
    try model.save(gpa, &file, "");
    try addChannels(&file);
    for (file.channels.items) |*own| @memset(own.data.items, byte);
    const filled: Model = try .open(gpa, &file, 0, null);
    model.deinit();
    model.* = filled;
}

/// Checks that two models have the same bounds, and that their files are the same.
fn expectSameModel(a: *const Model, b: *const Model) !void {
    var files: [2]picovdb.File = @splat(.{});
    defer for (&files) |*file| file.deinit(testing.allocator);
    for (&files, [_]*const Model{ a, b }) |*file, model| try model.save(testing.allocator, file, "");
    try @import("file.zig").expectSameFile(&files[0], &files[1]);
    try testing.expectEqual(a.grid().bounds_min, b.grid().bounds_min);
    try testing.expectEqual(a.grid().bounds_max, b.grid().bounds_max);
}

/// Returns a box at the corner of eight upper nodes, and a bar around the origin to
/// combine it with. Both have two channels.
fn boxAndBar(jobs: Jobs) ![2]Model {
    var box: Model = try .create(testing.allocator, .u16, 3);
    errdefer box.deinit();
    var bar: Model = try .create(testing.allocator, .u16, 3);
    errdefer bar.deinit();
    for ([_]*Model{ &box, &bar }, [_]u8{ 1, 2 }) |model, byte| {
        _ = try model.channel("rough", .u8, 2, &.{ byte, 7 });
        _ = try model.channel("heat", .u8, 1, &.{byte});
        model.jobs = jobs;
    }
    try box.combineShape(&.box(.{ 4090, -20, -4093 }, .{ 26, 22, 24 }, 3), .{ 255, 0, 0, 255 }, .@"union", 0);
    try bar.combineShape(&.capsule(.{ 0, -15, 0 }, .{ 0, 18, 4 }, 9), .{ 0, 0, 255, 255 }, .@"union", 0);
    return .{ box, bar };
}

test "reblend gives the same model as combine with that blend" {
    const threads = @import("jobs.zig").threads;
    const placements = [_]Placement{
        .{ .move = .{ 4095, 6, -4098 } },
        .{ .scale = 1.3, .rotation = .{ 0, 0.6, 0, 0.8 }, .move = .{ 4095.4, 6.2, -4098.1 } },
        .{ .scale = 0.4, .rotation = .{ 0.6, 0, 0, 0.8 }, .move = .{ 4100, 1, -4090 } },
    };
    for (std.enums.values(Op), placements, [_]u32{ 1, 3, 2 }) |op, placement, count| {
        const before, var other = try boxAndBar(threads(count));
        var box = before;
        defer box.deinit();
        defer other.deinit();
        var model = try box.copy();
        defer model.deinit();
        var mirror: Mirror = .{};
        defer mirror.deinit();
        try model.combine(&other, &placement, op, 6);
        const current = model.history().current;
        for ([_]f32{ 12, 12, 2.5, 0, 17, 0, 6 }, 0..) |blend, i| {
            errdefer std.debug.print("{t}, number {}\n", .{ op, i });
            // This also works on a step that was undone and redone.
            if (i % 3 == 1) {
                try testing.expect(try model.undo() and try model.redo());
            }
            try testing.expect(try model.reblend(&other, blend));
            try testing.expectEqual(current, model.history().current);
            try testing.expect(!model.in_stroke);
            try checkModel(&model);
            try mirror.follow(&model);
            var fresh = try box.copy();
            defer fresh.deinit();
            try fresh.combine(&other, &placement, op, blend);
            try expectSameModel(&fresh, &model);

            try testing.expect(try model.undo());
            try expectSameModel(&box, &model);
            try testing.expect(try model.redo());
            try expectSameModel(&fresh, &model);
            try checkModel(&model);
            try mirror.follow(&model);
            var old = try model.copyBeforeCombine();
            defer old.deinit();
            try expectSameModel(&box, &old);
            try testing.expectEqual(0, old.steps.items.len);
        }
        try checkModel(&model);
        try any_brush.stroke(&model, .{ .kind = .carve }, &.{.{ .from = .{ 4096, 0, -4096 }, .to = .{ 4096, 0, -4096 }, .radius = 6 }});
        try checkUsed(&model);
    }
}

test "reblend needs the last step to be a combine with the same model" {
    var box, var bar = try boxAndBar(.{});
    defer box.deinit();
    defer bar.deinit();
    const at: Placement = .{ .move = .{ 4095, 6, -4098 } };
    const dab: Dab = .{ .from = .{ 4117, 0, -4096 }, .to = .{ 4117, 0, -4096 }, .radius = 6 };
    try testing.expectError(error.NotCombined, box.reblend(&bar, 3));
    try testing.expectError(error.NotCombined, box.copyBeforeCombine());
    try box.combine(&bar, &at, .@"union", 2);
    for ([_]f32{ -1, std.math.nan(f32), blends.FURTHEST + 1 }) |blend| try testing.expectError(error.BadBlend, box.reblend(&bar, blend));
    var joined = try box.copy();
    defer joined.deinit();

    // A new blend drops the steps that were undone.
    try any_brush.stroke(&box, .{ .kind = .add }, &.{dab});
    try testing.expectError(error.NotCombined, box.reblend(&bar, 3));
    try testing.expect(try box.undo());
    try testing.expect(try box.reblend(&bar, 9));
    try testing.expect(!try box.redo());
    try checkModel(&box);
    try testing.expect(try box.reblend(&bar, 2));
    try expectSameModel(&joined, &box);
    try testing.expect(try box.undo());
    try testing.expectError(error.NotCombined, box.reblend(&bar, 3));

    // A ball that is all inside the box. A union with it changes the surface only
    // with a blend.
    var pearl: Model = try .create(testing.allocator, .u16, 3);
    defer pearl.deinit();
    try pearl.combineShape(&.sphere(@splat(0), 6), .{ 0, 0, 255, 255 }, .@"union", 0);
    try box.combine(&pearl, &.{ .move = .{ 4090, -5.5, -4093 } }, .subtract, 9);
    var cut = try box.copy();
    defer cut.deinit();
    const history = box.history();
    try testing.expect(try box.reblend(&pearl, 9));
    try expectSameModel(&cut, &box);
    try testing.expect(try box.undo());
    try box.combine(&pearl, &.{ .move = .{ 4090, -12, -4093 } }, .@"union", 14);
    try testing.expectEqual(history, box.history());
    var round = try box.copy();
    defer round.deinit();
    try testing.expect(!try box.reblend(&pearl, 0));
    try expectSameModel(&round, &box);
    try testing.expectEqual(history, box.history());
    try checkModel(&box);

    // A combine that changes nothing makes no step, so the last step is still that of
    // the bar. `reblend` also takes a copy of the bar, even with other paint, but not
    // once its shape has changed.
    try testing.expect(try box.undo());
    try box.combine(&bar, &at, .@"union", 2);
    try box.combine(&pearl, &.{ .move = .{ 4090, -12, -4093 } }, .@"union", 0);
    try testing.expectError(error.NotCombined, box.reblend(&pearl, 14));
    try expectSameModel(&joined, &box);
    var same = try bar.copy();
    defer same.deinit();
    try same.paint(&.one(&.{ 9, 9, 9, 255 }));
    try testing.expect(try box.reblend(&same, 9) and try box.reblend(&bar, 2));
    try expectSameModel(&joined, &box);
    try any_brush.stroke(&same, .{ .kind = .carve }, &.{.{ .from = @splat(0), .to = @splat(0), .radius = 9 }});
    try testing.expectError(error.NotCombined, box.reblend(&same, 9));
}

test "a reblend that fails changes nothing" {
    const gpa = testing.allocator;
    var box, var bar = try boxAndBar(.{});
    defer box.deinit();
    defer bar.deinit();
    try box.combine(&bar, &.{ .rotation = .{ 0, 0.6, 0, 0.8 }, .move = .{ 4095, 6, -4098 } }, .@"union", 5);
    var before = try box.copy();
    defer before.deinit();
    const used = [_]u32{ box.values.used(), box.surface.used(), box.leaves.used() };
    const history = box.history();
    var failures: usize = 0;
    var at: usize = 0;
    while (true) : (at += 3) {
        var failing: std.testing.FailingAllocator = .init(gpa, .{ .fail_index = at });
        box.gpa = failing.allocator();
        const result = box.reblend(&bar, 11);
        box.gpa = gpa;
        if (result) |is_there| {
            try testing.expect(is_there);
            break;
        } else |err| try testing.expectEqual(error.OutOfMemory, err);
        failures += 1;
        try testing.expectEqual(used, .{ box.values.used(), box.surface.used(), box.leaves.used() });
        try testing.expectEqual(history, box.history());
        if (failures % 8 == 0) try expectSameModel(&before, &box);
    }
    try testing.expect(failures > 20);
    try testing.expect(try box.reblend(&bar, 5));
    try expectSameModel(&before, &box);
    try checkModel(&box);
}

test "brushes work on a round seam, and undo removes it" {
    var before = try (Sunk{ .op = .@"union", .blend = 12, .height = 0 }).model(.{});
    defer before.deinit();
    for (std.enums.values(Op)[0..2]) |op| {
        const case: Sunk = .{ .op = op, .blend = 12, .height = 0 };
        var model = try before.copy();
        defer model.deinit();
        try model.combineShape(&case.ball(), @splat(0), op, case.blend);
        // Next to the surface the values are distances, so their slope is 1.
        var accessor: picovdb.Accessor = .init(&model.file, model.grid());
        var walk = case.walk();
        while (walk.next()) |ijk| {
            const value = accessor.getValue(ijk);
            const at = case.distances(solids.floatsOf(ijk, 0));
            if (@abs(value) >= 1.9 or @max(at.box, at.ball) > case.blend) continue;
            var slope: f32 = 0;
            for (0..3) |axis| {
                var next = ijk;
                next[axis] += 1;
                const above = accessor.getValue(next);
                next[axis] -= 2;
                const rise = (above - accessor.getValue(next)) / 2;
                slope += rise * rise;
            }
            try testing.expectApproxEqAbs(1, @sqrt(slope), 0.06);
            try testing.expectApproxEqAbs(at.round / at.steepness, if (op == .@"union") value else -value, 0.15);
        }
        // A smooth brush changes little on the seam.
        const seam = [3]f32{ 0.4 + case.radius + 0.29 * case.blend, Sunk.TOP + 0.29 * case.blend * @as(f32, if (op == .@"union") 1 else -1), -4096.2 };
        var smoothed = try model.copy();
        defer smoothed.deinit();
        try any_brush.stroke(&smoothed, .{ .kind = .smooth }, &.{.{ .from = seam, .to = seam, .radius = 9 }});
        smoothed.endStroke();
        try checkModel(&smoothed);
        var other: picovdb.Accessor = .init(&smoothed.file, smoothed.grid());
        walk = case.walk();
        while (walk.next()) |ijk| {
            const value = accessor.getValue(ijk);
            if (@abs(value) < 1) try testing.expectApproxEqAbs(value, other.getValue(ijk), 0.2);
        }
        try any_brush.stroke(&model, .{ .kind = .add, .color = .{ 1, 2, 3, 255 } }, &.{.{ .from = seam, .to = seam, .radius = 6 }});
        model.endStroke();
        try checkModel(&model);
        for (0..2) |_| try testing.expect(try model.undo());
        try expectSameValues(&before, &model);
    }
}

/// How far the values of a model are from those of a shape: the furthest of all,
/// and of those near its surface, and how many of these are off by more than 0.15.
fn offFrom(model: *const Model, shape: *const Shape) !struct { f32, f32, f32 } {
    var want: Model = try .create(testing.allocator, .f32, model.band());
    defer want.deinit();
    try want.combineShape(shape, @splat(0), .@"union", 0);
    var a: picovdb.Accessor = .init(&model.file, model.grid());
    var b: picovdb.Accessor = .init(&want.file, want.grid());
    var low = want.grid().bounds_min;
    var high = want.grid().bounds_max;
    for (&low, &high, model.grid().bounds_min, model.grid().bounds_max) |*from, *to, v, w| {
        from.* = @min(from.*, v) - 1;
        to.* = @max(to.*, w) + 1;
    }
    var worst: [2]f32 = @splat(0);
    var counts: [2]f32 = @splat(0);
    var walk: Walk = .init(low, high, null, 0, 1);
    while (walk.next()) |ijk| {
        const value = b.getValue(ijk);
        const off = @abs(a.getValue(ijk) - value);
        worst[0] = @max(worst[0], off);
        if (@abs(value) >= 1) continue;
        worst[1] = @max(worst[1], off);
        counts[@intFromBool(off > 0.15)] += 1;
    }
    return .{ worst[0], worst[1], counts[1] / @max(counts[0] + counts[1], 1) };
}

test "an offset gives the distances of a larger or a smaller shape" {
    const c: [3]f32 = .{ 4096.3, 1.2, -4097.1 };
    const end: [3]f32 = .{ 4116.9, 14.4, -4086.9 };
    const Kind = enum { ball, capsule, box };
    const Case = struct { format: Format = .f32, kind: Kind = .ball, size: f32 = 20, amount: f32, all: f32, near: f32, band: f32 = 3 };
    for ([_]Case{
        .{ .amount = 0.3, .all = 0.03, .near = 0.001 },
        .{ .amount = 2, .all = 0.03, .near = 0.001 },
        .{ .amount = -2, .all = 0.03, .near = 0.001 },
        .{ .amount = 5, .all = 0.03, .near = 0.03 },
        .{ .amount = -5, .all = 0.04, .near = 0.03 },
        .{ .amount = 2, .all = 0.03, .near = 0.01, .format = .u16 },
        .{ .amount = -2, .all = 0.07, .near = 0.03, .format = .u8 },
        .{ .kind = .capsule, .size = 6, .amount = 2, .all = 0.07, .near = 0.001 },
        .{ .kind = .capsule, .size = 6, .amount = -4, .all = 0.15, .near = 0.15 },
        .{ .kind = .capsule, .size = 2.2, .amount = 7, .all = 0.15, .near = 0.15 },
        // In more than one step.
        .{ .amount = 13, .all = 0.03, .near = 0.03 },
        .{ .amount = -13, .all = 0.07, .near = 0.06 },
        // A band that is wider than a leaf, and one that is narrow.
        .{ .amount = 4, .all = 0.05, .near = 0.001, .band = 10 },
        .{ .amount = -3, .all = 0.05, .near = 0.05, .band = 1.8 },
        // The edges of a box get round, as far out as they go.
        .{ .kind = .box, .size = 12, .amount = 0.3, .all = 0.3, .near = 0.06 },
        .{ .kind = .box, .size = 12, .amount = 5, .all = 0.3, .near = 0.3 },
        // Inside of one the distances to its faces count, and not to its edges.
        .{ .kind = .box, .size = 12, .amount = -5, .all = 1.2, .near = 0.08 },
    }, 0..) |case, i| {
        const size = case.size + case.amount;
        const from: Shape, const to: Shape = switch (case.kind) {
            .ball => .{ .sphere(c, case.size), .sphere(c, size) },
            .capsule => .{ .capsule(c, end, case.size), .capsule(c, end, size) },
            .box => .{ .box(c, @splat(case.size), 0), if (case.amount > 0) .box(c, @splat(case.size), case.amount) else .box(c, @splat(size), 0) },
        };
        var model: Model = try .create(testing.allocator, case.format, case.band);
        defer model.deinit();
        try model.combineShape(&from, @splat(0), .@"union", 0);
        try model.offset(case.amount);
        try checkModel(&model);
        const all, const near, _ = try offFrom(&model, &to);
        errdefer std.debug.print("number {}: off by {} and {}\n", .{ i, all, near });
        try testing.expect(all < case.all and near < case.near);
        try testing.expectEqual(2, model.history().current);
    }
}

test "an offset follows the surface, not where solids were joined" {
    // The boxes overlap a little. The distances in them are those to the faces that
    // are inside of the model.
    for ([_]f32{ 0, 0.4, 0.7 }, [_]f32{ 0, 0.3, 0.5 }) |x, y| for ([_]f32{ -0.6, -1, -2, 1.5 }) |amount| {
        const c = [3]f32{ 4096 + x, y, 0.2 - 4096 };
        var two: Model = try .create(testing.allocator, .u16, 3);
        defer two.deinit();
        try two.combineShape(&.box(.{ c[0] - 6, c[1], c[2] }, .{ 6, 8, 8 }, 0), @splat(0), .@"union", 0);
        try two.combineShape(&.box(.{ c[0] + 5.5, c[1], c[2] }, .{ 6.5, 8, 8 }, 0), @splat(0), .@"union", 0);
        const size: [3]f32 = .{ 12 + @min(amount, 0), 8 + @min(amount, 0), 8 + @min(amount, 0) };
        try two.offset(amount);
        try checkModel(&two);
        const near = (try offFrom(&two, &.box(c, size, @max(amount, 0))))[1];
        errdefer std.debug.print("at {d} by {d}: off by {d}\n", .{ x, amount, near });
        try testing.expect(near < 0.35);
    };
}

/// The distances to two balls that were joined, or to one that was cut by the
/// other, and an offset of that. The circle where they meet is what is nearest to
/// some points. The args are the middle of the first one, both sizes, how far apart
/// they are, the amount, and if they are joined.
const Balls = struct {
    const WAY = [3]f32{ 2.0 / 3.0, -1.0 / 3.0, 2.0 / 3.0 };

    fn distances(shape: *const Shape, origin: *const [3]f32, step: f32, out: *Block) callconv(.c) i32 {
        const first, const second, const apart, const amount = shape.args[3..7].*;
        const is_joined = shape.args[7] == 1;
        const edge = (apart * apart + first * first - second * second) / (2 * apart);
        const width = @sqrt(first * first - edge * edge);
        for (out, 0..) |*v, n| {
            var along: f32 = 0;
            var square: f32 = 0;
            for (origin, shape.args[0..3], WAY, [3]usize{ n >> 6, n >> 3 & 7, n & 7 }) |from, middle, way, k| {
                const at = from + step * @as(f32, @floatFromInt(k)) - middle;
                along += at * way;
                square += at * at;
            }
            const aside = @sqrt(@max(square - along * along, 0));
            const lengths = [2]f32{ @sqrt(square), std.math.hypot(along - apart, aside) };
            var least = std.math.hypot(along - edge, aside - width);
            // The nearest point of a ball counts if it is still there.
            if (along * first <= edge * lengths[0]) least = @min(least, @abs(lengths[0] - first));
            const foot = apart + (along - apart) * second / lengths[1];
            if ((foot >= edge) == is_joined) least = @min(least, @abs(lengths[1] - second));
            const is_inside = if (is_joined) lengths[0] < first or lengths[1] < second else lengths[0] < first and lengths[1] > second;
            v.* = (if (is_inside) -least else least) - amount;
        }
        return 0;
    }
};

test "an offset is right where two balls were joined or cut" {
    for ([_]f32{ 0, 0.3, 0.7 }) |off| for ([_]bool{ true, false }) |is_joined| for ([_]f32{ 0.6, 2, 5, -0.6, -2, -4 }) |amount| {
        const c = [3]f32{ 4090 + off, 5.2 - off, 0.9 - 4096 };
        var other = c;
        for (&other, Balls.WAY) |*v, way| v.* += 13 * way;
        var model: Model = try .create(testing.allocator, .u16, 3);
        defer model.deinit();
        try model.combineShape(&.sphere(c, 14), @splat(0), .@"union", 0);
        try model.combineShape(&.sphere(other, 10), @splat(0), if (is_joined) .@"union" else .subtract, 0);
        try model.offset(amount);
        try checkModel(&model);
        var shape: Shape = .box(c, @splat(40), 0);
        shape.distances = Balls.distances;
        shape.args = .{ c[0], c[1], c[2], 14, 10, 13, amount, @floatFromInt(@intFromBool(is_joined)) };
        _, const near, const many = try offFrom(&model, &shape);
        errdefer std.debug.print("at {d}, joined {}, by {d}: off by {d}, {d} by much\n", .{ off, is_joined, amount, near, many });
        // The rim of a cut is thinner than the voxels can hold.
        try testing.expect(if (is_joined) near < 0.4 and many < 0.02 else near < 0.9 and many < 0.043);
    };
}

test "an offset out and back closes gaps, and in and back removes thin walls" {
    const c: [3]f32 = .{ 130.4, 7.3, 0.2 };
    for ([_]bool{ true, false }) |has_gap| {
        // A gap or a wall of three voxels in the middle.
        var model: Model = try .create(testing.allocator, .u16, 3);
        defer model.deinit();
        const left: Shape = .box(.{ c[0] - 11.5, c[1], c[2] }, .{ 10, 10, 10 }, 0);
        const right: Shape = .box(.{ c[0] + 11.5, c[1], c[2] }, .{ 10, 10, 10 }, 0);
        try model.combineShape(if (has_gap) &left else &.box(c, .{ 21.5, 10, 10 }, 0), @splat(0), .@"union", 0);
        try model.combineShape(if (has_gap) &right else &left, @splat(0), if (has_gap) .@"union" else .subtract, 0);
        if (!has_gap) try model.combineShape(&right, @splat(0), .subtract, 0);
        var accessor: picovdb.Accessor = .init(&model.file, model.grid());
        const middle: [3]i32 = .{ 130, 7, 0 };
        try testing.expectEqual(!has_gap, accessor.getValue(middle) < 0);
        const amount: f32 = if (has_gap) 2 else -2;
        try model.offset(amount);
        try model.offset(-amount);
        try checkModel(&model);
        accessor = .init(&model.file, model.grid());
        // All values around the middle are at the end of the band, or nearly.
        var walk: Walk = .init(.{ middle[0] - 2, middle[1] - 2, middle[2] - 2 }, .{ middle[0] + 2, middle[1] + 2, middle[2] + 2 }, null, 0, 1);
        while (walk.next()) |ijk| {
            const value = accessor.getValue(ijk);
            try testing.expect(if (has_gap) value < -2.5 else value > 2.5);
        }
    }
}

test "an offset past the end of a model leaves nothing, and some are refused" {
    const c: [3]f32 = .{ 4096.3, 1.2, -4097.1 };
    var model: Model = try .create(testing.allocator, .u16, 3);
    defer model.deinit();
    try model.offset(3);
    try model.offset(-30);
    try testing.expectEqual(0, model.history().current);
    try model.combineShape(&.sphere(c, 9), .{ 1, 2, 3, 255 }, .@"union", 0);

    const before: Slow = try .read(&model, Slow.UPPERS);
    defer before.deinit();
    try model.offset(0);
    for ([_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }) |amount| try testing.expectError(error.BadAmount, model.offset(amount));
    for ([_]f32{ 1e9, 1e38 }) |amount| try testing.expectError(error.GridTooLarge, model.offset(amount));
    const after: Slow = try .read(&model, Slow.UPPERS);
    defer after.deinit();
    try before.expectEqual(after);
    try testing.expectEqual(1, model.history().current);

    for ([_]f32{ -9.5, -12.5, -30, -1e9 }) |amount| {
        try model.offset(amount);
        try checkModel(&model);
        // The band goes on a little after the surface is gone.
        var accessor: picovdb.Accessor = .init(&model.file, model.grid());
        const middle = accessor.getValue(.{ 4096, 1, -4097 });
        try testing.expect(if (amount == -9.5) middle > 0 else middle == model.grid().outside);
        try testing.expect(try model.undo());
        try before.expectModel(&model);
    }
}

/// Colors that tell where the surface was, counted from a corner.
fn placeColors(_: ?*anyopaque, count: u32, points: [*]const [3]f32, _: [*]const [3]f32, out: [*]picovdb.Color) callconv(.c) i32 {
    for (points[0..count], out[0..count]) |p, *to| {
        for (to[0..3], p, Slow.UPPERS) |*v, at, middle| v.* = @intFromFloat(@round((at - @as(f32, @floatFromInt(middle)) + 32) * 4));
        to[3] = 255;
    }
    return 0;
}

test "an offset takes the nearest paint, and steps back" {
    for ([_]f32{ 0.4, 2, -2, 5, -5, 11 }, 0..) |amount, i| {
        // The seeds give a channel too, or only paint.
        var model = try blob(if (i % 2 == 0) .u16 else .f32, Slow.UPPERS, i + 1);
        defer model.deinit();
        if (amount < 0) try model.combineShape(&.sphere(.{ 4099, 2, -4094 }, 11), @splat(0), .@"union", 0);
        try model.paint(&.{ .colors = placeColors });
        const has_channel = model.file.channels.items.len > 0;
        if (has_channel) for (model.file.colorsOf(model.grid(), 0, model.surface.len), 0..) |*own, n| @memcpy(model.file.channels.items[0].run(@intCast(n), 1), own[1..3]);
        var mirror: Mirror = .{};
        defer mirror.deinit();
        try mirror.follow(&model);
        const before: Slow = try .read(&model, Slow.UPPERS);
        defer before.deinit();
        try model.offset(amount);

        var accessor: picovdb.Accessor = .init(&model.file, model.grid());
        var count: u32 = 0;
        var far: u32 = 0;
        var walk: Walk = .init(.{ 4096 - 30, -30, -4096 - 30 }, .{ 4096 + 30, 30, -4096 + 30 }, null, 0, 1);
        while (walk.next()) |ijk| {
            _ = accessor.get(ijk);
            const index = accessor.surfaceIndex() orelse continue;
            const own = model.file.colorsOf(model.grid(), index, 1)[0];
            if (has_channel) try testing.expectEqualSlices(u8, own[1..3], model.file.channels.items[0].run(index, 1));
            var away: f32 = 0;
            for (own[0..3], ijk, Slow.UPPERS) |v, at, middle| {
                const off = @as(f32, @floatFromInt(v)) / 4 - 32 + @as(f32, @floatFromInt(middle)) - @as(f32, @floatFromInt(at)) - 0.5;
                away += off * off;
            }
            count += 1;
            // The surface was as far away as it moved, up to where it is in its cells.
            // In a new crease it can be more: the way back leads between two sides.
            far += @intFromBool(@abs(@sqrt(away) - @abs(amount)) > 1.2);
        }
        errdefer std.debug.print("by {d}: {} of {} are off\n", .{ amount, far, count });
        try testing.expect(count > 400 and far * 20 < count);
        const after: Slow = try .read(&model, Slow.UPPERS);
        defer after.deinit();
        try checkEdit(&model, before, after, &mirror);
    }
}

test "an edit of a whole model that fails changes nothing" {
    const gpa = testing.allocator;
    var other = try blob(.u16, .{ 0, 0, 0 }, 2);
    defer other.deinit();
    const Stops = struct {
        var left: usize = 0;

        fn stops() bool {
            if (left == 0) return true;
            left -= 1;
            return false;
        }

        fn distances(shape: *const Shape, origin: *const [3]f32, step: f32, out: *Block) callconv(.c) i32 {
            return if (stops()) 1 else solids.capsuleDistance(shape, origin, step, out);
        }

        fn colors(_: ?*anyopaque, count: u32, _: [*]const [3]f32, _: [*]const [3]f32, out: [*]picovdb.Color) callconv(.c) i32 {
            @memset(out[0..count], .{ 1, 2, 3, 255 });
            return if (stops()) 1 else 0;
        }
    };
    // `blend` is `join` with a blend, and `blend_shape` is `shape` with one.
    const Edit = enum { join, blend, shrink, shape, blend_shape, paint, grow };
    for (std.enums.values(Edit)) |edit| {
        const middle: [3]f32 = .{ 4097, 3, -4094 };
        var shape: Shape = .sphere(middle, 12);
        if (edit == .shape or edit == .blend_shape) shape.distances = Stops.distances;
        var step: usize = 1;
        var failures: usize = 0;
        var stopped: usize = 0;
        // First each allocation fails, and then each call of a function.
        var at: usize = 0;
        while (true) : (at += step) {
            var model = try blob(.u16, Slow.UPPERS, 1);
            defer model.deinit();
            const before: Slow = try .read(&model, Slow.UPPERS);
            defer before.deinit();
            const used = [_]u32{ model.values.used(), model.surface.used(), model.leaves.used() };
            const history = model.history();

            const stops = stopped > 0;
            Stops.left = if (stops) at else std.math.maxInt(usize);
            var failing: std.testing.FailingAllocator = .init(gpa, .{ .fail_index = if (stops) std.math.maxInt(usize) else at });
            model.gpa = failing.allocator();
            const result: Model.CombineError!void = switch (edit) {
                .join => model.combine(&other, &.{ .rotation = .{ 0, 0.6, 0, 0.8 }, .move = middle }, .@"union", 0),
                .blend => model.combine(&other, &.{ .rotation = .{ 0, 0.6, 0, 0.8 }, .move = middle }, .@"union", 5),
                .shrink => model.combine(&other, &.{ .scale = 0.3, .move = middle }, .subtract, 0),
                .shape => model.combineShape(&shape, .{ 1, 2, 3, 255 }, .@"union", 0),
                .blend_shape => model.combineShape(&shape, .{ 1, 2, 3, 255 }, .subtract, 6),
                .paint => model.paint(&.{ .colors = Stops.colors }),
                .grow => grow: {
                    model.offset(9) catch |err| break :grow @as(solids.Error, @errorCast(err));
                },
            };
            model.gpa = gpa;
            if (result) |_| {
                try testing.expect(model.history().current == history.current + 1);
                if (stops or edit == .join or edit == .blend or edit == .shrink or edit == .grow) break;
                stopped = 1;
                at = 0;
                step = 0;
                continue;
            } else |err| try testing.expectEqual(if (stops) error.Stopped else error.OutOfMemory, err);
            step = if (edit == .grow or edit == .blend or edit == .blend_shape) 5 else 1; // they have many allocations
            if (stops) stopped += 1 else failures += 1;
            try before.expectModel(&model);
            try testing.expectEqual(used, .{ model.values.used(), model.surface.used(), model.leaves.used() });
            try testing.expectEqual(history, model.history());
        }
        try testing.expect(failures > 10);
        if (edit == .shape or edit == .blend_shape or edit == .paint) try testing.expect(stopped > 5);
    }
}

test "shapes and placements that make no sense are refused" {
    const gpa = testing.allocator;
    const nan = std.math.nan(f32);
    const inf = std.math.inf(f32);
    var model = try blob(.u16, Slow.UPPERS, 1);
    defer model.deinit();
    var other = try blob(.u16, .{ 0, 0, 0 }, 1);
    defer other.deinit();
    for ([_]Placement{
        .{ .scale = 0 },
        .{ .scale = -1 },
        .{ .scale = nan },
        .{ .scale = inf },
        .{ .rotation = .{ 0, 0, 0, 0 } },
        .{ .rotation = .{ 1, 0, 0, 1 } },
        .{ .rotation = .{ nan, 0, 0, 1 } },
        .{ .move = .{ 0, inf, 0 } },
        .{ .move = .{ 0, 0, nan } },
    }) |placement| try testing.expectError(error.BadPlacement, model.combine(&other, &placement, .@"union", 0));
    try testing.expectError(error.GridTooLarge, model.combine(&other, &.{ .scale = 1e5 }, .@"union", 0));
    try testing.expectError(error.GridTooLarge, model.combine(&other, &.{ .scale = 1e12 }, .@"union", 0));

    var endless: Shape = .sphere(.{ 4096, 0, -4096 }, 5);
    endless.max[1] = inf;
    var nothing: Shape = .sphere(.{ 4096, 0, -4096 }, nan);
    const Nan = struct {
        fn distances(_: *const Shape, _: *const [3]f32, _: f32, out: *Block) callconv(.c) i32 {
            out.* = @splat(0);
            out[300] = std.math.nan(f32);
            return 0;
        }
    };
    var wrong: Shape = .sphere(.{ 4096, 0, -4096 }, 5);
    wrong.distances = Nan.distances;
    for ([_]*const Shape{ &endless, &nothing, &wrong }) |shape| try testing.expectError(error.BadShape, model.combineShape(shape, @splat(0), .@"union", 0));
    try model.combineShape(&endless, @splat(0), .subtract, 0);
    try testing.expectError(error.GridTooLarge, model.combineShape(&.box(@splat(0), @splat(100_000), 0), @splat(0), .@"union", 0));

    for ([_]f32{ -1, nan, inf, blends.FURTHEST + 1 }) |blend| {
        try testing.expectError(error.BadBlend, model.combineShape(&.sphere(.{ 4096, 0, -4096 }, 5), @splat(0), .@"union", blend));
        try testing.expectError(error.BadBlend, model.combine(&other, &.{}, .@"union", blend));
    }

    // A band this narrow has nothing between its ends once it gets smaller.
    var thin: Model = try .create(gpa, .u16, 1.4);
    defer thin.deinit();
    try any_brush.stroke(&thin, .{ .kind = .add }, &.{.{ .from = @splat(0), .to = @splat(0), .radius = 9 }});
    try testing.expectError(error.BadPlacement, model.combine(&thin, &.{ .rotation = .{ 0, 0.6, 0, 0.8 } }, .@"union", 0));
    try model.combine(&thin, &.{}, .@"union", 0);
    try checkModel(&model);

    // Nothing is left of one that gets this small, unless a sample that stays is
    // in it.
    var small = try blob(.u16, .{ 100, 70, -50 }, 1);
    defer small.deinit();
    const history = model.history();
    const tiny: Placement = .{ .scale = 1e-3, .move = .{ 4096, 0, -4096 } };
    try model.combine(&small, &tiny, .@"union", 0);
    try testing.expectEqual(history, model.history());
    try model.combine(&small, &tiny, .intersect, 0);
    for (model.file.lowers.items[0..model.lower_count]) |*lower| try testing.expectEqual(0, childCount(lower));
    try testing.expect(try model.undo());
    try checkModel(&model);
}

test "paint goes over the whole surface" {
    var model = try blob(.u16, Slow.UPPERS, 2);
    defer model.deinit();
    var mirror: Mirror = .{};
    defer mirror.deinit();
    try mirror.follow(&model);
    const Middle = struct {
        fn colors(_: ?*anyopaque, count: u32, points: [*]const [3]f32, normals: [*]const [3]f32, out: [*]picovdb.Color) callconv(.c) i32 {
            for (points[0..count], normals[0..count], out[0..count]) |p, n, *to| {
                const length = n[0] * n[0] + n[1] * n[1] + n[2] * n[2];
                // A point outside of the box is the mistake of the caller.
                if (@abs(length - 1) > 1e-3 or @abs(p[0] - 4096) > 24) return 1;
                to.* = if (p[1] > 0) .{ 200, 100, 0, 255 } else .{ 0, 100, 200, 100 };
            }
            return 0;
        }
    };
    const before: Slow = try .read(&model, Slow.UPPERS);
    defer before.deinit();
    const expected: Slow = try .read(&model, Slow.UPPERS);
    defer expected.deinit();
    for (expected.voxels, 0..) |*voxel, n| {
        if (!voxel.surface) continue;
        const y = expected.position(n)[1];
        // The point of the surface is somewhere in the cell.
        if (y == 0 or y == -1) continue;
        voxel.color = color.over(voxel.color, if (y > 0) .{ 200, 100, 0, 255 } else .{ 0, 100, 200, 100 }, 1);
    }
    try model.paint(&.{ .colors = Middle.colors });
    const after: Slow = try .read(&model, Slow.UPPERS);
    defer after.deinit();
    for (expected.voxels, after.voxels, 0..) |*to, from, n| {
        if (from.surface and (expected.position(n)[1] == 0 or expected.position(n)[1] == -1)) to.color = from.color;
    }
    try checkEdit(&model, before, expected, &mirror);

    // What changes nothing is no step.
    const history = model.history();
    const bare: picovdb.Color = .{ 9, 9, 9, 0 };
    try model.paint(&.one(&bare));
    try testing.expectEqual(history, model.history());
    const all: picovdb.Color = .{ 9, 8, 7, 255 };
    try model.paint(&.one(&all));
    const last: Slow = try .read(&model, Slow.UPPERS);
    defer last.deinit();
    for (last.voxels) |*voxel| if (voxel.surface) try testing.expectEqual(all, voxel.color);
}
