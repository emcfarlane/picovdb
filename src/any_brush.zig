//! A brush for tests that mix strokes of sculpt.zig with stamps and paint.

const picovdb = @import("picovdb.zig");
const models = @import("model.zig");
const sculpt = @import("sculpt.zig");
const Curve = @import("sculpt/curve.zig").Curve;
const Model = models.Model;
const Dab = models.Dab;

pub const Brush = struct {
    kind: Kind,
    /// Of `add`, `carve`, and `paint`.
    color: picovdb.Color = @splat(0),
    /// These are of the others, as in `sculpt.Brush`.
    strength: f32 = 1,
    pairs: bool = false,
    curve: ?[2]f32 = null,

    pub const Kind = enum { add, carve, paint, smooth, move, clay, flatten };

    /// The number of sides, as in `sculpt.Brush`.
    pub fn sides(self: *const Brush) usize {
        return if (self.pairs) 2 else 1;
    }

    pub fn curveOf(self: *const Brush) Curve {
        return self.sculpting().?.curveOf();
    }

    pub fn keepsPaint(self: *const Brush) bool {
        return self.sculpting() != null;
    }

    /// The brush of sculpt.zig, or null if it isn't one.
    pub fn sculpting(self: *const Brush) ?sculpt.Brush {
        return .{ .kind = switch (self.kind) {
            .add, .carve, .paint => return null,
            .smooth => .smooth,
            .move => .move,
            .clay => .clay,
            .flatten => .flatten,
        }, .strength = self.strength, .pairs = self.pairs, .curve = self.curve };
    }
};

pub fn stroke(model: *Model, brush: Brush, dabs: []const Dab) (models.Error || error{ BadDab, BadBrush })!void {
    if (brush.sculpting()) |own| return sculpt.stroke(model, own, dabs);
    // Without pairs, a dab that does nothing is left out.
    var some: [64]Dab = undefined;
    var given = dabs;
    if (brush.pairs) {
        var count: usize = 0;
        for (dabs) |dab| if (dab.radius != 0) {
            some[count] = dab;
            count += 1;
        };
        given = some[0..count];
    }
    switch (brush.kind) {
        .add, .carve => model.stamp(if (brush.kind == .add) .@"union" else .subtract, given, brush.color) catch |err| switch (err) {
            error.BadOp => unreachable,
            else => |other| return other,
        },
        .paint => try model.paintDabs(given, brush.color),
        else => unreachable,
    }
}
