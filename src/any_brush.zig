//! One type for all that a stroke can do, for tests that mix brushes with stamps and paint.

const picovdb = @import("picovdb.zig");
const models = @import("model.zig");
const Model = models.Model;
const Dab = models.Dab;

pub const Brush = struct {
    kind: Kind,
    /// Of `add`, `carve`, and `paint`.
    color: picovdb.Color = @splat(0),
    /// These are of the others, as in `models.Brush`.
    strength: f32 = 1,
    pairs: bool = false,
    curve: ?[2]f32 = null,

    /// `add` and `carve` are stamps, and `paint` is `Model.paintDabs`.
    pub const Kind = enum { add, carve, paint, smooth, move, clay, flatten };

    /// Returns the number of sides, which is also how many dabs belong together.
    pub fn sides(self: *const Brush) usize {
        return if (self.pairs) 2 else 1;
    }

    /// Returns the brush of the model, or null for a stamp or paint.
    pub fn own(self: *const Brush) ?models.Brush {
        return .{ .kind = switch (self.kind) {
            .add, .carve, .paint => return null,
            inline else => |kind| @field(models.Brush.Kind, @tagName(kind)),
        }, .strength = self.strength, .pairs = self.pairs, .curve = self.curve };
    }
};

pub fn stroke(model: *Model, brush: Brush, dabs: []const Dab) (models.Error || error{ BadDab, BadBrush })!void {
    if (brush.own()) |own| return model.stroke(own, dabs);
    switch (brush.kind) {
        .add, .carve => model.stamp(if (brush.kind == .add) .@"union" else .subtract, dabs, brush.color) catch |err| switch (err) {
            error.BadOp => unreachable,
            else => |other| return other,
        },
        .paint => try model.paintDabs(dabs, brush.color),
        else => unreachable,
    }
}
