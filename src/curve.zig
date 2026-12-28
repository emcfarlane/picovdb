//! How the strength of a brush falls from its middle to its end, and how two sides of a
//! brush share the surface where both reach it.

const std = @import("std");
const testing = std.testing;
const picovdb = @import("picovdb.zig");
const lesser = picovdb.lesser;

/// The strength at a distance from the middle of a brush: 1 in the middle, and 0 at the
/// end and further out. With s for the square of the distance in radii, it is
/// (1 - s)² * (1 + first * s + second * s²). So it is smooth everywhere, also in the
/// middle and at the end.
pub const Curve = struct {
    first: f32,
    second: f32,

    /// (1 - s)², for a move brush.
    pub const round: Curve = .{ .first = 0, .second = 0 };
    /// (1 - s²)², for a clay or flatten brush. It is more level around the middle.
    pub const wide: Curve = .{ .first = 2, .second = 1 };

    /// From `Brush.curve`. This is a Bézier curve over s. Its five points are 1, the two
    /// given ones, 0 and 0.
    pub fn init(points: [2]f32) Curve {
        return .{ .first = 4 * points[0] - 2, .second = 1 - 4 * points[0] + 6 * points[1] };
    }

    /// The strength at n places. `squared` is the square of their distance, in radii.
    pub fn at(self: Curve, comptime n: comptime_int, squared: @Vector(n, f32)) @Vector(n, f32) {
        const Many = @Vector(n, f32);
        // Far out the rest of the formula would be infinite.
        const s = lesser(n, squared, @splat(1));
        const rest = @as(Many, @splat(1)) - s;
        return rest * rest * self.partAt(n, s);
    }

    /// How fast the strength changes with the distance, per radius. It is never negative.
    pub fn slopeAt(self: Curve, comptime n: comptime_int, squared: @Vector(n, f32)) @Vector(n, f32) {
        const Many = @Vector(n, f32);
        const s = lesser(n, squared, @splat(1));
        const rest = @as(Many, @splat(1)) - s;
        const change = rest * (@as(Many, @splat(self.first)) + @as(Many, @splat(2 * self.second)) * s) - @as(Many, @splat(2)) * self.partAt(n, s);
        return @as(Many, @splat(2)) * @sqrt(s) * rest * @abs(change);
    }

    /// The area under the curve from one end of the brush to the other, in radii.
    pub fn area(self: Curve) f32 {
        return 2 * (8.0 / 15.0 + self.first * (8.0 / 105.0) + self.second * (8.0 / 315.0));
    }

    fn partAt(self: Curve, comptime n: comptime_int, squared: @Vector(n, f32)) @Vector(n, f32) {
        const Many = @Vector(n, f32);
        return @as(Many, @splat(1)) + squared * (@as(Many, @splat(self.first)) + squared * @as(Many, @splat(self.second)));
    }
};

/// How much two sides count as one, from 0 to 1: the strength of a side halfway between
/// the middles of both. If one has a larger radius, `radius` is that one.
pub fn asOne(curve: Curve, a: [3]f32, b: [3]f32, radius: f32) f32 {
    var squared: f32 = 0;
    for (a, b) |from, to| squared += (to - from) * (to - from);
    return curve.at(1, @splat(squared / (4 * radius * radius)))[0];
}

/// How much of what each of two sides does counts at n places, from 0 to 1. `there` is
/// what each side does there. `as_one` is how much both count as one, from `asOne`, or
/// less. Two sides at the same place do as much together as one. Sides that don't meet
/// count in full. In between, both together do about as much as one side does in its
/// middle, and there is no crease.
pub fn sharesOf(comptime n: comptime_int, there: [2]@Vector(n, f32), as_one: f32) [2]@Vector(n, f32) {
    const Many = @Vector(n, f32);
    const zero: Many = @splat(0);
    const one: Many = @splat(1);
    const all = there[0] * there[0] + there[1] * there[1];
    var shares: [2]Many = undefined;
    for (&shares, there) |*to, own| {
        const part = @select(f32, all > zero, own * own / all, zero);
        to.* = one - @as(Many, @splat(as_one)) * (one - part);
    }
    return shares;
}

fn strengthAt(curve: Curve, distance: f32) f32 {
    return curve.at(1, @splat(distance * distance))[0];
}

test "a curve goes from 1 to 0, and has no edge at either end" {
    for ([_]Curve{ .round, .wide, .init(.{ 0, 0 }), .init(.{ 1, 1 }), .init(.{ 0, 1 }), .init(.{ 1, 0 }) }) |curve| {
        try testing.expectEqual(1, strengthAt(curve, 0));
        for ([_]f32{ 1, 1.001, 2, 1000, 1e15 }) |distance| {
            try testing.expectEqual(0, strengthAt(curve, distance));
            try testing.expectEqual(0, curve.slopeAt(1, @splat(distance * distance))[0]);
        }
        try testing.expect(strengthAt(curve, 0.01) > 0.999 and strengthAt(curve, 0.99) < 0.003);
        var sum: f64 = 0;
        for (0..1000) |i| {
            const distance = (@as(f32, @floatFromInt(i)) + 0.5) / 1000;
            const strength = strengthAt(curve, distance);
            try testing.expect(strength >= 0 and strength < 1 + 1e-6);
            sum += strength;
            const change = (strengthAt(curve, distance + 0.0005) - strengthAt(curve, distance - 0.0005)) / 0.001;
            const slope = curve.slopeAt(1, @splat(distance * distance))[0];
            try testing.expectApproxEqAbs(@abs(change), slope, 2e-3);
            // With a slope of 8, a leg of an eighth of a radius could move two places to
            // the same one, and with less if there are two sides.
            try testing.expect(slope < 3);
        }
        try testing.expectApproxEqAbs(sum / 500, curve.area(), 1e-4);
    }
}

test "the points of a curve raise or lower it" {
    // The own curves of the brushes, as points.
    for ([_]Curve{ .round, .wide }, [_]Curve{ .init(.{ 0.5, 1.0 / 6.0 }), .init(.{ 1, 2.0 / 3.0 }) }) |own, given| {
        for ([_]f32{ 0.2, 0.5, 0.8 }) |distance| try testing.expectApproxEqAbs(strengthAt(own, distance), strengthAt(given, distance), 1e-6);
    }
    const sharp: Curve = .init(.{ 0, 0 });
    const flat: Curve = .init(.{ 1, 1 });
    try testing.expect(strengthAt(sharp, 0.5) < 0.33 and strengthAt(flat, 0.5) > 0.94);
    try testing.expect(strengthAt(sharp, 0.7) < 0.07 and strengthAt(flat, 0.7) > 0.69);
}

test "two sides at one place do as much as one" {
    for ([_]Curve{ .round, .wide, .init(.{ 0, 0 }), .init(.{ 1, 1 }) }) |curve| {
        for (0..12) |i| {
            // How far each side is from the plane between them, in radii.
            const away = @as(f32, @floatFromInt(i)) / 10;
            var last: ?f32 = null;
            for (0..241) |j| {
                const x = @as(f32, @floatFromInt(j)) / 100 - 1.2;
                const there = [2]@Vector(1, f32){ @splat(strengthAt(curve, x - away)), @splat(strengthAt(curve, x + away)) };
                const shares = sharesOf(1, there, strengthAt(curve, away));
                const both = (there[0] * shares[0] + there[1] * shares[1])[0];
                if (i == 0) try testing.expectApproxEqAbs(there[0][0], both, 1e-6);
                if (there[1][0] == 0) try testing.expectEqual(there[0][0], both);
                try testing.expect(both < 1.12);
                if (last) |before| try testing.expect(@abs(both - before) < 0.05);
                last = both;
            }
        }
    }
}
