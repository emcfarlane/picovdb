//! Paint, as the red, green, blue and alpha of picovdb.Color. The first three
//! are sRGB, and colors mix as the light that they stand for.

const std = @import("std");
const testing = std.testing;
const Color = @import("picovdb.zig").Color;

/// The light that each stored red, green or blue stands for.
pub const LINEAR = blk: {
    @setEvalBranchQuota(100_000);
    var table: [256]f32 = undefined;
    for (&table, 0..) |*linear, i| {
        const srgb = @as(f64, i) / 255;
        linear.* = @floatCast(if (srgb <= 0.04045) srgb / 12.92 else std.math.pow(f64, (srgb + 0.055) / 1.055, 2.4));
    }
    break :blk table;
};

/// The inverse of LINEAR.
pub fn toSrgb(linear: f32) u8 {
    const srgb = if (linear <= 0.0031308) linear * 12.92 else 1.055 * std.math.pow(f32, linear, 1.0 / 2.4) - 0.055;
    return toByte(srgb);
}

/// Paints over a color. Only `cover` of the paint, from 0 to 1, is there.
pub fn over(below: Color, paint: Color, cover: f32) Color {
    const alpha = @as(f32, @floatFromInt(paint[3])) / 255 * cover;
    const rest = @as(f32, @floatFromInt(below[3])) / 255 * (1 - alpha);
    const total = alpha + rest;
    if (total <= 0) return @splat(0);
    var mixed: Color = undefined;
    for (mixed[0..3], below[0..3], paint[0..3]) |*to, a, b| to.* = toSrgb((LINEAR[a] * rest + LINEAR[b] * alpha) / total);
    mixed[3] = toByte(total);
    return mixed;
}

pub fn toByte(value: f32) u8 {
    return @intFromFloat(@round(std.math.clamp(value, 0, 1) * 255));
}

test "colors keep their value through light" {
    for (0..256) |i| try testing.expectEqual(i, toSrgb(LINEAR[i]));
}

test "paint covers what is below it" {
    const red: Color = .{ 200, 10, 0, 255 };
    const blue: Color = .{ 0, 40, 255, 255 };
    try testing.expectEqual(blue, over(red, blue, 1));
    try testing.expectEqual(red, over(red, blue, 0));
    try testing.expectEqual(red, over(red, @splat(0), 1));
    try testing.expectEqual(@as(Color, @splat(0)), over(@splat(0), blue, 0));
    // Thin paint on a bare voxel keeps its color, and two coats are thicker.
    const once = over(@splat(0), .{ 0, 40, 255, 128 }, 1);
    try testing.expectEqual(@as(Color, .{ 0, 40, 255, 128 }), once);
    try testing.expectEqual(@as(Color, .{ 0, 40, 255, 192 }), over(once, .{ 0, 40, 255, 128 }, 1));
    // Half of each is the mean of their light, which is lighter than the mean of the numbers.
    try testing.expectEqual(@as(Color, .{ 188, 188, 188, 255 }), over(.{ 0, 0, 0, 255 }, .{ 255, 255, 255, 255 }, 0.5));
}
