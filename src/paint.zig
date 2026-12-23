//! Paint for all of the surface of a model: a function that gives each point a
//! color, or an image.

const std = @import("std");
const testing = std.testing;
const Allocator = std.mem.Allocator;
const picovdb = @import("picovdb.zig");
const colors_ = @import("color.zig");
const Color = picovdb.Color;

/// Gives points of the surface a color. Threads call it side by side.
pub const Paint = extern struct {
    colors: *const Colors,
    /// For the function.
    context: ?*anyopaque = null,

    /// Takes points in voxels, each with the direction that the surface faces
    /// there. Returns 0, or something else to stop.
    pub const Colors = fn (context: ?*anyopaque, count: u32, points: [*]const [3]f32, normals: [*]const [3]f32, out: [*]Color) callconv(.c) i32;

    /// One color everywhere. It has to stay for as long as the paint is used.
    pub fn one(with: *const Color) Paint {
        return .{ .context = @constCast(with), .colors = struct {
            fn color(context: ?*anyopaque, count: u32, _: [*]const [3]f32, _: [*]const [3]f32, out: [*]Color) callconv(.c) i32 {
                @memset(out[0..count], @as(*const Color, @ptrCast(context)).*);
                return 0;
            }
        }.color };
    }
};

/// The point of the surface that is nearest to the middle of a voxel's cell, and
/// the direction that it faces, from the values of a window.
pub fn surfaceAt(window: anytype, ijk: [3]i32) [2][3]f32 {
    const first = window.indexOf(ijk);
    const away = @TypeOf(window.*).AWAY;
    var mean: f32 = 0;
    var slope: [3]f32 = @splat(0);
    for (0..8) |corner| {
        const up = [3]usize{ corner >> 2, corner >> 1 & 1, corner & 1 };
        const value = window.values[first + up[0] * away[0] + up[1] * away[1] + up[2] * away[2]];
        mean += value / 8;
        for (&slope, up) |*to, b| to.* += if (b == 1) value / 4 else -value / 4;
    }
    var point: [3]f32 = undefined;
    for (&point, ijk) |*to, v| to.* = @as(f32, @floatFromInt(v)) + 0.5;
    const steepness = @sqrt(slope[0] * slope[0] + slope[1] * slope[1] + slope[2] * slope[2]);
    if (steepness < 1e-6) return .{ point, .{ 0, 1, 0 } }; // it faces nowhere, so any will do
    // No point of the cell is further from its middle than half a diagonal.
    const off = std.math.clamp(mean / steepness, -0.87, 0.87);
    for (&point, &slope) |*to, *v| {
        v.* /= steepness;
        to.* -= v.* * off;
    }
    return .{ point, slope };
}

/// An image that is projected onto the surface along each axis, so it needs no
/// texture coordinates. It repeats. Its top is up (+y) on the sides, and to the
/// back (-z) on faces up and down.
pub const Image = struct {
    /// The light of each texel, times its alpha. A texel is a voxel wide or more.
    texels: []Light,
    width: usize,
    height: usize,
    /// Texels per voxel, to the right and down.
    scale: [2]f32,

    const Light = @Vector(4, f32);

    /// Takes the pixels as sRGB with alpha, row by row from the top.
    pub fn init(gpa: Allocator, pixels: []const Color, width: usize, height: usize, size: f32) (Allocator.Error || error{BadImage})!Image {
        if (width == 0 or height == 0 or pixels.len / width != height or pixels.len % width != 0) return error.BadImage;
        if (!(size > 0) or !std.math.isFinite(size)) return error.BadImage;
        // With more texels than voxels, those that no voxel takes would be left out.
        const tall = size / @as(f32, @floatFromInt(width)) * @as(f32, @floatFromInt(height));
        const own_width = countOf(width, size);
        const own_height = countOf(height, tall);
        const texels = try gpa.alloc(Light, own_width * own_height);
        @memset(texels, @splat(0));
        for (0..height) |y| {
            var rows: Parts = .init(y, height, own_height);
            while (rows.next()) |row| {
                for (0..width) |x| {
                    const pixel = &pixels[y * width + x];
                    const alpha = @as(f32, @floatFromInt(pixel[3])) / 255;
                    const light: Light = .{ colors_.LINEAR[pixel[0]] * alpha, colors_.LINEAR[pixel[1]] * alpha, colors_.LINEAR[pixel[2]] * alpha, alpha };
                    var columns: Parts = .init(x, width, own_width);
                    while (columns.next()) |column| texels[row.at * own_width + column.at] += light * @as(Light, @splat(row.share * column.share));
                }
            }
        }
        return .{ .texels = texels, .width = own_width, .height = own_height, .scale = .{ @as(f32, @floatFromInt(own_width)) / size, @as(f32, @floatFromInt(own_height)) / tall } };
    }

    /// How many texels to keep along an axis of so many voxels.
    fn countOf(count: usize, voxels: f32) usize {
        return if (voxels < @as(f32, @floatFromInt(count))) @intFromFloat(@max(@ceil(voxels), 1)) else count;
    }

    /// How much of each new texel is from an old one, along an axis.
    const Parts = struct {
        /// Where it starts and ends, counted in parts that both kinds are made of.
        from: usize,
        end: usize,
        /// How many of those a new one has.
        long: usize,

        fn init(old: usize, old_count: usize, new_count: usize) Parts {
            return .{ .from = old * new_count, .end = (old + 1) * new_count, .long = old_count };
        }

        fn next(self: *Parts) ?struct { at: usize, share: f32 } {
            if (self.from == self.end) return null;
            const at = self.from / self.long;
            const to = @min((at + 1) * self.long, self.end);
            defer self.from = to;
            return .{ .at = at, .share = @as(f32, @floatFromInt(to - self.from)) / @as(f32, @floatFromInt(self.long)) };
        }
    };

    pub fn deinit(self: *Image, gpa: Allocator) void {
        gpa.free(self.texels);
    }

    /// It has to stay for as long as the paint is used.
    pub fn paint(self: *const Image) Paint {
        return .{ .context = @constCast(self), .colors = colorsOf };
    }

    fn colorsOf(context: ?*anyopaque, count: u32, points: [*]const [3]f32, normals: [*]const [3]f32, out: [*]Color) callconv(.c) i32 {
        const self: *const Image = @ptrCast(@alignCast(context));
        for (points[0..count], normals[0..count], out[0..count]) |p, n, *to| {
            // Seen from outside, right is the same way round on every side.
            const x = self.lightAt(if (n[0] < 0) p[2] else -p[2], -p[1]);
            const y = self.lightAt(if (n[1] < 0) -p[0] else p[0], p[2]);
            const z = self.lightAt(if (n[2] < 0) -p[0] else p[0], -p[1]);
            var sum: Light = @splat(0);
            var total: f32 = 0;
            for (n, [3]Light{ x, y, z }) |v, light| {
                const weight = v * v * v * v;
                sum += light * @as(Light, @splat(weight));
                total += weight;
            }
            const alpha = sum[3] / total;
            to.* = if (alpha > 0) .{ colors_.toSrgb(sum[0] / sum[3]), colors_.toSrgb(sum[1] / sum[3]), colors_.toSrgb(sum[2] / sum[3]), colors_.toByte(alpha) } else @splat(0);
        }
        return 0;
    }

    /// The light at a point, in voxels from the top left.
    fn lightAt(self: *const Image, right: f32, down: f32) Light {
        const x0, const x1, const tx = near(right * self.scale[0], self.width);
        const y0, const y1, const ty = near(down * self.scale[1], self.height);
        const top = mix(self.texels[y0 * self.width + x0], self.texels[y0 * self.width + x1], tx);
        const bottom = mix(self.texels[y1 * self.width + x0], self.texels[y1 * self.width + x1], tx);
        return mix(top, bottom, ty);
    }

    /// The texels to both sides of a point, and how near the second one is.
    fn near(v: f32, count: usize) struct { usize, usize, f32 } {
        const many: f32 = @floatFromInt(count);
        const from = @mod(v - 0.5, many);
        const first = @min(@as(usize, @intFromFloat(from)), count - 1);
        return .{ first, (first + 1) % count, from - @as(f32, @floatFromInt(first)) };
    }

    fn mix(a: Light, b: Light, t: f32) Light {
        return a + (b - a) * @as(Light, @splat(t));
    }
};

test "an image is as sharp as its voxels, and repeats" {
    const gpa = testing.allocator;
    // Four texels: red, green, and in the row below a clear one and blue.
    const pixels = [_]Color{ .{ 255, 0, 0, 255 }, .{ 0, 255, 0, 255 }, .{ 255, 255, 255, 0 }, .{ 0, 0, 255, 255 } };
    var image: Image = try .init(gpa, &pixels, 2, 2, 8);
    defer image.deinit(gpa);
    // The middle of each texel, on a side that faces +z, where up is +y.
    const front: [3]f32 = .{ 0, 0, 1 };
    try testing.expectEqual(pixels[0], colorAt(&image, .{ 2, -2, 5 }, front));
    try testing.expectEqual(pixels[1], colorAt(&image, .{ 6, -2, 5 }, front));
    try testing.expectEqual(@as(Color, @splat(0)), colorAt(&image, .{ 2, -6, 5 }, front));
    try testing.expectEqual(pixels[3], colorAt(&image, .{ 6 - 80, -6 + 16, 5 }, front));
    // From behind, right is the other way.
    try testing.expectEqual(pixels[1], colorAt(&image, .{ -6, -2, 5 }, .{ 0, 0, -1 }));
    // On faces up, the top is to the back.
    try testing.expectEqual(pixels[1], colorAt(&image, .{ 6, 9, 2 }, .{ 0, 1, 0 }));
    try testing.expectEqual(pixels[3], colorAt(&image, .{ -6, 9, 6 }, .{ 0, -1, 0 }));
    try testing.expectEqual(pixels[1], colorAt(&image, .{ 7, -2, -6 }, .{ 1, 0, 0 }));
    try testing.expectEqual(pixels[1], colorAt(&image, .{ 7, -2, 6 }, .{ -1, 0, 0 }));
    // Next to a clear texel the color stays, and only gets thinner.
    try testing.expectEqual(@as(Color, .{ 255, 0, 0, 128 }), colorAt(&image, .{ 2, -4, 5 }, front));

    // With many texels per voxel each of them counts.
    var fine: [64 * 32]Color = undefined;
    for (&fine, 0..) |*pixel, i| pixel.* = if (i % 2 == 0) .{ 255, 255, 255, 255 } else .{ 0, 0, 0, 255 };
    var small: Image = try .init(gpa, &fine, 64, 32, 7.5);
    defer small.deinit(gpa);
    try testing.expectEqual(.{ 8, 4 }, .{ small.width, small.height });
    for (0..10) |i| {
        const x: f32 = @floatFromInt(i);
        try testing.expectEqual(@as(Color, .{ 188, 188, 188, 255 }), colorAt(&small, .{ x, 0.7 * x, 5 }, front));
    }

    try testing.expectError(error.BadImage, Image.init(gpa, &pixels, 0, 2, 8));
    try testing.expectError(error.BadImage, Image.init(gpa, &pixels, 3, 2, 8));
    try testing.expectError(error.BadImage, Image.init(gpa, &pixels, 2, 2, 0));
    try testing.expectError(error.BadImage, Image.init(gpa, &pixels, 2, 2, std.math.nan(f32)));
}

fn colorAt(image: *const Image, point: [3]f32, normal: [3]f32) Color {
    var color: [1]Color = undefined;
    const paint = image.paint();
    _ = paint.colors(paint.context, 1, &.{point}, &.{normal}, &color);
    return color[0];
}
