//! The voxels of a leaf, many at a time: their values as distances and back,
//! and which of them the surface passes through.

const std = @import("std");
const picovdb = @import("picovdb.zig");
const Format = picovdb.Format;
const Stored = picovdb.Stored;
const Leaf = picovdb.Leaf;
const lesser = picovdb.lesser;
const greater = picovdb.greater;

/// Which voxels of a leaf are below zero, at or below zero, and stored. One
/// word per x, with 8 bits per y.
pub const Planes = struct {
    negative: [8]u64,
    not_positive: [8]u64,
    stored: [8]u64,

    pub const outside: Planes = .{ .negative = @splat(0), .not_positive = @splat(0), .stored = @splat(0) };
    pub const inside: Planes = .{ .negative = @splat(~@as(u64, 0)), .not_positive = @splat(~@as(u64, 0)), .stored = @splat(0) };

    /// Those of distances that all count as stored.
    pub fn of(values: *const [512]f32) Planes {
        const zero: @Vector(8, f32) = @splat(0);
        var planes: Planes = .{ .negative = @splat(0), .not_positive = @splat(0), .stored = @splat(~@as(u64, 0)) };
        for (0..64) |row| {
            const distances: @Vector(8, f32) = values[row * 8 ..][0..8].*;
            const shift: u6 = @intCast(row % 8 * 8);
            planes.negative[row / 8] |= @as(u64, bitsOf(distances < zero)) << shift;
            planes.not_positive[row / 8] |= @as(u64, bitsOf(distances <= zero)) << shift;
        }
        return planes;
    }

    /// How many voxels are stored.
    pub fn count(self: *const Planes) u32 {
        var sum: u32 = 0;
        for (self.stored) |plane| sum += @popCount(plane);
        return sum;
    }

    /// The voxels that are stored and have the surface in their cell, from the
    /// planes of the leaf and its neighbors one up: z counts fastest, then y,
    /// then x.
    pub fn surface(near: *const [8]*const Planes) [8]u64 {
        var negative: [8]*const [8]u64 = undefined;
        var not_positive: [8]*const [8]u64 = undefined;
        for (near, &negative, &not_positive) |planes, *a, *b| {
            a.* = &planes.negative;
            b.* = &planes.not_positive;
        }
        var voxels: [8]u64 = undefined;
        for (&voxels, near[0].stored, 0..) |*plane, stored, x| plane.* = stored & (crossing(&negative, x) | crossing(&not_positive, x));
        return voxels;
    }

    /// The words of a leaf with these surface voxels, and how many it has.
    pub fn words(self: *const Planes, on_surface: *const [8]u64) struct { [16]picovdb.MaskWord, picovdb.Counts } {
        var leaf: [16]picovdb.MaskWord = undefined;
        var counts: picovdb.Counts = .{ .children = 0, .values = 0 };
        for (&leaf, 0..) |*word, w| {
            const shift: u6 = @intCast(w % 2 * 32);
            const stored: u32 = @truncate(self.stored[w / 2] >> shift);
            const below: u32 = @truncate(self.negative[w / 2] >> shift);
            const crossed: u32 = @truncate(on_surface[w / 2] >> shift);
            word.* = .{ .state = (below & ~stored) | crossed, .value = stored, .counts = counts.children << 16 | counts.values };
            counts.children += @popCount(crossed);
            counts.values += @popCount(stored);
        }
        return .{ leaf, counts };
    }

    /// The side that all voxels are on if none is stored, or null.
    pub fn side(self: *const Planes) ?enum { outside, inside } {
        const first = self.negative[0];
        if (first != 0 and first != ~@as(u64, 0)) return null;
        if (!std.mem.allEqual(u64, &self.negative, first) or !std.mem.allEqual(u64, &self.stored, 0)) return null;
        return if (first == 0) .outside else .inside;
    }
};

/// The voxels of a leaf that have a value.
pub fn storedOf(leaf: *const Leaf) [8]u64 {
    var planes: [8]u64 = undefined;
    for (&planes, 0..) |*plane, x| plane.* = leaf.words[2 * x].value | @as(u64, leaf.words[2 * x + 1].value) << 32;
    return planes;
}

/// The surface voxels of a leaf.
pub fn surfaceOf(leaf: *const Leaf) [8]u64 {
    var planes: [8]u64 = undefined;
    for (&planes, 0..) |*plane, x| {
        const a = leaf.words[2 * x];
        const b = leaf.words[2 * x + 1];
        plane.* = (a.state & a.value) | @as(u64, b.state & b.value) << 32;
    }
    return planes;
}

/// Values of a format as distances, and back.
pub fn Codec(comptime f: Format) type {
    return struct {
        values: picovdb.Values,
        min: f32,
        scale: f32,
        outside: f32,
        inside: f32,

        const Self = @This();

        pub fn init(grid: *const picovdb.Grid) Self {
            return .{ .values = .of(grid), .min = grid.value_min, .scale = grid.value_scale, .outside = grid.outside, .inside = grid.inside };
        }

        pub fn store(self: *const Self, comptime n: comptime_int, values: @Vector(n, f32)) @Vector(n, Stored(f)) {
            // Floats can hold more than the band. Integers stop at its ends.
            return self.values.store(f, n, lesser(n, greater(n, values, @splat(self.inside)), @splat(self.outside)));
        }

        pub fn load(self: *const Self, comptime n: comptime_int, stored: @Vector(n, Stored(f))) @Vector(n, f32) {
            const Many = @Vector(n, f32);
            const values: Many = if (@typeInfo(Stored(f)) == .float) @floatCast(stored) else @floatFromInt(stored);
            return @as(Many, @splat(self.min)) + values * @as(Many, @splat(self.scale));
        }

        /// All values of a leaf.
        pub fn unpack(self: *const Self, file: *const picovdb.File, leaf: *const Leaf, out: *[512]f32) void {
            const stored = file.valuesAs(f, leaf.value_base, picovdb.countWords(&leaf.words).values);
            var next: usize = 0;
            for (leaf.words, 0..) |word, w| {
                for (0..4) |y| {
                    const row = out[w * 32 + y * 8 ..][0..8];
                    const state: u8 = @truncate(word.state >> @intCast(y * 8));
                    var bits: u8 = @truncate(word.value >> @intCast(y * 8));
                    // Most rows have all values or none.
                    if (bits == 0xff) {
                        row.* = self.load(8, stored[next..][0..8].*);
                        next += 8;
                        continue;
                    }
                    row.* = @select(f32, @as(@Vector(8, bool), @bitCast(state)), @as(@Vector(8, f32), @splat(self.inside)), @as(@Vector(8, f32), @splat(self.outside)));
                    while (bits != 0) : (bits &= bits - 1) {
                        row[@ctz(bits)] = self.load(1, .{stored[next]})[0];
                        next += 1;
                    }
                }
            }
        }

        /// All values of a leaf that has these planes, and its values from `first` on.
        pub fn unpackPlanes(self: *const Self, file: *const picovdb.File, planes: *const Planes, first: u32, out: *[512]f32) void {
            var next = first;
            for (planes.stored, planes.negative, 0..) |stored, negative, x| {
                for (out[x * 64 ..][0..64], 0..) |*value, n| value.* = if (negative >> @intCast(n) & 1 != 0) self.inside else self.outside;
                var bits = stored;
                while (bits != 0) : (bits &= bits - 1) {
                    out[x * 64 + @ctz(bits)] = self.load(1, file.valuesAs(f, next, 1)[0..1].*)[0];
                    next += 1;
                }
            }
        }

        pub fn planesOf(self: *const Self, file: *const picovdb.File, leaf: *const Leaf) Planes {
            const stored = file.valuesAs(f, leaf.value_base, picovdb.countWords(&leaf.words).values);
            var planes: Planes = .{ .negative = undefined, .not_positive = undefined, .stored = storedOf(leaf) };
            var next: usize = 0;
            for (0..8) |x| {
                const state = leaf.words[2 * x].state | @as(u64, leaf.words[2 * x + 1].state) << 32;
                var negative = state & ~planes.stored[x];
                var not_positive = negative;
                var bits = planes.stored[x];
                while (bits != 0) : (bits &= bits - 1) {
                    const value = self.load(1, .{stored[next]})[0];
                    next += 1;
                    if (value < 0) negative |= bits & -%bits;
                    if (value <= 0) not_positive |= bits & -%bits;
                }
                planes.negative[x] = negative;
                planes.not_positive[x] = not_positive;
            }
            return planes;
        }

        pub const Packed = struct {
            planes: Planes,
            /// The voxels that have another value than before.
            moved: [8]u64,
            /// How many values are stored.
            count: u32,
        };

        /// Packs the values of a leaf. Those that are stored go to `out`. Voxels at
        /// the ends of the band only keep their side.
        pub fn pack(self: *const Self, before: *const [512]f32, after: *const [512]f32, out: *[512]Stored(f)) Packed {
            const Eight = @Vector(8, f32);
            const outside: Eight = @splat(self.outside);
            const inside: Eight = @splat(self.inside);
            var leaf: Packed = undefined;
            var count: u32 = 0;
            for (0..8) |x| {
                var negative: u64 = 0;
                var not_positive: u64 = 0;
                var stored: u64 = 0;
                var moved: u64 = 0;
                for (0..8) |y| {
                    const n = x * 64 + y * 8;
                    const was: Eight = before[n..][0..8].*;
                    const is: Eight = after[n..][0..8].*;
                    const values: [8]Stored(f) = self.store(8, is);
                    // What a shader will read.
                    const seen = self.load(8, values);
                    const is_out = bitsOf(is >= outside) | bitsOf(seen >= outside);
                    const is_in = (bitsOf(is <= inside) | bitsOf(seen <= inside)) & ~is_out;
                    const is_stored = ~(is_out | is_in);
                    const shift: u6 = @intCast(y * 8);
                    negative |= @as(u64, is_in | (is_stored & bitsOf(seen < @as(Eight, @splat(0))))) << shift;
                    not_positive |= @as(u64, is_in | (is_stored & bitsOf(seen <= @as(Eight, @splat(0))))) << shift;
                    stored |= @as(u64, is_stored) << shift;
                    moved |= @as(u64, (is_out & bitsOf(was != outside)) | (is_in & bitsOf(was != inside)) | (is_stored & bitsOf(was != seen))) << shift;
                    if (is_stored == 0xff) {
                        out[count..][0..8].* = values;
                        count += 8;
                        continue;
                    }
                    var bits = is_stored;
                    while (bits != 0) : (bits &= bits - 1) {
                        out[count] = values[@ctz(bits)];
                        count += 1;
                    }
                }
                leaf.planes.negative[x] = negative;
                leaf.planes.not_positive[x] = not_positive;
                leaf.planes.stored[x] = stored;
                leaf.moved[x] = moved;
            }
            leaf.count = count;
            return leaf;
        }
    };
}

fn bitsOf(values: @Vector(8, bool)) u8 {
    return @bitCast(values);
}

/// The voxels of a plane whose eight corners are not all alike, from a bit per
/// voxel of the leaf and its neighbors one up.
fn crossing(near: *const [8]*const [8]u64, plane: usize) u64 {
    const last_z = 0x8080808080808080;
    var all: u64 = ~@as(u64, 0);
    var any: u64 = 0;
    for (0..2) |dx| {
        const at = (plane + dx) & 7;
        const leaves = near[(plane + dx) / 8 * 4 ..][0..4];
        const here = leaves[0][at];
        const up_y = here >> 8 | leaves[2][at] << 56;
        const above_z = leaves[1][at];
        const above_yz = above_z >> 8 | leaves[3][at] << 56;
        for ([_][2]u64{ .{ here, above_z }, .{ up_y, above_yz } }) |row| {
            const up_z = (row[0] >> 1 & ~@as(u64, last_z)) | (row[1] << 7 & last_z);
            all &= row[0] & up_z;
            any |= row[0] | up_z;
        }
    }
    return any & ~all;
}
