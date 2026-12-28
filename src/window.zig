//! The values of a box of voxels side by side, for work that reads around points
//! between voxels.

const std = @import("std");
const picovdb = @import("picovdb.zig");
const codecs = @import("codec.zig");
const Block = @import("area.zig").Block;
const greater = picovdb.greater;
const lesser = picovdb.lesser;

const Four = @Vector(4, f32);

/// The value at a point between voxels, from the 4³ around it by a cubic spline
/// through them. `rows.row(x, y)` is four voxels along z, and `part` how far the
/// point is past the second voxel on each axis.
pub inline fn between(rows: anytype, part: Four, outside: f32, inside: f32) f32 {
    // Between voxels at the end of the band it is at the end too.
    const near: [4]Four = .{ rows.row(1, 1), rows.row(1, 2), rows.row(2, 1), rows.row(2, 2) };
    const low = lesser(4, lesser(4, near[0], near[1]), lesser(4, near[2], near[3]));
    const high = greater(4, greater(4, near[0], near[1]), greater(4, near[2], near[3]));
    if (low[1] >= outside and low[2] >= outside) return outside;
    if (high[1] <= inside and high[2] <= inside) return inside;
    // How much each of four values along an axis counts, for all axes. Both
    // sides of the point are worked out and added up in the same way, so that
    // rounding is the same for a mirrored solid.
    const rest = splat(1) - part;
    const weights: [4]Four = .{ outerWeight(part), innerWeight(part), innerWeight(rest), outerWeight(rest) };
    var by_x: [4]Four = undefined;
    inline for (&by_x, 0..) |*sum, x| {
        var by_y: [4]Four = undefined;
        inline for (&by_y, 0..) |*row, y| row.* = rows.row(x, y) * splat(weights[y][1]);
        sum.* = ((by_y[0] + by_y[3]) + (by_y[1] + by_y[2])) * splat(weights[x][0]);
    }
    const by_z = ((by_x[0] + by_x[3]) + (by_x[1] + by_x[2])) * Four{ weights[0][2], weights[1][2], weights[2][2], weights[3][2] };
    const value = (by_z[0] + by_z[3]) + (by_z[1] + by_z[2]);
    return if (value < inside) inside else if (value > outside) outside else value;
}

/// Returns how much a voxel next to the point counts on each axis. `part` is how
/// far the voxel is from the point, from 0 to 1.
inline fn innerWeight(part: Four) Four {
    return (splat(1.5) * part - splat(2.5)) * part * part + splat(1);
}

/// Returns how much the next voxel out counts, which is 1 + `part` from the
/// point.
inline fn outerWeight(part: Four) Four {
    return ((splat(-0.5) * part + splat(1)) * part - splat(0.5)) * part;
}

inline fn splat(v: f32) Four {
    return @splat(v);
}

/// The values of a leaf.
pub const Values = union(enum) {
    /// All of them are this one.
    all: f32,
    each: *const Block,
};

/// A box of at most so many voxels along each axis.
pub fn Window(comptime side: comptime_int) type {
    return struct {
        /// Where the first value is, and how many there are along each axis.
        first: [3]i32,
        size: [3]i32,
        values: [side * side * side]f32,

        const Self = @This();
        /// How far apart values are that are next to each other on each axis.
        pub const AWAY = [3]usize{ side * side, side, 1 };

        /// Starts one without values. It is too large to copy.
        pub fn init(self: *Self) void {
            self.first = @splat(0);
            self.size = @splat(0);
        }

        /// Takes the values of a box. If all are the same it returns that value,
        /// and has none. It has none either if the box is too long.
        /// `leaves.valuesOf(leaf)` tells what a leaf has.
        pub fn fill(self: *Self, low: [3]i32, high: [3]i32, leaves: anytype) ?f32 {
            self.first = low;
            self.size = @splat(0);
            for (low, high) |a, b| if (b - a >= side) return null;
            const mask = ~@as(i32, 7);
            var walk: picovdb.Walk = .init(.{ low[0] & mask, low[1] & mask, low[2] & mask }, .{ high[0] & mask, high[1] & mask, high[2] & mask }, null, 0, 8);
            switch (leaves.valuesOf(walk.at)) {
                .each => {},
                .all => |value| {
                    while (walk.next()) |leaf| {
                        if (!std.meta.eql(leaves.valuesOf(leaf), .{ .all = value })) break;
                    } else return value;
                    walk.at = walk.first;
                },
            }
            for (&self.size, low, high) |*size, a, b| size.* = b - a + 1;
            while (walk.next()) |leaf| {
                const values = leaves.valuesOf(leaf);
                var from: [3]usize = undefined;
                var to: [3]usize = undefined;
                var count: [3]usize = undefined;
                for (&from, &to, &count, leaf, low, high) |*a, *b, *c, v, least, most| {
                    a.* = @intCast(@max(least - v, 0));
                    b.* = @intCast(@max(v - least, 0));
                    c.* = @intCast(@min(most, v + 7) - @max(least, v) + 1);
                }
                for (0..count[0]) |x| for (0..count[1]) |y| {
                    const row = self.values[((to[0] + x) * side + to[1] + y) * side + to[2] ..][0..count[2]];
                    switch (values) {
                        .all => |value| @memset(row, value),
                        .each => |block| @memcpy(row, block[((from[0] + x) * 8 + from[1] + y) * 8 + from[2] ..][0..count[2]]),
                    }
                };
            }
            return null;
        }

        /// The 4³ values from a voxel on, taken from the leaves if they aren't
        /// here. For between.
        pub fn rowsAt(self: *Self, first: [3]i32, leaves: anytype) Rows {
            const is_here = for (first, self.first, self.size) |v, from, size| {
                if (v < from or v + 4 > from + size) break false;
            } else true;
            if (!is_here) if (self.fill(first, .{ first[0] + 3, first[1] + 3, first[2] + 3 }, leaves)) |value| {
                for (0..16) |row| self.values[(row / 4 * side + row % 4) * side ..][0..4].* = @splat(value);
            };
            return .{ .values = self.values[self.indexOf(first)..] };
        }

        pub fn indexOf(self: *const Self, ijk: [3]i32) usize {
            var at: usize = 0;
            for (ijk, self.first) |v, from| at = at * side + @as(usize, @intCast(v - from));
            return at;
        }

        pub const Rows = struct {
            values: []const f32,

            /// Four voxels along z.
            pub inline fn row(self: Rows, x: usize, y: usize) Four {
                return self.values[(x * side + y) * side ..][0..4].*;
            }
        };
    };
}

/// The leaves of a grid. It keeps the last ones that it unpacked.
pub const Leaves = struct {
    accessor: picovdb.Accessor,
    /// The leaf in each place, by its first voxel, and the value of all of it.
    known: [COUNT][3]i32,
    all: [COUNT]?f32,
    blocks: [COUNT]Block,

    /// Four along each axis, so that leaves next to each other don't share a place.
    const COUNT = 4 * 4 * 4;

    /// Starts without leaves. It is too large to copy.
    pub fn init(self: *Leaves, file: *const picovdb.File, grid: *const picovdb.Grid) void {
        self.accessor = .init(file, grid);
        self.known = @splat(@splat(1)); // no leaf starts there
    }

    pub fn valuesOf(self: *Leaves, leaf: [3]i32) Values {
        const place: usize = @intCast((leaf[0] >> 3 & 3) << 4 | (leaf[1] >> 3 & 3) << 2 | (leaf[2] >> 3 & 3));
        const block = &self.blocks[place];
        if (!std.mem.eql(i32, &self.known[place], &leaf)) {
            self.known[place] = leaf;
            const grid = self.accessor.grid;
            const file = self.accessor.file;
            const index = self.accessor.get(leaf);
            self.all[place] = if (self.accessor.leaf == picovdb.NONE) file.getValue(grid, index) else null;
            if (self.accessor.leaf != picovdb.NONE) switch (@as(picovdb.Format, @fromBackingInt(@intCast(grid.format)))) {
                _ => unreachable,
                inline else => |f| codecs.Codec(f).init(grid).unpack(file, &file.leaves.items[self.accessor.leaf], block),
            };
        }
        return if (self.all[place]) |value| .{ .all = value } else .{ .each = block };
    }
};
