//! Grids as the arrays that shaders bind: building them, and looking up
//! values. laze/gpu.json declares the arrays, and gen/gpu.zig has the structs.
//! file.zig reads and writes them as .pvdb files.

const std = @import("std");
const testing = std.testing;
const gpu = @import("gen/gpu.zig");

pub const Format = gpu.Format;
pub const Kind = gpu.Kind;
pub const Grid = gpu.Grid;
pub const Root = gpu.Root;
pub const Upper = gpu.Upper;
pub const Lower = gpu.Lower;
pub const Leaf = gpu.Leaf;
pub const MaskWord = gpu.MaskWord;

/// No node, no coarser grid, or no colors.
pub const NONE = std.math.maxInt(u32);

/// Where the values of the first grid start, in bytes. Value indices 0 and 1
/// stand for outside and inside, so no value has them.
pub const VALUES_START = 8;

pub const LEVEL_SET_HALF_WIDTH: f32 = 3.0;

/// The paint of a surface voxel: red, green and blue as sRGB, then alpha, which
/// says how much paint covers the voxel.
pub const Color = [4]u8;

/// One bit per slot of a node. Its masks are the state or value words.
pub const UpperMask = std.bit_set.Array(u32, 32 * 32 * 32);
pub const LowerMask = std.bit_set.Array(u32, 16 * 16 * 16);
pub const LeafMask = std.bit_set.Array(u32, 8 * 8 * 8);

pub fn formatSize(format: Format) u32 {
    return switch (format) {
        .u8 => 1,
        .u16, .f16 => 2,
        else => 4,
    };
}

/// The largest stored value, which stands for the end of a grid's range.
pub fn formatMax(format: Format) f32 {
    return switch (format) {
        .u8 => 255,
        .u16 => 65535,
        else => 1,
    };
}

/// The grids of a file.
pub const File = struct {
    /// The name of each grid of the file.
    names: std.ArrayList([]const u8) = .empty,
    /// The grids of the file at full resolution, in the order of names, then
    /// their coarser levels.
    grids: std.ArrayList(Grid) = .empty,
    roots: std.ArrayList(Root) = .empty,
    uppers: std.ArrayList(Upper) = .empty,
    lowers: std.ArrayList(Lower) = .empty,
    leaves: std.ArrayList(Leaf) = .empty,
    /// The values of every grid, each in its own format. The colors of a painted
    /// grid follow its values.
    values: std.ArrayListAligned(u8, .@"4") = .empty,

    pub fn deinit(self: *File, gpa: std.mem.Allocator) void {
        for (self.names.items) |name| gpa.free(name);
        inline for (comptime std.meta.fieldNames(File)) |name| @field(self, name).deinit(gpa);
    }

    /// The value at an index from Accessor.get.
    pub fn getValue(self: *const File, grid: *const Grid, index: u32) f32 {
        if (index < 2) return if (index == 1) grid.inside else grid.outside;
        const bytes = self.values.items;
        const stored: f32 = switch (@as(Format, @fromBackingInt(@intCast(grid.format)))) {
            .u8 => @floatFromInt(bytes[index]),
            .u16 => @floatFromInt(std.mem.bytesAsSlice(u16, bytes)[index]),
            .f16 => std.mem.bytesAsSlice(f16, bytes)[index],
            else => std.mem.bytesAsSlice(f32, bytes)[index],
        };
        return grid.value_min + stored * grid.value_scale;
    }

    /// The colors of a painted grid from an index of Accessor.surfaceIndex on.
    pub fn colorsFrom(self: *const File, grid: *const Grid, index: u32) []const Color {
        std.debug.assert(grid.colors != NONE);
        return std.mem.bytesAsSlice(Color, self.values.items)[grid.colors + index ..];
    }
};

/// What the values of a grid mean, and how they are stored.
pub const Values = struct {
    kind: Kind,
    format: Format,
    /// What a stored 0 stands for, and the largest integer or a stored 1.
    min: f32,
    max: f32,
    outside: f32,
    inside: f32,

    /// Values from min to max. A float format stores them as they are.
    pub fn init(kind: Kind, format: Format, min: f32, max: f32, outside: f32, inside: f32) Values {
        const integer = formatMax(format) > 1;
        return .{ .kind = kind, .format = format, .min = if (integer) min else 0, .max = if (integer) max else 1, .outside = outside, .inside = inside };
    }

    /// The values of a grid, for another one like it.
    pub fn of(grid: *const Grid) Values {
        const format: Format = @fromBackingInt(@intCast(grid.format));
        const max: f32 = @floatCast(grid.value_min + @as(f64, grid.value_scale) * formatMax(format));
        return .{ .kind = @fromBackingInt(@intCast(grid.kind)), .format = format, .min = grid.value_min, .max = max, .outside = grid.outside, .inside = grid.inside };
    }

    /// Distances of a narrow band, in voxels.
    pub fn distance(format: Format, half_width: f32) Values {
        return .init(.distance, format, -half_width, half_width, half_width, -half_width);
    }
};

/// Adds one grid to a file, depth first: an upper node, then its lower nodes
/// in slot order, each followed by its leaves in slot order. The values that
/// a node stores itself follow it, before its children. This order is what
/// makes a node's children and values one run each.
pub const Builder = struct {
    gpa: std.mem.Allocator,
    file: *File,
    values: Values,
    grid: Grid,
    /// Surface voxels so far.
    surface: u32 = 0,

    pub const Error = error{ OutOfMemory, GridTooLarge };

    pub fn init(gpa: std.mem.Allocator, file: *File, values: Values, bounds_min: [3]i32, bounds_max: [3]i32) Error!Builder {
        const used = @max(file.values.items.len, VALUES_START);
        try file.values.appendNTimes(gpa, 0, std.mem.alignForward(usize, used, 4) - file.values.items.len);
        return .{
            .gpa = gpa,
            .file = file,
            .values = values,
            .grid = .{
                .upper_start = try index(file.uppers.items.len),
                .upper_count = 0,
                .coarser = NONE,
                .format = @backingInt(values.format),
                .bounds_min = bounds_min,
                .value_min = values.min,
                .bounds_max = bounds_max,
                .value_scale = @floatCast((@as(f64, values.max) - values.min) / formatMax(values.format)),
                .outside = values.outside,
                .inside = values.inside,
                .kind = @backingInt(values.kind),
                .colors = NONE,
            },
        };
    }

    /// Adds an upper node. A slot with both bits set is a child, one with only
    /// the value bit has a value, and one with only the state bit is inside.
    pub fn upper(self: *Builder, origin: [3]i32, state: *const [1024]u32, value: *const [1024]u32) Error!void {
        const file = self.file;
        try file.roots.append(self.gpa, .{ .key = coordToKey(origin) });
        const node = try file.uppers.addOne(self.gpa);
        node.* = .{ .lower_base = try index(file.lowers.items.len), .tile_base = try self.nextValue(), .words = undefined };
        _ = setWords(&node.words, state, value);
        self.grid.upper_count += 1;
    }

    /// Adds the child in a slot of the last upper node.
    pub fn lower(self: *Builder, slot: u32, state: *const [128]u32, value: *const [128]u32) Error!void {
        const file = self.file;
        const node = try file.lowers.addOne(self.gpa);
        node.* = .{ .leaf_base = try index(file.leaves.items.len), .upper = try index(file.uppers.items.len - 1), .tile_base = try self.nextValue(), .slot = slot, .words = undefined };
        _ = setWords(&node.words, state, value);
    }

    /// Adds the child in a slot of the last lower node. A voxel with both bits
    /// set is a surface voxel, and one with only the state bit is inside.
    pub fn leaf(self: *Builder, slot: u32, state: *const [16]u32, value: *const [16]u32) Error!void {
        const file = self.file;
        const node = try file.leaves.addOne(self.gpa);
        node.* = .{ .surface_base = self.surface, .lower = try index(file.lowers.items.len - 1), .value_base = try self.nextValue(), .slot = slot, .words = undefined };
        self.surface = std.math.add(u32, self.surface, setWords(&node.words, state, value)) catch return error.GridTooLarge;
    }

    /// Stores the next value of the last node.
    pub fn append(self: *Builder, value: f32) Error!void {
        const values = &self.file.values;
        const min = self.values.min;
        const max = formatMax(self.values.format);
        const stored = (value - min) / (self.values.max - min) * max;
        // The middle of the range rounds up, so a distance keeps its sign.
        const integer = std.math.clamp(@round(stored), 0, max);
        switch (self.values.format) {
            .u8 => try values.append(self.gpa, @intFromFloat(integer)),
            .u16 => try values.appendSlice(self.gpa, std.mem.asBytes(&@as(u16, @intFromFloat(integer)))),
            .f16 => try values.appendSlice(self.gpa, std.mem.asBytes(&@as(f16, @floatCast(stored)))),
            else => try values.appendSlice(self.gpa, std.mem.asBytes(&stored)),
        }
    }

    /// Paints the surface voxels, once all values are stored. Returns room for
    /// their colors, in the order of the leaves and then of the voxels.
    pub fn paint(self: *Builder) Error![]Color {
        const values = &self.file.values;
        try values.appendNTimes(self.gpa, 0, std.mem.alignForward(usize, values.items.len, 4) - values.items.len);
        self.grid.colors = try index(values.items.len / 4);
        return std.mem.bytesAsSlice(Color, try values.addManyAsSlice(self.gpa, @as(usize, self.surface) * 4));
    }

    /// The index of the next value.
    pub fn nextValue(self: *const Builder) Error!u32 {
        return index(self.file.values.items.len / formatSize(self.values.format));
    }

    /// Adds the grid under a name.
    pub fn finish(self: *Builder, name: []const u8) Error!void {
        std.debug.assert(self.file.names.items.len == self.file.grids.items.len); // coarser levels come last
        try self.file.grids.append(self.gpa, self.grid);
        errdefer _ = self.file.grids.pop();
        const owned = try self.gpa.dupe(u8, name);
        errdefer self.gpa.free(owned);
        try self.file.names.append(self.gpa, owned);
    }

    fn index(n: usize) Error!u32 {
        return std.math.cast(u32, n) orelse error.GridTooLarge;
    }

    /// Returns the children of a node, or the surface voxels of a leaf.
    fn setWords(words: []MaskWord, state: []const u32, value: []const u32) u32 {
        var children: u32 = 0;
        var stored: u32 = 0;
        for (words, state, value) |*word, s, v| {
            word.* = .{ .state = s, .value = v, .counts = (children << 16) | stored };
            children += @popCount(s & v);
            stored += @popCount(if (words.len == 16) v else v & ~s);
        }
        return children;
    }
};

/// The children or surface voxels of a node, and the values it stores itself.
pub const Counts = struct { children: u32, values: u32 };

pub fn countWords(words: []const MaskWord) Counts {
    const last = words[words.len - 1];
    return .{
        .children = (last.counts >> 16) + @popCount(last.state & last.value),
        .values = (last.counts & 0xffff) + @popCount(if (words.len == 16) last.value else last.value & ~last.state),
    };
}

/// The active voxels of a leaf with the surface in their cell: the values at
/// its eight corners, from the voxel to its neighbours one up on each axis,
/// don't all have the same sign. `outside.valueAt` gives the values of voxels
/// that are not in the leaf.
pub fn surfaceVoxels(values: *const [512]f32, active: *const LeafMask, origin: [3]i32, outside: anytype) LeafMask {
    var surface: LeafMask = .empty;
    var it = active.iterator(.{});
    while (it.next()) |n| {
        const value = values[n];
        const ijk = slotOrigin(origin, @intCast(n), 0, 3);
        for (1..8) |corner| {
            const at = slotOrigin(ijk, @intCast(corner), 0, 1);
            const same_leaf = ((at[0] ^ origin[0]) | (at[1] ^ origin[1]) | (at[2] ^ origin[2])) & ~@as(i32, 7) == 0;
            const other = if (same_leaf) values[leafCoordToOffset(at)] else outside.valueAt(at);
            if ((value < 0) != (other < 0) or (value <= 0) != (other <= 0)) {
                surface.set(n);
                break;
            }
        }
    }
    return surface;
}

/// Looks up voxels, and remembers the nodes on the path to the last one.
pub const Accessor = struct {
    file: *const File,
    grid: *const Grid,
    key: [3]i32 = @splat(0),
    // Indices of the nodes that hold key, or NONE.
    upper: u32 = NONE,
    lower: u32 = NONE,
    leaf: u32 = NONE,

    pub const Result = struct {
        /// Where the value is: 0 leaf, 1 lower node, 2 upper node, 3 no node.
        level: u32,
        /// For File.getValue. 0 is outside, 1 is inside.
        index: u32,
    };

    pub fn init(file: *const File, grid: *const Grid) Accessor {
        return .{ .file = file, .grid = grid };
    }

    pub fn getValue(self: *Accessor, ijk: [3]i32) f32 {
        return self.file.getValue(self.grid, self.get(ijk).index);
    }

    pub fn get(self: *Accessor, ijk: [3]i32) Result {
        const moved = (ijk[0] ^ self.key[0]) | (ijk[1] ^ self.key[1]) | (ijk[2] ^ self.key[2]);
        if (moved & ~@as(i32, 7) != 0) self.leaf = NONE;
        if (moved & ~@as(i32, 127) != 0) self.lower = NONE;
        if (moved & ~@as(i32, 4095) != 0) self.upper = NONE;
        self.key = ijk;

        if (self.leaf == NONE) {
            if (self.lower == NONE) {
                if (self.upper == NONE) self.upper = self.findUpper(ijk) orelse return .{ .level = 3, .index = 0 };
                const upper = &self.file.uppers.items[self.upper];
                self.lower = switch (find(&upper.words, upperCoordToOffset(ijk), upper.lower_base, upper.tile_base)) {
                    .child => |child| child,
                    .index => |index| return .{ .level = 2, .index = index },
                };
            }
            const lower = &self.file.lowers.items[self.lower];
            self.leaf = switch (find(&lower.words, lowerCoordToOffset(ijk), lower.leaf_base, lower.tile_base)) {
                .child => |child| child,
                .index => |index| return .{ .level = 1, .index = index },
            };
        }
        const leaf = &self.file.leaves.items[self.leaf];
        const n = leafCoordToOffset(ijk);
        const word = leaf.words[n >> 5];
        const bit = @as(u32, 1) << @intCast(n & 31);
        if (word.value & bit == 0) return .{ .level = 0, .index = @intFromBool(word.state & bit != 0) };
        return .{ .level = 0, .index = leaf.value_base + (word.counts & 0xffff) + @popCount(word.value & (bit - 1)) };
    }

    /// The index of the last voxel among the surface voxels of its grid, or
    /// null if it is not one of them.
    pub fn surfaceIndex(self: *const Accessor) ?u32 {
        if (self.leaf == NONE) return null;
        const leaf = &self.file.leaves.items[self.leaf];
        const n = leafCoordToOffset(self.key);
        const word = leaf.words[n >> 5];
        const bit = @as(u32, 1) << @intCast(n & 31);
        const surface = word.value & word.state;
        if (surface & bit == 0) return null;
        return leaf.surface_base + (word.counts >> 16) + @popCount(surface & (bit - 1));
    }

    fn findUpper(self: *const Accessor, ijk: [3]i32) ?u32 {
        const key = coordToKey(ijk);
        for (self.file.roots.items[self.grid.upper_start..][0..self.grid.upper_count], self.grid.upper_start..) |root, i| {
            if (std.mem.eql(u32, &root.key, &key)) return @intCast(i);
        }
        return null;
    }

    /// What slot n of an upper or lower node holds.
    fn find(words: []const MaskWord, n: u32, child_base: u32, tile_base: u32) union(enum) { child: u32, index: u32 } {
        const word = words[n >> 5];
        const bit = @as(u32, 1) << @intCast(n & 31);
        if (word.value & bit == 0) return .{ .index = @intFromBool(word.state & bit != 0) };
        if (word.state & bit == 0) return .{ .index = tile_base + (word.counts & 0xffff) + @popCount(word.value & ~word.state & (bit - 1)) };
        return .{ .child = child_base + (word.counts >> 16) + @popCount(word.value & word.state & (bit - 1)) };
    }
};

/// The key of the upper node that holds a voxel.
pub fn coordToKey(ijk: [3]i32) [2]u32 {
    const iu = @as(u32, @bitCast(ijk[0])) >> 12;
    const ju = @as(u32, @bitCast(ijk[1])) >> 12;
    const ku = @as(u32, @bitCast(ijk[2])) >> 12;
    return .{ ku | (ju << 21), (iu << 10) | (ju >> 11) };
}

/// The first voxel of the upper node with a key.
pub fn keyToCoord(key: [2]u32) [3]i32 {
    return .{
        @bitCast((key[1] >> 10) << 12),
        @bitCast(((key[0] >> 21) | ((key[1] & 0x3ff) << 11)) << 12),
        @bitCast((key[0] & 0x1fffff) << 12),
    };
}

/// The offset of a voxel in its leaf.
pub fn leafCoordToOffset(ijk: [3]i32) u32 {
    return slotOf(ijk, 0, 3);
}

/// The slot of a voxel in its lower node.
pub fn lowerCoordToOffset(ijk: [3]i32) u32 {
    return slotOf(ijk, 3, 4);
}

/// The slot of a voxel in its upper node.
pub fn upperCoordToOffset(ijk: [3]i32) u32 {
    return slotOf(ijk, 7, 5);
}

/// z counts fastest, then y, then x.
fn slotOf(ijk: [3]i32, comptime child_bits: u5, comptime bits: u5) u32 {
    var slot: u32 = 0;
    for (ijk) |v| slot = (slot << bits) | ((@as(u32, @bitCast(v)) >> child_bits) & ((1 << bits) - 1));
    return slot;
}

/// The first voxel of a slot, from the first voxel of its node.
pub fn slotOrigin(origin: [3]i32, slot: u32, comptime child_bits: u5, comptime bits: u5) [3]i32 {
    const mask = (1 << bits) - 1;
    return .{
        origin[0] + @as(i32, @intCast(((slot >> (2 * bits)) & mask) << child_bits)),
        origin[1] + @as(i32, @intCast(((slot >> bits) & mask) << child_bits)),
        origin[2] + @as(i32, @intCast((slot & mask) << child_bits)),
    };
}

test "keys and slots hold any coordinate" {
    for ([_][3]i32{ .{ 0, 0, 0 }, .{ -4096, 4096, -8192 }, .{ std.math.minInt(i32), std.math.maxInt(i32) - 4095, 1 << 30 } }) |origin| {
        try testing.expectEqual(origin, keyToCoord(coordToKey(origin)));
        const ijk = [3]i32{ origin[0] + 4000, origin[1] + 300, origin[2] + 77 };
        try testing.expectEqual(coordToKey(origin), coordToKey(ijk));
        const lower = slotOrigin(origin, upperCoordToOffset(ijk), 7, 5);
        const leaf = slotOrigin(lower, lowerCoordToOffset(ijk), 3, 4);
        try testing.expectEqual(ijk, slotOrigin(leaf, leafCoordToOffset(ijk), 0, 3));
    }
    try testing.expectEqual(@as(u32, 1), upperCoordToOffset(.{ 0, 0, 128 }));
    try testing.expectEqual(@as(u32, 32767), upperCoordToOffset(.{ -1, -1, -1 }));
}

/// A grid with a value of its own in every kind of place. The value at a
/// voxel is a function of where it is stored.
fn testGrid(gpa: std.mem.Allocator, file: *File, format: Format, origin: [3]i32) !void {
    var builder: Builder = try .init(gpa, file, .distance(format, 3), .{ 0, 0, 0 }, .{ 4095, 4095, 4095 });
    // Slots 0 and 2 of the upper are constant, 1 and 40 are lowers, and 3 is inside.
    var upper_state: [1024]u32 = @splat(0);
    var upper_value: [1024]u32 = @splat(0);
    upper_state[0] = 0b1010;
    upper_value[0] = 0b0111;
    upper_state[1] = 1 << 8;
    upper_value[1] = 1 << 8;
    try builder.upper(origin, &upper_state, &upper_value);
    try builder.append(0.25);
    try builder.append(0.5);
    for ([_]u32{ 1, 40 }) |slot| {
        // Slots 5 and 200 are constant, 4 and 6 are leaves, and 7 is inside.
        var state: [128]u32 = @splat(0);
        var value: [128]u32 = @splat(0);
        state[0] = 0b1101 << 4;
        value[0] = 0b0111 << 4;
        value[6] = 1 << 8;
        try builder.lower(slot, &state, &value);
        try builder.append(1);
        try builder.append(1.25);
        for ([_]u32{ 4, 6 }) |leaf_slot| {
            // Voxels 0 and 33 are stored, 33 is on the surface, and 1 is inside.
            var leaf_state: [16]u32 = @splat(0);
            var leaf_value: [16]u32 = @splat(0);
            leaf_state[0] = 0b10;
            leaf_value[0] = 0b01;
            leaf_state[1] = 0b10;
            leaf_value[1] = 0b10;
            try builder.leaf(leaf_slot, &leaf_state, &leaf_value);
            try builder.append(-1.5);
            try builder.append(if (slot == 40 and leaf_slot == 6) -2 else -1.75);
        }
    }
    try builder.finish("test");
}

test "constant slots, leaves, and implicit voxels each read their own value" {
    const gpa = testing.allocator;
    var file: File = .{};
    defer file.deinit(gpa);
    // The second grid starts where the first one ends, in another format.
    const origin = [3]i32{ -4096, 0, 4096 };
    for ([_]Format{ .u8, .f32, .f16, .u16 }) |format| try testGrid(gpa, &file, format, origin);

    const lower = slotOrigin(origin, 40, 7, 5);
    const leaf = slotOrigin(lower, 6, 3, 4);
    for (file.grids.items, 0..) |*grid, i| {
        var accessor: Accessor = .init(&file, grid);
        const tolerance: f32 = if (i == 0) 3.01 / 255.0 else 1e-4; // half a u8 step
        for ([_]struct { [3]i32, u32, f32 }{
            .{ origin, 2, 0.25 },
            .{ slotOrigin(origin, 2, 7, 5), 2, 0.5 },
            .{ slotOrigin(origin, 3, 7, 5), 2, -3 },
            .{ slotOrigin(origin, 4, 7, 5), 2, 3 },
            .{ slotOrigin(lower, 5, 3, 4), 1, 1 },
            .{ slotOrigin(lower, 200, 3, 4), 1, 1.25 },
            .{ slotOrigin(lower, 7, 3, 4), 1, -3 },
            .{ slotOrigin(slotOrigin(lower, 4, 3, 4), 33, 0, 3), 0, -1.75 },
            .{ slotOrigin(leaf, 0, 0, 3), 0, -1.5 },
            .{ slotOrigin(leaf, 33, 0, 3), 0, -2 },
            .{ slotOrigin(leaf, 1, 0, 3), 0, -3 },
            .{ slotOrigin(leaf, 2, 0, 3), 0, 3 },
            .{ .{ 5000, 5000, 5000 }, 3, 3 },
        }) |case| {
            const ijk, const level, const value = case;
            try testing.expectEqual(level, accessor.get(ijk).level);
            try testing.expectApproxEqAbs(value, accessor.getValue(ijk), tolerance);
        }
        // Surface voxels count per grid.
        try testing.expectEqual(@as(?u32, null), accessor.surfaceIndex());
        _ = accessor.get(slotOrigin(leaf, 33, 0, 3));
        try testing.expectEqual(@as(?u32, 3), accessor.surfaceIndex());
        _ = accessor.get(slotOrigin(leaf, 0, 0, 3));
        try testing.expectEqual(@as(?u32, null), accessor.surfaceIndex());
    }
}

test "surface voxels are the cells that the surface passes through" {
    // A tilted plane, near enough to the leaf to cut it and its neighbours.
    const Plane = struct {
        offset: f32,
        pub fn valueAt(self: @This(), ijk: [3]i32) f32 {
            return @as(f32, @floatFromInt(ijk[0])) + 0.5 * @as(f32, @floatFromInt(ijk[1])) - 0.25 * @as(f32, @floatFromInt(ijk[2])) - self.offset;
        }
    };
    // The leaves on both sides of zero have neighbours with the other sign.
    for ([_][3]i32{ .{ 0, 0, 0 }, .{ -8, -8, -8 }, .{ -8, 0, 16 }, .{ 4088, -4096, -8 } }) |origin| {
        for ([_][3]i32{ .{ 4, 4, 4 }, .{ 7, 7, 7 }, .{ 0, 0, 0 } }) |through| {
            var plane: Plane = .{ .offset = 0 };
            plane.offset = plane.valueAt(.{ origin[0] + through[0], origin[1] + through[1], origin[2] + through[2] }) + 0.1;
            var values: [512]f32 = undefined;
            for (&values, 0..) |*value, n| value.* = plane.valueAt(slotOrigin(origin, @intCast(n), 0, 3));
            const surface = surfaceVoxels(&values, &.full, origin, plane);
            for (0..512) |n| {
                const ijk = slotOrigin(origin, @intCast(n), 0, 3);
                var inside: u32 = 0;
                for (0..8) |corner| inside += @intFromBool(plane.valueAt(slotOrigin(ijk, @intCast(corner), 0, 1)) < 0);
                try testing.expectEqual(inside != 0 and inside != 8, surface.isSet(n));
            }
        }
    }
}

test "integer formats keep the sign of a distance" {
    const gpa = testing.allocator;
    for ([_]Format{ .u8, .u16 }) |format| {
        for ([_]f32{ 3, 2.7, 5, 0.1 }) |half_width| {
            var file: File = .{};
            defer file.deinit(gpa);
            var builder: Builder = try .init(gpa, &file, .distance(format, half_width), .{ 0, 0, 0 }, .{ 0, 0, 0 });
            const first = try builder.nextValue();
            const step = 2 * half_width / formatMax(format);
            for ([_]f32{ 0, 0.01 * step, -0.01 * step, half_width, -half_width, 2 * half_width }) |value| try builder.append(value);
            try testing.expect(file.getValue(&builder.grid, first) > 0);
            try testing.expect(file.getValue(&builder.grid, first + 1) > 0);
            try testing.expect(file.getValue(&builder.grid, first + 2) < 0);
            try testing.expectApproxEqRel(half_width, file.getValue(&builder.grid, first + 3), 1e-6);
            try testing.expectApproxEqRel(-half_width, file.getValue(&builder.grid, first + 4), 1e-6);
            try testing.expectApproxEqRel(half_width, file.getValue(&builder.grid, first + 5), 1e-6);
        }
    }
}
