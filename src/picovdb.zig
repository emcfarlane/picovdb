//! Grids as the arrays that shaders bind: building them, and looking up
//! values. laze/gpu.json declares the arrays, and gen/gpu.zig has the structs.
//! file.zig reads and writes them as .pvdb files.

const std = @import("std");
const builtin = @import("builtin");
const testing = std.testing;
const gpu = @import("gen/gpu.zig");
const codec = @import("codec.zig");
const pvdb = @import("gen/file.zig");

pub const Format = gpu.Format;
pub const Kind = gpu.Kind;
pub const Grid = gpu.Grid;
pub const Root = gpu.Root;
pub const Upper = gpu.Upper;
pub const Lower = gpu.Lower;
pub const Leaf = gpu.Leaf;
pub const MaskWord = gpu.MaskWord;
/// Which voxels a channel has values for.
pub const Voxels = pvdb.Voxels;

/// No node, no coarser grid, or no colors.
pub const NONE = std.math.maxInt(u32);

/// The lesser of each two. @min also looks for floats that aren't numbers, and
/// wasm has no instruction for that: smoothing took three times as long.
pub inline fn lesser(comptime n: comptime_int, a: @Vector(n, f32), b: @Vector(n, f32)) @Vector(n, f32) {
    return if (comptime builtin.target.cpu.arch.isWasm()) @select(f32, a < b, a, b) else @min(a, b);
}

/// The greater of each two, like lesser.
pub inline fn greater(comptime n: comptime_int, a: @Vector(n, f32), b: @Vector(n, f32)) @Vector(n, f32) {
    return if (comptime builtin.target.cpu.arch.isWasm()) @select(f32, a > b, a, b) else @max(a, b);
}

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

/// A value as a format stores it.
pub fn Stored(comptime format: Format) type {
    return switch (format) {
        .u8 => u8,
        .u16 => u16,
        .f16 => f16,
        .f32 => f32,
        _ => unreachable,
    };
}

/// What a grid has for its voxels besides the shape and the colors, such as
/// the paint of another program. The bytes are kept as they are.
pub const Channel = struct {
    /// The index of the grid. Coarser levels have channels of their own.
    grid: u32,
    name: []const u8,
    on: Voxels,
    format: Format,
    /// Numbers per voxel.
    components: u8,
    min: f32 = 0,
    max: f32 = 1,
    outside: f32 = 0,
    inside: f32 = 0,
    /// The value index of the grid that the data starts at. Data of surface
    /// voxels starts at the first one of the grid.
    first: u32 = 0,
    data: std.ArrayListAligned(u8, .@"4") = .empty,

    /// Bytes per voxel.
    pub fn size(self: *const Channel) u32 {
        return formatSize(self.format) * self.components;
    }

    pub fn deinit(self: *Channel, gpa: std.mem.Allocator) void {
        gpa.free(self.name);
        self.data.deinit(gpa);
    }

    /// The same channel of another grid, without data.
    pub fn like(self: *const Channel, gpa: std.mem.Allocator, grid: usize, first: u32) Builder.Error!Channel {
        var channel = self.*;
        channel.grid = std.math.cast(u32, grid) orelse return error.GridTooLarge;
        channel.first = if (self.on == .active) first else 0;
        channel.data = .empty;
        channel.name = try gpa.dupe(u8, self.name);
        return channel;
    }

    /// The bytes of a run of voxels, by value index or index among the surface voxels.
    pub fn run(self: *const Channel, start: u32, count: u32) []u8 {
        const bytes = self.size();
        return self.data.items[@as(usize, start - self.first) * bytes ..][0 .. @as(usize, count) * bytes];
    }
};

/// Columns of a page along each axis: -1 to 129 of its tile. So the slope at the
/// sides of a tile is known without the tiles next to it.
pub const PAGE_COLUMNS = 131;
/// Heights of a page.
pub const PAGE = PAGE_COLUMNS * PAGE_COLUMNS;

/// The lowest and the highest height of the columns 0 to 128 of a page.
pub fn rangeOf(page: *const [PAGE]u16) [2]u16 {
    const Row = @Vector(PAGE_COLUMNS - 2, u16);
    var lowest: Row = @splat(std.math.maxInt(u16));
    var highest: Row = @splat(0);
    for (1..PAGE_COLUMNS - 1) |z| {
        const row: Row = page[z * PAGE_COLUMNS + 1 ..][0 .. PAGE_COLUMNS - 2].*;
        lowest = @min(lowest, row);
        highest = @max(highest, row);
    }
    return .{ @reduce(.Min, lowest), @reduce(.Max, highest) };
}

/// A tile in the table of a level of heights.
pub const Tile = extern struct {
    /// Its page in File.heights, or NONE if the level doesn't have it.
    page: u32 = NONE,
    /// The lowest and the highest stored height of its columns 0 to 128.
    lowest: u16 = 0,
    highest: u16 = 0,
};

/// The tiles in the bounds of a level of heights, row by row, x first.
pub const Tiles = struct {
    /// The first one along x and z, counted in tiles.
    first: [2]i32,
    width: u32,
    depth: u32,

    /// How many a level can have.
    const MOST = 1 << 22;
    /// The furthest from 0 that bounds can be.
    pub const FURTHEST = 1 << 30;

    /// Null if no level of heights can have these bounds.
    pub fn of(bounds_min: [3]i32, bounds_max: [3]i32) ?Tiles {
        for (bounds_min, bounds_max) |min, max| if (min > max or min < -FURTHEST or max > FURTHEST) return null;
        const first = [2]i32{ bounds_min[0] >> 7, bounds_min[2] >> 7 };
        const tiles: Tiles = .{ .first = first, .width = @intCast((bounds_max[0] >> 7) - first[0] + 1), .depth = @intCast((bounds_max[2] >> 7) - first[1] + 1) };
        return if (@as(u64, tiles.width) * tiles.depth > MOST) null else tiles;
    }

    pub fn count(self: Tiles) usize {
        return @as(usize, self.width) * self.depth;
    }

    /// The first cell of a tile along x and z, by its place in the table.
    pub fn cellOf(self: Tiles, index: usize) [2]i32 {
        return .{ (self.first[0] + @as(i32, @intCast(index % self.width))) * 128, (self.first[1] + @as(i32, @intCast(index / self.width))) * 128 };
    }

    /// The place in the table of the tile that has a cell, or null if it is not in the bounds.
    pub fn find(self: Tiles, x: i32, z: i32) ?usize {
        const column = @as(i64, x >> 7) - self.first[0];
        const row = @as(i64, z >> 7) - self.first[1];
        if (column < 0 or row < 0 or column >= self.width or row >= self.depth) return null;
        return @as(usize, @intCast(row)) * self.width + @as(usize, @intCast(column));
    }
};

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
    /// The further channels of each grid. All levels of a grid have the same ones.
    channels: std.ArrayList(Channel) = .empty,
    /// The stored heights of a grid of heights, a page for each tile. Only the
    /// tables in the values say which tile has which. Shaders read them from
    /// textures.
    heights: std.ArrayList(u16) = .empty,

    pub fn deinit(self: *File, gpa: std.mem.Allocator) void {
        for (self.names.items) |name| gpa.free(name);
        for (self.channels.items) |*channel| channel.deinit(gpa);
        inline for (comptime std.meta.fieldNames(File)) |name| @field(self, name).deinit(gpa);
    }

    /// Removes what was added since a copy of it was made, other than names.
    pub fn takeBack(self: *File, gpa: std.mem.Allocator, before: *const File) void {
        while (self.channels.items.len > before.channels.items.len) {
            var channel = self.channels.pop().?;
            channel.deinit(gpa);
        }
        inline for (.{ "grids", "roots", "uppers", "lowers", "leaves", "values", "heights" }) |array| {
            @field(self, array).shrinkRetainingCapacity(@field(before, array).items.len);
        }
        for (self.grids.items) |*grid| {
            if (grid.coarser != NONE and grid.coarser >= self.grids.items.len) grid.coarser = NONE;
        }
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

    /// The stored values of a run, which has to be in this format.
    pub fn valuesAs(self: *const File, comptime format: Format, first: u32, count: u32) []Stored(format) {
        const size = @sizeOf(Stored(format));
        return @alignCast(std.mem.bytesAsSlice(Stored(format), self.values.items[@as(usize, first) * size ..][0 .. @as(usize, count) * size]));
    }

    /// The colors of a run of surface voxels of a painted grid, by index of
    /// Accessor.surfaceIndex.
    pub fn colorsOf(self: *const File, grid: *const Grid, start: u32, count: u32) []Color {
        std.debug.assert(grid.colors != NONE);
        return std.mem.bytesAsSlice(Color, self.values.items[(@as(usize, grid.colors) + start) * 4 ..][0 .. @as(usize, count) * 4]);
    }

    /// Adds a level of heights without any tiles, and returns its table. Its
    /// bounds have to be those that Tiles.of takes. Tables move when another
    /// one is added.
    pub fn addHeights(self: *File, gpa: std.mem.Allocator, values: Values, bounds_min: [3]i32, bounds_max: [3]i32) Builder.Error![]Tile {
        const tiles = Tiles.of(bounds_min, bounds_max).?;
        var builder: Builder = try .init(gpa, self, values, bounds_min, bounds_max);
        builder.grid.upper_start = try Builder.index(self.values.items.len / 4);
        try self.grids.ensureUnusedCapacity(gpa, 1);
        try self.values.ensureUnusedCapacity(gpa, tiles.count() * @sizeOf(Tile));
        self.values.appendNTimesAssumeCapacity(0, tiles.count() * @sizeOf(Tile));
        self.grids.appendAssumeCapacity(builder.grid);
        const table = self.tableOf(&builder.grid);
        @memset(table, .{});
        return table;
    }

    /// The tiles of a level of heights, in the order of Tiles.
    pub fn tableOf(self: *const File, grid: *const Grid) []Tile {
        std.debug.assert(grid.kind == @backingInt(Kind.height));
        const tiles = Tiles.of(grid.bounds_min, grid.bounds_max).?;
        return @alignCast(std.mem.bytesAsSlice(Tile, self.values.items[@as(usize, grid.upper_start) * 4 ..][0 .. tiles.count() * @sizeOf(Tile)]));
    }

    /// The heights of a page: row by row, x first.
    pub fn pageOf(self: *const File, page: u32) *[PAGE]u16 {
        return self.heights.items[@as(usize, page) * PAGE ..][0..PAGE];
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

    /// Values as a format stores them. It has to be the format of these.
    pub fn store(self: Values, comptime format: Format, comptime n: comptime_int, values: @Vector(n, f32)) @Vector(n, Stored(format)) {
        const Many = @Vector(n, f32);
        const largest: Many = @splat(formatMax(format));
        const stored = (values - @as(Many, @splat(self.min))) / @as(Many, @splat(self.max - self.min)) * largest;
        if (@typeInfo(Stored(format)) == .float) return @floatCast(stored);
        // The middle of the range rounds up, so a distance keeps its sign.
        const rounded = @floor(stored + @as(Many, @splat(0.5)));
        return @intFromFloat(lesser(n, greater(n, rounded, @splat(0)), largest));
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
        switch (self.values.format) {
            _ => unreachable,
            inline else => |format| try self.file.values.appendSlice(self.gpa, std.mem.asBytes(&self.values.store(format, 1, .{value})[0])),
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

/// Adds a grid of another file under a name, without its coarser levels. The
/// source can have free room, and nodes in any order. The copy is depth first
/// without room, and leaves out nodes that are the same everywhere. It stores
/// the values as `other` says, or as they are for null. Heights can't be copied.
pub fn copyGrid(gpa: std.mem.Allocator, to: *File, from: *const File, index: usize, name: []const u8, other: ?Values) Builder.Error!void {
    const grid = &from.grids.items[index];
    std.debug.assert(grid.kind != @backingInt(Kind.height));
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var copy: Copy = .{ .arena = arena, .from = from, .grid = grid, .converts = other != null, .builder = try .init(gpa, to, other orelse .of(grid), undefined, undefined) };
    if (other == null) copy.builder.grid.value_scale = grid.value_scale; // not rounded again
    const first = try copy.builder.nextValue();
    const order = try arena.alloc(u32, grid.upper_count);
    for (order, 0..) |*upper, i| upper.* = grid.upper_start + @as(u32, @intCast(i));
    std.mem.sort(u32, order, from, Copy.isBefore);
    try copy.reserve();
    for (order) |upper| try copy.addUpper(upper);
    copy.builder.grid.bounds_min, copy.builder.grid.bounds_max = if (copy.box.min[0] <= copy.box.max[0]) .{ copy.box.min, copy.box.max } else .{ @splat(0), @splat(-1) };

    if (grid.colors != NONE) {
        var colors = try copy.builder.paint();
        for (copy.surface.items) |run| {
            @memcpy(colors[0..run.count], from.colorsOf(grid, run.start, run.count));
            colors = colors[run.count..];
        }
    }
    for (from.channels.items) |*channel| {
        if (channel.grid != index) continue;
        var own = try channel.like(gpa, to.grids.items.len, first);
        errdefer own.deinit(gpa);
        const runs = if (channel.on == .active) copy.values.items else copy.surface.items;
        var size: usize = 0;
        for (runs) |run| size += channel.run(run.start, run.count).len;
        try own.data.ensureUnusedCapacity(gpa, size);
        for (runs) |run| try own.data.appendSlice(gpa, channel.run(run.start, run.count));
        try to.channels.append(gpa, own);
    }
    try copy.builder.finish(name);
}

const Copy = struct {
    arena: std.mem.Allocator,
    from: *const File,
    grid: *const Grid,
    converts: bool,
    builder: Builder,
    /// Where the values and the surface voxels of the copy were, in its order.
    values: std.ArrayList(Run) = .empty,
    surface: std.ArrayList(Run) = .empty,
    box: Box = .empty,

    const Run = struct { start: u32, count: u32 };

    fn isBefore(from: *const File, a: u32, b: u32) bool {
        return std.mem.order(i32, &keyToCoord(from.roots.items[a].key), &keyToCoord(from.roots.items[b].key)) == .lt;
    }

    /// Makes room for all of the grid. Arrays that grow step by step are copied
    /// each time, which takes longer than the rest of the copy.
    fn reserve(self: *Copy) !void {
        const from = self.from;
        const to = self.builder.file;
        const gpa = self.builder.gpa;
        const uppers = from.uppers.items[self.grid.upper_start..][0..self.grid.upper_count];
        var lowers: usize = 0;
        var leaves: usize = 0;
        var values: usize = 0;
        var surface: usize = 0;
        for (uppers) |*upper| {
            const in_upper = countWords(&upper.words);
            lowers += in_upper.children;
            values += in_upper.values;
            for (from.lowers.items[upper.lower_base..][0..in_upper.children]) |*lower| {
                const in_lower = countWords(&lower.words);
                leaves += in_lower.children;
                values += in_lower.values;
                for (from.leaves.items[lower.leaf_base..][0..in_lower.children]) |*leaf| {
                    const in_leaf = countWords(&leaf.words);
                    values += in_leaf.values;
                    surface += in_leaf.children;
                }
            }
        }
        const colors = if (self.grid.colors == NONE) 0 else 3 + surface * @sizeOf(Color); // on a whole word
        try to.roots.ensureUnusedCapacity(gpa, uppers.len);
        try to.uppers.ensureUnusedCapacity(gpa, uppers.len);
        try to.lowers.ensureUnusedCapacity(gpa, lowers);
        try to.leaves.ensureUnusedCapacity(gpa, leaves);
        try to.values.ensureUnusedCapacity(gpa, values * formatSize(self.builder.values.format) + colors);
        try self.values.ensureUnusedCapacity(self.arena, uppers.len + lowers + leaves);
        try self.surface.ensureUnusedCapacity(self.arena, leaves);
    }

    fn addUpper(self: *Copy, index: u32) !void {
        const from = self.from;
        const origin = keyToCoord(from.roots.items[index].key);
        const upper = &from.uppers.items[index];
        const lowers = from.lowers.items[upper.lower_base..][0..countWords(&upper.words).children];
        var state, var value = splitWords(1024, &upper.words);
        var any = false;
        for (lowers) |*lower| {
            const is_inside = isUniform(lower) orelse continue;
            const bit = @as(u32, 1) << @intCast(lower.slot & 31);
            value[lower.slot >> 5] &= ~bit;
            if (!is_inside) state[lower.slot >> 5] &= ~bit;
        }
        for (state, value) |s, v| any = any or s | v != 0;
        if (!any) return; // outside everywhere, as without the node

        try self.builder.upper(origin, &state, &value);
        try self.addTiles(&upper.words, upper.tile_base, origin, 7, 5);
        for (lowers) |*lower| {
            if (isUniform(lower) == null) try self.addLower(lower, slotOrigin(origin, lower.slot, 7, 5));
        }
    }

    fn addLower(self: *Copy, lower: *const Lower, origin: [3]i32) !void {
        const state, const value = splitWords(128, &lower.words);
        try self.builder.lower(lower.slot, &state, &value);
        try self.addTiles(&lower.words, lower.tile_base, origin, 3, 4);
        for (self.from.leaves.items[lower.leaf_base..][0..countWords(&lower.words).children]) |*leaf| {
            const leaf_state, const leaf_value = splitWords(16, &leaf.words);
            try self.builder.leaf(leaf.slot, &leaf_state, &leaf_value);
            const counts = countWords(&leaf.words);
            try self.addValues(leaf.value_base, counts.values);
            if (counts.children > 0) try self.surface.append(self.arena, .{ .start = leaf.surface_base, .count = counts.children });
            self.box.addLeaf(slotOrigin(origin, leaf.slot, 3, 4), leaf);
        }
    }

    fn addTiles(self: *Copy, words: []const MaskWord, base: u32, origin: [3]i32, comptime child_bits: u5, comptime bits: u5) !void {
        try self.addValues(base, countWords(words).values);
        for (words, 0..) |word, w| {
            var tiles = word.value & ~word.state;
            while (tiles != 0) : (tiles &= tiles - 1) {
                const at = slotOrigin(origin, @intCast(w * 32 + @ctz(tiles)), child_bits, bits);
                const side = (1 << child_bits) - 1;
                self.box.add(at, .{ at[0] + side, at[1] + side, at[2] + side });
            }
        }
    }

    fn addValues(self: *Copy, start: u32, count: u32) !void {
        if (count == 0) return;
        if (self.converts) {
            for (start..start + count) |i| try self.builder.append(self.from.getValue(self.grid, @intCast(i)));
        } else {
            const size = formatSize(self.builder.values.format);
            try self.builder.file.values.appendSlice(self.builder.gpa, self.from.values.items[@as(usize, start) * size ..][0 .. @as(usize, count) * size]);
        }
        try self.values.append(self.arena, .{ .start = start, .count = count });
    }
};

/// The side that all of a lower node is on, or null if it has leaves or values.
fn isUniform(lower: *const Lower) ?bool {
    const first = lower.words[0].state;
    if (first != 0 and first != ~@as(u32, 0)) return null;
    for (&lower.words) |word| {
        if (word.value != 0 or word.state != first) return null;
    }
    return first != 0;
}

fn splitWords(comptime n: usize, words: *const [n]MaskWord) struct { [n]u32, [n]u32 } {
    var state: [n]u32 = undefined;
    var value: [n]u32 = undefined;
    for (words, &state, &value) |word, *s, *v| {
        s.* = word.state;
        v.* = word.value;
    }
    return .{ state, value };
}

/// A box of voxels. Both ends are in it.
pub const Box = struct {
    min: [3]i32,
    max: [3]i32,

    pub const empty: Box = .{ .min = @splat(std.math.maxInt(i32)), .max = @splat(std.math.minInt(i32)) };

    pub fn add(self: *Box, min: [3]i32, max: [3]i32) void {
        for (&self.min, min) |*to, v| to.* = @min(to.*, v);
        for (&self.max, max) |*to, v| to.* = @max(to.*, v);
    }

    /// Adds the voxels of a leaf that have a value.
    pub fn addLeaf(self: *Box, origin: [3]i32, leaf: *const Leaf) void {
        self.addVoxels(origin, &codec.storedOf(leaf));
    }

    /// Adds voxels of a leaf: one word per x, with 8 bits per y.
    pub fn addVoxels(self: *Box, origin: [3]i32, voxels: *const [8]u64) void {
        // One bit per y and z, then one per z.
        var plane: u64 = 0;
        var low: i32 = 8;
        var high: i32 = -1;
        for (voxels, 0..) |values, x| {
            if (values == 0) continue;
            plane |= values;
            low = @min(low, @as(i32, @intCast(x)));
            high = @intCast(x);
        }
        if (plane == 0) return;
        var row = plane | plane >> 32;
        row |= row >> 16;
        row = (row | row >> 8) & 0xff;
        self.add(
            .{ origin[0] + low, origin[1] + @ctz(plane) / 8, origin[2] + @ctz(row) },
            .{ origin[0] + high, origin[1] + (63 - @clz(plane)) / 8, origin[2] + (63 - @clz(row)) },
        );
    }
};

/// Goes through the nodes of a box, by their first voxels.
pub const Walk = struct {
    first: [3]i32,
    last: [3]i32,
    at: [3]i32,
    /// Voxels of a node per axis.
    size: i32,

    /// The nodes from first to last. If there is a corner, only those of the
    /// `side` nodes per axis that start there.
    pub fn init(first: [3]i32, last: [3]i32, corner: ?[3]i32, side: i32, size: i32) Walk {
        var walk: Walk = .{ .first = first, .last = last, .at = undefined, .size = size };
        if (corner) |from| for (&walk.first, &walk.last, from) |*low, *high, v| {
            low.* = @max(low.*, v);
            high.* = @min(high.*, v + (side - 1) * size);
        };
        walk.at = walk.first;
        return walk;
    }

    pub fn next(self: *Walk) ?[3]i32 {
        for (self.at, self.last) |at, last| if (at > last) return null;
        const here = self.at;
        self.at[2] += self.size;
        for ([2]usize{ 2, 1 }) |axis| {
            if (self.at[axis] <= self.last[axis]) break;
            self.at[axis] = self.first[axis];
            self.at[axis - 1] += self.size;
        }
        return here;
    }
};

/// The nodes of 2^bits voxels per axis that hold a box of voxels.
pub fn nodesOf(min: [3]i32, max: [3]i32, comptime bits: u5) Walk {
    const mask = ~@as(i32, (1 << bits) - 1);
    return .init(.{ min[0] & mask, min[1] & mask, min[2] & mask }, .{ max[0] & mask, max[1] & mask, max[2] & mask }, null, 0, 1 << bits);
}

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

    pub fn init(file: *const File, grid: *const Grid) Accessor {
        return .{ .file = file, .grid = grid };
    }

    pub fn getValue(self: *Accessor, ijk: [3]i32) f32 {
        return self.file.getValue(self.grid, self.get(ijk));
    }

    /// The index of a voxel for File.getValue. 0 is outside, 1 is inside.
    pub fn get(self: *Accessor, ijk: [3]i32) u32 {
        const moved = (ijk[0] ^ self.key[0]) | (ijk[1] ^ self.key[1]) | (ijk[2] ^ self.key[2]);
        if (moved & ~@as(i32, 7) != 0) self.leaf = NONE;
        if (moved & ~@as(i32, 127) != 0) self.lower = NONE;
        if (moved & ~@as(i32, 4095) != 0) self.upper = NONE;
        self.key = ijk;

        if (self.leaf == NONE) {
            if (self.lower == NONE) {
                if (self.upper == NONE) self.upper = self.findUpper(ijk) orelse return 0;
                const upper = &self.file.uppers.items[self.upper];
                self.lower = switch (find(&upper.words, upperCoordToOffset(ijk), upper.lower_base, upper.tile_base)) {
                    .child => |child| child,
                    .index => |index| return index,
                };
            }
            const lower = &self.file.lowers.items[self.lower];
            self.leaf = switch (find(&lower.words, lowerCoordToOffset(ijk), lower.leaf_base, lower.tile_base)) {
                .child => |child| child,
                .index => |index| return index,
            };
        }
        const leaf = &self.file.leaves.items[self.leaf];
        const n = leafCoordToOffset(ijk);
        const word = leaf.words[n >> 5];
        const bit = @as(u32, 1) << @intCast(n & 31);
        if (word.value & bit == 0) return @intFromBool(word.state & bit != 0);
        return leaf.value_base + (word.counts & 0xffff) + @popCount(word.value & (bit - 1));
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
        if (self.grid.upper_count == 0) return null; // upper_start is the place of a table for heights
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

/// The first voxel of the leaf that a voxel is in.
pub fn leafOrigin(ijk: [3]i32) [3]i32 {
    return .{ ijk[0] & ~@as(i32, 7), ijk[1] & ~@as(i32, 7), ijk[2] & ~@as(i32, 7) };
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

test "tiles of heights are in the bounds" {
    const tiles = Tiles.of(.{ -129, -5, 127 }, .{ 128, 3, 128 }).?;
    try testing.expectEqual(Tiles{ .first = .{ -2, 0 }, .width = 4, .depth = 2 }, tiles);
    for (0..tiles.count()) |i| {
        const cell = tiles.cellOf(i);
        for ([_]i32{ 0, 127 }) |more| try testing.expectEqual(i, tiles.find(cell[0] + more, cell[1] + more));
    }
    for ([_][2]i32{ .{ -257, 0 }, .{ 256, 0 }, .{ 0, -1 }, .{ 0, 256 } }) |cell| try testing.expectEqual(null, tiles.find(cell[0], cell[1]));

    const furthest = Tiles.FURTHEST;
    try testing.expectEqual(1 << 22, Tiles.of(.{ 0, -furthest, 0 }, .{ (128 << 22) - 1, furthest, 127 }).?.count());
    try testing.expectEqual(2, Tiles.of(.{ furthest - 1, 0, -furthest }, .{ furthest, 0, -furthest }).?.count());
    for ([_][2][3]i32{
        .{ .{ 0, 0, 0 }, .{ 128 << 22, 0, 0 } }, // a tile too many
        .{ .{ 0, 0, 0 }, .{ 128 << 12, 0, 128 << 12 } },
        .{ .{ 1, 0, 0 }, .{ 0, 0, 0 } },
        .{ .{ 0, 1, 0 }, .{ 0, 0, 0 } },
        .{ .{ 0, 0, 0 }, .{ 0, 0, -1 } },
        .{ .{ -furthest - 1, 0, 0 }, .{ -furthest, 0, 0 } },
        .{ .{ 0, 0, 0 }, .{ 0, furthest + 1, 0 } },
        .{ @splat(std.math.minInt(i32)), @splat(std.math.maxInt(i32)) },
    }) |bounds| try testing.expectEqual(null, Tiles.of(bounds[0], bounds[1]));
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
        for ([_]struct { [3]i32, f32 }{
            .{ origin, 0.25 },
            .{ slotOrigin(origin, 2, 7, 5), 0.5 },
            .{ slotOrigin(origin, 3, 7, 5), -3 },
            .{ slotOrigin(origin, 4, 7, 5), 3 },
            .{ slotOrigin(lower, 5, 3, 4), 1 },
            .{ slotOrigin(lower, 200, 3, 4), 1.25 },
            .{ slotOrigin(lower, 7, 3, 4), -3 },
            .{ slotOrigin(slotOrigin(lower, 4, 3, 4), 33, 0, 3), -1.75 },
            .{ slotOrigin(leaf, 0, 0, 3), -1.5 },
            .{ slotOrigin(leaf, 33, 0, 3), -2 },
            .{ slotOrigin(leaf, 1, 0, 3), -3 },
            .{ slotOrigin(leaf, 2, 0, 3), 3 },
            .{ .{ 5000, 5000, 5000 }, 3 },
        }) |case| {
            const ijk, const value = case;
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
