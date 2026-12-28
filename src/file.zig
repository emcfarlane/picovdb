//! Reads and writes .pvdb files. laze/file.json declares them, and
//! gen/file.zig has the structs. A file keeps what the arrays of picovdb.File
//! can't derive: masks, values, and sizes. Counts, offsets, and parents are
//! worked out on reading.
//!
//! A grid of heights has no nodes in the arrays, but a table of tiles. In a file
//! each tile is a region of an upper node, so files have one structure for all.

const std = @import("std");
const testing = std.testing;
const flate = std.compress.flate;
const Allocator = std.mem.Allocator;
const picovdb = @import("picovdb.zig");
const laze = @import("laze.zig");
const Jobs = @import("jobs.zig").Jobs;
const pvdb = @import("gen/file.zig");

pub const VERSION = 1;
pub const Compression = pvdb.Compression;

const MAGIC = "PVDB";
/// Log2 of the slots per axis of each node, top first.
const TREE = [3]u8{ 5, 4, 3 };
/// The value that the first one of a run counts from.
const MIDDLE_U8 = 1 << 7;
const MIDDLE_U16 = 1 << 15;
/// The most levels that a grid of heights can have.
const MOST_LEVELS = 31;

const Block = std.array_list.Aligned(u8, .fromByteUnits(laze.ROOT));

pub const DecodeError = error{
    NotPicoVDB,
    UnsupportedVersion,
    /// A tree, shape, or coding that this reader doesn't know.
    UnsupportedGrid,
    /// The file is cut off, or contradicts itself.
    InvalidData,
} || picovdb.Builder.Error;

/// Reads a file. The bytes can go once it returns.
pub fn decode(gpa: Allocator, bytes: []const u8) DecodeError!picovdb.File {
    if (bytes.len < laze.ROOT + @sizeOf(pvdb.Head) or !std.mem.eql(u8, bytes[0..4], MAGIC)) return error.NotPicoVDB;
    if (std.mem.readInt(u16, bytes[4..6], .little) != VERSION or std.mem.readInt(u16, bytes[6..8], .little) != 0) return error.UnsupportedVersion;
    const size = std.mem.readInt(u32, bytes[laze.ROOT..][0..4], .little);
    if (size > bytes.len) return error.InvalidData;

    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const head_bytes = try arena.alignedAlloc(u8, .fromByteUnits(laze.ROOT), size);
    @memcpy(head_bytes, bytes[0..size]);
    var reader: laze.Reader = .init(head_bytes);
    const head = try reader.root(pvdb.Head);

    var decoder: Decoder = .{
        .gpa = gpa,
        .bytes = bytes,
        .gzip = switch (head.compression) {
            .none => false,
            .gzip => true,
            _ => return error.UnsupportedGrid,
        },
        .window = try arena.alloc(u8, flate.max_window_len),
    };
    defer decoder.deinit();
    var file: picovdb.File = .{};
    errdefer file.deinit(gpa);

    const Source = struct { channels: Channels, levels: []const pvdb.Level };
    const grids = try reader.items(head.grids);
    const sources = try arena.alloc(Source, grids.len);
    for (grids, sources) |grid, *source| {
        source.* = .{ .channels = try .init(arena, &reader, &grid), .levels = try reader.items(grid.levels) };
        if (source.levels.len == 0) return error.InvalidData;
        const name = try gpa.dupe(u8, try reader.items(grid.name));
        errdefer gpa.free(name);
        try file.names.append(gpa, name);
    }
    for (sources) |*source| {
        if (source.channels.values.kind == .height and (sources.len > 1 or source.levels.len > MOST_LEVELS)) return error.InvalidData;
    }

    // Full resolution first, so that grid i of the file is grid i here.
    var n: usize = 0;
    var at_level = sources.len;
    while (at_level > 0) : (n += 1) {
        var coarser = file.grids.items.len + at_level;
        at_level = 0;
        for (sources) |source| {
            if (n >= source.levels.len) continue;
            if (source.channels.values.kind == .height) {
                try decoder.readHeights(&reader, &file, source.channels.values, source.levels, n);
                if (n + 1 < source.levels.len) {
                    file.grids.items[n].coarser = @intCast(n + 1);
                    at_level = 1;
                }
                continue;
            }
            var grid = try decoder.readLevel(&reader, &file, &source.channels, &source.levels[n]);
            if (n + 1 < source.levels.len) {
                grid.coarser = std.math.cast(u32, coarser) orelse return error.GridTooLarge;
                coarser += 1;
                at_level += 1;
            }
            try file.grids.append(gpa, grid);
        }
    }
    return file;
}

/// The name of the channel with paint, and how it is stored.
const COLOR = "color";

/// How the values of a channel are stored in a block.
const Coded = struct {
    format: picovdb.Format,
    components: u8,
    coding: pvdb.Coding,

    /// What the writer does. Only integers can be stored as differences.
    fn of(format: picovdb.Format, components: u8) Coded {
        return .{ .format = format, .components = components, .coding = switch (format) {
            .u8, .u16 => .delta,
            else => .raw,
        } };
    }

    fn init(channel: *const pvdb.Channel) !Coded {
        const known = switch (channel.format) {
            .u8, .u16 => channel.coding == .raw or channel.coding == .delta,
            .f16, .f32 => channel.coding == .raw,
            _ => false,
        };
        if (!known or channel.components == 0) return error.UnsupportedGrid;
        return .{ .format = channel.format, .components = channel.components, .coding = channel.coding };
    }

    /// Bytes per value.
    fn size(self: Coded) usize {
        return @as(usize, picovdb.formatSize(self.format)) * self.components;
    }
};

const Bytes = std.ArrayListAligned(u8, .@"4");

/// Stores the heights of a page as their differences from a guess: the one to
/// the left, plus the one above, minus the one above to the left. That is right
/// on a slope, so most differences are small.
const plane = struct {
    const N = picovdb.PAGE;
    const SIDE = picovdb.PAGE_COLUMNS;

    /// From the heights before this one.
    fn guess(page: *const [N]u16, i: usize) u16 {
        if (i < SIDE) return if (i == 0) 0 else page[i - 1];
        if (i % SIDE == 0) return page[i - SIDE];
        return page[i - 1] +% page[i - SIDE] -% page[i - SIDE - 1];
    }

    fn store(page: *const [N]u16, stored: *[N * 2]u8) void {
        for (page, stored[0..N], stored[N..], 0..) |height, *low, *high, i| {
            const difference = height -% guess(page, i);
            const folded = difference << 1 ^ (0 -% (difference >> 15)); // the sign goes in the lowest bit
            low.* = @truncate(folded);
            high.* = @intCast(folded >> 8);
        }
    }

    fn load(stored: *const [N * 2]u8, page: *[N]u16) void {
        for (page, stored[0..N], stored[N..], 0..) |*height, low, high, i| {
            const folded = low | @as(u16, high) << 8;
            height.* = guess(page, i) +% (folded >> 1 ^ (0 -% (folded & 1)));
        }
    }
};

/// The channels of a grid. The first one is the shape, which says which voxels
/// are active. Of the others, only the colors have a place in the arrays. For
/// heights the list is empty, as they have one channel, and others are skipped.
const Channels = struct {
    values: picovdb.Values,
    list: []const Channel,
    is_painted: bool,

    const Channel = struct {
        on: picovdb.Voxels,
        coded: Coded,
        use: enum { shape, color, other },
        channel: *const pvdb.Channel,
        name: []const u8,
    };

    fn init(arena: Allocator, reader: *laze.Reader, grid: *const pvdb.Grid) !Channels {
        if (!std.mem.eql(u8, try reader.items(grid.tree), &TREE)) return error.UnsupportedGrid;
        const channels = try reader.items(grid.channels);
        if (channels.len == 0) return error.InvalidData;
        const shape = &channels[0];
        const shape_name = try reader.items(shape.name); // a list can be read only once
        const kind = std.meta.stringToEnum(picovdb.Kind, shape_name) orelse return error.UnsupportedGrid;
        if (shape.on != .active or shape.components != 1) return error.UnsupportedGrid;
        const values: picovdb.Values = .{ .kind = kind, .format = shape.format, .min = shape.min, .max = shape.max, .outside = shape.outside, .inside = shape.inside };
        if (kind == .height) {
            if (shape.format != .u16 or shape.coding != .plane) return error.UnsupportedGrid;
            return .{ .values = values, .list = &.{}, .is_painted = false };
        }
        const list = try arena.alloc(Channel, channels.len);
        var painted = false;
        for (list, channels, 0..) |*to, *channel, i| {
            const name = if (i == 0) shape_name else try reader.items(channel.name);
            const is_color = i > 0 and !painted and std.mem.eql(u8, name, COLOR);
            if (is_color and (channel.on != .surface or channel.format != .u8 or channel.components != @sizeOf(picovdb.Color))) return error.UnsupportedGrid;
            painted = painted or is_color;
            if (channel.on != .active and channel.on != .surface) return error.UnsupportedGrid;
            to.* = .{ .on = channel.on, .coded = try .init(channel), .use = if (i == 0) .shape else if (is_color) .color else .other, .channel = channel, .name = name };
        }
        return .{ .values = values, .list = list, .is_painted = painted };
    }
};

const Decoder = struct {
    gpa: Allocator,
    bytes: []const u8,
    gzip: bool,
    window: []u8,
    // The last blocks read.
    upper: Block = .empty,
    region: Block = .empty,
    /// The colors of the level so far. They follow its values.
    colors: Bytes = .empty,
    /// Where the values of each channel go, and those of the last block.
    outs: std.ArrayList(*Bytes) = .empty,
    readers: std.ArrayList(ValueReader) = .empty,

    fn deinit(self: *Decoder) void {
        self.upper.deinit(self.gpa);
        self.region.deinit(self.gpa);
        self.colors.deinit(self.gpa);
        self.outs.deinit(self.gpa);
        self.readers.deinit(self.gpa);
    }

    fn readBlock(self: *Decoder, block: *Block, offset: u64, size: u32) !laze.Reader {
        if (offset > self.bytes.len or size > self.bytes.len - offset) return error.InvalidData;
        const stored = self.bytes[@intCast(offset)..][0..size];
        block.clearRetainingCapacity();
        if (self.gzip) {
            var input: std.Io.Reader = .fixed(stored);
            var inflate: flate.Decompress = .init(&input, .gzip, self.window);
            inflate.reader.appendRemainingAligned(self.gpa, .fromByteUnits(laze.ROOT), block, .unlimited) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => return error.InvalidData,
            };
            if (inflate.container_metadata.gzip.crc != std.hash.Crc32.hash(block.items)) return error.InvalidData;
        } else {
            try block.appendSlice(self.gpa, stored);
        }
        return .init(block.items);
    }

    fn readLevel(self: *Decoder, reader: *laze.Reader, file: *picovdb.File, channels: *const Channels, level: *const pvdb.Level) !picovdb.Grid {
        var builder: picovdb.Builder = try .init(self.gpa, file, channels.values, level.bounds_min, level.bounds_max);
        self.colors.clearRetainingCapacity();
        self.outs.clearRetainingCapacity();
        try file.channels.ensureUnusedCapacity(self.gpa, channels.list.len); // so that they stay where they are
        for (channels.list) |*channel| try self.outs.append(self.gpa, switch (channel.use) {
            .shape => &file.values,
            .color => &self.colors,
            .other => other: {
                const from = channel.channel;
                const like: picovdb.Channel = .{ .grid = 0, .name = channel.name, .on = channel.on, .format = from.format, .components = from.components, .min = from.min, .max = from.max, .outside = from.outside, .inside = from.inside };
                file.channels.appendAssumeCapacity(try like.like(self.gpa, file.grids.items.len, try builder.nextValue()));
                break :other &file.channels.lastPtr().?.data;
            },
        });

        for (try reader.items(level.uppers)) |entry| {
            if ((entry.origin[0] | entry.origin[1] | entry.origin[2]) & 4095 != 0) return error.InvalidData;
            var arena = try self.readBlock(&self.upper, entry.offset, entry.size);
            const block = try arena.root(pvdb.UpperBlock);
            const state, const value = try splitMasks(1024, try arena.items(block.masks));
            const regions = try arena.items(block.regions);
            try builder.upper(entry.origin, state, value);
            const tiles = picovdb.countWords(&file.uppers.lastPtr().?.words);
            if (tiles.children != regions.len) return error.InvalidData;
            try self.startValues(&arena, channels, block.channels);
            try self.readValues(.{ .children = 0, .values = tiles.values }); // constant slots have no surface
            try self.endValues();

            var offset = entry.regions;
            const occupied = children(picovdb.UpperMask, state, value);
            var slots = occupied.iterator(.{});
            for (regions) |*region| {
                try self.readRegion(&builder, channels, region, offset, @intCast(slots.next().?));
                offset = std.math.add(u64, offset, region.size) catch return error.InvalidData;
            }
        }
        if (channels.is_painted) @memcpy(try builder.paint(), std.mem.bytesAsSlice(picovdb.Color, self.colors.items));
        return builder.grid;
    }

    /// Reads a level of heights: its table, and a page for each of its tiles.
    fn readHeights(self: *Decoder, reader: *laze.Reader, file: *picovdb.File, values: picovdb.Values, levels: []const pvdb.Level, n: usize) !void {
        const level = &levels[n];
        const shift: u5 = @intCast(n);
        for (level.bounds_min, level.bounds_max, levels[0].bounds_min, levels[0].bounds_max, 0..) |min, max, first_min, first_max, axis| {
            const by = if (axis == 1) 0 else shift;
            if (min != first_min >> by or max != first_max >> by) return error.InvalidData;
        }
        const tiles = picovdb.Tiles.of(level.bounds_min, level.bounds_max) orelse return error.InvalidData;
        const table = try file.addHeights(self.gpa, values, level.bounds_min, level.bounds_max);
        for (try reader.items(level.uppers)) |entry| {
            if ((entry.origin[0] | entry.origin[2]) & 4095 != 0 or entry.origin[1] != 0) return error.InvalidData;
            var arena = try self.readBlock(&self.upper, entry.offset, entry.size);
            const block = try arena.root(pvdb.UpperBlock);
            const state, const value = try splitMasks(1024, try arena.items(block.masks));
            const occupied: picovdb.UpperMask = .{ .masks = state.* };
            const regions = try arena.items(block.regions);
            const channels = try arena.items(block.channels);
            if (channels.len == 0) return error.InvalidData;
            const ranges = try arena.items(channels[0]);
            if (!std.mem.eql(u32, state, value) or occupied.count() != regions.len or ranges.len != regions.len * 4) return error.InvalidData;

            var offset = entry.regions;
            var slots = occupied.iterator(.{});
            for (regions, 0..) |*region, i| {
                const cell = picovdb.slotOrigin(entry.origin, @intCast(slots.next().?), 7, 5);
                const tile = &table[tiles.find(cell[0], cell[2]) orelse return error.InvalidData];
                if (cell[1] != 0 or tile.page != picovdb.NONE) return error.InvalidData;
                if (region.leaves != 0 or region.values != picovdb.PAGE or region.surface != 0) return error.InvalidData;
                tile.* = .{
                    .page = std.math.cast(u32, file.heights.items.len / picovdb.PAGE) orelse return error.GridTooLarge,
                    .lowest = std.mem.readInt(u16, ranges[i * 4 ..][0..2], .little),
                    .highest = std.mem.readInt(u16, ranges[i * 4 ..][2..4], .little),
                };
                try self.readPage(try file.heights.addManyAsArray(self.gpa, picovdb.PAGE), offset, region.size, tile);
                offset = std.math.add(u64, offset, region.size) catch return error.InvalidData;
            }
        }
        // A tile that isn't there is read from the next level, so the last one has them all.
        if (n + 1 == levels.len) for (table) |*tile| if (tile.page == picovdb.NONE) return error.InvalidData;
    }

    fn readPage(self: *Decoder, page: *[picovdb.PAGE]u16, offset: u64, size: u32, tile: *const picovdb.Tile) !void {
        var arena = try self.readBlock(&self.region, offset, size);
        const block = try arena.root(pvdb.RegionBlock);
        const channels = try arena.items(block.channels);
        if (block.masks.len != 0 or block.leaves.len != 0 or channels.len == 0) return error.InvalidData;
        const stored = try arena.items(channels[0]);
        if (stored.len != picovdb.PAGE * 2) return error.InvalidData;
        plane.load(stored[0 .. picovdb.PAGE * 2], page);
        // Rays pass over a tile by these. Wrong ones would leave holes.
        const lowest, const highest = picovdb.rangeOf(page);
        if (lowest != tile.lowest or highest != tile.highest) return error.InvalidData;
    }

    fn readRegion(self: *Decoder, builder: *picovdb.Builder, channels: *const Channels, region: *const pvdb.Region, offset: u64, slot: u32) !void {
        const file = builder.file;
        const surface = builder.surface;
        var arena = try self.readBlock(&self.region, offset, region.size);
        const block = try arena.root(pvdb.RegionBlock);
        const state, const value = try splitMasks(128, try arena.items(block.masks));
        const leaves = try arena.items(block.leaves);
        try builder.lower(slot, state, value);
        const tiles = picovdb.countWords(&file.lowers.lastPtr().?.words);
        if (tiles.children != region.leaves or leaves.len != @as(usize, tiles.children) * 32) return error.InvalidData;
        try self.startValues(&arena, channels, block.channels);
        try self.readValues(.{ .children = 0, .values = tiles.values });

        const occupied = children(picovdb.LowerMask, state, value);
        var slots = occupied.iterator(.{});
        var masks = std.mem.window(u32, leaves, 32, 32);
        while (slots.next()) |leaf_slot| {
            const words = masks.next().?;
            try builder.leaf(@intCast(leaf_slot), words[0..16], words[16..32]);
            try self.readValues(picovdb.countWords(&file.leaves.lastPtr().?.words));
        }
        try self.endValues();
        if (self.readers.items[0].count != region.values or builder.surface - surface != region.surface) return error.InvalidData;
    }

    /// Starts on the values of a block, for every channel.
    fn startValues(self: *Decoder, arena: *laze.Reader, channels: *const Channels, list: laze.List(laze.List(u8))) !void {
        const stored = try arena.items(list);
        if (stored.len < channels.list.len) return error.InvalidData;
        self.readers.clearRetainingCapacity();
        for (channels.list, self.outs.items, stored[0..channels.list.len]) |*channel, out, values| {
            try self.readers.append(self.gpa, .{ .gpa = self.gpa, .out = out, .on = channel.on, .coded = channel.coded, .stored = try arena.items(values) });
        }
    }

    /// Reads those of the next leaf, or of the constant slots.
    fn readValues(self: *Decoder, counts: picovdb.Counts) !void {
        for (self.readers.items) |*reader| try reader.run(if (reader.on == .active) counts.values else counts.children);
    }

    fn endValues(self: *const Decoder) !void {
        for (self.readers.items) |*reader| {
            if (reader.count * reader.coded.size() != reader.stored.len) return error.InvalidData;
        }
    }
};

fn splitMasks(comptime words: usize, masks: []const u32) !struct { *const [words]u32, *const [words]u32 } {
    if (masks.len != words * 2) return error.InvalidData;
    return .{ masks[0..words], masks[words..][0..words] };
}

/// The slots that hold a child.
fn children(comptime Mask: type, state: *const @FieldType(Mask, "masks"), value: *const @FieldType(Mask, "masks")) Mask {
    return (Mask{ .masks = state.* }).intersectWith(.{ .masks = value.* });
}

/// Moves the values of a channel from a block to the end of a list.
const ValueReader = struct {
    gpa: Allocator,
    out: *Bytes,
    on: picovdb.Voxels,
    coded: Coded,
    stored: []const u8,
    /// Values read so far.
    count: usize = 0,

    fn run(self: *ValueReader, count: usize) !void {
        const size = self.coded.size();
        const from = self.count;
        self.count += count;
        if (self.count * size > self.stored.len) return error.InvalidData;
        const stored = self.stored[from * size ..][0 .. count * size];
        const out = try self.out.addManyAsSlice(self.gpa, stored.len);
        if (self.coded.coding == .raw) {
            @memcpy(out, stored);
        } else if (self.coded.format == .u8) {
            for (out, stored, 0..) |*to, difference, i| to.* = difference +% if (i < size) MIDDLE_U8 else out[i - size];
        } else {
            const step = self.coded.components;
            const low = self.stored[from * step ..];
            const high = self.stored[self.stored.len / 2 + from * step ..];
            for (0..step) |component| {
                var value: u16 = MIDDLE_U16;
                var i = component;
                while (i < count * step) : (i += step) {
                    value +%= low[i] | @as(u16, high[i]) << 8;
                    std.mem.writeInt(u16, out[i * 2 ..][0..2], value, .little);
                }
            }
        }
    }
};

pub const EncodeError = error{FileTooLarge} || Allocator.Error;

/// Writes a file. All levels of a grid must have the same kind of values, the
/// same channels, and all or none of them paint. Jobs that run side by side
/// allocate too, so `gpa` has to allow that.
pub fn encode(gpa: Allocator, jobs: Jobs, file: *const picovdb.File, compression: Compression) EncodeError![]u8 {
    var written = try encodeAfter(gpa, jobs, file, compression, &.{});
    written.blocks.deinit(gpa);
    return written.bytes;
}

/// A file, and where its blocks are.
pub const Written = struct {
    bytes: []u8 = &.{},
    blocks: std.AutoHashMapUnmanaged(Hash, Range) = .empty,

    /// Of a block before it is compressed. No two blocks that differ will have
    /// the same 128 bits.
    const Hash = [2]u64;
    const Range = struct { start: usize, size: u32 };

    pub fn deinit(self: *Written, gpa: Allocator) void {
        gpa.free(self.bytes);
        self.blocks.deinit(gpa);
    }

    fn hash(block: []const u8) Hash {
        return .{ std.hash.Wyhash.hash(0, block), std.hash.Wyhash.hash(1, block) };
    }
};

/// Writes a file as encode does, and takes the blocks that are the same as in
/// another file with this compression from there.
pub fn encodeAfter(gpa: Allocator, jobs: Jobs, file: *const picovdb.File, compression: Compression, last: *const Written) EncodeError!Written {
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const grids = try arena.alloc(GridEntry, file.names.items.len);
    var most_levels: usize = 0;
    for (grids, file.names.items, 0..) |*entry, name, i| {
        var levels: std.ArrayList(LevelEntry) = .empty;
        var index = i;
        while (index != picovdb.NONE) : (index = file.grids.items[index].coarser) {
            const grid = &file.grids.items[index];
            const first = &file.grids.items[i];
            std.debug.assert(grid.format == first.format and grid.kind == first.kind and
                grid.value_min == first.value_min and grid.value_scale == first.value_scale and
                grid.outside == first.outside and grid.inside == first.inside and
                (grid.colors == picovdb.NONE) == (first.colors == picovdb.NONE));
            const values: picovdb.Values = .of(grid);
            std.debug.assert(values.kind != .height or grids.len == 1);
            var channels: std.ArrayList(picovdb.Channel) = .empty;
            try channels.append(arena, .{ .grid = 0, .name = @tagName(values.kind), .on = .active, .format = values.format, .components = 1, .min = values.min, .max = values.max, .outside = values.outside, .inside = values.inside, .data = file.values });
            if (grid.colors != picovdb.NONE) try channels.append(arena, .{ .grid = 0, .name = COLOR, .on = .surface, .format = .u8, .components = @sizeOf(picovdb.Color), .data = .fromOwnedSlice(@alignCast(file.values.items[@as(usize, grid.colors) * 4 ..])) });
            for (file.channels.items) |channel| {
                if (channel.grid == index) try channels.append(arena, channel);
            }
            if (levels.items.len > 0) std.debug.assert(channels.items.len == levels.items[0].channels.len);
            try levels.append(arena, .{ .grid = grid, .channels = channels.items, .nodes = try nodesOf(arena, file, grid) });
        }
        entry.* = .{ .name = name, .levels = levels.items };
        most_levels = @max(most_levels, levels.items.len);
    }
    // The coarsest level of every grid comes first, so a reader has something to show early.
    var uppers: std.ArrayList(UpperEntry) = .empty;
    var regions: std.ArrayList(RegionEntry) = .empty;
    for (0..most_levels) |n| {
        for (grids) |*entry| {
            if (n >= entry.levels.len) continue;
            const level = &entry.levels[entry.levels.len - 1 - n];
            for (level.nodes) |*node| {
                const first_region = regions.items.len;
                switch (node.what) {
                    .upper => |upper| for (file.lowers.items[upper.lower_base..][0..picovdb.countWords(&upper.words).children]) |*lower| try regions.append(arena, .{ .level = level, .what = .{ .lower = lower } }),
                    .tiles => |tiles| for (tiles) |*tile| try regions.append(arena, .{ .level = level, .what = .{ .page = tile.tile.page } }),
                }
                try uppers.append(arena, .{ .level = level, .node = node, .first_region = first_region, .regions = regions.items.len - first_region });
            }
        }
    }

    const lanes = try arena.alloc(Lane, jobs.count);
    for (lanes) |*lane| lane.* = .{ .arena = .init(gpa), .deflate = undefined, .window = undefined };
    defer for (lanes) |*lane| lane.arena.deinit();
    defer for (regions.items) |*entry| entry.piece.deinit(gpa);
    defer for (uppers.items) |*entry| entry.piece.deinit(gpa);
    const packer: Packer = .{ .gpa = gpa, .file = file, .compression = compression, .last = last, .lanes = lanes, .regions = regions.items };
    jobs.each(regions.items.len, 1, PackAll(RegionEntry){ .packer = &packer, .entries = regions.items });
    var regions_size: u64 = 0;
    for (uppers.items) |*entry| {
        entry.node.head.regions = regions_size;
        for (regions.items[entry.first_region..][0..entry.regions]) |*region| regions_size += try region.piece.finish();
    }
    // An upper block has the sizes of its regions.
    jobs.each(uppers.items.len, 1, PackAll(UpperEntry){ .packer = &packer, .entries = uppers.items });
    var uppers_size: u64 = 0;
    for (uppers.items) |*entry| {
        entry.node.head.offset = uppers_size;
        entry.node.head.size = try entry.piece.finish();
        uppers_size += entry.node.head.size;
    }

    // The offsets don't change the size of the head.
    const head_size = (try writeHead(arena, grids, compression, 0, 0)).len;
    const head = try writeHead(arena, grids, compression, head_size, head_size + uppers_size);
    const size = std.math.cast(usize, head_size + uppers_size + regions_size) orelse return error.FileTooLarge;
    var written: Written = .{ .bytes = try gpa.alloc(u8, size) };
    errdefer written.deinit(gpa);
    try written.blocks.ensureTotalCapacity(gpa, @intCast(uppers.items.len + regions.items.len));
    @memcpy(written.bytes[0..head_size], head);
    var start = head_size;
    for (uppers.items) |*entry| start = entry.piece.write(&written, start, last);
    for (regions.items) |*entry| start = entry.piece.write(&written, start, last);
    return written;
}

const GridEntry = struct { name: []const u8, levels: []const LevelEntry };
const LevelEntry = struct { grid: *const picovdb.Grid, channels: []const picovdb.Channel, nodes: []Node };

/// An upper node of a file.
const Node = struct {
    /// What the head of the file says about it.
    head: pvdb.Upper,
    what: union(enum) { upper: *const picovdb.Upper, tiles: []const Slot },

    /// A slot with a tile of heights.
    const Slot = struct { slot: u32, tile: *const picovdb.Tile };

    fn init(origin: [3]i32, what: @FieldType(Node, "what")) Node {
        return .{ .head = .{ .origin = origin, .size = 0, .offset = 0, .regions = 0 }, .what = what };
    }
};

/// The upper nodes of a level. For heights they are made from the table.
fn nodesOf(arena: Allocator, file: *const picovdb.File, grid: *const picovdb.Grid) Allocator.Error![]Node {
    if (grid.kind != @backingInt(picovdb.Kind.height)) {
        const nodes = try arena.alloc(Node, grid.upper_count);
        for (nodes, file.roots.items[grid.upper_start..][0..nodes.len], file.uppers.items[grid.upper_start..][0..nodes.len]) |*node, root, *upper| node.* = .init(picovdb.keyToCoord(root.key), .{ .upper = upper });
        return nodes;
    }
    const table = file.tableOf(grid);
    const tiles = picovdb.Tiles.of(grid.bounds_min, grid.bounds_max).?;
    const min = [3]i32{ grid.bounds_min[0], 0, grid.bounds_min[2] };
    const max = [3]i32{ grid.bounds_max[0], 0, grid.bounds_max[2] };
    var nodes: std.ArrayList(Node) = .empty;
    var uppers = picovdb.nodesOf(min, max, 12);
    while (uppers.next()) |origin| {
        // In the order of the slots, and only those that the level has.
        var slots: std.ArrayList(Node.Slot) = .empty;
        const all = picovdb.nodesOf(min, max, 7);
        var cells: picovdb.Walk = .init(all.first, all.last, origin, 32, 128);
        while (cells.next()) |cell| {
            const tile = &table[tiles.find(cell[0], cell[2]).?];
            if (tile.page != picovdb.NONE) try slots.append(arena, .{ .slot = picovdb.upperCoordToOffset(cell), .tile = tile });
        }
        if (slots.items.len > 0) try nodes.append(arena, .init(origin, .{ .tiles = slots.items }));
    }
    return nodes.items;
}

/// Writes the head of a file whose upper blocks and region blocks start at these bytes.
fn writeHead(arena: Allocator, entries: []const GridEntry, compression: Compression, uppers_start: u64, regions_start: u64) EncodeError![]u8 {
    var writer: laze.Writer = try .init(arena, pvdb.Head);
    const grids = try arena.alloc(pvdb.Grid, entries.len);
    for (grids, entries) |*grid, entry| {
        const levels = try arena.alloc(pvdb.Level, entry.levels.len);
        for (levels, entry.levels) |*level, from| {
            const uppers = try arena.alloc(pvdb.Upper, from.nodes.len);
            for (uppers, from.nodes) |*upper, *node| {
                upper.* = node.head;
                upper.offset += uppers_start;
                upper.regions += regions_start;
            }
            level.* = .{ .bounds_min = from.grid.bounds_min, .bounds_max = from.grid.bounds_max, .uppers = try writer.list(pvdb.Upper, uppers) };
        }
        const channels = try arena.alloc(pvdb.Channel, entry.levels[0].channels.len);
        for (channels, entry.levels[0].channels) |*to, *channel| to.* = .{
            .name = try writer.list(u8, channel.name),
            .on = channel.on,
            .format = channel.format,
            .components = channel.components,
            .coding = if (entry.levels[0].grid.kind == @backingInt(picovdb.Kind.height)) .plane else Coded.of(channel.format, channel.components).coding,
            .min = channel.min,
            .max = channel.max,
            .outside = channel.outside,
            .inside = channel.inside,
        };
        grid.* = .{
            .name = try writer.list(u8, entry.name),
            .tree = try writer.list(u8, &TREE),
            .channels = try writer.list(pvdb.Channel, channels),
            .levels = try writer.list(pvdb.Level, levels),
        };
    }
    const list = try writer.list(pvdb.Grid, grids);
    const size = std.math.cast(u32, writer.bytes.items.len) orelse return error.FileTooLarge;
    const bytes = writer.finish(pvdb.Head{ .size = size, .compression = compression, .grids = list });
    @memcpy(bytes[0..4], MAGIC);
    std.mem.writeInt(u16, bytes[4..6], VERSION, .little);
    return bytes;
}

/// A block to write.
const Piece = struct {
    hash: Written.Hash = undefined,
    /// Where it is in the last file, or its own bytes.
    from: union(enum) { last: Written.Range, own: []u8, failed: EncodeError } = .{ .own = &.{} },

    fn deinit(self: *Piece, gpa: Allocator) void {
        if (self.from == .own) gpa.free(self.from.own);
    }

    /// Its size, or what went wrong.
    fn finish(self: *const Piece) EncodeError!u32 {
        return switch (self.from) {
            .last => |range| range.size,
            .own => |bytes| std.math.cast(u32, bytes.len) orelse error.FileTooLarge,
            .failed => |err| err,
        };
    }

    /// Returns where the next one starts.
    fn write(self: *const Piece, to: *Written, start: usize, last: *const Written) usize {
        const bytes = switch (self.from) {
            .last => |range| last.bytes[range.start..][0..range.size],
            .own => |own| own,
            .failed => unreachable,
        };
        @memcpy(to.bytes[start..][0..bytes.len], bytes);
        to.blocks.putAssumeCapacity(self.hash, .{ .start = start, .size = @intCast(bytes.len) });
        return start + bytes.len;
    }
};

const RegionEntry = struct {
    level: *const LevelEntry,
    what: union(enum) { lower: *const picovdb.Lower, page: u32 },
    piece: Piece = .{},
    head: pvdb.Region = undefined,
};
const UpperEntry = struct {
    level: *const LevelEntry,
    node: *Node,
    first_region: usize,
    regions: usize,
    piece: Piece = .{},
};

/// Does what flate.Compress.init does, in place. That one returns 224 KB by value,
/// with up to three copies on the stack, and threads may have only 512 KB.
fn startGzip(deflate: *flate.Compress, output: *std.Io.Writer, window: []u8) std.Io.Writer.Error!void {
    const vtable = comptime made: {
        var header: [32]u8 = undefined;
        var to: std.Io.Writer = .fixed(&header);
        var buffer: [flate.max_window_len]u8 = undefined;
        const other = flate.Compress.init(&to, &buffer, .gzip, .default) catch unreachable;
        break :made other.writer.vtable;
    };
    comptime std.debug.assert(std.meta.fieldNames(flate.Compress).len == 9); // all are set here
    try output.writeAll(flate.Container.gzip.header());
    deflate.writer = .{ .buffer = window, .vtable = vtable };
    deflate.history_len = 0;
    deflate.history_end_unhashed = false;
    deflate.bit_writer = .init(output);
    const tokens = &deflate.buffered_tokens;
    tokens.pos = 0;
    tokens.n = 0;
    @memset(&tokens.lit_freqs, 0);
    @memset(&tokens.dist_freqs, 0);
    @memset(&deflate.lookup.head, .{ .value = std.math.maxInt(u15), .is_null = true });
    deflate.lookup.chain_pos = std.math.maxInt(u15);
    deflate.container = .gzip;
    deflate.opts = .default;
    deflate.hasher = .init(.gzip);
}

test "blocks are compressed as by the standard library" {
    const gpa = testing.allocator;
    var prng: std.Random.DefaultPrng = .init(4);
    const block = try gpa.alloc(u8, 200_000);
    defer gpa.free(block);
    for (block, 0..) |*byte, i| byte.* = if (i % 1000 < 700) prng.random().uintLessThan(u8, 9) else @truncate(i / 1000);
    const lane = try gpa.create(Lane);
    defer gpa.destroy(lane);
    @memset(std.mem.asBytes(&lane.deflate), 0xaa); // as after another block
    var outputs: [2]std.Io.Writer.Allocating = .{ .init(gpa), .init(gpa) };
    defer for (&outputs) |*output| output.deinit();
    for (&outputs, 0..) |*output, i| {
        try output.ensureUnusedCapacity(64);
        if (i == 0) lane.deflate = try .init(&output.writer, &lane.window, .gzip, .default) else try startGzip(&lane.deflate, &output.writer, &lane.window);
        try lane.deflate.writer.writeAll(block);
        try lane.deflate.finish();
    }
    try testing.expectEqualSlices(u8, outputs[0].written(), outputs[1].written());
}

/// What a job needs to pack blocks. It is large, and threads have small stacks.
const Lane = struct {
    /// For one block at a time.
    arena: std.heap.ArenaAllocator,
    deflate: flate.Compress,
    window: [flate.max_window_len]u8,
};

/// Packs blocks side by side.
fn PackAll(comptime Entry: type) type {
    return struct {
        packer: *const Packer,
        entries: []Entry,

        pub fn run(self: @This(), lane: usize, first: usize, end: usize) void {
            for (self.entries[first..end]) |*entry| {
                self.packer.pack(&self.packer.lanes[lane], entry) catch |err| {
                    entry.piece.from = .{ .failed = err };
                };
            }
        }
    };
}

const Packer = struct {
    gpa: Allocator,
    file: *const picovdb.File,
    compression: Compression,
    last: *const Written,
    lanes: []Lane,
    /// Those of all levels, once they are packed.
    regions: []const RegionEntry,

    fn pack(self: *const Packer, lane: *Lane, entry: anytype) EncodeError!void {
        _ = lane.arena.reset(.retain_capacity);
        const arena = lane.arena.allocator();
        const block = if (@TypeOf(entry) == *RegionEntry) try self.regionBlock(arena, entry) else try self.upperBlock(arena, entry);
        entry.piece.hash = Written.hash(block);
        if (self.last.blocks.get(entry.piece.hash)) |range| {
            entry.piece.from = .{ .last = range };
        } else if (self.compression == .none) {
            entry.piece.from = .{ .own = try self.gpa.dupe(u8, block) };
        } else {
            var output: std.Io.Writer.Allocating = .init(self.gpa);
            defer output.deinit();
            compress(&output, lane, block) catch return error.OutOfMemory;
            entry.piece.from = .{ .own = try output.toOwnedSlice() };
        }
    }

    fn compress(output: *std.Io.Writer.Allocating, lane: *Lane, block: []const u8) !void {
        try output.ensureUnusedCapacity(64);
        try startGzip(&lane.deflate, &output.writer, &lane.window);
        try lane.deflate.writer.writeAll(block);
        try lane.deflate.finish();
    }

    fn upperBlock(self: *const Packer, arena: Allocator, entry: *const UpperEntry) EncodeError![]const u8 {
        var writer: laze.Writer = try .init(arena, pvdb.UpperBlock);
        const regions = try arena.alloc(pvdb.Region, entry.regions);
        for (regions, self.regions[entry.first_region..][0..entry.regions]) |*region, *from| {
            region.* = from.head;
            region.size = try from.piece.finish();
        }
        const upper = switch (entry.node.what) {
            .upper => |upper| upper,
            .tiles => |tiles| {
                var occupied: picovdb.UpperMask = .empty;
                const ranges = try arena.alloc([2]u16, tiles.len);
                for (tiles, ranges) |*tile, *range| {
                    occupied.set(tile.slot);
                    range.* = .{ tile.tile.lowest, tile.tile.highest };
                }
                return writer.finish(pvdb.UpperBlock{
                    .masks = try writer.list(u32, &(occupied.masks ++ occupied.masks)),
                    .regions = try writer.list(pvdb.Region, regions),
                    .channels = try oneChannel(&writer, std.mem.sliceAsBytes(ranges)),
                });
            },
        };
        const counts = picovdb.countWords(&upper.words);
        const masks = joinMasks(1024, &upper.words);
        var values: ValueWriters = try .init(arena, entry.level, .{ .children = 0, .values = counts.values });
        values.add(upper.tile_base, 0, .{ .children = 0, .values = counts.values });
        return writer.finish(pvdb.UpperBlock{
            .masks = try writer.list(u32, &masks),
            .regions = try writer.list(pvdb.Region, regions),
            .channels = try values.finish(arena, &writer),
        });
    }

    fn regionBlock(self: *const Packer, arena: Allocator, entry: *RegionEntry) EncodeError![]const u8 {
        const lower = switch (entry.what) {
            .lower => |lower| lower,
            .page => |page| {
                entry.head = .{ .size = 0, .leaves = 0, .values = picovdb.PAGE, .surface = 0 };
                const stored = try arena.create([picovdb.PAGE * 2]u8);
                plane.store(self.file.pageOf(page), stored);
                var writer: laze.Writer = try .init(arena, pvdb.RegionBlock);
                return writer.finish(pvdb.RegionBlock{
                    .masks = try writer.list(u32, &.{}),
                    .leaves = try writer.list(u32, &.{}),
                    .channels = try oneChannel(&writer, stored),
                });
            },
        };
        const counts = picovdb.countWords(&lower.words);
        const leaves = self.file.leaves.items[lower.leaf_base..][0..counts.children];
        const region = &entry.head;
        region.* = .{ .size = 0, .leaves = counts.children, .values = counts.values, .surface = 0 };
        const leaf_masks = try arena.alloc([32]u32, leaves.len);
        for (leaf_masks, leaves) |*to, *leaf| {
            to.* = joinMasks(16, &leaf.words);
            const in_leaf = picovdb.countWords(&leaf.words);
            region.values += in_leaf.values;
            region.surface += in_leaf.children;
        }
        var values: ValueWriters = try .init(arena, entry.level, .{ .children = region.surface, .values = region.values });
        values.add(lower.tile_base, 0, .{ .children = 0, .values = counts.values });
        for (leaves) |*leaf| values.add(leaf.value_base, leaf.surface_base, picovdb.countWords(&leaf.words));

        var writer: laze.Writer = try .init(arena, pvdb.RegionBlock);
        const masks = joinMasks(128, &lower.words);
        return writer.finish(pvdb.RegionBlock{
            .masks = try writer.list(u32, &masks),
            .leaves = try writer.list(u32, @ptrCast(leaf_masks)),
            .channels = try values.finish(arena, &writer),
        });
    }
};

/// The channels of a block of heights, which has only one.
fn oneChannel(writer: *laze.Writer, stored: []const u8) Allocator.Error!laze.List(laze.List(u8)) {
    const list = try writer.list(u8, stored);
    return writer.list(laze.List(u8), &.{list});
}

/// Collects the values of a block, for every channel of a grid.
const ValueWriters = struct {
    list: []ValueWriter,

    /// Room for the values of a block, which has these many in all.
    fn init(arena: Allocator, level: *const LevelEntry, counts: picovdb.Counts) !ValueWriters {
        const list = try arena.alloc(ValueWriter, level.channels.len);
        for (list, level.channels) |*writer, *channel| {
            const count: usize = if (channel.on == .active) counts.values else counts.children;
            writer.* = .{ .on = channel.on, .coded = .of(channel.format, channel.components), .from = channel.data.items, .first = channel.first, .stored = try arena.alloc(u8, channel.size() * count) };
        }
        return .{ .list = list };
    }

    /// Adds the values of a leaf, or of constant slots, which have no surface.
    fn add(self: *ValueWriters, value_base: u32, surface_base: u32, counts: picovdb.Counts) void {
        for (self.list) |*writer| {
            if (writer.on == .active) writer.run(value_base, counts.values) else writer.run(surface_base, counts.children);
        }
    }

    fn finish(self: *const ValueWriters, arena: Allocator, writer: *laze.Writer) !laze.List(laze.List(u8)) {
        const lists = try arena.alloc(laze.List(u8), self.list.len);
        for (lists, self.list) |*list, *values| list.* = try writer.list(u8, values.stored);
        return writer.list(laze.List(u8), lists);
    }
};

/// The state words of a node, then its value words.
fn joinMasks(comptime words: usize, node: *const [words]picovdb.MaskWord) [words * 2]u32 {
    var masks: [words * 2]u32 = undefined;
    for (node, masks[0..words], masks[words..]) |word, *state, *value| {
        state.* = word.state;
        value.* = word.value;
    }
    return masks;
}

/// The inverse of ValueReader.
const ValueWriter = struct {
    on: picovdb.Voxels,
    coded: Coded,
    /// The values of the grid, and the index of the first one.
    from: []const u8,
    first: u32,
    stored: []u8,
    count: usize = 0,

    fn run(self: *ValueWriter, first: u32, count: usize) void {
        if (count == 0) return;
        const size = self.coded.size();
        const from = self.from[@as(usize, first - self.first) * size ..][0 .. count * size];
        const at = self.count;
        self.count += count;
        const stored = self.stored[at * size ..][0..from.len];
        if (self.coded.coding == .raw) {
            @memcpy(stored, from);
        } else if (self.coded.format == .u8) {
            for (stored, from, 0..) |*to, value, i| to.* = value -% if (i < size) MIDDLE_U8 else from[i - size];
        } else {
            const step = self.coded.components;
            const low = self.stored[at * step ..];
            const high = self.stored[self.stored.len / 2 + at * step ..];
            for (0..step) |component| {
                var last: u16 = MIDDLE_U16;
                var i = component;
                while (i < count * step) : (i += step) {
                    const value = std.mem.readInt(u16, from[i * 2 ..][0..2], .little);
                    const difference = value -% last;
                    low[i] = @truncate(difference);
                    high[i] = @intCast(difference >> 8);
                    last = value;
                }
            }
        }
    }
};

/// Adds a grid with random masks, values, and colors if it is painted.
fn addRandomGrid(gpa: Allocator, file: *picovdb.File, random: std.Random, format: picovdb.Format, origins: []const [3]i32, painted: bool) !picovdb.Grid {
    const random_mask = struct {
        fn random_mask(r: std.Random, comptime Mask: type, count: usize) Mask {
            var mask: Mask = .empty;
            for (0..count) |_| mask.set(r.uintLessThan(usize, Mask.bit_length));
            return mask;
        }
    }.random_mask;
    var builder: picovdb.Builder = try .init(gpa, file, .distance(format, 2.5), .{ -9, 0, 9 }, .{ 100, 200, 300 });
    for (origins) |origin| {
        const upper_state = random_mask(random, picovdb.UpperMask, 20000);
        const upper_value = random_mask(random, picovdb.UpperMask, 6);
        try builder.upper(origin, &upper_state.masks, &upper_value.masks);
        for (0..upper_value.differenceWith(upper_state).count()) |_| try builder.append(random.float(f32) * 5 - 2.5);
        const lowers = upper_state.intersectWith(upper_value);
        var lower_slots = lowers.iterator(.{});
        while (lower_slots.next()) |lower_slot| {
            const state = random_mask(random, picovdb.LowerMask, 3000);
            const value = random_mask(random, picovdb.LowerMask, random.uintLessThan(usize, 40));
            try builder.lower(@intCast(lower_slot), &state.masks, &value.masks);
            for (0..value.differenceWith(state).count()) |_| try builder.append(random.float(f32) * 5 - 2.5);
            const leaves = state.intersectWith(value);
            var leaf_slots = leaves.iterator(.{});
            while (leaf_slots.next()) |leaf_slot| {
                const leaf_state = random_mask(random, picovdb.LeafMask, 200);
                const leaf_value = random_mask(random, picovdb.LeafMask, random.uintLessThan(usize, 400));
                try builder.leaf(@intCast(leaf_slot), &leaf_state.masks, &leaf_value.masks);
                for (0..leaf_value.count()) |_| try builder.append(random.float(f32) * 5 - 2.5);
            }
        }
    }
    const first = file.uppers.items[builder.grid.upper_start].tile_base;
    const values = try builder.nextValue() - first;
    if (painted) random.bytes(std.mem.sliceAsBytes(try builder.paint()));
    // Channels that this library doesn't know, on both kinds of voxels.
    for ([_]picovdb.Voxels{ .surface, .active, .surface }, [_]picovdb.Format{ .u16, .f16, .u8 }, [_]u8{ 6, 2, 3 }) |on, channel_format, components| {
        const like: picovdb.Channel = .{ .grid = 0, .name = "other", .on = on, .format = channel_format, .components = components, .max = 7, .inside = 3 };
        var channel = try like.like(gpa, file.grids.items.len, first);
        errdefer channel.deinit(gpa);
        random.bytes(try channel.data.addManyAsSlice(gpa, @as(usize, if (on == .active) values else builder.surface) * channel.size()));
        try file.channels.append(gpa, channel);
    }
    return builder.grid;
}

pub fn expectSameFile(expected: *const picovdb.File, actual: *const picovdb.File) !void {
    try testing.expectEqual(expected.names.items.len, actual.names.items.len);
    for (expected.names.items, actual.names.items) |a, b| try testing.expectEqualStrings(a, b);
    try testing.expectEqualSlices(picovdb.Grid, expected.grids.items, actual.grids.items);
    try testing.expectEqualSlices(picovdb.Root, expected.roots.items, actual.roots.items);
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(expected.uppers.items), std.mem.sliceAsBytes(actual.uppers.items));
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(expected.lowers.items), std.mem.sliceAsBytes(actual.lowers.items));
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(expected.leaves.items), std.mem.sliceAsBytes(actual.leaves.items));
    if (expected.grids.items.len > 0 and expected.grids.items[0].kind == @backingInt(picovdb.Kind.height)) {
        try expectSameHeights(expected, actual);
    } else try testing.expectEqualSlices(u8, expected.values.items, actual.values.items);
    try testing.expectEqual(expected.heights.items.len, actual.heights.items.len);
    try testing.expectEqual(expected.channels.items.len, actual.channels.items.len);
    for (expected.channels.items, actual.channels.items) |*a, *b| {
        try testing.expectEqualStrings(a.name, b.name);
        try testing.expectEqualSlices(u8, a.data.items, b.data.items);
        var same = b.*;
        same.name = a.name;
        same.data = a.data;
        try testing.expectEqual(a.*, same);
    }
}

/// Pages can be in any order, so this looks at them by tile.
fn expectSameHeights(expected: *const picovdb.File, actual: *const picovdb.File) !void {
    for (expected.grids.items, actual.grids.items) |*grid, *other| {
        for (expected.tableOf(grid), actual.tableOf(other)) |a, b| {
            try testing.expectEqual(a, picovdb.Tile{ .page = if (b.page == picovdb.NONE) picovdb.NONE else a.page, .lowest = b.lowest, .highest = b.highest });
            if (a.page != picovdb.NONE) try testing.expectEqualSlices(u16, expected.pageOf(a.page), actual.pageOf(b.page));
        }
    }
}

/// Three grids, the first and last with coarser levels. The first is painted.
fn randomFile(gpa: Allocator, seed: u64) !picovdb.File {
    var prng: std.Random.DefaultPrng = .init(seed);
    const random = prng.random();
    var file: picovdb.File = .{};
    errdefer file.deinit(gpa);
    for ([_][]const u8{ "first", "", "Zürich" }) |name| {
        const owned = try gpa.dupe(u8, name);
        errdefer gpa.free(owned);
        try file.names.append(gpa, owned);
    }
    const formats = [_]picovdb.Format{ .u8, .f16, .u16, .u8, .u16, .u16 };
    const coarser = [_]u32{ 3, picovdb.NONE, 4, picovdb.NONE, 5, picovdb.NONE };
    const painted = [_]bool{ true, false, false, true, false, false };
    for (formats, coarser, painted) |format, next, has_colors| {
        const origins = [_][3]i32{ .{ -4096, 0, 8192 }, .{ 0, 0, 0 } };
        var grid = try addRandomGrid(gpa, &file, random, format, origins[0..random.intRangeAtMost(usize, 1, 2)], has_colors);
        grid.coarser = next;
        try file.grids.append(gpa, grid);
    }
    return file;
}

test "files read back" {
    const gpa = testing.allocator;
    var file = try randomFile(gpa, 1);
    defer file.deinit(gpa);
    for ([_]Compression{ .none, .gzip }) |compression| {
        const bytes = try encode(gpa, .{}, &file, compression);
        defer gpa.free(bytes);
        var back = try decode(gpa, bytes);
        defer back.deinit(gpa);
        try expectSameFile(&file, &back);
    }
}

test "copies of grids are the same as the source" {
    const gpa = testing.allocator;
    var file = try randomFile(gpa, 4);
    defer file.deinit(gpa);
    // With only the levels that have names, which are in the order of a copy.
    const names = file.names.items.len;
    var copy: picovdb.File = .{};
    defer copy.deinit(gpa);
    for (0..names) |i| try picovdb.copyGrid(gpa, &copy, &file, i, file.names.items[i], null);
    for (0..names) |i| {
        const from = &file.grids.items[i];
        const to = &copy.grids.items[i];
        var box: picovdb.Box = .empty;
        var a: picovdb.Accessor = .init(&file, from);
        var b: picovdb.Accessor = .init(&copy, to);
        for (file.roots.items[from.upper_start..][0..from.upper_count]) |root| {
            var prng: std.Random.DefaultPrng = .init(i);
            const random = prng.random();
            for (0..20_000) |_| {
                var ijk = picovdb.keyToCoord(root.key);
                for (&ijk) |*v| v.* += random.uintLessThan(u12, 4095);
                try testing.expectEqual(a.getValue(ijk), b.getValue(ijk));
                try testing.expectEqual(a.surfaceIndex(), b.surfaceIndex());
                if (a.get(ijk) >= 2) box.add(ijk, ijk);
            }
        }
        var expected = from.*;
        expected.upper_start = to.upper_start;
        expected.coarser = picovdb.NONE;
        expected.colors = to.colors;
        expected.bounds_min = to.bounds_min;
        expected.bounds_max = to.bounds_max;
        try testing.expectEqual(expected, to.*);
        for (to.bounds_min, to.bounds_max, box.min, box.max) |low, high, min, max| try testing.expect(low <= min and high >= max);
        if (from.colors != picovdb.NONE) {
            const surface = file.leaves.items[file.lowers.items[file.uppers.items[from.upper_start + from.upper_count - 1].lower_base].leaf_base].surface_base;
            try testing.expectEqualSlices(picovdb.Color, file.colorsOf(from, 0, surface), copy.colorsOf(to, 0, surface));
        }
        var channels: usize = 0;
        for (copy.channels.items) |*channel| {
            if (channel.grid != i) continue;
            var skip = channels;
            channels += 1;
            const source = for (file.channels.items) |*other| {
                if (other.grid != i) continue;
                if (skip == 0) break other;
                skip -= 1;
            } else unreachable;
            try testing.expectEqualSlices(u8, source.data.items, channel.data.items);
        }
        try testing.expectEqual(3, channels);
    }
    // And another copy of the copy is the same in every byte.
    var again: picovdb.File = .{};
    defer again.deinit(gpa);
    for (0..names) |i| try picovdb.copyGrid(gpa, &again, &copy, i, copy.names.items[i], null);
    try expectSameFile(&copy, &again);
}

test "an empty file and an empty grid read back" {
    const gpa = testing.allocator;
    var file: picovdb.File = .{};
    defer file.deinit(gpa);
    for (0..2) |_| {
        const bytes = try encode(gpa, .{}, &file, .gzip);
        defer gpa.free(bytes);
        var back = try decode(gpa, bytes);
        defer back.deinit(gpa);
        try expectSameFile(&file, &back);
        var builder: picovdb.Builder = try .init(gpa, &file, .distance(.f32, 3), @splat(0), @splat(0));
        try builder.finish("empty");
    }
}

test "broken files are errors" {
    const gpa = testing.allocator;
    var file = try randomFile(gpa, 2);
    defer file.deinit(gpa);
    const packed_bytes = try encode(gpa, .{}, &file, .gzip);
    defer gpa.free(packed_bytes);
    const bytes = try encode(gpa, .{}, &file, .none);
    defer gpa.free(bytes);

    try testing.expectError(error.NotPicoVDB, decode(gpa, ""));
    try testing.expectError(error.NotPicoVDB, decode(gpa, "PicoVDB0" ++ @as([64]u8, @splat(0))));
    for ([_][]const u8{ packed_bytes, bytes }) |whole| {
        try testing.expectError(error.InvalidData, decode(gpa, whole[0 .. whole.len - 1]));
        try testing.expectError(error.InvalidData, decode(gpa, whole[0..40]));
    }
    bytes[4] = 2;
    try testing.expectError(error.UnsupportedVersion, decode(gpa, bytes));
    bytes[4] = 1;

    // The checksum of a block finds any change to it.
    packed_bytes[packed_bytes.len - 12] ^= 1;
    try testing.expectError(error.InvalidData, decode(gpa, packed_bytes));

    // Any change to the rest of a file is an error or another valid file.
    var prng: std.Random.DefaultPrng = .init(3);
    const random = prng.random();
    for (0..300) |i| {
        const at = if (i % 2 == 0) random.uintLessThan(usize, 600) else random.uintLessThan(usize, bytes.len);
        const old = bytes[at];
        defer bytes[at] = old;
        bytes[at] = random.int(u8);
        var back = decode(gpa, bytes) catch continue;
        back.deinit(gpa);
    }
}
