//! Reads and writes .pvdb files. laze/file.json declares them, and
//! gen/file.zig has the structs. A file keeps what the arrays of picovdb.File
//! can't derive: masks, values, and sizes. Counts, offsets, and parents are
//! worked out on reading.

const std = @import("std");
const testing = std.testing;
const flate = std.compress.flate;
const Allocator = std.mem.Allocator;
const picovdb = @import("picovdb.zig");
const laze = @import("laze.zig");
const pvdb = @import("gen/file.zig");

pub const VERSION = 1;
pub const Compression = pvdb.Compression;

const MAGIC = "PVDB";
/// Log2 of the slots per axis of each node, top first.
const TREE = [3]u8{ 5, 4, 3 };
/// The value that the first one of a run counts from.
const MIDDLE_U8 = 1 << 7;
const MIDDLE_U16 = 1 << 15;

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
        source.* = .{ .channels = try .init(&reader, &grid), .levels = try reader.items(grid.levels) };
        if (source.levels.len == 0) return error.InvalidData;
        const name = try gpa.dupe(u8, try reader.items(grid.name));
        errdefer gpa.free(name);
        try file.names.append(gpa, name);
    }

    // Full resolution first, so that grid i of the file is grid i here.
    var n: usize = 0;
    var at_level = sources.len;
    while (at_level > 0) : (n += 1) {
        var coarser = file.grids.items.len + at_level;
        at_level = 0;
        for (sources) |source| {
            if (n >= source.levels.len) continue;
            var grid = try decoder.readLevel(&reader, &file, source.channels, &source.levels[n]);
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

/// The name of the channel with paint.
const COLOR = "color";

/// How the values of a channel are stored in a block.
const Coded = struct {
    format: picovdb.Format,
    components: u8 = 1,
    coding: pvdb.Coding,

    const color: Coded = .{ .format = .u8, .components = @sizeOf(picovdb.Color), .coding = .delta };

    /// A shape. Only integers can be stored as differences.
    fn shape(format: picovdb.Format) Coded {
        return .{ .format = format, .coding = switch (format) {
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
        if (!known) return error.UnsupportedGrid;
        return .{ .format = channel.format, .components = channel.components, .coding = channel.coding };
    }

    /// Bytes per value.
    fn size(self: Coded) usize {
        return @as(usize, picovdb.formatSize(self.format)) * self.components;
    }
};

/// The channels of a grid that this reader knows. The first one is the shape,
/// which says which voxels are active.
const Channels = struct {
    values: picovdb.Values,
    shape: Coded,
    color: ?struct { index: usize, coded: Coded } = null,

    fn init(reader: *laze.Reader, grid: *const pvdb.Grid) !Channels {
        if (!std.mem.eql(u8, try reader.items(grid.tree), &TREE)) return error.UnsupportedGrid;
        const channels = try reader.items(grid.channels);
        if (channels.len == 0) return error.InvalidData;
        const channel = &channels[0];
        const kind = std.meta.stringToEnum(picovdb.Kind, try reader.items(channel.name)) orelse return error.UnsupportedGrid;
        if (channel.on != .active or channel.components != 1) return error.UnsupportedGrid;
        var known: Channels = .{
            .values = .{ .kind = kind, .format = channel.format, .min = channel.min, .max = channel.max, .outside = channel.outside, .inside = channel.inside },
            .shape = try .init(channel),
        };
        for (channels[1..], 1..) |*other, i| {
            if (!std.mem.eql(u8, try reader.items(other.name), COLOR)) continue;
            if (other.on != .surface or other.format != .u8 or other.components != @sizeOf(picovdb.Color)) return error.UnsupportedGrid;
            known.color = .{ .index = i, .coded = try .init(other) };
            break;
        }
        return known;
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
    colors: std.ArrayListAligned(u8, .@"4") = .empty,

    fn deinit(self: *Decoder) void {
        self.upper.deinit(self.gpa);
        self.region.deinit(self.gpa);
        self.colors.deinit(self.gpa);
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

    fn readLevel(self: *Decoder, reader: *laze.Reader, file: *picovdb.File, channels: Channels, level: *const pvdb.Level) !picovdb.Grid {
        var builder: picovdb.Builder = try .init(self.gpa, file, channels.values, level.bounds_min, level.bounds_max);
        self.colors.clearRetainingCapacity();
        for (try reader.items(level.uppers)) |entry| {
            if ((entry.origin[0] | entry.origin[1] | entry.origin[2]) & 4095 != 0) return error.InvalidData;
            var arena = try self.readBlock(&self.upper, entry.offset, entry.size);
            const block = try arena.root(pvdb.UpperBlock);
            const state, const value = try splitMasks(1024, try arena.items(block.masks));
            const regions = try arena.items(block.regions);
            try builder.upper(entry.origin, state, value);
            var values: ValueReader = try .init(self.gpa, &arena, try arena.items(block.channels), 0, channels.shape, &file.values);
            const tiles = picovdb.countWords(&file.uppers.lastPtr().?.words);
            if (tiles.children != regions.len) return error.InvalidData;
            try values.run(tiles.values);
            try values.end();

            var offset = entry.regions;
            const occupied = children(picovdb.UpperMask, state, value);
            var slots = occupied.iterator(.{});
            for (regions) |*region| {
                try self.readRegion(&builder, channels, region, offset, @intCast(slots.next().?));
                offset = std.math.add(u64, offset, region.size) catch return error.InvalidData;
            }
        }
        if (channels.color != null) @memcpy(try builder.paint(), std.mem.bytesAsSlice(picovdb.Color, self.colors.items));
        return builder.grid;
    }

    fn readRegion(self: *Decoder, builder: *picovdb.Builder, channels: Channels, region: *const pvdb.Region, offset: u64, slot: u32) !void {
        const file = builder.file;
        const surface = builder.surface;
        var arena = try self.readBlock(&self.region, offset, region.size);
        const block = try arena.root(pvdb.RegionBlock);
        const state, const value = try splitMasks(128, try arena.items(block.masks));
        const leaves = try arena.items(block.leaves);
        try builder.lower(slot, state, value);
        const stored = try arena.items(block.channels);
        var values: ValueReader = try .init(self.gpa, &arena, stored, 0, channels.shape, &file.values);
        var colors: ?ValueReader = if (channels.color) |color| try .init(self.gpa, &arena, stored, color.index, color.coded, &self.colors) else null;
        const tiles = picovdb.countWords(&file.lowers.lastPtr().?.words);
        if (tiles.children != region.leaves or leaves.len != @as(usize, tiles.children) * 32) return error.InvalidData;
        try values.run(tiles.values);

        const occupied = children(picovdb.LowerMask, state, value);
        var slots = occupied.iterator(.{});
        var masks = std.mem.window(u32, leaves, 32, 32);
        while (slots.next()) |leaf_slot| {
            const words = masks.next().?;
            try builder.leaf(@intCast(leaf_slot), words[0..16], words[16..32]);
            const counts = picovdb.countWords(&file.leaves.lastPtr().?.words);
            try values.run(counts.values);
            if (colors) |*reader| try reader.run(counts.children);
        }
        try values.end();
        if (colors) |*reader| try reader.end();
        if (values.count != region.values or builder.surface - surface != region.surface) return error.InvalidData;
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
    out: *std.ArrayListAligned(u8, .@"4"),
    coded: Coded,
    stored: []const u8,
    /// Values read so far.
    count: usize = 0,

    fn init(gpa: Allocator, arena: *laze.Reader, channels: []const laze.List(u8), index: usize, coded: Coded, out: *std.ArrayListAligned(u8, .@"4")) !ValueReader {
        if (index >= channels.len) return error.InvalidData;
        return .{ .gpa = gpa, .out = out, .coded = coded, .stored = try arena.items(channels[index]) };
    }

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
            const low = self.stored[from..];
            const high = self.stored[self.stored.len / 2 + from ..];
            var value: u16 = MIDDLE_U16;
            for (0..count) |i| {
                value +%= low[i] | @as(u16, high[i]) << 8;
                std.mem.writeInt(u16, out[i * 2 ..][0..2], value, .little);
            }
        }
    }

    fn end(self: *const ValueReader) !void {
        if (self.count * self.coded.size() != self.stored.len) return error.InvalidData;
    }
};

pub const EncodeError = error{FileTooLarge} || Allocator.Error;

/// Writes a file. All levels of a grid must have the same kind of values, and
/// all or none of them paint.
pub fn encode(gpa: Allocator, file: *const picovdb.File, compression: Compression) EncodeError![]u8 {
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var encoder: Encoder = .{
        .gpa = gpa,
        .file = file,
        .window = if (compression == .gzip) try arena.alloc(u8, flate.max_window_len) else null,
    };
    defer encoder.deinit();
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
            try levels.append(arena, .{ .grid = grid, .uppers = try arena.alloc(pvdb.Upper, grid.upper_count) });
        }
        entry.* = .{ .name = name, .levels = levels.items };
        most_levels = @max(most_levels, levels.items.len);
    }
    // The coarsest level of every grid comes first, so a reader has something to show early.
    for (0..most_levels) |n| {
        for (grids) |*entry| {
            if (n < entry.levels.len) try encoder.writeLevel(&entry.levels[entry.levels.len - 1 - n]);
        }
    }

    // The offsets don't change the size of the head.
    const uppers = (try writeHead(arena, grids, compression, 0, 0)).len;
    const regions = uppers + encoder.uppers.items.len;
    const head = try writeHead(arena, grids, compression, uppers, regions);
    return std.mem.concat(gpa, u8, &.{ head, encoder.uppers.items, encoder.regions.items });
}

const GridEntry = struct { name: []const u8, levels: []const LevelEntry };
const LevelEntry = struct { grid: *const picovdb.Grid, uppers: []pvdb.Upper };

/// Writes the head of a file whose upper blocks and region blocks start at these bytes.
fn writeHead(arena: Allocator, entries: []const GridEntry, compression: Compression, uppers_start: u64, regions_start: u64) EncodeError![]u8 {
    var writer: laze.Writer = try .init(arena, pvdb.Head);
    const grids = try arena.alloc(pvdb.Grid, entries.len);
    for (grids, entries) |*grid, entry| {
        const levels = try arena.alloc(pvdb.Level, entry.levels.len);
        for (levels, entry.levels) |*level, from| {
            const uppers = try arena.dupe(pvdb.Upper, from.uppers);
            for (uppers) |*upper| {
                upper.offset += uppers_start;
                upper.regions += regions_start;
            }
            level.* = .{ .bounds_min = from.grid.bounds_min, .bounds_max = from.grid.bounds_max, .uppers = try writer.list(pvdb.Upper, uppers) };
        }
        const first = entry.levels[0].grid;
        const values: picovdb.Values = .of(first);
        const coded: Coded = .shape(values.format);
        var channels: [2]pvdb.Channel = undefined;
        channels[0] = .{
            .name = try writer.list(u8, @tagName(values.kind)),
            .on = .active,
            .format = coded.format,
            .components = coded.components,
            .coding = coded.coding,
            .min = values.min,
            .max = values.max,
            .outside = values.outside,
            .inside = values.inside,
        };
        if (first.colors != picovdb.NONE) channels[1] = .{
            .name = try writer.list(u8, COLOR),
            .on = .surface,
            .format = Coded.color.format,
            .components = Coded.color.components,
            .coding = Coded.color.coding,
            .min = 0,
            .max = 1,
            .outside = 0,
            .inside = 0,
        };
        grid.* = .{
            .name = try writer.list(u8, entry.name),
            .tree = try writer.list(u8, &TREE),
            .channels = try writer.list(pvdb.Channel, channels[0..channelCount(first)]),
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

/// The shape, and the colors of a painted grid.
fn channelCount(grid: *const picovdb.Grid) usize {
    return if (grid.colors == picovdb.NONE) 1 else 2;
}

const Encoder = struct {
    gpa: Allocator,
    file: *const picovdb.File,
    window: ?[]u8,
    /// The upper blocks come before all region blocks, so that one read right
    /// after the head finds where everything is.
    uppers: std.ArrayList(u8) = .empty,
    regions: std.ArrayList(u8) = .empty,

    fn deinit(self: *Encoder) void {
        self.uppers.deinit(self.gpa);
        self.regions.deinit(self.gpa);
    }

    /// Adds a block to a list, and returns its size.
    fn append(self: *Encoder, out: *std.ArrayList(u8), block: []const u8) EncodeError!u32 {
        const start = out.items.len;
        if (self.window) |window| {
            var output: std.Io.Writer.Allocating = .fromArrayList(self.gpa, out);
            defer out.* = output.toArrayList();
            compress(&output, window, block) catch return error.OutOfMemory;
        } else {
            try out.appendSlice(self.gpa, block);
        }
        return std.math.cast(u32, out.items.len - start) orelse error.FileTooLarge;
    }

    fn compress(output: *std.Io.Writer.Allocating, window: []u8, block: []const u8) !void {
        try output.ensureUnusedCapacity(64);
        var deflate: flate.Compress = try .init(&output.writer, window, .gzip, .default);
        try deflate.writer.writeAll(block);
        try deflate.finish();
    }

    fn writeLevel(self: *Encoder, level: *const LevelEntry) EncodeError!void {
        var scratch_state: std.heap.ArenaAllocator = .init(self.gpa);
        defer scratch_state.deinit();
        const scratch = scratch_state.allocator();

        const grid = level.grid;
        const coded: Coded = .shape(@fromBackingInt(@intCast(grid.format)));
        for (level.uppers, self.file.roots.items[grid.upper_start..][0..grid.upper_count], self.file.uppers.items[grid.upper_start..][0..grid.upper_count]) |*entry, root, *upper| {
            _ = scratch_state.reset(.retain_capacity);
            entry.* = .{ .origin = picovdb.keyToCoord(root.key), .size = 0, .offset = 0, .regions = self.regions.items.len };
            const counts = picovdb.countWords(&upper.words);
            var writer: laze.Writer = try .init(scratch, pvdb.UpperBlock);
            const masks = joinMasks(1024, &upper.words);
            const regions = try scratch.alloc(pvdb.Region, counts.children);
            for (regions, self.file.lowers.items[upper.lower_base..][0..counts.children]) |*region, *lower| region.* = try self.writeRegion(grid, lower);
            var values: ValueWriter = try .init(scratch, self.file, coded, counts.values);
            values.run(upper.tile_base, counts.values);
            const block: pvdb.UpperBlock = .{
                .masks = try writer.list(u32, &masks),
                .regions = try writer.list(pvdb.Region, regions),
                // Constant slots have no surface, so no colors.
                .channels = try writeChannels(&writer, grid, values.stored, &.{}),
            };
            entry.offset = self.uppers.items.len;
            entry.size = try self.append(&self.uppers, writer.finish(block));
        }
    }

    fn writeRegion(self: *Encoder, grid: *const picovdb.Grid, lower: *const picovdb.Lower) EncodeError!pvdb.Region {
        const counts = picovdb.countWords(&lower.words);
        const leaves = self.file.leaves.items[lower.leaf_base..][0..counts.children];
        var region: pvdb.Region = .{ .size = 0, .leaves = counts.children, .values = counts.values, .surface = 0 };
        const leaf_masks = try self.gpa.alloc([32]u32, leaves.len);
        defer self.gpa.free(leaf_masks);
        for (leaf_masks, leaves) |*to, *leaf| {
            to.* = joinMasks(16, &leaf.words);
            const in_leaf = picovdb.countWords(&leaf.words);
            region.values += in_leaf.values;
            region.surface += in_leaf.children;
        }
        const painted = grid.colors != picovdb.NONE;
        var values: ValueWriter = try .init(self.gpa, self.file, .shape(@fromBackingInt(@intCast(grid.format))), region.values);
        defer self.gpa.free(values.stored);
        var colors: ValueWriter = try .init(self.gpa, self.file, .color, if (painted) region.surface else 0);
        defer self.gpa.free(colors.stored);
        values.run(lower.tile_base, counts.values);
        for (leaves) |*leaf| {
            const in_leaf = picovdb.countWords(&leaf.words);
            values.run(leaf.value_base, in_leaf.values);
            if (painted) colors.run(@as(usize, grid.colors) + leaf.surface_base, in_leaf.children);
        }

        var writer: laze.Writer = try .init(self.gpa, pvdb.RegionBlock);
        defer writer.deinit();
        const masks = joinMasks(128, &lower.words);
        const block: pvdb.RegionBlock = .{
            .masks = try writer.list(u32, &masks),
            .leaves = try writer.list(u32, @ptrCast(leaf_masks)),
            .channels = try writeChannels(&writer, grid, values.stored, colors.stored),
        };
        region.size = try self.append(&self.regions, writer.finish(block));
        return region;
    }
};

fn writeChannels(writer: *laze.Writer, grid: *const picovdb.Grid, values: []const u8, colors: []const u8) !laze.List(laze.List(u8)) {
    const channels = [_]laze.List(u8){ try writer.list(u8, values), try writer.list(u8, colors) };
    return writer.list(laze.List(u8), channels[0..channelCount(grid)]);
}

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
    file: *const picovdb.File,
    coded: Coded,
    stored: []u8,
    count: usize = 0,

    /// The caller frees stored.
    fn init(gpa: Allocator, file: *const picovdb.File, coded: Coded, count: usize) !ValueWriter {
        return .{ .file = file, .coded = coded, .stored = try gpa.alloc(u8, count * coded.size()) };
    }

    fn run(self: *ValueWriter, first: usize, count: usize) void {
        const size = self.coded.size();
        const from = self.file.values.items[first * size ..][0 .. count * size];
        const at = self.count;
        self.count += count;
        const stored = self.stored[at * size ..][0..from.len];
        if (self.coded.coding == .raw) {
            @memcpy(stored, from);
        } else if (self.coded.format == .u8) {
            for (stored, from, 0..) |*to, value, i| to.* = value -% if (i < size) MIDDLE_U8 else from[i - size];
        } else {
            const low = self.stored[at..];
            const high = self.stored[self.stored.len / 2 + at ..];
            var last: u16 = MIDDLE_U16;
            for (0..count) |i| {
                const value = std.mem.readInt(u16, from[i * 2 ..][0..2], .little);
                const difference = value -% last;
                low[i] = @truncate(difference);
                high[i] = @intCast(difference >> 8);
                last = value;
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
    if (painted) random.bytes(std.mem.sliceAsBytes(try builder.paint()));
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
    try testing.expectEqualSlices(u8, expected.values.items, actual.values.items);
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
        const bytes = try encode(gpa, &file, compression);
        defer gpa.free(bytes);
        var back = try decode(gpa, bytes);
        defer back.deinit(gpa);
        try expectSameFile(&file, &back);
    }
}

test "an empty file and an empty grid read back" {
    const gpa = testing.allocator;
    var file: picovdb.File = .{};
    defer file.deinit(gpa);
    for (0..2) |_| {
        const bytes = try encode(gpa, &file, .gzip);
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
    const packed_bytes = try encode(gpa, &file, .gzip);
    defer gpa.free(packed_bytes);
    const bytes = try encode(gpa, &file, .none);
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
