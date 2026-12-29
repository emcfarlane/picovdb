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

    // Full resolution first, so that grid i of the file is grid i here.
    var n: usize = 0;
    var at_level = sources.len;
    while (at_level > 0) : (n += 1) {
        var coarser = file.grids.items.len + at_level;
        at_level = 0;
        for (sources) |source| {
            if (n >= source.levels.len) continue;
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

/// The names of the channels with paint, and with where the points are.
const COLOR = "color";
const POSITION = "position";

/// How the values of a channel are stored in a block.
const Coded = struct {
    format: picovdb.Format,
    components: u8,
    coding: pvdb.Coding,
    /// Bytes from one value to the next in the arrays. A position takes whole
    /// words, as shaders read it. All else is packed.
    stride: u32,

    /// The coding of a format. Only integers can be stored as differences. The
    /// positions in a voxel are in order, so their x compresses well on its own.
    fn codingOf(format: picovdb.Format, on: picovdb.Voxels) pvdb.Coding {
        return switch (format) {
            .u8 => if (on == .points) .planes else .delta,
            .u16 => .delta,
            else => .raw,
        };
    }

    fn of(channel: *const picovdb.Channel) Coded {
        const is_position = channel.on == .points and std.mem.eql(u8, channel.name, POSITION);
        return .{ .format = channel.format, .components = channel.components, .stride = if (is_position) 4 * picovdb.formatSize(channel.format) else channel.size(), .coding = codingOf(channel.format, channel.on) };
    }

    fn init(channel: *const pvdb.Channel, is_position: bool) !Coded {
        const known = switch (channel.format) {
            .u8 => channel.coding == .raw or channel.coding == .delta or (channel.coding == .planes and channel.on == .points),
            .u16 => channel.coding == .raw or channel.coding == .delta,
            .f16, .f32 => channel.coding == .raw,
            _ => false,
        };
        if (!known or channel.components == 0) return error.UnsupportedGrid;
        return .{ .format = channel.format, .components = channel.components, .coding = channel.coding, .stride = picovdb.formatSize(channel.format) * @as(u32, if (is_position) 4 else channel.components) };
    }

    /// Bytes per value in a block.
    fn size(self: Coded) usize {
        return @as(usize, picovdb.formatSize(self.format)) * self.components;
    }
};

const Bytes = std.ArrayListAligned(u8, .@"4");

/// The channels of a grid. The first one is the shape, which says which voxels
/// are active. Of the others, only the colors and the positions have a place in
/// the arrays.
const Channels = struct {
    values: picovdb.Values,
    list: []const Channel,
    /// Whether colors or positions follow the values.
    has_words: bool,

    const Channel = struct {
        on: picovdb.Voxels,
        coded: Coded,
        use: enum { shape, words, other },
        channel: *const pvdb.Channel,
        name: []const u8,
    };

    fn init(arena: Allocator, reader: *laze.Reader, grid: *const pvdb.Grid) !Channels {
        if (!std.mem.eql(u8, try reader.items(grid.tree), &TREE)) return error.UnsupportedGrid;
        const channels = try reader.items(grid.channels);
        if (channels.len == 0) return error.InvalidData;
        const shape = &channels[0];
        const shape_name = try reader.items(shape.name); // the reader allows each list once
        const kind = std.meta.stringToEnum(picovdb.Kind, shape_name) orelse return error.UnsupportedGrid;
        const is_points = kind == .points;
        if (shape.on != .active or shape.components != 1 or (is_points and shape.format != .u16)) return error.UnsupportedGrid;
        // What else a voxel has: colors on the surface, or points.
        const on: picovdb.Voxels = if (is_points) .points else .surface;
        const components: u8 = if (is_points) 3 else @sizeOf(picovdb.Color);
        var values: picovdb.Values = .{ .kind = kind, .format = shape.format, .min = shape.min, .max = shape.max, .outside = shape.outside, .inside = shape.inside };
        const list = try arena.alloc(Channel, channels.len);
        var has_words = false;
        for (list, channels, 0..) |*to, *channel, i| {
            const name = if (i == 0) shape_name else try reader.items(channel.name);
            const is_words = i > 0 and !has_words and std.mem.eql(u8, name, if (is_points) POSITION else COLOR);
            if (is_points and has_words and std.mem.eql(u8, name, POSITION)) return error.UnsupportedGrid; // a second one
            if (is_words and (channel.on != on or channel.components != components)) return error.UnsupportedGrid;
            if (is_words and is_points) {
                if (channel.coding != Coded.codingOf(channel.format, .points)) return error.UnsupportedGrid;
                values = .points(channel.format);
            } else if (is_words and channel.format != .u8) return error.UnsupportedGrid;
            has_words = has_words or is_words;
            if (channel.on != .active and channel.on != on) return error.UnsupportedGrid;
            to.* = .{ .on = channel.on, .coded = try .init(channel, is_words and is_points), .use = if (i == 0) .shape else if (is_words) .words else .other, .channel = channel, .name = name };
        }
        if (is_points and !has_words) return error.UnsupportedGrid;
        return .{ .values = values, .list = list, .has_words = has_words };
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
    /// The colors or positions of the level so far. They follow its values.
    words: Bytes = .empty,
    /// Where the values of each channel go, and those of the last block.
    outs: std.ArrayList(*Bytes) = .empty,
    readers: std.ArrayList(ValueReader) = .empty,

    fn deinit(self: *Decoder) void {
        self.upper.deinit(self.gpa);
        self.region.deinit(self.gpa);
        self.words.deinit(self.gpa);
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
        self.words.clearRetainingCapacity();
        self.outs.clearRetainingCapacity();
        try file.channels.ensureUnusedCapacity(self.gpa, channels.list.len); // so that they stay where they are
        for (channels.list) |*channel| try self.outs.append(self.gpa, switch (channel.use) {
            .shape => &file.values,
            .words => &self.words,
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
            try self.readValues(channels, null, tiles.values);
            try self.endValues();

            var offset = entry.regions;
            const occupied = children(picovdb.UpperMask, state, value);
            var slots = occupied.iterator(.{});
            for (regions) |*region| {
                try self.readRegion(&builder, channels, region, offset, @intCast(slots.next().?));
                offset = std.math.add(u64, offset, region.size) catch return error.InvalidData;
            }
        }
        if (channels.has_words) @memcpy(try builder.addWords(), self.words.items);
        return builder.grid;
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
        try self.readValues(channels, null, tiles.values);

        const occupied = children(picovdb.LowerMask, state, value);
        var slots = occupied.iterator(.{});
        var masks = std.mem.window(u32, leaves, 32, 32);
        while (slots.next()) |leaf_slot| {
            const words = masks.next().?;
            try builder.leaf(@intCast(leaf_slot), words[0..16], words[16..32]);
            try self.readValues(channels, builder, picovdb.countWords(&file.leaves.lastPtr().?.words).values);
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

    /// Reads those of the last leaf of the builder. For null, reads those of
    /// the constant slots, which have no surface, and no points either.
    fn readValues(self: *Decoder, channels: *const Channels, builder: ?*picovdb.Builder, values: u32) !void {
        const readers = self.readers.items;
        try readers[0].run(values);
        var counts: picovdb.Counts = .{ .children = 0, .values = values };
        if (builder) |own| {
            const file = own.file;
            const leaf = file.leaves.lastPtr().?;
            if (channels.values.kind == .points) {
                const ends = file.valuesAs(.u16, leaf.value_base, values);
                if (picovdb.countWords(&leaf.words).children > 0 or !std.sort.isSorted(u16, ends, {}, std.sort.asc(u16))) return error.InvalidData;
                try own.endLeaf();
            }
            counts = file.countLeaf(&own.grid, leaf);
        } else if (channels.values.kind == .points and values > 0) return error.InvalidData;
        for (readers[1..]) |*reader| try reader.run(if (reader.on == .active) counts.values else counts.children);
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
        const stride = self.coded.stride;
        const out = try self.out.addManyAsSlice(self.gpa, count * stride);
        if (stride > size) @memset(out, 0);
        if (self.coded.coding == .planes) {
            const plane = self.stored.len / size;
            for (0..size) |component| {
                var value: u8 = MIDDLE_U8;
                for (self.stored[component * plane + from ..][0..count], 0..) |difference, i| {
                    value +%= difference;
                    out[i * stride + component] = value;
                }
            }
        } else if (self.coded.coding == .raw) {
            if (stride == size) @memcpy(out, stored) else for (0..count) |i| @memcpy(out[i * stride ..][0..size], stored[i * size ..][0..size]);
        } else if (self.coded.format == .u8) {
            for (out, stored, 0..) |*to, difference, i| to.* = difference +% if (i < size) MIDDLE_U8 else out[i - size];
        } else {
            const step = self.coded.components;
            const low = self.stored[from * step ..];
            const high = self.stored[self.stored.len / 2 + from * step ..];
            for (0..step) |component| {
                var value: u16 = MIDDLE_U16;
                for (0..count) |i| {
                    const at = i * step + component;
                    value +%= low[at] | @as(u16, high[at]) << 8;
                    std.mem.writeInt(u16, out[i * stride + component * 2 ..][0..2], value, .little);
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
                (grid.words == picovdb.NONE) == (first.words == picovdb.NONE));
            const values: picovdb.Values = .of(grid);
            const shape = values.ofVoxels();
            var channels: std.ArrayList(picovdb.Channel) = .empty;
            try channels.append(arena, .{ .grid = 0, .name = @tagName(shape.kind), .on = .active, .format = shape.format, .components = 1, .min = shape.min, .max = shape.max, .outside = shape.outside, .inside = shape.inside, .data = file.values });
            if (grid.words != picovdb.NONE) try channels.append(arena, .{ .grid = 0, .name = if (values.kind == .points) POSITION else COLOR, .on = if (values.kind == .points) .points else .surface, .format = if (values.kind == .points) values.format else .u8, .components = if (values.kind == .points) 3 else @sizeOf(picovdb.Color), .data = .fromOwnedSlice(@alignCast(file.values.items[@as(usize, grid.words) * 4 ..])) });
            for (file.channels.items) |channel| {
                if (channel.grid == index) try channels.append(arena, channel);
            }
            if (levels.items.len > 0) std.debug.assert(channels.items.len == levels.items[0].channels.len);
            try levels.append(arena, .{ .grid = grid, .channels = channels.items, .uppers = try arena.alloc(pvdb.Upper, grid.upper_count) });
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
            for (level.uppers, level.grid.upper_start..) |*head, i| {
                const upper = &file.uppers.items[i];
                const lowers = file.lowers.items[upper.lower_base..][0..picovdb.countWords(&upper.words).children];
                try uppers.append(arena, .{ .level = level, .upper = upper, .head = head, .first_region = regions.items.len, .regions = lowers.len });
                head.* = .{ .origin = picovdb.keyToCoord(file.roots.items[i].key), .size = 0, .offset = 0, .regions = 0 };
                for (lowers) |*lower| try regions.append(arena, .{ .level = level, .lower = lower });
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
        entry.head.regions = regions_size;
        for (regions.items[entry.first_region..][0..entry.regions]) |*region| regions_size += try region.piece.finish();
    }
    // An upper block has the sizes of its regions.
    jobs.each(uppers.items.len, 1, PackAll(UpperEntry){ .packer = &packer, .entries = uppers.items });
    var uppers_size: u64 = 0;
    for (uppers.items) |*entry| {
        entry.head.offset = uppers_size;
        entry.head.size = try entry.piece.finish();
        uppers_size += entry.head.size;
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
const LevelEntry = struct { grid: *const picovdb.Grid, channels: []const picovdb.Channel, uppers: []pvdb.Upper };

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
        const channels = try arena.alloc(pvdb.Channel, entry.levels[0].channels.len);
        for (channels, entry.levels[0].channels) |*to, *channel| to.* = .{
            .name = try writer.list(u8, channel.name),
            .on = channel.on,
            .format = channel.format,
            .components = channel.components,
            .coding = Coded.of(channel).coding,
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
    lower: *const picovdb.Lower,
    piece: Piece = .{},
    head: pvdb.Region = undefined,
};
const UpperEntry = struct {
    level: *const LevelEntry,
    upper: *const picovdb.Upper,
    /// What the head of the file says about it.
    head: *pvdb.Upper,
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
        const upper = entry.upper;
        const counts = picovdb.countWords(&upper.words);
        var writer: laze.Writer = try .init(arena, pvdb.UpperBlock);
        const masks = joinMasks(1024, &upper.words);
        const regions = try arena.alloc(pvdb.Region, entry.regions);
        for (regions, self.regions[entry.first_region..][0..entry.regions]) |*region, *from| {
            region.* = from.head;
            region.size = try from.piece.finish();
        }
        var values: ValueWriters = try .init(arena, entry.level, .{ .children = 0, .values = counts.values });
        values.add(upper.tile_base, 0, .{ .children = 0, .values = counts.values });
        return writer.finish(pvdb.UpperBlock{
            .masks = try writer.list(u32, &masks),
            .regions = try writer.list(pvdb.Region, regions),
            .channels = try values.finish(arena, &writer),
        });
    }

    fn regionBlock(self: *const Packer, arena: Allocator, entry: *RegionEntry) EncodeError![]const u8 {
        const lower = entry.lower;
        const counts = picovdb.countWords(&lower.words);
        const leaves = self.file.leaves.items[lower.leaf_base..][0..counts.children];
        const region = &entry.head;
        region.* = .{ .size = 0, .leaves = counts.children, .values = counts.values, .surface = 0 };
        const leaf_masks = try arena.alloc([32]u32, leaves.len);
        for (leaf_masks, leaves) |*to, *leaf| {
            to.* = joinMasks(16, &leaf.words);
            const in_leaf = self.file.countLeaf(entry.level.grid, leaf);
            region.values += in_leaf.values;
            region.surface += in_leaf.children;
        }
        var values: ValueWriters = try .init(arena, entry.level, .{ .children = region.surface, .values = region.values });
        values.add(lower.tile_base, 0, .{ .children = 0, .values = counts.values });
        for (leaves) |*leaf| values.add(leaf.value_base, leaf.surface_base, self.file.countLeaf(entry.level.grid, leaf));

        var writer: laze.Writer = try .init(arena, pvdb.RegionBlock);
        const masks = joinMasks(128, &lower.words);
        return writer.finish(pvdb.RegionBlock{
            .masks = try writer.list(u32, &masks),
            .leaves = try writer.list(u32, @ptrCast(leaf_masks)),
            .channels = try values.finish(arena, &writer),
        });
    }
};

/// Collects the values of a block, for every channel of a grid.
const ValueWriters = struct {
    list: []ValueWriter,

    /// Room for the values of a block, which has these many in all.
    fn init(arena: Allocator, level: *const LevelEntry, counts: picovdb.Counts) !ValueWriters {
        const list = try arena.alloc(ValueWriter, level.channels.len);
        for (list, level.channels) |*writer, *channel| {
            const count: usize = if (channel.on == .active) counts.values else counts.children;
            writer.* = .{ .on = channel.on, .coded = .of(channel), .from = channel.data.items, .first = channel.first, .stored = try arena.alloc(u8, channel.size() * count) };
        }
        return .{ .list = list };
    }

    /// Adds the values of a leaf, or of constant slots, which have no surface
    /// and no points.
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
        const stride = self.coded.stride;
        const from = self.from[@as(usize, first - self.first) * stride ..][0 .. count * stride];
        const at = self.count;
        self.count += count;
        const stored = self.stored[at * size ..][0 .. count * size];
        if (self.coded.coding == .planes) {
            const plane = self.stored.len / size;
            for (0..size) |component| {
                var last: u8 = MIDDLE_U8;
                for (self.stored[component * plane + at ..][0..count], 0..) |*to, i| {
                    const value = from[i * stride + component];
                    to.* = value -% last;
                    last = value;
                }
            }
        } else if (self.coded.coding == .raw) {
            if (stride == size) @memcpy(stored, from) else for (0..count) |i| @memcpy(stored[i * size ..][0..size], from[i * stride ..][0..size]);
        } else if (self.coded.format == .u8) {
            for (stored, from, 0..) |*to, value, i| to.* = value -% if (i < size) MIDDLE_U8 else from[i - size];
        } else {
            const step = self.coded.components;
            const low = self.stored[at * step ..];
            const high = self.stored[self.stored.len / 2 + at * step ..];
            for (0..step) |component| {
                var last: u16 = MIDDLE_U16;
                for (0..count) |i| {
                    const to = i * step + component;
                    const value = std.mem.readInt(u16, from[i * stride + component * 2 ..][0..2], .little);
                    const difference = value -% last;
                    low[to] = @truncate(difference);
                    high[to] = @intCast(difference >> 8);
                    last = value;
                }
            }
        }
    }
};

/// Adds a grid with random masks, values, and colors if it is painted.
fn addRandomGrid(gpa: Allocator, file: *picovdb.File, random: std.Random, kind: picovdb.Values, origins: []const [3]i32, painted: bool) !picovdb.Grid {
    const random_mask = struct {
        fn random_mask(r: std.Random, comptime Mask: type, count: usize) Mask {
            var mask: Mask = .empty;
            for (0..count) |_| mask.set(r.uintLessThan(usize, Mask.bit_length));
            return mask;
        }
    }.random_mask;
    var builder: picovdb.Builder = try .init(gpa, file, kind, .{ -9, 0, 9 }, .{ 100, 200, 300 });
    const is_points = kind.kind == .points;
    for (origins) |origin| {
        const upper_state = random_mask(random, picovdb.UpperMask, 20000);
        var upper_value = random_mask(random, picovdb.UpperMask, 6);
        if (is_points) upper_value.setIntersection(upper_state); // only leaves have points
        try builder.upper(origin, &upper_state.masks, &upper_value.masks);
        for (0..upper_value.differenceWith(upper_state).count()) |_| try builder.append(random.float(f32) * 5 - 2.5);
        const lowers = upper_state.intersectWith(upper_value);
        var lower_slots = lowers.iterator(.{});
        while (lower_slots.next()) |lower_slot| {
            const state = random_mask(random, picovdb.LowerMask, 3000);
            var value = random_mask(random, picovdb.LowerMask, random.uintLessThan(usize, 40));
            if (is_points) value.setIntersection(state);
            try builder.lower(@intCast(lower_slot), &state.masks, &value.masks);
            for (0..value.differenceWith(state).count()) |_| try builder.append(random.float(f32) * 5 - 2.5);
            const leaves = state.intersectWith(value);
            var leaf_slots = leaves.iterator(.{});
            while (leaf_slots.next()) |leaf_slot| {
                const leaf_state = random_mask(random, picovdb.LeafMask, if (is_points) 0 else 200);
                const leaf_value = random_mask(random, picovdb.LeafMask, random.uintLessThan(usize, 400));
                try builder.leaf(@intCast(leaf_slot), &leaf_state.masks, &leaf_value.masks);
                var end: u32 = 0;
                for (0..leaf_value.count()) |_| {
                    end += random.uintLessThan(u32, 4); // a voxel can also be active without points
                    try builder.append(if (is_points) @floatFromInt(end) else random.float(f32) * 5 - 2.5);
                }
                if (is_points) try builder.endLeaf();
            }
        }
    }
    const first = file.uppers.items[builder.grid.upper_start].tile_base;
    const values = try builder.nextValue() - first;
    if (painted) random.bytes(std.mem.sliceAsBytes(try builder.paint()));
    if (is_points) switch (kind.format) {
        _ => unreachable,
        inline else => |format| for (try builder.place(format)) |*position| {
            random.bytes(std.mem.sliceAsBytes(position[0..3]));
            position[3] = 0;
        },
    };
    const more: picovdb.Voxels = if (is_points) .points else .surface;
    // Channels that this library doesn't know, on both kinds of voxels.
    for ([_]picovdb.Voxels{ more, .active, more }, [_]picovdb.Format{ .u16, .f16, .u8 }, [_]u8{ 6, 2, 3 }) |on, channel_format, components| {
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
    try testing.expectEqualSlices(u8, expected.values.items, actual.values.items);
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

/// Seven grids, the first and third with coarser levels. The first is painted,
/// and the last four have points, one in each format.
fn randomFile(gpa: Allocator, seed: u64) !picovdb.File {
    var prng: std.Random.DefaultPrng = .init(seed);
    const random = prng.random();
    var file: picovdb.File = .{};
    errdefer file.deinit(gpa);
    for ([_][]const u8{ "first", "", "Zürich", "dust", "fine dust", "half dust", "float dust" }) |name| {
        const owned = try gpa.dupe(u8, name);
        errdefer gpa.free(owned);
        try file.names.append(gpa, owned);
    }
    const u8s: picovdb.Values = .distance(.u8, 2.5);
    const u16s: picovdb.Values = .distance(.u16, 2.5);
    const kinds = [_]picovdb.Values{ u8s, .distance(.f16, 2.5), u16s, .points(.u8), .points(.u16), .points(.f16), .points(.f32), u8s, u16s, u16s };
    const coarser = [_]u32{ 7, picovdb.NONE, 8, picovdb.NONE, picovdb.NONE, picovdb.NONE, picovdb.NONE, picovdb.NONE, 9, picovdb.NONE };
    const painted = [_]bool{ true, false, false, false, false, false, false, true, false, false };
    for (kinds, coarser, painted) |kind, next, has_colors| {
        const origins = [_][3]i32{ .{ -4096, 0, 8192 }, .{ 0, 0, 0 } };
        var grid = try addRandomGrid(gpa, &file, random, kind, origins[0..random.intRangeAtMost(usize, 1, 2)], has_colors);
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
                if (from.kind == @backingInt(picovdb.Kind.points)) {
                    switch (@as(picovdb.Format, @fromBackingInt(@intCast(from.format)))) {
                        _ => unreachable,
                        inline else => |format| try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(a.points(format, ijk)), std.mem.sliceAsBytes(b.points(format, ijk))),
                    }
                } else try testing.expectEqual(a.getValue(ijk), b.getValue(ijk));
                try testing.expectEqual(a.surfaceIndex(), b.surfaceIndex());
                if (a.get(ijk) >= 2) box.add(ijk, ijk);
            }
        }
        var expected = from.*;
        expected.upper_start = to.upper_start;
        expected.coarser = picovdb.NONE;
        expected.words = to.words;
        expected.bounds_min = to.bounds_min;
        expected.bounds_max = to.bounds_max;
        try testing.expectEqual(expected, to.*);
        for (to.bounds_min, to.bounds_max, box.min, box.max) |low, high, min, max| try testing.expect(low <= min and high >= max);
        if (from.words != picovdb.NONE) {
            const surface = file.leaves.items[file.lowers.items[file.uppers.items[from.upper_start + from.upper_count - 1].lower_base].leaf_base].surface_base;
            try testing.expectEqualSlices(u8, file.wordsOf(from, 0, surface), copy.wordsOf(to, 0, surface));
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

/// The channel of the positions in the head of a file with one grid of points and no other channels.
fn positionChannel(bytes: []u8) *align(1) pvdb.Channel {
    var at: usize = 0;
    while (true) : (at += 4) {
        const channel: *align(1) pvdb.Channel = @ptrCast(bytes[at..][0..@sizeOf(pvdb.Channel)]);
        if (channel.on == .points and channel.format == .u8 and channel.components == 3 and channel.coding == .planes) return channel;
    }
}

test "a grid of points needs ends that go up, and positions" {
    const gpa = testing.allocator;
    var file: picovdb.File = .{};
    defer file.deinit(gpa);
    var builder: picovdb.Builder = try .init(gpa, &file, .points(.u8), @splat(0), @splat(7));
    const one = [_]u32{1};
    try builder.upper(@splat(0), &(one ++ @as([1023]u32, @splat(0))), &(one ++ @as([1023]u32, @splat(0))));
    try builder.lower(0, &(one ++ @as([127]u32, @splat(0))), &(one ++ @as([127]u32, @splat(0))));
    try builder.leaf(0, &@splat(0), &(.{0b1011} ++ @as([15]u32, @splat(0))));
    for ([_]f32{ 2, 2, 5 }) |end| try builder.append(end);
    try builder.endLeaf();
    const positions = try builder.place(.u8);
    try testing.expectEqual(5, positions.len);
    for (positions, 0..) |*position, i| position.* = .{ @intCast(i), 7, 255 - @as(u8, @intCast(i)), 0 };
    try builder.finish("dust");
    try @import("levels.zig").addLevelsAbove(gpa, .{}, &file, 4, 1);
    try testing.expectEqual(1, file.grids.items.len);

    const bytes = try encode(gpa, .{}, &file, .none);
    defer gpa.free(bytes);
    var back = try decode(gpa, bytes);
    defer back.deinit(gpa);
    try expectSameFile(&file, &back);
    var accessor: picovdb.Accessor = .init(&back, &back.grids.items[0]);
    const counts = [_]usize{ 2, 0, 0, 3 };
    for (counts, 0..) |count, z| try testing.expectEqual(count, accessor.points(.u8, .{ 0, 0, @intCast(z) }).len);
    try testing.expectEqual(0, accessor.points(.u8, .{ 0, 0, 8 }).len);
    try testing.expectEqual(picovdb.Position(.u8){ 2, 7, 253, 0 }, accessor.points(.u8, .{ 0, 0, 3 })[0]);

    // The points of the second voxel would end before those of the first one.
    const ends = file.valuesAs(.u16, file.leaves.items[0].value_base, 3);
    ends[1] = 1;
    const broken = try encode(gpa, .{}, &file, .none);
    defer gpa.free(broken);
    try testing.expectError(error.InvalidData, decode(gpa, broken));

    // Each format of positions has one coding.
    const Stored = struct { picovdb.Voxels, picovdb.Format, pvdb.Coding, bool };
    for ([_]Stored{ .{ .points, .u8, .planes, true }, .{ .points, .u8, .delta, false }, .{ .points, .u8, .raw, false }, .{ .points, .u16, .planes, false }, .{ .points, .u16, .raw, false }, .{ .points, .f16, .delta, false }, .{ .points, .f32, .planes, false }, .{ .active, .u8, .delta, false } }) |stored| {
        const on, const format, const coding, const is_known = stored;
        const other = try gpa.dupe(u8, bytes);
        defer gpa.free(other);
        const channel = positionChannel(other);
        channel.on = on;
        channel.format = format;
        channel.coding = coding;
        if (is_known) {
            var same = try decode(gpa, other);
            same.deinit(gpa);
        } else try testing.expectError(error.UnsupportedGrid, decode(gpa, other));
    }

    const at = std.mem.indexOf(u8, bytes, POSITION).?;
    bytes[at] = 'q';
    try testing.expectError(error.UnsupportedGrid, decode(gpa, bytes));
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
