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

    const Source = struct { shape: Shape, levels: []const pvdb.Level };
    const grids = try reader.items(head.grids);
    const sources = try arena.alloc(Source, grids.len);
    for (grids, sources) |grid, *source| {
        source.* = .{ .shape = try .init(&reader, &grid), .levels = try reader.items(grid.levels) };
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
            var grid = try decoder.readLevel(&reader, &file, source.shape, &source.levels[n]);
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

/// The first channel of a grid, which says which voxels are active.
const Shape = struct {
    values: picovdb.Values,
    coding: pvdb.Coding,

    fn init(reader: *laze.Reader, grid: *const pvdb.Grid) !Shape {
        if (!std.mem.eql(u8, try reader.items(grid.tree), &TREE)) return error.UnsupportedGrid;
        const channels = try reader.items(grid.channels);
        if (channels.len == 0) return error.InvalidData;
        const channel = &channels[0];
        const kind = std.meta.stringToEnum(picovdb.Kind, try reader.items(channel.name)) orelse return error.UnsupportedGrid;
        if (channel.on != .active or channel.components != 1) return error.UnsupportedGrid;
        switch (channel.format) {
            .u8, .u16 => {},
            // Only integers can be stored as differences.
            .f16, .f32 => if (channel.coding != .raw) return error.UnsupportedGrid,
            _ => return error.UnsupportedGrid,
        }
        switch (channel.coding) {
            .raw, .delta => {},
            _ => return error.UnsupportedGrid,
        }
        return .{
            .values = .{ .kind = kind, .format = channel.format, .min = channel.min, .max = channel.max, .outside = channel.outside, .inside = channel.inside },
            .coding = channel.coding,
        };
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

    fn deinit(self: *Decoder) void {
        self.upper.deinit(self.gpa);
        self.region.deinit(self.gpa);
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

    fn readLevel(self: *Decoder, reader: *laze.Reader, file: *picovdb.File, shape: Shape, level: *const pvdb.Level) !picovdb.Grid {
        var builder: picovdb.Builder = try .init(self.gpa, file, shape.values, level.bounds_min, level.bounds_max);
        for (try reader.items(level.uppers)) |entry| {
            if ((entry.origin[0] | entry.origin[1] | entry.origin[2]) & 4095 != 0) return error.InvalidData;
            var arena = try self.readBlock(&self.upper, entry.offset, entry.size);
            const block = try arena.root(pvdb.UpperBlock);
            const state, const value = try splitMasks(1024, try arena.items(block.masks));
            const regions = try arena.items(block.regions);
            try builder.upper(entry.origin, state, value);
            var values: ValueReader = try .init(&arena, block.channels, &builder, shape.coding);
            const tiles = picovdb.countWords(&file.uppers.lastPtr().?.words);
            if (tiles.children != regions.len) return error.InvalidData;
            try values.run(tiles.values);
            try values.end();

            var offset = entry.regions;
            const occupied = children(picovdb.UpperMask, state, value);
            var slots = occupied.iterator(.{});
            for (regions) |*region| {
                try self.readRegion(&builder, shape.coding, region, offset, @intCast(slots.next().?));
                offset = std.math.add(u64, offset, region.size) catch return error.InvalidData;
            }
        }
        return builder.grid;
    }

    fn readRegion(self: *Decoder, builder: *picovdb.Builder, coding: pvdb.Coding, region: *const pvdb.Region, offset: u64, slot: u32) !void {
        const file = builder.file;
        const surface = builder.surface;
        var arena = try self.readBlock(&self.region, offset, region.size);
        const block = try arena.root(pvdb.RegionBlock);
        const state, const value = try splitMasks(128, try arena.items(block.masks));
        const leaves = try arena.items(block.leaves);
        try builder.lower(slot, state, value);
        var values: ValueReader = try .init(&arena, block.channels, builder, coding);
        const tiles = picovdb.countWords(&file.lowers.lastPtr().?.words);
        if (tiles.children != region.leaves or leaves.len != @as(usize, tiles.children) * 32) return error.InvalidData;
        try values.run(tiles.values);

        const occupied = children(picovdb.LowerMask, state, value);
        var slots = occupied.iterator(.{});
        var masks = std.mem.window(u32, leaves, 32, 32);
        while (slots.next()) |leaf_slot| {
            const words = masks.next().?;
            try builder.leaf(@intCast(leaf_slot), words[0..16], words[16..32]);
            try values.run(picovdb.countWords(&file.leaves.lastPtr().?.words).values);
        }
        try values.end();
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

/// Moves the values of a block to the end of a file's values.
const ValueReader = struct {
    builder: *picovdb.Builder,
    coding: pvdb.Coding,
    stored: []const u8,
    size: u32,
    /// Values read so far.
    count: usize = 0,

    fn init(arena: *laze.Reader, channels: laze.List(laze.List(u8)), builder: *picovdb.Builder, coding: pvdb.Coding) !ValueReader {
        const list = try arena.items(channels);
        if (list.len == 0) return error.InvalidData;
        return .{ .builder = builder, .coding = coding, .stored = try arena.items(list[0]), .size = picovdb.formatSize(builder.values.format) };
    }

    fn run(self: *ValueReader, count: usize) !void {
        const from = self.count;
        self.count += count;
        if (self.count * self.size > self.stored.len) return error.InvalidData;
        const out = try self.builder.file.values.addManyAsSlice(self.builder.gpa, count * self.size);
        if (self.coding == .raw) {
            @memcpy(out, self.stored[from * self.size ..][0..out.len]);
        } else if (self.size == 1) {
            var value: u8 = MIDDLE_U8;
            for (out, self.stored[from..][0..count]) |*to, difference| {
                value +%= difference;
                to.* = value;
            }
        } else {
            const high = self.stored[self.stored.len / 2 ..];
            var value: u16 = MIDDLE_U16;
            for (0..count) |i| {
                value +%= self.stored[from + i] | @as(u16, high[from + i]) << 8;
                std.mem.writeInt(u16, out[i * 2 ..][0..2], value, .little);
            }
        }
    }

    fn end(self: *const ValueReader) !void {
        if (self.count * self.size != self.stored.len) return error.InvalidData;
    }
};

pub const EncodeError = error{FileTooLarge} || Allocator.Error;

/// Writes a file. Every grid must have the same values in all of its levels.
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
    for (grids, file.names.items, 0..) |*entry, name, i| {
        // The coarsest level comes first in the file, so a reader has something to show early.
        var levels: std.ArrayList(LevelEntry) = .empty;
        var index = i;
        while (index != picovdb.NONE) : (index = file.grids.items[index].coarser) {
            const grid = &file.grids.items[index];
            const first = &file.grids.items[i];
            std.debug.assert(grid.format == first.format and grid.kind == first.kind and
                grid.value_min == first.value_min and grid.value_scale == first.value_scale and
                grid.outside == first.outside and grid.inside == first.inside);
            try levels.append(arena, .{ .grid = grid, .uppers = try arena.alloc(pvdb.Upper, grid.upper_count) });
        }
        entry.* = .{ .name = name, .levels = levels.items };
        var n = levels.items.len;
        while (n > 0) {
            n -= 1;
            try encoder.writeLevel(&levels.items[n]);
        }
    }

    // Offsets count from the end of the head, whose size does not depend on them.
    const base = (try writeHead(arena, grids, compression, 0)).len;
    const head = try writeHead(arena, grids, compression, base);
    const bytes = try gpa.alloc(u8, head.len + encoder.blocks.items.len);
    @memcpy(bytes[0..head.len], head);
    @memcpy(bytes[head.len..], encoder.blocks.items);
    return bytes;
}

const GridEntry = struct { name: []const u8, levels: []const LevelEntry };
const LevelEntry = struct { grid: *const picovdb.Grid, uppers: []pvdb.Upper };

fn writeHead(arena: Allocator, entries: []const GridEntry, compression: Compression, base: u64) EncodeError![]u8 {
    var writer: laze.Writer = try .init(arena, pvdb.Head);
    const grids = try arena.alloc(pvdb.Grid, entries.len);
    for (grids, entries) |*grid, entry| {
        const levels = try arena.alloc(pvdb.Level, entry.levels.len);
        for (levels, entry.levels) |*level, from| {
            const uppers = try arena.dupe(pvdb.Upper, from.uppers);
            for (uppers) |*upper| {
                upper.offset += base;
                upper.regions += base;
            }
            level.* = .{ .bounds_min = from.grid.bounds_min, .bounds_max = from.grid.bounds_max, .uppers = try writer.list(pvdb.Upper, uppers) };
        }
        const first = entry.levels[0].grid;
        const kind: picovdb.Kind = @fromBackingInt(@intCast(first.kind));
        const format: picovdb.Format = @fromBackingInt(@intCast(first.format));
        const shape: pvdb.Channel = .{
            .name = try writer.list(u8, @tagName(kind)),
            .on = .active,
            .format = format,
            .components = 1,
            .coding = codingOf(format),
            .min = first.value_min,
            .max = @floatCast(first.value_min + @as(f64, first.value_scale) * picovdb.formatMax(format)),
            .outside = first.outside,
            .inside = first.inside,
        };
        grid.* = .{
            .name = try writer.list(u8, entry.name),
            .tree = try writer.list(u8, &TREE),
            .channels = try writer.list(pvdb.Channel, &.{shape}),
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

fn codingOf(format: picovdb.Format) pvdb.Coding {
    return switch (format) {
        .u8, .u16 => .delta,
        else => .raw,
    };
}

const Encoder = struct {
    gpa: Allocator,
    file: *const picovdb.File,
    window: ?[]u8,
    /// The blocks so far.
    blocks: std.ArrayList(u8) = .empty,
    /// The region blocks of the level, which follow all of its upper blocks.
    regions: std.ArrayList(u8) = .empty,

    fn deinit(self: *Encoder) void {
        self.blocks.deinit(self.gpa);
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
        const format: picovdb.Format = @fromBackingInt(@intCast(grid.format));
        self.regions.clearRetainingCapacity();
        for (level.uppers, self.file.roots.items[grid.upper_start..][0..grid.upper_count], self.file.uppers.items[grid.upper_start..][0..grid.upper_count]) |*entry, root, *upper| {
            _ = scratch_state.reset(.retain_capacity);
            entry.* = .{ .origin = picovdb.keyToCoord(root.key), .size = 0, .offset = 0, .regions = self.regions.items.len };
            const counts = picovdb.countWords(&upper.words);
            var writer: laze.Writer = try .init(scratch, pvdb.UpperBlock);
            const masks = joinMasks(1024, &upper.words);
            const regions = try scratch.alloc(pvdb.Region, counts.children);
            for (regions, self.file.lowers.items[upper.lower_base..][0..counts.children]) |*region, *lower| region.* = try self.writeRegion(format, lower);
            const values = try scratch.alloc(u8, counts.values * picovdb.formatSize(format));
            var to: ValueWriter = .{ .file = self.file, .format = format, .stored = values };
            to.run(upper.tile_base, counts.values);
            const block: pvdb.UpperBlock = .{
                .masks = try writer.list(u32, &masks),
                .regions = try writer.list(pvdb.Region, regions),
                .channels = try writer.list(laze.List(u8), &.{try writer.list(u8, values)}),
            };
            entry.offset = self.blocks.items.len;
            entry.size = try self.append(&self.blocks, writer.finish(block));
        }
        for (level.uppers) |*entry| entry.regions += self.blocks.items.len;
        try self.blocks.appendSlice(self.gpa, self.regions.items);
    }

    fn writeRegion(self: *Encoder, format: picovdb.Format, lower: *const picovdb.Lower) EncodeError!pvdb.Region {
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
        const values = try self.gpa.alloc(u8, region.values * picovdb.formatSize(format));
        defer self.gpa.free(values);
        var to: ValueWriter = .{ .file = self.file, .format = format, .stored = values };
        to.run(lower.tile_base, counts.values);
        for (leaves) |*leaf| to.run(leaf.value_base, picovdb.countWords(&leaf.words).values);

        var writer: laze.Writer = try .init(self.gpa, pvdb.RegionBlock);
        defer writer.deinit();
        const masks = joinMasks(128, &lower.words);
        const block: pvdb.RegionBlock = .{
            .masks = try writer.list(u32, &masks),
            .leaves = try writer.list(u32, @ptrCast(leaf_masks)),
            .channels = try writer.list(laze.List(u8), &.{try writer.list(u8, values)}),
        };
        region.size = try self.append(&self.regions, writer.finish(block));
        return region;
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
    file: *const picovdb.File,
    format: picovdb.Format,
    stored: []u8,
    count: usize = 0,

    fn run(self: *ValueWriter, first: usize, count: usize) void {
        const size = picovdb.formatSize(self.format);
        const from = self.file.values.items[first * size ..][0 .. count * size];
        const at = self.count;
        self.count += count;
        switch (self.format) {
            .u8 => {
                var last: u8 = MIDDLE_U8;
                for (self.stored[at..][0..count], from) |*to, value| {
                    to.* = value -% last;
                    last = value;
                }
            },
            .u16 => {
                const high = self.stored[self.stored.len / 2 ..];
                var last: u16 = MIDDLE_U16;
                for (0..count) |i| {
                    const value = std.mem.readInt(u16, from[i * 2 ..][0..2], .little);
                    const difference = value -% last;
                    self.stored[at + i] = @truncate(difference);
                    high[at + i] = @intCast(difference >> 8);
                    last = value;
                }
            },
            else => @memcpy(self.stored[at * size ..][0..from.len], from),
        }
    }
};

/// Adds a grid with random masks and values.
fn addRandomGrid(gpa: Allocator, file: *picovdb.File, random: std.Random, format: picovdb.Format, origins: []const [3]i32) !picovdb.Grid {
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
    return builder.grid;
}

fn expectSameFile(expected: *const picovdb.File, actual: *const picovdb.File) !void {
    try testing.expectEqual(expected.names.items.len, actual.names.items.len);
    for (expected.names.items, actual.names.items) |a, b| try testing.expectEqualStrings(a, b);
    try testing.expectEqualSlices(picovdb.Grid, expected.grids.items, actual.grids.items);
    try testing.expectEqualSlices(picovdb.Root, expected.roots.items, actual.roots.items);
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(expected.uppers.items), std.mem.sliceAsBytes(actual.uppers.items));
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(expected.lowers.items), std.mem.sliceAsBytes(actual.lowers.items));
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(expected.leaves.items), std.mem.sliceAsBytes(actual.leaves.items));
    try testing.expectEqualSlices(u8, expected.values.items, actual.values.items);
}

/// Three grids, the first and last with coarser levels.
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
    for (formats, coarser) |format, next| {
        const origins = [_][3]i32{ .{ -4096, 0, 8192 }, .{ 0, 0, 0 } };
        var grid = try addRandomGrid(gpa, &file, random, format, origins[0..random.intRangeAtMost(usize, 1, 2)]);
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
