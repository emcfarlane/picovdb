//! Reads and writes laze values (https://github.com/lazebuild/laze): the
//! runtime of the code in gen/.
//!
//! An arena holds one value: eight reserved bytes, then a record at byte 8.
//! A list or string is its place, counted in bytes from the start of the
//! arena, and its length. Numbers are little endian.

const std = @import("std");

comptime {
    std.debug.assert(@import("builtin").cpu.arch.endian() == .little);
}

/// Where the record of an arena starts, and the most any value is aligned to.
pub const ROOT = 8;

pub fn List(comptime T: type) type {
    return extern struct {
        offset: u32,
        len: u32,

        pub const Item = T;
    };
}

pub const ReadError = error{InvalidData};

pub const Reader = struct {
    bytes: []align(ROOT) const u8,
    /// Lists never share bytes, so together they fit in the arena. This stops
    /// a small file from standing for a huge value.
    left: usize,

    pub fn init(bytes: []align(ROOT) const u8) Reader {
        return .{ .bytes = bytes, .left = bytes.len };
    }

    pub fn root(self: *const Reader, comptime T: type) ReadError!*const T {
        if (self.bytes.len < ROOT + @sizeOf(T)) return error.InvalidData;
        return @ptrCast(@alignCast(self.bytes[ROOT..].ptr));
    }

    /// The items of a list. Call it once per list.
    pub fn items(self: *Reader, list: anytype) ReadError![]const @TypeOf(list).Item {
        const T = @TypeOf(list).Item;
        if (list.len == 0) return &.{};
        const size = @as(u64, list.len) * @sizeOf(T);
        if (size > self.left or list.offset < ROOT or list.offset % @alignOf(T) != 0 or list.offset + size > self.bytes.len) return error.InvalidData;
        self.left -= @intCast(size);
        const first: [*]const T = @ptrCast(@alignCast(self.bytes[list.offset..].ptr));
        return first[0..list.len];
    }
};

pub const Writer = struct {
    gpa: std.mem.Allocator,
    bytes: std.ArrayList(u8),

    /// An arena for a T, which finish writes. Its lists come first.
    pub fn init(gpa: std.mem.Allocator, comptime T: type) std.mem.Allocator.Error!Writer {
        var self: Writer = .{ .gpa = gpa, .bytes = .empty };
        try self.bytes.appendNTimes(gpa, 0, ROOT + @sizeOf(T));
        return self;
    }

    pub fn deinit(self: *Writer) void {
        self.bytes.deinit(self.gpa);
    }

    pub fn list(self: *Writer, comptime T: type, values: []const T) std.mem.Allocator.Error!List(T) {
        if (values.len == 0) return .{ .offset = @alignOf(T), .len = 0 };
        const offset = std.mem.alignForward(usize, self.bytes.items.len, @alignOf(T));
        try self.bytes.appendNTimes(self.gpa, 0, offset + values.len * @sizeOf(T) - self.bytes.items.len);
        for (values, 0..) |value, i| self.put(offset + i * @sizeOf(T), value);
        return .{ .offset = @intCast(offset), .len = @intCast(values.len) };
    }

    /// Writes the record of the arena, and returns the arena's bytes.
    pub fn finish(self: *Writer, value: anytype) []u8 {
        self.put(ROOT, value);
        return self.bytes.items;
    }

    /// Copies a value field by field, so that its padding stays zero.
    fn put(self: *Writer, at: usize, value: anytype) void {
        const T = @TypeOf(value);
        if (@typeInfo(T) == .@"struct") {
            inline for (comptime std.meta.fieldNames(T)) |name| self.put(at + @offsetOf(T, name), @field(value, name));
        } else {
            @memcpy(self.bytes.items[at..][0..@sizeOf(T)], std.mem.asBytes(&value));
        }
    }
};

test "a value reads back" {
    const gpa = std.testing.allocator;
    const Item = extern struct { a: u8, b: u32 };
    const Root = extern struct { small: u8, items: List(Item), none: List(u64) };
    var writer = try Writer.init(gpa, Root);
    defer writer.deinit();
    const items = try writer.list(Item, &.{ .{ .a = 1, .b = 2 }, .{ .a = 3, .b = 4 } });
    const none = try writer.list(u64, &.{});
    const bytes = try gpa.alignedAlloc(u8, .fromByteUnits(ROOT), writer.finish(Root{ .small = 9, .items = items, .none = none }).len);
    defer gpa.free(bytes);
    @memcpy(bytes, writer.bytes.items);

    var reader: Reader = .init(bytes);
    const root = try reader.root(Root);
    try std.testing.expectEqual(@as(u8, 9), root.small);
    try std.testing.expectEqualSlices(Item, &.{ .{ .a = 1, .b = 2 }, .{ .a = 3, .b = 4 } }, try reader.items(root.items));
    try std.testing.expectEqual(@as(usize, 0), (try reader.items(root.none)).len);

    // Out of bounds, unaligned, over the reserved bytes, and read more often than it can be there.
    try std.testing.expectError(error.InvalidData, reader.items(List(u32){ .offset = @intCast(bytes.len), .len = 1 }));
    try std.testing.expectError(error.InvalidData, reader.items(List(u32){ .offset = 9, .len = 1 }));
    try std.testing.expectError(error.InvalidData, reader.items(List(u32){ .offset = 0, .len = 1 }));
    try std.testing.expectError(error.InvalidData, reader.items(List(u8){ .offset = 8, .len = std.math.maxInt(u32) }));
    try std.testing.expectError(error.InvalidData, for (0..4) |_| {
        _ = reader.items(root.items) catch |err| break err;
    } else {});
}
