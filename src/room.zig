//! Free room in the arrays of a model, and the parts of them that changed.

const std = @import("std");
const testing = std.testing;
const Allocator = std.mem.Allocator;

const NONE = std.math.maxInt(u32);

/// Hands out runs of an array. A run that comes back waits for the next one
/// of its size, so the room that edits leave behind is used again.
pub const Room = struct {
    /// Runs start and end at a multiple of this.
    step: u32,
    /// How much the array holds. Grow it to what is in the file first.
    len: u32 = 0,
    /// The array is full up to here, except for what came back.
    end: u32,
    /// Runs before this are from a file, which leaves no gap between them.
    packed_end: u32,
    /// The first free run of each size, in steps, and the next one after it by
    /// the step that a run starts at.
    first: [MOST + 1]u32 = @splat(NONE),
    next: std.ArrayList(u32) = .empty,

    /// The most steps in a run.
    pub const MOST = 64;

    pub fn init(step: u32, packed_end: u32) Room {
        return .{ .step = step, .end = packed_end, .packed_end = packed_end };
    }

    pub fn deinit(self: *Room, gpa: Allocator) void {
        self.next.deinit(gpa);
    }

    /// Returns the start of a run, or null if the array has to grow first.
    pub fn take(self: *Room, count: u32) ?u32 {
        if (count == 0) return 0;
        const size = up(count, self.step);
        if (self.first[size] != NONE) {
            const run = self.first[size];
            self.first[size] = self.next.items[run];
            return run * self.step;
        }
        const start = @as(u64, up(self.end, self.step)) * self.step;
        const end = start + size * self.step;
        if (end > self.len) return null;
        self.end = @intCast(end);
        return @intCast(start);
    }

    /// Takes a run back. It must be as long as it was taken, or as it was in the file.
    pub fn give(self: *Room, start: u32, count: u32) void {
        if (count == 0) return;
        // A run from a file shares the steps at its ends with its neighbours.
        const from = up(start, self.step);
        const to = if (start < self.packed_end) (start + count) / self.step else up(start + count, self.step);
        if (to <= from) return;
        self.next.items[from] = self.first[to - from];
        self.first[to - from] = from;
    }

    /// How long the array has to be for a run that take had no room for.
    pub fn grown(self: *const Room, count: u32) error{GridTooLarge}!u32 {
        const needed = (@as(u64, up(self.end, self.step)) + up(count, self.step)) * self.step;
        return self.rounded(@max(needed, @as(u64, self.len) * 2));
    }

    pub fn rounded(self: *const Room, len: u64) error{GridTooLarge}!u32 {
        return std.math.cast(u32, std.mem.alignForward(u64, len, self.step)) orelse error.GridTooLarge;
    }

    /// Makes sure that grow can't fail.
    pub fn reserve(self: *Room, gpa: Allocator, len: u32) Allocator.Error!void {
        try self.next.ensureTotalCapacity(gpa, len / self.step);
    }

    pub fn grow(self: *Room, len: u32) void {
        self.len = len;
        self.next.items.len = len / self.step;
    }

    /// How much is handed out. Only for runs that didn't come from a file.
    pub fn used(self: *const Room) u32 {
        var free: u32 = 0;
        for (self.first, 0..) |head, size| {
            var run = head;
            while (run != NONE) : (run = self.next.items[run]) free += @intCast(size);
        }
        return self.end - free * self.step;
    }

    /// How many steps hold n.
    pub fn up(n: u32, step: u32) u32 {
        return std.math.divCeil(u32, n, step) catch unreachable;
    }
};

/// The parts of an array that changed, in pages.
pub const Changes = struct {
    /// One bit per page.
    words: std.ArrayList(u64) = .empty,
    /// No page before this changed.
    first: usize = 0,

    const PAGE = 256;
    /// Changes with fewer unchanged pages than this between them are reported as one.
    const GAP = 8;

    pub fn deinit(self: *Changes, gpa: Allocator) void {
        self.words.deinit(gpa);
    }

    /// Makes sure that all can't fail.
    pub fn reserve(self: *Changes, gpa: Allocator, bytes: usize) Allocator.Error!void {
        try self.words.ensureTotalCapacity(gpa, bytes / PAGE / 64 + 1);
    }

    /// The array is another one now, of these many bytes.
    pub fn all(self: *Changes, bytes: usize) void {
        self.words.items.len = bytes / PAGE / 64 + 1;
        @memset(self.words.items, 0);
        self.first = 0;
        self.mark(0, bytes);
    }

    pub fn mark(self: *Changes, offset: usize, len: usize) void {
        if (len == 0) return;
        const from = offset / PAGE;
        const to = (offset + len - 1) / PAGE + 1;
        self.first = @min(self.first, from);
        for (from / 64..(to - 1) / 64 + 1) |w| {
            var bits: u64 = std.math.maxInt(u64);
            if (w == from / 64) bits <<= @intCast(from % 64);
            if (w == (to - 1) / 64) bits &= @as(u64, std.math.maxInt(u64)) >> @intCast(63 - (to - 1) % 64);
            self.words.items[w] |= bits;
        }
    }

    /// Takes the next part of an array of these many bytes.
    pub fn take(self: *Changes, bytes: usize) ?struct { offset: usize, len: usize } {
        const from = self.find(self.first) orelse {
            self.first = self.words.items.len * 64;
            return null;
        };
        var to = from;
        while (self.find(to)) |page| {
            if (to != from and page >= to + GAP) break;
            self.words.items[page / 64] &= ~(@as(u64, 1) << @intCast(page % 64));
            to = page + 1;
        }
        self.first = to;
        return .{ .offset = from * PAGE, .len = @min(to * PAGE, bytes) - from * PAGE };
    }

    /// The first changed page from one on.
    fn find(self: *const Changes, from: usize) ?usize {
        var w = from / 64;
        if (w >= self.words.items.len) return null;
        var bits = self.words.items[w] & (@as(u64, std.math.maxInt(u64)) << @intCast(from % 64));
        while (bits == 0) {
            w += 1;
            if (w >= self.words.items.len) return null;
            bits = self.words.items[w];
        }
        return w * 64 + @ctz(bits);
    }
};

test "runs never overlap, and come back" {
    const gpa = testing.allocator;
    var prng: std.Random.DefaultPrng = .init(1);
    const random = prng.random();
    // The first runs are from a file, one after the other.
    var runs: std.ArrayList([2]u32) = .empty;
    defer runs.deinit(gpa);
    var end: u32 = 3;
    for (0..50) |_| {
        const count = random.intRangeAtMost(u32, 1, 100);
        try runs.append(gpa, .{ end, count });
        end += count;
    }
    var room: Room = .init(16, end);
    defer room.deinit(gpa);
    const packed_len = try room.rounded(end);
    try room.reserve(gpa, packed_len);
    room.grow(packed_len);
    var owners: std.ArrayList(bool) = .empty;
    defer owners.deinit(gpa);
    try owners.appendNTimes(gpa, false, 1 << 18);
    for (runs.items) |run| @memset(owners.items[run[0]..][0..run[1]], true);

    for (0..5000) |i| {
        if (runs.items.len > 0 and (i > 4000 or random.uintLessThan(u32, 100) < 48)) {
            const start, const count = runs.swapRemove(random.uintLessThan(usize, runs.items.len));
            room.give(start, count);
            @memset(owners.items[start..][0..count], false);
            continue;
        }
        const count = random.intRangeAtMost(u32, 1, 512);
        const start = room.take(count) orelse grown: {
            const len = try room.grown(count);
            try room.reserve(gpa, len);
            room.grow(len);
            break :grown room.take(count).?;
        };
        try testing.expect(start + count <= room.len);
        try testing.expect(std.mem.findScalar(bool, owners.items[start..][0..count], true) == null);
        @memset(owners.items[start..][0..count], true);
        try runs.append(gpa, .{ start, count });
    }
    for (runs.items) |run| room.give(run[0], run[1]);
    // Only the steps that runs of the file shared are lost.
    try testing.expect(room.used() <= end);
    try testing.expectEqual(0, room.take(0).?);
}

test "changes give back what was marked" {
    const gpa = testing.allocator;
    var prng: std.Random.DefaultPrng = .init(1);
    const random = prng.random();
    const bytes = 100_000;
    var changes: Changes = .{};
    defer changes.deinit(gpa);
    try changes.reserve(gpa, bytes);
    changes.all(bytes);
    const whole = changes.take(bytes).?;
    try testing.expectEqual(0, whole.offset);
    try testing.expectEqual(bytes, whole.len);
    try testing.expectEqual(null, changes.take(bytes));

    for (0..200) |_| {
        var marked: [bytes]bool = @splat(false);
        for (0..random.uintLessThan(usize, 12)) |_| {
            const offset = random.uintLessThan(usize, bytes);
            const len = @min(random.uintLessThan(usize, 3000), bytes - offset);
            changes.mark(offset, len);
            @memset(marked[offset..][0..len], true);
        }
        var last: usize = 0;
        while (changes.take(bytes)) |range| {
            try testing.expect(range.offset >= last and range.len > 0 and range.offset + range.len <= bytes);
            last = range.offset + range.len;
            @memset(marked[range.offset..][0..range.len], false);
        }
        try testing.expect(std.mem.findScalar(bool, &marked, true) == null);
    }
}
