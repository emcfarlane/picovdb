//! Free room in the arrays of a model, and the parts of them that changed.

const std = @import("std");
const testing = std.testing;
const Allocator = std.mem.Allocator;

const NONE = std.math.maxInt(u32);

/// Hands out short runs of an array that has very many. A run that comes back
/// waits for the next one of its size.
pub const Room = struct {
    /// Runs start and end at a multiple of this.
    step: u32,
    /// How much the array holds.
    len: u32 = 0,
    /// The array is full up to here, except for what came back.
    end: u32 = 0,
    /// The first free run of each size, in steps, and the next one after it by
    /// the step that a run starts at.
    first: [MOST + 1]u32 = @splat(NONE),
    next: std.ArrayList(u32) = .empty,

    /// The most steps in a run.
    pub const MOST = 64;

    pub fn deinit(self: *Room, gpa: Allocator) void {
        self.next.deinit(gpa);
    }

    /// Returns the start of a run, or null if the array has to grow first.
    pub fn take(self: *Room, count: u32) ?u32 {
        if (count == 0) return 0;
        const size = up(count, self.step);
        const steps = size / self.step;
        if (self.first[steps] != NONE) {
            const run = self.first[steps];
            self.first[steps] = self.next.items[run];
            return run * self.step;
        }
        if (size > self.len - self.end) return null;
        self.end += size;
        return self.end - size;
    }

    /// Takes a run back. It must be as long as it was taken.
    pub fn give(self: *Room, start: u32, count: u32) void {
        if (count == 0) return;
        const run = start / self.step;
        const steps = up(count, self.step) / self.step;
        self.next.items[run] = self.first[steps];
        self.first[steps] = run;
    }

    /// How long the array has to be for a run that take had no room for.
    pub fn grown(self: *const Room, count: u32) error{GridTooLarge}!u32 {
        return longer(self.len, self.end, count, self.step);
    }

    /// How long the array should be, or null if it has enough room. What came
    /// back counts half, as only a run of the same size can have it.
    pub fn roomier(self: *const Room) error{GridTooLarge}!?u32 {
        const came_back = self.end - self.used();
        return withRoom(self.len, self.end - came_back / 2, self.step);
    }

    /// Makes sure that grow can't fail.
    pub fn reserve(self: *Room, gpa: Allocator, len: u32) Allocator.Error!void {
        try self.next.ensureTotalCapacity(gpa, len / self.step);
    }

    pub fn grow(self: *Room, len: u32) void {
        self.len = len;
        self.next.items.len = len / self.step;
    }

    /// How much is handed out.
    pub fn used(self: *const Room) u32 {
        var free: u32 = 0;
        for (self.first, 0..) |head, steps| {
            var run = head;
            while (run != NONE) : (run = self.next.items[run]) free += @intCast(steps);
        }
        return self.end - free * self.step;
    }
};

/// Hands out runs of any length, of an array that has only a few. Free runs
/// that touch are one, and the first that is long enough is used.
pub const Runs = struct {
    /// Runs start and end at a multiple of this.
    step: u32,
    /// How much the array holds.
    len: u32 = 0,
    /// The free runs, in order.
    free: std.ArrayList(Run) = .empty,

    pub const Run = struct { start: u32, count: u32 };

    pub fn deinit(self: *Runs, gpa: Allocator) void {
        self.free.deinit(gpa);
    }

    /// Returns the start of a run, or null if the array has to grow first.
    pub fn take(self: *Runs, count: u32) ?u32 {
        if (count == 0) return 0;
        const size = up(count, self.step);
        for (self.free.items, 0..) |*run, i| {
            if (run.count < size) continue;
            const start = run.start;
            run.start += size;
            run.count -= size;
            if (run.count == 0) _ = self.free.orderedRemove(i);
            return start;
        }
        return null;
    }

    /// Takes a run back. It must be as long as it was taken.
    pub fn give(self: *Runs, start: u32, count: u32) void {
        if (count == 0) return;
        const size = up(count, self.step);
        const runs = self.free.items;
        var i: usize = 0;
        while (i < runs.len and runs[i].start < start) i += 1;
        const joins_last = i > 0 and runs[i - 1].start + runs[i - 1].count == start;
        const joins_next = i < runs.len and start + size == runs[i].start;
        if (joins_last) {
            runs[i - 1].count += size;
            if (joins_next) runs[i - 1].count += self.free.orderedRemove(i).count;
        } else if (joins_next) {
            runs[i] = .{ .start = start, .count = size + runs[i].count };
        } else self.free.insertAssumeCapacity(i, .{ .start = start, .count = size });
    }

    /// Where a run starts if it gets another length: at the same place if it
    /// can. Both runs are taken until one of them is dropped.
    pub fn resize(self: *Runs, run: Run, count: u32) ?u32 {
        const size = up(run.count, self.step);
        const new_size = up(count, self.step);
        if (new_size <= size) return run.start;
        for (self.free.items, 0..) |*next, i| {
            if (next.start != run.start + size or next.count < new_size - size) continue;
            next.start += new_size - size;
            next.count -= new_size - size;
            if (next.count == 0) _ = self.free.orderedRemove(i);
            return run.start;
        }
        return self.take(count);
    }

    /// Takes back what only the first of the two runs of a resize has.
    pub fn drop(self: *Runs, run: Run, other: Run) void {
        if (run.start != other.start) return self.give(run.start, run.count);
        const size = up(run.count, self.step);
        const other_size = up(other.count, self.step);
        if (size > other_size) self.give(run.start + other_size, size - other_size);
    }

    /// How long the array has to be for a run that take had no room for.
    pub fn grown(self: *const Runs, count: u32) error{GridTooLarge}!u32 {
        const last = self.free.getLastOrNull();
        const end = if (last != null and last.?.start + last.?.count == self.len) last.?.start else self.len;
        return longer(self.len, end, count, self.step);
    }

    /// How long the array should be, or null if it has enough room.
    pub fn roomier(self: *const Runs) error{GridTooLarge}!?u32 {
        return withRoom(self.len, self.used(), self.step);
    }

    /// Makes sure that neither grow nor give can fail.
    pub fn reserve(self: *Runs, gpa: Allocator, len: u32) Allocator.Error!void {
        // There is a run in use between any two free ones.
        try self.free.ensureTotalCapacity(gpa, len / self.step / 2 + 1);
    }

    pub fn grow(self: *Runs, len: u32) void {
        const from = self.len;
        self.len = len;
        self.give(from, len - from);
    }

    /// How much is handed out.
    pub fn used(self: *const Runs) u32 {
        var free: u32 = 0;
        for (self.free.items) |run| free += run.count;
        return self.len - free;
    }
};

/// The length of an array that is full up to `end` and gets a run. It grows by
/// at least a half, so that it doesn't grow often.
fn longer(len: u32, end: u32, count: u32, step: u32) error{GridTooLarge}!u32 {
    return atStep(@max(@as(u64, end) + up(count, step), @as(u64, len) + len / 2), step);
}

/// The length that leaves two fifths of an array free, if less than a quarter is.
fn withRoom(len: u32, used: u32, step: u32) error{GridTooLarge}!?u32 {
    if (len - used >= len / 4) return null;
    return try atStep(@as(u64, used) * 5 / 3, step);
}

/// The next multiple of a step.
pub fn atStep(n: u64, step: u32) error{GridTooLarge}!u32 {
    return std.math.cast(u32, std.mem.alignForward(u64, n, step)) orelse error.GridTooLarge;
}

fn up(count: u32, step: u32) u32 {
    return std.mem.alignForward(u32, count, step);
}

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
    try testRuns(Room, 8, 512);
    try testRuns(Runs, 32, 4096);
}

fn testRuns(comptime Kind: type, step: u32, most: u32) !void {
    const gpa = testing.allocator;
    var prng: std.Random.DefaultPrng = .init(1);
    const random = prng.random();
    var room: Kind = .{ .step = step };
    defer room.deinit(gpa);
    var runs: std.ArrayList([2]u32) = .empty;
    defer runs.deinit(gpa);
    var owners: std.ArrayList(bool) = .empty;
    defer owners.deinit(gpa);
    var used: u32 = 0;
    for (0..5000) |i| {
        if (runs.items.len > 0 and (i > 4000 or random.uintLessThan(u32, 100) < 48)) {
            const start, const count = runs.swapRemove(random.uintLessThan(usize, runs.items.len));
            room.give(start, count);
            @memset(owners.items[start..][0..count], false);
            used -= up(count, step);
        } else {
            const count = random.intRangeAtMost(u32, 1, most);
            const start = room.take(count) orelse grown: {
                const len = try room.grown(count);
                try room.reserve(gpa, len);
                room.grow(len);
                try owners.appendNTimes(gpa, false, len - owners.items.len);
                break :grown room.take(count).?;
            };
            try testing.expectEqual(0, start % step);
            try testing.expect(std.mem.findScalar(bool, owners.items[start..][0..count], true) == null);
            @memset(owners.items[start..][0..count], true);
            try runs.append(gpa, .{ start, count });
            used += up(count, step);
        }
        try testing.expectEqual(used, room.used());
    }
    for (runs.items) |run| room.give(run[0], run[1]);
    try testing.expectEqual(0, room.used());
    try testing.expectEqual(0, room.take(0).?);
}

test "a run gets longer where it is if it can" {
    const gpa = testing.allocator;
    var runs: Runs = .{ .step = 4 };
    defer runs.deinit(gpa);
    try runs.reserve(gpa, 40);
    runs.grow(40);
    const a: Runs.Run = .{ .start = runs.take(6).?, .count = 6 };
    const b: Runs.Run = .{ .start = runs.take(5).?, .count = 5 };
    // There is nothing free after the first one.
    const moved: Runs.Run = .{ .start = runs.resize(a, 9).?, .count = 9 };
    try testing.expectEqual(16, moved.start);
    try testing.expectEqual(28, runs.used());
    runs.drop(a, moved);
    try testing.expectEqual(20, runs.used());
    const longer_b: Runs.Run = .{ .start = b.start, .count = 8 };
    try testing.expectEqual(b.start, runs.resize(b, 8));
    try testing.expectEqual(20, runs.used());
    // It gets longer, and the change is taken back.
    const long: Runs.Run = .{ .start = runs.resize(moved, 24).?, .count = 24 };
    try testing.expectEqual(moved.start, long.start);
    try testing.expectEqual(32, runs.used());
    runs.drop(long, moved);
    try testing.expectEqual(20, runs.used());
    // It gets shorter, or empty.
    const short: Runs.Run = .{ .start = runs.resize(moved, 3).?, .count = 3 };
    runs.drop(moved, short);
    try testing.expectEqual(12, runs.used());
    runs.drop(longer_b, .{ .start = longer_b.start, .count = 0 });
    try testing.expectEqual(4, runs.used());
    try testing.expectEqual(null, runs.resize(short, 41));
}

test "free runs that touch are one" {
    const gpa = testing.allocator;
    var runs: Runs = .{ .step = 4 };
    defer runs.deinit(gpa);
    try runs.reserve(gpa, 40);
    runs.grow(40);
    var starts: [10]u32 = undefined;
    for (&starts) |*start| start.* = runs.take(3).?;
    try testing.expectEqual(null, runs.take(1));
    for ([_]usize{ 7, 3, 5, 4 }) |i| runs.give(starts[i], 3);
    try testing.expectEqual(null, runs.take(13));
    try testing.expectEqual(starts[3], runs.take(12).?);
    try testing.expectEqual(starts[7], runs.take(1).?);
    runs.give(starts[9], 3);
    // It counts on the free room at the end.
    try testing.expectEqual(60, try runs.grown(5));
    try testing.expectEqual(96, try runs.grown(60));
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
