//! Saves models again and again, such as each time that a stroke ends. The
//! models are copied first, which is quick, so that they can change while the
//! file is written in another thread. Compressing takes most of the time, so
//! blocks that are the same as in the last file come from there.

const std = @import("std");
const testing = std.testing;
const any_brush = @import("any_brush.zig");
const Allocator = std.mem.Allocator;
const picovdb = @import("picovdb.zig");
const file_format = @import("file.zig");
const levels = @import("levels.zig");
const jobs_file = @import("jobs.zig");
const Jobs = jobs_file.Jobs;
const Model = @import("model.zig").Model;

pub const Error = picovdb.Builder.Error || file_format.EncodeError;

pub const Saver = struct {
    /// Has to allow calls from several threads at a time if there are jobs.
    gpa: Allocator,
    jobs: Jobs = .{},
    /// What the next file has, until it is written.
    copied: ?picovdb.File = null,
    max_levels: u32 = 0,
    last: file_format.Written = .{},

    pub fn deinit(self: *Saver) void {
        if (self.copied) |*file| file.deinit(self.gpa);
        self.last.deinit(self.gpa);
        self.* = undefined;
    }

    /// Copies models for the next file, as its grids in this order. It gets at
    /// most max_levels coarser levels of each.
    pub fn copy(self: *Saver, models: []const *const Model, names: []const []const u8, max_levels: u32) Error!void {
        var file: picovdb.File = .{};
        errdefer file.deinit(self.gpa);
        for (models, names) |model, name| try model.save(self.gpa, &file, name);
        if (self.copied) |*before| before.deinit(self.gpa);
        self.copied = file;
        self.max_levels = max_levels;
    }

    /// Writes the file of the last copy. Its bytes are the saver's, and stay until
    /// the next write. After an error the copy is still there to try again.
    pub fn write(self: *Saver) Error![]const u8 {
        const file = &(self.copied orelse return self.last.bytes);
        try levels.addLevels(self.gpa, self.jobs, file, self.max_levels);
        const written = try file_format.encodeAfter(self.gpa, self.jobs, file, .gzip, &self.last);
        self.last.deinit(self.gpa);
        self.last = written;
        file.deinit(self.gpa);
        self.copied = null;
        return written.bytes;
    }
};

/// Two models to save, and random changes to them.
const Session = struct {
    models: [2]Model,
    random: std.Random,
    gloss: u32,

    const NAMES = [_][]const u8{ "body", "arm" };

    fn init(random: std.Random) !Session {
        var body: Model = try .create(testing.allocator, .u16, 3);
        errdefer body.deinit();
        var arm: Model = try .create(testing.allocator, .u8, 3);
        errdefer arm.deinit();
        try any_brush.stroke(&body, .{ .kind = .add, .color = .{ 200, 90, 30, 255 } }, &.{.{ .from = .{ -120, 0, 0 }, .to = .{ 120, 10, 30 }, .radius = 25 }});
        body.endStroke();
        try any_brush.stroke(&arm, .{ .kind = .add }, &.{.{ .from = .{ 0, 300, 0 }, .to = .{ 0, 330, 0 }, .radius = 9 }});
        arm.endStroke();
        const gloss = try body.channel("gloss", .u8, 1, &.{7});
        return .{ .models = .{ body, arm }, .random = random, .gloss = gloss };
    }

    fn deinit(self: *Session) void {
        for (&self.models) |*model| model.deinit();
    }

    fn change(self: *Session) !void {
        const random = self.random;
        const model = &self.models[@intFromBool(random.uintLessThan(u32, 4) == 0)];
        switch (random.uintLessThan(u32, 8)) {
            0 => {}, // nothing
            1, 2 => _ = try model.undo(),
            3 => _ = try model.redo(),
            // As an app does that paints by itself.
            4 => {
                const bytes = self.models[0].bytesOf(@fromBackingInt(@intCast(self.gloss))).?;
                bytes[random.uintLessThan(usize, bytes.len)] = random.int(u8);
            },
            else => {
                var from: [3]f32 = undefined;
                for (&from, [3]f32{ 120, 20, 20 }) |*v, most| v.* = (random.float(f32) * 2 - 1) * most;
                const kind = random.enumValue(any_brush.Brush.Kind);
                const to: [3]f32 = if (kind == .move) .{ from[0] + 3, from[1] + 2, from[2] } else from;
                try any_brush.stroke(model, .{ .kind = kind, .color = .{ random.int(u8), 0, 0, 255 }, .strength = 0.7 }, &.{.{ .from = from, .to = to, .radius = 5 + random.float(f32) * 8 }});
                model.endStroke();
            },
        }
    }

    fn copyTo(self: *const Session, saver: *Saver) Error!void {
        try saver.copy(&.{ &self.models[0], &self.models[1] }, &NAMES, 8);
    }

    /// A file made from nothing.
    fn save(self: *const Session, jobs: Jobs) ![]u8 {
        var saver: Saver = .{ .gpa = testing.allocator, .jobs = jobs };
        defer saver.deinit();
        try self.copyTo(&saver);
        return testing.allocator.dupe(u8, try saver.write());
    }
};

test "a file with parts of the last one is as if it was made from nothing" {
    var prng: std.Random.DefaultPrng = .init(11);
    var session: Session = try .init(prng.random());
    defer session.deinit();
    var saver: Saver = .{ .gpa = testing.allocator, .jobs = jobs_file.threads(3) };
    defer saver.deinit();
    var most_levels: usize = 0;
    for (0..10) |i| {
        if (i % 4 == 1) try session.copyTo(&saver); // the next copy takes its place
        for (0..i % 3 + 1) |_| try session.change();
        try session.copyTo(&saver);
        const bytes = try saver.write();
        const expected = try session.save(.{});
        defer testing.allocator.free(expected);
        try testing.expectEqualSlices(u8, expected, bytes);
        var file = try file_format.decode(testing.allocator, bytes);
        defer file.deinit(testing.allocator);
        most_levels = @max(most_levels, file.grids.items.len - 2);
        try testing.expectEqual(bytes.ptr, (try saver.write()).ptr); // it has been written
    }
    try testing.expect(most_levels > 0);
}

test "what stays the same is not compressed again" {
    var prng: std.Random.DefaultPrng = .init(5);
    var session: Session = try .init(prng.random());
    defer session.deinit();
    var saver: Saver = .{ .gpa = testing.allocator };
    defer saver.deinit();
    try session.copyTo(&saver);
    _ = try saver.write();
    // Marks a byte of each block, which only a copy of the block keeps.
    const Mark = struct {
        fn count(of: *const Saver) usize {
            var marked: usize = 0;
            var ranges = of.last.blocks.valueIterator();
            while (ranges.next()) |range| marked += @intFromBool(of.last.bytes[range.start + 8] == 0xee);
            return marked;
        }
    };
    var ranges = saver.last.blocks.valueIterator();
    while (ranges.next()) |range| saver.last.bytes[range.start + 8] = 0xee; // the flags of gzip
    const all = saver.last.blocks.count();
    try session.copyTo(&saver);
    _ = try saver.write();
    try testing.expectEqual(all, Mark.count(&saver));
    // At one end of the body: its region, and what is above it.
    try any_brush.stroke(&session.models[0], .{ .kind = .carve }, &.{.{ .from = .{ -140, 0, 0 }, .to = .{ -140, 0, 0 }, .radius = 6 }});
    try session.copyTo(&saver);
    _ = try saver.write();
    try testing.expect(Mark.count(&saver) < all and Mark.count(&saver) > all / 2);
}

test "models can change while their file is written" {
    var prng: std.Random.DefaultPrng = .init(3);
    var session: Session = try .init(prng.random());
    defer session.deinit();
    const expected = try session.save(.{});
    defer testing.allocator.free(expected);
    var saver: Saver = .{ .gpa = testing.allocator, .jobs = jobs_file.threads(2) };
    defer saver.deinit();
    try session.copyTo(&saver);
    var failed: ?anyerror = null;
    const thread = try std.Thread.spawn(.{ .stack_size = 512 * 1024 }, struct {
        fn write(own: *Saver, err: *?anyerror) void {
            _ = own.write() catch |e| {
                err.* = e;
            };
        }
    }.write, .{ &saver, &failed });
    for (0..20) |_| try session.change();
    thread.join();
    try testing.expectEqual(null, failed);
    try testing.expectEqualSlices(u8, expected, saver.last.bytes);
}

test "a save that runs out of memory can be tried again" {
    var prng: std.Random.DefaultPrng = .init(8);
    var session: Session = try .init(prng.random());
    defer session.deinit();
    const expected = try session.save(.{});
    defer testing.allocator.free(expected);
    var failures: usize = 0;
    var fail_at: usize = 0;
    while (true) : (fail_at += 1 + fail_at / 4) {
        var failing: testing.FailingAllocator = .init(testing.allocator, .{ .fail_index = fail_at });
        var saver: Saver = .{ .gpa = failing.allocator() };
        defer saver.deinit();
        const copied = session.copyTo(&saver);
        if (copied) |_| {} else |err| {
            try testing.expectEqual(error.OutOfMemory, err);
            try testing.expectEqual(null, saver.copied);
            failures += 1;
            continue;
        }
        if (saver.write()) |bytes| {
            try testing.expectEqualSlices(u8, expected, bytes);
            break;
        } else |err| try testing.expectEqual(error.OutOfMemory, err);
        failures += 1;
        failing.fail_index = std.math.maxInt(usize);
        try testing.expectEqualSlices(u8, expected, try saver.write());
    }
    try testing.expect(failures > 10);
}
