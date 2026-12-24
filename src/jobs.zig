//! Shares work between the threads of a program. The library starts none of
//! its own: a program gives it a function that runs jobs side by side.

const std = @import("std");
const testing = std.testing;

pub const Jobs = struct {
    /// Calls job(work, i) for each i below count, side by side if it can, and
    /// returns once all calls have.
    pub const Run = *const fn (context: ?*anyopaque, job: Job, work: *anyopaque, count: u32) callconv(.c) void;
    pub const Job = *const fn (work: *anyopaque, index: u32) callconv(.c) void;

    run: ?Run = null,
    context: ?*anyopaque = null,
    /// How many jobs run side by side at most.
    count: u32 = 1,

    /// Calls work.run(lane, first, end) for parts of so many things, until all
    /// have been in one. No two calls at a time have the same lane, which is
    /// less than `count`. What a call does can't depend on its lane, nor on where
    /// a part starts.
    pub fn each(self: Jobs, things: usize, part: usize, work: anytype) void {
        if (things == 0) return;
        const run = self.run orelse return work.run(0, 0, things);
        const parts = std.math.divCeil(usize, things, part) catch unreachable;
        if (self.count == 1 or parts == 1) return work.run(0, 0, things);
        const Shared = struct {
            next: std.atomic.Value(usize) = .init(0),
            things: usize,
            part: usize,
            work: @TypeOf(work),

            fn job(raw: *anyopaque, lane: u32) callconv(.c) void {
                const shared: *@This() = @ptrCast(@alignCast(raw));
                while (true) {
                    const first = shared.next.fetchAdd(shared.part, .monotonic);
                    if (first >= shared.things) return;
                    shared.work.run(lane, first, @min(first + shared.part, shared.things));
                }
            }
        };
        var shared: Shared = .{ .things = things, .part = part, .work = work };
        run(self.context, Shared.job, &shared, @intCast(@min(parts, self.count)));
    }
};

/// Runs each job in a thread of its own, for the tests. Their stacks are as
/// small as those that apps on Apple's systems get for this.
pub fn threads(count: u32) Jobs {
    return .{ .count = count, .run = struct {
        fn run(_: ?*anyopaque, job: Jobs.Job, work: *anyopaque, jobs: u32) callconv(.c) void {
            var own: [64]std.Thread = undefined;
            for (own[0..jobs], 0..) |*thread, i| thread.* = std.Thread.spawn(.{ .stack_size = 512 * 1024 }, struct {
                fn call(of: Jobs.Job, on: *anyopaque, index: u32) void {
                    of(on, index);
                }
            }.call, .{ job, work, @as(u32, @intCast(i)) }) catch unreachable;
            for (own[0..jobs]) |thread| thread.join();
        }
    }.run };
}

test "each thing is in one part, and no lane runs twice at a time" {
    const Count = struct {
        times: []std.atomic.Value(u32),
        busy: *[4]std.atomic.Value(bool),
        wrong: *std.atomic.Value(bool),

        pub fn run(self: @This(), lane: usize, first: usize, end: usize) void {
            if (self.busy[lane].swap(true, .acquire)) self.wrong.store(true, .monotonic);
            for (self.times[first..end]) |*times| _ = times.fetchAdd(1, .monotonic);
            self.busy[lane].store(false, .release);
        }
    };
    for ([_]Jobs{ .{}, threads(1), threads(4) }) |jobs| for ([_]usize{ 0, 1, 7, 8, 9, 1000 }) |things| {
        var times: [1000]std.atomic.Value(u32) = @splat(.init(0));
        var busy: [4]std.atomic.Value(bool) = @splat(.init(false));
        var wrong: std.atomic.Value(bool) = .init(false);
        jobs.each(things, 8, Count{ .times = &times, .busy = &busy, .wrong = &wrong });
        for (&times, 0..) |*count, i| try testing.expectEqual(@intFromBool(i < things), count.raw);
        try testing.expect(!wrong.raw);
    };
}
