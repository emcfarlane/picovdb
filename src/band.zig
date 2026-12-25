//! Works out the outer part of a narrow band, where only the distances nearer to
//! the surface are known.

const std = @import("std");
const Allocator = std.mem.Allocator;
const picovdb = @import("picovdb.zig");
const areas = @import("area.zig");
const Area = areas.Area;
const Eight = areas.Eight;
const Jobs = @import("jobs.zig").Jobs;
const lesser = picovdb.lesser;
const greater = picovdb.greater;

/// How far the band goes on from the voxels that have a distance.
pub const Reach = struct {
    /// The furthest that a voxel in the band is from one of them, along an axis.
    voxels: i32,
    /// How often each value is worked out from those around it.
    passes: i32,

    /// All voxels that are no further than `known` from the surface have a distance.
    pub fn of(limit: f32, known: f32) Reach {
        // A voxel at both ends may be off by half its diagonal.
        const furthest = limit - known + @sqrt(3.0);
        // A pass goes one step along an axis. The way to the furthest voxel has
        // no more steps than this.
        return .{ .voxels = @intFromFloat(furthest), .passes = @intFromFloat(@ceil(furthest * @sqrt(3.0))) };
    }

    /// The voxels around a region that its values can come from, in whole leaves.
    pub fn margin(self: Reach) i32 {
        return (self.passes + 7) & ~@as(i32, 7);
    }
};

/// Works out the distances of an area, going outward from the voxels that have
/// one: each pass goes one voxel further. Those have a 1 in `rest`. The others
/// have a 0 there, and the limit as their value, on the side that they are on.
pub fn widen(gpa: Allocator, area: *Area, limit: f32, passes: i32) Allocator.Error!void {
    const has_changed = try gpa.alloc(bool, area.leaves.items.len);
    defer gpa.free(has_changed);
    try area.listWork(gpa);
    for (0..@intCast(passes)) |_| {
        area.pass(.{}, limit, -limit, Outward{ .limit = limit });
        @memset(has_changed, false);
        for (area.work.items) |block| has_changed[block] = !isSame(&area.values.items[block], &area.next.items[block]);
        area.listChanged(has_changed);
        if (area.work.items.len == 0) break;
    }
}

/// Works out the distances of an area, going outward from the voxels that have
/// one. `rest` has the furthest that each voxel can be from the surface, or 0 for
/// those that have their distance. The others have the limit as their value, on the
/// side that they are on. `next` has to be the same as the values.
pub fn spread(gpa: Allocator, jobs: Jobs, area: *Area, limit: f32) Allocator.Error!void {
    const all = try gpa.alloc(Rows, area.leaves.items.len);
    defer gpa.free(all);
    for (all, area.leaves.items) |*rows, *place| rows.* = .{ .changed = 0, .due = if (place.is_work) ~@as(u64, 0) else 0 };
    try area.work.ensureTotalCapacity(gpa, area.leaves.items.len);
    var front: f32 = 0;
    while (true) {
        front += STEP;
        area.work.clearRetainingCapacity();
        // One that has changed still has its values from before in `next`.
        for (all, 0..) |*rows, block| if (rows.due | rows.changed != 0) area.work.appendAssumeCapacity(@intCast(block));
        if (area.work.items.len == 0) return;
        jobs.each(area.work.items.len, Area.PART, Spread{ .area = area, .limit = limit, .front = front, .rows = all });
        std.mem.swap(std.ArrayList(areas.Block), &area.values, &area.next);
        for (all, area.leaves.items) |*rows, *place| {
            if (place.is_work) for ([6]usize{ 4, 22, 10, 16, 12, 14 }, 0..) |n, side| {
                const near = place.around[n];
                if (near >= Area.INSIDE) continue;
                const changed = all[near].changed;
                // The rows of a leaf go along z, and y counts faster than x.
                rows.due |= switch (side) {
                    0 => changed >> 56,
                    1 => changed << 56,
                    2 => changed >> 7 & 0x0101_0101_0101_0101,
                    3 => changed << 7 & 0x8080_8080_8080_8080,
                    else => changed,
                };
            };
        }
    }
}

/// Rows of a leaf: those that got other values in the last pass, and those next to
/// one that did.
const Rows = struct { changed: u64, due: u64 };

/// How much further the distances go in a pass, and by how much a new one has to
/// be less than the last.
const STEP = 4;
const WORTH = 1.0 / 64.0;

const Spread = struct {
    area: *Area,
    limit: f32,
    /// No distance is larger than this yet.
    front: f32,
    rows: []Rows,

    pub fn run(self: Spread, _: usize, first: usize, end: usize) void {
        const area = self.area;
        const sides: Area.Sides = .{ @splat(self.limit), @splat(-self.limit) };
        var wide: Area.Wide = undefined;
        for (area.work.items[first..end]) |block| {
            const next = &area.next.items[block];
            const rows = &self.rows[block];
            if (rows.due == 0) {
                next.* = area.values.items[block];
                rows.changed = 0;
                continue;
            }
            area.widen(area.values.items, block, &sides, &wide);
            self.leaf(&wide, &area.rest.items[block], rows);
            for (0..64) |row| next[row * 8 ..][0..8].* = wide[Area.rowOf(row)..][0..8].*;
        }
    }

    /// Goes through the rows of a leaf until none changes, up and down in turn.
    /// Those that wait for the front stay due.
    fn leaf(self: Spread, wide: *Area.Wide, rest: *const areas.Block, rows: *Rows) void {
        var later = rows.due;
        var is_up = true;
        rows.* = .{ .changed = 0, .due = 0 };
        while (later != 0) : (is_up = !is_up) {
            var now = later;
            later = 0;
            while (now != 0) {
                const row: u6 = @intCast(if (is_up) @ctz(now) else 63 - @clz(now));
                const bit = @as(u64, 1) << row;
                now ^= bit;
                const is_changed, const waits = self.pass(wide, row, rest[@as(usize, row) * 8 ..][0..8].*);
                if (waits) rows.due |= bit;
                if (!is_changed) continue;
                rows.changed |= bit;
                const near = bit | bit << 8 | bit >> 8 | (if (row % 8 < 7) bit << 1 else 0) | (if (row % 8 > 0) bit >> 1 else 0);
                const ahead = if (is_up) ~(bit | (bit - 1)) else bit - 1;
                now |= near & ahead;
                later |= near & ~ahead;
            }
        }
    }

    /// Gives the voxels of a row a lesser distance, if they can have one. Returns if
    /// one got it, and if one has to wait for it.
    fn pass(self: Spread, wide: *Area.Wide, row: usize, most: Eight) [2]bool {
        const at = Area.rowOf(row);
        const value: Eight = wide[at..][0..8].*;
        const distance = distanceFrom(&Area.neighbors(wide, at), self.limit) orelse return .{ false, false };
        const is_less = distance < lesser(8, @abs(value) - @as(Eight, @splat(WORTH)), most);
        if (!@reduce(.Or, is_less)) return .{ false, false };
        const is_near = distance < @as(Eight, @splat(self.front));
        const is_new = is_less & is_near;
        const waits = @reduce(.Or, is_less & !is_near);
        if (!@reduce(.Or, is_new)) return .{ false, waits };
        wide[at..][0..8].* = @select(f32, is_new, @select(f32, value < @as(Eight, @splat(0)), -distance, distance), value);
        return .{ true, waits };
    }
};

/// std.mem.eql goes byte by byte in the wasm module, which took a third of the
/// time to turn a model.
fn isSame(a: *const areas.Block, b: *const areas.Block) bool {
    for (0..64) |row| {
        const own: Eight = a[8 * row ..][0..8].*;
        const other: Eight = b[8 * row ..][0..8].*;
        if (@reduce(.Or, own != other)) return false;
    }
    return true;
}

/// Gives a voxel the distance from its neighbors. Those that are known stay as
/// they are.
const Outward = struct {
    limit: f32,

    pub fn next(self: Outward, value: Eight, near: *const [3][2]Eight, is_known: Eight) Eight {
        const zero: Eight = @splat(0);
        const distance = distanceFrom(near, self.limit) orelse return value;
        return @select(f32, is_known != zero, value, @select(f32, value < zero, -distance, distance));
    }
};

/// The distance of a voxel from those of its neighbors: the one that makes the
/// slope of the field 1, or null if no neighbor has one yet.
fn distanceFrom(near: *const [3][2]Eight, furthest: f32) ?Eight {
    const limit: Eight = @splat(furthest);
    const one: Eight = @splat(1);
    const two: Eight = @splat(2);
    const three: Eight = @splat(3);
    const x = lesser(8, @abs(near[0][0]), @abs(near[0][1]));
    const y = lesser(8, @abs(near[1][0]), @abs(near[1][1]));
    const z = lesser(8, @abs(near[2][0]), @abs(near[2][1]));
    const a = lesser(8, lesser(8, x, y), z);
    if (@reduce(.And, a >= limit)) return null;
    const c = greater(8, greater(8, x, y), z);
    const b = greater(8, lesser(8, x, y), lesser(8, greater(8, x, y), z));

    var distance = a + one;
    const of_two = (a + b + @sqrt(two - (a - b) * (a - b))) / two;
    distance = @select(f32, distance > b, of_two, distance);
    const sum = a + b + c;
    const of_three = (sum + @sqrt(sum * sum - three * (a * a + b * b + c * c - one))) / three;
    return lesser(8, @select(f32, distance > c, of_three, distance), limit);
}
