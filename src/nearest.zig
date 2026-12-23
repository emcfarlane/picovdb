//! Finds which of many things is nearest to each voxel: the triangles of a mesh,
//! or disks on a surface. The voxels next to them know theirs. Those further out
//! try the things of the voxels next to them, one voxel at a time, until none
//! finds a nearer one. Now and then the nearest thing doesn't get to a voxel,
//! which then has another one that is a little further.

const std = @import("std");
const Allocator = std.mem.Allocator;
const picovdb = @import("picovdb.zig");
const Jobs = @import("jobs.zig").Jobs;
const Area = @import("area.zig").Area;
const Eight = @import("area.zig").Eight;

/// Eight points.
pub const Points = [3]Eight;
/// Where the voxels of a row are in it.
pub const ROW: Eight = .{ 0, 1, 2, 3, 4, 5, 6, 7 };

/// The nearest thing of each voxel of a leaf, or NONE.
pub const Things = [512]u32;
pub const NONE = std.math.maxInt(u32);

/// They are in `next` of the area. The squares of the distances to them are in
/// `values`.
pub fn thingsIn(area: *Area, block: usize) *Things {
    return @ptrCast(&area.next.items[block]);
}

/// Voxels of a leaf: one word per x, with 8 bits per y.
pub const Marks = struct {
    /// Those with a distance that is right for sure.
    exact: [8]u64,
    /// Those of each parity of x + y + z that got a nearer thing since the last
    /// pass for the other one.
    fresh: [2][8]u64,
};

/// The voxels of a parity in the word of an x.
pub fn ofParity(parity: u1, x: usize) u64 {
    return if ((x + parity) % 2 == 0) 0xaa55_aa55_aa55_aa55 else 0x55aa_55aa_55aa_55aa;
}

/// Lets each voxel try the things of the voxels next to it, until that gives none
/// a nearer one. A pass is for the voxels of one parity, and those next to them
/// have the other one. So nothing that it reads changes.
///
/// `with.distancesSq` gives the squares of how far eight things are from points,
/// which count from `origin`. `with.furthestSq` is the most that it may be for a
/// voxel of a block.
pub fn passOn(gpa: Allocator, jobs: Jobs, area: *Area, marks: []Marks, origin: [3]i32, with: anytype) Allocator.Error!void {
    const has_changed = try gpa.alloc(bool, marks.len);
    defer gpa.free(has_changed);
    try area.listWork(gpa);
    var parity: u1 = 0;
    while (area.work.items.len > 0) : (parity ^= 1) {
        jobs.each(area.work.items.len, Area.PART, Pass(@TypeOf(with)){ .area = area, .marks = marks, .origin = origin, .with = with, .parity = parity });
        for (marks, has_changed) |*of, *has| {
            has.* = !std.mem.allEqual(u64, &of.fresh[parity], 0);
            of.fresh[parity ^ 1] = @splat(0); // all have seen them
        }
        area.listChanged(has_changed);
    }
}

fn Pass(comptime With: type) type {
    return struct {
        area: *Area,
        marks: []Marks,
        origin: [3]i32,
        with: With,
        /// Of the voxels that this is for.
        parity: u1,

        const Self = @This();

        pub fn run(self: Self, _: usize, first: usize, end: usize) void {
            for (self.area.work.items[first..end]) |block| self.leaf(block);
        }

        fn leaf(self: *const Self, block: u32) void {
            const area = self.area;
            const place = &area.leaves.items[block];
            const marks = &self.marks[block];
            const things = thingsIn(area, block);
            const last = &marks.fresh[self.parity ^ 1];
            var trial: Trial(With) = .init(area, self.marks, block, self.origin, self.with);

            // Those one down and one up on each axis.
            const nothing: [8]u64 = @splat(0);
            var near: [6]*const Things = @splat(things);
            var fresh: [6]*const [8]u64 = @splat(&nothing);
            for (&near, &fresh, [6]usize{ 4, 22, 10, 16, 12, 14 }) |*to, *marks_of, n| {
                const other = place.around[n];
                if (other >= Area.INSIDE) continue;
                to.* = thingsIn(area, other);
                marks_of.* = &self.marks[other].fresh[self.parity ^ 1];
            }
            const lowest = 0x0101_0101_0101_0101; // z = 0
            for (0..8) |x| {
                const own = last[x];
                const from: [6]u64 = .{
                    if (x > 0) last[x - 1] else fresh[0][7],
                    if (x < 7) last[x + 1] else fresh[1][0],
                    own << 8 | fresh[2][x] >> 56,
                    own >> 8 | fresh[3][x] << 56,
                    (own << 1 & ~@as(u64, lowest)) | (fresh[4][x] >> 7 & lowest),
                    (own >> 1 & ~@as(u64, lowest << 7)) | (fresh[5][x] & lowest) << 7,
                };
                for (from, 0..) |has, side| {
                    const step = @as(usize, 64) >> @intCast(side / 2 * 3);
                    var voxels = has & ~marks.exact[x];
                    while (voxels != 0) : (voxels &= voxels - 1) {
                        const n = x * 64 + @ctz(voxels);
                        const at = n / step % 8;
                        const thing = if (side % 2 == 0)
                            (if (at > 0) things[n - step] else near[side][n + 7 * step])
                        else
                            (if (at < 7) things[n + step] else near[side][n - 7 * step]);
                        if (thing != things[n]) trial.add(@intCast(n), thing);
                    }
                }
            }
            trial.finish();
        }
    };
}

/// Voxels of a leaf with things that may be nearer, measured eight at a time.
pub fn Trial(comptime With: type) type {
    return struct {
        area: *Area,
        marks: *Marks,
        with: With,
        block: u32,
        /// The first voxel of the leaf, counted from the origin.
        first: [3]i32,
        count: usize = 0,
        voxels: [8]u32 = undefined,
        things: [8]u32 = undefined,

        const Self = @This();

        pub fn init(area: *Area, marks: []Marks, block: u32, origin: [3]i32, with: With) Self {
            var self: Self = .{ .area = area, .marks = &marks[block], .with = with, .block = block, .first = area.leaves.items[block].leaf };
            for (&self.first, origin) |*v, from| v.* -= from;
            return self;
        }

        pub fn add(self: *Self, voxel: u32, thing: u32) void {
            const i = self.count;
            self.voxels[i] = voxel;
            self.things[i] = thing;
            self.count += 1;
            if (self.count == 8) self.measure();
        }

        /// Measures those that are left.
        pub fn finish(self: *Self) void {
            if (self.count > 0) self.measure();
        }

        fn measure(self: *Self) void {
            const count = self.count;
            self.count = 0;
            for (self.things[count..], self.voxels[count..]) |*thing, *voxel| {
                thing.* = self.things[0];
                voxel.* = self.voxels[0];
            }
            const voxels: @Vector(8, u32) = self.voxels;
            const seven: @Vector(8, u32) = @splat(7);
            var points: Points = .{ @floatFromInt(voxels >> @splat(6)), @floatFromInt(voxels >> @splat(3) & seven), @floatFromInt(voxels & seven) };
            for (&points, self.first) |*to, v| to.* += @splat(@floatFromInt(v));
            const measured: [8]f32 = self.with.distancesSq(&self.things, points);
            const distances = &self.area.values.items[self.block];
            const things = thingsIn(self.area, self.block);
            for (measured[0..count], self.voxels[0..count], self.things[0..count]) |distance, n, thing| {
                if (distance >= distances[n] or distance > self.with.furthestSq(self.block, n)) continue;
                distances[n] = distance;
                things[n] = thing;
                self.marks.fresh[(n / 64 + n / 8 + n) & 1][n / 64] |= @as(u64, 1) << @intCast(n % 64);
            }
        }
    };
}
