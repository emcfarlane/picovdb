//! Leaves in blocks of memory that know their neighbors, for work that gives
//! each voxel a value from those around it.

const std = @import("std");
const Allocator = std.mem.Allocator;
const picovdb = @import("picovdb.zig");
const Jobs = @import("jobs.zig").Jobs;

/// The values of a leaf.
pub const Block = [512]f32;
pub const Eight = @Vector(8, f32);

/// Leaves to work on, and those next to them, which are only read.
pub const Area = struct {
    /// The block of each leaf of a region, or NOTHING, for each region here.
    regions: std.AutoArrayHashMapUnmanaged([3]i32, void) = .empty,
    blocks: std.ArrayList([16 * 16 * 16]u32) = .empty,
    /// The leaf of each block.
    leaves: std.ArrayList(Place) = .empty,
    values: std.ArrayList(Block) = .empty,
    next: std.ArrayList(Block) = .empty,
    /// What the passes need to know about each voxel besides its value.
    rest: std.ArrayList(Block) = .empty,
    /// The blocks to change.
    work: std.ArrayList(u32) = .empty,

    pub const NOTHING = std.math.maxInt(u32);
    pub const OUTSIDE = NOTHING - 1;
    pub const INSIDE = NOTHING - 2;
    /// Leaves that a thread takes at a time.
    pub const PART = 16;

    pub const Place = struct {
        /// The first voxel.
        leaf: [3]i32,
        region: u32,
        /// If its values may change.
        is_work: bool,
        /// If it has values of more than one kind.
        is_mixed: bool = false,
        /// The blocks of the leaves around it and its own, or a side: z counts
        /// fastest, then y, then x. Only for work.
        around: [27]u32 = undefined,
    };

    /// A leaf with a border of one voxel.
    pub const Wide = [10 * 10 * 10]f32;
    /// Leaves that are all outside, and all inside.
    pub const Sides = [2]Block;

    pub fn deinit(self: *Area, gpa: Allocator) void {
        inline for (comptime std.meta.fieldNames(Area)) |name| @field(self, name).deinit(gpa);
    }

    pub fn clearRetainingCapacity(self: *Area) void {
        inline for (comptime std.meta.fieldNames(Area)) |name| @field(self, name).clearRetainingCapacity();
    }

    pub fn clearAndFree(self: *Area, gpa: Allocator) void {
        self.deinit(gpa);
        self.* = .{};
    }

    /// The index of a region, which joins if it isn't here.
    pub fn regionOf(self: *Area, gpa: Allocator, region: [3]i32) Allocator.Error!u32 {
        const entry = try self.regions.getOrPut(gpa, region);
        if (!entry.found_existing) {
            errdefer _ = self.regions.pop();
            try self.blocks.append(gpa, @splat(NOTHING));
        }
        return @intCast(entry.index);
    }

    pub fn add(self: *Area, gpa: Allocator, leaf: [3]i32, is_work: bool) Allocator.Error!void {
        const region = try self.regionOf(gpa, regionAt(leaf));
        const block = &self.blocks.items[region][picovdb.lowerCoordToOffset(leaf)];
        try self.leaves.append(gpa, .{ .leaf = leaf, .region = region, .is_work = is_work });
        block.* = @intCast(self.leaves.items.len - 1);
    }

    /// Removes the leaves that were added last, so that `count` are left.
    pub fn shrink(self: *Area, count: usize) void {
        for (self.leaves.items[count..]) |*place| self.blocks.items[place.region][picovdb.lowerCoordToOffset(place.leaf)] = NOTHING;
        self.leaves.shrinkRetainingCapacity(count);
    }

    /// The block of a leaf, or NOTHING.
    pub fn blockAt(self: *const Area, leaf: [3]i32) u32 {
        const region = self.regions.getIndex(regionAt(leaf)) orelse return NOTHING;
        return self.blocks.items[region][picovdb.lowerCoordToOffset(leaf)];
    }

    /// The blocks around a leaf and its own, or NOTHING.
    pub fn around(self: *const Area, place: *const Place) [27]u32 {
        var found: [27]u32 = undefined;
        const slot = picovdb.lowerCoordToOffset(place.leaf);
        const x, const y, const z = .{ slot >> 8, slot >> 4 & 15, slot & 15 };
        if (x -% 1 < 14 and y -% 1 < 14 and z -% 1 < 14) {
            const blocks = &self.blocks.items[place.region];
            for (&found, 0..) |*to, n| to.* = blocks[slot + n / 9 * 256 + n / 3 % 3 * 16 + n % 3 - (256 + 16 + 1)];
        } else {
            for (&found, 0..) |*to, n| to.* = self.blockAt(nextTo(place.leaf, n));
        }
        return found;
    }

    /// Finds what is around a leaf, for its values. `sides.isInside` tells about
    /// voxels of leaves that aren't here.
    pub fn findAround(self: *const Area, place: *Place, sides: anytype) void {
        place.around = self.around(place);
        for (&place.around, 0..) |*block, n| {
            if (block.* != NOTHING) continue;
            const leaf = nextTo(place.leaf, n);
            block.* = if (sides.isInside(.{ leaf[0] + 4, leaf[1] + 4, leaf[2] + 4 })) INSIDE else OUTSIDE;
        }
    }

    /// The leaf that is number n of those around one.
    pub fn nextTo(leaf: [3]i32, n: usize) [3]i32 {
        return .{ leaf[0] + (@as(i32, @intCast(n / 9)) - 1) * 8, leaf[1] + (@as(i32, @intCast(n / 3 % 3)) - 1) * 8, leaf[2] + (@as(i32, @intCast(n % 3)) - 1) * 8 };
    }

    /// A row of voxels.
    pub const ROW: @Vector(8, f32) = .{ 0, 1, 2, 3, 4, 5, 6, 7 };

    /// Where the voxels of a row of a leaf are, from an origin.
    pub fn placesOf(leaf: [3]i32, origin: [3]i32, row: usize) [3]@Vector(8, f32) {
        var at: [3]@Vector(8, f32) = undefined;
        for (&at, picovdb.slotOrigin(leaf, @intCast(row * 8), 0, 3), origin) |*to, v, first| to.* = @splat(@floatFromInt(v - first));
        at[2] += ROW;
        return at;
    }

    /// If a leaf has voxels in a box.
    pub fn isIn(leaf: [3]i32, first: [3]i32, last: [3]i32) bool {
        for (leaf, first, last) |v, a, b| if (v + 7 < a or v > b) return false;
        return true;
    }

    /// The first voxel of the region that holds a voxel.
    pub fn regionAt(leaf: [3]i32) [3]i32 {
        return .{ leaf[0] & ~@as(i32, 127), leaf[1] & ~@as(i32, 127), leaf[2] & ~@as(i32, 127) };
    }

    /// Makes room for the values of all leaves.
    pub fn reserve(self: *Area, gpa: Allocator) Allocator.Error!void {
        inline for (.{ "values", "next", "rest" }) |name| try @field(self, name).resize(gpa, self.leaves.items.len);
    }

    /// Lists the work, once it is known.
    pub fn listWork(self: *Area, gpa: Allocator) Allocator.Error!void {
        try self.work.ensureTotalCapacity(gpa, self.leaves.items.len);
        for (self.leaves.items, 0..) |*place, block| if (place.is_work) self.work.appendAssumeCapacity(@intCast(block));
    }

    /// Lists the work for another pass: the leaves with `is_work` that have a
    /// change in them, or in a leaf that shares a side with them. The others
    /// would get nothing new. `has_changed` has a value for each block.
    pub fn listChanged(self: *Area, has_changed: []const bool) void {
        self.work.clearRetainingCapacity();
        for (self.leaves.items, 0..) |*place, block| {
            if (!place.is_work) continue;
            for ([_]usize{ 13, 4, 10, 12, 14, 16, 22 }) |n| {
                const near = place.around[n];
                if (near >= INSIDE or !has_changed[near]) continue;
                self.work.appendAssumeCapacity(@intCast(block));
                break;
            }
        }
    }

    /// Gives each voxel of the work the value that `with.next` works out for a
    /// row of eight, from their values, their neighbors and `rest`. The values
    /// from before are in `next` then. A block that isn't work has to have the
    /// same values in both.
    pub fn pass(self: *Area, jobs: Jobs, outside: f32, inside: f32, with: anytype) void {
        const Pass = struct {
            area: *Area,
            outside: f32,
            inside: f32,
            with: @TypeOf(with),

            pub fn run(own: @This(), _: usize, first: usize, end: usize) void {
                const area = own.area;
                const sides: Sides = .{ @splat(own.outside), @splat(own.inside) };
                var wide: Wide = undefined;
                for (area.work.items[first..end]) |block| {
                    area.widen(area.values.items, block, &sides, &wide);
                    const next = &area.next.items[block];
                    const rest = &area.rest.items[block];
                    for (0..64) |row| {
                        const at = rowOf(row);
                        next[row * 8 ..][0..8].* = own.with.next(wide[at..][0..8].*, &neighbors(&wide, at), rest[row * 8 ..][0..8].*);
                    }
                }
            }
        };
        jobs.each(self.work.items.len, PART, Pass{ .area = self, .outside = outside, .inside = inside, .with = with });
        std.mem.swap(std.ArrayList(Block), &self.values, &self.next);
    }

    /// Where a row of the leaf starts in it with its border.
    pub fn rowOf(row: usize) usize {
        return ((row / 8 + 1) * 10 + row % 8 + 1) * 10 + 1;
    }

    /// Below and above eight voxels of a row on each axis.
    pub fn neighbors(wide: *const Wide, at: usize) [3][2]Eight {
        var pairs: [3][2]Eight = undefined;
        for (&pairs, [3]usize{ 100, 10, 1 }) |*pair, away| pair.* = .{ wide[at - away ..][0..8].*, wide[at + away ..][0..8].* };
        return pairs;
    }

    /// The values of a block with a border from those around it.
    pub fn widen(self: *const Area, values: []const Block, own: u32, sides: *const Sides, wide: *Wide) void {
        var blocks: [27]*const Block = undefined;
        for (&blocks, self.leaves.items[own].around) |*to, from| to.* = switch (from) {
            OUTSIDE => &sides[0],
            INSIDE => &sides[1],
            else => |block| &values[block],
        };
        for (0..10) |x| for (0..10) |y| {
            const near = blocks[((x + 7) / 8 * 3 + (y + 7) / 8) * 3 ..][0..3];
            const from = ((x + 7) % 8 * 8 + (y + 7) % 8) * 8;
            const row = wide[(x * 10 + y) * 10 ..][0..10];
            row[0] = near[0][from + 7];
            row[1..9].* = near[1][from..][0..8].*;
            row[9] = near[2][from];
        };
    }
};
