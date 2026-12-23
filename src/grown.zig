//! A grid whose surface is moved out or in, as a solid that takes the place of a
//! model. Only where the surface is counts. The distances further away may be too
//! small: a join leaves such where two solids meet, inside of what they become.
//!
//!   1. Each voxel next to the surface makes a small disk there: at the point
//!      nearest to it, and facing it. Together they about cover the surface.
//!   2. The distances around a voxel in the band tell where the surface is. If
//!      there is a disk, and as far away as they say, then its distance is right.
//!   3. Pass the disks on to the other voxels, as each gets the nearest one.
//!      Those whose disk doesn't reach the point below them also measure the
//!      disks of the voxels around that point.
//!   4. Take the amount off the distances.

const std = @import("std");
const Allocator = std.mem.Allocator;
const picovdb = @import("picovdb.zig");
const codecs = @import("codec.zig");
const nearest = @import("nearest.zig");
const solids = @import("solid.zig");
const Area = @import("area.zig").Area;
const Eight = @import("area.zig").Eight;
const Lane = solids.Lane;
const LeavesOf = solids.LeavesOf;
const Points = nearest.Points;
const greater = picovdb.greater;
const lesser = picovdb.lesser;
const pointOf = solids.pointOf;
const voxelOf = solids.voxelOf;

pub const Grown = struct {
    file: *const picovdb.File,
    /// The index of the grid, and the grid.
    index: usize,
    grid: *const picovdb.Grid,
    /// How far out, in voxels. Below zero it is in.
    amount: f32,
    /// The end of its band.
    band: f32,

    /// The furthest that it goes at once, as a region needs all that is this near.
    pub const FURTHEST_STEP = 8;
    /// A distance of the grid is right if it is between these, from the one to a
    /// disk. A corner can be missing from the disks, and they stick out a little.
    const SLACK = [2]f32{ -0.25, 0.05 };

    pub fn init(file: *const picovdb.File, index: usize, amount: f32) error{GridTooLarge}!Grown {
        std.debug.assert(@abs(amount) <= FURTHEST_STEP);
        const grid = &file.grids.items[index];
        for (grid.bounds_min ++ grid.bounds_max) |v| if (v <= -solids.FURTHEST or v >= solids.FURTHEST) return error.GridTooLarge;
        return .{ .file = file, .index = index, .grid = grid, .amount = amount, .band = @min(grid.outside, -grid.inside) };
    }

    /// How far a voxel in the band of the model can be from the surface of the grid.
    fn around(self: *const Grown, limit: f32) f32 {
        return @abs(self.amount) + limit;
    }

    /// How many voxels away the values of one can come from.
    pub fn margin(self: *const Grown, limit: f32) i32 {
        return @intFromFloat(@ceil(self.around(limit) + 2 * solids.HALF_VOXEL));
    }

    /// How often disks have to be passed on until each voxel has seen its own. They
    /// go along the axes, so to a corner of a cube the way is longest.
    pub fn passes(self: *const Grown, limit: f32) u32 {
        return @intFromFloat(@ceil((self.around(limit) + solids.HALF_VOXEL) * @sqrt(3.0)));
    }

    /// The box with all voxels that can be in the band because of a leaf, or null
    /// if the surface isn't in it.
    fn boxOf(own: LeavesOf.Own, reach: f64) ?[2][3]f64 {
        var box: picovdb.Box = .empty;
        const surface = codecs.surfaceOf(own.leaf);
        box.addVoxels(own.origin, &surface);
        if (box.min[0] > box.max[0]) return null;
        return .{ pointOf(box.min, -reach), pointOf(box.max, 1 + reach) }; // a cell has its corners one up
    }

    /// Lists the regions that may have voxels in the band.
    pub fn addRegions(self: *const Grown, gpa: Allocator, limit: f32, found: *solids.Regions) solids.Error!void {
        var accessor: picovdb.Accessor = .init(self.file, self.grid);
        for (self.file.roots.items[self.grid.upper_start..][0..self.grid.upper_count], self.file.uppers.items[self.grid.upper_start..][0..self.grid.upper_count]) |root, *upper| {
            for (&upper.words, 0..) |word, w| {
                var bits = word.value & word.state;
                while (bits != 0) : (bits &= bits - 1) {
                    var leaves: LeavesOf = .init(&accessor, picovdb.slotOrigin(picovdb.keyToCoord(root.key), @intCast(w * 32 + @ctz(bits)), 7, 5));
                    while (leaves.next()) |own| {
                        const low, const high = boxOf(own, self.around(limit)) orelse continue;
                        var near = picovdb.nodesOf(voxelOf(low, .up), voxelOf(high, .down), 7);
                        while (near.next()) |region| try found.put(gpa, region, {});
                    }
                    if (found.count() > solids.MOST_REGIONS) return error.GridTooLarge;
                }
            }
        }
    }

    /// Marks the leaves of the lane that may have voxels in the band, and those
    /// between them and the surface.
    pub fn findLeaves(self: *const Grown, lane: *Lane, limit: f32) void {
        const reach = self.around(limit);
        const first = voxelOf(pointOf(lane.first, -reach - 1), .down);
        const last = voxelOf(pointOf(lane.first, @as(f64, @floatFromInt(8 * lane.side)) + reach), .up);
        var regions = picovdb.nodesOf(first, last, 7);
        while (regions.next()) |region| {
            var leaves: LeavesOf = .init(&lane.leaves.accessor, region);
            while (leaves.next()) |own| {
                if (!own.isIn(first, last)) continue;
                const low, const high = boxOf(own, reach) orelse continue;
                lane.markNear(low, high);
            }
        }
    }

    /// The side of a leaf that the surface is far from.
    pub fn isInside(_: *const Grown, lane: *Lane, leaf: [3]i32) bool {
        return lane.leaves.accessor.getValue(.{ leaf[0] + 4, leaf[1] + 4, leaf[2] + 4 }) < 0;
    }

    /// Fills the distances of the leaves of a region, and of those one up.
    pub fn fill(self: *const Grown, gpa: Allocator, lane: *Lane, region: [3]i32, limit: f32) Allocator.Error!void {
        const area = &lane.area;
        const count = area.leaves.items.len;
        lane.disks.clearRetainingCapacity();
        try lane.marks.resize(gpa, count);
        // `rest` has the distances of the grid, and `values` get the squares of
        // those to the disks.
        for (area.leaves.items, area.rest.items) |*place, *own| switch (lane.leaves.valuesOf(place.leaf)) {
            .all => |value| own.* = @splat(value),
            .each => |block| own.* = block.*,
        };
        for (0..count) |block| try self.addDisks(gpa, lane, @intCast(block), limit);
        const near = self.nearOf(lane, limit);
        for (0..count) |block| self.lookDown(lane, block, near);
        for (area.values.items, lane.marks.items) |*distances, *marks| {
            const has_disk: [8]u64 = @bitCast(@as(@Vector(512, f32), distances.*) < @as(@Vector(512, f32), @splat(std.math.inf(f32))));
            for (&marks.fresh, 0..) |*fresh, parity| for (fresh, has_disk, 0..) |*to, has, x| {
                to.* = has & nearest.ofParity(@intCast(parity), x);
            };
        }
        try nearest.passOn(gpa, .{}, area, lane.marks.items, lane.first, near);

        const end: Eight = @splat(limit);
        const zero: Eight = @splat(0);
        for (area.leaves.items, area.values.items, area.rest.items, lane.marks.items, 0..) |*place, *values, *before, *marks, block| {
            // The leaves around the region were only for their disks. A cell has its
            // corners one up.
            const is_needed = for (place.leaf, region) |v, from| {
                if (v < from or v > from + 128) break false;
            } else true;
            if (is_needed) for (0..64) |row| {
                const was: Eight = before[row * 8 ..][0..8].*;
                const is_exact: u8 = @truncate(marks.exact[row / 8] >> @intCast(row % 8 * 8));
                var distance = @abs(was);
                if (is_exact != 255) {
                    const measured = near.distances(lane.first, block, row, ~is_exact);
                    const is_right = @as(@Vector(8, bool), @bitCast(is_exact)) | self.agrees(distance, measured);
                    distance = @select(f32, is_right, distance, measured);
                }
                const grown = @select(f32, was < zero, -distance, distance) - @as(Eight, @splat(self.amount));
                values[row * 8 ..][0..8].* = lesser(8, greater(8, grown, -end), end);
            };
        }
    }

    /// If distances of the grid are right, by those to the disks.
    fn agrees(self: *const Grown, distances: Eight, measured: Eight) @Vector(8, bool) {
        return (distances < @as(Eight, @splat(self.band))) & (distances >= measured + @as(Eight, @splat(SLACK[0]))) & (distances <= measured + @as(Eight, @splat(SLACK[1])));
    }

    /// Finds the voxels whose distance is right, and gives each a disk that is
    /// about the nearest one.
    fn lookDown(self: *const Grown, lane: *Lane, block: usize, near: Near) void {
        const area = &lane.area;
        const place = &area.leaves.items[block];
        const marks = &lane.marks.items[block];
        const things = nearest.thingsIn(area, block);
        const distances = &area.values.items[block];
        const own = &area.rest.items[block];
        const zero: Eight = @splat(0);
        // Those further away would need more than the leaves next to this one.
        const known = @min(self.band, 7);
        if (!@reduce(.Or, @abs(@as(@Vector(512, f32), own.*)) < @as(@Vector(512, f32), @splat(known)))) return;

        var wide: Area.Wide = undefined;
        area.widen(area.rest.items, @intCast(block), &.{ @splat(self.band), @splat(-self.band) }, &wide);
        for (0..64) |row| {
            const values: Eight = own[row * 8 ..][0..8].*;
            const size = @abs(values);
            const furthest = @select(f32, values < zero, @as(Eight, @splat(near.furthest[1])), @as(Eight, @splat(near.furthest[0])));
            var bits: u8 = @bitCast((size < @as(Eight, @splat(known))) & (size * size <= furthest));
            if (bits == 0) continue;
            var slope: Points = undefined;
            var steepness = zero;
            for (&slope, Area.neighbors(&wide, Area.rowOf(row))) |*part, pair| {
                // Past the band there is no distance, so only the other side counts.
                const down = @abs(pair[0]) < @as(Eight, @splat(self.band));
                const up = @abs(pair[1]) < @as(Eight, @splat(self.band));
                const low = @select(f32, down, values - pair[0], @select(f32, up, pair[1] - values, zero));
                const high = @select(f32, up, pair[1] - values, @select(f32, down, values - pair[0], zero));
                part.* = low + high;
                steepness += part.* * part.*;
            }
            const by = values / greater(8, @sqrt(steepness), @splat(1e-6));
            const at = placesOf(place.leaf, lane.first, row);
            var foot: [3][8]f32 = undefined;
            for (&foot, at, slope, 0..) |*to, v, part, axis| to.* = v - part * by - @as(Eight, @splat(@floatFromInt(place.leaf[axis] - lane.first[axis])));
            const has_own: u8 = @truncate((marks.fresh[0][row / 8] | marks.fresh[1][row / 8]) >> @intCast(row % 8 * 8));
            var which: [8]u32 = @splat(0);
            var found: u8 = 0;
            while (bits != 0) : (bits &= bits - 1) {
                const n = @ctz(bits);
                const disk = if (has_own >> @intCast(n) & 1 == 1) things[row * 8 + n] else diskAt(area, lane.marks.items, place, .{ foot[0][n], foot[1][n], foot[2][n] }) orelse continue;
                which[n] = disk;
                found |= @as(u8, 1) << @intCast(n);
            }
            if (found == 0) continue;
            const measured = @sqrt(Disks.get(near.disks, &which).measure(at).distances);
            const is_right: u8 = found & @as(u8, @bitCast(self.agrees(size, measured)));
            marks.exact[row / 8] |= @as(u64, is_right) << @intCast(row % 8 * 8);
            const squares: [8]f32 = measured * measured;
            bits = is_right & ~has_own;
            while (bits != 0) : (bits &= bits - 1) {
                const n = @ctz(bits);
                things[row * 8 + n] = which[n];
                distances[row * 8 + n] = squares[n];
            }
        }
    }

    /// The disk of a voxel next to a point, which counts from the leaf.
    fn diskAt(area: *Area, all: []const nearest.Marks, place: *const Area.Place, point: [3]f32) ?u32 {
        var low: [3]i32 = undefined;
        var closest: u32 = 0;
        for (&low, point) |*to, v| {
            to.* = @intFromFloat(@floor(v));
            closest = closest << 1 | @intFromBool(v - @as(f32, @floatFromInt(to.*)) >= 0.5);
        }
        for (0..8) |n| {
            const corner = closest ^ n;
            const x: u32 = @intCast(low[0] + 8 + @as(i32, @intCast(corner >> 2)));
            const y: u32 = @intCast(low[1] + 8 + @as(i32, @intCast(corner >> 1 & 1)));
            const z: u32 = @intCast(low[2] + 8 + @as(i32, @intCast(corner & 1)));
            const block = place.around[x / 8 * 9 + y / 8 * 3 + z / 8];
            if (block >= Area.INSIDE) continue;
            const fresh = &all[block].fresh;
            if ((fresh[0][x % 8] | fresh[1][x % 8]) >> @intCast(y % 8 * 8 + z % 8) & 1 == 1) return nearest.thingsIn(area, block)[(x % 8 * 8 + y % 8) * 8 + z % 8];
        }
        return null;
    }

    /// Where the voxels of a row are.
    fn placesOf(leaf: [3]i32, origin: [3]i32, row: usize) Points {
        var at: Points = undefined;
        for (&at, picovdb.slotOrigin(leaf, @intCast(row * 8), 0, 3), origin) |*to, v, first| to.* = @splat(@floatFromInt(v - first));
        at[2] += nearest.ROW;
        return at;
    }

    fn nearOf(self: *const Grown, lane: *Lane, limit: f32) Near {
        return .{ .disks = lane.disks.items, .area = &lane.area, .furthest = self.furthestSq(limit) };
    }

    /// The squares of how far voxels outside and inside may be from their disk.
    pub fn furthestSq(self: *const Grown, limit: f32) [2]f32 {
        var furthest: [2]f32 = .{ limit + self.amount, limit - self.amount };
        for (&furthest) |*most| {
            // A disk that isn't the nearest one is a little further. The corners of
            // a cell with the surface in it always get one.
            most.* = @max(most.* + 0.5, 2 * solids.HALF_VOXEL);
            most.* *= most.*;
        }
        return furthest;
    }

    /// A part of the surface. A point has neither a normal nor a radius.
    pub const Disk = extern struct {
        /// It counts from the first voxel of the lane.
        center: [3]f32 align(16),
        radius: f32,
        normal: [3]f32,
        _: f32 = 0,
    };

    /// The voxel that is nearer to the surface makes the disk, of two next to each
    /// other with it in between. If it is about in the middle both do.
    const NEARER = 0.6;
    /// Wider ones leave no gaps, but stick out more where two sides meet.
    const WIDEST = 0.6;
    /// Disks stay this near to the surface, where it is round or ends at an edge.
    const FLAT = 0.05;
    /// How far the square of a slope can be from 1.
    const STEEP = [2]f32{ 0.03, 0.2 };

    /// Makes the disks of the voxels in a leaf that have the surface between them
    /// and one of the six next to them. Where it is sharp these don't get to the
    /// edge, so other voxels near it add the point that they are nearest to.
    fn addDisks(self: *const Grown, gpa: Allocator, lane: *Lane, block: u32, limit: f32) Allocator.Error!void {
        const area = &lane.area;
        area.values.items[block] = @splat(std.math.inf(f32));
        nearest.thingsIn(area, block).* = @splat(nearest.NONE);
        lane.marks.items[block] = .{ .exact = @splat(0), .fresh = @splat(@splat(0)) };
        var wide: Area.Wide = undefined;
        area.widen(area.rest.items, block, &.{ @splat(self.band), @splat(-self.band) }, &wide);

        // The voxels below zero, with a bit for each along z.
        var below: [10 * 10]u10 = undefined;
        for (&below, 0..) |*bits, row| bits.* = @bitCast(@as(@Vector(10, f32), wide[row * 10 ..][0..10].*) < @as(@Vector(10, f32), @splat(0)));
        if ((below[0] == 0 or below[0] == ~@as(u10, 0)) and std.mem.allEqual(u10, &below, below[0])) return;

        const first = lane.disks.items.len;
        var voxels: [512]u32 = undefined;
        const zero: Eight = @splat(0);
        const one: Eight = @splat(1);
        for (0..64) |row| {
            const at = Area.rowOf(row);
            const values: Eight = wide[at..][0..8].*;
            const is_inside = values < zero;
            // How far the nearest of the six lines to other voxels goes to the
            // surface, and which way it leads.
            var along: Eight = @splat(2);
            var way: Points = @splat(zero);
            var slope: Points = undefined;
            var steepness = zero;
            var bend = zero;
            const pairs = Area.neighbors(&wide, at);
            for (&slope, pairs, 0..) |*part, pair, axis| {
                for (pair, [2]f32{ -1, 1 }) |other, side| {
                    const to = @select(f32, is_inside != (other < zero), values / (values - other), @as(Eight, @splat(2)));
                    const is_nearer = to < along;
                    along = @select(f32, is_nearer, to, along);
                    for (&way, 0..) |*v, n| v.* = @select(f32, is_nearer, @as(Eight, @splat(if (n == axis) side else 0)), v.*);
                    bend += other - values;
                }
                part.* = (pair[1] - pair[0]) * @as(Eight, @splat(0.5));
                steepness += part.* * part.*;
            }
            const is_near = @abs(values) <= one;
            const is_next = along <= @as(Eight, @splat(NEARER));
            const is_sharp = is_near & ~is_next & (@abs(bend) > one) & (steepness > @as(Eight, @splat(0.4)));
            const sharp: u8 = @bitCast(is_sharp);
            var bits: u8 = sharp | @as(u8, @bitCast(is_next));
            if (bits == 0) continue;

            const is_rough = is_next & (@abs(steepness - one) > @as(Eight, @splat(STEEP[0])));
            if (@reduce(.Or, is_rough)) lookToOneSide(values, &pairs, is_rough, &slope, &steepness);
            // In a thin wall or a corner the slope says nothing. The point on the
            // line is on the surface for sure.
            const is_smooth = is_near & is_next & (@abs(steepness - one) < @as(Eight, @splat(STEEP[1])));
            const by = one / @sqrt(greater(8, steepness, @splat(1e-6)));
            // The bend is how round it is, over both ways along the surface.
            const widest = lesser(8, @splat(WIDEST), @sqrt(@as(Eight, @splat(2 * FLAT)) / greater(8, @abs(bend), @splat(1e-3))));
            const radius: [8]f32 = @select(f32, is_smooth, untilEdge(values, &pairs, &slope, by, widest), zero);
            var to: [3][8]f32 = undefined;
            var center: [3][8]f32 = undefined;
            var normal: [3][8]f32 = undefined;
            for (&to, &center, &normal, placesOf(area.leaves.items[block].leaf, lane.first, row), slope, way) |*off, *middle, *facing, v, part, step| {
                const unit = part * by;
                const moved = @select(f32, is_smooth | is_sharp, -unit * values, step * along);
                off.* = moved;
                middle.* = v + moved;
                facing.* = @select(f32, is_smooth, unit, zero);
            }
            while (bits != 0) : (bits &= bits - 1) {
                const n: u3 = @intCast(@ctz(bits));
                if (sharp >> n & 1 == 1 and !isCrossed(&below, row, n, .{ to[0][n], to[1][n], to[2][n] })) continue;
                voxels[lane.disks.items.len - first] = @intCast(row * 8 + n);
                try lane.disks.append(gpa, .{ .center = .{ center[0][n], center[1][n], center[2][n] }, .normal = .{ normal[0][n], normal[1][n], normal[2][n] }, .radius = radius[n] });
            }
        }
        const count = lane.disks.items.len - first;
        if (count == 0) return;
        var trial: nearest.Trial(Near) = .init(area, lane.marks.items, block, lane.first, self.nearOf(lane, limit));
        for (voxels[0..count], first..) |voxel, disk| trial.add(voxel, @intCast(disk));
        trial.finish();
    }

    /// Next to an edge some neighbors of a voxel are off the other side of it, and
    /// the slope is a mix of both. Takes it from the neighbors that together make
    /// it 1, for some voxels of a row.
    fn lookToOneSide(values: Eight, pairs: *const [3][2]Eight, wanted: @Vector(8, bool), slope: *Points, steepness: *Eight) void {
        const one: Eight = @splat(1);
        var least = @abs(steepness.* - one) - @as(Eight, @splat(0.01)); // only for a better one
        for (0..8) |sides| {
            var parts: Points = undefined;
            var length: Eight = @splat(0);
            for (&parts, pairs, 0..) |*part, pair, axis| {
                part.* = if (sides >> @intCast(axis) & 1 == 0) values - pair[0] else pair[1] - values;
                length += part.* * part.*;
            }
            const off = @abs(length - one);
            const is_better = wanted & (off < least);
            least = @select(f32, is_better, off, least);
            steepness.* = @select(f32, is_better, length, steepness.*);
            for (slope, parts) |*to, part| to.* = @select(f32, is_better, part, to.*);
        }
    }

    /// How wide the disks of a row can be. No part of the surface is nearer to the
    /// voxels next to one than their distances say.
    fn untilEdge(values: Eight, pairs: *const [3][2]Eight, slope: *const Points, by: Eight, widest: Eight) Eight {
        const zero: Eight = @splat(0);
        const one: Eight = @splat(1);
        var radius = widest;
        for (slope, pairs) |part, pair| {
            const unit = part * by;
            // How far the two are from the middle of the disk, along it.
            const side = @sqrt(greater(8, one - unit * unit, zero));
            for (pair, [2]Eight{ values - unit, values + unit }) |other, height| {
                const distance = greater(8, @abs(other) - @as(Eight, @splat(FLAT)), zero);
                const past = distance * distance - height * height;
                // If one isn't on the side of the disk that it should be on, then the
                // surface ends before it.
                const is_over = (other < zero) == (height < zero);
                const most = @select(f32, is_over, side - @sqrt(greater(8, past, zero)), side * values / (values - other));
                const is_limit = @select(bool, is_over, past > zero, distance > zero);
                radius = @select(f32, is_limit, lesser(8, radius, greater(8, most, zero)), radius);
            }
        }
        return radius;
    }

    /// If the surface passes through the cell of a point next to a voxel. Where two
    /// solids were joined the distances of voxels can lead away from it.
    fn isCrossed(below: *const [10 * 10]u10, row: usize, n: u3, off: [3]f32) bool {
        const x = row / 8 + @intFromBool(off[0] >= 0);
        const y = row % 8 + @intFromBool(off[1] >= 0);
        const z: u4 = @as(u4, n) + @intFromBool(off[2] >= 0);
        var count: u32 = 0;
        for ([_]usize{ x * 10 + y, x * 10 + y + 1, x * 10 + y + 10, x * 10 + y + 11 }) |at| count += @popCount(below[at] >> z & 3);
        return count != 0 and count != 8;
    }

    /// Eight disks.
    const Disks = struct {
        center: Points,
        normal: Points,
        radius: Eight,

        // These two are inline as a call hands the vectors over in memory in wasm.
        inline fn get(all: []const Disk, which: *const [8]u32) Disks {
            const Four = @Vector(4, f32);
            var halves: [2][2][4]Four = undefined;
            for (0..2) |half| {
                var rows: [2][4]Four = undefined;
                for (0..4) |i| {
                    const disk: *const [2]Four = @ptrCast(&all[which[half * 4 + i]]);
                    rows[0][i] = disk[0];
                    rows[1][i] = disk[1];
                }
                for (&halves[half], &rows) |*to, *four| {
                    const a = @shuffle(f32, four[0], four[1], [4]i32{ 0, -1, 1, -2 });
                    const b = @shuffle(f32, four[2], four[3], [4]i32{ 0, -1, 1, -2 });
                    const c = @shuffle(f32, four[0], four[1], [4]i32{ 2, -3, 3, -4 });
                    const d = @shuffle(f32, four[2], four[3], [4]i32{ 2, -3, 3, -4 });
                    to.* = .{
                        @shuffle(f32, a, b, [4]i32{ 0, 1, -1, -2 }),
                        @shuffle(f32, a, b, [4]i32{ 2, 3, -3, -4 }),
                        @shuffle(f32, c, d, [4]i32{ 0, 1, -1, -2 }),
                        @shuffle(f32, c, d, [4]i32{ 2, 3, -3, -4 }),
                    };
                }
            }
            var lanes: [2][4]Eight = undefined;
            for (&lanes, 0..) |*of, k| for (of, 0..) |*to, i| {
                to.* = std.simd.join(halves[0][k][i], halves[1][k][i]);
            };
            return .{ .center = lanes[0][0..3].*, .normal = lanes[1][0..3].*, .radius = lanes[0][3] };
        }

        const Measured = struct {
            /// The squares of the distances to the disks.
            distances: Eight,
            /// The way from the middle of each disk, along it, to below the point,
            /// and how far that is.
            along: Points,
            side: Eight,
        };

        inline fn measure(self: *const Disks, at: Points) Measured {
            const zero: Eight = @splat(0);
            var along: Points = undefined;
            var height = zero;
            for (&along, at, self.center, self.normal) |*v, a, c, n| {
                v.* = a - c;
                height += v.* * n;
            }
            var side = zero;
            for (&along, self.normal) |*v, n| {
                v.* -= n * height;
                side += v.* * v.*;
            }
            side = @sqrt(side);
            const past = greater(8, side - self.radius, zero);
            return .{ .distances = height * height + past * past, .along = along, .side = side };
        }
    };

    /// Measures how far voxels are from the disks.
    const Near = struct {
        disks: []const Disk,
        /// Has the distances of the grid in `rest`.
        area: *Area,
        /// The squares of how far voxels outside and inside may be from the surface.
        furthest: [2]f32,

        /// Of disks that are as near the one whose middle is nearer counts. It gets
        /// further, to the voxels that need it.
        pub fn distancesSq(self: Near, which: *const [8]u32, at: Points) Eight {
            const measured = Disks.get(self.disks, which).measure(at);
            return measured.distances + measured.side * measured.side * @as(Eight, @splat(0.05));
        }

        pub fn furthestSq(self: Near, block: usize, n: usize) f32 {
            return self.furthest[@intFromBool(self.area.rest.items[block][n] < 0)];
        }

        /// The distances of some voxels of a row, or infinity for those that are too
        /// far.
        fn distances(self: Near, origin: [3]i32, block: usize, row: usize, wanted: u8) Eight {
            const things = nearest.thingsIn(self.area, block)[row * 8 ..][0..8];
            const has_disk = @as(@Vector(8, u32), things.*) != @as(@Vector(8, u32), @splat(nearest.NONE));
            const infinite: Eight = @splat(std.math.inf(f32));
            if (!@reduce(.Or, has_disk)) return infinite;
            const which: [8]u32 = @select(u32, has_disk, @as(@Vector(8, u32), things.*), @as(@Vector(8, u32), @splat(0)));
            const place = &self.area.leaves.items[block];
            const at = placesOf(place.leaf, origin, row);
            const disks = Disks.get(self.disks, &which);
            const measured = disks.measure(at);
            var bits: u8 = wanted & @as(u8, @bitCast(has_disk & (measured.side > disks.radius)));
            if (bits == 0) return @select(f32, has_disk, @sqrt(measured.distances), infinite);
            // The nearest points of these disks are on their edges.
            var found: [8]f32 = measured.distances;
            var edge: [3][8]f32 = undefined;
            for (&edge, disks.center, measured.along) |*to, c, v| to.* = c + v * disks.radius / greater(8, measured.side, @splat(1e-6));
            const places: [3][8]f32 = .{ at[0], at[1], at[2] };
            while (bits != 0) : (bits &= bits - 1) {
                const n = @ctz(bits);
                const others = self.disksAround(origin, place, .{ edge[0][n], edge[1][n], edge[2][n] }, which[n]);
                const nearer: [8]f32 = Disks.get(self.disks, &others).measure(.{ @splat(places[0][n]), @splat(places[1][n]), @splat(places[2][n]) }).distances;
                for (nearer) |distance| {
                    if (distance < found[n]) found[n] = distance;
                }
            }
            return @select(f32, has_disk, @sqrt(@as(Eight, found)), infinite);
        }

        /// The disks that the voxels around a point have, or `own` for those without.
        fn disksAround(self: Near, origin: [3]i32, place: *const Area.Place, point: [3]f32, own: u32) [8]u32 {
            var found: [8]u32 = @splat(own);
            // They count from the leaf. Most are in it or next to it.
            var low: [3]i32 = undefined;
            var is_close = true;
            for (&low, point, origin, place.leaf) |*to, v, first, leaf| {
                to.* = @as(i32, @intFromFloat(@floor(v))) + first - leaf;
                is_close = is_close and to.* >= -8 and to.* < 15;
            }
            for (&found, 0..) |*to, n| {
                const x, const y, const z = .{ low[0] + @as(i32, @intCast(n >> 2)), low[1] + @as(i32, @intCast(n >> 1 & 1)), low[2] + @as(i32, @intCast(n & 1)) };
                const block = if (is_close)
                    place.around[@intCast(((x >> 3) * 3 + (y >> 3)) * 3 + (z >> 3) + 13)]
                else
                    self.area.blockAt(picovdb.leafOrigin(.{ x + place.leaf[0], y + place.leaf[1], z + place.leaf[2] }));
                if (block >= Area.INSIDE) continue;
                const disk = nearest.thingsIn(self.area, block)[@intCast(((x & 7) * 8 + (y & 7)) * 8 + (z & 7))];
                if (disk != nearest.NONE) to.* = disk;
            }
            return found;
        }
    };

    /// Finds the voxel whose data one of the model gets, or null if there is none.
    /// It is the one nearest to where the voxel was before the surface moved, from
    /// a point of the surface near it and the way that it faces there.
    pub fn sourceOf(self: *const Grown, accessor: *picovdb.Accessor, ijk: [3]i32, surface: [2][3]f32, on: picovdb.Voxels) ?u32 {
        const at, const normal = surface;
        var point: [3]f64 = if (on == .surface) .{ at[0], at[1], at[2] } else pointOf(ijk, 0);
        for (&point, normal) |*v, part| v.* -= part * self.amount;
        // Near an edge it may face another way, so it can be that far off.
        return solids.nearestTo(accessor, point, @splat(1), on, @intFromFloat(@ceil(@abs(self.amount)) + 2));
    }
};
