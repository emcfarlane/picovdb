//! A round seam where a model and another solid are joined. It is an arc that
//! touches both surfaces: where they meet at a right angle, its radius is the
//! blend.
//!
//!   1. Take the leaves that are near to both surfaces.
//!   2. Work out how far their voxels are from each surface. A shape tells it, but
//!      a grid has distances only in its band. There each voxel finds the point of
//!      the surface that is nearest (ways.zig).
//!   3. Join the two distances to one that is zero on the arc (`rounded`).
//!   4. Only near its zero it is one too. Work out the others from there, for the
//!      leaves that the arc is in and those around them.
//!
//! All is as for a union. To cut a solid off is to join it with what is outside of
//! the model, and what is in both is outside of what is in neither.

const std = @import("std");
const Allocator = std.mem.Allocator;
const picovdb = @import("picovdb.zig");
const areas = @import("area.zig");
const bands = @import("band.zig");
const codecs = @import("codec.zig");
const regions = @import("regions.zig");
const solids = @import("solid.zig");
const ways = @import("ways.zig");
const Op = @import("model.zig").Op;
const Jobs = @import("jobs.zig").Jobs;
const Area = areas.Area;
const Block = areas.Block;
const Eight = areas.Eight;
const LowerMask = picovdb.LowerMask;
const NONE = picovdb.NONE;
const Placed = solids.Placed;
const Planes = codecs.Planes;
const Solid = solids.Solid;
const Surface = ways.Surface;
const Ways = ways.Ways;
const greater = picovdb.greater;
const lesser = picovdb.lesser;

/// The largest blend, in voxels. A region takes what is near to it from those
/// next to it, and they are 128 voxels wide.
pub const FURTHEST = 64;

/// Leaves that have their distances at once, about 7 KB for each, or 10 KB if both
/// solids are grids. There are more only if one region needs them. In the tests
/// there are always many rounds.
const MOST_LEAVES = if (@import("builtin").is_test) 64 else 16384;

/// The new distances are right up to this far from the surface.
const NEAR = 1;

/// Distances that aren't corrected can be too small by this much.
const MOST_LESS = 0.1;

/// How much nearer the other solid has to be for a voxel to get its data. Where both
/// surfaces are the same, the model keeps its own.
const NEARER = 0.1;

/// Of the leaves around one, those that share a side with it, and those that have
/// corners of its cells. The passes and the surface need no others.
const READ = [_]usize{ 4, 10, 12, 14, 16, 17, 22, 23, 25, 26 };

/// Stands for a voxel that the seam doesn't change, in `rest`.
const PLAIN = -1;

pub const Blend = struct {
    gpa: Allocator,
    jobs: Jobs,
    radius: f32,
    /// The end of the model's band.
    band: f32,
    /// -1 if what is outside of the model, or of the other solid, is what is joined.
    signs: [2]f32,
    /// -1 if the result is what is outside of that.
    sign: f32,
    /// The model as it is, and both solids.
    own: Placed,
    both: [2]Solid,
    lanes: []Lane,
    /// The regions that are near to both surfaces, and their leaves that are.
    regions: solids.Regions,
    close: []Close,
    /// The leaves of some regions, with those around them.
    area: Area,
    /// The distances that both solids know, and for those that don't know all of
    /// them the ways to the surface.
    known: [2]std.ArrayList(Block),
    ways: [2]std.ArrayList(Ways),
    parts: i16,
    /// If the arc could be in each leaf of the area, and later in those of the seam.
    has_arc: std.ArrayList(bool),
    /// The leaves with a new seam, and those around them. Those of the regions at
    /// hand are the first.
    seam: Area,
    count: usize,
    planes: std.ArrayList(Planes),
    steps: std.ArrayList([512]Step),
    /// Where the voxels of all seams get their data from. Those of the leaves that
    /// are there now are the last.
    seams: std.ArrayList(Seam),
    kept: std.ArrayList(Step),
    needs: Needs,

    /// The voxels that need data.
    pub const Needs = enum { nothing, surface, all };

    const Lane = struct {
        both: [2]solids.Lane,
        /// How far the leaves of a region are from both surfaces at least.
        least: [2][16 * 16 * 16]f32,
        failed: ?solids.Error,
    };

    const Close = struct { leaves: LowerMask, failed: ?solids.Error };

    /// It stays where it is, as it refers to itself.
    pub fn init(self: *Blend, gpa: Allocator, jobs: Jobs, file: *const picovdb.File, band: f32, what: Solid.What, op: Op, radius: f32, needs: Needs) solids.Error!void {
        self.* = .{
            .gpa = gpa,
            .jobs = jobs,
            .radius = radius,
            .band = band,
            .signs = .{ if (op == .@"union") 1 else -1, if (op == .intersect) -1 else 1 },
            .sign = if (op == .@"union") 1 else -1,
            .own = undefined,
            .both = undefined,
            .lanes = &.{},
            .regions = .empty,
            .close = &.{},
            .area = .{},
            .known = @splat(.empty),
            .ways = @splat(.empty),
            .parts = undefined,
            .has_arc = .empty,
            .seam = .{},
            .count = 0,
            .planes = .empty,
            .steps = .empty,
            .seams = .empty,
            .kept = .empty,
            .needs = needs,
        };
        self.parts = ways.partsFor(self.furthest());
        try self.own.init(gpa, jobs, file, &.{});
        errdefer self.own.deinit();
        // The passes for what they don't know are done here, so there is no margin.
        for (&self.both, [2]Solid.What{ .{ .grid = &self.own }, what }) |*solid, of| solid.* = .{ .what = of, .limit = radius + band, .has_surface = false, .margin = 0 };
        self.lanes = try gpa.alloc(Lane, jobs.count);
        for (self.lanes) |*lane| {
            for (&lane.both, &self.both) |*own, *solid| own.init(solid);
            lane.failed = null;
        }
    }

    pub fn deinit(self: *Blend) void {
        const gpa = self.gpa;
        for (self.lanes) |*lane| for (&lane.both) |*own| own.deinit(gpa);
        gpa.free(self.lanes);
        gpa.free(self.close);
        for (&self.known) |*known| known.deinit(gpa);
        for (&self.ways) |*all| all.deinit(gpa);
        inline for (.{ "regions", "area", "has_arc", "seam", "planes", "steps", "seams", "kept" }) |name| @field(self, name).deinit(gpa);
        self.own.deinit();
    }

    /// The most that both distances of a voxel add up to, if it matters. On the arc
    /// they add up to the radius at most, and to more in the band around it. On the
    /// way from there to a surface the sum doesn't grow. The points of the ways are a
    /// little off.
    fn furthest(self: *const Blend) f32 {
        return self.radius + self.band + 2;
    }

    /// Finds the leaves that are near to both surfaces.
    pub fn find(self: *Blend) solids.Error!void {
        try self.both[0].addRegions(self.gpa, &self.regions);
        var i: usize = 0;
        while (i < self.regions.count()) {
            if (self.both[1].reaches(self.regions.keys()[i])) i += 1 else self.regions.swapRemoveAt(i);
        }
        self.close = try self.gpa.alloc(Close, self.regions.count());
        self.jobs.each(self.close.len, 1, Find{ .blend = self });
        for (self.close) |*close| if (close.failed) |err| return err;
    }

    const Find = struct {
        blend: *Blend,

        pub fn run(self: Find, lane: usize, first: usize, end: usize) void {
            for (self.blend.regions.keys()[first..end], self.blend.close[first..end]) |region, *close| {
                close.* = .{ .leaves = .empty, .failed = null };
                self.make(&self.blend.lanes[lane], region, &close.leaves) catch |err| {
                    close.failed = err;
                };
            }
        }

        fn make(self: Find, lane: *Lane, region: [3]i32, leaves: *LowerMask) solids.Error!void {
            const blend = self.blend;
            for (&blend.both, &lane.both, &lane.least) |*solid, *own, *least| {
                try solid.findLeast(blend.gpa, own, region, least);
                if (std.mem.allEqual(f32, least, std.math.inf(f32))) return;
            }
            for (&lane.least[0], &lane.least[1], 0..) |a, b, slot| {
                if (a + b > blend.furthest()) continue;
                // No way from a voxel outside to the surface of the model goes through
                // it. One to the surface of the other solid does.
                if (blend.isExact(1) and blend.isDeep(&lane.both[0], picovdb.slotOrigin(region, @intCast(slot), 3, 4))) continue;
                leaves.set(slot);
            }
        }
    };

    /// If a leaf is a slot without values that is in the model, or outside of it if
    /// that is what is joined.
    fn isDeep(self: *const Blend, lane: *solids.Lane, leaf: [3]i32) bool {
        const accessor = &lane.leaves.accessor;
        const index = accessor.get(leaf);
        return accessor.leaf == picovdb.NONE and (index == 1) == (self.signs[0] > 0);
    }

    /// Works out the seams of some regions, from this one on. Returns the first one
    /// that is left.
    pub fn make(self: *Blend, first: usize) solids.Error!usize {
        const gpa = self.gpa;
        const area = &self.area;
        const seam = &self.seam;
        area.clearRetainingCapacity();
        seam.clearRetainingCapacity();
        const end = try self.addLeaves(first);
        const leaves = area.leaves.items.len;
        if (leaves == 0) return end;
        for (&self.known) |*known| try resize(Block, gpa, known, leaves);
        try self.each(leaves, Load{ .blend = self });
        for (0..2) |which| if (!self.isExact(which)) {
            try resize(Ways, gpa, &self.ways[which], leaves);
            self.jobs.each(leaves, Area.PART, Start{ .blend = self, .which = which });
            ways.passOn(self.jobs, area, self.ways[which].items, self.parts, Longest{ .blend = self, .which = which });
        };

        try self.findSeam(first, end);
        if (seam.leaves.items.len == 0) return end;
        inline for (.{ "values", "next", "rest" }) |name| try resize(Block, gpa, &@field(seam, name), seam.leaves.items.len);
        try self.has_arc.resize(gpa, seam.leaves.items.len);
        try self.each(seam.leaves.items.len, Join{ .blend = self });
        self.jobs.each(seam.leaves.items.len, Area.PART, Settle{ .blend = self });
        try bands.widen(gpa, self.jobs, seam, self.band, bands.Reach.of(self.band, 0.5 * NEAR).passes);
        if (self.needs != .nothing) try self.listSteps();
        return end;
    }

    /// Lists the leaves of some regions, as many as there is room for, and those
    /// around them that their ways go through. Returns the region after these.
    fn addLeaves(self: *Blend, first: usize) Allocator.Error!usize {
        const reach: i32 = @intFromFloat(@ceil(self.radius) + 8);
        var own = first;
        while (own < self.close.len) : (own += 1) {
            if (self.close[own].leaves.findFirstSet() == null) continue;
            const before = self.area.leaves.items.len;
            const region = self.regions.keys()[own];
            var near: picovdb.Walk = .init(.{ region[0] - 128, region[1] - 128, region[2] - 128 }, .{ region[0] + 128, region[1] + 128, region[2] + 128 }, null, 0, 128);
            while (near.next()) |next| {
                const index = self.regions.getIndex(next) orelse continue;
                var slots = self.close[index].leaves.iterator(.{});
                while (slots.next()) |slot| {
                    const leaf = picovdb.slotOrigin(next, @intCast(slot), 3, 4);
                    if (!Area.isIn(leaf, .{ region[0] - reach, region[1] - reach, region[2] - reach }, .{ region[0] + 127 + reach, region[1] + 127 + reach, region[2] + 127 + reach })) continue;
                    if (self.area.blockAt(leaf) == Area.NOTHING) try self.area.add(self.gpa, leaf, true);
                }
            }
            if (before == 0 or self.area.leaves.items.len <= MOST_LEAVES) continue;
            self.area.shrink(before);
            break;
        }
        return own;
    }

    /// Runs jobs that can fail. The error is the same however many there are.
    fn each(self: *Blend, things: usize, work: anytype) solids.Error!void {
        self.jobs.each(things, Area.PART, work);
        var failed: ?solids.Error = null;
        for (self.lanes) |*lane| {
            if (lane.failed) |err| if (failed == null or @intFromError(err) < @intFromError(failed.?)) {
                failed = err;
            };
            lane.failed = null;
        }
        if (failed) |err| return err;
    }

    /// Takes the distances that the solids know.
    const Load = struct {
        blend: *Blend,

        pub fn run(self: Load, lane: usize, first: usize, end: usize) void {
            const blend = self.blend;
            const own = &blend.lanes[lane];
            for (blend.area.leaves.items[first..end], first..) |*place, block| {
                blend.area.findAround(place, Deep{ .blend = blend, .lane = &own.both[0] });
                for (0..2) |which| blend.load(own, which, place.leaf, &blend.known[which].items[block]) catch |err| {
                    own.failed = err;
                };
            }
        }
    };

    /// Tells an area about the leaves that it doesn't have.
    const Deep = struct {
        blend: *const Blend,
        lane: *solids.Lane,

        pub fn isInside(self: Deep, ijk: [3]i32) bool {
            return self.blend.isDeep(self.lane, picovdb.leafOrigin(ijk));
        }
    };

    /// The distances of a leaf from one of the surfaces. Those that aren't known
    /// are as far as the solid goes.
    fn load(self: *const Blend, lane: *Lane, which: usize, leaf: [3]i32, values: *Block) solids.Error!void {
        try self.both[which].measure(&lane.both[which], leaf, values);
        if (self.signs[which] < 0) for (values) |*value| {
            value.* = -value.*;
        };
    }

    /// If all distances of a solid are known. Another shape than ours can tell some
    /// that are too near to zero.
    fn isExact(self: *const Blend, which: usize) bool {
        return switch (self.both[which].what) {
            .shape => |shape| for ([_]*const solids.Shape.Distances{ &solids.boxDistance, &solids.capsuleDistance, &solids.cylinderDistance }) |own| {
                if (shape.distances == own) break true;
            } else false,
            else => false,
        };
    }

    /// Lets the voxels near the surface find their points.
    const Start = struct {
        blend: *Blend,
        which: usize,

        pub fn run(self: Start, _: usize, first: usize, end: usize) void {
            const blend = self.blend;
            const known = blend.known[self.which].items;
            for (known[first..end], blend.ways[self.which].items[first..end], first..) |*values, *own, block| {
                own.init(values, blend.parts, Around{ .area = &blend.area, .values = known, .block = @intCast(block) });
            }
        }
    };

    const Around = struct {
        area: *const Area,
        values: []const Block,
        block: u32,

        pub fn widen(self: Around, wide: *Area.Wide) void {
            const inf = std.math.inf(f32);
            self.area.widen(self.values, self.block, &.{ @splat(inf), @splat(-inf) }, wide);
        }

        pub fn isInside(self: Around, ijk: [3]i32) bool {
            var n: i32 = 0;
            for (ijk) |v| n = n * 3 + (v >> 3) + 1;
            const near = self.area.leaves.items[self.block].around[@intCast(n)];
            return if (near < Area.INSIDE) self.values[near][picovdb.leafCoordToOffset(ijk)] < 0 else near == Area.INSIDE;
        }
    };

    /// How long the ways to a surface can be.
    const Longest = struct {
        blend: *const Blend,
        which: usize,

        pub fn furthest(self: Longest, block: usize, row: usize, is_inside: @Vector(8, bool)) Eight {
            const blend = self.blend;
            const most = splat(blend.furthest());
            if (self.which == 0 and !blend.isExact(1)) return most;
            const left = most - @abs(blend.farFrom(1 - self.which, block, row));
            // Inside of what is joined only the band matters. The ways to the surface of
            // the other solid go further in.
            return @select(f32, is_inside, lesser(8, left, splat(blend.band + 1)), left);
        }
    };

    /// How far a row of voxels is from one of the surfaces.
    fn farFrom(self: *const Blend, which: usize, block: usize, row: usize) Eight {
        if (self.isExact(which)) return self.known[which].items[block][row * 8 ..][0..8].*;
        return self.ways[which].items[block].distances(row, self.parts, self.both[which].limit);
    }

    /// Lists the leaves that the seam changes, and those around them.
    fn findSeam(self: *Blend, first: usize, end: usize) Allocator.Error!void {
        const area = &self.area;
        try self.has_arc.resize(self.gpa, area.leaves.items.len);
        self.jobs.each(area.leaves.items.len, Area.PART, Look{ .blend = self });
        for (area.leaves.items, 0..) |*place, block| {
            const index = self.regions.getIndex(area.regions.keys()[place.region]).?;
            if (index >= first and index < end and self.changes(@intCast(block))) try self.seam.add(self.gpa, place.leaf, true);
        }
        self.count = self.seam.leaves.items.len;
        for (0..self.count) |i| {
            const place = self.seam.leaves.items[i]; // a copy, as there may be more
            for (self.seam.around(&place), 0..) |near, n| {
                if (near != Area.NOTHING) continue;
                // The seam can go on in a region that isn't at hand.
                const leaf = Area.nextTo(place.leaf, n);
                const is_work = self.changes(area.blockAt(leaf));
                if (is_work or std.mem.findScalar(usize, &READ, n) != null) try self.seam.add(self.gpa, leaf, is_work);
            }
        }
    }

    /// If a leaf of the area gets other distances, or other surface voxels: the cells
    /// of its last ones end in the leaves next to it.
    fn changes(self: *const Blend, block: u32) bool {
        return block != Area.NOTHING and isNear(&self.area.leaves.items[block], self.has_arc.items);
    }

    /// If the arc could be in a leaf or in one next to it.
    fn isNear(place: *const Area.Place, has_arc: []const bool) bool {
        return for (place.around) |near| {
            if (near < Area.INSIDE and has_arc[near]) break true;
        } else false;
    }

    const Look = struct {
        blend: *Blend,

        pub fn run(self: Look, _: usize, first: usize, end: usize) void {
            const blend = self.blend;
            const radius = splat(blend.radius);
            for (blend.has_arc.items[first..end], first..) |*has_arc, block| {
                has_arc.* = for (0..64) |row| {
                    if (@reduce(.Or, isOnArc(blend.farFrom(0, block, row), blend.farFrom(1, block, row), radius, blend.band))) break true;
                } else false;
            }
        }
    };

    /// Joins the distances of both solids.
    const Join = struct {
        blend: *Blend,

        pub fn run(self: Join, lane: usize, first: usize, end: usize) void {
            const blend = self.blend;
            const seam = &blend.seam;
            for (seam.leaves.items[first..end], blend.has_arc.items[first..end], first..) |*place, *has_arc, block| {
                // A leaf that stays as it is has the distances of a plain union.
                const own = blend.area.blockAt(place.leaf);
                var known: [2]Block = undefined;
                for (&known, 0..) |*to, which| {
                    if (own != Area.NOTHING) to.* = blend.known[which].items[own] else blend.load(&blend.lanes[lane], which, place.leaf, to) catch |err| {
                        blend.lanes[lane].failed = err;
                        return;
                    };
                }
                const band = splat(blend.band);
                for (0..64) |row| {
                    const value = lesser(8, known[0][row * 8 ..][0..8].*, known[1][row * 8 ..][0..8].*);
                    seam.next.items[block][row * 8 ..][0..8].* = greater(8, lesser(8, value, band), -band);
                }
                has_arc.* = false;
                if (!place.is_work) continue;
                seam.findAround(place, Nowhere{});
                has_arc.* = self.join(block, own);
            }
        }

        /// Returns if the arc is in the leaf.
        fn join(self: Join, block: usize, own: u32) bool {
            const blend = self.blend;
            const radius = splat(blend.radius);
            const band = splat(blend.band);
            var both: [2]Voxels = undefined;
            for (&both, 0..) |*voxels, which| voxels.init(blend, which, own);
            var has_arc = false;
            for (0..64) |row| {
                var far: [2]Eight = .{ blend.farFrom(0, own, row), blend.farFrom(1, own, row) };
                var value = rounded(far[0], far[1], blend.radius);
                // Only next to the new surface it matters where exactly it is.
                const is_next = @abs(value) < splat(2 * NEAR);
                var steepness = splat(1);
                if (@reduce(.Or, is_next)) {
                    var slopes: [2][3]Eight = undefined;
                    for (&far, &slopes, &both) |*to, *slope, *voxels| to.*, slope.* = voxels.correct(row, to.*, is_next);
                    value = rounded(far[0], far[1], blend.radius);
                    // How steep it is, by the angle between both slopes.
                    var along = splat(0);
                    for (slopes[0], slopes[1]) |x, y| along += x * y;
                    const p = greater(8, radius - far[0], splat(0));
                    const q = greater(8, radius - far[1], splat(0));
                    const sum = greater(8, p * p + q * q, splat(1e-6));
                    steepness = @sqrt(greater(8, splat(1) + splat(2) * along * p * q / sum, splat(0.01)));
                }
                const sure = @select(f32, is_next, radius, radius - splat(MOST_LESS));
                has_arc = has_arc or @reduce(.Or, isOnArc(far[0], far[1], sure, blend.band));
                // Where it is as far as this from one of them, only the other one counts.
                const is_plain = greater(8, far[0], far[1]) >= radius;
                const distance = value / steepness;
                const is_known = is_next & (@abs(distance) <= splat(NEAR));
                const other = @select(f32, is_known, distance, @select(f32, value < splat(0), -band, band));
                const kind = @select(f32, is_plain, splat(PLAIN), @select(f32, is_known, splat(1), splat(0)));
                const plain: Eight = blend.seam.next.items[block][row * 8 ..][0..8].*;
                blend.seam.values.items[block][row * 8 ..][0..8].* = @select(f32, is_plain, plain, other);
                blend.seam.rest.items[block][row * 8 ..][0..8].* = kind;
            }
            return has_arc;
        }
    };

    /// The voxels of a leaf, and one of the surfaces.
    const Voxels = struct {
        blend: *const Blend,
        which: usize,
        block: u32,
        /// The distances of a solid that knows them all.
        wide: Area.Wide,
        surface: Surface,

        fn init(self: *Voxels, blend: *const Blend, which: usize, block: u32) void {
            const limit = blend.both[which].limit;
            const known = blend.known[which].items;
            self.* = .{ .blend = blend, .which = which, .block = block, .wide = undefined, .surface = .{ .area = &blend.area, .values = known, .limit = limit } };
            // A leaf that isn't there is far from a shape.
            if (blend.isExact(which)) blend.area.widen(known, block, &.{ @splat(limit), @splat(limit) }, &self.wide);
        }

        /// How far some voxels of a row are, and the slopes there. The ways tell about
        /// how far that is.
        fn correct(self: *const Voxels, row: usize, about: Eight, which: @Vector(8, bool)) struct { Eight, [3]Eight } {
            if (self.blend.isExact(self.which)) return .{ about, slopesOf(&Area.neighbors(&self.wide, Area.rowOf(row))) };
            const own = &self.blend.ways[self.which].items[self.block];
            const leaf = self.blend.area.leaves.items[self.block].leaf;
            var distances: [8]f32 = about;
            var slopes: [3][8]f32 = @splat(@splat(0));
            for (@as([8]bool, which), 0..) |is_one, z| {
                if (!is_one) continue;
                const n = row * 8 + z;
                const way = own.wayOf(n, self.blend.parts) orelse continue;
                const far = self.surface.from(picovdb.slotOrigin(leaf, @intCast(n), 0, 3), way, distances[z] < 0);
                distances[z] = far.distance;
                for (&slopes, far.slope) |*to, along| to[z] = along;
            }
            return .{ distances, .{ slopes[0], slopes[1], slopes[2] } };
        }

        /// The ways of a row to the surface. A voxel without one stays where it is.
        fn waysFrom(self: *const Voxels, row: usize) [3]Eight {
            var all: [3]Eight = undefined;
            if (self.blend.isExact(self.which)) {
                const at = Area.rowOf(row);
                const value: Eight = self.wide[at..][0..8].*;
                for (&all, slopesOf(&Area.neighbors(&self.wide, at))) |*to, slope| to.* = -value * slope;
                return all;
            }
            var each_way: [3][8]f32 = @splat(@splat(0));
            for (0..8) |z| {
                const way = self.blend.ways[self.which].items[self.block].wayOf(row * 8 + z, self.blend.parts) orelse continue;
                for (&each_way, way) |*to, along| to[z] = along;
            }
            return .{ each_way[0], each_way[1], each_way[2] };
        }
    };

    /// Now that the distances are right, some leaves turn out to have no arc near
    /// them. They stay as they are.
    const Settle = struct {
        blend: *Blend,

        pub fn run(self: Settle, _: usize, first: usize, end: usize) void {
            const seam = &self.blend.seam;
            for (seam.leaves.items[first..end], first..) |*place, block| {
                place.is_work = place.is_work and isNear(place, self.blend.has_arc.items);
                if (place.is_work) continue;
                seam.values.items[block] = seam.next.items[block];
            }
        }
    };

    const Nowhere = struct {
        pub fn isInside(_: Nowhere, _: [3]i32) bool {
            return false;
        }
    };

    /// The leaves of a region that the seam changes.
    pub fn leavesIn(self: *const Blend, region: [3]i32) LowerMask {
        var leaves: LowerMask = .empty;
        const index = self.seam.regions.getIndex(region) orelse return leaves;
        for (self.seam.blocks.items[index], 0..) |block, slot| {
            if (block != Area.NOTHING and self.seam.leaves.items[block].is_work) leaves.set(slot);
        }
        return leaves;
    }

    /// Gives the voxels of one of those leaves their new distances, if they have any.
    pub fn apply(self: *const Blend, leaf: [3]i32, values: *Block) void {
        const block = self.seam.blockAt(leaf);
        for (values, &self.seam.values.items[block], &self.seam.rest.items[block]) |*value, new, rest| {
            if (rest != PLAIN) value.* = self.sign * new;
        }
    }

    /// The number of the seam in one of those leaves.
    pub fn numberOf(self: *const Blend, leaf: [3]i32) u32 {
        if (self.needs == .nothing) return NONE;
        return @intCast(self.seams.items.len - self.planes.items.len + self.seam.blockAt(leaf));
    }

    pub fn seamAt(self: *const Blend, number: u32) Seam {
        var seam = self.seams.items[number];
        seam.steps = self.kept.items[seam.first..];
        return seam;
    }

    /// Finds the voxels of the model that others on the seam have their data from.
    pub fn findSources(self: *const Blend, seam: *const Seam, from: *[512]u32, now: *const [8]u64, origin: [3]i32, on: picovdb.Voxels) void {
        var accessor: picovdb.Accessor = .init(self.own.file, self.own.grid);
        var count: usize = 0;
        for (now, seam.others, 0..) |plane, others, x| {
            var bits = plane;
            while (bits != 0) : (bits &= bits - 1) {
                const source = &from[count];
                count += 1;
                if (source.* != NONE or others & bits & -%bits != 0) continue;
                source.* = self.own.sourceOf(&accessor, seam.foot(picovdb.slotOrigin(origin, @intCast(x * 64 + @ctz(bits)), 0, 3)), on) orelse NONE;
            }
        }
    }

    /// Finds which surface is nearer to the voxels on the seam, and the way there.
    fn listSteps(self: *Blend) Allocator.Error!void {
        const gpa = self.gpa;
        const seam = &self.seam;
        try self.planes.resize(gpa, seam.leaves.items.len);
        for (self.planes.items, seam.values.items) |*planes, *values| planes.* = .of(values);
        const count = self.count;
        try resize([512]Step, gpa, &self.steps, count);
        const first = self.seams.items.len;
        try self.seams.resize(gpa, first + count);
        self.jobs.each(count, Area.PART, Steps{ .blend = self, .seams = self.seams.items[first..] });
        self.planes.shrinkRetainingCapacity(count);
        for (self.seams.items[first..], self.steps.items) |*own, *steps| {
            own.first = @intCast(self.kept.items.len);
            for (own.voxels, 0..) |plane, x| {
                try self.kept.ensureUnusedCapacity(gpa, 64);
                var bits = plane;
                while (bits != 0) : (bits &= bits - 1) self.kept.appendAssumeCapacity(steps[x * 64 + @ctz(bits)]);
            }
        }
    }

    const Steps = struct {
        blend: *Blend,
        seams: []Seam,

        pub fn run(self: Steps, _: usize, first: usize, end: usize) void {
            const blend = self.blend;
            for (self.seams[first..end], blend.steps.items[first..end], first..) |*seam, *steps, block| {
                seam.* = .{ .voxels = if (blend.needs == .all) @splat(~@as(u64, 0)) else regions.surfaceOf(&blend.seam, blend.planes.items, @intCast(block)), .others = @splat(0), .first = undefined };
                const own = blend.area.blockAt(blend.seam.leaves.items[block].leaf);
                var both: [2]Voxels = undefined;
                for (&both, 0..) |*voxels, which| voxels.init(blend, which, own);
                for (0..64) |row| {
                    const bits: u8 = @truncate(seam.voxels[row / 8] >> @intCast(row % 8 * 8));
                    if (bits == 0) continue;
                    var far: [2]Eight = .{ blend.farFrom(0, own, row), blend.farFrom(1, own, row) };
                    const is_close = @abs(@abs(far[0]) - @abs(far[1])) < splat(1);
                    for (&far, &both) |*to, *voxels| to.*, _ = voxels.correct(row, to.*, is_close & @as(@Vector(8, bool), @bitCast(bits)));
                    const is_other = @abs(far[1]) + splat(NEARER) < @abs(far[0]);
                    seam.others[row / 8] |= @as(u64, @as(u8, @bitCast(is_other))) << @intCast(row % 8 * 8);
                    const down: [2][3]Eight = .{ both[0].waysFrom(row), both[1].waysFrom(row) };
                    var away: [3][8]i32 = undefined;
                    for (&away, down[0], down[1]) |*to, a, b| to.* = @as(@Vector(8, i32), @intFromFloat(@round(@select(f32, is_other, b, a))));
                    for (steps[row * 8 ..][0..8], 0..) |*step, z| step.* = .{ .x = @intCast(away[0][z]), .y = @intCast(away[1][z]), .z = @intCast(away[2][z]) };
                }
            }
        }
    };
};

/// The way from a voxel to the nearest one on a surface.
const Step = packed struct(u32) { x: i10, y: i10, z: i10, _: u2 = 0 };

/// Where the voxels of a leaf on a round seam get their data from: the surface
/// that is nearer.
pub const Seam = struct {
    /// Those that have a step, and those that are nearer to the other solid.
    voxels: [8]u64,
    others: [8]u64,
    /// The first step among those of all seams, and all from there on.
    first: u32,
    steps: []const Step = &.{},

    /// The voxel on the surface, or the same one if it has no step.
    pub fn foot(self: *const Seam, ijk: [3]i32) [3]i32 {
        const n = picovdb.leafCoordToOffset(ijk);
        const bit = @as(u64, 1) << @intCast(n % 64);
        if (self.voxels[n / 64] & bit == 0) return ijk;
        var index: usize = @popCount(self.voxels[n / 64] & (bit - 1));
        for (self.voxels[0 .. n / 64]) |plane| index += @popCount(plane);
        const step = self.steps[index];
        return .{ ijk[0] + step.x, ijk[1] + step.y, ijk[2] + step.z };
    }
};

/// Joins two distances. An arc touches both surfaces, and has its middle as far as
/// the radius from each. That is as far as the distances have to be known. Other
/// smooth minimums need more for a seam of the same size.
pub fn rounded(a: Eight, b: Eight, radius: f32) Eight {
    const zero = splat(0);
    const p = greater(8, splat(radius) - a, zero);
    const q = greater(8, splat(radius) - b, zero);
    return greater(8, splat(radius), lesser(8, a, b)) - @sqrt(p * p + q * q);
}

/// If the arc can be near to a voxel. It is only where the surfaces are nearer to
/// each other than its radius, also if one solid is all in the other.
fn isOnArc(a: Eight, b: Eight, radius: Eight, band: f32) @Vector(8, bool) {
    return (@abs(a) + @abs(b) < radius) & (lesser(8, a, b) > splat(-band));
}

/// The slope of distances on each axis, with a length of 1.
fn slopesOf(near: *const [3][2]Eight) [3]Eight {
    var slope: [3]Eight = undefined;
    var length = splat(1e-12);
    for (&slope, near) |*to, pair| {
        to.* = pair[1] - pair[0];
        length += to.* * to.*;
    }
    for (&slope) |*to| to.* /= @sqrt(length);
    return slope;
}

/// Makes room for so many, with no more than that, as they are large. What was there
/// is lost.
fn resize(comptime T: type, gpa: Allocator, list: *std.ArrayList(T), count: usize) Allocator.Error!void {
    list.clearRetainingCapacity();
    if (list.capacity < count) {
        list.clearAndFree(gpa);
        try list.ensureTotalCapacityPrecise(gpa, count);
    }
    list.items.len = count;
}

inline fn splat(v: f32) Eight {
    return @splat(v);
}
