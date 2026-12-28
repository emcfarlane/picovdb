//! Joins a model and another solid with a round seam. In cross section the seam is an arc
//! that touches both surfaces. Where they meet at a right angle, its radius is the blend.
//!
//!   1. `Blend.find` lists the leaves that are near both surfaces.
//!   2. `Blend.make` works out how far their voxels are from each surface. The library's
//!      own shapes know all their distances. For a grid or a caller's shape, each voxel
//!      looks for the nearest place on the surface instead (ways.zig).
//!   3. `rounded` joins the two distances to one value that is zero on the arc.
//!   4. That value is a distance only near its zero, so `bands.widen` works out the
//!      distances further away.
//!
//! Every edit is worked out as a union. A subtraction is the outside of the union of the
//! other solid and the outside of the model. An intersection is the outside of the union
//! of both outsides. The joined side of a solid is the one that goes into the union, and
//! the distances in this file are negative there.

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

/// The largest blend, in voxels. Above 120, `addLeaves` would miss leaves. It needs those
/// up to 8 voxels further away than the blend, but looks no further than the next
/// regions, which are 128 voxels wide.
pub const FURTHEST = 64;

/// The most leaves that one call of `make` puts in `area`, which limits its memory. A
/// leaf takes about 7 KB, or 10 KB if the other solid doesn't know all its distances
/// either. A region that needs more leaves gets a call of its own. The limit is low in
/// the tests, so that they need many calls.
const MOST_LEAVES = if (@import("builtin").is_test) 64 else 16384;

/// How far from the new surface, in voxels, the joined values give the distances.
/// `bands.widen` works out those further away.
const NEAR = 1;

/// How much too small the sum of the two distances of a voxel can be, in voxels, where
/// `Voxels.correct` hasn't corrected them. `Join.join` allows for this, so that it
/// doesn't find an arc where there is none.
const MOST_LESS = 0.1;

/// How much nearer the surface of the other solid has to be, in voxels, for a voxel to
/// get the data of that solid. So the model keeps its own data where both surfaces are
/// the same.
const NEARER = 0.1;

/// The leaves around a leaf that its work reads, as indices into `Area.Place.around`.
/// `bands.widen` reads the six that share a side with it. The search for its surface
/// voxels reads those that hold corners of its cells.
const READ = [_]usize{ 4, 10, 12, 14, 16, 17, 22, 23, 25, 26 };

/// Marks a voxel in `Area.rest` that the seam doesn't change. As it isn't 0,
/// `bands.widen` keeps the value of the voxel.
const PLAIN = -1;

/// The round seam of one edit, and the work that makes it.
///
/// Call `init` and `find` once. Then call `make` until all `regions` are done, as each
/// call does only some of them. `leavesIn`, `apply`, and `numberOf` are for the regions
/// of the last call. `seamAt` and `findSources` are for the seams of all calls so far.
pub const Blend = struct {
    gpa: Allocator,
    jobs: Jobs,
    /// The blend, in voxels.
    radius: f32,
    /// The end of the model's band, in voxels.
    band: f32,
    /// -1 for a solid whose outside is joined, else 1. Here and below, the model is at
    /// index 0 and the other solid at index 1.
    signs: [2]f32,
    /// -1 if the result is the outside of the union, else 1.
    sign: f32,
    /// The model before the edit, which `both[0]` points to.
    own: Placed,
    /// The model and the other solid.
    both: [2]Solid,
    /// One for each job that runs at the same time.
    lanes: []Lane,
    /// The regions that both solids reach.
    regions: solids.Regions,
    /// For each of `regions`, its leaves that are near both surfaces.
    near: []Near,
    /// The leaves that `make` works on, and those around them that their ways go through.
    area: Area,
    /// The distances that each solid knows, for the leaves of `area`.
    known: [2]std.ArrayList(Block),
    /// The ways to the surface of each solid that doesn't know all its distances.
    ways: [2]std.ArrayList(Ways),
    /// How many parts a voxel is divided into in `ways`.
    parts: i16,
    /// True for a leaf that the arc may be in. The entries are for the leaves of `area`
    /// at first, and for those of `seam` after `findSeam`.
    has_arc: std.ArrayList(bool),
    /// The leaves that the seam changes, and those around them.
    seam: Area,
    /// How many leaves the seam changes in the regions that `make` works on. They come
    /// first in `seam`.
    changed_count: usize,
    /// Which voxels are inside the union, for each leaf of `seam`. `listSteps` fills
    /// this, and at its end keeps only the entries of the first `changed_count` leaves.
    /// `numberOf` relies on that.
    planes: std.ArrayList(Planes),
    /// The steps of the first `changed_count` leaves of `seam`, before `kept` gets those
    /// it needs.
    steps: std.ArrayList([512]Step),
    /// An entry for each leaf that the seam changed in any call of `make` so far, with
    /// those of the last call at the end. Empty if no voxel needs data.
    seams: std.ArrayList(Seam),
    /// The steps of all `seams`.
    kept: std.ArrayList(Step),
    needs: Needs,

    /// Which voxels need data (paint and channels): none, those with the surface in their
    /// cells, or all.
    pub const Needs = enum { nothing, surface, all };

    /// The memory of one job at a time.
    const Lane = struct {
        both: [2]solids.Lane,
        /// For each solid, a lower bound for how far each leaf of a region is from its
        /// surface, in voxels.
        least: [2][16 * 16 * 16]f32,
        /// The error of a job that failed, for `each`.
        failed: ?solids.Error,
    };

    /// The leaves of a region that are near both surfaces, or the error from finding
    /// them.
    const Near = struct { leaves: LowerMask, failed: ?solids.Error };

    /// Prepares to join the model in `file` with `what`. `band` is the end of the model's
    /// band and `radius` is the blend, both in voxels.
    ///
    /// `self` must not move after this, as it refers to itself. It also refers to `file`
    /// and to the solid in `what`.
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
            .near = &.{},
            .area = .{},
            .known = @splat(.empty),
            .ways = @splat(.empty),
            .parts = undefined,
            .has_arc = .empty,
            .seam = .{},
            .changed_count = 0,
            .planes = .empty,
            .steps = .empty,
            .seams = .empty,
            .kept = .empty,
            .needs = needs,
        };
        self.parts = ways.partsFor(self.furthest());
        try self.own.init(gpa, jobs, file, &.{});
        errdefer self.own.deinit();
        // `make` works out the distances that the solids don't know, so no margin is
        // needed.
        for (&self.both, [2]Solid.What{ .{ .grid = &self.own }, what }) |*solid, of| solid.* = .{ .what = of, .limit = radius + band, .has_surface = false, .margin = 0 };
        self.lanes = try gpa.alloc(Lane, jobs.count);
        for (self.lanes) |*lane| {
            for (&lane.both, &self.both) |*own, *solid| own.init(solid);
            lane.failed = null;
        }
    }

    /// Frees all memory of the blend.
    pub fn deinit(self: *Blend) void {
        const gpa = self.gpa;
        for (self.lanes) |*lane| for (&lane.both) |*own| own.deinit(gpa);
        gpa.free(self.lanes);
        gpa.free(self.near);
        for (&self.known) |*known| known.deinit(gpa);
        for (&self.ways) |*all| all.deinit(gpa);
        inline for (.{ "regions", "area", "has_arc", "seam", "planes", "steps", "seams", "kept" }) |name| @field(self, name).deinit(gpa);
        self.own.deinit();
    }

    /// Returns the largest sum of its two distances that a voxel can have and still
    /// matter, in voxels. The sum is at most the radius on the arc, and more in the band
    /// around the arc. It doesn't grow along the way from a voxel to a surface, so the
    /// voxels that pass that way on are within this limit too. The 2 is there because
    /// ways can be a little off.
    fn furthest(self: *const Blend) f32 {
        return self.radius + self.band + 2;
    }

    /// Finds the regions that both solids reach, and their leaves that are near both
    /// surfaces.
    pub fn find(self: *Blend) solids.Error!void {
        try self.both[0].addRegions(self.gpa, &self.regions);
        var i: usize = 0;
        while (i < self.regions.count()) {
            if (self.both[1].reaches(self.regions.keys()[i])) i += 1 else self.regions.swapRemoveAt(i);
        }
        self.near = try self.gpa.alloc(Near, self.regions.count());
        self.jobs.each(self.near.len, 1, Find{ .blend = self });
        for (self.near) |*near| if (near.failed) |err| return err;
    }

    /// A job that finds the leaves of some regions that are near both surfaces.
    const Find = struct {
        blend: *Blend,

        pub fn run(self: Find, lane: usize, first: usize, end: usize) void {
            for (self.blend.regions.keys()[first..end], self.blend.near[first..end]) |region, *near| {
                near.* = .{ .leaves = .empty, .failed = null };
                self.make(&self.blend.lanes[lane], region, &near.leaves) catch |err| {
                    near.failed = err;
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
                // A leaf deep on the joined side of the model gets no seam. No way to the
                // surface of the model goes through it from the other side. A way to the
                // surface of the other solid can, but a solid that knows all its
                // distances needs no ways.
                if (blend.isExact(1) and blend.isDeep(&lane.both[0], picovdb.slotOrigin(region, @intCast(slot), 3, 4))) continue;
                leaves.set(slot);
            }
        }
    };

    /// Returns true if a leaf has no values and is all on the joined side of the model.
    fn isDeep(self: *const Blend, lane: *solids.Lane, leaf: [3]i32) bool {
        const accessor = &lane.leaves.accessor;
        const index = accessor.get(leaf);
        return accessor.leaf == picovdb.NONE and (index == 1) == (self.signs[0] > 0);
    }

    /// Works out the seam in some of the `regions`, from index `first` on. Returns the
    /// index of the first region that is left, which is the count of `regions` once all
    /// are done.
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
        // `Join.join` compares only an estimate of the distance with `NEAR`. A voxel that
        // is a little nearer than `NEAR` can end up without a distance, so count the
        // passes from half of it.
        try bands.widen(gpa, self.jobs, seam, self.band, bands.Reach.of(self.band, 0.5 * NEAR).passes);
        if (self.needs != .nothing) try self.listSteps();
        return end;
    }

    /// Adds the leaves of as many regions to `area` as `MOST_LEAVES` allows, from index
    /// `first` on, and those around them that their ways can go through. Returns the
    /// index of the first region that is left.
    fn addLeaves(self: *Blend, first: usize) Allocator.Error!usize {
        const reach: i32 = @intFromFloat(@ceil(self.radius) + 8);
        var own = first;
        while (own < self.near.len) : (own += 1) {
            if (self.near[own].leaves.findFirstSet() == null) continue;
            const before = self.area.leaves.items.len;
            const region = self.regions.keys()[own];
            var near: picovdb.Walk = .init(.{ region[0] - 128, region[1] - 128, region[2] - 128 }, .{ region[0] + 128, region[1] + 128, region[2] + 128 }, null, 0, 128);
            while (near.next()) |next| {
                const index = self.regions.getIndex(next) orelse continue;
                var slots = self.near[index].leaves.iterator(.{});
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

    /// Runs jobs that put their error in their lane if they fail. If lanes have different
    /// errors, this returns the error with the lowest `@intFromError`, so the order of
    /// the lanes makes no difference.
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

    /// A job that finds what is around some leaves of `area`, and reads the distances
    /// that the solids know there.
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

    /// The side of the model that a leaf missing from `area` is on, for
    /// `Area.findAround`.
    const Deep = struct {
        blend: *const Blend,
        lane: *solids.Lane,

        pub fn isInside(self: Deep, ijk: [3]i32) bool {
            return self.blend.isDeep(self.lane, picovdb.leafOrigin(ijk));
        }
    };

    /// Reads how far the voxels of a leaf are from one of the surfaces, negative on the
    /// joined side. Distances that the solid doesn't know are at least as far from zero
    /// as its limit.
    fn load(self: *const Blend, lane: *Lane, which: usize, leaf: [3]i32, values: *Block) solids.Error!void {
        try self.both[which].measure(&lane.both[which], leaf, values);
        if (self.signs[which] < 0) for (values) |*value| {
            value.* = -value.*;
        };
    }

    /// Returns true if a solid knows all its distances. Only the library's own shapes do.
    /// A grid knows those in its band, and a caller's shape can give some that are too
    /// near to zero.
    fn isExact(self: *const Blend, which: usize) bool {
        return switch (self.both[which].what) {
            .shape => |shape| for ([_]*const solids.Shape.Distances{ &solids.boxDistance, &solids.capsuleDistance, &solids.cylinderDistance }) |own| {
                if (shape.distances == own) break true;
            } else false,
            else => false,
        };
    }

    /// A job that gives the voxels near a surface their ways to it.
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

    /// The distances of a leaf and of those around it, for `Ways.init`.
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

    /// How long the ways to a surface can get, for `ways.passOn`.
    const Longest = struct {
        blend: *const Blend,
        which: usize,

        pub fn furthest(self: Longest, block: usize, row: usize, is_inside: @Vector(8, bool)) Eight {
            const blend = self.blend;
            const most = splat(blend.furthest());
            // The ways to the other surface come next. They can go deep into the joined
            // side of the model, and how long they can get depends on the distances found
            // here. So the limit is the same on both sides.
            if (self.which == 0 and !blend.isExact(1)) return most;
            const left = most - @abs(blend.farFrom(1 - self.which, block, row));
            // On the joined side of a solid, only voxels in the band need a way to its
            // surface.
            return @select(f32, is_inside, lesser(8, left, splat(blend.band + 1)), left);
        }
    };

    /// Returns how far a row of voxels is from one of the surfaces, negative on the
    /// joined side.
    fn farFrom(self: *const Blend, which: usize, block: usize, row: usize) Eight {
        if (self.isExact(which)) return self.known[which].items[block][row * 8 ..][0..8].*;
        return self.ways[which].items[block].distances(row, self.parts, self.both[which].limit);
    }

    /// Adds the leaves that the seam changes to `seam`, and then those around them.
    fn findSeam(self: *Blend, first: usize, end: usize) Allocator.Error!void {
        const area = &self.area;
        try self.has_arc.resize(self.gpa, area.leaves.items.len);
        self.jobs.each(area.leaves.items.len, Area.PART, FindArc{ .blend = self });
        for (area.leaves.items, 0..) |*place, block| {
            const index = self.regions.getIndex(area.regions.keys()[place.region]).?;
            if (index >= first and index < end and self.changes(@intCast(block))) try self.seam.add(self.gpa, place.leaf, true);
        }
        self.changed_count = self.seam.leaves.items.len;
        for (0..self.changed_count) |i| {
            const place = self.seam.leaves.items[i]; // a copy, as `add` can move the list
            for (self.seam.around(&place), 0..) |near, n| {
                if (near != Area.NOTHING) continue;
                // The seam can go on into a region that this call of `make` doesn't work
                // on.
                const leaf = Area.nextTo(place.leaf, n);
                const is_work = self.changes(area.blockAt(leaf));
                if (is_work or std.mem.findScalar(usize, &READ, n) != null) try self.seam.add(self.gpa, leaf, is_work);
            }
        }
    }

    /// Returns true if the seam may change the distances or the surface voxels of a leaf
    /// of `area`. An arc in the next leaf is enough, as the cells of a leaf's last voxels
    /// end there.
    fn changes(self: *const Blend, block: u32) bool {
        return block != Area.NOTHING and isNear(&self.area.leaves.items[block], self.has_arc.items);
    }

    /// Returns true if the arc may be in a leaf or in one next to it.
    fn isNear(place: *const Area.Place, has_arc: []const bool) bool {
        return for (place.around) |near| {
            if (near < Area.INSIDE and has_arc[near]) break true;
        } else false;
    }

    /// A job that finds the leaves of `area` that the arc may be in.
    const FindArc = struct {
        blend: *Blend,

        pub fn run(self: FindArc, _: usize, first: usize, end: usize) void {
            const blend = self.blend;
            const radius = splat(blend.radius);
            for (blend.has_arc.items[first..end], first..) |*has_arc, block| {
                has_arc.* = for (0..64) |row| {
                    if (@reduce(.Or, isOnArc(blend.farFrom(0, block, row), blend.farFrom(1, block, row), radius, blend.band))) break true;
                } else false;
            }
        }
    };

    /// A job that joins the distances of both solids, for some leaves of `seam`.
    const Join = struct {
        blend: *Blend,

        pub fn run(self: Join, lane: usize, first: usize, end: usize) void {
            const blend = self.blend;
            const seam = &blend.seam;
            for (seam.leaves.items[first..end], blend.has_arc.items[first..end], first..) |*place, *has_arc, block| {
                // First work out the distances of a plain union. A leaf that the seam
                // doesn't change keeps them.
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
                seam.findAround(place, AllOutside{});
                has_arc.* = self.join(block, own);
            }
        }

        /// Joins the distances of a leaf with a round seam. Returns true if the arc may
        /// be in the leaf.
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
                // Only the voxels next to the new surface need corrected distances.
                const is_next = @abs(value) < splat(2 * NEAR);
                var steepness = splat(1);
                if (@reduce(.Or, is_next)) {
                    var slopes: [2][3]Eight = undefined;
                    for (&far, &slopes, &both) |*to, *slope, *voxels| to.*, slope.* = voxels.correct(row, to.*, is_next);
                    value = rounded(far[0], far[1], blend.radius);
                    // How steep the joined value is, which depends on the angle between
                    // the two slopes.
                    var along = splat(0);
                    for (slopes[0], slopes[1]) |x, y| along += x * y;
                    const p = greater(8, radius - far[0], splat(0));
                    const q = greater(8, radius - far[1], splat(0));
                    const sum = greater(8, p * p + q * q, splat(1e-6));
                    steepness = @sqrt(greater(8, splat(1) + splat(2) * along * p * q / sum, splat(0.01)));
                }
                const sure = @select(f32, is_next, radius, radius - splat(MOST_LESS));
                has_arc = has_arc or @reduce(.Or, isOnArc(far[0], far[1], sure, blend.band));
                // There is no arc this far from one of the surfaces, so the plain union
                // stays.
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

    /// The corrected distances of the voxels of a leaf from one of the surfaces, their
    /// slopes, and their ways.
    const Voxels = struct {
        blend: *const Blend,
        which: usize,
        block: u32,
        /// The distances with a border of one voxel. Undefined if the solid doesn't know
        /// all its distances.
        wide: Area.Wide,
        surface: Surface,

        fn init(self: *Voxels, blend: *const Blend, which: usize, block: u32) void {
            const limit = blend.both[which].limit;
            const known = blend.known[which].items;
            self.* = .{ .blend = blend, .which = which, .block = block, .wide = undefined, .surface = .{ .area = &blend.area, .values = known, .limit = limit } };
            // Where `area` has no leaf, `around` tells the side of the model and not that
            // of the shape. So give both sides the same distance. The slopes next to such
            // a leaf are wrong, but they don't matter, as the arc isn't near.
            if (blend.isExact(which)) blend.area.widen(known, block, &.{ @splat(limit), @splat(limit) }, &self.wide);
        }

        /// Returns the corrected distances of a row of voxels, and their slopes. `about`
        /// has the distances from `farFrom`. If those come from ways, this corrects only
        /// the voxels in `wanted`, and the others have a slope of 0.
        fn correct(self: *const Voxels, row: usize, about: Eight, wanted: @Vector(8, bool)) struct { Eight, [3]Eight } {
            if (self.blend.isExact(self.which)) return .{ about, slopesOf(&Area.neighbors(&self.wide, Area.rowOf(row))) };
            const own = &self.blend.ways[self.which].items[self.block];
            const leaf = self.blend.area.leaves.items[self.block].leaf;
            var distances: [8]f32 = about;
            var slopes: [3][8]f32 = @splat(@splat(0));
            for (@as([8]bool, wanted), 0..) |is_one, z| {
                if (!is_one) continue;
                const n = row * 8 + z;
                const way = own.wayOf(n, self.blend.parts) orelse continue;
                const far = self.surface.correct(picovdb.slotOrigin(leaf, @intCast(n), 0, 3), way, distances[z] < 0);
                distances[z] = far.distance;
                for (&slopes, far.slope) |*to, along| to[z] = along;
            }
            return .{ distances, .{ slopes[0], slopes[1], slopes[2] } };
        }

        /// Returns the ways from a row of voxels to the surface, in voxels, with 0 for a
        /// voxel that has none.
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

    /// A job that gives leaves the distances of a plain union if the corrected distances
    /// show that no arc is near them. They are no longer work.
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

    /// For `Area.findAround`, this counts every leaf missing from `seam` as outside.
    /// `findSeam` adds all leaves that the changed ones read, so this makes no difference
    /// to them.
    const AllOutside = struct {
        pub fn isInside(_: AllOutside, _: [3]i32) bool {
            return false;
        }
    };

    /// Returns the leaves of a region that the seam changes.
    pub fn leavesIn(self: *const Blend, region: [3]i32) LowerMask {
        var leaves: LowerMask = .empty;
        const index = self.seam.regions.getIndex(region) orelse return leaves;
        for (self.seam.blocks.items[index], 0..) |block, slot| {
            if (block != Area.NOTHING and self.seam.leaves.items[block].is_work) leaves.set(slot);
        }
        return leaves;
    }

    /// Puts the new distances of a leaf from `leavesIn` in `values`. A voxel that the
    /// seam doesn't change keeps its value, so `values` has to hold the result without a
    /// blend.
    pub fn apply(self: *const Blend, leaf: [3]i32, values: *Block) void {
        const block = self.seam.blockAt(leaf);
        for (values, &self.seam.values.items[block], &self.seam.rest.items[block]) |*value, new, rest| {
            if (rest != PLAIN) value.* = self.sign * new;
        }
    }

    /// Returns the number of the seam in a leaf from `leavesIn`, for `seamAt`. Returns
    /// `NONE` if no voxel needs data.
    pub fn numberOf(self: *const Blend, leaf: [3]i32) u32 {
        if (self.needs == .nothing) return NONE;
        return @intCast(self.seams.items.len - self.planes.items.len + self.seam.blockAt(leaf));
    }

    /// Returns the seam with a number from `numberOf`. Its steps are valid until the next
    /// call of `make`.
    pub fn seamAt(self: *const Blend, number: u32) Seam {
        var seam = self.seams.items[number];
        seam.steps = self.kept.items[seam.first..];
        return seam;
    }

    /// Finds where the voxels of a leaf on a seam get their data from, if the surface of
    /// the model is the nearer one. `now` has a bit for each voxel that needs data, and
    /// `origin` is the first voxel of the leaf. `from` has an entry for each voxel in
    /// `now`, in their order. An entry that is `NONE` gets the index of the data in the
    /// model before the edit, or stays `NONE` if there is none near the foot.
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

    /// Finds which surface is nearer to each voxel that needs data, and the step to it.
    /// Adds them to `seams` and `kept`.
    fn listSteps(self: *Blend) Allocator.Error!void {
        const gpa = self.gpa;
        const seam = &self.seam;
        try self.planes.resize(gpa, seam.leaves.items.len);
        for (self.planes.items, seam.values.items) |*planes, *values| planes.* = .of(values);
        const count = self.changed_count;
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

    /// A job that fills the seams of some leaves, and the steps of their voxels.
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

/// The vector from a voxel to its foot, in whole voxels.
const Step = packed struct(u32) { x: i10, y: i10, z: i10, _: u2 = 0 };

/// Where the voxels of a leaf on a round seam get their data from. Each voxel gets the
/// data at its foot on the nearer one of the two surfaces.
pub const Seam = struct {
    /// The voxels that have a step. There is one word for each x, with a byte for each y
    /// and a bit for each z.
    voxels: [8]u64,
    /// The voxels that are nearer to the surface of the other solid than to that of the
    /// model. The bit of a voxel without a step means nothing.
    others: [8]u64,
    /// The index of the first step of this leaf among those of all seams.
    first: u32,
    /// The steps of `voxels`, in their order. Those of later seams follow. `Blend.seamAt`
    /// sets this.
    steps: []const Step = &.{},

    /// Returns the voxel at the foot of a voxel of the leaf, or the same voxel if it has
    /// no step.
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

/// Joins the distances from two solids to a value that is zero on the surface of their
/// union with a round seam. The center of the arc is `radius` away from both surfaces, so
/// the distances have to be right only up to there. Other smooth minimums need them from
/// further out for a seam of the same size.
pub fn rounded(a: Eight, b: Eight, radius: f32) Eight {
    const zero = splat(0);
    const p = greater(8, splat(radius) - a, zero);
    const q = greater(8, splat(radius) - b, zero);
    return greater(8, splat(radius), lesser(8, a, b)) - @sqrt(p * p + q * q);
}

/// Returns true for each voxel that the arc may be near. An arc needs two surfaces that
/// are less than `radius` apart, even if one solid is all inside the other.
fn isOnArc(a: Eight, b: Eight, radius: Eight, band: f32) @Vector(8, bool) {
    return (@abs(a) + @abs(b) < radius) & (lesser(8, a, b) > splat(-band));
}

/// Returns the slope of the distances along each axis, scaled to a length of 1. `near`
/// has the distances below and above eight voxels, from `Area.neighbors`.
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

/// Sets the length of a list. Its items are undefined after this. They are large, so new
/// memory is for exactly `count` of them.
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
