//! A round seam where a model and another solid are joined. It is an arc that
//! touches both surfaces: where they meet at a right angle, its radius is the
//! blend.
//!
//!   1. Take the leaves that are near to both surfaces.
//!   2. Work out how far their voxels are from each surface. A shape tells it, but
//!      a grid has distances only in its band, and where solids were joined those
//!      inside may be too small. So they go outward from the surface again.
//!   3. Join the two distances to one that is zero on the arc (`rounded`).
//!   4. Only its zero is where it should be. Work out the distances from there, for
//!      the leaves that the arc is in and those around them.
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
const greater = picovdb.greater;
const lesser = picovdb.lesser;

/// The largest blend, in voxels. A region takes what is near to it from those
/// next to it, and they are 128 voxels wide.
pub const FURTHEST = 64;

/// Leaves that have their distances at once, about 14 KB for each. A few regions
/// with a wide seam have more. In the tests there are always some rounds.
const MOST_LEAVES = if (@import("builtin").is_test) 256 else 8192;

/// A voxel next to the surface is no further from it than this, along an axis.
const NEXT_TO = 1;

/// The passes find at most so much less than the distance.
const MOST_LESS = 0.5;

/// A distance of a grid is right if it is no further than this from what the
/// passes find.
const SLACK = 0.3;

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
    /// The regions with something to change, and the leaves of each that are near
    /// to both surfaces.
    found: *const solids.Regions,
    close: []Close,
    /// Those of some regions, with the leaves around those.
    area: Area,
    /// The distances that both solids know, and those of all voxels. The latter can
    /// be off by some of a voxel.
    known: [2]std.ArrayList(Block),
    far: [2]std.ArrayList(Block),
    /// How near each leaf of the area is to both surfaces, and later those of the
    /// seam.
    reach: std.ArrayList(Near),
    /// The leaves with a new seam, and those around them. Those of the regions at
    /// hand are the first.
    seam: Area,
    count: usize,
    /// Distances that are right next to the new surface.
    rough: std.ArrayList(Block),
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
        failed: ?solids.Error,
    };

    const Close = struct { leaves: LowerMask, failed: ?solids.Error };

    const Near = enum {
        /// No voxel is nearer than the blend to both.
        no,
        yes,
        /// The arc could be in it.
        surface,
    };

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
            .found = undefined,
            .close = &.{},
            .area = .{},
            .known = @splat(.empty),
            .far = @splat(.empty),
            .reach = .empty,
            .seam = .{},
            .count = 0,
            .rough = .empty,
            .planes = .empty,
            .steps = .empty,
            .seams = .empty,
            .kept = .empty,
            .needs = needs,
        };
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
        for (&self.known, &self.far) |*known, *far| {
            known.deinit(gpa);
            far.deinit(gpa);
        }
        inline for (.{ "area", "reach", "seam", "rough", "planes", "steps", "seams", "kept" }) |name| @field(self, name).deinit(gpa);
        self.own.deinit();
    }

    /// Finds the leaves of the regions that are near to both surfaces.
    pub fn find(self: *Blend, found: *const solids.Regions) solids.Error!void {
        self.found = found;
        self.close = try self.gpa.alloc(Close, found.count());
        self.jobs.each(self.close.len, 1, Find{ .blend = self });
        for (self.close) |*close| if (close.failed) |err| return err;
    }

    const Find = struct {
        blend: *Blend,

        pub fn run(self: Find, lane: usize, first: usize, end: usize) void {
            for (self.blend.found.keys()[first..end], self.blend.close[first..end]) |region, *close| {
                close.* = .{ .leaves = .empty, .failed = null };
                self.make(&self.blend.lanes[lane], region, &close.leaves) catch |err| {
                    close.failed = err;
                };
            }
        }

        fn make(self: Find, lane: *Lane, region: [3]i32, leaves: *LowerMask) solids.Error!void {
            const both = &self.blend.both;
            try both[1].find(self.blend.gpa, &lane.both[1], region, &.full);
            try both[0].find(self.blend.gpa, &lane.both[0], region, &lane.both[1].near);
            leaves.* = lane.both[0].near;
            // No way from a voxel outside to the surface of the model goes through
            // it. One to the surface of the other solid does.
            if (both[1].what != .shape) return;
            var slots = lane.both[0].near.iterator(.{});
            while (slots.next()) |slot| {
                if (self.blend.isDeep(&lane.both[0], picovdb.slotOrigin(region, @intCast(slot), 3, 4))) leaves.unset(slot);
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
        var end = first;
        var count: usize = 0;
        while (end < self.close.len) : (end += 1) {
            const more = self.close[end].leaves.count();
            if (count > 0 and count + more > MOST_LEAVES) break;
            count += more;
        }
        const gpa = self.gpa;
        const area = &self.area;
        area.clearRetainingCapacity();
        self.seam.clearRetainingCapacity();
        if (count == 0) return end;
        try self.addLeaves(first, end);
        try area.reserve(gpa);
        for (&self.known) |*known| try known.resize(gpa, area.leaves.items.len);
        try self.each(area.leaves.items.len, Load{ .blend = self });
        for (0..2) |which| if (!self.isExact(which)) try self.measure(which);

        try self.findSeam(first, end);
        const seam = &self.seam;
        const leaves = seam.leaves.items.len;
        if (leaves == 0) return end;
        try seam.reserve(gpa);
        try self.rough.resize(gpa, leaves);
        try self.reach.resize(gpa, leaves);
        try self.each(leaves, Join{ .blend = self });
        try self.each(leaves, Settle{ .blend = self });
        try bands.spread(gpa, self.jobs, seam, self.band);
        self.jobs.each(leaves, Area.PART, Finish{ .blend = self });
        std.mem.swap(std.ArrayList(Block), &seam.values, &seam.next);
        if (self.needs != .nothing) try self.listSteps();
        return end;
    }

    /// Lists the leaves of some regions, and those around them that the distances
    /// of theirs come from.
    fn addLeaves(self: *Blend, first: usize, end: usize) Allocator.Error!void {
        const keys = self.found.keys();
        for (keys[first..end], self.close[first..end]) |region, *close| {
            var slots = close.leaves.iterator(.{});
            while (slots.next()) |slot| try self.area.add(self.gpa, picovdb.slotOrigin(region, @intCast(slot), 3, 4), true);
        }
        const reach: i32 = @intFromFloat(@ceil(self.radius) + 16);
        for (keys[first..end], self.close[first..end]) |region, *close| {
            if (close.leaves.findFirstSet() == null) continue;
            var near: picovdb.Walk = .init(.{ region[0] - 128, region[1] - 128, region[2] - 128 }, .{ region[0] + 128, region[1] + 128, region[2] + 128 }, null, 0, 128);
            while (near.next()) |next| {
                const index = self.found.getIndex(next) orelse continue;
                if (index >= first and index < end) continue;
                var slots = self.close[index].leaves.iterator(.{});
                while (slots.next()) |slot| {
                    const leaf = picovdb.slotOrigin(next, @intCast(slot), 3, 4);
                    if (!Area.isIn(leaf, .{ region[0] - reach, region[1] - reach, region[2] - reach }, .{ region[0] + 127 + reach, region[1] + 127 + reach, region[2] + 127 + reach })) continue;
                    if (self.area.blockAt(leaf) == Area.NOTHING) try self.area.add(self.gpa, leaf, true);
                }
            }
        }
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
        var is_known: Block = undefined;
        try self.both[which].measure(&lane.both[which], leaf, values, &is_known);
        if (self.signs[which] < 0) for (values) |*value| {
            value.* = -value.*;
        };
    }

    /// If all distances of a solid are known. Those of a shape are.
    fn isExact(self: *const Blend, which: usize) bool {
        return self.both[which].what == .shape;
    }

    /// How far all voxels are from one of the surfaces.
    fn farFrom(self: *const Blend, which: usize) []const Block {
        return if (self.isExact(which)) self.known[which].items else self.far[which].items;
    }

    /// Works out how far the voxels are from the surface of a grid.
    fn measure(self: *Blend, which: usize) Allocator.Error!void {
        const area = &self.area;
        const count = area.leaves.items.len;
        self.jobs.each(count, Area.PART, Start{ .blend = self, .which = which });
        try bands.spread(self.gpa, self.jobs, area, self.both[which].limit);
        try self.far[which].resize(self.gpa, count);
        std.mem.swap(std.ArrayList(Block), &self.far[which], &area.values);
    }

    /// The voxels next to the surface keep their distances, and all others start
    /// without one.
    const Start = struct {
        blend: *Blend,
        which: usize,

        pub fn run(self: Start, _: usize, first: usize, end: usize) void {
            const blend = self.blend;
            const area = &blend.area;
            const limit = blend.both[self.which].limit;
            const sides: Area.Sides = .{ @splat(limit), @splat(-limit) };
            const other: ?[]const Block = if (self.which == 1 or blend.isExact(1)) blend.farFrom(1 - self.which) else null;
            var wide: Area.Wide = undefined;
            for (first..end) |block| {
                area.widen(blend.known[self.which].items, @intCast(block), &sides, &wide);
                for (0..64) |row| {
                    const at = Area.rowOf(row);
                    const value: Eight = wide[at..][0..8].*;
                    // Only as far as the arc can be. On the way there from a surface the
                    // sum of both distances doesn't grow.
                    var most = splat(limit);
                    if (other) |far| most = lesser(8, most, splat(limit + 2) - @abs(@as(Eight, far[block][row * 8 ..][0..8].*)));
                    // Inside of what is joined only the band matters. The ways to the
                    // surface of the other solid go further in.
                    const most_inside = if (other != null) lesser(8, most, splat(blend.band)) else most;
                    most = greater(8, @select(f32, value < splat(0), most_inside, most), splat(0));
                    start(area, block, row, value, crosses(value, &Area.neighbors(&wide, at)), limit, most);
                }
            }
        }
    };

    /// Lists the leaves that the seam changes, and those around them.
    fn findSeam(self: *Blend, first: usize, end: usize) Allocator.Error!void {
        const area = &self.area;
        try self.reach.resize(self.gpa, area.leaves.items.len);
        self.jobs.each(area.leaves.items.len, Area.PART, Look{ .blend = self });
        for (area.leaves.items, 0..) |*place, block| {
            const index = self.found.getIndex(area.regions.keys()[place.region]).?;
            if (index >= first and index < end and self.changes(@intCast(block))) try self.seam.add(self.gpa, place.leaf, true);
        }
        self.count = self.seam.leaves.items.len;
        for (0..self.count) |i| {
            const place = self.seam.leaves.items[i]; // a copy, as there may be more
            for (self.seam.around(&place), 0..) |near, n| {
                if (near != Area.NOTHING) continue;
                // The seam can go on in a region that isn't at hand.
                const leaf = Area.nextTo(place.leaf, n);
                try self.seam.add(self.gpa, leaf, self.changes(area.blockAt(leaf)));
            }
        }
    }

    /// If a leaf of the area gets other distances.
    fn changes(self: *const Blend, block: u32) bool {
        if (block == Area.NOTHING or self.reach.items[block] == .no) return false;
        return isNear(&self.area.leaves.items[block], self.reach.items);
    }

    /// If the arc could be in a leaf or in one next to it.
    fn isNear(place: *const Area.Place, reach: []const Near) bool {
        return for (place.around) |near| {
            if (near < Area.INSIDE and reach[near] == .surface) break true;
        } else false;
    }

    const Look = struct {
        blend: *Blend,

        pub fn run(self: Look, _: usize, first: usize, end: usize) void {
            const blend = self.blend;
            const radius = splat(blend.radius);
            for (blend.reach.items[first..end], blend.farFrom(0)[first..end], blend.farFrom(1)[first..end]) |*reach, *a, *b| {
                reach.* = .no;
                for (0..64) |row| {
                    const own: Eight = a[row * 8 ..][0..8].*;
                    const other: Eight = b[row * 8 ..][0..8].*;
                    if (@reduce(.And, greater(8, own, other) >= radius)) continue;
                    reach.* = .yes;
                    if (!@reduce(.Or, isOnArc(own, other, radius, blend.band))) continue;
                    reach.* = .surface;
                    break;
                }
            }
        }
    };

    /// Joins the distances of both solids.
    const Join = struct {
        blend: *Blend,

        pub fn run(self: Join, lane: usize, first: usize, end: usize) void {
            const blend = self.blend;
            const seam = &blend.seam;
            for (seam.leaves.items[first..end], blend.reach.items[first..end], first..) |*place, *reach, block| {
                if (place.is_work) {
                    seam.findAround(place, Nowhere{});
                    reach.* = self.join(block);
                    continue;
                }
                reach.* = .no;
                blend.leave(&blend.lanes[lane], block) catch |err| {
                    blend.lanes[lane].failed = err;
                };
            }
        }

        fn join(self: Join, block: usize) Near {
            const blend = self.blend;
            const seam = &blend.seam;
            const own = blend.area.blockAt(seam.leaves.items[block].leaf);
            const limit = blend.both[0].limit;
            var wide: [2]Area.Wide = undefined;
            // A leaf that isn't there is far from both, or deep in the model.
            blend.area.widen(blend.farFrom(0), own, &.{ @splat(limit), @splat(-limit) }, &wide[0]);
            blend.area.widen(blend.farFrom(1), own, &.{ @splat(limit), @splat(limit) }, &wide[1]);
            const radius = splat(blend.radius);
            var has_arc = false;
            var steepness: [64]Eight = undefined;
            for (&steepness, 0..) |*steep, row| {
                const at = Area.rowOf(row);
                var far: [2]Eight = .{ wide[0][at..][0..8].*, wide[1][at..][0..8].* };
                const down: [2][3]Eight = .{ slopes(&Area.neighbors(&wide[0], at)), slopes(&Area.neighbors(&wide[1], at)) };
                // Distances are off by less than a voxel.
                const is_near = @abs(rounded(far[0], far[1], blend.radius)) < splat(blend.band + 1);
                for (&far, 0..) |*to, which| {
                    if (blend.isExact(which)) continue;
                    to.* = refined(&blend.area, blend.known[which].items, own, row, to.*, &down[which], is_near & (@abs(to.*) < splat(limit)));
                    const known: Eight = blend.known[which].items[own][row * 8 ..][0..8].*;
                    to.* = @select(f32, (@abs(known - to.*) < splat(SLACK)) & (@abs(known) < splat(limit)), known, to.*);
                }
                // The others can still be off by what the passes don't find.
                const reach = @select(f32, is_near, radius, radius - splat(2 * MOST_LESS));
                has_arc = has_arc or @reduce(.Or, isOnArc(far[0], far[1], reach, blend.band));
                // How steep the joined distance is, by the angle between both slopes.
                var along = splat(0);
                for (down[0], down[1]) |x, y| along += x * y;
                const p = greater(8, radius - far[0], splat(0));
                const q = greater(8, radius - far[1], splat(0));
                const sum = greater(8, p * p + q * q, splat(1e-6));
                steep.* = @sqrt(greater(8, splat(1) + splat(2) * along * p * q / sum, splat(0.01)));
                for (&wide, far) |*to, values| to[at..][0..8].* = values;
            }
            var joined: Area.Wide = undefined;
            for (0..125) |i| joined[i * 8 ..][0..8].* = rounded(wide[0][i * 8 ..][0..8].*, wide[1][i * 8 ..][0..8].*, blend.radius);
            for (steepness, 0..) |steep, row| {
                const at = Area.rowOf(row);
                const a: Eight = wide[0][at..][0..8].*;
                const b: Eight = wide[1][at..][0..8].*;
                const value: Eight = joined[at..][0..8].*;
                // Where it is as far as this from one of them, only the other one counts.
                const is_plain = greater(8, a, b) >= radius;
                const rough = value / steep;
                blend.rough.items[block][row * 8 ..][0..8].* = rough;
                start(seam, block, row, rough, crosses(value, &Area.neighbors(&joined, at)), blend.band, splat(blend.band));
                const kept = greater(8, lesser(8, value, splat(blend.band)), splat(-blend.band));
                inline for (.{ "values", "next" }) |name| {
                    const to = @field(seam, name).items[block][row * 8 ..][0..8];
                    to.* = @select(f32, is_plain, kept, @as(Eight, to.*));
                }
                const rest = seam.rest.items[block][row * 8 ..][0..8];
                rest.* = @select(f32, is_plain, splat(PLAIN), @as(Eight, rest.*));
            }
            return if (has_arc) .surface else .yes;
        }
    };

    /// Now that the distances are right, some leaves turn out to have no arc near
    /// them. They stay as they are.
    const Settle = struct {
        blend: *Blend,

        pub fn run(self: Settle, lane: usize, first: usize, end: usize) void {
            const blend = self.blend;
            for (blend.seam.leaves.items[first..end], first..) |*place, block| {
                if (!place.is_work or isNear(place, blend.reach.items)) continue;
                place.is_work = false;
                blend.leave(&blend.lanes[lane], block) catch |err| {
                    blend.lanes[lane].failed = err;
                };
            }
        }
    };

    /// Gives a leaf of the seam the distances that it has without one.
    fn leave(self: *Blend, lane: *Lane, block: usize) solids.Error!void {
        const leaf = self.seam.leaves.items[block].leaf;
        const own = self.area.blockAt(leaf);
        var far: [2]Block = undefined;
        for (&far, &self.known, 0..) |*to, *known, which| {
            if (own != Area.NOTHING) to.* = known.items[own] else try self.load(lane, which, leaf, to);
        }
        for (0..64) |row| {
            const value = lesser(8, far[0][row * 8 ..][0..8].*, far[1][row * 8 ..][0..8].*);
            self.rough.items[block][row * 8 ..][0..8].* = value;
            keep(&self.seam, block, row, value, self.band);
        }
    }

    /// Corrects the distances from the new surface. They are in `next` then.
    const Finish = struct {
        blend: *Blend,

        pub fn run(self: Finish, _: usize, first: usize, end: usize) void {
            const seam = &self.blend.seam;
            const band = self.blend.band;
            var wide: Area.Wide = undefined;
            for (first..end) |block| {
                const next = &seam.next.items[block];
                if (!seam.leaves.items[block].is_work) {
                    next.* = seam.values.items[block];
                    continue;
                }
                seam.widen(seam.values.items, @intCast(block), &.{ @splat(band), @splat(-band) }, &wide);
                for (0..64) |row| {
                    const at = Area.rowOf(row);
                    const value: Eight = wide[at..][0..8].*;
                    const rest: Eight = seam.rest.items[block][row * 8 ..][0..8].*;
                    next[row * 8 ..][0..8].* = refined(seam, self.blend.rough.items, @intCast(block), row, value, &slopes(&Area.neighbors(&wide, at)), (rest > splat(0)) & (@abs(value) < splat(band)));
                }
            }
        }
    };

    const Nowhere = struct {
        pub fn isInside(_: Nowhere, _: [3]i32) bool {
            return false;
        }
    };

    /// The leaves of a region with new distances.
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
        try self.steps.resize(gpa, count);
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
            const area = &blend.area;
            const limit = blend.both[0].limit;
            var wide: [2]Area.Wide = undefined;
            for (self.seams[first..end], blend.steps.items[first..end], first..) |*seam, *steps, block| {
                seam.* = .{ .voxels = if (blend.needs == .all) @splat(~@as(u64, 0)) else regions.surfaceOf(&blend.seam, blend.planes.items, @intCast(block)), .others = @splat(0), .first = undefined };
                const own = area.blockAt(blend.seam.leaves.items[block].leaf);
                for (&wide, 0..) |*to, which| area.widen(blend.farFrom(which), own, &.{ @splat(limit), @splat(-limit) }, to);
                for (0..64) |row| {
                    if (seam.voxels[row / 8] >> @intCast(row % 8 * 8) & 0xff == 0) continue;
                    const at = Area.rowOf(row);
                    const far: [2]Eight = .{ @abs(@as(Eight, wide[0][at..][0..8].*)), @abs(@as(Eight, wide[1][at..][0..8].*)) };
                    const is_other = far[1] < far[0];
                    seam.others[row / 8] |= @as(u64, @as(u8, @bitCast(is_other))) << @intCast(row % 8 * 8);
                    const down: [2][3]Eight = .{ slopes(&Area.neighbors(&wide[0], at)), slopes(&Area.neighbors(&wide[1], at)) };
                    var away: [3][8]i32 = undefined;
                    for (&away, 0..) |*to, axis| {
                        const value = @select(f32, is_other, wide[1][at..][0..8].*, wide[0][at..][0..8].*);
                        const slope = @select(f32, is_other, down[1][axis], down[0][axis]);
                        to.* = @as(@Vector(8, i32), @intFromFloat(@round(-value * slope)));
                    }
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

/// If the surface is between a voxel and one next to it.
fn crosses(value: Eight, near: *const [3][2]Eight) @Vector(8, bool) {
    const zero = splat(0);
    const is_inside = value < zero;
    var any: @Vector(8, bool) = @splat(false);
    for (near) |pair| for (pair) |other| {
        any = any | (is_inside != (other < zero));
    };
    return any;
}

/// The slope of distances on each axis, with a length of 1.
fn slopes(near: *const [3][2]Eight) [3]Eight {
    var slope: [3]Eight = undefined;
    var length = splat(1e-12);
    for (&slope, near) |*to, pair| {
        to.* = pair[1] - pair[0];
        length += to.* * to.*;
    }
    for (&slope) |*to| to.* /= @sqrt(length);
    return slope;
}

/// Gives a row the distances to start with, for bands.spread.
fn start(area: *Area, block: usize, row: usize, value: Eight, is_next: @Vector(8, bool), limit: f32, most: Eight) void {
    const is_known = is_next & (@abs(value) <= splat(NEXT_TO));
    const first = @select(f32, is_known, value, @select(f32, value < splat(0), splat(-limit), splat(limit)));
    area.values.items[block][row * 8 ..][0..8].* = first;
    area.next.items[block][row * 8 ..][0..8].* = first;
    area.rest.items[block][row * 8 ..][0..8].* = @select(f32, is_known, splat(0), most);
}

/// Gives a row distances that are right as they are.
fn keep(area: *Area, block: usize, row: usize, value: Eight, limit: f32) void {
    const own = greater(8, lesser(8, value, splat(limit)), splat(-limit));
    area.values.items[block][row * 8 ..][0..8].* = own;
    area.next.items[block][row * 8 ..][0..8].* = own;
    area.rest.items[block][row * 8 ..][0..8].* = splat(PLAIN);
}

/// Goes from each voxel of a row down the slope by its distance. What is left there
/// to the surface is what the passes were off by. If that is a lot and they found
/// too little, there is another part of the surface that is nearer.
fn refined(area: *const Area, near: []const Block, block: u32, row: usize, value: Eight, slope: *const [3]Eight, which: @Vector(8, bool)) Eight {
    if (!@reduce(.Or, which)) return value;
    const down: [3][8]f32 = .{ slope[0], slope[1], slope[2] };
    var better: [8]f32 = value;
    for (@as([8]bool, which), &better, 0..) |is_one, *distance, z| {
        if (!is_one) continue;
        const way: Way = .{ .area = area, .near = near, .block = block, .from = .{ @floatFromInt(row / 8), @floatFromInt(row % 8), @floatFromInt(z) }, .down = .{ down[0][z], down[1][z], down[2][z] } };
        const side: f32 = if (distance.* < 0) -1 else 1;
        const past = -side * (way.at(distance.*) orelse continue);
        if (past < -MOST_LESS) continue;
        var less = past;
        // Past an edge the distance grows slower than the way there.
        if (past > 0.05) if (way.at(distance.* - side * past)) |left| {
            const share = 1 + side * left / past;
            if (share > 0.2) less = past / share;
        };
        distance.* = side * @max(side * distance.* - less, 0);
    }
    return better;
}

/// The way from a voxel to the surface.
const Way = struct {
    area: *const Area,
    /// Distances that are right near the surface.
    near: []const Block,
    block: u32,
    /// The voxel, counted from the first one of its block.
    from: [3]f32,
    down: [3]f32,

    /// The distance of the point this far down, or null if none is known there.
    fn at(self: *const Way, far: f32) ?f32 {
        const place = &self.area.leaves.items[self.block];
        var first: [3]i32 = undefined;
        var part: [3]f32 = undefined;
        for (&first, &part, self.from, self.down, place.leaf) |*to, *p, v, slope, origin| {
            const point = v - far * slope;
            to.* = origin + @as(i32, @intFromFloat(@floor(point)));
            p.* = point - @floor(point);
        }
        var corners: [8]f32 = undefined;
        var last: [3]i32 = @splat(std.math.maxInt(i32));
        var values: *const Block = undefined;
        for (&corners, 0..) |*corner, n| {
            const ijk = picovdb.slotOrigin(first, @intCast(n), 0, 1);
            const own = picovdb.leafOrigin(ijk);
            if (!std.mem.eql(i32, &own, &last)) {
                const other = self.area.blockNear(place, own);
                if (other == Area.NOTHING) return null;
                values = &self.near[other];
                last = own;
            }
            corner.* = values[picovdb.leafCoordToOffset(ijk)];
        }
        for (0..4) |i| corners[i] += (corners[i + 4] - corners[i]) * part[0];
        for (0..2) |i| corners[i] += (corners[i + 2] - corners[i]) * part[1];
        return corners[0] + (corners[1] - corners[0]) * part[2];
    }
};

inline fn splat(v: f32) Eight {
    return @splat(v);
}
