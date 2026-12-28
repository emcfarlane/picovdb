//! Lets a wide smooth brush take off ridges and fill dents that are more than a few
//! voxels wide. This is called melting here. A brush with a radius above LEAST melts:
//! after some calls, what is narrower than about half its radius is flat. The mean that
//! smooth.zig takes around each voxel can need thousands of calls for the same.
//!
//! The surface in a leaf is one patch, or a few if parts of it don't touch. Each patch
//! has a mean place and a mean normal. Passes from leaf to leaf spread these means,
//! further for a wider brush. They then describe the surface around each patch, and the
//! patch moves by how far it is off that surface. On a wall, a ball, or a cylinder that
//! is 0, so these keep their form and size. Only connected patches that face the brush
//! count for each other. What is behind a wall, below an arch, or across a gap makes no
//! difference.
//!
//! Start with `Melt.find` and `Melt.movesOf`, which smooth.zig calls.

const std = @import("std");
const testing = std.testing;
const any_brush = @import("../any_brush.zig");
const Allocator = std.mem.Allocator;
const picovdb = @import("../picovdb.zig");
const Jobs = @import("../jobs.zig").Jobs;
const Area = @import("../area.zig").Area;
const Eight = @import("../area.zig").Eight;
const lesser = picovdb.lesser;
const greater = picovdb.greater;
const smooth = @import("smooth.zig");
const redistance = @import("../redistance.zig");
const clay = @import("clay.zig");
const Dab = @import("../model.zig").Dab;

/// How far the means around a patch reach, in radii. This is their standard deviation
/// along an axis. A larger WIDTH melts wider ridges and dents, and takes more passes.
const WIDTH = 0.25;
/// The largest radius, in voxels, with which a brush doesn't melt. Above it, melting
/// starts from nothing and grows with the radius, so that there is no jump.
const LEAST = 12;
/// The most that melting moves the surface in one call, in voxels. It is small because
/// `redistance.passes` has to turn the values back into distances after the move, and those
/// passes reach only a few voxels.
const MOST = 0.5;
/// The least dot product of a voxel's normal and `FacingDab.up` with which the voxel
/// moves all of its way. With less it moves less, and with 0 it stays. Surface that faces
/// to the side would only move sideways, along the surface under the brush.
const FACING = 0.5;
/// The thickness, in voxels, at which melting stops making a solid thinner. flatten.zig
/// uses it too.
pub const THIN = 4;

/// A dab, and the direction that the surface under it faces. `up` and `melting` are 0 if
/// the brush doesn't melt there.
pub const FacingDab = struct {
    dab: Dab,
    /// The mean normal of the surface under the dab, with a length of 1.
    up: [3]f32 = @splat(0),
    /// How much the brush melts, from 0 to 1. It grows from 0 at a radius of LEAST, and
    /// is nearly 1 from a few times that radius on.
    melting: f32 = 0,

    /// Finds the direction that the surface under a dab faces, and how much the brush
    /// melts. `surface` is a `clay.Surface`, or has a `total` that does the same.
    pub fn of(dab: *const Dab, surface: anytype) FacingDab {
        if (dab.radius <= LEAST) return .{ .dab = dab.* };
        // Only the surface near both ends counts, as for a tip with half the radius.
        // The ends are on the surface, but the middle of a long dab may be nearer to
        // the far face of a thin wall that bends.
        const ends = [2][3]f32{ dab.from, dab.to };
        var sums: clay.Sums = .{};
        for (ends[0..if (std.meta.eql(dab.from, dab.to)) 1 else 2]) |end| {
            const tip: clay.Tip = .{ .center = end, .radius = dab.radius / 2, .amount = 0, .goes_on = false };
            for (&sums.normal, clay.sumsOf(surface, &tip, .direction, null).normal) |*to, v| to.* += v;
        }
        const up = sums.direction() orelse return .{ .dab = dab.* };
        const rest = 1 - (LEAST / dab.radius) * (LEAST / dab.radius);
        return .{ .dab = dab.*, .up = up, .melting = rest * rest };
    }

    /// Returns the distance of n points from the dab, as `Dab.distance` does.
    pub fn distance(self: *const FacingDab, comptime n: comptime_int, at: [3]@Vector(n, f32)) @Vector(n, f32) {
        return self.dab.distance(n, at);
    }

    /// Returns how much the brush does at n points: 1 in its middle, and less further
    /// out, down to 0 at its radius.
    pub fn fade(self: *const FacingDab, comptime n: comptime_int, at: [3]@Vector(n, f32)) @Vector(n, f32) {
        const one: @Vector(n, f32) = @splat(1);
        const away = lesser(n, one, one + self.distance(n, at) / @as(@Vector(n, f32), @splat(self.dab.radius)));
        const rest = one - away * away;
        return rest * rest;
    }

    /// Returns how much n voxels face the brush: the dot product of their normals and
    /// `up`, or 0 if it is negative.
    fn facing(self: *const FacingDab, comptime n: comptime_int, normal: *const [3]@Vector(n, f32)) @Vector(n, f32) {
        return greater(n, clay.dot(n, normal.*, clay.splat(n, self.up)), @splat(0));
    }
};

/// Sums over voxels at the surface. The first number is the sum of their weights. The
/// others are sums of the foot (x, y, z), the normal (x, y, z), and the dot product of
/// the two, each times the weight of its voxel. Divided by the first number, they are
/// means. The mean foot is the mean place of a patch. `footOf` says what a foot is.
pub const PatchSums = Eight;

/// Returns what n voxels add to the sums, with their feet relative to `origin`. A voxel
/// adds 0 if it is 1 voxel or more from the surface, if no dab with `melting` above 0
/// reaches it, or if it faces away from the brush.
pub fn patchSumsOf(comptime n: comptime_int, dabs: []const FacingDab, origin: [3]f32, at: [3]@Vector(n, f32), value: @Vector(n, f32), normal: *const [3]@Vector(n, f32)) [8]@Vector(n, f32) {
    const Many = @Vector(n, f32);
    const zero: Many = @splat(0);
    // The surface counts by its area as seen along `up`. So it goes down in some places
    // by about as much as it comes up in others.
    var most = zero;
    for (dabs) |*dab| {
        if (dab.melting > 0) most = greater(n, most, @select(f32, dab.distance(n, at) < zero, dab.facing(n, normal), zero));
    }
    // With `1 - |value|`, equal areas of the surface count the same, wherever they are
    // between voxels.
    const weight = most * greater(n, @as(Many, @splat(1)) - @abs(value), zero);
    const foot = footOf(n, origin, at, value, normal);
    return .{ weight, weight * foot[0], weight * foot[1], weight * foot[2], weight * normal[0], weight * normal[1], weight * normal[2], weight * clay.dot(n, foot, normal.*) };
}

/// Returns the foot of each of n voxels, relative to `origin`. The foot is the nearest
/// place on the surface, as the value and the normal of the voxel give it.
pub fn footOf(comptime n: comptime_int, origin: [3]f32, at: [3]@Vector(n, f32), value: @Vector(n, f32), normal: *const [3]@Vector(n, f32)) [3]@Vector(n, f32) {
    var foot: [3]@Vector(n, f32) = undefined;
    for (&foot, at, normal, origin) |*to, v, along, o| to.* = v - @as(@Vector(n, f32), @splat(o)) - value * along;
    return foot;
}

/// Returns two numbers from 0 to 1 for each of n voxels: how much the brush does there,
/// and how much it melts. The strength of the brush isn't in them.
pub fn weights(comptime n: comptime_int, dabs: []const FacingDab, at: [3]@Vector(n, f32), normal: *const [3]@Vector(n, f32)) [2]@Vector(n, f32) {
    const Many = @Vector(n, f32);
    var all: Many = @splat(0);
    var wide: Many = @splat(0);
    for (dabs) |*dab| {
        const fade = dab.fade(n, at);
        all = greater(n, all, fade);
        wide = greater(n, wide, fade * lesser(n, dab.facing(n, normal) / @as(Many, @splat(FACING)), @splat(1)) * @as(Many, @splat(dab.melting)));
    }
    return .{ all, wide };
}

/// How a patch moves the voxels near it. The first number is the weight of the patch. The
/// next eight are multiplied by that weight: how far the patch moves out, its mean place
/// (x, y, z), its mean normal (x, y, z), and the mean dot product of foot and normal. The
/// last three numbers are 0.
pub const Pull = @Vector(12, f32);

/// Returns the pull of a patch, from its own sums and the means around it.
pub fn pullOf(sums: PatchSums, around: PatchSums) Pull {
    const own: [8]f32 = sums / @as(PatchSums, @splat(sums[0]));
    const far: [8]f32 = around;
    // How high the surface around the patch is over it, measured in two ways: `up` is
    // along the normal of the patch, and `other` along the normals around it. On a ball,
    // `up` is as far below 0 as `other` is above, so they cancel out.
    var up = -own[7];
    var other = far[7];
    for (own[1..4], own[4..7], far[1..4], far[4..7]) |place, way, far_place, far_way| {
        up += way * far_place;
        other -= place * far_way;
    }
    // Next to an edge, `other` can be wrong, as there is no surface past the edge to
    // count. So the patch never moves further than `up`, nor the opposite way, and
    // nothing swells.
    const goes = std.math.clamp((up + other) / 2, @min(up, 0), @max(up, 0));
    const pull: Pull = .{ 1, goes, own[1], own[2], own[3], own[4], own[5], own[6], own[7], 0, 0, 0 };
    return pull * @as(Pull, @splat(sums[0]));
}

/// Returns how far n voxels move out, in voxels. `weight` is how much the brush melts
/// there. `pull` has the first nine numbers of the pulls around them, added up by BLEND.
pub fn shiftOf(comptime n: comptime_int, weight: @Vector(n, f32), strength: f32, pull: *const [9]@Vector(n, f32), origin: [3]f32, at: [3]@Vector(n, f32), value: @Vector(n, f32), normal: *const [3]@Vector(n, f32)) @Vector(n, f32) {
    const Many = @Vector(n, f32);
    const zero: Many = @splat(0);
    const one: Many = @splat(1);
    const amount = @select(f32, pull[0] > zero, pull[0], one);
    // How high the patches around are over the foot of each voxel: the sum of `up` and
    // `other`, as in `pullOf`, times `amount`.
    var off = pull[8];
    // With few patches around, their mean place may be far to the side of a voxel. Then
    // `off` depends mostly on the normal of the voxel, so `aside` makes it count for
    // less.
    var aside = one;
    for (footOf(n, origin, at, value, normal), normal, pull[2..5], pull[5..8]) |x, along, place, way| {
        off += along * place - x * (amount * along + way);
        const to = place / amount - x;
        aside += to * to / @as(Many, @splat(16));
    }
    const shift = (pull[1] + off / aside / @as(Many, @splat(2))) / amount * @as(Many, @splat(strength));
    // This nears MOST, but never gets past it.
    const over = shift / @as(Many, @splat(MOST));
    return weight * shift / @sqrt(one + over * over);
}

/// How much three leaves in a row along an axis count for each voxel of the middle one:
/// the leaf below, the leaf itself, and the leaf above. This is a quadratic spline, and
/// the three add up to 1.
pub const BLEND: [3][8]f32 = blend: {
    var out: [3][8]f32 = undefined;
    for (0..8) |v| {
        const t = (@as(f32, v) + 0.5) / 8 - 0.5;
        out[0][v] = 0.5 * (0.5 - t) * (0.5 - t);
        out[1][v] = 0.75 - t * t;
        out[2][v] = 0.5 * (0.5 + t) * (0.5 + t);
    }
    break :blend out;
};

/// The passes that spread the means from patch to patch. They aren't the passes of
/// smooth.zig, which turn values back into distances.
pub const SpreadPasses = struct {
    count: usize,
    /// How much a patch takes of the mean of those around it in each pass, from 0 to 1.
    share: f32,

    /// The limit for `count`. Without it, a brush that is much larger than the solid
    /// would take very long. With a radius above about 256 voxels, the means reach no
    /// further.
    const MOST_PASSES = 128;
    /// The variance along an axis that a pass with a `share` of 1 adds on a flat wall,
    /// in leaves squared. It follows from `nearness`.
    const IN_PASS = 0.5;

    /// Returns the passes that the widest of some dabs needs.
    pub fn of(dabs: []const FacingDab) SpreadPasses {
        var widest: f32 = 0;
        for (dabs) |*dab| widest = @max(widest, dab.dab.radius);
        // The variance along an axis that the passes have to add, in leaves squared.
        // The size of a leaf already gives 1/12 and BLEND gives 1/4, which makes 1/3.
        const wanted = @max(WIDTH * widest / 8 * WIDTH * widest / 8 - 1.0 / 3.0, 0);
        const count = @min(@ceil(wanted / IN_PASS), MOST_PASSES);
        return .{ .count = @intFromFloat(count), .share = @min(wanted / IN_PASS / @max(count, 1), 1) };
    }
};

/// Returns how much two connected patches count for each other, from 1 at no distance
/// down to 0 at 16 voxels. `squared` is the square of the distance between their mean
/// places, in voxels.
pub fn nearness(squared: f32) f32 {
    const rest = @max(1 - squared / (16 * 16), 0);
    return rest * rest;
}

/// Returns how much of a move inward is left where the solid is `thickness` voxels thick:
/// 0 up to THIN, and 1 from two voxels more on, or sooner with a narrow band.
pub fn freeOf(comptime n: comptime_int, thickness: @Vector(n, f32), inside: f32) @Vector(n, f32) {
    const Many = @Vector(n, f32);
    const more = thickness - @as(Many, @splat(THIN));
    // However thick the solid is, `thicknessAt` finds no more than the depth of its
    // voxel plus that of the band. The voxel may be up to one less deep than THIN. So the
    // rise from 0 to 1 is one voxel shorter than the band is deep.
    const all = @max(@min(-inside, 3) - 1, 0.1);
    return lesser(n, greater(n, more / @as(Many, @splat(all)), @splat(0)), @splat(1));
}

/// Returns the voxel nearest to the place that is THIN below each foot, and how far that
/// voxel is below the foot. The feet are relative to the first voxel of a leaf, and the
/// voxels are counted as in `nearestTo`.
pub fn belowOf(comptime n: comptime_int, foot: [3]@Vector(n, f32), normal: *const [3]@Vector(n, f32)) struct { [3]@Vector(n, u32), @Vector(n, f32) } {
    const Many = @Vector(n, f32);
    var place = foot;
    for (&place, normal) |*to, along| to.* -= along * @as(Many, @splat(THIN));
    const at = nearestTo(n, place);
    var depth: Many = @splat(0);
    for (at, foot, normal) |voxel, x, along| depth += (x - (@as(Many, @floatFromInt(voxel)) - @as(Many, @splat(8)))) * along;
    return .{ at, depth };
}

/// Returns the voxels nearest to n places, which are relative to the first voxel of a
/// leaf. Along each axis the voxels are counted from 0 to 23, over that leaf and the ones
/// around it, so the first voxel of the leaf is number 8. For a place further away it
/// returns the last voxel on that side.
pub fn nearestTo(comptime n: comptime_int, place: [3]@Vector(n, f32)) [3]@Vector(n, u32) {
    var out: [3]@Vector(n, u32) = undefined;
    for (&out, place) |*to, v| to.* = @intFromFloat(lesser(n, greater(n, @round(v + @as(@Vector(n, f32), @splat(8))), @splat(0)), @splat(23)));
    return out;
}

/// A set of voxels of a leaf, with a bit for each: x picks the number, y the byte in it,
/// and z the bit in that.
const Voxels = @Vector(8, u64);

/// The first voxel of every row along z.
const FIRST: Voxels = @splat(0x0101010101010101);

/// Returns whether voxels of two leaves that are next to each other on an axis touch.
fn isTouching(below: Voxels, above: Voxels, axis: usize) bool {
    return switch (axis) {
        0 => below[7] & above[0] != 0,
        1 => @reduce(.Or, below >> @splat(56) & above) != 0,
        else => @reduce(.Or, below >> @splat(7) & above & FIRST) != 0,
    };
}

/// Returns the first voxel of a set, and those that are connected to it through voxels
/// that share a side.
fn partOf(all: Voxels) Voxels {
    const none: Voxels = @splat(0);
    var first: [8]u64 = none;
    for (&first, @as([8]u64, all)) |*to, plane| if (plane != 0) {
        to.* = plane & -%plane;
        break;
    };
    var part: Voxels = first;
    // Each time, this adds the voxels next to the part along y, z, and x.
    while (true) {
        var next = part | part << @splat(8) | part >> @splat(8);
        next |= (part & ~(FIRST << @splat(7))) << @splat(1) | (part & ~FIRST) >> @splat(1);
        next |= @shuffle(u64, part, none, [8]i32{ -1, 0, 1, 2, 3, 4, 5, 6 });
        next |= @shuffle(u64, part, none, [8]i32{ 1, 2, 3, 4, 5, 6, 7, -1 });
        next &= all;
        if (@reduce(.And, next == part)) return part;
        part = next;
    }
}

/// The patches of the surface in a leaf.
pub const Patches = struct {
    /// The most patches of a leaf. The last one takes all voxels that are left, also if
    /// they don't touch.
    pub const MOST_PATCHES = 4;

    count: usize = 0,
    /// The voxels at the surface that count for each patch, and their sums.
    voxels: [MOST_PATCHES]Voxels = undefined,
    sums: [MOST_PATCHES]PatchSums = undefined,
};

/// One of the patches that a patch is connected to. `share` is how much of its means the
/// patch takes in a pass. All shares of a patch add up to 1.
const Link = struct { patch: u32, share: f32 };

/// The patches under a wide smooth brush, and how they move. `find` fills it for a call,
/// and `movesOf` then tells how each voxel moves. It keeps its memory for the next call.
pub const Melt = struct {
    /// The dabs of the call.
    dabs: std.ArrayList(FacingDab) = .empty,
    /// The patches of each block of the area.
    patches: std.ArrayList(Patches) = .empty,
    /// The number of the first patch of each block. The patches of all blocks are counted
    /// together, one block after the other.
    first: std.ArrayList(u32) = .empty,
    /// The block of each patch.
    blocks: std.ArrayList(u32) = .empty,
    /// For each patch, those that it is connected to in its own leaf and the 26 around
    /// it, with a bit for each. Its own leaf only has the bit of the patch itself.
    near: std.ArrayList([27]u8) = .empty,
    /// Whether each patch is connected to all other patches in these leaves.
    is_all: std.ArrayList(bool) = .empty,
    /// The links of all patches, one patch after the other.
    links: std.ArrayList(Link) = .empty,
    /// Where the links of each patch end.
    ends: std.ArrayList(u32) = .empty,
    /// The means around each patch, and the list that a pass writes the new ones to.
    means: std.ArrayList(PatchSums) = .empty,
    next: std.ArrayList(PatchSums) = .empty,
    pulls: std.ArrayList(Pull) = .empty,
    /// The feet in the sums are relative to this, so that the numbers stay small.
    origin: [3]f32 = @splat(0),

    /// The names of all fields that are lists.
    const LISTS = .{ "dabs", "patches", "first", "blocks", "near", "is_all", "links", "ends", "means", "next", "pulls" };
    /// How many patches a thread takes at a time. There is little to do for each.
    const PART = 256;

    pub fn deinit(self: *Melt, gpa: Allocator) void {
        inline for (LISTS) |name| @field(self, name).deinit(gpa);
    }

    pub fn clearRetainingCapacity(self: *Melt) void {
        inline for (LISTS) |name| @field(self, name).clearRetainingCapacity();
    }

    /// Returns whether `find` found something to melt. If not, the brush only takes the
    /// mean around each voxel.
    pub fn isWide(self: *const Melt) bool {
        return self.pulls.items.len > 0;
    }

    /// Finds how the surface in the work of an area moves, for `movesOf`. The ends of the
    /// band are `outside` and `inside`.
    pub fn find(self: *Melt, gpa: Allocator, area: *const Area, jobs: Jobs, dabs: []const Dab, outside: f32, inside: f32) Allocator.Error!void {
        self.clearRetainingCapacity();
        var is_wide = false;
        for (dabs) |*dab| {
            const facing: FacingDab = .of(dab, clay.Surface{ .area = area, .jobs = jobs, .outside = outside, .inside = inside });
            try self.dabs.append(gpa, facing);
            is_wide = is_wide or facing.melting > 0;
        }
        if (!is_wide) return;
        self.origin = dabs[0].to;
        const leaves = area.leaves.items.len;
        try self.patches.resize(gpa, leaves);
        try self.first.ensureTotalCapacity(gpa, leaves);
        jobs.each(leaves, Area.PART, Gather{ .melt = self, .area = area, .outside = outside, .inside = inside });
        for (self.patches.items, 0..) |*patches, block| {
            self.first.appendAssumeCapacity(@intCast(self.blocks.items.len));
            try self.blocks.appendNTimes(gpa, @intCast(block), patches.count);
        }
        const count = self.blocks.items.len;
        inline for (.{ "near", "is_all", "ends", "means", "next", "pulls" }) |name| try @field(self, name).resize(gpa, count);
        jobs.each(count, PART, Meet{ .melt = self, .area = area });
        var end: u32 = 0;
        for (self.near.items, self.ends.items) |*near, *to| {
            for (near) |bits| end += @popCount(bits);
            to.* = end;
        }
        try self.links.resize(gpa, end);
        const passes: SpreadPasses = .of(self.dabs.items);
        jobs.each(count, PART, Weigh{ .melt = self, .area = area, .share = passes.share });
        for (0..passes.count) |_| {
            jobs.each(count, PART, Spread{ .melt = self });
            std.mem.swap(std.ArrayList(PatchSums), &self.means, &self.next);
        }
        jobs.each(count, PART, Settle{ .melt = self });
    }

    fn sumsAt(self: *const Melt, patch: usize) PatchSums {
        const block = self.blocks.items[patch];
        return self.patches.items[block].sums[patch - self.first.items[block]];
    }

    fn linksOf(self: *const Melt, patch: usize) []Link {
        return self.links.items[if (patch == 0) 0 else self.ends.items[patch - 1]..self.ends.items[patch]];
    }

    /// What a wide brush does to the voxels of a leaf, by rows.
    pub const Moves = struct {
        /// How far each voxel moves out, in voxels.
        shift: [64]Eight,
        /// How much the brush does at each voxel, from 0 to 1, as `smooth.weights`.
        weight: [64]Eight,
        /// How much of the mean around it each voxel takes, from 0 to 1.
        mean_weight: [64]Eight,
    };

    /// Returns what the brush does to the leaf of a block, after `find`. Only the rows
    /// with a bit in `rows` are defined. `wide` has the values of the leaf with a border,
    /// and `dabs` has those that may reach it.
    pub fn movesOf(self: *const Melt, area: *const Area, block: u32, wide: *const Area.Wide, rows: u64, dabs: []const FacingDab, strength: f32, outside: f32, inside: f32) Moves {
        const zero: Eight = @splat(0);
        const place = &area.leaves.items[block];
        var moves: Moves = undefined;
        var normals: [64][3]Eight = undefined;
        var weight: [64]Eight = undefined;
        // The rows in which something melts.
        var moved: u64 = 0;
        var left = rows;
        while (left != 0) : (left &= left - 1) {
            const row: usize = @ctz(left);
            const at = Area.rowOf(row);
            const value: Eight = wide[at..][0..8].*;
            // At an end of the band the values have no slope, and nothing moves.
            const is_in = (value < @as(Eight, @splat(outside))) & (value > @as(Eight, @splat(inside)));
            normals[row] = if (@reduce(.Or, is_in)) clay.normalOf(8, &Area.neighbors(wide, at)) else @splat(zero);
            const all, const own = weights(8, dabs, Area.placesOf(place.leaf, @splat(0), row), &normals[row]);
            weight[row] = @select(f32, is_in, own, zero);
            moves.shift[row] = zero;
            moves.weight[row] = all * @as(Eight, @splat(strength));
            // The mean around a voxel takes off what is rough from one voxel to the
            // next, but it makes round forms smaller. Where the brush melts, half of the
            // mean is enough.
            moves.mean_weight[row] = (all - weight[row] / @as(Eight, @splat(2))) * @as(Eight, @splat(strength));
            if (@reduce(.Or, weight[row] > zero)) moved |= @as(u64, 1) << @intCast(row);
        }
        if (moved == 0) return moves;
        // A voxel moves with the sheet that its foot is on, or with the only one.
        var sheets: Sheets = .init(self, &place.around);
        var sheet = sheets.next();
        const is_one = std.mem.allEqual(u8, &sheets.left, 0);
        while (sheet) |*own| : (sheet = sheets.next()) {
            const pulls = self.pullsOf(&place.around, own);
            left = moved;
            while (left != 0) : (left &= left - 1) {
                const row: usize = @ctz(left);
                const value: Eight = wide[Area.rowOf(row)..][0..8].*;
                const foot = footOf(8, .{ 0, 0, 0 }, Area.placesOf(@splat(0), @splat(0), row), value, &normals[row]);
                const here = if (is_one) weight[row] else @select(f32, self.isOn(&place.around, own, foot), weight[row], zero);
                if (!@reduce(.Or, here > zero)) continue;
                var pull: [9]Eight = undefined;
                const three: [3][12]f32 = .{ pulls[row][0], pulls[row][1], pulls[row][2] };
                for (&pull, three[0][0..9], three[1][0..9], three[2][0..9]) |*to, a, b, c| {
                    to.* = @as(Eight, @splat(a)) * BLEND[0] + @as(Eight, @splat(b)) * BLEND[1] + @as(Eight, @splat(c)) * BLEND[2];
                }
                const shift = shiftOf(8, here, strength, &pull, self.origin, Area.placesOf(place.leaf, @splat(0), row), value, &normals[row]);
                const goes_in = shift < zero;
                moves.shift[row] += if (@reduce(.Or, goes_in)) @select(f32, goes_in, shift * freeOf(8, thicknessAt(area, &place.around, foot, &normals[row], outside, inside), inside), shift) else shift;
            }
        }
        return moves;
    }

    /// Returns the pulls of a sheet for each row of a leaf, added up by BLEND along x and
    /// y. The three pulls of a row are left to add up along z. They are for the leaves
    /// below the row, at its height, and above it.
    fn pullsOf(self: *const Melt, around: *const [27]u32, sheet: *const [27]u8) [64][3]Pull {
        var box: [27]Pull = @splat(@splat(0));
        for (&box, around, sheet) |*to, near, patches| {
            var bits = patches;
            while (bits != 0) : (bits &= bits - 1) to.* += self.pulls.items[self.first.items[near] + @ctz(bits)];
        }
        var rows: [64][3]Pull = undefined;
        for (0..8) |x| {
            var plane: [9]Pull = undefined;
            for (&plane, box[0..9], box[9..18], box[18..27]) |*to, a, b, c| to.* = blended(x, a, b, c);
            for (0..8) |y| for (&rows[x * 8 + y], plane[0..3], plane[3..6], plane[6..9]) |*to, a, b, c| {
                to.* = blended(y, a, b, c);
            };
        }
        return rows;
    }

    /// Adds up the pulls of three leaves in a row by BLEND, for a voxel of the middle
    /// one.
    fn blended(voxel: usize, below: Pull, own: Pull, above: Pull) Pull {
        return below * @as(Pull, @splat(BLEND[0][voxel])) + own * @as(Pull, @splat(BLEND[1][voxel])) + above * @as(Pull, @splat(BLEND[2][voxel]));
    }

    /// Returns whether the voxel nearest to each foot is in a sheet. The feet are
    /// relative to the first voxel of the leaf in the middle of `around`.
    fn isOn(self: *const Melt, around: *const [27]u32, sheet: *const [27]u8, foot: [3]Eight) @Vector(8, bool) {
        const at = nearestTo(8, foot);
        var is_on: [8]bool = @splat(false);
        for (&is_on, @as([8]u32, at[0]), @as([8]u32, at[1]), @as([8]u32, at[2])) |*is, x, y, z| {
            const n = (x / 8 * 3 + y / 8) * 3 + z / 8;
            var bits = sheet[n];
            while (bits != 0) : (bits &= bits - 1) {
                const planes: [8]u64 = self.patches.items[around[n]].voxels[@ctz(bits)];
                if (planes[x % 8] >> @intCast(y % 8 * 8 + z % 8) & 1 == 1) is.* = true;
            }
        }
        return is_on;
    }

    /// Returns how thick the solid is under each foot, in voxels: the depth of the voxel
    /// that `belowOf` finds, minus its value. So the result is at most that depth plus
    /// the depth of the band.
    pub fn thicknessAt(area: *const Area, around: *const [27]u32, foot: [3]Eight, normal: *const [3]Eight, outside: f32, inside: f32) Eight {
        const at, const depth = belowOf(8, foot, normal);
        return depth - valuesAt(area, around, at, outside, inside);
    }

    /// Returns the values of eight voxels, which are counted as in `nearestTo`. `around`
    /// is the `Area.Place.around` of the leaf in the middle.
    pub fn valuesAt(area: *const Area, around: *const [27]u32, at: [3]@Vector(8, u32), outside: f32, inside: f32) Eight {
        var values: [8]f32 = undefined;
        for (&values, @as([8]u32, at[0]), @as([8]u32, at[1]), @as([8]u32, at[2])) |*to, x, y, z| to.* = switch (around[(x / 8 * 3 + y / 8) * 3 + z / 8]) {
            Area.OUTSIDE => outside,
            Area.INSIDE => inside,
            else => |near| area.values.items[near][(x % 8 * 8 + y % 8) * 8 + z % 8],
        };
        return values;
    }
};

/// Goes through the sheets in a leaf and the 26 around it. A sheet is a set of patches
/// there that are connected to each other, directly or through others of the set.
const Sheets = struct {
    melt: *const Melt,
    around: *const [27]u32,
    /// The patches that are in no sheet so far, with a bit for each.
    left: [27]u8,

    fn init(melt: *const Melt, around: *const [27]u32) Sheets {
        var self: Sheets = .{ .melt = melt, .around = around, .left = @splat(0) };
        for (&self.left, around) |*to, near| if (near < Area.INSIDE) {
            to.* = (@as(u8, 1) << @intCast(melt.patches.items[near].count)) - 1;
        };
        return self;
    }

    /// Returns the next sheet, or null after the last one. A sheet has a bit for each of
    /// its patches in each of the 27 leaves.
    fn next(self: *Sheets) ?[27]u8 {
        // Most leaves have one patch, which is connected to all patches around it.
        if (self.left[13] == 1 and self.melt.is_all.items[self.melt.first.items[self.around[13]]]) {
            defer self.left = @splat(0);
            return self.left;
        }
        // The patches of this sheet whose connections it still has to follow.
        var open: [27]u8 = @splat(0);
        for (&open, self.left) |*to, bits| {
            if (bits == 0) continue;
            to.* = bits & -%bits;
            break;
        } else return null;
        var sheet: [27]u8 = @splat(0);
        while (true) {
            const n = for (open, 0..) |bits, n| {
                if (bits != 0) break n;
            } else return sheet;
            const patch = @ctz(open[n]);
            open[n] &= open[n] - 1;
            sheet[n] |= @as(u8, 1) << @intCast(patch);
            self.left[n] &= ~sheet[n];
            for (self.melt.near.items[self.melt.first.items[self.around[n]] + patch], 0..) |bits, away| {
                if (bits != 0) if (stepped(n, away)) |to| {
                    open[to] |= bits & self.left[to];
                };
            }
        }
    }

    /// Returns the number of the leaf that is number `away` of those around leaf `n`, or
    /// null if it isn't one of the 27.
    fn stepped(n: usize, away: usize) ?usize {
        var out: usize = 0;
        for ([3]usize{ 9, 3, 1 }) |step| {
            const at = n / step % 3 + away / step % 3;
            if (at < 1 or at > 3) return null;
            out = out * 3 + at - 1;
        }
        return out;
    }
};

/// Finds the patches in each leaf, and their sums.
const Gather = struct {
    melt: *Melt,
    area: *const Area,
    outside: f32,
    inside: f32,

    pub fn run(self: Gather, _: usize, first: usize, end: usize) void {
        for (self.area.leaves.items[first..end], self.melt.patches.items[first..end], first..) |*place, *patches, block| {
            patches.count = 0;
            if (place.is_work) self.leaf(@intCast(block), place.leaf, patches);
        }
    }

    /// Finds the patches of the leaf of a block. `origin` is its first voxel, and
    /// `patches` has to be empty.
    fn leaf(self: Gather, block: u32, origin: [3]i32, patches: *Patches) void {
        const values = &self.area.values.items[block];
        for (0..64) |row| {
            if (@reduce(.Or, @abs(@as(Eight, values[row * 8 ..][0..8].*)) < @as(Eight, @splat(1)))) break;
        } else return;
        var buffer: [16]FacingDab = undefined;
        const dabs = redistance.dabsNear(FacingDab, self.melt.dabs.items, origin, 0, &buffer);
        if (dabs.len == 0) return;
        const ends: Area.Sides = .{ @splat(self.outside), @splat(self.inside) };
        var wide: Area.Wide = undefined;
        self.area.widen(self.area.values.items, block, &ends, &wide);
        const all, var left = self.sumsOver(&wide, dabs, origin, @splat(std.math.maxInt(u64)));
        while (@reduce(.Or, left != @as(Voxels, @splat(0)))) : (patches.count += 1) {
            const voxels = if (patches.count == Patches.MOST_PATCHES - 1) left else partOf(left);
            left &= ~voxels;
            const is_only = patches.count == 0 and @reduce(.And, left == @as(Voxels, @splat(0)));
            patches.voxels[patches.count] = voxels;
            patches.sums[patches.count] = if (is_only) all else self.sumsOver(&wide, dabs, origin, voxels)[0];
        }
    }

    /// Returns the sums of some voxels of a leaf, and which of these voxels count.
    fn sumsOver(self: Gather, wide: *const Area.Wide, dabs: []const FacingDab, origin: [3]i32, voxels: Voxels) struct { PatchSums, Voxels } {
        const zero: Eight = @splat(0);
        var lanes: [8]Eight = @splat(zero);
        var counts: [8]u64 = @splat(0);
        for (0..64) |row| {
            const at = Area.rowOf(row);
            const value: Eight = wide[at..][0..8].*;
            const byte: u6 = @intCast(row % 8 * 8);
            const is_wanted: @Vector(8, bool) = @bitCast(@as(u8, @truncate(@as([8]u64, voxels)[row / 8] >> byte)));
            if (!@reduce(.Or, (@abs(value) < @as(Eight, @splat(1))) & is_wanted)) continue;
            const sums = patchSumsOf(8, dabs, self.melt.origin, Area.placesOf(origin, @splat(0), row), value, &clay.normalOf(8, &Area.neighbors(wide, at)));
            // The sums get divided by the weight, so a voxel with a weight close to 0
            // doesn't count.
            const is_there = is_wanted & (sums[0] > @as(Eight, @splat(1e-6)));
            for (&lanes, sums) |*to, v| to.* += @select(f32, is_there, v, zero);
            counts[row / 8] |= @as(u64, @as(u8, @bitCast(is_there))) << byte;
        }
        var out: [8]f32 = @splat(0);
        for (&out, lanes) |*to, lane| for (@as([8]f32, lane)) |v| {
            to.* += v;
        };
        return .{ out, counts };
    }
};

/// Finds which patches are connected. In the leaves that share a side with its own, a
/// patch is connected to the patches that touch it. In the leaves across an edge or a
/// corner, it is connected to those that touch a connected patch of a leaf in between.
const Meet = struct {
    melt: *Melt,
    area: *const Area,

    pub fn run(self: Meet, _: usize, first: usize, end: usize) void {
        for (first..end) |patch| {
            const block = self.melt.blocks.items[patch];
            const own = &self.melt.patches.items[block];
            const around = &self.area.leaves.items[block].around;
            const near = &self.melt.near.items[patch];
            near.* = @splat(0);
            near[13] = @as(u8, 1) << @intCast(patch - self.melt.first.items[block]);
            var is_all = own.count == 1;
            for (ORDER) |n| {
                if (around[n] >= Area.INSIDE) continue;
                const patches = &self.melt.patches.items[around[n]];
                for (patches.voxels[0..patches.count], 0..) |voxels, i| {
                    if (self.isNext(around, near, n, voxels)) near[n] |= @as(u8, 1) << @intCast(i);
                }
                is_all = is_all and @popCount(near[n]) == patches.count;
            }
            self.melt.is_all.items[patch] = is_all;
        }
    }

    /// Returns whether voxels of leaf `n` touch a patch of `near` in a leaf that is one
    /// step nearer to the middle.
    fn isNext(self: Meet, around: *const [27]u32, near: *const [27]u8, n: usize, voxels: Voxels) bool {
        for ([3]usize{ 9, 3, 1 }, 0..) |step, axis| {
            const at = n / step % 3;
            if (at == 1) continue;
            const from = if (at == 0) n + step else n - step;
            var bits = near[from];
            while (bits != 0) : (bits &= bits - 1) {
                const others = self.melt.patches.items[around[from]].voxels[@ctz(bits)];
                if (if (at == 0) isTouching(voxels, others, axis) else isTouching(others, voxels, axis)) return true;
            }
        }
        return false;
    }

    /// The leaves around a leaf: first those that share a side with it, then those across
    /// an edge, and then those across a corner. `isNext` uses what is known of the ones
    /// before.
    const ORDER: [26]u8 = order: {
        var out: [26]u8 = undefined;
        var count = 0;
        for (1..4) |axes| for (0..27) |n| {
            if (@as(usize, @intFromBool(n / 9 != 1)) + @intFromBool(n / 3 % 3 != 1) + @intFromBool(n % 3 != 1) != axes) continue;
            out[count] = n;
            count += 1;
        };
        break :order out;
    };
};

/// Turns the sums of each patch into means, and finds its links.
const Weigh = struct {
    melt: *Melt,
    area: *const Area,
    /// The `share` of the `SpreadPasses`.
    share: f32,

    pub fn run(self: Weigh, _: usize, first: usize, end: usize) void {
        for (first..end) |patch| {
            const own = meanOf(self.melt.sumsAt(patch));
            self.melt.means.items[patch] = own;
            const links = self.melt.linksOf(patch);
            var count: usize = 0;
            var all: f32 = 0;
            for (self.area.leaves.items[self.melt.blocks.items[patch]].around, self.melt.near.items[patch]) |near, patches| {
                var bits = patches;
                while (bits != 0) : (bits &= bits - 1) {
                    const other = self.melt.first.items[near] + @ctz(bits);
                    const sums = self.melt.sumsAt(other);
                    var squared: f32 = 0;
                    for (@as([8]f32, own)[1..4], @as([8]f32, meanOf(sums))[1..4]) |a, b| squared += (a - b) * (a - b);
                    links[count] = .{ .patch = other, .share = nearness(squared) * sums[0] };
                    all += links[count].share;
                    count += 1;
                }
            }
            for (links) |*link| {
                link.share *= self.share / all;
                if (link.patch == patch) link.share += 1 - self.share;
            }
        }
    }

    fn meanOf(sums: PatchSums) PatchSums {
        return sums / @as(PatchSums, @splat(sums[0]));
    }
};

/// Runs a pass that spreads the means. Each patch gets the mean of those that it is
/// linked to, by their shares.
const Spread = struct {
    melt: *Melt,

    pub fn run(self: Spread, _: usize, first: usize, end: usize) void {
        for (self.melt.next.items[first..end], first..) |*to, patch| {
            var sum: PatchSums = @splat(0);
            for (self.melt.linksOf(patch)) |link| sum += self.melt.means.items[link.patch] * @as(PatchSums, @splat(link.share));
            to.* = sum;
        }
    }
};

/// Finds the pull of each patch.
const Settle = struct {
    melt: *Melt,

    pub fn run(self: Settle, _: usize, first: usize, end: usize) void {
        for (self.melt.pulls.items[first..end], self.melt.means.items[first..end], first..) |*pull, means, patch| pull.* = pullOf(self.melt.sumsAt(patch), means);
    }
};

const Model = @import("../model.zig").Model;
const Op = @import("../model.zig").Op;
const Shape = @import("../solid.zig").Shape;

/// A solid to use a smooth brush on.
const Piece = struct {
    model: Model,

    fn init(shapes: []const Shape) !Piece {
        var self: Piece = .{ .model = try .create(testing.allocator, .u16, 3) };
        errdefer self.model.deinit();
        for (shapes) |*shape| try self.combine(shape, .@"union");
        return self;
    }

    fn combine(self: *Piece, shape: *const Shape, op: Op) !void {
        try self.model.combineShape(shape, @splat(0), op, 0);
    }

    /// Makes a wall with its front at 0, and a ridge on it every `apart` voxels.
    fn ridges(apart: f32) !Piece {
        var shapes: [12]Shape = undefined;
        shapes[0] = .box(.{ 0, 0, -12 }, .{ 60, 60, 12 }, 0);
        for (shapes[1..], 0..) |*shape, i| {
            const x = (@as(f32, @floatFromInt(i)) - 5) * apart;
            shape.* = .capsule(.{ x, -60, -3 }, .{ x, 60, -3 }, 6);
        }
        return init(&shapes);
    }

    fn deinit(self: *Piece) void {
        self.model.deinit();
    }

    /// Holds a smooth brush at one point for some calls.
    fn rub(self: *Piece, at: [3]f32, radius: f32, strength: f32, calls: usize) !void {
        for (0..calls) |_| try any_brush.stroke(&self.model, .{ .kind = .smooth, .strength = strength }, &.{.{ .from = at, .to = at, .radius = radius }});
    }

    /// Returns how far the surface is from a point along a ray.
    fn along(self: *const Piece, from: [3]f32, way: [3]f32) !f32 {
        return (try self.model.trace(from, way, 1000, .now)).?.distance;
    }

    fn heightAt(self: *const Piece, x: f32, y: f32) !f32 {
        return 100 - try self.along(.{ x, y, 100 }, .{ 0, 0, -1 });
    }

    /// Returns how much higher the ridge in the middle is than the grooves next to it.
    fn heightOfRidge(self: *const Piece, apart: f32) !f32 {
        return try self.heightAt(0, 0) - (try self.heightAt(apart / 2, 0) + try self.heightAt(-apart / 2, 0)) / 2;
    }

    fn valueAt(self: *const Piece, at: [3]i32) f32 {
        var accessor: picovdb.Accessor = .init(&self.model.file, &self.model.file.grids.items[0]);
        return accessor.getValue(at);
    }
};

test "the wider a brush is, the more it melts, without a jump" {
    const apart = 20;
    var last: f32 = undefined;
    for ([_]f32{ 11, 12, 13, 16, 20, 24 }, 0..) |radius, i| {
        var piece: Piece = try .ridges(apart);
        defer piece.deinit();
        const before = try piece.heightOfRidge(apart);
        try testing.expect(before > 2.5);
        try piece.rub(@splat(0), radius, 1, 12);
        const left = try piece.heightOfRidge(apart) / before;
        // The narrowest brush hardly changes the ridges, and the widest leaves nearly
        // nothing of them.
        if (i == 0) try testing.expect(left > 0.7);
        if (i == 1 or i == 2) try testing.expect(left < last + 0.01 and last - left < 0.08);
        if (i > 2) try testing.expect(left < last);
        if (i == 5) try testing.expect(@abs(left) < 0.12);
        last = left;
    }
    // Ridges twice as far apart need a wider brush.
    var others: [2]f32 = undefined;
    for (&others, [_]f32{ 24, 50 }) |*left, radius| {
        var piece: Piece = try .ridges(2 * apart);
        defer piece.deinit();
        const before = try piece.heightOfRidge(2 * apart);
        try piece.rub(@splat(0), radius, 1, 20);
        left.* = try piece.heightOfRidge(2 * apart) / before;
    }
    try testing.expect(others[0] > 0.3 and @abs(others[1]) < 0.15);
}

test "half the strength takes about twice the time" {
    const apart = 20;
    var left: [2]f32 = undefined;
    for (&left, [_]f32{ 0.5, 0.25 }, [_]usize{ 3, 6 }) |*to, strength, calls| {
        var piece: Piece = try .ridges(apart);
        defer piece.deinit();
        const before = try piece.heightOfRidge(apart);
        try piece.rub(@splat(0), 34, strength, calls);
        to.* = try piece.heightOfRidge(apart) / before;
    }
    try testing.expect(left[0] > 0.2 and left[0] < 0.7);
    try testing.expectApproxEqAbs(left[0], left[1], 0.1);
}

test "a patch goes nowhere on a wall, a ball or a cylinder, and not up beside an edge" {
    var prng: std.Random.DefaultPrng = .init(4);
    const random = prng.random();
    // A wall, or the top of a cylinder or a ball with a radius of 40.
    const Round = struct {
        /// 1 for each axis that it bends along: none for a wall, one for a cylinder,
        /// and two for a ball.
        bends: [2]f32,
        /// Whether the surface falls at 45 degrees from x = 8 on.
        falls: bool = false,

        /// Returns the sums of a square part of the surface.
        fn sumsOf(self: @This(), middle: [2]f32, half: f32) PatchSums {
            var sums: PatchSums = @splat(0);
            for (0..400) |n| {
                const at = [2]f32{ middle[0] + half * ((@as(f32, @floatFromInt(n / 20)) + 0.5) / 10 - 1), middle[1] + half * ((@as(f32, @floatFromInt(n % 20)) + 0.5) / 10 - 1) };
                const away = [2]f32{ at[0] * self.bends[0], at[1] * self.bends[1] };
                const radius = 40;
                const down = @sqrt(radius * radius - away[0] * away[0] - away[1] * away[1]);
                var place = [3]f32{ at[0], at[1], down };
                var normal = [3]f32{ away[0] / radius, away[1] / radius, down / radius };
                if (self.falls and at[0] > 8) {
                    place[2] -= at[0] - 8;
                    normal = .{ @sqrt(0.5), 0, @sqrt(0.5) };
                }
                sums += .{ 1, place[0], place[1], place[2], normal[0], normal[1], normal[2], place[0] * normal[0] + place[1] * normal[1] + place[2] * normal[2] };
            }
            return sums;
        }
    };
    for (0..20) |_| for ([_][2]f32{ .{ 0, 0 }, .{ 1, 0 }, .{ 1, 1 } }) |bends| {
        const round: Round = .{ .bends = bends };
        const middle = [2]f32{ 20 * random.float(f32) - 10, 20 * random.float(f32) - 10 };
        const around = round.sumsOf(@splat(0), 15);
        const pull = pullOf(round.sumsOf(middle, 4), around / @as(PatchSums, @splat(around[0])));
        try testing.expectApproxEqAbs(0, pull[1] / pull[0], 1e-3);
        // The voxels near the patch don't move either, at any distance from the
        // surface.
        const radius = 40;
        const value = 4 * random.float(f32) - 2;
        var normal: [3]@Vector(1, f32) = .{ .{bends[0] * middle[0] / radius}, .{bends[1] * middle[1] / radius}, undefined };
        normal[2] = @sqrt(@as(@Vector(1, f32), @splat(1)) - normal[0] * normal[0] - normal[1] * normal[1]);
        var at: [3]@Vector(1, f32) = .{ .{middle[0]}, .{middle[1]}, normal[2] * @as(@Vector(1, f32), @splat(radius)) };
        for (&at, normal) |*v, along| v.* += along * @as(@Vector(1, f32), @splat(value));
        var pulls: [9]@Vector(1, f32) = undefined;
        for (&pulls, @as([12]f32, pull)[0..9]) |*to, v| to.* = .{v};
        try testing.expectApproxEqAbs(0, shiftOf(1, .{1}, 1, &pulls, @splat(0), at, .{value}, &normal)[0], 1e-3);
    };
    const edge: Round = .{ .bends = .{ 0, 0 }, .falls = true };
    const around = edge.sumsOf(@splat(0), 15);
    for (0..5) |i| {
        const pull = pullOf(edge.sumsOf(.{ @as(f32, @floatFromInt(i)) * 2 - 6, 0 }, 4), around / @as(PatchSums, @splat(around[0])));
        try testing.expect(pull[1] <= 0);
    }
}

test "a slope counts for as much as the brush sees of it" {
    const dab: Dab = .{ .from = @splat(0), .to = @splat(0), .radius = 50 };
    const dabs = [1]FacingDab{.{ .dab = dab, .up = .{ 0, 0, 1 }, .melting = 1 }};
    for ([_][2]f32{ .{ 0, 1 }, .{ 0.6, 0.8 }, .{ 0.8, 0.6 }, .{ 1, 0 }, .{ 0.6, -0.8 } }) |way| {
        const normal = [3]@Vector(1, f32){ .{way[0]}, .{0}, .{way[1]} };
        const sums = patchSumsOf(1, &dabs, @splat(0), .{ .{3}, .{4}, .{5} }, .{0.25}, &normal);
        try testing.expectApproxEqAbs(0.75 * @max(way[1], 0), sums[0][0], 1e-6);
        try testing.expectApproxEqAbs(sums[0][0] * (3 - 0.25 * way[0]), sums[1][0], 1e-6);
        try testing.expectApproxEqAbs(sums[0][0] * (3 * way[0] + 5 * way[1] - 0.25), sums[7][0], 1e-6);
    }
}

test "a ball stays round and as large under a brush that is held still" {
    const radius = 60;
    var piece: Piece = try .init(&.{.sphere(@splat(0), radius)});
    defer piece.deinit();
    try piece.rub(.{ 0, 0, radius }, 30, 1, 30);
    var last: f32 = 0;
    for (0..12) |i| {
        // From the middle of the brush to past its end.
        const angle = @as(f32, @floatFromInt(i)) * 0.05;
        const way = [3]f32{ @sin(angle), 0, @cos(angle) };
        const off = 100 - try piece.along(.{ 100 * way[0], 0, 100 * way[2] }, .{ -way[0], 0, -way[2] }) - radius;
        // The mean around each voxel alone would take off 30 * 0.5 / 60 voxels.
        try testing.expect(@abs(off) < 0.2);
        if (i > 0) try testing.expect(@abs(off - last) < 0.05);
        last = off;
    }
    try testing.expectApproxEqAbs(0, last, 0.01);
}

test "a ball much smaller than the brush stays round and gets no folds" {
    const radius = 14;
    var piece: Piece = try .init(&.{.sphere(.{ 0.3, 0.2, 0 }, radius)});
    defer piece.deinit();
    try piece.rub(.{ 0.3, 0.2, radius }, 100, 1, 25);
    for (0..16) |i| {
        // On circles around the line from the middle of the ball to the brush.
        const angle = @as(f32, @floatFromInt(i)) * 0.1;
        var low: f32 = radius;
        var high: f32 = 0;
        for (0..12) |k| {
            const turn = @as(f32, @floatFromInt(k)) * std.math.tau / 12;
            const way = [3]f32{ @sin(angle) * @cos(turn), @sin(angle) * @sin(turn), @cos(angle) };
            const away = 100 - try piece.along(.{ 0.3 + 100 * way[0], 0.2 + 100 * way[1], 100 * way[2] }, .{ -way[0], -way[1], -way[2] });
            low = @min(low, away);
            high = @max(high, away);
        }
        try testing.expect(low > 0.9 * @as(f32, radius) and high < radius + 0.1);
        try testing.expect(high - low < 0.15);
    }
}

test "it makes no difference how a piece lies on the leaves" {
    const apart = 20;
    for ([_]f32{ 34, 70 }) |radius| {
        var least: [9]f32 = @splat(std.math.inf(f32));
        var most: [9]f32 = @splat(-std.math.inf(f32));
        for (0..8) |i| {
            const by = [3]f32{ @floatFromInt(i * 3 % 8), @floatFromInt(i * 5 % 8), @floatFromInt(i) };
            var piece: Piece = try .init(&.{ .box(.{ by[0], by[1], by[2] - 12 }, .{ 50, 50, 12 }, 0), .capsule(.{ by[0], by[1] - 50, by[2] - 3 }, .{ by[0], by[1] + 50, by[2] - 3 }, 6), .capsule(.{ by[0] + apart, by[1] - 50, by[2] - 3 }, .{ by[0] + apart, by[1] + 50, by[2] - 3 }, 6) });
            defer piece.deinit();
            try piece.rub(by, radius, 1, 16);
            for (&least, &most, 0..) |*low, *high, x| {
                const height = try piece.heightAt(by[0] + @as(f32, @floatFromInt(x)) * 5 - 20, by[1]) - by[2];
                low.* = @min(low.*, height);
                high.* = @max(high.*, height);
            }
        }
        for (least, most) |low, high| try testing.expect(high - low < 0.25);
    }
}

test "no step or fold shows where one leaf ends" {
    // A wide, low dome on a wall. The leaves around it move by different amounts, and
    // nothing in it bends much.
    var piece: Piece = try .init(&.{ .box(.{ 0, 0, -12 }, .{ 60, 60, 12 }, 0), .sphere(.{ 0, 0, -76 }, 80) });
    defer piece.deinit();
    try piece.rub(@splat(0), 40, 1, 12);
    var heights: [64]f32 = undefined;
    for (&heights, 0..) |*height, i| height.* = try piece.heightAt(@as(f32, @floatFromInt(i)) - 32, 3);
    // How much the bend of the surface changes from one voxel to the next.
    var worst: f32 = 0;
    for (heights[0..61], heights[1..62], heights[2..63], heights[3..]) |a, b, c, d| worst = @max(worst, @abs(d - 3 * c + 3 * b - a));
    try testing.expect(worst < 0.012);
}

test "a flat top narrower than the brush keeps from rising" {
    for ([_]f32{ 0, 12 }) |by| {
        var piece: Piece = try .init(&.{.box(.{ 0, 0, -30 }, .{ 20, 50, 30 }, 0)});
        defer piece.deinit();
        for (0..6) |_| {
            // The brush is held on the middle, or rubbed to and fro.
            for (0..5) |k| try piece.rub(.{ by * @as(f32, @floatFromInt(k % 2)), 0, 0 }, 50, 1, 1);
            var highest: f32 = -100;
            for (0..19) |x| highest = @max(highest, try piece.heightAt(@as(f32, @floatFromInt(x)) - 9, 0));
            try testing.expect(highest < 0.5);
        }
    }
}

test "a pipe and an arch stay whole under a brush that is much wider" {
    const radius = 20;
    const wall = 6;
    for ([_]bool{ false, true }) |has_floor| {
        var piece: Piece = try .init(&.{.cylinder(.{ 0, -40, -radius }, .{ 0, 40, -radius }, radius)});
        defer piece.deinit();
        try piece.combine(&.cylinder(.{ 0, -50, -radius }, .{ 0, 50, -radius }, radius - wall), .subtract);
        if (has_floor) try piece.combine(&.box(.{ 0, 0, -radius - 10 }, .{ 60, 60, 10 }, 0), .@"union");
        try piece.rub(@splat(0), 60, 1, 30);
        for (0..9) |i| {
            const x = @as(f32, @floatFromInt(i)) * 2 - 8;
            const top = try piece.heightAt(x, 0);
            const inside = try piece.along(.{ x, 0, -12 }, .{ 0, 0, 1 }) - 12;
            try testing.expect(top - inside > THIN - 0.5);
        }
    }
}

test "a long dab over a thin wall that bends moves the side that it is on" {
    const radius = 40;
    const thickness = 4;
    var piece: Piece = try .init(&.{ .cylinder(.{ 0, -40, -radius }, .{ 0, 40, -radius }, radius), .capsule(.{ 0, -40, -1 }, .{ 0, 40, -1 }, 4) });
    defer piece.deinit();
    try piece.combine(&.cylinder(.{ 0, -50, -radius }, .{ 0, 50, -radius }, radius - thickness), .subtract);
    const x = 18;
    const z = @sqrt(@as(f32, radius * radius - x * x)) - radius;
    // The middle of the dab is beyond the wall.
    try testing.expect(z < -thickness);
    for (0..15) |_| try any_brush.stroke(&piece.model, .{ .kind = .smooth, .strength = 1 }, &.{.{ .from = .{ -x, 0, z }, .to = .{ x, 0, z }, .radius = 36 }});
    try testing.expect(try piece.heightAt(0, 0) < 1);
    try testing.expectApproxEqAbs(radius - thickness, try piece.along(.{ 0, 0, -radius }, .{ 0, 0, 1 }), 0.3);
}

test "nothing shows on a floor where something above it ends" {
    var piece: Piece = try .init(&.{ .box(.{ 0, 0, -10 }, .{ 50, 50, 10 }, 0), .capsule(.{ 0, -50, -3 }, .{ 0, 50, -3 }, 6), .box(.{ 0, 30, 20 }, .{ 50, 30, 4 }, 0) });
    defer piece.deinit();
    try piece.rub(@splat(0), 40, 1, 8);
    // Along the ridge, from outside the upper box to under it.
    var heights: [40]f32 = undefined;
    for (&heights, 0..) |*height, i| height.* = 10 - try piece.along(.{ 0, @as(f32, @floatFromInt(i)) - 19.5, 10 }, .{ 0, 0, -1 });
    try testing.expect(heights[19] < 2);
    for (heights[0..39], heights[1..]) |a, b| try testing.expect(@abs(a - b) < 0.1);
}

test "a brush that is much larger than the solid takes no longer" {
    const radius = 20;
    for ([_]f32{ 1e3, 1e6 }) |size| {
        var piece: Piece = try .init(&.{.sphere(@splat(0), radius)});
        defer piece.deinit();
        try testing.expect(SpreadPasses.of(&.{.{ .dab = .{ .from = @splat(0), .to = @splat(0), .radius = size } }}).count <= SpreadPasses.MOST_PASSES);
        try piece.rub(.{ 0, 0, radius }, size, 1, 2);
        try testing.expectApproxEqAbs(radius, try piece.heightAt(0, 0), 0.1);
    }
}

test "a solid gives way the more the thicker it is, and not at all if it is thin" {
    for ([_]f32{ 1, 3 }) |band| for (2..16) |i| {
        const thickness: f32 = @floatFromInt(i);
        // The surface is between two voxels, and the wall faces along an axis.
        const normal = [3]@Vector(1, f32){ .{0}, .{0}, .{1} };
        const foot = [3]@Vector(1, f32){ .{3}, .{3}, .{5.3} };
        const at, const depth = belowOf(1, foot, &normal);
        try testing.expectEqual([3]@Vector(1, u32){ .{11}, .{11}, .{9} }, at);
        try testing.expectApproxEqAbs(4.3, depth[0], 1e-5);
        const value = std.math.clamp(@max(-depth[0], depth[0] - thickness), -band, band);
        const free = freeOf(1, depth - @Vector(1, f32){value}, -band)[0];
        if (thickness <= THIN) try testing.expectEqual(0, free) else if (thickness >= THIN + 2) try testing.expectEqual(1, free) else try testing.expect(free > 0);
    };
}

test "only the side of a wall that the brush is on moves" {
    for ([_]f32{ 4, 8, 12 }) |thickness| {
        var piece: Piece = try .init(&.{ .box(.{ 0, 0, -thickness / 2 }, .{ 60, 60, thickness / 2 }, 0), .capsule(.{ 0, -60, -1 }, .{ 0, 60, -1 }, 3) });
        defer piece.deinit();
        const before = try piece.heightAt(0, 0);
        try piece.rub(@splat(0), 34, 1, 20);
        try testing.expect(try piece.heightAt(0, 0) < 0.3 * before);
        for (0..9) |i| try testing.expectApproxEqAbs(100 - thickness, try piece.along(.{ @as(f32, @floatFromInt(i)) * 3, 0, -100 }, .{ 0, 0, 1 }), 0.05);
    }
}

test "a wall and what is close behind it stay apart" {
    for ([_]f32{ 4, 8, 12 }) |thickness| for ([_]f32{ 0, 4 }) |by| {
        const gap = 4;
        var piece: Piece = try .init(&.{
            .box(.{ 0, 0, by - thickness / 2 }, .{ 60, 60, thickness / 2 }, 0),
            .capsule(.{ 0, -60, by - 1 }, .{ 0, 60, by - 1 }, 3),
            .box(.{ 0, 0, by - thickness - gap - 10 }, .{ 60, 60, 10 }, 0),
        });
        defer piece.deinit();
        const before = try piece.heightAt(0, 0) - by;
        try piece.rub(.{ 0, 0, by }, 34, 1, 20);
        try testing.expect(try piece.heightAt(0, 0) - by < 0.5 * before);
        // The front of the wall, then both sides of the gap from its middle.
        const middle = by - thickness - gap / 2;
        for ([_]f32{ 0, 10, 20 }) |x| {
            try testing.expect(try piece.heightAt(x, 0) > by - 0.5);
            try testing.expectApproxEqAbs(gap / 2, try piece.along(.{ x, 0, middle }, .{ 0, 0, -1 }), 0.05);
            try testing.expectApproxEqAbs(gap / 2, try piece.along(.{ x, 0, middle }, .{ 0, 0, 1 }), 0.05);
        }
    };
}

test "a finger thinner than the brush keeps its length" {
    var piece: Piece = try .init(&.{.capsule(.{ -80, 0, -8 }, .{ 20, 0, -8 }, 8)});
    defer piece.deinit();
    try piece.rub(@splat(0), 40, 1, 30);
    try testing.expect(try piece.along(.{ 100, 0, -8 }, .{ -1, 0, 0 }) < 75);
    // The finger gets a bit thinner, and stays whole.
    for (0..20) |i| {
        const x = @as(f32, @floatFromInt(i)) * 4 - 56;
        const top = try piece.heightAt(x, 0);
        const bottom = try piece.along(.{ x, 0, -100 }, .{ 0, 0, 1 }) - 100;
        try testing.expect(top - bottom > 12 and top < 0.1);
    }
}

test "what a wide brush leaves are distances, and nothing past its end changes" {
    const apart = 20;
    var piece: Piece = try .ridges(apart);
    defer piece.deinit();
    const count = 100;
    const before = try testing.allocator.alloc(f32, count * count);
    defer testing.allocator.free(before);
    // A slice across the ridges, at y = 0.
    const slice = struct {
        fn at(n: usize) [3]i32 {
            return .{ @as(i32, @intCast(n / count)) - count / 2, 0, @as(i32, @intCast(n % count)) - count / 2 };
        }
    };
    for (before, 0..) |*value, n| value.* = piece.valueAt(slice.at(n));
    const radius = 34;
    try piece.rub(@splat(0), radius, 1, 15);
    var worst: f32 = 0;
    for (before, 0..) |was, n| {
        const at = slice.at(n);
        const value = piece.valueAt(at);
        const away = @sqrt(@as(f32, @floatFromInt(at[0] * at[0] + at[2] * at[2])));
        if (away > radius + smooth.REACH) try testing.expectEqual(was, value);
        if (away > radius - 4 or @abs(value) > 2 or at[2] < -10) continue;
        var squared: f32 = 0;
        for (0..3) |axis| {
            var above = at;
            var below = at;
            above[axis] += 1;
            below[axis] -= 1;
            const rise = (piece.valueAt(above) - piece.valueAt(below)) / 2;
            squared += rise * rise;
        }
        worst = @max(worst, @abs(@sqrt(squared) - 1));
    }
    try testing.expect(worst < 0.1);
}
