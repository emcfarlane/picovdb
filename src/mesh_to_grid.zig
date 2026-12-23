//! Makes grids of distances from triangle meshes. Everything is in voxels.
//!
//!   1. Find the leaves that get values, and the triangles that are within a
//!      voxel of each.
//!   2. Measure how far the voxels are from those triangles. This gives all
//!      distances up to a voxel.
//!   3. Pass the nearest triangles on to the voxels further out, one voxel at a
//!      time, until no voxel finds a nearer one. Now and then the nearest one
//!      doesn't get to a voxel, which then has the distance of another. That
//!      was off by less than 0.3 in all that was compared.
//!   4. Count how often the line down from each voxel crosses the mesh. It is
//!      inside if that is odd, so the mesh has to be closed.
//!
//! Most of the work is done leaf by leaf, side by side. What a leaf gets is the
//! same with any number of threads, as a pass reads nothing that it changes.

const std = @import("std");
const testing = std.testing;
const Allocator = std.mem.Allocator;
const picovdb = @import("picovdb.zig");
const regions = @import("regions.zig");
const Jobs = @import("jobs.zig").Jobs;
const Area = @import("area.zig").Area;
const Block = @import("area.zig").Block;
const Eight = @import("area.zig").Eight;
const Codec = @import("codec.zig").Codec;
const Planes = @import("codec.zig").Planes;
const nearest = @import("nearest.zig");
const Marks = nearest.Marks;
const NONE = nearest.NONE;
const Points = nearest.Points;
const lesser = picovdb.lesser;
const greater = picovdb.greater;

/// Widest supported narrow band, in voxels.
pub const MAX_HALF_WIDTH: f32 = 1024;

pub const Options = struct {
    /// World units per voxel.
    voxel_size: f32,
    /// Narrow band half-width in voxels.
    half_width: f32 = picovdb.LEVEL_SET_HALF_WIDTH,
    format: picovdb.Format = .f32,
    /// The name of the grid in its file.
    name: []const u8 = "",
};

pub const Stats = struct {
    active_voxels: u64,
    surface_voxels: u64,
    leaf_count: u32,
    lower_count: u32,
    upper_count: u32,
    index_bounds_min: [3]i32,
    index_bounds_max: [3]i32,
};

pub const Error = error{
    EmptyMesh,
    NoActiveVoxels,
    NonFiniteVertex,
    /// A vertex lies more than MAX_INDEX_COORD voxels from the origin.
    VertexOutOfRange,
    /// A triangle references a vertex that does not exist.
    TriangleIndexOutOfRange,
} || picovdb.Builder.Error;

/// Largest vertex coordinate in voxels: well inside i32 once dilated by the
/// band, and still sub-voxel precise in f32.
const MAX_INDEX_COORD: f32 = 1 << 22;

/// Up to here all distances are measured, in voxels.
const NEAR: f32 = 1;

/// Adds a mesh to a file as a grid. Vertices are xyz triples in world units,
/// triangles are vertex index triples. Jobs that run side by side allocate too,
/// so `gpa` has to allow that. After an error the file is as it was.
pub fn meshToGrid(gpa: Allocator, jobs: Jobs, file: *picovdb.File, vertices: []const f32, triangles: []const u32, opts: Options) Error!Stats {
    var import: Import = undefined;
    try import.init(gpa, jobs, vertices, triangles, opts);
    defer import.deinit();
    try import.measure();
    return import.finish(file);
}

/// The way from a mesh to a grid. `measure` can be left to a kernel: fill.zig hands
/// out what it needs, and puts the squares of the distances in the area.
pub const Import = struct {
    gpa: Allocator,
    jobs: Jobs,
    opts: Options,
    mesh: Mesh,
    /// All leaves that get values.
    area: Area = .{},
    close: Close,
    columns: Columns,

    pub fn init(self: *Import, gpa: Allocator, jobs: Jobs, vertices: []const f32, triangles: []const u32, opts: Options) Error!void {
        if (triangles.len < 3 or vertices.len < 9) return error.EmptyMesh;
        std.debug.assert(opts.voxel_size > 0 and std.math.isFinite(opts.voxel_size));
        std.debug.assert(opts.half_width > 0 and opts.half_width <= MAX_HALF_WIDTH);
        self.* = .{ .gpa = gpa, .jobs = jobs, .opts = opts, .mesh = try .init(vertices, triangles, opts.voxel_size), .close = undefined, .columns = undefined };
        errdefer self.area.deinit(gpa);
        self.close = try .init(gpa, jobs, &self.area, &self.mesh, opts.half_width);
        errdefer self.close.deinit(gpa);
        self.columns = try .init(gpa, jobs, &self.mesh);
        errdefer self.columns.deinit(gpa);
        try self.reserve(&self.area.values);
    }

    pub fn deinit(self: *Import) void {
        self.area.deinit(self.gpa);
        self.close.deinit(self.gpa);
        self.columns.deinit(self.gpa);
    }

    fn reserve(self: *Import, blocks: *std.ArrayList(Block)) Allocator.Error!void {
        try blocks.ensureTotalCapacityPrecise(self.gpa, self.area.leaves.items.len);
        blocks.items.len = self.area.leaves.items.len;
    }

    /// Up to here all distances are measured.
    pub fn near(self: *const Import) f32 {
        return @min(NEAR, self.opts.half_width);
    }

    /// Takes the squares of the distances of a leaf.
    pub fn take(self: *Import, leaf: [3]i32, squares: *const Block) void {
        const block = self.area.blockAt(leaf);
        self.area.findAround(&self.area.leaves.items[block], &self.columns);
        self.area.values.items[block] = squares.*;
    }

    pub fn measure(self: *Import) Error!void {
        try self.reserve(&self.area.next);
        const marks = try self.gpa.alloc(Marks, self.area.leaves.items.len);
        defer self.gpa.free(marks);
        self.jobs.each(marks.len, Area.PART, Measure{ .mesh = &self.mesh, .area = &self.area, .marks = marks, .close = &self.close, .columns = &self.columns, .near = self.near() });
        try nearest.passOn(self.gpa, self.jobs, &self.area, marks, @splat(0), Nearby{ .mesh = &self.mesh, .furthest = self.opts.half_width * self.opts.half_width });
    }

    /// Adds the grid to a file.
    pub fn finish(self: *Import, file: *picovdb.File) Error!Stats {
        const gpa = self.gpa;
        const jobs = self.jobs;
        const area = &self.area;
        const before = file.*; // for the sizes of its arrays
        errdefer file.takeBack(gpa, &before);
        try self.reserve(&area.next); // for what is stored
        const parts = try regions.partsOf(gpa, area.regions.keys());
        defer regions.free(gpa, parts);
        const planes = try gpa.alloc(Planes, area.leaves.items.len);
        defer gpa.free(planes);
        var builder: picovdb.Builder = try .init(gpa, file, .distance(self.opts.format, self.opts.half_width), undefined, undefined);
        switch (self.opts.format) {
            _ => unreachable,
            inline else => |f| {
                jobs.each(planes.len, Area.PART, Pack(f){ .codec = .init(&builder.grid), .area = area, .columns = &self.columns, .planes = planes });
                jobs.each(parts.len, 1, Fill(f){ .gpa = gpa, .area = area, .columns = &self.columns, .planes = planes, .parts = parts });
            },
        }
        const box = try regions.boxOf(parts);
        if (box.min[0] > box.max[0]) return error.NoActiveVoxels;
        builder.grid.bounds_min = box.min;
        builder.grid.bounds_max = box.max;
        area.clearAndFree(gpa); // the parts have copies
        try regions.join(&builder, parts, &self.columns);
        try builder.finish(self.opts.name);

        var active: u64 = 0;
        for (parts) |*part| active += part.active;
        return .{
            .active_voxels = active,
            .surface_voxels = builder.surface,
            .leaf_count = @intCast(file.leaves.items.len - before.leaves.items.len),
            .lower_count = @intCast(file.lowers.items.len - before.lowers.items.len),
            .upper_count = builder.grid.upper_count,
            .index_bounds_min = box.min,
            .index_bounds_max = box.max,
        };
    }
};

/// The corners of a triangle in voxels.
const Triangle = [3][3]f32;

const Mesh = struct {
    vertices: []const f32,
    triangles: []const u32,
    /// Voxels per world unit.
    scale: f32,

    fn init(vertices: []const f32, triangles: []const u32, voxel_size: f32) Error!Mesh {
        // WGSL rounds products as this does, but not quotients.
        const scale = 1.0 / voxel_size;
        for (vertices) |v| {
            if (!std.math.isFinite(v)) return error.NonFiniteVertex;
            if (@abs(v * scale) > MAX_INDEX_COORD) return error.VertexOutOfRange;
        }
        for (triangles) |vertex| if (vertex >= vertices.len / 3) return error.TriangleIndexOutOfRange;
        if (triangles.len / 3 > std.math.maxInt(u32)) return error.GridTooLarge;
        return .{ .vertices = vertices, .triangles = triangles, .scale = scale };
    }

    fn count(self: *const Mesh) usize {
        return self.triangles.len / 3;
    }

    fn get(self: *const Mesh, index: usize) Triangle {
        var triangle: Triangle = undefined;
        for (&triangle, self.triangles[index * 3 ..][0..3]) |*corner, vertex| {
            for (corner, self.vertices[@as(usize, vertex) * 3 ..][0..3]) |*to, v| to.* = v * self.scale;
        }
        return triangle;
    }
};

/// The smallest and the largest coordinates of a triangle.
fn boundsOf(triangle: *const Triangle) [2][3]f32 {
    var bounds: [2][3]f32 = undefined;
    for (&bounds[0], &bounds[1], triangle[0], triangle[1], triangle[2]) |*low, *high, a, b, c| {
        low.* = @min(a, @min(b, c));
        high.* = @max(a, @max(b, c));
    }
    return bounds;
}

/// The voxels that are at most `away` from the bounds of a triangle on each axis.
fn voxelsNear(bounds: *const [2][3]f32, away: f32) [2][3]i32 {
    var box: [2][3]i32 = undefined;
    for (&box[0], &box[1], bounds[0], bounds[1]) |*first, *last, low, high| {
        first.* = @intFromFloat(@ceil(low - away));
        last.* = @intFromFloat(@floor(high + away));
    }
    return box;
}

fn splat(point: [3]f32) Points {
    return .{ @splat(point[0]), @splat(point[1]), @splat(point[2]) };
}

fn minus(a: Points, b: Points) Points {
    return .{ a[0] - b[0], a[1] - b[1], a[2] - b[2] };
}

fn dot(a: Points, b: Points) Eight {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

fn lengthSq(a: Points) Eight {
    return dot(a, a);
}

fn cross(a: Points, b: Points) Points {
    return .{ a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0] };
}

/// Eight triangles.
const Triangles = struct {
    corners: [3]Points,
    /// From each corner to the next one.
    edges: [3]Points,
    /// Along the triangle, away from each edge to the other corner.
    inward: [3]Points,
    normal: Points,
    /// What makes the squares of the edges and of the normal 1.
    per_edge: [3]Eight,
    per_normal: Eight,
    /// If it isn't so narrow that its normal is only what was rounded off. All of
    /// one that is lies at its edges.
    is_wide: @Vector(8, bool),

    fn init(a: Points, b: Points, c: Points) Triangles {
        var self: Triangles = undefined;
        self.corners = .{ a, b, c };
        self.edges = .{ minus(b, a), minus(c, b), minus(a, c) };
        self.normal = cross(self.edges[0], self.edges[1]);
        var longest: Eight = @splat(0);
        for (&self.inward, &self.per_edge, self.edges) |*inward, *per, edge| {
            inward.* = cross(self.normal, edge);
            const square = lengthSq(edge);
            per.* = perOf(square);
            longest = greater(8, longest, square);
        }
        const square = lengthSq(self.normal);
        self.per_normal = perOf(square);
        self.is_wide = square > longest * longest * @as(Eight, @splat(1e-7));
        return self;
    }

    fn perOf(square: Eight) Eight {
        const zero: Eight = @splat(0);
        return @select(f32, square > zero, @as(Eight, @splat(1)) / square, zero);
    }

    /// The same one eight times.
    fn all(triangle: *const Triangle) Triangles {
        return .init(splat(triangle[0]), splat(triangle[1]), splat(triangle[2]));
    }

    /// The square of how far each point is from its triangle: from its plane if it
    /// is above or below the triangle, or else from the nearest edge. Formulas that
    /// look for the nearest corner or edge first take differences of products, which
    /// are only what was rounded off if the triangle is narrow.
    fn distancesSq(self: *const Triangles, p: Points) Eight {
        const zero: Eight = @splat(0);
        const one: Eight = @splat(1);
        var from: [3]Points = undefined;
        var is_over = self.is_wide;
        for (&from, self.corners, self.inward) |*to, corner, inward| {
            to.* = minus(p, corner);
            is_over = is_over & (dot(to.*, inward) >= zero);
        }
        const height = dot(from[0], self.normal);
        const to_plane = height * height * self.per_normal;
        if (@reduce(.And, is_over)) return to_plane;
        var to_edge: Eight = @splat(std.math.inf(f32));
        for (from, self.edges, self.per_edge) |way, edge, per| {
            const along = lesser(8, greater(8, dot(way, edge) * per, zero), one);
            to_edge = lesser(8, to_edge, lengthSq(.{ way[0] - edge[0] * along, way[1] - edge[1] * along, way[2] - edge[2] * along }));
        }
        return @select(f32, is_over, to_plane, to_edge);
    }
};

/// Triangles that a job goes through at a time. Each run of them finds things on
/// its own, which are then put together in the order of the mesh.
const RUN = 16384;

/// Lets a finder of its own go through each run of triangles.
fn findIn(comptime Finder: type, gpa: Allocator, jobs: Jobs, mesh: *const Mesh, first: Finder) Error![]Finder {
    const finders = try gpa.alloc(Finder, std.math.divCeil(usize, mesh.count(), RUN) catch unreachable);
    @memset(finders, first);
    errdefer freeAll(gpa, finders);
    jobs.each(finders.len, 1, struct {
        finders: []Finder,
        mesh: *const Mesh,

        pub fn run(self: @This(), _: usize, start: usize, end: usize) void {
            for (self.finders[start..end], start..) |*finder, i| {
                const from = i * RUN;
                for (from..@min(from + RUN, self.mesh.count())) |index| {
                    finder.find(@intCast(index), &self.mesh.get(index)) catch |err| {
                        finder.failed = err;
                        break;
                    };
                }
            }
        }
    }{ .finders = finders, .mesh = mesh });
    for (finders) |*finder| if (finder.failed) |err| return err;
    return finders;
}

fn freeAll(gpa: Allocator, finders: anytype) void {
    for (finders) |*finder| finder.deinit();
    gpa.free(finders);
}

/// Turns counts into where each run starts, and the end.
fn startsOf(counts: []u32) Error!void {
    var end: u32 = 0;
    for (counts) |*count| {
        const start = end;
        end = std.math.add(u32, end, count.*) catch return error.GridTooLarge;
        count.* = start;
    }
}

/// The triangles that are close to each leaf.
const Close = struct {
    /// Where those of each leaf start, and the end.
    starts: []u32,
    triangles: []u32,

    /// Adds all leaves to the area that may have voxels in the band.
    fn init(gpa: Allocator, jobs: Jobs, area: *Area, mesh: *const Mesh, half_width: f32) Error!Close {
        const finders = try findIn(LeafFinder, gpa, jobs, mesh, .{ .gpa = gpa, .half_width = half_width });
        defer freeAll(gpa, finders);
        var counts: std.ArrayList(u32) = .empty;
        defer counts.deinit(gpa);
        for (finders) |*finder| {
            const blocks = try gpa.alloc(u32, finder.leaves.count());
            defer gpa.free(blocks);
            for (blocks, finder.leaves.keys()) |*block, leaf| {
                block.* = area.blockAt(leaf);
                if (block.* != Area.NOTHING) continue;
                block.* = @intCast(area.leaves.items.len);
                try area.add(gpa, leaf, true);
                try counts.append(gpa, 0);
            }
            for (finder.found.items) |*own| {
                own.leaf = blocks[own.leaf];
                counts.items[own.leaf] += 1;
            }
        }
        try counts.append(gpa, 0);
        try startsOf(counts.items);
        const starts = try gpa.dupe(u32, counts.items);
        errdefer gpa.free(starts);
        const triangles = try gpa.alloc(u32, starts[starts.len - 1]);
        const next = counts.items;
        for (finders) |*finder| for (finder.found.items) |own| {
            triangles[next[own.leaf]] = own.triangle;
            next[own.leaf] += 1;
        };
        return .{ .starts = starts, .triangles = triangles };
    }

    fn deinit(self: *const Close, gpa: Allocator) void {
        gpa.free(self.starts);
        gpa.free(self.triangles);
    }

    pub fn of(self: *const Close, block: usize) []const u32 {
        return self.triangles[self.starts[block]..self.starts[block + 1]];
    }
};

const LeafFinder = struct {
    gpa: Allocator,
    half_width: f32,
    failed: ?Error = null,
    /// The leaves near these triangles.
    leaves: std.AutoArrayHashMapUnmanaged([3]i32, void) = .empty,
    /// The leaf is the index of one of these, until all are known.
    found: std.ArrayList(struct { leaf: u32, triangle: u32 }) = .empty,
    /// The last eight leaves. The next triangle is often close to the same ones.
    corner: [3]i32 = undefined,
    last: [8]?u32 = @splat(null),

    fn deinit(self: *LeafFinder) void {
        self.leaves.deinit(self.gpa);
        self.found.deinit(self.gpa);
    }

    fn find(self: *LeafFinder, index: u32, triangle: *const Triangle) Allocator.Error!void {
        const bounds = boundsOf(triangle);
        const first, const last = voxelsNear(&bounds, self.half_width);
        // Nodes that are so large that eight of them hold all of it.
        var bits: u5 = 3;
        for (first, last) |low, high| {
            if (low > high) return; // between two voxels
            while ((high >> bits) - (low >> bits) > 1) bits += 1;
        }
        const mask = ~((@as(i32, 1) << bits) - 1);
        try self.look(index, &.all(triangle), &bounds, .{ first[0] & mask, first[1] & mask, first[2] & mask }, bits);
    }

    /// Goes down to the leaves close to a triangle from eight nodes of 2^bits
    /// voxels per axis. A large triangle is far from most leaves in its bounds.
    fn look(self: *LeafFinder, index: u32, triangles: *const Triangles, bounds: *const [2][3]f32, corner: [3]i32, bits: u5) Allocator.Error!void {
        const size: f32 = @floatFromInt(@as(i32, 1) << bits);
        const first: Points = .{
            @as(Eight, @splat(@floatFromInt(corner[0]))) + @as(Eight, @splat(size)) * Eight{ 0, 0, 0, 0, 1, 1, 1, 1 },
            @as(Eight, @splat(@floatFromInt(corner[1]))) + @as(Eight, @splat(size)) * Eight{ 0, 0, 1, 1, 0, 0, 1, 1 },
            @as(Eight, @splat(@floatFromInt(corner[2]))) + @as(Eight, @splat(size)) * Eight{ 0, 1, 0, 1, 0, 1, 0, 1 },
        };
        const middle = minus(first, splat(@splat((1 - size) / 2)));
        const distances = triangles.distancesSq(middle);
        var left = isNear(distances, first, size, bounds, self.half_width);
        if (bits > 3) {
            while (left != 0) : (left &= left - 1) {
                const n: u3 = @intCast(@ctz(left));
                try self.look(index, triangles, bounds, nodeOf(corner, n, bits), bits - 1);
            }
            return;
        }
        const close = isNear(distances, first, size, bounds, @min(NEAR, self.half_width));
        if (!std.mem.eql(i32, &corner, &self.corner)) self.last = @splat(null);
        self.corner = corner;
        while (left != 0) : (left &= left - 1) {
            const n: u3 = @intCast(@ctz(left));
            if (self.last[n] == null) self.last[n] = @intCast((try self.leaves.getOrPut(self.gpa, nodeOf(corner, n, bits))).index);
            if (close >> n & 1 != 0) try self.found.append(self.gpa, .{ .leaf = self.last[n].?, .triangle = index });
        }
    }

    fn nodeOf(corner: [3]i32, n: u3, bits: u5) [3]i32 {
        return .{ corner[0] + (@as(i32, n >> 2) << bits), corner[1] + (@as(i32, n >> 1 & 1) << bits), corner[2] + (@as(i32, n & 1) << bits) };
    }

    /// The nodes that may have a voxel within a distance of a triangle, from how
    /// far their middles are.
    fn isNear(distances: Eight, first: Points, size: f32, bounds: *const [2][3]f32, away: f32) u8 {
        // The furthest voxel is a little closer to the middle, which leaves room
        // for rounding.
        const reach = away + size * (@sqrt(3.0) / 2.0);
        var is_near = distances <= @as(Eight, @splat(reach * reach));
        inline for (first, 0..) |low, axis| {
            is_near = is_near & (low <= @as(Eight, @splat(bounds[1][axis] + away)));
            is_near = is_near & (low + @as(Eight, @splat(size - 1)) >= @as(Eight, @splat(bounds[0][axis] - away)));
        }
        return @bitCast(is_near);
    }
};

/// Where the lines along z through the voxels cross the mesh.
const Columns = struct {
    /// Squares of 128 by 128 columns, as wide as a region.
    squares: std.AutoArrayHashMapUnmanaged([2]i32, void) = .empty,
    /// Where the crossings of each column start, and the end.
    starts: []u32 = &.{},
    /// Of each column from the lowest to the highest.
    crossings: []f64 = &.{},

    const PER_SQUARE = 128 * 128;

    fn init(gpa: Allocator, jobs: Jobs, mesh: *const Mesh) Error!Columns {
        var self: Columns = .{};
        errdefer self.deinit(gpa);
        const finders = try findIn(CrossingFinder, gpa, jobs, mesh, .{ .gpa = gpa });
        defer freeAll(gpa, finders);
        for (finders) |*finder| for (finder.squares.keys()) |at| try self.squares.put(gpa, at, {});
        if (self.squares.count() > std.math.maxInt(u32) / PER_SQUARE) return error.GridTooLarge;

        self.starts = try gpa.alloc(u32, self.squares.count() * PER_SQUARE + 1);
        @memset(self.starts, 0);
        for (finders) |*finder| {
            const squares = finder.squares.keys();
            for (finder.found.items) |*own| {
                own.column += @intCast(self.squares.getIndex(squares[own.square]).? * PER_SQUARE);
                self.starts[own.column] += 1;
            }
        }
        try startsOf(self.starts);
        self.crossings = try gpa.alloc(f64, self.starts[self.starts.len - 1]);
        const next = try gpa.dupe(u32, self.starts);
        defer gpa.free(next);
        for (finders) |*finder| for (finder.found.items) |own| {
            self.crossings[next[own.column]] = own.z;
            next[own.column] += 1;
        };
        for (self.starts[0 .. self.starts.len - 1], self.starts[1..]) |start, end| {
            if (end - start > 1) std.mem.sort(f64, self.crossings[start..end], {}, std.sort.asc(f64));
        }
        return self;
    }

    fn deinit(self: *Columns, gpa: Allocator) void {
        self.squares.deinit(gpa);
        gpa.free(self.starts);
        gpa.free(self.crossings);
    }

    fn columnOf(x: i32, y: i32) u32 {
        return @intCast((x & 127) << 7 | (y & 127));
    }

    fn crossingsOf(self: *const Columns, x: i32, y: i32) []const f64 {
        const square = self.squares.getIndex(.{ x >> 7, y >> 7 }) orelse return &.{};
        const column = square * PER_SQUARE + columnOf(x, y);
        return self.crossings[self.starts[column]..self.starts[column + 1]];
    }

    /// If the line down from a voxel crosses the mesh an odd number of times.
    pub fn isInside(self: *const Columns, ijk: [3]i32) bool {
        const z: f64 = @floatFromInt(ijk[2]);
        var is_inside = false;
        for (self.crossingsOf(ijk[0], ijk[1])) |crossing| {
            if (crossing >= z) break;
            is_inside = !is_inside;
        }
        return is_inside;
    }

    /// The voxels of a leaf that are inside: one word per x, with 8 bits per y.
    fn insideOf(self: *const Columns, leaf: [3]i32) [8]u64 {
        var inside: [8]u64 = @splat(0);
        const square = self.squares.getIndex(.{ leaf[0] >> 7, leaf[1] >> 7 }) orelse return inside;
        for (0..64) |n| {
            const column = square * PER_SQUARE + columnOf(leaf[0], leaf[1]) + n / 8 * 128 + n % 8;
            for (self.crossings[self.starts[column]..self.starts[column + 1]]) |crossing| {
                const above = @floor(crossing) + 1 - @as(f64, @floatFromInt(leaf[2]));
                if (above > 7) break;
                // All voxels above it change sides.
                const row = @as(u8, 0xff) << @intFromFloat(@max(above, 0));
                inside[n / 8] ^= @as(u64, row) << @intCast(n % 8 * 8);
            }
        }
        return inside;
    }
};

const CrossingFinder = struct {
    gpa: Allocator,
    failed: ?Error = null,
    /// The squares of these crossings.
    squares: std.AutoArrayHashMapUnmanaged([2]i32, void) = .empty,
    /// The column is the one in the square, until all squares are known.
    found: std.ArrayList(struct { square: u32, column: u32, z: f64 }) = .empty,

    fn deinit(self: *CrossingFinder) void {
        self.squares.deinit(self.gpa);
        self.found.deinit(self.gpa);
    }

    /// Lists where a triangle is crossed. A line through an edge or a corner
    /// counts as if it was a tiny bit further along x, and even less along y. So
    /// it crosses only one of the triangles that meet there, and never one that
    /// is upright.
    fn find(self: *CrossingFinder, _: u32, triangle: *const Triangle) Allocator.Error!void {
        const a: [3]f64 = .{ triangle[0][0], triangle[0][1], triangle[0][2] };
        const b: [3]f64 = .{ triangle[1][0], triangle[1][1], triangle[1][2] };
        const c: [3]f64 = .{ triangle[2][0], triangle[2][1], triangle[2][2] };
        // Twice its area from above, which is negative if it faces down.
        const turned = sideOf(a, b, c[0], c[1]);
        if (turned == 0) return;
        const flip: f64 = if (turned < 0) -1 else 1;
        const first, const last = voxelsNear(&boundsOf(triangle), 0);
        var square_at: [2]i32 = undefined;
        var square: ?u32 = null;
        var x = first[0];
        while (x <= last[0]) : (x += 1) {
            var y = first[1];
            while (y <= last[1]) : (y += 1) {
                const px: f64 = @floatFromInt(x);
                const py: f64 = @floatFromInt(y);
                const of_a = flip * sideOf(b, c, px, py);
                const of_b = flip * sideOf(c, a, px, py);
                const of_c = flip * sideOf(a, b, px, py);
                if (!isWithin(of_a, flip, b, c) or !isWithin(of_b, flip, c, a) or !isWithin(of_c, flip, a, b)) continue;
                const at: [2]i32 = .{ x >> 7, y >> 7 };
                if (square == null or !std.mem.eql(i32, &square_at, &at)) {
                    square = @intCast((try self.squares.getOrPut(self.gpa, at)).index);
                    square_at = at;
                }
                const z = (of_a * a[2] + of_b * b[2] + of_c * c[2]) / (flip * turned);
                try self.found.append(self.gpa, .{ .square = square.?, .column = Columns.columnOf(x, y), .z = z });
            }
        }
    }

    /// Above 0 if a point is to the left of the line from p to q, seen from above.
    fn sideOf(p: [3]f64, q: [3]f64, x: f64, y: f64) f64 {
        return (q[0] - p[0]) * (y - p[1]) - (q[1] - p[1]) * (x - p[0]);
    }

    /// If a point is on the inner side of an edge from p to q.
    fn isWithin(side: f64, flip: f64, p: [3]f64, q: [3]f64) bool {
        if (side != 0) return side > 0;
        const y = flip * (q[1] - p[1]);
        return y < 0 or (y == 0 and flip * (q[0] - p[0]) > 0);
    }
};

/// Measures how far the voxels of leaves are from the triangles close to them.
const Measure = struct {
    mesh: *const Mesh,
    area: *Area,
    marks: []Marks,
    close: *const Close,
    columns: *const Columns,
    near: f32,

    pub fn run(self: Measure, _: usize, first: usize, end: usize) void {
        for (first..end) |block| self.leaf(block);
    }

    fn leaf(self: *const Measure, block: usize) void {
        const place = &self.area.leaves.items[block];
        self.area.findAround(place, self.columns);
        const distances = &self.area.values.items[block];
        const which = nearest.thingsIn(self.area, block);
        distances.* = @splat(std.math.inf(f32));
        which.* = @splat(NONE);
        var p: Points = undefined;
        p[2] = @as(Eight, @splat(@floatFromInt(place.leaf[2]))) + nearest.ROW;
        for (self.close.of(block)) |index| {
            const triangle = self.mesh.get(index);
            const triangles: Triangles = .all(&triangle);
            const first, const last = voxelsNear(&boundsOf(&triangle), self.near);
            const x_end: usize = @intCast(@min(last[0] - place.leaf[0], 7) + 1);
            const y_end: usize = @intCast(@min(last[1] - place.leaf[1], 7) + 1);
            for (@intCast(@max(first[0] - place.leaf[0], 0))..x_end) |x| {
                p[0] = @splat(@floatFromInt(place.leaf[0] + @as(i32, @intCast(x))));
                for (@intCast(@max(first[1] - place.leaf[1], 0))..y_end) |y| {
                    p[1] = @splat(@floatFromInt(place.leaf[1] + @as(i32, @intCast(y))));
                    const row = (x * 8 + y) * 8;
                    const was: Eight = distances[row..][0..8].*;
                    const is = triangles.distancesSq(p);
                    const is_nearer = is < was;
                    distances[row..][0..8].* = @select(f32, is_nearer, is, was);
                    which[row..][0..8].* = @select(u32, is_nearer, @as(@Vector(8, u32), @splat(index)), @as(@Vector(8, u32), which[row..][0..8].*));
                }
            }
        }
        const marks = &self.marks[block];
        for (&marks.exact, 0..) |*exact, x| {
            exact.* = 0;
            var has: u64 = 0;
            for (0..8) |y| {
                const row: Eight = distances[(x * 8 + y) * 8 ..][0..8].*;
                exact.* |= @as(u64, @as(u8, @bitCast(row <= @as(Eight, @splat(self.near * self.near))))) << @intCast(y * 8);
                has |= @as(u64, @as(u8, @bitCast(row < @as(Eight, @splat(std.math.inf(f32)))))) << @intCast(y * 8);
            }
            for (&marks.fresh, 0..) |*fresh, parity| fresh[x] = has & nearest.ofParity(@intCast(parity), x);
        }
    }
};

/// The triangles, for voxels further out that try those of the voxels next to them.
const Nearby = struct {
    mesh: *const Mesh,
    /// The square of the largest distance.
    furthest: f32,

    pub fn distancesSq(self: Nearby, which: *const [8]u32, at: Points) Eight {
        var corners: [3][3][8]f32 = undefined;
        for (which, 0..) |triangle, i| for (&corners, self.mesh.get(triangle)) |*corner, own| {
            for (corner, own) |*to, v| to[i] = v;
        };
        const a, const b, const c = corners;
        const triangles: Triangles = .init(.{ a[0], a[1], a[2] }, .{ b[0], b[1], b[2] }, .{ c[0], c[1], c[2] });
        return triangles.distancesSq(at);
    }

    pub fn furthestSq(self: Nearby, _: usize, _: usize) f32 {
        return self.furthest;
    }
};

/// Turns the squares into distances, below zero inside, and stores them.
fn Pack(comptime f: picovdb.Format) type {
    return struct {
        codec: Codec(f),
        area: *Area,
        columns: *const Columns,
        planes: []Planes,

        pub fn run(self: @This(), _: usize, first: usize, end: usize) void {
            for (self.planes[first..end], first..) |*planes, block| {
                const values = &self.area.values.items[block];
                const inside = self.columns.insideOf(self.area.leaves.items[block].leaf);
                for (0..64) |row| {
                    const is_inside: @Vector(8, bool) = @bitCast(@as(u8, @truncate(inside[row / 8] >> @intCast(row % 8 * 8))));
                    const distance = @sqrt(@as(Eight, values[row * 8 ..][0..8].*));
                    values[row * 8 ..][0..8].* = @select(f32, is_inside, -distance, distance);
                }
                planes.* = self.codec.pack(values, values, regions.storedIn(f, self.area, block)).planes;
            }
        }
    };
}

fn Fill(comptime f: picovdb.Format) type {
    return struct {
        gpa: Allocator,
        area: *Area,
        columns: *const Columns,
        planes: []const Planes,
        parts: []regions.Part,

        pub fn run(self: @This(), _: usize, first: usize, end: usize) void {
            for (self.parts[first..end]) |*part| part.fill(f, self.gpa, self.area, self.planes, true, self.columns) catch {
                part.failed = true;
            };
        }
    };
}

const TestMesh = struct {
    vertices: []const f32,
    triangles: []const u32,

    /// Three sides are as long as each other, along the axes.
    const corner: TestMesh = .{ .vertices = &.{ 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1 }, .triangles = &.{ 0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3 } };

    fn deinit(self: *const TestMesh) void {
        testing.allocator.free(self.vertices);
        testing.allocator.free(self.triangles);
    }
};

/// UV sphere triangle mesh (world units), consistent outward winding.
fn makeUvSphere(allocator: std.mem.Allocator, center: [3]f32, radius: f32, stacks: u32, slices: u32) !TestMesh {
    var vertices: std.ArrayList(f32) = .empty;
    defer vertices.deinit(allocator);
    var triangles: std.ArrayList(u32) = .empty;
    defer triangles.deinit(allocator);

    // Vertex layout: [top pole, ring 1 .. ring stacks-1 (slices each), bottom pole]
    try vertices.appendSlice(allocator, &.{ center[0], center[1] + radius, center[2] });
    for (1..stacks) |i| {
        const theta = std.math.pi * @as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(stacks));
        const y = center[1] + radius * @cos(theta);
        const ring_radius = radius * @sin(theta);
        for (0..slices) |j| {
            const phi = 2.0 * std.math.pi * @as(f32, @floatFromInt(j)) / @as(f32, @floatFromInt(slices));
            try vertices.appendSlice(allocator, &.{
                center[0] + ring_radius * @cos(phi),
                y,
                center[2] + ring_radius * @sin(phi),
            });
        }
    }
    const bottom: u32 = @intCast(vertices.items.len / 3);
    try vertices.appendSlice(allocator, &.{ center[0], center[1] - radius, center[2] });

    const ring = struct {
        fn index(i: usize, j: usize, slices_: u32) u32 {
            return @intCast(1 + (i - 1) * slices_ + (j % slices_));
        }
    }.index;

    for (0..slices) |j| {
        // Top and bottom fans.
        try triangles.appendSlice(allocator, &.{ 0, ring(1, j + 1, slices), ring(1, j, slices) });
        try triangles.appendSlice(allocator, &.{ bottom, ring(stacks - 1, j, slices), ring(stacks - 1, j + 1, slices) });
    }
    for (1..stacks - 1) |i| {
        for (0..slices) |j| {
            const a = ring(i, j, slices);
            const b = ring(i, j + 1, slices);
            const c = ring(i + 1, j + 1, slices);
            const d = ring(i + 1, j, slices);
            try triangles.appendSlice(allocator, &.{ a, b, c });
            try triangles.appendSlice(allocator, &.{ a, c, d });
        }
    }

    return .{
        .vertices = try vertices.toOwnedSlice(allocator),
        .triangles = try triangles.toOwnedSlice(allocator),
    };
}

test "sphere mesh to picovdb matches analytic SDF" {
    const allocator = testing.allocator;

    // World-space sphere; at voxel_size 0.05 the index-space radius is 20.3
    // voxels. Center is off-lattice to avoid degenerate alignments.
    const voxel_size: f32 = 0.05;
    const center = [3]f32{ 0.015, -0.02, 0.01 };
    const radius: f32 = 1.015;
    const mesh = try makeUvSphere(allocator, center, radius, 96, 96);
    defer mesh.deinit();
    try testing.expect(mesh.triangles.len / 3 > RUN);

    var file: picovdb.File = .{};
    defer file.deinit(allocator);

    const stats = try meshToGrid(allocator, .{}, &file, mesh.vertices, mesh.triangles, .{
        .voxel_size = voxel_size,
    });

    // Surface area heuristic: ~4*pi*r^2 voxels per band layer, 2*hw+1 layers.
    const index_radius = radius / voxel_size;
    const shell: f64 = 4.0 * std.math.pi * @as(f64, index_radius) * @as(f64, index_radius);
    try testing.expect(@as(f64, @floatFromInt(stats.active_voxels)) > shell * 5);
    try testing.expect(@as(f64, @floatFromInt(stats.active_voxels)) < shell * 9);
    try testing.expect(stats.surface_voxels > 0);
    try testing.expect(stats.upper_count >= 1);

    try testing.expectEqual(@as(usize, 1), file.grids.items.len);
    const grid = &file.grids.items[0];

    // Compare against the analytic sphere SDF over a 3D sample lattice.
    const hw = picovdb.LEVEL_SET_HALF_WIDTH;
    const index_center = [3]f32{
        center[0] / voxel_size,
        center[1] / voxel_size,
        center[2] / voxel_size,
    };
    var accessor: picovdb.Accessor = .init(&file, grid);
    var tested: u32 = 0;
    var x: i32 = -32;
    while (x <= 32) : (x += 1) {
        var y: i32 = -32;
        while (y <= 32) : (y += 1) {
            var z: i32 = -32;
            while (z <= 32) : (z += 1) {
                const analytic = @sqrt(lengthSq(minus(splat(.{ @floatFromInt(x), @floatFromInt(y), @floatFromInt(z) }), splat(index_center)))[0]) - index_radius;
                const result = accessor.get(.{ x, y, z });
                const value = file.getValue(grid, result.index);

                // Margins skip voxels near the band boundary, where activation
                // differs by rasterization epsilon, and near the surface facets.
                if (analytic > hw + 0.6) {
                    try testing.expectEqual(@as(u32, 0), result.index); // background
                } else if (analytic < -hw - 0.6) {
                    try testing.expectEqual(@as(u32, 1), result.index); // inside implicit
                } else if (@abs(analytic) < hw - 0.6) {
                    // Active band voxel: value tracks the analytic distance
                    // (tolerance covers facet chord error + f32 rounding).
                    try testing.expect(result.index >= 2);
                    try testing.expectApproxEqAbs(analytic, value, 0.15);
                }
                tested += 1;
            }
        }
    }
    try testing.expect(tested > 0);

    // Far away from the mesh there is no root tile: background.
    try testing.expectEqual(picovdb.Accessor.Result{ .level = 3, .index = 0 }, accessor.get(.{ 5000, 5000, 5000 }));
}

test "a triangle that is a line or a point has a distance too" {
    const p = splat(.{ 0, 1, 0 });
    try testing.expectApproxEqAbs(1, Triangles.all(&.{ .{ -1, 0, 0 }, .{ 1, 0, 0 }, .{ 3, 0, 0 } }).distancesSq(p)[0], 1e-6);
    try testing.expectApproxEqAbs(4, Triangles.all(&.{ .{ 0, 3, 0 }, .{ 0, 3, 0 }, .{ 0, 3, 0 } }).distancesSq(p)[0], 1e-6);
}

test "distances to narrow triangles are exact" {
    const Exact = @Vector(3, f64);
    const exact = struct {
        fn dotOf(a: Exact, b: Exact) f64 {
            return @reduce(.Add, a * b);
        }

        fn crossOf(a: Exact, b: Exact) Exact {
            return .{ a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0] };
        }

        fn distance(corners: [3]Exact, p: Exact) f64 {
            const normal = crossOf(corners[1] - corners[0], corners[2] - corners[0]);
            var is_over = true;
            var least = std.math.inf(f64);
            for (corners, [3]Exact{ corners[1], corners[2], corners[0] }) |a, b| {
                const edge = b - a;
                is_over = is_over and dotOf(crossOf(normal, edge), p - a) >= 0;
                const along: Exact = @splat(std.math.clamp(dotOf(p - a, edge) / dotOf(edge, edge), 0, 1));
                const off = p - a - edge * along;
                least = @min(least, @sqrt(dotOf(off, off)));
            }
            return if (is_over) @abs(dotOf(p - corners[0], normal)) / @sqrt(dotOf(normal, normal)) else least;
        }

        fn expectClose(triangle: Triangle, p: [3]f32) !void {
            var corners: [3]Exact = undefined;
            for (&corners, triangle) |*to, corner| to.* = .{ corner[0], corner[1], corner[2] };
            const actual = @sqrt(Triangles.all(&triangle).distancesSq(splat(p))[0]);
            try testing.expectApproxEqAbs(distance(corners, .{ p[0], p[1], p[2] }), actual, 2e-3);
        }
    };
    var random: std.Random.DefaultPrng = .init(5);
    const r = random.random();
    for (0..4000) |round| {
        // Up to 70 voxels long, and at last all on one line.
        const width: f32 = ([_]f32{ 1, 1e-1, 1e-2, 1e-3, 1e-4, 0 })[round % 6];
        const at = r.float(f32);
        const on = r.float(f32);
        var triangle: Triangle = undefined;
        var p: [3]f32 = undefined;
        for (&triangle[0], &triangle[1], &triangle[2], &p) |*a, *b, *c, *to| {
            a.* = 80 + 40 * r.float(f32);
            b.* = 80 + 40 * r.float(f32);
            c.* = a.* + at * (b.* - a.*) + width * (r.float(f32) - 0.5);
            to.* = a.* + on * (b.* - a.*) + 2 * r.float(f32) - 1;
        }
        try exact.expectClose(triangle, p);
    }
    // The normals of these are so far off that the height above them is wrong.
    try exact.expectClose(.{ .{ 101.49016, 110.414635, 110.42018 }, .{ 84.356575, 84.86372, 83.39926 }, .{ 97.9002, 105.06184, 104.75939 } }, .{ 90.786606, 93.888176, 94.19876 });
    try exact.expectClose(.{ .{ 95.998116, 101.407326, 104.13658 }, .{ 119.58998, 115.46803, 82.65953 }, .{ 97.42062, 102.2548, 102.84143 } }, .{ 111.02133, 110.57792, 90.07595 });
}

/// Compares a grid with the distances to all triangles of a mesh in voxels,
/// which has to be convex. Returns the mean difference.
fn expectDistances(mesh: *const Mesh, file: *const picovdb.File, half_width: f32) !f64 {
    var accessor: picovdb.Accessor = .init(file, &file.grids.items[0]);
    var box: picovdb.Box = .empty;
    for (0..mesh.count()) |i| {
        const first, const last = voxelsNear(&boundsOf(&mesh.get(i)), half_width + 2);
        box.add(first, last);
    }
    var sum: f64 = 0;
    var count: f64 = 0;
    var leaves = picovdb.nodesOf(box.min, box.max, 3);
    while (leaves.next()) |leaf| for (0..64) |row| {
        const ijk = picovdb.slotOrigin(leaf, @intCast(row * 8), 0, 3);
        var p = splat(.{ @floatFromInt(ijk[0]), @floatFromInt(ijk[1]), @floatFromInt(ijk[2]) });
        p[2] += .{ 0, 1, 2, 3, 4, 5, 6, 7 };
        var least: Eight = @splat(std.math.inf(f32));
        var is_inside: @Vector(8, bool) = @splat(true);
        for (0..mesh.count()) |i| {
            const triangles: Triangles = .all(&mesh.get(i));
            least = @min(least, triangles.distancesSq(p));
            is_inside = is_inside & (dot(triangles.normal, minus(p, triangles.corners[0])) < @as(Eight, @splat(0)));
        }
        const distances: [8]f32 = @as(Eight, @sqrt(least));
        const sides: [8]bool = is_inside;
        for (distances, sides, 0..) |distance, side, z| {
            const value = accessor.getValue(.{ ijk[0], ijk[1], ijk[2] + @as(i32, @intCast(z)) });
            if (distance > 1e-4) try testing.expectEqual(side, value < 0);
            const expected = @min(distance, half_width);
            // Never nearer than it is, and right up to a voxel.
            try testing.expect(@abs(value) > expected - 1e-4);
            try testing.expect(@abs(value) < expected + if (distance <= 1) @as(f32, 1e-4) else 0.3);
            if (distance >= half_width) continue;
            sum += @abs(value) - expected;
            count += 1;
        }
    };
    return sum / count;
}

test "distances are those to the nearest triangle" {
    const gpa = testing.allocator;
    const sphere = try makeUvSphere(gpa, .{ 0.3, -1.2, 126.1 }, 9.4, 10, 16);
    defer sphere.deinit();
    for ([_]TestMesh{ sphere, .corner }, [_]f32{ 1, 1.0 / 24.0 }) |mesh, voxel_size| for ([_]f32{ 0.7, 3, 7 }) |half_width| {
        var file: picovdb.File = .{};
        defer file.deinit(gpa);
        const stats = try meshToGrid(gpa, .{}, &file, mesh.vertices, mesh.triangles, .{ .voxel_size = voxel_size, .half_width = half_width });
        try testing.expect(stats.active_voxels > 500);
        try testing.expect(try expectDistances(&try .init(mesh.vertices, mesh.triangles, voxel_size), &file, half_width) < 1e-3);
    };
}

test "a grid is the same with any number of threads" {
    const gpa = testing.allocator;
    const mesh = try makeUvSphere(gpa, .{ 3.3, 4.1, -2.7 }, 21, 120, 90);
    defer mesh.deinit();
    try testing.expect(mesh.triangles.len / 3 > RUN);
    for ([_]picovdb.Format{ .f32, .u8 }) |format| {
        var one: picovdb.File = .{};
        defer one.deinit(gpa);
        _ = try meshToGrid(gpa, .{}, &one, mesh.vertices, mesh.triangles, .{ .voxel_size = 0.7, .format = format });
        var several: picovdb.File = .{};
        defer several.deinit(gpa);
        _ = try meshToGrid(gpa, @import("jobs.zig").threads(4), &several, mesh.vertices, mesh.triangles, .{ .voxel_size = 0.7, .format = format });
        try @import("file.zig").expectSameFile(&one, &several);
    }
}

test "a large triangle takes only the leaves that are close to it" {
    const gpa = testing.allocator;
    const mesh: Mesh = try .init(TestMesh.corner.vertices, TestMesh.corner.triangles, 1.0 / 400.0);
    var area: Area = .{};
    defer area.deinit(gpa);
    const close: Close = try .init(gpa, .{}, &area, &mesh, 3);
    defer close.deinit(gpa);
    var file: picovdb.File = .{};
    defer file.deinit(gpa);
    const stats = try meshToGrid(gpa, .{}, &file, TestMesh.corner.vertices, TestMesh.corner.triangles, .{ .voxel_size = 1.0 / 400.0 });
    try testing.expect(stats.leaf_count > 7_000);
    try testing.expect(area.leaves.items.len < stats.leaf_count + stats.leaf_count / 3); // of 125,000 in its box
}

test "the room between two meshes costs nothing" {
    const gpa = testing.allocator;
    var vertices: [2 * 12]f32 = undefined;
    var triangles: [2 * 12]u32 = undefined;
    for (0..2) |i| {
        const away: f32 = if (i == 0) -(1 << 21) else 1 << 21;
        for (vertices[i * 12 ..][0..12], TestMesh.corner.vertices) |*to, v| to.* = v * 20 + away;
        for (triangles[i * 12 ..][0..12], TestMesh.corner.triangles) |*to, v| to.* = v + @as(u32, @intCast(i * 4));
    }
    var file: picovdb.File = .{};
    defer file.deinit(gpa);
    const stats = try meshToGrid(gpa, .{}, &file, &vertices, &triangles, .{ .voxel_size = 1 });
    try testing.expectEqual([3]i32{ -(1 << 21) - 2, -(1 << 21) - 2, -(1 << 21) - 2 }, stats.index_bounds_min);
    var accessor: picovdb.Accessor = .init(&file, &file.grids.items[0]);
    for ([_]i32{ -(1 << 21), 1 << 21 }) |away| {
        try testing.expectEqual(-2, accessor.getValue(.{ away + 2, away + 4, away + 4 }));
        try testing.expectEqual(2, accessor.getValue(.{ away - 2, away + 4, away + 4 }));
    }
    try testing.expectEqual(3, accessor.getValue(.{ 0, 0, 0 }));
}

test "after an error the file is as it was" {
    const gpa = testing.allocator;
    const options: Options = .{ .voxel_size = 1.0 / 10.0 };
    const mesh: TestMesh = .corner;
    var before: picovdb.File = .{};
    defer before.deinit(gpa);
    _ = try meshToGrid(gpa, .{}, &before, mesh.vertices, mesh.triangles, options);
    var failures: usize = 0;
    var fail_at: usize = 0;
    while (true) : (fail_at += 1) {
        var file: picovdb.File = .{};
        defer file.deinit(gpa);
        _ = try meshToGrid(gpa, .{}, &file, mesh.vertices, mesh.triangles, options);
        var failing: testing.FailingAllocator = .init(gpa, .{ .fail_index = fail_at });
        if (meshToGrid(failing.allocator(), .{}, &file, mesh.vertices, mesh.triangles, options)) |_| break else |err| {
            try testing.expectEqual(error.OutOfMemory, err);
            try @import("file.zig").expectSameFile(&before, &file);
            failures += 1;
        }
    }
    try testing.expect(failures > 20);
}

test "empty mesh is rejected" {
    const allocator = testing.allocator;
    var file: picovdb.File = .{};
    defer file.deinit(allocator);
    try testing.expectError(error.EmptyMesh, meshToGrid(allocator, .{}, &file, &.{}, &.{}, .{ .voxel_size = 1 }));
}

test "invalid geometry is rejected" {
    const allocator = testing.allocator;
    var file: picovdb.File = .{};
    defer file.deinit(allocator);
    const triangle = [9]f32{ 0, 0, 0, 1, 0, 0, 0, 1, 0 };

    try testing.expectError(error.TriangleIndexOutOfRange, meshToGrid(allocator, .{}, &file, &triangle, &.{ 0, 1, 3 }, .{ .voxel_size = 1 }));

    // Finite in world units, but past the i32 voxel range once scaled.
    var far = triangle;
    far[0] = 1e9;
    try testing.expectError(error.VertexOutOfRange, meshToGrid(allocator, .{}, &file, &far, &.{ 0, 1, 2 }, .{ .voxel_size = 0.01 }));
}
