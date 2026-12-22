//! Mesh to Grid conversion.
//!
//! Pipeline (all in index space, distances in voxel units):
//!   1. Rasterize each triangle's half-width-dilated bounding box, keeping the
//!      minimum unsigned distance per voxel in a sparse map of 8^3 leaf blocks.
//!   2. Record ray crossings along +Z for every voxel column the mesh projects
//!      onto (with a consistent tie-break rule so shared edges/vertices count
//!      exactly once), giving inside/outside by parity. Assumes a watertight
//!      mesh; a flood-fill based sign pass is a possible future alternative for
//!      open meshes.
//!   3. Sign the narrow band, classify empty regions, and emit the picovdb
//!      arrays (roots, uppers, lowers, leaves, and values).

const std = @import("std");
const picovdb = @import("picovdb.zig");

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

const V3 = @Vector(3, f32);

inline fn dot(a: V3, b: V3) f32 {
    return @reduce(.Add, a * b);
}

inline fn dot2(a: V3) f32 {
    return dot(a, a);
}

/// Squared distance from point p to segment ab.
fn distSqPointSegment(p: V3, a: V3, b: V3) f32 {
    const ab = b - a;
    const denom = dot2(ab);
    if (denom <= 0) return dot2(p - a);
    const t = std.math.clamp(dot(p - a, ab) / denom, 0.0, 1.0);
    return dot2(p - (a + ab * @as(V3, @splat(t))));
}

/// Squared distance from point p to triangle abc (Ericson, "Real-Time
/// Collision Detection" closest-point-on-triangle).
fn distSqPointTriangle(p: V3, a: V3, b: V3, c: V3) f32 {
    const ab = b - a;
    const ac = c - a;
    const ap = p - a;
    const d1 = dot(ab, ap);
    const d2 = dot(ac, ap);
    if (d1 <= 0 and d2 <= 0) return dot2(ap); // vertex a

    const bp = p - b;
    const d3 = dot(ab, bp);
    const d4 = dot(ac, bp);
    if (d3 >= 0 and d4 <= d3) return dot2(bp); // vertex b

    const vc = d1 * d4 - d3 * d2;
    if (vc <= 0 and d1 >= 0 and d3 <= 0) {
        const denom = d1 - d3;
        if (denom > 0) {
            const v = d1 / denom;
            return dot2(ap - ab * @as(V3, @splat(v))); // edge ab
        }
    }

    const cp = p - c;
    const d5 = dot(ab, cp);
    const d6 = dot(ac, cp);
    if (d6 >= 0 and d5 <= d6) return dot2(cp); // vertex c

    const vb = d5 * d2 - d1 * d6;
    if (vb <= 0 and d2 >= 0 and d6 <= 0) {
        const denom = d2 - d6;
        if (denom > 0) {
            const w = d2 / denom;
            return dot2(ap - ac * @as(V3, @splat(w))); // edge ac
        }
    }

    const va = d3 * d6 - d5 * d4;
    if (va <= 0 and (d4 - d3) >= 0 and (d5 - d6) >= 0) {
        const denom = (d4 - d3) + (d5 - d6);
        if (denom > 0) {
            const w = (d4 - d3) / denom;
            return dot2(bp - (c - b) * @as(V3, @splat(w))); // edge bc
        }
    }

    const denom = va + vb + vc;
    if (denom <= 0) {
        // Degenerate (collinear) triangle: fall back to edge distances.
        const e0 = distSqPointSegment(p, a, b);
        const e1 = distSqPointSegment(p, a, c);
        const e2 = distSqPointSegment(p, b, c);
        return @min(e0, @min(e1, e2));
    }
    const inv = 1.0 / denom;
    const v = vb * inv;
    const w = vc * inv;
    return dot2(ap - (ab * @as(V3, @splat(v)) + ac * @as(V3, @splat(w)))); // face
}

// Sparse narrow-band scratch storage: one block per 8^3 leaf.
const Leaf = struct {
    // Squared unsigned distance during rasterization; signed distance (voxel
    // units) for every voxel after the sign pass (non-band voxels hold +-hw).
    values: [512]f32,
    // Bit n set if voxel n is within the narrow band (active). Filled by the
    // sign pass.
    band: [16]u32,
    band_count: u32,

    fn create(allocator: std.mem.Allocator) !*Leaf {
        const leaf = try allocator.create(Leaf);
        @memset(&leaf.values, std.math.inf(f32));
        @memset(&leaf.band, 0);
        leaf.band_count = 0;
        return leaf;
    }
};

const LeafMap = std.AutoHashMapUnmanaged([3]i32, *Leaf);
const OriginSet = std.AutoHashMapUnmanaged([3]i32, void);

inline fn leafOrigin(ijk: [3]i32) [3]i32 {
    return .{ ijk[0] & ~@as(i32, 7), ijk[1] & ~@as(i32, 7), ijk[2] & ~@as(i32, 7) };
}

/// Rasterize one triangle: for every voxel center within `hw` of the triangle,
/// min-update the squared distance in the leaf map.
fn rasterizeTriangle(arena: std.mem.Allocator, map: *LeafMap, a: V3, b: V3, c: V3, hw: f32) !void {
    const hw2 = hw * hw;
    const lo_f: [3]f32 = @min(a, @min(b, c)) - @as(V3, @splat(hw));
    const hi_f: [3]f32 = @max(a, @max(b, c)) + @as(V3, @splat(hw));
    var lo: [3]i32 = undefined;
    var hi: [3]i32 = undefined;
    for (0..3) |axis| {
        lo[axis] = @intFromFloat(@ceil(lo_f[axis]));
        hi[axis] = @intFromFloat(@floor(hi_f[axis]));
    }

    // Iterate leaf-aligned blocks so the hash lookup happens once per leaf,
    // not once per voxel.
    var lx = lo[0] & ~@as(i32, 7);
    while (lx <= hi[0]) : (lx += 8) {
        var ly = lo[1] & ~@as(i32, 7);
        while (ly <= hi[1]) : (ly += 8) {
            var lz = lo[2] & ~@as(i32, 7);
            while (lz <= hi[2]) : (lz += 8) {
                const gop = try map.getOrPut(arena, .{ lx, ly, lz });
                if (!gop.found_existing) {
                    gop.value_ptr.* = try Leaf.create(arena);
                }
                const leaf = gop.value_ptr.*;

                var x = @max(lo[0], lx);
                const x_end = @min(hi[0], lx + 7);
                while (x <= x_end) : (x += 1) {
                    var y = @max(lo[1], ly);
                    const y_end = @min(hi[1], ly + 7);
                    while (y <= y_end) : (y += 1) {
                        var z = @max(lo[2], lz);
                        const z_end = @min(hi[2], lz + 7);
                        while (z <= z_end) : (z += 1) {
                            const p = V3{
                                @floatFromInt(x),
                                @floatFromInt(y),
                                @floatFromInt(z),
                            };
                            const d2 = distSqPointTriangle(p, a, b, c);
                            if (d2 <= hw2) {
                                const n = picovdb.leafCoordToOffset(.{ x, y, z });
                                if (d2 < leaf.values[n]) leaf.values[n] = d2;
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Per-column +Z ray crossings for parity-based inside/outside signing.
const ColumnGrid = struct {
    min_x: i32,
    min_y: i32,
    nx: usize,
    ny: usize,
    lists: []std.ArrayList(f64),

    fn init(arena: std.mem.Allocator, min_x: i32, min_y: i32, max_x: i32, max_y: i32) !ColumnGrid {
        const nx: usize = @intCast(max_x - min_x + 1);
        const ny: usize = @intCast(max_y - min_y + 1);
        const lists = try arena.alloc(std.ArrayList(f64), nx * ny);
        @memset(lists, .empty);
        return .{ .min_x = min_x, .min_y = min_y, .nx = nx, .ny = ny, .lists = lists };
    }

    fn columnIndex(self: *const ColumnGrid, x: i32, y: i32) ?usize {
        if (x < self.min_x or y < self.min_y) return null;
        const ix: usize = @intCast(x - self.min_x);
        const iy: usize = @intCast(y - self.min_y);
        if (ix >= self.nx or iy >= self.ny) return null;
        return ix * self.ny + iy;
    }

    /// Record the Z crossings of one triangle for every lattice column its XY
    /// projection covers. Boundary hits use a consistent tie-break rule
    /// (equivalent to shifting the sample point by an infinitesimal (+dx,+dx^2))
    /// so an edge shared by two triangles is counted exactly once and XY-
    /// degenerate (vertical) triangles contribute nothing.
    fn binTriangle(self: *ColumnGrid, arena: std.mem.Allocator, a: V3, b: V3, c: V3) !void {
        const ax: f64 = a[0];
        const ay: f64 = a[1];
        const bx: f64 = b[0];
        const by: f64 = b[1];
        const cx: f64 = c[0];
        const cy: f64 = c[1];

        // Twice the signed XY area; constant over sample points.
        const signed_area = edgeFn(ax, ay, bx, by, cx, cy);
        if (signed_area == 0) return; // XY-degenerate (vertical) triangle
        const flip: f64 = if (signed_area < 0) -1 else 1;
        const area = flip * signed_area;

        const x0: i32 = @intFromFloat(@ceil(@min(ax, @min(bx, cx))));
        const x1: i32 = @intFromFloat(@floor(@max(ax, @max(bx, cx))));
        const y0: i32 = @intFromFloat(@ceil(@min(ay, @min(by, cy))));
        const y1: i32 = @intFromFloat(@floor(@max(ay, @max(by, cy))));

        var x = x0;
        while (x <= x1) : (x += 1) {
            var y = y0;
            while (y <= y1) : (y += 1) {
                const px: f64 = @floatFromInt(x);
                const py: f64 = @floatFromInt(y);

                const w0 = flip * edgeFn(bx, by, cx, cy, px, py);
                const w1 = flip * edgeFn(cx, cy, ax, ay, px, py);
                const w2 = flip * edgeFn(ax, ay, bx, by, px, py);

                // Edge vectors (in normalized orientation) for the tie-break.
                const inside =
                    accept(w0, flip * (cx - bx), flip * (cy - by)) and
                    accept(w1, flip * (ax - cx), flip * (ay - cy)) and
                    accept(w2, flip * (bx - ax), flip * (by - ay));
                if (inside) {
                    const z = (w0 * @as(f64, a[2]) + w1 * @as(f64, b[2]) + w2 * @as(f64, c[2])) / area;
                    const index = self.columnIndex(x, y) orelse continue;
                    try self.lists[index].append(arena, z);
                }
            }
        }
    }

    inline fn edgeFn(px: f64, py: f64, qx: f64, qy: f64, sx: f64, sy: f64) f64 {
        return (qx - px) * (sy - py) - (qy - py) * (sx - px);
    }

    inline fn accept(w: f64, ex: f64, ey: f64) bool {
        if (w > 0) return true;
        if (w < 0) return false;
        return ey < 0 or (ey == 0 and ex > 0);
    }

    fn sortAll(self: *ColumnGrid) void {
        for (self.lists) |*list| {
            std.mem.sort(f64, list.items, {}, std.sort.asc(f64));
        }
    }

    /// Parity test: odd number of surface crossings below the voxel center.
    fn isInside(self: *const ColumnGrid, ijk: [3]i32) bool {
        const index = self.columnIndex(ijk[0], ijk[1]) orelse return false;
        const z: f64 = @floatFromInt(ijk[2]);
        var count: usize = 0;
        for (self.lists[index].items) |crossing| {
            if (crossing < z) count += 1 else break;
        }
        return count % 2 == 1;
    }
};

/// Emits the tree of one grid from the signed leaf map.
const Emitter = struct {
    builder: picovdb.Builder,
    map: *const LeafMap,
    columns: *const ColumnGrid,
    lower_set: *const OriginSet,
    hw: f32,

    /// Signed value at any coordinate: the value of a leaf in the map, or the
    /// implicit +-hw classified by column parity.
    pub fn valueAt(self: *const Emitter, ijk: [3]i32) f32 {
        if (self.map.get(leafOrigin(ijk))) |leaf| {
            return leaf.values[picovdb.leafCoordToOffset(ijk)];
        }
        return if (self.columns.isInside(ijk)) -self.hw else self.hw;
    }

    fn emitUpper(self: *Emitter, origin: [3]i32) !void {
        var children: picovdb.UpperMask = .empty;
        var state: picovdb.UpperMask = .empty;
        for (0..picovdb.UpperMask.bit_length) |slot| {
            const child_origin = picovdb.slotOrigin(origin, @intCast(slot), 7, 5);
            const is_child = self.lower_set.contains(child_origin);
            children.setValue(slot, is_child);
            // An empty 128^3 region is inside if its center is inside the mesh
            // (uniform sign for watertight meshes).
            state.setValue(slot, is_child or self.columns.isInside(.{ child_origin[0] + 64, child_origin[1] + 64, child_origin[2] + 64 }));
        }
        try self.builder.upper(origin, &state.masks, &children.masks);
        var it = children.iterator(.{});
        while (it.next()) |slot| try self.emitLower(@intCast(slot), picovdb.slotOrigin(origin, @intCast(slot), 7, 5));
    }

    fn emitLower(self: *Emitter, slot: u32, origin: [3]i32) !void {
        var children: picovdb.LowerMask = .empty;
        var state: picovdb.LowerMask = .empty;
        for (0..picovdb.LowerMask.bit_length) |leaf_slot| {
            const child_origin = picovdb.slotOrigin(origin, @intCast(leaf_slot), 3, 4);
            const is_child = if (self.map.get(child_origin)) |leaf| leaf.band_count > 0 else false;
            children.setValue(leaf_slot, is_child);
            state.setValue(leaf_slot, is_child or self.columns.isInside(.{ child_origin[0] + 4, child_origin[1] + 4, child_origin[2] + 4 }));
        }
        try self.builder.lower(slot, &state.masks, &children.masks);
        var it = children.iterator(.{});
        while (it.next()) |leaf_slot| {
            const child_origin = picovdb.slotOrigin(origin, @intCast(leaf_slot), 3, 4);
            try self.emitLeaf(@intCast(leaf_slot), child_origin, self.map.get(child_origin).?);
        }
    }

    fn emitLeaf(self: *Emitter, slot: u32, origin: [3]i32, leaf: *const Leaf) !void {
        const band: picovdb.LeafMask = .{ .masks = leaf.band };
        // Voxels outside the band are inside or outside by their sign.
        var state = picovdb.surfaceVoxels(&leaf.values, &band, origin, self);
        for (leaf.values, 0..) |value, n| {
            if (!band.isSet(n) and value < 0) state.set(n);
        }
        try self.builder.leaf(slot, &state.masks, &band.masks);
        var it = band.iterator(.{});
        while (it.next()) |n| try self.builder.append(leaf.values[n]);
    }
};

fn lessThanOrigin(_: void, a: [3]i32, b: [3]i32) bool {
    if (a[0] != b[0]) return a[0] < b[0];
    if (a[1] != b[1]) return a[1] < b[1];
    return a[2] < b[2];
}

/// Convert a triangle mesh (world units) into a narrow-band signed distance
/// grid appended to `out`. Vertices are xyz triples, triangles are vertex
/// index triples.
pub fn meshToGrid(
    allocator: std.mem.Allocator,
    out: *picovdb.File,
    vertices: []const f32,
    triangles: []const u32,
    opts: Options,
) Error!Stats {
    if (triangles.len < 3 or vertices.len < 9) return error.EmptyMesh;
    std.debug.assert(opts.voxel_size > 0 and std.math.isFinite(opts.voxel_size));
    std.debug.assert(opts.half_width > 0 and opts.half_width <= MAX_HALF_WIDTH);
    const hw = opts.half_width;

    // All intermediate storage lives in the arena; only `out` uses `allocator`.
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    // Transforms vertices to index space in voxel units. Multiplies by the
    // reciprocal because WGSL guarantees correctly rounded multiplication
    // but not division, so the GPU pipeline reproduces this transform
    // exactly.
    const inv_voxel_size = 1.0 / opts.voxel_size;
    const pts = try arena.alloc(f32, vertices.len);
    for (vertices, 0..) |v, i| {
        if (!std.math.isFinite(v)) return error.NonFiniteVertex;
        pts[i] = v * inv_voxel_size;
        if (@abs(pts[i]) > MAX_INDEX_COORD) return error.VertexOutOfRange;
    }
    for (triangles) |index| {
        if (index >= vertices.len / 3) return error.TriangleIndexOutOfRange;
    }

    var mesh_min = V3{ pts[0], pts[1], pts[2] };
    var mesh_max = mesh_min;
    var vi: usize = 3;
    while (vi < pts.len) : (vi += 3) {
        const p = V3{ pts[vi], pts[vi + 1], pts[vi + 2] };
        mesh_min = @min(mesh_min, p);
        mesh_max = @max(mesh_max, p);
    }

    var columns = try ColumnGrid.init(
        arena,
        @as(i32, @intFromFloat(@floor(mesh_min[0]))) - 1,
        @as(i32, @intFromFloat(@floor(mesh_min[1]))) - 1,
        @as(i32, @intFromFloat(@ceil(mesh_max[0]))) + 1,
        @as(i32, @intFromFloat(@ceil(mesh_max[1]))) + 1,
    );

    // Pass 1: unsigned squared distances into the sparse leaf map + column
    // crossings for parity signing.
    var map: LeafMap = .empty;
    var ti: usize = 0;
    while (ti < triangles.len) : (ti += 3) {
        const a = V3{ pts[triangles[ti] * 3], pts[triangles[ti] * 3 + 1], pts[triangles[ti] * 3 + 2] };
        const b = V3{ pts[triangles[ti + 1] * 3], pts[triangles[ti + 1] * 3 + 1], pts[triangles[ti + 1] * 3 + 2] };
        const c = V3{ pts[triangles[ti + 2] * 3], pts[triangles[ti + 2] * 3 + 1], pts[triangles[ti + 2] * 3 + 2] };
        try rasterizeTriangle(arena, &map, a, b, c, hw);
        try columns.binTriangle(arena, a, b, c);
    }
    columns.sortAll();

    // Pass 2: sign the band (parity), fill non-band voxels with +-hw, and
    // collect the active bounds and node origin sets.
    const hw2 = hw * hw;
    var active_min = [3]i32{ std.math.maxInt(i32), std.math.maxInt(i32), std.math.maxInt(i32) };
    var active_max = [3]i32{ std.math.minInt(i32), std.math.minInt(i32), std.math.minInt(i32) };
    var active_voxels: u64 = 0;
    var lower_set: OriginSet = .empty;
    var upper_set: OriginSet = .empty;

    var it = map.iterator();
    while (it.next()) |entry| {
        const origin = entry.key_ptr.*;
        const leaf = entry.value_ptr.*;
        for (0..512) |n| {
            const ijk = [3]i32{
                origin[0] + @as(i32, @intCast(n >> 6)),
                origin[1] + @as(i32, @intCast((n >> 3) & 7)),
                origin[2] + @as(i32, @intCast(n & 7)),
            };
            const inside = columns.isInside(ijk);
            const d2 = leaf.values[n];
            if (d2 <= hw2) {
                const d = @sqrt(d2);
                leaf.values[n] = if (inside) -d else d;
                leaf.band[n / 32] |= @as(u32, 1) << @intCast(n % 32);
                leaf.band_count += 1;
                for (0..3) |axis| {
                    active_min[axis] = @min(active_min[axis], ijk[axis]);
                    active_max[axis] = @max(active_max[axis], ijk[axis]);
                }
            } else {
                leaf.values[n] = if (inside) -hw else hw;
            }
        }
        if (leaf.band_count > 0) {
            active_voxels += leaf.band_count;
            try lower_set.put(arena, .{
                origin[0] & ~@as(i32, 127),
                origin[1] & ~@as(i32, 127),
                origin[2] & ~@as(i32, 127),
            }, {});
            try upper_set.put(arena, .{
                origin[0] & ~@as(i32, 4095),
                origin[1] & ~@as(i32, 4095),
                origin[2] & ~@as(i32, 4095),
            }, {});
        }
    }
    if (active_voxels == 0) return error.NoActiveVoxels;

    const upper_origins = try arena.alloc([3]i32, upper_set.count());
    {
        var i: usize = 0;
        var uit = upper_set.keyIterator();
        while (uit.next()) |key| : (i += 1) upper_origins[i] = key.*;
        std.mem.sort([3]i32, upper_origins, {}, lessThanOrigin);
    }

    // Pass 3: emit the grid.
    const first_lower = out.lowers.items.len;
    const first_leaf = out.leaves.items.len;
    var emitter: Emitter = .{
        .builder = try .init(allocator, out, .distance(opts.format, hw), active_min, active_max),
        .map = &map,
        .columns = &columns,
        .lower_set = &lower_set,
        .hw = hw,
    };
    for (upper_origins) |origin| try emitter.emitUpper(origin);
    try emitter.builder.finish(opts.name);

    return .{
        .active_voxels = active_voxels,
        .surface_voxels = emitter.builder.surface,
        .leaf_count = @intCast(out.leaves.items.len - first_leaf),
        .lower_count = @intCast(out.lowers.items.len - first_lower),
        .upper_count = emitter.builder.grid.upper_count,
        .index_bounds_min = active_min,
        .index_bounds_max = active_max,
    };
}

const TestMesh = struct {
    vertices: []f32,
    triangles: []u32,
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
    const allocator = std.testing.allocator;

    // World-space sphere; at voxel_size 0.05 the index-space radius is 20.3
    // voxels. Center is off-lattice to avoid degenerate alignments.
    const voxel_size: f32 = 0.05;
    const center = [3]f32{ 0.015, -0.02, 0.01 };
    const radius: f32 = 1.015;
    const mesh = try makeUvSphere(allocator, center, radius, 64, 128);
    defer allocator.free(mesh.vertices);
    defer allocator.free(mesh.triangles);

    var file: picovdb.File = .{};
    defer file.deinit(allocator);

    const stats = try meshToGrid(allocator, &file, mesh.vertices, mesh.triangles, .{
        .voxel_size = voxel_size,
    });

    // Surface area heuristic: ~4*pi*r^2 voxels per band layer, 2*hw+1 layers.
    const index_radius = radius / voxel_size;
    const shell: f64 = 4.0 * std.math.pi * @as(f64, index_radius) * @as(f64, index_radius);
    try std.testing.expect(@as(f64, @floatFromInt(stats.active_voxels)) > shell * 5);
    try std.testing.expect(@as(f64, @floatFromInt(stats.active_voxels)) < shell * 9);
    try std.testing.expect(stats.surface_voxels > 0);
    try std.testing.expect(stats.upper_count >= 1);

    try std.testing.expectEqual(@as(usize, 1), file.grids.items.len);
    const grid = &file.grids.items[0];

    // Compare against the analytic sphere SDF over a 3D sample lattice.
    const hw = picovdb.LEVEL_SET_HALF_WIDTH;
    const index_center = V3{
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
                const p = V3{ @floatFromInt(x), @floatFromInt(y), @floatFromInt(z) };
                const analytic = @sqrt(dot2(p - index_center)) - index_radius;
                const result = accessor.get(.{ x, y, z });
                const value = file.getValue(grid, result.index);

                // Margins skip voxels near the band boundary, where activation
                // differs by rasterization epsilon, and near the surface facets.
                if (analytic > hw + 0.6) {
                    try std.testing.expectEqual(@as(u32, 0), result.index); // background
                } else if (analytic < -hw - 0.6) {
                    try std.testing.expectEqual(@as(u32, 1), result.index); // inside implicit
                } else if (@abs(analytic) < hw - 0.6) {
                    // Active band voxel: value tracks the analytic distance
                    // (tolerance covers facet chord error + f32 rounding).
                    try std.testing.expect(result.index >= 2);
                    try std.testing.expectApproxEqAbs(analytic, value, 0.15);
                }
                tested += 1;
            }
        }
    }
    try std.testing.expect(tested > 0);

    // Far away from the mesh there is no root tile: background.
    try std.testing.expectEqual(picovdb.Accessor.Result{ .level = 3, .index = 0 }, accessor.get(.{ 5000, 5000, 5000 }));
}

test "degenerate triangle distance falls back to edges" {
    const p = V3{ 0, 1, 0 };
    const a = V3{ -1, 0, 0 };
    const b = V3{ 1, 0, 0 };
    const c = V3{ 3, 0, 0 }; // collinear with a-b
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), distSqPointTriangle(p, a, b, c), 1e-6);
}

test "empty mesh is rejected" {
    const allocator = std.testing.allocator;
    var file: picovdb.File = .{};
    defer file.deinit(allocator);
    try std.testing.expectError(error.EmptyMesh, meshToGrid(allocator, &file, &.{}, &.{}, .{ .voxel_size = 1 }));
}

test "invalid geometry is rejected" {
    const allocator = std.testing.allocator;
    var file: picovdb.File = .{};
    defer file.deinit(allocator);
    const triangle = [9]f32{ 0, 0, 0, 1, 0, 0, 0, 1, 0 };

    try std.testing.expectError(error.TriangleIndexOutOfRange, meshToGrid(allocator, &file, &triangle, &.{ 0, 1, 3 }, .{ .voxel_size = 1 }));

    // Finite in world units, but past the i32 voxel range once scaled.
    var far = triangle;
    far[0] = 1e9;
    try std.testing.expectError(error.VertexOutOfRange, meshToGrid(allocator, &file, &far, &.{ 0, 1, 2 }, .{ .voxel_size = 0.01 }));
}
