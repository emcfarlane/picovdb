//! C ABI. Compiled to wasm32-freestanding for the browser (`zig build wasm`,
//! consumed by stl.ts, heights.ts and edit.ts) and to Apple static libraries (`zig build
//! xcframework`, consumed from Swift). Struct layouts must match
//! include/picovdb.h and the offsets hardcoded in the TypeScript; comptime
//! asserts below pin them.

const std = @import("std");
const builtin = @import("builtin");
const picovdb = @import("picovdb");
const Op = picovdb.model.Op;

// The default panic handler pulls in std.debug.SelfInfo, which references
// _dyld_get_image_header_containing_address and fails to link against the iOS
// SDK (and is useless in freestanding wasm). Trap instead.
pub const panic = std.debug.FullPanic(struct {
    fn trap(_: []const u8, _: ?usize) noreturn {
        @trap();
    }
}.trap);

const gpa: std.mem.Allocator = if (builtin.target.cpu.arch.isWasm())
    std.heap.wasm_allocator // requires single_threaded (set in build.zig)
else
    std.heap.c_allocator; // requires link_libc (set in build.zig)

pub const ABI_VERSION: u32 = 5;

/// For savers and imports. They take and give back many large blocks. The malloc
/// of macOS keeps those, so a program would grow by 50 MB with each save of a
/// large model, up to 1 GB.
const pages: std.mem.Allocator = if (builtin.target.cpu.arch.isWasm()) gpa else std.heap.page_allocator;

// Error codes: 0 is success, negatives map to strings via picovdb_error_string.
pub const ERROR_PARSE: i32 = -1;
pub const ERROR_OOM: i32 = -2;
pub const ERROR_EMPTY_MESH: i32 = -3;
pub const ERROR_NON_FINITE: i32 = -4;
pub const ERROR_BAD_OPTIONS: i32 = -5;
pub const ERROR_TOO_MANY_VOXELS: i32 = -6;
pub const ERROR_BAD_GEOMETRY: i32 = -7;
pub const ERROR_BAD_FILE: i32 = -8;
pub const ERROR_NO_GRID: i32 = -9;
pub const ERROR_UNSUPPORTED: i32 = -10;
pub const ERROR_STOPPED: i32 = -11;
pub const ERROR_IN_USE: i32 = -12;
pub const ERROR_BAD_HEIGHTS: i32 = -13;

pub const ValueType = enum(u32) {
    f32,
    u8,
    u16,
    f16,
    /// As the file has it. Only for picovdb_model_open.
    keep = std.math.maxInt(u32),
    _,

    fn format(self: ValueType) ?picovdb.Format {
        return switch (self) {
            .f32 => .f32,
            .u8 => .u8,
            .u16 => .u16,
            .f16 => .f16,
            .keep, _ => null,
        };
    }
};

pub const MeshInfo = extern struct {
    triangle_count: u32,
    bbox_min: [3]f32,
    bbox_max: [3]f32,
};

pub const MeshToGridOptions = extern struct {
    /// Fail with ERROR_TOO_MANY_VOXELS if the voxel estimate (mesh bbox
    /// dilated by the narrow band) exceeds this; 0 = unlimited. Peak memory is
    /// at most about 16 bytes per estimated voxel, next to that of the mesh.
    max_voxels: u64,
    /// Grid resolution in voxels per world unit; required, > 0.
    voxels_per_unit: f32,
    /// Narrow band half-width in voxels; 0 selects the default (3.0).
    half_width: f32,
    /// How distances are stored.
    value_type: ValueType,
    /// Rotations in degrees applied to the input points about x, then y, then
    /// z; zeros = none.
    rotate_deg: [3]f32,
    /// How many coarser levels to add at most, each at half the resolution of
    /// the one before. They stop when one is at most 128 voxels across.
    max_levels: u32,
    /// Shares the work, as picovdb_set_jobs does. Null for the calling thread.
    job_count: u32,
    run: ?picovdb.Jobs.Run,
    context: ?*anyopaque,
};

pub const HeightsToGridOptions = extern struct {
    /// Voxels per world unit; required, > 0.
    voxels_per_unit: f32,
    /// Of a stored height, in voxels: a power of two that is at most 1. 0 selects
    /// the finest that fits, from 1/128 on.
    step: f32,
    /// The range to store, in world units. NaN for that of the heights.
    low: f32,
    high: f32,
    /// The bottom of the ground, in world units. NaN for a voxel below the lowest height.
    floor: f32,
    /// As in MeshToGridOptions.
    job_count: u32,
    run: ?picovdb.Jobs.Run,
    context: ?*anyopaque,
};

pub const GridStats = extern struct {
    active_voxels: u64,
    surface_voxels: u64,
    leaf_count: u32,
    lower_count: u32,
    upper_count: u32,
    bbox_min: [3]i32,
    bbox_max: [3]i32,
    world_min: [3]f32,
    world_max: [3]f32,
};

pub const Buffer = extern struct {
    data: ?[*]const u8,
    len: usize,
    stats: GridStats,
};

pub const Brush = extern struct {
    kind: u32,
    color: picovdb.Color,
    strength: f32,
};

comptime {
    std.debug.assert(@sizeOf(Brush) == 12);
    std.debug.assert(@sizeOf(picovdb.model.Dab) == 28);
    std.debug.assert(@sizeOf(picovdb.ray.Hit) == 32);
    std.debug.assert(@sizeOf(picovdb.model.SurfaceLeaf) == 32);
    std.debug.assert(@sizeOf(picovdb.Heights.Info) == 32);
    std.debug.assert(@sizeOf(picovdb.Placement) == 32);
    std.debug.assert(@sizeOf(picovdb.Shape) == 56 + 2 * @sizeOf(usize));
    std.debug.assert(@sizeOf(MeshInfo) == 28);
    std.debug.assert(@sizeOf(MeshToGridOptions) == 40 + 2 * @sizeOf(usize));
    std.debug.assert(@offsetOf(MeshToGridOptions, "voxels_per_unit") == 8);
    std.debug.assert(@offsetOf(MeshToGridOptions, "max_levels") == 32);
    std.debug.assert(@offsetOf(MeshToGridOptions, "run") == 40);
    std.debug.assert(@sizeOf(HeightsToGridOptions) == 24 + 2 * @sizeOf(usize));
    std.debug.assert(@offsetOf(HeightsToGridOptions, "floor") == 16);
    std.debug.assert(@offsetOf(HeightsToGridOptions, "run") == 24);
    if (builtin.target.cpu.arch == .wasm32) {
        // stl.ts, heights.ts and edit.ts hardcode these offsets.
        std.debug.assert(@sizeOf(picovdb.model.Range) == 12);
        std.debug.assert(@offsetOf(picovdb.Shape, "min") == 40);
        std.debug.assert(@offsetOf(Buffer, "stats") == 8);
        std.debug.assert(@sizeOf(Buffer) == 88);
        // As does gpu/fill.ts.
        std.debug.assert(@sizeOf(Batch) == 84);
        std.debug.assert(@offsetOf(Batch, "params") == 20);
    }
}

export fn picovdb_abi_version() u32 {
    return ABI_VERSION;
}

/// For the wasm caller to stage input bytes inside linear memory. Native
/// callers can pass their own pointers and ignore these.
export fn picovdb_alloc(len: usize) ?[*]u8 {
    const buf = gpa.alloc(u8, len) catch return null;
    return buf.ptr;
}

export fn picovdb_free(ptr: [*]u8, len: usize) void {
    gpa.free(ptr[0..len]);
}

export fn picovdb_buffer_free(buf: *Buffer) void {
    if (buf.data) |data| {
        gpa.free(data[0..buf.len]);
        buf.data = null;
        buf.len = 0;
    }
}

export fn picovdb_error_string(code: i32) [*:0]const u8 {
    return switch (code) {
        0 => "ok",
        ERROR_PARSE => "failed to parse STL",
        ERROR_OOM => "out of memory",
        ERROR_EMPTY_MESH => "mesh has no triangles or no active voxels",
        ERROR_NON_FINITE => "mesh contains non-finite vertices",
        ERROR_BAD_OPTIONS => "invalid options",
        ERROR_TOO_MANY_VOXELS => "too many voxels",
        ERROR_BAD_GEOMETRY => "vertex or triangle index out of range",
        ERROR_BAD_FILE => "not a PicoVDB file, or a damaged one",
        ERROR_NO_GRID => "the file has no such grid",
        ERROR_STOPPED => "a function of the caller stopped it",
        ERROR_IN_USE => "a kernel is still at work on the model",
        ERROR_BAD_HEIGHTS => "a height is missing or doesn't fit in the range, or there are less than 2 x 2 or too many",
        ERROR_UNSUPPORTED => "the file needs another version, or has a kind of grid that can't be edited",
        else => "unknown error",
    };
}

/// Cheap pre-voxelization pass over an STL: triangle count + world bounds.
export fn picovdb_stl_info(bytes: [*]const u8, len: usize, out: *MeshInfo) i32 {
    var mesh = picovdb.stl.parse(gpa, bytes[0..len]) catch |err| return mapError(err);
    defer mesh.deinit(gpa);
    if (mesh.vertices.len < 3) return ERROR_EMPTY_MESH;
    const b = mesh.bounds();
    out.* = .{
        .triangle_count = @intCast(mesh.triangleCount()),
        .bbox_min = b[0],
        .bbox_max = b[1],
    };
    return 0;
}

/// Rasterize a triangle mesh into an encoded .pvdb narrow-band SDF grid.
/// `points` are xyz triples (world units), `triangles` are vertex index
/// triples. On success out.data/out.len hold the encoded file (release with
/// picovdb_buffer_free) and out.stats is filled.
export fn picovdb_mesh_to_grid(
    points: [*]const f32,
    point_count: u32,
    triangles: [*]const u32,
    triangle_count: u32,
    opts: *const MeshToGridOptions,
    out: *Buffer,
) i32 {
    out.* = std.mem.zeroes(Buffer);
    if (!validOptions(opts)) return ERROR_BAD_OPTIONS;
    const vertices = points[0 .. @as(usize, point_count) * 3];
    const indices = triangles[0 .. @as(usize, triangle_count) * 3];
    if (std.mem.eql(f32, &opts.rotate_deg, &.{ 0, 0, 0 }))
        return meshToGrid(vertices, indices, opts, out);
    const rotated = pages.dupe(f32, vertices) catch return ERROR_OOM;
    defer pages.free(rotated);
    rotate(rotated, opts.rotate_deg);
    return meshToGrid(rotated, indices, opts, out);
}

/// One-shot STL (binary or ASCII) -> encoded .pvdb; see picovdb_mesh_to_grid.
export fn picovdb_stl_to_grid(bytes: [*]const u8, len: usize, opts: *const MeshToGridOptions, out: *Buffer) i32 {
    out.* = std.mem.zeroes(Buffer);
    if (!validOptions(opts)) return ERROR_BAD_OPTIONS;
    var mesh = picovdb.stl.parse(pages, bytes[0..len]) catch |err| return mapError(err);
    defer mesh.deinit(pages);
    rotate(mesh.vertices, opts.rotate_deg);
    return meshToGrid(mesh.vertices, mesh.triangles, opts, out);
}

fn validOptions(opts: *const MeshToGridOptions) bool {
    // The reciprocal is the voxel size, so it must be finite and nonzero too.
    const voxel_size = 1.0 / opts.voxels_per_unit;
    for (opts.rotate_deg) |deg| {
        if (!std.math.isFinite(deg)) return false;
    }
    return voxel_size > 0 and std.math.isFinite(voxel_size) and
        opts.half_width >= 0 and opts.half_width <= picovdb.mesh_to_grid.MAX_HALF_WIDTH and
        opts.value_type.format() != null;
}

fn rotate(vertices: []f32, rotate_deg: [3]f32) void {
    for ([3]picovdb.stl.Axis{ .x, .y, .z }, rotate_deg) |axis, deg| {
        if (deg != 0) picovdb.stl.rotateVertices(vertices, axis, deg * std.math.pi / 180.0);
    }
}

fn meshToGrid(vertices: []const f32, triangles: []const u32, opts: *const MeshToGridOptions, out: *Buffer) i32 {
    const code = checkMesh(vertices, triangles, opts);
    if (code < 0) return code;
    var file: picovdb.File = .{};
    defer file.deinit(pages);
    const stats = picovdb.mesh_to_grid.meshToGrid(pages, jobsOf(opts), &file, vertices, triangles, gridOptions(opts)) catch |err| return mapError(err);
    return encodeMesh(jobsOf(opts), &file, stats, picovdb.stl.vertexBounds(vertices), opts.max_levels, out);
}

/// Heights in world units, row by row, x first -> encoded .pvdb with a grid of
/// heights and all of its levels. NaN where there is no height.
export fn picovdb_heights_to_grid(heights: [*]const f32, width: u32, depth: u32, opts: *const HeightsToGridOptions, out: *Buffer) i32 {
    out.* = std.mem.zeroes(Buffer);
    const voxel_size = 1.0 / opts.voxels_per_unit;
    if (!(voxel_size > 0 and std.math.isFinite(voxel_size))) return ERROR_BAD_OPTIONS;
    const count = std.math.mul(usize, width, depth) catch return ERROR_BAD_HEIGHTS;
    var file: picovdb.File = .{};
    defer file.deinit(pages);
    picovdb.heights.heightsToGrid(pages, jobsOf(opts), &file, "", &.{.{ .heights = heights[0..count], .width = width, .depth = depth }}, .{
        .voxel_size = voxel_size,
        .step = opts.step,
        .low = given(opts.low),
        .high = given(opts.high),
        .floor = given(opts.floor),
    }, null) catch |err| return mapError(err);
    const code = encodeFile(jobsOf(opts), &file, out);
    if (code < 0) return code;
    const grid = &file.grids.items[0];
    out.stats.active_voxels = picovdb.heights.countCells(&file);
    out.stats.bbox_min = grid.bounds_min;
    out.stats.bbox_max = grid.bounds_max;
    for (&out.stats.world_min, &out.stats.world_max, grid.bounds_min, grid.bounds_max) |*low, *high, min, max| {
        low.* = @as(f32, @floatFromInt(min)) * voxel_size;
        high.* = @as(f32, @floatFromInt(max + 1)) * voxel_size;
    }
    return 0;
}

/// Null for a NaN, which stands for the default.
fn given(value: f32) ?f32 {
    return if (std.math.isNan(value)) null else value;
}

/// The options are those of a mesh or of heights.
fn jobsOf(opts: anytype) picovdb.Jobs {
    return .{ .run = opts.run, .context = opts.context, .count = @max(opts.job_count, 1) };
}

fn gridOptions(opts: *const MeshToGridOptions) picovdb.mesh_to_grid.Options {
    return .{
        .voxel_size = 1.0 / opts.voxels_per_unit,
        .half_width = if (opts.half_width > 0) opts.half_width else picovdb.LEVEL_SET_HALF_WIDTH,
        .format = opts.value_type.format().?,
    };
}

/// Returns an error if a mesh is empty or gets too large.
fn checkMesh(vertices: []const f32, triangles: []const u32, opts: *const MeshToGridOptions) i32 {
    if (triangles.len < 3 or vertices.len < 9) return ERROR_EMPTY_MESH;
    if (opts.max_voxels > 0) {
        const b = picovdb.stl.vertexBounds(vertices);
        const hw = gridOptions(opts).half_width;
        // Upper bound on the voxel count: bbox dilated by the narrow band
        // (without the dilation the bound is exceeded at coarse resolutions).
        var estimate: f64 = 1;
        for (0..3) |axis| {
            const dim: f64 = b[1][axis] - b[0][axis];
            estimate *= @ceil(dim * opts.voxels_per_unit) + 1 + 2 * @as(f64, hw);
        }
        if (estimate > @as(f64, @floatFromInt(opts.max_voxels))) return ERROR_TOO_MANY_VOXELS;
    }
    return 0;
}

fn encodeMesh(jobs: picovdb.Jobs, file: *picovdb.File, stats: picovdb.mesh_to_grid.Stats, b: [2][3]f32, max_levels: u32, out: *Buffer) i32 {
    picovdb.addLevels(pages, jobs, file, max_levels) catch |err| return mapError(err);
    const code = encodeFile(jobs, file, out);
    if (code < 0) return code;
    out.stats = .{
        .active_voxels = stats.active_voxels,
        .surface_voxels = stats.surface_voxels,
        .leaf_count = stats.leaf_count,
        .lower_count = stats.lower_count,
        .upper_count = stats.upper_count,
        .bbox_min = stats.index_bounds_min,
        .bbox_max = stats.index_bounds_max,
        .world_min = b[0],
        .world_max = b[1],
    };
    return 0;
}

/// Gives the bytes of a file, without the stats.
fn encodeFile(jobs: picovdb.Jobs, file: *const picovdb.File, out: *Buffer) i32 {
    const bytes = picovdb.encode(pages, jobs, file, .gzip) catch |err| return mapError(err);
    defer pages.free(bytes);
    const encoded = gpa.dupe(u8, bytes) catch return ERROR_OOM; // for picovdb_buffer_free
    out.data = encoded.ptr;
    out.len = encoded.len;
    return 0;
}

fn mapError(err: error{ OutOfMemory, GridTooLarge, FileTooLarge, NotPicoVDB, InvalidData, UnsupportedVersion, UnsupportedGrid, BadDab, BadBrush, BadChannel, BadRay, BadPoint, BadLevel, BadPage, BadShape, BadPlacement, BadAmount, BadImage, BadOrder, BandTooWide, NoActiveVoxels, NonFiniteVertex, VertexOutOfRange, TriangleIndexOutOfRange, NoHeight, BadHeights, Stopped, InvalidFormat, UnsupportedPolygon, InvalidCharacter }) i32 {
    return switch (err) {
        error.OutOfMemory => ERROR_OOM,
        error.GridTooLarge, error.FileTooLarge => ERROR_TOO_MANY_VOXELS,
        error.NotPicoVDB, error.InvalidData => ERROR_BAD_FILE,
        error.UnsupportedVersion, error.UnsupportedGrid => ERROR_UNSUPPORTED,
        error.BadDab, error.BadBrush, error.BadChannel, error.BadRay, error.BadPoint, error.BadLevel, error.BadPage, error.BadShape, error.BadPlacement, error.BadAmount, error.BadImage, error.BadOrder, error.BandTooWide => ERROR_BAD_OPTIONS,
        error.NoActiveVoxels => ERROR_EMPTY_MESH,
        error.NonFiniteVertex => ERROR_NON_FINITE,
        error.VertexOutOfRange, error.TriangleIndexOutOfRange => ERROR_BAD_GEOMETRY,
        error.NoHeight, error.BadHeights => ERROR_BAD_HEIGHTS,
        error.Stopped => ERROR_STOPPED,
        error.InvalidFormat, error.UnsupportedPolygon, error.InvalidCharacter => ERROR_PARSE,
    };
}

/// Opens the heights of a file, to read.
export fn picovdb_heights_open(bytes: [*]const u8, len: usize, out: *?*picovdb.Heights) i32 {
    out.* = null;
    const heights = gpa.create(picovdb.Heights) catch return ERROR_OOM;
    heights.* = picovdb.Heights.open(gpa, bytes[0..len]) catch |err| {
        gpa.destroy(heights);
        return mapError(err);
    };
    out.* = heights;
    return 0;
}

export fn picovdb_heights_free(heights: ?*picovdb.Heights) void {
    const own = heights orelse return;
    own.deinit(gpa);
    gpa.destroy(own);
}

/// The records of the levels, the values with their tables, or the pages.
export fn picovdb_heights_get_array(heights: *const picovdb.Heights, array: u32, len: *usize) ?[*]const u8 {
    const file = &heights.file;
    const bytes = switch (array) {
        0 => std.mem.sliceAsBytes(file.grids.items),
        1 => file.values.items,
        2 => std.mem.sliceAsBytes(file.heights.items),
        else => return null,
    };
    len.* = bytes.len;
    return bytes.ptr;
}

export fn picovdb_heights_get_boxes(heights: *const picovdb.Heights, page: u32, out: *[256]picovdb.model.SurfaceLeaf) i32 {
    return @intCast(heights.boxes(page, out) catch |err| return mapError(err));
}

/// Returns 1, or 0 outside of the ground.
export fn picovdb_heights_at(heights: *const picovdb.Heights, x: f32, z: f32, out_height: *f32, out_slopes: *[2]f32) i32 {
    const found = heights.at(x, z) catch |err| return mapError(err);
    const point = found orelse return 0;
    out_height.* = point.height;
    out_slopes.* = point.slopes;
    return 1;
}

export fn picovdb_heights_get_info(heights: *const picovdb.Heights, level: u32, out: *picovdb.Heights.Info) i32 {
    out.* = heights.info(level) catch |err| return mapError(err);
    return 0;
}

export fn picovdb_heights_get_rows(heights: *const picovdb.Heights, level: u32, out: [*]f32) i32 {
    heights.rows(level, out) catch |err| return mapError(err);
    return 0;
}

/// Opens a grid of a file by its name, or the first one for null.
export fn picovdb_model_open(bytes: [*]const u8, len: usize, name: ?[*:0]const u8, value_type: ValueType, out: *?*picovdb.Model) i32 {
    out.* = null;
    const format = if (value_type == .keep) null else value_type.format() orelse return ERROR_BAD_OPTIONS;
    var file = picovdb.decode(gpa, bytes[0..len]) catch |err| return mapError(err);
    defer file.deinit(gpa);
    const index = for (file.names.items, 0..) |own, i| {
        if (name == null or std.mem.eql(u8, own, std.mem.span(name.?))) break i;
    } else return ERROR_NO_GRID;
    return give(picovdb.Model.open(gpa, &file, index, format), out);
}

export fn picovdb_model_create(half_width: f32, value_type: ValueType, out: *?*picovdb.Model) i32 {
    out.* = null;
    const format = value_type.format() orelse return ERROR_BAD_OPTIONS;
    if (!(half_width >= 0 and half_width <= picovdb.mesh_to_grid.MAX_HALF_WIDTH)) return ERROR_BAD_OPTIONS;
    return give(picovdb.Model.create(gpa, format, if (half_width > 0) half_width else picovdb.LEVEL_SET_HALF_WIDTH), out);
}

export fn picovdb_model_copy(model: *const picovdb.Model, out: *?*picovdb.Model) i32 {
    out.* = null;
    return give(model.copy(), out);
}

/// Hands a new model to the caller.
fn give(made: anytype, out: *?*picovdb.Model) i32 {
    var model = made catch |err| return mapError(err);
    const own = gpa.create(picovdb.Model) catch {
        model.deinit();
        return ERROR_OOM;
    };
    own.* = model;
    out.* = own;
    return 0;
}

export fn picovdb_model_free(model: ?*picovdb.Model) void {
    const own = model orelse return;
    own.deinit();
    gpa.destroy(own);
}

/// Writes models as the grids of one file, in this order.
export fn picovdb_save(models: [*]const *const picovdb.Model, names: [*]const [*:0]const u8, count: u32, max_levels: u32, out: *?[*]u8, out_len: *usize) i32 {
    out.* = null;
    out_len.* = 0;
    const encoded = save(models[0..count], names[0..count], max_levels) catch |err| return mapError(err);
    out.* = encoded.ptr;
    out_len.* = encoded.len;
    return 0;
}

fn save(models: []const *const picovdb.Model, names: []const [*:0]const u8, max_levels: u32) ![]u8 {
    var saver: picovdb.Saver = .{ .gpa = pages };
    defer saver.deinit();
    try copyTo(&saver, models, names, max_levels);
    return gpa.dupe(u8, try saver.write()); // for picovdb_free
}

fn copyTo(saver: *picovdb.Saver, models: []const *const picovdb.Model, names: []const [*:0]const u8, max_levels: u32) !void {
    const slices = try gpa.alloc([]const u8, names.len);
    defer gpa.free(slices);
    for (slices, names) |*slice, name| slice.* = std.mem.span(name);
    try saver.copy(models, slices, max_levels);
}

export fn picovdb_saver_create(out: *?*picovdb.Saver) i32 {
    out.* = null;
    const saver = gpa.create(picovdb.Saver) catch |err| return mapError(err);
    saver.* = .{ .gpa = pages };
    out.* = saver;
    return 0;
}

export fn picovdb_saver_free(saver: ?*picovdb.Saver) void {
    const own = saver orelse return;
    own.deinit();
    gpa.destroy(own);
}

export fn picovdb_saver_set_jobs(saver: *picovdb.Saver, run: ?picovdb.Jobs.Run, context: ?*anyopaque, count: u32) void {
    saver.jobs = .{ .run = run, .context = context, .count = @max(count, 1) };
}

export fn picovdb_saver_copy(saver: *picovdb.Saver, models: [*]const *const picovdb.Model, names: [*]const [*:0]const u8, count: u32, max_levels: u32) i32 {
    copyTo(saver, models[0..count], names[0..count], max_levels) catch |err| return mapError(err);
    return 0;
}

export fn picovdb_saver_write(saver: *picovdb.Saver, out: *?[*]const u8, out_len: *usize) i32 {
    out.* = null;
    out_len.* = 0;
    const bytes = saver.write() catch |err| return mapError(err);
    out.* = bytes.ptr;
    out_len.* = bytes.len;
    return 0;
}

export fn picovdb_stroke(model: *picovdb.Model, brush: *const Brush, dabs: [*]const picovdb.model.Dab, count: u32) i32 {
    if (model.fills_open > 0) return ERROR_IN_USE;
    const kind = std.enums.fromInt(picovdb.model.Brush.Kind, brush.kind) orelse return ERROR_BAD_OPTIONS;
    model.stroke(.{ .kind = kind, .color = brush.color, .strength = brush.strength }, dabs[0..count]) catch |err| return mapError(err);
    return 0;
}

export fn picovdb_stroke_end(model: *picovdb.Model) void {
    model.endStroke();
}

/// Leaves the other model where it is if there is no placement.
export fn picovdb_combine(model: *picovdb.Model, other: *const picovdb.Model, placement: ?*const picovdb.Placement, op: u32) i32 {
    if (model.fills_open > 0) return ERROR_IN_USE;
    model.combine(other, placement orelse &.{}, std.enums.fromInt(Op, op) orelse return ERROR_BAD_OPTIONS) catch |err| return mapError(err);
    return 0;
}

export fn picovdb_combine_shape(model: *picovdb.Model, shape: *const picovdb.Shape, color: *const picovdb.Color, op: u32) i32 {
    if (model.fills_open > 0) return ERROR_IN_USE;
    model.combineShape(shape, color.*, std.enums.fromInt(Op, op) orelse return ERROR_BAD_OPTIONS) catch |err| return mapError(err);
    return 0;
}

export fn picovdb_offset(model: *picovdb.Model, amount: f32) i32 {
    if (model.fills_open > 0) return ERROR_IN_USE;
    model.offset(amount) catch |err| return mapError(err);
    return 0;
}

const Bytes = extern struct {
    data: ?[*]const u8,
    len: usize,

    fn of(items: anytype) Bytes {
        const bytes = std.mem.sliceAsBytes(items);
        return .{ .data = bytes.ptr, .len = bytes.len };
    }
};

pub const Batch = extern struct {
    kernel: picovdb.fill.Kernel,
    leaf_count: u32,
    result_count: u32,
    pass_count: u32,
    source: u32,
    params: Bytes,
    leaves: Bytes,
    arrays: [6]Bytes,
};

export fn picovdb_fill_offset(model: *picovdb.Model, amount: f32, out: *?*picovdb.Fill) i32 {
    out.* = null;
    if (model.fills_open > 0) return ERROR_IN_USE;
    out.* = picovdb.Fill.offset(gpa, model, amount) catch |err| return mapError(err);
    return 0;
}

export fn picovdb_fill_combine(model: *picovdb.Model, other: *picovdb.Model, placement: ?*const picovdb.Placement, op: u32, out: *?*picovdb.Fill) i32 {
    out.* = null;
    if (model.fills_open > 0) return ERROR_IN_USE;
    out.* = picovdb.Fill.place(gpa, model, other, placement orelse &.{}, std.enums.fromInt(Op, op) orelse return ERROR_BAD_OPTIONS) catch |err| return mapError(err);
    return 0;
}

export fn picovdb_fill_stl(bytes: [*]const u8, len: usize, opts: *const MeshToGridOptions, out: *?*picovdb.Fill) i32 {
    out.* = null;
    if (!validOptions(opts)) return ERROR_BAD_OPTIONS;
    var mesh = picovdb.stl.parse(pages, bytes[0..len]) catch |err| return mapError(err);
    rotate(mesh.vertices, opts.rotate_deg);
    return fillMesh(&mesh, opts, out);
}

export fn picovdb_fill_mesh(points: [*]const f32, point_count: u32, triangles: [*]const u32, triangle_count: u32, opts: *const MeshToGridOptions, out: *?*picovdb.Fill) i32 {
    out.* = null;
    if (!validOptions(opts)) return ERROR_BAD_OPTIONS;
    var mesh: picovdb.stl.Mesh = .{ .vertices = pages.dupe(f32, points[0 .. @as(usize, point_count) * 3]) catch return ERROR_OOM, .triangles = &.{} };
    mesh.triangles = pages.dupe(u32, triangles[0 .. @as(usize, triangle_count) * 3]) catch {
        mesh.deinit(pages);
        return ERROR_OOM;
    };
    rotate(mesh.vertices, opts.rotate_deg);
    return fillMesh(&mesh, opts, out);
}

/// Takes over the mesh.
fn fillMesh(mesh: *picovdb.stl.Mesh, opts: *const MeshToGridOptions, out: *?*picovdb.Fill) i32 {
    const code = checkMesh(mesh.vertices, mesh.triangles, opts);
    if (code < 0) {
        mesh.deinit(pages);
        return code;
    }
    const fill = picovdb.Fill.mesh(pages, jobsOf(opts), mesh.vertices, mesh.triangles, gridOptions(opts)) catch |err| {
        mesh.deinit(pages);
        return mapError(err);
    };
    fill.owned = mesh.*;
    out.* = fill;
    return 0;
}

export fn picovdb_fill_encode(fill: *picovdb.Fill, max_levels: u32, out: *Buffer) i32 {
    out.* = std.mem.zeroes(Buffer);
    var file: picovdb.File = .{};
    defer file.deinit(pages);
    const stats = fill.finishMesh(&file) catch |err| return mapError(err);
    return encodeMesh(fill.what.mesh.jobs, &file, stats, fill.owned.?.bounds(), max_levels, out);
}

/// Returns 1 for a batch, 0 if there are no more, or an error.
export fn picovdb_fill_next(fill: *picovdb.Fill, most: u32, out: *Batch) i32 {
    const batch = (fill.next(most) catch |err| return mapError(err)) orelse return 0;
    out.* = .{
        .kernel = fill.what,
        .leaf_count = batch.params.leaf_count,
        .result_count = batch.params.result_count,
        .pass_count = batch.params.pass_count,
        .source = batch.source,
        .params = .of(batch.params[0..1]),
        .leaves = .of(batch.leaves),
        .arrays = undefined,
    };
    for (&out.arrays, batch.arrays) |*to, bytes| to.* = .of(bytes);
    return 1;
}

export fn picovdb_fill_put(fill: *picovdb.Fill, values: [*]const [512]f32) i32 {
    fill.put(values) catch |err| return mapError(err);
    return 0;
}

export fn picovdb_fill_finish(fill: *picovdb.Fill) i32 {
    fill.finish() catch |err| return mapError(err);
    return 0;
}

export fn picovdb_fill_free(fill: ?*picovdb.Fill) void {
    if (fill) |own| own.deinit();
}

export fn picovdb_sphere(center: *const [3]f32, radius: f32) picovdb.Shape {
    return .sphere(center.*, radius);
}

export fn picovdb_box(center: *const [3]f32, half: *const [3]f32, radius: f32) picovdb.Shape {
    return .box(center.*, half.*, radius);
}

export fn picovdb_capsule(from: *const [3]f32, to: *const [3]f32, radius: f32) picovdb.Shape {
    return .capsule(from.*, to.*, radius);
}

export fn picovdb_cylinder(from: *const [3]f32, to: *const [3]f32, radius: f32) picovdb.Shape {
    return .cylinder(from.*, to.*, radius);
}

export fn picovdb_paint(model: *picovdb.Model, paint: *const picovdb.Paint) i32 {
    if (model.fills_open > 0) return ERROR_IN_USE;
    model.paint(paint) catch |err| return mapError(err);
    return 0;
}

export fn picovdb_paint_color(model: *picovdb.Model, color: *const picovdb.Color) i32 {
    return picovdb_paint(model, &.one(color));
}

export fn picovdb_paint_image(model: *picovdb.Model, pixels: [*]const picovdb.Color, width: u32, height: u32, size: f32) i32 {
    var image = picovdb.model.Image.init(gpa, pixels[0 .. @as(usize, width) * height], width, height, size) catch |err| return mapError(err);
    defer image.deinit(gpa);
    return picovdb_paint(model, &image.paint());
}

/// Functions of a program in the browser. wasm can't point to those, so the
/// module imports two that stand for the ones of the call that is running.
const browser = struct {
    extern "env" fn picovdb_distances(origin: *const [3]f32, step: f32, out: *[512]f32) i32;
    extern "env" fn picovdb_colors(count: u32, points: [*]const [3]f32, normals: [*]const [3]f32, out: [*]picovdb.Color) i32;

    fn distances(_: *const picovdb.Shape, origin: *const [3]f32, step: f32, out: *[512]f32) callconv(.c) i32 {
        return picovdb_distances(origin, step, out);
    }

    fn colors(_: ?*anyopaque, count: u32, points: [*]const [3]f32, normals: [*]const [3]f32, out: [*]picovdb.Color) callconv(.c) i32 {
        return picovdb_colors(count, points, normals, out);
    }

    fn picovdb_browser_shape(min: *const [3]f32, max: *const [3]f32) callconv(.c) picovdb.Shape {
        return .{ .distances = &distances, .min = min.*, .max = max.* };
    }

    fn picovdb_browser_paint(model: *picovdb.Model) callconv(.c) i32 {
        return picovdb_paint(model, &.{ .colors = &colors });
    }
};

comptime {
    if (builtin.target.cpu.arch.isWasm()) {
        @export(&browser.picovdb_browser_shape, .{ .name = "picovdb_browser_shape" });
        @export(&browser.picovdb_browser_paint, .{ .name = "picovdb_browser_paint" });
    }
}

/// Returns 1, 0 if there is nothing to undo, or an error.
export fn picovdb_undo(model: *picovdb.Model) i32 {
    if (model.fills_open > 0) return ERROR_IN_USE;
    return @intFromBool(model.undo() catch |err| return mapError(err));
}

export fn picovdb_redo(model: *picovdb.Model) i32 {
    if (model.fills_open > 0) return ERROR_IN_USE;
    return @intFromBool(model.redo() catch |err| return mapError(err));
}

/// Returns 1 for a hit, 0 for none, or an error.
export fn picovdb_trace(model: *const picovdb.Model, origin: *const [3]f32, direction: *const [3]f32, furthest: f32, when: u32, out: *picovdb.ray.Hit) i32 {
    const hit = model.trace(origin.*, direction.*, furthest, std.enums.fromInt(picovdb.Model.When, when) orelse return ERROR_BAD_OPTIONS) catch |err| return mapError(err);
    out.* = hit orelse return 0;
    return 1;
}

/// Returns 1 for a hit, 0 for none, or an error.
export fn picovdb_closest(model: *const picovdb.Model, point: *const [3]f32, furthest: f32, out: *picovdb.ray.Hit) i32 {
    out.* = model.closest(point.*, furthest) catch |err| return mapError(err);
    return @intFromBool(out.surface != picovdb.NONE);
}

export fn picovdb_get_history(model: *const picovdb.Model, out: *picovdb.Model.History) void {
    out.* = model.history();
}

export fn picovdb_set_undo_limit(model: *picovdb.Model, bytes: usize) void {
    model.setUndoLimit(bytes);
}

export fn picovdb_make_room(model: *picovdb.Model) i32 {
    if (model.fills_open > 0) return ERROR_IN_USE;
    return @intFromBool(model.makeRoom() catch |err| return mapError(err));
}

export fn picovdb_set_jobs(model: *picovdb.Model, run: ?picovdb.Jobs.Run, context: ?*anyopaque, count: u32) void {
    model.jobs = .{ .run = run, .context = context, .count = @max(count, 1) };
}

export fn picovdb_channel(model: *picovdb.Model, name: [*:0]const u8, value_type: ValueType, components: u32, fill: [*]const u8, out_array: *u32) i32 {
    if (model.fills_open > 0) return ERROR_IN_USE;
    const format = value_type.format() orelse return ERROR_BAD_OPTIONS;
    const numbers = std.math.cast(u8, components) orelse return ERROR_BAD_OPTIONS;
    const size = picovdb.formatSize(format) * numbers;
    out_array.* = model.channel(std.mem.span(name), format, numbers, fill[0..size]) catch |err| return mapError(err);
    return 0;
}

/// Returns null if there is no such array.
export fn picovdb_get_array(model: *picovdb.Model, array: u32, len: *usize) ?[*]u8 {
    len.* = 0;
    const bytes = model.bytesOf(@fromBackingInt(@intCast(array))) orelse return null;
    len.* = bytes.len;
    return bytes.ptr;
}

export fn picovdb_take_changes(model: *picovdb.Model, out: [*]picovdb.model.Range, capacity: u32) u32 {
    return @intCast(model.takeChanges(out[0..capacity]));
}

export fn picovdb_take_changed_regions(model: *picovdb.Model, out: [*][3]i32, capacity: u32) u32 {
    return @intCast(model.takeChangedRegions(out[0..capacity]));
}

export fn picovdb_surface_leaves(model: *const picovdb.Model, region: *const [3]i32, out: *[4096]picovdb.model.SurfaceLeaf) u32 {
    return @intCast(model.surfaceLeaves(region.*, out));
}

// A minimal one-triangle binary STL: 80-byte header, u32 count, one 50-byte
// triangle record (normal + 3 vertices + attribute).
fn writeTestStl(buf: *[134]u8) void {
    @memset(buf, 0);
    std.mem.writeInt(u32, buf[80..84], 1, .little);
    const verts = [9]f32{ 0, 0, 0, 1, 0, 0, 0, 1, 0 };
    var off: usize = 84 + 12;
    for (verts) |v| {
        std.mem.writeInt(u32, buf[off..][0..4], @bitCast(v), .little);
        off += 4;
    }
}

const test_options = MeshToGridOptions{
    .max_voxels = 0,
    .voxels_per_unit = 4,
    .half_width = 0,
    .value_type = .f32,
    .rotate_deg = .{ 0, 0, 0 },
    .max_levels = 0,
    .job_count = 0,
    .run = null,
    .context = null,
};

test "info and convert roundtrip" {
    var stl_buf: [134]u8 = undefined;
    writeTestStl(&stl_buf);

    var info: MeshInfo = undefined;
    try std.testing.expectEqual(@as(i32, 0), picovdb_stl_info(&stl_buf, stl_buf.len, &info));
    try std.testing.expectEqual(@as(u32, 1), info.triangle_count);
    try std.testing.expectEqual(@as(f32, 1), info.bbox_max[0]);

    var out: Buffer = undefined;
    try std.testing.expectEqual(@as(i32, 0), picovdb_stl_to_grid(&stl_buf, stl_buf.len, &test_options, &out));
    defer picovdb_buffer_free(&out);

    try std.testing.expect(out.stats.active_voxels > 0);
    var file = try picovdb.decode(std.testing.allocator, out.data.?[0..out.len]);
    defer file.deinit(std.testing.allocator);
    try std.testing.expectEqual(out.stats.leaf_count, file.leaves.items.len);
}

test "levels of a mesh" {
    // A tetrahedron, 200 voxels across.
    const points = [_]f32{ 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1 };
    const triangles = [_]u32{ 0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3 };
    const Lent = struct {
        fn run(calls: ?*anyopaque, job: picovdb.Jobs.Job, work: *anyopaque, count: u32) callconv(.c) void {
            @as(*u32, @ptrCast(@alignCast(calls))).* += 1;
            for (0..count) |i| job(work, @intCast(count - 1 - i));
        }
    };
    for ([_]u32{ 0, std.math.maxInt(u32) }, [_]usize{ 1, 2 }) |max_levels, count| {
        var options = test_options;
        options.voxels_per_unit = 200;
        options.max_levels = max_levels;
        var out: Buffer = undefined;
        try std.testing.expectEqual(0, picovdb_mesh_to_grid(&points, 4, &triangles, 4, &options, &out));
        defer picovdb_buffer_free(&out);
        var calls: u32 = 0;
        options.job_count = 4;
        options.run = Lent.run;
        options.context = &calls;
        var with_jobs: Buffer = undefined;
        try std.testing.expectEqual(0, picovdb_mesh_to_grid(&points, 4, &triangles, 4, &options, &with_jobs));
        defer picovdb_buffer_free(&with_jobs);
        try std.testing.expect(calls > 0);
        try std.testing.expectEqualSlices(u8, out.data.?[0..out.len], with_jobs.data.?[0..with_jobs.len]);
        var file = try picovdb.decode(std.testing.allocator, out.data.?[0..out.len]);
        defer file.deinit(std.testing.allocator);
        try std.testing.expectEqual(count, file.grids.items.len);
    }
}

test "heights" {
    const nan = std.math.nan(f32);
    const allocator = std.testing.allocator;
    const width = 300;
    const heights = try allocator.alloc(f32, width * width);
    defer allocator.free(heights);
    for (heights, 0..) |*height, i| height.* = 10 + @sin(@as(f32, @floatFromInt(i % width)) * 0.1) * @cos(@as(f32, @floatFromInt(i / width)) * 0.07);
    var options: HeightsToGridOptions = .{ .voxels_per_unit = 4, .step = 0, .low = nan, .high = nan, .floor = nan, .job_count = 0, .run = null, .context = null };
    var out: Buffer = undefined;
    try std.testing.expectEqual(0, picovdb_heights_to_grid(heights.ptr, width, width, &options, &out));
    defer picovdb_buffer_free(&out);
    try std.testing.expectEqual(299 * 299, out.stats.active_voxels);
    try std.testing.expectEqual([3]i32{ 0, 35, 0 }, out.stats.bbox_min);
    try std.testing.expectEqual([3]i32{ 298, 43, 298 }, out.stats.bbox_max);
    try std.testing.expectEqual([3]f32{ 0, 8.75, 0 }, out.stats.world_min);
    try std.testing.expectEqual([3]f32{ 74.75, 11, 74.75 }, out.stats.world_max);
    try std.testing.expectEqual(0, out.stats.surface_voxels + out.stats.leaf_count + out.stats.lower_count + out.stats.upper_count);
    var file = try picovdb.decode(allocator, out.data.?[0..out.len]);
    defer file.deinit(allocator);
    try std.testing.expectEqual(3, file.grids.items.len);
    try std.testing.expectEqualStrings("", file.names.items[0]);

    const Lent = struct {
        fn run(calls: ?*anyopaque, job: picovdb.Jobs.Job, work: *anyopaque, count: u32) callconv(.c) void {
            @as(*u32, @ptrCast(@alignCast(calls))).* += 1;
            for (0..count) |i| job(work, @intCast(count - 1 - i));
        }
    };
    var calls: u32 = 0;
    options.job_count = 4;
    options.run = Lent.run;
    options.context = &calls;
    var with_jobs: Buffer = undefined;
    try std.testing.expectEqual(0, picovdb_heights_to_grid(heights.ptr, width, width, &options, &with_jobs));
    defer picovdb_buffer_free(&with_jobs);
    try std.testing.expect(calls > 0);
    try std.testing.expectEqualSlices(u8, out.data.?[0..out.len], with_jobs.data.?[0..with_jobs.len]);

    // The counts say that a tile isn't there.
    heights[width + 1] = nan;
    var holed: Buffer = undefined;
    try std.testing.expectEqual(0, picovdb_heights_to_grid(heights.ptr, width, width, &options, &holed));
    defer picovdb_buffer_free(&holed);
    try std.testing.expectEqual(299 * 299 - 128 * 128, holed.stats.active_voxels);

    var none: Buffer = undefined;
    heights[0] = nan;
    try std.testing.expectEqual(ERROR_BAD_HEIGHTS, picovdb_heights_to_grid(heights.ptr, width, width, &options, &none));
    try std.testing.expect(none.data == null);
    heights[0] = 10;
    try std.testing.expectEqual(ERROR_BAD_HEIGHTS, picovdb_heights_to_grid(heights.ptr, 1, width, &options, &none));
    try std.testing.expectEqual(ERROR_BAD_HEIGHTS, picovdb_heights_to_grid(heights.ptr, 0, 0, &options, &none));
    options.floor = 10;
    try std.testing.expectEqual(ERROR_BAD_HEIGHTS, picovdb_heights_to_grid(heights.ptr, width, width, &options, &none));
    options.floor = nan;
    options.step = 0.3;
    try std.testing.expectEqual(ERROR_BAD_HEIGHTS, picovdb_heights_to_grid(heights.ptr, width, width, &options, &none));
    options.step = 0;
    for ([_]f32{ 0, -1, std.math.inf(f32), nan }) |voxels_per_unit| {
        options.voxels_per_unit = voxels_per_unit;
        try std.testing.expectEqual(ERROR_BAD_OPTIONS, picovdb_heights_to_grid(heights.ptr, width, width, &options, &none));
    }

    // A grid of heights can't be edited.
    var model: ?*picovdb.Model = null;
    try std.testing.expectEqual(ERROR_UNSUPPORTED, picovdb_model_open(out.data.?, out.len, null, .keep, &model));

    // It can be read.
    var opened: ?*picovdb.Heights = null;
    try std.testing.expectEqual(0, picovdb_heights_open(out.data.?, out.len, &opened));
    defer picovdb_heights_free(opened);
    const ground = opened.?;
    for ([_][]const u8{ std.mem.sliceAsBytes(file.grids.items), file.values.items, std.mem.sliceAsBytes(file.heights.items) }, 0..) |bytes, array| {
        var len: usize = 0;
        const own = picovdb_heights_get_array(ground, @intCast(array), &len).?;
        try std.testing.expectEqualSlices(u8, bytes, own[0..len]);
    }
    var len: usize = 0;
    try std.testing.expectEqual(null, picovdb_heights_get_array(ground, 3, &len));
    var level: picovdb.Heights.Info = undefined;
    try std.testing.expectEqual(0, picovdb_heights_get_info(ground, 1, &level));
    try std.testing.expectEqual([2]u32{ 151, 151 }, [2]u32{ level.width, level.depth });
    try std.testing.expectEqual(ERROR_BAD_OPTIONS, picovdb_heights_get_info(ground, 3, &level));
    const rows = try allocator.alloc(f32, 151 * 151);
    defer allocator.free(rows);
    try std.testing.expectEqual(0, picovdb_heights_get_rows(ground, 1, rows.ptr));
    try std.testing.expectEqual(ERROR_BAD_OPTIONS, picovdb_heights_get_rows(ground, 3, rows.ptr));
    var height: f32 = 0;
    var slopes: [2]f32 = undefined;
    try std.testing.expectEqual(1, picovdb_heights_at(ground, 20, 14, &height, &slopes));
    try std.testing.expectEqual(rows[7 * 151 + 10], height);
    try std.testing.expectApproxEqAbs(4 * heights[14 * width + 20], height, 1.0 / 256.0);
    try std.testing.expectEqual(0, picovdb_heights_at(ground, -0.01, 14, &height, &slopes));
    try std.testing.expectEqual(ERROR_BAD_OPTIONS, picovdb_heights_at(ground, 20, nan, &height, &slopes));
    var boxes: [256]picovdb.model.SurfaceLeaf = undefined;
    try std.testing.expectEqual(256, picovdb_heights_get_boxes(ground, 0, &boxes));
    try std.testing.expectEqual(ERROR_BAD_OPTIONS, picovdb_heights_get_boxes(ground, 1 << 20, &boxes));

    // Files of anything else, and broken ones, can't.
    var stl_buf: [134]u8 = undefined;
    writeTestStl(&stl_buf);
    var mesh: Buffer = undefined;
    try std.testing.expectEqual(0, picovdb_stl_to_grid(&stl_buf, stl_buf.len, &test_options, &mesh));
    defer picovdb_buffer_free(&mesh);
    var other: ?*picovdb.Heights = null;
    try std.testing.expectEqual(ERROR_UNSUPPORTED, picovdb_heights_open(mesh.data.?, mesh.len, &other));
    try std.testing.expectEqual(ERROR_BAD_FILE, picovdb_heights_open(out.data.?, out.len / 2, &other));
    try std.testing.expectEqual(null, other);
    picovdb_heights_free(null);
}

test "error codes" {
    var stl_buf: [134]u8 = undefined;
    writeTestStl(&stl_buf);
    var out: Buffer = undefined;

    const garbage = "not an stl at all, definitely not";
    var info: MeshInfo = undefined;
    try std.testing.expectEqual(ERROR_PARSE, picovdb_stl_info(garbage.ptr, garbage.len, &info));

    var opts = test_options;
    for ([_]f32{ 0, -1, std.math.inf(f32), std.math.nan(f32) }) |voxels_per_unit| {
        opts.voxels_per_unit = voxels_per_unit;
        try std.testing.expectEqual(ERROR_BAD_OPTIONS, picovdb_stl_to_grid(&stl_buf, stl_buf.len, &opts, &out));
        try std.testing.expect(out.data == null);
    }
    opts = test_options;
    opts.half_width = std.math.nan(f32);
    try std.testing.expectEqual(ERROR_BAD_OPTIONS, picovdb_stl_to_grid(&stl_buf, stl_buf.len, &opts, &out));

    opts = test_options;
    opts.value_type = @fromBackingInt(@intCast(4));
    try std.testing.expectEqual(ERROR_BAD_OPTIONS, picovdb_stl_to_grid(&stl_buf, stl_buf.len, &opts, &out));

    const points = [9]f32{ 0, 0, 0, 1, 0, 0, 0, 1, 0 };
    const bad_triangle = [3]u32{ 0, 1, 1 << 20 };
    try std.testing.expectEqual(ERROR_BAD_GEOMETRY, picovdb_mesh_to_grid(&points, 3, &bad_triangle, 1, &test_options, &out));
    try std.testing.expect(out.data == null);

    // The unit triangle at vpu=4 dilates to ~12^3 voxels; a limit of 10 must
    // reject it, a generous one must not.
    opts = test_options;
    opts.max_voxels = 10;
    try std.testing.expectEqual(ERROR_TOO_MANY_VOXELS, picovdb_stl_to_grid(&stl_buf, stl_buf.len, &opts, &out));
    try std.testing.expect(out.data == null);
    opts.max_voxels = 1 << 20;
    try std.testing.expectEqual(@as(i32, 0), picovdb_stl_to_grid(&stl_buf, stl_buf.len, &opts, &out));
    picovdb_buffer_free(&out);
}

test "models are edited and saved through C" {
    var arms: ?*picovdb.Model = null;
    try std.testing.expectEqual(0, picovdb_model_create(0, .u16, &arms));
    defer picovdb_model_free(arms);
    var body: ?*picovdb.Model = null;
    try std.testing.expectEqual(0, picovdb_model_create(2, .u8, &body));
    defer picovdb_model_free(body);

    const dabs = [_]picovdb.model.Dab{.{ .from = .{ 0, 0, 0 }, .to = .{ 20, 0, 0 }, .radius = 10 }};
    const add: Brush = .{ .kind = @backingInt(picovdb.model.Brush.Kind.add), .color = .{ 255, 0, 0, 255 }, .strength = 0 };
    try std.testing.expectEqual(0, picovdb_stroke(arms.?, &add, &dabs, 1));
    try std.testing.expectEqual(0, picovdb_stroke(body.?, &add, &dabs, 1));
    // From above onto the arm, and past it.
    var hit: picovdb.ray.Hit = undefined;
    try std.testing.expectEqual(1, picovdb_trace(arms.?, &.{ 5, 0, 50 }, &.{ 0, 0, -2 }, 100, 0, &hit));
    try std.testing.expectApproxEqAbs(40, hit.distance, 0.01);
    try std.testing.expectApproxEqAbs(1, hit.normal[2], 0.01);
    try std.testing.expectEqual(0, picovdb_trace(arms.?, &.{ 5, 0, 50 }, &.{ 0, 0, -2 }, 100, 1, &hit));
    try std.testing.expectEqual(0, picovdb_trace(arms.?, &.{ 5, 0, 50 }, &.{ 0, 0, -2 }, 39, 0, &hit));
    try std.testing.expectEqual(0, picovdb_trace(arms.?, &.{ 5, 11, 50 }, &.{ 0, 0, -2 }, std.math.inf(f32), 0, &hit));
    const nan = std.math.nan(f32);
    for ([_][3]f32{ .{ 0, 0, 0 }, .{ 0, nan, 1 }, .{ std.math.inf(f32), 0, 0 } }) |bad| try std.testing.expectEqual(ERROR_BAD_OPTIONS, picovdb_trace(arms.?, &.{ 5, 0, 50 }, &bad, 100, 0, &hit));
    for ([_]f32{ -1, nan }) |bad| try std.testing.expectEqual(ERROR_BAD_OPTIONS, picovdb_trace(arms.?, &.{ 5, 0, 50 }, &.{ 0, 0, -1 }, bad, 0, &hit));
    try std.testing.expectEqual(ERROR_BAD_OPTIONS, picovdb_trace(arms.?, &.{ 5, 0, 50 }, &.{ 0, 0, -1 }, 100, 2, &hit));
    try std.testing.expectEqual(1, picovdb_closest(arms.?, &.{ 5, 0, 50 }, 100, &hit));
    try std.testing.expectApproxEqAbs(40, hit.distance, 0.01);
    try std.testing.expectApproxEqAbs(1, hit.normal[2], 0.01);
    try std.testing.expectEqual(1, picovdb_closest(arms.?, &.{ 5, 0, 3 }, std.math.inf(f32), &hit));
    try std.testing.expectApproxEqAbs(-7, hit.distance, 0.01);
    try std.testing.expectApproxEqAbs(1, hit.normal[2], 0.01);
    for ([_]f32{ 50, 3 }, [_]f32{ 39, -6 }) |z, distance| {
        try std.testing.expectEqual(0, picovdb_closest(arms.?, &.{ 5, 0, z }, @abs(distance), &hit));
        try std.testing.expectEqual(distance, hit.distance);
        try std.testing.expectEqual([3]f32{ 0, 0, 0 }, hit.normal);
    }
    for ([_]f32{ nan, std.math.inf(f32), 1e10 }) |bad| try std.testing.expectEqual(ERROR_BAD_OPTIONS, picovdb_closest(arms.?, &.{ 0, bad, 0 }, 100, &hit));
    for ([_]f32{ -1, nan }) |bad| try std.testing.expectEqual(ERROR_BAD_OPTIONS, picovdb_closest(arms.?, &.{ 0, 0, 0 }, bad, &hit));
    picovdb_stroke_end(arms.?);
    try std.testing.expectEqual(1, picovdb_undo(arms.?));
    try std.testing.expectEqual(0, picovdb_closest(arms.?, &.{ 0, 0, 0 }, std.math.inf(f32), &hit));
    try std.testing.expectEqual(std.math.inf(f32), hit.distance);
    try std.testing.expectEqual(0, picovdb_undo(arms.?));
    var history: picovdb.Model.History = undefined;
    picovdb_get_history(arms.?, &history);
    try std.testing.expectEqual(picovdb.Model.History{ .oldest = 0, .current = 0, .newest = 1 }, history);
    try std.testing.expectEqual(1, picovdb_redo(arms.?));
    try std.testing.expectEqual(0, picovdb_redo(arms.?));
    var smooth: Brush = .{ .kind = @backingInt(picovdb.model.Brush.Kind.smooth), .color = @splat(0), .strength = 0 };
    const end = [_]picovdb.model.Dab{.{ .from = .{ 30, 0, 0 }, .to = .{ 30, 0, 0 }, .radius = 8 }};
    try std.testing.expectEqual(0, picovdb_stroke(arms.?, &smooth, &end, 1));
    try std.testing.expect(!arms.?.in_stroke);
    smooth.strength = 0.5;
    try std.testing.expectEqual(0, picovdb_stroke(arms.?, &smooth, &end, 1));
    try std.testing.expect(arms.?.in_stroke);
    smooth.strength = 2;
    try std.testing.expectEqual(ERROR_BAD_OPTIONS, picovdb_stroke(arms.?, &smooth, &end, 1));
    picovdb_stroke_end(arms.?);
    const move: Brush = .{ .kind = @backingInt(picovdb.model.Brush.Kind.move), .color = @splat(0), .strength = 1 };
    try std.testing.expectEqual(0, picovdb_stroke(arms.?, &move, &end, 1)); // it goes nowhere
    try std.testing.expect(!arms.?.in_stroke);
    try std.testing.expectEqual(0, picovdb_stroke(arms.?, &move, &.{.{ .from = .{ 30, 0, 0 }, .to = .{ 30, 4, 0 }, .radius = 8 }}, 1));
    try std.testing.expect(arms.?.in_stroke);
    picovdb_stroke_end(arms.?);
    picovdb_set_undo_limit(arms.?, 0);
    try std.testing.expectEqual(0, picovdb_undo(arms.?));

    var gloss: u32 = 0;
    try std.testing.expectEqual(0, picovdb_channel(arms.?, "gloss", .u16, 6, &@as([12]u8, @splat(1)), &gloss));
    try std.testing.expectEqual(6, gloss);
    var len: usize = 0;
    try std.testing.expect(picovdb_get_array(arms.?, gloss, &len) != null);
    try std.testing.expect(len > 0 and len % 12 == 0);
    try std.testing.expectEqual(null, picovdb_get_array(arms.?, gloss + 1, &len));
    var ranges: [16]picovdb.model.Range = undefined;
    try std.testing.expect(picovdb_take_changes(arms.?, &ranges, ranges.len) >= 7);
    var regions: [8][3]i32 = undefined;
    try std.testing.expect(picovdb_take_changed_regions(arms.?, &regions, regions.len) > 0);
    var leaves: [4096]picovdb.model.SurfaceLeaf = undefined;
    try std.testing.expect(picovdb_surface_leaves(arms.?, &regions[0], &leaves) > 0);
    try std.testing.expectEqual(0, picovdb_surface_leaves(arms.?, &@splat(1 << 20), &leaves));

    var bytes: ?[*]u8 = null;
    try std.testing.expectEqual(0, picovdb_save(&.{ arms.?, body.? }, &.{ "arms", "body" }, 2, 0, &bytes, &len));
    defer picovdb_free(bytes.?, len);
    var saver: ?*picovdb.Saver = null;
    try std.testing.expectEqual(0, picovdb_saver_create(&saver));
    defer picovdb_saver_free(saver);
    picovdb_saver_set_jobs(saver.?, null, null, 0);
    for (0..2) |_| {
        try std.testing.expectEqual(0, picovdb_saver_copy(saver.?, &.{ arms.?, body.? }, &.{ "arms", "body" }, 2, 0));
        var same: ?[*]const u8 = null;
        var same_len: usize = 0;
        try std.testing.expectEqual(0, picovdb_saver_write(saver.?, &same, &same_len));
        try std.testing.expectEqualSlices(u8, bytes.?[0..len], same.?[0..same_len]);
    }
    var again: ?*picovdb.Model = null;
    try std.testing.expectEqual(0, picovdb_model_open(bytes.?, len, "body", .keep, &again));
    try std.testing.expectEqual(2, again.?.file.grids.items[0].outside);
    try std.testing.expectEqual(@backingInt(picovdb.Format.u8), again.?.file.grids.items[0].format);
    picovdb_model_free(again);
    try std.testing.expectEqual(0, picovdb_model_open(bytes.?, len, "body", .u16, &again));
    try std.testing.expectEqual(@backingInt(picovdb.Format.u16), again.?.file.grids.items[0].format);
    picovdb_model_free(again);
    try std.testing.expectEqual(ERROR_BAD_OPTIONS, picovdb_model_open(bytes.?, len, "body", @fromBackingInt(@intCast(9)), &again));
    try std.testing.expectEqual(0, picovdb_model_open(bytes.?, len, null, .keep, &again));
    try std.testing.expectEqual(3, again.?.file.grids.items[0].outside);
    try std.testing.expectEqual(1, again.?.file.channels.items.len);
    picovdb_model_free(again);

    try std.testing.expectEqual(ERROR_NO_GRID, picovdb_model_open(bytes.?, len, "legs", .keep, &again));
    try std.testing.expectEqual(null, again);
    try std.testing.expectEqual(ERROR_BAD_FILE, picovdb_model_open(bytes.?, len / 2, null, .keep, &again));
    try std.testing.expectEqual(ERROR_BAD_OPTIONS, picovdb_model_create(std.math.nan(f32), .u16, &again));
    try std.testing.expectEqual(ERROR_BAD_OPTIONS, picovdb_model_create(3, @fromBackingInt(@intCast(9)), &again));
    try std.testing.expectEqual(ERROR_BAD_OPTIONS, picovdb_model_create(3, .keep, &again));
    try std.testing.expectEqual(ERROR_BAD_OPTIONS, picovdb_stroke(arms.?, &.{ .kind = 9, .color = @splat(0), .strength = 1 }, &dabs, 1));
    var bad = dabs;
    bad[0].radius = std.math.nan(f32);
    try std.testing.expectEqual(ERROR_BAD_OPTIONS, picovdb_stroke(arms.?, &add, &bad, 1));
    try std.testing.expectEqual(ERROR_BAD_OPTIONS, picovdb_channel(arms.?, "gloss", .u8, 1, &.{0}, &gloss));
    picovdb_model_free(null);
    picovdb_saver_free(null);
}

test "whole models are joined, copied and painted through C" {
    const join, const cut, const both = .{ 0, 1, 2 };
    var body: ?*picovdb.Model = null;
    try std.testing.expectEqual(0, picovdb_model_create(0, .u16, &body));
    defer picovdb_model_free(body);
    const red: picovdb.Color = .{ 255, 0, 0, 255 };
    const bare: picovdb.Color = @splat(0);
    try std.testing.expectEqual(0, picovdb_combine_shape(body.?, &picovdb_box(&.{ 0, 0, 0 }, &.{ 20, 4, 9 }, 1), &bare, join));
    try std.testing.expectEqual(0, picovdb_combine_shape(body.?, &picovdb_sphere(&.{ 20, 0, 0 }, 9), &red, join));
    try std.testing.expectEqual(0, picovdb_combine_shape(body.?, &picovdb_cylinder(&.{ 0, -9, 0 }, &.{ 0, 9, 0 }, 3), &red, cut));
    try std.testing.expectEqual(0, picovdb_combine_shape(body.?, &picovdb_capsule(&.{ -9, 0, 0 }, &.{ 30, 0, 0 }, 12), &bare, both));
    var hit: picovdb.ray.Hit = undefined;
    try std.testing.expectEqual(1, picovdb_trace(body.?, &.{ 20, 50, 0 }, &.{ 0, -1, 0 }, 100, 0, &hit));
    try std.testing.expectApproxEqAbs(41, hit.distance, 0.01);
    try std.testing.expectEqual(0, picovdb_trace(body.?, &.{ 0.5, 50, 0.5 }, &.{ 0, -1, 0 }, 100, 0, &hit));

    var other: ?*picovdb.Model = null;
    try std.testing.expectEqual(0, picovdb_model_copy(body.?, &other));
    defer picovdb_model_free(other);
    // Half as large, turned about z so that x is up, and off to the side.
    const placement: picovdb.Placement = .{ .scale = 0.5, .rotation = .{ 0, 0, 0.70710678, 0.70710678 }, .move = .{ 0, 0, 100 } };
    try std.testing.expectEqual(0, picovdb_combine(body.?, other.?, &placement, join));
    try std.testing.expectEqual(1, picovdb_trace(body.?, &.{ 0, 50, 100 }, &.{ 0, -1, 0 }, 100, 0, &hit));
    try std.testing.expectApproxEqAbs(50 - 14.5, hit.distance, 0.05);
    try std.testing.expectEqual(0, picovdb_combine(body.?, other.?, null, cut));
    try std.testing.expectEqual(0, picovdb_trace(body.?, &.{ 20, 50, 0 }, &.{ 0, -1, 0 }, 100, 0, &hit));

    const Halves = struct {
        fn color(context: ?*anyopaque, count: u32, points: [*]const [3]f32, _: [*]const [3]f32, out: [*]picovdb.Color) callconv(.c) i32 {
            const limit = @as(*const f32, @ptrCast(@alignCast(context orelse return 7))).*;
            for (points[0..count], out[0..count]) |p, *to| to.* = if (p[0] < limit) .{ 1, 2, 3, 255 } else .{ 4, 5, 6, 255 };
            return 0;
        }
    };
    const limit: f32 = 20;
    try std.testing.expectEqual(ERROR_STOPPED, picovdb_paint(other.?, &.{ .colors = Halves.color }));
    try std.testing.expectEqual(0, picovdb_paint(other.?, &.{ .colors = Halves.color, .context = @constCast(&limit) }));
    try std.testing.expectEqual(1, picovdb_trace(other.?, &.{ 24, 50, 0 }, &.{ 0, -1, 0 }, 100, 0, &hit));
    const file = &other.?.file;
    try std.testing.expectEqual(picovdb.Color{ 4, 5, 6, 255 }, file.colorsOf(&file.grids.items[0], hit.surface, 1)[0]);
    try std.testing.expectEqual(0, picovdb_paint_color(other.?, &red));
    try std.testing.expectEqual(1, picovdb_trace(other.?, &.{ 24, 50, 0 }, &.{ 0, -1, 0 }, 100, 0, &hit));
    try std.testing.expectEqual(red, file.colorsOf(&file.grids.items[0], hit.surface, 1)[0]);
    try std.testing.expectEqual(0, picovdb_paint_image(other.?, &.{ .{ 9, 9, 9, 255 }, .{ 9, 9, 9, 255 } }, 2, 1, 30));
    try std.testing.expectEqual(1, picovdb_trace(other.?, &.{ 24, 50, 0 }, &.{ 0, -1, 0 }, 100, 0, &hit));
    try std.testing.expectEqual(picovdb.Color{ 9, 9, 9, 255 }, file.colorsOf(&file.grids.items[0], hit.surface, 1)[0]);

    try std.testing.expectEqual(0, picovdb_offset(other.?, 1.5));
    try std.testing.expectEqual(1, picovdb_trace(other.?, &.{ 20, 50, 0 }, &.{ 0, -1, 0 }, 100, 0, &hit));
    try std.testing.expectApproxEqAbs(39.5, hit.distance, 0.02);
    try std.testing.expectEqual(picovdb.Color{ 9, 9, 9, 255 }, file.colorsOf(&file.grids.items[0], hit.surface, 1)[0]);

    try std.testing.expectEqual(ERROR_BAD_OPTIONS, picovdb_offset(other.?, std.math.inf(f32)));
    try std.testing.expectEqual(ERROR_TOO_MANY_VOXELS, picovdb_offset(other.?, 1e9));
    try std.testing.expectEqual(ERROR_BAD_OPTIONS, picovdb_paint_image(other.?, &.{red}, 1, 1, 0));
    try std.testing.expectEqual(ERROR_BAD_OPTIONS, picovdb_combine(body.?, other.?, null, 3));
    try std.testing.expectEqual(ERROR_BAD_OPTIONS, picovdb_combine(body.?, other.?, &.{ .scale = 0 }, join));
    try std.testing.expectEqual(ERROR_BAD_OPTIONS, picovdb_combine_shape(body.?, &picovdb_sphere(&.{ 0, 0, 0 }, std.math.nan(f32)), &red, join));
}

test "distances of a kernel go in through C" {
    const join, const cut = .{ 0, 1 };
    const red: picovdb.Color = .{ 255, 0, 0, 255 };
    var body: ?*picovdb.Model = null;
    try std.testing.expectEqual(0, picovdb_model_create(0, .u16, &body));
    defer picovdb_model_free(body);
    var ball: ?*picovdb.Model = null;
    try std.testing.expectEqual(0, picovdb_model_create(0, .u16, &ball));
    defer picovdb_model_free(ball);
    try std.testing.expectEqual(0, picovdb_combine_shape(body.?, &picovdb_box(&.{ 0, 0, 0 }, &.{ 20, 4, 9 }, 1), &@splat(0), join));
    try std.testing.expectEqual(0, picovdb_combine_shape(ball.?, &picovdb_sphere(&.{ 0, 0, 0 }, 10), &red, join));

    var values: [64][512]f32 = undefined;
    var hit: picovdb.ray.Hit = undefined;
    for ([_]bool{ false, true }) |is_finished| {
        var fill: ?*picovdb.Fill = null;
        try std.testing.expectEqual(0, picovdb_fill_combine(body.?, ball.?, &.{ .scale = 1.2, .move = .{ 20.5, 0, 0 } }, join, &fill));
        var batch: Batch = undefined;
        while (picovdb_fill_next(fill.?, 1, &batch) == 1) {
            try std.testing.expectEqual(.place, batch.kernel);
            try std.testing.expectEqual(@sizeOf(picovdb.fill.Params), batch.params.len);
            try std.testing.expectEqual(@sizeOf(picovdb.fill.Leaf) * batch.leaf_count, batch.leaves.len);
            try std.testing.expectEqual(@sizeOf(picovdb.Leaf) * ball.?.file.leaves.items.len, batch.arrays[4].len);
            const leaves: [*]const picovdb.fill.Leaf = @ptrCast(@alignCast(batch.leaves.data.?));
            for (leaves[0..batch.result_count], values[0..batch.result_count]) |*leaf, *to| for (to, 0..) |*v, n| {
                const x: f32 = @as(f32, @floatFromInt(leaf.origin[0] + @as(i32, @intCast(n / 64)))) - 20.5;
                const y: f32 = @floatFromInt(leaf.origin[1] + @as(i32, @intCast(n / 8 % 8)));
                const z: f32 = @floatFromInt(leaf.origin[2] + @as(i32, @intCast(n % 8)));
                v.* = std.math.clamp(@sqrt(x * x + y * y + z * z) - 12, -3, 3);
            };
            try std.testing.expectEqual(ERROR_BAD_OPTIONS, picovdb_fill_finish(fill.?));
            try std.testing.expectEqual(0, picovdb_fill_put(fill.?, &values));
            try std.testing.expectEqual(ERROR_BAD_OPTIONS, picovdb_fill_put(fill.?, &values));
        }
        // Neither can change until then.
        for ([_]*picovdb.Model{ body.?, ball.? }) |model| {
            var array: u32 = undefined;
            var other: ?*picovdb.Fill = null;
            const dab: picovdb.model.Dab = .{ .from = @splat(0), .to = @splat(0), .radius = 4 };
            try std.testing.expectEqual(ERROR_IN_USE, picovdb_stroke(model, &.{ .kind = @backingInt(picovdb.model.Brush.Kind.add), .color = red, .strength = 1 }, @ptrCast(&dab), 1));
            try std.testing.expectEqual(ERROR_IN_USE, picovdb_combine(model, ball.?, null, cut));
            try std.testing.expectEqual(ERROR_IN_USE, picovdb_combine_shape(model, &picovdb_sphere(&.{ 0, 0, 0 }, 4), &red, join));
            try std.testing.expectEqual(ERROR_IN_USE, picovdb_offset(model, 1));
            try std.testing.expectEqual(ERROR_IN_USE, picovdb_paint_color(model, &red));
            try std.testing.expectEqual(ERROR_IN_USE, picovdb_channel(model, "gloss", .u8, 1, &.{0}, &array));
            try std.testing.expectEqual(ERROR_IN_USE, picovdb_make_room(model));
            try std.testing.expectEqual(ERROR_IN_USE, picovdb_undo(model));
            try std.testing.expectEqual(ERROR_IN_USE, picovdb_redo(model));
            try std.testing.expectEqual(ERROR_IN_USE, picovdb_fill_offset(model, 1, &other));
            try std.testing.expectEqual(ERROR_IN_USE, picovdb_fill_combine(model, ball.?, null, join, &other));
            try std.testing.expectEqual(null, other);
        }
        if (is_finished) try std.testing.expectEqual(0, picovdb_fill_finish(fill.?));
        picovdb_fill_free(fill);
        try std.testing.expectEqual(1, picovdb_trace(body.?, &.{ 100, 0, 0 }, &.{ -1, 0, 0 }, 100, 0, &hit));
        try std.testing.expectApproxEqAbs(if (is_finished) @as(f32, 67.5) else 79, hit.distance, 0.02);
    }
    try std.testing.expectEqual(1, picovdb_undo(body.?));
    var fill: ?*picovdb.Fill = null;
    try std.testing.expectEqual(ERROR_BAD_OPTIONS, picovdb_fill_offset(body.?, std.math.nan(f32), &fill));
    try std.testing.expectEqual(ERROR_BAD_OPTIONS, picovdb_fill_combine(body.?, ball.?, null, 3, &fill));
    try std.testing.expectEqual(ERROR_BAD_OPTIONS, picovdb_fill_combine(body.?, ball.?, &.{ .scale = 0 }, join, &fill));
    try std.testing.expectEqual(null, fill);
    try std.testing.expectEqual(0, picovdb_offset(body.?, 1)); // nothing holds it any more
    picovdb_fill_free(null);
}

test "a kernel measures a mesh through C" {
    var stl: [134]u8 = undefined;
    writeTestStl(&stl);
    var opts = test_options;
    opts.rotate_deg = .{ 90, 0, 0 };
    var expected: Buffer = undefined;
    try std.testing.expectEqual(0, picovdb_stl_to_grid(&stl, stl.len, &opts, &expected));
    defer picovdb_buffer_free(&expected);
    var mesh = try picovdb.stl.parse(std.testing.allocator, &stl);
    defer mesh.deinit(std.testing.allocator);
    rotate(mesh.vertices, opts.rotate_deg);

    var import: picovdb.mesh_to_grid.Import = undefined;
    try import.init(std.testing.allocator, .{}, mesh.vertices, mesh.triangles, gridOptions(&opts));
    defer import.deinit();
    try import.measure();
    var fills: [2]?*picovdb.Fill = undefined;
    var unturned = try picovdb.stl.parse(std.testing.allocator, &stl);
    defer unturned.deinit(std.testing.allocator);
    try std.testing.expectEqual(0, picovdb_fill_stl(&stl, stl.len, &opts, &fills[0]));
    try std.testing.expectEqual(0, picovdb_fill_mesh(unturned.vertices.ptr, @intCast(unturned.vertexCount()), unturned.triangles.ptr, @intCast(unturned.triangleCount()), &opts, &fills[1]));
    var from_mesh: Buffer = undefined;
    try std.testing.expectEqual(0, picovdb_mesh_to_grid(unturned.vertices.ptr, @intCast(unturned.vertexCount()), unturned.triangles.ptr, @intCast(unturned.triangleCount()), &opts, &from_mesh));
    defer picovdb_buffer_free(&from_mesh);
    try std.testing.expectEqualSlices(u8, expected.data.?[0..expected.len], from_mesh.data.?[0..from_mesh.len]);
    for (fills) |fill| {
        defer picovdb_fill_free(fill);
        var actual: Buffer = undefined;
        var batch: Batch = undefined;
        try std.testing.expectEqual(ERROR_BAD_OPTIONS, picovdb_fill_encode(fill.?, opts.max_levels, &actual));
        while (picovdb_fill_next(fill.?, 100, &batch) == 1) {
            try std.testing.expectEqual(.mesh, batch.kernel);
            try std.testing.expectEqual(mesh.vertices.len * 4, batch.arrays[0].len);
            try std.testing.expectEqual(mesh.triangles.len * 4, batch.arrays[1].len);
            const leaves: [*]const picovdb.fill.Leaf = @ptrCast(@alignCast(batch.leaves.data.?));
            const values = try std.testing.allocator.alloc([512]f32, batch.result_count);
            defer std.testing.allocator.free(values);
            for (values, leaves[0..values.len]) |*to, *leaf| to.* = import.area.values.items[import.area.blockAt(leaf.origin)];
            try std.testing.expectEqual(0, picovdb_fill_put(fill.?, values.ptr));
        }
        try std.testing.expectEqual(ERROR_BAD_OPTIONS, picovdb_fill_finish(fill.?));
        try std.testing.expectEqual(0, picovdb_fill_encode(fill.?, opts.max_levels, &actual));
        defer picovdb_buffer_free(&actual);
        try std.testing.expectEqual(expected.stats, actual.stats);
        try std.testing.expectEqualSlices(u8, expected.data.?[0..expected.len], actual.data.?[0..actual.len]);
    }
    opts.half_width = 17;
    try std.testing.expectEqual(ERROR_BAD_OPTIONS, picovdb_fill_stl(&stl, stl.len, &opts, &fills[0]));
    try std.testing.expectEqual(null, fills[0]);
    opts.half_width = 3;
    opts.max_voxels = 10;
    try std.testing.expectEqual(ERROR_TOO_MANY_VOXELS, picovdb_fill_stl(&stl, stl.len, &opts, &fills[0]));
    try std.testing.expectEqual(ERROR_PARSE, picovdb_fill_stl(&stl, 90, &opts, &fills[0]));
}
