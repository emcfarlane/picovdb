const std = @import("std");
const builtin = @import("builtin");
const picovdb = @import("picovdb");
const fatal = std.process.fatal;

// NanoVDB's C accessors, from nanovdb.h.
const c = @import("nanovdb");

// NanoVDBFileHeader structure (16 bytes)
const NanoVDBFileHeader = extern struct {
    magic: u64, // 8 bytes - magic number
    version: u32, // 4 bytes - packed version (major:11, minor:11, patch:10)
    grid_count: u16, // 2 bytes - number of grids in file
    codec: u16, // 2 bytes - compression codec
};

// NanoVDBFileMetaData structure (176 bytes) - one per grid after FileHeader
const NanoVDBFileMetaData = extern struct {
    grid_size: u64, // 8 bytes - size of grid data in bytes
    file_size: u64, // 8 bytes - total file size (unused for our purposes)
    name_key: u64, // 8 bytes - hash key for grid name
    voxel_count: u64, // 8 bytes - number of active voxels
    grid_type: u32, // 4 bytes - grid data type (float, etc.)
    grid_class: u32, // 4 bytes - grid class (level set, fog volume, etc.)
    world_bbox: [6]f64, // 48 bytes - world space bounding box (min.xyz, max.xyz)
    index_bbox: [6]i32, // 24 bytes - index space bounding box
    voxel_size: [3]f64, // 24 bytes - voxel size in world units
    name_size: u32, // 4 bytes - size of grid name string
    node_count: [4]u32, // 16 bytes - [leaf, lower, upper, root] node counts
    tile_count: [3]u32, // 12 bytes - [leaf, lower, upper] tile counts
    codec: u16, // 2 bytes - compression codec
    _pad1: u16, // 2 bytes - padding
    version: u32, // 4 bytes - grid version
};

const FORMATS = "u8, u16, f16, or f32";

fn parseFormat(name: []const u8) picovdb.Format {
    return std.meta.stringToEnum(picovdb.Format, name) orelse fatal("unknown type '{s}', use " ++ FORMATS, .{name});
}

/// How to store what a NanoVDB file has.
const Types = struct {
    /// Everything that has no type of its own.
    values: picovdb.Format = .f32,
    position: picovdb.Format = .u8,
    /// Attributes of points.
    named: []const Named = &.{},

    const Named = struct { name: []const u8, format: picovdb.Format };

    /// Reads a list such as `u8,v=f16,position=u16`.
    fn parse(arena: std.mem.Allocator, list: []const u8) !Types {
        var types: Types = .{};
        var named: std.ArrayList(Named) = .empty;
        var entries = std.mem.splitScalar(u8, list, ',');
        var count: usize = 0;
        while (entries.next()) |entry| {
            const name, const format = std.mem.cutScalar(u8, entry, '=') orelse {
                if (count > 0) fatal("--type has two types without a name in '{s}'", .{list});
                count += 1;
                types.values = parseFormat(entry);
                continue;
            };
            if (!std.mem.eql(u8, name, "position")) {
                try named.append(arena, .{ .name = name, .format = parseFormat(format) });
                continue;
            }
            types.position = parseFormat(format);
        }
        types.named = named.items;
        return types;
    }

    fn of(self: *const Types, name: []const u8) picovdb.Format {
        for (self.named) |*own| if (std.mem.eql(u8, own.name, name)) return own.format;
        return self.values;
    }
};

pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len < 2) {
        printUsage();
        return;
    }
    const command = args[1];
    if (std.mem.eql(u8, command, "convert")) {
        try convertCommand(init.io, init.gpa, args[2..]);
    } else if (std.mem.eql(u8, command, "mesh")) {
        try meshCommand(init.io, init.gpa, args[2..]);
    } else if (std.mem.eql(u8, command, "levels")) {
        try levelsCommand(init.io, init.gpa, args[2..]);
    } else {
        printUsage();
        fatal("unknown command '{s}'", .{command});
    }
}

/// Shares the work of the library between the cores.
fn jobsOf(io: *const std.Io) picovdb.Jobs {
    return .{
        .count = @intCast(std.Thread.getCpuCount() catch 1),
        .context = @constCast(io),
        .run = struct {
            fn run(context: ?*anyopaque, job: picovdb.Jobs.Job, work: *anyopaque, count: u32) callconv(.c) void {
                const own: *const std.Io = @ptrCast(@alignCast(context.?));
                var group: std.Io.Group = .init;
                for (0..count) |i| group.async(own.*, call, .{ job, work, @as(u32, @intCast(i)) });
                group.await(own.*) catch unreachable; // nothing cancels it
            }

            fn call(job: picovdb.Jobs.Job, work: *anyopaque, index: u32) void {
                job(work, index);
            }
        }.run,
    };
}

fn printUsage() void {
    std.debug.print("Usage: picovdb <command> [args]\n", .{});
    std.debug.print("\nCommands:\n", .{});
    std.debug.print("  convert [--type <type>[,<name>=<type>]...] [--levels <n>] [--grids <name>,...] <src>.nvdb... <dst>.pvdb\n", .{});
    std.debug.print("                                                   Convert NanoVDB files to one PicoVDB file\n", .{});
    std.debug.print("                                                   (several files make a sequence, with a frame for each in the order given)\n", .{});
    std.debug.print("  mesh --voxel <size> [--width <hw>] [--rotate-x|y|z <deg>]... [--type <type>] [--levels <n>] <src>.stl <dst>.pvdb\n", .{});
    std.debug.print("                                                   Voxelize an STL mesh to a PicoVDB level set\n", .{});
    std.debug.print("                                                   (rotations apply in command-line order)\n", .{});
    std.debug.print("  levels [--levels <n>] <src>.pvdb <dst>.pvdb      Add coarser levels to the grids that have none\n", .{});
    std.debug.print("\nThe type is how values are stored: " ++ FORMATS ++ ". The default is f32.\nIn a grid of points it is for the attributes. One of them can have its own, as velocities in u8,v=f16.\nThe x, y and z of a position take 8 bits each, from one side of the voxel to the other. position=u16 gives them 16.\nposition=f32 keeps them as the source has them.\n", .{});
    std.debug.print("Levels is how many coarser versions of each grid to add at most, each at half the resolution\nof the one before. The default is to add them until one is at most 128 voxels across.\n", .{});
    std.debug.print("Grids is which grids to take from each source, by name and in the order given. The default is all of them.\nThe first one starts a frame, so it must have the same name in each source.\nA grid of colors, with three floats for each voxel, has to be named here. It becomes three grids: its name with .r, .g and .b.\n", .{});
}

/// The two positional <src> <dst> arguments, checked for their extensions.
const Paths = struct {
    args: [2][]const u8 = undefined,
    count: usize = 0,

    fn add(self: *Paths, arg: []const u8) void {
        if (std.mem.startsWith(u8, arg, "--")) fatal("unknown flag '{s}'", .{arg});
        if (self.count == 2) fatal("too many arguments", .{});
        self.args[self.count] = arg;
        self.count += 1;
    }

    fn check(self: *const Paths, comptime src_extension: []const u8) void {
        if (self.count != 2) fatal("expected <src>" ++ src_extension ++ " <dst>.pvdb", .{});
        if (!std.mem.endsWith(u8, self.args[0], src_extension)) fatal("source file must have " ++ src_extension ++ " extension", .{});
        if (!std.mem.endsWith(u8, self.args[1], ".pvdb")) fatal("destination file must have .pvdb extension", .{});
    }
};

fn parseLevels(value: []const u8) u32 {
    return std.fmt.parseInt(u32, value, 10) catch fatal("invalid number '{s}' for --levels", .{value});
}

fn convertCommand(io: std.Io, allocator: std.mem.Allocator, args: []const []const u8) !void {
    var arena: std.heap.ArenaAllocator = .init(allocator);
    defer arena.deinit();
    var types: Types = .{};
    var max_levels: u32 = std.math.maxInt(u32);
    var names: ?[]const u8 = null;
    var paths: std.ArrayList([]const u8) = .empty;
    defer paths.deinit(allocator);
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--type")) {
            i += 1;
            if (i >= args.len) fatal("--type requires a value: " ++ FORMATS, .{});
            types = try .parse(arena.allocator(), args[i]);
        } else if (std.mem.eql(u8, args[i], "--levels")) {
            i += 1;
            if (i >= args.len) fatal("--levels requires a value", .{});
            max_levels = parseLevels(args[i]);
        } else if (std.mem.eql(u8, args[i], "--grids")) {
            i += 1;
            if (i >= args.len) fatal("--grids requires a value: <name>,...", .{});
            names = args[i];
        } else {
            if (std.mem.startsWith(u8, args[i], "--")) fatal("unknown flag '{s}'", .{args[i]});
            try paths.append(allocator, args[i]);
        }
    }
    if (paths.items.len < 2) fatal("expected <src>.nvdb... <dst>.pvdb", .{});
    const dst_path = paths.pop().?;
    for (paths.items) |src_path| (Paths{ .args = .{ src_path, dst_path }, .count = 2 }).check(".nvdb");

    var file: picovdb.File = .{};
    defer file.deinit(allocator);
    for (paths.items) |src_path| {
        std.debug.print("Converting '{s}' to '{s}' (type: {t})...\n", .{ src_path, dst_path, types.values });
        const buffer = readFile(io, allocator, src_path) catch |err| fatal("could not read '{s}': {t}", .{ src_path, err });
        defer allocator.free(buffer);
        const grids = listGrids(allocator, buffer) catch |err| fatal("could not convert '{s}': {t}", .{ src_path, err });
        defer allocator.free(grids);

        const first = file.names.items.len;
        if (names) |list| {
            var wanted = std.mem.splitScalar(u8, list, ',');
            while (wanted.next()) |name| {
                const grid = findGrid(grids, name) orelse {
                    std.debug.print("The grids of '{s}' are:\n", .{src_path});
                    for (grids) |grid| std.debug.print("  {s}\n", .{grid.name});
                    fatal("'{s}' must have exactly one grid named '{s}'", .{ src_path, name });
                };
                convertNamed(allocator, grid, &file, &types) catch |err| failGrid(src_path, grid.name, err);
            }
        } else {
            for (grids) |grid| convertGrid(allocator, grid, &file, &types) catch |err| failGrid(src_path, grid.name, err);
        }
        // A frame starts at each grid with the name of the first one in the file. framesOf in
        // ts/sequence.ts has the same rule.
        if (!std.mem.eql(u8, file.names.items[first], file.names.items[0])) {
            fatal("'{s}' starts with grid '{s}', but the first source with '{s}'. All must start with the same one", .{ src_path, file.names.items[first], file.names.items[0] });
        }
    }
    for (types.named) |*named| {
        for (file.channels.items) |*channel| {
            if (std.mem.eql(u8, channel.name, named.name)) break;
        } else fatal("--type has a type for '{s}', but no points have an attribute with that name", .{named.name});
    }
    picovdb.addLevels(allocator, jobsOf(&io), &file, max_levels) catch |err| fatal("could not add levels: {t}", .{err});
    try writeFile(io, allocator, dst_path, &file);
}

/// Ends the program with an error that names the grid, and with a hint if there is one.
fn failGrid(src_path: []const u8, name: []const u8, err: anyerror) noreturn {
    const hint = switch (err) {
        error.UnsupportedGridType => ". Only grids of floats and of points can be converted, and grids of colors if --grids names them. --grids can also leave this one out",
        error.MissingValueRange => ". The source doesn't say how dense its fog gets, which u8 and u16 need. Use --type f16 or f32",
        error.MissingPositions => ". The points need their positions as three floats each, in the blind data P",
        error.ReservedName => ". No attribute of the points can have the name position, as that is what a file calls P",
        error.TooManyPoints => ". A leaf, which is 8 voxels wide, has room for 65535 points. Give the source smaller voxels",
        error.GridTooLarge => ". A file has room for 2^32 values in all of its grids together",
        else => "",
    };
    fatal("could not convert grid '{s}' of '{s}': {t}{s}", .{ name, src_path, err, hint });
}

fn levelsCommand(io: std.Io, allocator: std.mem.Allocator, args: []const []const u8) !void {
    var max_levels: u32 = std.math.maxInt(u32);
    var paths: Paths = .{};
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--levels")) {
            i += 1;
            if (i >= args.len) fatal("--levels requires a value", .{});
            max_levels = parseLevels(args[i]);
        } else {
            paths.add(args[i]);
        }
    }
    paths.check(".pvdb");
    const src_path, const dst_path = paths.args;

    const buffer = readFile(io, allocator, src_path) catch |err| fatal("could not read '{s}': {t}", .{ src_path, err });
    defer allocator.free(buffer);
    var file = picovdb.decode(allocator, buffer) catch |err| fatal("could not read '{s}': {t}", .{ src_path, err });
    defer file.deinit(allocator);
    picovdb.addLevels(allocator, jobsOf(&io), &file, max_levels) catch |err| fatal("could not add levels to '{s}': {t}", .{ src_path, err });
    try writeFile(io, allocator, dst_path, &file);
}

fn readFile(io: std.Io, allocator: std.mem.Allocator, path: []const u8) ![]u8 {
    const file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    const buffer = try allocator.alloc(u8, (try file.stat(io)).size);
    errdefer allocator.free(buffer);
    if (try file.readPositionalAll(io, buffer, 0) != buffer.len) return error.UnexpectedEndOfFile;
    return buffer;
}

fn meshCommand(io: std.Io, allocator: std.mem.Allocator, args: []const []const u8) !void {
    const Rotation = struct { axis: picovdb.stl.Axis, degrees: f32 };
    var voxel_size: ?f32 = null;
    var half_width: f32 = picovdb.LEVEL_SET_HALF_WIDTH;
    var rotations: std.ArrayList(Rotation) = .empty;
    defer rotations.deinit(allocator);
    var format: picovdb.Format = .f32;
    var max_levels: u32 = std.math.maxInt(u32);
    var paths: Paths = .{};

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--voxel") or std.mem.eql(u8, arg, "--width") or
            std.mem.eql(u8, arg, "--rotate-x") or std.mem.eql(u8, arg, "--rotate-y") or
            std.mem.eql(u8, arg, "--rotate-z") or std.mem.eql(u8, arg, "--type") or
            std.mem.eql(u8, arg, "--levels"))
        {
            i += 1;
            if (i >= args.len) fatal("{s} requires a value", .{arg});
            const value = args[i];
            if (std.mem.eql(u8, arg, "--type")) {
                format = parseFormat(value);
                continue;
            }
            if (std.mem.eql(u8, arg, "--levels")) {
                max_levels = parseLevels(value);
                continue;
            }
            const parsed = std.fmt.parseFloat(f32, value) catch fatal("invalid number '{s}' for {s}", .{ value, arg });
            if (!std.math.isFinite(parsed)) fatal("{s} must be finite", .{arg});
            if (std.mem.eql(u8, arg, "--voxel")) {
                voxel_size = parsed;
            } else if (std.mem.eql(u8, arg, "--width")) {
                half_width = parsed;
            } else {
                const axis: picovdb.stl.Axis = switch (arg[arg.len - 1]) {
                    'x' => .x,
                    'y' => .y,
                    else => .z,
                };
                try rotations.append(allocator, .{ .axis = axis, .degrees = parsed });
            }
        } else {
            paths.add(arg);
        }
    }

    const voxel = voxel_size orelse fatal("mesh requires --voxel <size>", .{});
    if (voxel <= 0) fatal("--voxel must be > 0", .{});
    if (half_width <= 0 or half_width > picovdb.mesh_to_grid.MAX_HALF_WIDTH) fatal("--width must be > 0 and at most {d}", .{picovdb.mesh_to_grid.MAX_HALF_WIDTH});
    paths.check(".stl");
    const src_path, const dst_path = paths.args;

    std.debug.print("Voxelizing '{s}' to '{s}' (voxel: {d}, width: {d}, type: {t})...\n", .{ src_path, dst_path, voxel, half_width, format });

    const file_buffer = readFile(io, allocator, src_path) catch |err| fatal("could not read '{s}': {t}", .{ src_path, err });
    defer allocator.free(file_buffer);

    var mesh = picovdb.stl.parse(allocator, file_buffer) catch |err| fatal("could not parse '{s}': {t}", .{ src_path, err });
    defer mesh.deinit(allocator);

    if (mesh.vertexCount() == 0) fatal("'{s}' has no triangles", .{src_path});
    const b = mesh.bounds();
    std.debug.print("Mesh: {} triangles, {} vertices, bounds [{d:.3}, {d:.3}, {d:.3}] to [{d:.3}, {d:.3}, {d:.3}]\n", .{
        mesh.triangleCount(), mesh.vertexCount(), b[0][0], b[0][1], b[0][2], b[1][0], b[1][1], b[1][2],
    });

    // Rotations apply in command-line order.
    for (rotations.items) |rotation| {
        std.debug.print("Rotating mesh {d} degrees about {s}\n", .{ rotation.degrees, @tagName(rotation.axis) });
        mesh.rotate(rotation.axis, rotation.degrees * std.math.pi / 180.0);
    }

    var file: picovdb.File = .{};
    defer file.deinit(allocator);

    const stats = picovdb.mesh_to_grid.meshToGrid(allocator, jobsOf(&io), &file, mesh.vertices, mesh.triangles, .{
        .voxel_size = voxel,
        .half_width = half_width,
        .format = format,
        .name = std.fs.path.stem(src_path),
    }) catch |err| fatal("mesh conversion failed: {t}", .{err});

    std.debug.print("Voxelized: {} active voxels, {} surface voxels\n", .{ stats.active_voxels, stats.surface_voxels });
    picovdb.addLevels(allocator, jobsOf(&io), &file, max_levels) catch |err| fatal("could not add levels: {t}", .{err});
    try writeFile(io, allocator, dst_path, &file);
}

fn writeFile(io: std.Io, allocator: std.mem.Allocator, path: []const u8, file: *const picovdb.File) !void {
    for (file.grids.items[0..file.names.items.len], file.names.items, 0..) |*grid, name, i| {
        const min = grid.bounds_min;
        const max = grid.bounds_max;
        var levels: u32 = 0;
        var level = grid.coarser;
        while (level != picovdb.NONE) : (level = file.grids.items[level].coarser) levels += 1;
        std.debug.print("Grid '{s}': {t}, voxels [{}, {}, {}] to [{}, {}, {}], {} coarser levels\n", .{ name, @as(picovdb.Kind, @fromBackingInt(@intCast(grid.kind))), min[0], min[1], min[2], max[0], max[1], max[2], levels });
        for (file.channels.items) |*channel| {
            if (channel.grid == i) std.debug.print("  Channel '{s}': {} {t}\n", .{ channel.name, channel.components, channel.format });
        }
    }
    std.debug.print("Tree: {} uppers, {} lowers, {} leaves, {} bytes of values\n", .{ file.uppers.items.len, file.lowers.items.len, file.leaves.items.len, file.values.items.len });
    const bytes = try picovdb.encode(allocator, jobsOf(&io), file, .gzip);
    defer allocator.free(bytes);
    std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = bytes }) catch |err| fatal("could not write '{s}': {t}", .{ path, err });
    std.debug.print("Wrote '{s}', {} bytes\n", .{ path, bytes.len });
}

/// A grid of a NanoVDB file. Both slices point into the bytes of the file, so free those last.
const NanoGrid = struct { name: []const u8, bytes: []const u8 };

/// Finds the grid with this name. Returns null if there is none, or more than one.
fn findGrid(grids: []const NanoGrid, name: []const u8) ?NanoGrid {
    var found: ?NanoGrid = null;
    for (grids) |grid| {
        if (!std.mem.eql(u8, grid.name, name)) continue;
        if (found != null) return null;
        found = grid;
    }
    return found;
}

/// Lists every grid of a NanoVDB file. The caller frees the list. It is an error if there are none.
fn listGrids(allocator: std.mem.Allocator, buffer: []const u8) ![]NanoGrid {
    var grids: std.ArrayList(NanoGrid) = .empty;
    defer grids.deinit(allocator);
    var offset: usize = 0;
    // A raw file is only grids.
    if (try readStruct(u64, buffer, 0) == c.PNANOVDB_MAGIC_GRID) {
        while (offset < buffer.len) offset += try appendGrid(allocator, buffer, offset, null, &grids);
    }
    // Any other file is a series of segments: a header, the metadata and name
    // of each grid, then the grids.
    while (offset < buffer.len) {
        const header = try readStruct(NanoVDBFileHeader, buffer, offset);
        if (header.magic != c.PNANOVDB_MAGIC_FILE) return error.NotNanoVDB;
        var entry = offset + @sizeOf(NanoVDBFileHeader);
        offset = entry;
        for (0..header.grid_count) |_| {
            const metadata = try readStruct(NanoVDBFileMetaData, buffer, offset);
            if (metadata.codec != 0) return error.UnsupportedCompression;
            offset += @sizeOf(NanoVDBFileMetaData) + @as(usize, metadata.name_size);
        }
        if (offset > buffer.len) return error.FileTooSmall;
        for (0..header.grid_count) |_| {
            const metadata = try readStruct(NanoVDBFileMetaData, buffer, entry);
            const name = buffer[entry + @sizeOf(NanoVDBFileMetaData) ..][0..metadata.name_size];
            entry += @sizeOf(NanoVDBFileMetaData) + name.len;
            offset += try appendGrid(allocator, buffer, offset, std.mem.sliceTo(name, 0), &grids);
        }
    }
    if (grids.items.len == 0) return error.NoGrids;
    return grids.toOwnedSlice(allocator);
}

/// Appends the grid at an offset, and returns its size in the file. If `name` is null, it is read
/// from the grid.
fn appendGrid(allocator: std.mem.Allocator, buffer: []const u8, offset: usize, name: ?[]const u8, grids: *std.ArrayList(NanoGrid)) !usize {
    const header = try readStruct(c.pnanovdb_grid_t, buffer, offset);
    if (header.magic != c.PNANOVDB_MAGIC_GRID) return error.InvalidGridMagic;
    const size = std.math.cast(usize, header.grid_size) orelse return error.FileTooSmall;
    if (size > buffer.len - offset or size < @sizeOf(c.pnanovdb_grid_t) + @sizeOf(c.pnanovdb_tree_t)) return error.FileTooSmall;
    const bytes = buffer[offset..][0..size];
    const own_name = std.mem.sliceTo(bytes[@offsetOf(c.pnanovdb_grid_t, "grid_name")..][0..@sizeOf(@TypeOf(header.grid_name))], 0);
    try grids.append(allocator, .{ .name = name orelse own_name, .bytes = bytes });
    return size;
}

/// Copy a struct out of the file. Grid names have any length, so what follows
/// the first one is not aligned.
fn readStruct(comptime T: type, buffer: []const u8, offset: usize) !T {
    if (offset > buffer.len or @sizeOf(T) > buffer.len - offset) return error.FileTooSmall;
    return std.mem.bytesToValue(T, buffer[offset..][0..@sizeOf(T)]);
}

/// Converts a grid that --grids names. One of colors becomes three grids of fog, for red, green and
/// blue. Others with three floats for each voxel, such as velocities, look the same, so a name has to
/// ask for it.
fn convertNamed(allocator: std.mem.Allocator, source: NanoGrid, file: *picovdb.File, types: *const Types) !void {
    const header = try readStruct(c.pnanovdb_grid_t, source.bytes, 0);
    if (header.grid_type != c.PNANOVDB_GRID_TYPE_VEC3F) return convertGrid(allocator, source, file, types);
    for ("rgb", 0..) |letter, i| {
        const name = try std.fmt.allocPrint(allocator, "{s}.{c}", .{ source.name, letter });
        defer allocator.free(name);
        try convertNumbers(allocator, .{ .name = name, .bytes = source.bytes }, @intCast(i), file, types.values);
    }
}

/// Converts a grid of floats or points from a NanoVDB file, and adds it to `file`.
fn convertGrid(allocator: std.mem.Allocator, source: NanoGrid, file: *picovdb.File, types: *const Types) !void {
    const header = try readStruct(c.pnanovdb_grid_t, source.bytes, 0);
    if (header.grid_type == c.PNANOVDB_GRID_TYPE_UINT32 and header.grid_class == c.PNANOVDB_GRID_CLASS_POINT_DATA) return convertPoints(allocator, source, file, types);
    if (header.grid_type != c.PNANOVDB_GRID_TYPE_FLOAT) return error.UnsupportedGridType;
    return convertNumbers(allocator, source, 0, file, types.values);
}

/// The bytes of a grid as aligned words, which the C accessors read. The caller frees them.
fn wordsOf(allocator: std.mem.Allocator, bytes: []const u8) ![]u32 {
    const words = try allocator.alloc(u32, bytes.len / 4 + 1);
    words[words.len - 1] = 0;
    @memcpy(std.mem.sliceAsBytes(words)[0..bytes.len], bytes);
    return words;
}

/// Something that each point of a grid of the source has.
const Attribute = struct {
    metadata: c.pnanovdb_gridblindmetadata_t,
    /// Of all points, with `components` for each.
    numbers: []const f32,
    components: u8,

    /// Reads the metadata at an index. `numbers` is empty if they aren't floats.
    fn init(words: []const u32, buf: c.pnanovdb_buf_t, grid: c.pnanovdb_grid_handle_t, index: u32) !Attribute {
        const bytes = std.mem.sliceAsBytes(words);
        const at = c.pnanovdb_grid_get_gridblindmetadata(buf, grid, index).address.byte_offset;
        const metadata = try readStruct(c.pnanovdb_gridblindmetadata_t, bytes, std.math.cast(usize, at) orelse return error.FileTooSmall);
        const components: u8 = switch (metadata.data_type) {
            c.PNANOVDB_GRID_TYPE_FLOAT => 1,
            c.PNANOVDB_GRID_TYPE_VEC3F => 3,
            else => return .{ .metadata = metadata, .numbers = &.{}, .components = 0 },
        };
        const numbers = words[0 .. words.len - 1]; // the last word isn't in the source
        const start = at +% @as(u64, @bitCast(metadata.data_offset)); // the C accessors round a metadata address down
        if (start % 4 != 0 or start / 4 > numbers.len or metadata.value_count > (numbers.len - start / 4) / components) return error.FileTooSmall;
        return .{ .metadata = metadata, .numbers = @ptrCast(numbers[@intCast(start / 4)..][0..@intCast(metadata.value_count * components)]), .components = components };
    }

    fn name(self: *const Attribute) []const u8 {
        return std.mem.sliceTo(std.mem.asBytes(&self.metadata.name), 0);
    }

    fn is(self: *const Attribute, semantic: u32, houdini: []const u8) bool {
        return self.metadata.semantic == semantic or std.mem.eql(u8, houdini, self.name());
    }

    /// Adds the numbers as a channel of the next grid of a file. `order` has the point of the source
    /// for each point of that grid. Radii and velocities count in voxels, as a file has no voxel size.
    fn convert(self: *const Attribute, allocator: std.mem.Allocator, buf: c.pnanovdb_buf_t, grid: c.pnanovdb_grid_handle_t, order: []const u32, file: *picovdb.File, format: picovdb.Format) !void {
        // A reader takes the channel position for where the points are.
        if (std.mem.eql(u8, self.name(), "position")) return error.ReservedName;
        const numbers = try allocator.alloc(f32, order.len * self.components);
        defer allocator.free(numbers);
        for (order, 0..) |point, i| @memcpy(numbers[i * self.components ..][0..self.components], self.numbers[@as(usize, point) * self.components ..][0..self.components]);
        // By the semantic that NanoVDB gives them, or by the name that Houdini does.
        if (self.components == 1 and self.is(c.PNANOVDB_GRIDBLINDMETADATA_SEMANTIC_POINT_RADIUS, "pscale")) {
            const voxel: f32 = @floatCast(c.pnanovdb_grid_get_voxel_size(buf, grid, 0));
            for (numbers) |*number| number.* /= voxel;
        } else if (self.components == 3 and self.is(c.PNANOVDB_GRIDBLINDMETADATA_SEMANTIC_POINT_VELOCITY, "v")) {
            for (@as([][3]f32, @ptrCast(numbers))) |*velocity| {
                const world: c.pnanovdb_vec3_t = .{ .x = velocity[0], .y = velocity[1], .z = velocity[2] };
                const own = c.pnanovdb_map_apply_inverse_jacobi(buf, c.pnanovdb_grid_get_map(buf, grid), &world);
                velocity.* = .{ own.x, own.y, own.z };
            }
        }

        // Integers are steps from the least number to the largest.
        var min = std.math.inf(f32);
        var max = -min;
        for (numbers) |number| if (std.math.isFinite(number)) {
            min = @min(min, number);
            max = @max(max, number);
        };
        if (min > max) min, max = .{ 0, 0 };
        const values: picovdb.Values = .init(.points, format, min, max, 0, 0);
        const like: picovdb.Channel = .{ .grid = 0, .name = self.name(), .on = .points, .format = format, .components = self.components, .min = values.min, .max = values.max };
        var channel = try like.like(allocator, file.grids.items.len, 0);
        errdefer channel.deinit(allocator);
        try channel.data.ensureTotalCapacity(allocator, numbers.len * picovdb.formatSize(format));
        switch (format) {
            _ => unreachable,
            inline else => |own| for (numbers) |number| channel.data.appendSliceAssumeCapacity(std.mem.asBytes(&values.store(own, 1, .{number})[0])),
        }
        try file.channels.append(allocator, channel);
    }
};

/// Converts a grid of points. The values of its voxels say which points they have. The attributes of
/// the points become channels with the same names.
fn convertPoints(allocator: std.mem.Allocator, source: NanoGrid, file: *picovdb.File, types: *const Types) !void {
    const words = try wordsOf(allocator, source.bytes);
    defer allocator.free(words);
    const buf: c.pnanovdb_buf_t = .{ .data = words.ptr, .size_in_words = @intCast(words.len) };
    const grid: c.pnanovdb_grid_handle_t = .{ .address = .{ .byte_offset = 0 } };
    const root = c.pnanovdb_tree_get_root(buf, c.pnanovdb_grid_get_tree(buf, grid));
    const min = c.pnanovdb_root_get_bbox_min(buf, root);
    const max = c.pnanovdb_root_get_bbox_max(buf, root);

    var attributes: std.ArrayList(Attribute) = .empty;
    defer attributes.deinit(allocator);
    var positions: ?[]const [3]f32 = null;
    for (0..c.pnanovdb_grid_get_blind_metadata_count(buf, grid)) |i| {
        const attribute: Attribute = try .init(words, buf, grid, @intCast(i));
        if (attribute.metadata.semantic == c.PNANOVDB_GRIDBLINDMETADATA_SEMANTIC_POINT_POSITION and attribute.components == 3 and positions == null) {
            positions = @ptrCast(attribute.numbers);
        } else if (attribute.components > 0) {
            try attributes.append(allocator, attribute);
        } else if (attribute.metadata.data_type != c.PNANOVDB_GRID_TYPE_UNKNOWN and !builtin.is_test) { // unknown is a long name of the grid
            std.debug.print("Left out '{s}' of the points in '{s}', as only floats can be converted\n", .{ attribute.name(), source.name });
        }
    }
    const all = positions orelse return error.MissingPositions;
    if (all.len > std.math.maxInt(u32)) return error.GridTooLarge;
    for (attributes.items) |*attribute| if (attribute.metadata.value_count != all.len) return error.InvalidPoints;

    var converter: Converter = .{
        .buf = buf,
        .grid_type = c.PNANOVDB_GRID_TYPE_UINT32,
        .root = root,
        .builder = try .init(allocator, file, .points(types.position), .{ min.x, min.y, min.z }, .{ max.x, max.y, max.z }),
        .points = .{ .all = all },
    };
    const points = &converter.points.?;
    defer points.deinit(allocator);
    try converter.convertRoot();
    switch (types.position) {
        _ => unreachable,
        inline else => |format| for (try converter.builder.place(format), points.order.items) |*to, from| {
            const stored = converter.builder.values.store(format, 3, all[from]);
            to.* = .{ stored[0], stored[1], stored[2], 0 };
        },
    }
    for (attributes.items) |*attribute| try attribute.convert(allocator, buf, grid, points.order.items, file, types.of(attribute.name()));
    try converter.builder.finish(source.name);
}

/// Converts one of the numbers that each voxel of a grid has. `source` has the name for it.
fn convertNumbers(allocator: std.mem.Allocator, source: NanoGrid, index: u32, file: *picovdb.File, format: picovdb.Format) !void {
    const header = try readStruct(c.pnanovdb_grid_t, source.bytes, 0);

    const words = try wordsOf(allocator, source.bytes);
    defer allocator.free(words);
    const buf: c.pnanovdb_buf_t = .{ .data = words.ptr, .size_in_words = @intCast(words.len) };

    const grid: c.pnanovdb_grid_handle_t = .{ .address = .{ .byte_offset = 0 } };
    const root = c.pnanovdb_tree_get_root(buf, c.pnanovdb_grid_get_tree(buf, grid));
    // Without active voxels the box goes from the largest number to the least,
    // so it adds nothing to the box around several grids.
    const min = c.pnanovdb_root_get_bbox_min(buf, root);
    const max = c.pnanovdb_root_get_bbox_max(buf, root);

    // Distances count in voxels. Densities stay as they are.
    const is_color = header.grid_type == c.PNANOVDB_GRID_TYPE_VEC3F;
    const is_fog = is_color or header.grid_class == c.PNANOVDB_GRID_CLASS_FOG_VOLUME;
    const unit: f32 = if (is_fog) 1 else @floatCast(c.pnanovdb_grid_get_voxel_size(buf, grid, 0));
    const values: picovdb.Values = if (is_fog) fog: {
        // An integer format needs to know the densest voxel.
        if ((format == .u8 or format == .u16) and header.flags & c.PNANOVDB_GRID_FLAGS_HAS_MIN_MAX == 0) return error.MissingValueRange;
        const address = c.pnanovdb_root_get_max_address(header.grid_type, buf, root);
        // Of colors, NanoVDB knows the longest one. No number is larger than its length. All three
        // grids get this range, so that gray stays gray.
        const densest = if (is_color) length(c.pnanovdb_read_vec3(buf, address)) else c.pnanovdb_read_float(buf, address);
        // Fog of only zeros gets a tiny range. With a range of 1, it could seem to be the densest
        // frame of a sequence. The background is ignored, or the fog would have no end.
        // Without active voxels, the largest value can be the least number, whose length is infinite.
        // Numbers below 0 that aren't active count as inside, which is nothing in colors.
        break :fog .init(.density, format, 0, if (densest > 0 and std.math.isFinite(densest)) densest else 1e-6, 0, if (is_color) 0 else 1);
    } else .distance(format, c.pnanovdb_read_float(buf, c.pnanovdb_root_get_background_address(header.grid_type, buf, root)) / unit);

    var converter: Converter = .{
        .buf = buf,
        .grid_type = header.grid_type,
        .offset = index * @sizeOf(f32),
        .root = root,
        .builder = try .init(allocator, file, values, .{ min.x, min.y, min.z }, .{ max.x, max.y, max.z }),
        .unit = unit,
    };
    c.pnanovdb_readaccessor_init(&converter.nano, root);
    try converter.convertRoot();
    try converter.builder.finish(source.name);
}

fn length(v: c.pnanovdb_vec3_t) f32 {
    return @sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
}

/// Copies the tree of one grid.
const Converter = struct {
    buf: c.pnanovdb_buf_t,
    grid_type: c.pnanovdb_grid_type_t,
    /// Where the number is in a value of the source, in bytes.
    offset: u32 = 0,
    root: c.pnanovdb_root_handle_t,
    nano: c.pnanovdb_readaccessor_t = std.mem.zeroes(c.pnanovdb_readaccessor_t),
    builder: picovdb.Builder,
    /// What a value of the source is divided by.
    unit: f32 = 1,
    points: ?Points = null,

    const Points = struct {
        /// The position of every point of the source, from -0.5 to 0.5 in its voxel.
        all: []const [3]f32,
        /// Which ones of `all` the builder has so far, in the order of the grid.
        order: std.ArrayList(u32) = .empty,
        /// The points of a voxel, to sort them: x, y and z, then the index in `all`.
        keys: std.ArrayList(u128) = .empty,

        fn deinit(self: *Points, allocator: std.mem.Allocator) void {
            inline for (.{ "order", "keys" }) |list| @field(self, list).deinit(allocator);
        }
    };

    fn read(self: *const Converter, address: c.pnanovdb_address_t) f32 {
        return c.pnanovdb_read_float(self.buf, c.pnanovdb_address_offset(address, self.offset)) / self.unit;
    }

    pub fn valueAt(self: *Converter, ijk: [3]i32) f32 {
        const coord: c.pnanovdb_coord_t = .{ .x = ijk[0], .y = ijk[1], .z = ijk[2] };
        return self.read(c.pnanovdb_readaccessor_get_value_address(self.grid_type, self.buf, &self.nano, &coord));
    }

    fn mask(self: *const Converter, comptime Mask: type, node: c.pnanovdb_address_t, offset: u32) Mask {
        var bits: Mask = .empty;
        for (&bits.masks, 0..) |*word, i| word.* = c.pnanovdb_read_uint32(self.buf, c.pnanovdb_address_offset(node, offset + @as(u32, @intCast(i)) * 4));
        return bits;
    }

    fn convertRoot(self: *Converter) !void {
        for (0..c.pnanovdb_root_get_tile_count(self.buf, self.root)) |i| {
            const tile = c.pnanovdb_root_get_tile(self.grid_type, self.root, @intCast(i));
            const key = c.pnanovdb_root_tile_get_key(self.buf, tile);
            const origin = picovdb.keyToCoord(.{ @truncate(key), @truncate(key >> 32) });
            if (c.pnanovdb_root_tile_get_child(self.buf, tile) != 0) {
                try self.convertUpper(c.pnanovdb_root_get_child(self.grid_type, self.buf, self.root, tile), origin);
                continue;
            }
            // A tile without a child is one constant value over 4096^3 voxels.
            // Roots are 1:1 with uppers, so an inside tile needs an upper node
            // that is inside throughout. An outside tile reads as outside when
            // it is absent.
            if (c.pnanovdb_root_tile_get_state(self.buf, tile) != 0) return error.UnsupportedActiveRootTile;
            if (self.read(c.pnanovdb_root_tile_get_value_address(self.grid_type, self.buf, tile)) >= 0) continue;
            try self.builder.upper(origin, &picovdb.UpperMask.full.masks, &picovdb.UpperMask.empty.masks);
        }
    }

    fn convertUpper(self: *Converter, upper: c.pnanovdb_upper_handle_t, origin: [3]i32) !void {
        const children = self.mask(picovdb.UpperMask, upper.address, c.PNANOVDB_UPPER_OFF_CHILD_MASK);
        // Only leaves have points.
        const active: picovdb.UpperMask = if (self.points != null) .empty else self.mask(picovdb.UpperMask, upper.address, c.PNANOVDB_UPPER_OFF_VALUE_MASK);
        const stored = children.unionWith(active);
        var state = children;
        for (0..picovdb.UpperMask.bit_length) |slot| {
            if (!stored.isSet(slot) and self.read(c.pnanovdb_upper_get_table_address(self.grid_type, self.buf, upper, @intCast(slot))) < 0) state.set(slot);
        }
        try self.builder.upper(origin, &state.masks, &stored.masks);
        const tiles = stored.differenceWith(children);
        var tile_slots = tiles.iterator(.{});
        while (tile_slots.next()) |slot| try self.builder.append(self.read(c.pnanovdb_upper_get_table_address(self.grid_type, self.buf, upper, @intCast(slot))));
        var slots = children.iterator(.{});
        while (slots.next()) |slot| {
            const lower = c.pnanovdb_upper_get_child(self.grid_type, self.buf, upper, @intCast(slot));
            try self.convertLower(lower, @intCast(slot), picovdb.slotOrigin(origin, @intCast(slot), 7, 5));
        }
    }

    fn convertLower(self: *Converter, lower: c.pnanovdb_lower_handle_t, lower_slot: u32, origin: [3]i32) !void {
        const children = self.mask(picovdb.LowerMask, lower.address, c.PNANOVDB_LOWER_OFF_CHILD_MASK);
        const active: picovdb.LowerMask = if (self.points != null) .empty else self.mask(picovdb.LowerMask, lower.address, c.PNANOVDB_LOWER_OFF_VALUE_MASK);
        const stored = children.unionWith(active);
        var state = children;
        for (0..picovdb.LowerMask.bit_length) |slot| {
            if (!stored.isSet(slot) and self.read(c.pnanovdb_lower_get_table_address(self.grid_type, self.buf, lower, @intCast(slot))) < 0) state.set(slot);
        }
        try self.builder.lower(lower_slot, &state.masks, &stored.masks);
        const tiles = stored.differenceWith(children);
        var tile_slots = tiles.iterator(.{});
        while (tile_slots.next()) |slot| try self.builder.append(self.read(c.pnanovdb_lower_get_table_address(self.grid_type, self.buf, lower, @intCast(slot))));
        var slots = children.iterator(.{});
        while (slots.next()) |slot| {
            const leaf = c.pnanovdb_lower_get_child(self.grid_type, self.buf, lower, @intCast(slot));
            try self.convertLeaf(leaf, @intCast(slot), picovdb.slotOrigin(origin, @intCast(slot), 3, 4));
        }
    }

    fn convertLeaf(self: *Converter, leaf: c.pnanovdb_leaf_handle_t, slot: u32, origin: [3]i32) !void {
        const active = self.mask(picovdb.LeafMask, leaf.address, c.PNANOVDB_LEAF_OFF_VALUE_MASK);
        if (self.points) |*points| return self.convertPointLeaf(points, leaf, slot, &active);
        var values: [512]f32 = undefined;
        for (&values, 0..) |*value, n| value.* = self.read(c.pnanovdb_leaf_get_table_address(self.grid_type, self.buf, leaf, @intCast(n)));
        // Densities have no surface.
        var state: picovdb.LeafMask = if (self.builder.values.kind == .distance) picovdb.surfaceVoxels(&values, &active, origin, self) else .empty;
        for (values, 0..) |value, n| {
            if (!active.isSet(n) and value < 0) state.set(n);
        }
        try self.builder.leaf(slot, &state.masks, &active.masks);
        var it = active.iterator(.{});
        while (it.next()) |n| try self.builder.append(values[n]);
    }

    /// The value of a voxel of the source is how many points the leaf has up to its end. The least
    /// value of the leaf is not one of them, but how many points come before the leaf.
    fn convertPointLeaf(self: *Converter, points: *Points, leaf: c.pnanovdb_leaf_handle_t, slot: u32, active: *const picovdb.LeafMask) !void {
        const first = c.pnanovdb_read_uint32(self.buf, c.pnanovdb_leaf_get_min_address(self.grid_type, self.buf, leaf));
        try self.builder.leaf(slot, &picovdb.LeafMask.empty.masks, &active.masks);
        const gpa = self.builder.gpa;
        const before = points.order.items.len;
        // Floats sort as u16.
        const largest = picovdb.formatMax(if (self.builder.values.format == .u8) .u8 else .u16);
        var it = active.iterator(.{});
        while (it.next()) |n| {
            const end = c.pnanovdb_read_uint32(self.buf, c.pnanovdb_leaf_get_table_address(self.grid_type, self.buf, leaf, @intCast(n)));
            const start = if (n == 0) 0 else c.pnanovdb_read_uint32(self.buf, c.pnanovdb_leaf_get_table_address(self.grid_type, self.buf, leaf, @intCast(n - 1)));
            if (start > end or @as(u64, first) + end > points.all.len) return error.InvalidPoints;
            // Their order in a voxel means nothing. In this one, they compress better.
            points.keys.clearRetainingCapacity();
            for (points.all[first + start .. first + end], first + start..) |from, i| {
                var key: u128 = 0;
                for (from) |v| key = key << 16 | @as(u16, @intFromFloat(@floor(@min(@max(v + 0.5, 0), 1) * largest + 0.5))); // rounds as Values.store does
                try points.keys.append(gpa, key << 32 | i);
            }
            std.mem.sort(u128, points.keys.items, {}, std.sort.asc(u128));
            for (points.keys.items) |key| try points.order.append(gpa, @truncate(key));
            const count = std.math.cast(u16, points.order.items.len - before) orelse return error.TooManyPoints;
            try self.builder.append(@floatFromInt(count));
        }
        try self.builder.endLeaf();
    }
};

const GRID_TYPE = c.PNANOVDB_GRID_TYPE_FLOAT; // of the grids that most tests read

/// Sample data is not in the repository, so tests skip without it.
fn readTestFile(allocator: std.mem.Allocator, path: []const u8) ![]u8 {
    return readFile(std.testing.io, allocator, path) catch |err| switch (err) {
        error.FileNotFound => error.SkipZigTest,
        else => err,
    };
}

/// Adds every grid of a NanoVDB file to `file`.
fn convertNanoVDB(allocator: std.mem.Allocator, buffer: []const u8, file: *picovdb.File, format: picovdb.Format) !void {
    const grids = try listGrids(allocator, buffer);
    defer allocator.free(grids);
    for (grids) |grid| try convertGrid(allocator, grid, file, &.{ .values = format });
}

/// Reads a grid of a NanoVDB file with NanoVDB's own accessor.
const NanoReader = struct {
    words: []u32,
    buf: c.pnanovdb_buf_t,
    root: c.pnanovdb_root_handle_t,
    accessor: c.pnanovdb_readaccessor_t,
    voxel_size: f32,

    fn init(allocator: std.mem.Allocator, buffer: []const u8) !NanoReader {
        const grid = try TestGrid.first(buffer);
        const words = try allocator.alloc(u32, (buffer.len - grid.offset) / 4);
        @memcpy(std.mem.sliceAsBytes(words), buffer[grid.offset..][0 .. words.len * 4]);
        const buf: c.pnanovdb_buf_t = .{ .data = words.ptr, .size_in_words = @intCast(words.len) };
        const handle: c.pnanovdb_grid_handle_t = .{ .address = .{ .byte_offset = 0 } };
        const root = c.pnanovdb_tree_get_root(buf, c.pnanovdb_grid_get_tree(buf, handle));
        var self: NanoReader = .{ .words = words, .buf = buf, .root = root, .accessor = std.mem.zeroes(c.pnanovdb_readaccessor_t), .voxel_size = @floatCast(c.pnanovdb_grid_get_voxel_size(buf, handle, 0)) };
        c.pnanovdb_readaccessor_init(&self.accessor, root);
        return self;
    }

    fn value(self: *NanoReader, ijk: [3]i32) f32 {
        const coord: c.pnanovdb_coord_t = .{ .x = ijk[0], .y = ijk[1], .z = ijk[2] };
        return c.pnanovdb_read_float(self.buf, c.pnanovdb_readaccessor_get_value_address(GRID_TYPE, self.buf, &self.accessor, &coord));
    }
};

/// Compares voxels all over the first grid of a NanoVDB file, and around it,
/// with a grid made from it. `unit` is what its values were divided by.
fn expectSameVoxels(allocator: std.mem.Allocator, buffer: []const u8, file: *const picovdb.File, grid: *const picovdb.Grid, unit: ?f32, tolerance: f32) !void {
    var nano: NanoReader = try .init(allocator, buffer);
    defer allocator.free(nano.words);
    var accessor: picovdb.Accessor = .init(file, grid);
    var x = grid.bounds_min[0] - 9;
    while (x <= grid.bounds_max[0] + 9) : (x += 3) {
        var y = grid.bounds_min[1] - 9;
        while (y <= grid.bounds_max[1] + 9) : (y += 3) {
            var z = grid.bounds_min[2] - 9;
            while (z <= grid.bounds_max[2] + 9) : (z += 1) {
                try std.testing.expectApproxEqAbs(nano.value(.{ x, y, z }) / (unit orelse nano.voxel_size), accessor.getValue(.{ x, y, z }), tolerance);
            }
        }
    }
}

/// What rounding to a format can change in a value, for a range of values.
fn halfStep(format: picovdb.Format, range: f32) f32 {
    return range * @as(f32, switch (format) {
        .u8 => 0.501 / 255.0,
        .u16 => 0.51 / 65535.0,
        .f16 => 1.0 / 4096.0,
        else => 0,
    });
}

test "voxels match NanoVDB in every format" {
    const allocator = std.testing.allocator;
    const buffer = try readTestFile(allocator, "data/sphere.nvdb");
    defer allocator.free(buffer);
    for ([_]picovdb.Format{ .u8, .u16, .f16, .f32 }) |format| {
        var file: picovdb.File = .{};
        defer file.deinit(allocator);
        try convertNanoVDB(allocator, buffer, &file, format);
        try std.testing.expectEqualStrings("ls_sphere", file.names.items[0]);
        const grid = &file.grids.items[0];
        try expectSameVoxels(allocator, buffer, &file, grid, null, halfStep(format, grid.outside - grid.inside));
    }
}

test "a constant slot after leaves keeps its own value" {
    const allocator = std.testing.allocator;
    const buffer = try readTestFile(allocator, "data/sphere.nvdb");
    defer allocator.free(buffer);
    // Every second leaf of the first lower node becomes one value.
    const start = (try TestGrid.first(buffer)).offset;
    const nano: NanoReader = try .init(allocator, buffer);
    defer allocator.free(nano.words);
    const upper = c.pnanovdb_root_get_child(GRID_TYPE, nano.buf, nano.root, c.pnanovdb_root_get_tile(GRID_TYPE, nano.root, 0));
    var upper_slot: u32 = 0;
    while (c.pnanovdb_upper_get_child_mask(nano.buf, upper, upper_slot) == 0) upper_slot += 1;
    const lower = c.pnanovdb_upper_get_child(GRID_TYPE, nano.buf, upper, upper_slot);
    const node: usize = @intCast(lower.address.byte_offset);
    var leaves: u32 = 0;
    var tiles: u32 = 0;
    for (0..4096) |slot| {
        if (c.pnanovdb_lower_get_child_mask(nano.buf, lower, @intCast(slot)) == 0) continue;
        leaves += 1;
        if (leaves % 2 == 1) continue;
        tiles += 1;
        const bit = @as(u8, 1) << @intCast(slot % 8);
        buffer[start + node + c.PNANOVDB_LOWER_OFF_CHILD_MASK + slot / 8] &= ~bit;
        buffer[start + node + c.PNANOVDB_LOWER_OFF_VALUE_MASK + slot / 8] |= bit;
        const at = start + @as(usize, @intCast(c.pnanovdb_lower_get_table_address(GRID_TYPE, nano.buf, lower, @intCast(slot)).byte_offset));
        std.mem.writeInt(u32, buffer[at..][0..4], @bitCast(nano.voxel_size * @as(f32, @floatFromInt(tiles % 3)) * 0.5), .little);
    }
    try std.testing.expect(tiles > 3);

    var file: picovdb.File = .{};
    defer file.deinit(allocator);
    try convertNanoVDB(allocator, buffer, &file, .f32);
    try expectSameVoxels(allocator, buffer, &file, &file.grids.items[0], null, 0);
}

const TestGrid = struct {
    /// Offset of the grid after the file header, its metadata and name.
    offset: usize,

    fn first(buffer: []const u8) !TestGrid {
        const metadata = try readStruct(NanoVDBFileMetaData, buffer, @sizeOf(NanoVDBFileHeader));
        return .{ .offset = @sizeOf(NanoVDBFileHeader) + @sizeOf(NanoVDBFileMetaData) + metadata.name_size };
    }

    fn field(self: TestGrid, buffer: []u8, comptime name: []const u8) *align(1) @FieldType(c.pnanovdb_grid_t, name) {
        return @ptrCast(buffer[self.offset + @offsetOf(c.pnanovdb_grid_t, name) ..]);
    }

    /// Turn root tile `index` into a constant tile without a child.
    fn dropChild(self: TestGrid, allocator: std.mem.Allocator, buffer: []u8, index: u32, active: bool, value: f32) !void {
        const nano: NanoReader = try .init(allocator, buffer);
        defer allocator.free(nano.words);
        const tile = c.pnanovdb_root_get_tile(GRID_TYPE, nano.root, index);
        const base = self.offset + @as(usize, @intCast(tile.address.byte_offset));
        const value_offset = self.offset + @as(usize, @intCast(c.pnanovdb_root_tile_get_value_address(GRID_TYPE, nano.buf, tile).byte_offset));
        std.mem.writeInt(i64, buffer[base + c.PNANOVDB_ROOT_TILE_OFF_CHILD ..][0..8], 0, .little);
        std.mem.writeInt(u32, buffer[base + c.PNANOVDB_ROOT_TILE_OFF_STATE ..][0..4], @intFromBool(active), .little);
        std.mem.writeInt(u32, buffer[value_offset..][0..4], @bitCast(value), .little);
    }
};

fn expectConvertError(expected: anyerror, buffer: []const u8, format: picovdb.Format) !void {
    var file: picovdb.File = .{};
    defer file.deinit(std.testing.allocator);
    try std.testing.expectError(expected, convertNanoVDB(std.testing.allocator, buffer, &file, format));
}

test "unsupported input is rejected" {
    const allocator = std.testing.allocator;
    const source = try readTestFile(allocator, "data/sphere.nvdb");
    defer allocator.free(source);
    const grid = try TestGrid.first(source);
    const patched = try allocator.alloc(u8, source.len);
    defer allocator.free(patched);

    try expectConvertError(error.FileTooSmall, source[0..8], .f32);
    try expectConvertError(error.FileTooSmall, source[0 .. source.len - 64], .f32);

    @memcpy(patched, source);
    patched[0] +%= 1;
    try expectConvertError(error.NotNanoVDB, patched, .f32);

    @memcpy(patched, source);
    std.mem.writeInt(u16, patched[@sizeOf(NanoVDBFileHeader) + @offsetOf(NanoVDBFileMetaData, "codec") ..][0..2], 1, .little);
    try expectConvertError(error.UnsupportedCompression, patched, .f32);

    @memcpy(patched, source);
    grid.field(patched, "grid_type").* = c.PNANOVDB_GRID_TYPE_DOUBLE;
    try expectConvertError(error.UnsupportedGridType, patched, .f32);
}

test "fog keeps its densities in every format" {
    const allocator = std.testing.allocator;
    const buffer = try readTestFile(allocator, "data/smoke.nvdb");
    defer allocator.free(buffer);
    for ([_]picovdb.Format{ .u8, .u16, .f16, .f32 }) |format| {
        var file: picovdb.File = .{};
        defer file.deinit(allocator);
        try convertNanoVDB(allocator, buffer, &file, format);
        const grid = &file.grids.items[0];
        try std.testing.expectEqual(@backingInt(picovdb.Kind.density), grid.kind);
        try std.testing.expectEqual(@as(f32, 1), grid.inside);
        const densest = if (format == .f16) 1 else grid.value_scale * 65535;
        try expectSameVoxels(allocator, buffer, &file, grid, 1, halfStep(format, if (format == .u8) grid.value_scale * 255 else densest));
    }

    // Without the densest value there is no range for integers.
    const header = try TestGrid.first(buffer);
    header.field(buffer, "flags").* &= ~@as(u32, c.PNANOVDB_GRID_FLAGS_HAS_MIN_MAX);
    try expectConvertError(error.MissingValueRange, buffer, .u8);
}

test "files with several segments, and segments with several grids" {
    const allocator = std.testing.allocator;
    const source = try readTestFile(allocator, "data/sphere.nvdb");
    defer allocator.free(source);
    const header_size = @sizeOf(NanoVDBFileHeader);
    const grid = try TestGrid.first(source);
    const grid_bytes = source[grid.offset..][0..@intCast(grid.field(source, "grid_size").*)];

    // Names have any length, so what follows them is not aligned.
    var buffer: std.ArrayList(u8) = .empty;
    defer buffer.deinit(allocator);
    for ([_][]const []const u8{ &.{ "ab\x00", "second\x00" }, &.{"third\x00"} }) |names| {
        const segment = buffer.items.len;
        try buffer.appendSlice(allocator, source[0..header_size]);
        std.mem.writeInt(u16, buffer.items[segment + @offsetOf(NanoVDBFileHeader, "grid_count") ..][0..2], @intCast(names.len), .little);
        for (names) |name| {
            const metadata = buffer.items.len;
            try buffer.appendSlice(allocator, source[header_size..][0..@sizeOf(NanoVDBFileMetaData)]);
            std.mem.writeInt(u32, buffer.items[metadata + @offsetOf(NanoVDBFileMetaData, "name_size") ..][0..4], @intCast(name.len), .little);
            try buffer.appendSlice(allocator, name);
        }
        for (names) |_| try buffer.appendSlice(allocator, grid_bytes);
    }
    // A raw file is only grids, which have names of their own.
    const raw = try std.mem.concat(allocator, u8, &.{ grid_bytes, grid_bytes });
    defer allocator.free(raw);

    for ([_][]const u8{ buffer.items, raw }, [_][]const []const u8{ &.{ "ab", "second", "third" }, &.{ "ls_sphere", "ls_sphere" } }) |bytes, names| {
        var file: picovdb.File = .{};
        defer file.deinit(allocator);
        try convertNanoVDB(allocator, bytes, &file, .u8);
        try std.testing.expectEqual(names.len, file.grids.items.len);
        for (names, file.names.items) |expected, name| try std.testing.expectEqualStrings(expected, name);
        const last = &file.grids.items[names.len - 1];
        try expectSameVoxels(allocator, source, &file, last, null, halfStep(.u8, last.outside - last.inside));
    }

    // Only the grids that are picked have to be of a type that can be converted, and have a unique name.
    const grids = try listGrids(allocator, buffer.items);
    defer allocator.free(grids);
    const second: TestGrid = .{ .offset = grids[1].bytes.ptr - buffer.items.ptr };
    second.field(buffer.items, "grid_type").* = c.PNANOVDB_GRID_TYPE_DOUBLE;
    var file: picovdb.File = .{};
    defer file.deinit(allocator);
    for ([_][]const u8{ "third", "ab" }, 1..) |name, count| {
        try convertNamed(allocator, findGrid(grids, name).?, &file, &.{ .values = .u8 });
        try std.testing.expectEqual(count, file.names.items.len);
        try std.testing.expectEqualStrings(name, file.names.items[count - 1]);
    }
    try std.testing.expectError(error.UnsupportedGridType, convertNamed(allocator, findGrid(grids, "second").?, &file, &.{ .values = .u8 }));
    try std.testing.expectEqual(null, findGrid(grids, "fourth"));
    const same = try listGrids(allocator, raw);
    defer allocator.free(same);
    try std.testing.expectEqual(null, findGrid(same, "ls_sphere"));
}

test "a grid without voxels converts in every format" {
    const allocator = std.testing.allocator;
    const jobs = jobsOf(&std.testing.io);
    // NanoVDB writes a root without tiles. Its largest value is 0, and so is fog outside, whatever
    // the background.
    const Empty = extern struct { grid: c.pnanovdb_grid_t, tree: c.pnanovdb_tree_t, root: c.pnanovdb_root_t, values: [8]u32 };
    var empty = std.mem.zeroes(Empty);
    empty.grid.magic = c.PNANOVDB_MAGIC_GRID;
    empty.grid.grid_size = @sizeOf(Empty);
    empty.grid.flags = c.PNANOVDB_GRID_FLAGS_HAS_MIN_MAX;
    empty.grid.grid_class = c.PNANOVDB_GRID_CLASS_FOG_VOLUME;
    empty.grid.grid_type = c.PNANOVDB_GRID_TYPE_FLOAT;
    // The longest name that a grid has room for. In a raw file, a grid has no other name.
    const name = "flame" ++ @as([250]u8, @splat('-'));
    @memcpy(std.mem.asBytes(&empty.grid.grid_name)[0..name.len], name);
    empty.tree.node_offset_root = @sizeOf(c.pnanovdb_tree_t);
    const least = std.math.minInt(i32);
    const largest = std.math.maxInt(i32);
    empty.root.bbox_min = .{ .x = largest, .y = largest, .z = largest };
    empty.root.bbox_max = .{ .x = least, .y = least, .z = least };
    empty.root.pad1 = @bitCast(@as(f32, 0.25)); // the background of a grid of floats

    for ([_]picovdb.Format{ .u8, .u16, .f16, .f32 }) |format| {
        var file: picovdb.File = .{};
        defer file.deinit(allocator);
        for (0..2) |_| try convertNanoVDB(allocator, std.mem.asBytes(&empty), &file, format);
        try picovdb.addLevels(allocator, jobs, &file, 4);
        const bytes = try picovdb.encode(allocator, jobs, &file, .gzip);
        defer allocator.free(bytes);
        var read = try picovdb.decode(allocator, bytes);
        defer read.deinit(allocator);
        try std.testing.expectEqual(2, read.grids.items.len);
        for (read.grids.items, read.names.items) |*grid, own_name| {
            try std.testing.expectEqualStrings(name, own_name);
            try std.testing.expectEqual(0, grid.upper_count);
            try std.testing.expectEqual([3]i32{ largest, largest, largest }, grid.bounds_min);
            try std.testing.expectEqual([3]i32{ least, least, least }, grid.bounds_max);
            try std.testing.expect(grid.value_scale > 0);
            if (format == .u8) try std.testing.expect(grid.value_scale * 255 < 1e-5);
            var accessor: picovdb.Accessor = .init(&read, grid);
            try std.testing.expectEqual(0, accessor.getValue(.{ 1, 2, 3 }));
        }
    }
}

/// Writes a value into the bytes of a grid that a test makes.
fn put(to: []u8, at: usize, value: anytype) void {
    @memcpy(to[at..][0..@sizeOf(@TypeOf(value))], std.mem.asBytes(&value));
}

/// A NanoVDB grid of colors, with one upper node, one lower node and one leaf at the start of each.
/// Slot 1 of both nodes has the same color all over. The last voxel of the leaf, slot 2 of the lower
/// node and slot 3 of the upper one aren't active, but still have a color.
fn makeColors(allocator: std.mem.Allocator, tiles: [2][3]f32, leaf: *const [512][3]f32, longest: [3]f32) ![]align(4) u8 {
    const TYPE = c.PNANOVDB_GRID_TYPE_VEC3F;
    const sizes = &c.pnanovdb_grid_type_constants[TYPE];
    const root = @sizeOf(c.pnanovdb_grid_t) + @sizeOf(c.pnanovdb_tree_t);
    const upper = root + sizes.root_size + sizes.root_tile_size;
    const lower = upper + sizes.upper_size;
    const leaf_at = lower + sizes.lower_size;
    const bytes = try allocator.alignedAlloc(u8, .@"4", leaf_at + sizes.leaf_size);
    @memset(bytes, 0);
    var grid = std.mem.zeroes(c.pnanovdb_grid_t);
    grid.magic = c.PNANOVDB_MAGIC_GRID;
    grid.grid_size = bytes.len;
    grid.flags = c.PNANOVDB_GRID_FLAGS_HAS_MIN_MAX;
    grid.grid_type = TYPE;
    @memcpy(std.mem.asBytes(&grid.grid_name)[0..2], "Cd");
    put(bytes, 0, grid);
    var tree = std.mem.zeroes(c.pnanovdb_tree_t);
    tree.node_offset_root = @sizeOf(c.pnanovdb_tree_t);
    put(bytes, @sizeOf(c.pnanovdb_grid_t), tree);

    put(bytes, root + c.PNANOVDB_ROOT_OFF_BBOX_MAX, [3]i32{ 7, 7, 255 });
    put(bytes, root + c.PNANOVDB_ROOT_OFF_TABLE_SIZE, @as(u32, 1));
    put(bytes, root + sizes.root_off_max, longest);
    put(bytes, root + sizes.root_size + c.PNANOVDB_ROOT_TILE_OFF_CHILD, @as(i64, upper - root));
    // The tables of the nodes start with how far away the child is, and then have a color.
    put(bytes, upper + c.PNANOVDB_UPPER_OFF_CHILD_MASK, @as(u32, 1));
    put(bytes, upper + c.PNANOVDB_UPPER_OFF_VALUE_MASK, @as(u32, 2));
    put(bytes, upper + sizes.upper_off_table, @as(i64, lower - upper));
    put(bytes, upper + sizes.upper_off_table + sizes.table_stride, tiles[0]);
    put(bytes, lower + c.PNANOVDB_LOWER_OFF_CHILD_MASK, @as(u32, 1));
    put(bytes, lower + c.PNANOVDB_LOWER_OFF_VALUE_MASK, @as(u32, 2));
    put(bytes, lower + sizes.lower_off_table, @as(i64, leaf_at - lower));
    put(bytes, lower + sizes.lower_off_table + sizes.table_stride, tiles[1]);
    put(bytes, upper + sizes.upper_off_table + 3 * sizes.table_stride, leaf[511]);
    put(bytes, lower + sizes.lower_off_table + 2 * sizes.table_stride, leaf[511]);
    @memset(bytes[leaf_at + c.PNANOVDB_LEAF_OFF_VALUE_MASK ..][0..64], 0xff);
    bytes[leaf_at + c.PNANOVDB_LEAF_OFF_VALUE_MASK + 63] = 0x7f;
    put(bytes, leaf_at + sizes.leaf_off_table, leaf.*);
    return bytes;
}

test "a grid of colors becomes one of fog for each of red, green and blue" {
    const allocator = std.testing.allocator;
    // Colors can be over 1, as in light that fog gives off.
    var leaf: [512][3]f32 = undefined;
    for (&leaf, 0..) |*color, n| {
        const v = @as(f32, @floatFromInt(n)) / 510;
        color.* = .{ 3 * v, 2 * (1 - v), 6 * v };
    }
    leaf[511] = .{ -0.5, 0.5, -0.5 };
    // The longest color is the one of voxel 510. A shorter one has the largest number.
    const tiles: [2][3]f32 = .{ .{ 0.5, 1, 6.5 }, .{ 0, 4, 0.25 } };
    const bytes = try makeColors(allocator, tiles, &leaf, leaf[510]);
    defer allocator.free(bytes);
    const grids = try listGrids(allocator, bytes);
    defer allocator.free(grids);

    for ([_]picovdb.Format{ .u8, .u16, .f16, .f32 }) |format| {
        var file: picovdb.File = .{};
        defer file.deinit(allocator);
        try convertNamed(allocator, grids[0], &file, &.{ .values = format });
        try std.testing.expectEqual(3, file.grids.items.len);
        for (file.grids.items, file.names.items, [_][]const u8{ "Cd.r", "Cd.g", "Cd.b" }, 0..) |*grid, name, expected, i| {
            try std.testing.expectEqualStrings(expected, name);
            try std.testing.expectEqual(@backingInt(picovdb.Kind.density), grid.kind);
            try std.testing.expectEqual(file.grids.items[0].value_scale, grid.value_scale);
            var accessor: picovdb.Accessor = .init(&file, grid);
            const tolerance = halfStep(format, 8); // the length of the longest color, as f16 rounds it
            for (leaf[0..511], 0..) |color, n| try std.testing.expectApproxEqAbs(color[i], accessor.getValue(picovdb.slotOrigin(.{ 0, 0, 0 }, @intCast(n), 0, 3)), tolerance);
            try std.testing.expectApproxEqAbs(tiles[1][i], accessor.getValue(.{ 7, 0, 15 }), tolerance);
            try std.testing.expectApproxEqAbs(tiles[0][i], accessor.getValue(.{ 0, 127, 128 }), tolerance);
            for ([_][3]i32{ .{ 7, 7, 7 }, .{ 0, 0, 16 }, .{ 0, 0, 24 }, .{ 0, 0, 256 }, .{ 0, 0, 384 }, .{ -1, 0, 0 } }) |outside| {
                try std.testing.expectEqual(0, accessor.getValue(outside));
            }
        }
    }
    try expectConvertError(error.UnsupportedGridType, bytes, .f32); // only by name

    // This is what NanoVDB takes for the longest color if no voxel is active.
    const none = try makeColors(allocator, tiles, &leaf, @splat(-std.math.floatMax(f32)));
    defer allocator.free(none);
    const empty = try listGrids(allocator, none);
    defer allocator.free(empty);
    var file: picovdb.File = .{};
    defer file.deinit(allocator);
    try convertNamed(allocator, empty[0], &file, &.{ .values = .u8 });
    try std.testing.expect(file.grids.items[0].value_scale * 255 < 1e-5);
}

/// What the points of makePoints have besides their positions. The numbers are for all of them.
const TestAttribute = struct { name: []const u8, data_type: u32 = c.PNANOVDB_GRID_TYPE_VEC3F, semantic: u32 = 0, numbers: []const f32 };

/// A NanoVDB grid of points: one leaf, with some of them in its first and its last voxel. A voxel is
/// 0.5 wide.
fn makePoints(allocator: std.mem.Allocator, first: []const [3]f32, last: []const [3]f32, attributes: []const TestAttribute) ![]align(4) u8 {
    const TYPE = c.PNANOVDB_GRID_TYPE_UINT32;
    const sizes = &c.pnanovdb_grid_type_constants[TYPE];
    const root = @sizeOf(c.pnanovdb_grid_t) + @sizeOf(c.pnanovdb_tree_t);
    const upper = root + sizes.root_size + sizes.root_tile_size;
    const lower = upper + sizes.upper_size;
    const leaf = lower + sizes.lower_size;
    const metadata = leaf + sizes.leaf_size;
    const data = metadata + @sizeOf(c.pnanovdb_gridblindmetadata_t) * (1 + attributes.len);
    const count = first.len + last.len;
    var size = data + count * @sizeOf([3]f32);
    for (attributes) |*attribute| size += attribute.numbers.len * @sizeOf(f32);
    const bytes = try allocator.alignedAlloc(u8, .@"4", size);
    @memset(bytes, 0);
    var grid = std.mem.zeroes(c.pnanovdb_grid_t);
    grid.magic = c.PNANOVDB_MAGIC_GRID;
    grid.grid_size = bytes.len;
    grid.grid_type = TYPE;
    grid.grid_class = c.PNANOVDB_GRID_CLASS_POINT_DATA;
    grid.blind_metadata_offset = metadata;
    grid.blind_metadata_count = @intCast(1 + attributes.len);
    grid.voxel_size = @splat(0.5);
    for (0..3) |axis| grid.map.invmatf[axis * 4] = 2;
    @memcpy(std.mem.asBytes(&grid.grid_name)[0..6], "points");
    put(bytes, 0, grid);
    var tree = std.mem.zeroes(c.pnanovdb_tree_t);
    tree.node_offset_root = @sizeOf(c.pnanovdb_tree_t);
    put(bytes, @sizeOf(c.pnanovdb_grid_t), tree);
    put(bytes, root + c.PNANOVDB_ROOT_OFF_BBOX_MAX, [3]i32{ 7, 7, 7 });
    put(bytes, root + c.PNANOVDB_ROOT_OFF_TABLE_SIZE, @as(u32, 1));
    put(bytes, root + sizes.root_size + c.PNANOVDB_ROOT_TILE_OFF_CHILD, @as(i64, upper - root));
    put(bytes, upper + c.PNANOVDB_UPPER_OFF_CHILD_MASK, @as(u32, 1));
    put(bytes, upper + sizes.upper_off_table, @as(i64, lower - upper));
    put(bytes, lower + c.PNANOVDB_LOWER_OFF_CHILD_MASK, @as(u32, 1));
    put(bytes, lower + c.PNANOVDB_LOWER_OFF_VALUE_MASK, @as(u32, 2)); // the same value all through a slot, but no points
    put(bytes, lower + sizes.lower_off_table, @as(i64, leaf - lower));
    bytes[leaf + c.PNANOVDB_LEAF_OFF_VALUE_MASK] = 1;
    bytes[leaf + c.PNANOVDB_LEAF_OFF_VALUE_MASK + 63] = 0x80;
    for (0..512) |n| put(bytes, leaf + sizes.leaf_off_table + n * 4, @as(u32, @intCast(if (n < 511) first.len else count)));
    var positions = std.mem.zeroes(c.pnanovdb_gridblindmetadata_t);
    positions.data_offset = @intCast(data - metadata);
    positions.value_count = count;
    positions.value_size = @sizeOf([3]f32);
    positions.semantic = c.PNANOVDB_GRIDBLINDMETADATA_SEMANTIC_POINT_POSITION;
    positions.data_type = c.PNANOVDB_GRID_TYPE_VEC3F;
    put(bytes, metadata, positions);
    @memcpy(bytes[data..][0 .. first.len * 12], std.mem.sliceAsBytes(first));
    @memcpy(bytes[data + first.len * 12 ..][0 .. last.len * 12], std.mem.sliceAsBytes(last));
    var at = data + count * @sizeOf([3]f32);
    for (attributes, 1..) |*attribute, i| {
        const own = metadata + i * @sizeOf(c.pnanovdb_gridblindmetadata_t);
        var described = std.mem.zeroes(c.pnanovdb_gridblindmetadata_t);
        described.data_offset = @intCast(at - own);
        described.value_count = count;
        described.semantic = attribute.semantic;
        described.data_type = attribute.data_type;
        @memcpy(std.mem.asBytes(&described.name)[0..attribute.name.len], attribute.name);
        put(bytes, own, described);
        @memcpy(bytes[at..][0 .. attribute.numbers.len * 4], std.mem.sliceAsBytes(attribute.numbers));
        at += attribute.numbers.len * 4;
    }
    return bytes;
}

test "a grid of points keeps every point in its voxel" {
    const allocator = std.testing.allocator;
    const bytes = try makePoints(allocator, &.{ .{ 0.5, 0, -0.5 }, .{ -0.5, 0.1, 0.2 } }, &.{.{ 0, 0.25, 0.4 }}, &.{});
    defer allocator.free(bytes);
    var file: picovdb.File = .{};
    defer file.deinit(allocator);
    try convertNanoVDB(allocator, bytes, &file, .f32);
    try std.testing.expectEqual(@backingInt(picovdb.Kind.points), file.grids.items[0].kind);
    var accessor: picovdb.Accessor = .init(&file, &file.grids.items[0]);
    // Those of a voxel are in order.
    try std.testing.expectEqualSlices(picovdb.Position(.u8), &.{ .{ 0, 153, 179, 0 }, .{ 255, 128, 0, 0 } }, accessor.points(.u8, @splat(0)));
    try std.testing.expectEqualSlices(picovdb.Position(.u8), &.{.{ 128, 191, 230, 0 }}, accessor.points(.u8, @splat(7)));
    for ([_][3]i32{ .{ 0, 0, 1 }, .{ 0, 0, 8 }, .{ 0, 0, -1 } }) |empty| try std.testing.expectEqual(0, accessor.points(.u8, empty).len);

    var fine: picovdb.File = .{};
    defer fine.deinit(allocator);
    const grids = try listGrids(allocator, bytes);
    defer allocator.free(grids);
    try convertGrid(allocator, grids[0], &fine, &.{ .position = .u16 });
    accessor = .init(&fine, &fine.grids.items[0]);
    try std.testing.expectEqualSlices(picovdb.Position(.u16), &.{ .{ 0, 39321, 45875, 0 }, .{ 65535, 32768, 0, 0 } }, accessor.points(.u16, @splat(0)));
    try std.testing.expectEqualSlices(picovdb.Position(.u16), &.{.{ 32768, 49151, 58982, 0 }}, accessor.points(.u16, @splat(7)));

    // Floats stay as the source has them.
    var exact: picovdb.File = .{};
    defer exact.deinit(allocator);
    try convertGrid(allocator, grids[0], &exact, &.{ .position = .f32 });
    accessor = .init(&exact, &exact.grids.items[0]);
    try std.testing.expectEqualSlices(picovdb.Position(.f32), &.{ .{ -0.5, 0.1, 0.2, 0 }, .{ 0.5, 0, -0.5, 0 } }, accessor.points(.f32, @splat(0)));
    try std.testing.expectEqualSlices(picovdb.Position(.f32), &.{.{ 0, 0.25, 0.4, 0 }}, accessor.points(.f32, @splat(7)));

    const metadata: *c.pnanovdb_gridblindmetadata_t = @ptrCast(@alignCast(bytes[bytes.len - 3 * 12 - @sizeOf(c.pnanovdb_gridblindmetadata_t) ..]));
    metadata.value_count = 2; // one less than the leaf has
    try expectConvertError(error.InvalidPoints, bytes, .f32);
    metadata.value_count = 1 << 40;
    try expectConvertError(error.FileTooSmall, bytes, .f32);
    metadata.value_count = 3;
    metadata.semantic = c.PNANOVDB_GRIDBLINDMETADATA_SEMANTIC_POINT_VELOCITY;
    try expectConvertError(error.MissingPositions, bytes, .f32);

    // A leaf counts its points in 16 bits.
    const many = try allocator.alloc([3]f32, 65535);
    defer allocator.free(many);
    @memset(many, @splat(0));
    const full = try makePoints(allocator, many[0..65534], many[0..1], &.{});
    defer allocator.free(full);
    var other: picovdb.File = .{};
    defer other.deinit(allocator);
    try convertNanoVDB(allocator, full, &other, .f32);
    try std.testing.expectEqual(65535, other.countLeaf(&other.grids.items[0], &other.leaves.items[0]).children);
    const over = try makePoints(allocator, many, many[0..1], &.{});
    defer allocator.free(over);
    try expectConvertError(error.TooManyPoints, over, .f32);
}

test "the attributes of points stay with them" {
    const allocator = std.testing.allocator;
    // The converter turns the first two around, as it sorts the points of a voxel.
    const attributes = [_]TestAttribute{
        .{ .name = "Cd", .numbers = &.{ 1, 2, 3, 4, 5, 6, 7, 8, 9 } },
        .{ .name = "V", .semantic = c.PNANOVDB_GRIDBLINDMETADATA_SEMANTIC_POINT_VELOCITY, .numbers = &.{ 1, 2, 3, 4, 5, 6, 7, 8, -9 } },
        .{ .name = "v", .numbers = &.{ 1, 2, 3, 4, 5, 6, 7, 8, -9 } },
        .{ .name = "pscale", .data_type = c.PNANOVDB_GRID_TYPE_FLOAT, .numbers = &.{ 0.25, 0.5, 1 } },
        .{ .name = "same", .data_type = c.PNANOVDB_GRID_TYPE_FLOAT, .numbers = &.{ 5, 5, 5 } },
        .{ .name = "id", .data_type = c.PNANOVDB_GRID_TYPE_INT32, .numbers = &.{ 0, 0, 0 } },
    };
    const first = [_][3]f32{ .{ 0.5, 0, -0.5 }, .{ -0.5, 0.1, 0.2 } };
    const last = [_][3]f32{.{ 0, 0.25, 0.4 }};
    const bytes = try makePoints(allocator, &first, &last, &attributes);
    defer allocator.free(bytes);
    const velocities = [_]f32{ 8, 10, 12, 2, 4, 6, 14, 16, -18 }; // in voxels
    const expected = [_][]const f32{ &.{ 4, 5, 6, 1, 2, 3, 7, 8, 9 }, &velocities, &velocities, &.{ 1, 0.5, 2 }, &.{ 5, 5, 5 } };
    for ([_]picovdb.Format{ .u8, .u16, .f16, .f32 }) |format| {
        var made: picovdb.File = .{};
        defer made.deinit(allocator);
        try convertNanoVDB(allocator, bytes, &made, format);
        const encoded = try picovdb.encode(allocator, jobsOf(&std.testing.io), &made, .gzip);
        defer allocator.free(encoded);
        var file = try picovdb.decode(allocator, encoded);
        defer file.deinit(allocator);
        try std.testing.expectEqual(expected.len, file.channels.items.len); // without id
        for (file.channels.items, expected, attributes[0..expected.len]) |*channel, numbers, *attribute| {
            try std.testing.expectEqualStrings(attribute.name, channel.name);
            try std.testing.expectEqual(picovdb.Voxels.points, channel.on);
            try std.testing.expectEqual(numbers.len, channel.components * 3);
            const scale = (channel.max - channel.min) / picovdb.formatMax(format);
            for (numbers, 0..) |number, i| {
                const stored: f32 = switch (format) {
                    .u8 => @floatFromInt(channel.data.items[i]),
                    .u16 => @floatFromInt(std.mem.bytesAsSlice(u16, channel.data.items)[i]),
                    .f16 => std.mem.bytesAsSlice(f16, channel.data.items)[i],
                    .f32 => std.mem.bytesAsSlice(f32, channel.data.items)[i],
                    _ => unreachable,
                };
                try std.testing.expectApproxEqAbs(number, channel.min + stored * scale, scale / 2 + 1e-5);
            }
        }
    }

    // An attribute can have a type of its own.
    var arena: std.heap.ArenaAllocator = .init(allocator);
    defer arena.deinit();
    const types: Types = try .parse(arena.allocator(), "u8,v=f16,position=u16,pscale=f32");
    const grids = try listGrids(allocator, bytes);
    defer allocator.free(grids);
    var mixed: picovdb.File = .{};
    defer mixed.deinit(allocator);
    try convertGrid(allocator, grids[0], &mixed, &types);
    try std.testing.expectEqual(@backingInt(picovdb.Format.u16), mixed.grids.items[0].format);
    for (mixed.channels.items, [_]picovdb.Format{ .u8, .u8, .f16, .f32, .u8 }) |*channel, format| try std.testing.expectEqual(format, channel.format);

    const reserved = try makePoints(allocator, &first, &last, &.{.{ .name = "position", .numbers = &@as([9]f32, @splat(0)) }});
    defer allocator.free(reserved);
    try expectConvertError(error.ReservedName, reserved, .f32);
    const short = try makePoints(allocator, &first, &last, &.{.{ .name = "Cd", .numbers = &@as([8]f32, @splat(0)) }});
    defer allocator.free(short);
    try expectConvertError(error.FileTooSmall, short, .f32);
}

test "the points of a file from OpenVDB lie on its sphere" {
    const allocator = std.testing.allocator;
    const buffer = try readTestFile(allocator, "data/sphere_points.nvdb");
    defer allocator.free(buffer);
    var file: picovdb.File = .{};
    defer file.deinit(allocator);
    try convertNanoVDB(allocator, buffer, &file, .f32);
    // They are all on a sphere around the origin.
    const grid = &file.grids.items[0];
    var accessor: picovdb.Accessor = .init(&file, grid);
    var count: usize = 0;
    for (0..17 * 17 * 17) |i| {
        const ijk: [3]i32 = .{ @intCast(i / 289), @intCast(i / 17 % 17), @intCast(i % 17) };
        for (accessor.points(.u8, .{ ijk[0] - 8, ijk[1] - 8, ijk[2] - 8 })) |position| {
            count += 1;
            var squares: f32 = 0;
            for (ijk, position[0..3]) |v, at| {
                const p = @as(f32, @floatFromInt(v - 8)) - 0.5 + @as(f32, @floatFromInt(at)) / 255;
                squares += p * p;
            }
            try std.testing.expectApproxEqAbs(8.4957, @sqrt(squares), 0.005);
        }
    }
    try std.testing.expectEqual(9802, count);
}

test "root tiles without a child keep roots and uppers 1:1" {
    const allocator = std.testing.allocator;
    const source = try readTestFile(allocator, "data/sphere.nvdb");
    defer allocator.free(source);
    const grid = try TestGrid.first(source);
    const patched = try allocator.alloc(u8, source.len);
    defer allocator.free(patched);

    // Tile 0 becomes outside, tile 1 inside.
    @memcpy(patched, source);
    try grid.dropChild(allocator, patched, 0, false, 1);
    try grid.dropChild(allocator, patched, 1, false, -1);

    var file: picovdb.File = .{};
    defer file.deinit(allocator);
    try convertNanoVDB(allocator, patched, &file, .f32);
    try std.testing.expectEqual(@as(usize, 7), file.roots.items.len);
    try std.testing.expectEqual(file.roots.items.len, file.uppers.items.len);

    // Octants sort by key, so the first remaining root is the inside tile.
    var accessor: picovdb.Accessor = .init(&file, &file.grids.items[0]);
    try std.testing.expectEqual(@as(u32, 1), accessor.get(picovdb.keyToCoord(file.roots.items[0].key)));

    @memcpy(patched, source);
    try grid.dropChild(allocator, patched, 0, true, 1);
    try expectConvertError(error.UnsupportedActiveRootTile, patched, .f32);
}
