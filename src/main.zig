const std = @import("std");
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
    } else if (std.mem.eql(u8, command, "heights")) {
        try heightsCommand(init.io, init.gpa, args[2..]);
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
    std.debug.print("  convert [--type <type>] [--levels <n>] [--grids <name>,...] <src>.nvdb... <dst>.pvdb\n", .{});
    std.debug.print("                                                   Convert NanoVDB files to one PicoVDB file\n", .{});
    std.debug.print("                                                   (several files make a sequence, with a frame for each in the order given)\n", .{});
    std.debug.print("  mesh --voxel <size> [--width <hw>] [--rotate-x|y|z <deg>]... [--type <type>] [--levels <n>] <src>.stl <dst>.pvdb\n", .{});
    std.debug.print("                                                   Voxelize an STL mesh to a PicoVDB level set\n", .{});
    std.debug.print("                                                   (rotations apply in command-line order)\n", .{});
    std.debug.print("  heights --voxel <size> [--step <s>] [--range <low> <high>] [--floor <y>] <src>:<width>x<depth>[:<x>,<z>[:<level>]]... <dst>.pvdb\n", .{});
    std.debug.print("                                                   Convert heights to a grid of ground, with all of its levels\n", .{});
    std.debug.print("  levels [--levels <n>] <src>.pvdb <dst>.pvdb      Add coarser levels to the grids that have none\n", .{});
    std.debug.print("\nThe type is how values are stored: " ++ FORMATS ++ ". The default is f32.\n", .{});
    std.debug.print("Levels is how many coarser versions of each grid to add at most, each at half the resolution\nof the one before. The default is to add them until one is at most 128 voxels across.\n", .{});
    std.debug.print("Grids is which grids to take from each source, by name and in the order given. The default is all of them.\nThe first one starts a frame, so it must have the same name in each source.\nA grid of colors, with three floats for each voxel, has to be named here. It becomes three grids: its name with .r, .g and .b.\n", .{});
    std.debug.print("\nHeights are 32-bit floats, little endian, row by row from north to south, with west first. NaN is no height.\nRange and floor are in the same units as the heights. The range is what can be stored, and the floor is the bottom of the ground.\nThe defaults are the range of the heights, and a voxel below the lowest. Step is that of a stored height, in voxels:\na power of two that is at most 1. The default is the finest that fits, from 1/128 on.\n", .{});
    std.debug.print("With several sources, x and z are the first column of each, counted in columns of its level. Those of level 1 are two voxels apart,\nthose of level 2 four, and so on. The finest source that has a height is taken. The coarsest one has to cover everything.\n", .{});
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
    var format: picovdb.Format = .f32;
    var max_levels: u32 = std.math.maxInt(u32);
    var names: ?[]const u8 = null;
    var paths: std.ArrayList([]const u8) = .empty;
    defer paths.deinit(allocator);
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--type")) {
            i += 1;
            if (i >= args.len) fatal("--type requires a value: " ++ FORMATS, .{});
            format = parseFormat(args[i]);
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
        std.debug.print("Converting '{s}' to '{s}' (type: {t})...\n", .{ src_path, dst_path, format });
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
                convertNamed(allocator, grid, &file, format) catch |err| failGrid(src_path, grid.name, err);
            }
        } else {
            for (grids) |grid| convertGrid(allocator, grid, &file, format) catch |err| failGrid(src_path, grid.name, err);
        }
        // A frame starts at each grid with the name of the first one in the file. framesOf in
        // ts/sequence.ts has the same rule.
        if (!std.mem.eql(u8, file.names.items[first], file.names.items[0])) {
            fatal("'{s}' starts with grid '{s}', but the first source with '{s}'. All must start with the same one", .{ src_path, file.names.items[first], file.names.items[0] });
        }
    }
    picovdb.addLevels(allocator, jobsOf(&io), &file, max_levels) catch |err| fatal("could not add levels: {t}", .{err});
    try writeFile(io, allocator, dst_path, &file);
}

/// Ends the program with an error that names the grid, and with a hint if there is one.
fn failGrid(src_path: []const u8, name: []const u8, err: anyerror) noreturn {
    const hint = switch (err) {
        error.UnsupportedGridType => ". Only grids of floats can be converted, and grids of colors if --grids names them. --grids can also leave this one out",
        error.MissingValueRange => ". The source doesn't say how dense its fog gets, which u8 and u16 need. Use --type f16 or f32",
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

/// The most to read or write at once. macOS refuses 2 GB and more.
const MOST_AT_ONCE = 1 << 30;

/// Reads a whole file. The bytes are aligned for floats.
fn readFile(io: std.Io, allocator: std.mem.Allocator, path: []const u8) ![]align(4) u8 {
    const file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    const size = std.math.cast(usize, (try file.stat(io)).size) orelse return error.FileTooBig;
    const buffer = try allocator.alignedAlloc(u8, .@"4", size);
    errdefer allocator.free(buffer);
    var at: usize = 0;
    while (at < size) {
        const part = buffer[at..][0..@min(size - at, MOST_AT_ONCE)];
        if (try file.readPositionalAll(io, part, at) != part.len) return error.UnexpectedEndOfFile;
        at += part.len;
    }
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

/// A source of heights on the command line.
const HeightsArg = struct {
    path: []const u8,
    width: u32,
    depth: u32,
    x: i32 = 0,
    z: i32 = 0,
    level: u32 = 0,

    /// Reads <file>:<width>x<depth>[:<x>,<z>[:<level>]]. It starts at the end, as a path on
    /// Windows has a colon too. Returns null if it is something else.
    fn parse(arg: []const u8) ?HeightsArg {
        var source: HeightsArg = .{ .path = undefined, .width = undefined, .depth = undefined };
        var rest, var part = std.mem.cutScalarLast(u8, arg, ':') orelse return null;
        if (std.mem.indexOfAny(u8, part, "x,") == null) {
            source.level = std.fmt.parseInt(u32, part, 10) catch return null;
            rest, part = std.mem.cutScalarLast(u8, rest, ':') orelse return null;
            if (std.mem.indexOfScalar(u8, part, ',') == null) return null; // a level needs a place
        }
        if (std.mem.cutScalar(u8, part, ',')) |place| {
            source.x = std.fmt.parseInt(i32, place[0], 10) catch return null;
            source.z = std.fmt.parseInt(i32, place[1], 10) catch return null;
            rest, part = std.mem.cutScalarLast(u8, rest, ':') orelse return null;
        }
        const width, const depth = std.mem.cutScalar(u8, part, 'x') orelse return null;
        source.width = std.fmt.parseInt(u32, width, 10) catch return null;
        source.depth = std.fmt.parseInt(u32, depth, 10) catch return null;
        source.path = rest;
        return if (rest.len > 0) source else null;
    }
};

fn heightsCommand(io: std.Io, allocator: std.mem.Allocator, args: []const []const u8) !void {
    var voxel_size: ?f32 = null;
    var options: picovdb.heights.Options = .{ .voxel_size = undefined };
    var paths: std.ArrayList([]const u8) = .empty;
    defer paths.deinit(allocator);
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        var values: [2]f32 = undefined;
        const count: usize = if (std.mem.eql(u8, arg, "--range")) 2 else if (std.mem.eql(u8, arg, "--voxel") or std.mem.eql(u8, arg, "--step") or std.mem.eql(u8, arg, "--floor")) 1 else 0;
        for (values[0..count]) |*value| {
            i += 1;
            if (i >= args.len) fatal("{s} requires {s}", .{ arg, if (count == 2) "two values: <low> <high>" else "a value" });
            value.* = std.fmt.parseFloat(f32, args[i]) catch fatal("invalid number '{s}' for {s}", .{ args[i], arg });
            if (!std.math.isFinite(value.*)) fatal("{s} must be finite", .{arg});
        }
        if (count == 2) {
            options.low, options.high = values;
        } else if (std.mem.eql(u8, arg, "--voxel")) {
            voxel_size = values[0];
        } else if (std.mem.eql(u8, arg, "--step")) {
            if (values[0] <= 0) fatal("--step must be > 0", .{});
            options.step = values[0];
        } else if (std.mem.eql(u8, arg, "--floor")) {
            options.floor = values[0];
        } else {
            if (std.mem.startsWith(u8, arg, "--")) fatal("unknown flag '{s}'", .{arg});
            try paths.append(allocator, arg);
        }
    }
    options.voxel_size = voxel_size orelse fatal("heights requires --voxel <size>", .{});
    if (options.voxel_size <= 0) fatal("--voxel must be > 0", .{});
    const expected = "<src>:<width>x<depth>[:<x>,<z>[:<level>]]";
    if (paths.items.len < 2) fatal("expected " ++ expected ++ "... <dst>.pvdb", .{});
    const dst_path = paths.pop().?;
    if (!std.mem.endsWith(u8, dst_path, ".pvdb")) fatal("destination file must have .pvdb extension", .{});

    var file: picovdb.File = .{};
    defer file.deinit(allocator);
    {
        // The sources go before the file is packed, as both can take gigabytes.
        var sources: std.ArrayList(picovdb.heights.Source) = .empty;
        defer sources.deinit(allocator);
        defer for (sources.items) |*source| allocator.free(source.heights);
        for (paths.items) |arg| {
            const source = HeightsArg.parse(arg) orelse fatal("invalid source '{s}', expected " ++ expected, .{arg});
            const bytes = readFile(io, allocator, source.path) catch |err| fatal("could not read '{s}': {t}", .{ source.path, err });
            if (bytes.len != @as(u64, source.width) * source.depth * 4) fatal("'{s}' has {} bytes, but {}x{} heights take {}", .{ source.path, bytes.len, source.width, source.depth, @as(u64, source.width) * source.depth * 4 });
            try sources.append(allocator, .{ .heights = std.mem.bytesAsSlice(f32, bytes), .width = source.width, .depth = source.depth, .x = source.x, .z = source.z, .level = source.level });
        }
        var missing: [2]i32 = undefined;
        const name = std.fs.path.stem(HeightsArg.parse(paths.items[0]).?.path);
        picovdb.heights.heightsToGrid(allocator, jobsOf(&io), &file, name, sources.items, options, &missing) catch |err| switch (err) {
            error.NoHeight => fatal("no source has a height at column {}, {} of the full resolution, which the coarsest level needs", .{ missing[0], missing[1] }),
            error.BadHeights => fatal("the heights don't fit: one is infinite or out of --range, --step is not a power of two or too fine for the range, --floor is above the lowest height, or the sources are smaller than a cell or too far apart", .{}),
            else => fatal("could not convert the heights: {t}", .{err}),
        };
    }
    try writeFile(io, allocator, dst_path, &file);
}

/// Prints how heights are stored, and which levels have which part of them.
fn printHeights(file: *const picovdb.File) void {
    const step = file.grids.items[0].value_scale;
    std.debug.print("Heights: from {d} in steps of {d} voxels\n", .{ file.grids.items[0].value_min, step });
    if (step >= 1.0 / 16.0) std.debug.print("The light on flat ground can show steps this large. A smaller range or larger voxels make them finer.\n", .{});
    for (file.grids.items, 0..) |*grid, level| {
        const table = file.tableOf(grid);
        var count: usize = 0;
        for (table) |*tile| count += @intFromBool(tile.page != picovdb.NONE);
        std.debug.print("Level {}: {} of {} tiles{s}\n", .{ level, count, table.len, if (count < table.len) ". The others are read from the next level" else "" });
    }
}

fn writeFile(io: std.Io, allocator: std.mem.Allocator, path: []const u8, file: *const picovdb.File) !void {
    for (file.grids.items[0..file.names.items.len], file.names.items) |*grid, name| {
        const min = grid.bounds_min;
        const max = grid.bounds_max;
        var levels: u32 = 0;
        var level = grid.coarser;
        while (level != picovdb.NONE) : (level = file.grids.items[level].coarser) levels += 1;
        std.debug.print("Grid '{s}': {t}, voxels [{}, {}, {}] to [{}, {}, {}], {} coarser levels\n", .{ name, @as(picovdb.Kind, @fromBackingInt(@intCast(grid.kind))), min[0], min[1], min[2], max[0], max[1], max[2], levels });
    }
    if (file.heights.items.len > 0) printHeights(file) else std.debug.print("Tree: {} uppers, {} lowers, {} leaves, {} bytes of values\n", .{ file.uppers.items.len, file.lowers.items.len, file.leaves.items.len, file.values.items.len });
    const bytes = try picovdb.encode(allocator, jobsOf(&io), file, .gzip);
    defer allocator.free(bytes);
    writeBytes(io, path, bytes) catch |err| fatal("could not write '{s}': {t}", .{ path, err });
    std.debug.print("Wrote '{s}', {} bytes\n", .{ path, bytes.len });
}

fn writeBytes(io: std.Io, path: []const u8, bytes: []const u8) !void {
    const file = try std.Io.Dir.cwd().createFile(io, path, .{});
    defer file.close(io);
    var rest = bytes;
    while (rest.len > 0) {
        const part = rest[0..@min(rest.len, MOST_AT_ONCE)];
        try file.writeStreamingAll(io, part);
        rest = rest[part.len..];
    }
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
fn convertNamed(allocator: std.mem.Allocator, source: NanoGrid, file: *picovdb.File, format: picovdb.Format) !void {
    const header = try readStruct(c.pnanovdb_grid_t, source.bytes, 0);
    if (header.grid_type != c.PNANOVDB_GRID_TYPE_VEC3F) return convertGrid(allocator, source, file, format);
    for ("rgb", 0..) |letter, i| {
        const name = try std.fmt.allocPrint(allocator, "{s}.{c}", .{ source.name, letter });
        defer allocator.free(name);
        try convertNumbers(allocator, .{ .name = name, .bytes = source.bytes }, @intCast(i), file, format);
    }
}

/// Converts a grid of floats from a NanoVDB file, and adds it to `file`.
fn convertGrid(allocator: std.mem.Allocator, source: NanoGrid, file: *picovdb.File, format: picovdb.Format) !void {
    const header = try readStruct(c.pnanovdb_grid_t, source.bytes, 0);
    if (header.grid_type != c.PNANOVDB_GRID_TYPE_FLOAT) return error.UnsupportedGridType;
    return convertNumbers(allocator, source, 0, file, format);
}

/// Converts one of the numbers that each voxel of a grid has. `source` has the name for it.
fn convertNumbers(allocator: std.mem.Allocator, source: NanoGrid, index: u32, file: *picovdb.File, format: picovdb.Format) !void {
    const header = try readStruct(c.pnanovdb_grid_t, source.bytes, 0);

    // The C accessors read the grid as aligned words.
    const words = try allocator.alloc(u32, source.bytes.len / 4 + 1);
    defer allocator.free(words);
    words[words.len - 1] = 0;
    @memcpy(std.mem.sliceAsBytes(words)[0..source.bytes.len], source.bytes);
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
        .nano = std.mem.zeroes(c.pnanovdb_readaccessor_t),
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
    offset: u32,
    root: c.pnanovdb_root_handle_t,
    nano: c.pnanovdb_readaccessor_t,
    builder: picovdb.Builder,
    /// What a value of the source is divided by.
    unit: f32,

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
        const active = self.mask(picovdb.UpperMask, upper.address, c.PNANOVDB_UPPER_OFF_VALUE_MASK);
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
        const active = self.mask(picovdb.LowerMask, lower.address, c.PNANOVDB_LOWER_OFF_VALUE_MASK);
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
};

const GRID_TYPE = c.PNANOVDB_GRID_TYPE_FLOAT; // of the grids that most tests read

/// Sample data is not in the repository, so tests skip without it.
fn readTestFile(allocator: std.mem.Allocator, path: []const u8) ![]align(4) u8 {
    return readFile(std.testing.io, allocator, path) catch |err| switch (err) {
        error.FileNotFound => error.SkipZigTest,
        else => err,
    };
}

/// Adds every grid of a NanoVDB file to `file`.
fn convertNanoVDB(allocator: std.mem.Allocator, buffer: []const u8, file: *picovdb.File, format: picovdb.Format) !void {
    const grids = try listGrids(allocator, buffer);
    defer allocator.free(grids);
    for (grids) |grid| try convertGrid(allocator, grid, file, format);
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

test "a source of heights is read from the end" {
    const Case = struct { []const u8, ?HeightsArg };
    for ([_]Case{
        .{ "a.f32:20x30", .{ .path = "a.f32", .width = 20, .depth = 30 } },
        .{ "a.f32:20x30:-4,5", .{ .path = "a.f32", .width = 20, .depth = 30, .x = -4, .z = 5 } },
        .{ "C:\\my,x:maps\\a:20x30:0,-1:3", .{ .path = "C:\\my,x:maps\\a", .width = 20, .depth = 30, .z = -1, .level = 3 } },
        .{ "a.f32", null },
        .{ "a.f32:20", null },
        .{ ":20x30", null },
        .{ "a.f32:20x30:3", null }, // a level without a place
        .{ "a.f32:20x-3", null },
        .{ "a.f32:20x30:1,2:-1", null },
        .{ "a.f32:20x30:1,2,3", null },
    }) |case| {
        const parsed = HeightsArg.parse(case[0]);
        if (case[1]) |expected| {
            try std.testing.expectEqualStrings(expected.path, parsed.?.path);
            var same = parsed.?;
            same.path = expected.path;
            try std.testing.expectEqual(expected, same);
        } else try std.testing.expectEqual(null, parsed);
    }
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
        try convertNamed(allocator, findGrid(grids, name).?, &file, .u8);
        try std.testing.expectEqual(count, file.names.items.len);
        try std.testing.expectEqualStrings(name, file.names.items[count - 1]);
    }
    try std.testing.expectError(error.UnsupportedGridType, convertNamed(allocator, findGrid(grids, "second").?, &file, .u8));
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
    const Put = struct {
        fn put(to: []u8, at: usize, value: anytype) void {
            @memcpy(to[at..][0..@sizeOf(@TypeOf(value))], std.mem.asBytes(&value));
        }
    };
    var grid = std.mem.zeroes(c.pnanovdb_grid_t);
    grid.magic = c.PNANOVDB_MAGIC_GRID;
    grid.grid_size = bytes.len;
    grid.flags = c.PNANOVDB_GRID_FLAGS_HAS_MIN_MAX;
    grid.grid_type = TYPE;
    @memcpy(std.mem.asBytes(&grid.grid_name)[0..2], "Cd");
    Put.put(bytes, 0, grid);
    var tree = std.mem.zeroes(c.pnanovdb_tree_t);
    tree.node_offset_root = @sizeOf(c.pnanovdb_tree_t);
    Put.put(bytes, @sizeOf(c.pnanovdb_grid_t), tree);

    Put.put(bytes, root + c.PNANOVDB_ROOT_OFF_BBOX_MAX, [3]i32{ 7, 7, 255 });
    Put.put(bytes, root + c.PNANOVDB_ROOT_OFF_TABLE_SIZE, @as(u32, 1));
    Put.put(bytes, root + sizes.root_off_max, longest);
    Put.put(bytes, root + sizes.root_size + c.PNANOVDB_ROOT_TILE_OFF_CHILD, @as(i64, upper - root));
    // The tables of the nodes start with how far away the child is, and then have a color.
    Put.put(bytes, upper + c.PNANOVDB_UPPER_OFF_CHILD_MASK, @as(u32, 1));
    Put.put(bytes, upper + c.PNANOVDB_UPPER_OFF_VALUE_MASK, @as(u32, 2));
    Put.put(bytes, upper + sizes.upper_off_table, @as(i64, lower - upper));
    Put.put(bytes, upper + sizes.upper_off_table + sizes.table_stride, tiles[0]);
    Put.put(bytes, lower + c.PNANOVDB_LOWER_OFF_CHILD_MASK, @as(u32, 1));
    Put.put(bytes, lower + c.PNANOVDB_LOWER_OFF_VALUE_MASK, @as(u32, 2));
    Put.put(bytes, lower + sizes.lower_off_table, @as(i64, leaf_at - lower));
    Put.put(bytes, lower + sizes.lower_off_table + sizes.table_stride, tiles[1]);
    Put.put(bytes, upper + sizes.upper_off_table + 3 * sizes.table_stride, leaf[511]);
    Put.put(bytes, lower + sizes.lower_off_table + 2 * sizes.table_stride, leaf[511]);
    @memset(bytes[leaf_at + c.PNANOVDB_LEAF_OFF_VALUE_MASK ..][0..64], 0xff);
    bytes[leaf_at + c.PNANOVDB_LEAF_OFF_VALUE_MASK + 63] = 0x7f;
    Put.put(bytes, leaf_at + sizes.leaf_off_table, leaf.*);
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
        try convertNamed(allocator, grids[0], &file, format);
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
    try convertNamed(allocator, empty[0], &file, .u8);
    try std.testing.expect(file.grids.items[0].value_scale * 255 < 1e-5);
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
