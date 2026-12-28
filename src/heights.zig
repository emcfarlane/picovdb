//! Makes a grid of heights, with all of its levels, from rectangles of heights,
//! and reads one for programs that need more than its picture.
//!
//! Column i of a level is column 2i of the finer one. No level is made from
//! another one: each column asks the rectangles itself, the finest first. So
//! tiles are made side by side, and nothing is rounded twice.

const std = @import("std");
const testing = std.testing;
const Allocator = std.mem.Allocator;
const picovdb = @import("picovdb.zig");
const files = @import("file.zig");
const SurfaceLeaf = @import("model.zig").SurfaceLeaf;
const jobs_file = @import("jobs.zig");
const Jobs = jobs_file.Jobs;
const Tile = picovdb.Tile;
const Tiles = picovdb.Tiles;

/// A rectangle of heights, row by row from north to south, x first. NaN where
/// there is none.
pub const Source = struct {
    /// width * depth of them, in world units.
    heights: []const f32,
    width: u32,
    depth: u32,
    /// Its first column, counted in columns of its level.
    x: i32 = 0,
    z: i32 = 0,
    /// Its columns are 2^level voxels apart.
    level: u32 = 0,
};

pub const Options = struct {
    /// World units between two columns of the full resolution.
    voxel_size: f32,
    /// Of a stored height, in voxels: a power of two that is at most 1, or 0 for
    /// the finest that fits.
    step: f32 = 0,
    /// The range to store, in world units, or null for that of the heights.
    /// Files that lie next to each other need the same one.
    low: ?f32 = null,
    high: ?f32 = null,
    /// The bottom of the ground, in world units, or null for a voxel below the
    /// lowest height.
    floor: ?f32 = null,
};

pub const Error = picovdb.Builder.Error || error{
    /// The coarsest level has a column without a height.
    NoHeight,
    /// A height is infinite or out of the range, or the options or the sizes
    /// don't fit.
    BadHeights,
};

/// The finest step that is chosen without being asked for.
const FINEST_STEP = 1.0 / 128.0;
/// The largest stored height.
const LARGEST = std.math.maxInt(u16);
/// The coarsest level that a file can have.
const COARSEST = 30;

/// Adds a grid of heights and its levels to a file, which has to be empty. A tile
/// is in a level if all of its columns have a height there. If not, it is read
/// from the next level, so one column without a height makes its tile coarser.
/// With error.NoHeight, `missing` gets the first column without one, in columns
/// of the full resolution. After an error the file is empty again.
pub fn heightsToGrid(gpa: Allocator, jobs: Jobs, file: *picovdb.File, name: []const u8, sources: []const Source, options: Options, missing: ?*[2]i32) Error!void {
    std.debug.assert(file.grids.items.len == 0 and options.voxel_size > 0);
    const before = file.*; // for the sizes of its arrays
    errdefer file.takeBack(gpa, &before);
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const own = try arena.dupe(Source, sources);
    std.sort.insertion(Source, own, {}, isFiner); // keeps the order of those of one level
    var ground = try Ground.init(own, options.voxel_size);
    const range = try rangeOf(arena, jobs, own) orelse {
        if (missing) |to| to.* = .{ @intCast(ground.first[0]), @intCast(ground.first[1]) };
        return error.NoHeight;
    };

    // The heights, in voxels from here on.
    const lowest = range.low / ground.voxel_size;
    const highest = range.high / ground.voxel_size;
    const low = if (options.low) |v| v / ground.voxel_size else lowest;
    const high = if (options.high) |v| v / ground.voxel_size else highest;
    const bottom = if (options.floor) |v| v / ground.voxel_size else @floor(lowest) - 1;
    if (!(low <= lowest and highest <= high and bottom <= lowest)) return error.BadHeights; // also if one is a NaN
    for ([_]f64{ low, high, bottom }) |v| if (@abs(v) > Tiles.FURTHEST - 1) return error.BadHeights;
    ground.low = @floor(low);
    ground.step = try stepOf(ground.low, high, options.step);
    const floor: i32 = @intFromFloat(@floor(bottom));
    const top = @max(@as(i32, @intFromFloat(@ceil(highest))) - 1, floor);

    const values: picovdb.Values = .init(.height, .u16, @floatCast(ground.low), @floatCast(ground.low + LARGEST * ground.step), 0, 0);
    while (true) {
        const level: u5 = @intCast(file.grids.items.len);
        const min = [3]i32{ @intCast(ground.first[0] >> level), floor, @intCast(ground.first[1] >> level) };
        const max = [3]i32{ @intCast(ground.last[0] - 1 >> level), top, @intCast(ground.last[1] - 1 >> level) };
        if (Tiles.of(min, max) == null) return error.BadHeights;
        _ = try file.addHeights(gpa, values, min, max);
        if (level > 0) file.grids.items[level - 1].coarser = level;
        if (level >= own[own.len - 1].level and max[0] - min[0] < 128 and max[2] - min[2] < 128) break;
    }

    var pages: u32 = 0;
    for (file.grids.items, 0..) |*grid, i| {
        const level: Level = .init(&ground, file, grid, i);
        jobs.each(level.table.len, 1, Find{ .level = level });
        for (level.table, 0..) |*tile, t| {
            if (tile.page != picovdb.NONE) {
                tile.page = pages;
                pages += 1; // at most 2^23 in all levels
            } else if (grid.coarser == picovdb.NONE) {
                if (missing) |to| to.* = level.missingIn(t).?;
                return error.NoHeight;
            }
        }
    }
    try file.heights.ensureTotalCapacityPrecise(gpa, @as(usize, pages) * picovdb.PAGE);
    file.heights.items.len = @as(usize, pages) * picovdb.PAGE;
    for (file.grids.items, 0..) |*grid, i| {
        const level: Level = .init(&ground, file, grid, i);
        jobs.each(level.table.len, 1, Make{ .level = level, .file = file });
    }

    try file.names.ensureUnusedCapacity(gpa, 1);
    file.names.appendAssumeCapacity(try gpa.dupe(u8, name));
}

fn isFiner(_: void, a: Source, b: Source) bool {
    return a.level < b.level;
}

/// The step of the stored heights: the one that is wanted, or for 0 the finest
/// with which the high end can be stored. The largest height has to be exact as
/// an f32, as a file has it instead of the step.
fn stepOf(low: f64, high: f64, wanted: f32) error{BadHeights}!f64 {
    if (wanted != 0 and !(wanted > 0 and wanted <= 1 and std.math.frexp(wanted).significand == 0.5)) return error.BadHeights;
    var step: f64 = if (wanted != 0) wanted else FINEST_STEP;
    while (step <= 1) : (step *= 2) {
        const largest = low + LARGEST * step;
        if (high <= largest and isExact(low) and isExact(largest)) return step;
        if (wanted != 0) break;
    }
    return error.BadHeights;
}

fn isExact(value: f64) bool {
    return @as(f32, @floatCast(value)) == value;
}

const Range = struct { low: f64, high: f64 };

/// The lowest and the highest height of all sources, or null if they have none.
fn rangeOf(arena: Allocator, jobs: Jobs, sources: []const Source) Error!?Range {
    const N = 16;
    const Many = @Vector(N, f32);
    const infinity = std.math.inf(f32);
    const Lane = struct { low: Many = @splat(infinity), high: Many = @splat(-infinity) };
    const Look = struct {
        source: *const Source,
        lanes: []Lane,

        /// Looks at some rows. A NaN is never less or greater.
        pub fn run(self: @This(), lane: usize, first: usize, end: usize) void {
            const own = &self.lanes[lane];
            const width: usize = self.source.width;
            var rest = self.source.heights[first * width .. end * width];
            while (rest.len > 0) {
                const n = @min(rest.len, N);
                var some: [N]f32 = @splat(rest[0]);
                @memcpy(some[0..n], rest[0..n]);
                own.low = picovdb.lesser(N, some, own.low);
                own.high = picovdb.greater(N, some, own.high);
                rest = rest[n..];
            }
        }
    };
    const lanes = try arena.alloc(Lane, jobs.count);
    @memset(lanes, .{});
    for (sources) |*source| jobs.each(source.depth, 64, Look{ .source = source, .lanes = lanes });
    var low = infinity;
    var high = -infinity;
    for (lanes) |*lane| for (@as([N]f32, lane.low), @as([N]f32, lane.high)) |a, b| {
        low = @min(low, a);
        high = @max(high, b);
    };
    if (low == infinity and high == -infinity) return null;
    if (!std.math.isFinite(low) or !std.math.isFinite(high)) return error.BadHeights;
    return .{ .low = low, .high = high };
}

/// All sources as one ground. Places are in columns of the full resolution.
const Ground = struct {
    /// The finest first.
    sources: []const Source,
    voxel_size: f64,
    /// The first and the last column along x and z.
    first: [2]i64,
    last: [2]i64,
    /// What a stored 0 stands for, and what a stored 1 adds to it, in voxels.
    low: f64 = 0,
    step: f64 = 1,

    fn init(sources: []const Source, voxel_size: f32) error{BadHeights}!Ground {
        var ground: Ground = .{ .sources = sources, .voxel_size = voxel_size, .first = @splat(Tiles.FURTHEST), .last = @splat(-Tiles.FURTHEST) };
        for (sources) |*source| {
            std.debug.assert(source.heights.len == @as(usize, source.width) * source.depth);
            if (source.width == 0 or source.depth == 0 or source.level > COARSEST) return error.BadHeights;
            const level: u5 = @intCast(source.level);
            for (&ground.first, &ground.last, [2]i32{ source.x, source.z }, [2]u32{ source.width, source.depth }) |*first, *last, start, size| {
                const from = @as(i64, start) << level;
                const to = (@as(i64, start) + size - 1) << level;
                if (from < -Tiles.FURTHEST or to > Tiles.FURTHEST) return error.BadHeights;
                first.* = @min(first.*, from);
                last.* = @max(last.*, to);
            }
        }
        for (ground.first, ground.last) |first, last| if (last <= first) return error.BadHeights; // no cell
        return ground;
    }

    /// The place of a column of a level. Columns past the ends repeat the last one.
    fn placeOf(self: *const Ground, level: u5, column: [2]i64) [2]i64 {
        return .{
            std.math.clamp(column[0] << level, self.first[0], self.last[0]),
            std.math.clamp(column[1] << level, self.first[1], self.last[1]),
        };
    }

    /// The stored height of a column of a level, or null if no source that is as
    /// fine as the level has one there.
    fn heightAt(self: *const Ground, level: u5, column: [2]i64) ?u16 {
        const place = self.placeOf(level, column);
        for (self.sources) |*source| {
            if (source.level > level) return null;
            const own: u5 = @intCast(source.level);
            if ((place[0] | place[1]) & ((@as(i64, 1) << own) - 1) != 0) continue; // between its columns
            const x = (place[0] >> own) - source.x;
            const z = (place[1] >> own) - source.z;
            if (x < 0 or z < 0 or x >= source.width or z >= source.depth) continue;
            const height: f64 = source.heights[@as(usize, @intCast(z)) * source.width + @as(usize, @intCast(x))];
            if (std.math.isNan(height)) continue;
            return @intFromFloat(@floor((height / self.voxel_size - self.low) / self.step + 0.5));
        }
        return null;
    }
};

/// A level of the grid, with its table.
const Level = struct {
    ground: *const Ground,
    index: u5,
    tiles: Tiles,
    table: []Tile,

    fn init(ground: *const Ground, file: *const picovdb.File, grid: *const picovdb.Grid, index: usize) Level {
        return .{ .ground = ground, .index = @intCast(index), .tiles = Tiles.of(grid.bounds_min, grid.bounds_max).?, .table = file.tableOf(grid) };
    }

    /// The first of the columns 0 to 128 of a tile without a height, as a place.
    fn missingIn(self: *const Level, tile: usize) ?[2]i32 {
        const cell = self.tiles.cellOf(tile);
        for (0..129) |z| for (0..129) |x| {
            const column = [2]i64{ cell[0] + @as(i64, @intCast(x)), cell[1] + @as(i64, @intCast(z)) };
            if (self.ground.heightAt(self.index, column) != null) continue;
            const place = self.ground.placeOf(self.index, column);
            return .{ @intCast(place[0]), @intCast(place[1]) };
        };
        return null;
    }
};

/// Finds the tiles that a level has. They get a page that isn't NONE, but not yet their own.
const Find = struct {
    level: Level,

    pub fn run(self: Find, _: usize, first: usize, end: usize) void {
        for (self.level.table[first..end], first..) |*tile, i| tile.page = if (self.level.missingIn(i) == null) 0 else picovdb.NONE;
    }
};

/// Fills the pages of a level.
const Make = struct {
    level: Level,
    file: *const picovdb.File,

    pub fn run(self: Make, _: usize, first: usize, end: usize) void {
        const level = &self.level;
        for (level.table[first..end], first..) |*tile, i| {
            if (tile.page == picovdb.NONE) continue;
            const page = self.file.pageOf(tile.page);
            const cell = level.tiles.cellOf(i);
            for (page, 0..) |*height, n| {
                const x = @as(i64, @intCast(n % picovdb.PAGE_COLUMNS)) - 1;
                const z = @as(i64, @intCast(n / picovdb.PAGE_COLUMNS)) - 1;
                // Around the tile, a column without a height repeats the one next to it.
                height.* = level.ground.heightAt(level.index, .{ cell[0] + x, cell[1] + z }) orelse
                    level.ground.heightAt(level.index, .{ cell[0] + std.math.clamp(x, 0, 128), cell[1] + std.math.clamp(z, 0, 128) }).?;
            }
            tile.lowest, tile.highest = picovdb.rangeOf(page);
        }
    }
};

/// How many cells of the full resolution there are. Those of a tile that is only
/// in a coarser level don't count.
pub fn countCells(file: *const picovdb.File) u64 {
    const grid = &file.grids.items[0];
    const tiles = Tiles.of(grid.bounds_min, grid.bounds_max).?;
    var count: u64 = 0;
    for (file.tableOf(grid), 0..) |*tile, i| {
        if (tile.page == picovdb.NONE) continue;
        const cell = tiles.cellOf(i);
        var cells: u64 = 1;
        for (cell, [2]i32{ grid.bounds_min[0], grid.bounds_min[2] }, [2]i32{ grid.bounds_max[0], grid.bounds_max[2] }) |at, min, max| cells *= @intCast(@min(at + 127, max) - @max(at, min) + 1);
        count += cells;
    }
    return count;
}

/// The heights of a file, to read. Positions and heights are in voxels of the full
/// resolution. Threads can use it at the same time.
pub const Heights = struct {
    file: picovdb.File,
    /// Where each page is.
    places: []const Place,

    const Place = struct { level: u32, tile: u32 };

    /// A level, and the range of its heights.
    pub const Info = extern struct { width: u32, depth: u32, first: [2]i32, spacing: f32, lowest: f32, highest: f32, floor: f32 };

    /// The ground at a point: its height, and how much it grows there per voxel
    /// along x and z.
    pub const Point = struct { height: f32, slopes: [2]f32 };

    /// Reads a file, which has to be one of heights.
    pub fn open(gpa: Allocator, bytes: []const u8) files.DecodeError!Heights {
        var file = try files.decode(gpa, bytes);
        errdefer file.deinit(gpa);
        const grids = file.grids.items;
        if (grids.len == 0 or grids[0].kind != @backingInt(picovdb.Kind.height)) return error.UnsupportedGrid;
        const places = try gpa.alloc(Place, file.heights.items.len / picovdb.PAGE);
        for (grids, 0..) |*grid, level| for (file.tableOf(grid), 0..) |*tile, i| {
            if (tile.page != picovdb.NONE) places[tile.page] = .{ .level = @intCast(level), .tile = @intCast(i) };
        };
        return .{ .file = file, .places = places };
    }

    pub fn deinit(self: *Heights, gpa: Allocator) void {
        gpa.free(self.places);
        self.file.deinit(gpa);
    }

    /// The ground at a point, from the finest level that has it, or null outside.
    pub fn at(self: *const Heights, x: f32, z: f32) error{BadPoint}!?Point {
        if (!std.math.isFinite(x) or !std.math.isFinite(z)) return error.BadPoint;
        const grid = &self.file.grids.items[0];
        for ([2]f64{ x, z }, [2]i32{ grid.bounds_min[0], grid.bounds_min[2] }, [2]i32{ grid.bounds_max[0], grid.bounds_max[2] }) |v, min, max| {
            if (v < @as(f64, @floatFromInt(min)) or v > @as(f64, @floatFromInt(max)) + 1) return null;
        }
        return self.look(0, .{ x, z });
    }

    /// The ground at a point of a level, which counts in columns of that level.
    fn look(self: *const Heights, first: usize, point: [2]f64) Point {
        var at_level = point;
        for (self.file.grids.items[first..], first..) |*grid, level| {
            const tiles = Tiles.of(grid.bounds_min, grid.bounds_max).?;
            // The last column has no cell of its own.
            const cell = [2]i32{
                @min(@as(i32, @intFromFloat(@floor(at_level[0]))), grid.bounds_max[0]),
                @min(@as(i32, @intFromFloat(@floor(at_level[1]))), grid.bounds_max[2]),
            };
            const tile = &self.file.tableOf(grid)[tiles.find(cell[0], cell[1]).?];
            if (tile.page == picovdb.NONE) {
                for (&at_level) |*v| v.* /= 2;
                continue;
            }
            const corner = (@as(usize, @intCast(cell[1] & 127)) + 1) * picovdb.PAGE_COLUMNS + @as(usize, @intCast(cell[0] & 127)) + 1;
            const page = self.file.pageOf(tile.page);
            var h: [4]f64 = undefined;
            for (&h, [4]usize{ 0, 1, picovdb.PAGE_COLUMNS, picovdb.PAGE_COLUMNS + 1 }) |*height, next| height.* = @floatFromInt(page[corner + next]);
            const u = at_level[0] - @as(f64, @floatFromInt(cell[0]));
            const v = at_level[1] - @as(f64, @floatFromInt(cell[1]));
            const twist = h[3] - h[2] - h[1] + h[0];
            const per_voxel = grid.value_scale / @as(f64, @floatFromInt(@as(u32, 1) << @intCast(level)));
            return .{
                .height = heightOf(grid, h[0] + u * (h[1] - h[0]) + v * (h[2] - h[0]) + u * v * twist),
                .slopes = .{ @floatCast((h[1] - h[0] + v * twist) * per_voxel), @floatCast((h[2] - h[0] + u * twist) * per_voxel) },
            };
        }
        unreachable; // the coarsest level has all tiles
    }

    /// What a stored height stands for, which can be between two of them.
    fn heightOf(grid: *const picovdb.Grid, stored: f64) f32 {
        return @floatCast(grid.value_min + stored * grid.value_scale);
    }

    pub fn info(self: *const Heights, level: u32) error{BadLevel}!Info {
        const grids = self.file.grids.items;
        if (level >= grids.len) return error.BadLevel;
        const grid = &grids[level];
        // Where the level has no tile, its heights are those of the next one that has.
        var lowest: u16 = LARGEST;
        var highest: u16 = 0;
        for (grids[level..]) |*coarser| for (self.file.tableOf(coarser)) |*tile| if (tile.page != picovdb.NONE) {
            lowest = @min(lowest, tile.lowest);
            highest = @max(highest, tile.highest);
        };
        return .{
            .width = @intCast(grid.bounds_max[0] - grid.bounds_min[0] + 2),
            .depth = @intCast(grid.bounds_max[2] - grid.bounds_min[2] + 2),
            .first = .{ grid.bounds_min[0], grid.bounds_min[2] },
            .spacing = @floatFromInt(@as(u32, 1) << @intCast(level)),
            .lowest = heightOf(grid, @floatFromInt(lowest)),
            .highest = heightOf(grid, @floatFromInt(highest)),
            .floor = @floatFromInt(grid.bounds_min[1]),
        };
    }

    /// Fills the heights of all columns of a level, row by row, x first. Where it has
    /// no tile, they are from between the columns of the next level that has.
    pub fn rows(self: *const Heights, level: u32, out: [*]f32) error{BadLevel}!void {
        const width = (try self.info(level)).width;
        const grid = &self.file.grids.items[level];
        const tiles = Tiles.of(grid.bounds_min, grid.bounds_max).?;
        for (self.file.tableOf(grid), 0..) |*tile, i| {
            // The columns of the tile in the bounds. The last tiles also have the last columns.
            var first = tiles.cellOf(i);
            var end = first;
            const start = first;
            for (&first, &end, [2]i32{ grid.bounds_min[0], grid.bounds_min[2] }, [2]i32{ grid.bounds_max[0], grid.bounds_max[2] }) |*from, *to, min, max| {
                to.* = if (from.* + 127 >= max) max + 2 else from.* + 128;
                from.* = @max(from.*, min);
            }
            var z = first[1];
            while (z < end[1]) : (z += 1) {
                const row = out[@as(usize, @intCast(z - grid.bounds_min[2])) * width + @as(usize, @intCast(first[0] - grid.bounds_min[0])) ..][0..@intCast(end[0] - first[0])];
                if (tile.page != picovdb.NONE) {
                    const stored = self.file.pageOf(tile.page)[@as(usize, @intCast(z - start[1] + 1)) * picovdb.PAGE_COLUMNS + @as(usize, @intCast(first[0] - start[0] + 1)) ..];
                    for (row, stored[0..row.len]) |*height, one| height.* = heightOf(grid, @floatFromInt(one));
                } else for (row, 0..) |*height, n| {
                    const x = @as(f64, @floatFromInt(first[0])) + @as(f64, @floatFromInt(n));
                    height.* = self.look(level + 1, .{ x / 2, @as(f64, @floatFromInt(z)) / 2 }).height;
                }
            }
        }
    }

    /// The boxes of the blocks of 8 x 8 cells of a page, without those outside of the
    /// ground. The index is page * 256 + z * 16 + x of the block. A box at a side of the
    /// ground goes down to the floor, for the rays that come in there.
    pub fn boxes(self: *const Heights, page: u32, out: *[256]SurfaceLeaf) error{BadPage}!usize {
        if (page >= self.places.len) return error.BadPage;
        const place = self.places[page];
        const ground = &self.file.grids.items[0];
        const grid = &self.file.grids.items[place.level];
        const cell = Tiles.of(grid.bounds_min, grid.bounds_max).?.cellOf(place.tile);
        const stored = self.file.pageOf(page);
        var count: usize = 0;
        for (0..256) |i| {
            const block = [2]usize{ i % 16, i / 16 };
            var low: [2]i64 = undefined;
            var high: [2]i64 = undefined;
            var is_side = false;
            for (&low, &high, cell, block, [2]i64{ ground.bounds_min[0], ground.bounds_min[2] }, [2]i64{ ground.bounds_max[0], ground.bounds_max[2] }) |*from, *to, first, b, min, max| {
                const start = first + @as(i64, @intCast(b * 8));
                from.* = @max(start << @intCast(place.level), min);
                to.* = @min((start + 8) << @intCast(place.level), max + 1);
                is_side = is_side or from.* == min or to.* == max + 1;
            }
            if (low[0] >= high[0] or low[1] >= high[1]) continue;
            var lowest: u16 = LARGEST;
            var highest: u16 = 0;
            for (0..9) |row| for (stored[(block[1] * 8 + row + 1) * picovdb.PAGE_COLUMNS + block[0] * 8 + 1 ..][0..9]) |height| {
                lowest = @min(lowest, height);
                highest = @max(highest, height);
            };
            out[count] = .{
                .min = .{ @floatFromInt(low[0]), if (is_side) @floatFromInt(ground.bounds_min[1]) else heightOf(grid, @floatFromInt(lowest)), @floatFromInt(low[1]) },
                .max = .{ @floatFromInt(high[0]), heightOf(grid, @floatFromInt(highest)), @floatFromInt(high[1]) },
                .index = page * 256 + @as(u32, @intCast(i)),
            };
            count += 1;
        }
        return count;
    }
};

/// Hills with some noise, up to 21 voxels up and down. The same place has the same
/// height in any rectangle.
fn hillAt(x: i64, z: i64) f32 {
    const fx: f32 = @floatFromInt(x);
    const fz: f32 = @floatFromInt(z);
    const noise: u32 = @truncate(std.hash.int(@as(u64, @bitCast(x *% 1_000_003 +% z))));
    return 20 * @sin(fx * 0.05) * @cos(fz * 0.031) + @as(f32, @floatFromInt(noise & 1023)) / 1024;
}

/// A source of hills. `hole` says which places, in columns of level 0, have no height.
fn hills(gpa: Allocator, x: i32, z: i32, width: u32, depth: u32, level: u5, hole: ?*const fn (x: i64, z: i64) bool) !Source {
    const heights = try gpa.alloc(f32, width * depth);
    for (heights, 0..) |*height, i| {
        const px = (@as(i64, x) + @as(i64, @intCast(i % width))) << level;
        const pz = (@as(i64, z) + @as(i64, @intCast(i / width))) << level;
        height.* = if (hole != null and hole.?(px, pz)) std.math.nan(f32) else hillAt(px, pz);
    }
    return .{ .heights = heights, .width = width, .depth = depth, .x = x, .z = z, .level = level };
}

/// The stored height of a column of a level, or null if the level doesn't have its tile.
fn storedAt(file: *const picovdb.File, level: usize, x: i32, z: i32) ?u16 {
    const grid = &file.grids.items[level];
    const tiles = Tiles.of(grid.bounds_min, grid.bounds_max).?;
    // The last column belongs to the tile before it.
    const cell = [2]i32{ @min(x, grid.bounds_max[0]), @min(z, grid.bounds_max[2]) };
    const tile = file.tableOf(grid)[tiles.find(cell[0], cell[1]).?];
    if (tile.page == picovdb.NONE) return null;
    const local = [2]usize{ @intCast(x - (cell[0] & ~@as(i32, 127)) + 1), @intCast(z - (cell[1] & ~@as(i32, 127)) + 1) };
    return file.pageOf(tile.page)[local[1] * picovdb.PAGE_COLUMNS + local[0]];
}

/// Checks a grid of hills against the hills themselves, and that it reads back the same.
fn checkHills(file: *const picovdb.File) !void {
    const gpa = testing.allocator;
    const first = &file.grids.items[0];
    for (file.grids.items, 0..) |*grid, level| {
        const by: u5 = @intCast(level);
        try testing.expectEqual(if (level + 1 < file.grids.items.len) level + 1 else picovdb.NONE, grid.coarser);
        var x = grid.bounds_min[0];
        while (x <= grid.bounds_max[0] + 1) : (x += 1) {
            var z = grid.bounds_min[2];
            while (z <= grid.bounds_max[2] + 1) : (z += 1) {
                const stored = storedAt(file, level, x, z) orelse continue;
                const place = [2]i32{ std.math.clamp(x << by, first.bounds_min[0], first.bounds_max[0] + 1), std.math.clamp(z << by, first.bounds_min[2], first.bounds_max[2] + 1) };
                try testing.expectApproxEqAbs(hillAt(place[0], place[1]), grid.value_min + @as(f32, @floatFromInt(stored)) * grid.value_scale, grid.value_scale / 2);
                if (level == 0) continue;
                const finer = [2]i32{ std.math.clamp(x * 2, file.grids.items[level - 1].bounds_min[0], file.grids.items[level - 1].bounds_max[0] + 1), std.math.clamp(z * 2, file.grids.items[level - 1].bounds_min[2], file.grids.items[level - 1].bounds_max[2] + 1) };
                if (storedAt(file, level - 1, finer[0], finer[1])) |same| try testing.expectEqual(same, stored);
            }
        }
        // Tiles that touch have the same heights around their common side.
        const tiles = Tiles.of(grid.bounds_min, grid.bounds_max).?;
        const table = file.tableOf(grid);
        for (table, 0..) |*tile, i| {
            if (tile.page == picovdb.NONE or i % tiles.width + 1 == tiles.width or table[i + 1].page == picovdb.NONE) continue;
            const a = file.pageOf(tile.page);
            const b = file.pageOf(table[i + 1].page);
            for (1..picovdb.PAGE_COLUMNS - 1) |row| try testing.expectEqualSlices(u16, a[row * picovdb.PAGE_COLUMNS + 128 ..][0..3], b[row * picovdb.PAGE_COLUMNS ..][0..3]);
        }
    }
    for ([_]files.Compression{ .none, .gzip }) |compression| {
        const bytes = try files.encode(gpa, .{}, file, compression);
        defer gpa.free(bytes);
        var back = try files.decode(gpa, bytes);
        defer back.deinit(gpa);
        try files.expectSameFile(file, &back);
        const again = try files.encode(gpa, .{}, &back, compression);
        defer gpa.free(again);
        try testing.expectEqualSlices(u8, bytes, again);
    }
}

test "heights read back, in every level" {
    const gpa = testing.allocator;
    const Case = struct { x: i32 = 0, z: i32 = 0, width: u32, depth: u32, levels: usize };
    for ([_]Case{
        .{ .width = 129, .depth = 129, .levels = 1 },
        .{ .width = 130, .depth = 129, .levels = 2 },
        .{ .width = 2, .depth = 2, .levels = 1 },
        .{ .width = 2, .depth = 300, .levels = 3 },
        .{ .x = -31, .z = 5, .width = 400, .depth = 170, .levels = 3 },
        .{ .x = -257, .z = -4099, .width = 260, .depth = 200, .levels = 3 }, // in four upper nodes
        .{ .x = 127, .z = -1, .width = 2, .depth = 3, .levels = 1 },
    }) |case| {
        const source = try hills(gpa, case.x, case.z, case.width, case.depth, 0, null);
        defer gpa.free(source.heights);
        var file: picovdb.File = .{};
        defer file.deinit(gpa);
        try heightsToGrid(gpa, .{}, &file, "ground", &.{source}, .{ .voxel_size = 1 }, null);
        const grid = &file.grids.items[0];
        try testing.expectEqual(case.levels, file.grids.items.len);
        try testing.expectEqual([2]i32{ case.x, case.z }, [2]i32{ grid.bounds_min[0], grid.bounds_min[2] });
        try testing.expectEqual([2]i32{ case.x + @as(i32, @intCast(case.width)) - 2, case.z + @as(i32, @intCast(case.depth)) - 2 }, [2]i32{ grid.bounds_max[0], grid.bounds_max[2] });
        try testing.expectEqual(@as(u64, case.width - 1) * (case.depth - 1), countCells(&file));
        try checkHills(&file);

        // The box is the ground from a voxel below it to its highest place.
        var low = std.math.inf(f32);
        var high = -std.math.inf(f32);
        for (source.heights) |height| {
            low = @min(low, height);
            high = @max(high, height);
        }
        try testing.expectEqual(@floor(low) - 1, @as(f32, @floatFromInt(grid.bounds_min[1])));
        try testing.expectEqual(@ceil(high) - 1, @as(f32, @floatFromInt(grid.bounds_max[1])));
        try testing.expectEqual(@floor(low), grid.value_min);

        // Threads don't change a byte.
        var other: picovdb.File = .{};
        defer other.deinit(gpa);
        try heightsToGrid(gpa, jobs_file.threads(4), &other, "ground", &.{source}, .{ .voxel_size = 1 }, null);
        try testing.expectEqualSlices(u8, file.values.items, other.values.items);
        try testing.expectEqualSlices(u16, file.heights.items, other.heights.items);
    }
}

fn isFar(x: i64, z: i64) bool {
    return x * x + z * z > 500 * 500;
}

fn isMiddle(x: i64, z: i64) bool {
    return x == 256 and z == 256;
}

fn isOdd(x: i64, z: i64) bool {
    return x == 201 and z == 7;
}

test "tiles that the fine source doesn't cover are only in coarser levels" {
    const gpa = testing.allocator;
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    // 1 around the middle, 4 further out, and 8 everywhere. They are given in any order.
    const sources = [_]Source{
        try hills(arena, -120, -100, 241, 201, 3, null),
        try hills(arena, -500, -500, 1001, 1001, 0, isFar),
        try hills(arena, -160, -160, 321, 321, 2, null),
    };
    var file: picovdb.File = .{};
    defer file.deinit(gpa);
    try heightsToGrid(gpa, jobs_file.threads(3), &file, "map", &sources, .{ .voxel_size = 1 }, null);
    try testing.expectEqual([3]i32{ -960, file.grids.items[0].bounds_min[1], -800 }, file.grids.items[0].bounds_min);
    try testing.expectEqual([3]i32{ 959, file.grids.items[0].bounds_max[1], 799 }, file.grids.items[0].bounds_max);
    try testing.expectEqual(5, file.grids.items.len); // 120 cells across in the last one

    // A level has a tile if and only if each of its columns is on a source that is as fine.
    var found: [5]usize = @splat(0);
    for (file.grids.items, 0..) |*grid, level| {
        const by: u5 = @intCast(level);
        const tiles = Tiles.of(grid.bounds_min, grid.bounds_max).?;
        for (file.tableOf(grid), 0..) |*tile, i| {
            const cell = tiles.cellOf(i);
            var is_whole = true;
            for (0..129) |z| for (0..129) |x| {
                const px = std.math.clamp((@as(i64, cell[0]) + @as(i64, @intCast(x))) << by, -960, 960);
                const pz = std.math.clamp((@as(i64, cell[1]) + @as(i64, @intCast(z))) << by, -800, 800);
                const is_fine = !isFar(px, pz);
                const is_middling = level >= 2 and @abs(px) <= 640 and @abs(pz) <= 640;
                is_whole = is_whole and (is_fine or is_middling or level >= 3);
            };
            try testing.expectEqual(is_whole, tile.page != picovdb.NONE);
            found[level] += @intFromBool(is_whole);
        }
    }
    try testing.expect(found[0] > 4 and found[0] < 14 * 14);
    try testing.expectEqual([2]usize{ 4, 4 }, found[1..3].*); // around the middle
    try testing.expectEqual([2]usize{ 4, 4 }, found[3..5].*); // all of them
    try checkHills(&file);
}

test "a column without a height makes its tile coarser, or is an error" {
    const gpa = testing.allocator;
    const odd = try hills(gpa, 0, 0, 400, 300, 0, isOdd);
    defer gpa.free(odd.heights);
    var file: picovdb.File = .{};
    defer file.deinit(gpa);
    var missing: [2]i32 = .{ -1, -1 };
    try heightsToGrid(gpa, .{}, &file, "a", &.{odd}, .{ .voxel_size = 1 }, &missing);
    var pages: usize = 0;
    for (file.tableOf(&file.grids.items[0])) |*tile| pages += @intFromBool(tile.page != picovdb.NONE);
    try testing.expectEqual(4 * 3 - 1, pages);
    try testing.expectEqual(399 * 299 - 128 * 128, countCells(&file));
    try testing.expectEqual(.{ -1, -1 }, missing);
    try checkHills(&file);

    const middle = try hills(gpa, 0, 0, 400, 300, 0, isMiddle);
    defer gpa.free(middle.heights);
    var none: picovdb.File = .{};
    defer none.deinit(gpa);
    try testing.expectError(error.NoHeight, heightsToGrid(gpa, .{}, &none, "a", &.{middle}, .{ .voxel_size = 1 }, &missing));
    try testing.expectEqual(.{ 256, 256 }, missing);
    try testing.expectEqual(0, none.grids.items.len);
    const empty: [4]f32 = @splat(std.math.nan(f32));
    try testing.expectError(error.NoHeight, heightsToGrid(gpa, .{}, &none, "a", &.{.{ .heights = &empty, .width = 2, .depth = 2, .x = 7, .z = -3 }}, .{ .voxel_size = 1 }, &missing));
    try testing.expectEqual(.{ 7, -3 }, missing);
}

test "where sources of a level overlap, the first one that has a height counts" {
    const gpa = testing.allocator;
    const nan = std.math.nan(f32);
    var file: picovdb.File = .{};
    defer file.deinit(gpa);
    // They have the columns 0 to 2 and 1 to 3. The first one has no height at column 2.
    try heightsToGrid(gpa, .{}, &file, "a", &.{
        .{ .heights = &.{ 1, 1, nan, 1, 1, nan }, .width = 3, .depth = 2 },
        .{ .heights = &.{ 2, 3, 4, 2, 3, 4 }, .width = 3, .depth = 2, .x = 1 },
    }, .{ .voxel_size = 1, .step = 1 }, null);
    for ([_]u16{ 0, 0, 2, 3 }, 0..) |stored, x| for (0..2) |z| try testing.expectEqual(stored, storedAt(&file, 0, @intCast(x), @intCast(z)));
}

test "a coarse source has no heights between its columns, and none in finer levels" {
    const gpa = testing.allocator;
    var file: picovdb.File = .{};
    defer file.deinit(gpa);
    const coarse: Source = .{ .heights = &.{ 1, 2, 3, 4 }, .width = 2, .depth = 2, .level = 3 };
    try heightsToGrid(gpa, .{}, &file, "a", &.{coarse}, .{ .voxel_size = 1, .step = 1 }, null);
    try testing.expectEqual(4, file.grids.items.len);
    for (0..3) |level| try testing.expectEqual(null, storedAt(&file, level, 0, 0));
    for ([_]u16{ 0, 1, 2, 3 }, 0..) |stored, i| try testing.expectEqual(stored, storedAt(&file, 3, @intCast(i % 2), @intCast(i / 2)));

    // The ground ends at column 3, where the first source has no height. The other one has columns 0 and 2.
    const nan = std.math.nan(f32);
    var none: picovdb.File = .{};
    defer none.deinit(gpa);
    var missing: [2]i32 = undefined;
    try testing.expectError(error.NoHeight, heightsToGrid(gpa, .{}, &none, "a", &.{
        .{ .heights = &.{ 1, 1, 1, nan, 1, 1, 1, nan, 1, 1, 1, nan }, .width = 4, .depth = 3 },
        .{ .heights = &.{ 1, 1, 1, 1 }, .width = 2, .depth = 2, .level = 1 },
    }, .{ .voxel_size = 1 }, &missing));
    try testing.expectEqual(.{ 3, 0 }, missing);
}

test "the columns around a tile repeat its own where there is no height" {
    const gpa = testing.allocator;
    const Hole = struct {
        fn at(x: i64, z: i64) bool {
            return x > 128 and z < 200; // the tile at 0 ends right before it
        }
    };
    const fine = try hills(gpa, 0, 0, 300, 300, 0, Hole.at);
    defer gpa.free(fine.heights);
    const coarse = try hills(gpa, 0, 0, 151, 151, 1, null);
    defer gpa.free(coarse.heights);
    var file: picovdb.File = .{};
    defer file.deinit(gpa);
    try heightsToGrid(gpa, .{}, &file, "a", &.{ fine, coarse }, .{ .voxel_size = 1 }, null);
    const page = file.pageOf(file.tableOf(&file.grids.items[0])[0].page);
    for (1..picovdb.PAGE_COLUMNS - 1) |row| try testing.expectEqual(page[row * picovdb.PAGE_COLUMNS + 129], page[row * picovdb.PAGE_COLUMNS + 130]);
}

/// A single cell with two heights.
fn cellOf(file: *picovdb.File, low: f32, high: f32, options: Options) Error!void {
    return heightsToGrid(testing.allocator, .{}, file, "cell", &.{.{ .heights = &.{ low, low, low, high }, .width = 2, .depth = 2 }}, options, null);
}

test "heights at points, in rows and in boxes are those of the ground" {
    const gpa = testing.allocator;
    const Hole = struct {
        fn at(x: i64, z: i64) bool {
            return x == 131 and z == 7; // the level after the first doesn't have this column
        }
    };
    const source = try hills(gpa, -31, 5, 400, 170, 0, Hole.at);
    defer gpa.free(source.heights);
    var made: picovdb.File = .{};
    defer made.deinit(gpa);
    try heightsToGrid(gpa, .{}, &made, "ground", &.{source}, .{ .voxel_size = 1, .floor = -30 }, null);
    const bytes = try files.encode(gpa, .{}, &made, .none);
    defer gpa.free(bytes);
    var ground: Heights = try .open(gpa, bytes);
    defer ground.deinit(gpa);
    const grids = ground.file.grids.items;
    try testing.expectEqual(3, grids.len);
    const first = &grids[0];
    const step = first.value_scale;

    const own = try gpa.alloc(f32, 400 * 170);
    defer gpa.free(own);
    for (0..grids.len) |i| {
        const level: u5 = @intCast(i);
        const info = try ground.info(level);
        const rows = own[0 .. info.width * info.depth];
        try ground.rows(level, rows.ptr);
        try testing.expectEqual(@as(f32, @floatFromInt(@as(u32, 1) << level)), info.spacing);
        try testing.expectEqual(-30, info.floor);
        var range = [2]f32{ std.math.inf(f32), -std.math.inf(f32) };
        for (rows, 0..) |height, n| {
            range = .{ @min(range[0], height), @max(range[1], height) };
            const x = (info.first[0] + @as(i32, @intCast(n % info.width))) << level;
            const z = (info.first[1] + @as(i32, @intCast(n / info.width))) << level;
            const found = try ground.at(@floatFromInt(x), @floatFromInt(z)) orelse {
                // Only the outer columns of a level can be outside of the ground.
                try testing.expect(level > 0 and (x < -31 or z < 5 or x > 368 or z > 174));
                continue;
            };
            try testing.expectEqual(height, found.height);
            const is_between = level == 0 and x >= 128 and x < 256 and z < 128 and (x | z) & 1 != 0; // in the tile that isn't there
            if (!is_between) try testing.expectApproxEqAbs(hillAt(x, z), height, step / 2);
        }
        // The range is that of the rows, or of the tiles that they are from.
        try testing.expect(info.lowest <= range[0] and range[1] <= info.highest);
        try testing.expect(range[0] - info.lowest < 1.5 and info.highest - range[1] < 1.5);
    }

    // Between columns it is the patch over the four around the point.
    var prng: std.Random.DefaultPrng = .init(5);
    const random = prng.random();
    for (0..2000) |_| {
        const x = random.float(f32) * 398.9 - 31;
        const z = random.float(f32) * 168.9 + 5;
        const by: u5 = if (x >= 128 and x < 256 and z < 128) 1 else 0;
        const scale: f64 = @floatFromInt(@as(u32, 1) << by);
        const cell = [2]i64{ @intFromFloat(@floor(x / scale)), @intFromFloat(@floor(z / scale)) };
        const u = x / scale - @as(f64, @floatFromInt(cell[0]));
        const v = z / scale - @as(f64, @floatFromInt(cell[1]));
        var h: [4]f64 = undefined;
        for (&h, 0..) |*height, i| height.* = hillAt((cell[0] + @as(i64, @intCast(i & 1))) << by, (cell[1] + @as(i64, @intCast(i >> 1))) << by);
        const found = (try ground.at(x, z)).?;
        try testing.expectApproxEqAbs((h[0] * (1 - u) + h[1] * u) * (1 - v) + (h[2] * (1 - u) + h[3] * u) * v, found.height, step / 2 + 1e-5);
        try testing.expectApproxEqAbs(((h[1] - h[0]) * (1 - v) + (h[3] - h[2]) * v) / scale, found.slopes[0], step + 1e-5);
        try testing.expectApproxEqAbs(((h[2] - h[0]) * (1 - u) + (h[3] - h[1]) * u) / scale, found.slopes[1], step + 1e-5);
    }
    try testing.expect(try ground.at(-31, 5) != null and try ground.at(368, 174) != null);
    for ([_][2]f32{ .{ -31.01, 9 }, .{ 368.01, 9 }, .{ 9, 4.99 }, .{ 9, 174.01 }, .{ 1e30, 9 } }) |out| try testing.expectEqual(null, try ground.at(out[0], out[1]));
    for ([_]f32{ std.math.nan(f32), std.math.inf(f32) }) |bad| {
        try testing.expectError(error.BadPoint, ground.at(bad, 9));
        try testing.expectError(error.BadPoint, ground.at(9, bad));
    }

    // The boxes of a page fit around its columns.
    var areas: [3]f64 = @splat(0);
    for (ground.places, 0..) |place, page| {
        const level: u5 = @intCast(place.level);
        var boxes: [256]SurfaceLeaf = undefined;
        for (boxes[0..try ground.boxes(@intCast(page), &boxes)]) |box| {
            areas[level] += (box.max[0] - box.min[0]) * (box.max[2] - box.min[2]);
            const tile = Tiles.of(grids[level].bounds_min, grids[level].bounds_max).?.cellOf(place.tile);
            try testing.expectEqual(page, box.index >> 8);
            var range = [2]f32{ std.math.inf(f32), -std.math.inf(f32) };
            for (0..81) |i| {
                const x = (tile[0] + @as(i32, @intCast((box.index & 15) * 8 + i % 9))) << level;
                const z = (tile[1] + @as(i32, @intCast((box.index >> 4 & 15) * 8 + i / 9))) << level;
                const height = hillAt(std.math.clamp(x, -31, 368), std.math.clamp(z, 5, 174));
                range = .{ @min(range[0], height), @max(range[1], height) };
            }
            const is_side = box.min[0] == -31 or box.min[2] == 5 or box.max[0] == 368 or box.max[2] == 174;
            try testing.expect(box.min[0] >= -31 and box.min[2] >= 5 and box.max[0] <= 368 and box.max[2] <= 174);
            try testing.expect(box.max[0] > box.min[0] and box.max[2] > box.min[2]);
            try testing.expectApproxEqAbs(if (is_side) -30 else range[0], box.min[1], step / 2);
            try testing.expectApproxEqAbs(range[1], box.max[1], step / 2);
        }
    }
    // They cover all tiles once.
    try testing.expectEqual([3]f64{ 399 * 169 - 128 * 123, 399 * 169, 399 * 169 }, areas);

    var boxes: [256]SurfaceLeaf = undefined;
    try testing.expectError(error.BadPage, ground.boxes(@intCast(ground.places.len), &boxes));
    try testing.expectError(error.BadLevel, ground.info(3));
    try testing.expectError(error.BadLevel, ground.rows(3, own.ptr));
}

test "the range of a level counts what it has from the next one" {
    const gpa = testing.allocator;
    const heights = try gpa.alloc(f32, 300 * 200);
    defer gpa.free(heights);
    @memset(heights, 0);
    heights[7 * 300 + 131] = std.math.nan(f32); // so the first level doesn't have this tile
    heights[40 * 300 + 200] = 9;
    var made: picovdb.File = .{};
    defer made.deinit(gpa);
    try heightsToGrid(gpa, .{}, &made, "ground", &.{.{ .heights = heights, .width = 300, .depth = 200 }}, .{ .voxel_size = 1 }, null);
    const bytes = try files.encode(gpa, .{}, &made, .none);
    defer gpa.free(bytes);
    var ground: Heights = try .open(gpa, bytes);
    defer ground.deinit(gpa);
    for (0..3) |level| {
        const info = try ground.info(@intCast(level));
        try testing.expectEqual([3]f32{ 0, 9, -1 }, .{ info.lowest, info.highest, info.floor });
    }
}

test "the step is the finest that fits" {
    const gpa = testing.allocator;
    const reach = 65535.0 / 128.0; // 511.9921875
    const Case = struct { low: f32, high: f32, options: Options = .{ .voxel_size = 1 }, step: f32, stored: u16 };
    for ([_]Case{
        .{ .low = 0, .high = reach, .step = 1.0 / 128.0, .stored = 65535 },
        .{ .low = 0, .high = std.math.nextAfter(f32, reach, 1000), .step = 1.0 / 64.0, .stored = 32768 },
        .{ .low = -3, .high = reach - 3, .step = 1.0 / 128.0, .stored = 65535 },
        .{ .low = 0.4, .high = reach, .step = 1.0 / 128.0, .stored = 65535 }, // 0 stands for a whole voxel
        .{ .low = 0, .high = 65535, .step = 1, .stored = 65535 },
        .{ .low = 7, .high = 7, .step = 1.0 / 128.0, .stored = 0 },
        .{ .low = 1 << 17, .high = (1 << 17) + 1, .step = 1.0 / 64.0, .stored = 64 }, // an f32 has no more digits there
        .{ .low = 0, .high = 10, .options = .{ .voxel_size = 1, .step = 0.25 }, .step = 0.25, .stored = 40 },
        .{ .low = 0, .high = 10, .options = .{ .voxel_size = 1, .step = 1.0 / 1024.0 }, .step = 1.0 / 1024.0, .stored = 10240 },
        .{ .low = 0, .high = 10, .options = .{ .voxel_size = 1, .low = -5.5, .high = 600 }, .step = 1.0 / 64.0, .stored = 1024 },
        .{ .low = 0, .high = 10, .options = .{ .voxel_size = 2 }, .step = 1.0 / 128.0, .stored = 640 },
    }) |case| {
        var file: picovdb.File = .{};
        defer file.deinit(gpa);
        try cellOf(&file, case.low, case.high, case.options);
        const bytes = try files.encode(gpa, .{}, &file, .gzip);
        defer gpa.free(bytes);
        var back = try files.decode(gpa, bytes);
        defer back.deinit(gpa);
        const grid = &back.grids.items[0];
        try testing.expectEqual(case.step, grid.value_scale);
        try testing.expectEqual(case.stored, back.tableOf(grid)[0].highest);
        try testing.expectEqual(@floor((case.options.low orelse case.low) / case.options.voxel_size), grid.value_min);
        try testing.expectApproxEqAbs(case.high / case.options.voxel_size, grid.value_min + @as(f32, @floatFromInt(case.stored)) * grid.value_scale, case.step / 2);
        try files.expectSameFile(&file, &back);
    }
}

test "the floor is the bottom of the box" {
    const Case = struct { low: f32, high: f32, floor: ?f32, min: i32, max: i32 };
    for ([_]Case{
        .{ .low = 5, .high = 5, .floor = null, .min = 4, .max = 4 },
        .{ .low = 5.2, .high = 6.1, .floor = null, .min = 4, .max = 6 },
        .{ .low = 5.2, .high = 6.1, .floor = -2.5, .min = -3, .max = 6 },
        .{ .low = 5, .high = 5, .floor = 5, .min = 5, .max = 5 }, // the box isn't inside out
    }) |case| {
        var file: picovdb.File = .{};
        defer file.deinit(testing.allocator);
        try cellOf(&file, case.low, case.high, .{ .voxel_size = 1, .floor = case.floor });
        try testing.expectEqual([2]i32{ case.min, case.max }, [2]i32{ file.grids.items[0].bounds_min[1], file.grids.items[0].bounds_max[1] });
    }
}

test "bad heights are errors, and leave the file empty" {
    const inf = std.math.inf(f32);
    const nan = std.math.nan(f32);
    var file: picovdb.File = .{};
    defer file.deinit(testing.allocator);
    const Case = struct { low: f32 = 1, high: f32 = 2, options: Options = .{ .voxel_size = 1 } };
    for ([_]Case{
        .{ .low = -inf },
        .{ .high = inf },
        .{ .high = 65537 }, // no step fits
        .{ .low = -2e9, .high = -2e9 },
        .{ .high = 1e30, .options = .{ .voxel_size = 1e-10 } },
        .{ .options = .{ .voxel_size = 1, .low = 1.5 } },
        .{ .options = .{ .voxel_size = 1, .high = 1.5 } },
        .{ .options = .{ .voxel_size = 1, .low = nan } },
        .{ .options = .{ .voxel_size = 1, .low = -inf } },
        .{ .options = .{ .voxel_size = 1, .high = inf } },
        .{ .options = .{ .voxel_size = 1, .floor = 1.5 } },
        .{ .options = .{ .voxel_size = 1, .floor = -inf } },
        .{ .options = .{ .voxel_size = 1, .step = 0.3 } },
        .{ .options = .{ .voxel_size = 1, .step = 2 } },
        .{ .options = .{ .voxel_size = 1, .step = -0.5 } },
        .{ .options = .{ .voxel_size = 1, .step = nan } },
        .{ .high = 1000, .options = .{ .voxel_size = 1, .step = 1.0 / 128.0 } },
    }) |case| {
        try testing.expectError(error.BadHeights, cellOf(&file, case.low, case.high, case.options));
        try testing.expectEqual(0, file.grids.items.len + file.names.items.len + file.heights.items.len);
    }
    const flat: [4]f32 = @splat(1);
    const far = Tiles.FURTHEST;
    for ([_]Source{
        .{ .heights = &flat, .width = 4, .depth = 1 },
        .{ .heights = &flat, .width = 1, .depth = 4 },
        .{ .heights = &.{}, .width = 0, .depth = 4 },
        .{ .heights = &flat, .width = 2, .depth = 2, .x = far },
        .{ .heights = &flat, .width = 2, .depth = 2, .z = -far - 1 },
        .{ .heights = &flat, .width = 2, .depth = 2, .level = 30, .x = 1 },
        .{ .heights = &flat, .width = 2, .depth = 2, .level = 31 },
    }) |source| try testing.expectError(error.BadHeights, heightsToGrid(testing.allocator, .{}, &file, "a", &.{source}, .{ .voxel_size = 1 }, null));
    try testing.expectError(error.BadHeights, heightsToGrid(testing.allocator, .{}, &file, "a", &.{}, .{ .voxel_size = 1 }, null));
    // Two that are so far apart that a level would have too many tiles.
    try testing.expectError(error.BadHeights, heightsToGrid(testing.allocator, .{}, &file, "a", &.{ .{ .heights = &flat, .width = 2, .depth = 2 }, .{ .heights = &flat, .width = 2, .depth = 2, .x = 1 << 28, .z = 1 << 28 } }, .{ .voxel_size = 1 }, null));
    try testing.expectEqual(0, file.grids.items.len);
}

test "an import that runs out of memory leaves the file empty" {
    const source = try hills(testing.allocator, 0, 0, 200, 140, 0, null);
    defer testing.allocator.free(source.heights);
    try testing.checkAllAllocationFailures(testing.allocator, struct {
        fn make(gpa: Allocator, from: Source) !void {
            var file: picovdb.File = .{};
            defer file.deinit(gpa);
            heightsToGrid(gpa, .{}, &file, "a", &.{from}, .{ .voxel_size = 1 }, null) catch |err| {
                try testing.expectEqual(0, file.grids.items.len + file.names.items.len + file.values.items.len);
                return err;
            };
            const bytes = try files.encode(gpa, .{}, &file, .none);
            defer gpa.free(bytes);
            var back = try files.decode(gpa, bytes);
            back.deinit(gpa);
        }
    }.make, .{source});
}

test "voxels aren't found in heights, and levels aren't added to them" {
    const gpa = testing.allocator;
    var file: picovdb.File = .{};
    defer file.deinit(gpa);
    try cellOf(&file, 1, 2, .{ .voxel_size = 1 });
    var accessor: picovdb.Accessor = .init(&file, &file.grids.items[0]);
    try testing.expectEqual(0, accessor.get(.{ 0, 0, 0 }));
    try @import("levels.zig").addLevelsAbove(gpa, .{}, &file, 9, 0);
    try testing.expectEqual(1, file.grids.items.len);
    try testing.expectError(error.UnsupportedGrid, @import("model.zig").Model.open(gpa, &file, 0, null));
}

test "broken files of heights are errors" {
    const gpa = testing.allocator;
    const source = try hills(gpa, -31, 5, 400, 170, 0, null);
    defer gpa.free(source.heights);
    var file: picovdb.File = .{};
    defer file.deinit(gpa);
    try heightsToGrid(gpa, .{}, &file, "ground", &.{source}, .{ .voxel_size = 0.5 }, null);
    const bytes = try files.encode(gpa, .{}, &file, .none);
    defer gpa.free(bytes);

    // Each of these is written as it is.
    const grids = file.grids.items;
    const Broken = enum { bounds, height, missing, range, twice };
    for (std.enums.values(Broken)) |broken| {
        const kept = grids[1];
        const last = file.tableOf(&grids[2]);
        const tile = last[0];
        defer {
            grids[1] = kept;
            last[0] = tile;
        }
        switch (broken) {
            .bounds => grids[1].bounds_max[0] -= 1,
            .height => grids[1].bounds_max[1] += 1,
            .missing => last[0].page = picovdb.NONE,
            .range => last[0].highest -= 1,
            .twice => {},
        }
        const written = try files.encode(gpa, .{}, &file, .none);
        defer gpa.free(written);
        if (broken == .twice) {
            // The second upper node of the full resolution gets the place of the first.
            const at = std.mem.indexOf(u8, written, std.mem.asBytes(&[3]i32{ 0, 0, 0 })).?;
            written[at..][0..12].* = std.mem.asBytes(&[3]i32{ -4096, 0, 0 }).*;
        }
        try testing.expectError(error.InvalidData, files.decode(gpa, written));
    }

    // Any other change is an error or another valid file.
    var prng: std.Random.DefaultPrng = .init(3);
    const random = prng.random();
    for (0..600) |i| {
        const at = if (i % 2 == 0) random.uintLessThan(usize, 600) else random.uintLessThan(usize, bytes.len);
        const old = bytes[at];
        defer bytes[at] = old;
        bytes[at] = random.int(u8);
        var back = files.decode(gpa, bytes) catch continue;
        back.deinit(gpa);
    }
    for (0..bytes.len / 4999) |i| try testing.expect(if (files.decode(gpa, bytes[0 .. i * 4999])) |_| false else |_| true);
}
