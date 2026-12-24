//! Edits of whole models, and imports of meshes, with distances that another
//! program works out, such as a kernel on a GPU. The library finds the leaves that
//! need some, and hands them out in batches. It takes the distances of each, and
//! does the rest as without a kernel.
//!
//! The kernels are in wgsl/fill_*.wgsl. They do what grown.zig, solid.zig and
//! mesh_to_grid.zig do.

const std = @import("std");
const testing = std.testing;
const Allocator = std.mem.Allocator;
const picovdb = @import("picovdb.zig");
const gen = @import("gen/fill.zig");
const models = @import("model.zig");
const solids = @import("solid.zig");
const meshes = @import("mesh_to_grid.zig");
const stl = @import("stl.zig");
const Jobs = @import("jobs.zig").Jobs;
const Area = @import("area.zig").Area;
const Block = @import("area.zig").Block;
const Grown = @import("grown.zig").Grown;
const Model = models.Model;

pub const Error = solids.Error || meshes.Error || error{ BadAmount, BadOrder, BandTooWide };
pub const Leaf = gen.FillLeaf;
pub const Params = gen.FillBatch;

/// What works out the distances.
pub const Kernel = enum(u32) { offset, place, mesh };

/// The widest band of a mesh, in voxels. Around each region a batch has all leaves
/// that its triangles can come from.
pub const MAX_HALF_WIDTH: f32 = 16;

/// Leaves to fill, and what their distances come from. It is good until the next
/// call.
pub const Batch = struct {
    params: *const Params,
    leaves: []const Leaf,
    /// The arrays of the grid that is read, in their order in the shaders, or the
    /// points, the triangles and the close triangles of a mesh. They are the same as
    /// those of the batch before it if the number is.
    arrays: [6][]const u8,
    source: u32,
};

/// While the library takes the distances of a batch, a GPU can work on the next.
const AT_ONCE = 2;

pub const Fill = struct {
    gpa: Allocator,
    /// The one that is edited, and the one that joins it.
    models: [2]?*Model = .{ null, null },
    what: union(Kernel) { offset: Model.Rounds, place: solids.Placed, mesh: meshes.Import },
    /// What the surface of this round grows to.
    grown: Grown = undefined,
    join: ?Model.Join = null,
    /// What was found in each region of the edit.
    parts: []Part = &.{},
    /// How many of the regions are handed out.
    end: usize = 0,
    /// The batches that wait for distances, in turn.
    out: [AT_ONCE]Out = @splat(.{}),
    next_count: usize = 0,
    put_count: usize = 0,
    leaves: std.ArrayList(Leaf) = .empty,
    params: Params = std.mem.zeroes(Params),
    source: u32 = 0,
    /// A mesh that goes with it.
    owned: ?stl.Mesh = null,

    const Out = struct {
        area: Area = .{},
        result_count: u32 = 0,
        first: usize = 0,
        end: usize = 0,
    };

    const Part = struct {
        /// Those that get values come first.
        leaves: std.ArrayList([3]i32) = .empty,
        needed: usize = 0,
        failed: ?solids.Error = null,
    };

    /// Moves the surface, as `Model.offset` does. The model can't be edited until
    /// `finish`.
    pub fn offset(gpa: Allocator, model: *Model, amount: f32) Error!*Fill {
        model.endStroke();
        const rounds: Model.Rounds = try .init(model, amount);
        const self = try gpa.create(Fill);
        self.* = .{ .gpa = gpa, .models = .{ model, null }, .what = .{ .offset = rounds } };
        self.hold(1);
        errdefer self.deinit();
        try self.startRound();
        return self;
    }

    /// Joins the model with another one, as `Model.combine` does. Neither can be
    /// edited until `finish`.
    pub fn place(gpa: Allocator, model: *Model, other: *Model, placement: *const solids.Placement, op: models.Op) Error!*Fill {
        model.endStroke();
        const self = try gpa.create(Fill);
        self.* = .{ .gpa = gpa, .models = .{ model, other }, .what = .{ .place = undefined } };
        {
            errdefer gpa.destroy(self);
            try self.what.place.init(model.gpa, model.jobs, &other.file, 0, placement);
        }
        self.hold(1);
        errdefer self.deinit();
        try self.start(model, .{ .grid = &self.what.place }, op);
        return self;
    }

    /// Makes a grid from a mesh, as `meshToGrid` does. The points and the triangles
    /// have to stay until it is done. The band can be up to `MAX_HALF_WIDTH`.
    pub fn mesh(gpa: Allocator, jobs: Jobs, vertices: []const f32, triangles: []const u32, opts: meshes.Options) Error!*Fill {
        if (opts.half_width > MAX_HALF_WIDTH) return error.BandTooWide;
        const self = try gpa.create(Fill);
        self.* = .{ .gpa = gpa, .what = .{ .mesh = undefined } };
        {
            errdefer gpa.destroy(self);
            try self.what.mesh.init(gpa, jobs, vertices, triangles, opts);
        }
        errdefer self.deinit();
        const import = &self.what.mesh;
        self.source = 1;
        const params = &self.params;
        // From a voxel next to a triangle, along the axes. The first pass may be for
        // the other half of the voxels.
        params.pass_count = @intFromFloat(@ceil((opts.half_width + solids.HALF_VOXEL) * @sqrt(3.0)) + 1);
        params.limit = opts.half_width;
        params.band = opts.half_width;
        params.known = import.near();
        params.scale = import.mesh.scale;
        params.furthest_outside = opts.half_width * opts.half_width;
        params.furthest_inside = params.furthest_outside;
        self.parts = try gpa.alloc(Part, import.area.regions.count());
        @memset(self.parts, .{});
        jobs.each(self.parts.len, 1, FindClose{ .gpa = gpa, .area = &import.area, .parts = self.parts, .margin = @divFloor(@as(i32, @intCast(params.pass_count)) + 7, 8) });
        for (self.parts) |*part| if (part.failed) |err| return err;
        return self;
    }

    /// Lists the leaves of the regions of a mesh, and those around them.
    const FindClose = struct {
        gpa: Allocator,
        area: *const Area,
        parts: []Part,
        /// In leaves.
        margin: i32,

        pub fn run(self: FindClose, _: usize, first: usize, end: usize) void {
            for (self.parts[first..end], first..) |*part, i| self.find(i, part) catch |err| {
                part.failed = err;
            };
        }

        fn find(self: FindClose, index: usize, part: *Part) Allocator.Error!void {
            const own = self.area.regions.keys()[index];
            try self.list(index, own, part);
            part.needed = part.leaves.items.len;
            for (self.area.regions.keys(), 0..) |region, i| {
                if (i == index) continue;
                for (region, own) |a, b| {
                    if (@abs(@as(i64, a) - b) >= 128 + 8 * self.margin) break;
                } else try self.list(i, own, part);
            }
        }

        /// Lists the leaves of a region that are near another one.
        fn list(self: FindClose, index: usize, near: [3]i32, part: *Part) Allocator.Error!void {
            for (&self.area.blocks.items[index]) |block| {
                if (block == Area.NOTHING) continue;
                const leaf = self.area.leaves.items[block].leaf;
                for (leaf, near) |v, from| {
                    if (v < from - 8 * self.margin or v >= from + 128 + 8 * self.margin) break;
                } else try part.leaves.append(self.gpa, leaf);
            }
        }
    };

    /// The model stays as it was, unless the edit was finished.
    pub fn deinit(self: *Fill) void {
        const gpa = self.gpa;
        self.hold(-1);
        self.clear();
        switch (self.what) {
            inline else => |*own| own.deinit(),
        }
        for (&self.out) |*out| out.area.deinit(gpa);
        self.leaves.deinit(gpa);
        if (self.owned) |*own| own.deinit(gpa);
        gpa.destroy(self);
    }

    fn hold(self: *Fill, count: i2) void {
        for (self.models) |model| if (model) |own| {
            own.fills_open = @intCast(@as(i33, own.fills_open) + count);
        };
    }

    fn clear(self: *Fill) void {
        if (self.join) |*join| join.deinit();
        self.join = null;
        for (self.parts) |*part| part.leaves.deinit(self.gpa);
        self.gpa.free(self.parts);
        self.parts = &.{};
    }

    /// Starts the next round of an offset, if there is one.
    fn startRound(self: *Fill) Error!void {
        const left = self.what.offset.left;
        errdefer self.what.offset.left = left; // or it would count as done
        const round = try self.what.offset.next() orelse return;
        self.grown = round.grown;
        try self.start(round.model, .{ .grown = &self.grown }, null);
    }

    /// Finds the leaves of all regions.
    fn start(self: *Fill, model: *Model, what: solids.Solid.What, op: ?models.Op) Error!void {
        self.clear();
        self.source += 1;
        self.end = 0;
        self.join = @as(Model.Join, undefined);
        errdefer self.join = null;
        try self.join.?.init(model, what, @splat(0), op);
        const join = &self.join.?;
        errdefer join.deinit();
        self.parts = try self.gpa.alloc(Part, join.regions.count());
        @memset(self.parts, .{});
        join.jobs.each(self.parts.len, 1, Find{ .gpa = self.gpa, .join = join, .parts = self.parts });
        for (self.parts) |*part| if (part.failed) |err| return err;

        const solid = &join.solid;
        const params = &self.params;
        params.* = std.mem.zeroes(Params);
        params.limit = solid.limit;
        params.scale = 1;
        switch (what) {
            .shape => unreachable,
            .grown => |grown| {
                params.pass_count = grown.passes(solid.limit);
                params.band = grown.band;
                params.known = grown.band;
                params.amount = grown.amount;
                params.furthest_outside, params.furthest_inside = grown.furthestSq(solid.limit);
            },
            .grid => |grid| {
                params.grid = @intCast(grid.index);
                params.pass_count = @intCast(solid.margin);
                params.band = grid.band;
                params.known = grid.known;
                params.scale = @floatCast(grid.scale);
                for ([_]*[3]f32{ &params.step_x, &params.step_y, &params.step_z }, grid.axes) |to, axis| for (to, axis) |*v, part| {
                    v.* = @floatCast(part / grid.scale);
                };
            },
        }
    }

    const Find = struct {
        gpa: Allocator,
        join: *Model.Join,
        parts: []Part,

        pub fn run(self: Find, lane: usize, first: usize, end: usize) void {
            for (self.join.regions.keys()[first..end], self.parts[first..end]) |region, *part| {
                self.find(&self.join.lanes[lane], region, part) catch |err| {
                    part.failed = err;
                };
            }
        }

        fn find(self: Find, lane: *solids.Lane, region: [3]i32, part: *Part) solids.Error!void {
            const solid = &self.join.solid;
            try solid.find(self.gpa, lane, region, &self.join.wantedIn(region));
            const found = lane.area.leaves.items;
            try part.leaves.ensureTotalCapacityPrecise(self.gpa, found.len);
            for ([_]bool{ true, false }) |is_needed| {
                for (found) |*own| if (solid.isNeeded(own.leaf, region) == is_needed) part.leaves.appendAssumeCapacity(own.leaf);
                if (is_needed) part.needed = part.leaves.items.len;
                if (part.needed == 0) break;
            }
        }
    };

    /// The next leaves to fill. A batch has at most this many, unless one region has
    /// more. `AT_ONCE` of them can wait for their distances. Null means that there
    /// are no more until those that wait have them, or that all are done if none
    /// waits.
    pub fn next(self: *Fill, most: usize) Error!?Batch {
        const waiting = self.next_count - self.put_count;
        if (waiting == AT_ONCE) return error.BadOrder;
        while (true) {
            if (self.end == 0) try self.skip();
            if (self.end < self.parts.len) break;
            if (waiting > 0 or !self.hasRounds()) return null;
            if (self.join) |*join| try join.finish();
            try self.startRound();
        }
        const from = self.end;
        errdefer self.end = from;
        const gpa = self.gpa;
        var count: usize = 0;
        while (self.end < self.parts.len) : (self.end += 1) {
            const leaves = self.parts[self.end].leaves.items.len;
            count += leaves;
            // Regions without any go with the ones before.
            if (count > most and leaves > 0 and self.end > from) break;
        }
        const out = &self.out[self.next_count % AT_ONCE];
        const area = &out.area;
        area.clearRetainingCapacity();
        for ([_]bool{ true, false }) |is_needed| {
            for (self.parts[from..self.end]) |*part| {
                const some = if (is_needed) part.leaves.items[0..part.needed] else part.leaves.items[part.needed..];
                for (some) |leaf| if (area.blockAt(leaf) == Area.NOTHING) try area.add(gpa, leaf, is_needed);
            }
            if (is_needed) self.params.result_count = @intCast(area.leaves.items.len);
        }
        self.params.leaf_count = @intCast(area.leaves.items.len);
        try self.leaves.resize(gpa, area.leaves.items.len);
        self.jobsOf().each(self.leaves.items.len, Area.PART, Look{ .area = area, .leaves = self.leaves.items, .fill = self });
        out.result_count = self.params.result_count;
        out.first = from;
        out.end = self.end;
        self.next_count += 1;
        return .{ .params = &self.params, .leaves = self.leaves.items, .arrays = self.arraysOf(), .source = self.source };
    }

    /// Does the first regions if nothing has to be worked out for them: they are all
    /// inside or outside of the other solid. So each batch has leaves to fill.
    fn skip(self: *Fill) Error!void {
        while (self.end < self.parts.len and self.parts[self.end].needed == 0) self.end += 1;
        errdefer self.end = 0;
        if (self.end > 0) try self.join.?.reshape(&self.join.?.solid, self.join.?.regions.keys()[0..self.end]);
    }

    fn jobsOf(self: *const Fill) Jobs {
        return if (self.what == .mesh) self.what.mesh.jobs else self.join.?.jobs;
    }

    fn arraysOf(self: *const Fill) [6][]const u8 {
        const bytesOf = std.mem.sliceAsBytes;
        if (self.what == .mesh) {
            const import = &self.what.mesh;
            return .{ bytesOf(import.mesh.vertices), bytesOf(import.mesh.triangles), bytesOf(import.close.triangles), &.{}, &.{}, &.{} };
        }
        const file = self.join.?.solid.what.source().?.file;
        return .{ bytesOf(file.grids.items), bytesOf(file.roots.items), bytesOf(file.uppers.items), bytesOf(file.lowers.items), bytesOf(file.leaves.items), file.values.items };
    }

    /// Finds what is around the leaves of a batch, and where they are in the grid.
    const Look = struct {
        area: *const Area,
        leaves: []Leaf,
        fill: *Fill,

        pub fn run(self: Look, lane: usize, first: usize, end: usize) void {
            for (self.area.leaves.items[first..end], self.leaves[first..end]) |*own, *leaf| {
                leaf.* = std.mem.zeroes(Leaf);
                leaf.origin = own.leaf;
                leaf.around = self.area.around(own);
                if (self.fill.what == .mesh) {
                    const close = &self.fill.what.mesh.close;
                    const block = self.fill.what.mesh.area.blockAt(own.leaf);
                    leaf.triangle_start = close.starts[block];
                    leaf.triangle_end = close.starts[block + 1];
                    for (&leaf.around) |*other| other.* = @min(other.*, Area.OUTSIDE); // the side comes later
                    continue;
                }
                const join = &self.fill.join.?;
                for (&leaf.around, 0..) |*block, n| {
                    if (block.* != Area.NOTHING) continue;
                    block.* = if (join.solid.isInside(&join.lanes[lane], Area.nextTo(own.leaf, n))) Area.INSIDE else Area.OUTSIDE;
                }
                switch (join.solid.what) {
                    .shape => unreachable,
                    .grown => {},
                    .grid => |grid| {
                        const at = grid.there(solids.pointOf(own.leaf, 0));
                        leaf.cell = solids.voxelOf(at, .down);
                        for (&leaf.part, at, leaf.cell) |*to, v, cell| to.* = @floatCast(v - @as(f64, @floatFromInt(cell)));
                    },
                }
            }
        }
    };

    fn hasRounds(self: *const Fill) bool {
        return self.what == .offset and self.what.offset.left != 0;
    }

    /// Takes the distances of the first batch that waits, for those of its leaves
    /// that need some. For a mesh those are the squares of them.
    pub fn put(self: *Fill, values: [*]const Block) Error!void {
        if (self.put_count == self.next_count) return error.BadOrder;
        const out = &self.out[self.put_count % AT_ONCE];
        const results = values[0..out.result_count];
        if (self.what == .mesh) {
            const import = &self.what.mesh;
            import.jobs.each(results.len, Area.PART, Take{ .import = import, .leaves = out.area.leaves.items, .values = results });
        } else {
            const join = &self.join.?;
            try join.reshape(&join.solid.with(.{ .area = &out.area, .values = results }), join.regions.keys()[out.first..out.end]);
        }
        self.put_count += 1;
    }

    const Take = struct {
        import: *meshes.Import,
        leaves: []const Area.Place,
        values: []const Block,

        pub fn run(self: Take, _: usize, first: usize, end: usize) void {
            for (self.leaves[first..end], self.values[first..end]) |*own, *from| self.import.take(own.leaf, from);
        }
    };

    fn isDone(self: *const Fill) bool {
        return self.put_count == self.next_count and self.end == self.parts.len and !self.hasRounds();
    }

    /// Puts the edit in the model, which is one step to undo.
    pub fn finish(self: *Fill) Error!void {
        if (self.what == .mesh or !self.isDone()) return error.BadOrder;
        if (self.join) |*join| try join.finish();
    }

    /// Adds the grid of a mesh to a file.
    pub fn finishMesh(self: *Fill, file: *picovdb.File) Error!meshes.Stats {
        if (self.what != .mesh or !self.isDone()) return error.BadOrder;
        self.end = 0; // the import is empty after it
        return self.what.mesh.finish(file);
    }
};

/// Does the work of a kernel with the code of the library.
fn fillAll(fill: *Fill, most: usize) !u32 {
    var values: [AT_ONCE]std.ArrayList(Block) = @splat(.empty);
    defer for (&values) |*own| own.deinit(testing.allocator);
    var count: u32 = 0;
    while (true) {
        while (fill.next_count - fill.put_count < AT_ONCE) {
            const batch = try fill.next(most) orelse break;
            try testing.expect(batch.params.result_count > 0);
            const out = &fill.out[count % AT_ONCE];
            const to = &values[count % AT_ONCE];
            const join = &fill.join.?;
            try to.resize(testing.allocator, batch.params.result_count);
            var filled: u32 = 0;
            for (fill.parts[out.first..out.end]) |*part| filled += @intFromBool(part.needed > 0);
            try testing.expect(batch.leaves.len <= most or filled == 1);
            for (join.regions.keys()[out.first..out.end]) |region| {
                const lane = &join.lanes[0];
                try join.solid.fill(testing.allocator, lane, region, &join.wantedIn(region));
                for (lane.area.leaves.items, lane.area.values.items) |*own, *from| {
                    if (!join.solid.isNeeded(own.leaf, region)) continue;
                    const block = out.area.blockAt(own.leaf);
                    try testing.expectEqual(own.leaf, batch.leaves[block].origin);
                    to.items[block] = from.*;
                }
            }
            count += 1;
        } else try testing.expectError(error.BadOrder, fill.next(most));
        if (fill.put_count == fill.next_count) break;
        try testing.expectError(error.BadOrder, fill.finish());
        try fill.put(values[fill.put_count % AT_ONCE].items.ptr);
    }
    try testing.expectError(error.BadOrder, fill.put(undefined));
    return count;
}

fn expectSame(expected: *Model, actual: *Model) !void {
    var bytes: [2][]u8 = undefined;
    for (&bytes, [_]*Model{ expected, actual }) |*to, model| {
        var file: picovdb.File = .{};
        defer file.deinit(testing.allocator);
        try model.save(testing.allocator, &file, "");
        to.* = try @import("file.zig").encode(testing.allocator, .{}, &file, .none);
    }
    defer for (bytes) |own| testing.allocator.free(own);
    try testing.expectEqualSlices(u8, bytes[0], bytes[1]);
}

test "distances from elsewhere make the same edit" {
    const gpa = testing.allocator;
    var model: Model = try .create(gpa, .u16, 3);
    defer model.deinit();
    try model.combineShape(&.sphere(.{ 126.3, 4, -2 }, 21), .{ 200, 0, 0, 255 }, .@"union");
    try model.combineShape(&.box(.{ 100, 10, 0 }, .{ 30, 9, 9 }, 1), .{ 0, 0, 200, 255 }, .@"union");
    var other: Model = try .create(gpa, .u16, 3);
    defer other.deinit();
    try other.combineShape(&.capsule(.{ 0, 0, 0 }, .{ 40, 5, 9 }, 8), @splat(255), .@"union");
    for ([_]f32{ 2, -1.5, 11, -17, 0 }) |amount| for ([_]usize{ 1, 300, 1 << 20 }) |most| {
        var expected = try model.copy();
        defer expected.deinit();
        try expected.offset(amount);
        var actual = try model.copy();
        defer actual.deinit();
        const fill: *Fill = try .offset(gpa, &actual, amount);
        defer fill.deinit();
        const count = try fillAll(fill, most);
        try testing.expect(if (amount == 0) count == 0 else if (most == 1) count > 1 else count > 0);
        try expectSame(&model, &actual);
        try fill.finish();
        try expectSame(&expected, &actual);
        try testing.expectEqual(amount != 0, try actual.undo());
        try expectSame(&model, &actual);
    };
    // The second one is far from the model. The third one has all of it inside.
    const placements = [_]solids.Placement{ .{ .scale = 0.8, .rotation = .{ 0.1, 0.7, 0.1, 0.7 }, .move = .{ 100, 3, 4 } }, .{ .move = .{ 3000, 0.5, 0 } }, .{ .scale = 9, .move = .{ 0, -20, -40 } } };
    for (placements) |placement| for ([_]models.Op{ .@"union", .subtract, .intersect }) |op| {
        var expected = try model.copy();
        defer expected.deinit();
        try expected.combine(&other, &placement, op);
        var actual = try model.copy();
        defer actual.deinit();
        const fill: *Fill = try .place(gpa, &actual, &other, &placement, op);
        defer fill.deinit();
        _ = try fillAll(fill, 200);
        try fill.finish();
        try expectSame(&expected, &actual);
    };
}

test "an offset that runs out of memory between its rounds is not done" {
    const gpa = testing.allocator;
    var model: Model = try .create(gpa, .u16, 3);
    defer model.deinit();
    try model.combineShape(&.sphere(.{ 4, 4, -2 }, 5), .{ 200, 0, 0, 255 }, .@"union");
    var failures: usize = 0;
    while (true) : (failures += 1) {
        var failing: testing.FailingAllocator = .init(gpa, .{});
        var actual = try model.copy();
        defer actual.deinit();
        actual.gpa = failing.allocator();
        const fill: *Fill = try .offset(failing.allocator(), &actual, 17);
        defer fill.deinit();
        failing.fail_index = failing.alloc_index + failures;
        const result = fillAll(fill, 1 << 20);
        failing.fail_index = std.math.maxInt(usize);
        if (result) |_| break else |err| try testing.expectEqual(error.OutOfMemory, err);
        try testing.expectError(error.BadOrder, fill.finish());
        try expectSame(&model, &actual);
    }
    try testing.expect(failures > 20);
}

test "squares of distances from elsewhere make the same grid of a mesh" {
    const gpa = testing.allocator;
    // Two boxes, over the borders of eight regions.
    var points: [16 * 3]f32 = undefined;
    var triangles: [24 * 3]u32 = undefined;
    const faces = [_][3]u32{ .{ 0, 2, 6 }, .{ 0, 6, 4 }, .{ 1, 5, 7 }, .{ 1, 7, 3 }, .{ 0, 4, 5 }, .{ 0, 5, 1 }, .{ 2, 3, 7 }, .{ 2, 7, 6 }, .{ 0, 1, 3 }, .{ 0, 3, 2 }, .{ 4, 6, 7 }, .{ 4, 7, 5 } };
    for ([_][2][3]f32{ .{ .{ -1.13, -0.51, -0.32 }, .{ 0.92, 0.71, 0.43 } }, .{ .{ 1.31, 0.2, 0.12 }, .{ 1.72, 0.6, 1.9 } } }, 0..) |box, n| {
        for (0..8) |i| for (0..3) |axis| {
            points[(n * 8 + i) * 3 + axis] = box[i >> @intCast(axis) & 1][axis];
        };
        for (faces, 0..) |face, i| for (face, 0..) |corner, k| {
            triangles[(n * 12 + i) * 3 + k] = corner + @as(u32, @intCast(n)) * 8;
        };
    }
    for ([_]f32{ 0.6, 3, 9.5 }) |half_width| for ([_]usize{ 1, 1 << 20 }) |most| {
        const opts: meshes.Options = .{ .voxel_size = 1.0 / 40.0, .half_width = half_width };
        var expected: picovdb.File = .{};
        defer expected.deinit(gpa);
        const stats = try meshes.meshToGrid(gpa, .{}, &expected, &points, &triangles, opts);
        var measured: meshes.Import = undefined;
        try measured.init(gpa, .{}, &points, &triangles, opts);
        defer measured.deinit();
        try measured.measure();
        var actual: picovdb.File = .{};
        defer actual.deinit(gpa);
        const fill: *Fill = try .mesh(gpa, .{}, &points, &triangles, opts);
        defer fill.deinit();
        var values: std.ArrayList(Block) = .empty;
        defer values.deinit(gpa);
        while (try fill.next(most)) |batch| {
            try testing.expectError(error.BadOrder, fill.finishMesh(&actual));
            try values.resize(gpa, batch.params.result_count);
            for (values.items, batch.leaves[0..values.items.len]) |*to, *leaf| {
                const block = measured.area.blockAt(leaf.origin);
                to.* = measured.area.values.items[block];
                try testing.expectEqualSlices(u32, measured.close.of(block), fill.what.mesh.close.triangles[leaf.triangle_start..leaf.triangle_end]);
                // It has all leaves that its values can come from.
                for (leaf.around, 0..) |other, i| try testing.expectEqual(measured.area.blockAt(Area.nextTo(leaf.origin, i)) == Area.NOTHING, other == Area.OUTSIDE);
            }
            try fill.put(values.items.ptr);
        }
        try testing.expectEqual(stats, try fill.finishMesh(&actual));
        for (expected.leaves.items, actual.leaves.items) |*a, *b| try testing.expectEqual(a.*, b.*);
        try testing.expectEqualSlices(u8, expected.values.items, actual.values.items);
    };
    try testing.expectError(error.BandTooWide, Fill.mesh(gpa, .{}, &points, &triangles, .{ .voxel_size = 1, .half_width = 17 }));
}
