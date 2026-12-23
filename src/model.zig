//! A grid that can be edited. Nodes, values and paint are in any order in its
//! arrays, with free room between them, so that an edit only touches what it
//! changes. Shaders and the file writer read them as they are.
//!
//! An edit works on leaves and writes regions. A region is a lower node with
//! its leaves. For each leaf near a dab the edit works out new values, then
//! which voxels the surface now passes through, and writes both to free room.
//! Undo keeps copies of the leaves that a stroke changes. Their values and paint
//! are still there, as nothing is written over them.

const std = @import("std");
const testing = std.testing;
const Allocator = std.mem.Allocator;
const picovdb = @import("picovdb.zig");
const color = @import("color.zig");
const room = @import("room.zig");
const smooth = @import("smooth.zig");
const move = @import("move.zig");
const ray = @import("ray.zig");
const Jobs = @import("jobs.zig").Jobs;
const Area = smooth.Area;
const Room = room.Room;
const Format = picovdb.Format;
const Stored = picovdb.Stored;
const Leaf = picovdb.Leaf;
const Lower = picovdb.Lower;
const LowerMask = picovdb.LowerMask;
const NONE = picovdb.NONE;
const lesser = picovdb.lesser;
const greater = picovdb.greater;

pub const Error = error{ OutOfMemory, GridTooLarge };

/// A ball moved from one point to another, in voxels.
pub const Dab = extern struct {
    from: [3]f32,
    /// The same as from for a ball that stays where it is.
    to: [3]f32,
    radius: f32,

    /// Voxels further out than this from the middle of the grid are too far
    /// for a float to tell apart well.
    const FURTHEST = 1 << 22;

    pub fn isValid(self: *const Dab) bool {
        for (self.from ++ self.to) |v| {
            if (!(@abs(v) + self.radius <= FURTHEST)) return false;
        }
        return self.radius > 0;
    }

    /// The distance from the surface at n points, negative inside.
    pub fn distance(self: *const Dab, comptime n: comptime_int, at: [3]@Vector(n, f32)) @Vector(n, f32) {
        const Many = @Vector(n, f32);
        const zero: Many = @splat(0);
        var along: Many = zero;
        var length: f32 = 0;
        for (self.from, self.to, at) |from, to, v| {
            along += (v - @as(Many, @splat(from))) * @as(Many, @splat(to - from));
            length += (to - from) * (to - from);
        }
        if (length > 0) along = lesser(n, greater(n, along / @as(Many, @splat(length)), zero), @splat(1));
        var sum = zero;
        for (self.from, self.to, at) |from, to, v| {
            const off = (v - @as(Many, @splat(from))) - @as(Many, @splat(to - from)) * along;
            sum += off * off;
        }
        return @sqrt(sum) - @as(Many, @splat(self.radius));
    }
};

pub const Brush = struct {
    kind: Kind,
    /// The paint of a paint brush, and of new surface that the others make.
    color: picovdb.Color = @splat(0),
    /// How much a smooth brush does in one call, from 0 to 1. For a move brush
    /// it is how far the surface in its middle moves: at 1 it keeps up with the
    /// brush. Both keep the paint, and have no use for a color.
    strength: f32 = 1,

    /// A move brush takes the surface along from one end of a dab to the other,
    /// one dab after the other.
    pub const Kind = enum { add, carve, paint, smooth, move };

    fn keepsPaint(self: *const Brush) bool {
        return self.kind == .smooth or self.kind == .move;
    }
};

/// The arrays of a model. The data of its channels comes after these.
pub const Array = enum(u32) { grids, roots, uppers, lowers, leaves, values, _ };

/// The number of the first channel's array.
const CHANNELS = std.enums.values(Array).len;

/// Bytes of an array that changed.
pub const Range = extern struct { array: u32, offset: usize, len: usize };

/// The most bytes that steps to undo take, if the caller doesn't say.
pub const UNDO_LIMIT = 64 << 20;

pub const Model = struct {
    gpa: Allocator,
    /// The arrays, with one grid. Only this file writes to them, as changes are
    /// kept track of. The data of the channels is an exception.
    file: picovdb.File = .{},
    /// What a new voxel has in each channel.
    fills: std.ArrayList([]u8) = .empty,

    /// Room for the values, for what surface voxels have, and for leaves.
    values: Room = .{ .step = 16 },
    surface: Room = .{ .step = 8 },
    leaves: room.Runs = .{ .step = 32 },
    /// Lower nodes in use. The array holds more.
    lower_count: u32 = 0,

    changes: std.ArrayList(room.Changes) = .empty,
    /// The regions whose shape changed, by their first voxel.
    changed_regions: std.AutoArrayHashMapUnmanaged([3]i32, void) = .empty,

    /// The strokes that can be undone, then those that can be redone.
    steps: std.ArrayList(Step) = .empty,
    done: usize = 0,
    /// The strokes that the undo limit dropped, of those that were done.
    dropped: u32 = 0,
    /// The last step that was done gets more.
    in_stroke: bool = false,
    /// The next step is part of the same stroke as the last one.
    splits: bool = false,
    /// The way of a move brush in this stroke, and what was there before it.
    /// If there is a path, the step that gets more has nothing else in it, so
    /// its nodes and those of the regions that it hasn't changed are from
    /// before the path.
    path: move.Path = .{},
    past: Area = .{},
    /// Bytes that only the steps need, and how many they may.
    kept: usize = 0,
    undo_limit: usize = UNDO_LIMIT,

    /// What smooth and move share their work with. The bytes that come out are the
    /// same however many jobs run side by side.
    jobs: Jobs = .{},

    edit: Edit = .{},

    /// A model with nothing in it.
    pub fn create(gpa: Allocator, value_format: Format, half_width: f32) Error!Model {
        var self: Model = .{ .gpa = gpa };
        errdefer self.deinit();
        var builder: picovdb.Builder = try .init(gpa, &self.file, .distance(value_format, half_width), @splat(0), @splat(-1));
        try builder.finish("");
        try self.start();
        return self;
    }

    /// A model of a grid of a file, which stores its values in another format
    /// if one is given. The file can go once it returns.
    pub fn open(gpa: Allocator, file: *const picovdb.File, index: usize, value_format: ?Format) (Error || error{UnsupportedGrid})!Model {
        const source = &file.grids.items[index];
        if (source.kind != @backingInt(picovdb.Kind.distance) or !(source.outside > 0) or !(source.inside < 0)) return error.UnsupportedGrid;
        var self: Model = .{ .gpa = gpa };
        errdefer self.deinit();
        const converts = value_format != null and @backingInt(value_format.?) != source.format;
        try picovdb.copyGrid(gpa, &self.file, file, index, "", if (converts) values: {
            // Zero is in the middle of the range, so every value keeps its sign.
            const half_width = @max(source.outside, -source.inside);
            break :values .init(.distance, value_format.?, -half_width, half_width, source.outside, source.inside);
        } else null);
        // A distance is never the same all through a slot.
        for (self.file.uppers.items) |*upper| if (picovdb.countWords(&upper.words).values > 0) return error.UnsupportedGrid;
        for (self.file.lowers.items) |*lower| if (picovdb.countWords(&lower.words).values > 0) return error.UnsupportedGrid;
        try self.start();
        return self;
    }

    pub fn deinit(self: *Model) void {
        const gpa = self.gpa;
        self.file.deinit(gpa);
        for (self.fills.items) |fill| gpa.free(fill);
        self.fills.deinit(gpa);
        self.values.deinit(gpa);
        self.surface.deinit(gpa);
        self.leaves.deinit(gpa);
        for (self.changes.items) |*changes| changes.deinit(gpa);
        self.changes.deinit(gpa);
        self.changed_regions.deinit(gpa);
        for (self.steps.items) |*step| step.deinit(gpa);
        self.steps.deinit(gpa);
        self.path.deinit(gpa);
        self.past.deinit(gpa);
        self.edit.deinit(gpa);
        self.* = undefined;
    }

    /// Adds the model to a file as a grid. Coarser levels are up to the caller.
    pub fn save(self: *const Model, file: *picovdb.File, name: []const u8) Error!void {
        try picovdb.copyGrid(self.gpa, file, &self.file, 0, name, null);
    }

    /// Applies a brush along some dabs, which act as one shape together. All
    /// strokes until endStroke are one step to undo. After an error the model
    /// is as it was before the call.
    pub fn stroke(self: *Model, with: Brush, dabs: []const Dab) (Error || error{ BadDab, BadBrush })!void {
        for (dabs) |*dab| if (!dab.isValid()) return error.BadDab;
        var brush = with;
        if (brush.color[3] == 0 or brush.keepsPaint()) brush.color = @splat(0); // bare
        if (brush.keepsPaint() and !(brush.strength >= 0 and brush.strength <= 1)) return error.BadBrush;
        if (brush.kind != .move or self.path.isLong()) self.endPath();
        errdefer self.endPath();
        defer self.edit.clear();
        errdefer self.abandon();
        switch (self.format()) {
            _ => unreachable,
            inline else => |f| switch (brush.kind) {
                .add, .carve => {
                    try self.eachLeaf(dabs, self.band(), Reshape(f){ .is_add = brush.kind == .add, .codec = .init(self.grid()) });
                    try self.resurface(f, brush, dabs);
                },
                .smooth => {
                    try self.smoothSurface(f, brush.strength, dabs);
                    try self.resurface(f, brush, dabs);
                },
                .move => {
                    if (self.path.legs.items.len == 0) self.splitStroke();
                    const length = try self.followPath(brush.strength, dabs) orelse return;
                    try self.moveSurface(f, dabs, length);
                    try self.resurface(f, brush, dabs);
                },
                .paint => try self.eachLeaf(dabs, 1, Paint{ .color = brush.color }),
            },
        }
        try self.commit(brush.kind != .paint);
    }

    /// Ends a stroke, which is one to undo. The next edit starts another.
    pub fn endStroke(self: *Model) void {
        const is_open = self.in_stroke or self.splits;
        self.endPath();
        self.endStep();
        self.splits = false;
        self.edit.release(self.gpa);
        if (self.past.leaves.capacity >= 2048) self.past.clearAndFree(self.gpa);
        // Not after an undo: a step can take more once it is undone, and then
        // going back would drop steps that are still to undo.
        if (is_open) self.trim();
    }

    /// Ends a step, but not the stroke.
    fn splitStroke(self: *Model) void {
        self.splits = self.splits or self.in_stroke;
        self.endStep();
    }

    fn endStep(self: *Model) void {
        if (!self.in_stroke) return;
        self.in_stroke = false;
        self.measure(&self.steps.items[self.done - 1]);
    }

    fn endPath(self: *Model) void {
        self.path.clear();
        self.past.clearRetainingCapacity();
    }

    /// Undoes a stroke. Returns false if there is none.
    pub fn undo(self: *Model) Error!bool {
        self.endStroke();
        if (self.done == 0) return false;
        var first = self.done - 1;
        while (self.steps.items[first].goes_on) first -= 1;
        try self.goTo(first);
        return true;
    }

    /// Returns false if there is nothing to redo.
    pub fn redo(self: *Model) Error!bool {
        self.endStroke();
        const steps = self.steps.items;
        if (self.done == steps.len) return false;
        var end = self.done + 1;
        while (end < steps.len and steps[end].goes_on) end += 1;
        try self.goTo(end);
        return true;
    }

    /// Numbers of strokes, 1 for the first one that changes the model.
    pub const History = extern struct {
        /// The last one that can't be undone any more, or 0.
        oldest: u32,
        /// The last one that is done. A stroke that changes nothing gets no number.
        current: u32,
        /// The last one that can be redone.
        newest: u32,
    };

    pub fn history(self: *const Model) History {
        var numbers: History = .{ .oldest = self.dropped, .current = self.dropped, .newest = self.dropped };
        for (self.steps.items, 0..) |*step, i| {
            if (step.goes_on) continue;
            numbers.newest += 1;
            if (i < self.done) numbers.current += 1;
        }
        return numbers;
    }

    /// The most bytes that strokes to undo may take. The oldest go first, but
    /// not before a stroke has ended.
    pub fn setUndoLimit(self: *Model, bytes: usize) void {
        self.undo_limit = bytes;
        self.trim();
    }

    /// Finds the channel of surface voxels with a name, or adds it. New surface
    /// gets `fill`. Returns its array. Its data is in the order of the surface
    /// indices, and the caller can write to it.
    pub fn channel(self: *Model, name: []const u8, channel_format: Format, components: u8, fill: []const u8) (Error || error{BadChannel})!u32 {
        if (components == 0 or fill.len != picovdb.formatSize(channel_format) * components) return error.BadChannel;
        for (self.file.channels.items, 0..) |*own, i| {
            if (!std.mem.eql(u8, own.name, name)) continue;
            if (own.on != .surface or own.format != channel_format or own.components != components) return error.BadChannel;
            @memcpy(self.fills.items[i], fill);
            return @intCast(CHANNELS + i);
        }
        const like: picovdb.Channel = .{ .grid = 0, .name = name, .on = .surface, .format = channel_format, .components = components };
        try self.file.channels.ensureUnusedCapacity(self.gpa, 1);
        try self.fills.ensureUnusedCapacity(self.gpa, 1);
        try self.changes.ensureUnusedCapacity(self.gpa, 1);
        var own = try like.like(self.gpa, 0, 0);
        errdefer own.deinit(self.gpa);
        const data = try own.data.addManyAsSlice(self.gpa, @as(usize, self.surface.len) * fill.len);
        for (0..self.surface.len) |i| @memcpy(data[i * fill.len ..][0..fill.len], fill);
        var changes: room.Changes = .{};
        errdefer changes.deinit(self.gpa);
        try changes.reserve(self.gpa, data.len);
        changes.all(data.len);
        self.fills.appendAssumeCapacity(try self.gpa.dupe(u8, fill));
        self.file.channels.appendAssumeCapacity(own);
        self.changes.appendAssumeCapacity(changes);
        return @intCast(CHANNELS + self.file.channels.items.len - 1);
    }

    /// An array, or null if there is none with this number. It moves when it
    /// grows, so ask again after each edit.
    pub fn bytesOf(self: *const Model, array: Array) ?[]align(4) u8 {
        return switch (array) {
            .grids => std.mem.sliceAsBytes(self.file.grids.items),
            .roots => std.mem.sliceAsBytes(self.file.roots.items),
            .uppers => std.mem.sliceAsBytes(self.file.uppers.items),
            .lowers => std.mem.sliceAsBytes(self.file.lowers.items),
            .leaves => std.mem.sliceAsBytes(self.file.leaves.items),
            .values => self.file.values.items,
            _ => if (@backingInt(array) < self.changes.items.len) self.file.channels.items[@backingInt(array) - CHANNELS].data.items else null,
        };
    }

    /// Reports what changed in the arrays since the last call. If it fills
    /// `out`, there may be more, for another call.
    pub fn takeChanges(self: *Model, out: []Range) usize {
        var count: usize = 0;
        for (self.changes.items, 0..) |*changes, array| {
            const len = self.bytesOf(@fromBackingInt(@intCast(array))).?.len;
            while (count < out.len) : (count += 1) {
                const part = changes.take(len) orelse break;
                out[count] = .{ .array = @intCast(array), .offset = part.offset, .len = part.len };
            }
        }
        return count;
    }

    /// Reports the regions whose shape changed since the last call, by their
    /// first voxel. If it fills `out`, there may be more, for another call.
    pub fn takeChangedRegions(self: *Model, out: [][3]i32) usize {
        for (out, 0..) |*origin, i| origin.* = (self.changed_regions.pop() orelse return i).key;
        return out.len;
    }

    /// The surface that a model has now, or had when the stroke that hasn't
    /// ended began.
    pub const When = enum { now, before_stroke };

    /// Finds the first surface along a ray, no further than so many voxels. A
    /// ray that starts behind the surface hits where it comes to it. What a
    /// surface index stands for stays in the arrays until the stroke ends.
    pub fn trace(self: *const Model, origin: [3]f32, direction: [3]f32, furthest: f32, when: When) error{BadRay}!?ray.Hit {
        var from: [3]f64 = undefined;
        var along: [3]f64 = undefined;
        for (origin, direction, &from, &along) |o, d, *a, *b| {
            if (!std.math.isFinite(o) or !std.math.isFinite(d)) return error.BadRay;
            a.* = o;
            b.* = d;
        }
        const length = ray.lengthOf(along);
        if (length == 0 or !(furthest >= 0)) return error.BadRay;
        // The surface was never outside of the bounds, as they only grow in a stroke.
        var first: f64 = 0;
        var end: f64 = furthest;
        for (from, &along, self.grid().bounds_min, self.grid().bounds_max) |o, *d, min, max| {
            d.* /= length;
            const a = @as(f64, @floatFromInt(min)) - o;
            const b = @as(f64, @floatFromInt(max)) + 1 - o;
            if (d.* != 0) {
                first = @max(first, @min(a / d.*, b / d.*));
                end = @min(end, @max(a / d.*, b / d.*));
            } else if (a > 0 or b < 0) return null;
        }
        if (first > end) return null;
        var view: View = .{ .model = self, .first = if (when == .now) self.done else self.strokeStart() };
        return ray.trace(&view, from, along, first, end);
    }

    /// The first step of the stroke that hasn't ended, or the next one.
    fn strokeStart(self: *const Model) usize {
        if (!self.in_stroke and !self.splits) return self.done;
        var first = self.done - 1;
        while (self.steps.items[first].goes_on) first -= 1;
        return first;
    }

    /// The voxels before a step, for ray.trace.
    const View = struct {
        model: *const Model,
        first: usize,
        /// The last leaf that was looked at.
        origin: [3]i32 = @splat(1), // none
        slot: SlotOf(*const Leaf) = undefined,

        fn slotAt(self: *View, ijk: [3]i32) SlotOf(*const Leaf) {
            const origin = [3]i32{ ijk[0] & ~@as(i32, 7), ijk[1] & ~@as(i32, 7), ijk[2] & ~@as(i32, 7) };
            if (!std.mem.eql(i32, &origin, &self.origin)) {
                self.origin = origin;
                self.slot = self.model.leafBefore(self.first, origin);
            }
            return self.slot;
        }

        pub fn sizeAt(self: *View, ijk: [3]i32) i32 {
            if (self.slotAt(ijk).node() != null) return 1;
            // A region that a step changed has a node.
            if (self.model.regionAt(regionOf(ijk)).node() != null) return 8;
            return if (self.model.upperAt(ijk) != null) 128 else 4096;
        }

        pub fn surfaceAt(self: *View, ijk: [3]i32) ?u32 {
            return indexIn(self.slotAt(ijk).node().?, ijk, .surface);
        }

        pub fn valueAt(self: *View, ijk: [3]i32) f32 {
            const own = self.model.grid();
            const leaf = switch (self.slotAt(ijk)) {
                .outside => return own.outside,
                .inside => return own.inside,
                .child => |leaf| leaf,
            };
            if (indexIn(leaf, ijk, .active)) |index| return self.model.file.getValue(own, index);
            const n = picovdb.leafCoordToOffset(ijk);
            return if (leaf.words[n >> 5].state >> @intCast(n & 31) & 1 != 0) own.inside else own.outside;
        }
    };

    // The arrays

    fn grid(self: *const Model) *picovdb.Grid {
        return &self.file.grids.items[0];
    }

    fn format(self: *const Model) Format {
        return @fromBackingInt(@intCast(self.grid().format));
    }

    /// No distance is further from zero than this.
    fn band(self: *const Model) f32 {
        return @max(self.grid().outside, -self.grid().inside);
    }

    /// Makes room in arrays that are as a file has them.
    fn start(self: *Model) Error!void {
        const gpa = self.gpa;
        const file = &self.file;
        const size = picovdb.formatSize(self.format());
        const painted = self.grid().colors != NONE;
        const values_end = if (painted) self.grid().colors * 4 / size else file.values.items.len / size;
        const surface_end = if (file.leaves.getLastOrNull()) |last| last.surface_base + picovdb.countWords(&last.words).children else 0;
        for (file.channels.items) |*own| {
            // An index is that of the value, as the grid has nothing before it.
            const before = @as(usize, own.first) * own.size();
            @memset(try own.data.addManyAt(gpa, 0, before), 0);
            own.first = 0;
            try self.fills.ensureUnusedCapacity(gpa, 1);
            const fill = try gpa.alloc(u8, own.size());
            @memset(fill, 0);
            self.fills.appendAssumeCapacity(fill);
        }
        try self.changes.appendNTimes(gpa, .{}, CHANNELS + file.channels.items.len);
        try self.changes.items[@backingInt(Array.grids)].reserve(gpa, @sizeOf(picovdb.Grid));
        self.changes.items[@backingInt(Array.grids)].all(@sizeOf(picovdb.Grid));
        self.lower_count = @intCast(file.lowers.items.len);

        // The runs of a file have no room between them. Here each one starts
        // at a step.
        var ends: [3]u64 = .{ picovdb.VALUES_START, 0, 0 };
        for (file.leaves.items) |*leaf| {
            const counts = picovdb.countWords(&leaf.words);
            ends[0] = std.mem.alignForward(u64, ends[0], self.values.step) + counts.values;
            ends[1] = std.mem.alignForward(u64, ends[1], self.surface.step) + counts.children;
        }
        for (file.lowers.items) |*lower| ends[2] = std.mem.alignForward(u64, ends[2], self.leaves.step) + childCount(lower);
        // A quarter more than there is, so that the first edits needn't grow anything.
        self.values.end = std.math.cast(u32, values_end) orelse return error.GridTooLarge;
        self.surface.end = surface_end;
        try self.layOut(try room.atStep(ends[0] + ends[0] / 4, self.values.step), try room.atStep(ends[1] + ends[1] / 4, self.surface.step), painted);
        try self.growLeaves(try room.atStep(ends[2] + ends[2] / 4, self.leaves.step));
        self.spread(ends);
        try self.growItems(Lower, .lowers, &file.lowers, self.lower_count + self.lower_count / 4 + 1);
        try self.growItems(picovdb.Upper, .uppers, &file.uppers, file.uppers.items.len + 1);
        try self.growItems(picovdb.Root, .roots, &file.roots, file.uppers.items.len);
    }

    /// Moves the runs that a file has to where they are in a model. `ends` is
    /// where the last ones end then.
    fn spread(self: *Model, ends: [3]u64) void {
        const file = &self.file;
        self.values.end = @intCast(std.mem.alignForward(u64, ends[0], self.values.step));
        self.surface.end = @intCast(std.mem.alignForward(u64, ends[1], self.surface.step));
        const size = picovdb.formatSize(self.format());
        // From the last one down, as every run moves up.
        var value = self.values.end;
        var surface = self.surface.end;
        const leaf_count = if (self.lower_count == 0) 0 else file.lowers.items[self.lower_count - 1].leaf_base + childCount(&file.lowers.items[self.lower_count - 1]);
        var i = leaf_count;
        while (i > 0) {
            i -= 1;
            const leaf = &file.leaves.items[i];
            const counts = picovdb.countWords(&leaf.words);
            value -= std.mem.alignForward(u32, counts.values, self.values.step);
            surface -= std.mem.alignForward(u32, counts.children, self.surface.step);
            moveRun(file.values.items, size, leaf.value_base, value, counts.values);
            if (self.grid().colors != NONE) moveRun(file.values.items[@as(usize, self.grid().colors) * 4 ..], 4, leaf.surface_base, surface, counts.children);
            for (file.channels.items) |*own| {
                if (own.on == .active) moveRun(own.data.items, own.size(), leaf.value_base, value, counts.values) else moveRun(own.data.items, own.size(), leaf.surface_base, surface, counts.children);
            }
            leaf.value_base = value;
            leaf.surface_base = surface;
        }
        var end: u32 = @intCast(std.mem.alignForward(u64, ends[2], self.leaves.step));
        _ = self.leaves.take(end);
        i = self.lower_count;
        while (i > 0) {
            i -= 1;
            const lower = &file.lowers.items[i];
            const count = childCount(lower);
            end -= std.mem.alignForward(u32, count, self.leaves.step);
            moveRun(std.mem.sliceAsBytes(file.leaves.items), @sizeOf(Leaf), lower.leaf_base, end, count);
            lower.leaf_base = end;
        }
    }

    fn moveRun(bytes: []u8, size: usize, from: u32, to: u32, count: u32) void {
        @memmove(bytes[to * size ..][0 .. count * size], bytes[from * size ..][0 .. count * size]);
    }

    /// Lets arrays that are nearly full grow, which takes longest where a stroke
    /// has the least time for it. Returns false if all have enough room.
    pub fn makeRoom(self: *Model) Error!bool {
        const values_len = try self.values.roomier();
        const surface_len = try self.surface.roomier();
        const leaves_len = try self.leaves.roomier();
        const lowers = &self.file.lowers;
        const has_lowers = lowers.items.len - self.lower_count >= self.lower_count / 4;
        if (values_len != null or surface_len != null) try self.layOut(values_len orelse self.values.len, surface_len orelse self.surface.len, self.grid().colors != NONE);
        if (leaves_len) |len| try self.growLeaves(len);
        if (!has_lowers) try self.growItems(Lower, .lowers, lowers, 2 * self.lower_count);
        return values_len != null or surface_len != null or leaves_len != null or !has_lowers;
    }

    /// Makes room for this many values and surface voxels. The colors follow
    /// the values.
    fn layOut(self: *Model, values_len: u32, surface_len: u32, painted: bool) Error!void {
        const gpa = self.gpa;
        const size = picovdb.formatSize(self.format());
        const colors = std.mem.alignForward(usize, @as(usize, values_len) * size, 4);
        const len = colors + if (painted) @as(usize, surface_len) * 4 else 0;
        if (len / 4 >= NONE) return error.GridTooLarge;

        try self.values.reserve(gpa, values_len);
        try self.surface.reserve(gpa, surface_len);
        const changes = self.changes.items;
        try changes[@backingInt(Array.values)].reserve(gpa, len);
        for (self.file.channels.items, changes[CHANNELS..]) |*own, *own_changes| {
            const own_len = own.size() * @as(usize, if (own.on == .active) values_len else surface_len);
            try own.data.ensureTotalCapacityPrecise(gpa, own_len);
            try own_changes.reserve(gpa, own_len);
        }
        var values: @FieldType(picovdb.File, "values") = try .initCapacity(gpa, len);

        const old = &self.file.values;
        values.items.len = len;
        const kept = @min(self.values.end * @as(usize, size), old.items.len);
        @memcpy(values.items[0..kept], old.items[0..kept]);
        @memset(values.items[kept..], 0);
        if (self.grid().colors != NONE) {
            const old_colors = old.items[@as(usize, self.grid().colors) * 4 ..];
            const kept_colors = @min(@as(usize, self.surface.end) * 4, old_colors.len);
            @memcpy(values.items[colors..][0..kept_colors], old_colors[0..kept_colors]);
        }
        old.deinit(gpa);
        old.* = values;
        if (painted) self.grid().colors = @intCast(colors / 4);
        self.mark(.grids, 0, 1, @sizeOf(picovdb.Grid));
        changes[@backingInt(Array.values)].all(len);
        for (self.file.channels.items, changes[CHANNELS..]) |*own, *own_changes| {
            const own_len = own.size() * @as(usize, if (own.on == .active) values_len else surface_len);
            if (own_len == own.data.items.len) continue;
            const used = own.data.items.len;
            own.data.items.len = own_len;
            @memset(own.data.items[used..], 0);
            own_changes.all(own_len);
        }
        self.values.grow(values_len);
        self.surface.grow(surface_len);
    }

    fn growLeaves(self: *Model, len: u32) Error!void {
        try self.leaves.reserve(self.gpa, len);
        try self.growItems(Leaf, .leaves, &self.file.leaves, len);
        self.leaves.grow(len);
    }

    fn growItems(self: *Model, comptime T: type, array: Array, items: *std.ArrayList(T), len: usize) Error!void {
        const changes = &self.changes.items[@backingInt(array)];
        try changes.reserve(self.gpa, len * @sizeOf(T));
        const used = items.items.len;
        try items.resize(self.gpa, len);
        @memset(std.mem.sliceAsBytes(items.items[used..]), 0);
        changes.all(len * @sizeOf(T));
    }

    fn takeValues(self: *Model, count: u32) Error!u32 {
        return self.values.take(count) orelse {
            try self.layOut(try self.values.grown(count), self.surface.len, self.grid().colors != NONE);
            return self.values.take(count).?;
        };
    }

    fn takeSurface(self: *Model, count: u32) Error!u32 {
        return self.surface.take(count) orelse {
            try self.layOut(self.values.len, try self.surface.grown(count), self.grid().colors != NONE);
            return self.surface.take(count).?;
        };
    }

    /// Finds a run for the leaves that a lower node has, and for this many. It
    /// is the caller's until moveLeaves, and then too long until it is dropped.
    fn resizeLeaves(self: *Model, index: u32, count: u32) Error!room.Runs.Run {
        const run = runOf(&self.file.lowers.items[index]);
        const most = @max(run.count, count);
        const first = self.leaves.resize(run, most) orelse grown: {
            try self.growLeaves(try self.leaves.grown(most));
            break :grown self.leaves.resize(run, most).?;
        };
        return .{ .start = first, .count = most };
    }

    fn moveLeaves(self: *Model, index: u32, to: room.Runs.Run) void {
        const lower = &self.file.lowers.items[index];
        const run = runOf(lower);
        if (run.start == to.start) return;
        const leaves = self.file.leaves.items;
        @memcpy(leaves[to.start..][0..run.count], leaves[run.start..][0..run.count]);
        self.mark(.leaves, to.start, run.count, @sizeOf(Leaf));
        self.leaves.give(run.start, run.count);
        lower.leaf_base = to.start;
    }

    /// Takes back what a run has more than the leaves of its lower node need,
    /// or all of it if they haven't moved there.
    fn dropLeaves(self: *Model, index: u32, run: room.Runs.Run) void {
        self.leaves.drop(run, runOf(&self.file.lowers.items[index]));
    }

    fn mark(self: *Model, array: Array, first: usize, count: usize, size: usize) void {
        self.changes.items[@backingInt(array)].mark(first * size, count * size);
    }

    fn valuesAs(self: *const Model, comptime f: Format, first: u32, count: u32) []Stored(f) {
        const size = @sizeOf(Stored(f));
        return @alignCast(std.mem.bytesAsSlice(Stored(f), self.file.values.items[@as(usize, first) * size ..][0 .. @as(usize, count) * size]));
    }

    fn colorsAt(self: *const Model, first: u32, count: u32) []picovdb.Color {
        return std.mem.bytesAsSlice(picovdb.Color, self.file.values.items[(@as(usize, self.grid().colors) + first) * 4 ..][0 .. @as(usize, count) * 4]);
    }

    fn markColors(self: *Model, first: u32, count: u32) void {
        self.mark(.values, @as(usize, self.grid().colors) + first, count, 4);
    }

    // The tree

    fn upperAt(self: *const Model, ijk: [3]i32) ?u32 {
        const key = picovdb.coordToKey(ijk);
        for (self.file.roots.items[0..self.grid().upper_count], 0..) |root, i| {
            if (std.mem.eql(u32, &root.key, &key)) return @intCast(i);
        }
        return null;
    }

    /// The lower node of a region, or the side that all of the region is on.
    fn regionAt(self: *const Model, origin: [3]i32) Slot {
        const upper = &self.file.uppers.items[self.upperAt(origin) orelse return .outside];
        return slotIn(&upper.words, upper.lower_base, picovdb.upperCoordToOffset(origin));
    }

    /// Adds lower nodes to regions that have none. The regions after a new one
    /// move, and the leaves in them get a new link to them.
    fn addRegions(self: *Model, origins: []const [3]i32) Error!void {
        if (origins.len == 0) return;
        const file = &self.file;
        const count = self.lower_count + @as(u32, @intCast(origins.len));
        if (file.lowers.items.len < count) try self.growItems(Lower, .lowers, &file.lowers, @max(count, 2 * self.lower_count));
        for (origins) |origin| {
            if (self.upperAt(origin) != null) continue;
            const i = self.grid().upper_count;
            if (file.uppers.items.len == i) {
                try self.growItems(picovdb.Upper, .uppers, &file.uppers, 2 * i);
                try self.growItems(picovdb.Root, .roots, &file.roots, 2 * i);
            }
            file.roots.items[i] = .{ .key = picovdb.coordToKey(origin) };
            file.uppers.items[i] = .{ .lower_base = self.lower_count, .tile_base = 0, .words = @splat(.{ .state = 0, .value = 0, .counts = 0 }) };
            self.grid().upper_count += 1;
            self.mark(.roots, i, 1, @sizeOf(picovdb.Root));
            self.mark(.grids, 0, 1, @sizeOf(picovdb.Grid));
        }

        // From the last one down, as every node moves up.
        var from = self.lower_count;
        var to = count;
        var u = self.grid().upper_count;
        while (u > 0) {
            u -= 1;
            const upper = &file.uppers.items[u];
            var new: picovdb.UpperMask = .empty;
            for (origins) |origin| {
                if (std.mem.eql(u32, &picovdb.coordToKey(origin), &file.roots.items[u].key)) new.set(picovdb.upperCoordToOffset(origin));
            }
            var w = upper.words.len;
            while (w > 0) {
                w -= 1;
                const word = &upper.words[w];
                const old = word.state & word.value;
                var bits = old | new.masks[w];
                while (bits != 0) {
                    const n = 31 - @clz(bits);
                    const bit = @as(u32, 1) << @intCast(n);
                    bits ^= bit;
                    to -= 1;
                    if (old & bit != 0) {
                        from -= 1;
                        if (from == to) continue;
                        file.lowers.items[to] = file.lowers.items[from];
                        self.linkLeaves(to);
                    } else {
                        const state: u32 = if (word.state & bit != 0) ~@as(u32, 0) else 0;
                        file.lowers.items[to] = .{ .leaf_base = 0, .upper = u, .tile_base = 0, .slot = @intCast(w * 32 + n), .words = @splat(.{ .state = state, .value = 0, .counts = 0 }) };
                    }
                    self.mark(.lowers, to, 1, @sizeOf(Lower));
                }
                word.state |= new.masks[w];
                word.value |= new.masks[w];
            }
            upper.lower_base = to;
            _ = countSlots(&upper.words);
            self.mark(.uppers, u, 1, @sizeOf(picovdb.Upper));
        }
        self.lower_count = count;
    }

    /// Tells the leaves of a lower node where it is.
    fn linkLeaves(self: *Model, index: u32) void {
        const lower = &self.file.lowers.items[index];
        const count = childCount(lower);
        if (count == 0 or self.file.leaves.items[lower.leaf_base].lower == index) return;
        for (self.file.leaves.items[lower.leaf_base..][0..count]) |*leaf| leaf.lower = index;
        self.mark(.leaves, lower.leaf_base, count, @sizeOf(Leaf));
    }

    // Edits

    /// The leaves that an edit changes. Nothing is in the tree until commit.
    const Edit = struct {
        regions: std.AutoArrayHashMapUnmanaged([3]i32, Region) = .empty,
        leaves: std.ArrayList(NewLeaf) = .empty,
        /// Dabs near to a region or a leaf.
        near: std.ArrayList(Dab) = .empty,
        /// Regions without a lower node.
        missing: std.ArrayList([3]i32) = .empty,
        /// The leaves to smooth or to move with their values, and what they become.
        area: Area = .{},
        results: std.ArrayList(Result) = .empty,
        /// The leaves that the surface may move to.
        close: std.AutoArrayHashMapUnmanaged([3]i32, LowerMask) = .empty,
        /// The dabs of a move brush, and the new legs of its path.
        swept: std.ArrayList(Dab) = .empty,
        /// The leaves that look for their surface voxels, and where those had
        /// their data. If active voxels have data too, a second part has theirs.
        looks: std.ArrayList(Look) = .empty,
        sources: std.ArrayList([512]u32) = .empty,
        /// The leaves that a region is about to have.
        list: std.ArrayList(Leaf) = .empty,

        fn deinit(self: *Edit, gpa: Allocator) void {
            inline for (comptime std.meta.fieldNames(Edit)) |name| @field(self, name).deinit(gpa);
        }

        fn clear(self: *Edit) void {
            inline for (comptime std.meta.fieldNames(Edit)) |name| @field(self, name).clearRetainingCapacity();
        }

        /// Gives back the memory of a large brush. It has to be cleared before.
        fn release(self: *Edit, gpa: Allocator) void {
            if (@max(self.area.leaves.capacity, self.sources.capacity) < 2048) return;
            self.deinit(gpa);
            self.* = .{};
        }

        /// Marks the leaves at most so many from this one.
        fn markClose(self: *Edit, gpa: Allocator, leaf: [3]i32, steps: i32) Allocator.Error!void {
            var low = leaf;
            var high = leaf;
            for (&low, &high) |*from, *to| {
                from.* -= 8 * steps;
                to.* += 8 * steps;
            }
            var regions: Walk = .init(regionOf(low), regionOf(high), null, 0, 128);
            while (regions.next()) |region| {
                const mask = (try self.close.getOrPutValue(gpa, region, .empty)).value_ptr;
                var first: [3]usize = undefined;
                var last: [3]usize = undefined;
                for (&first, &last, region, low, high) |*from, *to, corner, a, b| {
                    from.* = @intCast(@divExact(@max(a - corner, 0), 8));
                    to.* = @intCast(@divExact(@min(b - corner, 120), 8));
                }
                for (first[0]..last[0] + 1) |x| for (first[1]..last[1] + 1) |y| {
                    const row = x << 8 | y << 4;
                    mask.setRangeValue(.{ .start = row | first[2], .end = (row | last[2]) + 1 }, true);
                };
            }
        }
    };

    const Region = struct {
        /// What the tree has here.
        old: Slot,
        cells: [LowerMask.bit_length]Cell = @splat(.unknown),
        /// The leaves with other values, those whose surface may have changed,
        /// and those that have to be written.
        changed: LowerMask = .empty,
        look: LowerMask = .empty,
        write: LowerMask = .empty,
        /// The node to be, and the run for its leaves.
        words: [128]picovdb.MaskWord = undefined,
        run: ?room.Runs.Run = null,
    };

    /// What a leaf is after the edit.
    const Cell = enum(u32) {
        outside,
        inside,
        /// The same as in the tree.
        unknown = std.math.maxInt(u32),
        /// 2 more than the index of the new leaf.
        _,

        fn of(new_leaf: usize) Cell {
            return @fromBackingInt(@intCast(new_leaf + 2));
        }

        fn leaf(self: Cell) ?u32 {
            return switch (self) {
                .outside, .inside => null,
                .unknown => unreachable,
                _ => @backingInt(self) - 2,
            };
        }
    };

    const NewLeaf = struct {
        planes: Planes,
        /// The voxels that have another value.
        moved: [8]u64 = @splat(0),
        old: ?u32,
        /// If the values, and what the surface voxels have, are in new runs.
        has_values: bool = false,
        has_surface: bool = false,
        record: Leaf,
    };

    /// What a leaf becomes.
    const Result = struct {
        is: enum { same, outside, inside, mixed },
        /// If it is mixed, and how many values it has then.
        new: NewLeaf,
        count: u32,
    };

    /// A new leaf that looks for its surface voxels.
    const Look = struct {
        /// Indices in the edit.
        region: u32,
        leaf: u32,
        slot: u32,
        /// What is at it and up from it: z counts fastest, then y, then x.
        cells: [8]Cell,
        /// If it differs from the leaf in the tree, and if its surface voxels
        /// have other data. How many voxels there are with either.
        is_new: bool = false,
        moves_surface: bool = false,
        counts: picovdb.Counts = undefined,
    };

    /// Which voxels of a leaf are below zero, at or below zero, and stored. One
    /// word per x, with 8 bits per y.
    const Planes = struct {
        negative: [8]u64,
        not_positive: [8]u64,
        stored: [8]u64,

        const outside: Planes = .{ .negative = @splat(0), .not_positive = @splat(0), .stored = @splat(0) };
        const inside: Planes = .{ .negative = @splat(~@as(u64, 0)), .not_positive = @splat(~@as(u64, 0)), .stored = @splat(0) };
    };

    /// Where a leaf is, for a visitor of eachLeaf.
    const Place = struct {
        region: [3]i32,
        slot: u32,
        origin: [3]i32,
        old: Slot,
        /// From the middle of the leaf to the nearest dab.
        distance: f32,
        near: []const Dab,
    };

    /// Calls the visitor for each leaf that has voxels closer to a dab than
    /// `reach`, and maybe for some others.
    fn eachLeaf(self: *Model, dabs: []const Dab, reach: f32, visitor: anytype) !void {
        const near = &self.edit.near;
        var regions = self.regionsNear(dabs, reach, visitor.wants(.outside));
        while (regions.next()) |region| {
            const old = self.regionAt(region);
            if (old.node() == null and !visitor.wants(old)) continue;
            try self.findNear(region, dabs, reach);
            const first, const last = nodesNear(near.items, reach, 3) orelse continue;
            var leaves: Walk = .init(first, last, region, 16, 8);
            while (leaves.next()) |leaf| {
                const slot = picovdb.lowerCoordToOffset(leaf);
                const old_leaf = self.leafIn(old, slot);
                if (!visitor.wants(old_leaf)) continue;
                const distance = nearest(1, near.items, middleOf(leaf, 8))[0];
                if (distance >= reach + LEAF_RADIUS) continue;
                try visitor.visit(self, .{ .region = region, .slot = slot, .origin = leaf, .old = old_leaf, .distance = distance, .near = near.items });
            }
        }
    }

    /// The regions that may have voxels this near to a dab: all of them, or
    /// only those of the upper nodes.
    fn regionsNear(self: *const Model, dabs: []const Dab, reach: f32, everywhere: bool) Walk {
        const none: Walk = .{ .first = @splat(0), .last = @splat(-1), .at = @splat(0), .size = 128 };
        const low, const high = nodesNear(dabs, reach, 7) orelse return none;
        var walk: Walk = .{ .first = low, .last = high, .at = low, .size = 128 };
        if (everywhere) return walk;
        var box: picovdb.Box = .empty;
        for (self.file.roots.items[0..self.grid().upper_count]) |*root| {
            const upper = picovdb.keyToCoord(root.key);
            box.add(upper, .{ upper[0] + 4095, upper[1] + 4095, upper[2] + 4095 });
        }
        for (&walk.first, &walk.last, box.min, box.max) |*from, *to, min, max| {
            from.* = @max(from.*, min);
            to.* = @min(to.*, max);
        }
        walk.at = walk.first;
        return walk;
    }

    /// Keeps the dabs that may have voxels of a region this near.
    fn findNear(self: *Model, region: [3]i32, dabs: []const Dab, reach: f32) Error!void {
        const near = &self.edit.near;
        near.clearRetainingCapacity();
        for (dabs) |dab| {
            if (dab.distance(1, middleOf(region, 128))[0] < reach + 63.5 * @sqrt(3.0) + 0.1) try near.append(self.gpa, dab);
        }
    }

    /// What the tree has at a leaf.
    fn leafAt(self: *const Model, leaf: [3]i32) Slot {
        return self.leafIn(self.regionAt(leaf), picovdb.lowerCoordToOffset(leaf));
    }

    /// What a region has in a slot.
    fn leafIn(self: *const Model, region: Slot, slot: u32) Slot {
        const lower = &self.file.lowers.items[region.node() orelse return region];
        return slotIn(&lower.words, lower.leaf_base, slot);
    }

    /// The index of a region in the edit, which it joins if it isn't there.
    fn editRegion(self: *Model, origin: [3]i32) Error!usize {
        const entry = try self.edit.regions.getOrPut(self.gpa, origin);
        if (!entry.found_existing) entry.value_ptr.* = .{ .old = self.regionAt(origin) };
        return entry.index;
    }

    /// Gives the leaves near a dab new values.
    fn Reshape(comptime f: Format) type {
        return struct {
            is_add: bool,
            codec: Codec(f),

            fn wants(self: @This(), old: Slot) bool {
                return old != @as(std.meta.Tag(Slot), if (self.is_add) .inside else .outside);
            }

            fn visit(self: @This(), model: *Model, at: Place) !void {
                if (at.distance <= -(model.band() + LEAF_RADIUS)) {
                    const index = try model.editRegion(at.region);
                    const region = &model.edit.regions.values()[index];
                    region.cells[at.slot] = if (self.is_add) .inside else .outside;
                    region.changed.set(at.slot);
                    return;
                }
                const Eight = @Vector(8, f32);
                var before: [512]f32 = undefined;
                var after: [512]f32 = undefined;
                self.codec.unpackSlot(model, at.old, &before);
                for (0..64) |row| {
                    const z: Eight = .{ 0, 1, 2, 3, 4, 5, 6, 7 };
                    const distance = nearest(8, at.near, .{
                        @splat(@floatFromInt(at.origin[0] + @as(i32, @intCast(row / 8)))),
                        @splat(@floatFromInt(at.origin[1] + @as(i32, @intCast(row % 8)))),
                        @as(Eight, @splat(@floatFromInt(at.origin[2]))) + z,
                    });
                    const old: Eight = before[row * 8 ..][0..8].*;
                    after[row * 8 ..][0..8].* = if (self.is_add) lesser(8, old, distance) else greater(8, old, -distance);
                }
                var stored: [512]Stored(f) = undefined;
                const result = packLeaf(f, self.codec, at.old, &before, &after, false, &stored);
                try model.setLeaf(f, at.region, at.slot, &result, &stored);
            }
        };
    }

    /// Puts the leaves with values near the dabs in the area: those that may have
    /// voxels nearer than `reach`, and those next to one that has.
    fn findLeaves(self: *Model, dabs: []const Dab, reach: f32, is_work: bool) Error!void {
        const gpa = self.gpa;
        const area = &self.edit.area;
        const near = &self.edit.near;
        const further = reach + 8 * @sqrt(3.0);
        const first, const last = nodesNear(dabs, reach + 8, 3) orelse return;
        var regions = self.regionsNear(dabs, reach + 8, false);
        while (regions.next()) |region| {
            const old = self.regionAt(region);
            if (old.node() == null) continue;
            try self.findNear(region, dabs, further);
            if (near.items.len == 0) continue;
            const index = try area.regionOf(gpa, region);
            var leaves: Walk = .init(first, last, region, 16, 8);
            while (leaves.next()) |leaf| {
                const slot = picovdb.lowerCoordToOffset(leaf);
                switch (self.leafIn(old, slot)) {
                    .outside => area.blocks.items[index][slot] = Area.OUTSIDE,
                    .inside => area.blocks.items[index][slot] = Area.INSIDE,
                    .child => {
                        const distance = nearest(1, near.items, middleOf(leaf, 8))[0];
                        if (distance < further + LEAF_RADIUS) try area.add(gpa, leaf, is_work and distance < reach + LEAF_RADIUS);
                    },
                }
            }
        }
    }

    /// The blocks around a leaf of the area. All others are on one side, or too
    /// far from the dabs to matter.
    fn blocksAround(self: *const Model, place: *const Area.Place) [27]u32 {
        var blocks = self.edit.area.around(place);
        for (&blocks, 0..) |*block, n| {
            if (block.* == Area.NOTHING) block.* = if (self.leafAt(Area.nextTo(place.leaf, n)) == .inside) Area.INSIDE else Area.OUTSIDE;
        }
        return blocks;
    }

    /// Smooths the leaves near the dabs.
    fn smoothSurface(self: *Model, comptime f: Format, strength: f32, dabs: []const Dab) Error!void {
        const Read = struct {
            model: *Model,
            codec: Codec(f),

            pub fn run(own: @This(), _: usize, first: usize, end: usize) void {
                const area = &own.model.edit.area;
                for (area.leaves.items[first..end], first..) |*place, i| {
                    const values = &area.values.items[i];
                    own.codec.unpackSlot(own.model, own.model.leafAt(place.leaf), values);
                    if (place.is_work) place.around = own.model.blocksAround(place) else area.next.items[i] = values.*;
                }
            }
        };
        const gpa = self.gpa;
        const area = &self.edit.area;
        const codec: Codec(f) = .init(self.grid());
        try self.findLeaves(dabs, smooth.REACH, true);
        // The surface may come into a leaf that is on one side so far.
        var region: ?u32 = null;
        for (0..area.leaves.items.len) |i| {
            const place = area.leaves.items[i]; // a copy, as there may be more
            if (place.region != region) {
                region = place.region;
                try self.findNear(area.regions.keys()[place.region], dabs, smooth.REACH + 16);
            }
            for (area.around(&place), 0..) |block, n| {
                if (block < Area.INSIDE) continue;
                const leaf = Area.nextTo(place.leaf, n);
                if (nearest(1, self.edit.near.items, middleOf(leaf, 8))[0] < smooth.REACH + LEAF_RADIUS) try area.add(gpa, leaf, true);
            }
        }
        try area.reserve(gpa);
        try area.listWork(gpa);
        self.jobs.each(area.leaves.items.len, Area.PART, Read{ .model = self, .codec = codec });
        area.smooth(self.jobs, dabs, strength, codec.outside, codec.inside);
        try self.setLeaves(f, codec, false);
    }

    /// Goes on along the dabs, and returns how far, or null if they go nowhere.
    fn followPath(self: *Model, strength: f32, dabs: []const Dab) (Error || error{BadDab})!?f32 {
        var length: f32 = 0;
        for (dabs) |*dab| {
            if (!try self.path.add(self.gpa, dab, strength)) return error.BadDab;
            length += move.lengthOf(dab);
        }
        return if (length > 0 and strength > 0) length else null;
    }

    /// Moves the leaves near the dabs, which the path has already.
    fn moveSurface(self: *Model, comptime f: Format, dabs: []const Dab, length: f32) Error!void {
        const Sample = struct {
            model: *Model,
            codec: Codec(f),
            dabs: []const Dab,

            pub fn run(own: @This(), _: usize, first: usize, end: usize) void {
                const area = &own.model.edit.area;
                var source: PastValues(f) = .init(own.model, own.codec);
                for (area.leaves.items[first..end], first..) |*place, i| {
                    const values = &area.values.items[i];
                    const slot = own.model.leafAt(place.leaf);
                    own.codec.unpackSlot(own.model, slot, values);
                    if (place.is_work) place.is_work = own.model.moveLeaf(f, &source, place.leaf, own.dabs, values, &area.rest.items[i]);
                    place.is_mixed = slot.node() != null or (place.is_work and !std.mem.allEqual(f32, values, if (slot == .inside) own.codec.inside else own.codec.outside));
                    area.next.items[i] = values.*;
                }
            }
        };
        // The passes take a surface into the leaves next to it, but not further.
        const Border = struct {
            model: *Model,

            pub fn run(own: @This(), _: usize, first: usize, end: usize) void {
                const places = own.model.edit.area.leaves.items;
                for (places[first..end]) |*place| {
                    if (!place.is_work) continue;
                    place.around = own.model.blocksAround(place);
                    place.is_work = for (place.around) |block| {
                        if (block < Area.INSIDE and places[block].is_mixed) break true;
                    } else false;
                }
            }
        };
        const gpa = self.gpa;
        const area = &self.edit.area;
        const codec: Codec(f) = .init(self.grid());
        try self.findPast(f, codec, dabs);
        try self.findLeaves(dabs, 0, false);
        // Only voxels under the brush change, and only this near to the surface.
        try self.findClose(dabs, length + move.PASSES);
        const first, const last = nodesNear(dabs, 0, 3).?;
        for (self.edit.close.keys(), self.edit.close.values()) |region, *close| {
            try self.findNear(region, dabs, 0);
            if (self.edit.near.items.len == 0) continue;
            const index = try area.regionOf(gpa, region);
            var leaves: Walk = .init(first, last, region, 16, 8);
            while (leaves.next()) |leaf| {
                const slot = picovdb.lowerCoordToOffset(leaf);
                if (!close.isSet(slot) or nearest(1, self.edit.near.items, middleOf(leaf, 8))[0] >= LEAF_RADIUS) continue;
                const block = area.blocks.items[index][slot];
                if (block < Area.INSIDE) area.leaves.items[block].is_work = true else try area.add(gpa, leaf, true);
            }
        }
        try area.reserve(gpa);
        self.jobs.each(area.leaves.items.len, 4, Sample{ .model = self, .codec = codec, .dabs = dabs });
        self.jobs.each(area.leaves.items.len, 64, Border{ .model = self });
        try area.listWork(gpa);
        area.passes(self.jobs, move.step, codec.outside, codec.inside);
        const has_data = self.hasPaint() or self.hasChannel(.active);
        try self.setLeaves(f, codec, has_data);
    }

    /// Marks the leaves that a surface near the dabs is this near to.
    fn findClose(self: *Model, dabs: []const Dab, reach: f32) Error!void {
        const gpa = self.gpa;
        const edit = &self.edit;
        const steps: i32 = @intFromFloat(@ceil(reach / 8));
        // Further than this it takes longer to find them than to look at all.
        const is_far = steps > 4;
        const away = 128 * @as(i32, @intFromFloat(@ceil(reach / 128)));
        const first, const last = nodesNear(dabs, reach + 8, 3) orelse return;
        var regions = self.regionsNear(dabs, reach + 8, false);
        while (regions.next()) |region| {
            const old = self.regionAt(region);
            if (old.node() == null) continue;
            if (is_far) {
                var around: Walk = .init(.{ region[0] - away, region[1] - away, region[2] - away }, .{ region[0] + away, region[1] + away, region[2] + away }, null, 0, 128);
                while (around.next()) |other| try edit.close.put(gpa, other, .full);
                continue;
            }
            const furthest = 8 * @sqrt(3.0) * @as(f32, @floatFromInt(steps)) + LEAF_RADIUS;
            try self.findNear(region, dabs, furthest);
            if (edit.near.items.len == 0) continue;
            var leaves: Walk = .init(first, last, region, 16, 8);
            while (leaves.next()) |leaf| {
                if (self.leafIn(old, picovdb.lowerCoordToOffset(leaf)).node() == null) continue;
                if (nearest(1, edit.near.items, middleOf(leaf, 8))[0] < furthest) try edit.markClose(gpa, leaf, steps);
            }
        }
    }

    /// Unpacks what was near the new legs of the path before it. No voxel under
    /// the dabs has its value from anywhere else.
    fn findPast(self: *Model, comptime f: Format, codec: Codec(f), dabs: []const Dab) Error!void {
        const Unpack = struct {
            model: *Model,
            codec: Codec(f),
            known: usize,

            pub fn run(own: @This(), _: usize, first: usize, end: usize) void {
                const past = &own.model.past;
                for (past.leaves.items[own.known..][first..end], past.values.items[own.known..][first..end]) |*place, *values| {
                    own.codec.unpack(own.model, own.model.pastLeaf(place.leaf).node().?, values);
                }
            }
        };
        const gpa = self.gpa;
        const past = &self.past;
        const swept = &self.edit.swept;
        const known = past.leaves.items.len;
        try swept.appendSlice(gpa, dabs);
        try self.path.takeNew(gpa, swept);
        const first, const last = nodesNear(swept.items, move.STENCIL, 3) orelse return;
        var regions = self.regionsNear(swept.items, move.STENCIL, false);
        while (regions.next()) |region| {
            try self.findNear(region, swept.items, move.STENCIL);
            if (self.edit.near.items.len == 0) continue;
            const index = try past.regionOf(gpa, region);
            var leaves: Walk = .init(first, last, region, 16, 8);
            while (leaves.next()) |leaf| {
                const block = &past.blocks.items[index][picovdb.lowerCoordToOffset(leaf)];
                if (block.* != Area.NOTHING) continue;
                switch (self.pastLeaf(leaf)) {
                    .outside => block.* = Area.OUTSIDE,
                    .inside => block.* = Area.INSIDE,
                    .child => if (nearest(1, self.edit.near.items, middleOf(leaf, 8))[0] < move.STENCIL + LEAF_RADIUS) try past.add(gpa, leaf, false),
                }
            }
        }
        try past.values.resize(gpa, past.leaves.items.len);
        self.jobs.each(past.leaves.items.len - known, Area.PART, Unpack{ .model = self, .codec = codec, .known = known });
    }

    /// Takes the values of the voxels under the brush from before the path.
    /// Returns false if there are none.
    fn moveLeaf(self: *const Model, comptime f: Format, source: *PastValues(f), leaf: [3]i32, dabs: []const Dab, values: *smooth.Block, shares: *smooth.Block) bool {
        var buffer: [16]Dab = undefined;
        const near = smooth.dabsNear(dabs, leaf, 0, &buffer);
        const none: [8]bool = @splat(false);
        var under: [64][8]bool = @splat(none);
        var points: [64][3][8]f32 = undefined;
        var low: [3]f32 = @splat(std.math.inf(f32));
        var high: [3]f32 = @splat(-std.math.inf(f32));
        shares.* = @splat(0);
        for (&under, &points, 0..) |*is_under, *from, row| {
            const z: @Vector(8, f32) = .{ 0, 1, 2, 3, 4, 5, 6, 7 };
            const at = [3]@Vector(8, f32){
                @splat(@floatFromInt(leaf[0] + @as(i32, @intCast(row / 8)))),
                @splat(@floatFromInt(leaf[1] + @as(i32, @intCast(row % 8)))),
                @as(@Vector(8, f32), @splat(@floatFromInt(leaf[2]))) + z,
            };
            is_under.* = nearest(8, near, at) < @as(@Vector(8, f32), @splat(0));
            if (std.meta.eql(is_under.*, none)) continue;
            const back = self.path.trace(8, at);
            for (from, &low, &high, back.at) |*to, *least, *most, axis| {
                to.* = axis;
                least.* = @min(least.*, @reduce(.Min, axis));
                most.* = @max(most.*, @reduce(.Max, axis));
            }
            const share: [8]f32 = move.shareOf(8, back.stretch);
            for (shares[row * 8 ..][0..8], share, is_under.*) |*to, v, is| to.* = if (is) v else 0;
        }
        if (low[0] > high[0]) return false;

        // All that move.valueAt reads. Most leaves are far from the surface.
        const side = source.find(.{ floorOf(low[0]) - 1, floorOf(low[1]) - 1, floorOf(low[2]) - 1 }, .{ floorOf(high[0]) + 2, floorOf(high[1]) + 2, floorOf(high[2]) + 2 });
        for (&under, &points, 0..) |*is_under, *from, row| {
            for (values[row * 8 ..][0..8], is_under, 0..) |*value, is, i| {
                if (is) value.* = side orelse move.valueAt(source, .{ from[0][i], from[1][i], from[2][i] }, source.codec.outside, source.codec.inside);
            }
        }
        return true;
    }

    /// Values from before the path, for move.valueAt.
    fn PastValues(comptime f: Format) type {
        return struct {
            past: *const Area,
            codec: Codec(f),
            /// The values at hand: where the first one is, and how many there
            /// are along each axis.
            first: [3]i32 = @splat(0),
            size: [3]i32 = @splat(0),
            values: [SIDE * SIDE * SIDE]f32 = undefined,

            const Self = @This();
            /// Enough for a leaf, unless its voxels came from far apart.
            const SIDE = 24;

            fn init(model: *const Model, codec: Codec(f)) Self {
                return .{ .past = &model.past, .codec = codec };
            }

            pub fn rowsAt(self: *Self, first: [3]i32) Rows {
                const is_here = for (first, self.first, self.size) |v, from, size| {
                    if (v < from or v + 4 > from + size) break false;
                } else true;
                if (!is_here) if (self.find(first, .{ first[0] + 3, first[1] + 3, first[2] + 3 })) |side| {
                    for (0..16) |row| self.values[(row / 4 * SIDE + row % 4) * SIDE ..][0..4].* = @splat(side);
                };
                var at: usize = 0;
                for (first, self.first) |v, from| at = at * SIDE + @as(usize, @intCast(v - from));
                return .{ .values = self.values[at..] };
            }

            /// Takes the values of a box at hand, if they aren't too many.
            /// Returns the value of all of them if there is only one.
            fn find(self: *Self, low: [3]i32, high: [3]i32) ?f32 {
                self.first = low;
                self.size = @splat(0);
                for (low, high) |a, b| if (b - a >= SIDE) return null;
                for (&self.size, low, high) |*size, a, b| size.* = b - a + 1;
                var leaves: Walk = .init(leafOrigin(low), leafOrigin(high), null, 0, 8);
                const side = self.past.blockAt(leaves.at);
                if (side == Area.OUTSIDE or side == Area.INSIDE) {
                    while (leaves.next()) |leaf| {
                        if (self.past.blockAt(leaf) != side) break;
                    } else return self.sideOf(side);
                    leaves.at = leaves.first;
                }
                while (leaves.next()) |leaf| {
                    const block = self.past.blockAt(leaf);
                    var from: [3]usize = undefined;
                    var to: [3]usize = undefined;
                    var count: [3]usize = undefined;
                    for (&from, &to, &count, leaf, low, high) |*a, *b, *c, v, least, most| {
                        a.* = @intCast(@max(least - v, 0));
                        b.* = @intCast(@max(v - least, 0));
                        c.* = @intCast(@min(most, v + 7) - @max(least, v) + 1);
                    }
                    for (0..count[0]) |x| for (0..count[1]) |y| {
                        const row = self.values[((to[0] + x) * SIDE + to[1] + y) * SIDE + to[2] ..][0..count[2]];
                        // The box has some corners that no point reads.
                        if (block >= Area.INSIDE) {
                            @memset(row, self.sideOf(block));
                        } else {
                            @memcpy(row, self.past.values.items[block][((from[0] + x) * 8 + from[1] + y) * 8 + from[2] ..][0..count[2]]);
                        }
                    };
                }
                return null;
            }

            fn sideOf(self: *const Self, block: u32) f32 {
                return if (block == Area.INSIDE) self.codec.inside else self.codec.outside;
            }

            const Rows = struct {
                values: []const f32,

                /// Four voxels along z.
                pub inline fn row(self: Rows, x: usize, y: usize) @Vector(4, f32) {
                    return self.values[(x * SIDE + y) * SIDE ..][0..4].*;
                }
            };
        };
    }

    /// What was at a leaf before the path.
    fn pastLeaf(self: *const Model, leaf: [3]i32) SlotOf(*const Leaf) {
        return self.leafBefore(self.done - @intFromBool(self.in_stroke), leaf);
    }

    /// What was at a leaf before a step that is done, or now for the next one.
    fn leafBefore(self: *const Model, first: usize, leaf: [3]i32) SlotOf(*const Leaf) {
        const region = regionOf(leaf);
        const slot = picovdb.lowerCoordToOffset(leaf);
        for (self.steps.items[first..self.done]) |*step| {
            if (step.regions.getPtr(region)) |kept| if (kept.find(slot)) |found| return found;
        }
        return switch (self.leafIn(self.regionAt(region), slot)) {
            .outside => .outside,
            .inside => .inside,
            .child => |index| .{ .child = &self.file.leaves.items[index] },
        };
    }

    /// The data that voxels had before the path, for move.sourceOf.
    const PastData = struct {
        model: *const Model,
        /// The leaf that was looked up last. The next voxel is mostly in it too.
        origin: [3]i32,
        leaf: ?*const Leaf,

        fn init(model: *const Model, ijk: [3]i32) PastData {
            const origin = leafOrigin(ijk);
            return .{ .model = model, .origin = origin, .leaf = model.pastLeaf(origin).node() };
        }

        pub fn indexAt(self: *PastData, ijk: [3]i32, on: picovdb.Voxels) ?u32 {
            const origin = leafOrigin(ijk);
            if (!std.mem.eql(i32, &origin, &self.origin)) self.* = .init(self.model, ijk);
            return indexIn(self.leaf orelse return null, ijk, on);
        }
    };

    /// Puts what the passes made of the leaves in the edit. Those that have a
    /// leaf already are written even if all values stay the same, if `always` is set.
    fn setLeaves(self: *Model, comptime f: Format, codec: Codec(f), always: bool) Error!void {
        const Pack = struct {
            model: *Model,
            codec: Codec(f),
            always: bool,

            pub fn run(own: @This(), _: usize, first: usize, end: usize) void {
                const edit = &own.model.edit;
                for (edit.area.work.items[first..end], edit.results.items[first..end]) |block, *result| {
                    const old = own.model.leafAt(edit.area.leaves.items[block].leaf);
                    var before: [512]f32 = undefined;
                    own.codec.unpackSlot(own.model, old, &before);
                    result.* = packLeaf(f, own.codec, old, &before, &edit.area.values.items[block], own.always and old.node() != null, storedIn(edit, block));
                }
            }

            /// The passes are done with this block.
            fn storedIn(edit: *Edit, block: u32) *[512]Stored(f) {
                return @ptrCast(&edit.area.next.items[block]);
            }
        };
        const edit = &self.edit;
        try edit.results.resize(self.gpa, edit.area.work.items.len);
        self.jobs.each(edit.results.items.len, Area.PART, Pack{ .model = self, .codec = codec, .always = always });
        for (edit.area.work.items, edit.results.items) |block, *result| {
            const leaf = edit.area.leaves.items[block].leaf;
            try self.setLeaf(f, regionOf(leaf), picovdb.lowerCoordToOffset(leaf), result, Pack.storedIn(edit, block));
        }
    }

    /// What a leaf becomes with other values, which go to `out` as they are
    /// stored. It is the same if none of them differs, unless `always` is set.
    fn packLeaf(comptime f: Format, codec: Codec(f), old: Slot, before: *const [512]f32, after: *const [512]f32, always: bool, out: *[512]Stored(f)) Result {
        const Eight = @Vector(8, f32);
        const outside: Eight = @splat(codec.outside);
        const inside: Eight = @splat(codec.inside);
        var new: NewLeaf = .{ .planes = undefined, .old = old.node(), .record = undefined };
        var any_moved: u64 = 0;
        var count: u32 = 0;
        for (0..8) |x| {
            var negative: u64 = 0;
            var not_positive: u64 = 0;
            var stored: u64 = 0;
            var moved: u64 = 0;
            for (0..8) |y| {
                const n = x * 64 + y * 8;
                const was: Eight = before[n..][0..8].*;
                const is: Eight = after[n..][0..8].*;
                const values: [8]Stored(f) = codec.store(8, is);
                // What a shader will read.
                const seen = codec.load(8, values);
                const is_out = bitsOf(is >= outside) | bitsOf(seen >= outside);
                const is_in = (bitsOf(is <= inside) | bitsOf(seen <= inside)) & ~is_out;
                const is_stored = ~(is_out | is_in);
                const shift: u6 = @intCast(y * 8);
                negative |= @as(u64, is_in | (is_stored & bitsOf(seen < @as(Eight, @splat(0))))) << shift;
                not_positive |= @as(u64, is_in | (is_stored & bitsOf(seen <= @as(Eight, @splat(0))))) << shift;
                stored |= @as(u64, is_stored) << shift;
                moved |= @as(u64, (is_out & bitsOf(was != outside)) | (is_in & bitsOf(was != inside)) | (is_stored & bitsOf(was != seen))) << shift;
                if (is_stored == 0xff) {
                    out[count..][0..8].* = values;
                    count += 8;
                    continue;
                }
                var bits = is_stored;
                while (bits != 0) : (bits &= bits - 1) {
                    out[count] = values[@ctz(bits)];
                    count += 1;
                }
            }
            new.planes.negative[x] = negative;
            new.planes.not_positive[x] = not_positive;
            new.planes.stored[x] = stored;
            new.moved[x] = moved;
            any_moved |= moved;
        }
        const side = new.planes.negative[0];
        const is_one_side = count == 0 and (side == 0 or side == ~@as(u64, 0)) and std.mem.allEqual(u64, &new.planes.negative, side);
        return .{
            .is = if (any_moved == 0 and !always) .same else if (!is_one_side) .mixed else if (side == 0) .outside else .inside,
            .new = new,
            .count = count,
        };
    }

    /// Puts what a leaf becomes in the edit, with the values that it stores.
    fn setLeaf(self: *Model, comptime f: Format, region_origin: [3]i32, slot: u32, result: *const Result, values: *const [512]Stored(f)) Error!void {
        if (result.is == .same) return;
        const index = try self.editRegion(region_origin);
        const region = &self.edit.regions.values()[index];
        region.cells[slot] = switch (result.is) {
            .same => unreachable,
            .outside => .outside,
            .inside => .inside,
            .mixed => mixed: {
                const new = try self.edit.leaves.addOne(self.gpa);
                new.* = result.new;
                new.record.value_base = try self.takeValues(result.count);
                new.has_values = true;
                @memcpy(self.valuesAs(f, new.record.value_base, result.count), values[0..result.count]);
                self.mark(.values, new.record.value_base, result.count, @sizeOf(Stored(f)));
                break :mixed .of(self.edit.leaves.items.len - 1);
            },
        };
        region.changed.set(slot);
    }

    /// Finds the surface voxels of the changed leaves. A voxel looks at its
    /// neighbors one up on each axis, so the leaves below look again too.
    fn resurface(self: *Model, comptime f: Format, brush: Brush, dabs: []const Dab) Error!void {
        const edit = &self.edit;
        const codec: Codec(f) = .init(self.grid());
        for (0..edit.regions.count()) |r| {
            const changed = edit.regions.values()[r].changed;
            var slots = changed.iterator(.{});
            while (slots.next()) |slot| {
                const origin = picovdb.slotOrigin(edit.regions.keys()[r], @intCast(slot), 3, 4);
                for (0..8) |corner| {
                    const below = picovdb.slotOrigin(.{ origin[0] - 8, origin[1] - 8, origin[2] - 8 }, @intCast(corner), 3, 1);
                    const region = try self.editedRegionOf(below, r); // the regions may move
                    edit.regions.values()[region].look.set(picovdb.lowerCoordToOffset(below));
                }
            }
        }
        for (0..edit.regions.count()) |r| {
            const look = edit.regions.values()[r].look;
            var slots = look.iterator(.{});
            while (slots.next()) |slot| {
                const origin = picovdb.slotOrigin(edit.regions.keys()[r], @intCast(slot), 3, 4);
                const index = (try self.cellAt(f, codec, r, @intCast(slot))).leaf() orelse continue;
                var cells: [8]Cell = undefined;
                for (&cells, 0..) |*cell, corner| {
                    const at = picovdb.slotOrigin(origin, @intCast(corner), 3, 1);
                    cell.* = try self.cellAt(f, codec, try self.editedRegionOf(at, r), picovdb.lowerCoordToOffset(at));
                }
                try edit.looks.append(self.gpa, .{ .region = @intCast(r), .leaf = index, .slot = @intCast(slot), .cells = cells });
            }
        }
        const count = edit.looks.items.len;
        if (count == 0) return;
        if (brush.color[3] > 0 and self.grid().colors == NONE) try self.layOut(self.values.len, self.surface.len, true);

        const new_leaves: NewRecords(f) = .{ .model = self, .codec = codec, .brush = brush, .dabs = dabs, .has_paint = self.hasPaint(), .has_active = self.hasChannel(.active) };
        try edit.sources.resize(self.gpa, count * (1 + @as(usize, @intFromBool(new_leaves.has_active))));
        self.jobs.each(count, 8, new_leaves);
        for (edit.looks.items) |*look| {
            if (!look.is_new) continue;
            const new = &edit.leaves.items[look.leaf];
            if (look.moves_surface) {
                new.record.surface_base = try self.takeSurface(look.counts.children);
                new.has_surface = true;
                self.markData(.surface, new.record.surface_base, look.counts.children);
            }
            if (new.has_values) self.markData(.active, new.record.value_base, look.counts.values);
            edit.regions.values()[look.region].write.set(look.slot);
        }
        if (new_leaves.has_paint or new_leaves.has_active) self.jobs.each(count, 16, MoveData{ .model = self, .color = brush.color });
    }

    /// Copies the data of voxels to the runs of the new leaves.
    const MoveData = struct {
        model: *Model,
        color: picovdb.Color,

        pub fn run(self: MoveData, _: usize, first: usize, end: usize) void {
            const edit = &self.model.edit;
            const count = edit.looks.items.len;
            for (edit.looks.items[first..end], first..) |*look, i| {
                if (!look.is_new) continue;
                const new = &edit.leaves.items[look.leaf];
                if (look.moves_surface) self.model.copyData(.surface, edit.sources.items[i][0..look.counts.children], new.record.surface_base, self.color);
                if (new.has_values and edit.sources.items.len > count) self.model.copyData(.active, edit.sources.items[count + i][0..look.counts.values], new.record.value_base, self.color);
            }
        }
    };

    /// The region that holds a leaf. It is mostly the one with index r.
    fn editedRegionOf(self: *Model, leaf: [3]i32, r: usize) Error!usize {
        const origin = regionOf(leaf);
        return if (std.mem.eql(i32, &origin, &self.edit.regions.keys()[r])) r else self.editRegion(origin);
    }

    /// What a leaf is after the edit, with its planes.
    fn cellAt(self: *Model, comptime f: Format, codec: Codec(f), r: usize, slot: u32) Error!Cell {
        const region = &self.edit.regions.values()[r];
        const cell = &region.cells[slot];
        if (cell.* != .unknown) return cell.*;
        switch (self.leafIn(region.old, slot)) {
            .outside => cell.* = .outside,
            .inside => cell.* = .inside,
            .child => |leaf| {
                cell.* = .of(self.edit.leaves.items.len);
                try self.edit.leaves.append(self.gpa, .{ .planes = codec.planesOf(self, &self.file.leaves.items[leaf]), .old = leaf, .record = undefined });
            },
        }
        return cell.*;
    }

    /// Makes the records of new leaves, and finds where their voxels had their
    /// data. The runs for that data are still to be taken.
    fn NewRecords(comptime f: Format) type {
        return struct {
            model: *Model,
            codec: Codec(f),
            brush: Brush,
            dabs: []const Dab,
            has_paint: bool,
            has_active: bool,

            pub fn run(self: @This(), _: usize, first: usize, end: usize) void {
                const edit = &self.model.edit;
                const count = edit.looks.items.len;
                for (edit.looks.items[first..end], first..) |*look, i| {
                    self.make(look, &edit.sources.items[i], if (self.has_active) &edit.sources.items[count + i] else null);
                }
            }

            fn make(self: @This(), look: *Look, of_surface: *[512]u32, of_active: ?*[512]u32) void {
                const model = self.model;
                const edit = &model.edit;
                const new = &edit.leaves.items[look.leaf];
                const origin = picovdb.slotOrigin(edit.regions.keys()[look.region], look.slot, 3, 4);
                var negative: [8]*const [8]u64 = undefined;
                var not_positive: [8]*const [8]u64 = undefined;
                for (look.cells, &negative, &not_positive) |cell, *a, *b| {
                    const planes = if (cell.leaf()) |i| &edit.leaves.items[i].planes else if (cell == .inside) &Planes.inside else &Planes.outside;
                    a.* = &planes.negative;
                    b.* = &planes.not_positive;
                }
                var surface: [8]u64 = undefined;
                for (&surface, new.planes.stored, 0..) |*plane, stored, x| plane.* = stored & (crossing(&negative, x) | crossing(&not_positive, x));

                const old = if (new.old) |leaf| &model.file.leaves.items[leaf] else null;
                const was: [8]u64 = if (old) |leaf| surfaceOf(leaf) else @splat(0);
                const same_surface = std.mem.eql(u64, &was, &surface);
                look.is_new = new.has_values or !same_surface;
                if (!look.is_new) return;

                // New surface has the paint of the brush. So has a voxel that was
                // on the surface before, if the brush gave it its value and the
                // surface of the brush passes through its cell.
                var painted: [8]u64 = undefined;
                for (&painted, surface, was) |*plane, now, before| plane.* = now & ~before;
                // A leaf under a move brush always has new values.
                const is_moved = self.brush.kind == .move and new.has_values;
                var buffer: [16]Dab = undefined;
                const near = smooth.dabsNear(self.dabs, origin, 2, &buffer);
                if (!self.brush.keepsPaint() and self.has_paint) {
                    for (&painted, surface, was, new.moved, 0..) |*plane, now, before, moved, x| {
                        var bits = now & before & moved;
                        while (bits != 0) : (bits &= bits - 1) {
                            if (passesThrough(near, picovdb.slotOrigin(origin, @intCast(x * 64 + @ctz(bits)), 0, 3))) plane.* |= bits & -%bits;
                        }
                    }
                }

                const record = &new.record;
                record.slot = look.slot;
                if (!new.has_values) record.value_base = old.?.value_base;
                var counts: picovdb.Counts = .{ .children = 0, .values = 0 };
                for (&record.words, 0..) |*word, w| {
                    const shift: u6 = @intCast(w % 2 * 32);
                    const stored: u32 = @truncate(new.planes.stored[w / 2] >> shift);
                    const below: u32 = @truncate(new.planes.negative[w / 2] >> shift);
                    const on_surface: u32 = @truncate(surface[w / 2] >> shift);
                    word.* = .{ .state = (below & ~stored) | on_surface, .value = stored, .counts = counts.children << 16 | counts.values };
                    counts.children += @popCount(on_surface);
                    counts.values += @popCount(stored);
                }
                look.counts = counts;
                record.surface_base = if (old) |leaf| leaf.surface_base else 0;
                look.moves_surface = !same_surface or !std.mem.allEqual(u64, &painted, 0) or (is_moved and self.has_paint);

                var values: smooth.Block = undefined;
                if (is_moved) self.codec.unpackPlanes(model, new, &values);
                if (look.moves_surface and self.has_paint) {
                    findSources(of_surface, &surface, &was, &painted, record.surface_base);
                    if (is_moved) model.findMovedSources(of_surface, &surface, near, origin, &values, .surface);
                    if (self.brush.keepsPaint()) model.findNearSources(of_surface, &surface, origin, .surface);
                }
                if (new.has_values) if (of_active) |from| {
                    const had: [8]u64 = if (old) |leaf| storedOf(leaf) else @splat(0);
                    findSources(from, &new.planes.stored, &had, &@as([8]u64, @splat(0)), if (old) |leaf| leaf.value_base else 0);
                    if (is_moved) model.findMovedSources(from, &new.planes.stored, near, origin, &values, .active);
                    if (self.brush.keepsPaint()) model.findNearSources(from, &new.planes.stored, origin, .active);
                };
            }
        };
    }

    /// Finds where the voxels of a leaf under a move brush had their data
    /// before the path. If nothing near there had any, they keep what they have.
    fn findMovedSources(self: *const Model, from: *[512]u32, now: *const [8]u64, near: []const Dab, origin: [3]i32, values: *const smooth.Block, on: picovdb.Voxels) void {
        var points: [3][512]f32 = @splat(@splat(0));
        var which: [512]*u32 = undefined;
        var count: usize = 0;
        var next: usize = 0;
        for (now, 0..) |plane, x| {
            var bits = plane;
            while (bits != 0) : (bits &= bits - 1) {
                const n = x * 64 + @ctz(bits);
                const at = pointOf(picovdb.slotOrigin(origin, @intCast(n), 0, 3));
                const own = &from[next];
                next += 1;
                if (nearest(1, near, at)[0] >= 0) continue;
                const offset: [3]f32 = if (on == .surface) move.surfaceIn(values, n) else @splat(0);
                for (&points, at, offset) |*axis, v, add| axis[count] = v[0] + add;
                which[count] = own;
                count += 1;
            }
        }
        var data: PastData = .init(self, origin);
        var i: usize = 0;
        while (i < count) : (i += 8) {
            const back = self.path.trace(8, .{ points[0][i..][0..8].*, points[1][i..][0..8].*, points[2][i..][0..8].* }).at;
            const before = [3][8]f32{ back[0], back[1], back[2] };
            for (which[i..@min(i + 8, count)], 0..) |own, k| {
                if (move.sourceOf(&data, .{ before[0][k], before[1][k], before[2][k] }, on)) |index| own.* = index;
            }
        }
    }

    /// Finds a source for the voxels of a leaf that have none.
    fn findNearSources(self: *const Model, from: *[512]u32, now: *const [8]u64, origin: [3]i32, on: picovdb.Voxels) void {
        var accessor: picovdb.Accessor = .init(&self.file, self.grid());
        var count: usize = 0;
        for (now, 0..) |plane, x| {
            var bits = plane;
            while (bits != 0) : (bits &= bits - 1) {
                if (from[count] == NONE) from[count] = nearestSource(&accessor, picovdb.slotOrigin(origin, @intCast(x * 64 + @ctz(bits)), 0, 3), on);
                count += 1;
            }
        }
    }

    /// If surface voxels have anything besides the shape.
    fn hasPaint(self: *const Model) bool {
        return self.grid().colors != NONE or self.hasChannel(.surface);
    }

    fn hasChannel(self: *const Model, on: picovdb.Voxels) bool {
        for (self.file.channels.items) |*own| if (own.on == on) return true;
        return false;
    }

    /// Copies the data of voxels to a run. NONE stands for a new one.
    fn copyData(self: *Model, on: picovdb.Voxels, from: []const u32, to: u32, new: picovdb.Color) void {
        if (on == .surface and self.grid().colors != NONE) {
            const all = self.colorsAt(0, self.surface.len);
            for (all[to..][0..from.len], from) |*own, source| own.* = if (source == NONE) new else all[source];
        }
        for (self.file.channels.items, self.fills.items) |*own, fill| {
            if (own.on != on) continue;
            for (from, to..) |source, i| @memcpy(own.run(@intCast(i), 1), if (source == NONE) fill else own.run(source, 1));
        }
    }

    fn markData(self: *Model, on: picovdb.Voxels, first: u32, count: u32) void {
        if (on == .surface and self.grid().colors != NONE) self.markColors(first, count);
        for (self.file.channels.items, CHANNELS..) |*own, array| {
            if (own.on == on) self.mark(@fromBackingInt(@intCast(array)), first, count, own.size());
        }
    }

    /// Paints the surface voxels near a dab.
    const Paint = struct {
        color: picovdb.Color,

        fn wants(_: Paint, old: Slot) bool {
            return old.node() != null;
        }

        fn visit(self: Paint, model: *Model, at: Place) !void {
            const leaf = at.old.node().?;
            const old = model.file.leaves.items[leaf]; // a copy, as the array may grow
            const surface = surfaceOf(&old);
            const count = picovdb.countWords(&old.words).children;
            var colors: [512]picovdb.Color = undefined;
            var any = false;
            var i: u32 = 0;
            for (surface, 0..) |plane, x| {
                var bits = plane;
                while (bits != 0) : (bits &= bits - 1) {
                    const ijk = picovdb.slotOrigin(at.origin, @intCast(x * 64 + @ctz(bits)), 0, 3);
                    const below = if (model.grid().colors == NONE) @as(picovdb.Color, @splat(0)) else model.colorsAt(old.surface_base + i, 1)[0];
                    // The edge of a dab fades over one voxel.
                    const cover = std.math.clamp(0.5 - nearest(1, at.near, pointOf(ijk))[0], 0, 1);
                    colors[i] = if (cover > 0) color.over(below, self.color, cover) else below;
                    any = any or !std.mem.eql(u8, &colors[i], &below);
                    i += 1;
                }
            }
            if (!any) return;

            if (model.grid().colors == NONE) try model.layOut(model.values.len, model.surface.len, true);
            const region = try model.editRegion(at.region);
            try model.edit.leaves.ensureUnusedCapacity(model.gpa, 1);
            var new: NewLeaf = .{ .planes = undefined, .old = leaf, .has_surface = true, .record = old };
            new.record.surface_base = try model.takeSurface(count);
            var from: [512]u32 = undefined;
            for (from[0..count], old.surface_base..) |*source, k| source.* = @intCast(k);
            model.copyData(.surface, from[0..count], new.record.surface_base, undefined);
            model.markData(.surface, new.record.surface_base, count);
            @memcpy(model.colorsAt(new.record.surface_base, count), colors[0..count]);
            model.edit.regions.values()[region].cells[at.slot] = .of(model.edit.leaves.items.len);
            model.edit.regions.values()[region].write.set(at.slot);
            model.edit.leaves.appendAssumeCapacity(new);
        }
    };

    /// Gives back what an edit took, after an error.
    fn abandon(self: *Model) void {
        for (self.edit.leaves.items) |*new| {
            if (new.has_values) {
                var count: u32 = 0;
                for (new.planes.stored) |plane| count += @popCount(plane);
                self.values.give(new.record.value_base, count);
            }
            if (new.has_surface) self.surface.give(new.record.surface_base, picovdb.countWords(&new.record.words).children);
        }
        for (self.edit.regions.keys(), self.edit.regions.values()) |origin, *region| {
            if (region.run) |run| self.dropLeaves(self.regionAt(origin).node().?, run);
        }
    }

    /// Puts the edit in the tree.
    fn commit(self: *Model, is_shape: bool) Error!void {
        const gpa = self.gpa;
        const regions = &self.edit.regions;
        var count: usize = 0;
        for (regions.keys(), regions.values()) |origin, *region| {
            region.write.setUnion(region.changed);
            if (region.write.findFirstSet() == null) continue;
            count += 1;
            if (region.old.node() == null) try self.edit.missing.append(gpa, origin);
        }
        if (count == 0) return;

        try self.steps.ensureUnusedCapacity(gpa, 1);
        var new_step: Step = .{ .goes_on = self.splits, .bounds = .{ .min = self.grid().bounds_min, .max = self.grid().bounds_max } };
        errdefer new_step.deinit(gpa);
        const open_step = if (self.in_stroke) &self.steps.items[self.done - 1] else &new_step;
        try open_step.regions.ensureUnusedCapacity(gpa, count);
        try self.changed_regions.ensureUnusedCapacity(gpa, count);
        try self.addRegions(self.edit.missing.items);
        for (regions.keys(), regions.values()) |origin, *region| {
            if (region.write.findFirstSet() == null) continue;
            const index = self.regionAt(origin).node().?;
            region.words = self.file.lowers.items[index].words;
            var slots = region.write.iterator(.{});
            while (slots.next()) |slot| {
                const word = &region.words[slot >> 5];
                const bit = @as(u32, 1) << @intCast(slot & 31);
                const cell = region.cells[slot];
                const is_leaf = cell.leaf() != null;
                word.value = if (is_leaf) word.value | bit else word.value & ~bit;
                word.state = if (is_leaf or cell == .inside) word.state | bit else word.state & ~bit;
            }
            const leaf_count = countSlots(&region.words);
            try self.edit.list.ensureTotalCapacity(gpa, leaf_count);
            const kept = open_step.regions.getOrPutAssumeCapacity(origin);
            if (!kept.found_existing) kept.value_ptr.* = .{ .words = self.file.lowers.items[index].words };
            try kept.value_ptr.reserve(gpa, &region.write);
            region.run = try self.resizeLeaves(index, leaf_count);
        }

        // Nothing fails from here on.
        if (!self.in_stroke) {
            while (self.steps.items.len > self.done) self.forget(self.steps.items.len - 1);
            self.steps.appendAssumeCapacity(new_step);
            self.done += 1;
            self.in_stroke = true;
            self.splits = false;
        }
        const step = &self.steps.items[self.done - 1];
        step.is_shape = step.is_shape or is_shape;
        var bounds: picovdb.Box = if (self.grid().bounds_min[0] <= self.grid().bounds_max[0]) .{ .min = self.grid().bounds_min, .max = self.grid().bounds_max } else .empty;
        for (regions.keys(), regions.values()) |origin, *region| {
            if (region.write.findFirstSet() == null) continue;
            self.writeRegion(step, origin, region, &bounds);
            if (is_shape) self.changed_regions.putAssumeCapacity(origin, {});
        }
        if (bounds.min[0] <= bounds.max[0]) self.setBounds(bounds);
    }

    fn setBounds(self: *Model, bounds: picovdb.Box) void {
        self.grid().bounds_min = bounds.min;
        self.grid().bounds_max = bounds.max;
        self.mark(.grids, 0, 1, @sizeOf(picovdb.Grid));
    }

    fn writeRegion(self: *Model, step: *Step, origin: [3]i32, region: *const Region, bounds: *picovdb.Box) void {
        const index = self.regionAt(origin).node().?;
        const lower = &self.file.lowers.items[index];
        self.moveLeaves(index, region.run.?);
        const kept = step.regions.getPtr(origin).?;
        self.keep(kept, lower, &region.write);
        var slots = region.write.iterator(.{});
        while (slots.next()) |slot| {
            const after = if (region.cells[slot].leaf()) |new| &self.edit.leaves.items[new].record else null;
            if (after) |leaf| bounds.addLeaf(picovdb.slotOrigin(origin, @intCast(slot), 3, 4), leaf);
            // The step may still need what the leaf has, and the new one may have it too.
            if (self.leafOf(lower, @intCast(slot))) |before| self.giveLeaf(before, .{ after, kept.find(@intCast(slot)).?.node() });
        }
        self.listLeaves(index, &region.words, &region.write, NewLeaves{ .edit = &self.edit, .region = region });
        self.putLeaves(index, &region.words);
        self.dropLeaves(index, region.run.?);
    }

    /// The leaves of an edit, for listLeaves.
    const NewLeaves = struct {
        edit: *const Edit,
        region: *const Region,

        fn leafAt(self: NewLeaves, slot: u32) *const Leaf {
            return &self.edit.leaves.items[self.region.cells[slot].leaf().?].record;
        }
    };

    /// Lists the leaves that a region is about to have: those of `source` in
    /// the slots that changed, and its own in the others.
    fn listLeaves(self: *Model, index: u32, words: *const [128]picovdb.MaskWord, changed: *const LowerMask, source: anytype) void {
        const list = &self.edit.list;
        list.clearRetainingCapacity();
        const lower = &self.file.lowers.items[index];
        const leaves = self.file.leaves.items[lower.leaf_base..][0..childCount(lower)];
        for (words, &lower.words, changed.masks, 0..) |word, old, change, w| {
            var bits = word.state & word.value;
            while (bits != 0) : (bits &= bits - 1) {
                const bit = bits & -%bits;
                const leaf = list.addOneAssumeCapacity();
                leaf.* = if (change & bit != 0) source.leafAt(@intCast(w * 32 + @ctz(bits))).* else leaves[(old.counts >> 16) + @popCount(old.state & old.value & (bit - 1))];
                leaf.lower = index;
            }
        }
    }

    /// Gives a region the leaves of the list.
    fn putLeaves(self: *Model, index: u32, words: *const [128]picovdb.MaskWord) void {
        const lower = &self.file.lowers.items[index];
        const list = self.edit.list.items;
        lower.words = words.*;
        self.mark(.lowers, index, 1, @sizeOf(Lower));
        for (self.file.leaves.items[lower.leaf_base..][0..list.len], list, lower.leaf_base..) |*to, *from, i| {
            if (std.mem.eql(u8, std.mem.asBytes(to), std.mem.asBytes(from))) continue;
            to.* = from.*;
            self.mark(.leaves, i, 1, @sizeOf(Leaf));
        }
    }

    /// The leaf of a lower node in a slot, if it has one.
    fn leafOf(self: *const Model, lower: *const Lower, slot: u32) ?*const Leaf {
        return &self.file.leaves.items[slotIn(&lower.words, lower.leaf_base, slot).node() orelse return null];
    }

    /// Takes back the values and surface voxels of a leaf that none of the others has.
    fn giveLeaf(self: *Model, leaf: *const Leaf, others: [2]?*const Leaf) void {
        const counts = picovdb.countWords(&leaf.words);
        const a = sharedOf(leaf, others[0]);
        const b = sharedOf(leaf, others[1]);
        if (!a.values and !b.values) self.values.give(leaf.value_base, counts.values);
        if (!a.surface and !b.surface) self.surface.give(leaf.surface_base, counts.children);
    }

    /// What two versions of a leaf both have. The base of an empty run says nothing.
    fn sharedOf(leaf: *const Leaf, maybe: ?*const Leaf) struct { values: bool, surface: bool } {
        const other = maybe orelse return .{ .values = false, .surface = false };
        const counts = picovdb.countWords(&other.words);
        return .{
            .values = counts.values > 0 and other.value_base == leaf.value_base,
            .surface = counts.children > 0 and other.surface_base == leaf.surface_base,
        };
    }

    // Undo

    const Step = struct {
        /// What the step changed.
        regions: std.AutoArrayHashMapUnmanaged([3]i32, Kept) = .empty,
        bounds: picovdb.Box,
        /// If it did more than paint.
        is_shape: bool = false,
        /// If it is of the same stroke as the one before it, and goes with it.
        goes_on: bool,
        /// Bytes that only the step needs, once it has ended.
        size: usize = 0,

        fn deinit(self: *Step, gpa: Allocator) void {
            for (self.regions.values()) |*kept| kept.leaves.deinit(gpa);
            self.regions.deinit(gpa);
        }
    };

    /// What a region doesn't have now: the slots that a step changed as they
    /// were before it, or as they were after it once the step is undone.
    const Kept = struct {
        /// All slots of the region. The counts are those of `leaves`.
        words: [128]picovdb.MaskWord,
        changed: LowerMask = .empty,
        /// The leaves in the slots that changed, in order.
        leaves: std.ArrayList(KeptLeaf) = .empty,

        /// Makes room for more slots, also for the leaves that they have on
        /// the other side of the step.
        fn reserve(self: *Kept, gpa: Allocator, slots: *const LowerMask) Allocator.Error!void {
            try self.leaves.ensureTotalCapacityPrecise(gpa, self.changed.unionWith(slots.*).count());
        }

        /// What was in a slot, or null if the step didn't change it.
        fn find(self: *const Kept, slot: u32) ?SlotOf(*const Leaf) {
            if (!self.changed.isSet(slot)) return null;
            return switch (slotIn(&self.words, 0, slot)) {
                .outside => .outside,
                .inside => .inside,
                .child => .{ .child = &self.leaves.items[self.indexOf(slot)].leaf },
            };
        }

        fn indexOf(self: *const Kept, slot: u32) usize {
            const word = self.words[slot >> 5];
            return word.counts + @popCount(word.state & word.value & self.changed.masks[slot >> 5] & ((@as(u32, 1) << @intCast(slot & 31)) - 1));
        }

        /// For listLeaves.
        fn leafAt(self: *const Kept, slot: u32) *const Leaf {
            return &self.leaves.items[self.indexOf(slot)].leaf;
        }
    };

    const KeptLeaf = struct {
        leaf: Leaf,
        /// If the version of the leaf on the other side of the step has other
        /// values, and other data of surface voxels. Known once the step has ended.
        has_values: bool = false,
        has_surface: bool = false,
    };

    /// Adds what a region has in some slots, but not in those that changed before.
    fn keep(self: *const Model, kept: *Kept, lower: *const Lower, slots: *const LowerMask) void {
        const before = kept.changed;
        var from = kept.leaves.items.len;
        kept.changed.setUnion(slots.*);
        var to: u32 = 0;
        for (&kept.words, kept.changed.masks) |*word, changed| {
            word.counts = to;
            to += @popCount(word.state & word.value & changed);
        }
        kept.leaves.items.len = to;
        // From the last one down, as they move up.
        var changed = kept.changed.iterator(.{ .direction = .reverse });
        while (changed.next()) |slot| {
            const word = kept.words[slot >> 5];
            if (word.state & word.value & @as(u32, 1) << @intCast(slot & 31) == 0) continue;
            to -= 1;
            if (before.isSet(slot)) {
                from -= 1;
                kept.leaves.items[to] = kept.leaves.items[from];
            } else kept.leaves.items[to] = .{ .leaf = self.leafOf(lower, @intCast(slot)).?.* };
        }
    }

    /// Undoes or redoes steps until this many are done, or none of them.
    fn goTo(self: *Model, done: usize) Error!void {
        const gpa = self.gpa;
        // Each region gets one run for all the leaves that it has on the way.
        var runs: std.AutoArrayHashMapUnmanaged(u32, room.Runs.Run) = .empty;
        defer runs.deinit(gpa);
        var most: u32 = 0;
        for (self.steps.items[@min(self.done, done)..@max(self.done, done)]) |*step| {
            for (step.regions.keys(), step.regions.values()) |origin, *kept| {
                const run = try runs.getOrPutValue(gpa, self.regionAt(origin).node().?, .{ .start = 0, .count = 0 });
                run.value_ptr.count = @max(run.value_ptr.count, countOf(&kept.words));
                most = @max(most, run.value_ptr.count);
            }
        }
        try self.edit.list.ensureTotalCapacity(gpa, most);
        try self.changed_regions.ensureUnusedCapacity(gpa, runs.count());
        {
            var count: usize = 0;
            errdefer for (runs.keys()[0..count], runs.values()[0..count]) |index, run| self.dropLeaves(index, run);
            for (runs.keys(), runs.values()) |index, *run| {
                run.* = try self.resizeLeaves(index, run.count);
                count += 1;
            }
        }

        // Nothing fails from here on.
        for (runs.keys(), runs.values()) |index, run| self.moveLeaves(index, run);
        while (self.done > done) {
            self.done -= 1;
            self.exchange(self.done);
        }
        while (self.done < done) : (self.done += 1) self.exchange(self.done);
        for (runs.keys(), runs.values()) |index, run| self.dropLeaves(index, run);
    }

    /// Undoes or redoes a step. It must be next to the current state.
    fn exchange(self: *Model, index: usize) void {
        const step = &self.steps.items[index];
        const bounds: picovdb.Box = .{ .min = self.grid().bounds_min, .max = self.grid().bounds_max };
        self.setBounds(step.bounds);
        step.bounds = bounds;
        for (step.regions.keys(), step.regions.values()) |origin, *kept| {
            const i = self.regionAt(origin).node().?;
            const lower = &self.file.lowers.items[i];
            var words = kept.words;
            _ = countSlots(&words);
            const changed = kept.changed;
            self.listLeaves(i, &words, &changed, kept);
            kept.words = lower.words;
            kept.changed = .empty;
            kept.leaves.clearRetainingCapacity();
            self.keep(kept, lower, &changed);
            self.putLeaves(i, &words);
            if (step.is_shape) self.changed_regions.putAssumeCapacity(origin, {});
        }
        self.kept -= step.size;
        self.measure(step);
    }

    /// Finds what a step needs for itself. It must be next to the current state.
    fn measure(self: *Model, step: *Step) void {
        var per_value: usize = picovdb.formatSize(self.format());
        var per_surface: usize = if (self.grid().colors == NONE) 0 else @sizeOf(picovdb.Color);
        for (self.file.channels.items) |*own| {
            const to = if (own.on == .active) &per_value else &per_surface;
            to.* += own.size();
        }
        step.size = 0;
        for (step.regions.keys(), step.regions.values()) |origin, *kept| {
            const lower = &self.file.lowers.items[self.regionAt(origin).node().?];
            step.size += @sizeOf(Kept) + kept.leaves.items.len * @sizeOf(KeptLeaf);
            for (kept.leaves.items) |*own| {
                const counts = picovdb.countWords(&own.leaf.words);
                const shared = sharedOf(&own.leaf, self.leafOf(lower, own.leaf.slot));
                own.has_values = !shared.values;
                own.has_surface = !shared.surface;
                if (own.has_values) step.size += counts.values * per_value;
                if (own.has_surface) step.size += counts.children * per_surface;
            }
        }
        self.kept += step.size;
    }

    fn trim(self: *Model) void {
        if (self.in_stroke or self.splits) return;
        while (self.kept > self.undo_limit) {
            if (self.done > 0) {
                self.forget(0);
                self.done -= 1;
                self.dropped += 1;
                while (self.done > 0 and self.steps.items[0].goes_on) : (self.done -= 1) self.forget(0);
            } else while (true) {
                const goes_on = self.steps.getLast().goes_on;
                self.forget(self.steps.items.len - 1);
                if (!goes_on) break;
            }
        }
    }

    /// Drops the first or the last step, and takes back what only it needs.
    fn forget(self: *Model, index: usize) void {
        var step = self.steps.orderedRemove(index);
        for (step.regions.values()) |*kept| {
            for (kept.leaves.items) |*own| {
                const counts = picovdb.countWords(&own.leaf.words);
                if (own.has_values) self.values.give(own.leaf.value_base, counts.values);
                if (own.has_surface) self.surface.give(own.leaf.surface_base, counts.children);
            }
        }
        self.kept -= step.size;
        step.deinit(self.gpa);
    }
};

/// From the middle of a leaf to its furthest voxels, and a little more.
const LEAF_RADIUS = 3.5 * @sqrt(3.0) + 0.01;

/// What a node has in a slot. No slot of a model has a constant value.
fn SlotOf(comptime Child: type) type {
    return union(enum) {
        outside,
        inside,
        child: Child,

        fn node(self: @This()) ?Child {
            return switch (self) {
                .child => |child| child,
                else => null,
            };
        }
    };
}

const Slot = SlotOf(u32);

fn slotIn(words: []const picovdb.MaskWord, base: u32, slot: u32) Slot {
    const word = words[slot >> 5];
    const bit = @as(u32, 1) << @intCast(slot & 31);
    if (word.value & bit == 0) return if (word.state & bit != 0) .inside else .outside;
    return .{ .child = base + (word.counts >> 16) + @popCount(word.value & word.state & (bit - 1)) };
}

/// The index of a voxel of a leaf among those with a value or on the surface,
/// or null if it is not one of them.
fn indexIn(leaf: *const Leaf, ijk: [3]i32, on: picovdb.Voxels) ?u32 {
    const n = picovdb.leafCoordToOffset(ijk);
    const word = leaf.words[n >> 5];
    const bit = @as(u32, 1) << @intCast(n & 31);
    const own = if (on == .surface) word.value & word.state else word.value;
    if (own & bit == 0) return null;
    const before = if (on == .surface) leaf.surface_base + (word.counts >> 16) else leaf.value_base + (word.counts & 0xffff);
    return before + @popCount(own & (bit - 1));
}

fn childCount(lower: *const Lower) u32 {
    return picovdb.countWords(&lower.words).children;
}

fn runOf(lower: *const Lower) room.Runs.Run {
    return .{ .start = lower.leaf_base, .count = childCount(lower) };
}

/// How many children the words of a node have, whatever their counts are.
fn countOf(words: []const picovdb.MaskWord) u32 {
    var children: u32 = 0;
    for (words) |word| children += @popCount(word.state & word.value);
    return children;
}

/// Counts the children of an upper or lower node.
fn countSlots(words: []picovdb.MaskWord) u32 {
    var children: u32 = 0;
    for (words) |*word| {
        word.counts = children << 16;
        children += @popCount(word.state & word.value);
    }
    return children;
}

fn storedOf(leaf: *const Leaf) [8]u64 {
    var planes: [8]u64 = undefined;
    for (&planes, 0..) |*plane, x| plane.* = leaf.words[2 * x].value | @as(u64, leaf.words[2 * x + 1].value) << 32;
    return planes;
}

fn surfaceOf(leaf: *const Leaf) [8]u64 {
    var planes: [8]u64 = undefined;
    for (&planes, 0..) |*plane, x| {
        const a = leaf.words[2 * x];
        const b = leaf.words[2 * x + 1];
        plane.* = (a.state & a.value) | @as(u64, b.state & b.value) << 32;
    }
    return planes;
}

/// The neighbor that a voxel gets its data from as the surface moves to it: the
/// one most along the slope, so that paint doesn't creep along the surface.
fn nearestSource(accessor: *picovdb.Accessor, ijk: [3]i32, on: picovdb.Voxels) u32 {
    var slope: [3]f32 = undefined;
    for (&slope, 0..) |*to, axis| {
        var at = ijk;
        at[axis] += 1;
        const above = accessor.getValue(at);
        at[axis] -= 2;
        to.* = above - accessor.getValue(at);
    }
    const steepness = slope[0] * slope[0] + slope[1] * slope[1] + slope[2] * slope[2];
    var source: u32 = NONE;
    var least = std.math.inf(f32);
    for (0..27) |n| {
        const at = picovdb.slotOrigin(.{ ijk[0] - 1, ijk[1] - 1, ijk[2] - 1 }, @intCast(n / 9 * 16 + n / 3 % 3 * 4 + n % 3), 0, 2);
        const index = accessor.get(at).index;
        const own = switch (on) {
            .surface => accessor.surfaceIndex() orelse continue,
            .active => if (index > 1) index else continue,
            _ => unreachable,
        };
        var length: f32 = 0;
        var along: f32 = 0;
        for (at, ijk, slope) |v, from, rise| {
            const away: f32 = @floatFromInt(v - from);
            length += away * away;
            along += away * rise;
        }
        // Squared, how far it is off the slope. Of two on it the nearer one counts.
        const off = length * (1.01 * steepness + 0.01) - along * along;
        if (off < least) {
            least = off;
            source = own;
        }
    }
    return source;
}

/// Values of a format as distances, and back.
fn Codec(comptime f: Format) type {
    return struct {
        values: picovdb.Values,
        min: f32,
        scale: f32,
        outside: f32,
        inside: f32,

        const Self = @This();

        fn init(grid: *const picovdb.Grid) Self {
            return .{ .values = .of(grid), .min = grid.value_min, .scale = grid.value_scale, .outside = grid.outside, .inside = grid.inside };
        }

        fn store(self: *const Self, comptime n: comptime_int, values: @Vector(n, f32)) @Vector(n, Stored(f)) {
            // Floats can hold more than the band. Integers stop at its ends.
            return self.values.store(f, n, lesser(n, greater(n, values, @splat(self.inside)), @splat(self.outside)));
        }

        fn load(self: *const Self, comptime n: comptime_int, stored: @Vector(n, Stored(f))) @Vector(n, f32) {
            const Many = @Vector(n, f32);
            const values: Many = if (@typeInfo(Stored(f)) == .float) @floatCast(stored) else @floatFromInt(stored);
            return @as(Many, @splat(self.min)) + values * @as(Many, @splat(self.scale));
        }

        /// All values of a slot of a lower node.
        fn unpackSlot(self: *const Self, model: *const Model, slot: Slot, out: *[512]f32) void {
            switch (slot) {
                .outside => out.* = @splat(self.outside),
                .inside => out.* = @splat(self.inside),
                .child => |leaf| self.unpack(model, &model.file.leaves.items[leaf], out),
            }
        }

        /// All values of a leaf.
        fn unpack(self: *const Self, model: *const Model, leaf: *const Leaf, out: *[512]f32) void {
            const stored = model.valuesAs(f, leaf.value_base, picovdb.countWords(&leaf.words).values);
            var next: usize = 0;
            for (leaf.words, 0..) |word, w| {
                for (0..4) |y| {
                    const row = out[w * 32 + y * 8 ..][0..8];
                    const state: u8 = @truncate(word.state >> @intCast(y * 8));
                    var bits: u8 = @truncate(word.value >> @intCast(y * 8));
                    // Most rows have all values or none.
                    if (bits == 0xff) {
                        row.* = self.load(8, stored[next..][0..8].*);
                        next += 8;
                        continue;
                    }
                    row.* = @select(f32, @as(@Vector(8, bool), @bitCast(state)), @as(@Vector(8, f32), @splat(self.inside)), @as(@Vector(8, f32), @splat(self.outside)));
                    while (bits != 0) : (bits &= bits - 1) {
                        row[@ctz(bits)] = self.load(1, .{stored[next]})[0];
                        next += 1;
                    }
                }
            }
        }

        /// All values of a new leaf.
        fn unpackPlanes(self: *const Self, model: *const Model, leaf: *const Model.NewLeaf, out: *[512]f32) void {
            var next = leaf.record.value_base;
            for (leaf.planes.stored, leaf.planes.negative, 0..) |stored, negative, x| {
                for (out[x * 64 ..][0..64], 0..) |*value, n| value.* = if (negative >> @intCast(n) & 1 != 0) self.inside else self.outside;
                var bits = stored;
                while (bits != 0) : (bits &= bits - 1) {
                    out[x * 64 + @ctz(bits)] = self.load(1, model.valuesAs(f, next, 1)[0..1].*)[0];
                    next += 1;
                }
            }
        }

        fn planesOf(self: *const Self, model: *const Model, leaf: *const Leaf) Model.Planes {
            const stored = model.valuesAs(f, leaf.value_base, picovdb.countWords(&leaf.words).values);
            var planes: Model.Planes = .{ .negative = undefined, .not_positive = undefined, .stored = storedOf(leaf) };
            var next: usize = 0;
            for (0..8) |x| {
                const state = leaf.words[2 * x].state | @as(u64, leaf.words[2 * x + 1].state) << 32;
                var negative = state & ~planes.stored[x];
                var not_positive = negative;
                var bits = planes.stored[x];
                while (bits != 0) : (bits &= bits - 1) {
                    const value = self.load(1, .{stored[next]})[0];
                    next += 1;
                    if (value < 0) negative |= bits & -%bits;
                    if (value <= 0) not_positive |= bits & -%bits;
                }
                planes.negative[x] = negative;
                planes.not_positive[x] = not_positive;
            }
            return planes;
        }
    };
}

fn bitsOf(values: @Vector(8, bool)) u8 {
    return @bitCast(values);
}

/// The voxels of a plane whose eight corners are not all alike, from a bit per
/// voxel of the leaf and its neighbors one up: z counts fastest, then y, then x.
fn crossing(near: *const [8]*const [8]u64, plane: usize) u64 {
    const last_z = 0x8080808080808080;
    var all: u64 = ~@as(u64, 0);
    var any: u64 = 0;
    for (0..2) |dx| {
        const at = (plane + dx) & 7;
        const leaves = near[(plane + dx) / 8 * 4 ..][0..4];
        const here = leaves[0][at];
        const up_y = here >> 8 | leaves[2][at] << 56;
        const above_z = leaves[1][at];
        const above_yz = above_z >> 8 | leaves[3][at] << 56;
        for ([_][2]u64{ .{ here, above_z }, .{ up_y, above_yz } }) |row| {
            const up_z = (row[0] >> 1 & ~@as(u64, last_z)) | (row[1] << 7 & last_z);
            all &= row[0] & up_z;
            any |= row[0] | up_z;
        }
    }
    return any & ~all;
}

/// Where each voxel of `now` had its data: from `base` on for those of `was`
/// in order, or NONE for those that weren't there or are in `new`.
fn findSources(out: *[512]u32, now: *const [8]u64, was: *const [8]u64, new: *const [8]u64, base: u32) void {
    var count: usize = 0;
    var before = base;
    for (now, was, new) |plane, old, fresh| {
        var bits = plane;
        while (bits != 0) : (bits &= bits - 1) {
            const bit = bits & -%bits;
            out[count] = if (old & ~fresh & bit != 0) before + @popCount(old & (bit - 1)) else NONE;
            count += 1;
        }
        before += @popCount(old);
    }
}

fn pointOf(ijk: [3]i32) [3]@Vector(1, f32) {
    return .{ @splat(@floatFromInt(ijk[0])), @splat(@floatFromInt(ijk[1])), @splat(@floatFromInt(ijk[2])) };
}

fn middleOf(origin: [3]i32, comptime side: comptime_int) [3]@Vector(1, f32) {
    var middle = pointOf(origin);
    for (&middle) |*v| v.* += @splat((side - 1.0) / 2.0);
    return middle;
}

fn nearest(comptime n: comptime_int, dabs: []const Dab, at: [3]@Vector(n, f32)) @Vector(n, f32) {
    var distance: @Vector(n, f32) = @splat(std.math.inf(f32));
    for (dabs) |*dab| distance = lesser(n, distance, dab.distance(n, at));
    return distance;
}

/// If the surface of the dabs passes through the cell of a voxel.
fn passesThrough(dabs: []const Dab, ijk: [3]i32) bool {
    var inside: u32 = 0;
    for (0..8) |corner| inside += @intFromBool(nearest(1, dabs, pointOf(picovdb.slotOrigin(ijk, @intCast(corner), 0, 1)))[0] < 0);
    return inside != 0 and inside != 8;
}

/// The first voxel of the leaf that holds a voxel.
fn leafOrigin(ijk: [3]i32) [3]i32 {
    return .{ ijk[0] & ~@as(i32, 7), ijk[1] & ~@as(i32, 7), ijk[2] & ~@as(i32, 7) };
}

fn floorOf(v: f32) i32 {
    return @intFromFloat(@floor(v));
}

/// The first voxel of the region that holds a voxel.
fn regionOf(ijk: [3]i32) [3]i32 {
    return .{ ijk[0] & ~@as(i32, 127), ijk[1] & ~@as(i32, 127), ijk[2] & ~@as(i32, 127) };
}

/// Goes through the nodes of a box, by their first voxels.
const Walk = struct {
    first: [3]i32,
    last: [3]i32,
    at: [3]i32,
    /// Voxels of a node per axis.
    size: i32,

    /// The nodes from first to last. If there is a corner, only those of the
    /// `side` nodes per axis that start there.
    fn init(first: [3]i32, last: [3]i32, corner: ?[3]i32, side: i32, size: i32) Walk {
        var walk: Walk = .{ .first = first, .last = last, .at = undefined, .size = size };
        if (corner) |from| for (&walk.first, &walk.last, from) |*low, *high, v| {
            low.* = @max(low.*, v);
            high.* = @min(high.*, v + (side - 1) * size);
        };
        walk.at = walk.first;
        return walk;
    }

    fn next(self: *Walk) ?[3]i32 {
        for (self.at, self.last) |at, last| if (at > last) return null;
        const here = self.at;
        self.at[2] += self.size;
        for ([2]usize{ 2, 1 }) |axis| {
            if (self.at[axis] <= self.last[axis]) break;
            self.at[axis] = self.first[axis];
            self.at[axis - 1] += self.size;
        }
        return here;
    }
};

/// The first and the last node of 2^bits voxels per axis that can have voxels
/// this near to a dab, by their first voxels.
fn nodesNear(dabs: []const Dab, reach: f32, comptime bits: u5) ?[2][3]i32 {
    if (dabs.len == 0) return null;
    var low: [3]f32 = @splat(std.math.inf(f32));
    var high: [3]f32 = @splat(-std.math.inf(f32));
    for (dabs) |*dab| {
        for (0..3) |axis| {
            low[axis] = @min(low[axis], @min(dab.from[axis], dab.to[axis]) - dab.radius - reach);
            high[axis] = @max(high[axis], @max(dab.from[axis], dab.to[axis]) + dab.radius + reach);
        }
    }
    var nodes: [2][3]i32 = undefined;
    for (&nodes, [_][3]f32{ low, high }) |*node, corner| {
        for (node, corner) |*to, v| to.* = @as(i32, @intFromFloat(@floor(v))) >> bits << bits;
    }
    return nodes;
}

/// A model as plain voxels, with the same edits one voxel at a time.
const Slow = struct {
    /// What is in a box around a point.
    voxels: []Voxel,
    middle: [3]i32,
    way: ?*Way = null,

    const SIDE = 48;
    /// The corner of eight upper nodes.
    const UPPERS = [3]i32{ 4096, 0, -4096 };
    /// The corner of eight regions of one upper node.
    const REGIONS = [3]i32{ 256, 384, -128 };

    /// The path of a move brush, and the box before it.
    const Way = struct {
        path: move.Path = .{},
        before: []Voxel = &.{},
        middle: [3]i32 = undefined,

        fn deinit(self: *Way) void {
            self.path.deinit(testing.allocator);
            testing.allocator.free(self.before);
        }

        /// For move.valueAt. Past the end of the box it goes on as it is there.
        pub fn rowsAt(self: *const Way, first: [3]i32) struct {
            way: *const Way,
            first: [3]i32,

            pub fn row(rows: @This(), x: usize, y: usize) @Vector(4, f32) {
                var out: [4]f32 = undefined;
                for (&out, 0..) |*value, z| {
                    var n: usize = 0;
                    for (rows.first, [3]usize{ x, y, z }, rows.way.middle) |from, away, m| n = n * SIDE + @as(usize, @intCast(std.math.clamp(from + @as(i32, @intCast(away)) - m + SIDE / 2, 0, SIDE - 1)));
                    value.* = rows.way.before[n].value;
                }
                return out;
            }
        } {
            return .{ .way = self, .first = first };
        }

        /// For move.sourceOf.
        pub fn indexAt(self: *const Way, ijk: [3]i32, on: picovdb.Voxels) ?usize {
            var n: usize = 0;
            for (ijk, self.middle) |v, m| {
                const at = v - m + SIDE / 2;
                if (at < 0 or at >= SIDE) return null;
                n = n * SIDE + @as(usize, @intCast(at));
            }
            return if (if (on == .surface) self.before[n].surface else self.before[n].stored) n else null;
        }
    };

    const Voxel = struct {
        value: f32,
        stored: bool = false,
        surface: bool = false,
        color: picovdb.Color = @splat(0),
        /// Channels of surface voxels and of voxels with a value.
        rough: [2]u8 = @splat(0),
        heat: u16 = 0,
    };

    fn read(model: *const Model, middle: [3]i32) !Slow {
        const self: Slow = .{ .voxels = try testing.allocator.alloc(Voxel, SIDE * SIDE * SIDE), .middle = middle };
        const grid = &model.file.grids.items[0];
        var accessor: picovdb.Accessor = .init(&model.file, grid);
        for (self.voxels, 0..) |*voxel, n| {
            const at = accessor.get(self.position(n));
            voxel.* = .{ .value = model.file.getValue(grid, at.index), .stored = at.index > 1 };
            const surface = accessor.surfaceIndex();
            voxel.surface = surface != null;
            if (surface) |i| if (grid.colors != NONE) {
                voxel.color = model.file.colorsOf(grid, i, 1)[0];
            };
            for (model.file.channels.items) |*own| switch (own.on) {
                .surface => if (surface) |i| @memcpy(&voxel.rough, own.run(i, 1)),
                .active => if (voxel.stored) @memcpy(std.mem.asBytes(&voxel.heat), own.run(at.index, 1)),
                _ => unreachable,
            };
        }
        return self;
    }

    fn deinit(self: Slow) void {
        testing.allocator.free(self.voxels);
    }

    /// Compares rays with a search of every cell that the surface passes
    /// through.
    fn checkRays(self: Slow, model: *const Model, when: Model.When, random: std.Random) !void {
        var cells: std.ArrayList(usize) = .empty;
        defer cells.deinit(testing.allocator);
        for (self.voxels, 0..) |voxel, n| if (voxel.surface) try cells.append(testing.allocator, n);
        for (0..4) |_| {
            // From around the box to a point in it. Some are along an axis or a
            // plane, and on the faces between voxels.
            var origin: [3]f32 = undefined;
            var direction: [3]f32 = undefined;
            const is_even = random.boolean();
            for (&origin, &direction, self.middle) |*from, *along, m| {
                const at = @as(f32, @floatFromInt(m)) + (random.float(f32) - 0.5) * SIDE;
                from.* = at + (random.float(f32) - 0.5) * 3 * SIDE;
                along.* = at - from.*;
                if (random.uintLessThan(u32, 4) == 0) along.* = 0;
                if (is_even) {
                    from.* = @round(from.*);
                    along.* = @round(along.* / 32);
                }
                if (along.* == 0) from.* = if (is_even) @round(at) else at;
            }
            if (std.mem.eql(f32, &direction, &.{ 0, 0, 0 })) direction[random.uintLessThan(usize, 3)] = -2;
            const furthest = if (random.boolean()) std.math.inf(f32) else 4 * SIDE * random.float(f32);
            const actual = try model.trace(origin, direction, furthest, when);

            var unit: [3]f64 = undefined;
            for (&unit, direction) |*to, v| to.* = v / ray.lengthOf(.{ direction[0], direction[1], direction[2] });
            var expected: f64 = std.math.inf(f64);
            for (cells.items) |n| {
                const voxel = self.position(n);
                var first: f64 = 0;
                var last: f64 = @min(furthest, expected);
                for (voxel, origin, unit) |v, from, along| {
                    const low = @as(f64, @floatFromInt(v)) - from;
                    if (along != 0) {
                        first = @max(first, @min(low / along, (low + 1) / along));
                        last = @min(last, @max(low / along, (low + 1) / along));
                    } else if (low > 0 or low <= -1) last = -1;
                }
                if (first > last) continue;
                for (0..33) |i| {
                    const t = first + (last - first) * @as(f64, @floatFromInt(i)) / 32;
                    if (self.distanceAt(n, origin, unit, t) >= 0) continue;
                    expected = t;
                    break;
                }
            }
            const hit = actual orelse {
                try testing.expectEqual(std.math.inf(f64), expected);
                continue;
            };
            // The search takes steps, so it comes a little late.
            try testing.expect(hit.distance <= expected + 1e-3 and hit.distance <= furthest);
            if (hit.distance > 1e-2) try testing.expectEqual(null, try model.trace(origin, direction, hit.distance - 1e-2, when));
            var n: usize = 0;
            for (hit.voxel, self.middle) |v, m| n = n * SIDE + @as(usize, @intCast(v - m + SIDE / 2));
            const voxel = self.voxels[n];
            try testing.expect(voxel.surface);
            if (model.grid().colors != NONE) try testing.expectEqual(voxel.color, model.colorsAt(hit.surface, 1)[0]);
            const value = self.distanceAt(n, origin, unit, hit.distance);
            // Behind the surface it is where the ray comes into the cell.
            if (value < -1e-3) {
                try testing.expectApproxEqAbs(expected, hit.distance, 1e-3);
            } else try testing.expect(value < 1e-3);
            try testing.expectApproxEqAbs(1, ray.lengthOf(.{ hit.normal[0], hit.normal[1], hit.normal[2] }), 1e-5);
        }
    }

    /// The distance at a point of a ray, between the voxels of a cell.
    fn distanceAt(self: Slow, n: usize, origin: [3]f32, direction: [3]f64, t: f64) f64 {
        var sum: f64 = 0;
        for (0..8) |corner| {
            const away = [3]usize{ corner >> 2, corner >> 1 & 1, corner & 1 };
            var weight: f64 = 1;
            for (away, origin, direction, self.position(n)) |is_far, from, along, v| {
                const part = std.math.clamp(from + along * t - @as(f64, @floatFromInt(v)), 0, 1);
                weight *= if (is_far == 1) part else 1 - part;
            }
            sum += weight * self.voxels[n + (away[0] * SIDE + away[1]) * SIDE + away[2]].value;
        }
        return sum;
    }

    fn position(self: Slow, n: usize) [3]i32 {
        var ijk = self.middle;
        for (&ijk, [3]usize{ n / SIDE / SIDE, n / SIDE % SIDE, n % SIDE }) |*v, at| v.* += @as(i32, @intCast(at)) - SIDE / 2;
        return ijk;
    }

    fn stroke(self: Slow, grid: *const picovdb.Grid, brush: Brush, dabs: []const Dab, fill: [2]u8) !void {
        const before = try testing.allocator.dupe(Voxel, self.voxels);
        defer testing.allocator.free(before);
        const values: picovdb.Values = .of(grid);
        const smoothed = try testing.allocator.alloc(f32, self.voxels.len);
        defer testing.allocator.free(smoothed);
        if (brush.kind == .smooth) try self.smoothInto(grid, brush.strength, dabs, smoothed);
        if (brush.kind == .move) {
            if (!try self.moveInto(grid, brush.strength, dabs, smoothed)) return;
        } else if (self.way) |way| way.path.clear();
        if (brush.kind != .paint) {
            for (self.voxels, 0..) |*voxel, n| {
                const d = nearest(1, dabs, pointOf(self.position(n)))[0];
                const after = std.math.clamp(switch (brush.kind) {
                    .add => @min(voxel.value, d),
                    .carve => @max(voxel.value, -d),
                    .smooth, .move => smoothed[n],
                    .paint => unreachable,
                }, grid.inside, grid.outside);
                const seen: f32 = switch (values.format) {
                    _ => unreachable,
                    inline else => |f| seen: {
                        const stored = values.store(f, 1, @splat(after))[0];
                        break :seen grid.value_min + grid.value_scale * @as(f32, if (@typeInfo(@TypeOf(stored)) == .float) @floatCast(stored) else @floatFromInt(stored));
                    },
                };
                voxel.value = if (@max(after, seen) >= grid.outside) grid.outside else if (@min(after, seen) <= grid.inside) grid.inside else seen;
                voxel.stored = voxel.value < grid.outside and voxel.value > grid.inside;
                if (!voxel.stored) voxel.heat = 0;
                if (voxel.stored and brush.keepsPaint()) {
                    if (self.movedFrom(brush, dabs, n, .active)) |from| {
                        voxel.heat = self.way.?.before[from].heat;
                    } else if (!before[n].stored) {
                        if (nextTo(before, n, .active)) |from| voxel.heat = before[from].heat;
                    }
                }
            }
            for (self.voxels, before, 0..) |*voxel, *was, n| {
                if (!isAtEnd(n)) voxel.surface = voxel.stored and self.isCrossed(n);
                if (brush.keepsPaint()) {
                    if (if (voxel.surface) self.movedFrom(brush, dabs, n, .surface) else null) |from| {
                        voxel.color = self.way.?.before[from].color;
                        voxel.rough = self.way.?.before[from].rough;
                    } else if (voxel.surface and !was.surface) {
                        const from = nextTo(before, n, .surface);
                        voxel.color = if (from) |i| before[i].color else @splat(0);
                        voxel.rough = if (from) |i| before[i].rough else fill;
                    }
                } else if (voxel.surface and (!was.surface or voxel.value != was.value and passesThrough(dabs, self.position(n)))) {
                    voxel.color = brush.color;
                    voxel.rough = fill;
                }
                if (!voxel.surface) {
                    voxel.color = @splat(0);
                    voxel.rough = @splat(0);
                }
            }
        } else {
            for (self.voxels, 0..) |*voxel, n| {
                const cover = std.math.clamp(0.5 - nearest(1, dabs, pointOf(self.position(n)))[0], 0, 1);
                if (voxel.surface and cover > 0) voxel.color = color.over(voxel.color, brush.color, cover);
            }
        }
    }

    const AWAY = [3]usize{ SIDE * SIDE, SIDE, 1 };

    fn isAtEnd(n: usize) bool {
        for ([3]usize{ n / SIDE / SIDE, n / SIDE % SIDE, n % SIDE }) |at| if (at == 0 or at == SIDE - 1) return true;
        return false;
    }

    /// The values that a smooth brush gives all voxels. Nothing changes at the end of the box.
    fn smoothInto(self: Slow, grid: *const picovdb.Grid, strength: f32, dabs: []const Dab, out: []f32) !void {
        const gpa = testing.allocator;
        const values = try gpa.alloc(f32, out.len);
        defer gpa.free(values);
        const rest = try gpa.alloc(f32, out.len);
        defer gpa.free(rest);
        // Where all is on one side nothing changes, and a pass takes a change
        // one voxel further.
        const from_band = try gpa.alloc(u8, out.len);
        defer gpa.free(from_band);
        for (values, from_band, self.voxels) |*value, *steps, voxel| {
            value.* = voxel.value;
            steps.* = if (voxel.stored) 0 else 255;
        }
        for (0..smooth.PASSES + 1) |i| {
            for (from_band, 0..) |*steps, n| {
                if (steps.* != 255 or isAtEnd(n)) continue;
                for (AWAY) |away| if (from_band[n - away] == i or from_band[n + away] == i) {
                    steps.* = @intCast(i + 1);
                };
            }
        }
        @memcpy(out, values);
        for (values, out, rest, 0..) |value, *to, *left, n| {
            if (from_band[n] == 255 or isAtEnd(n)) continue;
            const weight = smooth.weights(1, dabs, strength, pointOf(self.position(n)));
            var by_x: [3]f32 = undefined;
            for (&by_x, 0..) |*sum_y, x| {
                var by_y: [3]f32 = undefined;
                for (&by_y, 0..) |*sum, y| {
                    const at = n + x * AWAY[0] + y * AWAY[1] - AWAY[0] - AWAY[1];
                    sum.* = values[at - 1] + values[at] + values[at] + values[at + 1];
                }
                sum_y.* = by_y[0] + by_y[1] + by_y[1] + by_y[2];
            }
            const mean = (by_x[0] + by_x[1] + by_x[1] + by_x[2]) / 64;
            to.* = smooth.smoothed(1, @splat(value), @splat(mean), &around(values, n), weight)[0];
            left.* = smooth.restOf(1, @splat(value), smooth.pull(1, @splat(value), &around(values, n)), weight, grid.outside, grid.inside)[0];
        }
        for (0..smooth.PASSES) |_| {
            @memcpy(values, out);
            for (values, out, rest, 0..) |value, *to, left, n| {
                if (from_band[n] != 255 and !isAtEnd(n)) to.* = smooth.step(1, @splat(value), &around(values, n), @splat(left), grid.outside, grid.inside)[0];
            }
        }
    }

    /// The values that a move brush gives all voxels. Returns false if it goes nowhere.
    fn moveInto(self: Slow, grid: *const picovdb.Grid, strength: f32, dabs: []const Dab, out: []f32) !bool {
        const gpa = testing.allocator;
        const way = self.way.?;
        if (way.path.isLong()) way.path.clear();
        if (way.path.legs.items.len == 0) {
            gpa.free(way.before);
            way.before = &.{};
            way.before = try gpa.dupe(Voxel, self.voxels);
            way.middle = self.middle;
        }
        var length: f32 = 0;
        for (dabs) |*dab| {
            try testing.expect(try way.path.add(gpa, dab, strength));
            length += move.lengthOf(dab);
        }
        if (length == 0 or strength == 0) return false;

        // Only leaves that are close to one with a surface change.
        const LEAVES = SIDE / 8;
        var has_leaf: [LEAVES][LEAVES][LEAVES][2]bool = @splat(@splat(@splat(@splat(false))));
        for (self.voxels, 0..) |voxel, n| {
            const own = &has_leaf[n / SIDE / SIDE / 8][n / SIDE % SIDE / 8][n % SIDE / 8];
            if (voxel.value < grid.outside) own[0] = true;
            if (voxel.value > grid.inside) own[1] = true;
        }
        const steps: usize = @intFromFloat(@ceil((length + move.PASSES) / 8));
        const values = try gpa.alloc(f32, out.len);
        defer gpa.free(values);
        const shares = try gpa.alloc(f32, out.len);
        defer gpa.free(shares);
        for (self.voxels, out, shares, 0..) |voxel, *to, *share, n| {
            to.* = voxel.value;
            share.* = 0;
            if (!self.isUnder(dabs, n)) continue;
            var is_close = steps > 2;
            for (&has_leaf, 0..) |*plane, x| for (plane, 0..) |*row, y| for (row, 0..) |own, z| {
                const away = @max(@abs(@as(i64, @intCast(x)) - @as(i64, @intCast(n / SIDE / SIDE / 8))), @abs(@as(i64, @intCast(y)) - @as(i64, @intCast(n / SIDE % SIDE / 8))), @abs(@as(i64, @intCast(z)) - @as(i64, @intCast(n % SIDE / 8))));
                is_close = is_close or away <= steps and own[0] and own[1];
            };
            if (!is_close) continue;
            const back = way.path.trace(1, pointOf(self.position(n)));
            to.* = move.valueAt(way, .{ back.at[0][0], back.at[1][0], back.at[2][0] }, grid.outside, grid.inside);
            share.* = move.shareOf(1, back.stretch)[0];
        }
        for (0..move.PASSES) |_| {
            @memcpy(values, out);
            for (values, out, shares, 0..) |value, *to, share, n| {
                if (share > 0 and !isAtEnd(n)) to.* = move.step(1, @splat(value), &around(values, n), @splat(share), grid.outside, grid.inside)[0];
            }
        }
        return true;
    }

    fn isUnder(self: Slow, dabs: []const Dab, n: usize) bool {
        return nearest(1, dabs, pointOf(self.position(n)))[0] < 0;
    }

    /// The voxel that one under a move brush had its data from before the path.
    fn movedFrom(self: Slow, brush: Brush, dabs: []const Dab, n: usize, on: picovdb.Voxels) ?usize {
        if (brush.kind != .move or !self.isUnder(dabs, n)) return null;
        const at = [3]usize{ n / SIDE / SIDE, n / SIDE % SIDE, n % SIDE };
        var offset: [3]f32 = @splat(0);
        if (on == .surface) {
            var leaf: smooth.Block = undefined;
            for (&leaf, 0..) |*value, i| value.* = self.voxels[((at[0] / 8 * 8 + i / 64) * SIDE + at[1] / 8 * 8 + i / 8 % 8) * SIDE + at[2] / 8 * 8 + i % 8].value;
            offset = move.surfaceIn(&leaf, (at[0] % 8 * 8 + at[1] % 8) * 8 + at[2] % 8);
        }
        var point = pointOf(self.position(n));
        for (&point, offset) |*v, part| v.* += @splat(part);
        const back = self.way.?.path.trace(1, point).at;
        return move.sourceOf(self.way.?, .{ back[0][0], back[1][0], back[2][0] }, on);
    }

    fn around(values: []const f32, n: usize) [3][2]@Vector(1, f32) {
        var pairs: [3][2]@Vector(1, f32) = undefined;
        for (&pairs, AWAY) |*pair, away| pair.* = .{ @splat(values[n - away]), @splat(values[n + away]) };
        return pairs;
    }

    /// The neighbor that new surface has its paint from: of those that have
    /// some, the one most along the slope.
    fn nextTo(voxels: []const Voxel, n: usize, on: picovdb.Voxels) ?usize {
        var slope: [3]f32 = undefined;
        for (&slope, AWAY) |*to, away| to.* = voxels[n + away].value - voxels[n - away].value;
        const steepness = slope[0] * slope[0] + slope[1] * slope[1] + slope[2] * slope[2];
        var best: ?usize = null;
        var least = std.math.inf(f32);
        var x: f32 = -1;
        while (x <= 1) : (x += 1) {
            var y: f32 = -1;
            while (y <= 1) : (y += 1) {
                var z: f32 = -1;
                while (z <= 1) : (z += 1) {
                    const at: usize = @intCast(@as(i64, @intCast(n)) + @as(i64, @intFromFloat((x * SIDE + y) * SIDE + z)));
                    if (!(if (on == .surface) voxels[at].surface else voxels[at].stored)) continue;
                    const along = x * slope[0] + y * slope[1] + z * slope[2];
                    const off = (x * x + y * y + z * z) * (1.01 * steepness + 0.01) - along * along;
                    if (off < least) {
                        least = off;
                        best = at;
                    }
                }
            }
        }
        return best;
    }

    fn isCrossed(self: Slow, n: usize) bool {
        const value = self.voxels[n].value;
        for (1..8) |corner| {
            const at = n + (corner >> 2) * SIDE * SIDE + (corner >> 1 & 1) * SIDE + (corner & 1);
            const other = self.voxels[at].value;
            if ((value < 0) != (other < 0) or (value <= 0) != (other <= 0)) return true;
        }
        return false;
    }

    fn expectEqual(expected: Slow, actual: Slow) !void {
        for (expected.voxels, actual.voxels, 0..) |a, b, n| {
            if (std.meta.eql(a, b)) continue;
            std.debug.print("{any} is {any} at {any}\n", .{ b, a, expected.position(n) });
            return error.TestExpectedEqual;
        }
    }
};

/// Checks that the links and counts of a model are right, and that it uses
/// no run twice and none that is free.
fn checkModel(model: *const Model) !void {
    const gpa = testing.allocator;
    const file = &model.file;
    const grid = &file.grids.items[0];
    var lowers: u32 = 0;
    var box: picovdb.Box = .empty;
    for (file.uppers.items[0..grid.upper_count], 0..) |*upper, u| {
        const upper_origin = picovdb.keyToCoord(file.roots.items[u].key);
        try testing.expectEqual(u, model.upperAt(upper_origin).?);
        var words = upper.words;
        const count = countSlots(&words);
        try testing.expectEqual(words, upper.words);
        try testing.expectEqual(lowers, upper.lower_base);
        for (file.lowers.items[lowers..][0..count], lowers..) |*lower, l| {
            try testing.expectEqual(u, lower.upper);
            try testing.expectEqual(l, slotIn(&upper.words, upper.lower_base, lower.slot).node().?);
            var lower_words = lower.words;
            const leaf_count = countSlots(&lower_words);
            try testing.expectEqual(lower_words, lower.words);
            for (file.leaves.items[lower.leaf_base..][0..leaf_count], lower.leaf_base..) |*leaf, i| {
                try testing.expectEqual(l, leaf.lower);
                try testing.expectEqual(i, slotIn(&lower.words, lower.leaf_base, leaf.slot).node().?);
                box.addLeaf(picovdb.slotOrigin(picovdb.slotOrigin(upper_origin, lower.slot, 7, 5), leaf.slot, 3, 4), leaf);
            }
        }
        lowers += count;
    }
    try testing.expectEqual(lowers, model.lower_count);
    if (box.min[0] <= box.max[0]) {
        for (grid.bounds_min, grid.bounds_max, box.min, box.max) |low, high, min, max| try testing.expect(low <= min and high >= max);
    }

    // The owner of each place: 0 for nobody, 1 if it is free, else the run.
    var owners: [3][]u32 = undefined;
    for (&owners, [_]u32{ model.values.len, model.surface.len, model.leaves.len }) |*own, len| {
        own.* = try gpa.alloc(u32, len);
        @memset(own.*, 0);
    }
    defer for (owners) |own| gpa.free(own);
    for ([_]*const Room{ &model.values, &model.surface }, owners[0..2]) |of, own| {
        for (of.first, 0..) |first, steps| {
            var run = first;
            while (run != NONE) : (run = of.next.items[run]) try claimFree(own, run * of.step, @intCast(steps * of.step));
        }
    }
    for (model.leaves.free.items) |run| try claimFree(owners[2], run.start, run.count);

    for (file.lowers.items[0..model.lower_count]) |*lower| {
        const count = childCount(lower);
        try claim(owners[2], lower.leaf_base, count, lower.leaf_base + 2);
        for (file.leaves.items[lower.leaf_base..][0..count]) |*leaf| try claimLeaf(&owners, leaf);
    }
    for (model.steps.items) |*step| for (step.regions.values()) |*kept| {
        var slots = kept.changed.iterator(.{});
        var count: usize = 0;
        while (slots.next()) |slot| {
            const leaf = kept.find(@intCast(slot)).?.node() orelse continue;
            try testing.expectEqual(slot, leaf.slot);
            try testing.expectEqual(leaf, &kept.leaves.items[count].leaf);
            try claimLeaf(&owners, leaf);
            count += 1;
        }
        try testing.expectEqual(kept.leaves.items.len, count);
        try testing.expect(kept.leaves.capacity >= kept.changed.count());
    };
}

fn claimLeaf(owners: *const [3][]u32, leaf: *const Leaf) !void {
    const counts = picovdb.countWords(&leaf.words);
    try claim(owners[0], leaf.value_base, counts.values, leaf.value_base + 2);
    try claim(owners[1], leaf.surface_base, counts.children, leaf.surface_base + 2);
}

fn claimFree(owners: []u32, start: u32, count: u32) !void {
    try testing.expect(std.mem.allEqual(u32, owners[start..][0..count], 0));
    @memset(owners[start..][0..count], 1);
}

fn claim(owners: []u32, start: u32, count: u32, owner: u32) !void {
    if (count == 0) return;
    for (owners[start..][0..count]) |*own| {
        if (own.* != 0) try testing.expectEqual(owner, own.*);
        own.* = owner;
    }
}

/// Checks that without its history a model has only the runs that it needs.
fn checkUsed(model: *Model) !void {
    model.setUndoLimit(0);
    model.endStroke();
    try testing.expectEqual(0, model.steps.items.len);
    try testing.expectEqual(0, model.kept);
    try checkModel(model);
    var used = [3]u32{ model.values.step, 0, 0 }; // no index is of the first values
    for (model.file.lowers.items[0..model.lower_count]) |*lower| {
        used[2] += std.mem.alignForward(u32, childCount(lower), model.leaves.step);
        for (model.file.leaves.items[lower.leaf_base..][0..childCount(lower)]) |*leaf| {
            const counts = picovdb.countWords(&leaf.words);
            used[0] += std.mem.alignForward(u32, counts.values, model.values.step);
            used[1] += std.mem.alignForward(u32, counts.children, model.surface.step);
        }
    }
    try testing.expectEqual(used, .{ model.values.used(), model.surface.used(), model.leaves.used() });
}

/// Leaves only as much free room as the leaves of one region ever need.
fn leaveRoom(model: *Model, origin: [3]i32) !void {
    while (model.leaves.take(1)) |_| {}
    var most: u32 = 0;
    for (model.steps.items) |*step| most = @max(most, countOf(&(step.regions.getPtr(origin) orelse continue).words));
    try model.growLeaves(try room.atStep(model.leaves.len + most, model.leaves.step));
}

/// Copies of the arrays that get only the changes, as on a GPU.
const Mirror = struct {
    arrays: std.ArrayList([]u8) = .empty,

    fn deinit(self: *Mirror) void {
        for (self.arrays.items) |bytes| testing.allocator.free(bytes);
        self.arrays.deinit(testing.allocator);
    }

    fn follow(self: *Mirror, model: *Model) !void {
        const gpa = testing.allocator;
        for (0..model.changes.items.len) |i| {
            const len = model.bytesOf(@fromBackingInt(@intCast(i))).?.len;
            if (i == self.arrays.items.len) try self.arrays.append(gpa, &.{});
            const own = &self.arrays.items[i];
            if (own.len == len) continue;
            gpa.free(own.*);
            own.* = &.{};
            own.* = try gpa.alloc(u8, len);
        }
        var ranges: [3]Range = undefined;
        while (true) {
            const count = model.takeChanges(&ranges);
            for (ranges[0..count]) |range| {
                const from = model.bytesOf(@fromBackingInt(@intCast(range.array))).?;
                @memcpy(self.arrays.items[range.array][range.offset..][0..range.len], from[range.offset..][0..range.len]);
            }
            if (count < ranges.len) break;
        }
        for (self.arrays.items, 0..) |own, i| try testing.expectEqualSlices(u8, model.bytesOf(@fromBackingInt(@intCast(i))).?, own);
    }
};

fn randomDabs(random: std.Random, around: [3]i32, out: *[3]Dab) []Dab {
    const dabs = out[0..random.intRangeAtMost(usize, 1, 3)];
    for (dabs) |*dab| {
        dab.radius = if (random.boolean()) 1 + 5 * random.float(f32) else 4 + 14 * random.float(f32);
        for (0..3) |axis| {
            // So that its band stays in the box.
            const reach = Slow.SIDE / 2 - 5 - dab.radius;
            const middle: f32 = @floatFromInt(around[axis]);
            dab.from[axis] = middle + reach * (2 * random.float(f32) - 1);
            dab.to[axis] = middle + reach * (2 * random.float(f32) - 1);
        }
        if (random.uintLessThan(u32, 3) == 0) dab.to = dab.from;
        if (random.uintLessThan(u32, 4) == 0) {
            // Values of exactly zero are on neither side.
            dab.radius = @round(dab.radius);
            for (0..3) |axis| dab.from[axis] = @round(dab.from[axis]);
            dab.to = dab.from;
        }
    }
    return dabs;
}

fn randomBrush(random: std.Random) Brush {
    const kinds = [_]Brush.Kind{ .add, .add, .carve, .carve, .paint, .smooth, .move, .move, .move };
    var brush: Brush = .{ .kind = kinds[random.uintLessThan(usize, kinds.len)] };
    if (random.boolean()) brush.strength = random.float(f32);
    if (random.boolean()) {
        random.bytes(&brush.color);
        brush.color[3] |= 1;
    }
    return brush;
}

fn testEdits(format: Format, seed: u64) !void {
    const gpa = testing.allocator;
    var prng: std.Random.DefaultPrng = .init(seed);
    const random = prng.random();
    var model: Model = try .create(gpa, format, if (seed % 2 == 0) 3 else 1.5 + random.float(f32) * 2);
    defer model.deinit();
    var mirror: Mirror = .{};
    defer mirror.deinit();
    const has_channel = seed % 3 == 0;
    const middle = if (seed % 4 < 2) Slow.UPPERS else Slow.REGIONS;
    var fill = [2]u8{ 7, 200 };
    if (has_channel) _ = try model.channel("rough", .u8, 2, &fill);

    // The voxels after each step, and those of the stroke that hasn't ended.
    var states: std.ArrayList(Slow) = .empty;
    defer states.deinit(gpa);
    defer for (states.items) |state| state.deinit();
    try states.append(gpa, try .read(&model, middle));
    var now: usize = 0;
    var in_stroke = false;
    var actual: Slow = try .read(&model, middle);
    defer actual.deinit();
    var way: Slow.Way = .{};
    defer way.deinit();
    var dabs_buffer: [3]Dab = undefined;
    var regions: [2][3]i32 = undefined;
    for (0..24) |_| {
        const before = actual;
        const action = random.uintLessThan(u32, 13);
        if (action < 3) way.path.clear();
        switch (action) {
            0 => {
                const could = try model.undo();
                try testing.expectEqual(now > 0, could);
                now -= @intFromBool(could);
                in_stroke = false;
            },
            1 => {
                const could = try model.redo();
                try testing.expectEqual(now + 1 < states.items.len, could);
                now += @intFromBool(could);
                in_stroke = false;
            },
            2 => {
                model.endStroke();
                in_stroke = false;
            },
            3 => {
                // Once is enough, also in a stroke.
                _ = try model.makeRoom();
                try testing.expect(!try model.makeRoom());
            },
            else => {
                var brush = randomBrush(random);
                if (states.items.len == 1) brush.kind = .add; // nothing else does anything yet
                const dabs = randomDabs(random, middle, &dabs_buffer);
                random.bytes(&fill);
                if (has_channel) _ = try model.channel("rough", .u8, 2, &fill);
                const next: Slow = .{ .voxels = try gpa.dupe(Slow.Voxel, before.voxels), .middle = middle, .way = &way };
                {
                    errdefer next.deinit();
                    try next.stroke(model.grid(), brush, dabs, if (has_channel) fill else @splat(0));
                    try model.stroke(brush, dabs);
                }
                // An edit without an effect is no step.
                if (!in_stroke and !model.in_stroke) {
                    next.deinit();
                } else if (in_stroke) {
                    states.items[now].deinit();
                    states.items[now] = next;
                } else {
                    in_stroke = true;
                    now += 1;
                    for (states.items[now..]) |state| state.deinit();
                    states.items.len = now;
                    try states.append(gpa, next);
                }
            },
        }
        actual = try .read(&model, middle);
        defer before.deinit();
        try states.items[now].expectEqual(actual);
        try checkModel(&model);
        try mirror.follow(&model);
        try testing.expectEqual(Model.History{ .oldest = 0, .current = @intCast(now), .newest = @intCast(states.items.len - 1) }, model.history());
        try actual.checkRays(&model, .now, random);
        try states.items[now - @intFromBool(in_stroke)].checkRays(&model, .before_stroke, random);

        // Each region with another shape is reported.
        var changed: std.AutoHashMapUnmanaged([3]i32, void) = .empty;
        defer changed.deinit(gpa);
        while (true) {
            const count = model.takeChangedRegions(&regions);
            for (regions[0..count]) |region| try testing.expectEqual(null, try changed.fetchPut(gpa, region, {}));
            if (count < regions.len) break;
        }
        for (before.voxels, actual.voxels, 0..) |was, is, n| {
            if (was.value == is.value and was.surface == is.surface) continue;
            const at = before.position(n);
            try testing.expect(changed.contains(regionOf(at)));
        }
    }

    try checkUsed(&model);

    // A saved model opens as it was.
    var file: picovdb.File = .{};
    defer file.deinit(gpa);
    try model.save(&file, "model");
    var again: Model = try .open(gpa, &file, 0, null);
    defer again.deinit();
    const saved: Slow = try .read(&again, middle);
    defer saved.deinit();
    try states.items[now].expectEqual(saved);
    try checkModel(&again);
}

test "edits of u8 values match the same edits one voxel at a time" {
    for (0..4) |seed| try testEdits(.u8, seed);
}

test "edits of u16 values match the same edits one voxel at a time" {
    for (4..8) |seed| try testEdits(.u16, seed);
}

test "edits of f16 values match the same edits one voxel at a time" {
    for (8..12) |seed| try testEdits(.f16, seed);
}

test "edits of f32 values match the same edits one voxel at a time" {
    for (12..16) |seed| try testEdits(.f32, seed);
}

/// Near the corner of eight upper nodes.
fn ball(offset: f32, radius: f32) Dab {
    var dab: Dab = .{ .from = undefined, .to = undefined, .radius = radius };
    for (&dab.from, Slow.UPPERS) |*v, middle| v.* = @as(f32, @floatFromInt(middle)) + offset;
    dab.to = dab.from;
    return dab;
}

/// A ball with paint, and with a channel of both kinds.
fn fileWithChannels() !picovdb.File {
    const gpa = testing.allocator;
    var prng: std.Random.DefaultPrng = .init(1);
    const random = prng.random();
    var file: picovdb.File = .{};
    errdefer file.deinit(gpa);
    {
        var model: Model = try .create(gpa, .u16, 3);
        defer model.deinit();
        try model.stroke(.{ .kind = .add, .color = .{ 1, 2, 3, 255 } }, &.{ball(-4, 9)});
        try model.save(&file, "");
    }
    const last = file.leaves.getLast();
    for ([_]picovdb.Channel{
        .{ .grid = 0, .name = "heat", .on = .active, .format = .f16, .components = 1 },
        .{ .grid = 0, .name = "rough", .on = .surface, .format = .u8, .components = 2 },
    }) |like| {
        var own = try like.like(gpa, 0, picovdb.VALUES_START / 2);
        errdefer own.deinit(gpa);
        const counts = picovdb.countWords(&last.words);
        const count = if (own.on == .active) last.value_base + counts.values - own.first else last.surface_base + counts.children;
        random.bytes(try own.data.addManyAsSlice(gpa, count * own.size()));
        try file.channels.append(gpa, own);
    }
    return file;
}

test "channels of a file stay with their voxels" {
    const gpa = testing.allocator;
    var file = try fileWithChannels();
    defer file.deinit(gpa);
    var model: Model = try .open(gpa, &file, 0, null);
    defer model.deinit();
    var slow: Slow = try .read(&model, Slow.UPPERS);
    defer slow.deinit();
    var way: Slow.Way = .{};
    defer way.deinit();
    slow.way = &way;
    for ([_]Brush.Kind{ .carve, .add, .move, .move, .paint, .move, .move, .move, .smooth, .move, .carve, .smooth }, [_]f32{ 3, 5, -2, 0, 0, 3, -4, -9, -1, -4, -9, -3 }) |kind, offset| {
        const brush: Brush = .{ .kind = kind, .color = .{ 9, 8, 7, 100 } };
        var dabs = [_]Dab{ball(offset, 7)};
        if (kind == .move) dabs[0].to[1] += 4;
        try slow.stroke(model.grid(), brush, &dabs, @splat(0));
        try model.stroke(brush, &dabs);
        const actual: Slow = try .read(&model, Slow.UPPERS);
        defer actual.deinit();
        try slow.expectEqual(actual);
        try checkModel(&model);
    }

    // They are in a saved file too.
    var saved: picovdb.File = .{};
    defer saved.deinit(gpa);
    try model.save(&saved, "");
    var again: Model = try .open(gpa, &saved, 0, null);
    defer again.deinit();
    const actual: Slow = try .read(&again, Slow.UPPERS);
    defer actual.deinit();
    try slow.expectEqual(actual);

    // A channel is found by its name, but not as another kind.
    const channels = model.file.channels.items.len;
    try testing.expectEqual(7, try model.channel("rough", .u8, 2, "ab"));
    try testing.expectError(error.BadChannel, model.channel("rough", .u8, 1, "a"));
    try testing.expectError(error.BadChannel, model.channel("heat", .f16, 1, "ab"));
    try testing.expectError(error.BadChannel, model.channel("new", .f16, 1, "a"));
    try testing.expectEqual(channels, model.file.channels.items.len);
}

test "a model opens with its values in another format" {
    const gpa = testing.allocator;
    for ([_]Format{ .u8, .u16, .f16, .f32 }) |from| for ([_]Format{ .u8, .u16, .f16, .f32 }) |to| {
        var file: picovdb.File = .{};
        defer file.deinit(gpa);
        var before: Slow = undefined;
        {
            var model: Model = try .create(gpa, from, 2.5);
            defer model.deinit();
            _ = try model.channel("rough", .u8, 2, "ab");
            try model.stroke(.{ .kind = .add, .color = .{ 1, 2, 3, 255 } }, &.{ball(-4, 9.3)});
            _ = try model.channel("rough", .u8, 2, "cd");
            try model.stroke(.{ .kind = .carve, .color = .{ 4, 5, 6, 200 } }, &.{ball(5, 7.1)});
            try model.save(&file, "");
            before = try .read(&model, Slow.UPPERS);
        }
        defer before.deinit();
        var model: Model = try .open(gpa, &file, 0, to);
        defer model.deinit();
        try testing.expectEqual(to, model.format());
        try testing.expectEqual(2.5, model.band());
        try checkModel(&model);
        var after: Slow = try .read(&model, Slow.UPPERS);
        defer after.deinit();
        // Half a step of the new format, or none if that has all the old values.
        const most: f32 = switch (to) {
            .u8 => if (from == .u8) 0 else 2.5 / 255.0,
            .u16 => if (from == .u8 or from == .u16) 0 else 2.5 / 65535.0,
            .f16 => if (from == .f16) 0 else 0.001,
            else => 0,
        };
        for (before.voxels, after.voxels) |was, *is| {
            try testing.expect(@abs(was.value - is.value) <= most + 1e-6);
            try testing.expectEqual(was.value < 0, is.value < 0);
            is.value = was.value;
            try testing.expectEqual(was, is.*);
        }
    };
}

test "a model of u8 values that opens as u16 smooths like one of u16 values" {
    const gpa = testing.allocator;
    // How far the surface goes under a gentle brush, summed over its voxels.
    var ways: [2]f32 = undefined;
    for ([_]Format{ .u8, .u16 }, &ways) |made, *way| {
        var file: picovdb.File = .{};
        defer file.deinit(gpa);
        {
            var model: Model = try .create(gpa, made, 3);
            defer model.deinit();
            try model.stroke(.{ .kind = .add }, &.{ball(0, 9.3)});
            try model.save(&file, "");
        }
        var model: Model = try .open(gpa, &file, 0, .u16);
        defer model.deinit();
        const before: Slow = try .read(&model, Slow.UPPERS);
        defer before.deinit();
        for (0..8) |_| try model.stroke(.{ .kind = .smooth, .strength = 0.1 }, &.{ball(6, 9)});
        const after: Slow = try .read(&model, Slow.UPPERS);
        defer after.deinit();
        way.* = 0;
        for (before.voxels, after.voxels) |was, is| {
            if (was.surface) way.* += is.value - was.value;
        }
    }
    try testing.expect(ways[1] > 1);
    try testing.expectApproxEqRel(ways[1], ways[0], 0.03);
}

test "edits give the same bytes however many jobs share them" {
    const threads = @import("jobs.zig").threads;
    const gpa = testing.allocator;
    var file = try fileWithChannels();
    defer file.deinit(gpa);
    var models: [3]Model = undefined;
    var count: usize = 0;
    defer for (models[0..count]) |*model| model.deinit();
    for ([_]Jobs{ .{}, threads(1), threads(8) }) |jobs| {
        models[count] = try .open(gpa, &file, 0, null);
        models[count].jobs = jobs;
        count += 1;
    }
    var prng: std.Random.DefaultPrng = .init(3);
    const random = prng.random();
    for (0..40) |i| {
        // Across the corner of eight regions.
        var dabs: [3]Dab = undefined;
        for (&dabs) |*dab| {
            dab.* = ball(0, 6 + 14 * random.float(f32));
            for (&dab.from, &dab.to) |*from, *to| {
                from.* += 40 * random.float(f32) - 20;
                to.* = from.* + 12 * random.float(f32) - 6;
            }
        }
        const brush: Brush = .{ .kind = random.enumValue(Brush.Kind), .color = .{ random.int(u8), 7, 9, 255 }, .strength = random.float(f32) };
        const ends = random.uintLessThan(u32, 3) == 0;
        const goes_back = random.uintLessThan(u32, 6) == 0;
        for (&models) |*model| {
            try model.stroke(brush, dabs[0 .. 1 + i % 3]);
            if (ends) model.endStroke();
            if (goes_back) _ = try model.undo();
        }
        const one = &models[0].file;
        for (models[1..]) |*model| {
            inline for (.{ "grids", "uppers", "lowers", "leaves", "values" }) |name| {
                try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(@field(one, name).items), std.mem.sliceAsBytes(@field(model.file, name).items));
            }
            for (one.channels.items, model.file.channels.items) |*a, *b| try testing.expectEqualSlices(u8, a.data.items, b.data.items);
        }
    }
    try checkModel(&models[2]);
}

test "an edit that runs out of memory changes nothing" {
    // The first grows every array, and is the first one with paint.
    try testFailures(.{ .kind = .add, .color = .{ 9, 8, 7, 255 } }, ball(1, 14));
    try testFailures(.{ .kind = .smooth }, ball(5, 5));
    var dab = ball(5, 5);
    dab.to[2] += 6;
    try testFailures(.{ .kind = .move }, dab);
}

fn testFailures(brush: Brush, dab: Dab) !void {
    const gpa = testing.allocator;
    const dabs = [_]Dab{dab};
    var failures: usize = 0;
    while (true) : (failures += 1) {
        var model: Model = try .create(gpa, .u16, 3);
        defer model.deinit();
        _ = try model.channel("rough", .u8, 2, "ab");
        try model.stroke(.{ .kind = .add }, &.{ball(5, 4)});
        // Half of the time it is part of a stroke.
        if (failures % 2 == 0) model.endStroke();
        var before: Slow = try .read(&model, Slow.UPPERS);
        defer before.deinit();
        var way: Slow.Way = .{};
        defer way.deinit();
        before.way = &way;
        const used = [_]u32{ model.values.used(), model.surface.used(), model.leaves.used() };

        var failing: std.testing.FailingAllocator = .init(gpa, .{ .fail_index = failures });
        model.gpa = failing.allocator();
        const result = model.stroke(brush, &dabs);
        model.gpa = gpa;
        if (result) |_| break else |err| try testing.expectEqual(error.OutOfMemory, err);
        const after: Slow = try .read(&model, Slow.UPPERS);
        defer after.deinit();
        try before.expectEqual(after);
        try checkModel(&model);
        try testing.expectEqual(used, .{ model.values.used(), model.surface.used(), model.leaves.used() });
        try testing.expectEqual(1, model.steps.items.len);

        // It works the next time.
        if (failures % 8 != 0) continue;
        try before.stroke(model.grid(), brush, &dabs, "ab".*);
        try model.stroke(brush, &dabs);
        const next: Slow = try .read(&model, Slow.UPPERS);
        defer next.deinit();
        try before.expectEqual(next);
        try checkModel(&model);
    }
    try testing.expect(failures > 10);
}

fn sizesOf(model: *const Model) [4]usize {
    return .{ model.values.len, model.surface.len, model.leaves.len, model.file.lowers.items.len };
}

test "room that is made in time is enough for the next stroke" {
    const gpa = testing.allocator;
    var model: Model = try .create(gpa, .u16, 3);
    defer model.deinit();
    _ = try model.channel("rough", .u8, 2, "ab");
    var grew: usize = 0;
    for (0..60) |i| {
        const dab: Dab = ball(@as(f32, @floatFromInt(i)) * 2.5, 12);
        const sizes = sizesOf(&model);
        try model.stroke(.{ .kind = if (i % 5 == 4) .carve else .add, .color = .{ 1, 2, 3, 255 } }, &.{dab});
        model.endStroke();
        // At first there is so little that one stroke needs more than there is.
        if (i > 12) try testing.expectEqual(sizes, sizesOf(&model));
        const before: Slow = try .read(&model, Slow.UPPERS);
        defer before.deinit();
        grew += @intFromBool(try model.makeRoom());
        const after: Slow = try .read(&model, Slow.UPPERS);
        defer after.deinit();
        try before.expectEqual(after);
        try checkModel(&model);
    }
    try testing.expect(grew > 3 and grew < 40);

    // Without memory all stays as it was.
    while (try model.values.roomier() == null) {
        // The undo steps keep what each of them replaces.
        try model.stroke(.{ .kind = .carve }, &.{ball(100, 12)});
        try model.stroke(.{ .kind = .add }, &.{ball(100, 12)});
        model.endStroke();
        try model.stroke(.{ .kind = .carve }, &.{ball(100, 12)});
        model.endStroke();
    }
    var failures: usize = 0;
    while (true) : (failures += 1) {
        const before: Slow = try .read(&model, Slow.UPPERS);
        defer before.deinit();
        var failing: std.testing.FailingAllocator = .init(gpa, .{ .fail_index = failures });
        model.gpa = failing.allocator();
        const result = model.makeRoom();
        model.gpa = gpa;
        const after: Slow = try .read(&model, Slow.UPPERS);
        defer after.deinit();
        try before.expectEqual(after);
        try checkModel(&model);
        if (result) |_| break else |err| try testing.expectEqual(error.OutOfMemory, err);
    }
    try testing.expect(failures > 1);
}

test "an undo that runs out of memory changes nothing" {
    const gpa = testing.allocator;
    var model: Model = try .create(gpa, .u16, 3);
    defer model.deinit();
    var states: [4]Slow = undefined;
    var count: usize = 0;
    defer for (states[0..count]) |state| state.deinit();
    // The last stroke has steps that shrink a list of leaves and let it grow again,
    // in one region and in the one next to it.
    var dab = ball(30, 14);
    dab.to[0] += 9;
    var beside = dab;
    beside.from[0] += 128;
    beside.to[0] += 128;
    const strokes = [states.len][]const struct { Brush.Kind, f32 }{
        &.{.{ .add, 4 }},
        &.{.{ .add, 24 }},
        &.{.{ .carve, 20 }},
        &.{ .{ .add, 25 }, .{ .move, 14 }, .{ .carve, 28 }, .{ .move, 14 }, .{ .add, 26 }, .{ .move, 14 } },
    };
    for (strokes) |stroke| {
        for (stroke) |part| {
            var dabs = [2]Dab{ dab, beside };
            for (&dabs) |*d| {
                d.radius = part[1];
                if (part[0] != .move) d.to = d.from;
            }
            try model.stroke(.{ .kind = part[0] }, &dabs);
        }
        model.endStroke();
        states[count] = try .read(&model, Slow.UPPERS);
        count += 1;
    }
    try testing.expect(model.steps.items.len > states.len);

    var failures: usize = 0;
    var at: usize = states.len - 1;
    for ([_]bool{ true, true, true, false, false, false }) |is_undo| {
        const next = if (is_undo) at - 1 else at + 1;
        var i: usize = 0;
        while (true) : (i += 1) {
            // There is room for the leaves of one region, but not for both.
            try leaveRoom(&model, .{ 4096, 0, -4096 });
            const done = model.done;
            const used = model.leaves.used();
            var failing: std.testing.FailingAllocator = .init(gpa, .{ .fail_index = i });
            model.gpa = failing.allocator();
            const result = if (is_undo) model.undo() else model.redo();
            model.gpa = gpa;
            const actual: Slow = try .read(&model, Slow.UPPERS);
            defer actual.deinit();
            try checkModel(&model);
            if (result) |is_done| {
                try testing.expect(is_done);
                try states[next].expectEqual(actual);
                break;
            } else |err| try testing.expectEqual(error.OutOfMemory, err);
            failures += 1;
            try testing.expectEqual(done, model.done);
            try testing.expectEqual(used, model.leaves.used());
            try states[at].expectEqual(actual);
        }
        at = next;
    }
    try testing.expect(failures > 3);
}

test "a region grows back after another one took its room" {
    const gpa = testing.allocator;
    var model: Model = try .create(gpa, .u8, 3);
    defer model.deinit();
    const Part = struct { Brush.Kind, f32, f32 };
    // Two balls, each in a region. A stroke makes the first one small and the
    // other one large, and then the reverse. The move starts a second step.
    const strokes = [2][]const Part{
        &.{ .{ .add, 64, 50 }, .{ .add, 192, 10 } },
        &.{ .{ .carve, 64, 58 }, .{ .add, 64, 10 }, .{ .add, 192, 40 }, .{ .move, 64, 6 }, .{ .add, 64, 51 }, .{ .carve, 192, 48 }, .{ .add, 192, 10 } },
    };
    var counts: [2][2]u32 = undefined;
    for (strokes, &counts) |parts, *count| {
        for (parts) |part| {
            const from = [3]f32{ part[1], 64, 64 };
            const to = [3]f32{ part[1], if (part[0] == .move) 65 else 64, 64 };
            try model.stroke(.{ .kind = part[0] }, &.{.{ .from = from, .to = to, .radius = part[2] }});
        }
        model.endStroke();
        for (count, model.file.lowers.items[0..2]) |*n, *lower| n.* = childCount(lower);
    }
    try testing.expectEqual(2, model.lower_count);
    try testing.expectEqual(3, model.steps.items.len);
    for (counts) |count| try testing.expect(count[0] > 10 * count[1]);
    for ([_]bool{ true, false, true, false }) |is_undo| {
        // There is only as much free room as the second ball needs when it is large.
        try leaveRoom(&model, .{ 128, 0, 0 });
        const is_used = try gpa.alloc(bool, model.leaves.len);
        defer gpa.free(is_used);
        @memset(is_used, false);
        for (model.file.lowers.items[0..2]) |*lower| @memset(is_used[lower.leaf_base..][0..childCount(lower)], true);
        const marker: Leaf = std.mem.bytesToValue(Leaf, &@as([@sizeOf(Leaf)]u8, @splat(0xaa)));
        for (is_used, model.file.leaves.items) |used, *leaf| {
            if (!used) leaf.* = marker;
        }
        for (model.leaves.free.items) |run| @memset(is_used[run.start..][0..run.count], true);
        try testing.expect(if (is_undo) try model.undo() else try model.redo());
        for (counts[@intFromBool(!is_undo)], model.file.lowers.items[0..2]) |n, *lower| try testing.expectEqual(n, childCount(lower));
        // Nothing went to room that the model doesn't know to be free.
        for (is_used, model.file.leaves.items[0..is_used.len]) |used, leaf| {
            if (!used) try testing.expectEqualDeep(marker, leaf);
        }
        try checkModel(&model);
    }
}

test "many strokes take little more room for leaves than the model needs" {
    const gpa = testing.allocator;
    var model: Model = try .create(gpa, .u8, 3);
    defer model.deinit();
    var prng: std.Random.DefaultPrng = .init(1);
    const random = prng.random();
    var mirror: Mirror = .{};
    defer mirror.deinit();
    // The model grows from nothing, and most of it stays the same in each stroke.
    for (0..300) |i| {
        var dab: Dab = .{ .from = undefined, .to = undefined, .radius = 4 };
        for (&dab.from) |*v| v.* = 100 * random.float(f32);
        dab.to = dab.from;
        const kinds = [_]Brush.Kind{ .add, .add, .carve, .paint };
        try model.stroke(.{ .kind = kinds[i % 4], .color = .{ 1, 2, 3, 255 } }, &.{dab});
        model.endStroke();
        try mirror.follow(&model);
    }
    var count: u32 = 0;
    for (model.file.lowers.items[0..model.lower_count]) |*lower| count += childCount(lower);
    try testing.expect(count > 1000);
    // Most are of one region, whose list is there twice when it has to move.
    try testing.expect(model.leaves.len < 3 * count);
    // A dab is in at most 27 leaves, and changes the surface in some around it.
    try testing.expect(model.kept / model.steps.items.len < 40_000);
    try checkModel(&model);
    while (try model.undo()) {}
    for (model.file.lowers.items[0..model.lower_count]) |*lower| try testing.expectEqual(0, childCount(lower));
    try testing.expectEqual(0, model.leaves.used());
    try mirror.follow(&model);
    try checkUsed(&model);
}

test "a leaf that loses its surface gives back its room" {
    const gpa = testing.allocator;
    var model: Model = try .create(gpa, .u16, 3);
    defer model.deinit();
    // The surface moves out of the first leaf, which still has values then.
    for ([_]f32{ 1.5, 8.5 }) |radius| {
        try model.stroke(.{ .kind = .add }, &.{.{ .from = @splat(3.5), .to = @splat(3.5), .radius = radius }});
        model.endStroke();
        const leaf = &model.file.leaves.items[model.leafIn(model.regionAt(@splat(0)), 0).node().?];
        try testing.expect(picovdb.countWords(&leaf.words).values > 0);
        try testing.expectEqual(radius > 2, picovdb.countWords(&leaf.words).children == 0);
    }
    try checkUsed(&model);
}

test "the oldest steps go when the limit is reached" {
    const gpa = testing.allocator;
    var model: Model = try .create(gpa, .u16, 3);
    defer model.deinit();
    for (0..12) |i| {
        try model.stroke(.{ .kind = .add }, &.{ball(@floatFromInt(i), 5)});
        model.endStroke();
    }
    try testing.expectEqual(12, model.steps.items.len);
    var sum: usize = 0;
    for (model.steps.items) |*step| {
        try testing.expect(step.size > 0);
        sum += step.size;
    }
    try testing.expectEqual(sum, model.kept);
    for (0..5) |_| try testing.expect(try model.undo());
    const limit = model.kept / 2;
    model.setUndoLimit(limit);
    try testing.expect(model.kept <= limit and model.kept > 0);
    try checkModel(&model);
    var numbers = model.history();
    try testing.expect(numbers.oldest > 0 and numbers.oldest < 7);
    try testing.expectEqual(7, numbers.current);
    try testing.expectEqual(12, numbers.newest);
    var count = numbers.newest - numbers.current;
    while (try model.redo()) count -= 1;
    try testing.expectEqual(0, count);
    count = model.history().current - numbers.oldest;
    while (try model.undo()) : (count -= 1) try checkModel(&model);
    try testing.expectEqual(0, count);
    try testing.expect(model.steps.items.len < 12);
    // One that changes nothing has no number.
    try model.stroke(.{ .kind = .carve }, &.{ball(100, 5)});
    model.endStroke();
    try testing.expectEqual(Model.History{ .oldest = numbers.oldest, .current = numbers.oldest, .newest = 12 }, model.history());
    // Steps that are undone take room too.
    model.setUndoLimit(0);
    try testing.expectEqual(0, model.steps.items.len);
    try testing.expectEqual(Model.History{ .oldest = numbers.oldest, .current = numbers.oldest, .newest = numbers.oldest }, model.history());
    try checkModel(&model);
    // A stroke of more steps than one is dropped as one.
    try model.stroke(.{ .kind = .add }, &.{ball(2, 7)});
    try model.stroke(.{ .kind = .move }, &.{.{ .from = .{ 4096, 0, -4096 }, .to = .{ 4096, 3, -4096 }, .radius = 8 }});
    try testing.expectEqual(2, model.steps.items.len);
    numbers.current = numbers.oldest + 1;
    numbers.newest = numbers.current;
    try testing.expectEqual(numbers, model.history());
    model.endStroke();
    numbers.oldest += 1;
    try testing.expectEqual(numbers, model.history());
}

test "a shape larger than a region is inside all through" {
    const gpa = testing.allocator;
    var model: Model = try .create(gpa, .u16, 3);
    defer model.deinit();
    // Regions in it that are all inside have a node, as they may be edited more.
    const dab: Dab = .{ .from = .{ 60, 70, 80 }, .to = .{ 60, 70, 300 }, .radius = 150 };
    try model.stroke(.{ .kind = .add }, &.{dab});
    try checkModel(&model);
    var accessor: picovdb.Accessor = .init(&model.file, model.grid());
    var prng: std.Random.DefaultPrng = .init(1);
    const random = prng.random();
    for (0..50_000) |_| {
        const ijk = [3]i32{ random.intRangeAtMost(i32, -120, 240), random.intRangeAtMost(i32, -120, 240), random.intRangeAtMost(i32, -100, 480) };
        const d = std.math.clamp(dab.distance(1, pointOf(ijk))[0], -3, 3);
        try testing.expectApproxEqAbs(d, accessor.getValue(ijk), 1e-4);
    }
    // Carving all of it leaves nothing in the file.
    var larger = dab;
    larger.radius += 7; // clear of the band on both sides
    try model.stroke(.{ .kind = .carve }, &.{larger});
    var file: picovdb.File = .{};
    defer file.deinit(gpa);
    try model.save(&file, "");
    try testing.expectEqual(0, file.leaves.items.len);
    try testing.expectEqual(0, file.lowers.items.len);
    try testing.expectEqual(0, file.uppers.items.len);
}

test "a region that is added moves those after it" {
    const gpa = testing.allocator;
    var model: Model = try .create(gpa, .u16, 3);
    defer model.deinit();
    var mirror: Mirror = .{};
    defer mirror.deinit();
    // Twice in one region, then in one before it, and in one of another upper node.
    const places = [_]f32{ 300, 310, 60, -60, 180 };
    for (places) |place| {
        try model.stroke(.{ .kind = .add }, &.{.{ .from = @splat(place), .to = @splat(place), .radius = 8 }});
        model.endStroke();
        try checkModel(&model);
        try mirror.follow(&model);
    }
    try testing.expectEqual(4, model.lower_count);
    for (0..2) |_| {
        for (places) |_| {
            try testing.expect(try model.undo());
            try checkModel(&model);
            try mirror.follow(&model);
        }
        for (places) |_| {
            try testing.expect(try model.redo());
            try checkModel(&model);
            try mirror.follow(&model);
        }
    }
}

test "a surface goes across a whole leaf in one call" {
    const gpa = testing.allocator;
    for (0..24) |i| {
        // Along each axis, from each voxel of a leaf.
        const offset = @as(f32, @floatFromInt(i / 3)) - 12;
        var model: Model = try .create(gpa, .u16, 3);
        defer model.deinit();
        try model.stroke(.{ .kind = .add }, &.{ball(offset, 7)});
        var slow: Slow = try .read(&model, Slow.UPPERS);
        defer slow.deinit();
        var way: Slow.Way = .{};
        defer way.deinit();
        slow.way = &way;
        var dabs = [_]Dab{ball(offset, 12)};
        // The surface is in the middle of the brush, where it moves furthest.
        dabs[0].from[i % 3] += 7;
        dabs[0].to[i % 3] += 7 + 12;
        try slow.stroke(model.grid(), .{ .kind = .move }, &dabs, @splat(0));
        try model.stroke(.{ .kind = .move }, &dabs);
        const actual: Slow = try .read(&model, Slow.UPPERS);
        defer actual.deinit();
        try slow.expectEqual(actual);
        try checkModel(&model);
    }
}

test "smoothing takes the surface into a region that was inside all through" {
    const gpa = testing.allocator;
    var file: picovdb.File = .{};
    defer file.deinit(gpa);
    const corner = Slow.REGIONS;
    {
        // The region from the corner up, and the corner of a solid around it.
        var solid: Model = try .create(gpa, .u16, 3);
        defer solid.deinit();
        var middle: [3]f32 = undefined;
        for (&middle, corner) |*v, at| v.* = @floatFromInt(at + 64);
        try solid.stroke(.{ .kind = .add }, &.{.{ .from = middle, .to = middle, .radius = 118 }});
        for (0..3) |axis| {
            var at: [3]f32 = undefined;
            for (&at, corner) |*v, c| v.* = @floatFromInt(c);
            at[axis] -= 1003.2;
            try solid.stroke(.{ .kind = .carve }, &.{.{ .from = at, .to = at, .radius = 1000 }});
        }
        try solid.save(&file, "");
    }
    var model: Model = try .open(gpa, &file, 0, null);
    defer model.deinit();
    try testing.expectEqual(Slot.inside, model.regionAt(corner));
    // At the corner, then at a face with leaves behind it that are inside.
    for ([_]i32{ 0, 30 }, [_]f32{ 17, 14 }) |along, radius| {
        const middle = [3]i32{ corner[0], corner[1] + along, corner[2] + along };
        var slow: Slow = try .read(&model, middle);
        defer slow.deinit();
        var at: [3]f32 = undefined;
        for (&at, middle) |*v, m| v.* = @floatFromInt(m);
        const dabs = [_]Dab{.{ .from = at, .to = at, .radius = radius }};
        for (0..4) |_| {
            try slow.stroke(model.grid(), .{ .kind = .smooth }, &dabs, @splat(0));
            try model.stroke(.{ .kind = .smooth }, &dabs);
        }
        const actual: Slow = try .read(&model, middle);
        defer actual.deinit();
        try slow.expectEqual(actual);
        try checkModel(&model);
    }
    try testing.expect(model.regionAt(corner).node() != null);
}

test "paint moves with the surface, and a long stroke is still one to undo" {
    const gpa = testing.allocator;
    var model: Model = try .create(gpa, .u8, 3);
    defer model.deinit();
    // A spot of paint on a nearly flat surface at z = 0.
    try model.stroke(.{ .kind = .add }, &.{.{ .from = .{ 0, 0, -400 }, .to = .{ 0, 0, -400 }, .radius = 400 }});
    const spot: Dab = .{ .from = @splat(0), .to = @splat(0), .radius = 6 };
    try model.stroke(.{ .kind = .paint, .color = .{ 1, 2, 3, 255 } }, &.{spot});
    model.endStroke();
    var states: [3]Slow = undefined;
    for (&states, 0..) |*state, stroke| {
        if (stroke > 0) {
            // By less than half a voxel a call, so none of them moves paint by a whole one.
            var dab: Dab = .{ .from = @splat(0), .to = @splat(0), .radius = if (stroke == 1) 15 else 3 };
            for (0..60) |i| {
                dab.from = dab.to;
                dab.to[0] += 0.2;
                dab.to[1] += if (stroke == 1) 0 else if (i % 4 < 2) 0.8 else -0.8;
                try model.stroke(.{ .kind = .move }, &.{dab});
            }
            if (stroke == 1) {
                // A voxel is painted if it came from the spot.
                try testing.expectEqual(2, model.steps.items.len);
                var accessor: picovdb.Accessor = .init(&model.file, model.grid());
                var painted: usize = 0;
                for (0..48 * 48) |n| {
                    var ijk = [3]i32{ @as(i32, @intCast(n / 48)) - 20, @as(i32, @intCast(n % 48)) - 24, 2 };
                    while (ijk[2] > -6) : (ijk[2] -= 1) {
                        _ = accessor.get(ijk);
                        const index = accessor.surfaceIndex() orelse continue;
                        var middle = pointOf(ijk);
                        for (&middle) |*v| v.* += @splat(0.5);
                        const away = spot.distance(1, model.path.trace(1, middle).at)[0];
                        const is_painted = model.colorsAt(index, 1)[0][3] > 0;
                        painted += @intFromBool(is_painted);
                        if (@abs(away) > 1.8) try testing.expectEqual(away < 0, is_painted);
                    }
                }
                try testing.expect(painted > 80);
            }
            model.endStroke();
        }
        state.* = try .read(&model, @splat(0));
    }
    defer for (states) |state| state.deinit();
    try testing.expect(model.steps.items.len > 3); // the second one has several steps
    try testing.expect(!std.mem.eql(u8, std.mem.sliceAsBytes(states[1].voxels), std.mem.sliceAsBytes(states[2].voxels)));
    for ([_]bool{ true, false, true, false }) |is_undo| {
        for (0..2) |i| {
            try testing.expect(if (is_undo) try model.undo() else try model.redo());
            const actual: Slow = try .read(&model, @splat(0));
            defer actual.deinit();
            try states[if (is_undo) 1 - i else i + 1].expectEqual(actual);
            try checkModel(&model);
        }
    }
    // Its steps go together too.
    model.setUndoLimit(model.kept - 1);
    try testing.expect(try model.undo());
    try testing.expect(try model.undo());
    try testing.expect(!try model.undo());
    model.setUndoLimit(model.kept - 1);
    try testing.expect(try model.redo());
    try testing.expect(!try model.redo());
    try checkModel(&model);
}

test "one long move is like many short ones" {
    const gpa = testing.allocator;
    var models: [2]Model = undefined;
    for (&models, [_]usize{ 1, 20 }, 0..) |*model, calls, i| {
        errdefer for (models[0..i]) |*other| other.deinit();
        model.* = try .create(gpa, .f32, 3);
        errdefer model.deinit();
        try model.stroke(.{ .kind = .add }, &.{.{ .from = @splat(0), .to = @splat(0), .radius = 20 }});
        var dab: Dab = .{ .from = undefined, .to = .{ 20, 0, 0 }, .radius = 16 };
        for (0..calls) |_| {
            dab.from = dab.to;
            dab.to[0] += 40 / @as(f32, @floatFromInt(calls));
            try model.stroke(.{ .kind = .move }, &.{dab});
        }
        try checkModel(model);
    }
    defer for (&models) |*model| model.deinit();
    var long: picovdb.Accessor = .init(&models[0].file, models[0].grid());
    var short: picovdb.Accessor = .init(&models[1].file, models[1].grid());
    // The tip is past the leaves next to those that had a surface.
    try testing.expect(short.getValue(.{ 55, 0, 0 }) < 0);
    for (0..80) |x| for (0..20) |y| for (0..20) |z| {
        const ijk = [3]i32{ @intCast(x), @intCast(y), @intCast(z) };
        try testing.expectApproxEqAbs(short.getValue(ijk), long.getValue(ijk), 0.3);
    };
}

test "a wide brush that goes back leaves all as it was" {
    // It is over more leaves than Past has places for.
    const gpa = testing.allocator;
    var model: Model = try .create(gpa, .f32, 2);
    defer model.deinit();
    try model.stroke(.{ .kind = .add }, &.{.{ .from = .{ -100, 0, 0 }, .to = .{ 100, 0, 0 }, .radius = 5 }});
    model.endStroke();
    var accessor: picovdb.Accessor = .init(&model.file, model.grid());
    var before: [200][8]f32 = undefined;
    for (&before, 0..) |*row, x| for (row, 0..) |*value, y| {
        value.* = accessor.getValue(.{ @as(i32, @intCast(x)) - 100, @intCast(y), 0 });
    };
    const there: Dab = .{ .from = @splat(0), .to = .{ 0, 6, 0 }, .radius = 100 };
    const back: Dab = .{ .from = there.to, .to = there.from, .radius = 100 };
    for ([_]Dab{ there, back }, [_]bool{ true, false }) |dab, is_moved| {
        try model.stroke(.{ .kind = .move }, &.{dab});
        accessor = .init(&model.file, model.grid());
        var most: f32 = 0;
        for (&before, 0..) |*row, x| for (row, 0..) |value, y| {
            most = @max(most, @abs(accessor.getValue(.{ @as(i32, @intCast(x)) - 100, @intCast(y), 0 }) - value));
        };
        try testing.expect(if (is_moved) most > 2 else most < 0.1);
    }
    try checkModel(&model);
}

test "paint changes no shape, and a wide brush stays with the model" {
    const gpa = testing.allocator;
    var model: Model = try .create(gpa, .u16, 3);
    defer model.deinit();
    var regions: [20][3]i32 = undefined;
    const wide: Dab = .{ .from = @splat(0), .to = .{ 0, 1, 0 }, .radius = 1 << 21 };
    for ([_]Brush.Kind{ .carve, .paint, .smooth, .move }) |kind| {
        try model.stroke(.{ .kind = kind, .color = .{ 1, 2, 3, 255 } }, &.{wide});
        try testing.expectEqual(0, model.steps.items.len);
    }
    try model.stroke(.{ .kind = .add, .color = .{ 9, 9, 9, 0 } }, &.{ball(0, 9)});
    try testing.expectEqual(NONE, model.grid().colors); // no paint
    model.endStroke();
    try testing.expectEqual(8, model.takeChangedRegions(&regions));
    try model.stroke(.{ .kind = .paint, .color = .{ 1, 2, 3, 255 } }, &.{wide});
    try testing.expect(try model.undo());
    try testing.expect(try model.redo());
    try testing.expectEqual(0, model.takeChangedRegions(&regions));
    const slow: Slow = try .read(&model, Slow.UPPERS);
    defer slow.deinit();
    for (slow.voxels) |voxel| try testing.expectEqual(voxel.surface, std.mem.eql(u8, &voxel.color, &.{ 1, 2, 3, 255 }));
    for ([_]Brush.Kind{ .smooth, .move }) |kind| {
        try model.stroke(.{ .kind = kind }, &.{wide});
        try testing.expectEqual(8, model.takeChangedRegions(&regions));
    }
    try model.stroke(.{ .kind = .carve }, &.{wide});
    try testing.expectEqual(8, model.takeChangedRegions(&regions));
    for (model.file.lowers.items[0..model.lower_count]) |*lower| try testing.expectEqual(0, childCount(lower));
}

test "bad dabs, brushes and grids are refused" {
    const gpa = testing.allocator;
    var model: Model = try .create(gpa, .u8, 3);
    defer model.deinit();
    const good = ball(0, 5);
    for ([_]f32{ 0, -1, std.math.inf(f32), std.math.nan(f32), 1e9 }) |bad| {
        var dab = good;
        dab.radius = bad;
        try testing.expectError(error.BadDab, model.stroke(.{ .kind = .add }, &.{ good, dab }));
        dab = good;
        dab.to[1] = if (bad == 0 or bad == -1) -1e9 else bad;
        try testing.expectError(error.BadDab, model.stroke(.{ .kind = .add }, &.{ good, dab }));
    }
    for ([_]f32{ -0.1, 1.1, std.math.nan(f32) }) |bad| {
        for ([_]Brush.Kind{ .smooth, .move }) |kind| try testing.expectError(error.BadBrush, model.stroke(.{ .kind = kind, .strength = bad }, &.{good}));
    }
    var far = good;
    far.to[0] += 257 * far.radius;
    try testing.expectError(error.BadDab, model.stroke(.{ .kind = .move }, &.{ good, far }));
    try testing.expectEqual(0, model.steps.items.len);
    try model.stroke(.{ .kind = .add }, &.{});
    try testing.expect(!try model.undo());
    try testing.expect(!try model.redo());

    var file: picovdb.File = .{};
    defer file.deinit(gpa);
    try model.save(&file, "");
    file.grids.items[0].kind = @backingInt(picovdb.Kind.density);
    try testing.expectError(error.UnsupportedGrid, Model.open(gpa, &file, 0, null));
}

test "a value that is read and stored again stays the same" {
    for ([_]f32{ 0.7, 1.5, 2.9, 3, 4.1, 10 }) |half_width| {
        inline for ([_]Format{ .u8, .u16 }) |format| {
            const gpa = testing.allocator;
            var model: Model = try .create(gpa, format, half_width);
            defer model.deinit();
            const codec: Codec(format) = .init(model.grid());
            for (0..@as(u32, std.math.maxInt(Stored(format))) + 1) |i| {
                const stored: @Vector(1, Stored(format)) = @splat(@intCast(i));
                try testing.expectEqual(codec.load(1, stored), codec.load(1, codec.store(1, codec.load(1, stored))));
            }
        }
    }
}
