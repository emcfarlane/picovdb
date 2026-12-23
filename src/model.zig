//! A grid that can be edited. Nodes, values and paint are in any order in its
//! arrays, with free room between them, so that an edit only touches what it
//! changes. Shaders and the file writer read them as they are.
//!
//! An edit works on leaves and writes regions. A region is a lower node with
//! its leaves. For each leaf near a dab the edit works out new values, then
//! which voxels the surface now passes through, and writes both to free room.
//! The first time that a stroke writes to a region, it gives the region a new
//! run of leaves and keeps the old node. Undo puts the old node back, and all
//! that it needs is still there.

const std = @import("std");
const testing = std.testing;
const Allocator = std.mem.Allocator;
const picovdb = @import("picovdb.zig");
const color = @import("color.zig");
const room = @import("room.zig");
const Room = room.Room;
const Format = picovdb.Format;
const Stored = picovdb.Stored;
const Leaf = picovdb.Leaf;
const Lower = picovdb.Lower;
const LowerMask = picovdb.LowerMask;
const NONE = picovdb.NONE;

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
    fn distance(self: *const Dab, comptime n: comptime_int, at: [3]@Vector(n, f32)) @Vector(n, f32) {
        const Many = @Vector(n, f32);
        const zero: Many = @splat(0);
        var along: Many = zero;
        var length: f32 = 0;
        for (self.from, self.to, at) |from, to, v| {
            along += (v - @as(Many, @splat(from))) * @as(Many, @splat(to - from));
            length += (to - from) * (to - from);
        }
        if (length > 0) along = @min(@max(along / @as(Many, @splat(length)), zero), @as(Many, @splat(1)));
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

    pub const Kind = enum { add, carve, paint };
};

/// The arrays of a model. The data of its channels comes after these.
pub const Array = enum(u32) { grids, roots, uppers, lowers, leaves, values, _ };

/// The number of the first channel's array.
const CHANNELS = std.enums.values(Array).len;

/// Bytes of an array that changed.
pub const Range = extern struct { array: u32, offset: usize, len: usize };

pub const Model = struct {
    gpa: Allocator,
    /// The arrays, with one grid. Only this file writes to them, as changes are
    /// kept track of. The data of the channels is an exception.
    file: picovdb.File = .{},
    /// What a new voxel has in each channel.
    fills: std.ArrayList([]u8) = .empty,

    /// Room for the values, for what surface voxels have, and for leaves.
    values: Room = .init(16, 0),
    surface: Room = .init(8, 0),
    leaves: Room = .init(64, 0),
    /// Lower nodes in use. The array holds more.
    lower_count: u32 = 0,

    changes: std.ArrayList(room.Changes) = .empty,
    /// The regions whose shape changed, by their first voxel.
    changed_regions: std.AutoArrayHashMapUnmanaged([3]i32, void) = .empty,

    /// The strokes that can be undone, then those that can be redone.
    steps: std.ArrayList(Step) = .empty,
    done: usize = 0,
    /// The last step that was done gets more.
    in_stroke: bool = false,
    /// Bytes that only the steps need, and how many they may.
    kept: usize = 0,
    undo_limit: usize = std.math.maxInt(usize),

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

    /// A model of a grid of a file. The file can go once it returns.
    pub fn open(gpa: Allocator, file: *const picovdb.File, index: usize) (Error || error{UnsupportedGrid})!Model {
        const source = &file.grids.items[index];
        if (source.kind != @backingInt(picovdb.Kind.distance) or !(source.outside > 0) or !(source.inside < 0)) return error.UnsupportedGrid;
        var self: Model = .{ .gpa = gpa };
        errdefer self.deinit();
        try picovdb.copyGrid(gpa, &self.file, file, index, "");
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
        for (self.steps.items) |*step| step.regions.deinit(gpa);
        self.steps.deinit(gpa);
        self.edit.deinit(gpa);
        self.* = undefined;
    }

    /// Adds the model to a file as a grid. Coarser levels are up to the caller.
    pub fn save(self: *const Model, file: *picovdb.File, name: []const u8) Error!void {
        try picovdb.copyGrid(self.gpa, file, &self.file, 0, name);
    }

    /// Applies a brush along some dabs, which act as one shape together. All
    /// strokes until endStroke are one step to undo. After an error the model
    /// is as it was before the call.
    pub fn stroke(self: *Model, with: Brush, dabs: []const Dab) (Error || error{BadDab})!void {
        for (dabs) |*dab| if (!dab.isValid()) return error.BadDab;
        var brush = with;
        if (brush.color[3] == 0) brush.color = @splat(0); // bare
        defer self.edit.clear();
        errdefer self.abandon();
        switch (self.format()) {
            _ => unreachable,
            inline else => |f| switch (brush.kind) {
                .add, .carve => {
                    try self.eachLeaf(dabs, self.band(), Reshape(f){ .is_add = brush.kind == .add, .codec = .init(self.grid()) });
                    try self.resurface(f, brush, dabs);
                },
                .paint => try self.eachLeaf(dabs, 1, Paint{ .color = brush.color }),
            },
        }
        try self.commit(brush.kind != .paint);
    }

    /// Ends a step to undo. The next stroke starts another.
    pub fn endStroke(self: *Model) void {
        if (!self.in_stroke) return;
        self.in_stroke = false;
        const step = &self.steps.items[self.done - 1];
        step.size = self.sizeOf(step);
        self.kept += step.size;
        self.trim();
    }

    /// Returns false if there is nothing to undo.
    pub fn undo(self: *Model) Error!bool {
        self.endStroke();
        if (self.done == 0) return false;
        try self.exchange(self.done - 1);
        self.done -= 1;
        return true;
    }

    /// Returns false if there is nothing to redo.
    pub fn redo(self: *Model) Error!bool {
        self.endStroke();
        if (self.done == self.steps.items.len) return false;
        try self.exchange(self.done);
        self.done += 1;
        return true;
    }

    /// The most bytes that steps to undo may take. The oldest go first.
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
        self.values = .init(self.values.step, std.math.cast(u32, values_end) orelse return error.GridTooLarge);
        self.surface = .init(self.surface.step, surface_end);
        self.leaves = .init(self.leaves.step, @intCast(file.leaves.items.len));

        // A quarter more than there is, so that the first edits needn't grow anything.
        const quarter = struct {
            fn quarter(of: *const Room) !u32 {
                return of.rounded(@as(u64, of.end) + of.end / 4);
            }
        }.quarter;
        try self.layOut(try quarter(&self.values), try quarter(&self.surface), painted);
        try self.growLeaves(try quarter(&self.leaves));
        try self.growItems(Lower, .lowers, &file.lowers, self.lower_count + self.lower_count / 4 + 1);
        try self.growItems(picovdb.Upper, .uppers, &file.uppers, file.uppers.items.len + 1);
        try self.growItems(picovdb.Root, .roots, &file.roots, file.uppers.items.len);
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

    fn takeLeaves(self: *Model, count: u32) Error!u32 {
        return self.leaves.take(count) orelse {
            try self.growLeaves(try self.leaves.grown(count));
            return self.leaves.take(count).?;
        };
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

        fn deinit(self: *Edit, gpa: Allocator) void {
            inline for (comptime std.meta.fieldNames(Edit)) |name| @field(self, name).deinit(gpa);
        }

        fn clear(self: *Edit) void {
            inline for (comptime std.meta.fieldNames(Edit)) |name| @field(self, name).clearRetainingCapacity();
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
        /// The node to be, and if it gets a run of leaves of its own.
        words: [128]picovdb.MaskWord = undefined,
        run: ?u32 = null,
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
        var low, var high = nodesNear(dabs, reach, 7) orelse return;
        if (!visitor.wants(.outside)) {
            // Then it wants nothing where no upper node is.
            var box: picovdb.Box = .empty;
            for (self.file.roots.items[0..self.grid().upper_count]) |*root| {
                const upper = picovdb.keyToCoord(root.key);
                box.add(upper, .{ upper[0] + 4095, upper[1] + 4095, upper[2] + 4095 });
            }
            for (&low, &high, box.min, box.max) |*from, *to, min, max| {
                from.* = @max(from.*, min);
                to.* = @min(to.*, max);
            }
        }
        var region: [3]i32 = undefined;
        region[0] = low[0];
        while (region[0] <= high[0]) : (region[0] += 128) {
            region[1] = low[1];
            while (region[1] <= high[1]) : (region[1] += 128) {
                region[2] = low[2];
                while (region[2] <= high[2]) : (region[2] += 128) {
                    const old = self.regionAt(region);
                    if (old.node() == null and !visitor.wants(old)) continue;
                    near.clearRetainingCapacity();
                    for (dabs) |dab| {
                        if (dab.distance(1, middleOf(region, 128))[0] < reach + 63.5 * @sqrt(3.0) + 0.1) try near.append(self.gpa, dab);
                    }
                    const first, const last = nodesNear(near.items, reach, 3) orelse continue;
                    var leaf: [3]i32 = undefined;
                    leaf[0] = @max(first[0], region[0]);
                    while (leaf[0] <= @min(last[0], region[0] + 120)) : (leaf[0] += 8) {
                        leaf[1] = @max(first[1], region[1]);
                        while (leaf[1] <= @min(last[1], region[1] + 120)) : (leaf[1] += 8) {
                            leaf[2] = @max(first[2], region[2]);
                            while (leaf[2] <= @min(last[2], region[2] + 120)) : (leaf[2] += 8) {
                                const slot = picovdb.lowerCoordToOffset(leaf);
                                const old_leaf = self.leafIn(old, slot);
                                if (!visitor.wants(old_leaf)) continue;
                                const distance = nearest(1, near.items, middleOf(leaf, 8))[0];
                                if (distance >= reach + LEAF_RADIUS) continue;
                                try visitor.visit(self, .{ .region = region, .slot = slot, .origin = leaf, .old = old_leaf, .distance = distance, .near = near.items });
                            }
                        }
                    }
                }
            }
        }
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
                const outside: Eight = @splat(self.codec.outside);
                const inside: Eight = @splat(self.codec.inside);
                var old: [512]f32 = undefined;
                if (at.old.node()) |leaf| self.codec.unpack(model, &model.file.leaves.items[leaf], &old) else @memset(&old, if (at.old == .inside) self.codec.inside else self.codec.outside);

                var new: NewLeaf = .{ .planes = undefined, .old = at.old.node(), .record = undefined };
                var values: [512]Stored(f) = undefined;
                var any_moved: u64 = 0;
                var count: u32 = 0;
                for (0..8) |x| {
                    var negative: u64 = 0;
                    var not_positive: u64 = 0;
                    var stored: u64 = 0;
                    var moved: u64 = 0;
                    for (0..8) |y| {
                        const n = x * 64 + y * 8;
                        const z: Eight = .{ 0, 1, 2, 3, 4, 5, 6, 7 };
                        const distance = nearest(8, at.near, .{
                            @splat(@floatFromInt(at.origin[0] + @as(i32, @intCast(x)))),
                            @splat(@floatFromInt(at.origin[1] + @as(i32, @intCast(y)))),
                            @as(Eight, @splat(@floatFromInt(at.origin[2]))) + z,
                        });
                        const before: Eight = old[n..][0..8].*;
                        const after = if (self.is_add) @min(before, distance) else @max(before, -distance);
                        const packed_values = self.codec.store(8, after);
                        values[n..][0..8].* = packed_values;
                        // What a shader will read.
                        const seen = self.codec.load(8, packed_values);
                        const is_out = bitsOf(after >= outside) | bitsOf(seen >= outside);
                        const is_in = (bitsOf(after <= inside) | bitsOf(seen <= inside)) & ~is_out;
                        const is_stored = ~(is_out | is_in);
                        const shift: u6 = @intCast(y * 8);
                        negative |= @as(u64, is_in | (is_stored & bitsOf(seen < @as(Eight, @splat(0))))) << shift;
                        not_positive |= @as(u64, is_in | (is_stored & bitsOf(seen <= @as(Eight, @splat(0))))) << shift;
                        stored |= @as(u64, is_stored) << shift;
                        moved |= @as(u64, (is_out & bitsOf(before != outside)) | (is_in & bitsOf(before != inside)) | (is_stored & bitsOf(before != seen))) << shift;
                    }
                    new.planes.negative[x] = negative;
                    new.planes.not_positive[x] = not_positive;
                    new.planes.stored[x] = stored;
                    new.moved[x] = moved;
                    any_moved |= moved;
                    count += @popCount(stored);
                }
                if (any_moved == 0) return;

                const index = try model.editRegion(at.region);
                const side = new.planes.negative[0];
                const is_one_side = count == 0 and (side == 0 or side == ~@as(u64, 0)) and std.mem.allEqual(u64, &new.planes.negative, side);
                if (!is_one_side) {
                    try model.edit.leaves.ensureUnusedCapacity(model.gpa, 1);
                    new.record.value_base = try model.takeValues(count);
                    new.has_values = true;
                    const out = model.valuesAs(f, new.record.value_base, count);
                    var k: usize = 0;
                    for (new.planes.stored, 0..) |plane, x| {
                        var bits = plane;
                        while (bits != 0) : (bits &= bits - 1) {
                            out[k] = values[x * 64 + @ctz(bits)];
                            k += 1;
                        }
                    }
                    model.mark(.values, new.record.value_base, count, @sizeOf(Stored(f)));
                }
                const region = &model.edit.regions.values()[index];
                region.changed.set(at.slot);
                region.cells[at.slot] = if (is_one_side) (if (side == 0) .outside else .inside) else .of(model.edit.leaves.items.len);
                if (!is_one_side) model.edit.leaves.appendAssumeCapacity(new);
            }
        };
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
                    const region = try self.regionOf(below, r); // the regions may move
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
                    cell.* = try self.cellAt(f, codec, try self.regionOf(at, r), picovdb.lowerCoordToOffset(at));
                }
                var negative: [8]*const [8]u64 = undefined;
                var not_positive: [8]*const [8]u64 = undefined;
                for (cells, &negative, &not_positive) |cell, *a, *b| {
                    const planes = if (cell.leaf()) |i| &edit.leaves.items[i].planes else if (cell == .inside) &Planes.inside else &Planes.outside;
                    a.* = &planes.negative;
                    b.* = &planes.not_positive;
                }
                var surface: [8]u64 = undefined;
                for (&surface, edit.leaves.items[index].planes.stored, 0..) |*plane, stored, x| plane.* = stored & (crossing(&negative, x) | crossing(&not_positive, x));
                if (try self.writeLeaf(brush, dabs, origin, @intCast(slot), index, &surface)) edit.regions.values()[r].write.set(slot);
            }
        }
    }

    /// The region that holds a leaf. It is mostly the one with index r.
    fn regionOf(self: *Model, leaf: [3]i32, r: usize) Error!usize {
        const origin: [3]i32 = .{ leaf[0] & ~@as(i32, 127), leaf[1] & ~@as(i32, 127), leaf[2] & ~@as(i32, 127) };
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

    /// Makes the record of a new leaf, and moves what its voxels have besides
    /// the shape. Returns false if the leaf stays as it is.
    fn writeLeaf(self: *Model, brush: Brush, dabs: []const Dab, origin: [3]i32, slot: u32, index: u32, surface: *const [8]u64) Error!bool {
        const new = &self.edit.leaves.items[index];
        const old: ?Leaf = if (new.old) |leaf| self.file.leaves.items[leaf] else null; // a copy, as the array may grow
        const was: [8]u64 = if (old) |*leaf| surfaceOf(leaf) else @splat(0);
        const same_surface = std.mem.eql(u64, &was, surface);
        if (!new.has_values and same_surface) return false;
        if (brush.color[3] > 0 and self.grid().colors == NONE) try self.layOut(self.values.len, self.surface.len, true);

        // New surface has the paint of the brush. So has a voxel that was on the
        // surface before, if the brush gave it its value and the surface of the
        // brush passes through its cell.
        var painted: [8]u64 = undefined;
        for (&painted, surface, was) |*plane, now, before| plane.* = now & ~before;
        if (self.hasPaint()) {
            const near = &self.edit.near;
            near.clearRetainingCapacity();
            for (0..8) |x| {
                var bits = surface[x] & was[x] & new.moved[x];
                if (bits != 0 and near.items.len == 0) {
                    for (dabs) |dab| if (dab.distance(1, middleOf(origin, 8))[0] < LEAF_RADIUS + 2) try near.append(self.gpa, dab);
                }
                while (bits != 0) : (bits &= bits - 1) {
                    if (passesThrough(near.items, picovdb.slotOrigin(origin, @intCast(x * 64 + @ctz(bits)), 0, 3))) painted[x] |= bits & -%bits;
                }
            }
        }

        const record = &new.record;
        record.slot = slot;
        if (!new.has_values) record.value_base = old.?.value_base;
        var counts: picovdb.Counts = .{ .children = 0, .values = 0 };
        for (&record.words, 0..) |*word, w| {
            const shift: u6 = @intCast(w % 2 * 32);
            const stored: u32 = @truncate(new.planes.stored[w / 2] >> shift);
            const negative: u32 = @truncate(new.planes.negative[w / 2] >> shift);
            const on_surface: u32 = @truncate(surface[w / 2] >> shift);
            word.* = .{ .state = (negative & ~stored) | on_surface, .value = stored, .counts = counts.children << 16 | counts.values };
            counts.children += @popCount(on_surface);
            counts.values += @popCount(stored);
        }
        if (same_surface and std.mem.allEqual(u64, &painted, 0)) {
            record.surface_base = if (old) |*leaf| leaf.surface_base else 0;
        } else {
            record.surface_base = try self.takeSurface(counts.children);
            new.has_surface = true;
            if (self.hasPaint()) {
                var from: [512]u32 = undefined;
                findSources(&from, surface, &was, &painted, if (old) |*leaf| leaf.surface_base else 0);
                self.moveSurface(from[0..counts.children], record.surface_base, brush.color);
            }
        }
        if (new.has_values) {
            for (self.file.channels.items) |*own| {
                if (own.on == .active) break;
            } else return true;
            var from: [512]u32 = undefined;
            const had: [8]u64 = if (old) |*leaf| storedOf(leaf) else @splat(0);
            findSources(&from, &new.planes.stored, &had, &@as([8]u64, @splat(0)), if (old) |*leaf| leaf.value_base else 0);
            for (0..self.file.channels.items.len) |c| if (self.file.channels.items[c].on == .active) self.moveChannel(c, from[0..counts.values], record.value_base);
        }
        return true;
    }

    /// If surface voxels have anything besides the shape.
    fn hasPaint(self: *const Model) bool {
        if (self.grid().colors != NONE) return true;
        for (self.file.channels.items) |*own| if (own.on == .surface) return true;
        return false;
    }

    /// Copies what surface voxels have to a new run. NONE stands for a new one.
    fn moveSurface(self: *Model, from: []const u32, to: u32, new: picovdb.Color) void {
        if (self.grid().colors != NONE) {
            const all = self.colorsAt(0, self.surface.len);
            for (all[to..][0..from.len], from) |*own, source| own.* = if (source == NONE) new else all[source];
            self.markColors(to, @intCast(from.len));
        }
        for (self.file.channels.items, 0..) |*own, c| if (own.on == .surface) self.moveChannel(c, from, to);
    }

    fn moveChannel(self: *Model, index: usize, from: []const u32, to: u32) void {
        const own = &self.file.channels.items[index];
        const size = own.size();
        for (from, 0..) |source, i| @memcpy(own.run(to + @as(u32, @intCast(i)), 1), if (source == NONE) self.fills.items[index] else own.run(source, 1));
        self.mark(@fromBackingInt(@intCast(CHANNELS + index)), to, from.len, size);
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
            model.moveSurface(from[0..count], new.record.surface_base, undefined);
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
        for (self.edit.regions.values()) |*region| {
            if (region.run) |run| self.leaves.give(run, countSlots(&region.words));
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
        var new_step: Step = .{ .bounds = .{ .min = self.grid().bounds_min, .max = self.grid().bounds_max } };
        errdefer new_step.regions.deinit(gpa);
        const open_step = if (self.in_stroke) &self.steps.items[self.done - 1] else &new_step;
        try open_step.regions.ensureUnusedCapacity(gpa, count);
        try self.changed_regions.ensureUnusedCapacity(gpa, count);
        try self.addRegions(self.edit.missing.items);
        for (regions.keys(), regions.values()) |origin, *region| {
            if (region.write.findFirstSet() == null) continue;
            const lower = &self.file.lowers.items[self.regionAt(origin).node().?];
            region.words = lower.words;
            var same_leaves = true;
            var slots = region.write.iterator(.{});
            while (slots.next()) |slot| {
                const word = &region.words[slot >> 5];
                const bit = @as(u32, 1) << @intCast(slot & 31);
                const cell = region.cells[slot];
                const is_leaf = cell.leaf() != null;
                same_leaves = same_leaves and is_leaf == (word.value & bit != 0);
                word.value = if (is_leaf) word.value | bit else word.value & ~bit;
                word.state = if (is_leaf or cell == .inside) word.state | bit else word.state & ~bit;
            }
            const leaf_count = countSlots(&region.words);
            if (!same_leaves or !open_step.regions.contains(origin)) region.run = try self.takeLeaves(leaf_count);
        }

        // Nothing fails from here on.
        if (!self.in_stroke) {
            while (self.steps.items.len > self.done) self.forget(self.steps.items.len - 1);
            self.steps.appendAssumeCapacity(new_step);
            self.done += 1;
            self.in_stroke = true;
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
        const file = &self.file;
        const index = self.regionAt(origin).node().?;
        const lower = &file.lowers.items[index];
        const old = lower.*;
        const entry = step.regions.getOrPutAssumeCapacity(origin);
        if (!entry.found_existing) entry.value_ptr.* = old;
        const kept: *const Lower = entry.value_ptr;

        lower.leaf_base = region.run orelse old.leaf_base;
        lower.words = region.words;
        var to = lower.leaf_base;
        var from = old.leaf_base;
        for (region.words, old.words, region.write.masks, 0..) |word, old_word, write, w| {
            const is = word.state & word.value;
            const was = old_word.state & old_word.value;
            var bits = is | was;
            while (bits != 0) : (bits &= bits - 1) {
                const bit = bits & -%bits;
                const slot: u32 = @intCast(w * 32 + @ctz(bits));
                const leaf: ?Leaf = if (was & bit != 0) file.leaves.items[from] else null;
                from += @intFromBool(was & bit != 0);
                var record: ?Leaf = leaf;
                if (write & bit != 0) {
                    record = if (region.cells[slot].leaf()) |new| self.edit.leaves.items[new].record else null;
                    // The step may still need what the leaf had, and the new one may have it too.
                    if (leaf) |*before| self.giveLeaf(before, .{ if (record) |*after| after else null, self.leafOf(kept, slot) });
                }
                if (record) |*after| {
                    after.lower = index;
                    if (region.run != null or write & bit != 0) {
                        file.leaves.items[to] = after.*;
                        self.mark(.leaves, to, 1, @sizeOf(Leaf));
                    }
                    if (write & bit != 0) bounds.addLeaf(picovdb.slotOrigin(origin, slot, 3, 4), after);
                    to += 1;
                }
            }
        }
        if (region.run != null and entry.found_existing) self.leaves.give(old.leaf_base, childCount(&old));
        self.mark(.lowers, index, 1, @sizeOf(Lower));
    }

    /// The leaf of a lower node in a slot, if it has one.
    fn leafOf(self: *const Model, lower: *const Lower, slot: u32) ?*const Leaf {
        return &self.file.leaves.items[slotIn(&lower.words, lower.leaf_base, slot).node() orelse return null];
    }

    /// Takes back the values and surface voxels of a leaf that none of the others has.
    fn giveLeaf(self: *Model, leaf: *const Leaf, others: [2]?*const Leaf) void {
        const counts = picovdb.countWords(&leaf.words);
        var has_values = false;
        var has_surface = false;
        for (others) |maybe| {
            const other = maybe orelse continue;
            const other_counts = picovdb.countWords(&other.words);
            has_values = has_values or other_counts.values > 0 and other.value_base == leaf.value_base;
            has_surface = has_surface or other_counts.children > 0 and other.surface_base == leaf.surface_base;
        }
        if (!has_values) self.values.give(leaf.value_base, counts.values);
        if (!has_surface) self.surface.give(leaf.surface_base, counts.children);
    }

    // Undo

    const Step = struct {
        /// The nodes that the regions of the step don't have now: those before
        /// the step, or those after it once it is undone.
        regions: std.AutoArrayHashMapUnmanaged([3]i32, Lower) = .empty,
        bounds: picovdb.Box,
        /// If it did more than paint.
        is_shape: bool = false,
        /// Bytes that only the step needs, once it has ended.
        size: usize = 0,
    };

    /// Undoes or redoes a step. It must be next to the current state.
    fn exchange(self: *Model, index: usize) Error!void {
        const step = &self.steps.items[index];
        try self.changed_regions.ensureUnusedCapacity(self.gpa, step.regions.count());
        const bounds: picovdb.Box = .{ .min = self.grid().bounds_min, .max = self.grid().bounds_max };
        self.setBounds(step.bounds);
        step.bounds = bounds;
        for (step.regions.keys(), step.regions.values()) |origin, *other| {
            const i = self.regionAt(origin).node().?;
            const lower = &self.file.lowers.items[i];
            std.mem.swap(u32, &lower.leaf_base, &other.leaf_base);
            std.mem.swap([128]picovdb.MaskWord, &lower.words, &other.words);
            self.linkLeaves(i); // it may have moved since
            self.mark(.lowers, i, 1, @sizeOf(Lower));
            if (step.is_shape) self.changed_regions.putAssumeCapacity(origin, {});
        }
        self.kept -= step.size;
        step.size = self.sizeOf(step);
        self.kept += step.size;
    }

    /// The bytes that a step next to the current state needs for itself.
    fn sizeOf(self: *const Model, step: *const Step) usize {
        var per_value: usize = picovdb.formatSize(self.format());
        var per_surface: usize = if (self.grid().colors == NONE) 0 else @sizeOf(picovdb.Color);
        for (self.file.channels.items) |*own| {
            const to = if (own.on == .active) &per_value else &per_surface;
            to.* += own.size();
        }
        var size: usize = 0;
        for (step.regions.keys(), step.regions.values()) |origin, *kept| {
            const current = &self.file.lowers.items[self.regionAt(origin).node().?];
            const leaves = self.file.leaves.items[kept.leaf_base..][0..childCount(kept)];
            size += @sizeOf(Lower) + leaves.len * @sizeOf(Leaf);
            for (leaves) |*leaf| {
                const counts = picovdb.countWords(&leaf.words);
                const other = self.leafOf(current, leaf.slot);
                if (other == null or other.?.value_base != leaf.value_base) size += counts.values * per_value;
                if (other == null or other.?.surface_base != leaf.surface_base) size += counts.children * per_surface;
            }
        }
        return size;
    }

    fn trim(self: *Model) void {
        while (self.kept > self.undo_limit) {
            if (self.done > @intFromBool(self.in_stroke)) {
                self.forget(0);
                self.done -= 1;
            } else if (self.steps.items.len > self.done) {
                self.forget(self.steps.items.len - 1);
            } else break;
        }
    }

    /// Drops the first or the last step, and takes back what only it needs.
    /// Each node of a step differs from the next one towards the current
    /// state, and no later one can have what that one lacks.
    fn forget(self: *Model, index: usize) void {
        var step = self.steps.items[index];
        for (step.regions.keys(), step.regions.values()) |origin, *kept| {
            const other = self.towardsNow(index, origin);
            for (self.file.leaves.items[kept.leaf_base..][0..childCount(kept)]) |*leaf| self.giveLeaf(leaf, .{ self.leafOf(other, leaf.slot), null });
            self.leaves.give(kept.leaf_base, childCount(kept));
        }
        self.kept -= step.size;
        step.regions.deinit(self.gpa);
        _ = self.steps.orderedRemove(index);
    }

    fn towardsNow(self: *const Model, index: usize, origin: [3]i32) *const Lower {
        if (index < self.done) {
            for (self.steps.items[index + 1 .. self.done]) |*step| if (step.regions.getPtr(origin)) |lower| return lower;
        } else {
            var i = index;
            while (i > self.done) {
                i -= 1;
                if (self.steps.items[i].regions.getPtr(origin)) |lower| return lower;
            }
        }
        return &self.file.lowers.items[self.regionAt(origin).node().?];
    }
};

/// From the middle of a leaf to its furthest voxels, and a little more.
const LEAF_RADIUS = 3.5 * @sqrt(3.0) + 0.01;

/// What a node has in a slot. No slot of a model has a constant value.
const Slot = union(enum) {
    outside,
    inside,
    child: u32,

    fn node(self: Slot) ?u32 {
        return switch (self) {
            .child => |index| index,
            else => null,
        };
    }
};

fn slotIn(words: []const picovdb.MaskWord, base: u32, slot: u32) Slot {
    const word = words[slot >> 5];
    const bit = @as(u32, 1) << @intCast(slot & 31);
    if (word.value & bit == 0) return if (word.state & bit != 0) .inside else .outside;
    return .{ .child = base + (word.counts >> 16) + @popCount(word.value & word.state & (bit - 1)) };
}

fn childCount(lower: *const Lower) u32 {
    return picovdb.countWords(&lower.words).children;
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
            return self.values.store(f, n, @min(@max(values, @as(@Vector(n, f32), @splat(self.inside))), @as(@Vector(n, f32), @splat(self.outside))));
        }

        fn load(self: *const Self, comptime n: comptime_int, stored: @Vector(n, Stored(f))) @Vector(n, f32) {
            const Many = @Vector(n, f32);
            const values: Many = if (@typeInfo(Stored(f)) == .float) @floatCast(stored) else @floatFromInt(stored);
            return @as(Many, @splat(self.min)) + values * @as(Many, @splat(self.scale));
        }

        /// All values of a leaf.
        fn unpack(self: *const Self, model: *const Model, leaf: *const Leaf, out: *[512]f32) void {
            const stored = model.valuesAs(f, leaf.value_base, picovdb.countWords(&leaf.words).values);
            var next: usize = 0;
            for (leaf.words, 0..) |word, w| {
                const part = out[w * 32 ..][0..32];
                for (part, 0..) |*value, n| value.* = if (word.state >> @intCast(n) & 1 != 0) self.inside else self.outside;
                var bits = word.value;
                while (bits != 0) : (bits &= bits - 1) {
                    part[@ctz(bits)] = self.load(1, .{stored[next]})[0];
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
    for (dabs) |*dab| distance = @min(distance, dab.distance(n, at));
    return distance;
}

/// If the surface of the dabs passes through the cell of a voxel.
fn passesThrough(dabs: []const Dab, ijk: [3]i32) bool {
    var inside: u32 = 0;
    for (0..8) |corner| inside += @intFromBool(nearest(1, dabs, pointOf(picovdb.slotOrigin(ijk, @intCast(corner), 0, 1)))[0] < 0);
    return inside != 0 and inside != 8;
}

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

    const SIDE = 48;
    /// The corner of eight upper nodes.
    const UPPERS = [3]i32{ 4096, 0, -4096 };
    /// The corner of eight regions of one upper node.
    const REGIONS = [3]i32{ 256, 384, -128 };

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

    fn position(self: Slow, n: usize) [3]i32 {
        var ijk = self.middle;
        for (&ijk, [3]usize{ n / SIDE / SIDE, n / SIDE % SIDE, n % SIDE }) |*v, at| v.* += @as(i32, @intCast(at)) - SIDE / 2;
        return ijk;
    }

    fn stroke(self: Slow, grid: *const picovdb.Grid, brush: Brush, dabs: []const Dab, fill: [2]u8) !void {
        const before = try testing.allocator.dupe(Voxel, self.voxels);
        defer testing.allocator.free(before);
        const values: picovdb.Values = .of(grid);
        if (brush.kind != .paint) {
            for (self.voxels, 0..) |*voxel, n| {
                const d = nearest(1, dabs, pointOf(self.position(n)))[0];
                const after = std.math.clamp(if (brush.kind == .add) @min(voxel.value, d) else @max(voxel.value, -d), grid.inside, grid.outside);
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
            }
            for (self.voxels, before, 0..) |*voxel, *was, n| {
                voxel.surface = voxel.stored and self.isCrossed(n);
                const is_new = !was.surface or voxel.value != was.value and passesThrough(dabs, self.position(n));
                if (voxel.surface and is_new) {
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

    fn isCrossed(self: Slow, n: usize) bool {
        const value = self.voxels[n].value;
        for (1..8) |corner| {
            const at = n + (corner >> 2) * SIDE * SIDE + (corner >> 1 & 1) * SIDE + (corner & 1);
            const other = self.voxels[at].value; // nothing is at the end of the box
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

    // The owner of each step: 0 for nobody, 1 if it is free, else the run.
    var owners: [3][]u32 = undefined;
    const rooms = [3]*const Room{ &model.values, &model.surface, &model.leaves };
    for (&owners, rooms) |*own, of| {
        own.* = try gpa.alloc(u32, of.len);
        @memset(own.*, 0);
        for (of.first, 0..) |first, size| {
            var run = first;
            while (run != NONE) : (run = of.next.items[run]) {
                const steps = own.*[run * of.step ..][0 .. size * of.step];
                try testing.expect(std.mem.allEqual(u32, steps, 0));
                @memset(steps, 1);
            }
        }
    }
    defer for (owners) |own| gpa.free(own);
    for (file.lowers.items[0..model.lower_count]) |*lower| try claimRegion(model, &owners, lower);
    for (model.steps.items) |*step| for (step.regions.values()) |*lower| try claimRegion(model, &owners, lower);
}

fn claimRegion(model: *const Model, owners: *const [3][]u32, lower: *const Lower) !void {
    try claim(owners[2], lower.leaf_base, childCount(lower), lower.leaf_base + 2);
    for (model.file.leaves.items[lower.leaf_base..][0..childCount(lower)]) |*leaf| {
        const counts = picovdb.countWords(&leaf.words);
        try claim(owners[0], leaf.value_base, counts.values, leaf.value_base + 2);
        try claim(owners[1], leaf.surface_base, counts.children, leaf.surface_base + 2);
    }
}

fn claim(owners: []u32, start: u32, count: u32, owner: u32) !void {
    if (count == 0) return;
    for (owners[start..][0..count]) |*own| {
        if (own.* != 0) try testing.expectEqual(owner, own.*);
        own.* = owner;
    }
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
    const kinds = [_]Brush.Kind{ .add, .add, .carve, .carve, .paint };
    var brush: Brush = .{ .kind = kinds[random.uintLessThan(usize, kinds.len)] };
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
    const fill = [2]u8{ 7, 200 };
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
    var dabs_buffer: [3]Dab = undefined;
    var regions: [2][3]i32 = undefined;
    for (0..24) |_| {
        const before = actual;
        switch (random.uintLessThan(u32, 10)) {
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
            else => {
                const brush = randomBrush(random);
                const dabs = randomDabs(random, middle, &dabs_buffer);
                const next: Slow = .{ .voxels = try gpa.dupe(Slow.Voxel, before.voxels), .middle = middle };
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
            try testing.expect(changed.contains(.{ at[0] & ~@as(i32, 127), at[1] & ~@as(i32, 127), at[2] & ~@as(i32, 127) }));
        }
    }

    // Without its history a model has only the runs that it needs.
    model.setUndoLimit(0);
    model.endStroke();
    try testing.expectEqual(0, model.steps.items.len);
    try testing.expectEqual(0, model.kept);
    try checkModel(&model);
    var used = [3]u32{ std.mem.alignForward(u32, model.values.packed_end, 16), 0, 0 };
    for (model.file.lowers.items[0..model.lower_count]) |*lower| {
        used[2] += Room.up(childCount(lower), 64) * 64;
        for (model.file.leaves.items[lower.leaf_base..][0..childCount(lower)]) |*leaf| {
            const counts = picovdb.countWords(&leaf.words);
            used[0] += Room.up(counts.values, 16) * 16;
            used[1] += Room.up(counts.children, 8) * 8;
        }
    }
    try testing.expectEqual(used, .{ model.values.used(), model.surface.used(), model.leaves.used() });

    // A saved model opens as it was.
    var file: picovdb.File = .{};
    defer file.deinit(gpa);
    try model.save(&file, "model");
    var again: Model = try .open(gpa, &file, 0);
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

test "channels of a file stay with their voxels" {
    const gpa = testing.allocator;
    var prng: std.Random.DefaultPrng = .init(1);
    const random = prng.random();
    var file: picovdb.File = .{};
    defer file.deinit(gpa);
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

    var model: Model = try .open(gpa, &file, 0);
    defer model.deinit();
    var slow: Slow = try .read(&model, Slow.UPPERS);
    defer slow.deinit();
    for ([_]Brush.Kind{ .carve, .add, .paint, .carve }, [_]f32{ 3, 5, 0, -9 }) |kind, offset| {
        const brush: Brush = .{ .kind = kind, .color = .{ 9, 8, 7, 100 } };
        const dabs = [_]Dab{ball(offset, 7)};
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
    var again: Model = try .open(gpa, &saved, 0);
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

test "an edit that runs out of memory changes nothing" {
    const gpa = testing.allocator;
    // It grows every array, and is the first one with paint.
    const brush: Brush = .{ .kind = .add, .color = .{ 9, 8, 7, 255 } };
    const dabs = [_]Dab{ball(1, 14)};
    var failures: usize = 0;
    while (true) : (failures += 1) {
        var model: Model = try .create(gpa, .u16, 3);
        defer model.deinit();
        _ = try model.channel("rough", .u8, 2, "ab");
        try model.stroke(.{ .kind = .add }, &.{ball(5, 4)});
        // Half of the time it is part of a stroke.
        if (failures % 2 == 0) model.endStroke();
        const before: Slow = try .read(&model, Slow.UPPERS);
        defer before.deinit();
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
    try testing.expect(failures > 20);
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
    while (try model.redo()) {}
    while (try model.undo()) try checkModel(&model);
    try testing.expect(model.steps.items.len < 12);
    // Steps that are undone take room too.
    model.setUndoLimit(0);
    try testing.expectEqual(0, model.steps.items.len);
    try checkModel(&model);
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

test "paint changes no shape, and a wide brush stays with the model" {
    const gpa = testing.allocator;
    var model: Model = try .create(gpa, .u16, 3);
    defer model.deinit();
    var regions: [20][3]i32 = undefined;
    const wide: Dab = .{ .from = @splat(0), .to = @splat(0), .radius = 1 << 21 };
    for ([_]Brush.Kind{ .carve, .paint }) |kind| {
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
    try model.stroke(.{ .kind = .carve }, &.{wide});
    try testing.expectEqual(8, model.takeChangedRegions(&regions));
    for (model.file.lowers.items[0..model.lower_count]) |*lower| try testing.expectEqual(0, childCount(lower));
}

test "bad dabs and grids are refused" {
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
    try testing.expectEqual(0, model.steps.items.len);
    try model.stroke(.{ .kind = .add }, &.{});
    try testing.expect(!try model.undo());
    try testing.expect(!try model.redo());

    var file: picovdb.File = .{};
    defer file.deinit(gpa);
    try model.save(&file, "");
    file.grids.items[0].kind = @backingInt(picovdb.Kind.density);
    try testing.expectError(error.UnsupportedGrid, Model.open(gpa, &file, 0));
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
