//! A grid as a map of its leaves, for code that finds voxels in no particular
//! order. picovdb.Builder needs them depth first.

const std = @import("std");
const picovdb = @import("picovdb.zig");

pub const Leaf = struct {
    /// Every voxel has a value here, but the grid stores only those of active
    /// voxels. Of the others it keeps the sign.
    values: [512]f32,
    active: picovdb.LeafMask = .empty,
};

pub const LeafMap = struct {
    /// Owns the leaves.
    arena: std.mem.Allocator,
    /// By the first voxel of each leaf.
    leaves: std.AutoHashMapUnmanaged([3]i32, *Leaf) = .empty,

    /// The leaf that holds a voxel. A new one has a value in every voxel, and
    /// none is active.
    pub fn getOrAdd(self: *LeafMap, ijk: [3]i32, value: f32) !*Leaf {
        const entry = try self.leaves.getOrPut(self.arena, nodeOrigin(ijk, 3));
        if (!entry.found_existing) {
            entry.value_ptr.* = try self.arena.create(Leaf);
            entry.value_ptr.*.* = .{ .values = @splat(value) };
        }
        return entry.value_ptr.*;
    }

    pub fn get(self: *const LeafMap, ijk: [3]i32) ?*Leaf {
        return self.leaves.get(nodeOrigin(ijk, 3));
    }

    /// Adds the active voxels to a file as a grid, or returns null if there
    /// are none. The caller adds the grid of the builder to the file's grids.
    /// `source.isInside` tells about voxels that are in no leaf. All voxels of
    /// a missing leaf must be on the same side.
    pub fn write(self: *const LeafMap, gpa: std.mem.Allocator, file: *picovdb.File, values: picovdb.Values, source: anytype) picovdb.Builder.Error!?picovdb.Builder {
        var min: [3]i32 = @splat(std.math.maxInt(i32));
        var max: [3]i32 = @splat(std.math.minInt(i32));
        var lowers: OriginSet = .empty;
        var uppers: OriginSet = .empty;
        var it = self.leaves.iterator();
        while (it.next()) |entry| {
            var voxels = entry.value_ptr.*.active.iterator(.{});
            var empty = true;
            while (voxels.next()) |n| {
                const ijk = picovdb.slotOrigin(entry.key_ptr.*, @intCast(n), 0, 3);
                for (&min, &max, ijk) |*lo, *hi, v| {
                    lo.* = @min(lo.*, v);
                    hi.* = @max(hi.*, v);
                }
                empty = false;
            }
            if (empty) continue;
            try lowers.put(self.arena, nodeOrigin(entry.key_ptr.*, 7), {});
            try uppers.put(self.arena, nodeOrigin(entry.key_ptr.*, 12), {});
        }
        if (uppers.count() == 0) return null;

        std.mem.sort([3]i32, uppers.keys(), {}, lessThan);
        var writer: Writer(@TypeOf(source)) = .{
            .builder = try .init(gpa, file, values, min, max),
            .map = self,
            .lowers = &lowers,
            .source = source,
        };
        for (uppers.keys()) |origin| try writer.writeUpper(origin);
        return writer.builder;
    }
};

const OriginSet = std.AutoArrayHashMapUnmanaged([3]i32, void);

/// The first voxel of the node of 2^bits voxels per axis that holds a voxel.
fn nodeOrigin(ijk: [3]i32, comptime bits: u5) [3]i32 {
    const mask = ~@as(i32, (1 << bits) - 1);
    return .{ ijk[0] & mask, ijk[1] & mask, ijk[2] & mask };
}

fn lessThan(_: void, a: [3]i32, b: [3]i32) bool {
    return std.mem.order(i32, &a, &b) == .lt;
}

fn Writer(comptime Source: type) type {
    return struct {
        builder: picovdb.Builder,
        map: *const LeafMap,
        /// The lower nodes that have leaves.
        lowers: *const OriginSet,
        source: Source,

        const Self = @This();

        /// The value of any voxel, for picovdb.surfaceVoxels.
        pub fn valueAt(self: *const Self, ijk: [3]i32) f32 {
            if (self.map.get(ijk)) |leaf| return leaf.values[picovdb.leafCoordToOffset(ijk)];
            return if (self.source.isInside(ijk)) self.builder.values.inside else self.builder.values.outside;
        }

        fn writeUpper(self: *Self, origin: [3]i32) !void {
            var children: picovdb.UpperMask = .empty;
            var state: picovdb.UpperMask = .empty;
            for (0..picovdb.UpperMask.bit_length) |slot| {
                const child = picovdb.slotOrigin(origin, @intCast(slot), 7, 5);
                const is_child = self.lowers.contains(child);
                children.setValue(slot, is_child);
                state.setValue(slot, is_child or self.source.isInside(.{ child[0] + 64, child[1] + 64, child[2] + 64 }));
            }
            try self.builder.upper(origin, &state.masks, &children.masks);
            var it = children.iterator(.{});
            while (it.next()) |slot| try self.writeLower(@intCast(slot), picovdb.slotOrigin(origin, @intCast(slot), 7, 5));
        }

        fn writeLower(self: *Self, lower_slot: u32, origin: [3]i32) !void {
            // A leaf with the same value everywhere is a constant slot.
            var stored: picovdb.LowerMask = .empty;
            var children: picovdb.LowerMask = .empty;
            var state: picovdb.LowerMask = .empty;
            for (0..picovdb.LowerMask.bit_length) |slot| {
                const child = picovdb.slotOrigin(origin, @intCast(slot), 3, 4);
                const leaf = self.map.get(child);
                stored.setValue(slot, leaf != null and leaf.?.active.count() > 0);
                children.setValue(slot, stored.isSet(slot) and !isConstant(leaf.?));
                state.setValue(slot, children.isSet(slot) or !stored.isSet(slot) and self.source.isInside(.{ child[0] + 4, child[1] + 4, child[2] + 4 }));
            }
            try self.builder.lower(lower_slot, &state.masks, &stored.masks);
            const constants = stored.differenceWith(children);
            var constant_slots = constants.iterator(.{});
            while (constant_slots.next()) |slot| try self.builder.append(self.map.get(picovdb.slotOrigin(origin, @intCast(slot), 3, 4)).?.values[0]);
            var it = children.iterator(.{});
            while (it.next()) |slot| {
                const child = picovdb.slotOrigin(origin, @intCast(slot), 3, 4);
                try self.writeLeaf(@intCast(slot), child, self.map.get(child).?);
            }
        }

        fn writeLeaf(self: *Self, slot: u32, origin: [3]i32, from: *const Leaf) !void {
            // Densities have no surface.
            var state: picovdb.LeafMask = if (self.builder.values.kind == .distance) picovdb.surfaceVoxels(&from.values, &from.active, origin, self) else .empty;
            for (from.values, 0..) |value, n| {
                if (!from.active.isSet(n) and value < 0) state.set(n);
            }
            try self.builder.leaf(slot, &state.masks, &from.active.masks);
            var it = from.active.iterator(.{});
            while (it.next()) |n| try self.builder.append(from.values[n]);
        }
    };
}

/// True if every voxel is active with the same value, up to rounding.
fn isConstant(leaf: *const Leaf) bool {
    if (leaf.active.count() < 512) return false;
    const min, const max = std.mem.minMax(f32, &leaf.values);
    return max - min <= @max(@abs(min), @abs(max)) * 1e-6;
}
