const std = @import("std");
const testing = std.testing;

// PicoVDB format structures - matching WGSL and TypeScript definitions
// All fields are 32-bit for WebGPU compatibility with proper alignment

// "PicoVDB0" in hex little endian
const PICOVDB_MAGIC: [2]u32 = .{ 0x6f636950, 0x30424456 };
const PICOVDB_VERSION: u32 = 0;

// Result structure for getValue operations
pub const AddressAndLevel = struct {
    address: u32, // Offset into data buffer
    level: u32, // Tree level (0=leaf, 1=lower, 2=upper, 3=root tile, 4=background)
};

// File header (32 bytes)
pub const PicoVDBFileHeader = extern struct {
    magic: [2]u32, // 'PicoVDB0' little endian (8 bytes)
    version: u32, // Format version (4 bytes)
    grid_count: u32, // Number of grids (4 bytes)
    upper_count: u32, // Total upper nodes (= root count) (4 bytes)
    lower_count: u32, // Total lower nodes (4 bytes)
    leaf_count: u32, // Total leaf nodes (4 bytes)
    data_count: u32, // Total data buffer size in 16-byte units (4 bytes)
};

// Grid constants
pub const GRID_TYPE_SDF_FLOAT = 1;
pub const GRID_TYPE_SDF_UINT8 = 2;
pub const GRID_TYPE_FOG_FLOAT = 3;

/// Encoding of a level set's values in the data buffer.
pub const ValueType = enum {
    f32,
    u8,

    pub fn elemSize(self: ValueType) usize {
        return switch (self) {
            .f32 => 4,
            .u8 => 1,
        };
    }

    pub fn gridType(self: ValueType) u32 {
        return switch (self) {
            .f32 => GRID_TYPE_SDF_FLOAT,
            .u8 => GRID_TYPE_SDF_UINT8,
        };
    }
};

// Grid header (64 bytes)
pub const PicoVDBGrid = extern struct {
    grid_index: u32, // This grid's index (4 bytes)
    upper_start: u32, // Index into uppers array (= root index) (4 bytes)
    lower_start: u32, // Index into lowers array (4 bytes)
    leaf_start: u32, // Index into leaves array (4 bytes)
    data_start: u32, // 16-byte index into data buffer (4 bytes)
    data_elem_count: u32, // Number of data elements for this grid (4 bytes)
    grid_type: u32, // GRID_TYPE_* (4 bytes)
    _pad1: u32,
    index_bounds_min: [3]i32, // Index space bounding box min (12 bytes)
    _pad2: u32,
    index_bounds_max: [3]i32, // Index space bounding box max (12 bytes)
    _pad3: u32, // Padding to 64 bytes (4 bytes)
};

// Root tile (8 bytes)
// Always stored as an even count for alignment to 16 bytes.
pub const PicoVDBRoot = extern struct {
    key: [2]u32, // 64-bit coordinate key (8 bytes)
};

// Node mask structure (12 bytes)
// Encoding (upper/lower levels):
//   state=0,value=0 -> outside implicit (background at index 0)
//   state=0,value=1 -> stored value (explicit tile)
//   state=1,value=0 -> inside implicit (inside value at index 1)
//   state=1,value=1 -> child node reference
// Encoding (leaf level):
//   state=0,value=0 -> outside implicit (background at index 0)
//   state=0,value=1 -> narrow-band value (non-surface)
//   state=1,value=0 -> inside implicit (inside value at index 1)
//   state=1,value=1 -> surface/cross-over voxel (SDF sign changes at neighbor)
pub const PicoVDBNodeElement = extern struct {
    state_mask: u32, // State mask bits (4 bytes) - outside/inside for inactive, child/surface for active
    value_mask: u32, // Value mask bits (4 bytes) - set if contains a value
    packed_local_index: u32, // (local_state_u16 << 16) | local_value_u16 (4 bytes)

    pub inline fn isValue(self: PicoVDBNodeElement, index: u5) bool {
        return (self.value_mask >> index) & 1 != 0;
    }
    pub inline fn isState(self: PicoVDBNodeElement, index: u5) bool {
        return (self.state_mask >> index) & 1 != 0;
    }
    pub inline fn localStateIndex(self: PicoVDBNodeElement) u16 {
        return @intCast(self.packed_local_index >> 16);
    }
    pub inline fn localValueIndex(self: PicoVDBNodeElement) u16 {
        return @intCast(self.packed_local_index & 0xFFFF);
    }
    /// Count of (value & state) bits before bit_index in this word
    pub inline fn childPrecedingCount(self: PicoVDBNodeElement, index: u5) u32 {
        const child_mask = self.value_mask & self.state_mask;
        const bit_mask = (@as(u32, 1) << index) - 1;
        return @popCount(child_mask & bit_mask);
    }
    /// Count of (value & ~state) bits before bit_index in this word
    pub inline fn valuePrecedingCount(self: PicoVDBNodeElement, index: u5) u32 {
        const vmask = self.value_mask & ~self.state_mask;
        const bit_mask = (@as(u32, 1) << index) - 1;
        return @popCount(vmask & bit_mask);
    }
    /// Count of ALL value bits before bit_index in this word (leaf-level value indexing)
    pub inline fn allValuePrecedingCount(self: PicoVDBNodeElement, index: u5) u32 {
        const bit_mask = (@as(u32, 1) << index) - 1;
        return @popCount(self.value_mask & bit_mask);
    }
};

// Upper internal node (12304 bytes = 16 + 1024 * 12)
pub const PicoVDBUpper = extern struct {
    base_inside_index: u64, // low u32 = WGSL baseInsideIndex, high u32 = pad (always 0 in current format)
    base_active_index: u64, // low u32 = WGSL baseActiveIndex, high u32 = pad (always 0 in current format)
    elements: [1024]PicoVDBNodeElement,
};

// Lower internal node (1552 bytes = 16 + 128 * 12)
pub const PicoVDBLower = extern struct {
    base_inside_index: u64,
    base_active_index: u64,
    elements: [128]PicoVDBNodeElement,
};

// Leaf node (208 bytes = 16 + 16 * 12)
pub const PicoVDBLeaf = extern struct {
    base_inside_index: u64,
    base_active_index: u64,
    elements: [16]PicoVDBNodeElement,

    /// Compute the value index for a given word and bit position.
    /// At leaf level, ALL value voxels (both surface and non-surface) store SDF values,
    /// so we count all value bits (not just value & ~state).
    /// @intCast asserts the result fits in u32 (current format constraint).
    pub inline fn valueIndex(self: *const PicoVDBLeaf, word_index: u32, bit_index: u5) u32 {
        const mask = &self.elements[word_index];
        const local_index = mask.localValueIndex();
        const preceding = mask.allValuePrecedingCount(bit_index);
        return @intCast(self.base_active_index + local_index + preceding);
    }

    /// Compute the surface/texture index for a surface voxel (value=1, state=1).
    /// Returns the index into a per-grid surface attribute array.
    pub inline fn surfaceIndex(self: *const PicoVDBLeaf, word_index: u32, bit_index: u5) u32 {
        const mask = &self.elements[word_index];
        const local_state = mask.localStateIndex();
        const preceding = mask.childPrecedingCount(bit_index);
        return @intCast(self.base_inside_index + local_state + preceding);
    }
};

// Read accessor (32 bytes)
pub const PicoVDBReadAccessor = extern struct {
    key: [3]i32, // Current coordinate key (12 bytes)
    grid: u32, // Grid index (4 bytes)
    upper: u32, // Upper node index (4 bytes)
    lower: u32, // Lower node index (4 bytes)
    leaf: u32, // Leaf node index (4 bytes)
    _pad: u32, // Padding to 32 bytes (4 bytes)

    const LevelIndex = struct {
        // Level of value found.
        level: u32,
        // Index into data buffer. 0 = background, 1 = inside implicit.
        index: u32,
    };

    pub fn init(grid: u32) PicoVDBReadAccessor {
        return PicoVDBReadAccessor{
            .key = [3]i32{ 0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF },
            .grid = grid,
            .upper = std.math.maxInt(u32),
            .lower = std.math.maxInt(u32),
            .leaf = std.math.maxInt(u32),
            ._pad = 0,
        };
    }

    // Check if leaf level is cached (dirty bits for 8^3 = 512 voxels)
    fn isCachedLeaf(self: *PicoVDBReadAccessor, dirty: i32) bool {
        const is_cached = (self.leaf != std.math.maxInt(u32)) and ((dirty & ~(@as(i32, (1 << 3) - 1))) == 0);
        self.leaf = if (is_cached) self.leaf else std.math.maxInt(u32);
        return is_cached;
    }

    // Check if lower level is cached (dirty bits for 16^3 = 4096 voxels)
    fn isCachedLower(self: *PicoVDBReadAccessor, dirty: i32) bool {
        const is_cached = (self.lower != std.math.maxInt(u32)) and ((dirty & ~(@as(i32, (1 << 7) - 1))) == 0);
        self.lower = if (is_cached) self.lower else std.math.maxInt(u32);
        return is_cached;
    }

    // Check if upper level is cached (dirty bits for 32^3 = 32768 voxels)
    fn isCachedUpper(self: *PicoVDBReadAccessor, dirty: i32) bool {
        const is_cached = (self.upper != std.math.maxInt(u32)) and ((dirty & ~(@as(i32, (1 << 12) - 1))) == 0);
        self.upper = if (is_cached) self.upper else std.math.maxInt(u32);
        return is_cached;
    }

    // Compute dirty bits by XOR of coordinates
    fn computeDirty(self: *const PicoVDBReadAccessor, ijk: [3]i32) i32 {
        return ((ijk[0] ^ self.key[0]) | (ijk[1] ^ self.key[1]) | (ijk[2] ^ self.key[2]));
    }

    // Find upper/root index for coordinate within current grid bounds.
    // Returns the grid-relative index (roots are 1:1 with uppers, so it works
    // for both), matching the grid-relative indices cached in the accessor.
    fn findUpperIndex(ijk: [3]i32, grid: *const PicoVDBGrid, picovdb_file: *const PicoVDBFile) ?u32 {
        const coord_key = coordToKey(ijk);

        // Determine bounds for this grid's root tiles
        const start_index = grid.upper_start;
        const end_index = if (grid.grid_index + 1 < picovdb_file.grids.len)
            picovdb_file.grids[grid.grid_index + 1].upper_start
        else
            @as(u32, @intCast(picovdb_file.roots.len));

        // Search within grid's root tile range
        var i = start_index;
        while (i < end_index) : (i += 1) {
            const root = &picovdb_file.roots[i];
            if (coord_key[0] == root.key[0] and coord_key[1] == root.key[1]) {
                return i - start_index;
            }
        }
        return null; // No matching root tile found
    }

    // Get level and count from leaf node and update cache - 1 branch (no children)
    fn leafGetLevelIndexAndCache(
        self: *PicoVDBReadAccessor,
        ijk: [3]i32,
        grid: *const PicoVDBGrid,
        picovdb_file: *const PicoVDBFile,
    ) LevelIndex {
        const leaf = &picovdb_file.leaves[grid.leaf_start + self.leaf];
        const n = leafCoordToOffset(ijk);
        const word_index = n / 32;
        const bit_index: u5 = @intCast(n % 32);
        const mask = &leaf.elements[word_index];

        const is_value = mask.isValue(bit_index);
        const is_state = mask.isState(bit_index);

        if (is_value) {
            self.key = ijk;
            return LevelIndex{ .level = 0, .index = leaf.valueIndex(word_index, bit_index) };
        }
        return LevelIndex{ .level = 0, .index = @intFromBool(is_state) };
    }

    // Get value and level from lower node and update cache - 2 branches (child, value)
    fn lowerGetLevelIndexAndCache(
        self: *PicoVDBReadAccessor,
        ijk: [3]i32,
        grid: *const PicoVDBGrid,
        picovdb_file: *const PicoVDBFile,
    ) LevelIndex {
        const lower = &picovdb_file.lowers[grid.lower_start + self.lower];
        const n = lowerCoordToOffset(ijk);
        const word_index = n / 32;
        const bit_index: u5 = @intCast(n % 32);
        const mask = &lower.elements[word_index];

        const is_value = mask.isValue(bit_index);
        const is_state = mask.isState(bit_index);

        if (!is_value) {
            return LevelIndex{ .level = 1, .index = @intFromBool(is_state) };
        }
        if (is_state) {
            // Child reference: value && state
            const preceding = mask.childPrecedingCount(bit_index);
            self.leaf = @intCast(lower.base_inside_index + mask.localStateIndex() + preceding);
            self.key = ijk;
            return self.leafGetLevelIndexAndCache(ijk, grid, picovdb_file);
        }
        // Stored value: value && !state
        const preceding = mask.valuePrecedingCount(bit_index);
        const index: u32 = @intCast(lower.base_active_index + mask.localValueIndex() + preceding);
        return LevelIndex{ .level = 1, .index = index };
    }

    // Get level and count from upper node and update cache - 2 branches (child, value)
    fn upperGetLevelIndexAndCache(
        self: *PicoVDBReadAccessor,
        ijk: [3]i32,
        grid: *const PicoVDBGrid,
        picovdb_file: *const PicoVDBFile,
    ) LevelIndex {
        const upper = &picovdb_file.uppers[grid.upper_start + self.upper];
        const n = upperCoordToOffset(ijk);
        const word_index = n / 32;
        const bit_index: u5 = @intCast(n % 32);
        const mask = &upper.elements[word_index];

        const is_value = mask.isValue(bit_index);
        const is_state = mask.isState(bit_index);

        if (!is_value) {
            return LevelIndex{ .level = 2, .index = @intFromBool(is_state) };
        }
        if (is_state) {
            // Child reference: value && state
            const preceding = mask.childPrecedingCount(bit_index);
            self.lower = @intCast(upper.base_inside_index + mask.localStateIndex() + preceding);
            self.key = ijk;
            return self.lowerGetLevelIndexAndCache(ijk, grid, picovdb_file);
        }
        // Stored value: value && !state
        const preceding = mask.valuePrecedingCount(bit_index);
        const index: u32 = @intCast(upper.base_active_index + mask.localValueIndex() + preceding);
        return LevelIndex{ .level = 2, .index = index };
    }

    fn rootGetLevelIndexAndCache(
        self: *PicoVDBReadAccessor,
        ijk: [3]i32,
        grid: *const PicoVDBGrid,
        picovdb_file: *const PicoVDBFile,
    ) LevelIndex {
        const upper_index = findUpperIndex(ijk, grid, picovdb_file);
        if (upper_index == null) {
            // No matching root tile, return background value
            return LevelIndex{ .level = 4, .index = 0 };
        }
        // Roots are 1:1 with uppers, so upper_index works for both
        self.upper = upper_index.?;
        self.key = ijk;
        return self.upperGetLevelIndexAndCache(ijk, grid, picovdb_file);
    }

    pub fn getLevelIndex(self: *PicoVDBReadAccessor, ijk: [3]i32, grid: *const PicoVDBGrid, picovdb_file: *const PicoVDBFile) LevelIndex {
        const dirty = self.computeDirty(ijk);
        if (self.isCachedLeaf(dirty)) {
            return self.leafGetLevelIndexAndCache(ijk, grid, picovdb_file);
        } else if (self.isCachedLower(dirty)) {
            return self.lowerGetLevelIndexAndCache(ijk, grid, picovdb_file);
        } else if (self.isCachedUpper(dirty)) {
            return self.upperGetLevelIndexAndCache(ijk, grid, picovdb_file);
        } else {
            return self.rootGetLevelIndexAndCache(ijk, grid, picovdb_file);
        }
    }
};

pub const LEVEL_SET_HALF_WIDTH: f32 = 3.0;

// Mutable container for building PicoVDB data
pub const PicoVDBFileMutable = struct {
    header: PicoVDBFileHeader,
    grids: std.ArrayList(PicoVDBGrid),
    roots: std.ArrayList(PicoVDBRoot),
    uppers: std.ArrayList(PicoVDBUpper),
    lowers: std.ArrayList(PicoVDBLower),
    leaves: std.ArrayList(PicoVDBLeaf),
    data_buffer: std.ArrayList(u8),

    pub fn init() PicoVDBFileMutable {
        return PicoVDBFileMutable{
            .header = std.mem.zeroes(PicoVDBFileHeader),
            .grids = .empty,
            .roots = .empty,
            .uppers = .empty,
            .lowers = .empty,
            .leaves = .empty,
            .data_buffer = .empty,
        };
    }

    pub fn deinit(self: *PicoVDBFileMutable, allocator: std.mem.Allocator) void {
        self.grids.deinit(allocator);
        self.roots.deinit(allocator);
        self.uppers.deinit(allocator);
        self.lowers.deinit(allocator);
        self.leaves.deinit(allocator);
        self.data_buffer.deinit(allocator);
    }

    /// Append one level-set distance (voxel units) or fog density.
    /// u8 quantizes +-LEVEL_SET_HALF_WIDTH to 0..255.
    pub fn appendValue(self: *PicoVDBFileMutable, allocator: std.mem.Allocator, value: f32, value_type: ValueType) !void {
        switch (value_type) {
            .f32 => try self.data_buffer.appendSlice(allocator, std.mem.asBytes(&value)),
            .u8 => {
                const quantized: u8 = @intFromFloat(std.math.clamp(@round((value / LEVEL_SET_HALF_WIDTH + 1.0) * 127.5), 0.0, 255.0));
                try self.data_buffer.append(allocator, quantized);
            },
        }
    }

    /// Pad the data buffer to 16 bytes, where the next grid's data starts.
    pub fn padData(self: *PicoVDBFileMutable, allocator: std.mem.Allocator) !void {
        const size = self.data_buffer.items.len;
        try self.data_buffer.appendNTimes(allocator, 0, std.mem.alignForward(usize, size, 16) - size);
    }

    // encode to read-only serialized buffer
    pub fn encode(self: *const PicoVDBFileMutable, allocator: std.mem.Allocator) ![]align(16) const u8 {
        // Calculate sizes with padding
        const root_count = self.roots.items.len;
        const root_count_padded = if (root_count % 2 == 1) root_count + 1 else root_count;
        const data_size = self.data_buffer.items.len;
        const data_size_padded = std.mem.alignForward(usize, data_size, 16);

        const header_size = @sizeOf(PicoVDBFileHeader);
        const grids_size = self.grids.items.len * @sizeOf(PicoVDBGrid);
        const roots_size_padded = root_count_padded * @sizeOf(PicoVDBRoot);
        const uppers_size = self.uppers.items.len * @sizeOf(PicoVDBUpper);
        const lowers_size = self.lowers.items.len * @sizeOf(PicoVDBLower);
        const leaves_size = self.leaves.items.len * @sizeOf(PicoVDBLeaf);

        const total_size = header_size + grids_size + roots_size_padded + uppers_size + lowers_size + leaves_size + data_size_padded;

        // Allocate aligned buffer
        const buffer = try allocator.alignedAlloc(u8, std.mem.Alignment.fromByteUnits(16), total_size);
        errdefer allocator.free(buffer);

        var offset: usize = 0;

        // Create updated header with final counts
        var header = self.header;
        header.magic = PICOVDB_MAGIC;
        header.version = PICOVDB_VERSION;
        header.grid_count = @intCast(self.grids.items.len);
        header.upper_count = @intCast(self.uppers.items.len);
        header.lower_count = @intCast(self.lowers.items.len);
        header.leaf_count = @intCast(self.leaves.items.len);
        header.data_count = @intCast(data_size_padded / 16); // 16-byte units

        // Copy header
        @memcpy(buffer[offset .. offset + header_size], std.mem.asBytes(&header));
        offset += header_size;

        // Copy grids
        @memcpy(buffer[offset .. offset + grids_size], std.mem.sliceAsBytes(self.grids.items));
        offset += grids_size;

        // Copy roots (with padding for 16-byte alignment)
        const actual_roots_size = root_count * @sizeOf(PicoVDBRoot);
        @memcpy(buffer[offset .. offset + actual_roots_size], std.mem.sliceAsBytes(self.roots.items));
        offset += actual_roots_size;
        if (root_count % 2 == 1) {
            const padding_root = PicoVDBRoot{ .key = [2]u32{ 0, 0 } };
            @memcpy(buffer[offset .. offset + @sizeOf(PicoVDBRoot)], std.mem.asBytes(&padding_root));
            offset += @sizeOf(PicoVDBRoot);
        }

        // Copy uppers
        @memcpy(buffer[offset .. offset + uppers_size], std.mem.sliceAsBytes(self.uppers.items));
        offset += uppers_size;

        // Copy lowers
        @memcpy(buffer[offset .. offset + lowers_size], std.mem.sliceAsBytes(self.lowers.items));
        offset += lowers_size;

        // Copy leaves
        @memcpy(buffer[offset .. offset + leaves_size], std.mem.sliceAsBytes(self.leaves.items));
        offset += leaves_size;

        // Copy data buffer (with padding)
        @memcpy(buffer[offset .. offset + data_size], self.data_buffer.items);
        offset += data_size;
        const data_padding = data_size_padded - data_size;
        if (data_padding > 0) {
            @memset(buffer[offset .. offset + data_padding], 0);
        }

        return buffer;
    }
};

// Read-only container for accessing PicoVDB data from memory buffer
pub const PicoVDBFile = struct {
    header: *const PicoVDBFileHeader,
    grids: []const PicoVDBGrid,
    roots: []const PicoVDBRoot,
    uppers: []const PicoVDBUpper,
    lowers: []const PicoVDBLower,
    leaves: []const PicoVDBLeaf,
    data_buffer: []const u8,

    pub const ParseError = error{ BufferTooSmall, InvalidMagic, UnsupportedVersion };

    // Load PicoVDB file from static buffer
    pub fn fromBytes(buffer: []align(8) const u8) ParseError!PicoVDBFile {
        if (buffer.len < @sizeOf(PicoVDBFileHeader)) return error.BufferTooSmall;
        const header: *const PicoVDBFileHeader = @ptrCast(buffer.ptr);
        if (!std.mem.eql(u32, &header.magic, &PICOVDB_MAGIC)) return error.InvalidMagic;
        if (header.version != PICOVDB_VERSION) return error.UnsupportedVersion;

        // Sections follow the header back to back. Roots are 1:1 with uppers
        // and padded to an even count to keep 16-byte alignment.
        var offset: usize = @sizeOf(PicoVDBFileHeader);
        const grids = try takeSection(PicoVDBGrid, buffer, &offset, header.grid_count);
        const roots = try takeSection(PicoVDBRoot, buffer, &offset, @as(u64, header.upper_count) + header.upper_count % 2);
        const uppers = try takeSection(PicoVDBUpper, buffer, &offset, header.upper_count);
        const lowers = try takeSection(PicoVDBLower, buffer, &offset, header.lower_count);
        const leaves = try takeSection(PicoVDBLeaf, buffer, &offset, header.leaf_count);
        const data_buffer = try takeSection(u8, buffer, &offset, @as(u64, header.data_count) * 16);

        return PicoVDBFile{
            .header = header,
            .grids = grids,
            .roots = roots[0..header.upper_count],
            .uppers = uppers,
            .lowers = lowers,
            .leaves = leaves,
            .data_buffer = data_buffer,
        };
    }

    fn takeSection(comptime T: type, buffer: []align(8) const u8, offset: *usize, count: u64) ParseError![]const T {
        // Counts come from the file. A u32 count times a node size always
        // fits in u64, but not in the usize of a 32-bit target.
        const size = count * @sizeOf(T);
        if (size > buffer.len - offset.*) return error.BufferTooSmall;
        const bytes: []align(@alignOf(T)) const u8 = @alignCast(buffer[offset.*..][0..@intCast(size)]);
        offset.* += bytes.len;
        return std.mem.bytesAsSlice(T, bytes);
    }

    // Get float value from data buffer
    pub fn getGridFloat(self: *const PicoVDBFile, grid: *const PicoVDBGrid, index: u32) f32 {
        const data_ptr: [*]const f32 = @ptrCast(@alignCast(self.data_buffer.ptr));
        // data_start is in 16-byte units, multiply by 4 to get f32 index (16 bytes = 4 f32s)
        return data_ptr[grid.data_start * 4 + index];
    }

    // Get u8 quantized value from data buffer (dequantizes to f32)
    pub fn getGridUint8(self: *const PicoVDBFile, grid: *const PicoVDBGrid, index: u32) f32 {
        const byte_offset = grid.data_start * 16 + index;
        const raw = self.data_buffer[byte_offset];
        return (@as(f32, @floatFromInt(raw)) / 127.5 - 1.0) * LEVEL_SET_HALF_WIDTH;
    }

    // Get value from data buffer, dispatching on grid_type
    pub fn getGridValue(self: *const PicoVDBFile, grid: *const PicoVDBGrid, index: u32) f32 {
        return switch (grid.grid_type) {
            GRID_TYPE_SDF_FLOAT, GRID_TYPE_FOG_FLOAT => self.getGridFloat(grid, index),
            GRID_TYPE_SDF_UINT8 => self.getGridUint8(grid, index),
            else => 0.0,
        };
    }

    // Access grid by index
    pub fn getGrid(self: *const PicoVDBFile, index: u32) ?*const PicoVDBGrid {
        if (index >= self.grids.len) return null;
        return &self.grids[index];
    }
};

// Rank query implementation
// Returns the number of set bits preceding the specified bit
// value: the mask word containing the target bit
// count: the cumulative count up to the start of this word
// bit_index: the bit position within the word (0-31)
pub fn rankQuery(value: u32, count: u32, bit_index: u5) u32 {
    const bit_mask = (@as(u32, 1) << bit_index) - 1;
    return count + @popCount(value & bit_mask);
}

// Convert coordinate to 64-bit key (matches WGSL pnanovdb_coord_to_key)
pub fn coordToKey(ijk: [3]i32) [2]u32 {
    const iu = @as(u32, @bitCast(ijk[0])) >> 12;
    const ju = @as(u32, @bitCast(ijk[1])) >> 12;
    const ku = @as(u32, @bitCast(ijk[2])) >> 12;
    const key_x = ku | (ju << 21);
    const key_y = (iu << 10) | (ju >> 11);
    return [2]u32{ key_x, key_y };
}

// Convert 3D coordinate to linear offset within leaf node (8^3 = 512)
pub fn leafCoordToOffset(ijk: [3]i32) u32 {
    const x = (@as(u32, @bitCast(ijk[0])) & 7) >> 0;
    const y = (@as(u32, @bitCast(ijk[1])) & 7) >> 0;
    const z = (@as(u32, @bitCast(ijk[2])) & 7) >> 0;
    return (x << 6) | (y << 3) | z; // x*64 + y*8 + z
}

// Convert 3D coordinate to linear offset within lower node (16^3 = 4096)
fn lowerCoordToOffset(ijk: [3]i32) u32 {
    const x = (@as(u32, @bitCast(ijk[0])) & 127) >> 3;
    const y = (@as(u32, @bitCast(ijk[1])) & 127) >> 3;
    const z = (@as(u32, @bitCast(ijk[2])) & 127) >> 3;
    return (x << 8) | (y << 4) | z; // x*256 + y*16 + z
}

// Convert 3D coordinate to linear offset within upper node (32^3 = 32768)
fn upperCoordToOffset(ijk: [3]i32) u32 {
    const x = (@as(u32, @bitCast(ijk[0])) & 4095) >> 7;
    const y = (@as(u32, @bitCast(ijk[1])) & 4095) >> 7;
    const z = (@as(u32, @bitCast(ijk[2])) & 4095) >> 7;
    return (x << 10) | (y << 5) | z; // x*1024 + y*32 + z
}

test "rank query function" {
    // Test the rank query function with known values
    const value: u32 = 0b11010110; // Binary pattern with bits set at: 1, 2, 4, 6, 7
    const count: u32 = 10; // Base count
    // Test bit 0: no bits before it, should return count (10)
    try std.testing.expectEqual(@as(u32, 10), rankQuery(value, count, 0));
    // Test bit 1: bit 0 is NOT set, should return count + 0 (10)
    try std.testing.expectEqual(@as(u32, 10), rankQuery(value, count, 1));
    // Test bit 3: bits 0,1,2 - bit 0 not set, bits 1,2 are set, should return count + 2 (12)
    try std.testing.expectEqual(@as(u32, 12), rankQuery(value, count, 3));
    // Test bit 5: bits 0-4 - bits 1,2,4 are set, should return count + 3 (13)
    try std.testing.expectEqual(@as(u32, 13), rankQuery(value, count, 5));
}

fn testHeader() PicoVDBFileHeader {
    return .{
        .magic = PICOVDB_MAGIC,
        .version = PICOVDB_VERSION,
        .grid_count = 0,
        .upper_count = 0,
        .lower_count = 0,
        .leaf_count = 0,
        .data_count = 0,
    };
}

test "fromBytes rejects counts that overflow 32-bit sizes" {
    var header align(8) = testHeader();
    const bytes: []align(8) const u8 = std.mem.asBytes(&header);
    _ = try PicoVDBFile.fromBytes(bytes);

    // Each count wraps to zero bytes when multiplied in u32.
    header.data_count = 1 << 28;
    try testing.expectError(error.BufferTooSmall, PicoVDBFile.fromBytes(bytes));
    header = testHeader();
    header.leaf_count = 1 << 28;
    try testing.expectError(error.BufferTooSmall, PicoVDBFile.fromBytes(bytes));
    header = testHeader();
    header.upper_count = std.math.maxInt(u32);
    try testing.expectError(error.BufferTooSmall, PicoVDBFile.fromBytes(bytes));
}

test "fromBytes rejects a newer version" {
    var header align(8) = testHeader();
    header.version = PICOVDB_VERSION + 1;
    try testing.expectError(error.UnsupportedVersion, PicoVDBFile.fromBytes(std.mem.asBytes(&header)));
}

test "coordinate to key conversion" {
    // Test coordinate to key conversion matches expected bit patterns
    const coord = [3]i32{ 0x12345, 0x67890, 0xABCDE };
    const key = coordToKey(coord);

    // Verify the key is computed correctly based on the WGSL algorithm
    const iu = @as(u32, @bitCast(coord[0])) >> 12;
    const ju = @as(u32, @bitCast(coord[1])) >> 12;
    const ku = @as(u32, @bitCast(coord[2])) >> 12;

    const expected_key_x = ku | (ju << 21);
    const expected_key_y = (iu << 10) | (ju >> 11);

    try std.testing.expectEqual(expected_key_x, key[0]);
    try std.testing.expectEqual(expected_key_y, key[1]);
}

test "upperCoordToOffset with negative coords" {
    // Positive coordinates
    try testing.expectEqual(@as(u32, 0), upperCoordToOffset(.{ 0, 0, 0 }));
    try testing.expectEqual(@as(u32, 1), upperCoordToOffset(.{ 0, 0, 128 }));

    // Negative coordinates (should wrap correctly)
    const neg_result = upperCoordToOffset(.{ -100, 50, 200 });
    // Should not panic and produce valid offset
    try testing.expect(neg_result < 32768); // Within 32^3 range
}

test "coordinate wrapping behavior" {
    // Test that negative coords wrap like C
    const coord: i32 = -1;
    const as_u32 = @as(u32, @bitCast(coord));
    try testing.expectEqual(@as(u32, 0xFFFFFFFF), as_u32);

    const masked = as_u32 & 4095;
    try testing.expectEqual(@as(u32, 4095), masked);
}

test "struct alignments" {
    // Verify all structs are properly sized/aligned for the file format
    std.debug.print("PicoVDBFileHeader: size={} align={}\n", .{ @sizeOf(PicoVDBFileHeader), @alignOf(PicoVDBFileHeader) });
    std.debug.print("PicoVDBGrid: size={} align={}\n", .{ @sizeOf(PicoVDBGrid), @alignOf(PicoVDBGrid) });
    std.debug.print("PicoVDBRoot: size={} align={}\n", .{ @sizeOf(PicoVDBRoot), @alignOf(PicoVDBRoot) });
    std.debug.print("PicoVDBUpper: size={} align={}\n", .{ @sizeOf(PicoVDBUpper), @alignOf(PicoVDBUpper) });
    std.debug.print("PicoVDBLower: size={} align={}\n", .{ @sizeOf(PicoVDBLower), @alignOf(PicoVDBLower) });
    std.debug.print("PicoVDBLeaf: size={} align={}\n", .{ @sizeOf(PicoVDBLeaf), @alignOf(PicoVDBLeaf) });

    // Check that sizes are multiples of alignments (no padding at end)
    try testing.expect(@sizeOf(PicoVDBGrid) % @alignOf(PicoVDBGrid) == 0);
    try testing.expect(@sizeOf(PicoVDBRoot) % @alignOf(PicoVDBRoot) == 0);
    try testing.expect(@sizeOf(PicoVDBUpper) % @alignOf(PicoVDBUpper) == 0);
    try testing.expect(@sizeOf(PicoVDBLower) % @alignOf(PicoVDBLower) == 0);
    try testing.expect(@sizeOf(PicoVDBLeaf) % @alignOf(PicoVDBLeaf) == 0);
}
