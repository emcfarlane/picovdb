
//@group(0) @binding(0) var<storage> picovdb_grids: array<PicoVDBGrid>;
//@group(0) @binding(1) var<storage> picovdb_roots: array<PicoVDBRoot>;
//@group(0) @binding(2) var<storage> picovdb_uppers: array<PicoVDBUpper>;
//@group(0) @binding(3) var<storage> picovdb_lowers: array<PicoVDBLower>;
//@group(0) @binding(4) var<storage> picovdb_leaves: array<PicoVDBLeaf>;
//@group(0) @binding(5) var<storage> picovdb_buffer: array<u32>;

// The structs of the arrays are in gen/gpu.wgsl, which goes before this file.

struct PicoVDBLevelIndex {
  level: u32,  // Level of value found
  index: u32,  // Index of its value. 0 is outside and 1 is inside, which have no stored value.
  isSurface: bool,
}
// In a region that is not loaded, the index is PICOVDB_INVALID_INDEX and
// isSurface is true: a ray has to stop there too.

// The nodes on the path to the last voxel read, as indices of their arrays.
struct PicoVDBReadAccessor {
  key: vec3i,
  grid: u32,
  upper: u32,
  lower: u32,
  leaf: u32,
  _pad: u32,
}

const PICOVDB_INVALID_INDEX: u32 = 0xFFFFFFFFu;

fn picovdbReadAccessorInit(acc: ptr<function, PicoVDBReadAccessor>, grid: u32) {
    (*acc).key = vec3i(0x7FFFFFFF);
    (*acc).grid = grid;
    (*acc).upper = PICOVDB_INVALID_INDEX;
    (*acc).lower = PICOVDB_INVALID_INDEX;
    (*acc).leaf = PICOVDB_INVALID_INDEX;
    (*acc)._pad = 0u;
}

fn picovdbReadAccessorIsCachedLeaf(acc: ptr<function, PicoVDBReadAccessor>, dirty: i32) -> bool {
    let addr = (*acc).leaf;
    let is_cached = (addr != PICOVDB_INVALID_INDEX) && (dirty & ~0x7i) == 0; // Leaf is 8x8x8 (bits 0-2)
    (*acc).leaf = select(PICOVDB_INVALID_INDEX, addr, is_cached);
    return is_cached;
}

fn picovdbReadAccessorIsCachedLower(acc: ptr<function, PicoVDBReadAccessor>, dirty: i32) -> bool {
    let addr = (*acc).lower;
    let is_cached = (addr != PICOVDB_INVALID_INDEX) && (dirty & ~0x7Fi) == 0; // Lower is 128x128x128 (bits 0-6)
    (*acc).lower = select(PICOVDB_INVALID_INDEX, addr, is_cached);
    return is_cached;
}

fn picovdbReadAccessorIsCachedUpper(acc: ptr<function, PicoVDBReadAccessor>, dirty: i32) -> bool {
    let addr = (*acc).upper;
    let is_cached = (addr != PICOVDB_INVALID_INDEX) && (dirty & ~0xFFFi) == 0; // Upper is 4096x4096x4096 (bits 0-11)
    (*acc).upper = select(PICOVDB_INVALID_INDEX, addr, is_cached);
    return is_cached;
}

fn picovdbReadAccessorComputeDirty(acc: ptr<function, PicoVDBReadAccessor>, ijk: vec3i) -> i32 {
    return (ijk.x ^ (*acc).key.x) | (ijk.y ^ (*acc).key.y) | (ijk.z ^ (*acc).key.z);
}

fn picovdbCoordToKey(ijk: vec3i) -> vec2u {
    // Use the non-native 64-bit path since WGSL doesn't have native 64-bit
    let iu = u32(ijk.x) >> 12u;
    let ju = u32(ijk.y) >> 12u;
    let ku = u32(ijk.z) >> 12u;
    let key_x = ku | (ju << 21u);
    let key_y = (iu << 10u) | (ju >> 11u);
    return vec2u(key_x, key_y);
}

fn picovdbUpperCoordToOffset(ijk: vec3i) -> u32 {
    return (((u32(ijk.x) & 0xFFFu) >> 7u) << 10u) |
           (((u32(ijk.y) & 0xFFFu) >> 7u) << 5u)  |
            ((u32(ijk.z) & 0xFFFu) >> 7u);
}

fn picovdbLowerCoordToOffset(ijk: vec3i) -> u32 {
    return (((u32(ijk.x) & 0x7Fu) >> 3u) << 8u) |
           (((u32(ijk.y) & 0x7Fu) >> 3u) << 4u) |
            ((u32(ijk.z) & 0x7Fu) >> 3u);
}

fn picovdbLeafCoordToOffset(ijk: vec3i) -> u32 {
    return ((u32(ijk.x) & 0x7u) << 6u) |
           ((u32(ijk.y) & 0x7u) << 3u) |
            (u32(ijk.z) & 0x7u);
}


// Find the upper node that holds a coordinate, or PICOVDB_INVALID_INDEX.
fn picovdbReadAccessorFindUpperIndex(
    ijk: vec3i,
    gridIndex: u32,
) -> u32 {
    let key = picovdbCoordToKey(ijk);
    let start = picovdb_grids[gridIndex].upperStart;
    let end = start + picovdb_grids[gridIndex].upperCount;
    for (var i = start; i < end; i++) {
        if (all(picovdb_roots[i].key == key)) {
            return i;
        }
    }
    return PICOVDB_INVALID_INDEX;
}

// Value index for a bit within a mask word of a leaf.
// Branchless: value -> base + local + preceding, else -> 0 or 1 (state)
// At leaf level, ALL value voxels (both surface and non-surface) store values,
// so we count all value bits (not value & ~state).
fn picovdbLeafWordValueIndex(word: PicoVDBMaskWord, valueBase: u32, bit_index: u32) -> u32 {
    let bit = 1u << bit_index;
    let is_value = (word.value & bit) != 0u;
    let is_state = (word.state & bit) != 0u;
    let preceding_mask = word.value & ((1u << bit_index) - 1u);
    return select(
        u32(is_state),
        valueBase + (word.counts & 0xFFFFu) + countOneBits(preceding_mask),
        is_value
    );
}

// The index of the child at a bit of a mask word, which has one: the first of the
// node, and those before it.
fn picovdbWordChildIndex(word: PicoVDBMaskWord, base: u32, bit_index: u32) -> u32 {
    return base + (word.counts >> 16u) + countOneBits(word.value & word.state & ((1u << bit_index) - 1u));
}

// The same for the value of a constant slot.
fn picovdbWordTileIndex(word: PicoVDBMaskWord, base: u32, bit_index: u32) -> u32 {
    return base + (word.counts & 0xFFFFu) + countOneBits(word.value & ~word.state & ((1u << bit_index) - 1u));
}

fn picovdbReadAccessorLeafGetLevelIndexAndCache(
    acc: ptr<function, PicoVDBReadAccessor>,
    ijk: vec3i,
) -> PicoVDBLevelIndex {
    let n = picovdbLeafCoordToOffset(ijk);
    let word_index = n >> 5u;
    let bit_index = n & 31u;
    let leaf = &picovdb_leaves[(*acc).leaf];
    let word = (*leaf).words[word_index];

    let bit = 1u << bit_index;
    let is_value = (word.value & bit) != 0u;
    let is_state = (word.state & bit) != 0u;

    let index = picovdbLeafWordValueIndex(word, (*leaf).valueBase, bit_index);
    return PicoVDBLevelIndex(0u, index, is_value && is_state);
}

fn picovdbReadAccessorLowerGetLevelIndexAndCache(
    acc: ptr<function, PicoVDBReadAccessor>,
    ijk: vec3i,
) -> PicoVDBLevelIndex {
    let n = picovdbLowerCoordToOffset(ijk);
    let word_index = n >> 5u;
    let bit_index = n & 31u;
    let lower = &picovdb_lowers[(*acc).lower];
    let word = (*lower).words[word_index];

    let bit = 1u << bit_index;
    let is_value = (word.value & bit) != 0u;
    let is_state = (word.state & bit) != 0u;
    if (!is_value) {
        return PicoVDBLevelIndex(1u, u32(is_state), false);
    }
    if (!is_state) {
        // Stored value: value & ~state. In a region that is not loaded every slot is
        // one, so that the test for it is not on the way to a leaf.
        if ((*lower).leafBase == PICOVDB_INVALID_INDEX) {
            return PicoVDBLevelIndex(2u, PICOVDB_INVALID_INDEX, true);
        }
        return PicoVDBLevelIndex(1u, picovdbWordTileIndex(word, (*lower).tileBase, bit_index), false);
    }
    // Child reference: value & state
    (*acc).leaf = picovdbWordChildIndex(word, (*lower).leafBase, bit_index);
    return picovdbReadAccessorLeafGetLevelIndexAndCache(acc, ijk);
}

fn picovdbReadAccessorUpperGetLevelIndexAndCache(
    acc: ptr<function, PicoVDBReadAccessor>,
    ijk: vec3i,
) -> PicoVDBLevelIndex {
    let n = picovdbUpperCoordToOffset(ijk);
    let word_index = n >> 5u;
    let bit_index = n & 31u;
    let upper = &picovdb_uppers[(*acc).upper];
    let word = (*upper).words[word_index];

    let bit = 1u << bit_index;
    let is_value = (word.value & bit) != 0u;
    let is_state = (word.state & bit) != 0u;
    if (!is_value) {
        return PicoVDBLevelIndex(2u, u32(is_state), false);
    }
    if (!is_state) {
        // Stored value: value & ~state
        return PicoVDBLevelIndex(2u, picovdbWordTileIndex(word, (*upper).tileBase, bit_index), false);
    }
    // Child reference: value & state
    (*acc).lower = picovdbWordChildIndex(word, (*upper).lowerBase, bit_index);
    return picovdbReadAccessorLowerGetLevelIndexAndCache(acc, ijk);
}

// Get level and count from root and update cache
fn picovdbReadAccessorRootGetLevelIndexAndCache(
    acc: ptr<function, PicoVDBReadAccessor>,
    ijk: vec3i,
) -> PicoVDBLevelIndex {
    (*acc).upper = picovdbReadAccessorFindUpperIndex(ijk, (*acc).grid);
    if ((*acc).upper == PICOVDB_INVALID_INDEX) {
        return PicoVDBLevelIndex(3u, 0u, false);
    }
    return picovdbReadAccessorUpperGetLevelIndexAndCache(acc, ijk);
}

fn picovdbReadAccessorGetLevelIndex(
    acc: ptr<function, PicoVDBReadAccessor>,
    ijk: vec3i,
) -> PicoVDBLevelIndex {
    let dirty = picovdbReadAccessorComputeDirty(acc, ijk);
    (*acc).key = ijk;
    if (picovdbReadAccessorIsCachedLeaf(acc, dirty)) {
        return picovdbReadAccessorLeafGetLevelIndexAndCache(acc, ijk);
    } else if (picovdbReadAccessorIsCachedLower(acc, dirty)) {
        return picovdbReadAccessorLowerGetLevelIndexAndCache(acc, ijk);
    } else if (picovdbReadAccessorIsCachedUpper(acc, dirty)) {
        return picovdbReadAccessorUpperGetLevelIndexAndCache(acc, ijk);
    } else {
        return picovdbReadAccessorRootGetLevelIndexAndCache(acc, ijk);
    }
}

// The value index of a voxel near the last one that was read, as
// picovdbReadAccessorGetLevelIndex. The accessor stays where it is, so a walk
// that looks around itself doesn't have to find its way back.
//
// One way out, as an early return for each case takes a tenth longer on an Apple
// GPU.
fn picovdbReadAccessorPeek(acc: ptr<function, PicoVDBReadAccessor>, ijk: vec3i) -> u32 {
    let dirty = picovdbReadAccessorComputeDirty(acc, ijk);
    var leaf = (*acc).leaf;
    var index = 0u;
    if (leaf == PICOVDB_INVALID_INDEX || (dirty & ~0x7Fi) != 0) {
        leaf = PICOVDB_INVALID_INDEX;
        var far = *acc;
        index = picovdbReadAccessorGetLevelIndex(&far, ijk).index;
    } else if ((dirty & ~0x7i) != 0) {
        // Another leaf of the same region, which is loaded as it has a leaf.
        let n = picovdbLowerCoordToOffset(ijk);
        let lower = &picovdb_lowers[(*acc).lower];
        let word = (*lower).words[n >> 5u];
        let bit = 1u << (n & 31u);
        leaf = PICOVDB_INVALID_INDEX;
        if ((word.value & word.state & bit) != 0u) {
            leaf = picovdbWordChildIndex(word, (*lower).leafBase, n & 31u);
        } else if ((word.value & bit) != 0u) {
            index = picovdbWordTileIndex(word, (*lower).tileBase, n & 31u);
        } else {
            index = u32((word.state & bit) != 0u);
        }
    }
    if (leaf != PICOVDB_INVALID_INDEX) {
        let n = picovdbLeafCoordToOffset(ijk);
        index = picovdbLeafWordValueIndex(picovdb_leaves[leaf].words[n >> 5u], picovdb_leaves[leaf].valueBase, n & 31u);
    }
    return index;
}

// A cube around a voxel without surface voxels, for a ray to cross in one step.
struct PicoVDBCube {
    size: i32, // a power of 2, which its corner is a multiple of
    isSurface: bool, // the voxel is one itself, and the cube has a size of 1
    isLoaded: bool, // if not, the cube is its region
}

// The largest of a few cubes around a voxel that the masks show to be empty: 2
// voxels wide in a leaf, and 1 or 2 slots outside of them. A mask has two words
// for a cube of 2^3, next to each other along x.
fn picovdbReadAccessorGetCube(acc: ptr<function, PicoVDBReadAccessor>, ijk: vec3i) -> PicoVDBCube {
    let dirty = picovdbReadAccessorComputeDirty(acc, ijk);
    (*acc).key = ijk;
    if ((dirty & ~0x7Fi) != 0) {
        (*acc).lower = PICOVDB_INVALID_INDEX;
        (*acc).leaf = PICOVDB_INVALID_INDEX;
        if ((dirty & ~0xFFFi) != 0) { (*acc).upper = picovdbReadAccessorFindUpperIndex(ijk, (*acc).grid); }
        if ((*acc).upper != PICOVDB_INVALID_INDEX) {
            let n = picovdbUpperCoordToOffset(ijk);
            let upper = &picovdb_uppers[(*acc).upper];
            let word = (*upper).words[n >> 5u];
            let children = word.value & word.state;
            let bit = 1u << (n & 31u);
            if ((children & bit) != 0u) {
                (*acc).lower = picovdbWordChildIndex(word, (*upper).lowerBase, n & 31u);
            }
        }
    }
    if ((*acc).lower == PICOVDB_INVALID_INDEX) {
        return PicoVDBCube(select(128, 4096, (*acc).upper == PICOVDB_INVALID_INDEX), false, true);
    }
    if ((dirty & ~0x7i) != 0 || (*acc).leaf == PICOVDB_INVALID_INDEX) {
        let n = picovdbLowerCoordToOffset(ijk);
        let lower = &picovdb_lowers[(*acc).lower];
        if ((*lower).leafBase == PICOVDB_INVALID_INDEX) { return PicoVDBCube(128, false, false); }
        let word = (*lower).words[n >> 5u];
        let children = word.value & word.state;
        let bit = 1u << (n & 31u);
        if ((children & bit) == 0u) {
            (*acc).leaf = PICOVDB_INVALID_INDEX;
            let beside = (*lower).words[(n >> 5u) ^ 8u];
            let is_empty = ((children | (beside.value & beside.state)) & (0x00030003u << (n & 14u))) == 0u;
            return PicoVDBCube(select(8, 16, is_empty), false, true);
        }
        (*acc).leaf = picovdbWordChildIndex(word, (*lower).leafBase, n & 31u);
    }
    let n = picovdbLeafCoordToOffset(ijk);
    let leaf = &picovdb_leaves[(*acc).leaf];
    let word = (*leaf).words[n >> 5u];
    let beside = (*leaf).words[(n >> 5u) ^ 2u];
    let surface = word.value & word.state;
    let is_empty = ((surface | (beside.value & beside.state)) & (0x0303u << (n & 22u))) == 0u;
    return PicoVDBCube(select(1, 2, is_empty), ((surface >> (n & 31u)) & 1u) != 0u, true);
}

// --- HDDA (Hierarchical Digital Differential Analyzer) ---
const PICOVDB_HDDA_FLOAT_MAX: f32 = 1e38;

struct PicoVDBHDDA {
    voxel: vec3i,
    dim: i32,
    step: vec3i,
    tmin: f32,
    delta: vec3f,
    tmax: f32,
    next: vec3f,
}

fn picovdbHDDAInit(
    hdda: ptr<function, PicoVDBHDDA>,
    origin: vec3f,
    tmin: f32,
    direction: vec3f,
    tmax: f32,
    direction_inv: vec3f,
    dim: i32
) {
    let pos = origin + direction * tmin;
    let mask = vec3i(~(dim - 1));
    let vox = vec3i(floor(pos)) & mask;

    (*hdda).dim = dim;
    (*hdda).tmin = tmin;
    (*hdda).tmax = tmax;
    (*hdda).voxel = vox;
    (*hdda).step = vec3i(sign(direction));
    (*hdda).delta = abs(f32(dim) * direction_inv); // Pre-multiply delta by dim

    let base = (*hdda).tmin + (vec3f(vox) - pos) * direction_inv;
    let pos_offset = base + (*hdda).delta;
    (*hdda).next = select(
        select(base, pos_offset, (*hdda).step > vec3i(0)),
        vec3f(PICOVDB_HDDA_FLOAT_MAX),
        direction == vec3f(0.0)
    );

}

// Update HDDA to switch hierarchical level
fn picovdbHDDAUpdate(
    hdda: ptr<function, PicoVDBHDDA>,
    origin: vec3f,
    dim: i32,
    direction: vec3f,
    direction_inv: vec3f,
) {
    let mask = vec3i(~(dim - 1));
    let voxel_min = (*hdda).voxel & mask;
    let voxel_max = ((*hdda).voxel + vec3i((*hdda).dim - 1)) & mask;

    (*hdda).dim = dim;
    (*hdda).delta = abs(f32(dim) * direction_inv);

    let pos = origin + direction * (*hdda).tmin;
    let vox = clamp(vec3i(floor(pos)) & mask, voxel_min, voxel_max);
    (*hdda).voxel = vox;

    let base = (*hdda).tmin + (vec3f(vox) - pos) * direction_inv;
    let pos_offset = base + (*hdda).delta;
    (*hdda).next = select(
        select(base, pos_offset, (*hdda).step > vec3i(0)),
        vec3f(PICOVDB_HDDA_FLOAT_MAX),
        direction == vec3f(0.0)
    );
}

fn picovdbHDDAStep(hdda: ptr<function, PicoVDBHDDA>) {
    // Determine which axis has the nearest boundary.
    let next = (*hdda).next;
    let is_x = next.x <= next.y && next.x <= next.z;
    let is_y = !is_x && next.y < next.z;
    let mask = vec3<bool>(is_x, is_y, !is_x && !is_y);
    (*hdda).tmin = select(select(next.z, next.y, is_y), next.x, is_x);
    (*hdda).next += select(vec3f(0.0), (*hdda).delta, mask);
    (*hdda).voxel += select(vec3i(0), vec3i((*hdda).dim) * (*hdda).step, mask);
}

// Clips the ray's range to a bounding box. Returns false when nothing is left.
fn picovdbHDDARayClip(
    bbox_min: vec3f,
    bbox_max: vec3f,
    origin: vec3f,
    tmin: ptr<function, f32>,
    dir_inv: vec3f,
    tmax: ptr<function, f32>
) -> bool {
    let t0 = (bbox_min - origin) * dir_inv;
    let t1 = (bbox_max - origin) * dir_inv;
    let tmin3 = min(t0, t1);
    let tmax3 = max(t0, t1);
    let tnear = max(tmin3.x, max(tmin3.y, tmin3.z));
    let tfar = min(tmax3.x, min(tmax3.y, tmax3.z));
    *tmin = max(*tmin, tnear);
    *tmax = min(*tmax, tfar);
    return *tmin <= *tmax;
}

// Dimension based on level (for HDDA stepping)
// Level 0 (Leaf) -> 1
// Level 1 (Lower) -> 8 (2^3)
// Level 2 (Upper) -> 128 (2^7)
// Level 3 (Root) -> 4096 (2^12)
const picovdbDimForLevel = array(1, 8, 128, 4096);

// A stored value: an integer as it is, or a float. Without a branch, as a switch
// on the format takes a tenth of the time of a ray.
fn picovdbGetStored(format: u32, index: u32) -> f32 {
    let shift = (0x0112u >> (format * 4u)) & 3u; // 4, 2, 2 or 1 values in a word
    let bits = 32u >> shift;
    let word = picovdb_buffer[index >> shift] >> ((index & ((1u << shift) - 1u)) * bits);
    let whole = f32(word & (0xFFFFFFFFu >> (32u - bits)));
    let half = unpack2x16float(word).x;
    return select(select(whole, half, format == PICOVDB_FORMAT_F16), bitcast<f32>(word), format == PICOVDB_FORMAT_F32);
}

// What a region that is not loaded reads as. No grid has this value.
const PICOVDB_UNKNOWN: f32 = 1e30;

// The value at an index from picovdbReadAccessorGetLevelIndex.
fn picovdbGetValue(gridIndex: u32, index: u32) -> f32 {
    let grid = &picovdb_grids[gridIndex];
    if (index < 2u) {
        return select((*grid).outside, (*grid).inside, index == 1u);
    }
    if (index == PICOVDB_INVALID_INDEX) { return PICOVDB_UNKNOWN; }
    return (*grid).valueMin + picovdbGetStored((*grid).format, index) * (*grid).valueScale;
}

struct PicoVDBLevel {
    grid: u32,
    scale: f32, // How many voxels of the full resolution fit along one of its voxels.
}

// The level of a grid to read for a pixel that is so many voxels wide: the
// coarsest whose voxels are not wider than the pixel. A position in the grid is
// position / scale in the level, and a distance along a ray is
// distance / scale.
fn picovdbGetLevel(grid: u32, pixel_width: f32) -> PicoVDBLevel {
    var level = PicoVDBLevel(grid, 1.0);
    loop {
        let coarser = picovdb_grids[level.grid].coarser;
        if (coarser == PICOVDB_INVALID_INDEX || level.scale * 2.0 > pixel_width) { break; }
        level = PicoVDBLevel(coarser, level.scale * 2.0);
    }
    return level;
}

// Check if a voxel at the given coordinate is a surface voxel (value=1, state=1 at leaf level).
// The accessor's leaf cache must already be set (call after getLevelIndex returns level 0).
fn picovdbIsSurface(acc: ptr<function, PicoVDBReadAccessor>, ijk: vec3i) -> bool {
    let n = picovdbLeafCoordToOffset(ijk);
    let leaf = &picovdb_leaves[(*acc).leaf];
    let word = (*leaf).words[n >> 5u];
    let bit = 1u << (n & 31u);
    return (word.value & word.state & bit) != 0u;
}

// Get the surface/texture index for a surface voxel (value=1, state=1 at leaf level).
// Only valid when picovdbIsSurface returns true.
fn picovdbGetSurfaceIndex(acc: ptr<function, PicoVDBReadAccessor>, ijk: vec3i) -> u32 {
    let n = picovdbLeafCoordToOffset(ijk);
    let word_index = n >> 5u;
    let bit_index = n & 31u;
    let leaf = &picovdb_leaves[(*acc).leaf];
    let word = (*leaf).words[word_index];
    let preceding = word.value & word.state & ((1u << bit_index) - 1u);
    return (*leaf).surfaceBase
        + (word.counts >> 16u)
        + countOneBits(preceding);
}

// Paint is stored as sRGB, but light adds up in linear colors. So shaders blend
// and return those.
fn picovdbLinearFromSrgb(c: vec3f) -> vec3f {
    return select(pow((c + 0.055) / 1.055, vec3f(2.4)), c / 12.92, c <= vec3f(0.04045));
}

// The paint of a surface voxel, by its index from picovdbGetSurfaceIndex: a
// linear color, and in alpha how much of the voxel it covers. All zeros in a
// grid without paint.
fn picovdbGetColor(gridIndex: u32, surfaceIndex: u32) -> vec4f {
    let first = picovdb_grids[gridIndex].colors;
    if (first == PICOVDB_INVALID_INDEX) { return vec4f(0.0); }
    let color = unpack4x8unorm(picovdb_buffer[first + surfaceIndex]);
    return vec4f(picovdbLinearFromSrgb(color.rgb), color.a);
}

// The paint at a point on the surface, such as a ray's hit: a blend of the
// surface voxels around it, by how near their centers are.
fn picovdbSampleColor(acc: ptr<function, PicoVDBReadAccessor>, pos: vec3f) -> vec4f {
    if (picovdb_grids[(*acc).grid].colors == PICOVDB_INVALID_INDEX) { return vec4f(0.0); }
    let corner = floor(pos - 0.5);
    let f = pos - 0.5 - corner;
    var light = vec3f(0.0);
    var paint = 0.0;
    var total = 0.0;
    for (var i = 0u; i < 8u; i++) {
        let at = vec3u(i >> 2u, (i >> 1u) & 1u, i & 1u);
        let ijk = vec3i(corner) + vec3i(at);
        if (!picovdbReadAccessorGetLevelIndex(acc, ijk).isSurface) { continue; }
        let along = select(1.0 - f, f, at == vec3u(1u));
        let weight = along.x * along.y * along.z;
        let color = picovdbGetColor((*acc).grid, picovdbGetSurfaceIndex(acc, ijk));
        light += color.rgb * color.a * weight;
        paint += color.a * weight;
        total += weight;
    }
    if (paint == 0.0) { return vec4f(0.0); }
    return vec4f(light / paint, paint / total);
}

// A ray through a grid, in voxels of the full resolution.
struct PicoVDBRay {
    origin: vec3f,
    tmin: f32,
    direction: vec3f,
    tmax: f32,
    // How wide its pixel is at the origin, and how much wider it gets per unit of
    // distance. They pick the level. Once the ray has spread to half a voxel, a hit
    // is only as exact as the voxel. A shadow ray has a width and no spread, so
    // that it doesn't hit the surface that it leaves.
    width: f32,
    spread: f32,
}

struct PicoVDBHit {
    hit: bool,
    distance: f32, // along the ray
    normal: vec3f, // not normalized, see picovdbHitNormal
    level: PicoVDBLevel, // the level that was hit
    steps: u32, // of the walk, to show its cost
    voxel: vec3i, // of that level, whose cell the surface is in
}

// How far along a ray to read a level that suits its pixel at t: up to where the
// pixel has room for the next one.
fn picovdbGetLevelEnd(level: PicoVDBLevel, ray: PicoVDBRay, t: f32) -> f32 {
    if (ray.spread <= 0.0 || picovdb_grids[level.grid].coarser == PICOVDB_INVALID_INDEX) { return ray.tmax; }
    return min(ray.tmax, max(t, ((level.scale * 2.0) - ray.width) / ray.spread));
}

// Every step crosses a side of a voxel, so a walk ends without this. It is for a GPU
// where rounding keeps one from it, and far more than a ray takes along a surface
// through a whole grid. One from the size of the grid makes rays a tenth slower on
// an Apple GPU.
const PICOVDB_WALK_STEPS = 1 << 20;

const PICOVDB_WALK_MISS = 0u;
const PICOVDB_WALK_HIT = 1u;
const PICOVDB_WALK_GAP = 2u; // tmin to tmax passes through a region that is not loaded

struct PicoVDBWalk {
    result: u32,
    steps: u32,
    tmin: f32, // of the hit, or where the gap starts
    tmax: f32,
    normal: vec3f,
    voxel: vec3i,
}

// Walks a ray through one grid, up to a surface or a gap. The ray is in voxels
// of this grid.
//
// One loop, which tests a surface voxel as soon as it is there. A loop inside
// that first looks for one is faster for camera rays, but rays that leave a
// surface wait for each other in it and take up to twice as long.
fn picovdbWalk(acc: ptr<function, PicoVDBReadAccessor>, ray: PicoVDBRay) -> PicoVDBWalk {
    let grid = &picovdb_grids[(*acc).grid];
    let origin = ray.origin;
    // An axis that the ray doesn't move along gets its sides far away.
    let direction = select(ray.direction, vec3f(1e-20), ray.direction == vec3f(0.0));
    let direction_inv = 1.0 / direction;
    let is_forward = direction > vec3f(0.0);
    var t = ray.tmin;
    var tmax = ray.tmax;
    var walk = PicoVDBWalk(PICOVDB_WALK_MISS, 0u, t, tmax, vec3f(0.0), vec3i(0));
    if (!picovdbHDDARayClip(vec3f((*grid).boundsMin), vec3f((*grid).boundsMax + vec3i(1)), origin, &t, direction_inv, &tmax)) {
        return walk;
    }
    var voxel = clamp(vec3i(floor(origin + (direction * t))), (*grid).boundsMin, (*grid).boundsMax);
    for (var i = 0; i < PICOVDB_WALK_STEPS; i++) {
        walk.steps += 1u;
        walk.voxel = voxel; // here, as setting it at each hit is slower on an Apple GPU
        let cube = picovdbReadAccessorGetCube(acc, voxel);
        let low = voxel & vec3i(-cube.size);
        let sides = (vec3f(select(low, low + cube.size, is_forward)) - origin) * direction_inv;
        let exit = min(sides.x, min(sides.y, sides.z));
        // Rounding can put a side that the ray is nearly parallel to behind it.
        let end = max(t, min(exit, tmax));

        if (cube.isSurface || !cube.isLoaded) {
            var stencil: PicoVDBStencil;
            var is_gap = !cube.isLoaded;
            if (!is_gap) {
                stencil = picovdbSampleStencil(acc, voxel);
                // The last voxels of a region read their far corners from the next one.
                is_gap = any((voxel & vec3i(127)) == vec3i(127)) && picovdbStencilIsUnknown(stencil);
            }
            if (is_gap) {
                // One without a length is where the last gap ended, with a side that the ray
                // is nearly parallel to. The ray goes on, or it would come back here.
                if (end > t) {
                    walk.result = PICOVDB_WALK_GAP;
                    walk.tmin = t;
                    walk.tmax = end;
                    return walk;
                }
            } else {
                let local = clamp(origin + (direction * t) - vec3f(voxel), vec3f(0.0), vec3f(1.0));
                if (t * ray.spread >= 0.5) {
                    // The voxel is not wider than a pixel, so where it starts is close enough.
                    walk.result = PICOVDB_WALK_HIT;
                    walk.tmin = t;
                    walk.normal = picovdbTrilinearGradient(local, stencil);
                    return walk;
                }
                let hit = picovdbVoxelIntersect(local, ray.direction, end - t, stencil);
                if (hit.hit) {
                    walk.result = PICOVDB_WALK_HIT;
                    walk.tmin = t + hit.t;
                    walk.normal = hit.normal;
                    return walk;
                }
            }
        }
        // Written so that a ray which isn't a number ends too.
        if (!(exit < tmax)) { break; }

        // Across the nearest side. Along it, rounding can't take the ray out of the cube.
        t = max(t, exit); // not end, which is slower on an Apple GPU
        let along = clamp(vec3i(floor(origin + (direction * t))), low, low + cube.size - 1);
        let is_x = sides.x == exit;
        let is_y = !is_x && sides.y == exit;
        voxel = select(along, select(low - 1, low + cube.size, is_forward), vec3<bool>(is_x, is_y, !is_x && !is_y));
    }
    return walk;
}

// The first surface along a ray. Each part of the ray reads the level that
// suits its pixel, and where that is not loaded, the next coarser one that is.
//
// Two levels don't meet exactly, but no ray slips through between them: one
// that enters a cell behind its surface hits it there.
fn picovdbTrace(grid: u32, ray: PicoVDBRay) -> PicoVDBHit {
    var hit = PicoVDBHit(false, ray.tmax, vec3f(0.0), PicoVDBLevel(grid, 1.0), 0u, vec3i(0));
    var t = ray.tmin;
    var tmax = ray.tmax;
    let bounds_min = vec3f(picovdb_grids[grid].boundsMin);
    let bounds_max = vec3f(picovdb_grids[grid].boundsMax + vec3i(1));
    if (!picovdbHDDARayClip(bounds_min, bounds_max, ray.origin, &t, 1 / ray.direction, &tmax)) {
        return hit;
    }
    var level = hit.level;
    var end = t;
    var is_fallback = false;
    for (var i = 0; i < 256; i++) { // Fixed loop limit for GPU safety
        if (!is_fallback) {
            level = picovdbGetLevel(grid, ray.width + (t * ray.spread));
            end = min(tmax, picovdbGetLevelEnd(level, ray, t));
        }
        var acc: PicoVDBReadAccessor;
        picovdbReadAccessorInit(&acc, level.grid);
        let walk = picovdbWalk(&acc, PicoVDBRay(ray.origin / level.scale, t / level.scale, ray.direction, end / level.scale, ray.width / level.scale, ray.spread));
        hit.steps += walk.steps;
        if (walk.result == PICOVDB_WALK_HIT) {
            hit.hit = true;
            hit.distance = walk.tmin * level.scale;
            hit.normal = walk.normal;
            hit.voxel = walk.voxel;
            hit.level = level;
            break;
        }
        let coarser = picovdb_grids[level.grid].coarser;
        is_fallback = walk.result == PICOVDB_WALK_GAP && coarser != PICOVDB_INVALID_INDEX;
        if (is_fallback) {
            // Cross the gap in the coarser level, then come back to this one.
            t = max(t, walk.tmin * level.scale);
            end = min(end, walk.tmax * level.scale);
            level = PicoVDBLevel(coarser, level.scale * 2.0);
        } else {
            // A little further, so that rounding doesn't leave it in the same cell.
            t = end + max(1e-4, end * 1e-6);
            if (t > tmax) { break; }
        }
    }
    return hit;
}

// The paint where a ray hit, as picovdbSampleColor.
fn picovdbHitColor(ray: PicoVDBRay, hit: PicoVDBHit) -> vec4f {
    var acc: PicoVDBReadAccessor;
    picovdbReadAccessorInit(&acc, hit.level.grid);
    return picovdbSampleColor(&acc, (ray.origin + (ray.direction * hit.distance)) / hit.level.scale);
}

// The normal to shade a hit with, not normalized. hit.normal is that of the
// surface in one voxel, and jumps at its sides, so voxels look like facets up
// close. This one is smooth from voxel to voxel: along each axis, the
// difference between the values half a voxel to both sides.
//
// It fades in as a voxel gets from 2 to 4 pixels wide. Further away it is that
// of one voxel, and costs no more than hit.normal. A shader that needs both
// pays for both.
//
// That is as smooth as the blend of 8 voxels in section 3.2 of the paper below,
// and reads less: the corners of the cell, and 4 values past its nearer side on
// each axis. One lookup in one loop, as in picovdbSampleStencil. A second loop
// for the 12, or a branch on the value, doubles what this costs.
fn picovdbHitNormal(ray: PicoVDBRay, hit: PicoVDBHit) -> vec3f {
    if (!hit.hit) { return vec3f(0.0); }
    let pixel = (ray.width + (hit.distance * ray.spread)) / hit.level.scale;
    let pos = (ray.origin + (ray.direction * hit.distance)) / hit.level.scale;
    var acc: PicoVDBReadAccessor;
    picovdbReadAccessorInit(&acc, hit.level.grid);
    let f = clamp(pos - vec3f(hit.voxel), vec3f(0.0), vec3f(1.0));
    // How much the values along an axis count in its difference: those at the
    // far corners, past the side, and at the near corners. They add up to 0.
    let far = min(f + 0.5, 2.0 - (2.0 * f));
    let past = f - 0.5;
    let near = -far - past;
    var blended = vec3f(0.0);
    var single = vec3f(0.0); // of the one voxel
    var is_known = true;
    let count = select(8u, 20u, pixel < 0.5);
    for (var i = 0u; i < count; i++) {
        var corner = vec3i(vec3u(i >> 2u, i >> 1u, i) & vec3u(1u));
        var counts = select(near, far, corner == vec3i(1));
        var sides = vec3f(corner * 2 - 1);
        if (i >= 8u) {
            // Past the side of this axis, and at the corners of the other two.
            let axis = (i >> 2u) - 2u;
            let is_axis = vec3u(0u, 1u, 2u) == vec3u(axis);
            corner = select(select(corner.zyz, corner.yyz, axis == 1u), select(vec3i(-1), vec3i(2), f >= vec3f(0.5)), is_axis);
            counts = select(vec3f(0.0), past, is_axis);
            sides = vec3f(0.0);
        }
        let value = picovdbGetValue(acc.grid, picovdbReadAccessorGetLevelIndex(&acc, hit.voxel + corner).index);
        is_known = is_known && value != PICOVDB_UNKNOWN;
        let w = select(1.0 - f, f, corner == vec3i(1));
        let across = value * vec3f(w.y * w.z, w.x * w.z, w.x * w.y);
        blended += across * counts;
        single += across * sides;
    }
    // There is no blend next to a region that is not loaded, and in something
    // thinner than a voxel it can be that of the other side.
    if (count == 8u || !is_known || dot(blended, ray.direction) >= 0.0) { return single; }
    return mix(blended, single, smoothstep(0.25, 0.5, pixel));
}

// A march through the fog of a density grid, one stretch of the ray at a time.
// What the fog looks like is up to the caller:
//
//   var fog = picovdbFogStart(grid, ray);
//   while (picovdbFogNext(&fog)) {
//       let passed = exp(-fog.density * fog.length * extinction);
//       light += transmittance * (1.0 - passed) * color;
//       transmittance *= passed;
//   }
//
// Density is linear between voxels, and a stretch ends where the ray leaves a
// voxel's cell. So there is no step size to choose, and density * length is
// exact.
struct PicoVDBFog {
    // The stretch, in voxels of the full resolution.
    distance: f32, // along the ray, to where it starts
    length: f32,
    density: f32, // its mean, 0 where there is no fog
    steps: u32, // so far, to show the cost

    ray: PicoVDBRay,
    grid: u32,
    // The level that is read, and how far along the ray.
    level: PicoVDBLevel,
    end: f32,
    // Of this level, in its voxels.
    acc: PicoVDBReadAccessor,
    hdda: PicoVDBHDDA,
}

fn picovdbFogStart(grid: u32, ray: PicoVDBRay) -> PicoVDBFog {
    var fog: PicoVDBFog;
    fog.ray = ray;
    fog.grid = grid;
    picovdbFogEnter(&fog, ray.tmin);
    return fog;
}

// Goes on at t, in the level that suits the pixel there.
fn picovdbFogEnter(fog: ptr<function, PicoVDBFog>, t: f32) {
    let ray = (*fog).ray;
    let level = picovdbGetLevel((*fog).grid, ray.width + (t * ray.spread));
    picovdbFogEnterLevel(fog, level, t, picovdbGetLevelEnd(level, ray, t));
}

fn picovdbFogEnterLevel(fog: ptr<function, PicoVDBFog>, level: PicoVDBLevel, t: f32, end: f32) {
    let grid = &picovdb_grids[level.grid];
    let origin = (*fog).ray.origin / level.scale;
    let direction = (*fog).ray.direction;
    let direction_inv = 1 / direction;
    var tmin = t / level.scale;
    var tmax = end / level.scale;
    // The cells before the first voxels have fog too.
    if (!picovdbHDDARayClip(vec3f((*grid).boundsMin - vec3i(1)), vec3f((*grid).boundsMax + vec3i(1)), origin, &tmin, direction_inv, &tmax)) {
        tmax = tmin;
    }
    var acc: PicoVDBReadAccessor;
    picovdbReadAccessorInit(&acc, level.grid);
    var hdda: PicoVDBHDDA;
    picovdbHDDAInit(&hdda, origin, tmin, direction, tmax, direction_inv, 8);
    (*fog).level = level;
    (*fog).end = end;
    (*fog).acc = acc;
    (*fog).hdda = hdda;
}

// Moves on to the next stretch. False at the end of the ray.
//
// It has no loop on purpose. Rays run side by side, and one that looks for its
// next fog in here would hold up all the others at every call.
fn picovdbFogNext(fog: ptr<function, PicoVDBFog>) -> bool {
    let ray = (*fog).ray;
    let level = (*fog).level;
    var hdda = (*fog).hdda;
    (*fog).length = 0.0;
    (*fog).density = 0.0;
    // Written so that a ray which isn't a number ends too.
    if (!(hdda.tmin < hdda.tmax)) {
        // A little further, so that rounding doesn't leave it in the same cell.
        let t = (*fog).end + max(1e-4, (*fog).end * 1e-6);
        if (t >= ray.tmax) { return false; }
        picovdbFogEnter(fog, t);
        return true;
    }
    (*fog).steps += 1u;
    let origin = ray.origin / level.scale;
    var acc = (*fog).acc;
    let found = picovdbReadAccessorGetLevelIndex(&acc, hdda.voxel);
    let dim = picovdbDimForLevel[found.level];
    if (hdda.dim != dim) {
        // Look again, at the voxel that the ray is in at this level of the tree.
        picovdbHDDAUpdate(&hdda, origin, dim, ray.direction, 1 / ray.direction);
        (*fog).acc = acc;
        (*fog).hdda = hdda;
        return true;
    }

    let voxel = hdda.voxel;
    let start = hdda.tmin;
    picovdbHDDAStep(&hdda);
    let exit = min(hdda.tmin, hdda.tmax);
    var density = 0.0;
    var is_gap = found.index == PICOVDB_INVALID_INDEX;
    if (dim > 1) {
        // The last cells of a constant slot reach into the next one. The fog there
        // is left out: in a cloud it is 0.007% of all, and would cost many lookups.
        density = picovdbGetValue(level.grid, found.index);
    } else {
        let stencil = picovdbSampleStencil(&acc, voxel);
        // The last voxels of a region read their far corners from the next one.
        is_gap = any((voxel & vec3i(127)) == vec3i(127)) && picovdbStencilIsUnknown(stencil);
        // Along a line through a cell the density is a cubic, so this is its exact mean.
        let first = origin + (ray.direction * start) - vec3f(voxel);
        let last = origin + (ray.direction * exit) - vec3f(voxel);
        density = (picovdbTrilinearInterpolation(first, stencil)
            + (4.0 * picovdbTrilinearInterpolation((first + last) * 0.5, stencil))
            + picovdbTrilinearInterpolation(last, stencil)) / 6.0;
    }
    (*fog).acc = acc;
    (*fog).hdda = hdda;
    let coarser = picovdb_grids[level.grid].coarser;
    if (is_gap && coarser != PICOVDB_INVALID_INDEX) {
        // Cross it in the coarser level, then come back to this one.
        picovdbFogEnterLevel(fog, PicoVDBLevel(coarser, level.scale * 2.0), start * level.scale, exit * level.scale);
        return true;
    }
    (*fog).distance = start * level.scale;
    (*fog).length = (exit - start) * level.scale;
    (*fog).density = select(max(density, 0.0), 0.0, is_gap);
    return true;
}

// The density along a ray, added up. exp(-depth * extinction) of the light
// passes. It doesn't look further once the sum is over the limit.
fn picovdbFogDepth(grid: u32, ray: PicoVDBRay, limit: f32) -> f32 {
    var fog = picovdbFogStart(grid, ray);
    var depth = 0.0;
    while (depth < limit && picovdbFogNext(&fog)) {
        depth += fog.density * fog.length;
    }
    return depth;
}

struct PicoVDBStencil {
    v000: f32, v001: f32, v010: f32, v011: f32,
    v100: f32, v101: f32, v110: f32, v111: f32,
}

// Whether a corner is in a region that is not loaded.
fn picovdbStencilIsUnknown(s: PicoVDBStencil) -> bool {
    let near = max(max(s.v000, s.v001), max(s.v010, s.v011));
    let far = max(max(s.v100, s.v101), max(s.v110, s.v111));
    return max(near, far) == PICOVDB_UNKNOWN;
}

// The values at the corners of a voxel's cell: its own and those after it.
//
// Read the voxel with the accessor first, which stays there, or each corner is
// looked up from the root. One lookup in a loop, since code for each corner runs at
// half the speed on an Apple GPU.
fn picovdbSampleStencil(
    acc: ptr<function, PicoVDBReadAccessor>,
    ijk: vec3i,
) -> PicoVDBStencil {
    var v: array<f32, 8>;
    for (var i = 0u; i < 8u; i++) {
        let corner = ijk + vec3i(vec3u(i >> 2u, (i >> 1u) & 1u, i & 1u));
        v[i] = picovdbGetValue((*acc).grid, picovdbReadAccessorPeek(acc, corner));
    }
    return PicoVDBStencil(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]);
}

// Compute trilinear gradient from 2x2x2 stencil
fn picovdbTrilinearGradient(uvw: vec3f, s: PicoVDBStencil) -> vec3f {
    // Interpolate values along Z for the four XY columns
    let v00z = mix(s.v000, s.v001, uvw.z);
    let v01z = mix(s.v010, s.v011, uvw.z);
    let v10z = mix(s.v100, s.v101, uvw.z);
    let v11z = mix(s.v110, s.v111, uvw.z);

    // Interpolate values along Y for the two X slabs
    let v0yz = mix(v00z, v01z, uvw.y);
    let v1yz = mix(v10z, v11z, uvw.y);

    // X Gradient: Difference between the two YZ-interpolated slabs
    let grad_x = v1yz - v0yz;

    // Y Gradient: Interpolate the differences along X
    let grad_y = mix(v01z - v00z, v11z - v10z, uvw.x);

    // Z Gradient: Interpolate the differences along X and Y
    let dZ00 = s.v001 - s.v000;
    let dZ01 = s.v011 - s.v010;
    let dZ10 = s.v101 - s.v100;
    let dZ11 = s.v111 - s.v110;
    let grad_z = mix(mix(dZ00, dZ01, uvw.y), mix(dZ10, dZ11, uvw.y), uvw.x);

    return vec3f(grad_x, grad_y, grad_z);
}

// Trilinear interpolation of a value at position uvw within a voxel stencil
fn picovdbTrilinearInterpolation(uvw: vec3f, s: PicoVDBStencil) -> f32 {
    // Interpolate along Z
    let v00 = mix(s.v000, s.v001, uvw.z);
    let v01 = mix(s.v010, s.v011, uvw.z);
    let v10 = mix(s.v100, s.v101, uvw.z);
    let v11 = mix(s.v110, s.v111, uvw.z);
    // Interpolate along Y
    let v0 = mix(v00, v01, uvw.y);
    let v1 = mix(v10, v11, uvw.y);
    // Interpolate along X
    return mix(v0, v1, uvw.x);
}

fn picovdbSampleTrilinear(
    acc: ptr<function, PicoVDBReadAccessor>,
    pos: vec3f
) -> f32 {
    let ijk = vec3i(floor(pos));
    let uvw = fract(pos);
    _ = picovdbReadAccessorGetLevelIndex(acc, ijk); // for the corners to be found from its leaf
    let s = picovdbSampleStencil(acc, ijk);
    return picovdbTrilinearInterpolation(uvw, s);
}

// ============================================================================
// Analytical Ray–Voxel Intersection for Trilinearly Interpolated SDF Grids
//
// Based on: Hansson-Söderlund, Evans, Akenine-Möller,
//   "Ray Tracing of Signed Distance Function Grids", JCGT 2022
//   https://jcgt.org/published/0011/03/06/
//
// Given the 2x2x2 SDF stencil at a voxel's corners, trilinear interpolation
// defines a cubic implicit surface f(x,y,z) = 0. Substituting the ray
// parametrically yields a cubic polynomial in t: c3*t^3 + c2*t^2 + c1*t + c0 = 0.
// We use Marmitt's interval splitting (via the derivative roots) to isolate
// monotonic sub-intervals, then Newton-Raphson to refine the root.
// ============================================================================

struct PicoVDBVoxelHit {
    hit:    bool,
    t:      f32,     // parametric distance in voxel-local space
    uvw:    vec3f,   // hit position in voxel-local [0,1]^3
    normal: vec3f,   // analytic surface normal
}

// Newton-Raphson refinement within a monotonic interval.
// 3 fixed iterations with regula falsi seed — no convergence branch.
fn picovdbSolveNewton(
    c: vec4f,
    t_start: f32, t_end: f32,
    g_start: f32, g_end: f32,
    o: vec3f, d: vec3f,
    stencil: PicoVDBStencil,
) -> PicoVDBVoxelHit {
    // Regula falsi initial guess
    var t = (g_end * t_start - g_start * t_end) / (g_end - g_start);

    // 3 NR iterations — quadratic convergence from a good initial guess
    // means ~12 digits of precision, well beyond f32's ~7.
    for (var i = 0; i < 3; i++) {
        let gt  = ((c.w * t + c.z) * t + c.y) * t + c.x;
        let gdt = (3.0 * c.w * t + 2.0 * c.z) * t + c.y;
        // Guard: if derivative is near zero (tangential graze), stop.
        // Without this, t can fly to infinity and corrupt the result.
        if (abs(gdt) < 1e-10) { break; }
        t -= gt / gdt;
    }

    t = clamp(t, t_start, t_end);
    let uvw = o + t * d;
    return PicoVDBVoxelHit(
        true,
        t,
        uvw,
        picovdbTrilinearGradient(uvw, stencil),  // unnormalized
    );
}

fn picovdbVoxelIntersect(
    o:       vec3f,
    d:       vec3f,
    t_far:   f32,
    stencil: PicoVDBStencil,
) -> PicoVDBVoxelHit {
    var result: PicoVDBVoxelHit;
    result.hit = false;

    // --- k-coefficients (Equation 3) ---
    let k0 = stencil.v000;
    let k1 = stencil.v100 - stencil.v000;
    let k2 = stencil.v010 - stencil.v000;
    let a  = stencil.v101 - stencil.v001;
    let k3 = stencil.v110 - stencil.v010 - k1;
    let k4 = k0 - stencil.v001;
    let k5 = k1 - a;
    let k6 = k2 - (stencil.v011 - stencil.v001);
    let k7 = k3 - (stencil.v111 - stencil.v011 - a);

    // --- m-intermediates (Equation 7) ---
    let m0 = o.x * o.y;
    let m1 = d.x * d.y;
    let m2 = o.x * d.y + o.y * d.x;
    let m3 = k5 * o.z - k1;
    let m4 = k6 * o.z - k2;
    let m5 = k7 * o.z - k3;

    // --- Cubic coefficients c3*t^3 + c2*t^2 + c1*t + c0 = 0 (Equation 6) ---
    // Packed as vec4f(c0, c1, c2, c3).
    // c.x == trilinear value at ray origin (t=0), proven algebraically.
    let c = vec4f(
        (k4 * o.z - k0) + o.x * m3 + o.y * m4 + m0 * m5,
        d.x * m3 + d.y * m4 + m2 * m5 + d.z * (k4 + k5 * o.x + k6 * o.y + k7 * m0),
        m1 * m5 + d.z * (k5 * d.x + k6 * d.y + k7 * m2),
        k7 * m1 * d.z,
    );

    // --- Solid voxel test (Section 2) ---
    // NOTE: c.x = -f(o) due to Equation 2's sign convention:
    //   f = z*(k4+...) - (k0+...), so c0 = -k0 - k1*ox - ... + oz*(k4+...)
    // which equals -f(ox,oy,oz). Therefore c.x > 0 means f(o) < 0 (inside).
    if (c.x > 0.0) {
        return PicoVDBVoxelHit(
            true, 0.0, o,
            picovdbTrilinearGradient(o, stencil),
        );
    }

    // --- Derivative roots for Marmitt interval splitting ---
    // g'(t) = 3*c3*t^2 + 2*c2*t + c1. Roots split [0, t_far] into
    // monotonic sub-intervals. Solved inline, no function call overhead.
    let qA = 3.0 * c.w;
    let qB = 2.0 * c.z;
    let qC = c.y;

    // Default: roots outside range (effectively ignored in interval checks)
    var r0 = -1.0;
    var r1 = -1.0;

    if (abs(qA) > 1e-8) {
        let disc = qB * qB - 4.0 * qA * qC;
        if (disc > 0.0) {
            // qB and the root have the same sign here, so they never cancel. In
            // a cell where qA is only rounding that would leave a root of noise.
            let q = -0.5 * (qB + select(-1.0, 1.0, qB >= 0.0) * sqrt(disc));
            let ra = q / qA;
            let rb = qC / q;
            r0 = min(ra, rb);
            r1 = max(ra, rb);
        }
    } else if (abs(qB) > 1e-8) {
        r0 = -qC / qB;
    }

    // --- Unrolled interval checking ---
    // Up to 3 intervals: [0, r0], [r0, r1], [last_boundary, t_far]
    // Walk front-to-back, return at first sign change.
    var t_start = 0.0;
    var g_start = c.x;

    // Interval 1: [0, r0]
    if (r0 > 0.0 && r0 < t_far) {
        let g_r0 = ((c.w * r0 + c.z) * r0 + c.y) * r0 + c.x;
        if ((g_start <= 0.0) != (g_r0 <= 0.0)) {
            return picovdbSolveNewton(c, t_start, r0, g_start, g_r0, o, d, stencil);
        }
        t_start = r0;
        g_start = g_r0;
    }

    // Interval 2: [r0, r1]
    if (r1 > t_start && r1 < t_far) {
        let g_r1 = ((c.w * r1 + c.z) * r1 + c.y) * r1 + c.x;
        if ((g_start <= 0.0) != (g_r1 <= 0.0)) {
            return picovdbSolveNewton(c, t_start, r1, g_start, g_r1, o, d, stencil);
        }
        t_start = r1;
        g_start = g_r1;
    }

    // Interval 3: [last_boundary, t_far]
    let g_far = ((c.w * t_far + c.z) * t_far + c.y) * t_far + c.x;
    if ((g_start <= 0.0) != (g_far <= 0.0)) {
        return picovdbSolveNewton(c, t_start, t_far, g_start, g_far, o, d, stencil);
    }

    return result;
}
