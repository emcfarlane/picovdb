
// Reads the arrays of a file: values, colors, points, fog, and surfaces along rays.
//
// The read accessor is based on PNanoVDB.h of NanoVDB, and changed for these arrays.
// Copyright Contributors to the OpenVDB Project. SPDX-License-Identifier: Apache-2.0
//
// A shader that includes this file has to declare these, with any group and binding numbers.
// PicoVDBTextures in ts/gpu/textures.ts makes the textures and the sampler. An entry point only has
// to bind what it reads. picovdbFind and picovdbSolve don't read picovdb_leaps. The functions for
// fog read neither picovdb_lowers nor picovdb_leaves.
//
//@group(0) @binding(0) var<storage> picovdb_grids: array<PicoVDBGrid>;
//@group(0) @binding(1) var<storage> picovdb_roots: array<PicoVDBRoot>;
//@group(0) @binding(2) var<storage> picovdb_uppers: array<PicoVDBUpper>;
//@group(0) @binding(3) var<storage> picovdb_lowers: array<PicoVDBLower>;
//@group(0) @binding(4) var<storage> picovdb_leaves: array<PicoVDBLeaf>;
//@group(0) @binding(5) var<storage> picovdb_buffer: array<u32>;
//@group(0) @binding(6) var picovdb_leaps: texture_3d<u32>;
//@group(0) @binding(7) var picovdb_bricks: texture_3d<f32>;
//@group(0) @binding(8) var picovdb_sampler: sampler;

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

// Starts at the first voxel of a leaf, which is then in the key.
fn picovdbReadAccessorInitLeaf(acc: ptr<function, PicoVDBReadAccessor>, grid: u32, leaf: u32) {
    let lower = picovdb_leaves[leaf].lower;
    let upper = picovdb_lowers[lower].upper;
    let key = picovdb_roots[upper].key;
    let root = vec3u(key.y >> 10u, (key.x >> 21u) | (key.y << 11u), key.x & 0x1FFFFFu);
    let region = picovdb_lowers[lower].slot;
    let slot = picovdb_leaves[leaf].slot;
    (*acc).key = vec3i((root << vec3u(12u))
        + (vec3u(region >> 10u, (region >> 5u) & 31u, region & 31u) << vec3u(7u))
        + (vec3u(slot >> 8u, (slot >> 4u) & 15u, slot & 15u) << vec3u(3u)));
    (*acc).grid = grid;
    (*acc).upper = upper;
    (*acc).lower = lower;
    (*acc).leaf = leaf;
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

// The index of the child at a bit of a mask word. The slot must have a child.
fn picovdbWordChildIndex(word: PicoVDBMaskWord, base: u32, bit_index: u32) -> u32 {
    return base + (word.counts >> 16u) + countOneBits(word.value & word.state & ((1u << bit_index) - 1u));
}

// The value index of a constant slot at a bit of a mask word.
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
        // Stored value: value & ~state. Every slot of a region that is not loaded
        // is one, so only this path has to test for it.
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

// Like picovdbReadAccessorGetLevelIndex, but returns only the value index and
// doesn't move the accessor. Use it to read the voxels around the last one.
//
// Keep the single return. Early returns are 10% slower on an Apple GPU.
fn picovdbReadAccessorPeek(acc: ptr<function, PicoVDBReadAccessor>, ijk: vec3i) -> u32 {
    let dirty = picovdbReadAccessorComputeDirty(acc, ijk);
    var leaf = (*acc).leaf;
    var index = 0u;
    if (leaf == PICOVDB_INVALID_INDEX || (dirty & ~0x7Fi) != 0) {
        leaf = PICOVDB_INVALID_INDEX;
        var far = *acc;
        index = picovdbReadAccessorGetLevelIndex(&far, ijk).index;
    } else if ((dirty & ~0x7i) != 0) {
        // Another slot of the same region. The region has a leaf, so it is loaded.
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

// Clips the range of a ray, tmin to tmax, to the part inside of a box. dir_inv is 1 / direction.
// Returns false when nothing is left.
//
// The box of a grid without voxels can be inside out along all axes. No ray hits that, and checking
// one axis is enough. To check all three takes 5% of the time of fog on an Apple GPU.
fn picovdbClipRay(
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
    return *tmin <= *tmax && bbox_min.x <= bbox_max.x;
}

// The stored value at an index, before valueMin and valueScale. It has no branch,
// because a switch on the format takes 10% of a ray's time.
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

// The index of a surface voxel among those of its grid, which is where its color and other data are.
// Read the voxel with picovdbReadAccessorGetLevelIndex first. The index is only valid if that
// returns isSurface.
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
    let first = picovdb_grids[gridIndex].words;
    if (first == PICOVDB_INVALID_INDEX) { return vec4f(0.0); }
    let color = unpack4x8unorm(picovdb_buffer[first + surfaceIndex]);
    return vec4f(picovdbLinearFromSrgb(color.rgb), color.a);
}

// The points of a voxel of a grid of points: the first one, and how many. They are numbered from 0
// all through the grid. Read the voxel with picovdbReadAccessorGetLevelIndex first, which gives the
// index.
fn picovdbGetPoints(acc: ptr<function, PicoVDBReadAccessor>, index: u32) -> vec2u {
    if (index < 2u || index == PICOVDB_INVALID_INDEX) { return vec2u(0u); }
    let leaf = &picovdb_leaves[(*acc).leaf];
    var start = 0u;
    if (index > (*leaf).valueBase) { start = picovdbGetPointsEnd(index - 1u); }
    return vec2u((*leaf).surfaceBase + start, picovdbGetPointsEnd(index) - start);
}

// How many points a leaf has up to the end of a voxel, by the index of its value.
fn picovdbGetPointsEnd(index: u32) -> u32 {
    return extractBits(picovdb_buffer[index >> 1u], (index & 1u) * 16u, 16u);
}

// Where a point is in its voxel, from -0.5 to 0.5. The voxel is around its sample, so the point is
// at ijk + offset.
fn picovdbGetPointOffset(grid: u32, point: u32) -> vec3f {
    let format = picovdb_grids[grid].format;
    let shift = (format + 1u) / 2u; // a position has 1, 2, 2 or 4 words
    let at = picovdb_grids[grid].words + (point << shift);
    // Without a branch, as picovdbGetStored. A position of fewer than three words reads its first
    // word again, never the words after it.
    let words = vec3u(picovdb_buffer[at], picovdb_buffer[at + min(shift, 1u)], picovdb_buffer[at + (shift & 2u)]);
    let wide = vec3f(unpack2x16unorm(words.x), unpack2x16unorm(words.y).x);
    let whole = select(wide, unpack4x8unorm(words.x).xyz, format == PICOVDB_FORMAT_U8) - 0.5;
    let half = vec3f(unpack2x16float(words.x), unpack2x16float(words.y).x);
    return select(select(whole, half, format == PICOVDB_FORMAT_F16), bitcast<vec3f>(words), format == PICOVDB_FORMAT_F32);
}

// Where a point is in the grid, by its number alone. pointsOf in ts/picovdb.ts gives the first leaf of the
// grid, and how many leaves it has. They have to follow each other, as in a file.
fn picovdbGetPointPosition(grid: u32, first_leaf: u32, leaf_count: u32, point: u32) -> vec3f {
    // The last leaf that doesn't start after the point.
    var leaf = first_leaf;
    for (var count = leaf_count; count > 1u;) {
        let half = count / 2u;
        if (picovdb_leaves[leaf + half].surfaceBase <= point) { leaf += half; }
        count -= half;
    }
    // The first voxel in it that ends after the point.
    let n = point - picovdb_leaves[leaf].surfaceBase;
    let last = picovdb_leaves[leaf].words[15];
    let value_base = picovdb_leaves[leaf].valueBase;
    var before = 0u;
    for (var count = (last.counts & 0xFFFFu) + countOneBits(last.value); count > 0u;) {
        let half = count / 2u;
        if (picovdbGetPointsEnd(value_base + before + half) <= n) {
            before += half + 1u;
            count -= half + 1u;
        } else {
            count = half;
        }
    }
    // The voxel with so many active ones before it.
    var word_index = 0u;
    for (var step = 8u; step > 0u; step >>= 1u) {
        if ((picovdb_leaves[leaf].words[word_index + step].counts & 0xFFFFu) <= before) { word_index += step; }
    }
    let word = picovdb_leaves[leaf].words[word_index];
    var bits = word.value;
    for (var i = word.counts & 0xFFFFu; i < before; i++) { bits &= bits - 1u; }
    let slot = (word_index << 5u) + firstTrailingBit(bits);
    var acc: PicoVDBReadAccessor;
    picovdbReadAccessorInitLeaf(&acc, grid, leaf);
    return vec3f(acc.key + vec3i(vec3u(slot >> 6u, (slot >> 3u) & 7u, slot & 7u))) + picovdbGetPointOffset(grid, point);
}

// The paint at a point on the surface, such as a ray's hit: a blend of the
// surface voxels around it, by how near their centers are.
fn picovdbSampleColor(acc: ptr<function, PicoVDBReadAccessor>, pos: vec3f) -> vec4f {
    if (picovdb_grids[(*acc).grid].words == PICOVDB_INVALID_INDEX) { return vec4f(0.0); }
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
    // distance. They pick the level. A shadow ray has the width of the pixel at the
    // surface and no spread, so that it starts in the level that was hit.
    width: f32,
    spread: f32,
}

// Where a ray meets a surface.
struct PicoVDBHit {
    hit: bool,
    distance: f32, // along the ray
    normal: vec3f, // not normalized, see picovdbHitNormal
    level: PicoVDBLevel, // the level that was hit
    steps: u32, // that it took, to show the cost
    voxel: vec3i, // of that level, whose cell the surface is in
}

// How far along a ray to read a level that suits its pixel at t: up to where the
// pixel has room for the next one.
fn picovdbGetLevelEnd(level: PicoVDBLevel, ray: PicoVDBRay, t: f32) -> f32 {
    if (ray.spread <= 0.0 || picovdb_grids[level.grid].coarser == PICOVDB_INVALID_INDEX) { return ray.tmax; }
    return min(ray.tmax, max(t, ((level.scale * 2.0) - ray.width) / ray.spread));
}

// Rays look for surfaces and fog in two textures, which the GPU makes from the lower nodes and
// leaves. A region is a lower node: 128^3 voxels, in 16^3 slots of 8^3 voxels.
//
// picovdb_leaps has a page for each loaded region, with a texel for each of its 16^3 slots:
//
// - Bit 31 is set: the slot has a leaf with a surface, or any leaf of a density grid. In a
//   distance grid, the other bits are the index of its brick. In a density grid, bits 0 to 21 are
//   the index, and bits 22 to 30 the density that a sample of 1 stands for, see
//   picovdbBrickMaxDensity.
// - Bit 30 is set and bit 31 isn't: fog with the same density all over. The bits below are
//   the density as an f32, shifted right by 2.
// - Neither is set: no surface and no fog. A ray can leap over a cube of such slots, with its
//   own slot at a corner. Each of the 8 octants of directions has 3 bits for the width of its
//   cube in slots: an index into 1, 2, 3, 4, 6, 8, 12 and 16. No leap goes past the side of the
//   region, so a page depends on no other region.
//
// The first pages are a directory: a texel for each lower node with the page of its leaps, or 0 if
// the region isn't loaded.
//
// picovdb_bricks has room for a brick for each leaf, with the same index. A brick is 9^3 samples:
// the 8^3 voxels of the leaf, and the next ones along each axis, so that the texture filter can
// blend the 8 corners of every cell. In a distance grid, only leaves with a surface need a brick,
// and samples go from 0 at the inside value of the grid to 1 at the outside value. In a density
// grid, 0 is no fog, and each brick has its own density for 1. So 8 bits are enough for thin fog.

const PICOVDB_LEAP_LEAF = 0x80000000u; // bit 31 of a leap: the slot has a brick
const PICOVDB_LEAP_CONSTANT = 0x40000000u; // bit 30: fog with the same density all over
const PICOVDB_FOG_BRICK_MASK = 0x3FFFFFu; // bits 0 to 21: the index of a brick of fog

// A safety limit, in case rounding stops a ray from moving on.
const PICOVDB_WALK_STEPS = 1 << 20;
// The shortest step in a brick, in voxels. A ray can miss a part that is thinner.
const PICOVDB_BRICK_STEP = 1.0 / 16.0;
// The shortest first step of a ray. A ray that leaves a surface starts on it, and would
// find it again after a shorter step.
const PICOVDB_BRICK_FIRST_STEP = 0.25;
// The most samples of a ray in one brick. The shortest steps across it take fewer.
const PICOVDB_BRICK_MAX_SAMPLES = 256;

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

// Where a page or a brick is in its texture, counted in pages or bricks. Both textures
// have 128 in a row, and 128 rows in a slice.
fn picovdbAtlasCoord(index: u32) -> vec3u {
    return vec3u(index & 127u, (index >> 7u) & 127u, index >> 14u);
}

// The texel of a slot in a page of leaps, or of a lower node in a page of the directory.
fn picovdbPageTexel(page: u32, slot: u32) -> vec3u {
    return (picovdbAtlasCoord(page) * 16u) + vec3u(slot >> 8u, (slot >> 4u) & 15u, slot & 15u);
}

// The density that a sample of 1 stands for in a brick of fog. entry is the texel of its slot in
// picovdb_leaps. Bits 22 to 30 are the exponent of an f32 and the first bit of its fraction, so the
// density is 0, or a power of 2 times 1 or 1.5.
fn picovdbBrickMaxDensity(entry: u32) -> f32 {
    return bitcast<f32>(entry & 0x7FC00000u);
}

// Where the 3 bits for a ray start in the texel of an empty slot: at 3 times its octant. is_forward
// says which coordinates of the ray grow: x adds 4 to the octant, y 2 and z 1.
fn picovdbOctantShift(is_forward: vec3<bool>) -> u32 {
    return dot(select(vec3u(0u), vec3u(12u, 6u, 3u), is_forward), vec3u(1u));
}

// The width of the cube that a ray can leap over from an empty slot, 8 to 128 voxels. entry is the
// texel of the slot, and octant_shift comes from picovdbOctantShift.
fn picovdbLeapSize(entry: u32, octant_shift: u32) -> i32 {
    // Each hex digit is the size of a leap in slots, less one.
    return 8 * (1 + i32((0xFB753210u >> (((entry >> octant_shift) & 7u) * 4u)) & 15u));
}

// The value of a slot without a lower node, in an upper node. ijk is any voxel in the slot.
fn picovdbUpperTile(upper: u32, ijk: vec3i, grid: u32) -> f32 {
    let n = picovdbUpperCoordToOffset(ijk);
    let word = picovdb_uppers[upper].words[n >> 5u];
    let bit = 1u << (n & 31u);
    let index = select(u32((word.state & bit) != 0u), picovdbWordTileIndex(word, picovdb_uppers[upper].tileBase, n & 31u), (word.value & bit) != 0u);
    return picovdbGetValue(grid, index);
}

// Moves the accessor to the lower node of a voxel that is in another region than the
// last one. picovdbReadAccessorGetLevelIndex does that too, but it also looks up the
// leaf, which makes rays up to 10% slower on an Apple GPU.
fn picovdbReadAccessorFindLower(acc: ptr<function, PicoVDBReadAccessor>, ijk: vec3i) {
    if ((picovdbReadAccessorComputeDirty(acc, ijk) & ~0xFFFi) != 0) {
        (*acc).upper = picovdbReadAccessorFindUpperIndex(ijk, (*acc).grid);
    }
    (*acc).key = ijk;
    (*acc).lower = PICOVDB_INVALID_INDEX;
    (*acc).leaf = PICOVDB_INVALID_INDEX;
    if ((*acc).upper != PICOVDB_INVALID_INDEX) {
        let n = picovdbUpperCoordToOffset(ijk);
        let upper = &picovdb_uppers[(*acc).upper];
        let word = (*upper).words[n >> 5u];
        if (((word.value & word.state) & (1u << (n & 31u))) != 0u) {
            (*acc).lower = picovdbWordChildIndex(word, (*upper).lowerBase, n & 31u);
        }
    }
}

// The center of the first sample of a brick, in texels.
fn picovdbBrickCorner(brick: u32) -> vec3f {
    return (vec3f(picovdbAtlasCoord(brick)) * 9.0) + 0.5;
}

// What picovdbFind needs to read bricks, the same for all leaves on the way of a ray. Get it
// once: if it is worked out again for each leaf, rays are 7% slower on an Apple GPU.
struct PicoVDBBrickScale {
    inside: f32, // the value of a sample at 0
    range: f32, // from there to the value at 1
    per_voxel: f32, // how far the distance along the ray goes in a voxel
    texel: vec3f, // the size of one, as a share of the texture
}

fn picovdbGetBrickScale(grid: u32, direction: vec3f) -> PicoVDBBrickScale {
    let inside = picovdb_grids[grid].inside;
    return PicoVDBBrickScale(inside, picovdb_grids[grid].outside - inside, 1.0 / length(direction), 1.0 / vec3f(textureDimensions(picovdb_bricks)));
}

// Where a ray meets the surface in one leaf.
struct PicoVDBFound {
    hit: bool,
    distance: f32, // along the ray, as the samples have it. picovdbSolve gives the exact one
    side: f32, // of the surface that the ray started on, for the next leaf
}

// Steps a ray through the brick of one leaf, up to the surface. picovdbWalk calls it for each
// leaf on its way. With ray tracing hardware, an intersection shader calls it for the leaf of
// its box, and then the app calls picovdbSolve for the nearest hit only.
//
// brick is the index of the leaf, and first is its first voxel. The ray goes from where it enters
// the box of the leaf to where it leaves it. is_start says that it starts inside of the box. If
// that is on a surface, the ray doesn't find it again.
//
// side is 1 for a ray that started outside of the solid, and -1 for one from inside. With 0, the
// first sample tells. Hardware visits leaves in any order, so give its rays 1.
fn picovdbFind(scale: PicoVDBBrickScale, brick: u32, first: vec3i, ray: PicoVDBRay, is_start: bool, side: f32) -> PicoVDBFound {
    let corner = picovdbBrickCorner(brick);
    // Keep these as they are. One more variable for the first sample makes rays 5% slower on an
    // Apple GPU, and writing to the result in the loop 2%.
    var from_side = select(side, 0.0, is_start); // 0 before the first sample of the ray
    var is_hit = false;
    var t = ray.tmin;
    var last_t = t; // of the last sample
    var last_value = -1.0; // below 0 before the first one
    var shortest = PICOVDB_BRICK_STEP; // for the next step
    for (var k = 0; k < PICOVDB_BRICK_MAX_SAMPLES; k++) {
        let local = clamp(ray.origin + (ray.direction * t) - vec3f(first), vec3f(0.0), vec3f(8.0));
        var value = (textureSampleLevel(picovdb_bricks, picovdb_sampler, (corner + local) * scale.texel, 0.0).r * scale.range) + scale.inside;
        if (from_side == 0.0) {
            // If the ray starts in this leaf, it may start on a surface, so without a side it counts
            // as outside unless it is well inside. A select is slower here on an Apple GPU.
            from_side = select(1.0, -1.0, side < 0.0 || (side == 0.0 && value + (PICOVDB_BRICK_FIRST_STEP * f32(is_start)) < 0.0));
            value = from_side * max(from_side * value, 0.01);
            shortest = PICOVDB_BRICK_FIRST_STEP;
        }
        value *= from_side;
        if (value <= 0.0) {
            is_hit = true;
            if (last_value > 0.0) { t = mix(last_t, t, last_value / (last_value - value)); }
            break;
        }
        if (!(t < ray.tmax)) { break; }
        last_t = t;
        last_value = value;
        t = min(t + (max(value, shortest) * scale.per_voxel), ray.tmax);
        shortest = PICOVDB_BRICK_STEP;
    }
    return PicoVDBFound(is_hit, t, from_side);
}

// Works out the exact hit from the arrays, as samples have only 8 bits. The distance is from
// picovdbFind, and the ray is the whole one, not only its part in the leaf. It has to go through the
// leaf, or miss it only by rounding. The accessor has to be at the leaf, where
// picovdbReadAccessorInitLeaf starts it.
fn picovdbSolve(acc: ptr<function, PicoVDBReadAccessor>, brick: u32, ray: PicoVDBRay, distance: f32) -> PicoVDBHit {
    // Avoids a division by 0. The sides along such an axis are far away.
    let direction = select(ray.direction, vec3f(1e-20), ray.direction == vec3f(0.0));
    let direction_inv = 1.0 / direction;
    let is_forward = direction > vec3f(0.0);
    let first = (*acc).key & vec3i(-8);
    let voxel = clamp(vec3i(floor(ray.origin + (direction * distance))), first, first + 7);
    var result = PicoVDBHit(true, distance, vec3f(0.0), PicoVDBLevel((*acc).grid, 1.0), 0u, voxel);
    // Use the ray's own direction, or one along a flat face ends up inside of it.
    let near = (vec3f(select(voxel + 1, voxel, is_forward)) - ray.origin) * direction_inv;
    let far = (vec3f(select(voxel, voxel + 1, is_forward)) - ray.origin) * direction_inv;
    let start = max(ray.tmin, max(near.x, max(near.y, near.z)));
    let end = min(ray.tmax, min(far.x, min(far.y, far.z)));
    let local = clamp(ray.origin + (ray.direction * start) - vec3f(voxel), vec3f(0.0), vec3f(1.0));
    let stencil = picovdbSampleStencil(acc, voxel);
    let hit = picovdbVoxelIntersect(local, ray.direction, end - start, stencil);
    // Rounding can put a ray along the side of the leaf a little outside of it. Such a ray isn't
    // in the voxel, and start is greater than end.
    if (start <= end && hit.hit && !picovdbStencilIsUnknown(stencil)) {
        result.distance = start + hit.t;
        result.normal = hit.normal;
        return result;
    }
    // The ray just misses the voxel or the exact surface, or some corners are in a region
    // that is not loaded. Use the place that the samples gave, and their slope for the normal.
    let texel = 1.0 / vec3f(textureDimensions(picovdb_bricks));
    let cell = picovdbBrickCorner(brick) + vec3f(voxel - first);
    let fraction = clamp(ray.origin + (direction * distance) - vec3f(voxel), vec3f(0.0), vec3f(1.0));
    for (var axis = 0; axis < 3; axis++) {
        var face = fraction; // on the two sides of the cell along this axis
        face[axis] = 1.0;
        result.normal[axis] = textureSampleLevel(picovdb_bricks, picovdb_sampler, (cell + face) * texel, 0.0).r;
        face[axis] = 0.0;
        result.normal[axis] -= textureSampleLevel(picovdb_bricks, picovdb_sampler, (cell + face) * texel, 0.0).r;
    }
    return result;
}

// Walks a ray through one distance grid, up to a surface or a gap. The ray is in voxels
// of this grid. It leaps from slot to slot with picovdb_leaps, and looks for the surface
// with the samples of picovdb_bricks. The arrays then give the exact place of the hit.
fn picovdbWalk(acc: ptr<function, PicoVDBReadAccessor>, ray: PicoVDBRay) -> PicoVDBWalk {
    let grid = &picovdb_grids[(*acc).grid];
    let origin = ray.origin;
    // Avoids a division by 0. The sides along such an axis are far away.
    let direction = select(ray.direction, vec3f(1e-20), ray.direction == vec3f(0.0));
    let direction_inv = 1.0 / direction;
    let is_forward = direction > vec3f(0.0);
    let octant_shift = picovdbOctantShift(is_forward);
    let scale = picovdbGetBrickScale((*acc).grid, ray.direction);
    var t = ray.tmin;
    var tmax = ray.tmax;
    var walk = PicoVDBWalk(PICOVDB_WALK_MISS, 0u, t, tmax, vec3f(0.0), vec3i(0));
    if (!picovdbClipRay(vec3f((*grid).boundsMin), vec3f((*grid).boundsMax + vec3i(1)), origin, &t, direction_inv, &tmax)) {
        return walk;
    }
    var voxel = clamp(vec3i(floor(origin + (direction * t))), (*grid).boundsMin, (*grid).boundsMax);
    var region = vec3i(0x7FFFFFFF);
    var page = 0u; // of the region, or 0
    var low = vec3i(0); // the first voxel of the empty cube, or of the leaf
    var brick = 0u; // of the leaf
    var side = 0.0; // 1 if the ray starts outside, -1 if inside, 0 before the first sample
    for (var i = 0; i < PICOVDB_WALK_STEPS; i++) {
        walk.steps += 1u;
        if (any((voxel >> vec3u(7u)) != region)) {
            region = voxel >> vec3u(7u);
            picovdbReadAccessorFindLower(acc, voxel);
            page = 0u;
            if ((*acc).lower != PICOVDB_INVALID_INDEX) {
                page = textureLoad(picovdb_leaps, picovdbPageTexel((*acc).lower >> 12u, (*acc).lower & 4095u), 0).r;
            }
        }
        var entry = 0u;
        var size = select(128, 4096, (*acc).upper == PICOVDB_INVALID_INDEX);
        low = voxel & vec3i(-size);
        if (page != 0u) {
            entry = textureLoad(picovdb_leaps, picovdbPageTexel(page, picovdbLowerCoordToOffset(voxel)), 0).r;
            size = select(picovdbLeapSize(entry, octant_shift), 8, entry >= PICOVDB_LEAP_LEAF);
            low = (voxel & vec3i(-8)) - select(vec3i(size - 8), vec3i(0), is_forward);
        }
        let sides = (vec3f(select(low, low + size, is_forward)) - origin) * direction_inv;
        let exit = min(sides.x, min(sides.y, sides.z));
        let end = min(exit, tmax);
        // Skip a gap without a length, or picovdbTrace finds it again and again.
        if (page == 0u && (*acc).lower != PICOVDB_INVALID_INDEX && end > t) {
            walk.result = PICOVDB_WALK_GAP;
            walk.tmin = t;
            walk.tmax = end;
            break;
        }
        if (entry >= PICOVDB_LEAP_LEAF) {
            brick = entry & 0x7FFFFFFFu;
            let found = picovdbFind(scale, brick, low, PicoVDBRay(origin, t, direction, end, ray.width, ray.spread), i == 0, side);
            side = found.side;
            if (found.hit) {
                walk.result = PICOVDB_WALK_HIT;
                t = found.distance;
                break;
            }
        }
        // Not exit >= tmax, so that NaN also ends the walk.
        if (!(exit < tmax)) { break; }

        // Cross the nearest side. The clamp keeps rounding from moving the ray out of
        // the cube along the other two axes.
        t = max(t, exit);
        let along = clamp(vec3i(floor(origin + (direction * t))), low, low + size - 1);
        let is_x = sides.x == exit;
        let is_y = !is_x && sides.y == exit;
        voxel = select(along, select(low - 1, low + size, is_forward), vec3<bool>(is_x, is_y, !is_x && !is_y));
    }
    // A ray that starts just inside of the surface hits at once. In the loop, this check would
    // take a tenth longer.
    if (side < 0.0) {
        let first = vec3i(floor(origin + (direction * ray.tmin)));
        if (picovdbReadAccessorGetLevelIndex(acc, first).isSurface) {
            walk.result = PICOVDB_WALK_HIT;
            t = ray.tmin;
            // The brick of this voxel, as the ray may have come to others.
            low = first & vec3i(-8);
            page = textureLoad(picovdb_leaps, picovdbPageTexel((*acc).lower >> 12u, (*acc).lower & 4095u), 0).r;
            brick = textureLoad(picovdb_leaps, picovdbPageTexel(page, picovdbLowerCoordToOffset(first)), 0).r & 0x7FFFFFFFu;
        }
    }
    if (walk.result != PICOVDB_WALK_HIT) { return walk; }

    _ = picovdbReadAccessorGetLevelIndex(acc, low); // moves the accessor to the leaf
    let hit = picovdbSolve(acc, brick, ray, t);
    walk.tmin = hit.distance;
    walk.normal = hit.normal;
    walk.voxel = hit.voxel;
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
    // Avoids a division by 0. The sides along such an axis are far away.
    let direction_inv = 1.0 / select(ray.direction, vec3f(1e-20), ray.direction == vec3f(0.0));
    if (!picovdbClipRay(bounds_min, bounds_max, ray.origin, &t, direction_inv, &tmax)) {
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
    // Some of the values are in a region that is not loaded. hit.normal does without them.
    if (!is_known) { return hit.normal; }
    // In something thinner than a voxel, the blend can be that of the other side.
    if (count == 8u || dot(blended, ray.direction) >= 0.0) { return single; }
    return mix(blended, single, smoothstep(0.25, 0.5, pixel));
}

// A march through the fog of a grid with the kind PICOVDB_KIND_DENSITY, for shaders that add up
// light along a ray. If only the amount of fog matters, as for a shadow, use picovdbFogDepth.
//
// Each call of picovdbFogNext goes on to the next part of the ray. A part is empty, has the same
// density all over, or crosses a leaf. sample_count is how many samples it needs: none, one, or
// about one for each voxel on the way. This example draws fog of a single color:
//
//   // grid is an index of picovdb_grids. ray is a PicoVDBRay whose direction has length 1, and
//   // ray.tmax is the distance to what is behind the fog.
//   var fog = picovdbFogStart(grid, ray);
//   var light = vec3f(0.0);
//   var passed = 1.0; // how much of the light from behind gets through
//   while (passed > 0.01 && picovdbFogNext(&fog)) {
//       for (var i = 0u; i < fog.sample_count; i++) {
//           let t = fog.start + (f32(i) + 0.5) * fog.step_size; // the middle of the step
//           let through = exp(-picovdbFogDensity(&fog, t) * fog.step_size * extinction);
//           light += passed * (1.0 - through) * color;
//           passed *= through;
//       }
//   }
//   return light + passed * background;
//
// extinction sets how thick the fog is: exp(-extinction) of the light passes a voxel of density 1.
// As in picovdbTrace, the width and spread of the ray pick the level. A coarser level takes fewer
// samples. Where a region isn't loaded, the march reads the next coarser level that is.
//
// Keep both loops. One loop for both takes 1.3 to 1.8 times as long on an Apple GPU: rays run side
// by side, and those that need another part would hold up those that only need a sample.
struct PicoVDBFog {
    // The current part of the ray, for the caller to read. Distances along the ray are in voxels of
    // the full resolution if its direction has length 1.
    start: f32,
    end: f32,
    sample_count: u32, // how many samples to take, 0 if there is no fog
    step_size: f32, // the length that each sample stands for, only valid if there are samples
    steps: u32, // about how many parts the ray has crossed, to show the cost

    // What the march keeps between calls. Callers may read level too: the samples come from it.
    ray: PicoVDBRay,
    grid: u32, // the one at full resolution
    level: PicoVDBLevel,
    level_end: f32, // how far along the ray to read this level
    tmax: f32, // where the ray leaves the bounds of the level, or level_end if that comes first
    acc: PicoVDBReadAccessor, // at the lower node of the region
    page: u32, // of the region in picovdb_leaps, or 0
    next: vec3i, // the first voxel after this part
    max_density: f32, // the density of the whole part, or of a sample of 1 in its brick
    is_brick: bool, // whether the density comes from a brick
    // At a distance t, the place in picovdb_bricks is texture_origin + (texture_direction * t).
    texture_origin: vec3f,
    texture_direction: vec3f,
}

// Starts a march at ray.tmin. There is no fog before fog.end, where the first part starts. Call
// picovdbFogNext to go to that part.
fn picovdbFogStart(grid: u32, ray: PicoVDBRay) -> PicoVDBFog {
    var fog: PicoVDBFog;
    fog.ray = ray;
    // Avoids a division by 0. The sides along such an axis are far away.
    fog.ray.direction = select(ray.direction, vec3f(1e-20), ray.direction == vec3f(0.0));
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

// Goes on at t, in this level, and reads it up to end.
fn picovdbFogEnterLevel(fog: ptr<function, PicoVDBFog>, level: PicoVDBLevel, t: f32, end: f32) {
    let grid = &picovdb_grids[level.grid];
    let origin = (*fog).ray.origin / level.scale;
    let direction = (*fog).ray.direction / level.scale;
    // The cells before the first voxels have fog too.
    let first = (*grid).boundsMin - vec3i(1);
    var tmin = t;
    var tmax = end;
    if (!picovdbClipRay(vec3f(first), vec3f((*grid).boundsMax + vec3i(1)), origin, &tmin, 1 / direction, &tmax)) {
        tmin = t;
        tmax = t;
    }
    var acc: PicoVDBReadAccessor;
    picovdbReadAccessorInit(&acc, level.grid);
    (*fog).acc = acc;
    (*fog).level = level;
    (*fog).level_end = end;
    (*fog).tmax = tmax;
    (*fog).end = tmin;
    (*fog).next = clamp(vec3i(floor(origin + (direction * tmin))), first, (*grid).boundsMax);
}

// Goes on to the next part of the ray, which starts where the last one ended. Returns false at the
// end of the ray, or earlier if the rest of it is outside of the grid.
//
// It also returns true for parts without fog. To loop in here until there is fog would hold up the
// rays next to this one.
fn picovdbFogNext(fog: ptr<function, PicoVDBFog>) -> bool {
    let start = (*fog).end;
    (*fog).start = start;
    (*fog).sample_count = 0u;
    (*fog).max_density = 0.0;
    (*fog).is_brick = false;
    // Written so that a ray which isn't a number ends too.
    if (!(start < (*fog).tmax)) {
        // A little further, so that rounding doesn't leave it in the same cell.
        let t = (*fog).level_end + max(1e-4, (*fog).level_end * 1e-6);
        if (t >= (*fog).ray.tmax) { return false; }
        picovdbFogEnter(fog, t);
        return true;
    }
    (*fog).steps += 1u;
    let voxel = (*fog).next;
    let level = (*fog).level;
    let origin = (*fog).ray.origin / level.scale;
    let direction = (*fog).ray.direction / level.scale;
    let is_forward = direction > vec3f(0.0);
    if (any((voxel >> vec3u(7u)) != ((*fog).acc.key >> vec3u(7u)))) {
        var acc = (*fog).acc;
        picovdbReadAccessorFindLower(&acc, voxel);
        (*fog).acc = acc;
        (*fog).page = 0u;
        if (acc.lower != PICOVDB_INVALID_INDEX) {
            (*fog).page = textureLoad(picovdb_leaps, picovdbPageTexel(acc.lower >> 12u, acc.lower & 4095u), 0).r;
        }
    }
    // The size and the first voxel of the cube that this part crosses, in voxels of the level.
    var size = 8;
    var low = voxel & vec3i(-8);
    if ((*fog).page != 0u) {
        let entry = textureLoad(picovdb_leaps, picovdbPageTexel((*fog).page, picovdbLowerCoordToOffset(voxel)), 0).r;
        if (entry >= PICOVDB_LEAP_LEAF) {
            (*fog).max_density = picovdbBrickMaxDensity(entry);
            (*fog).is_brick = (*fog).max_density > 0.0;
            let texel = 1.0 / vec3f(textureDimensions(picovdb_bricks));
            (*fog).texture_origin = (picovdbBrickCorner(entry & PICOVDB_FOG_BRICK_MASK) + (origin - vec3f(low))) * texel;
            (*fog).texture_direction = direction * texel;
        } else if (entry >= PICOVDB_LEAP_CONSTANT) {
            (*fog).max_density = bitcast<f32>(entry << 2u);
        } else {
            size = picovdbLeapSize(entry, picovdbOctantShift(is_forward));
            low -= select(vec3i(size - 8), vec3i(0), is_forward);
        }
    } else {
        size = select(128, 4096, (*fog).acc.upper == PICOVDB_INVALID_INDEX);
        low = voxel & vec3i(-size);
        if (size == 128 && (*fog).acc.lower == PICOVDB_INVALID_INDEX) { (*fog).max_density = picovdbUpperTile((*fog).acc.upper, voxel, level.grid); }
    }
    let sides = (vec3f(select(low, low + size, is_forward)) - origin) / direction;
    let side = min(sides.x, min(sides.y, sides.z));
    let end = max(start, min(side, (*fog).tmax));
    // Cross the nearest side. The clamp keeps rounding from moving the ray out of the cube along
    // the other two axes.
    let along = clamp(vec3i(floor(origin + (direction * side))), low, low + size - 1);
    let is_x = sides.x == side;
    let is_y = !is_x && sides.y == side;
    (*fog).next = select(along, select(low - 1, low + size, is_forward), vec3<bool>(is_x, is_y, !is_x && !is_y));
    (*fog).end = end;
    if ((*fog).max_density > 0.0 && end > start) {
        // A sample for each voxel of the level. The 0.01 keeps rounding from adding one more.
        let count = select(1.0, max(1.0, ceil(((end - start) * length(direction)) - 0.01)), (*fog).is_brick);
        (*fog).sample_count = u32(count);
        (*fog).step_size = (end - start) / count;
    }
    if ((*fog).page == 0u && (*fog).acc.lower != PICOVDB_INVALID_INDEX && end > start) {
        // The region isn't loaded. Cross it in the next coarser level, then come back to this one.
        let coarser = picovdb_grids[level.grid].coarser;
        if (coarser != PICOVDB_INVALID_INDEX) { picovdbFogEnterLevel(fog, PicoVDBLevel(coarser, level.scale * 2.0), start, end); }
    }
    return true;
}

// The density at a distance t along the ray, which has to be from fog.start to fog.end. In a leaf,
// it is linear between voxels. A slot without a leaf has the same density up to its sides, as
// blending there would cost many lookups. That leaves out 0.007% of the fog in a cloud.
fn picovdbFogDensity(fog: ptr<function, PicoVDBFog>, t: f32) -> f32 {
    if (!(*fog).is_brick) { return (*fog).max_density; }
    return (*fog).max_density * textureSampleLevel(picovdb_bricks, picovdb_sampler, (*fog).texture_origin + ((*fog).texture_direction * t), 0.0).r;
}

// The density along a ray, added up. exp(-depth * extinction) of the light
// passes. It doesn't look further once the sum is over the limit.
fn picovdbFogDepth(grid: u32, ray: PicoVDBRay, limit: f32) -> f32 {
    var fog = picovdbFogStart(grid, ray);
    var depth = 0.0;
    while (depth < limit && picovdbFogNext(&fog)) {
        for (var i = 0u; i < fog.sample_count; i++) {
            depth += picovdbFogDensity(&fog, fog.start + ((f32(i) + 0.5) * fog.step_size)) * fog.step_size;
        }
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
// Read the voxel with the accessor before the call. Otherwise each corner is
// looked up from the root.
//
// Keep the loop. Separate code for each corner is half as fast on an Apple GPU.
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

// The value at any point, linear between the 8 voxels around it. pos is in voxels of the accessor's
// grid. If one of the 8 is in a region that is not loaded, the result means nothing.
fn picovdbSampleTrilinear(
    acc: ptr<function, PicoVDBReadAccessor>,
    pos: vec3f
) -> f32 {
    let ijk = vec3i(floor(pos));
    let uvw = fract(pos);
    _ = picovdbReadAccessorGetLevelIndex(acc, ijk); // moves the accessor to the voxel for picovdbSampleStencil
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

// Where a ray meets the surface in the cell of a voxel. o is where the ray enters the cell,
// from 0 to 1 along each axis, and t_far is how far it goes from there. t counts from o too.
// A ray that enters behind the surface hits at 0.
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
