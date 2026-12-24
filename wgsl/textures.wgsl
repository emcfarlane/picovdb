// Makes the textures that picovdbWalk goes through, region by region. PicoVDBTextures in
// ts/gpu/textures.ts runs the two entry points. wgsl/picovdb.wgsl says what a texel means.

@group(0) @binding(9) var<storage> jobs: array<vec4u>;
@group(0) @binding(10) var leaps: texture_storage_3d<r32uint, write>;
@group(0) @binding(11) var<storage, read_write> samples: array<u32>;

// --- Leaps: a workgroup for each half of a region along x, as workgroup memory has no room for all entries ---

// How many slots a leap can cross, as in picovdbWalk.
const LEAP_SIZES = array(1u, 2u, 3u, 4u, 6u, 8u, 12u, 16u);

// A ray can leap over a cube of slots without a surface. The ray's own slot is at one
// corner of it, and which one depends on the octant of its direction. For each octant,
// the cubes start one slot wide and get wider size by size. In the first three arrays,
// a word is a row: a bit for each of the 16 slots along z at one x and y.
var<workgroup> full: array<array<atomic<u32>, 16>, 16>; // slots with a surface
var<workgroup> free: array<array<u32, 16>, 16>; // slots whose cube has none
var<workgroup> wider: array<array<u32, 16>, 16>; // the same for the next size
var<workgroup> entries: array<atomic<u32>, 2048>; // the texels of this half

// The row of slots whose cube is still free, and inside the region, when it gets wider by
// some slots. The smaller cubes at the 8 corners of the wider one cover all of it.
fn widenCubes(x: u32, y: u32, by: u32, octant: u32) -> u32 {
    var row = 0xFFFFu;
    for (var i = 0u; i < 4u; i++) {
        let way = vec2i(vec2u(i >> 1u, i & 1u) * by) * select(vec2i(-1), vec2i(1), (vec2u(octant) & vec2u(4u, 2u)) != vec2u(0u));
        let at = vec2i(vec2u(x, y)) + way;
        if (any(at < vec2i(0)) || any(at > vec2i(15))) { return 0u; }
        let other = free[at.x][at.y];
        row &= other & select((other << by) & 0xFFFFu, other >> by, (octant & 1u) != 0u);
    }
    return row;
}

@compute @workgroup_size(64)
fn makeLeaps(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) local: u32) {
    // The lower node, its page, what to add to the index of a leaf for that of its brick, and the half.
    let job = jobs[(group.y * 65535u) + group.x];
    let first = job.w * 2048u; // slot
    let lower = &picovdb_lowers[job.x];
    for (var slot = local; slot < 4096u; slot += 64u) {
        let word = (*lower).words[slot >> 5u];
        if ((((word.value & word.state) >> (slot & 31u)) & 1u) == 0u) { continue; }
        let leaf = picovdbWordChildIndex(word, (*lower).leafBase, slot & 31u);
        var surface = 0u;
        for (var i = 0u; i < 16u; i++) { surface |= picovdb_leaves[leaf].words[i].value & picovdb_leaves[leaf].words[i].state; }
        if (surface == 0u) { continue; }
        atomicOr(&full[slot >> 8u][(slot >> 4u) & 15u], 1u << (slot & 15u));
        if (slot >> 11u == job.w) { atomicStore(&entries[slot & 2047u], PICOVDB_LEAP_LEAF | (leaf + job.z)); }
    }
    for (var octant = 0u; octant < 8u; octant++) {
        workgroupBarrier();
        for (var row = local; row < 256u; row += 64u) {
            free[row >> 4u][row & 15u] = ~atomicLoad(&full[row >> 4u][row & 15u]) & 0xFFFFu;
        }
        for (var size = 1u; size < 8u; size++) {
            workgroupBarrier();
            for (var row = local; row < 256u; row += 64u) {
                let x = row >> 4u;
                let y = row & 15u;
                wider[x][y] = widenCubes(x, y, LEAP_SIZES[size] - LEAP_SIZES[size - 1u], octant);
            }
            workgroupBarrier();
            for (var row = local; row < 256u; row += 64u) {
                let x = row >> 4u;
                let y = row & 15u;
                let still_free = wider[x][y];
                free[x][y] = still_free;
                // Each size that is free adds one to the index of the leap.
                for (var bits = select(0u, still_free, row >> 7u == job.w); bits != 0u; bits &= bits - 1u) {
                    atomicAdd(&entries[((row & 127u) << 4u) | countTrailingZeros(bits)], 1u << (octant * 3u));
                }
            }
        }
    }
    workgroupBarrier();
    for (var slot = first + local; slot < first + 2048u; slot += 64u) {
        textureStore(leaps, picovdbPageTexel(job.y, slot), vec4u(atomicLoad(&entries[slot & 2047u])));
    }
}

// --- Bricks: a workgroup for each 4 leaves, as 4 rows of 9 samples fill 9 whole words ---

// From one row of samples to the next, and from one row of bricks to the next, in words.
// They are BYTES_PER_ROW and BRICK_ROW_BYTES in ts/gpu/textures.ts.
const ROW_WORDS = 320u;
const BRICK_ROW_WORDS = ROW_WORDS * 81u;

// The first voxel of a leaf.
fn leafOrigin(leaf: u32) -> vec3i {
    let lower = picovdb_leaves[leaf].lower;
    let upper = picovdb_lowers[lower].upper;
    let key = picovdb_roots[upper].key;
    let place = vec3u(key.y >> 10u, (key.x >> 21u) | (key.y << 11u), key.x & 0x1FFFFFu);
    let region = picovdb_lowers[lower].slot;
    let slot = picovdb_leaves[leaf].slot;
    return vec3i((place << vec3u(12u))
        + (vec3u(region >> 10u, (region >> 5u) & 31u, region & 31u) << vec3u(7u))
        + (vec3u(slot >> 8u, (slot >> 4u) & 15u, slot & 15u) << vec3u(3u)));
}

@compute @workgroup_size(81)
fn makeBricks(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) local: u32) {
    // The first of the 4 leaves, the row of bricks and the place in it for their samples, and the grid.
    let job = jobs[(group.y * 65535u) + group.x];
    let y = local % 9u;
    let z = local / 9u;
    let grid = job.w;
    let inside = picovdb_grids[grid].inside;
    let range = picovdb_grids[grid].outside - inside;
    var words: array<u32, 9>;
    for (var i = 0u; i < 4u; i++) {
        let leaf = job.x + i;
        // Leaves that aren't to be made get samples too, which aren't copied. An index before
        // the first leaf wraps around, so it is past the end as well.
        if (leaf >= arrayLength(&picovdb_leaves)) { continue; }
        let origin = leafOrigin(leaf);
        var acc: PicoVDBReadAccessor;
        picovdbReadAccessorInit(&acc, grid);
        _ = picovdbReadAccessorGetLevelIndex(&acc, origin);
        for (var x = 0u; x < 9u; x++) {
            let at = vec3i(vec3u(x, y, z));
            var value = picovdbGetValue(grid, picovdbReadAccessorPeek(&acc, origin + at));
            if (value == PICOVDB_UNKNOWN) {
                // The next region isn't loaded. Continue the slope of the last two voxels.
                let near = min(at, vec3i(7));
                value = (2.0 * picovdbGetValue(grid, picovdbReadAccessorPeek(&acc, origin + near)))
                    - picovdbGetValue(grid, picovdbReadAccessorPeek(&acc, origin + near - (at - near)));
            }
            let byte = (i * 9u) + x;
            words[byte >> 2u] |= u32(round(clamp((value - inside) / range, 0.0, 1.0) * 255.0)) << ((byte & 3u) * 8u);
        }
    }
    let start = (job.y * BRICK_ROW_WORDS) + (((z * 9u) + y) * ROW_WORDS) + (job.z * 9u);
    for (var i = 0u; i < 9u; i++) { samples[start + i] = words[i]; }
}
