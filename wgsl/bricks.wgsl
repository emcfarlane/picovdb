// Makes the textures of walk_bricks.wgsl from the arrays, region by region.

@group(0) @binding(6) var<storage> jobs: array<vec2u>;
@group(0) @binding(7) var picovdb_leaps: texture_storage_3d<r32uint, write>;
@group(0) @binding(8) var<storage, read_write> samples: array<u32>;

// --- Leaps: a workgroup for each half of a region along x, as there is no room for more entries ---

// How many slots wide the cubes are, as in walk_bricks.wgsl.
const SIZES = array(1u, 2u, 3u, 4u, 6u, 8u, 12u, 16u);

// A word has the 16 slots along z of one x and y.
var<workgroup> full: array<array<atomic<u32>, 16>, 16>; // slots with a surface
var<workgroup> cubes: array<array<u32, 16>, 16>; // slots whose cube has none
var<workgroup> wider: array<array<u32, 16>, 16>;
var<workgroup> entries: array<atomic<u32>, 2048>;

// A row with a bit for each slot whose cube is free and in the region, from cubes
// that are some slots smaller.
fn picovdbWiden(x: u32, y: u32, by: u32, octant: u32) -> u32 {
    var row = 0xFFFFu;
    for (var i = 0u; i < 4u; i++) {
        let way = vec2i(vec2u(i >> 1u, i & 1u) * by) * select(vec2i(-1), vec2i(1), (vec2u(octant) & vec2u(4u, 2u)) != vec2u(0u));
        let at = vec2i(vec2u(x, y)) + way;
        if (any(at < vec2i(0)) || any(at > vec2i(15))) { return 0u; }
        let other = cubes[at.x][at.y];
        row &= other & select((other << by) & 0xFFFFu, other >> by, (octant & 1u) != 0u);
    }
    return row;
}

@compute @workgroup_size(64)
fn leaps(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) local: u32) {
    let job = jobs[(group.y * 65535u) + group.x];
    let index = job.x;
    let first = job.y * 2048u; // slot
    let page = vec3u(index & 127u, (index >> 7u) & 127u, index >> 14u) * 16u;
    let lower = &picovdb_lowers[index];
    let is_loaded = (*lower).leafBase != PICOVDB_INVALID_INDEX;
    for (var slot = local; slot < 4096u && is_loaded; slot += 64u) {
        let word = (*lower).words[slot >> 5u];
        if ((((word.value & word.state) >> (slot & 31u)) & 1u) == 0u) { continue; }
        let leaf = picovdbWordChildIndex(word, (*lower).leafBase, slot & 31u);
        var surface = 0u;
        for (var i = 0u; i < 16u; i++) { surface |= picovdb_leaves[leaf].words[i].value & picovdb_leaves[leaf].words[i].state; }
        if (surface == 0u) { continue; }
        atomicOr(&full[slot >> 8u][(slot >> 4u) & 15u], 1u << (slot & 15u));
        if (slot >> 11u == job.y) { atomicStore(&entries[slot & 2047u], 0x80000000u | leaf); }
    }
    for (var octant = 0u; octant < 8u; octant++) {
        workgroupBarrier();
        for (var row = local; row < 256u; row += 64u) {
            cubes[row >> 4u][row & 15u] = ~atomicLoad(&full[row >> 4u][row & 15u]) & 0xFFFFu;
        }
        for (var size = 1u; size < 8u; size++) {
            workgroupBarrier();
            for (var row = local; row < 256u; row += 64u) {
                let x = row >> 4u;
                let y = row & 15u;
                wider[x][y] = picovdbWiden(x, y, SIZES[size] - SIZES[size - 1u], octant);
            }
            workgroupBarrier();
            for (var row = local; row < 256u; row += 64u) {
                let x = row >> 4u;
                let y = row & 15u;
                let free = wider[x][y];
                cubes[x][y] = free;
                // Each wider cube counts one more.
                for (var bits = select(0u, free, row >> 7u == job.y); bits != 0u; bits &= bits - 1u) {
                    atomicAdd(&entries[((row & 127u) << 4u) | countTrailingZeros(bits)], 1u << (octant * 3u));
                }
            }
        }
    }
    workgroupBarrier();
    for (var slot = first + local; slot < first + 2048u; slot += 64u) {
        let entry = select(0x7FFFFFFFu, atomicLoad(&entries[slot & 2047u]), is_loaded);
        textureStore(picovdb_leaps, page + vec3u(slot >> 8u, (slot >> 4u) & 15u, slot & 15u), vec4u(entry));
    }
}

// --- Bricks: a workgroup for each 4 leaves, whose rows of samples fill whole words ---

// Words from a row of texels to the next, and from a row of bricks.
const ROW = 320u;
const ROWS = ROW * 81u;

fn picovdbLeafOrigin(leaf: u32) -> vec3i {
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

fn picovdbLeafGrid(leaf: u32) -> u32 {
    let upper = picovdb_lowers[picovdb_leaves[leaf].lower].upper;
    var grid = 0u;
    while (grid + 1u < arrayLength(&picovdb_grids) && upper - picovdb_grids[grid].upperStart >= picovdb_grids[grid].upperCount) { grid++; }
    return grid;
}

@compute @workgroup_size(81)
fn bricks(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) local: u32) {
    let job = jobs[(group.y * 65535u) + group.x];
    let y = local % 9u;
    let z = local / 9u;
    var words: array<u32, 9>;
    for (var i = 0u; i < 4u; i++) {
        let leaf = job.x + i;
        if (leaf >= arrayLength(&picovdb_leaves)) { break; }
        let grid = picovdbLeafGrid(leaf);
        let origin = picovdbLeafOrigin(leaf);
        let inside = picovdb_grids[grid].inside;
        let range = picovdb_grids[grid].outside - inside;
        var acc: PicoVDBReadAccessor;
        picovdbReadAccessorInit(&acc, grid);
        _ = picovdbReadAccessorGetLevelIndex(&acc, origin);
        for (var x = 0u; x < 9u; x++) {
            let at = vec3i(vec3u(x, y, z));
            var value = picovdbGetValue(grid, picovdbReadAccessorPeek(&acc, origin + at));
            if (value == PICOVDB_UNKNOWN) {
                // Past the last voxel of a region whose neighbour isn't loaded: on as before.
                let near = min(at, vec3i(7));
                value = (2.0 * picovdbGetValue(grid, picovdbReadAccessorPeek(&acc, origin + near)))
                    - picovdbGetValue(grid, picovdbReadAccessorPeek(&acc, origin + near - (at - near)));
            }
            let byte = (i * 9u) + x;
            words[byte >> 2u] |= u32(round(clamp((value - inside) / range, 0.0, 1.0) * 255.0)) << ((byte & 3u) * 8u);
        }
    }
    let start = (job.y * ROWS) + (((z * 9u) + y) * ROW) + (((job.x & 127u) >> 2u) * 9u);
    for (var i = 0u; i < 9u; i++) { samples[start + i] = words[i]; }
}
