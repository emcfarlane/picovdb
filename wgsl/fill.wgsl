// What the kernels that fill leaves with distances share. Goes after
// gen/fill.wgsl. src/fill.zig hands the leaves out. Each entry point of a kernel
// runs one workgroup per leaf, in rows of FILL_ROW.

@group(0) @binding(6) var<uniform> batch: PicoVDBFillBatch;
@group(0) @binding(7) var<storage, read> leaves: array<PicoVDBFillLeaf>;

const FILL_ROW = 65535u;
// Leaves that are all on one side.
const FILL_OUTSIDE = 0xfffffffeu;
const FILL_INSIDE = 0xfffffffdu;
// Further than all else, also as a square.
const FILL_FAR = 1e30;

fn leafOf(wid: vec3u) -> u32 {
    return wid.y * FILL_ROW + wid.x;
}

// Where a voxel is in its leaf.
fn localOf(n: u32) -> vec3i {
    return vec3i(vec3u(n >> 6u, (n >> 3u) & 7u, n & 7u));
}

// The number of a voxel among those of the batch, or the side that it is on. It
// counts from a leaf, and is in that or in one next to it.
fn voxelAt(l: u32, at: vec3i) -> u32 {
    let place = vec3u(at + 8);
    let block = place >> vec3u(3u);
    let near = leaves[l].around[(block.x * 3u + block.y) * 3u + block.z];
    let c = place & vec3u(7u);
    return select(near * 512u + ((c.x << 6u) | (c.y << 3u) | c.z), near, near >= FILL_INSIDE);
}

// The way from one voxel of the batch to one of a leaf.
fn wayFrom(voxel: u32, l: u32, at: vec3i) -> vec3f {
    return vec3f(leaves[l].origin + at - leaves[voxel >> 9u].origin - localOf(voxel & 511u));
}
