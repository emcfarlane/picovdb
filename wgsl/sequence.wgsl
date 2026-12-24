// Unpacks a frame of a sequence into a 3D texture. PicoVDBSequence in ts/sequence.ts runs it.

struct Frame {
    origin: vec3i, // the voxel of the first texel
    grids: vec4u, // of red, green, blue and alpha, or none
}
@group(0) @binding(9) var<storage> frame: Frame;
@group(0) @binding(10) var texels: texture_storage_3d<rgba16float, write>;

// A workgroup for each 8³ texels, which are one leaf of each grid or one constant slot. Each
// invocation does a row along z, so it looks for the leaf only once.
@compute @workgroup_size(8, 8)
fn unpackFrame(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_id) local: vec3u) {
    let index = (group.y * 65535u) + group.x;
    let slots = textureDimensions(texels) / 8u;
    let slot = vec3u(index % slots.x, (index / slots.x) % slots.y, index / (slots.x * slots.y));
    if (slot.z >= slots.z) { return; } // the last row has more workgroups than slots
    let first = slot * 8u + vec3u(local.xy, 0u);
    var row: array<vec4f, 8>;
    for (var channel = 0u; channel < 4u; channel++) {
        let grid = frame.grids[channel];
        if (grid == PICOVDB_INVALID_INDEX) { continue; }
        var voxels: PicoVDBReadAccessor;
        picovdbReadAccessorInit(&voxels, grid);
        for (var z = 0u; z < 8u; z++) {
            let voxel = frame.origin + vec3i(first + vec3u(0u, 0u, z));
            row[z][channel] = picovdbGetValue(grid, picovdbReadAccessorGetLevelIndex(&voxels, voxel).index);
        }
    }
    for (var z = 0u; z < 8u; z++) { textureStore(texels, first + vec3u(0u, 0u, z), row[z]); }
}
