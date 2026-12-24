// Writes bricks straight to their texture, without the buffer and the copy of makeBricks. It goes
// after wgsl/textures.wgsl, which has the samples. For native apps: naga translates it, and
// Metal can write such a texture.
//
// It is a file of its own since WebGPU can do without r8unorm here. A browser without
// texture_formats_tier1 rejects a whole module that has it. To run it, a device also needs the
// feature texture-formats-tier1.

@group(0) @binding(12) var bricks: texture_storage_3d<r8unorm, write>;

// A workgroup for each leaf. More than 65535 go in rows of this many, as for makeLeaps.
@compute @workgroup_size(81)
fn storeBricks(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) local: u32) {
    // The leaf, its brick, and the grid.
    let index = (group.y * 65535u) + group.x;
    if (index >= arrayLength(&jobs)) { return; }
    let job = jobs[index];
    let y = local % 9u;
    let z = local / 9u;
    var acc: PicoVDBReadAccessor;
    picovdbReadAccessorInitLeaf(&acc, job.z, job.x);
    for (var x = 0u; x < 9u; x++) {
        let at = vec3u(x, y, z);
        textureStore(bricks, (picovdbAtlasCoord(job.y) * 9u) + at, vec4f(f32(brickSample(&acc, vec3i(at))) / 255.0));
    }
}
