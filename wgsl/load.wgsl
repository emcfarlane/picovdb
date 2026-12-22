// Loads a grid of a picovdb file into the op layer. The host orders the
// leaves by key. gather_leaves copies the leaf nodes in that order.
// convert_values turns the values into f32 and scales them to the op layer's
// half width. They stay in file order, after the two background values, and
// so do the colors that the host copies.

struct LoadParams {
    leaf_count: u32,
    value_count: u32,
    format: u32, // the format enum of laze/gpu.json
    value_start: u32, // index of the grid's first value in the file
    word_start: u32, // index of the first value in values
    value_min: f32,
    value_scale: f32,
}

@group(0) @binding(0) var<uniform> params: LoadParams;
@group(0) @binding(1) var<storage, read> order: array<u32>; // output slot -> file leaf
@group(0) @binding(2) var<storage, read> leaves: array<u32>;
@group(0) @binding(3) var<storage, read> values: array<u32>;
@group(0) @binding(4) var<storage, read_write> out_leaves: array<u32>;
@group(0) @binding(5) var<storage, read_write> out_values: array<u32>; // f32 bits

@compute @workgroup_size(256)
fn gather_leaves(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let j = globalIndex(wid, lid);
    if (j >= params.leaf_count) {
        return;
    }
    let src = order[j] * LEAF_U32;
    let dst = j * LEAF_U32;
    out_leaves[dst] = leaves[src];
    out_leaves[dst + 2u] = 2u + leaves[src + 2u] - params.value_start;
    for (var k = 4u; k < LEAF_U32; k = k + 1u) {
        out_leaves[dst + k] = leaves[src + k];
    }
}

fn stored(i: u32) -> f32 {
    switch (params.format) {
        case 0u: { return f32((values[i >> 2u] >> ((i & 3u) * 8u)) & 0xffu); }
        case 1u: { return f32((values[i >> 1u] >> ((i & 1u) * 16u)) & 0xffffu); }
        case 2u: { return unpack2x16float(values[i >> 1u])[i & 1u]; }
        default: { return bitcast<f32>(values[i]); }
    }
}

@compute @workgroup_size(256)
fn convert_values(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let d = globalIndex(wid, lid);
    if (d >= params.value_count) {
        return;
    }
    let v = stored(params.value_start - params.word_start + d);
    out_values[2u + d] = bitcast<u32>(params.value_min + (v * params.value_scale));
}
