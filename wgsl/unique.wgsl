// The distinct keys of a sorted array, in order. Run mark, scan flags on
// the host, then run compact. flags has one extra entry for the scan
// total.

@group(0) @binding(0) var<storage, read> keys: array<u32>;
@group(0) @binding(1) var<storage, read_write> flags: array<u32>;
@group(0) @binding(2) var<storage, read_write> out_keys: array<u32>;

fn isFirst(i: u32) -> bool {
    return i == 0u || keys[i] != keys[i - 1u];
}

@compute @workgroup_size(256)
fn mark(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = globalIndex(wid, lid);
    let count = arrayLength(&flags) - 1u;
    if (i > count) {
        return;
    }
    flags[i] = select(0u, 1u, i < count && isFirst(i));
}

// flags now holds the output positions.
@compute @workgroup_size(256)
fn compact(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = globalIndex(wid, lid);
    if (i < arrayLength(&flags) - 1u && isFirst(i)) {
        out_keys[flags[i]] = keys[i];
    }
}
