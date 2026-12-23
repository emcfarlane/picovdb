// The distances of a grid that is turned, scaled and moved, as Placed in
// src/solid.zig has them. Goes after picovdb.wgsl and fill.wgsl. Runs place, and
// then widen for the part of the band that is past the one of the grid.

// If there are passes, a distance that is right has a 1 in its last bit, and the
// others have a 0 there. A pass reads from one of them and writes to the other.
@group(0) @binding(8) var<storage, read_write> distances: array<f32>;
@group(0) @binding(9) var<storage, read_write> widened: array<f32>;

fn asKnown(distance: f32, isKnown: bool) -> f32 {
    return bitcast<f32>((bitcast<u32>(distance) & ~1u) | u32(isKnown));
}

@compute @workgroup_size(256)
fn place(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) id: u32) {
    let l = leafOf(wid);
    if (l >= batch.leafCount) { return; }
    var acc: PicoVDBReadAccessor;
    picovdbReadAccessorInit(&acc, batch.grid);
    for (var n = id * 2u; n < id * 2u + 2u; n++) {
        let at = vec3f(localOf(n));
        let point = leaves[l].part + at.x * batch.stepX + at.y * batch.stepY + at.z * batch.stepZ;
        let below = floor(point);
        let distance = valueBetween(&acc, leaves[l].cell + vec3i(below), point - below);
        // Past what is known it is only right about the side.
        let isKnown = abs(distance) < batch.known;
        let own = select(select(batch.limit, -batch.limit, distance < 0.0), clamp(distance * batch.scale, -batch.limit, batch.limit), isKnown);
        distances[l * 512u + n] = select(asKnown(own, isKnown), own, batch.passCount == 0u);
    }
}

fn valueOf(acc: ptr<function, PicoVDBReadAccessor>, ijk: vec3i) -> f32 {
    return picovdbGetValue(batch.grid, picovdbReadAccessorGetLevelIndex(acc, ijk).index);
}

// The value at a point between voxels, from the 4^3 around it by a cubic spline
// through them, as in window.zig.
fn valueBetween(acc: ptr<function, PicoVDBReadAccessor>, cell: vec3i, part: vec3f) -> f32 {
    // Between voxels at the end of the band it is at the end too.
    var corners: array<f32, 8>;
    var low = batch.band;
    var high = -batch.band;
    for (var i = 0u; i < 8u; i++) {
        let value = valueOf(acc, cell + vec3i(vec3u(i >> 2u, (i >> 1u) & 1u, i & 1u)));
        corners[i] = value;
        low = min(low, value);
        high = max(high, value);
    }
    if (low >= batch.band) { return batch.band; }
    if (high <= -batch.band) { return -batch.band; }
    // How much each of four values along an axis counts, for all axes.
    var weights = array<vec3f, 4>(
        ((-0.5 * part + 1.0) * part - 0.5) * part,
        (1.5 * part - 2.5) * part * part + 1.0,
        ((-1.5 * part + 2.0) * part + 0.5) * part,
        (0.5 * part - 0.5) * part * part,
    );
    var sum = 0.0;
    for (var i = 0u; i < 64u; i++) {
        let at = vec3u(i >> 4u, (i >> 2u) & 3u, i & 3u);
        let near = at - 1u; // those that aren't corners wrap around
        var value: f32;
        if (all(near < vec3u(2u))) {
            value = corners[(near.x << 2u) | (near.y << 1u) | near.z];
        } else {
            value = valueOf(acc, cell + vec3i(at) - 1);
        }
        sum += weights[at.x].x * weights[at.y].y * weights[at.z].z * value;
    }
    return clamp(sum, -batch.band, batch.band);
}

fn distanceAt(l: u32, at: vec3i) -> f32 {
    let voxel = voxelAt(l, at);
    if (voxel >= FILL_INSIDE) { return batch.limit; }
    return abs(distances[voxel]);
}

// The distance of a voxel from those of its neighbors: the one that makes the slope
// of the field 1, as Outward in band.zig has it. Each pass goes one voxel further
// from those that are right.
@compute @workgroup_size(256)
fn widen(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) id: u32) {
    let l = leafOf(wid);
    if (l >= batch.leafCount) { return; }
    for (var n = id * 2u; n < id * 2u + 2u; n++) {
        let voxel = l * 512u + n;
        widened[voxel] = widenedAt(l, localOf(n), distances[voxel]);
    }
}

fn widenedAt(l: u32, at: vec3i, value: f32) -> f32 {
    if ((bitcast<u32>(value) & 1u) == 1u) { return value; }
    let low = vec3f(distanceAt(l, at - vec3i(1, 0, 0)), distanceAt(l, at - vec3i(0, 1, 0)), distanceAt(l, at - vec3i(0, 0, 1)));
    let high = vec3f(distanceAt(l, at + vec3i(1, 0, 0)), distanceAt(l, at + vec3i(0, 1, 0)), distanceAt(l, at + vec3i(0, 0, 1)));
    let near = min(low, high);
    let a = min(min(near.x, near.y), near.z);
    if (a >= batch.limit) { return value; } // no neighbor has a distance yet
    let c = max(max(near.x, near.y), near.z);
    let b = max(min(near.x, near.y), min(max(near.x, near.y), near.z));
    var distance = a + 1.0;
    if (distance > b) { distance = (a + b + sqrt(2.0 - (a - b) * (a - b))) / 2.0; }
    if (distance > c) {
        let sum = a + b + c;
        distance = (sum + sqrt(sum * sum - 3.0 * (a * a + b * b + c * c - 1.0))) / 3.0;
    }
    distance = min(distance, batch.limit);
    return asKnown(select(distance, -distance, value < 0.0), false);
}
