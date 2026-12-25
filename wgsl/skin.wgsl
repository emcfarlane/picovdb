// Moves the points of a cage with bones. PicoVDBSkin in ts/gpu/skin.ts runs it.

struct Cage {
    first: vec3i, // the first point at rest, in voxels
    step: i32, // from one point to the next
    size: vec3u, // in points
    start: u32, // the first workgroup of this run
}

struct Vertex {
    place: vec3f, // at rest, in voxels
    joints: u32, // 4 bones, 8 bits each
    weights: vec4f,
}

// How much a point follows 4 bones.
struct Follow {
    joints: u32, // 8 bits each
    weights: array<u32, 2>, // 16 bits each
}

@group(0) @binding(0) var<uniform> cage: Cage;
@group(0) @binding(1) var<storage> vertices: array<Vertex>;
@group(0) @binding(2) var<storage, read_write> bound: array<Follow>;
@group(0) @binding(3) var<storage> follows: array<Follow>;
@group(0) @binding(4) var<storage> bones: array<mat4x4f>;
@group(0) @binding(5) var points: texture_storage_3d<rgba32float, write>;

// The place of a point in the list of all points.
fn index_of(group: vec3u, local: u32) -> u32 {
    return ((cage.start + group.x + (group.y * 65535u)) * 64u) + local;
}

fn point_of(index: u32) -> vec3u {
    return vec3u(index, index / cage.size.x, index / (cage.size.x * cage.size.y)) % vec3u(cage.size.xy, 0xFFFFFFFFu);
}

fn place_of(point: vec3u) -> vec3f {
    return vec3f(cage.first + (vec3i(point) * cage.step));
}

// A point follows the same bones as the vertices around it. Each counts by its distance to the
// power of -4: the nearest ones by far the most, and the weights are smooth from point to point.
@compute @workgroup_size(64)
fn bind(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) local: u32) {
    let index = index_of(group, local);
    if (index >= arrayLength(&bound)) { return; }
    let place = place_of(point_of(index));
    var sums: array<f32, 256>; // for each bone
    for (var i = 0u; i < arrayLength(&vertices); i++) {
        let way = vertices[i].place - place;
        let near = 1.0 / max(dot(way, way), 1e-3);
        for (var k = 0u; k < 4u; k++) {
            sums[(vertices[i].joints >> (k * 8u)) & 255u] += near * near * vertices[i].weights[k];
        }
    }
    // The 4 bones that count most.
    var joints = 0u;
    var weights = vec4f(0.0);
    for (var k = 0u; k < 4u; k++) {
        var most = 0u;
        for (var bone = 1u; bone < 256u; bone++) { most = select(most, bone, sums[bone] > sums[most]); }
        joints |= most << (k * 8u);
        weights[k] = sums[most];
        sums[most] = 0.0;
    }
    weights /= dot(weights, vec4f(1.0));
    bound[index] = Follow(joints, array(pack2x16unorm(weights.xy), pack2x16unorm(weights.zw)));
}

@compute @workgroup_size(64)
fn skin(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) local: u32) {
    let index = index_of(group, local);
    if (index >= arrayLength(&follows)) { return; }
    let follow = follows[index];
    let weights = vec4f(unpack2x16unorm(follow.weights[0]), unpack2x16unorm(follow.weights[1]));
    let point = point_of(index);
    let place = vec4f(place_of(point), 1.0);
    var moved = vec3f(0.0);
    for (var k = 0u; k < 4u; k++) {
        moved += weights[k] * (bones[(follow.joints >> (k * 8u)) & 255u] * place).xyz;
    }
    // Rounded weights don't add up to exactly 1.
    textureStore(points, point, vec4f(moved / dot(weights, vec4f(1.0)), 1.0));
}
