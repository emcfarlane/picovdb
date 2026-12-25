// Moves the points of a cage with bones. PicoVDBSkin in ts/gpu/skin.ts runs it: bind once, to find
// the bones of each point, and skin in each frame.

struct Cage {
    origin: vec3i, // the first point at rest, in voxels
    spacing: i32, // from one point to the next, in voxels
    size: vec3u, // in points
    start: u32, // the first point of this run
}

// A vertex of the mesh, or a point of the cage.
struct Vertex {
    position: vec3f, // at rest, in voxels
    joints: u32, // 4 bones, 8 bits each
    weights: vec4f,
}

@group(0) @binding(0) var<uniform> cage: Cage;
@group(0) @binding(1) var<storage> vertices: array<Vertex>;
@group(0) @binding(2) var<storage, read_write> follows: array<Vertex>;
@group(0) @binding(3) var<storage> bones: array<mat4x4f>;
@group(0) @binding(4) var points: texture_storage_3d<rgba32float, write>;

// The index of a point among all points. Kernels.dispatch puts 65535 workgroups in a row.
fn index_of(group: vec3u, local: u32) -> u32 {
    return ((group.x + (group.y * 65535u)) * 64u) + local;
}

fn point_of(index: u32, size: vec3u) -> vec3u {
    return vec3u(index, index / size.x, index / (size.x * size.y)) % size;
}

// A point follows the same bones as the vertices around it. Each vertex counts by its distance to the
// power of -4. So the nearest ones count by far the most, and the weights change smoothly from point
// to point.
@compute @workgroup_size(64)
fn bind(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) local: u32) {
    let index = cage.start + index_of(group, local);
    if (index >= arrayLength(&follows)) { return; }
    let position = vec3f(cage.origin + (vec3i(point_of(index, cage.size)) * cage.spacing));
    var sums: array<f32, 256>; // for each bone
    for (var i = 0u; i < arrayLength(&vertices); i++) {
        let way = vertices[i].position - position;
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
    follows[index] = Vertex(position, joints, weights / dot(weights, vec4f(1.0)));
}

// Moves each point with its 4 bones, as a vertex of a mesh in glTF.
@compute @workgroup_size(64)
fn skin(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) local: u32) {
    let index = index_of(group, local);
    if (index >= arrayLength(&follows)) { return; }
    let follow = follows[index];
    var moved = vec3f(0.0);
    for (var k = 0u; k < 4u; k++) {
        moved += follow.weights[k] * (bones[(follow.joints >> (k * 8u)) & 255u] * vec4f(follow.position, 1.0)).xyz;
    }
    textureStore(points, point_of(index, textureDimensions(points)), vec4f(moved, 1.0));
}
