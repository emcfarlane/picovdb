// The squares of how far voxels are from a mesh, as src/mesh_to_grid.zig measures
// them. Goes after fill.wgsl and fill_nearest.wgsl. Runs measure, passFirst, and
// then passOdd and passEven in turn. A thing is a triangle.

@group(0) @binding(0) var<storage, read> points: array<f32>;
@group(0) @binding(1) var<storage, read> triangles: array<u32>;
// The triangles close to each leaf.
@group(0) @binding(2) var<storage, read> close: array<u32>;

struct Triangle {
    a: vec3f,
    b: vec3f,
    c: vec3f,
}

fn pointOf(corner: u32) -> vec3f {
    let i = triangles[corner] * 3u;
    return vec3f(points[i], points[i + 1u], points[i + 2u]) * batch.scale;
}

fn triangleOf(index: u32) -> Triangle {
    return Triangle(pointOf(index * 3u), pointOf(index * 3u + 1u), pointOf(index * 3u + 2u));
}

fn lengthSq(v: vec3f) -> f32 {
    return dot(v, v);
}

// The way is from the first end of the edge.
fn edgeSq(way: vec3f, edge: vec3f, square: f32) -> f32 {
    let along = select(0.0, clamp(dot(way, edge) / square, 0.0, 1.0), square > 0.0);
    return lengthSq(way - edge * along);
}

// From the plane of the triangle if the point is above or below it, or else from
// the nearest edge. mesh_to_grid.zig says why.
fn squareFrom(t: Triangle, p: vec3f) -> f32 {
    let ab = t.b - t.a;
    let bc = t.c - t.b;
    let ca = t.a - t.c;
    let ap = p - t.a;
    let bp = p - t.b;
    let cp = p - t.c;
    let normal = cross(ab, bc);
    let square = lengthSq(normal);
    let squares = vec3f(lengthSq(ab), lengthSq(bc), lengthSq(ca));
    let longest = max(squares.x, max(squares.y, squares.z));
    let inward = vec3f(dot(ap, cross(normal, ab)), dot(bp, cross(normal, bc)), dot(cp, cross(normal, ca)));
    if (square > longest * longest * 1e-7 && all(inward >= vec3f(0.0))) {
        let height = dot(ap, normal);
        return height * height / square;
    }
    return min(edgeSq(ap, ab, squares.x), min(edgeSq(bp, bc, squares.y), edgeSq(cp, ca, squares.z)));
}

fn squareTo(l: u32, at: vec3i, thing: u32) -> f32 {
    return squareFrom(triangleOf(thing), vec3f(leaves[l].origin + at));
}

fn furthestOf(voxel: u32) -> f32 {
    return batch.furthestOutside;
}

// Finds all distances of up to batch.known, and some of those further out.
@compute @workgroup_size(256)
fn measure(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) id: u32) {
    let l = leafOf(wid);
    if (l >= batch.leafCount) { return; }
    let first = leaves[l].origin + localOf(id * 2u);
    // The two voxels are next to each other along z.
    let low = vec3f(first);
    let high = low + vec3f(0.0, 0.0, 1.0);
    var nearest = vec2u(NO_THING);
    var least = vec2f(FILL_FAR);
    for (var i = leaves[l].triangleStart; i < leaves[l].triangleEnd; i++) {
        let index = close[i];
        let t = triangleOf(index);
        let below = min(t.a, min(t.b, t.c)) - batch.known;
        let above = max(t.a, max(t.b, t.c)) + batch.known;
        if (any(low.xy < below.xy) || any(low.xy > above.xy)) { continue; }
        let distance = vec2f(squareFrom(t, low), squareFrom(t, high));
        let isNearer = distance < least;
        least = select(least, distance, isNearer);
        nearest = select(nearest, vec2u(index), isNearer);
    }
    for (var k = 0u; k < 2u; k++) {
        let voxel = l * 512u + id * 2u + k;
        let isExact = least[k] <= batch.known * batch.known;
        things[voxel] = nearest[k] | select(0u, IS_EXACT, isExact) | select(0u, IS_NEW, nearest[k] != NO_THING);
        distances[voxel] = least[k];
    }
}
