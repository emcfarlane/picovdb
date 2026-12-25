// Draws a model that bends. PicoVDBCage in ts/gpu/cage.ts makes what this reads.
//
// A cage is a grid of points around a model. To bend the model, an app moves the points, with
// bones or in any other way. The voxels stay as they are: the GPU draws the leaves where the points
// put them, and turns each ray back to look for the surface in the bricks.
//
// A shader that includes this file needs picovdb.wgsl before it, and also declares these:
//
//@group(0) @binding(9) var<uniform> picovdb_cage: PicoVDBCageBox;
//@group(0) @binding(10) var picovdb_cage_points: texture_3d<f32>;
//
// Each leaf is cut into 6 tetrahedra, called pieces here. The 4 corners of a piece say exactly how
// it moves, so two pieces with a common side always move that side in the same way. No gap can open
// between them, however far the model bends.
//
// "At rest" means the place in the grid, where nothing has moved.

struct PicoVDBCageBox {
    first: vec3i, // the first point at rest, in voxels
    step: i32, // from one point to the next
}

// A piece is named by one number: the level in bits 28 to 31, and 6 times the leaf plus 0 to 5 below.
const PICOVDB_CAGE_LEVEL_SHIFT = 28u;

// The axes along which the edges of a piece go, from the first corner of its leaf to the last. A
// place in the leaf is in the piece in which its coordinates along these axes don't grow.
fn picovdbCageAxes(n: u32) -> vec3u {
    let first = n >> 1u;
    let second = (first + 1u + (n & 1u)) % 3u;
    return vec3u(first, second, 3u - first - second);
}

// Where a place at rest is now: a blend of the 8 points around it.
fn picovdbCagePlace(rest: vec3f) -> vec3f {
    let at = (rest - vec3f(picovdb_cage.first)) / f32(picovdb_cage.step);
    let point = floor(at);
    let f = at - point;
    var place = vec3f(0.0);
    for (var i = 0u; i < 8u; i++) {
        let side = (vec3u(i) >> vec3u(2u, 1u, 0u)) & vec3u(1u);
        let along = select(1.0 - f, f, side == vec3u(1u));
        let weight = along.x * along.y * along.z;
        if (weight > 0.0) { place += weight * textureLoad(picovdb_cage_points, vec3i(point) + vec3i(side), 0).xyz; }
    }
    return place;
}

// The sides of a voxel that bends, from where its edges go. Times a normal at rest, they give the
// normal now.
fn picovdbCageSides(edges: mat3x3f) -> mat3x3f {
    return mat3x3f(cross(edges[1], edges[2]), cross(edges[2], edges[0]), cross(edges[0], edges[1]));
}

// Turns the normal of a surface at rest into the one that it has now. The bend is the mean of the
// cell around the place, so it changes smoothly, and the pieces don't show in the light.
fn picovdbCageNormal(rest: vec3f, normal: vec3f) -> vec3f {
    let step = f32(picovdb_cage.step);
    var edges: mat3x3f; // where a voxel along each axis goes
    for (var i = 0u; i < 3u; i++) {
        var half = vec3f(0.0);
        half[i] = 0.5 * step;
        edges[i] = (picovdbCagePlace(rest + half) - picovdbCagePlace(rest - half)) / step;
    }
    let sides = picovdbCageSides(edges);
    let turned = sides * normal;
    return select(turned, -turned, dot(edges[0], sides[0]) < 0.0); // in a mirror
}

// The corners of a piece, and how it moves with them.
struct PicoVDBCageCorners {
    now: array<vec3f, 4>, // where they are
    to_rest: mat3x3f, // turns a way now into one at rest, in voxels of the level
    is_inside_out: bool,
}

// first is the first voxel of the leaf in its level.
fn picovdbCageCorners(first: vec3i, level: u32, n: u32) -> PicoVDBCageCorners {
    let axes = picovdbCageAxes(n);
    var out: PicoVDBCageCorners;
    var rest = vec3f(first << vec3u(level));
    out.now[0] = picovdbCagePlace(rest);
    var edges: mat3x3f; // where a voxel along each axis goes
    for (var i = 0u; i < 3u; i++) {
        rest[axes[i]] += f32(8i << level);
        out.now[i + 1u] = picovdbCagePlace(rest);
        edges[axes[i]] = (out.now[i + 1u] - out.now[i]) / 8.0;
    }
    let sides = picovdbCageSides(edges);
    let volume = dot(edges[0], sides[0]);
    // A flat piece has no way back. It counts as a little thicker, for its size.
    let area = max(length(sides[0]), max(length(sides[1]), length(sides[2])));
    let least = max(1e-6 * area * sqrt(area), 1e-30);
    out.to_rest = transpose(sides) * (1.0 / select(volume, least, abs(volume) < least));
    out.is_inside_out = (volume < 0.0) != ((n & 1u) == 1u);
    return out;
}

struct PicoVDBCageVertex {
    place: vec3f, // where it is now
    // The ray to it at rest, in voxels of the level from the first one of the leaf.
    start: vec3f,
    end: vec3f,
    piece: u32, // pass it on with @interpolate(flat, either)
}

// For a vertex shader. first and leaf are the attributes of PicoVDBCage.vertexBuffers, and vertex is
// the vertex_index.
//
// eye is where the rays start, with 1 in w. For the parallel rays of a light far away, it is a way
// towards the light with 0 in w. Each ray then starts so far before its vertex, which has to be
// further than a leaf is wide.
fn picovdbCageVertex(first: vec4i, leaf: u32, vertex: u32, eye: vec4f) -> PicoVDBCageVertex {
    let n = vertex >> 2u;
    let level = u32(first.w);
    let axes = picovdbCageAxes(n);
    let corners = picovdbCageCorners(first.xyz, level, n);
    // Swapping two corners turns all sides of a piece around that is inside out.
    let corner = (vertex & 3u) ^ u32(corners.is_inside_out && (vertex & 2u) != 0u);
    var out: PicoVDBCageVertex;
    for (var i = 0u; i < corner; i++) { out.end[axes[i]] = 8.0; }
    out.place = corners.now[corner];
    out.start = corners.to_rest * ((out.place * (1.0 - eye.w)) + eye.xyz - corners.now[0]);
    out.piece = (level << PICOVDB_CAGE_LEVEL_SHIFT) | ((leaf * 6u) + n);
    return out;
}

// For a fragment shader, with what picovdbCageVertex returned. Gives how far the surface is along
// the ray, from 0 at its start to 1 at this fragment, or -1 if the ray misses it.
//
// A ray that enters a piece inside of the solid stops there. It has passed the surface, so it must
// not go on to the other side of the model. That happens where a model folds into itself. It also
// happens next to a side that is too thin on the screen for the rasterizer, as the piece before it
// isn't drawn there.
//
// Write the depth of the surface to frag_depth. The rasterizer has that of the back of the piece.
fn picovdbCageFind(piece: u32, start: vec3f, end: vec3f) -> f32 {
    let id = piece & ((1u << PICOVDB_CAGE_LEVEL_SHIFT) - 1u);
    let axes = picovdbCageAxes(id % 6u);
    // How far the start and the end are inside of each of the 4 sides.
    let a = vec3f(start[axes.x], start[axes.y], start[axes.z]);
    let b = vec3f(end[axes.x], end[axes.y], end[axes.z]);
    let start_in = vec4f(8.0 - a.x, a.x - a.y, a.y - a.z, a.z);
    let end_in = vec4f(8.0 - b.x, b.x - b.y, b.y - b.z, b.z);
    // How much of the way is in the piece. It counts back from the end: in a piece that is nearly
    // flat, the start at rest is so far away that a step from there would be rounded off.
    let shares = select(vec4f(1.0), end_in / (end_in - start_in), start_in < vec4f(0.0));
    let share = clamp(min(min(shares.x, shares.y), min(shares.z, shares.w)), 0.0, 1.0);
    let way = end - start;
    let size = length(way);
    let ray = PicoVDBRay(end, -share * size, way / size, 0.0, 0.0, 0.0);
    // All levels of a grid have the same scale.
    let found = picovdbFind(picovdbGetBrickScale(0u, ray.direction), id / 6u, vec3i(0), ray, share == 1.0, 1.0);
    return select(-1.0, max(1.0 + (found.distance / size), 0.0), found.hit);
}

struct PicoVDBCageHit {
    // The ray and its hit at rest, in voxels of the level, for picovdbHitColor and data of your
    // own. The distance is the same along both rays.
    ray: PicoVDBRay,
    hit: PicoVDBHit,
    normal: vec3f, // of the surface now, to shade it with. Not normalized
}

// Works out the exact hit of a pixel, once its nearest piece is known. ray is the one through the
// pixel, and distance is how far along it the surface is. picovdbCageFind gives that as a share of
// the way to its fragment.
fn picovdbCageSolve(piece: u32, ray: PicoVDBRay, distance: f32) -> PicoVDBCageHit {
    let id = piece & ((1u << PICOVDB_CAGE_LEVEL_SHIFT) - 1u);
    let level = piece >> PICOVDB_CAGE_LEVEL_SHIFT;
    let leaf = id / 6u;
    var grid = 0u;
    for (var i = 0u; i < level; i++) { grid = picovdb_grids[grid].coarser; }
    var acc: PicoVDBReadAccessor;
    picovdbReadAccessorInitLeaf(&acc, grid, leaf);
    let first = acc.key;
    let corners = picovdbCageCorners(first, level, id % 6u);
    let scale = f32(1u << level);
    var out: PicoVDBCageHit;
    out.ray = PicoVDBRay(vec3f(first) + (corners.to_rest * (ray.origin - corners.now[0])), ray.tmin, corners.to_rest * ray.direction, ray.tmax, ray.width / scale, ray.spread / scale);
    // Rounding can leave the ray a little outside of the leaf, and picovdbSolve needs it inside.
    let place = out.ray.origin + (out.ray.direction * distance);
    out.ray.origin += clamp(place, vec3f(first) + 1e-3, vec3f(first) + 7.999) - place;
    out.hit = picovdbSolve(&acc, leaf, out.ray, distance);
    out.normal = picovdbCageNormal((out.ray.origin + (out.ray.direction * out.hit.distance)) * scale, picovdbHitNormal(out.ray, out.hit));
    return out;
}
