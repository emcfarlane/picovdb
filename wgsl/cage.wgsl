// Draws a model that bends. PicoVDBCage in ts/gpu/cage.ts makes what this reads.
//
// A cage is a grid of points around a model. To bend the model, an app moves the points, with
// bones or in any other way. The voxels don't change. The rasterizer draws the leaves, which are
// blocks of 8^3 voxels, where the points put them. The vertex shader also takes the rays back to
// where the leaf was before, and the fragment shader looks for the surface there.
//
// "At rest" means before any point has moved: where the voxels are in the grid. "Now" means after.
// Positions at rest are in voxels. Positions now are in the units that the app gave the points.
//
// A shader that includes this file needs picovdb.wgsl before it. It also has to declare these, with
// any group and binding numbers:
//
//@group(0) @binding(9) var<uniform> picovdb_cage: PicoVDBCage;
//@group(0) @binding(10) var picovdb_cage_points: texture_3d<f32>;
//
// These two shaders draw a white model. The app declares eye, to_sun and clip_from_world, in the
// units of the points. PicoVDBCage.vertexBuffers in ts/gpu/cage.ts says what the pipeline needs.
//
//   struct Corner {
//       @builtin(position) clip: vec4f,
//       @location(0) start: vec3f,
//       @location(1) end: vec3f,
//       @location(2) from_eye: vec3f,
//       @location(3) @interpolate(flat, either) piece: u32,
//   }
//
//   @vertex
//   fn leaf_corner(@location(0) first: vec4i, @location(1) leaf: u32, @builtin(vertex_index) index: u32) -> Corner {
//       let vertex = picovdbCageVertex(first, leaf, index, vec4f(eye, 1.0));
//       return Corner(clip_from_world * vec4f(vertex.position, 1.0), vertex.start, vertex.end, vertex.position - eye, vertex.piece);
//   }
//
//   struct Pixel { @location(0) color: vec4f, @builtin(frag_depth) depth: f32 }
//
//   @fragment
//   fn find_surface(in: Corner) -> Pixel {
//       let share = picovdbCageFind(in.piece, in.start, in.end);
//       if (share < 0.0) { discard; }
//       let ray = PicoVDBRay(eye, 0.0, normalize(in.from_eye), 1e5, 0.0, 0.0);
//       let hit = picovdbCageSolve(in.piece, ray, share * length(in.from_eye));
//       let light = max(dot(normalize(hit.normal), to_sun), 0.0);
//       let clip = clip_from_world * vec4f(eye + share * in.from_eye, 1.0);
//       return Pixel(vec4f(vec3f(light), 1.0), clip.z / clip.w);
//   }
//
// Several leaves can cover the same pixel. To call picovdbCageSolve only once for each, write the
// piece and the distance to a texture first, and solve in a second pass. viewer/figure.wgsl does it.
//
// picovdbCageFind reads picovdb_grids, picovdb_bricks and picovdb_sampler. picovdbCageSolve reads
// these and all other arrays. Nothing here reads picovdb_leaps.
//
// Each leaf is cut into 6 tetrahedra, called pieces here. The 4 corners of a piece say exactly how
// it moves, so two pieces with a common side always move that side in the same way. No gap can open
// between them, however far the model bends.

struct PicoVDBCage {
    origin: vec3i, // the first point at rest, in voxels
    spacing: i32, // from one point to the next, in voxels
}

// One number names a piece. Bits 28 to 31 are its level. The bits below are 6 times the index of its
// leaf, plus 0 to 5 for the piece.
const PICOVDB_CAGE_LEVEL_SHIFT = 28u;

// The axes that three edges of a piece follow in turn, from the first corner of its leaf to the last.
// n is the piece, from 0 to 5. A point of the leaf is in this piece if its coordinates along these
// axes, in this order, never go up.
fn picovdbCageAxes(n: u32) -> vec3u {
    let first = n >> 1u;
    let second = (first + 1u + (n & 1u)) % 3u;
    return vec3u(first, second, 3u - first - second);
}

// Where a position at rest is now: a blend of the 8 points around it. rest has to be in the cage.
fn picovdbCagePosition(rest: vec3f) -> vec3f {
    let at = (rest - vec3f(picovdb_cage.origin)) / f32(picovdb_cage.spacing);
    let point = floor(at);
    let f = at - point;
    var position = vec3f(0.0);
    for (var i = 0u; i < 8u; i++) {
        let side = (vec3u(i) >> vec3u(2u, 1u, 0u)) & vec3u(1u);
        let along = select(1.0 - f, f, side == vec3u(1u));
        let weight = along.x * along.y * along.z;
        if (weight > 0.0) { position += weight * textureLoad(picovdb_cage_points, vec3i(point) + vec3i(side), 0).xyz; }
    }
    return position;
}

// The areas of the sides of a voxel that bends, as vectors, from its three edges. This matrix times
// a normal at rest gives the normal now. In math, it is the cofactor matrix of the edges.
fn picovdbCageSides(edges: mat3x3f) -> mat3x3f {
    return mat3x3f(cross(edges[1], edges[2]), cross(edges[2], edges[0]), cross(edges[0], edges[1]));
}

// Takes the normal of a surface at rest to the one that it has now, which isn't normalized. rest is
// a point on the surface, at rest. The bend is the mean along each axis through it, over the spacing
// of the points. So it changes smoothly, and the pieces don't show in the light.
fn picovdbCageNormal(rest: vec3f, normal: vec3f) -> vec3f {
    let spacing = f32(picovdb_cage.spacing);
    var edges: mat3x3f; // where a voxel along each axis goes
    for (var i = 0u; i < 3u; i++) {
        var half = vec3f(0.0);
        half[i] = 0.5 * spacing;
        edges[i] = (picovdbCagePosition(rest + half) - picovdbCagePosition(rest - half)) / spacing;
    }
    let sides = picovdbCageSides(edges);
    let turned = sides * normal;
    return select(turned, -turned, dot(edges[0], sides[0]) < 0.0); // the points mirror the model here
}

// The corners of a piece, and how it moves with them.
struct PicoVDBCageCorners {
    now: array<vec3f, 4>, // where they are
    to_rest: mat3x3f, // takes a direction now to the one at rest, in voxels of the level
    is_inside_out: bool,
}

// first is the first voxel of the leaf in its level, and n is the piece, from 0 to 5.
fn picovdbCageCorners(first: vec3i, level: u32, n: u32) -> PicoVDBCageCorners {
    let axes = picovdbCageAxes(n);
    var out: PicoVDBCageCorners;
    var rest = vec3f(first << vec3u(level));
    out.now[0] = picovdbCagePosition(rest);
    var edges: mat3x3f; // where a voxel along each axis goes
    for (var i = 0u; i < 3u; i++) {
        rest[axes[i]] += f32(8i << level);
        out.now[i + 1u] = picovdbCagePosition(rest);
        edges[axes[i]] = (out.now[i + 1u] - out.now[i]) / 8.0;
    }
    let sides = picovdbCageSides(edges);
    let volume = dot(edges[0], sides[0]);
    // A flat piece has no way back to rest, so it counts as a little thicker.
    let area = max(length(sides[0]), max(length(sides[1]), length(sides[2])));
    let least = max(1e-6 * area * sqrt(area), 1e-30);
    out.to_rest = transpose(sides) * (1.0 / select(volume, least, abs(volume) < least));
    out.is_inside_out = (volume < 0.0) != ((n & 1u) == 1u);
    return out;
}

// What picovdbCageVertex returns. Pass start, end and piece on to the fragment shader.
struct PicoVDBCageVertex {
    position: vec3f, // where the vertex is now
    // Where the ray to the vertex starts and ends at rest. Both are in voxels of the level, counted
    // from the first voxel of the leaf.
    start: vec3f,
    end: vec3f,
    piece: u32, // needs @interpolate(flat, either)
}

// Moves a corner of a leaf. Call it in the vertex shader. first and leaf are the attributes at
// locations 0 and 1: the first voxel of the leaf with its level in w, and the index of the leaf.
// vertex is the vertex_index.
//
// eye is where the rays start, with 1 in w. For parallel rays, as in a shadow map of the sun, it is
// a vector towards the light, with 0 in w. The ray of each vertex then starts at the vertex plus
// this vector, so it has to be longer than the diagonal of any leaf.
fn picovdbCageVertex(first: vec4i, leaf: u32, vertex: u32, eye: vec4f) -> PicoVDBCageVertex {
    let n = vertex >> 2u;
    let level = u32(first.w);
    let axes = picovdbCageAxes(n);
    let corners = picovdbCageCorners(first.xyz, level, n);
    // A piece can be inside out. Swapping two of its corners turns its sides around again.
    let corner = (vertex & 3u) ^ u32(corners.is_inside_out && (vertex & 2u) != 0u);
    var out: PicoVDBCageVertex;
    for (var i = 0u; i < corner; i++) { out.end[axes[i]] = 8.0; }
    out.position = corners.now[corner];
    out.start = corners.to_rest * ((out.position * (1.0 - eye.w)) + eye.xyz - corners.now[0]);
    out.piece = (level << PICOVDB_CAGE_LEVEL_SHIFT) | ((leaf * 6u) + n);
    return out;
}

// Looks for the surface in a piece. Call it in the fragment shader, with what picovdbCageVertex
// returned. Gives how far the surface is along the ray, from 0 at its start to 1 at this fragment,
// or -1 if the ray misses it.
//
// Discard the fragment after a miss. After a hit, write the depth of the surface to frag_depth, as
// the rasterizer has only the depth of the back of the piece.
//
// A ray that is already inside of the solid where it enters a piece stops there. It has passed the
// surface, so it must not go on to the other side of the model. That happens where a model folds
// into itself. It also happens next to a side that is too thin on the screen for the rasterizer, as
// the piece before it isn't drawn there.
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

// Where a ray meets the surface of a model that bends.
struct PicoVDBCageHit {
    // The ray and its hit at rest, in voxels of the level. Pass both to picovdbHitColor for the
    // paint. hit.voxel finds your own data. hit.distance is the same along the ray now.
    ray: PicoVDBRay,
    hit: PicoVDBHit,
    // Of the surface now, to shade it with. Not normalized. A ray that stops deep inside of the solid
    // meets no surface, and gets a normal that faces it.
    normal: vec3f,
}

// Works out the exact hit in a piece where picovdbCageFind found the surface. ray is the one through
// the pixel, where the model is now. distance is how far along it the surface is. If its direction
// is normalized, that is the result of picovdbCageFind times the distance from the eye to the
// fragment. The width and the spread of the ray are in voxels, whatever unit the points are in.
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
    // Deep inside of the solid all values are the same, so no side is the outside. Test the normal of
    // the hit, as rounding can leave a little of the other one.
    if (all(out.hit.normal == vec3f(0.0))) { out.normal = -ray.direction; }
    return out;
}
