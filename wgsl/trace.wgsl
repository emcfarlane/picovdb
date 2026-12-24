// Finds the first surface along a ray. It goes after picovdb.wgsl.
//
// A shader that includes this file has to declare these too. PicoVDBTextures in
// ts/gpu/textures.ts makes the textures.
//
//@group(0) @binding(6) var picovdb_leaps: texture_3d<u32>;
//@group(0) @binding(7) var picovdb_bricks: texture_3d<f32>;
//@group(0) @binding(8) var picovdb_sampler: sampler;
//
// Rays don't look for a surface in the arrays, but in two textures that the GPU makes
// from them. A region is a lower node: 128^3 voxels, in 16^3 slots of 8^3 voxels.
//
// picovdb_leaps has a page of 16^3 texels for each loaded region of a distance grid,
// one for each slot. In a slot with a surface, bit 31 is set and the other bits are the
// index of its brick. In any other slot, there are 3 bits for each of the 8 octants of
// directions. They say how many slots a ray can cross at once: an index into 1, 2, 3, 4,
// 6, 8, 12 and 16. A leap ends at the side of the region at the latest, so a page
// depends on no other region.
//
// The first pages are a directory. They have a texel for each lower node with the page
// of its leaps, or 0 when the region isn't loaded.
//
// picovdb_bricks has a brick of 9^3 samples for each leaf of a distance grid: its 8^3
// voxels, and the next ones along each axis. So the texture filter can blend the 8
// corners of every cell of the leaf. A sample is 0 at the inside value of the grid,
// and 1 at the outside value.

const PICOVDB_LEAP_LEAF = 0x80000000u; // bit 31 of a leap: the slot has a brick

// A safety limit, in case rounding stops a ray from moving on.
const PICOVDB_WALK_STEPS = 1 << 20;
// The shortest step in a brick, in voxels. A ray can miss a part that is thinner.
const PICOVDB_BRICK_STEP = 1.0 / 16.0;
// The shortest first step of a ray. A ray that leaves a surface starts on it, and would
// find it again after a shorter step.
const PICOVDB_BRICK_FIRST_STEP = 0.25;
// The most samples of a ray in one brick. The shortest steps across it take fewer.
const PICOVDB_BRICK_MAX_SAMPLES = 256;

const PICOVDB_WALK_MISS = 0u;
const PICOVDB_WALK_HIT = 1u;
const PICOVDB_WALK_GAP = 2u; // tmin to tmax passes through a region that is not loaded

struct PicoVDBWalk {
    result: u32,
    steps: u32,
    tmin: f32, // of the hit, or where the gap starts
    tmax: f32,
    normal: vec3f,
    voxel: vec3i,
}

// Where a page or a brick is in its texture, counted in pages or bricks. Both textures
// have 128 in a row, and 128 rows in a slice.
fn picovdbAtlasCoord(index: u32) -> vec3u {
    return vec3u(index & 127u, (index >> 7u) & 127u, index >> 14u);
}

// The texel of a slot in a page of leaps, or of a lower node in a page of the directory.
fn picovdbPageTexel(page: u32, slot: u32) -> vec3u {
    return (picovdbAtlasCoord(page) * 16u) + vec3u(slot >> 8u, (slot >> 4u) & 15u, slot & 15u);
}

// Moves the accessor to the lower node of a voxel that is in another region than the
// last one. picovdbReadAccessorGetLevelIndex does that too, but it also looks up the
// leaf, which makes rays up to 10% slower on an Apple GPU.
fn picovdbReadAccessorFindLower(acc: ptr<function, PicoVDBReadAccessor>, ijk: vec3i) {
    if ((picovdbReadAccessorComputeDirty(acc, ijk) & ~0xFFFi) != 0) {
        (*acc).upper = picovdbReadAccessorFindUpperIndex(ijk, (*acc).grid);
    }
    (*acc).key = ijk;
    (*acc).lower = PICOVDB_INVALID_INDEX;
    (*acc).leaf = PICOVDB_INVALID_INDEX;
    if ((*acc).upper != PICOVDB_INVALID_INDEX) {
        let n = picovdbUpperCoordToOffset(ijk);
        let upper = &picovdb_uppers[(*acc).upper];
        let word = (*upper).words[n >> 5u];
        if (((word.value & word.state) & (1u << (n & 31u))) != 0u) {
            (*acc).lower = picovdbWordChildIndex(word, (*upper).lowerBase, n & 31u);
        }
    }
}

// Walks a ray through one distance grid, up to a surface or a gap. The ray is in voxels
// of this grid. It leaps from slot to slot with picovdb_leaps, and looks for the surface
// with the samples of picovdb_bricks. The arrays then give the exact place of the hit.
fn picovdbWalk(acc: ptr<function, PicoVDBReadAccessor>, ray: PicoVDBRay) -> PicoVDBWalk {
    let grid = &picovdb_grids[(*acc).grid];
    let origin = ray.origin;
    // Avoids a division by 0. The sides along such an axis are far away.
    let direction = select(ray.direction, vec3f(1e-20), ray.direction == vec3f(0.0));
    let direction_inv = 1.0 / direction;
    let is_forward = direction > vec3f(0.0);
    // Where a leap has the 3 bits for this ray. The octant counts 4, 2 and 1 for x, y and z forward.
    let octant_shift = dot(select(vec3u(0u), vec3u(12u, 6u, 3u), is_forward), vec3u(1u));
    let inside = (*grid).inside;
    let range = (*grid).outside - inside;
    let per_voxel = 1.0 / length(ray.direction); // how far t goes in a voxel
    let texel = 1.0 / vec3f(textureDimensions(picovdb_bricks));
    var t = ray.tmin;
    var tmax = ray.tmax;
    var walk = PicoVDBWalk(PICOVDB_WALK_MISS, 0u, t, tmax, vec3f(0.0), vec3i(0));
    if (!picovdbHDDARayClip(vec3f((*grid).boundsMin), vec3f((*grid).boundsMax + vec3i(1)), origin, &t, direction_inv, &tmax)) {
        return walk;
    }
    var voxel = clamp(vec3i(floor(origin + (direction * t))), (*grid).boundsMin, (*grid).boundsMax);
    var region = vec3i(0x7FFFFFFF);
    var page = 0u; // of the region, or 0
    var low = vec3i(0); // the first voxel of the empty cube, or of the leaf
    var corner = vec3f(0.0); // the center of the first sample of its brick, in texels
    var side = 0.0; // 1 if the ray starts outside, -1 if inside, 0 before the first sample
    for (var i = 0; i < PICOVDB_WALK_STEPS; i++) {
        walk.steps += 1u;
        if (any((voxel >> vec3u(7u)) != region)) {
            region = voxel >> vec3u(7u);
            picovdbReadAccessorFindLower(acc, voxel);
            page = 0u;
            if ((*acc).lower != PICOVDB_INVALID_INDEX) {
                page = textureLoad(picovdb_leaps, picovdbPageTexel((*acc).lower >> 12u, (*acc).lower & 4095u), 0).r;
            }
        }
        var entry = 0u;
        var size = select(128, 4096, (*acc).upper == PICOVDB_INVALID_INDEX);
        low = voxel & vec3i(-size);
        if (page != 0u) {
            entry = textureLoad(picovdb_leaps, picovdbPageTexel(page, picovdbLowerCoordToOffset(voxel)), 0).r;
            // The digits are the sizes of leaps, less one.
            let slots = 1 + i32((0xFB753210u >> (((entry >> octant_shift) & 7u) * 4u)) & 15u);
            size = select(8 * slots, 8, entry >= PICOVDB_LEAP_LEAF);
            low = (voxel & vec3i(-8)) - select(vec3i(size - 8), vec3i(0), is_forward);
        }
        let sides = (vec3f(select(low, low + size, is_forward)) - origin) * direction_inv;
        let exit = min(sides.x, min(sides.y, sides.z));
        let end = min(exit, tmax);
        // Skip a gap without a length, or picovdbTrace finds it again and again.
        if (page == 0u && (*acc).lower != PICOVDB_INVALID_INDEX && end > t) {
            walk.result = PICOVDB_WALK_GAP;
            walk.tmin = t;
            walk.tmax = end;
            break;
        }
        if (entry >= PICOVDB_LEAP_LEAF) {
            corner = (vec3f(picovdbAtlasCoord(entry & 0x7FFFFFFFu)) * 9.0) + 0.5;
            var last_t = t; // of the last sample
            var last_value = -1.0; // below 0 before the first one in this brick
            var shortest = PICOVDB_BRICK_STEP; // for the next step
            for (var k = 0; k < PICOVDB_BRICK_MAX_SAMPLES; k++) {
                let local = clamp(origin + (direction * t) - vec3f(low), vec3f(0.0), vec3f(8.0));
                var value = (textureSampleLevel(picovdb_bricks, picovdb_sampler, (corner + local) * texel, 0.0).r * range) + inside;
                if (side == 0.0) {
                    // The first sample of the ray. If the ray starts in this slot, it may start on
                    // a surface, so it counts as outside unless it is well inside. A select is
                    // slower here on an Apple GPU.
                    side = select(1.0, -1.0, value + (PICOVDB_BRICK_FIRST_STEP * f32(i == 0)) < 0.0);
                    value = side * max(side * value, 0.01);
                    shortest = PICOVDB_BRICK_FIRST_STEP;
                }
                value *= side;
                if (value <= 0.0) {
                    if (last_value > 0.0) { t = mix(last_t, t, last_value / (last_value - value)); }
                    walk.result = PICOVDB_WALK_HIT;
                    break;
                }
                if (!(t < end)) { break; }
                last_t = t;
                last_value = value;
                t = min(t + (max(value, shortest) * per_voxel), end);
                shortest = PICOVDB_BRICK_STEP;
            }
            if (walk.result == PICOVDB_WALK_HIT) {
                walk.voxel = clamp(vec3i(floor(origin + (direction * t))), low, low + 7);
                break;
            }
        }
        // Not exit >= tmax, so that NaN also ends the walk.
        if (!(exit < tmax)) { break; }

        // Cross the nearest side. The clamp keeps rounding from moving the ray out of
        // the cube along the other two axes.
        t = max(t, exit);
        let along = clamp(vec3i(floor(origin + (direction * t))), low, low + size - 1);
        let is_x = sides.x == exit;
        let is_y = !is_x && sides.y == exit;
        voxel = select(along, select(low - 1, low + size, is_forward), vec3<bool>(is_x, is_y, !is_x && !is_y));
    }
    // A ray that starts just inside of the surface hits at once. In the loop, this check would
    // take a tenth longer.
    if (side < 0.0) {
        let first = vec3i(floor(origin + (direction * ray.tmin)));
        if (picovdbReadAccessorGetLevelIndex(acc, first).isSurface) {
            walk.result = PICOVDB_WALK_HIT;
            walk.voxel = first;
            t = ray.tmin;
            // The brick of this voxel, as the ray may have come to others.
            low = first & vec3i(-8);
            page = textureLoad(picovdb_leaps, picovdbPageTexel((*acc).lower >> 12u, (*acc).lower & 4095u), 0).r;
            let brick = textureLoad(picovdb_leaps, picovdbPageTexel(page, picovdbLowerCoordToOffset(first)), 0).r;
            corner = (vec3f(picovdbAtlasCoord(brick & 0x7FFFFFFFu)) * 9.0) + 0.5;
        }
    }
    if (walk.result != PICOVDB_WALK_HIT) { return walk; }

    // Samples have only 8 bits, so work out the exact place in the cell from the arrays.
    // Use the ray's own direction, or one along a flat face ends up inside of it.
    let near = (vec3f(select(walk.voxel + 1, walk.voxel, is_forward)) - origin) * direction_inv;
    let far = (vec3f(select(walk.voxel, walk.voxel + 1, is_forward)) - origin) * direction_inv;
    let start = max(ray.tmin, max(near.x, max(near.y, near.z)));
    let end = min(tmax, min(far.x, min(far.y, far.z)));
    let local = clamp(origin + (ray.direction * start) - vec3f(walk.voxel), vec3f(0.0), vec3f(1.0));
    _ = picovdbReadAccessorGetLevelIndex(acc, walk.voxel); // moves the accessor to the voxel for picovdbSampleStencil
    let stencil = picovdbSampleStencil(acc, walk.voxel);
    let hit = picovdbVoxelIntersect(local, ray.direction, end - start, stencil);
    if (hit.hit && !picovdbStencilIsUnknown(stencil)) {
        walk.tmin = start + hit.t;
        walk.normal = hit.normal;
        return walk;
    }
    // The ray just misses the exact surface, or some corners are in a region that is
    // not loaded. Use the place that the samples gave, and their slope for the normal.
    let cell = corner + vec3f(walk.voxel - low);
    let fraction = clamp(origin + (direction * t) - vec3f(walk.voxel), vec3f(0.0), vec3f(1.0));
    walk.tmin = t;
    for (var axis = 0; axis < 3; axis++) {
        var face = fraction; // on the two sides of the cell along this axis
        face[axis] = 1.0;
        walk.normal[axis] = textureSampleLevel(picovdb_bricks, picovdb_sampler, (cell + face) * texel, 0.0).r;
        face[axis] = 0.0;
        walk.normal[axis] -= textureSampleLevel(picovdb_bricks, picovdb_sampler, (cell + face) * texel, 0.0).r;
    }
    return walk;
}

// The first surface along a ray. Each part of the ray reads the level that
// suits its pixel, and where that is not loaded, the next coarser one that is.
//
// Two levels don't meet exactly, but no ray slips through between them: one
// that enters a cell behind its surface hits it there.
fn picovdbTrace(grid: u32, ray: PicoVDBRay) -> PicoVDBHit {
    var hit = PicoVDBHit(false, ray.tmax, vec3f(0.0), PicoVDBLevel(grid, 1.0), 0u, vec3i(0));
    var t = ray.tmin;
    var tmax = ray.tmax;
    let bounds_min = vec3f(picovdb_grids[grid].boundsMin);
    let bounds_max = vec3f(picovdb_grids[grid].boundsMax + vec3i(1));
    if (!picovdbHDDARayClip(bounds_min, bounds_max, ray.origin, &t, 1 / ray.direction, &tmax)) {
        return hit;
    }
    var level = hit.level;
    var end = t;
    var is_fallback = false;
    for (var i = 0; i < 256; i++) { // Fixed loop limit for GPU safety
        if (!is_fallback) {
            level = picovdbGetLevel(grid, ray.width + (t * ray.spread));
            end = min(tmax, picovdbGetLevelEnd(level, ray, t));
        }
        var acc: PicoVDBReadAccessor;
        picovdbReadAccessorInit(&acc, level.grid);
        let walk = picovdbWalk(&acc, PicoVDBRay(ray.origin / level.scale, t / level.scale, ray.direction, end / level.scale, ray.width / level.scale, ray.spread));
        hit.steps += walk.steps;
        if (walk.result == PICOVDB_WALK_HIT) {
            hit.hit = true;
            hit.distance = walk.tmin * level.scale;
            hit.normal = walk.normal;
            hit.voxel = walk.voxel;
            hit.level = level;
            break;
        }
        let coarser = picovdb_grids[level.grid].coarser;
        is_fallback = walk.result == PICOVDB_WALK_GAP && coarser != PICOVDB_INVALID_INDEX;
        if (is_fallback) {
            // Cross the gap in the coarser level, then come back to this one.
            t = max(t, walk.tmin * level.scale);
            end = min(end, walk.tmax * level.scale);
            level = PicoVDBLevel(coarser, level.scale * 2.0);
        } else {
            // A little further, so that rounding doesn't leave it in the same cell.
            t = end + max(1e-4, end * 1e-6);
            if (t > tmax) { break; }
        }
    }
    return hit;
}
