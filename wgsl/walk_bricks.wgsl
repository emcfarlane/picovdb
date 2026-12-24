// picovdbWalk with textures that PicoVDBBricks makes from the arrays:
//
// picovdb_leaps has a page of 16^3 texels for each lower node, one for each slot.
// Bit 31 is set for a leaf with a surface, and the rest is its index. For other slots
// there are 3 bits for each octant of directions: how many slots a ray can cross, as
// an index into 1, 2, 3, 4, 6, 8, 12 and 16. It never leads out of the region, so a
// page depends on nothing but its own region.
//
// picovdb_bricks has 9^3 samples for each leaf, by its index: its own voxels and the
// first ones of the leaves after it. The filter blends the 8 corners of a cell.

//@group(0) @binding(6) var picovdb_leaps: texture_3d<u32>;
//@group(0) @binding(7) var picovdb_bricks: texture_3d<f32>;
//@group(0) @binding(8) var picovdb_linear: sampler;

const PICOVDB_LEAP_LEAF = 0x80000000u;
const PICOVDB_LEAP_GAP = 0x7FFFFFFFu; // a slot of a region that is not loaded

// A safety limit, in case rounding stops a ray from moving on, as in walk.wgsl.
const PICOVDB_WALK_STEPS = 1 << 20;
// The shortest step in a brick, in voxels. Something thinner can be missed.
const PICOVDB_BRICK_STEP = 1.0 / 16.0;
const PICOVDB_BRICK_SAMPLES = 256; // more than the shortest steps across a brick
// The same for the first step of a ray. A ray can start on a surface, and would find
// that one again after a shorter step.
const PICOVDB_BRICK_START = 0.25;

// Unlike walk.wgsl, this has an inner loop. It takes the samples in a brick, which
// are so fast that rays don't wait long for each other.
fn picovdbWalk(acc: ptr<function, PicoVDBReadAccessor>, ray: PicoVDBRay) -> PicoVDBWalk {
    let grid = &picovdb_grids[(*acc).grid];
    let origin = ray.origin;
    // Avoids a division by 0. The sides along such an axis are far away.
    let direction = select(ray.direction, vec3f(1e-20), ray.direction == vec3f(0.0));
    let direction_inv = 1.0 / direction;
    let is_forward = direction > vec3f(0.0);
    let octant = dot(select(vec3u(0u), vec3u(12u, 6u, 3u), is_forward), vec3u(1u));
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
    var page = vec3u(0u);
    var low = vec3i(0); // of the empty cube, or the leaf
    var corner = vec3f(0.0); // of its brick, in texels
    var side = 0.0; // 1 when the ray starts outside, -1 inside
    for (var i = 0; i < PICOVDB_WALK_STEPS; i++) {
        walk.steps += 1u;
        if (any((voxel >> vec3u(7u)) != region)) {
            region = voxel >> vec3u(7u);
            picovdbReadAccessorFindLower(acc, voxel);
            let lower = (*acc).lower;
            page = vec3u(lower & 127u, (lower >> 7u) & 127u, lower >> 14u) * 16u;
        }
        var entry = 0u;
        var size = select(128, 4096, (*acc).upper == PICOVDB_INVALID_INDEX);
        low = voxel & vec3i(-size);
        if ((*acc).lower != PICOVDB_INVALID_INDEX) {
            entry = textureLoad(picovdb_leaps, page + (vec3u(voxel & vec3i(127)) >> vec3u(3u)), 0).r;
            if (entry != PICOVDB_LEAP_GAP) {
                let slots = 1 + i32((0xFB753210u >> (((entry >> octant) & 7u) * 4u)) & 15u);
                size = select(8 * slots, 8, entry >= PICOVDB_LEAP_LEAF);
                low = (voxel & vec3i(-8)) - select(vec3i(size - 8), vec3i(0), is_forward);
            }
        }
        let sides = (vec3f(select(low, low + size, is_forward)) - origin) * direction_inv;
        let exit = min(sides.x, min(sides.y, sides.z));
        let end = min(exit, tmax);
        if (entry == PICOVDB_LEAP_GAP && end > t) {
            walk.result = PICOVDB_WALK_GAP;
            walk.tmin = t;
            walk.tmax = end;
            return walk;
        }
        if (entry >= PICOVDB_LEAP_LEAF) {
            let leaf = entry & 0x7FFFFFFFu;
            corner = (vec3f(vec3u(leaf & 127u, (leaf >> 7u) & 127u, leaf >> 14u)) * 9.0) + 0.5;
            var before = t; // the last sample, and where it was
            var last = -1.0;
            var shortest = PICOVDB_BRICK_STEP; // the next step
            for (var k = 0; k < PICOVDB_BRICK_SAMPLES; k++) {
                let local = clamp(origin + (direction * t) - vec3f(low), vec3f(0.0), vec3f(8.0));
                var value = (textureSampleLevel(picovdb_bricks, picovdb_linear, (corner + local) * texel, 0.0).r * range) + inside;
                if (side == 0.0) {
                    // A ray that leaves the surface starts so close to it that a sample
                    // can't tell on which side.
                    side = select(1.0, -1.0, value < -PICOVDB_BRICK_START);
                    value = side * max(side * value, 0.01);
                    shortest = PICOVDB_BRICK_START;
                }
                value *= side;
                if (value <= 0.0) {
                    if (last > 0.0) { t = mix(before, t, last / (last - value)); }
                    walk.result = PICOVDB_WALK_HIT;
                    break;
                }
                if (!(t < end)) { break; }
                before = t;
                last = value;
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
    // A ray that starts just inside of the surface hits at once, as in walk.wgsl.
    if (side < 0.0) {
        let first = vec3i(floor(origin + (direction * ray.tmin)));
        if (picovdbReadAccessorGetLevelIndex(acc, first).isSurface) {
            walk.result = PICOVDB_WALK_HIT;
            walk.voxel = first;
            t = ray.tmin;
        }
    }
    if (walk.result != PICOVDB_WALK_HIT) { return walk; }

    // Samples have only 8 bits. Read the arrays for the exact place in the cell. Use the
    // ray's own direction, or one along a flat face ends up inside of it.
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
    // not loaded. Use the place that the samples gave.
    let cell = corner + vec3f(walk.voxel - low);
    let f = clamp(origin + (direction * t) - vec3f(walk.voxel), vec3f(0.0), vec3f(1.0));
    walk.tmin = t;
    for (var axis = 0; axis < 3; axis++) {
        var side_of = f;
        side_of[axis] = 1.0;
        walk.normal[axis] = textureSampleLevel(picovdb_bricks, picovdb_linear, (cell + side_of) * texel, 0.0).r;
        side_of[axis] = 0.0;
        walk.normal[axis] -= textureSampleLevel(picovdb_bricks, picovdb_linear, (cell + side_of) * texel, 0.0).r;
    }
    return walk;
}
