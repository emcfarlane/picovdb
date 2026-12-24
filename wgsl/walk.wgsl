// picovdbWalk with the masks of the tree.

// A safety limit, in case rounding stops a ray from moving on. No ray needs this
// many steps. Keep it constant. A limit computed from the size of the grid makes
// rays up to 10% slower on an Apple GPU.
const PICOVDB_WALK_STEPS = 1 << 20;

// Walks a ray through one grid, up to a surface or a gap. The ray is in voxels
// of this grid.
//
// Keep the single loop. An inner loop that skips to the next surface voxel is
// faster for camera rays, but makes rays that start on a surface up to twice as
// slow.
fn picovdbWalk(acc: ptr<function, PicoVDBReadAccessor>, ray: PicoVDBRay) -> PicoVDBWalk {
    let grid = &picovdb_grids[(*acc).grid];
    let origin = ray.origin;
    // Avoids a division by 0. The sides along such an axis are far away.
    let direction = select(ray.direction, vec3f(1e-20), ray.direction == vec3f(0.0));
    let direction_inv = 1.0 / direction;
    let is_forward = direction > vec3f(0.0);
    var t = ray.tmin;
    var tmax = ray.tmax;
    var walk = PicoVDBWalk(PICOVDB_WALK_MISS, 0u, t, tmax, vec3f(0.0), vec3i(0));
    if (!picovdbHDDARayClip(vec3f((*grid).boundsMin), vec3f((*grid).boundsMax + vec3i(1)), origin, &t, direction_inv, &tmax)) {
        return walk;
    }
    var voxel = clamp(vec3i(floor(origin + (direction * t))), (*grid).boundsMin, (*grid).boundsMax);
    for (var i = 0; i < PICOVDB_WALK_STEPS; i++) {
        walk.steps += 1u;
        walk.voxel = voxel; // setting it only at a hit is slower on an Apple GPU
        let cube = picovdbReadAccessorGetCube(acc, voxel);
        let low = voxel & vec3i(-cube.size);
        let sides = (vec3f(select(low, low + cube.size, is_forward)) - origin) * direction_inv;
        let exit = min(sides.x, min(sides.y, sides.z));
        // Rounding can put a side behind the ray if the two are nearly parallel.
        let end = max(t, min(exit, tmax));

        if (cube.isSurface || !cube.isLoaded) {
            var stencil: PicoVDBStencil;
            var is_gap = !cube.isLoaded;
            if (!is_gap) {
                stencil = picovdbSampleStencil(acc, voxel);
                // The last voxels of a region read their far corners from the next one.
                is_gap = any((voxel & vec3i(127)) == vec3i(127)) && picovdbStencilIsUnknown(stencil);
            }
            if (is_gap) {
                // Skip a gap without a length, or picovdbTrace finds it again and again.
                // Rounding makes one when the ray is nearly parallel to a side.
                if (end > t) {
                    walk.result = PICOVDB_WALK_GAP;
                    walk.tmin = t;
                    walk.tmax = end;
                    return walk;
                }
            } else {
                // The ray's own direction, or one along a flat face ends up inside of it.
                let local = clamp(origin + (ray.direction * t) - vec3f(voxel), vec3f(0.0), vec3f(1.0));
                if (t * ray.spread >= 0.5) {
                    // The voxel is not wider than a pixel, so where it starts is close enough.
                    walk.result = PICOVDB_WALK_HIT;
                    walk.tmin = t;
                    walk.normal = picovdbTrilinearGradient(local, stencil);
                    return walk;
                }
                let hit = picovdbVoxelIntersect(local, ray.direction, end - t, stencil);
                if (hit.hit) {
                    walk.result = PICOVDB_WALK_HIT;
                    walk.tmin = t + hit.t;
                    walk.normal = hit.normal;
                    return walk;
                }
            }
        }
        // Not exit >= tmax, so that NaN also ends the walk.
        if (!(exit < tmax)) { break; }

        // Cross the nearest side. The clamp keeps rounding from moving the ray out of
        // the cube along the other two axes.
        t = max(t, exit); // end has the same value, but is slower on an Apple GPU
        let along = clamp(vec3i(floor(origin + (direction * t))), low, low + cube.size - 1);
        let is_x = sides.x == exit;
        let is_y = !is_x && sides.y == exit;
        voxel = select(along, select(low - 1, low + cube.size, is_forward), vec3<bool>(is_x, is_y, !is_x && !is_y));
    }
    return walk;
}
