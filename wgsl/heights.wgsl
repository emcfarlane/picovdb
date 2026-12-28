// Traces grids of the kind PICOVDB_KIND_HEIGHT. Put it after picovdbWgsl. A shader that includes this
// file also declares these two textures, which PicoVDBTextures makes:
//
//@group(0) @binding(9) var picovdb_heights: texture_2d_array<u32>;
//@group(0) @binding(10) var picovdb_tops: texture_2d_array<u32>;
//
// The ground is solid from its surface down to the bottom of its box. A cell lies between four
// columns, and its surface is the bilinear patch between their heights. Heights are in voxels of the
// full resolution in every level: valueMin + stored * valueScale.
//
// A tile is 128 x 128 cells of one level. A height grid has no nodes. Its record says where its table
// starts, as a word of picovdb_buffer, in upperStart, and upperCount is 0. The table has two words for
// each tile in the bounds of the level, row by row: the page of the tile, or PICOVDB_INVALID_INDEX if
// it isn't loaded or isn't in the file, then its lowest height and, in the high half, its highest.
//
// picovdb_heights has the stored heights of a page: 131 x 131 texels, for the columns -1 to 129 of the
// tile. picovdb_tops has 64 x 64 texels for the same page, and 6 mips: the highest height of each
// block of 2, 4 ... 64 cells, with the columns on all of its sides. Both have 16 pages in a row, and
// 16 rows in a layer.

const PICOVDB_PAGE_COLUMNS = 131u;

// Where a page is in the textures: how many pages across and down, and the layer. To divide by a number
// of pages that isn't a constant makes rays 15% slower on an Apple GPU.
fn picovdbHeightPage(page: u32) -> vec3u {
    return vec3u(page & 15u, (page >> 4u) & 15u, page >> 8u);
}

// The place in the table of the tile that has a cell of this level.
fn picovdbHeightTile(grid: u32, cell: vec2i) -> u32 {
    let first = picovdb_grids[grid].boundsMin.xz >> vec2u(7u);
    let last = picovdb_grids[grid].boundsMax.xz >> vec2u(7u);
    let tile = (cell >> vec2u(7u)) - first;
    return picovdb_grids[grid].upperStart + (2u * u32((tile.y * (last.x - first.x + 1)) + tile.x));
}

// The stored height of a column of a page. local is from -1 to 129.
fn picovdbHeightLoad(place: vec3u, local: vec2i) -> f32 {
    return f32(textureLoad(picovdb_heights, vec2i(place.xy * PICOVDB_PAGE_COLUMNS) + local + 1, place.z, 0).r);
}

// Where a ray meets the patch of a cell. h has the heights of its corners: at 0, along x, along z, and
// along both. start is where the ray starts: x and z in cells from the first corner, y is its height.
// Returns the distance from there, 0 if it starts below the patch, or -1 if it doesn't meet it.
fn picovdbHeightCell(h: vec4f, start: vec3f, direction: vec3f) -> f32 {
    let along_x = h.y - h.x;
    let along_z = h.z - h.x;
    let twist = h.w - h.y - h.z + h.x;
    let c0 = start.y - (h.x + (start.x * along_x) + (start.z * along_z) + (start.x * start.z * twist));
    if (c0 <= 0.0) { return 0.0; }
    let c1 = direction.y - ((direction.x * along_x) + (direction.z * along_z) + (((start.x * direction.z) + (start.z * direction.x)) * twist));
    let c2 = -direction.x * direction.z * twist;
    let root = (c1 * c1) - (4.0 * c2 * c0);
    if (root < 0.0) { return -1.0; }
    let r = -0.5 * (c1 + select(-sqrt(root), sqrt(root), c1 >= 0.0));
    let a = c0 / r;
    let b = select(-1.0, r / c2, abs(c2) > 1e-12);
    return select(max(a, b), min(a, b), min(a, b) >= 0.0);
}

// The first height that a ray meets. It picks levels as picovdbTrace does, and crosses a tile that isn't
// loaded in the next coarser level. All tiles of the coarsest level have to be loaded.
//
// Two levels don't meet exactly, and neither do the sides of the box have a surface of their own. So a
// ray that enters a cell below its surface hits there, which closes both. So does one that starts there.
fn picovdbTraceHeights(grid: u32, ray: PicoVDBRay) -> PicoVDBHit {
    var hit = PicoVDBHit(false, ray.tmax, vec3f(0.0), PicoVDBLevel(grid, 1.0), 0u, vec3i(0));
    let origin = ray.origin;
    // Avoids a division by 0. The sides along such an axis are far away.
    let direction = select(ray.direction, vec3f(1e-20), ray.direction == vec3f(0.0));
    let direction_inv = 1.0 / direction;
    let is_forward = direction.xz > vec2f(0.0);
    let bounds_min = vec3f(picovdb_grids[grid].boundsMin);
    let bounds_max = vec3f(picovdb_grids[grid].boundsMax + vec3i(1));
    let base = picovdb_grids[grid].valueMin;
    let step = picovdb_grids[grid].valueScale;
    var t = ray.tmin;
    // Nothing is left of a ray with a NaN. The loop can't stop one, as an Apple GPU takes !(a < b) for a >= b.
    var tmax = select(-1.0, ray.tmax, all(abs(origin + direction) < vec3f(1e30)));
    if (!picovdbClipRay(bounds_min, bounds_max, origin, &t, direction_inv, &tmax)) { return hit; }
    let entry = t;
    // The numbers that the ray has to deal with are at least so large, which says how far rounding is off.
    let reach = max(100.0, max(abs(origin.x), abs(origin.z)));

    var level = hit.level;
    var limit = t; // how far along the ray to read this level
    var cell = vec2i(0); // of the level
    var page = PICOVDB_INVALID_INDEX;
    var place = vec3u(0u); // of the page
    var top = 0u; // the highest height of the tile
    var bits = 7u; // the ray is in a block of 2^bits cells along each side. 7 is the whole tile
    var find = 2u; // 2 to pick a level first, 1 for another tile of this level, 0 to go on in the tile
    var corners = vec4f(0.0); // the heights at the corners of the cell that was hit
    for (var i = 0; i < PICOVDB_WALK_STEPS; i++) {
        hit.steps += 1u;
        if (find != 0u) {
            if (find == 2u) {
                level = picovdbGetLevel(grid, ray.width + (t * ray.spread));
                limit = min(tmax, picovdbGetLevelEnd(level, ray, t));
                cell = clamp(vec2i(floor((origin.xz + (direction.xz * t)) / level.scale)), picovdb_grids[level.grid].boundsMin.xz, picovdb_grids[level.grid].boundsMax.xz);
            } else if (any(cell < picovdb_grids[level.grid].boundsMin.xz) || any(cell > picovdb_grids[level.grid].boundsMax.xz)) {
                // Rounding can put the side of the ground before tmax. The table has no tiles there.
                break;
            }
            find = 0u;
            bits = 7u;
            loop {
                let at = picovdbHeightTile(level.grid, cell);
                page = picovdb_buffer[at];
                top = picovdb_buffer[at + 1u] >> 16u;
                let coarser = picovdb_grids[level.grid].coarser;
                if (page != PICOVDB_INVALID_INDEX || coarser == PICOVDB_INVALID_INDEX) { break; }
                // Up to the side of this tile only, then the ray comes back to the level of its pixel.
                let low = cell & vec2i(-128);
                let sides = ((vec2f(select(low, low + 128, is_forward)) * level.scale) - origin.xz) * direction_inv.xz;
                limit = min(limit, max(t, min(sides.x, sides.y)));
                level = PicoVDBLevel(coarser, level.scale * 2.0);
                cell = cell >> vec2u(1u);
            }
            place = picovdbHeightPage(page);
        }
        let size = i32(1u << bits);
        let low = cell & vec2i(-size);
        let sides = ((vec2f(select(low, low + size, is_forward)) * level.scale) - origin.xz) * direction_inv.xz;
        let leave = min(sides.x, sides.y);
        let exit = min(leave, limit);
        let lowest = origin.y + min(direction.y * t, direction.y * exit); // of the ray in the block
        let local = cell & vec2i(127);
        if (page != PICOVDB_INVALID_INDEX) {
            if (bits == 0u) {
                let h = base + (step * vec4f(
                    picovdbHeightLoad(place, local),
                    picovdbHeightLoad(place, local + vec2i(1, 0)),
                    picovdbHeightLoad(place, local + vec2i(0, 1)),
                    picovdbHeightLoad(place, local + vec2i(1, 1))));
                if (lowest <= max(max(h.x, h.y), max(h.z, h.w))) {
                    let start = vec3f((origin.x + (direction.x * t)) / level.scale - f32(cell.x), origin.y + (direction.y * t), (origin.z + (direction.z * t)) / level.scale - f32(cell.y));
                    let per_cell = vec3f(direction.x / level.scale, direction.y, direction.z / level.scale);
                    let distance = picovdbHeightCell(h, start, per_cell);
                    if (distance >= 0.0 && t + distance <= exit) {
                        corners = h;
                        hit.hit = true;
                        hit.distance = t + distance;
                        break;
                    }
                }
            } else {
                if (bits < 7u) {
                    top = textureLoad(picovdb_tops, vec2i(place.xy * (128u >> bits)) + (local >> vec2u(bits)), place.z, bits - 1u).r;
                }
                if (lowest <= base + (f32(top) * step)) {
                    bits -= 1u;
                    continue;
                }
            }
        }
        if (leave >= limit) {
            // A little further, so that rounding doesn't leave it in the same cell.
            t = limit + (1e-6 * max(limit, reach));
            if (t >= tmax) { break; }
            find = 2u;
            continue;
        }
        // Cross the nearest side. The clamp keeps rounding from moving the ray out of the block along
        // the other axis.
        t = max(t, leave);
        let along = clamp(vec2i(floor((origin.xz + (direction.xz * t)) / level.scale)), low, low + size - 1);
        let is_x = sides.x <= sides.y;
        let next = select(along, select(low - 1, low + size, is_forward), vec2<bool>(is_x, !is_x));
        if (any((next >> vec2u(7u)) != (cell >> vec2u(7u)))) {
            find = 1u;
        } else if (any((next >> vec2u(bits + 1u)) != (cell >> vec2u(bits + 1u)))) {
            bits += 1u;
        }
        cell = next;
    }
    // Work out the rest here. In the loop, it makes rays 2% slower on an Apple GPU.
    if (hit.hit) {
        let at = origin + (direction * hit.distance);
        let f = (at.xz / level.scale) - vec2f(cell);
        let twist = corners.w - corners.y - corners.z + corners.x;
        hit.normal = vec3f(-(corners.y - corners.x + (f.y * twist)) / level.scale, 1.0, -(corners.z - corners.x + (f.x * twist)) / level.scale);
        hit.level = level;
        hit.voxel = vec3i(cell.x, i32(floor(at.y)), cell.y);
    }
    // On a side or the bottom of the box, which the ray entered below the surface.
    if (hit.hit && hit.distance == entry && entry > ray.tmin) {
        let near = min((bounds_min - origin) * direction_inv, (bounds_max - origin) * direction_inv);
        hit.normal = select(vec3f(0.0), -sign(direction), near == vec3f(entry));
    }
    return hit;
}

// The normal to shade a hit with, not normalized. hit.normal jumps from cell to cell. This one is smooth:
// the slope at each corner of the cell, over the columns around it, blended by how near the corners are.
// It fades in as a cell gets from 2 to 4 pixels wide, as picovdbHitNormal does.
fn picovdbHeightNormal(ray: PicoVDBRay, hit: PicoVDBHit) -> vec3f {
    let pixel = (ray.width + (hit.distance * ray.spread)) / hit.level.scale;
    // The sides and the bottom of the ground are flat.
    if (!hit.hit || pixel >= 0.5 || hit.normal.y <= 0.0) { return hit.normal; }
    let cell = hit.voxel.xz;
    let place = picovdbHeightPage(picovdb_buffer[picovdbHeightTile(hit.level.grid, cell)]);
    let local = cell & vec2i(127);
    let f = clamp(((ray.origin.xz + (ray.direction.xz * hit.distance)) / hit.level.scale) - vec2f(cell), vec2f(0.0), vec2f(1.0));
    var slope = vec2f(0.0);
    for (var i = 0; i < 4; i++) {
        let corner = vec2i(i & 1, i >> 1u);
        let at = local + corner;
        let weight = select(1.0 - f, f, corner == vec2i(1));
        slope += weight.x * weight.y * vec2f(
            picovdbHeightLoad(place, at + vec2i(1, 0)) - picovdbHeightLoad(place, at - vec2i(1, 0)),
            picovdbHeightLoad(place, at + vec2i(0, 1)) - picovdbHeightLoad(place, at - vec2i(0, 1)));
    }
    slope *= 0.5 * picovdb_grids[hit.level.grid].valueScale / hit.level.scale;
    return mix(vec3f(-slope.x, 1.0, -slope.y), hit.normal, smoothstep(0.25, 0.5, pixel));
}
