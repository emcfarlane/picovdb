// Moves the surface of a grid out or in, as src/grown.zig does. Goes after
// picovdb.wgsl, fill.wgsl and fill_nearest.wgsl. Runs load, makeDisks, lookDown,
// passFirst, then passOdd and passEven in turn, and finish.
//
// A thing is a disk on the surface, and has the number of the voxel that made it.

struct Disk {
    // It counts from its voxel.
    center: vec3f,
    // Below 0 if the voxel has none.
    radius: f32,
    normal: vec3f,
    pad: f32,
}

// The distances of the grid.
@group(0) @binding(8) var<storage, read_write> before: array<f32>;
@group(0) @binding(9) var<storage, read_write> disks: array<Disk>;

// These are explained in grown.zig.
const SLACK = vec2f(-0.25, 0.05);
const NEARER = 0.6;
const WIDEST = 0.6;
const FLAT = 0.05;
const STEEP = vec2f(0.03, 0.2);

@compute @workgroup_size(256)
fn load(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) id: u32) {
    let l = leafOf(wid);
    if (l >= batch.leafCount) { return; }
    var acc: PicoVDBReadAccessor;
    picovdbReadAccessorInit(&acc, batch.grid);
    for (var n = id * 2u; n < id * 2u + 2u; n++) {
        let found = picovdbReadAccessorGetLevelIndex(&acc, leaves[l].origin + localOf(n));
        before[l * 512u + n] = picovdbGetValue(batch.grid, found.index);
    }
}

fn valueAt(l: u32, at: vec3i) -> f32 {
    let voxel = voxelAt(l, at);
    if (voxel == FILL_OUTSIDE) { return batch.band; }
    if (voxel == FILL_INSIDE) { return -batch.band; }
    return before[voxel];
}

// The values below and above a voxel on an axis.
fn pairAt(l: u32, at: vec3i, axis: u32) -> vec2f {
    var step = vec3i(0);
    step[axis] = 1;
    return vec2f(valueAt(l, at - step), valueAt(l, at + step));
}

struct Measured {
    // The square of how far the disk is.
    distance: f32,
    // The way from its middle, along it, to below the point, and how far that is.
    along: vec3f,
    side: f32,
}

// The way is from the middle of the disk to a point.
fn measure(disk: Disk, way: vec3f) -> Measured {
    let height = dot(way, disk.normal);
    let along = way - disk.normal * height;
    let side = length(along);
    let past = max(side - disk.radius, 0.0);
    return Measured(height * height + past * past, along, side);
}

fn measureFrom(l: u32, at: vec3i, thing: u32) -> Measured {
    let disk = disks[thing];
    return measure(disk, wayFrom(thing, l, at) - disk.center);
}

// Of disks that are as near the one whose middle is nearer counts.
fn squareOf(measured: Measured) -> f32 {
    return measured.distance + measured.side * measured.side * 0.05;
}

fn squareTo(l: u32, at: vec3i, thing: u32) -> f32 {
    return squareOf(measureFrom(l, at, thing));
}

fn furthestOf(voxel: u32) -> f32 {
    return select(batch.furthestOutside, batch.furthestInside, before[voxel] < 0.0);
}

// If a distance of the grid is right, by that to the disks.
fn agrees(distance: f32, measured: f32) -> bool {
    return distance < batch.band && distance >= measured + SLACK.x && distance <= measured + SLACK.y;
}

@compute @workgroup_size(256)
fn makeDisks(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) id: u32) {
    let l = leafOf(wid);
    if (l >= batch.leafCount) { return; }
    for (var n = id * 2u; n < id * 2u + 2u; n++) {
        let voxel = l * 512u + n;
        things[voxel] = NO_THING;
        distances[voxel] = FILL_FAR;
        let disk = diskOf(l, localOf(n), before[voxel]);
        disks[voxel].radius = -1.0;
        if (disk.radius < 0.0) { continue; }
        let distance = squareOf(measure(disk, -disk.center));
        if (distance > furthestOf(voxel)) { continue; }
        disks[voxel] = disk;
        things[voxel] = voxel;
        distances[voxel] = distance;
    }
}

// The disk of a voxel with the surface between it and one of the six next to it,
// or near an edge that these don't get to.
fn diskOf(l: u32, at: vec3i, value: f32) -> Disk {
    let none = Disk(vec3f(0.0), -1.0, vec3f(0.0), 0.0);
    let isInside = value < 0.0;
    // How far the nearest of the six lines to other voxels goes to the surface, and
    // which way it leads.
    var along = 2.0;
    var way = vec3f(0.0);
    var bend = 0.0;
    var pairs: array<vec2f, 3>;
    var slope: vec3f;
    for (var axis = 0u; axis < 3u; axis++) {
        let pair = pairAt(l, at, axis);
        for (var side = 0u; side < 2u; side++) {
            let other = pair[side];
            bend += other - value;
            if (isInside == (other < 0.0)) { continue; }
            let to = value / (value - other);
            if (to >= along) { continue; }
            along = to;
            way = vec3f(0.0);
            way[axis] = f32(side) * 2.0 - 1.0;
        }
        slope[axis] = (pair.y - pair.x) * 0.5;
        pairs[axis] = pair;
    }
    var steepness = dot(slope, slope);
    let isNear = abs(value) <= 1.0;
    let isNext = along <= NEARER;
    let isSharp = isNear && !isNext && abs(bend) > 1.0 && steepness > 0.4;
    if (!isNext && !isSharp) { return none; }

    if (isNext && abs(steepness - 1.0) > STEEP.x) {
        slope = lookToOneSide(value, pairs, slope);
        steepness = dot(slope, slope);
    }
    // In a thin wall or a corner the slope says nothing. The point on the line is on
    // the surface for sure.
    let isSmooth = isNear && isNext && abs(steepness - 1.0) < STEEP.y;
    let unit = slope / sqrt(max(steepness, 1e-6));
    if (!isSmooth && !isSharp) { return Disk(way * along, 0.0, vec3f(0.0), 0.0); }
    let center = unit * -value;
    if (!isSmooth) {
        if (!isCrossed(l, at + select(vec3i(-1), vec3i(0), center >= vec3f(0.0)))) { return none; }
        return Disk(center, 0.0, vec3f(0.0), 0.0);
    }
    // The bend is how round it is, over both ways along the surface.
    let widest = min(WIDEST, sqrt(2.0 * FLAT / max(abs(bend), 1e-3)));
    return Disk(center, untilEdge(value, pairs, unit, widest), unit, 0.0);
}

// Next to an edge some neighbors of a voxel are off the other side of it. Takes the
// slope from those that together make it 1.
fn lookToOneSide(value: f32, pairs: array<vec2f, 3>, slope: vec3f) -> vec3f {
    var best = slope;
    var least = abs(dot(slope, slope) - 1.0) - 0.01; // only for a better one
    for (var sides = 0u; sides < 8u; sides++) {
        var parts: vec3f;
        for (var axis = 0u; axis < 3u; axis++) {
            parts[axis] = select(value - pairs[axis].x, pairs[axis].y - value, ((sides >> axis) & 1u) == 1u);
        }
        let off = abs(dot(parts, parts) - 1.0);
        if (off < least) {
            least = off;
            best = parts;
        }
    }
    return best;
}

// How wide a disk can be. No part of the surface is nearer to the voxels next to
// its own than their distances say.
fn untilEdge(value: f32, pairs: array<vec2f, 3>, unit: vec3f, widest: f32) -> f32 {
    var radius = widest;
    for (var axis = 0u; axis < 3u; axis++) {
        // How far the two are from the middle of the disk, along it.
        let away = sqrt(max(1.0 - unit[axis] * unit[axis], 0.0));
        for (var side = 0u; side < 2u; side++) {
            let other = pairs[axis][side];
            let height = value + unit[axis] * (f32(side) * 2.0 - 1.0);
            let distance = max(abs(other) - FLAT, 0.0);
            if ((other < 0.0) == (height < 0.0)) {
                let past = distance * distance - height * height;
                if (past > 0.0) { radius = min(radius, max(away - sqrt(past), 0.0)); }
            } else if (distance > 0.0) {
                // It isn't on the side of the disk that it should be on, so the
                // surface ends before it.
                radius = min(radius, max(away * value / (value - other), 0.0));
            }
        }
    }
    return radius;
}

// If the surface passes through a cell, from its first voxel.
fn isCrossed(l: u32, first: vec3i) -> bool {
    var count = 0u;
    for (var i = 0u; i < 8u; i++) {
        count += u32(valueAt(l, first + vec3i(vec3u(i >> 2u, (i >> 1u) & 1u, i & 1u))) < 0.0);
    }
    return count != 0u && count != 8u;
}

// Finds the voxels whose distance is right, and gives each a disk that is about the
// nearest one.
@compute @workgroup_size(256)
fn lookDown(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) id: u32) {
    let l = leafOf(wid);
    if (l >= batch.leafCount) { return; }
    for (var n = id * 2u; n < id * 2u + 2u; n++) {
        let voxel = l * 512u + n;
        let hasOwn = disks[voxel].radius >= 0.0;
        if (hasOwn) { things[voxel] = voxel | IS_NEW; }
        let value = before[voxel];
        let size = abs(value);
        // The disks of those further away are past the leaves next to this one.
        if (size >= min(batch.band, 7.0) || size * size > furthestOf(voxel)) { continue; }
        let at = localOf(n);
        let thing = select(diskBelow(l, at, value), voxel, hasOwn);
        if (thing == NO_THING) { continue; }
        let measured = sqrt(measureFrom(l, at, thing).distance);
        if (!agrees(size, measured)) { continue; }
        things[voxel] = thing | IS_EXACT | IS_NEW;
        if (!hasOwn) { distances[voxel] = measured * measured; }
    }
}

// The disk of a voxel next to the point of the surface that is nearest to another
// one.
fn diskBelow(l: u32, at: vec3i, value: f32) -> u32 {
    var slope: vec3f;
    for (var axis = 0u; axis < 3u; axis++) {
        // Past the band there is no distance, so only the other side counts.
        let pair = pairAt(l, at, axis);
        let isDown = abs(pair.x) < batch.band;
        let isUp = abs(pair.y) < batch.band;
        let low = select(select(0.0, pair.y - value, isUp), value - pair.x, isDown);
        let high = select(select(0.0, value - pair.x, isDown), pair.y - value, isUp);
        slope[axis] = low + high;
    }
    let point = vec3f(at) - slope * (value / max(length(slope), 1e-6));
    let low = floor(point);
    let isHigh = vec3u(point - low >= vec3f(0.5));
    let closest = (isHigh.x << 2u) | (isHigh.y << 1u) | isHigh.z;
    for (var n = 0u; n < 8u; n++) {
        let corner = closest ^ n;
        let voxel = voxelAt(l, vec3i(low) + vec3i(vec3u(corner >> 2u, (corner >> 1u) & 1u, corner & 1u)));
        if (voxel < FILL_INSIDE && disks[voxel].radius >= 0.0) { return voxel; }
    }
    return NO_THING;
}

@compute @workgroup_size(256)
fn finish(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) id: u32) {
    let l = leafOf(wid);
    if (l >= batch.resultCount) { return; }
    for (var n = id * 2u; n < id * 2u + 2u; n++) {
        let voxel = l * 512u + n;
        let value = before[voxel];
        var distance = abs(value);
        if ((things[voxel] & IS_EXACT) == 0u) {
            let measured = nearestFrom(l, localOf(n), things[voxel] & THING);
            if (!agrees(distance, measured)) { distance = measured; }
        }
        distances[voxel] = clamp(select(distance, -distance, value < 0.0) - batch.amount, -batch.limit, batch.limit);
    }
}

// How far a voxel is from its disk, and from those next to the point of the edge
// that is the nearest one of it.
fn nearestFrom(l: u32, at: vec3i, thing: u32) -> f32 {
    if (thing == NO_THING) { return FILL_FAR; }
    let measured = measureFrom(l, at, thing);
    let radius = disks[thing].radius;
    var least = measured.distance;
    if (measured.side > radius) {
        let edge = disks[thing].center + measured.along * (radius / max(measured.side, 1e-6));
        let low = vec3i(floor(vec3f(localOf(thing & 511u)) + edge));
        for (var n = 0u; n < 8u; n++) {
            let voxel = voxelAt(thing >> 9u, low + vec3i(vec3u(n >> 2u, (n >> 1u) & 1u, n & 1u)));
            if (voxel >= FILL_INSIDE) { continue; }
            let other = things[voxel] & THING;
            if (other != NO_THING) { least = min(least, measureFrom(l, at, other).distance); }
        }
    }
    return sqrt(least);
}
