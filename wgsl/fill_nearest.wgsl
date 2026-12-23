// Finds which of many things is nearest to each voxel, as src/nearest.zig does.
// The voxels next to them know theirs. Those further out try the things of the
// voxels next to them. A pass is for the voxels of one parity of x + y + z, and
// those next to them have the other one. So nothing that it reads changes.
//
// A kernel has two functions for it: squareTo(l, at, thing) gives the square of how
// far a thing is from a voxel, and furthestOf(voxel) the most that it may be.

// The nearest thing of each voxel, and the square of how far it is.
@group(0) @binding(10) var<storage, read_write> things: array<u32>;
@group(0) @binding(11) var<storage, read_write> distances: array<f32>;

const THING = 0x3fffffffu;
const NO_THING = THING;
// Its distance is right for sure.
const IS_EXACT = 0x40000000u;
// The voxel got it since the last pass for the other parity.
const IS_NEW = 0x80000000u;

fn passOn(l: u32, id: u32, parity: u32, keeps: u32) {
    if (l >= batch.leafCount) { return; }
    let at = vec3u(id >> 5u, (id >> 2u) & 7u, ((id & 3u) << 1u) | (((id >> 5u) + (id >> 2u) + parity) & 1u));
    let n = (at.x << 6u) | (at.y << 3u) | at.z;
    let voxel = l * 512u + n;
    let was = things[voxel];
    var nearest = was & THING;
    var least = distances[voxel];
    var flags = was & (IS_EXACT | keeps);
    if ((was & IS_EXACT) == 0u) {
        for (var side = 0u; side < 6u; side++) {
            let step = 64u >> ((side >> 1u) * 3u);
            let isUp = (side & 1u) == 1u;
            var other = select(voxel - step, voxel + step, isUp);
            let away = vec3u(9u, 3u, 1u)[side >> 1u];
            if (at[side >> 1u] == select(0u, 7u, isUp)) {
                let near = leaves[l].around[select(13u - away, 13u + away, isUp)];
                if (near >= FILL_INSIDE) { continue; }
                other = near * 512u + select(n + 7u * step, n - 7u * step, isUp);
            }
            let found = things[other];
            let thing = found & THING;
            if ((found & IS_NEW) == 0u || thing == nearest) { continue; }
            let distance = squareTo(l, vec3i(at), thing);
            if (distance >= least || distance > furthestOf(voxel)) { continue; }
            least = distance;
            nearest = thing;
            flags = IS_NEW;
        }
    }
    things[voxel] = nearest | flags;
    distances[voxel] = least;
}

// The first pass is one for even voxels. Both kinds have new things before it.
@compute @workgroup_size(256)
fn passFirst(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) id: u32) {
    passOn(leafOf(wid), id, 0u, IS_NEW);
}

@compute @workgroup_size(256)
fn passOdd(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) id: u32) {
    passOn(leafOf(wid), id, 1u, 0u);
}

@compute @workgroup_size(256)
fn passEven(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) id: u32) {
    passOn(leafOf(wid), id, 0u, 0u);
}
