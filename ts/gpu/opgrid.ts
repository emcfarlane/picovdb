// The op layer grid: what the GPU ops read and write between edits. It is
// the picovdb leaf level, so files load and emit without conversion.
//
//   leafKeys  sorted leaf keys
//   leaves    leaf records in the file layout: inside and band masks, per
//             word value prefixes, and the absolute value index
//   data      +hw, -hw, then the band values only
//
// Surface bits and surface bases stay zero until emission. Every leaf
// holds at least one band voxel.
//
// Kernels read voxels through the shared reader (readerWgsl) and write
// grids through the shared writer. A mark pass folds each candidate leaf's
// values into a record and a band count. The host scans the counts.
// opgrid_compact drops band-empty leaves and assigns value bases. An apply
// pass writes the band values into their slots.

import { PICOVDB_LEAF_SIZE } from '../picovdb.ts';
import { Scratch, createStorage, readBackTotals } from './device.ts';
import { indexWgsl, submitCopies, submitPass, type Bindings, type Kernels } from './kernels.ts';
import type { Scanner } from './scan.ts';

export const LEAF_U32 = PICOVDB_LEAF_SIZE / 4;

export interface OpGrid {
  /** Sorted leaf keys, 10 bits per axis relative to leafMin. */
  leafKeys: GPUBuffer;
  /** Leaf records in the picovdb leaf layout, in key order. */
  leaves: GPUBuffer;
  /** f32 bits: +half width, -half width, then the band values by leaf and bit order. */
  data: GPUBuffer;
  leafCount: number;
  activeVoxels: number;
  leafMin: [number, number, number];
  /** Maximum leaf coordinate inclusive. */
  leafMax: [number, number, number];
}

export function emptyOpGrid(device: GPUDevice, leafMin: [number, number, number] = [0, 0, 0], leafMax: [number, number, number] = [0, 0, 0]): OpGrid {
  const placeholder = (label: string) => createStorage(device, 0, label);
  return { leafKeys: placeholder('empty keys'), leaves: placeholder('empty leaves'), data: placeholder('empty data'), leafCount: 0, activeVoxels: 0, leafMin, leafMax };
}

export function copyOpGrid(device: GPUDevice, grid: OpGrid): OpGrid {
  if (grid.leafCount === 0) return emptyOpGrid(device, grid.leafMin, grid.leafMax);
  const sizes = { leafKeys: grid.leafCount * 4, leaves: grid.leafCount * LEAF_U32 * 4, data: (2 + grid.activeVoxels) * 4 };
  const leafKeys = createStorage(device, sizes.leafKeys, 'leaf keys');
  const leaves = createStorage(device, sizes.leaves, 'leaves');
  const data = createStorage(device, sizes.data, 'values');
  submitCopies(device, [
    [grid.leafKeys, leafKeys, 0, sizes.leafKeys],
    [grid.leaves, leaves, 0, sizes.leaves],
    [grid.data, data, 0, sizes.data],
  ]);
  return { ...grid, leafKeys, leaves, data };
}

export function destroyOpGrid(grid: OpGrid): void {
  grid.leafKeys.destroy();
  grid.leaves.destroy();
  grid.data.destroy();
}

/** Prelude of the op grid kernels: indexing, the leaf layout, and the writer. Kernels must declare params.half_width. */
export const preludeWgsl = indexWgsl + /* wgsl */ `
const NOT_FOUND: u32 = 0xffffffffu;
const LEAF_U32: u32 = ${LEAF_U32}u;

// Writer bindings. w_counts and w_kept have one extra entry for the scan
// totals.
@group(0) @binding(40) var<storage, read> w_cand_keys: array<u32>;
@group(0) @binding(41) var<storage, read_write> w_cand_leaves: array<u32>;
@group(0) @binding(42) var<storage, read_write> w_counts: array<u32>; // band counts, then their exclusive scan
@group(0) @binding(43) var<storage, read_write> w_kept: array<u32>; // kept flags, then their exclusive scan
@group(0) @binding(44) var<storage, read_write> w_keys: array<u32>;
@group(0) @binding(45) var<storage, read_write> w_leaves: array<u32>;
@group(0) @binding(46) var<storage, read_write> w_data: array<u32>;

// Writes the extra entries. Returns true when i is past the candidates.
fn markSentinel(i: u32, cand: u32) -> bool {
    if (i == cand) {
        w_counts[i] = 0u;
        w_kept[i] = 0u;
    }
    return i >= cand;
}

// Folds the values of candidate leaf i into its record, one word per 32
// voxels. Call in voxel order.
struct LeafAcc {
    band: u32,
    inside: u32,
    local: u32,
    count: u32,
}

fn accPush(acc: ptr<function, LeafAcc>, i: u32, n: u32, v: f32) {
    let bit = 1u << (n & 31u);
    if (abs(v) < params.half_width) {
        (*acc).band = (*acc).band | bit;
    }
    if (v < 0.0) {
        (*acc).inside = (*acc).inside | bit;
    }
    if ((n & 31u) == 31u) {
        let e = (i * LEAF_U32) + 4u + ((n >> 5u) * 3u);
        w_cand_leaves[e] = (*acc).inside & ~(*acc).band;
        w_cand_leaves[e + 1u] = (*acc).band;
        w_cand_leaves[e + 2u] = (*acc).local;
        let c = countOneBits((*acc).band);
        (*acc).local = (*acc).local + c;
        (*acc).count = (*acc).count + c;
        (*acc).band = 0u;
        (*acc).inside = 0u;
    }
}

fn accFinish(acc: ptr<function, LeafAcc>, i: u32) {
    for (var k = 0u; k < 4u; k = k + 1u) {
        w_cand_leaves[(i * LEAF_U32) + k] = 0u;
    }
    w_counts[i] = (*acc).count;
    w_kept[i] = select(0u, 1u, (*acc).count > 0u);
}

// Band mask word w of output leaf j.
fn bandWord(j: u32, w: u32) -> u32 {
    return w_leaves[(j * LEAF_U32) + 5u + (w * 3u)];
}

// Copies kept candidates to the output with their value bases.
@compute @workgroup_size(256)
fn opgrid_compact(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = globalIndex(wid, lid);
    let cand = arrayLength(&w_counts) - 1u;
    if (i >= cand || w_kept[i] == w_kept[i + 1u]) {
        return;
    }
    let j = w_kept[i];
    w_keys[j] = w_cand_keys[i];
    for (var k = 0u; k < LEAF_U32; k = k + 1u) {
        w_leaves[(j * LEAF_U32) + k] = w_cand_leaves[(i * LEAF_U32) + k];
    }
    w_leaves[(j * LEAF_U32) + 2u] = 2u + w_counts[i];
}
`;

/**
 * Reader of a grid bound as {p}_keys, {p}_leaves, {p}_data with count
 * leaves. {p}_valueAt gives the value at any relative voxel: the stored
 * band value, or the implicit background of the inside bit. Leafless
 * space takes the sign of the nearest leaf in its column, and a column
 * with no leaves is outside. This matches the CPU converter.
 */
export function readerWgsl(p: string, count: string): string {
  return /* wgsl */ `
fn ${p}_find(key: u32) -> u32 {
    var lo = 0u;
    var hi = ${count};
    while (lo < hi) {
        let mid = (lo + hi) >> 1u;
        if (${p}_keys[mid] < key) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    if (lo < ${count} && ${p}_keys[lo] == key) {
        return lo;
    }
    return NOT_FOUND;
}

fn ${p}_leafValue(i: u32, n: u32) -> f32 {
    let e = (i * LEAF_U32) + 4u + ((n >> 5u) * 3u);
    let value = ${p}_leaves[e + 1u];
    let bit = 1u << (n & 31u);
    if ((value & bit) != 0u) {
        let d = ${p}_leaves[(i * LEAF_U32) + 2u] + (${p}_leaves[e + 2u] & 0xffffu) + countOneBits(value & (bit - 1u));
        return bitcast<f32>(${p}_data[d]);
    }
    return select(params.half_width, -params.half_width, (${p}_leaves[e] & bit) != 0u);
}

fn ${p}_valueAt(ijk: vec3<i32>) -> f32 {
    let leaf = ijk >> vec3<u32>(3u);
    if (leaf.x < 0 || leaf.x > 1023 || leaf.y < 0 || leaf.y > 1023) {
        return params.half_width;
    }
    let n = voxelOffset(ijk);
    if (leaf.z >= 0 && leaf.z <= 1023) {
        let i = ${p}_find(pack(leaf));
        if (i != NOT_FOUND) {
            return ${p}_leafValue(i, n);
        }
    }
    let col = (u32(leaf.x) << 20u) | (u32(leaf.y) << 10u);
    var lo = 0u;
    var hi = ${count};
    while (lo < hi) {
        let mid = (lo + hi) >> 1u;
        if (${p}_keys[mid] < col) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    if (lo >= ${count} || (${p}_keys[lo] & 0xfffffc00u) != col) {
        return params.half_width;
    }
    var best = lo;
    var best_d = abs(i32(${p}_keys[lo] & 0x3ffu) - leaf.z);
    var i = lo + 1u;
    while (i < ${count} && (${p}_keys[i] & 0xfffffc00u) == col) {
        let d = abs(i32(${p}_keys[i] & 0x3ffu) - leaf.z);
        if (d >= best_d) {
            break;
        }
        best = i;
        best_d = d;
        i = i + 1u;
    }
    let zloc = select(0u, 7u, i32(${p}_keys[best] & 0x3ffu) < leaf.z);
    return select(params.half_width, -params.half_width, ${p}_leafValue(best, (n & 0x1f8u) | zloc) < 0.0);
}
`;
}

/** A writer pass: its entry point, and the bindings besides the writer's own. */
export interface WriterPass {
  name: string;
  bindings: Bindings;
}

/**
 * Host side of the writer. Runs mark over the candidate leaves, drops the
 * band-empty ones, and runs apply over the rest. candKeys holds the
 * candidates that mark indexes. The caller owns the result.
 */
export async function writeOpGrid(
  kernels: Kernels,
  scanner: Scanner,
  opts: {
    candKeys: GPUBuffer;
    candCount: number;
    halfWidth: number;
    leafMin: [number, number, number];
    leafMax: [number, number, number];
    mark: WriterPass;
    apply: WriterPass;
  }
): Promise<OpGrid> {
  const { device } = kernels;
  const { candKeys, candCount, halfWidth, leafMin, leafMax, mark, apply } = opts;
  using scratch = new Scratch(device);
  const candLeaves = scratch.storage(candCount * LEAF_U32 * 4, 'candidate leaves');
  const counts = scratch.storage((candCount + 1) * 4, 'band counts');
  const kept = scratch.storage((candCount + 1) * 4, 'kept flags');
  submitPass(device, (pass) => {
    kernels.run(pass, mark.name, candCount + 1, { ...mark.bindings, 41: candLeaves, 42: counts, 43: kept });
    scanner.plan(scratch, kept, candCount + 1).encode(pass);
    scanner.plan(scratch, counts, candCount + 1).encode(pass);
  });
  const [leafCount, activeVoxels] = await readBackTotals(device, [
    { buffer: kept, index: candCount },
    { buffer: counts, index: candCount },
  ]);
  if (leafCount === 0) return emptyOpGrid(device, leafMin, leafMax);
  const leafKeys = createStorage(device, leafCount * 4, 'leaf keys');
  const leaves = createStorage(device, leafCount * LEAF_U32 * 4, 'leaves');
  const data = createStorage(device, (2 + activeVoxels) * 4, 'values');
  device.queue.writeBuffer(data, 0, new Float32Array([halfWidth, -halfWidth]));
  submitPass(device, (pass) => {
    kernels.run(pass, 'opgrid_compact', candCount, { 40: candKeys, 41: candLeaves, 42: counts, 43: kept, 44: leafKeys, 45: leaves });
    kernels.run(pass, apply.name, leafCount, { ...apply.bindings, 44: leafKeys, 45: leaves, 46: data });
  });
  return { leafKeys, leaves, data, leafCount, activeVoxels, leafMin, leafMax };
}
