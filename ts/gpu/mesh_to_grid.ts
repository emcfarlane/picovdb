// Host side of wgsl/mesh_to_grid.wgsl. Bins triangles into the leaf
// blocks their dilated bounds touch, producing the sorted pair list and
// the deduplicated leaf table, all kept on the GPU.

import binWgsl from '../../wgsl/mesh_to_grid.wgsl' with { type: 'text' };
import { createU32Buffer, readBackTotals, type Scratch } from './device.ts';
import { Kernels, indexWgsl, submitPass } from './kernels.ts';
import { Sorter } from './radix_sort.ts';

export interface BinOptions {
  /** World units per voxel. */
  voxelSize: number;
  /** Narrow band half width in voxels. */
  halfWidth: number;
  /**
   * Leaf space bounds override so several grids share one key space, as
   * merging requires. Compute with leafBounds over a combined mesh.
   */
  bounds?: { leafMin: [number, number, number]; leafMax: [number, number, number] };
}

export interface BinResult {
  /** Index space vertex positions as xyz triples. */
  pointsIndex: GPUBuffer;
  /** Vertex index triples as uploaded. */
  triangles: GPUBuffer;
  triangleCount: number;
  /** (leaf key, triangle index) pairs sorted by key. */
  pairKeys: GPUBuffer;
  pairTris: GPUBuffer;
  pairCount: number;
  /** Sorted deduplicated leaf keys. */
  leafKeys: GPUBuffer;
  leafCount: number;
  /** Leaf space bias. A leaf coordinate is the unpacked key plus leafMin. */
  leafMin: [number, number, number];
  /** Maximum leaf coordinate inclusive. */
  leafMax: [number, number, number];
}

export class Binner {
  readonly device: GPUDevice;
  readonly sorter: Sorter;
  private readonly kernels: Kernels;

  constructor(device: GPUDevice, sorter: Sorter = new Sorter(device)) {
    this.device = device;
    this.sorter = sorter;
    this.kernels = new Kernels(device, 'mesh_to_grid', indexWgsl + binWgsl, ['transform_points', 'count_pairs', 'emit_pairs']);
  }

  /** Bins a mesh. The result's buffers belong to scratch. */
  async bin(scratch: Scratch, points: Float32Array<ArrayBuffer>, triangles: Uint32Array<ArrayBuffer>, opts: BinOptions): Promise<BinResult> {
    if (!(opts.voxelSize > 0)) throw new Error(`voxel size ${opts.voxelSize} is not positive`);
    if (points.length % 3 !== 0 || triangles.length % 3 !== 0) throw new Error('points and triangles must hold triples');
    const pointCount = points.length / 3;
    for (const v of triangles) {
      if (v >= pointCount) throw new Error(`triangle vertex ${v} is out of range of ${pointCount} points`);
    }
    const bounds = opts.bounds ?? leafBounds(points, Math.fround(1 / opts.voxelSize), opts.halfWidth);
    const pointsWorld = scratch.own(createU32Buffer(this.device, new Uint32Array(points.buffer, points.byteOffset, points.length), 'mesh points'));
    const trianglesBuf = scratch.own(createU32Buffer(this.device, triangles, 'mesh triangles'));
    return this.binBuffers(scratch, pointsWorld, pointCount, trianglesBuf, triangles.length / 3, { ...opts, bounds });
  }

  /** Bins a mesh already on the GPU. Bounds are required since the points are not readable. */
  async binBuffers(
    scratch: Scratch,
    pointsWorld: GPUBuffer,
    pointCount: number,
    triangles: GPUBuffer,
    triangleCount: number,
    opts: BinOptions & { bounds: NonNullable<BinOptions['bounds']> }
  ): Promise<BinResult> {
    const { device, kernels } = this;
    if (triangleCount === 0) throw new Error('empty mesh');
    const { leafMin, leafMax } = opts.bounds;
    const params = scratch.uniform(32);
    device.queue.writeBuffer(params, 0, new Uint32Array([pointCount, triangleCount]));
    device.queue.writeBuffer(params, 8, new Float32Array([1 / opts.voxelSize, opts.halfWidth]));
    device.queue.writeBuffer(params, 16, new Int32Array(leafMin));

    // Pairs per triangle, scanned into write offsets. One extra entry
    // holds the total.
    const pointsIndex = scratch.storage(pointCount * 12, 'index space points');
    const counts = scratch.storage((triangleCount + 1) * 4, 'pair counts');
    submitPass(device, (pass) => {
      kernels.run(pass, 'transform_points', pointCount * 3, { 0: params, 1: pointsWorld, 2: pointsIndex });
      kernels.run(pass, 'count_pairs', triangleCount + 1, { 0: params, 2: pointsIndex, 3: triangles, 4: counts });
      this.sorter.scanner.plan(scratch, counts, triangleCount + 1).encode(pass);
    });
    const [pairCount] = await readBackTotals(device, [{ buffer: counts, index: triangleCount }]);
    if (pairCount === 0) throw new Error('no leaves touched (degenerate mesh?)');

    const pairKeys = scratch.storage(pairCount * 4, 'pair keys');
    const pairTris = scratch.storage(pairCount * 4, 'pair triangles');
    submitPass(device, (pass) => {
      kernels.run(pass, 'emit_pairs', triangleCount, { 0: params, 2: pointsIndex, 3: triangles, 4: counts, 5: pairKeys, 6: pairTris });
    });
    const { keys, count } = await this.sorter.unique(pairKeys, pairCount, pairTris);
    return { pointsIndex, triangles, triangleCount, pairKeys, pairTris, pairCount, leafKeys: scratch.own(keys), leafCount: count, leafMin, leafMax };
  }
}

/** Leaf coordinate bounds over all dilated vertices, f32 exact to the GPU math. */
export function leafBounds(
  points: Float32Array,
  invVoxelSize: number,
  halfWidth: number
): { leafMin: [number, number, number]; leafMax: [number, number, number] } {
  const min = [Infinity, Infinity, Infinity];
  const max = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < points.length; i += 3) {
    for (let axis = 0; axis < 3; axis++) {
      const p = Math.fround(points[i + axis] * invVoxelSize);
      if (!Number.isFinite(p)) throw new Error(`vertex ${i / 3} is not finite`);
      if (p < min[axis]) min[axis] = p;
      if (p > max[axis]) max[axis] = p;
    }
  }
  const lo: number[] = [];
  const hi: number[] = [];
  for (let axis = 0; axis < 3; axis++) {
    const loLeaf = Math.ceil(Math.fround(min[axis] - halfWidth)) >> 3;
    const hiLeaf = Math.floor(Math.fround(max[axis] + halfWidth)) >> 3;
    if (hiLeaf - loLeaf >= 1024) {
      throw new Error(`grid exceeds 1024 leaves on axis ${axis}: ${loLeaf}..${hiLeaf}`);
    }
    lo.push(loLeaf);
    hi.push(hiLeaf);
  }
  return { leafMin: lo as [number, number, number], leafMax: hi as [number, number, number] };
}
