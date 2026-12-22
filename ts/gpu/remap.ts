// Host side of wgsl/remap.wgsl: SDF offset, integer translation, and key
// rebasing of op layer grids.

import remapWgsl from '../../wgsl/remap.wgsl' with { type: 'text' };
import { Scratch } from './device.ts';
import { Extractor } from './extract.ts';
import { Kernels, submitPass } from './kernels.ts';
import { Binner } from './mesh_to_grid.ts';
import { colorStart, colorsWgsl, destroyOpGrid, emptyOpGrid, preludeWgsl, readerWgsl, writeOpGrid, type OpGrid } from './opgrid.ts';
import { Sorter } from './radix_sort.ts';
import { Rasterizer } from './rasterize.ts';

const OFFSET = 0;
const TRANSLATE = 1;

export class Remapper {
  readonly device: GPUDevice;
  readonly sorter: Sorter;
  private readonly kernels: Kernels;
  private readonly extractor: Extractor;
  private readonly binner: Binner;
  private readonly rasterizer: Rasterizer;

  constructor(device: GPUDevice, sorter: Sorter = new Sorter(device), binner = new Binner(device, sorter), rasterizer = new Rasterizer(device)) {
    this.device = device;
    this.sorter = sorter;
    this.binner = binner;
    this.rasterizer = rasterizer;
    this.extractor = new Extractor(device, sorter.scanner);
    this.kernels = new Kernels(device, 'remap', preludeWgsl + readerWgsl('old', 'params.old_count') + remapWgsl + colorsWgsl);
  }

  /**
   * The grid with its keys relative to a new origin. It shares the input's
   * leaves and data, and scratch owns the new keys. Every leaf must stay
   * inside 0..1023 of the new origin.
   */
  rebase(scratch: Scratch, grid: OpGrid, leafMin: [number, number, number]): OpGrid {
    const delta = grid.leafMin.map((v, a) => v - leafMin[a]);
    if (delta.every((d) => d === 0)) return grid;
    const params = this.params(scratch, { oldCount: grid.leafCount, delta });
    const leafKeys = scratch.storage(grid.leafCount * 4, 'rebased keys');
    submitPass(this.device, (pass) => this.kernels.run(pass, 'rebase', grid.leafCount, { 0: params, 1: grid.leafKeys, 5: leafKeys }));
    return { ...grid, leafKeys, leafMin };
  }

  /**
   * Offsets the level set by amount voxels. Positive grows the solid.
   * Each step extracts the old zero level set and redistances the whole
   * new band from its triangles. So the result has no seam and does not
   * depend on stored values away from the surface. Steps are at most
   * halfWidth - 1, to bound the reach. The leaf table must fit the current
   * key origin with leafMargin(amount, halfWidth) leaves of margin; rebase
   * first if it does not. A solid that shrinks away leaves an empty grid.
   * The caller owns the result.
   */
  async offset(grid: OpGrid, amount: number, halfWidth: number): Promise<OpGrid> {
    const maxStep = halfWidth - 1;
    if (!(maxStep > 0)) throw new Error('offset needs a half width above one voxel');
    if (!Number.isFinite(amount) || amount === 0) throw new Error(`offset amount ${amount} is not finite and nonzero`);
    let out = grid;
    for (let remaining = amount; remaining !== 0; ) {
      const step = Math.sign(remaining) * Math.min(Math.abs(remaining), maxStep);
      let next: OpGrid;
      try {
        next = await this.offsetStep(out, step, halfWidth);
      } finally {
        if (out !== grid) destroyOpGrid(out);
      }
      if (next.leafCount === 0) return next;
      out = next;
      remaining -= step;
    }
    const margin = Remapper.leafMargin(amount, halfWidth);
    return { ...out, leafMax: grid.leafMax.map((v) => v + margin) as [number, number, number] };
  }

  private async offsetStep(grid: OpGrid, amount: number, halfWidth: number): Promise<OpGrid> {
    using scratch = new Scratch(this.device);
    const reach = halfWidth + Math.abs(amount);
    // Distances to the old surface, in the grid's own key space.
    const mesh = await this.extractor.extract(scratch, grid, halfWidth);
    if (mesh.triangleCount === 0) return emptyOpGrid(this.device, grid.leafMin, grid.leafMax);
    const bin = await this.binner.binBuffers(scratch, mesh.points, mesh.triangleCount * 3, mesh.triangles, mesh.triangleCount, {
      voxelSize: 1,
      halfWidth: reach,
      bounds: { leafMin: [0, 0, 0], leafMax: [1023, 1023, 1023] },
    });
    const dist = this.rasterizer.rasterize(scratch, bin, { halfWidth: reach });
    // The large buffers go early.
    for (const b of [mesh.points, mesh.triangles, bin.pointsIndex, bin.pairKeys, bin.pairTris]) b.destroy();
    const params = this.params(scratch, { oldCount: grid.leafCount, newCount: bin.leafCount, mode: OFFSET, halfWidth, amount, oldColors: colorStart(grid) });
    const bindings = { 0: params, 1: grid.leafKeys, 2: grid.leaves, 5: bin.leafKeys, 6: grid.data, 9: dist };
    return await this.write(grid, halfWidth, bin.leafKeys, bin.leafCount, bindings, grid.leafMax);
  }

  /** Leaves an offset's band can reach beyond the input's leaves. */
  static leafMargin(amount: number, halfWidth: number): number {
    return Math.ceil((halfWidth + Math.abs(amount) + 1) / 8);
  }

  /**
   * Translates by whole voxels. The leaf table must fit the current key
   * origin with a leaf of margin in the direction of the shift. The caller
   * owns the result.
   */
  async translate(grid: OpGrid, shift: [number, number, number], halfWidth: number): Promise<OpGrid> {
    using scratch = new Scratch(this.device);
    // The candidates are the leaves each old leaf lands on.
    const nbLo = shift.map((s) => Math.floor(s / 8));
    const nbDims = shift.map((s, a) => Math.floor((s + 7) / 8) - nbLo[a] + 1);
    const candCount = grid.leafCount * nbDims[0] * nbDims[1] * nbDims[2];
    const params = this.params(scratch, { oldCount: grid.leafCount, mode: TRANSLATE, halfWidth, shift, nbLo, nbDims, oldColors: colorStart(grid) });
    const cand = scratch.storage(candCount * 4, 'translate candidates');
    submitPass(this.device, (pass) => this.kernels.run(pass, 'generate_candidates', candCount, { 0: params, 1: grid.leafKeys, 3: cand }));
    const { keys, count } = await this.sorter.unique(cand, candCount);
    scratch.own(keys);
    this.device.queue.writeBuffer(params, 4, new Uint32Array([count]));
    // The distance binding is in the layout of every mode.
    const bindings = { 0: params, 1: grid.leafKeys, 2: grid.leaves, 5: keys, 6: grid.data, 9: scratch.storage(4, 'no distances') };
    const leafMax = grid.leafMax.map((v, a) => v + nbLo[a] + nbDims[a] - 1) as [number, number, number];
    return await this.write(grid, halfWidth, keys, count, bindings, leafMax);
  }

  private write(grid: OpGrid, halfWidth: number, candKeys: GPUBuffer, candCount: number, bindings: Record<number, GPUBuffer>, leafMax: [number, number, number]): Promise<OpGrid> {
    return writeOpGrid(this.kernels, this.sorter.scanner, {
      candKeys,
      candCount,
      halfWidth,
      leafMin: grid.leafMin,
      leafMax,
      mark: { name: 'mark', bindings },
      apply: { name: 'apply', bindings },
      colors: grid.colorCount > 0 ? { 0: bindings[0], 1: grid.leafKeys, 2: grid.leaves, 6: grid.data } : undefined,
    });
  }

  private params(
    scratch: Scratch,
    p: {
      oldCount: number;
      newCount?: number;
      mode?: number;
      shift?: number[];
      amount?: number;
      nbLo?: number[];
      halfWidth?: number;
      nbDims?: number[];
      delta?: number[];
      oldColors?: number;
    }
  ): GPUBuffer {
    const buffer = scratch.uniform(80);
    const q = this.device.queue;
    q.writeBuffer(buffer, 0, new Uint32Array([p.oldCount, p.newCount ?? 0, p.mode ?? OFFSET]));
    q.writeBuffer(buffer, 12, new Float32Array([p.halfWidth ?? 0]));
    q.writeBuffer(buffer, 16, new Int32Array(p.shift ?? [0, 0, 0]));
    q.writeBuffer(buffer, 28, new Float32Array([p.amount ?? 0]));
    q.writeBuffer(buffer, 32, new Int32Array(p.nbLo ?? [0, 0, 0]));
    q.writeBuffer(buffer, 48, new Int32Array(p.nbDims ?? [1, 1, 1]));
    q.writeBuffer(buffer, 64, new Int32Array(p.delta ?? [0, 0, 0]));
    q.writeBuffer(buffer, 76, new Uint32Array([p.oldColors ?? 0]));
    return buffer;
  }
}
