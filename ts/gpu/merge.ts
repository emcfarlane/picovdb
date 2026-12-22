// Host side of wgsl/merge.wgsl. merge ORs two mask grids, for topology.
// mergeCsg is an SDF boolean of two op layer grids.

import mergeWgsl from '../../wgsl/merge.wgsl' with { type: 'text' };
import { Scratch, createStorage } from './device.ts';
import { Kernels, submitCopies, submitPass } from './kernels.ts';
import { colorStart, colorsWgsl, preludeWgsl, readerWgsl, writeOpGrid, type OpGrid } from './opgrid.ts';
import { Sorter } from './radix_sort.ts';

export interface MergeInput {
  leafKeys: GPUBuffer;
  masks: GPUBuffer;
  leafCount: number;
}

export type CsgOp = 'union' | 'intersect' | 'subtract';
const CSG_OPS: Record<CsgOp, number> = { union: 0, intersect: 1, subtract: 2 };

export interface CsgOptions {
  halfWidth: number;
  op?: CsgOp;
}

export interface MergeResult {
  leafKeys: GPUBuffer;
  masks: GPUBuffer;
  leafCount: number;
}

export class Merger {
  readonly device: GPUDevice;
  readonly sorter: Sorter;
  private readonly kernels: Kernels;

  constructor(device: GPUDevice, sorter: Sorter = new Sorter(device)) {
    this.device = device;
    this.sorter = sorter;
    const code = preludeWgsl + readerWgsl('a', 'params.a_count') + readerWgsl('b', 'params.b_count') + mergeWgsl + colorsWgsl;
    this.kernels = new Kernels(device, 'merge', code);
  }

  /** Topology merge: the union of the leaf tables with ORed masks. */
  async merge(a: MergeInput, b: MergeInput): Promise<MergeResult> {
    using scratch = new Scratch(this.device);
    const { keys, count } = await this.unionKeys(a, b);
    const params = this.params(scratch, a.leafCount, b.leafCount, count, 0, 0);
    const masks = createStorage(this.device, count * 16 * 4, 'merged masks');
    submitPass(this.device, (pass) => {
      this.kernels.run(pass, 'merge_masks', count, { 0: params, 3: keys, 4: a.leafKeys, 5: a.masks, 6: b.leafKeys, 7: b.masks, 8: masks });
    });
    return { leafKeys: keys, masks, leafCount: count };
  }

  /** SDF boolean of two op layer grids that share a key origin. */
  async mergeCsg(a: OpGrid, b: OpGrid, opts: CsgOptions): Promise<OpGrid> {
    if (a.leafMin.some((v, i) => v !== b.leafMin[i])) throw new Error('grids have different key origins');
    using scratch = new Scratch(this.device);
    const { keys, count } = await this.unionKeys(a, b);
    scratch.own(keys);
    const params = this.params(scratch, a.leafCount, b.leafCount, count, opts.halfWidth, CSG_OPS[opts.op ?? 'union']);
    this.device.queue.writeBuffer(params, 20, new Uint32Array([colorStart(a), colorStart(b)]));
    const bindings = { 0: params, 4: a.leafKeys, 10: a.leaves, 11: a.data, 6: b.leafKeys, 12: b.leaves, 13: b.data };
    return await writeOpGrid(this.kernels, this.sorter.scanner, {
      candKeys: keys,
      candCount: count,
      halfWidth: opts.halfWidth,
      leafMin: a.leafMin,
      leafMax: a.leafMax.map((v, i) => Math.max(v, b.leafMax[i])) as [number, number, number],
      mark: { name: 'csg_mark', bindings: { ...bindings, 3: keys } },
      apply: { name: 'csg_apply', bindings },
      colors: a.colorCount + b.colorCount > 0 ? bindings : undefined,
    });
  }

  private params(scratch: Scratch, aCount: number, bCount: number, outCount: number, halfWidth: number, op: number): GPUBuffer {
    const params = scratch.uniform(32);
    this.device.queue.writeBuffer(params, 0, new Uint32Array([aCount, bCount, outCount, op]));
    this.device.queue.writeBuffer(params, 16, new Float32Array([halfWidth]));
    return params;
  }

  /** The sorted union of two leaf tables. */
  private async unionKeys(a: { leafKeys: GPUBuffer; leafCount: number }, b: { leafKeys: GPUBuffer; leafCount: number }) {
    using scratch = new Scratch(this.device);
    const concat = scratch.storage((a.leafCount + b.leafCount) * 4, 'concatenated keys');
    submitCopies(this.device, [
      [a.leafKeys, concat, 0, a.leafCount * 4],
      [b.leafKeys, concat, a.leafCount * 4, b.leafCount * 4],
    ]);
    return await this.sorter.unique(concat, a.leafCount + b.leafCount);
  }
}
