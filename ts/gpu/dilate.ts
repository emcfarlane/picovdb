// Host side of wgsl/dilate.wgsl. Dilates an active voxel mask set by one
// voxel across face neighbors, growing the leaf table where masks spill
// across leaf boundaries.

import dilateWgsl from '../../wgsl/dilate.wgsl' with { type: 'text' };
import { Scratch, createStorage, readBackTotals } from './device.ts';
import { Kernels, indexWgsl, submitPass } from './kernels.ts';
import { Sorter } from './radix_sort.ts';

export interface DilateResult {
  /** Sorted unique leaf keys including spawned face neighbors. */
  leafKeys: GPUBuffer;
  /** Dilated masks with 16 words per leaf. */
  masks: GPUBuffer;
  leafCount: number;
}

export class Dilator {
  readonly device: GPUDevice;
  readonly sorter: Sorter;
  private readonly kernels: Kernels;

  constructor(device: GPUDevice, sorter: Sorter = new Sorter(device)) {
    this.device = device;
    this.sorter = sorter;
    this.kernels = new Kernels(device, 'dilate', indexWgsl + dilateWgsl, ['count_spawn', 'emit_spawn', 'dilate_masks']);
  }

  /** The caller owns the result. */
  async dilate(leafKeys: GPUBuffer, masks: GPUBuffer, leafCount: number): Promise<DilateResult> {
    const { device, kernels } = this;
    using scratch = new Scratch(device);
    const params = scratch.uniform(16);
    device.queue.writeBuffer(params, 0, new Uint32Array([leafCount]));

    // Leaves each leaf spawns, itself included, scanned into write
    // offsets. One extra entry holds the total.
    const counts = scratch.storage((leafCount + 1) * 4, 'spawn counts');
    const clipped = scratch.storage(4, 'clipped faces');
    const bindings = { 0: params, 1: leafKeys, 2: masks };
    submitPass(device, (pass) => {
      // The count and emit passes share code, so counting binds an unused output.
      kernels.run(pass, 'count_spawn', leafCount + 1, { ...bindings, 3: counts, 4: scratch.storage(0, 'no spawn keys'), 8: clipped });
      this.sorter.scanner.plan(scratch, counts, leafCount + 1).encode(pass);
    });
    const [spawnCount, clippedCount] = await readBackTotals(device, [
      { buffer: counts, index: leafCount },
      { buffer: clipped, index: 0 },
    ]);
    if (clippedCount > 0) {
      throw new Error(`dilation spills past the leaf key space boundary at ${clippedCount} faces`);
    }

    const spawnKeys = scratch.storage(spawnCount * 4, 'spawn keys');
    submitPass(device, (pass) => kernels.run(pass, 'emit_spawn', leafCount, { ...bindings, 3: counts, 4: spawnKeys, 8: clipped }));
    const { keys, count } = await this.sorter.unique(spawnKeys, spawnCount);
    device.queue.writeBuffer(params, 4, new Uint32Array([count]));
    const newMasks = createStorage(device, count * 16 * 4, 'dilated masks');
    submitPass(device, (pass) => kernels.run(pass, 'dilate_masks', count, { ...bindings, 6: keys, 7: newMasks }));
    return { leafKeys: keys, masks: newMasks, leafCount: count };
  }
}
