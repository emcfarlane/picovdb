// Host side of wgsl/prune.wgsl. ANDs leaf masks with a retain set and
// drops leaves left empty.

import pruneWgsl from '../../wgsl/prune.wgsl' with { type: 'text' };
import { Scratch, createStorage, readBackTotals } from './device.ts';
import { Kernels, indexWgsl, submitPass } from './kernels.ts';
import { Scanner } from './scan.ts';

export interface PruneResult {
  leafKeys: GPUBuffer;
  masks: GPUBuffer;
  leafCount: number;
}

export class Pruner {
  readonly device: GPUDevice;
  readonly scanner: Scanner;
  private readonly kernels: Kernels;

  constructor(device: GPUDevice, scanner = new Scanner(device)) {
    this.device = device;
    this.scanner = scanner;
    this.kernels = new Kernels(device, 'prune', indexWgsl + pruneWgsl, ['mark', 'compact']);
  }

  /** The caller owns the result. */
  async prune(leafKeys: GPUBuffer, masks: GPUBuffer, retain: GPUBuffer, leafCount: number): Promise<PruneResult> {
    const { device, kernels } = this;
    using scratch = new Scratch(device);
    const params = scratch.uniform(16);
    device.queue.writeBuffer(params, 0, new Uint32Array([leafCount]));
    // One extra entry holds the scan total.
    const flags = scratch.storage((leafCount + 1) * 4, 'prune flags');
    const bindings = { 0: params, 2: masks, 3: retain, 4: flags };
    submitPass(device, (pass) => {
      kernels.run(pass, 'mark', leafCount + 1, bindings);
      this.scanner.plan(scratch, flags, leafCount + 1).encode(pass);
    });
    const [count] = await readBackTotals(device, [{ buffer: flags, index: leafCount }]);
    const outKeys = createStorage(device, count * 4, 'pruned keys');
    const outMasks = createStorage(device, count * 16 * 4, 'pruned masks');
    submitPass(device, (pass) => kernels.run(pass, 'compact', leafCount, { ...bindings, 1: leafKeys, 5: outKeys, 6: outMasks }));
    return { leafKeys: outKeys, masks: outMasks, leafCount: count };
  }
}
