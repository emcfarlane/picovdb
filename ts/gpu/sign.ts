// Host side of wgsl/sign.wgsl. Computes inside parity for every voxel of
// the binned leaves as one mask per leaf in slab bit order.

import signWgsl from '../../wgsl/sign.wgsl' with { type: 'text' };
import { readBackTotals, type Scratch } from './device.ts';
import { Kernels, indexWgsl, submitPass } from './kernels.ts';
import type { BinResult } from './mesh_to_grid.ts';
import { Sorter } from './radix_sort.ts';

export interface SignResult {
  /** One 512 bit mask per leaf. A set bit marks an inside voxel. */
  inside: GPUBuffer;
  crossingCount: number;
}

export class Signer {
  readonly device: GPUDevice;
  readonly sorter: Sorter;
  private readonly kernels: Kernels;

  constructor(device: GPUDevice, sorter: Sorter = new Sorter(device)) {
    this.device = device;
    this.sorter = sorter;
    this.kernels = new Kernels(device, 'sign', indexWgsl + signWgsl, ['count_crossings', 'emit_crossings', 'sign_leaves']);
  }

  /** Inside masks of the binned leaves. The result's buffer belongs to scratch. */
  async sign(scratch: Scratch, bin: BinResult): Promise<SignResult> {
    const { device, kernels } = this;
    const { triangleCount } = bin;
    // Column grid covering all candidate leaves. Parity per column does
    // not depend on the grid bounds.
    const [nx, ny] = [0, 1].map((a) => (bin.leafMax[a] - bin.leafMin[a] + 1) * 8);
    const params = scratch.uniform(48);
    device.queue.writeBuffer(params, 0, new Uint32Array([triangleCount, 0]));
    device.queue.writeBuffer(params, 8, new Int32Array([bin.leafMin[0] * 8, bin.leafMin[1] * 8]));
    device.queue.writeBuffer(params, 16, new Uint32Array([nx, ny, bin.leafCount]));
    device.queue.writeBuffer(params, 32, new Int32Array(bin.leafMin));

    // Crossings per triangle, scanned into write offsets. One extra entry
    // holds the total.
    const counts = scratch.storage((triangleCount + 1) * 4, 'crossing counts');
    const mesh = { 0: params, 1: bin.pointsIndex, 2: bin.triangles, 3: counts };
    submitPass(device, (pass) => {
      // The count and emit passes share code, so counting binds unused outputs.
      kernels.run(pass, 'count_crossings', triangleCount + 1, { ...mesh, 4: scratch.storage(0, 'no columns'), 5: scratch.storage(0, 'no heights') });
      this.sorter.scanner.plan(scratch, counts, triangleCount + 1).encode(pass);
    });
    const [crossingCount] = await readBackTotals(device, [{ buffer: counts, index: triangleCount }]);
    device.queue.writeBuffer(params, 4, new Uint32Array([crossingCount]));

    const cols = scratch.storage(crossingCount * 4, 'crossing columns');
    const heights = scratch.storage(crossingCount * 4, 'crossing heights');
    const inside = scratch.storage(bin.leafCount * 16 * 4, 'inside masks');
    submitPass(device, (pass) => {
      kernels.run(pass, 'emit_crossings', triangleCount, { ...mesh, 4: cols, 5: heights });
      // Two stable sorts give column then height order.
      this.sorter.plan(scratch, heights, cols, crossingCount).encode(pass);
      this.sorter.plan(scratch, cols, heights, crossingCount).encode(pass);
      // One workgroup per leaf.
      kernels.dispatch(pass, 'sign_leaves', bin.leafCount, { 0: params, 4: cols, 5: heights, 6: bin.leafKeys, 7: inside });
    });
    return { inside, crossingCount };
  }
}
