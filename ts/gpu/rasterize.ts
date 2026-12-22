// Host side of wgsl/rasterize.wgsl. Fills each binned leaf's slab with
// the minimum squared distance to any incident triangle in voxel units,
// with infinity where no triangle is within the band.

import rasterWgsl from '../../wgsl/rasterize.wgsl' with { type: 'text' };
import type { Scratch } from './device.ts';
import { Kernels, indexWgsl, submitPass } from './kernels.ts';
import type { BinResult } from './mesh_to_grid.ts';

export interface RasterizeOptions {
  /** Narrow band half width in voxels. Must match the binning pass. */
  halfWidth: number;
}

export class Rasterizer {
  readonly device: GPUDevice;
  private readonly kernels: Kernels;

  constructor(device: GPUDevice) {
    this.device = device;
    this.kernels = new Kernels(device, 'rasterize', indexWgsl + rasterWgsl, ['rasterize']);
  }

  /** One slab of 512 squared distances per leaf as f32 bits. The result belongs to scratch. */
  rasterize(scratch: Scratch, bin: BinResult, opts: RasterizeOptions): GPUBuffer {
    const { queue } = this.device;
    const params = scratch.uniform(32);
    queue.writeBuffer(params, 0, new Uint32Array([bin.pairCount, bin.leafCount]));
    queue.writeBuffer(params, 8, new Float32Array([opts.halfWidth]));
    queue.writeBuffer(params, 16, new Int32Array(bin.leafMin));
    const slabs = scratch.storage(bin.leafCount * 512 * 4, 'distance slabs');
    // One workgroup per leaf.
    submitPass(this.device, (pass) => {
      this.kernels.dispatch(pass, 'rasterize', bin.leafCount, {
        0: params, 1: bin.pointsIndex, 2: bin.triangles, 3: bin.pairKeys, 4: bin.pairTris, 5: bin.leafKeys, 6: slabs,
      });
    });
    return slabs;
  }
}
