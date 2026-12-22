// Host side of wgsl/extract.wgsl: a level set of an op layer grid as
// triangles, for redistancing and export.

import extractWgsl from '../../wgsl/extract.wgsl' with { type: 'text' };
import { createU32Buffer, readBackTotals, type Scratch } from './device.ts';
import { Kernels, submitPass } from './kernels.ts';
import { MC_TRI_COUNT, MC_TRI_TABLE } from './mc_table.ts';
import { preludeWgsl, readerWgsl, type OpGrid } from './opgrid.ts';
import { Scanner } from './scan.ts';

export interface Mesh {
  /** xyz f32 triples, three unshared vertices per triangle, in the grid's relative voxel coordinates. */
  points: GPUBuffer;
  /** Vertex index triples 0..3n. */
  triangles: GPUBuffer;
  triangleCount: number;
}

export class Extractor {
  readonly device: GPUDevice;
  readonly scanner: Scanner;
  private readonly kernels: Kernels;
  private readonly table: GPUBuffer;

  constructor(device: GPUDevice, scanner = new Scanner(device)) {
    this.device = device;
    this.scanner = scanner;
    this.kernels = new Kernels(device, 'extract', preludeWgsl + readerWgsl('old', 'params.leaf_count') + extractWgsl, ['count', 'emit']);
    const table = new Int32Array(MC_TRI_TABLE.length + MC_TRI_COUNT.length);
    table.set(MC_TRI_TABLE);
    table.set(MC_TRI_COUNT, MC_TRI_TABLE.length);
    this.table = createU32Buffer(device, new Uint32Array(table.buffer), 'marching cubes table');
  }

  /**
   * The level set at iso as triangles, none for a grid without a surface.
   * iso must lie inside the band. The mesh's buffers belong to scratch.
   */
  async extract(scratch: Scratch, grid: OpGrid, halfWidth: number, iso = 0): Promise<Mesh> {
    const { device, kernels } = this;
    const params = scratch.uniform(16);
    device.queue.writeBuffer(params, 0, new Uint32Array([grid.leafCount]));
    device.queue.writeBuffer(params, 4, new Float32Array([halfWidth, iso]));
    // Triangles per leaf, scanned into write offsets. One extra entry
    // holds the total. Both kernels run one workgroup per leaf.
    const counts = scratch.storage((grid.leafCount + 1) * 4, 'triangle counts');
    const bindings = { 0: params, 1: grid.leafKeys, 2: grid.leaves, 3: this.table, 4: counts, 7: grid.data };
    submitPass(device, (pass) => {
      kernels.dispatch(pass, 'count', grid.leafCount, bindings);
      this.scanner.plan(scratch, counts, grid.leafCount + 1).encode(pass);
    });
    const [triangleCount] = await readBackTotals(device, [{ buffer: counts, index: grid.leafCount }]);
    const points = scratch.storage(triangleCount * 9 * 4, 'extracted points');
    const triangles = scratch.storage(triangleCount * 3 * 4, 'extracted triangles');
    if (triangleCount > 0) {
      submitPass(device, (pass) => kernels.dispatch(pass, 'emit', grid.leafCount, { ...bindings, 5: points, 6: triangles }));
    }
    return { points, triangles, triangleCount };
  }
}
