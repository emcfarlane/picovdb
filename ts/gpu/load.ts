// Host side of wgsl/load.wgsl: a grid of a picovdb file as an op layer
// grid. The CPU sorts the leaves by place. The GPU reorders them and
// rescales the values.

import loadWgsl from '../../wgsl/load.wgsl' with { type: 'text' };
import { LEAF_U32, LOWER_U32, NONE, gridLeaves, gridType, rootOrigin, type PicoVDBFile } from '../picovdb.ts';
import { Scratch, createStorage, createU32Buffer } from './device.ts';
import { Kernels, indexWgsl, submitPass } from './kernels.ts';
import type { OpGrid } from './opgrid.ts';

export interface LoadOptions {
  /** Narrow band half width in voxels of the op layer. */
  halfWidth: number;
  /** Grid index in the file. */
  grid?: number;
}

/** The place of each of count leaves from first, in leaves. */
export function leafCoords(file: PicoVDBFile, first: number, count: number): Int32Array<ArrayBuffer> {
  const { roots, lowers, leaves } = file;
  const coords = new Int32Array(count * 3);
  for (let i = 0; i < count; i++) {
    const leaf = (first + i) * LEAF_U32;
    const lower = leaves[leaf + 1] * LOWER_U32;
    const upper = lowers[lower + 1];
    const a = leaves[leaf + 3];
    const b = lowers[lower + 3];
    const [x, y, z] = rootOrigin(roots[upper * 2], roots[upper * 2 + 1]);
    coords[i * 3] = (x >> 3) + (b >> 10) * 16 + (a >> 8);
    coords[i * 3 + 1] = (y >> 3) + ((b >> 5) & 31) * 16 + ((a >> 4) & 15);
    coords[i * 3 + 2] = (z >> 3) + (b & 31) * 16 + (a & 15);
  }
  return coords;
}

export class Loader {
  readonly device: GPUDevice;
  private readonly kernels: Kernels;

  constructor(device: GPUDevice) {
    this.device = device;
    this.kernels = new Kernels(device, 'load', `${indexWgsl}const LEAF_U32: u32 = ${LEAF_U32}u;\n${loadWgsl}`);
  }

  /** Loads one distance grid of a file. Its values scale so that the file's band is as wide as this one. */
  load(file: PicoVDBFile, opts: LoadOptions): OpGrid {
    const device = this.device;
    const index = opts.grid ?? 0;
    const { leafStart, leafCount, valueStart, valueEnd, surfaceVoxels } = gridLeaves(file, index);
    const grid = file.grids[index];
    const { format, kind } = gridType(grid);
    if (kind !== 'distance') throw new Error(`grid ${index} has ${kind} values, not distances`);
    if (leafCount === 0) throw new Error('empty tree');
    if (!(grid.outside > 0 && grid.inside === -grid.outside)) throw new Error(`a band from ${grid.inside} to ${grid.outside} is not symmetric`);

    const coords = leafCoords(file, leafStart, leafCount);
    const leafMin: [number, number, number] = [Infinity, Infinity, Infinity];
    const leafMax: [number, number, number] = [-Infinity, -Infinity, -Infinity];
    for (let i = 0; i < coords.length; i++) {
      leafMin[i % 3] = Math.min(leafMin[i % 3], coords[i]);
      leafMax[i % 3] = Math.max(leafMax[i % 3], coords[i]);
    }
    for (let a = 0; a < 3; a++) {
      if (leafMax[a] - leafMin[a] >= 1024) throw new Error(`tree exceeds 1024 leaves on axis ${a}`);
    }
    const keys = new Uint32Array(leafCount);
    for (let i = 0; i < leafCount; i++) {
      keys[i] = ((coords[i * 3] - leafMin[0]) << 20) | ((coords[i * 3 + 1] - leafMin[1]) << 10) | (coords[i * 3 + 2] - leafMin[2]);
    }
    const order = Uint32Array.from(keys.keys()).sort((a, b) => keys[a] - keys[b]);

    // The words that hold the grid's values, and the index of the first in them.
    const perWord = { u8: 4, u16: 2, f16: 2, f32: 1 }[format];
    const firstWord = Math.floor(valueStart / perWord);
    const words = new Uint32Array(file.values.buffer, file.values.byteOffset + firstWord * 4, Math.ceil(valueEnd / perWord) - firstWord);
    const valueCount = valueEnd - valueStart;
    const colorCount = grid.colors === NONE ? 0 : surfaceVoxels;

    using scratch = new Scratch(device);
    const params = scratch.uniform(32);
    const scale = opts.halfWidth / grid.outside;
    device.queue.writeBuffer(params, 0, new Uint32Array([leafCount, valueCount, grid.format, valueStart, firstWord * perWord]));
    device.queue.writeBuffer(params, 20, new Float32Array([grid.valueMin * scale, grid.valueScale * scale]));
    const orderBuffer = scratch.own(createU32Buffer(device, order, 'leaf order'));
    const fileLeaves = scratch.own(createU32Buffer(device, file.leaves.subarray(leafStart * LEAF_U32, (leafStart + leafCount) * LEAF_U32), 'file leaves'));
    const fileValues = scratch.own(createU32Buffer(device, words, 'file values'));
    const leaves = createStorage(device, leafCount * LEAF_U32 * 4, 'leaves');
    const data = createStorage(device, (2 + valueCount + colorCount) * 4, 'values');
    device.queue.writeBuffer(data, 0, new Float32Array([opts.halfWidth, -opts.halfWidth]));
    if (colorCount > 0) device.queue.writeBuffer(data, (2 + valueCount) * 4, file.values, grid.colors * 4, colorCount * 4);
    const leafKeys = createU32Buffer(device, order.map((i) => keys[i]), 'leaf keys');
    submitPass(device, (pass) => {
      this.kernels.run(pass, 'gather_leaves', leafCount, { 0: params, 1: orderBuffer, 2: fileLeaves, 4: leaves });
      this.kernels.run(pass, 'convert_values', valueCount, { 0: params, 3: fileValues, 5: data });
    });
    return { leafKeys, leaves, data, leafCount, activeVoxels: valueCount, colorCount, leafMin, leafMax };
  }
}
