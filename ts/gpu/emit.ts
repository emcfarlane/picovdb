// Host side of wgsl/emit.wgsl: builds the picovdb tree of an op layer
// grid, and turns the mesh converter's distance slabs into an op layer
// grid.

import emitWgsl from '../../wgsl/emit.wgsl' with { type: 'text' };
import { LEAF_U32, LOWER_U32, NONE, UPPER_U32, distanceGrid, type PicoVDBGrid } from '../picovdb.ts';
import { Scratch, createStorage, readBackTotals, readBackU32 } from './device.ts';
import { Kernels, submitCopies, submitPass, type Bindings } from './kernels.ts';
import type { BinResult } from './mesh_to_grid.ts';
import { colorStart, destroyOpGrid, preludeWgsl, readerWgsl, writeOpGrid, type OpGrid } from './opgrid.ts';
import { Sorter } from './radix_sort.ts';
import type { SignResult } from './sign.ts';

export interface EmitOptions {
  /** Narrow band half width in voxels. Must match the earlier stages. */
  halfWidth: number;
}

/** The arrays of a PicoVDBFile with one grid, on the GPU. */
export interface EmitResult {
  grid: PicoVDBGrid;
  roots: GPUBuffer;
  uppers: GPUBuffer;
  lowers: GPUBuffer;
  leaves: GPUBuffer;
  /** f32 values. The first two are unused. The colors of a painted grid follow them. */
  values: GPUBuffer;
  leafCount: number;
  lowerCount: number;
  upperCount: number;
  activeVoxels: number;
  surfaceVoxels: number;
}

export class Emitter {
  readonly device: GPUDevice;
  readonly sorter: Sorter;
  private readonly kernels: Kernels;

  constructor(device: GPUDevice, sorter: Sorter = new Sorter(device)) {
    this.device = device;
    this.sorter = sorter;
    const nodeSizes = `const LOWER_U32: u32 = ${LOWER_U32}u;\nconst UPPER_U32: u32 = ${UPPER_U32}u;\n`;
    this.kernels = new Kernels(device, 'emit', preludeWgsl + readerWgsl('cand', 'params.cand_count') + nodeSizes + emitWgsl);
  }

  /** The tree of a converted mesh. The caller owns the result. */
  async emit(bin: BinResult, dist2: GPUBuffer, sign: SignResult, opts: EmitOptions): Promise<EmitResult> {
    const grid = await this.classifyOnly(bin, dist2, sign, opts);
    try {
      return await this.reEmit(grid, opts);
    } finally {
      destroyOpGrid(grid);
    }
  }

  /** An op layer grid from the converter's squared distance slabs and inside masks. The caller owns the result. */
  async classifyOnly(bin: BinResult, dist2: GPUBuffer, sign: SignResult, opts: EmitOptions): Promise<OpGrid> {
    using scratch = new Scratch(this.device);
    const params = this.params(scratch, bin.leafCount, bin.leafMin, opts.halfWidth);
    const bindings = { 0: params, 4: dist2, 11: sign.inside };
    return await writeOpGrid(this.kernels, this.sorter.scanner, {
      candKeys: bin.leafKeys,
      candCount: bin.leafCount,
      halfWidth: opts.halfWidth,
      leafMin: bin.leafMin,
      leafMax: bin.leafMax,
      mark: { name: 'classify_mark', bindings },
      apply: { name: 'classify_apply', bindings: { ...bindings, 1: bin.leafKeys } },
    });
  }

  /** The tree of an op layer grid. The caller owns the result. */
  async reEmit(grid: OpGrid, opts: EmitOptions): Promise<EmitResult> {
    const { device, sorter } = this;
    const { scanner } = sorter;
    const cand = grid.leafCount;
    if (cand === 0) throw new Error('no active voxels');
    using scratch = new Scratch(device);
    const params = this.params(scratch, cand, grid.leafMin, opts.halfWidth);
    const run = (pass: GPUComputePassEncoder, name: string, threads: number, bindings: Bindings) =>
      this.kernels.run(pass, name, threads, { 0: params, ...bindings });
    const words = (count: number, label: string) => scratch.storage(count * 4, label);
    const reader = { 1: grid.leafKeys, 2: grid.leaves, 3: grid.data };

    // Sort the leaves into the CPU's order, then derive value offsets and
    // lowers. Counts and flags have one extra entry for the scan total.
    const bandCounts = words(cand + 1, 'band counts');
    const bounds = words(6, 'voxel bounds');
    device.queue.writeBuffer(bounds, 0, new Int32Array([0x7fffffff, 0x7fffffff, 0x7fffffff, -0x80000000, -0x80000000, -0x80000000]));
    const flags = words(cand + 1, 'parent flags');
    const hier = words(cand, 'hierarchical keys');
    const idx = words(cand, 'leaf order');
    const finalKeys = words(cand, 'ordered keys');
    const finalCand = words(cand, 'ordered leaves');
    const valueCounts = words(cand + 1, 'value counts');
    submitPass(device, (pass) => {
      run(pass, 'leaf_stats', cand + 1, { 1: grid.leafKeys, 2: grid.leaves, 5: bandCounts, 6: bounds });
      run(pass, 'hier_lo', cand, { 1: grid.leafKeys, 26: hier, 27: idx });
      sorter.plan(scratch, hier, idx, cand).encode(pass);
      run(pass, 'hier_hi', cand, { 1: grid.leafKeys, 26: hier, 27: idx });
      sorter.plan(scratch, hier, idx, cand).encode(pass);
      run(pass, 'reorder_final', cand, { 1: grid.leafKeys, 8: finalKeys, 9: finalCand, 27: idx });
      run(pass, 'leaf_value_counts', cand + 1, { 5: bandCounts, 9: finalCand, 10: valueCounts });
      scanner.plan(scratch, valueCounts, cand + 1).encode(pass);
      run(pass, 'mark_lower', cand + 1, { 7: flags, 8: finalKeys });
      scanner.plan(scratch, flags, cand + 1).encode(pass);
    });
    const [activeVoxels, lowerCount] = await readBackTotals(device, [
      { buffer: valueCounts, index: cand },
      { buffer: flags, index: cand },
    ]);

    device.queue.writeBuffer(params, 4, new Uint32Array([lowerCount]));
    const lowerKeys = words(lowerCount, 'lower keys');
    const lowerFirst = words(lowerCount, 'lower first leaves');
    const flatLower = words(lowerCount, 'sorted lower keys');
    submitPass(device, (pass) => run(pass, 'compact_lower', cand, { 7: flags, 8: finalKeys, 17: lowerKeys, 18: lowerFirst }));
    submitCopies(device, [[lowerKeys, flatLower, 0, lowerCount * 4]]);
    submitPass(device, (pass) => {
      sorter.plan(scratch, flatLower, words(lowerCount, 'lower payload'), lowerCount).encode(pass);
      run(pass, 'mark_upper', lowerCount + 1, { 7: flags, 17: lowerKeys });
      scanner.plan(scratch, flags, lowerCount + 1).encode(pass);
    });
    const [upperCount] = await readBackTotals(device, [{ buffer: flags, index: lowerCount }]);

    // Surface masks and all node and value outputs.
    device.queue.writeBuffer(params, 8, new Uint32Array([upperCount]));
    const upperKeys = words(upperCount, 'upper keys');
    const upperFirst = words(upperCount, 'upper first lowers');
    const surfMasks = words(cand * 16, 'surface masks');
    const surfCounts = words(cand + 1, 'surface counts');
    const roots = createStorage(device, upperCount * 2 * 4, 'tree roots');
    const uppers = createStorage(device, upperCount * UPPER_U32 * 4, 'tree uppers');
    const lowers = createStorage(device, lowerCount * LOWER_U32 * 4, 'tree lowers');
    const leaves = createStorage(device, cand * LEAF_U32 * 4, 'tree leaves');
    const colors = 2 + activeVoxels;
    const values = createStorage(device, (colors + grid.colorCount) * 4, 'tree values');
    device.queue.writeBuffer(params, 28, new Uint32Array([colorStart(grid)]));
    device.queue.writeBuffer(params, 44, new Uint32Array([colors]));
    submitPass(device, (pass) => {
      run(pass, 'compact_upper', lowerCount, { 7: flags, 17: lowerKeys, 20: upperKeys, 21: upperFirst });
      run(pass, 'surface', cand + 1, { ...reader, 9: finalCand, 13: surfMasks, 14: surfCounts });
      scanner.plan(scratch, surfCounts, cand + 1).encode(pass);
      run(pass, 'write_leaves', cand, { 2: grid.leaves, 8: finalKeys, 9: finalCand, 10: valueCounts, 13: surfMasks, 14: surfCounts, 15: leaves, 18: lowerFirst });
      run(pass, 'write_data', cand, { 2: grid.leaves, 3: grid.data, 5: bandCounts, 9: finalCand, 10: valueCounts, 16: values });
      if (grid.colorCount > 0) run(pass, 'write_colors', cand, { 2: grid.leaves, 3: grid.data, 9: finalCand, 14: surfCounts, 16: values });
      run(pass, 'lower_masks', lowerCount * 128, { ...reader, 17: lowerKeys, 19: lowers });
      run(pass, 'write_lowers', lowerCount, { 10: valueCounts, 17: lowerKeys, 18: lowerFirst, 19: lowers, 21: upperFirst });
      run(pass, 'upper_masks', upperCount * 1024, { ...reader, 20: upperKeys, 22: uppers, 28: flatLower });
      run(pass, 'write_uppers', upperCount, { 19: lowers, 21: upperFirst, 22: uppers });
      run(pass, 'write_roots', upperCount, { 20: upperKeys, 23: roots });
    });
    const [surfaceVoxels] = await readBackTotals(device, [{ buffer: surfCounts, index: cand }]);
    const box = new Int32Array((await readBackU32(device, bounds, 6)).buffer);
    return {
      grid: { ...distanceGrid(opts.halfWidth, upperCount, [...box.subarray(0, 3)], [...box.subarray(3)]), colors: grid.colorCount > 0 ? colors : NONE },
      roots,
      uppers,
      lowers,
      leaves,
      values,
      leafCount: cand,
      lowerCount,
      upperCount,
      activeVoxels,
      surfaceVoxels,
    };
  }

  private params(scratch: Scratch, cand: number, leafMin: [number, number, number], halfWidth: number): GPUBuffer {
    const { queue } = this.device;
    const params = scratch.uniform(64);
    queue.writeBuffer(params, 0, new Uint32Array([cand]));
    queue.writeBuffer(params, 12, new Float32Array([halfWidth]));
    queue.writeBuffer(params, 16, new Int32Array(leafMin));
    queue.writeBuffer(params, 32, new Int32Array(leafMin.map((v) => v >> 4)));
    queue.writeBuffer(params, 48, new Int32Array(leafMin.map((v) => v >> 9)));
    return params;
  }
}

export function destroyTree(tree: EmitResult): void {
  for (const b of [tree.roots, tree.uppers, tree.lowers, tree.leaves, tree.values]) b.destroy();
}
