// Heights -> PicoVDB import, backed by the Zig wasm module (src/c_api.zig).
//
//   const { bytes } = await importHeights(heights, { width: 1025, depth: 1025, voxelsPerUnit: 0.1 });
//
// Only the tests use it. For large maps there is `picovdb heights`, which has threads and takes
// several sources.

import { takeResult, type STLImportResult } from './stl.ts';
import { check, instantiate, stage } from './wasm.ts';

export interface HeightsImportOptions {
  /** How many heights there are along x and z. */
  width: number;
  depth: number;
  /** Voxels per world unit. Required, > 0. */
  voxelsPerUnit: number;
  /** Of a stored height, in voxels: a power of two that is at most 1. Default: the finest that fits. */
  step?: number;
  /** The range to store, in world units. Default: that of the heights. */
  low?: number;
  high?: number;
  /** The bottom of the ground, in world units. Default: a voxel below the lowest height. */
  floor?: number;
}

/**
 * Convert a rectangle of heights to a grid of heights with all of its levels. They are in world
 * units, row by row, x first, and NaN where there is none. In the stats, activeVoxels counts the
 * cells of the full resolution that the file has.
 */
export async function importHeights(heights: Float32Array, options: HeightsImportOptions): Promise<STLImportResult> {
  const { width, depth, voxelsPerUnit, step = 0, low = NaN, high = NaN, floor = NaN } = options;
  if (heights.length !== width * depth) throw new Error(`${width} x ${depth} heights are ${width * depth}, not ${heights.length}`);
  const ex = await instantiate();
  // picovdb_heights_to_grid_options { voxels_per_unit, step, low, high, floor, job_count, run, context }
  // The last three stay 0, as the module has one thread.
  const opts = new DataView(new ArrayBuffer(32));
  [voxelsPerUnit, step, low, high, floor].forEach((value, i) => opts.setFloat32(i * 4, value, true));
  const outPtr = ex.picovdb_alloc(88); // picovdb_buffer, wasm32 layout
  const heightsPtr = stage(ex, new Uint8Array(heights.buffer, heights.byteOffset, heights.byteLength));
  check(ex, 'heights import', ex.picovdb_heights_to_grid(heightsPtr, width, depth, stage(ex, new Uint8Array(opts.buffer)), outPtr));
  return takeResult(ex, outPtr);
}
