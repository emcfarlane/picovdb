// STL -> PicoVDB import, backed by the Zig wasm module (src/c_api.zig).
//
//   import { importSTL } from './stl.ts';
//   const { bytes, stats } = await importSTL(stlBytes, {
//     voxelsPerUnit: 8,
//     maxVoxels: 100e6, // fail fast instead of ~1 GiB+ peak memory
//   });
//
// The wasm binary comes from `zig build wasm`; see initWasm in wasm.ts.
// Voxelization is CPU-bound (roughly 1 s per ~7 M active voxels) — call from a
// Web Worker for large inputs. Each call instantiates a fresh wasm instance so
// linear memory (which never shrinks) is released afterwards.

import type { FillKernels } from './gpu/fill.ts';
import type { Format } from './picovdb.ts';
import { VALUE_TYPES, check, instantiate, stage, type Exports } from './wasm.ts';

export const LEVEL_SET_HALF_WIDTH = 3.0;

export interface STLInfo {
  triangleCount: number;
  bboxMin: [number, number, number];
  bboxMax: [number, number, number];
}

export interface STLImportOptions {
  /** Grid resolution in voxels per world unit. Required, > 0. */
  voxelsPerUnit: number;
  /** Narrow band half-width in voxels (default 3). */
  halfWidth?: number;
  /** How distances are stored (default f32). */
  format?: Format;
  /** Rotations in degrees, applied about x, then y, then z. */
  rotateDeg?: [number, number, number];
  /**
   * How many coarser levels to add at most, each at half the resolution of the
   * one before. They stop when one is at most 128 voxels across. Default:
   * unlimited.
   */
  maxLevels?: number;
  /**
   * Fail if the voxel estimate (mesh bbox dilated by the narrow band) exceeds
   * this, instead of voxelizing; peak memory is at most about 16 bytes per
   * estimated voxel, next to that of the mesh.
   * Default: unlimited.
   */
  maxVoxels?: number;
  /** Let a GPU measure the distances, which is faster. halfWidth can be up to 16 then. */
  kernels?: FillKernels;
}

/** Counts of the full resolution. */
export interface STLImportStats {
  activeVoxels: number;
  surfaceVoxels: number;
  leafCount: number;
  lowerCount: number;
  upperCount: number;
  /** Index-space bounds of active voxels. */
  bboxMin: [number, number, number];
  bboxMax: [number, number, number];
  /** Post-rotation mesh bounds in world units. */
  worldMin: [number, number, number];
  worldMax: [number, number, number];
}

export interface STLImportResult {
  /** The .pvdb file. */
  bytes: Uint8Array<ArrayBuffer>;
  stats: STLImportStats;
}

const floats = (view: DataView, at: number): [number, number, number] => [view.getFloat32(at, true), view.getFloat32(at + 4, true), view.getFloat32(at + 8, true)];

/** Triangle count and world bounds, without voxelizing. */
export async function stlInfo(stl: Uint8Array): Promise<STLInfo> {
  const ex = await instantiate();
  const infoPtr = ex.picovdb_alloc(28);
  check(ex, 'STL import', ex.picovdb_stl_info(stage(ex, stl), stl.length, infoPtr));
  const view = new DataView(ex.memory.buffer);
  return { triangleCount: view.getUint32(infoPtr, true), bboxMin: floats(view, infoPtr + 4), bboxMax: floats(view, infoPtr + 16) };
}

/** Convert an STL (binary or ASCII) to a PicoVDB narrow-band SDF grid. */
export async function importSTL(stl: Uint8Array, options: STLImportOptions): Promise<STLImportResult> {
  const ex = await instantiate();
  const stlPtr = stage(ex, stl);

  // picovdb_mesh_to_grid_options { max_voxels u64, voxels_per_unit, half_width, value_type, rotate_deg[3], max_levels, job_count, run, context }
  // The last three stay 0, as the module has one thread.
  const opts = new DataView(new ArrayBuffer(48));
  const { maxVoxels = 0, rotateDeg = [0, 0, 0] } = options;
  const maxLevels = Math.min(options.maxLevels ?? Infinity, 0xffffffff);
  opts.setBigUint64(0, BigInt(Number.isFinite(maxVoxels) ? Math.floor(maxVoxels) : 0), true);
  opts.setFloat32(8, options.voxelsPerUnit, true);
  opts.setFloat32(12, options.halfWidth ?? LEVEL_SET_HALF_WIDTH, true);
  opts.setUint32(16, VALUE_TYPES.indexOf(options.format ?? 'f32'), true);
  rotateDeg.forEach((angle, axis) => opts.setFloat32(20 + axis * 4, angle, true));
  opts.setUint32(32, maxLevels, true);
  const optsPtr = stage(ex, new Uint8Array(opts.buffer));

  const outPtr = ex.picovdb_alloc(88); // picovdb_buffer, wasm32 layout
  if (options.kernels) {
    await options.kernels.run(
      ex,
      'STL import',
      (out) => ex.picovdb_fill_stl(stlPtr, stl.length, optsPtr, out),
      (fill) => ex.picovdb_fill_encode(fill, maxLevels, outPtr)
    );
  } else {
    check(ex, 'STL import', ex.picovdb_stl_to_grid(stlPtr, stl.length, optsPtr, outPtr));
  }

  return takeResult(ex, outPtr);
}

/**
 * Reads picovdb_buffer { data u32@0, len u32@4, stats@8 } and copies the file out. The instance
 * (and its grown memory) is discarded, so no frees needed.
 * @internal
 */
export function takeResult(ex: Exports, outPtr: number): STLImportResult {
  const view = new DataView(ex.memory.buffer);
  const dataPtr = view.getUint32(outPtr + 0, true);
  const dataLen = view.getUint32(outPtr + 4, true);
  const i3 = (o: number): [number, number, number] => [
    view.getInt32(o, true),
    view.getInt32(o + 4, true),
    view.getInt32(o + 8, true),
  ];
  const stats: STLImportStats = {
    activeVoxels: Number(view.getBigUint64(outPtr + 8, true)),
    surfaceVoxels: Number(view.getBigUint64(outPtr + 16, true)),
    leafCount: view.getUint32(outPtr + 24, true),
    lowerCount: view.getUint32(outPtr + 28, true),
    upperCount: view.getUint32(outPtr + 32, true),
    bboxMin: i3(outPtr + 36),
    bboxMax: i3(outPtr + 48),
    worldMin: floats(view, outPtr + 60),
    worldMax: floats(view, outPtr + 72),
  };

  return { bytes: new Uint8Array(ex.memory.buffer, dataPtr, dataLen).slice(), stats };
}
