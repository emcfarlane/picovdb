// STL -> PicoVDB import, backed by the Zig wasm module (src/c_api.zig).
//
//   import { importSTL } from './stl.ts';
//   const { file, bytes, stats } = await importSTL(stlBytes, {
//     voxelsPerUnit: 8,
//     maxVoxels: 100e6, // fail fast instead of ~1 GiB+ peak memory
//   });
//
// The wasm binary comes from `zig build wasm`; see initWasm in wasm.ts.
// Voxelization is CPU-bound (roughly 1 s per ~7 M active voxels) — call from a
// Web Worker for large inputs. Each call instantiates a fresh wasm instance so
// linear memory (which never shrinks) is released afterwards.

import type { FillKernels } from './gpu/fill.ts';
import { decodePicoVDB, type Format, type PicoVDBFile } from './picovdb.ts';
import { VALUE_TYPES, check, instantiate, stage } from './wasm.ts';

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
  valueType?: Format;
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
  file: PicoVDBFile;
  /** The encoded .pvdb, ready for saving. */
  bytes: Uint8Array<ArrayBuffer>;
  stats: STLImportStats;
}

function readInfo(view: DataView, ptr: number): STLInfo {
  const f3 = (o: number): [number, number, number] => [
    view.getFloat32(o, true),
    view.getFloat32(o + 4, true),
    view.getFloat32(o + 8, true),
  ];
  return {
    triangleCount: view.getUint32(ptr, true),
    bboxMin: f3(ptr + 4),
    bboxMax: f3(ptr + 16),
  };
}

/** Triangle count and world bounds, without voxelizing. */
export async function stlInfo(stl: Uint8Array): Promise<STLInfo> {
  const ex = await instantiate();
  const infoPtr = ex.picovdb_alloc(28);
  check(ex, 'STL import', ex.picovdb_stl_info(stage(ex, stl), stl.length, infoPtr));
  return readInfo(new DataView(ex.memory.buffer), infoPtr);
}

/** Convert an STL (binary or ASCII) to a PicoVDB narrow-band SDF grid. */
export async function importSTL(stl: Uint8Array, options: STLImportOptions): Promise<STLImportResult> {
  const { voxelsPerUnit } = options;
  if (!(voxelsPerUnit > 0)) throw new Error(`voxelsPerUnit must be > 0, got ${voxelsPerUnit}`);
  const halfWidth = options.halfWidth ?? LEVEL_SET_HALF_WIDTH;
  const rotateDeg = options.rotateDeg ?? [0, 0, 0];

  const ex = await instantiate();
  const stlPtr = stage(ex, stl);

  // picovdb_mesh_to_grid_options { max_voxels u64, voxels_per_unit, half_width, value_type, rotate_deg[3], max_levels, job_count, run, context }
  const optsPtr = ex.picovdb_alloc(48);
  {
    const view = new DataView(ex.memory.buffer);
    const maxVoxels = options.maxVoxels ?? 0;
    view.setBigUint64(optsPtr + 0, BigInt(Number.isFinite(maxVoxels) ? Math.floor(maxVoxels) : 0), true);
    view.setFloat32(optsPtr + 8, voxelsPerUnit, true);
    view.setFloat32(optsPtr + 12, halfWidth, true);
    view.setUint32(optsPtr + 16, VALUE_TYPES.indexOf(options.valueType ?? 'f32'), true);
    for (let axis = 0; axis < 3; axis++) view.setFloat32(optsPtr + 20 + axis * 4, rotateDeg[axis], true);
    view.setUint32(optsPtr + 32, Math.min(options.maxLevels ?? Infinity, 0xffffffff), true);
    for (let offset = 36; offset < 48; offset += 4) view.setUint32(optsPtr + offset, 0, true); // the module has one thread
  }

  const outPtr = ex.picovdb_alloc(88); // picovdb_buffer, wasm32 layout
  if (options.kernels) {
    const maxLevels = new Uint32Array(ex.memory.buffer, optsPtr + 32, 1)[0];
    await options.kernels.run(
      ex,
      'STL import',
      (out) => ex.picovdb_fill_stl(stlPtr, stl.length, optsPtr, out),
      (fill) => ex.picovdb_fill_encode(fill, maxLevels, outPtr)
    );
  } else {
    check(ex, 'STL import', ex.picovdb_stl_to_grid(stlPtr, stl.length, optsPtr, outPtr));
  }

  // Read picovdb_buffer { data u32@0, len u32@4, stats@8 } and copy the result out;
  // the instance (and its grown memory) is discarded, so no frees needed.
  const view = new DataView(ex.memory.buffer);
  const dataPtr = view.getUint32(outPtr + 0, true);
  const dataLen = view.getUint32(outPtr + 4, true);
  const i3 = (o: number): [number, number, number] => [
    view.getInt32(o, true),
    view.getInt32(o + 4, true),
    view.getInt32(o + 8, true),
  ];
  const f3 = (o: number): [number, number, number] => [
    view.getFloat32(o, true),
    view.getFloat32(o + 4, true),
    view.getFloat32(o + 8, true),
  ];
  const stats: STLImportStats = {
    activeVoxels: Number(view.getBigUint64(outPtr + 8, true)),
    surfaceVoxels: Number(view.getBigUint64(outPtr + 16, true)),
    leafCount: view.getUint32(outPtr + 24, true),
    lowerCount: view.getUint32(outPtr + 28, true),
    upperCount: view.getUint32(outPtr + 32, true),
    bboxMin: i3(outPtr + 36),
    bboxMax: i3(outPtr + 48),
    worldMin: f3(outPtr + 60),
    worldMax: f3(outPtr + 72),
  };

  const bytes = new Uint8Array(ex.memory.buffer, dataPtr, dataLen).slice();
  return { file: await decodePicoVDB(bytes), bytes, stats };
}
