// Converts STL files in a worker, so that the page stays quick. It is a bundle of its own.

import { FillKernels } from '../ts/gpu/fill.ts';
import { importSTL, stlInfo } from '../ts/stl.ts';
import { initWasm } from '../ts/wasm.ts';
import wasmURL from '../zig-out/wasm/picovdb.wasm' with { type: 'file' };

export interface Job {
  stl: Blob;
  /** Voxels along the longest side. */
  across: number;
  /** Most programs for 3D printing have z up. The viewer has y up. */
  isZUp: boolean;
}

/** The .pvdb file and how wide a voxel is in units of the mesh, or what went wrong. */
export type Result = { bytes: Uint8Array<ArrayBuffer>; voxel: number } | { error: string };

const reply = (result: Result, transfer: Transferable[] = []) => postMessage(result, { transfer });

onmessage = async ({ data: { stl, across, isZUp } }: MessageEvent<Job>) => {
  try {
    await initWasm({ wasmURL });
    const mesh = new Uint8Array(await stl.arrayBuffer());
    const { bboxMin, bboxMax } = await stlInfo(mesh);
    const voxel = Math.max(...bboxMax.map((v, a) => v - bboxMin[a])) / across;
    if (!(voxel > 0 && voxel < Infinity)) throw new Error('its corners are all in one place, or not finite');
    // The GPU takes less than half the time, but not all browsers have it in a worker.
    const adapter = await navigator.gpu?.requestAdapter();
    let kernels: FillKernels | undefined;
    if (adapter) {
      const { maxBufferSize, maxStorageBufferBindingSize } = adapter.limits; // the defaults have room for 3.7 million triangles
      kernels = new FillKernels(await adapter.requestDevice({ requiredLimits: { maxBufferSize, maxStorageBufferBindingSize } }));
    }
    const { bytes, stats } = await importSTL(mesh, { voxelsPerUnit: 1 / voxel, valueType: 'u8', rotateDeg: isZUp ? [-90, 0, 0] : undefined, kernels });
    if (stats.surfaceVoxels === 0) throw new Error('it is flat, or thinner than a voxel. More voxels may help.');
    reply({ bytes, voxel }, [bytes.buffer]);
  } catch (error) {
    reply({ error: error instanceof Error ? error.message : String(error) });
  }
};
