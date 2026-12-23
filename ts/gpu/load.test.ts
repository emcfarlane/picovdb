import { test } from 'bun:test';
import { readFileSync } from 'node:fs';
import { hasWebGPU, requestDevice, readBackU32 } from './device.ts';
import { compareTreeToCpu } from './test_util.ts';
import { Emitter } from './emit.ts';
import { Loader, leafCoords } from './load.ts';
import { importSTL } from '../stl.ts';
import { initWasm } from '../wasm.ts';
import { decodePicoVDB, gridLeaves } from '../picovdb.ts';

const gpu = await hasWebGPU();

let stl: Uint8Array<ArrayBuffer> | null = null;
let wasm: Uint8Array<ArrayBuffer> | null = null;
let bunny: Uint8Array<ArrayBuffer> | null = null;
let bunnyU8: Uint8Array<ArrayBuffer> | null = null;
try {
  stl = readFileSync(new URL('../../data/bases/base_32mm.stl', import.meta.url));
  wasm = readFileSync(new URL('../../zig-out/wasm/picovdb.wasm', import.meta.url));
} catch {
  // skip
}
try {
  bunny = readFileSync(new URL('../../data/bunny.pvdb', import.meta.url));
} catch {
  // skip
}
try {
  bunnyU8 = readFileSync(new URL('../../data/bunny.u8.pvdb', import.meta.url));
} catch {
  // skip
}

test.skipIf(!gpu || !stl || !wasm)('load then emit reproduces the CPU tree', async () => {
  const device = await requestDevice();
  initWasm({ wasmBinary: wasm! });
  const cpu = (await importSTL(stl!, { voxelsPerUnit: 4 })).file;

  const grid = new Loader(device).load(cpu, { halfWidth: 3 });
  const tree = await new Emitter(device).reEmit(grid, { halfWidth: 3 });
  const maxAbs = await compareTreeToCpu(device, tree, cpu);
  console.log(`  load round trip: ${tree.leafCount} leaves, ${tree.activeVoxels} active, max |Δv| ${maxAbs.toExponential(2)}`);
});

test.skipIf(!bunny)('every leaf of a converted file is inside the bounds of its grid', async () => {
  const file = await decodePicoVDB(bunny!);
  for (const [index, { boundsMin, boundsMax }] of file.grids.entries()) {
    const { leafStart, leafCount } = gridLeaves(file, index);
    const coords = leafCoords(file, leafStart, leafCount);
    const seen = new Set<string>();
    for (let i = 0; i < leafCount; i++) {
      const place = coords.subarray(i * 3, i * 3 + 3);
      seen.add(place.join());
      place.forEach((c, a) => {
        if (c * 8 + 7 < boundsMin[a] || c * 8 > boundsMax[a]) throw new Error(`leaf ${i} of grid ${index} at ${place} is outside the bounds on axis ${a}`);
      });
    }
    if (seen.size !== leafCount) throw new Error(`${leafCount - seen.size} leaves of grid ${index} share a place`);
  }
});

test.skipIf(!gpu || !bunny)('bunny loads and re-emits with the same topology', async () => {
  const device = await requestDevice();
  const file = await decodePicoVDB(bunny!);
  const grid = new Loader(device).load(file, { halfWidth: 3 });
  const tree = await new Emitter(device).reEmit(grid, { halfWidth: 3 });
  // The band of the file is a little over 3 voxels wide, and loading scales it to 3.
  const scaled = { ...file, grids: [{ ...file.grids[0], outside: 3, inside: -3 }] };
  const maxAbs = await compareTreeToCpu(device, tree, scaled);
  console.log(`  bunny: ${tree.leafCount} leaves, ${tree.activeVoxels} active, ${tree.surfaceVoxels} surface, max |Δv| ${maxAbs.toExponential(2)}`);
});

test.skipIf(!gpu || !bunny || !bunnyU8)('u8 bunny loads to the f32 bunny within quantization', async () => {
  const device = await requestDevice();
  const loader = new Loader(device);
  const f32 = loader.load(await decodePicoVDB(bunny!), { halfWidth: 3 });
  const u8 = loader.load(await decodePicoVDB(bunnyU8!), { halfWidth: 3 });
  if (u8.leafCount !== f32.leafCount) throw new Error(`leaf counts ${u8.leafCount} != ${f32.leafCount}`);
  const keysA = await readBackU32(device, f32.leafKeys, f32.leafCount);
  const keysB = await readBackU32(device, u8.leafKeys, u8.leafCount);
  for (let i = 0; i < keysA.length; i++) if (keysA[i] !== keysB[i]) throw new Error(`leaf key ${i} differs`);
  if (u8.activeVoxels !== f32.activeVoxels) throw new Error(`active counts ${u8.activeVoxels} != ${f32.activeVoxels}`);
  const a = new Float32Array((await readBackU32(device, f32.data, 2 + f32.activeVoxels)).buffer);
  const b = new Float32Array((await readBackU32(device, u8.data, 2 + u8.activeVoxels)).buffer);
  let maxAbs = 0;
  for (let i = 0; i < a.length; i++) maxAbs = Math.max(maxAbs, Math.abs(a[i] - b[i]));
  // One u8 step is 6 / 255 voxels.
  if (maxAbs > 6 / 255) throw new Error(`u8 values off by ${maxAbs}`);
  console.log(`  u8 bunny: ${u8.leafCount} leaves, max |Δv| ${maxAbs.toExponential(2)}`);
});
