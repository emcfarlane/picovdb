import { expect, test } from 'bun:test';
import { existsSync, readFileSync } from 'node:fs';
import { decodePicoVDB } from './picovdb.ts';
import { importSTL, stlInfo } from './stl.ts';
import { initWasm } from './wasm.ts';

const wasm = new URL('../zig-out/wasm/picovdb.wasm', import.meta.url);

test.skipIf(!existsSync(wasm))('a failed wasm load is not remembered', async () => {
  await expect(initWasm({ wasmBinary: new Uint8Array([1, 2, 3]) })).rejects.toThrow();
  await initWasm(); // loads the default module
  const module = await initWasm({ wasmBinary: readFileSync(wasm) });
  expect(await initWasm()).toBe(module);
});

test.skipIf(!existsSync(wasm))('an empty file is no mesh', async () => {
  await initWasm({ wasmBinary: readFileSync(wasm) });
  await expect(stlInfo(new Uint8Array())).rejects.toThrow('failed to parse STL');
});

test.skipIf(!existsSync(wasm))('a mesh gets coarser levels', async () => {
  const stl = new TextEncoder().encode(`solid tetrahedron
${[[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]].map((triangle) => `facet normal 0 0 0
outer loop
${triangle.map((i) => `vertex ${[1, 2, 3].map((axis) => Number(axis === i)).join(' ')}`).join('\n')}
endloop
endfacet`).join('\n')}
endsolid tetrahedron`);
  await initWasm({ wasmBinary: readFileSync(wasm) });
  const levels = async (maxLevels?: number) => (await decodePicoVDB((await importSTL(stl, { voxelsPerUnit: 300, valueType: 'u8', maxLevels })).bytes)).grids;
  const all = await levels(); // 300, 150 and 75 voxels across
  expect(all.map((grid) => grid.coarser)).toEqual([1, 2, 0xffffffff]);
  for (const [k, grid] of all.entries()) expect(grid.boundsMax.map((v) => Math.round((v - 3) * 2 ** k / 10))).toEqual([30, 30, 30]);
  expect((await levels(1)).length).toBe(2);
  expect((await levels(0)).length).toBe(1);
}, 60_000);
