import { expect, test } from 'bun:test';
import { existsSync, readFileSync } from 'node:fs';
import { importSTL, initSTL } from './stl.ts';

const wasm = new URL('../zig-out/wasm/picovdb.wasm', import.meta.url);

test.skipIf(!existsSync(wasm))('a failed wasm load is not remembered', async () => {
  await expect(initSTL({ wasmBinary: new Uint8Array([1, 2, 3]) })).rejects.toThrow();
  await initSTL(); // loads the default module
  const module = await initSTL({ wasmBinary: readFileSync(wasm) });
  expect(await initSTL()).toBe(module);
});

test.skipIf(!existsSync(wasm))('a mesh gets coarser levels', async () => {
  const stl = new TextEncoder().encode(`solid tetrahedron
${[[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]].map((triangle) => `facet normal 0 0 0
outer loop
${triangle.map((i) => `vertex ${[1, 2, 3].map((axis) => Number(axis === i)).join(' ')}`).join('\n')}
endloop
endfacet`).join('\n')}
endsolid tetrahedron`);
  await initSTL({ wasmBinary: readFileSync(wasm) });
  const levels = async (maxLevels?: number) => (await importSTL(stl, { voxelsPerUnit: 300, valueType: 'u8', maxLevels })).file.grids;
  const all = await levels(); // 300, 150 and 75 voxels across
  expect(all.map((grid) => grid.coarser)).toEqual([1, 2, 0xffffffff]);
  for (const [k, grid] of all.entries()) expect(grid.boundsMax.map((v) => Math.round((v - 3) * 2 ** k / 10))).toEqual([30, 30, 30]);
  expect((await levels(1)).length).toBe(2);
  expect((await levels(0)).length).toBe(1);
});
