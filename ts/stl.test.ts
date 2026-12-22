import { expect, test } from 'bun:test';
import { existsSync, readFileSync } from 'node:fs';
import { initSTL } from './stl.ts';

const wasm = new URL('../zig-out/wasm/picovdb.wasm', import.meta.url);

test.skipIf(!existsSync(wasm))('a failed wasm load is not remembered', async () => {
  await expect(initSTL({ wasmBinary: new Uint8Array([1, 2, 3]) })).rejects.toThrow();
  await initSTL(); // loads the default module
  const module = await initSTL({ wasmBinary: readFileSync(wasm) });
  expect(await initSTL()).toBe(module);
});
