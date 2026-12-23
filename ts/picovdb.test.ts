// The .pvdb file: what is written reads back the same, and broken files are
// rejected.
import { expect, test } from 'bun:test';
import { existsSync, readFileSync } from 'node:fs';
import * as gpu from './gen/gpu.ts';
import { leafCoords, mulberry32 } from './gpu/test_util.ts';
import { LEAF_U32, LOWER_U32, NONE, UPPER_U32, VALUES_START, decodePicoVDB, encodePicoVDB, fetchPicoVDB, gridBytes, gridLeaves, popcount, rootKey, rootOrigin, type Format, type PicoVDBFile, type PicoVDBGrid } from './picovdb.ts';

const SIZE: Record<Format, number> = { u8: 1, u16: 2, f16: 2, f32: 4 };

/** Builds the arrays of a file node by node, with random masks and values. */
class Builder {
  readonly file = { names: [] as string[], grids: [] as PicoVDBGrid[], roots: [] as number[], uppers: [] as number[], lowers: [] as number[], leaves: [] as number[], values: Array<number>(VALUES_START).fill(0) };
  private readonly random: () => number;
  private surface = 0;
  private size = 1;

  constructor(seed: number) {
    this.random = mulberry32(seed);
  }

  private node(out: number[], head: number[], words: number, children: number[], fill: number): void {
    const leaf = words === 16;
    out.push(...head);
    let before = [0, 0];
    for (let w = 0; w < words; w++) {
      let state = this.random() < fill ? Math.floor(this.random() * 2 ** 32) : 0;
      let value = this.random() < fill ? Math.floor(this.random() * 2 ** 32) : 0;
      if (!leaf) {
        value = (value & ~state) >>> 0; // no children but the listed ones
        for (const slot of children) if (slot >> 5 === w) [state, value] = [(state | (1 << (slot & 31))) >>> 0, (value | (1 << (slot & 31))) >>> 0];
      }
      out.push(state, value, ((before[0] << 16) | before[1]) >>> 0);
      before = [before[0] + popcount(state & value), before[1] + popcount(leaf ? value : value & ~state)];
    }
    if (leaf) this.surface += before[0];
    for (let i = 0; i < before[1] * this.size; i++) this.file.values.push(Math.floor(this.random() * 256));
  }

  /** One level of a grid: per upper node, the slots of its lowers, and per lower the slots of its leaves. */
  grid(format: Format, kind: number, coarser: number, uppers: { origin: number[]; lowers: [number, number[]][] }[], painted = false): void {
    const { file } = this;
    this.size = SIZE[format];
    this.surface = 0;
    while (file.values.length % 4) file.values.push(0);
    const value = () => file.values.length / this.size;
    const max = { u8: 255, u16: 65535, f16: 1, f32: 1 }[format];
    file.grids.push({ upperStart: file.roots.length / 2, upperCount: uppers.length, coarser, format: gpu.Format.cases.indexOf(format), boundsMin: [-9, 0, 7], valueMin: -3, boundsMax: [100, 200, 300], valueScale: Math.fround(6 / max), outside: 3, inside: -3, kind, colors: NONE });
    for (const { origin, lowers } of uppers) {
      const upper = file.roots.length / 2;
      file.roots.push(...rootKey(origin));
      this.node(file.uppers, [file.lowers.length / LOWER_U32, 0, value(), 0], 1024, lowers.map(([slot]) => slot), 0.01);
      for (const [slot, leaves] of lowers) {
        const lower = file.lowers.length / LOWER_U32;
        this.node(file.lowers, [file.leaves.length / LEAF_U32, upper, value(), slot], 128, leaves, 0.05);
        for (const leafSlot of leaves) this.node(file.leaves, [this.surface, lower, value(), leafSlot], 16, [], 0.7);
      }
    }
    if (!painted) return;
    while (file.values.length % 4) file.values.push(0);
    file.grids[file.grids.length - 1].colors = file.values.length / 4;
    for (let i = 0; i < this.surface * 4; i++) file.values.push(Math.floor(this.random() * 256));
  }

  done(names: string[]): PicoVDBFile {
    const { file } = this;
    while (file.values.length % 16) file.values.push(0);
    return { names, grids: file.grids, roots: new Uint32Array(file.roots), uppers: new Uint32Array(file.uppers), lowers: new Uint32Array(file.lowers), leaves: new Uint32Array(file.leaves), values: new Uint8Array(file.values) };
  }
}

const twoUppers = [
  { origin: [-4096, 0, 8192], lowers: [[0, [0, 31, 32, 4095]], [33, []], [32767, [7]]] as [number, number[]][] },
  { origin: [0, -8192, 0], lowers: [[1000, [5, 6]]] as [number, number[]][] },
];

for (const format of ['u8', 'u16', 'f16', 'f32'] as const) {
  test(`${format} values, constant slots, and empty nodes read back as written`, async () => {
    const builder = new Builder(1);
    builder.grid(format, 1, NONE, twoUppers);
    const file = builder.done(['fog']);
    for (const compression of ['gzip', 'none'] as const) expect(await decodePicoVDB(await encodePicoVDB(file, { compression }))).toEqual(file);
  });
}

/** Three grids of different formats. The second is painted and has three levels, the third has two. */
function levelsFile(): PicoVDBFile {
  const builder = new Builder(2);
  const one = [{ origin: [0, 0, 0], lowers: [[3, [1, 2]]] as [number, number[]][] }];
  builder.grid('f32', 0, NONE, twoUppers);
  builder.grid('u8', 0, 3, twoUppers, true);
  builder.grid('u16', 1, 4, one);
  builder.grid('u8', 0, 5, one, true);
  builder.grid('u16', 1, NONE, [{ origin: [0, 0, 0], lowers: [] }]);
  builder.grid('u8', 0, NONE, one, true);
  return builder.done(['a', 'b', 'grün']);
}

test('grids keep their names, levels and paint', async () => {
  const file = levelsFile();
  const bytes = await encodePicoVDB(file);
  expect(await decodePicoVDB(bytes)).toEqual(file);
  // A file is the same whichever way round it was read.
  expect(await encodePicoVDB(await decodePicoVDB(bytes))).toEqual(bytes);
});

test('levels of one grid share a value range', async () => {
  const file = levelsFile();
  file.grids[3].valueMin = 0;
  await expect(encodePicoVDB(file)).rejects.toThrow('the levels of grid 1 differ in valueMin');
  file.grids[3].valueMin = file.grids[1].valueMin;
  file.grids[3].colors = NONE;
  await expect(encodePicoVDB(file)).rejects.toThrow('only some levels of grid 1 have paint');
});

test('gridLeaves splits the arrays by grid', () => {
  const file = levelsFile();
  const ranges = file.grids.map((_, i) => gridLeaves(file, i));
  expect(ranges.map((r) => [r.leafStart, r.leafCount])).toEqual([[0, 7], [7, 7], [14, 2], [16, 2], [18, 0], [18, 2]]);
  // Each value of a leaf is in its grid's range.
  for (const { leafStart, leafCount, valueStart, valueEnd, surfaceVoxels } of ranges) {
    for (let i = leafStart; i < leafStart + leafCount; i++) {
      expect(file.leaves[i * LEAF_U32 + 2]).toBeGreaterThanOrEqual(valueStart);
      expect(file.leaves[i * LEAF_U32 + 2]).toBeLessThanOrEqual(valueEnd);
      expect(file.leaves[i * LEAF_U32]).toBeLessThanOrEqual(surfaceVoxels);
    }
  }
  // The colors of a u8 grid lie between its last value and the first of the u16 grid after it.
  const { colors } = file.grids[1];
  expect(colors * 4).toBeGreaterThanOrEqual(ranges[1].valueEnd);
  expect((colors + ranges[1].surfaceVoxels) * 4).toBe(file.uppers[file.grids[2].upperStart * UPPER_U32 + 2] * 2);
  expect(() => gridLeaves(file, 6)).toThrow('grid 6 of a file with 6');
});

const bunny = new URL('../data/bunny.pvdb', import.meta.url);

test.skipIf(!existsSync(bunny))('every leaf of a converted file is inside the bounds of its grid', async () => {
  const file = await decodePicoVDB(readFileSync(bunny));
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
    expect(seen.size).toBe(leafCount);
  }
});

test('root keys hold any origin', () => {
  for (const origin of [[0, 0, 0], [-4096, 4096, -8192], [-(2 ** 31), 2 ** 31 - 4096, 1 << 30]] as [number, number, number][]) {
    expect(rootOrigin(...rootKey(origin))).toEqual(origin);
  }
});

test('gridBytes lays grids out for a storage buffer', () => {
  const { grids } = levelsFile();
  const bytes = gridBytes(grids);
  expect(bytes.length).toBe(grids.length * 64);
  const view = new DataView(bytes.buffer);
  expect([view.getUint32(64, true), view.getInt32(64 + 16, true), view.getFloat32(64 + 48, true)]).toEqual([grids[1].upperStart, -9, 3]);
});

test('broken files are rejected', async () => {
  const bytes = await encodePicoVDB(levelsFile(), { compression: 'none' });
  const patched = (at: number, value: number) => {
    const copy = bytes.slice();
    copy[at] = value;
    return decodePicoVDB(copy);
  };
  await expect(decodePicoVDB(bytes.slice(0, 12))).rejects.toThrow('not a PicoVDB file');
  await expect(patched(0, 0)).rejects.toThrow('not a PicoVDB file');
  await expect(patched(4, 2)).rejects.toThrow('version 2');
  await expect(decodePicoVDB(bytes.slice(0, 200))).rejects.toThrow('truncated');
  await expect(decodePicoVDB(bytes.slice(0, bytes.length - 1))).rejects.toThrow();

  // Any one byte of the head may be wrong. Reading then fails cleanly, or gives a file of the same size.
  const headSize = new DataView(bytes.buffer).getUint32(8, true);
  let failed = 0;
  for (let at = 0; at < headSize; at++) {
    try {
      await patched(at, bytes[at] ^ 0xff);
    } catch (error) {
      expect(error).toBeInstanceOf(Error);
      failed++;
    }
  }
  expect(failed).toBeGreaterThan(headSize / 2);
});

test('a small file can\'t stand for a large one', async () => {
  // Two levels that share one list of uppers.
  const bytes = await encodePicoVDB(levelsFile());
  const view = new DataView(bytes.buffer);
  const grid = view.getUint32(16, true) + 32;
  const levels = view.getUint32(grid + 24, true);
  bytes.copyWithin(levels + 32, levels, levels + 32);
  bytes.copyWithin(levels + 64, levels, levels + 32);
  view.setUint32(levels + 28, 9, true);
  await expect(decodePicoVDB(bytes)).rejects.toThrow();
});

test('fetch reads a file and keeps the caller\'s headers', async () => {
  const file = levelsFile();
  const bytes = await encodePicoVDB(file);
  const seen: (string | null)[] = [];
  using server = Bun.serve({
    port: 0,
    fetch(req) {
      seen.push(req.headers.get('X-Test'), req.headers.get('Accept'));
      return new URL(req.url).pathname === '/missing' ? new Response('no', { status: 404 }) : new Response(bytes);
    },
  });
  expect(await fetchPicoVDB(new URL('/a.pvdb', server.url).href, { headers: new Headers({ 'X-Test': 'yes' }) })).toEqual(file);
  expect(seen).toEqual(['yes', 'application/octet-stream']);
  await expect(fetchPicoVDB(new URL('/missing', server.url).href)).rejects.toThrow('404');
});
