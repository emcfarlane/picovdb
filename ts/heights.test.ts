// Grids of heights: what the library writes reads back as the heights that went in, and broken
// files are rejected.
import { expect, test } from 'bun:test';
import * as pvdb from './gen/file.ts';
import { NONE, PAGE, PAGE_COLUMNS, PicoVDBReader, decodePicoVDB, encodePicoVDB, memoryRange, readHead, type PicoVDBFile } from './picovdb.ts';
import { read, write, type Type } from './laze.ts';
import { importHeights, type HeightsImportOptions } from './heights.ts';
import { PicoVDBSequence } from './sequence.ts';
import { PicoVDBStream } from './stream.ts';

const hill = (x: number, z: number) => 20 * Math.sin(x * 0.05) * Math.cos(z * 0.031) + ((x * 7919 + z * 104729) % 1024) / 1024;

function hills(width: number, depth: number): Float32Array {
  return Float32Array.from({ length: width * depth }, (_, i) => hill(i % width, Math.floor(i / width)));
}

/** Hills with one height less, as a file. */
async function makeHills(width: number, depth: number, options: Partial<HeightsImportOptions> = {}, missing = -1) {
  const heights = hills(width, depth);
  if (missing >= 0) heights[missing] = NaN;
  return importHeights(heights, { width, depth, voxelsPerUnit: 1, ...options });
}

/** The tiles of a level by their place: the page, and the lowest and highest stored height. */
function tableOf(file: PicoVDBFile, level: number) {
  const { upperStart, boundsMin, boundsMax } = file.grids[level];
  const width = (boundsMax[0] >> 7) - (boundsMin[0] >> 7) + 1;
  const depth = (boundsMax[2] >> 7) - (boundsMin[2] >> 7) + 1;
  const words = new Uint32Array(file.values.buffer, upperStart * 4, width * depth * 2);
  return { width, tiles: Array.from({ length: width * depth }, (_, i) => ({ page: words[i * 2], lowest: words[i * 2 + 1] & 0xffff, highest: words[i * 2 + 1] >>> 16 })) };
}

for (const [width, depth, levels] of [[129, 129, 1], [130, 129, 2], [2, 2, 1], [2, 300, 3], [400, 170, 3], [4100, 3, 7]]) {
  test(`${width} x ${depth} heights read back in every level`, async () => {
    const { bytes, stats } = await makeHills(width, depth, { voxelsPerUnit: 2 });
    const file = await decodePicoVDB(bytes);
    expect(file.grids.length).toBe(levels);
    expect(stats.activeVoxels).toBe((width - 1) * (depth - 1));
    expect(stats.bboxMin).toEqual(file.grids[0].boundsMin as [number, number, number]);
    expect(stats.bboxMax).toEqual([width - 2, file.grids[0].boundsMax[1], depth - 2]);
    expect([file.roots, file.uppers, file.lowers, file.leaves].map((array) => array.length)).toEqual([0, 0, 0, 0]);
    const heights = hills(width, depth);
    const step = 1 / 128;
    const low = Math.floor(heights.reduce((a, b) => Math.min(a, b)) * 2);
    file.grids.forEach((grid, level) => {
      expect(grid).toMatchObject({ upperCount: 0, colors: NONE, valueMin: low, valueScale: step, coarser: level + 1 < levels ? level + 1 : NONE });
      const table = tableOf(file, level);
      const wrong: number[] = [];
      table.tiles.forEach(({ page, lowest, highest }, tile) => {
        const stored = file.heights.subarray(page * PAGE, (page + 1) * PAGE);
        const [left, top] = [(tile % table.width) * 128 - 1, Math.floor(tile / table.width) * 128 - 1];
        const own: number[] = [];
        for (let i = 0; i < PAGE; i++) {
          const [column, row] = [i % PAGE_COLUMNS, Math.floor(i / PAGE_COLUMNS)];
          const x = Math.min(Math.max((left + column) * 2 ** level, 0), width - 1);
          const z = Math.min(Math.max((top + row) * 2 ** level, 0), depth - 1);
          if (stored[i] !== Math.floor((heights[z * width + x] * 2 - low) / step + 0.5)) wrong.push(i);
          if (column > 0 && row > 0 && column < 130 && row < 130) own.push(stored[i]);
        }
        expect([lowest, highest]).toEqual([own.reduce((a, b) => Math.min(a, b)), own.reduce((a, b) => Math.max(a, b))]);
      });
      expect(wrong).toEqual([]);
    });
    expect(file.heights.length).toBe(file.grids.reduce((n, _, level) => n + tableOf(file, level).tiles.length, 0) * PAGE);
  });
}

test('a tile with a missing height is only in coarser levels', async () => {
  const { bytes, stats } = await makeHills(400, 300, {}, 130 * 400 + 7); // in the second row of tiles, and column 65 of level 1
  expect(stats.activeVoxels).toBe(399 * 299 - 128 * 128);
  const reader = await PicoVDBReader.open(memoryRange(bytes));
  const file = await reader.readAll();
  expect(tableOf(file, 0).tiles.flatMap(({ page }, i) => (page === NONE ? [i] : []))).toEqual([4]);
  expect(tableOf(file, 1).tiles.every(({ page }) => page !== NONE)).toBe(true);

  // Some levels alone have the same heights, and the sizes are known before.
  const some = await reader.readGrids([1, 2]);
  expect(some.grids.map(({ coarser }) => coarser)).toEqual([1, NONE]);
  for (const level of [0, 1]) {
    const [a, b] = [tableOf(some, level).tiles, tableOf(file, level + 1).tiles];
    a.forEach(({ page, ...range }, i) => {
      expect(b[i]).toMatchObject(range);
      expect(some.heights.slice(page * PAGE, (page + 1) * PAGE)).toEqual(file.heights.slice(b[i].page * PAGE, (b[i].page + 1) * PAGE));
    });
  }
  expect(reader.arraySizes([1, 2])).toEqual([128, 0, 0, 0, 0, some.values.length]);

  await expect(makeHills(400, 300, {}, 0)).rejects.toThrow('a height is missing');
});

test('options say what is stored', async () => {
  const flat = new Float32Array([1, 1, 1, 2]);
  const grid = async (options: Partial<HeightsImportOptions>) => (await decodePicoVDB((await importHeights(flat, { width: 2, depth: 2, voxelsPerUnit: 1, ...options })).bytes)).grids[0];
  expect(await grid({})).toMatchObject({ valueMin: 1, valueScale: 1 / 128, boundsMin: [0, 0, 0], boundsMax: [0, 1, 0] });
  expect(await grid({ step: 0.25, low: -8.5, high: 1000, floor: -3 })).toMatchObject({ valueMin: -9, valueScale: 0.25, boundsMin: [0, -3, 0], boundsMax: [0, 1, 0] });
  for (const options of [{ step: 0.3 }, { low: 1.5 }, { high: 1.5 }, { floor: 1.5 }, { high: 1e6 }]) await expect(grid(options)).rejects.toThrow('(-13)');
  await expect(grid({ voxelsPerUnit: 0 })).rejects.toThrow('invalid options');
  await expect(grid({ width: 3 })).rejects.toThrow('3 x 2 heights are 6, not 4');
});

test('heights are not drawn or written yet', async () => {
  const { bytes } = await makeHills(20, 20);
  await expect(PicoVDBStream.open(null!, memoryRange(bytes))).rejects.toThrow("can't draw heights");
  await expect(PicoVDBSequence.open(null!, memoryRange(bytes))).rejects.toThrow("can't draw heights");
  await expect(encodePicoVDB(await decodePicoVDB(bytes))).rejects.toThrow("can't write heights");
});

interface Parts {
  head: pvdb.Head;
  /** The blocks of each level. */
  levels: { uppers: pvdb.UpperBlock[]; regions: pvdb.RegionBlock[][] }[];
}

/** Takes a file apart, changes it, and puts it together again without compression. */
async function rewrite(bytes: Uint8Array<ArrayBuffer>, change: (parts: Parts) => void): Promise<Uint8Array<ArrayBuffer>> {
  const head = await readHead(memoryRange(bytes));
  const load = async <T>(type: Type<T>, offset: bigint, size: number) =>
    read(type, new Uint8Array(await new Response(new Blob([bytes.subarray(Number(offset), Number(offset) + size)]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer()));
  const levels: Parts['levels'] = [];
  for (const { uppers } of head.grids[0].levels) {
    const level: Parts['levels'][number] = { uppers: [], regions: [] };
    for (const upper of uppers) {
      const block = await load(pvdb.UpperBlock, upper.offset, upper.size);
      let offset = upper.regions;
      const regions: pvdb.RegionBlock[] = [];
      for (const { size } of block.regions) {
        regions.push(await load(pvdb.RegionBlock, offset, size));
        offset += BigInt(size);
      }
      level.uppers.push(block);
      level.regions.push(regions);
    }
    levels.push(level);
  }
  change({ head, levels });

  head.compression = 'none';
  head.size = write(pvdb.Head, head).length;
  const blocks: Uint8Array<ArrayBuffer>[] = [];
  let end = head.size;
  const add = (block: Uint8Array<ArrayBuffer>) => {
    blocks.push(block);
    end += block.length;
    return block.length;
  };
  head.grids[0].levels.forEach(({ uppers }, n) => uppers.forEach((upper, u) => {
    const block = levels[n]?.uppers[u];
    if (!block) return;
    upper.regions = BigInt(end);
    levels[n].regions[u].forEach((region, r) => {
      const size = add(write(pvdb.RegionBlock, region));
      if (block.regions[r]) block.regions[r].size = size;
    });
    upper.offset = BigInt(end);
    upper.size = add(write(pvdb.UpperBlock, block));
  }));
  const out = new Uint8Array(end);
  out.set(write(pvdb.Head, head));
  out.set(bytes.subarray(0, 8)); // the magic and the version
  let at = head.size;
  for (const block of blocks) {
    out.set(block, at);
    at += block.length;
  }
  return out;
}

test('broken files of heights are rejected', async () => {
  const { bytes } = await makeHills(400, 170);
  expect((await decodePicoVDB(await rewrite(bytes, () => {}))).heights).toEqual((await decodePicoVDB(bytes)).heights);
  const last = ({ levels }: Parts) => levels.at(-1)!;
  const cases: [string, (parts: Parts) => void][] = [
    ['only one of its file', ({ head }) => head.grids.push(head.grids[0])],
    ["can't be delta coded", ({ head }) => (head.grids[0].channels[0].coding = 'delta')],
    ["a distance can't be plane coded", ({ head }) => (head.grids[0].channels[0].name = 'distance')],
    ['heights are u16', ({ head }) => (head.grids[0].channels[0].format = 'f16')],
    ['the bounds of level 1', ({ head }) => head.grids[0].levels[1].boundsMax[0]--],
    ['the bounds of level 1', ({ head }) => head.grids[0].levels[1].boundsMax[1]++],
    ["heights can't have the bounds", ({ head }) => head.grids[0].levels.forEach((level) => (level.boundsMax[1] = level.boundsMin[1] - 1))],
    ["heights can't have the bounds", ({ head }) => head.grids[0].levels.forEach((level) => (level.boundsMin[1] = -(2 ** 30) - 1))],
    ['tiles, expected at most', ({ head }) => head.grids[0].levels.forEach((level, n) => ((level.boundsMax[0] = (2 ** 30) >> n), (level.boundsMax[2] = (2 ** 30) >> n)))],
    ['32 levels', ({ head }) => (head.grids[0].levels = Array.from({ length: 32 }, () => head.grids[0].levels[2]))],
    ['is not in the bounds', ({ head }) => (head.grids[0].levels[0].uppers[0].origin[1] = 4096)],
    ['is not in the bounds', ({ head }) => (head.grids[0].levels[0].uppers[0].origin[0] = -4096)],
    ['a tile twice', ({ head, levels }) => {
      const [first] = head.grids[0].levels[0].uppers;
      head.grids[0].levels[0].uppers.push({ ...first });
      levels[0].uppers.push({ ...levels[0].uppers[0] });
      levels[0].regions.push(levels[0].regions[0]);
    }],
    ['the coarsest level has 0 of 1 tiles', ({ head }) => (head.grids[0].levels[2].uppers = [])],
    ['something else than tiles', (parts) => (last(parts).uppers[0].channels = [])],
    ['something else than tiles', (parts) => (last(parts).uppers[0].channels[0] = new Uint8Array(3))],
    ['something else than tiles', (parts) => (last(parts).uppers[0].masks[7] = 1)], // inside
    ['something else than tiles', (parts) => (last(parts).uppers[0].masks[1024 + 7] = 1)], // a constant
    ["doesn't have 17161 heights", (parts) => last(parts).uppers[0].regions[0].values--],
    ["doesn't have 17161 heights", (parts) => (last(parts).uppers[0].regions[0].surface = 1)],
    ["doesn't have 17161 heights", (parts) => (last(parts).uppers[0].regions[0].leaves = 1)],
    ["doesn't have 17161 heights", (parts) => last(parts).uppers[0].channels[0].reverse().sort((a, b) => b - a)], // the lowest is above the highest
    ['the heights of a tile go from', (parts) => last(parts).uppers[0].channels[0][2]--],
    ['the heights of a tile go from', (parts) => last(parts).uppers[0].channels[0][0]++],
    ['bytes of heights', (parts) => (last(parts).regions[0][0].channels[0] = new Uint8Array(PAGE * 2 - 2))],
    ['bytes of heights', (parts) => (last(parts).regions[0][0].channels = [])],
    ['bytes of heights', (parts) => (last(parts).regions[0][0].leaves = new Uint32Array(32))],
    ['256 mask words, expected 0', (parts) => (last(parts).regions[0][0].masks = new Uint32Array(256))],
  ];
  for (const [error, change] of cases) await expect(rewrite(bytes, change).then(decodePicoVDB)).rejects.toThrow(error);
  // Channels that this reader doesn't know are skipped.
  const more = await rewrite(bytes, ({ head, levels }) => {
    head.grids[0].channels.push({ ...head.grids[0].channels[0], name: 'color', coding: 'raw' });
    for (const { uppers, regions } of levels) for (const block of [...uppers, ...regions.flat()]) block.channels.push(new Uint8Array(5));
  });
  expect((await decodePicoVDB(more)).heights).toEqual((await decodePicoVDB(bytes)).heights);
});
