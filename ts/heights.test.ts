// Grids of heights: what the library writes reads back as the heights that went in, broken files are
// rejected, and rays find the ground, in a whole file and in one that a stream loads.
import { expect, test } from 'bun:test';
import { mat4 } from 'wgpu-matrix';
import * as pvdb from './gen/file.ts';
import { NONE, PAGE, PAGE_COLUMNS, PicoVDBReader, decodePicoVDB, encodePicoVDB, memoryRange, readHead, type PicoVDBFile } from './picovdb.ts';
import { read, write, type Type } from './laze.ts';
import { groundFile, hasWebGPU, mulberry32, readBackU32, requestDevice, traceGround, traceGroundPlainly, uploadFile, type Ground, type GroundHit, type Ray } from './gpu/test_util.ts';
import { PicoVDBTextures } from './gpu/textures.ts';
import { importHeights, type HeightsImportOptions } from './heights.ts';
import { check, instantiate, stage, type Exports } from './wasm.ts';
import { PicoVDBSequence } from './sequence.ts';
import { PicoVDBStream, frustumPlanes, type View } from './stream.ts';

const gpu = await hasWebGPU();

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

test('heights have no sequence, and only the library writes them', async () => {
  const { bytes } = await makeHills(20, 20);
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

/** The table and the pages that the library reads from a file, or null for an error. */
function readWithLibrary(ex: Exports, file: Uint8Array<ArrayBuffer>): Pick<PicoVDBFile, 'values' | 'heights'> | null {
  const [ptr, out] = [stage(ex, file), stage(ex, new Uint8Array(4))];
  const word = () => new DataView(ex.memory.buffer).getUint32(out, true);
  const code = ex.picovdb_heights_open(ptr, file.length, out);
  ex.picovdb_free(ptr, file.length);
  const heights = word();
  const [values, pages] = [1, 2].map((array) => {
    if (code !== 0) return new ArrayBuffer(0);
    const start = ex.picovdb_heights_get_array(heights, array, out);
    return ex.memory.buffer.slice(start, start + word());
  });
  if (code === 0) ex.picovdb_heights_free(heights);
  ex.picovdb_free(out, 4);
  return code === 0 ? { values: new Uint8Array(values), heights: new Uint16Array(pages) } : null;
}

test('broken files of heights are rejected', async () => {
  const ex = await instantiate();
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
    ["heights can't have the bounds", ({ head }) => head.grids[0].levels.forEach((level) => (level.boundsMax[1] = 2 ** 30 + 1))],
    ['2097153 x 2 tiles, expected at most', ({ head }) => head.grids[0].levels.forEach((level, n) => (level.boundsMax[0] = 2 ** 28 >> n))],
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
    ['something else than tiles', (parts) => (last(parts).uppers[0].channels[0] = new Uint8Array([...last(parts).uppers[0].channels[0], 0, 0, 0, 0]))],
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
  for (const [error, change] of cases) {
    const broken = await rewrite(bytes, change);
    await expect(decodePicoVDB(broken)).rejects.toThrow(error);
    if (readWithLibrary(ex, broken)) throw new Error(`the library reads a file that has the error: ${error}`);
  }
  // Channels that this reader doesn't know are skipped.
  const more = await rewrite(bytes, ({ head, levels }) => {
    head.grids[0].channels.push({ ...head.grids[0].channels[0], name: 'color', coding: 'raw' });
    for (const { uppers, regions } of levels) for (const block of [...uppers, ...regions.flat()]) block.channels.push(new Uint8Array(5));
  });
  expect((await decodePicoVDB(more)).heights).toEqual((await decodePicoVDB(bytes)).heights);
  expect(readWithLibrary(ex, more)).toEqual(readWithLibrary(ex, bytes)!);
});

test('the library and this reader take the same broken files', async () => {
  const { bytes } = await makeHills(300, 150, {}, 5 * 300 + 131); // the finest level lacks a tile
  const whole = await rewrite(bytes, () => {});
  // Where the bytes are that aren't heights: the head, the upper nodes, and the start of each tile. The heights end a tile.
  const { size, grids } = await readHead(memoryRange(whole));
  const spots = [[0, size]];
  for (const upper of grids[0].levels.flatMap(({ uppers }) => uppers)) {
    spots.push([Number(upper.offset), upper.size]);
    let at = Number(upper.regions);
    for (const region of read(pvdb.UpperBlock, whole.slice(Number(upper.offset), Number(upper.offset) + upper.size)).regions) {
      spots.push([at, region.size - PAGE * 2]);
      at += region.size;
    }
  }

  const ex = await instantiate();
  /** The tiles of all levels, with their heights. Pages can be in any order. */
  const tilesOf = (file: PicoVDBFile) => file.grids.map((_, level) => tableOf(file, level).tiles.map(({ page, ...range }) => ({ ...range, heights: page === NONE ? null : Bun.hash(file.heights.slice(page * PAGE, (page + 1) * PAGE)) })));

  const random = mulberry32(11);
  const pick = (count: number) => Math.floor(random() * count);
  const found = { good: 0, broken: 0 };
  for (let i = 0; i < 500; i++) {
    const broken = whole.slice();
    const [start, length] = spots[i % 3 ? pick(spots.length) : 0];
    const at = start + pick(length);
    broken[at] = [pick(256), broken[at] ^ (1 << pick(8)), broken[at] + 1, broken[at] - 1][i % 4];
    const theirs = readWithLibrary(ex, broken);
    const ours = await decodePicoVDB(broken).catch((error: Error) => error.message);
    // The library doesn't look into channels that it skips, and has no heights to read without a grid.
    if (typeof ours === 'string' ? theirs && ours.includes('out of bounds') : ours.grids.length === 0) continue;
    if ((typeof ours === 'string') !== (theirs === null)) throw new Error(`byte ${at} as ${broken[at]}: this reader says ${typeof ours === 'string' ? ours : 'nothing'}, the library ${theirs ? 'nothing' : 'that it is broken'}`);
    if (typeof ours !== 'string') expect(tilesOf({ ...ours, ...theirs! })).toEqual(tilesOf(ours));
    found[typeof ours === 'string' ? 'broken' : 'good']++;
  }
  expect(found.good).toBeGreaterThan(50);
  expect(found.broken).toBeGreaterThan(200);
});

// Rays

type P = [number, number, number];
const unit = (v: number[]) => v.map((x) => x / Math.hypot(...v)) as P;

async function traceFile(device: GPUDevice, file: PicoVDBFile, rays: Ray[]): Promise<GroundHit[]> {
  const arrays = uploadFile(device, file);
  const textures = PicoVDBTextures.fromFile(device, arrays, file);
  const hits = await traceGround(device, arrays, textures, rays);
  textures.destroy();
  return hits;
}

/** Ways that rays can go through a box of ground. Each makes the origin and the direction of one, from two points in the box and random numbers. */
const WAYS: Record<string, (random: () => number, from: P, to: P, span: number, top: number) => [number[], number[]]> = {
  steep: (random, _, to, span) => {
    const dir = unit([random() - 0.5, -0.5 - random(), random() - 0.5]);
    const far = random() * span;
    return [to.map((v, a) => v - dir[a] * far), dir];
  },
  'low over the ground': (random, [x, , z], _, span, top) => {
    const turn = random() * 7;
    const dir = unit([Math.cos(turn), (random() - 0.6) * 0.1 ** (1 + 3 * random()), Math.sin(turn)]);
    const back = random() < 0.5 ? random() * span : 0;
    return [[x, top + 0.01 + random() * 3, z].map((v, a) => v - dir[a] * back), dir];
  },
  'along an axis': (random, from, _, span) => {
    const axis = Math.floor(random() * 3);
    const dir = [0, 0, 0];
    dir[axis] = random() < 0.5 ? -1 : 1;
    return [from.map((v, a) => v - dir[a] * random() * span), dir];
  },
  'from the side': (random, [, y], to, span) => {
    const turn = random() * 7;
    const from = [to[0] + Math.cos(turn) * span, y, to[2] + Math.sin(turn) * span];
    return [from, to.map((v, a) => v - from[a])];
  },
  'from below': (random, [x, y, z], to, span) => {
    const from = [x, y - span * (0.2 + random()), z];
    return [from, to.map((v, a) => v - from[a])];
  },
  'between two points': (_, from, to) => [from, to.map((v, a) => v - from[a])],
  'as a shadow': (random, [x, , z], _, __, top) => [[x, top + 0.05, z], [random() - 0.5, random() * 0.5, random() - 0.5]],
  'on whole columns': (random, from, _, __, top) => {
    const sign = () => (random() < 0.5 ? -1 : 1);
    const dirs = [[sign(), 0, sign()], [sign(), -1, sign()], [sign(), 0, 0], [sign(), -random(), 0]];
    return [[Math.floor(from[0]), Math.ceil(top) + Math.floor(random() * 3), Math.floor(from[2])], dirs[Math.floor(random() * 4)]];
  },
};

function randomRays({ size, first, height }: Ground, { grids: [{ boundsMin, boundsMax }] }: PicoVDBFile, way: (typeof WAYS)[string], count: number, random: () => number): Ray[] {
  const box = [size[0] - 1, boundsMax[1] + 1 - boundsMin[1], size[1] - 1];
  const point = () => [first[0], boundsMin[1], first[1]].map((v, a) => v + random() * box[a]) as P;
  return Array.from({ length: count }, () => {
    const from = point();
    const [x, z] = [Math.floor(from[0]), Math.floor(from[2])];
    const top = Math.max(...[[0, 0], [1, 0], [0, 1], [1, 1]].map(([i, j]) => height(x + i, z + j)));
    const [origin, dir] = way(random, from, point(), Math.hypot(...box), top);
    const tmin = random() < 0.1 ? random() * 20 : 0;
    // A third reads the full resolution, a third is as wide all the way, and a third spreads.
    const kind = Math.floor(random() * 3);
    // In 32 bits, as the shader gets them.
    return { origin: origin.map(Math.fround) as P, dir: unit(dir).map(Math.fround) as P, tmin: Math.fround(tmin), tmax: random() < 0.1 ? Math.fround(tmin + random() * 300) : 1e5, width: kind === 1 ? Math.fround(2 ** (random() * 5)) : 0, spread: kind === 2 ? Math.fround(10 ** (-4 + 3 * random())) : 0 };
  });
}

/** A number from 0 to 1 for each column, always the same. */
const noise = (x: number, z: number) => mulberry32(Math.imul(x, 73856093) ^ Math.imul(z, 19349663))();

const GROUNDS: Record<string, Ground> = {
  'hills at negative and odd bounds': { size: [700, 500], first: [-301, -77], height: (x, z) => 60 * Math.sin(x * 0.02) * Math.cos(z * 0.031) + noise(x, z) },
  'a far away place': { size: [500, 430], first: [12345, -4321], height: (x, z) => 40 * Math.sin(x * 0.03 + z * 0.01) + 30 * noise(x >> 4, z >> 4) },
  noise: { size: [301, 260], first: [-5, -131], height: (x, z) => 60 * noise(x, z) },
  spikes: { size: [400, 300], first: [-129, 1], height: (x, z) => (noise(x, z) < 0.01 ? 100 * noise(z, x) : 0) },
  'a cliff': { size: [400, 400], first: [77, -300], height: (x, z) => (x + z * 0.37 > 200 ? 90 : 0) + ((x * 7 + z * 13) & 3) * 0.1 },
  'a flat place at a whole height': { size: [258, 258], first: [-128, -128], height: () => 5 },
  'a strip': { size: [45, 900], first: [-21, 5], height: (x, z) => 20 * Math.sin(z * 0.05) + x * 0.3 },
  'one cell': { size: [2, 2], first: [-1, -1], height: (x, z) => x * 3 + z },
};

/** The same file with empty pages before the others, so that those are in two layers of the textures. */
function movePages(file: PicoVDBFile, by: number): PicoVDBFile {
  const words = new Uint32Array(file.values.slice().buffer);
  file.grids.forEach(({ upperStart }, level) => tableOf(file, level).tiles.forEach(({ page }, i) => (words[upperStart + i * 2] = page === NONE ? NONE : page + by)));
  const heights = new Uint16Array(file.heights.length + by * PAGE);
  heights.set(file.heights, by * PAGE);
  return { ...file, values: new Uint8Array(words.buffer), heights };
}

test.skipIf(!gpu).each(Object.keys(GROUNDS))('rays through %s hit what a plain tracer finds', async (name) => {
  const device = await requestDevice();
  const random = mulberry32(name.length);
  for (const share of [0, 0.3]) {
    const ground = { ...GROUNDS[name], isMissing: () => random() < share };
    const file = movePages(groundFile(ground), share === 0 ? 0 : 250);
    const rays = Object.values(WAYS).flatMap((way) => randomRays(ground, file, way, 600, random));
    const hits = await traceFile(device, file, rays);
    let compared = 0;
    rays.forEach((ray, i) => {
      const hit = hits[i];
      const plain = traceGroundPlainly(file, ray);
      const fail = (what: string) => { throw new Error(`${what}: ray ${JSON.stringify(ray)}, ${JSON.stringify(hit)} instead of ${JSON.stringify(plain)}`); };
      const distance = plain?.distance ?? -1;
      // 1e-6 of a number is what 32 bits leave.
      const tolerance = 0.01 + 2e-6 * Math.max(distance, ...ray.origin.map(Math.abs));
      if (hit.steps > 5000) fail('too many steps');
      if ((hit.distance < 0) === (distance < 0) && Math.abs(hit.distance - distance) <= tolerance) {
        if (!plain || hit.grid !== plain.grid || hit.voxel[0] !== plain.cell[0] || hit.voxel[2] !== plain.cell[1]) return; // the cell next to it
        compared++;
        if (Math.hypot(...hit.normal.map((v, a) => v - plain.normal[a])) > 0.02 * Math.hypot(...plain.normal)) fail('another normal');
        return;
      }
      // It can just touch a ridge. Then a ray a little higher or lower goes on.
      const others = [-0.001, 0.001].map((by) => traceGroundPlainly(file, { ...ray, origin: [ray.origin[0], ray.origin[1] + by, ray.origin[2]] })?.distance ?? Infinity);
      const found = hit.distance < 0 ? Infinity : hit.distance;
      const all = [...others, distance < 0 ? Infinity : distance];
      if (found < Math.min(...all) - tolerance || found > Math.max(...all) + tolerance) fail('another place');
    });
    // Or the test would say nothing about normals.
    expect(compared).toBeGreaterThan(rays.length / 4);
  }
  device.destroy();
});

test.skipIf(!gpu)('rays that are broken end soon', async () => {
  const device = await requestDevice();
  const file = groundFile({ ...GROUNDS.spikes, isMissing: (_, tile) => tile % 3 === 1 });
  const numbers = [NaN, Infinity, -Infinity, 0, -0, 1e-30, 1e30, 3e38, 1, -1];
  const random = mulberry32(1);
  const pick = () => numbers[Math.floor(random() * numbers.length)];
  const good = randomRays(GROUNDS.spikes, file, WAYS['between two points'], 4000, random);
  const rays = good.map((ray): Ray => {
    const broken = { ...ray, origin: [...ray.origin] as P, dir: [...ray.dir] as P };
    const at = Math.floor(random() * 10);
    if (at < 3) broken.origin[at] = pick();
    else if (at < 6) broken.dir[at - 3] = pick();
    else if (at < 7) broken.dir = [0, 0, 0];
    else broken[(['tmin', 'width', 'spread'] as const)[at - 7]] = pick();
    return broken;
  });
  const steps = (await traceFile(device, file, rays)).map((hit) => hit.steps);
  const most = Math.max(...(await traceFile(device, file, good)).map((hit) => hit.steps));
  // Some of these are still good rays, only longer.
  expect(Math.max(...steps)).toBeLessThan(most * 2);
  rays.forEach((ray, i) => {
    // One whose tmin is NaN can start where it enters the box: GPUs may take the other number of a max.
    if ([...ray.origin, ...ray.dir].some(Number.isNaN) || ray.dir.every((v) => v === 0)) expect(steps[i]).toBeLessThan(100);
  });
  device.destroy();
});

test.skipIf(!gpu)('the ground has four sides and a bottom', async () => {
  const device = await requestDevice();
  const ground: Ground = { size: [300, 200], first: [-37, 11], height: (x, z) => 20 + 5 * Math.sin(x * 0.1) * Math.cos(z * 0.1) };
  const file = groundFile(ground);
  const [{ boundsMin, boundsMax }] = file.grids;
  const random = mulberry32(3);
  const rays: Ray[] = [];
  const sides: P[] = [[-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 0, -1], [0, 0, 1]];
  for (const side of sides) {
    for (let i = 0; i < 100; i++) {
      // A place on the side, and an eye outside of it. A ray that spreads meets coarser levels there.
      const at = boundsMin.map((low, a) => (side[a] < 0 ? low : side[a] > 0 ? boundsMax[a] + 1 : low + (0.05 + 0.9 * random()) * (a === 1 ? 1 : boundsMax[a] + 1 - low))); // the ground is over a voxel thick
      const eye = at.map((v, a) => v + side[a] * 50 + (side[a] === 0 ? (random() - 0.5) * 60 : 0)) as P;
      rays.push({ origin: eye, dir: unit(at.map((v, a) => v - eye[a])), tmin: 0, tmax: 1e4, spread: i % 2 ? 0 : 0.05 });
    }
  }
  const hits = await traceFile(device, file, rays);
  hits.forEach(({ distance, normal, smooth }, i) => {
    const side = sides[Math.floor(i / 100)];
    const a = side.findIndex((v) => v !== 0);
    const at = rays[i].origin[a] + rays[i].dir[a] * distance;
    expect(Math.abs(at - (side[a] < 0 ? boundsMin[a] : boundsMax[a] + 1))).toBeLessThan(0.001);
    for (const v of [normal, smooth]) expect(v.map((x) => x + 0)).toEqual(side);
  });
  // Next to the ground there is nothing, and a ray that starts inside of it stops at once.
  const [outside, inside] = await traceFile(device, file, [
    { origin: [boundsMin[0] - 0.01, 100, 50], dir: [0, -1, 0], tmin: 0, tmax: 1e4 },
    { origin: [0, boundsMin[1] + 0.5, 50], dir: [0, 1, 0], tmin: 0, tmax: 1e4 },
  ]);
  expect([outside.distance, inside.distance]).toEqual([-1, 0]);
  device.destroy();
});

test.skipIf(!gpu)('the light has no lines between tiles and levels', async () => {
  const device = await requestDevice();
  const slope = (x: number, z: number) => unit([-0.6 * Math.cos(x * 0.03), 1, 0.45 * Math.sin(z * 0.03)]);
  const ground: Ground = { size: [700, 600], first: [-333, -140], height: (x, z) => 20 * Math.sin(x * 0.03) + 15 * Math.cos(z * 0.03) };
  const random = mulberry32(5);
  const file = groundFile({ ...ground, isMissing: (level) => level === 0 && random() < 0.4 });
  // From above, next to the sides of tiles and across all of it.
  const rays = Array.from({ length: 4000 }, (_, i): Ray => {
    const [x, z] = [0, 1].map((a) => ground.first[a] + 6 + random() * (ground.size[a] - 13));
    const near = (v: number) => (v < -64 ? -128 : v < 64 ? 0 : 128) + (random() - 0.5) * 0.1;
    return { origin: [i % 2 ? x : near(x), 200, i % 3 ? z : near(z)], dir: [0, -1, 0], tmin: 0, tmax: 1e4 };
  });
  const hits = await traceFile(device, file, rays);
  let [worst, flat] = [0, 0];
  hits.forEach(({ smooth, normal }, i) => {
    const right = slope(rays[i].origin[0], rays[i].origin[2]);
    const off = (v: number[]) => Math.acos(Math.min(1, unit(v).reduce((n, x, a) => n + x * right[a], 0)));
    worst = Math.max(worst, off(smooth));
    flat = Math.max(flat, off(normal));
  });
  // In radians. Heights are rounded to 1/128, which turns a slope over 2 voxels by up to 0.0055.
  expect(worst).toBeLessThan(0.006);
  expect(flat).toBeGreaterThan(worst * 3);
  expect(new Set(hits.map(({ grid }) => grid))).toEqual(new Set([0, 1]));
  device.destroy();
});

test.skipIf(!gpu)('the light gets flat as cells get smaller than four pixels', async () => {
  const device = await requestDevice();
  const file = groundFile({ size: [300, 280], first: [-20, 30], height: (x, z) => 10 * noise(x, z) });
  const random = mulberry32(9);
  const places = Array.from({ length: 300 }, () => [random() * 298 - 20, random() * 278 + 30]);
  /** From above, with pixels that are as wide everywhere. */
  const look = (width: number) => traceFile(device, file, places.map(([x, z]) => ({ origin: [x, 100, z], dir: [0, -1, 0], tmin: 0, tmax: 1e4, width })));
  const near = await look(0);
  for (const [width, flat] of [[0.25, 0], [0.3125, 0.15625], [0.375, 0.5], [0.5, 1], [1.9, 1], [2, 1]]) {
    const hits = await look(width);
    let most = 0;
    hits.forEach(({ grid, smooth, normal }, i) => {
      expect(grid).toBe(width < 2 ? 0 : 1);
      smooth.forEach((v, a) => (most = Math.max(most, Math.abs(v - (flat === 1 ? normal[a] : near[i].smooth[a] * (1 - flat) + normal[a] * flat)))));
    });
    expect(most).toBeLessThan(0.001);
  }
  // Or there would be nothing to fade.
  expect(Math.max(...near.map(({ smooth, normal }) => Math.abs(smooth[0] - normal[0])))).toBeGreaterThan(2);
  device.destroy();
});

// Streams

/** Rays through each pixel of a picture, and its view for a stream. */
function lookAt(eye: P, at: P, pixels: number): { view: View; rays: Ray[] } {
  const angle = 0.8;
  const clip = mat4.multiply(mat4.perspective(angle, 1, 0.1, 10000), mat4.lookAt(eye, at, [0, 1, 0]));
  const unproject = mat4.inverse(clip);
  const spread = (2 * Math.tan(angle / 2)) / pixels;
  const rays = Array.from({ length: pixels * pixels }, (_, i): Ray => {
    const [x, y] = [i % pixels, Math.floor(i / pixels)].map((v) => ((v + 0.5) / pixels) * 2 - 1);
    const [px, py, pz, pw] = [0, 1, 2, 3].map((row) => unproject[row] * x + unproject[4 + row] * y + unproject[8 + row] * 0.5 + unproject[12 + row]);
    return { origin: eye, dir: unit([px / pw - eye[0], py / pw - eye[1], pz / pw - eye[2]]), tmin: 0, tmax: 1e4, spread };
  });
  return { view: { eye, spread, planes: frustumPlanes(clip) }, rays };
}

test.skipIf(!gpu)('a stream has the picture of the whole file in a small budget, and no holes on the way', async () => {
  const device = await requestDevice();
  const [width, depth] = [1400, 1100];
  // Mountains, so that a tile is far from y = 0.
  const heights = Float32Array.from({ length: width * depth }, (_, i) => 400 + 6 * hill((i % width) / 3, Math.floor(i / width) / 3));
  heights[700 * width + 900] = NaN;
  const { bytes } = await importHeights(heights, { width, depth, voxelsPerUnit: 1 });
  const file = await decodePicoVDB(bytes);
  const read = memoryRange(bytes);
  /** Requests wait here until the test lets them go. */
  const waiting: (() => void)[] = [];
  let isSlow = false;
  let onload = () => {};
  const budget = 800_000; // room for 17 tiles
  const stream = await PicoVDBStream.open(device, async (offset, size) => {
    if (isSlow) await new Promise<void>((go) => waiting.push(go));
    return read(offset, size);
  }, { budget, onload: () => onload() });
  isSlow = true;
  expect(stream.status).toMatchObject({ loaded: 1 });
  expect(stream.textures.size).toBeLessThan(budget + (1 << 20));
  expect(file.heights.length / PAGE).toBe(stream.status.total);
  expect(stream.status.total * 45_242).toBeGreaterThan(budget * 7);

  const arrays = Object.values(stream.buffers);
  const levels = new Set<number>();
  let checked = 0;
  for (const [eye, at] of [[[200, 560, 200], [700, 400, 600]], [[1300, 540, 1000], [900, 400, 600]], [[700, 2500, 550], [700, 400, 551]], [[60, 700, 1000], [500, 380, 700]], [[200, 560, 200], [700, 400, 600]]] as [P, P][]) {
    const { view, rays } = lookAt(eye, at, 48);
    const whole = await traceFile(device, file, rays);
    /** Rays that go well into the ground, for which the levels can't differ. */
    const deep = whole.map(({ distance }, i) => distance >= 0 && rays[i].origin[1] + rays[i].dir[1] * (distance + 60) < 300);
    const checkHoles = async () => {
      const hits = await traceGround(device, arrays, stream.textures, rays);
      expect(hits.filter(({ distance }, i) => deep[i] && distance < 0)).toEqual([]);
      return hits;
    };
    const checks: Promise<unknown>[] = [];
    onload = () => void (checks.length < 8 && checks.push(checkHoles()));
    stream.update([view]);
    await checkHoles();
    // Answers come one by one, the last request first.
    const isDone = stream.settled().then(() => true);
    while (!(await Promise.race([isDone, new Promise<false>((next) => setTimeout(() => next(false), 1))]))) waiting.pop()?.();
    await Promise.all(checks);
    checked += checks.length;
    // The table has the pages of what is loaded, and no others.
    const words = await readBackU32(device, stream.buffers.values, stream.buffers.values.size / 4);
    const pages = stream['entries'].map(({ table }) => words[table!]);
    expect(pages).toEqual(stream['entries'].map(({ state, room }) => (state === 'loaded' ? room!.tiles.start : NONE)));
    expect(stream.pending).toBe(0);
    // A ray from above meets the ground where heightAt says, in the finest level that is loaded there.
    const places = Array.from({ length: 300 }, (_, i) => [((i * 0.6180339887) % 1) * (width - 1), ((i * 0.7548776662) % 1) * (depth - 1)]);
    const above = await traceGround(device, arrays, stream.textures, places.map(([x, z]) => ({ origin: [x, 1000, z], dir: [0, -1, 0], tmin: 0, tmax: 2000 })));
    above.forEach(({ distance }, i) => expect(Math.abs(stream.heightAt(0, places[i][0], places[i][1])! - (1000 - distance))).toBeLessThan(0.002));
    const settled = await checkHoles();
    settled.forEach(({ steps, ...hit }, i) => {
      const { steps: _, ...right } = whole[i];
      if (hit.distance !== right.distance) throw new Error(`ray ${i}: ${JSON.stringify(hit)} instead of ${JSON.stringify(right)}`);
      expect(hit).toEqual(right);
      if (hit.distance >= 0) levels.add(hit.grid);
    });
  }
  expect(checked).toBeGreaterThan(10);
  expect(levels.size).toBeGreaterThan(2);

  // With everything loaded, it has the heights of the source, up to the last columns of the ground.
  const whole = await PicoVDBStream.open(device, read);
  whole.update([{ eye: [0, 0, 0], spread: 1e-9 }]);
  await whole.settled();
  expect(whole.status.loaded).toBe(whole.status.total);
  const [right, bottom] = [width - 1, depth - 1];
  for (const [x, z] of [[0, 0], [right, 0], [0, bottom], [right, bottom], [127, 128], [128, 640], [1000, 777]]) {
    expect(Math.abs(whole.heightAt(0, x, z)! - heights[z * width + x])).toBeLessThanOrEqual(1 / 256 + 1e-4);
  }
  for (const [x, z] of [[-0.01, 5], [5, -0.01], [right + 0.01, 5], [5, bottom + 0.01], [NaN, 5]]) expect(whole.heightAt(0, x, z)).toBeNull();
  expect(stream.status.loaded).toBeLessThan(18);
  stream.destroy();
  await expect(PicoVDBStream.open(device, read, { budget: 40_000 })).rejects.toThrow('over the budget');
  device.destroy();
});

test.skipIf(!gpu)('a stream takes whole layers of tiles, and no more than its budget', async () => {
  const device = await requestDevice();
  const [width, depth] = [3, 40_000]; // over 600 tiles in a long strip
  const { bytes } = await makeHills(width, depth);
  for (const [tiles, layers] of [[300, 1], [600, 2]]) {
    const budget = tiles * 45_242;
    const stream = await PicoVDBStream.open(device, memoryRange(bytes), { budget });
    expect(stream.status.total).toBeGreaterThan(600);
    expect(stream.textures.heights.depthOrArrayLayers).toBe(layers);
    expect(stream.textures.size).toBeGreaterThanOrEqual(layers * 256 * 45_242);
    expect(stream.textures.size).toBeLessThan(budget);
    stream.update([{ eye: [1, 50, 0], spread: 1e-9 }]);
    await stream.settled();
    expect(stream.status.loaded).toBe(layers * 256);
    // Each tile is where the table says, in any layer.
    const places = Array.from({ length: 1000 }, (_, i) => [1, i * 39 + 0.5]);
    const hits = await traceGround(device, Object.values(stream.buffers), stream.textures, places.map(([x, z]) => ({ origin: [x, 100, z], dir: [0, -1, 0], tmin: 0, tmax: 200 })));
    let finest = 0;
    hits.forEach(({ distance, grid }, i) => {
      const [x, z] = places[i];
      if (grid === 0) expect(Math.abs(100 - distance - (hill(x, z - 0.5) + hill(x, z + 0.5)) / 2)).toBeLessThan(0.005);
      finest += Number(grid === 0);
    });
    expect(finest).toBeGreaterThan(100);
    stream.destroy();
  }
  device.destroy();
});

test.skipIf(!gpu)('the library says how high the ground is where a ray from above hits it', async () => {
  const [width, depth] = [400, 300];
  const { bytes } = await makeHills(width, depth, {}, 130 * width + 7); // the finest level lacks the tile from (0, 128) to (128, 256)
  const file = await decodePicoVDB(bytes);
  const places = Array.from({ length: 2000 }, (_, i) => [((i * 0.6180339887) % 1) * (width - 1), ((i * 0.7548776662) % 1) * (depth - 1)].map(Math.fround));
  const device = await requestDevice();
  const hits = await traceFile(device, file, places.map(([x, z]) => ({ origin: [x, 60, z], dir: [0, -1, 0], tmin: 0, tmax: 200 })));
  device.destroy();

  const ex = await instantiate();
  const out = stage(ex, new Uint8Array(16));
  check(ex, 'open', ex.picovdb_heights_open(stage(ex, bytes), bytes.length, out));
  const heights = new DataView(ex.memory.buffer).getUint32(out, true);
  const levels = new Set<number>();
  hits.forEach(({ distance, grid, normal }, i) => {
    expect(ex.picovdb_heights_at(heights, places[i][0], places[i][1], out, out + 4)).toBe(1);
    const [height, ...slopes] = new Float32Array(ex.memory.buffer, out, 3);
    expect(Math.abs(60 - distance - height)).toBeLessThan(0.001);
    // At a side of a cell, rounding can put the ray in the next one.
    if (places[i].every((v) => Math.abs(v - Math.round(v)) > 1e-3)) slopes.forEach((slope, a) => expect(Math.abs(slope + normal[a * 2])).toBeLessThan(0.001));
    levels.add(grid);
  });
  expect([...levels].sort()).toEqual([0, 1]);
  ex.picovdb_heights_free(heights);
});
