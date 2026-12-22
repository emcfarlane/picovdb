// The .pvdb file format: reading files into the arrays that the GPU binds,
// and writing them back.
//
// laze/file.json declares the file and laze/gpu.json the arrays. gen/ has the
// code made from both. A file keeps what the arrays can't derive: masks,
// values, and sizes. Counts, offsets, and parents are worked out on reading.

import * as pvdb from './gen/file.ts';
import * as gpu from './gen/gpu.ts';
import { ROOT, fixed, read, write, type Type } from './laze.ts';

export const PICOVDB_VERSION = 1;

// Words of each node, and where its mask words start. A mask word is a state,
// a value, and the counts before it.
export const UPPER_U32 = gpu.Upper.size / 4;
export const LOWER_U32 = gpu.Lower.size / 4;
export const LEAF_U32 = gpu.Leaf.size / 4;
const NODE_HEAD = 4;
const UPPER_WORDS = 1024;
const LOWER_WORDS = 128;
const LEAF_WORDS = 16;

/** No coarser grid, or no colors. */
export const NONE = 0xffffffff;

/** Where the values of the first grid start, in bytes. Value indices 0 and 1 stand for outside and inside, so no value has them. */
export const VALUES_START = 8;

const FORMAT_SIZE: Record<gpu.Format, number> = { u8: 1, u16: 2, f16: 2, f32: 4 };
/** The largest stored value of a format, which is what a channel's max stands for. */
const FORMAT_MAX: Record<gpu.Format, number> = { u8: 255, u16: 65535, f16: 1, f32: 1 };

export type { Format, Kind } from './gen/gpu.ts';
export type PicoVDBGrid = gpu.Grid;

/** The grids of a file, as the arrays that shaders bind. gridBytes gives the array of the grids themselves. */
export interface PicoVDBFile {
  /** The name of each grid of the file. */
  names: string[];
  /** The grids of the file at full resolution, in the order of names, then their coarser levels. */
  grids: PicoVDBGrid[];
  /** Two words per upper node. */
  roots: Uint32Array<ArrayBuffer>;
  uppers: Uint32Array<ArrayBuffer>;
  lowers: Uint32Array<ArrayBuffer>;
  leaves: Uint32Array<ArrayBuffer>;
  /** The values of every grid, each in its own format. The colors of a painted grid follow its values. */
  values: Uint8Array<ArrayBuffer>;
}

/** The format and kind of a grid's values, by name. */
export function gridType(grid: PicoVDBGrid): { format: gpu.Format; kind: gpu.Kind } {
  return { format: gpu.Format.cases[grid.format], kind: gpu.Kind.cases[grid.kind] };
}

/** The grids as the bytes of their array. */
export function gridBytes(grids: PicoVDBGrid[]): Uint8Array<ArrayBuffer> {
  return write(fixed(gpu.Grid, grids.length), grids).slice(ROOT);
}

/** A grid of f32 distances in voxels, the background halfWidth away. */
export function distanceGrid(halfWidth: number, upperCount: number, boundsMin: number[], boundsMax: number[]): PicoVDBGrid {
  return {
    upperStart: 0,
    upperCount,
    coarser: NONE,
    format: gpu.Format.cases.indexOf('f32'),
    boundsMin,
    valueMin: 0,
    boundsMax,
    valueScale: 1,
    outside: halfWidth,
    inside: -halfWidth,
    kind: gpu.Kind.cases.indexOf('distance'),
    colors: NONE,
  };
}

export function rootKey(origin: ArrayLike<number>): [number, number] {
  const [x, y, z] = [origin[0] >>> 12, origin[1] >>> 12, origin[2] >>> 12];
  return [(z | (y << 21)) >>> 0, ((x << 10) | (y >>> 11)) >>> 0];
}

export function rootOrigin(key0: number, key1: number): [number, number, number] {
  return [(key1 >>> 10) << 12, ((key0 >>> 21) | ((key1 & 0x3ff) << 11)) << 12, (key0 & 0x1fffff) << 12];
}

export function popcount(v: number): number {
  v -= (v >>> 1) & 0x55555555;
  v = (v & 0x33333333) + ((v >>> 2) & 0x33333333);
  return Math.imul((v + (v >>> 4)) & 0x0f0f0f0f, 0x01010101) >>> 24;
}

/** The children or surface voxels of a node, and the values it stores itself. */
function countNode(node: Uint32Array, at: number, words: number): [number, number] {
  const last = at + NODE_HEAD + (words - 1) * 3;
  const both = node[last] & node[last + 1];
  const values = words === LEAF_WORDS ? node[last + 1] : node[last + 1] & ~node[last];
  return [(node[last + 2] >>> 16) + popcount(both), (node[last + 2] & 0xffff) + popcount(values)];
}

/** The leaves of one grid, the index of their first value and the end of their last, and the surface voxels. */
export function gridLeaves(file: PicoVDBFile, index: number): { leafStart: number; leafCount: number; valueStart: number; valueEnd: number; surfaceVoxels: number } {
  const { grids, uppers, lowers, leaves } = file;
  if (!grids[index]) throw new Error(`grid ${index} of a file with ${grids.length}`);
  // Every node's base is the count of what came before it, also when it has no children.
  const firstLeaf = (upper: number) => {
    const lower = upper * UPPER_U32 < uppers.length ? uppers[upper * UPPER_U32] : lowers.length / LOWER_U32;
    return lower * LOWER_U32 < lowers.length ? lowers[lower * LOWER_U32] : leaves.length / LEAF_U32;
  };
  const leafStart = firstLeaf(grids[index].upperStart);
  const leafCount = firstLeaf(grids[index].upperStart + grids[index].upperCount) - leafStart;
  if (leafCount === 0) return { leafStart, leafCount, valueStart: 0, valueEnd: 0, surfaceVoxels: 0 };
  const last = (leafStart + leafCount - 1) * LEAF_U32;
  const [surface, values] = countNode(leaves, last, LEAF_WORDS);
  return { leafStart, leafCount, valueStart: leaves[leafStart * LEAF_U32 + 2], valueEnd: leaves[last + 2] + values, surfaceVoxels: leaves[last] + surface };
}

// Reading

async function through(bytes: Uint8Array<ArrayBuffer>, stream: CompressionStream | DecompressionStream): Promise<Uint8Array<ArrayBuffer>> {
  return new Uint8Array(await new Response(new Blob([bytes]).stream().pipeThrough(stream)).arrayBuffer());
}

/** Reads the head of a file, which says where everything else is. */
function readHead(bytes: Uint8Array<ArrayBuffer>): pvdb.Head {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (bytes.length < ROOT + pvdb.Head.size || new TextDecoder().decode(bytes.subarray(0, 4)) !== 'PVDB') throw new Error('not a PicoVDB file');
  const version = view.getUint16(4, true);
  if (version !== PICOVDB_VERSION || view.getUint16(6, true) !== 0) throw new Error(`unsupported PicoVDB version ${version}, expected ${PICOVDB_VERSION}`);
  const size = view.getUint32(ROOT, true);
  if (size > bytes.length) throw new Error(`truncated PicoVDB file: ${bytes.length} bytes, the head has ${size}`);
  return read(pvdb.Head, bytes.subarray(0, size));
}

/** The first channel of a grid. Checks that this reader knows the tree and the channel. */
function shapeOf(grid: pvdb.Grid): pvdb.Channel & { name: gpu.Kind } {
  if (grid.tree.join() !== '5,4,3') throw new Error(`unsupported tree ${grid.tree.join()}, expected 5,4,3`);
  const [shape] = grid.channels;
  if (!shape || !gpu.Kind.cases.includes(shape.name as gpu.Kind)) throw new Error(`unsupported shape ${shape?.name}, expected ${gpu.Kind.cases.join(' or ')}`);
  if (shape.on !== 'active' || shape.components !== 1) throw new Error('a shape has one number per active voxel');
  if (shape.coding === 'delta' && FORMAT_MAX[shape.format] === 1) throw new Error(`${shape.format} values can't be delta coded`);
  return shape as pvdb.Channel & { name: gpu.Kind };
}

/** The channel with the colors of a grid, if it has paint, and where its values are in a block. */
function colorOf(grid: pvdb.Grid): { channel: pvdb.Channel; index: number } | null {
  const index = grid.channels.findIndex((channel) => channel.name === 'color');
  if (index < 0) return null;
  const channel = grid.channels[index];
  if (channel.on !== 'surface' || channel.format !== 'u8' || channel.components !== 4) throw new Error('a color has four u8 numbers per surface voxel');
  return { channel, index };
}

/** Reads a .pvdb file. Throws when it is not complete and valid. */
export async function decodePicoVDB(data: ArrayBuffer | Uint8Array<ArrayBuffer>): Promise<PicoVDBFile> {
  const bytes = data instanceof Uint8Array ? data : new Uint8Array(data);
  const head = readHead(bytes);

  const readBlock = async <T extends { masks: Uint32Array; channels: Uint8Array[] }>(type: Type<T>, offset: number, size: number, words: number): Promise<T> => {
    if (offset + size > bytes.length) throw new Error(`truncated PicoVDB file: ${bytes.length} bytes, a block ends at ${offset + size}`);
    const stored = bytes.subarray(offset, offset + size);
    const block = read(type, head.compression === 'gzip' ? await through(stored, new DecompressionStream('gzip')) : stored);
    if (block.masks.length !== words * 2) throw new Error(`a node has ${block.masks.length} mask words, expected ${words * 2}`);
    return block;
  };

  // Full resolution first, so that grid i of the file is grid i here.
  const levels = head.grids.map((grid) => ({ shape: shapeOf(grid), color: colorOf(grid), grid }));
  const order: { shape: pvdb.Channel & { name: gpu.Kind }; color: ReturnType<typeof colorOf>; level: pvdb.Level; coarser: number }[] = [];
  for (let n = 0; levels.some(({ grid }) => n < grid.levels.length); n++) {
    const at = levels.filter(({ grid }) => n < grid.levels.length);
    let coarser = order.length + at.length;
    for (const { shape, color, grid } of at) order.push({ shape, color, level: grid.levels[n], coarser: n + 1 < grid.levels.length ? coarser++ : NONE });
  }
  if (levels.some(({ grid }) => grid.levels.length === 0)) throw new Error('a grid has no levels');

  // The upper blocks have the counts of their regions, which place everything.
  const uppers = await Promise.all(order.map(({ level }) => Promise.all(level.uppers.map((u) => readBlock(pvdb.UpperBlock, Number(u.offset), u.size, UPPER_WORDS)))));
  const count = (of: (region: pvdb.Region) => number) => uppers.flat().reduce((n, block) => block.regions.reduce((m, region) => m + of(region), n), 0);
  const upperCount = uppers.flat().length;
  const file: PicoVDBFile = {
    names: head.grids.map((grid) => grid.name),
    grids: [],
    roots: new Uint32Array(upperCount * 2),
    uppers: new Uint32Array(upperCount * UPPER_U32),
    lowers: new Uint32Array(count(() => 1) * LOWER_U32),
    leaves: new Uint32Array(count((region) => region.leaves) * LEAF_U32),
    values: new Uint8Array(0),
  };

  let upper = 0;
  let lower = 0;
  let leaf = 0;
  let valueBytes = VALUES_START;
  const regions: (() => Promise<void>)[] = [];
  order.forEach(({ shape, color, level, coarser }, g) => {
    const size = FORMAT_SIZE[shape.format];
    let value = alignTo(valueBytes, 4) / size;
    let surface = 0;
    const grid: PicoVDBGrid = {
      upperStart: upper,
      upperCount: level.uppers.length,
      coarser,
      format: gpu.Format.cases.indexOf(shape.format),
      boundsMin: level.boundsMin,
      valueMin: shape.min,
      boundsMax: level.boundsMax,
      valueScale: Math.fround((shape.max - shape.min) / FORMAT_MAX[shape.format]),
      outside: shape.outside,
      inside: shape.inside,
      kind: gpu.Kind.cases.indexOf(shape.name),
      colors: NONE,
    };
    file.grids.push(grid);
    level.uppers.forEach((entry, u) => {
      const block = uppers[g][u];
      if (entry.origin.some((v) => v & 4095)) throw new Error(`an upper node at ${entry.origin.join()} is not on a 4096 voxel boundary`);
      file.roots.set(rootKey(entry.origin), upper * 2);
      const [children, tiles] = putNode(file.uppers, upper * UPPER_U32, [lower, 0, value, 0], block.masks, 0, UPPER_WORDS);
      if (children !== block.regions.length) throw new Error(`an upper node has ${children} children and ${block.regions.length} regions`);
      const slots = children > 0 ? childSlots(block.masks) : [];
      const tileStart = value;
      regions.push(async () => putValues(file.values, shape, block.channels[0], [[tileStart, tiles]], tiles));
      value += tiles;
      let offset = Number(entry.regions);
      block.regions.forEach((region, r) => {
        const place = { offset, upper, lower: lower++, leaf, value, surface, slot: slots[r] };
        regions.push(async () => {
          const block = await readBlock(pvdb.RegionBlock, place.offset, region.size, LOWER_WORDS);
          putRegion(file, shape, region, place, block);
          if (color) putValues(file.values, color.channel, block.channels[color.index], [...leafColors(file, grid, place.lower)], region.surface);
        });
        offset += region.size;
        leaf += region.leaves;
        value += region.values;
        surface += region.surface;
      });
      upper++;
    });
    valueBytes = value * size;
    if (color) {
      grid.colors = alignTo(valueBytes, 4) / 4;
      valueBytes = (grid.colors + surface) * 4;
    }
  });
  file.values = new Uint8Array(alignTo(valueBytes, 16));
  await Promise.all(regions.map((run) => run()));
  return file;
}

const alignTo = (n: number, align: number) => Math.ceil(n / align) * align;

/** The slots that hold children, in order. */
function childSlots(masks: Uint32Array): number[] {
  const slots: number[] = [];
  const words = masks.length / 2;
  for (let w = 0; w < words; w++) {
    for (let both = masks[w] & masks[words + w]; both !== 0; both &= both - 1) slots.push(w * 32 + 31 - Math.clz32(both & -both));
  }
  return slots;
}

/** Writes a node from its state and value words, and the counts before each word. Returns its totals, as countNode does. */
function putNode(out: Uint32Array, at: number, head: [number, number, number, number], masks: Uint32Array, from: number, words: number): [number, number] {
  out.set(head, at);
  let children = 0;
  let values = 0;
  for (let w = 0, e = at + NODE_HEAD; w < words; w++, e += 3) {
    const state = masks[from + w];
    const value = masks[from + words + w];
    out[e] = state;
    out[e + 1] = value;
    out[e + 2] = (children << 16) | values;
    children += popcount(state & value);
    values += popcount(words === LEAF_WORDS ? value : value & ~state);
  }
  return [children, values];
}

function putRegion(
  file: PicoVDBFile,
  shape: pvdb.Channel,
  region: pvdb.Region,
  place: { upper: number; lower: number; leaf: number; value: number; surface: number; slot: number },
  block: pvdb.RegionBlock,
): void {
  const [children, tiles] = putNode(file.lowers, place.lower * LOWER_U32, [place.leaf, place.upper, place.value, place.slot], block.masks, 0, LOWER_WORDS);
  if (children !== region.leaves || block.leaves.length !== children * LEAF_WORDS * 2) throw new Error(`a region has ${children} children, and masks for ${block.leaves.length / LEAF_WORDS / 2} of ${region.leaves} leaves`);
  const runs: [number, number][] = [[place.value, tiles]];
  let value = place.value + tiles;
  let surface = place.surface;
  childSlots(block.masks).forEach((slot, i) => {
    const [crossings, values] = putNode(file.leaves, (place.leaf + i) * LEAF_U32, [surface, place.lower, value, slot], block.leaves, i * LEAF_WORDS * 2, LEAF_WORDS);
    runs.push([value, values]);
    surface += crossings;
    value += values;
  });
  if (surface - place.surface !== region.surface) throw new Error(`a region has ${surface - place.surface} surface voxels, expected ${region.surface}`);
  putValues(file.values, shape, block.channels[0], runs, region.values);
}

/** How a channel stores a value. */
type Coded = Pick<pvdb.Channel, 'format' | 'components' | 'coding'>;

/** Decodes the values of a block into runs of [first index, count]. */
function putValues(out: Uint8Array, { format, components, coding }: Coded, stored: Uint8Array | undefined, runs: [number, number][], count: number): void {
  const size = FORMAT_SIZE[format] * components;
  const total = runs.reduce((n, [, values]) => n + values, 0);
  if (total !== count || (stored?.length ?? 0) !== count * size) throw new Error(`a block has ${stored?.length ?? 0} bytes of values and ${total} slots for them, expected ${count} values`);
  if (!stored) return;
  let from = 0;
  if (coding === 'raw') {
    for (const [first, values] of runs) {
      out.set(stored.subarray(from, from + values * size), first * size);
      from += values * size;
    }
  } else if (format === 'u8') {
    for (const [first, values] of runs) {
      const start = first * size;
      for (let i = start; i < start + values * size; i++) out[i] = stored[from++] + (i < start + size ? 128 : out[i - size]);
    }
  } else {
    for (const [first, values] of runs) {
      let value = 32768;
      for (let i = first; i < first + values; i++, from++) {
        value = (value + stored[from] + (stored[count + from] << 8)) & 0xffff;
        out[i * 2] = value;
        out[i * 2 + 1] = value >>> 8;
      }
    }
  }
}

/** The colors of each leaf of a lower node, as runs of [first index, count]. */
function* leafColors({ lowers, leaves }: PicoVDBFile, grid: PicoVDBGrid, lower: number): Generator<[number, number]> {
  const at = lower * LOWER_U32;
  const [count] = countNode(lowers, at, LOWER_WORDS);
  for (let leaf = lowers[at] * LEAF_U32, end = leaf + count * LEAF_U32; leaf < end; leaf += LEAF_U32) {
    yield [grid.colors + leaves[leaf], countNode(leaves, leaf, LEAF_WORDS)[0]];
  }
}

// Writing

/** How a value of the shape is stored. Only integers can be stored as differences. */
const shapeCoded = (format: gpu.Format): Coded => ({ format, components: 1, coding: FORMAT_MAX[format] === 1 ? 'raw' : 'delta' });
const COLOR = { format: 'u8', components: 4, coding: 'delta' } as const satisfies Coded;

/** The inverse of putValues. */
function takeValues(from: Uint8Array, { format, components, coding }: Coded, runs: [number, number][]): Uint8Array {
  const size = FORMAT_SIZE[format] * components;
  const count = runs.reduce((n, [, values]) => n + values, 0);
  const stored = new Uint8Array(count * size);
  let to = 0;
  for (const [first, values] of runs) {
    if (coding === 'raw') {
      stored.set(from.subarray(first * size, (first + values) * size), to);
      to += values * size;
    } else if (format === 'u8') {
      const start = first * size;
      for (let i = start; i < start + values * size; i++) stored[to++] = from[i] - (i < start + size ? 128 : from[i - size]);
    } else {
      let last = 32768;
      for (let i = first; i < first + values; i++, to++) {
        const value = from[i * 2] | (from[i * 2 + 1] << 8);
        stored[to] = value - last;
        stored[count + to] = (value - last) >> 8;
        last = value;
      }
    }
  }
  return stored;
}

/** Copies a node's state words, then its value words. */
function takeMasks(node: Uint32Array, at: number, words: number, out: Uint32Array, to: number): void {
  for (let w = 0, e = at + NODE_HEAD; w < words; w++, e += 3) {
    out[to + w] = node[e];
    out[to + words + w] = node[e + 1];
  }
}

function regionBlock(file: PicoVDBFile, grid: PicoVDBGrid, lower: number): { block: pvdb.RegionBlock; region: pvdb.Region } {
  const at = lower * LOWER_U32;
  const [count, tiles] = countNode(file.lowers, at, LOWER_WORDS);
  const masks = new Uint32Array(LOWER_WORDS * 2);
  takeMasks(file.lowers, at, LOWER_WORDS, masks, 0);
  const leaves = new Uint32Array(count * LEAF_WORDS * 2);
  const runs: [number, number][] = [[file.lowers[at + 2], tiles]];
  let surface = 0;
  for (let i = 0; i < count; i++) {
    const leaf = (file.lowers[at] + i) * LEAF_U32;
    takeMasks(file.leaves, leaf, LEAF_WORDS, leaves, i * LEAF_WORDS * 2);
    const [crossings, values] = countNode(file.leaves, leaf, LEAF_WORDS);
    runs.push([file.leaves[leaf + 2], values]);
    surface += crossings;
  }
  const values = runs.reduce((n, [, run]) => n + run, 0);
  const channels = [takeValues(file.values, shapeCoded(gridType(grid).format), runs)];
  if (grid.colors !== NONE) channels.push(takeValues(file.values, COLOR, [...leafColors(file, grid, lower)]));
  return { block: { masks, leaves, channels }, region: { size: 0, leaves: count, values, surface } };
}

export interface EncodeOptions {
  /** How each block is compressed. The default is gzip. */
  compression?: pvdb.Compression;
}

/** Writes a .pvdb file. */
export async function encodePicoVDB(file: PicoVDBFile, options: EncodeOptions = {}): Promise<Uint8Array<ArrayBuffer>> {
  const compression = options.compression ?? 'gzip';
  const pack = async <T>(type: Type<T>, value: T) => {
    const block = write(type, value);
    return compression === 'gzip' ? await through(block, new CompressionStream('gzip')) : block;
  };

  // Blocks follow the head, whose size is not known yet, so offsets count from its end at first.
  const blocks: Uint8Array<ArrayBuffer>[] = [];
  let end = 0;
  const append = (block: Uint8Array<ArrayBuffer>) => {
    blocks.push(block);
    end += block.length;
    return end - block.length;
  };

  const grids: pvdb.Grid[] = [];
  for (const [index, name] of file.names.entries()) {
    const chain: PicoVDBGrid[] = [];
    for (let i = index; i !== NONE; i = file.grids[i].coarser) chain.push(file.grids[i]);
    const { format, kind } = gridType(chain[0]);
    const { valueMin: min, valueScale, outside, inside } = chain[0];
    // One channel describes the values of every level.
    for (const key of ['format', 'kind', 'valueMin', 'valueScale', 'outside', 'inside'] as const) {
      if (chain.some((grid) => grid[key] !== chain[0][key])) throw new Error(`the levels of grid ${index} differ in ${key}`);
    }
    const painted = chain[0].colors !== NONE;
    if (chain.some((grid) => (grid.colors !== NONE) !== painted)) throw new Error(`only some levels of grid ${index} have paint`);
    const levels: pvdb.Level[] = [];
    // The coarsest level comes first in the file, so a reader has something to show early.
    for (const grid of chain.reverse()) {
      const uppers = await Promise.all(Array.from({ length: grid.upperCount }, async (_, u) => {
        const upper = grid.upperStart + u;
        const at = upper * UPPER_U32;
        const [count, tiles] = countNode(file.uppers, at, UPPER_WORDS);
        const packed = await Promise.all(Array.from({ length: count }, async (_, r) => {
          const { block, region } = regionBlock(file, grid, file.uppers[at] + r);
          const bytes = await pack(pvdb.RegionBlock, block);
          return { bytes, region: { ...region, size: bytes.length } };
        }));
        const masks = new Uint32Array(UPPER_WORDS * 2);
        takeMasks(file.uppers, at, UPPER_WORDS, masks, 0);
        // Constant slots have no surface, so no colors.
        const channels = [takeValues(file.values, shapeCoded(format), [[file.uppers[at + 2], tiles]])];
        if (painted) channels.push(new Uint8Array(0));
        const bytes = await pack(pvdb.UpperBlock, { masks, regions: packed.map(({ region }) => region), channels });
        return { bytes, regions: packed.map((p) => p.bytes), origin: rootOrigin(file.roots[upper * 2], file.roots[upper * 2 + 1]) };
      }));
      const offsets = uppers.map(({ bytes }) => append(bytes));
      levels.unshift({
        boundsMin: grid.boundsMin,
        boundsMax: grid.boundsMax,
        uppers: uppers.map(({ bytes, regions, origin }, u) => {
          const first = end;
          regions.forEach(append);
          return { origin, size: bytes.length, offset: BigInt(offsets[u]), regions: BigInt(first) };
        }),
      });
    }
    const channels: pvdb.Channel[] = [{ name: kind, on: 'active', ...shapeCoded(format), min, max: min + valueScale * FORMAT_MAX[format], outside, inside }];
    if (painted) channels.push({ name: 'color', on: 'surface', ...COLOR, min: 0, max: 1, outside: 0, inside: 0 });
    grids.push({ name, tree: new Uint8Array([5, 4, 3]), channels, levels });
  }

  const head: pvdb.Head = { size: 0, compression, grids };
  head.size = write(pvdb.Head, head).length;
  for (const upper of grids.flatMap((grid) => grid.levels).flatMap((level) => level.uppers)) {
    upper.offset += BigInt(head.size);
    upper.regions += BigInt(head.size);
  }
  const bytes = new Uint8Array(head.size + end);
  bytes.set(write(pvdb.Head, head));
  bytes.set(new TextEncoder().encode('PVDB'));
  new DataView(bytes.buffer).setUint16(4, PICOVDB_VERSION, true);
  let offset = head.size;
  for (const block of blocks) {
    bytes.set(block, offset);
    offset += block.length;
  }
  return bytes;
}

/** Fetches a .pvdb file. */
export async function fetchPicoVDB(url: string, options: RequestInit = {}): Promise<PicoVDBFile> {
  const headers = new Headers(options.headers);
  if (!headers.has('Accept')) headers.set('Accept', 'application/octet-stream');
  const response = await fetch(url, { ...options, headers });
  if (!response.ok) throw new Error(`Failed to load PicoVDB: ${response.status} ${response.statusText}`);
  return decodePicoVDB(await response.arrayBuffer());
}
