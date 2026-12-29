// The .pvdb file format: reading files into the arrays that the GPU binds,
// and writing them back.
//
// laze/file.json declares the file and laze/gpu.json the arrays. gen/ has the
// code made from both. A file keeps what the arrays can't derive: masks,
// values, and sizes. Counts, offsets, and parents are worked out on reading.

import * as pvdb from './gen/file.ts';
import * as gpu from './gen/gpu.ts';
import { ROOT, fixed, read as readLaze, write, type Type } from './laze.ts';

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

/** No coarser grid, or no colors and no positions. */
export const NONE = 0xffffffff;

/** Where the values of the first grid start, in bytes. Value indices 0 and 1 stand for outside and inside, so no value has them. */
export const VALUES_START = 8;

const FORMAT_SIZE: Record<gpu.Format, number> = { u8: 1, u16: 2, f16: 2, f32: 4 };
/** The stored value that stands for the max of a channel: the largest integer of the format, or 1 for floats. */
export const FORMAT_MAX: Record<gpu.Format, number> = { u8: 255, u16: 65535, f16: 1, f32: 1 };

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
  /** The values of every grid, each in its own format. The colors of a painted grid follow its values, and so do the positions of a grid of points. */
  values: Uint8Array<ArrayBuffer>;
  /** What the grids have besides these arrays, such as the velocities of points. All levels of a grid have the same ones. */
  channels: PicoVDBChannel[];
}

/** Data for each point of a grid of points, or for each surface voxel of another grid. A file can also have channels for all active voxels, which aren't read. */
export interface PicoVDBChannel {
  /** The index of its grid. */
  grid: number;
  name: string;
  on: 'points' | 'surface';
  format: gpu.Format;
  /** How many numbers each point or voxel has. */
  components: number;
  /** What a stored 0 stands for. */
  min: number;
  /** What the largest integer of the format stands for, or a stored 1 in a float format. */
  max: number;
  /** The numbers as the format stores them, without gaps. Points are in the order of their positions, and surface voxels in the order of the colors. */
  data: Uint8Array<ArrayBuffer>;
}

/** The numbers of a channel as floats, whatever its format. Number c of point i is at `i * components + c`. */
export function channelFloats({ format, min, max, data }: PicoVDBChannel): Float32Array<ArrayBuffer> {
  const { buffer, byteOffset, byteLength } = data;
  const count = byteLength / FORMAT_SIZE[format];
  // Older browsers have no Float16Array.
  const stored = format === 'f16' ? Float16Array : { u8: Uint8Array, u16: Uint16Array, f32: Float32Array }[format];
  const scale = (max - min) / FORMAT_MAX[format];
  const numbers = new Float32Array(new stored(buffer, byteOffset, count));
  // Much faster than Float32Array.from with a function.
  for (let i = 0; i < count; i++) numbers[i] = min + numbers[i] * scale;
  return numbers;
}

/** The fields of a grid without voxels. Its box is inside out. */
const EMPTY = { upperStart: 0, upperCount: 0, coarser: NONE, words: NONE, boundsMin: [0, 0, 0], boundsMax: [-1, -1, -1] } satisfies Partial<PicoVDBGrid>;

/** The format and kind of a grid's values, by name. For a grid of points, the format is that of the positions. */
export function gridType(grid: PicoVDBGrid): { format: gpu.Format; kind: gpu.Kind } {
  return { format: gpu.Format.cases[grid.format], kind: gpu.Kind.cases[grid.kind] };
}

/** The bytes of a color, or of a position, in the arrays. */
function wordSizeOf(grid: PicoVDBGrid): number {
  const { format, kind } = gridType(grid);
  return kind === 'points' ? 4 * FORMAT_SIZE[format] : 4;
}

/** The first leaf of a grid of points, and how many leaves, active voxels and points it has. picovdbGetPointPosition needs the leaves, and a draw call the points. The leaves have to follow each other, as in a file. Throws if the grid is of another kind. */
export function pointsOf({ grids, uppers, lowers, leaves, values }: PicoVDBFile, grid: number): { firstLeaf: number; leafCount: number; voxelCount: number; pointCount: number } {
  const { upperStart, upperCount, kind } = grids[grid];
  if (gpu.Kind.cases[kind] !== 'points') throw new Error(`grid ${grid} has no points`);
  let [firstLeaf, leafCount, voxelCount, pointCount] = [0, 0, 0, 0];
  for (let upper = upperStart; upper < upperStart + upperCount; upper++) {
    const [lowerCount] = countNode(uppers, upper * UPPER_U32, UPPER_WORDS);
    for (let i = 0; i < lowerCount; i++) {
      const lower = (uppers[upper * UPPER_U32] + i) * LOWER_U32;
      const [count] = countNode(lowers, lower, LOWER_WORDS);
      if (count > 0 && leafCount === 0) firstLeaf = lowers[lower];
      for (let leaf = 0; leaf < count; leaf++) voxelCount += countNode(leaves, (lowers[lower] + leaf) * LEAF_U32, LEAF_WORDS)[1];
      leafCount += count;
    }
  }
  if (leafCount > 0) {
    const last = (firstLeaf + leafCount - 1) * LEAF_U32;
    pointCount = leaves[last] + leafPoints(leaves, last, values);
  }
  return { firstLeaf, leafCount, voxelCount, pointCount };
}

/** The points of a leaf of a grid of points: its last value. */
function leafPoints(leaves: Uint32Array, leaf: number, values: Uint8Array): number {
  const [, count] = countNode(leaves, leaf, LEAF_WORDS);
  const last = (leaves[leaf + 2] + count - 1) * 2;
  return count === 0 ? 0 : values[last] | (values[last + 1] << 8);
}

/** The grids as the bytes of their array. */
export function gridBytes(grids: PicoVDBGrid[]): Uint8Array<ArrayBuffer> {
  return write(fixed(gpu.Grid, grids.length), grids).slice(ROOT);
}

export function rootKey(origin: ArrayLike<number>): [number, number] {
  const [x, y, z] = [origin[0] >>> 12, origin[1] >>> 12, origin[2] >>> 12];
  return [(z | (y << 21)) >>> 0, ((x << 10) | (y >>> 11)) >>> 0];
}

export function rootOrigin(key0: number, key1: number): [number, number, number] {
  return [(key1 >>> 10) << 12, ((key0 >>> 21) | ((key1 & 0x3ff) << 11)) << 12, (key0 & 0x1fffff) << 12];
}

/** @internal */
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

// Reading

async function through(bytes: Uint8Array<ArrayBuffer>, stream: CompressionStream | DecompressionStream): Promise<Uint8Array<ArrayBuffer>> {
  return new Uint8Array(await new Response(new Blob([bytes]).stream().pipeThrough(stream)).arrayBuffer());
}

/** Bytes of a file from offset, as many as size. Fewer come back only at the end of the file. */
export type ReadRange = (offset: number, size: number) => Promise<Uint8Array<ArrayBuffer>>;

interface Span {
  offset: number;
  size: number;
}

/** How much to read at first: the head of most files, and often the coarsest levels. */
const FIRST_READ = 1 << 16;
/** Spans this close are read together, since a request costs more than the bytes between them. */
const SPAN_GAP = 1 << 14;
const SPAN_MAX = 1 << 21;

/** Reads spans, those next to each other in one request. Gives the bytes of each. */
function readSpans(read: ReadRange, spans: Span[]): Promise<Uint8Array<ArrayBuffer>>[] {
  const out: Promise<Uint8Array<ArrayBuffer>>[] = [];
  const order = spans.map((_, i) => i).sort((i, j) => spans[i].offset - spans[j].offset);
  for (let first = 0; first < order.length; ) {
    const { offset } = spans[order[first]];
    let end = offset;
    let last = first;
    for (; last < order.length; last++) {
      const span = spans[order[last]];
      if (last > first && (span.offset > end + SPAN_GAP || span.offset + span.size > offset + SPAN_MAX)) break;
      end = Math.max(end, span.offset + span.size);
    }
    const bytes = read(offset, end - offset);
    for (const i of order.slice(first, last)) {
      const from = spans[i].offset - offset;
      out[i] = bytes.then((all) => {
        if (all.length < from + spans[i].size) throw new Error(`truncated PicoVDB file: a block ends at ${spans[i].offset + spans[i].size}, the file at ${offset + all.length}`);
        return all.subarray(from, from + spans[i].size);
      });
    }
    first = last;
  }
  return out;
}

/**
 * Reads the head of a file: the name and the levels of each grid, and where everything else is. Use
 * it to see what is in a file before you open it. Throws if the file isn't a PicoVDB file, has
 * another version, or ends before the head does.
 */
export async function readHead(read: ReadRange): Promise<pvdb.Head> {
  let bytes = await read(0, FIRST_READ);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (bytes.length < ROOT + pvdb.Head.size || new TextDecoder().decode(bytes.subarray(0, 4)) !== 'PVDB') throw new Error('not a PicoVDB file');
  const version = view.getUint16(4, true);
  if (version !== PICOVDB_VERSION || view.getUint16(6, true) !== 0) throw new Error(`unsupported PicoVDB version ${version}, expected ${PICOVDB_VERSION}`);
  const size = view.getUint32(ROOT, true);
  if (size > bytes.length) bytes = await read(0, size);
  if (size > bytes.length) throw new Error(`truncated PicoVDB file: ${bytes.length} bytes, the head has ${size}`);
  return readLaze(pvdb.Head, bytes.subarray(0, size));
}

/** The first channel of a grid. Checks that this reader knows the tree and the channel. */
function shapeOf(grid: pvdb.Grid): pvdb.Channel & { name: gpu.Kind } {
  if (grid.tree.join() !== '5,4,3') throw new Error(`unsupported tree ${grid.tree.join()}, expected 5,4,3`);
  const [shape] = grid.channels;
  if (!shape || !gpu.Kind.cases.includes(shape.name as gpu.Kind)) throw new Error(`unsupported shape ${shape?.name}, expected ${gpu.Kind.cases.join(' or ')}`);
  if (shape.on !== 'active' || shape.components !== 1) throw new Error('a shape has one number per active voxel');
  if (shape.name === 'points' && shape.format !== 'u16') throw new Error('the points of a voxel are counted in u16');
  if (shape.coding === 'planes') throw new Error('the values of a shape are raw or delta coded');
  if (shape.coding === 'delta' && FORMAT_MAX[shape.format] === 1) throw new Error(`${shape.format} values can't be delta coded`);
  return shape as pvdb.Channel & { name: gpu.Kind };
}

/** The channel whose values are words that follow those of the shape, and where it is in a block: the positions of a grid of points, or the colors of a grid with paint. */
function wordsOf(grid: pvdb.Grid): { channel: pvdb.Channel; index: number } | null {
  const isPoints = grid.channels[0].name === 'points';
  const index = grid.channels.findIndex((channel) => channel.name === (isPoints ? 'position' : 'color'));
  if (index < 0 && isPoints) throw new Error('a grid of points has no positions');
  if (index < 0) return null;
  const channel = grid.channels[index];
  if (isPoints && (channel.on !== 'points' || channel.components !== 3 || channel.coding !== codingOf(channel.format, 'points'))) throw new Error(`a position has three numbers per point, as ${codingOf(channel.format, 'points')} of ${channel.format}`);
  if (!isPoints && (channel.on !== 'surface' || channel.format !== 'u8' || channel.components !== 4 || channel.coding === 'planes')) throw new Error('a color has four u8 numbers per surface voxel');
  return { channel, index };
}

/** The other channels of a grid with data for its points or surface voxels, and where they are in a block. */
function extrasOf(grid: pvdb.Grid, words: ReturnType<typeof wordsOf>): { channel: pvdb.Channel; index: number }[] {
  const on = grid.channels[0].name === 'points' ? 'points' : 'surface';
  return grid.channels.flatMap((channel, index) => {
    if (index === 0 || index === words?.index || channel.on === 'active') return [];
    const { name, format, coding, components } = channel;
    if (channel.on !== on) throw new Error(`the channel ${name} has data for ${channel.on}, which the grid ${grid.name} has none of`);
    const isKnown = coding === 'raw' || (coding === 'delta' && FORMAT_MAX[format] > 1) || (coding === 'planes' && format === 'u8' && on === 'points');
    if (!isKnown || components === 0) throw new Error(`the channel ${name} has ${components} ${format} numbers with the coding ${coding}`);
    return [{ channel, index }];
  });
}

/** A lower node and all that it holds: what a file is compressed in, and loaded in. */
export interface Region {
  /** The grid that it is part of. */
  grid: number;
  /** Its first voxel. It is 128 voxels wide. */
  origin: [number, number, number];
  /** Its upper node, and its slot there. */
  upper: number;
  slot: number;
  /** Where its block is in the file. */
  offset: number;
  size: number;
  leaves: number;
  values: number;
  surface: number;
}

/**
 * Where a region is in the arrays: the indices of its upper and lower node, and of its first leaf,
 * value, and surface voxel or point. `value` counts values of `valueSize` bytes from the start of `values`.
 * `surface` counts from the `words` of the grid.
 */
export interface Place {
  upper: number;
  lower: number;
  leaf: number;
  value: number;
  surface: number;
}

/** The arrays that a region is written to. They hold it and nothing else. */
export interface RegionArrays {
  lower: Uint32Array;
  leaves: Uint32Array;
  values: Uint8Array;
  /** The colors of its surface voxels, or the positions of its points. Empty when the grid has neither. */
  words: Uint8Array;
  /**
   * Its part of the data of each channel that `readGrids` returns for the grid, in that order. Without this, they are left out.
   * @internal
   */
  extras?: Uint8Array[];
}

/** An upper node of a file. */
interface Upper {
  grid: number;
  origin: number[];
  block: pvdb.UpperBlock;
  firstRegion: number;
  /** How many of its slots have a value of their own. */
  constants: number;
}

/**
 * A .pvdb file whose regions are read one by one. Opening it reads the head
 * and the upper nodes, which say where every region is and how large.
 * Region i is lower node i of the arrays.
 */
export class PicoVDBReader {
  /** The name of each grid of the file. `names[i]` is the name of `grids[i]`. */
  readonly names: string[];
  /** The grids, as PicoVDBFile has them, but for `words`. */
  readonly grids: PicoVDBGrid[] = [];
  readonly uppers: Upper[] = [];
  readonly regions: Region[] = [];
  private readonly read: ReadRange;
  private readonly compression: pvdb.Compression;
  /** The channels of each grid. */
  private readonly channels: { shape: ReturnType<typeof shapeOf>; words: ReturnType<typeof wordsOf>; extras: ReturnType<typeof extrasOf> }[] = [];

  private constructor(read: ReadRange, head: pvdb.Head) {
    this.read = read;
    this.names = head.grids.map((grid) => grid.name);
    this.compression = head.compression;
  }

  static async open(read: ReadRange): Promise<PicoVDBReader> {
    const head = await readHead(read);
    const reader = new PicoVDBReader(read, head);
    const grids = head.grids.map((grid) => {
      const [shape, words] = [shapeOf(grid), wordsOf(grid)];
      return { channels: { shape, words, extras: extrasOf(grid, words) }, levels: grid.levels };
    });
    if (grids.some(({ levels }) => levels.length === 0)) throw new Error('a grid has no levels');
    // Full resolution first, so that grid i of the file is grid i here.
    const uppers: pvdb.Upper[] = [];
    for (let n = 0; grids.some(({ levels }) => n < levels.length); n++) {
      const at = grids.filter(({ levels }) => n < levels.length);
      let coarser = reader.grids.length + at.length;
      for (const { channels, levels } of at) {
        reader.channels.push(channels);
        reader.grids.push(gridOf(channels, levels[n], uppers.length, n + 1 < levels.length ? coarser++ : NONE));
        uppers.push(...levels[n].uppers);
      }
    }
    // The upper blocks have the sizes of their regions, which place everything.
    const spans = uppers.map(({ offset, size }) => ({ offset: Number(offset), size }));
    const blocks = await Promise.all(readSpans(read, spans).map((bytes) => reader.unpack(pvdb.UpperBlock, bytes, UPPER_WORDS)));
    reader.grids.forEach(({ upperStart, upperCount }, grid) => {
      for (let upper = upperStart; upper < upperStart + upperCount; upper++) reader.addUpper(grid, uppers[upper], blocks[upper]);
    });
    return reader;
  }

  private addUpper(grid: number, entry: pvdb.Upper, block: pvdb.UpperBlock): void {
    const { origin } = entry;
    if (origin.some((v) => v & 4095)) throw new Error(`an upper node at ${origin.join()} is not on a 4096 voxel boundary`);
    const slots = childSlots(block.masks);
    if (slots.length !== block.regions.length) throw new Error(`an upper node has ${slots.length} children and ${block.regions.length} regions`);
    const upper = this.uppers.length;
    this.uppers.push({ grid, origin, block, firstRegion: this.regions.length, constants: countConstants(block.masks) });
    let offset = Number(entry.regions);
    block.regions.forEach(({ size, leaves, values, surface }, i) => {
      const slot = slots[i];
      const at = [slot >> 10, (slot >> 5) & 31, slot & 31];
      this.regions.push({ grid, origin: origin.map((v, a) => v + at[a] * 128) as Region['origin'], upper, slot, offset, size, leaves, values, surface });
      offset += size;
    });
  }

  private async unpack<T extends { masks: Uint32Array }>(type: Type<T>, stored: Promise<Uint8Array<ArrayBuffer>>, words: number): Promise<T> {
    const bytes = await stored;
    const block = readLaze(type, this.compression === 'gzip' ? await through(bytes, new DecompressionStream('gzip')) : bytes);
    if (block.masks.length !== words * 2) throw new Error(`a node has ${block.masks.length} mask words, expected ${words * 2}`);
    return block;
  }

  /** How many bytes a value of a grid takes. */
  valueSize(grid: number): number {
    return FORMAT_SIZE[this.channels[grid].shape.format];
  }

  /** The bytes of each color of a grid with paint, or of each position of a grid of points. They follow its values. 0 when it has neither. */
  wordSize(grid: number): number {
    return this.channels[grid].words === null ? 0 : wordSizeOf(this.grids[grid]);
  }

  /** Writes an upper node, and the values of its constant slots. `lower` and `value` are the indices of its first lower node and value. */
  putUpper(index: number, { lower, value }: Pick<Place, 'lower' | 'value'>, node: Uint32Array, values: Uint8Array): void {
    const { grid, block, constants } = this.uppers[index];
    putNode(node, 0, [lower, 0, value, 0], block.masks, 0, UPPER_WORDS);
    putValues(values, this.channels[grid].shape, block.channels[0], [constants], constants);
  }

  /**
   * Fetches regions, those next to each other in one request. Each comes
   * back as a function that writes it to its place in the arrays.
   */
  readRegions(indices: number[]): Promise<(place: Place, out: RegionArrays) => void>[] {
    return readSpans(this.read, indices.map((i) => this.regions[i])).map(async (bytes, i) => {
      const block = await this.unpack(pvdb.RegionBlock, bytes, LOWER_WORDS);
      return (place: Place, out: RegionArrays) => this.putRegion(indices[i], block, place, out);
    });
  }

  private putRegion(index: number, block: pvdb.RegionBlock, place: Place, out: RegionArrays): void {
    const region = this.regions[index];
    const { shape, words, extras } = this.channels[region.grid];
    const [children, constants] = putNode(out.lower, 0, [place.leaf, place.upper, place.value, region.slot], block.masks, 0, LOWER_WORDS);
    if (children !== region.leaves || block.leaves.length !== children * LEAF_WORDS * 2) throw new Error(`a region has ${children} children, and masks for ${block.leaves.length / LEAF_WORDS / 2} of ${region.leaves} leaves`);
    const isPoints = shape.name === 'points';
    if (isPoints && constants > 0) throw new Error('a constant slot has no points');
    const values = [constants];
    const items: number[] = []; // surface voxels or points
    let value = place.value + constants;
    childSlots(block.masks).forEach((slot, i) => {
      const [crossings, count] = putNode(out.leaves, i * LEAF_U32, [0, place.lower, value, slot], block.leaves, i * LEAF_WORDS * 2, LEAF_WORDS);
      if (isPoints && crossings > 0) throw new Error('a grid of points has no surface');
      values.push(count);
      items.push(crossings);
      value += count;
    });
    putValues(out.values, shape, block.channels[0], values, region.values);
    if (isPoints) {
      // The values start with those of the first leaf.
      let first = 0;
      items.forEach((_, i) => {
        const ends = new Uint16Array(out.values.buffer, out.values.byteOffset + first * 2, values[i + 1]);
        if (ends.some((end, k) => k > 0 && end < ends[k - 1])) throw new Error('the points of a leaf end before they start');
        items[i] = ends.at(-1) ?? 0;
        first += ends.length;
      });
    }
    let item = place.surface;
    items.forEach((count, i) => {
      out.leaves[i * LEAF_U32] = item;
      item += count;
    });
    if (item - place.surface !== region.surface) throw new Error(`a region has ${item - place.surface} ${isPoints ? 'points' : 'surface voxels'}, expected ${region.surface}`);
    if (words) putValues(out.words, words.channel, block.channels[words.index], items, region.surface, this.wordSize(region.grid));
    out.extras?.forEach((to, i) => putValues(to, extras[i].channel, block.channels[extras[i].index], items, region.surface));
  }

  /** Reads everything. */
  readAll(): Promise<PicoVDBFile> {
    return this.readGrids([...this.grids.keys()]);
  }

  /**
   * Returns the bytes of each array that `readGrids` makes of these grids, in the order of the
   * bindings: grids, roots, uppers, lowers, leaves, and values. It fetches nothing, so you can make
   * the buffers first.
   */
  arraySizes(indices: number[]): number[] {
    const { grids, uppers, lowers, leaves, values } = this.place(indices);
    return [grids.length * gpu.Grid.size, uppers.length * gpu.Root.size, uppers.length * gpu.Upper.size, lowers.length * gpu.Lower.size, leaves * gpu.Leaf.size, values];
  }

  /**
   * Works out where everything in some grids goes in the arrays. The order is depth first: the
   * constants of a node, then its children. Also counts the leaves, and the bytes of values.
   */
  private place(indices: number[]) {
    // A grid whose coarser level isn't in the list has none: -1 becomes NONE.
    const grids = indices.map((index) => (index < 0 ? { ...this.grids[0], ...EMPTY } : { ...this.grids[index], coarser: indices.indexOf(this.grids[index].coarser) >>> 0 }));
    const uppers: { index: number; lower: number; value: number }[] = [];
    const lowers: (Place & { index: number })[] = [];
    const items = grids.map(() => 0); // surface voxels or points
    let end = VALUES_START;
    let leaf = 0;
    grids.forEach((grid, g) => {
      if (indices[g] < 0) return;
      const size = this.valueSize(indices[g]);
      let value = alignTo(end, 4) / size;
      let surface = 0;
      const first = grid.upperStart;
      grid.upperStart = uppers.length;
      for (let index = first; index < first + grid.upperCount; index++) {
        const { constants, firstRegion, block } = this.uppers[index];
        const upper = uppers.length;
        uppers.push({ index, lower: lowers.length, value });
        value += constants;
        for (let index = firstRegion; index < firstRegion + block.regions.length; index++) {
          const region = this.regions[index];
          lowers.push({ index, upper, lower: lowers.length, leaf, value, surface });
          leaf += region.leaves;
          value += region.values;
          surface += region.surface;
        }
      }
      items[g] = surface;
      end = value * size;
      const wordSize = this.wordSize(indices[g]);
      if (wordSize > 0) {
        grid.words = alignTo(end, 4) / 4;
        end = grid.words * 4 + surface * wordSize;
      }
    });
    return { grids, uppers, lowers, leaves: leaf, values: alignTo(end, 16), items };
  }

  /**
   * Reads some of the grids, such as those of one frame. The indices are those of `grids`, and the
   * result keeps their order. List the grids at full resolution first, then the coarser levels that
   * you want. An index of -1 makes a grid without voxels or a name, with the kind and outside value
   * of the first grid of the file.
   */
  async readGrids(indices: number[]): Promise<PicoVDBFile> {
    const { grids, uppers, lowers, leaves, values, items } = this.place(indices);
    const extras = indices.map((index, grid) =>
      (this.channels[index]?.extras ?? []).map(({ channel: { name, on, format, components, min, max } }): PicoVDBChannel => ({ grid, name, on: on as PicoVDBChannel['on'], format, components, min, max, data: new Uint8Array(items[grid] * FORMAT_SIZE[format] * components) })),
    );
    const file: PicoVDBFile = {
      names: indices.filter((index) => index < this.names.length).map((index) => this.names[index] ?? ''),
      grids,
      roots: new Uint32Array(uppers.flatMap(({ index }) => rootKey(this.uppers[index].origin))),
      uppers: new Uint32Array(uppers.length * UPPER_U32),
      lowers: new Uint32Array(lowers.length * LOWER_U32),
      leaves: new Uint32Array(leaves * LEAF_U32),
      values: new Uint8Array(values),
      channels: extras.flat(),
    };

    const part = <T extends Uint8Array | Uint32Array>(array: T, first: number, count: number, size: number) => array.subarray(first * size, (first + count) * size) as T;
    uppers.forEach((place, i) => {
      const { grid, constants } = this.uppers[place.index];
      this.putUpper(place.index, place, part(file.uppers, i, 1, UPPER_U32), part(file.values, place.value, constants, this.valueSize(grid)));
    });
    await Promise.all(this.readRegions(lowers.map(({ index }) => index)).map(async (read, i) => {
      const put = await read;
      const place = lowers[i];
      const { grid, leaves, values, surface } = this.regions[place.index];
      const g = indices.indexOf(grid);
      put(place, {
        lower: part(file.lowers, i, 1, LOWER_U32),
        leaves: part(file.leaves, place.leaf, leaves, LEAF_U32),
        values: part(file.values, place.value, values, this.valueSize(grid)),
        words: this.wordSize(grid) > 0 ? part(file.values.subarray(grids[g].words * 4), place.surface, surface, this.wordSize(grid)) : new Uint8Array(0),
        extras: extras[g].map(({ data, format, components }) => part(data, place.surface, surface, FORMAT_SIZE[format] * components)),
      });
    }));
    return file;
  }
}

/** The record of a level, without `words`. */
function gridOf({ shape, words }: { shape: ReturnType<typeof shapeOf>; words: ReturnType<typeof wordsOf> }, { boundsMin, boundsMax, uppers }: pvdb.Level, upperStart: number, coarser: number): PicoVDBGrid {
  // Positions go from -0.5 to 0.5 across the voxel, and floats store them as they are.
  const { format, min, max } = shape.name !== 'points' ? shape : { format: words!.channel.format, ...(FORMAT_MAX[words!.channel.format] === 1 ? { min: 0, max: 1 } : { min: -0.5, max: 0.5 }) };
  return {
    upperStart,
    upperCount: uppers.length,
    coarser,
    format: gpu.Format.cases.indexOf(format),
    boundsMin,
    valueMin: min,
    boundsMax,
    valueScale: Math.fround((max - min) / FORMAT_MAX[format]),
    outside: shape.outside,
    inside: shape.inside,
    kind: gpu.Kind.cases.indexOf(shape.name),
    words: NONE,
  };
}

/**
 * The lower node of a region that is not loaded. Its slots are all constants, and shaders look for that.
 * @internal
 */
export function unloadedLower({ upper, slot }: Pick<Region, 'upper' | 'slot'>): Uint32Array<ArrayBuffer> {
  const node = new Uint32Array(LOWER_U32);
  node.set([NONE, upper, 0, slot]);
  for (let e = NODE_HEAD; e < LOWER_U32; e += 3) node[e + 1] = 0xffffffff;
  return node;
}

/** Reads ranges of bytes that are in memory. */
export function memoryRange(data: ArrayBuffer | Uint8Array<ArrayBuffer>): ReadRange {
  const bytes = data instanceof Uint8Array ? data : new Uint8Array(data);
  return async (offset, size) => bytes.subarray(offset, offset + size);
}

/**
 * Reads ranges of a file at a URL. A server that doesn't know ranges sends
 * the whole file for the first one. It then stays in memory.
 */
export function urlRange(url: string, options: RequestInit = {}): ReadRange {
  // What came first has the head, and often the coarsest levels too.
  let start: Uint8Array<ArrayBuffer> = new Uint8Array(0);
  let isWhole = false;
  return async (offset, size) => {
    if (isWhole || offset + size <= start.length) return start.subarray(offset, offset + size);
    const headers = new Headers(options.headers);
    headers.set('Range', `bytes=${offset}-${offset + size - 1}`);
    const response = await get(url, { ...options, headers });
    const bytes = new Uint8Array(await response.arrayBuffer());
    if (response.status === 206) {
      if (offset === 0) start = bytes;
      return bytes;
    }
    start = bytes;
    isWhole = true;
    return start.subarray(offset, offset + size);
  };
}

async function get(url: string, options: RequestInit): Promise<Response> {
  const headers = new Headers(options.headers);
  if (!headers.has('Accept')) headers.set('Accept', 'application/octet-stream');
  const response = await fetch(url, { ...options, headers });
  if (!response.ok) throw new Error(`Failed to load PicoVDB: ${response.status} ${response.statusText}`);
  return response;
}

/** Reads a .pvdb file. Throws when it is not complete and valid. */
export async function decodePicoVDB(data: ArrayBuffer | Uint8Array<ArrayBuffer>): Promise<PicoVDBFile> {
  return (await PicoVDBReader.open(memoryRange(data))).readAll();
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

/** The slots with a stored value and no child. */
function countConstants(masks: Uint32Array): number {
  const words = masks.length / 2;
  let count = 0;
  for (let w = 0; w < words; w++) count += popcount(masks[words + w] & ~masks[w]);
  return count;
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

/** How a channel stores a value. */
type Coded = Pick<pvdb.Channel, 'format' | 'components' | 'coding'>;

/** Decodes the values of a block. runs are how many each leaf has, since differences start again there. The stride of a position is larger than it, as it takes whole words of the arrays. */
function putValues(out: Uint8Array, { format, components, coding }: Coded, stored: Uint8Array | undefined, runs: number[], count: number, stride = FORMAT_SIZE[format] * components): void {
  const size = FORMAT_SIZE[format] * components;
  const total = runs.reduce((n, values) => n + values, 0);
  if (total !== count || (stored?.length ?? 0) !== count * size) throw new Error(`a block has ${stored?.length ?? 0} bytes of values and ${total} slots for them, expected ${count} values`);
  if (!stored) return;
  if (coding === 'raw') {
    if (stride === size) out.set(stored);
    else for (let from = 0, to = 0; from < stored.length; to += stride) for (let k = 0; k < size; k++) out[to + k] = stored[from++];
    return;
  }
  if (coding === 'planes') {
    for (let component = 0; component < components; component++) {
      let i = 0;
      for (const values of runs) {
        let value = 128;
        for (const end = i + values; i < end; i++) out[i * stride + component] = value = (value + stored[component * count + i]) & 0xff;
      }
    }
    return;
  }
  let i = 0;
  if (format === 'u8') {
    for (const values of runs) {
      const end = i + values * size;
      for (let component = 0; component < size; component++) {
        let value = 128;
        for (let k = i + component; k < end; k += size) out[k] = value = (value + stored[k]) & 0xff;
      }
      i = end;
    }
  } else {
    for (const values of runs) {
      const end = i + values;
      for (let component = 0; component < components; component++) {
        let value = 32768;
        for (let k = i * components + component, to = i * stride + component * 2; k < end * components; k += components, to += stride) {
          value = (value + stored[k] + (stored[count * components + k] << 8)) & 0xffff;
          out[to] = value;
          out[to + 1] = value >>> 8;
        }
      }
      i = end;
    }
  }
}

// Writing

/** How the writer stores numbers. Only integers can be stored as differences. The bytes of points compress better on their own. */
const codingOf = (format: gpu.Format, on: pvdb.Voxels): pvdb.Coding => (FORMAT_MAX[format] === 1 ? 'raw' : format === 'u8' && on === 'points' ? 'planes' : 'delta');
const shapeCoded = (format: gpu.Format): Coded => ({ format, components: 1, coding: codingOf(format, 'active') });
const COLOR = { format: 'u8', components: 4, coding: 'delta' } as const satisfies Coded;
/** How the numbers of a channel for points or surface voxels are stored. */
const extraCoded = ({ format, components, on }: PicoVDBChannel): Coded => ({ format, components, coding: codingOf(format, on) });
/** The channel of the words that follow the values of a grid. */
function wordsCoded(grid: PicoVDBGrid): Coded {
  const { format, kind } = gridType(grid);
  return kind === 'points' ? { format, components: 3, coding: codingOf(format, 'points') } : COLOR;
}
/** The channel of the values of a grid, but for its name and its voxels. */
function shapeOfGrid(grid: PicoVDBGrid): Coded & { min: number; max: number } {
  const { format, kind } = gridType(grid);
  if (kind === 'points') return { ...shapeCoded('u16'), min: 0, max: FORMAT_MAX.u16 };
  return { ...shapeCoded(format), min: grid.valueMin, max: grid.valueMin + grid.valueScale * FORMAT_MAX[format] };
}

/** The inverse of putValues. */
function takeValues(from: Uint8Array, { format, components, coding }: Coded, runs: [number, number][], stride = FORMAT_SIZE[format] * components): Uint8Array {
  const size = FORMAT_SIZE[format] * components;
  const count = runs.reduce((n, [, values]) => n + values, 0);
  const stored = new Uint8Array(count * size);
  let to = 0;
  if (coding === 'planes') {
    for (let component = 0; component < components; component++) {
      for (const [first, values] of runs) {
        let last = 128;
        for (let i = first; i < first + values; i++, to++) {
          const value = from[i * stride + component];
          stored[to] = value - last;
          last = value;
        }
      }
    }
    return stored;
  }
  for (const [first, values] of runs) {
    if (coding === 'raw') {
      if (stride === size) stored.set(from.subarray(first * size, (first + values) * size), to);
      else for (let at = first * stride, k = to; at < (first + values) * stride; at += stride) for (let c = 0; c < size; c++) stored[k++] = from[at + c];
      to += values * size;
    } else if (format === 'u8') {
      const start = first * size;
      for (let i = start; i < start + values * size; i++) stored[to++] = from[i] - (i < start + size ? 128 : from[i - size]);
    } else {
      for (let component = 0; component < components; component++) {
        let last = 32768;
        for (let k = component, at = first * stride + component * 2; k < values * components; k += components, at += stride) {
          const value = from[at] | (from[at + 1] << 8);
          stored[to + k] = value - last;
          stored[count * components + to + k] = (value - last) >> 8;
          last = value;
        }
      }
      to += values * components;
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

function regionBlock(file: PicoVDBFile, grid: PicoVDBGrid, extras: PicoVDBChannel[], lower: number): { block: pvdb.RegionBlock; region: pvdb.Region } {
  const at = lower * LOWER_U32;
  const [count, tiles] = countNode(file.lowers, at, LOWER_WORDS);
  const masks = new Uint32Array(LOWER_WORDS * 2);
  takeMasks(file.lowers, at, LOWER_WORDS, masks, 0);
  const leaves = new Uint32Array(count * LEAF_WORDS * 2);
  const runs: [number, number][] = [[file.lowers[at + 2], tiles]];
  const { kind } = gridType(grid);
  const items: [number, number][] = []; // surface voxels or points
  let surface = 0;
  for (let i = 0; i < count; i++) {
    const leaf = (file.lowers[at] + i) * LEAF_U32;
    takeMasks(file.leaves, leaf, LEAF_WORDS, leaves, i * LEAF_WORDS * 2);
    const [crossings, values] = countNode(file.leaves, leaf, LEAF_WORDS);
    const own = kind === 'points' ? leafPoints(file.leaves, leaf, file.values) : crossings;
    runs.push([file.leaves[leaf + 2], values]);
    items.push([file.leaves[leaf], own]);
    surface += own;
  }
  const values = runs.reduce((n, [, run]) => n + run, 0);
  const channels = [takeValues(file.values, shapeOfGrid(grid), runs)];
  if (grid.words !== NONE) channels.push(takeValues(file.values.subarray(grid.words * 4), wordsCoded(grid), items, wordSizeOf(grid)));
  for (const extra of extras) {
    const size = FORMAT_SIZE[extra.format] * extra.components;
    if (items.some(([first, count]) => (first + count) * size > extra.data.length)) throw new Error(`the channel ${extra.name} has too little data`);
    channels.push(takeValues(extra.data, extraCoded(extra), items));
  }
  return { block: { masks, leaves, channels }, region: { size: 0, leaves: count, values, surface } };
}

export interface EncodeOptions {
  /** How each block is compressed. The default is gzip. */
  compression?: pvdb.Compression;
}

/** Blocks that follow each other in a file. */
class Blocks {
  readonly list: Uint8Array<ArrayBuffer>[] = [];
  size = 0;

  /** Returns where the first one starts. */
  add(blocks: Uint8Array<ArrayBuffer>[]): bigint {
    const start = this.size;
    this.list.push(...blocks);
    for (const block of blocks) this.size += block.length;
    return BigInt(start);
  }
}

/** Writes a .pvdb file. */
export async function encodePicoVDB(file: PicoVDBFile, options: EncodeOptions = {}): Promise<Uint8Array<ArrayBuffer>> {
  const compression = options.compression ?? 'gzip';
  const pack = async <T>(type: Type<T>, value: T) => {
    const block = write(type, value);
    return compression === 'gzip' ? await through(block, new CompressionStream('gzip')) : block;
  };

  const grids: pvdb.Grid[] = [];
  const chains: PicoVDBGrid[][] = [];
  const extrasOfGrid = (grid: PicoVDBGrid) => file.channels.filter((channel) => file.grids[channel.grid] === grid);
  for (const [index, name] of file.names.entries()) {
    const chain: PicoVDBGrid[] = [];
    for (let i = index; i !== NONE; i = file.grids[i].coarser) chain.push(file.grids[i]);
    const { kind } = gridType(chain[0]);
    const { outside, inside } = chain[0];
    // One channel describes the values of every level.
    for (const key of ['format', 'kind', 'valueMin', 'valueScale', 'outside', 'inside'] as const) {
      if (chain.some((grid) => grid[key] !== chain[0][key])) throw new Error(`the levels of grid ${index} differ in ${key}`);
    }
    const painted = chain[0].words !== NONE;
    if (kind === 'points' && !painted) throw new Error(`grid ${index} has points without positions`);
    if (chain.some((grid) => (grid.words !== NONE) !== painted)) throw new Error(`only some levels of grid ${index} have paint`);
    const channels: pvdb.Channel[] = [{ name: kind, on: 'active', ...shapeOfGrid(chain[0]), outside, inside }];
    const words = kind === 'points' ? ({ name: 'position', on: 'points' } as const) : ({ name: 'color', on: 'surface' } as const);
    if (painted) channels.push({ ...words, ...wordsCoded(chain[0]), min: 0, max: 1, outside: 0, inside: 0 });
    const describe = (grid: PicoVDBGrid): pvdb.Channel[] => extrasOfGrid(grid).map((channel) => ({ name: channel.name, on: channel.on, ...extraCoded(channel), min: channel.min, max: channel.max, outside: 0, inside: 0 }));
    const extras = describe(chain[0]);
    for (const { name, on } of extras) {
      if (on !== words.on || name === words.name) throw new Error(`grid ${index} can't have a channel ${name} for ${on}`);
    }
    if (chain.some((grid) => JSON.stringify(describe(grid)) !== JSON.stringify(extras))) throw new Error(`the levels of grid ${index} differ in their channels`);
    channels.push(...extras);
    grids.push({ name, tree: new Uint8Array([5, 4, 3]), channels, levels: [] });
    chains.push(chain);
  }

  // The upper blocks come before all region blocks, so that one read right
  // after the head finds where everything is. In both, the coarsest level of
  // every grid comes first, so a reader has something to show early.
  const upperBlocks = new Blocks();
  const regionBlocks = new Blocks();
  for (let n = 1; chains.some((chain) => n <= chain.length); n++) {
    for (const [index, chain] of chains.entries()) {
      if (n > chain.length) continue;
      const grid = chain[chain.length - n];
      const painted = grid.words !== NONE;
      const extras = extrasOfGrid(grid);
      const uppers = await Promise.all(Array.from({ length: grid.upperCount }, async (_, u) => {
        const upper = grid.upperStart + u;
        const at = upper * UPPER_U32;
        const [count, tiles] = countNode(file.uppers, at, UPPER_WORDS);
        const packed = await Promise.all(Array.from({ length: count }, async (_, r) => {
          const { block, region } = regionBlock(file, grid, extras, file.uppers[at] + r);
          const bytes = await pack(pvdb.RegionBlock, block);
          return { bytes, region: { ...region, size: bytes.length } };
        }));
        const masks = new Uint32Array(UPPER_WORDS * 2);
        takeMasks(file.uppers, at, UPPER_WORDS, masks, 0);
        // Constant slots have no surface and no points.
        const channels = [takeValues(file.values, shapeOfGrid(grid), [[file.uppers[at + 2], tiles]])];
        if (painted) channels.push(new Uint8Array(0));
        channels.push(...extras.map(() => new Uint8Array(0)));
        const bytes = await pack(pvdb.UpperBlock, { masks, regions: packed.map(({ region }) => region), channels });
        return { bytes, regions: packed.map((p) => p.bytes), origin: rootOrigin(file.roots[upper * 2], file.roots[upper * 2 + 1]) };
      }));
      grids[index].levels.unshift({
        boundsMin: grid.boundsMin,
        boundsMax: grid.boundsMax,
        uppers: uppers.map(({ bytes, regions, origin }) => ({ origin, size: bytes.length, offset: upperBlocks.add([bytes]), regions: regionBlocks.add(regions) })),
      });
    }
  }

  const head: pvdb.Head = { size: 0, compression, grids };
  head.size = write(pvdb.Head, head).length;
  for (const upper of grids.flatMap((grid) => grid.levels).flatMap((level) => level.uppers)) {
    upper.offset += BigInt(head.size);
    upper.regions += BigInt(head.size + upperBlocks.size);
  }
  const bytes = new Uint8Array(head.size + upperBlocks.size + regionBlocks.size);
  bytes.set(write(pvdb.Head, head));
  bytes.set(new TextEncoder().encode('PVDB'));
  new DataView(bytes.buffer).setUint16(4, PICOVDB_VERSION, true);
  let offset = head.size;
  for (const block of [...upperBlocks.list, ...regionBlocks.list]) {
    bytes.set(block, offset);
    offset += block.length;
  }
  return bytes;
}

/** Fetches a whole .pvdb file. PicoVDBStream of ./stream.ts fetches only what is in view. */
export async function fetchPicoVDB(url: string, options: RequestInit = {}): Promise<PicoVDBFile> {
  return decodePicoVDB(await (await get(url, options)).arrayBuffer());
}
