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

/** No coarser grid, or no colors. */
export const NONE = 0xffffffff;

/** Where the values of the first grid start, in bytes. Value indices 0 and 1 stand for outside and inside, so no value has them. */
export const VALUES_START = 8;

/** Columns of a page along each axis: -1 to 129 of its tile. So the slope at the sides of a tile is known without the tiles next to it. */
export const PAGE_COLUMNS = 131;
/** Heights of a page. */
export const PAGE = PAGE_COLUMNS * PAGE_COLUMNS;
/** Words of a tile in the table of a level of heights. */
const TILE_U32 = 2;
/** The most tiles in the bounds of a level of heights, how far from 0 those can be, and the most levels. */
const MOST_TILES = 1 << 22;
const FURTHEST = 1 << 30;
const MOST_LEVELS = 31;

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
  /** The values of every grid, each in its own format. The colors of a painted grid follow its values. A level of heights has its table here. */
  values: Uint8Array<ArrayBuffer>;
  /** The stored heights of a grid of heights, PAGE for each tile. Only the tables say which tile has which. No shader binds them. */
  heights: Uint16Array<ArrayBuffer>;
}

/** The fields of a grid without voxels. Its box is inside out. */
const EMPTY = { upperStart: 0, upperCount: 0, coarser: NONE, colors: NONE, boundsMin: [0, 0, 0], boundsMax: [-1, -1, -1] } satisfies Partial<PicoVDBGrid>;

/** The format and kind of a grid's values, by name. */
export function gridType(grid: PicoVDBGrid): { format: gpu.Format; kind: gpu.Kind } {
  return { format: gpu.Format.cases[grid.format], kind: gpu.Kind.cases[grid.kind] };
}

/** @internal */
export const isHeights = (grid: PicoVDBGrid): boolean => gpu.Kind.cases[grid.kind] === 'height';

/** The tiles in the bounds of a level of heights: the first one along x and z, and how many along each. */
function tilesOf({ boundsMin, boundsMax }: Pick<PicoVDBGrid, 'boundsMin' | 'boundsMax'>): { x: number; z: number; width: number; depth: number } {
  const [x, z] = [boundsMin[0] >> 7, boundsMin[2] >> 7];
  return { x, z, width: (boundsMax[0] >> 7) - x + 1, depth: (boundsMax[2] >> 7) - z + 1 };
}

/**
 * How many words the table of a level of heights has.
 * @internal
 */
export function tableWords(grid: PicoVDBGrid): number {
  const { width, depth } = tilesOf(grid);
  return width * depth * TILE_U32;
}

/**
 * Where the table of a level of heights has the tile with this cell. The cell has to be in its bounds.
 * @internal
 */
export function tileAt(grid: PicoVDBGrid, x: number, z: number): number {
  const tiles = tilesOf(grid);
  return (((z >> 7) - tiles.z) * tiles.width + (x >> 7) - tiles.x) * TILE_U32;
}

/**
 * The words of the table of a level of heights, if none of its tiles are loaded, and where each of
 * these regions of the level has its own there. The first word of a tile is for its page.
 * @internal
 */
export function tableOf(grid: PicoVDBGrid, regions: Region[]): { words: Uint32Array<ArrayBuffer>; tiles: number[] } {
  const words = new Uint32Array(tableWords(grid));
  for (let tile = 0; tile < words.length; tile += TILE_U32) words[tile] = NONE;
  const tiles = regions.map(({ origin, lowest, highest }) => {
    const tile = tileAt(grid, origin[0], origin[2]);
    words[tile + 1] = lowest | (highest << 16);
    return tile;
  });
  return { words, tiles };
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
  if ((shape.name === 'height') !== (shape.coding === 'plane')) throw new Error(`the values of a ${shape.name} can't be ${shape.coding} coded`);
  if (shape.name === 'height' && shape.format !== 'u16') throw new Error(`heights are u16, not ${shape.format}`);
  if (shape.coding === 'delta' && FORMAT_MAX[shape.format] === 1) throw new Error(`${shape.format} values can't be delta coded`);
  return shape as pvdb.Channel & { name: gpu.Kind };
}

/** Checks the bounds of the levels of heights. Tables get their sizes from them. */
function checkLevels(levels: pvdb.Level[]): void {
  if (levels.length > MOST_LEVELS) throw new Error(`a grid of heights has ${levels.length} levels, expected at most ${MOST_LEVELS}`);
  const [first] = levels;
  levels.forEach(({ boundsMin, boundsMax }, n) => {
    const isShifted = [0, 1, 2].every((a) => {
      const by = a === 1 ? 0 : n;
      return boundsMin[a] === first.boundsMin[a] >> by && boundsMax[a] === first.boundsMax[a] >> by;
    });
    if (!isShifted) throw new Error(`the bounds of level ${n} are not those of level 0, ${n} times halved`);
    if ([0, 1, 2].some((a) => boundsMin[a] > boundsMax[a] || boundsMin[a] < -FURTHEST || boundsMax[a] > FURTHEST)) throw new Error(`heights can't have the bounds ${boundsMin.join()} to ${boundsMax.join()}`);
    const { width, depth } = tilesOf({ boundsMin, boundsMax });
    if (width * depth > MOST_TILES) throw new Error(`a level has ${width} x ${depth} tiles, expected at most ${MOST_TILES}`);
  });
}

/** The channel with the colors of a grid, if it has paint, and where its values are in a block. */
function colorOf(grid: pvdb.Grid): { channel: pvdb.Channel; index: number } | null {
  const index = grid.channels.findIndex((channel) => channel.name === 'color');
  if (index < 0) return null;
  const channel = grid.channels[index];
  if (channel.on !== 'surface' || channel.format !== 'u8' || channel.components !== 4) throw new Error('a color has four u8 numbers per surface voxel');
  return { channel, index };
}

/** A lower node and all that it holds, or a tile of heights: what a file is compressed in, and loaded in. */
export interface Region {
  /** The grid that it is part of. */
  grid: number;
  /** Its first voxel, or its first cell with y = 0. It is 128 voxels wide. */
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
  /** Its lowest and its highest stored height. 0 for voxels. */
  lowest: number;
  highest: number;
}

/**
 * Where a region is in the arrays: the indices of its upper and lower node, and of its first leaf,
 * value, and surface voxel. `value` counts values of the grid's format from the start of `values`.
 * `surface` counts from the `colors` of the grid.
 */
export interface Place {
  upper: number;
  lower: number;
  leaf: number;
  value: number;
  surface: number;
}

/** The arrays that a region is written to. They hold it and nothing else. A tile of heights is only written to `heights`. */
export interface RegionArrays {
  lower: Uint32Array;
  leaves: Uint32Array;
  values: Uint8Array;
  /** Empty when the grid has no paint. */
  colors: Uint8Array;
  /** A page of them. Empty for voxels. */
  heights: Uint16Array;
}

/**
 * What a tile of heights is given for the arrays that it isn't written to.
 * @internal
 */
export const NOTHING: RegionArrays = { lower: new Uint32Array(0), leaves: new Uint32Array(0), values: new Uint8Array(0), colors: new Uint8Array(0), heights: new Uint16Array(0) };
/** @internal */
export const NOWHERE: Place = { upper: 0, lower: 0, leaf: 0, value: 0, surface: 0 };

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
 * Region i is lower node i of the arrays. Heights have no nodes there: their
 * grids here have the upper nodes of the file, and those of a PicoVDBFile have none.
 */
export class PicoVDBReader {
  /** The name of each grid of the file. `names[i]` is the name of `grids[i]`. */
  readonly names: string[];
  /** The grids, as PicoVDBFile has them, but for where the colors are. */
  readonly grids: PicoVDBGrid[] = [];
  readonly uppers: Upper[] = [];
  readonly regions: Region[] = [];
  private readonly read: ReadRange;
  private readonly compression: pvdb.Compression;
  /** The channels of each grid. */
  private readonly channels: { shape: ReturnType<typeof shapeOf>; color: ReturnType<typeof colorOf> }[] = [];

  private constructor(read: ReadRange, head: pvdb.Head) {
    this.read = read;
    this.names = head.grids.map((grid) => grid.name);
    this.compression = head.compression;
  }

  static async open(read: ReadRange): Promise<PicoVDBReader> {
    const head = await readHead(read);
    const reader = new PicoVDBReader(read, head);
    const grids = head.grids.map((grid) => ({ channels: { shape: shapeOf(grid), color: grid.channels[0].name === 'height' ? null : colorOf(grid) }, levels: grid.levels }));
    if (grids.some(({ levels }) => levels.length === 0)) throw new Error('a grid has no levels');
    if (grids.some(({ channels }) => channels.shape.name === 'height')) {
      if (grids.length > 1) throw new Error('a grid of heights has to be the only one of its file');
      checkLevels(grids[0].levels);
    }
    // Full resolution first, so that grid i of the file is grid i here.
    const uppers: pvdb.Upper[] = [];
    for (let n = 0; grids.some(({ levels }) => n < levels.length); n++) {
      const at = grids.filter(({ levels }) => n < levels.length);
      let coarser = reader.grids.length + at.length;
      for (const { channels, levels } of at) {
        reader.channels.push(channels);
        reader.grids.push(gridOf(channels.shape, levels[n], uppers.length, n + 1 < levels.length ? coarser++ : NONE));
        uppers.push(...levels[n].uppers);
      }
    }
    // The upper blocks have the sizes of their regions, which place everything.
    const spans = uppers.map(({ offset, size }) => ({ offset: Number(offset), size }));
    const blocks = await Promise.all(readSpans(read, spans).map((bytes) => reader.unpack(pvdb.UpperBlock, bytes, UPPER_WORDS)));
    reader.grids.forEach(({ upperStart, upperCount }, grid) => {
      const first = reader.regions.length;
      for (let upper = upperStart; upper < upperStart + upperCount; upper++) reader.addUpper(grid, uppers[upper], blocks[upper]);
      if (isHeights(reader.grids[grid])) reader.checkTiles(grid, reader.regions.slice(first));
    });
    return reader;
  }

  /** Checks which tiles a level of heights has. */
  private checkTiles(grid: number, regions: Region[]): void {
    const { x, z, width, depth } = tilesOf(this.grids[grid]);
    const seen = new Set<number>();
    for (const { origin, leaves, values, surface, lowest, highest } of regions) {
      const [column, row] = [(origin[0] >> 7) - x, (origin[2] >> 7) - z];
      if (origin[1] !== 0 || column < 0 || row < 0 || column >= width || row >= depth) throw new Error(`the tile at ${origin.join()} is not in the bounds`);
      if (leaves !== 0 || values !== PAGE || surface !== 0 || lowest > highest) throw new Error(`the tile at ${origin.join()} doesn't have ${PAGE} heights, or a wrong range of them`);
      seen.add(row * width + column);
    }
    if (seen.size !== regions.length) throw new Error('a level has a tile twice');
    // A tile that isn't there is read from the next level.
    if (this.grids[grid].coarser === NONE && seen.size !== width * depth) throw new Error(`the coarsest level has ${seen.size} of ${width * depth} tiles`);
  }

  private addUpper(grid: number, entry: pvdb.Upper, block: pvdb.UpperBlock): void {
    const { origin } = entry;
    if (origin.some((v) => v & 4095)) throw new Error(`an upper node at ${origin.join()} is not on a 4096 voxel boundary`);
    const slots = childSlots(block.masks);
    if (slots.length !== block.regions.length) throw new Error(`an upper node has ${slots.length} children and ${block.regions.length} regions`);
    let ranges: DataView | null = null;
    if (isHeights(this.grids[grid])) {
      const [stored] = block.channels;
      if (stored?.length !== slots.length * 4 || !block.masks.subarray(0, UPPER_WORDS).every((word, w) => word === block.masks[UPPER_WORDS + w])) throw new Error('an upper node of heights has something else than tiles');
      ranges = new DataView(stored.buffer, stored.byteOffset, stored.length);
    }
    const upper = this.uppers.length;
    this.uppers.push({ grid, origin, block, firstRegion: this.regions.length, constants: countConstants(block.masks) });
    let offset = Number(entry.regions);
    block.regions.forEach(({ size, leaves, values, surface }, i) => {
      const slot = slots[i];
      const at = [slot >> 10, (slot >> 5) & 31, slot & 31];
      this.regions.push({ grid, origin: origin.map((v, a) => v + at[a] * 128) as Region['origin'], upper, slot, offset, size, leaves, values, surface, lowest: ranges?.getUint16(i * 4, true) ?? 0, highest: ranges?.getUint16(i * 4 + 2, true) ?? 0 });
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

  isPainted(grid: number): boolean {
    return this.channels[grid].color !== null;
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
      const block = await this.unpack(pvdb.RegionBlock, bytes, isHeights(this.grids[this.regions[indices[i]].grid]) ? 0 : LOWER_WORDS);
      return (place: Place, out: RegionArrays) => this.putRegion(indices[i], block, place, out);
    });
  }

  private putRegion(index: number, block: pvdb.RegionBlock, place: Place, out: RegionArrays): void {
    const region = this.regions[index];
    const { shape, color } = this.channels[region.grid];
    if (shape.name === 'height') {
      putPage(out.heights, block);
      // Rays pass over a tile by these. Wrong ones would leave holes.
      const [lowest, highest] = rangeOf(out.heights);
      if (lowest !== region.lowest || highest !== region.highest) throw new Error(`the heights of a tile go from ${lowest} to ${highest}, expected ${region.lowest} to ${region.highest}`);
      return;
    }
    const [children, constants] = putNode(out.lower, 0, [place.leaf, place.upper, place.value, region.slot], block.masks, 0, LOWER_WORDS);
    if (children !== region.leaves || block.leaves.length !== children * LEAF_WORDS * 2) throw new Error(`a region has ${children} children, and masks for ${block.leaves.length / LEAF_WORDS / 2} of ${region.leaves} leaves`);
    const values = [constants];
    const colors: number[] = [];
    let value = place.value + constants;
    let surface = place.surface;
    childSlots(block.masks).forEach((slot, i) => {
      const [crossings, count] = putNode(out.leaves, i * LEAF_U32, [surface, place.lower, value, slot], block.leaves, i * LEAF_WORDS * 2, LEAF_WORDS);
      values.push(count);
      colors.push(crossings);
      surface += crossings;
      value += count;
    });
    if (surface - place.surface !== region.surface) throw new Error(`a region has ${surface - place.surface} surface voxels, expected ${region.surface}`);
    putValues(out.values, shape, block.channels[0], values, region.values);
    if (color) putValues(out.colors, color.channel, block.channels[color.index], colors, region.surface);
  }

  /** Reads everything. */
  readAll(): Promise<PicoVDBFile> {
    return this.readGrids([...this.grids.keys()]);
  }

  /**
   * Returns the bytes of each array that `readGrids` makes of these grids, in the order of the
   * bindings: grids, roots, uppers, lowers, leaves, and values. It fetches nothing, so you can make
   * the buffers first. Heights aren't counted, as no buffer has them.
   */
  arraySizes(indices: number[]): number[] {
    const { grids, uppers, lowers, leaves, values } = this.place(indices);
    return [grids.length * gpu.Grid.size, uppers.length * gpu.Root.size, uppers.length * gpu.Upper.size, lowers.length * gpu.Lower.size, leaves * gpu.Leaf.size, values];
  }

  /**
   * Works out where everything in some grids goes in the arrays. The order is depth first: the
   * constants of a node, then its children. Also counts the leaves, and the bytes of values. A
   * level of heights has a table in the values, and its tiles have pages instead of nodes.
   */
  private place(indices: number[]) {
    // A grid whose coarser level isn't in the list has none: -1 becomes NONE.
    const grids = indices.map((index) => (index < 0 ? { ...this.grids[0], ...EMPTY } : { ...this.grids[index], coarser: indices.indexOf(this.grids[index].coarser) >>> 0 }));
    const uppers: { index: number; lower: number; value: number }[] = [];
    const lowers: (Place & { index: number })[] = [];
    /** The regions with pages. */
    const pages: number[] = [];
    let end = VALUES_START;
    let leaf = 0;
    grids.forEach((grid, g) => {
      if (indices[g] < 0) return;
      if (isHeights(grid)) {
        for (const { firstRegion, block } of this.uppers.slice(grid.upperStart, grid.upperStart + grid.upperCount)) {
          for (let index = firstRegion; index < firstRegion + block.regions.length; index++) pages.push(index);
        }
        grid.upperStart = alignTo(end, 4) / 4;
        grid.upperCount = 0;
        end = (grid.upperStart + tableWords(grid)) * 4;
        return;
      }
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
      end = value * size;
      if (this.isPainted(indices[g])) {
        grid.colors = alignTo(end, 4) / 4;
        end = (grid.colors + surface) * 4;
      }
    });
    return { grids, uppers, lowers, pages, leaves: leaf, values: alignTo(end, 16) };
  }

  /**
   * Reads some of the grids, such as those of one frame. The indices are those of `grids`, and the
   * result keeps their order. List the grids at full resolution first, then the coarser levels that
   * you want. An index of -1 makes a grid without voxels or a name, with the kind and outside value
   * of the first grid of the file.
   */
  async readGrids(indices: number[]): Promise<PicoVDBFile> {
    const { grids, uppers, lowers, pages, leaves, values } = this.place(indices);
    const file: PicoVDBFile = {
      names: indices.filter((index) => index < this.names.length).map((index) => this.names[index] ?? ''),
      grids,
      roots: new Uint32Array(uppers.flatMap(({ index }) => rootKey(this.uppers[index].origin))),
      uppers: new Uint32Array(uppers.length * UPPER_U32),
      lowers: new Uint32Array(lowers.length * LOWER_U32),
      leaves: new Uint32Array(leaves * LEAF_U32),
      values: new Uint8Array(values),
      heights: new Uint16Array(pages.length * PAGE),
    };

    const words = new Uint32Array(file.values.buffer);
    grids.forEach((grid, g) => {
      if (indices[g] < 0 || !isHeights(grid)) return;
      // The pages of a level are next to each other.
      const first = pages.findIndex((index) => this.regions[index].grid === indices[g]);
      const table = tableOf(grid, this.regions.filter((region) => region.grid === indices[g]));
      table.tiles.forEach((tile, i) => (table.words[tile] = first + i));
      words.set(table.words, grid.upperStart);
    });

    const part = <T extends Uint8Array | Uint16Array | Uint32Array>(array: T, first: number, count: number, size: number) => array.subarray(first * size, (first + count) * size) as T;
    uppers.forEach((place, i) => {
      const { grid, constants } = this.uppers[place.index];
      this.putUpper(place.index, place, part(file.uppers, i, 1, UPPER_U32), part(file.values, place.value, constants, this.valueSize(grid)));
    });
    await Promise.all(this.readRegions([...lowers.map(({ index }) => index), ...pages]).map(async (read, i) => {
      const put = await read;
      if (i >= lowers.length) return put(NOWHERE, { ...NOTHING, heights: part(file.heights, i - lowers.length, 1, PAGE) });
      const place = lowers[i];
      const { grid, leaves, values, surface } = this.regions[place.index];
      put(place, {
        lower: part(file.lowers, i, 1, LOWER_U32),
        leaves: part(file.leaves, place.leaf, leaves, LEAF_U32),
        values: part(file.values, place.value, values, this.valueSize(grid)),
        colors: this.isPainted(grid) ? part(file.values, grids[indices.indexOf(grid)].colors + place.surface, surface, 4) : NOTHING.colors,
        heights: NOTHING.heights,
      });
    }));
    return file;
  }
}

/** The record of a level, without colors. */
function gridOf(shape: ReturnType<typeof shapeOf>, { boundsMin, boundsMax, uppers }: pvdb.Level, upperStart: number, coarser: number): PicoVDBGrid {
  return {
    upperStart,
    upperCount: uppers.length,
    coarser,
    format: gpu.Format.cases.indexOf(shape.format),
    boundsMin,
    valueMin: shape.min,
    boundsMax,
    valueScale: Math.fround((shape.max - shape.min) / FORMAT_MAX[shape.format]),
    outside: shape.outside,
    inside: shape.inside,
    kind: gpu.Kind.cases.indexOf(shape.name),
    colors: NONE,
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

/** Reads a .pvdb file, without the channels that `Model.channel` adds. Throws when it is not complete and valid. */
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

/** Decodes the values of a block. runs are how many each leaf has, since differences start again there. */
function putValues(out: Uint8Array, { format, components, coding }: Coded, stored: Uint8Array | undefined, runs: number[], count: number): void {
  const size = FORMAT_SIZE[format] * components;
  const total = runs.reduce((n, values) => n + values, 0);
  if (total !== count || (stored?.length ?? 0) !== count * size) throw new Error(`a block has ${stored?.length ?? 0} bytes of values and ${total} slots for them, expected ${count} values`);
  if (!stored) return;
  if (coding === 'raw') {
    out.set(stored);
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
      let value = 32768;
      for (const end = i + values; i < end; i++) {
        value = (value + stored[i] + (stored[count + i] << 8)) & 0xffff;
        out[i * 2] = value;
        out[i * 2 + 1] = value >>> 8;
      }
    }
  }
}

/** Decodes the heights of a tile: each is stored as its difference from the one to the left, plus the one above, minus the one above to the left. */
function putPage(out: Uint16Array, { leaves, channels: [stored] }: pvdb.RegionBlock): void {
  if (leaves.length !== 0 || stored?.length !== PAGE * 2) throw new Error(`a tile has ${stored?.length ?? 0} bytes of heights, expected ${PAGE * 2}`);
  for (let i = 0; i < PAGE; i++) {
    const folded = stored[i] | (stored[PAGE + i] << 8);
    const left = i % PAGE_COLUMNS > 0;
    const above = i >= PAGE_COLUMNS;
    const guess = (left ? out[i - 1] : 0) + (above ? out[i - PAGE_COLUMNS] : 0) - (left && above ? out[i - PAGE_COLUMNS - 1] : 0);
    out[i] = guess + ((folded >>> 1) ^ -(folded & 1));
  }
}

/** The lowest and the highest height of the columns 0 to 128 of a page. */
function rangeOf(page: Uint16Array): [number, number] {
  let [lowest, highest] = [65535, 0];
  for (let z = 1; z < PAGE_COLUMNS - 1; z++) {
    for (let x = 1; x < PAGE_COLUMNS - 1; x++) {
      const height = page[z * PAGE_COLUMNS + x];
      if (height < lowest) lowest = height;
      if (height > highest) highest = height;
    }
  }
  return [lowest, highest];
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
  const colors: [number, number][] = [];
  let surface = 0;
  for (let i = 0; i < count; i++) {
    const leaf = (file.lowers[at] + i) * LEAF_U32;
    takeMasks(file.leaves, leaf, LEAF_WORDS, leaves, i * LEAF_WORDS * 2);
    const [crossings, values] = countNode(file.leaves, leaf, LEAF_WORDS);
    runs.push([file.leaves[leaf + 2], values]);
    colors.push([grid.colors + file.leaves[leaf], crossings]);
    surface += crossings;
  }
  const values = runs.reduce((n, [, run]) => n + run, 0);
  const channels = [takeValues(file.values, shapeCoded(gridType(grid).format), runs)];
  if (grid.colors !== NONE) channels.push(takeValues(file.values, COLOR, colors));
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

/** Writes a .pvdb file. It can't write heights: only the Zig library does that. */
export async function encodePicoVDB(file: PicoVDBFile, options: EncodeOptions = {}): Promise<Uint8Array<ArrayBuffer>> {
  if (file.grids.some(isHeights)) throw new Error("encodePicoVDB can't write heights");
  const compression = options.compression ?? 'gzip';
  const pack = async <T>(type: Type<T>, value: T) => {
    const block = write(type, value);
    return compression === 'gzip' ? await through(block, new CompressionStream('gzip')) : block;
  };

  const grids: pvdb.Grid[] = [];
  const chains: PicoVDBGrid[][] = [];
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
    const channels: pvdb.Channel[] = [{ name: kind, on: 'active', ...shapeCoded(format), min, max: min + valueScale * FORMAT_MAX[format], outside, inside }];
    if (painted) channels.push({ name: 'color', on: 'surface', ...COLOR, min: 0, max: 1, outside: 0, inside: 0 });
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
      const { format } = gridType(grid);
      const painted = grid.colors !== NONE;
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
