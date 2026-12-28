// Loads a .pvdb file by region: only what is in view, at the level that suits
// its distance, into GPU buffers of a fixed size.
//
//   const stream = await PicoVDBStream.open(device, 'dragon.pvdb', { budget: 64 << 20 });
//   // Bind stream.buffers and stream.textures once. They stay the same.
//   // Before each frame, or whenever the camera moves:
//   stream.update([{ eye, spread: pixelRadius, planes: frustumPlanes(clipFromVoxel) }]);
//
// The coarsest level of every grid is always there. A ray that comes to a
// region that isn't loaded crosses it in the next coarser level, so there is
// something to draw at any time. picovdbTrace and picovdbTraceHeights do that, and they
// pick a level by the same rule as this file. A tile of heights is a region too.

import { Kind, Leaf, Lower, Root, Upper } from './gen/gpu.ts';
import { BRICK_BYTES, HEIGHTS_BYTES, LAYER_PAGES, PAGE_BYTES, PicoVDBTextures, sidesOf } from './gpu/textures.ts';
import { createStorage, uploadBuffer } from './gpu/device.ts';
import { LEAF_U32, LOWER_U32, NONE, NOTHING, NOWHERE, PAGE, PAGE_COLUMNS, PicoVDBReader, UPPER_U32, VALUES_START, gridBytes, isHeights, rootKey, tableOf, tileAt, unloadedLower, urlRange, type Place, type PicoVDBGrid, type ReadRange, type RegionArrays } from './picovdb.ts';

/** What a camera needs of a grid. Positions are in voxels of its full resolution. */
export interface View {
  /** The grid, in the order of names. The default is the first. */
  grid?: number;
  eye: ArrayLike<number>;
  /** How wide a pixel is at the eye, and how much wider it gets per unit of distance, as in PicoVDBRay. */
  width?: number;
  spread: number;
  /**
   * What is in view, from frustumPlanes. Without it, everything is. What casts
   * a shadow from out of view is there too, in the detail that is loaded.
   */
  planes?: ArrayLike<number>[];
}

export interface StreamOptions {
  /**
   * Bytes of GPU memory for the leaves, their values, and the textures, which are nearly all
   * that a file takes. The default is 256 MB. `open` throws if the coarsest level of every grid
   * doesn't fit. The total can be up to 21 MB over the budget, as textures have whole rows and
   * slices, and need a buffer to make them with. With room for over 16,384 regions it can be more.
   * Heights also have a copy in main memory, for heightAt. It takes three quarters as much.
   */
  budget?: number;
  /** Options for the requests to a URL. */
  request?: RequestInit;
  /** Called when a region arrives, for apps that draw only when something changes. */
  onload?: () => void;
  /** Called when a region could not be loaded. It is tried again while it is in view. The default logs the error. */
  onerror?: (error: unknown) => void;
}

/**
 * How many bytes of the file may be on their way at once. More would delay
 * what a moving camera needs next. New requests wait until half of it has
 * arrived, so that there is enough to ask for in one.
 */
const MAX_REQUESTED = 2 << 20;
/** The score of a region that takes the place of another in view has to be this much higher, so that they don't take turns. */
const TAKEOVER = 1.25;
/** Milliseconds to wait after a region failed. It doubles each time, up to the second. */
const RETRY = [1000, 60_000];

/** The first index and the length of a run in a pool. */
interface Run {
  start: number;
  size: number;
}

/**
 * Hands out runs of a fixed range.
 * @internal
 */
export class Pool {
  /** In order, and never next to each other. */
  private readonly free: Run[];

  constructor(start: number, size: number) {
    this.free = size > 0 ? [{ start, size }] : [];
  }

  /** The first free run that is large enough, or null. */
  take(size: number): Run | null {
    if (size === 0) return { start: 0, size };
    const i = this.free.findIndex((run) => run.size >= size);
    if (i < 0) return null;
    const run = this.free[i];
    const taken = { start: run.start, size };
    run.start += size;
    run.size -= size;
    if (run.size === 0) this.free.splice(i, 1);
    return taken;
  }

  give({ start, size }: Run): void {
    if (size === 0) return;
    let i = this.free.findIndex((run) => run.start > start);
    if (i < 0) i = this.free.length;
    const [before, after] = [this.free[i - 1], this.free[i]];
    const run = { start, size };
    if (after && start + size === after.start) {
      run.size += after.size;
      this.free.splice(i, 1);
    }
    if (before && before.start + before.size === start) before.size += run.size;
    else this.free.splice(i, 0, run);
  }
}

/**
 * What a region needs room for, and the bytes of each. A leaf includes its brick, words hold values
 * and colors, and a page holds the leaps of a region. A tile of heights needs only a tile. See
 * gpu/textures.ts for leaps, bricks, and heights.
 */
const ITEM_BYTES = { leaves: LEAF_U32 * 4 + BRICK_BYTES, words: 4, pages: PAGE_BYTES, tiles: HEIGHTS_BYTES };
type PoolName = keyof typeof ITEM_BYTES;
const POOLS = Object.keys(ITEM_BYTES) as PoolName[];

/** A box in a grid that views may see. */
interface Box {
  /** The full resolution grid that it belongs to, and how many of its voxels are along one of its own. */
  grid: number;
  scale: number;
  /** Its first voxel and how far it goes along each axis, in voxels of the full resolution. */
  origin: number[];
  size: number[];
}

/** A region of the file and what is known of it here. */
interface Entry extends Box {
  index: number;
  /** For a tile of heights, the word of the values that has its page. */
  table?: number;
  /** How many items it needs from each pool. */
  needs: Record<PoolName, number>;
  /** Where they are, or null when it has no room. */
  room: Record<PoolName, Run> | null;
  state: 'absent' | 'loading' | 'loaded';
  /**
   * What to keep. In view it is how many pixels wide the voxels of the next
   * coarser level are, which is what shows without this region. It is over 1.
   * Out of view it is negative, and higher the later it was last in view.
   */
  score: number;
  /** The last update that had it in view. */
  seen: number;
  failures: number;
  /** When it may be requested again. */
  retryAt: number;
}

/** Writes a region that was read to its place in some arrays. */
type Put = (place: Place, out: RegionArrays) => void;

/** An upper node and its regions. */
interface Node extends Box {
  entries: Entry[];
}

export class PicoVDBStream {
  readonly device: GPUDevice;
  /** The name of each grid of the file. `names[i]` is the name of `grids[i]`. */
  readonly names: string[];
  /** The records of the grids at full resolution, then those of their coarser levels. */
  readonly grids: PicoVDBGrid[];
  /** The arrays that shaders bind, in the order of their bindings. They stay the same until destroy. */
  readonly buffers: { grids: GPUBuffer; roots: GPUBuffer; uppers: GPUBuffer; lowers: GPUBuffer; leaves: GPUBuffer; values: GPUBuffer };
  /** The textures that shaders bind. They stay the same too. */
  readonly textures: PicoVDBTextures;
  private readonly reader: PicoVDBReader;
  private readonly options: StreamOptions;
  private readonly entries: Entry[];
  /** The nodes whose regions come and go: all but those of the coarsest levels. */
  private readonly nodes: Node[];
  private readonly loaded = new Set<Entry>();
  /** The heights of the tiles that are loaded, by the word of the values that has their page. */
  private readonly tiles = new Map<number, Uint16Array>();
  private readonly pools: Record<PoolName, Pool>;
  /** In view when update last ran, the highest score first. */
  private visible: Entry[] = [];
  private readonly requests = new Set<Promise<void>>();
  private requested = 0;
  private updates = 0;
  private isDestroyed = false;

  /** Opens a file, and loads the coarsest level of each grid. */
  static async open(device: GPUDevice, source: string | ReadRange, options: StreamOptions = {}): Promise<PicoVDBStream> {
    const reader = await PicoVDBReader.open(typeof source === 'string' ? urlRange(source, options.request) : source);
    const stream = new PicoVDBStream(device, reader, options);
    try {
      const coarsest = stream.entries.filter(({ score }) => score === Infinity);
      for (const entry of coarsest) {
        if (!stream.makeRoom(entry)) throw new Error('the coarsest level of the file is over the budget. Add coarser levels with `picovdb levels`');
      }
      await Promise.all(stream.load(coarsest));
    } catch (error) {
      stream.destroy();
      throw error;
    }
    return stream;
  }

  private constructor(device: GPUDevice, reader: PicoVDBReader, options: StreamOptions) {
    this.device = device;
    this.reader = reader;
    this.options = options;
    this.names = reader.names;
    // The surface index of a region counts from the start of the values, so colors start there too.
    this.grids = reader.grids.map((grid, g) => ({ ...grid, colors: reader.isPainted(g) ? 0 : NONE }));

    const place = this.grids.map(() => ({ grid: 0, scale: 1 }));
    this.names.forEach((_, grid) => {
      for (let g = grid, scale = 1; g !== NONE; g = this.grids[g].coarser, scale *= 2) place[g] = { grid, scale };
    });
    this.entries = reader.regions.map((region, index) => {
      const { grid, scale } = place[region.grid];
      const { valueMin, valueScale } = this.grids[region.grid];
      const isTile = isHeights(this.grids[region.grid]);
      const [x, y, z] = region.origin.map((v) => v * scale);
      const width = 128 * scale;
      return {
        index,
        grid,
        scale,
        // Heights are in voxels of the full resolution in every level.
        origin: [x, isTile ? valueMin + region.lowest * valueScale : y, z],
        size: [width, isTile ? (region.highest - region.lowest) * valueScale : width, width],
        needs: isTile
          ? { leaves: 0, words: 0, pages: 0, tiles: 1 }
          : {
              leaves: region.leaves,
              words: Math.ceil((region.values * reader.valueSize(region.grid)) / 4) + (reader.isPainted(region.grid) ? region.surface : 0),
              pages: 1,
              tiles: 0,
            },
        state: 'absent',
        room: null,
        score: this.grids[region.grid].coarser === NONE ? Infinity : -Infinity,
        seen: 0,
        failures: 0,
        retryAt: 0,
      };
    });
    this.nodes = reader.uppers.filter(({ grid }) => this.grids[grid].coarser !== NONE).map(({ grid, firstRegion, block }) => {
      const entries = this.entries.slice(firstRegion, firstRegion + block.regions.length);
      return { ...place[grid], ...boxAround(entries), entries };
    });

    let words = VALUES_START / 4;
    // Heights have a table for each level instead of nodes. No tile has a page yet.
    const tables: { start: number; words: Uint32Array<ArrayBuffer> }[] = [];
    this.grids.forEach((grid, g) => {
      if (!isHeights(grid)) return;
      const regions = reader.regions.flatMap((region, index) => (region.grid === g ? [index] : []));
      const table = tableOf(grid, regions.map((index) => reader.regions[index]));
      regions.forEach((index, i) => (this.entries[index].table = words + table.tiles[i]));
      Object.assign(grid, { upperStart: words, upperCount: 0 });
      tables.push({ start: words, words: table.words });
      words += table.words.length;
    });
    // The upper nodes and their values stay loaded. Every lower node has its place, but no leaves yet.
    const nodes = reader.uppers.filter(({ grid }) => !isHeights(this.grids[grid]));
    const uppers = new Uint32Array(nodes.length * UPPER_U32);
    const constants = nodes.map((upper) => new Uint8Array(Math.ceil((upper.constants * reader.valueSize(upper.grid)) / 4) * 4));
    const starts = nodes.map((upper, i) => {
      const start = words;
      const size = reader.valueSize(upper.grid);
      reader.putUpper(i, { lower: upper.firstRegion, value: (start * 4) / size }, uppers.subarray(i * UPPER_U32, (i + 1) * UPPER_U32), constants[i].subarray(0, upper.constants * size));
      words += constants[i].length / 4;
      return start;
    });
    const regions = reader.regions.filter(({ grid }) => !isHeights(this.grids[grid]));
    const lowers = new Uint32Array(regions.length * LOWER_U32);
    regions.forEach((region, i) => lowers.set(unloadedLower(region), i * LOWER_U32));

    // Split the budget level by level, the coarsest first, as it loads first. One split for the
    // whole file would run out of pages, as a region takes one even for a few leaves. The first
    // level that doesn't fit gets the same share of its leaves, words, and pages.
    let room = options.budget ?? 256 << 20;
    const capacity = mapPools(() => 0);
    for (const scale of [...new Set(this.entries.map((entry) => entry.scale))].sort((a, b) => b - a)) {
      const needs = mapPools((name) => this.entries.reduce((n, entry) => n + (entry.scale === scale ? entry.needs[name] : 0), 0));
      const bytes = POOLS.reduce((n, name) => n + needs[name] * ITEM_BYTES[name], 0);
      const share = bytes > room ? room / bytes : 1;
      for (const name of POOLS) capacity[name] += Math.floor(needs[name] * share);
      room -= bytes * share;
    }
    const limit = device.limits.maxStorageBufferBindingSize;
    capacity.leaves = Math.min(capacity.leaves, Math.floor(limit / (LEAF_U32 * 4)));
    capacity.words = Math.min(capacity.words, Math.floor(limit / 4) - words);
    // More than one layer of tiles means whole layers, and the last one could be mostly empty.
    if (capacity.tiles > LAYER_PAGES && capacity.tiles < this.entries.length) {
      const coarsest = this.entries.filter(({ score }) => score === Infinity).length;
      capacity.tiles = Math.max(coarsest, capacity.tiles - (capacity.tiles % LAYER_PAGES));
    }
    capacity.tiles = Math.min(capacity.tiles, LAYER_PAGES * device.limits.maxTextureArrayLayers);
    this.pools = mapPools((name) => new Pool(name === 'words' ? words : 0, capacity[name]));

    this.buffers = {
      grids: uploadBuffer(device, gridBytes(this.grids), 'picovdb grids'),
      // A binding needs room for one element. Heights have no nodes.
      roots: uploadBuffer(device, new Uint32Array(nodes.flatMap(({ origin }) => rootKey(origin))), 'picovdb roots', Root.size),
      uppers: uploadBuffer(device, uppers, 'picovdb uppers', Upper.size),
      lowers: uploadBuffer(device, lowers, 'picovdb lowers', Lower.size),
      leaves: createStorage(device, Math.max(capacity.leaves, 1) * Leaf.size, 'picovdb leaves'),
      values: createStorage(device, (words + capacity.words) * 4, 'picovdb values'),
    };
    for (const { start, words } of tables) device.queue.writeBuffer(this.buffers.values, start * 4, words);
    constants.forEach((bytes, i) => device.queue.writeBuffer(this.buffers.values, starts[i] * 4, bytes));
    this.textures = new PicoVDBTextures(device, Object.values(this.buffers), capacity.pages, capacity.tiles);
  }

  /** How many regions are in view and not loaded yet. */
  get pending(): number {
    return this.visible.reduce((n, { state }) => n + (state === 'loaded' ? 0 : 1), 0);
  }

  /** Counts of regions, and the bytes that they take in the file. */
  get status(): { loaded: number; loadedBytes: number; total: number; totalBytes: number } {
    const bytes = (entries: Iterable<Entry>) => {
      let sum = 0;
      for (const { index } of entries) sum += this.reader.regions[index].size;
      return sum;
    };
    return { loaded: this.loaded.size, loadedBytes: bytes(this.loaded), total: this.entries.length, totalBytes: bytes(this.entries) };
  }

  /**
   * How high the ground is at a place, or null outside of it. All are in voxels of the full resolution.
   * It is from the finest level that is loaded there, so it can change when a tile arrives.
   */
  heightAt(grid: number, x: number, z: number): number | null {
    const { boundsMin, boundsMax, valueMin, valueScale } = this.grids[grid];
    if (!(x >= boundsMin[0] && x <= boundsMax[0] + 1 && z >= boundsMin[2] && z <= boundsMax[2] + 1)) return null;
    for (let g = grid, scale = 1; g !== NONE; g = this.grids[g].coarser, scale *= 2) {
      const level = this.grids[g];
      // The last column has no cell of its own.
      const cellX = Math.min(Math.floor(x / scale), level.boundsMax[0]);
      const cellZ = Math.min(Math.floor(z / scale), level.boundsMax[2]);
      const heights = this.tiles.get(level.upperStart + tileAt(level, cellX, cellZ));
      if (!heights) continue;
      const first = ((cellZ & 127) + 1) * PAGE_COLUMNS + (cellX & 127) + 1;
      const [u, v] = [x / scale - cellX, z / scale - cellZ];
      const along = (i: number) => heights[i] * (1 - u) + heights[i + 1] * u;
      return valueMin + (along(first) * (1 - v) + along(first + PAGE_COLUMNS) * v) * valueScale;
    }
    return null;
  }

  /** Loads what the views need, the most visible first. Regions out of view stay until their room is needed. */
  update(views: View[]): void {
    this.updates++;
    const before = this.visible;
    this.visible = [];
    for (const node of this.nodes) {
      // Its regions are no closer than the node, so none has a higher score.
      if (bestScore(node, views) <= 1) continue;
      for (const entry of node.entries) {
        const score = bestScore(entry, views);
        if (score <= 1) continue;
        entry.score = score;
        entry.seen = this.updates;
        this.visible.push(entry);
      }
    }
    for (const entry of before) {
      if (entry.seen !== this.updates) entry.score = this.updates - Number.MAX_SAFE_INTEGER;
    }
    this.visible.sort((a, b) => b.score - a.score);
    this.requestVisible();
  }

  /** Resolves when nothing is on its way: all that the last update needs is loaded, or there is no room for it. */
  async settled(): Promise<void> {
    while (this.requests.size > 0) await Promise.all(this.requests);
  }

  /** Frees the buffers and the textures. */
  destroy(): void {
    this.isDestroyed = true;
    for (const buffer of Object.values(this.buffers)) buffer.destroy();
    this.textures.destroy();
  }

  private requestVisible(): void {
    if (this.isDestroyed || this.requested > MAX_REQUESTED / 2) return;
    const now = Date.now();
    const batch: Entry[] = [];
    for (const entry of this.visible) {
      if (entry.state !== 'absent' || entry.retryAt > now) continue;
      const { size } = this.reader.regions[entry.index];
      if (this.requested > 0 && this.requested + size > MAX_REQUESTED) break;
      // Room first, so that nothing is fetched in vain.
      if (!this.makeRoom(entry)) break;
      this.requested += size;
      batch.push(entry);
    }
    if (batch.length === 0) return;
    this.load(batch).forEach((load, i) => {
      const entry = batch[i];
      const request = load.then(() => null, (error: unknown) => ({ error })).then((failure) => {
        this.requests.delete(request);
        this.requested -= this.reader.regions[entry.index].size;
        if (this.isDestroyed) return;
        if (failure) this.retryLater(entry);
        this.requestVisible();
        // Last, so that one that throws doesn't stop the stream.
        const { onload, onerror = console.error } = this.options;
        if (failure) onerror(failure.error);
        else onload?.();
      });
      this.requests.add(request);
    });
  }

  private retryLater(entry: Entry): void {
    this.freeRoom(entry);
    const wait = Math.min(RETRY[0] * 2 ** entry.failures++, RETRY[1]);
    entry.retryAt = Date.now() + wait;
    // A little later, since timers may be early.
    setTimeout(() => this.requestVisible(), wait + 10);
  }

  /** Finds room for a region, if need be that of regions with a lower score. */
  private makeRoom(entry: Entry): boolean {
    let victims: Entry[] | null = null;
    for (;;) {
      const runs = mapPools((name) => this.pools[name].take(entry.needs[name]));
      if (POOLS.every((name) => runs[name])) {
        entry.room = runs as Record<PoolName, Run>;
        return true;
      }
      for (const name of POOLS) if (runs[name]) this.pools[name].give(runs[name]);
      victims ??= [...this.loaded].filter(({ score }) => score * (score > 0 ? TAKEOVER : 1) < entry.score).sort((a, b) => b.score - a.score);
      const victim = victims.pop();
      if (!victim) return false;
      this.unload(victim);
    }
  }

  private freeRoom(entry: Entry): void {
    for (const name of POOLS) this.pools[name].give(entry.room![name]);
    entry.room = null;
    entry.state = 'absent';
    this.loaded.delete(entry);
  }

  private unload(entry: Entry): void {
    if (entry.table !== undefined) {
      this.device.queue.writeBuffer(this.buffers.values, entry.table * 4, Uint32Array.of(NONE));
      this.tiles.delete(entry.table);
      this.freeRoom(entry);
      return;
    }
    this.device.queue.writeBuffer(this.buffers.lowers, entry.index * LOWER_U32 * 4, unloadedLower(this.reader.regions[entry.index]));
    this.freeRoom(entry);
    this.updateTextures(entry);
  }

  /** Makes the textures again after a region was loaded, with these leaves, or unloaded. */
  private updateTextures({ index, needs, room }: Entry, leaves = new Uint32Array()): void {
    const { grid, origin } = this.reader.regions[index];
    const isFog = Kind.cases[this.grids[grid].kind] === 'density';
    this.textures.update([{ grid, isFog, origin, lower: index, leafStart: room?.leaves.start ?? 0, leafCount: needs.leaves, page: room?.pages.start ?? null, sides: sidesOf(leaves, { leafStart: 0, leafCount: leaves.length / LEAF_U32, isFog }) }]);
  }

  /** Fetches regions into the room that they have. */
  private load(batch: Entry[]): Promise<void>[] {
    for (const entry of batch) entry.state = 'loading';
    return this.reader.readRegions(batch.map(({ index }) => index)).map(async (read, i) => {
      const put = await read;
      if (this.isDestroyed) return;
      const entry = batch[i];
      if (entry.table === undefined) this.putNodes(entry, put);
      else this.putTile(entry, entry.table, put);
      entry.state = 'loaded';
      this.loaded.add(entry);
      entry.failures = 0;
    });
  }

  /** Writes a tile of heights to its page, and then the page to the table. */
  private putTile({ room }: Entry, table: number, put: Put): void {
    const heights = new Uint16Array(PAGE);
    put(NOWHERE, { ...NOTHING, heights });
    const page = room!.tiles.start;
    this.textures.writePage(page, heights);
    this.device.queue.writeBuffer(this.buffers.values, table * 4, Uint32Array.of(page));
    this.tiles.set(table, heights);
  }

  /** Writes a lower node, its leaves and its values, and makes the textures of them. */
  private putNodes(entry: Entry, put: Put): void {
    const { leaves, words } = entry.room!;
    const { grid, upper, values, surface } = this.reader.regions[entry.index];
    const size = this.reader.valueSize(grid);
    const lower = new Uint32Array(LOWER_U32);
    const nodes = new Uint32Array(leaves.size * LEAF_U32);
    const bytes = new Uint8Array(words.size * 4);
    const colors = words.size * 4 - (this.reader.isPainted(grid) ? surface * 4 : 0);
    put(
      { upper, lower: entry.index, leaf: leaves.start, value: (words.start * 4) / size, surface: words.start + colors / 4 },
      { lower, leaves: nodes, values: bytes.subarray(0, values * size), colors: bytes.subarray(colors), heights: new Uint16Array(0) },
    );
    const { queue } = this.device;
    queue.writeBuffer(this.buffers.leaves, leaves.start * LEAF_U32 * 4, nodes);
    queue.writeBuffer(this.buffers.values, words.start * 4, bytes);
    queue.writeBuffer(this.buffers.lowers, entry.index * LOWER_U32 * 4, lower);
    this.updateTextures(entry, nodes);
  }
}

/** The box around some others. */
function boxAround(boxes: Box[]): Pick<Box, 'origin' | 'size'> {
  const origin = [0, 1, 2].map((a) => boxes.reduce((low, box) => Math.min(low, box.origin[a]), Infinity));
  return { origin, size: origin.map((low, a) => boxes.reduce((high, box) => Math.max(high, box.origin[a] + box.size[a]), -Infinity) - low) };
}

/** A record with a value for each pool. */
function mapPools<T>(of: (name: PoolName) => T): Record<PoolName, T> {
  return { leaves: of('leaves'), words: of('words'), pages: of('pages'), tiles: of('tiles') };
}

/** The highest score of a box in the views of its grid. */
function bestScore(box: Box, views: View[]): number {
  let score = 0;
  for (const view of views) {
    if ((view.grid ?? 0) === box.grid) score = Math.max(score, viewScore(box, view));
  }
  return score;
}

/**
 * The score of a box in a view: how many pixels wide the voxels of the next
 * coarser level are, or 0 out of view. This runs for many regions on each
 * update, so it makes no arrays.
 */
function viewScore({ origin, scale, size }: Box, { eye, width = 0, spread, planes }: View): number {
  const x = origin[0];
  const y = origin[1];
  const z = origin[2];
  const sx = size[0];
  const sy = size[1];
  const sz = size[2];
  if (planes) {
    for (let i = 0; i < planes.length; i++) {
      const plane = planes[i];
      // The corner furthest along the normal is behind the plane only when all of the box is.
      const furthest = plane[0] * (plane[0] > 0 ? x + sx : x) + plane[1] * (plane[1] > 0 ? y + sy : y) + plane[2] * (plane[2] > 0 ? z + sz : z);
      if (furthest + plane[3] < 0) return 0;
    }
  }
  const dx = Math.max(x - eye[0], 0, eye[0] - x - sx);
  const dy = Math.max(y - eye[1], 0, eye[1] - y - sy);
  const dz = Math.max(z - eye[2], 0, eye[2] - z - sz);
  const pixel = width + Math.sqrt(dx * dx + dy * dy + dz * dz) * spread;
  return Math.min((scale * 2) / pixel, Number.MAX_SAFE_INTEGER);
}

/**
 * The planes to the left, right, bottom, and top of a view, from the
 * column-major 4x4 matrix that takes voxels to clip space. Each is
 * [a, b, c, d], and ax + by + cz + d >= 0 is in view.
 */
export function frustumPlanes(clipFromVoxel: ArrayLike<number>): [number, number, number, number][] {
  const m = clipFromVoxel;
  const plane = (row: number, sign: number) => [0, 4, 8, 12].map((column) => m[column + 3] + sign * m[column + row]) as [number, number, number, number];
  return [plane(0, 1), plane(0, -1), plane(1, 1), plane(1, -1)];
}
