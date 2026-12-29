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
// something to draw at any time. picovdbTrace does that, and it picks a level by the
// same rule as this file.

import { Kind } from './gen/gpu.ts';
import { BRICK_BYTES, PAGE_BYTES, PicoVDBTextures, sidesOf } from './gpu/textures.ts';
import { createStorage, uploadBuffer } from './gpu/device.ts';
import { LEAF_U32, LOWER_U32, NONE, PicoVDBReader, UPPER_U32, VALUES_START, gridBytes, rootKey, unloadedLower, urlRange, type PicoVDBGrid, type ReadRange } from './picovdb.ts';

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
 * What a region needs room for, and the bytes of each. A leaf includes its brick, words are u32s of the
 * values buffer for a region's values and then its colors or positions, and a page holds the leaps of a
 * region. See gpu/textures.ts for leaps and bricks.
 */
const ITEM_BYTES = { leaves: LEAF_U32 * 4 + BRICK_BYTES, words: 4, pages: PAGE_BYTES };
type PoolName = keyof typeof ITEM_BYTES;
const POOLS = Object.keys(ITEM_BYTES) as PoolName[];

/** A cube of a grid that views may see. */
interface Cube {
  /** The full resolution grid that it belongs to, and how many of its voxels are along one of its own. */
  grid: number;
  scale: number;
  /** Its first voxel and its width, in voxels of the full resolution. */
  origin: number[];
  size: number;
}

/** A region of the file and what is known of it here. */
interface Entry extends Cube {
  index: number;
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

/** An upper node and its regions. */
interface Node extends Cube {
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
    // The surface index of a region counts from the start of the values, so colors start there too. So do positions.
    this.grids = reader.grids.map((grid, g) => ({ ...grid, words: reader.wordSize(g) > 0 ? 0 : NONE }));

    const place = this.grids.map(() => ({ grid: 0, scale: 1 }));
    this.names.forEach((_, grid) => {
      for (let g = grid, scale = 1; g !== NONE; g = this.grids[g].coarser, scale *= 2) place[g] = { grid, scale };
    });
    this.entries = reader.regions.map((region, index) => {
      const { grid, scale } = place[region.grid];
      const wordSize = reader.wordSize(region.grid);
      return {
        index,
        grid,
        scale,
        origin: region.origin.map((v) => v * scale),
        size: 128 * scale,
        needs: {
          leaves: region.leaves,
          // A position of n words starts at a multiple of n, so up to n - 1 words before it stay free.
          words: Math.ceil((region.values * reader.valueSize(region.grid)) / 4) + (region.surface * wordSize) / 4 + Math.max(wordSize / 4 - 1, 0),
          pages: 1,
        },
        state: 'absent',
        room: null,
        score: this.grids[region.grid].coarser === NONE ? Infinity : -Infinity,
        seen: 0,
        failures: 0,
        retryAt: 0,
      };
    });
    this.nodes = reader.uppers.filter(({ grid }) => this.grids[grid].coarser !== NONE).map(({ grid, origin, firstRegion, block }) => ({
      ...place[grid],
      origin: origin.map((v) => v * place[grid].scale),
      size: 4096 * place[grid].scale,
      entries: this.entries.slice(firstRegion, firstRegion + block.regions.length),
    }));

    // The upper nodes and their values stay loaded. Every lower node has its place, but no leaves yet.
    const uppers = new Uint32Array(reader.uppers.length * UPPER_U32);
    const constants = reader.uppers.map((upper) => new Uint8Array(Math.ceil((upper.constants * reader.valueSize(upper.grid)) / 4) * 4));
    let words = VALUES_START / 4;
    const starts = reader.uppers.map((upper, i) => {
      const start = words;
      const size = reader.valueSize(upper.grid);
      reader.putUpper(i, { lower: upper.firstRegion, value: (start * 4) / size }, uppers.subarray(i * UPPER_U32, (i + 1) * UPPER_U32), constants[i].subarray(0, upper.constants * size));
      words += constants[i].length / 4;
      return start;
    });
    const lowers = new Uint32Array(reader.regions.length * LOWER_U32);
    reader.regions.forEach((region, i) => lowers.set(unloadedLower(region), i * LOWER_U32));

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
    this.pools = mapPools((name) => new Pool(name === 'words' ? words : 0, capacity[name]));

    this.buffers = {
      grids: uploadBuffer(device, gridBytes(this.grids), 'picovdb grids'),
      roots: uploadBuffer(device, new Uint32Array(reader.uppers.flatMap(({ origin }) => rootKey(origin))), 'picovdb roots'),
      uppers: uploadBuffer(device, uppers, 'picovdb uppers'),
      lowers: uploadBuffer(device, lowers, 'picovdb lowers'),
      leaves: createStorage(device, Math.max(capacity.leaves, 1) * LEAF_U32 * 4, 'picovdb leaves'), // a binding needs room for one
      values: createStorage(device, (words + capacity.words) * 4, 'picovdb values'),
    };
    constants.forEach((bytes, i) => device.queue.writeBuffer(this.buffers.values, starts[i] * 4, bytes));
    this.textures = new PicoVDBTextures(device, Object.values(this.buffers), capacity.pages);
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
      const { leaves, words } = entry.room!;
      const { grid, upper, values } = this.reader.regions[entry.index];
      const size = this.reader.valueSize(grid);
      const lower = new Uint32Array(LOWER_U32);
      const nodes = new Uint32Array(leaves.size * LEAF_U32);
      const bytes = new Uint8Array(words.size * 4);
      const wordSize = this.reader.wordSize(grid) || 4;
      const first = Math.ceil((words.start * 4 + values * size) / wordSize); // color or position
      put(
        { upper, lower: entry.index, leaf: leaves.start, value: (words.start * 4) / size, surface: first },
        { lower, leaves: nodes, values: bytes.subarray(0, values * size), words: bytes.subarray(first * wordSize - words.start * 4) },
      );
      const { queue } = this.device;
      queue.writeBuffer(this.buffers.leaves, leaves.start * LEAF_U32 * 4, nodes);
      queue.writeBuffer(this.buffers.values, words.start * 4, bytes);
      queue.writeBuffer(this.buffers.lowers, entry.index * LOWER_U32 * 4, lower);
      entry.state = 'loaded';
      this.loaded.add(entry);
      this.updateTextures(entry, nodes);
      entry.failures = 0;
    });
  }
}

/** A record with a value for each pool. */
function mapPools<T>(of: (name: PoolName) => T): Record<PoolName, T> {
  return { leaves: of('leaves'), words: of('words'), pages: of('pages') };
}

/** The highest score of a cube in the views of its grid. */
function bestScore(cube: Cube, views: View[]): number {
  let score = 0;
  for (const view of views) {
    if ((view.grid ?? 0) === cube.grid) score = Math.max(score, viewScore(cube, view));
  }
  return score;
}

/**
 * The score of a cube in a view: how many pixels wide the voxels of the next
 * coarser level are, or 0 out of view. This runs for many regions on each
 * update, so it makes no arrays.
 */
function viewScore({ origin, scale, size }: Cube, { eye, width = 0, spread, planes }: View): number {
  const x = origin[0];
  const y = origin[1];
  const z = origin[2];
  if (planes) {
    for (let i = 0; i < planes.length; i++) {
      const plane = planes[i];
      // The corner furthest along the normal is behind the plane only when all of the box is.
      const furthest = plane[0] * (plane[0] > 0 ? x + size : x) + plane[1] * (plane[1] > 0 ? y + size : y) + plane[2] * (plane[2] > 0 ? z + size : z);
      if (furthest + plane[3] < 0) return 0;
    }
  }
  const dx = Math.max(x - eye[0], 0, eye[0] - x - size);
  const dy = Math.max(y - eye[1], 0, eye[1] - y - size);
  const dz = Math.max(z - eye[2], 0, eye[2] - z - size);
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
