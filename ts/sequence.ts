// Plays a sequence: a file with many frames, which can hold any solids and fog. Each frame goes to
// the same GPU buffers and textures, which have room for the largest one.
//
//   const sequence = await PicoVDBSequence.open(device, 'sequence.pvdb');
//   // Bind sequence.buffers and sequence.textures once. They stay the same.
//   // When the next frame is due:
//   if (sequence.show(next)) next = (next + 1) % sequence.frameCount;
//
// A frame starts at each grid that has the name of the first grid. So a file with the grids
// density, flame, density, flame has two frames. For shaders, density is grid 0 and flame is
// grid 1. `picovdb convert` makes such a file from one NanoVDB file for each frame.

import { Grid, Leaf, Lower, Root, Upper } from './gen/gpu.ts';
import { createStorage } from './gpu/device.ts';
import { PicoVDBTextures } from './gpu/textures.ts';
import { FORMAT_MAX, NONE, PicoVDBReader, gridBytes, gridType, urlRange, type PicoVDBFile, type PicoVDBGrid, type ReadRange } from './picovdb.ts';

export interface SequenceOptions {
  /** How many frames to keep loaded after the one that shows. They wait in the memory of the page. The default is 16. */
  framesAhead?: number;
  /** Options for the requests to a URL. */
  request?: RequestInit;
  /** Called when a frame arrives. If show had to do without it, call show again. */
  onload?: () => void;
  /** Called when a frame could not be loaded. If show still needs it after a second, it is tried again. The default logs the error. */
  onerror?: (error: unknown) => void;
}

/** Milliseconds until a frame that failed is tried again. */
const RETRY = 1000;
/** Bytes of the file that stay in memory. Most sequences are short and play again and again, and not all browsers cache parts of a file. */
const MAX_KEPT = 64 << 20;

/** The grids of each frame, as indices of the names. */
export function framesOf(names: string[]): number[][] {
  const frames: number[][] = [];
  names.forEach((name, grid) => {
    if (name === names[0]) frames.push([]);
    frames.at(-1)!.push(grid);
  });
  return frames;
}

/** Keeps what was read, as long as there is room. */
function keep(read: ReadRange): ReadRange {
  const parts = new Map<string, Uint8Array<ArrayBuffer>>();
  let room = MAX_KEPT;
  return async (offset, size) => {
    const key = `${offset} ${size}`;
    const bytes = parts.get(key) ?? (await read(offset, size));
    if (!parts.has(key) && size <= room) {
      parts.set(key, bytes);
      room -= size;
    }
    return bytes;
  };
}

export class PicoVDBSequence {
  readonly device: GPUDevice;
  /** The grids of all frames, in the order of the file. */
  readonly grids: PicoVDBGrid[];
  /** How many frames there are. */
  readonly frameCount: number;
  /** The names of the grids of a frame. Shaders find the grids in this order. One that a frame doesn't have is empty. */
  readonly names: string[];
  /** The largest value of each of these in any frame, if they are fog. It is 1 if the file has floats, as it doesn't say how large they are. */
  readonly largestValues: number[];
  /** The arrays that shaders bind, in the order of their bindings. They stay the same until destroy. */
  readonly buffers: { grids: GPUBuffer; roots: GPUBuffer; uppers: GPUBuffer; lowers: GPUBuffer; leaves: GPUBuffer; values: GPUBuffer };
  /** The textures that shaders bind. They stay the same too. */
  readonly textures: PicoVDBTextures;
  private readonly reader: PicoVDBReader;
  private readonly options: SequenceOptions;
  /** For each frame, the grid with each name or -1, and then their coarser levels, as readGrids takes them. */
  private readonly frames: number[][];
  /** Whether there was memory for all this. The GPU doesn't throw without it. */
  private readonly outOfMemory: Promise<GPUError | null>;
  /** The frames from the last one that was asked for on. Null while they are on their way. */
  private readonly loaded = new Map<number, PicoVDBFile | null>();
  /** The frame that shows, and the one that was asked for last. */
  private shown = -1;
  private asked = 0;
  private isDestroyed = false;

  /** Opens a file, and shows its first frame. */
  static async open(device: GPUDevice, source: string | ReadRange, options: SequenceOptions = {}): Promise<PicoVDBSequence> {
    const reader = await PicoVDBReader.open(keep(typeof source === 'string' ? urlRange(source, options.request) : source));
    const sequence = new PicoVDBSequence(device, reader, options);
    try {
      if (await sequence.outOfMemory) throw new Error('the GPU has no memory for the frames');
      sequence.loaded.set(0, await reader.readGrids(sequence.frames[0]));
      sequence.show(0);
    } catch (error) {
      sequence.destroy();
      throw error;
    }
    return sequence;
  }

  private constructor(device: GPUDevice, reader: PicoVDBReader, options: SequenceOptions) {
    this.device = device;
    this.reader = reader;
    this.options = options;
    this.grids = reader.grids.slice(0, reader.names.length);
    if (this.grids.every(({ upperCount }) => upperCount === 0)) throw new Error('the sequence is empty');
    this.names = [...new Set(reader.names)];
    const largestOf = (grid: PicoVDBGrid) => Math.max(grid.valueMin, grid.valueMin + grid.valueScale * FORMAT_MAX[gridType(grid).format]);
    this.largestValues = this.names.map((name) => Math.max(...this.grids.filter((_, i) => reader.names[i] === name).map(largestOf)));
    this.frames = framesOf(reader.names).map((frame) => {
      const indices = this.names.map((name) => frame.find((grid) => reader.names[grid] === name) ?? -1);
      // Those that this adds are looked at as well.
      for (const grid of indices) if (grid >= 0 && reader.grids[grid].coarser !== NONE) indices.push(reader.grids[grid].coarser);
      return indices;
    });
    this.frameCount = this.frames.length;

    // The bytes of each array. A binding needs room for one node, also if no frame has any.
    const sizes = this.frames.map((frame) => reader.arraySizes(frame));
    const largest = [Grid, Root, Upper, Lower, Leaf, { size: 0 }].map(({ size }, array) => Math.max(size, ...sizes.map((frame) => frame[array])));
    const made: GPUBuffer[] = [];
    const storage = (label: string) => {
      const buffer = createStorage(device, largest[made.length], `picovdb ${label}`);
      made.push(buffer);
      return buffer;
    };
    device.pushErrorScope('out-of-memory');
    try {
      this.buffers = { grids: storage('grids'), roots: storage('roots'), uppers: storage('uppers'), lowers: storage('lowers'), leaves: storage('leaves'), values: storage('values') };
      this.textures = new PicoVDBTextures(device, made);
    } catch (error) {
      for (const buffer of made) buffer.destroy(); // a frame is too large
      throw error;
    } finally {
      this.outOfMemory = device.popErrorScope();
    }
  }

  /**
   * Puts a frame on the GPU, and loads those that follow. After the last one comes the first.
   * Returns false if the frame isn't loaded yet. Then the one before still shows. Ask for the same
   * frame until it shows, as one that is no longer asked for is dropped when it arrives.
   */
  show(frame: number): boolean {
    this.asked = frame;
    const next = Array.from({ length: Math.min((this.options.framesAhead ?? 16) + 1, this.frameCount) }, (_, i) => (frame + i) % this.frameCount);
    for (const other of this.loaded.keys()) if (!next.includes(other)) this.loaded.delete(other);
    const file = this.loaded.get(frame);
    // While somebody looks for a place, only that frame is of use.
    for (const other of file ? next : [frame]) if (!this.loaded.has(other)) void this.load(other);
    if (!file) return false;
    if (frame !== this.shown) this.put(file);
    this.shown = frame;
    return true;
  }

  /** Frees the buffers and the textures. */
  destroy(): void {
    this.isDestroyed = true;
    for (const buffer of Object.values(this.buffers)) buffer.destroy();
    this.textures.destroy();
  }

  private async load(frame: number): Promise<void> {
    const { onload, onerror = console.error } = this.options;
    this.loaded.set(frame, null);
    try {
      const file = await this.reader.readGrids(this.frames[frame]);
      if (this.isDestroyed || !this.loaded.has(frame)) return; // nobody needs it any more
      this.loaded.set(frame, file);
    } catch (error) {
      if (this.isDestroyed) return;
      setTimeout(() => {
        if (this.isDestroyed || this.loaded.get(frame)) return;
        this.loaded.delete(frame);
        if (frame === this.asked) void this.load(frame);
      }, RETRY);
      return onerror(error);
    }
    onload?.();
  }

  private put(file: PicoVDBFile): void {
    const arrays = [gridBytes(file.grids), file.roots, file.uppers, file.lowers, file.leaves, file.values];
    Object.values(this.buffers).forEach((buffer, i) => this.device.queue.writeBuffer(buffer, 0, arrays[i]));
    this.textures.updateFile(file);
  }
}
