// Plays fog that changes, such as fire and smoke: many frames in one file. Each frame is unpacked
// into the same 3D texture, which a ray reads much faster than the tree.
//
//   const fire = await PicoVDBSequence.open(device, 'fire.pvdb');
//   // Bind fire.texture once. It stays the same.
//   // When the next frame is due:
//   if (fire.show(next)) next = (next + 1) % fire.count;
//
// A frame starts at each grid that has the name of the first grid. So a file with the grids
// density, flame, density, flame has two frames. In the texture, density is red and flame is
// green. `picovdb convert` makes such a file from one NanoVDB file for each frame.

import { Upper } from './gen/gpu.ts';
import { createStorage, uploadBuffer } from './gpu/device.ts';
import { Kernels } from './gpu/kernels.ts';
import { FORMAT_MAX, PicoVDBReader, gridBytes, gridType, urlRange, type PicoVDBFile, type PicoVDBGrid, type ReadRange } from './picovdb.ts';
import { picovdbWgsl } from './shaders.ts';
import sequenceWgsl from '../wgsl/sequence.wgsl' with { type: 'text' };

export interface SequenceOptions {
  /** How many frames to keep loaded after the one in the texture. They wait in the memory of the page. The default is 16. */
  ahead?: number;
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
const MOST_KEPT = 64 << 20;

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
  let room = MOST_KEPT;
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
  readonly count: number;
  /** The names of the grids of a frame, at most 4. They are the red, green, blue, and alpha of the texture. */
  readonly channels: string[];
  /** The largest value of each channel in any frame. It is 1 if the file has floats, as it doesn't say how large they are. */
  readonly largest: number[];
  /**
   * A `texture_3d<f32>` with a texel for each voxel, which a sampler can blend. All frames fit
   * in it, with a border of zeros. Position p in voxels is at (p - origin + 0.5) / size.
   */
  readonly texture: GPUTexture;
  /** The voxel of the first texel, and the size of the texture. */
  readonly origin: number[];
  readonly size: number[];
  private readonly reader: PicoVDBReader;
  private readonly options: SequenceOptions;
  private readonly kernels: Kernels;
  /** The arrays of a frame, as large as they had to be so far. */
  private readonly buffers: GPUBuffer[] = [];
  private readonly frames: number[][];
  /** Whether there was memory for the texture. createTexture doesn't throw without it. */
  private readonly outOfMemory: Promise<GPUError | null>;
  /** The frames from the last one that was asked for on. Null while they are on their way. */
  private readonly loaded = new Map<number, PicoVDBFile | null>();
  /** The frame in the texture, and the one that was asked for last. */
  private shown = -1;
  private asked = 0;
  private isDestroyed = false;

  /** Opens a file, and shows its first frame. */
  static async open(device: GPUDevice, source: string | ReadRange, options: SequenceOptions = {}): Promise<PicoVDBSequence> {
    const reader = await PicoVDBReader.open(keep(typeof source === 'string' ? urlRange(source, options.request) : source));
    const sequence = new PicoVDBSequence(device, reader, options);
    try {
      if (await sequence.outOfMemory) throw new Error(`the GPU has no memory for frames of ${sequence.size.join(' × ')} voxels`);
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
    const { names } = reader;
    const grids = (this.grids = reader.grids.slice(0, names.length));
    this.frames = framesOf(names);
    this.count = this.frames.length;
    this.channels = [...new Set(names)];
    if (this.channels.length > 4) throw new Error(`a frame has ${this.channels.length} grids, and a texture only 4 channels: ${this.channels.join(', ')}`);
    if (grids.some((grid) => gridType(grid).kind !== 'density')) throw new Error('a sequence can only have fog');
    const largestOf = (grid: PicoVDBGrid) => Math.max(grid.valueMin, grid.valueMin + grid.valueScale * FORMAT_MAX[gridType(grid).format]);
    this.largest = this.channels.map((channel) => Math.max(...grids.filter((_, i) => names[i] === channel).map(largestOf)));

    // Whole slots, and a voxel around all, or the fog would end with an edge. A frame without fog has no bounds.
    const some = grids.filter(({ boundsMin, boundsMax }) => boundsMin[0] <= boundsMax[0]);
    if (some.length === 0) throw new Error('the sequence is empty');
    this.origin = [0, 1, 2].map((a) => Math.floor((Math.min(...some.map(({ boundsMin }) => boundsMin[a])) - 1) / 8) * 8);
    this.size = [0, 1, 2].map((a) => Math.ceil((Math.max(...some.map(({ boundsMax }) => boundsMax[a])) + 2) / 8) * 8 - this.origin[a]);
    if (Math.max(...this.size) > device.limits.maxTextureDimension3D) throw new Error(`the frames are ${this.size.join(' × ')} voxels, too large for a 3D texture`);
    device.pushErrorScope('out-of-memory');
    this.texture = device.createTexture({ label: 'picovdb sequence', format: 'rgba16float', dimension: '3d', size: this.size, usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC });
    this.outOfMemory = device.popErrorScope();
    this.kernels = new Kernels(device, 'picovdb sequence', picovdbWgsl.replaceAll('//@group', '@group') + sequenceWgsl);
  }

  /** Bytes of GPU memory that it takes. */
  get bytes(): number {
    return this.buffers.reduce((sum, { size }) => sum + size, 8 * this.size.reduce((a, b) => a * b));
  }

  /**
   * Puts a frame into the texture, and loads those that follow. After the last one comes the first.
   * Returns false if the frame isn't loaded yet. Then the texture stays as it is. Ask for the same
   * frame until it shows, as one that is no longer asked for is dropped when it arrives.
   */
  show(frame: number): boolean {
    this.asked = frame;
    const next = Array.from({ length: Math.min((this.options.ahead ?? 16) + 1, this.count) }, (_, i) => (frame + i) % this.count);
    for (const other of this.loaded.keys()) if (!next.includes(other)) this.loaded.delete(other);
    const file = this.loaded.get(frame);
    // While somebody looks for a place, only that frame is of use.
    for (const other of file ? next : [frame]) if (!this.loaded.has(other)) void this.load(other);
    if (!file) return false;
    if (frame !== this.shown) this.unpack(frame, file);
    this.shown = frame;
    return true;
  }

  /** Frees the texture and the buffers. */
  destroy(): void {
    this.isDestroyed = true;
    this.texture.destroy();
    for (const buffer of this.buffers) buffer.destroy();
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

  private unpack(frame: number, file: PicoVDBFile): void {
    [gridBytes(file.grids), file.roots, file.uppers, file.lowers, file.leaves, file.values].forEach((array, i) => {
      const old = this.buffers[i];
      if (!old || old.size < array.byteLength) {
        // This throws if the frame is too large. A frame without fog has no nodes, but a binding needs room for one.
        this.buffers[i] = createStorage(this.device, Math.max(array.byteLength, Upper.size), 'picovdb frame');
        old?.destroy();
      }
      this.device.queue.writeBuffer(this.buffers[i], 0, array);
    });
    const grids = [0, 1, 2, 3].map((channel) => this.frames[frame].findIndex((grid) => this.reader.names[grid] === this.channels[channel]));
    const job = uploadBuffer(this.device, Uint32Array.of(...this.origin, 0, ...grids), 'picovdb frame');
    const encoder = this.device.createCommandEncoder({ label: 'picovdb frame' });
    const pass = encoder.beginComputePass({ label: 'picovdb frame' });
    this.kernels.dispatch(pass, 'unpackFrame', this.size.reduce((n, v) => (n * v) / 8, 1), { ...this.buffers, 9: job, 10: this.texture.createView() });
    pass.end();
    this.device.queue.submit([encoder.finish()]);
    job.destroy();
  }
}
