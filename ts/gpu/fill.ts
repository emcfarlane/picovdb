// Edits of whole models with distances that kernels work out on the GPU
// (wgsl/fill_*.wgsl). The library finds the leaves that need some and hands them
// out in batches. It takes the distances back, and does all the rest.
//
//   const kernels = new FillKernels(device);
//   await kernels.offset(model, 2);
//   await kernels.union(model, bolt, { scale: 0.5, move: [0, 40, 0] });
//
// Each does the same as the call of the model with its name. The models can't be
// edited until it is done. importSTL in stl.ts takes the kernels as an option.

import { OPS, type Model, type Placement } from '../edit.ts';
import { picovdbWgsl } from '../shaders.ts';
import { Staged, check, type Exports } from '../wasm.ts';
import structsWgsl from '../../wgsl/gen/fill.wgsl' with { type: 'text' };
import fillWgsl from '../../wgsl/fill.wgsl' with { type: 'text' };
import nearestWgsl from '../../wgsl/fill_nearest.wgsl' with { type: 'text' };
import offsetWgsl from '../../wgsl/fill_offset.wgsl' with { type: 'text' };
import placeWgsl from '../../wgsl/fill_place.wgsl' with { type: 'text' };
import meshWgsl from '../../wgsl/fill_mesh.wgsl' with { type: 'text' };
import { createStorage } from './device.ts';
import { Kernels, type Bindings } from './kernels.ts';

const LEAF = 512;
/** picovdb_fill_kernel */
const KERNELS = ['offset', 'place', 'mesh'] as const;
/** Bytes of picovdb_fill_batch in the module. */
const BATCH_BYTES = 21 * 4;

/** picovdb_fill_batch. The bytes are in the memory of the library. */
interface Batch {
  kernel: number;
  leafCount: number;
  resultCount: number;
  passCount: number;
  source: number;
  params: Uint8Array<ArrayBuffer>;
  leaves: Uint8Array<ArrayBuffer>;
  arrays: Uint8Array<ArrayBuffer>[];
}

const treeWgsl = picovdbWgsl.replaceAll('//@group', '@group');

export class FillKernels {
  readonly device: GPUDevice;
  /**
   * How many leaves a batch has at most. Larger ones are no faster, and need more memory.
   * @internal
   */
  mostLeaves = 4096;
  private readonly kernels: Record<(typeof KERNELS)[number], Kernels>;

  constructor(device: GPUDevice) {
    this.device = device;
    const fill = structsWgsl + fillWgsl;
    this.kernels = {
      offset: new Kernels(device, 'fill offset', treeWgsl + fill + nearestWgsl + offsetWgsl),
      place: new Kernels(device, 'fill place', treeWgsl + fill + placeWgsl),
      mesh: new Kernels(device, 'fill mesh', fill + nearestWgsl + meshWgsl),
    };
  }

  /** Moves all of the surface out by so many voxels, or in if it is below zero. */
  async offset(model: Model, amount: number): Promise<void> {
    await this.edit([model], 'offset', (ex, out) => ex.picovdb_fill_offset(model.ptr, amount, out));
  }

  /** Adds another model. */
  async union(model: Model, other: Model, placement?: Placement): Promise<void> {
    await this.combine('union', model, other, placement);
  }

  /** Cuts another model off. */
  async subtract(model: Model, other: Model, placement?: Placement): Promise<void> {
    await this.combine('subtract', model, other, placement);
  }

  /** Keeps only what is also in another model. */
  async intersect(model: Model, other: Model, placement?: Placement): Promise<void> {
    await this.combine('intersect', model, other, placement);
  }

  private async combine(what: (typeof OPS)[number], model: Model, other: Model, { scale = 1, rotation = [0, 0, 0, 1], move = [0, 0, 0] }: Placement = {}): Promise<void> {
    if (other.ex !== model.ex) throw new Error('a model of another editor');
    await this.edit([model, other], what, (ex, out) => {
      using memory = new Staged(ex);
      return ex.picovdb_fill_combine(model.ptr, other.ptr, memory.floats([scale, ...rotation, ...move]), OPS.indexOf(what), out);
    });
  }

  private async edit(models: Model[], what: string, start: (ex: Exports, out: number) => number): Promise<void> {
    const { ex } = models[0];
    for (const model of models) model.readers++;
    try {
      await this.run(ex, what, (out) => start(ex, out), (fill) => ex.picovdb_fill_finish(fill));
    } finally {
      for (const model of models) model.readers--;
    }
  }

  /**
   * Fills all batches, between two calls that start and finish.
   * @internal
   */
  async run(ex: Exports, what: string, start: (out: number) => number, finish: (fill: number) => number): Promise<void> {
    using buffers = new Buffers(this.device);
    // While the library takes the distances of a batch, the GPU works on the next.
    const waiting: Promise<Uint8Array>[] = [];
    let count = 0;
    let fill = 0;
    const out = ex.picovdb_alloc(BATCH_BYTES);
    try {
      check(ex, what, start(out));
      fill = new Uint32Array(ex.memory.buffer, out, 1)[0];
      while (true) {
        while (waiting.length < 2 && check(ex, what, ex.picovdb_fill_next(fill, this.mostLeaves, out)) === 1) {
          const distances = this.distancesOf(buffers, readBatch(ex, out), count++ % 2);
          distances.catch(() => {}); // it is thrown when its turn comes
          waiting.push(distances);
        }
        const next = waiting.shift();
        if (!next) break;
        using memory = new Staged(ex);
        check(ex, what, ex.picovdb_fill_put(fill, memory.bytes(await next)));
      }
      check(ex, what, finish(fill));
    } finally {
      if (fill) ex.picovdb_fill_free(fill);
      ex.picovdb_free(out, BATCH_BYTES);
    }
  }

  /** Runs the kernel for a batch. The bytes are good until the second batch after it. */
  private async distancesOf(buffers: Buffers, batch: Batch, turn: number): Promise<Uint8Array> {
    const { device } = this;
    const bytes = batch.resultCount * LEAF * 4;
    // After an error the GPU leaves the work out, and the bytes are old ones.
    device.pushErrorScope('out-of-memory');
    device.pushErrorScope('validation');
    let staging: GPUBuffer;
    let errors: Promise<GPUError | null>[];
    try {
      staging = buffers.get(`staging ${turn}`, bytes, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
      staging.unmap(); // from the last time
      this.submit(buffers, batch, staging);
    } finally {
      errors = [device.popErrorScope(), device.popErrorScope()];
    }
    const [, ...found] = await Promise.all([staging.mapAsync(GPUMapMode.READ, 0, bytes), ...errors]);
    for (const error of found) if (error) throw new Error(`the GPU failed: ${error.message}`);
    return new Uint8Array(staging.getMappedRange(0, bytes));
  }

  /** Runs the kernel for a batch, and copies its distances. */
  private submit(buffers: Buffers, batch: Batch, staging: GPUBuffer): void {
    const { leafCount, resultCount, passCount } = batch;
    const name = KERNELS[batch.kernel];
    const kernel = this.kernels[name];
    const source = Object.fromEntries(batch.arrays.map((bytes, i) => [i, buffers.upload(`array ${i}`, bytes, batch.source)]));
    const own = { 6: buffers.upload('params', batch.params), 7: buffers.upload('leaves', batch.leaves) };
    const words = (name: string, perVoxel: number) => buffers.get(name, leafCount * LEAF * perVoxel * 4);

    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    /** Runs the entry points of fill_nearest.wgsl. */
    const passOn = (bindings: Bindings) => {
      for (let i = 0; i < passCount; i++) kernel.dispatch(pass, i === 0 ? 'passFirst' : i % 2 === 1 ? 'passOdd' : 'passEven', leafCount, bindings);
    };
    let distances = words('distances 0', 1);
    if (name === 'offset') {
      const before = words('before', 1);
      const all = { ...own, 8: before, 9: words('disks', 8), 10: words('things', 1), 11: distances };
      kernel.dispatch(pass, 'load', leafCount, { ...source, ...own, 8: before });
      kernel.dispatch(pass, 'makeDisks', leafCount, all);
      kernel.dispatch(pass, 'lookDown', leafCount, all);
      passOn(all);
      kernel.dispatch(pass, 'finish', resultCount, all);
    } else if (name === 'mesh') {
      const { 0: points, 1: triangles, 2: close } = source;
      const nearest = { 0: points, 1: triangles, ...own, 10: words('things', 1), 11: distances };
      kernel.dispatch(pass, 'measure', leafCount, { ...nearest, 2: close });
      passOn(nearest);
    } else {
      kernel.dispatch(pass, 'place', leafCount, { ...source, ...own, 8: distances });
      for (let i = 0; i < passCount; i++) {
        const widened = words(`distances ${(i + 1) % 2}`, 1);
        kernel.dispatch(pass, 'widen', leafCount, { ...own, 8: distances, 9: widened });
        distances = widened;
      }
    }
    pass.end();
    encoder.copyBufferToBuffer(distances, 0, staging, 0, resultCount * LEAF * 4);
    this.device.queue.submit([encoder.finish()]);
  }
}

function readBatch(ex: Exports, ptr: number): Batch {
  const [kernel, leafCount, resultCount, passCount, source, ...rest] = new Uint32Array(ex.memory.buffer, ptr, BATCH_BYTES / 4);
  const bytes = (i: number) => new Uint8Array(ex.memory.buffer, rest[2 * i], rest[2 * i + 1]);
  return { kernel, leafCount, resultCount, passCount, source, params: bytes(0), leaves: bytes(1), arrays: [2, 3, 4, 5, 6, 7].map(bytes) };
}

/** Buffers by name that the batches of an edit share. They only grow. */
class Buffers {
  private readonly device: GPUDevice;
  private readonly buffers = new Map<string, { buffer: GPUBuffer; version: number }>();

  constructor(device: GPUDevice) {
    this.device = device;
  }

  get(name: string, bytes: number, usage?: number): GPUBuffer {
    return this.entry(name, bytes, usage).buffer;
  }

  /** Writes bytes unless the buffer has this version of them. */
  upload(name: string, bytes: Uint8Array<ArrayBuffer>, version = -1): GPUBuffer {
    const whole = bytes.length & ~3;
    const entry = this.entry(name, whole + 4, name === 'params' ? GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST : undefined);
    if (version !== -1 && entry.version === version) return entry.buffer;
    this.device.queue.writeBuffer(entry.buffer, 0, bytes, 0, whole);
    if (whole < bytes.length) {
      const last = new Uint8Array(4);
      last.set(bytes.subarray(whole));
      this.device.queue.writeBuffer(entry.buffer, whole, last);
    }
    entry.version = version;
    return entry.buffer;
  }

  private entry(name: string, bytes: number, usage?: number): { buffer: GPUBuffer; version: number } {
    let entry = this.buffers.get(name);
    if (!entry || entry.buffer.size < bytes) {
      entry?.buffer.destroy();
      const size = Math.max(Math.ceil(bytes / 16) * 16, 16);
      entry = { buffer: usage === undefined ? createStorage(this.device, size, name) : this.device.createBuffer({ label: name, size, usage }), version: -1 };
      this.buffers.set(name, entry);
    }
    return entry;
  }

  [Symbol.dispose](): void {
    for (const { buffer } of this.buffers.values()) buffer.destroy();
  }
}
