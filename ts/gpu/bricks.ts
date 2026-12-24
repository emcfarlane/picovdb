// Textures that rays go through two to three times as fast as through the arrays
// (wgsl/walk_bricks.wgsl). The GPU makes them from the arrays, region by region.
//
//   const bricks = new PicoVDBBricks(device, { grids, roots, uppers, lowers, leaves, values });
//   bricks.update(regionsOf(file)); // or bricks.updateModel(model), after each change
//   // Bind bricks.leaps, bricks.bricks and bricks.sampler next to the arrays, and
//   // use picovdbBricksWgsl in place of picovdbWgsl.
//
// A PicoVDBStream does this for what it loads, with the option bricks.

import type { Model } from '../edit.ts';
import { LEAF_U32, LOWER_U32, NONE, popcount, rootOrigin } from '../picovdb.ts';
import { picovdbWgsl } from '../shaders.ts';
import bricksWgsl from '../../wgsl/bricks.wgsl' with { type: 'text' };
import { createStorage } from './device.ts';
import { Kernels, type Bindings } from './kernels.ts';

/** Bricks in a row of the texture and rows in a slice, and the same for the pages of the leaps. */
const SIDE = 128;
/** Bytes of a row of bricks on the way to the texture: 81 rows of texels, whose length has to be a multiple of 256. */
const PITCH = 1280;
const ROW_BYTES = PITCH * 81;
/** How many rows of bricks are made at once. */
const ROWS = 64;

/** 128³ voxels of a grid. */
export interface Region {
  /** The index of its grid, and its first voxel in that. */
  grid: number;
  origin: ArrayLike<number>;
  /** The index of its lower node. */
  lower: number;
  /** Its first leaf, and how many it has: none when it isn't loaded. */
  leafStart: number;
  leafCount: number;
}

export interface Arrays {
  grids: GPUBuffer;
  roots: GPUBuffer;
  uppers: GPUBuffer;
  lowers: GPUBuffer;
  leaves: GPUBuffer;
  values: GPUBuffer;
}

export class PicoVDBBricks {
  readonly device: GPUDevice;
  readonly leaps: GPUTexture;
  readonly bricks: GPUTexture;
  readonly sampler: GPUSampler;
  private readonly arrays: Arrays;
  private readonly kernels: Kernels;
  private readonly samples: GPUBuffer;
  /** What the textures have, by place. */
  private readonly regions = new Map<string, Region>();

  constructor(device: GPUDevice, arrays: Arrays) {
    this.device = device;
    this.arrays = arrays;
    this.kernels = new Kernels(device, 'picovdb bricks', picovdbWgsl.replaceAll('//@group', '@group') + bricksWgsl);
    const texture = (label: string, format: GPUTextureFormat, count: number, size: number, usage: number) => {
      const slices = Math.ceil(count / (SIDE * SIDE));
      const rows = slices > 1 ? SIDE : Math.ceil(count / SIDE);
      const width = rows > 1 ? SIDE : count;
      if (slices * size > device.limits.maxTextureDimension3D) throw new Error(`the model has ${count} nodes, too many for the ${label}`);
      // As a render attachment, since Dawn otherwise clears it through a buffer of the same size,
      // and a device allows only 256 MB for that by default.
      return device.createTexture({ label, format, dimension: '3d', size: [width, rows, slices].map((n) => Math.max(1, n) * size), usage: usage | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC | GPUTextureUsage.RENDER_ATTACHMENT });
    };
    const lowers = arrays.lowers.size / (LOWER_U32 * 4);
    const leaves = arrays.leaves.size / (LEAF_U32 * 4);
    this.leaps = texture('picovdb leaps', 'r32uint', lowers, 16, GPUTextureUsage.STORAGE_BINDING);
    this.bricks = texture('picovdb bricks', 'r8unorm', Math.floor(leaves), 9, GPUTextureUsage.COPY_DST);
    this.sampler = device.createSampler({ label: 'picovdb bricks', magFilter: 'linear', minFilter: 'linear' });
    const rows = Math.min(ROWS, Math.ceil(leaves / SIDE));
    this.samples = device.createBuffer({ label: 'picovdb samples', size: Math.max(1, rows) * ROW_BYTES, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  }

  /** Bytes of the textures. */
  get size(): number {
    const texels = ({ width, height, depthOrArrayLayers }: GPUTexture) => width * height * depthOrArrayLayers;
    return texels(this.leaps) * 4 + texels(this.bricks);
  }

  /**
   * Makes the textures for regions that are new or not as they were. The arrays have to have
   * them. The bricks next to one that is no longer loaded keep its samples, which are right.
   */
  update(changed: Region[]): void {
    for (const region of changed) this.regions.set(keyOf(region.grid, region.origin), region);
    this.makeLeaps(changed);
    this.makeBricks(changed.filter(({ leafCount }) => leafCount > 0));
  }

  /**
   * The same for a Model, once the arrays have what takeChanges gave. It takes the changed
   * regions of the model, and also finds those that moved in the arrays since others grew.
   */
  updateModel(model: Model): void {
    const changed = new Set(model.takeChangedRegions().map((origin) => keyOf(0, origin)));
    const words = (array: number) => new Uint32Array(model.array(array).slice().buffer);
    const leaps: Region[] = [];
    const bricks: Region[] = [];
    for (const region of regionsOf({ grids: [{ upperStart: 0, upperCount: Infinity }], roots: words(1), lowers: words(3) })) {
      const key = keyOf(0, region.origin);
      const last = this.regions.get(key);
      this.regions.set(key, region);
      const isNew = !last || last.leafStart !== region.leafStart || changed.has(key);
      if (isNew) bricks.push(region);
      if (isNew || last.lower !== region.lower) leaps.push(region);
    }
    this.makeLeaps(leaps);
    this.makeBricks(bricks);
  }

  private makeLeaps(regions: Region[]): void {
    if (regions.length === 0) return;
    this.run('leaps', Uint32Array.from(regions.flatMap(({ lower }) => [lower, 0, lower, 1])), { 3: this.arrays.lowers, 4: this.arrays.leaves, 7: this.leaps.createView() });
  }

  /** Those of the regions before these too, as they have samples of the ones after theirs. */
  private makeBricks(changed: Region[]): void {
    const regions = new Map<string, Region>();
    for (const { grid, origin } of changed) {
      for (let n = 0; n < 8; n++) {
        const key = keyOf(grid, [origin[0] - (n >> 2) * 128, origin[1] - ((n >> 1) & 1) * 128, origin[2] - (n & 1) * 128]);
        const region = this.regions.get(key);
        if (region) regions.set(key, region);
      }
    }
    // Runs of leaves in rows of the texture, and the groups of 4 that they are in.
    let jobs: number[] = [];
    let copies: { row: number; leaf: number; count: number }[] = [];
    let rows = 0;
    const most = this.samples.size / ROW_BYTES;
    const flush = () => {
      if (rows === 0) return;
      this.run('bricks', Uint32Array.from(jobs), this.treeBindings(), (encoder) => {
        for (const { row, leaf, count } of copies) {
          const place = [leaf % SIDE, Math.floor(leaf / SIDE) % SIDE, Math.floor(leaf / (SIDE * SIDE))];
          encoder.copyBufferToTexture({ buffer: this.samples, offset: row * ROW_BYTES + place[0] * 9, bytesPerRow: PITCH, rowsPerImage: 9 }, { texture: this.bricks, origin: place.map((v) => v * 9) }, [count * 9, 9, 9]);
        }
      });
      jobs = [];
      copies = [];
      rows = 0;
    };
    for (const { leafStart, leafCount } of regions.values()) {
      for (let leaf = leafStart; leaf < leafStart + leafCount; ) {
        if (rows === most) flush();
        const end = Math.min(leafStart + leafCount, (Math.floor(leaf / SIDE) + 1) * SIDE);
        for (let group = leaf - (leaf % 4); group < end; group += 4) jobs.push(group, rows);
        copies.push({ row: rows++, leaf, count: end - leaf });
        leaf = end;
      }
    }
    flush();
  }

  destroy(): void {
    this.leaps.destroy();
    this.bricks.destroy();
    this.samples.destroy();
  }

  private treeBindings(): Bindings {
    const { grids, roots, uppers, lowers, leaves, values } = this.arrays;
    return { 0: grids, 1: roots, 2: uppers, 3: lowers, 4: leaves, 5: values, 8: this.samples };
  }

  private run(name: 'leaps' | 'bricks', jobs: Uint32Array<ArrayBuffer>, bindings: Bindings, then?: (encoder: GPUCommandEncoder) => void): void {
    const list = createStorage(this.device, jobs.byteLength, 'picovdb brick jobs');
    this.device.queue.writeBuffer(list, 0, jobs);
    const encoder = this.device.createCommandEncoder({ label: `picovdb ${name}` });
    const pass = encoder.beginComputePass({ label: `picovdb ${name}` });
    this.kernels.dispatch(pass, name, jobs.length / 2, { ...bindings, 6: list });
    pass.end();
    then?.(encoder);
    this.device.queue.submit([encoder.finish()]);
    list.destroy();
  }
}

const keyOf = (grid: number, origin: ArrayLike<number>) => `${grid} ${origin[0]} ${origin[1]} ${origin[2]}`;

/** All regions of some arrays. */
export function regionsOf({ grids, roots, lowers }: { grids: { upperStart: number; upperCount: number }[]; roots: Uint32Array; lowers: Uint32Array }): Region[] {
  return Array.from({ length: lowers.length / LOWER_U32 }, (_, lower) => lower).flatMap((lower) => {
    const node = lowers.subarray(lower * LOWER_U32, (lower + 1) * LOWER_U32);
    const [leafStart, upper, , slot] = node;
    // The room of a Model for more nodes is all zeros. Only the first node can be at place 0.
    if (lower > 0 && upper === 0 && slot === 0) return [];
    const place = { grid: grids.findIndex((g) => upper - g.upperStart < g.upperCount && upper >= g.upperStart), lower };
    const root = rootOrigin(roots[upper * 2], roots[upper * 2 + 1]);
    const origin = [root[0] + (slot >> 10) * 128, root[1] + ((slot >> 5) & 31) * 128, root[2] + (slot & 31) * 128];
    if (leafStart === NONE) return { ...place, origin, leafStart: 0, leafCount: 0 };
    const leafCount = (node[LOWER_U32 - 1] >>> 16) + popcount(node[LOWER_U32 - 2] & node[LOWER_U32 - 3]);
    return { ...place, origin, leafStart, leafCount };
  });
}
