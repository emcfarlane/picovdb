// The two 3D textures that picovdbTrace and picovdbFogNext read to find surfaces and fog. The
// GPU makes them from the arrays of a file.
//
// - Leaps say how far a ray can jump over empty space. Each region of 128³ voxels has a
//   page of 16³ texels, one for each slot of 8³ voxels.
// - Bricks have the distances around a surface, or the densities of fog. The texture filter
//   blends them between the voxels. Each leaf has a brick of 9³ samples.
//
// A PicoVDBStream has the textures of what it loads. For a file in buffers of your own:
//
//   const textures = PicoVDBTextures.fromFile(device, buffers, file);
//   // Bind textures.leaps, textures.bricks and textures.sampler after the buffers.
//
// For a Model, whose edits they follow:
//
//   const textures = new PicoVDBTextures(device, buffers);
//   // After each copy of its changes to the buffers:
//   textures.updateModel(model, model.takeChangedRegions());

import type { Model, Vec3 } from '../edit.ts';
import { LEAF_U32, LOWER_U32, NONE, popcount, rootOrigin, type PicoVDBFile } from '../picovdb.ts';
import { Kind } from '../gen/gpu.ts';
import { picovdbWgsl } from '../shaders.ts';
import texturesWgsl from '../../wgsl/textures.wgsl' with { type: 'text' };
import { uploadBuffer } from './device.ts';
import { Kernels, type Bindings } from './kernels.ts';

/** Indices in the list of buffers, which are also their bindings. */
const GRIDS = 0;
const ROOTS = 1;
const LOWERS = 3;
const LEAVES = 4;
const VALUES = 5;

/** How many bricks are in a row of their texture, and rows in a slice. The same for pages. */
const SIDE = 128;
/** From one row of samples to the next in the buffer that is copied to the texture. It has to be a multiple of 256. */
const BYTES_PER_ROW = 1280;
/** The same for a row of bricks, which is 9 rows of samples high and 9 deep. */
const BRICK_ROW_BYTES = BYTES_PER_ROW * 81;
/** How many rows of bricks are made at once. */
const MAX_BRICK_ROWS = 64;

/** Bricks of fog have indices below this. A texel of the leaps has 22 bits for the index, next to a density. */
const MAX_FOG_BRICKS = 1 << 22;

/** Bytes of a page of leaps. */
export const PAGE_BYTES = 16 ** 3 * 4;
/** Bytes of a brick. */
export const BRICK_BYTES = 9 ** 3;

/**
 * A region, which is a lower node and its leaves, and where it is in the buffers and textures.
 * @internal
 */
export interface TextureRegion {
  /** The index of its grid, and whether that is fog. */
  grid: number;
  isFog: boolean;
  /** Its first voxel in the grid. */
  origin: ArrayLike<number>;
  /** The index of its lower node. */
  lower: number;
  /** Its leaves. The brick of a leaf has the same index as the leaf. */
  leafStart: number;
  leafCount: number;
  /** The page for its leaps, or null when it isn't loaded. */
  page: number | null;
  /** For each leaf, whether it needs a brick and where it touches other regions, from sidesOf. */
  sides: Uint8Array;
}

/** A bit of `sides`: the leaf has a surface or fog. The lower bits are 4, 2 and 1 for the last leaves along x, y and z. */
const NEEDS_BRICK = 8;

/** The textures that picovdbTrace and picovdbFogNext need, next to the buffers of the arrays. */
export class PicoVDBTextures {
  readonly device: GPUDevice;
  /** Binds as `picovdb_leaps`, a `texture_3d<u32>`. */
  readonly leaps: GPUTexture;
  /** Binds as `picovdb_bricks`, a `texture_3d<f32>`. */
  readonly bricks: GPUTexture;
  /** Binds as `picovdb_sampler`. It blends the samples of the bricks. */
  readonly sampler: GPUSampler;
  private readonly buffers: GPUBuffer[];
  private readonly kernels: Kernels;
  private readonly samples: GPUBuffer;
  /** How many pages the directory takes. It comes first, and has the page of each lower node. */
  private readonly directoryPages: number;
  /** What the textures have, by regionKey. */
  private readonly regions = new Map<string, TextureRegion>();

  /**
   * Makes the textures of a whole file. Its arrays have to be in the buffers already, in the
   * order that shaders bind them: grids, roots, uppers, lowers, leaves, and values. The
   * buffers need the usage `STORAGE`, and room for at least one element each, even if the file
   * has none.
   */
  static fromFile(device: GPUDevice, buffers: GPUBuffer[], file: PicoVDBFile): PicoVDBTextures {
    const textures = new PicoVDBTextures(device, buffers);
    textures.updateFile(file);
    return textures;
  }

  /**
   * Makes empty textures, for updateModel or updateFile to fill. The buffers are in the same
   * order as for fromFile. More may follow, such as those of a model's channels. The buffers are
   * read again on each update, so make new textures when one is replaced.
   *
   * There is a brick for each leaf that the buffers have room for, and a page for each lower
   * node. Leave out `pages`. It is for PicoVDBStream, which loads only some of the regions.
   * Throws when a texture would be larger than the device allows. The default limits have room
   * for 3.7 million bricks and 2 million pages.
   */
  constructor(device: GPUDevice, buffers: GPUBuffer[], pages?: number) {
    this.device = device;
    this.buffers = buffers.slice(0, 6); // up to the values
    this.kernels = new Kernels(device, 'picovdb textures', picovdbWgsl.replaceAll('//@group', '@group') + texturesWgsl);
    const texture = (label: string, format: GPUTextureFormat, count: number, size: number, usage: number) => {
      const slices = Math.ceil(count / (SIDE * SIDE));
      const rows = slices > 1 ? SIDE : Math.ceil(count / SIDE);
      const width = rows > 1 ? SIDE : count;
      if (slices * size > device.limits.maxTextureDimension3D) throw new Error(`the model has ${count} nodes, too many for the ${label}`);
      // RENDER_ATTACHMENT is only for Dawn. Without it, Dawn clears the texture with a buffer of
      // the same size, and by default a device allows no buffer over 256 MB.
      return device.createTexture({ label, format, dimension: '3d', size: [width, rows, slices].map((n) => Math.max(1, n) * size), usage: usage | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC | GPUTextureUsage.RENDER_ATTACHMENT });
    };
    const lowers = Math.floor(buffers[LOWERS].size / (LOWER_U32 * 4));
    const bricks = Math.floor(buffers[LEAVES].size / (LEAF_U32 * 4));
    this.directoryPages = Math.max(1, Math.ceil(lowers / 4096));
    this.leaps = texture('picovdb leaps', 'r32uint', this.directoryPages + (pages ?? lowers), 16, GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_DST);
    this.bricks = texture('picovdb bricks', 'r8unorm', bricks, 9, GPUTextureUsage.COPY_DST);
    this.sampler = device.createSampler({ label: 'picovdb sampler', magFilter: 'linear', minFilter: 'linear' });
    const rows = Math.min(MAX_BRICK_ROWS, Math.ceil(bricks / SIDE));
    this.samples = device.createBuffer({ label: 'picovdb samples', size: Math.max(1, rows) * BRICK_ROW_BYTES, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  }

  /** Bytes of GPU memory that the textures take. */
  get size(): number {
    const texels = ({ width, height, depthOrArrayLayers }: GPUTexture) => width * height * depthOrArrayLayers;
    return texels(this.leaps) * 4 + texels(this.bricks);
  }

  /**
   * Makes the textures again for regions that were loaded, unloaded or changed. The buffers
   * have to be written before. The bricks next to an unloaded region keep the samples that
   * they have of it, as these are still right.
   * @internal
   */
  update(changed: TextureRegion[]): void {
    if (changed.some(({ isFog, leafStart, leafCount }) => isFog && leafStart + leafCount > MAX_FOG_BRICKS)) throw new Error('the fog has too many nodes for the picovdb leaps');
    for (const region of changed) this.regions.set(regionKey(region.grid, region.origin), region);
    this.makeLeaps(changed);
    for (const isFog of [false, true]) this.makeBricks(changed.filter((region) => region.isFog === isFog), isFog);
  }

  /**
   * Makes the textures of another file. Write its arrays to the same buffers first. Throws when
   * a leaf of fog has an index of 2^22 or more, as the leaps have no room for that.
   */
  updateFile(file: PicoVDBFile): void {
    this.regions.clear();
    this.update(regionsOf(file).map((region) => ({ ...region, sides: sidesOf(file.leaves, region) })));
  }

  /**
   * Makes the textures again where a model changed. Call it after each `model.takeChanges()`,
   * once the changes are in the buffers, and before the next frame.
   *
   * The changed regions are those from `model.takeChangedRegions()`. New textures make every
   * region, whatever the list has.
   */
  updateModel(model: Model, changedRegions: Vec3[]): void {
    const changed = new Set(changedRegions.map((origin) => regionKey(0, origin)));
    const words = (array: number) => new Uint32Array(model.array(array).slice().buffer);
    const places = regionsOf({ grids: [{ upperStart: 0, upperCount: Infinity, kind: Kind.cases.indexOf('distance') }], roots: words(ROOTS), lowers: words(LOWERS) });
    // The leaves are too many to copy each time. This is the last call, as the next one may move them.
    const { buffer, byteOffset, byteLength } = model.array(LEAVES);
    // An empty array may start at any byte, which a view of words can't.
    const leaves = byteLength === 0 ? new Uint32Array() : new Uint32Array(buffer, byteOffset, byteLength / 4);
    // The lower node of a region that didn't change can still move, when others are added.
    const leaps: TextureRegion[] = [];
    const bricks: TextureRegion[] = [];
    for (const place of places) {
      const key = regionKey(0, place.origin);
      const last = this.regions.get(key);
      const isNew = !last || changed.has(key);
      const region = { ...place, sides: isNew ? sidesOf(leaves, place) : last.sides };
      this.regions.set(key, region);
      if (isNew) bricks.push(region);
      if (isNew || last.lower !== region.lower) leaps.push(region);
    }
    this.makeLeaps(leaps);
    this.makeBricks(bricks, false);
  }

  /** Writes the page of each region to the directory, and makes its leaps if it has one. */
  private makeLeaps(regions: TextureRegion[]): void {
    const jobs: number[] = [];
    for (const { grid, lower, page } of regions) {
      const texturePage = page === null ? 0 : this.directoryPages + page;
      this.device.queue.writeTexture({ texture: this.leaps, origin: atlasCoord(lower >> 12).map((v, axis) => v * 16 + ((lower >> (8 - axis * 4)) & 15)) }, Uint32Array.of(texturePage), {}, [1, 1, 1]);
      if (page !== null) jobs.push(...[0, 1].flatMap((half) => [lower, texturePage, grid, half]));
    }
    const [grids, lowers, leaves, values] = [GRIDS, LOWERS, LEAVES, VALUES].map((i) => this.buffers[i]);
    this.run('makeLeaps', jobs, 4, { [GRIDS]: grids, [LOWERS]: lowers, [LEAVES]: leaves, [VALUES]: values, 10: this.leaps.createView() });
  }

  /**
   * Makes the bricks of these regions, and those that touch them in the regions before along x,
   * y and z, also diagonally. The last samples of a region are the first voxels of the next. A
   * leaf without a surface or fog needs no brick, as no leap leads to it.
   */
  private makeBricks(changed: TextureRegion[], isFog: boolean): void {
    // For each region, the bits that `sides` of a leaf needs, one of these or another.
    const regions = new Map<TextureRegion, number[]>();
    for (const { grid, origin, page } of changed) {
      if (page === null) continue;
      for (let n = 0; n < 8; n++) {
        const key = regionKey(grid, [origin[0] - (n >> 2) * 128, origin[1] - ((n >> 1) & 1) * 128, origin[2] - (n & 1) * 128]);
        const region = this.regions.get(key);
        if (region && region.page !== null) regions.set(region, [...(regions.get(region) ?? []), NEEDS_BRICK | n]);
      }
    }
    // A copy is a run of bricks in one row of the texture. A job makes the samples of 4 leaves,
    // and all of them are copied: many small copies take longer than a few more bricks.
    let jobs: number[] = [];
    let copies: { row: number; brick: number; count: number }[] = [];
    let rows = 0;
    const maxRows = this.samples.size / BRICK_ROW_BYTES;
    const flush = () => {
      const bindings = { ...this.buffers, 11: this.samples };
      this.run(isFog ? 'makeFogBricks' : 'makeBricks', jobs, isFog ? 8 : 4, isFog ? { ...bindings, 10: this.leaps.createView() } : bindings, (encoder) => {
        for (const { row, brick, count } of copies) {
          const coord = atlasCoord(brick);
          encoder.copyBufferToTexture({ buffer: this.samples, offset: row * BRICK_ROW_BYTES + coord[0] * 9, bytesPerRow: BYTES_PER_ROW, rowsPerImage: 9 }, { texture: this.bricks, origin: coord.map((v) => v * 9) }, [count * 9, 9, 9]);
        }
      });
      jobs = [];
      copies = [];
      rows = 0;
    };
    for (const [{ grid, page, leafStart, leafCount, sides }, needs] of regions) {
      const isNeeded = Array.from({ length: NEEDS_BRICK * 2 }, (_, side) => needs.some((bits) => (side & bits) === bits));
      let textureRow = -1;
      for (let group = leafStart - (leafStart % 4); group < leafStart + leafCount; group += 4) {
        const first = Math.max(group, leafStart);
        const end = Math.min(group + 4, leafStart + leafCount);
        let brick = first;
        while (brick < end && !isNeeded[sides[brick - leafStart]]) brick++;
        if (brick === end) continue;
        if (textureRow !== Math.floor(group / SIDE)) {
          if (rows === maxRows) flush();
          textureRow = Math.floor(group / SIDE);
          rows++;
        }
        jobs.push(group, rows - 1, (group % SIDE) / 4, grid);
        // Fog also needs a bit for each of the 4 leaves that is in this region, and the page of their leaps.
        if (isFog) jobs.push((15 >> (4 - end + first)) << (first - group), this.directoryPages + page!, 0, 0);
        const last = copies.at(-1);
        if (last && last.row === rows - 1 && last.brick + last.count === first) last.count += end - first;
        else copies.push({ row: rows - 1, brick: first, count: end - first });
      }
    }
    flush();
  }

  /** Frees the textures. The buffers stay. */
  destroy(): void {
    this.leaps.destroy();
    this.bricks.destroy();
    this.samples.destroy();
  }

  /** Runs an entry point of wgsl/textures.wgsl, with a workgroup for each job. A job has this many words. */
  private run(name: 'makeLeaps' | 'makeBricks' | 'makeFogBricks', jobs: number[], words: number, bindings: Bindings, then?: (encoder: GPUCommandEncoder) => void): void {
    if (jobs.length === 0) return;
    const list = uploadBuffer(this.device, Uint32Array.from(jobs), 'picovdb texture jobs');
    const encoder = this.device.createCommandEncoder({ label: `picovdb ${name}` });
    const pass = encoder.beginComputePass({ label: `picovdb ${name}` });
    this.kernels.dispatch(pass, name, jobs.length / words, { ...bindings, 9: list });
    pass.end();
    then?.(encoder);
    this.device.queue.submit([encoder.finish()]);
    list.destroy();
  }
}

/** Where a page or a brick is in its texture, counted in pages or bricks. The same as picovdbAtlasCoord. */
const atlasCoord = (index: number) => [index % SIDE, Math.floor(index / SIDE) % SIDE, Math.floor(index / (SIDE * SIDE))];

const regionKey = (grid: number, origin: ArrayLike<number>) => `${grid} ${origin[0]} ${origin[1]} ${origin[2]}`;

/**
 * The `sides` of a region, from the array with its leaves.
 * @internal
 */
export function sidesOf(leaves: Uint32Array, { leafStart, leafCount, isFog }: { leafStart: number; leafCount: number; isFog: boolean }): Uint8Array {
  const sides = new Uint8Array(leafCount);
  for (let i = 0; i < leafCount; i++) {
    const at = (leafStart + i) * LEAF_U32;
    for (let word = at + 4; word < at + LEAF_U32; word += 3) {
      if (!isFog && (leaves[word] & leaves[word + 1]) === 0) continue;
      const slot = leaves[at + 3];
      sides[i] = NEEDS_BRICK | (slot >> 8 === 15 ? 4 : 0) | (((slot >> 4) & 15) === 15 ? 2 : 0) | ((slot & 15) === 15 ? 1 : 0);
      break;
    }
  }
  return sides;
}

/**
 * All regions in some arrays, without their `sides`. Each gets the page with the index of its
 * lower node.
 * @internal
 */
export function regionsOf({ grids, roots, lowers }: { grids: { upperStart: number; upperCount: number; kind: number }[]; roots: Uint32Array; lowers: Uint32Array }): Omit<TextureRegion, 'sides'>[] {
  return Array.from({ length: lowers.length / LOWER_U32 }, (_, lower) => lower).flatMap((lower) => {
    const node = lowers.subarray(lower * LOWER_U32, (lower + 1) * LOWER_U32);
    const [leafStart, upper, , slot] = node;
    // A Model has room for more nodes, which is all zeros. Only the first node can have upper 0 and slot 0.
    if (lower > 0 && upper === 0 && slot === 0) return [];
    const grid = grids.findIndex((g) => upper - g.upperStart < g.upperCount && upper >= g.upperStart);
    const root = rootOrigin(roots[upper * 2], roots[upper * 2 + 1]);
    const origin = [root[0] + (slot >> 10) * 128, root[1] + ((slot >> 5) & 31) * 128, root[2] + (slot & 31) * 128];
    const leafCount = (node[LOWER_U32 - 1] >>> 16) + popcount(node[LOWER_U32 - 2] & node[LOWER_U32 - 3]);
    return { grid, isFog: Kind.cases[grids[grid].kind] === 'density', origin, lower, leafStart, leafCount, page: leafStart === NONE ? null : lower };
  });
}
