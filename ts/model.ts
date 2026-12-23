// A csg.js style modelling API over the GPU grid ops.
//
// A Space is a device plus a narrow band half width. A Solid is an
// immutable GPU resident SDF grid that you own. Destroy it, or declare it
// with `using`. Operations on a Solid return an Op: a recipe that runs
// when awaited and resolves to a new Solid. A chain of ops frees its own
// intermediates, so only the solids you keep need destroying. All
// coordinates are voxels.
//
//   import { Space, box, color, cylinder, sphere } from '@emcfarlane/picovdb/model';
//
//   // const device = await adapter.requestDevice({ requiredLimits: gridLimits(adapter) });
//   const space = new Space(device, { halfWidth: 3 });
//
//   // Shapes are values. As operands they stamp straight into the solid.
//   // space.solid makes a solid from one.
//   using bolt = await space.solid(sphere([0, 0, 0], 20))
//     .union(cylinder([0, -30, 0], [0, 30, 0], 6))
//     .subtract(box([0, 0, 0], [30, 4, 4]));
//
//   // Edit a file: grow the bunny by two voxels, hollow it, and move it.
//   using bunny = space.fromPvdb(await fetchPicoVDB('bunny.pvdb'));
//   using shell = await bunny.offset(2).subtract(bunny).translate([0, 0, -10]);
//
//   // Paint the surface. Each voxel keeps its color through later edits, and
//   // what an edit adds or cuts has the paint of the solid that did it.
//   using red = await bolt.paint(color([0.8, 0.1, 0.1]));
//
//   // Outputs: file bytes, or the picovdb tree left on the GPU for a renderer.
//   await Bun.write('shell.pvdb', await shell.toPvdb());
//   const tree = await shell.toTree(); // grid, roots, uppers, lowers, leaves, values
//
// Solids carry their own key origin, so position is unbounded. The extent
// of one solid, or of the two operands of a boolean, is limited to 1024
// leaves (8192 voxels) per axis.

import { Scratch, checkGridLimits, gridLimits, readBackU32 } from './gpu/device.ts';
import { Emitter, destroyTree, type EmitResult } from './gpu/emit.ts';
import { Loader } from './gpu/load.ts';
import { Merger, type CsgOp } from './gpu/merge.ts';
import { Painter, color, triplanar, type Paint } from './gpu/paint.ts';
import { Binner } from './gpu/mesh_to_grid.ts';
import { copyOpGrid, destroyOpGrid, emptyOpGrid, type OpGrid } from './gpu/opgrid.ts';
import { Sorter } from './gpu/radix_sort.ts';
import { Rasterizer } from './gpu/rasterize.ts';
import { Remapper } from './gpu/remap.ts';
import { Signer } from './gpu/sign.ts';
import { Stamper, box, capsule, cylinder, sphere, type Shape, type Vec3 } from './gpu/stamp.ts';
import { LEAF_U32, LOWER_U32, NONE, UPPER_U32, encodePicoVDB, type PicoVDBFile } from './picovdb.ts';

export type { Paint, Shape, Vec3, OpGrid };

// Shapes are plain values: a WGSL distance function by name, its
// arguments, and its bounds. They stamp straight into a solid as
// operands, or become a solid with space.solid(shape). These make the
// built-in shapes; SpaceOptions.shapes adds your own functions.
export { box, capsule, cylinder, sphere };

// Paints work the same way: these make the built-in ones, and
// SpaceOptions.paints adds your own functions.
export { color, triplanar };

// The limits to request for a device that a Space can use.
export { gridLimits };

/** The picovdb arrays of a solid, on the GPU. */
export type PicoVDBTree = EmitResult;

/** Inclusive leaf coordinates that contain the solid, or null for an empty solid. They may be loose: a carve keeps the bounds it started with. */
export type Bounds = { min: Vec3; max: Vec3 } | null;

/** A boolean operand: a solid, a pending op, or a shape, which stamps directly. */
export type Operand = Solid | Op | Shape;

export interface SpaceOptions {
  /** Narrow band half width in voxels. */
  halfWidth?: number;
  /**
   * WGSL functions of the form `fn name(p: vec3f) -> f32` to use as
   * shapes by name. p is in absolute voxels, `args` is the shape's
   * arguments as an `array<vec4f, 8>`, and the result is the signed
   * distance in voxels.
   */
  shapes?: string;
  /**
   * WGSL functions of the form `fn name(p: vec3f, n: vec3f) -> vec4f` to
   * use as paints by name. See Paint. They can call
   * `picovdbTriplanar(p, n, size)`, which projects the paint's image, and
   * `picovdbLinearFromSrgb(color)`.
   */
  paints?: string;
}

const KEY_RANGE = 1024;

function unionBounds(a: Bounds, b: Bounds): Bounds {
  if (!a) return b;
  if (!b) return a;
  return {
    min: a.min.map((v, i) => Math.min(v, b.min[i])) as Vec3,
    max: a.max.map((v, i) => Math.max(v, b.max[i])) as Vec3,
  };
}

function growBounds(b: Bounds, lo: Vec3, hi: Vec3): Bounds {
  if (!b) return b;
  return { min: b.min.map((v, i) => v + lo[i]) as Vec3, max: b.max.map((v, i) => v + hi[i]) as Vec3 };
}

/** Leaf bounds a shape's band can touch. */
function shapeLeafBounds(shape: Shape, halfWidth: number): Bounds {
  if (!shape.bounds) throw new Error(`shape ${shape.fn} needs bounds to add material`);
  const { min, max } = shape.bounds;
  return {
    min: min.map((v) => Math.floor((v - halfWidth) / 8)) as Vec3,
    max: max.map((v) => Math.floor((v + halfWidth) / 8)) as Vec3,
  };
}

/** The key origin that fits bounds, or throws when the extent is too large. */
function originFor(bounds: Bounds): Vec3 {
  if (!bounds) return [0, 0, 0];
  for (let a = 0; a < 3; a++) {
    const extent = bounds.max[a] - bounds.min[a] + 1;
    if (extent > KEY_RANGE) {
      throw new Error(`solid extent of ${extent} leaves on axis ${a} exceeds the ${KEY_RANGE} leaf key range`);
    }
  }
  return [...bounds.min] as Vec3;
}

export class Space {
  readonly device: GPUDevice;
  readonly halfWidth: number;
  readonly emitter: Emitter;
  readonly merger: Merger;
  readonly stamper: Stamper;
  readonly remapper: Remapper;
  readonly loader: Loader;
  readonly painter: Painter;
  private readonly binner: Binner;
  private readonly rasterizer: Rasterizer;
  private readonly signer: Signer;

  /** Throws when the device lacks the limits the kernels need. See gridLimits. */
  constructor(device: GPUDevice, opts: SpaceOptions = {}) {
    checkGridLimits(device);
    this.device = device;
    this.halfWidth = opts.halfWidth ?? 3;
    if (!(this.halfWidth > 0 && Number.isFinite(this.halfWidth))) throw new Error(`half width ${this.halfWidth} is not positive`);
    const sorter = new Sorter(device);
    this.binner = new Binner(device, sorter);
    this.rasterizer = new Rasterizer(device);
    this.signer = new Signer(device, sorter);
    this.emitter = new Emitter(device, sorter);
    this.merger = new Merger(device, sorter);
    this.stamper = new Stamper(device, sorter, opts.shapes);
    this.remapper = new Remapper(device, sorter, this.binner, this.rasterizer);
    this.loader = new Loader(device);
    this.painter = new Painter(device, sorter, opts.paints);
  }

  /** A solid with no leaves. */
  empty(): Solid {
    return new Solid(this, emptyOpGrid(this.device), null);
  }

  /** A solid of one shape. */
  solid(shape: Shape): Op {
    return new Op(this, async () => {
      const empty = this.empty();
      try {
        return await stamp(empty, shape, 'add');
      } finally {
        empty.destroy();
      }
    });
  }

  /** One distance grid of a file from fetchPicoVDB or decodePicoVDB. Values rescale to this half width. */
  fromPvdb(file: PicoVDBFile, grid = 0): Solid {
    const loaded = this.loader.load(file, { halfWidth: this.halfWidth, grid });
    return new Solid(this, loaded, { min: loaded.leafMin, max: loaded.leafMax });
  }

  /** A closed triangle mesh in world units, voxelized at voxelSize world units per voxel. */
  fromMesh(points: Float32Array<ArrayBuffer>, triangles: Uint32Array<ArrayBuffer>, voxelSize: number): Op {
    return new Op(this, async () => {
      using scratch = new Scratch(this.device);
      const opts = { voxelSize, halfWidth: this.halfWidth };
      const bin = await this.binner.bin(scratch, points, triangles, opts);
      const dist2 = this.rasterizer.rasterize(scratch, bin, opts);
      const sign = await this.signer.sign(scratch, bin);
      const grid = await this.emitter.classifyOnly(bin, dist2, sign, opts);
      return new Solid(this, grid, { min: grid.leafMin, max: grid.leafMax });
    });
  }
}

export class Solid {
  readonly space: Space;
  readonly grid: OpGrid;
  readonly bounds: Bounds;

  constructor(space: Space, grid: OpGrid, bounds: Bounds) {
    this.space = space;
    this.grid = grid;
    this.bounds = grid.leafCount === 0 ? null : bounds;
  }

  get leafCount(): number {
    return this.grid.leafCount;
  }

  get activeVoxels(): number {
    return this.grid.activeVoxels;
  }

  union(other: Operand): Op {
    return new Op(this.space, () => combine(this, other, 'union'));
  }

  subtract(other: Operand): Op {
    return new Op(this.space, () => combine(this, other, 'subtract'));
  }

  intersect(other: Operand): Op {
    return new Op(this.space, () => combine(this, other, 'intersect'));
  }

  /**
   * Offsets the surface by amount voxels. Positive grows. The new band is
   * redistanced from the old surface, exact to marching cubes precision.
   * Amounts beyond half width - 1 run in several steps.
   */
  offset(amount: number): Op {
    return new Op(this.space, () => offset(this, amount));
  }

  /**
   * Paints the surface, over the colors it has. Edits keep the colors.
   * A shape that adds or cuts leaves its part bare. For a painted cut,
   * paint it as a solid first: `space.solid(shape).paint(...)`.
   */
  paint(paint: Paint): Op {
    return new Op(this.space, () => paintSolid(this, paint));
  }

  /** Translates by whole voxels. */
  translate(shift: Vec3): Op {
    return new Op(this.space, () => translate(this, shift));
  }

  /** The picovdb tree on the GPU, for a renderer. The caller destroys its buffers. */
  toTree(): Promise<PicoVDBTree> {
    return this.space.emitter.reEmit(this.grid, { halfWidth: this.space.halfWidth });
  }

  /** The solid as the bytes of a .pvdb file with one grid. */
  async toPvdb(name = ''): Promise<Uint8Array<ArrayBuffer>> {
    const tree = await this.toTree();
    try {
      return await encodePicoVDB(await readTree(this.space.device, tree, name));
    } finally {
      destroyTree(tree);
    }
  }

  /** Releases the GPU buffers. The solid is unusable afterwards. */
  destroy(): void {
    destroyOpGrid(this.grid);
  }

  [Symbol.dispose](): void {
    this.destroy();
  }
}

/**
 * A pending operation. Awaiting it runs the chain and resolves to a new
 * Solid that the caller owns. Intermediates and Op operands are destroyed
 * along the way. Each await runs the recipe again.
 */
export class Op implements PromiseLike<Solid> {
  readonly space: Space;
  private readonly run: () => Promise<Solid>;

  constructor(space: Space, run: () => Promise<Solid>) {
    this.space = space;
    this.run = run;
  }

  union(other: Operand): Op {
    return this.then_((s) => combine(s, other, 'union'));
  }

  subtract(other: Operand): Op {
    return this.then_((s) => combine(s, other, 'subtract'));
  }

  intersect(other: Operand): Op {
    return this.then_((s) => combine(s, other, 'intersect'));
  }

  offset(amount: number): Op {
    return this.then_((s) => offset(s, amount));
  }

  translate(shift: Vec3): Op {
    return this.then_((s) => translate(s, shift));
  }

  paint(paint: Paint): Op {
    return this.then_((s) => paintSolid(s, paint));
  }

  then<R1 = Solid, R2 = never>(
    onfulfilled?: ((value: Solid) => R1 | PromiseLike<R1>) | null,
    onrejected?: ((reason: unknown) => R2 | PromiseLike<R2>) | null,
  ): Promise<R1 | R2> {
    return this.run().then(onfulfilled, onrejected);
  }

  /** The next step, which owns and frees this step's result. */
  private then_(step: (s: Solid) => Promise<Solid>): Op {
    return new Op(this.space, async () => {
      const s = await this.run();
      try {
        return await step(s);
      } finally {
        s.destroy();
      }
    });
  }
}

// The immediate operations. Each returns a new Solid and leaves its inputs as they are.

async function combine(self: Solid, other: Operand, op: CsgOp): Promise<Solid> {
  const { space } = self;
  if (!(other instanceof Solid)) {
    // Shapes stamp in place, but an intersection needs the shape as a solid.
    if (!(other instanceof Op) && op !== 'intersect') return stamp(self, other, op === 'union' ? 'add' : 'carve');
    using operand = await (other instanceof Op ? other : space.solid(other));
    return await combine(self, operand, op);
  }
  if (other.space !== space) throw new Error('solids belong to different spaces');
  if (self.leafCount === 0 || other.leafCount === 0) {
    // An empty solid is all outside: union and subtract keep this,
    // intersect empties it. Subtracting from empty stays empty.
    if (op === 'intersect') return space.empty();
    return copy(self.leafCount === 0 && op === 'union' ? other : self);
  }
  using scratch = new Scratch(space.device);
  const bounds = unionBounds(self.bounds, other.bounds);
  const out = await space.merger.mergeCsg(rebased(scratch, self, bounds), rebased(scratch, other, bounds), { halfWidth: space.halfWidth, op });
  return new Solid(space, out, bounds);
}

async function stamp(self: Solid, shape: Shape, mode: 'add' | 'carve'): Promise<Solid> {
  const { space } = self;
  using scratch = new Scratch(space.device);
  // Carving cannot extend the solid, so a carve keeps its bounds.
  const bounds = mode === 'carve' ? self.bounds : unionBounds(self.bounds, shapeLeafBounds(shape, space.halfWidth));
  const out = await space.stamper.stamp(rebased(scratch, self, bounds), { shape, mode, halfWidth: space.halfWidth });
  return new Solid(space, out, bounds);
}

async function offset(self: Solid, amount: number): Promise<Solid> {
  const { space } = self;
  if (!Number.isFinite(amount)) throw new Error(`offset amount ${amount} is not finite`);
  if (amount === 0 || self.leafCount === 0) return copy(self);
  using scratch = new Scratch(space.device);
  const m = Remapper.leafMargin(amount, space.halfWidth);
  const bounds = growBounds(self.bounds, [-m, -m, -m], [m, m, m]);
  const out = await space.remapper.offset(rebased(scratch, self, bounds), amount, space.halfWidth);
  return new Solid(space, out, bounds);
}

async function translate(self: Solid, shift: Vec3): Promise<Solid> {
  const { space } = self;
  if (shift.some((s) => !Number.isInteger(s))) throw new Error('translate takes whole voxels');
  // Leaf multiples move the key origin; the remainder remaps voxels.
  const q = shift.map((s) => Math.floor(s / 8)) as Vec3;
  const r = shift.map((s, a) => s - 8 * q[a]) as Vec3;
  const moved = new Solid(space, { ...self.grid, leafMin: self.grid.leafMin.map((v, a) => v + q[a]) as Vec3 }, growBounds(self.bounds, q, q));
  if (moved.leafCount === 0 || r.every((v) => v === 0)) return copy(moved);
  using scratch = new Scratch(space.device);
  const bounds = growBounds(moved.bounds, [0, 0, 0], r.map((v) => (v > 0 ? 1 : 0)) as Vec3);
  const out = await space.remapper.translate(rebased(scratch, moved, bounds), r, space.halfWidth);
  return new Solid(space, out, bounds);
}

async function paintSolid(self: Solid, paint: Paint): Promise<Solid> {
  if (self.leafCount === 0) return copy(self);
  const { space } = self;
  return new Solid(space, await space.painter.paint(self.grid, paint, space.halfWidth), self.bounds);
}

/** The solid's grid keyed from an origin that fits bounds. It shares the solid's leaves and values, and scratch owns any new keys. */
function rebased(scratch: Scratch, self: Solid, bounds: Bounds): OpGrid {
  const origin = originFor(bounds);
  return { ...self.space.remapper.rebase(scratch, self.grid, origin), leafMax: self.bounds?.max ?? origin };
}

function copy(self: Solid): Solid {
  return new Solid(self.space, copyOpGrid(self.space.device, self.grid), self.bounds);
}

/** A tree as a file in memory. */
export async function readTree(device: GPUDevice, tree: PicoVDBTree, name: string): Promise<PicoVDBFile> {
  const [roots, uppers, lowers, leaves, values] = await Promise.all([
    readBackU32(device, tree.roots, tree.upperCount * 2),
    readBackU32(device, tree.uppers, tree.upperCount * UPPER_U32),
    readBackU32(device, tree.lowers, tree.lowerCount * LOWER_U32),
    readBackU32(device, tree.leaves, tree.leafCount * LEAF_U32),
    readBackU32(device, tree.values, 2 + tree.activeVoxels + (tree.grid.colors === NONE ? 0 : tree.surfaceVoxels)),
  ]);
  return { names: [name], grids: [tree.grid], roots, uppers, lowers, leaves, values: new Uint8Array(values.buffer) };
}
