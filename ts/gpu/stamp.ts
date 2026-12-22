// Host side of wgsl/stamp.wgsl: stamps shapes into op layer grids,
// adding or carving material. A shape is a WGSL distance function, from
// the built-in library or the caller's.

import stampWgsl from '../../wgsl/stamp.wgsl' with { type: 'text' };
import { Scratch } from './device.ts';
import { Kernels, submitCopies, submitPass } from './kernels.ts';
import { colorStart, colorsWgsl, emptyOpGrid, preludeWgsl, readerWgsl, writeOpGrid, type OpGrid } from './opgrid.ts';
import { MAX_SORT_KEYS, Sorter } from './radix_sort.ts';

export type Vec3 = [number, number, number];

/**
 * A shape: a WGSL signed distance function by name. The function has the
 * form `fn name(p: vec3f) -> f32`, takes absolute voxel coordinates, and
 * returns the signed distance in voxels. Its arguments arrive in the uniform
 * `args`, an `array<vec4f, 8>`.
 */
export interface Shape {
  fn: string;
  /** Up to 32 numbers, four per slot: args[0..3] is args[0] in WGSL, and so on. */
  args?: number[];
  /** Voxel bounds of the zero level set. Needed to add; a carve clips to the grid. */
  bounds?: { min: Vec3; max: Vec3 };
}

/** The built-in shapes. Their helpers below fill args to match. */
export const shapesWgsl = /* wgsl */ `
fn picovdb_sphere(p: vec3<f32>) -> f32 {
    return length(p - args[0].xyz) - args[0].w;
}

fn picovdb_box(p: vec3<f32>) -> f32 {
    let q = abs(p - args[0].xyz) - args[1].xyz;
    return length(max(q, vec3<f32>(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0) - args[1].w;
}

fn picovdb_capsule(p: vec3<f32>) -> f32 {
    let ba = args[1].xyz - args[0].xyz;
    let pa = p - args[0].xyz;
    let baba = dot(ba, ba);
    let h = select(0.0, clamp(dot(pa, ba) / baba, 0.0, 1.0), baba > 0.0);
    return length(pa - (ba * h)) - args[0].w;
}

fn picovdb_cylinder(p: vec3<f32>) -> f32 {
    let ba = args[1].xyz - args[0].xyz;
    let pa = p - args[0].xyz;
    let baba = dot(ba, ba);
    let paba = dot(pa, ba);
    let x = length((pa * baba) - (ba * paba)) - (args[0].w * baba);
    let y = abs(paba - (baba * 0.5)) - (baba * 0.5);
    let x2 = x * x;
    let y2 = y * y * baba;
    var d: f32;
    if (max(x, y) < 0.0) {
        d = -min(x2, y2);
    } else {
        d = select(0.0, x2, x > 0.0) + select(0.0, y2, y > 0.0);
    }
    return sign(d) * sqrt(abs(d)) / baba;
}
`;

function aabb(points: Vec3[], radius: number): { min: Vec3; max: Vec3 } {
  const min = [Infinity, Infinity, Infinity] as Vec3;
  const max = [-Infinity, -Infinity, -Infinity] as Vec3;
  for (const p of points) {
    for (let a = 0; a < 3; a++) {
      min[a] = Math.min(min[a], p[a] - radius);
      max[a] = Math.max(max[a], p[a] + radius);
    }
  }
  return { min, max };
}

export function sphere(center: Vec3, radius: number): Shape {
  return { fn: 'picovdb_sphere', args: [...center, radius], bounds: aabb([center], radius) };
}

/** Half extents per axis, edges rounded by radius. */
export function box(center: Vec3, half: Vec3, radius = 0): Shape {
  const corner = center.map((c, a) => c + half[a]) as Vec3;
  const opposite = center.map((c, a) => c - half[a]) as Vec3;
  return { fn: 'picovdb_box', args: [...center, 0, ...half, radius], bounds: aabb([corner, opposite], radius) };
}

/** A sphere swept from a to b. The two may coincide. */
export function capsule(a: Vec3, b: Vec3, radius: number): Shape {
  return { fn: 'picovdb_capsule', args: [...a, radius, ...b, 0], bounds: aabb([a, b], radius) };
}

/** A capped cylinder with its axis from a to b. */
export function cylinder(a: Vec3, b: Vec3, radius: number): Shape {
  if (a.every((v, i) => v === b[i])) throw new Error('a cylinder needs two distinct end points');
  return { fn: 'picovdb_cylinder', args: [...a, radius, ...b, 0], bounds: aabb([a, b], radius) };
}

/** Throws when fn can't be the name of a WGSL function. what says whose it is. */
export function checkFunctionName(what: string, fn: string): void {
  if (!/^[A-Za-z_][A-Za-z0-9_]*$/.test(fn)) throw new Error(`${what} function name ${JSON.stringify(fn)} is not an identifier`);
}

/** The arguments of a caller's WGSL function, as the uniform `args`. */
export function packArgs(scratch: Scratch, what: string, args: number[] = []): GPUBuffer {
  if (args.length > 32) throw new Error(`${what} has more than 32 arguments`);
  const packed = new Float32Array(32);
  packed.set(args);
  const buffer = scratch.uniform(packed.byteLength);
  scratch.device.queue.writeBuffer(buffer, 0, packed);
  return buffer;
}

export interface StampOptions {
  shape: Shape;
  mode: 'add' | 'carve';
  halfWidth: number;
}

export class Stamper {
  readonly device: GPUDevice;
  readonly sorter: Sorter;
  /** The shape library: the built-ins plus the caller's functions. */
  readonly shapes: string;
  private readonly kernels = new Map<string, Promise<Kernels>>();

  constructor(device: GPUDevice, sorter: Sorter = new Sorter(device), shapes = '') {
    this.device = device;
    this.sorter = sorter;
    this.shapes = shapesWgsl + shapes;
  }

  /** The kernels for one shape function, compiled on first use. */
  private kernelsFor(fn: string): Promise<Kernels> {
    let kernels = this.kernels.get(fn);
    if (!kernels) {
      checkFunctionName('shape', fn);
      const code = preludeWgsl + readerWgsl('old', 'params.old_count') + this.shapes + `fn sdf(p: vec3<f32>) -> f32 { return ${fn}(p); }\n` + stampWgsl + colorsWgsl;
      kernels = Kernels.compile(this.device, `shape ${fn}`, code);
      this.kernels.set(fn, kernels);
    }
    return kernels;
  }

  async stamp(grid: OpGrid, opts: StampOptions): Promise<OpGrid> {
    const { device } = this;
    const { shape, mode, halfWidth } = opts;
    const kernels = await this.kernelsFor(shape.fn);
    if (mode === 'carve' && grid.leafCount === 0) return emptyOpGrid(device);
    // The box of leaves the shape's band can touch. A carve only changes
    // existing material, so its box clips to the grid's leaves. An add
    // that reaches the key range throws, so nothing truncates silently.
    let lo = [0, 0, 0];
    let hi = grid.leafMax.map((v, a) => v - grid.leafMin[a]);
    if (shape.bounds) {
      lo = shape.bounds.min.map((c, a) => Math.floor((c - halfWidth) / 8) - grid.leafMin[a]);
      hi = shape.bounds.max.map((c, a) => Math.floor((c + halfWidth) / 8) - grid.leafMin[a]);
    }
    if (mode === 'carve') {
      lo = lo.map((v) => Math.max(v, 0));
      hi = hi.map((v, a) => Math.min(v, grid.leafMax[a] - grid.leafMin[a]));
    } else if (!shape.bounds) {
      throw new Error(`shape ${shape.fn} needs bounds to add material`);
    } else if (lo.some((v) => v < 0) || hi.some((v) => v > 1023)) {
      throw new Error('stamp reaches the leaf key space boundary');
    }
    const dims = lo.map((v, a) => Math.max(hi[a] - v + 1, 0));
    const boxCount = dims[0] * dims[1] * dims[2];
    // The old leaves, then the box.
    const concatCount = grid.leafCount + boxCount;
    if (concatCount > MAX_SORT_KEYS) {
      throw new Error(`shape ${shape.fn} tests a box of ${dims.join(' x ')} leaves, over the limit of ${MAX_SORT_KEYS} in all. Give it tighter bounds`);
    }

    using scratch = new Scratch(device);
    const params = scratch.uniform(64);
    device.queue.writeBuffer(params, 0, new Uint32Array([grid.leafCount, 0, mode === 'carve' ? 1 : 0]));
    device.queue.writeBuffer(params, 16, new Float32Array([...grid.leafMin.map((v) => v * 8), halfWidth]));
    device.queue.writeBuffer(params, 32, new Int32Array(lo));
    device.queue.writeBuffer(params, 48, new Int32Array(dims));
    device.queue.writeBuffer(params, 60, new Uint32Array([colorStart(grid)]));
    const args = packArgs(scratch, `shape ${shape.fn}`, shape.args);

    const concat = scratch.storage(concatCount * 4, 'stamp candidates');
    submitCopies(device, [[grid.leafKeys, concat, 0, grid.leafCount * 4]]);
    submitPass(device, (pass) => kernels.run(pass, 'generate_candidates', boxCount, { 0: params, 3: concat, 7: args }));
    const { keys, count } = await this.sorter.unique(concat, concatCount);
    scratch.own(keys);
    device.queue.writeBuffer(params, 4, new Uint32Array([count]));

    const bindings = { 0: params, 1: grid.leafKeys, 2: grid.leaves, 6: grid.data, 7: args };
    return await writeOpGrid(kernels, this.sorter.scanner, {
      candKeys: keys,
      candCount: count,
      halfWidth,
      leafMin: grid.leafMin,
      leafMax: grid.leafMax.map((v, a) => (mode === 'add' ? Math.max(v, hi[a] + grid.leafMin[a]) : v)) as Vec3,
      mark: { name: 'mark', bindings: { ...bindings, 5: keys } },
      apply: { name: 'apply', bindings },
      colors: grid.colorCount > 0 ? bindings : undefined,
    });
  }
}
