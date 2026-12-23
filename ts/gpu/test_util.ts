// Shared helpers for the tests.

import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { Editor, type Model, type Vec3 } from '../edit.ts';
import * as gpu from '../gen/gpu.ts';
import { LEAF_U32, LOWER_U32, NONE, UPPER_U32, VALUES_START, gridBytes, decodePicoVDB, gridLeaves, gridType, rootOrigin, type Format, type PicoVDBFile } from '../picovdb.ts';
import { readTree } from '../model.ts';
import { picovdbWgsl } from '../shaders.ts';
import { createU32Buffer, readBackU32 } from './device.ts';
import type { EmitResult } from './emit.ts';
import { Kernels, submitPass } from './kernels.ts';
import { emptyOpGrid, type OpGrid } from './opgrid.ts';

/** The sRGB value of an amount of light, as paint has it. */
export const srgb = (v: number): number => (v <= 0.0031308 ? v * 12.92 : 1.055 * v ** (1 / 2.4) - 0.055);

/** Whether `zig build wasm` has run. Tests make their models with the library. */
export const wasm = existsSync(new URL('../../zig-out/wasm/picovdb.wasm', import.meta.url));

/** A file with the full resolution of one grid of f32 values, which edits of an empty model make. */
export async function makeFile(edit: (model: Model) => unknown, name = ''): Promise<PicoVDBFile> {
  const editor = await Editor.load();
  using model = editor.create({ format: 'f32' });
  edit(model);
  return decodePicoVDB(editor.save({ [name]: model }, { maxLevels: 0 }));
}

/** The distance of a point from a surface. */
export type Field = (p: Vec3) => number;

export const ballField = (c: Vec3, r: number): Field => (p) => Math.hypot(p[0] - c[0], p[1] - c[1], p[2] - c[2]) - r;

export const boxField = (c: Vec3, half: Vec3, r = 0): Field => (p) => {
  const q = p.map((v, a) => Math.abs(v - c[a]) - half[a]);
  return Math.hypot(...q.map((v) => Math.max(v, 0))) + Math.min(Math.max(...q), 0) - r;
};

/** How far a point is along the way between two others and from the line through them, and the length of the way. */
function alongLine(p: Vec3, from: Vec3, to: Vec3): [number, number, number] {
  const way = to.map((v, a) => v - from[a]);
  const length = Math.hypot(...way);
  const along = way.reduce((sum, v, a) => sum + v * (p[a] - from[a]), 0) / length;
  return [along, Math.hypot(...p.map((v, a) => v - from[a] - (way[a] * along) / length)), length];
}

export const capsuleField = (from: Vec3, to: Vec3, r: number): Field => (p) => {
  const [along, away, length] = alongLine(p, from, to);
  return Math.hypot(Math.max(-along, along - length, 0), away) - r;
};

export const cylinderField = (from: Vec3, to: Vec3, r: number): Field => (p) => {
  const [along, away, length] = alongLine(p, from, to);
  const q = [Math.max(-along, along - length), away - r];
  return Math.hypot(...q.map((v) => Math.max(v, 0))) + Math.min(Math.max(...q), 0);
};

export type Box = { min: Vec3; max: Vec3 };
export const around = (c: Vec3, r: number): Box => ({ min: c.map((v) => Math.floor(v - r)) as Vec3, max: c.map((v) => Math.ceil(v + r)) as Vec3 });

/** The voxels of the full resolution of a model. */
export const readModel = async (editor: Editor, model: Model): Promise<Map<string, Voxel>> => voxelsOf(await decodePicoVDB(editor.save({ '': model }, { maxLevels: 0 })));

/** Checks every voxel of some boxes against a field, and that a model with half width 3 has none elsewhere. */
export async function checkField(editor: Editor, model: Model, field: Field, boxes: Box[], tolerance = 3e-4): Promise<Map<string, Voxel>> {
  const voxels = await readModel(editor, model);
  let found = 0;
  for (const { min, max } of boxes) {
    for (let x = min[0]; x <= max[0]; x++) {
      for (let y = min[1]; y <= max[1]; y++) {
        for (let z = min[2]; z <= max[2]; z++) {
          const voxel = voxels.get(`${x},${y},${z}`);
          const distance = field([x, y, z]);
          if (voxel) found++;
          const value = voxel ? voxel.value : Math.sign(distance) * 3;
          const off = Math.abs(value - Math.min(Math.max(distance, -3), 3));
          if (off > tolerance) throw new Error(`${value} instead of ${distance} at ${x}, ${y}, ${z}`);
        }
      }
    }
  }
  assert.equal(found, voxels.size, 'voxels elsewhere');
  return voxels;
}

/** Fast equality for large typed arrays. assert.deepEqual takes minutes at this size. */
export function assertU32ArrayEqual(got: Uint32Array, expected: Uint32Array, label: string): void {
  assert.equal(got.length, expected.length, `${label}: length`);
  for (let i = 0; i < got.length; i++) {
    if (got[i] !== expected[i]) {
      assert.fail(`${label}: first mismatch at [${i}]: got ${got[i]}, expected ${expected[i]}`);
    }
  }
}

/** Deterministic PRNG so failures reproduce. */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Compares an emitted tree with the first grid of an f32 file from the CPU
 * converter, without its coarser levels. Grids and nodes must be equal. Values
 * must have the same sign and be within tolerance. Returns the largest value
 * difference.
 */
export async function compareTreeToCpu(device: GPUDevice, tree: EmitResult, cpu: PicoVDBFile): Promise<number> {
  assert.deepEqual(tree.grid, { ...cpu.grids[0], coarser: 0xffffffff });
  const { leafCount, valueEnd } = gridLeaves(cpu, 0);
  assert.equal(tree.leafCount, leafCount, 'leaves');
  // Its nodes come before those of the levels.
  const compare = async (label: string, buffer: GPUBuffer, words: number, expected: Uint32Array) =>
    assertU32ArrayEqual(await readBackU32(device, buffer, words), expected.subarray(0, words), label);
  await compare('roots', tree.roots, tree.upperCount * 2, cpu.roots);
  await compare('uppers', tree.uppers, tree.upperCount * UPPER_U32, cpu.uppers);
  await compare('lowers', tree.lowers, tree.lowerCount * LOWER_U32, cpu.lowers);
  await compare('leaves', tree.leaves, tree.leafCount * LEAF_U32, cpu.leaves);

  assert.equal(2 + tree.activeVoxels, valueEnd, 'values');
  const gpuValues = new Float32Array((await readBackU32(device, tree.values, valueEnd)).buffer);
  const cpuValues = new Float32Array(cpu.values.buffer, 0, valueEnd);
  let maxAbs = 0;
  for (let i = 2; i < valueEnd; i++) {
    if ((gpuValues[i] < 0) !== (cpuValues[i] < 0)) throw new Error(`value sign mismatch at ${i}: ${gpuValues[i]} vs ${cpuValues[i]}`);
    maxAbs = Math.max(maxAbs, Math.abs(gpuValues[i] - cpuValues[i]));
  }
  if (maxAbs > 1e-3) throw new Error(`value divergence ${maxAbs}`);
  return maxAbs;
}

export type Voxel = { value: number; surface: boolean; color: number };

/** The place of each of count leaves from first, in leaves. */
export function leafCoords({ roots, lowers, leaves }: PicoVDBFile, first: number, count: number): Int32Array {
  const coords = new Int32Array(count * 3);
  for (let i = 0; i < count; i++) {
    const [, parent, , slot] = leaves.subarray((first + i) * LEAF_U32);
    const [, upper, , lowerSlot] = lowers.subarray(parent * LOWER_U32);
    const origin = rootOrigin(roots[upper * 2], roots[upper * 2 + 1]);
    for (let a = 0; a < 3; a++) {
      const inUpper = (lowerSlot >> (10 - 5 * a)) & 31;
      const inLower = (slot >> (8 - 4 * a)) & 15;
      coords[i * 3 + a] = (origin[a] >> 3) + inUpper * 16 + inLower;
    }
  }
  return coords;
}

/** The voxels of a file with one grid that have a value, by place. */
export function voxelsOf(file: PicoVDBFile): Map<string, Voxel> {
  const [grid] = file.grids;
  const { format } = gridType(grid);
  const { buffer, byteOffset, byteLength } = file.values;
  const values = format === 'f32' ? new Float32Array(buffer, byteOffset, byteLength >> 2) : new Uint16Array(buffer, byteOffset, byteLength >> 1);
  const colors = new Uint32Array(buffer, byteOffset, byteLength >> 2);
  const { leafCount } = gridLeaves(file, 0);
  const coords = leafCoords(file, 0, leafCount);
  const voxels = new Map<string, Voxel>();
  for (let i = 0; i < leafCount; i++) {
    let [surfaceIndex, , valueIndex] = file.leaves.subarray(i * LEAF_U32);
    for (let n = 0; n < 512; n++) {
      const word = i * LEAF_U32 + 4 + (n >> 5) * 3;
      if (((file.leaves[word + 1] >>> (n & 31)) & 1) === 0) continue;
      const surface = ((file.leaves[word] >>> (n & 31)) & 1) === 1;
      const place = [coords[i * 3] * 8 + (n >> 6), coords[i * 3 + 1] * 8 + ((n >> 3) & 7), coords[i * 3 + 2] * 8 + (n & 7)];
      voxels.set(place.join(), {
        value: grid.valueMin + grid.valueScale * values[valueIndex++],
        surface,
        color: surface && grid.colors !== NONE ? colors[grid.colors + surfaceIndex] : 0,
      });
      if (surface) surfaceIndex++;
    }
  }
  return voxels;
}

/**
 * Compares the voxels of an edit by the GPU kernels with those of the same edit
 * by the library, both f32 with half width 3. Returns how many have another
 * color: cells that the two don't agree on.
 */
export function compareEdits(expected: Map<string, Voxel>, actual: Map<string, Voxel>): number {
  // They may round to different sides of a limit: the end of the band, or zero
  // at a corner of a cell.
  const isNear = (voxel: Voxel | undefined, limit: number) => voxel !== undefined && Math.abs(Math.abs(voxel.value) - limit) < 1e-4;
  let recolored = 0;
  for (const place of new Set([...expected.keys(), ...actual.keys()])) {
    const [a, b] = [expected.get(place), actual.get(place)];
    if (!a || !b) {
      assert.ok(isNear(a ?? b, 3), `only one has a value at ${place}`);
      continue;
    }
    assert.ok(Math.abs(a.value - b.value) < 1e-4, `${b.value} instead of ${a.value} at ${place}`);
    if (a.surface !== b.surface) {
      const [x, y, z] = place.split(',').map(Number);
      assert.ok([0, 1, 2, 3, 4, 5, 6, 7].some((k) => isNear(expected.get([x + (k >> 2), y + ((k >> 1) & 1), z + (k & 1)].join()), 0)), `only one has surface at ${place}`);
    } else if (a.color !== b.color) {
      recolored++;
    }
  }
  return recolored;
}

/**
 * Compares a tree of the GPU mesh import with a file of the CPU import, both f32
 * with half width 3. The GPU measures all distances. The CPU does so up to a
 * voxel, and further out it can take a triangle that isn't the nearest one.
 * Returns the largest difference.
 */
export async function compareImports(device: GPUDevice, tree: EmitResult, cpu: PicoVDBFile): Promise<number> {
  const exact = voxelsOf(await readTree(device, tree, ''));
  const other = voxelsOf(cpu);
  for (const place of other.keys()) assert.ok(exact.has(place), `only the CPU has a value at ${place}`);
  let largest = 0;
  for (const [place, { value, surface }] of exact) {
    const own = other.get(place) ?? { value: Math.sign(value) * 3, surface: false };
    const further = Math.abs(own.value) - Math.abs(value);
    const allowed = Math.abs(value) <= 1 ? 1e-3 : 0.3;
    assert.ok((own.value < 0) === (value < 0) && own.surface === surface, `side or surface at ${place}: ${value}, ${own.value}`);
    assert.ok(further > -1e-3 && further < allowed, `value at ${place}: ${value}, ${own.value}`);
    largest = Math.max(largest, further);
  }
  return largest;
}

export const FORMATS = gpu.Format.cases;
const FORMAT_SIZE: Record<Format, number> = { u8: 1, u16: 2, f16: 2, f32: 4 };

/** Adds to the first words of every node: base, parent, value index. */
function shiftNodes(nodes: Uint32Array, words: number, by: [number, number, number]): Uint32Array<ArrayBuffer> {
  const copy = new Uint32Array(nodes);
  for (let i = 0; i < copy.length; i += words) by.forEach((n, k) => (copy[i + k] += n));
  return copy;
}

/** A file with one f32 grid of half width 3, with its values in another format. */
export function storedAs(file: PicoVDBFile, format: Format): PicoVDBFile {
  const { colors } = file.grids[0];
  const painted = colors !== NONE;
  const distances = new Float32Array(file.values.buffer).slice(2, painted ? colors : undefined);
  const max = { u8: 255, u16: 65535, f16: 1, f32: 1 }[format];
  const integer = max > 1;
  const first = VALUES_START / FORMAT_SIZE[format];
  const end = Math.ceil((VALUES_START + distances.length * FORMAT_SIZE[format]) / 4) * 4;
  const paint = file.values.subarray(painted ? colors * 4 : file.values.length);
  const values = new Uint8Array(Math.ceil((end + paint.length) / 16) * 16);
  values.set(paint, end);
  const stored = { u8: Uint8Array, u16: Uint16Array, f16: Float16Array, f32: Float32Array }[format];
  new stored(values.buffer).set(integer ? distances.map((v) => Math.round(((v + 3) / 6) * max)) : distances, first);
  const range = integer ? { valueMin: -3, valueScale: Math.fround(6 / max) } : { valueMin: 0, valueScale: 1 };
  return {
    names: file.names,
    grids: [{ ...file.grids[0], ...range, format: FORMATS.indexOf(format), colors: painted ? end / 4 : NONE }],
    roots: file.roots,
    uppers: shiftNodes(file.uppers, UPPER_U32, [0, 0, first - 2]),
    lowers: shiftNodes(file.lowers, LOWER_U32, [0, 0, first - 2]),
    leaves: shiftNodes(file.leaves, LEAF_U32, [0, 0, first - 2]),
    values,
  };
}

/** Two files with one grid each as one file. */
export function joinFiles(a: PicoVDBFile, b: PicoVDBFile): PicoVDBFile {
  const join = <T extends Uint32Array<ArrayBuffer> | Uint8Array<ArrayBuffer>>(out: T, x: ArrayLike<number>, y: ArrayLike<number>): T => {
    out.set(x);
    out.set(y, x.length);
    return out;
  };
  const joinU32 = (x: Uint32Array, y: Uint32Array): Uint32Array<ArrayBuffer> => join(new Uint32Array(x.length + y.length), x, y);
  // The second file's values follow the first's, without the bytes that no value uses.
  const bytes = a.values.length - VALUES_START;
  const values = bytes / FORMAT_SIZE[FORMATS[b.grids[0].format]];
  const { colors } = b.grids[0];
  const upper = a.uppers.length / UPPER_U32;
  const lower = a.lowers.length / LOWER_U32;
  const leaf = a.leaves.length / LEAF_U32;
  return {
    names: [...a.names, ...b.names],
    grids: [...a.grids, { ...b.grids[0], upperStart: upper, colors: colors === NONE ? NONE : colors + bytes / 4 }],
    roots: joinU32(a.roots, b.roots),
    uppers: joinU32(a.uppers, shiftNodes(b.uppers, UPPER_U32, [lower, 0, values])),
    lowers: joinU32(a.lowers, shiftNodes(b.lowers, LOWER_U32, [leaf, upper, values])),
    leaves: joinU32(a.leaves, shiftNodes(b.leaves, LEAF_U32, [0, lower, values])),
    values: join(new Uint8Array(a.values.length + b.values.length - VALUES_START), a.values, b.values.subarray(VALUES_START)),
  };
}

/** Files with one grid each as the levels of one grid, the full resolution first. */
export function joinLevels(files: PicoVDBFile[]): PicoVDBFile {
  const file = files.reduce(joinFiles);
  file.names.length = 1;
  for (let i = 1; i < file.grids.length; i++) file.grids[i - 1].coarser = i;
  return file;
}

/**
 * The distances of a file with half width 3 read as fog: 1 inside, 0 outside,
 * and 0.5 at the surface. Only the records of the grids change.
 */
export function asFog(file: PicoVDBFile): PicoVDBFile {
  const kind = gpu.Kind.cases.indexOf('density');
  const grids = file.grids.map((grid) => ({ ...grid, kind, valueMin: Math.fround(0.5 - grid.valueMin / 6), valueScale: Math.fround(-grid.valueScale / 6), outside: 0, inside: 1 }));
  return { ...file, grids };
}

export function emptyGrid(device: GPUDevice): OpGrid {
  return emptyOpGrid(device, [0, 0, 0], [1023, 1023, 1023]);
}

export interface GridView {
  keys: Uint32Array;
  leaves: Uint32Array;
  data: Float32Array;
  /** Value of voxel n of leaf i, mirroring the WGSL reader. */
  value(i: number, n: number): number;
  band(i: number, n: number): boolean;
}

/** Reads an op layer grid back with a voxel accessor. */
export async function readGrid(device: GPUDevice, grid: OpGrid, halfWidth: number): Promise<GridView> {
  const keys = await readBackU32(device, grid.leafKeys, grid.leafCount);
  const leaves = await readBackU32(device, grid.leaves, grid.leafCount * LEAF_U32);
  const data = new Float32Array((await readBackU32(device, grid.data, 2 + grid.activeVoxels)).buffer);
  const popcount = (v: number) => {
    v = v - ((v >>> 1) & 0x55555555);
    v = (v & 0x33333333) + ((v >>> 2) & 0x33333333);
    return (((v + (v >>> 4)) & 0x0f0f0f0f) * 0x01010101) >>> 24;
  };
  const band = (i: number, n: number) => ((leaves[i * LEAF_U32 + 5 + (n >> 5) * 3] >>> (n & 31)) & 1) === 1;
  const value = (i: number, n: number) => {
    const e = i * LEAF_U32 + 4 + (n >> 5) * 3;
    const bit = n & 31;
    if (band(i, n)) {
      const below = bit === 0 ? 0 : (leaves[e + 1] & ((1 << bit) - 1)) >>> 0;
      return data[leaves[i * LEAF_U32 + 2] + (leaves[e + 2] & 0xffff) + popcount(below)];
    }
    return ((leaves[e] >>> bit) & 1) === 1 ? -halfWidth : halfWidth;
  };
  return { keys, leaves, data, value, band };
}

/** Dense view of a grid: a 512 value slab and 16 band mask words per leaf. */
export async function unpackGrid(device: GPUDevice, grid: OpGrid, halfWidth: number): Promise<{ keys: Uint32Array; masks: Uint32Array; values: Float32Array }> {
  const view = await readGrid(device, grid, halfWidth);
  const values = new Float32Array(grid.leafCount * 512);
  const masks = new Uint32Array(grid.leafCount * 16);
  for (let i = 0; i < grid.leafCount; i++) {
    for (let n = 0; n < 512; n++) {
      values[i * 512 + n] = view.value(i, n);
      if (view.band(i, n)) masks[i * 16 + (n >> 5)] |= 1 << (n & 31);
    }
  }
  return { keys: view.keys, masks, values };
}

/** Uploads a dense grid of sorted keys and 512 value slabs as an op layer grid, dropping leaves without band voxels. */
export function packGrid(device: GPUDevice, keys: Uint32Array, values: Float32Array, halfWidth: number): OpGrid {
  const outKeys: number[] = [];
  const leaves: number[] = [];
  const data: number[] = [halfWidth, -halfWidth];
  for (let i = 0; i < keys.length; i++) {
    const record = [0, 0, data.length, 0];
    const slab: number[] = [];
    for (let w = 0; w < 16; w++) {
      let band = 0;
      let inside = 0;
      for (let b = 0; b < 32; b++) {
        const v = values[i * 512 + w * 32 + b];
        if (Math.abs(v) < halfWidth) {
          band |= 1 << b;
          slab.push(v);
        }
        if (v < 0) inside |= 1 << b;
      }
      record.push((inside & ~band) >>> 0, band >>> 0, 0);
    }
    if (slab.length === 0) continue;
    // Recompute the per word prefixes from the band words.
    let prefix = 0;
    for (let w = 0; w < 16; w++) {
      record[4 + w * 3 + 2] = prefix;
      let m = record[4 + w * 3 + 1];
      let c = 0;
      while (m) { m &= m - 1; c++; }
      prefix += c;
    }
    outKeys.push(keys[i]);
    leaves.push(...record);
    data.push(...slab);
  }
  const f32 = new Float32Array(data);
  return {
    leafKeys: createU32Buffer(device, new Uint32Array(outKeys)),
    leaves: createU32Buffer(device, new Uint32Array(leaves)),
    data: createU32Buffer(device, new Uint32Array(f32.buffer)),
    leafCount: outKeys.length,
    colorCount: 0,
    activeVoxels: data.length - 2,
    leafMin: [0, 0, 0],
    leafMax: [1023, 1023, 1023],
  };
}

// Every stored voxel must match the expected SDF within tolerance, and
// its band bit must match away from the band edge. With exactBelow,
// values only need to match where |expected| is below it. Elsewhere the
// sign must agree.
export async function checkAnalytic(
  device: GPUDevice,
  grid: OpGrid,
  expected: (p: [number, number, number]) => number,
  halfWidth: number,
  label: string,
  exactBelow = Infinity,
  tolerance = 1e-3
): Promise<{ band: number }> {
  const view = await readGrid(device, grid, halfWidth);
  const TOL = tolerance;
  let band = 0;
  for (let i = 0; i < grid.leafCount; i++) {
    const ox = (((view.keys[i] >>> 20) & 0x3ff) + grid.leafMin[0]) * 8;
    const oy = (((view.keys[i] >>> 10) & 0x3ff) + grid.leafMin[1]) * 8;
    const oz = ((view.keys[i] & 0x3ff) + grid.leafMin[2]) * 8;
    for (let n = 0; n < 512; n++) {
      const p: [number, number, number] = [ox + (n >> 6), oy + ((n >> 3) & 7), oz + (n & 7)];
      const e = Math.max(-halfWidth, Math.min(halfWidth, expected(p)));
      const v = view.value(i, n);
      const exact = Math.abs(e) < exactBelow;
      if (exact ? Math.abs(v - e) > TOL : (v < 0) !== (e < 0) && Math.abs(e) > TOL) {
        throw new Error(`${label}: value at ${p}: got ${v}, expected ${e}`);
      }
      const bit = view.band(i, n) ? 1 : 0;
      if (bit) band++;
      if (exact && Math.abs(Math.abs(e) - halfWidth) > 2 * TOL && bit !== (Math.abs(e) < halfWidth ? 1 : 0)) {
        throw new Error(`${label}: band bit at ${p}: got ${bit}, |v|=${Math.abs(v)}`);
      }
    }
  }
  return { band };
}

type P = [number, number, number];
export type Ray = { origin: P; dir: P; tmin: number; tmax: number; grid?: number; width?: number; spread?: number };
export type Hit = { value: number; distance: number; grid: number; steps: number; paint: number[]; normal: number[]; smooth: number[] };

const raysWgsl = /* wgsl */ `
@group(0) @binding(0) var<storage> picovdb_grids: array<PicoVDBGrid>;
@group(0) @binding(1) var<storage> picovdb_roots: array<PicoVDBRoot>;
@group(0) @binding(2) var<storage> picovdb_uppers: array<PicoVDBUpper>;
@group(0) @binding(3) var<storage> picovdb_lowers: array<PicoVDBLower>;
@group(0) @binding(4) var<storage> picovdb_leaves: array<PicoVDBLeaf>;
@group(0) @binding(5) var<storage> picovdb_buffer: array<u32>;
@group(0) @binding(6) var<storage> rays: array<array<vec4f, 3>>; // origin tmin, direction tmax, grid width spread limit
`;

const traceWgsl = /* wgsl */ `
@group(0) @binding(7) var<storage, read_write> results: array<Result>;

struct Result {
    value: f32, // at the origin
    distance: f32, // of the hit, or -1
    grid: u32, // the level that was hit
    steps: u32,
    paint: vec4f,
    normal: vec3f,
    smooth_normal: vec3f,
}

@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let grid = u32(rays[id.x][2].x);
    let ray = PicoVDBRay(rays[id.x][0].xyz, rays[id.x][0].w, rays[id.x][1].xyz, rays[id.x][1].w, rays[id.x][2].y, rays[id.x][2].z);
    var acc: PicoVDBReadAccessor;
    picovdbReadAccessorInit(&acc, grid);
    let value = picovdbGetValue(grid, picovdbReadAccessorGetLevelIndex(&acc, vec3i(floor(ray.origin))).index);
    let hit = picovdbTrace(grid, ray);
    results[id.x] = Result(value, select(-1.0, hit.distance, hit.hit), hit.level.grid, hit.steps, picovdbHitColor(ray, hit), normalize(hit.normal), normalize(picovdbHitNormal(ray, hit)));
}
`;

const fogWgsl = /* wgsl */ `
@group(0) @binding(7) var<storage, read_write> results: array<Result>;

struct Result {
    depth: f32,
    limited: f32, // the depth that picovdbFogDepth gives with the limit
    steps: u32,
    isInOrder: u32, // whether each stretch starts at or after the end of the one before
}

@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let grid = u32(rays[id.x][2].x);
    let ray = PicoVDBRay(rays[id.x][0].xyz, rays[id.x][0].w, rays[id.x][1].xyz, rays[id.x][1].w, rays[id.x][2].y, rays[id.x][2].z);
    var fog = picovdbFogStart(grid, ray);
    var depth = 0.0;
    var end = ray.tmin;
    var is_in_order = true;
    // A limit, so that a ray that doesn't end fails the test and not the GPU.
    var turns = 0u;
    while (picovdbFogNext(&fog)) {
        turns++;
        if (turns == 10000u) { return; }
        if (fog.length == 0.0) { continue; }
        is_in_order &= fog.length > 0.0 && fog.density >= 0.0 && fog.distance >= end - 1e-2 && fog.distance + fog.length <= ray.tmax + 1e-2;
        end = fog.distance + fog.length;
        depth += fog.density * fog.length;
    }
    results[id.x] = Result(depth, picovdbFogDepth(grid, ray, rays[id.x][2].w), fog.steps, u32(is_in_order));
}
`;

/** The arrays of a file as buffers, in the order that shaders bind them. */
export function uploadFile(device: GPUDevice, file: PicoVDBFile): GPUBuffer[] {
  return [gridBytes(file.grids), file.roots, file.uppers, file.lowers, file.leaves, file.values].map((array) => createU32Buffer(device, new Uint32Array(array.buffer, array.byteOffset, array.byteLength / 4)));
}

/** Traces rays through the grids of a file, and looks up the value at each origin. */
export async function traceRays(device: GPUDevice, arrays: GPUBuffer[], rays: Ray[]): Promise<Hit[]> {
  const words = await runRays(device, arrays, rays, traceWgsl, tracers, 16);
  const out = new Float32Array(words.buffer);
  return rays.map((_, i) => {
    const at = i * 16;
    return { value: out[at], distance: out[at + 1], grid: words[at + 2], steps: words[at + 3], paint: [...out.subarray(at + 4, at + 8)], normal: [...out.subarray(at + 8, at + 11)], smooth: [...out.subarray(at + 12, at + 15)] };
  });
}

/** Adds up the fog along rays through the grids of a file. */
export async function marchRays(device: GPUDevice, arrays: GPUBuffer[], rays: (Ray & { limit?: number })[]): Promise<{ depth: number; limited: number; steps: number; isInOrder: boolean }[]> {
  const words = await runRays(device, arrays, rays, fogWgsl, marchers, 4);
  const out = new Float32Array(words.buffer);
  return rays.map((_, i) => ({ depth: out[i * 4], limited: out[i * 4 + 1], steps: words[i * 4 + 2], isInOrder: words[i * 4 + 3] === 1 }));
}

const cellWgsl = /* wgsl */ `
@group(0) @binding(7) var<storage, read_write> results: array<f32>;
@group(0) @binding(8) var<storage> corners: array<PicoVDBStencil>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= arrayLength(&results)) { return; }
    let ray = rays[id.x];
    let hit = picovdbVoxelIntersect(ray[0].xyz, ray[1].xyz, ray[1].w, corners[id.x]);
    results[id.x] = select(-1.0, hit.t, hit.hit);
}
`;

/** How far each ray goes in a cell of its own before it meets the surface, or -1. The values at the corners are in the order of PicoVDBStencil. */
export async function intersectCells(device: GPUDevice, cells: { origin: P; dir: P; tmax: number; corners: number[] }[]): Promise<Float32Array> {
  const floats = (values: number[]) => createU32Buffer(device, new Uint32Array(new Float32Array(values).buffer));
  const results = createU32Buffer(device, new Uint32Array(cells.length));
  const kernels = new Kernels(device, 'cells', raysWgsl + cellWgsl + picovdbWgsl);
  const rays = floats(cells.flatMap((c) => [...c.origin, 0, ...c.dir, c.tmax, 0, 0, 0, 0]));
  submitPass(device, (pass) => kernels.dispatch(pass, 'main', Math.ceil(cells.length / 64), { 6: rays, 7: results, 8: floats(cells.flatMap((c) => c.corners)) }));
  return new Float32Array((await readBackU32(device, results, cells.length)).buffer);
}

/** One pipeline of each per device, since they take a while to compile. */
const tracers = new WeakMap<GPUDevice, Kernels>();
const marchers = new WeakMap<GPUDevice, Kernels>();

/** Runs a shader for each ray, and reads back so many words of each. */
async function runRays(device: GPUDevice, arrays: GPUBuffer[], rays: (Ray & { limit?: number })[], wgsl: string, cache: WeakMap<GPUDevice, Kernels>, size: number): Promise<Uint32Array<ArrayBuffer>> {
  const rayData = new Float32Array(rays.flatMap((r) => [...r.origin, r.tmin, ...r.dir, r.tmax, r.grid ?? 0, r.width ?? 0, r.spread ?? 0, r.limit ?? 1e9]));
  const results = createU32Buffer(device, new Uint32Array(rays.length * size));
  let kernels = cache.get(device);
  if (!kernels) cache.set(device, (kernels = new Kernels(device, 'rays', raysWgsl + wgsl + picovdbWgsl)));
  submitPass(device, (pass) => kernels.dispatch(pass, 'main', rays.length, { ...arrays, 6: createU32Buffer(device, new Uint32Array(rayData.buffer)), 7: results }));
  return readBackU32(device, results, rays.length * size);
}

export function writeBinarySTL(points: Float32Array, triangles: Uint32Array): Uint8Array<ArrayBuffer> {
  const triCount = triangles.length / 3;
  const bytes = new Uint8Array(84 + triCount * 50);
  const view = new DataView(bytes.buffer);
  view.setUint32(80, triCount, true);
  for (let t = 0; t < triCount; t++) {
    const base = 84 + t * 50 + 12; // normal left zero
    for (let v = 0; v < 3; v++) {
      for (let c = 0; c < 3; c++) {
        view.setFloat32(base + (v * 3 + c) * 4, points[triangles[t * 3 + v] * 3 + c], true);
      }
    }
  }
  return bytes;
}
