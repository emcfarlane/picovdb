// Shared helpers for the tests.

import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { Editor, type Model, type Vec3 } from '../edit.ts';
import * as gpu from '../gen/gpu.ts';
import { LEAF_U32, LOWER_U32, NONE, PAGE, PAGE_COLUMNS, UPPER_U32, VALUES_START, gridBytes, decodePicoVDB, gridType, rootOrigin, tableOf, type Format, type PicoVDBFile, type PicoVDBGrid, type Region } from '../picovdb.ts';
import { picovdbHeightsWgsl, picovdbWgsl } from '../shaders.ts';
import { uploadBuffer } from './device.ts';
import { PicoVDBTextures, type TextureRegion } from './textures.ts';
import { Kernels, type Bindings } from './kernels.ts';

/** The sRGB value of an amount of light, as paint has it. */
export const srgb = (v: number): number => (v <= 0.0031308 ? v * 12.92 : 1.055 * v ** (1 / 2.4) - 0.055);

/** Whether a GPU adapter is available. */
export async function hasWebGPU(): Promise<boolean> {
  return ((await navigator.gpu?.requestAdapter()) ?? null) !== null;
}

/** A device with the default limits. */
export async function requestDevice(): Promise<GPUDevice> {
  return (await navigator.gpu.requestAdapter())!.requestDevice();
}

export async function readBackU32(device: GPUDevice, buffer: GPUBuffer, count: number): Promise<Uint32Array<ArrayBuffer>> {
  const staging = device.createBuffer({ size: count * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const encoder = device.createCommandEncoder();
  encoder.copyBufferToBuffer(buffer, 0, staging, 0, count * 4);
  device.queue.submit([encoder.finish()]);
  await staging.mapAsync(GPUMapMode.READ);
  const words = new Uint32Array(staging.getMappedRange().slice(0));
  staging.destroy();
  return words;
}

/** Records one compute pass and submits it. */
function submitPass(device: GPUDevice, record: (pass: GPUComputePassEncoder) => void): void {
  const encoder = device.createCommandEncoder();
  const pass = encoder.beginComputePass();
  record(pass);
  pass.end();
  device.queue.submit([encoder.finish()]);
}

/** Whether `zig build wasm` has run. Tests make their models with the library. */
export const wasm = existsSync(new URL('../../zig-out/wasm/picovdb.wasm', import.meta.url));

/** A file with the full resolution of one grid, which edits of an empty model make. */
export async function makeFile(edit: (model: Model) => unknown, format: Format = 'f32', name = ''): Promise<PicoVDBFile> {
  const editor = await Editor.load();
  using model = editor.create({ format });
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

export type Voxel = { value: number; surface: boolean; color: number };

/** The first voxel of a leaf. */
function leafOrigin({ roots, lowers, leaves }: PicoVDBFile, leaf: number): number[] {
  const [, parent, , slot] = leaves.subarray(leaf * LEAF_U32);
  const [, upper, , lowerSlot] = lowers.subarray(parent * LOWER_U32);
  return rootOrigin(roots[upper * 2], roots[upper * 2 + 1]).map((v, a) => v + ((lowerSlot >> (10 - 5 * a)) & 31) * 128 + ((slot >> (8 - 4 * a)) & 15) * 8);
}

/** The voxels of a file with one grid that have a value, by place. */
export function voxelsOf(file: PicoVDBFile): Map<string, Voxel> {
  const [grid] = file.grids;
  const { format } = gridType(grid);
  const { buffer, byteOffset, byteLength } = file.values;
  const values = format === 'f32' ? new Float32Array(buffer, byteOffset, byteLength >> 2) : new Uint16Array(buffer, byteOffset, byteLength >> 1);
  const colors = new Uint32Array(buffer, byteOffset, byteLength >> 2);
  const leafCount = file.leaves.length / LEAF_U32;
  const voxels = new Map<string, Voxel>();
  for (let i = 0; i < leafCount; i++) {
    let [surfaceIndex, , valueIndex] = file.leaves.subarray(i * LEAF_U32);
    const [x, y, z] = leafOrigin(file, i);
    for (let n = 0; n < 512; n++) {
      const word = i * LEAF_U32 + 4 + (n >> 5) * 3;
      if (((file.leaves[word + 1] >>> (n & 31)) & 1) === 0) continue;
      const surface = ((file.leaves[word] >>> (n & 31)) & 1) === 1;
      voxels.set([x + (n >> 6), y + ((n >> 3) & 7), z + (n & 7)].join(), {
        value: grid.valueMin + grid.valueScale * values[valueIndex++],
        surface,
        color: surface && grid.colors !== NONE ? colors[grid.colors + surfaceIndex] : 0,
      });
      if (surface) surfaceIndex++;
    }
  }
  return voxels;
}

export const FORMATS = gpu.Format.cases;
const FORMAT_SIZE: Record<Format, number> = { u8: 1, u16: 2, f16: 2, f32: 4 };

/** Adds to the first words of every node: base, parent, value index. */
function shiftNodes(nodes: Uint32Array, words: number, by: [number, number, number]): Uint32Array<ArrayBuffer> {
  const copy = new Uint32Array(nodes);
  for (let i = 0; i < copy.length; i += words) by.forEach((n, k) => (copy[i + k] += n));
  return copy;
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
    heights: new Uint16Array(0),
  };
}

/** Which heights to make a file of. Everything is in voxels. */
export interface Ground {
  /** How many columns along x and z, and the first one. */
  size: [number, number];
  first: [number, number];
  height: (x: number, z: number) => number;
  /** Whether a level doesn't have a tile, which is given by its place in the table. The coarsest level has all. */
  isMissing?: (level: number, tile: number) => boolean;
}

/** Makes heights with all of their levels. The wasm module only makes those that start at 0 and have no tile missing at random. */
export function groundFile({ size, first, height, isMissing }: Ground): PicoVDBFile {
  const step = 1 / 128;
  const last = first.map((v, a) => v + size[a] - 1);
  const all = Float64Array.from({ length: size[0] * size[1] }, (_, i) => height(first[0] + (i % size[0]), first[1] + Math.floor(i / size[0])));
  const [lowest, highest] = [all.reduce((a, b) => Math.min(a, b)), all.reduce((a, b) => Math.max(a, b))];
  const valueMin = Math.floor(lowest);
  const grids: PicoVDBGrid[] = [];
  const tables: Uint32Array[] = [];
  const pages: Uint16Array[] = [];
  let word = VALUES_START / 4;
  for (let level = 0, isCoarsest = false; !isCoarsest; level++) {
    const scale = 2 ** level;
    const [min, max] = [first.map((v) => Math.floor(v / scale)), last.map((v) => Math.floor((v - 1) / scale))];
    isCoarsest = max.every((v, a) => v - min[a] < 128);
    const grid: PicoVDBGrid = {
      upperStart: word, upperCount: 0, coarser: isCoarsest ? NONE : level + 1, format: gpu.Format.cases.indexOf('u16'), kind: gpu.Kind.cases.indexOf('height'), colors: NONE, outside: 0, inside: 0, valueMin, valueScale: step,
      boundsMin: [min[0], valueMin - 1, min[1]], boundsMax: [max[0], Math.max(Math.ceil(highest) - 1, valueMin - 1), max[1]],
    };
    // The nearest column of the level that the ground has.
    const inside = (column: number, axis: number) => Math.min(Math.max(column, Math.ceil(first[axis] / scale)), Math.floor(last[axis] / scale)) * scale - first[axis];
    const regions: Region[] = [];
    /** Of each region, or NONE. */
    const own: number[] = [];
    for (let z = min[1] >> 7; z <= max[1] >> 7; z++) {
      for (let x = min[0] >> 7; x <= max[0] >> 7; x++) {
        const page = Uint16Array.from({ length: PAGE }, (_, i) => Math.round((all[inside(z * 128 - 1 + Math.floor(i / PAGE_COLUMNS), 1) * size[0] + inside(x * 128 - 1 + (i % PAGE_COLUMNS), 0)] - valueMin) / step));
        const heights = page.filter((_, i) => ![0, 130].includes(i % PAGE_COLUMNS) && ![0, 130].includes(Math.floor(i / PAGE_COLUMNS)));
        const isHere = isCoarsest || !isMissing?.(level, regions.length);
        regions.push({ grid: level, origin: [x * 128, 0, z * 128], upper: 0, slot: 0, offset: 0, size: 0, leaves: 0, values: PAGE, surface: 0, lowest: heights.reduce((a, b) => Math.min(a, b)), highest: heights.reduce((a, b) => Math.max(a, b)) });
        own.push(isHere ? pages.length : NONE);
        if (isHere) pages.push(page);
      }
    }
    const { words, tiles } = tableOf(grid, regions);
    tiles.forEach((tile, i) => (words[tile] = own[i]));
    grids.push(grid);
    tables.push(words);
    word += words.length;
  }
  const values = new Uint32Array(word);
  tables.forEach((table, level) => values.set(table, grids[level].upperStart));
  const heights = new Uint16Array(pages.length * PAGE);
  pages.forEach((page, i) => heights.set(page, i * PAGE));
  const none = () => new Uint32Array(0);
  return { names: ['ground'], grids, roots: none(), uppers: none(), lowers: none(), leaves: none(), values: new Uint8Array(values.buffer), heights };
}

/** Where a ray meets the ground of a file. */
export interface PlainHit { distance: number; grid: number; normal: Vec3; cell: [number, number] }

/**
 * Traces a ray through heights without a pyramid: cell by cell, with doubles, looking up the level
 * and the tile again in each. Returns null if it hits nothing.
 */
export function traceGroundPlainly({ grids, values, heights }: PicoVDBFile, { origin: o, dir: d, tmin, tmax, width = 0, spread = 0 }: Ray): PlainHit | null {
  const words = new Uint32Array(values.buffer, values.byteOffset, values.byteLength / 4);
  const [{ boundsMin, boundsMax, valueMin, valueScale }] = grids;
  /** How far away the side of a range is that the ray leaves it by, along one axis. */
  const wayOut = (axis: number, from: number, to: number) => (d[axis] === 0 ? Infinity : ((d[axis] > 0 ? to : from) - o[axis]) / d[axis]);
  let t = tmin;
  let side = -1;
  for (let a = 0; a < 3; a++) {
    const [low, high] = [boundsMin[a], boundsMax[a] + 1];
    if (d[a] === 0 && (o[a] < low || o[a] > high)) return null;
    const near = d[a] === 0 ? -Infinity : ((d[a] > 0 ? low : high) - o[a]) / d[a];
    if (near > t) [t, side] = [near, a];
    tmax = Math.min(tmax, wayOut(a, low, high));
  }
  const entry = t;
  while (t <= tmax) {
    const past = t + 1e-10 * (1 + Math.abs(t)); // just past the side of the last cell
    let level = 0;
    while (grids[level].coarser !== NONE && 2 ** (level + 1) <= width + past * spread) level++;
    let stop = tmax;
    if (spread > 0 && grids[level].coarser !== NONE) stop = Math.min(stop, Math.max(past, (2 ** (level + 1) - width) / spread));
    let page: number;
    let x: number;
    let z: number;
    for (; ; level++) {
      const { boundsMin: min, boundsMax: max, upperStart, coarser } = grids[level];
      const scale = 2 ** level;
      [x, z] = [0, 2].map((a) => Math.min(Math.max(Math.floor((o[a] + d[a] * past) / scale), min[a]), max[a]));
      page = words[upperStart + (((z >> 7) - (min[2] >> 7)) * ((max[0] >> 7) - (min[0] >> 7) + 1) + (x >> 7) - (min[0] >> 7)) * 2];
      if (page !== NONE || coarser === NONE) break;
      // Up to the side of the missing tile, then the level of the pixel again.
      const tile = 128 * scale;
      stop = Math.min(stop, Math.max(past, Math.min(wayOut(0, (x >> 7) * tile, ((x >> 7) + 1) * tile), wayOut(2, (z >> 7) * tile, ((z >> 7) + 1) * tile))));
    }
    const scale = 2 ** level;
    stop = Math.min(stop, Math.max(past, Math.min(wayOut(0, x * scale, (x + 1) * scale), wayOut(2, z * scale, (z + 1) * scale))));
    const heightOf = (i: number, j: number) => valueMin + valueScale * heights[page * PAGE + ((z & 127) + j + 1) * PAGE_COLUMNS + (x & 127) + i + 1];
    const first = heightOf(0, 0);
    const [alongX, alongZ] = [heightOf(1, 0) - first, heightOf(0, 1) - first];
    const twist = heightOf(1, 1) - heightOf(1, 0) - heightOf(0, 1) + first;
    const [u, v] = [(o[0] + d[0] * t) / scale - x, (o[2] + d[2] * t) / scale - z];
    const [du, dv] = [d[0] / scale, d[2] / scale];
    // The ray is c + bs + as² above the patch.
    const c = o[1] + d[1] * t - (first + u * alongX + v * alongZ + u * v * twist);
    const b = d[1] - (du * alongX + dv * alongZ + (u * dv + v * du) * twist);
    const a = -du * dv * twist;
    let s = Infinity;
    if (c <= 0) s = 0;
    else if (a === 0) s = -c / b;
    else if (b * b >= 4 * a * c) {
      const q = -0.5 * (b + (b >= 0 ? 1 : -1) * Math.sqrt(b * b - 4 * a * c));
      s = Math.min(...[q / a, c / q].filter((root) => root >= 0));
    }
    if (s >= 0 && s <= stop - t) {
      const normal: Vec3 = [-(alongX + (v + s * dv) * twist) / scale, 1, -(alongZ + (u + s * du) * twist) / scale];
      if (s === 0 && t === entry && side >= 0) normal.forEach((_, axis) => (normal[axis] = axis === side ? -Math.sign(d[axis]) : 0));
      return { distance: t + s, grid: level, normal, cell: [x, z] };
    }
    if (stop >= tmax) return null;
    t = stop;
  }
  return null;
}

/** Files with one grid each as the levels of one grid, the full resolution first. */
export function joinLevels(files: PicoVDBFile[]): PicoVDBFile {
  const file = files.reduce(joinFiles);
  file.names.length = 1;
  for (let i = 1; i < file.grids.length; i++) file.grids[i - 1].coarser = i;
  return file;
}

/**
 * Makes fog from the distances of a file with half width 3. The density is maxDensity inside, 0
 * outside, and half of maxDensity at the surface. Only the records of the grids are new.
 */
export function asFog(file: PicoVDBFile, maxDensity = 1): PicoVDBFile {
  const kind = gpu.Kind.cases.indexOf('density');
  const grids = file.grids.map((grid) => ({ ...grid, kind, valueMin: Math.fround((0.5 - grid.valueMin / 6) * maxDensity), valueScale: Math.fround((-grid.valueScale / 6) * maxDensity), outside: 0, inside: maxDensity }));
  return { ...file, grids };
}

export type Ray = { origin: Vec3; dir: Vec3; tmin: number; tmax: number; grid?: number; width?: number; spread?: number };
export type Hit = { value: number; distance: number; grid: number; steps: number; paint: number[]; normal: number[]; smooth: number[] };

const raysWgsl = /* wgsl */ `
@group(0) @binding(0) var<storage> picovdb_grids: array<PicoVDBGrid>;
@group(0) @binding(1) var<storage> picovdb_roots: array<PicoVDBRoot>;
@group(0) @binding(2) var<storage> picovdb_uppers: array<PicoVDBUpper>;
@group(0) @binding(3) var<storage> picovdb_lowers: array<PicoVDBLower>;
@group(0) @binding(4) var<storage> picovdb_leaves: array<PicoVDBLeaf>;
@group(0) @binding(5) var<storage> picovdb_buffer: array<u32>;
@group(0) @binding(6) var<storage> rays: array<array<vec4f, 3>>; // origin tmin, direction tmax, grid width spread and a limit or side
@group(0) @binding(9) var picovdb_leaps: texture_3d<u32>;
@group(0) @binding(10) var picovdb_bricks: texture_3d<f32>;
@group(0) @binding(11) var picovdb_sampler: sampler;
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
    let value = picovdbSampleTrilinear(&acc, ray.origin);
    let hit = picovdbTrace(grid, ray);
    results[id.x] = Result(value, select(-1.0, hit.distance, hit.hit), hit.level.grid, hit.steps, picovdbHitColor(ray, hit), normalize(hit.normal), normalize(picovdbHitNormal(ray, hit)));
}
`;

/** As an app with ray tracing hardware does it: every leaf with a surface is a box, and only the nearest find is solved. */
const leavesWgsl = /* wgsl */ `
@group(0) @binding(7) var<storage, read_write> distances: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= arrayLength(&distances)) { return; }
    let ray = PicoVDBRay(rays[id.x][0].xyz, rays[id.x][0].w, rays[id.x][1].xyz, rays[id.x][1].w, 0.0, 0.0);
    let direction_inv = 1.0 / select(ray.direction, vec3f(1e-20), ray.direction == vec3f(0.0));
    let side = rays[id.x][2].w;
    let scale = picovdbGetBrickScale(0u, ray.direction);
    var nearest = ray.tmax;
    var hit_leaf = PICOVDB_INVALID_INDEX;
    var acc: PicoVDBReadAccessor;
    for (var leaf = 0u; leaf < arrayLength(&picovdb_leaves); leaf++) {
        picovdbReadAccessorInitLeaf(&acc, 0u, leaf);
        let a = (vec3f(acc.key) - ray.origin) * direction_inv;
        let b = (vec3f(acc.key + 8) - ray.origin) * direction_inv;
        let near = min(a, b);
        let far = max(a, b);
        let enter = max(near.x, max(near.y, near.z));
        let start = max(ray.tmin, enter);
        let end = min(nearest, min(far.x, min(far.y, far.z)));
        if (!(start <= end)) { continue; }
        var surface = 0u;
        for (var i = 0u; i < 16u; i++) { surface |= picovdb_leaves[leaf].words[i].value & picovdb_leaves[leaf].words[i].state; }
        if (surface == 0u) { continue; }
        let found = picovdbFind(scale, leaf, acc.key, PicoVDBRay(ray.origin, start, ray.direction, end, 0.0, 0.0), ray.tmin > enter, side);
        if (found.hit && found.distance < nearest) {
            nearest = found.distance;
            hit_leaf = leaf;
        }
    }
    distances[id.x] = -1.0;
    if (hit_leaf == PICOVDB_INVALID_INDEX) { return; }
    picovdbReadAccessorInitLeaf(&acc, 0u, hit_leaf);
    distances[id.x] = picovdbSolve(&acc, hit_leaf, ray, nearest).distance;
}
`;

const groundWgsl = /* wgsl */ `
@group(0) @binding(7) var<storage, read_write> results: array<Result>;
@group(0) @binding(12) var picovdb_heights: texture_2d_array<u32>;
@group(0) @binding(13) var picovdb_tops: texture_2d_array<u32>;

struct Result {
    distance: f32, // of the hit, or -1
    grid: u32, // the level that was hit
    steps: u32,
    normal: vec3f,
    smooth_normal: vec3f,
    voxel: vec3i,
}

@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3u) {
    // Heights have no nodes, but runRays binds all arrays.
    _ = &picovdb_roots;
    _ = &picovdb_uppers;
    _ = &picovdb_lowers;
    _ = &picovdb_leaves;
    let ray = PicoVDBRay(rays[id.x][0].xyz, rays[id.x][0].w, rays[id.x][1].xyz, rays[id.x][1].w, rays[id.x][2].y, rays[id.x][2].z);
    let hit = picovdbTraceHeights(u32(rays[id.x][2].x), ray);
    results[id.x] = Result(select(-1.0, hit.distance, hit.hit), hit.level.grid, hit.steps, hit.normal, picovdbHeightNormal(ray, hit), hit.voxel);
}
${picovdbHeightsWgsl}`;

const fogWgsl = /* wgsl */ `
@group(0) @binding(7) var<storage, read_write> results: array<Result>;

struct Result {
    depth: f32,
    limited: f32, // the depth that picovdbFogDepth gives with the limit
    steps: u32,
    isInOrder: u32, // whether each part starts where the one before ends
}

@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3u) {
    // The march reads neither, but runRays binds all arrays.
    _ = &picovdb_lowers;
    _ = &picovdb_leaves;
    let grid = u32(rays[id.x][2].x);
    let ray = PicoVDBRay(rays[id.x][0].xyz, rays[id.x][0].w, rays[id.x][1].xyz, rays[id.x][1].w, rays[id.x][2].y, rays[id.x][2].z);
    var fog = picovdbFogStart(grid, ray);
    var depth = 0.0;
    var end = fog.end;
    var is_in_order = !(end < ray.tmin);
    // A limit, so that a ray that doesn't end fails the test and not the GPU.
    var turns = 0u;
    while (picovdbFogNext(&fog)) {
        turns++;
        if (turns == 10000u) { return; }
        is_in_order &= fog.start == end && fog.end >= end && (fog.sample_count == 0u || fog.end <= ray.tmax + 1e-2);
        end = fog.end;
        for (var i = 0u; i < fog.sample_count; i++) {
            depth += picovdbFogDensity(&fog, fog.start + ((f32(i) + 0.5) * fog.step_size)) * fog.step_size;
        }
    }
    results[id.x] = Result(depth, picovdbFogDepth(grid, ray, rays[id.x][2].w), fog.steps, u32(is_in_order));
}
`;

/** The arrays of a file as buffers, in the order that shaders bind them. */
export function uploadFile(device: GPUDevice, file: PicoVDBFile): GPUBuffer[] {
  // A file of heights has no nodes, but a binding needs room for one.
  return ([[gridBytes(file.grids), 0], [file.roots, gpu.Root.size], [file.uppers, gpu.Upper.size], [file.lowers, gpu.Lower.size], [file.leaves, gpu.Leaf.size], [file.values, 0]] as const).map(([array, least]) => uploadBuffer(device, array, 'upload', least));
}

/** The texel of a slot, or of a lower node, in a page of the leaps. The same as picovdbPageTexel. */
export const pageTexel = (page: number, slot: number) => [(page % 128) * 16 + (slot >> 8), (Math.floor(page / 128) % 128) * 16 + ((slot >> 4) & 15), Math.floor(page / 16384) * 16 + (slot & 15)] as const;

export type Texels = { at(x: number, y: number, z: number): number };

/** Reads back a texture whose texels have so many bytes. */
export async function readTexture(device: GPUDevice, texture: GPUTexture, bytes: number): Promise<Texels> {
  const { width, height, depthOrArrayLayers } = texture;
  const pitch = Math.ceil((width * bytes) / 256) * 256;
  const buffer = device.createBuffer({ size: pitch * height * depthOrArrayLayers, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
  const encoder = device.createCommandEncoder();
  encoder.copyTextureToBuffer({ texture }, { buffer, bytesPerRow: pitch, rowsPerImage: height }, [width, height, depthOrArrayLayers]);
  device.queue.submit([encoder.finish()]);
  const words = await readBackU32(device, buffer, buffer.size / 4);
  const data = bytes === 4 ? words : new Uint8Array(words.buffer);
  return { at: (x, y, z) => data[((z * height + y) * pitch) / bytes + x] };
}

/** Counts the samples of a brick that differ between two textures. */
export function countDifferent(a: Texels, b: Texels, brick: number): number {
  const first = [brick % 128, Math.floor(brick / 128) % 128, Math.floor(brick / 16384)].map((v) => v * 9);
  let different = 0;
  for (let n = 0; n < 729; n++) {
    const at = [first[0] + (n % 9), first[1] + (Math.floor(n / 9) % 9), first[2] + Math.floor(n / 81)] as const;
    if (a.at(...at) !== b.at(...at)) different++;
  }
  return different;
}

/** Counts the texels of these loaded regions that differ from those of new textures. Of the bricks, it looks only at those that a leap leads to. */
export async function countStale(device: GPUDevice, made: PicoVDBTextures, arrays: GPUBuffer[], regions: TextureRegion[]): Promise<number> {
  const fresh = new PicoVDBTextures(device, arrays);
  fresh.update(regions);
  const [leaps, freshLeaps, bricks, freshBricks] = await Promise.all([readTexture(device, made.leaps, 4), readTexture(device, fresh.leaps, 4), readTexture(device, made.bricks, 1), readTexture(device, fresh.bricks, 1)]);
  let stale = 0;
  for (const { lower } of regions) {
    const page = leaps.at(...pageTexel(lower >> 12, lower & 4095));
    if (page === 0 || page !== freshLeaps.at(...pageTexel(lower >> 12, lower & 4095))) stale++;
    for (let slot = 0; slot < 4096; slot++) {
      const entry = leaps.at(...pageTexel(page, slot));
      if (entry !== freshLeaps.at(...pageTexel(page, slot))) stale++;
      if (entry >= 0x80000000) stale += countDifferent(bricks, freshBricks, entry - 0x80000000);
    }
  }
  fresh.destroy();
  return stale;
}

/** The textures by their binding numbers in raysWgsl. */
const bindingsOf = ({ leaps, bricks, sampler }: PicoVDBTextures): Bindings => ({ 9: leaps.createView(), 10: bricks.createView(), 11: sampler });

/** Traces rays through the grids of a file, and looks up the value at each origin. */
export async function traceRays(device: GPUDevice, arrays: GPUBuffer[], textures: PicoVDBTextures, rays: Ray[]): Promise<Hit[]> {
  const words = await runRays(device, arrays, rays, traceWgsl, tracers, 16, bindingsOf(textures));
  const out = new Float32Array(words.buffer);
  return rays.map((_, i) => {
    const at = i * 16;
    return { value: out[at], distance: out[at + 1], grid: words[at + 2], steps: words[at + 3], paint: [...out.subarray(at + 4, at + 8)], normal: [...out.subarray(at + 8, at + 11)], smooth: [...out.subarray(at + 12, at + 15)] };
  });
}

/** The same for a file that is not in buffers yet. */
export async function traceFile(device: GPUDevice, file: PicoVDBFile, rays: Ray[]): Promise<Hit[]> {
  const arrays = uploadFile(device, file);
  return traceRays(device, arrays, PicoVDBTextures.fromFile(device, arrays, file), rays);
}

/**
 * The distances of the hits of rays through the leaves of a file with one grid, or -1, without
 * leaps. Not for the arrays of a Model, as those also have leaves that it no longer uses. The
 * side is 1 for rays that start outside of the solid, and -1 for those from inside.
 */
export async function traceLeaves(device: GPUDevice, file: PicoVDBFile, rays: Ray[], side: 1 | -1 = 1): Promise<number[]> {
  const arrays = uploadFile(device, file);
  const { bricks, sampler } = PicoVDBTextures.fromFile(device, arrays, file);
  // The leaps aren't bound, so this fails if something reads them.
  return [...new Float32Array((await runRays(device, arrays, rays.map((ray) => ({ ...ray, limit: side })), leavesWgsl, leafTracers, 1, { 10: bricks.createView(), 11: sampler }, 64)).buffer)];
}

export type GroundHit = { distance: number; grid: number; steps: number; normal: number[]; smooth: number[]; voxel: number[] };

/** Traces rays through heights. */
export async function traceGround(device: GPUDevice, arrays: GPUBuffer[], { heights, tops }: PicoVDBTextures, rays: Ray[]): Promise<GroundHit[]> {
  const view = (texture: GPUTexture) => texture.createView({ dimension: '2d-array' });
  const words = await runRays(device, arrays, rays, groundWgsl, groundTracers, 16, { 12: view(heights), 13: view(tops) });
  const [floats, ints] = [new Float32Array(words.buffer), new Int32Array(words.buffer)];
  return rays.map((_, i) => {
    const at = i * 16;
    return { distance: floats[at], grid: words[at + 1], steps: words[at + 2], normal: [...floats.subarray(at + 4, at + 7)], smooth: [...floats.subarray(at + 8, at + 11)], voxel: [...ints.subarray(at + 12, at + 15)] };
  });
}

/** Adds up the fog along rays: `depth` sample by sample, and `limited` with picovdbFogDepth up to the limit. */
export async function marchRays(device: GPUDevice, arrays: GPUBuffer[], textures: PicoVDBTextures, rays: (Ray & { limit?: number })[]): Promise<{ depth: number; limited: number; steps: number; isInOrder: boolean }[]> {
  const words = await runRays(device, arrays, rays, fogWgsl, marchers, 4, bindingsOf(textures));
  const out = new Float32Array(words.buffer);
  return rays.map((_, i) => ({ depth: out[i * 4], limited: out[i * 4 + 1], steps: words[i * 4 + 2], isInOrder: words[i * 4 + 3] === 1 }));
}

const colorWgsl = /* wgsl */ `
@group(0) @binding(7) var<storage, read_write> results: array<array<vec4f, 2>>;

// As in the README.
fn fog_at(fog: ptr<function, PicoVDBFog>, t: f32) -> f32 {
    while ((*fog).end <= t && picovdbFogNext(fog)) {}
    return picovdbFogDensity(fog, t);
}

fn fresh_fog_at(grid: u32, ray: PicoVDBRay, t: f32) -> f32 {
    var part = ray;
    part.tmin = t;
    var fog = picovdbFogStart(grid, part);
    if (fog.end > t) { return 0.0; } // the grid starts further away
    picovdbFogNext(&fog);
    return picovdbFogDensity(&fog, t);
}

@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3u) {
    // The march reads neither, but runRays binds all arrays.
    _ = &picovdb_lowers;
    _ = &picovdb_leaves;
    let ray = PicoVDBRay(rays[id.x][0].xyz, rays[id.x][0].w, rays[id.x][1].xyz, rays[id.x][1].w, rays[id.x][2].y, rays[id.x][2].z);
    var fog = picovdbFogStart(0u, ray);
    var red = picovdbFogStart(1u, ray);
    var green = picovdbFogStart(2u, ray);
    var blue = picovdbFogStart(3u, ray);
    var light = vec3f(0.0);
    var fresh = vec3f(0.0);
    while (picovdbFogNext(&fog)) {
        for (var i = 0u; i < fog.sample_count; i++) {
            let t = fog.start + ((f32(i) + 0.5) * fog.step_size);
            let depth = picovdbFogDensity(&fog, t) * fog.step_size;
            light += depth * vec3f(fog_at(&red, t), fog_at(&green, t), fog_at(&blue, t));
            fresh += depth * vec3f(fresh_fog_at(1u, ray, t), fresh_fog_at(2u, ray, t), fresh_fog_at(3u, ray, t));
        }
    }
    results[id.x] = array(vec4f(light, 1.0), vec4f(fresh, 1.0));
}
`;

/**
 * Marches through the fog of the first grid, and adds up its density times the numbers of the next
 * three. `light` reads those with marches that follow the first one, and `fresh` with a new march
 * for each number.
 */
export async function marchColors(device: GPUDevice, arrays: GPUBuffer[], textures: PicoVDBTextures, rays: Ray[]): Promise<{ light: number[]; fresh: number[]; isDone: boolean }[]> {
  const out = new Float32Array((await runRays(device, arrays, rays, colorWgsl, colorMarchers, 8, bindingsOf(textures))).buffer);
  return rays.map((_, i) => ({ light: [...out.subarray(i * 8, i * 8 + 3)], fresh: [...out.subarray(i * 8 + 4, i * 8 + 7)], isDone: out[i * 8 + 3] === 1 }));
}

const lookupWgsl = /* wgsl */ `
@group(0) @binding(7) var<storage, read_write> results: array<vec2u>;

@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3u) {
    _ = &picovdb_buffer;
    let first = vec3i(rays[id.x][0].xyz);
    let second = vec3i(rays[id.x][1].xyz);
    let third = vec3i(rays[id.x][2].xyz);
    var acc: PicoVDBReadAccessor;
    picovdbReadAccessorInit(&acc, 0u);
    _ = picovdbReadAccessorGetLevelIndex(&acc, first);
    _ = picovdbReadAccessorGetLevelIndex(&acc, second);
    let peeked = picovdbReadAccessorPeek(&acc, third);
    var fresh: PicoVDBReadAccessor;
    picovdbReadAccessorInit(&fresh, 0u);
    results[id.x] = vec2u(peeked, picovdbReadAccessorGetLevelIndex(&fresh, third).index);
}
`;

/**
 * Reads two voxels of the first grid with an accessor, then looks up a third one with it. Returns the
 * index from picovdbReadAccessorPeek, and the index from the root.
 */
export async function lookUp(device: GPUDevice, arrays: GPUBuffer[], voxels: [Vec3, Vec3, Vec3][]): Promise<{ peeked: number; index: number }[]> {
  // Pass the three voxels in the fields of a ray.
  const words = await runRays(device, arrays, voxels.map(([origin, dir, [grid, width, spread]]) => ({ origin, dir, grid, width, spread, tmin: 0, tmax: 0 })), lookupWgsl, lookers, 2);
  return voxels.map((_, i) => ({ peeked: words[i * 2], index: words[i * 2 + 1] }));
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
export async function intersectCells(device: GPUDevice, cells: { origin: Vec3; dir: Vec3; tmax: number; corners: number[] }[]): Promise<Float32Array> {
  const floats = (values: number[]) => uploadBuffer(device, new Float32Array(values));
  const results = uploadBuffer(device, new Uint32Array(cells.length));
  const kernels = new Kernels(device, 'cells', raysWgsl + cellWgsl + picovdbWgsl);
  const rays = floats(cells.flatMap((c) => [...c.origin, 0, ...c.dir, c.tmax, 0, 0, 0, 0]));
  submitPass(device, (pass) => kernels.dispatch(pass, 'main', Math.ceil(cells.length / 64), { 6: rays, 7: results, 8: floats(cells.flatMap((c) => c.corners)) }));
  return new Float32Array((await readBackU32(device, results, cells.length)).buffer);
}

/** One pipeline of each per device, since they take a while to compile. */
const tracers = new WeakMap<GPUDevice, Kernels>();
const leafTracers = new WeakMap<GPUDevice, Kernels>();
const groundTracers = new WeakMap<GPUDevice, Kernels>();
const marchers = new WeakMap<GPUDevice, Kernels>();
const colorMarchers = new WeakMap<GPUDevice, Kernels>();
const lookers = new WeakMap<GPUDevice, Kernels>();

/** Runs a shader for each ray, or for as many as are in a workgroup, and reads back so many words of each. */
async function runRays(device: GPUDevice, arrays: GPUBuffer[], rays: (Ray & { limit?: number })[], wgsl: string, cache: WeakMap<GPUDevice, Kernels>, size: number, more: Bindings = {}, group = 1): Promise<Uint32Array<ArrayBuffer>> {
  const rayData = new Float32Array(rays.flatMap((r) => [...r.origin, r.tmin, ...r.dir, r.tmax, r.grid ?? 0, r.width ?? 0, r.spread ?? 0, r.limit ?? 1e9]));
  const results = uploadBuffer(device, new Uint32Array(rays.length * size));
  let kernels = cache.get(device);
  if (!kernels) cache.set(device, (kernels = new Kernels(device, 'rays', raysWgsl + wgsl + picovdbWgsl)));
  submitPass(device, (pass) => kernels.dispatch(pass, 'main', Math.ceil(rays.length / group), { ...arrays, 6: uploadBuffer(device, rayData), 7: results, ...more }));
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
