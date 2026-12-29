// Grids of points: their file, and the shader functions that find points.
import { expect, test } from 'bun:test';
import { Editor, type Vec3 } from './edit.ts';
import * as pvdb from './gen/file.ts';
import * as gpu from './gen/gpu.ts';
import { uploadBuffer } from './gpu/device.ts';
import { Kernels } from './gpu/kernels.ts';
import { hasWebGPU, mulberry32, readBackU32, readTexture, requestDevice, uploadFile, wasm } from './gpu/test_util.ts';
import { FORMAT_MAX, LEAF_U32, LOWER_U32, NONE, UPPER_U32, VALUES_START, PicoVDBReader, channelFloats, decodePicoVDB, encodePicoVDB, memoryRange, pointsOf, popcount, rootKey, type PicoVDBChannel, type PicoVDBFile } from './picovdb.ts';
import { picovdbWgsl } from './shaders.ts';
import { PicoVDBStream } from './stream.ts';
import { PicoVDBTextures } from './gpu/textures.ts';
import { createPoints } from '../viewer/points.ts';
import { Renderer } from '../viewer/renderer.ts';

const gpuTest = test.skipIf(!(await hasWebGPU()));

/** The voxel that a point is in. It reaches half a voxel to each side of its sample. */
const voxelOf = (point: Vec3) => point.map((v) => Math.floor(v + 0.5)) as Vec3;
/** The slots of a voxel in its upper node, lower node and leaf. */
const slotsOf = ([x, y, z]: Vec3) => [[7, 31, 5], [3, 15, 4], [0, 7, 3]].map(([shift, mask, bits]) => (((x >> shift) & mask) << (2 * bits)) | (((y >> shift) & mask) << bits) | ((z >> shift) & mask));

/** How many words a position takes in each format. */
const WORDS = { u8: 1, u16: 2, f16: 2, f32: 4 };
/** The arrays of a grid of points, and the points in the order that it has them. A voxel of `empty` is active without points. */
function makePoints(points: Vec3[], empty: Vec3[] = [], format: gpu.Format = 'u8'): { file: PicoVDBFile; sorted: Vec3[] } {
  type Node<T> = Map<number, T>;
  const roots = new Map<string, Node<Node<Node<Vec3[]>>>>();
  const enter = <K, V>(map: Map<K, V>, key: K, make: () => V) => map.get(key) ?? (map.set(key, make()), map.get(key)!);
  const at = (ijk: Vec3) => {
    const [upper, lower, leaf] = slotsOf(ijk);
    const root = enter(roots, ijk.map((v) => v & ~4095).join(), () => new Map());
    return enter(enter(enter(root, upper, () => new Map()), lower, () => new Map()), leaf, (): Vec3[] => []);
  };
  for (const point of points) at(voxelOf(point)).push(point);
  for (const ijk of empty) at(ijk);
  const inOrder = <T>(node: Node<T>) => [...node].sort(([a], [b]) => a - b);
  const putMasks = (node: Uint32Array, slots: number[], isLeaf = false) => {
    for (const slot of slots) {
      const word = 4 + (slot >> 5) * 3;
      if (!isLeaf) node[word] |= 1 << (slot & 31);
      node[word + 1] |= 1 << (slot & 31);
    }
    for (let word = 4, before = 0; word < node.length; word += 3) {
      node[word + 2] = isLeaf ? before : before << 16;
      before += popcount(node[word + 1]);
    }
    return [...node];
  };

  const [uppers, lowers, leaves, ends]: number[][] = [[], [], [], []];
  const sorted: Vec3[] = [];
  for (const root of roots.values()) {
    const upper = uppers.length / UPPER_U32;
    const node = new Uint32Array(UPPER_U32);
    node.set([lowers.length / LOWER_U32, 0, VALUES_START / 2 + ends.length]);
    uppers.push(...putMasks(node, [...root.keys()]));
    for (const [slot, region] of inOrder(root)) {
      const lower = lowers.length / LOWER_U32;
      const node = new Uint32Array(LOWER_U32);
      node.set([leaves.length / LEAF_U32, upper, VALUES_START / 2 + ends.length, slot]);
      lowers.push(...putMasks(node, [...region.keys()]));
      for (const [slot, voxels] of inOrder(region)) {
        const node = new Uint32Array(LEAF_U32);
        const first = sorted.length;
        node.set([first, lower, VALUES_START / 2 + ends.length, slot]);
        leaves.push(...putMasks(node, [...voxels.keys()], true));
        for (const [, own] of inOrder(voxels)) {
          sorted.push(...own);
          ends.push(sorted.length - first);
        }
      }
    }
  }
  const words = Math.ceil((VALUES_START + ends.length * 2) / 4);
  const largest = FORMAT_MAX[format];
  const values = new Uint8Array(Math.ceil((words + sorted.length * WORDS[format]) / 4) * 16);
  const positions = new { u8: Uint8Array, u16: Uint16Array, f16: Float16Array, f32: Float32Array }[format](values.buffer, words * 4);
  new Uint16Array(values.buffer).set(ends, VALUES_START / 2);
  sorted.forEach((point, i) => {
    const voxel = voxelOf(point);
    // Floats are stored as they are.
    positions.set(point.map((v, a) => (largest === 1 ? v - voxel[a] : Math.round((v - voxel[a] + 0.5) * largest))), i * 4);
  });
  const grid = { upperStart: 0, upperCount: roots.size, coarser: NONE, format: gpu.Format.cases.indexOf(format), boundsMin: [0, 0, 0], valueMin: largest === 1 ? 0 : -0.5, boundsMax: [1, 1, 1], valueScale: Math.fround(1 / largest), outside: 0, inside: 0, kind: gpu.Kind.cases.indexOf('points'), words };
  const keys = [...roots.keys()].flatMap((key) => rootKey(key.split(',').map(Number)));
  return { file: { names: ['dust'], grids: [grid], roots: new Uint32Array(keys), uppers: new Uint32Array(uppers), lowers: new Uint32Array(lowers), leaves: new Uint32Array(leaves), values, channels: [] }, sorted };
}

/** Voxels that are active without points. All but the last one are in leaves without any, before and after those with some. */
const EMPTY: Vec3[] = [[-300, 0, 0], [300, 300, 300], [0, 0, 1000], [131, 125, 14]];
/** Points in a few clumps, so that some voxels have many and some leaves have only a few voxels. */
function clumps(format?: gpu.Format): { file: PicoVDBFile; sorted: Vec3[] } {
  const random = mulberry32(3);
  const centers: Vec3[] = [[0, 0, 0], [-5000, 3, 700], [130, 127, -4], [131, 125, 9]];
  const points = centers.flatMap((center, i) => Array.from({ length: 400 }, () => center.map((v) => v + (random() - 0.5) * 6 * (i + 1)) as Vec3));
  return makePoints(points, EMPTY, format);
}

test.each(gpu.Format.cases)('points with positions of %s read back as written', async (format) => {
  const { file, sorted } = clumps(format);
  for (const compression of ['gzip', 'none'] as const) expect(await decodePicoVDB(await encodePicoVDB(file, { compression }))).toEqual(file);
  expect(pointsOf(file, 0)).toEqual({ firstLeaf: 0, leafCount: file.leaves.length / LEAF_U32, voxelCount: new Set([...sorted.map(voxelOf), ...EMPTY].map(String)).size, pointCount: sorted.length });
  const { file: none } = makePoints([], [], format);
  expect(pointsOf(await decodePicoVDB(await encodePicoVDB(none)), 0)).toEqual({ firstLeaf: 0, leafCount: 0, voxelCount: 0, pointCount: 0 });
});

test('each format of positions has one coding', async () => {
  // The channel of the positions is the one with 3 numbers, as planes.
  const bytes = await encodePicoVDB(clumps().file);
  const cases = { voxels: pvdb.Voxels.cases, formats: gpu.Format.cases, codings: pvdb.Coding.cases };
  const channel = [cases.voxels.indexOf('points'), cases.formats.indexOf('u8'), 3, cases.codings.indexOf('planes')];
  const at = bytes.findIndex((_, i) => i % 4 === 0 && channel.every((v, k) => bytes[i + k] === v));
  for (const [format, coding] of [['u8', 'delta'], ['u16', 'planes'], ['u16', 'raw'], ['f16', 'delta'], ['f32', 'planes']] as const) {
    const wrong = bytes.slice();
    wrong[at + 1] = cases.formats.indexOf(format);
    wrong[at + 3] = cases.codings.indexOf(coding);
    await expect(decodePicoVDB(wrong)).rejects.toThrow('three numbers per point');
  }
});

gpuTest('a stream has the points of its regions', async () => {
  const device = await requestDevice();
  for (const format of gpu.Format.cases) {
    const { file, sorted } = clumps(format);
    const range = memoryRange(await encodePicoVDB(file));
    const reader = await PicoVDBReader.open(range);
    const stream = await PicoVDBStream.open(device, range); // it loads the coarsest level, which is the only one
    const read = async (buffer: GPUBuffer) => readBackU32(device, buffer, buffer.size / 4);
    const [lowers, leaves, words] = [await read(stream.buffers.lowers), await read(stream.buffers.leaves), await read(stream.buffers.values)];
    const own = new Uint32Array(file.values.buffer, file.grids[0].words * 4);
    const size = WORDS[format];
    let [region, seen] = [0, 0];
    for (; region * LOWER_U32 < lowers.length; region++) {
      const [leafBase] = lowers.subarray(region * LOWER_U32);
      if (leafBase === NONE) continue;
      const [first] = leaves.subarray(leafBase * LEAF_U32);
      const { surface } = reader.regions[region];
      const before = reader.regions.slice(0, region).reduce((sum, { surface }) => sum + surface, 0);
      expect(words.slice(first * size, (first + surface) * size)).toEqual(own.slice(before * size, (before + surface) * size));
      seen += surface;
    }
    expect(seen).toBe(sorted.length);
    stream.destroy();
  }
});

test('points keep their channels', async () => {
  const { file, sorted } = clumps();
  const random = mulberry32(5);
  file.channels = (['u8', 'u16', 'f16', 'f32'] as const).flatMap((format) => [1, 3].map((components): PicoVDBChannel => {
    const data = Uint8Array.from({ length: sorted.length * components * { u8: 1, u16: 2, f16: 2, f32: 4 }[format] }, () => Math.floor(random() * 256));
    return { grid: 0, name: `${format}${components}`, on: 'points', format, components, min: -2, max: 3, data };
  }));
  expect(await decodePicoVDB(await encodePicoVDB(file))).toEqual(file);
  const [short] = file.channels;
  await expect(encodePicoVDB({ ...file, channels: [{ ...short, data: short.data.subarray(1) }] })).rejects.toThrow('too little data');
  await expect(encodePicoVDB({ ...file, channels: [{ ...short, name: 'position' }] })).rejects.toThrow("can't have a channel position");
  await expect(encodePicoVDB({ ...file, channels: [{ ...short, on: 'surface' }] })).rejects.toThrow('for surface');
});

test('the numbers of a channel as floats', () => {
  const channel = (format: gpu.Format, data: Uint8Array<ArrayBuffer>): PicoVDBChannel => ({ grid: 0, name: 'heat', on: 'points', format, components: 1, min: format[0] === 'f' ? 0 : -1, max: 1, data });
  const bytes = (array: Uint16Array<ArrayBuffer> | Float32Array<ArrayBuffer>) => new Uint8Array(array.buffer);
  expect([...channelFloats(channel('u8', new Uint8Array([0, 255, 51])))]).toEqual([-1, 1, Math.fround(-0.6)]);
  expect([...channelFloats(channel('u16', bytes(new Uint16Array([0, 65535, 13107]))))]).toEqual([-1, 1, Math.fround(-0.6)]);
  expect([...channelFloats(channel('f16', bytes(new Uint16Array([0x3c00, 0xc100]))))]).toEqual([1, -2.5]);
  expect([...channelFloats(channel('f32', bytes(new Float32Array([7, -0.25]))))]).toEqual([7, -0.25]);
});

test('points that end before they start are rejected, and points without positions', async () => {
  const { file } = clumps();
  const ends = new Uint16Array(file.values.buffer);
  const broken = { ...file, values: file.values.slice() };
  new Uint16Array(broken.values.buffer)[4] = ends[5] + 1;
  await expect(decodePicoVDB(await encodePicoVDB(broken))).rejects.toThrow('end before they start');
  await expect(encodePicoVDB({ ...file, grids: [{ ...file.grids[0], words: NONE }] })).rejects.toThrow('without positions');
});

test.skipIf(!wasm)('a grid of points is not a solid', async () => {
  expect(() => pointsOf({ ...clumps().file, grids: [{ ...clumps().file.grids[0], kind: 0 }] }, 0)).toThrow('no points');
  const bytes = await encodePicoVDB(clumps().file);
  const editor = await Editor.load();
  expect(() => editor.open(bytes)).toThrow("can't be edited");
});

const pointsWgsl = /* wgsl */ `
@group(0) @binding(0) var<storage> picovdb_grids: array<PicoVDBGrid>;
@group(0) @binding(1) var<storage> picovdb_roots: array<PicoVDBRoot>;
@group(0) @binding(2) var<storage> picovdb_uppers: array<PicoVDBUpper>;
@group(0) @binding(3) var<storage> picovdb_lowers: array<PicoVDBLower>;
@group(0) @binding(4) var<storage> picovdb_leaves: array<PicoVDBLeaf>;
@group(0) @binding(5) var<storage> picovdb_buffer: array<u32>;
@group(0) @binding(6) var<storage> voxels: array<vec4i>; // and how many leaves there are
@group(0) @binding(7) var<storage, read_write> results: array<vec4u>;
@group(0) @binding(8) var picovdb_leaps: texture_3d<u32>;
@group(0) @binding(9) var picovdb_bricks: texture_3d<f32>;
@group(0) @binding(10) var picovdb_sampler: sampler;

@compute @workgroup_size(64)
fn find_position(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= arrayLength(&results)) { return; }
    _ = &picovdb_uppers; // all arrays are bound
    let position = picovdbGetPointPosition(0u, 0u, u32(voxels[0].w), id.x);
    results[id.x] = vec4u(bitcast<vec3u>(position), 0u);
}

@compute @workgroup_size(64)
fn find_points(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= arrayLength(&results)) { return; }
    var acc: PicoVDBReadAccessor;
    picovdbReadAccessorInit(&acc, 0u);
    let found = picovdbReadAccessorGetLevelIndex(&acc, voxels[id.x].xyz);
    results[id.x] = vec4u(picovdbGetPoints(&acc, found.index), 0u, 0u);
}
`;

/** Runs an entry point of pointsWgsl for so many results. */
async function runPoints(file: PicoVDBFile, entryPoint: string, voxels: Vec3[], count: number): Promise<Uint32Array<ArrayBuffer>> {
  const device = await requestDevice();
  const kernels = new Kernels(device, 'points', picovdbWgsl + pointsWgsl);
  const results = uploadBuffer(device, new Uint32Array(count * 4));
  const encoder = device.createCommandEncoder();
  const pass = encoder.beginComputePass();
  const { leafCount } = pointsOf(file, 0);
  kernels.dispatch(pass, entryPoint, Math.ceil(count / 64), { ...uploadFile(device, file), 6: uploadBuffer(device, new Uint32Array(voxels.flatMap((ijk) => [...ijk, leafCount]))), 7: results });
  pass.end();
  device.queue.submit([encoder.finish()]);
  return readBackU32(device, results, count * 4);
}

/** A picture of 256² pixels from a distance of 10, where it is 8 voxels wide: the color of a pixel, whether it shows a ball, and how many pixels of the middle row do. */
async function drawPoints(file: PicoVDBFile, sample?: number) {
  const device = await requestDevice();
  const buffers = uploadFile(device, file);
  const renderer = await Renderer.create(device, 'rgba8unorm');
  renderer.setGrids(buffers, new PicoVDBTextures(device, buffers), await createPoints(renderer, file, 0, buffers));
  const target = device.createTexture({ format: 'rgba8unorm', size: [256, 256], usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
  renderer.setView(256, 256, { eye: [0, 0, 10], right: [0.4, 0, 0], up: [0, 0.4, 0], forward: [0, 0, -1], spread: 0.8 / 256, radius: 5, floor: -1, extinction: 0, toKey: [0, 0, 1], show: 'light', grids: [0, 1] });
  renderer.clear();
  if (sample === undefined) renderer.drawMoving();
  else renderer.addSamples(sample * renderer.rows, renderer.rows);
  renderer.show(target);
  const picture = await readTexture(device, target, 4);
  const color = (x: number, y: number) => [0, 8, 16].map((shift) => (picture.at(x, y, 0) >> shift) & 255);
  // Noise changes a color by up to one step. The background is #c9b8a8.
  const isBall = (x: number, y: number) => Math.abs(color(x, y)[0] - 0xc9) > 1;
  const width = (from: number, end: number) => Array.from({ length: end - from }, (_, i) => isBall(from + i, 128)).filter(Boolean).length;
  return { color, isBall, width };
}

// Each format, with how far it can put a position off in its voxel.
gpuTest.each([['u8', 0.5 / 255], ['u16', 0.5 / 65535], ['f16', 2 ** -13], ['f32', 0]] as const)('a shader finds where each point is, from %s', async (format, off) => {
  const { file, sorted } = clumps(format);
  const positions = new Float32Array((await runPoints(file, 'find_position', [[0, 0, 0]], sorted.length)).buffer);
  sorted.forEach((point, i) => point.forEach((v, a) => expect(Math.abs(positions[i * 4 + a] - v)).toBeLessThan(off + Math.max(Math.abs(v), 1) * 2 ** -22)));
});

gpuTest('a shader finds the points of each voxel', async () => {
  const { file, sorted } = clumps();
  const expected = new Map<string, [number, number]>();
  sorted.forEach((point, i) => {
    const own = expected.get(voxelOf(point).join());
    if (own) own[1]++;
    else expected.set(voxelOf(point).join(), [i, 1]);
  });
  const voxels = [...expected.keys()].map((key) => key.split(',').map(Number) as Vec3);
  const some = [...voxels, ...voxels.map(([x, y, z]) => [x + 3, y, z - 2] as Vec3), [300, 300, 300] as Vec3];
  const found = await runPoints(file, 'find_points', some, some.length);
  some.forEach((ijk, i) => {
    const [first, count] = expected.get(ijk.join()) ?? [found[i * 4], 0];
    expect([...found.subarray(i * 4, i * 4 + 2)]).toEqual([first, count]);
  });
});

gpuTest('the viewer draws points with their own color and radius', async () => {
  const { file } = makePoints([[0, 0, 0], [3, 0, 0]]);
  const floats = (name: string, components: number, numbers: number[]): PicoVDBChannel => ({ grid: 0, name, on: 'points', format: 'f32', components, min: 0, max: 1, data: new Uint8Array(new Float32Array(numbers).buffer) });
  file.channels = [floats('Cd', 3, [1, 0, 0, 0, 0, 1]), floats('pscale', 1, [1, 0.25])];
  const { color, width } = await drawPoints(file);
  // The one in the middle is red and has a radius of 1, the other one is blue and has 0.25.
  const [red, blue] = [color(128, 128), color(128 + 96, 128)];
  expect(red[0]).toBeGreaterThan(red[2] + 100);
  expect(blue[2]).toBeGreaterThan(blue[0] + 100);
  for (const [radius, from, end] of [[1, 0, 180], [0.25, 180, 256]]) {
    expect(Math.abs(width(from, end) - (radius / Math.sqrt(100 - radius * radius) / 0.4) * 256)).toBeLessThan(2.5);
  }
});

gpuTest('the viewer draws each point as a ball', async () => {
  // One point in each voxel, so the balls have a radius of 0.5.
  const { file } = makePoints([[0, 0, 0], [3, 0, 0]]);
  for (const sample of [undefined, 0]) {
    const { isBall, width } = await drawPoints(file, sample);
    // A ball with radius 0.5 at a distance of 10 is 0.5 / sqrt(10^2 - 0.5^2) wide on each side.
    expect(Math.abs(width(0, 180) - (0.5 / Math.sqrt(100 - 0.25) / 0.4) * 256)).toBeLessThan(2.5);
    expect(isBall(128 + 96, 128)).toBe(true); // 3 voxels to the right
    expect(isBall(128, 60)).toBe(false);
  }
});

gpuTest('the viewer draws more points than a frame has pixels', async () => {
  // Small balls in a long box on the left, and a large one on the right. A still picture draws them in two parts, and the large one is in the second.
  const random = mulberry32(5);
  const box = Array.from({ length: 1 << 20 }, () => [2 * random() - 3.5, 2 * random() - 1, -160 * random()] as Vec3); // a leaf has room for 65535
  const { file, sorted } = makePoints([...box, [2, 0, 0]]);
  expect(sorted.at(-1)).toEqual([2, 0, 0]);
  const radii = new Float32Array(sorted.length).fill(0.03);
  radii[sorted.length - 1] = 0.5;
  file.channels = [{ grid: 0, name: 'pscale', on: 'points', format: 'f32', components: 1, min: 0, max: 1, data: new Uint8Array(radii.buffer) }];
  const still = await drawPoints(file, 0);
  expect(still.isBall(128 + 64, 128)).toBe(true);
  // A frame while something moves has fewer points, and still no gaps.
  for (const { isBall, width } of [still, await drawPoints(file)]) {
    expect(width(36, 72)).toBeGreaterThan(32); // a ball can have the color of the background
    expect(isBall(48, 60)).toBe(false);
  }
});
