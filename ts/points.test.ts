// Grids of points: their file, and the shader functions that find points.
import { expect, test } from 'bun:test';
import { Editor, sphere, type Vec3 } from './edit.ts';
import * as gpu from './gen/gpu.ts';
import { uploadBuffer } from './gpu/device.ts';
import { Kernels } from './gpu/kernels.ts';
import { hasWebGPU, makeFile, mulberry32, readBackU32, readTexture, requestDevice, uploadFile, wasm } from './gpu/test_util.ts';
import { LEAF_U32, LOWER_U32, NONE, UPPER_U32, VALUES_START, decodePicoVDB, encodePicoVDB, pointsOf, popcount, rootKey, type PicoVDBFile } from './picovdb.ts';
import { picovdbWgsl } from './shaders.ts';
import { PicoVDBTextures } from './gpu/textures.ts';
import { createPoints } from '../viewer/points.ts';
import { Renderer } from '../viewer/renderer.ts';

const gpuTest = test.skipIf(!(await hasWebGPU()));

/** The voxel that a point is in. It reaches half a voxel to each side of its sample. */
const voxelOf = (point: Vec3) => point.map((v) => Math.floor(v + 0.5)) as Vec3;
/** The slots of a voxel in its upper node, lower node and leaf. */
const slotsOf = ([x, y, z]: Vec3) => [[7, 31, 5], [3, 15, 4], [0, 7, 3]].map(([shift, mask, bits]) => (((x >> shift) & mask) << (2 * bits)) | (((y >> shift) & mask) << bits) | ((z >> shift) & mask));

/** The arrays of a grid of points, and the points in the order that it has them. A voxel of `empty` is active without points. */
function makePoints(points: Vec3[], empty: Vec3[] = []): { file: PicoVDBFile; sorted: Vec3[] } {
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
  const colors = Math.ceil((VALUES_START + ends.length * 2) / 4);
  const values = new Uint8Array(Math.ceil((colors + sorted.length) / 4) * 16);
  new Uint16Array(values.buffer).set(ends, VALUES_START / 2);
  sorted.forEach((point, i) => {
    const voxel = voxelOf(point);
    values.set(point.map((v, a) => Math.round((v - voxel[a] + 0.5) * 255)), (colors + i) * 4);
  });
  const grid = { upperStart: 0, upperCount: roots.size, coarser: NONE, format: gpu.Format.cases.indexOf('u16'), boundsMin: [0, 0, 0], valueMin: 0, boundsMax: [1, 1, 1], valueScale: 1, outside: 0, inside: 0, kind: gpu.Kind.cases.indexOf('points'), colors };
  const keys = [...roots.keys()].flatMap((key) => rootKey(key.split(',').map(Number)));
  return { file: { names: ['dust'], grids: [grid], roots: new Uint32Array(keys), uppers: new Uint32Array(uppers), lowers: new Uint32Array(lowers), leaves: new Uint32Array(leaves), values }, sorted };
}

/** Voxels that are active without points. All but the last one are in leaves without any, before and after those with some. */
const EMPTY: Vec3[] = [[-300, 0, 0], [300, 300, 300], [0, 0, 1000], [131, 125, 14]];
/** Points in a few clumps, so that some voxels have many and some leaves have only a few voxels. */
function clumps(): { file: PicoVDBFile; sorted: Vec3[] } {
  const random = mulberry32(3);
  const centers: Vec3[] = [[0, 0, 0], [-5000, 3, 700], [130, 127, -4], [131, 125, 9]];
  const points = centers.flatMap((center, i) => Array.from({ length: 400 }, () => center.map((v) => v + (random() - 0.5) * 6 * (i + 1)) as Vec3));
  return makePoints(points, EMPTY);
}

test('points read back as written', async () => {
  const { file, sorted } = clumps();
  for (const compression of ['gzip', 'none'] as const) expect(await decodePicoVDB(await encodePicoVDB(file, { compression }))).toEqual(file);
  expect(pointsOf(file, 0)).toEqual({ firstLeaf: 0, leafCount: file.leaves.length / LEAF_U32, voxelCount: new Set([...sorted.map(voxelOf), ...EMPTY].map(String)).size, pointCount: sorted.length });
  const { file: none } = makePoints([]);
  expect(pointsOf(await decodePicoVDB(await encodePicoVDB(none)), 0)).toEqual({ firstLeaf: 0, leafCount: 0, voxelCount: 0, pointCount: 0 });
});

test('points that end before they start are rejected, and points without positions', async () => {
  const { file } = clumps();
  const ends = new Uint16Array(file.values.buffer);
  const broken = { ...file, values: file.values.slice() };
  new Uint16Array(broken.values.buffer)[4] = ends[5] + 1;
  await expect(decodePicoVDB(await encodePicoVDB(broken))).rejects.toThrow('end before they start');
  await expect(encodePicoVDB({ ...file, grids: [{ ...file.grids[0], colors: NONE }] })).rejects.toThrow('without positions');
});

test.skipIf(!wasm)('a grid of points is not a solid', async () => {
  expect(() => pointsOf({ ...clumps().file, grids: [{ ...clumps().file.grids[0], kind: 0 }] }, 0)).toThrow('no points');
  const bytes = await encodePicoVDB(clumps().file);
  const editor = await Editor.load();
  expect(() => editor.open(bytes)).toThrow("can't be edited");
  const solid = await makeFile((model) => model.union(sphere([0, 0, 0], 5)));
  expect(() => pointsOf(solid, 0)).toThrow('no points');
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

gpuTest('a shader finds where each point is', async () => {
  const { file, sorted } = clumps();
  const positions = new Float32Array((await runPoints(file, 'find_position', [[0, 0, 0]], sorted.length)).buffer);
  sorted.forEach((point, i) => point.forEach((v, a) => expect(Math.abs(positions[i * 4 + a] - v)).toBeLessThan(0.5 / 255 + 5000 * 2 ** -23)));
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

gpuTest('the viewer draws each point as a ball that hides those behind it', async () => {
  // One point in each voxel, so the balls have a radius of 0.5. The second one is behind the first.
  const { file } = makePoints([[0, 0, 0], [0, 0, -5], [3, 0, 0]]);
  const device = await requestDevice();
  const buffers = uploadFile(device, file);
  const renderer = await Renderer.create(device, 'rgba8unorm');
  renderer.setGrids(buffers, new PicoVDBTextures(device, buffers), await createPoints(renderer, file, 0, buffers));
  const size = 256;
  const target = device.createTexture({ format: 'rgba8unorm', size: [size, size], usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
  // From a distance of 10, the picture is 8 voxels wide at the first point.
  const view = { eye: [0, 0, 10], right: [0.4, 0, 0], up: [0, 0.4, 0], forward: [0, 0, -1], spread: 0.8 / size, radius: 5, floor: -1, extinction: 0, toKey: [0, 0, 1], show: 'light', grids: [0, 1] } as const;
  for (const sample of [undefined, 0]) {
    renderer.setView(size, size, { ...view, eye: [...view.eye], right: [...view.right], up: [...view.up], forward: [...view.forward], toKey: [...view.toKey], grids: [0, 1] });
    renderer.clear();
    if (sample === undefined) renderer.drawMoving();
    else renderer.addSamples(sample, 1);
    renderer.show(target);
    const picture = await readTexture(device, target, 4);
    // Noise changes a color by up to one step. The background is #c9b8a8.
    const isBall = (x: number, y: number) => Math.abs((picture.at(x, y, 0) & 255) - 0xc9) > 1;
    const width = (from: number, end: number) => Array.from({ length: end - from }, (_, i) => isBall(from + i, 128)).filter(Boolean).length;
    // A ball with radius 0.5 at a distance of 10 is 0.5 / sqrt(10^2 - 0.5^2) wide on each side.
    const expected = (0.5 / Math.sqrt(100 - 0.25) / 0.4) * size;
    expect(Math.abs(width(0, 180) - expected)).toBeLessThan(2.5);
    expect(isBall(128 + 96, 128)).toBe(true); // 3 voxels to the right
    expect(isBall(128, 60)).toBe(false);
  }
});
