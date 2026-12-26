// The fog march of the renderer library: what a ray adds up in density grids,
// against the integral of a ball of fog.
import { expect, test } from 'bun:test';
import { box, sphere } from './edit.ts';
import { asFog, hasWebGPU, joinFiles, joinLevels, makeFile, marchColors, marchRays, mulberry32, requestDevice, uploadFile, wasm, type Ray } from './gpu/test_util.ts';
import { PicoVDBTextures } from './gpu/textures.ts';
import { NONE, decodePicoVDB, encodePicoVDB, memoryRange, type Format, type PicoVDBFile } from './picovdb.ts';
import { PicoVDBStream } from './stream.ts';

const gpu = wasm && (await hasWebGPU());

type P = [number, number, number];
const C: P = [100, 90, 110];
const R = 50;
const SCALES = [1, 2, 4];

/** The levels of a ball as distances. The full resolution is in 8 regions. */
const balls: PicoVDBFile[] = [];
const makeBall = (scale: number, format?: Format) => makeFile((model) => model.union(sphere(C.map((v) => v / scale) as P, R / scale)), format, 'ball');
if (gpu) for (const scale of SCALES) balls.push(await makeBall(scale));
/** How far the fog along a ray may be off, in voxels with density 1. Samples have 8 bits and are up to a voxel apart. */
const TOLERANCE = 0.03;
const fogFile = () => asFog(joinLevels(balls));

/** The buffers and textures of a file, as marchRays takes them. */
function upload(device: GPUDevice, file: PicoVDBFile): [GPUBuffer[], PicoVDBTextures] {
  const arrays = uploadFile(device, file);
  return [arrays, PicoVDBTextures.fromFile(device, arrays, file)];
}

/** The density of a voxel of a level. */
function density(x: number, y: number, z: number, scale: number): number {
  const distance = Math.hypot(x - C[0] / scale, y - C[1] / scale, z - C[2] / scale) - R / scale;
  return Math.min(Math.max(0.5 - distance / 6, 0), 1);
}

/**
 * The density of all of an 8³ node where it is constant. Such a node has no
 * leaf, and the march crosses it in one step. NaN where it is not.
 */
const constants = new Map<number, number>();
function constantOf(i: number, j: number, k: number, scale: number): number {
  const key = (((i * 64 + j) * 64 + k) * 8 + scale);
  let value = constants.get(key);
  if (value === undefined) {
    value = density(i * 8, j * 8, k * 8, scale);
    for (let n = 0; n < 512; n++) if (density(i * 8 + (n >> 6), j * 8 + ((n >> 3) & 7), k * 8 + (n & 7), scale) !== value) value = NaN;
    constants.set(key, value);
  }
  return value;
}

/** The fog of a level along part of a ray, from many samples. Each is linear between the voxels around it. */
function integral({ origin, dir }: Ray, tmin: number, tmax: number, scale = 1): number {
  // Only where the ball is.
  const middle = C.reduce((n, v, a) => n + (v - origin[a]) * dir[a], 0);
  const start = Math.max(tmin, middle - R - 8 * scale);
  const end = Math.min(tmax, middle + R + 8 * scale);
  const count = Math.ceil((end - start) * 20);
  let sum = 0;
  for (let n = 0; n < count; n++) {
    const t = start + ((n + 0.5) * (end - start)) / count;
    const [x, y, z] = origin.map((v, a) => (v + dir[a] * t) / scale);
    const [i, j, k] = [Math.floor(x), Math.floor(y), Math.floor(z)];
    const constant = constantOf(i >> 3, j >> 3, k >> 3, scale);
    if (!Number.isNaN(constant)) {
      sum += constant;
      continue;
    }
    const alongZ = (i: number, j: number) => density(i, j, k, scale) * (1 - z + k) + density(i, j, k + 1, scale) * (z - k);
    const alongY = (i: number) => alongZ(i, j) * (1 - y + j) + alongZ(i, j + 1) * (y - j);
    sum += alongY(i) * (1 - x + i) + alongY(i + 1) * (x - i);
  }
  return count > 0 ? (sum * (end - start)) / count : 0;
}

/** Rays through the ball and past it: some along an axis, some that start inside, and some that end there. */
function randomRays(count: number, seed: number): Ray[] {
  const random = mulberry32(seed);
  const near = (r: number) => C.map((v) => v + (random() * 2 - 1) * r) as P;
  return Array.from({ length: count }, (_, i) => {
    const to = near(R);
    let dir = near(1).map((v, a) => v - C[a]);
    if (i % 5 === 0) dir = [0, 1, 2].map((a) => (a === (i / 5) % 3 ? (i % 2) * 2 - 1 : 0));
    const length = Math.hypot(...dir);
    dir = dir.map((v) => v / length);
    const back = i % 3 === 0 ? 0 : 150;
    return { origin: to.map((v, a) => v - dir[a] * back) as P, dir: dir as P, tmin: i % 4 === 0 ? random() * 20 : 0, tmax: i % 7 === 0 ? 20 + random() * 180 : 1e6 };
  });
}

test.skipIf(!gpu)('fog adds up to the integral of its density, in every format', async () => {
  const device = await requestDevice();
  const rays = randomRays(400, 1);
  const expected = rays.map((ray) => integral(ray, ray.tmin, ray.tmax));
  expect(expected.filter((v) => v > 10).length).toBeGreaterThan(200);
  expect(expected.filter((v) => v === 0).length).toBeGreaterThan(0);
  // Fog can be in any unit, so densities may be tiny or huge. A sample holds 0.8 times a power of 2 exactly, as 204 / 255.
  for (const [format, maxDensity] of [['u8', 1], ['u16', 0.8 * 2 ** -80], ['f16', 0.8 * 2 ** 66], ['f32', 1]] as const) {
    const file = await decodePicoVDB(await encodePicoVDB(asFog(await makeBall(1, format), maxDensity)));
    const marches = await marchRays(device, ...upload(device, file), rays);
    marches.forEach(({ depth, isInOrder }, i) => {
      if (!(Math.abs(depth / maxDensity - expected[i]) < TOLERANCE)) throw new Error(`${format}, ray ${i}: ${depth} is not ${expected[i]}`);
      if (!isInOrder) throw new Error(`${format}, ray ${i}: the parts are not in order`);
    });
  }
});

test.skipIf(!gpu)('a pixel reads the fog of the coarsest level whose voxels fit in it', async () => {
  const device = await requestDevice();
  const arrays = upload(device, fogFile());
  const rays = randomRays(100, 2);
  for (const [width, level] of [[0, 0], [1.9, 0], [2, 1], [3.9, 1], [4, 2], [1000, 2]]) {
    const marches = await marchRays(device, ...arrays, rays.map((ray) => ({ ...ray, width })));
    marches.forEach(({ depth }, i) => {
      const expected = integral(rays[i], rays[i].tmin, rays[i].tmax, SCALES[level]);
      if (!(Math.abs(depth - expected) < TOLERANCE * SCALES[level])) throw new Error(`width ${width}, ray ${i}: ${depth} is not ${expected}`);
    });
  }
  // A pixel that widens along the ray fits the second level at one distance and the third at another.
  const spread = 0.025;
  const [second, third] = [2 / spread, 4 / spread];
  const marches = await marchRays(device, ...arrays, rays.map((ray) => ({ ...ray, spread })));
  marches.forEach(({ depth, isInOrder }, i) => {
    const { tmin, tmax } = rays[i];
    const parts = [[tmin, second], [second, third], [third, tmax]].map(([from, to], level) => integral(rays[i], Math.max(from, tmin), Math.min(to, tmax), SCALES[level]));
    const expected = parts.reduce((n, v) => n + v, 0);
    if (!(Math.abs(depth - expected) < TOLERANCE * SCALES[2])) throw new Error(`ray ${i}: ${depth} is not ${expected}, ${parts}`);
    if (!isInOrder) throw new Error(`ray ${i}: the parts are not in order`);
  });
});

test.skipIf(!gpu)('three more grids give fog a color', async () => {
  const device = await requestDevice();
  // The trees of the colors differ from that of the ball. Red has all of the ball in its fog, green
  // is part of it and part outside, with numbers over 1, and blue is somewhere else.
  const shapes = [[box(C, [R + 10, R + 10, R + 10]), 1], [sphere([C[0] + 60, C[1], C[2]], R), 20], [sphere([C[0], C[1] + 900, C[2]], 20), 1]] as const;
  const colors = await Promise.all(shapes.map(async ([shape, most]) => asFog(await makeFile((model) => model.union(shape), 'u8'), most)));
  const file = [asFog(balls[0]), ...colors].reduce(joinFiles);
  const rays = randomRays(300, 4);
  const marches = await marchColors(device, ...upload(device, file), rays);
  let greens = 0;
  marches.forEach(({ light, fresh, isDone }, i) => {
    if (!isDone) throw new Error(`ray ${i} did not end`);
    const depth = integral(rays[i], rays[i].tmin, rays[i].tmax);
    if (!(Math.abs(light[0] - depth) < TOLERANCE)) throw new Error(`ray ${i}: ${light[0]} is not ${depth}`);
    light.forEach((v, c) => {
      if (!(Math.abs(v - fresh[c]) < 1e-3 * (1 + depth))) throw new Error(`ray ${i}, color ${c}: ${v} is not ${fresh[c]}`);
    });
    expect(light[2]).toBe(0);
    if (light[1] > 20) greens++;
  });
  expect(greens).toBeGreaterThan(50);
  expect(greens).toBeLessThan(290);
});

test.skipIf(!gpu)('the depth stops at its limit', async () => {
  const device = await requestDevice();
  const through: Ray = { origin: [0, 90, 110], dir: [1, 0, 0], tmin: 0, tmax: 1e6 };
  const [all, some] = await marchRays(device, ...upload(device, asFog(balls[0])), [through, { ...through, limit: 30 }]);
  expect(all.limited).toBe(all.depth);
  // It stops after the part that goes over the limit, which adds at most 8.
  expect(some.limited).toBeGreaterThanOrEqual(30);
  expect(some.limited).toBeLessThan(39);
});

test.skipIf(!gpu)('every ray ends', async () => {
  const device = await requestDevice();
  const ray: Ray = { origin: C, dir: [1, 0, 0], tmin: 0, tmax: 1e6 };
  const NaNs: P = [NaN, NaN, NaN];
  const odd = [{ dir: NaNs }, { origin: NaNs }, { dir: [0, 0, 0] as P }, { tmin: 5, tmax: 5 }, { tmin: 50, tmax: 5 }, { origin: [-1e7, 90, 110] as P, tmax: 1e8 }];
  const marches = await marchRays(device, ...upload(device, fogFile()), odd.map((part) => ({ ...ray, ...part })));
  // The results of a ray that doesn't end stay zero.
  expect(marches.map(({ isInOrder }) => isInOrder)).toEqual(odd.map(() => true));
  expect(marches[5].depth).toBeGreaterThan(90);
});

test.skipIf(!gpu)('fog that is not loaded is that of the next coarser level', async () => {
  const device = await requestDevice();
  const stream = await PicoVDBStream.open(device, memoryRange(await encodePicoVDB(fogFile())));
  const rays = randomRays(300, 3);
  const check = async (what: string, isRight: (depth: number, i: number) => boolean) => {
    (await marchRays(device, Object.values(stream.buffers), stream.textures, rays)).forEach(({ depth, isInOrder }, i) => {
      if (!isRight(depth, i) || !isInOrder) throw new Error(`${what}, ray ${i}: ${depth}, in order: ${isInOrder}`);
    });
  };
  expect(stream.grids.map(({ coarser }) => coarser)).toEqual([1, 2, NONE]);
  // A coarser level has a wider edge. It stands in only within the bounds of the finer ones, which are known.
  const byLevel = SCALES.map((scale, level) => rays.map((ray) => {
    let [start, end] = [ray.tmin, ray.tmax];
    stream.grids.slice(0, level + 1).forEach(({ boundsMin, boundsMax }, i) => ray.dir.forEach((d, a) => {
      const sides = [boundsMin[a] - 1, boundsMax[a] + 1].map((v) => (v * SCALES[i] - ray.origin[a]) / d);
      start = Math.max(start, Math.min(...sides));
      end = Math.min(end, Math.max(...sides));
    }));
    return integral(ray, start, end, scale);
  }));
  await check('only the coarsest', (depth, i) => Math.abs(depth - byLevel[2][i]) < TOLERANCE * SCALES[2]);
  // Half of the regions, so that rays go from one level to the next and back.
  // The last voxels of these need corners from regions that aren't loaded.
  stream.update([{ eye: C, spread: 0, width: 1, planes: [[-1, 0, 0, 126]] }]);
  await stream.settled();
  expect(stream.status.loaded).toBeLessThan(stream.status.total);
  const [low, high] = [Math.min, Math.max].map((pick) => rays.map((_, i) => pick(...byLevel.map((depths) => depths[i]))));
  await check('a part', (depth, i) => depth > low[i] - 2 && depth < high[i] + 2);
  stream.update([{ eye: C, spread: 0, width: 1 }]);
  await stream.settled();
  expect(stream.status.loaded).toBe(stream.status.total);
  await check('all', (depth, i) => Math.abs(depth - byLevel[0][i]) < TOLERANCE);
  stream.destroy();
});
