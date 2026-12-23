// The renderer library, wgsl/picovdb.wgsl: value lookups and ray hits in
// files, as a renderer binds them.
import { expect, test } from 'bun:test';
import { hasWebGPU, requestDevice } from './gpu/device.ts';
import { Space, color, sphere, type Solid } from './model.ts';
import { FORMATS, intersectCells, joinFiles, joinLevels, mulberry32, storedAs, traceRays, uploadFile, type Ray } from './gpu/test_util.ts';
import { decodePicoVDB, encodePicoVDB, type PicoVDBFile } from './picovdb.ts';

const gpu = await hasWebGPU();

const X: Ray['dir'] = [1, 0, 0];
/** Traces rays through the grids of a file. */
const trace = (device: GPUDevice, file: PicoVDBFile, rays: Ray[]) => traceRays(device, uploadFile(device, file), rays);
const fileOf = async (solid: Solid) => decodePicoVDB(await solid.toPvdb());

test.skipIf(!gpu)('rays hit a sphere at its surface, within their range', async () => {
  const space = new Space(await requestDevice());
  const c: Ray['origin'] = [100, 100, 100];
  using ball = await space.solid(sphere(c, 20));
  const from: Ray['origin'] = [40, 100.5, 100.5];
  const [hit, short, shorter, miss, behind, inside] = await trace(space.device, await fileOf(ball), [
    { origin: from, dir: X, tmin: 0, tmax: 1000 },
    { origin: from, dir: X, tmin: 0, tmax: 40 }, // ends between the bounding box and the surface
    { origin: from, dir: X, tmin: 0, tmax: 5 }, // ends before the bounding box
    { origin: [40, 130, 100], dir: X, tmin: 0, tmax: 1000 },
    { origin: [160, 100, 100], dir: X, tmin: 0, tmax: 1000 },
    { origin: c, dir: X, tmin: 0, tmax: 1000 },
  ]);
  const expected = 100 - Math.sqrt(400 - 0.5) - 40;
  expect(Math.abs(hit.distance - expected)).toBeLessThan(0.02);
  for (const r of [short, shorter, miss, behind]) expect(r.distance).toBe(-1);
  expect(hit.value).toBe(3);
  expect(inside.value).toBe(-3);
});

test.skipIf(!gpu)('rays hit curved cells whose cubic term is only rounding', async () => {
  const random = mulberry32(5);
  const some = () => random() * 2 - 1;
  const cells = [];
  const expected: number[] = [];
  while (cells.length < 100_000) {
    // Without a term in xyz the distance is a quadratic along a ray.
    const [a, b, c, d, e, f, g] = Array.from({ length: 7 }, some);
    const distance = (x: number, y: number, z: number) => a + b * x + c * y + d * z + e * x * y + f * y * z + g * x * z;
    const way = [some(), some(), some()];
    const dir = way.map((v) => v / Math.hypot(...way)) as Ray['dir'];
    const origin = [random(), random(), random()] as Ray['origin'];
    const tmax = Math.min(...dir.map((v, axis) => ((v > 0 ? 1 : 0) - origin[axis]) / v));
    const at = (t: number) => distance(origin[0] + dir[0] * t, origin[1] + dir[1] * t, origin[2] + dir[2] * t);
    const slope = (at(1) - at(-1)) / 2;
    const bend = (at(1) + at(-1)) / 2 - at(0);
    const turn = -slope / (2 * bend);
    // Rounding decides whether a ray hits that only just touches the surface.
    if (at(0) < 0.01 || [tmax, turn].some((t) => Math.abs(at(t)) < 0.01)) continue;
    const half = Math.sqrt(slope * slope - 4 * bend * at(0)) / (2 * Math.abs(bend));
    expected.push([turn - half, turn + half].find((t) => t > 0 && t < tmax) ?? -1);
    cells.push({ origin, dir, tmax, corners: [0, 1, 2, 3, 4, 5, 6, 7].map((n) => distance(n >> 2, (n >> 1) & 1, n & 1)) });
  }
  const found = await intersectCells(await requestDevice(), cells);
  expect(expected.filter((t, i) => t < 0 !== found[i] < 0)).toEqual([]);
  // A few steps of Newton leave this much where a ray is nearly along the surface.
  expect(Math.max(...expected.map((t, i) => Math.abs(t - found[i])))).toBeLessThan(0.05);
});

test.skipIf(!gpu)('unused roots are not tiles', async () => {
  const space = new Space(await requestDevice());
  // One upper node away from the origin. The spare root has key 0, the key
  // of the tile at the origin.
  using ball = await space.solid(sphere([5000, 100, 100], 20));
  const file = await fileOf(ball);
  expect(file.grids[0].upperCount).toBe(1);
  // The same offsets inside the tile at the origin are empty.
  const [there, here] = await trace(space.device, { ...file, roots: new Uint32Array([...file.roots, 0, 0]) }, [
    { origin: [5000, 100, 100], dir: X, tmin: 0, tmax: 1 },
    { origin: [5000 - 4096, 100, 100], dir: X, tmin: 0, tmax: 1 },
  ]);
  expect(there.value).toBe(-3);
  expect(here.value).toBe(3);
});

test.skipIf(!gpu)('every format and every grid of a file reads the same', async () => {
  const space = new Space(await requestDevice());
  using ball = await space.solid(sphere([100, 100, 100], 20));
  using other = await space.solid(sphere([5000, 100, 100], 12));
  const [a, b] = [await fileOf(ball), await fileOf(other)];
  const ray = (x: number, grid: number): Ray => ({ origin: [x, 100.5, 100.5], dir: X, tmin: 0, tmax: 1000, grid });
  for (const format of FORMATS) {
    const file = await decodePicoVDB(await encodePicoVDB(joinFiles(a, storedAs(b, format))));
    const [first, second, wrong, value] = await trace(space.device, file, [ray(40, 0), ray(4950, 1), ray(40, 1), { ...ray(5013, 1), origin: [5013, 100, 100] }]);
    const step = { u8: 6 / 255, u16: 1e-3, f16: 2e-3, f32: 1e-3 }[format];
    expect(Math.abs(first.distance - (60 - Math.sqrt(400 - 0.5)))).toBeLessThan(0.02);
    expect(Math.abs(second.distance - (50 - Math.sqrt(144 - 0.5)))).toBeLessThan(0.02 + step);
    expect(wrong.distance).toBe(-1);
    expect(Math.abs(value.value - 1)).toBeLessThan(step);
  }
});

test.skipIf(!gpu)('a pixel reads the coarsest level whose voxels fit in it', async () => {
  const space = new Space(await requestDevice());
  using full = await space.solid(sphere([100, 100, 100], 40));
  using half = await space.solid(sphere([50, 50, 50], 20));
  using quarter = await space.solid(sphere([25, 25, 25], 10));
  const file = joinLevels([await fileOf(full), await fileOf(half), await fileOf(quarter)]);
  const ray: Ray = { origin: [20, 100, 100], dir: X, tmin: 0, tmax: 100 };
  const hits = await trace(space.device, file, [0, 1.9, 2, 3.9, 4, 1000].map((width) => ({ ...ray, width })));
  expect(hits.map((h) => h.grid)).toEqual([0, 0, 1, 1, 2, 2]);
  // The distance is the same on every level, in voxels of the full resolution.
  for (const h of hits) expect(Math.abs(h.distance - 40)).toBeLessThan(0.05);
  // A pixel that widens along the ray is 40 spreads wide at the surface. The
  // start of the voxel is close enough then.
  const wide = await trace(space.device, file, [0.049, 0.051, 0.099, 0.101].map((spread) => ({ ...ray, spread })));
  expect(wide.map((h) => h.grid)).toEqual([0, 1, 1, 2]);
  for (const h of wide) expect(Math.abs(h.distance - 40)).toBeLessThan([1, 2, 4][h.grid] + 0.05);
});

test.skipIf(!gpu)('a hit reads the paint around it', async () => {
  // Red below x = 100 and green above, with the light of 0.2 and 0.6.
  const paints = `fn halves(p: vec3f, n: vec3f) -> vec4f { return select(vec4f(0.0, 0.6, 0.0, 1.0), vec4f(0.2, 0.0, 0.0, 0.5), floor(p.x) < 100.0); }`;
  const space = new Space(await requestDevice(), { paints });
  using ball = await space.solid(sphere([100, 100, 100], 40));
  using halves = await ball.paint({ fn: 'halves' });
  using white = await space.solid(sphere([100, 100, 100], 30)).paint(color([1, 1, 1]));
  // Painted and bare grids in one file, so that each finds its own colors.
  const file = await decodePicoVDB(await encodePicoVDB(joinFiles(joinFiles(await fileOf(white), await fileOf(ball)), storedAs(await fileOf(halves), 'u8'))));
  const down = (x: number, grid: number): Ray => ({ origin: [x, 200, 100.5], dir: [0, -1, 0], tmin: 0, tmax: 1000, grid });
  const [whiteHit, bareHit, red, green, middle, near] = await trace(space.device, file, [down(90, 0), down(90, 1), down(80, 2), down(120, 2), down(100, 2), down(100.25, 2)]);
  const close = (a: number[], b: number[]) => a.forEach((v, i) => expect(Math.abs(v - b[i])).toBeLessThan(0.01));
  for (const h of [whiteHit, bareHit, red]) expect(h.distance).toBeGreaterThan(0);
  close(whiteHit.paint, [1, 1, 1, 1]);
  expect(bareHit.paint).toEqual([0, 0, 0, 0]);
  close(red.paint, [0.2, 0, 0, 0.5]);
  close(green.paint, [0, 0.6, 0, 1]);
  // Between two voxels the light blends. The thinner paint counts for less.
  close(middle.paint, [(0.2 * 0.5) / 1.5, 0.6 / 1.5, 0, 0.75]);
  close(near.paint, [(0.2 * 0.5 * 0.25) / 0.875, (0.6 * 0.75) / 0.875, 0, 0.875]);
});
