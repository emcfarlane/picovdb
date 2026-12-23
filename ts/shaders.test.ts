// The renderer library, wgsl/picovdb.wgsl: value lookups and ray hits in
// files, as a renderer binds them.
import { expect, test } from 'bun:test';
import { hasWebGPU, requestDevice } from './gpu/device.ts';
import { Space, box, color, sphere, type Solid } from './model.ts';
import { FORMATS, intersectCells, joinFiles, joinLevels, mulberry32, storedAs, traceRays, uploadFile, type Ray } from './gpu/test_util.ts';
import { LOWER_U32, NONE, decodePicoVDB, encodePicoVDB, type PicoVDBFile } from './picovdb.ts';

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

test.skipIf(!gpu)('normals are smooth where a voxel is wider than a few pixels', async () => {
  const space = new Space(await requestDevice());
  const c: Ray['origin'] = [100, 100, 100];
  using ball = await space.solid(sphere(c, 8));
  const file = await fileOf(ball);
  // Next to each other over several voxels, from outside to near the middle of the ball.
  const rays = Array.from({ length: 1000 }, (_, i): Ray => ({ origin: [50, 100.3 + i * 0.006, 98.7 + i * 0.002], dir: X, tmin: 0, tmax: 100 }));
  const degrees = (a: number[], b: number[]) => (Math.acos(Math.min(1, a.reduce((n, v, axis) => n + v * b[axis], 0))) * 180) / Math.PI;
  /** The largest error of the normals, and the largest turn from one ray to the next. */
  const measure = async (width: number, key: 'normal' | 'smooth') => {
    const hits = await trace(space.device, file, rays.map((ray) => ({ ...ray, width })));
    const normals = hits.map((hit) => hit[key]);
    const errors = hits.map((hit, i) => {
      const out = rays[i].origin.map((v, axis) => v + rays[i].dir[axis] * hit.distance - c[axis]);
      return degrees(normals[i], out.map((v) => v / Math.hypot(...out)));
    });
    return { error: Math.max(...errors), turn: Math.max(...normals.slice(1).map((n, i) => degrees(n, normals[i]))) };
  };
  const single = await measure(0, 'normal');
  expect(single.error).toBeGreaterThan(3);
  expect(single.turn).toBeGreaterThan(3);
  for (const width of [0, 0.25]) {
    const smooth = await measure(width, 'smooth');
    expect(smooth.error).toBeLessThan(0.2);
    expect(smooth.turn).toBeLessThan(0.2);
  }
  // It fades to the normal of one voxel.
  const [half, wide] = [await measure(0.375, 'smooth'), await measure(0.5, 'smooth')];
  expect(Math.abs(half.error - single.error / 2)).toBeLessThan(0.3);
  expect(Math.abs(wide.error - single.error)).toBeLessThan(0.1);
});

/** A file without the regions of these lower nodes, as if they were not loaded. */
function unload(file: PicoVDBFile, nodes: number[]): PicoVDBFile {
  const lowers = new Uint32Array(file.lowers);
  for (const node of nodes) {
    lowers[node * LOWER_U32] = NONE;
    for (let word = 4; word < LOWER_U32; word += 3) lowers.set([0, 0xffffffff], node * LOWER_U32 + word);
  }
  return { ...file, lowers };
}

test.skipIf(!gpu)('normals fade with the distance, in voxels of the level that was hit', async () => {
  const space = new Space(await requestDevice());
  using full = await space.solid(sphere([60, 60, 60], 16));
  using half = await space.solid(sphere([30, 30, 30], 8));
  const file = joinLevels([await fileOf(full), await fileOf(half)]);
  expect(file.lowers.length).toBe(2 * LOWER_U32);
  const close = (a: number[], b: number[], within: number) => a.forEach((v, i) => expect(Math.abs(v - b[i])).toBeLessThan(within));
  const ray: Ray = { origin: [10, 65.3, 57.1], dir: X, tmin: 0, tmax: 100 };
  // Without the full resolution the coarser level is hit, whose voxels are twice as wide.
  for (const [levels, scale] of [[file, 1], [unload(file, [0]), 2]] as const) {
    const widths = [0, 0.2, 0.375, 0.5].map((pixel) => pixel * scale);
    const byWidth = await trace(space.device, levels, widths.map((width) => ({ ...ray, width })));
    const byDistance = await trace(space.device, levels, widths.map((width, i) => ({ ...ray, spread: width / byWidth[i].distance })));
    const [{ smooth, normal, grid }] = byWidth;
    expect(grid).toBe(scale - 1);
    expect(Math.hypot(...smooth.map((v, axis) => v - normal[axis]))).toBeGreaterThan(0.01);
    for (const [i, share] of [0, 0, 0.5, 1].entries()) {
      close(byWidth[i].smooth, smooth.map((v, axis) => v * (1 - share) + normal[axis] * share), 2e-3);
      if (share < 1) close(byDistance[i].smooth, byWidth[i].smooth, 1e-3);
    }
  }
});

test.skipIf(!gpu)('the normals of a plate thinner than a voxel face the ray', async () => {
  const space = new Space(await requestDevice());
  for (let k = 0; k < 10; k++) {
    using plate = await space.solid(box([100, 100 + k / 10, 100], [16, 0.35, 16]));
    const rays = Array.from({ length: 100 }, (_, i): Ray => ({ origin: [95 + (i % 10) * 0.97, 120, 95 + Math.floor(i / 10) * 0.97], dir: [0, -1, 0], tmin: 0, tmax: 100 }));
    for (const hit of await trace(space.device, await fileOf(plate), rays)) if (hit.distance > 0) expect(hit.smooth[1]).toBeGreaterThan(0.99);
  }
});

test.skipIf(!gpu)('normals are right at the side of a region that is not loaded', async () => {
  const space = new Space(await requestDevice());
  // The top is at x = 128, where a region starts. The one before it goes.
  const c: Ray['origin'] = [128, 100, 100];
  using ball = await space.solid(sphere(c, 20));
  const file = await fileOf(ball);
  expect(file.lowers.length).toBe(2 * LOWER_U32);
  // They leave the region about where they hit.
  const dir: Ray['dir'] = [-0.6, -0.8, 0];
  const rays = Array.from({ length: 2000 }, (_, i): Ray => ({ origin: [143 + (i - 1000) * 1e-5, 120 + Math.sqrt(400 - 0.16), 100.4], dir, tmin: 0, tmax: 100 }));
  const hits = (await trace(space.device, unload(file, [0]), rays)).map((hit, i) => ({ ...hit, at: rays[i].origin.map((v, a) => v + dir[a] * hit.distance - c[a]) })).filter((hit) => hit.distance >= 0);
  expect(hits.length).toBeGreaterThan(100);
  expect(Math.min(...hits.map((hit) => hit.at[0]))).toBeLessThan(1e-4);
  for (const { at, smooth } of hits) expect(smooth.reduce((n, v, a) => n + (v * at[a]) / Math.hypot(...at), 0)).toBeGreaterThan(0.999);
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
