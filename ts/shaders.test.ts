// The renderer library, wgsl/picovdb.wgsl: value lookups and ray hits in
// files, as a renderer binds them.
import { expect, test } from 'bun:test';
import { box, color, sphere } from './edit.ts';
import { FORMATS, hasWebGPU, intersectCells, joinFiles, joinLevels, lookUp, makeFile, mulberry32, requestDevice, srgb, traceFile as trace, uploadFile, wasm, type Ray } from './gpu/test_util.ts';
import { LOWER_U32, decodePicoVDB, encodePicoVDB, unloadedLower, type Format, type PicoVDBFile } from './picovdb.ts';

const gpu = wasm && (await hasWebGPU());

const X: Ray['dir'] = [1, 0, 0];
/** A ball in voxels. */
const ballFile = (center: Ray['origin'], radius: number, format?: Format) => makeFile((model) => model.union(sphere(center, radius)), format);

test.skipIf(!gpu)('rays hit a sphere at its surface, within their range', async () => {
  const device = await requestDevice();
  const c: Ray['origin'] = [100, 100, 100];
  const from: Ray['origin'] = [40, 100.5, 100.5];
  const [hit, short, shorter, miss, behind, inside] = await trace(device, await ballFile(c, 20), [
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

test.skipIf(!gpu)('a ray close along a flat surface gets to its end', async () => {
  // The top of the floor is at y = 104.4, 0.3 voxels below the ray. A wall starts at x = 1000.
  const file = await makeFile((model) => model.union(box([600, 100, 100], [500, 4.4, 8])).union(box([1010, 110, 100], [10, 10, 8])));
  const [hit] = await trace(await requestDevice(), file, [{ origin: [90, 104.7, 100.3], dir: X, tmin: 0, tmax: 1e4 }]);
  expect(Math.abs(hit.distance - 910)).toBeLessThan(0.5); // the voxels round off the corner between the floor and the wall
});

test.skipIf(!gpu)('rays in a flat face miss it on both sides', async () => {
  const file = await makeFile((model) => model.union(box([128, 128, 128], [16, 16, 16])));
  const rays = [112, 144].flatMap((side): Ray[] => [
    { origin: [side, 130.5, 130.5], dir: [0, 1, 0], tmin: 0, tmax: 1000 },
    { origin: [90, side, 130.5], dir: X, tmin: 0, tmax: 1000 },
  ]);
  expect((await trace(await requestDevice(), file, rays)).map((hit) => hit.distance)).toEqual([-1, -1, -1, -1]);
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
  const device = await requestDevice();
  const c: Ray['origin'] = [100, 100, 100];
  const file = await ballFile(c, 8);
  // Next to each other over several voxels, from outside to near the middle of the ball.
  const rays = Array.from({ length: 1000 }, (_, i): Ray => ({ origin: [50, 100.3 + i * 0.006, 98.7 + i * 0.002], dir: X, tmin: 0, tmax: 100 }));
  const degrees = (a: number[], b: number[]) => (Math.acos(Math.min(1, a.reduce((n, v, axis) => n + v * b[axis], 0))) * 180) / Math.PI;
  /** The largest error of the normals, and the largest turn from one ray to the next. */
  const measure = async (width: number, key: 'normal' | 'smooth') => {
    const hits = await trace(device, file, rays.map((ray) => ({ ...ray, width })));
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

/** A file with one region that is not loaded. */
function unload(file: PicoVDBFile, node = 0): PicoVDBFile {
  const lowers = new Uint32Array(file.lowers);
  const at = node * LOWER_U32;
  lowers.set(unloadedLower({ upper: lowers[at + 1], slot: lowers[at + 3] }), at);
  return { ...file, lowers };
}

test.skipIf(!gpu)('normals fade with the distance, in voxels of the level that was hit', async () => {
  const device = await requestDevice();
  const file = joinLevels([await ballFile([60, 60, 60], 16), await ballFile([30, 30, 30], 8)]);
  expect(file.lowers.length).toBe(2 * LOWER_U32);
  const close = (a: number[], b: number[], within: number) => a.forEach((v, i) => expect(Math.abs(v - b[i])).toBeLessThan(within));
  const ray: Ray = { origin: [10, 65.3, 57.1], dir: X, tmin: 0, tmax: 100 };
  // Without the full resolution the coarser level is hit, whose voxels are twice as wide.
  for (const [levels, scale] of [[file, 1], [unload(file), 2]] as const) {
    const widths = [0, 0.2, 0.375, 0.5].map((pixel) => pixel * scale);
    const byWidth = await trace(device, levels, widths.map((width) => ({ ...ray, width })));
    const byDistance = await trace(device, levels, widths.map((width, i) => ({ ...ray, spread: width / byWidth[i].distance })));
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
  const device = await requestDevice();
  for (let k = 0; k < 10; k++) {
    const plate = await makeFile((model) => model.union(box([100, 100 + k / 10, 100], [16, 0.35, 16])));
    const rays = Array.from({ length: 100 }, (_, i): Ray => ({ origin: [95 + (i % 10) * 0.97, 120, 95 + Math.floor(i / 10) * 0.97], dir: [0, -1, 0], tmin: 0, tmax: 100 }));
    for (const hit of await trace(device, plate, rays)) if (hit.distance > 0) expect(hit.smooth[1]).toBeGreaterThan(0.99);
  }
});

test.skipIf(!gpu)('normals are right at the side of a region that is not loaded', async () => {
  const device = await requestDevice();
  // The top is at x = 128, where a region starts. The one before it goes.
  const c: Ray['origin'] = [128, 100, 100];
  const file = await ballFile(c, 20);
  expect(file.lowers.length).toBe(2 * LOWER_U32);
  // They leave the region up to a voxel behind where they hit, or before it.
  const dir: Ray['dir'] = [-0.6, -0.8, 0];
  const rays = Array.from({ length: 2000 }, (_, i): Ray => ({ origin: [143 + (i - 1000) * 1e-3, 120 + Math.sqrt(400 - 0.16), 100.4], dir, tmin: 0, tmax: 100 }));
  const hits = (await trace(device, unload(file), rays)).map((hit, i) => ({ ...hit, at: rays[i].origin.map((v, a) => v + dir[a] * hit.distance - c[a]) })).filter((hit) => hit.distance >= 0);
  expect(hits.length).toBeGreaterThan(100);
  expect(Math.min(...hits.map((hit) => hit.at[0]))).toBeLessThan(0.1);
  for (const { at, smooth } of hits) expect(smooth.reduce((n, v, a) => n + (v * at[a]) / Math.hypot(...at), 0)).toBeGreaterThan(0.999);
});

test.skipIf(!gpu)('a ray that starts just inside of a surface hits at once', async () => {
  // It starts in voxel 127 along x, the last one before a region that is not loaded.
  const n = [0.92, 0.37, 0.1].map((v) => v / Math.hypot(0.92, 0.37, 0.1));
  const origin = n.map((v, a) => [100, 60, 60][a] + v * 29.5) as Ray['origin'];
  const file = joinLevels([await ballFile([100, 60, 60], 30), await ballFile([50, 30, 30], 15)]);
  const rays = [X, [-1, 0, 0], [-0.6, -0.8, 0], [-0.6, 0, 0.8]].map((dir): Ray => ({ origin, dir: dir as Ray['dir'], tmin: 0, tmax: 1e5 }));
  for (const shown of [file, unload(file, 1)]) {
    for (const { distance, smooth } of await trace(await requestDevice(), shown, rays)) {
      expect(distance).toBe(0);
      expect(smooth.reduce((sum, v, a) => sum + v * n[a], 0)).toBeGreaterThan(0.99);
    }
  }
});

test.skipIf(!gpu)('rays nearly along the side of a region that is not loaded get past it', async () => {
  // The top of the box is at y = 100, on both sides of x = 128. The region from x = 128 is not loaded.
  const file = joinLevels([await makeFile((model) => model.union(box([128, 60, 60], [50, 40, 40]))), await makeFile((model) => model.union(box([64, 30, 30], [25, 20, 20])))]);
  expect(file.lowers.length).toBe(3 * LOWER_U32);
  const random = mulberry32(3);
  const rays = Array.from({ length: 4000 }, (): Ray => ({ origin: [128 + random() * 2e-4, 600, 30 + random() * 60], dir: [-(10 ** (-8 + random() * 2)), -1, 0], tmin: 0, tmax: 1e5 }));
  const hits = await trace(await requestDevice(), unload(file, 1), rays);
  expect(Math.max(...hits.map((hit) => Math.abs(hit.distance - 500)))).toBeLessThan(0.05);
});

test.skipIf(!gpu)('rays get past many regions that are not loaded', async () => {
  // A rod with a wall at its end, 3000 voxels away. Only the coarser level is loaded.
  const rod = (scale: number) => makeFile((model) => model.union(box([1500 / scale, 64 / scale, 64 / scale], [1500 / scale, 6 / scale, 6 / scale])).union(box([3040 / scale, 64 / scale, 64 / scale], [40 / scale, 50 / scale, 50 / scale])));
  const fine = await rod(1);
  let file = joinLevels([fine, await rod(2)]);
  for (let node = 0; node < fine.lowers.length / LOWER_U32; node++) file = unload(file, node);
  const rays = [10, 1000, 2000, 2500].map((x): Ray => ({ origin: [x, 90.3, 64.3], dir: X, tmin: 0, tmax: 1e5 }));
  const hits = await trace(await requestDevice(), file, rays);
  hits.forEach(({ distance }, i) => expect(Math.abs(rays[i].origin[0] + distance - 3000)).toBeLessThan(0.5));
});

test.skipIf(!gpu)('lookups are right wherever the accessor was before', async () => {
  // One region of the ball is not loaded. In the others, the inside slots get values of their own.
  const file = unload(await ballFile([4096, 128, 128], 60), 2);
  let tiles = 0;
  for (let lower = 0; lower < file.lowers.length / LOWER_U32; lower++) {
    if (lower === 2) continue;
    file.lowers[lower * LOWER_U32 + 2] = 1000 * (lower + 1);
    for (let word = 4, count = 0; word < LOWER_U32; word += 3) {
      const at = lower * LOWER_U32 + word;
      const inside = file.lowers[at] & ~file.lowers[at + 1];
      file.lowers[at] ^= inside;
      file.lowers[at + 1] |= inside;
      file.lowers[at + 2] += count;
      for (let bits = inside >>> 0; bits; bits &= bits - 1) count++, tiles++;
    }
  }
  expect(tiles).toBeGreaterThan(100);
  const random = mulberry32(8);
  // Near the surface, in the box around the ball, or up to 6000 voxels away along each axis.
  const place = (): Ray['origin'] => {
    const way = [random() - 0.5, random() - 0.5, random() - 0.5];
    const far = [(58 + random() * 4) / Math.hypot(...way), 140, 12000][Math.floor(random() * 3)];
    return way.map((v, a) => Math.floor([4096, 128, 128][a] + v * far)) as Ray['origin'];
  };
  const voxels = Array.from({ length: 30_000 }, (): [Ray['origin'], Ray['origin'], Ray['origin']] => {
    const [first, second, other] = [place(), place(), place()];
    // The third voxel is within 2 voxels of the first or the second, or anywhere.
    const near = [first, second][Math.floor(random() * 3)];
    return [first, second, near ? (near.map((v) => v + Math.floor(random() * 5) - 2) as Ray['origin']) : other];
  });
  const device = await requestDevice();
  const found = await lookUp(device, uploadFile(device, file), voxels);
  expect(found.filter(({ peeked, index }) => peeked !== index)).toEqual([]);
  expect(found.some(({ index }) => index >= 1000 && index < 10_000)).toBe(true);
});

test.skipIf(!gpu)('values between voxels are linear', async () => {
  const random = mulberry32(7);
  // The ball is around the corner of 8 regions, so the voxels around a point can be in several.
  const points = Array.from({ length: 5000 }, () => [0, 0, 0].map(() => (random() - 0.5) * 52) as Ray['origin']);
  const values = (await trace(await requestDevice(), await ballFile([0, 0, 0], 20), points.map((origin) => ({ origin, dir: X, tmin: 0, tmax: 0 })))).map(({ value }) => value);
  const expected = points.map((point) => {
    let sum = 0;
    for (let n = 0; n < 8; n++) {
      const voxel = point.map((v, axis) => Math.floor(v) + ((n >> axis) & 1));
      const weight = voxel.reduce((product, v, axis) => product * (1 - Math.abs(point[axis] - v)), 1);
      sum += weight * Math.min(Math.max(Math.hypot(...voxel) - 20, -3), 3);
    }
    return sum;
  });
  expect(Math.max(...values.map((value, i) => Math.abs(value - expected[i])))).toBeLessThan(1e-3);
});

test.skipIf(!gpu)('unused roots are not tiles', async () => {
  const device = await requestDevice();
  // One upper node away from the origin. The spare root has key 0, the key
  // of the tile at the origin.
  const file = await ballFile([5000, 100, 100], 20);
  expect(file.grids[0].upperCount).toBe(1);
  // The same offsets inside the tile at the origin are empty.
  const [there, here] = await trace(device, { ...file, roots: new Uint32Array([...file.roots, 0, 0]) }, [
    { origin: [5000, 100, 100], dir: X, tmin: 0, tmax: 1 },
    { origin: [5000 - 4096, 100, 100], dir: X, tmin: 0, tmax: 1 },
  ]);
  expect(there.value).toBe(-3);
  expect(here.value).toBe(3);
});

test.skipIf(!gpu)('every format and every grid of a file reads the same', async () => {
  const device = await requestDevice();
  const a = await ballFile([100, 100, 100], 20);
  const ray = (x: number, grid: number): Ray => ({ origin: [x, 100.5, 100.5], dir: X, tmin: 0, tmax: 1000, grid });
  for (const format of FORMATS) {
    const file = await decodePicoVDB(await encodePicoVDB(joinFiles(a, await ballFile([5000, 100, 100], 12, format))));
    const [first, second, wrong, value] = await trace(device, file, [ray(40, 0), ray(4950, 1), ray(40, 1), { ...ray(5013, 1), origin: [5013, 100, 100] }]);
    const step = { u8: 6 / 255, u16: 1e-3, f16: 2e-3, f32: 1e-3 }[format];
    expect(Math.abs(first.distance - (60 - Math.sqrt(400 - 0.5)))).toBeLessThan(0.02);
    expect(Math.abs(second.distance - (50 - Math.sqrt(144 - 0.5)))).toBeLessThan(0.02 + step);
    expect(wrong.distance).toBe(-1);
    expect(Math.abs(value.value - 1)).toBeLessThan(step);
  }
});

test.skipIf(!gpu)('a pixel reads the coarsest level whose voxels fit in it', async () => {
  const device = await requestDevice();
  const file = joinLevels([await ballFile([100, 100, 100], 39.5), await ballFile([50, 50, 50], 19.75), await ballFile([25, 25, 25], 9.875)]);
  const ray: Ray = { origin: [20, 100, 100], dir: X, tmin: 0, tmax: 100 };
  const hits = await trace(device, file, [0, 1.9, 2, 3.9, 4, 1000].map((width) => ({ ...ray, width })));
  expect(hits.map((h) => h.grid)).toEqual([0, 0, 1, 1, 2, 2]);
  // The distance is the same on every level, in voxels of the full resolution.
  for (const h of hits) expect(Math.abs(h.distance - 40.5)).toBeLessThan(0.05);
  // A pixel that widens along the ray is 40.5 spreads wide at the surface.
  const wide = await trace(device, file, [0.049, 0.051, 0.098, 0.101].map((spread) => ({ ...ray, spread })));
  expect(wide.map((h) => h.grid)).toEqual([0, 1, 1, 2]);
  for (const h of wide) expect(Math.abs(h.distance - 40.5)).toBeLessThan(0.05);
});

test.skipIf(!gpu)('a hit reads the paint around it', async () => {
  // Red below x = 100 and green above, with the light of 0.2 and 0.6.
  const device = await requestDevice();
  const bare = await ballFile([100, 100, 100], 40);
  const halves = await makeFile((model) => model.union(sphere([100, 100, 100], 40)).paint(([x]) => (Math.floor(x) < 100 ? [srgb(0.2), 0, 0, 0.5] : [0, srgb(0.6), 0, 1])), 'u8');
  const white = await makeFile((model) => model.union(sphere([100, 100, 100], 30)).paint(color([1, 1, 1])));
  // Painted and bare grids in one file, so that each finds its own colors.
  const file = await decodePicoVDB(await encodePicoVDB(joinFiles(joinFiles(white, bare), halves)));
  const down = (x: number, grid: number): Ray => ({ origin: [x, 200, 100.5], dir: [0, -1, 0], tmin: 0, tmax: 1000, grid });
  const [whiteHit, bareHit, red, green, middle, near] = await trace(device, file, [down(90, 0), down(90, 1), down(80, 2), down(120, 2), down(100, 2), down(100.25, 2)]);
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
