// Compares the texels of the leaps and bricks with the arrays, and rays through them with
// Model.trace, which reads the arrays.
import { expect, test } from 'bun:test';
import { ARRAYS, Editor, box, sphere, type Brush, type Model, type Shape, type Vec3 } from '../edit.ts';
import { LEAF_U32, LOWER_U32, decodePicoVDB, type PicoVDBFile } from '../picovdb.ts';
import { picovdbWgsl } from '../shaders.ts';
import { PicoVDBTextures, regionsOf, sidesOf, type TextureRegion } from './textures.ts';
import { createStorage, uploadBuffer } from './device.ts';
import { Kernels } from './kernels.ts';
import texturesWgsl from '../../wgsl/textures.wgsl' with { type: 'text' };
import storeBricksWgsl from '../../wgsl/store_bricks.wgsl' with { type: 'text' };
import { asFog, countDifferent, countStale, hasWebGPU, joinFiles, makeFile, marchRays, mulberry32, pageTexel, readTexture, requestDevice, traceFile, traceLeaves, traceRays, uploadFile, wasm, type Ray } from './test_util.ts';

const gpu = wasm && (await hasWebGPU());
const TIER1 = 'texture-formats-tier1';
const canStoreBricks = gpu && (await navigator.gpu.requestAdapter())!.features.has(TIER1);
const LEAP_SIZES = [1, 2, 3, 4, 6, 8, 12, 16];

const hasSurface = (file: PicoVDBFile, leaf: number) => Array.from({ length: 16 }, (_, i) => leaf * LEAF_U32 + 4 + i * 3).some((at) => file.leaves[at] & file.leaves[at + 1]);

/** The regions that a model has now. */
function regionsOfModel(model: Model): TextureRegion[] {
  const [, roots, , lowers, leaves] = ARRAYS.map((_, array) => new Uint32Array(model.array(array).slice().buffer));
  return regionsOf({ grids: [{ upperStart: 0, upperCount: Infinity, kind: 0 }], roots, lowers }).map((region) => ({ ...region, sides: sidesOf(leaves, region) }));
}

/** Copies what changed in a model to its buffers. */
function copyChanges(device: GPUDevice, model: Model, buffers: GPUBuffer[]): void {
  for (const { array, offset, bytes } of model.takeChanges()) if (array < ARRAYS.length) device.queue.writeBuffer(buffers[array], offset, bytes);
}

/** Traces rays through a model on the GPU. Returns the distance of each hit, or -1. */
async function draw(device: GPUDevice, model: Model, rays: Ray[]): Promise<number[]> {
  const buffers = ARRAYS.map((_, array) => uploadBuffer(device, model.array(array).slice()));
  const textures = new PicoVDBTextures(device, buffers);
  textures.updateModel(model, []);
  return (await traceRays(device, buffers, textures, rays)).map(({ distance }) => distance);
}

/**
 * Checks that rays hit where Model.trace does. A few only just touch something and may differ, so
 * each pair is a distance, and the share of the rays that may be off by more than that.
 */
async function checkRays(device: GPUDevice, model: Model, rays: Ray[], shares: [number, number][] = [[0.1, 0.001], [0.01, 0.01]], trace = draw): Promise<void> {
  const drawn = await trace(device, model, rays);
  const errors = drawn.map((distance, i) => {
    const { origin, dir } = rays[i];
    const hit = model.trace(origin, dir);
    // The shader counts distances in lengths of the direction.
    return [i, distance, hit ? hit.distance / Math.hypot(...dir) : -1];
  });
  for (const [within, share] of shares) {
    const wrong = errors.filter(([, distance, expected]) => Math.abs(distance - expected) > within);
    if (wrong.length > rays.length * share) throw new Error(`${wrong.length} of ${rays.length} rays differ by over ${within}: ${JSON.stringify(wrong.slice(0, 5))}`);
  }
}

const random = mulberry32(12);
const unit = (v: Vec3): Vec3 => v.map((c) => c / Math.hypot(...v)) as Vec3;
/** From somewhere around a point to somewhere near it. */
const randomRays = (count: number, c: Vec3, r: number): Ray[] => Array.from({ length: count }, () => {
  const from = unit([random() - 0.5, random() - 0.5, random() - 0.5]).map((v, a) => c[a] + v * r * 3) as Vec3;
  const to = c.map((v) => v + (random() - 0.5) * 2 * r);
  return { origin: from, dir: unit(to.map((v, a) => v - from[a]) as Vec3), tmin: 0, tmax: 1e5 };
});

/** Solids across several regions and upper nodes. The faces are off the voxels, as samples of 8 bits don't tell on which side a ray is that lies in a face. */
const solids = (model: Model) => model.union(sphere([0, 0, 0], 70)).union(box([130.4, 20, -29.6], [40, 12.3, 50]));

test.skipIf(!gpu)('leaps are as long as they can be, and lead to the leaves', async () => {
  const device = await requestDevice();
  const file = await makeFile(solids);
  expect(file.lowers.length / LOWER_U32).toBeGreaterThan(8);
  const textures = PicoVDBTextures.fromFile(device, uploadFile(device, file), file);
  const texels = await readTexture(device, textures.leaps, 4);
  const wrong: string[] = [];
  for (const { lower } of regionsOf(file)) {
    const page = texels.at(...pageTexel(lower >> 12, lower & 4095));
    const leaves = new Map<number, number>();
    for (let leaf = 0; leaf < file.leaves.length / LEAF_U32; leaf++) {
      if (file.leaves[leaf * LEAF_U32 + 1] === lower && hasSurface(file, leaf)) leaves.set(file.leaves[leaf * LEAF_U32 + 3], leaf);
    }
    for (let slot = 0; slot < 4096; slot++) {
      const s = [slot >> 8, (slot >> 4) & 15, slot & 15];
      const entry = texels.at(...pageTexel(page, slot));
      let expected = leaves.has(slot) ? (0x80000000 | leaves.get(slot)!) >>> 0 : 0;
      for (let octant = 0; octant < 8 && !leaves.has(slot); octant++) {
        const isFree = (size: number) => {
          const lo = s.map((v, a) => (octant & (4 >> a) ? v : v - size + 1));
          if (lo.some((v) => v < 0 || v + size > 16)) return false;
          return ![...leaves.keys()].some((leaf) => [leaf >> 8, (leaf >> 4) & 15, leaf & 15].every((v, a) => v >= lo[a] && v < lo[a] + size));
        };
        expected |= LEAP_SIZES.findLastIndex(isFree) << (octant * 3);
      }
      if (entry !== expected) wrong.push(`region ${lower} slot ${s}: ${entry.toString(16)}, not ${expected.toString(16)}`);
    }
  }
  expect(wrong.slice(0, 5)).toEqual([]);
});

test.skipIf(!gpu)('bricks of fog have its densities, however small or large they are', async () => {
  const device = await requestDevice();
  const [center, r] = [[125, 3, 2], 21];
  const ball = asFog(await makeFile((model) => model.union(sphere(center as Vec3, r))));
  for (const most of [1, 3e-9, 2e5]) {
    const file = { ...ball, grids: ball.grids.map((grid) => ({ ...grid, valueMin: grid.valueMin * most, valueScale: grid.valueScale * most, inside: most })) };
    const textures = PicoVDBTextures.fromFile(device, uploadFile(device, file), file);
    const [leaps, bricks] = [await readTexture(device, textures.leaps, 4), await readTexture(device, textures.bricks, 1)];
    const toFloat = (bits: number) => new Float32Array(Uint32Array.of(bits).buffer)[0];
    const densityAt = (voxel: number[]) => Math.min(Math.max(0.5 - (Math.hypot(...voxel.map((v, a) => v - center[a])) - r) / 6, 0), 1) * most;
    const rounding = 1e-5 * most;
    const wrong: string[] = [];
    let count = 0;
    for (const { lower, origin } of regionsOf(file)) {
      const page = leaps.at(...pageTexel(lower >> 12, lower & 4095));
      for (let slot = 0; slot < 4096; slot++) {
        const entry = leaps.at(...pageTexel(page, slot));
        const first = [slot >> 8, (slot >> 4) & 15, slot & 15].map((v, a) => origin[a] + v * 8);
        // The densest of the first so many voxels along each side is the one nearest to the center.
        const topOf = (size: number) => densityAt(first.map((v, a) => Math.min(Math.max(center[a], v), v + size - 1)));
        const code = (entry >>> 22) & 511;
        if (entry < 0x40000000 || (entry >= 0x80000000 && code === 0)) {
          if (topOf(8) > rounding) wrong.push(`${first} has no fog`);
          continue;
        }
        if (entry < 0x80000000) {
          if (Math.abs(toFloat(entry << 2) - most) > rounding) wrong.push(`${first} is ${toFloat(entry << 2)} all over`);
          continue;
        }
        count++;
        // What a sample of 255 stands for is the largest density of the brick, or up to an eighth more.
        const unit = toFloat((code + 696) << 20);
        if (unit < topOf(9) - rounding || unit > topOf(9) * 1.125 + rounding) wrong.push(`${first} goes up to ${unit}, not ${topOf(9)}`);
        const brick = entry & 0x3fffff;
        const corner = [brick % 128, Math.floor(brick / 128) % 128, Math.floor(brick / 16384)].map((v) => v * 9);
        for (let n = 0; n < 729; n++) {
          const at = [n % 9, Math.floor(n / 9) % 9, Math.floor(n / 81)];
          const density = (bricks.at(corner[0] + at[0], corner[1] + at[1], corner[2] + at[2]) / 255) * unit;
          const expected = densityAt(at.map((v, a) => first[a] + v));
          if (Math.abs(density - expected) > 0.51 * (unit / 255) + rounding) wrong.push(`${first} + ${at}: ${density}, not ${expected}`);
        }
      }
    }
    expect(wrong.slice(0, 5)).toEqual([]);
    expect(count).toBeGreaterThan(50);
  }
});

test.skipIf(!gpu)('fog and solids share the textures', async () => {
  const device = await requestDevice();
  const [solid, other] = [await makeFile(solids), asFog(await makeFile((model) => model.union(sphere([300, 0, 0], 50))))];
  const file = joinFiles(other, solid);
  const [hit] = await traceFile(device, file, [{ grid: 1, origin: [-200, 0.3, 0.3], dir: [1, 0, 0], tmin: 0, tmax: 1e5 }]);
  expect(hit.distance).toBeCloseTo(130, 1);
  const arrays = uploadFile(device, file);
  const [{ depth }] = await marchRays(device, arrays, PicoVDBTextures.fromFile(device, arrays, file), [{ grid: 0, origin: [100, 0, 0], dir: [1, 0, 0], tmin: 0, tmax: 1e5 }]);
  expect(depth).toBeCloseTo(100, 0);
});

test.skipIf(!gpu)('rays hit where Model.trace does', async () => {
  const device = await requestDevice();
  using model = (await Editor.load()).create();
  solids(model);
  const rays = randomRays(20_000, [40, 0, 0], 120);
  await checkRays(device, model, rays);
  // A direction of any length.
  for (const length of [0.1, 4]) {
    const scaled = rays.slice(0, 5000).map((ray) => ({ ...ray, dir: ray.dir.map((v) => v * length) as Vec3 }));
    await checkRays(device, model, scaled, [[0.1 / length, 0.001], [0.01 / length, 0.01]]);
  }
  // From a little above the surface where the others hit, as shadow rays, and from inside of it.
  for (const [above, within, share] of [[0.005, 0.3, 0.005], [-0.3, 2, 0.015]]) {
    const leaving = rays.flatMap(({ origin, dir }): Ray[] => {
      const hit = model.trace(origin, dir);
      if (!hit) return [];
      return [{ origin: origin.map((v, a) => v + dir[a] * hit.distance + hit.normal[a] * above) as Vec3, dir: unit(hit.normal.map((v) => v + (random() - 0.5) * 3) as Vec3), tmin: 0, tmax: 1e5 }];
    });
    expect(leaving.length).toBeGreaterThan(4000);
    await checkRays(device, model, leaving, [[within, share]]);
  }
  // Along the axes, on the sides of voxels and slots.
  const axes = Array.from({ length: 6000 }, (_, i): Ray => {
    const dir = [0, 0, 0];
    dir[i % 3] = i % 2 ? 1 : -1;
    const origin = [40, 0, 0].map((v, a) => (dir[a] ? v - dir[a] * 300 : v + Math.round((random() - 0.5) * 240) + 0.001));
    return { origin: origin as Vec3, dir: dir as Vec3, tmin: 0, tmax: 1e5 };
  });
  await checkRays(device, model, axes);
  // Rays that aren't numbers end.
  const lost: Ray[] = [{ origin: [NaN, 0, 0], dir: [1, 0, 0], tmin: 0, tmax: 1 }, { origin: [-200, 0, 0], dir: [NaN, 0, 0], tmin: 0, tmax: 1e5 }];
  for (const hit of await traceFile(device, await makeFile(solids), lost)) expect(hit.steps).toBeLessThan(100);
}, 60_000);

test.skipIf(!gpu)('rays that visit the leaves in any order hit where Model.trace does', async () => {
  const device = await requestDevice();
  const editor = await Editor.load();
  using model = editor.create().union(sphere([0, 0, 0], 30)).union(box([50.4, 9, -12.6], [15, 5.3, 20]));
  const file = await decodePicoVDB(editor.save({ '': model }, { maxLevels: 0 }));
  const trace = (_: GPUDevice, __: Model, rays: Ray[]) => traceLeaves(device, file, rays);
  const rays = randomRays(20_000, [20, 0, 0], 50);
  await checkRays(device, model, rays, undefined, trace);
  // From a little above the surface where the others hit, as shadow rays.
  const leaving = rays.flatMap(({ origin, dir }): Ray[] => {
    const hit = model.trace(origin, dir);
    if (!hit) return [];
    return [{ origin: origin.map((v, a) => v + dir[a] * hit.distance + hit.normal[a] * 0.005) as Vec3, dir: unit(hit.normal.map((v) => v + (random() - 0.5) * 3) as Vec3), tmin: 0, tmax: 1e5 }];
  });
  expect(leaving.length).toBeGreaterThan(4000);
  await checkRays(device, model, leaving, [[0.3, 0.005]], trace);
});

test.skipIf(!gpu)('rays from inside of a solid hit where they leave it', async () => {
  // The faces are at 104.1, just after the side of a slot. The slots before it have no surface.
  const file = await makeFile((model) => model.union(box([64.1, 64.1, 64.1], [40, 40, 40])));
  const rays = randomRays(10_000, [64, 64, 64], 5);
  const hits = await traceFile(await requestDevice(), file, rays);
  hits.forEach(({ distance }, i) => {
    const exact = Math.min(...rays[i].dir.map((d, a) => (64.1 + Math.sign(d) * 40 - rays[i].origin[a]) / d));
    expect(Math.abs(distance - exact)).toBeLessThan(2); // it is enough to come to the cell of the face
  });
});

test.skipIf(!gpu)('rays hit what is thinner than a voxel', async () => {
  const file = await makeFile((model) => model.union(box([64, 100.3, 64], [40, 0.35, 40])));
  const rays = Array.from({ length: 10_000 }, (): Ray => ({ origin: [64 + (random() - 0.5) * 60, 160, 64 + (random() - 0.5) * 60], dir: unit([(random() - 0.5) * 0.2, -1, (random() - 0.5) * 0.2]), tmin: 0, tmax: 1e5 }));
  const hits = await traceFile(await requestDevice(), file, rays);
  expect(hits.filter(({ distance }) => distance >= 0).length).toBeGreaterThan(rays.length * 0.999);
});

test.skipIf(!gpu)('rays that visit the leaves from inside of a solid hit where picovdbTrace does', async () => {
  const device = await requestDevice();
  const file = await makeFile((model) => model.union(sphere([0, 0, 0], 30)));
  const rays = Array.from({ length: 20_000 }, (): Ray => {
    const [from, dir] = [0, 1].map(() => unit([random() - 0.5, random() - 0.5, random() - 0.5]));
    return { origin: from.map((v) => v * 28.5) as Vec3, dir, tmin: 0, tmax: 1e5 };
  });
  const traced = (await traceFile(device, file, rays)).map(({ distance }) => distance);
  const found = await traceLeaves(device, file, rays, -1);
  // Most rays go through the ball, and through many leaves.
  expect(traced.filter((distance) => distance > 8).length).toBeGreaterThan(8000);
  // A few start in a voxel with the surface, where picovdbTrace hits at once.
  expect(found.filter((distance, i) => Math.abs(distance - traced[i]) > 0.01).length).toBeLessThan(rays.length * 0.005);
});

test.skipIf(!gpu)('rays that skim a ball from just above it do not hit it', async () => {
  const file = await makeFile((model) => model.union(sphere([0, 0, 0], 70)));
  const rays = Array.from({ length: 20_000 }, (): Ray => {
    const n = unit([random() - 0.5, random() - 0.5, random() - 0.5]);
    const other = unit([random() - 0.5, random() - 0.5, random() - 0.5]);
    const along = other.map((v, a) => v - n[a] * other.reduce((sum, w, b) => sum + w * n[b], 0)) as Vec3;
    return { origin: n.map((v) => v * 70.005) as Vec3, dir: unit(unit(along).map((v, a) => v + n[a] * 0.02) as Vec3), tmin: 0, tmax: 1e5 };
  });
  const hits = await traceFile(await requestDevice(), file, rays);
  expect(hits.filter(({ distance }) => distance >= 0).length).toBeLessThan(rays.length * 0.01);
});

test.skipIf(!canStoreBricks)('storeBricks writes the bricks that makeBricks makes', async () => {
  const device = await (await navigator.gpu.requestAdapter())!.requestDevice({ requiredFeatures: [TIER1] });
  const file = await makeFile(solids);
  const arrays = uploadFile(device, file);
  const { bricks } = PicoVDBTextures.fromFile(device, arrays, file);
  const stored = device.createTexture({ format: bricks.format, dimension: '3d', size: [bricks.width, bricks.height, bricks.depthOrArrayLayers], usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC });
  const leaves = Array.from({ length: file.leaves.length / LEAF_U32 }, (_, leaf) => leaf).filter((leaf) => hasSurface(file, leaf));
  const jobs = uploadBuffer(device, Uint32Array.from(leaves.flatMap((leaf) => [leaf, leaf, 0, 0])));
  const kernels = new Kernels(device, 'store bricks', picovdbWgsl.replaceAll('//@group', '@group') + texturesWgsl + storeBricksWgsl);
  const encoder = device.createCommandEncoder();
  const pass = encoder.beginComputePass();
  kernels.dispatch(pass, 'storeBricks', leaves.length, { ...arrays, 9: jobs, 12: stored.createView() });
  pass.end();
  device.queue.submit([encoder.finish()]);
  const [made, direct] = await Promise.all([readTexture(device, bricks, 1), readTexture(device, stored, 1)]);
  expect(leaves.length).toBeGreaterThan(1000);
  expect(leaves.filter((leaf) => countDifferent(made, direct, leaf) > 0)).toEqual([]);
});

test.skipIf(!gpu)('a model with room for more nodes shows all of its regions', async () => {
  const device = await requestDevice();
  const editor = await Editor.load();
  using made = editor.create().union(sphere([21.3, 20, 20], 10));
  using model = editor.open(editor.save({ '': made }, { maxLevels: 0 }));
  expect(model.array(3).length / (LOWER_U32 * 4)).toBeGreaterThan(1);
  const [distance] = await draw(device, model, [{ origin: [-80, 20, 20], dir: [1, 0, 0], tmin: 0, tmax: 1e5 }]);
  expect(distance).toBeCloseTo(91.3, 1);
});

test.skipIf(!gpu)('the textures of an empty model follow its first dab', async () => {
  const device = await requestDevice();
  const editor = await Editor.load();
  using model = editor.create();
  // Room for what the dab adds.
  const buffers = ARRAYS.map((name) => createStorage(device, 1 << 20, name));
  const textures = new PicoVDBTextures(device, buffers);
  const trace = async () => {
    copyChanges(device, model, buffers);
    textures.updateModel(model, model.takeChangedRegions());
    return (await traceRays(device, buffers, textures, [{ origin: [-50, 0, 0], dir: [1, 0, 0], tmin: 0, tmax: 1e5 }]))[0].distance;
  };
  expect(await trace()).toBe(-1);
  model.stroke({ kind: 'add' }, [{ from: [0, 0, 0], to: [0, 0, 0], radius: 10 }]);
  expect(await trace()).toBeCloseTo(40, 1);
});

test.skipIf(!gpu)('the textures follow the edits of a model', async () => {
  const device = await requestDevice();
  const editor = await Editor.load();
  using model = editor.create().union(sphere([0, 0, 0], 60));
  // With room for all that the edits add, so that nodes and leaves move in the same textures.
  const buffers = ARRAYS.map((name, array) => createStorage(device, Math.max(model.array(array).length * 16, (LOWER_U32 * 4) << 6), name));
  const textures = new PicoVDBTextures(device, [...buffers, createStorage(device, 4, 'channel')]);
  let moves = 0; // of lower nodes in their array
  const places = new Map<string, number>();
  const point = (reach: number) => [0, 0, 0].map(() => (random() - 0.5) * reach) as Vec3;
  for (let step = 0; step < 20; step++) {
    model.endStroke();
    if (step % 6 === 5) model.undo();
    else if (step > 0) model.stroke({ kind: (['add', 'carve', 'smooth', 'move', 'add'] as const)[step % 5] }, [{ from: point(200), to: point(step % 2 ? 200 : 700), radius: 6 + random() * 20 }]);
    copyChanges(device, model, buffers);
    textures.updateModel(model, model.takeChangedRegions());
    const regions = regionsOfModel(model);
    moves += regions.filter(({ origin, lower }) => (places.get(String(origin)) ?? lower) !== lower).length;
    regions.forEach(({ origin, lower }) => places.set(String(origin), lower));
    expect([step, await countStale(device, textures, buffers, regions)]).toEqual([step, 0]);
  }
  expect(moves).toBeGreaterThan(10);
}, 60_000);

test.skipIf(!gpu)('an edit also changes the bricks that touch it in regions before it', async () => {
  const device = await requestDevice();
  const editor = await Editor.load();
  const ball = sphere([-30, -30, -30], 60);
  const throughCorner = sphere([-20, -20, -20], 20 * Math.sqrt(3) + 0.5);
  // Each changes voxels that a brick of the region before them also has, but nothing in that region.
  const cases: [Shape, Brush['kind'], number, Vec3[], Vec3][] = [
    // Just after the first voxel of a region along one axis.
    [ball, 'add', 3, [[2.78, 2.87, 8.01]], [-128, 0, 0]],
    [ball, 'add', 3, [[6.39, 2.82, 4.63]], [0, -128, 0]],
    [ball, 'add', 3, [[6.46, 4.7, 2.66]], [0, 0, -128]],
    // Just after an edge. The two regions next to it don't change either, so the one across it
    // has to follow from (0, 0, 0) alone.
    [throughCorner, 'carve', 2, [[0.3, 1.6, 1.8]], [0, -128, -128]],
    [throughCorner, 'carve', 2, [[1.6, 0.3, 1.8]], [-128, 0, -128]],
    [throughCorner, 'carve', 2, [[1.6, 1.8, 0.3]], [-128, -128, 0]],
    // Two dabs, which touch two sides of the same region.
    [ball, 'add', 3, [[19.4, -40, 2.6], [19.4, 2.6, -40]], [0, -128, -128]],
  ];
  for (const [shape, kind, radius, dabs, before] of cases) {
    using model = editor.create().union(shape);
    const buffers = ARRAYS.map((name, array) => createStorage(device, model.array(array).length * 4, name));
    const textures = new PicoVDBTextures(device, buffers);
    copyChanges(device, model, buffers);
    textures.updateModel(model, model.takeChangedRegions());
    for (const at of dabs) model.stroke({ kind }, [{ from: at, to: at, radius }]);
    model.endStroke();
    copyChanges(device, model, buffers);
    const changed = model.takeChangedRegions();
    expect(changed).not.toContainEqual(before);
    const region = regionsOfModel(model).filter(({ origin }) => String(origin) === String(before));
    expect([dabs, (await countStale(device, textures, buffers, region)) > 0]).toEqual([dabs, true]);
    textures.updateModel(model, changed);
    expect([dabs, await countStale(device, textures, buffers, regionsOfModel(model))]).toEqual([dabs, 0]);
  }
});
