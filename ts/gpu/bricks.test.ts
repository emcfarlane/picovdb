// Leaps and bricks: what the textures have against the arrays, and rays through them
// against rays through the arrays.
import { expect, test } from 'bun:test';
import { ARRAYS, Editor, box, sphere, type Vec3 } from '../edit.ts';
import { LEAF_U32, LOWER_U32, unloadedLower, type PicoVDBFile } from '../picovdb.ts';
import { PicoVDBBricks, regionsOf } from './bricks.ts';
import { createStorage, uploadBuffer } from './device.ts';
import { countStale, hasWebGPU, joinLevels, makeBricks, makeFile, mulberry32, readTexture, requestDevice, traceRays, uploadFile, wasm, type Hit, type Ray } from './test_util.ts';

const gpu = wasm && (await hasWebGPU());
const LEAPS = [1, 2, 3, 4, 6, 8, 12, 16];

const hasSurface = (file: PicoVDBFile, leaf: number) => Array.from({ length: 16 }, (_, i) => leaf * LEAF_U32 + 4 + i * 3).some((at) => file.leaves[at] & file.leaves[at + 1]);

/** Every leap of every region is as far as it can be, and leads to the leaves with a surface. */
async function checkLeaps(device: GPUDevice, bricks: PicoVDBBricks, file: PicoVDBFile): Promise<void> {
  const texels = await readTexture(device, bricks.leaps, 4);
  const wrong: string[] = [];
  for (const { lower, leafCount } of regionsOf(file)) {
    const leaves = new Map<number, number>();
    for (let leaf = 0; leaf < file.leaves.length / LEAF_U32; leaf++) {
      if (file.leaves[leaf * LEAF_U32 + 1] === lower && hasSurface(file, leaf)) leaves.set(file.leaves[leaf * LEAF_U32 + 3], leaf);
    }
    for (let slot = 0; slot < 4096; slot++) {
      const s = [slot >> 8, (slot >> 4) & 15, slot & 15];
      const entry = texels.at((lower % 128) * 16 + s[0], (Math.floor(lower / 128) % 128) * 16 + s[1], Math.floor(lower / 16384) * 16 + s[2]);
      let expected = 0x7fffffff;
      if (leafCount > 0) {
        expected = leaves.has(slot) ? (0x80000000 | leaves.get(slot)!) >>> 0 : 0;
        for (let octant = 0; octant < 8 && !leaves.has(slot); octant++) {
          const isFree = (size: number) => {
            const lo = s.map((v, a) => (octant & (4 >> a) ? v : v - size + 1));
            if (lo.some((v) => v < 0 || v + size > 16)) return false;
            return ![...leaves.keys()].some((leaf) => [leaf >> 8, (leaf >> 4) & 15, leaf & 15].every((v, a) => v >= lo[a] && v < lo[a] + size));
          };
          expected |= LEAPS.findLastIndex(isFree) << (octant * 3);
        }
      }
      if (entry !== expected) wrong.push(`region ${lower} slot ${s}: ${entry.toString(16)}, not ${expected.toString(16)}`);
    }
  }
  expect(wrong.slice(0, 5)).toEqual([]);
}

/** Both sets of hits are the same, but for a few rays that only just touch something: this share of them, for each distance. */
function checkSame(hits: Hit[], others: Hit[], shares: [number, number][] = [[0.1, 0.001], [0.01, 0.01]]): void {
  for (const [within, share] of shares) {
    const wrong = hits.flatMap((hit, i) => (Math.abs(hit.distance - others[i].distance) > within ? [[i, hit.distance, others[i].distance]] : []));
    if (wrong.length > hits.length * share) throw new Error(`${wrong.length} of ${hits.length} rays differ by over ${within}: ${JSON.stringify(wrong.slice(0, 5))}`);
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

/** Solids across several regions and upper nodes. The faces are off the voxels, as 8 bits don't tell on which side of one a ray is that lies in it. */
const solids = (scale: number) => makeFile((model) => model.union(sphere([0, 0, 0], 70 / scale)).union(box([130.4 / scale, 20 / scale, -29.6 / scale], [40 / scale, 12.3 / scale, 50 / scale])));

test.skipIf(!gpu)('leaps are as long as they can be, and lead to the leaves', async () => {
  const device = await requestDevice();
  const file = await solids(1);
  expect(file.lowers.length / LOWER_U32).toBeGreaterThan(8);
  await checkLeaps(device, makeBricks(device, uploadFile(device, file), file), file);
});

test.skipIf(!gpu)('rays through bricks hit what rays through the arrays hit', async () => {
  const device = await requestDevice();
  const file = joinLevels([await solids(1), await solids(2)]);
  const arrays = uploadFile(device, file);
  const bricks = makeBricks(device, arrays, file);
  const rays = randomRays(20_000, [40, 0, 0], 120);
  checkSame(await traceRays(device, arrays, rays, bricks), await traceRays(device, arrays, rays));
  // A direction of any length.
  for (const length of [0.1, 4]) {
    const scaled = rays.slice(0, 5000).map((ray) => ({ ...ray, dir: ray.dir.map((v) => v * length) as Vec3 }));
    checkSame(await traceRays(device, arrays, scaled, bricks), await traceRays(device, arrays, scaled), [[0.1 / length, 0.001], [0.01 / length, 0.01]]);
  }
  // From a little above the surface where the others hit, as shadow rays, and from inside of it.
  const hits = await traceRays(device, arrays, rays);
  for (const [above, within, share] of [[0.005, 0.3, 0.005], [-0.3, 2, 0.015]]) {
    const leaving = rays.flatMap(({ origin, dir }, i): Ray[] => {
      const { distance, normal } = hits[i];
      if (distance < 0) return [];
      const n = unit(normal as Vec3);
      return [{ origin: origin.map((v, a) => v + dir[a] * distance + n[a] * above) as Vec3, dir: unit(n.map((v) => v + (random() - 0.5) * 3) as Vec3), tmin: 0, tmax: 1e5 }];
    });
    expect(leaving.length).toBeGreaterThan(4000);
    checkSame(await traceRays(device, arrays, leaving, bricks), await traceRays(device, arrays, leaving), [[within, share]]);
  }
  // Along the axes, on the sides of voxels and slots.
  const axes = Array.from({ length: 6000 }, (_, i): Ray => {
    const dir = [0, 0, 0];
    dir[i % 3] = i % 2 ? 1 : -1;
    const origin = [40, 0, 0].map((v, a) => (dir[a] ? v - dir[a] * 300 : v + Math.round((random() - 0.5) * 240) + 0.001));
    return { origin: origin as Vec3, dir: dir as Vec3, tmin: 0, tmax: 1e5 };
  });
  checkSame(await traceRays(device, arrays, axes, bricks), await traceRays(device, arrays, axes));
  // Rays that aren't numbers end.
  for (const hit of await traceRays(device, arrays, [{ origin: [NaN, 0, 0], dir: [1, 0, 0], tmin: 0, tmax: 1 }, { origin: [-200, 0, 0], dir: [NaN, 0, 0], tmin: 0, tmax: 1e5 }], bricks)) expect(hit.steps).toBeLessThan(100);
}, 60_000);

test.skipIf(!gpu)('bricks have more than one slice of leaves', async () => {
  const device = await requestDevice();
  const file = await makeFile((model) => model.union(sphere([0, 0, 0], 260)));
  expect(file.leaves.length / LEAF_U32).toBeGreaterThan(16384);
  const arrays = uploadFile(device, file);
  const rays = randomRays(20_000, [0, 0, 0], 260);
  checkSame(await traceRays(device, arrays, rays, makeBricks(device, arrays, file)), await traceRays(device, arrays, rays));
}, 60_000);

test.skipIf(!gpu)('rays through bricks hit what is thinner than a voxel', async () => {
  const device = await requestDevice();
  const file = await makeFile((model) => model.union(box([64, 100.3, 64], [40, 0.35, 40])));
  const arrays = uploadFile(device, file);
  const rays = Array.from({ length: 10_000 }, (): Ray => ({ origin: [64 + (random() - 0.5) * 60, 160, 64 + (random() - 0.5) * 60], dir: unit([(random() - 0.5) * 0.2, -1, (random() - 0.5) * 0.2]), tmin: 0, tmax: 1e5 }));
  const count = (hits: Hit[]) => hits.filter(({ distance }) => distance >= 0).length;
  expect(count(await traceRays(device, arrays, rays))).toBe(rays.length);
  expect(count(await traceRays(device, arrays, rays, makeBricks(device, arrays, file)))).toBeGreaterThan(rays.length * 0.999);
});

test.skipIf(!gpu)('rays that skim a ball from just above it do not hit it', async () => {
  const device = await requestDevice();
  const file = await makeFile((model) => model.union(sphere([0, 0, 0], 70)));
  const arrays = uploadFile(device, file);
  const rays = Array.from({ length: 20_000 }, (): Ray => {
    const n = unit([random() - 0.5, random() - 0.5, random() - 0.5]);
    const other = unit([random() - 0.5, random() - 0.5, random() - 0.5]);
    const along = other.map((v, a) => v - n[a] * other.reduce((sum, w, b) => sum + w * n[b], 0)) as Vec3;
    return { origin: n.map((v) => v * 70.005) as Vec3, dir: unit(unit(along).map((v, a) => v + n[a] * 0.02) as Vec3), tmin: 0, tmax: 1e5 };
  });
  const hits = await traceRays(device, arrays, rays, makeBricks(device, arrays, file));
  expect(hits.filter(({ distance }) => distance >= 0).length).toBeLessThan(rays.length * 0.01);
});

test.skipIf(!gpu)('rays through bricks get past many regions that are not loaded', async () => {
  // A rod with a wall at its end, 3000 voxels away. Only the coarser level is loaded.
  const rod = (scale: number) => makeFile((model) => model.union(box([1500 / scale, 64 / scale, 64 / scale], [1500 / scale, 6 / scale, 6 / scale])).union(box([3040 / scale, 64 / scale, 64 / scale], [40 / scale, 50 / scale, 50 / scale])));
  const file = joinLevels([await rod(1), await rod(2)]);
  const lowers = new Uint32Array(file.lowers);
  for (const { grid, lower } of regionsOf(file)) if (grid === 0) lowers.set(unloadedLower({ upper: lowers[lower * LOWER_U32 + 1], slot: lowers[lower * LOWER_U32 + 3] }), lower * LOWER_U32);
  const loaded = { ...file, lowers };
  const device = await requestDevice();
  const arrays = uploadFile(device, loaded);
  const rays = [10, 1000, 2000, 2500].map((x): Ray => ({ origin: [x, 90.3, 64.3], dir: [1, 0, 0], tmin: 0, tmax: 1e5 }));
  const hits = await traceRays(device, arrays, rays, makeBricks(device, arrays, loaded));
  hits.forEach(({ distance }, i) => expect(Math.abs(rays[i].origin[0] + distance - 3000)).toBeLessThan(0.5));
});

test.skipIf(!gpu)('the room of a model for more nodes hides none of its regions', async () => {
  const device = await requestDevice();
  const editor = await Editor.load();
  using made = editor.create().union(sphere([21.3, 20, 20], 10));
  using model = editor.open(editor.save({ '': made }, { maxLevels: 0 }));
  expect(model.array(3).length / (LOWER_U32 * 4)).toBeGreaterThan(1);
  model.takeChanges();
  const buffers = ARRAYS.map((_, array) => uploadBuffer(device, model.array(array).slice()));
  const [grids, roots, uppers, lowers, leaves, values] = buffers;
  const bricks = new PicoVDBBricks(device, { values, leaves, lowers, uppers, roots, grids });
  bricks.updateModel(model);
  const [hit] = await traceRays(device, buffers, [{ origin: [-80, 20, 20], dir: [1, 0, 0], tmin: 0, tmax: 1e5 }], bricks);
  expect(hit.distance).toBeCloseTo(91.3, 1);
});

test.skipIf(!gpu)('rays in a flat face miss its bricks on both sides', async () => {
  const device = await requestDevice();
  const file = await makeFile((model) => model.union(box([128, 128, 128], [16, 16, 16])));
  const arrays = uploadFile(device, file);
  const rays = [112, 144].flatMap((side): Ray[] => [
    { origin: [side, 130.5, 130.5], dir: [0, 1, 0], tmin: 0, tmax: 1000 },
    { origin: [90, side, 130.5], dir: [1, 0, 0], tmin: 0, tmax: 1000 },
  ]);
  expect((await traceRays(device, arrays, rays, makeBricks(device, arrays, file))).map((hit) => hit.distance)).toEqual([-1, -1, -1, -1]);
});

test.skipIf(!gpu)('bricks follow the edits of a model', async () => {
  const device = await requestDevice();
  const editor = await Editor.load();
  using model = editor.create().union(sphere([0, 0, 0], 60));
  // With room for all that the edits add, so that nodes and leaves move in the same textures.
  const buffers = ARRAYS.map((name, array) => createStorage(device, Math.max(model.array(array).length * 4, (LOWER_U32 * 4) << 6), name));
  const [grids, roots, uppers, lowers, leaves, values] = buffers;
  const bricks = new PicoVDBBricks(device, { grids, roots, uppers, lowers, leaves, values });
  let moves = 0; // of lower nodes in their array
  const places = new Map<string, number>();
  const point = (reach: number) => [0, 0, 0].map(() => (random() - 0.5) * reach) as Vec3;
  for (let step = 0; step < 20; step++) {
    model.endStroke();
    if (step % 6 === 5) model.undo();
    else if (step > 0) model.stroke({ kind: (['add', 'carve', 'smooth', 'move', 'add'] as const)[step % 5] }, [{ from: point(200), to: point(step % 2 ? 200 : 700), radius: 6 + random() * 20 }]);
    for (const { array, offset, bytes } of model.takeChanges()) if (array < ARRAYS.length) device.queue.writeBuffer(buffers[array], offset, bytes);
    bricks.updateModel(model);
    const words = (array: number) => new Uint32Array(model.array(array).slice().buffer);
    const regions = regionsOf({ grids: [{ upperStart: 0, upperCount: 99 }], roots: words(1), lowers: words(3) });
    moves += regions.filter(({ origin, lower }) => (places.get(String(origin)) ?? lower) !== lower).length;
    regions.forEach(({ origin, lower }) => places.set(String(origin), lower));
    expect([step, await countStale(device, bricks, buffers, regions)]).toEqual([step, 0]);
  }
  expect(moves).toBeGreaterThan(10);
}, 60_000);
