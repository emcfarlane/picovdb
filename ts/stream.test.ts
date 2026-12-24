// Loading by region: what a ray finds in a partly loaded grid, what fits in
// a budget, and what happens when requests fail.
import { expect, test } from 'bun:test';
import { mat4 } from 'wgpu-matrix';
import { Editor, box, sphere } from './edit.ts';
import { FORMATS, asFog, countStale, hasWebGPU, joinFiles, joinLevels, makeFile, marchRays, mulberry32, readBackU32, requestDevice, srgb, traceFile, traceRays, wasm, type Hit, type Ray } from './gpu/test_util.ts';
import { LEAF_U32, LOWER_U32, NONE, PicoVDBReader, VALUES_START, decodePicoVDB, encodePicoVDB, memoryRange, urlRange, type Format } from './picovdb.ts';
import { PicoVDBStream, Pool, frustumPlanes, type StreamOptions, type View } from './stream.ts';

const gpu = wasm && (await hasWebGPU());

type P = [number, number, number];
const C: P = [40, -70, 200];
const R = 300;

/** A ball with three levels, painted by where it is: 8 regions wide at the full resolution. */
async function ballFile(): Promise<Uint8Array<ArrayBuffer>> {
  const editor = await Editor.load();
  using ball = editor.create({ format: 'f32' }).union(sphere(C, R));
  ball.paint((_, [x, y, z]) => [srgb(0.5 + 0.5 * x), srgb(0.5 + 0.5 * y), srgb(0.5 + 0.5 * z), 1]);
  return editor.save({ ball }, { maxLevels: 2 });
}
const bytes = gpu ? await ballFile() : new Uint8Array(0);

/** Rays from around the ball to points in and near it. */
function randomRays(count: number, seed: number, from = 900): Ray[] {
  const random = mulberry32(seed);
  const point = (r: number): P => {
    for (;;) {
      const p = [random() * 2 - 1, random() * 2 - 1, random() * 2 - 1];
      const length = Math.hypot(...p);
      if (length > 0.1 && length < 1) return p.map((v, a) => C[a] + (v * r) / (r === from ? length : 1)) as P;
    }
  };
  return Array.from({ length: count }, () => {
    const origin = point(from);
    const to = point(R * 1.2);
    const length = Math.hypot(...to.map((v, a) => v - origin[a]));
    return { origin, dir: to.map((v, a) => (v - origin[a]) / length) as P, tmin: 0, tmax: 1e5 };
  });
}

/** Every ray that meets the ball has to hit it at its surface, as exactly as the level that it hit allows. */
function checkHits(rays: Ray[], hits: Hit[]): void {
  rays.forEach(({ origin, dir }, i) => {
    const o = origin.map((v, a) => v - C[a]);
    const b = o.reduce((n, v, a) => n + v * dir[a], 0);
    const closest = Math.sqrt(o.reduce((n, v) => n + v * v, 0) - b * b);
    const hit = hits[i];
    const fail = (what: string) => { throw new Error(`ray ${i}, ${closest} from the center: ${what}, ${JSON.stringify(hit)}`); };
    if (closest > R + 1 && hit.distance !== -1) fail('hit nothing');
    if (closest > R - 1) return;
    if (hit.distance < 0) fail('went through');
    const at = o.map((v, a) => v + dir[a] * hit.distance);
    const out = Math.hypot(...at);
    const scale = 1 << hit.grid;
    if (Math.abs(out - R) > 0.03 + 0.05 * (scale - 1)) fail(`off the surface by ${out - R}`);
    // The paint is a code of the normal, so it shows that the colors are those of this place.
    if (at.some((v, a) => Math.abs(hit.paint[a] - (0.5 + (0.5 * v) / out)) > 0.02 * scale)) fail('the paint of another place');
    // Next to regions that are not loaded, normals are from samples of 8 bits.
    if (!(at.reduce((n, v, a) => n + (v / out) * hit.smooth[a], 0) >= Math.cos(Math.PI / 90))) fail('a normal that is off by over 2 degrees');
    if (hit.steps >= 400) fail('took too many steps');
  });
}

/** Two textures of the same grids give the same hits. The filter rounds a little differently where a brick is in another place. */
function checkSame(hits: Hit[], others: Hit[]): void {
  expect(hits.map(({ grid, distance }) => [grid, distance < 0])).toEqual(others.map(({ grid, distance }) => [grid, distance < 0]));
  expect(Math.max(...hits.map(({ distance }, i) => Math.abs(distance - others[i].distance)))).toBeLessThan(0.01);
}

const everything: View = { eye: C, spread: 0, width: 1 };
const arrays = (stream: PicoVDBStream) => Object.values(stream.buffers);
const open = async (options?: StreamOptions) => PicoVDBStream.open(await requestDevice(), memoryRange(bytes), options);

test('a pool hands out each part once, and joins what comes back', () => {
  const random = mulberry32(1);
  const pool = new Pool(10, 1000);
  const isTaken = new Uint8Array(1010);
  const taken: { start: number; size: number }[] = [];
  for (let i = 0; i < 5000; i++) {
    if (random() < 0.55) {
      const run = pool.take(Math.floor(random() * 60));
      if (!run) continue;
      if (run.size > 0 && (run.start < 10 || run.start + run.size > 1010)) throw new Error(`a run outside the pool at ${run.start}`);
      if (isTaken.subarray(run.start, run.start + run.size).includes(1)) throw new Error(`${run.start} was taken`);
      isTaken.fill(1, run.start, run.start + run.size);
      taken.push(run);
    } else if (taken.length > 0) {
      const [run] = taken.splice(Math.floor(random() * taken.length), 1);
      isTaken.fill(0, run.start, run.start + run.size);
      pool.give(run);
    }
  }
  taken.forEach((run) => pool.give(run));
  expect(pool.take(1001)).toBe(null);
  expect(pool.take(1000)).toEqual({ start: 10, size: 1000 });
  expect(pool.take(1)).toBe(null);
  expect(pool.take(0)).toEqual({ start: 0, size: 0 });
});

test('the planes of a view keep what it shows', () => {
  const eye = [10, 20, 30];
  const clip = mat4.multiply(mat4.perspective(1, 1.5, 0.1, 1000), mat4.lookAt(eye, [10, 20, 0], [0, 1, 0]));
  const planes = frustumPlanes(clip);
  const isIn = (p: number[]) => planes.every(([a, b, c, d]) => a * p[0] + b * p[1] + c * p[2] + d >= 0);
  const up = Math.tan(0.5) * 100;
  expect(isIn([10, 20, -70])).toBe(true);
  expect([up * 0.99, up * 1.01].map((y) => isIn([10, 20 + y, -70]))).toEqual([true, false]);
  expect([up * 0.99, up * 1.01].map((y) => isIn([10, 20 - y, -70]))).toEqual([true, false]);
  expect([up * 1.49, up * 1.51].map((x) => isIn([10 + x, 20, -70]))).toEqual([true, false]);
  expect([up * 1.49, up * 1.51].map((x) => isIn([10 - x, 20, -70]))).toEqual([true, false]);
  expect(isIn([10, 20, 60])).toBe(false); // behind the eye
});

test.skipIf(!gpu)('a grid that is all loaded reads as the file does', async () => {
  const stream = await open();
  expect(stream.status.loaded).toBeLessThan(10);
  stream.update([everything]);
  expect(stream.pending).toBeGreaterThan(100);
  await stream.settled();
  expect(stream.pending).toBe(0);
  const { loaded, loadedBytes, total, totalBytes } = stream.status;
  expect([loaded, loadedBytes]).toEqual([total, totalBytes]);
  const rays = randomRays(2000, 2);
  const hits = await traceRays(stream.device, arrays(stream), stream.textures, rays);
  checkHits(rays, hits);
  checkSame(hits, await traceFile(stream.device, await decodePicoVDB(bytes), rays));
  stream.destroy();
});

test.skipIf(!gpu)('the coarsest level is there from the start, and stands in for the others', async () => {
  const stream = await open();
  const rays = randomRays(2000, 3);
  const hits = await traceRays(stream.device, arrays(stream), stream.textures, rays);
  checkHits(rays, hits);
  expect(new Set(hits.filter((h) => h.distance >= 0).map((h) => h.grid))).toEqual(new Set([2]));
  stream.destroy();
});

test.skipIf(!gpu)('no ray slips through where levels meet', async () => {
  const stream = await open();
  const random = mulberry32(4);
  const grids = new Set<number>();
  for (let k = 0; k < 6; k++) {
    // Planes at random leave some regions out. The eye is near, so all levels are wanted.
    const planes = Array.from({ length: 2 }, () => {
      const n = [random() - 0.5, random() - 0.5, random() - 0.5];
      return [...n, -n.reduce((d, v, a) => d + v * (C[a] + (random() - 0.5) * R), 0)];
    });
    stream.update([{ eye: C.map((v) => v + (random() - 0.5) * 2 * R), spread: 0.004, width: 0.5, planes }]);
    await stream.settled();
    const rays = [...randomRays(3000, 5 + k), ...randomRays(1000, 50 + k).map((ray) => ({ ...ray, width: 0.7, spread: 0.003 }))];
    const hits = await traceRays(stream.device, arrays(stream), stream.textures, rays);
    checkHits(rays.slice(0, 3000), hits.slice(0, 3000));
    for (const h of hits) if (h.distance >= 0) grids.add(h.grid);
    // A ray that spreads hits too, but perhaps in a coarser level.
    const exact = await traceRays(stream.device, arrays(stream), stream.textures, rays.slice(3000).map((ray) => ({ ...ray, width: 0, spread: 0 })));
    hits.slice(3000).forEach((h, i) => {
      if (h.distance >= 0 && exact[i].distance >= 0) expect(Math.abs(h.distance - exact[i].distance)).toBeLessThan(40);
    });
  }
  expect(grids).toEqual(new Set([0, 1, 2]));
  stream.destroy();
});

test.skipIf(!gpu)('bricks have samples of regions that came after them', async () => {
  const stream = await open();
  stream.update([{ eye: C, spread: 0 }]);
  await stream.settled();
  expect(stream.pending).toBe(0);
  const regions = [...stream.textures['regions'].values()];
  expect(regions.length).toBe(stream.status.total);
  expect(await countStale(stream.device, stream.textures, arrays(stream), regions)).toBe(0);
  stream.destroy();
}, 60_000);

test.skipIf(!gpu)('a small budget holds what is most visible', async () => {
  let reads = 0;
  const read = memoryRange(bytes);
  const budget = 6 << 20;
  const stream = await PicoVDBStream.open(await requestDevice(), (offset, size) => (reads++, read(offset, size)), { budget });
  expect(stream.buffers.leaves.size + stream.buffers.values.size + stream.textures.size).toBeLessThan(budget * 1.01);
  const loaded = async () => {
    const lowers = await readBackU32(stream.device, stream.buffers.lowers, stream.buffers.lowers.size / 4);
    return Array.from({ length: lowers.length / LOWER_U32 }, (_, i) => lowers[i * LOWER_U32] !== NONE);
  };
  // Close to the surface, on one side and then on the other.
  for (const side of [1, -1, 1]) {
    const eye: P = [C[0] + side * (R + 30), C[1], C[2]];
    stream.update([{ eye, spread: 0.003 }]);
    await stream.settled();
    expect(stream.pending).toBeGreaterThan(0); // not all of it fits
    const before = [reads, await loaded()] as const;
    // The same view again doesn't make regions take turns.
    for (let i = 0; i < 3; i++) {
      stream.update([{ eye, spread: 0.003 }]);
      await stream.settled();
    }
    expect([reads, await loaded()]).toEqual([...before]);
    const rays: Ray[] = [
      { origin: eye, dir: [-side, 0, 0], tmin: 0, tmax: 1e4 },
      { origin: [C[0] - side * (R + 30), C[1], C[2]], dir: [side, 0, 0], tmin: 0, tmax: 1e4 },
    ];
    const [near, far] = await traceRays(stream.device, arrays(stream), stream.textures, rays);
    expect(near.grid).toBe(0);
    expect(far.grid).toBeGreaterThan(0);
    const all = randomRays(1000, 9);
    checkHits(all, await traceRays(stream.device, arrays(stream), stream.textures, all));
  }
  stream.destroy();
  await expect(open({ budget: 1 << 16 })).rejects.toThrow('over the budget');
});

test.skipIf(!gpu)('coarse regions with few leaves leave none of a small budget empty', async () => {
  // A small ball over the corner of 8 regions, in 5 levels. So the coarse ones have a page for hardly any leaves.
  const levels = await Promise.all([1, 2, 4, 8, 16].map((scale) => makeFile((model) => model.union(sphere([0, 0, 0], 120 / scale)).union(sphere([1000 / scale, 0, 0], 120 / scale)))));
  const file = joinLevels(levels);
  for (const each of [file, asFog(file)]) {
    const bytes = await encodePicoVDB(each);
    const { regions } = await PicoVDBReader.open(memoryRange(bytes));
    const stream = await PicoVDBStream.open(await requestDevice(), memoryRange(bytes), { budget: 3 << 20 });
    stream.update([{ eye: [500, 0, 0], spread: 0, width: 1 }]);
    await stream.settled();
    expect(stream.pending).toBeGreaterThan(0);
    const lowers = await readBackU32(stream.device, stream.buffers.lowers, stream.buffers.lowers.size / 4);
    const leaves = regions.reduce((sum, region, i) => sum + (lowers[i * LOWER_U32] === NONE ? 0 : region.leaves), 0);
    expect(leaves).toBeGreaterThan((0.7 * stream.buffers.leaves.size) / (LEAF_U32 * 4));
    stream.destroy();
  }
});

test.skipIf(!gpu)('fog that is the same all over each slot needs no leaves', async () => {
  const device = await requestDevice();
  const file = asFog(await makeFile((model) => model.union(box([64, 64, 64], [80, 80, 80]))));
  // Each slot with a leaf is all inside instead.
  file.lowers.forEach((_, i) => {
    const word = (i % LOWER_U32) - 4;
    if (word >= 0 && word % 3 > 0) file.lowers[i] = 0; // no value and no child
  });
  file.leaves = new Uint32Array(0);
  Object.assign(file.grids[0], { boundsMin: [-24, -24, -24], boundsMax: [151, 151, 151] });
  const stream = await PicoVDBStream.open(device, memoryRange(await encodePicoVDB(file)));
  stream.update([everything]);
  await stream.settled();
  const [{ depth }] = await marchRays(device, arrays(stream), stream.textures, [{ origin: [-100, 60, 60], dir: [1, 0, 0], tmin: 0, tmax: 1e5 }]);
  expect(depth).toBeCloseTo(176, 1);
  stream.destroy();
});

test.skipIf(!gpu)('a view loads the levels that its rays read', async () => {
  const stream = await open();
  const spread = 0.0025;
  for (const eye of [[C[0] + 900, C[1] + 100, C[2]], [C[0], C[1] + 350, C[2] + 80], [C[0] + 3000, C[1], C[2]]] as P[]) {
    const away = Math.hypot(...eye.map((v, a) => v - C[a]));
    const clip = mat4.multiply(mat4.perspective(Math.min(0.9, 700 / away), 1, 0.1, 10000), mat4.lookAt(eye, C, [0, 0, 1]));
    stream.update([{ eye, spread, planes: frustumPlanes(clip) }]);
    await stream.settled();
    expect(stream.pending).toBe(0);
    // The rays of the view find what they would in the whole file.
    const unproject = mat4.inverse(clip);
    const rays: Ray[] = [];
    for (let y = -0.95; y < 1; y += 0.1) {
      for (let x = -0.95; x < 1; x += 0.1) {
        const [px, py, pz, w] = [0, 1, 2, 3].map((row) => unproject[row] * x + unproject[4 + row] * y + unproject[8 + row] * 0.5 + unproject[12 + row]);
        const to = [px / w - eye[0], py / w - eye[1], pz / w - eye[2]];
        const length = Math.hypot(...to);
        rays.push({ origin: eye, dir: to.map((v) => v / length) as P, tmin: 0, tmax: 1e5, spread });
      }
    }
    const [streamed, whole] = [await traceRays(stream.device, arrays(stream), stream.textures, rays), await traceFile(stream.device, await decodePicoVDB(bytes), rays)];
    checkSame(streamed, whole);
    expect(streamed.filter((h) => h.distance >= 0).length).toBeGreaterThan(20);
  }
  stream.destroy();
});

test.skipIf(!gpu)('a failed request is tried again', async () => {
  const read = memoryRange(bytes);
  let isDown = false;
  const errors: unknown[] = [];
  let loads = 0;
  const stream = await PicoVDBStream.open(await requestDevice(), async (offset, size) => {
    if (isDown) throw new Error('offline');
    return read(offset, size);
  }, { onerror: (error) => errors.push(error), onload: () => loads++ });
  isDown = true;
  stream.update([everything]);
  await stream.settled();
  expect(loads).toBe(0);
  expect(errors.length).toBeGreaterThan(0);
  expect(String(errors[0])).toContain('offline');
  isDown = false;
  while (stream.pending > 0) await Bun.sleep(50);
  expect(loads).toBeGreaterThan(100);
  const rays = randomRays(500, 12);
  checkHits(rays, await traceRays(stream.device, arrays(stream), stream.textures, rays));
  stream.destroy();
});

test.skipIf(!gpu)('a file comes in ranges, or whole from a server without them', async () => {
  const sent: number[] = [];
  using server = Bun.serve({
    port: 0,
    fetch(request) {
      const range = /^bytes=(\d+)-(\d+)$/.exec(request.headers.get('Range') ?? '');
      const path = new URL(request.url).pathname;
      if (path === '/missing') return new Response('', { status: 404 });
      if (path === '/whole' || !range) return sent.push(bytes.length), new Response(bytes);
      const part = bytes.slice(Number(range[1]), Number(range[2]) + 1);
      sent.push(part.length);
      return new Response(part, { status: 206, headers: { 'Content-Range': `bytes ${range[1]}-${Number(range[1]) + part.length - 1}/${bytes.length}` } });
    },
  });
  const device = await requestDevice();
  const total = () => sent.splice(0).reduce((n, size) => n + size, 0);
  const view: View = { eye: [C[0] + R + 100, C[1], C[2]], spread: 0.003, planes: [[1, 0, 0, -(C[0] + R * 0.8)]] };
  for (const [path, most] of [['ranges', bytes.length / 2], ['whole', bytes.length]] as const) {
    const stream = await PicoVDBStream.open(device, `${server.url}${path}`);
    stream.update([view]);
    await stream.settled();
    expect(stream.pending).toBe(0);
    const [hit] = await traceRays(device, arrays(stream), stream.textures, [{ origin: view.eye as P, dir: [-1, 0, 0], tmin: 0, tmax: 1e4 }]);
    expect(hit.grid).toBe(0);
    expect(Math.abs(hit.distance - 100)).toBeLessThan(0.05);
    expect(total()).toBeLessThanOrEqual(most);
    stream.destroy();
  }
  await expect(PicoVDBStream.open(device, `${server.url}missing`)).rejects.toThrow('404');
  await expect(urlRange(`${server.url}ranges`)(0, 8)).resolves.toEqual(bytes.slice(0, 8));
});

test.skipIf(!gpu)('each grid of a file has views of its own', async () => {
  const device = await requestDevice();
  const ballFile = (radius: number, format?: Format) => makeFile((model) => model.union(sphere([0, 0, 0], radius)), format);
  const [fine, coarse] = [await ballFile(60), await ballFile(30)];
  const none = new Uint32Array(0);
  for (const format of FORMATS) {
    // Two grids with two levels each, and one without voxels.
    let file = joinFiles(await ballFile(60, format), fine);
    const empty = { ...file.grids[1], upperStart: 0, upperCount: 0 };
    file = joinFiles(file, { names: ['c'], grids: [empty], roots: none, uppers: none, lowers: none, leaves: none, values: new Uint8Array(VALUES_START) });
    file = joinFiles(joinFiles(file, await ballFile(30, format)), coarse);
    file.names.splice(0, 5, 'a', 'b', 'c');
    file.grids[0].coarser = 3;
    file.grids[1].coarser = 4;
    const bytes = await encodePicoVDB(file);
    const stream = await PicoVDBStream.open(device, memoryRange(bytes));
    const rays = [0, 1, 2].map((grid): Ray => ({ grid, origin: [100, 1, 2], dir: [-1, 0, 0], tmin: 0, tmax: 1000 }));
    const levels = async () => (await traceRays(device, arrays(stream), stream.textures, rays)).map((h) => (h.distance < 0 ? null : h.grid));
    expect(await levels()).toEqual([3, 4, null]);
    stream.update([{ grid: 1, eye: [100, 0, 0], spread: 0.001 }]);
    await stream.settled();
    expect(await levels()).toEqual([3, 1, null]);
    stream.update([{ grid: 0, eye: [100, 0, 0], spread: 0.001 }, { grid: 2, eye: [0, 0, 0], spread: 0.001 }]);
    await stream.settled();
    checkSame(await traceRays(device, arrays(stream), stream.textures, rays), await traceFile(device, await decodePicoVDB(bytes), rays));
    stream.destroy();
  }
});
