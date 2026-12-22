// The renderer library, wgsl/picovdb.wgsl: value lookups and ray hits in
// files, as a renderer binds them.
import { expect, test } from 'bun:test';
import { createU32Buffer, hasWebGPU, readBackU32, requestDevice } from './gpu/device.ts';
import { Space, color, sphere, type Solid } from './model.ts';
import { FORMATS, joinFiles, storedAs } from './gpu/test_util.ts';
import { decodePicoVDB, encodePicoVDB, gridBytes, type PicoVDBFile } from './picovdb.ts';
import { picovdbWgsl } from './shaders.ts';

const gpu = await hasWebGPU();

type P = [number, number, number];
type Ray = { origin: P; dir: P; tmin: number; tmax: number; grid?: number; pixelWidth?: number };

const harness = /* wgsl */ `
@group(0) @binding(0) var<storage> picovdb_grids: array<PicoVDBGrid>;
@group(0) @binding(1) var<storage> picovdb_roots: array<PicoVDBRoot>;
@group(0) @binding(2) var<storage> picovdb_uppers: array<PicoVDBUpper>;
@group(0) @binding(3) var<storage> picovdb_lowers: array<PicoVDBLower>;
@group(0) @binding(4) var<storage> picovdb_leaves: array<PicoVDBLeaf>;
@group(0) @binding(5) var<storage> picovdb_buffer: array<u32>;
@group(0) @binding(6) var<storage> rays: array<array<vec4f, 3>>; // origin tmin, direction tmax, grid and pixel width
@group(0) @binding(7) var<storage, read_write> results: array<array<vec4f, 2>>; // value at origin, hit distance or -1, any hit, grid that was read; paint at the hit

@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let level = picovdbGetLevel(u32(rays[id.x][2].x), rays[id.x][2].y);
    let ray = array(rays[id.x][0] / level.scale, vec4f(rays[id.x][1].xyz, rays[id.x][1].w / level.scale));
    var acc: PicoVDBReadAccessor;
    picovdbReadAccessorInit(&acc, level.grid);
    let value = picovdbGetValue(acc.grid, picovdbReadAccessorGetLevelIndex(&acc, vec3i(floor(ray[0].xyz))).index);
    var distance = -1.0;
    var normal: vec3f;
    var iterations: u32;
    if (!picovdbHDDAZeroCrossing(&acc, ray[0].xyz, ray[0].w, ray[1].xyz, ray[1].w, 0.0, &distance, &normal, &iterations)) {
        distance = -1.0 / level.scale;
    }
    let any_hit = picovdbHDDAZeroCrossingAnyHit(&acc, ray[0].xyz, ray[0].w, ray[1].xyz, ray[1].w);
    results[id.x][0] = vec4f(value, distance * level.scale, select(0.0, 1.0, any_hit), f32(level.grid));
    results[id.x][1] = picovdbSampleColor(&acc, ray[0].xyz + ray[1].xyz * distance);
}
`;

/** Traces rays through the grids of a file, and looks up the value at each origin. */
async function trace(device: GPUDevice, file: PicoVDBFile, rays: Ray[]): Promise<{ value: number; distance: number; anyHit: boolean; grid: number; paint: number[] }[]> {
  const upload = (b: Uint8Array<ArrayBuffer> | Uint32Array<ArrayBuffer>) => createU32Buffer(device, new Uint32Array(b.buffer, b.byteOffset, b.byteLength / 4));
  const rayData = new Float32Array(rays.flatMap((r) => [...r.origin, r.tmin, ...r.dir, r.tmax, r.grid ?? 0, r.pixelWidth ?? 0, 0, 0]));
  const results = createU32Buffer(device, new Uint32Array(rays.length * 8));
  const module = device.createShaderModule({ code: harness + picovdbWgsl });
  const pipeline = device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint: 'main' } });
  const buffers = [
    ...[gridBytes(file.grids), file.roots, file.uppers, file.lowers, file.leaves, file.values].map(upload),
    createU32Buffer(device, new Uint32Array(rayData.buffer)),
    results,
  ];
  const encoder = device.createCommandEncoder();
  const pass = encoder.beginComputePass();
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } })) }));
  pass.dispatchWorkgroups(rays.length);
  pass.end();
  device.queue.submit([encoder.finish()]);
  const out = new Float32Array((await readBackU32(device, results, rays.length * 8)).buffer);
  return rays.map((_, i) => ({ value: out[i * 8], distance: out[i * 8 + 1], anyHit: out[i * 8 + 2] === 1, grid: out[i * 8 + 3], paint: [...out.subarray(i * 8 + 4, i * 8 + 8)] }));
}

const X: P = [1, 0, 0];
const fileOf = async (solid: Solid) => decodePicoVDB(await solid.toPvdb());

test.skipIf(!gpu)('rays hit a sphere at its surface, within their range', async () => {
  const space = new Space(await requestDevice());
  const c: P = [100, 100, 100];
  using ball = await space.solid(sphere(c, 20));
  const from: P = [40, 100.5, 100.5];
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
  expect(hit.anyHit).toBe(true);
  for (const r of [short, shorter, miss, behind]) expect([r.distance, r.anyHit]).toEqual([-1, false]);
  expect(hit.value).toBe(3);
  expect(inside.value).toBe(-3);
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
    expect(wrong.anyHit).toBe(false);
    expect(Math.abs(value.value - 1)).toBeLessThan(step);
  }
});

test.skipIf(!gpu)('a pixel reads the coarsest level whose voxels fit in it', async () => {
  const space = new Space(await requestDevice());
  using full = await space.solid(sphere([100, 100, 100], 40));
  using half = await space.solid(sphere([50, 50, 50], 20));
  using quarter = await space.solid(sphere([25, 25, 25], 10));
  const file = joinFiles(joinFiles(await fileOf(full), await fileOf(half)), await fileOf(quarter));
  file.names.length = 1;
  file.grids[0].coarser = 1;
  file.grids[1].coarser = 2;
  const widths = [0, 1.9, 2, 3.9, 4, 1000];
  const hits = await trace(space.device, file, widths.map((pixelWidth) => ({ origin: [20, 100, 100], dir: X, tmin: 0, tmax: 100, pixelWidth })));
  expect(hits.map((h) => h.grid)).toEqual([0, 0, 1, 1, 2, 2]);
  // The distance is the same on every level, in voxels of the full resolution.
  for (const h of hits) {
    expect(Math.abs(h.distance - 40)).toBeLessThan(0.05);
    expect(h.anyHit).toBe(true);
  }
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
  expect(whiteHit.anyHit && bareHit.anyHit && red.anyHit).toBe(true);
  close(whiteHit.paint, [1, 1, 1, 1]);
  expect(bareHit.paint).toEqual([0, 0, 0, 0]);
  close(red.paint, [0.2, 0, 0, 0.5]);
  close(green.paint, [0, 0.6, 0, 1]);
  // Between two voxels the light blends. The thinner paint counts for less.
  close(middle.paint, [(0.2 * 0.5) / 1.5, 0.6 / 1.5, 0, 0.75]);
  close(near.paint, [(0.2 * 0.5 * 0.25) / 0.875, (0.6 * 0.75) / 0.875, 0, 0.875]);
});
