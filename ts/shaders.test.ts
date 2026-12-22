// The renderer library, wgsl/picovdb.wgsl: value lookups and ray hits
// against files written by the modelling API.
import { expect, test } from 'bun:test';
import { createU32Buffer, hasWebGPU, readBackU32, requestDevice } from './gpu/device.ts';
import { Space, sphere, type Solid } from './model.ts';
import { PicoVDBFile } from './picovdb.ts';
import { picovdbWgsl } from './shaders.ts';

const gpu = await hasWebGPU();

type P = [number, number, number];
type Ray = { origin: P; dir: P; tmin: number; tmax: number };

const harness = /* wgsl */ `
@group(0) @binding(0) var<storage> picovdb_grids: array<PicoVDBGrid>;
@group(0) @binding(1) var<storage> picovdb_roots: array<PicoVDBRoot>;
@group(0) @binding(2) var<storage> picovdb_uppers: array<PicoVDBUpper>;
@group(0) @binding(3) var<storage> picovdb_lowers: array<PicoVDBLower>;
@group(0) @binding(4) var<storage> picovdb_leaves: array<PicoVDBLeaf>;
@group(0) @binding(5) var<storage> picovdb_buffer: array<u32>;
@group(0) @binding(6) var<storage> rays: array<array<vec4f, 2>>; // origin tmin, direction tmax
@group(0) @binding(7) var<storage, read_write> results: array<vec4f>; // value at origin, hit distance or -1, any hit

@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let ray = rays[id.x];
    var acc: PicoVDBReadAccessor;
    picovdbReadAccessorInit(&acc, 0u);
    let value = picovdbGetValue(0u, picovdbReadAccessorGetLevelIndex(&acc, vec3i(floor(ray[0].xyz))).index);
    var distance = -1.0;
    var normal: vec3f;
    var iterations: u32;
    if (!picovdbHDDAZeroCrossing(&acc, ray[0].xyz, ray[0].w, ray[1].xyz, ray[1].w, 0.0, &distance, &normal, &iterations)) {
        distance = -1.0;
    }
    let any_hit = picovdbHDDAZeroCrossingAnyHit(&acc, ray[0].xyz, ray[0].w, ray[1].xyz, ray[1].w);
    results[id.x] = vec4f(value, distance, select(0.0, 1.0, any_hit), 0.0);
}
`;

/** Traces rays through a solid's file, and looks up the value at each origin. */
async function trace(solid: Solid, rays: Ray[]): Promise<{ value: number; distance: number; anyHit: boolean }[]> {
  const { device } = solid.space;
  const file = new PicoVDBFile(await solid.toPvdb());
  const upload = (b: Uint8Array<ArrayBuffer>) => createU32Buffer(device, new Uint32Array(b.buffer, b.byteOffset, b.byteLength / 4));
  const rayData = new Float32Array(rays.flatMap((r) => [...r.origin, r.tmin, ...r.dir, r.tmax]));
  const results = createU32Buffer(device, new Uint32Array(rays.length * 4));
  const module = device.createShaderModule({ code: harness + picovdbWgsl });
  const pipeline = device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint: 'main' } });
  const buffers = [
    ...[file.gridsBuffer, file.rootsBuffer, file.uppersBuffer, file.lowersBuffer, file.leavesBuffer, file.dataBuffer].map(upload),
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
  const out = new Float32Array((await readBackU32(device, results, rays.length * 4)).buffer);
  return rays.map((_, i) => ({ value: out[i * 4], distance: out[i * 4 + 1], anyHit: out[i * 4 + 2] === 1 }));
}

const X: P = [1, 0, 0];

test.skipIf(!gpu)('rays hit a sphere at its surface, within their range', async () => {
  const space = new Space(await requestDevice());
  const c: P = [100, 100, 100];
  using ball = await space.solid(sphere(c, 20));
  const from: P = [40, 100.5, 100.5];
  const [hit, short, shorter, miss, behind, inside] = await trace(ball, [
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

test.skipIf(!gpu)('the root table padding is not a tile', async () => {
  const space = new Space(await requestDevice());
  // One upper node away from the origin. The file pads its roots with key 0,
  // the key of the tile at the origin.
  using ball = await space.solid(sphere([5000, 100, 100], 20));
  const file = new PicoVDBFile(await ball.toPvdb());
  expect(file.header.upperCount).toBe(1);
  expect(file.getRootCountPadded()).toBe(2);
  // The same offsets inside the tile at the origin are empty.
  const [there, here] = await trace(ball, [
    { origin: [5000, 100, 100], dir: X, tmin: 0, tmax: 1 },
    { origin: [5000 - 4096, 100, 100], dir: X, tmin: 0, tmax: 1 },
  ]);
  expect(there.value).toBe(-3);
  expect(here.value).toBe(3);
});
