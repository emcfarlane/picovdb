// Edge cases of the modelling API: empty solids, shapes that ignore their
// arguments, and arguments out of range.
import { expect, test } from 'bun:test';
import { hasWebGPU, requestDevice } from './gpu/device.ts';
import { checkAnalytic } from './gpu/test_util.ts';
import { Space, box, capsule, cylinder, sphere } from './model.ts';
import { decodePicoVDB } from './picovdb.ts';

const gpu = await hasWebGPU();

type P = [number, number, number];
const c: P = [100.3, 97.2, 88.9];
const ball = (r: number) => (p: P) => Math.hypot(p[0] - c[0], p[1] - c[1], p[2] - c[2]) - r;

test.skipIf(!gpu)('every operation accepts an empty solid', async () => {
  const space = new Space(await requestDevice());
  using empty = space.empty();
  using a = await space.solid(sphere(c, 12));
  for (const op of [
    empty.subtract(a),
    empty.subtract(sphere(c, 5)),
    empty.intersect(a),
    a.intersect(empty),
    empty.offset(2),
    empty.translate([8, 0, 0]),
    empty.translate([1, 2, 3]),
    empty.union(empty),
  ]) {
    using s = await op;
    expect(s.leafCount).toBe(0);
    expect(s.bounds).toBeNull();
  }
  using grown = await empty.union(sphere(c, 12));
  await checkAnalytic(space.device, grown.grid, ball(12), space.halfWidth, 'union into empty');
});

test.skipIf(!gpu)('an emptied solid has no position', async () => {
  const space = new Space(await requestDevice());
  // The box is far from the ball, over the 8192 voxel extent of one solid.
  using emptied = await space.solid(sphere(c, 12)).subtract(sphere(c, 40));
  using far = await emptied.union(box([20000, 0, 0], [8, 8, 8]));
  expect(far.leafCount).toBeGreaterThan(0);
});

test.skipIf(!gpu)('offsets of zero, past nothing, and not a number', async () => {
  const space = new Space(await requestDevice());
  const hw = space.halfWidth;
  using a = await space.solid(sphere(c, 12));
  {
    using same = await a.offset(0);
    await checkAnalytic(space.device, same.grid, ball(12), hw, 'offset 0');
  }
  // The copy is gone. The source must be untouched.
  await checkAnalytic(space.device, a.grid, ball(12), hw, 'source after offset 0');
  using gone = await a.offset(-30);
  expect(gone.leafCount).toBe(0);
  for (const amount of [NaN, Infinity]) await expect(a.offset(amount).then()).rejects.toThrow('finite');
});

test.skipIf(!gpu)('a shape function may ignore args', async () => {
  const space = new Space(await requestDevice(), {
    shapes: 'fn unit(p: vec3<f32>) -> f32 { return length(p - vec3<f32>(20.0)) - 9.0; }',
  });
  using s = await space.solid({ fn: 'unit', bounds: { min: [11, 11, 11], max: [29, 29, 29] } });
  await checkAnalytic(space.device, s.grid, (p) => Math.hypot(p[0] - 20, p[1] - 20, p[2] - 20) - 9, space.halfWidth, 'argless shape');
});

test.skipIf(!gpu)('capsules and cylinders without a length', async () => {
  const space = new Space(await requestDevice());
  using dot = await space.solid(capsule(c, c, 9));
  await checkAnalytic(space.device, dot.grid, ball(9), space.halfWidth, 'point capsule');
  expect(() => cylinder(c, c, 9)).toThrow('distinct');
});

test.skipIf(!gpu)('intersect takes a shape', async () => {
  const space = new Space(await requestDevice());
  using a = await space.solid(sphere(c, 12));
  const other: P = [c[0] + 8, c[1], c[2]];
  using lens = await a.intersect(sphere(other, 12));
  await checkAnalytic(space.device, lens.grid, (p) => Math.max(ball(12)(p), Math.hypot(p[0] - other[0], p[1] - other[1], p[2] - other[2]) - 12), space.halfWidth, 'shape intersect');
});

test.skipIf(!gpu)('a carve over a huge solid needs bounds', async () => {
  const space = new Space(await requestDevice(), {
    shapes: 'fn below(p: vec3<f32>) -> f32 { return p.y - args[0].x; }',
  });
  // Two small solids whose shared box spans 1024^3 leaves.
  using pair = await space.solid(sphere([20, 20, 20], 10)).union(sphere([8000, 8000, 8000], 10));
  // The box would hold a billion leaves. Bounds make the same cut cheap.
  await expect(pair.subtract({ fn: 'below', args: [100] }).then()).rejects.toThrow('tighter bounds');
  using cut = await pair.subtract({ fn: 'below', args: [100], bounds: { min: [0, 0, 0], max: [100, 100, 100] } });
  expect(cut.leafCount).toBeGreaterThan(0);
  expect(cut.leafCount).toBeLessThan(pair.leafCount);
});

test.skipIf(!gpu)('a device without the kernel limits is rejected', async () => {
  const adapter = (await navigator.gpu.requestAdapter())!;
  const device = await adapter.requestDevice();
  expect(() => new Space(device)).toThrow('maxStorageBuffersPerShaderStage');
});

test.skipIf(!gpu)('meshes with bad input are rejected', async () => {
  const space = new Space(await requestDevice());
  const points = new Float32Array([0, 0, 0, 10, 0, 0, 0, 10, 0, 0, 0, 10]);
  const triangles = new Uint32Array([0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3]);
  using tetra = await space.fromMesh(points, triangles, 1);
  expect(tetra.leafCount).toBeGreaterThan(0);
  await expect(space.fromMesh(points, new Uint32Array([0, 1, 4]), 1).then()).rejects.toThrow('out of range');
  await expect(space.fromMesh(points, triangles, 0).then()).rejects.toThrow('not positive');
  await expect(space.fromMesh(points.map((v, i) => (i === 4 ? NaN : v)), triangles, 1).then()).rejects.toThrow('not finite');
});

test.skipIf(!gpu)('operations free every buffer but their results', async () => {
  const device = await requestDevice();
  const space = new Space(device);
  // The space keeps a lookup table, so count from here.
  const live = new Set<GPUBuffer>();
  const { createBuffer } = device;
  device.createBuffer = (descriptor) => {
    const buffer = createBuffer.call(device, descriptor);
    const destroy = buffer.destroy.bind(buffer);
    live.add(buffer);
    buffer.destroy = () => {
      live.delete(buffer);
      return destroy();
    };
    return buffer;
  };
  const points = new Float32Array([0, 0, 0, 40, 0, 0, 0, 40, 0, 0, 0, 40]);
  const triangles = new Uint32Array([0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3]);
  {
    using a = await space.solid(sphere(c, 20)).union(box([140, 97, 88], [12, 7, 9])).offset(3).translate([3, -5, 8]);
    using mesh = await space.fromMesh(points, triangles, 1);
    using both = await a.subtract(sphere(c, 9)).union(mesh).offset(-60);
    using loaded = space.fromPvdb(await decodePicoVDB(await a.toPvdb()));
    // Failures clean up too.
    await expect(a.union({ fn: 'missing', bounds: { min: c, max: c } }).then()).rejects.toThrow('missing');
    await expect(a.union(box([20000, 0, 0], [8, 8, 8])).then()).rejects.toThrow('extent');
    expect(both.leafCount).toBe(0);
    expect(live.size).toBe(4 * 3); // four solids of three buffers
  }
  expect(live.size).toBe(0);
});
