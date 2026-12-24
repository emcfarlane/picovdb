// Edits and imports with distances from the kernels: the same as without them.
import { expect, test } from 'bun:test';
import { Editor, box, capsule, sphere, type Color, type Placement } from '../edit.ts';
import { decodePicoVDB } from '../picovdb.ts';
import { importSTL } from '../stl.ts';
import { FillKernels } from './fill.ts';
import { hasWebGPU, readModel, requestDevice, voxelsOf, wasm, writeBinarySTL, type Voxel } from './test_util.ts';

const gpu = await hasWebGPU();

const RED: Color = [200 / 255, 30 / 255, 10 / 255, 1];
const BLUE: Color = [20 / 255, 60 / 255, 220 / 255, 1];

/**
 * Compares all voxels. A GPU rounds in another way, so where two things are as
 * near it may take the other one: `ties` is the share of voxels that this can move
 * by up to `most`, or in or out at the end of the band.
 */
function expectSame(expected: Map<string, Voxel>, actual: Map<string, Voxel>, { ties = 0, most = 0, band = 3 } = {}): void {
  let tied = 0;
  let recolored = 0;
  for (const place of new Set([...expected.keys(), ...actual.keys()])) {
    const [a, b] = [expected.get(place), actual.get(place)];
    const off = Math.abs(Math.abs(a?.value ?? band) - Math.abs(b?.value ?? band));
    if (off > most + 1e-4) throw new Error(`${b?.value} instead of ${a?.value} at ${place}`);
    if (off > 1e-4) tied++;
    if (!a || !b) continue;
    if (Math.abs(a.value) > 1e-4) expect(b.value < 0).toBe(a.value < 0);
    if (a.color !== b.color) recolored++;
  }
  expect(tied).toBeLessThanOrEqual(ties * expected.size);
  expect(recolored).toBeLessThanOrEqual(0.001 * expected.size);
}

/** A ball and a box, over the corner of eight regions. */
const solid = (editor: Editor) => editor.create({ format: 'f32' }).union(sphere([126.3, 4, -2], 21), { color: RED }).union(box([100, 10, 0], [30, 9, 9], 1), { color: BLUE });

test.skipIf(!gpu || !wasm)('kernels move the surface as the library does', async () => {
  const kernels = new FillKernels(await requestDevice());
  const editor = await Editor.load();
  using model = solid(editor);
  const before = await readModel(editor, model);
  // The last ones take two rounds, and shrinking has more ties.
  for (const [amount, ties] of [[2, 0.001], [-1.5, 0.001], [6.3, 0.001], [-4, 0.003], [11, 0.001], [-9, 0.015]]) {
    kernels.mostLeaves = amount > 6 ? 200 : 4096; // in many batches, or all in one
    using expected = model.copy().offset(amount);
    using actual = model.copy();
    await kernels.offset(actual, amount);
    const voxels = await readModel(editor, expected);
    expect(voxels.size).toBeGreaterThan(1000);
    expectSame(voxels, await readModel(editor, actual), { ties, most: 0.3 });
    expect(actual.undo()).toBe(true);
    expect(await readModel(editor, actual)).toEqual(before);
    expect(actual.undo()).toBe(false);
  }
}, 60_000);

test.skipIf(!gpu || !wasm)('kernels turn, scale and move as the library does', async () => {
  const kernels = new FillKernels(await requestDevice());
  const editor = await Editor.load();
  using model = solid(editor);
  using other = editor.create({ format: 'f32' }).union(capsule([0, 0, 0], [40, 5, 9], 8), { color: BLUE }).union(box([10, 0, 0], [6, 14, 5]), { color: RED });
  const rotation: Placement['rotation'] = [0.1, 0.7, 0.1, 0.7];
  const placements: Placement[] = [
    {},
    { move: [100, 11, -7] },
    { rotation, move: [100.2, 3, 4] },
    { rotation, move: [100, 3, 4], scale: 0.7 }, // the band ends early
    { rotation, move: [100, 3.7, 4], scale: 2.3 },
    { rotation, move: [105, 3.7, 14], scale: 0.3 }, // from a coarser level
  ];
  for (const placement of placements) {
    for (const op of ['union', 'subtract', 'intersect'] as const) {
      kernels.mostLeaves = op === 'union' ? 50 : 4096;
      using expected = model.copy()[op](other, placement);
      using actual = model.copy();
      await kernels[op](actual, other, placement);
      expectSame(await readModel(editor, expected), await readModel(editor, actual));
    }
  }
  // It can be both.
  using twice = model.copy();
  await kernels.union(twice, twice, { move: [0, 30, 0] });
  using expected = model.copy().union(model, { move: [0, 30, 0] });
  expectSame(await readModel(editor, expected), await readModel(editor, twice));
}, 60_000);

test.skipIf(!gpu || !wasm)('kernels measure meshes as the library does', async () => {
  const kernels = new FillKernels(await requestDevice());
  // A long box with narrow sides, a turned one that is next to nothing thick, and a
  // ball in one corner of a region.
  const points: number[] = [];
  const triangles: number[] = [];
  const quad = (a: number, b: number, c: number, d: number) => triangles.push(a, b, c, a, c, d);
  for (let i = 0; i < 8; i++) points.push(i & 4 ? 30 : -9.37, i & 2 ? 0.31 : 0.1, i & 1 ? 4.03 : 1.2);
  quad(0, 1, 3, 2), quad(4, 6, 7, 5), quad(0, 4, 5, 1), quad(2, 3, 7, 6), quad(0, 2, 6, 4), quad(1, 5, 7, 3);
  const box = [...points];
  for (let i = 0; i < 8; i++) {
    const [x, y, z] = [box[3 * i], i & 2 ? 0.0004 : 0, box[3 * i + 2]];
    points.push(0.8 * x - 0.36 * y - 0.48 * z, 0.6 * x + 0.48 * y + 0.64 * z - 20, 0.8 * y - 0.6 * z);
  }
  triangles.push(...triangles.map((corner) => corner + 8));
  const [stacks, slices] = [40, 60];
  const first = points.length / 3;
  for (let i = 0; i <= stacks; i++) {
    for (let j = 0; j < slices; j++) {
      const [u, v] = [(i / stacks) * Math.PI, (j / slices) * 2 * Math.PI];
      points.push(31.7 + 5 * Math.sin(u) * Math.cos(v), 31.2 + 5 * Math.sin(u) * Math.sin(v), 31.9 + 5 * Math.cos(u));
    }
  }
  const at = (i: number, j: number) => first + i * slices + (j % slices);
  for (let i = 0; i < stacks; i++) for (let j = 0; j < slices; j++) quad(at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1));
  const stl = writeBinarySTL(new Float32Array(points), new Uint32Array(triangles));
  for (const halfWidth of [0.7, 3, 9]) {
    kernels.mostLeaves = halfWidth === 3 ? 100 : 4096;
    const options = { voxelsPerUnit: 4, halfWidth, maxLevels: 0 };
    const expected = await importSTL(stl, options);
    const actual = await importSTL(stl, { ...options, kernels });
    expect(expected.stats.activeVoxels).toBeGreaterThan(5000);
    expect(Math.abs(expected.stats.activeVoxels - actual.stats.activeVoxels)).toBeLessThan(0.001 * expected.stats.activeVoxels);
    const [a, b] = [voxelsOf(await decodePicoVDB(expected.bytes)), voxelsOf(await decodePicoVDB(actual.bytes))];
    // Up to a voxel there are no ties.
    const near = (voxels: Map<string, Voxel>) => new Map([...voxels].filter(([place]) => Math.abs(a.get(place)?.value ?? halfWidth) < 1));
    expectSame(near(a), near(b), { band: halfWidth });
    expectSame(a, b, { ties: 0.02, most: 0.3, band: halfWidth });
  }
  await expect(importSTL(stl, { voxelsPerUnit: 4, halfWidth: 17, kernels })).rejects.toThrow('invalid options');
}, 60_000);

test.skipIf(!gpu || !wasm)('a model waits for its kernel, and stays as it was after an error', async () => {
  const device = await requestDevice();
  const kernels = new FillKernels(device);
  const editor = await Editor.load();
  using model = solid(editor);
  using other = editor.create({ format: 'f32' }).union(sphere([90, 0, 0], 12));
  const before = await readModel(editor, model);
  const running = kernels.union(model, other, { scale: 1.5 });
  const dab = { from: [100, 0, 0] as [number, number, number], radius: 4 };
  for (const one of [model, other]) {
    expect(() => one.stroke({ kind: 'add' }, [dab])).toThrow('still at work');
    expect(() => one.offset(1)).toThrow('still at work');
    expect(() => one.undo()).toThrow('still at work');
    expect(() => one.free()).toThrow('still at work');
  }
  await expect(kernels.offset(model, 1)).rejects.toThrow('still at work');
  expect(await readModel(editor, model)).toEqual(before); // it can still be read
  await running;
  expect(model.undo()).toBe(true);
  expect(await readModel(editor, model)).toEqual(before);

  // A buffer that a kernel can't bind makes the GPU leave the work out.
  const createBuffer = device.createBuffer;
  device.createBuffer = (descriptor) => createBuffer.call(device, descriptor.label === 'disks' ? { ...descriptor, usage: GPUBufferUsage.COPY_DST } : descriptor);
  await expect(kernels.offset(model, 1)).rejects.toThrow('the GPU failed');
  device.createBuffer = createBuffer;
  expect(await readModel(editor, model)).toEqual(before);
  await kernels.offset(model, 1);
  expect((await readModel(editor, model)).size).toBeGreaterThan(before.size);
  await expect(kernels.offset(model, Infinity)).rejects.toThrow('invalid options');
  model.stroke({ kind: 'add' }, [dab]);
});

test.skipIf(!gpu || !wasm)('kernels free their buffers, also after an error', async () => {
  const device = await requestDevice();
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
  const kernels = new FillKernels(device);
  const editor = await Editor.load();
  using model = solid(editor);
  await kernels.offset(model, 9);
  await kernels.union(model, model, { scale: 0.5 });
  const { pushErrorScope } = device;
  let most = 0;
  device.pushErrorScope = (filter) => {
    most = Math.max(most, live.size);
    if (live.size > 5) throw new Error('lost');
    return pushErrorScope.call(device, filter);
  };
  kernels.mostLeaves = 50;
  await expect(kernels.offset(model, 1)).rejects.toThrow('lost');
  expect(most).toBeGreaterThan(5);
  expect(live.size).toBe(0);
});
