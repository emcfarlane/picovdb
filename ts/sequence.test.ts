// Sequences: which grids are a frame, what shaders find of it, and when frames are loaded.
import { expect, spyOn, test } from 'bun:test';
import { sphere } from './edit.ts';
import { asFog, hasWebGPU, joinFiles, makeFile, marchRays, requestDevice, traceRays, voxelsOf, wasm, type Ray } from './gpu/test_util.ts';
import { NONE, PicoVDBReader, encodePicoVDB, memoryRange, type ReadRange } from './picovdb.ts';
import { PicoVDBSequence, framesOf } from './sequence.ts';

const gpu = wasm && (await hasWebGPU());

/** A ball of fog around [x, 1, 2], next to the corner of 8 regions. A radius of 0 is no fog at all. */
type Ball = { r: number; x?: number; maxDensity?: number };
const ball = async (name: string, { r, x = 0, maxDensity }: Ball, scale = 1) => asFog(await makeFile((model) => r > 0 && model.union(sphere([x / scale, 1 / scale, 2 / scale], r / scale)), 'u16', name), maxDensity);

/** The fog on a ray that passes the middle of a ball at a distance. The edge of the ball is 6 voxels wide, in a coarser level 6 of its larger ones. */
function depthOf({ r, maxDensity = 1 }: Ball, away: number, scale: number): number {
  let sum = 0;
  for (let t = -60; t < 60 && r > 0; t += 0.01) sum += Math.min(Math.max(0.5 - (Math.hypot(t, away) - r) / scale / 6, 0), 1) * 0.01;
  return sum * maxDensity;
}

/** Checks each grid of the frame that shows against a ball. Pixels are as wide as the voxels of the level that they should read. */
async function expectFrame({ device, buffers, textures }: PicoVDBSequence, balls: Ball[], scale = 1): Promise<void> {
  const rays: Ray[] = [];
  const expected: number[] = [];
  balls.forEach((ball, grid) => {
    for (let axis = 0; axis < 3; axis++) {
      for (const away of [0.3, 0.6 * ball.r, 40]) {
        const origin: Ray['origin'] = [ball.x ?? 0, 1, 2];
        origin[(axis + 1) % 3] += away;
        origin[axis] -= 100;
        rays.push({ grid, origin, dir: [0, 1, 2].map((a) => (a === axis ? 1 : 0)) as Ray['dir'], tmin: 0, tmax: 1e5, width: scale });
        expected.push(depthOf(ball, away, scale));
      }
    }
  });
  (await marchRays(device, Object.values(buffers), textures, rays)).forEach(({ depth, isInOrder }, i) => {
    if (!isInOrder || !(Math.abs(depth - expected[i]) < 0.15 * scale)) throw new Error(`ray ${i} of grid ${rays[i].grid}: ${depth} is not ${expected[i]}`);
  });
}

test('a frame starts at each grid with the name of the first', () => {
  expect(framesOf(['density', 'flame', 'density', 'density', 'flame'])).toEqual([[0, 1], [2], [3, 4]]);
  expect(framesOf(['bunny'])).toEqual([[0]]);
  expect(framesOf([])).toEqual([]);
});

test.skipIf(!wasm)('some grids of a file are read as if they were alone', async () => {
  // They differ in the size of a value and in paint, and the last one is a level of the one before.
  const part = async (format: 'f32' | 'u16', r: number, color?: [number, number, number, number]) => makeFile((model) => model.union(sphere([r, 1, 2], r), color && { color }), format);
  const parts = [await part('u16', 5), await part('f32', 9, [1, 0, 0, 1]), await part('f32', 7, [0, 1, 0, 1])];
  const joined = parts.reduce(joinFiles);
  joined.names = ['a', 'b'];
  joined.grids[1].coarser = 2;
  const reader = await PicoVDBReader.open(memoryRange(await encodePicoVDB(joined)));
  for (const [i, part] of parts.entries()) {
    const file = await reader.readGrids([i]);
    expect(file.names).toEqual(joined.names.slice(i, i + 1));
    expect(file.grids[0].coarser).toBe(NONE);
    expect(voxelsOf(file)).toEqual(voxelsOf(part));
  }
  expect((await reader.readGrids([1, 2])).grids[0].coarser).toBe(1);
  const { grids } = await reader.readGrids([1, -1, 2]);
  expect([grids[0].coarser, grids[1].upperCount]).toEqual([2, 0]);
});

test.skipIf(!gpu)('shaders find each frame and its coarser levels in the same buffers and textures', async () => {
  const device = await requestDevice();
  // The second frame has only empty grids, and the third has no grid named flame. The last is larger than all before.
  const frames: Ball[][] = [[{ r: 10 }, { r: 12, x: 20, maxDensity: 0.5 }], [{ r: 0 }, { r: 0, maxDensity: 0.5 }], [{ r: 12, x: -3 }], [{ r: 22, x: 5 }, { r: 11, maxDensity: 0.25 }]];
  const files = await Promise.all([1, 2].flatMap((scale) => frames.flatMap((balls) => balls.map((part, i) => ball(['density', 'flame'][i], part, scale)))));
  const file = files.reduce(joinFiles);
  file.names.length /= 2; // the rest are the coarser levels
  file.names.forEach((_, i) => (file.grids[i].coarser = file.names.length + i));
  const sequence = await PicoVDBSequence.open(device, memoryRange(await encodePicoVDB(file)));
  expect(sequence.frameCount).toBe(4);
  expect(sequence.names).toEqual(['density', 'flame']);
  sequence.largestValues.forEach((v, i) => expect(v).toBeCloseTo([1, 0.5][i], 5));
  for (const frame of [0, 3, 1, 2, 0]) {
    while (!sequence.show(frame)) await Bun.sleep(1);
    for (const scale of [1, 2]) await expectFrame(sequence, [frames[frame][0], frames[frame][1] ?? { r: 0 }], scale);
  }
  sequence.destroy();
});

test.skipIf(!gpu)('rays do not look for anything in a grid without voxels', async () => {
  const device = await requestDevice();
  const file = joinFiles(await makeFile(() => {}), await makeFile((model) => model.union(sphere([0, 1, 2], 9))));
  // The converter gives such a grid a box that is inside out, as that adds nothing to the box around several grids.
  const [least, largest] = [-(2 ** 31), 2 ** 31 - 1];
  Object.assign(file.grids[0], { boundsMin: [largest, largest, largest], boundsMax: [least, least, least] });
  const { buffers, textures } = await PicoVDBSequence.open(device, memoryRange(await encodePicoVDB(file)));
  const rays: Ray[] = [[1, 0, 0], [0.6, -0.48, 0.64], [-0.6, -0.48, -0.64]].map((dir) => ({ origin: [5, 6, 7], dir: dir as Ray['dir'], tmin: 0, tmax: 1e5 }));
  for (const run of [marchRays, traceRays]) {
    expect((await run(device, Object.values(buffers), textures, rays)).map(({ steps }) => steps)).toEqual([0, 0, 0]);
  }
});

test.skipIf(!gpu)('solids play too, with their paint', async () => {
  const device = await requestDevice();
  const frames = [{ r: 5, color: [1, 0, 0, 1] }, { r: 9, color: [0, 1, 0, 1] }] as const;
  const files = await Promise.all(frames.map(({ r, color }) => makeFile((model) => model.union(sphere([0, 1, 2], r), { color: [...color] }), 'u8', 'ball')));
  const sequence = await PicoVDBSequence.open(device, memoryRange(await encodePicoVDB(files.reduce(joinFiles))));
  for (const [frame, { r, color }] of frames.entries()) {
    while (!sequence.show(frame)) await Bun.sleep(1);
    const [hit] = await traceRays(device, Object.values(sequence.buffers), sequence.textures, [{ origin: [-50, 1.2, 2.2], dir: [1, 0, 0], tmin: 0, tmax: 1e5 }]);
    expect(hit.distance).toBeCloseTo(50 - r, 1);
    expect(hit.paint).toEqual([...color]);
  }
  sequence.destroy();
});

test.skipIf(!gpu)('frames are loaded ahead, and again after an error', async () => {
  const device = await requestDevice();
  const balls = [3, 4, 5, 6, 7, 8].map((r) => ({ r }));
  const bytes = await encodePicoVDB((await Promise.all(balls.map((part) => ball('density', part)))).reduce(joinFiles));
  const reader = await PicoVDBReader.open(memoryRange(bytes));
  /** The frames that were asked for since the last takeAsked. */
  const asked = new Set<number>();
  let isBroken = false;
  const read: ReadRange = async (offset, size) => {
    reader.regions.forEach((region) => {
      if (region.offset >= offset && region.offset < offset + size) asked.add(region.grid);
    });
    if (isBroken) throw new Error('no network');
    return bytes.subarray(offset, offset + size);
  };
  const takeAsked = () => {
    const frames = [...asked].sort();
    asked.clear();
    return frames;
  };
  const until = async (isTrue: () => boolean) => {
    while (!isTrue()) await Bun.sleep(1);
  };
  let loads = 0;
  const errors: unknown[] = [];
  const sequence = await PicoVDBSequence.open(device, (offset, size) => (offset === 0 ? Promise.resolve(bytes.subarray(0, reader.regions[0].offset)) : read(offset, size)), {
    framesAhead: 2,
    onload: () => loads++,
    onerror: (error) => errors.push(error),
  });
  expect(takeAsked()).toEqual([0, 1, 2]);
  await until(() => loads === 2);
  expect(sequence.show(1)).toBe(true);
  expect(takeAsked()).toEqual([3]);
  expect(sequence.show(5)).toBe(false); // it was not among the next ones
  expect(takeAsked()).toEqual([5]);
  await until(() => sequence.show(5));
  expect(takeAsked()).toEqual([]); // the next ones are 0 and 1, and their part of the file is still in memory
  await expectFrame(sequence, [balls[5]]);

  isBroken = true;
  expect(sequence.show(4)).toBe(false);
  await until(() => errors.length > 0);
  expect(errors).toHaveLength(1);
  expect(sequence.show(4)).toBe(false);
  expect(takeAsked()).toEqual([4]); // once, not at every call
  await expectFrame(sequence, [balls[5]]);
  isBroken = false;
  const before = loads;
  await until(() => loads > before); // nobody asks again
  expect(sequence.show(4)).toBe(true);

  // It reads no frame twice, and what it keeps is right.
  takeAsked();
  for (let i = 0; i < 12; i++) {
    await until(() => sequence.show(i % 6));
    await expectFrame(sequence, [balls[i % 6]]);
  }
  expect(takeAsked()).toEqual([]);
  expect(sequence.show(3)).toBe(false); // it isn't among the next ones, so it has to be decoded again
  sequence.destroy();
});

test.skipIf(!gpu)('a sequence without anything in it, or without memory for it, does not open', async () => {
  const device = await requestDevice();
  const open = async (part: Ball) => PicoVDBSequence.open(device, memoryRange(await encodePicoVDB(await ball('a', part))));
  await expect(open({ r: 0 })).rejects.toThrow('empty');
  // How much is too much depends on the GPU, so this error is made up.
  spyOn(device, 'popErrorScope').mockResolvedValueOnce(new GPUOutOfMemoryError(''));
  await expect(open({ r: 3 })).rejects.toThrow('no memory');

  // A frame that is too large leaves nothing behind.
  Object.defineProperty(device, 'limits', { value: { maxStorageBufferBindingSize: 20_000 } });
  const created = spyOn(device, 'createBuffer');
  using destroyed = spyOn(GPUBuffer.prototype, 'destroy');
  device.pushErrorScope('validation');
  await expect(open({ r: 20 })).rejects.toThrow('over the 20000 byte');
  expect(created).toHaveBeenCalled();
  expect(destroyed).toHaveBeenCalledTimes(created.mock.calls.length);
  // It closed its error scopes, so the one from above is on top again.
  device.createBuffer({ size: 4, usage: 0 });
  expect(await device.popErrorScope()).toBeInstanceOf(GPUValidationError);
});
