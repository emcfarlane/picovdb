// Sequences: which grids are a frame, what the texture has, and when frames are loaded.
import { expect, test } from 'bun:test';
import { sphere } from './edit.ts';
import { asFog, hasWebGPU, joinFiles, makeFile, readBackU32, requestDevice, voxelsOf, wasm } from './gpu/test_util.ts';
import { NONE, PicoVDBReader, encodePicoVDB, memoryRange, type PicoVDBFile, type ReadRange } from './picovdb.ts';
import { PicoVDBSequence, framesOf } from './sequence.ts';

const gpu = wasm && (await hasWebGPU());

/** Fog in a ball that is over the corner of 8 regions, or no fog at all. */
type Ball = { r: number; x?: number; most?: number };
const ball = async (name: string, { r, x = 0, most = 1 }: Ball) => {
  const file = asFog(await makeFile((model) => r > 0 && model.union(sphere([x, 1, 2], r)), 'u16'));
  return { ...file, names: [name], grids: file.grids.map((grid) => ({ ...grid, valueMin: grid.valueMin * most, valueScale: grid.valueScale * most, inside: most })) };
};

/** Checks the texture against a ball for each of its first channels. Without one a channel is 0. */
async function expectFrame({ device, texture, origin, size }: PicoVDBSequence, balls: (Ball | null)[]): Promise<void> {
  const [width, height, depth] = size;
  const pitch = Math.ceil((width * 8) / 256) * 256;
  const buffer = device.createBuffer({ size: pitch * height * depth, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
  const encoder = device.createCommandEncoder();
  encoder.copyTextureToBuffer({ texture }, { buffer, bytesPerRow: pitch, rowsPerImage: height }, [width, height, depth]);
  device.queue.submit([encoder.finish()]);
  const texels = new Float16Array((await readBackU32(device, buffer, buffer.size / 4)).buffer);
  let worst = 0;
  for (let z = 0; z < depth; z++) {
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        for (let channel = 0; channel < 4; channel++) {
          const ball = balls[channel];
          const distance = ball && ball.r > 0 ? Math.hypot(x + origin[0] - (ball.x ?? 0), y + origin[1] - 1, z + origin[2] - 2) - ball.r : 3;
          const expected = Math.min(Math.max(0.5 - distance / 6, 0), 1) * (ball?.most ?? 1);
          worst = Math.max(worst, Math.abs(texels[((z * height + y) * pitch) / 2 + x * 4 + channel] - expected));
        }
      }
    }
  }
  expect(worst).toBeLessThan(5e-4); // of half floats and u16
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
});

test.skipIf(!gpu)('the texture has each frame', async () => {
  const device = await requestDevice();
  // The first one has no fog, and the third no flame. The last is larger than all before.
  const frames: Ball[][] = [[{ r: 0 }, { r: 0, most: 0.5 }], [{ r: 5 }, { r: 9, x: 20, most: 0.5 }], [{ r: 7, x: -3 }], [{ r: 22, x: 5 }, { r: 6, most: 0.25 }]];
  const files = await Promise.all(frames.flatMap((balls) => balls.map((part, i) => ball(['density', 'flame'][i], part))));
  const sequence = await PicoVDBSequence.open(device, memoryRange(await encodePicoVDB(files.reduce(joinFiles))), { ahead: 99 });
  expect(sequence.count).toBe(4);
  expect(sequence.channels).toEqual(['density', 'flame']);
  sequence.largest.forEach((v, i) => expect(v).toBeCloseTo([1, 0.5][i], 5));
  expect(sequence.size.map((v) => v % 8)).toEqual([0, 0, 0]);
  await expectFrame(sequence, frames[0]);
  while (!sequence.show(3)) await Bun.sleep(1);
  await expectFrame(sequence, frames[3]);
  for (const frame of [1, 2, 0]) {
    expect(sequence.show(frame)).toBe(true);
    await expectFrame(sequence, frames[frame]);
  }
  sequence.destroy();
});

test.skipIf(!gpu)('frames are loaded ahead, and again after an error', async () => {
  const device = await requestDevice();
  const balls = [3, 4, 5, 6, 7, 8].map((r) => ({ r }));
  const bytes = await encodePicoVDB((await Promise.all(balls.map((part) => ball('density', part)))).reduce(joinFiles));
  const reader = await PicoVDBReader.open(memoryRange(bytes));
  /** The frames that were asked for since the last look. */
  const asked = new Set<number>();
  let isBroken = false;
  const read: ReadRange = async (offset, size) => {
    reader.regions.forEach((region) => {
      if (region.offset >= offset && region.offset < offset + size) asked.add(region.grid);
    });
    if (isBroken) throw new Error('no network');
    return bytes.subarray(offset, offset + size);
  };
  const look = () => {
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
    ahead: 2,
    onload: () => loads++,
    onerror: (error) => errors.push(error),
  });
  expect(look()).toEqual([0, 1, 2]);
  await until(() => loads === 2);
  expect(sequence.show(1)).toBe(true);
  expect(look()).toEqual([3]);
  expect(sequence.show(5)).toBe(false); // it was not among the next ones
  expect(look()).toEqual([5]);
  await until(() => sequence.show(5));
  expect(look()).toEqual([]); // the next ones are 0 and 1, which stay in memory
  await expectFrame(sequence, [balls[5]]);

  isBroken = true;
  expect(sequence.show(4)).toBe(false);
  await until(() => errors.length > 0);
  expect(errors).toHaveLength(1);
  expect(sequence.show(4)).toBe(false);
  expect(look()).toEqual([4]); // once, not at every call
  await expectFrame(sequence, [balls[5]]);
  isBroken = false;
  const before = loads;
  await until(() => loads > before); // nobody asks again
  expect(sequence.show(4)).toBe(true);

  // It reads no frame twice, and what it keeps is right.
  look();
  for (let i = 0; i < 12; i++) {
    await until(() => sequence.show(i % 6));
    await expectFrame(sequence, [balls[i % 6]]);
  }
  expect(look()).toEqual([]);
  expect(sequence.show(3)).toBe(false); // it is no longer next, so it left the memory
  sequence.destroy();
});

test.skipIf(!gpu)('a file that is no sequence of fog does not open', async () => {
  const device = await requestDevice();
  const open = async (...files: PicoVDBFile[]) => PicoVDBSequence.open(device, memoryRange(await encodePicoVDB(files.reduce(joinFiles))));
  await expect(open(await makeFile((model) => model.union(sphere([0, 0, 0], 5))))).rejects.toThrow('only have fog');
  await expect(open(...(await Promise.all(['a', 'b', 'c', 'd', 'e'].map((name) => ball(name, { r: 3 })))))).rejects.toThrow('5 grids');
  await expect(open(await ball('a', { r: 0 }))).rejects.toThrow('empty');
  // How much is too much depends on the GPU, so this error is made up.
  const pop = device.popErrorScope.bind(device);
  device.popErrorScope = async () => {
    device.popErrorScope = pop;
    return (await pop()) ?? new GPUOutOfMemoryError('');
  };
  await expect(open(await ball('a', { r: 3 }))).rejects.toThrow('no memory for frames of 16 × 16 × 24 voxels');
});
