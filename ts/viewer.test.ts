// Tests of viewer/: when it draws, and what.

import { afterEach, expect, jest, test } from 'bun:test';
import { Camera, steer } from '../viewer/camera.ts';
import { boxOfClips, createFigure } from '../viewer/figure.ts';
import { createFire } from '../viewer/fire.ts';
import { readGlb } from '../viewer/glb.ts';
import { GroundCamera } from '../viewer/ground.ts';
import { Loop, type Picture } from '../viewer/loop.ts';
import { Player } from '../viewer/player.ts';
import { Renderer, type View } from '../viewer/renderer.ts';
import { wobble } from '../viewer/wobble.ts';
import { box, capsule, sphere, type Model } from './edit.ts';
import { asFog, groundFile, hasWebGPU, joinFiles, makeFile, readTexture, requestDevice, uploadFile, wasm } from './gpu/test_util.ts';
import { PicoVDBTextures } from './gpu/textures.ts';
import { encodePicoVDB, memoryRange } from './picovdb.ts';
import { PicoVDBSequence } from './sequence.ts';

// --- The loop, with a browser and a GPU that only count time ---

const ROWS = 100;
afterEach(() => void jest.useRealTimers());

/** A loop whose GPU takes some milliseconds for a frame with a pixel for each of the page, and for a sample. */
function fakeLoop(frameMs: number, sampleMs = frameMs * 3, leastRatio = 0.25) {
  jest.useFakeTimers();
  globalThis.devicePixelRatio = 2;
  globalThis.requestAnimationFrame = (run) => Number(setTimeout(() => run(performance.now()), 16 - (performance.now() % 16)));
  const seen = { ratios: [] as number[], rowCount: ROWS, rows: 0, longest: 0, late: 0, shows: 0, measures: [] as [string, number][][] };
  let busyUntil = 0;
  const work = (ms: number) => (busyUntil = Math.max(busyUntil, performance.now()) + ms);
  const picture: Picture = {
    sections: ['surface', 'fog', 'light'],
    leastRatio,
    drawMoving(ratio, last = 'light') {
      if (last === 'light') seen.ratios.push(ratio);
      work(seen.late + frameMs * ratio * ratio * { surface: 0.25, fog: 0.5, light: 1 }[last]);
    },
    startStill() {
      seen.rows = 0;
      return seen.rowCount;
    },
    addSamples(_, count) {
      seen.rows += count;
      const ms = (sampleMs * count) / seen.rowCount;
      seen.longest = Math.max(seen.longest, ms);
      work(ms);
    },
    showStill: () => seen.shows++,
    done: () => new Promise((resolve) => setTimeout(resolve, busyUntil - performance.now())),
  };
  return { loop: new Loop(picture, (ends) => seen.measures.push([...ends])), seen };
}
const pass = (ms: number) => jest.advanceTimersByTimeAsync(ms);

test('a still picture gets sharper, and then the GPU rests', async () => {
  const { loop, seen } = fakeLoop(4);
  loop.changed();
  await pass(10_000);
  expect(seen.ratios).toEqual([1]); // one frame for one change
  expect(seen.rows).toBe(64 * ROWS);
  expect(jest.getTimerCount()).toBe(0);

  seen.rows = 0;
  loop.changed();
  await pass(100);
  loop.changed(); // too soon for a still picture
  await pass(100);
  expect(seen.rows).toBe(0);
  await pass(10_000);
  expect(seen.rows).toBe(64 * ROWS);
  expect(seen.ratios).toHaveLength(3);
  expect(jest.getTimerCount()).toBe(0);
});

test('a slow GPU gets fewer pixels while something moves, and a still picture in short pieces', async () => {
  const { loop, seen } = fakeLoop(100, 400);
  for (let i = 0; i < 60; i++) {
    loop.changed();
    await pass(16);
  }
  // A frame at this size takes about 12 ms.
  expect(seen.ratios.at(-1)).toBeCloseTo(Math.sqrt(12 / 100), 1);
  loop.always = false; // the next scene may be quicker
  await pass(1000);
  expect(seen.ratios.at(-1)).toBe(1);
  seen.longest = 0;
  await pass(20_000);
  expect(seen.longest).toBeLessThan(13);
  expect(seen.rows).toBeGreaterThanOrEqual(8 * ROWS);
  expect(seen.rows).toBeLessThan(20 * ROWS); // it stops after about 5 s
  expect(seen.shows).toBeGreaterThan(0);
  expect(jest.getTimerCount()).toBe(0);
});

test('a picture that is drawn as a whole gets one sample at a time, also after one with many rows', async () => {
  const { loop, seen } = fakeLoop(4, 50);
  loop.changed();
  await pass(10_000);
  Object.assign(seen, { rowCount: 1, longest: 0 });
  loop.changed();
  await pass(10_000);
  expect(seen.rows).toBeGreaterThanOrEqual(8);
  expect(seen.longest).toBe(50);
});

test('a still picture goes on after its tab was hidden', async () => {
  const { loop, seen } = fakeLoop(4);
  loop.changed();
  await pass(300);
  expect(seen.rows).toBeGreaterThan(0);
  const held: (() => void)[] = [];
  const { requestAnimationFrame } = globalThis;
  globalThis.requestAnimationFrame = (run) => held.push(() => run(0));
  await pass(60_000);
  expect(seen.rows).toBeLessThan(64 * ROWS);
  globalThis.requestAnimationFrame = requestAnimationFrame;
  held.forEach((run) => run());
  await pass(10_000);
  expect(seen.rows).toBe(64 * ROWS);
});

test('uploads do not count as slow frames', async () => {
  const { loop, seen } = fakeLoop(100);
  for (let i = 0; i < 20; i++) {
    loop.changed(true);
    await pass(16);
  }
  expect(new Set(seen.ratios)).toEqual(new Set([1]));
});

test('a fast GPU gets more pixels with each move', async () => {
  const { loop, seen } = fakeLoop(1);
  for (let move = 0; move < 6; move++) {
    for (let i = 0; i < 5; i++) {
      loop.changed();
      await pass(16);
    }
    await pass(5000);
  }
  expect(seen.ratios[0]).toBe(1);
  expect(seen.ratios.at(-1)).toBe(2);
});

test('a fast GPU gets more pixels while a sequence plays, and a slow one does not', async () => {
  for (const [frameMs, ratio] of [[1, 2], [10, 1]]) {
    const { loop, seen } = fakeLoop(frameMs);
    for (let i = 0; i < 200; i++) {
      loop.changed();
      await pass(33);
    }
    expect(seen.ratios[50]).toBe(1);
    expect(seen.ratios.at(-1)).toBe(ratio);
  }
});

test('a few late frames change nothing', async () => {
  for (const [frameMs, ratio] of [[1, 2], [10, 1]]) {
    const { loop, seen } = fakeLoop(frameMs);
    for (let i = 0; i < 200; i++) {
      seen.late = i % 5 === 4 ? 100 : 0;
      loop.changed();
      await pass(33 + seen.late);
    }
    expect(seen.ratios[20]).toBe(1);
    expect(seen.ratios.at(-1)).toBe(ratio);
  }
});

test('a picture that takes longer now gets no more pixels for how fast it was', async () => {
  const { loop, seen } = fakeLoop(3);
  for (let i = 0; i < 100; i++) {
    seen.late = i < 35 ? 0 : 15;
    loop.changed();
    await pass(33);
  }
  expect(new Set(seen.ratios)).toEqual(new Set([1]));
});

test('a picture says how few pixels it can have', async () => {
  for (const screen of [2, 0.5]) {
    const { loop, seen } = fakeLoop(100, 400, 0.8);
    globalThis.devicePixelRatio = screen; // below 1 on a page that is zoomed out
    for (let i = 0; i < 60; i++) {
      loop.changed();
      await pass(16);
    }
    expect(seen.ratios.at(-1)).toBe(0.8);
  }
});

test('it draws all the time to measure, until it is told not to', async () => {
  const { loop, seen } = fakeLoop(4);
  loop.always = true;
  await pass(3000);
  expect(seen.ratios.length).toBeGreaterThan(400); // of 428 that fit, as each comes with two that stop early
  expect(new Set(seen.ratios)).toEqual(new Set([1]));
  expect(seen.measures.length).toBeGreaterThanOrEqual(2);
  for (const ends of seen.measures) {
    expect(ends.map(([section]) => section)).toEqual(['surface', 'fog', 'light']);
    ends.forEach(([, ms], i) => expect(ms).toBeCloseTo([1, 2, 4][i], 1));
  }
  loop.always = false;
  await pass(10_000);
  expect(jest.getTimerCount()).toBe(0);

  loop.always = true;
  loop.stop();
  const { length } = seen.ratios;
  await pass(1000);
  expect(seen.ratios).toHaveLength(length);
  expect(jest.getTimerCount()).toBe(0);
});

// --- The player ---

/** A player of 10 frames, on a screen that refreshes every 16 ms. The frames in `missing` aren't loaded. `seen` lists the frames that showed. */
function fakePlayer() {
  fakeLoop(1); // fakes the browser
  globalThis.cancelAnimationFrame = clearTimeout;
  const missing = new Set<number>();
  const seen: number[] = [];
  const player = new Player({ frameCount: 10, show: (frame) => !missing.has(frame) }, () => seen.push(player.frame));
  return { player, missing, seen };
}

test('a sequence plays 30 frames a second, again and again', async () => {
  const { player, seen } = fakePlayer();
  player.play();
  player.play(); // does nothing
  await pass(1000);
  expect(Math.abs(seen.length - 30)).toBeLessThanOrEqual(1);
  seen.forEach((frame, i) => expect(frame).toBe((i + 1) % 10));
  player.pause();
  expect(player.isPlaying).toBe(false);
  const { length } = seen;
  await pass(1000);
  expect(seen).toHaveLength(length);
  expect(jest.getTimerCount()).toBe(0);
});

test('a clip keeps its speed on a page with fewer frames', async () => {
  jest.useFakeTimers();
  for (const [hz, frames] of [[20, 20], [31, 31], [60, 60], [120, 60]]) {
    globalThis.requestAnimationFrame = (run) => Number(setTimeout(() => run(performance.now()), 1000 / hz));
    globalThis.cancelAnimationFrame = (id) => clearTimeout(id);
    const seen: number[] = [];
    const player = new Player({ frameCount: 1000, show: () => true }, () => seen.push(player.frame), { rate: 60, isSkipping: true });
    player.play();
    await pass(1000);
    player.pause();
    expect(Math.abs(seen.length - frames)).toBeLessThanOrEqual(2);
    expect(Math.abs(player.frame - 60)).toBeLessThanOrEqual(4);
  }
});

test('it waits for a frame that is not loaded, and leaves none out', async () => {
  const { player, missing, seen } = fakePlayer();
  missing.add(4);
  player.play();
  await pass(1000);
  expect(seen).toEqual([1, 2, 3]);
  missing.clear();
  await pass(100);
  expect(seen.slice(0, 5)).toEqual([1, 2, 3, 4, 5]);
  expect(seen.length).toBeLessThan(8); // it doesn't catch up
});

test('a frame that was asked for shows as soon as it is loaded', async () => {
  const { player, missing, seen } = fakePlayer();
  missing.add(7).add(8);
  player.play();
  player.seek(7);
  expect(player.isPlaying).toBe(false);
  expect(player.frame).toBe(7);
  player.loaded(); // another frame
  expect(seen).toEqual([]);
  missing.delete(7);
  player.loaded();
  expect(seen).toEqual([7]);
  player.loaded();
  expect(seen).toEqual([7]); // once

  // It plays on from a frame that isn't loaded yet.
  player.seek(8);
  player.play();
  await pass(100);
  expect(seen).toEqual([7]);
  missing.clear();
  await pass(100);
  expect(seen.slice(0, 3)).toEqual([7, 8, 9]);
  expect(player.isPlaying).toBe(true);
  player.pause();
});

// --- The renderer ---

const SIZE = 64;

/** The colors of a picture, from 0 to 255 in rows from the top. */
async function pixelsOf(device: GPUDevice, renderer: Renderer): Promise<(x: number, y: number) => number[]> {
  const texture = device.createTexture({ size: [SIZE, SIZE], format: 'rgba8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
  renderer.show(texture);
  const texels = await readTexture(device, texture, 4);
  return (x, y) => [0, 8, 16].map((shift) => (texels.at(x, y, 0) >> shift) & 255);
}

test.skipIf(!wasm || !(await hasWebGPU()))('a painted ball on the floor, while it moves and when it is still', async () => {
  const device = await requestDevice();
  const file = await makeFile((model) => model.union(sphere([0.3, 0.3, 0.3], 20), { color: [0.1, 0.2, 0.9, 1] }).union(box([0.3, 26, 0.3], [4, 6, 4])));
  const buffers = uploadFile(device, file);
  const renderer = await Renderer.create(device, 'rgba8unorm');
  renderer.setGrids(buffers, PicoVDBTextures.fromFile(device, buffers, file));

  const camera = new Camera();
  camera.fit([-20, -20, -20], [20, 32, 20], 1);
  const view: View = { ...camera.view(SIZE, SIZE), floor: -20, extinction: 1, toKey: [0.2, 0.8, 0.565], show: 'light', grids: [0, 1] };
  renderer.setView(SIZE, SIZE, view);
  // Without the light, the backdrop is black, and then as bright as what gets through the fog.
  for (const [last, red] of [['surface', 0], ['fog', 243], ['light', 0xc9]] as const) {
    renderer.drawMoving(last);
    expect(Math.abs((await pixelsOf(device, renderer))(2, 2)[0] - red)).toBeLessThanOrEqual(2);
  }
  const moving = await pixelsOf(device, renderer);
  renderer.clear();
  // The pieces don't show, whatever their size.
  for (let row = 0; row < 32 * renderer.rows; row += 5) renderer.addSamples(row, Math.min(5, 32 * renderer.rows - row));
  const still = await pixelsOf(device, renderer);

  for (const at of [moving, still]) {
    const [backdrop, blue, clay] = [at(2, 2), at(32, 36), at(32, 12)];
    backdrop.forEach((v, i) => expect(Math.abs(v - [0xc9, 0xb8, 0xa8][i])).toBeLessThanOrEqual(2));
    expect(blue[2]).toBeGreaterThan(2 * blue[0]);
    expect(clay[0]).toBeGreaterThan(clay[2]);
    expect(clay[2]).toBeGreaterThan(100);
  }
  // Less light gets under the ball, and only a still picture has the rays to find out.
  expect(moving(32, 57)[0]).toBeGreaterThan(199);
  expect(still(32, 57)[0]).toBeLessThan(185);

  renderer.setView(SIZE, SIZE, { ...view, show: 'levels' });
  renderer.drawMoving();
  const levels = await pixelsOf(device, renderer);
  expect(levels(32, 36)[0]).toBeGreaterThan(levels(32, 36)[2]); // without its paint

  // The floor doesn't hide it from below.
  renderer.setView(SIZE, SIZE, { ...view, eye: [0, -100, 0], right: [0.3, 0, 0], up: [0, 0, 0.3], forward: [0, 1, 0] });
  renderer.drawMoving();
  const below = (await pixelsOf(device, renderer))(32, 32);
  expect(below[2]).toBeGreaterThan(1.5 * below[0]);
});

test.skipIf(!(await hasWebGPU()))('a mountain in a plain, on a device that has only compatibility mode', async () => {
  const adapter = await navigator.gpu.requestAdapter({ featureLevel: 'compatibility' });
  const device = await adapter!.requestDevice();
  // Its top is flat, and its sides have 50 degrees. The plain goes over 9 tiles.
  const file = groundFile({ size: [330, 330], first: [-165, -165], height: (x, z) => Math.min(Math.max(72 - 1.2 * Math.hypot(x, z), 0), 60) });
  const buffers = uploadFile(device, file);
  const renderer = await Renderer.create(device, 'rgba8unorm');
  renderer.setGrids(buffers, PicoVDBTextures.fromFile(device, buffers, file), await renderer.ground());
  // From above, 150 voxels to each side of the middle. The light comes from the left, and is 32 degrees high.
  const view: View = { eye: [0, 500, 0], spread: 0.6 / SIZE, right: [0.3, 0, 0], up: [0, 0, -0.3], forward: [0, -1, 0], radius: 200, floor: -1000, extinction: 1, toKey: [-0.85, 0.53, 0], show: 'light', grids: [0, 1] };
  for (const isMoving of [true, false]) {
    renderer.setView(SIZE, SIZE, view);
    if (isMoving) renderer.drawMoving();
    else {
      renderer.clear();
      renderer.addSamples(0, 64 * renderer.rows);
    }
    const at = await pixelsOf(device, renderer);
    const [snow, rock, grass, shade] = [at(32, 32), at(25, 32), at(8, 32), at(47, 32)];
    expect(Math.min(...snow)).toBeGreaterThan(170);
    expect(snow[2]).toBeGreaterThanOrEqual(snow[0] - 10);
    expect(rock[0]).toBeGreaterThan(rock[1]);
    expect(grass[1]).toBeGreaterThan(grass[0]);
    expect(grass[1]).toBeGreaterThan(1.3 * grass[2]);
    expect(shade[1]).toBeLessThan(grass[1] - 15);
    // The plain has the same light all over, also next to other tiles, and none of it is in its own shade.
    for (let y = 1; y < SIZE - 1; y++) for (let x = 1; x < 12; x++) at(x, y).forEach((v, i) => expect(Math.abs(v - grass[i])).toBeLessThanOrEqual(isMoving ? 1 : 6));
  }
  for (const show of ['levels', 'steps'] as const) {
    renderer.setView(SIZE, SIZE, { ...view, show });
    renderer.drawMoving();
    expect(Math.max(...(await pixelsOf(device, renderer))(8, 20))).toBeGreaterThan(20);
  }
});

test.skipIf(!(await hasWebGPU()))('the sky over the ground, and haze that hides its end only from below', async () => {
  const device = await requestDevice();
  // Dark rock all around a plain, as steep ground is rock.
  const file = groundFile({ size: [1001, 1001], first: [0, 0], height: (x, z) => 25 * ((x + z) % 2) });
  const buffers = uploadFile(device, file);
  const renderer = await Renderer.create(device, 'rgba8unorm');
  renderer.setGrids(buffers, PicoVDBTextures.fromFile(device, buffers, file), await renderer.ground());
  const toKey = [0, 0.6, -0.8];
  const draw = async (eye: number[], forward: number[]) => {
    const up = [0, forward[2] === 0 ? 0 : -forward[2], forward[2] === 0 ? -1 : forward[1]];
    const view: View = { eye, spread: 0.6 / SIZE, right: [0.3, 0, 0], up: up.map((v) => v * 0.3), forward, radius: 500, floor: -1e9, extinction: 1, toKey, show: 'light', grids: [0, 1] };
    renderer.setView(SIZE, SIZE, view);
    renderer.drawMoving();
    return pixelsOf(device, renderer);
  };
  const middle = SIZE / 2;
  // Ahead from low over the ground. The sky is blue high up and paler at the horizon, also where the ground has ended. The haze makes the ground before it as pale.
  const low = await draw([500, 32.5, 997.5], [0, 0, -1]);
  const [high, horizon, end, far, near] = [low(5, 0), low(5, middle - 2), low(5, middle + 1), low(5, middle + 3), low(5, SIZE - 1)];
  expect(high[2]).toBeGreaterThan(high[0] + 20);
  expect(horizon[0]).toBeGreaterThan(high[0] + 5);
  end.forEach((v, i) => expect(Math.abs(v - horizon[i])).toBeLessThan(25));
  expect(far[2]).toBeGreaterThan(near[2] + 60);
  // From high above, the haze is thin.
  const above = (await draw([500, 1500, 500], [0, -1, 0]))(middle, middle);
  expect(above[2]).toBeLessThan(far[2] - 60);
  // The sun is where the light comes from.
  const sun = await draw([500, 50, 500], toKey);
  expect(Math.min(...sun(middle, middle))).toBeGreaterThan(245);
  expect(sun(5, middle)[0]).toBeLessThan(235);
});

test.skipIf(!wasm || !(await hasWebGPU()))('one grid of a file, or all of them', async () => {
  const device = await requestDevice();
  const renderer = await Renderer.create(device, 'rgba8unorm');
  const [left, right] = [-10, 10];
  const [ball, other] = [await makeFile((model) => model.union(sphere([left, 0, 0], 6))), await makeFile((model) => model.union(sphere([right, 0, 0], 6)))];
  for (const first of [ball, asFog(ball)]) {
    const file = joinFiles(first, other);
    const buffers = uploadFile(device, file);
    renderer.setGrids(buffers, PicoVDBTextures.fromFile(device, buffers, file));
    /** How blue the picture is at some x of the model. The light comes from the left, so the left one shades the right one. */
    const blueOf = async (grids: [number, number]) => {
      renderer.setView(SIZE, SIZE, { eye: [0, 0, 100], spread: 0.6 / SIZE, right: [0.3, 0, 0], up: [0, 0.3, 0], forward: [0, 0, -1], radius: 20, floor: -1000, extinction: 1, toKey: [-1, 0, 0], show: 'levels', grids });
      renderer.drawMoving();
      const at = await pixelsOf(device, renderer);
      return (x: number) => at(Math.round(SIZE / 2 + (x / 30) * (SIZE / 2)), SIZE / 2)[2];
    };
    const [one, two, both] = [await blueOf([0, 1]), await blueOf([1, 2]), await blueOf([0, 2])];
    const backdrop = both(-25);
    for (const [blue, isLeft, isRight] of [[one, true, false], [two, false, true], [both, true, true]] as const) {
      expect([left, right].map((x) => Math.abs(blue(x) - backdrop) > 20)).toEqual([isLeft, isRight]);
    }
    expect(two(right - 4)).toBeGreaterThan(both(right - 4) + 20);
  }
});

test.skipIf(!wasm || !(await hasWebGPU()))('fog has the colors of three more grids', async () => {
  const device = await requestDevice();
  // One cloud behind the other. The left half of both is red. The right half has no color, and
  // neither has the space between them.
  const clouds = (model: Model) => model.union(sphere([0, 0, 14], 8)).union(sphere([0, 0, -14], 8));
  const white = asFog(await makeFile(clouds));
  const red = asFog(await makeFile((model) => clouds(model).subtract(box([20, 0, 0], [20, 20, 40]))));
  const none = asFog(await makeFile((model) => model.union(sphere([0, 0, 500], 8))));
  const file = [white, red, none, none].reduce(joinFiles);
  const buffers = uploadFile(device, file);
  const renderer = await Renderer.create(device, 'rgba8unorm');
  renderer.setGrids(buffers, PicoVDBTextures.fromFile(device, buffers, file));
  const view: View = { eye: [0, 0, 100], spread: 0.3 / SIZE, right: [0.15, 0, 0], up: [0, 0.15, 0], forward: [0, 0, -1], radius: 25, floor: -1000, extinction: 0.03, toKey: [0, 0, 1], show: 'light', grids: [0, 1] };
  // Both clouds show about as much, so the middle of all fog on the way is between them.
  for (const colors of [undefined, 1]) {
    renderer.setView(SIZE, SIZE, { ...view, colors });
    renderer.drawMoving();
    const moving = await pixelsOf(device, renderer);
    renderer.clear();
    renderer.addSamples(0, 64 * renderer.rows);
    const still = await pixelsOf(device, renderer);
    for (const at of [moving, still]) {
      const [backdrop, red, black] = [at(2, 2), at(26, 32), at(38, 32)];
      if (colors) {
        expect(red[0]).toBeGreaterThan(1.5 * red[1]);
        expect(red[1]).toBeLessThan(backdrop[1] - 40);
        black.forEach((v, i) => expect(v).toBeLessThan(backdrop[i] - 40));
      } else {
        expect(red[1]).toBeGreaterThan(0.8 * red[0]);
        red.forEach((v, i) => expect(Math.abs(v - black[i])).toBeLessThan(12));
      }
    }
  }
});

test.skipIf(!wasm || !(await hasWebGPU()))('a fire lights the smoke and the floor', async () => {
  const device = await requestDevice();
  // A cloud of smoke over a flame. The second frame has no flame, so only the moon lights it.
  const smoke = { ...asFog(await makeFile((model) => model.union(sphere([0, 30, 0], 14)), 'u8')), names: ['density'] };
  const flame = { ...asFog(await makeFile((model) => model.union(sphere([0, 6, 0], 6)), 'u8')), names: ['flame'] };
  const sequence = await PicoVDBSequence.open(device, memoryRange(await encodePicoVDB([smoke, flame, smoke].reduce(joinFiles))));
  const renderer = await Renderer.create(device, 'rgba8unorm');
  const drawing = await createFire(renderer, sequence);
  renderer.setGrids(Object.values(sequence.buffers), sequence.textures, drawing);
  const camera = new Camera();
  camera.fit([-18, 0, -18], [18, 46, 18], 1);
  renderer.setView(SIZE, SIZE, { ...camera.view(SIZE, SIZE), floor: 0, extinction: 0.2, toKey: [0, 1, 0], show: 'light', grids: [0, 2] });

  renderer.drawMoving();
  const moving = await pixelsOf(device, renderer);
  renderer.clear();
  renderer.addSamples(0, 32 * renderer.rows);
  const still = await pixelsOf(device, renderer);
  while (!sequence.show(1)) await Bun.sleep(1);
  renderer.drawMoving();
  const dark = await pixelsOf(device, renderer);
  const [flames, under, above, floor, sky] = [[32, 54], [32, 38], [32, 14], [46, 56], [2, 2]] as const;
  for (const at of [moving, still]) {
    const [r, g, b] = at(...flames);
    expect(r).toBeGreaterThan(200);
    expect(r).toBeGreaterThan(g);
    expect(g).toBeGreaterThan(b);
    // The flame lights what is near it, and the moon the top of the smoke.
    expect(at(...under)[0]).toBeGreaterThan(at(...under)[2]);
    expect(at(...under)[0]).toBeGreaterThan(1.5 * dark(...under)[0]);
    expect(at(...floor)[0]).toBeGreaterThan(2 * dark(...floor)[0]);
    at(...above).forEach((v, i) => expect(Math.abs(v - dark(...above)[i])).toBeLessThan(3));
    expect(at(...above)[2]).toBeGreaterThan(at(...above)[0]);
    expect(at(...sky)).toEqual(dark(...sky));
  }
  expect(dark(...flames)[0]).toBeLessThan(60);
  // Both pictures are the same, except for noise.
  for (const [x, y] of [flames, under, above, floor]) still(x, y).forEach((v, i) => expect(Math.abs(v - moving(x, y)[i])).toBeLessThan(16));
  drawing.destroy!();
  sequence.destroy();
});

test.skipIf(!wasm || !(await hasWebGPU()))('a fire with a box that is too large says so', async () => {
  const device = await requestDevice();
  // The balls are 9000 voxels apart, so the box has over 2048 cells along x, the default limit of a 3D texture.
  const frames = await Promise.all([20, 9020].map((x) => makeFile((model) => model.union(sphere([x, 0, 0], 8)), 'u8', 'density')));
  const sequence = await PicoVDBSequence.open(device, memoryRange(await encodePicoVDB(asFog(frames.reduce(joinFiles)))));
  await expect(createFire(await Renderer.create(device, 'rgba8unorm'), sequence)).rejects.toThrow('too large');
  sequence.destroy();
});

test('the camera looks at all of a model, whatever the shape of the picture', () => {
  const camera = new Camera();
  for (const [width, height] of [[960, 600], [300, 700]]) {
    camera.fit([100, 0, -50], [140, 90, 30], width / height);
    const { eye, right, up, forward, planes, spread } = camera.view(width, height);
    const dot = (a: number[], b: number[]) => a.reduce((sum, v, i) => sum + v * b[i], 0);
    expect(dot(forward, forward)).toBeCloseTo(1, 5);
    expect(dot(right, up)).toBeCloseTo(0, 5);
    expect(Math.hypot(...right) / Math.hypot(...up)).toBeCloseTo(width / height, 4);
    expect(spread).toBeCloseTo((2 * Math.hypot(...up)) / height, 8);
    for (let i = 0; i < 8; i++) {
      const corner = [i & 1 ? 140 : 100, i & 2 ? 90 : 0, i & 4 ? 30 : -50];
      for (const plane of planes) expect(dot(plane, [...corner, 1])).toBeGreaterThan(0);
      const way = corner.map((v, a) => v - eye[a]);
      expect(Math.abs(dot(way, right) / dot(right, right) / dot(way, forward))).toBeLessThan(1);
      expect(Math.abs(dot(way, up) / dot(up, up) / dot(way, forward))).toBeLessThan(1);
    }
  }
});

test('the camera keeps its view of a model with twice the voxels', () => {
  const camera = new Camera();
  camera.fit([-10, 0, -5], [30, 20, 15], 1.5);
  const before = camera.view(150, 100);
  camera.scale([-20, 0, -10], [60, 40, 30]);
  const after = camera.view(150, 100);
  after.eye.forEach((v, a) => expect(v).toBeCloseTo(2 * before.eye[a], 4));
  expect(after.radius).toBeCloseTo(2 * before.radius, 4);
  expect(after.forward).toEqual(before.forward);

  // A plate can have no width left in a coarse model.
  camera.fit([0, 0, 0], [1, 100, 80], 1.5);
  const { eye } = camera.view(150, 100);
  camera.scale([0, 0, 0], [0, 50, 40]);
  camera.scale([0, 0, 0], [1, 100, 80]);
  camera.view(150, 100).eye.forEach((v, a) => expect(Math.abs(v - eye[a])).toBeLessThan(2));
});

/** Sends events to a canvas of 100 x 100 pixels that steers a camera. */
function steered(camera: Camera, onchange = () => {}): (type: string, values?: object) => void {
  const canvas = Object.assign(new EventTarget(), { clientWidth: 100, clientHeight: 100, setPointerCapture() {} });
  steer(canvas as unknown as HTMLCanvasElement, () => camera, onchange);
  return (type, values = {}) => void canvas.dispatchEvent(Object.assign(new Event(type), values));
}

test('a pinch that opens comes closer, on a trackpad and on a screen', () => {
  const camera = new Camera();
  camera.fit([-10, -10, -10], [10, 10, 10], 1);
  let changes = 0;
  const send = steered(camera, () => changes++);
  const at = () => camera.view(100, 100).eye;
  const start = at();
  const far = Math.hypot(...start);

  send('wheel', { deltaY: -10, deltaMode: 0, ctrlKey: true });
  expect(Math.hypot(...at())).toBeLessThan(0.95 * far);
  send('keydown', { key: 'Home' });
  expect(at()).toEqual(start);
  send('wheel', { deltaY: 100, deltaMode: 0 });
  expect(Math.hypot(...at())).toBeGreaterThan(1.1 * far);
  send('keydown', { key: 'Home' });

  // One finger turns it at the same distance, and two that move apart come closer.
  send('pointerdown', { pointerId: 1, offsetX: 40, offsetY: 50 });
  send('pointermove', { pointerId: 1, offsetX: 45, offsetY: 50, buttons: 1 });
  expect(Math.hypot(...at())).toBeCloseTo(far, 4);
  expect(at()[0]).not.toBeCloseTo(start[0], 1);
  send('pointerdown', { pointerId: 2, offsetX: 55, offsetY: 50 });
  send('pointermove', { pointerId: 2, offsetX: 65, offsetY: 50, buttons: 1 });
  send('pointermove', { pointerId: 1, offsetX: 35, offsetY: 50, buttons: 1 });
  expect(Math.hypot(...at())).toBeLessThan(0.4 * far);
  for (const pointerId of [1, 2]) send('pointerup', { pointerId });
  const before = changes;
  send('pointermove', { pointerId: 1, offsetX: 90, offsetY: 90 });
  expect(changes).toBe(before);
});

// --- The camera over the ground ---

/** A plain at 100 with a step to 300 in the middle, in a picture of 100 x 100 pixels. */
function overGround(onchange = () => {}) {
  const heightAt = (x: number, z: number) => (x < 0 || x > 1000 || z < 0 || z > 1000 ? null : x > 500 ? 300 : 100);
  const camera = new GroundCamera(heightAt);
  camera.fit([0, 0, 0], [1000, 300, 1000], 1);
  const send = steered(camera, onchange);
  const touch = (type: string, pointerId: number, offsetX: number, offsetY: number, values = {}) => send(type, { pointerId, offsetX, offsetY, buttons: 1, ...values });
  return {
    camera, send, touch,
    eye: () => camera.view(100, 100).eye,
    place: (target: number[], turn: number, tilt: number) => Object.assign(camera, { target, turn, tilt }),
    /** The pixel where a place is in the picture. */
    pixelOf(place: number[]) {
      const { eye, right, up, forward } = camera.view(100, 100);
      const dot = (a: number[], b: number[]) => a.reduce((sum, v, i) => sum + v * b[i], 0);
      const way = place.map((v, a) => v - eye[a]);
      return [50 + (50 * dot(way, right)) / dot(right, right) / dot(way, forward), 50 - (50 * dot(way, up)) / dot(up, up) / dot(way, forward)];
    },
    /** The ground in the picture at a pixel, if that is on the plain. */
    plainAt(x: number, y: number) {
      const { eye, right, up, forward } = camera.view(100, 100);
      const way = forward.map((v, a) => v + (right[a] * (x - 50)) / 50 - (up[a] * (y - 50)) / 50);
      return eye.map((v, a) => v + (way[a] * (100 - eye[1])) / way[1]);
    },
  };
}
const expectNear = (a: number[], b: number[], most: number) => expect(Math.hypot(...a.map((v, i) => v - b[i]))).toBeLessThan(most);

test('the camera over the ground starts with all of it in view, and north at the top', () => {
  const { send, camera, eye, pixelOf } = overGround();
  for (let i = 0; i < 8; i++) for (const v of pixelOf([i & 1 ? 1000 : 0, i & 2 ? 300 : 0, i & 4 ? 1000 : 0])) expect(Math.abs(v - 50)).toBeLessThan(50);
  expect(pixelOf([500, 100, 0])[1]).toBeLessThan(pixelOf([500, 100, 1000])[1]);
  const start = eye();
  send('wheel', { deltaY: -100, deltaMode: 0, offsetX: 20, offsetY: 70 });
  send('keydown', { key: 'ArrowLeft', shiftKey: true });
  expect(eye()).not.toEqual(start);
  send('keydown', { key: 'Home' });
  expect(eye()).toEqual(start);
  expect(camera.view(100, 100).forward[0]).toBeCloseTo(0, 9);
});

test('the ground stays under the pointer in a drag and while it zooms', () => {
  const { send, touch, place, eye, pixelOf, plainAt } = overGround();
  for (const [turn, tilt] of [[0, 0.6], [0.7, 0.9], [-2, 1.2]]) {
    place([250, 400, 500], turn, tilt);
    const held = plainAt(40, 60);
    touch('pointerdown', 1, 40, 60);
    for (let i = 1; i <= 20; i++) touch('pointermove', 1, 40 + i, 60 - i);
    touch('pointerup', 1, 60, 40);
    expectNear(pixelOf(held), [60, 40], 1);
    expect(eye()[1]).toBe(400);
  }
  // At the side of the picture, what comes nearer also goes outwards.
  place([250, 400, 500], 0, 1);
  const aside = plainAt(85, 30);
  touch('pointerdown', 1, 85, 30);
  for (let i = 1; i <= 40; i++) touch('pointermove', 1, 85, 30 + i);
  touch('pointerup', 1, 85, 70);
  expectNear(pixelOf(aside), [85, 70], 1);
  place([250, 400, 500], 0, 1.2);
  const under = plainAt(30, 65);
  const far = Math.hypot(...under.map((v, a) => v - eye()[a]));
  for (const [deltaY, by] of [[-100, Math.exp(-0.2)], [100, 1]]) {
    send('wheel', { deltaY, deltaMode: 0, offsetX: 30, offsetY: 65 });
    expectNear(pixelOf(under), [30, 65], 0.1);
    expect(Math.hypot(...under.map((v, a) => v - eye()[a])) / far).toBeCloseTo(by, 2);
  }
  // The step hides the plain behind it, so a pointer on its wall holds the wall.
  place([250, 320, 500], -Math.PI / 2, 0.3);
  for (let i = 0; i < 40; i++) send('wheel', { deltaY: -100, deltaMode: 0, offsetX: 50, offsetY: 50 });
  expectNear(eye(), [500, 320 - 250 * Math.tan(0.3), 500], 12);
});

test('two fingers move, zoom and turn the ground under them, or tilt it', () => {
  const { touch, place, camera, eye, pixelOf, plainAt } = overGround();
  place([250, 500, 500], 0.4, Math.PI / 2);
  const held = [plainAt(40, 50), plainAt(60, 50)];
  touch('pointerdown', 1, 40, 50);
  touch('pointerdown', 2, 60, 50);
  // A quarter turn, twice as far apart, and 10 pixels to the left.
  for (let i = 1; i <= 90; i++) {
    const [angle, size] = [(i * Math.PI) / 180, 10 + i / 9];
    touch('pointermove', 1, 50 - i / 9 - size * Math.cos(angle), 50 - size * Math.sin(angle));
    touch('pointermove', 2, 50 - i / 9 + size * Math.cos(angle), 50 + size * Math.sin(angle));
  }
  expectNear(pixelOf(held[0]), [40, 30], 2);
  expectNear(pixelOf(held[1]), [40, 70], 2);
  // The one that stays goes on without a jump.
  const before = eye();
  touch('pointerup', 2, 40, 70);
  touch('pointermove', 1, 40, 30);
  expectNear(eye(), before, 1e-6);
  touch('pointerup', 1, 40, 30);

  place([250, 500, 500], 0, 1);
  const middle = plainAt(50, 50);
  touch('pointerdown', 1, 40, 70);
  touch('pointerdown', 2, 60, 70);
  for (let i = 1; i <= 40; i++) for (const id of [1, 2]) touch('pointermove', id, 20 + 20 * id, 70 - i);
  expect(camera.view(100, 100).forward[1]).toBeCloseTo(-Math.sin(0.8), 2);
  expect(camera.view(100, 100).forward[0]).toBeCloseTo(0, 9);
  expectNear(pixelOf(middle), [50, 50], 0.1);
});

test('a drag with Shift turns around what is in the middle, and never looks up or from below', () => {
  const { touch, place, camera, eye, pixelOf, plainAt } = overGround();
  place([250, 400, 700], 0, 1);
  const middle = plainAt(50, 50);
  touch('pointerdown', 1, 50, 50);
  touch('pointermove', 1, 90, 60, { shiftKey: true });
  expect(camera.view(100, 100).forward[0]).toBeGreaterThan(0.09); // the front goes with the pointer
  expect(camera.view(100, 100).forward[1]).toBeCloseTo(-Math.sin(1.05), 5);
  expectNear(pixelOf(middle), [50, 50], 0.1);
  touch('pointermove', 1, 90, -900, { shiftKey: true });
  expect(camera.view(100, 100).forward[1]).toBeCloseTo(-Math.sin(0.05), 5);
  expect(eye()[1]).toBeGreaterThan(101.9);
  touch('pointermove', 1, 90, 900, { shiftKey: true });
  expect(camera.view(100, 100).forward[1]).toBeCloseTo(-1, 9);
});

test('the camera over the ground can not get lost or below it', () => {
  const { send, place, eye } = overGround();
  const start = eye();
  const wheel = (deltaY: number, offsetX: number, offsetY: number) => {
    for (let i = 0; i < 200; i++) send('wheel', { deltaY, deltaMode: 0, offsetX, offsetY });
  };
  wheel(100, 50, 50);
  expect(eye()[1]).toBeLessThan(1.6 * start[1]);
  wheel(-100, 50, 50);
  expect(eye()[1]).toBeGreaterThan(100);
  expect(eye()[1]).toBeLessThan(320);
  place([250, 400, 500], 0, 1);
  wheel(-100, 50, 50);
  expect(eye()[1]).toBeCloseTo(100 + 8 * Math.sin(1), 1);
  // Neither the sky nor what is next to the map takes it away.
  place([250, 150, 900], Math.PI, 0.05);
  wheel(-100, 50, 2);
  expectNear(eye(), [250, 0, 1000], 20);
  // Finer tiles can be higher than the camera.
  place([600, 120, 500], 0, 1);
  expect(eye()[1]).toBe(302);
});

test('keys move the camera over the ground for as long as they are held', () => {
  jest.useFakeTimers();
  globalThis.requestAnimationFrame = (run) => Number(setTimeout(() => run(performance.now()), 16));
  let changes = 0;
  const { send, place, eye } = overGround(() => changes++);
  const hold = (code: string, ms: number) => {
    for (let i = 0; i < ms; i += 100) {
      send('keydown', { code, key: code }); // keys repeat
      jest.advanceTimersByTime(100);
    }
    send('keyup', { code });
    jest.advanceTimersByTime(20);
  };
  // The middle of the picture is 100 / sin(1) away.
  const far = (0.6 * 100) / Math.sin(1);
  for (const [code, x, z] of [['KeyW', 0, -1], ['ArrowUp', 0, -1], ['KeyD', 1, 0], ['ArrowLeft', -1, 0], ['KeyS', 0, 1]] as const) {
    place([250, 200, 500], 0, 1);
    hold(code, 1000);
    expectNear(eye(), [250 + x * far, 200, 500 + z * far], 4);
  }
  const rested = changes;
  jest.advanceTimersByTime(1000);
  expect(changes).toBe(rested);
  // The browser sends no keyup to a canvas without the focus.
  send('keydown', { code: 'KeyW', key: 'w' });
  send('blur');
  jest.advanceTimersByTime(1000);
  expect(changes).toBeLessThan(rested + 3);
  // Over the step it goes up, and gets no slower where the wall is near.
  place([450, 180, 500], -Math.PI / 2, 0.3);
  hold('KeyW', 10_000);
  expect(Math.abs(eye()[0] - (450 + (10 * 0.6 * 50) / Math.cos(0.3)))).toBeLessThan(5);
  expect(eye()[1]).toBeCloseTo(302, 6);
});

// --- A figure with bones ---

/** A .glb file of a post with a vertex every 2 voxels. Its upper half follows a bone that turns to the left by 90 degrees in a second. */
function postGlb(): ArrayBuffer {
  const views: Uint8Array[] = [];
  const accessors: object[] = [];
  const add = (data: Float32Array | Uint8Array, type: string, count: number) => {
    views.push(new Uint8Array(data.buffer as ArrayBuffer));
    return accessors.push({ bufferView: views.length - 1, componentType: data instanceof Float32Array ? 5126 : 5121, count, type }) - 1;
  };
  const heights = Array.from({ length: 21 }, (_, i) => i * 2);
  const half = Math.SQRT1_2;
  const attributes = {
    POSITION: add(new Float32Array(heights.flatMap((y) => [0, y, 0])), 'VEC3', 21),
    JOINTS_0: add(new Uint8Array(heights.flatMap(() => [0, 1, 0, 0])), 'VEC4', 21),
    WEIGHTS_0: add(new Float32Array(heights.flatMap((y) => (y < 20 ? [1, 0, 0, 0] : [0, 1, 0, 0]))), 'VEC4', 21),
  };
  // The second joint is 20 above the first, which its parent moves down by 5.
  const inverseBindMatrices = add(new Float32Array([[0, 0, 0], [0, -20, 0]].flatMap((v) => [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, ...v, 1])), 'MAT4', 2);
  const input = add(new Float32Array([0, 1]), 'SCALAR', 2);
  const output = add(new Float32Array([0, 0, 0, 1, 0, 0, half, half]), 'VEC4', 2);
  const bufferViews = views.map(({ byteLength }, i) => ({ buffer: 0, byteLength, byteOffset: views.slice(0, i).reduce((sum, v) => sum + Math.ceil(v.byteLength / 4) * 4, 0) }));
  const data = new Uint8Array(bufferViews.at(-1)!.byteOffset + bufferViews.at(-1)!.byteLength);
  views.forEach((view, i) => data.set(view, bufferViews[i].byteOffset));
  const json = JSON.stringify({
    asset: { version: '2.0' },
    nodes: [{ children: [1], translation: [0, -5, 0] }, { children: [2], translation: [0, 5, 0] }, { translation: [0, 20, 0] }],
    meshes: [{ primitives: [{ attributes }] }],
    skins: [{ joints: [1, 2], inverseBindMatrices }],
    animations: [{ name: 'Bend', channels: [{ sampler: 0, target: { node: 2, path: 'rotation' } }], samplers: [{ input, output }] }],
    accessors, bufferViews, buffers: [{ byteLength: data.length }],
  }).padEnd(2000);
  const bytes = new Uint8Array(28 + json.length + data.length);
  const words = new DataView(bytes.buffer);
  [0x46546c67, 2, bytes.length, json.length, 0x4e4f534a].forEach((v, i) => words.setUint32(i * 4, v, true));
  bytes.set(new TextEncoder().encode(json), 20);
  words.setUint32(20 + json.length, data.length, true);
  words.setUint32(24 + json.length, 0x004e4942, true);
  bytes.set(data, 28 + json.length);
  return bytes.buffer;
}

test('the bones of a .glb file', () => {
  const { vertices, clips: [clip] } = readGlb(postGlb());
  expect(vertices.positions.length).toBe(63);
  expect([...(vertices.weights as Float32Array).subarray(36, 44)]).toEqual([1, 0, 0, 0, 0, 1, 0, 0]);
  expect(clip.name).toBe('Bend');
  expect(clip.duration).toBe(1);
  /** Where a bone puts a place. */
  const move = (time: number, bone: number, [x, y, z]: number[]) => {
    const m = clip.bonesAt(time).subarray(bone * 16);
    return [0, 1, 2].map((a) => m[a] * x + m[a + 4] * y + m[a + 8] * z + m[a + 12]);
  };
  const near = (a: number[], b: number[]) => a.forEach((v, i) => expect(Math.abs(v - b[i])).toBeLessThan(1e-4));
  near(move(0.7, 0, [3, 4, 5]), [3, 4, 5]);
  near(move(0, 1, [3, 24, 5]), [3, 24, 5]);
  near(move(0.5, 1, [0, 30, 5]), [-10 * Math.SQRT1_2, 20 + 10 * Math.SQRT1_2, 5]);
  near(move(0.9999999, 1, [0, 30, 5]), [-10, 20, 5]);
  near(move(1, 1, [0, 30, 5]), [0, 30, 5]); // it starts again
});

test('a wobble repeats, keeps its bottom on the floor, and stays in its box', () => {
  const { clips: [{ duration, placeAt }], box } = wobble({ min: [-10, 5, 3], max: [20, 45, 30] });
  const places: number[][] = []; // of the bottom, and of the top, which moves furthest
  for (let i = 0; i < 48; i++) {
    const time = (i / 48) * duration;
    for (const [x, z] of [[-10, 3], [20, 30]]) {
      expect(placeAt(time)(x, 5, z)).toEqual([x, 5, z]);
      const top = placeAt(time)(x, 45, z);
      placeAt(time + duration)(x, 45, z).forEach((v, a) => expect(v).toBeCloseTo(top[a], 6));
      places.push([x, 5, z], top);
    }
  }
  box.min.forEach((v, a) => expect(Math.min(...places.map((place) => place[a]))).toBeCloseTo(v, 1));
  box.max.forEach((v, a) => expect(Math.max(...places.map((place) => place[a]))).toBeCloseTo(v, 1));
});

test.skipIf(!wasm || !(await hasWebGPU()))('a figure looks like any other model at rest, and bends', async () => {
  const device = await requestDevice();
  const file = await makeFile((model) => model.union(capsule([0, 5, 0], [0, 35, 0], 5.3), { color: [0.1, 0.2, 0.9, 1] }));
  const buffers = uploadFile(device, file);
  const renderer = await Renderer.create(device, 'rgba8unorm');
  const figure = readGlb(postGlb());
  const rest = { min: [-5, 0, -5], max: [5, 40, 5] };
  const { min, max } = boxOfClips(figure, rest);
  expect(min[0]).toBeLessThan(-18);
  expect([min[1], max[1]]).toEqual([0, 40]);
  const textures = PicoVDBTextures.fromFile(device, buffers, file);
  let drawing = await createFigure(renderer, file, buffers, textures, { ...figure, box: { min, max } });
  const camera = new Camera();
  camera.fit([-25, 0, -25], [25, 40, 25], 1);
  const draw = async (isFigure: boolean, isStill: boolean) => {
    renderer.setGrids(buffers, textures, isFigure ? drawing : undefined);
    renderer.setView(SIZE, SIZE, { ...camera.view(SIZE, SIZE), floor: 0, extinction: 1, toKey: [-0.6, 0.64, 0.48], show: 'light', grids: [0, 1] });
    if (isStill) {
      renderer.clear();
      renderer.addSamples(0, 32 * renderer.rows);
    } else renderer.drawMoving();
    return pixelsOf(device, renderer);
  };
  const all = Array.from({ length: SIZE * SIZE }, (_, i) => [i % SIZE, Math.floor(i / SIZE)] as const);
  for (const isStill of [false, true]) {
    const [expected, actual] = [await draw(false, isStill), await draw(true, isStill)];
    const differences = all.map(([x, y]) => Math.max(...expected(x, y).map((v, i) => Math.abs(v - actual(x, y)[i]))));
    // Shadows of a map have soft edges.
    expect(differences.filter((v) => v > (isStill ? 14 : 3)).length).toBeLessThan(isStill ? 50 : 20);
  }

  const isBlue = ([r, , b]: number[]) => b > 1.5 * r;
  const [middle, left] = [[32, 18], [21, 31]] as const;
  const before = await draw(true, false);
  expect([isBlue(before(...middle)), isBlue(before(...left))]).toEqual([true, false]);
  drawing.pose(figure.clips[0], 0.999);
  for (const isStill of [false, true]) {
    const after = await draw(true, isStill);
    expect([isBlue(after(...middle)), isBlue(after(...left))]).toEqual([false, true]);
  }
  drawing.destroy();

  // The same without bones.
  const clip = { name: 'Lean', duration: 1, placeAt: (time: number) => (x: number, y: number, z: number): [number, number, number] => [x - 14 * time, y, z] };
  drawing = await createFigure(renderer, file, buffers, textures, { clips: [clip], box: { min, max } });
  for (const [time, isMoved] of [[0, false], [1, true]] as const) {
    drawing.pose(clip, time);
    const picture = await draw(true, false);
    expect([isBlue(picture(...middle)), isBlue(picture(...left))]).toEqual([!isMoved, isMoved]);
  }
  drawing.destroy();
}, 60_000);
