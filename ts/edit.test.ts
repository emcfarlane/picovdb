// The editor: brushes, undo and files, and arrays that shaders can draw while
// they are edited.
import { expect, test } from 'bun:test';
import { ARRAYS, box, Editor, sphere, type Color, type Dab, type Hit, type Model, type Vec3 } from './edit.ts';
import { around, ballField, capsuleField, checkField, hasWebGPU, mulberry32, requestDevice, traceFile, traceRays, wasm, type Field, type Ray } from './gpu/test_util.ts';
import { PicoVDBTextures } from './gpu/textures.ts';
import { decodePicoVDB, gridType } from './picovdb.ts';

const gpu = await hasWebGPU();

test.skipIf(!wasm)('edits have the distances of their dabs', async () => {
  const editor = await Editor.load();
  // Across the corner of eight upper nodes.
  const dabs: ['add' | 'carve', Dab][] = [
    ['add', { from: [3.2, -1.7, 4.4], radius: 21.3 }],
    ['add', { from: [-20.5, 4, 2], to: [31, 18.25, -9], radius: 9.5 }],
    ['carve', { from: [8, 8, 30], to: [2, -3, 5], radius: 7.25 }],
    ['carve', { from: [-16, 0, 0], radius: 11 }],
    ['add', { from: [2.5, 2.5, 6.5], radius: 5 }],
  ];
  using model = editor.create({ format: 'f32' });
  let field: Field = () => Infinity;
  for (const [kind, dab] of dabs) {
    model.stamp(kind === 'add' ? 'union' : 'subtract', [dab]);
    const { from, to, radius } = dab;
    const [before, own] = [field, to ? capsuleField(from, to, radius) : ballField(from, radius)];
    field = kind === 'add' ? (p) => Math.min(before(p), own(p)) : (p) => Math.max(before(p), -own(p));
    const voxels = await checkField(editor, model, field, [around([0, 0, 0], 48)]);
    expect(voxels.size).toBeGreaterThan(20_000);
  }
});

/** Buffers that follow a model. */
class Mirror {
  readonly buffers: GPUBuffer[] = [];
  copied = 0;
  /** Which arrays changed. */
  readonly changed = new Set<string>();

  constructor(readonly device: GPUDevice) {}

  follow(model: Model): GPUBuffer[] {
    this.copied = 0;
    this.changed.clear();
    for (const { array, size, offset, bytes } of model.takeChanges()) {
      if (this.buffers[array]?.size !== size) {
        this.buffers[array]?.destroy();
        this.buffers[array] = this.device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      }
      this.device.queue.writeBuffer(this.buffers[array], offset, bytes);
      this.copied += bytes.length;
      this.changed.add(ARRAYS[array]);
    }
    return this.buffers.slice(0, ARRAYS.length);
  }
}

test.skipIf(!gpu || !wasm)('shaders draw a model while it is edited', async () => {
  const device = await requestDevice();
  const editor = await Editor.load();
  const random = mulberry32(3);
  const point = (reach: number) => [0, 0, 0].map(() => (random() - 0.5) * 2 * reach) as Vec3;
  const rays: Ray[] = Array.from({ length: 500 }, () => {
    const origin = point(1).map((v) => v * 200) as Vec3;
    const to = point(50).map((v, a) => v - origin[a]);
    const length = Math.hypot(...to);
    return { origin, dir: to.map((v) => v / length) as Vec3, tmin: 0, tmax: 1000 };
  });
  for (const format of ['u8', 'u16', 'f16', 'f32'] as const) {
    using model = editor.create({ format });
    const mirror = new Mirror(device);
    model.stamp('union', [{ from: [0, 0, 0], radius: 40 }], [1, 0.5, 0, 1]);
    mirror.follow(model);
    let hits = 0;
    const kinds = ['add', 'carve', 'paint', 'smooth', 'clay', 'flatten', 'move', 'carve', 'undo', 'add', 'move', 'smooth', 'undo', 'undo', 'redo'] as const;
    for (const kind of kinds) {
      model.endStroke();
      if (kind === 'undo') expect(model.undo()).toBe(true);
      else if (kind === 'redo') expect(model.redo()).toBe(true);
      else {
        const color: Color = [0, 0.2, random(), 1];
        const dabs = [0, 1, 2].map(() => ({ from: point(40), to: point(40), radius: 6 + random() * 8 }));
        if (kind === 'add' || kind === 'carve') model.stamp(kind === 'add' ? 'union' : 'subtract', dabs, color);
        else if (kind === 'paint') model.paintDabs(dabs, color);
        else model.stroke({ kind }, dabs);
      }
      const buffers = mirror.follow(model);
      const textures = new PicoVDBTextures(device, buffers);
      textures.updateModel(model, []);
      const drawn = await traceRays(device, buffers, textures, rays);
      textures.destroy();
      const saved = await traceFile(device, await decodePicoVDB(editor.save({ '': model }, { maxLevels: 0 })), rays);
      // The bricks are in other places of the texture, so blending their samples rounds differently.
      const expected = saved.flatMap((hit) => Object.values(hit).flat());
      expect(drawn.flatMap((hit) => Object.values(hit).flat()).filter((v, i) => !Object.is(v, expected[i]) && !(Math.abs(v - expected[i]) < 1e-3))).toEqual([]);
      let others = 0;
      for (const [i, hit] of drawn.entries()) {
        // A ray that only just touches the surface may miss it in one of them. One that
        // starts inside stops where it enters a cell with a surface, which can be another cell.
        const found = model.trace(rays[i].origin, rays[i].dir, { maxDistance: rays[i].tmax });
        if (found === null && hit.distance < 0) continue;
        const length = Math.hypot(...hit.normal);
        const facing = found?.normal.reduce((sum, v, axis) => sum + (v * hit.normal[axis]) / length, 0) ?? 0;
        if (!(facing > 0.99) || Math.abs(found!.distance - hit.distance) > 0.01) others++;
      }
      expect(others).toBeLessThan(rays.length / 50);
      hits += drawn.filter((hit) => hit.distance > 0).length;
      if (kind === 'undo') {
        // The leaves are written again. The values never went away.
        expect([...mirror.changed].sort()).toEqual(['grids', 'leaves', 'lowers']);
        expect(mirror.copied).toBeLessThan(250_000);
      }
    }
    expect(hits).toBeGreaterThan(1000);
  }
}, 60_000);

test.skipIf(!wasm)('the closest place is right while a stroke is open', async () => {
  const editor = await Editor.load();
  using model = editor.create().union(sphere([0, 0, 0], 40));
  const place = ({ distance, normal }: Hit, point: Vec3) => point.map((v, axis) => v - normal[axis] * distance) as Vec3;
  for (const [point, distance] of [[[0, 90, 0], 50], [[0, 41, 0], 1], [[0, 0, -39], -1], [[-25, 0, 0], -15]] as [Vec3, number][]) {
    const hit = model.closest(point);
    expect(hit.distance).toBeCloseTo(distance, 1);
    expect(Math.hypot(...place(hit, point))).toBeCloseTo(40, 1);
    if (distance > 0) expect(model.trace(point, hit.normal.map((v) => -v) as Vec3)!.surface).toBe(hit.surface);
  }
  model.stamp('union', [{ from: [0, 60, 0], radius: 10 }]);
  expect(model.closest([0, 90, 0]).distance).toBeCloseTo(20, 1);
  expect(model.closest([0, 90, 0], { maxDistance: 12 })).toMatchObject({ distance: 12, normal: [0, 0, 0] });
  expect(model.closest([0, 0, 0], { maxDistance: 5.1 })).toMatchObject({ distance: -5.1, normal: [0, 0, 0] });
  model.endStroke();
  model.undo();
  expect(model.closest([0, 90, 0]).distance).toBeCloseTo(50, 1);
  expect(() => model.closest([0, NaN, 0])).toThrow();
});

test.skipIf(!wasm)('models of one editor are saved together', async () => {
  const editor = await Editor.load();
  using body = editor.create({ format: 'u8', halfWidth: 2 });
  using arm = editor.create();
  body.stamp('union', [{ from: [0, 0, 0], radius: 10 }]);
  arm.stamp('union', [{ from: [500, 0, -500], to: [530, 0, -500], radius: 5 }]);
  expect(new Set(arm.takeChangedRegions().map(String))).toEqual(new Set(['384,-128,-512', '384,0,-512', '512,0,-512', '512,-128,-512']));
  expect(arm.takeChangedRegions()).toEqual([]);
  const gloss = arm.channel('gloss', 'u16', 6, new Uint8Array(12).fill(9));
  expect(gloss).toBe(ARRAYS.length);
  expect(arm.array(gloss).length % 12).toBe(0);

  const bytes = editor.save({ body, 'Arm é': arm });
  const file = await decodePicoVDB(bytes);
  expect(file.names).toEqual(['body', 'Arm é']);
  expect(file.grids.slice(0, 2).map((grid) => [gridType(grid).format, grid.outside])).toEqual([['u8', 2], ['u16', 3]]);
  expect(file.channels).toMatchObject([{ grid: 1, name: 'gloss', on: 'surface', format: 'u16', components: 6 }]);
  expect(file.channels[0].data.every((byte) => byte === 9)).toBe(true);
  using again = editor.open(bytes, { name: 'Arm é' });
  expect(Buffer.from(editor.save({ body, 'Arm é': again }))).toEqual(Buffer.from(bytes));

  // A saver takes what is the same from its last file.
  using saver = editor.saver();
  arm.endStroke();
  for (let i = 0; i < 3; i++) {
    expect(Buffer.from(saver.save({ body, 'Arm é': arm }))).toEqual(Buffer.from(editor.save({ body, 'Arm é': arm })));
    if (i == 0) arm.stamp('subtract', [{ from: [530, 0, -500], radius: 3 }]);
    arm.endStroke();
    if (i == 1) arm.undo();
  }
  expect(Buffer.from(saver.save({ body, 'Arm é': arm }))).toEqual(Buffer.from(bytes));

  using finer = editor.open(bytes, { format: 'u16' });
  const [grid] = (await decodePicoVDB(editor.save({ '': finer }))).grids;
  expect([gridType(grid).format, grid.outside]).toEqual(['u16', 2]);

  expect(() => editor.open(bytes, { name: 'leg' })).toThrow('no such grid');
  expect(() => editor.open(bytes.subarray(0, 100))).toThrow('damaged');
  expect(() => arm.stamp('union', [{ from: [0, 0, NaN], radius: 1 }])).toThrow('invalid options');
  for (const op of ['intersect', 'add'] as unknown as 'union'[]) expect(() => arm.stamp(op, [{ from: [0, 0, 0], radius: 1 }])).toThrow('invalid options');
  expect(() => arm.stroke({ kind: 'move' }, [{ from: [0, 0, 0], to: [600, 0, 0], radius: 2 }])).toThrow('invalid options');
  expect(() => arm.stroke({ kind: 'smooth', strength: 2 }, [{ from: [0, 0, 0], radius: 1 }])).toThrow('invalid options');
  expect(() => arm.stroke({ kind: 'clay', pairs: true }, [{ from: [530, 0, -500], radius: 3 }])).toThrow('invalid options');
  expect(() => arm.stroke({ kind: 'clay', curve: [0, 2] }, [{ from: [530, 0, -500], radius: 3 }])).toThrow('invalid options');
  expect(() => arm.array(99)).toThrow('no array');
  const other = (await Editor.load()).create();
  expect(() => editor.save({ other })).toThrow('another editor');
  const freed = editor.saver();
  freed.free();
  expect(() => freed.save({ body })).toThrow('freed');
  freed.free();
  other.free();
  expect(() => other.undo()).toThrow('freed');
});

test.skipIf(!wasm)('a pair with nothing on one side does the same as a single dab', async () => {
  const editor = await Editor.load();
  using once = editor.create();
  once.stamp('union', [{ from: [0, 0, 0], radius: 30 }]);
  once.endStroke();
  using twice = once.copy();
  const dab: Dab = { from: [2, 0, 30], to: [6, 9, 28], radius: 12 };
  once.stroke({ kind: 'move' }, [dab]);
  twice.stroke({ kind: 'move', pairs: true }, [dab, { from: [0, 0, 0], radius: 0 }]);
  const bytes = (model: Model) => Buffer.from(editor.save({ '': model }));
  expect(bytes(twice).equals(bytes(once))).toBe(true);
});

test.skipIf(!wasm)('a sharper brush lays a narrower stroke', async () => {
  const editor = await Editor.load();
  /** How high a clay stroke is over the box, in voxels, at some distance from the middle of the stroke. */
  const height = (away: number, curve?: [number, number]) => {
    using model = editor.create();
    model.union(box([0, 0, 0], [60, 40, 20]));
    model.stroke({ kind: 'clay', curve }, [{ from: [-40, 0, 20], to: [40, 0, 20], radius: 16 }]);
    return 80 - model.trace([0, away, 100], [0, 0, -1])!.distance;
  };
  expect(height(10, [0, 0])).toBeLessThan(height(10) - 0.5);
  expect(height(10, [1, 2 / 3])).toBeCloseTo(height(10), 2);
  expect(height(10, [1, 1])).toBeGreaterThan(height(10));
});

test.skipIf(!wasm)('steps to undo keep to their limit', async () => {
  const editor = await Editor.load();
  using model = editor.create();
  const dig = () => {
    for (let i = 0; i < 6; i++) {
      model.stamp('union', [{ from: [i * 10, 0, 0], radius: 12 }]);
      model.endStroke();
    }
  };
  const count = () => {
    let steps = 0;
    while (model.undo()) steps++;
    return steps;
  };
  dig();
  while (model.makeRoom());
  expect(count()).toBe(6);
  model.setUndoLimit(60_000);
  dig();
  const { oldest, current, newest } = model.history();
  expect([current, newest]).toEqual([6, 6]);
  const kept = count();
  expect(kept).toBe(current - oldest);
  expect(model.history()).toEqual({ oldest, current: oldest, newest });
  expect(kept).toBeGreaterThan(0);
  expect(kept).toBeLessThan(6);
});
