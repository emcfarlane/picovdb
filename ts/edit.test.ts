// The CPU editor: the same edits as the GPU kernels, and arrays that shaders
// can draw while they are edited.
import { expect, test } from 'bun:test';
import { existsSync } from 'node:fs';
import { ARRAYS, Editor, type Brush, type Dab, type Model } from './edit.ts';
import { hasWebGPU, requestDevice } from './gpu/device.ts';
import { leafCoords } from './gpu/load.ts';
import { mulberry32, traceRays, uploadFile, type Ray } from './gpu/test_util.ts';
import { Space, capsule, color, sphere, type Vec3 } from './model.ts';
import { LEAF_U32, NONE, decodePicoVDB, gridLeaves, gridType, type PicoVDBFile } from './picovdb.ts';

const gpu = await hasWebGPU();
const wasm = existsSync(new URL('../zig-out/wasm/picovdb.wasm', import.meta.url));

type Voxel = { value: number; surface: boolean; color: number };

/** The voxels of a file with one grid that have a value, by place. */
function voxelsOf(file: PicoVDBFile): Map<string, Voxel> {
  const [grid] = file.grids;
  const { format } = gridType(grid);
  const { buffer, byteOffset, byteLength } = file.values;
  const values = format === 'f32' ? new Float32Array(buffer, byteOffset, byteLength >> 2) : new Uint16Array(buffer, byteOffset, byteLength >> 1);
  const colors = new Uint32Array(buffer, byteOffset, byteLength >> 2);
  const { leafCount } = gridLeaves(file, 0);
  const coords = leafCoords(file, 0, leafCount);
  const voxels = new Map<string, Voxel>();
  for (let i = 0; i < leafCount; i++) {
    let [surfaceIndex, , valueIndex] = file.leaves.subarray(i * LEAF_U32);
    for (let n = 0; n < 512; n++) {
      const word = i * LEAF_U32 + 4 + (n >> 5) * 3;
      if (((file.leaves[word + 1] >>> (n & 31)) & 1) === 0) continue;
      const surface = ((file.leaves[word] >>> (n & 31)) & 1) === 1;
      const place = [coords[i * 3] * 8 + (n >> 6), coords[i * 3 + 1] * 8 + ((n >> 3) & 7), coords[i * 3 + 2] * 8 + (n & 7)];
      voxels.set(place.join(), {
        value: grid.valueMin + grid.valueScale * values[valueIndex++],
        surface,
        color: surface && grid.colors !== NONE ? colors[grid.colors + surfaceIndex] : 0,
      });
      if (surface) surfaceIndex++;
    }
  }
  return voxels;
}

test.skipIf(!gpu || !wasm)('edits match the GPU kernels', async () => {
  const space = new Space(await requestDevice());
  const editor = await Editor.load();
  const red: [number, number, number, number] = [204 / 255, 26 / 255, 13 / 255, 1];
  // Across the corner of eight upper nodes.
  const steps: [Brush, Dab][] = [
    [{ kind: 'add', color: red }, { from: [3.2, -1.7, 4.4], radius: 21.3 }],
    [{ kind: 'add' }, { from: [-20.5, 4, 2], to: [31, 18.25, -9], radius: 9.5 }],
    [{ kind: 'carve' }, { from: [8, 8, 30], to: [2, -3, 5], radius: 7.25 }],
    [{ kind: 'carve' }, { from: [-16, 0, 0], radius: 11 }],
    [{ kind: 'add' }, { from: [2.5, 2.5, 6.5], radius: 5 }],
  ];
  using model = editor.create({ format: 'f32' });
  let solid = await space.solid(sphere(steps[0][1].from, steps[0][1].radius)).paint(color([red[0], red[1], red[2]]));
  for (const [i, [brush, dab]] of steps.entries()) {
    model.stroke(brush, [dab]);
    if (i > 0) {
      const shape = capsule(dab.from, dab.to ?? dab.from, dab.radius);
      const next = await (brush.kind === 'add' ? solid.union(shape) : solid.subtract(shape));
      solid.destroy();
      solid = next;
    }
    const expected = voxelsOf(await decodePicoVDB(await solid.toPvdb()));
    const actual = voxelsOf(await decodePicoVDB(editor.save({ '': model })));
    // The two may round to different sides of a limit: the end of the band, or
    // zero at a corner of a cell.
    const isNear = (voxel: Voxel | undefined, limit: number) => voxel !== undefined && Math.abs(Math.abs(voxel.value) - limit) < 1e-4;
    let recolored = 0;
    for (const place of new Set([...expected.keys(), ...actual.keys()])) {
      const [a, b] = [expected.get(place), actual.get(place)];
      if (!a || !b) {
        expect(isNear(a ?? b, 3)).toBe(true);
        continue;
      }
      expect(Math.abs(a.value - b.value)).toBeLessThan(1e-4);
      if (a.surface !== b.surface) {
        const [x, y, z] = place.split(',').map(Number);
        expect([0, 1, 2, 3, 4, 5, 6, 7].some((k) => isNear(expected.get([x + (k >> 2), y + ((k >> 1) & 1), z + (k & 1)].join()), 0))).toBe(true);
      } else if (a.color !== b.color) {
        recolored++; // the same for the cells of the brush
      }
    }
    expect(expected.size).toBeGreaterThan(20_000);
    expect([...actual.values()].some((voxel) => voxel.color !== 0)).toBe(true);
    expect(recolored).toBeLessThan(10);
  }
  solid.destroy();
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
    model.stroke({ kind: 'add', color: [1, 0.5, 0, 1] }, [{ from: [0, 0, 0], radius: 40 }]);
    mirror.follow(model);
    let hits = 0;
    const kinds = ['add', 'carve', 'paint', 'smooth', 'move', 'carve', 'undo', 'add', 'move', 'smooth', 'undo', 'undo', 'redo'] as const;
    for (const kind of kinds) {
      model.endStroke();
      if (kind === 'undo') expect(model.undo()).toBe(true);
      else if (kind === 'redo') expect(model.redo()).toBe(true);
      else model.stroke({ kind, color: [0, 0.2, random(), 1] }, [0, 1, 2].map(() => ({ from: point(40), to: point(40), radius: 6 + random() * 8 })));
      const drawn = await traceRays(device, mirror.follow(model), rays);
      const saved = await traceRays(device, uploadFile(device, await decodePicoVDB(editor.save({ '': model }, { maxLevels: 0 }))), rays);
      expect(drawn).toEqual(saved);
      let others = 0;
      for (const [i, hit] of drawn.entries()) {
        // A ray that only just touches the surface may miss it in one of them.
        const found = model.trace(rays[i].origin, rays[i].dir, { maxDistance: rays[i].tmax });
        if (found === null || hit.distance <= 0 || Math.abs(found.distance - hit.distance) > 0.01) {
          if (found !== null || hit.distance > 0) others++;
          continue;
        }
        const length = Math.hypot(...hit.normal);
        expect(hit.normal.reduce((sum, v, axis) => sum + (v / length) * found.normal[axis], 0)).toBeGreaterThan(0.99);
      }
      expect(others).toBeLessThan(5);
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

test.skipIf(!wasm)('models of one editor are saved together', async () => {
  const editor = await Editor.load();
  using body = editor.create({ format: 'u8', halfWidth: 2 });
  using arm = editor.create();
  body.stroke({ kind: 'add' }, [{ from: [0, 0, 0], radius: 10 }]);
  arm.stroke({ kind: 'add' }, [{ from: [500, 0, -500], to: [530, 0, -500], radius: 5 }]);
  expect(new Set(arm.takeChangedRegions().map(String))).toEqual(new Set(['384,-128,-512', '384,0,-512', '512,0,-512', '512,-128,-512']));
  expect(arm.takeChangedRegions()).toEqual([]);
  const gloss = arm.channel('gloss', 'u16', 6, new Uint8Array(12).fill(9));
  expect(gloss).toBe(ARRAYS.length);
  expect(arm.array(gloss).length % 12).toBe(0);

  const bytes = editor.save({ body, 'Arm é': arm });
  const file = await decodePicoVDB(bytes);
  expect(file.names).toEqual(['body', 'Arm é']);
  expect(file.grids.slice(0, 2).map((grid) => [gridType(grid).format, grid.outside])).toEqual([['u8', 2], ['u16', 3]]);
  using again = editor.open(bytes, { name: 'Arm é' });
  expect(Buffer.from(editor.save({ body, 'Arm é': again }))).toEqual(Buffer.from(bytes));

  // A saver takes what is the same from its last file.
  using saver = editor.saver();
  arm.endStroke();
  for (let i = 0; i < 3; i++) {
    expect(Buffer.from(saver.save({ body, 'Arm é': arm }))).toEqual(Buffer.from(editor.save({ body, 'Arm é': arm })));
    if (i == 0) arm.stroke({ kind: 'carve' }, [{ from: [530, 0, -500], radius: 3 }]);
    arm.endStroke();
    if (i == 1) arm.undo();
  }
  expect(Buffer.from(saver.save({ body, 'Arm é': arm }))).toEqual(Buffer.from(bytes));

  using finer = editor.open(bytes, { format: 'u16' });
  const [grid] = (await decodePicoVDB(editor.save({ '': finer }))).grids;
  expect([gridType(grid).format, grid.outside]).toEqual(['u16', 2]);

  expect(() => editor.open(bytes, { name: 'leg' })).toThrow('no such grid');
  expect(() => editor.open(bytes.subarray(0, 100))).toThrow('damaged');
  expect(() => arm.stroke({ kind: 'add' }, [{ from: [0, 0, NaN], radius: 1 }])).toThrow('invalid options');
  expect(() => arm.stroke({ kind: 'move' }, [{ from: [0, 0, 0], to: [600, 0, 0], radius: 2 }])).toThrow('invalid options');
  expect(() => arm.stroke({ kind: 'smooth', strength: 2 }, [{ from: [0, 0, 0], radius: 1 }])).toThrow('invalid options');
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

test.skipIf(!wasm)('steps to undo keep to their limit', async () => {
  const editor = await Editor.load();
  using model = editor.create();
  const dig = () => {
    for (let i = 0; i < 6; i++) {
      model.stroke({ kind: 'add' }, [{ from: [i * 10, 0, 0], radius: 12 }]);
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
