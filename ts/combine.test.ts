// Edits of whole models: joins, cuts, offsets and paint.
import { expect, test } from 'bun:test';
import { existsSync, readFileSync } from 'node:fs';
import { Editor, box, capsule, color, cylinder, shape, sphere, triplanar, type Color, type Model, type Shape, type Vec3 } from './edit.ts';
import { around, ballField, boxField, capsuleField, checkField, cylinderField, readModel, wasm, type Box, type Field } from './gpu/test_util.ts';
import { decodePicoVDB, gridLeaves } from './picovdb.ts';

const RED: Color = [200 / 255, 30 / 255, 10 / 255, 1];
const BLUE: Color = [20 / 255, 60 / 255, 220 / 255, 1];
const packed = (color: Color) => color.reduce((sum, v, i) => (sum | (Math.round(v * 255) << (8 * i))) >>> 0, 0);

test.skipIf(!wasm)('booleans have the distances of their shapes, near and far', async () => {
  const editor = await Editor.load();
  const cs: Vec3 = [100.3, 97.2, 88.9];
  const cb: Vec3 = [3000, -2000.5, 500];
  const cc: Vec3 = [cs[0] + 15, cs[1], cs[2]];
  const near = around(cs, 40);
  using a = editor.create().union(sphere(cs, 20));
  using c = editor.create().union(sphere(cc, 20));
  const [fa, fc] = [ballField(cs, 20), ballField(cc, 20)];
  {
    using b = editor.create().union(box(cb, [12, 7, 9]));
    using u = a.copy().union(b);
    await checkField(editor, u, (p) => Math.min(fa(p), boxField(cb, [12, 7, 9])(p)), [near, around(cb, 16)]);
  }
  {
    using sub = a.copy().subtract(c);
    await checkField(editor, sub, (p) => Math.max(fa(p), -fc(p)), [near]);
    expect(sub.undo()).toBe(true);
    await checkField(editor, sub, fa, [near]);
    expect(sub.redo()).toBe(true);
    await checkField(editor, sub, (p) => Math.max(fa(p), -fc(p)), [near]);
  }
  {
    using lens = a.copy().intersect(c);
    using same = a.copy().intersect(sphere(cc, 20));
    await checkField(editor, lens, (p) => Math.max(fa(p), fc(p)), [near]);
    await checkField(editor, same, (p) => Math.max(fa(p), fc(p)), [near]);
  }
  {
    using shell = a.copy().subtract(sphere(cs, 12));
    await checkField(editor, shell, (p) => Math.max(fa(p), -ballField(cs, 12)(p)), [near]);
  }
  {
    // Larger than any model, and one without an end.
    const half = boxField([cs[0] + 4000, 0, 0], [4000, 4000, 4000]);
    using cut = a.copy().subtract(box([cs[0] + 4000, 0, 0], [4000, 4000, 4000]));
    await checkField(editor, cut, (p) => Math.max(fa(p), -half(p)), [near], 1e-3);
    using same = a.copy().subtract(shape((x) => cs[0] - x, { min: [-Infinity, -Infinity, -Infinity], max: [Infinity, Infinity, Infinity] }));
    await checkField(editor, same, (p) => Math.max(fa(p), p[0] - cs[0]), [near]);
  }
  {
    using chain = a.copy().subtract(c).union(sphere(cs, 12)).intersect(a);
    await checkField(editor, chain, (p) => Math.max(Math.min(Math.max(fa(p), -fc(p)), ballField(cs, 12)(p)), fa(p)), [near]);
    // The last one changes nothing, so there is no step for it.
    expect(chain.history()).toEqual({ oldest: 0, current: 2, newest: 2 });
  }
  await checkField(editor, a, fa, [near]); // none of them changed it
});

test.skipIf(!wasm)('models and shapes join and cut one after the other', async () => {
  const editor = await Editor.load();
  using part = editor.create({ format: 'f32' }).union(box([3.2, -1.7, 4.4], [14, 8.5, 11], 2));
  const move: Vec3 = [9, -4, 6];
  const [there, moved] = [boxField([3.2, -1.7, 4.4], [14, 8.5, 11], 2), boxField([12.2, -5.7, 10.4], [14, 8.5, 11], 2)];
  const [bar, ball] = [cylinderField([-10, 3.3, 2], [12.7, -4, 6], 9.2), ballField([-14, 2.1, 1.3], 7)];
  using model = editor.create({ format: 'f32' }).union(cylinder([-10, 3.3, 2], [12.7, -4, 6], 9.2));
  const steps: [() => unknown, Field][] = [
    [() => 0, bar],
    [() => model.union(part, { move }), (p) => Math.min(bar(p), moved(p))],
    [() => model.subtract(part), (p) => Math.max(Math.min(bar(p), moved(p)), -there(p))],
    [() => model.union(sphere([-14, 2.1, 1.3], 7)), (p) => Math.min(Math.max(Math.min(bar(p), moved(p)), -there(p)), ball(p))],
    [() => model.intersect(part, { move }), (p) => Math.max(Math.min(Math.max(Math.min(bar(p), moved(p)), -there(p)), ball(p)), moved(p))],
  ];
  for (const [edit, field] of steps) {
    edit();
    expect((await checkField(editor, model, field, [around([4, 0, 5], 36)])).size).toBeGreaterThan(4000);
  }
});

test.skipIf(!wasm)('empty models and shapes without a length are fine', async () => {
  const editor = await Editor.load();
  const c: Vec3 = [100.3, 97.2, 88.9];
  using a = editor.create().union(sphere(c, 12));
  using empty = editor.create();
  for (const edit of [
    (model: Model) => model.subtract(a),
    (model: Model) => model.subtract(sphere(c, 5)),
    (model: Model) => model.intersect(a),
    (model: Model) => model.union(empty),
    (model: Model) => model.paint(color([1, 0, 0])),
    (model: Model) => model.union(a).intersect(empty),
    (model: Model) => model.union(a).subtract(sphere(c, 40)),
  ]) {
    using model = editor.create();
    edit(model);
    expect((await readModel(editor, model)).size).toBe(0);
  }
  empty.union(a);
  await checkField(editor, empty, ballField(c, 12), [around(c, 20)]);
  using dot = editor.create().union(capsule(c, c, 9));
  await checkField(editor, dot, ballField(c, 9), [around(c, 16)]);
  // An emptied model has no position. The next one can be anywhere.
  dot.subtract(sphere(c, 40)).union(box([20000, 0, 0], [8, 8, 8]));
  await checkField(editor, dot, boxField([20000, 0, 0], [8, 8, 8]), [around([20000, 0, 0], 14)]);
  // A cut only looks where there is something, however far apart that is.
  using pair = editor.create().union(sphere([20, 20, 20], 10)).union(sphere([8000, 8000, 8000], 10));
  pair.subtract(shape((_x, y) => y - 100, { min: [-Infinity, -Infinity, -Infinity], max: [Infinity, 100, Infinity] }));
  await checkField(editor, pair, ballField([8000, 8000, 8000], 10), [around([8000, 8000, 8000], 16)]);
});

test.skipIf(!wasm)('a shape can be any function, and what it throws comes out', async () => {
  const editor = await Editor.load();
  const c: Vec3 = [100.3, 97.2, 88.9];
  const torus: Field = (p) => Math.hypot(Math.hypot(p[0] - c[0], p[2] - c[2]) - 18, p[1] - c[1]) - 6;
  const bounds: Box = { min: [c[0] - 24, c[1] - 6, c[2] - 24], max: [c[0] + 24, c[1] + 6, c[2] + 24] };
  const ring = shape((x, y, z) => torus([x, y, z]), bounds);
  using model = editor.create().union(ring);
  await checkField(editor, model, torus, [around(c, 32)]);
  using ball = editor.create().union(sphere(c, 20)).subtract(ring);
  const notched: Field = (p) => Math.max(ballField(c, 20)(p), -torus(p));
  await checkField(editor, ball, notched, [around(c, 32)]);

  let calls = 0;
  const breaks = shape((x, y, z) => {
    if (calls++ > 20_000) throw new RangeError('too far');
    return torus([x, y, z]);
  }, bounds);
  expect(() => ball.union(breaks)).toThrow(new RangeError('too far'));
  expect(() => ball.union(shape(() => NaN, bounds))).toThrow('invalid options');
  expect(() => ball.union(shape((x) => x, { min: [-Infinity, 0, 0], max: [0, 0, 0] }))).toThrow('invalid options');
  expect(() => ball.paint(() => { throw new Error('no paint'); })).toThrow('no paint');
  // They run in the middle of an edit.
  for (const use of [() => ball.undo(), () => ball.free(), () => editor.create(), () => editor.save({ ball }), () => ball.paint(color([1, 0, 0]))]) {
    expect(() => ball.union(shape(() => (use(), 0), bounds))).toThrow("can't use its editor");
  }
  using other = (await Editor.load()).create();
  expect(() => ball.union(other)).toThrow('another editor');
  expect(() => ball.union(ball, { scale: 0 })).toThrow('invalid options');
  await checkField(editor, ball, notched, [around(c, 32)]);
  expect(ball.history().newest).toBe(2);
});

test.skipIf(!wasm)('a turned model has the shape that its placement says', async () => {
  const editor = await Editor.load();
  // A block that is longest along x, with a pin that points along y.
  using part = editor.create().union(box([0, 0, 0], [24, 6, 10])).union(cylinder([15, 0, 0], [15, 20, 0], 4));
  const [block, pin] = [boxField([0, 0, 0], [24, 6, 10]), cylinderField([15, 0, 0], [15, 20, 0], 4)];
  const field: Field = (p) => Math.min(block(p), pin(p));
  const half = Math.SQRT1_2;
  // A quarter turn about z takes x to y, and y to -x.
  using turned = editor.create().union(part, { rotation: [0, 0, half, half], move: [100, 7, -40] });
  await checkField(editor, turned, (p) => field([p[1] - 7, -(p[0] - 100), p[2] + 40]), [around([100, 7, -40], 40)]);
  // Four of them, and then none has changed.
  using back = editor.create().union(part);
  for (let i = 0; i < 4; i++) back.union(editor.create().union(back, { rotation: [0, 0, half, half] }).intersect(part));
  await checkField(editor, back, field, [around([0, 0, 0], 40)]);
  // By any angle, twice as large. Corners are as round as the voxels make them.
  const [sin, cos] = [Math.sin(0.3), Math.cos(0.3)];
  using large = editor.create().union(part, { scale: 2, rotation: [0, sin, 0, cos], move: [0.5, 0, 0] });
  const [s, c] = [Math.sin(0.6), Math.cos(0.6)];
  await checkField(editor, large, (p) => 2 * field([(c * (p[0] - 0.5) - s * p[2]) / 2, p[1] / 2, (s * (p[0] - 0.5) + c * p[2]) / 2]), [around([0, 0, 0], 70)], 0.9);
});

test.skipIf(!wasm)('each voxel has the color of the model that made its surface', async () => {
  const editor = await Editor.load();
  const [ca, cb]: Vec3[] = [[50, 50, 50], [62.3, 55.1, 47.7]];
  using a = editor.create().union(sphere(ca, 20), { color: RED });
  using b = editor.create().union(sphere(cb, 14)).paint(color(BLUE.slice(0, 3) as Vec3));
  using bare = editor.create().union(sphere(cb, 14));
  using bareA = editor.create().union(sphere(ca, 20));
  const [da, db] = [ballField(ca, 20), ballField(cb, 14)];
  const crosses = (f: Field, [x, y, z]: Vec3) => {
    const values = [0, 1, 2, 3, 4, 5, 6, 7].map((k) => f([x + (k >> 2), y + ((k >> 1) & 1), z + (k & 1)]));
    return Math.min(...values) < 0 && Math.max(...values) >= 0;
  };
  const pairs: [Model, Model | Shape, number, number][] = [
    [a, b, packed(RED), packed(BLUE)],
    [a, bare, packed(RED), 0],
    [a, sphere(cb, 14), packed(RED), 0],
    [bareA, b, 0, packed(BLUE)],
  ];
  const first = { union: (x: number, y: number) => x <= y, intersect: (x: number, y: number) => x >= y, subtract: (x: number, y: number) => x >= -y };
  for (const op of ['union', 'intersect', 'subtract'] as const) {
    for (const [self, other, ofA, ofB] of pairs) {
      using out = self.copy();
      if ('kind' in other) out[op](other);
      else out[op](other);
      let wrong = 0;
      const seen = new Set<number>();
      for (const [place, voxel] of await readModel(editor, out)) {
        if (!voxel.surface) continue;
        const ijk = place.split(',').map(Number) as Vec3;
        const expected = crosses(da, ijk) && (!crosses(db, ijk) || first[op](da(ijk), db(ijk))) ? ofA : ofB;
        if (voxel.color !== expected) wrong++;
        seen.add(voxel.color);
      }
      expect(seen).toEqual(new Set([ofA, ofB]));
      // The model rounds its distances to 16 bits.
      expect(wrong).toBeLessThan(5);
    }
  }
  // Where both have the same surface, the first one keeps its color.
  using same = a.copy().union(sphere(ca, 20), { color: BLUE });
  for (const voxel of (await readModel(editor, same)).values()) if (voxel.surface) expect(voxel.color).toBe(packed(RED));
});

test.skipIf(!wasm)('a paint gets points on the surface and their normals', async () => {
  const editor = await Editor.load();
  const [c, r]: [Vec3, number] = [[-300, 40, 9], 30];
  using model = editor.create().union(sphere(c, r));
  let points = 0;
  model.paint((p, n) => {
    points++;
    const out = p.map((v, i) => v - c[i]);
    const length = Math.hypot(...out);
    return [Math.abs(length - r) < 0.03 ? 1 : 0, out.reduce((sum, v, i) => sum + (v * n[i]) / length, 0) > 0.999 ? 1 : 0, 0, 1];
  });
  const voxels = [...(await readModel(editor, model)).values()].filter((voxel) => voxel.surface);
  expect(points).toBe(voxels.length);
  for (const voxel of voxels) expect(voxel.color).toBe(packed([1, 1, 0, 1]));
  // Where alpha is 0 the paint below stays, and thin paint mixes as light.
  model.paint(color([0, 1, 0])).paint(([x]) => [1, 0, 0, x < c[0] ? 128 / 255 : 0]);
  for (const [place, voxel] of await readModel(editor, model)) {
    const x = Number(place.split(',')[0]) + 0.5 - c[0];
    if (voxel.surface && Math.abs(x) > 1) expect(voxel.color).toBe(x < 0 ? packed([188 / 255, 187 / 255, 0, 1]) : packed([0, 1, 0, 1]));
  }
  expect(model.undo() && model.undo() && model.undo()).toBe(true);
  for (const voxel of (await readModel(editor, model)).values()) expect(voxel.color).toBe(0);
});

test.skipIf(!wasm)('an offset moves the surface, and is one step to undo', async () => {
  const editor = await Editor.load();
  const c: Vec3 = [100.3, 97.2, 88.9];
  for (const amount of [0.4, 2, -2, 5, -5, 12]) {
    using model = editor.create({ format: 'f32' }).union(sphere(c, 20)).offset(amount);
    await checkField(editor, model, ballField(c, 20 + amount), [around(c, 24 + amount)], 0.04);
    expect(model.history().newest).toBe(2);
    expect(model.undo()).toBe(true);
    await checkField(editor, model, ballField(c, 20), [around(c, 24)]);
  }
  const [from, to]: [Vec3, Vec3] = [[80, 104, 91], [126, 92.8, 105]];
  for (const amount of [0.6, -2, 5]) {
    using model = editor.create({ format: 'f32' }).union(capsule(from, to, 13)).offset(amount);
    await checkField(editor, model, capsuleField(from, to, 13 + amount), [around(c, 50)], 0.04);
  }
  // A hollow box: the walls are two voxels thick on the inside.
  using model = editor.create({ format: 'f32' }).union(box(c, [20, 16, 12]));
  using core = model.copy().offset(-2);
  model.subtract(core);
  const [outer, inner] = [boxField(c, [20, 16, 12]), boxField(c, [18, 14, 10])];
  await checkField(editor, model, (p) => Math.max(outer(p), -inner(p)), [around(c, 26)], 0.45);

  using ball = editor.create().union(sphere(c, 9));
  expect(ball.offset(0).history().newest).toBe(1);
  for (const amount of [NaN, Infinity, -Infinity]) expect(() => ball.offset(amount)).toThrow('invalid options');
  expect(() => ball.offset(1e9)).toThrow('too many voxels');
  await checkField(editor, ball, ballField(c, 9), [around(c, 14)]);
  expect((await readModel(editor, ball.offset(-30))).size).toBe(0);
  using empty = editor.create().offset(3);
  expect((await readModel(editor, empty)).size).toBe(0);
});

test.skipIf(!wasm)('an offset takes the nearest color', async () => {
  const editor = await Editor.load();
  // Each side of a box, and each half of a ball, has a color of its own.
  const c: Vec3 = [40, 40, 40];
  for (const solid of [box(c, [16, 16, 16]), sphere(c, 18)]) {
    for (const amount of [0.4, 2, -2, 5, -5.5]) {
      using model = editor.create().union(solid).paint(([x, y, z]) => [+(x > c[0]), +(y > c[1]), +(z > c[2]), 1]).offset(amount);
      let count = 0;
      for (const [place, voxel] of await readModel(editor, model)) {
        if (!voxel.surface) continue;
        count++;
        expect(voxel.color >>> 24).toBe(255);
        const q = place.split(',').map((v, a) => Number(v) + 0.5 - c[a]);
        // The voxels where two colors meet can have either.
        for (let a = 0; a < 3; a++) if (Math.abs(q[a]) > 1.5) expect((voxel.color >>> (8 * a)) & 255).toBe(q[a] > 0 ? 255 : 0);
      }
      expect(count).toBeGreaterThan(1500);
    }
  }
});

/** Four by four texels: red goes up to the right, green goes up to the bottom. */
const texels = new Uint8Array(4 * 4 * 4);
for (let y = 0; y < 4; y++) for (let x = 0; x < 4; x++) texels.set([x * 60, y * 60, 100, 255], (y * 4 + x) * 4);

test.skipIf(!wasm)('an image is upright and not mirrored on every side', async () => {
  const editor = await Editor.load();
  // One copy of the image per side: a cube from 0 to 64.
  using cube = editor.create().union(box([32, 32, 32], [32, 32, 32])).paint(triplanar({ data: texels, width: 4, height: 4 }, 64));
  const voxels = await readModel(editor, cube);
  // For each side: the voxel at right and down of its top left corner, seen from outside.
  const sides: ((right: number, down: number) => Vec3)[] = [
    (r, d) => [r, 63 - d, 63], // +z
    (r, d) => [63 - r, 63 - d, 0], // -z
    (r, d) => [63, 63 - d, 63 - r], // +x
    (r, d) => [0, 63 - d, r], // -x
    (r, d) => [r, 63, d], // +y, with -z at the top
    (r, d) => [63 - r, 0, d], // -y
  ];
  for (const [i, side] of sides.entries()) {
    for (let y = 0; y < 4; y++) {
      for (let x = 0; x < 4; x++) {
        const paint = voxels.get(side(x * 16 + 8, y * 16 + 8).join())!.color;
        const [r, g, b, a] = [0, 8, 16, 24].map((shift) => (paint >>> shift) & 255);
        // Half a voxel off the middle of the texel, so a little of the next one is mixed in.
        expect([i, x, y, Math.abs(r - x * 60) < 8, Math.abs(g - y * 60) < 8, b, a]).toEqual([i, x, y, true, true, 100, 255]);
      }
    }
  }
  expect(() => cube.paint(triplanar({ data: texels, width: 4, height: 4 }, 0))).toThrow('invalid options');
  expect(() => cube.paint(triplanar({ data: texels, width: 5, height: 4 }, 9))).toThrow('5 by 4 pixels');
});

const bunny = new URL('../data/bunny.pvdb', import.meta.url);

test.skipIf(!wasm || !existsSync(bunny))('a scanned model joins at any size and angle, and gets hollow', async () => {
  const editor = await Editor.load();
  using model = editor.open(readFileSync(bunny), { format: 'u16' });
  const count = async (own: Model) => gridLeaves(await decodePicoVDB(editor.save({ '': own }, { maxLevels: 0 })), 0).surfaceVoxels;
  const before = await count(model);
  using half = editor.create().union(model, { scale: 0.5, rotation: [0.5, 0.5, 0.5, 0.5] });
  using turned = editor.create().union(model, { rotation: [0.1, 0.7, 0.1, 0.7] });
  // The area goes with the square of the size. Turning changes little.
  expect(Math.abs((await count(half)) / before - 0.25)).toBeLessThan(0.02);
  expect(Math.abs((await count(turned)) / before - 1)).toBeLessThan(0.05);
  // A shell has a surface on both sides.
  using shell = model.copy().offset(1.5).subtract(model);
  expect(Math.abs((await count(shell)) / before - 2)).toBeLessThan(0.1);
  // Without itself nothing is left.
  using none = model.copy().subtract(model);
  expect(await count(none)).toBeLessThan(before / 100);
}, 60_000);
