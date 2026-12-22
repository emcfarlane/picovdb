// Paint: what a paint function gets, and where colors go when solids are
// edited, saved, and loaded.
import { expect, test } from 'bun:test';
import { hasWebGPU, requestDevice } from './gpu/device.ts';
import { leafCoords } from './gpu/load.ts';
import { Space, box, color, sphere, triplanar, type Paint, type Solid, type Vec3 } from './model.ts';
import { LEAF_U32, NONE, decodePicoVDB, gridLeaves, type PicoVDBFile } from './picovdb.ts';

const gpu = await hasWebGPU();

type Rgba = [number, number, number, number];
type Voxel = { ijk: Vec3; color: Rgba };

const RED: Rgba = [200, 30, 10, 255];
const BLUE: Rgba = [20, 60, 220, 255];
const BARE: Rgba = [0, 0, 0, 0];
const paintOf = ([r, g, b, a]: Rgba): Paint => color([r / 255, g / 255, b / 255], a / 255);

/** The surface voxels of a painted file, with their colors. */
function surfaceOf(file: PicoVDBFile): Voxel[] {
  const { leafCount, surfaceVoxels } = gridLeaves(file, 0);
  const coords = leafCoords(file, 0, leafCount);
  const start = file.grids[0].colors;
  expect(start).not.toBe(NONE);
  const out: Voxel[] = [];
  for (let i = 0; i < leafCount; i++) {
    let index = file.leaves[i * LEAF_U32];
    for (let w = 0; w < 16; w++) {
      const e = i * LEAF_U32 + 4 + w * 3;
      for (let bits = file.leaves[e] & file.leaves[e + 1]; bits !== 0; bits &= bits - 1) {
        const n = w * 32 + 31 - Math.clz32(bits & -bits);
        const ijk = [coords[i * 3] * 8 + (n >> 6), coords[i * 3 + 1] * 8 + ((n >> 3) & 7), coords[i * 3 + 2] * 8 + (n & 7)] as Vec3;
        out.push({ ijk, color: [...file.values.subarray((start + index) * 4, (start + index) * 4 + 4)] as Rgba });
        index++;
      }
    }
  }
  expect(out.length).toBe(surfaceVoxels);
  return out;
}

const fileOf = async (solid: Solid) => decodePicoVDB(await solid.toPvdb());
const colorsOf = async (solid: Solid) => surfaceOf(await fileOf(solid));

const CORNERS = Array.from({ length: 8 }, (_, k) => [k >> 2, (k >> 1) & 1, k & 1]);
type Field = (p: number[]) => number;
const ball = (c: Vec3, r: number): Field => (p) => Math.hypot(p[0] - c[0], p[1] - c[1], p[2] - c[2]) - r;
const corners = (f: Field, ijk: Vec3) => CORNERS.map((o) => f(ijk.map((v, a) => v + o[a])));
const crosses = (f: Field, ijk: Vec3) => {
  const values = corners(f, ijk);
  return Math.min(...values) < 0 && Math.max(...values) >= 0;
};

test.skipIf(!gpu)('a color covers the surface and leaves the shape as it is', async () => {
  const space = new Space(await requestDevice());
  using bare = await space.solid(sphere([100, -50, 30], 20));
  using red = await bare.paint(paintOf(RED));
  const file = await fileOf(red);
  const voxels = surfaceOf(file);
  expect(voxels.length).toBeGreaterThan(5000);
  for (const v of voxels) expect(v.color).toEqual(RED);

  const before = await fileOf(bare);
  expect(before.grids[0].colors).toBe(NONE);
  expect(file.leaves).toEqual(before.leaves);
  expect(file.lowers).toEqual(before.lowers);
  expect(file.values.subarray(8, 8 + bare.activeVoxels * 4)).toEqual(before.values.subarray(8, 8 + bare.activeVoxels * 4));
});

test.skipIf(!gpu)('a paint function gets points on the surface and their normals', async () => {
  // 1 in red where p is on the ball, in green where n points away from its center.
  const paints = `
    fn check(p: vec3f, n: vec3f) -> vec4f {
      let out = p - args[0].xyz;
      return vec4f(f32(abs(length(out) - args[0].w) < 0.03), f32(dot(n, normalize(out)) > 0.999), 0.0, 1.0);
    }
    fn half_paint(p: vec3f, n: vec3f) -> vec4f { return vec4f(0.5, 0.5, 0.5, f32(p.x < args[0].x)); }`;
  const space = new Space(await requestDevice(), { paints });
  const [c, r]: [Vec3, number] = [[-300, 40, 9], 30];
  using plain = await space.solid(sphere(c, r));
  using checked = await plain.paint({ fn: 'check', args: [...c, r] });
  for (const v of await colorsOf(checked)) expect(v.color).toEqual([255, 255, 0, 255]);
  // Where alpha is 0 the paint below stays.
  using half = await checked.paint({ fn: 'half_paint', args: [c[0]] });
  for (const v of await colorsOf(half)) {
    if (Math.abs(v.ijk[0] + 0.5 - c[0]) > 1) expect(v.color).toEqual(v.ijk[0] < c[0] ? [188, 188, 188, 255] : [255, 255, 0, 255]);
  }

  await expect(Promise.resolve(plain.paint({ fn: 'no such' }))).rejects.toThrow('is not an identifier');
  await expect(Promise.resolve(plain.paint({ fn: 'missing' }))).rejects.toThrow('does not compile');
  await expect(Promise.resolve(plain.paint({ fn: 'check', args: Array(33).fill(0) }))).rejects.toThrow('more than 32 arguments');
});

test.skipIf(!gpu)('thin paint blends as light', async () => {
  const space = new Space(await requestDevice());
  using thin = await space.solid(sphere([0, 0, 0], 10)).paint(color([1, 0, 0], 0.5));
  for (const v of await colorsOf(thin)) expect(v.color).toEqual([255, 0, 0, 128]);
  using over = await space.solid(sphere([0, 0, 0], 10)).paint(color([0, 1, 0])).paint(color([1, 0, 0], 0.5));
  for (const v of await colorsOf(over)) expect(v.color).toEqual([188, 188, 0, 255]); // half the light of each
});

test.skipIf(!gpu)('a boolean takes each color from the solid whose surface it is', async () => {
  const space = new Space(await requestDevice());
  const [ca, cb]: Vec3[] = [[50, 50, 50], [62.3, 55.1, 47.7]];
  using a = await space.solid(sphere(ca, 20));
  using b = await space.solid(sphere(cb, 14));
  using red = await a.paint(paintOf(RED));
  using blue = await b.paint(paintOf(BLUE));
  const [da, db] = [ball(ca, 20), ball(cb, 14)];
  const ops = {
    union: { first: (x: number, y: number) => x <= y },
    intersect: { first: (x: number, y: number) => x >= y },
    subtract: { first: (x: number, y: number) => x >= -y },
  };
  for (const [op, { first }] of Object.entries(ops) as ['union' | 'intersect' | 'subtract', (typeof ops)['union']][]) {
    const cases: [Solid | ReturnType<typeof sphere>, Solid, Rgba, Rgba][] = [
      [blue, red, RED, BLUE],
      [b, red, RED, BARE],
      [blue, a, BARE, BLUE],
      [sphere(cb, 14), red, RED, BARE], // stamped, but for the intersection
    ];
    for (const [other, self, ofA, ofB] of cases) {
      using out = await self[op](other);
      const voxels = await colorsOf(out);
      let wrong = 0;
      const seen = new Set<string>();
      for (const { ijk, color } of voxels) {
        const [onA, onB] = [crosses(da, ijk), crosses(db, ijk)];
        const expected = onA && (!onB || first(da(ijk), db(ijk))) ? ofA : ofB;
        if (color.join() !== expected.join()) wrong++;
        seen.add(color.join());
      }
      expect(seen).toEqual(new Set([ofA.join(), ofB.join()]));
      // The GPU rounds its distances to f32.
      expect(wrong).toBeLessThan(voxels.length * 0.001);
    }
  }
});

test.skipIf(!gpu)('coincident surfaces keep the first color', async () => {
  const space = new Space(await requestDevice());
  using red = await space.solid(box([20, 20, 20], [10, 10, 10])).paint(paintOf(RED));
  using blue = await space.solid(box([20, 20, 20], [10, 10, 10])).paint(paintOf(BLUE));
  using both = await red.union(blue);
  for (const v of await colorsOf(both)) expect(v.color).toEqual(RED);
});

/** Paints a code of the leaf and the voxel, so that nearby voxels differ. */
const coded = /* wgsl */ `
fn coded(p: vec3f, n: vec3f) -> vec4f {
  return vec4f(picovdbLinearFromSrgb(fract(floor(p - args[0].xyz) / 16.0)), 1.0);
}`;

test.skipIf(!gpu)('a translation moves the colors along', async () => {
  const space = new Space(await requestDevice(), { paints: coded });
  using solid = await space.solid(sphere([10, 20, 30], 17)).union(box([30, 20, 30], [9, 9, 9])).paint({ fn: 'coded' });
  const key = (v: Voxel, shift: Vec3) => `${v.ijk.map((x, a) => x - shift[a])}: ${v.color}`;
  const expected = new Set((await colorsOf(solid)).map((v) => key(v, [0, 0, 0])));
  for (const shift of [[8, -16, 800], [1, 0, 0], [-3, 13, -70]] as Vec3[]) {
    using moved = await solid.translate(shift);
    expect(new Set((await colorsOf(moved)).map((v) => key(v, shift)))).toEqual(expected);
  }
});

test.skipIf(!gpu)('an offset takes the nearest color', async () => {
  // Each side of a box, and each half of a ball, has a color of its own.
  const paints = `
    fn sides(p: vec3f, n: vec3f) -> vec4f {
      let q = p - args[0].xyz;
      return vec4f(f32(q.x > 0.0), f32(q.y > 0.0), f32(q.z > 0.0), 1.0);
    }`;
  const space = new Space(await requestDevice(), { paints });
  const c: Vec3 = [40, 40, 40];
  for (const shape of [box(c, [16, 16, 16]), sphere(c, 18)]) {
    using solid = await space.solid(shape).paint({ fn: 'sides', args: c });
    for (const amount of [0.4, 2, -2, 5, -5.5]) {
      using grown = await solid.offset(amount);
      const voxels = await colorsOf(grown);
      expect(voxels.length).toBeGreaterThan(1500);
      for (const { ijk, color } of voxels) {
        expect(color[3]).toBe(255);
        const q = ijk.map((v, a) => v + 0.5 - c[a]);
        // The voxels where two colors meet can have either.
        for (let a = 0; a < 3; a++) if (Math.abs(q[a]) > 1.5) expect(color[a]).toBe(q[a] > 0 ? 255 : 0);
      }
    }
  }
});

test.skipIf(!gpu)('a painted file loads as it was saved, and can be edited', async () => {
  const space = new Space(await requestDevice(), { paints: coded });
  // The leaves of a file and of a solid have another order: this one spans several upper nodes.
  using solid = await space.solid(sphere([4090, 4100, -3], 25)).paint({ fn: 'coded' });
  const bytes = await solid.toPvdb('ball');
  using loaded = space.fromPvdb(await decodePicoVDB(bytes));
  expect(await loaded.toPvdb('ball')).toEqual(bytes);
  using edited = await loaded.subtract(sphere([4110, 4100, -3], 12)).translate([3, 0, 0]);
  using same = await solid.subtract(sphere([4110, 4100, -3], 12)).translate([3, 0, 0]);
  expect(await edited.toPvdb()).toEqual(await same.toPvdb());
  // A copy, and an edit that empties the solid.
  using copy = await loaded.translate([0, 0, 0]);
  expect(await copy.toPvdb('ball')).toEqual(bytes);
  using nothing = await loaded.intersect(space.empty()).paint(paintOf(RED));
  expect(nothing.leafCount).toBe(0);
});

test.skipIf(!gpu)('an image is upright and not mirrored on every side', async () => {
  const device = await requestDevice();
  const space = new Space(device);
  // Four by four texels: red goes up to the right, green goes up to the bottom.
  const texels = new Uint8Array(4 * 4 * 4);
  for (let y = 0; y < 4; y++) for (let x = 0; x < 4; x++) texels.set([x * 60, y * 60, 100, 255], (y * 4 + x) * 4);
  const image = device.createTexture({ size: [4, 4], format: 'rgba8unorm-srgb', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
  device.queue.writeTexture({ texture: image }, texels, { bytesPerRow: 16 }, [4, 4]);
  // One copy of the image per side: a cube from 0 to 64.
  using cube = await space.solid(box([32, 32, 32], [32, 32, 32])).paint(triplanar(image, 64));
  const at = new Map((await colorsOf(cube)).map((v) => [v.ijk.join(), v.color]));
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
        const [r, g, b, a] = at.get(side(x * 16 + 8, y * 16 + 8).join())!;
        // Half a voxel off the middle of the texel, so a little of the next one is mixed in.
        expect([i, x, y, Math.abs(r - x * 60) < 8, Math.abs(g - y * 60) < 8, b, a]).toEqual([i, x, y, true, true, 100, 255]);
      }
    }
  }
  expect(() => triplanar(image, 0)).toThrow('0 voxels wide');
});

