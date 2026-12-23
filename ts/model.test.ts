import { test } from 'bun:test';
import { readFileSync } from 'node:fs';
import { hasWebGPU, requestDevice } from './gpu/device.ts';
import { FORMATS, checkAnalytic, compareTreeToCpu, joinFiles, storedAs } from './gpu/test_util.ts';
import { Space, box as boxShape, sphere as sphereShape } from './model.ts';
import { decodePicoVDB } from './picovdb.ts';

const gpu = await hasWebGPU();

let bunny: Uint8Array<ArrayBuffer> | null = null;
try {
  bunny = readFileSync(new URL('../data/bunny.pvdb', import.meta.url));
} catch {
  // skip
}

type P = [number, number, number];
const sphere = (c: P, r: number) => (p: P) => Math.hypot(p[0] - c[0], p[1] - c[1], p[2] - c[2]) - r;
const box = (c: P, h: P) => (p: P) => {
  const q = p.map((x, i) => Math.abs(x - c[i]) - h[i]);
  return Math.hypot(...q.map((x) => Math.max(x, 0))) + Math.min(Math.max(q[0], q[1], q[2]), 0);
};

test.skipIf(!gpu)('booleans between distant solids rebase and match the SDFs', async () => {
  const device = await requestDevice();
  const space = new Space(device);
  const hw = space.halfWidth;

  // Two solids in unrelated key regions, far from any shared origin.
  const cs: P = [100.3, 97.2, 88.9];
  const cb: P = [3000, -2000.5, 500];
  using a = await space.solid(sphereShape(cs, 20));
  using b = await space.solid(boxShape(cb, [12, 7, 9]));
  using u = await a.union(b);
  await checkAnalytic(device, u.grid, (p) => Math.min(sphere(cs, 20)(p), box(cb, [12, 7, 9])(p)), hw, 'union');
  if (!u.bounds || u.bounds.min[1] !== Math.floor((cb[1] - 7 - hw) / 8)) throw new Error(`union bounds ${JSON.stringify(u.bounds)}`);

  // Overlapping booleans, with solid, op, and shape operands.
  const cc: P = [cs[0] + 15, cs[1], cs[2]];
  using c = await space.solid(sphereShape(cc, 20));
  using sub = await a.subtract(c);
  await checkAnalytic(device, sub.grid, (p) => Math.max(sphere(cs, 20)(p), -sphere(cc, 20)(p)), hw, 'subtract');
  using inter = await a.intersect(space.solid(sphereShape(cc, 20)));
  await checkAnalytic(device, inter.grid, (p) => Math.max(sphere(cs, 20)(p), sphere(cc, 20)(p)), hw, 'intersect');
  using shell = await a.subtract(sphereShape(cs, 12));
  await checkAnalytic(device, shell.grid, (p) => Math.max(sphere(cs, 20)(p), -sphere(cs, 12)(p)), hw, 'shape subtract');
  // A carve clips to the solid, so a half space far beyond the key range works.
  const hs: P = [cs[0] + 4000, 0, 0];
  using half = await a.subtract(boxShape(hs, [4000, 4000, 4000]));
  await checkAnalytic(device, half.grid, (p) => Math.max(sphere(cs, 20)(p), -box(hs, [4000, 4000, 4000])(p)), hw, 'half space carve');
  if (!(half.leafCount < a.leafCount)) throw new Error(`half space carve should drop leaves: ${half.leafCount} vs ${a.leafCount}`);

  // A chain frees its intermediates and resolves to the same result.
  using chained = await space.solid(sphereShape(cs, 20)).subtract(c).union(sphereShape(cs, 12)).intersect(a);
  await checkAnalytic(device, chained.grid, (p) => Math.max(Math.min(Math.max(sphere(cs, 20)(p), -sphere(cc, 20)(p)), sphere(cs, 12)(p)), sphere(cs, 20)(p)), hw, 'chain');

  // Empty solids.
  using e = space.empty();
  using eu = await e.union(a);
  await checkAnalytic(device, eu.grid, sphere(cs, 20), hw, 'empty union');
  using ei = await a.intersect(e);
  using es = await e.subtract(a);
  if (ei.leafCount !== 0 || es.leafCount !== 0) throw new Error('empty intersect or subtract should be empty');

  // toPvdb round trips the tree byte for byte.
  const tree = await u.toTree();
  const bytes = await u.toPvdb('union');
  const file = await decodePicoVDB(bytes);
  if (file.names.join() !== 'union') throw new Error(`names ${file.names}`);
  await compareTreeToCpu(device, tree, file);
  using back = space.fromPvdb(file);
  await checkAnalytic(device, back.grid, (p) => Math.min(sphere(cs, 20)(p), box(cb, [12, 7, 9])(p)), hw, 'fromPvdb(toPvdb)');
  console.log(`  union: ${u.leafCount} leaves -> tree ${tree.leafCount} leaves / ${tree.upperCount} uppers, ${tree.surfaceVoxels} surface, ${bytes.length} bytes`);
});

test.skipIf(!gpu || !bunny)('bunny grows, hollows, moves, and emits', async () => {
  const device = await requestDevice();
  const space = new Space(device);
  using bunny_ = space.fromPvdb(await decodePicoVDB(bunny!));
  const t0 = performance.now();
  using moved = await bunny_.offset(1.5).subtract(bunny_).translate([1000, 5, -3]);
  const tree = await moved.toTree();
  const ms = performance.now() - t0;
  const base = await bunny_.toTree();
  // The shell has an inner and an outer surface.
  if (tree.surfaceVoxels < 1.5 * base.surfaceVoxels) throw new Error(`hollow shell should double the surface: ${tree.surfaceVoxels} vs ${base.surfaceVoxels}`);
  if (tree.grid.boundsMin[0] < base.grid.boundsMin[0] + 990) throw new Error(`translate did not move the bounds: ${tree.grid.boundsMin}`);
  console.log(`  bunny: ${base.leafCount} leaves -> shell ${tree.leafCount} leaves, ${tree.surfaceVoxels} surface, ${ms.toFixed(0)} ms for offset + subtract + translate + emit`);
}, 60_000);

test.skipIf(!gpu)('custom shape functions stamp by name and report compile errors', async () => {
  const device = await requestDevice();
  const space = new Space(device, {
    shapes: /* wgsl */ `
      // A torus in the xz plane: args[0].xyz center, args[1].x ring radius, args[1].y tube radius.
      fn torus(p: vec3<f32>) -> f32 {
        let d = p - args[0].xyz;
        let q = vec2<f32>(length(d.xz) - args[1].x, d.y);
        return length(q) - args[1].y;
      }
    `,
  });
  const hw = space.halfWidth;
  const c: P = [100.3, 97.2, 88.9];
  const torus = (p: P) => Math.hypot(Math.hypot(p[0] - c[0], p[2] - c[2]) - 18, p[1] - c[1]) - 6;
  const shape = { fn: 'torus', args: [...c, 0, 18, 6], bounds: { min: [c[0] - 24, c[1] - 6, c[2] - 24] as P, max: [c[0] + 24, c[1] + 6, c[2] + 24] as P } };
  using ring = await space.solid(shape);
  await checkAnalytic(device, ring.grid, torus, hw, 'torus');
  // As an operand the same function carves.
  using ball = await space.solid(sphereShape(c, 20));
  using notched = await ball.subtract(shape);
  await checkAnalytic(device, notched.grid, (p) => Math.max(sphere(c, 20)(p), -torus(p)), hw, 'torus carve');
  // Adding needs bounds; carving does not.
  let message = '';
  try { await space.solid({ fn: 'torus', args: shape.args }); } catch (e) { message = (e as Error).message; }
  if (!message.includes('bounds')) throw new Error(`expected a bounds error, got: ${message}`);
  using whole = await ball.subtract({ fn: 'torus', args: shape.args });
  await checkAnalytic(device, whole.grid, (p) => Math.max(sphere(c, 20)(p), -torus(p)), hw, 'unbounded torus carve');
  // An unknown function, and a library that does not compile, report the WGSL error.
  message = '';
  try { await ball.subtract({ fn: 'missing' }); } catch (e) { message = (e as Error).message; }
  if (!message.includes('missing')) throw new Error(`expected an unknown function error, got: ${message}`);
  const bad = new Space(device, { shapes: 'fn broken(p: vec3<f32>) -> f32 { return p; }' });
  message = '';
  try { await bad.empty().subtract({ fn: 'broken' }); } catch (e) { message = (e as Error).message; }
  if (!message.includes('broken') || !message.includes('line')) throw new Error(`expected a compile error, got: ${message}`);
});

test.skipIf(!gpu)('fromPvdb loads a chosen grid, in any format', async () => {
  const device = await requestDevice();
  const space = new Space(device);
  const hw = space.halfWidth;
  const cs: P = [100.3, 97.2, 88.9];
  const cb: P = [-200, 50, 30];
  using a = await space.solid(sphereShape(cs, 20));
  using b = await space.solid(boxShape(cb, [12, 7, 9]));
  const [fa, fb] = [await decodePicoVDB(await a.toPvdb()), await decodePicoVDB(await b.toPvdb())];
  for (const format of FORMATS) {
    // The first grid has an odd number of bytes in front of the second's values.
    const file = joinFiles(storedAs(fa, 'u8'), storedAs(fb, format));
    const step = { u8: 6 / 255, u16: 1e-3, f16: 2e-3, f32: 1e-3 };
    using g0 = space.fromPvdb(file, 0);
    await checkAnalytic(device, g0.grid, sphere(cs, 20), hw, 'grid 0', hw - step.u8, step.u8);
    using g1 = space.fromPvdb(file, 1);
    await checkAnalytic(device, g1.grid, box(cb, [12, 7, 9]), hw, `grid 1 as ${format}`, hw - step[format], step[format]);
    if (g0.leafCount !== a.leafCount || g1.leafCount !== b.leafCount) throw new Error(`leaf counts ${g0.leafCount}/${g1.leafCount} vs ${a.leafCount}/${b.leafCount}`);
    if (g0.activeVoxels !== a.activeVoxels || g1.activeVoxels !== b.activeVoxels) throw new Error('active voxel counts differ');
  }
  // A fog grid has no surface to load.
  const fog = { ...fa, grids: [{ ...fa.grids[0], kind: 1 }] };
  let message = '';
  try { space.fromPvdb(fog); } catch (e) { message = (e as Error).message; }
  if (!message.includes('density')) throw new Error(`expected a density error, got: ${message}`);
});
