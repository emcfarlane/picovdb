// A model that bends: PicoVDBCage and wgsl/cage.wgsl, which draw it, and PicoVDBSkin, which moves
// it with bones.
import { expect, test } from 'bun:test';
import { Editor, box, capsule, sphere, type Vec3 } from './edit.ts';
import { PicoVDBCage } from './gpu/cage.ts';
import { PicoVDBSkin } from './gpu/skin.ts';
import { hasWebGPU, makeFile, mulberry32, readBackU32, requestDevice, traceFile, uploadFile, wasm } from './gpu/test_util.ts';
import { uploadBuffer } from './gpu/device.ts';
import { PicoVDBTextures } from './gpu/textures.ts';
import { decodePicoVDB, type PicoVDBFile } from './picovdb.ts';
import { picovdbCageWgsl, picovdbWgsl } from './shaders.ts';

const gpu = wasm && (await hasWebGPU());

const SIZE = 128; // of a picture, in pixels
const NEAR = 0.01;

const wgsl = /* wgsl */ `
struct Camera { eye: vec3f, right: vec3f, up: vec3f, forward: vec3f }
@group(1) @binding(0) var<uniform> camera: Camera;

struct Varying {
    @builtin(position) position: vec4f,
    @location(0) start: vec3f,
    @location(1) end: vec3f,
    @location(2) way: vec3f,
    @location(3) @interpolate(flat, either) piece: u32,
}

@vertex
fn corner(@location(0) first: vec4i, @location(1) leaf: u32, @builtin(vertex_index) index: u32) -> Varying {
    let vertex = picovdbCageVertex(first, leaf, index, vec4f(camera.eye, 1.0));
    let way = vertex.position - camera.eye;
    let position = vec4f(dot(way, camera.right), dot(way, camera.up), ${NEAR}, dot(way, camera.forward));
    return Varying(position, vertex.start, vertex.end, way, vertex.piece);
}

struct Pixel { @location(0) found: vec4u, @builtin(frag_depth) depth: f32 }

@fragment
fn find(in: Varying) -> Pixel {
    let share = picovdbCageFind(in.piece, in.start, in.end);
    if (share < 0.0) { discard; }
    return Pixel(vec4u(in.piece, bitcast<u32>(share * length(in.way)), 0u, 0u), clamp(in.position.z / share, 0.0, 1.0));
}

@group(1) @binding(1) var picture: texture_2d<u32>;
@group(1) @binding(2) var<storage, read_write> results: array<Result>;

struct Result { distance: f32, level: f32, normal: vec3f, paint: vec4f }

@compute @workgroup_size(8, 8)
fn solve(@builtin(global_invocation_id) id: vec3u) {
    let found = textureLoad(picture, id.xy, 0);
    let at = (vec2f(id.xy) + 0.5) / ${SIZE / 2}.0 - 1.0;
    let ray = PicoVDBRay(camera.eye, 0.0, normalize(camera.forward + at.x * camera.right - at.y * camera.up), 1e6, 0.0, 0.0);
    var result = Result(-1.0, -1.0, vec3f(0.0), vec4f(0.0));
    if (found.x != 0xFFFFFFFFu) {
        let solved = picovdbCageSolve(found.x, ray, bitcast<f32>(found.y));
        result = Result(solved.hit.distance, f32(found.x >> PICOVDB_CAGE_LEVEL_SHIFT), normalize(solved.normal), picovdbHitColor(solved.ray, solved.hit));
    }
    results[id.y * ${SIZE} + id.x] = result;
}
`;

interface Camera { eye: Vec3; right: Vec3; up: Vec3; forward: Vec3 }
interface Pixel { distance: number; level: number; normal: number[]; paint: number[] }

const sub = (a: Vec3, b: Vec3) => a.map((v, i) => v - b[i]) as Vec3;
const cross = (a: Vec3, b: Vec3): Vec3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a: ArrayLike<number>, b: ArrayLike<number>) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const unit = (a: Vec3) => a.map((v) => v / Math.hypot(...a)) as Vec3;

/** A camera with an angle of view of 90 degrees. */
function lookAt(eye: Vec3, target: Vec3): Camera {
  const forward = unit(sub(target, eye));
  const right = unit(cross(forward, [0.1, 1, 0.2]));
  return { eye, forward, right, up: cross(right, forward) };
}

/** The direction of the ray through a pixel. */
const wayOf = ({ right, up, forward }: Camera, i: number): Vec3 => {
  const [x, y] = [((i % SIZE) + 0.5) / (SIZE / 2) - 1, (Math.floor(i / SIZE) + 0.5) / (SIZE / 2) - 1];
  return unit(forward.map((v, a) => v + x * right[a] - y * up[a]) as Vec3);
};

/** Draws a cage as an app does: the leaves with the rasterizer, and then the exact hit of each pixel. */
function drawer(device: GPUDevice, file: PicoVDBFile, cage: PicoVDBCage): (camera: Camera, pixelWidth?: number) => Promise<Pixel[]> {
  const arrays = uploadFile(device, file);
  const { bricks, sampler } = PicoVDBTextures.fromFile(device, arrays, file);
  const module = device.createShaderModule({ code: (picovdbWgsl + picovdbCageWgsl).replaceAll('//@group', '@group') + wgsl });
  const leaves = device.createRenderPipeline({
    layout: 'auto',
    vertex: { module, buffers: PicoVDBCage.vertexBuffers },
    fragment: { module, targets: [{ format: 'rgba32uint' }] },
    primitive: { cullMode: 'front' },
    depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'greater' },
  });
  const solve = device.createComputePipeline({ layout: 'auto', compute: { module } });
  const view = device.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const target = (format: GPUTextureFormat) => device.createTexture({ format, size: [SIZE, SIZE], usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING }).createView();
  const [picture, depth] = [target('rgba32uint'), target('depth32float')];
  const results = uploadBuffer(device, new Uint32Array(SIZE * SIZE * 12));
  const group = (pipeline: GPURenderPipeline | GPUComputePipeline, index: number, resources: Record<number, GPUBindingResource>) =>
    device.createBindGroup({ layout: pipeline.getBindGroupLayout(index), entries: Object.entries(resources).map(([binding, resource]) => ({ binding: Number(binding), resource })) });
  const moved = { 7: bricks.createView(), 8: sampler, 9: { buffer: cage.uniforms }, 10: cage.points.createView() };
  const leafGroups = [group(leaves, 0, { 0: { buffer: arrays[0] }, ...moved }), group(leaves, 1, { 0: { buffer: view } })];
  const solveGroups = [group(solve, 0, { ...arrays.map((buffer) => ({ buffer })), ...moved }), group(solve, 1, { 0: { buffer: view }, 1: picture, 2: { buffer: results } })];
  return async ({ eye, right, up, forward }, pixelWidth = 1) => {
    device.queue.writeBuffer(view, 0, new Float32Array([eye, right, up, forward].flatMap((v) => [...v, 0])));
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginRenderPass({
      colorAttachments: [{ view: picture, loadOp: 'clear', storeOp: 'store', clearValue: [0xffffffff, 0, 0, 0] }],
      depthStencilAttachment: { view: depth, depthLoadOp: 'clear', depthStoreOp: 'store', depthClearValue: 0 },
    });
    pass.setPipeline(leaves);
    leafGroups.forEach((group, i) => pass.setBindGroup(i, group));
    cage.draw(pass, pixelWidth);
    pass.end();
    const second = encoder.beginComputePass();
    second.setPipeline(solve);
    solveGroups.forEach((group, i) => second.setBindGroup(i, group));
    second.dispatchWorkgroups(SIZE / 8, SIZE / 8);
    second.end();
    device.queue.submit([encoder.finish()]);
    const out = new Float32Array((await readBackU32(device, results, SIZE * SIZE * 12)).buffer);
    return Array.from({ length: SIZE * SIZE }, (_, i) => ({ distance: out[i * 12], level: out[i * 12 + 1], normal: [...out.subarray(i * 12 + 4, i * 12 + 7)], paint: [...out.subarray(i * 12 + 8, i * 12 + 12)] }));
  };
}

/** Maps that keep straight lines straight: where the three axes go, and a shift. */
const MAPS: [string, Vec3[]][] = [
  ['a turn and a shift', [[0.8, 0.6, 0], [-0.6, 0.8, 0], [0, 0, 1], [13.3, -7.1, 500.7]]],
  ['a stretch and a slant', [[1.4, 0.2, 0], [0.3, 0.7, 0.1], [0, -0.2, 1.1], [-20, 4, 8]]],
  ['a mirror', [[-1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0]]],
  ['a small scale', [[0.005, 0, 0], [0, 0.005, 0], [0, 0, 0.005], [0, 0, 0]]],
];

test.skipIf(!gpu).each(MAPS)('a cage that moves by %s draws what the rays of the model hit', async (_, [x, y, z, shift]) => {
  const device = await requestDevice();
  const file = await makeFile((model) => model.union(sphere([100, 100, 100], 30)).union(box([140, 90, 105], [25, 12, 9])).paint(([x, y]) => [x / 200, y / 200, 0.1, 1]));
  const cage = new PicoVDBCage(device, file);
  const map = (p: ArrayLike<number>, w: number) => shift.map((v, a) => p[0] * x[a] + p[1] * y[a] + p[2] * z[a] + v * w) as Vec3;
  cage.move((...p) => map(p, 1));
  const camera = lookAt(map([150, 130, 55], 1), map([115, 98, 100], 1));
  const pixels = await drawer(device, file, cage)(camera);
  // The same rays at rest.
  const sides = [cross(y, z), cross(z, x), cross(x, y)];
  const volume = dot(x, sides[0]);
  const back = (p: Vec3) => sides.map((side) => dot(side, p) / volume) as Vec3;
  const ways = pixels.map((_, i) => wayOf(camera, i));
  const hits = await traceFile(device, file, ways.map((way) => ({ origin: back(sub(camera.eye, shift)), dir: back(way), tmin: 0, tmax: 1e6 })));
  let hitCount = 0;
  let different = 0;
  pixels.forEach(({ distance, normal, paint }, i) => {
    const hit = hits[i];
    if (hit.distance >= 0) hitCount++;
    const normalNow = unit(sides.map((_, a) => (sides[0][a] * hit.smooth[0] + sides[1][a] * hit.smooth[1] + sides[2][a] * hit.smooth[2]) / volume) as Vec3);
    const isSame = distance < 0 ? hit.distance < 0 : Math.abs(distance - hit.distance) < 0.05 && Math.hypot(...sub(normal as Vec3, normalNow)) < 0.05 && paint.every((v, a) => Math.abs(v - hit.paint[a]) < 0.05);
    if (!isSame) different++;
  });
  expect(hitCount).toBeGreaterThan(2000);
  // Where a ray just touches the surface, or meets an edge, rounding decides.
  expect(different).toBeLessThan(hitCount * 0.005);
});

test.skipIf(!gpu)('no ray gets out between the leaves, however the cage bends', async () => {
  const device = await requestDevice();
  // The camera is in a hollow ball, so each pixel has to show its shell. It is 3 voxels thick.
  const file = await makeFile((model) => model.union(sphere([100, 100, 100], 40)).subtract(sphere([100, 100, 100], 37)));
  const random = mulberry32(3);
  for (const spacing of [8, 16]) {
    const cage = new PicoVDBCage(device, file, spacing);
    const draw = drawer(device, file, cage);
    // The last one is so far that many leaves fold over and turn inside out.
    for (const far of [0, 0.3 * spacing, 0.8 * spacing]) {
      cage.move((x, y, z) => [x, y, z].map((v) => v + (random() * 2 - 1) * far) as Vec3);
      for (const target of [[200, 100, 100], [0, 97, 110], [90, 200, 100], [104, 0, 98], [100, 91, 200], [100, 103, 0]] as Vec3[]) {
        const pixels = await draw(lookAt([101, 99.5, 100.2], target));
        expect(pixels.filter(({ distance, normal }) => !(distance > 5 && distance < 90 && normal.every(Number.isFinite))).length).toBe(0);
      }
    }
  }
});

test.skipIf(!gpu)('a ray that starts inside of the solid stops there, with a normal that faces it', async () => {
  const device = await requestDevice();
  const file = await makeFile((model) => model.union(sphere([100, 100, 100], 40)));
  const camera = lookAt([100, 100, 100], [200, 100, 100]);
  const pixels = await drawer(device, file, new PicoVDBCage(device, file))(camera);
  expect(pixels.filter(({ distance }) => !(distance > 5 && distance < 40)).length).toBe(0);
  // Further out, the values around the hit have a slope of their own.
  const deep = pixels.flatMap(({ distance, normal }, i) => (distance < 34 ? [dot(normal, wayOf(camera, i))] : []));
  expect(deep.length).toBeGreaterThan(5000);
  expect(deep.filter((facing) => !(facing < -0.999)).length).toBe(0);
});

test.skipIf(!gpu)('a bent bar is part of a ring', async () => {
  const device = await requestDevice();
  const file = await makeFile((model) => model.union(capsule([20, 50, 50], [220, 50, 50], 9)));
  const cage = new PicoVDBCage(device, file, 8);
  // Bends the x axis to a circle around the z axis.
  const radius = 100;
  const middle: Vec3 = [120, 50 + radius, 50];
  cage.move((x, y, z) => {
    const angle = (x - 120) / radius;
    return [middle[0] + (middle[1] - y) * Math.sin(angle), middle[1] - (middle[1] - y) * Math.cos(angle), z];
  });
  const camera = lookAt([120, 90, 190], [120, 90, 50]);
  const pixels = await drawer(device, file, cage)(camera);
  let hits = 0;
  let most = 0;
  let least = 1;
  pixels.forEach(({ distance, normal }, i) => {
    const way = wayOf(camera, i);
    const [x, y, z] = camera.eye.map((v, a) => v + way[a] * distance - middle[a]);
    if (distance < 0 || Math.abs(Math.atan2(x, -y)) > 0.9) return; // it ends one radian to each side
    // From the line in the middle of the bar to the hit.
    const share = 1 - radius / Math.hypot(x, y);
    const out: Vec3 = [x * share, y * share, z];
    hits++;
    most = Math.max(most, Math.abs(Math.hypot(...out) - 9));
    least = Math.min(least, dot(normal, unit(out)));
  });
  expect(most).toBeLessThan(0.2);
  expect(least).toBeGreaterThan(0.999);
  expect(hits).toBeGreaterThan(700);
});

test.skipIf(!gpu)('coarser levels are drawn without gaps, on a device that has only compatibility mode', async () => {
  const adapter = await navigator.gpu.requestAdapter({ featureLevel: 'compatibility' });
  const device = await adapter!.requestDevice();
  const editor = await Editor.load();
  using model = editor.create({});
  model.union(sphere([100, 100, 100], 140)).subtract(sphere([100, 100, 100], 124));
  const file = await decodePicoVDB(editor.save({ '': model }));
  const cage = new PicoVDBCage(device, file);
  const draw = drawer(device, file, cage);
  const camera = lookAt([101, 99.5, 100.2], [200, 120, 90]);
  for (const [pixelWidth, level] of [[1, 0], [2, 1], [4, 2], [1000, 2]]) {
    cage.move((x, y, z) => [x, y, z]);
    const still = await draw(camera, pixelWidth);
    // The rays start near the middle of the ball, so they meet its inside head on.
    expect(still.filter((pixel, i) => !(pixel.level === level && Math.abs(pixel.distance - 124) < 2 && dot(pixel.normal, wayOf(camera, i)) < -0.99)).length).toBe(0);
    cage.move((x, y, z) => [x + 9 * Math.sin(y / 20), y + 7 * Math.sin(z / 15), z + 8 * Math.sin(x / 17)]);
    expect((await draw(camera, pixelWidth)).filter(({ distance }) => !(distance > 100 && distance < 170)).length).toBe(0);
  }
});

test.skipIf(!gpu)('a model that is squashed flat has no gaps', async () => {
  const device = await requestDevice();
  const file = await makeFile((model) => model.union(sphere([100, 100, 100], 40)));
  const cage = new PicoVDBCage(device, file);
  const draw = drawer(device, file, cage);
  const camera = lookAt([101, 99, 60], [100, 100, 0]);
  for (const share of [1e-3, 2e-6, 0]) {
    cage.move((x, y, z) => [x, y, z * share]);
    const pixels = await draw(camera);
    const missed = pixels.filter(({ distance }, i) => {
      const way = wayOf(camera, i);
      const [x, y] = camera.eye.map((v, axis) => v - (way[axis] * camera.eye[2]) / way[2]);
      return way[2] < 0 && Math.hypot(x - 100, y - 100) < 39 && distance < 0;
    });
    expect(missed.length).toBe(0);
  }
});

test.skipIf(!gpu)('bones move the points as they move the vertices of a mesh', async () => {
  const device = await requestDevice();
  const file = await makeFile((model) => model.union(capsule([20, 50, 50], [220, 50, 50], 9)));
  const cage = new PicoVDBCage(device, file, 8);
  // The left half follows bone 7, the right half bone 200, and the middle a bit of both.
  const vertices = Array.from({ length: 41 }, (_, i) => ({ place: [20 + i * 5, 50, 50], right: Math.min(Math.max((i - 16) / 8, 0), 1) }));
  const skin = new PicoVDBSkin(cage, {
    positions: vertices.flatMap(({ place }) => place),
    joints: vertices.flatMap(() => [200, 7, 0, 0]),
    weights: vertices.flatMap(({ right }) => [right, 1 - right, 0, 0]),
  });
  const bones = new Float32Array(16 * 256);
  bones.set([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 5, 1], 16 * 7);
  bones.set([0, 1, 0, 0, -1, 0, 0, 0, 0, 0, 1, 0, 170, -70, 0, 1], 16 * 200); // a quarter turn around [120, 50]
  const [width, height, depth] = cage.size;
  const bytesPerRow = Math.ceil(width / 16) * 256;
  const copy = device.createBuffer({ size: bytesPerRow * height * depth, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
  const encoder = device.createCommandEncoder();
  skin.move(encoder, bones);
  encoder.copyTextureToBuffer({ texture: cage.points }, { buffer: copy, bytesPerRow, rowsPerImage: height }, cage.size);
  device.queue.submit([encoder.finish()]);
  const points = new Float32Array((await readBackU32(device, copy, copy.size / 4)).buffer);
  let most = 0;
  for (let i = 0; i < width * height * depth; i++) {
    const point = [i % width, Math.floor(i / width) % height, Math.floor(i / (width * height))];
    const [x, y, z] = point.map((v, axis) => cage.origin[axis] + v * cage.spacing);
    // Near the middle, and far from the bar, it depends on how far the vertices are.
    if (Math.abs(x - 120) < 50 || Math.max(Math.abs(y - 50), Math.abs(z - 50)) > 16) continue;
    const expected = x < 120 ? [x, y, z + 5] : [170 - y, x - 70, z];
    const at = (point[2] * height + point[1]) * (bytesPerRow / 4) + point[0] * 4;
    most = Math.max(most, Math.hypot(...expected.map((v, axis) => v - points[at + axis])));
  }
  // The other bone still counts for up to 2%.
  expect(most).toBeLessThan(2);
});
