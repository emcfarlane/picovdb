// Sets up points.wgsl to draw a grid of points as small balls.

import { channelFloats, pointsOf, type PicoVDBChannel, type PicoVDBFile } from '../ts/picovdb.ts';
import { picovdbWgsl } from '../ts/shaders.ts';
import { uploadBuffer } from '../ts/gpu/device.ts';
import { cameraMatrix, quasiRandom } from './figure.ts';
import pointsWgsl from './points.wgsl' with { type: 'text' };
import type { Drawing, LayoutEntry, Renderer } from './renderer.ts';
import sceneWgsl from './scene.wgsl' with { type: 'text' };

/** Bytes of Points in the shader. */
const POINTS_BYTES = 112;
/** The color of points that have none, as BASE in scene.wgsl. */
const BASE = [0.791, 0.708, 0.61];
/** The most points of a part of a still picture. */
const PART = 1 << 20;

/** The colors of points as 8 bits for the square root of each number, as the eye sees dark steps better. */
function packColors(channel: PicoVDBChannel, pointCount: number): Uint8Array<ArrayBuffer> {
  const { data } = channel;
  const colors = new Uint8ClampedArray(4 * pointCount);
  // A part at a time, as the floats of many points take hundreds of megabytes.
  const size = PART * (data.length / pointCount);
  for (let part = 0; part * PART < pointCount; part++) {
    const numbers = channelFloats({ ...channel, data: data.subarray(part * size, (part + 1) * size) });
    for (let i = 0, at = 4 * PART * part; i < numbers.length; at += 4) {
      for (let c = 0; c < 3; c++) colors[at + c] = 255 * Math.sqrt(numbers[i++]);
    }
  }
  return new Uint8Array(colors.buffer);
}

/** Draws points, with buffers of its own that take `size` bytes. */
export interface PointsDrawing extends Drawing {
  readonly size: number;
}

/** Prepares to draw a grid of points of a file, from the arrays on the GPU. The result is for Renderer.setGrids. */
export async function createPoints({ device, layouts }: Renderer, file: PicoVDBFile, grid: number, buffers: GPUBuffer[]): Promise<PointsDrawing> {
  // The vertex shader reads the points from the arrays, so there is no copy of them.
  const { firstLeaf, leafCount, voxelCount, pointCount } = pointsOf(file, grid);
  // These have the names of Houdini. Without one, all points look the same.
  const channelOf = (name: string, components: number) => (pointCount === 0 ? undefined : file.channels.find((channel) => channel.grid === grid && channel.name === name && channel.components === components));
  const [painted, sized] = [channelOf('Cd', 3), channelOf('pscale', 1)];
  const colors = uploadBuffer(device, painted ? packColors(painted, pointCount) : Uint8Array.of(...BASE.map((v) => Math.round(255 * Math.sqrt(v))), 0), 'colors');
  // Points of a surface that is one voxel thick are this far apart. Balls that wide just touch.
  const radii = uploadBuffer(device, sized ? channelFloats(sized) : Float32Array.of(0.5 / Math.sqrt(Math.max(pointCount / voxelCount, 1))), 'radii');

  const module = device.createShaderModule({ label: 'points', code: picovdbWgsl + sceneWgsl + pointsWgsl });
  const entries: LayoutEntry[] = [{ buffer: {} }, { texture: { sampleType: 'uint' } }, { buffer: { type: 'read-only-storage' } }];
  const layout = device.createBindGroupLayout({ entries: entries.map((entry, binding) => ({ ...entry, binding, visibility: GPUShaderStage.COMPUTE })) });
  const draw = (constants?: Record<string, number>) =>
    device.createComputePipelineAsync({ layout: device.createPipelineLayout({ bindGroupLayouts: [...layouts, layout] }), compute: { module, entryPoint: 'draw_points', constants } });
  const [moving, still, finder] = await Promise.all([
    draw({ IS_MOVING: 1 }),
    draw(),
    device.createRenderPipelineAsync({
      layout: 'auto',
      vertex: { module, entryPoint: 'ball_corner' },
      fragment: { module, entryPoint: 'find_ball', targets: [{ format: 'rg32uint' }] },
      primitive: { topology: 'triangle-strip' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'greater' },
    }),
  ]);

  const uniforms = device.createBuffer({ label: 'points', size: POINTS_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const arrays = device.createBindGroup({ layout: finder.getBindGroupLayout(1), entries: [0, 1, 3, 4, 5].map((binding) => ({ binding, resource: { buffer: buffers[binding] } })) });
  const camera = device.createBindGroup({ layout: finder.getBindGroupLayout(2), entries: [{ binding: 0, resource: { buffer: uniforms } }, { binding: 3, resource: { buffer: radii } }] });
  let targets: { picture: GPUTexture; depth: GPUTexture; group: GPUBindGroup } | null = null;

  /** Makes the textures for the pixels again if the picture has another size. */
  const targetsFor = (width: number, height: number) => {
    if (targets?.picture.width === width && targets.picture.height === height) return targets;
    targets?.picture.destroy();
    targets?.depth.destroy();
    const target = (label: string, format: GPUTextureFormat) => device.createTexture({ label, format, size: [width, height], usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
    const [picture, depth] = [target('picture', 'rg32uint'), target('depth', 'depth32float')];
    const group = device.createBindGroup({ layout, entries: [{ binding: 0, resource: { buffer: uniforms } }, { binding: 1, resource: picture.createView() }, { binding: 2, resource: { buffer: colors } }] });
    return (targets = { picture, depth, group });
  };

  const parts = Math.max(Math.ceil(pointCount / PART), 1);
  return {
    moving,
    still,
    size: colors.size + radii.size,
    parts,
    get group() {
      return targets!.group;
    },
    prepare({ encoder, view, width, height, sample, part }) {
      const { picture, depth } = targetsFor(width, height);
      // A frame while something moves has at most a point for each pixel: one of each `step`.
      const step = sample === undefined ? Math.max(Math.ceil(pointCount / (width * height)), 1) : 1;
      const first = part * PART;
      const count = sample === undefined ? Math.ceil(pointCount / step) : Math.min(pointCount - first, PART);
      const isLast = sample === undefined || part === parts - 1;
      const shift = sample === undefined ? [0.5, 0.5] : quasiRandom(sample);
      const data = new ArrayBuffer(POINTS_BYTES);
      new Float32Array(data).set([...cameraMatrix(view, width, height, shift), ...view.eye, 0, ...shift]);
      new Uint32Array(data).set([grid, firstLeaf, leafCount, pointCount, step], 22);
      device.queue.writeBuffer(uniforms, 0, data);
      const pass = encoder.beginRenderPass({
        colorAttachments: [{ view: picture.createView(), loadOp: part === 0 ? 'clear' : 'load', storeOp: 'store', clearValue: [0xffffffff, 0, 0, 0] }],
        depthStencilAttachment: { view: depth.createView(), depthLoadOp: part === 0 ? 'clear' : 'load', depthStoreOp: isLast ? 'discard' : 'store', depthClearValue: 0 },
      });
      pass.setPipeline(finder);
      pass.setBindGroup(1, arrays);
      pass.setBindGroup(2, camera);
      pass.draw(4, count, 0, first);
      pass.end();
    },
    destroy() {
      for (const resource of [uniforms, colors, radii, targets?.picture, targets?.depth]) resource?.destroy();
    },
  };
}
