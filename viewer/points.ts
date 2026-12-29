// Sets up points.wgsl to draw a grid of points as small balls.

import { channelFloats, pointsOf, type PicoVDBFile } from '../ts/picovdb.ts';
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

/** The color and radius of each point, from the channels with the names of Houdini, or only one for all points if they have neither. */
function looksOf(file: PicoVDBFile, grid: number, pointCount: number, usual: number): Float32Array<ArrayBuffer> {
  const find = (name: string, components: number) => {
    const channel = file.channels.find((channel) => channel.grid === grid && channel.name === name && channel.components === components);
    return channel && channelFloats(channel);
  };
  const [colors, radii] = [find('Cd', 3), find('pscale', 1)];
  const looks = new Float32Array(4 * (colors || radii ? Math.max(pointCount, 1) : 1));
  for (let i = 0; i * 4 < looks.length; i++) {
    looks.set(colors?.subarray(i * 3, i * 3 + 3) ?? BASE, i * 4);
    looks[i * 4 + 3] = radii?.[i] ?? usual;
  }
  return looks;
}

/** Prepares to draw a grid of points of a file, from the arrays on the GPU. The result is for Renderer.setGrids. */
export async function createPoints({ device, layouts }: Renderer, file: PicoVDBFile, grid: number, buffers: GPUBuffer[]): Promise<Drawing> {
  // The vertex shader reads the points from the arrays, so there is no copy of them.
  const { firstLeaf, leafCount, voxelCount, pointCount } = pointsOf(file, grid);
  // Points of a surface that is one voxel thick are this far apart. Balls that wide just touch.
  const looks = uploadBuffer(device, looksOf(file, grid, pointCount, 0.5 / Math.sqrt(Math.max(pointCount / voxelCount, 1))), 'looks');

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
  const camera = device.createBindGroup({ layout: finder.getBindGroupLayout(2), entries: [{ binding: 0, resource: { buffer: uniforms } }, { binding: 2, resource: { buffer: looks } }] });
  let targets: { picture: GPUTexture; depth: GPUTexture; group: GPUBindGroup } | null = null;

  /** Makes the textures for the pixels again if the picture has another size. */
  const targetsFor = (width: number, height: number) => {
    if (targets?.picture.width === width && targets.picture.height === height) return targets;
    targets?.picture.destroy();
    targets?.depth.destroy();
    const target = (label: string, format: GPUTextureFormat) => device.createTexture({ label, format, size: [width, height], usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
    const [picture, depth] = [target('picture', 'rg32uint'), target('depth', 'depth32float')];
    const group = device.createBindGroup({ layout, entries: [{ binding: 0, resource: { buffer: uniforms } }, { binding: 1, resource: picture.createView() }, { binding: 2, resource: { buffer: looks } }] });
    return (targets = { picture, depth, group });
  };

  return {
    moving,
    still,
    isWhole: true,
    get group() {
      return targets!.group;
    },
    prepare({ encoder, view, width, height, sample }) {
      const { picture, depth } = targetsFor(width, height);
      const shift = sample === undefined ? [0.5, 0.5] : quasiRandom(sample);
      const data = new ArrayBuffer(POINTS_BYTES);
      new Float32Array(data).set([...cameraMatrix(view, width, height, shift), ...view.eye, 0, ...shift]);
      new Uint32Array(data).set([grid, firstLeaf, leafCount], 22);
      device.queue.writeBuffer(uniforms, 0, data);
      const pass = encoder.beginRenderPass({
        colorAttachments: [{ view: picture.createView(), loadOp: 'clear', storeOp: 'store', clearValue: [0xffffffff, 0, 0, 0] }],
        depthStencilAttachment: { view: depth.createView(), depthLoadOp: 'clear', depthStoreOp: 'discard', depthClearValue: 0 },
      });
      pass.setPipeline(finder);
      pass.setBindGroup(1, arrays);
      pass.setBindGroup(2, camera);
      pass.draw(4, pointCount);
      pass.end();
    },
    destroy() {
      for (const resource of [uniforms, looks, targets?.picture, targets?.depth]) resource?.destroy();
    },
  };
}
