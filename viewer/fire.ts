// Draws a sequence with fire.wgsl: its first channel is smoke, and the second is flames.

import type { PicoVDBSequence } from '../ts/sequence.ts';
import { picovdbWgsl } from '../ts/shaders.ts';
import fireWgsl from './fire.wgsl' with { type: 'text' };
import type { Drawing, Renderer } from './renderer.ts';
import sceneWgsl from './scene.wgsl' with { type: 'text' };

/** The light that the hottest flame gives off, if it is as long as the longest side of the box. */
const FLAME_LIGHT = 200;
/** Voxels along each side of a cell, as in the shader. */
const CELL = 4;
/** How many lights there are, and the bytes of one, as in the shader. */
const LIGHTS = 128 + 16;
const LIGHT_BYTES = 32;

/** Prepares to draw the frame that is in the texture of a sequence, whichever it is at the time. */
export async function drawFire({ device, pictureLayout }: Renderer, { texture, origin, size, largest }: PicoVDBSequence): Promise<Drawing> {
  const look = device.createBuffer({ label: 'look', size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(look, 0, new Float32Array([...origin, FLAME_LIGHT / Math.max(...size), 1 / (largest[1] ?? 1)]));
  const lights = device.createBuffer({ label: 'lights', size: LIGHTS * LIGHT_BYTES, usage: GPUBufferUsage.STORAGE });
  const cellsOf = size.map((v) => v / CELL);
  const [cells, lit] = ['cells', 'lit'].map((label) =>
    device.createTexture({ label, format: 'rgba16float', dimension: '3d', size: cellsOf, usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING }));

  // By number, as in the shader. Each entry point has some of them.
  const read = { texture: { viewDimension: '3d' } } as const;
  const write = { storageTexture: { format: 'rgba16float', viewDimension: '3d' } } as const;
  const bindings: [Omit<GPUBindGroupLayoutEntry, 'binding' | 'visibility'>, GPUBindingResource][] = [
    [{ buffer: {} }, { buffer: look }],
    [read, texture.createView()],
    [{ sampler: {} }, device.createSampler({ magFilter: 'linear', minFilter: 'linear' })],
    [read, cells.createView()],
    [{ buffer: { type: 'read-only-storage' } }, { buffer: lights }],
    [read, lit.createView()],
    [write, cells.createView()],
    [{ buffer: { type: 'storage' } }, { buffer: lights }],
    [write, lit.createView()],
  ];
  const module = device.createShaderModule({ label: 'fire', code: picovdbWgsl + sceneWgsl + fireWgsl });
  const bind = (numbers: number[]) => {
    const layout = device.createBindGroupLayout({ entries: numbers.map((binding) => ({ binding, visibility: GPUShaderStage.COMPUTE, ...bindings[binding][0] })) });
    const group = device.createBindGroup({ layout, entries: numbers.map((binding) => ({ binding, resource: bindings[binding][1] })) });
    const pipeline = (entryPoint: string, constants?: Record<string, number>) =>
      device.createComputePipelineAsync({ layout: device.createPipelineLayout({ bindGroupLayouts: [pictureLayout, layout] }), compute: { module, entryPoint, constants } });
    return { group, pipeline };
  };
  const groupsOf = cellsOf.map((v) => Math.ceil(v / 4));
  const kernels = await Promise.all([
    { name: 'make_cells', numbers: [0, 1, 2, 6], groups: groupsOf },
    { name: 'make_lights', numbers: [3, 7], groups: [LIGHTS, 1, 1] },
    { name: 'make_lit', numbers: [1, 2, 3, 4, 8], groups: groupsOf },
  ].map(async ({ name, numbers, groups }) => {
    const { group, pipeline } = bind(numbers);
    return { group, pipeline: await pipeline(name), groups };
  }));
  const { group, pipeline } = bind([0, 1, 2, 4, 5]);
  const [moving, still] = await Promise.all([pipeline('burn', { IS_MOVING: 1 }), pipeline('burn')]);
  return {
    moving,
    still,
    group,
    prepare(pass) {
      for (const { pipeline, group, groups: [x, y, z] } of kernels) {
        pass.setPipeline(pipeline);
        pass.setBindGroup(1, group);
        pass.dispatchWorkgroups(x, y, z);
      }
    },
    destroy() {
      for (const resource of [look, lights, cells, lit]) resource.destroy();
    },
  };
}
