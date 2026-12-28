// Sets up fire.wgsl to draw a sequence of smoke and flames, as an example of a sequence with a
// shader of your own.

import type { PicoVDBSequence } from '../ts/sequence.ts';
import { picovdbHeightsWgsl, picovdbWgsl } from '../ts/shaders.ts';
import fireWgsl from './fire.wgsl' with { type: 'text' };
import type { Drawing, LayoutEntry, Renderer } from './renderer.ts';
import sceneWgsl from './scene.wgsl' with { type: 'text' };

/** The light of the hottest flame along the longest side of the box, before black_body gives it a color. This keeps a fire equally bright at any resolution. */
const FLAME_LIGHT = 200;
/** Voxels along each side of a cell, as in the shader. */
const CELL = 4;
/** LIGHTS + COARSE_LIGHTS of the shader, and the bytes of a Light. */
const LIGHT_COUNT = 128 + 16;
const LIGHT_BYTES = 32;

/**
 * Makes a drawing for Renderer.setGrids of the frame that a sequence shows. The sequence needs two
 * names, first the smoke and then the flames. Call destroy on the drawing when it is no longer
 * drawn. Throws if the box around all frames is too large for a 3D texture, or if the GPU has no
 * memory for the light.
 */
export async function createFire({ device, layouts }: Renderer, { grids, largestValues }: PicoVDBSequence): Promise<Drawing> {
  // The box around all frames, rounded up to whole cells. It has one more voxel on each side, where
  // the fog fades to 0. The bounds of grids without voxels mean nothing.
  const some = grids.filter(({ upperCount }) => upperCount > 0);
  const min = [0, 1, 2].map((a) => Math.min(...some.map(({ boundsMin }) => boundsMin[a])) - 1);
  const size = min.map((v, a) => Math.ceil((Math.max(...some.map(({ boundsMax }) => boundsMax[a])) + 2 - v) / CELL) * CELL);
  const textureSize = size.map((v) => v / CELL);
  if (Math.max(...textureSize) > device.limits.maxTextureDimension3D) throw new Error(`the box around the frames is ${size.join(' × ')} voxels, which is too large`);
  device.pushErrorScope('out-of-memory');
  const [cells, incomingLight] = ['cells', 'incoming light'].map((label) =>
    device.createTexture({ label, format: 'rgba16float', dimension: '3d', size: textureSize, usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING }));
  if (await device.popErrorScope()) {
    for (const texture of [cells, incomingLight]) texture.destroy();
    throw new Error('the GPU has no memory for the light');
  }
  const volume = device.createBuffer({ label: 'volume', size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(volume, 0, new Float32Array([...min.map((v) => v - 0.5), FLAME_LIGHT / Math.max(...size), ...size, 1 / largestValues[1]]));
  const lights = device.createBuffer({ label: 'lights', size: LIGHT_COUNT * LIGHT_BYTES, usage: GPUBufferUsage.STORAGE });

  // Group 2, in the order of the binding numbers. Each entry point gets only those that it uses, as
  // WebGPU doesn't let a dispatch both read and write a texture.
  const read = { texture: { viewDimension: '3d' } } as const;
  const write = { storageTexture: { format: 'rgba16float', viewDimension: '3d' } } as const;
  const bindings: [LayoutEntry, GPUBindingResource][] = [
    [{ buffer: {} }, { buffer: volume }],
    [read, cells.createView()],
    [{ buffer: { type: 'read-only-storage' } }, { buffer: lights }],
    [read, incomingLight.createView()],
    [write, cells.createView()],
    [{ buffer: { type: 'storage' } }, { buffer: lights }],
    [write, incomingLight.createView()],
  ];
  const module = device.createShaderModule({ label: 'fire', code: picovdbWgsl + picovdbHeightsWgsl + sceneWgsl + fireWgsl });
  const bind = (numbers: number[]) => {
    const layout = device.createBindGroupLayout({ entries: numbers.map((binding) => ({ binding, visibility: GPUShaderStage.COMPUTE, ...bindings[binding][0] })) });
    const group = device.createBindGroup({ layout, entries: numbers.map((binding) => ({ binding, resource: bindings[binding][1] })) });
    const pipeline = (entryPoint: string, constants?: Record<string, number>) =>
      device.createComputePipelineAsync({ layout: device.createPipelineLayout({ bindGroupLayouts: [...layouts, layout] }), compute: { module, entryPoint, constants } });
    return { group, pipeline };
  };
  const workgroups = textureSize.map((v) => Math.ceil(v / 4));
  // They run in this order, as each one reads what those before it wrote.
  const kernels = await Promise.all([
    { name: 'make_cells', numbers: [0, 4], groups: workgroups },
    { name: 'make_lights', numbers: [1, 5], groups: [LIGHT_COUNT, 1, 1] },
    { name: 'make_incoming_light', numbers: [0, 1, 2, 6], groups: workgroups },
  ].map(async ({ name, numbers, groups }) => {
    const { group, pipeline } = bind(numbers);
    return { group, pipeline: await pipeline(name), groups };
  }));
  const { group, pipeline } = bind([0, 2, 3]);
  const [moving, still] = await Promise.all([pipeline('draw_fire', { IS_MOVING: 1 }), pipeline('draw_fire')]);
  return {
    moving,
    still,
    group,
    prepare({ encoder, groups: [picture, grids], sample }) {
      if (sample !== undefined) return; // the light is still there from the last moving frame
      const pass = encoder.beginComputePass();
      pass.setBindGroup(0, picture);
      pass.setBindGroup(1, grids);
      for (const { pipeline, group, groups: [x, y, z] } of kernels) {
        pass.setPipeline(pipeline);
        pass.setBindGroup(2, group);
        pass.dispatchWorkgroups(x, y, z);
      }
      pass.end();
    },
    destroy() {
      for (const resource of [volume, lights, cells, incomingLight]) resource.destroy();
    },
  };
}
