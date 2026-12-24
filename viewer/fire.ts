// Draws a sequence with fire.wgsl: the first grid of a frame is smoke, and the second is flames.

import type { PicoVDBSequence } from '../ts/sequence.ts';
import { picovdbWgsl } from '../ts/shaders.ts';
import fireWgsl from './fire.wgsl' with { type: 'text' };
import { GRID_LAYOUT, resourcesOf, type Drawing, type Layout, type Renderer } from './renderer.ts';
import sceneWgsl from './scene.wgsl' with { type: 'text' };

/** The light that the hottest flame gives off, if it is as long as the longest side of the box. */
const FLAME_LIGHT = 200;
/** Voxels along each side of a cell, as in the shader. */
const CELL = 4;
/** How many lights there are, and the bytes of one, as in the shader. */
const LIGHTS = 128 + 16;
const LIGHT_BYTES = 32;

/** Prepares to draw the frame that a sequence shows, whichever it is at the time. */
export async function drawFire({ device, pictureLayout }: Renderer, { buffers, textures, grids, largest }: PicoVDBSequence): Promise<Drawing> {
  // The box around all frames, and a voxel more on each side, where the fog ends. A frame without fog has no bounds.
  const some = grids.filter(({ upperCount }) => upperCount > 0);
  const min = [0, 1, 2].map((a) => Math.min(...some.map(({ boundsMin }) => boundsMin[a])) - 1);
  const size = min.map((v, a) => Math.ceil((Math.max(...some.map(({ boundsMax }) => boundsMax[a])) + 2 - v) / CELL) * CELL);
  const cellsOf = size.map((v) => v / CELL);
  if (Math.max(...cellsOf) > device.limits.maxTextureDimension3D) throw new Error(`the box around the frames is ${size.join(' × ')} voxels, which is too large`);
  device.pushErrorScope('out-of-memory');
  const [cells, lit] = ['cells', 'lit'].map((label) =>
    device.createTexture({ label, format: 'rgba16float', dimension: '3d', size: cellsOf, usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING }));
  if (await device.popErrorScope()) {
    for (const texture of [cells, lit]) texture.destroy();
    throw new Error('the GPU has no memory for the light');
  }
  const look = device.createBuffer({ label: 'look', size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(look, 0, new Float32Array([...min.map((v) => v - 0.5), FLAME_LIGHT / Math.max(...size), ...size, largest.length > 1 ? 1 / largest[1] : 0]));
  const lights = device.createBuffer({ label: 'lights', size: LIGHTS * LIGHT_BYTES, usage: GPUBufferUsage.STORAGE });

  // By number, as in the shader. Each entry point has some of them.
  const read = { texture: { viewDimension: '3d' } } as const;
  const write = { storageTexture: { format: 'rgba16float', viewDimension: '3d' } } as const;
  const resources = resourcesOf(Object.values(buffers), textures);
  const bindings: [Layout, GPUBindingResource][] = [
    ...GRID_LAYOUT.map((layout, i): [Layout, GPUBindingResource] => [layout, resources[i]]),
    [{ buffer: {} }, { buffer: look }],
    [read, cells.createView()],
    [{ buffer: { type: 'read-only-storage' } }, { buffer: lights }],
    [read, lit.createView()],
    [write, cells.createView()],
    [{ buffer: { type: 'storage' } }, { buffer: lights }],
    [write, lit.createView()],
  ];
  const fog = [0, 1, 2, 5, 6, 7, 8]; // it doesn't read the lower nodes and the leaves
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
    { name: 'make_cells', numbers: [...fog, 9, 13], groups: groupsOf },
    { name: 'make_lights', numbers: [10, 14], groups: [LIGHTS, 1, 1] },
    { name: 'make_lit', numbers: [8, 9, 10, 11, 15], groups: groupsOf },
  ].map(async ({ name, numbers, groups }) => {
    const { group, pipeline } = bind(numbers);
    return { group, pipeline: await pipeline(name), groups };
  }));
  const { group, pipeline } = bind([...fog, 9, 11, 12]);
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
