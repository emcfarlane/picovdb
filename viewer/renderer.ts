// Draws grids with scene.wgsl, or what else has pipelines like it. The light of each pixel adds up
// in a buffer: one sample without noise while something moves, or many samples when nothing does.

import type { PicoVDBTextures } from '../ts/gpu/textures.ts';
import { picovdbWgsl } from '../ts/shaders.ts';
import sceneWgsl from './scene.wgsl' with { type: 'text' };

/** What a picture can show, in the order of the constants of the shader. */
const SHOWS = ['light', 'levels', 'steps'] as const;

/** The sections of a frame, in the order of the constants of the shader: what the rays of the camera hit, the fog on their way, and the light there. */
const SECTIONS = ['surface', 'fog', 'light'] as const;
export type Section = (typeof SECTIONS)[number];

/** What the camera sees, in voxels. */
export interface View {
  eye: number[];
  /** How much wider a pixel gets per voxel of distance. */
  spread: number;
  /** To the right and to the top of the picture, at a distance of 1. */
  right: number[];
  up: number[];
  forward: number[];
  /** Of the ball around the model. */
  radius: number;
  /** The height of the floor. */
  floor: number;
  /** Of fog with density 1, per voxel. */
  extinction: number;
  /** The way to the key light. */
  toKey: number[];
  show: (typeof SHOWS)[number];
  /** The first grid to draw, and the one after the last. */
  grids: [number, number];
}

/** How something is drawn. */
export interface Drawing {
  /** For a frame while something moves, and to add a sample to a still picture. Group 0 has the layout of the renderer. */
  moving: GPUComputePipeline;
  still: GPUComputePipeline;
  /** Group 1: what they read. */
  group: GPUBindGroup;
  /** Works out what a moving picture needs first. The still one after it uses the same. Group 0 is set. */
  prepare?(pass: GPUComputePassEncoder): void;
  /** Frees what was made for it. */
  destroy?(): void;
}

/** How something is bound, but for its number and where. */
export type Layout = Omit<GPUBindGroupLayoutEntry, 'binding' | 'visibility'>;
const array = { buffer: { type: 'read-only-storage' } } as const;
/** How shaders bind grids, in the order of their numbers: the arrays, the leaps, the bricks, and the sampler. */
export const GRID_LAYOUT: Layout[] = [array, array, array, array, array, array, { texture: { sampleType: 'uint', viewDimension: '3d' } }, { texture: { viewDimension: '3d' } }, { sampler: {} }];
/** What they bind there. */
export const resourcesOf = (buffers: GPUBuffer[], { leaps, bricks, sampler }: PicoVDBTextures): GPUBindingResource[] => [...buffers.map((buffer) => ({ buffer })), leaps.createView(), bricks.createView(), sampler];

/** Pixels in a workgroup, along each side. */
const GROUP = 8;

export class Renderer {
  /** Of the picture, in pixels. */
  width = 0;
  height = 0;
  readonly device: GPUDevice;
  /** Group 0 of all that draws: the view and the sums. */
  readonly pictureLayout: GPUBindGroupLayout;
  private readonly moving: GPUComputePipeline;
  private readonly still: GPUComputePipeline;
  private readonly shown: GPURenderPipeline;
  private readonly uniforms: GPUBuffer;
  private readonly data = new ArrayBuffer(112);
  private sums: GPUBuffer | null = null;
  private picture: GPUBindGroup | null = null;
  private drawing: Drawing | null = null;

  /** Makes the pipelines. The pictures are for textures with this format. */
  static async create(device: GPUDevice, format: GPUTextureFormat): Promise<Renderer> {
    const module = device.createShaderModule({ label: 'scene', code: picovdbWgsl + sceneWgsl });
    const { COMPUTE, FRAGMENT } = GPUShaderStage;
    const layoutOf = (visibility: number, entries: Layout[]) =>
      device.createBindGroupLayout({ entries: entries.map((entry, binding) => ({ ...entry, binding, visibility })) });
    const picture = layoutOf(COMPUTE | FRAGMENT, [{ buffer: {} }, { buffer: { type: 'storage' } }]);
    const grids = layoutOf(COMPUTE, GRID_LAYOUT);
    const draw = (constants?: Record<string, number>) =>
      device.createComputePipelineAsync({ layout: device.createPipelineLayout({ bindGroupLayouts: [picture, grids] }), compute: { module, entryPoint: 'draw', constants } });
    return new Renderer(device, picture, ...(await Promise.all([
      draw({ IS_MOVING: 1 }),
      draw(),
      device.createRenderPipelineAsync({ layout: device.createPipelineLayout({ bindGroupLayouts: [picture] }), vertex: { module }, fragment: { module, targets: [{ format }] } }),
    ])));
  }

  private constructor(device: GPUDevice, pictureLayout: GPUBindGroupLayout, moving: GPUComputePipeline, still: GPUComputePipeline, shown: GPURenderPipeline) {
    this.device = device;
    this.pictureLayout = pictureLayout;
    this.moving = moving;
    this.still = still;
    this.shown = shown;
    this.uniforms = device.createBuffer({ label: 'view', size: this.data.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  }

  /** Draws the grids of these arrays from now on. */
  setGrids(buffers: GPUBuffer[], textures: PicoVDBTextures): void {
    const group = this.device.createBindGroup({ layout: this.still.getBindGroupLayout(1), entries: resourcesOf(buffers, textures).map((resource, binding) => ({ binding, resource })) });
    this.setDrawing({ moving: this.moving, still: this.still, group });
  }

  /** Draws something else from now on. */
  setDrawing(drawing: Drawing): void {
    this.drawing = drawing;
  }

  /** Sets the size of the next picture and what it is of. */
  setView(width: number, height: number, view: View): void {
    this.width = width;
    this.height = height;
    new Float32Array(this.data).set([...view.eye, view.spread, ...view.right, view.radius, ...view.up, view.floor, ...view.forward, view.extinction, ...view.toKey]);
    new Uint32Array(this.data).set([0, width, height, SHOWS.indexOf(view.show), 0, ...view.grids], 19);
    const size = width * height * 16;
    if (this.sums && this.sums.size >= size) return;
    this.sums?.destroy();
    this.sums = this.device.createBuffer({ label: 'sums', size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this.picture = this.device.createBindGroup({ layout: this.pictureLayout, entries: [this.uniforms, this.sums].map((buffer, binding) => ({ binding, resource: { buffer } })) });
  }

  /** Draws the whole picture without noise. One that stops after an earlier section is only good to measure the time. */
  drawMoving(last: Section = 'light'): void {
    this.draw(true, 0, this.rows, last);
  }

  /** How many rows of workgroups the picture has. */
  get rows(): number {
    return Math.ceil(this.height / GROUP);
  }

  /** Starts a still picture. */
  clear(): void {
    const encoder = this.device.createCommandEncoder();
    encoder.clearBuffer(this.sums!);
    this.device.queue.submit([encoder.finish()]);
  }

  /** Adds a sample to some rows of the still picture. They go on from the last row at the first one. */
  addSamples(row: number, count: number): void {
    while (count > 0) {
      const from = row % this.rows;
      const rows = Math.min(count, this.rows - from);
      this.draw(false, from, rows);
      row += rows;
      count -= rows;
    }
  }

  /** Shows what was drawn. */
  show(target: GPUTexture): void {
    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginRenderPass({ colorAttachments: [{ view: target.createView(), loadOp: 'clear', storeOp: 'store' }] });
    pass.setPipeline(this.shown);
    pass.setBindGroup(0, this.picture);
    pass.draw(3);
    pass.end();
    this.device.queue.submit([encoder.finish()]);
  }

  private draw(isMoving: boolean, row: number, rows: number, last: Section = 'light'): void {
    const numbers = new Uint32Array(this.data);
    numbers[19] = row * GROUP;
    numbers[23] = SECTIONS.indexOf(last);
    this.device.queue.writeBuffer(this.uniforms, 0, this.data);
    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    const { moving, still, group, prepare } = this.drawing!;
    pass.setBindGroup(0, this.picture);
    if (isMoving) prepare?.(pass);
    pass.setPipeline(isMoving ? moving : still);
    pass.setBindGroup(1, group);
    pass.dispatchWorkgroups(Math.ceil(this.width / GROUP), rows);
    pass.end();
    this.device.queue.submit([encoder.finish()]);
  }
}
