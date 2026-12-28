// Draws grids with scene.wgsl, or with another Drawing such as that of fire.ts. The light of each
// pixel adds up in a buffer: one sample without noise while something moves, or many when nothing
// does.

import type { PicoVDBTextures } from '../ts/gpu/textures.ts';
import { picovdbHeightsWgsl, picovdbWgsl } from '../ts/shaders.ts';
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
  /** The grid with the red of the fog, before those with its green and blue. Without it, fog is white. */
  colors?: number;
}

/** The picture that Drawing.prepare adds passes for. */
export interface Preparation {
  encoder: GPUCommandEncoder;
  /** Groups 0 and 1, with Renderer.layouts. */
  groups: GPUBindGroup[];
  view: View;
  width: number;
  height: number;
  /** The last section that is drawn. */
  last: Section;
  /** Which sample of a still picture this is, from 0. Undefined while something moves. */
  sample?: number;
}

/** How grids are drawn: compute pipelines that add light to each pixel, as `draw` in scene.wgsl does. Their workgroups have 8 × 8 pixels. */
export interface Drawing {
  /** For a frame while something moves, and for a sample of a still picture. Groups 0 and 1 have Renderer.layouts. */
  readonly moving: GPUComputePipeline;
  readonly still: GPUComputePipeline;
  /** Group 2, for what else they read. */
  readonly group?: GPUBindGroup;
  /** Whether each sample of a still picture is drawn for all pixels at once. Otherwise it is drawn a few rows at a time. */
  readonly isWhole?: boolean;
  /**
   * Adds passes that run before the pipelines. `group` is read after this call. The time counts as
   * part of the first section. Leave out what `last` doesn't need, and it counts as part of a later
   * one.
   */
  prepare?(picture: Preparation): void;
  /** Frees its buffers and textures. The renderer never calls it. */
  destroy?(): void;
}

/** An entry of a bind group layout, without its number and shader stages. */
export type LayoutEntry = Omit<GPUBindGroupLayoutEntry, 'binding' | 'visibility'>;

/** Pixels in a workgroup, along each side. */
const GROUP = 8;

export class Renderer {
  /** Of the picture, in pixels. */
  width = 0;
  height = 0;
  readonly device: GPUDevice;
  /** The layouts of the groups that every Drawing gets: 0 has the view and the sums of the pixels, and 1 the grids. */
  readonly layouts: GPUBindGroupLayout[];
  private readonly scene: Drawing;
  private readonly shown: GPURenderPipeline;
  private readonly makeGround: () => Promise<Drawing>;
  private madeGround: Promise<Drawing> | undefined;
  private readonly uniforms: GPUBuffer;
  private readonly data = new ArrayBuffer(112);
  private sums: GPUBuffer | null = null;
  private picture: GPUBindGroup | null = null;
  private grids: GPUBindGroup | null = null;
  private view: View | null = null;
  private drawing: Drawing;

  /** Makes the pipelines. The pictures are for textures with this format. */
  static async create(device: GPUDevice, format: GPUTextureFormat): Promise<Renderer> {
    const module = device.createShaderModule({ label: 'scene', code: picovdbWgsl + picovdbHeightsWgsl + sceneWgsl });
    const { COMPUTE, FRAGMENT } = GPUShaderStage;
    const read = { buffer: { type: 'read-only-storage' } } as const;
    const layoutOf = (visibility: number, entries: LayoutEntry[]) =>
      device.createBindGroupLayout({ entries: entries.map((entry, binding) => ({ ...entry, binding, visibility })) });
    const picture = layoutOf(COMPUTE | FRAGMENT, [{ buffer: {} }, { buffer: { type: 'storage' } }]);
    const paged = { texture: { sampleType: 'uint', viewDimension: '2d-array' } } as const;
    const layouts = [picture, layoutOf(COMPUTE, [read, read, read, read, read, read, { texture: { sampleType: 'uint', viewDimension: '3d' } }, { texture: { viewDimension: '3d' } }, { sampler: {} }, paged, paged])];
    const layout = device.createPipelineLayout({ bindGroupLayouts: layouts });
    const draw = async (constants?: Record<string, number>): Promise<Drawing> => {
      const [moving, still] = await Promise.all([{ ...constants, IS_MOVING: 1 }, constants].map((constants) => device.createComputePipelineAsync({ layout, compute: { module, entryPoint: 'draw', constants } })));
      return { moving, still };
    };
    const [scene, shown] = await Promise.all([
      draw(),
      device.createRenderPipelineAsync({ layout: device.createPipelineLayout({ bindGroupLayouts: [picture] }), vertex: { module }, fragment: { module, targets: [{ format }] } }),
    ]);
    return new Renderer(device, layouts, scene, shown, () => draw({ IS_GROUND: 1 }));
  }

  private constructor(device: GPUDevice, layouts: GPUBindGroupLayout[], scene: Drawing, shown: GPURenderPipeline, makeGround: () => Promise<Drawing>) {
    this.device = device;
    this.layouts = layouts;
    this.scene = this.drawing = scene;
    this.shown = shown;
    this.makeGround = makeGround;
    this.uniforms = device.createBuffer({ label: 'view', size: this.data.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  }

  /** What draws heights. The first call makes its pipelines, so that other grids don't wait for them. */
  ground(): Promise<Drawing> {
    return (this.madeGround ??= this.makeGround());
  }

  /** Draws these grids from now on, with scene.wgsl by default. Heights need ground(). The buffers are in the order of their bindings. */
  setGrids(buffers: GPUBuffer[], { leaps, bricks, sampler, heights, tops }: PicoVDBTextures, drawing = this.scene): void {
    const resources = [...buffers.map((buffer) => ({ buffer })), leaps.createView(), bricks.createView(), sampler, ...[heights, tops].map((texture) => texture.createView({ dimension: '2d-array' }))];
    this.grids = this.device.createBindGroup({ layout: this.layouts[1], entries: resources.map((resource, binding) => ({ binding, resource })) });
    this.drawing = drawing;
  }

  /** Sets the size of the next picture and what it is of. */
  setView(width: number, height: number, view: View): void {
    this.width = width;
    this.height = height;
    this.view = view;
    new Float32Array(this.data).set([...view.eye, view.spread, ...view.right, view.radius, ...view.up, view.floor, ...view.forward, view.extinction, ...view.toKey]);
    new Uint32Array(this.data).set([0, width, height, SHOWS.indexOf(view.show), 0, ...view.grids, view.colors ?? 0], 19);
    const size = width * height * 16;
    if (this.sums && this.sums.size >= size) return;
    this.sums?.destroy();
    this.sums = this.device.createBuffer({ label: 'sums', size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this.picture = this.device.createBindGroup({ layout: this.layouts[0], entries: [this.uniforms, this.sums].map((buffer, binding) => ({ binding, resource: { buffer } })) });
  }

  /** Draws the whole picture without noise. One that stops after an earlier section is only good to measure the time. */
  drawMoving(last: Section = 'light'): void {
    this.draw(0, this.rows, last);
  }

  /** How many rows a sample of the still picture has. Each is a row of workgroups, or the whole picture. */
  get rows(): number {
    return this.drawing.isWhole ? 1 : Math.ceil(this.height / GROUP);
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
      this.draw(from, rows, 'light', Math.floor(row / this.rows));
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

  /** Draws some rows of a sample of the still picture. Without a `sample`, it draws a frame while something moves. */
  private draw(row: number, rows: number, last: Section, sample?: number): void {
    const numbers = new Uint32Array(this.data);
    numbers[19] = row * GROUP;
    numbers[23] = SECTIONS.indexOf(last);
    this.device.queue.writeBuffer(this.uniforms, 0, this.data);
    const encoder = this.device.createCommandEncoder();
    const { drawing, width, height } = this;
    const groups = [this.picture!, this.grids!];
    drawing.prepare?.({ encoder, groups, view: this.view!, width, height, last, sample });
    const pass = encoder.beginComputePass();
    pass.setPipeline(sample === undefined ? drawing.moving : drawing.still);
    [...groups, ...(drawing.group ? [drawing.group] : [])].forEach((group, i) => pass.setBindGroup(i, group));
    pass.dispatchWorkgroups(Math.ceil(width / GROUP), drawing.isWhole ? Math.ceil(height / GROUP) : rows);
    pass.end();
    this.device.queue.submit([encoder.finish()]);
  }
}
