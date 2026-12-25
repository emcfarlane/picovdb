// Sets up figure.wgsl to draw a model that bends, as an example of a cage.

import type { Vec3 } from '../ts/edit.ts';
import { PicoVDBCage } from '../ts/gpu/cage.ts';
import { PicoVDBSkin } from '../ts/gpu/skin.ts';
import { PicoVDBTextures } from '../ts/gpu/textures.ts';
import { uploadBuffer } from '../ts/gpu/device.ts';
import { gridBytes, type PicoVDBFile } from '../ts/picovdb.ts';
import { picovdbCageWgsl, picovdbWgsl } from '../ts/shaders.ts';
import figureWgsl from './figure.wgsl' with { type: 'text' };
import type { Clip, Figure } from './glb.ts';
import type { Drawing, LayoutEntry, Preparation, Renderer, View } from './renderer.ts';
import sceneWgsl from './scene.wgsl' with { type: 'text' };

/** SKY_MAPS and KEY_RADIUS of the shaders. */
const SKY_MAPS = 4;
const KEY_RADIUS = 0.15;
/** The maps of the key light and of the sky, which are the layers of a texture, and the texels along each side of one. */
const MAPS = 1 + SKY_MAPS;
const MAP_SIZE = 1024;
/** Bytes of a Lens and of a Map in the shader. Offsets in a uniform buffer are multiples of 256. */
const LENS_BYTES = 80;
const LENS_STRIDE = 256;
const MAP_BYTES = 80;
/** Nothing is drawn that is closer to the camera, in voxels. */
const NEAR = 0.01;

/** A box in voxels. */
export interface Box { min: number[]; max: number[] }

/** A motion without bones that repeats. */
export interface Bend {
  name: string;
  /** In seconds. */
  duration: number;
  /** Where each point of the cage is at a time, from its place at rest. */
  placeAt(time: number): (...rest: Vec3) => Vec3;
}
export type Motion = Clip | Bend;

/** How a model moves: with bones, or with a point of the cage every `step` voxels. `box` is the one around all poses. */
export type Motions = { box: Box } & (Figure | { clips: Bend[]; step: number });

const dot = (a: number[], b: number[]) => a.reduce((sum, v, i) => sum + v * b[i], 0);
const unit = (a: number[]) => a.map((v) => v / Math.hypot(...a));
const cross = (a: number[], b: number[]) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
/** A matrix column by column, from the 4 numbers that each row takes the product of a place with. */
const fromRows = (rows: number[][]) => [0, 1, 2, 3].flatMap((column) => rows.map((row) => row[column]));

/** Two numbers from 0 to 1 for a sample. The next ones fill the gaps between those before. */
const spread = (sample: number) => [0.7548776662, 0.569840291].map((v) => (0.5 + sample * v) % 1);
const onBall = ([u, v]: number[]) => {
  const z = 1 - 2 * u;
  const r = Math.sqrt(1 - z * z);
  return [r * Math.cos(2 * Math.PI * v), r * Math.sin(2 * Math.PI * v), z];
};

/** The box around a figure in all of its clips. Its own box is the one at rest. */
export function boxOfClips({ vertices: { positions, joints, weights }, clips }: Figure, { min, max }: Box): Box {
  const box = { min: [...min], max: [...max] };
  for (const clip of clips) {
    for (let time = 0; time < clip.duration; time += 0.1) {
      const bones = clip.bonesAt(time);
      for (let i = 0; i < positions.length / 3; i++) {
        for (let axis = 0; axis < 3; axis++) {
          let place = 0;
          for (let k = i * 4; k < i * 4 + 4; k++) {
            const bone = joints[k] * 16 + axis;
            place += weights[k] * (bones[bone] * positions[i * 3] + bones[bone + 4] * positions[i * 3 + 1] + bones[bone + 8] * positions[i * 3 + 2] + bones[bone + 12]);
          }
          box.min[axis] = Math.min(box.min[axis], place);
          box.max[axis] = Math.max(box.max[axis], place);
        }
      }
    }
  }
  // The feet stand on the floor, which stays where it is.
  return { min: [box.min[0], min[1], box.min[2]], max: box.max };
}

export interface FigureDrawing extends Drawing {
  /** What it draws, for Renderer.setGrids. */
  readonly buffers: GPUBuffer[];
  readonly textures: PicoVDBTextures;
  /** Moves the model to where it is in one of its clips at a time in seconds, for the next picture. */
  pose(clip: Motion, time: number): void;
  destroy(): void;
}

/** Makes a drawing for Renderer.setGrids. */
export async function createFigure({ device, layouts }: Renderer, file: PicoVDBFile, motions: Motions): Promise<FigureDrawing> {
  const { box } = motions;
  const module = device.createShaderModule({ label: 'figure', code: picovdbWgsl + picovdbCageWgsl + sceneWgsl + figureWgsl });
  const { COMPUTE } = GPUShaderStage;
  const entries: LayoutEntry[] = [
    { buffer: {} },
    { texture: { sampleType: 'unfilterable-float', viewDimension: '3d' } },
    { buffer: {} },
    { texture: { sampleType: 'depth', viewDimension: '2d-array' } },
    { sampler: { type: 'comparison' } },
    { texture: { sampleType: 'uint' } },
  ];
  /** The bindings of draw_figure in group 2: all but the lens. */
  const numbers = [0, 1, 3, 4, 5, 6];
  const layout = device.createBindGroupLayout({ entries: entries.map((entry, i) => ({ ...entry, binding: numbers[i], visibility: COMPUTE })) });
  const draw = (constants?: Record<string, number>) =>
    device.createComputePipelineAsync({ layout: device.createPipelineLayout({ bindGroupLayouts: [...layouts, layout] }), compute: { module, entryPoint: 'draw_figure', constants } });
  const drawLeaves = (entryPoint: string, targets: GPUColorTargetState[]) =>
    device.createRenderPipelineAsync({
      layout: 'auto',
      vertex: { module, entryPoint: 'leaf_corner', buffers: PicoVDBCage.vertexBuffers },
      fragment: { module, entryPoint, targets },
      primitive: { cullMode: 'front' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'greater' },
    });
  const [moving, still, finder, shader] = await Promise.all([
    draw({ IS_MOVING: 1 }),
    draw(),
    drawLeaves('find_surface', [{ format: 'rg32uint' }]),
    drawLeaves('find_shadow', []),
  ]);

  const hasBones = 'vertices' in motions;
  const cage = new PicoVDBCage(device, file, hasBones ? undefined : motions.step); // first, as it throws if there is no surface
  const buffers = [gridBytes(file.grids), file.roots, file.uppers, file.lowers, file.leaves, file.values].map((array) => uploadBuffer(device, array, 'figure'));
  const textures = PicoVDBTextures.fromFile(device, buffers, file);
  const skin = hasBones ? new PicoVDBSkin(cage, motions.vertices) : null;

  const uniform = (label: string, size: number) => device.createBuffer({ label, size, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const lenses = uniform('lenses', LENS_STRIDE * (1 + MAPS));
  const mapsUniform = uniform('maps', MAP_BYTES * MAPS + 32);
  const target = (label: string, format: GPUTextureFormat, size: number[]) => device.createTexture({ label, format, size, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
  const maps = target('maps', 'depth32float', [MAP_SIZE, MAP_SIZE, MAPS]);
  const mapViews = Array.from({ length: MAPS }, (_, map) => maps.createView({ dimension: '2d', baseArrayLayer: map, arrayLayerCount: 1 }));
  const nearer = device.createSampler({ compare: 'greater-equal', magFilter: 'linear', minFilter: 'linear' });
  const bind = (layout: GPUBindGroupLayout, resources: Record<number, GPUBindingResource>) =>
    device.createBindGroup({ layout, entries: Object.entries(resources).map(([binding, resource]) => ({ binding: Number(binding), resource })) });
  const moved = { 0: { buffer: cage.box }, 1: cage.points.createView() };
  /** Groups 1 and 2 to draw the leaves with each lens. */
  const lensGroups = [finder, ...Array<GPURenderPipeline>(MAPS).fill(shader)].map((pipeline, i) => [
    bind(pipeline.getBindGroupLayout(1), { 0: { buffer: buffers[0] }, 7: textures.bricks.createView(), 8: textures.sampler }),
    bind(pipeline.getBindGroupLayout(2), { ...moved, 2: { buffer: lenses, offset: LENS_STRIDE * i, size: LENS_BYTES } }),
  ]);

  const center = box.min.map((v, axis) => (v + box.max[axis]) / 2);
  const radius = Math.hypot(...box.max.map((v, axis) => v - box.min[axis])) / 2;
  const reach = radius * 1.01;
  const texel = (2 * reach) / MAP_SIZE;
  let targets: { picture: GPUTexture; depth: GPUTexture; group: GPUBindGroup } | null = null;
  let bones: Float32Array<ArrayBuffer> | null = null;

  /** Makes the textures for the pixels again if the picture has another size. */
  const targetsFor = (width: number, height: number) => {
    if (targets?.picture.width === width && targets.picture.height === height) return targets;
    targets?.picture.destroy();
    targets?.depth.destroy();
    const [picture, depth] = [target('picture', 'rg32uint', [width, height]), target('depth', 'depth32float', [width, height])];
    const group = bind(layout, { ...moved, 3: { buffer: mapsUniform }, 4: maps.createView(), 5: nearer, 6: picture.createView() });
    return (targets = { picture, depth, group });
  };

  /** Sets the lenses, and returns how many maps the picture needs. */
  const aim = ({ eye, right, up, forward, toKey }: View, width: number, height: number, sample?: number) => {
    const isMoving = sample === undefined;
    const shift = isMoving ? [0.5, 0.5] : spread(sample);
    // The middle of a pixel shows the ray that goes through it at `shift`.
    const [x, y] = [1 - 2 * shift[0], 2 * shift[1] - 1].map((v, axis) => v / [width, height][axis]);
    const row = (way: number[], scale: number, ahead: number) => {
      const rows = way.map((v, axis) => v * scale + forward[axis] * ahead);
      return [...rows, -dot(rows, eye)];
    };
    const lens = fromRows([row(right, 1 / dot(right, right), x), row(up, 1 / dot(up, up), y), [0, 0, 0, NEAR], row(forward, 1, 0)]);
    device.queue.writeBuffer(lenses, 0, new Float32Array([...lens, ...eye, 1]));

    // Not the two numbers of `shift`, or each side of a pixel would only see one side of the light.
    const key = isMoving ? toKey : unit(toKey.map((v, axis) => v + KEY_RADIUS * onBall(spread(sample * SKY_MAPS))[axis]));
    const ways = [key, ...Array.from({ length: isMoving ? 0 : SKY_MAPS }, (_, i) => onBall(spread(sample! * SKY_MAPS + i)))];
    ways.forEach((way, i) => {
      const side = unit(cross(way, Math.abs(way[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0]));
      // The ball around the figure fills the map, up to a few texels. The light is on the side with depth 1.
      const rows = [side, cross(way, side), way.map((v) => v / 2)].map((axis, k) => {
        const row = axis.map((v) => v / reach);
        return [...row, (k === 2 ? 0.5 : 0) - dot(row, center)];
      });
      device.queue.writeBuffer(lenses, LENS_STRIDE * (1 + i), new Float32Array([...fromRows([...rows, [0, 0, 0, 1]]), ...way.map((v) => v * 2 * reach), 0]));
      // From -1 to 1 in the map to 0 to 1 in the texture, where y goes down.
      const [across, down] = [0.5, -0.5].map((by, axis) => rows[axis].map((v, k) => v * by + (k === 3 ? 0.5 : 0)));
      device.queue.writeBuffer(mapsUniform, MAP_BYTES * i, new Float32Array([...fromRows([across, down, rows[2], [0, 0, 0, 1]]), ...way, texel]));
    });
    device.queue.writeBuffer(mapsUniform, MAP_BYTES * MAPS, new Float32Array([...center, radius, ...shift]));
    return ways.length;
  };

  return {
    moving,
    still,
    isWhole: true,
    get group() {
      return targets!.group;
    },
    buffers,
    textures,
    pose(clip, time) {
      if ('bonesAt' in clip) bones = clip.bonesAt(time);
      else cage.move(clip.placeAt(time));
    },
    prepare({ encoder, view, width, height, last, sample }: Preparation) {
      if (bones) skin?.move(encoder, bones);
      bones = null;
      const { picture, depth } = targetsFor(width, height);
      const mapCount = aim(view, width, height, sample);
      const drawWith = (lens: number, pass: GPURenderPassEncoder, pipeline: GPURenderPipeline, pixel: number) => {
        pass.setPipeline(pipeline);
        lensGroups[lens].forEach((group, i) => pass.setBindGroup(i + 1, group));
        cage.draw(pass, pixel);
        pass.end();
      };
      const nearest = Math.max(Math.hypot(...view.eye.map((v, axis) => v - center[axis])) - radius, 0) * view.spread;
      drawWith(0, encoder.beginRenderPass({
        colorAttachments: [{ view: picture.createView(), loadOp: 'clear', storeOp: 'store', clearValue: [0xffffffff, 0, 0, 0] }],
        depthStencilAttachment: { view: depth.createView(), depthLoadOp: 'clear', depthStoreOp: 'discard', depthClearValue: 0 },
      }), finder, nearest);
      if (last === 'surface') return;
      mapViews.slice(0, mapCount).forEach((map, i) => drawWith(1 + i, encoder.beginRenderPass({
        colorAttachments: [],
        depthStencilAttachment: { view: map, depthLoadOp: 'clear', depthStoreOp: 'store', depthClearValue: 0 },
      }), shader, Math.max(nearest, 2 * texel))); // voxels of two texels are fine enough for a shadow
    },
    destroy() {
      skin?.destroy();
      cage.destroy();
      textures.destroy();
      for (const resource of [...buffers, lenses, mapsUniform, maps, targets?.picture, targets?.depth]) resource?.destroy();
    },
  };
}
