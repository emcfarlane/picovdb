// Sets up figure.wgsl to draw a model that bends, as an example of PicoVDBCage and PicoVDBSkin.

import type { Vec3 } from '../ts/edit.ts';
import { PicoVDBCage } from '../ts/gpu/cage.ts';
import { PicoVDBSkin, type SkinVertices } from '../ts/gpu/skin.ts';
import type { PicoVDBTextures } from '../ts/gpu/textures.ts';
import type { PicoVDBFile } from '../ts/picovdb.ts';
import { picovdbCageWgsl, picovdbWgsl } from '../ts/shaders.ts';
import figureWgsl from './figure.wgsl' with { type: 'text' };
import type { Clip, Figure } from './glb.ts';
import type { Drawing, LayoutEntry, Preparation, Renderer, View } from './renderer.ts';
import sceneWgsl from './scene.wgsl' with { type: 'text' };

/** The same as in the shaders. */
const SKY_MAPS = 4;
const KEY_RADIUS = 0.15;
/** Shadow maps: one of the key light, then those of the sky. Each is a layer of a texture, with MAP_SIZE texels along each side. */
const MAPS = 1 + SKY_MAPS;
const MAP_SIZE = 1024;
/** Bytes of a Lens and of a Map in the shader. Offsets in a uniform buffer are multiples of 256. */
const LENS_BYTES = 80;
const LENS_STRIDE = 256;
const MAP_BYTES = 80;
/** The distance from the camera to the near plane, in voxels. */
const NEAR = 0.01;

/** A box in voxels. */
export interface Box { min: number[]; max: number[] }

/** A motion that repeats and has no bones. */
export interface Bend {
  name: string;
  /** In seconds. */
  duration: number;
  /** What PicoVDBCage.move takes to put the points where they are at a time, in seconds. */
  placeAt(time: number): (...rest: Vec3) => Vec3;
}
export type Motion = Clip | Bend;

/** How a model moves: with bones if it has `vertices`, or else without. `box` is around the model in all of its poses. */
export interface Motions { clips: Motion[]; box: Box; vertices?: SkinVertices }

const dot = (a: number[], b: number[]) => a.reduce((sum, v, i) => sum + v * b[i], 0);
const unit = (a: number[]) => a.map((v) => v / Math.hypot(...a));
const cross = (a: number[], b: number[]) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
/** The numbers of a 4 × 4 matrix column by column, as WGSL has them, from its rows. */
const fromRows = (rows: number[][]) => [0, 1, 2, 3].flatMap((column) => rows.map((row) => row[column]));

/** Two numbers from 0 to 1 for a sample. The next ones fill the gaps between those before. */
export const quasiRandom = (sample: number) => [0.7548776662, 0.569840291].map((v) => (0.5 + sample * v) % 1);
/** The matrix from voxels to clip space, for a picture whose rays go through their pixels at `shift`. The depth is NEAR divided by how far ahead a point is. */
export function cameraMatrix({ eye, right, up, forward }: View, width: number, height: number, shift: number[]): number[] {
  // The middle of a pixel shows the ray that goes through it at `shift`.
  const [x, y] = [1 - 2 * shift[0], 2 * shift[1] - 1].map((v, axis) => v / [width, height][axis]);
  const row = (way: number[], scale: number, ahead: number) => {
    const rows = way.map((v, axis) => v * scale + forward[axis] * ahead);
    return [...rows, -dot(rows, eye)];
  };
  return fromRows([row(right, 1 / dot(right, right), x), row(up, 1 / dot(up, up), y), [0, 0, 0, NEAR], row(forward, 1, 0)]);
}
/** A point on a ball with radius 1, from two numbers from 0 to 1. */
const onBall = ([u, v]: number[]) => {
  const z = 1 - 2 * u;
  const r = Math.sqrt(1 - z * z);
  return [r * Math.cos(2 * Math.PI * v), r * Math.sin(2 * Math.PI * v), z];
};

/** The box around a figure in all of its clips, from its box at rest. */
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
  /** Moves the model for the next picture, to where it is in one of its clips at a time in seconds. */
  pose(clip: Motion, time: number): void;
  destroy(): void;
}

/** Prepares to draw a file that moves, from its arrays and textures on the GPU. The result is for Renderer.setGrids. Throws if the model has no surface. */
export async function createFigure({ device, layouts }: Renderer, file: PicoVDBFile, buffers: GPUBuffer[], { bricks, sampler }: PicoVDBTextures, { box, vertices }: Motions): Promise<FigureDrawing> {
  const module = device.createShaderModule({ label: 'figure', code: picovdbWgsl + picovdbCageWgsl + sceneWgsl + figureWgsl });
  /** The bindings of draw_figure in group 2: all but `lens`. */
  const entries: LayoutEntry[] = [
    { buffer: {} },
    { texture: { sampleType: 'unfilterable-float', viewDimension: '3d' } },
    { buffer: {} },
    { texture: { sampleType: 'depth', viewDimension: '2d-array' } },
    { sampler: { type: 'comparison' } },
    { texture: { sampleType: 'uint' } },
  ];
  const layout = device.createBindGroupLayout({ entries: entries.map((entry, binding) => ({ ...entry, binding, visibility: GPUShaderStage.COMPUTE })) });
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

  const cage = new PicoVDBCage(device, file, vertices ? 16 : 64); // a Bend is smooth, so a few points are enough
  const skin = vertices ? new PicoVDBSkin(cage, vertices) : null;

  const uniform = (label: string, size: number) => device.createBuffer({ label, size, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const lenses = uniform('lenses', LENS_STRIDE * (1 + MAPS));
  const mapsUniform = uniform('maps', MAP_BYTES * MAPS + 16);
  const target = (label: string, format: GPUTextureFormat, size: number[]) => device.createTexture({ label, format, size, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
  const maps = target('maps', 'depth32float', [MAP_SIZE, MAP_SIZE, MAPS]);
  const mapViews = Array.from({ length: MAPS }, (_, map) => maps.createView({ dimension: '2d', baseArrayLayer: map, arrayLayerCount: 1 }));
  const nearer = device.createSampler({ compare: 'greater-equal', magFilter: 'linear', minFilter: 'linear' });
  const bind = (layout: GPUBindGroupLayout, resources: Record<number, GPUBindingResource>) =>
    device.createBindGroup({ layout, entries: Object.entries(resources).map(([binding, resource]) => ({ binding: Number(binding), resource })) });
  const moved = { 0: { buffer: cage.uniforms }, 1: cage.points.createView() };
  /** Groups 1 and 2 to draw the leaves with each lens. */
  const lensGroups = [finder, ...Array<GPURenderPipeline>(MAPS).fill(shader)].map((pipeline, i) => [
    bind(pipeline.getBindGroupLayout(1), { 0: { buffer: buffers[0] }, 7: bricks.createView(), 8: sampler }),
    bind(pipeline.getBindGroupLayout(2), { ...moved, 6: { buffer: lenses, offset: LENS_STRIDE * i, size: LENS_BYTES } }),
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
    const group = bind(layout, { ...moved, 2: { buffer: mapsUniform }, 3: maps.createView(), 4: nearer, 5: picture.createView() });
    return (targets = { picture, depth, group });
  };

  /** Writes the lenses of the camera and of the maps, and returns how many maps the picture needs. */
  const aim = (view: View, width: number, height: number, sample?: number) => {
    const { eye, toKey } = view;
    const isMoving = sample === undefined;
    const shift = isMoving ? [0.5, 0.5] : quasiRandom(sample);
    device.queue.writeBuffer(lenses, 0, new Float32Array([...cameraMatrix(view, width, height, shift), ...eye, 1]));

    // Not the two numbers of `shift`, or each side of a pixel would only see one side of the light.
    const key = isMoving ? toKey : unit(toKey.map((v, axis) => v + KEY_RADIUS * onBall(quasiRandom(sample * SKY_MAPS))[axis]));
    const ways = [key, ...Array.from({ length: isMoving ? 0 : SKY_MAPS }, (_, i) => onBall(quasiRandom(sample! * SKY_MAPS + i)))];
    ways.forEach((way, i) => {
      const side = unit(cross(way, Math.abs(way[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0]));
      // The ball around the figure fills the map, up to a few texels. The light is on the side with depth 1.
      const rows = [side, cross(way, side), way.map((v) => v / 2)].map((axis, k) => {
        const row = axis.map((v) => v / reach);
        return [...row, (k === 2 ? 0.5 : 0) - dot(row, center)];
      });
      const matrix = fromRows([...rows, [0, 0, 0, 1]]);
      device.queue.writeBuffer(lenses, LENS_STRIDE * (1 + i), new Float32Array([...matrix, ...way.map((v) => v * 2 * reach), 0]));
      device.queue.writeBuffer(mapsUniform, MAP_BYTES * i, new Float32Array([...matrix, ...way, texel]));
    });
    device.queue.writeBuffer(mapsUniform, MAP_BYTES * MAPS, new Float32Array(shift));
    return ways.length;
  };

  return {
    moving,
    still,
    isWhole: true,
    get group() {
      return targets!.group;
    },
    pose(clip, time) {
      if ('bonesAt' in clip) bones = clip.bonesAt(time);
      else cage.move(clip.placeAt(time));
    },
    prepare({ encoder, view, width, height, last, sample }: Preparation) {
      if (bones) skin?.move(encoder, bones);
      bones = null;
      const { picture, depth } = targetsFor(width, height);
      const mapCount = aim(view, width, height, sample);
      const drawWith = (lens: number, pass: GPURenderPassEncoder, pipeline: GPURenderPipeline, pixelWidth: number) => {
        pass.setPipeline(pipeline);
        lensGroups[lens].forEach((group, i) => pass.setBindGroup(i + 1, group));
        cage.draw(pass, pixelWidth);
        pass.end();
      };
      // How wide a pixel is where the ball around the figure is nearest, in voxels.
      const pixelWidth = Math.max(Math.hypot(...view.eye.map((v, axis) => v - center[axis])) - radius, 0) * view.spread;
      drawWith(0, encoder.beginRenderPass({
        colorAttachments: [{ view: picture.createView(), loadOp: 'clear', storeOp: 'store', clearValue: [0xffffffff, 0, 0, 0] }],
        depthStencilAttachment: { view: depth.createView(), depthLoadOp: 'clear', depthStoreOp: 'discard', depthClearValue: 0 },
      }), finder, pixelWidth);
      if (last === 'surface') return;
      mapViews.slice(0, mapCount).forEach((map, i) => drawWith(1 + i, encoder.beginRenderPass({
        colorAttachments: [],
        depthStencilAttachment: { view: map, depthLoadOp: 'clear', depthStoreOp: 'store', depthClearValue: 0 },
      }), shader, Math.max(pixelWidth, 2 * texel))); // for a shadow, voxels as wide as two texels are fine enough
    },
    destroy() {
      skin?.destroy();
      cage.destroy();
      for (const resource of [lenses, mapsUniform, maps, targets?.picture, targets?.depth]) resource?.destroy();
    },
  };
}
