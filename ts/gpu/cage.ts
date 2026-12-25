// Draws a model that bends, such as a figure that walks.
//
// A cage is a grid of points around the model. Move the points, and the model bends with them. The
// file and its textures don't change, so the model keeps its voxels, its paint, and your own data.
//
//   const cage = new PicoVDBCage(device, file);
//   // Bind cage.uniforms and cage.points for the functions of picovdbCageWgsl.
//   cage.move((x, y, z) => [x + Math.sin(y / 50) * 10, y, z]); // bend it
//   cage.draw(pass, 1); // in a render pass, with your own pipeline
//
// wgsl/cage.wgsl starts with the shaders for the pipeline. To move the points with bones, use
// PicoVDBSkin.
//
// "At rest" means before any point has moved: where the voxels are in the file.

import { LEAF_U32, type PicoVDBFile } from '../picovdb.ts';
import type { Vec3 } from '../edit.ts';
import { regionsOf, sidesOf } from './textures.ts';

/**
 * The triangles of a leaf, as indices of its vertices. A leaf is a block of 8³ voxels. It is drawn as
 * 6 tetrahedra, called pieces, which have 4 corners and 4 sides each.
 */
const INDICES = [0, 1, 2, 3, 4, 5].flatMap((piece) => [0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3].map((corner) => piece * 4 + corner));

/**
 * The widest leaves that are drawn, in voxels of the full resolution. Only the corners of a leaf
 * move, so the leaves of coarser levels are too large to bend well.
 */
const WIDEST_LEAF = 32;

/**
 * A grid of points around a model, and the leaves that the points move. Leaves are the blocks of 8³
 * voxels that a model is made of.
 */
export class PicoVDBCage {
  /**
   * The `buffers` of the vertex state, for the pipeline that draws the leaves. Pass the attributes
   * at locations 0 and 1 to `picovdbCageVertex`.
   *
   * The pipeline needs a depth test and `cullMode: 'front'`. Leaves are drawn by the sides where
   * rays leave them, so that they also show when the camera is inside of one.
   */
  static readonly vertexBuffers: GPUVertexBufferLayout[] = [{
    arrayStride: 20,
    stepMode: 'instance',
    attributes: [
      { shaderLocation: 0, offset: 0, format: 'sint32x4' },
      { shaderLocation: 1, offset: 16, format: 'uint32' },
    ],
  }];

  readonly device: GPUDevice;
  /** Where the first point is at rest, in voxels. */
  readonly origin: Vec3;
  /** How many points there are along each axis. */
  readonly size: Vec3;
  /** How many voxels there are from one point to the next. */
  readonly spacing: number;
  /**
   * Where the points are now, with x, y, and z in the first three channels. Binds as
   * `picovdb_cage_points`, a `texture_3d<f32>`. In a bind group layout, its sample type is
   * `unfilterable-float`. A compute shader can write it as a `texture_storage_3d<rgba32float, write>`.
   */
  readonly points: GPUTexture;
  /** Binds as `picovdb_cage`, a uniform buffer with `origin` and `spacing`. */
  readonly uniforms: GPUBuffer;
  private readonly leaves: GPUBuffer;
  private readonly indices: GPUBuffer;
  /** Which leaves in the vertex buffer belong to each level, from the full resolution on. */
  private readonly levels: { start: number; count: number }[] = [];

  /**
   * Makes a cage around the first grid of a file and its coarser levels, with all points at rest.
   * The file has to be loaded in full, so a `PicoVDBStream` can't have a cage. The grid has to be a
   * solid, not fog. Throws if it has no surface.
   *
   * `spacing` is a whole number of voxels. With a smaller one the model can bend more sharply, but
   * there are more points to move.
   */
  constructor(device: GPUDevice, file: PicoVDBFile, spacing = 16) {
    this.device = device;
    this.spacing = spacing;
    const regions = regionsOf(file);
    const leaves: number[] = [];
    const min: Vec3 = [Infinity, Infinity, Infinity];
    const max: Vec3 = [-Infinity, -Infinity, -Infinity];
    let start = 0;
    let grid = 0;
    for (let level = 0; file.grids[grid] && 8 << level <= WIDEST_LEAF; level++) {
      for (const region of regions) {
        if (region.grid !== grid) continue;
        sidesOf(file.leaves, region).forEach((sides, i) => {
          if (sides === 0) return;
          const leaf = region.leafStart + i;
          const slot = file.leaves[leaf * LEAF_U32 + 3];
          const first = [slot >> 8, (slot >> 4) & 15, slot & 15].map((v, axis) => region.origin[axis] + v * 8);
          leaves.push(...first, level, leaf);
          first.forEach((v, axis) => {
            min[axis] = Math.min(min[axis], v << level);
            max[axis] = Math.max(max[axis], (v + 8) << level);
          });
        });
      }
      const end = leaves.length / 5;
      this.levels.push({ start, count: end - start });
      start = end;
      grid = file.grids[grid].coarser;
    }
    if (start === 0) throw new Error('the model has no surface');
    // One more point on each side, as picovdbCageNormal also reads points around the leaves.
    this.origin = min.map((v) => v - spacing) as Vec3;
    this.size = min.map((v, axis) => Math.ceil((max[axis] - v) / spacing) + 3) as Vec3;
    const upload = (label: string, data: Int32Array<ArrayBuffer> | Uint16Array<ArrayBuffer>, usage: number) => {
      const buffer = device.createBuffer({ label, size: data.byteLength, usage: usage | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(buffer, 0, data);
      return buffer;
    };
    this.uniforms = upload('picovdb cage', new Int32Array([...this.origin, spacing]), GPUBufferUsage.UNIFORM);
    this.leaves = upload('picovdb cage leaves', new Int32Array(leaves), GPUBufferUsage.VERTEX);
    this.indices = upload('picovdb cage indices', new Uint16Array(INDICES), GPUBufferUsage.INDEX);
    this.points = device.createTexture({ label: 'picovdb cage points', format: 'rgba32float', dimension: '3d', size: this.size, usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST });
    this.move((...rest) => rest);
  }

  /**
   * Moves the points. `positionOf` gets the position of each point at rest, in voxels, and returns
   * the new one. The result can be in voxels or in the units of your scene. The camera has to use
   * the same units. Commands that you submit after this call draw the model with the new points.
   */
  move(positionOf: (x: number, y: number, z: number) => Vec3): void {
    const [width, height, depth] = this.size;
    const data = new Float32Array(width * height * depth * 4);
    for (let i = 0; i < data.length / 4; i++) {
      const point = [i % width, Math.floor(i / width) % height, Math.floor(i / (width * height))];
      const [x, y, z] = point.map((v, axis) => this.origin[axis] + v * this.spacing);
      data.set(positionOf(x, y, z), i * 4);
    }
    this.device.queue.writeTexture({ texture: this.points }, data, { bytesPerRow: width * 16, rowsPerImage: height }, this.size);
  }

  /**
   * Draws the leaves that have a surface. Set a pipeline with `vertexBuffers`, and its bind groups,
   * first. This sets vertex buffer 0 and the index buffer.
   *
   * `pixelWidth` picks the level of detail. It is how many voxels of the full resolution a pixel
   * covers where the model is nearest to the camera. The coarsest level whose voxels fit in the
   * pixel is drawn, but at most level 2. Pass 1 for the full resolution.
   */
  draw(pass: GPURenderPassEncoder, pixelWidth: number): void {
    const level = Math.min(Math.max(Math.floor(Math.log2(pixelWidth)), 0), this.levels.length - 1);
    const { start, count } = this.levels[level];
    pass.setVertexBuffer(0, this.leaves);
    pass.setIndexBuffer(this.indices, 'uint16');
    pass.drawIndexed(INDICES.length, count, 0, 0, start);
  }

  /** Frees the buffers and the texture. */
  destroy(): void {
    for (const resource of [this.uniforms, this.leaves, this.indices, this.points]) resource.destroy();
  }
}
