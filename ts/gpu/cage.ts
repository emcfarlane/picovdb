// Draws a model that bends, such as a figure that walks.
//
// A cage is a grid of points around the model. Move them, and the model follows. The file and its
// bricks stay as they are, so the model keeps every voxel, its paint, and the data of your own.
//
//   const cage = new PicoVDBCage(device, file);
//   // Bind cage.box and cage.points for the functions of picovdbCageWgsl.
//   cage.move((x, y, z) => [x + Math.sin(y / 50) * 10, y, z]); // bend it
//   cage.draw(pass, 1); // in a render pass, with a pipeline of your own
//
// PicoVDBSkin moves the points with bones.

import { LEAF_U32, type PicoVDBFile } from '../picovdb.ts';
import type { Vec3 } from '../edit.ts';
import { regionsOf, sidesOf } from './textures.ts';

/** Vertices of the 6 pieces of a leaf, and the indices of their triangles: each has 4 corners and 4 sides. */
const PIECES = 6;
const SIDES = [0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3];
const INDICES = Array.from({ length: PIECES }, (_, piece) => SIDES.map((corner) => piece * 4 + corner)).flat();

/** Only the corners of a leaf move, so one of a coarse level would be too stiff. No level is drawn whose leaves are wider than this, in voxels of the full resolution. */
const WIDEST_LEAF = 32;

/** Bytes of a leaf in the vertex buffer. */
const LEAF_BYTES = 20;

export class PicoVDBCage {
  /**
   * For the pipeline that draws the leaves. Pass the two attributes to picovdbCageVertex. The
   * pipeline has to cull the front of triangles: a piece is drawn by the sides where rays leave it,
   * so that it also shows with the camera inside.
   */
  static readonly vertexBuffers: GPUVertexBufferLayout[] = [{
    arrayStride: LEAF_BYTES,
    stepMode: 'instance',
    attributes: [
      { shaderLocation: 0, offset: 0, format: 'sint32x4' },
      { shaderLocation: 1, offset: 16, format: 'uint32' },
    ],
  }];

  readonly device: GPUDevice;
  /** The place of the first point at rest, how many there are along each axis, and the voxels from one to the next. */
  readonly first: Vec3;
  readonly size: Vec3;
  readonly step: number;
  /** Where the points are now. Binds as `picovdb_cage_points`. A kernel of your own can write them too. */
  readonly points: GPUTexture;
  /** Binds as `picovdb_cage`, a uniform. */
  readonly box: GPUBuffer;
  private readonly leaves: GPUBuffer;
  private readonly indices: GPUBuffer;
  /** The leaves of each level in the vertex buffer. */
  private readonly levels: { start: number; count: number }[] = [];

  /**
   * Makes a cage around the first grid of a file and its coarser levels, with the points at rest.
   * It has a point every `step` voxels. Only the leaves with a surface are drawn, so the file has
   * to be loaded as a whole.
   */
  constructor(device: GPUDevice, file: PicoVDBFile, step = 16) {
    this.device = device;
    this.step = step;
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
    // One more point on each side, as normals look half a step further.
    this.first = min.map((v) => v - step) as Vec3;
    this.size = min.map((v, axis) => Math.ceil((max[axis] - v) / step) + 3) as Vec3;
    const upload = (label: string, data: Int32Array<ArrayBuffer> | Uint16Array<ArrayBuffer>, usage: number) => {
      const buffer = device.createBuffer({ label, size: data.byteLength, usage: usage | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(buffer, 0, data);
      return buffer;
    };
    this.box = upload('picovdb cage', new Int32Array([...this.first, step]), GPUBufferUsage.UNIFORM);
    this.leaves = upload('picovdb cage leaves', new Int32Array(leaves), GPUBufferUsage.VERTEX);
    this.indices = upload('picovdb cage indices', new Uint16Array(INDICES), GPUBufferUsage.INDEX);
    this.points = device.createTexture({ label: 'picovdb cage points', format: 'rgba32float', dimension: '3d', size: this.size, usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST });
    this.move((...place) => place);
  }

  /** Moves each point to where `place` puts it. It gets the place at rest, in voxels. */
  move(place: (x: number, y: number, z: number) => Vec3): void {
    const [width, height, depth] = this.size;
    const data = new Float32Array(width * height * depth * 4);
    for (let i = 0; i < data.length / 4; i++) {
      const point = [i % width, Math.floor(i / width) % height, Math.floor(i / (width * height))];
      const [x, y, z] = point.map((v, axis) => this.first[axis] + v * this.step);
      data.set(place(x, y, z), i * 4);
    }
    this.device.queue.writeTexture({ texture: this.points }, data, { bytesPerRow: width * 16, rowsPerImage: height }, this.size);
  }

  /**
   * Draws the leaves. Set a pipeline with `vertexBuffers` and its bind groups first. `pixel` is how
   * many voxels wide a pixel is where the model is nearest, and picks the level: the coarsest whose
   * voxels fit in it.
   */
  draw(pass: GPURenderPassEncoder, pixel: number): void {
    const level = Math.min(Math.max(Math.floor(Math.log2(pixel)), 0), this.levels.length - 1);
    const { start, count } = this.levels[level];
    pass.setVertexBuffer(0, this.leaves);
    pass.setIndexBuffer(this.indices, 'uint16');
    pass.drawIndexed(INDICES.length, count, 0, 0, start);
  }

  /** Frees the buffers and the texture. */
  destroy(): void {
    for (const resource of [this.box, this.leaves, this.indices, this.points]) resource.destroy();
  }
}
