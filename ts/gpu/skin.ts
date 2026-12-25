// Moves a cage with bones, as a skin in glTF moves a mesh. See cage.ts for cages.
//
//   const skin = new PicoVDBSkin(cage, { positions, joints, weights });
//   skin.move(encoder, matrices); // in each frame, before the pass that draws the cage

import skinWgsl from '../../wgsl/skin.wgsl' with { type: 'text' };
import type { PicoVDBCage } from './cage.ts';
import { createStorage, uploadBuffer } from './device.ts';
import { Kernels, type Bindings } from './kernels.ts';

/**
 * The vertices of a mesh with the shape of the model at rest, as glTF has them. The mesh is never
 * drawn. It only tells which bones each part of the model follows, so a few thousand vertices are
 * enough.
 */
export interface SkinVertices {
  /** The x, y, and z of each vertex at rest, in voxels of the model. glTF: `POSITION`. */
  positions: ArrayLike<number>;
  /** Four indices of bones for each vertex, from 0 to 255. glTF: `JOINTS_0`. */
  joints: ArrayLike<number>;
  /** How much the vertex follows each of the four, from 0 to 1. Unused ones are 0. glTF: `WEIGHTS_0`. */
  weights: ArrayLike<number>;
}

/** Points in a workgroup of the kernels. */
const GROUP = 64;
/** The most pairs of a point and a vertex in one submission. More could hold up the page on a slow GPU. */
const MOST_PAIRS = 1 << 26;

/** Moves the points of a `PicoVDBCage` with bones. */
export class PicoVDBSkin {
  private readonly cage: PicoVDBCage;
  private readonly kernels: Kernels;
  /** The bones that each point follows, and how much. */
  private readonly follows: GPUBuffer;
  private bones: GPUBuffer | null = null;

  /** Ties each point of the cage to the bones of the vertices near it. The nearest ones count most. */
  constructor(cage: PicoVDBCage, { positions, joints, weights }: SkinVertices) {
    this.cage = cage;
    const { device, origin, spacing, size } = cage;
    this.kernels = new Kernels(device, 'picovdb skin', skinWgsl);
    const count = positions.length / 3;
    const floats = new Float32Array(count * 8);
    const words = new Uint32Array(floats.buffer);
    for (let i = 0; i < count; i++) {
      for (let axis = 0; axis < 3; axis++) floats[i * 8 + axis] = positions[i * 3 + axis];
      for (let k = 0; k < 4; k++) {
        words[i * 8 + 3] |= joints[i * 4 + k] << (k * 8);
        floats[i * 8 + 4 + k] = weights[i * 4 + k];
      }
    }
    const vertices = uploadBuffer(device, floats, 'picovdb skin vertices');
    this.follows = createStorage(device, size[0] * size[1] * size[2] * 32, 'picovdb skin');
    const uniforms = device.createBuffer({ label: 'picovdb skin uniforms', size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(uniforms, 0, new Int32Array([...origin, spacing, ...size]));
    const most = Math.ceil(MOST_PAIRS / (count * GROUP));
    for (let start = 0; start < this.groups; start += most) {
      device.queue.writeBuffer(uniforms, 28, Uint32Array.of(start * GROUP));
      const encoder = device.createCommandEncoder({ label: 'picovdb skin' });
      this.run(encoder, 'bind', Math.min(most, this.groups - start), { 0: uniforms, 1: vertices, 2: this.follows });
      device.queue.submit([encoder.finish()]);
    }
    vertices.destroy();
    uniforms.destroy();
  }

  /**
   * Moves the points of the cage. This adds a compute pass to the encoder, so call it before you
   * begin the render pass. Call it once for each submission, always with the same number of bones.
   *
   * `matrices` has 16 numbers for each bone: a 4 × 4 matrix, column by column. It takes a position at
   * rest, in voxels, to where the bone puts it. In glTF, that is the global transform of the joint
   * times its inverse bind matrix. three.js has these in `skeleton.boneMatrices`. If they are for a
   * mesh in meters, make each one go from voxels to meters first. The points are then in meters too.
   */
  move(encoder: GPUCommandEncoder, matrices: Float32Array<ArrayBuffer>): void {
    const { device, points } = this.cage;
    this.bones ??= createStorage(device, matrices.byteLength, 'picovdb skin bones');
    device.queue.writeBuffer(this.bones, 0, matrices);
    this.run(encoder, 'skin', this.groups, { 2: this.follows, 3: this.bones, 4: points.createView() });
  }

  /** Frees the buffers. The cage stays, with its points where they are. */
  destroy(): void {
    this.follows.destroy();
    this.bones?.destroy();
  }

  private get groups(): number {
    const [width, height, depth] = this.cage.size;
    return Math.ceil((width * height * depth) / GROUP);
  }

  private run(encoder: GPUCommandEncoder, name: 'bind' | 'skin', groups: number, bindings: Bindings): void {
    const pass = encoder.beginComputePass({ label: `picovdb skin ${name}` });
    this.kernels.dispatch(pass, name, groups, bindings);
    pass.end();
  }
}
