// Moves a cage with bones, as a skin in glTF moves a mesh.
//
//   const skin = new PicoVDBSkin(cage, { positions, joints, weights });
//   skin.move(encoder, matrices); // for each frame, before it draws the cage

import skinWgsl from '../../wgsl/skin.wgsl' with { type: 'text' };
import type { PicoVDBCage } from './cage.ts';
import { createStorage, uploadBuffer } from './device.ts';
import { Kernels, type Bindings } from './kernels.ts';

/** The vertices of a mesh with the shape of the model at rest. A few thousand are enough, as only their weights count. */
export interface SkinVertices {
  /** Three numbers for each vertex, in voxels. */
  positions: ArrayLike<number>;
  /** Four bones for each vertex, and how much it follows each. The numbers of bones are below 256. */
  joints: ArrayLike<number>;
  weights: ArrayLike<number>;
}

/** Points in a workgroup of the kernels. */
const GROUP = 64;
/** The most pairs of a point and a vertex in one submission. More could hold up the page on a slow GPU. */
const MOST_PAIRS = 1 << 26;

export class PicoVDBSkin {
  private readonly cage: PicoVDBCage;
  private readonly kernels: Kernels;
  private readonly grid: GPUBuffer;
  private readonly follows: GPUBuffer;
  private bones: GPUBuffer | null = null;

  /** Ties each point of the cage to the bones that the vertices around it follow. */
  constructor(cage: PicoVDBCage, { positions, joints, weights }: SkinVertices) {
    this.cage = cage;
    const { device, first, step, size } = cage;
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
    this.follows = createStorage(device, size[0] * size[1] * size[2] * 12, 'picovdb skin');
    this.grid = device.createBuffer({ label: 'picovdb skin grid', size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(this.grid, 0, new Int32Array([...first, step, ...size]));
    const most = Math.ceil(MOST_PAIRS / (count * GROUP));
    for (let start = 0; start < this.groups; start += most) {
      device.queue.writeBuffer(this.grid, 28, Uint32Array.of(start));
      const encoder = device.createCommandEncoder({ label: 'picovdb skin' });
      this.run(encoder, 'bind', Math.min(most, this.groups - start), { 0: this.grid, 1: vertices, 2: this.follows });
      device.queue.submit([encoder.finish()]);
    }
    device.queue.writeBuffer(this.grid, 28, Uint32Array.of(0));
    vertices.destroy();
  }

  /**
   * Moves the points of the cage. `bones` has a matrix for each bone, with 16 numbers column by
   * column, that takes a place at rest to where the bone puts it. In glTF, that is the matrix of the
   * joint times its inverse bind matrix. three.js has them in `skeleton.boneMatrices`.
   */
  move(encoder: GPUCommandEncoder, bones: Float32Array<ArrayBuffer>): void {
    const { device, points } = this.cage;
    this.bones ??= createStorage(device, bones.byteLength, 'picovdb skin bones');
    device.queue.writeBuffer(this.bones, 0, bones);
    this.run(encoder, 'skin', this.groups, { 0: this.grid, 3: this.follows, 4: this.bones, 5: points.createView() });
  }

  /** Frees the buffers. The cage stays. */
  destroy(): void {
    for (const buffer of [this.grid, this.follows, this.bones]) buffer?.destroy();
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
