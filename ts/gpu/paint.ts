// Host side of wgsl/paint.wgsl: paints the surface voxels of op layer
// grids. A paint is a WGSL function of a surface point, from the built-in
// library or the caller's.

import colorWgsl from '../../wgsl/color.wgsl' with { type: 'text' };
import paintWgsl from '../../wgsl/paint.wgsl' with { type: 'text' };
import { Scratch } from './device.ts';
import { Kernels } from './kernels.ts';
import { colorsWgsl, copyOpGrid, paintOpGrid, preludeWgsl, type OpGrid } from './opgrid.ts';
import { Sorter } from './radix_sort.ts';
import { checkFunctionName, packArgs } from './stamp.ts';

/**
 * A paint: a WGSL function by name. The function has the form
 * `fn name(p: vec3f, n: vec3f) -> vec4f`. p is a point on the surface in
 * absolute voxels, and n the normal there. The result is a linear color,
 * and in alpha how much of the voxel it covers: 0 leaves the color below.
 * Its arguments arrive in the uniform `args`, an `array<vec4f, 8>`, and its
 * image in `image`, a `texture_2d<f32>` to sample with `image_sampler`,
 * which repeats.
 */
export interface Paint {
  fn: string;
  /** Up to 32 numbers, four per slot: args[0..3] is args[0] in WGSL, and so on. */
  args?: number[];
  /** A filterable texture. An sRGB format gives the linear colors that paints work in. */
  image?: GPUTexture;
}

/** The built-in paints, and what other paints can use. */
const paintsWgsl = /* wgsl */ `
@group(0) @binding(1) var<uniform> args: array<vec4<f32>, 8>; // the paint's arguments
@group(0) @binding(2) var image: texture_2d<f32>;
@group(0) @binding(3) var image_sampler: sampler;

// The image projected along x, y, and z, blended by how much the surface
// faces each. A copy of the image is \`size\` voxels wide. Its top is up (+y)
// on the sides, and to the back (-z) on faces up and down.
fn picovdbTriplanar(p: vec3<f32>, n: vec3<f32>, size: f32) -> vec4<f32> {
    let dims = vec2<f32>(textureDimensions(image));
    let level = log2(max(dims.x / size, 1.0)); // one texel per voxel
    let scale = vec2<f32>(1.0, dims.x / dims.y) / size;
    // Seen from outside, right is the same way round on every side.
    let side = select(vec3<f32>(-1.0), vec3<f32>(1.0), n >= vec3<f32>(0.0));
    let x = textureSampleLevel(image, image_sampler, vec2<f32>(-side.x * p.z, -p.y) * scale, level);
    let y = textureSampleLevel(image, image_sampler, vec2<f32>(side.y * p.x, p.z) * scale, level);
    let z = textureSampleLevel(image, image_sampler, vec2<f32>(side.z * p.x, -p.y) * scale, level);
    var weight = n * n * n * n;
    weight = weight / (weight.x + weight.y + weight.z);
    let alpha = weight * vec3<f32>(x.a, y.a, z.a);
    let total = alpha.x + alpha.y + alpha.z;
    if (total <= 0.0) {
        return vec4<f32>(0.0);
    }
    return vec4<f32>(((x.rgb * alpha.x) + (y.rgb * alpha.y) + (z.rgb * alpha.z)) / total, total);
}

fn picovdb_color(p: vec3<f32>, n: vec3<f32>) -> vec4<f32> {
    return vec4<f32>(picovdbLinearFromSrgb(args[0].rgb), args[0].a);
}

fn picovdb_triplanar(p: vec3<f32>, n: vec3<f32>) -> vec4<f32> {
    return picovdbTriplanar(p, n, args[0].x);
}
`;

/** One color: red, green, and blue from 0 to 1 as sRGB, as in CSS. alpha is how much of it covers what is below. */
export function color(rgb: [number, number, number], alpha = 1): Paint {
  return { fn: 'picovdb_color', args: [...rgb, alpha] };
}

/**
 * An image projected onto the surface along each axis, so it needs no
 * texture coordinates. It repeats every size voxels. An image with more
 * texels than voxels needs mip levels, or it aliases.
 */
export function triplanar(image: GPUTexture, size: number): Paint {
  if (!(size > 0 && Number.isFinite(size))) throw new Error(`an image ${size} voxels wide`);
  return { fn: 'picovdb_triplanar', args: [size], image };
}

export class Painter {
  readonly device: GPUDevice;
  readonly sorter: Sorter;
  /** The paint library: the built-ins plus the caller's functions. */
  readonly paints: string;
  private readonly kernels = new Map<string, Promise<Kernels>>();
  private readonly sampler: GPUSampler;
  /** What paints without an image get. */
  private readonly white: GPUTexture;

  constructor(device: GPUDevice, sorter: Sorter = new Sorter(device), paints = '') {
    this.device = device;
    this.sorter = sorter;
    this.paints = paintsWgsl + paints;
    this.sampler = device.createSampler({ addressModeU: 'repeat', addressModeV: 'repeat', magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear' });
    this.white = device.createTexture({ label: 'no image', size: [1, 1], format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    device.queue.writeTexture({ texture: this.white }, new Uint8Array([255, 255, 255, 255]), {}, [1, 1]);
  }

  /** The kernels for one paint function, compiled on first use. */
  private kernelsFor(fn: string): Promise<Kernels> {
    let kernels = this.kernels.get(fn);
    if (!kernels) {
      checkFunctionName('paint', fn);
      const code = preludeWgsl + colorWgsl + this.paints + `fn paintAt(p: vec3<f32>, n: vec3<f32>) -> vec4<f32> { return ${fn}(p, n); }\n` + paintWgsl + colorsWgsl;
      kernels = Kernels.compile(this.device, `paint ${fn}`, code);
      this.kernels.set(fn, kernels);
    }
    return kernels;
  }

  /** The grid with paint over its surface voxels. The caller owns the result. */
  async paint(grid: OpGrid, paint: Paint, halfWidth: number): Promise<OpGrid> {
    const kernels = await this.kernelsFor(paint.fn);
    using scratch = new Scratch(this.device);
    const params = scratch.uniform(16);
    this.device.queue.writeBuffer(params, 0, new Float32Array([...grid.leafMin.map((v) => v * 8), halfWidth]));
    const args = packArgs(scratch, `paint ${paint.fn}`, paint.args);
    const bindings = { 0: params, 1: args, 2: (paint.image ?? this.white).createView(), 3: this.sampler };
    return await paintOpGrid(kernels, this.sorter.scanner, copyOpGrid(this.device, grid), bindings);
  }
}
