// Running compute kernels: a shader module's entry points by name, and the
// WGSL every kernel shares.

import { DISPATCH_STRIDE, dispatch2D } from './device.ts';

const WG_SIZE = 256;

/** Thread indexing, leaf key packing, and voxel order. Prefix of the kernel modules. */
export const indexWgsl = /* wgsl */ `
const DISPATCH_STRIDE: u32 = ${DISPATCH_STRIDE}u;

fn globalIndex(wid: vec3<u32>, lid: vec3<u32>) -> u32 {
    return (((wid.y * DISPATCH_STRIDE) + wid.x) * ${WG_SIZE}u) + lid.x;
}

fn unpack(key: u32) -> vec3<i32> {
    return vec3<i32>(i32(key >> 20u), i32((key >> 10u) & 0x3ffu), i32(key & 0x3ffu));
}

fn pack(c: vec3<i32>) -> u32 {
    return (u32(c.x) << 20u) | (u32(c.y) << 10u) | u32(c.z);
}

fn voxelOffset(ijk: vec3<i32>) -> u32 {
    return (u32(ijk.x & 7) << 6u) | (u32(ijk.y & 7) << 3u) | u32(ijk.z & 7);
}

fn voxelLocal(n: u32) -> vec3<i32> {
    return vec3<i32>(i32(n >> 6u), i32((n >> 3u) & 7u), i32(n & 7u));
}
`;

/** Buffers by binding number. An entry point takes exactly the bindings it uses. */
export type Bindings = Record<number, GPUBuffer>;

export class Kernels {
  readonly device: GPUDevice;
  private readonly pipelines = new Map<string, GPUComputePipeline>();

  constructor(device: GPUDevice, label: string, module: string | GPUShaderModule, entryPoints: readonly string[]) {
    this.device = device;
    const shader = typeof module === 'string' ? device.createShaderModule({ label, code: module }) : module;
    for (const entryPoint of entryPoints) {
      this.pipelines.set(entryPoint, device.createComputePipeline({ label: `${label} ${entryPoint}`, layout: 'auto', compute: { module: shader, entryPoint } }));
    }
  }

  /** Compiles code from the caller, and throws its WGSL errors. */
  static async compile(device: GPUDevice, label: string, code: string, entryPoints: readonly string[]): Promise<Kernels> {
    device.pushErrorScope('validation');
    const module = device.createShaderModule({ label, code });
    const [info] = await Promise.all([module.getCompilationInfo(), device.popErrorScope()]);
    const errors = info.messages.filter((m) => m.type === 'error');
    if (errors.length > 0) {
      throw new Error(`${label} does not compile:\n` + errors.map((m) => `  line ${m.lineNum}: ${m.message}`).join('\n'));
    }
    return new Kernels(device, label, module, entryPoints);
  }

  /** Dispatches one thread per item. */
  run(pass: GPUComputePassEncoder, name: string, threads: number, bindings: Bindings): void {
    this.dispatch(pass, name, Math.ceil(threads / WG_SIZE), bindings);
  }

  /** Dispatches whole workgroups. */
  dispatch(pass: GPUComputePassEncoder, name: string, groups: number, bindings: Bindings): void {
    if (groups === 0) return;
    const pipeline = this.pipelines.get(name)!;
    pass.setPipeline(pipeline);
    pass.setBindGroup(
      0,
      this.device.createBindGroup({
        label: name,
        layout: pipeline.getBindGroupLayout(0),
        entries: Object.entries(bindings).map(([binding, buffer]) => ({ binding: Number(binding), resource: { buffer } })),
      })
    );
    dispatch2D(pass, groups);
  }
}

/** Records one compute pass and submits it. */
export function submitPass(device: GPUDevice, record: (pass: GPUComputePassEncoder) => void): void {
  const encoder = device.createCommandEncoder();
  const pass = encoder.beginComputePass();
  record(pass);
  pass.end();
  device.queue.submit([encoder.finish()]);
}

/** Copies whole buffers' first bytes: [source, destination, destination offset, size]. */
export function submitCopies(device: GPUDevice, copies: Array<[GPUBuffer, GPUBuffer, number, number]>): void {
  const encoder = device.createCommandEncoder();
  for (const [src, dst, offset, size] of copies) {
    if (size > 0) encoder.copyBufferToBuffer(src, 0, dst, offset, size);
  }
  device.queue.submit([encoder.finish()]);
}
