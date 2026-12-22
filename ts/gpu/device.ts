// WebGPU device and buffer helpers.

/** Whether a GPU adapter is available. */
export async function hasWebGPU(): Promise<boolean> {
  const gpu = (globalThis as { navigator?: Navigator }).navigator?.gpu;
  if (!gpu) return false;
  return (await gpu.requestAdapter()) !== null;
}

/** What the grid kernels need above the WebGPU defaults: csg_mark binds ten storage buffers. */
const REQUIRED_LIMITS = {
  maxStorageBuffersPerShaderStage: 10,
  maxComputeWorkgroupSizeX: 256,
  maxComputeInvocationsPerWorkgroup: 256,
} as const;

/**
 * Limits to request for a device that runs the grid kernels, raised to what
 * the adapter supports. Besides REQUIRED_LIMITS, larger bindings allow
 * larger grids.
 */
export function gridLimits(adapter: GPUAdapter): Record<string, number> {
  const l = adapter.limits;
  return {
    maxStorageBufferBindingSize: l.maxStorageBufferBindingSize,
    maxBufferSize: l.maxBufferSize,
    maxStorageBuffersPerShaderStage: l.maxStorageBuffersPerShaderStage,
    maxComputeWorkgroupSizeX: l.maxComputeWorkgroupSizeX,
    maxComputeInvocationsPerWorkgroup: l.maxComputeInvocationsPerWorkgroup,
    maxComputeWorkgroupStorageSize: l.maxComputeWorkgroupStorageSize,
    maxComputeWorkgroupsPerDimension: l.maxComputeWorkgroupsPerDimension,
  };
}

/** Throws when the device cannot run the grid kernels. Without the limits every pipeline is silently invalid. */
export function checkGridLimits(device: GPUDevice): void {
  for (const [name, needed] of Object.entries(REQUIRED_LIMITS)) {
    const limit = device.limits[name as keyof typeof REQUIRED_LIMITS];
    if (limit < needed) {
      throw new Error(`the device has ${name} ${limit}, the grid kernels need ${needed}. Request the device with requiredLimits: gridLimits(adapter)`);
    }
  }
}

export async function requestDevice(): Promise<GPUDevice> {
  const gpu = (globalThis as { navigator?: Navigator }).navigator?.gpu;
  if (!gpu) throw new Error('WebGPU unavailable');
  const adapter = await gpu.requestAdapter();
  if (!adapter) throw new Error('WebGPU adapter unavailable');
  return adapter.requestDevice({ requiredLimits: gridLimits(adapter) });
}

/** A storage buffer of at least one word. Throws when it is too large to bind. */
export function createStorage(device: GPUDevice, bytes: number, label: string): GPUBuffer {
  const limit = device.limits.maxStorageBufferBindingSize;
  if (bytes > limit) throw new Error(`${label} needs ${bytes} bytes, over the ${limit} byte storage binding limit`);
  return device.createBuffer({
    label,
    size: Math.max(bytes, 4),
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
  });
}

export function createU32Buffer(device: GPUDevice, data: Uint32Array<ArrayBuffer>, label = 'upload'): GPUBuffer {
  const buffer = createStorage(device, data.byteLength, label);
  device.queue.writeBuffer(buffer, 0, data);
  return buffer;
}

/**
 * Buffers that live for one operation. Declare it with `using`, so they
 * are freed on every way out. Work already submitted still completes.
 */
export class Scratch {
  readonly device: GPUDevice;
  private readonly buffers: GPUBuffer[] = [];

  constructor(device: GPUDevice) {
    this.device = device;
  }

  storage(bytes: number, label: string): GPUBuffer {
    return this.own(createStorage(this.device, bytes, label));
  }

  uniform(bytes: number): GPUBuffer {
    return this.own(this.device.createBuffer({ size: bytes, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }));
  }

  /** Frees buffer with the rest. */
  own(buffer: GPUBuffer): GPUBuffer {
    this.buffers.push(buffer);
    return buffer;
  }

  [Symbol.dispose](): void {
    for (const buffer of this.buffers) buffer.destroy();
  }
}

export const DISPATCH_STRIDE = 65535;

/**
 * Linearized 2D dispatch. The WGSL side derives the workgroup index from
 * the stride, so when groups spill into y the x count must equal the
 * stride.
 */
export function dispatch2D(pass: GPUComputePassEncoder, groups: number): void {
  if (groups <= DISPATCH_STRIDE) {
    pass.dispatchWorkgroups(groups, 1);
  } else {
    pass.dispatchWorkgroups(DISPATCH_STRIDE, Math.ceil(groups / DISPATCH_STRIDE));
  }
}

/** Reads one u32 per request in a single copy and map. */
export async function readBackTotals(
  device: GPUDevice,
  reads: Array<{ buffer: GPUBuffer; index: number }>
): Promise<number[]> {
  const staging = device.createBuffer({
    size: reads.length * 4,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });
  const encoder = device.createCommandEncoder();
  reads.forEach((r, i) => encoder.copyBufferToBuffer(r.buffer, r.index * 4, staging, i * 4, 4));
  device.queue.submit([encoder.finish()]);
  await staging.mapAsync(GPUMapMode.READ);
  const out = [...new Uint32Array(staging.getMappedRange().slice(0))];
  staging.destroy();
  return out;
}

export async function readBackU32(device: GPUDevice, src: GPUBuffer, count: number): Promise<Uint32Array<ArrayBuffer>> {
  const staging = device.createBuffer({
    size: count * 4,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });
  const encoder = device.createCommandEncoder();
  encoder.copyBufferToBuffer(src, 0, staging, 0, count * 4);
  device.queue.submit([encoder.finish()]);
  await staging.mapAsync(GPUMapMode.READ);
  const out = new Uint32Array(staging.getMappedRange().slice(0));
  staging.destroy();
  return out;
}
