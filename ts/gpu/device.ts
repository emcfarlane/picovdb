// WebGPU buffers.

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

/** The same with these bytes in it. */
export function uploadBuffer(device: GPUDevice, data: Uint8Array<ArrayBuffer> | Uint32Array<ArrayBuffer> | Float32Array<ArrayBuffer>, label = 'upload'): GPUBuffer {
  const buffer = createStorage(device, data.byteLength, label);
  device.queue.writeBuffer(buffer, 0, data);
  return buffer;
}
