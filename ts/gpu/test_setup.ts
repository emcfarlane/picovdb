// Bun has no WebGPU: give tests Dawn's navigator.gpu from the `webgpu`
// package. Without it (or without an adapter) the GPU tests skip.
import { afterEach } from 'bun:test';

const devices: GPUDevice[] = [];

try {
  const { create, globals } = await import('webgpu');
  Object.assign(globalThis, globals);
  Object.defineProperty(navigator, 'gpu', { value: create([]), configurable: true });

  // Every device gets an error scope, which afterEach checks.
  const { requestDevice } = GPUAdapter.prototype;
  GPUAdapter.prototype.requestDevice = async function (descriptor) {
    const device = await requestDevice.call(this, descriptor);
    device.pushErrorScope('validation');
    devices.push(device);
    return device;
  };
} catch (e) {
  console.warn(`WebGPU unavailable: ${e}`);
}

// A WebGPU validation error does not throw. It silently drops the whole
// command buffer, so a test can pass on stale data. Fail the test instead.
afterEach(async () => {
  for (const device of devices.splice(0)) {
    const error = await device.popErrorScope();
    device.destroy();
    if (error) throw new Error(`WebGPU validation error: ${error.message}`);
  }
});
