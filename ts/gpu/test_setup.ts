// Bun has no WebGPU: give tests Dawn's navigator.gpu from the `webgpu`
// package. Without it (or without an adapter) the GPU tests skip.
try {
  const { create, globals } = await import('webgpu');
  Object.assign(globalThis, globals);
  Object.defineProperty(navigator, 'gpu', { value: create([]), configurable: true });
} catch (e) {
  console.warn(`WebGPU unavailable: ${e}`);
}
