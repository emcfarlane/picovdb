import { vec3, mat4 } from 'wgpu-matrix';
import DisplayShader from "./blit.wgsl" with { type: "text" };
import ComputeShader from "./compute.wgsl" with { type: "text" };
import { picovdbBricksWgsl, picovdbWgsl } from "../ts/shaders.ts";
import { ARRAYS, Editor, box, capsule, color, cylinder, shape, sphere, triplanar, type Model } from '../ts/edit.ts';
import { Grid } from '../ts/gen/gpu.ts';
import { PicoVDBBricks } from '../ts/gpu/bricks.ts';
import { FillKernels } from '../ts/gpu/fill.ts';
import { Reader } from '../ts/laze.ts';
import { PicoVDBStream, frustumPlanes } from '../ts/stream.ts';
import { initWasm } from '../ts/wasm.ts';
import wasmURL from '../zig-out/wasm/picovdb.wasm' with { type: 'file' };
import { createOrbitCamera } from './lib/camera.ts';
import { createInputHandler } from "./lib/input.ts";
import { initGUI } from './lib/gui.ts';
import type { ModelConfig } from './lib/gui.ts';

const MODEL_BASE = './models/';
const models: ModelConfig[] = [
  { name: 'Bunny', url: `${MODEL_BASE}bunny.pvdb`, translation: [-40, 240, 0], scale: 120 },
  { name: 'Bunny u8', url: `${MODEL_BASE}bunny.u8.pvdb`, translation: [-40, 240, 0], scale: 120 },
  { name: 'Dragon u8', url: `${MODEL_BASE}dragon.u8.pvdb`, translation: [0, 80, 0], scale: 240 },
  { name: 'Smoke', url: `${MODEL_BASE}smoke.pvdb`, translation: [56, 120, 56], scale: 60, extinction: 40 },
  { name: 'Cloud', url: `${MODEL_BASE}bunny_cloud.pvdb`, translation: [-12, 200, 10], scale: 150, extinction: 40 },
  { name: 'Sphere', url: `${MODEL_BASE}sphere.pvdb`, translation: [0, 0, 0], scale: 30 },
  //{ name: 'Skeleton', url: `${MODEL_BASE}skeleton.pvdb`, translation: [0, 240, 0], scale: 120 },
];

const params = new URLSearchParams(globalThis.location.search);
const initialModel = models.find(m => m.url.endsWith('/' + params.get('model'))) ?? models[0];
/** GPU memory for the parts of a model that are in view: ?budget=<MB>. */
const budget = Number(params.get('budget') ?? 256) * (1 << 20);

const { controls, modelController, pauseController, highDPIController, rotationController } = initGUI(models, initialModel.name);
import { createSkyState } from "./lib/hw_skymodel.ts";
import { computeSkyIrradianceSH } from "./lib/sky_irradiance.ts";
import { TimestampQueryManager } from './lib/TimestampQueryManager.ts';
import { Stats } from './lib/Stats.ts';

const canvas = document.getElementById("canvas") as HTMLCanvasElement;
const infoTextElement = document.getElementById("info-text")!;

if (!canvas) {
  throw new Error("No canvas found.");
}
if (!navigator.gpu) {
  const isInsecure = globalThis.isSecureContext === false;
  throw new Error(
    isInsecure
      ? "WebGPU requires a secure context (HTTPS or localhost). Current origin is not secure."
      : "WebGPU not supported on this browser."
  );
}
console.log("WebGPU is supported!");

const adapter = await navigator.gpu.requestAdapter({
  featureLevel: 'compatibility',
});
if (!adapter) {
  throw new Error("No appropriate GPUAdapter found.");
}

let width = canvas.width;
let height = canvas.height;
let raytracedTexture: GPUTexture;
let surfaceTexture: GPUTexture;
let displayBindGroup: GPUBindGroup;
let perFrameBindGroup: GPUBindGroup;
let dataBindGroup: GPUBindGroup | null = null; // null until a model loads
let cameraBindGroup: GPUBindGroup;
let shadeBindGroup: GPUBindGroup;

// Set canvas to fullscreen size and recreate GPU resources
function resizeCanvas() {
  const pixelRatio = controls.highDPI ? globalThis.devicePixelRatio : 1.0;
  canvas.width = globalThis.innerWidth * pixelRatio;
  canvas.height = globalThis.innerHeight * pixelRatio;
  width = canvas.width;
  height = canvas.height;

  // Will recreate GPU resources after they're initially created
  if (raytracedTexture) {
    createGPUResources();
    updatePixelRadius();
  }
}

resizeCanvas();
globalThis.addEventListener('resize', resizeCanvas);

// Update canvas size when High DPI setting changes
highDPIController.onChange(() => {
  resizeCanvas();
  updatePixelRadius();
});

// The use of timestamps require a dedicated adapter feature:
// The adapter may or may not support timestamp queries. If not, we simply
// don't measure timestamps and deactivate the timer display.
const timestampQueryFeature = 'timestamp-query'
const supportsTimestampQueries = adapter?.features.has(timestampQueryFeature);

const requiredFeatures: GPUFeatureName[] = [];
if (supportsTimestampQueries) { requiredFeatures.push(timestampQueryFeature); }

// Large models need larger buffers than the default, and the kernels larger
// workgroups than a compatibility adapter has to have.
const { maxBufferSize, maxStorageBufferBindingSize, maxStorageBuffersPerShaderStage, maxComputeWorkgroupSizeX, maxComputeInvocationsPerWorkgroup } = adapter.limits;
const device = await adapter.requestDevice({
  requiredFeatures,
  requiredLimits: { maxBufferSize, maxStorageBufferBindingSize, maxStorageBuffersPerShaderStage, maxComputeWorkgroupSizeX, maxComputeInvocationsPerWorkgroup },
});
device.addEventListener('uncapturederror', event => {
  console.log(event.error);
});

const context = canvas.getContext("webgpu");
if (!context) {
  throw new Error("No context found.");
}

const stats = new Stats();
const gpuPanel = stats.addPanel(new Stats.Panel('GPU', '#ff8', '#221'));
document.body.appendChild(stats.dom);

// GPU-side timer and the CPU-side counter where we accumulate statistics:
// NB: Look for 'timestampQueryManager' in this file to locate parts of this
// snippets that are related to timestamps. Most of the logic is in
// TimestampQueryManager.ts.
const timestampQueryManager = new TimestampQueryManager(device, (elapsedNs) => {
  // Convert from nanoseconds to milliseconds:
  const elapsedMs = Number(elapsedNs) * 1e-6;
  gpuPanel.update(elapsedMs, 16); // 16ms = 60fps target
});

const canvasFormat = navigator.gpu.getPreferredCanvasFormat();
context.configure({
  device: device,
  format: canvasFormat,
});

// https://webgpufundamentals.org/webgpu/lessons/webgpu-large-triangle-to-cover-clip-space.html
const vertices = new Float32Array([
  // X,  Y,
  -1, 3, // Triangle 1
  3, -1,
  -1, -1,
]);

const vertexBuffer = device.createBuffer({
  label: "Display vertices",
  size: vertices.byteLength, // 4 bytes * 6 vertices = 24 bytes.
  usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
});
device.queue.writeBuffer(vertexBuffer, /* offset */ 0, vertices);

const vertexBufferLayout: GPUVertexBufferLayout = {
  // 2 floats for position.
  arrayStride: 8,
  attributes: [{
    format: "float32x2",
    offset: 0,
    shaderLocation: 0, // Position, see vertex shader
  }],
};

let currentModelConfig: ModelConfig = models[0];
/** The loaded model, while it is what is rendered. */
let stream: PicoVDBStream | null = null;
/** Frees what is rendered. */
let freeScene = () => {};
/** The model from the modelling console, while it is what is rendered, and its arrays. */
let model: Model | null = null;
let modelBuffers: GPUBuffer[] = [];
let modelBricks: PicoVDBBricks | null = null;
/** Where that is edited. Each loaded model gets another one, so the memory of the last goes. */
let editor: Editor | null = null;
/** Counts scene changes, so a slow one that has been superseded is dropped. */
let sceneVersion = 0;

// Create size-dependent GPU resources
function createGPUResources() {
  if (raytracedTexture) { raytracedTexture.destroy(); }

  raytracedTexture = device.createTexture({
    size: [width, height],
    format: 'rgba8unorm',
    usage: GPUTextureUsage.STORAGE_BINDING |
      GPUTextureUsage.TEXTURE_BINDING |
      GPUTextureUsage.COPY_SRC
  });

  surfaceTexture?.destroy();
  surfaceTexture = device.createTexture({
    label: 'Surfaces',
    size: [width, height],
    format: 'rgba32uint',
    usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
  });

  displayBindGroup = device.createBindGroup({
    label: "Display bind group",
    layout: displayPipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: raytracedTexture.createView() },
      { binding: 1, resource: displaySampler },
    ]
  });

  // Bind group 2: pass
  cameraBindGroup = device.createBindGroup({
    label: 'Camera bind group',
    layout: cameraBindGroupLayout,
    entries: [
      { binding: 1, resource: surfaceTexture.createView() },
    ]
  });
  shadeBindGroup = device.createBindGroup({
    label: 'Shade bind group',
    layout: shadeBindGroupLayout,
    entries: [
      { binding: 0, resource: raytracedTexture.createView() },
      { binding: 2, resource: surfaceTexture.createView() },
    ]
  });
}

// Create the sampler
const displaySampler = device.createSampler({
  addressModeU: 'clamp-to-edge',
  addressModeV: 'clamp-to-edge',
  magFilter: 'linear',
  minFilter: 'linear',
});

const displayShaderModule = device.createShaderModule({
  label: "Display shader",
  code: DisplayShader,
});

const displayPipeline = device.createRenderPipeline({
  label: "Display pipeline",
  layout: "auto",
  vertex: {
    module: displayShaderModule,
    entryPoint: "vertexMain",
    buffers: [vertexBufferLayout]
  },
  fragment: {
    module: displayShaderModule,
    entryPoint: "fragmentMain",
    targets: [{
      format: canvasFormat,
    }],
  },
});

const inputHandler = createInputHandler(window, canvas);

function upload(label: string, bytes: Uint8Array<ArrayBuffer> | Uint32Array<ArrayBuffer>): GPUBuffer {
  const buffer = device.createBuffer({ label, size: bytes.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(buffer, 0, bytes);
  return buffer;
}

// Renders the first grids of these arrays from now on, in place of the scene before.
function setScene(arrays: GPUBuffer[], bricks: PicoVDBBricks, gridCount: number, free: () => void) {
  freeScene();
  freeScene = free;
  createObjects(gridCount);
  dataBindGroup = device.createBindGroup({
    label: 'Data bind group',
    layout: dataBindGroupLayout,
    entries: [...arrays.map((buffer) => ({ buffer })), bricks.leaps.createView(), bricks.bricks.createView(), bricks.sampler].map((resource, binding) => ({ binding, resource })),
  });
}

function showInfo(title: string, grid: Grid, detail: string) {
  const size = grid.boundsMax.map((v, a) => v - grid.boundsMin[a] + 1);
  infoTextElement.textContent = `PicoVDB
${title}
Grid: ${size.join(' × ')} voxels
${detail}`;
}

const megabytes = (bytes: number) => (bytes / (1 << 20)).toFixed(1);

function showStream(name: string, { grids, status }: PicoVDBStream) {
  showInfo(name, grids[0], `Loaded: ${megabytes(status.loadedBytes)} of ${megabytes(status.totalBytes)} MB, ${status.loaded} of ${status.total} regions`);
}

// Renders a model of the console in place of the scene, at the same place.
function showModel(shown: Model) {
  shown.takeChanges(); // they are in the arrays
  const buffers = ARRAYS.map((name, array) => upload(`PicoVDB ${name}`, shown.array(array)));
  const [grids, roots, uppers, lowers, leaves, values] = buffers;
  const bricks = new PicoVDBBricks(device, { grids, roots, uppers, lowers, leaves, values });
  bricks.updateModel(shown);
  setScene(buffers, bricks, 1, () => {
    buffers.forEach((buffer) => buffer.destroy());
    bricks.destroy();
  });
  modelBricks = bricks;
  stream = null;
  model = shown;
  modelBuffers = buffers;
  showModelInfo(shown);
}

function showModelInfo(shown: Model) {
  const bytes = modelBuffers.reduce((sum, { size }) => sum + size, modelBricks!.size);
  showInfo('Edited', Grid.read(new Reader(shown.array(0)), 0), `Memory: ${megabytes(bytes)} MB`);
}

// Brings the arrays up to date with the edits since the last frame.
function updateModel() {
  if (!model) return;
  // Those of further channels are of no use to the shader.
  const changes = model.takeChanges().filter(({ array }) => array < ARRAYS.length);
  if (changes.length === 0) return;
  if (changes.some(({ array, size }) => modelBuffers[array]?.size !== size)) return showModel(model); // one grew
  for (const { array, offset, bytes } of changes) device.queue.writeBuffer(modelBuffers[array], offset, bytes);
  modelBricks!.updateModel(model);
  showModelInfo(model);
}

// Opens a model. Its coarsest level comes first, and each frame asks for what is in view.
async function loadModel(config: ModelConfig) {
  const version = ++sceneVersion;
  infoTextElement.textContent = `Loading ${config.name}...`;

  let opened: PicoVDBStream;
  try {
    opened = await PicoVDBStream.open(device, config.url, {
      budget,
      bricks: true,
      onload: () => {
        if (stream === opened) showStream(config.name, opened);
      },
    });
  } catch (error) {
    console.error(error);
    if (version === sceneVersion) infoTextElement.textContent = `Could not load ${config.name}\n${(error as Error).message}`;
    return;
  }
  if (version !== sceneVersion) {
    opened.destroy();
    return;
  }
  currentModelConfig = config;
  setScene(Object.values(opened.buffers), opened.bricks!, opened.names.length, () => opened.destroy());
  stream = opened;
  model = null;
  editor = null;
  showStream(config.name, opened);
}

const fov = (2 * Math.PI) / 5; // 72 degrees
const fovScaled = Math.tan(fov / 2);
const initialCameraPosition = vec3.create(3, 2, 5);
const initialCameraTarget = vec3.create(0, 0, 0);
let camera = createOrbitCamera({
  position: initialCameraPosition,
  target: initialCameraTarget,
});

controls.resetCamera = () => {
  camera = createOrbitCamera({
    position: initialCameraPosition,
    target: initialCameraTarget,
  });
};


// Input uniform: camera_matrix(64) + fov_scale(4) + time_delta(4) + pixel_radius(4) + debug_iterations(4) = 80 bytes
const inputValues = new ArrayBuffer(80);
const inputViews = {
  camera_matrix: new Float32Array(inputValues, 0, 16),
  fov_scale: new Float32Array(inputValues, 64, 1),
  time_delta: new Float32Array(inputValues, 68, 1),
  pixel_radius: new Float32Array(inputValues, 72, 1),
  debug_iterations: new Uint32Array(inputValues, 76, 1),
};
const inputBuffer = device.createBuffer({
  label: 'Input Uniforms',
  size: inputValues.byteLength,
  usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
});
inputViews.fov_scale[0] = fovScaled;

// --- Objects ---
// Object struct: object_type(4) + type_index(4) + material_index(4) + extinction(4) + transform(64) + transform_inverse(64) = 144 bytes
const OBJECT_STRUCT_SIZE = 144;
let objectsData = new ArrayBuffer(0);
let objectsBuffer: GPUBuffer | null = null;
/** From the world to the voxels of the model, and back. */
let modelTransform = mat4.identity();
let modelTransformInverse = mat4.identity();

// Makes the ground and an object for each grid of the model: a solid, or the fog around it.
function createObjects(gridCount: number) {
  objectsData = new ArrayBuffer(OBJECT_STRUCT_SIZE * (1 + gridCount));
  objectsBuffer?.destroy();
  objectsBuffer = device.createBuffer({
    label: 'Objects',
    size: objectsData.byteLength,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  updateObjects();
  perFrameBindGroup = device.createBindGroup({
    label: 'Per-frame bind group',
    layout: perFrameBindGroupLayout,
    entries: [
      { binding: 0, resource: { buffer: inputBuffer } },
      { binding: 1, resource: { buffer: objectsBuffer } },
      { binding: 2, resource: { buffer: skyStateBuffer } },
    ]
  });
}

function writeObject(index: number, [type, typeIndex, material]: [number, number, number], extinction: number, transform: Float32Array, inverse: Float32Array) {
  const offset = OBJECT_STRUCT_SIZE * index;
  new Uint32Array(objectsData, offset, 3).set([type, typeIndex, material]);
  new Float32Array(objectsData, offset + 12, 1)[0] = extinction;
  new Float32Array(objectsData, offset + 16, 16).set(transform);
  new Float32Array(objectsData, offset + 80, 16).set(inverse);
}

// Places the objects, after a change of model or rotation.
function updateObjects() {
  if (!objectsBuffer) return;
  const { translation, scale, extinction = 0 } = currentModelConfig;
  modelTransform = mat4.translation(vec3.create(...translation));
  mat4.scale(modelTransform, vec3.create(scale, scale, scale), modelTransform);
  mat4.rotateY(modelTransform, (controls.rotation * Math.PI) / 180, modelTransform);
  modelTransformInverse = mat4.inverse(modelTransform);

  const up = vec3.create(0, 2, 0);
  writeObject(0, [2, 0, 1], 0, mat4.translation(up), mat4.translation(vec3.negate(up)));
  for (let offset = OBJECT_STRUCT_SIZE, grid = 0; offset < objectsData.byteLength; offset += OBJECT_STRUCT_SIZE, grid++) {
    writeObject(grid + 1, [1, grid, 0], extinction, modelTransform, modelTransformInverse);
  }
  device.queue.writeBuffer(objectsBuffer, 0, objectsData);
}

// Update objects when rotation changes
rotationController.onChange(updateObjects);

// --- Sky buffer ---
const sunZenith = 30.0 * Math.PI / 180;
const sunAzimuth = 0.0;
const sunDirection = vec3.create(
  Math.sin(sunZenith) * Math.cos(sunAzimuth),
  Math.cos(sunZenith),
  - Math.sin(sunZenith) * Math.sin(sunAzimuth),
);
const skyState = createSkyState({
  elevation: 0.5 * Math.PI - sunZenith,
  turbidity: 2.0,
  albedo: [0.3, 0.3, 0.3],
})
const skyStateData = new ArrayBuffer(288);
const skyStateBuffer = device.createBuffer({
  label: 'SkyState',
  size: skyStateData.byteLength,
  usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
});
const skyStateView = {
  sunDirection: new Float32Array(skyStateData, 0, 3),
  params: new Float32Array(skyStateData, 12, 27),
  skyRadiances: new Float32Array(skyStateData, 120, 3),
  solarRadiances: new Float32Array(skyStateData, 132, 3),
  irradianceSH: new Float32Array(skyStateData, 144, 36),
};
skyStateView.sunDirection.set(sunDirection);
skyStateView.params.set(skyState.params);
skyStateView.skyRadiances.set(skyState.skyRadiances);
skyStateView.solarRadiances.set(skyState.solarRadiances);
skyStateView.irradianceSH.set(computeSkyIrradianceSH(skyState, sunDirection));
console.log("SKY STATE", skyState);
device.queue.writeBuffer(skyStateBuffer, 0, skyStateData);

// Calculate pixel radius for cone tracing: how much ray spreads per unit distance
// pixel_radius = fov_scale / resolution_height (in normalized coordinates)
function computePixelRadius(fov_y_radians: number, resolution_height: number) {
  const fov_scale = Math.tan(fov_y_radians * 0.5);
  // This gives the angular size of one pixel
  return (2.0 * fov_scale) / resolution_height;
}

// Update pixel radius (call on resize)
function updatePixelRadius() {
  inputViews.pixel_radius[0] = computePixelRadius(fov, height);
}

// Initialize cone constants
updatePixelRadius();

function updateInput(deltaTime: number) {
  // Update time delta
  inputViews.time_delta[0] = deltaTime;

  // Update debug flag
  inputViews.debug_iterations[0] = controls.debugIterations ? 1 : 0;

  // Update camera
  camera.update(deltaTime, inputHandler());
  inputViews.camera_matrix.set(camera.matrix);

  // Write entire input buffer at once
  device.queue.writeBuffer(inputBuffer, 0, inputValues);

  updateStream();
}

// Asks for the regions of the model that the camera sees.
function updateStream() {
  if (!stream) return;
  const viewFromVoxel = mat4.multiply(camera.view, modelTransformInverse);
  const view = {
    eye: vec3.transformMat4(camera.position, modelTransform),
    spread: inputViews.pixel_radius[0],
    planes: frustumPlanes(mat4.multiply(mat4.perspective(fov, width / height, 0.1, 1000), viewFromVoxel)),
  };
  stream.update(stream.names.map((_, grid) => ({ ...view, grid })));
}

// The same shader with both ways through a model
async function createShader(label: string, library: string) {
  const module = device.createShaderModule({ label, code: library + ComputeShader });
  const { messages } = await module.getCompilationInfo();
  for (const message of messages) {
    console.log(`${message.type} at line ${message.lineNum}: ${message.message}`);
    if (message.type === 'error') {
      alert(`Shader error at line ${message.lineNum}: ${message.message}`);
    }
  }
  return module;
}
const shaders = {
  arrays: await createShader('Rays through the arrays', picovdbWgsl),
  bricks: await createShader('Rays through bricks', picovdbBricksWgsl),
};

// --- Bind group 0: per-frame ---
const perFrameBindGroupLayout = device.createBindGroupLayout({
  label: 'Per-frame Bind Group Layout',
  entries: [
    { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
    { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
    { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
  ]
});

// --- Bind group 1: data ---
const dataBindGroupLayout = device.createBindGroupLayout({
  label: 'Data Bind Group Layout',
  entries: [
    { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
    { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
    { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
    { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
    { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
    { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
    { binding: 6, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'uint', viewDimension: '3d' } },
    { binding: 7, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float', viewDimension: '3d' } },
    { binding: 8, visibility: GPUShaderStage.COMPUTE, sampler: { type: 'filtering' } },
  ]
});

// --- Bind group 2: pass ---
const cameraBindGroupLayout = device.createBindGroupLayout({
  label: 'Camera Bind Group Layout',
  entries: [
    { binding: 1, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: 'write-only', format: 'rgba32uint' } },
  ]
});
const shadeBindGroupLayout = device.createBindGroupLayout({
  label: 'Shade Bind Group Layout',
  entries: [
    { binding: 0, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: 'write-only', format: 'rgba8unorm' } },
    { binding: 2, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'uint' } },
  ]
});

const createPipeline = (module: GPUShaderModule, entryPoint: string, passLayout: GPUBindGroupLayout) => device.createComputePipelineAsync({
  label: entryPoint,
  layout: device.createPipelineLayout({ bindGroupLayouts: [perFrameBindGroupLayout, dataBindGroupLayout, passLayout] }),
  compute: { module, entryPoint },
}).catch((error) => {
  console.error('Pipeline creation failed:', error);
  alert(`Pipeline error: ${error.message}`);
  throw error;
});
const createPipelines = (module: GPUShaderModule) => Promise.all([
  createPipeline(module, 'cameraMain', cameraBindGroupLayout),
  createPipeline(module, 'shadeMain', shadeBindGroupLayout),
]);
const pipelines = { arrays: await createPipelines(shaders.arrays), bricks: await createPipelines(shaders.bricks) };

console.log('Pipeline created.');

const computePassDescriptor: GPUComputePassDescriptor = {
  label: "Compute pass",
}
timestampQueryManager.addTimestampWrite(computePassDescriptor);

// Initial creation of GPU resources (after all dependencies are defined)
createGPUResources();

// Load initial model (from URL param or first in list)
await loadModel(initialModel);

// Modelling console. Try in devtools:
//   const model = await scene.model;
//   const core = model.copy();
//   await kernels.offset(model, 2);
//   model.subtract(core).subtract(box([4000, 0, 0], [4000, 4000, 4000]));
Object.assign(globalThis, { sphere, box, capsule, cylinder, shape, color, triplanar });
let consoleKernels: FillKernels | null = null;
Object.defineProperty(globalThis, 'kernels', { get: () => (consoleKernels ??= new FillKernels(device)) });

async function loadEditor(): Promise<Editor> {
  await initWasm({ wasmURL });
  const loaded = await Editor.load();
  return (editor ??= loaded);
}

globalThis.scene = {
  /** Makes other models, to join with the rendered one. */
  get editor(): Promise<Editor> {
    return loadEditor();
  },
  /** The rendered model. Its edits show with the next frame. They need all of it, so the first read fetches the whole file. */
  get model(): Promise<Model> {
    return (async () => {
      if (model) return model;
      const version = sceneVersion;
      const response = await fetch(currentModelConfig.url);
      if (!response.ok) throw new Error(`${currentModelConfig.url}: ${response.status}`);
      const [file, own] = [new Uint8Array(await response.arrayBuffer()), await loadEditor()];
      if (version !== sceneVersion) throw new Error('the model changed while it was loading');
      if (!model) showModel(own.open(file, { format: 'u16' }));
      return model!;
    })();
  },
  /** Renders another model in its place. */
  set model(value: Model) {
    sceneVersion++;
    showModel(value);
  },
};
declare global {
  var kernels: FillKernels;
  var scene: { readonly editor: Promise<Editor>; get model(): Promise<Model>; set model(value: Model) };
}

// Wire up model switching — update URL and load
modelController.onChange(async (name: string) => {
  const config = models.find(m => m.name === name)!;
  const filename = config.url.split('/').pop()!;
  const url = new URL(globalThis.location.href);
  url.searchParams.set('model', filename);
  history.replaceState(null, '', url);
  await loadModel(config);
});

const colorAttachment: GPURenderPassColorAttachment = {
  view: context.getCurrentTexture().createView(), // Assigned on render
  clearValue: { r: 0, g: 0, b: 0, a: 1 },
  loadOp: 'clear',
  storeOp: 'store',
}

const renderPassDescriptor: GPURenderPassDescriptor = {
  label: "Display pass",
  colorAttachments: [colorAttachment],
}

let lastFrameMS = performance.now();
function requestFrame() {
  if (!context) {
    throw new Error("No context found.");
  }
  const beginTime = stats.begin();
  // A pause or a hidden tab must not turn into one large camera step.
  const deltaTime = Math.min((beginTime - lastFrameMS) / 1000, 0.1);
  lastFrameMS = beginTime;
  updateModel();
  if (!dataBindGroup) return;

  const encoder = device.createCommandEncoder({ label: "Command Encoder" });

  const computePass = encoder.beginComputePass(computePassDescriptor);
  computePass.setBindGroup(0, perFrameBindGroup);
  computePass.setBindGroup(1, dataBindGroup);
  const [cameraPipeline, shadePipeline] = controls.bricks ? pipelines.bricks : pipelines.arrays;
  for (const [pipeline, group] of [[cameraPipeline, cameraBindGroup], [shadePipeline, shadeBindGroup]] as const) {
    computePass.setPipeline(pipeline);
    computePass.setBindGroup(2, group);
    computePass.dispatchWorkgroups(Math.ceil(width / 8), Math.ceil(height / 8), 1);
  }
  computePass.end();

  // Start a display pass.
  colorAttachment.view = context.getCurrentTexture().createView();
  const displayPass = encoder.beginRenderPass(renderPassDescriptor);
  displayPass.setPipeline(displayPipeline);
  displayPass.setVertexBuffer(0, vertexBuffer);
  displayPass.setBindGroup(0, displayBindGroup);
  displayPass.draw(3, 1, 0, 0);
  displayPass.end();

  updateInput(deltaTime);

  // Resolve timestamp queries, so that their result is available in
  // a GPU-side buffer.
  timestampQueryManager.resolve(encoder);

  // Finish the command buffer and immediately submit it.
  device.queue.submit([encoder.finish()]);

  // Try to download the time stamp.
  timestampQueryManager.tryInitiateTimestampDownload();
  stats.end();
}

// Pause/resume functionality. Use requestAnimationFrame for optimal frame timing.
let animationId: number | null = null;

function renderLoop() {
  if (animationId === null) return;
  requestFrame();
  animationId = requestAnimationFrame(renderLoop);
}

function startRenderLoop() {
  animationId = requestAnimationFrame(renderLoop);
}

function stopRenderLoop() {
  if (animationId !== null) {
    cancelAnimationFrame(animationId);
    animationId = null;
  }
}

pauseController.onChange((paused: boolean) => {
  if (paused) {
    stopRenderLoop();
  } else {
    startRenderLoop();
  }
})

// Start the render loop
startRenderLoop();
