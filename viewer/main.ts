// The page: opens a model, draws it when something changes, and shows its size.

import { ARRAYS, type Model } from '../ts/edit.ts';
import { Grid, Kind } from '../ts/gen/gpu.ts';
import { uploadBuffer } from '../ts/gpu/device.ts';
import { PicoVDBTextures } from '../ts/gpu/textures.ts';
import { Reader } from '../ts/laze.ts';
import { PicoVDBStream } from '../ts/stream.ts';
import { Camera } from './camera.ts';
import { addConsole } from './console.ts';
import { Loop, type Picture } from './loop.ts';
import { Renderer, type Section, type View } from './renderer.ts';

const EXAMPLES = [
  { name: 'Bunny', file: 'bunny.u8.pvdb' },
  { name: 'Dragon', file: 'dragon.u8.pvdb' },
  { name: 'Smoke', file: 'smoke.pvdb' },
  { name: 'Cloud', file: 'bunny_cloud.pvdb' },
];
const HINT = `Drag to turn, ${matchMedia('(pointer: coarse)').matches ? 'pinch' : 'scroll'} to zoom`;
/** The most pixels of a picture. Each takes 16 bytes, and a still picture draws it up to 64 times. */
const MOST_PIXELS = 1 << 22;
/** The depth of fog with density 1 along the longest side of the model. */
const FOG_DEPTH = 150;
/** How high the key light is, in radians. */
const LIGHT_HEIGHT = 0.73;
const SECTION_NAMES: Record<Section, string> = { surface: 'Camera rays', fog: 'Fog', light: 'Light and shadows' };

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const canvas = $<HTMLCanvasElement>('canvas');
const light = $<HTMLInputElement>('light');
const always = $<HTMLInputElement>('always');

/** Without the GPU, the last note stays until the page is loaded again. */
let isLost = false;
/** Shows a note on the picture. */
function say(text: string, isError = false): void {
  if (isLost) return;
  const note = $('note');
  note.textContent = text;
  note.hidden = text === '';
  note.classList.toggle('error', isError);
}
const inMs = (ms: number) => `${ms.toFixed(ms < 10 ? 1 : 0)} ms`;
const messageOf = (error: unknown) => (error instanceof Error ? error.message : String(error));
window.addEventListener('error', ({ error, message }) => say(error ? messageOf(error) : message, true));
window.addEventListener('unhandledrejection', ({ reason }) => say(messageOf(reason), true));

const query = new URLSearchParams(location.search);
/** GPU memory for the parts of a model that are in view: ?budget=<MB>. */
const budget = (parseFloat(query.get('budget') ?? '') || 256) * (1 << 20);

/** What is drawn. */
interface Scene {
  name: string;
  buffers: GPUBuffer[];
  textures: PicoVDBTextures;
  /** At the full resolution. */
  grids: Grid[];
  /** One of them loads a file, and the other is edited in the console. */
  stream?: PicoVDBStream;
  model?: Model;
}
let scene: Scene | null = null;
/** The last file that was drawn. */
let file = '';
/** How often something else was asked for, so that a file that opens too late is dropped. */
let asked = 0;

const camera = new Camera();
let gpu: { device: GPUDevice; renderer: Renderer; loop: Loop } | null = null;
const redraw = (isUpload = false) => void (scene && gpu?.loop.changed(isUpload));

// --- Controls. They work before the GPU is ready, and the first picture reads them ---

const press = (group: string, pressed?: Element) => {
  for (const button of document.querySelectorAll(`#${group} button`)) button.setAttribute('aria-pressed', String(button === pressed));
};
$('examples').append(...EXAMPLES.map(({ name, file }) => {
  const button = document.createElement('button');
  button.textContent = name;
  button.dataset.file = file;
  button.onclick = () => {
    query.set('model', file);
    history.replaceState(null, '', `?${query}`);
    void open(file);
  };
  return button;
}));
for (const button of document.querySelectorAll<HTMLButtonElement>('#shows button')) {
  button.onclick = () => {
    press('shows', button);
    $('about').textContent = button.title;
    redraw();
  };
}
light.oninput = () => redraw();
always.onchange = () => {
  $('speed').hidden = !always.checked;
  if (scene && gpu) gpu.loop.always = always.checked;
};
camera.listen(canvas, () => {
  if ($('note').textContent === HINT) say('');
  redraw();
});
$('full').hidden = !document.fullscreenEnabled;
$('full').onclick = () => void (document.fullscreenElement ? document.exitFullscreen() : $('stage').requestFullscreen());
$('stage').onfullscreenchange = () => void ($('full').textContent = document.fullscreenElement ? 'Leave full screen' : 'Full screen');
new ResizeObserver(() => redraw()).observe(canvas);
// Page zoom, or a move to another screen.
const watchRatio = () => matchMedia(`(resolution: ${devicePixelRatio}dppx)`).addEventListener('change', () => { redraw(); watchRatio(); }, { once: true });
watchRatio();

// --- The GPU ---

const starting = start();
async function start() {
  if (!isSecureContext) throw new Error('This page needs HTTPS, as browsers have no WebGPU without it.');
  // Drawing needs no more than compatibility mode has.
  const adapter = await navigator.gpu?.requestAdapter({ featureLevel: 'compatibility' });
  if (!adapter) throw new Error('This page needs WebGPU, which this browser does not have for your GPU. Try the latest Chrome, Edge, Safari, or Firefox.');
  // Large models need larger buffers than the default, and the kernels of the console larger workgroups.
  const { maxBufferSize, maxStorageBufferBindingSize, maxStorageBuffersPerShaderStage, maxTextureDimension2D, maxComputeWorkgroupSizeX, maxComputeInvocationsPerWorkgroup } = adapter.limits;
  const device = await adapter.requestDevice({
    requiredLimits: { maxBufferSize, maxStorageBufferBindingSize, maxStorageBuffersPerShaderStage, maxTextureDimension2D, maxComputeWorkgroupSizeX, maxComputeInvocationsPerWorkgroup },
  });
  device.addEventListener('uncapturederror', ({ error }) => say(error.message, true));

  const context = canvas.getContext('webgpu')!;
  const format = navigator.gpu.getPreferredCanvasFormat();
  context.configure({ device, format });
  const renderer = await Renderer.create(device, format);
  const loop = new Loop(pictureOf(renderer, context), (ends) => {
    let ms = 0;
    $('sections').replaceChildren(...[...ends].flatMap(([section, end]) => {
      const [name, time] = [document.createElement('dt'), document.createElement('dd')];
      name.textContent = SECTION_NAMES[section];
      time.textContent = inMs(Math.max(end - ms, 0));
      ms = end;
      return [name, time];
    }));
    $('time').textContent = inMs(ms);
    $('rate').textContent = `for a frame of ${renderer.width} × ${renderer.height} pixels, enough for ${(1000 / ms).toFixed(0)} frames a second`;
  });
  void device.lost.then(() => {
    loop.stop();
    say('The GPU stopped. Reload the page to go on.', true);
    isLost = true;
  });
  return (gpu = { device, renderer, loop });
}

function pictureOf(renderer: Renderer, context: GPUCanvasContext): Picture {
  const has = (kind: 'distance' | 'density') => scene!.grids.some((grid) => Kind.cases[grid.kind] === kind);
  /** Sets up a picture with some pixels for each pixel of the page. */
  const look = (ratio: number) => {
    const { clientWidth, clientHeight } = canvas;
    // Fog has no sharp edges, and is too slow for all the pixels of a sharp screen.
    const sharpest = Math.min(has('density') ? 1 : devicePixelRatio, Math.sqrt(MOST_PIXELS / (clientWidth * clientHeight)));
    const [width, height] = [clientWidth, clientHeight].map((v) => Math.max(1, Math.floor(v * Math.min(ratio, sharpest))));
    const { min, max } = boxOf(scene!.grids);
    const extinction = FOG_DEPTH / Math.max(...max.map((v, a) => v - min[a]));
    const turn = (light.valueAsNumber * Math.PI) / 180;
    const toKey = [Math.cos(LIGHT_HEIGHT) * Math.sin(turn), Math.sin(LIGHT_HEIGHT), Math.cos(LIGHT_HEIGHT) * Math.cos(turn)];
    const show = document.querySelector<HTMLElement>('#shows [aria-pressed=true]')!.dataset.show as View['show'];
    renderer.setView(width, height, { ...camera.view(width, height), floor: min[1], extinction, toKey, show });
    // What the still picture needs, or each frame that moves would take back what it asked for.
    const view = camera.view(clientWidth * sharpest, clientHeight * sharpest);
    scene!.stream?.update(scene!.grids.map((_, grid) => ({ ...view, grid })));
  };
  const show = () => {
    // A new size clears the canvas, so it has to wait until there is something to show.
    if (canvas.width !== renderer.width) canvas.width = renderer.width;
    if (canvas.height !== renderer.height) canvas.height = renderer.height;
    renderer.show(context.getCurrentTexture());
  };
  return {
    get sections(): Section[] {
      return [...(has('distance') ? ['surface' as const] : []), ...(has('density') ? ['fog' as const] : []), 'light'];
    },
    drawMoving(ratio, last = 'light') {
      look(ratio);
      renderer.drawMoving(last);
      if (last === 'light') show();
    },
    startStill() {
      look(devicePixelRatio);
      renderer.clear();
      return renderer.rows;
    },
    addSamples: (row, count) => renderer.addSamples(row, count),
    showStill: show,
    done: () => renderer.device.queue.onSubmittedWorkDone(),
  };
}

// --- What is drawn ---

async function open(next: string): Promise<void> {
  const turn = ++asked;
  const example = EXAMPLES.findIndex(({ file }) => file === next);
  const name = EXAMPLES[example]?.name ?? next;
  press('examples', $('examples').children[example]);
  say(`Loading ${name}`);
  const { device } = await starting;
  let stream: PicoVDBStream;
  try {
    stream = await PicoVDBStream.open(device, `models/${encodeURIComponent(next)}`, {
      budget,
      onload: () => {
        if (scene?.stream !== stream) return;
        showFacts();
        redraw(true);
      },
    });
  } catch (error) {
    if (turn === asked) say(`${name} did not open: ${messageOf(error)}`, true);
    return;
  }
  if (turn !== asked) return stream.destroy();
  file = next;
  setScene({ name, buffers: Object.values(stream.buffers), textures: stream.textures, grids: stream.grids.slice(0, stream.names.length), stream });
}

/** Draws something else from now on. */
function setScene(next: Scene, isSamePlace = false): void {
  const { renderer, loop } = gpu!;
  scene?.stream?.destroy(); // with its buffers and textures, but a second time does nothing
  scene?.buffers.forEach((buffer) => buffer.destroy());
  scene?.textures.destroy();
  scene = next;
  renderer.setGrids(next.buffers, next.textures, next.grids.length);
  const { min, max } = boxOf(next.grids);
  if (!isSamePlace) camera.fit(min, max, canvas.clientWidth / canvas.clientHeight);
  showFacts();
  say(HINT);
  for (const id of ['time', 'rate', 'sections']) $(id).textContent = ''; // they are of the last scene
  loop.always = always.checked;
}

/** The box around some grids. The values of a solid reach a little further than its surface. */
function boxOf(grids: Grid[]): { min: number[]; max: number[] } {
  const bands = grids.map(({ kind, outside }) => (Kind.cases[kind] === 'distance' ? outside : 0));
  return {
    min: [0, 1, 2].map((a) => Math.min(...grids.map(({ boundsMin }, i) => boundsMin[a] + bands[i]))),
    max: [0, 1, 2].map((a) => Math.max(...grids.map(({ boundsMax }, i) => boundsMax[a] - bands[i]))),
  };
}

function showFacts(): void {
  const { name, grids, stream, buffers, textures } = scene!;
  const min = [0, 1, 2].map((a) => Math.min(...grids.map(({ boundsMin }) => boundsMin[a])));
  const size = [0, 1, 2].map((a) => Math.max(...grids.map(({ boundsMax }) => boundsMax[a])) - min[a] + 1);
  const megabytes = (bytes: number) => (bytes / 1e6).toFixed(1);
  $('name').textContent = name;
  $('size').textContent = `${size.join(' × ')} voxels`;
  $('memory').textContent = stream
    ? `${megabytes(stream.status.loadedBytes)} of ${megabytes(stream.status.totalBytes)} MB loaded`
    : `${megabytes(buffers.reduce((sum, { size }) => sum + size, textures.size))} MB of GPU memory`;
}

// --- A model of the console ---

function showModel(model: Model, isSamePlace: boolean): void {
  if (model.array(ARRAYS.indexOf('leaves')).length === 0) throw new Error('The model is empty. Add a shape before you show it.');
  const { device } = gpu!;
  model.takeChanges(); // they are in the arrays
  const buffers = ARRAYS.map((name, array) => uploadBuffer(device, model.array(array), `picovdb ${name}`));
  const textures = new PicoVDBTextures(device, buffers);
  textures.updateModel(model, model.takeChangedRegions());
  setScene({ name: 'Edited', buffers, textures, grids: [Grid.read(new Reader(model.array(0)), 0)], model }, isSamePlace);
}

/** Draws the edits since the last call. */
function updateModel(): void {
  if (!scene?.model) return;
  const { model, buffers, textures } = scene;
  // Those of further channels are of no use to the shader.
  const changes = model.takeChanges().filter(({ array }) => array < ARRAYS.length);
  if (changes.length === 0) return;
  if (changes.some(({ array, size }) => buffers[array].size !== size)) return showModel(model, true); // one grew
  for (const { array, offset, bytes } of changes) gpu!.device.queue.writeBuffer(buffers[array], offset, bytes);
  textures.updateModel(model, model.takeChangedRegions());
  scene.grids = [Grid.read(new Reader(model.array(0)), 0)];
  showFacts();
  redraw(true);
}
setInterval(updateModel, 50);

await open(query.get('model') || EXAMPLES[0].file);

addConsole(gpu!.device, {
  get model() {
    return scene?.model;
  },
  async read() {
    const [turn, from] = [asked, scene];
    const response = await fetch(`models/${encodeURIComponent(file)}`);
    if (!response.ok) throw new Error(`models/${file}: ${response.status}`);
    const bytes = new Uint8Array(await response.arrayBuffer());
    if (turn !== asked || from !== scene) throw new Error('the model changed while it was loading');
    return bytes;
  },
  show(model, isSamePlace) {
    showModel(model, isSamePlace);
    asked++;
    press('examples');
  },
});
