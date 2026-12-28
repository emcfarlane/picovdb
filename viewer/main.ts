// The page: opens a model, draws it when something changes, and shows its size.

import { ARRAYS, Saver, type Model } from '../ts/edit.ts';
import { Grid, Kind } from '../ts/gen/gpu.ts';
import { uploadBuffer } from '../ts/gpu/device.ts';
import { PicoVDBTextures } from '../ts/gpu/textures.ts';
import { Reader } from '../ts/laze.ts';
import { fetchPicoVDB, gridBytes, readHead, urlRange, type ReadRange } from '../ts/picovdb.ts';
import { PicoVDBSequence, framesOf } from '../ts/sequence.ts';
import { PicoVDBStream, type StreamOptions } from '../ts/stream.ts';
import { Camera, steer } from './camera.ts';
import { addConsole } from './console.ts';
import type { Job, Result } from './convert.ts';
import { boxOfClips, createFigure, type Box, type FigureDrawing, type Motion, type Motions } from './figure.ts';
import { createFire } from './fire.ts';
import { readGlb } from './glb.ts';
import { GroundCamera } from './ground.ts';
import { Loop, type Picture } from './loop.ts';
import { Player } from './player.ts';
import { Renderer, type Drawing, type Section, type View } from './renderer.ts';
import { wobble } from './wobble.ts';

/** A file next to the page. If the model has bones, `bones` is the .glb file with them. */
interface Example { name: string; file: string; bones?: string; isWobbly?: boolean }
const EXAMPLES: Example[] = [
  { name: 'Bunny', file: 'bunny.u8.pvdb' },
  { name: 'Dragon', file: 'dragon.u8.pvdb' },
  { name: 'Armadillo', file: 'armadillo.u8.pvdb', bones: 'armadillo.glb' },
  { name: 'Wobbly bunny', file: 'bunny.u8.pvdb', isWobbly: true },
  { name: 'Smoke', file: 'smoke.pvdb' },
  { name: 'Cloud', file: 'bunny_cloud.pvdb' },
  { name: 'Fire', file: 'fire.pvdb' },
];
const isTouch = matchMedia('(pointer: coarse)').matches;
/** What moves the camera, for the eye and for a screen reader. */
const MODEL_HINT = {
  controls: isTouch ? 'Drag to turn, pinch to zoom, and move with two fingers.' : 'Drag to turn, scroll to zoom, and drag with Shift to move.',
  label: 'The model. Drag to turn it, scroll or pinch to zoom, and drag with Shift to move it. The arrow keys, plus, minus, and Home do the same.',
};
const GROUND_HINT = {
  controls: isTouch ? 'Drag to move and pinch to zoom. Turn two fingers to turn, and drag both up or down to tilt.' : 'Drag to move, scroll to zoom, and drag with Shift to turn and tilt. W, A, S, and D move too.',
  label: 'The ground, as on a map. Drag to move, scroll or pinch to zoom, and drag with Shift to turn and tilt. The arrow keys, plus, minus, and Home do the same.',
};
const READY = 'Ready';
/** The most pixels of a picture. Each takes 16 bytes, and a still picture draws it up to 64 times. */
const MOST_PIXELS = 1 << 22;
/** The depth of fog with density 1 along the longest side of the model. */
const FOG_DEPTH = 150;
/** The same for the densest smoke of a fire. */
const SMOKE_DEPTH = 25;
/** How many poses of a figure to show in a second. */
const FIGURE_RATE = 60;
/** How high the key light is, in radians. */
const LIGHT_HEIGHT = 0.73;
const SECTION_NAMES: Record<Section, string> = { surface: 'Camera rays', fog: 'Fog', light: 'Light and shadows' };

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const canvas = $<HTMLCanvasElement>('canvas');
const light = $<HTMLInputElement>('light');
const always = $<HTMLInputElement>('always');
const density = $<HTMLInputElement>('density');
const grid = $<HTMLSelectElement>('grid');
const zUp = $<HTMLInputElement>('z-up');
const picker = $<HTMLInputElement>('file');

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
  /** The grids at full resolution, of all frames. */
  grids: Grid[];
  /** The arrays and textures of the grids. */
  buffers: GPUBuffer[];
  textures: PicoVDBTextures;
  /** Where it is from. A file with one frame has a stream or a figure, and one with more has a playback. */
  file?: { source: Source; mesh?: Mesh };
  stream?: PicoVDBStream;
  playback?: { sequence: PicoVDBSequence; player: Player; fire?: Drawing };
  /** A model that bends. The player plays `clip`, one of its clips. */
  figure?: { drawing: FigureDrawing; clips: Motion[]; clip: Motion; box: Box; player: Player };
  /** What draws heights of the ground. A file with those has nothing else. */
  ground?: Drawing;
  /** What is edited in the console, instead of a file. */
  model?: Model;
}
const playerOf = ({ playback, figure }: Pick<Scene, 'playback' | 'figure'>) => (playback ?? figure)?.player;
/** Where a model is from: the examples, or the device. */
type Source = Example | Blob;
/** What a file was converted from. */
interface Mesh extends Job {
  stl: File;
  voxel: number;
}
let scene: Scene | null = null;
/** The mesh that the controls convert again. */
let stl: File | null = null;
let worker: Worker | undefined;
/** How often something else was asked for, so that a file that opens too late is dropped. */
let asked = 0;

const orbit = new Camera();
const overGround = new GroundCamera((x, z) => scene?.stream?.heightAt(0, x, z) ?? null);
let camera: Camera = orbit;
let gpu: { device: GPUDevice; renderer: Renderer; loop: Loop } | null = null;
const redraw = (isUpload = false) => void (scene && gpu?.loop.changed(isUpload));

// --- Controls. They work before the GPU is ready, and the first picture reads them ---

const press = (group: string, pressed?: Element) => {
  for (const button of document.querySelectorAll(`#${group} button`)) button.setAttribute('aria-pressed', String(button === pressed));
};
const buttonOf = (textContent: string, onclick: () => void) => Object.assign(document.createElement('button'), { textContent, onclick });
$('examples').append(...EXAMPLES.map(({ name }) => buttonOf(name, () => void openExample(name))));
$('pick').onclick = () => picker.click();
picker.onchange = () => {
  if (picker.files![0]) openFile(picker.files![0]);
  picker.value = ''; // or the same file could not be opened again
};
document.ondragover = (event) => event.preventDefault(); // or the browser opens the file
document.ondrop = (event) => {
  event.preventDefault();
  const file = event.dataTransfer?.files[0];
  if (file) openFile(file);
};
$('save').onclick = () => {
  const { name } = scene!;
  save().catch((error) => say(`${name} was not saved: ${messageOf(error)}`, true));
};
for (const button of document.querySelectorAll<HTMLButtonElement>('#details button')) {
  button.onclick = () => {
    press('details', button);
    convert();
  };
}
zUp.onchange = () => convert();
grid.onchange = () => pickGrids();
density.oninput = () => {
  sayDensity();
  redraw();
};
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
const moved = () => {
  if ($('note').textContent === READY) say('');
  redraw();
};
steer(canvas, () => camera, moved);
$('reset').onclick = () => {
  camera.reset();
  moved();
};
$('play').onclick = () => {
  const player = playerOf(scene!)!;
  if (player.isPlaying) player.pause();
  else player.play();
  showPlayer();
};
$('frame').oninput = () => {
  playerOf(scene!)!.seek($<HTMLInputElement>('frame').valueAsNumber);
  showPlayer();
};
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
    if (scene) playerOf(scene)?.pause();
    $('player').hidden = $('motion').hidden = true;
    say('The GPU stopped. Reload the page to go on.', true);
    isLost = true;
  });
  return (gpu = { device, renderer, loop });
}

/** The first grid that is drawn, the one after the last, and the first one of the colors of the fog, if there are any. Shaders see only one frame of a sequence. */
function pickedGrids(): { grids: [number, number]; colors?: number } {
  if (grid.value !== '') return { grids: [Number(grid.value), Number(grid.value) + 1] };
  const names = (scene!.playback?.sequence ?? scene!.stream)?.names ?? [''];
  // picovdb convert gives these names to the grids that it makes of one with colors. They have to be the last ones.
  const colors = names.length - 3;
  const isColored = colors > 0 && ['.r', '.g', '.b'].every((end, i) => names[colors + i].endsWith(end));
  return isColored ? { grids: [0, colors], colors } : { grids: [0, names.length] };
}
const has = (...kinds: Kind[]) => (grid.value === '' ? scene!.grids : [scene!.grids[Number(grid.value)]]).some((grid) => kinds.includes(Kind.cases[grid.kind]));

function pictureOf(renderer: Renderer, context: GPUCanvasContext): Picture {
  /** Sets up a picture with some pixels for each pixel of the page. */
  const look = (ratio: number) => {
    const { clientWidth, clientHeight } = canvas;
    // Fog has no sharp edges, and is too slow for all the pixels of a sharp screen.
    const sharpest = Math.min(has('density') ? 1 : devicePixelRatio, Math.sqrt(MOST_PIXELS / (clientWidth * clientHeight)));
    const [width, height] = [clientWidth, clientHeight].map((v) => Math.max(1, Math.floor(v * Math.min(ratio, sharpest))));
    const { min, max } = boxOf(scene!);
    const { playback, stream } = scene!;
    const depth = playback?.fire ? SMOKE_DEPTH / playback.sequence.largestValues[0] : FOG_DEPTH;
    const extinction = (depth * 2 ** density.valueAsNumber) / Math.max(...max.map((v, a) => v - min[a]));
    const turn = (light.valueAsNumber * Math.PI) / 180;
    const toKey = [Math.cos(LIGHT_HEIGHT) * Math.sin(turn), Math.sin(LIGHT_HEIGHT), Math.cos(LIGHT_HEIGHT) * Math.cos(turn)];
    const show = document.querySelector<HTMLElement>('#shows [aria-pressed=true]')!.dataset.show as View['show'];
    const { grids: [first, end], colors } = pickedGrids();
    renderer.setView(width, height, { ...camera.view(width, height), floor: scene!.ground ? -1e9 : min[1], extinction, toKey, show, grids: [first, end], colors });
    // What the still picture needs, or each frame that moves would take back what it asked for.
    const view = camera.view(clientWidth * sharpest, clientHeight * sharpest);
    stream?.update(scene!.grids.map((_, grid) => ({ ...view, grid })).slice(first, colors ? colors + 3 : end));
  };
  const show = () => {
    // A new size clears the canvas, so it has to wait until there is something to show.
    if (canvas.width !== renderer.width) canvas.width = renderer.width;
    if (canvas.height !== renderer.height) canvas.height = renderer.height;
    renderer.show(context.getCurrentTexture());
  };
  return {
    // A figure that plays never rests, so with fewer pixels it would never be sharp. It would not
    // gain much either: half the ratio, which is a quarter of the pixels, still takes half as long.
    get leastRatio() {
      return scene!.figure ? 1 : 0.25;
    },
    get sections(): Section[] {
      return [...(has('distance', 'height') ? ['surface' as const] : []), ...(has('density') ? ['fog' as const] : []), 'light'];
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

const addressOf = (file: string) => `models/${encodeURIComponent(file)}`;

/** Opens an example, by its name or its file, or another file next to them. */
function openExample(name: string): Promise<void> {
  stl = null;
  const example = EXAMPLES.find((example) => example.name === name) ?? EXAMPLES.find(({ file }) => file === name) ?? { name, file: name };
  return open(example.name, example);
}

/** Opens a file of the device. */
function openFile(file: File): void {
  const type = file.name.split('.').pop()!.toLowerCase();
  if (type !== 'pvdb' && type !== 'stl') return say(`${file.name} is not a .pvdb or .stl file.`, true);
  stl = type === 'stl' ? file : null;
  if (stl) convert();
  else void open(file.name, file);
}

/** Makes a .pvdb file of the mesh in a worker, and opens it. */
function convert(): void {
  if (!stl) return;
  const across = Number(document.querySelector<HTMLElement>('#details [aria-pressed=true]')!.dataset.across);
  const job = { stl, across, isZUp: zUp.checked };
  begin(`Converting ${stl.name}`);
  const { name } = stl;
  worker = new Worker('convert.js', { type: 'module' });
  worker.onmessage = ({ data }: MessageEvent<Result>) => {
    if ('error' in data) fail(`${name} did not convert: ${data.error}`);
    else void open(name, new Blob([data.bytes]), { ...job, voxel: data.voxel });
  };
  worker.onerror = () => fail(`${name} did not convert.`);
  worker.postMessage(job satisfies Job);
}

/** Drops what is still on its way, for something else. */
function begin(text: string): number {
  worker?.terminate(); // with its memory
  $('mesh').hidden = !stl;
  say(text);
  return ++asked;
}

/** Says why something else is not drawn. The controls go back to the mesh that still is. */
function fail(text: string): void {
  worker?.terminate();
  const mesh = scene?.file?.mesh;
  if (mesh) {
    stl = mesh.stl;
    zUp.checked = mesh.isZUp;
    press('details', document.querySelector(`#details [data-across="${mesh.across}"]`)!);
  }
  $('mesh').hidden = !stl;
  say(text, true);
}

async function open(name: string, source: Source, mesh?: Mesh): Promise<void> {
  const turn = begin(`Loading ${name}`);
  await starting;
  const trouble = `Parts of ${name} did not load.`;
  let opened: Opened;
  try {
    const range = source instanceof Blob ? async (offset: number, size: number) => new Uint8Array(await source.slice(offset, offset + size).arrayBuffer()) : urlRange(addressOf(source.file));
    const { grids } = await readHead(range);
    if (grids.every(({ levels }) => levels.every(({ uppers }) => uppers.length === 0))) throw new Error('it is empty');
    const isSequence = framesOf(grids.map(({ name }) => name)).length > 1;
    opened = await (!(source instanceof Blob) && (source.bones || source.isWobbly) ? openFigure(source) : (isSequence ? openSequence : openStream)(range, {
      onload: () => {
        if (!scene) return; // the next frames of a sequence can arrive before there is a scene
        showFacts();
        if (scene.playback) scene.playback.player.loaded();
        else redraw(true);
        if ($('note').textContent === trouble) say(''); // if one still fails, the next try says so
      },
      onerror: (error) => {
        console.error(error);
        if (turn === asked) say(trouble, true); // it tries again
      },
    }));
  } catch (error) {
    if (turn === asked) fail(`${name} did not open: ${messageOf(error)}`);
    return;
  }
  if (turn !== asked || isLost) return destroy(opened);
  if (source instanceof Blob) query.delete('model');
  else query.set('model', source.name);
  history.replaceState(null, '', `?${query}`);
  const last = scene?.file?.mesh;
  const isSameMesh = mesh !== undefined && last?.stl === mesh.stl && last.isZUp === mesh.isZUp;
  setScene({ ...opened, name, file: { source, mesh } }, isSameMesh ? 'scaled' : 'new');
}

/** What a file is drawn with. */
type Opened = Omit<Scene, 'name' | 'file'>;
type Events = Pick<StreamOptions, 'onload' | 'onerror'>;

async function openStream(range: ReadRange, events: Events): Promise<Opened> {
  const stream = await PicoVDBStream.open(gpu!.device, range, { budget, ...events });
  try {
    const ground = Kind.cases[stream.grids[0].kind] === 'height' ? await gpu!.renderer.ground() : undefined;
    return { buffers: Object.values(stream.buffers), textures: stream.textures, grids: stream.grids.slice(0, stream.names.length), stream, ground };
  } catch (error) {
    stream.destroy();
    throw error;
  }
}

/** Opens a sequence and its player. One with the grids density and flame is drawn as fire. */
async function openSequence(range: ReadRange, events: Events): Promise<Opened> {
  const sequence = await PicoVDBSequence.open(gpu!.device, range, events);
  const player = new Player(sequence, showFrame);
  try {
    const fire = String(sequence.names) === 'density,flame' ? await createFire(gpu!.renderer, sequence) : undefined;
    return { grids: sequence.grids, buffers: Object.values(sequence.buffers), textures: sequence.textures, playback: { sequence, player, fire } };
  } catch (error) {
    sequence.destroy();
    throw error;
  }
}

/** Opens a model that bends, and a player for its first clip. */
async function openFigure({ file: name, bones }: Example): Promise<Opened> {
  // Another example streams the file without bones. `read` says why that needs no-store.
  const [file, response] = await Promise.all([fetchPicoVDB(addressOf(name), { cache: bones ? 'default' : 'no-store' }), bones ? fetch(addressOf(bones)) : null]);
  if (response && !response.ok) throw new Error(`the server answered ${response.status} for its bones`);
  const grids = file.grids.slice(0, 1);
  const rest = boxOf({ grids });
  const skinned = response && readGlb(await response.arrayBuffer());
  const motions: Motions = skinned ? { ...skinned, box: boxOfClips(skinned, rest) } : wobble(rest);
  const buffers = [gridBytes(file.grids), file.roots, file.uppers, file.lowers, file.leaves, file.values].map((array) => uploadBuffer(gpu!.device, array));
  const textures = PicoVDBTextures.fromFile(gpu!.device, buffers, file);
  const drawing = await createFigure(gpu!.renderer, file, buffers, textures, motions);
  const { clips, box } = motions;
  const player = new Player({
    get frameCount() {
      return Math.round(figure.clip.duration * FIGURE_RATE);
    },
    show(frame) {
      drawing.pose(figure.clip, frame / FIGURE_RATE);
      return true;
    },
  }, showFrame, { rate: FIGURE_RATE, isSkipping: true });
  const figure = { drawing, clips, clip: clips[0], box, player };
  drawing.pose(figure.clip, 0);
  return { grids, buffers, textures, figure };
}

/** Shows another clip. The figure stays as far through its step as it was. */
function pickClip(clip: Motion): void {
  const figure = scene!.figure!;
  const { player } = figure;
  const { isPlaying } = player;
  const share = player.frame / player.frameCount;
  figure.clip = clip;
  player.seek(Math.floor(share * player.frameCount));
  if (isPlaying) player.play();
  showPlayer();
}

/** Draws the frame that a player went to. */
function showFrame(): void {
  $<HTMLInputElement>('frame').value = String(playerOf(scene!)!.frame);
  redraw();
}

/** Stops the player, and frees the GPU memory. */
function destroy({ stream, playback, figure, buffers, textures }: Opened): void {
  playerOf({ playback, figure })?.pause();
  playback?.fire?.destroy?.();
  figure?.drawing.destroy();
  // The stream and the sequence free the same buffers and textures. A second time does nothing.
  stream?.destroy();
  playback?.sequence.destroy();
  buffers.forEach((buffer) => buffer.destroy());
  textures.destroy();
}

/** Reads all of the file that is drawn. */
async function read(): Promise<Blob> {
  if (!scene?.file) throw new Error('No file is open.');
  const { source } = scene.file;
  if (source instanceof Blob) return source;
  // Without this, Chrome mixes the answer up with those to the stream, which asks for ranges of the same file.
  const response = await fetch(addressOf(source.file), { cache: 'no-store' });
  if (!response.ok) throw new Error(`the server answered ${response.status}`);
  return response.blob();
}

/** Lets the browser save what is drawn. */
async function save(): Promise<void> {
  const { name, model } = scene!;
  const link = document.createElement('a');
  link.href = URL.createObjectURL(model ? new Blob([modelFile(model)]) : await read());
  link.download = `${name.replace(/\.\w+$/, '')}.pvdb`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 60_000); // the browser reads it after the click
}

function modelFile(model: Model): Uint8Array<ArrayBuffer> {
  using saver = new Saver(model.ex);
  return saver.save({ model });
}

/** Draws something else from now on. The camera stays where it is for the same model, and keeps its view of one with more or fewer voxels. */
function setScene(next: Scene, place: 'new' | 'same' | 'scaled'): void {
  if (scene) destroy(scene);
  scene = next;
  const { playback, figure, ground } = next;
  gpu!.renderer.setGrids(next.buffers, next.textures, playback?.fire ?? figure?.drawing ?? ground);
  const { min, max } = boxOf(next);
  if (place === 'new') {
    camera.release();
    camera = next.ground ? overGround : orbit;
    const { controls, label } = next.ground ? GROUND_HINT : MODEL_HINT;
    $('controls').textContent = controls;
    canvas.ariaLabel = label;
    camera.fit(min, max, canvas.clientWidth / canvas.clientHeight);
    density.value = '0';
    sayDensity();
  } else if (place === 'scaled') camera.scale(min, max);
  press('examples', $('examples').children[EXAMPLES.findIndex((example) => example === next.file?.source)]);
  $<HTMLButtonElement>('save').disabled = false;
  const names = next.stream?.names ?? [];
  grid.replaceChildren(new Option('All', ''), ...names.map((name, i) => new Option(name || `Grid ${i + 1}`, String(i))));
  $('grids').hidden = names.length < 2;
  $('clips').replaceChildren(...(figure?.clips ?? []).map((clip) => buttonOf(clip.name, () => pickClip(clip))));
  showFacts();
  if (!matchMedia('(prefers-reduced-motion: reduce)').matches) playerOf(next)?.play();
  showPlayer();
  if (place !== 'same') say(READY);
  pickGrids();
}

/** Draws what is picked in the list of grids from now on. */
function pickGrids(): void {
  $('fog').hidden = !has('density');
  for (const id of ['time', 'rate', 'sections']) $(id).textContent = ''; // they are of the last picture
  gpu!.loop.always = always.checked;
}

/** The slider holds a power of 2, which says nothing to a screen reader. */
function sayDensity(): void {
  density.ariaValueText = `${Math.round(100 * 2 ** density.valueAsNumber)}%`;
}

/** The box around what is drawn. The values of a solid reach a little further than its surface. */
function boxOf({ grids, figure }: Pick<Scene, 'grids' | 'figure'>): Box {
  if (figure) return figure.box;
  const bands = grids.map(({ kind, outside }) => (Kind.cases[kind] === 'distance' ? outside : 0));
  return {
    min: [0, 1, 2].map((a) => Math.min(...grids.map(({ boundsMin }, i) => boundsMin[a] + bands[i]))),
    max: [0, 1, 2].map((a) => Math.max(...grids.map(({ boundsMax }, i) => boundsMax[a] - bands[i]))),
  };
}

/** Shows the controls of what plays, or hides them if nothing does. */
function showPlayer(): void {
  const { playback, figure } = scene!;
  const player = playerOf(scene!);
  $('player').hidden = !player;
  $('motion').hidden = !figure || figure.clips.length < 2;
  press('clips', figure && $('clips').children[figure.clips.indexOf(figure.clip)]);
  // fire.wgsl can't show levels, and figure.wgsl counts no steps.
  const shows = (name: string) => document.querySelector<HTMLButtonElement>(`#shows [data-show=${name}]`)!;
  for (const [button, isMissing] of [[shows('levels'), !!playback?.fire], [shows('steps'), !!figure]] as const) {
    button.disabled = isMissing;
    if (isMissing && button.ariaPressed === 'true') shows('light').click();
  }
  if (!player) return;
  $('play').textContent = player.isPlaying ? 'Pause' : 'Play';
  const frame = $<HTMLInputElement>('frame');
  frame.max = String(player.frameCount - 1);
  frame.value = String(player.frame);
}

function showFacts(): void {
  const { name, grids, file, stream, playback, buffers, textures } = scene!;
  const min = [0, 1, 2].map((a) => Math.min(...grids.map(({ boundsMin }) => boundsMin[a])));
  const size = [0, 1, 2].map((a) => Math.max(...grids.map(({ boundsMax }) => boundsMax[a])) - min[a] + 1);
  const megabytes = (bytes: number) => (bytes / 1e6).toFixed(1);
  $('name').textContent = name;
  $('size').textContent = `${size.join(' × ')} voxels${file?.mesh ? `, each ${Number(file.mesh.voxel.toPrecision(3))} units wide` : ''}${playback ? `, ${playback.sequence.frameCount} frames` : ''}`;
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
  setScene({ name: 'Edited', buffers, textures, grids: [Grid.read(new Reader(model.array(0)), 0)], model }, isSamePlace ? 'same' : 'new');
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

await openExample(query.get('model') || EXAMPLES[0].name);

addConsole(gpu!.device, {
  get model() {
    return scene?.model;
  },
  async read(ready) {
    const [turn, from] = [asked, scene];
    const bytes = new Uint8Array(await (await read()).arrayBuffer());
    await ready;
    if (turn !== asked || from !== scene) throw new Error('the model changed while it was loading');
    return { bytes, name: grid.value === '' ? undefined : from!.stream!.names[Number(grid.value)] };
  },
  show(model, isSamePlace) {
    showModel(model, isSamePlace);
    stl = null;
    begin(READY);
  },
});
