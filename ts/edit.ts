// Edits models on the CPU, through the Zig library as a wasm module.
//
//   import { Editor } from './edit.ts';
//   const editor = await Editor.load();
//   using model = editor.open(bytes);
//   model.stroke({ kind: 'carve' }, [{ from, to, radius: 12 }]); // once per frame
//   model.endStroke();
//   model.undo();
//
// A model is in the arrays that the shaders bind. Copy what changed before a
// frame is drawn:
//
//   for (const { array, size, offset, bytes } of model.takeChanges()) {
//     if (buffers[array].size < size) buffers[array] = createBuffer(size);
//     device.queue.writeBuffer(buffers[array], offset, bytes);
//   }

import type { Format } from './picovdb.ts';
import { VALUE_KEEP, VALUE_TYPES, check, instantiate, stage, type Exports } from './wasm.ts';

type Vec3 = [number, number, number];

/** The arrays of a model by number. Those of further channels follow. */
export const ARRAYS = ['grids', 'roots', 'uppers', 'lowers', 'leaves', 'values'] as const;

const BRUSHES = ['add', 'carve', 'paint', 'smooth', 'move'] as const;

export interface Brush {
  kind: (typeof BRUSHES)[number];
  /**
   * sRGB from 0 to 1, and how much the paint covers: what a paint brush paints,
   * and the paint of new surface that add and carve make. They leave it bare by
   * default. The others keep the paint that is there, and a move brush takes
   * it along.
   */
  color?: [number, number, number, number];
  /**
   * How much a smooth brush does in one call, or how much of the way the
   * surface goes with a move brush, from 0 to 1. The default is 1.
   */
  strength?: number;
}

/** A ball, or one moved from one point to another, in voxels. */
export interface Dab {
  from: Vec3;
  to?: Vec3;
  radius: number;
}

/** Where a ray meets the surface of a model. */
export interface Hit {
  /** Along the ray, in voxels. */
  distance: number;
  /** The voxel whose cell the surface passes through there. */
  voxel: Vec3;
  /** Its index among the surface voxels, for the colors and the channels. */
  surface: number;
  /** Out of the surface, with a length of 1. */
  normal: Vec3;
}

/**
 * Numbers of strokes, 1 for the first one that changes a model. So
 * `current - oldest` can be undone, and `newest - current` redone.
 */
export interface History {
  /** The last one that can't be undone any more, or 0. The undo limit raises it. */
  oldest: number;
  /** The last one that is done. A stroke that changes nothing leaves it as it was. */
  current: number;
  /** The last one that can be redone. */
  newest: number;
}

/** Part of an array that changed. */
export interface Change {
  /** Its number, as in ARRAYS. */
  array: number;
  /** The bytes of the whole array. All of it is a change when it grew. */
  size: number;
  offset: number;
  /** The new bytes, in the memory of the library. The next call may move them. */
  bytes: Uint8Array<ArrayBuffer>;
}

/** Holds models in one memory, so that they can be saved together. */
export class Editor {
  private readonly ex: Exports;

  private constructor(ex: Exports) {
    this.ex = ex;
  }

  static async load(): Promise<Editor> {
    return new Editor(await instantiate());
  }

  /** A model with nothing in it. halfWidth is that of the narrow band, in voxels. */
  create({ halfWidth = 3, format = 'u16' }: { halfWidth?: number; format?: Format } = {}): Model {
    return new Model(this.ex, (out) => check(this.ex, 'create', this.ex.picovdb_model_create(halfWidth, VALUE_TYPES.indexOf(format), out)));
  }

  /**
   * Opens a grid of a file by its name, or the first one. The model keeps the
   * format of its values, or stores them in another one from then on. Open 'u8'
   * as 'u16' to sculpt: a gentle smooth brush does less than a step of 8 bits.
   */
  open(file: Uint8Array, { name, format }: { name?: string; format?: Format } = {}): Model {
    using memory = new Staged(this.ex);
    const ptr = memory.bytes(file);
    const namePtr = name === undefined ? 0 : memory.string(name);
    const valueType = format === undefined ? VALUE_KEEP : VALUE_TYPES.indexOf(format);
    return new Model(this.ex, (out) => check(this.ex, 'open', this.ex.picovdb_model_open(ptr, file.length, namePtr, valueType, out)));
  }

  /** Writes models of this editor to one file, by name. maxLevels limits the coarser levels of each. */
  save(models: Record<string, Model>, options: SaveOptions = {}): Uint8Array<ArrayBuffer> {
    using saver = this.saver();
    return saver.save(models, options);
  }

  /** For an app that saves its models again and again. */
  saver(): Saver {
    return new Saver(this.ex);
  }
}

export interface SaveOptions {
  maxLevels?: number;
}

/**
 * Saves models of an editor again and again. It keeps its last file, and takes
 * the parts that are the same from there. Free it after use.
 */
export class Saver {
  private readonly ex: Exports;
  private pointer: number;

  /** @internal */
  constructor(ex: Exports) {
    using memory = new Staged(ex);
    const out = memory.words([0]);
    check(ex, 'saver', ex.picovdb_saver_create(out));
    this.ex = ex;
    this.pointer = new Uint32Array(ex.memory.buffer, out, 1)[0];
  }

  save(models: Record<string, Model>, { maxLevels = Infinity }: SaveOptions = {}): Uint8Array<ArrayBuffer> {
    if (!this.pointer) throw new Error('the saver was freed');
    using memory = new Staged(this.ex);
    const own = Object.values(models);
    if (own.some((model) => model.ex !== this.ex)) throw new Error('a model of another editor');
    const pointers = memory.words(own.map((model) => model.ptr));
    const names = memory.words(Object.keys(models).map((name) => memory.string(name)));
    check(this.ex, 'save', this.ex.picovdb_saver_copy(this.pointer, pointers, names, own.length, Math.min(maxLevels, 0xffffffff)));
    const out = memory.words([0, 0]);
    check(this.ex, 'save', this.ex.picovdb_saver_write(this.pointer, out, out + 4));
    const [ptr, len] = new Uint32Array(this.ex.memory.buffer, out, 2);
    return new Uint8Array(this.ex.memory.buffer, ptr, len).slice();
  }

  free(): void {
    this.ex.picovdb_saver_free(this.pointer);
    this.pointer = 0;
  }

  [Symbol.dispose](): void {
    this.free();
  }
}

/** One grid of distances. A call that throws leaves it as it was. */
export class Model {
  /** @internal */
  readonly ex: Exports;
  private pointer: number;

  /** @internal */
  constructor(ex: Exports, make: (out: number) => void) {
    using memory = new Staged(ex);
    const out = memory.words([0]);
    make(out);
    this.ex = ex;
    this.pointer = new Uint32Array(ex.memory.buffer, out, 1)[0];
  }

  /** @internal */
  get ptr(): number {
    if (!this.pointer) throw new Error('the model was freed');
    return this.pointer;
  }

  /**
   * Applies a brush along some dabs, which act as one shape together. A move
   * brush takes them one after the other: give it the way since the last call,
   * which can be at most 256 times the radius. All calls until endStroke are
   * one step to undo. End a stroke when the hand lifts, as a move brush
   * remembers its way until then.
   */
  stroke(brush: Brush, dabs: Dab[]): void {
    using memory = new Staged(this.ex);
    const color = (brush.color ?? [0, 0, 0, 0]).map((v) => Math.round(Math.min(Math.max(v, 0), 1) * 255));
    const strength = new Uint8Array(new Float32Array([brush.strength ?? 1]).buffer);
    const brushPtr = memory.bytes(new Uint8Array([BRUSHES.indexOf(brush.kind), 0, 0, 0, ...color, ...strength]));
    const dabsPtr = memory.bytes(new Uint8Array(new Float32Array(dabs.flatMap(({ from, to, radius }) => [...from, ...(to ?? from), radius])).buffer));
    check(this.ex, 'stroke', this.ex.picovdb_stroke(this.ptr, brushPtr, dabsPtr, dabs.length));
  }

  endStroke(): void {
    this.ex.picovdb_stroke_end(this.ptr);
  }

  /**
   * Finds the first surface along a ray, such as what is under the pointer, or
   * null. The direction can have any length but 0. A brush that adds should
   * follow the surface from before its stroke, or it climbs up what it adds. A
   * ray that starts behind the surface hits where it comes to it.
   */
  trace(origin: Vec3, direction: Vec3, { maxDistance = Infinity, beforeStroke = false }: { maxDistance?: number; beforeStroke?: boolean } = {}): Hit | null {
    using memory = new Staged(this.ex);
    const ray = memory.bytes(new Uint8Array(new Float32Array([...origin, ...direction]).buffer));
    const out = memory.words(new Array(8).fill(0));
    if (check(this.ex, 'trace', this.ex.picovdb_trace(this.ptr, ray, ray + 12, maxDistance, beforeStroke ? 1 : 0, out)) === 0) return null;
    const floats = new Float32Array(this.ex.memory.buffer, out, 8);
    const [, x, y, z, surface] = new Int32Array(this.ex.memory.buffer, out, 8);
    return { distance: floats[0], voxel: [x, y, z], surface: surface >>> 0, normal: [...floats.subarray(5)] as Vec3 };
  }

  /** Returns false if there is nothing to undo. */
  undo(): boolean {
    return check(this.ex, 'undo', this.ex.picovdb_undo(this.ptr)) === 1;
  }

  /** Returns false if there is nothing to redo. */
  redo(): boolean {
    return check(this.ex, 'redo', this.ex.picovdb_redo(this.ptr)) === 1;
  }

  history(): History {
    using memory = new Staged(this.ex);
    const out = memory.words([0, 0, 0]);
    this.ex.picovdb_get_history(this.ptr, out);
    const [oldest, current, newest] = new Uint32Array(this.ex.memory.buffer, out, 3);
    return { oldest, current, newest };
  }

  /** Sets the most bytes that steps to undo may take. The oldest go first. It is 64 MiB to begin with. */
  setUndoLimit(bytes: number): void {
    this.ex.picovdb_set_undo_limit(this.ptr, Math.min(bytes, 0xffffffff));
  }

  /**
   * Lets arrays that are nearly full grow. Call it between strokes, when there
   * is time: an array that is full grows in the middle of one, and all of it
   * has to be sent to the GPU again. Returns false if all have enough room.
   */
  makeRoom(): boolean {
    return check(this.ex, 'make room', this.ex.picovdb_make_room(this.ptr)) === 1;
  }

  /**
   * Finds the channel of surface voxels with a name, or adds it, and returns
   * the number of its array. New surface gets the bytes in fill.
   */
  channel(name: string, format: Format, components: number, fill: Uint8Array): number {
    using memory = new Staged(this.ex);
    const out = memory.words([0]);
    const size = { u8: 1, u16: 2, f16: 2, f32: 4 }[format] * components;
    if (fill.length !== size) throw new Error(`fill has ${fill.length} bytes, not ${size}`);
    check(this.ex, 'channel', this.ex.picovdb_channel(this.ptr, memory.string(name), VALUE_TYPES.indexOf(format), components, memory.bytes(fill), out));
    return new Uint32Array(this.ex.memory.buffer, out, 1)[0];
  }

  /** The bytes of an array, in the memory of the library. The next call may move them. */
  array(array: number): Uint8Array<ArrayBuffer> {
    const [ptr, size] = this.locate(array);
    return new Uint8Array(this.ex.memory.buffer as ArrayBuffer, ptr, size);
  }

  /** What changed in the arrays since the last call. At first that is all of them. */
  takeChanges(): Change[] {
    const ranges = this.take(3, (out, capacity) => this.ex.picovdb_take_changes(this.ptr, out, capacity));
    const places = new Map(ranges.map(([array]) => [array, this.locate(array)]));
    // Nothing moves from here on.
    return ranges.map(([array, offset, length]) => {
      const [ptr, size] = places.get(array)!;
      return { array, size, offset, bytes: new Uint8Array(this.ex.memory.buffer as ArrayBuffer, ptr + offset, length) };
    });
  }

  /** The 128³ regions whose shape changed since the last call, by their first voxels. */
  takeChangedRegions(): Vec3[] {
    return this.take(3, (out, capacity) => this.ex.picovdb_take_changed_regions(this.ptr, out, capacity)).map((v) => v.map((n) => n | 0) as Vec3);
  }

  /** Gives back the memory of the model. */
  free(): void {
    if (this.pointer) this.ex.picovdb_model_free(this.pointer);
    this.pointer = 0;
  }

  [Symbol.dispose](): void {
    this.free();
  }

  /** Where an array is, and how many bytes it has. */
  private locate(array: number): [number, number] {
    using memory = new Staged(this.ex);
    const out = memory.words([0]);
    const ptr = this.ex.picovdb_get_array(this.ptr, array, out) >>> 0;
    if (!ptr) throw new Error(`there is no array ${array}`);
    return [ptr, new Uint32Array(this.ex.memory.buffer, out, 1)[0]];
  }

  /** Records of some words each, from a call that is made until it has no more. */
  private take(words: number, call: (out: number, capacity: number) => number): number[][] {
    using memory = new Staged(this.ex);
    const capacity = 256;
    const out = memory.words(new Array(capacity * words).fill(0));
    const records: number[][] = [];
    while (true) {
      const count = call(out, capacity);
      const read = new Uint32Array(this.ex.memory.buffer, out, count * words);
      for (let i = 0; i < count; i++) records.push([...read.subarray(i * words, (i + 1) * words)]);
      if (count < capacity) return records;
    }
  }
}

/** What a call reads and writes in the memory of the library. */
class Staged {
  private readonly ex: Exports;
  private readonly runs: [number, number][] = [];

  constructor(ex: Exports) {
    this.ex = ex;
  }

  bytes(bytes: Uint8Array): number {
    const ptr = stage(this.ex, bytes);
    this.runs.push([ptr, bytes.length]);
    return ptr;
  }

  words(words: number[]): number {
    return this.bytes(new Uint8Array(new Uint32Array(words).buffer));
  }

  string(text: string): number {
    if (text.includes('\0')) throw new Error(`${JSON.stringify(text)} has a zero in it`);
    return this.bytes(new TextEncoder().encode(`${text}\0`));
  }

  [Symbol.dispose](): void {
    for (const [ptr, length] of this.runs) this.ex.picovdb_free(ptr, length);
  }
}
