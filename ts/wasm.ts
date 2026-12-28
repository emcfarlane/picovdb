// The Zig library as a wasm module (src/c_api.zig). `zig build wasm` makes it,
// as zig-out/wasm/picovdb.wasm. The imports and the editor use it.

import type { Format } from './picovdb.ts';

// Safari before 27.3 has WebGPU, but not this symbol. Classes and `using` look for it.
(Symbol as { dispose?: symbol }).dispose ??= Symbol.for('Symbol.dispose');

const ABI_VERSION = 5;

/**
 * picovdb_value_type, in order.
 * @internal
 */
export const VALUE_TYPES: Format[] = ['f32', 'u8', 'u16', 'f16'];
/** @internal */
export const VALUE_KEEP = 0xffffffff;

const STOPPED = -11;

/**
 * The functions of include/picovdb.h. Pointers are byte offsets in the memory.
 * @internal
 */
export interface Exports {
  memory: WebAssembly.Memory;
  /** The function of the program that the running call uses, for runWith. */
  caller: { run: Callback | null; error: unknown };
  picovdb_abi_version(): number;
  picovdb_alloc(len: number): number;
  picovdb_free(ptr: number, len: number): void;
  picovdb_error_string(code: number): number;
  picovdb_stl_info(stl: number, len: number, out: number): number;
  picovdb_stl_to_grid(stl: number, len: number, opts: number, out: number): number;
  picovdb_heights_to_grid(heights: number, width: number, depth: number, opts: number, out: number): number;
  picovdb_heights_open(file: number, len: number, out: number): number;
  picovdb_heights_free(heights: number): void;
  picovdb_heights_get_array(heights: number, array: number, outLen: number): number;
  picovdb_heights_at(heights: number, x: number, z: number, outHeight: number, outSlopes: number): number;
  picovdb_model_open(file: number, len: number, name: number, valueType: number, out: number): number;
  picovdb_model_create(halfWidth: number, valueType: number, out: number): number;
  picovdb_model_copy(model: number, out: number): number;
  picovdb_model_free(model: number): void;
  picovdb_saver_create(out: number): number;
  picovdb_saver_free(saver: number): void;
  picovdb_saver_copy(saver: number, models: number, names: number, count: number, maxLevels: number): number;
  picovdb_saver_write(saver: number, out: number, outLen: number): number;
  picovdb_stroke(model: number, brush: number, dabs: number, count: number): number;
  picovdb_stroke_end(model: number): void;
  picovdb_combine(model: number, other: number, placement: number, op: number): number;
  picovdb_combine_shape(model: number, shape: number, color: number, op: number): number;
  picovdb_offset(model: number, amount: number): number;
  picovdb_fill_offset(model: number, amount: number, out: number): number;
  picovdb_fill_combine(model: number, other: number, placement: number, op: number, out: number): number;
  picovdb_fill_stl(stl: number, length: number, options: number, out: number): number;
  picovdb_fill_encode(fill: number, maxLevels: number, out: number): number;
  picovdb_fill_next(fill: number, most: number, out: number): number;
  picovdb_fill_put(fill: number, values: number): number;
  picovdb_fill_finish(fill: number): number;
  picovdb_fill_free(fill: number): void;
  picovdb_sphere(out: number, center: number, radius: number): void;
  picovdb_box(out: number, center: number, half: number, radius: number): void;
  picovdb_capsule(out: number, from: number, to: number, radius: number): void;
  picovdb_cylinder(out: number, from: number, to: number, radius: number): void;
  /** A shape that has the distances of runWith: (origin, step, out). */
  picovdb_browser_shape(out: number, min: number, max: number): void;
  /** Paints with the colors of runWith: (count, points, normals, out). */
  picovdb_browser_paint(model: number): number;
  picovdb_paint_color(model: number, color: number): number;
  picovdb_paint_image(model: number, pixels: number, width: number, height: number, size: number): number;
  picovdb_trace(model: number, origin: number, direction: number, maxDistance: number, when: number, out: number): number;
  picovdb_closest(model: number, point: number, maxDistance: number, out: number): number;
  picovdb_undo(model: number): number;
  picovdb_redo(model: number): number;
  picovdb_get_history(model: number, out: number): void;
  picovdb_set_undo_limit(model: number, bytes: number): void;
  picovdb_make_room(model: number): number;
  picovdb_channel(model: number, name: number, valueType: number, components: number, fill: number, outArray: number): number;
  picovdb_get_array(model: number, array: number, outLen: number): number;
  picovdb_take_changes(model: number, out: number, capacity: number): number;
  picovdb_take_changed_regions(model: number, out: number, capacity: number): number;
}

/** Takes numbers and pointers, and writes what it gives to the memory. */
type Callback = (...args: number[]) => void;

let modulePromise: Promise<WebAssembly.Module> | null = null;

/**
 * Compiles the wasm module. Optional: it loads from its default URL on first
 * use. Bundlers that don't resolve `new URL(..., import.meta.url)` should pass
 * wasmURL or wasmBinary.
 */
export function initWasm(options: { wasmURL?: string | URL; wasmBinary?: BufferSource } = {}): Promise<WebAssembly.Module> {
  if (modulePromise && !options.wasmBinary && !options.wasmURL) return modulePromise;
  const promise = options.wasmBinary
    ? WebAssembly.compile(options.wasmBinary)
    : compileFromURL(options.wasmURL ?? new URL('../zig-out/wasm/picovdb.wasm', import.meta.url));
  modulePromise = promise;
  // A failed load must not stick. The next call tries again.
  promise.catch(() => {
    if (modulePromise === promise) modulePromise = null;
  });
  return promise;
}

async function compileFromURL(url: string | URL): Promise<WebAssembly.Module> {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Failed to load the PicoVDB wasm from ${url}: ${response.status}`);
  // compileStreaming requires the application/wasm MIME type; fall back for
  // servers that don't send it.
  if ('compileStreaming' in WebAssembly && response.headers.get('Content-Type')?.includes('application/wasm')) {
    return WebAssembly.compileStreaming(response);
  }
  return WebAssembly.compile(await response.arrayBuffer());
}

/**
 * An instance with its own memory, which goes when nothing refers to it.
 * @internal
 */
export async function instantiate(): Promise<Exports> {
  const caller: Exports['caller'] = { run: null, error: undefined };
  // An error can't pass through the library, which would leave its edit half done.
  const run = (...args: number[]) => {
    try {
      caller.run!(...args);
      return 0;
    } catch (error) {
      caller.error = error;
      return 1;
    }
  };
  const instance = await WebAssembly.instantiate(await initWasm(), { env: { picovdb_distances: run, picovdb_colors: run } });
  const ex = { ...instance.exports, caller } as unknown as Exports;
  const abi = ex.picovdb_abi_version();
  if (abi !== ABI_VERSION) throw new Error(`PicoVDB wasm has ABI version ${abi}, expected ${ABI_VERSION}`);
  return ex;
}

/**
 * Copies bytes into the memory. Free them with picovdb_free.
 * @internal
 */
export function stage(ex: Exports, bytes: Uint8Array | Uint8ClampedArray): number {
  const ptr = ex.picovdb_alloc(bytes.length) >>> 0;
  if (!ptr) throw new Error('wasm allocation failed');
  if (bytes.length > 0) new Uint8Array(ex.memory.buffer).set(bytes, ptr); // the pointer to nothing is out of the memory
  return ptr;
}

/**
 * Throws if a call returned an error, and gives back what it returned.
 * @internal
 */
export function check(ex: Exports, what: string, code: number): number {
  if (code >= 0) return code;
  const text = new Uint8Array(ex.memory.buffer, ex.picovdb_error_string(code));
  throw new Error(`${what} failed (${code}): ${new TextDecoder().decode(text.subarray(0, text.indexOf(0)))}`);
}

/**
 * Makes a call that uses a function of the program. What that throws comes out of here.
 * @internal
 */
export function runWith(ex: Exports, run: Callback, call: () => number): number {
  ex.caller.run = run;
  try {
    const code = call();
    if (code === STOPPED) throw ex.caller.error;
    return code;
  } finally {
    ex.caller.run = null;
    ex.caller.error = undefined;
  }
}

/**
 * The functions of a shape and a paint run in the middle of an edit.
 * @internal
 */
export function checkIdle(ex: Exports): void {
  if (ex.caller.run) throw new Error("the function of a shape or a paint can't use its editor");
}

/**
 * What a call reads and writes in the memory of the library.
 * @internal
 */
export class Staged {
  private readonly ex: Exports;
  private readonly runs: [number, number][] = [];

  constructor(ex: Exports) {
    checkIdle(ex);
    this.ex = ex;
  }

  bytes(bytes: Uint8Array | Uint8ClampedArray): number {
    const ptr = stage(this.ex, bytes);
    this.runs.push([ptr, bytes.length]);
    return ptr;
  }

  words(words: number[]): number {
    return this.bytes(new Uint8Array(new Uint32Array(words).buffer));
  }

  floats(floats: number[]): number {
    return this.bytes(new Uint8Array(new Float32Array(floats).buffer));
  }

  string(text: string): number {
    if (text.includes('\0')) throw new Error(`${JSON.stringify(text)} has a zero in it`);
    return this.bytes(new TextEncoder().encode(`${text}\0`));
  }

  [Symbol.dispose](): void {
    for (const [ptr, length] of this.runs) this.ex.picovdb_free(ptr, length);
  }
}
