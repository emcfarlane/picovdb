// The Zig library as a wasm module (src/c_api.zig). `zig build wasm` makes it,
// as zig-out/wasm/picovdb.wasm. The STL import and the editor use it.

import type { Format } from './picovdb.ts';

const ABI_VERSION = 10;

/** picovdb_value_type, in order. */
export const VALUE_TYPES: Format[] = ['f32', 'u8', 'u16', 'f16'];
export const VALUE_KEEP = 0xffffffff;

/** The functions of include/picovdb.h. Pointers are byte offsets in the memory. */
export interface Exports {
  memory: WebAssembly.Memory;
  picovdb_abi_version(): number;
  picovdb_alloc(len: number): number;
  picovdb_free(ptr: number, len: number): void;
  picovdb_error_string(code: number): number;
  picovdb_stl_info(stl: number, len: number, out: number): number;
  picovdb_stl_to_grid(stl: number, len: number, opts: number, out: number): number;
  picovdb_model_open(file: number, len: number, name: number, valueType: number, out: number): number;
  picovdb_model_create(halfWidth: number, valueType: number, out: number): number;
  picovdb_model_free(model: number): void;
  picovdb_saver_create(out: number): number;
  picovdb_saver_free(saver: number): void;
  picovdb_saver_copy(saver: number, models: number, names: number, count: number, maxLevels: number): number;
  picovdb_saver_write(saver: number, out: number, outLen: number): number;
  picovdb_stroke(model: number, brush: number, dabs: number, count: number): number;
  picovdb_stroke_end(model: number): void;
  picovdb_trace(model: number, origin: number, direction: number, maxDistance: number, when: number, out: number): number;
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

/** An instance with its own memory, which goes when nothing refers to it. */
export async function instantiate(): Promise<Exports> {
  const instance = await WebAssembly.instantiate(await initWasm(), {});
  const ex = instance.exports as unknown as Exports;
  const abi = ex.picovdb_abi_version();
  if (abi !== ABI_VERSION) throw new Error(`PicoVDB wasm has ABI version ${abi}, expected ${ABI_VERSION}`);
  return ex;
}

/** Copies bytes into the memory. Free them with picovdb_free. */
export function stage(ex: Exports, bytes: Uint8Array): number {
  const ptr = ex.picovdb_alloc(bytes.length) >>> 0;
  if (!ptr) throw new Error('wasm allocation failed');
  new Uint8Array(ex.memory.buffer).set(bytes, ptr);
  return ptr;
}

/** Throws if a call returned an error, and gives back what it returned. */
export function check(ex: Exports, what: string, code: number): number {
  if (code >= 0) return code;
  const text = new Uint8Array(ex.memory.buffer, ex.picovdb_error_string(code));
  throw new Error(`${what} failed (${code}): ${new TextDecoder().decode(text.subarray(0, text.indexOf(0)))}`);
}
