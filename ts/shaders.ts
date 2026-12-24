// WGSL shader sources as strings.

import structsWgsl from '../wgsl/gen/gpu.wgsl' with { type: 'text' };
import libraryWgsl from '../wgsl/picovdb.wgsl' with { type: 'text' };

/**
 * The structs of the arrays, and the functions that read them. A shader that includes it
 * declares the arrays, as wgsl/picovdb.wgsl does at its start. To trace surfaces, add
 * picovdbTraceWgsl from gpu/textures.ts.
 */
export const picovdbWgsl = structsWgsl + libraryWgsl;
