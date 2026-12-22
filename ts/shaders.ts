// WGSL shader sources as strings.

import structsWgsl from '../wgsl/gen/gpu.wgsl' with { type: 'text' };
import libraryWgsl from '../wgsl/picovdb.wgsl' with { type: 'text' };

/** The structs of the arrays, and the functions that read them. */
export const picovdbWgsl = structsWgsl + libraryWgsl;
