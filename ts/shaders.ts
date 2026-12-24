// WGSL shader sources as strings.

import structsWgsl from '../wgsl/gen/gpu.wgsl' with { type: 'text' };
import libraryWgsl from '../wgsl/picovdb.wgsl' with { type: 'text' };

/**
 * The structs of the arrays, and the functions that read them and trace rays. A shader that
 * includes it declares the arrays, textures and sampler that wgsl/picovdb.wgsl starts with.
 */
export const picovdbWgsl = structsWgsl + libraryWgsl;
