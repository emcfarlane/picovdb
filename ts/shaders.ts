// WGSL shader sources as strings.

import structsWgsl from '../wgsl/gen/gpu.wgsl' with { type: 'text' };
import cageWgsl from '../wgsl/cage.wgsl' with { type: 'text' };
import libraryWgsl from '../wgsl/picovdb.wgsl' with { type: 'text' };

/**
 * The structs of the arrays, and the functions that read them. A shader that includes it
 * declares the arrays, the textures and the sampler, as at the start of wgsl/picovdb.wgsl.
 */
export const picovdbWgsl = structsWgsl + libraryWgsl;

/** The functions that draw a model which bends, for a PicoVDBCage. It goes after `picovdbWgsl`, and needs two more declarations. */
export const picovdbCageWgsl = cageWgsl;
