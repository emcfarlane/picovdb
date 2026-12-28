// WGSL shader sources as strings.

import structsWgsl from '../wgsl/gen/gpu.wgsl' with { type: 'text' };
import cageWgsl from '../wgsl/cage.wgsl' with { type: 'text' };
import heightsWgsl from '../wgsl/heights.wgsl' with { type: 'text' };
import libraryWgsl from '../wgsl/picovdb.wgsl' with { type: 'text' };

/**
 * The structs of the arrays, and the functions that read them. A shader that includes it
 * declares the arrays, the textures and the sampler, as at the start of wgsl/picovdb.wgsl.
 */
export const picovdbWgsl = structsWgsl + libraryWgsl;

/**
 * The functions that draw a model that bends, with a `PicoVDBCage`. Put it after `picovdbWgsl`. The
 * shader that includes it also declares `picovdb_cage` and `picovdb_cage_points`, as at the start of
 * wgsl/cage.wgsl.
 */
export const picovdbCageWgsl = cageWgsl;

/**
 * The functions that draw heights. Put it after `picovdbWgsl`. The shader that includes it also
 * declares `picovdb_heights` and `picovdb_tops`, as at the start of wgsl/heights.wgsl.
 */
export const picovdbHeightsWgsl = heightsWgsl;
