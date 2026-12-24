// WGSL shader sources as strings.

import structsWgsl from '../wgsl/gen/gpu.wgsl' with { type: 'text' };
import libraryWgsl from '../wgsl/picovdb.wgsl' with { type: 'text' };
import walkWgsl from '../wgsl/walk.wgsl' with { type: 'text' };
import walkBricksWgsl from '../wgsl/walk_bricks.wgsl' with { type: 'text' };

/** The structs of the arrays, and the functions that read them. */
export const picovdbWgsl = structsWgsl + libraryWgsl + walkWgsl;

/** The same functions, with rays that go through the textures of PicoVDBBricks. */
export const picovdbBricksWgsl = structsWgsl + libraryWgsl + walkBricksWgsl;
