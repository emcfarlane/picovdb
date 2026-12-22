![WebGPU PicoVDB](bunny.png)

**[Live Demo →](https://emcfarlane.github.io/picovdb/demo/)**

# PicoVDB

Compact sparse volumetric data format optimized for WebGPU real-time rendering.

> [!WARNING]
> This project is under active development. The data format and API are subject to change.

## Overview

- **Small files.** The [bunny](http://graphics.stanford.edu/data/3Dscanrep/) is 67 MB as NanoVDB, 13.7 MB with
  `f32` distances, and 4.0 MB with `u8` distances
- **WebGPU-native** data layout with WGSL shader library
- **32-bit addressing** for better GPU compatibility
- **Fast traversal** with hierarchical raymarching (HDDA)

This repository includes, WGSL shader library, Typescript loader, GPU Modelling
API, converter from NanoVDB and STL files.

## How It Works

A volume is a tree of nodes with 32³, 16³, and 8³ slots. Each node has two
bits per slot, and only active voxels have a value. There are two layouts
of the same tree:

- **On the GPU**, the nodes and values are arrays of fixed size structs. A
  count next to every mask word finds a voxel's value with one bit count.
  Values are `u8`, `u16`, `f16`, or `f32`.
- **In a file**, there are only masks and values. Integers are stored as
  differences and every 128³ region is compressed on its own, so that a
  reader can fetch only the parts in view (the library loads whole files for
  now). Counts and offsets are worked out on loading.

Distances count in voxels. A file has no voxel size or world transform: the
scale and place of a volume belong to the scene that shows it.

[`laze/file.json`](laze/file.json) declares the file and
[`laze/gpu.json`](laze/gpu.json) declares the arrays, in
[laze](https://github.com/lazebuild/laze). The Zig, TypeScript, and WGSL structs are
generated from them.

## Usage

Load a file and make a buffer of each array:

```ts
import { fetchPicoVDB, gridBytes } from '@emcfarlane/picovdb';

const file = await fetchPicoVDB('bunny.pvdb');
const arrays = [gridBytes(file.grids), file.roots, file.uppers, file.lowers, file.leaves, file.values];
const buffers = arrays.map((array) => {
  const buffer = device.createBuffer({ size: array.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(buffer, 0, array);
  return buffer;
});
```

Then trace rays in a shader:

```wgsl
// Put `picovdbWgsl` from '@emcfarlane/picovdb/shaders' before your shader code.

@group(0) @binding(2) var<storage> picovdb_grids: array<PicoVDBGrid>;
@group(0) @binding(3) var<storage> picovdb_roots: array<PicoVDBRoot>;
@group(0) @binding(4) var<storage> picovdb_uppers: array<PicoVDBUpper>;
@group(0) @binding(5) var<storage> picovdb_lowers: array<PicoVDBLower>;
@group(0) @binding(6) var<storage> picovdb_leaves: array<PicoVDBLeaf>;
@group(0) @binding(7) var<storage> picovdb_buffer: array<u32>;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) global_id: vec3u) {
    // An accessor caches the path to the last leaf of one grid.
    var accessor: PicoVDBReadAccessor;
    picovdbReadAccessorInit(&accessor, 0u); // grid index

    // Walk the ray to the surface. Rays are in voxels. pixel_radius is the
    // width of a pixel per unit of distance: where a voxel is smaller than
    // a pixel, the hit skips the exact surface solve. Zero always solves.
    var distance: f32;
    var normal: vec3f; // not normalized
    var iterations: u32;
    let hit = picovdbHDDAZeroCrossing(
        &accessor, ray_origin, t_near, ray_direction, t_far, pixel_radius,
        &distance, &normal, &iterations
    );
}
```

A grid can have coarser levels, each at half the resolution of the one
before. Far away, trace the coarsest level whose voxels still fit in a
pixel:

```wgsl
let level = picovdbGetLevel(0u, t_near * pixel_radius); // grid index, pixel width in voxels
picovdbReadAccessorInit(&accessor, level.grid);
let hit = picovdbHDDAZeroCrossing(
    &accessor, ray_origin / level.scale, t_near / level.scale, ray_direction, t_far / level.scale, pixel_radius,
    &distance, &normal, &iterations
);
distance *= level.scale;
```

## Modelling

Grids can be edited with Constructive Solid Geometry (CSG). Modelling
`Op`'s apply to a `Solid` within a `Space`. Build solids from
primitives, then union, intersect, subtract, or offset them. See
`ts/model.ts` for the API.

```ts
import { fetchPicoVDB } from '@emcfarlane/picovdb';
import { Space, box, cylinder, gridLimits, sphere } from '@emcfarlane/picovdb/model';

// The kernels need more than the default device limits.
const adapter = await navigator.gpu.requestAdapter();
const device = await adapter.requestDevice({ requiredLimits: gridLimits(adapter) });
const space = new Space(device, { halfWidth: 3 });

// A bolt: a ball and a cylinder with a slot cut out.
using bolt = await space.solid(sphere([0, 0, 0], 20))
  .union(cylinder([0, -30, 0], [0, 30, 0], 6))
  .subtract(box([0, 0, 0], [30, 4, 4]));

// A hollow bunny: grow by two voxels, subtract the original, and move it.
using bunny = space.fromPvdb(await fetchPicoVDB('bunny.pvdb'));
using shell = await bunny.offset(2).subtract(bunny).translate([0, 0, -10]);

const bytes = await shell.toPvdb('shell'); // a .pvdb file
```

Shapes are WGSL distance functions. `sphere`, `box`, `capsule`, and
`cylinder` name the built-in ones. Add your own to a `Space` and use
them by name:

```ts
const space = new Space(device, {
  shapes: /* wgsl */ `
    fn torus(p: vec3<f32>) -> f32 {
      let d = p - args[0].xyz;
      let q = vec2<f32>(length(d.xz) - args[1].x, d.y);
      return length(q) - args[1].y;
    }
  `,
});
using ring = await space.solid({
  fn: 'torus',
  args: [0, 0, 0, 0, 18, 6], // args[0] = center, args[1].xy = ring and tube radius
  bounds: { min: [-24, -6, -24], max: [24, 6, 24] },
});
```

A function takes absolute voxel coordinates, reads its arguments from
`args`, an `array<vec4f, 8>`, and returns the signed distance in voxels.
Adding needs bounds. Carving does not, but bounds make it faster.

**Try it in the demo.** The [live demo](https://emcfarlane.github.io/picovdb/demo/)
exposes `space`, `scene.solid`, and the shape functions in the browser
console. `scene.solid` is the loaded model. Assign a solid or an op to render it. The following
makes a half shell out of the model:

```js
scene.solid = scene.solid.offset(2)
  .subtract(scene.solid)
  .subtract(box([4000, 0, 0], [4000, 4000, 4000]));
```

## Converting Files
```bash
# Build converter (Zig 0.17.1)
zig build

# Convert NanoVDB to PicoVDB. --type is how values are stored: u8, u16, f16, or
# f32 (the default).
./zig-out/bin/picovdb convert --type u8 input.nvdb output.pvdb

# Voxelize an STL mesh directly to a PicoVDB level set (no OpenVDB required).
# --voxel is the voxel size in mesh units; repeatable --rotate-x|y|z flags
# apply in command-line order (e.g. -90 about X re-orients Z-up meshes to Y-up).
./zig-out/bin/picovdb mesh --voxel 0.05 --rotate-x -90 input.stl output.pvdb
```

Both commands add coarser levels until one is at most 128 voxels across.
`--levels <n>` sets how many to add at most, and `--levels 0` adds none.
Parts of a surface that are thinner than a voxel of a level are missing
from it. Files saved with `toPvdb` have no coarser levels yet.

## Development

The TypeScript library and demo use [Bun](https://bun.sh).

```bash
bun install
bun run check      # type check
bun test           # GPU tests (WebGPU via Dawn; skipped without an adapter)
bun run build      # bundle the library to dist/
bun run dev        # build the demo, watch, and serve at http://localhost:8000
bun run gen        # generate the structs again after a change in laze/
```

The generated code is in the repository, so only `bun run gen` needs `laze`.

Some tests compare against the CPU converter and need `zig build wasm`
first (for `zig-out/wasm/picovdb.wasm`) and the fixtures in `data/`; they skip
when those are missing.

## Related Projects

- **[OpenVDB](https://github.com/AcademySoftwareFoundation/openvdb)** - Industry standard sparse volume library
- **[NanoVDB](https://developer.nvidia.com/nanovdb)** - GPU-optimized sparse volumes
- **[WebGPU NanoVDB](https://github.com/emcfarlane/webgpu-nanovdb)** - WebGPU port of NanoVDB
