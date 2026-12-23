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
- **Loads what is in view.** Coarse levels come first, then the regions that the camera sees, within a memory budget
- **Paint.** A surface can have a color per voxel, which edits carry along
- **Fog.** Smoke and clouds are grids of density in the same tree, and a shader marches through them voxel by voxel

This repository includes, WGSL shader library, Typescript loader, GPU Modelling
API, an editor for sculpting, converter from NanoVDB and STL files.

## How It Works

A volume is a tree of nodes with 32³, 16³, and 8³ slots. Each node has two
bits per slot, and only active voxels have a value. There are two layouts
of the same tree:

- **On the GPU**, the nodes and values are arrays of fixed size structs. A
  count next to every mask word finds a voxel's value with one bit count.
  Values are `u8`, `u16`, `f16`, or `f32`.
- **In a file**, there are only masks and values. Integers are stored as
  differences and every 128³ region is compressed on its own, so that a
  reader can fetch only the parts in view. Counts and offsets are worked out
  on loading.

A painted grid also has an RGBA color for each surface voxel, one whose cell
the surface passes through. The colors come after the grid's values.

A grid holds the distances to a surface or the densities of fog. Distances
count in voxels. A file has no voxel size or world transform: the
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
    // Rays are in voxels. The last two are the width of the pixel at the
    // origin and how much wider it gets per unit of distance.
    let ray = PicoVDBRay(ray_origin, t_near, ray_direction, t_far, 0.0, pixel_radius);
    let hit = picovdbTrace(0u, ray); // grid index
    if (hit.hit) {
        let position = ray_origin + ray_direction * hit.distance;
        let normal = normalize(picovdbHitNormal(ray, hit));
    }
}
```

`picovdbHitNormal` gives a normal that is smooth from voxel to voxel, which
shows once a voxel is wider than a few pixels. It fades in with the width of the
pixel, so what is further away costs nothing extra. `hit.normal` is that of the
surface in a single voxel. Read only one of them: a shader that uses both pays
for both.

A grid can have coarser levels, each at half the resolution of the one
before. The trace reads the coarsest level whose voxels still fit in the
pixel, and moves on to the next level as the pixel gets wider. A width and a
spread of zero always read the full resolution. For a shadow ray, pass the
width of the pixel at the surface and no spread: a ray that spreads to half a
voxel stops at the first surface voxel, which could be the one it leaves.

On a painted grid, read the color at the hit. It is linear, and alpha is how
much paint covers the material: 0 where the surface is bare.

```wgsl
let paint = picovdbHitColor(ray, hit);
let albedo = mix(material.color, paint.rgb, paint.a);
```

### Fog

A grid of densities has no surface to hit. March through it instead. Each turn
gives a stretch of the ray and its mean density, and how the fog looks is up to
the shader:

```wgsl
var fog = picovdbFogStart(1u, ray); // grid index
var light = vec3f(0.0);
var transmittance = 1.0; // how much of what is behind the fog gets through
while (transmittance > 0.01 && picovdbFogNext(&fog)) {
    let passed = exp(-fog.density * fog.length * extinction);
    light += transmittance * (1.0 - passed) * fog_color;
    transmittance *= passed;
}
color = light + transmittance * color;
```

There is no step size to choose. A stretch is the part of the ray in one
voxel, or in a whole node where the density is constant. A turn can also give
an empty stretch. To stop at a surface, trace it first and end the ray there.

`picovdbFogDepth(grid, ray, limit)` adds up the density along a ray, for
shadows: `exp(-depth * extinction)` of the light gets through. It stops when the
sum is over the limit. Shadows in fog are soft, so a ray with a width of a few
voxels, which reads a coarser level, looks the same and is faster.

[`demo/compute.wgsl`](demo/compute.wgsl) lights the fog by the sun and the sky,
and draws solids in it.

### Load what is in view

`PicoVDBStream` loads a file by region, into buffers that never grow. Bind
them once, and tell it before each frame what the camera sees:

```ts
import { PicoVDBStream, frustumPlanes } from '@emcfarlane/picovdb/stream';

const stream = await PicoVDBStream.open(device, 'dragon.pvdb', { budget: 64 << 20 }); // bytes
const { grids, roots, uppers, lowers, leaves, values } = stream.buffers;

function frame() {
  // Everything is in voxels. spread is the pixel_radius of the shader.
  stream.update([{ eye, spread: pixelRadius, planes: frustumPlanes(clipFromVoxel) }]);
  // ... trace as above
}
```

`open` loads the coarsest level, so there is a whole model to draw from the
start. Each region then comes at the level that its distance needs, the ones
that would look coarsest first. A ray that comes to a region that isn't loaded
crosses it in the next coarser level. When the budget is full, the regions that
were in view longest ago make room.

A model that shows up several times on screen needs one view for each place,
in the same `update`. Apps that draw only on a change can pass `onload`.

This needs a file with coarser levels, which the converter adds, and a server
that answers range requests. Any other server sends the whole file, and the
stream takes its regions from that.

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

### Paint

`paint` gives each voxel of the surface a color. The color stays with the
surface through later edits, and what an edit adds or cuts has the paint of
the solid that did it:

```ts
import { Space, color, sphere, triplanar } from '@emcfarlane/picovdb/model';

using stone = await bunny.paint(triplanar(texture, 200)); // an image, repeated every 200 voxels
using cutter = await space.solid(sphere([0, 300, 200], 80)).paint(color([0.8, 0.1, 0.1]));
using bitten = await stone.subtract(cutter); // the bite is red
```

`triplanar` projects an image along each axis, so a volume needs no texture
coordinates. Give the texture mip levels when it has more texels than the
surface has voxels. A shape that is not made into a solid first is bare.

A paint is a WGSL function as well. It gets a point on the surface and the
normal there, and returns a linear color, with how much it covers in alpha:

```ts
const space = new Space(device, {
  paints: /* wgsl */ `
    fn snow(p: vec3f, n: vec3f) -> vec4f {
      return vec4f(1.0, 1.0, 1.0, smoothstep(args[0].x, 1.0, n.y));
    }
  `,
});
using winter = await space.solid(sphere([0, 0, 0], 40)).paint(color([0.3, 0.25, 0.2])).paint({ fn: 'snow', args: [0.5] });
```

It reads its arguments from `args` and its image from `image`. See `Paint` in
[`ts/gpu/paint.ts`](ts/gpu/paint.ts).

**Try it in the demo.** The [live demo](https://emcfarlane.github.io/picovdb/demo/)
exposes `space`, `scene.solid`, and the shape and paint functions in the browser
console. `scene.solid` is a promise of the loaded model. Assign a solid or an op to render it.
The following makes a half shell out of the model:

```js
const model = await scene.solid;
scene.solid = model.offset(2)
  .subtract(model)
  .subtract(box([4000, 0, 0], [4000, 4000, 4000]));
```

Add `?budget=16` to the address to see it stream into 16 MB of GPU memory.

### Sculpting

An `Editor` changes a model under a brush, for tools that edit it many times a
second. It runs on the CPU, in the Zig library as a wasm module, and only
touches the voxels near the brush:

```ts
import { Editor } from '@emcfarlane/picovdb/edit';

const editor = await Editor.load();
using model = editor.open(bytes, { format: 'u16' }); // a .pvdb file, or editor.create() for an empty model

// A dab is a ball, or one moved from one point to another. The new surface is red.
model.stroke({ kind: 'carve', color: [0.8, 0.1, 0.1, 1] }, [{ from: [0, 0, 0], to: [30, 0, 0], radius: 12 }]);
model.endStroke(); // all since the last end are one step to undo
model.undo(); // steps take at most 64 MiB, or what setUndoLimit says

const file = editor.save({ model }); // with coarser levels
```

`kind` is one of these:

- `add` and `carve` put a dab on, or take it away.
- `paint` changes only the color.
- `smooth` rounds off what is under it, a little with each call.
- `move` takes the surface and its paint along from one end of a dab to the
  other, like clay. Give it the way of the pointer since the last call.

The `strength` of the last two, from 0 to 1, can follow the pressure of a pen.

`trace` finds what is under the pointer. Let a stroke follow the surface from
before it began, or a brush that adds climbs up its own clay:

```ts
const hit = model.trace(eye, direction, { beforeStroke: true }); // distance, voxel, surface index, normal
```

Models can also be joined as a whole, with each other and with shapes. These
calls change the model and return it. Each is a step to undo:

```ts
import { box, color, shape, sphere, triplanar } from '@emcfarlane/picovdb/edit';

using bolt = editor.create().union(sphere([0, 0, 0], 20)).subtract(box([0, 0, 0], [30, 4, 4]));
model.union(bolt, { scale: 0.5, rotation: [0, 0, 0.7071, 0.7071], move: [0, 40, 0] });
model.intersect(shape((x, y, z) => Math.hypot(x, z) - 60, { min: [-60, -Infinity, -60], max: [60, Infinity, 60] }));
model.paint(triplanar(image, 64)); // or color([0.8, 0.1, 0.1]), or a function of the point and the normal

using core = model.copy().offset(-2); // the same, but two voxels smaller on every side
model.subtract(core); // so what is left is a shell
```

A voxel keeps the paint of the one that its surface comes from, so a cut shows
the paint of what it was cut with. A model that only moves by whole voxels, or
turns by quarters, keeps its exact distances. Otherwise they are taken from
between its voxels, which rounds off details of a voxel or two each time. So
keep the original, and place that again: `copy` makes another model.

`offset` moves all of the surface out by some voxels, or in. Out makes edges
round and closes gaps, and in removes what is thin. New surface takes the paint
nearest to it. Round shapes stay right within a few hundredths of a voxel. Where
sides meet it can be off by about half of one, and by more at a sharp rim.

These edits can take seconds for a large model, as the library has one thread in a
browser. A GPU works the distances out faster. The library then does all the rest,
and the result is the same but for rounding:

```ts
import { FillKernels } from '@emcfarlane/picovdb/kernels';
import { importSTL } from '@emcfarlane/picovdb/stl';

const kernels = new FillKernels(device);
await kernels.offset(model, 2);
await kernels.union(model, bolt, { scale: 0.5 }); // or subtract, or intersect
const { bytes } = await importSTL(stl, { voxelsPerUnit: 8, kernels });
```

Neither model can change until such a call is done. An error leaves it as it was.
Shapes and brushes stay with the library, where they are quick.

The model is in the same arrays as a loaded file, with free room between the
nodes, so the shaders draw it as it is. Copy what changed to the GPU before each
frame:

```ts
for (const { array, size, offset, bytes } of model.takeChanges()) {
  // The arrays are in the order of the bindings above. One that grew needs a new buffer.
  if (buffers[array]?.size !== size) buffers[array] = createBuffer(size);
  device.queue.writeBuffer(buffers[array], offset, bytes);
}
```

Call `makeRoom` between strokes. An array that is full would otherwise grow in
the middle of one, and all of it has to be sent again.

Sculpt in `u16`, the default for new models: a step is 0.0001 voxels, at half the
size of `f32`. A step of `u8` is 0.02 voxels, more than a gentle smooth brush
does in a call. A file opens in its own format unless `format` names another one,
which is then also the one that it is saved in. Other channels of a file stay with
their voxels, and `channel` adds one.

An app that saves often keeps a `Saver`. It takes the parts that are the same as
in its last file from there, and only compresses the rest:

```ts
using saver = editor.saver();
const file = saver.save({ model }); // after each stroke, for example
```

Apps in C or Swift have the same functions in
[`include/picovdb.h`](include/picovdb.h). `zig build xcframework` builds the
library for Apple platforms, and [`swift/PicoVDB.swift`](swift/PicoVDB.swift)
wraps it for Swift. The library starts no threads, but smooth, move, the edits of
whole models, saves, and the mesh import can use those of the app, with the same
result to the byte:
`picovdb_set_jobs` lends them to a model, `picovdb_saver_set_jobs` to a saver, and
the options of the import have the same fields. `picovdb_fill_next` hands out the
work for a GPU. The kernels in [`wgsl/`](wgsl/) that start with `fill` do it, and
`naga` translates them to Metal.

A save has two steps there, so that editing goes on while the file is written:
`picovdb_saver_copy` copies the models, and `picovdb_saver_write` can run on
another thread. Give that thread a low priority, or the brushes stall.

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
from it. A painted level has the mean color of the voxels it covers.

Files saved with `Solid.toPvdb` have only the full resolution. Add the levels with:

```bash
./zig-out/bin/picovdb levels input.pvdb output.pvdb
```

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
