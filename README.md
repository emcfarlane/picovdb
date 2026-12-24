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
- **Fast rays.** They leap over empty space, and the texture filter finds the surface
- **Loads what is in view.** Coarse levels come first, then the regions that the camera sees, within a memory budget
- **Paint.** A surface can have a color per voxel, which edits carry along
- **Fog.** Smoke and clouds are grids of density in the same tree, and a shader marches through them voxel by voxel

This repository includes a WGSL shader library, a TypeScript loader, an editor
for modelling and sculpting, and a converter from NanoVDB and STL files.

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

Load a file and make a buffer of each array. Keep them in this order, which is that of
the bindings:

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

Shaders read the arrays with `picovdbWgsl`. It has values, levels, colors, fog, and
where a ray meets the surface in one voxel. Finding that voxel is a module of its own. Its
rays go through two 3D textures, which the GPU makes from the buffers:

```ts
import { PicoVDBTextures } from '@emcfarlane/picovdb/textures';

const textures = PicoVDBTextures.fromFile(device, buffers, file);
```

- `leaps` says how far a ray can jump over empty space. Each region, a cube of 128³
  voxels, has a page of 16³ texels: one for each of its cubes of 8³ voxels.
- `bricks` has the distances near the surface as 9³ samples for each leaf, so that the
  texture filter can read between voxels.

Trace rays in a shader:

```wgsl
// Before this goes `picovdbWgsl` from '@emcfarlane/picovdb/shaders', and then
// `picovdbTraceWgsl` from '@emcfarlane/picovdb/textures'.

@group(0) @binding(2) var<storage> picovdb_grids: array<PicoVDBGrid>;
@group(0) @binding(3) var<storage> picovdb_roots: array<PicoVDBRoot>;
@group(0) @binding(4) var<storage> picovdb_uppers: array<PicoVDBUpper>;
@group(0) @binding(5) var<storage> picovdb_lowers: array<PicoVDBLower>;
@group(0) @binding(6) var<storage> picovdb_leaves: array<PicoVDBLeaf>;
@group(0) @binding(7) var<storage> picovdb_buffer: array<u32>;
@group(0) @binding(8) var picovdb_leaps: texture_3d<u32>;
@group(0) @binding(9) var picovdb_bricks: texture_3d<f32>;
@group(0) @binding(10) var picovdb_sampler: sampler;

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

Bind the buffers, the textures, and the sampler in the same order:

```ts
const { leaps, bricks, sampler } = textures;
const resources = [...buffers.map((buffer) => ({ buffer })), leaps.createView(), bricks.createView(), sampler];
const bindGroup = device.createBindGroup({
  layout: pipeline.getBindGroupLayout(0),
  entries: resources.map((resource, i) => ({ binding: 2 + i, resource })), // after your own bindings
});
```

If you write the bind group layout yourself, both textures have the `viewDimension`
`'3d'`. The `sampleType` of `leaps` is `'uint'`.

A shader that only reads values or draws fog leaves out `picovdbTraceWgsl`, and with it
the last three bindings.

`picovdbHitNormal` gives a normal that is smooth from voxel to voxel, which
shows once a voxel is wider than a few pixels. It fades in with the width of the
pixel, so what is further away costs nothing extra. `hit.normal` is that of the
surface in a single voxel. Read only one of them: a shader that uses both pays
for both.

A grid can have coarser levels, each at half the resolution of the one
before. The trace reads the coarsest level whose voxels still fit in the
pixel, and moves on to the next level as the pixel gets wider. A width and a
spread of zero always read the full resolution. For a shadow ray, pass the
width of the pixel at the surface and no spread, so that it starts in the level
that was hit.

On a painted grid, read the color at the hit. It is linear, and alpha is how
much paint covers the material: 0 where the surface is bare.

```wgsl
let paint = picovdbHitColor(ray, hit);
let albedo = mix(material.color, paint.rgb, paint.a);
```

### Memory and limits of the textures

The textures of a file stay as they are. Call `textures.destroy()` when you no longer
draw it. It leaves the buffers alone.

`textures.size` is the memory that they take, in bytes. That is 729 bytes for each leaf and
16 KB for each region, rounded up to whole rows and slices of the texture. A buffer of
up to 7 MB for making them comes on top.

- A sample has 8 bits. In a grid with the usual band of 3 voxels, the steps are 0.024
  voxels. They only decide which voxel a ray hits. The place in it is worked out from
  the values in the buffers.
- A ray can miss a part that is thinner than 1/16 of a voxel.
- A 3D texture is at most 2048 texels wide by default. That is enough for 3.7 million
  leaves and about 2 million regions. `PicoVDBTextures` throws an error for more.
- The buffer of the leaves gets to a limit before that. A device binds 128 MB of a buffer
  by default, which is 645,000 leaves. For more, request a device with a higher
  `maxStorageBufferBindingSize` and `maxBufferSize`.

### Find surfaces in another way

A renderer can have its own way to find surfaces, such as ray tracing hardware. Leave out
the textures module then, and use these parts of `picovdbWgsl`:

- `picovdbReadAccessorInitLeaf` starts to read at a leaf, without a lookup from the root.
- `picovdbSampleStencil` reads the corners of a voxel's cell, and `picovdbVoxelIntersect`
  finds where a ray meets the surface in it.
- `picovdbHitNormal` and `picovdbHitColor` take any `PicoVDBHit` that you fill in.

[Trace rays with Metal's ray tracing](swift/ray-tracing.md) shows all of it: how to find the boxes
of the leaves, how to follow edits, and the intersection function.

### Fog

A grid of densities has no surface to hit, and needs no textures. March through it
instead. Each turn gives a stretch of the ray and its mean density, and how the fog
looks is up to the shader:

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

`PicoVDBStream` loads a file by region, into buffers and textures that never grow. Bind
them once, as above, and tell it before each frame what the camera sees:

```ts
import { PicoVDBStream, frustumPlanes } from '@emcfarlane/picovdb/stream';

const stream = await PicoVDBStream.open(device, 'dragon.pvdb', { budget: 64 << 20 }); // bytes
const buffers = Object.values(stream.buffers); // in the order of the bindings
const { leaps, bricks, sampler } = stream.textures;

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

The budget covers the leaves, the values, and the textures, which the stream updates
itself. It can take up to 21 MB more, as the textures are rounded up and need a buffer
to make them. `stream.destroy()` frees all of it. Without `picovdbTrace`, pass
`textures: false`, and all of the budget is for the leaves and the values.

A model that shows up several times on screen needs one view for each place,
in the same `update`. Apps that draw only on a change can pass `onload`.

This needs a file with coarser levels, which the converter adds, and a server
that answers range requests. Any other server sends the whole file, and the
stream takes its regions from that.

## Modelling

An `Editor` makes models and changes them: as a whole, or under a brush many times
a second. It is the Zig library as a wasm module, so it needs no GPU and no
`await`:

```ts
import { Editor, box, cylinder, sphere } from '@emcfarlane/picovdb/edit';

const editor = await Editor.load();

// A bolt: a ball and a cylinder with a slot cut out.
using bolt = editor.create()
  .union(sphere([0, 0, 0], 20))
  .union(cylinder([0, -30, 0], [0, 30, 0], 6))
  .subtract(box([0, 0, 0], [30, 4, 4]));

using model = editor.open(bytes, { format: 'u16' }); // a .pvdb file
model.union(bolt, { scale: 0.5, rotation: [0, 0, 0.7071, 0.7071], move: [0, 40, 0] });

using core = model.copy().offset(-2); // the same, but two voxels smaller on every side
model.subtract(core); // so what is left is a shell

const file = editor.save({ model, bolt }); // with coarser levels
```

These calls change the model and return it. Each is one step for `undo` and `redo`,
and an error leaves the model as it was. All sizes and places are in voxels.

`union`, `subtract` and `intersect` take a model or a shape. A shape can be any
function that gives the distance of a point from its surface, negative inside, with
a box that the surface is in:

```ts
import { shape } from '@emcfarlane/picovdb/edit';

const torus = shape((x, y, z) => Math.hypot(Math.hypot(x, z) - 18, y) - 6, { min: [-24, -6, -24], max: [24, 6, 24] });
model.intersect(shape((x, y, z) => Math.hypot(x, z) - 60, { min: [-60, -Infinity, -60], max: [60, Infinity, 60] }));
```

A model that only moves by whole voxels, or turns by quarters, keeps its exact
distances. Otherwise they are taken from between its voxels, which rounds off details
of a voxel or two each time. So keep the original, and place that again: `copy` makes
another model. To turn a model, add it to an empty one.

`offset` moves all of the surface out by some voxels, or in. Out makes edges
round and closes gaps, and in removes what is thin. Round shapes stay right within a
few hundredths of a voxel. Where sides meet it can be off by about half of one, and by
more at a sharp rim.

**Try it in the demo.** The [live demo](https://emcfarlane.github.io/picovdb/demo/)
has `scene.model` in the browser console, a promise of the loaded model. Its edits
show with the next frame. `sphere` and the other functions are there too. This makes
a half shell out of the model:

```js
const model = await scene.model;
const core = model.copy();
await kernels.offset(model, 2); // on the GPU, or model.offset(2)
model.subtract(core).subtract(box([4000, 0, 0], [4000, 4000, 4000]));
```

Assign another one to see it: `scene.model = (await scene.editor).create().union(sphere([0, 200, 0], 90))`.
Add `?budget=16` to the address to see a file stream into 16 MB of GPU memory.

### Paint

Each voxel of the surface can have a color. It stays with the surface through later
edits. What an edit adds or cuts has the paint of the solid that did it, so a cut
shows the paint of what it was cut with:

```ts
import { color, sphere, triplanar } from '@emcfarlane/picovdb/edit';

model.paint(triplanar(image, 200)); // pixels such as ImageData, repeated every 200 voxels
model.subtract(sphere([0, 300, 200], 80), { color: [0.8, 0.1, 0.1, 1] }); // the bite is red
```

`triplanar` projects an image along each axis, so a volume needs no texture
coordinates. A shape without a color leaves bare surface.

A paint can also be a function. It gets a point on the surface and the normal there,
and returns an sRGB color, with how much that covers in alpha:

```ts
model.paint(color([0.3, 0.25, 0.2])).paint((point, [, up]) => [1, 1, 1, Math.max(up, 0)]); // snow
```

### Sculpting

A brush only touches the voxels near it, so it keeps up with the hand:

```ts
// A dab is a ball, or one moved from one point to another. The new surface is red.
model.stroke({ kind: 'carve', color: [0.8, 0.1, 0.1, 1] }, [{ from: [0, 0, 0], to: [30, 0, 0], radius: 12 }]);
model.endStroke(); // all since the last end are one step to undo
model.undo(); // steps take at most 64 MiB, or what setUndoLimit says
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

Sculpt in `u16`, the default for new models: a step is 0.0001 voxels, at half the
size of `f32`. A step of `u8` is 0.02 voxels, more than a gentle smooth brush
does in a call. A file opens in its own format unless `format` names another one,
which is then also the one that it is saved in. Other channels of a file stay with
their voxels, and `channel` adds one.

### Draw a model while it changes

A model is in the same arrays as a loaded file, with free room between the
nodes, so the shaders draw it as it is. Before each frame, copy what changed to the GPU,
and then update the textures:

```ts
import { ARRAYS } from '@emcfarlane/picovdb/edit';
import { PicoVDBTextures } from '@emcfarlane/picovdb/textures';

const buffers: GPUBuffer[] = [];
let textures: PicoVDBTextures | undefined;

function updateModel() {
  let isGrown = false;
  for (const { array, size, offset, bytes } of model.takeChanges()) {
    // The arrays are in the order of the bindings above. Those of further channels follow.
    if (array >= ARRAYS.length) continue;
    // One that grew needs a new buffer.
    if (buffers[array]?.size !== size) {
      buffers[array]?.destroy();
      buffers[array] = device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      isGrown = true;
    }
    device.queue.writeBuffer(buffers[array], offset, bytes);
  }
  if (!textures || isGrown) {
    textures?.destroy();
    textures = new PicoVDBTextures(device, buffers);
    // ... make a new bind group
  }
  textures.updateModel(model, model.takeChangedRegions());
}
```

The textures of a model have room for all the nodes that its buffers have room for.
`updateModel` makes only the regions that changed. `takeChangedRegions` gives each change
once, so if something else follows the model too, pass the same list to both.

Call `makeRoom` between strokes. An array that is full would otherwise grow in
the middle of one, and all of it has to be sent again.

### Faster with a GPU

Edits of a whole model and mesh imports can take seconds when they are large, as the
library has one thread in a browser. A GPU works the distances out faster. The library
then does all the rest, and the result is the same but for rounding:

```ts
import { FillKernels } from '@emcfarlane/picovdb/kernels';
import { importSTL } from '@emcfarlane/picovdb/stl';

const kernels = new FillKernels(device); // the default limits are enough
await kernels.offset(model, 2);
await kernels.union(model, bolt, { scale: 0.5 }); // or subtract, or intersect
const { bytes } = await importSTL(stl, { voxelsPerUnit: 8, kernels });
```

Neither model can change until such a call is done. Shapes and brushes stay with the
library, where they are quick.

### Save often

An app that saves often keeps a `Saver`. It takes the parts that are the same as
in its last file from there, and only compresses the rest:

```ts
using saver = editor.saver();
const file = saver.save({ model }); // after each stroke, for example
```

### In C and Swift

Apps have the same functions in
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

Files with only the full resolution get their levels with:

```bash
./zig-out/bin/picovdb levels input.pvdb output.pvdb
```

## Development

The TypeScript library and demo use [Bun](https://bun.sh), and the wasm module of
the Zig library.

```bash
bun install
zig build wasm     # zig-out/wasm/picovdb.wasm
bun run check      # type check
bun test           # those with a GPU run on Dawn, and skip without an adapter
bun run build      # bundle the library to dist/
bun run dev        # build the demo, watch, and serve at http://localhost:8000
bun run gen        # generate the structs again after a change in laze/
```

The generated code is in the repository, so only `bun run gen` needs `laze`.

`zig build test` runs the tests of the library. Tests that need the wasm module or a
model in `data/` skip without it.

## Related Projects

- **[OpenVDB](https://github.com/AcademySoftwareFoundation/openvdb)** - Industry standard sparse volume library
- **[NanoVDB](https://developer.nvidia.com/nanovdb)** - GPU-optimized sparse volumes
- **[WebGPU NanoVDB](https://github.com/emcfarlane/webgpu-nanovdb)** - WebGPU port of NanoVDB
