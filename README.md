<div align="center" markdown="1">

<img src="bunny.png" alt="The Stanford bunny, drawn with PicoVDB" width="640">

# PicoVDB

**A compact format for sparse volumes, optimized for real-time rendering on the web with WebGPU.**

[Live demo](https://emcfarlane.github.io/picovdb/demo/) · [How it works](#how-it-works) · [Get started](#convert-a-model) · [Modelling](#modelling)

</div>

> [!WARNING]
> This project is under active development. The data format and API are subject to change.

## Overview

A sparse volume has values only in its active voxels. The space around them takes almost no
memory.

- **Small files.** The [Stanford bunny](http://graphics.stanford.edu/data/3Dscanrep/) is 67 MB
  as NanoVDB. With `u8` values it is 5.5 MB as PicoVDB.
- **Made for shaders.** A file loads as six arrays. A WGSL library reads them, traces rays, and
  works out normals.
- **Fast rays.** A ray crosses an empty node in one step. Far away it reads a coarser level.
- **Loads what is in view.** The whole model shows first at its coarsest level. Finer regions
  load where the camera looks. You set the memory budget.
- **Solids and fog.** A voxel holds a distance to a surface or a density of fog. Both use the
  same tree, files, and shader library.
- **Modelling and sculpting.** Join and cut models, change them with brushes, and undo each step.
- **Your own data.** Give voxels more channels, such as roughness. Edits carry them along. Paint
  is a channel of colors.
- **Browser and native.** The editor is a Zig library. Use it from TypeScript, Swift, and C.

## How it works

A volume, or grid, is a tree of values. Only active voxels have one. The bunny is in a box of
191 million voxels. Only 5.5 million of them are active.

```
root    a list of upper nodes
upper   32³ slots, each 128³ voxels
lower   16³ slots, each 8³ voxels
leaf    8³ voxels
```

A lower node and its leaves are a region. A region loads as a whole. Only parts with active
voxels go down to leaves.

All other voxels are outside or inside. A grid has one value for outside and one for inside.
There are two kinds of grids:

| Kind | Value | Active voxels | Outside | Inside |
|---|---|---|---|---|
| `distance` | voxels to the surface, negative inside | near the surface | 3 in the bunny | -3 in the bunny |
| `density` | how dense the fog is | in the fog | 0 | not used |

Each slot and voxel has two bits that say what is there:

| `state` | `value` | In a node | In a leaf |
|:-:|:-:|---|---|
| 0 | 0 | outside | outside |
| 1 | 0 | inside | inside |
| 0 | 1 | one value for all its voxels | active |
| 1 | 1 | a child node | active and on the surface |

A voxel is on the surface if the surface passes between it and the next voxels.

A grid also has coarser levels. Each has half the resolution of the one before. The bunny is
628 voxels across, then 317, 161, and 84. A ray reads the coarsest level whose voxels fit in a
pixel. A level leaves out parts that are thinner than its voxels.

The tree has two layouts:

- **On the GPU**, the nodes are arrays of structs. The values are packed into words. Each word
  of bits has a count of the values before it. A shader finds a value with one bit count.
- **In a file**, each region is compressed on its own. It holds the bits and the channels. The
  first channel is the distances or densities. The others can have values for all active
  voxels or only for those on the surface.

[`laze/file.json`](laze/file.json) and [`laze/gpu.json`](laze/gpu.json) declare the two
layouts. [Laze](https://github.com/lazebuild/laze) generates the structs for Zig, TypeScript,
and WGSL from them.

Distances are in voxels. A file has no voxel size and no place in the world.

## Convert a model

```bash
zig build # with Zig 0.17.1

# A NanoVDB file of a surface or of fog. The types are u8, u16, f16, and f32 (default).
./zig-out/bin/picovdb convert --type u8 bunny.nvdb bunny.pvdb

# An STL mesh. A voxel is 0.05 of its units. The rotation turns z-up into y-up.
./zig-out/bin/picovdb mesh --voxel 0.05 --rotate-x -90 skeleton.stl skeleton.pvdb
```

Both commands add coarser levels until one is at most 128 voxels across. You can also add them
later:

```bash
# Only the full resolution. The bunny is 4.0 MB.
./zig-out/bin/picovdb convert --type u8 --levels 0 bunny.nvdb full.pvdb

# Adds the levels.
./zig-out/bin/picovdb levels full.pvdb bunny.pvdb
```

## Draw it

Load the file and make a buffer of each array:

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

Then trace rays in a shader. Put `picovdbWgsl` from `@emcfarlane/picovdb/shaders` before
your code:

```wgsl
@group(0) @binding(2) var<storage> picovdb_grids: array<PicoVDBGrid>;
@group(0) @binding(3) var<storage> picovdb_roots: array<PicoVDBRoot>;
@group(0) @binding(4) var<storage> picovdb_uppers: array<PicoVDBUpper>;
@group(0) @binding(5) var<storage> picovdb_lowers: array<PicoVDBLower>;
@group(0) @binding(6) var<storage> picovdb_leaves: array<PicoVDBLeaf>;
@group(0) @binding(7) var<storage> picovdb_buffer: array<u32>;

// The light from the first grid of the file. All sizes are in voxels.
// pixel is how much wider a pixel gets per voxel of distance.
fn surface_light(eye: vec3f, direction: vec3f, pixel: f32, to_sun: vec3f) -> vec3f {
	// From 0 to 1e5 along the ray. The width at the eye is 0.
	let ray = PicoVDBRay(eye, 0.0, direction, 1e5, 0.0, pixel);
	let hit = picovdbTrace(0u, ray);
	if (!hit.hit) { return vec3f(0.0); }

	// Smooth across voxels. hit.normal is that of a single voxel. Using both takes longer.
	let normal = normalize(picovdbHitNormal(ray, hit));

	// A linear color. It is 0 where the surface has no paint.
	let paint = picovdbHitColor(ray, hit);
	let albedo = mix(vec3f(0.8), paint.rgb, paint.a);

	// This ray keeps its width. A shadow ray that spreads can hit the voxel it leaves.
	let width = hit.distance * pixel;
	let start = eye + direction * hit.distance + normal * max(0.01, width);
	let shadow = picovdbTrace(0u, PicoVDBRay(start, 0.0, to_sun, 1e5, width, 0.0));
	return select(albedo * max(dot(normal, to_sun), 0.0), vec3f(0.0), shadow.hit);
}
```

The last two numbers of a `PicoVDBRay` are its width at the start and how fast it widens. If
both are 0, the ray always reads the full resolution.

### Draw fog

A ray adds up the densities on its way through the fog.

```wgsl
// Fog in front of a color. End the ray at the surface that has the color.
fn fog_over(color: vec3f, ray: PicoVDBRay) -> vec3f {
	var fog = picovdbFogStart(1u, ray); // the second grid
	var light = vec3f(0.0);
	var passed = 1.0; // how much of the color gets through
	while (passed > 0.01 && picovdbFogNext(&fog)) {
		// One voxel or a whole node of constant density.
		let through = exp(-fog.density * fog.length * EXTINCTION);
		light += passed * (1.0 - through) * FOG_COLOR;
		passed *= through;
	}
	return light + passed * color;
}

// How much sunlight gets through the fog to a point. It stops looking below 1%.
fn sunlight(position: vec3f, to_sun: vec3f) -> f32 {
	// Shadows in fog are soft. A ray 4 voxels wide is faster.
	let ray = PicoVDBRay(position, 0.0, to_sun, 1e5, 4.0, 0.0);
	return exp(-EXTINCTION * picovdbFogDepth(1u, ray, 5.0 / EXTINCTION));
}
```

[`demo/compute.wgsl`](demo/compute.wgsl) draws solids in fog under a sun and a sky.

### Load what is in view

`PicoVDBStream` loads a large file region by region. Its buffers never grow.

```ts
import { PicoVDBStream, frustumPlanes } from '@emcfarlane/picovdb/stream';

const stream = await PicoVDBStream.open(device, 'dragon.pvdb', {
	budget: 64 << 20, // bytes of GPU memory
	onload: requestFrame, // for apps that draw only when something changes
});
const { grids, roots, uppers, lowers, leaves, values } = stream.buffers; // bind them once

function frame() {
	// The camera, in voxels. spread is the pixel of the shader above.
	// Give one view for each place that shows the model.
	stream.update([{ eye, spread: pixel, planes: frustumPlanes(clipFromVoxel) }]);
	// Trace as above.
}
```

`open` waits for the coarsest level. The first frame already shows the whole model. Finer
regions replace it as they arrive. When the budget is full, the regions that have been out of
view the longest go first.

The file needs coarser levels. The server should answer range requests. If it doesn't, the
stream downloads the whole file.

## Modelling

An `Editor` is the Zig library as a wasm module. All sizes are in voxels.

```ts
import { Editor, box, cylinder, sphere } from '@emcfarlane/picovdb/edit';

const editor = await Editor.load(); // the edits below need no await and no GPU

using bolt = editor.create()
	.union(sphere([0, 0, 0], 20)) // the head
	.union(cylinder([0, -30, 0], [0, 30, 0], 6))
	.subtract(box([0, 0, 0], [30, 4, 4])); // a slot

using model = editor.open(bytes); // a .pvdb file
model.union(bolt, { scale: 0.5, rotation: [0, 0, 0.7071, 0.7071], move: [0, 40, 0] });

using core = model.copy().offset(-2); // 2 voxels smaller on every side
model.subtract(core); // leaves a shell
model.undo(); // solid again. It takes back one call at a time

const file = editor.save({ model, bolt }); // two grids, with coarser levels
```

A call that throws leaves the model as it was.

A shape can be any function that gives the distance to its surface. Distances inside are
negative. The box has to hold the whole surface.

```ts
import { shape } from '@emcfarlane/picovdb/edit';

const torus = shape((x, y, z) => Math.hypot(Math.hypot(x, z) - 60, y) - 6, { min: [-66, -6, -66], max: [66, 6, 66] });
using ring = editor.create().union(torus);
for (let i = 0; i < 8; i++) {
	const half = (i * Math.PI) / 8;
	ring.union(bolt, { rotation: [0, Math.sin(half), 0, Math.cos(half)], move: [60 * Math.cos(2 * half), 0, -60 * Math.sin(2 * half)] });
}
```

Place the original each time. A turn rounds off details of a voxel or two. Turns by 90°
keep them. After `offset`, edges can be off by half a voxel or more.

**Try it in the demo.** Open the browser console of the
[live demo](https://emcfarlane.github.io/picovdb/demo/). This makes half a shell of the model:

```js
const model = await scene.model;
const core = model.copy();
await kernels.offset(model, 2); // on the GPU, or model.offset(2)
model.subtract(core).subtract(box([4000, 0, 0], [4000, 4000, 4000]));
```

Assign another model to see it: `scene.model = (await scene.editor).create().union(sphere([0, 200, 0], 90))`.
With `?budget=16` in the address, a file streams into 16 MB of GPU memory.

### Paint

Each voxel of the surface can have a color. Later edits keep it.

```ts
import { sphere, triplanar } from '@emcfarlane/picovdb/edit';

// An image such as ImageData. It is projected along each axis and repeats every 200 voxels.
model.paint(triplanar(image, 200));

// The bite is red. Without a color it would be bare.
model.subtract(sphere([0, 300, 200], 80), { color: [0.8, 0.1, 0.1, 1] });

// Snow on all that faces up. Colors are sRGB. Alpha says how much they cover.
model.paint((point, normal) => [1, 1, 1, Math.max(normal[1], 0)]);
```

### Add your own data

Paint is a channel with the name `color`. You can add others. Each has up to 255 values per
voxel of the surface.

```ts
// Roughness, metalness, glow, and clear coat. New surface gets the values at the end.
const material = model.channel('material', 'u8', 4, new Uint8Array([128, 0, 0, 0]));

// Make the voxel under the pointer polished metal. Undo doesn't revert it.
const hit = model.trace(eye, direction);
if (hit) model.array(material).set([20, 255, 0, 0], hit.surface * 4);
```

Copy `model.array(material)` to its own buffer after you write to it. After an edit,
[`takeChanges`](#draw-a-model-while-it-changes) says what to copy. Read the buffer where a ray
hits:

```wgsl
@group(1) @binding(0) var<storage> materials: array<u32>;

fn hit_material(hit: PicoVDBHit) -> vec4f {
	var voxels: PicoVDBReadAccessor;
	picovdbReadAccessorInit(&voxels, hit.level.grid);
	picovdbReadAccessorGetLevelIndex(&voxels, hit.voxel); // finds the leaf of the voxel
	return unpack4x8unorm(materials[picovdbGetSurfaceIndex(&voxels, hit.voxel)]);
}
```

`editor.save` and `editor.open` keep the channel. `fetchPicoVDB` and `PicoVDBStream` skip it.

### Sculpt

A brush changes only the voxels near it.

```ts
import type { Vec3 } from '@emcfarlane/picovdb/edit';

let last: Vec3 | undefined;
canvas.onpointermove = (event) => {
	if (!event.buttons) return;
	const direction = directionOf(event); // from the eye to the pointer, of length 1
	// Hit the surface from before the stroke. Otherwise the brush climbs up what it adds.
	const hit = model.trace(eye, direction, { beforeStroke: true });
	if (!hit) return;
	const at = eye.map((v, axis) => v + direction[axis] * hit.distance) as Vec3;
	model.stroke({ kind: 'add' }, [{ from: last ?? at, to: at, radius: 12 }]);
	last = at;
};
canvas.onpointerup = () => {
	model.endStroke(); // undo takes back the whole stroke
	model.makeRoom(); // grows the arrays before the next stroke
	last = undefined;
};
```

These are the other brushes:

```ts
model.stroke({ kind: 'carve', color: [0.8, 0.1, 0.1, 1] }, dabs); // takes away and paints the cut
model.stroke({ kind: 'paint', color: [0.8, 0.1, 0.1, 1] }, dabs);
model.stroke({ kind: 'smooth', strength: event.pressure }, dabs); // a little with each call
model.stroke({ kind: 'move', strength: event.pressure }, dabs); // moves the surface from `from` to `to`
```

Sculpt in `u16`, the default for new models. The steps of `u8` are 0.02 voxels. A gentle smooth
brush changes less than that per call. Open a `u8` file with
`editor.open(bytes, { format: 'u16' })`.

### Draw a model while it changes

A model has the same arrays as a loaded file. Copy what changed before each frame:

```ts
for (const { array, size, offset, bytes } of model.takeChanges()) {
	// The arrays are in the order of the bindings above. One that grew needs a new buffer.
	if (buffers[array]?.size !== size) buffers[array] = createBuffer(size);
	device.queue.writeBuffer(buffers[array], offset, bytes);
}
```

### Run large edits on the GPU

Edits of a whole model and mesh imports can take seconds. They are faster on a GPU. The results
differ only by rounding.

```ts
import { FillKernels } from '@emcfarlane/picovdb/kernels';
import { importSTL } from '@emcfarlane/picovdb/stl';

const kernels = new FillKernels(device); // the default limits are enough
await kernels.offset(model, 2); // don't change a model until the call that uses it is done
await kernels.union(model, bolt, { scale: 0.5 }); // or subtract, or intersect
const { bytes } = await importSTL(stl, { voxelsPerUnit: 8, kernels });
```

### Save often

A `Saver` compresses only what changed since the last save.

```ts
using saver = editor.saver();
const file = saver.save({ model }); // after each stroke, for example
```

### Use it from Swift and C

`zig build xcframework` builds the library for Apple platforms. Add
[`swift/PicoVDB.swift`](swift/PicoVDB.swift) to your app:

```swift
let model = try PicoVDB.Model(opening: Data(contentsOf: url), valueType: .u16)
model.setThreads(4) // the result is the same with any number
try model.stroke(.init(.add), [.init(from: [20, 20, 0], to: [40, 20, 0], radius: 12)])
model.endStroke()

// Editing can go on while the file is written. With a higher priority, brushes stall.
let saver = try PicoVDB.Saver()
try saver.copy([(name: "model", model: model)])
DispatchQueue.global(qos: .utility).async {
	do { try saver.write().write(to: url) } catch { print(error) }
}
```

[`include/picovdb.h`](include/picovdb.h) has the same functions for C. The library starts no
threads. Lend it yours with `picovdb_set_jobs` and `picovdb_saver_set_jobs`. To run large edits
on the GPU, get the work from `picovdb_fill_next`. Translate the kernels
[`wgsl/fill*.wgsl`](wgsl/) with `naga`.

## Development

The TypeScript library and the demo use [Bun](https://bun.sh).

```bash
bun install
zig build wasm     # the editor, the demo, and most tests need it
zig build test
bun run check      # type check
bun test           # skips the GPU tests without a GPU
bun run dev        # serve the demo at http://localhost:8000
bun run build      # bundle the file reader to dist/
bun run gen        # generate the structs from laze/ (needs laze)
```

Convert a model first. `bun run dev` needs a `.pvdb` file in `data/`.

## Related projects

- [OpenVDB](https://github.com/AcademySoftwareFoundation/openvdb) is the industry standard library for sparse volumes
- [NanoVDB](https://developer.nvidia.com/nanovdb) stores sparse volumes in a form optimized for GPUs
- [WebGPU NanoVDB](https://github.com/emcfarlane/webgpu-nanovdb) is a port of NanoVDB to WebGPU
