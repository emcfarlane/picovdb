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
  as NanoVDB. With `u8` values it is 5.5 MB as PicoVDB, and that includes its coarser levels.
- **Made for shaders.** A loaded file is six arrays that you copy to storage buffers. A WGSL
  library finds values, traces rays, and works out normals.
- **Fast rays.** A ray crosses an empty node in one step. Far away it reads a coarser level.
- **Loads what is in view.** The whole model shows first in its coarsest level. Finer regions
  follow where the camera looks, within a memory budget that you set.
- **Solids and fog.** The value of a voxel is its distance to the surface of a solid, or the
  density of fog. Both use the same tree, files, and shader library.
- **Modelling and sculpting.** You can join and cut models, change them with brushes, and undo
  each step.
- **Your own data in each voxel.** A file can have more channels, such as roughness, and edits
  carry them along. Paint is the channel for colors, with its own brush and shader functions.
- **Browser and native.** The editor is a Zig library. It runs as a wasm module in the browser,
  and apps use it from C and Swift.

This repository has a [converter](#convert-a-model) for NanoVDB files and STL meshes, the
[shader library and a TypeScript loader](#draw-it), and the [editor](#modelling).

## How it works

A volume, or grid, is a tree of values. Only active voxels have one. The bunny is in a box of
191 million voxels, and 5.5 million of them are active.

```
root    a list of upper nodes
upper   32³ slots, each 128³ voxels
lower   16³ slots, each 8³ voxels      also called a region, which is loaded as one
leaf    8³ voxels
```

Only parts with active voxels go down to leaves. All other voxels are outside or inside, and
a grid has one value for each of the two. What the values mean depends on the kind of grid:

| Kind | Value | Active voxels | Outside | Inside |
|---|---|---|---|---|
| `distance` | voxels to the surface, negative inside | near the surface | 3 in the bunny | -3 in the bunny |
| `density` | how dense the fog is | in the fog | 0 | not used |

Two bits for each slot and voxel say what is there:

| `state` | `value` | In a node | In a leaf |
|:-:|:-:|---|---|
| 0 | 0 | outside | outside |
| 1 | 0 | inside | inside |
| 0 | 1 | active, with one value for all its voxels | active |
| 1 | 1 | a child node | active, and the surface passes between it and the next voxels |

A grid also has coarser levels, each a tree with half the resolution of the one before. The
bunny is 628 voxels across, and its coarser levels are 317, 161, and 84. A ray reads the
coarsest level whose voxels fit in a pixel. A level leaves out what is thinner than its
voxels.

The same tree has two layouts:

- **On the GPU**, the nodes are arrays of structs, and the values are packed into words. Next
  to each word of bits is a count of the values before it, so a shader finds a value with one
  bit count.
- **In a file**, each region is compressed on its own. It holds the bits and one or more
  channels. The first channel is the distances or densities. Others, such as colors, have
  values for the same voxels or only for those on the surface. A reader works out the counts
  and most indices when it loads them.

[`laze/file.json`](laze/file.json) and [`laze/gpu.json`](laze/gpu.json) declare the two
layouts in [laze](https://github.com/lazebuild/laze), which generates the structs for Zig,
TypeScript, and WGSL.

Distances are in voxels. A file has no voxel size or place in the world, as those belong to
the scene that shows it.

## Convert a model

```bash
zig build # with Zig 0.17.1

# A NanoVDB file, of a surface or of fog. Without --type the values are f32, which makes
# the bunny 20 MB. There are also u16 and f16.
./zig-out/bin/picovdb convert --type u8 bunny.nvdb bunny.pvdb

# An STL mesh, with voxels of 0.05 of its units, turned from z-up to y-up.
./zig-out/bin/picovdb mesh --voxel 0.05 --rotate-x -90 skeleton.stl skeleton.pvdb
```

Both commands add coarser levels, until one is at most 128 voxels across. You can also leave
them out, and add them later:

```bash
# Only the full resolution, which makes the bunny 4.0 MB.
./zig-out/bin/picovdb convert --type u8 --levels 0 bunny.nvdb full.pvdb

# Adds the levels to such a file.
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

// The light from the first grid of the file. Everything is in voxels. pixel is how much
// wider a pixel gets per voxel of distance.
fn surface_light(eye: vec3f, direction: vec3f, pixel: f32, to_sun: vec3f) -> vec3f {
	// From 0 to 1e5 along the ray, with no width at the eye.
	let ray = PicoVDBRay(eye, 0.0, direction, 1e5, 0.0, pixel);
	let hit = picovdbTrace(0u, ray);
	if (!hit.hit) { return vec3f(0.0); }

	// Smooth across voxels. hit.normal is that of a single voxel. Use only one of them, as
	// each takes time.
	let normal = normalize(picovdbHitNormal(ray, hit));

	// Linear, and 0 where the surface has no paint.
	let paint = picovdbHitColor(ray, hit);
	let albedo = mix(vec3f(0.8), paint.rgb, paint.a);

	// As wide as the pixel all the way. A shadow ray that spreads can hit the voxel it leaves.
	let width = hit.distance * pixel;
	let start = eye + direction * hit.distance + normal * max(0.01, width);
	let shadow = picovdbTrace(0u, PicoVDBRay(start, 0.0, to_sun, 1e5, width, 0.0));
	return select(albedo * max(dot(normal, to_sun), 0.0), vec3f(0.0), shadow.hit);
}
```

The last two numbers of a `PicoVDBRay` say how wide the pixel is. The ray reads the coarsest
level whose voxels fit in it. If both are 0, the ray always reads the full resolution.

### Draw fog

A grid of fog holds densities, so a ray adds them up on its way.

```wgsl
// Fog in front of a color. End the ray at the surface that has the color.
fn fog_over(color: vec3f, ray: PicoVDBRay) -> vec3f {
	var fog = picovdbFogStart(1u, ray); // the second grid
	var light = vec3f(0.0);
	var passed = 1.0; // how much of the color gets through
	while (passed > 0.01 && picovdbFogNext(&fog)) {
		// One voxel, or a whole node if its density is constant.
		let through = exp(-fog.density * fog.length * EXTINCTION);
		light += passed * (1.0 - through) * FOG_COLOR;
		passed *= through;
	}
	return light + passed * color;
}

// How much sunlight gets through the fog to a point. It stops looking below 1%.
fn sunlight(position: vec3f, to_sun: vec3f) -> f32 {
	// Shadows in fog are soft. A ray 4 voxels wide reads a coarser level, which is faster.
	let ray = PicoVDBRay(position, 0.0, to_sun, 1e5, 4.0, 0.0);
	return exp(-EXTINCTION * picovdbFogDepth(1u, ray, 5.0 / EXTINCTION));
}
```

[`demo/compute.wgsl`](demo/compute.wgsl) lights fog with the sun and the sky, and draws
solids in it.

### Load what is in view

`PicoVDBStream` loads a large file region by region, into buffers that never grow.

```ts
import { PicoVDBStream, frustumPlanes } from '@emcfarlane/picovdb/stream';

const stream = await PicoVDBStream.open(device, 'dragon.pvdb', {
	budget: 64 << 20, // bytes of GPU memory
	onload: requestFrame, // for apps that draw only when something changes
});
const { grids, roots, uppers, lowers, leaves, values } = stream.buffers; // bind them once

function frame() {
	// Where the camera is, in voxels. spread is the pixel of the shader above.
	// If the model is in several places, give one view for each.
	stream.update([{ eye, spread: pixel, planes: frustumPlanes(clipFromVoxel) }]);
	// Trace as above.
}
```

`open` waits for the coarsest level, so the first frame already has the whole model. Finer
regions replace it as they arrive. When the budget is full, the regions that have been out
of view the longest go first.

This needs a file with coarser levels, which the converter adds, and a server
that answers range requests. Any other server sends the whole file, and the
stream takes its regions from that.

## Modelling

An `Editor` is the Zig library as a wasm module. All sizes are in voxels.

```ts
import { Editor, box, cylinder, sphere } from '@emcfarlane/picovdb/edit';

const editor = await Editor.load(); // the edits below need no await, and no GPU

using bolt = editor.create()
	.union(sphere([0, 0, 0], 20)) // the head
	.union(cylinder([0, -30, 0], [0, 30, 0], 6))
	.subtract(box([0, 0, 0], [30, 4, 4])); // a slot

using model = editor.open(bytes); // a .pvdb file
model.union(bolt, { scale: 0.5, rotation: [0, 0, 0.7071, 0.7071], move: [0, 40, 0] });

using core = model.copy().offset(-2); // 2 voxels smaller on every side
model.subtract(core); // leaves a shell
model.undo(); // solid again. Each call above is one step

const file = editor.save({ model, bolt }); // two grids, with coarser levels
```

A call that throws leaves the model as it was.

A shape can be any function that gives the distance of a point from the surface, negative
inside. It needs a box that the surface is in.

```ts
import { shape } from '@emcfarlane/picovdb/edit';

const torus = shape((x, y, z) => Math.hypot(Math.hypot(x, z) - 60, y) - 6, { min: [-66, -6, -66], max: [66, 6, 66] });
using ring = editor.create().union(torus);
for (let i = 0; i < 8; i++) {
	const half = (i * Math.PI) / 8;
	ring.union(bolt, { rotation: [0, Math.sin(half), 0, Math.cos(half)], move: [60 * Math.cos(2 * half), 0, -60 * Math.sin(2 * half)] });
}
```

Place the original each time, as here. A turn rounds off details of a voxel or two, unless it
is by 90°. After `offset`, edges can be off by half a voxel or more.

**Try it in the demo.** This makes half a shell of the model in the browser console of the
[live demo](https://emcfarlane.github.io/picovdb/demo/):

```js
const model = await scene.model;
const core = model.copy();
await kernels.offset(model, 2); // on the GPU, or model.offset(2)
model.subtract(core).subtract(box([4000, 0, 0], [4000, 4000, 4000]));
```

Assign another one to see it: `scene.model = (await scene.editor).create().union(sphere([0, 200, 0], 90))`.
Add `?budget=16` to the address to see a file stream into 16 MB of GPU memory.

### Paint

Each voxel of the surface can have a color, which stays with it through later edits.

```ts
import { sphere, triplanar } from '@emcfarlane/picovdb/edit';

// An image such as ImageData, projected along each axis and repeated every 200 voxels.
model.paint(triplanar(image, 200));

// The bite is red. Without a color it would be bare.
model.subtract(sphere([0, 300, 200], 80), { color: [0.8, 0.1, 0.1, 1] });

// Snow on all that faces up. The color is sRGB, and its alpha says how much it covers.
model.paint((point, normal) => [1, 1, 1, Math.max(normal[1], 0)]);
```

### Add your own data

Paint is a channel with the name `color`. You can add others, with up to 255 values for each
voxel of the surface.

```ts
// Roughness, metalness, glow, and clear coat. New surface gets the values at the end.
const material = model.channel('material', 'u8', 4, new Uint8Array([128, 0, 0, 0]));

// Make the voxel under the pointer polished metal. This is not a step to undo.
const hit = model.trace(eye, direction);
if (hit) model.array(material).set([20, 255, 0, 0], hit.surface * 4);
```

Copy `model.array(material)` to a buffer of its own after you write to it. Changes from edits
come with those of the [other arrays](#draw-a-model-while-it-changes). Read the buffer where a
ray hits:

```wgsl
@group(1) @binding(0) var<storage> materials: array<u32>;

fn hit_material(hit: PicoVDBHit) -> vec4f {
	var voxels: PicoVDBReadAccessor;
	picovdbReadAccessorInit(&voxels, hit.level.grid);
	picovdbReadAccessorGetLevelIndex(&voxels, hit.voxel); // finds the leaf of the voxel
	return unpack4x8unorm(materials[picovdbGetSurfaceIndex(&voxels, hit.voxel)]);
}
```

`editor.save` stores the channel, and `editor.open` reads it again. `fetchPicoVDB` and
`PicoVDBStream` load only the shape and the colors.

### Sculpt

A brush changes only the voxels near it, so it can follow a pointer.

```ts
import type { Vec3 } from '@emcfarlane/picovdb/edit';

let last: Vec3 | undefined;
canvas.onpointermove = (event) => {
	if (!event.buttons) return;
	const direction = directionOf(event); // of the ray through the pointer, with a length of 1
	// The surface from before the stroke, or the brush climbs up what it adds.
	const hit = model.trace(eye, direction, { beforeStroke: true });
	if (!hit) return;
	const at = eye.map((v, axis) => v + direction[axis] * hit.distance) as Vec3;
	model.stroke({ kind: 'add' }, [{ from: last ?? at, to: at, radius: 12 }]);
	last = at;
};
canvas.onpointerup = () => {
	model.endStroke(); // the whole stroke is one step to undo
	model.makeRoom(); // or an array may have to grow in the middle of the next stroke, which is slow
	last = undefined;
};
```

These are the other brushes:

```ts
model.stroke({ kind: 'carve', color: [0.8, 0.1, 0.1, 1] }, dabs); // takes away, and paints the cut
model.stroke({ kind: 'paint', color: [0.8, 0.1, 0.1, 1] }, dabs);
model.stroke({ kind: 'smooth', strength: event.pressure }, dabs); // a little with each call
model.stroke({ kind: 'move', strength: event.pressure }, dabs); // moves the surface from `from` to `to`
```

Sculpt in `u16`, the default for new models. A `u8` value has steps of 0.02 voxels, which is
more than a gentle smooth brush does in a call. Open such a file with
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

Edits of a whole model and mesh imports can take seconds. A GPU does most of their work
faster, with the same result but for rounding.

```ts
import { FillKernels } from '@emcfarlane/picovdb/kernels';
import { importSTL } from '@emcfarlane/picovdb/stl';

const kernels = new FillKernels(device); // the default limits are enough
await kernels.offset(model, 2); // don't change a model until the call that uses it is done
await kernels.union(model, bolt, { scale: 0.5 }); // or subtract, or intersect
const { bytes } = await importSTL(stl, { voxelsPerUnit: 8, kernels });
```

### Save often

A `Saver` keeps its last file, and only compresses what changed since.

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
threads of its own. Lend it those of your app with `picovdb_set_jobs` for a model and
`picovdb_saver_set_jobs` for a saver. To run large edits on the GPU, get the work from
`picovdb_fill_next` and translate the kernels [`wgsl/fill*.wgsl`](wgsl/) with `naga`.

## Development

The TypeScript library and the demo use [Bun](https://bun.sh).

```bash
bun install
zig build wasm     # the editor, the demo, and most tests need it
zig build test
bun run check      # type check
bun test           # GPU tests skip without an adapter, others without the wasm module
bun run dev        # serve the demo at http://localhost:8000, with the .pvdb files in data/
bun run build      # bundle only the file reader, ts/picovdb.ts, to dist/
bun run gen        # generate the structs after a change in laze/, which needs laze
```

`bun run dev` needs at least one `.pvdb` file in `data/`, so convert a model first.

## Related projects

- [OpenVDB](https://github.com/AcademySoftwareFoundation/openvdb) is the industry standard library for sparse volumes
- [NanoVDB](https://developer.nvidia.com/nanovdb) stores sparse volumes in a form optimized for GPUs
- [WebGPU NanoVDB](https://github.com/emcfarlane/webgpu-nanovdb) is a port of NanoVDB to WebGPU
