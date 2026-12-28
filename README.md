<div align="center" markdown="1">

<img src="https://raw.githubusercontent.com/emcfarlane/picovdb/main/bunny.png" alt="The Stanford bunny in slices, drawn with PicoVDB. The first has light and shadows, the next three are colored by level of detail, and the last glows where rays take many steps." width="640">

<sub>Left to right: light and shadows, three levels of detail, and the steps that each ray takes.</sub>

# PicoVDB

**A compact format for sparse volumes, optimized for real-time rendering on the web with WebGPU.**

[Live demo](https://emcfarlane.github.io/picovdb/viewer/) · [npm](https://www.npmjs.com/package/@emcfarlane/picovdb) · [How it works](#how-it-works) · [Get started](#convert-a-model) · [Modelling](#modelling)

</div>

> [!WARNING]
> The file format and the API can still change.

## Overview

PicoVDB stores only active voxels near a surface or inside fog. The rest takes almost no memory.

- **Small size.** The [Stanford bunny](http://graphics.stanford.edu/data/3Dscanrep/) is 28 MB
  with `f32` values at full resolution. NanoVDB takes 67 MB for the same values. With gzip, the
  files are 14 MB and 16 MB.
- **Shader-ready layout.** A file loads as six arrays for storage buffers. A WGSL library samples
  values, traces rays, and computes normals.
- **Fast ray tracing.** Rays cross empty blocks of 128³ voxels in one step. Distant parts of a model
  use coarser levels of detail.
- **View-dependent streaming.** The whole model appears first at a low resolution. Finer regions
  load where the camera looks, within a fixed memory budget.
- **Solids and fog.** Voxels store the signed distance to a surface or the density of fog. Both use
  the same tree, file format, and shader library.
- **Modelling and sculpting.** Solids support union, subtract, and intersect. Brushes add, carve,
  smooth, move, and paint.
- **Custom data.** Each voxel on the surface can store extra data, such as roughness.
- **Browser and native.** The editor is a Zig library with bindings for TypeScript, Swift, and C.

## How it works

A file holds one or more volumes, called grids. Each grid is a tree of cubes, called nodes. A node
is divided into slots, and a slot can hold a smaller node:

```
root    a list of upper nodes
upper   32³ slots, each 128³ voxels
lower   16³ slots, each 8³ voxels
leaf    8³ voxels
```

The tree reaches down to leaves only where voxels are active. Of the 191 million voxels in the
box around the bunny, 5.5 million are active. A lower node with its leaves is called a region.

All other voxels are outside or inside. The grid has one value for all that are outside and one
for all that are inside. There are three kinds of grids:

| Kind | Example | Value | Active voxels | Outside | Inside |
|---|---|---|---|--:|--:|
| `distance` | the bunny | voxels to the surface, negative inside | up to 3 from the surface | 3 | -3 |
| `density` | a cloud | how dense the fog is | in the fog | 0 | not used |
| `height` | a map | how high the ground is, one for each column | none | not used | not used |

Every slot of a node and every voxel of a leaf has two bits:

| `state` | `value` | Slot of a node | Voxel of a leaf |
|:-:|:-:|---|---|
| 0 | 0 | outside | outside |
| 1 | 0 | inside | inside |
| 0 | 1 | one value for all its voxels | active |
| 1 | 1 | a child node | active and on the surface |

A voxel and the next ones along x, y, and z are the corners of a cube. The voxel is on the surface
if the surface passes through that cube.

All sizes are in voxels. A file doesn't say how large a voxel is or where the model belongs in a
scene.

### Heights

Ground without caves or overhangs needs only one number for each column of voxels. A grid of heights
has no nodes. It is a table of tiles, each 128 x 128 cells wide. A cell is the square between four
columns. Heights are 16 bits, in steps of 1/128 voxel if the range is less than 512 voxels. A map of
8192 x 8192 columns of mountains is 83 MB with all levels.

In a file, each tile is a region. So levels and range requests work as they do for other grids. A
finer level can leave out tiles, for a map that has more detail in some places. A grid of heights is
the only grid of its file.

[Draw heights](#draw-heights) shows how to trace them.

### Levels of detail

A grid can have coarser levels. Each is a tree of its own with half the resolution of the one
before. The file has the coarsest level first. This is the file of a dragon, from start to end:

| Part of the file | Voxels across | Regions | Size |
|---|--:|--:|--:|
| Head and upper nodes | | | 12 KB |
| Level 5 | 69 | 8 | 23 KB |
| Level 4 | 132 | 8 | 91 KB |
| Level 3 | 258 | 10 | 368 KB |
| Level 2 | 510 | 20 | 1.4 MB |
| Level 1 | 1015 | 75 | 5.4 MB |
| Level 0, the full resolution | 2023 | 318 | 19.6 MB |

A pixel covers more voxels the further a ray goes. At each distance, the ray reads the coarsest
level whose voxels fit in the pixel. Where a pixel is as wide as 4 voxels of level 0, it reads
level 2. Close to the camera, it reads level 0.

A coarser level can lose parts of a solid that are thinner than its voxels.

### Range requests

Each region is compressed on its own. The head lists the grids and their upper nodes. Each upper
node says which bytes of the file hold its regions. A range request fetches only those bytes. This
is how `PicoVDBStream` loads the dragon:

1. The first request reads 64 KB. It contains the head, the upper nodes, and the coarsest level.
   That is enough to draw the whole dragon.
2. The stream looks for the regions in view that would add detail. It starts with those that
   replace the largest voxels on screen. Regions that are close together in the file share a
   request.
3. Each region that arrives is copied to GPU buffers of a fixed size. Until then, rays cross that
   part in the next coarser level that is loaded.
4. When the buffers are full, the stream first drops the regions that have been out of view the
   longest.

A dragon that is 770 pixels wide on screen needs 7.4 MB of the 26.9 MB file.

### Two layouts

[`laze/file.json`](laze/file.json) and [`laze/gpu.json`](laze/gpu.json) declare the two layouts
of the tree. [Laze](https://github.com/lazebuild/laze) generates the structs for Zig,
TypeScript, and WGSL from them.

- **In a file**, a region starts with the two bits of each slot and voxel. Its channels follow. A
  channel holds one kind of value. The first one holds the distances, densities, or heights. The others,
  such as colors, have values for all active voxels or only for those on the surface.
- **On the GPU**, the nodes are arrays of structs, and the values are packed into words. Each
  word of bits comes with the number of values before it. A shader finds a value with a single
  bit count.

## Convert a model

Open an STL mesh in the [live demo](https://emcfarlane.github.io/picovdb/viewer/) to convert it in
the browser. It stays on your device. The triangles of a mesh all have to face the same way. Small
holes do no harm. In your own app, use `importSTL` from `@emcfarlane/picovdb/stl`.

For NanoVDB files, use the command `picovdb`. It reads uncompressed files with `float` values or
colors, and STL meshes too. Each [release](https://github.com/emcfarlane/picovdb/releases/latest)
has it for macOS, Linux, and Windows:

```bash
# For other systems, put x86_64-macos, aarch64-linux, x86_64-linux, or x86_64-windows.
curl -LO https://github.com/emcfarlane/picovdb/releases/latest/download/picovdb-aarch64-macos.tar.gz
tar -xzf picovdb-aarch64-macos.tar.gz
```

On Windows, run the commands in Git Bash. On a Mac, unpack the file with `tar` even if a browser
downloaded it. macOS blocks the program if Finder unpacked it.

To build it from this repository instead, run `zig build -Doptimize=ReleaseSafe` with Zig 0.17.1.
Then use `./zig-out/bin/picovdb` in place of `./picovdb`.

```bash
# A NanoVDB file of a surface or of fog. The type is u8, u16, f16, or f32, the default.
./picovdb convert --type u8 bunny.nvdb bunny.pvdb

# A sequence. Each NanoVDB file is a frame, in the order given. A shell sorts them by name, so number
# them with leading zeros. --grids picks the grids to take from each file.
# --levels 0 adds no coarser levels, as they only help from far away.
./picovdb convert --type u8 --levels 0 --grids density,flame fire.*.nvdb fire.pvdb

# Fog with colors. The grid color has three floats for each voxel. If --grids names it, it becomes
# the grids color.r, color.g, and color.b. The viewer needs them to be the last ones.
./picovdb convert --type u8 --grids density,color cloud.nvdb cloud.pvdb

# An STL mesh. A voxel is 0.05 units of the mesh wide. The rotation turns z-up into y-up.
./picovdb mesh --voxel 0.05 --rotate-x -90 skeleton.stl skeleton.pvdb

# Heights of the ground: 32-bit floats, row by row from north to south, with west first. NaN is no
# height. The source ends with how many there are along x and z. Here they are 10 m apart.
./picovdb heights --voxel 10 hills.f32:8192x8192 hills.pvdb

# A map with more detail in one place. After the size comes the place of the first column, then the
# level. The columns of all.f32 are 8 voxels apart, as it is for level 3. The place counts them in its
# own level. The coarsest source has to cover everything.
./picovdb heights --voxel 10 all.f32:1025x1025:0,0:3 town.f32:2049x2049:3072,1024 map.pvdb
```

`picovdb heights` always makes all levels. The two other commands add
[coarser levels](#levels-of-detail) until one is at most 128 voxels across. To add them later, pass
`--levels 0` first:

```bash
# Only the full resolution, 4.0 MB
./picovdb convert --type u8 --levels 0 bunny.nvdb full.pvdb

# With all levels, 5.5 MB
./picovdb levels full.pvdb bunny.pvdb
```

## Draw it

```bash
npm install @emcfarlane/picovdb
```

In TypeScript, set `lib` to `esnext` and `dom`. TypeScript 5 and 6 also need the package
`@webgpu/types`, named in `types`.

Load the file and copy each array to a storage buffer:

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

Rays also need two textures. The GPU makes them from the buffers. They take at least 729 bytes for
each leaf and 16 KB for each region:

```ts
import { PicoVDBTextures } from '@emcfarlane/picovdb/textures';

const { leaps, bricks, sampler } = PicoVDBTextures.fromFile(device, buffers, file);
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
@group(0) @binding(8) var picovdb_leaps: texture_3d<u32>;
@group(0) @binding(9) var picovdb_bricks: texture_3d<f32>;
@group(0) @binding(10) var picovdb_sampler: sampler;

// The light from the first grid of the file. All sizes are in voxels. The model is between
// boundsMin and boundsMax of file.grids[0]. spread is how much wider a pixel gets per voxel
// of distance. It is 2 * tan(fov / 2) / height for an image with that many rows.
fn surface_light(eye: vec3f, direction: vec3f, spread: f32, to_sun: vec3f) -> vec3f {
	// From 0 to 1e5 along the ray. The width at the eye is 0.
	let ray = PicoVDBRay(eye, 0.0, direction, 1e5, 0.0, spread);
	let hit = picovdbTrace(0u, ray);
	if (!hit.hit) { return vec3f(0.0); }

	// Smooth across voxels, unlike hit.normal. Using both costs more than using one.
	let normal = normalize(picovdbHitNormal(ray, hit));

	// The color is linear. All of it is 0 where the surface has no paint.
	let paint = picovdbHitColor(ray, hit);
	let albedo = mix(vec3f(0.8), paint.rgb, paint.a);

	// This ray keeps its width. It stays in the level that was hit.
	let width = hit.distance * spread;
	let start = eye + direction * hit.distance + normal * max(0.01, width);
	let shadow = picovdbTrace(0u, PicoVDBRay(start, 0.0, to_sun, 1e5, width, 0.0));
	return select(albedo * max(dot(normal, to_sun), 0.0), vec3f(0.0), shadow.hit);
}
```

The last two numbers of a `PicoVDBRay` are the width of the pixel at the start and how much wider
it gets per voxel. They pick the level. If both are 0, the ray reads the full resolution.

To read the distance at a point without a ray, use `picovdbSampleTrilinear`.

### Draw fog

Fog has no surface to hit. A ray adds up the densities on its way instead. It goes from leaf to leaf
and leaps over empty space. In a leaf it takes about one sample for each voxel. A shader that draws
only fog doesn't read `picovdb_lowers` and `picovdb_leaves`. If its pipeline has the layout `auto`,
leave them out of the bind group.

```wgsl
// Fog in front of a color. End the ray at the surface that has the color.
fn fog_over(color: vec3f, ray: PicoVDBRay) -> vec3f {
	var fog = picovdbFogStart(1u, ray); // the second grid
	var light = vec3f(0.0);
	var passed = 1.0; // how much of the color gets through
	while (passed > 0.01 && picovdbFogNext(&fog)) {
		// No samples in empty space, and only one in a slot with the same density all over.
		for (var i = 0u; i < fog.sample_count; i++) {
			let density = picovdbFogDensity(&fog, fog.start + (f32(i) + 0.5) * fog.step_size);
			let through = exp(-density * fog.step_size * EXTINCTION);
			light += passed * (1.0 - through) * FOG_COLOR;
			passed *= through;
		}
	}
	return light + passed * color;
}

// The share of sunlight that reaches a point through the fog. The ray ends once it is below 1%.
fn sunlight(position: vec3f, to_sun: vec3f) -> f32 {
	// A ray that is 4 voxels wide is faster. Shadows in fog are too soft to show the difference.
	let ray = PicoVDBRay(position, 0.0, to_sun, 1e5, 4.0, 0.0);
	return exp(-EXTINCTION * picovdbFogDepth(1u, ray, 5.0 / EXTINCTION));
}
```

[`viewer/scene.wgsl`](viewer/scene.wgsl) draws solids, fog and the ground with soft shadows.

### Draw heights

Heights are in two textures of their own, which `PicoVDBTextures` makes too. They take 45 KB for each
tile. The views need the dimension, also if there is only one layer:

```ts
const { heights, tops } = PicoVDBTextures.fromFile(device, buffers, file);
const views = [heights, tops].map((texture) => texture.createView({ dimension: '2d-array' }));
```

Put `picovdbHeightsWgsl` after `picovdbWgsl`, both from `@emcfarlane/picovdb/shaders`:

```wgsl
@group(0) @binding(11) var picovdb_heights: texture_2d_array<u32>;
@group(0) @binding(12) var picovdb_tops: texture_2d_array<u32>;

fn ground_light(eye: vec3f, direction: vec3f, spread: f32, to_sun: vec3f) -> vec3f {
	let ray = PicoVDBRay(eye, 0.0, direction, 1e5, 0.0, spread);
	let hit = picovdbTraceHeights(0u, ray);
	if (!hit.hit) { return vec3f(0.0); }
	let normal = normalize(picovdbHeightNormal(ray, hit));

	// Also a bit back to the eye. Two levels don't meet exactly, and the normal alone leaves dark lines.
	let width = hit.distance * spread;
	let start = eye + direction * hit.distance + (normal - direction) * max(0.05 * hit.level.scale, width);
	let shadow = picovdbTraceHeights(0u, PicoVDBRay(start, 0.0, to_sun, 1e5, width, 0.0));
	return select(vec3f(0.8) * max(dot(normal, to_sun), 0.0), vec3f(0.0), shadow.hit);
}
```

The ground is solid down to the bottom of its box. A ray that starts in it hits at once, so keep the
camera above it. A [stream](#load-what-is-in-view) knows how high the ground is, in the finest level
that is loaded there:

```ts
eye[1] = Math.max(eye[1], (stream.heightAt(0, eye[0], eye[2]) ?? -Infinity) + 2);
```

The [viewer](https://emcfarlane.github.io/picovdb/viewer/) opens files of heights too. It moves over
them as a map app does: the ground follows the pointer, also while it zooms.

### Color the fog

A fog grid has one number for each voxel. To give each voxel a color, add three more fog grids for
its red, green, and blue. [`picovdb convert`](#convert-a-model) makes them from a grid of colors.
The march through the density then reads the colors on its way:

```wgsl
// The value of a fog grid at t. Each call goes on from the last one, so t must not get smaller.
fn fog_at(fog: ptr<function, PicoVDBFog>, t: f32) -> f32 {
	while ((*fog).end <= t && picovdbFogNext(fog)) {}
	return picovdbFogDensity(fog, t);
}

fn colored_fog_over(color: vec3f, ray: PicoVDBRay) -> vec3f {
	var fog = picovdbFogStart(0u, ray);
	var red = picovdbFogStart(1u, ray);
	var green = picovdbFogStart(2u, ray);
	var blue = picovdbFogStart(3u, ray);
	var light = vec3f(0.0);
	var passed = 1.0;
	while (passed > 0.01 && picovdbFogNext(&fog)) {
		if (fog.sample_count == 0u) { continue; }
		// One for each voxel, also in a slot with the same density all over. Its colors can differ.
		let count = ceil((fog.end - fog.start) / fog.level.scale);
		let step_size = (fog.end - fog.start) / count;
		for (var i = 0.0; i < count; i += 1.0) {
			let t = fog.start + (i + 0.5) * step_size;
			let through = exp(-picovdbFogDensity(&fog, t) * step_size * EXTINCTION);
			light += passed * (1.0 - through) * vec3f(fog_at(&red, t), fog_at(&green, t), fog_at(&blue, t));
			passed *= through;
		}
	}
	return light + passed * color;
}
```

Fog with colors takes about four times the GPU memory of fog without. Outside of the fog the colors
are black, so its edge gets slightly darker.

If one number decides the color, such as a temperature, store only that and work out the color in
the shader. [`viewer/fire.wgsl`](viewer/fire.wgsl) does so for flames, which also give off light.

### Load what is in view

`PicoVDBStream` makes the [range requests](#range-requests) for you. Its buffers never grow.

```ts
import { PicoVDBStream, frustumPlanes } from '@emcfarlane/picovdb/stream';

const stream = await PicoVDBStream.open(device, 'dragon.pvdb', {
	budget: 64 << 20, // bytes of GPU memory for leaves, values, and textures
	onload: requestFrame, // for apps that draw only when something changes
});
const { grids, roots, uppers, lowers, leaves, values } = stream.buffers; // bind them once
const { leaps, bricks, sampler } = stream.textures; // these too

function frame() {
	// The camera, in voxels. spread is the same as in the shader above.
	// Give one view for each place that shows the model. If the file has more grids, such as colors,
	// give one for each of them, with its index as grid.
	stream.update([{ eye, spread, planes: frustumPlanes(clipFromVoxel) }]);
	// Trace as above.
}
```

`open` returns once the coarsest level is loaded. Use a file with coarser levels and a server that
answers range requests. From any other server, the stream downloads the whole file.

Add `?budget=16` to the address of the [live demo](https://emcfarlane.github.io/picovdb/viewer/) to
stream its models into 16 MB.

### Play a sequence

A sequence is a `.pvdb` file with many frames. Each frame can hold any volumes: solids, with or
without paint, and fog. `PicoVDBSequence` shows one frame at a time and loads the next ones ahead:

```ts
import { PicoVDBSequence } from '@emcfarlane/picovdb/sequence';

const sequence = await PicoVDBSequence.open(device, 'sequence.pvdb');
const { grids, roots, uppers, lowers, leaves, values } = sequence.buffers; // bind them once
const { leaps, bricks, sampler } = sequence.textures; // these too

let next = 0;
let due = 0;

function frame(seconds: number) {
	// Play 30 frames per second. If the next one isn't loaded yet, the current one stays.
	if (seconds >= due && sequence.show(next)) {
		next = (next + 1) % sequence.frameCount;
		due = Math.max(due + 1 / 30, seconds);
	}
	// Trace solids and draw fog as above.
}
```

All frames use the same buffers and textures, which have room for the largest frame. Shaders see only
the frame that shows. Its grids have the indices 0, 1, and so on, in the order of `sequence.names`.

A new frame starts at each grid that has the name of the first grid. For example, a file with the
grids `density`, `flame`, `density`, and `flame` has two frames. To make a sequence, give
[`picovdb convert`](#convert-a-model) one NanoVDB file for each frame.

Or make one from [models](#modelling) in TypeScript. `save` needs a different name for each, so give
all frames the same name after it:

```ts
import { decodePicoVDB, encodePicoVDB } from '@emcfarlane/picovdb';

const file = await decodePicoVDB(editor.save({ 0: first, 1: second })); // in the order of the numbers
file.names.fill('model');
const sequence = await encodePicoVDB(file);
```

The viewer has an example of fire. [`viewer/fire.wgsl`](viewer/fire.wgsl) draws its smoke, and the
flames that light it.

### Bend a model

A cage is a grid of points around a solid. Move the points, and the solid bends with them. It keeps
its voxels and its paint, and nothing is converted again. Bones can move the points, as they move a
mesh in glTF:

```ts
import { PicoVDBCage } from '@emcfarlane/picovdb/cage';
import { PicoVDBSkin } from '@emcfarlane/picovdb/skin';

const cage = new PicoVDBCage(device, file); // needs the whole file, not a stream
// A mesh of the same shape, in voxels. Each vertex has 4 bones and a weight for each.
const skin = new PicoVDBSkin(cage, { positions, joints, weights });

function frame(encoder: GPUCommandEncoder) {
	skin.move(encoder, boneMatrices);
	// Or without bones: cage.move((x, y, z) => [x + 9 * Math.sin(y / 40), y, z]);
	const pass = encoder.beginRenderPass(descriptor);
	pass.setPipeline(pipeline); // has PicoVDBCage.vertexBuffers, a depth test, and cullMode 'front'
	pass.setBindGroup(0, group); // the bindings of the model, cage.uniforms, and cage.points
	cage.draw(pass, 1); // where the model is nearest, a pixel is 1 voxel wide
	pass.end();
}
```

`picovdbTrace` can't find a model that bends, as it looks for the leaves where they were before.
The rasterizer draws them instead. Put `picovdbCageWgsl` from `@emcfarlane/picovdb/shaders` after
`picovdbWgsl`, and declare two more bindings:

```wgsl
@group(0) @binding(11) var<uniform> picovdb_cage: PicoVDBCage;
@group(0) @binding(12) var picovdb_cage_points: texture_3d<f32>;
```

- `picovdbCageVertex` moves the corners of the leaves. Call it in the vertex shader.
- `picovdbCageFind` looks for the surface. Call it in the fragment shader.
- `picovdbCageSolve` works out the exact hit, with the normal for the light.

[`wgsl/cage.wgsl`](wgsl/cage.wgsl) starts with both shaders. They don't read `picovdb_leaps`.

The viewer has two examples: an armadillo with bones that walks and runs, and a bunny that wobbles
without any. [`viewer/figure.wgsl`](viewer/figure.wgsl) draws them, and their shadows.

## Modelling

An `Editor` makes and edits solids. It can't open fog. All sizes are in voxels.

```ts
import { Editor, box, cylinder, sphere } from '@emcfarlane/picovdb/edit';

const editor = await Editor.load(); // the edits below need no await and no GPU

using bolt = editor.create()
	.union(sphere([0, 0, 0], 20)) // the head
	.union(cylinder([0, -30, 0], [0, 30, 0], 6))
	.subtract(box([0, 0, 0], [30, 4, 4])); // a slot

using model = editor.open(bytes); // a .pvdb file
// Scaled, then turned, then moved. The rotation is a quaternion in the order x, y, z, w.
model.union(bolt, { scale: 0.5, rotation: [0, 0, 0.7071, 0.7071], move: [0, 40, 0] });

using core = model.copy().offset(-2); // 2 voxels smaller on every side
model.subtract(core); // leaves a shell
model.undo(); // takes back the last call. The model is solid again

const file = editor.save({ model, bolt }); // one file with two grids and their coarser levels
```

If a call throws, the model stays as it was. Undo keeps up to 64 MiB of steps. Change that with
`model.setUndoLimit(bytes)`.

The editor and the STL import run in a WebAssembly module, which is in the package. Vite 8 and
webpack find it by themselves. For the dev server of an older Vite, add
`optimizeDeps: { exclude: ['@emcfarlane/picovdb'] }` to its config. With another bundler, or in Node,
load the module before the first use:

```ts
import { initWasm } from '@emcfarlane/picovdb/wasm';

// esbuild and Bun, with their `file` loader for .wasm. If the script isn't in the folder of the page,
// set --public-path to the folder of the script.
import wasmURL from '@emcfarlane/picovdb/picovdb.wasm';
await initWasm({ wasmURL });

// Node
await initWasm({ wasmBinary: await readFile(new URL(import.meta.resolve('@emcfarlane/picovdb/picovdb.wasm'))) });
```

To make any other shape, write a function that returns the distance from a point to the surface.
Inside, the distance is negative. `min` and `max` are the corners of a box that contains the whole
surface.

```ts
import { shape } from '@emcfarlane/picovdb/edit';

const torus = shape((x, y, z) => Math.hypot(Math.hypot(x, z) - 60, y) - 6, { min: [-66, -6, -66], max: [66, 6, 66] });
using ring = editor.create().union(torus);
for (let i = 0; i < 8; i++) {
	const half = (i * Math.PI) / 8;
	ring.union(bolt, { rotation: [0, Math.sin(half), 0, Math.cos(half)], move: [60 * Math.cos(2 * half), 0, -60 * Math.sin(2 * half)] });
}
```

Place the original each time, not a copy that is already placed. Each placement rounds off details
of a voxel or two. Only moves by whole voxels and turns by 90° are exact. After `offset`, edges can
be off by half a voxel or more.

To try it, open the browser console of the [live demo](https://emcfarlane.github.io/picovdb/viewer/).
This cuts the model in half and leaves only a shell:

```js
const model = await scene.model;
const core = model.copy();
await kernels.offset(model, 2); // on the GPU, or model.offset(2)
model.subtract(core).subtract(box([4000, 0, 0], [4000, 4000, 4000]));
```

To see another model, assign it:

```js
scene.model = (await scene.editor).create().union(sphere([0, 200, 0], 90));
```

### Measure distances

`closest` finds the place on the surface that is closest to a point. Use it for collisions, or to
keep a camera out of a model. It reads the model directly. Nothing has to be computed first.

```ts
// Push a ball with a radius of 5 voxels out of the model. The distance is negative inside.
const { distance, normal } = model.closest(center, { maxDistance: 50 });
if (distance < 5) for (const axis of [0, 1, 2]) center[axis] += normal[axis] * (5 - distance);
```

Set `maxDistance` to limit the search. Near the surface a call takes microseconds. In the middle of
a ball with a radius of 400 voxels, it takes about a second without a limit. If nothing is within
`maxDistance`, the distance is `maxDistance`, or `-maxDistance` inside. The normal is then 0.

Joined solids should overlap. Solids that only touch keep a surface between them.

The distance to the surface is measured to an accuracy of 0.02 voxels. Voxels round off sharp edges.
The surface there can be almost a voxel inside the original shape.

### Paint

Every voxel on the surface can have a color. Later edits keep the colors.

```ts
import { sphere, triplanar } from '@emcfarlane/picovdb/edit';

// Projects an image, such as ImageData, along each axis. It repeats every 200 voxels.
model.paint(triplanar(image, 200));

// The bite is red. Without a color it would be bare.
model.subtract(sphere([0, 300, 200], 80), { color: [0.8, 0.1, 0.1, 1] });

// Snow on everything that faces up. Colors are sRGB. Alpha is how much the paint covers.
model.paint((point, normal) => [1, 1, 1, Math.max(normal[1], 0)]);
```

### Add your own data

Paint is the channel with the name `color`. A channel of your own has up to 255 numbers for each
voxel on the surface:

```ts
// Roughness, metalness, glow, and clear coat. New surface gets the values of the last argument.
const material = model.channel('material', 'u8', 4, new Uint8Array([128, 0, 0, 0]));

// Make the voxel under the pointer polished metal. undo doesn't revert this.
const hit = model.trace(eye, direction);
if (hit) model.array(material).set([20, 255, 0, 0], hit.surface * 4);
```

Copy the array to a buffer of its own each time you write to it. After an edit, copy only what
[`takeChanges`](#draw-a-model-while-it-changes) returns. This shader reads the buffer where a ray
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

`editor.save` and `editor.open` keep the channel. All other readers skip it, so a file that you write
with `encodePicoVDB` doesn't have it.

### Sculpt

Call `stroke` each time the pointer moves. It changes only the voxels near the brush.

```ts
import type { Vec3 } from '@emcfarlane/picovdb/edit';

let last: Vec3 | undefined;
canvas.onpointermove = (event) => {
	if (!event.buttons) return;
	const direction = directionOf(event); // from the eye through the pointer, with a length of 1
	// Trace the surface from before the stroke. Otherwise the brush climbs up what it adds.
	const hit = model.trace(eye, direction, { beforeStroke: true });
	if (!hit) return;
	const at = eye.map((v, axis) => v + direction[axis] * hit.distance) as Vec3;
	model.stroke({ kind: 'add' }, [{ from: last ?? at, to: at, radius: 12 }]);
	last = at;
};
canvas.onpointerup = () => {
	model.endStroke(); // undo takes back the whole stroke
	model.makeRoom(); // grows arrays that are nearly full
	last = undefined;
};
```

These are the other brushes. `dabs` is a list like the one above:

```ts
model.stroke({ kind: 'carve', color: [0.8, 0.1, 0.1, 1] }, dabs); // cuts into the surface and paints the cut
model.stroke({ kind: 'paint', color: [0.8, 0.1, 0.1, 1] }, dabs);
model.stroke({ kind: 'smooth', strength: event.pressure }, dabs); // smooths a little more with each call
model.stroke({ kind: 'move', strength: event.pressure }, dabs); // moves the surface from `from` to `to`
```

Sculpt with `u16` values, the default for new models. In the bunny, `u8` values are 0.02 voxels
apart. That is too coarse for a gentle smooth brush. To sculpt a `u8` file, open it with
`editor.open(bytes, { format: 'u16' })`.

### Draw a model while it changes

A model has the same arrays as a loaded file, at full resolution only. Before each frame, copy
what changed and update the textures:

```ts
for (const { array, size, offset, bytes } of model.takeChanges()) {
	// The arrays are in the order of the bindings above. An array that grew needs a new buffer.
	if (buffers[array]?.size !== size) {
		buffers[array] = createBuffer(size);
		textures?.destroy();
		textures = undefined;
	}
	device.queue.writeBuffer(buffers[array], offset, bytes);
}
textures ??= new PicoVDBTextures(device, buffers); // bind the new ones
textures.updateModel(model, model.takeChangedRegions());
```

### Run large edits on the GPU

Mesh imports and edits of a whole model can take seconds. `FillKernels` does most of the work on the
GPU for mesh imports, `offset`, and edits with another model. The results differ only by rounding.

```ts
import { FillKernels } from '@emcfarlane/picovdb/kernels';
import { importSTL } from '@emcfarlane/picovdb/stl';

const kernels = new FillKernels(device); // the default limits are enough for 3.7 million triangles
await kernels.offset(model, 2); // wait for it before you change the model again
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

Build the library for Apple platforms with `zig build xcframework`. Add it to your app together
with [`swift/PicoVDB.swift`](swift/PicoVDB.swift):

```swift
let model = try PicoVDB.Model(opening: Data(contentsOf: url), valueType: .u16)
model.setThreads(4) // the result is the same with any number
try model.stroke(.init(.add), [.init(from: [20, 20, 0], to: [40, 20, 0], radius: 12)])
model.endStroke()

// You can edit while the file is written. A queue with a higher priority makes brushes stall.
let saver = try PicoVDB.Saver()
try saver.copy([(name: "model", model: model)])
DispatchQueue.global(qos: .utility).async {
	do { try saver.write().write(to: url) } catch { print(error) }
}
```

[`include/picovdb.h`](include/picovdb.h) has the same functions for C. The library starts no
threads of its own. To share its work between threads of your app, call `picovdb_set_jobs` for a
model and `picovdb_saver_set_jobs` for a saver.

For large edits on the GPU, translate the kernels [`wgsl/fill*.wgsl`](wgsl/) to your shader
language with [naga](https://github.com/gfx-rs/wgpu/tree/trunk/naga). `picovdb_fill_next` returns
the work for them.

### Use hardware ray tracing

A native app can trace rays with Metal, Vulkan, or Direct3D 12. `picovdb_surface_leaves` lists the
leaves of a region that have a surface. Each entry has a bounding box and the index of the leaf.
All three can read the boxes straight from the list. Its stride is 32 bytes.

1. Build an acceleration structure for each region that `picovdb_take_changed_regions` returns. At
   first it returns all regions. After an edit, it returns only the ones to build again.
2. Make the bricks of the same leaves with [`wgsl/store_bricks.wgsl`](wgsl/store_bricks.wgsl). A
   brick is a small 3D texture with the distances in a leaf. The first voxels of a region are also
   in the bricks of the regions before it. So make those again too, for the leaves that touch the
   region.
3. Write an intersection shader that calls `picovdbFind` for the brick of its leaf. It keeps the
   leaf and the distance in the payload of the ray.
4. Once the ray is done, call `picovdbSolve` for the nearest hit. It works out the exact distance
   and the normal. Shadow and occlusion rays don't need it. Don't call it in the intersection
   shader, where it runs for many leaves per ray: frames took 1.4 to 1.7 times as long in a trial on
   an M2.
5. Show the new structures and bricks in the same frame as the changes from `picovdb_take_changes`.
   An edit can move leaves in their array.

This is the first step in Swift with Metal, with the jobs for the second:

```swift
let changed = model.takeChangedRegions() // all regions at first
var bricks: [SIMD4<UInt32>] = [] // storeBricks takes the leaf, its brick, and the grid
for region in changed {
	let leaves = model.surfaceLeaves(of: region)
	bricks += leaves.map { SIMD4($0.index, $0.index, 0, 0) }
	if leaves.isEmpty { structures[region] = nil; continue }
	let boxes = MTLAccelerationStructureBoundingBoxGeometryDescriptor()
	boxes.boundingBoxBuffer = device.makeBuffer(bytes: leaves, length: leaves.count * 32)
	boxes.boundingBoxStride = 32
	boxes.boundingBoxCount = leaves.count
	boxes.primitiveDataBuffer = boxes.boundingBoxBuffer // gives your intersection function the leaf
	boxes.primitiveDataStride = 32
	boxes.primitiveDataElementSize = 32
	structures[region] = build(boxes)
}
// The leaves of the regions before these that touch them.
let steps = (1..<8 as Range<Int32>).map { SIMD3($0 >> 2, $0 >> 1 & 1, $0 & 1) }
for region in Set(changed.flatMap { region in steps.map { region &- $0 &* 128 } }).subtracting(changed) {
	let touching = steps.filter { changed.contains(region &+ $0 &* 128) }
	for leaf in model.surfaceLeaves(of: region) {
		let slot = (SIMD3<Int32>(SIMD3(leaf.min.0, leaf.min.1, leaf.min.2)) &- region) &>> 3 // 0 to 15
		if touching.contains(where: { all(slot .>= $0 &* 15) }) { bricks.append(SIMD4(leaf.index, leaf.index, 0, 0)) }
	}
}
```

These are the third and fourth in Metal. naga translates the functions of
[`wgsl/picovdb.wgsl`](wgsl/picovdb.wgsl), and adds the arrays and textures that each one reads as its
last arguments. Here they come from `Arrays`, an argument buffer of your own. The structures of the
regions go into one instance structure, so the function, the intersector and the function table all
need the tag `instancing`: without it no ray hits, and Metal reports no error.

```metal
struct SurfaceLeaf { packed_float3 min, max; uint index, pad; }; // picovdb_surface_leaf
struct Nearest { uint leaf; float distance; };
struct BoxResult { bool accept [[accept_intersection]]; float distance [[distance]]; };

[[intersection(bounding_box, instancing)]]
BoxResult findInLeaf(float3 origin [[origin]], float3 direction [[direction]],
		float tmin [[min_distance]], float tmax [[max_distance]], const device SurfaceLeaf* box [[primitive_data]],
		ray_data Nearest& nearest [[payload]], constant Arrays& a [[buffer(0)]]) {
	// The part of the ray in the box.
	float3 inverse = 1 / select(direction, 1e-20, direction == 0);
	float3 to_min = (box->min - origin) * inverse, to_max = (box->max - origin) * inverse;
	float3 near = min(to_min, to_max), far = max(to_min, to_max);
	float enter = max3(near.x, near.y, near.z), leave = min3(far.x, far.y, far.z);
	PicoVDBRay ray = { origin, max(tmin, enter), direction, min(tmax, leave), 0, 0 };
	if (ray.tmin > ray.tmax) return { false, 0 };

	int3 first = int3(float3(box->min)) & -8; // voxel of the leaf
	bool is_start = tmin > enter;
	PicoVDBBrickScale scale = picovdbGetBrickScale(0, direction, a.grids, a.bricks, a.sizes);
	PicoVDBFound found = picovdbFind(scale, box->index, first, ray, is_start, 1, a.bricks, a.linear);
	if (found.hit) nearest = { box->index, found.distance };
	return { found.hit, found.distance };
}

// The exact hit of a ray that found something. Its normal isn't normalized.
PicoVDBHit solve(PicoVDBRay ray, Nearest nearest, constant Arrays& a) {
	PicoVDBReadAccessor leaf;
	picovdbReadAccessorInitLeaf(leaf, 0, nearest.leaf, a.roots, a.lowers, a.leaves, a.sizes);
	return picovdbSolve(leaf, nearest.leaf, ray, nearest.distance,
		a.grids, a.roots, a.uppers, a.lowers, a.leaves, a.values, a.bricks, a.linear, a.sizes);
}
```

Give both the same ray, in voxels of the model. The direction can have any length.

### Use heights in a native app

`picovdb_heights_open` opens a file of [heights](#draw-heights) to read. In Swift:

```swift
let ground = try PicoVDB.Heights(opening: Data(contentsOf: url))
let point = try ground.at(x: 310.5, z: 96) // the height and the slopes, or nil outside of the ground
let rows = try ground.rows(level: 2) // every fourth column along x and z
```

- **Hardware ray tracing.** Build an acceleration structure from the boxes of all pages of level 0,
  which `picovdb_heights_get_boxes` lists. On an M2 it takes about 2 bytes for each cell. Where level 0
  has no tile, take the boxes of the next level. In the intersection shader, step from cell to cell
  and call `picovdbHeightCell` of [`wgsl/heights.wgsl`](wgsl/heights.wgsl). End only at the sides of
  the box along x and z: flat ground has a box without any height, and rounding can put the hit just
  after its end. For the light, fill a `PicoVDBHit` as the end of `picovdbTraceHeights` does, and call
  `picovdbHeightNormal`. Rays from below the ground pass through its bottom.
- **Ground and models in one picture, without that hardware.** Trace the ground first, and give its
  distance to `picovdbTrace` as the `tmax` of the ray.
- **Physics.** `picovdb_heights_get_info` has the size and the range of a level, and
  `picovdb_heights_get_rows` its heights. Box3D takes y up, and height fields next to each other need
  the same lowest and highest height. MuJoCo takes z up, heights from 0 to 1, and a base that is more
  than 0 deep.
- **Paint.** Files of heights have no colors. In an array of your own, column (x, z) of a tile can be
  item `page * 16384 + z * 128 + x`.

## Development

The TypeScript library and the viewer use [Bun](https://bun.sh).

```bash
bun install
zig build wasm     # the editor, the viewer, and most tests need it
zig build test
bun run check      # type check
bun test           # skips the GPU tests without a GPU
bun run dev        # serve the viewer at http://localhost:8000
bun run build      # build the npm package
scripts/test_package.sh # install the package in an empty app and use it
bun run gen        # generate the structs from laze/ with the laze command
```

Before `bun run dev`, download the example models to `data/`:

```bash
gh release download 0.0.2 --pattern '*.pvdb' --pattern '*.glb' --dir data
```

The viewer opens other `.pvdb` and `.stl` files with **Open a file**. For a `.pvdb` file in `data/`,
you can also add its name to the address, such as `?model=sphere.pvdb`.

### Release

1. Set `version` in `package.json` with a pull request, and merge it.
2. Once the checks of `main` pass, publish a GitHub release whose tag is the version, such as
   `gh release create 0.1.0 --target main --generate-notes`. Add `--prerelease` for one that
   `npm install` shouldn't pick by itself.
3. [`release.yml`](.github/workflows/release.yml) builds the package, tests it, and stages it on npm.
   It also adds the command `picovdb` for each system to the GitHub release.
4. Approve it on npmjs.com, or with `npm stage list` and `npm stage approve <id>`.

## Related projects

- [OpenVDB](https://github.com/AcademySoftwareFoundation/openvdb) is the industry standard library for sparse volumes
- [NanoVDB](https://developer.nvidia.com/nanovdb) stores sparse volumes in a form optimized for GPUs
- [WebGPU NanoVDB](https://github.com/emcfarlane/webgpu-nanovdb) is a port of NanoVDB to WebGPU
