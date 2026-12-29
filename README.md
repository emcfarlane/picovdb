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
- **Modelling and sculpting.** Solids support union, subtract, and intersect, with sharp edges or
  round seams. You can also draw, cut, and paint along a path. Brushes build up clay, flatten, smooth,
  and move. Each can work on two mirrored sides at once. In Swift and
  C, a function of your own can be a brush too.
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
| `points` | sand | how many points the leaf has up to the end of the voxel | around the points | 0 | not used |

Every slot of a node and every voxel of a leaf has two bits:

| `state` | `value` | Slot of a node | Voxel of a leaf |
|:-:|:-:|---|---|
| 0 | 0 | outside | outside |
| 1 | 0 | inside | inside |
| 0 | 1 | one value for all its voxels | active |
| 1 | 1 | a child node | active and on the surface |

A voxel and the next ones along x, y, and z are the corners of a cube. The voxel is on the surface
if the surface passes through that cube.

Points also have a position each: x, y, and z in their voxel. With 8 bits for each, the default, a
position is exact to 1/510 of a voxel, and with 16 bits to 1/131070. As `f32` it stays as the source
has it. A point takes 4, 8, or 16 bytes on the GPU. `f16` takes 8 bytes too, but is less exact than
`u16`. The positions follow the values, voxel by voxel. A leaf has room for 65535 points.

All sizes are in voxels. A file doesn't say how large a voxel is or where the model belongs in a
scene.

### Levels of detail

A grid of distances or densities can have coarser levels. Each is a tree of its own with half the
resolution of the one before. The file has the coarsest level first. This is the file of a dragon,
from start to end:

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
  channel holds one kind of value. The first one holds the distances, the densities, or how many
  points there are. The others, such as colors, have values for all active voxels, for those on
  the surface, or for each point.
- **On the GPU**, the nodes are arrays of structs, and the values are packed into words. Each
  word of bits comes with the number of values before it. A shader finds a value with a single
  bit count.

## Convert a model

Open an STL mesh in the [live demo](https://emcfarlane.github.io/picovdb/viewer/) to convert it in
the browser. It stays on your device. The triangles of a mesh all have to face the same way. Small
holes do no harm. In your own app, use `importSTL` from `@emcfarlane/picovdb/stl`.

For NanoVDB files, use the command `picovdb`. It reads uncompressed files with `float` values or
colors, and STL meshes too. Each [release](https://github.com/emcfarlane/picovdb/releases/latest)
has it for macOS, Linux, and Windows. On a Mac, it needs macOS 27 and Apple silicon:

```bash
# For other systems, put aarch64-linux, x86_64-linux, or x86_64-windows.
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

# Points, from the NanoVDB file of an OpenVDB grid of points. The type is for their attributes, such
# as velocities and radii.
./picovdb convert --type u8 sphere_points.nvdb sphere_points.pvdb

# Positions take 8 bits for each of x, y and z. A simulation that goes on from the file may need 16.
# With f32 they stay as the source has them. Attributes can have types of their own, too.
./picovdb convert --type u8,position=u16,v=f16 water.nvdb water.pvdb

# A sequence. Each NanoVDB file is a frame, in the order given. A shell sorts them by name, so number
# them with leading zeros. --grids picks the grids to take from each file.
# --levels 0 adds no coarser levels, as they only help from far away.
./picovdb convert --type u8 --levels 0 --grids density,flame fire.*.nvdb fire.pvdb

# Fog with colors. The grid color has three floats for each voxel. If --grids names it, it becomes
# the grids color.r, color.g, and color.b. The viewer needs them to be the last ones.
./picovdb convert --type u8 --grids density,color cloud.nvdb cloud.pvdb

# An STL mesh. A voxel is 0.05 units of the mesh wide. The rotation turns z-up into y-up.
./picovdb mesh --voxel 0.05 --rotate-x -90 skeleton.stl skeleton.pvdb
```

Both commands add [coarser levels](#levels-of-detail) until one is at most 128 voxels across. To
add them later, pass `--levels 0` first:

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

[`viewer/scene.wgsl`](viewer/scene.wgsl) draws solids and fog with soft shadows.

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

### Draw points

A shader finds each point by its number. This vertex shader draws one square for each, with
`draw(4, pointCount)` and a triangle strip:

```wgsl
struct Points { matrix: mat4x4f, right: vec3f, first_leaf: u32, up: vec3f, leaf_count: u32 }

@group(1) @binding(0) var<uniform> points: Points; // right and up are as long as half a square

@vertex
fn corner(@builtin(vertex_index) index: u32, @builtin(instance_index) point: u32) -> @builtin(position) vec4f {
	let position = picovdbGetPointPosition(0u, points.first_leaf, points.leaf_count, point);
	let at = vec2f(f32(index & 1u), f32(index >> 1u)) * 2.0 - 1.0;
	return points.matrix * vec4f(position + at.x * points.right + at.y * points.up, 1.0);
}
```

`pointsOf(file, 0)` of the package gives `firstLeaf`, `leafCount` and `pointCount` of the first grid.
[`viewer/points.wgsl`](viewer/points.wgsl) draws balls the same way. The leaves have to follow each
other as in a file, so not in a stream. To find the points near a position instead, look up a voxel
with `picovdbReadAccessorGetLevelIndex`. `picovdbGetPoints` then gives its first point and how many it
has, and `picovdbGetPointOffset` where each is in the voxel, from -0.5 to 0.5. These functions read
positions in every format, and the `format` of the grid says which it has. `picovdbGetPointPosition`
returns `f32` numbers. From 128 voxels off the origin their steps are 1/65536 of a voxel, no finer than
`u16`. To keep more, work with the voxel and the offset apart.

Points can have more than a position. The converter keeps every attribute with one or three floats, as
a channel with the same name. Velocities (`v`) and radii (`pscale`) then count in voxels, like
distances. Each point has the same number in all channels, so give each one a buffer of its own:

```ts
const velocity = file.channels.find(({ name }) => name === 'v')!;
const numbers = channelFloats(velocity); // x, y and z of each point, whatever the format
const buffer = device.createBuffer({ size: numbers.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
device.queue.writeBuffer(buffer, 0, numbers);
```

```wgsl
@group(1) @binding(1) var<storage> velocities: array<f32>;

fn point_velocity(point: u32) -> vec3f {
	return vec3f(velocities[3u * point], velocities[3u * point + 1u], velocities[3u * point + 2u]);
}
```

The viewer draws points with the colors in `Cd`, which are linear as in Houdini, and the radii in
`pscale`. Unsupported channel type values are dropped but reported.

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

using knob = editor.create().union(sphere([0, 60, 0], 15));
model.union(knob, { blend: 8 }); // rounds the seam with a radius of 8 voxels
model.reblend(knob, 4); // changes that radius to 4. One undo takes back both calls

const file = editor.save({ model, bolt }); // one file with two grids and their coarser levels
```

`blend` also works with a shape, but `reblend` works only with a model.

If a call throws, the model stays as it was. The exception is a `clay` or `flatten` call, or one with
a brush of your own, that fails partway, such as when memory runs out. It can leave a part of its changes, and `undo` then takes back
the whole stroke.

Undo keeps up to 64 MiB of steps. Change that with `model.setUndoLimit(bytes)`.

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

`editor.save` and `editor.open` keep the channel. `decodePicoVDB` gives it in `file.channels`, and
`encodePicoVDB` writes it. A stream skips it.

### Sculpt

Call `stroke` each time the pointer moves. It changes only the voxels near the brush.

```ts
import type { Vec3 } from '@emcfarlane/picovdb/edit';

let last: Vec3 | undefined;
canvas.onpointermove = (event) => {
	if (!event.buttons) return;
	const direction = directionOf(event); // from the eye through the pointer, with a length of 1
	const hit = model.trace(eye, direction);
	if (!hit) return;
	const at = eye.map((v, axis) => v + direction[axis] * hit.distance) as Vec3;
	model.stroke({ kind: 'clay' }, [{ from: last ?? at, to: at, radius: 12 }]);
	last = at;
};
canvas.onpointerup = () => {
	model.endStroke(); // undo takes back the whole stroke
	model.makeRoom(); // grows arrays that are nearly full
	last = undefined;
};
```

These are the brushes. `dabs` is a list like the one above:

```ts
model.stroke({ kind: 'clay', strength: 0.5 }, dabs); // adds a layer to the surface
model.stroke({ kind: 'clay', strength: -0.5 }, dabs); // digs a layer off
model.stroke({ kind: 'flatten', strength: 0.5 }, dabs); // lowers what stands out, and keeps edges sharp
model.stroke({ kind: 'smooth', strength: event.pressure }, dabs); // smooths a little more with each call
model.stroke({ kind: 'move', strength: event.pressure }, dabs); // drags the surface from `from` to `to`
```

`clay` follows the surface, fills hollows first, and adds another layer each time it passes. For an exact
shape, such as a tube or a hole, use `stamp`. It and `paintDabs` are also part of a stroke:

```ts
model.stamp('union', dabs); // fills them with solid, also in empty space
model.stamp('subtract', dabs, [0.8, 0.1, 0.1, 1]); // cuts into the solid and paints the cut
model.paintDabs(dabs, [0.8, 0.1, 0.1, 1]);
```

Where to place the dabs depends on what you do. For `clay`, `flatten`, `smooth`, and `paintDabs`, use the
code above. For `stamp`, trace the surface from before the stroke, with
`model.trace(eye, direction, { beforeStroke: true })`. Otherwise it climbs up what it adds. For `move`,
trace only when the stroke starts, and keep that distance from the eye until it ends. The surface then
follows the pointer.

To mirror a stroke, set `pairs: true` and pass the dabs two at a time, one for each side. Work out the
mirrored dabs yourself. This mirrors a stroke across the plane x = 0, with `last` and `at` from the code
above:

```ts
const mirrored = ([x, y, z]: Vec3): Vec3 => [-x, y, z];
const from = last ?? at;
model.stroke({ kind: 'clay', pairs: true }, [
	{ from, to: at, radius: 12 },
	{ from: mirrored(from), to: mirrored(at), radius: 12 },
]);
```

Where both sides overlap and go the same way, they lay one layer together and leave no crease. Where
they cross, each side lays its own layer. If one side has nothing to do, give its dab a radius of 0.

`stamp` and `paintDabs` need no `pairs`. Pass the dabs of both sides in one call, and leave out a side
that has nothing to do, as each dab needs a radius above 0.

Set `curve` to change how the strength of a `clay`, `flatten`, or `move` brush falls from its middle to
its edge. `[0, 0]` gives a narrow brush that acts mostly in its middle. `[1, 1]` gives a wide one that
stays strong until close to its edge.

To make a brush of your own, write a function that returns how much the brush does at a point of the
surface. This works in Swift and C, not yet in TypeScript. The function gets the brush at one place of
the stroke, the point, and the direction that the surface faces there. This brush digs a crease and
pulls its sides together:

```swift
let crease = PicoVDB.CustomBrush(amount: -0.3) { tip, point, normal in
	let away = (point - tip.center) / tip.radius
	// How far the point is to the side of the line that the brush follows.
	let across = away - simd_dot(away, tip.direction) * tip.direction - simd_dot(away, tip.up) * tip.up
	let rest = max(1 - simd_length(across), 0)
	// The last factor leaves the far side of a thin wall alone.
	return rest * rest * rest * (1 + 2 * simd_dot(across, normal)) * max(simd_dot(normal, tip.up), 0)
}
try model.stroke(crease, dabs) // places its dabs as clay does
```

`amount` is how far a stroke moves the surface where the function returns 1, in radii. The library also
applies the `curve` of the brush, so that it falls to its edge. `largestFactor` is the most that the
function returns, from 1 to 8. More than that counts as this much. In C, see `picovdb_stroke_custom` in
[`picovdb.h`](include/picovdb.h).

Sculpt with `u16` values, the default for new models. In the bunny, `u8` values are 0.02 voxels
apart. That is too coarse for a gentle smooth or clay brush. To sculpt a `u8` file, open it with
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
Its `union`, `subtract`, and `intersect` have no `blend`, so they leave sharp edges, and `reblend` can't
change them.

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

Build the library for Apple platforms with `zig build xcframework`. It needs iOS 27, or macOS 27 on
Apple silicon. Add it to your app together with [`swift/PicoVDB.swift`](swift/PicoVDB.swift):

```swift
let model = try PicoVDB.Model(opening: Data(contentsOf: url), valueType: .u16)
model.setThreads(4) // the result is the same with any number
try model.stamp(.union, [.init(from: [20, 20, 0], to: [40, 20, 0], radius: 12)])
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

## Related projects

- [OpenVDB](https://github.com/AcademySoftwareFoundation/openvdb) is the industry standard library for sparse volumes
- [NanoVDB](https://developer.nvidia.com/nanovdb) stores sparse volumes in a form optimized for GPUs
- [WebGPU NanoVDB](https://github.com/emcfarlane/webgpu-nanovdb) is a port of NanoVDB to WebGPU
