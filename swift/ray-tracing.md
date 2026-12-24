# Trace rays with Metal's ray tracing

Metal can find where a ray meets the surface, with an acceleration structure that you build
from the arrays of a model. `picovdbTrace` and its textures aren't needed then. The library
does the rest: what happens in a leaf, the normal, and the color.

The code needs macOS 13 or iOS 16, and a device whose `supportsRaytracing` is true.

A leaf has 8³ voxels. The structure has a box around the surface voxels of each leaf that
has any. Metal finds the boxes along a ray, and calls an intersection function of yours for
each of them. This page has the code for one model. To draw it in several places, put its
structure in an instance acceleration structure.

## Find the boxes

Each box has the index of its leaf. The boxes are kept by region, which is a cube of 128³
voxels, so that an edit only changes a few of them:

```swift
import Metal
import simd

/// The box around the surface voxels of a leaf. Metal reads the corners, and `leaf` as the data of the box.
struct LeafBox {
    var min: MTLPackedFloat3
    var max: MTLPackedFloat3
    var leaf: UInt32
    var pad: UInt32 = 0
}

/// An array as 32-bit words. A lower node has 388 and a leaf 52: first 4 fields, and then 3 words
/// for every 32 slots or voxels, with their state bits, their value bits, and counts.
typealias Words = UnsafePointer<UInt32>

/// Calls `body` with the number of each slot or voxel that has both bits: a child node, or a surface voxel.
func forEach(_ words: Words, count: Int, _ body: (Int) -> Void) {
    for i in 0 ..< count {
        var bits = words[i * 3] & words[i * 3 + 1]
        while bits != 0 {
            body(i * 32 + bits.trailingZeroBitCount)
            bits &= bits - 1
        }
    }
}

/// The boxes of a region, from the words of its lower node.
func boxes(in lower: Words, at origin: SIMD3<Int32>, leaves: Words) -> [LeafBox] {
    var boxes: [LeafBox] = []
    var leaf = Int(lower[0]) // the first one. The others follow in the order of their slots.
    forEach(lower + 4, count: 128) { slot in
        let first = origin &+ SIMD3(Int32(slot >> 8), Int32(slot >> 4 & 15), Int32(slot & 15)) &* 8
        var low = SIMD3<Int32>(repeating: 8), high = SIMD3<Int32>(repeating: 0)
        forEach(leaves + leaf * 52 + 4, count: 16) { n in
            let voxel = SIMD3(Int32(n >> 6), Int32(n >> 3 & 7), Int32(n & 7))
            low = pointwiseMin(low, voxel)
            high = pointwiseMax(high, voxel &+ 1)
        }
        if low.x < 8 {
            let a = SIMD3<Float>(first &+ low), b = SIMD3<Float>(first &+ high)
            boxes.append(LeafBox(min: MTLPackedFloat3Make(a.x, a.y, a.z), max: MTLPackedFloat3Make(b.x, b.y, b.z), leaf: UInt32(leaf)))
        }
        leaf += 1
    }
    return boxes
}

/// The boxes of a model, by the first voxel of each region. Empty it for another model, as
/// `takeChangedRegions` leaves out the regions of one that was just opened.
var regions: [SIMD3<Int32>: [LeafBox]] = [:]

/// Finds the boxes of the regions that changed, and at first of all of them.
func updateBoxes(_ model: PicoVDB.Model) {
    let changed = Set(model.takeChangedRegions())
    func words(_ array: Int) -> UnsafeBufferPointer<UInt32> { UnsafeBufferPointer(model.bytes(of: array)!.bindMemory(to: UInt32.self)) }
    let roots = words(PicoVDB.Arrays.roots), lowers = words(PicoVDB.Arrays.lowers), leaves = words(PicoVDB.Arrays.leaves)
    let last = regions
    regions = [:]
    for i in 0 ..< lowers.count / 388 {
        let lower = lowers.baseAddress! + i * 388
        let upper = Int(lower[1]), slot = lower[3]
        // The array has room for more nodes, which is all zeros. Only the first node can have both as 0.
        if i > 0 && upper == 0 && slot == 0 { continue }
        // A root key has 21 bits for each axis. The shifts bring back the sign.
        let key = UInt64(roots[upper * 2 + 1]) << 32 | UInt64(roots[upper * 2])
        let root = SIMD3(Int32(truncatingIfNeeded: key >> 42), Int32(truncatingIfNeeded: key >> 21), Int32(truncatingIfNeeded: key)) &<< 12
        let origin = root &+ SIMD3(Int32(slot >> 10), Int32(slot >> 5 & 31), Int32(slot & 31)) &* 128
        if let own = last[origin], !changed.contains(origin) {
            regions[origin] = own
        } else {
            regions[origin] = boxes(in: lower, at: origin, leaves: leaves.baseAddress!)
        }
    }
}
```

`takeChangedRegions` gives the regions whose shape changed. In all others, each leaf with a
surface keeps its index and its box. Paint changes no box. Other words of a leaf can change
without a report, such as where its colors are, so read those from the arrays when you draw.

## Build the structure

First copy the changes of the model to its buffers, as `takeChanges` gives them. Frames that
aren't finished still read these buffers. So copy with a blit, and use the queue that draws
for the blit and the structure. When an array has grown, make a new buffer for it and a new
function table. Then make the structure from the boxes:

```swift
/// Nil if the model has no surface.
func makeStructure(_ device: MTLDevice, _ queue: MTLCommandQueue) -> MTLAccelerationStructure? {
    let boxes = regions.values.flatMap { $0 }
    if boxes.isEmpty { return nil }
    let buffer = device.makeBuffer(bytes: boxes, length: boxes.count * MemoryLayout<LeafBox>.stride)!

    let geometry = MTLAccelerationStructureBoundingBoxGeometryDescriptor()
    geometry.boundingBoxBuffer = buffer
    geometry.boundingBoxStride = MemoryLayout<LeafBox>.stride
    geometry.boundingBoxCount = boxes.count
    geometry.primitiveDataBuffer = buffer
    geometry.primitiveDataBufferOffset = MemoryLayout<LeafBox>.offset(of: \.leaf)!
    geometry.primitiveDataStride = MemoryLayout<LeafBox>.stride
    geometry.primitiveDataElementSize = MemoryLayout<UInt32>.size
    let descriptor = MTLPrimitiveAccelerationStructureDescriptor()
    descriptor.geometryDescriptors = [geometry]

    let sizes = device.accelerationStructureSizes(descriptor: descriptor)
    let structure = device.makeAccelerationStructure(size: sizes.accelerationStructureSize)!
    let commands = queue.makeCommandBuffer()!
    let encoder = commands.makeAccelerationStructureCommandEncoder()!
    encoder.build(accelerationStructure: structure, descriptor: descriptor,
                  scratchBuffer: device.makeBuffer(length: sizes.buildScratchBufferSize, options: .storageModePrivate)!, scratchBufferOffset: 0)
    encoder.endEncoding()
    commands.commit()
    return structure
}
```

## Find the surface in a leaf

This function goes from voxel to voxel through one leaf. It is in WGSL, so that it can use
the library. Put it after `wgsl/gen/gpu.wgsl` and `wgsl/picovdb.wgsl`, and let
[naga](https://github.com/gfx-rs/wgpu/tree/trunk/naga) translate all three to Metal:

```wgsl
@group(0) @binding(0) var<storage> picovdb_grids: array<PicoVDBGrid>;
@group(0) @binding(1) var<storage> picovdb_roots: array<PicoVDBRoot>;
@group(0) @binding(2) var<storage> picovdb_uppers: array<PicoVDBUpper>;
@group(0) @binding(3) var<storage> picovdb_lowers: array<PicoVDBLower>;
@group(0) @binding(4) var<storage> picovdb_leaves: array<PicoVDBLeaf>;
@group(0) @binding(5) var<storage> picovdb_buffer: array<u32>;

fn traceLeaf(leaf: u32, ray: PicoVDBRay) -> PicoVDBHit {
    var hit = PicoVDBHit(false, ray.tmax, vec3f(0.0), PicoVDBLevel(0u, 1.0), 0u, vec3i(0));
    var acc: PicoVDBReadAccessor;
    picovdbReadAccessorInitLeaf(&acc, 0u, leaf);
    let low = acc.key;
    let direction_inv = 1.0 / ray.direction;
    var t = ray.tmin;
    var tmax = ray.tmax;
    if (!picovdbHDDARayClip(vec3f(low), vec3f(low + 8), ray.origin, &t, direction_inv, &tmax)) { return hit; }
    var hdda: PicoVDBHDDA;
    picovdbHDDAInit(&hdda, ray.origin, t, ray.direction, tmax, direction_inv, 8);
    hdda.voxel = low; // as rounding can put the ray in the leaf next to it
    picovdbHDDAUpdate(&hdda, ray.origin, 1, ray.direction, direction_inv);
    while (hdda.tmin < tmax && all((hdda.voxel >> vec3u(3u)) == (low >> vec3u(3u)))) {
        let voxel = hdda.voxel;
        let start = hdda.tmin;
        picovdbHDDAStep(&hdda);
        if (!picovdbReadAccessorGetLevelIndex(&acc, voxel).isSurface) { continue; }
        let local = clamp(ray.origin + ray.direction * start - vec3f(voxel), vec3f(0.0), vec3f(1.0));
        let cell = picovdbVoxelIntersect(local, ray.direction, min(hdda.tmin, tmax) - start, picovdbSampleStencil(&acc, voxel));
        if (cell.hit) {
            hit.hit = true;
            hit.distance = start + cell.t;
            hit.normal = cell.normal;
            hit.voxel = voxel;
            break;
        }
    }
    return hit;
}
```

```bash
cat wgsl/gen/gpu.wgsl wgsl/picovdb.wgsl leaf.wgsl > all.wgsl
naga all.wgsl picovdb.metal
```

`picovdbReadAccessorInitLeaf` starts at the leaf, so no voxel is looked up from the root.

## Call it from Metal

Put your Metal code after what naga wrote. Functions there take the buffers that they read
as their last arguments, and naga chooses the order. Look up `traceLeaf` in its output, as
this can change with the library:

```metal
#include <metal_raytracing>
using namespace metal;

struct Payload {
    packed_float3 normal; // not normalized
    packed_int3 voxel;
};

struct BoxResult {
    bool accept [[accept_intersection]];
    float distance [[distance]];
};

[[intersection(bounding_box)]]
BoxResult leafIntersection(
    float3 origin [[origin]],
    float3 direction [[direction]],
    float tmin [[min_distance]],
    float tmax [[max_distance]], // of the nearest hit so far
    const device uint* leaf [[primitive_data]],
    ray_data Payload& payload [[payload]],
    device type_14 const& grids [[buffer(0)]],
    device type_11 const& roots [[buffer(1)]],
    device type_15 const& uppers [[buffer(2)]],
    device type_10 const& lowers [[buffer(3)]],
    device type_9 const& leaves [[buffer(4)]],
    device type_20 const& values [[buffer(5)]],
    constant _mslBufferSizes& sizes [[buffer(6)]]
) {
    PicoVDBRay ray = {origin, tmin, direction, tmax, 0.0, 0.0};
    PicoVDBHit hit = traceLeaf(*leaf, ray, leaves, lowers, roots, grids, uppers, values, sizes);
    if (hit.hit) {
        payload.normal = hit.normal;
        payload.voxel = hit.voxel;
    }
    return BoxResult{hit.hit, hit.distance};
}

kernel void traceRays(
    raytracing::primitive_acceleration_structure structure [[buffer(0)]],
    raytracing::intersection_function_table<> functions [[buffer(1)]],
    const device PicoVDBRay* rays [[buffer(2)]],
    device float4* results [[buffer(3)]], // the normal, and the distance or -1
    uint i [[thread_position_in_grid]]
) {
    raytracing::intersector<> intersector;
    intersector.assume_geometry_type(raytracing::geometry_type::bounding_box);
    raytracing::ray ray(rays[i].origin, rays[i].direction, rays[i].tmin, rays[i].tmax);
    Payload payload;
    auto hit = intersector.intersect(ray, structure, functions, payload);
    bool isHit = hit.type != raytracing::intersection_type::none;
    results[i] = isHit ? float4(payload.normal, hit.distance) : float4(0.0, 0.0, 0.0, -1.0);
}
```

The function gets to the kernel through a table, which also has the buffers of the arrays:

```swift
/// `buffers` has the arrays in the order of `PicoVDB.Arrays`, and at the end one of 64 bytes for `sizes`.
func makePipeline(_ library: MTLLibrary, _ buffers: [MTLBuffer]) throws -> (MTLComputePipelineState, MTLIntersectionFunctionTable) {
    let function = library.makeFunction(name: "leafIntersection")!
    let linked = MTLLinkedFunctions()
    linked.functions = [function]
    let descriptor = MTLComputePipelineDescriptor()
    descriptor.computeFunction = library.makeFunction(name: "traceRays")
    descriptor.linkedFunctions = linked
    let pipeline = try library.device.makeComputePipelineState(descriptor: descriptor, options: [], reflection: nil)

    let tableDescriptor = MTLIntersectionFunctionTableDescriptor()
    tableDescriptor.functionCount = 1
    let table = pipeline.makeIntersectionFunctionTable(descriptor: tableDescriptor)!
    table.setFunction(pipeline.functionHandle(function: function), index: 0)
    for (i, buffer) in buffers.enumerated() { table.setBuffer(buffer, offset: 0, index: i) }
    return (pipeline, table)
}
```

The encoder doesn't see the buffers in a table, so also call `useResources(buffers, usage: .read)`
on it. Without that every ray misses, and Metal reports no error.

naga adds `sizes` for `arrayLength`, which this code doesn't call. So its buffer can stay empty.

For the color and a smooth normal, write a WGSL function that calls `picovdbHitColor` and
`picovdbHitNormal`. Fill its `PicoVDBHit` with the distance that Metal gives, the normal and
voxel of the payload, and `PicoVDBLevel(0u, 1.0)`.
