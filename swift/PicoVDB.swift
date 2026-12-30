// Swift wrapper over the PicoVDB C API (include/picovdb.h).
//
// Build `zig build xcframework`, add zig-out/PicoVDB.xcframework to the Xcode
// target, and copy this file alongside it. Voxelization is CPU-bound (seconds
// for large meshes) — call off the main actor.

import CPicoVDB
import Foundation
import simd

public struct PicoVDBError: Error, CustomStringConvertible {
    public let code: Int32
    public var description: String { String(cString: picovdb_error_string(code)) }
}

public struct MeshInfo {
    public let triangleCount: UInt32
    public let bboxMin: SIMD3<Float>
    public let bboxMax: SIMD3<Float>
}

public struct GridStats {
    public let activeVoxels: UInt64
    public let surfaceVoxels: UInt64
    public let leafCount: UInt32
    public let lowerCount: UInt32
    public let upperCount: UInt32
    /// Post-rotation mesh bounds in world units.
    public let worldMin: SIMD3<Float>
    public let worldMax: SIMD3<Float>
}

public enum PicoVDB {
    /// How numbers are stored; raw values match picovdb_value_type in picovdb.h.
    public enum ValueType: UInt32, Sendable {
        case f32 = 0
        case u8 = 1
        case u16 = 2
        case f16 = 3

        var size: Int {
            switch self {
            case .u8: 1
            case .u16, .f16: 2
            case .f32: 4
            }
        }
    }

    /// Triangle count and world bounds, without voxelizing.
    public static func stlInfo(_ stl: Data) throws -> MeshInfo {
        var info = picovdb_mesh_info()
        let rc = stl.withUnsafeBytes { raw in
            picovdb_stl_info(raw.bindMemory(to: UInt8.self).baseAddress, stl.count, &info)
        }
        guard rc == 0 else { throw PicoVDBError(code: rc) }
        return MeshInfo(
            triangleCount: info.triangle_count,
            bboxMin: SIMD3(info.bbox_min.0, info.bbox_min.1, info.bbox_min.2),
            bboxMax: SIMD3(info.bbox_max.0, info.bbox_max.1, info.bbox_max.2)
        )
    }

    /// Convert an STL (binary or ASCII) to an encoded .pvdb narrow-band SDF.
    /// - Parameters:
    ///   - voxelsPerUnit: grid resolution in voxels per world unit.
    ///   - maxVoxels: fail instead of voxelizing when the voxel estimate (mesh
    ///     bbox dilated by the narrow band) exceeds this; peak memory is at most
    ///     about 16 bytes per estimated voxel, next to that of the mesh. 0 =
    ///     unlimited.
    ///   - rotateDeg: applied about x, then y, then z (e.g. (-90, 0, 0)
    ///     re-orients a Z-up mesh to Y-up).
    ///   - maxLevels: how many coarser levels to add at most.
    ///   - threads: how many share the work at most. The result is the same with
    ///     any number.
    public static func stlToGrid(
        _ stl: Data,
        voxelsPerUnit: Float,
        maxVoxels: UInt64 = 0,
        halfWidth: Float = 0, // 0 selects the default (3.0)
        valueType: ValueType = .f32,
        rotateDeg: SIMD3<Float> = .zero,
        maxLevels: UInt32 = 0,
        threads: Int = ProcessInfo.processInfo.activeProcessorCount
    ) throws -> (pvdb: Data, stats: GridStats) {
        var options = picovdb_mesh_to_grid_options(
            max_voxels: maxVoxels,
            voxels_per_unit: voxelsPerUnit,
            half_width: halfWidth,
            value_type: valueType.rawValue,
            rotate_deg: (rotateDeg.x, rotateDeg.y, rotateDeg.z),
            max_levels: maxLevels,
            job_count: UInt32(max(threads, 1)),
            run: sideBySide,
            context: nil
        )
        var buffer = picovdb_buffer()
        let rc = stl.withUnsafeBytes { raw in
            picovdb_stl_to_grid(raw.bindMemory(to: UInt8.self).baseAddress, stl.count, &options, &buffer)
        }
        guard rc == 0, let data = buffer.data else { throw PicoVDBError(code: rc) }
        defer { picovdb_buffer_free(&buffer) }
        let stats = GridStats(
            activeVoxels: buffer.stats.active_voxels,
            surfaceVoxels: buffer.stats.surface_voxels,
            leafCount: buffer.stats.leaf_count,
            lowerCount: buffer.stats.lower_count,
            upperCount: buffer.stats.upper_count,
            worldMin: SIMD3(buffer.stats.world_min.0, buffer.stats.world_min.1, buffer.stats.world_min.2),
            worldMax: SIMD3(buffer.stats.world_max.0, buffer.stats.world_max.1, buffer.stats.world_max.2)
        )
        return (Data(bytes: data, count: buffer.len), stats)
    }
}

extension PicoVDB {
    /// What a brush does under a dab. The brushes keep the paint that is there,
    /// and `move` takes it along. For exact shapes and for paint, see
    /// `Model.stamp` and `Model.paint(_:color:)`.
    public struct Brush: Sendable {
        /// Raw values match picovdb_brush_kind in picovdb.h.
        public enum Kind: UInt32, Sendable {
            /// Removes ridges and fills dents that are narrower than about half
            /// its radius, a little more with each call. With a radius of 12
            /// voxels or less, it only evens out detail that is a few voxels
            /// wide.
            case smooth = 0
            /// Drags the surface from one end of a dab to the other.
            case move = 1
            /// Adds a layer to the surface, or digs one off if `strength` is
            /// negative. It fills hollows before it raises what is already
            /// high, and adds another layer each time it passes. Use it to
            /// sculpt.
            case clay = 2
            /// Lowers what stands out from the surface under the brush, and
            /// never fills a hollow. A stroke leaves a strip that is flat
            /// across its width and follows the surface along its length. On a
            /// ball, the strip is still round from end to end. Clear edges stay
            /// sharp. Next to a step or a high ridge, the brush flattens only
            /// one of the two levels, so a stroke along the top of the ridge
            /// leaves it as it is. To take it down, stroke across it with a
            /// radius of at least twice its width and twice its height.
            case flatten = 3
        }

        public var kind: Kind
        /// How strong the brush is. What it means depends on `kind`:
        /// - `smooth`: how much one call smooths, from 0 to 1.
        /// - `move`: how far the surface follows the brush, from 0 to 1.
        /// - `clay`: how thick the layer is, from -1 to 1. At 1, each pass over
        ///   a flat surface adds about 0.3 of the radius along its middle.
        ///   Below 0, the brush digs.
        /// - `flatten`: how fast the surface gets flat, from 0 to 1.
        ///
        /// The strength and the radius can change from call to call, for example with the pressure of a pen. The
        /// `clay` and `flatten` brushes work as they move. If you hold one
        /// still, it soon stops changing the surface.
        public var strength: Float
        /// Whether the dabs come in pairs, as for a mirrored stroke. The first
        /// dab of each pair is for one side, and the second is for the other.
        /// Work out the mirrored dabs yourself. The plane between the sides can
        /// be anywhere. If one side has nothing to do, give its dab a radius of
        /// 0.
        ///
        /// Where both sides overlap and go the same way, they do about as much
        /// as one side alone, and leave no crease. Where the sides of a `clay`
        /// or `flatten` brush cross, each does its own part, so a `clay` stroke
        /// straight across the middle lays about twice as much. For a
        /// `smooth` brush, the result is the same as without pairs.
        ///
        /// If the solid and the dabs are mirror images across the plane x = 0,
        /// so is the result. Across another plane, the sides can differ by a
        /// small part of a voxel. A `smooth` brush with a radius over 12 voxels
        /// is an exception: next to small detail, its sides can differ by about
        /// a voxel after one call, and by more after many.
        public var pairs: Bool
        /// How the strength of a `move`, `clay`, or `flatten` brush falls from
        /// its middle to its edge. The two numbers, each from 0 to 1, raise it
        /// in between: the first mostly at about half the radius, and the
        /// second mostly at about 0.7 of it. Zeros give a narrow brush that
        /// acts mostly in its middle. Ones give a wide brush that stays strong
        /// until close to its edge. A `smooth` brush ignores it.
        ///
        /// To draw the curve, let s be the square of the distance from the
        /// middle, in radii, and a and b the two numbers. The part of the
        /// strength that is left there is
        /// `(1 - s)^4 + 4 a s (1 - s)^3 + 6 b s^2 (1 - s)^2`.
        ///
        /// If it is nil, `clay` and `flatten` use 1 and 2/3, and `move` uses
        /// 1/2 and 1/6.
        public var curve: SIMD2<Float>?

        public init(_ kind: Kind, strength: Float = 1, pairs: Bool = false, curve: SIMD2<Float>? = nil) {
            self.kind = kind
            self.strength = strength
            self.pairs = pairs
            self.curve = curve
        }
    }

    /// A ball moved from one point to another, in voxels.
    public struct Dab: Sendable {
        public var from: SIMD3<Float>
        public var to: SIMD3<Float>
        public var radius: Float

        public init(from: SIMD3<Float>, to: SIMD3<Float>? = nil, radius: Float) {
            self.from = from
            self.to = to ?? from
            self.radius = radius
        }

        fileprivate var own: picovdb_dab {
            picovdb_dab(from: (from.x, from.y, from.z), to: (to.x, to.y, to.z), radius: radius)
        }
    }

    /// A brush of your own: a function that says how much of its amount each tip
    /// does at a point. With 1 everywhere it swells the surface. This one acts
    /// mostly in its middle, and digs a narrow groove:
    ///
    ///     let groove = PicoVDB.CustomBrush(amount: -0.2) { tip, point, normal in
    ///         let rest = max(1 - simd_distance(point, tip.center) / tip.radius, 0)
    ///         // The last factor leaves the far side of a thin wall alone.
    ///         return rest * rest * max(simd_dot(normal, tip.up), 0)
    ///     }
    ///     try model.stroke(groove, dabs)
    public struct CustomBrush: Sendable {
        /// The brush at one place of its stroke. Lengths are in voxels.
        public struct Tip: Sendable {
            public let center: SIMD3<Float>
            public let radius: Float
            /// How far this tip moves the surface in its middle where the
            /// function gives 1. It is only a part of what the stroke does there.
            /// It has the sign of the brush's amount.
            public let amount: Float
            /// The mean direction that the surface around the tip faces, with a
            /// length of 1.
            public let up: SIMD3<Float>
            /// The mean height of that surface along `up`, from the center.
            public let height: Float
            /// The direction in which the brush moves, with a length of 1, or
            /// zeros for a tap.
            public let direction: SIMD3<Float>
            /// How far the brush has come on this side without a break. It goes on
            /// from call to call. It starts at 0 where a dab doesn't start exactly
            /// where the last one ended, and after a dab with a radius of 0.
            public let along: Float
            /// 0, or 1 for the second dab of each pair.
            public let side: Int

            fileprivate init(_ tip: picovdb_tip) {
                center = SIMD3(tip.center.0, tip.center.1, tip.center.2)
                radius = tip.radius
                amount = tip.amount
                up = SIMD3(tip.up.0, tip.up.1, tip.up.2)
                height = tip.height
                direction = SIMD3(tip.direction.0, tip.direction.1, tip.direction.2)
                along = tip.along
                side = Int(tip.side)
            }
        }

        /// 512 voxels: those at `origin + (x, y, z)` for x, y and z from 0 to 7.
        /// z counts fastest. The pointers are good until the function returns.
        public struct Block {
            public let origin: SIMD3<Float>
            /// The distances from the surface, negative inside.
            public let values: UnsafePointer<Float>
            /// The direction away from the surface, with a length of 1, or less
            /// where that isn't clear.
            public let normalX: UnsafePointer<Float>
            public let normalY: UnsafePointer<Float>
            public let normalZ: UnsafePointer<Float>

            public func normal(_ n: Int) -> SIMD3<Float> {
                SIMD3(normalX[n], normalY[n], normalZ[n])
            }

            /// The place on the surface that belongs to a voxel.
            public func point(_ n: Int) -> SIMD3<Float> {
                origin + SIMD3(Float(n >> 6), Float(n >> 3 & 7), Float(n & 7)) - values[n] * normal(n)
            }
        }

        fileprivate final class Function: Sendable {
            let fill: @Sendable (Tip, Block, UnsafeMutablePointer<Float>) -> Void
            init(_ fill: @escaping @Sendable (Tip, Block, UnsafeMutablePointer<Float>) -> Void) { self.fill = fill }
        }

        /// How far a stroke moves the surface along its middle where the function
        /// gives 1, in radii, from -1 to 1. Clay of full strength has 0.3. A tap
        /// does about 0.7 of that, and at most 64 voxels.
        public var amount: Float
        /// The most that the function gives, above or below zero, from 1 to 8.
        /// More than that counts as this much. The surface moves at most a
        /// voxel in one step, so with a larger factor there are more steps, and
        /// each does less.
        public var largestFactor: Float
        /// Whether the dabs come in pairs, as in `Brush`.
        public var pairs: Bool
        /// How the brush falls from its middle to its edge, as in `Brush`. If it
        /// is nil, it is the default of `clay`.
        public var curve: SIMD2<Float>?
        fileprivate let function: Function

        private init(amount: Float, largestFactor: Float, pairs: Bool, curve: SIMD2<Float>?, function: Function) {
            self.amount = amount
            self.largestFactor = largestFactor
            self.pairs = pairs
            self.curve = curve
            self.function = function
        }

        /// `factor` returns how much of its amount a tip does at a point. With 1
        /// the surface moves as a plain brush would move it: by the amount of the
        /// tip, times the curve of the brush. The library multiplies by both.
        /// With 0 it stays, and below zero it goes the other way. The function
        /// gets a point on the surface that is less than a radius from the center
        /// of the tip, and which way the surface faces there. That has a length of
        /// 1, or less where it isn't clear, down to 0. Threads call the function
        /// side by side. It must not use the model.
        ///
        /// The function gets the far side of a thin wall too. Multiply by
        /// `max(simd_dot(normal, tip.up), 0)` to leave that side alone, as `clay`
        /// does.
        public init(amount: Float, largestFactor: Float = 1, pairs: Bool = false, curve: SIMD2<Float>? = nil, factor: @escaping @Sendable (_ tip: Tip, _ point: SIMD3<Float>, _ normal: SIMD3<Float>) -> Float) {
            self = .blocks(amount: amount, largestFactor: largestFactor, pairs: pairs, curve: curve) { tip, block, out in
                for n in 0 ..< 512 where out[n] != 0 { out[n] = factor(tip, block.point(n), block.normal(n)) }
            }
        }

        /// The same with a function for 512 voxels at a time. The last parameter
        /// comes with 1 for each voxel that counts, and 0 for the others. The
        /// function puts its number in place of each 1. What it gives for the
        /// others doesn't matter. Use it for work that several voxels share.
        public static func blocks(amount: Float, largestFactor: Float = 1, pairs: Bool = false, curve: SIMD2<Float>? = nil, fill: @escaping @Sendable (_ tip: Tip, _ block: Block, _ out: UnsafeMutablePointer<Float>) -> Void) -> CustomBrush {
            CustomBrush(amount: amount, largestFactor: largestFactor, pairs: pairs, curve: curve, function: Function(fill))
        }

        fileprivate static let run: picovdb_factors = { context, tip, origin, values, normals, out in
            let function = Unmanaged<Function>.fromOpaque(context!).takeUnretainedValue()
            let normal = UnsafeRawPointer(normals!).assumingMemoryBound(to: Float.self)
            let block = Block(origin: SIMD3(origin![0], origin![1], origin![2]), values: values!, normalX: normal, normalY: normal + 512, normalZ: normal + 1024)
            function.fill(Tip(tip!.pointee), block, out!)
            return 0
        }
    }

    /// How a model is joined with another one or a shape.
    public enum Op: UInt32, Sendable {
        /// What is in either of them.
        case union = 0
        /// What is in the model and not in the other one.
        case subtract = 1
        /// What is in both.
        case intersect = 2
    }

    /// Where a model goes: it is scaled, then turned, then moved. Its values stay
    /// as they are if it is only moved by whole voxels and turned by quarters.
    /// Otherwise they are taken from between its voxels.
    public struct Placement: Sendable {
        public var scale: Float
        public var rotation: simd_quatf
        /// In voxels.
        public var move: SIMD3<Float>

        public init(scale: Float = 1, rotation: simd_quatf = simd_quatf(ix: 0, iy: 0, iz: 0, r: 1), move: SIMD3<Float> = .zero) {
            self.scale = scale
            self.rotation = rotation
            self.move = move
        }
    }

    /// A solid to join a model with, or to cut from it. All sizes are in voxels.
    public struct Shape: @unchecked Sendable {
        fileprivate final class Function: Sendable {
            let distance: @Sendable (SIMD3<Float>) -> Float
            init(_ distance: @escaping @Sendable (SIMD3<Float>) -> Float) { self.distance = distance }
        }

        fileprivate var shape: picovdb_shape
        /// What the context of the shape points to.
        fileprivate var function: Function?

        public static func sphere(center: SIMD3<Float>, radius: Float) -> Shape {
            Shape(shape: picovdb_sphere([center.x, center.y, center.z], radius))
        }

        /// `half` is half the size along each axis. The radius makes the edges
        /// round, and adds to that.
        public static func box(center: SIMD3<Float>, half: SIMD3<Float>, radius: Float = 0) -> Shape {
            Shape(shape: picovdb_box([center.x, center.y, center.z], [half.x, half.y, half.z], radius))
        }

        /// A ball moved from one point to another.
        public static func capsule(from: SIMD3<Float>, to: SIMD3<Float>, radius: Float) -> Shape {
            Shape(shape: picovdb_capsule([from.x, from.y, from.z], [to.x, to.y, to.z], radius))
        }

        /// Its ends are flat.
        public static func cylinder(from: SIMD3<Float>, to: SIMD3<Float>, radius: Float) -> Shape {
            Shape(shape: picovdb_cylinder([from.x, from.y, from.z], [to.x, to.y, to.z], radius))
        }

        /// A shape of your own: a function that gives the distance of a point
        /// from the surface, negative inside. That can be too near to zero but
        /// not too far from it, as what is far from the surface is left out.
        /// `min` and `max` are a box that the surface is in. They can be infinite
        /// for a cut or an intersection. Threads call it side by side.
        public static func custom(min: SIMD3<Float>, max: SIMD3<Float>, distance: @escaping @Sendable (SIMD3<Float>) -> Float) -> Shape {
            let function = Function(distance)
            var shape = picovdb_shape()
            shape.context = Unmanaged.passUnretained(function).toOpaque()
            shape.min = (min.x, min.y, min.z)
            shape.max = (max.x, max.y, max.z)
            shape.distances = { shape, origin, step, out in
                let function = Unmanaged<Function>.fromOpaque(shape!.pointee.context).takeUnretainedValue()
                let first = SIMD3(origin![0], origin![1], origin![2])
                for n in 0 ..< 512 { out![n] = function.distance(first + step * SIMD3(Float(n >> 6), Float(n >> 3 & 7), Float(n & 7))) }
                return 0
            }
            return Shape(shape: shape, function: function)
        }
    }

    /// What goes over the surface of a model. A color is sRGB, and how much it
    /// covers of what is below.
    public enum Paint: Sendable {
        case color(SIMD4<UInt8>)
        /// sRGB with alpha, row by row from the top. It is projected onto the
        /// surface along each axis, and repeats every `size` voxels. Its top is
        /// up (+y) on the sides, and to the back (-z) on faces up and down.
        case image(pixels: Data, width: Int, height: Int, size: Float)
        /// From a point on the surface, in voxels, and which way it faces there.
        /// Threads call it side by side.
        case custom(@Sendable (_ point: SIMD3<Float>, _ normal: SIMD3<Float>) -> SIMD4<UInt8>)
    }

    /// Where a ray meets the surface of a model, or the place that is closest to
    /// a point.
    public struct Hit: Sendable {
        /// Along the ray or to the point, in voxels.
        public let distance: Float
        /// The voxel whose cell the surface passes through there.
        public let voxel: SIMD3<Int32>
        /// Its index among the surface voxels, for the colors and the channels.
        public let surface: Int
        /// Out of the surface, with a length of 1.
        public let normal: SIMD3<Float>

        fileprivate init(_ hit: picovdb_hit) {
            distance = hit.distance
            voxel = SIMD3(hit.voxel.0, hit.voxel.1, hit.voxel.2)
            surface = Int(hit.surface)
            normal = SIMD3(hit.normal.0, hit.normal.1, hit.normal.2)
        }
    }

    /// Numbers of strokes, 1 for the first one that changes a model. So
    /// `current - oldest` can be undone, and `newest - current` redone.
    public struct History: Sendable, Equatable {
        /// The last one that can't be undone any more, or 0. The undo limit raises it.
        public let oldest: Int
        /// The last one that is done. A stroke that changes nothing leaves it as it was.
        public let current: Int
        /// The last one that can be redone.
        public let newest: Int
    }

    /// The arrays of a model, which shaders read. Those of further channels follow.
    public enum Arrays {
        public static let grids = 0
        public static let roots = 1
        public static let uppers = 2
        public static let lowers = 3
        public static let leaves = 4
        /// The distances, and then the colors.
        public static let values = 5
    }

    /// A leaf that the surface passes through. An array of them serves as the
    /// bounding boxes of Metal as it is, and also as the data of each primitive.
    public typealias SurfaceLeaf = picovdb_surface_leaf

    /// One grid of distances that can be edited. Use it from one thread at a
    /// time, except for `closest`. A call that throws leaves it as it was,
    /// except for a `clay`, `flatten`, or custom stroke (see `stroke`).
    public final class Model {
        fileprivate let model: OpaquePointer

        /// A model with nothing in it. `halfWidth` is that of the narrow band, in voxels.
        public init(halfWidth: Float = 3, valueType: ValueType = .u16) throws {
            var out: OpaquePointer?
            try check(picovdb_model_create(halfWidth, valueType.rawValue, &out))
            model = out!
        }

        /// Opens a grid of a file by its name, or the first one. The model keeps
        /// the value type of the file, or stores its distances in another one
        /// from then on. Open `.u8` as `.u16` to sculpt.
        public init(opening file: Data, name: String? = nil, valueType: ValueType? = nil) throws {
            var out: OpaquePointer?
            try file.withUnsafeBytes { raw in
                let bytes = raw.bindMemory(to: UInt8.self)
                let type = valueType?.rawValue ?? PICOVDB_VALUE_KEEP
                guard let base = bytes.baseAddress else { throw PicoVDBError(code: PICOVDB_ERROR_BAD_FILE) }
                try check(picovdb_model_open(base, bytes.count, name, type, &out))
            }
            model = out!
        }

        /// Another model like this one, with nothing to undo.
        public init(copying other: Model) throws {
            var out: OpaquePointer?
            try check(picovdb_model_copy(other.model, &out))
            model = out!
        }

        /// Creates a copy of a model from before its last step, with nothing to
        /// undo. That step must be a `combine` with another model, and undo
        /// must still have it, or this throws. The call ends the stroke of
        /// `other`.
        public init(beforeCombineOf other: Model) throws {
            var out: OpaquePointer?
            try check(picovdb_model_copy_before_combine(other.model, &out))
            model = out!
        }

        deinit {
            picovdb_model_free(model)
        }

        /// Fills the dabs with solid, also in empty space (`union`), or empties
        /// them (`subtract`). Use it to start a solid, to draw a tube, or to cut
        /// a hole. The dabs give the exact shape. The new surface has the color,
        /// which is sRGB and how much it covers. `intersect` throws.
        ///
        /// This is part of a stroke, as `stroke` is: all calls until `endStroke`
        /// are one step to undo. While the pointer moves, place the dabs on the
        /// surface from before the stroke (`beforeStroke` of `trace`). Otherwise
        /// the solid climbs up what it adds, or gets deeper with each call.
        ///
        /// To mirror it, pass the dabs of both sides in one call, and leave out a
        /// side that has nothing to do. Each dab needs a radius above 0, or this
        /// throws.
        public func stamp(_ op: Op, _ dabs: [Dab], color: SIMD4<UInt8> = .zero) throws {
            let list = dabs.map(\.own)
            try check(picovdb_stamp(model, op.rawValue, list, UInt32(list.count), [color.x, color.y, color.z, color.w]))
        }

        /// Paints the surface inside the dabs, as a part of a stroke. Place them
        /// on the surface as it is now. Mirror it as `stamp`.
        public func paint(_ dabs: [Dab], color: SIMD4<UInt8>) throws {
            let list = dabs.map(\.own)
            try check(picovdb_paint_dabs(model, list, UInt32(list.count), [color.x, color.y, color.z, color.w]))
        }

        /// Applies a brush along some dabs. Call it each time the pointer
        /// moves, and call `endStroke` when it lifts. All calls until then are
        /// one step to undo.
        ///
        /// A `smooth` brush treats the dabs of a call as one shape. The other
        /// brushes take them in order and go on from the last call. So pass the path since
        /// then, and start it exactly where the last dab ended. If you trace
        /// that point again, a `clay` brush that is held still adds another
        /// layer with each call.
        ///
        /// The number of dabs that a path is cut into makes little difference.
        /// A dab of a `clay` or `flatten` brush can be at most 256 times as
        /// long as its radius, and so can the whole path of a call with a
        /// `move` brush.
        ///
        /// Where to place the dabs depends on the brush:
        /// - `clay`, `flatten`, and `smooth`: on the surface as it is now.
        /// - `move`: on the surface when the stroke starts. After that, keep
        ///   the same distance from the camera, and the surface follows the
        ///   pointer. If you trace again for each call, the brush slides along
        ///   the surface instead.
        ///
        /// The call throws if the strength or the curve is out of its range, or
        /// if a dab is too long or has no radius. With `pairs`, the number of
        /// dabs must be even, and only one dab of each pair needs a radius.
        ///
        /// If a call throws, the model stays as it was, with one exception. A
        /// `clay` or `flatten` call that fails partway, such as when memory
        /// runs out, can leave a part of its changes. They belong to the
        /// stroke, so `undo` takes back the whole stroke. If the stroke has
        /// changed nothing yet, `undo` takes back the step before it.
        public func stroke(_ brush: Brush, _ dabs: [Dab]) throws {
            let curve = brush.curve ?? .zero
            var own = picovdb_brush(kind: brush.kind.rawValue, strength: brush.strength, pairs: brush.pairs ? 1 : 0, has_curve: brush.curve == nil ? 0 : 1, curve: (curve.x, curve.y))
            try check(picovdb_stroke(model, &own, dabs.map(\.own), UInt32(dabs.count)))
        }

        /// Does the same with a brush of your own. It goes over the surface as
        /// a `clay` brush does, and keeps the paint. So place the dabs on the
        /// surface as it is now, pass the path since the last call, and start
        /// it exactly where the last dab ended.
        ///
        /// The call throws if a number of the brush is out of its range, if a
        /// dab isn't right, or if the function gives something that isn't a
        /// number. The last of these can leave a part of the changes, as when a
        /// `clay` call fails partway.
        public func stroke(_ brush: CustomBrush, _ dabs: [Dab]) throws {
            let curve = brush.curve ?? .zero
            let context = Unmanaged.passUnretained(brush.function).toOpaque()
            var own = picovdb_custom_brush(factors: CustomBrush.run, context: context, amount: brush.amount, largest_factor: brush.largestFactor, pairs: brush.pairs ? 1 : 0, has_curve: brush.curve == nil ? 0 : 1, curve: (curve.x, curve.y))
            try withExtendedLifetime(brush.function) { _ = try check(picovdb_stroke_custom(model, &own, dabs.map(\.own), UInt32(dabs.count))) }
        }

        public func endStroke() {
            picovdb_stroke_end(model)
        }

        /// Joins it with another model, which can be the same one. To turn a
        /// model, join it to one with nothing in it.
        ///
        /// This and the two below end the stroke, and are one step to undo if
        /// they change anything. A voxel has the paint and the channels of the
        /// solid that gave it its surface, so a cut shows the paint of the one
        /// that cuts. A channel that only the other model has is left out: add it
        /// with `channel` first.
        ///
        /// `blend` is the radius of the round seam between the two solids, in
        /// voxels. It can be up to 64, and 0 leaves a sharp edge. A union fills
        /// the corner where the surfaces meet. A cut or an intersection rounds
        /// off the edge there. The seam has exactly this radius where the
        /// surfaces meet at a right angle, and it reaches at most this far from
        /// each of them. A voxel on the seam takes the paint and the channels
        /// of the nearer surface, or those of the model if both are equally
        /// near.
        ///
        /// In a union, the solids don't have to touch. Where the gap between
        /// them is smaller than the blend, their surfaces bulge toward each
        /// other. Where it is less than about 0.6 of the blend, they join.
        ///
        /// Thin walls change too. A cut or an intersection thins a wall that it
        /// would leave thinner than the blend, and removes one that it would
        /// leave thinner than about 0.6 of the blend. A wall that the other
        /// solid only comes near can also get thinner or go away. A union
        /// thickens the back of a wall that is thinner than the blend.
        public func combine(_ op: Op, _ other: Model, at placement: Placement = Placement(), blend: Float = 0) throws {
            let turn = placement.rotation.vector
            var own = picovdb_placement(scale: placement.scale, rotation: (turn.x, turn.y, turn.z, turn.w), move: (placement.move.x, placement.move.y, placement.move.z))
            try withExtendedLifetime(other) { _ = try check(picovdb_combine(model, other.model, &own, op.rawValue, blend)) }
        }

        /// Changes the blend of the last step, for example while the user drags
        /// a slider. The result is the same as if that `combine` had used this
        /// blend, and it stays one step to undo. Only the seam is computed
        /// again, so this is faster than an undo and a new join if the solids
        /// are large.
        ///
        /// The last step must be a `combine` with another model, and undo must
        /// still have it. Pass the same model as `other`, unchanged since then.
        /// This throws if there is no such step, or if the bounds or the number
        /// of surface voxels of `other` changed. It doesn't notice other
        /// changes, and the result can then be wrong.
        ///
        /// A `combine` that changes nothing makes no step, so the last step is
        /// then an earlier one. To find out, compare `history.current` before
        /// and after the `combine`. If it is the same, call `combine` again
        /// with the new blend instead of this.
        ///
        /// Returns true if the step now has this blend. Returns false if the
        /// step would change nothing with it, and keeps the old blend. After a
        /// change, steps that were undone can't be redone.
        public func reblend(_ other: Model, blend: Float) throws -> Bool {
            try withExtendedLifetime(other) { try check(picovdb_reblend(model, other.model, blend)) == 1 }
        }

        /// Joins it with a shape. The surface that it makes gets the color.
        /// `blend` is as for another model, but `reblend` can't change it.
        public func combine(_ op: Op, _ shape: Shape, color: SIMD4<UInt8> = .zero, blend: Float = 0) throws {
            var own = shape.shape
            try withExtendedLifetime(shape) { _ = try check(picovdb_combine_shape(model, &own, [color.x, color.y, color.z, color.w], op.rawValue, blend)) }
        }

        /// Moves all of the surface out by so many voxels, or in if it is below
        /// zero. Edges get round where they move away from. Each part of the
        /// surface takes the paint and the channels that are nearest to where it
        /// came from. To hollow a model, take a smaller copy off it.
        ///
        /// It ends the stroke, and is one step to undo. More than 8 voxels take
        /// several rounds.
        public func offset(_ amount: Float) throws {
            try check(picovdb_offset(model, amount))
        }

        /// Paints all of the surface.
        public func paint(_ paint: Paint) throws {
            switch paint {
            case let .color(color):
                try check(picovdb_paint_color(model, [color.x, color.y, color.z, color.w]))
            case let .image(pixels, width, height, size):
                guard width > 0, height > 0, width <= Int(UInt32.max), pixels.count / 4 / width == height, pixels.count == width * height * 4 else { throw PicoVDBError(code: PICOVDB_ERROR_BAD_OPTIONS) }
                try pixels.withUnsafeBytes { raw in
                    let texels = raw.assumingMemoryBound(to: (UInt8, UInt8, UInt8, UInt8).self)
                    _ = try check(picovdb_paint_image(model, texels.baseAddress, UInt32(width), UInt32(height), size))
                }
            case .custom:
                try withUnsafePointer(to: paint) { paint in
                    var own = picovdb_paint_source()
                    own.context = UnsafeMutableRawPointer(mutating: paint)
                    own.colors = { context, count, points, normals, out in
                        guard case let .custom(color) = context!.assumingMemoryBound(to: Paint.self).pointee else { return 1 }
                        for i in 0 ..< Int(count) {
                            let (p, n) = (points![i], normals![i])
                            let own = color(SIMD3(p.0, p.1, p.2), SIMD3(n.0, n.1, n.2))
                            out![i] = (own.x, own.y, own.z, own.w)
                        }
                        return 0
                    }
                    _ = try check(picovdb_paint(model, &own))
                }
            }
        }

        /// Returns false if there is nothing to undo.
        @discardableResult
        public func undo() throws -> Bool {
            try check(picovdb_undo(model)) == 1
        }

        /// Returns false if there is nothing to redo.
        @discardableResult
        public func redo() throws -> Bool {
            try check(picovdb_redo(model)) == 1
        }

        public var history: History {
            var own = picovdb_history()
            picovdb_get_history(model, &own)
            return History(oldest: Int(own.oldest), current: Int(own.current), newest: Int(own.newest))
        }

        /// The most bytes that steps to undo may take. The oldest go first. It
        /// is 64 MiB to begin with.
        public func setUndoLimit(_ bytes: Int) {
            picovdb_set_undo_limit(model, bytes)
        }

        /// Lets arrays that are nearly full grow. Call it between strokes, when
        /// there is time: an array that is full grows in the middle of one, which
        /// may take 30 ms. Returns false if all have enough room.
        @discardableResult
        public func makeRoom() throws -> Bool {
            try check(picovdb_make_room(model)) == 1
        }

        /// The most threads that the `smooth`, `move`, `clay`, `flatten`, and
        /// custom brushes and the edits of whole models share their work between. The
        /// result is the same with any number.
        public func setThreads(_ count: Int = ProcessInfo.processInfo.activeProcessorCount) {
            picovdb_set_jobs(model, sideBySide, nil, UInt32(max(count, 1)))
        }

        /// Finds the first surface along a ray, such as what is under the
        /// pointer. To place the dabs of `stamp`, set `beforeStroke`. For
        /// the brushes, leave it out (see `stroke`).
        public func trace(origin: SIMD3<Float>, direction: SIMD3<Float>, maxDistance: Float = .infinity, beforeStroke: Bool = false) throws -> Hit? {
            var hit = picovdb_hit()
            let when = beforeStroke ? PICOVDB_BEFORE_STROKE : PICOVDB_NOW
            let found = try check(picovdb_trace(model, [origin.x, origin.y, origin.z], [direction.x, direction.y, direction.z], maxDistance, when.rawValue, &hit))
            return found == 1 ? Hit(hit) : nil
        }

        /// Finds the place on the surface that is closest to a point. The distance
        /// is negative inside. The place is at `point - normal * distance`.
        ///
        /// If nothing is within `maxDistance`, the distance is `maxDistance`, or
        /// `-maxDistance` inside. The normal is 0 and `surface` is 0xffffffff.
        ///
        /// Set `maxDistance` to limit the search. In the middle of a ball with a
        /// radius of 400 voxels, it can take 0.4 s without a limit.
        ///
        /// Joined solids should overlap. Solids that only touch keep a surface
        /// between them.
        ///
        /// The distance to the surface is measured to an accuracy of 0.02 voxels.
        /// Voxels round off sharp edges.
        ///
        /// Threads can call this at the same time, while none calls another method
        /// of the model. Share the model with
        /// `nonisolated(unsafe) let shared = model`. The compiler can't check that
        /// this is safe.
        public func closest(to point: SIMD3<Float>, maxDistance: Float = .infinity) throws -> Hit {
            var hit = picovdb_hit()
            try check(picovdb_closest(model, [point.x, point.y, point.z], maxDistance, &hit))
            return Hit(hit)
        }

        /// Finds the channel of surface voxels with a name, or adds it, and
        /// returns the number of its array. New surface gets the bytes in `fill`.
        public func channel(_ name: String, _ valueType: ValueType, components: Int, fill: [UInt8]) throws -> Int {
            guard components > 0, components < 256, fill.count == valueType.size * components else { throw PicoVDBError(code: PICOVDB_ERROR_BAD_OPTIONS) }
            var array: UInt32 = 0
            try check(picovdb_channel(model, name, valueType.rawValue, UInt32(components), fill, &array))
            return Int(array)
        }

        /// The bytes of an array, or nil if there is none with this number. They
        /// move when the array grows, so don't keep them. A program can write to
        /// those of a channel.
        public func bytes(of array: Int) -> UnsafeMutableRawBufferPointer? {
            var count = 0
            guard let bytes = picovdb_get_array(model, UInt32(array), &count) else { return nil }
            return UnsafeMutableRawBufferPointer(start: bytes, count: count)
        }

        /// Calls `body` for each part of an array that changed since the last
        /// call, to copy it to the GPU: with the number of the array, all of its
        /// bytes, and those that changed. At first, and after an array grew,
        /// that is all of it.
        public func takeChanges(_ body: (_ array: Int, _ bytes: UnsafeRawBufferPointer, _ changed: Range<Int>) throws -> Void) rethrows {
            var ranges = [picovdb_range](repeating: picovdb_range(), count: 256)
            while true {
                let count = Int(picovdb_take_changes(model, &ranges, UInt32(ranges.count)))
                for range in ranges[..<count] {
                    try body(Int(range.array), UnsafeRawBufferPointer(bytes(of: Int(range.array))!), range.offset ..< range.offset + range.len)
                }
                if count < ranges.count { return }
            }
        }

        /// The 128³ regions whose shape changed since the last call, by their
        /// first voxels. At first that is all of them.
        public func takeChangedRegions() -> [SIMD3<Int32>] {
            var regions: [SIMD3<Int32>] = []
            var part = [(Int32, Int32, Int32)](repeating: (0, 0, 0), count: 256)
            while true {
                let count = Int(picovdb_take_changed_regions(model, &part, 256))
                regions += part[..<count].map { SIMD3($0.0, $0.1, $0.2) }
                if count < 256 { return regions }
            }
        }

        /// The leaves that the surface passes through in a region, which is given
        /// by its first voxel. They are right until the shape of the region changes.
        public func surfaceLeaves(of region: SIMD3<Int32>) -> [SurfaceLeaf] {
            [SurfaceLeaf](unsafeUninitializedCapacity: 4096) { leaves, count in
                count = Int(picovdb_surface_leaves(model, [region.x, region.y, region.z], leaves.baseAddress!))
            }
        }

        /// Writes models to one file, as grids with these names. A `Saver` is
        /// quicker for the same models again, and can write in the background.
        public static func save(_ models: [(name: String, model: Model)], maxLevels: UInt32 = .max) throws -> Data {
            let saver = try Saver()
            try saver.copy(models, maxLevels: maxLevels)
            return try saver.write()
        }
    }

    /// Saves models again and again, while they are edited. Call `copy` where they
    /// are edited, which takes about 10 ms, and then `write` on any thread. It
    /// keeps its last file, and only compresses what changed since.
    public final class Saver: @unchecked Sendable {
        private let saver: OpaquePointer
        /// It does one call at a time.
        private let lock = NSLock()

        /// `threads` is how many share the work of `write` at most.
        public init(threads: Int = ProcessInfo.processInfo.activeProcessorCount) throws {
            var out: OpaquePointer?
            try check(picovdb_saver_create(&out))
            saver = out!
            picovdb_saver_set_jobs(saver, sideBySide, nil, UInt32(max(threads, 1)))
        }

        deinit {
            picovdb_saver_free(saver)
        }

        /// Copies models for the next file, as grids with these names. It waits
        /// for a `write` that is still running.
        public func copy(_ models: [(name: String, model: Model)], maxLevels: UInt32 = .max) throws {
            let names = models.map { strdup($0.name) }
            defer { names.forEach { free($0) } }
            _ = try lock.withLock {
                try withExtendedLifetime(models) {
                    try check(picovdb_saver_copy(saver, models.map { $0.model.model }, names.map { UnsafePointer($0) }, UInt32(models.count), maxLevels))
                }
            }
        }

        /// Writes the file of the last copy. While someone edits, call it from a
        /// queue with the quality of service `.utility`. With a higher one its
        /// threads take the cores that the brushes need.
        public func write() throws -> Data {
            try lock.withLock {
                var bytes: UnsafePointer<UInt8>?
                var count = 0
                try check(picovdb_saver_write(saver, &bytes, &count))
                return Data(bytes: bytes!, count: count)
            }
        }
    }
}

/// Runs the jobs of the library on the threads of the system.
private let sideBySide: picovdb_run = { _, job, work, count in
    // They are done with both before this returns.
    nonisolated(unsafe) let work = work
    nonisolated(unsafe) let job = job!
    DispatchQueue.concurrentPerform(iterations: Int(count)) { job(work, UInt32($0)) }
}

@discardableResult
private func check(_ code: Int32) throws -> Int32 {
    guard code >= 0 else { throw PicoVDBError(code: code) }
    return code
}
