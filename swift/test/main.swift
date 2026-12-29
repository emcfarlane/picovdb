// Uses the Swift wrapper as an app does. scripts/test_swift.sh runs it.

import Foundation
import simd

func expect(_ condition: Bool, _ what: String, line: Int = #line) {
    if condition { return }
    print("swift/test/main.swift:\(line): \(what)")
    exit(1)
}

func expectError(_ code: Int32, _ what: String, line: Int = #line, _ body: () throws -> Void) {
    do {
        try body()
    } catch let error as PicoVDBError {
        return expect(error.code == code, "\(what): \(error)", line: line)
    } catch {}
    expect(false, "\(what) didn't fail as it should", line: line)
}

/// A tetrahedron as text.
let corners = ["0 0 0", "40 0 0", "0 40 0", "0 0 40"]
let faces = [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]].map { face in
    "facet normal 0 0 0 outer loop " + face.map { "vertex \(corners[$0])" }.joined(separator: " ") + " endloop endfacet"
}
let stl = Data("solid a\n\(faces.joined(separator: "\n"))\nendsolid a\n".utf8)
expect(try PicoVDB.stlInfo(stl).triangleCount == 4, "triangles")
let (mesh, stats) = try PicoVDB.stlToGrid(stl, voxelsPerUnit: 5, valueType: .u8, maxLevels: 1)
expect(stats.surfaceVoxels > 0, "surface voxels")
expect(try PicoVDB.stlToGrid(stl, voxelsPerUnit: 5, valueType: .u8, maxLevels: 1, threads: 1).0 == mesh, "one thread gives the same file")

let body = try PicoVDB.Model(opening: mesh, valueType: .u16)
expect(body.bytes(of: PicoVDB.Arrays.grids)!.load(fromByteOffset: 12, as: UInt32.self) == 1, "it is u16 now")
let hit = try body.trace(origin: [20, 20, -50], direction: [0, 0, 2])
expect(abs(hit!.distance - 50) < 0.1 && hit!.normal.z < -0.99, "the bottom is under the ray: \(hit!)")
expect(try body.trace(origin: [20, 20, -50], direction: [0, 0, 2], maxDistance: 40) == nil, "the bottom is too far")
let below = try body.closest(to: [40, 40, -20])
expect(abs(below.distance - 20) < 0.1 && below.normal.z < -0.99, "the bottom is closest: \(below)")
expect(try body.closest(to: [40, 40, 10], maxDistance: 5).distance == -5, "it is further inside")

let fill = [Float16](repeating: 0.5, count: 6).withUnsafeBytes { Array($0) }
let pigment = try body.channel("pigment", .f16, components: 6, fill: fill)
expect(body.bytes(of: pigment)!.bindMemory(to: Float16.self).allSatisfy { $0 == 0.5 }, "the channel is filled")
expect(body.bytes(of: pigment + 1) == nil, "there is one channel")

// Copies follow what changed.
var copies: [Int: [UInt8]] = [:]
@MainActor func follow() {
    body.takeChanges { array, bytes, changed in
        if copies[array]?.count != bytes.count { copies[array] = Array(bytes) }
        copies[array]!.replaceSubrange(changed, with: bytes[changed])
    }
    for (array, copy) in copies { expect(copy.elementsEqual(body.bytes(of: array)!), "the copy of array \(array)") }
}
follow()
expect(copies.count == pigment + 1, "all arrays are new at first")
expect(Set(body.takeChangedRegions().flatMap(body.surfaceLeaves).map(\.index)).count > 1, "an opened model lists its leaves")
try body.stamp(.union, [.init(from: [20, 20, 0], to: [40, 20, 0], radius: 12)])
follow()
expect(body.takeChangedRegions().flatMap(body.surfaceLeaves).map(\.min.2).min()! < -11, "the ball is in a box")
expect(try body.trace(origin: [20, 20, -50], direction: [0, 0, 1])!.distance < 39, "the ball is in the way")
expect(abs(try body.trace(origin: [20, 20, -50], direction: [0, 0, 1], beforeStroke: true)!.distance - 50) < 0.1, "it wasn't before the stroke")
body.endStroke()
expect(body.history == .init(oldest: 0, current: 1, newest: 1), "one stroke: \(body.history)")
expect(try body.undo() && !body.undo(), "one to undo")
follow()
expect(try body.redo() && !body.redo(), "one to redo")
follow()

// Threads make no difference to the result.
let threaded = try PicoVDB.Model(opening: PicoVDB.Model.save([("", body)]))
let alone = try PicoVDB.Model(opening: PicoVDB.Model.save([("", body)]))
threaded.setThreads()
for kind in [PicoVDB.Brush.Kind.move, .smooth, .clay, .flatten, .move] {
    for model in [threaded, alone] { try model.stroke(.init(kind, strength: 0.8), [.init(from: [20, 20, 0], to: [24, 26, -3], radius: 25)]) }
}
for array in 0 ... pigment { expect(threaded.bytes(of: array)!.elementsEqual(alone.bytes(of: array)!), "threads change array \(array)") }

// A pair with nothing on one side does the same as a single dab.
let dab = PicoVDB.Dab(from: [24, 26, -3], to: [30, 24, -4], radius: 14)
try threaded.stroke(.init(.clay, strength: 0.5, pairs: true), [dab, .init(from: .zero, radius: 0)])
try alone.stroke(.init(.clay, strength: 0.5), [dab])
expect(threaded.bytes(of: 5)!.elementsEqual(alone.bytes(of: 5)!), "a pair with nothing on one side")

// A curve changes what a brush does.
let sharp = try PicoVDB.Model(opening: PicoVDB.Model.save([("", alone)]))
try sharp.stroke(.init(.clay, strength: 0.5, curve: [0, 0]), [dab])
try alone.stroke(.init(.clay, strength: 0.5), [dab])
expect(!sharp.bytes(of: 5)!.elementsEqual(alone.bytes(of: 5)!), "a sharper brush")

// Clay as a function, for each point and for each block.
@Sendable func layer(_ tip: PicoVDB.CustomBrush.Tip, _ point: SIMD3<Float>, _ normal: SIMD3<Float>) -> Float {
    let foot = (point - tip.center) / tip.radius
    let level = simd_clamp(1 - (simd_dot(foot, tip.up) - tip.height / tip.radius) / 0.15, 0, 2)
    return level * max(simd_dot(normal, tip.up), 0)
}
let flat = try PicoVDB.Model(valueType: .f32)
try flat.combine(.union, .box(center: [0, -20, 0], half: [60, 20, 40]))
let points = try PicoVDB.Model(copying: flat)
let blocks = try PicoVDB.Model(copying: flat)
points.setThreads()
let over = [PicoVDB.Dab(from: [-30, 0, 4], to: [20, 0, 4], radius: 18), PicoVDB.Dab(from: [30, 0, 4], to: [-20, 0, 4], radius: 18)]
try flat.stroke(.init(.clay, strength: 0.6, pairs: true), over)
try points.stroke(PicoVDB.CustomBrush(amount: 0.6 * 0.3, largestFactor: 2, pairs: true, factor: layer), over)
try blocks.stroke(PicoVDB.CustomBrush.blocks(amount: 0.6 * 0.3, largestFactor: 2, pairs: true) { tip, block, out in
    for n in 0 ..< 512 { out[n] = layer(tip, block.point(n), block.normal(n)) }
}, over)
expect(points.bytes(of: 5)!.elementsEqual(blocks.bytes(of: 5)!), "points and blocks give the same")
for x in stride(from: Float(-40), through: 40, by: 5) {
    let heights = try [flat, points].map { try $0.trace(origin: [x, 50, 2], direction: [0, -1, 0])!.distance }
    expect(abs(heights[0] - heights[1]) < 0.1, "clay as a function at \(x): \(heights)")
}
expect(try flat.trace(origin: [0, 50, 4], direction: [0, -1, 0])!.distance < 48, "the clay is there")
points.endStroke()
expect(try points.undo() && abs(points.trace(origin: [0, 50, 4], direction: [0, -1, 0])!.distance - 50) < 0.01, "a stroke of a function is one step")
let crease = PicoVDB.CustomBrush(amount: -0.2) { tip, point, _ in
    let rest = max(1 - simd_distance(point, tip.center) / tip.radius, 0)
    return rest * rest * rest
}
try points.stroke(crease, [over[0]])
expect(try points.trace(origin: [0, 50, 4], direction: [0, -1, 0])!.distance > 50.5, "a crease digs")

nonisolated(unsafe) var calls = (all: 0, stray: 0)
try blocks.stroke(PicoVDB.CustomBrush(amount: 0.1) { tip, point, normal in
    calls.all += 1
    if simd_length(normal) < 0.5 || simd_distance(point, tip.center) > tip.radius * 1.001 { calls.stray += 1 }
    return 1
}, [over[0]])
expect(calls.all > 0 && calls.stray == 0, "a function gets only points on the surface: \(calls)")

// Whole models.
let peg = try PicoVDB.Model()
let red = SIMD4<UInt8>(200, 30, 10, 255)
try peg.combine(.union, .box(center: .zero, half: [30, 5, 5]), color: red)
try peg.combine(.union, .custom(min: [20, -10, -10], max: [40, 10, 10]) { simd_length($0 - [30, 0, 0]) - 10 })
try peg.combine(.subtract, .cylinder(from: [30, -20, 0], to: [30, 20, 0], radius: 3))
try peg.combine(.subtract, .capsule(from: [-30, 0, 0], to: [-20, 0, 0], radius: 3))
try peg.combine(.intersect, .sphere(center: [5, 0, 0], radius: 34))
expect(peg.history.newest == 5, "each one is a step: \(peg.history)")
expect(abs(try peg.trace(origin: [25, 50, 0], direction: [0, -1, 0])!.distance - (50 - Float(75).squareRoot())) < 0.05, "the ball has its height")
expect(try peg.trace(origin: [30, 50, 0], direction: [0, -1, 0]) == nil, "there is a hole in it")
let upright = PicoVDB.Placement(scale: 1.5, rotation: simd_quatf(angle: .pi / 2, axis: [0, 0, 1]), move: [0, 100, 0])
let halves = PicoVDB.Paint.custom { point, normal in point.x < 0 && simd_length(normal) > 0.99 ? [255, 255, 0, 255] : [0, 0, 255, 128] }
let pair = try PicoVDB.Model(copying: peg)
let same = try PicoVDB.Model(copying: peg)
pair.setThreads()
for model in [pair, same] {
    try model.combine(.union, peg, at: upright)
    try model.paint(halves)
}
expect(pair.history.newest == 2, "a copy has nothing to undo: \(pair.history)")
for array in 0 ... PicoVDB.Arrays.values { expect(pair.bytes(of: array)!.elementsEqual(same.bytes(of: array)!), "threads change array \(array) of the pair") }
@MainActor func topColor() throws -> SIMD4<UInt8> {
    let top = try pair.trace(origin: [-5, 300, 0], direction: [0, -1, 0])!
    expect(top.voxel.y > 100, "x is up now: \(top)")
    let first = pair.bytes(of: PicoVDB.Arrays.grids)!.load(fromByteOffset: 60, as: UInt32.self)
    return pair.bytes(of: PicoVDB.Arrays.values)!.load(fromByteOffset: (Int(first) + top.surface) * 4, as: SIMD4<UInt8>.self)
}
expect(try topColor() == [255, 255, 0, 255], "the left is yellow: \(try topColor())")
try pair.paint(.image(pixels: Data([UInt8](repeating: 255, count: 2 * 3 * 4)), width: 2, height: 3, size: 20))
expect(try topColor() == [255, 255, 255, 255], "the image is over it: \(try topColor())")
try pair.paint(.color(red))
expect(try topColor() == red, "all of it is red: \(try topColor())")

// A shell of two voxels.
let core = try PicoVDB.Model(copying: peg)
try core.offset(-2)
let shell = try PicoVDB.Model(copying: peg)
shell.setThreads()
try shell.offset(1)
try shell.combine(.subtract, core)
let wall = try shell.trace(origin: [25, 50, 0], direction: [0, -1, 0])!
expect(abs(wall.distance - (50 - Float(96).squareRoot())) < 0.1, "the ball grew by one: \(wall)")
let inner = try shell.trace(origin: [24, 0, 0], direction: [0, 1, 0])!
expect(abs(inner.distance - Float(28).squareRoot()) < 0.1, "there is room inside of it: \(inner)")
expect(shell.history.newest == 2, "an offset is one step: \(shell.history)")

// A post on a flat floor, with a round seam. The ray goes down 3 voxels away from
// the post, where the seam is `above` voxels higher than the floor.
let blended = try PicoVDB.Model()
try blended.combine(.union, .box(center: [0, -30, 0], half: [60, 30, 60]))
try blended.combine(.union, .cylinder(from: .zero, to: [0, 40, 0], radius: 20), color: red, blend: 10)
let arc = try blended.trace(origin: [23, 50, 0], direction: [0, -1, 0])!
let above = 10 - Float(100 - 7 * 7).squareRoot()
expect(abs(arc.distance - (50 - above)) < 0.1, "the seam is round: \(arc), not \(above) above")
try blended.combine(.subtract, blended, at: .init(move: [0, 40, 0]), blend: 4)
expect(blended.history.newest == 3, "each one is a step: \(blended.history)")

let ball = try PicoVDB.Model()
try ball.combine(.union, .sphere(center: .zero, radius: 20))
let place = PicoVDB.Placement(move: [40, 0, 0])
let block = try PicoVDB.Model(copying: blended)
try blended.combine(.union, ball, at: place, blend: 3)
expect(try blended.reblend(ball, blend: 8), "the seam gets another blend")
expect(blended.history.newest == 4, "it stays one step: \(blended.history)")
try block.combine(.union, ball, at: place, blend: 8)
expect(try PicoVDB.Model.save([("", blended)]) == PicoVDB.Model.save([("", block)]), "as if it had that at once")
expect(try block.undo() && PicoVDB.Model.save([("", PicoVDB.Model(beforeCombineOf: blended))]) == PicoVDB.Model.save([("", block)]), "a copy without the step")

while try body.makeRoom() {}
follow()

let empty = try PicoVDB.Model()
let file = try PicoVDB.Model.save([("body", body), ("Leer é", empty)], maxLevels: 0)
let again = try PicoVDB.Model(opening: file, name: "body")
expect(try PicoVDB.Model.save([("body", again), ("Leer é", empty)], maxLevels: 0) == file, "a file that is opened and saved is the same")

// A file is of the models as they were, however they change while it is written.
let saver = try PicoVDB.Saver()
try saver.copy([("body", body)])
let before = try PicoVDB.Model.save([("body", body)])
let writing = DispatchGroup()
nonisolated(unsafe) var written: Result<Data, any Error>?
DispatchQueue.global().async(group: writing) { written = Result { try saver.write() } }
for i in 0 ..< 10 { try body.stamp(.subtract, [.init(from: [20, 20, Float(i)], radius: 9)]) }
body.endStroke()
writing.wait()
expect(try written!.get() == before, "a file that was written during a stroke")
try saver.copy([("body", body)])
expect(try saver.write() == PicoVDB.Model.save([("body", body)]), "a file with parts of the last one")
follow()

expectError(-9, "no such grid") { _ = try PicoVDB.Model(opening: file, name: "leg") }
expectError(-8, "no file") { _ = try PicoVDB.Model(opening: Data()) }
expectError(-5, "a bad dab") { try body.stamp(.union, [.init(from: .zero, radius: .nan)]) }
expectError(-5, "a bad curve") { try body.stroke(.init(.clay, curve: [0, 2]), [.init(from: .zero, radius: 9)]) }
expectError(-5, "half a pair") { try body.stroke(.init(.clay, pairs: true), [.init(from: .zero, radius: 9)]) }
expectError(-5, "a bad amount") { try body.stroke(PicoVDB.CustomBrush(amount: 2, factor: layer), [.init(from: .zero, radius: 9)]) }
expectError(-5, "a function that gives no number") { try points.stroke(PicoVDB.CustomBrush(amount: 0.1) { _, _, _ in .nan }, [.init(from: [50, 0, 0], radius: 9)]) }
expectError(-5, "a bad fill") { _ = try body.channel("gloss", .u8, components: 2, fill: [1]) }
expectError(-5, "a bad offset") { try peg.offset(.nan) }
expectError(-6, "an offset that is too large") { try peg.offset(1e9) }
expectError(-5, "a bad placement") { try peg.combine(.union, pair, at: .init(scale: 0)) }
expectError(-5, "a union without an end") { try peg.combine(.union, .custom(min: .init(repeating: -.infinity), max: .zero) { $0.x }) }
expectError(-5, "a bad blend") { try peg.combine(.union, .sphere(center: .zero, radius: 5), blend: 65) }
expectError(-5, "no step to blend again") { _ = try peg.reblend(ball, blend: 3) }
expectError(-5, "an image with too few pixels") { try peg.paint(.image(pixels: Data(count: 20), width: 2, height: 3, size: 9)) }
print("The Swift wrapper works.")
