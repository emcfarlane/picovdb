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

// Heights: a slope of 300 x 200 cells, with a tile less where one is missing.
var slope = (0..<201 * 301).map { Float($0 % 301) * 0.25 }
let (ground, cells) = try PicoVDB.heightsToGrid(slope, width: 301, depth: 201, voxelsPerUnit: 2)
expect(cells.activeVoxels == 300 * 200 && cells.leafCount == 0, "all cells are there")
expect(cells.worldMin == [0, -0.5, 0] && cells.worldMax == [150, 75, 100], "the box of the ground: \(cells)")
expect(try PicoVDB.heightsToGrid(slope, width: 301, depth: 201, voxelsPerUnit: 2, threads: 1).pvdb == ground, "one thread gives the same ground")
expect(try PicoVDB.heightsToGrid(slope, width: 301, depth: 201, voxelsPerUnit: 2, step: 0.25, range: -10...200, floor: -3).stats.worldMin.y == -3, "the floor is given")
expectError(-13, "a range that is too small") { _ = try PicoVDB.heightsToGrid(slope, width: 301, depth: 201, voxelsPerUnit: 2, range: 0...70) }
expectError(-10, "a model of heights") { _ = try PicoVDB.Model(opening: ground, valueType: .u16) }
slope[302] = .nan
expect(try PicoVDB.heightsToGrid(slope, width: 301, depth: 201, voxelsPerUnit: 2).stats.activeVoxels == 300 * 200 - 128 * 128, "a tile is only in coarser levels")


// The same slope to read. Its tile in the corner is only in the second level.
let table = try PicoVDB.Heights(opening: PicoVDB.heightsToGrid(slope, width: 301, depth: 201, voxelsPerUnit: 2).pvdb)
expect(table.levelCount == 3 && table.pageCount == 5 + 2 + 1, "levels and pages: \(table.levelCount), \(table.pageCount)")
let place = try table.at(x: 10.5, z: 200)
expect(place! == (5.25, SIMD2(0.5, 0)), "the slope: \(place!)")
expect(try table.at(x: 300.5, z: 0) == nil, "outside of the ground")
expectError(-5, "a point that isn't a number") { _ = try table.at(x: .nan, z: 0) }
let second = try table.info(level: 1)
expect(second.width == 151 && second.depth == 101 && second.spacing == 2 && second.highest == 150, "the second level: \(second)")
let rows = try table.rows(level: 1)
expect(rows.count == 151 * 101 && rows[151 * 7 + 20] == 20, "its heights")
expectError(-5, "a level too far") { _ = try table.rows(level: 3) }
let boxes = try (0..<5).flatMap { try table.boxes(of: $0) }
expect(boxes.reduce(0) { $0 + ($1.max.0 - $1.min.0) * ($1.max.2 - $1.min.2) } == 300 * 200 - 128 * 128, "the boxes of the full resolution cover its tiles")
for page in [-1, 8] { expectError(-5, "page \(page)") { _ = try table.boxes(of: page) } }
expect(table.withBytes(of: .pages) { $0.count } == 8 * 131 * 131 * 2, "the pages")
expectError(-10, "the heights of a mesh") { _ = try PicoVDB.Heights(opening: mesh) }
expectError(-8, "the heights of nothing") { _ = try PicoVDB.Heights(opening: Data()) }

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
try body.stroke(.init(.add), [.init(from: [20, 20, 0], to: [40, 20, 0], radius: 12)])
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
for kind in [PicoVDB.Brush.Kind.move, .smooth, .move] {
    for model in [threaded, alone] { try model.stroke(.init(kind, strength: 0.8), [.init(from: [20, 20, 0], to: [24, 26, -3], radius: 25)]) }
}
for array in 0 ... pigment { expect(threaded.bytes(of: array)!.elementsEqual(alone.bytes(of: array)!), "threads change array \(array)") }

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
for i in 0 ..< 10 { try body.stroke(.init(.carve), [.init(from: [20, 20, Float(i)], radius: 9)]) }
body.endStroke()
writing.wait()
expect(try written!.get() == before, "a file that was written during a stroke")
try saver.copy([("body", body)])
expect(try saver.write() == PicoVDB.Model.save([("body", body)]), "a file with parts of the last one")
follow()

expectError(-9, "no such grid") { _ = try PicoVDB.Model(opening: file, name: "leg") }
expectError(-8, "no file") { _ = try PicoVDB.Model(opening: Data()) }
expectError(-5, "a bad dab") { try body.stroke(.init(.add), [.init(from: .zero, radius: .nan)]) }
expectError(-5, "a bad fill") { _ = try body.channel("gloss", .u8, components: 2, fill: [1]) }
expectError(-5, "a bad offset") { try peg.offset(.nan) }
expectError(-6, "an offset that is too large") { try peg.offset(1e9) }
expectError(-5, "a bad placement") { try peg.combine(.union, pair, at: .init(scale: 0)) }
expectError(-5, "a union without an end") { try peg.combine(.union, .custom(min: .init(repeating: -.infinity), max: .zero) { $0.x }) }
expectError(-5, "an image with too few pixels") { try peg.paint(.image(pixels: Data(count: 20), width: 2, height: 3, size: 9)) }
print("The Swift wrapper works.")
