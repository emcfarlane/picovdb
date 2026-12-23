// Uses the Swift wrapper as an app does. scripts/test_swift.sh runs it.

import Foundation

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
_ = body.takeChangedRegions()
try body.stroke(.init(.add), [.init(from: [20, 20, 0], to: [40, 20, 0], radius: 12)])
follow()
expect(!body.takeChangedRegions().isEmpty, "regions changed")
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
print("The Swift wrapper works.")
