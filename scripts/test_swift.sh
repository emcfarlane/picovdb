#!/bin/sh
# Compiles the Swift wrapper with the library for macOS, and tests it.
set -eu
cd "$(dirname "$0")/.."
zig build xcframework
framework=zig-out/PicoVDB.xcframework/macos-arm64
swiftc -swift-version 6 -warnings-as-errors -I "$framework/Headers" -L "$framework" -lpicovdb \
  swift/PicoVDB.swift swift/test/main.swift -o zig-out/swift-test
zig-out/swift-test
