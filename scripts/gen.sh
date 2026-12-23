#!/bin/sh
# Generates the structs of the file format and of the GPU buffers from their
# schemas in laze/. Needs laze: https://github.com/lazebuild/laze
set -eu
cd "$(dirname "$0")/.."
LAZE="${LAZE:-laze}"
"$LAZE" gen -t laze/zig -D runtime=../laze.zig -use laze/gpu.json -o src/gen laze/file.json
"$LAZE" gen -t laze/ts -D runtime=../laze.ts -use laze/gpu.json -o ts/gen laze/file.json
"$LAZE" gen -t laze/wgsl -D prefix=PicoVDB -o wgsl/gen laze/gpu.json
"$LAZE" gen -t laze/zig -D runtime=../laze.zig -o src/gen laze/fill.json
"$LAZE" gen -t laze/wgsl -D prefix=PicoVDB -o wgsl/gen laze/fill.json
