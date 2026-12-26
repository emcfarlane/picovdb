#!/bin/sh
# Builds the npm package: JavaScript and types in dist/, and the wasm module.
set -eu
cd "$(dirname "$0")/.."
zig build wasm
rm -rf dist
# The code that entry points share goes to chunks in dist/. There, the wasm module is as far away as from ts/.
bun build --target browser --splitting --root ts --outdir dist \
  ts/picovdb.ts ts/edit.ts ts/sequence.ts ts/shaders.ts ts/stl.ts ts/stream.ts ts/wasm.ts \
  ts/gpu/cage.ts ts/gpu/fill.ts ts/gpu/skin.ts ts/gpu/textures.ts
bunx tsc -p tsconfig.build.json
# What bundlers with a file loader give for an import of the wasm module.
echo 'declare const url: string; export default url;' > dist/picovdb.wasm.d.ts
