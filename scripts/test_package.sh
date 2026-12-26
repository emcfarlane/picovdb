#!/bin/sh
# Packs the npm package, installs it in an empty app, and uses it there.
set -eu
cd "$(dirname "$0")/.."
app=$(mktemp -d)
trap 'rm -rf "$app"' EXIT
npm pack --pack-destination "$app"
cp scripts/test_package.ts "$app/main.ts"
bin=$PWD/node_modules/.bin
types=$PWD/node_modules/@types
cd "$app"
echo '{ "private": true, "type": "module" }' > package.json
npm install --no-audit --no-fund ./*.tgz
"$bin/tsc" --noEmit --strict --target esnext --module nodenext --typeRoots "$types" --types node main.ts
node main.ts
