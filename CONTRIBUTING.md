# Contributing

## Development

The TypeScript library and the viewer use [Bun](https://bun.sh).

```bash
bun install
zig build wasm     # the editor, the viewer, and most tests need it
zig build test
bun run check      # type check
bun test           # skips the GPU tests without a GPU
bun run dev        # serve the viewer at http://localhost:8000
bun run build      # build the npm package
scripts/test_package.sh # install the package in an empty app and use it
bun run gen        # generate the structs from laze/ with the laze command
```

Before `bun run dev`, download the example models to `data/`:

```bash
gh release download 0.0.2 --pattern '*.pvdb' --pattern '*.glb' --dir data
```

The viewer opens other `.pvdb` and `.stl` files with **Open a file**. For a `.pvdb` file in `data/`,
you can also add its name to the address, such as `?model=sphere.pvdb`.

### Release

1. Set `version` in `package.json` with a pull request, and merge it.
2. Once the checks of `main` pass, publish a GitHub release whose tag is the version, such as
   `gh release create 0.1.0 --target main --generate-notes`. Add `--prerelease` for one that
   `npm install` shouldn't pick by itself.
3. [`release.yml`](.github/workflows/release.yml) builds the package, tests it, and stages it on npm.
   It also adds the command `picovdb` for each system to the GitHub release.
4. Approve it on npmjs.com, or with `npm stage list` and `npm stage approve <id>`.

