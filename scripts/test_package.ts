// Uses the npm package as an app does. test_package.sh installs it and runs this in Node.
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { decodePicoVDB, encodePicoVDB } from '@emcfarlane/picovdb';
import { PicoVDBCage } from '@emcfarlane/picovdb/cage';
import { Editor, sphere, type Vec3 } from '@emcfarlane/picovdb/edit';
import { FillKernels } from '@emcfarlane/picovdb/kernels';
import { PicoVDBSequence, framesOf } from '@emcfarlane/picovdb/sequence';
import { picovdbCageWgsl, picovdbHeightsWgsl, picovdbWgsl } from '@emcfarlane/picovdb/shaders';
import { PicoVDBSkin } from '@emcfarlane/picovdb/skin';
import { importSTL } from '@emcfarlane/picovdb/stl';
import { PicoVDBStream } from '@emcfarlane/picovdb/stream';
import { PicoVDBTextures } from '@emcfarlane/picovdb/textures';
import { initWasm } from '@emcfarlane/picovdb/wasm';
import type wasmURL from '@emcfarlane/picovdb/picovdb.wasm'; // only bundlers can load it, but it has to have a type

for (const value of [FillKernels, importSTL, PicoVDBCage, PicoVDBSequence, PicoVDBSkin, PicoVDBStream, PicoVDBTextures]) assert.equal(typeof value, 'function');
assert.match(picovdbWgsl, /fn picovdbTrace\(/);
assert.match(picovdbCageWgsl, /fn picovdbCageFind\(/);
assert.match(picovdbHeightsWgsl, /fn picovdbTraceHeights\(/);

const url: typeof wasmURL = import.meta.resolve('@emcfarlane/picovdb/picovdb.wasm');
await initWasm({ wasmBinary: await readFile(new URL(url)) });
const editor = await Editor.load();
const model = editor.create().union(sphere([0, 0, 0], 20));
const top: Vec3 = [0, 20, 0];
const next = model.copy();
next.stroke({ kind: 'add' }, [{ from: top, to: top, radius: 6 }]);
const file = await decodePicoVDB(editor.save({ first: model, second: next }));
assert.deepEqual(file.names, ['first', 'second']);

// Written in TypeScript, and opened by the library again.
const opened = editor.open(await encodePicoVDB(file), { name: 'second' });
const distance = opened.trace([0, 50, 0], [0, -1, 0])?.distance;
assert.ok(distance !== undefined && Math.abs(distance - 24) < 0.1, `hit at ${distance}`);

// Two frames of a sequence.
file.names.fill('model');
const sequence = await decodePicoVDB(await encodePicoVDB(file));
assert.equal(framesOf(sequence.names).length, 2);
console.log('The package works.');
