import { test } from 'bun:test';
import { Scratch, hasWebGPU, requestDevice, createU32Buffer, readBackU32 } from './device.ts';
import { mulberry32, assertU32ArrayEqual } from './test_util.ts';
import { Scanner } from './scan.ts';

const gpu = await hasWebGPU();

function exclusiveScanRef(input: Uint32Array): Uint32Array {
  const out = new Uint32Array(input.length);
  let sum = 0;
  for (let i = 0; i < input.length; i++) {
    out[i] = sum;
    sum = (sum + input[i]) >>> 0;
  }
  return out;
}

test.skipIf(!gpu)('exclusive scan matches JS reference', async () => {
  const device = await requestDevice();
  const scanner = new Scanner(device);
  const rand = mulberry32(1);

  for (const n of [1, 7, 256, 1024, 1025, 4096, 65536, 1 << 20]) {
    const input = new Uint32Array(n);
    for (let i = 0; i < n; i++) input[i] = Math.floor(rand() * 1000);
    const expected = exclusiveScanRef(input);

    const buffer = createU32Buffer(device, input);
    using scratch = new Scratch(device);
    const plan = scanner.plan(scratch, buffer, n);
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    plan.encode(pass);
    pass.end();
    device.queue.submit([encoder.finish()]);

    const got = await readBackU32(device, buffer, n);
    assertU32ArrayEqual(got, expected, `scan n=${n}`);
    buffer.destroy();
  }
});
