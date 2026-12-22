// Host side of wgsl/radix_sort.wgsl and wgsl/unique.wgsl. Plans a stable
// sort of u32 keys with u32 payloads, in the caller's buffers, and finds
// the distinct keys.

import sortWgsl from '../../wgsl/radix_sort.wgsl' with { type: 'text' };
import uniqueWgsl from '../../wgsl/unique.wgsl' with { type: 'text' };
import { Scratch, createStorage, readBackTotals } from './device.ts';
import { Kernels, indexWgsl, submitPass } from './kernels.ts';
import { Scanner, type ScanPlan } from './scan.ts';

const TILE = 1024;
const RADIX = 16;
const PASSES = 8;

/** Most keys one sort takes: one dispatch dimension of tiles. */
export const MAX_SORT_KEYS = 65535 * TILE;

export class Sorter {
  readonly device: GPUDevice;
  readonly scanner: Scanner;
  readonly layout: GPUBindGroupLayout;
  readonly histogram: GPUComputePipeline;
  readonly scatter: GPUComputePipeline;
  private readonly kernels: Kernels;

  constructor(device: GPUDevice, scanner: Scanner = new Scanner(device)) {
    this.device = device;
    this.scanner = scanner;
    this.kernels = new Kernels(device, 'unique', indexWgsl + uniqueWgsl, ['mark', 'compact']);
    this.layout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      ],
    });
    const module = device.createShaderModule({ code: sortWgsl });
    const layout = device.createPipelineLayout({ bindGroupLayouts: [this.layout] });
    this.histogram = device.createComputePipeline({ layout, compute: { module, entryPoint: 'histogram' } });
    this.scatter = device.createComputePipeline({ layout, compute: { module, entryPoint: 'scatter' } });
  }

  /** Plans an in place sort of the first n key and value pairs. The plan is valid while scratch is. */
  plan(scratch: Scratch, keys: GPUBuffer, vals: GPUBuffer, n: number): SortPlan {
    return new SortPlan(this, scratch, keys, vals, n);
  }

  /** Sorts n keys in place, with their payloads if given, and returns the distinct ones in order. The caller owns the result. */
  async unique(keys: GPUBuffer, n: number, vals?: GPUBuffer): Promise<{ keys: GPUBuffer; count: number }> {
    const { device } = this;
    using scratch = new Scratch(device);
    const payload = vals ?? scratch.storage(n * 4, 'unique payload');
    // One extra entry holds the scan total.
    const flags = scratch.storage((n + 1) * 4, 'unique flags');
    submitPass(device, (pass) => {
      this.plan(scratch, keys, payload, n).encode(pass);
      this.kernels.run(pass, 'mark', n + 1, { 0: keys, 1: flags });
      this.scanner.plan(scratch, flags, n + 1).encode(pass);
    });
    const [count] = await readBackTotals(device, [{ buffer: flags, index: n }]);
    const out = createStorage(device, count * 4, 'unique keys');
    submitPass(device, (pass) => this.kernels.run(pass, 'compact', n, { 0: keys, 1: flags, 2: out }));
    return { keys: out, count };
  }
}

export class SortPlan {
  private readonly sorter: Sorter;
  private readonly numTiles: number;
  private readonly bindGroups: GPUBindGroup[] = []; // one per pass
  private readonly histScan: ScanPlan;

  constructor(sorter: Sorter, scratch: Scratch, keys: GPUBuffer, vals: GPUBuffer, n: number) {
    this.sorter = sorter;
    const { device } = sorter;
    this.numTiles = Math.max(1, Math.ceil(n / TILE));
    if (n > MAX_SORT_KEYS) throw new Error(`sort of ${n} elements exceeds the limit of ${MAX_SORT_KEYS}`);

    const keysB = scratch.storage(n * 4, 'sort keys');
    const valsB = scratch.storage(n * 4, 'sort payload');
    const hist = scratch.storage(RADIX * this.numTiles * 4, 'sort histogram');
    this.histScan = sorter.scanner.plan(scratch, hist, RADIX * this.numTiles);

    for (let pass = 0; pass < PASSES; pass++) {
      const params = scratch.uniform(16);
      device.queue.writeBuffer(params, 0, new Uint32Array([n, pass * 4, this.numTiles]));
      const forward = pass % 2 === 0;
      this.bindGroups.push(
        device.createBindGroup({
          layout: sorter.layout,
          entries: [
            { binding: 0, resource: { buffer: params } },
            { binding: 1, resource: { buffer: forward ? keys : keysB } },
            { binding: 2, resource: { buffer: forward ? vals : valsB } },
            { binding: 3, resource: { buffer: forward ? keysB : keys } },
            { binding: 4, resource: { buffer: forward ? valsB : vals } },
            { binding: 5, resource: { buffer: hist } },
          ],
        })
      );
    }
  }

  encode(pass: GPUComputePassEncoder): void {
    for (const bindGroup of this.bindGroups) {
      pass.setPipeline(this.sorter.histogram);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(this.numTiles);
      this.histScan.encode(pass);
      pass.setPipeline(this.sorter.scatter);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(this.numTiles);
    }
  }
}
