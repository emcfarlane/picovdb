// Running compute kernels: the entry points of a shader module by name.

/** The most workgroups along x. More go in rows, of this many each. */
const ROW = 65535;

/** Buffers, textures and samplers by binding number. An entry point takes exactly the bindings it uses. */
export type Bindings = Record<number, GPUBuffer | GPUTextureView | GPUSampler>;

export class Kernels {
  readonly device: GPUDevice;
  private readonly label: string;
  private readonly module: GPUShaderModule;
  /** By entry point. Each is made on its first use. */
  private readonly pipelines = new Map<string, GPUComputePipeline>();

  constructor(device: GPUDevice, label: string, code: string) {
    this.device = device;
    this.label = label;
    this.module = device.createShaderModule({ label, code });
  }

  private pipeline(entryPoint: string): GPUComputePipeline {
    let pipeline = this.pipelines.get(entryPoint);
    if (!pipeline) {
      pipeline = this.device.createComputePipeline({ label: `${this.label} ${entryPoint}`, layout: 'auto', compute: { module: this.module, entryPoint } });
      this.pipelines.set(entryPoint, pipeline);
    }
    return pipeline;
  }

  /** Dispatches some workgroups, and whole rows if they are more than one. */
  dispatch(pass: GPUComputePassEncoder, name: string, groups: number, bindings: Bindings): void {
    if (groups === 0) return;
    const pipeline = this.pipeline(name);
    pass.setPipeline(pipeline);
    pass.setBindGroup(
      0,
      this.device.createBindGroup({
        label: name,
        layout: pipeline.getBindGroupLayout(0),
        entries: Object.entries(bindings).map(([binding, bound]) => ({ binding: Number(binding), resource: 'usage' in bound ? { buffer: bound } : bound })),
      })
    );
    pass.dispatchWorkgroups(Math.min(groups, ROW), Math.ceil(groups / ROW));
  }
}
