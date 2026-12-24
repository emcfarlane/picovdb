// Modelling in the console of the browser. Try this:
//
//   const model = await scene.model;
//   const core = model.copy();
//   await kernels.offset(model, 2);
//   model.subtract(core).subtract(box([4000, 0, 0], [4000, 4000, 4000]));

import { Editor, box, capsule, color, cylinder, shape, sphere, triplanar, type Model } from '../ts/edit.ts';
import { FillKernels } from '../ts/gpu/fill.ts';
import { initWasm } from '../ts/wasm.ts';
import wasmURL from '../zig-out/wasm/picovdb.wasm' with { type: 'file' };

export interface Page {
  /** The model that is drawn, if it isn't a file. */
  readonly model: Model | undefined;
  /** Reads all of the file that is drawn, and the name of the grid that is picked. It throws if something else is asked for before this and `ready` are done. */
  read(ready: Promise<unknown>): Promise<{ bytes: Uint8Array; name?: string }>;
  /** Draws a model. The camera stays where it is if the model is at the same place. */
  show(model: Model, isSamePlace: boolean): void;
}

export function addConsole(device: GPUDevice, page: Page): void {
  Object.assign(globalThis, { sphere, box, capsule, cylinder, shape, color, triplanar });
  let kernels: FillKernels | undefined;
  Object.defineProperty(globalThis, 'kernels', { get: () => (kernels ??= new FillKernels(device)) });

  let editor: Promise<Editor> | null = null;
  globalThis.scene = {
    /** Makes other models, to join with the one that is drawn. */
    get editor(): Promise<Editor> {
      return (editor ??= initWasm({ wasmURL }).then(() => Editor.load()));
    },
    /** The model that is drawn. Its edits show at once. */
    get model(): Promise<Model> {
      return (async () => {
        if (page.model) return page.model;
        editor = null; // the memory of the last model goes with it
        const { bytes, name } = await page.read(scene.editor);
        const model = (await scene.editor).open(bytes, { name, format: 'u16' });
        page.show(model, true);
        return model;
      })();
    },
    /** Draws another model instead. */
    set model(value: Model) {
      page.show(value, false);
    },
  };
}

declare global {
  var kernels: FillKernels;
  var scene: { readonly editor: Promise<Editor>; get model(): Promise<Model>; set model(value: Model) };
}
