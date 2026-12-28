// Edits models on the CPU, through the Zig library as a wasm module.
//
//   import { Editor } from './edit.ts';
//   const editor = await Editor.load();
//   using model = editor.open(bytes);
//   model.stroke({ kind: 'carve' }, [{ from, to, radius: 12 }]); // once per frame
//   model.endStroke();
//   model.undo();
//
// Edits of a whole model change it, and return it:
//
//   using bolt = editor.create().union(sphere([0, 0, 0], 20)).subtract(box([0, 0, 0], [30, 4, 4]));
//   model.union(bolt, { scale: 0.5, move: [0, 40, 0] }).paint(color([0.8, 0.1, 0.1]));
//
// A model is in the arrays that the shaders bind. Copy what changed before a
// frame is drawn:
//
//   for (const { array, size, offset, bytes } of model.takeChanges()) {
//     if (buffers[array].size < size) buffers[array] = createBuffer(size);
//     device.queue.writeBuffer(buffers[array], offset, bytes);
//   }
//
// picovdbTrace also needs the textures that PicoVDBTextures in gpu/textures.ts makes from them.

import type { Format } from './picovdb.ts';
import { Staged, VALUE_KEEP, VALUE_TYPES, check, checkIdle, instantiate, runWith, type Exports } from './wasm.ts';

export type Vec3 = [number, number, number];

/** The arrays of a model by number. Those of further channels follow. */
export const ARRAYS = ['grids', 'roots', 'uppers', 'lowers', 'leaves', 'values'] as const;

/** sRGB from 0 to 1, and how much it covers of what is below. */
export type Color = [number, number, number, number];

const BRUSHES = ['add', 'carve', 'paint', 'smooth', 'move', 'clay', 'flatten'] as const;

export interface Brush {
  /**
   * A smooth brush takes off ridges and fills dents that are narrower than
   * about half its radius. With a radius of 12 voxels or less, it does this
   * only to those that are a few voxels wide. With a radius over 256 voxels,
   * that width no longer grows.
   *
   * A clay brush lays a layer on the surface, or digs one off. It lays most
   * where the surface is low, and nothing where the surface is high above what
   * is around it. When it digs, most comes off where the surface is high.
   * Strokes over each other build up.
   *
   * A flatten brush takes off what is above a plane through the surface under
   * the brush. It fills nothing. Along a stroke the plane bends as the surface
   * does, so a stroke on a ball leaves a strip that is flat across its width.
   * The edge where two flat places meet stays sharp. Strokes over a flat place
   * take nothing off.
   *
   * Clay and flatten brushes take the dabs one after the other. What they do
   * depends on how far the brush goes, so the number of dabs makes little
   * difference. Each dab can be at most 256 times its radius long. A dab with
   * the same `from` and `to` is a tap. It does nothing if the dab before it in
   * the stroke ended there, so a pen that is held still changes nothing. If a
   * call with such a brush throws, the model can keep a part of what the call
   * did, as a part of the stroke.
   *
   * For clay and flatten brushes, give points on the surface as it is now. For
   * add and carve brushes, give points on the surface from before the stroke
   * (`beforeStroke` of `trace`). Otherwise an add brush climbs up what it adds,
   * and a carve brush digs deeper with each call.
   */
  kind: (typeof BRUSHES)[number];
  /**
   * sRGB from 0 to 1, and how much the paint covers: what a paint brush paints,
   * and the paint of new surface that add and carve make. They leave it bare by
   * default. The others keep the paint that is there, and a move brush takes
   * it along.
   */
  color?: Color;
  /**
   * How much a smooth brush does in one call, or how much of the way the
   * surface goes with a move brush, from 0 to 1. For a clay brush it is how
   * much a stroke lays on, up to 1, or digs off, down to -1. At 1, a stroke
   * over a level surface is 0.3 of the radius high in its middle. For a flatten
   * brush it is how fast the surface gets flat, from 0 to 1. The others don't
   * read it. The default is 1.
   */
  strength?: number;
  /**
   * If the dabs come in pairs, for a brush that is on two sides at the same
   * time, such as in a mirrored stroke. The first dab of each pair is for one
   * side, and the second is for the other. If a side has nothing to do, give it
   * a dab with a radius of 0. The other dab of the pair needs a radius. The
   * default is false.
   *
   * Where both sides reach and go the same way, the brush does about as much as
   * one side alone. Where the sides of a clay or flatten brush cross, each does
   * its own part, as two strokes would. So a clay stroke straight across the
   * middle lays about twice as much. A move, clay or flatten brush leaves no
   * crease where the two sides meet.
   *
   * If the solid and the dabs are the same on both sides of the plane x = 0,
   * the solid stays the same on both sides. The exception is a smooth brush
   * with a radius over 12 voxels. Next to small detail its two sides can differ
   * by up to a voxel after one stroke, and by more after several.
   */
  pairs?: boolean;
  /**
   * How the strength of a move, clay or flatten brush falls from 1 in its
   * middle to 0 at its end. The first number raises it around half the radius,
   * and the second around 0.7 of the radius. Both are from 0 to 1. With 0 and 0
   * the brush is the sharpest, and with 1 and 1 the flattest. By default, a
   * clay or flatten brush has the curve 1 and 2/3, and a move brush has 1/2 and
   * 1/6. The others don't read it.
   */
  curve?: [number, number];
}

/** A ball, or one moved from one point to another, in voxels. */
export interface Dab {
  from: Vec3;
  to?: Vec3;
  radius: number;
}

/** @internal */
export const OPS = ['union', 'subtract', 'intersect'] as const;

/**
 * Where a model goes: it is scaled, then turned, then moved. Its values stay as
 * they are if it is only moved by whole voxels and turned by quarters.
 * Otherwise they are taken from between its voxels.
 */
export interface Placement {
  /** The same along all axes. */
  scale?: number;
  /** A quaternion with a length of 1: x, y, z, w. */
  rotation?: [number, number, number, number];
  /** In voxels. */
  move?: Vec3;
}

/** The seam between two solids that are joined. */
export interface Blend {
  /**
   * The blend makes the seam round. It is a length from 0 to 64 voxels, and 0
   * leaves the edge sharp. Where the surfaces meet at a right angle, the blend
   * is the radius of the seam. The seam never reaches further than the blend
   * from either surface, so surfaces that are further apart get no seam. The
   * default is 0.
   *
   * A cut with a blend takes off more than the solid. It also takes off what is
   * left of a wall if that is thinner than about 0.6 of the blend, even if the
   * solid only comes near the wall. A union makes a wall that is thinner than
   * the blend thicker on its back.
   */
  blend?: number;
}

/** A solid to join a model with, or to cut from it. */
export type Shape =
  | { kind: 'sphere'; center: Vec3; radius: number }
  | { kind: 'box'; center: Vec3; half: Vec3; radius: number }
  | { kind: 'capsule' | 'cylinder'; from: Vec3; to: Vec3; radius: number }
  | { kind: 'custom'; distance: (x: number, y: number, z: number) => number; min: Vec3; max: Vec3 };

export function sphere(center: Vec3, radius: number): Shape {
  return { kind: 'sphere', center, radius };
}

/** half is half the size along each axis. The radius makes the edges round, and adds to that. */
export function box(center: Vec3, half: Vec3, radius = 0): Shape {
  return { kind: 'box', center, half, radius };
}

/** A ball moved from one point to another. */
export function capsule(from: Vec3, to: Vec3, radius: number): Shape {
  return { kind: 'capsule', from, to, radius };
}

/** Its ends are flat. */
export function cylinder(from: Vec3, to: Vec3, radius: number): Shape {
  return { kind: 'cylinder', from, to, radius };
}

/**
 * A shape of your own: a function that gives the distance of a point from the
 * surface in voxels, negative inside. That can be too near to zero but not too
 * far from it, as what is far from the surface is left out. min and max are a
 * box that the surface is in. They can be infinite for a cut or an intersection.
 */
export function shape(distance: (x: number, y: number, z: number) => number, { min, max }: { min: Vec3; max: Vec3 }): Shape {
  return { kind: 'custom', distance, min, max };
}

/** A color for all of the surface, or a function of a point on it, in voxels, and of the way that it faces there. */
export type Paint =
  | { kind: 'color'; color: Color }
  | { kind: 'image'; image: Pixels; size: number }
  | ((point: Vec3, normal: Vec3) => Color);

/** sRGB with alpha, row by row from the top, such as ImageData. */
export interface Pixels {
  data: Uint8Array | Uint8ClampedArray;
  width: number;
  height: number;
}

/** One color. alpha is how much it covers of what is below. */
export function color(rgb: Vec3, alpha = 1): Paint {
  return { kind: 'color', color: [...rgb, alpha] };
}

/**
 * An image that is projected onto the surface along each axis, so it needs no
 * texture coordinates. It repeats every `size` voxels. Its top is up (+y) on the
 * sides, and to the back (-z) on faces up and down.
 */
export function triplanar(image: Pixels, size: number): Paint {
  return { kind: 'image', image, size };
}

/** Where a ray meets the surface of a model, or the place that is closest to a point. */
export interface Hit {
  /** Along the ray or to the point, in voxels. */
  distance: number;
  /** The voxel whose cell the surface passes through there. */
  voxel: Vec3;
  /** Its index among the surface voxels, for the colors and the channels. */
  surface: number;
  /** Out of the surface, with a length of 1. */
  normal: Vec3;
}

/**
 * Numbers of strokes, 1 for the first one that changes a model. So
 * `current - oldest` can be undone, and `newest - current` redone.
 */
export interface History {
  /** The last one that can't be undone any more, or 0. The undo limit raises it. */
  oldest: number;
  /** The last one that is done. A stroke that changes nothing leaves it as it was. */
  current: number;
  /** The last one that can be redone. */
  newest: number;
}

/** Part of an array that changed. */
export interface Change {
  /** Its number, as in ARRAYS. */
  array: number;
  /** The bytes of the whole array. All of it is a change when it grew. */
  size: number;
  offset: number;
  /** The new bytes, in the memory of the library. The next call may move them. */
  bytes: Uint8Array<ArrayBuffer>;
}

/** Holds models in one memory, so that they can be saved together. */
export class Editor {
  private readonly ex: Exports;

  private constructor(ex: Exports) {
    this.ex = ex;
  }

  static async load(): Promise<Editor> {
    return new Editor(await instantiate());
  }

  /** A model with nothing in it. halfWidth is that of the narrow band, in voxels. */
  create({ halfWidth = 3, format = 'u16' }: { halfWidth?: number; format?: Format } = {}): Model {
    return new Model(this.ex, (out) => check(this.ex, 'create', this.ex.picovdb_model_create(halfWidth, VALUE_TYPES.indexOf(format), out)));
  }

  /**
   * Opens a grid of a file by its name, or the first one. The model keeps the
   * format of its values, or stores them in another one from then on. Open 'u8'
   * as 'u16' to sculpt: a gentle smooth brush does less than a step of 8 bits.
   */
  open(file: Uint8Array, { name, format }: { name?: string; format?: Format } = {}): Model {
    using memory = new Staged(this.ex);
    const ptr = memory.bytes(file);
    const namePtr = name === undefined ? 0 : memory.string(name);
    const valueType = format === undefined ? VALUE_KEEP : VALUE_TYPES.indexOf(format);
    return new Model(this.ex, (out) => check(this.ex, 'open', this.ex.picovdb_model_open(ptr, file.length, namePtr, valueType, out)));
  }

  /** Writes models of this editor to one file, by name. maxLevels limits the coarser levels of each. */
  save(models: Record<string, Model>, options: SaveOptions = {}): Uint8Array<ArrayBuffer> {
    using saver = this.saver();
    return saver.save(models, options);
  }

  /** For an app that saves its models again and again. */
  saver(): Saver {
    return new Saver(this.ex);
  }
}

export interface SaveOptions {
  maxLevels?: number;
}

/**
 * Saves models of an editor again and again. It keeps its last file, and takes
 * the parts that are the same from there. Free it after use.
 */
export class Saver {
  private readonly ex: Exports;
  private pointer: number;

  /** @internal */
  constructor(ex: Exports) {
    using memory = new Staged(ex);
    const out = memory.words([0]);
    check(ex, 'saver', ex.picovdb_saver_create(out));
    this.ex = ex;
    this.pointer = new Uint32Array(ex.memory.buffer, out, 1)[0];
  }

  save(models: Record<string, Model>, { maxLevels = Infinity }: SaveOptions = {}): Uint8Array<ArrayBuffer> {
    if (!this.pointer) throw new Error('the saver was freed');
    using memory = new Staged(this.ex);
    const own = Object.values(models);
    if (own.some((model) => model.ex !== this.ex)) throw new Error('a model of another editor');
    const pointers = memory.words(own.map((model) => model.ptr));
    const names = memory.words(Object.keys(models).map((name) => memory.string(name)));
    check(this.ex, 'save', this.ex.picovdb_saver_copy(this.pointer, pointers, names, own.length, Math.min(maxLevels, 0xffffffff)));
    const out = memory.words([0, 0]);
    check(this.ex, 'save', this.ex.picovdb_saver_write(this.pointer, out, out + 4));
    const [ptr, len] = new Uint32Array(this.ex.memory.buffer, out, 2);
    return new Uint8Array(this.ex.memory.buffer, ptr, len).slice();
  }

  free(): void {
    this.ex.picovdb_saver_free(this.pointer);
    this.pointer = 0;
  }

  [Symbol.dispose](): void {
    this.free();
  }
}

/**
 * One grid of distances. A call that throws leaves it as it was, except for a
 * stroke of a clay or flatten brush (see `kind` of `Brush`).
 */
export class Model {
  /** @internal */
  readonly ex: Exports;
  /**
   * How many kernels need it as it is.
   * @internal
   */
  readers = 0;
  private pointer: number;

  /** @internal */
  constructor(ex: Exports, make: (out: number) => void) {
    using memory = new Staged(ex);
    const out = memory.words([0]);
    make(out);
    this.ex = ex;
    this.pointer = new Uint32Array(ex.memory.buffer, out, 1)[0];
  }

  /** @internal */
  get ptr(): number {
    if (!this.pointer) throw new Error('the model was freed');
    checkIdle(this.ex);
    return this.pointer;
  }

  /** Another model like this one, with nothing to undo. */
  copy(): Model {
    return new Model(this.ex, (out) => check(this.ex, 'copy', this.ex.picovdb_model_copy(this.ptr, out)));
  }

  /**
   * A copy of this model as it was before its last step, with nothing to undo.
   * That step has to be a `union`, `subtract` or `intersect` with another model
   * that can be undone, or this throws. The call ends the stroke.
   */
  copyBeforeCombine(): Model {
    return new Model(this.ex, (out) => check(this.ex, 'copy', this.ex.picovdb_model_copy_before_combine(this.ptr, out)));
  }

  /**
   * Applies a brush along some dabs, which act as one shape together. A move
   * brush takes them one after the other: give it the way since the last call,
   * which can be at most 256 times the radius. All calls until endStroke are
   * one step to undo. End a stroke when the hand lifts, as a move brush
   * remembers its way until then.
   */
  stroke(brush: Brush, dabs: Dab[]): void {
    using memory = new Staged(this.ex);
    const floats = (values: number[]) => new Uint8Array(new Float32Array(values).buffer);
    const brushPtr = memory.bytes(new Uint8Array([
      BRUSHES.indexOf(brush.kind), 0, 0, 0,
      ...toBytes(brush.color),
      ...floats([brush.strength ?? 1]),
      brush.pairs ? 1 : 0, 0, 0, 0,
      brush.curve ? 1 : 0, 0, 0, 0,
      ...floats(brush.curve ?? [0, 0]),
    ]));
    const dabsPtr = memory.floats(dabs.flatMap(({ from, to, radius }) => [...from, ...(to ?? from), radius]));
    check(this.ex, 'stroke', this.ex.picovdb_stroke(this.ptr, brushPtr, dabsPtr, dabs.length));
  }

  endStroke(): void {
    this.ex.picovdb_stroke_end(this.ptr);
  }

  /**
   * Adds another model, or a shape. This one can be the other one too. To turn a
   * model, add it to one with nothing in it. As with the two below:
   *
   * It ends the stroke, and is one step to undo if it changes anything. A voxel
   * has the paint and the channels of the solid that gave it its surface, so a
   * cut shows the paint of the one that cuts. A shape has the color, or is bare
   * without one. A channel that only the other model has is left out: add it with
   * `channel` first.
   *
   * A blend makes the seam round. On the seam, a voxel has the paint and the
   * channels of the nearer surface. Where both are equally near, it has those
   * of this model.
   */
  union(other: Model, options?: Placement & Blend): this;
  union(shape: Shape, options?: { color?: Color } & Blend): this;
  union(other: Model | Shape, options?: Placement & { color?: Color } & Blend): this {
    return this.combine('union', other, options);
  }

  /** Cuts another model or a shape off. */
  subtract(other: Model, options?: Placement & Blend): this;
  subtract(shape: Shape, options?: { color?: Color } & Blend): this;
  subtract(other: Model | Shape, options?: Placement & { color?: Color } & Blend): this {
    return this.combine('subtract', other, options);
  }

  /** Keeps only what is also in another model or a shape. */
  intersect(other: Model, options?: Placement & Blend): this;
  intersect(shape: Shape, options?: { color?: Color } & Blend): this;
  intersect(other: Model | Shape, options?: Placement & { color?: Color } & Blend): this {
    return this.combine('intersect', other, options);
  }

  /**
   * Gives the last step another blend. That step has to be a `union`,
   * `subtract` or `intersect` with another model that can be undone, and `other`
   * has to be the model of that step, as it was then. Without such a step, or
   * with a model of another size, this throws. A call that changed nothing made
   * no step, and one larger than the undo limit can't be undone.
   *
   * The result is the same as if that call had been given this blend, and it
   * stays one step to undo. Only the leaves near the seam are made again. That
   * is quicker than to undo the step and join again if the solids are large and
   * the seam is small. When the blend changes, steps that were undone can't be
   * redone.
   *
   * Returns false if the step would change nothing with this blend. Then the
   * step keeps the blend it had.
   */
  reblend(other: Model, blend: number): boolean {
    if (other.ex !== this.ex) throw new Error('a model of another editor');
    return check(this.ex, 'blend', this.ex.picovdb_reblend(this.ptr, other.ptr, blend)) === 1;
  }

  private combine(what: (typeof OPS)[number], other: Model | Shape, { scale = 1, rotation = [0, 0, 0, 1], move = [0, 0, 0], color, blend = 0 }: Placement & { color?: Color } & Blend = {}): this {
    const { ex, ptr } = this;
    using memory = new Staged(ex);
    const op = OPS.indexOf(what);
    if (other instanceof Model) {
      if (other.ex !== ex) throw new Error('a model of another editor');
      check(ex, what, ex.picovdb_combine(ptr, other.ptr, memory.floats([scale, ...rotation, ...move]), op, blend));
      return this;
    }
    const out = memory.words(new Array(16).fill(0));
    const colorPtr = memory.bytes(toBytes(color));
    const call = () => ex.picovdb_combine_shape(ptr, out, colorPtr, op, blend);
    switch (other.kind) {
      case 'sphere':
        ex.picovdb_sphere(out, memory.floats(other.center), other.radius);
        break;
      case 'box':
        ex.picovdb_box(out, memory.floats(other.center), memory.floats(other.half), other.radius);
        break;
      case 'capsule':
        ex.picovdb_capsule(out, memory.floats(other.from), memory.floats(other.to), other.radius);
        break;
      case 'cylinder':
        ex.picovdb_cylinder(out, memory.floats(other.from), memory.floats(other.to), other.radius);
        break;
      case 'custom':
        ex.picovdb_browser_shape(out, memory.floats(other.min), memory.floats(other.max));
        check(ex, what, runWith(ex, distancesOf(ex, other.distance), call));
        return this;
    }
    check(ex, what, call());
    return this;
  }

  /**
   * Moves all of the surface out by so many voxels, or in if it is below zero.
   * Edges get round where they move away from. Each part of the surface takes the
   * paint and the channels that are nearest to where it came from. It ends the
   * stroke, and is one step to undo. More than 8 voxels take several rounds.
   *
   * To hollow a model, take a smaller copy off it:
   *
   *     using core = model.copy().offset(-2);
   *     model.subtract(core);
   */
  offset(amount: number): this {
    check(this.ex, 'offset', this.ex.picovdb_offset(this.ptr, amount));
    return this;
  }

  /** Paints all of the surface. It ends the stroke, and is one step to undo. */
  paint(paint: Paint): this {
    const { ex, ptr } = this;
    using memory = new Staged(ex);
    let code: number;
    if (typeof paint === 'function') {
      code = runWith(ex, colorsOf(ex, paint), () => ex.picovdb_browser_paint(ptr));
    } else if (paint.kind === 'color') {
      code = ex.picovdb_paint_color(ptr, memory.bytes(toBytes(paint.color)));
    } else {
      const { data, width, height } = paint.image;
      if (data.length !== width * height * 4) throw new Error(`an image of ${width} by ${height} pixels with ${data.length} bytes`);
      code = ex.picovdb_paint_image(ptr, memory.bytes(data), width, height, paint.size);
    }
    check(ex, 'paint', code);
    return this;
  }

  /**
   * Finds the first surface along a ray, such as what is under the pointer, or
   * null. The direction can have any length but 0. A brush that adds should
   * follow the surface from before its stroke, or it climbs up what it adds. A
   * ray that starts behind the surface hits where it comes to it.
   */
  trace(origin: Vec3, direction: Vec3, { maxDistance = Infinity, beforeStroke = false }: { maxDistance?: number; beforeStroke?: boolean } = {}): Hit | null {
    using memory = new Staged(this.ex);
    const ray = memory.floats([...origin, ...direction]);
    const out = memory.words(new Array(8).fill(0));
    if (check(this.ex, 'trace', this.ex.picovdb_trace(this.ptr, ray, ray + 12, maxDistance, beforeStroke ? 1 : 0, out)) === 0) return null;
    return readHit(this.ex, out);
  }

  /**
   * Finds the place on the surface that is closest to a point. The distance is
   * negative inside. The place is at `point - normal * distance`.
   *
   * If nothing is within `maxDistance`, the distance is `maxDistance`, or
   * `-maxDistance` inside. The normal is 0 and `surface` is 0xffffffff.
   *
   * Set `maxDistance` to limit the search. In the middle of a ball with a radius
   * of 400 voxels, it takes about a second without a limit.
   *
   * Joined solids should overlap. Solids that only touch keep a surface between
   * them.
   *
   * The distance to the surface is measured to an accuracy of 0.02 voxels. Voxels
   * round off sharp edges.
   */
  closest(point: Vec3, { maxDistance = Infinity }: { maxDistance?: number } = {}): Hit {
    using memory = new Staged(this.ex);
    const out = memory.words(new Array(8).fill(0));
    const found = check(this.ex, 'closest', this.ex.picovdb_closest(this.ptr, memory.floats(point), maxDistance, out));
    const hit = readHit(this.ex, out);
    // The library rounds the limit to an f32.
    return found ? hit : { ...hit, distance: Math.sign(hit.distance) * maxDistance };
  }

  /** Returns false if there is nothing to undo. */
  undo(): boolean {
    return check(this.ex, 'undo', this.ex.picovdb_undo(this.ptr)) === 1;
  }

  /** Returns false if there is nothing to redo. */
  redo(): boolean {
    return check(this.ex, 'redo', this.ex.picovdb_redo(this.ptr)) === 1;
  }

  history(): History {
    using memory = new Staged(this.ex);
    const out = memory.words([0, 0, 0]);
    this.ex.picovdb_get_history(this.ptr, out);
    const [oldest, current, newest] = new Uint32Array(this.ex.memory.buffer, out, 3);
    return { oldest, current, newest };
  }

  /** Sets the most bytes that steps to undo may take. The oldest go first. It is 64 MiB to begin with. */
  setUndoLimit(bytes: number): void {
    this.ex.picovdb_set_undo_limit(this.ptr, Math.min(bytes, 0xffffffff));
  }

  /**
   * Lets arrays that are nearly full grow. Call it between strokes, when there
   * is time: an array that is full grows in the middle of one, and all of it
   * has to be sent to the GPU again. Returns false if all have enough room.
   */
  makeRoom(): boolean {
    return check(this.ex, 'make room', this.ex.picovdb_make_room(this.ptr)) === 1;
  }

  /**
   * Finds the channel of surface voxels with a name, or adds it, and returns
   * the number of its array. New surface gets the bytes in fill.
   */
  channel(name: string, format: Format, components: number, fill: Uint8Array): number {
    using memory = new Staged(this.ex);
    const out = memory.words([0]);
    const size = { u8: 1, u16: 2, f16: 2, f32: 4 }[format] * components;
    if (fill.length !== size) throw new Error(`fill has ${fill.length} bytes, not ${size}`);
    check(this.ex, 'channel', this.ex.picovdb_channel(this.ptr, memory.string(name), VALUE_TYPES.indexOf(format), components, memory.bytes(fill), out));
    return new Uint32Array(this.ex.memory.buffer, out, 1)[0];
  }

  /** The bytes of an array, in the memory of the library. The next call may move them. */
  array(array: number): Uint8Array<ArrayBuffer> {
    const [ptr, size] = this.locate(array);
    return new Uint8Array(this.ex.memory.buffer as ArrayBuffer, ptr, size);
  }

  /** What changed in the arrays since the last call. At first that is all of them. */
  takeChanges(): Change[] {
    const ranges = this.take(3, (out, capacity) => this.ex.picovdb_take_changes(this.ptr, out, capacity));
    const places = new Map(ranges.map(([array]) => [array, this.locate(array)]));
    // Nothing moves from here on.
    return ranges.map(([array, offset, length]) => {
      const [ptr, size] = places.get(array)!;
      return { array, size, offset, bytes: new Uint8Array(this.ex.memory.buffer as ArrayBuffer, ptr + offset, length) };
    });
  }

  /** The 128³ regions whose shape changed since the last call, by their first voxels. At first that is all of them. */
  takeChangedRegions(): Vec3[] {
    return this.take(3, (out, capacity) => this.ex.picovdb_take_changed_regions(this.ptr, out, capacity)).map((v) => v.map((n) => n | 0) as Vec3);
  }

  /** Gives back the memory of the model. */
  free(): void {
    if (this.readers > 0) throw new Error('a kernel is still at work on the model');
    if (this.pointer) this.ex.picovdb_model_free(this.ptr);
    this.pointer = 0;
  }

  [Symbol.dispose](): void {
    this.free();
  }

  /** Where an array is, and how many bytes it has. */
  private locate(array: number): [number, number] {
    using memory = new Staged(this.ex);
    const out = memory.words([0]);
    const ptr = this.ex.picovdb_get_array(this.ptr, array, out) >>> 0;
    if (!ptr) throw new Error(`there is no array ${array}`);
    return [ptr, new Uint32Array(this.ex.memory.buffer, out, 1)[0]];
  }

  /** Records of some words each, from a call that is made until it has no more. */
  private take(words: number, call: (out: number, capacity: number) => number): number[][] {
    using memory = new Staged(this.ex);
    const capacity = 256;
    const out = memory.words(new Array(capacity * words).fill(0));
    const records: number[][] = [];
    while (true) {
      const count = call(out, capacity);
      const read = new Uint32Array(this.ex.memory.buffer, out, count * words);
      for (let i = 0; i < count; i++) records.push([...read.subarray(i * words, (i + 1) * words)]);
      if (count < capacity) return records;
    }
  }
}

function readHit(ex: Exports, at: number): Hit {
  const floats = new Float32Array(ex.memory.buffer, at, 8);
  const [, x, y, z, surface] = new Int32Array(ex.memory.buffer, at, 8);
  return { distance: floats[0], voxel: [x, y, z], surface: surface >>> 0, normal: [...floats.subarray(5)] as Vec3 };
}

function toBytes(color: Color = [0, 0, 0, 0]): Uint8Array {
  return Uint8Array.from(color, (v) => Math.round(Math.min(Math.max(v, 0), 1) * 255));
}

/** Fills the distances that the library asks a shape for. */
function distancesOf(ex: Exports, distance: (x: number, y: number, z: number) => number): (origin: number, step: number, out: number) => void {
  return (origin, step, out) => {
    const [x, y, z] = new Float32Array(ex.memory.buffer, origin, 3);
    const distances = new Float32Array(ex.memory.buffer, out, 512);
    for (let n = 0; n < 512; n++) distances[n] = distance(x + step * (n >> 6), y + step * ((n >> 3) & 7), z + step * (n & 7));
  };
}

/** Fills the colors that the library asks a paint for. */
function colorsOf(ex: Exports, paint: (point: Vec3, normal: Vec3) => Color): (count: number, points: number, normals: number, out: number) => void {
  return (count, points, normals, out) => {
    const p = new Float32Array(ex.memory.buffer, points, count * 3);
    const n = new Float32Array(ex.memory.buffer, normals, count * 3);
    const colors = new Uint8Array(ex.memory.buffer, out, count * 4);
    for (let i = 0; i < count; i++) colors.set(toBytes(paint([p[3 * i], p[3 * i + 1], p[3 * i + 2]], [n[3 * i], n[3 * i + 1], n[3 * i + 2]])), 4 * i);
  };
}
