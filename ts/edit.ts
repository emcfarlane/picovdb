// Edits models on the CPU, through the Zig library as a wasm module.
//
//   import { Editor } from './edit.ts';
//   const editor = await Editor.load();
//   using model = editor.open(bytes);
//   model.stroke({ kind: 'clay' }, [{ from, to, radius: 12 }]); // once per frame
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

const BRUSHES = ['smooth', 'move', 'clay', 'flatten'] as const;

/**
 * What a stroke does to the surface. The brushes keep the paint that is there,
 * and `move` takes it along. For exact shapes and for paint, see `Model.stamp`
 * and `Model.paintDabs`.
 */
export interface Brush {
  /**
   * What the brush does:
   * - `smooth` removes ridges and fills dents that are narrower than about half
   *   its radius, a little more with each call. With a radius of 12 voxels or
   *   less, it only evens out detail that is a few voxels wide.
   * - `move` drags the surface from one end of a dab to the other.
   * - `clay` adds a layer to the surface, or digs one off if `strength` is
   *   negative. It fills hollows before it raises what is already high, and
   *   adds another layer each time it passes. Use it to sculpt.
   * - `flatten` lowers what stands out from the surface under the brush, and
   *   never fills a hollow. A stroke leaves a strip that is flat across its
   *   width and follows the surface along its length. On a ball, the strip is
   *   still round from end to end. Clear edges stay sharp. Next to a step or a
   *   high ridge, the brush flattens only one of the two levels, so a stroke
   *   along the top of the ridge leaves it as it is. To take it down, stroke
   *   across it with a radius of at least twice its width and twice its height.
   */
  kind: (typeof BRUSHES)[number];
  /**
   * How strong the brush is, 1 by default. What it means depends on `kind`:
   * - `smooth`: how much one call smooths, from 0 to 1.
   * - `move`: how far the surface follows the brush, from 0 to 1.
   * - `clay`: how thick the layer is, from -1 to 1. At 1, each pass over a flat
   *   surface adds about 0.3 of the radius along its middle. Below 0, the brush
   *   digs.
   * - `flatten`: how fast the surface gets flat, from 0 to 1.
   *
   * The strength and the radius can change from call to call, for example with
   * the pressure of a pen. The `clay` and `flatten` brushes work as they move.
   * If you hold one still, it soon stops changing the surface.
   */
  strength?: number;
  /**
   * Whether the dabs come in pairs, as for a mirrored stroke. The default is
   * false. The first dab of each pair is for one side, and the second is for
   * the other. Work out the mirrored dabs yourself. The plane between the sides
   * can be anywhere. If one side has nothing to do, give its dab a radius of 0.
   *
   * Where both sides overlap and go the same way, they do about as much as one
   * side alone, and leave no crease. Where the sides of a `clay` or `flatten`
   * brush cross, each does its own part, so a `clay` stroke straight across the
   * middle lays about twice as much. For a `smooth` brush, the result is the
   * same as without pairs.
   *
   * If the solid and the dabs are mirror images across the plane x = 0, so is
   * the result. Across another plane, the sides can differ by a small part of a
   * voxel. A `smooth` brush with a radius over 12 voxels is an exception: next
   * to small detail, its sides can differ by about a voxel after one call, and
   * by more after many.
   */
  pairs?: boolean;
  /**
   * How the strength of a `move`, `clay`, or `flatten` brush falls from its
   * middle to its edge. The two numbers, each from 0 to 1, raise it in between:
   * the first mostly at about half the radius, and the second mostly at about
   * 0.7 of it. Zeros give a narrow brush that acts mostly in its middle. Ones
   * give a wide brush that stays strong until close to its edge. A `smooth`
   * brush ignores it.
   *
   * To draw the curve, let s be the square of the distance from the middle, in
   * radii, and a and b the two numbers. The part of the strength that is left
   * there is `(1 - s)^4 + 4 a s (1 - s)^3 + 6 b s^2 (1 - s)^2`.
   *
   * The default is `[1, 2 / 3]` for `clay` and `flatten`, and `[1 / 2, 1 / 6]`
   * for `move`.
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

/** How a model is joined with another solid. */
export interface Blend {
  /**
   * The radius of the round seam between the two solids, in voxels. It can be
   * up to 64. The default is 0, which leaves a sharp edge. A union fills the
   * corner where the surfaces meet. A cut or an intersection rounds off the
   * edge there. The seam has exactly this radius where the surfaces meet at a
   * right angle, and it reaches at most this far from each of them. A voxel on
   * the seam takes the paint and the channels of the nearer surface, or those
   * of the model if both are equally near.
   *
   * In a union, the solids don't have to touch. Where the gap between them is
   * smaller than the blend, their surfaces bulge toward each other. Where it is
   * less than about 0.6 of the blend, they join.
   *
   * Thin walls change too. A cut or an intersection thins a wall that it would
   * leave thinner than the blend, and removes one that it would leave thinner
   * than about 0.6 of the blend. A wall that the other solid only comes near
   * can also get thinner or go away. A union thickens the back of a wall that
   * is thinner than the blend.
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
 * One grid of distances that you can edit. A call that throws leaves it as it
 * was, except for a `clay` or `flatten` stroke (see `stroke`).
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
   * Returns a copy of this model from before its last step, with nothing to
   * undo. That step must be a `union`, `subtract`, or `intersect` with another
   * model, and undo must still have it, or this throws. The call ends the
   * stroke.
   */
  copyBeforeCombine(): Model {
    return new Model(this.ex, (out) => check(this.ex, 'copy', this.ex.picovdb_model_copy_before_combine(this.ptr, out)));
  }

  /**
   * Fills the dabs with solid, also in empty space (`union`), or empties them
   * (`subtract`). Use it to start a solid, to draw a tube, or to cut a hole. The
   * dabs give the exact shape. The new surface has the color, and is bare
   * without one.
   *
   * This is part of a stroke, as `stroke` is: all calls until `endStroke` are
   * one step to undo. While the pointer moves, place the dabs on the surface
   * from before the stroke (`beforeStroke` of `trace`). Otherwise the solid
   * climbs up what it adds, or gets deeper with each call.
   *
   * To mirror it, pass the dabs of both sides in one call, and leave out a side
   * that has nothing to do. Each dab needs a radius above 0, or this throws.
   */
  stamp(op: 'union' | 'subtract', dabs: Dab[], color?: Color): void {
    using memory = new Staged(this.ex);
    const code = this.ex.picovdb_stamp(this.ptr, OPS.indexOf(op), stageDabs(memory, dabs), dabs.length, memory.bytes(toBytes(color)));
    check(this.ex, 'stamp', code);
  }

  /**
   * Paints the surface inside the dabs, as a part of a stroke. Place them on the
   * surface as it is now. Mirror it as `stamp`. To paint all of the surface, see
   * `paint`.
   */
  paintDabs(dabs: Dab[], color: Color): void {
    using memory = new Staged(this.ex);
    check(this.ex, 'paint', this.ex.picovdb_paint_dabs(this.ptr, stageDabs(memory, dabs), dabs.length, memory.bytes(toBytes(color))));
  }

  /**
   * Applies a brush along some dabs. Call it each time the pointer moves, and
   * call `endStroke` when it lifts. All calls until then are one step to undo.
   *
   * A `smooth` brush treats the dabs of a call as one shape. The other brushes
   * take them in order and go on from the last call. So pass the path since then, and start it
   * exactly where the last dab ended. If you trace that point again, a `clay`
   * brush that is held still adds another layer with each call.
   *
   * The number of dabs that a path is cut into makes little difference. A dab
   * of a `clay` or `flatten` brush can be at most 256 times as long as its
   * radius, and so can the whole path of a call with a `move` brush.
   *
   * Where to place the dabs depends on the brush:
   * - `clay`, `flatten`, and `smooth`: on the surface as it is now.
   * - `move`: on the surface when the stroke starts. After that, keep the same
   *   distance from the camera, and the surface follows the pointer. If you
   *   trace again for each call, the brush slides along the surface instead.
   *
   * The call throws if the strength or the curve is out of its range, or if a
   * dab is too long or has no radius. With `pairs`, the number of dabs must be
   * even, and only one dab of each pair needs a radius.
   *
   * If a call throws, the model stays as it was, with one exception. A `clay`
   * or `flatten` call that fails partway, such as when memory runs out, can
   * leave a part of its changes. They belong to the stroke, so `undo` takes
   * back the whole stroke. If the stroke has changed nothing yet, `undo` takes
   * back the step before it.
   */
  stroke(brush: Brush, dabs: Dab[]): void {
    using memory = new Staged(this.ex);
    const floats = (values: number[]) => new Uint8Array(new Float32Array(values).buffer);
    const brushPtr = memory.bytes(new Uint8Array([
      BRUSHES.indexOf(brush.kind), 0, 0, 0,
      ...floats([brush.strength ?? 1]),
      brush.pairs ? 1 : 0, 0, 0, 0,
      brush.curve ? 1 : 0, 0, 0, 0,
      ...floats(brush.curve ?? [0, 0]),
    ]));
    check(this.ex, 'stroke', this.ex.picovdb_stroke(this.ptr, brushPtr, stageDabs(memory, dabs), dabs.length));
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
   * With a `blend`, the seam between the two is round.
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
   * Changes the blend of the last step, for example while the user drags a
   * slider. The result is the same as if that `union`, `subtract`, or
   * `intersect` had used this blend, and it stays one step to undo. Only the
   * seam is computed again, so this is faster than an undo and a new join if
   * the solids are large.
   *
   * The last step must be a `union`, `subtract`, or `intersect` with another
   * model, and undo must still have it. Pass the same model as `other`,
   * unchanged since then. This throws if there is no such step, or if the
   * bounds or the number of surface voxels of `other` changed. It doesn't
   * notice other changes, and the result can then be wrong.
   *
   * A join that changes nothing makes no step, so the last step is then an
   * earlier one. To find out, compare `history().current` before and after the
   * join. If it is the same, join again with the new blend instead of this.
   *
   * Returns true if the step now has this blend. Returns false if the step
   * would change nothing with it, and keeps the old blend. After a change,
   * steps that were undone can't be redone.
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
   * null. The direction can have any length but 0. To place the dabs of
   * `stamp`, set `beforeStroke`. For the brushes, leave it out (see `stroke`). A ray that starts behind the surface hits where it
   * comes to it.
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

function stageDabs(memory: Staged, dabs: Dab[]): number {
  return memory.floats(dabs.flatMap(({ from, to, radius }) => [...from, ...(to ?? from), radius]));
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
