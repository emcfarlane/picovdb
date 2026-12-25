// Reads the skin and the clips of a .glb file, the binary form of glTF 2.0. Such a file can have a
// mesh with a skeleton, and animations of the skeleton, called clips here.
//
// This reads only what the files of the examples have: one skin, one mesh with one primitive, numbers
// that are packed and not normalized, nodes without a scale or a matrix, linear interpolation from 0
// to the end of the clip, and all data in the file itself. It doesn't check that.

import type { SkinVertices } from '../ts/gpu/skin.ts';

/** A motion that repeats. */
export interface Clip {
  name: string;
  /** In seconds. */
  duration: number;
  /** The matrices of all bones at a time, as PicoVDBSkin.move takes them. */
  bonesAt(time: number): Float32Array<ArrayBuffer>;
}

/** A model with bones: the vertices that say which parts follow which bones, and how the bones move. */
export interface Figure {
  vertices: SkinVertices;
  clips: Clip[];
}

interface Node { children?: number[]; translation?: number[]; rotation?: number[] }
interface Gltf {
  nodes: Node[];
  meshes: { primitives: { attributes: Record<string, number> }[] }[];
  skins: { joints: number[]; inverseBindMatrices: number }[];
  animations: {
    name: string;
    channels: { sampler: number; target: { node: number; path: 'translation' | 'rotation' } }[];
    samplers: { input: number; output: number }[];
  }[];
  accessors: { bufferView: number; componentType: number; count: number; type: string }[];
  bufferViews: { byteOffset: number }[];
}

const WIDTHS: Record<string, number> = { SCALAR: 1, VEC3: 3, VEC4: 4, MAT4: 16 };

/** Reads a .glb file. Throws if it is of another kind. */
export function readGlb(bytes: ArrayBuffer): Figure {
  // The first chunk is the JSON, and the second the data. Each has 8 bytes before it.
  const jsonBytes = new DataView(bytes).getUint32(12, true);
  const gltf = JSON.parse(new TextDecoder().decode(new Uint8Array(bytes, 20, jsonBytes))) as Gltf;
  const data = 28 + jsonBytes;

  /** The numbers of an accessor. */
  const read = (index: number): Float32Array => {
    const { bufferView, componentType, count, type } = gltf.accessors[index];
    const Numbers = componentType === 5126 ? Float32Array : Uint8Array;
    return Float32Array.from(new Numbers(bytes, data + gltf.bufferViews[bufferView].byteOffset, count * WIDTHS[type]));
  };

  const { nodes } = gltf;
  const { attributes } = gltf.meshes[0].primitives[0];
  const [{ joints, inverseBindMatrices }] = gltf.skins;
  const inverse = read(inverseBindMatrices);
  const parents = new Map(nodes.flatMap(({ children = [] }, parent) => children.map((child) => [child, parent])));

  const clips = gltf.animations.map(({ name, channels, samplers }): Clip => {
    const curves = channels.map(({ sampler, target }) => ({ ...target, times: read(samplers[sampler].input), values: read(samplers[sampler].output) }));
    const duration = Math.max(...curves.map(({ times }) => times.at(-1)!));
    return {
      name,
      duration,
      bonesAt(time) {
        const posed = nodes.map((node) => ({ ...node }));
        for (const { node, path, times, values } of curves) posed[node][path] = blend(times, values, time % duration, path === 'rotation');
        const places = new Map<number, number[]>();
        /** The global matrix of a node, which includes those of all its parents. */
        const placeOf = (node: number): number[] => {
          const parent = parents.get(node);
          const place = places.get(node) ?? (parent === undefined ? matrixOf(posed[node]) : multiply(placeOf(parent), matrixOf(posed[node])));
          places.set(node, place);
          return place;
        };
        return new Float32Array(joints.flatMap((node, bone) => multiply(placeOf(node), inverse.subarray(bone * 16, bone * 16 + 16))));
      },
    };
  });
  return { vertices: { positions: read(attributes.POSITION), joints: read(attributes.JOINTS_0), weights: read(attributes.WEIGHTS_0) }, clips };
}

/** The value of a curve at a time. For a rotation, the values are quaternions, and it takes the shorter way between two. */
function blend(times: Float32Array, values: Float32Array, time: number, isRotation: boolean): number[] {
  const width = values.length / times.length;
  const valueAt = (key: number) => [...values.subarray(key * width, (key + 1) * width)];
  const next = times.findIndex((t) => t > time);
  const share = (time - times[next - 1]) / (times[next] - times[next - 1]);
  const [from, to] = [valueAt(next - 1), valueAt(next)];
  const sign = isRotation && from.reduce((sum, v, i) => sum + v * to[i], 0) < 0 ? -1 : 1;
  const mixed = from.map((v, i) => v * (1 - share) + sign * to[i] * share);
  // Keys are close to each other, so this is as good as turning at an even speed.
  const length = isRotation ? Math.hypot(...mixed) : 1;
  return mixed.map((v) => v / length);
}

/** The matrix of a node on its own, column by column. */
function matrixOf({ translation = [0, 0, 0], rotation: [x, y, z, w] = [0, 0, 0, 1] }: Node): number[] {
  return [
    1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w), 0,
    2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w), 0,
    2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y), 0,
    ...translation, 1,
  ];
}

const multiply = (a: ArrayLike<number>, b: ArrayLike<number>): number[] =>
  Array.from({ length: 16 }, (_, i) => [0, 1, 2, 3].reduce((sum, k) => sum + a[k * 4 + (i % 4)] * b[i - (i % 4) + k], 0));
