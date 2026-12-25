// Reads the skin and the clips of a .glb file, the binary form of glTF 2.0. It has a mesh with a
// skeleton, and motions of the skeleton.
//
// This reads what the files of the examples have: one skin, one mesh in one part, nodes without a
// matrix, keys that blend in straight lines, and all data in the file itself. It doesn't check that.

import type { SkinVertices } from '../ts/gpu/skin.ts';

/** A motion that repeats. */
export interface Clip {
  name: string;
  /** In seconds. */
  duration: number;
  /** The matrices of all bones at a time, as PicoVDBSkin.move takes them. */
  bonesAt(time: number): Float32Array<ArrayBuffer>;
}

export interface Figure {
  vertices: SkinVertices;
  clips: Clip[];
}

interface Node { children?: number[]; translation?: number[]; rotation?: number[]; scale?: number[] }
interface Accessor { bufferView: number; byteOffset?: number; componentType: number; count: number; type: string; normalized?: boolean }
interface Gltf {
  nodes: Node[];
  meshes: { primitives: { attributes: Record<string, number> }[] }[];
  skins: { joints: number[]; inverseBindMatrices: number }[];
  animations: {
    name: string;
    channels: { sampler: number; target: { node: number; path: 'translation' | 'rotation' | 'scale' } }[];
    samplers: { input: number; output: number }[];
  }[];
  accessors: Accessor[];
  bufferViews: { byteOffset?: number; byteLength: number; byteStride?: number }[];
}

const ARRAYS = { 5121: Uint8Array, 5123: Uint16Array, 5125: Uint32Array, 5126: Float32Array };
const WIDTHS: Record<string, number> = { SCALAR: 1, VEC3: 3, VEC4: 4, MAT4: 16 };

export function readGlb(bytes: ArrayBuffer): Figure {
  const words = new DataView(bytes);
  if (words.getUint32(0, true) !== 0x46546c67) throw new Error('it is no .glb file');
  // The first chunk is the JSON, and the second the data. Each has 8 bytes before it.
  const jsonBytes = words.getUint32(12, true);
  const gltf = JSON.parse(new TextDecoder().decode(new Uint8Array(bytes, 20, jsonBytes))) as Gltf;
  const data = 28 + jsonBytes;

  /** The numbers of an accessor, from 0 to 1 if they are normalized. */
  const read = (index: number): Float32Array => {
    const { bufferView, byteOffset = 0, componentType, count, type, normalized } = gltf.accessors[index];
    const view = gltf.bufferViews[bufferView];
    const Numbers = ARRAYS[componentType as keyof typeof ARRAYS];
    const width = WIDTHS[type];
    const stride = view.byteStride ?? width * Numbers.BYTES_PER_ELEMENT;
    const most = normalized ? 2 ** (8 * Numbers.BYTES_PER_ELEMENT) - 1 : 1;
    const out = new Float32Array(count * width);
    for (let i = 0; i < count; i++) {
      out.set(new Numbers(bytes, data + (view.byteOffset ?? 0) + byteOffset + i * stride, width), i * width);
    }
    return most === 1 ? out : out.map((v) => v / most);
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
        /** Where a node is, with all its parents. */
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

/** The value of a curve at a time. The keys of a turn are quaternions, and neighbors have the shorter way between them. */
function blend(times: Float32Array, values: Float32Array, time: number, isTurn: boolean): number[] {
  const width = values.length / times.length;
  const valueAt = (key: number) => [...values.subarray(key * width, (key + 1) * width)];
  const next = times.findIndex((t) => t > time);
  if (next < 1) return valueAt(next === 0 ? 0 : times.length - 1); // before the first key, or after the last
  const share = (time - times[next - 1]) / (times[next] - times[next - 1]);
  const [from, to] = [valueAt(next - 1), valueAt(next)];
  const near = isTurn && from.reduce((sum, v, i) => sum + v * to[i], 0) < 0 ? -1 : 1;
  const mixed = from.map((v, i) => v * (1 - share) + near * to[i] * share);
  // Keys are close to each other, so this is as good as turning at an even speed.
  const length = isTurn ? Math.hypot(...mixed) : 1;
  return mixed.map((v) => v / length);
}

/** The matrix of a node on its own, column by column. */
function matrixOf({ translation = [0, 0, 0], rotation: [x, y, z, w] = [0, 0, 0, 1], scale = [1, 1, 1] }: Node): number[] {
  return [
    ...[1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w)].map((v) => v * scale[0]), 0,
    ...[2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w)].map((v) => v * scale[1]), 0,
    ...[2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y)].map((v) => v * scale[2]), 0,
    ...translation, 1,
  ];
}

const multiply = (a: ArrayLike<number>, b: ArrayLike<number>): number[] =>
  Array.from({ length: 16 }, (_, i) => [0, 1, 2, 3].reduce((sum, k) => sum + a[k * 4 + (i % 4)] * b[i - (i % 4) + k], 0));
