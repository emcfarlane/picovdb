// Reads and writes laze values (https://github.com/lazebuild/laze) as plain
// objects. The code in gen/ is made of these types.
//
// An arena holds one value: eight reserved bytes, then a record at byte 8.
// A list or string is its place, counted in bytes from the start of the
// arena, and its length. Numbers are little endian.

export interface Type<T> {
  readonly size: number;
  readonly align: number;
  read(from: Reader, at: number): T;
  write(to: Writer, at: number, value: T): void;
}

/** Where the record of an arena starts. */
export const ROOT = 8;

export class Reader {
  readonly bytes: Uint8Array<ArrayBuffer>;
  readonly view: DataView;
  /** Lists never share bytes, so together they fit in the arena. This stops a small file from standing for a huge value. */
  private left: number;

  constructor(bytes: Uint8Array<ArrayBuffer>) {
    this.bytes = bytes;
    this.view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    this.left = bytes.byteLength;
  }

  /** The place and length of the list at `at`, checked to be in the arena. */
  list(at: number, size: number, align: number): [number, number] {
    const start = this.view.getUint32(at, true);
    const count = this.view.getUint32(at + 4, true);
    if (count === 0) return [0, 0];
    this.left -= count * size;
    if (this.left < 0 || start < ROOT || start % align !== 0 || start + count * size > this.bytes.length) {
      throw new Error(`a list at byte ${at} is out of bounds`);
    }
    return [start, count];
  }
}

export class Writer {
  bytes = new Uint8Array(1024);
  view = new DataView(this.bytes.buffer);
  length = ROOT;

  alloc(size: number, align: number): number {
    const at = Math.ceil(this.length / align) * align;
    this.length = at + size;
    if (this.length > this.bytes.length) {
      const bytes = new Uint8Array(Math.max(this.length, this.bytes.length * 2));
      bytes.set(this.bytes);
      this.bytes = bytes;
      this.view = new DataView(bytes.buffer);
    }
    return at;
  }

  /** Room for a list, whose place goes to `at`. An empty one is at its alignment. */
  list(at: number, count: number, size: number, align: number): number {
    const start = count === 0 ? align : this.alloc(count * size, align);
    this.view.setUint32(at, start, true);
    this.view.setUint32(at + 4, count, true);
    return start;
  }
}

/** The value of an arena. Its byte and word arrays are views of the arena. */
export function read<T>(type: Type<T>, bytes: Uint8Array<ArrayBuffer>): T {
  if (bytes.length < ROOT + type.size) throw new Error('unexpected end of data');
  return type.read(new Reader(bytes), ROOT);
}

/** An arena with one value. */
export function write<T>(type: Type<T>, value: T): Uint8Array<ArrayBuffer> {
  const to = new Writer();
  type.write(to, to.alloc(type.size, type.align), value);
  return to.bytes.subarray(0, to.length);
}

export function record<T extends object>(size: number, align: number, fields: () => { [K in keyof T]: [number, Type<T[K]>] }): Type<T> {
  // Types may name ones that come later in their module, so they are read on first use.
  let entries: [keyof T, [number, Type<T[keyof T]>]][] | undefined;
  const all = () => (entries ??= Object.entries(fields()) as [keyof T, [number, Type<T[keyof T]>]][]);
  return {
    size,
    align,
    read(from, at) {
      const value = {} as T;
      for (const [name, [offset, type]] of all()) value[name] = type.read(from, at + offset);
      return value;
    },
    write(to, at, value) {
      for (const [name, [offset, type]] of all()) type.write(to, at + offset, value[name]);
    },
  };
}

/** An enum of at most 256 cases, as the name of the case. */
export function enumOf<const T extends readonly string[]>(cases: T): Type<T[number]> & { readonly cases: T } {
  return {
    size: 1,
    align: 1,
    cases,
    read(from, at) {
      const value = cases[from.view.getUint8(at)];
      if (value === undefined) throw new Error(`unknown value ${from.view.getUint8(at)}, expected one of ${cases.join(', ')}`);
      return value;
    },
    write: (to, at, value) => to.view.setUint8(at, cases.indexOf(value)),
  };
}

export function list<T>(of: Type<T>): Type<T[]> {
  return {
    size: 8,
    align: 4,
    read(from, at) {
      const [start, count] = from.list(at, of.size, of.align);
      return Array.from({ length: count }, (_, i) => of.read(from, start + i * of.size));
    },
    write(to, at, value) {
      const start = to.list(at, value.length, of.size, of.align);
      value.forEach((item, i) => of.write(to, start + i * of.size, item));
    },
  };
}

export function fixed<T>(of: Type<T>, count: number): Type<T[]> {
  return {
    size: of.size * count,
    align: of.align,
    read: (from, at) => Array.from({ length: count }, (_, i) => of.read(from, at + i * of.size)),
    write(to, at, value) {
      if (value.length !== count) throw new Error(`expected ${count} items, got ${value.length}`);
      value.forEach((item, i) => of.write(to, at + i * of.size, item));
    },
  };
}

export const bytes: Type<Uint8Array> = {
  size: 8,
  align: 4,
  read(from, at) {
    const [start, count] = from.list(at, 1, 1);
    return from.bytes.subarray(start, start + count);
  },
  write(to, at, value) {
    const start = to.list(at, value.length, 1, 1);
    to.bytes.set(value, start);
  },
};

export const words: Type<Uint32Array> = {
  size: 8,
  align: 4,
  read(from, at) {
    const [start, count] = from.list(at, 4, 4);
    const offset = from.bytes.byteOffset + start;
    if (offset % 4 === 0) return new Uint32Array(from.bytes.buffer, offset, count);
    return new Uint32Array(from.bytes.slice(start, start + count * 4).buffer);
  },
  write(to, at, value) {
    const start = to.list(at, value.length, 4, 4);
    new Uint32Array(to.bytes.buffer, start, value.length).set(value);
  },
};

export const string: Type<string> = {
  size: 8,
  align: 4,
  read: (from, at) => new TextDecoder().decode(bytes.read(from, at)),
  write: (to, at, value) => bytes.write(to, at, new TextEncoder().encode(value)),
};

export const u8: Type<number> = { size: 1, align: 1, read: (from, at) => from.view.getUint8(at), write: (to, at, value) => to.view.setUint8(at, value) };
export const u32: Type<number> = { size: 4, align: 4, read: (from, at) => from.view.getUint32(at, true), write: (to, at, value) => to.view.setUint32(at, value, true) };
export const s32: Type<number> = { size: 4, align: 4, read: (from, at) => from.view.getInt32(at, true), write: (to, at, value) => to.view.setInt32(at, value, true) };
export const f32: Type<number> = { size: 4, align: 4, read: (from, at) => from.view.getFloat32(at, true), write: (to, at, value) => to.view.setFloat32(at, value, true) };
export const u64: Type<bigint> = { size: 8, align: 8, read: (from, at) => from.view.getBigUint64(at, true), write: (to, at, value) => to.view.setBigUint64(at, value, true) };
