// PicoVDB file format

// "PicoVDB0" in hex little endian
export const PICOVDB_MAGIC = [0x6f636950, 0x30424456];

/** The format version this reader understands. */
export const PICOVDB_VERSION = 0;

// Grid type constants
export const GRID_TYPE_SDF_FLOAT = 1;
export const GRID_TYPE_SDF_UINT8 = 2;
export const GRID_TYPE_FOG_FLOAT = 3;

export const PICOVDB_FILE_HEADER_SIZE = 32;
export const PICOVDB_GRID_SIZE = 64;
export const PICOVDB_ROOT_SIZE = 8;
export const PICOVDB_NODE_MASK_SIZE = 12;
export const PICOVDB_UPPER_SIZE = 12304;
export const PICOVDB_LOWER_SIZE = 1552;
export const PICOVDB_LEAF_SIZE = 208;
export const PICOVDB_DATA_SIZE = 16;

export interface PicoVDBFileHeader {
  magic: [number, number];
  version: number;
  gridCount: number;
  upperCount: number;
  lowerCount: number;
  leafCount: number;
  dataCount: number;
}

export interface PicoVDBGrid {
  gridIndex: number;
  upperStart: number;
  lowerStart: number;
  leafStart: number;
  dataStart: number;
  dataElemCount: number;
  gridType: number;
  indexBoundsMin: Int32Array, // 3 elements (min)
  indexBoundsMax: Int32Array, // 3 elements (max)
}

export interface PicoVDBRoot {
  key: [number, number]; // 64-bit coordinate key (8 bytes)
}

// Node element encoding (upper/lower levels):
//   state=0,value=0 -> outside implicit    state=0,value=1 -> stored value
//   state=1,value=0 -> inside implicit     state=1,value=1 -> child reference
// Leaf-level encoding:
//   state=0,value=0 -> outside implicit    state=0,value=1 -> narrow-band (non-surface)
//   state=1,value=0 -> inside implicit     state=1,value=1 -> surface/cross-over voxel
export interface PicoVDBNodeElement {
  stateMask: number;
  valueMask: number;
  packedLocalIndex: number; // (localState_u16 << 16) | localValue_u16
}

/** An upper, lower, or leaf node. The levels differ only in their element count. */
export interface PicoVDBNode {
  baseInsideIndex: number;
  baseActiveIndex: number;
  elements: PicoVDBNodeElement[]; // 1024 for an upper, 128 for a lower, 16 for a leaf
}

export class PicoVDBFile {
  private buffer: ArrayBuffer;
  private view: DataView;

  // Header
  header: PicoVDBFileHeader;

  // Slices (as Uint8Arrays for WebGPU - explicitly typed for ArrayBuffer, not SharedArrayBuffer)
  gridsBuffer: Uint8Array<ArrayBuffer>;
  rootsBuffer: Uint8Array<ArrayBuffer>;
  uppersBuffer: Uint8Array<ArrayBuffer>;
  lowersBuffer: Uint8Array<ArrayBuffer>;
  leavesBuffer: Uint8Array<ArrayBuffer>;
  dataBuffer: Uint8Array<ArrayBuffer>;

  /** Throws when the buffer is not a complete picovdb file of a version this reader understands. */
  constructor(buffer: ArrayBuffer) {
    if (buffer.byteLength < PICOVDB_FILE_HEADER_SIZE) {
      throw new Error(`Truncated PicoVDB file: ${buffer.byteLength} bytes is less than the header`);
    }
    this.buffer = buffer;
    this.view = new DataView(buffer);
    const [magic0, magic1, version, gridCount, upperCount, lowerCount, leafCount, dataCount] = Array.from({ length: 8 }, (_, i) => this.view.getUint32(i * 4, true));
    this.header = { magic: [magic0, magic1], version, gridCount, upperCount, lowerCount, leafCount, dataCount };

    // Validate magic
    if (this.header.magic[0] !== PICOVDB_MAGIC[0] || this.header.magic[1] !== PICOVDB_MAGIC[1]) {
      throw new Error(`Invalid PicoVDB magic: [0x${this.header.magic[0].toString(16)}, 0x${this.header.magic[1].toString(16)}]`);
    }

    if (version !== PICOVDB_VERSION) {
      throw new Error(`Unsupported PicoVDB version ${version}, expected ${PICOVDB_VERSION}`);
    }

    // Slice the sections for WebGPU.
    let offset = PICOVDB_FILE_HEADER_SIZE;
    const section = (count: number, size: number): Uint8Array<ArrayBuffer> => {
      const end = offset + count * size;
      if (end > buffer.byteLength) {
        throw new Error(`Truncated PicoVDB file: ${buffer.byteLength} bytes, the header describes at least ${end}`);
      }
      const bytes = new Uint8Array(buffer, offset, count * size);
      offset = end;
      return bytes;
    };
    this.gridsBuffer = section(gridCount, PICOVDB_GRID_SIZE);
    this.rootsBuffer = section(this.getRootCountPadded(), PICOVDB_ROOT_SIZE);
    this.uppersBuffer = section(upperCount, PICOVDB_UPPER_SIZE);
    this.lowersBuffer = section(lowerCount, PICOVDB_LOWER_SIZE);
    this.leavesBuffer = section(leafCount, PICOVDB_LEAF_SIZE);
    this.dataBuffer = section(dataCount, PICOVDB_DATA_SIZE);
  }

  getSize(): number {
    return this.buffer.byteLength;
  }

  getGrid(index: number): PicoVDBGrid {
    if (index >= this.header.gridCount) {
      throw new Error(`Grid index ${index} out of bounds (max: ${this.header.gridCount - 1})`);
    }

    const offset = this.gridsBuffer.byteOffset + index * PICOVDB_GRID_SIZE;
    return {
      gridIndex: this.view.getUint32(offset + 0, true),
      upperStart: this.view.getUint32(offset + 4, true),
      lowerStart: this.view.getUint32(offset + 8, true),
      leafStart: this.view.getUint32(offset + 12, true),
      dataStart: this.view.getUint32(offset + 16, true),
      dataElemCount: this.view.getUint32(offset + 20, true),
      gridType: this.view.getUint32(offset + 24, true),
      indexBoundsMin: new Int32Array(this.buffer, offset + 32, 3),
      indexBoundsMax: new Int32Array(this.buffer, offset + 48, 3),
    };
  }

  /** Node and value ranges of one grid. Node indices inside a grid's nodes are relative to these starts. */
  getGridRange(index: number): { upperStart: number; upperCount: number; lowerStart: number; lowerCount: number; leafStart: number; leafCount: number; dataStart: number; dataElemCount: number } {
    const grid = this.getGrid(index);
    const next = index + 1 < this.header.gridCount ? this.getGrid(index + 1) : null;
    return {
      upperStart: grid.upperStart,
      upperCount: (next ? next.upperStart : this.header.upperCount) - grid.upperStart,
      lowerStart: grid.lowerStart,
      lowerCount: (next ? next.lowerStart : this.header.lowerCount) - grid.lowerStart,
      leafStart: grid.leafStart,
      leafCount: (next ? next.leafStart : this.header.leafCount) - grid.leafStart,
      dataStart: grid.dataStart,
      dataElemCount: grid.dataElemCount,
    };
  }

  getRootCountPadded(): number {
    return Math.ceil(this.header.upperCount / 2) * 2; // 16 byte alignment
  }

  getRoot(index: number): PicoVDBRoot {
    if (index >= this.header.upperCount) {
      throw new Error(`Root index ${index} out of bounds (max: ${this.header.upperCount - 1})`);
    }
    const offset = this.rootsBuffer.byteOffset + index * PICOVDB_ROOT_SIZE;
    return { key: [this.view.getUint32(offset, true), this.view.getUint32(offset + 4, true)] };
  }

  getUpper(index: number): PicoVDBNode {
    return this.getNode('Upper', this.uppersBuffer, PICOVDB_UPPER_SIZE, index);
  }

  getLower(index: number): PicoVDBNode {
    return this.getNode('Lower', this.lowersBuffer, PICOVDB_LOWER_SIZE, index);
  }

  getLeaf(index: number): PicoVDBNode {
    return this.getNode('Leaf', this.leavesBuffer, PICOVDB_LEAF_SIZE, index);
  }

  private getNode(level: string, section: Uint8Array, size: number, index: number): PicoVDBNode {
    const count = section.byteLength / size;
    if (index >= count) throw new Error(`${level} index ${index} out of bounds (max: ${count - 1})`);
    const start = section.byteOffset + index * size;
    const elements: PicoVDBNodeElement[] = [];
    // The node header is two u64 indices whose high words are zero.
    for (let offset = start + 16; offset < start + size; offset += PICOVDB_NODE_MASK_SIZE) {
      elements.push({
        stateMask: this.view.getUint32(offset, true),
        valueMask: this.view.getUint32(offset + 4, true),
        packedLocalIndex: this.view.getUint32(offset + 8, true),
      });
    }
    return { baseInsideIndex: this.view.getUint32(start, true), baseActiveIndex: this.view.getUint32(start + 8, true), elements };
  }

  getVoxelCount(): number {
    let count = 0
    for (let i = 0; i < this.header.gridCount; i++) {
      count += this.getGrid(i).dataElemCount - 2 // Minus background values
    }
    return count
  }
}

/** Fetches a .pvdb file. A gzipped file is recognised by its content, whatever its name or headers. */
export async function fetchPicoVDB(url: string, options: RequestInit = {}): Promise<PicoVDBFile> {
  const headers = new Headers(options.headers);
  if (!headers.has('Accept')) headers.set('Accept', 'application/octet-stream');
  const response = await fetch(url, { ...options, headers });
  if (!response.ok) {
    throw new Error(`Failed to load PicoVDB: ${response.status} ${response.statusText}`);
  }
  const buffer = await response.arrayBuffer();
  const [b0, b1] = new Uint8Array(buffer, 0, Math.min(2, buffer.byteLength));
  if (b0 !== 0x1f || b1 !== 0x8b) return new PicoVDBFile(buffer);
  const inflated = new Response(buffer).body!.pipeThrough(new DecompressionStream('gzip'));
  return new PicoVDBFile(await new Response(inflated).arrayBuffer());
}
