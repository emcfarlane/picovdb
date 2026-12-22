// The .pvdb reader, and fetching files.
import { expect, test } from 'bun:test';
import { PICOVDB_FILE_HEADER_SIZE, PICOVDB_GRID_SIZE, PICOVDB_LEAF_SIZE, PICOVDB_LOWER_SIZE, PICOVDB_MAGIC, PICOVDB_ROOT_SIZE, PICOVDB_UPPER_SIZE, PICOVDB_VERSION, PicoVDBFile, fetchPicoVDB } from './picovdb.ts';

/** A file with one grid and one node per level. Each node's base index is its level. */
function tinyFile(version = PICOVDB_VERSION): ArrayBuffer {
  const roots = PICOVDB_FILE_HEADER_SIZE + PICOVDB_GRID_SIZE;
  const upper = roots + 2 * PICOVDB_ROOT_SIZE;
  const lower = upper + PICOVDB_UPPER_SIZE;
  const leaf = lower + PICOVDB_LOWER_SIZE;
  const buffer = new ArrayBuffer(leaf + PICOVDB_LEAF_SIZE + 16);
  const words = new Uint32Array(buffer);
  words.set([PICOVDB_MAGIC[0], PICOVDB_MAGIC[1], version, 1, 1, 1, 1, 1]);
  words[roots / 4] = 7;
  [upper, lower, leaf].forEach((offset, level) => {
    words[offset / 4] = level;
    words[offset / 4 + 2] = 10 + level;
    words.set([1, 2, 3], offset / 4 + 4 + 3); // second element
  });
  return buffer;
}

test('nodes and roots read back', () => {
  const file = new PicoVDBFile(tinyFile());
  expect(file.getRoot(0).key).toEqual([7, 0]);
  [file.getUpper(0), file.getLower(0), file.getLeaf(0)].forEach((node, level) => {
    expect([node.baseInsideIndex, node.baseActiveIndex, node.elements.length]).toEqual([level, 10 + level, [1024, 128, 16][level]]);
    expect(node.elements[1]).toEqual({ stateMask: 1, valueMask: 2, packedLocalIndex: 3 });
  });
  expect(() => file.getLeaf(1)).toThrow('Leaf index 1 out of bounds');
});

test('broken files are rejected', () => {
  const buffer = tinyFile();
  expect(() => new PicoVDBFile(buffer.slice(0, 16))).toThrow('Truncated');
  expect(() => new PicoVDBFile(buffer.slice(0, buffer.byteLength - 1))).toThrow('Truncated');
  expect(() => new PicoVDBFile(new ArrayBuffer(64))).toThrow('magic');
  expect(() => new PicoVDBFile(tinyFile(PICOVDB_VERSION + 1))).toThrow('version');
});

test('fetch inflates gzip by content and keeps the caller\'s headers', async () => {
  const plain = new Uint8Array(tinyFile());
  const seen: (string | null)[] = [];
  using server = Bun.serve({
    port: 0,
    fetch(req) {
      seen.push(req.headers.get('X-Test'), req.headers.get('Accept'));
      const { pathname } = new URL(req.url);
      if (pathname === '/missing') return new Response('no', { status: 404 });
      // Neither file is named or typed as what it is.
      if (pathname === '/zipped') return new Response(Bun.gzipSync(plain));
      if (pathname === '/encoded.gz') return new Response(Bun.gzipSync(plain), { headers: { 'Content-Encoding': 'gzip' } });
      return new Response(plain);
    },
  });
  const url = (path: string) => new URL(path, server.url).href;
  for (const path of ['/zipped?v=1', '/plain.gz', '/encoded.gz']) {
    const file = await fetchPicoVDB(url(path), { headers: new Headers({ 'X-Test': 'yes' }) });
    expect(file.getSize()).toBe(plain.byteLength);
  }
  expect(seen).toEqual(Array(3).fill(['yes', 'application/octet-stream']).flat());
  await expect(fetchPicoVDB(url('/missing'))).rejects.toThrow('404');
});
