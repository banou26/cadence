import { describe, expect, it } from 'vite-plus/test'

import type { Bytes } from '../../src/play/mkv.ts'

import { ANALYSIS, keyOf } from '../../src/analyse/store.ts'

// The store's key (check-ahead1): a record is handed on only for the same file, the same decode of it and the same
// version of the analysis; any one of them other is another key. A file of 3 MiB made here, and one byte of it changed.

const MIB = 1 << 20
const fileOf = (change?: number): Bytes => {
  const b = new Uint8Array(3 * MIB).map((_, i) => (i * 7) % 251)
  if (change !== undefined) b[change] = (b[change]! + 1) % 256
  return { size: b.length, read: async (o, n) => b.slice(o, o + n) }
}

describe('the store\'s key', () => {
  it('the same file, decode and analysis: the same key; another of any one: another key', async () => {
    const key = await keyOf(fileOf(), 34092, 'hev1', true)
    expect(key).toBe(await keyOf(fileOf(), 34092, 'hev1', true))
    expect(key.endsWith(`:${ANALYSIS}`)).toBe(true)
    const others = [
      await keyOf(fileOf(), 34092, 'avc1.640028', true),
      await keyOf(fileOf(), 34092, 'hev1', false),
      await keyOf(fileOf(), 34092, 'hev1', true, 'older'),
      await keyOf(fileOf(), 34092, 'hev1', true, ANALYSIS, 'one measured reference'),
      await keyOf(fileOf(), 34092, 'hev1', true, ANALYSIS, 'a revised measured reference'),
      await keyOf(fileOf(), 34091, 'hev1', true),
      await keyOf(fileOf(10), 34092, 'hev1', true),
      await keyOf(fileOf(3 * MIB - 10), 34092, 'hev1', true),
    ]
    for (const other of others) expect(other).not.toBe(key)
    expect(new Set(others).size).toBe(others.length)
  })
})
