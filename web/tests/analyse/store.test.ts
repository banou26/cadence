import { describe, expect, it } from 'vite-plus/test'

import type { Bytes } from '../../src/play/mkv.ts'

import { nativeRecord } from '../../src/analyse/measured.ts'
import { ANALYSIS, keyOf, restoreLocal } from '../../src/analyse/store.ts'
import { parse, stringify, withShot } from '../../src/record/index.ts'
import { recordText } from '../cases.ts'

// The store's key (check-ahead1): a record is handed on only for the same file, the same decode of it and the same
// version of the analysis; any one of them other is another key. A file of 3 MiB made here, and one byte of it changed.

const MIB = 1 << 20

it('checks a local cache entry again, including its decoder and every held output', () => {
  const reference = parse(recordText('ys-readings'))
  const empty = nativeRecord({
    codec: 'V_MPEG4/ISO/AVC', priv: Uint8Array.of(1, 100, 0, 40), scale: 1_000_000, width: 1920, height: 1080, audio: [],
    blocks: Array.from({ length: reference.media.frames }, (_, n) => ({ key: !n, offset: n, size: 1, time: Math.round(n * 1001 / 24) })),
  }, '')!
  const s = reference.shots.find((x) => x.moved?.held?.length)!
  const saved = withShot(empty, s)
  expect(restoreLocal(empty, saved)).toEqual(saved)
  expect(restoreLocal(empty, { ...saved, decode: { ...saved.decode!, hardware: true } })).toBeUndefined()
  expect(restoreLocal(empty, { ...saved, made: { ...saved.made, commit: 'older' } })).toBeUndefined()
  expect(restoreLocal(empty, { ...saved, media: { ...saved.media, frames: saved.media.frames + 1 } })).toBeUndefined()
  expect(restoreLocal(empty, { ...saved, policy: { ...saved.policy!, edge_deep: 7 } })).toBeUndefined()
  const missing = parse(stringify(saved))
  missing.shots[0]!.moved!.held!.pop()
  expect(restoreLocal(empty, missing)).toBeUndefined()
})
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
