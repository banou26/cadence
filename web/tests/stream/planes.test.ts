import type { Feed } from '../../src/source/decode.ts'

import { expect, it, vi } from 'vite-plus/test'
import { planeWindow } from '../../src/stream/planes.ts'

const feed: Feed = {
  config: { codec: 'avc1.640028' },
  units: Array.from({ length: 8 }, (_, n) => ({ n, key: n === 0 })),
  data: async () => { throw new Error('unexpected packet read') },
}

it('keeps a private bounded copy of the scan for the other reads of that shot', async () => {
  const frames = planeWindow(4, 12)
  const data = new Uint8Array(4)
  for (const n of [10, 11, 12, 13]) frames.put(n, data.fill(n))
  data.fill(0)
  expect(frames.source(feed, 8, 10, 12)).toBe(feed)
  expect(frames.source(feed, 8, 12, 14)).toBe(feed)
  const source = frames.source(feed, 8, 11, 13)
  const gate = vi.fn(async () => {})
  const reader = source.planes!(source, { gate })
  expect(reader.keyBefore(4)).toBe(0)
  const received: number[][] = []
  const take = async (n: number, b: Uint8Array) => { received.push([n, ...b]) }
  expect((await reader.range(3, 5, take)).verdict).toBe('frames')
  await reader.range(3, 3, take)
  expect(received).toEqual([3, 4, 5, 3].map((n) => [n, ...Array(4).fill(n + 8)]))
  expect(gate).toHaveBeenCalledTimes(4)
  frames.put(14, data)
  await expect(reader.range(3, 3, take)).rejects.toThrow(/expired/)
  reader.close()
  await expect(reader.range(4, 4, take)).rejects.toMatchObject({ name: 'AbortError' })
})

it('refuses a hole, a wrong-sized plane or a read that escapes the measured shot', async () => {
  const frames = planeWindow(8, 24)
  expect(() => frames.put(0, new Uint8Array(4))).toThrow()
  for (const n of [0, 2]) frames.put(n, new Uint8Array(8))
  expect(frames.source(feed, 0, 0, 2)).toBe(feed)
  const source = frames.source(feed, 0, 2, 2)
  const reader = source.planes!(source, {})
  await expect(reader.range(0, 0, async () => {})).rejects.toThrow()
  reader.close()
  const blocked = source.planes!(source, { gate: () => new Promise<void>(() => {}) })
  const wait = blocked.range(2, 2, async () => {})
  blocked.close()
  await expect(wait).rejects.toMatchObject({ name: 'AbortError' })
})
