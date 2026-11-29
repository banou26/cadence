import { describe, expect, it } from 'vite-plus/test'

import type { Bytes } from '../../src/play/mkv.ts'

import { feedOfMkv } from '../../src/play/mkv.ts'
import { videoIndex } from '../../src/play/player.ts'

// The analyst's feed from the player's index (check-ahead1): the file is walked once, by the player; the analyst's
// feed made from that index reads nothing of the file until a frame is asked for, and is the feed its own walk makes.
// A small Matroska file, written element by element (one H.264 track, three blocks in one cluster).

const size = (n: number) => [0x10, (n >> 16) & 0xff, (n >> 8) & 0xff, n & 0xff]
const el = (id: number[], body: number[]) => [...id, ...size(body.length), ...body]
const uint = (id: number[], v: number) => el(id, [(v >> 8) & 0xff, v & 0xff])
const block = (rel: number, flags: number, data: number[]) => [0x81, (rel >> 8) & 0xff, rel & 0xff, flags, ...data]
const file = () => {
  const track = el([0xae], [...uint([0xd7], 1), ...uint([0x83], 1), ...el([0x86], [...new TextEncoder().encode('V_MPEG4/ISO/AVC')]),
    ...el([0x63, 0xa2], [1, 0x64, 0x00, 0x28, 0xff, 0xe1, 0, 0]), ...el([0xe0], [...uint([0xb0], 1920), ...uint([0xba], 1080)])])
  const cluster = el([0x1f, 0x43, 0xb6, 0x75], [...uint([0xe7], 1001), ...el([0xa3], block(0, 0x80, [1, 2, 3])), ...el([0xa3], block(42, 0, [4, 5])), ...el([0xa3], block(84, 0, [6]))])
  const segment = el([0x18, 0x53, 0x80, 0x67], [...el([0x15, 0x49, 0xa9, 0x66], el([0x2a, 0xd7, 0xb1], [0x0f, 0x42, 0x40])), ...el([0x16, 0x54, 0xae, 0x6b], track), ...cluster])
  return Uint8Array.from([...el([0x1a, 0x45, 0xdf, 0xa3], [0x42, 0x86, 0x81, 0x01]), ...segment])
}
const counted = (b: Uint8Array) => {
  const c = { bytes: 0 }
  const bytes: Bytes = { size: b.length, read: async (o, n) => { c.bytes += n; return b.slice(o, o + n) } }
  return { bytes, c }
}

describe('the analyst\'s feed from the player\'s index', () => {
  it('reads nothing of the file to be made, and is the feed of its own walk', async () => {
    const own = counted(file())
    const walked = await feedOfMkv(own.bytes, [24000, 1001], 'prefer-hardware')
    expect(own.c.bytes).toBeGreaterThan(0)
    const given = counted(file())
    const feed = await feedOfMkv(given.bytes, [24000, 1001], 'prefer-hardware', undefined, videoIndex(walked.index))
    expect(given.c.bytes).toBe(0)
    expect(feed.units).toEqual(walked.units)
    expect(feed.config).toEqual(walked.config)
    expect([...await feed.data(1) as Uint8Array]).toEqual([...await walked.data(1) as Uint8Array])
  })
})
