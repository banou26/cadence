import { describe, expect, it } from 'vite-plus/test'

import type { Bytes } from '../../src/play/mkv.ts'

import { annexB, feedOfMkv } from '../../src/play/mkv.ts'

// The parts of the viewer's file the reference episode never has (check-play1): a block in a BlockGroup (its key flag
// from the ReferenceBlock), a block time before its cluster's, an H.264 track, and an HEVC CRA unit. A small Matroska
// file is written here element by element.

const size = (n: number) => [0x10, (n >> 16) & 0xff, (n >> 8) & 0xff, n & 0xff] // a 4 byte EBML size, its marker 0x10
const el = (id: number[], body: number[]) => [...id, ...size(body.length), ...body]
const uint = (id: number[], v: number) => el(id, [(v >> 8) & 0xff, v & 0xff])
// a block's header: track 1, the time relative to its cluster (16 bits, signed), the flags
const block = (rel: number, flags: number, data: number[]) => [0x81, (rel >> 8) & 0xff, rel & 0xff, flags, ...data]

const AVCC = [1, 0x64, 0x00, 0x28, 0xff, 0xe1, 0, 0]
const file = (width = 1920, height = 1080, display: number[] = []) => {
  const track = el([0xae], [...uint([0xd7], 1), ...uint([0x83], 1), ...el([0x86], [...new TextEncoder().encode('V_MPEG4/ISO/AVC')]),
    ...el([0x63, 0xa2], AVCC), ...el([0xe0], [...uint([0xb0], width), ...uint([0xba], height), ...display])])
  const cluster = el([0x1f, 0x43, 0xb6, 0x75], [
    ...uint([0xe7], 1001),
    ...el([0xa3], block(0, 0x80, [1, 2, 3])),
    ...el([0xa0], el([0xa1], block(-42, 0, [4, 5]))),
    ...el([0xa0], [...el([0xa1], block(42, 0, [6])), ...el([0xfb], [0xd6])]),
  ])
  const segment = el([0x18, 0x53, 0x80, 0x67], [...el([0x15, 0x49, 0xa9, 0x66], el([0x2a, 0xd7, 0xb1], [0x0f, 0x42, 0x40])), ...el([0x16, 0x54, 0xae, 0x6b], track), ...cluster])
  return Uint8Array.from([...el([0x1a, 0x45, 0xdf, 0xa3], [0x42, 0x86, 0x81, 0x01]), ...segment])
}
const bytesOf = (b: Uint8Array): Bytes => ({ size: b.length, read: async (o, n) => b.slice(o, o + n) })

describe('a Matroska file of the parts the reference episode lacks', () => {
  it('preserves Matroska display aspect through an index passed to another reader', async () => {
    const bytes = bytesOf(file(720, 480, [...uint([0x54, 0xb0], 4), ...uint([0x54, 0xba], 3)]))
    const feed = await feedOfMkv(bytes, [24000, 1001], 'prefer-hardware')
    expect(feed.index).toMatchObject({ width: 720, height: 480, aspect: 4 / 3 })
    const again = await feedOfMkv(bytes, [24000, 1001], 'prefer-software', undefined, feed.index)
    expect(again.config).toMatchObject({ codedWidth: 720, codedHeight: 480, displayAspectWidth: 720, displayAspectHeight: 540 })
  })

  it('reads an H.264 track: a SimpleBlock, a BlockGroup without and with a ReferenceBlock, a time before the cluster\'s', async () => {
    const feed = await feedOfMkv(bytesOf(file()), [24000, 1001], 'prefer-hardware')
    expect(feed.config.codec).toBe('avc1.640028')
    expect(feed.index.blocks.map((b) => b.time)).toEqual([1001, 959, 1043])
    // 1001 ms is frame 24 at 24000/1001; 959 rounds to 23, 1043 to 25
    expect(feed.units).toEqual([{ n: 24, key: true }, { n: 23, key: true }, { n: 25, key: false }])
    expect([...new Uint8Array(await feed.data(1) as Uint8Array)]).toEqual([4, 5])
  })

  it('puts the parameter sets before a packet that holds a CRA unit (type 21), not before a trailing one (type 1)', () => {
    const extra = Uint8Array.from([0, 0, 0, 1, 0x40, 1])
    const unit = (type: number) => [0, 0, 0, 3, type << 1, 1, 0xaa]
    expect([...annexB(Uint8Array.from(unit(21)), extra, 4)]).toEqual([0, 0, 0, 1, 0x40, 1, 0, 0, 0, 1, 42, 1, 0xaa])
    expect([...annexB(Uint8Array.from(unit(1)), extra, 4)]).toEqual([0, 0, 0, 1, 2, 1, 0xaa])
  })
})

describe('the reads ahead', () => {
  it('give each read its own bytes when reads overlap in time', async () => {
    const { cached } = await import('../../src/play/mkv.ts')
    const data = Uint8Array.from({ length: 4096 }, (_, i) => i & 0xff)
    // a read of a far block answers late, one of a near block at once
    const slow: Bytes = { size: data.length, read: async (o, n) => { await new Promise((r) => setTimeout(r, o >= 2048 ? 20 : 0)); return data.slice(o, o + n) } }
    const read = cached(slow, 1024)
    const [a, b] = await Promise.all([read(3000, 4), read(10, 4)])
    expect([...a!]).toEqual([3000, 3001, 3002, 3003].map((x) => x & 0xff))
    expect([...b!]).toEqual([10, 11, 12, 13])
    expect([...await read(3001, 2)]).toEqual([3001 & 0xff, 3002 & 0xff])
  })
})
