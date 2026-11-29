import { describe, expect, it } from 'vite-plus/test'

import { place } from '../../src/play/sound.ts'

describe('a decoded output\'s place', () => {
  it('ends where its packet ends: the front a decoder drops is the front of the packet', () => {
    // the stream's start: Chrome drops the pre-skip (312) and stamps the output 0, inside the first packet's span
    expect(place([{ ts: -6500, end: 648 }, { ts: 13500, end: 1608 }], 0, 648)).toBe(0)
    // a new decoder mid stream: the same 312 dropped, the packet's own stamp kept
    const fed = [{ ts: 1_000_000, end: 48960 }, { ts: 1_020_000, end: 49920 }]
    expect(place(fed, 1_000_000, 648)).toBe(48312)
    expect(place(fed, 1_020_000, 960)).toBe(48960)
    expect(fed).toEqual([])
  })

  it('lets go of packets that gave nothing (a pre-skip longer than a packet)', () => {
    const fed = [{ ts: 0, end: 120 }, { ts: 2500, end: 240 }, { ts: 5000, end: 360 }, { ts: 7500, end: 480 }]
    expect(place(fed, 5000, 48)).toBe(312)
    expect(fed).toEqual([{ ts: 7500, end: 480 }])
  })
})
