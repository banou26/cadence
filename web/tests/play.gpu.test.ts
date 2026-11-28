import { afterAll, beforeAll, describe, expect, it } from 'vite-plus/test'

import type { Page } from 'playwright'

import { existsSync } from 'node:fs'

import { dueOf, timelineOf } from '../src/play/queue.ts'
import { parse } from '../src/record/index.ts'
import { recordText } from './cases.ts'
import { call, openHarness, writeResult } from './rig.ts'

// The player (src/play) in the rig: the reference episode's own Matroska file ($CADENCE_GOLDEN/ep.mkv, a link to it)
// demuxed, read and drawn in a worker from its record, on both adapters: real time with the page's main thread taken
// 200 ms of every second, and seeks that land on the right picture (judged against ffmpeg's decode, the thumbs of
// clips/ep-all). The canvas is drawn on the default adapter only (on the low-power one it loses the device in this
// rig, spec 5.5).

const GOLDEN = process.env.CADENCE_GOLDEN ?? ''
const POWERS = ['default', 'low-power'] as const
const t = timelineOf(parse(recordText('ep')))
const at = (shot: number, k = 0) => dueOf(t, t.shots[shot]!.first + k)

let page: Page
let close: () => Promise<void>

beforeAll(async () => {
  for (const file of ['ep.mkv', 'clips/ep-all-thumbs.json']) {
    if (!existsSync(`${GOLDEN}/${file}`)) throw new Error(`${file} is missing from $CADENCE_GOLDEN: ep.mkv is a link to the reference episode's file, clips/ is tools/clip.py's`)
  }
  ({ page, close } = await openHarness())
})
afterAll(async () => close?.())

describe.for(POWERS)('the player on %s', (power) => {
  it('plays shots 43 to 46 (two of them moved) in real time from the file, the main thread taken 200 ms of every second', async () => {
    const r = await call(page, 'playRun', [{ power, canvas: power === 'default', from: at(43), seconds: 13, block: { every: 1000, ms: 200 } }], 300_000)
    writeResult(`play-block-${power}.json`, r)
    expect(r.final.errors).toEqual([])
    expect(r.final.uncaptured).toEqual([])
    expect(r.blocks).toBeGreaterThanOrEqual(12)
    expect(r.final.totals.late).toBe(0)
    expect(r.final.totals.dropped).toBe(0)
    // the worker's refreshes go on through the page's long tasks: none held 180 ms (the rig's compositor under load
    // gives gaps of 50 to 141 ms with and without the long tasks, 15 to 24 in 13 s on a busy 5090: not tested)
    expect(r.final.refresh.held).toBe(0)
  })

  it('lands each seek on the picture its time names, the source\'s frame proven right', async () => {
    const seeks = [at(10, 3) + 5, at(44, 40) + 3, at(200, 7) + 9, at(300) + 1, at(540, 11) + 4]
    const r = await call(page, 'playRun', [{ power, canvas: power === 'default', seeks, after: 800 }], 300_000)
    writeResult(`play-seeks-${power}.json`, r)
    expect(r.final.errors).toEqual([])
    const results = r.seeks as { to: number, first: number, picture: { k0: number, k1: number, frame?: number }, judged?: { kind: string } }[]
    for (const s of results) {
      const k = Math.floor((s.to * 60000) / 1001000)
      expect(s.picture.k0).toBeLessThanOrEqual(k)
      expect(s.picture.k1).toBeGreaterThan(k)
      if (s.picture.frame !== undefined) expect(['right', 'held']).toContain(s.judged?.kind)
      expect(s.first).toBeLessThan(2000)
    }
    expect(results.filter((s) => s.judged).length).toBeGreaterThanOrEqual(4)
    expect(r.final.totals.late).toBe(0)
  })
})

describe('the control', () => {
  it('the same player on the page\'s own thread holds a picture 200 ms at every long task', async () => {
    const r = await call(page, 'playRun', [{ power: 'default', canvas: true, from: at(43), seconds: 8, block: { every: 1000, ms: 200 }, main: true }], 300_000)
    writeResult('play-block-main.json', r)
    expect(r.final.refresh.held).toBeGreaterThanOrEqual(r.blocks - 1)
  })
})
