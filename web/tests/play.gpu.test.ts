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

// check-play1: the rules the tests above never reached (a pause, a shot the GPU decides, the stream's end)
describe.for(POWERS)('the player on %s, further', (power) => {
  // check-ahead1: the AMD part makes the zoom in 12 to 14 ms on a calm machine (converted, 28 ms to spare) and in 25
  // under load (whole at source timing): either is right. What holds on both: one decision, made after its trial
  // measured a zoom on this device, the mode its projection named, and nothing late.
  it('decides the zoom 246 once, from the time this device measured on its trial: the mode its projection names, late nowhere', async () => {
    // (link1) from shot 243, three shots before the zoom, the frames this test was proven on before the shots were renumbered
    const r = await call(page, 'playRun', [{ power, canvas: power === 'default', from: at(243), seconds: 7 }], 300_000)
    writeResult(`play-zoom-${power}.json`, r)
    expect(r.final.errors).toEqual([])
    expect(r.final.totals.late).toBe(0)
    expect(r.final.totals.dropped).toBe(0)
    const d = (r.final.decided as { shot: number, mode: string, why?: string, slack: number, cost?: number, epoch: number }[]).filter((x) => x.shot === 246)
    expect(d).toHaveLength(1)
    // the zoom's cost measured on this device before the decision (no zoom in shots 243 to 245: the trial's)
    expect(d[0]!.cost).toBeGreaterThan(0)
    if (d[0]!.mode === 'convert') expect(d[0]!.slack).toBeGreaterThanOrEqual(0)
    else expect(d[0]).toMatchObject({ mode: 'source', why: 'behind' })
  })

  it('plays the stream\'s end: the frames only a flush gives are counted unreadable, the rest on time', async () => {
    const r = await call(page, 'playRun', [{ power, canvas: power === 'default', from: at(540, 200) }], 300_000)
    writeResult(`play-end-${power}.json`, r)
    expect(r.final.errors).toEqual([])
    expect(r.final.ended).toBe(true)
    expect(r.final.totals.unreadable).toBeGreaterThan(0)
    expect(r.final.totals.unreadable).toBeLessThanOrEqual(40)
    expect(r.final.totals.late).toBe(0)
    expect(r.final.totals.dropped).toBe(0)
  })
})

describe('a moved shot at once after the start', () => {
  it('is converted on the 5090: its trial measures the kind, not the engine\'s first output of it (8 ms for 0.7)', async () => {
    const r = await call(page, 'playRun', [{ power: 'default', canvas: true, from: at(40, 36), seconds: 4 }], 300_000)
    writeResult('play-first-moved.json', r)
    expect(r.final.errors).toEqual([])
    const d = (r.final.decided as { shot: number, mode: string, cost?: number }[]).filter((x) => x.shot === 40)
    expect(d).toHaveLength(1)
    expect(d[0]!.mode).toBe('convert')
    expect(r.final.totals.late).toBe(0)
  })
})

describe('the device lost', () => {
  it('starts the player again at the time it had, on its picture, and plays on: late nowhere after', async () => {
    const r = await call(page, 'playRun', [{ power: 'default', canvas: true, from: at(43), seconds: 10, lose: 3000 }], 300_000)
    writeResult('play-lost.json', r)
    const lost = r.lost as { why: string, at: number }[]
    expect(lost).toHaveLength(1)
    expect(lost[0]!.why).toMatch(/^destroyed/)
    expect(r.rebuilt).toBe(1)
    expect(r.final.lost).toBeUndefined()
    expect(r.final.errors).toEqual([])
    const k = Math.floor((lost[0]!.at * 60000) / 1001000)
    const again = r.final.seeks.at(-1)!.picture!
    expect(again.k0).toBeLessThanOrEqual(k)
    expect(again.k1).toBeGreaterThan(k)
    expect(r.final.media).toBeGreaterThan(lost[0]!.at + 2000)
    expect(r.final.totals.late).toBe(0)
  })
})

describe('the player paused', () => {
  it('stands while paused, lands a seek made then on its picture and stays paused, and plays on from there', async () => {
    const to = at(45, 20) + 3
    const r = await call(page, 'playRun', [{ power: 'default', canvas: true, from: at(43), pause: { after: 1500, hold: 1200, seek: to } }], 300_000)
    writeResult('play-pause.json', r)
    const p = r.pause as Record<'paused' | 'held' | 'sought' | 'resumed', { media: number, playing: boolean, shown: number, late: number, first?: { k0: number, k1: number } }>
    expect(r.final.errors).toEqual([])
    expect(p.paused.playing).toBe(false)
    expect(p.held).toMatchObject({ media: p.paused.media, shown: p.paused.shown, playing: false })
    expect(p.sought.playing).toBe(false)
    expect(p.sought.media).toBeCloseTo(to, 2)
    const k = Math.floor((to * 60000) / 1001000)
    expect(p.sought.first!.k0).toBeLessThanOrEqual(k)
    expect(p.sought.first!.k1).toBeGreaterThan(k)
    expect(p.resumed.playing).toBe(true)
    expect(p.resumed.media).toBeGreaterThan(to + 1000)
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
