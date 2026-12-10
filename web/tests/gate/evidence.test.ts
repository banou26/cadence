import type { Matrix } from '../../src/record/track.ts'

import { afterEach, describe, expect, it, vi } from 'vite-plus/test'

import { orderOn } from '../../src/gate/evidence.ts'
import { recorder } from '../render/recorder.ts'

// (speed-ev) The order's evidence on a made-up card that records every call (tests/render/recorder.ts). The records in
// ./calls/evidence-*.txt were taken at 4daadee, before the evidence's bands were packed into submits.

const KINDS = ['warpRows', 'warpColumns', 'noiseDiff', 'rowCounts', 'rowScan', 'scanRows', 'listRows', 'lightDiff', 'cellMedians', 'pairBits', 'frontCounts']
// ns a workgroup: the fast card's units take 0.1 to 0.3 ms (the 5090's), the slow card's 150 times that (the
// integrated GPU's 10 to 40 ms: a unit over the aim of 30 ms is cut in bands)
const FAST: Record<string, number> = { warpRows: 25, warpColumns: 20, noiseDiff: 15, rowCounts: 5, rowScan: 5, scanRows: 5, listRows: 5, lightDiff: 30, cellMedians: 40, pairBits: 30, frontCounts: 15 }
const rateOf = (scale: number) => (label: string) => scale * FAST[label.replace('evidence ', '')]!
const table = new Float32Array(65536)
const t = (dx: number, dy: number): Matrix => [1, 0, dx, 0, 1, dy, 0, 0, 1]
const zoom = (s: number): Matrix => [s, 0, 3, 0, s, -2, 0, 0, 1]

// the stats the records hold, in their order
const STATS = ['reads', 'submits', 'paced', 'waitMs', 'readBytes', 'timed', 'longestGpu', 'gpuMs', 'longestOf'] as const

afterEach(() => { vi.restoreAllMocks() })

/** Shots as the shadow runs them on one card (its `perRow` kept across them): tau's eight pairs (one step a zoom), then
 * the fronts of `tracks` other tracks of three sampled frames each (the second a zoom). A line `# shot k` before each. */
const run = async (card: { scale: number, timestamps: boolean }, shots: number[]) => {
  const r = recorder({ rate: rateOf(card.scale), timestamps: card.timestamps })
  vi.spyOn(performance, 'now').mockImplementation(r.now)
  const frames = Array.from({ length: 40 }, () => r.device.createBuffer({ size: 16, usage: 128 }) as unknown as GPUBuffer)
  const frame = (q: number) => frames[q]!
  const pace = () => { r.calls.push('pace'); return undefined }
  const perRow: Record<string, number> = {}
  for (const [k, others] of shots.entries()) {
    r.calls.push(`# shot ${k}`)
    const o = await orderOn(r.g, table, { tab: true, pace, perRow })
    const pairs = [1, 4, 7, 10, 13, 16, 19, 22]
    await o.noise(frame, pairs, pairs.map((n) => (n === 13 ? zoom(1.01) : t(0.25 + n / 100, -0.5))))
    for (let i = 0; i < others; i++) {
      const picks = [3, 11, 19].map((n) => n + i)
      await o.fronts(frame, picks, (n, m) => t((m - n) * 0.5, 0), (n, m) => (i === 1 ? zoom(1 + (m - n) / 100) : t(0, (m - n) * 0.25)), 0.02, i > 0)
    }
    r.calls.push(`# stats ${JSON.stringify(Object.fromEntries(STATS.map((k) => [k, o.stats[k]])))}`)
    o.destroy()
  }
  return r.calls
}

const CARDS = {
  fast: { scale: 1, timestamps: true },
  slow: { scale: 150, timestamps: true },
  'no-stamps': { scale: 1, timestamps: false },
} as const
// a cold first shot with one other track, then warm shots with none, one and three
const SHOTS = [1, 0, 1, 3]

describe('the evidence\'s calls at 4daadee', () => {
  it.for(Object.keys(CARDS) as (keyof typeof CARDS)[])('%s card', async (name) => {
    const calls = await run(CARDS[name], SHOTS)
    expect(KINDS.length).toBe(11)
    await expect(calls.join('\n') + '\n').toMatchFileSnapshot(`./calls/evidence-${name}.txt`)
  })
})
