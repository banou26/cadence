import type { Page } from 'playwright'

import { afterAll, beforeAll, describe, expect, it } from 'vite-plus/test'
import { call, openHarness, POWERS, writeResult } from '../rig.ts'

// A judged step in one read (src/link/tracks.ts `judge`): the card makes what the host would have made between its
// questions, and the host finds the answers to its own.

let harness: Awaited<ReturnType<typeof openHarness>>, page: Page
beforeAll(async () => {
  harness = await openHarness()
  page = harness.page
})
afterAll(async () => { await harness?.close() })

describe.for(POWERS)('a judged step on %s', (power) => {
  it('adds doubles as the host does', { timeout: 120_000 }, async () => {
    const r = await call(page, 'judgedSums', [power], 100_000)
    expect(r).toEqual({ count: 65536, wrong: { sum: 0, words: 0 }, uncaptured: [] })
  })

  it('makes the words between two measurements as the host does, to the last bit', { timeout: 120_000 }, async () => {
    const r = await call(page, 'judgedWords', [power], 100_000)
    expect(r.uncaptured).toEqual([])
    expect(r.near).toBeGreaterThan(r.count / 2)
    expect(r.near).toBeLessThan(r.count * 0.9)
    expect(r.wrong).toEqual({ start: 0, state: 0, job: 0, base: 0, motion: 0 })
  })

  it.for([false, true])('tells in one read what each question alone would, full luma %s', { timeout: 120_000 }, async (full) => {
    const r = await call(page, 'judgedStep', [power, full], 100_000)
    writeResult(`judged-${power}${full ? '-full' : ''}.json`, r)
    expect(r.uncaptured).toEqual([])
    expect(r.votes).toEqual(Array(6).fill({ equal: true, different: true }))
    expect(r.steps.map((s) => s.believed)).toEqual([true, true, false, true])
    expect(r.steps.map((s) => s.same)).toEqual([true, true, true, true])
    expect(r.steps.map((s) => s.reads)).toEqual([1, 1, 1, 1])
    expect(r.steps.some((s) => s.searched)).toBe(true)
    // the two alignments and the votes: nothing is asked again
    for (const { submits: [alone, told], moved } of r.steps) {
      expect(alone).toBeGreaterThan(2)
      expect(told).toBe(0)
      expect(moved).toBeLessThan(0.1)
    }
  })
})
