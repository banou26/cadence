import { afterAll, beforeAll, describe, expect, it } from 'vite-plus/test'

import type { Page } from 'playwright'

import { existsSync } from 'node:fs'

import { call, openHarness, writeResult } from './rig.ts'

// The seeds against the reference's golden cases (tools/golden.py seeds and smoke) on both GPUs, at the equality the
// specification sets (out/agents/seeds1/spec.md, section 5): the maps to the bit (class 1), the transform and the
// surfaces within their bounds (class 2).

const SMOKE: [number, number][] = [[19, 2], [19, 6], [343, 0], [343, 3], [41, 10], [41, 30], [303, 11]]

let page: Page
let close: () => Promise<void>

beforeAll(async () => {
  for (const [shot] of SMOKE) {
    if (!existsSync(`${process.env.CADENCE_GOLDEN}/seeds/${shot}/case.json`)) {
      throw new Error(`golden seeds case ${shot} is missing: ./run -B web/tools/golden.py smoke <shots.json> <snapshot src> $CADENCE_GOLDEN ${shot}:<pairs>`)
    }
  }
  ({ page, close } = await openHarness())
})
afterAll(async () => close?.())

describe.for(['default', 'low-power'] as const)('the seeds on %s', (power) => {
  it.for(SMOKE)('the maps of shot %i pair %i equal the reference\'s, every bit', async ([shot, q]) => {
    const answer = await call(page, 'seedsMaps', [shot!, q!, power], 120_000)
    writeResult(`seeds-maps-${shot}-${q}-${power}.json`, answer)
    expect(answer.uncaptured).toEqual([])
    for (const [name, d] of Object.entries(answer.maps)) {
      expect(d.lengths[0], name).toBe(d.lengths[1])
      expect(d.differing, name).toBe(0)
    }
  })

  it('the transform of every length against one in doubles', async () => {
    const answer = await call(page, 'fftLines', [power], 120_000)
    writeResult(`seeds-fft-${power}.json`, answer)
    expect(answer.uncaptured).toEqual([])
    expect(answer.rows.length).toBe(6)
    for (const r of answer.rows) {
      expect(r.forward, `forward ${r.n}`).toBeLessThan(1.5e-6)
      expect(r.roundTrip, `round trip ${r.n}`).toBeLessThan(3e-6)
    }
  })

  it.for(SMOKE)('the surfaces of shot %i pair %i lie within the bound of the reference\'s own rounding', async ([shot, q]) => {
    const answer = await call(page, 'seedsSurfaces', [shot!, q!, power], 120_000)
    writeResult(`seeds-surfaces-${shot}-${q}-${power}.json`, answer)
    expect(answer.uncaptured).toEqual([])
    expect(answer.windows.length).toBe(24)
    expect(answer.scales.length).toBe(41)
    expect(answer.windows.filter((w) => !(w.mine <= w.bound))).toEqual([])
    expect(answer.scales.filter((w) => !(w.mine <= w.bound))).toEqual([])
  })
})

// the shots whose every pair the GPU test checks; the rest of the golden shots run in the measurements
const SHOTS = [19, 343, 41, 303, 1, 42, 463, 231, 535, 233, 529]

describe.for(['default', 'low-power'] as const)('the peaks on %s', (power) => {
  it.for(SHOTS)('every pair of shot %i: the slots, the leasts and the scale search\'s best as the reference\'s', { timeout: 600_000 }, async (shot) => {
    const answer = await call(page, 'seedsPeaks', [shot, power], 590_000)
    writeResult(`seeds-peaks-${shot}-${power}.json`, answer)
    expect(answer.uncaptured).toEqual([])
    expect(answer.pairs).toBeGreaterThan(0)
    expect(answer.height).toBeLessThan(2e-5)
    expect(answer.shift).toBeLessThan(0.002)
    expect(answer.passing).toEqual([])
    expect(answer.far).toEqual([])
    expect(answer.scaleHeight).toBeLessThan(2e-5)
    expect(answer.bestOff).toEqual([])
    expect(answer.start).toBeLessThan(0.01)
    if (power === 'low-power') expect(answer.longestJob).toBeLessThan(60)
  })
})

describe.for(['default', 'low-power'] as const)('the zoom seed on %s', (power) => {
  it.for(SHOTS)('every pair of shot %i: refined from the reference\'s start, within 0.05 px of its zoom, the same seeds', { timeout: 600_000 }, async (shot) => {
    const answer = await call(page, 'seedsZooms', [shot, power], 590_000)
    writeResult(`seeds-zooms-${shot}-${power}.json`, answer)
    expect(answer.uncaptured).toEqual([])
    expect(answer.pairs).toBeGreaterThan(0)
    expect(answer.over).toBe(0)
    expect(answer.overMoving).toBeLessThanOrEqual(Math.max(2, answer.moving / 10))
    expect(answer.seedsOff).toEqual([])
    if (power === 'low-power') expect(answer.longestJob).toBeLessThan(60)
  })
})

// the shot's verdict at the stop is the reference's reach's at it, but where that reach lies within 5% of the stop
const STOP = 0.0045
const ATTEMPTED = ['converted', 'refused']

describe.for(['default', 'low-power'] as const)('the seeds and the reach on %s', (power) => {
  const strongest = { both: 0, within025: 0, within005: 0, oneSide: 0, support: 0, pairs: 0, tauExact: 0 }
  it.for(SHOTS)('shot %i: tau, the stride, every pair\'s candidates and the reach as the reference\'s', { timeout: 900_000 }, async (shot) => {
    const answer = await call(page, 'seedsShot', [shot, power], 890_000)
    writeResult(`seeds-shot-${shot}-${power}.json`, answer)
    strongest.tauExact += answer.tauExact ? 1 : 0
    // the pairs the bound skips are the reference's (its B under LEAST), but where B moves with a tau not equal
    expect(answer.skippedOff).toBeLessThanOrEqual(answer.tauExact ? 0 : 2)
    for (const k of ['both', 'within025', 'within005', 'oneSide', 'support'] as const) strongest[k] += answer.strongest[k]
    strongest.pairs += answer.pairs
    expect(answer.uncaptured).toEqual([])
    const [reach, want] = answer.allows as [number, number]
    if (ATTEMPTED.includes(String(answer.kind))) expect(answer.verdict).toBe('goes on')
    if (Math.abs(want - STOP) > 0.05 * STOP) expect(answer.verdict).toBe(want < STOP ? 'stopped' : 'goes on')
    expect(answer.stepped[0]).toBe(answer.stepped[1])
    expect(answer.stride[0]).toBe(answer.stride[1])
    expect(Math.abs(answer.tauRatio - 1)).toBeLessThan(0.01)
    if (want < 0.004) expect(Math.abs(reach - want)).toBeLessThan(0.0002)
    else expect(Math.abs(answer.reachRatio - 1)).toBeLessThan(0.05)
    // on the AMD part no submit nears 100 ms of GPU time, and no job the pace cannot cut takes 60 (spec 12, mark 1);
    // a group of jobs may overrun the 25 ms target where its jobs cost more than the ones that measured the kind
    if (power === 'low-power') {
      expect(answer.longestGpu).toBeLessThan(90)
      expect(answer.longestJob).toBeLessThan(60)
    }
  })

  // A pair's strongest moving candidate is the reference's within 0.25 px on 97% of the pairs where both have one, over
  // the golden shots together, as the band was measured (spec 5.5): a chunk whose union's stride k is 2 chooses the
  // other half of its points when one point more lies in the union, and moves a candidate by a tenth of a pixel.
  it('the strongest candidates of every pair of the shots, together', () => {
    writeResult(`seeds-strongest-${power}.json`, strongest)
    expect(strongest.both).toBeGreaterThan(200)
    expect(strongest.within025 / strongest.both).toBeGreaterThanOrEqual(0.97)
    expect(strongest.oneSide).toBeLessThanOrEqual(0.02 * strongest.pairs)
    // chained, the candidates themselves move (class 2): 243 and 244 of 249 within the band, 2026-11-27
    expect(strongest.support / strongest.both).toBeGreaterThanOrEqual(0.95)
    // tau is equal to the bit on 5 of the 11 shots (2026-11-27): reported, not held
    writeResult(`seeds-tau-exact-${power}.json`, { shots: strongest.tauExact })
  })
})

// The same on the luma the tab really gets (VideoFrame.copyTo as RGBA, BT.601's luma row; the whole episode decoded in
// order by the rig's Chrome, 12 shots stored), against the reference's own candidates on that luma (golden.py seeds
// --luma): the verdicts, tau, the stride and the reach to the same bands.
const TAB = [19, 343, 41, 1, 463, 166, 483, 529, 231, 535, 233, 526]

describe.for(['default', 'low-power'] as const)('the seeds on the tab\'s luma on %s', (power) => {
  it.for(TAB)('shot %i as the reference on the same luma', { timeout: 900_000 }, async (shot) => {
    if (!existsSync(`${process.env.CADENCE_GOLDEN}/tab/${shot}/case.json`)) throw new Error(`tab case ${shot} is missing: golden.py seeds --luma`)
    const answer = await call(page, 'seedsShot', [shot, power, 1, 'tab'], 890_000)
    writeResult(`seeds-tab-${shot}-${power}.json`, answer)
    expect(answer.uncaptured).toEqual([])
    const [reach, want] = answer.allows as [number, number]
    if (ATTEMPTED.includes(String(answer.kind))) expect(answer.verdict).toBe('goes on')
    if (Math.abs(want - STOP) > 0.05 * STOP) expect(answer.verdict).toBe(want < STOP ? 'stopped' : 'goes on')
    expect(answer.stepped[0]).toBe(answer.stepped[1])
    expect(answer.stride[0]).toBe(answer.stride[1])
    expect(Math.abs(answer.tauRatio - 1)).toBeLessThan(0.01)
    if (want < 0.004) expect(Math.abs(reach - want)).toBeLessThan(0.0002)
    else expect(Math.abs(answer.reachRatio - 1)).toBeLessThan(0.05)
    // on the AMD part no submit nears 100 ms of GPU time, and no job the pace cannot cut takes 60 (spec 12, mark 1);
    // a group of jobs may overrun the 25 ms target where its jobs cost more than the ones that measured the kind
    if (power === 'low-power') {
      expect(answer.longestGpu).toBeLessThan(90)
      expect(answer.longestJob).toBeLessThan(60)
    }
  })
})
