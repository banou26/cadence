import { afterAll, beforeAll, describe, expect, it } from 'vite-plus/test'

import type { Page } from 'playwright'

import { existsSync, readFileSync } from 'node:fs'

import { rankInt } from '../src/seeds/host.ts'
import { call, onBoth, openHarness, writeResult } from './rig.ts'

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

onBoth('the seeds', (power) => {
  it('keeps the stride and raster order of the union through every row and segment', async () => {
    const { heads, wrong, uncaptured } = await call(page, 'refinementPoints', [power])
    expect(uncaptured).toEqual([])
    expect(wrong).toBe(0)
    expect(heads).toHaveLength(5)
    expect(heads.slice(0, 4)).toEqual([[131071, 1, 131071], [131072, 2, 65536], [0, 1, 0], [518400, 7, 74058]])
  })

  it('replaces every refinement weight when a shared point list changes pairs', async () => {
    expect(await call(page, 'refinementWeights', [power])).toEqual({ wrong: 0, uncaptured: [] })
  })

  it('accumulates the two motion models in scalar order, including partial and empty blocks', async () => {
    expect(await call(page, 'normalSums', [power])).toMatchObject({ points: 120, differing: 0, uncaptured: [] })
  })

  it('prepares every clipped range and mean with the same bits as a raster-order read', async () => {
    expect(await call(page, 'seedsAround', [power])).toEqual({ wrong: 0, uncaptured: [] })
  })

  it.for(SMOKE)('the maps of shot %i pair %i equal the reference\'s, every bit', async ([shot, q]) => {
    const answer = await call(page, 'seedsMaps', [shot!, q!, power], 120_000)
    writeResult(`seeds-maps-${shot}-${q}-${power}.json`, answer)
    expect(answer.uncaptured).toEqual([])
    for (const [name, d] of Object.entries(answer.maps)) {
      expect(d.lengths[0], name).toBe(d.lengths[1])
      expect(d.differing, name).toBe(0)
    }
  })

  it('the transform of every length matches rounded butterflies and agrees with a direct DFT', async () => {
    const answer = await call(page, 'fftLines', [power], 120_000)
    writeResult(`seeds-fft-${power}.json`, answer)
    expect(answer.uncaptured).toEqual([])
    expect(answer.rows.map((row) => row.n)).toEqual([960, 540, 480, 270, 240, 135, 256])
    for (const r of answer.rows) {
      expect(r.forwardDifferent, `forward rounding ${r.n}`).toBe(0)
      expect(r.inverseDifferent, `inverse rounding ${r.n}`).toBe(0)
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

onBoth('the peaks', (power) => {
  it('keeps the top position across ties, wraparound, far peaks and suppressed negative points', async () => {
    const { one, two, uncaptured } = await call(page, 'peakEdges', [power])
    expect(uncaptured).toEqual([])
    expect(one).toEqual(two)
    expect(one[0]).toEqual([5, 0, 1])
    expect(one[1]).toEqual([-1, -1, 1])
    expect(one[2]?.[2]).toBe(-1)
    expect(one[3]?.[2]).toBe(-2)
    expect(one[4]?.[2]).toBe(-1)
  })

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

onBoth('the zoom seed', (power) => {
  it('starts with a fresh brightness fit at the finer level', async () => {
    const { results, uncaptured } = await call(page, 'zoomOffset', [power], 120_000)
    expect(uncaptured).toEqual([])
    expect(results).toHaveLength(2)
    for (const { clean, reused } of results) {
      expect(clean.every(Number.isFinite)).toBe(true)
      expect(clean[6]).toBeLessThan(-0.005)
      expect(reused).toEqual(clean)
    }
  })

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

onBoth('the seeds and the reach', (power) => {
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
    // (link1) a pair left with the identity alone holds its support: the points within tau, the reference's where tau is
    if (answer.tauExact) expect(answer.alone.off).toEqual([])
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

// Steps 6 and 7 of the specification: each pass of _pairs fed the reference's own candidates into it and its tau, with no
// refinement. Fed so, most counts are the reference's to the point and none of 11 golden shots moved by over 31
// (2026-11-27). The chain above does not see what this holds: a cell that needs 13 of its 16 points within tau moves a
// support by up to 128 points here, and the cover's least energy taken without the identity's a gain by up to 224.
const FED = [343, 19, 303, 1, 529]

onBoth('a pass of _pairs fed the reference\'s candidates', (power) => {
  it.for(FED.flatMap((shot) => [0, 1, 2].map((pass): [number, number] => [shot, pass])))('shot %i, pass %i: the cover\'s steps, what it keeps and every pruning\'s supports', { timeout: 600_000 }, async ([shot, pass]) => {
    const answer = await call(page, 'seedsPass', [shot!, power, pass!], 590_000)
    writeResult(`seeds-pass-${shot}-${pass}-${power}.json`, answer)
    expect(answer.uncaptured).toEqual([])
    expect(answer.gains).toBeGreaterThan(0)
    expect(answer.supports).toBeGreaterThan(0)
    expect(answer.stepsOff).toEqual([])
    expect(answer.keepOff).toEqual([])
    expect(answer.prunesOff).toEqual([])
    expect(answer.gain).toBeLessThanOrEqual(40)
    expect(answer.support).toBeLessThanOrEqual(40)
    if (power === 'low-power') expect(answer.longestJob).toBeLessThan(60)
  })
})

// torch.quantile's two ranks of 0.995 among n values, made on the card in 32 bit integers (spec 4.10): for the count of
// `ok` of every pick and round of the reference's own thresholds, the reference's ranks. A low rank one higher moved the
// reference's tau by up to 9.6e-4 of itself and 678 of 1,761 supports on 16 golden shots; the chain's 1% hides it.
onBoth('the quantile\'s ranks', (power) => {
  it('are the reference\'s for every count of its own rounds', async () => {
    const want: [number, number, number][] = []
    for (const shot of SHOTS) {
      const c = JSON.parse(readFileSync(`${process.env.CADENCE_GOLDEN}/seeds/${shot}/case.json`, 'utf8')) as { rounds: { per: Record<string, { ok: number, lo?: number, hi?: number }> }[] }
      for (const round of c.rounds) for (const pick of Object.values(round.per)) if (pick.ok) want.push([pick.ok, pick.lo!, pick.hi!])
    }
    // and the ends, one value alone (its rank is whole), and a count where a float32 product gives another rank
    const more = [1, 2, 3, 131802, 518400]
    const answer = await call(page, 'seedsRanks', [power, [...want.map(([n]) => n), ...more]], 120_000)
    writeResult(`seeds-ranks-${power}.json`, answer)
    expect(answer.uncaptured).toEqual([])
    expect(want.length).toBeGreaterThan(20)
    expect(answer.ranks.slice(0, want.length)).toEqual(want.map(([, lo, hi]) => [lo, hi]))
    expect(answer.ranks.slice(want.length)).toEqual(more.map((n) => [rankInt(n).lo, rankInt(n).hi]))
  })
})

// A refinement's points are every k-th of the union over its chunk of 8 linked pairs (spec 4.9). The passes run in
// segments of 64 seeded pairs; one that ended inside a chunk refined it as two calls with two unions. Shot 6 has one
// pair with the identity alone before its 64th seeded pair.
describe('a chunk of 8 linked pairs is refined in one call', () => {
  it('shot 6: every chunk and model once a pass, its union and stride the reference\'s', { timeout: 900_000 }, async () => {
    if (!existsSync(`${process.env.CADENCE_GOLDEN}/seeds/6/case.json`)) throw new Error('golden seeds case 6 is missing: golden.py seeds')
    const answer = await call(page, 'seedsShot', [6, 'default'], 890_000)
    writeResult('seeds-chunks-6.json', answer)
    expect(answer.uncaptured).toEqual([])
    const calls = answer.unions as { first: number, pass: number, model: string, union: number, k: number, want?: [number, number] }[]
    expect(calls.length).toBeGreaterThan(20)
    const keys = calls.map((u) => `${u.first} ${u.pass} ${u.model}`)
    expect(keys.filter((key, i) => keys.indexOf(key) !== i)).toEqual([])
    expect(calls.filter((u) => !u.want || u.k !== u.want[1] || Math.abs(u.union - u.want[0]) > 0.01 * u.want[0])).toEqual([])
  })
})

// The same on the luma the tab really gets (VideoFrame.copyTo as RGBA, BT.601's luma row; the whole episode decoded in
// order by the rig's Chrome, 12 shots stored), against the reference's own candidates on that luma (golden.py seeds
// --luma): the verdicts, tau, the stride and the reach to the same bands.
const TAB = [19, 343, 41, 1, 463, 166, 483, 529, 231, 535, 233, 526]

onBoth('the seeds on the tab\'s luma', (power) => {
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
