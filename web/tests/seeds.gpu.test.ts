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
