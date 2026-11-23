import { afterAll, beforeAll, describe, expect, it } from 'vite-plus/test'

import type { Page } from 'playwright'

import { existsSync } from 'node:fs'

import { call, openHarness, writeResult } from './rig.ts'

// The seed-free scout against the reference on its own luma: every number the card makes (the still test's percentiles,
// threshold and counts, m4, freedom, the bound's counts, the identity's residual map) equal to the bit, on both GPUs.
// The residual map pins the bilinear read's fused accumulation: written as plain multiply-adds it differs on the AMD
// part at 17,866 to 45,824 of 518,400 points (the NVIDIA driver fuses them by itself), 2026-11-24.

const VERDICTS: Record<number, string> = {
  19: 'goes on', 191: 'short', 339: 'short', 47: 'bound', 63: 'still',
  9: 'goes on', 0: 'goes on', 113: 'goes on', 44: 'goes on', 334: 'goes on', 41: 'goes on', 6: 'goes on',
}
const CASES = Object.keys(VERDICTS).map(Number)

let page: Page
let close: () => Promise<void>

beforeAll(async () => {
  for (const shot of CASES) {
    if (!existsSync(`${process.env.CADENCE_GOLDEN}/cases/${shot}/case.json`)) {
      throw new Error(`golden case ${shot} is missing: ./run -B web/tools/golden.py case <shots.json> <snapshot src> <verifier log> $CADENCE_GOLDEN/cases ${CASES.join(' ')}`)
    }
  }
  ({ page, close } = await openHarness())
})
afterAll(async () => close?.())

describe.for(['default', 'low-power'] as const)('the scout on %s', (power) => {
  it.for(CASES)('shot %i equals the reference', async (shot) => {
    const answer = await call(page, 'scoutCase', [shot, power, 1], 300_000)
    writeResult(`scout-case-${shot}-${power}.json`, answer)
    expect(answer.uncaptured).toEqual([])
    expect(answer.verdict).toBe(VERDICTS[shot])
    expect(answer.differences).toEqual([{}])
    expect(answer.r0?.differing).toBe(0)
  })
})
