import { afterAll, beforeAll, describe, expect, it } from 'vite-plus/test'

import type { Page } from 'playwright'

import { existsSync } from 'node:fs'

import { call, chromeCommandLine, openHarness, writeResult } from './rig.ts'

// The seed-free scout against the reference on its own luma: every number the card makes (the still test's percentiles,
// threshold and counts, m4, freedom, the bound's counts, the identity's residual map) equal to the bit, on both GPUs.
// The residual map pins the bilinear read's fused accumulation: written as plain multiply-adds it differs on the AMD
// part at 17,866 to 45,824 of 518,400 points (the NVIDIA driver fuses them by itself), 2026-11-24.
// On the integrated GPU no submit may take 100 ms (a 4 s one reset its ring, 2026-11-24). The rig's Chrome is a viewer's,
// whose adapter.info names no type, so the engine has only what its own submits measured to cut them by: one run of a
// phase in one submit took 0.95 s on shot 0 there. The harness times every submit itself as well (`longestStamped`):
// with the engine's clock made to read nothing, every group went out whole (shot 63: 192 ms) and `longestSubmit` said 0.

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
    const answer = await call(page, 'scoutCase', [shot, power, 1, 'measured', true], 300_000)
    writeResult(`scout-case-${shot}-${power}.json`, answer)
    expect(answer.uncaptured).toEqual([])
    expect(answer.verdict).toBe(VERDICTS[shot])
    expect(answer.differences).toEqual([{}])
    expect(answer.r0?.differing).toBe(0)
    if (power === 'low-power') {
      expect(answer.longestSubmit).toBeLessThan(100)
      expect(answer.longestStamped).toBeLessThan(100)
      expect(answer.longestGpu).toBeLessThan(60)
    }
  })
})

// The pace reads a pass's own time from its timestamps. On the page's clock a late page made every pass look slow:
// beside a second device on the same adapter, with the main thread taken 30 ms of every 40, every pass went out alone
// on the AMD part (126 ms a source frame against 4.4 to 7.6 quiet; the check of the second pass). With the clock made
// to read the page's time again, the busy run's submits are what goes red first. Each arm starts from a pace that has
// measured nothing, as a viewer's tab does: one that learned on a quiet page first keeps most of it.
describe('the pace on the AMD part, by the GPU\'s clock, on a busy page beside a second device', () => {
  const BUSY = { blockMs: 30, idleMs: 10, busyMs: 17, fresh: true }
  it.for([0, 113])('shot %i is cut as on a quiet page, and no submit runs long', { timeout: 600_000 }, async (shot) => {
    const quiet = await call(page, 'scoutCase', [shot, 'low-power', 4, 'measured', true, { fresh: true }], 300_000)
    const busy = await call(page, 'scoutCase', [shot, 'low-power', 4, 'measured', true, BUSY], 500_000)
    writeResult(`scout-pace-${shot}.json`, { quiet, busy })
    for (const answer of [quiet, busy]) {
      expect(answer.uncaptured).toEqual([])
      expect(answer.differences).toEqual([{}, {}, {}, {}])
      expect(answer.longestGpu).toBeLessThan(60)
      expect(answer.longestStamped).toBeLessThan(100)
    }
    expect(busy.busy?.passes).toBeGreaterThan(10)
    expect(busy.blocked?.blocks).toBeGreaterThan(10)
    const most = (submits: number[]) => Math.max(...submits.slice(1))
    expect(most(busy.submits)).toBeLessThanOrEqual(2 * most(quiet.submits))
    const perFrame = Math.min(...busy.walls.slice(1)) / busy.n
    console.log(`shot ${shot}: quiet ${(Math.min(...quiet.walls.slice(1)) / quiet.n).toFixed(1)} ms a frame, ${quiet.submits.join(' ')} submits; busy ${perFrame.toFixed(1)} ms a frame, ${busy.submits.join(' ')} submits`)
    expect(perFrame).toBeLessThan(80)
  })
})

describe('the rig runs the scout as a viewer\'s Chrome would', () => {
  it('without WebGPU developer features, so adapter.info names no type', async () => {
    if (process.env.CADENCE_DEVELOPER === '1') throw new Error('run without CADENCE_DEVELOPER: this file proves the pace on a viewer\'s Chrome')
    expect(chromeCommandLine()).not.toContain('--enable-webgpu-developer-features')
    const answer = await call(page, 'scoutCase', [191, 'low-power', 1], 60_000)
    expect(answer.info.type).toBeUndefined()
    expect(answer.info.vendor).toBe('amd')
  })
})
