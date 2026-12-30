import { afterAll, beforeAll, expect, it } from 'vite-plus/test'
import { TILES } from '../../src/gate/drag.ts'
import { openHarness, POWERS, writeResult } from '../rig.ts'

// At 120 pictures a second the check for reversed motion takes every second picture (src/gate/drag.ts `spreadOf`), so it sees
// the very three that it sees at 60 wherever a drawing has two pictures there. At 48, and at the 72 where 36 is checked, it
// takes neighbours, half a drawing and a third of one apart.

let harness: Awaited<ReturnType<typeof openHarness>>
beforeAll(async () => {
  harness = await openHarness()
  await harness.page.goto(new URL('gate.html', harness.page.url()).href, { timeout: 30_000 })
  await harness.page.waitForFunction(() => 'gate' in window, undefined, { timeout: 30_000 })
})
afterAll(async () => { await harness?.close() })

it.for(POWERS)('distinguishes a diagonal step from its reversal in every tile on %s', { timeout: 60_000 }, async (power) => {
  for (const [kind, width] of [['continuous', 28], ['reversed', 42]] as const) {
    const r = await harness.page.evaluate(([p, motion, size]) => window.gate.mixedTiles(p, motion, undefined, size), [power, kind, width] as const)
    expect(r.widths).toEqual(width === 28 ? [28, 28, 28, 14] : [42, 42, 14])
    expect(r.uncaptured).toEqual([])
    expect(r.errors).toBe(0)
    expect(r.omitted).toBe(0)
    expect(r.live).toEqual(r.full)
    expect(r.full[2]!.drag).toEqual([kind === 'reversed' ? TILES : 0, TILES])
  }
})

it.for(POWERS)('finds a reversal in the same three pictures at 120 a second as at 60, and also at 48 and 72, on %s', { timeout: 120_000 }, async (power) => {
  for (const kind of ['mixed', 'continuous', 'reversed'] as const) {
    const read = async (p: number, q: number, last: number) => {
      const instants = Array.from({ length: last + 1 }, (_, k) => k * p / q)
      const r = await harness.page.evaluate(([p, k, t]) => window.gate.mixedTiles(p, k, t), [power, kind, instants] as const)
      expect(r.uncaptured).toEqual([])
      return r.live.map(({ drag }) => drag)
    }
    const slow = await read(2, 5, 4), fast = await read(1, 5, 8), half = await read(1, 2, 3), third = await read(1, 3, 5)
    // The second drawing's pictures at 0.8 and 1.2, and the next drawing's at 1.6. The 60-grid check also reads the opening at 0, 0.4 and 0.8.
    expect(slow.map((x) => !!x)).toEqual([false, false, true, false, true])
    expect(fast.map((x) => !!x)).toEqual([false, false, false, false, true, false, false, false, true])
    expect(fast[4]).toEqual(slow[2])
    expect(fast[8]).toEqual(slow[4])
    expect(half.map((x) => !!x)).toEqual([false, false, false, true])
    expect(third.map((x) => !!x)).toEqual([false, false, true, false, false, true])
    for (const last of [slow[4]!, half[3]!, third[5]!]) {
      expect(last[1]).toBeGreaterThan(0)
      if (kind !== 'mixed') expect(last).toEqual([kind === 'reversed' ? TILES : 0, TILES])
    }
  }
})

it.for(POWERS)('shares only identical reversal triples over a marked rest on %s', { timeout: 120_000 }, async (power) => {
  const r = await harness.page.evaluate((p) => window.gate.restingTriples(p), power)
  expect(r.uncaptured).toEqual([])
  expect(r.full.calls).toBe(4)
  expect(r.live.calls).toBe(3)
  expect(r.full.readings[13]).toBeDefined()
  expect(r.live.readings[14]).toEqual(r.full.readings[13])
  expect(r.live.readings).toEqual(r.full.readings)
  expect(r.live.held).toEqual(r.full.held)
})

it.for(POWERS)('uploads both neighbour steps once per drawing across adjusted zooms on %s', { timeout: 120_000 }, async power => {
  const r = await harness.page.evaluate(p => window.gate.selectedMotion(p, 123), power)
  writeResult('steps-86-' + power + '.json', r)
  expect(r.uncaptured).toEqual([])
  expect(r.live).toEqual(r.full)
  expect(r.equal).toBe(true)
  expect(r.live[2]!.stuck).toBeGreaterThan(0)
  expect(r.live[2]!.torn).toBeGreaterThan(0)
  expect(r.uploads[0]).toHaveLength(2)
  expect(r.uploads[1]).toEqual(r.uploads[0])
})
