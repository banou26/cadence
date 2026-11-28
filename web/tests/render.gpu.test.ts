import { afterAll, beforeAll, describe, expect, it } from 'vite-plus/test'

import type { Page } from 'playwright'

import { existsSync } from 'node:fs'

import { png } from './png.ts'
import { call, openHarness, writeResult } from './rig.ts'

// The tab's first pictures (src/render) held to the golden cases the reference writes (tools/record.py case), fed the
// reference's own frames, on both adapters: frames through the store, the codes and the canvas (step 3).

const GOLDEN = process.env.CADENCE_GOLDEN ?? ''
const POWERS = ['default', 'low-power'] as const

let page: Page
let close: () => Promise<void>

beforeAll(async () => {
  for (const file of ['to_float.f32', 'cases/ep/40/case.json', 'cases/ep/40/frames.u16']) {
    if (!existsSync(`${GOLDEN}/${file}`)) throw new Error(`${file} is missing from $CADENCE_GOLDEN: tools/record.py constants and case write it`)
  }
  ({ page, close } = await openHarness())
})
afterAll(async () => close?.())

describe.for(POWERS)('frames in, pictures out, on %s', (power) => {
  it('the reference\'s frames come back through the store as their uint16, and a whole instant that does not move is its frame\'s codes', async () => {
    const answer = await call(page, 'renderFrames', [power, 'ep', 40, [0, 1, 35, 71]], 120_000)
    writeResult(`render-frames-${power}.json`, answer)
    expect(answer.uncaptured).toEqual([])
    expect(answer.rows.map((r) => r.differing)).toEqual([0, 0, 0, 0])
    expect(answer.rows.map((r) => r.P)).toEqual([0, 0, 0, 0])
    const still = answer.rows.flatMap((r) => r.codesEqual)
    expect(still.length).toBeGreaterThan(0)
    expect(still.every(Boolean)).toBe(true)
    expect(answer.rows.flatMap((r) => r.u16Equal).every(Boolean)).toBe(true)
  })

  it.for([['ep-all', 'prefer-hardware'], ['h264-all', 'prefer-hardware'], ['h264-all', 'prefer-software']] as const)('%s %s: prepare of the tab\'s own bytes is the host\'s model to the bit', async ([clip, accel]) => {
    const answer = await call(page, 'renderTab', [power, clip, accel, [400, 2000, 5120, 9001]], 300_000)
    writeResult(`render-tab-${clip}-${accel}-${power}.json`, answer)
    expect(answer.uncaptured).toEqual([])
    expect(answer.rows.map((r) => r.verdict)).toEqual(['frames', 'frames', 'frames', 'frames'])
    expect(answer.rows.map((r) => r.differing)).toEqual([0, 0, 0, 0])
  })
})

describe('the canvas', () => {
  it('shows the codes of an output unchanged (default adapter, a screenshot)', async () => {
    await page.setViewportSize({ width: 1920, height: 1080 })
    const answer = await call(page, 'renderCanvas', ['ep', 44, 7], 120_000)
    const shot = png(await page.screenshot({ clip: { x: 0, y: 0, width: 1920, height: 1080 } }))
    const codes = Buffer.from(answer.codes, 'base64')
    let differing = 0, largest = 0
    for (let i = 0; i < codes.length; i++) {
      const d = Math.abs(codes[i]! - shot.rgb[i]!)
      if (d) differing++
      largest = Math.max(largest, d)
    }
    writeResult('render-canvas.json', { ...answer, codes: undefined, size: [shot.width, shot.height], differing, largest })
    expect(answer.uncaptured).toEqual([])
    expect([shot.width, shot.height, answer.devicePixelRatio]).toEqual([1920, 1080, 1])
    expect(differing).toBe(0)
  })
})

// Steps 4 to 6: every output of the translation shots, by its uint16 and its codes; the outputs stored whole value by
// value: inside (frame n shows the pixel), filled (missing, neither bad nor a ghost), guarded; the map and the frame
// that filled each pixel. One run of a shot on an adapter serves the three.
const TRANSLATIONS: [string, number][] = [['ep', 348], ['ep', 205], ['ep', 44], ['ep', 227], ['ep', 40], ['ep', 45], ['ep', 498], ['ys', 177], ['ys', 1091], ['ys', 83], ['ys', 996]]
const ZOOMS: [string, number][] = [['ep', 247], ['ys', 178], ['ys', 175]]
type Run = Awaited<ReturnType<typeof runOf>>
const runs = new Map<string, Promise<Run>>()
const runOf = async (power: string, set: string, shot: number) => {
  const answer = await call(page, 'renderCase', [power as 'default', set, shot, true], 1_700_000)
  writeResult(`render-case-${set}-${shot}-${power}.json`, answer)
  return answer
}
const run = (power: string, set: string, shot: number) => {
  const key = `${power} ${set} ${shot}`
  if (!runs.has(key)) runs.set(key, runOf(power, set, shot))
  return runs.get(key)!
}

describe.for(POWERS)('a moved shot fed the reference\'s frames, on %s', (power) => {
  it.for(TRANSLATIONS)('%s %i: where frame n shows the output, every stored value is the reference\'s, the moved picture to the bit', { timeout: 1_800_000 }, async ([set, shot]) => {
    const r = await run(power, set, shot)
    expect(r.uncaptured).toEqual([])
    expect(r.details.length).toBeGreaterThan(0)
    expect(r.details.map((d) => d.differ.inside)).toEqual(r.details.map(() => 0))
    for (const d of r.details) if (d.moved !== undefined) expect(d.moved).toBe(0)
  })

  it.for(TRANSLATIONS)('%s %i: the fill: every missing value outside the guard is the reference\'s, from the same frame', { timeout: 1_800_000 }, async ([set, shot]) => {
    const r = await run(power, set, shot)
    expect(r.details.map((d) => [d.differ.filled, d.from, d.map.missing])).toEqual(r.details.map(() => [0, 0, 0]))
    for (const d of r.details) if (d.image !== undefined) expect(d.image).toBe(0)
  })

  it.for(TRANSLATIONS)('%s %i: the guard: every output equal by its hashes, the stored maps equal', { timeout: 1_800_000 }, async ([set, shot]) => {
    const r = await run(power, set, shot)
    expect(r.unequal).toEqual([])
    expect(r.codesUnequal).toEqual([])
    expect(r.details.map((d) => [d.differ.guarded, d.map.bad, d.map.ghost, d.map.fits])).toEqual(r.details.map(() => [0, 0, 0, 0]))
  })

  // class 2 (spec 7): positions and weights in float32 where the reference makes them in doubles
  it.for(ZOOMS)('%s %i: a zoom: every stored value within 2 units of 16 bits but where the map differs, at most 4 pixels of it', { timeout: 1_800_000 }, async ([set, shot]) => {
    const r = await run(power, set, shot)
    expect(r.uncaptured).toEqual([])
    expect(r.details.length).toBeGreaterThan(0)
    for (const d of r.details) {
      const map = d.map.missing + d.map.bad + d.map.ghost + d.map.fits
      expect(map).toBeLessThanOrEqual(4)
      if (!map) expect(d.over2).toBe(0)
    }
  })
})
