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
