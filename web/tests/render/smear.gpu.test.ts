import type { Page } from 'playwright'

import { afterAll, beforeAll, expect, it } from 'vite-plus/test'

import { call, onBoth, openHarness } from '../rig.ts'

let page: Page, close: () => Promise<void>
beforeAll(async () => { ({ page, close } = await openHarness()) })
afterAll(async () => close?.())

onBoth('motion blur', (power) => {
  it('keeps both shutter endpoints inside the two visible samples', async () => {
    const r = await call(page, 'renderShutterEnds', [power])
    expect(r.uncaptured).toEqual([])
    expect(r.high).toBeGreaterThan(100)
    for (const code of r.ends) {
      expect(code).toBeGreaterThan(0)
      expect(code).toBeLessThan(r.high)
    }
    expect(r.ends[0]).toBe(r.ends[1])
  })

  it.for([
    ['light pan', { x: -30 }, 'light'],
    ['sphinx30 pan', { x: -30 }, 'sphinx30'],
    ['sphinx30 slanted pan', { x: 22, y: -13 }, 'sphinx30'],
    ['sphinx30 pan that turns back', { x: 40, y: 12, back: true }, 'sphinx30'],
    ['light fast pan', { x: 110 }, 'light'],
    ['sphinx30 fast pan', { x: 110 }, 'sphinx30'],
    ['sphinx30 wide tilt', { y: -360 }, 'sphinx30'],
    ['sphinx30 clipped diagonal', { x: 672, y: 504 }, 'sphinx30'],
    ['light clipped diagonal', { x: -840, y: 1120 }, 'light'],
    ['sphinx30 zoom', { zoom: 0.02 }, 'sphinx30'],
    ['sphinx30 turn', { turn: 0.02 }, 'sphinx30'],
    ['light all three', { x: 12, zoom: -0.01, turn: 0.01 }, 'light'],
    ['sphinx30 lean', { lean: 5e-6 }, 'sphinx30'],
  ] as const)('is the weighted mean light on the way of each pixel, also at the edge: %s', async ([, camera, blur]) => {
    const r = await call(page, 'renderSmear', [power, camera, blur], 120_000)
    expect(r.uncaptured).toEqual([])
    expect(r.off).toBeLessThan(0.05 * r.apart)
    expect(Math.max(r.most, r.edge)).toBeLessThan(0.07)
  })

  it.for([
    [{ x: -30 }, 'light'],
    [{ x: -30 }, 'sphinx30'],
    [{ zoom: 0.02, turn: 0.02 }, 'sphinx30'],
  ] as const)('neither adds nor takes light: %o (%s)', async ([camera, blur]) => {
    const { gives: [before, after] } = await call(page, 'renderSmear', [power, camera, blur, 24], 120_000)
    expect(after! / before!).toBeCloseTo(1, 2)
  })

  // The first two and the last two pictures of a shot of six drawings as well: there a drawing has no neighbour on one side.
  it.for([
    [{ step: 5 }, 0, 'sphinx30'], [{ step: 5 }, 0.4, 'sphinx30'], [{ step: 5 }, 2.4, 'light'], [{ step: 5 }, 2.4, 'sphinx30'],
    [{ step: 5 }, 4.6, 'sphinx30'], [{ step: 5 }, 5, 'sphinx30'], [{ step: 5, sideways: true }, 3, 'sphinx30'],
    [{ step: 0, zoom: 0.004 }, 2.6, 'sphinx30'], [{ step: 5, size: 2 / 3 }, 2.4, 'sphinx30'],
  ] as const)(
    'leaves a graphic that keeps its place sharp and nothing else, and takes nothing of it into the picture: %o at %d (%s)', async ([scene, t, blur]) => {
      const r = await call(page, 'renderSmearKept', [power, { fine: 2, ...scene }, t, blur], 120_000)
      expect(r.uncaptured).toEqual([])
      expect(r.picture).toBeGreaterThan(400_000)
      // as many as move without blur (kept.gpu.test.ts)
      expect(r.graphic).toBeLessThan(600)
      // Over so busy a picture one neighbour cannot tell every pixel that a stroke covers by half.
      expect(r.mixed).toBeLessThan(150)
      expect(r.stuck).toBeLessThan(11_000)
      expect(r.blind.graphic).toBeGreaterThan(2000)
      expect(r.protectedPixels).toBeGreaterThan(1000)
    })
})
