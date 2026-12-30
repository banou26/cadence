import type { Page } from 'playwright'
import type { Scene } from './kept.ts'

import { afterAll, beforeAll, expect, it } from 'vite-plus/test'

import { BORDER } from '../../src/gate/moved.ts'
import { call, onBoth, openHarness } from '../rig.ts'

let page: Page, close: () => Promise<void>
beforeAll(async () => { ({ page, close } = await openHarness()) })
afterAll(async () => close?.())

onBoth('the gate border on consecutive outputs of a drawing', (power) => {
  it('matches the complete fill across refused, bare, kept and supplied edges', async () => {
    const r = await call(page, 'compareBorders', [power])
    expect(r.uncaptured).toEqual([])
    expect(r.different).toBe(0)
    expect(r.missing).toBeGreaterThan(r.bare)
    expect(r.bare).toBeGreaterThan(0)
    expect(r.filled).toBeGreaterThan(0)
    expect(r.refused[0]).toBeGreaterThan(0)
    expect(r.refused[1]).toBe(0)
    expect(r.refused[2]).toBeGreaterThan(0)
    expect(r.refused[3]).toBe(0)
    const [left, inward, narrow, corner, mixed] = r.zooms
    expect(left!.filled).toBeGreaterThan(0)
    expect(r.refused[6]).toBeGreaterThan(0)
    expect(inward).toEqual({ missing: 0, bare: 0, filled: 0 })
    expect(narrow!.missing).toBeGreaterThan(0)
    expect(narrow!.bare).toBe(0)
    expect(narrow!.filled).toBe(0)
    expect(r.refused[8]).toBe(0)
    expect(corner!.filled).toBeGreaterThan(0)
    expect(mixed!.filled).toBeGreaterThan(0)
    expect(mixed!.missing).toBeGreaterThan(mixed!.filled)
    expect(r.refused[10]).toBeGreaterThan(0)
  })
})

// A made-up scene whose right picture is known at every instant (kept.ts): text and black bars that keep their place
// over a picture that a camera carries by 2.5 px a frame each way, or by 5.
onBoth('a graphic that keeps its place over the moving picture', (power) => {
  const outputsOf = async (scene: Scene, ts: number[], zone = true) => {
    const r = await call(page, 'renderKept', [power, scene, ts, zone], 120_000)
    expect(r.uncaptured).toEqual([])
    // the gate counts what the picture doubts, and in one it would show it takes nothing else for a fault
    for (const { doubted, misled, gate } of r.outputs) {
      expect(misled).toBe(0)
      if (!gate) continue
      expect(gate.doubtMost).toBe(zone ? doubted : undefined)
      if (doubted <= BORDER) expect(Math.max(gate.stuckMost, gate.tornMost, gate.carriedMost)).toBeLessThanOrEqual(BORDER)
    }
    return r.outputs
  }

  it.for([
    [{}, [2.2, 2.4, 2.6, 2.8], 5000], [{ step: 5 }, [2.2, 2.4, 2.8], 5000], [{ zoom: 0.001 }, [2.2, 2.4, 2.8], 5000],
    [{ size: 2 / 3 }, [2.2, 2.4, 2.6, 2.8], 1500], [{ size: 4 / 9, step: 1.5 }, [2.2, 2.4, 2.6], 300], [{ size: 4 / 3 }, [2.4], 6000],
  ] as const)('stays, and a frame that shows it lends what it hid: %o', async ([scene, ts, lent]) => {
    for (const o of await outputsOf(scene, [...ts])) {
      expect(o.graphic).toBeLessThan(600)
      expect(o.wrong).toBeLessThanOrEqual(BORDER)
      expect(o.lent).toBeGreaterThan(lent)
    }
  })

  it('leaves the picture moving up to the frame\'s side, past which no neighbour shows it', async () => {
    for (const o of await outputsOf({}, [2.4, 2.6])) expect(o.side).toBeLessThan(45)
  })

  it('is told at the frame\'s side by what stays the same there: bars narrower than the camera\'s step', async () => {
    for (const o of await outputsOf({ sides: 8, step: 12, grain: 1, fine: 0.25 }, [2.4, 2.6])) expect(o.graphic).toBeLessThan(600)
  })

  it('is judged by the gate against the camera\'s move, also where a pixel stands', async () => {
    const [o] = await outputsOf({ step: 5 }, [2.4])
    expect(o!.gate!.stuckMost).toBeGreaterThan(BORDER)
  })

  it('is doubted at a whole instant too, where a camera on twos lies between two drawings', async () => {
    for (const o of await outputsOf({ twos: true }, [2, 3])) expect(o.doubted).toBeGreaterThan(BORDER)
  })

  it('is doubted under a zoom that fills the frame and moves too little for the other checks', async () => {
    const [o] = await outputsOf({ step: 0, zoom: 0.002, dark: [1, 3] }, [2.4])
    expect(o!.doubted).toBeGreaterThan(BORDER)
  })

  it('is doubted where the place it hides would change by over 16 codes', async () => {
    // Both neighbours are darker, so nobody lends, and they differ there by up to 30 or 34 codes. Half of that counts: 2 px of a step
    // of 5 are made, 1.5 of them beyond half a pixel, and a step counts as 3.
    const doubtAt = async (light: number) => (await outputsOf({ dark: [1, 3], step: 5, sideways: true, fine: 0.25, light }, [2.4]))[0]!.doubted
    expect(await doubtAt(0.82)).toBe(0)
    expect(await doubtAt(0.78)).toBeGreaterThan(BORDER)
  })

  it('is doubted only for the part of the move beyond half a pixel, up to which an edge beside itself does not show', async () => {
    const doubtAt = async (step: number) => (await outputsOf({ dark: [1, 3], step, sideways: true }, [2.4]))[0]!.doubted
    expect(await doubtAt(1.2)).toBe(0)
    expect(await doubtAt(3.5)).toBeGreaterThan(BORDER)
  })

  it('is doubted where the camera moves by over 24 pixels between two drawings, too far to tell what stands', async () => {
    const doubtAt = async (step: number) => (await outputsOf({ apart: 96, sideways: true, step }, [2.4]))[0]!.doubted
    expect(await doubtAt(23)).toBeLessThanOrEqual(BORDER)
    expect(await doubtAt(25)).toBeGreaterThan(BORDER)
  })

  it('is told from a finely drawn picture with grain by more than single pixels, which would doubt 93', async () => {
    const [o] = await outputsOf({ fine: 2, grain: 6, step: 4.5, sideways: true }, [2.4])
    expect(o!.doubted).toBeLessThan(50)
    const [less] = await outputsOf({ fine: 2, grain: 4 }, [2.4])
    expect(less!.wrong).toBeLessThanOrEqual(BORDER)
  })

  it.for([{ size: 4 / 3 }, { size: [9 / 16, 16 / 9] }] as const)('lends in a grainy picture larger than 1920 by 1080 either way as in the smaller one that the gate judges: %o', async ({ size }) => {
    const [o] = await outputsOf({ size, grain: 10 }, [2.4])
    expect(o!.lent).toBeGreaterThan(500)
    expect(o!.wrong).toBeLessThanOrEqual(BORDER)
  })

  it.for([1, 2 / 3])('shakes when the engine is not told of it, at %d of the size', async (size) => {
    const [o] = await outputsOf({ size }, [2.4], false)
    expect(o!.graphic).toBeGreaterThan(3500)
    expect(o!.wrong).toBeGreaterThan(BORDER)
    expect(o!.lent).toBe(0)
  })

  it('takes nothing from a frame of another brightness', async () => {
    // Frame 3 is dark. So frame 1 lends to frame 2, and nobody to frame 3.
    const [near, half, dark] = await outputsOf({ dark: [3] }, [2.2, 2.4, 2.8])
    for (const o of [near!, half!]) {
      expect(o.wrong).toBeLessThanOrEqual(BORDER)
      expect(o.lent).toBeGreaterThan(80_000)
    }
    expect(dark!.lent).toBe(0)
    // With both dark, nobody lends to frame 2, and the output is doubted where the picture changes.
    const [alone] = await outputsOf({ dark: [1, 3] }, [2.4])
    expect(alone!.lent).toBe(0)
    expect(alone!.doubted).toBeGreaterThan(BORDER)
    // In film grain a frame a little darker is told only over the whole zone: by single pixels it would lend 828.
    const [faint] = await outputsOf({ dark: [1, 3], light: 0.94, grain: 4 }, [2.4])
    expect(faint!.lent).toBe(0)
  })
})

onBoth('compact display edge pixels', (power) => {
  it.for([8, 10] as const)('matches every final pixel and guard word at depth %i', async depth => {
    const r = await call(page, 'compareDisplayEdges', [power, depth])
    expect(r.uncaptured).toEqual([])
    expect(r.frames).toBe(48)
    expect(r.pixels).toBe(48 * 128 * 96)
    expect(r.edges).toBe(44)
    expect(r.projections).toBe(12)
    expect(r.refused).toBeGreaterThan(0)
    expect(r.cleared).toBeGreaterThan(0)
    expect(r.firstWords).toBe(0)
    expect(r.flags).toBe(0)
    expect(r.refusals).toBe(0)
    expect(r.controls).toEqual(Array.from({ length: 5 }, (_, i) => Array.from({ length: 5 }, (_, j) => Number(i === j))))
    expect(r.unique).toBeGreaterThan(8)
    expect(r.failed).toEqual([])
    expect(r.different).toBe(0)
    expect(r.changedGuards).toBe(0)
  })
})
