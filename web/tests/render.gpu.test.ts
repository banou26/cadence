import { afterAll, beforeAll, describe, expect, it } from 'vite-plus/test'

import type { Page } from 'playwright'
import type { Scene } from './render/kept.ts'

import { existsSync } from 'node:fs'

import { BORDER } from '../src/gate/moved.ts'
import { png } from './png.ts'
import { caseOf, EDGE_SHOTS, haveCase, OWN_SHOTS } from './cases.ts'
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
  it('matches the gate’s output and canvas colour byte for byte in a single submit', async () => {
    const answer = await call(page, 'renderDirect', [power], 120_000)
    expect(answer).toEqual({ wrong: [], unique: 40, uncaptured: [] })
  })

  it('reads bilinear positions to the same float as the host along both axes', async () => {
    const answer = await call(page, 'renderPositions', [power], 120_000)
    expect(answer).toEqual({ wrong: 0, largest: 0, count: (1920 + 1080) * 512, uncaptured: [] })
  })

  it('projects the zoom grid at the reference positions with at least 99.8% of its weights exact', async () => {
    const r = await call(page, 'renderZoom', [power], 120_000)
    console.log('zoom grid', power, r)
    expect(r.uncaptured).toEqual([])
    expect([r.count, r.positions, r.bases]).toEqual([32768, 0, 0])
    expect(r.changed).toBeLessThanOrEqual(0.002 * 16 * r.count)
    expect(r.largest).toBeLessThanOrEqual(2 ** -24)
  })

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

// A made-up scene whose right picture is known at every instant (render/kept.ts): text and black bars that keep their place
// over a picture that a camera carries by 2.5 px a frame each way.
describe.for(POWERS)('a graphic that keeps its place over the moving picture, on %s', (power) => {
  const outputsOf = async (scene: Scene, ts: number[], zone = true) => {
    const r = await call(page, 'renderKept', [power, scene, ts, zone], 120_000)
    expect(r.uncaptured).toEqual([])
    // the gate counts what the picture doubts, and takes nothing else about the graphic for a fault
    for (const { doubted, gate } of r.outputs) {
      if (!gate) continue
      expect(gate.doubtMost).toBe(zone ? doubted : undefined)
      expect(Math.max(gate.stuckMost, gate.tornMost, gate.carriedMost)).toBeLessThanOrEqual(BORDER)
    }
    return r.outputs
  }

  it.for([
    [{}, [2.2, 2.4, 2.6, 2.8], 5000], [{ zoom: 0.001 }, [2.2, 2.4, 2.8], 5000], [{ size: 2 / 3 }, [2.2, 2.4, 2.6, 2.8], 1500],
  ] as const)('stays, and a frame that shows it lends what it hid: %o', async ([scene, ts, lent]) => {
    for (const o of await outputsOf(scene, [...ts])) {
      expect(o.graphic).toBeLessThan(800)
      expect(o.wrong).toBeLessThanOrEqual(BORDER)
      expect(o.lent).toBeGreaterThan(lent)
    }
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
// wi 826 (band1): the case the border repair was made for (Wistoria, a flash next door left a line along the band)
const TRANSLATIONS: [string, number][] = [['ep', 342], ['ep', 204], ['ep', 44], ['ep', 226], ['ep', 40], ['ep', 45], ['ep', 491], ['ys', 156], ['ys', 873], ['ys', 73], ['ys', 785], ['wi', 826]]
const ZOOMS: [string, number][] = [['ep', 246], ['ys', 157], ['ys', 154]]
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

describe.skipIf(!OWN_SHOTS.some(([set, n]) => haveCase(set, n))).for(POWERS)('the frame’s own edge, on %s', (power) => {
  it.for(OWN_SHOTS)('%s %i keeps the reference’s thin sides and passes the same picture checks', { timeout: 1_800_000 }, async ([set, shot]) => {
    const c = caseOf(set, shot)
    const r = await run(power, set, shot)
    expect(r.uncaptured).toEqual([])
    expect(r.outputs).toBe(c.outputs.length)
    expect(r.own).toEqual(c.outputs.map((o) => o.own))
    expect(r.details.length).toBeGreaterThan(0)
    if (!c.zoom) {
      expect(r.unequal).toEqual([])
      expect(r.codesUnequal).toEqual([])
    }
    for (const d of r.details) {
      const map = d.map.missing + d.map.bad + d.map.ghost + d.map.fits
      if (c.zoom && EDGE_SHOTS.some(([name, n]) => name === set && n === shot)) {
        expect([map, d.from, d.over2]).toEqual([0, 0, 0])
        expect(d.differ.inside).toBeLessThan(64)
      } else if (c.zoom) {
        expect(map).toBeLessThanOrEqual(4)
        expect(d.from).toBeLessThanOrEqual(4)
        if (!map) expect(d.over2).toBe(0)
      } else {
        expect([map, d.from, d.moved ?? 0, d.image ?? 0]).toEqual([0, 0, 0, 0])
      }
    }
  })
})

// follow1: the border's judging counts the ring it should (RING outer pixels of frame n along each side, those inside
// the frame tried): a ring of 7 left every case's outputs equal on the four cases tried, so its counts are held here, on
// outputs of wi 826 that refuse frames, every frame judged on every side, against the host's count from its positions
describe.for(POWERS)('the border\'s judging, on %s', (power) => {
  it.for([9, 21])('wi 826 output %i: per frame and side judged, the ring\'s pixels inside the frame as the host counts them', { timeout: 600_000 }, async (k) => {
    if (!existsSync(`${GOLDEN}/cases/wi/826/case.json`)) return
    const r = await call(page, 'renderTally', [power as 'default', 'wi', 826, k], 500_000)
    writeResult(`render-tally-wi-826-${k}-${power}.json`, r)
    expect(r.uncaptured).toEqual([])
    const separable = r.rows.filter((x) => x.host !== null)
    expect(separable.length).toBeGreaterThan(3)
    expect(separable.map((x) => x.card)).toEqual(separable.map((x) => x.host))
  })
})

// Class 3 (spec 7): the tab's own frames of ep 342 (HEVC, hardware decode) read by the frame source into the store, put
// right, through the engine, against the reference's frames and written outputs. The guard deciding otherwise: the guard
// on the tab's frames is the reference's own guard on those frames to the pixel (check-web1: stopA.py, 23 outputs, 0
// pixels, 0 values); against the reference's own frames the pixels that decide otherwise lie within the frames' own
// difference of the guard's threshold, so their count follows how many guard pixels an output has (ep 342: 33 of 420,
// 39 of 388, 44 and 59 of 1,267): at most 20 + 10% of the reference's guard pixels of the output.
describe.for(POWERS)('the tab\'s own frames, on %s', (power) => {
  it('ep 342: frames and outputs within spec 7\'s colour bounds, the guard deciding otherwise on at most 20 + 10% of the reference\'s guard pixels', { timeout: 900_000 }, async () => {
    const answer = await call(page, 'renderOwn', [power, 'ep', 342, 'ep-all', 'prefer-hardware'], 890_000)
    writeResult(`render-own-ep-342-${power}.json`, answer)
    expect(answer.uncaptured).toEqual([])
    expect(answer.refused).toBe(0)
    expect(answer.frames.mean.map((m, c) => m <= [0.6, 0.45, 0.6][c]!)).toEqual([true, true, true])
    expect(answer.perFrame.flatMap((p) => p.bias).every((b) => Math.abs(b) <= 0.5)).toBe(true)
    expect(answer.frames.over4).toBeLessThanOrEqual(0.004)
    expect(answer.outputs.mean.map((m, c) => m <= [0.9, 0.6, 0.9][c]!)).toEqual([true, true, true])
    expect(answer.outputs.over4).toBeLessThanOrEqual(0.005)
    // (a case that works the guard hard: since the border repair the reference guards at most 699 pixels of an output
    // here, 1,267 before it: the band it rewrote had been filled from a frame of another picture)
    expect(answer.guard.some((g) => g.theirs > 600)).toBe(true)
    for (const g of answer.guard) expect(g.differing).toBeLessThanOrEqual(20 + 0.1 * g.theirs)
  })
})

// The AMD part draws the owner's desktop: every submit there stays under about 100 ms. Timed by the page awaiting each
// submit (unawaited, the page's clock of a submit also holds the frame source's work started behind it in Chrome's GPU
// process: 164 to 236 ms for passes of 1 to 10 ms, check-web1), and each pass on the GPU's own clock under half that.
describe('the AMD part', () => {
  it('ep 45 from the tab\'s own frames: every submit under 100 ms by the page, every pass under 50 ms on the GPU\'s clock', { timeout: 900_000 }, async () => {
    const answer = await call(page, 'renderTime', ['low-power', 'ep', 45, 'ep-all', 'prefer-hardware', false, true], 890_000)
    writeResult('render-time-ep-45-low-power.json', answer)
    expect(answer.uncaptured).toEqual([])
    expect(answer.refused).toBe(0)
    expect(answer.longestGpu).toBeLessThan(50)
    expect(answer.longestSubmit).toBeLessThan(100)
  })
})
