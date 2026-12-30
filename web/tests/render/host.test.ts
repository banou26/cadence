/// <reference types="node" />
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it, vi } from 'vite-plus/test'

import type { Shot } from '../../src/record/index.ts'
import type { Rect } from '../../src/render/host.ts'

import { unnormalized } from '../../src/host.ts'
import * as host from '../../src/host.ts'
import * as motion from '../../src/record/track.ts'
import { instantsOf, stepOf } from '../../src/record/timeline.ts'
import { BLUR_MODES, FAR, innerOf, keptOf, type MotionBlur, MOST_STEPS, ownMask, planOf, positionsOf, rectOf, shotOf, sidesOf, smearOf, sourcePlan, sphinxWeight } from '../../src/render/host.ts'
import { units16 } from '../../src/source/host.ts'
import { parseShot } from '../../harness/record.ts'
import { bitsOf, caseOf, GOLDEN, haveCase, OWN_SHOTS, SHOTS, u8Of } from '../cases.ts'

// What the host makes for an output, against the golden cases (tools/record.py case): what frame n shows of a
// translation (its count of missing pixels), the fill's candidates (replayed on rectangles, they give the reference's
// frames and counts and what stays unfilled), the readings' frames, order, kind and `stands`. And a made-up shot of four
// tracks: the readings take any number.

const W = 1920, H = 1080
const area = (r: Rect) => (r[1] - r[0]) * (r[3] - r[2])
const step = stepOf([24000, 1001], [60000, 1001])

describe('display geometry of a checked shot', () => {
  const shot = (model: 'translation' | 'similarity'): Shot => ({
    first: 0, outputs: 10, frames: [0, 3], verdict: 'moved',
    moved: { tau: 0.01, lead: 0, tracks: [{
      model, size: [H, W], support: 1, frames: 4,
      matrices: Float64Array.from([0, 1, 2, 3].flatMap((i) => {
        const s = model === 'translation' ? 0 : i * 0.01
        return [1 + s, -s, 9 * i, s, 1 + s, -6 * i, 0, 0, 1]
      })),
    }] },
  })
  const point = (m: number[], x: number, y: number) => {
    const d = m[6]! * x + m[7]! * y + m[8]!
    return [(m[0]! * x + m[1]! * y + m[2]!) / d, (m[3]! * x + m[4]! * y + m[5]!) / d]
  }
  it.for(['translation', 'similarity'] as const)('maps %s to the same pixel centres on a different raster', (model) => {
    const original = shot(model)
    const reference = planOf(shotOf(original, 'own'), 1.4)
    for (const [width, height] of [[640, 480], [854, 478], [720, 1280], [3840, 2160]] as const) {
      const p = planOf(shotOf(original, 'own', { width, height }), 1.4)
      expect(p.n).toBe(reference.n)
      const check = (a: number[], b: number[]) => {
        for (const [x, y] of [[0, 0], [width - 1, 0], [0, height - 1], [width - 1, height - 1]] as const) {
          const expected = point(b, (x + 0.5) * W / width - 0.5, (y + 0.5) * H / height - 0.5)
          const got = point(a, x, y)
          expect(got[0]).toBeCloseTo((expected[0]! + 0.5) * width / W - 0.5, 8)
          expect(got[1]).toBeCloseTo((expected[1]! + 0.5) * height / H - 0.5, 8)
        }
      }
      check(p.lead.r, reference.lead.r)
      expect(p.candidates.length).toBeGreaterThan(0)
      for (const c of p.candidates) {
        const other = reference.candidates.find((v) => v.m === c.m)!
        check(c.move.r, other.move.r)
        check(c.judge.r, other.judge.r)
        if (model === 'translation') expect(c.positions?.xs.length).toBe(width)
      }
      p.readings.forEach((r, i) => check(r.a, reference.readings[i]!.a))
      expect(sourcePlan(1, { width, height }).rect).toEqual([0, width, 0, height])
    }
    expect(planOf(shotOf(original, 'own'), 1.4)).toEqual(reference)
  })
})

describe('a graphic kept in place: the frames that tell it from the picture', () => {
  const zone = new Uint32Array([5])
  const shot = (at: (n: number) => number[]) => shotOf({
    first: 0, outputs: 50, frames: [0, 19], verdict: 'moved',
    moved: { tau: 0.01, lead: 0, zone, tracks: [{ model: 'similarity', size: [H, W], support: 1, frames: 20, matrices: Float64Array.from(Array.from({ length: 20 }, (_, n) => at(n)).flat()) }] },
  }, 'own')
  const pan = (step: number, every = 1) => shot((n) => [1, 0, step * every * Math.floor(n / every), 0, 1, 0, 0, 0, 1])
  const besideOf = (s: ReturnType<typeof shot>, n: number) => keptOf(s, n)?.beside.map((b) => b.m)

  it('takes on each side the nearest frame a pixel or more further along, within six', () => {
    expect(besideOf(pan(1.01), 5)).toEqual([4, 6])
    expect(besideOf(pan(0.99), 5)).toEqual([3, 7])
    expect(besideOf(pan(0.17), 7)).toEqual([1, 13])
    expect(besideOf(pan(0.16), 7)).toBeUndefined()
    expect(besideOf(pan(0.17), 5)).toEqual([11])
    expect(besideOf(pan(0.17), 14)).toEqual([8])
    // a picture that moves every second frame: past the frame that shows it unmoved
    expect(besideOf(pan(1.01, 2), 4)).toEqual([3, 6])
    expect(besideOf(pan(1.01, 2), 5)).toEqual([3, 6])
    // a zoom moves the corners alone
    const zoom = shot((n) => { const s = 1 + 0.001 * n; return [s, 0, (1 - s) * W / 2, 0, s, (1 - s) * H / 2, 0, 0, 1] })
    expect(besideOf(zoom, 5)).toEqual([4, 6])
  })

  it('reads frame n in each neighbour, and moves each to the instant, the one on its side first', () => {
    const s = pan(2)
    for (const [t, order] of [[5.4, [6, 4]], [5.6, [5, 7]], [6, [5, 7]]] as const) {
      const { n, kept, lead } = planOf(s, t)
      expect(kept!.zone).toBe(zone)
      expect(kept!.beside.map((b) => b.m)).toEqual(order)
      for (const b of kept!.beside) {
        expect(b.judge.r[2]).toBeCloseTo(2 * (b.m - n), 9)
        expect(b.move!.r[2]).toBeCloseTo(lead.r[2]! + 2 * (b.m - n), 9)
      }
    }
  })

  it('is in every plan of a source frame or in none, and only with a graphic', () => {
    for (const s of [pan(0.17), pan(1.5), pan(0.1)]) {
      for (let n = 0; n < 20; n++) {
        const has = [-0.4, -0.2, 0, 0.2, 0.4].map((f) => !!planOf(s, n + f).kept)
        expect(has, `frame ${n}`).toEqual(has.map(() => !!keptOf(s, n)))
      }
    }
    expect(planOf({ ...pan(2), zone: undefined }, 5.4)).not.toHaveProperty('kept')
  })

  it('takes the frames that the checks took, whatever the size shown, and reads them on that raster', () => {
    const s = pan(0.6)
    for (const size of [{ width: 3840, height: 2160 }, { width: 1280, height: 720 }, { width: 854, height: 480 }]) {
      const shown = keptOf(shotOf({
        first: 0, outputs: 50, frames: [0, 19], verdict: 'moved', moved: { tau: 0.01, lead: 0, zone, tracks: s.tracks },
      }, 'own', size), 5)!
      expect(shown.beside.map((b) => b.m)).toEqual([3, 7])
      for (const b of shown.beside) expect(b.judge.r[2]).toBeCloseTo(0.6 * (b.m - 5) * size.width / W, 6)
    }
  })

  it('stands under motion blur by the frame that the picture itself goes by, at every time of a shot', () => {
    const s = pan(2)
    for (const [t, stands] of [[0, 16], [0.4, 16], [5, 1], [5.4, 16], [5.6, 1], [19, 1], [19.4, 1]] as const) {
      expect(smearOf(s, t, 'light')?.stands, `light at ${t}`).toBe(stands)
      expect(smearOf(s, t, 'sphinx30')?.stands, `sphinx30 at ${t}`).toBe(stands)
    }
    // Camera moves 0.5 px/frame across frame 5 (way = 0.364 >= 0.25) while staying within 0.9 px over 6 frames (no kept neighbour).
    const brief = shot((n) => [1, 0, n <= 5 ? 0 : Math.min(0.9, 0.5 * (n - 5)), 0, 1, 0, 0, 0, 1])
    expect(keptOf(brief, 5)).toBeUndefined()
    expect(smearOf(brief, 5.4, 'sphinx30')?.stands).toBe(0)
    expect(smearOf({ ...s, zone: undefined }, 5.4, 'light')?.stands).toBe(0)
  })
})

describe('motion blur: where each part of an open shutter had a pixel', () => {
  const shot = (at: (n: number) => number[], display?: { width: number, height: number }) => shotOf({
    first: 0, outputs: 50, frames: [0, 19], verdict: 'moved',
    moved: { tau: 0.01, lead: 0, tracks: [{ model: 'similarity', size: [H, W], support: 1, frames: 20, matrices: Float64Array.from(Array.from({ length: 20 }, (_, n) => at(n)).flat()) }] },
  }, 'own', display)
  const along = (x: (n: number) => number, display?: { width: number, height: number }) => shot((n) => [1, 0, x(n), 0, 1, 0, 0, 0, 1], display)
  // how far each part reads a pixel from its own place, sideways
  const ways = (s: ReturnType<typeof shot>, t: number, blur: MotionBlur, [x, y] = [960, 540]) =>
    smearOf(s, t, blur)?.steps.map((m) => (m[0]! * x + m[1]! * y + m[2]!) / (m[6]! * x + m[7]! * y + m[8]!) - x)
  const near = (got: number[] | undefined, want: number[]) => {
    expect(got?.length).toBe(want.length)
    got!.forEach((v, i) => expect(v).toBeCloseTo(want[i]!, 6))
  }

  it('uses flat 0.25 shutter for light and 0.7275 sphinx bell for sphinx30', () => {
    expect(BLUR_MODES).toEqual({ off: { open: 0, bell: false }, light: { open: 0.25, bell: false }, sphinx30: { open: 0.7275, bell: true } })
    expect(Object.isFrozen(BLUR_MODES)).toBe(true)
    const light = smearOf(along((n) => 14.4 * n), 7.4, 'light')!
    const positions = Array.from({ length: 8 }, (_, i) => 3.6 * (0.5 - (i + 0.5) / 8))
    near(light.steps.map((m) => m[2]!), positions)
    expect(light.weights).toEqual(Array(8).fill(1))
    near(ways(along((n) => -14.4 * n), 7.4, 'light'), positions.map((x) => -x))
    const sphinx = smearOf(along((n) => 10 * n), 7.4, 'sphinx30')!
    expect(sphinx.steps).toHaveLength(15)
    expect(sphinx.weights).toHaveLength(15)
    for (let count = 4; count <= MOST_STEPS; count++) {
      const track = along((n) => n * (count - 0.5) / (2 * 0.7275))
      const { weights } = smearOf(track, 7.4, 'sphinx30')!
      expect(weights).toHaveLength(count)
      expect(weights).toBe(smearOf(track, 7.6, 'sphinx30')!.weights)
      expect(Object.isFrozen(weights)).toBe(true)
      weights.forEach((w, k) => {
        const u = (k + 0.5) / count, x = Math.PI * 1.4302966531242027 * (2 * u - 1)
        const want = x === 0 ? 1 : 3 * (Math.sin(x) - x * Math.cos(x)) / (x * x * x)
        expect(w).toBeCloseTo(want, 12)
        expect(w).toBeGreaterThan(0)
        expect(w).toBeCloseTo(weights[count - 1 - k]!, 12)
      })
    }
    expect(sphinx.weights[7]!).toBeGreaterThan(sphinx.weights[0]! * 4)
    expect(sphinxWeight(0.5)).toBe(1)
    expect(sphinxWeight(0.5 + 1e-6)).toBeCloseTo(1, 9)
    expect(smearOf(along((n) => 200 * n), 7.4, 'light')!.steps.length).toBeGreaterThanOrEqual(100)
    expect(smearOf(along((n) => 200 * n), 7.4, 'sphinx30')!.steps).toHaveLength(MOST_STEPS)
  })

  it('takes two exact offsets from a translation curve without inverting each shutter sample', () => {
    const source = shot((n) => [1, 0, n * 27.3, 0, 1, n * n / 11, 0, 0, 1], { width: 2730, height: 1536 })
    const track = { ...source.tracks[0]!, model: 'translation' as const }
    const curve = motion.curveOf(track)
    const moved = { ...source, tracks: [track], curves: [curve] }
    for (const t of [-0.4, 7.61, 19.3]) {
      const now = motion.sample(track, t, curve, 1)
      const before = vi.spyOn(motion, 'inv3')
      const way = smearOf(moved, t, 'sphinx30')!
      const calls = before.mock.calls.length
      before.mockRestore()
      expect(calls).toBe(0)
      expect(way.steps.length).toBeGreaterThan(32)
      for (const [k, step] of way.steps.entries()) {
        const at = t + BLUR_MODES.sphinx30.open * ((k + 0.5) / way.steps.length - 0.5)
        const then = motion.sample(track, at, curve, 1)
        expect(step).toEqual(source.grid!.project(motion.mul(now, motion.inv3(then))))
      }
    }
  })

  it('goes by the lead, whichever of the tracks that is', () => {
    const still = along(() => 0), pan = along((n) => 14.4 * n)
    const both = { ...pan, lead: 1, tracks: [...still.tracks, ...pan.tracks], curves: [...still.curves, ...pan.curves] }
    near(ways(both, 7.4, 'light'), ways(pan, 7.4, 'light')!)
    near(ways(both, 7.4, 'sphinx30'), ways(pan, 7.4, 'sphinx30')!)
  })

  it('leaves a picture alone when off, at rest and where the way is under a quarter of a pixel', () => {
    expect(smearOf(along((n) => 20 * n), 7.4, 'off')).toBeUndefined()
    expect(smearOf(along(() => 5), 7.4, 'light')).toBeUndefined()
    expect(smearOf(along(() => 5), 7.4, 'sphinx30')).toBeUndefined()
    // 0.25 * 0.99 < 0.25; 0.25 * 1.04 = 0.26 >= 0.25
    expect(smearOf(along((n) => 0.99 * n), 7.4, 'light')).toBeUndefined()
    near(ways(along((n) => 1.04 * n), 7.4, 'light'), [0.0975, 0.0325, -0.0325, -0.0975])
    // 0.7275 * 0.34 < 0.25; 0.7275 * 0.36 > 0.25
    expect(smearOf(along((n) => 0.34 * n), 7.4, 'sphinx30')).toBeUndefined()
    expect(smearOf(along((n) => 0.36 * n), 7.4, 'sphinx30')!.steps).toHaveLength(4)
  })

  it('goes on past the first and the last drawing as the camera moved there', () => {
    const pan = along((n) => 14.4 * n)
    for (const blur of ['light', 'sphinx30'] as const) {
      for (const t of [-0.4, 0, 19, 19.4]) near(ways(pan, t, blur), ways(pan, 7.4, blur)!)
    }
  })

  it('stays where the camera rests in one part of the time and moves in the other', () => {
    const start = ways(along((n) => 16 * Math.max(0, n - 10)), 10, 'sphinx30')!, stop = ways(along((n) => 16 * Math.min(10, n)), 10, 'sphinx30')!
    const half = Math.floor(start.length / 2)
    expect(start.slice(0, half).every((v) => v === 0)).toBe(true)
    expect(start.at(-1)).toBeLessThan(-2)
    expect(stop.slice(-half).every((v) => v === 0)).toBe(true)
    expect(stop[0]).toBeGreaterThan(2)
  })

  it('has a part for each pixel also where the camera starts or stops within the time', () => {
    for (const x of [(n: number) => 24 * Math.max(0, n - 10), (n: number) => 24 * Math.min(10, n)]) for (const t of [9.8, 10.2]) {
      const parts = ways(along(x), t, 'sphinx30')!
      expect(Math.max(...parts.slice(1).map((v, k) => Math.abs(v - parts[k]!))), `at ${t}`).toBeLessThan(1.1)
    }
  })

  it('turns round with the camera: what comes before and after lies on the same side', () => {
    const turn = ways(along((n) => -16 * Math.abs(n - 10)), 10, 'sphinx30')!
    expect(Math.min(...turn)).toBeGreaterThanOrEqual(0)
    expect(turn[0]).toBeGreaterThan(2)
    near(turn, [...turn].reverse())
  })

  it('follows a zoom at every place, with a part for each pixel at the fastest corner', () => {
    // about the middle, by 1.5% a frame: ~12 px over 0.7275 frames at the farthest corner (hypot(960, 540) * 1.015^0.7275)
    const zoom = shot((n) => { const f = 1.015 ** n; return [f, 0, (1 - f) * 960, 0, f, (1 - f) * 540, 0, 0, 1] })
    const corner = ways(zoom, 7.4, 'sphinx30', [0, 0])!
    expect(corner.length).toBe(24)
    corner.forEach((v, i) => expect(v).toBeCloseTo(960 * (1 - 1.015 ** (0.7275 * (11.5 - i) / 24)), 1))
    expect(Math.max(...ways(zoom, 7.4, 'sphinx30')!.map(Math.abs))).toBeLessThan(1e-3)
  })

  it('covers the same places of a display of another size', () => {
    near(ways(along((n) => 14.4 * n, { width: 3840, height: 2160 }), 7.4, 'light'), Array.from({ length: 15 }, (_, k) => 7.2 * (0.5 - (k + 0.5) / 15)))
  })
})

// render._single's four maxima, visiting even the centre of the picture.
const fullMask = (a: number[], [h, w]: [number, number]) => {
  const max = [0, 0, 0, 0]
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const z = a[6]! * x + a[7]! * y + a[8]!
    const sx = (a[0]! * x + a[1]! * y + a[2]!) / z
    const sy = (a[3]! * x + a[4]! * y + a[5]!) / z
    const past = [-sx, sx - (w - 1), -sy, sy - (h - 1)]
    const deep = Math.max(...past)
    if (deep > 1e-6) {
      const side = past.indexOf(deep)
      max[side] = Math.max(max[side]!, deep)
    }
  }
  return max.reduce((bits, d, i) => d > 0 && d < 1.5 ? bits | (1 << i) : bits, 0)
}

describe('thin strips that keep the moved frame’s edge', () => {
  it('keeps only occupied sides strictly under 1.5 pixels, with the column first on a tie', () => {
    const shift = (x: number, y: number, size: [number, number] = [7, 9]) => ownMask([1, 0, x, 0, 1, y, 0, 0, 1], size)
    expect(shift(0, 0)).toBe(0)
    expect(shift(-1e-6, 0)).toBe(0)
    expect(shift(-1.000001e-6, 0)).toBe(1)
    expect(shift(-1.49, 1.49)).toBe(1 | 8)
    expect(shift(1.49, -1.49)).toBe(2 | 4)
    expect(shift(-1.5, 1.51)).toBe(0)
    expect(shift(-1.5 + 1e-10, -3)).toBe(1)
    expect(shift(4, 0.25)).toBe(8)
    expect(shift(1, 1, [1, 1])).toBe(2)
    expect(shift(-1, -1 - 1e-10, [1, 1])).toBe(4)
    expect(shift(-12, -1)).toBe(0)
  })

  it('checks a separable move along the visible centre lines without scanning the perimeter', () => {
    const a = [1.0001, 0, -0.125, 0, 1, 1.25, 0, 0, 1]
    const scale = a[0]!
    let reads = 0
    Object.defineProperty(a, '0', { get: () => { reads++; return scale } })
    expect(ownMask(a, [H, W])).toBe(1 | 2 | 8)
    expect(reads).toBeLessThan(32)
  })

  it('resolves a thin projected strip at a winning corner without walking the whole edge', () => {
    const a = [1, 0.001, -0.2, 0, 1, 0, 1e-13, 0, 1]
    let reads = 0
    Object.defineProperty(a, '0', { get: () => { reads++; return 1 } })
    expect(ownMask(a, [H, W])).toBe(1 | 2)
    expect(reads).toBeLessThan(32)
  })

  it('keeps the strict strip bounds and searches when the deepest corner loses to another side', () => {
    const z = 2 ** 53
    for (const [matrix, size, bits] of [
      [[0.5, 1, 0, 0, 0.5, 0, 0, 0, 1], [1.5, 2], 2],
      [[0.5, 0, 0, 1, 0.5, 0, 0, 0, 1], [2, 1.5], 8],
      [[1, 0.2, -1.6, 0, 1, -2, 0, 0, 1], [7, 9], 1],
      [[1, 0.001, -1.5, 0, 1, 0, 0, 0, 1], [7, 9], 0],
      [[1, 0.02, -1e-6, 0, 1, 0, 0, 0, 1], [7, 9], 2],
      [[1, 0.001, 0, 0, 1, 0, -0.01, 0.002, 1], [7, 9], 2 | 8],
      // At y=1 the denominator rounds down. The left edge reaches 1.5 only between the corner and midpoint.
      [[z, -1, 2 - 1.5 * z, 0, z, 0, 0, 1, z], [5, 9], 0],
    ] satisfies [number[], [number, number], number][]) {
      expect(fullMask(matrix, size)).toBe(bits)
      expect(ownMask(matrix, size)).toBe(bits)
    }
  })

  it('matches the full mask on small and reversed separable grids, including a hidden centre', () => {
    for (const size of [[1, 1], [2, 7], [13, 9], [18, 22]] as [number, number][]) {
      for (const scale of [-1, 0, 0.25, 1, 1.25, 2]) for (const x of [-8, -1.5, -1.49, 0, 0.3, 9]) {
        const a = [scale, 0, x, 0, scale, -x, 0, 0, 1]
        expect(ownMask(a, size)).toBe(fullMask(a, size))
      }
    }
  })

  it('finds a side visible only in the interior and a strip too deep only in the interior', () => {
    for (const [slope, offset, bits] of [[0.65, -1.95, 1], [0.4, -2, 0]] as const) {
      const a = [slope, 0, offset, 3, 10, -13, 0, 0, 1]
      expect(fullMask(a, [3, 3])).toBe(bits)
      expect(ownMask(a, [3, 3])).toBe(bits)
    }
  })

  it('a zoom entirely past one corner needs only the perimeter even when no inner rectangle exists', () => {
    const a = [1.002, -0.02, -2900, 0.001, 1.001, -5000, 1e-7, 1e-7, 1]
    expect(innerOf(a, [H, W])).toBeUndefined()
    let reads = 0
    const scale = a[0]!
    Object.defineProperty(a, '0', { get: () => { reads++; return scale } })
    expect(ownMask(a, [H, W])).toBe(0)
    expect(reads).toBeLessThanOrEqual(2 * (H + W) + 16)
  })

  it('agrees with a full scan on 1,000 zooms with turns, perspective and reversed axes', () => {
    let seed = 484149
    const random = () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 2 ** 32
    const masks = new Set<number>()
    let inner = 0
    for (let k = 0; k < 1000; k++) {
      const size: [number, number] = [9 + Math.floor(random() * 56), 9 + Math.floor(random() * 96)]
      const z = k % 2 ? 0.96 + random() * 0.08 : 0.2 + random() * 2.5
      const angle = (random() - 0.5) * (k % 5 ? 0.12 : 6)
      const c = z * Math.cos(angle), s = z * Math.sin(angle)
      const a = [c, -s, random() * 6 - 3, s, c, random() * 6 - 3, (random() - 0.5) * 0.0008, (random() - 0.5) * 0.0008, 1]
      if (innerOf(a, size)) inner++
      const bits = fullMask(a, size)
      masks.add(bits)
      expect(ownMask(a, size), `zoom ${k}`).toBe(bits)
    }
    expect(inner).toBeGreaterThan(0)
    expect(inner).toBeLessThan(1000)
    expect(masks.size).toBe(16)
    const pole = [0.125, 0.01, 0, 0, 1, -0.5, -0.17, 0, 1]
    expect(ownMask(pole, [12, 16])).toBe(fullMask(pole, [12, 16]))
  })
})

// render._fill on rectangles: per candidate in order, how many missing pixels it shows. All pixels between two edges of the
// rectangles are alike, so the frame is a few hundred pieces and not two million pixels.
const replay = (rect: Rect, candidates: { m: number, rect?: Rect }[]) => {
  const rects: Rect[] = [[0, W, 0, H], rect, ...candidates.map((c) => c.rect!)]
  const [xs, ys] = [0, 2].map((axis) => [...new Set(rects.flatMap((r) => r.slice(axis, axis + 2)))].sort((p, q) => p - q)) as [number[], number[]]
  let missing = ys.slice(1).flatMap((bottom, j) => xs.slice(1).map((right, i) => ({ x: xs[i]!, y: ys[j]!, size: (right - xs[i]!) * (bottom - ys[j]!) })))
  const sizeOf = (pieces: typeof missing) => pieces.reduce((sum, p) => sum + p.size, 0)
  const take = ([x0, x1, y0, y1]: Rect) => {
    const before = sizeOf(missing)
    missing = missing.filter(({ x, y }) => x < x0 || x >= x1 || y < y0 || y >= y1)
    return before - sizeOf(missing)
  }
  take(rect)
  const fill = candidates.map((c): [number, number] => [c.m, take(c.rect!)]).filter(([, took]) => took)
  return { fill, unfilled: sizeOf(missing) }
}

describe.skipIf(!OWN_SHOTS.some(([set, n]) => haveCase(set, n)))('the reference’s thin strips', () => {
  it.for(OWN_SHOTS)('%s %i keeps exactly the sides render.at kept at every output', { timeout: 120_000 }, ([set, number]) => {
    const c = caseOf(set, number)
    expect(c.fill).toBe('own')
    const s = shotOf(parseShot(c.record), c.fill)
    const ts = instantsOf(c.frames[0], c.record.first, c.record.outputs, step)
    expect(ts.map((t) => planOf(s, t).own)).toEqual(c.outputs.map((o) => o.own))
  })
})

describe.skipIf(!GOLDEN)('the host\'s plan of every output of the golden shots', () => {
  it.for(SHOTS.filter(([set, shot]) => haveCase(set, shot)))('%s %i: what frame n shows, the fill\'s candidates, the readings', { timeout: 600_000 }, ([set, number]) => {
    const c = caseOf(set, number)
    const shot = parseShot(c.record)
    const s = shotOf(shot)
    const ts = instantsOf(c.frames[0], shot.first, shot.outputs, step)
    const stands = u8Of(set, number, 'stands.u8')
    let at = 0
    c.outputs.forEach((o, k) => {
      const plan = planOf(s, ts[k]!)
      expect([plan.n, plan.other ?? null]).toEqual([o.n, o.other])
      expect(plan.lead.translation).toBe(o.translation)
      if (o.translation) {
        expect([plan.lead.y.base, plan.lead.y.whole, plan.lead.x.base, plan.lead.x.whole]).toEqual([o.y!.base, o.y!.whole, o.x!.base, o.x!.whole])
        if (s.tracks[s.lead]!.model === 'translation') expect(bitsOf(plan.lead.x.frac)).toBe(bitsOf(o.x!.frac))
        else expect(Math.abs(plan.lead.x.frac - o.x!.frac)).toBeLessThanOrEqual(1e-11)
      }
      if (plan.rect) expect(W * H - area(plan.rect)).toBe(o.missing)
      // (since the border repair a frame may be refused on a side, which the card judges: the replay holds where none is)
      if (plan.rect && !o.refused?.length) {
        const { fill, unfilled } = replay(plan.rect, plan.candidates)
        expect(fill).toEqual(o.fill)
        expect(unfilled).toBe(o.unfilled)
        // the pruned list fills as the whole one does
        expect(replay(plan.rect, planOf(s, ts[k]!, true).candidates)).toEqual({ fill, unfilled })
      }
      expect(plan.readings.length).toBe(c.readings[k])
      for (const r of plan.readings) {
        expect(r.stands).toBe(stands[at++] === 1)
        expect(r.kind).toBe(r.frame === o.n ? 'own' : r.stands ? 'stands' : 'carried')
      }
    })
    expect(at).toBe(stands.length)
  })
})

it('marks outside samples before rounding while keeping both half-pixel edges and valid zeros', () => {
  for (const shift of [-1.5, -0.500000001, -0.5, -0.499999999, 0, 0.499999999, 0.5, 0.500000001, 1.5]) {
    const { xs, ys } = positionsOf([1, 0, shift, 0, 1, -shift, 0, 0, 1], [5, 9])
    const wanted = (at: number, size: number) => at < -0.5 || at > size - 0.5 ? -1 : unnormalized(at, size)
    expect([...xs]).toEqual(Array.from({ length: 9 }, (_, x) => wanted(x + shift, 9)))
    expect([...ys]).toEqual(Array.from({ length: 5 }, (_, y) => wanted(y - shift, 5)))
  }
})

it('reads the axis coefficients once and keeps the exact sampled positions', () => {
  const values = [1, 0, -0.5000000001, 0, 1.02, 1.5, 0, 0, 1]
  for (const z of [1, 1.25]) {
    let reads = 0
    const a = values.slice()
    Object.defineProperty(a, '8', { get: () => { reads++; return z } })
    const { xs, ys } = positionsOf(a, [H, W])
    const expected = (s: number, n: number) => s >= -0.5 && s <= n - 0.5 ? unnormalized(s, n) : -1
    expect(xs).toEqual(Float32Array.from({ length: W }, (_, i) => expected((i + a[2]!) / z, W)))
    expect(ys).toEqual(Float32Array.from({ length: H }, (_, i) => expected((1.02 * i + 1.5) / z, H)))
    expect(reads).toBeLessThan(4)
  }
})

it('uses each translated axis as its own float32 scratch and preserves the half-pixel endpoints', () => {
  const project = host.unnormalized
  using scalar = vi.spyOn(host, 'unnormalized')
  // At 95.94999428093428 a rounded reciprocal of W - 1 changes the first sample by seven float32 steps.
  for (const d of [-1921, -1.5000000001, -0.5, -0, 1e-9, 0.4999999999999, 0.5, 1.5000000001, 95.94999428093428, 1921]) {
    const p = positionsOf([1, 0, d, 0, 1, -d, 0, 0, 1], [H, W])
    for (const [axis, shift] of [[p.xs, d], [p.ys, -d]] as const) {
      const n = axis.length
      const expected = Float32Array.from({ length: n }, (_, k) =>
        k + shift < -0.5 || k + shift > n - 0.5 ? -1 : project(k + shift, n))
      expect(new Uint32Array(axis.buffer, axis.byteOffset, n)).toEqual(new Uint32Array(expected.buffer))
    }
  }
  expect(scalar.mock.calls.length).toBe(0)
  positionsOf([1, 0, 0, 0, 1.0000000001, 0, 0, 0, 1], [H, W])
  expect(scalar).toHaveBeenCalledTimes(H)
})

it('clamps only the fractional endpoints and rounds once between the two float32 stores', () => {
  using round = vi.spyOn(host, 'f32')
  const size: [number, number] = [9, 17]
  const p = positionsOf([1, 0, -0.5, 0, 1, 0.5, 0, 0, 1], size)
  expect(round.mock.calls.length).toBe(24)
  expect(p.xs[0]).toBe(0)
  expect(p.ys.at(-1)).toBe(8)
  expect(p.xs[1]).toBe(0.5)
  expect(p.ys[7]).toBe(7.5)
})

it('uses only the borrowed range for positions and sides and leaves ordinary results independent', () => {
  const m = [1.1, 0, -0.5, 0, 0.97, 2.25, 0, 0, 1.01], size: [number, number] = [7, 11]
  const owned = positionsOf(m, size), sides = sidesOf(m, size)
  const out = new Float32Array(80).fill(1234)
  const p = positionsOf(m, size, out.subarray(2))
  const edge = sidesOf(m, size, out.subarray(22))
  expect(p).toEqual(owned)
  expect(edge).toEqual(sides)
  expect([p.xs, p.ys, edge.x, edge.y].every((v) => v.buffer === out.buffer)).toBe(true)
  expect(owned.xs.buffer).not.toBe(owned.ys.buffer)
  expect(sides.x.buffer).not.toBe(sides.y.buffer)
  expect([...out.slice(0, 2), ...out.slice(20, 22), ...out.slice(76)]).toEqual(Array(8).fill(1234))
  expect(() => positionsOf(m, size, out.subarray(0, 17))).toThrow('position storage')
  expect(() => sidesOf(m, size, out.subarray(0, 53))).toThrow('side storage')
})

it('keeps every border candidate within reach in order, including exact ties and both ends', () => {
  const frames = 80
  const matrices = Array.from({ length: frames }, (_, n) => [1, 0, 3 * n, 0, 1, 0, 0, 0, 1]).flat()
  const s = shotOf(parseShot({
    frames: [0, frames - 1], first: 0, outputs: frames * 2.5, verdict: 'moved',
    moved: { tau: 0.01, lead: 0, tracks: [{ model: 'translation', support: 1, matrices }] },
  }))
  for (const t of [-0.4, 0, 11.5, 12, 39.999999, 40, 40.000001, 40.5, 67, 79, 79.4]) {
    const plan = planOf(s, t, true)
    const all = Array.from({ length: frames }, (_, n) => n).filter((n) => n !== plan.n && Math.abs(n - t) <= FAR)
    expect(plan.candidates.map((c) => c.m)).toEqual(all.sort((a, b) => Math.abs(a - t) - Math.abs(b - t)))
  }
})

describe('a made-up shot of four tracks', () => {
  const frames = 10
  const translation = (dx: number, dy: number) => Array.from({ length: frames }, (_, n) => [1, 0, dx * n, 0, 1, dy * n, 0, 0, 1]).flat()
  const shot = parseShot({
    frames: [0, frames - 1], first: 0, outputs: 25, verdict: 'moved',
    moved: {
      tau: 3 / 255, lead: 1, tracks: [
        { model: 'identity', support: 0.01 },
        { model: 'translation', support: 0.5, matrices: translation(7.25, 0.5) },
        { model: 'translation', support: 0.1, matrices: translation(-3, 0) },
        { model: 'translation', support: 0.05, matrices: translation(0.75, -2.5) },
      ],
    },
  })
  const s = shotOf(shot)

  it('a diagonal pan keeps the thin top strip only when the shot asks for own fill', () => {
    expect(planOf(s, 4.4).own).toBe(0)
    expect(planOf(shotOf(shot, 'own'), 4.4).own).toBe(4)
    expect(planOf(shotOf(shot, 'own'), 4).own).toBe(0)
  })

  it('a frame seen only within half a pixel is kept to measure the gap, but cannot supply a pixel', () => {
    const matrices = translation(4.25, 0)
    matrices[9 * 9 + 2] = 0.35
    const pan = shotOf(parseShot({
      frames: [0, 9], first: 0, outputs: 25, verdict: 'moved',
      moved: { tau: 0, lead: 0, tracks: [{ model: 'translation', support: 1, matrices }] },
    }), 'own')
    const play = planOf(pan, 0.4), measure = planOf({ ...pan, measureEdge: true }, 0.4)
    expect(play.rect).toEqual([2, W, 0, H])
    expect(play.candidates.map((c) => c.m)).not.toContain(9)
    const c = measure.candidates.find((c) => c.m === 9)
    expect(c?.rect).toEqual(play.rect)
    expect(c?.reach).toEqual([1, W, 0, H])
    expect(measure.measureEdge).toBe(true)
    expect(play.candidates.every((c) => c.reach === undefined)).toBe(true)
  })

  it('the extra half pixel includes the tolerance of render.shows, even below a float32 step', () => {
    const reach = (d: number) => rectOf([1, 0, d, 0, 1, -d, 0, 0, 1], [H, W], 0.5)
    expect(reach(0.500001 - 1e-10)).toEqual([0, W, 0, H])
    expect(reach(0.500001 + 1e-10)).toEqual([0, W - 1, 1, H])
    expect(reach(-2.500001 + 1e-10)).toEqual([2, W, 0, H - 2])
    expect(reach(-2.500001 - 1e-10)).toEqual([3, W, 0, H - 3])
  })

  it('an output between frames reads both frames under each of the four tracks, in the record\'s order', () => {
    const plan = planOf(s, 4.4)
    expect(plan.readings.map((r) => [r.frame, r.track])).toEqual([[4, 0], [4, 1], [4, 2], [4, 3], [5, 0], [5, 1], [5, 2], [5, 3]])
    expect(plan.readings.map((r) => r.kind)).toEqual(['own', 'own', 'own', 'own', 'stands', 'carried', 'carried', 'carried'])
  })

  it('shares the lead move and only reuses exact identity positions', () => {
    const a = planOf(s, 4.4), b = planOf(s, 5)
    const identity = a.readings[0]!.positions
    expect(a.readings[1]!.move).toBe(a.lead)
    expect(a.readings[4]!.positions).toBe(identity)
    expect(b.readings[1]!.positions).toBe(identity)
    const near = planOf(s, 5 + 1e-7).readings[1]!
    expect(near.stands).toBe(true)
    expect(near.positions).not.toBe(identity)
    expect(near.positions!.xs).not.toEqual(identity!.xs)
  })

  it('retains every zoom layer and only certifies projections clear of every edge', () => {
    const plan = (dx: number, dy: number, q = 0, scale = 0.99, live = true) => {
      const track = { ...s.tracks[1]!, matrices: Float64Array.from(translation(0, 0)) }
      const curves = [motion.curveOf(track)]
      track.matrices.set([scale, 1e-6, dx, 0, scale, dy, q, 0, 1], 4 * 9)
      return planOf({ ...s, lead: 0, tracks: [track], curves, fill: 'own', readingsOnly: true, measureEdge: live }, 4.4, false, 5)
    }
    const full = plan(9, 5, 1e-7), display = plan(9, 5, 1e-7, 0.99, false)
    expect(full.rect).toEqual([0, W, 0, H])
    expect(full.inner).toBeUndefined()
    expect(full.lead.translation).toBe(false)
    expect(full.lead).toEqual(display.lead)
    expect(full.readings).toEqual(display.readings)
    expect(full.candidates).toEqual([])
    expect(full.borderHistory?.map(c => c.m)).toEqual(display.candidates.map(c => c.m))
    expect(display.rect).toBeUndefined()
    for (const p of [plan(0.009, 5), plan(9, 0.009), plan(9, 5, -5e-6), plan(9, 5, 6e-6), plan(500, 250, 0, 0.5)]) {
      expect(p.rect).toBeUndefined()
      expect(p.inner).toBeDefined()
    }
    for (const [x, y, mask] of [[-3, 5, 1], [22, 5, 2], [9, -2, 4], [9, 14, 8], [-3, -2, 5]] as const) {
      const p = plan(x, y)
      expect(p.projectedSides).toBe(mask)
      expect(p.candidates).toHaveLength(9)
    }
    const own = plan(-0.25, 5)
    expect(own.own).toBe(1)
    expect(own.candidates).toEqual([])
    expect(own.borderHistory).toEqual(full.borderHistory)
    const mixed = plan(-1.25, -2)
    expect(mixed.projectedSides).toBe(5)
    expect(mixed.own).toBe(1)
    expect(mixed.candidates).toHaveLength(9)
    expect(mixed.borderHistory).toBeUndefined()
    expect(plan(0.009, 5).projectedSides).toBe(1)
    expect(plan(9, 5, 6e-6).projectedSides).toBeUndefined()
    expect(plan(500, 250, 0, 0.5).projectedSides).toBeUndefined()
    expect(display.projectedSides).toBeUndefined()
  })

  it('still inverts an inward projection with no candidate frames', () => {
    const track: motion.Track = { ...s.tracks[1]!, frames: 1, size: [32, 32], matrices: Float64Array.from(motion.IDENTITY) }
    const curves = [motion.curveOf(track)]
    track.matrices!.set([0.75, 1e-6, 2, 0, 0, 5, 0, 0, 1])
    const shot = { ...s, count: 1, lead: 0, tracks: [track], curves, readingsOnly: true, measureEdge: true }
    expect(() => planOf(shot, 0, false, 1)).toThrow('singular matrix')
  })

  it('proves a roundoff-sized projection fully visible only for a live edge check', () => {
    const plan = (xy: number, q = 0, measured = true, inspect = false) => {
      const track = { ...s.tracks[1]!, matrices: Float64Array.from(translation(0, 0)) }
      const curves = [motion.curveOf(track)]
      track.matrices[4 * 9 + 1] = xy
      track.matrices[4 * 9 + 6] = q
      return planOf({ ...s, lead: 0, tracks: [track], curves, readingsOnly: true, measureEdge: measured }, 4.4, inspect, 5)
    }
    const live = plan(1e-15), display = plan(1e-15, 0, false)
    expect(live.rect).toEqual([0, W, 0, H])
    expect(live.inner).toBeUndefined()
    expect(live.lead).toEqual(display.lead)
    expect(live.readings).toEqual(display.readings)
    expect(live.candidates).toEqual([])
    expect(live.borderHistory?.map(c => c.m)).toEqual([5, 3, 6, 2, 7, 1, 8, 0, 9])
    expect(display.rect).toBeUndefined()
    expect(plan(1e-15, 0, true, true).candidates).toHaveLength(9)
    // Both moves qualify as still translations, yet miss a pixel at the right edge.
    for (const exposed of [plan(1e-9), plan(0, -1e-12)]) {
      expect(exposed.lead.translation).toBe(true)
      expect(exposed.rect).toBeUndefined()
      expect(exposed.candidates).toHaveLength(9)
    }
  })

  it('defers single-use axes only in live checks and keeps existing cached candidates and exact identities', () => {
    const live = { ...s, readingsOnly: true }
    const first = planOf(live, 4.1, false, 4), last = planOf(live, 4.4, false, 5)
    const shared = first.candidates.find((c) => c.m === 5)!
    expect(shared.positions).toBeDefined()
    expect(last.candidates.find((c) => c.m === 5)!.positions).toBe(shared.positions)
    expect(last.readings[0]!.positions).toBe(first.readings[0]!.positions)
    expect(last.readings[0]!.positions).toBeDefined()
    expect(last.readings[1]!.positionMatrix).toEqual(last.readings[1]!.a)
    expect(last.sideMatrix).toEqual(last.readings[1]!.a)
    expect(planOf(live, 4.4, true, 5)).toEqual(planOf(s, 4.4, true))
    expect(planOf(live, 4.4)).toEqual(planOf(s, 4.4))
    expect(planOf(s, 4.4, false, 5)).toEqual(planOf(s, 4.4))
  })

  it('past the shot\'s end it reads the last frame alone, and the lead moves on at its speed', () => {
    const plan = planOf(s, frames - 1 + 0.4)
    expect(plan.readings.map((r) => r.frame)).toEqual([9, 9, 9, 9])
    expect(plan.lead.x.d).toBeCloseTo(-0.4 * 7.25, 12)
  })

  it('the border repair (band1): every frame within FAR tried, nearest first, kept unless frame n shows all it shows; each judged by M(m) M(n)^-1', () => {
    const plan = planOf(s, 4.4)
    // t 4.4, n 4: the frames of the shot but n, nearest first (the lead pans 7.25 px a frame: what the frames before n
    // show, frame n shows; the keepAll list has them in order)
    expect(plan.candidates.map((c) => c.m)).toEqual([5, 6, 7, 8, 9])
    expect(planOf(s, 4.4, true).candidates.map((c) => c.m)).toEqual([5, 3, 6, 2, 7, 1, 8, 0, 9])
    // two frames equally near the instant: the lower first (render._fill's (|m - t|, m)); at 24 to 60 fps an instant is
    // never half way between frames, so only a made-up one shows it (follow1: the order reversed on ties stayed green)
    expect(planOf(s, 4.5, true).candidates.map((c) => c.m)).toEqual([4, 3, 6, 2, 7, 1, 8, 0, 9])
    for (const c of plan.candidates) {
      expect([c.judge.r[2], c.judge.r[5]]).toEqual([7.25 * (c.m - 4), 0.5 * (c.m - 4)])
      expect(c.positions?.xs.length).toBe(W)
    }
    // a candidate inside an earlier one's rectangle is kept (that one may be refused); inside frame n's, dropped
    const still = shotOf(parseShot({ frames: [0, 2], first: 0, outputs: 7, verdict: 'moved', moved: { tau: 0, lead: 0, tracks: [{ model: 'translation', support: 1, matrices: [1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 2, 0, 1, 0, 0, 0, 1, 1, 0, 2.5, 0, 1, 0, 0, 0, 1].flat() }] } }))
    expect(planOf(still, 0.4).candidates.map((c) => c.m)).toEqual([1, 2])
  })

  it('the side of a bare pixel: the largest of -sx, sx - (w - 1), -sy, sy - (h - 1), the first on a tie, as doubles', () => {
    // a move 2.5 px left and 2.5 px down: columns past the right edge, rows past the top; on the corner's diagonal a tie
    const a = [1, 0, 2.5, 0, 1, -2.5, 0, 0, 1]
    const { x, y } = sidesOf(a, [H, W])
    const sideAt = (px: number, py: number) => {
      const [xh, xl, xs] = [x[3 * px]!, x[3 * px + 1]!, x[3 * px + 2]!], [yh, yl, ys] = [y[3 * py]!, y[3 * py + 1]!, y[3 * py + 2]!]
      return xh > yh || (xh === yh && xl >= yl) ? xs : ys
    }
    const truth = (px: number, py: number) => {
      const sx = px + 2.5, sy = py - 2.5
      const past = [-sx, sx - (W - 1), -sy, sy - (H - 1)]
      return past.indexOf(Math.max(...past))
    }
    for (const [px, py] of [[W - 1, 0], [W - 2, 1], [W - 3, 0], [W - 1, 2], [W - 1, 500], [900, 0], [W - 2, 0], [W - 1, 1]]) expect(sideAt(px!, py!)).toBe(truth(px!, py!))
    // the tie on the diagonal goes to the column's side (right comes before top)
    expect(sideAt(W - 2, 1)).toBe(1)
    // a past beyond float32's precision is still ordered: hi equal, lo apart
    const fine = sidesOf([1, 0, 1 + 1e-9, 0, 1, -(1 + 0.5e-9), 0, 0, 1], [H, W])
    expect(fine.x[3 * (W - 1)]).toBe(fine.y[0])
    expect(fine.x[3 * (W - 1) + 1]! > fine.y[1]!).toBe(true)
  })

  it('a zoom\'s inner rectangle (band1): every pixel of it shown by the lead, 2 px clear of its quad; none for a rectangle', () => {
    // 2% bigger about a point off the centre, a little turned: the lead reads output p at a p
    const c = Math.cos(0.01), sn = Math.sin(0.01)
    const a = [1.02 * c, -1.02 * sn, -15.3, 1.02 * sn, 1.02 * c, -8.7, 1e-6, -2e-6, 1]
    const r = innerOf(a, [H, W])!
    const at = (x: number, y: number): [number, number] => { const z = a[6]! * x + a[7]! * y + a[8]!; return [(a[0]! * x + a[1]! * y + a[2]!) / z, (a[3]! * x + a[4]! * y + a[5]!) / z] }
    let least = Infinity
    for (const y of [r[2], r[3] - 1]) for (let x = r[0]; x < r[1]; x++) { const [sx, sy] = at(x, y); least = Math.min(least, sx, sy, W - 1 - sx, H - 1 - sy) }
    for (const x of [r[0], r[1] - 1]) for (let y = r[2]; y < r[3]; y++) { const [sx, sy] = at(x, y); least = Math.min(least, sx, sy, W - 1 - sx, H - 1 - sy) }
    expect(least).toBeGreaterThan(1.5)
    // and it is most of the frame: the passes visit a band
    expect((r[1] - r[0]) * (r[3] - r[2])).toBeGreaterThan(0.9 * W * H)
  })

  it('a zoom\'s inner rectangle never holds a bare pixel (follow1): zooms out that bare a wide band, with pans, turns and perspective', () => {
    // a small generator of its own (no seed from the clock): the same 400 leads every run
    let x = 12345
    const rand = () => (x = (x * 1103515245 + 12345) % 2147483648) / 2147483648
    let made = 0
    for (let k = 0; k < 400; k++) {
      const z = 0.6 + 0.8 * rand(), turn = (rand() - 0.5) * 0.2, c = Math.cos(turn) * z, sn = Math.sin(turn) * z
      const a = [c, -sn, (rand() - 0.5) * 600, sn, c, (rand() - 0.5) * 400, (rand() - 0.5) * 4e-5, (rand() - 0.5) * 4e-5, 1]
      const r = innerOf(a, [H, W])
      if (!r) continue
      made++
      // the rectangle's outer pixels (its inside follows: the quad is convex) read frame n 1.5 px or more inside its centres
      const at = (px: number, py: number) => { const w = a[6]! * px + a[7]! * py + a[8]!; return [(a[0]! * px + a[1]! * py + a[2]!) / w, (a[3]! * px + a[4]! * py + a[5]!) / w] as const }
      let least = Infinity
      for (const py of [r[2], r[3] - 1]) for (let px = r[0]; px < r[1]; px++) { const [sx, sy] = at(px, py); least = Math.min(least, sx, sy, W - 1 - sx, H - 1 - sy) }
      for (const px of [r[0], r[1] - 1]) for (let py = r[2]; py < r[3]; py++) { const [sx, sy] = at(px, py); least = Math.min(least, sx, sy, W - 1 - sx, H - 1 - sy) }
      expect(least).toBeGreaterThan(1.5)
    }
    expect(made).toBeGreaterThan(300)
  })

  it('the lead\'s rectangle: a shift of a tenth of a pixel makes a whole column missing, 1e-6 does not', () => {
    expect(rectOf([1, 0, 0.1, 0, 1, 0, 0, 0, 1], [H, W])).toEqual([0, W - 1, 0, H])
    expect(rectOf([1, 0, -1e-7, 0, 1, 1e-7, 0, 0, 1], [H, W])).toEqual([0, W, 0, H])
    expect(rectOf([1, 0, -2.5, 0, 1, 3, 0, 0, 1], [H, W])).toEqual([3, W, 0, H - 3])
  })

  it('finds the same visible rectangle as testing every centre, including reversed and empty spans', () => {
    const h = 11, w = 17
    for (const scale of [-2.1, -1, 0, 0.7, 1, 1.5]) for (const d of [-20, -1.5, 0, 0.500001, 5, 16, 24]) {
      for (const reach of [0, 0.5]) {
        const e = 1e-6 + reach
        const xs = [], ys = []
        for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
          const u = scale * x + d, v = scale * y + d / 2
          if (u >= -e && u <= w - 1 + e && v >= -e && v <= h - 1 + e) {
            xs.push(x)
            ys.push(y)
          }
        }
        const want = xs.length ? [Math.min(...xs), Math.max(...xs) + 1, Math.min(...ys), Math.max(...ys) + 1] : [0, 0, 0, 0]
        expect(rectOf([scale, 0, d, 0, scale, d / 2, 0, 0, 1], [h, w], reach)).toEqual(want)
      }
    }
  })

  it('reuses cached judge moves and positions across outputs of the same source frame and refreshes on the next frame', () => {
    const a = planOf(s, 4.2, true)
    const b = planOf(s, 4.4, true)
    const fresh = planOf(shotOf(shot), 4.4, true)
    for (const ca of a.candidates) {
      const cb = b.candidates.find((c) => c.m === ca.m)!
      const cf = fresh.candidates.find((c) => c.m === ca.m)!
      expect(cb.judge).toBe(ca.judge)
      expect(cb.positions).toBe(ca.positions)
      expect(cb.judge).toEqual(cf.judge)
      expect(cb.positions).toEqual(cf.positions)
    }
    const next = planOf(s, 5.4, true)
    const c6a = a.candidates.find((c) => c.m === 6)!
    const c6n = next.candidates.find((c) => c.m === 6)!
    expect(c6n.judge).not.toBe(c6a.judge)
    expect(c6n.judge.r[2]).toBeCloseTo(7.25, 12)
  })
})

describe.skipIf(!GOLDEN)('the reference\'s table of to_float', () => {
  // torch divides a float32 tensor by a scalar as a multiply by the scalar's float32 reciprocal: the table is that, not
  // the quotient rounded
  it('is f32(u) times f32(1 / 65535) for every uint16, which is the rounded quotient on most but not all', () => {
    const b = readFileSync(join(GOLDEN, 'to_float.f32'))
    const table = new Float32Array(b.buffer, b.byteOffset, 65536)
    expect(Buffer.from(units16().buffer).equals(b)).toBe(true)
    const inv = Math.fround(1 / 65535)
    let quotient = 0
    for (let u = 0; u < 65536; u++) {
      expect(table[u]).toBe(Math.fround(u * inv))
      if (table[u] !== Math.fround(u / 65535)) quotient++
    }
    expect(quotient).toBeGreaterThan(0)
  })
})
