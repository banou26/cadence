/// <reference types="node" />
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vite-plus/test'

import type { Shot } from '../../src/record/index.ts'
import type { Rect } from '../../src/render/host.ts'

import { parseShot } from '../../src/record/index.ts'
import { instantsOf, stepOf } from '../../src/record/timeline.ts'
import { innerOf, planOf, rectOf, shotOf, sidesOf } from '../../src/render/host.ts'
import { bitsOf, caseOf, GOLDEN, haveCase, SHOTS, u8Of } from '../cases.ts'

// What the host makes for an output, against the golden cases (tools/record.py case): what frame n shows of a
// translation (its count of missing pixels), the fill's candidates (replayed on rectangles, they give the reference's
// frames and counts and what stays unfilled), the readings' frames, order, kind and `stands`. And a made-up shot of four
// tracks: the readings take any number.

const W = 1920, H = 1080
const area = (r: Rect) => (r[1] - r[0]) * (r[3] - r[2])
const step = stepOf([24000, 1001], [60000, 1001])

// render._fill on rectangles: per candidate in order, the missing pixels it shows (a mask of the frame)
const replay = (rect: Rect, candidates: { m: number, rect?: Rect }[]) => {
  const missing = new Uint8Array(W * H).fill(1)
  for (let y = rect[2]; y < rect[3]; y++) missing.fill(0, y * W + rect[0], y * W + rect[1])
  const fill: [number, number][] = []
  for (const c of candidates) {
    const [x0, x1, y0, y1] = c.rect!
    let took = 0
    for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) if (missing[y * W + x]) { took++; missing[y * W + x] = 0 }
    if (took) fill.push([c.m, took])
  }
  return { fill, unfilled: missing.reduce((s, v) => s + v, 0) }
}

describe.skipIf(!GOLDEN)('the host\'s plan of every output of the golden shots', () => {
  it.for(SHOTS.filter(([set, shot]) => haveCase(set, shot)))('%s %i: what frame n shows, the fill\'s candidates, the readings', { timeout: 600_000 }, ([set, number]) => {
    const c = caseOf(set, number)
    const shot = parseShot(c.record, 0, [H, W]) as Shot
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
  }, 0, [H, W])
  const s = shotOf(shot)

  it('an output between frames reads both frames under each of the four tracks, in the record\'s order', () => {
    const plan = planOf(s, 4.4)
    expect(plan.readings.map((r) => [r.frame, r.track])).toEqual([[4, 0], [4, 1], [4, 2], [4, 3], [5, 0], [5, 1], [5, 2], [5, 3]])
    expect(plan.readings.map((r) => r.kind)).toEqual(['own', 'own', 'own', 'own', 'stands', 'carried', 'carried', 'carried'])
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
    for (const c of plan.candidates) {
      expect([c.judge.r[2], c.judge.r[5]]).toEqual([7.25 * (c.m - 4), 0.5 * (c.m - 4)])
      expect(c.positions?.xs.length).toBe(W)
    }
    // a candidate inside an earlier one's rectangle is kept (that one may be refused); inside frame n's, dropped
    const still = shotOf(parseShot({ frames: [0, 2], first: 0, outputs: 7, verdict: 'moved', moved: { tau: 0, lead: 0, tracks: [{ model: 'translation', support: 1, matrices: [1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 2, 0, 1, 0, 0, 0, 1, 1, 0, 2.5, 0, 1, 0, 0, 0, 1].flat() }] } }, 0, [H, W]))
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

  it('the lead\'s rectangle: a shift of a tenth of a pixel makes a whole column missing, 1e-6 does not', () => {
    expect(rectOf([1, 0, 0.1, 0, 1, 0, 0, 0, 1], [H, W])).toEqual([0, W - 1, 0, H])
    expect(rectOf([1, 0, -1e-7, 0, 1, 1e-7, 0, 0, 1], [H, W])).toEqual([0, W, 0, H])
    expect(rectOf([1, 0, -2.5, 0, 1, 3, 0, 0, 1], [H, W])).toEqual([3, W, 0, H - 3])
  })
})

describe.skipIf(!GOLDEN)('the reference\'s table of to_float', () => {
  // torch divides a float32 tensor by a scalar as a multiply by the scalar's float32 reciprocal: the table is that, not
  // the quotient rounded
  it('is f32(u) times f32(1 / 65535) for every uint16, which is the rounded quotient on most but not all', () => {
    const b = readFileSync(join(GOLDEN, 'to_float.f32'))
    const table = new Float32Array(b.buffer, b.byteOffset, 65536)
    const inv = Math.fround(1 / 65535)
    let quotient = 0
    for (let u = 0; u < 65536; u++) {
      expect(table[u]).toBe(Math.fround(u * inv))
      if (table[u] !== Math.fround(u / 65535)) quotient++
    }
    expect(quotient).toBeGreaterThan(0)
  })
})
