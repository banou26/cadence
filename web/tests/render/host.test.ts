/// <reference types="node" />
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vite-plus/test'

import type { Shot } from '../../src/record/index.ts'
import type { Rect } from '../../src/render/host.ts'

import { parseShot } from '../../src/record/index.ts'
import { instantsOf, stepOf } from '../../src/record/timeline.ts'
import { planOf, rectOf, shotOf } from '../../src/render/host.ts'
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
      if (plan.rect) {
        expect(W * H - area(plan.rect)).toBe(o.missing)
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
