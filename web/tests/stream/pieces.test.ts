import { expect, it } from 'vite-plus/test'
import type { Shot } from '../../src/record/index.ts'
import { outputsIn } from '../../src/record/index.ts'
import { checkedAt, nearest, stepAt, timeOf } from '../../src/record/timeline.ts'
import { IDENTITY, fromCorners, type Matrix, type Track } from '../../src/record/track.ts'
import { coreOf, heldAtJoint, jointOf, MARGIN, outputSpan, PIECE, pieceAt, tailOf, type Piece } from '../../src/stream/pieces.ts'

const all = (shot: number, count: number, end = false, size = PIECE, margin = MARGIN) => {
  const out: Piece[] = []
  for (let i = 0; i < count; i++) {
    const p = pieceAt(shot, i, shot + count - 1, end ? 'end' : 'cut', size, margin)!
    out.push(p)
    if (p.final) return out
  }
  throw new Error('no final piece')
}

it.for([[360, 120, 24], [360, 240, 24], [20, 8, 3], [10, 4, 2], [6, 4, 1]] as const)(
  'partitions every length past %i with cores of %i and a margin of %i', ([limit, size, margin]) => {
    expect([PIECE, MARGIN]).toEqual([120, 24])
    const shot = 13
    for (let n = limit + 1; n < limit + 4 * size + 3; n++) {
      const parts = all(shot, n, false, size, margin)
      const through = shot + n - 1
      const more = all(shot, n + 2 * size, false, size, margin)
      let start = shot
      for (const p of parts) {
        expect(p.core[0]).toBe(start)
        expect(p.frames[0]).toBe(Math.max(shot, start - margin))
        expect(p.frames[1] - p.frames[0] + 1).toBeLessThanOrEqual(size + 2 * margin)
        if (p.final) {
          expect(p.core[1]).toBe(through)
          expect(p.frames[1]).toBe(through)
          expect(through - start + 1).toBeGreaterThanOrEqual(margin)
          expect(through - start + 1).toBeLessThan(size + margin)
          expect(pieceAt(shot, p.index, through, undefined, size, margin)).toBeUndefined()
        } else {
          expect(p.core[1]).toBe(start + size - 1)
          expect(p.frames[1]).toBe(p.core[1] + margin)
          expect(more[p.index]).toEqual(p)
          expect(pieceAt(shot, p.index, p.frames[1] - 1, undefined, size, margin)).toBeUndefined()
          expect(pieceAt(shot, p.index, p.frames[1], undefined, size, margin)).toEqual(p)
        }
        start = p.core[1] + 1
      }
      expect(start).toBe(through + 1)
    }
  })

it.for([30, 36, 40, 48, 60, 120] as const)('keeps the whole output grid of %i pictures a second through the last drawing, including after an odd seek', (rate) => {
  const step = stepAt(rate)
  for (const offset of [0, 1, 52903]) for (const n of [361, 383, 384, 385, 504, 2009, 5000]) {
    for (const end of [true, false]) {
      const shot = offset === 0 ? 0 : 101
      const parts = all(shot, n, end)
      const total = outputsIn(shot + offset, shot + offset + n - 1, shot + offset + n + (end ? 0 : 7), step)
      let k = total.first
      for (const p of parts) {
        const span = outputSpan(p.core, offset, p.end, step)
        expect(span.first).toBe(k)
        const source = (i: number) => nearest(timeOf(i, step) - offset - shot, n) + shot
        expect([source(k), source(k + span.outputs - 1)]).toEqual(p.core)
        k += span.outputs
        const tail = tailOf(p, offset, step)
        if (p.final) expect(tail).toBe(0)
        else {
          expect(source(k - tail)).toBe(p.core[1])
          expect(source(k - tail - 1)).toBe(p.core[1] - 1)
        }
      }
      expect(k).toBe(total.first + total.outputs)
    }
  }
})

const moved = (p: Piece, offset: number, speed: number, place?: (n: number) => Matrix, step = stepAt(60)): Shot => {
  const frames = p.frames[1] - p.frames[0] + 1
  const ms = Array.from({ length: frames }, (_, n) => place?.(n) ?? [1, 0, -speed * n, 0, 1, -3 * n, 0, 0, 1])
  const lead: Track = { frames, support: 0.9, size: [270, 480], model: place ? 'homography' : 'translation', matrices: Float64Array.from(ms.flat()) }
  return { frames: p.frames, ...outputSpan(p.frames, offset, p.end, step), step, verdict: 'moved', moved: {
    tracks: [{ frames, model: 'identity', size: lead.size, support: 0.1 }, lead], tau: 0.01, lead: 1,
  } }
}

it.for([36, 48, 60, 120] as const)('crops in outputs without moving the tracks or carrying a margin hold into a core at %i pictures a second', (rate) => {
  const step = checkedAt(stepAt(rate)), core = (shot: Shot) => coreOf(shot, p, offset)
  const p = all(23, 600)[1]!, offset = 376
  const x = moved(p, offset, 2.25, undefined, step), span = outputSpan(p.core, offset, p.end, step)
  const first = span.first - x.first
  const hold = (k: number) => ({ k, t: timeOf(x.first + k, step) - (p.frames[0] + offset), why: 'edge' })
  x.moved!.held = [first - 1, first, first + 12, first + span.outputs].map(hold)
  x.moved!.zone = new Uint32Array([7])
  const y = core(x)!
  expect(y.moved!.held).toEqual([{ ...hold(first), k: 0 }, { ...hold(first + 12), k: 12 }])
  expect(y.frames).toBe(x.frames)
  expect(y.moved!.tracks).toBe(x.moved!.tracks)
  expect(y.moved!.zone).toBe(x.moved!.zone)
  expect(x.moved!.held).toHaveLength(4)
  // a shot checked at the other rate
  expect(core({ ...x, step: stepAt(rate === 60 ? 120 : 60) })).toBeUndefined()
  expect(core({ ...x, first: x.first + 1 })).toBeUndefined()
  x.moved!.tracks[0]!.frames--
  expect(core(x)).toBeUndefined()
  x.moved!.tracks[0]!.frames++
  x.moved!.held![1]!.t += 0.001
  expect(core(x)).toBeUndefined()
})

it.for([0, 1])('holds all in-between pictures at a bad join and none at a good one, offset %i', (offset) => {
  const parts = all(0, 100, false, 40, 8)
  const shots = parts.map((p, i) => moved(p, offset, [0, 5, 6.25][i]!))
  const bad = jointOf(shots[0], shots[1], 40, offset, true)
  expect(bad.apart).toBeCloseTo(2, 10)
  expect(bad.steps).toBe(5)
  expect(bad.held).toEqual(offset ? [99, 101, 102, 103] : [97, 98, 99, 101])
  const good = jointOf(shots[1], shots[2], 80, offset, true)
  expect(good.apart).toBeCloseTo(0.5, 10)
  expect(good.steps).toBe(1.25)
  expect(good.held).toEqual([])
  expect(jointOf(shots[0], undefined, 40, offset).held).toEqual([])
  expect(jointOf(undefined, shots[1], 40, offset).held).toEqual([])
  const head = coreOf(shots[1]!, parts[1]!, offset)!
  const joined = heldAtJoint(head, bad, offset)
  expect(joined.moved!.held!.map((h) => h.k + head.first)).toEqual(bad.held.filter((i) => i >= head.first))
  expect(heldAtJoint(joined, bad, offset)).toEqual(joined)
  expect(head.moved!.held).toEqual([])
})

it('checks the outgoing 120 poses when the next section was checked at 60', () => {
  const [a, b] = all(0, 100, false, 40, 8)
  const left = moved(a!, 0, 5, undefined, stepAt(120))
  const right = moved(b!, 0, 5)
  const matrices = left.moved!.tracks[1]!.matrices!
  for (let n = 0; n < 39; n++) matrices[9 * n + 2]! += (39 - n) * 5
  // The 60 grid misses an extra pose of drawing 39 where the two curves are over a pixel apart.
  const coarse = jointOf({ ...left, step: stepAt(60) }, right, 40, 0)
  const fine = jointOf(left, { ...right, step: stepAt(120) }, 40, 0)
  expect(coarse.apart).toBeCloseTo(0.573333333333, 9)
  expect(fine.apart).toBeCloseTo(1.52, 9)
  const mixed = jointOf(left, right, 40, 0)
  expect(mixed.apart).toBe(fine.apart)
  expect(mixed.held).toEqual([97, 98, 99, 101])
})

it.for([{ rate: 36, beside: [-1, 1] }, { rate: 48, beside: [-1] }, { rate: 120, beside: [-2, -1, 1, 2] }] as const)(
  'holds all pictures between the drawings on either side of a bad join in the checks for $rate a second', ({ rate, beside }) => {
  for (const offset of [0, 1]) {
    const parts = all(0, 100, false, 40, 8), step = checkedAt(stepAt(rate)), [, q] = step
    const shots = parts.map((p, i) => moved(p, offset, [0, 5, 6.25][i]!, undefined, step))
    const bad = jointOf(shots[0], shots[1], 40, offset, true)
    // Drawing 39 and then 40, each without its own instant.
    const around = (n: number) => beside.map((i) => q * (n + offset) + i)
    expect(bad.held).toEqual([...around(39), ...around(40)])
    expect(bad.apart).toBeCloseTo(-beside[0] * 5 / q, 10)
    expect(jointOf(shots[1], shots[2], 80, offset, true).held).toEqual([])
    expect(tailOf(parts[0]!, offset, step)).toBe(q)
    // A section before it that was checked for 60 pictures a second is compared at the same instants.
    expect(jointOf(moved(parts[0]!, offset, 0), shots[1], 40, offset, true)).toEqual(bad)
    const head = coreOf(shots[1]!, parts[1]!, offset)!
    const joined = heldAtJoint(head, bad, offset)
    expect(joined.moved!.held!.map((h) => [h.k + head.first, h.t])).toEqual(around(40).map((k) => [k, k / q - (parts[1]!.frames[0] + offset)]))
    expect(coreOf({ ...joined, frames: parts[1]!.core }, parts[1]!, offset)).toBeUndefined()
  }
})

it.for([0, 1, 2, 3])('checks corner %i even when the other three meet', (corner) => {
  const [p, q] = all(0, 100, false, 40, 8)
  const corners: [number, number][] = [[0, 0], [479, 0], [0, 269], [479, 269]]
  const a = moved(p!, 0, 0, () => IDENTITY)
  const b = moved(q!, 0, 0, (n) => fromCorners(corners.map(([x, y], i) => [x + (i === corner ? n * 4 : 0), y]), corners))
  expect(jointOf(a, b, 40, 0).held).toEqual([97, 98, 99, 101])
})
