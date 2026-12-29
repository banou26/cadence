/// <reference types="node" />
// (The verification of the policy's repair, a third reading of the Python, adopted by the lead 2026-12-12.) decide against the rules of evaluate-GE.py made_up (pending, flush, unshow, put, the write
// delay, `taken` kept until the next change) and cli-GE.py choose / _attempt, read a third time. Each expected value
// below is worked out by hand from the Python, not from the model; each case is also checked against the model.
import type { Counts } from '../../src/gate/moved.ts'
import type { Edge, Input, Judged, Policy } from '../../src/gate/policy.ts'
import type { Track } from '../../src/record/track.ts'

import { describe, expect, it } from 'vite-plus/test'

import { callsOf, spreadOf } from '../../src/gate/drag.ts'
import { AUTO, causal, DEFAULT, decide } from '../../src/gate/policy.ts'
import { outputsIn } from '../../src/record/index.ts'
import { checkedAt, instantsOf, nearest, stepAt } from '../../src/record/timeline.ts'
import { matrixOf, sample } from '../../src/record/track.ts'
import { chooseOf } from './policy-model.ts'

const zero: Counts = {
  'made up': 0, 'moved': 0.3, 'repetition': 0, 'blob': 0, 'ghost': 0, 'ghost blob': 0, 'stuck': 0, 'stuck blob': 0,
  'torn blob': 0, 'carried blob': 0, 'border blob': 0, 'held back': 0, 'held back twice': 0,
}
const F = 20
// frame n's outputs: n - 0.4 (or n - 0.4 and n), n + 0.4; a call closes at 0.8, 1.6, 2.8, 3.6, 4.8, 5.6, 6.8, ...
const T = Array.from({ length: 2.5 * F }, (_, k) => (2 * k - 2) / 5).filter((t) => t < F - 0.5)
// at 48 pictures a second frame n has n - 0.5 and n, and a call closes at n + 0.5
const T48 = Array.from({ length: 2 * F - 1 }, (_, k) => (k - 1) / 2)
type Mark = Partial<Counts> & { drag?: [number, number], edge?: Edge }
const shotAt = (ts: readonly number[], marks: Record<number, Mark>): Input[] => ts.map((t) => {
  const { drag, edge, ...c } = marks[t] ?? {}
  return { t, ...(drag && { drag }), ...(edge && { edge }), ...(t !== Math.floor(t) && { counts: { ...zero, ...c } }) }
})
const shot = (marks: Record<number, Mark> = {}) => shotAt(T, marks)
const all = (more: Partial<Policy> = {}): Policy => ({ ...DEFAULT, heldShare: Infinity, ...more })
const held = (d: Judged) => d.held.map((h) => [h.t, h.check, h.why])
const heldT = (d: Judged) => d.held.map((h) => h.t)
const W = (b: number, j: number) => `${b} of the ${j} motions at this change of frame are taken back by the next frame, over 10%`
const track = (of: (n: number) => number[]): Track => ({ model: 'similarity', support: 0.5, size: [1080, 1920], frames: F, matrices: Float64Array.from(Array.from({ length: F }, (_, n) => of(n)).flat()) })
/** a camera that steps on every `on`th frame; its smooth way runs through the middle of each hold */
const camera = (on: number, px = 4): Track => ({ ...track((n) => [1, 0, px * (n - n % on), 0, 1, 0, 0, 0, 1]), model: 'translation' })
/** decide equal to the model on everything both give */
const same = (count: number, outs: Input[], p: Policy) => {
  const d = decide({ count }, outs, p), m = chooseOf(count, outs, p)
  const keys = Object.keys(m.made.scores) as (keyof Judged['scores'])[]
  expect([d.verdict, d.lines, d.held.map((h) => [h.t, h.why]), d.rows, d.aside, Object.fromEntries(keys.map((k) => [k, d.scores[k]]))])
    .toEqual([m.verdict, m.lines, m.held.map((h) => [...h]), m.made.rows, m.made.aside, m.made.scores])
  return d
}

describe('made_up: the write delay and the hold after the fact', () => {
  it('selects the held-picture bounds once per Auto decision', () => {
    let reads = 0
    const policy = { ...AUTO, get torn() { reads++; return AUTO.torn } }
    const run = (n: number) => {
      reads = 0
      const times = Array.from({ length: n * 5 }, (_, k) => k / 5)
      expect(decide({ count: n }, shotAt(times, {}), policy).verdict).toBe('moved')
      return reads
    }
    expect(run(120)).toBe(run(6))
  })

  it('restores both histories across reversals and counts only held in-betweens at five pictures per frame', () => {
    const times = Array.from({ length: 30 }, (_, k) => (k - 2) / 5)
    const outs = shotAt(times, {
      0.2: { 'torn blob': 30, 'carried blob': 70 }, 0.8: { blob: 101 },
      1: { edge: { bare: [16, 16, 12], pieces: [] } }, 1.2: { 'torn blob': 25 },
      1.6: { drag: [8, 50] }, 3.2: { 'carried blob': 80 }, 3.6: { drag: [9, 50] },
      4.6: { 'torn blob': 20, 'carried blob': 75 },
    })
    const run = (heldShare: number) => decide({ count: 6 }, outs, all({ dragEverywhere: true, torn: 'keep', carried: 'keep', heldShare }))
    const d = run(2 / 3)
    expect([d.verdict, d.held.length, d.aside.length, d.rows.length]).toEqual(['moved', 17, 16, 8])
    expect(d.aside.slice(0, 4).map((r) => r.t)).toEqual([0.8, 0.6, 1.2, 1.4])
    expect(d.scores).toMatchObject({ 'torn twice': 20, 'carried lasting': 70 })
    expect(run(2 / 3 - Number.EPSILON).fell).toBe(true)
  })

  it('R3: the running values are made again on the outputs still shown; the rows held keep the values they were read with', () => {
    // torn at keep: 3.6 and 4.4 (frame 4) tear 20 each, 4.4 reads torn twice 20; the change from frame 4 is then taken back
    const outs = shot({ 3.6: { 'torn blob': 20 }, 4.4: { 'torn blob': 20 }, 4.8: { drag: [6, 50] } })
    for (const p of [all({ torn: 'keep', dragEverywhere: true }), all({ torn: 'keep' })]) {
      const d = same(F, outs, p)
      expect([d.verdict, d.local, held(d)]).toEqual(['moved', true, [3.6, 4.4, 4.8, 5.2].map((t) => [t, 'dragged', W(6, 50)])])
      expect(d.aside.map((r) => [r.t, r['torn twice']])).toEqual([[3.6, 0], [4.4, 20], [4.8, 0], [5.2, 0]])
      expect([d.scores['torn twice'], d.scores['torn blob']]).toEqual([0, 0])
      expect(d.rows.map((r) => r.t)).not.toContain(3.6)
    }
  })
  it('R7: a stop inside frame m before its change is read holds nothing; a stop at the closing output comes after the change', () => {
    const p = all({ blob: 'shot', dragEverywhere: true })
    const before = same(F, shot({ 4.4: { blob: 101 }, 4.8: { drag: [6, 50] } }), p)
    expect([before.verdict, before.held, before.rows.at(-1)!.t, before.rows.map((r) => r.t)]).toEqual(['repeat', [], 4.4, [-0.4, 0.4, 0.8, 1.2, 1.6, 2.4, 2.8, 3.2, 3.6, 4.4]])
    // the closing output 4.8 crosses the blob: the change from frame 4 is read first (3.6 and 4.4 held), then the stop
    const at = same(F, shot({ 4.8: { blob: 101, drag: [6, 50] } }), p)
    expect([at.verdict, at.lines, held(at), at.rows.map((r) => r.t), at.stop, T[at.at!]]).toEqual([
      'repeat', ['moved ruled out: a patch of 101 made up pixels in a 15 px window, over 100'],
      [[3.6, 'dragged', W(6, 50)], [4.4, 'dragged', W(6, 50)]], [-0.4, 0.4, 0.8, 1.2, 1.6, 2.4, 2.8, 3.2, 4.8], 8, 4.8,
    ])
  })
  it('R7: a torn stop read with frame m shown in the first attempt; read alone, frame m is held first and nothing stops', () => {
    const outs = shot({ 3.6: { 'torn blob': 20 }, 4.8: { 'torn blob': 20, 'drag': [6, 50] } })
    const first = same(F, outs, all({ torn: 'shot' }))
    expect([first.verdict, first.local, first.held, T[first.at!]]).toEqual(['repeat', false, [], 4.8])
    const alone = same(F, outs, all({ torn: 'shot', dragEverywhere: true }))
    expect([alone.verdict, heldT(alone)]).toEqual(['moved', [3.6, 4.4, 4.8, 5.2]])
  })
  it('R9: two changes in a row taken back: frame m + 1 keeps the first words, frame m + 2 gets the second; whole instants never', () => {
    const outs = shot({ 4.8: { drag: [6, 50] }, 5.6: { drag: [7, 50] }, 6.8: { drag: [0, 50] } })
    const d = same(F, outs, all({ dragEverywhere: true }))
    expect(held(d)).toEqual([
      [3.6, 'dragged', W(6, 50)], [4.4, 'dragged', W(6, 50)], [4.8, 'dragged', W(6, 50)], [5.2, 'dragged', W(6, 50)],
      [5.6, 'dragged', W(7, 50)], [6.4, 'dragged', W(7, 50)],
    ])
    expect(d.aside.map((r) => r.t)).toEqual([3.6, 4.4, 4.8, 5.2, 5.6, 6.4])
  })
  it('R10: frame m with an output held for another check: it keeps its words and its place in the aside order', () => {
    const bare: Edge = { bare: [16, 40, 9], pieces: [] }
    const d = same(F, shot({ 3.6: { blob: 101 }, 4: { edge: bare }, 4.8: { drag: [6, 50] } }), all({ dragEverywhere: true }))
    expect(d.held.map((h) => [h.t, h.check])).toEqual([[3.6, 'blob'], [4, 'edge'], [4.4, 'dragged'], [4.8, 'dragged'], [5.2, 'dragged']])
    expect(d.aside.map((r) => r.t)).toEqual([3.6, 4.4, 4.8, 5.2])
  })
  it('R8: the last frame: held as frame m + 1 of the change into it, and nothing after', () => {
    expect(T.slice(-5)).toEqual([17.6, 18, 18.4, 18.8, 19.2])
    const d = same(F, shot({ 18.8: { drag: [6, 50] } }), all({ dragEverywhere: true }))
    expect(heldT(d)).toEqual([17.6, 18.4, 18.8, 19.2])
  })
  it('R11: a frame with no output between source frames: no change closes after it, and the change before covers m and m + 1 only', () => {
    const ts = [-0.3, 0.3, 1, 1.7, 2.3, 3, 3.7, 4.3]
    const one = same(5, shotAt(ts, { 1: { drag: [6, 50] } }), all({ dragEverywhere: true }))
    expect(heldT(one)).toEqual([-0.3, 0.3])
    const two = same(5, shotAt(ts, { 1: { drag: [6, 50] }, 3: { drag: [6, 50] } }), all({ dragEverywhere: true }))
    expect(heldT(two)).toEqual([-0.3, 0.3, 1.7, 2.3])
  })
})

it('holds bare and mismatched edges from 16 pixels in Auto and from 8 in the reference', () => {
  const bare = (depth: number): Mark => ({ edge: { bare: [16, 40, depth], pieces: [] } })
  const filled = (depth: number): Mark => ({ edge: { bare: [0, 0, 0], pieces: [{ side: 0, depth, reading: 2, mismatch: 5 }] } })
  for (const strip of [bare, filled]) {
    const outs = shot({ 0.4: strip(7), 1.2: strip(8), 2.4: strip(15), 3.6: strip(16), 4.8: strip(17) })
    expect(heldT(decide({ count: F, tau: 3 }, outs, AUTO))).toEqual([3.6, 4.8])
    expect(heldT(decide({ count: F, tau: 3 }, outs, DEFAULT))).toEqual([1.2, 2.4, 3.6, 4.8])
  }
})

describe('AUTO, the live player\'s checks on each change of drawing', () => {
  it('leaves a new pose alone, also one at every second or third change', () => {
    for (const at of [[4.8], [4.8, 6.8], [4.8, 7.6, 10.8]]) {
      const outs = shot(Object.fromEntries(at.map((t) => [t, { drag: [40, 50] }])))
      expect([at, heldT(decide({ count: F }, outs, AUTO))]).toEqual([at, []])
      expect(heldT(decide({ count: F }, outs, all())).length).toBeGreaterThan(0)
    }
  })
  it('holds what goes back twice in a row, however little of the shot that is', () => {
    const outs = shot({ 4.8: { drag: [6, 50] }, 5.6: { drag: [6, 50] }, 8.8: { drag: [0, 900] }, 12.8: { drag: [40, 50] } })
    expect(heldT(decide({ count: F }, outs, AUTO))).toEqual([3.6, 4.4, 4.8, 5.2, 5.6, 6.4])
    expect(decide({ count: F }, outs, all()).held).toEqual([])
  })

  // Read again at every such change, they took up to 0.2 s in one piece on a pan of 360 drawings (web/NOTES.md, 27 December 2026).
  it.for([1, 2, 3])('reads the pictures before a run of changes taken back no more often for a longer run: a step on every %i. drawing', (on) => {
    const trial = (changes: number) => {
      const into = Array.from({ length: changes }, (_, i) => 6 + on * i)
      const outs = shot(Object.fromEntries(into.map((n) => [n - (n % 2 ? 0.2 : 0.4), { drag: [40, 50] as [number, number] }])))
      let reads = 0
      outs[0] = { ...outs[0]!, counts: { ...zero, get 'carried blob'() { reads++; return 0 } } }
      // The checks at the end can read them again, up to twice.
      return { held: decide({ count: F, tracks: [camera(on)] }, outs, { ...AUTO, noStepBack: false }).held.length, reads }
    }
    const [short, long] = [trial(2), trial(5)]
    expect(long.held).toBeGreaterThanOrEqual(short.held + 6)
    // for its row, and for the running values after it
    expect([short.reads, long.reads]).toEqual([2, 2])
  })

  // the frames held on a camera that steps on every `on`th frame, by how much of 50 motions goes back at the change into each
  const heldOn = (on: number | undefined, taken: Record<number, number>) => {
    const outs = shot(Object.fromEntries(Object.entries(taken).map(([n, b]) => [Number(n) - (Number(n) % 2 ? 0.2 : 0.4), { drag: [b, 50] as [number, number] }])))
    const { held } = decide({ count: F, ...(on && { tracks: [camera(1, 0), camera(on)], lead: 1 }) }, outs, { ...AUTO, noStepBack: false })
    return [...new Set(held.map((h) => Math.floor(h.t + 0.5)))]
  }
  it('passes over the changes inside a hold of the camera: a path that took the steps of a figure on threes goes back at those alone', () => {
    expect(heldOn(3, { 3: 40, 6: 40 })).toEqual([2, 3, 5, 6])
    expect(heldOn(3, { 6: 40, 9: 40, 15: 40 })).toEqual([5, 6, 8, 9])
    // a figure on threes before a camera that moves in between
    expect([1, 2, undefined].map((on) => heldOn(on, { 3: 40, 6: 40, 9: 40 }))).toEqual([[], [], []])
  })
  it('there only where most of both goes back, so not for a figure that takes its new poses at the steps of the camera', () => {
    expect([heldOn(2, { 4: 25, 6: 25, 8: 25 }), heldOn(2, { 4: 30, 6: 15 }), heldOn(2, { 4: 5, 6: 50 })]).toEqual([[], [], []])
    expect([heldOn(2, { 4: 26, 6: 25 }), heldOn(2, { 4: 10, 6: 41 })]).toEqual([[3, 4, 5, 6], [3, 4, 5, 6]])
  })
  it('not over a hold of more than four frames, at both ends of which the way of the camera stops', () => {
    expect([heldOn(4, { 4: 40, 8: 40 }), heldOn(5, { 5: 40, 10: 40 })]).toEqual([[3, 4, 7, 8], []])
  })
  it('nor over a change that goes back itself', () => {
    expect(heldOn(3, { 3: 10, 4: 10 })).toEqual([2, 3, 4])
  })

  it('keeps the entire opening step when a still drawing and a reversal agree at the cut', () => {
    const pan = camera(1, 6)
    const outs = shot({ 0.4: { 'carried blob': 51 }, 0.8: { drag: [50, 50] } })
    const d = decide({ count: F, tracks: [pan] }, outs, AUTO)
    expect(heldT(d)).toEqual([-0.4, 0.4, 0.8])
    expect(d.held.map((h) => h.check)).toEqual(['dragged', 'carried', 'dragged'])
    expect(d.aside.map((row) => row.t)).toEqual([-0.4, 0.4, 0.8])
    expect(d.verdict).toBe('moved')
  })

  it('needs the patch on both drawings if some of the motion continues', () => {
    const opening = (taken: number, left: number, right: number) => {
      const outs = shot({ 0.4: { 'carried blob': left }, 0.8: { drag: [taken, 50], 'carried blob': right } })
      return heldT(decide({ count: F, tracks: [camera(1)] }, outs, AUTO))
    }
    expect(opening(49, 109, 7)).toEqual([0.4])
    expect(opening(49, 0, 51)).toEqual([0.8])
    expect(opening(26, 51, 51)).toEqual([-0.4, 0.4, 0.8])
    expect(opening(25, 51, 51)).toEqual([0.4, 0.8])
    expect(opening(50, 0, 51)).toEqual([-0.4, 0.4, 0.8])
  })

  it('needs it at 48 pictures a second on the one output that is inside the step, at either end of the shot', () => {
    for (const [t, step] of [[0.5, [-0.5, 0.5]], [18.5, [18.5]]] as const) {
      const heldFor = (taken: number, patch: number) => heldT(decide({ count: F, tracks: [camera(1)] },
        shotAt(T48, { [t]: { drag: [taken, 50], 'carried blob': patch } }), AUTO))
      expect([heldFor(49, 51), heldFor(50, 51), heldFor(25, 51), heldFor(49, 50)]).toEqual([step, step, [t], []])
    }
  })

  it('protects either end of a zoom on both output grids and leaves the other side of each drawing alone', () => {
    const zoom = track((n) => [1 - n / 200, 0, 5 * n, 0, 1 - n / 200, 0, 0, 0, 1])
    const times = T.map((t) => Math.round((t + 0.2) * 10) / 10)
    const closing = shot({ 18.8: { 'carried blob': 147, drag: [50, 50] } })
    const both = shotAt(times, {
      0.2: { 'carried blob': 147 }, 0.6: { drag: [50, 50] },
      18.2: { 'carried blob': 51 }, 18.6: { drag: [50, 50] },
    })
    expect(heldT(decide({ count: F, tracks: [zoom] }, closing, AUTO))).toEqual([18.4, 18.8, 19.2])
    expect(heldT(decide({ count: F, tracks: [zoom] }, both, AUTO))).toEqual([-0.2, 0.2, 0.6, 18.2, 18.6, 19.4])
  })

  it('requires corroboration inside the same step and honours the two checks and their limits', () => {
    const trial = (taken: number, patch = 51, p = AUTO, where = 0.4) => heldT(decide({ count: F, tracks: [camera(1)] },
      shot({ [where]: { 'carried blob': patch }, 0.8: { drag: [taken, 50] } }), p))
    expect(trial(25)).toEqual([0.4])
    expect(trial(50, 50)).toEqual([])
    expect(trial(50, 51, { ...AUTO, carried: 'keep' })).toEqual([])
    expect(trial(50, 51, { ...AUTO, dragged: 'keep' })).toEqual([0.4])
    expect(trial(50, 51, { ...AUTO, reversedShare: 1 })).toEqual([0.4])
    expect(trial(50, 51, AUTO, 1.2)).toEqual([1.2])
    expect(trial(50, 51, AUTO, -0.4)).toEqual([-0.4])
    const stepped = decide({ count: F, tracks: [camera(2)] },
      shot({ 0.4: { 'carried blob': 51 }, 0.8: { drag: [50, 50] } }), { ...AUTO, noStepBack: false })
    expect(heldT(stepped)).toEqual([0.4])
    expect(heldT(decide({ count: F, tracks: [camera(1)] },
      shot({ 4.4: { 'carried blob': 51 }, 4.8: { drag: [50, 50] } }), AUTO))).toEqual([4.4])
  })

  const detoured = (before: number, step: number, after: number, aside = -9): Track => ({ ...track((n) => {
    const y = n <= 4 ? n * before : 4 * before + step + (n - 5) * after
    return [1, 0, n <= 4 ? 0 : aside, 0, 1, y, 0, 0, 1]
  }), model: 'translation' })
  const detour = (before: number, step: number, after: number, reversed = 40, p = AUTO) =>
    decide({ count: F, tracks: [detoured(before, step, after)] }, shot({ 4.8: { drag: [reversed, 50] } }), p)
  it('holds only the two pictures inside a step that goes against both neighbouring moves', () => {
    const d = detour(1.1, -5.5, 1.5)
    expect(heldT(d)).toEqual([4.4, 4.8])
    expect(d.aside.map((r) => r.t)).toEqual([4.4, 4.8])
    expect(d.held.every((h) => h.check === 'dragged')).toBe(true)
    expect(d.verdict).toBe('moved')
    expect(heldT(detour(-1.1, 5.5, -1.5))).toEqual([4.4, 4.8])
  })
  // The step of web/NOTES.md, "A single reversed step". The motions are what the check would read of a film that goes on by 1.3 px.
  it.for([36, 48, 60, 120] as const)('holds every picture inside such a step, and no other, in the checks of %i pictures a second', (rate) => {
    const pan = detoured(1.12, -5.46, 1.45, -9.33), step = checkedAt(stepAt(rate)), { first, outputs } = outputsIn(0, F - 1, F, step)
    const ts = instantsOf(0, first, outputs, step), ns = ts.map((t) => nearest(t, F)), apart = spreadOf(ts)
    const place = ts.map((t, k) => {
      const at = sample(pan, t), own = matrixOf(pan, ns[k]!)
      return [at[2]! - own[2]!, at[5]! - own[5]! + 1.3 * ns[k]!] as const
    })
    const motion = (k: number) => [place[k]![0] - place[k - apart]![0], place[k]![1] - place[k - apart]![1]] as const
    const marks = callsOf(ns, apart).flatMap((k) => {
      const [x, y] = motion(k - apart), [u, v] = motion(k), judged = Math.hypot(x, y) >= 1
      return judged ? [[ts[k]!, { drag: [Math.max(Math.abs(u - x), Math.abs(v - y)) > 2 ? 50 : 0, 50] }] as [number, Mark]] : []
    })
    expect(heldT(decide({ count: F, tracks: [pan] }, shotAt(ts, Object.fromEntries(marks)), AUTO))).toEqual(ts.filter((t) => 4 < t && t < 5))
  })
  it('finds it at 48 pictures a second where either of its two drawings goes back, and holds more where both do', () => {
    const heldFor = (ts: number[], ...closing: number[]) => heldT(decide({ count: F, tracks: [detoured(1.1, -5.5, 1.5)] },
      shotAt(ts, Object.fromEntries(closing.map((t) => [t, { drag: [40, 50] }]))), AUTO))
    expect([heldFor(T48, 4.5), heldFor(T48, 5.5), heldFor(T48, 4.5, 5.5)]).toEqual([[4.5], [4.5], [3.5, 4.5, 5.5]])
    expect([heldFor(T48, 3.5), heldFor(T48, 6.5)]).toEqual([[], []])
    // At 60 the motion of the second drawing ends in the step after it.
    expect([heldFor(T, 4.8), heldFor(T, 5.6)]).toEqual([[4.4, 4.8], []])
  })
  it('keeps turns, redraws, steps beside a hold and shifts without a pixel of evidence', () => {
    for (const [a, b, c] of [[1, -5, -1], [-1, -5, 1], [1, 5, 1], [0, -5, 1], [1, -5, 0], [0.9, -5, 1], [1, -5, 0.9], [1, -1, 1]] as const) {
      expect(heldT(detour(a, b, c))).toEqual([])
    }
    expect(heldT(detour(1, -1.01, 1, 26))).toEqual([4.4, 4.8])
    expect(heldT(detour(1, -5, 1, 25))).toEqual([])
    expect(heldT(detour(1, -5, 1, 40, { ...AUTO, reversedShare: 0.8 }))).toEqual([])
    expect(heldT(detour(1, -5, 1, 40, { ...AUTO, dragged: 'keep' }))).toEqual([])
  })
  it('checks the opposite cadence and does not treat the translation of one corner as a pan', () => {
    const times = T.map((t) => Math.round((t + 0.2) * 10) / 10)
    const outs = shotAt(times, { 4.6: { drag: [40, 50] } })
    const how = track((n) => [1, 0, 2 * n - (n > 4 ? 12 : 0), 0, 1, 0, 0, 0, 1])
    const heldFor = (t: Track) => heldT(decide({ count: F, tracks: [t] }, outs, AUTO))
    expect(heldFor({ ...how, model: 'translation' })).toEqual([4.2, 4.6])
    expect(heldFor(how)).toEqual([])
    for (const t of [0.6, 18.6]) {
      expect(heldT(decide({ count: F, tracks: [camera(1)] }, shotAt(times, { [t]: { drag: [40, 50] } }), AUTO))).toEqual([])
    }
  })
})

describe('AUTO, the live player\'s: no step back beside a held output', () => {
  const blob = { blob: 101 }
  const heldAt = (t: number, how: Track, p = AUTO) => heldT(decide({ count: F, tracks: [how], lead: 0 }, shot({ [t]: blob }), p))

  const atCut = (start: number, end: number, changes: number[], policy = AUTO) => {
    const how = track((n) => [1, 0, 18 * Math.min(Math.max(n, start), end), 0, 1, 0, 0, 0, 1])
    const outs = shot(Object.fromEntries(changes.map((t) => [t, { drag: [40, 50] }])))
    return decide({ count: F, tracks: [how] }, outs, policy)
  }
  it('does not extend a rejected step before the first knot of a short hold', () => {
    const opening = atCut(2, 19, [2.8, 3.6])
    expect(heldT(opening).filter((t) => t < 1)).toEqual([-0.4, 0, 0.4, 0.8])
    expect(opening.held.filter((h) => h.t < 1).every((h) => h.check === 'dragged')).toBe(true)
    expect(opening.aside.filter((r) => r.t < 1).map((r) => r.t)).toEqual([-0.4, 0.4, 0.8])
    expect(opening.rows.some((r) => r.t < 1)).toBe(false)
    expect(new Set(heldT(opening)).size).toBe(opening.held.length)
    expect(opening.verdict).toBe('moved')
  })
  it('also protects a closing hold, leaving its middle in place', () => {
    const closing = atCut(0, 17, [15.6, 16.8])
    expect(heldT(closing).filter((t) => t > 18)).toEqual([18.4, 18.8, 19.2])
    expect(heldT(closing)).not.toContain(18)
    expect(closing.verdict).toBe('moved')
  })
  it('only holds an extension beyond half a pixel, including a whole instant on a stepped camera', () => {
    const outs = shot({ 1.6: { drag: [40, 50] }, 3.6: { drag: [40, 50] } })
    const start = (by: number) => heldT(decide({ count: F, tracks: [camera(2, by)] }, outs, AUTO)).filter((t) => t < 0.5)
    expect(start(1)).toEqual([-0.4])
    expect(start(-1.01)).toEqual([-0.4, 0])
  })
  it('measures a rejected zoom at the corners even when the centre stays in place', () => {
    const zoom = track((n) => {
      const scale = 1 + 0.01 * (n - n % 2)
      return [scale, 0, 959.5 * (1 - scale), 0, scale, 539.5 * (1 - scale), 0, 0, 1]
    })
    const outs = shot({ 1.6: { drag: [40, 50] }, 3.6: { drag: [40, 50] } })
    expect(heldT(decide({ count: F, tracks: [zoom] }, outs, AUTO)).filter((t) => t < 0.5)).toEqual([-0.4, 0, 0.4])
  })
  it('needs a majority for extrapolation alone and leaves the pictures between knots alone', () => {
    const end = (bad: number, total: number, policy = AUTO) => {
      const how = track((n) => [1, 0, 0, 0, 1, 5 * Math.min(n, 18), 0, 0, 1])
      return heldT(decide({ count: F, tracks: [how] }, shot({ 17.6: { drag: [bad, total] } }), policy))
    }
    expect(end(6, 10)).toEqual([18.8, 19.2])
    expect(end(5, 10)).toEqual([])
    expect(end(9, 9)).toEqual([])
    expect(end(6, 10, { ...AUTO, reversedShare: 0.6 })).toEqual([])
    expect(heldT(atCut(2, 19, [2.8]))).toEqual([-0.4, 0, 0.4, 0.8])
  })
  it('keeps the opening on a clean step, a later reversal, a flat end slope or a long rest', () => {
    for (const d of [atCut(2, 19, []), atCut(2, 19, [3.6, 4.8]), atCut(4, 19, [4.8, 5.6]),
      atCut(3, 19, [3.6, 4.8]), atCut(2, 19, [2.8, 3.6], { ...AUTO, dragged: 'keep' }),
      atCut(2, 19, [2.8, 3.6], { ...AUTO, noStepBack: false })]) {
      expect(heldT(d).filter((t) => t < 1)).toEqual([])
    }
  })

  it('holds the output before it that is further along than the held source frame, and the one after it that is not as far', () => {
    expect([heldAt(5.2, camera(2)), heldAt(3.6, camera(2))]).toEqual([[4.8, 5.2], [3.6, 4]])
    expect([heldAt(5.2, camera(2, -4)), heldAt(3.6, camera(2, -4))]).toEqual([[4.8, 5.2], [3.6, 4]])
  })
  it('goes on from the output held for it', () => {
    expect([heldAt(5.2, camera(3)), heldAt(2.8, camera(3))]).toEqual([[4.4, 4.8, 5.2], [2.8, 3.2, 3.6]])
  })
  it('reads it at every corner, and one is enough: a pan straight down, a zoom about the middle or about a corner that stays in place', () => {
    const down = track((n) => [1, 0, 0, 0, 1, 4 * (n - n % 2), 0, 0, 1])
    const zoom = (x: number, y: number) => track((n) => { const s = 1 + 0.01 * (n - n % 2); return [s, 0, x * (1 - s), 0, s, y * (1 - s), 0, 0, 1] })
    for (const how of [down, zoom(959.5, 539.5), zoom(0, 0), zoom(1919, 1079)]) expect(heldAt(5.2, how)).toEqual([4.8, 5.2])
  })
  it('leaves the turn of a camera alone, before and after which its smooth way lies at the same place', () => {
    for (const by of [-0.01, 0.01]) {
      const turn = track((n) => { const s = 1.5 + by * (13 - Math.abs(n - 13)); return [s, 0, 959.5 * (1 - s), 0, s, 539.5 * (1 - s), 0, 0, 1] })
      expect([heldAt(12.8, turn), heldAt(13.2, turn)]).toEqual([[12.8], [13.2]])
    }
  })
  it('only over half a pixel', () => {
    // 4.8 lies 0.3 of a frame past the middle of the hold
    expect([heldAt(5.2, camera(2, 1.6)), heldAt(5.2, camera(2, 1.7))]).toEqual([[5.2], [4.8, 5.2]])
  })
  it('nothing more on a camera that moves at every frame or stands, or where the policy does not ask', () => {
    expect([heldAt(5.2, camera(1)), heldAt(5.2, camera(2, 0)), heldAt(5.2, camera(2), { ...AUTO, noStepBack: false })]).toEqual([[5.2], [5.2], [5.2]])
  })
  it('sets its row aside, and the fallback counts it', () => {
    const d = decide({ count: F, tracks: [camera(2)] }, shot({ 4.8: { 'torn blob': 8 }, 5.2: blob }), AUTO)
    expect([d.verdict, d.scores['torn blob'], d.aside.map((r) => r.t), d.rows.some((r) => r.t === 4.8)]).toEqual(['moved', 0, [5.2, 4.8], false])
    const half = Object.fromEntries([...T.filter((t) => t !== Math.floor(t)).slice(0, 19), 13.2].map((t) => [t, blob]))
    const why = (on: number) => decide({ count: F, tracks: [camera(on)] }, shot(half), AUTO).why
    expect([why(1), why(2)]).toEqual(['moved', 'refused: 21 of its 40 outputs between source frames held, over 50%'])
  })
  it('leaves an attempt alone that a check stopped', () => {
    const outs = shot({ 5.2: blob, 8.4: { edge: { bare: [16, 40, 16], pieces: [] } } })
    const d = decide({ count: F, tracks: [camera(2)] }, outs, { ...AUTO, edge: 'shot' })
    expect([d.verdict, heldT(d), T[d.at!], d.rows[d.stop!]!.t]).toEqual(['repeat', [5.2], 8.4, 8.4])
  })
})

describe('choose: the second attempt, at each bound', () => {
  it('judged >= 50 (not strict), dragged > 10% (strict)', () => {
    expect(same(F, shot({ 4.8: { drag: [6, 50] } }), all()).local).toBe(true)
    // 49 judged: no second attempt, though the change alone is taken back
    expect([same(F, shot({ 4.8: { drag: [9, 49] } }), all()).local, same(F, shot({ 4.8: { drag: [9, 49] } }), all()).held]).toEqual([false, []])
    // exactly 10%: none; one more motion taken back: the second attempt, and the change of 1 of 10 is not taken back
    expect(same(F, shot({ 4.8: { drag: [5, 40] }, 8.8: { drag: [0, 10] } }), all()).local).toBe(false)
    const over = same(F, shot({ 4.8: { drag: [5, 40] }, 8.8: { drag: [1, 10] } }), all())
    expect([over.local, heldT(over)]).toEqual([true, [3.6, 4.4, 4.8, 5.2]])
  })
  it('the first attempt refused by the fallback: no second; the second refused by it: its words', () => {
    const between = T.filter((t) => t !== Math.floor(t))
    const blobs = (k: number) => Object.fromEntries(between.slice(0, k).map((t) => [t, { blob: 101 }]))
    const p = all({ heldShare: 0.5 })
    const first = decide({ count: F }, shot({ ...blobs(21), 12.8: { drag: [6, 50] } }), p)
    expect([first.verdict, first.local, first.why, first.held.length]).toEqual(['repeat', false, 'refused: 21 of its 40 outputs between source frames held, over 50%', 21])
    const second = decide({ count: F }, shot({ ...blobs(19), 12.8: { drag: [6, 50] } }), p)
    expect([second.verdict, second.local, second.why, second.held.length]).toEqual(['repeat', true, 'refused: 23 of its 40 outputs between source frames held, over 50%', 23])
    for (const outs of [shot({ ...blobs(21), 12.8: { drag: [6, 50] } }), shot({ ...blobs(19), 12.8: { drag: [6, 50] } })]) {
      const d = decide({ count: F }, outs, p), m = chooseOf(F, outs, p)
      expect([d.verdict, d.lines, d.held.map((h) => [h.t, h.why])]).toEqual([m.verdict, m.lines, m.held.map((h) => [...h])])
    }
  })
  it('dragged keep or shot: never read alone; dragEverywhere: read alone in any shot', () => {
    const outs = shot({ 4.8: { drag: [6, 50] } })
    expect([same(F, outs, all({ dragged: 'keep' })).local, same(F, outs, all({ dragged: 'keep' })).held]).toEqual([false, []])
    expect(same(F, outs, all({ dragged: 'shot' })).lines).toEqual(['moved ruled out: 12.0% of the motions are taken back by the next frame, over 10%'])
    const small = shot({ 4.8: { drag: [2, 10] } })
    expect([same(F, small, all({ dragEverywhere: true })).local, heldT(same(F, small, all({ dragEverywhere: true })))]).toEqual([true, [3.6, 4.4, 4.8, 5.2]])
  })
  it('the second attempt can stop where the first did not (a tear no longer held shows its carried drawing): its words, the door line', () => {
    // torn skip, carried shot, dragged skip. First attempt: 3.6 tears 20 (shown), 6.4 tears 20 with it and is held for
    // torn twice, so its carried 55 is never shown. Second (the change from frame 4 taken back, 6 of 50): 3.6 held, 6.4
    // tears alone, shown, and with 10.4's carried 55 the lasting drawing crosses CARRIED: refused at 10.4.
    const p = all({ edge: 'keep', blob: 'keep', stuck: 'keep', torn: 'skip', carried: 'shot' })
    const outs = shot({ 3.6: { 'torn blob': 20 }, 4.8: { drag: [6, 50] }, 6.4: { 'torn blob': 20, 'carried blob': 55 }, 10.4: { 'carried blob': 55 } })
    const d = same(F, outs, p)
    expect([d.verdict, d.local, d.refuse, T[d.at!], d.lines]).toEqual(['repeat', true, 'carried', 10.4, [
      'moved ruled out: a drawing of 55 pixels moved though the frames show it holding still, in a 15 px window, over 50 in two frame pairs or more',
      'layers are switched off: the held drawing is not tried under layers',
    ]])
  })
})

describe('causal: decide is NOT causal with dragged at skip (so attempt.ts scores such an attempt to its end)', () => {
  it('is false with dragged at skip: a stop on the outputs so far is taken back by a later clean change', () => {
    const p = all({ edge: 'keep', blob: 'keep', stuck: 'keep', torn: 'skip', carried: 'shot' })
    const marks = { 3.6: { 'torn blob': 20 }, 4.8: { drag: [6, 50] as [number, number] }, 6.4: { 'torn blob': 20, 'carried blob': 55 }, 10.4: { 'carried blob': 55 } }
    const outs = shot({ ...marks, 12.8: { drag: [0, 50] } })
    const k = outs.findIndex((o) => o.t === 10.4)
    const part = decide({ count: F }, outs.slice(0, k + 1), p)
    const whole = decide({ count: F }, outs, p)
    // on the outputs up to 10.4 the shot is over the share (6 of 50): the second attempt stops there
    expect([part.verdict, part.at, part.local]).toEqual(['repeat', k, true])
    // the change from frame 12 (0 of 50) puts the whole shot under the share (6 of 100): one attempt, and it converts
    expect([whole.verdict, whole.at, whole.local]).toEqual(['moved', undefined, false])
    // the model of the real code agrees: this is cli.choose, not a fault of decide
    expect(chooseOf(F, outs.slice(0, k + 1), p).verdict).toBe('repeat')
    expect(chooseOf(F, outs, p).verdict).toBe('moved')
    // attempt.ts is safe only because `causal` still says false here: it must not be deleted
    expect(causal(p)).toBe(false)
  })
})
