/// <reference types="node" />
// (The verification of the policy's repair, a third reading of the Python, adopted by the lead 2026-12-12.) decide against the rules of evaluate-GE.py made_up (pending, flush, unshow, put, the write
// delay, `taken` kept until the next change) and cli-GE.py choose / _attempt, read a third time. Each expected value
// below is worked out by hand from the Python, not from the model; each case is also checked against the model.
import type { Counts } from '../../src/gate/moved.ts'
import type { Edge, Input, Judged, Policy } from '../../src/gate/policy.ts'

import { describe, expect, it } from 'vite-plus/test'

import { AUTO, causal, DEFAULT, decide } from '../../src/gate/policy.ts'
import { chooseOf } from './policy-model.ts'

const zero: Counts = {
  'made up': 0, 'moved': 0.3, 'repetition': 0, 'blob': 0, 'ghost': 0, 'ghost blob': 0, 'stuck': 0, 'stuck blob': 0,
  'torn blob': 0, 'carried blob': 0, 'border blob': 0, 'held back': 0, 'held back twice': 0,
}
const F = 20
// frame n's outputs: n - 0.4 (or n - 0.4 and n), n + 0.4; a call closes at 0.8, 1.6, 2.8, 3.6, 4.8, 5.6, 6.8, ...
const T = Array.from({ length: 2.5 * F }, (_, k) => (2 * k - 2) / 5).filter((t) => t < F - 0.5)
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
/** decide equal to the model on everything both give */
const same = (count: number, outs: Input[], p: Policy) => {
  const d = decide({ count }, outs, p), m = chooseOf(count, outs, p)
  const keys = Object.keys(m.made.scores) as (keyof Judged['scores'])[]
  expect([d.verdict, d.lines, d.held.map((h) => [h.t, h.why]), d.rows, d.aside, Object.fromEntries(keys.map((k) => [k, d.scores[k]]))])
    .toEqual([m.verdict, m.lines, m.held.map((h) => [...h]), m.made.rows, m.made.aside, m.made.scores])
  return d
}

describe('made_up: the write delay and the hold after the fact', () => {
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

describe('a bound of its own for a carried drawing (AUTO)', () => {
  const carried = (n: number) => shot({ 3.6: { 'carried blob': n }, 10.4: { 'carried blob': n } })
  const says = (n: number, over: number) => `a drawing of ${n} pixels moved though the frames show it holding still, in a 15 px window of this output, over ${over}`
  it('holds each output over 16 pixels, where the reference allows 50', () => {
    const ts = (n: number, p: Policy) => heldT(decide({ count: F }, carried(n), p))
    expect([ts(16, AUTO), ts(17, AUTO), ts(50, DEFAULT), ts(51, DEFAULT)]).toEqual([[], [3.6, 10.4], [], [3.6, 10.4]])
    expect(held(decide({ count: F }, carried(17), AUTO))[0]).toEqual([3.6, 'carried', says(17, 16)])
    expect(held(decide({ count: F }, carried(51), DEFAULT))[0]).toEqual([3.6, 'carried', says(51, 50)])
  })
  it('refuses the shot from there on too, where the check is set to that', () => {
    const lines = (n: number, p: Policy) => decide({ count: F }, carried(n), { ...p, carried: 'shot' }).lines
    expect([lines(16, AUTO), lines(50, DEFAULT)]).toEqual([[], []])
    expect(lines(17, AUTO)).toEqual(['moved ruled out: a drawing of 17 pixels moved though the frames show it holding still, in a 15 px window, over 16 in two frame pairs or more'])
  })
  it('leaves every other bound', () => {
    for (const key of ['blob', 'stuck blob', 'torn blob', 'border blob'] as const) for (const n of [17, 65, 101]) {
      const outs = shot({ 3.6: { [key]: n } })
      expect(decide({ count: F }, outs, AUTO).held, `${key} ${n}`).toEqual(decide({ count: F }, outs, DEFAULT).held)
    }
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
