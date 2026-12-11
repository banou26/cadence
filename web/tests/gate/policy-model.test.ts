/// <reference types="node" />
import type { Counts, Output } from '../../src/gate/moved.ts'
import type { Edge, Input, Judged, Policy } from '../../src/gate/policy.ts'

import { describe, expect, it } from 'vite-plus/test'

import { gateOf } from '../../src/gate/moved.ts'
import { DEFAULT, decide, TODAY } from '../../src/gate/policy.ts'
import { caseOf, inputsOf, metaOf, POLICIES, POLICY_GOLDEN, policyCases } from './policy-golden.ts'
import { chooseOf, randomPolicy, randomShot, rng } from './policy-model.ts'

// policy.ts `decide` against the model of the reference's real code (policy-model.ts): the model first against the real
// default run (CADENCE_POLICY_GOLDEN), then decide against the model on hand-made shots (the review's two findings:
// made_up's write delay and choose's two attempts) and on random shots under random policies.

const zero: Counts = {
  'made up': 0, 'moved': 0.3, 'repetition': 0, 'blob': 0, 'ghost': 0, 'ghost blob': 0, 'stuck': 0, 'stuck blob': 0,
  'torn blob': 0, 'carried blob': 0, 'border blob': 0, 'held back': 0, 'held back twice': 0,
}
const F = 20
const T = Array.from({ length: 2.5 * F }, (_, k) => (2 * k - 2) / 5).filter((t) => t < F - 0.5)
type Mark = Partial<Counts> & { drag?: [number, number] }
const shot = (marks: Record<number, Mark>): Input[] => T.map((t) => {
  const { drag, ...c } = marks[t] ?? {}
  return { t, ...(drag && { drag }), ...(t !== Math.floor(t) && { counts: { ...zero, ...c } }) }
})
const all = (more: Partial<Policy>): Policy => ({ ...DEFAULT, heldShare: Infinity, ...more })
const view = (d: { verdict: string, lines: string[] }) => [d.verdict, d.lines]
type Model = ReturnType<typeof chooseOf>
/** Everything decide and the model both give: the verdict, choose's lines, every held instant with its words, the rows
 * shown (their running values), the rows held in made_up's order, the scores. */
const both = (d: Judged, m: Model) => {
  const keys = Object.keys(m.made.scores) as (keyof Judged['scores'])[]
  return [
    [d.verdict, d.lines, d.held.map((h) => [h.t, h.why]), d.rows, d.aside, Object.fromEntries(keys.map((k) => [k, d.scores[k]]))],
    [m.verdict, m.lines, m.held.map((h) => [...h]), m.made.rows, m.made.aside, m.made.scores],
  ]
}

const NAMES = policyCases(POLICY_GOLDEN)

describe.skipIf(!NAMES.length)('the model against the real default run (meta.json D, CADENCE_POLICY_GOLDEN)', () => {
  it('283 of 283: the verdict, choose\'s lines, every held instant with its words; decide equal to the model', () => {
    const policy = POLICIES['DEFAULT (edge skip from 8 px, the five checks skip, own fill, ends held)']!
    const differ: string[] = []
    let equal = 0
    for (const name of NAMES) {
      const meta = metaOf(POLICY_GOLDEN, name)
      const c = caseOf(POLICY_GOLDEN, name, true)
      const ins = inputsOf(c)
      const m = chooseOf(c.count, ins, policy, c.tau)
      const made = meta.D.made ?? {}
      const snap = (t: number) => c.ts.reduce((b, s) => (Math.abs(s - t) < Math.abs(b - t) ? s : b))
      const real = (made.held ?? []).map((t, i) => [snap(t), made['held why']![i]!])
      if (m.verdict !== meta.D.mode || JSON.stringify(m.lines) !== JSON.stringify(meta.D.why.slice(1)) || JSON.stringify(real) !== JSON.stringify(m.held)) differ.push(name)
      const [ours, theirs] = both(decide({ count: c.count, tau: c.tau }, ins, policy), m)
      if (JSON.stringify(ours) === JSON.stringify(theirs)) equal++
    }
    console.log(`the model: ${NAMES.length - differ.length} of ${NAMES.length} equal to the real run; decide equal to the model on ${equal}`)
    expect([NAMES.length, differ, equal]).toEqual([283, [], 283])
  })
})

describe('made_up\'s write delay: a change taken back holds frame m\'s outputs once it is read', () => {
  // frame 4's outputs 3.6 and 4.4 tear 20 each; the change from frame 4 (its call closes at 4.8) is taken back, 6 of 50
  const outs = shot({ 3.6: { 'torn blob': 20 }, 4.4: { 'torn blob': 20 }, 4.8: { drag: [6, 50] } })
  const twice = 'a tear of 20 pixels held in place though a frame shows them moving and nothing near them holds, in a 15 px window of two outputs within 24 frames, over 16'
  it('torn at shot, changes read alone: the shot stops on frame 4\'s second output, its first still shown', () => {
    for (const p of [all({ torn: 'shot', dragEverywhere: true }), all({ torn: 'shot' })]) {
      const d = decide({ count: F }, outs, p)
      expect(view(d)).toEqual(['repeat', [`moved ruled out: ${twice}`]])
      expect([d.held, T[d.at!]]).toEqual([[], 4.4])
      expect(both(d, chooseOf(F, outs, p))[0]).toEqual(both(d, chooseOf(F, outs, p))[1])
    }
  })
  it('every check skip, over the share: frame 4\'s second output is held for its tear, the first for the change', () => {
    const d = decide({ count: F }, outs, all({}))
    const says = '6 of the 50 motions at this change of frame are taken back by the next frame, over 10%'
    expect(d.held.map((h) => [h.t, h.check, h.why])).toEqual([
      [3.6, 'dragged', says],
      [4.4, 'torn', 'a tear of 20 pixels held in place though a frame shows them moving, in a 15 px window of this output and of one shown within 24 frames, over 16'],
      [4.8, 'dragged', says], [5.2, 'dragged', says],
    ])
    // 4.4 was held for its tear before the change was read; 3.6 is set aside when it is
    expect(d.aside.map((r) => r.t)).toEqual([4.4, 3.6, 4.8, 5.2])
    const [ours, theirs] = both(d, chooseOf(F, outs, all({})))
    expect(ours).toEqual(theirs)
  })
})

describe('choose\'s two attempts: the changes are read alone only when the first attempt converts over the share', () => {
  it('carried at shot, dragged skip: the first attempt is refused for the lasting drawing, and no second is made', () => {
    // 4.4 and 8.4 each carry 60 (carried lasting 60 once both are shown); the change from frame 4 is taken back, 6 of 50
    const outs = shot({ 4.4: { 'carried blob': 60 }, 4.8: { drag: [6, 50] }, 8.4: { 'carried blob': 60 } })
    const d = decide({ count: F }, outs, all({ carried: 'shot' }))
    expect([...view(d), d.local, d.held]).toEqual(['repeat', [
      'moved ruled out: a drawing of 60 pixels moved though the frames show it holding still, in a 15 px window, over 50 in two frame pairs or more',
      'layers are switched off: the held drawing is not tried under layers',
    ], false, []])
    // with dragEverywhere the one attempt reads the change alone: 4.4 is held once it is read, 8.4 carries alone
    const e = decide({ count: F }, outs, all({ carried: 'shot', dragEverywhere: true }))
    expect([e.verdict, e.local, e.held.map((h) => h.t)]).toEqual(['moved', true, [3.6, 4.4, 4.8, 5.2]])
    for (const p of [all({ carried: 'shot' }), all({ carried: 'shot', dragEverywhere: true })]) {
      const [ours, theirs] = both(decide({ count: F }, outs, p), chooseOf(F, outs, p))
      expect(ours).toEqual(theirs)
    }
  })
  it('a first attempt with nothing to gain: refused there, no change held', () => {
    const outs = shot({ ...Object.fromEntries(T.map((t) => [t, { moved: 0.001 }])), 4.8: { moved: 0.001, drag: [6, 50] } })
    const d = decide({ count: F }, outs, all({}))
    expect([d.verdict, d.local, d.held]).toEqual(['repeat', false, []])
    expect(d.why).toMatch(/nothing to gain$/)
  })
})

describe('decide against the model on random shots', () => {
  it('TODAY: decide is gateOf(REFERENCE), and the model', () => {
    const r = rng(7)
    for (let i = 0; i < 5000; i++) {
      const { count, outs } = randomShot(r)
      const g = gateOf(count)
      g.feed(outs as Output[])
      const { held: _h, aside: _a, run: _r, local: _l, fell: _f, at: _t, refuse: _x, ...got } = decide({ count }, outs, TODAY)
      expect(got).toEqual(g.end())
      const [ours, theirs] = both(decide({ count }, outs, TODAY), chooseOf(count, outs, TODAY))
      expect(ours).toEqual(theirs)
    }
  })
  it('DEFAULT, with and without dragEverywhere, and random policies: everything both give is equal', () => {
    const r = rng(11)
    let n = 0
    for (let i = 0; i < 10000; i++) {
      const { count, outs } = randomShot(r)
      for (const p of [all({}), all({ dragEverywhere: true }), randomPolicy(r)]) {
        const [ours, theirs] = both(decide({ count }, outs, p), chooseOf(count, outs, p))
        if (JSON.stringify(ours) !== JSON.stringify(theirs)) expect([i, p, ours]).toEqual([i, p, theirs])
        n++
      }
    }
    expect(n).toBe(30000)
  }, 60_000) // about 2 s alone, over 5 s beside the whole unit project
  it('the fallback over half (the lead\'s count): everything both give is equal, but the words where nothing to gain is too', () => {
    // decide asks nothing to gain before the fallback, the model (cli) after it: a shot refused for both has the
    // model's fallback words and decide's nothing to gain, the rest equal
    const r = rng(31)
    let n = 0, fell = 0, both2 = 0
    for (let i = 0; i < 10000; i++) {
      const { count, outs } = randomShot(r)
      for (const p of [{ ...all({}), heldShare: 0.5 }, { ...all({ dragEverywhere: true }), heldShare: 0.5 }, { ...randomPolicy(r), heldShare: 0.5 }]) {
        const d = decide({ count }, outs, p), m = chooseOf(count, outs, p)
        const [ours, theirs] = both(d, m) as [unknown[], unknown[]]
        if (d.fell) fell++
        if ((m.lines[0] ?? '').endsWith('outputs between source frames held, over 50%') && (d.lines[0] ?? '').endsWith('nothing to gain')) {
          both2++
          ours[1] = theirs[1]
        }
        if (JSON.stringify(ours) !== JSON.stringify(theirs)) expect([i, p, ours]).toEqual([i, p, theirs])
        n++
      }
    }
    console.log(`the fallback over half on ${n} random shots: ${fell} fall back in decide, ${both2} refused for both (nothing to gain in decide)`)
    expect([n, fell > 0]).toEqual([30000, true])
  }, 60_000)
  it('the fallback: 20 of 40 between source frames held and a whole instant held at the edge converts, 21 falls back', () => {
    const bare: Edge = { bare: [16, 40, 8], pieces: [] }
    const p = { ...all({}), heldShare: 0.5 }
    const between = T.filter((t) => t !== Math.floor(t))
    const blobs = (k: number) => Object.fromEntries(between.slice(0, k).map((t) => [t, { blob: 101 }]))
    const edged = (ins: Input[]) => ins.map((o) => (o.t === 12 ? { ...o, edge: bare } : o))
    for (const [k, want] of [[20, []], [21, ['moved ruled out: 21 of its 40 outputs between source frames held, over 50%']]] as const) {
      const ins = edged(shot(blobs(k)))
      const d = decide({ count: F }, ins, p), m = chooseOf(F, ins, p)
      expect([m.lines, m.held.length]).toEqual([want, k + 1])
      const [ours, theirs] = both(d, m)
      expect(ours).toEqual(theirs)
    }
  })
  // (the verification, 2026-12-12) these random shots never reach the case where a second attempt's stop is taken back
  // by a later clean change (policy-rules.test.ts has it): with dragged at 'skip' this test shows nothing, and `causal`
  // stays false there
  it('on these random shots a stop decided on the outputs so far is the whole attempt\'s (no proof for dragged at skip)', () => {
    const r = rng(23)
    for (let i = 0; i < 2000; i++) {
      const { count, outs } = randomShot(r)
      const p = randomPolicy(r)
      const whole = decide({ count }, outs, p)
      for (let k = 1; k <= outs.length; k++) {
        const part = decide({ count }, outs.slice(0, k), p)
        if (part.at === undefined) continue
        expect([part.at, part.verdict, part.lines, part.held]).toEqual([whole.at, whole.verdict, whole.lines, whole.held])
        break
      }
    }
  })
})
