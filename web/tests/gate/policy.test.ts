/// <reference types="node" />
import type { Counts, Output } from '../../src/gate/moved.ts'
import type { Act, Check, Edge, Input, Judged, Policy } from '../../src/gate/policy.ts'

import { describe, expect, it } from 'vite-plus/test'

import { gateOf } from '../../src/gate/moved.ts'
import { allOf, causal, decide, decideShot, DEFAULT, edgeOf, TODAY } from '../../src/gate/policy.ts'
import { IDENTITY } from '../../src/host.ts'
import { caseOf as gateCaseOf, fullRows, GATE_CASES } from './gate-golden.ts'
import { caseOf, derivedOf, inputsOf, metaOf, POLICIES, POLICY_GOLDEN, policyCases } from './policy-golden.ts'

// The policy of a moved shot (src/gate/policy.ts): by hand on made-up shots; with $CADENCE_POLICY_GOLDEN the
// reference's derivation (policy.py `derive`) of 11 policies on the 283 attempts, the real default run's words and the
// lead's candidate; with $CADENCE_GOLDEN, TODAY against gateOf on the reference's own rows.

const COUNTS = ['made up', 'moved', 'repetition', 'blob', 'ghost', 'ghost blob', 'stuck', 'stuck blob', 'torn blob', 'carried blob', 'border blob', 'held back', 'held back twice'] as const
/** The golden case's outputs as moved.test.ts hands them to gateOf. */
const handed = (name: string): { count: number, outputs: Output[], tau: number } => {
  const c = gateCaseOf(name)
  const byT = new Map(fullRows(c).map((r) => [r.t, r]))
  const drag = new Map(c.drags.map((d) => [d.output, [d.dragged, d.judged] as const]))
  const outputs = c.outputs.map((o, i): Output => ({
    t: o.t, ...(drag.has(i) && { drag: drag.get(i)! }),
    ...(byT.has(o.t) && { counts: Object.fromEntries(COUNTS.map((k) => [k, byT.get(o.t)![k]])) as Counts }),
  }))
  return { count: c.count, outputs, tau: c.tau * 255 }
}
const heldOf = (d: Judged) => Object.fromEntries(d.held.map((h) => [h.t, h.check]))
const keyed = (held: Record<string, string>) => Object.fromEntries(Object.entries(held).map(([t, c]) => [Number(t), c]))


// ---- by hand: a made-up shot of F frames, its outputs at 2.5 a frame from -0.4 (t = (2k - 2) / 5, exact), up to
// the last whose nearest frame is in the shot; every output clean and moving 0.3 of the picture
const zero: Counts = {
  'made up': 0, 'moved': 0.3, 'repetition': 0, 'blob': 0, 'ghost': 0, 'ghost blob': 0, 'stuck': 0, 'stuck blob': 0,
  'torn blob': 0, 'carried blob': 0, 'border blob': 0, 'held back': 0, 'held back twice': 0,
}
const F = 20
const T = Array.from({ length: 2.5 * F }, (_, k) => (2 * k - 2) / 5).filter((t) => t < F - 0.5)
type Mark = Partial<Counts> & { drag?: [number, number], edge?: Edge, fault?: string }
/** The shot with these outputs changed, by instant. */
const shot = (marks: Record<number, Mark> = {}): Input[] => T.map((t) => {
  const { drag, edge, fault, ...c } = marks[t] ?? {}
  return { t, ...(drag && { drag }), ...(edge && { edge }), ...(fault !== undefined && { fault }), ...(t !== Math.floor(t) && { counts: { ...zero, ...c } }) }
})
const run = (marks: Record<number, Mark>, p: Policy, tau = 0) => decide({ count: F, tau }, shot(marks), p)
const all = (act: Act, more: Partial<Policy> = {}): Policy => ({ ...allOf(act), ...more })
const only = (check: Check, act: Act): Policy => ({ ...all('keep'), [check]: act })
const held = (d: Judged) => d.held.map((h) => [h.t, h.check, h.why])
const shown = (d: Judged) => d.rows.map((r) => r.t)

describe('the made-up shot', () => {
  it('2.5 outputs a frame, a whole instant every fifth, a call closing at each first output of a new frame', () => {
    expect(T.slice(0, 8)).toEqual([-0.4, 0, 0.4, 0.8, 1.2, 1.6, 2, 2.4])
    expect(T.filter((t) => t === Math.floor(t)).length).toBe(10)
    expect(T.length).toBe(50)
  })
})

describe('each check at each value', () => {
  const words = {
    blob: 'a patch of 101 made up pixels in a 15 px window of this output, over 100',
    stuck: 'a patch of 101 pixels held in place though the frames show them moving, in a 15 px window of this output, over 100',
    torn: 'a tear of 65 pixels held in place though a frame shows them moving and nothing near them holds, in a 15 px window of this output, over 64',
    carried: 'a drawing of 51 pixels moved though the frames show it holding still, in a 15 px window of this output, over 50',
  }
  const mark: Record<keyof typeof words, Mark> = { 'blob': { blob: 101 }, 'stuck': { 'stuck blob': 101 }, 'torn': { 'torn blob': 65 }, 'carried': { 'carried blob': 51 } }
  for (const check of ['blob', 'stuck', 'torn', 'carried'] as const) {
    it(`${check}: keep shows it, skip holds it with _held's words, shot refuses the shot at its row with _patch's`, () => {
      const keep = run({ 4.4: mark[check] }, only(check, 'keep'))
      expect([keep.verdict, keep.held, shown(keep)]).toEqual(['moved', [], T.filter((t) => t !== Math.floor(t))])
      const skip = run({ 4.4: mark[check] }, only(check, 'skip'))
      expect([skip.verdict, held(skip), shown(skip).includes(4.4), skip.aside.map((r) => r.t)]).toEqual(['moved', [[4.4, check, words[check]]], false, [4.4]])
      expect(skip.held[0]!.row!.t).toBe(4.4)
      // carried as shot is the lasting drawing: one output over the bound is no stop
      const shot = run(check === 'carried' ? { 4.4: mark.carried, 6.4: mark.carried } : { 4.4: mark[check] }, only(check, 'shot'))
      const at = check === 'carried' ? 6.4 : 4.4
      expect([shot.verdict, shot.refuse, shot.rows.at(-1)!.t, shot.stop, T[shot.at!]]).toEqual(['repeat', check, at, shot.rows.length - 1, at])
      const patch = { blob: 'a patch of 101 made up pixels in a 15 px window, over 100', stuck: 'a patch of 101 pixels held in place though the frames show them moving, in a 15 px window, over 100', torn: 'a tear of 65 pixels held in place though a frame shows them moving and nothing near them holds, in a 15 px window of one output, over 64', carried: 'a drawing of 51 pixels moved though the frames show it holding still, in a 15 px window, over 50 in two frame pairs or more' }
      expect(shot.why).toBe(`refused: ${patch[check]}`)
      expect(shot.lines).toEqual([`moved ruled out: ${patch[check]}`, ...(check === 'carried' ? ['layers are switched off: the held drawing is not tried under layers'] : [])])
    })
  }
  it('torn: twice over TORN and a moving picture torn at its edge, each its own words', () => {
    const twice = run({ 4.4: { 'torn blob': 30 }, 6.4: { 'torn blob': 17 } }, only('torn', 'skip'))
    expect(held(twice)).toEqual([[6.4, 'torn', 'a tear of 17 pixels held in place though a frame shows them moving, in a 15 px window of this output and of one shown within 24 frames, over 16']])
    const border = run({ 4.4: { 'border blob': 17 } }, only('torn', 'skip'))
    expect(held(border)).toEqual([[4.4, 'torn', 'a moving picture torn at its edge: 17 pixels that no other frame shows, in a 15 px window of this output, over 16']])
    expect(run({ 4.4: { 'border blob': 17 } }, only('torn', 'shot')).why).toBe('refused: a moving picture torn at its edge: 17 pixels that no other frame shows, in a 15 px window, over 16')
    // at the bounds: nothing
    expect(run({ 4.4: { 'torn blob': 64, 'border blob': 16 }, 6.4: { 'torn blob': 16 } }, only('torn', 'skip')).held).toEqual([])
  })
  it('dragged: a change taken back holds only in a shot over the share (or with dragEverywhere); as shot the share refuses', () => {
    // 2 of 10 taken back at the change from frame 4 (its call closes at 4.8): over DRAGGED alone, but the shot's share
    // is 2 of 10 judged, under JUDGED
    const small = { 4.8: { drag: [2, 10] as [number, number] } }
    expect(run(small, only('dragged', 'skip')).held).toEqual([])
    const everywhere = run(small, { ...only('dragged', 'skip'), dragEverywhere: true })
    const says = '2 of the 10 motions at this change of frame are taken back by the next frame, over 10%'
    expect([everywhere.verdict, everywhere.local, held(everywhere)]).toEqual(['moved', true, [3.6, 4.4, 4.8, 5.2].map((t) => [t, 'dragged', says])])
    expect(run(small, only('dragged', 'keep')).held).toEqual([])
    // the shot over the share: 6 of 50
    const over = { 4.8: { drag: [6, 50] as [number, number] } }
    expect(held(run(over, only('dragged', 'skip'))).map((h) => h[0])).toEqual([3.6, 4.4, 4.8, 5.2])
    expect(run(over, only('dragged', 'keep'))).toMatchObject({ verdict: 'moved', held: [] })
    expect(run(over, only('dragged', 'shot'))).toMatchObject({ verdict: 'repeat', refuse: 'dragged', why: 'refused: 12.0% of the motions are taken back by the next frame, over 10%', stop: undefined })
    // read alone: at least DRAG_JUDGED (10) judged, over DRAGGED (strict)
    expect(run({ 4.8: { drag: [1, 9] } }, { ...only('dragged', 'skip'), dragEverywhere: true }).held).toEqual([])
    expect(run({ 4.8: { drag: [1, 10] } }, { ...only('dragged', 'skip'), dragEverywhere: true }).held).toEqual([])
  })
  it('edge: keep shows it, skip holds it (a whole instant too), shot refuses at the first row from it', () => {
    const bare: Edge = { bare: [16, 40, 8], pieces: [] }
    const says = '16 pixels in a 15 px square at the frame\'s edge (40 in all, 8 px deep) that no frame of the shot shows, in one output, over 15'
    expect(run({ 4.4: { edge: bare } }, only('edge', 'keep'))).toMatchObject({ verdict: 'moved', held: [] })
    expect(held(run({ 4.4: { edge: bare }, 6: { edge: bare } }, only('edge', 'skip')))).toEqual([[4.4, 'edge', says], [6, 'edge', says]])
    const shot = run({ 4.4: { edge: bare } }, only('edge', 'shot'))
    expect([shot.verdict, shot.refuse, shot.why, shot.rows.at(-1)!.t]).toEqual(['repeat', 'edge', `refused: ${says}`, 4.4])
    // flagged at a whole instant: the stop is the next row's
    const whole = run({ 6: { edge: bare } }, only('edge', 'shot'))
    expect([whole.why, whole.rows.at(-1)!.t]).toEqual([`refused: ${says}`, 6.4])
    // flagged at the last output, a whole instant after every row: refused at the end (cli: edged() after problem)
    const last = decide({ count: 3 }, [{ t: 1.6, counts: zero }, { t: 2, edge: bare }], only('edge', 'shot'))
    expect([last.verdict, last.stop, last.why]).toEqual(['repeat', undefined, `refused: ${says}`])
  })
})

describe('the edge at 7 and 8 px, bare and filled', () => {
  it('without a search, reports only the mismatch and never invents a displacement', () => {
    const p = { side: 1 as const, depth: 8, reading: null, mismatch: 4.125, searched: false }
    const gap = { bare: [0, 0, 0] as const, pieces: [p] }
    expect(edgeOf(gap, 3, 8)).toBe('a frame filled in at the right edge, 8 px deep, does not match the frame it continues at the seam (4.125 codes, over 3)')
    expect(edgeOf(gap, 4.125, 8)).toBeUndefined()
    expect(edgeOf(gap, 3, 9)).toBeUndefined()
    expect(edgeOf({ ...gap, pieces: [{ ...p, searched: true }] }, 3, 8)).toBeUndefined()
    expect(edgeOf({ ...gap, pieces: [p, { ...p, side: 0, mismatch: 5.3 }] }, 3, 8)).toContain('left edge')
    expect(edgeOf({ ...gap, pieces: [p, { ...p, searched: true, side: 0, reading: 2 }] }, 3, 8)).toContain('sits 2.0 px')
  })

  it('bare: over BARE (15) pixels in one square, reaching the depth', () => {
    expect(edgeOf({ bare: [16, 30, 7], pieces: [] }, 0, 8)).toBeUndefined()
    expect(edgeOf({ bare: [16, 30, 8], pieces: [] }, 0, 8)).toBe('16 pixels in a 15 px square at the frame\'s edge (30 in all, 8 px deep) that no frame of the shot shows, in one output, over 15')
    expect(edgeOf({ bare: [16, 30, 7], pieces: [] }, 0, 7)).toMatch(/^16 pixels/)
    expect(edgeOf({ bare: [15, 300, 40], pieces: [] }, 0, 1)).toBeUndefined()
    expect(edgeOf(undefined, 0, 1)).toBeUndefined()
  })
  it('filled: a piece at the depth, its reading over OFF (1 px), its mismatch over SEEN times tau; the farthest named', () => {
    const piece = { side: 2 as const, depth: 8, reading: 1.25, mismatch: 5 }
    // 1.25 is a double's exact half: Python's '.1f' writes 1.2
    expect(edgeOf({ bare: [0, 0, 0], pieces: [piece] }, 3, 8)).toBe('a frame filled in at the top edge, 8 px deep, sits 1.2 px off the frame it continues at the seam, in one output, over 1.0 px')
    expect(edgeOf({ bare: [0, 0, 0], pieces: [{ ...piece, depth: 7 }] }, 3, 8)).toBeUndefined()
    expect(edgeOf({ bare: [0, 0, 0], pieces: [{ ...piece, depth: 7 }] }, 3, 7)).toMatch(/top edge, 7 px deep/)
    expect(edgeOf({ bare: [0, 0, 0], pieces: [{ ...piece, reading: 1 }] }, 3, 8)).toBeUndefined()
    expect(edgeOf({ bare: [0, 0, 0], pieces: [{ ...piece, reading: null }] }, 3, 8)).toBeUndefined()
    expect(edgeOf({ bare: [0, 0, 0], pieces: [{ ...piece, mismatch: 3 }] }, 3, 8)).toBeUndefined()
    const two = [{ ...piece, side: 0 as const, reading: 2 }, { ...piece, side: 1 as const, reading: 3.06 }, { ...piece, side: 3 as const, reading: 3.06 }]
    expect(edgeOf({ bare: [0, 0, 0], pieces: two }, 3, 8)).toBe('a frame filled in at the right edge, 8 px deep, sits 3.1 px off the frame it continues at the seam, in one output, over 1.0 px')
    // in a shot, the depth is the policy's
    const marks = { 4.4: { edge: { bare: [0, 0, 0], pieces: [{ ...piece, depth: 7 }] } as Edge } }
    expect(run(marks, only('edge', 'skip'), 3).held).toEqual([])
    expect(run(marks, { ...only('edge', 'skip'), edgeDeep: 7 }, 3).held.map((h) => h.t)).toEqual([4.4])
  })
})

describe('the checks together', () => {
  it('two checks mixed: stuck refuses the shot, the others hold', () => {
    const d = run({ 2.4: { 'blob': 101 }, 4.4: { 'carried blob': 60 }, 8.4: { 'stuck blob': 101 } }, { ...all('skip'), stuck: 'shot' })
    expect([d.verdict, d.refuse, d.rows.at(-1)!.t, d.held.map((h) => [h.t, h.check])]).toEqual(['repeat', 'stuck', 8.4, [[2.4, 'blob'], [4.4, 'carried']]])
    expect(d.why).toBe('refused: a patch of 101 pixels held in place though the frames show them moving, in a 15 px window, over 100')
  })
  it('a shot check reads the row before any hold: a row both checks cross stops the shot', () => {
    const d = run({ 4.4: { 'blob': 101, 'stuck blob': 101 } }, { ...all('skip'), stuck: 'shot' })
    expect([d.verdict, d.held]).toEqual(['repeat', []])
  })
  it('the first check of _held names a row that crosses several', () => {
    expect(held(run({ 4.4: { 'carried blob': 60, 'border blob': 20 } }, all('skip')))[0]![1]).toBe('carried')
    expect(held(run({ 4.4: { 'blob': 101, 'stuck blob': 101 } }, all('skip')))[0]![1]).toBe('blob')
  })
  it('a change taken back holds both frames\' outputs after the fact, and the running values are made on the outputs shown', () => {
    // frame 4's 4.4 tears 20; frame 6's 6.4 tears 20: shown, its tear twice would be 20 (> 16) and it would be held
    const marks = { 4.4: { 'torn blob': 20 }, 6.4: { 'torn blob': 20 } }
    const alone = run(marks, all('skip'))
    expect(held(alone).map((h) => [h[0], h[1]])).toEqual([[6.4, 'torn']])
    // the change from frame 4 taken back in a shot over the share: 3.6 and 4.4 (frame 4) and 4.8 and 5.2 (frame 5) held,
    // 4.4 no longer shown, so 6.4 tears alone: shown, its tear twice 0
    const taken = run({ ...marks, 4.8: { drag: [6, 50] } }, all('skip'))
    const says = '6 of the 50 motions at this change of frame are taken back by the next frame, over 10%'
    expect(held(taken)).toEqual([3.6, 4.4, 4.8, 5.2].map((t) => [t, 'dragged', says]))
    expect(taken.rows.find((r) => r.t === 6.4)!['torn twice']).toBe(0)
    expect(taken.scores['torn twice']).toBe(0)
    // the rows held: those of frame 4 set aside when the change is read, after any held there before (made_up's order)
    const mixed = run({ 4.4: { blob: 101 }, 4.8: { drag: [6, 50] } }, all('skip'))
    expect(held(mixed).map((h) => [h[0], h[1]])).toEqual([[3.6, 'dragged'], [4.4, 'blob'], [4.8, 'dragged'], [5.2, 'dragged']])
    expect(mixed.aside.map((r) => r.t)).toEqual([4.4, 3.6, 4.8, 5.2])
    // carried lasting is made on the shown outputs too
    const lasting = run({ 4.4: { 'carried blob': 45 }, 4.8: { drag: [6, 50] }, 8.4: { 'carried blob': 45 } }, all('skip'))
    expect(lasting.scores['carried lasting']).toBe(0)
    expect(run({ 4.4: { 'carried blob': 45 }, 8.4: { 'carried blob': 45 } }, all('skip')).scores['carried lasting']).toBe(45)
  })
  it('torn twice with its first output held: the second tears alone and is shown', () => {
    const first = run({ 4.4: { 'torn blob': 70 }, 6.4: { 'torn blob': 20 } }, all('skip'))
    expect(held(first).map((h) => [h[0], h[1]])).toEqual([[4.4, 'torn']])
    expect(first.rows.find((r) => r.t === 6.4)!['torn twice']).toBe(0)
    // the first shown: the second is held, the first stays shown
    const pair = run({ 4.4: { 'torn blob': 30 }, 6.4: { 'torn blob': 20 } }, all('skip'))
    expect(held(pair).map((h) => [h[0], h[1]])).toEqual([[6.4, 'torn']])
    expect(shown(pair)).toContain(4.4)
  })
})

describe('the end of a shot', () => {
  const between = T.filter((t) => t !== Math.floor(t))
  const blobs = (n: number) => Object.fromEntries(between.slice(0, n).map((t) => [t, { blob: 101 }]))
  it(`the fallback: at exactly half of the ${between.length} outputs between source frames it converts, one over it plays as the original`, () => {
    const half = run(blobs(between.length / 2), { ...all('skip'), heldShare: 0.5 })
    expect([half.verdict, half.fell, half.held.length]).toEqual(['moved', false, 20])
    const over = run(blobs(between.length / 2 + 1), { ...all('skip'), heldShare: 0.5 })
    expect([over.verdict, over.fell, over.refuse, over.why]).toEqual(['repeat', true, undefined, 'refused: 21 of its 40 outputs between source frames held, over 50%'])
    // DEFAULT is the lead's candidate: the same
    expect(run(blobs(21), DEFAULT).fell).toBe(true)
    // the longest run: held outputs and the whole instants among them
    expect(half.run).toBe(25)
  })
  it('the fallback counts the held outputs between source frames only: one held at a whole instant is not counted', () => {
    // 20 of the 40 between source frames held (exactly half) and one whole instant held at its edge: not over half
    const bare: Edge = { bare: [16, 40, 8], pieces: [] }
    const d = run({ ...blobs(20), 12: { edge: bare } }, { ...all('skip'), heldShare: 0.5 })
    expect([d.held.length, d.held.filter((h) => h.t === Math.floor(h.t)).length]).toEqual([21, 1])
    expect([d.verdict, d.fell, d.why]).toEqual(['moved', false, 'moved'])
    // 21 of the 40 held: it falls back with or without the whole instant held
    for (const more of [{}, { 12: { edge: bare } }] as Record<number, { edge: Edge }>[]) {
      const o = run({ ...blobs(21), ...more }, { ...all('skip'), heldShare: 0.5 })
      expect([o.verdict, o.fell, o.why]).toEqual(['repeat', true, 'refused: 21 of its 40 outputs between source frames held, over 50%'])
    }
  })
  it('every output between source frames held: with no fallback, nothing to gain; under DEFAULT, the fallback', () => {
    const d = run(blobs(between.length), all('skip'))
    expect([d.verdict, d.fell, d.rows, d.why]).toEqual(['repeat', false, [], 'refused: it changes 0.00% of the picture, under 0.5%: nothing to gain'])
    expect(run(blobs(between.length), DEFAULT)).toMatchObject({ verdict: 'repeat', fell: true, why: 'refused: 40 of its 40 outputs between source frames held, over 50%' })
  })
  it('a shot that both falls back and has nothing to gain: the fallback\'s words (cli._attempt asks it first)', () => {
    const d = run(blobs(between.length), { ...all('skip'), heldShare: 0.5 })
    expect([d.verdict, d.fell, d.refuse, d.rows, d.why]).toEqual(['repeat', true, undefined, [], 'refused: 40 of its 40 outputs between source frames held, over 50%'])
  })
  it('nothing to gain reads the shown rows\' change over every row as moved; the share made up every row as moved', () => {
    // half held: 0.3 x 20 / 40 = 0.15
    expect(run(blobs(20), { ...all('skip'), heldShare: Infinity }).verdict).toBe('moved')
    // one shown of 40: 0.2 / 40 is IDENTITY (not under it), 0.16 / 40 is under
    const low = (moved: number) => Object.fromEntries(between.map((t, i) => [t, i < 39 ? { blob: 101 } : { moved }]))
    expect(run(low(0.2), all('skip')).verdict).toBe('moved')
    expect(run(low(0.16), all('skip')).why).toBe('refused: it changes 0.40% of the picture, under 0.5%: nothing to gain')
    // a held output's share made up counts: 0.5 over 40 rows is 1.25%
    expect(run({ 4.4: { 'blob': 101, 'made up': 0.5 } }, all('skip')).why).toBe('refused: made up 1.25% of the frame, over 1.0%')
    // with no check skipping, only the shown rows count (TODAY's own reading)
    expect(run({ 4.4: { 'made up': 0.5 } }, all('keep')).why).toBe('refused: made up 1.25% of the frame, over 1.0%')
  })
  it('a shot with outputs and no row: moved, as the reference (every output is its source frame)', () => {
    expect(decide({ count: 1 }, [{ t: 0 }], DEFAULT)).toMatchObject({ verdict: 'moved', rows: [], held: [], fell: false })
    expect(decide({ count: 1 }, [{ t: 0 }], TODAY)).toMatchObject({ verdict: 'moved', rows: [] })
    // its one output held at the edge: still the original, nothing falls back (no output between source frames)
    expect(decide({ count: 1 }, [{ t: 0, edge: { bare: [20, 20, 9], pieces: [] } }], DEFAULT)).toMatchObject({ verdict: 'moved', fell: false, held: [{ t: 0, check: 'edge' }] })
  })
  it('a row missing between source frames is an error, never a pass', () => {
    expect(() => decide({ count: 3 }, [{ t: 0.4 }], DEFAULT)).toThrow('no counts')
  })
})

describe('a fault of one output (its dragged pair)', () => {
  it('a policy that holds: that output held with its words, its pair not read; the shot judged', () => {
    const d = run({ 4.8: { drag: [9, 10], fault: 'the card gave a dragged pair where no call closes' } }, { ...all('skip'), dragEverywhere: true })
    expect([d.verdict, held(d), d.scores.judged]).toEqual(['moved', [[4.8, 'fault', 'the card gave a dragged pair where no call closes']], 0])
  })
  it('a stray pair is no change: the change taken back before it still holds its frame m + 1', () => {
    // the change from frame 5 closes at 5.6 (taken back, read alone); a stray pair at the whole instant 6 is held as a
    // fault and read as nothing, so 6.4 (frame 6) is held for the change too
    const says = '6 of the 50 motions at this change of frame are taken back by the next frame, over 10%'
    const d = run({ 5.6: { drag: [6, 50] }, 6: { drag: [9, 10], fault: 'stray' } }, { ...all('skip'), dragEverywhere: true })
    expect(held(d)).toEqual([[4.8, 'dragged', says], [5.2, 'dragged', says], [5.6, 'dragged', says], [6, 'fault', 'stray'], [6.4, 'dragged', says]])
  })
  it('a policy that holds nothing (TODAY): an error, as before', () => {
    expect(() => run({ 4.8: { fault: 'no pair' } }, TODAY)).toThrow('the output at 4.8: no pair')
  })
  it('at a whole instant without a pair, where a graphic could not be kept in place: held alone, unless a tear refuses the shot', () => {
    for (const p of [all('skip'), all('keep'), all('shot', { torn: 'keep' })]) expect(held(run({ 6: { fault: 'torn' } }, p))).toEqual([[6, 'fault', 'torn']])
    for (const p of [all('shot'), only('torn', 'shot'), TODAY]) expect(() => run({ 6: { fault: 'torn' } }, p)).toThrow('the output at 6: torn')
    expect(() => run({ 6: { drag: [1, 10], fault: 'stray' } }, all('keep'))).toThrow('the output at 6: stray')
  })
})

describe('decideShot', () => {
  const of = (marks: Record<number, Mark>, p: Policy | 'whole') => {
    const d = decideShot({ count: F, tau: 0, inputs: shot(marks) }, p)
    return [d.verdict, d.why, d.held.map((h) => [h.t, h.why])]
  }
  it('refuses a shot with a fault in the fault\'s words where nothing is held, and holds that output elsewhere', () => {
    const marks = { 4.8: { fault: 'the dragged pair is missing' } }
    for (const p of [all('keep'), all('shot'), TODAY, 'whole'] as const) {
      expect(of(marks, p)).toEqual(['repeat', 'refused: the output at 4.8: the dragged pair is missing', []])
    }
    expect(of(marks, DEFAULT)).toEqual(['moved', 'moved', [[4.8, 'the dragged pair is missing']]])
  })
  it('whole refuses a drawing carried once, which shot on every check converts', () => {
    const once = { 4.4: { 'carried blob': 51 } }
    expect(of(once, all('shot'))).toEqual(['moved', 'moved', []])
    expect(of(once, 'whole')).toEqual(['repeat', 'refused: an output a check finds wrong, the first: a drawing of 51 pixels moved though the frames show it holding still, in a 15 px window of this output, over 50', []])
    expect(of({}, 'whole')).toEqual(['moved', 'moved', []])
  })
})

describe('TODAY is gateOf(REFERENCE)', () => {
  const cases: Record<string, Record<number, Mark>> = {
    'clean': {},
    'a blob': { 4.4: { blob: 101 } },
    'a blob, then a change: not read after the stop': { 2.8: { drag: [1, 10] }, 4.4: { blob: 101 }, 4.8: { drag: [6, 50] } },
    'a tear twice': { 4.4: { 'torn blob': 30 }, 6.4: { 'torn blob': 17 } },
    'a lasting drawing': { 4.4: { 'carried blob': 60 }, 6.4: { 'carried blob': 60 } },
    'dragged': { 4.8: { drag: [6, 50] } },
    'made up': { 4.4: { 'made up': 0.5 } },
    'nothing to gain': Object.fromEntries(T.map((t) => [t, { moved: 0 }])),
    'an edge and every other check under its bound': { 4.4: { 'edge': { bare: [99, 99, 99], pieces: [] }, 'blob': 100, 'torn blob': 64, 'border blob': 16 } },
  }
  for (const [label, marks] of Object.entries(cases)) {
    it(label, () => {
      const g = gateOf(F)
      g.feed(shot(marks))
      const { held: h, aside, run: _r, local: _l, fell, at: _a, refuse: _f, ...got } = run(marks, TODAY)
      expect(got).toEqual(g.end())
      expect([h, aside, fell]).toEqual([[], [], false])
    })
  }
})

describe('causal: a stop on the outputs so far is the whole attempt\'s', () => {
  it('unless changes read alone could hold outputs before it', () => {
    expect(causal(TODAY)).toBe(true)
    expect(causal(DEFAULT)).toBe(false)
    expect(causal({ ...DEFAULT, torn: 'shot' })).toBe(false)
    expect(causal({ ...DEFAULT, dragged: 'keep', torn: 'shot' })).toBe(true)
    expect(causal({ ...DEFAULT, dragged: 'shot' })).toBe(true)
  })
  it('the stop of the outputs so far is the whole attempt\'s, whatever a later change does (choose\'s first attempt)', () => {
    const p: Policy = { ...all('skip'), torn: 'shot' }
    // the change from frame 4 (6 of 40 taken back) and, later, the change from frame 12 put the shot over the share (8
    // of 50); the first attempt reads no change alone, so 4.4 is shown and 6.4 tears with it: refused there, no second
    const outs = shot({ 4.4: { 'torn blob': 20 }, 4.8: { drag: [6, 40] }, 6.4: { 'torn blob': 20 }, 12.8: { drag: [2, 10] } })
    const k = outs.findIndex((o) => o.t === 6.4)
    expect(decide({ count: F }, outs.slice(0, k + 1), p)).toMatchObject({ verdict: 'repeat', refuse: 'torn', at: k, local: false })
    expect(decide({ count: F }, outs, p)).toMatchObject({ verdict: 'repeat', refuse: 'torn', at: k, local: false })
    // a stop before a change is read: the outputs it will hold are still shown (made_up's write delay)
    const q: Policy = { ...all('skip'), blob: 'shot', dragEverywhere: true }
    const blob = shot({ 4.4: { blob: 101 }, 4.8: { drag: [2, 10] } })
    const j = blob.findIndex((o) => o.t === 4.4)
    expect(decide({ count: F }, blob.slice(0, j + 1), q)).toMatchObject({ verdict: 'repeat', at: j, held: [] })
    expect(decide({ count: F }, blob, q)).toMatchObject({ verdict: 'repeat', at: j, held: [] })
  })
})

describe('the bounds (the review of policy.ts, its mutants 2, 20, 25, 28, 29 and 33)', () => {
  it('the shot over the share is strict: exactly 10% of 50 is not over, so no change is read alone', () => {
    // the change from frame 4 alone is taken back (5 of 40), the shot 5 of 50: exactly DRAGGED
    const marks = { 4.8: { drag: [5, 40] as [number, number] }, 8.8: { drag: [0, 10] as [number, number] } }
    const d = run(marks, all('skip'))
    expect([d.verdict, d.local, d.held]).toEqual(['moved', false, []])
    expect(run(marks, all('skip', { dragged: 'shot' })).verdict).toBe('moved')
  })
  it('the edge at shot names the FIRST output flagged (cli edged(): next(iter(flagged.values())))', () => {
    const a: Edge = { bare: [16, 40, 9], pieces: [] }, b: Edge = { bare: [20, 50, 9], pieces: [] }
    expect(run({ 4: { edge: a }, 4.4: { edge: b } }, all('skip', { edge: 'shot' })).why).toBe('refused: 16 pixels in a 15 px square at the frame\'s edge (40 in all, 9 px deep) that no frame of the shot shows, in one output, over 15')
  })
  it('the door line only over CARRIED (strict): a lasting drawing of exactly 50 adds none to a blob refusal', () => {
    const d = run({ 4.4: { 'carried blob': 50 }, 8.4: { 'carried blob': 50 }, 10.4: { blob: 101 } }, TODAY)
    expect([d.scores['carried lasting'], d.lines.length]).toEqual([50, 1])
  })
  it('the run is 0 when nothing is held (a whole instant starts no run)', () => {
    expect(run({}, all('skip')).run).toBe(0)
  })
  it('an output both edge-flagged and over a _held bound is held for its edge (made_up hold(): flagged first)', () => {
    expect(run({ 4.4: { edge: { bare: [16, 40, 9], pieces: [] }, blob: 101 } }, all('skip')).held.map((h) => h.check)).toEqual(['edge'])
  })
  it('a call closing at a whole instant is summed (made_up reads the three outputs before it skips a whole row)', () => {
    // instants of another rate: frame 0 at -0.2 and 0.2, frame 1 from the whole instant 1
    const outs: Input[] = [-0.2, 0.2, 1, 1.4, 1.8, 2.2].map((t) => ({ t, ...(t !== Math.floor(t) && { counts: zero }), ...(t === 1 && { drag: [6, 50] as [number, number] }) }))
    expect(decide({ count: 3 }, outs, all('skip', { dragged: 'shot' }))).toMatchObject({ verdict: 'repeat', scores: { judged: 50 } })
    // and read alone there: frame 0's outputs held once it is read, frame 1's as they come
    expect(decide({ count: 3 }, outs, all('skip', { dragEverywhere: true })).held.map((h) => h.t)).toEqual([-0.2, 0.2, 1.4])
  })
})

const ROOT = POLICY_GOLDEN
const NAMES = policyCases(ROOT)
if (!NAMES.length) console.log('policy.test.ts: CADENCE_POLICY_GOLDEN is not set (or holds no measG/): the derivation is not compared')
if (!GATE_CASES.length) console.log('policy.test.ts: CADENCE_GOLDEN is not set: TODAY is not compared with gateOf on the reference rows')

describe.skipIf(!NAMES.length)('the reference\'s derivation (policy.py derive, CADENCE_POLICY_GOLDEN)', () => {
  const derived = NAMES.length ? derivedOf(ROOT) : {}
  const cases = new Map<string, ReturnType<typeof caseOf>>()
  const caseAt = (name: string, ends: boolean) => {
    const key = `${name} ${ends}`
    if (!cases.has(key)) cases.set(key, caseOf(ROOT, name, ends))
    return cases.get(key)!
  }

  it('283 attempts, 11 policies', () => {
    expect(NAMES.length).toBe(283)
    expect(Object.keys(derived).sort()).toEqual(['TODAY', ...Object.keys(POLICIES)].sort())
  })

  // the attempts whose first attempt is refused as nothing to gain while derive reads the changes alone (difference 1)
  const ONE_PASS = ['1899-397', '1899-77', '1900-250', '1901-288', '1904-795']
  for (const [label, policy] of Object.entries(POLICIES)) {
    it(`${label}: the verdict and its reason, every held instant with its check, the longest run`, () => {
      let equal = 0, moved = 0
      const differ: string[] = []
      for (const name of NAMES) {
        const c = caseAt(name, policy.ends)
        const d = decide({ count: c.count, tau: c.tau }, inputsOf(c), policy)
        const w = derived[label]![name]!
        // derive's reason: 'shot: <check>', 'made up over the frame', 'nothing to gain', or '' (moved)
        const why = d.refuse ? `shot: ${d.refuse}` : d.verdict === 'moved' ? '' : d.why.endsWith('nothing to gain') ? 'nothing to gain' : d.why.startsWith('refused: made up ') ? 'made up over the frame' : d.why
        const same = d.verdict === w.mode && why === w.why && JSON.stringify(heldOf(d)) === JSON.stringify(keyed(w.held)) && (w.mode !== 'moved' || d.run === w.run)
        if (same) equal++
        else {
          differ.push(name)
          // derive's one pass: the changes read alone in a shot whose first attempt (none read alone) had nothing to gain
          const one = Object.fromEntries(Object.entries(keyed(w.held)).filter(([, c]) => c !== 'dragged'))
          expect([name, d.verdict, why, d.local, heldOf(d)]).toEqual([name, 'repeat', 'nothing to gain', false, one])
        }
        if (d.verdict === 'moved') moved++
      }
      console.log(`${label}: ${equal} of ${NAMES.length} equal, ${moved} moved${differ.length ? `; differ (derive's one pass): ${differ.join(', ')}` : ''}`)
      expect(differ.filter((n) => !ONE_PASS.includes(n))).toEqual([])
    })
  }

  it.skipIf(!GATE_CASES.length)('TODAY, on the rows of rows1\'s goldens (policy.py golden_case): the verdict, nothing held', () => {
    let equal = 0
    for (const name of NAMES) {
      const h = handed(name)
      const d = decide(h, h.outputs, TODAY)
      const w = derived.TODAY![name]!
      const why = d.refuse ? `shot: ${d.refuse}` : d.verdict === 'moved' ? '' : d.why.endsWith('nothing to gain') ? 'nothing to gain' : d.why
      expect([name, d.verdict, why, d.held]).toEqual([name, w.mode, w.why, []])
      equal++
    }
    console.log(`TODAY: ${equal} of ${NAMES.length} equal`)
  })

  it('the real default run\'s words (meta.json D): every held output\'s, and the refusal\'s', () => {
    // the default as run: ends held, no fallback
    const policy = POLICIES['DEFAULT (edge skip from 8 px, the five checks skip, own fill, ends held)']!
    let equal = 0
    const differ: string[] = []
    for (const name of NAMES) {
      const meta = metaOf(ROOT, name)
      const c = caseAt(name, true)
      const d = decide({ count: c.count, tau: c.tau }, inputsOf(c), policy)
      const made = meta.D.made ?? {}
      // each instant the run held, with its words
      const real = new Map((made.held ?? []).map((t, i) => [c.ts.reduce((b, s) => (Math.abs(s - t) < Math.abs(b - t) ? s : b)), made['held why']![i]!]))
      const ours = new Map(d.held.map((h) => [h.t, h.why]))
      const same = d.verdict === meta.D.mode && JSON.stringify(d.lines) === JSON.stringify(meta.D.why.slice(1))
        && JSON.stringify([...real].sort((a, b) => a[0] - b[0])) === JSON.stringify([...ours].sort((a, b) => a[0] - b[0]))
      if (same) equal++
      else differ.push(`${name} (local ${d.local}, ${d.verdict} against ${meta.D.mode}): ${d.lines.join(' | ')} AGAINST ${meta.D.why.slice(1).join(' | ')}`)
    }
    console.log(`the default run's words: ${equal} of ${NAMES.length} equal (the verdict, the refusal, every held output's)\n${differ.join('\n')}`)
    expect(differ).toEqual([])
  })

  it('the lead\'s candidate (the ends not held, the fallback over half): 253 convert before it, 12 fall back, 241 left', () => {
    // the fallback is asked before nothing to gain (cli's order), so `fell` also marks a shot that has nothing to gain
    // too: such a shot would not convert without the fallback. Nothing to gain of the same attempt, as decide reads it.
    const gain = (d: Judged) => d.rows.length + d.aside.length > 0 && (0 + d.scores.moved * d.rows.length) / (d.rows.length + d.aside.length) < IDENTITY
    const fell: string[] = [], both: string[] = []
    const counts: string[] = []
    const by: Record<string, number> = {}
    let before = 0, left = 0, today = 0
    for (const name of NAMES) {
      const c = caseAt(name, false)
      const d = decide({ count: c.count, tau: c.tau }, inputsOf(c), DEFAULT)
      const fallen = d.fell && !gain(d)
      if (d.verdict === 'moved' || fallen) {
        before++
        if (c.kind === 'converted') today++
        for (const h of d.held) by[h.check] = (by[h.check] ?? 0) + 1
      }
      const ts = inputsOf(c).map((o) => o.t)
      const between = ts.filter((t) => t !== Math.floor(t)).length
      const heldBetween = d.held.filter((h) => h.t !== Math.floor(h.t)).length
      if (fallen || name === '1901-479') counts.push(`${name}${fallen ? '' : ' (converts)'}: ${heldBetween} of ${between} between source frames held, ${d.held.length - heldBetween} at whole instants`)
      if (fallen) fell.push(name)
      if (d.fell && !fallen) both.push(name)
      if (d.verdict === 'moved') left++
    }
    console.log(`the lead's candidate: ${before} convert before the fallback (${today} of them converted today), held ${JSON.stringify(by)}, ${fell.length} fall back (${fell.join(', ')}), ${left} left; ${both.length} more read the fallback's words with nothing to gain too (${both.join(', ')})\n${counts.join('\n')}`)
    expect([before, today, left]).toEqual([253, 193, 241])
    expect(by).toEqual({ edge: 290, blob: 3, stuck: 52, carried: 111, dragged: 1367 })
    expect(fell).toEqual(['1899-528', '1900-417', '1901-319', '1901-36', '1901-377', '1901-480', '1901-685', '1903-677', '1904-410', '1904-493', '1904-539', '1904-720'])
    expect(both).toEqual(['1900-412', '1900-418', '1901-146', '1902-72', '1903-557', '1904-136', '1904-34', '1904-538'])
    expect(counts).toContain('1901-479 (converts): 16 of 32 between source frames held, 2 at whole instants')
  })
})

// REAL RUNS of a mixed policy (the reviewer of the reference's patch, review-ge, 2026-12-12 08:02 JST, on the card): with
// carried at 'shot', the other checks at skip and the ends not held, the patched converter REFUSES these three attempts
// in its first attempt (no change read alone yet, the carried drawing lasting over 50), where the author's one-pass
// derivation converts them. The definition is the real code: cli.choose's two attempts.
describe.skipIf(!NAMES.length)('real runs of a mixed policy: carried at shot, the rest skip, the ends not held', () => {
  it.for(['1899-692', '1901-335', '1901-525'])('%s is refused in the first attempt for its carried drawing', (name) => {
    const c = caseOf(ROOT, name, false)
    const d = decide({ count: c.count, tau: c.tau }, inputsOf(c), { ...DEFAULT, carried: 'shot', heldShare: Infinity })
    console.log(`${name}: ${d.verdict}, ${d.why}; local ${d.local}; held ${d.held.length}`)
    expect([d.verdict, d.local, d.refuse]).toEqual(['repeat', false, 'carried'])
    expect(d.why).toMatch(/^refused: a drawing of \d+ pixels moved though the frames show it holding still/)
    // and with every check at skip (the candidate without its fallback) the same attempt converts
    expect(decide({ count: c.count, tau: c.tau }, inputsOf(c), { ...DEFAULT, heldShare: Infinity }).verdict).toBe('moved')
  })
})

describe.skipIf(!GATE_CASES.length)('TODAY through decide against gateOf(REFERENCE) on the reference\'s rows (CADENCE_GOLDEN)', () => {
  it('283 attempts', () => expect(GATE_CASES.length).toBe(283))
  it.each(GATE_CASES)('%s', (name) => {
    const h = handed(name)
    const g = gateOf(h.count)
    for (let i = 0; i < h.outputs.length && !g.feed(h.outputs.slice(i, i + 7)); i += 7);
    const want = g.end()
    const d = decide(h, h.outputs, TODAY)
    const { held, aside, run: _run, local: _local, fell, at: _at, refuse: _refuse, ...got } = d
    expect(got).toEqual(want)
    expect([held, aside, fell]).toEqual([[], [], false])
  })
})

