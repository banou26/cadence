/// <reference types="node" />
import type { Counts, Output, Row, Rules } from '../../src/gate/moved.ts'

import { readFileSync } from 'node:fs'
import { join } from 'node:path'

import { describe, expect, it } from 'vite-plus/test'

import { DOOR, gateOf, patchOf, pyFixed, pyPercent, pySum, REFERENCE, shownOf, START } from '../../src/gate/moved.ts'
import type { GateCase } from './gate-golden.ts'
import { caseOf, fullRows, GATE_CASES } from './gate-golden.ts'

// The host's rules of a moved attempt (src/gate/moved.ts) on made up rows: each bound at, under and over, the order of
// the reasons, the stop, the running values; Python's numbers (its format, its sum); every refusal of a moved attempt in
// the seven runs (refusals.json) in the reference's words; and, with $CADENCE_GOLDEN, the reference's own rows.

const zero: Counts = {
  'made up': 0, 'moved': 0.3, 'repetition': 0, 'blob': 0, 'ghost': 0, 'ghost blob': 0, 'stuck': 0, 'stuck blob': 0,
  'torn blob': 0, 'carried blob': 0, 'border blob': 0, 'held back': 0, 'held back twice': 0,
}
const out = (t: number, c: Partial<Counts> = {}, drag?: [number, number]): Output => ({ t, drag, counts: { ...zero, ...c } })
const decide = (outputs: Output[], rules?: Rules, count = 100) => {
  const g = gateOf(count, rules)
  g.feed(outputs)
  return g.end()
}
/** One row's counts at t = 0.4, nothing else */
const one = (c: Partial<Counts>, drag?: [number, number]) => decide([out(0.4, c, drag)])

describe('(the review of step 4, b) repetition: made by the reference, bounded nowhere, not made by the tab', () => {
  it('a row without it is judged as one with any value of it', () => {
    const { repetition: _, ...without } = zero
    const none = decide([{ t: 0.4, counts: without }, { t: 0.8, counts: { ...without, 'stuck blob': 101 } }])
    const any = decide([out(0.4, { repetition: 0.9 }), out(0.8, { 'repetition': 1, 'stuck blob': 101 })])
    expect(none.rows[0]!.repetition).toBeUndefined()
    expect([none.verdict, none.why, none.stop, none.scores]).toEqual([any.verdict, any.why, any.stop, any.scores])
    expect(decide([{ t: 0.4, counts: without }]).verdict).toBe('moved')
  })
})

it('keeps only peaks that can raise a later score, without changing a saved row', () => {
  const samples = Array.from({ length: 900 }, (_, k) => ({
    t: 0.4 * k, n: Math.round(0.4 * k), torn: k % 59 ? k % 7 : 33, carried: (k * 37) % 127,
  }))
  let state = START, twice = 0, lasting = 0
  for (const [k, row] of samples.entries()) {
    for (let j = 0; j < k; j++) {
      const earlier = samples[j]!
      if (row.t - earlier.t <= 24) twice = Math.max(twice, Math.min(row.torn, earlier.torn))
      if (Math.abs(row.n - earlier.n) >= 2) lasting = Math.max(lasting, Math.min(row.carried, earlier.carried))
    }
    const before = structuredClone(state)
    const next = shownOf(state, row.t, row.n, { 'torn blob': row.torn, 'carried blob': row.carried })
    expect(state).toEqual(before)
    expect([next.twice, next.lasting]).toEqual([twice, lasting])
    expect(next.peak.size).toBeLessThanOrEqual(2)
    expect(next.tears.length).toBeLessThanOrEqual(1)
    state = next
  }
})

it('uses the old peaks when undoing a shown row, including a tie exactly 24 frames later', () => {
  const mark = (t: number, n: number, value: number) => ({ t, n, counts: { 'torn blob': value, 'carried blob': value } })
  const add = (s: typeof START, r: ReturnType<typeof mark>) => shownOf(s, r.t, r.n, r.counts)
  const saved = add(START, mark(0.25, 0, 51))
  const same = add(saved, mark(0.4, 0, 23))
  const beside = add(same, mark(1.25, 1, 75))
  const later = add(beside, mark(24.25, 24, 52))
  expect([later.twice, later.lasting]).toEqual([52, 52])
  const retry = add(saved, mark(24.25, 24, 51))
  expect([retry.twice, retry.lasting]).toEqual([51, 51])
  const expired = add(saved, mark(24.25001, 24, 51))
  expect([expired.twice, expired.lasting]).toEqual([0, 51])
  expect([saved.twice, saved.lasting]).toEqual([0, 0])
})

describe('the bounds at, under and over', () => {
  it('blob and stuck blob: over BLOB (100) stops, 100 does not', () => {
    expect(one({ blob: 100 }).verdict).toBe('moved')
    expect(one({ 'blob': 101 })).toMatchObject({ verdict: 'repeat', stop: 0, why: 'refused: a patch of 101 made up pixels in a 15 px window, over 100' })
    expect(one({ 'stuck blob': 100 }).verdict).toBe('moved')
    expect(one({ 'stuck blob': 101 }).why).toBe('refused: a patch of 101 pixels held in place though the frames show them moving, in a 15 px window, over 100')
  })
  it('torn blob: over TORN_ONCE (64)', () => {
    expect(one({ 'torn blob': 64 }).verdict).toBe('moved')
    expect(one({ 'torn blob': 65 }).why).toBe('refused: a tear of 65 pixels held in place though a frame shows them moving and nothing near them holds, in a 15 px window of one output, over 64')
  })
  it('torn twice: over TORN (16), the lesser of two outputs within PERSIST (24) frames', () => {
    expect(decide([out(0.5, { 'torn blob': 30 }), out(1.5, { 'torn blob': 16 })]).verdict).toBe('moved')
    const r = decide([out(0.5, { 'torn blob': 30 }), out(1.5, { 'torn blob': 17 })])
    expect(r).toMatchObject({ stop: 1, why: 'refused: a tear of 17 pixels held in place though a frame shows them moving and nothing near them holds, in a 15 px window of two outputs within 24 frames, over 16' })
    // one output alone is no tear twice
    expect(one({ 'torn blob': 60 }).verdict).toBe('moved')
  })
  it('torn twice across PERSIST: 24 frames apart still counts, more does not, and a tear out of reach is gone', () => {
    expect(decide([out(0.5, { 'torn blob': 20 }), out(24.5, { 'torn blob': 20 })]).stop).toBe(1)
    expect(decide([out(0.5, { 'torn blob': 20 }), out(24.75, { 'torn blob': 20 })]).verdict).toBe('moved')
    // the first tear leaves the window at 24.75 and does not come back for a later output
    const g = decide([out(0.5, { 'torn blob': 20 }), out(24.75, { 'torn blob': 2 }), out(25, {}), out(25.25, { 'torn blob': 20 })])
    expect(g.rows.map((r) => r['torn twice'])).toEqual([0, 0, 2])
    expect(g.verdict).toBe('moved')
  })
  it('carried lasting: over CARRIED (50), in outputs of source frames two or more apart', () => {
    // frames 0 and 1 (nearest of 0.4 and 0.8) are one pair apart: no lasting drawing
    expect(decide([out(0.4, { 'carried blob': 60 }), out(0.8, { 'carried blob': 60 })]).verdict).toBe('moved')
    expect(decide([out(0.4, { 'carried blob': 50 }), out(1.6, { 'carried blob': 60 })]).verdict).toBe('moved')
    const r = decide([out(0.4, { 'carried blob': 60 }), out(0.8, { 'carried blob': 70 }), out(1.6, { 'carried blob': 51 })])
    expect(r.rows.map((x) => x['carried lasting'])).toEqual([0, 0, 51])
    expect(r.lines).toEqual(['moved ruled out: a drawing of 51 pixels moved though the frames show it holding still, in a 15 px window, over 50 in two frame pairs or more', DOOR])
    // a frame's peak is the most of its outputs: frame 0 reaches 70 at its second output, frame 2 then counts it
    expect(decide([out(0.4, { 'carried blob': 10 }), out(0.45, { 'carried blob': 70 }), out(1.6, { 'carried blob': 90 })]).rows[2]!['carried lasting']).toBe(70)
    // and keeps it when a later output of the frame is smaller (ev:597 `max(peak.get(nearest, 0), blob)`): the last
    // output's 10 would let the tab convert what the reference refuses
    const falling = decide([out(0.4, { 'carried blob': 70 }), out(0.45, { 'carried blob': 10 }), out(1.6, { 'carried blob': 90 })])
    expect(falling.rows.map((x) => x['carried lasting'])).toEqual([0, 0, 70])
    expect(falling.why).toBe('refused: a drawing of 70 pixels moved though the frames show it holding still, in a 15 px window, over 50 in two frame pairs or more')
  })
  it('border blob: over BORDER (16)', () => {
    expect(one({ 'border blob': 16 }).verdict).toBe('moved')
    expect(one({ 'border blob': 17 }).why).toBe('refused: a moving picture torn at its edge: 17 pixels that no other frame shows, in a 15 px window, over 16')
  })
  it('dragged: over DRAGGED (0.1) with at least JUDGED (50) judged', () => {
    expect(one({}, [5, 50]).verdict).toBe('moved')
    expect(one({}, [6, 50]).why).toBe('refused: 12.0% of the motions are taken back by the next frame, over 10%')
    expect(one({}, [49, 49]).verdict).toBe('moved')
    // judged at whole instants and between rows count, from the outputs up to the stop
    expect(decide([out(0.4), { t: 1, drag: [3, 25] }, out(1.2, {}, [3, 25])]).why).toBe('refused: 12.0% of the motions are taken back by the next frame, over 10%')
  })
  it('WHOLE: the mean made up share over 0.01', () => {
    expect(one({ 'made up': 0.01 }).verdict).toBe('moved')
    const over = 0.010000000000000002
    expect(one({ 'made up': over }).why).toBe('refused: made up 1.00% of the frame, over 1.0%')
    expect(decide([out(0.4, { 'made up': 0.019 }), out(0.8, { 'made up': 0.002 })]).why).toBe('refused: made up 1.05% of the frame, over 1.0%')
  })
  it('nothing to gain: the moved share under IDENTITY (0.005)', () => {
    expect(one({ moved: 0.005 }).verdict).toBe('moved')
    expect(one({ moved: 0.0049999 }).why).toBe('refused: it changes 0.50% of the picture, under 0.5%: nothing to gain')
    // only when nothing else rules the attempt out
    expect(one({ 'moved': 0.001, 'made up': 0.02 }).why).toBe('refused: made up 2.00% of the frame, over 1.0%')
    // no rows (whole instants only): no test, as `moved[1] and ...`
    expect(decide([{ t: 0 }, { t: 1 }]).verdict).toBe('moved')
  })
})

describe('the order of the reasons', () => {
  it('in one row: blob, stuck blob, torn twice, torn blob, carried lasting, border blob', () => {
    const all = (c: Partial<Counts>) => decide([out(0.4, { 'torn blob': 20, 'carried blob': 60 }), out(1.6, c)]).why
    const full = { 'blob': 101, 'stuck blob': 102, 'torn blob': 65, 'carried blob': 60, 'border blob': 17 }
    expect(all(full)).toMatch(/^refused: a patch of 101 made up/)
    expect(all({ ...full, blob: 0 })).toMatch(/^refused: a patch of 102 pixels held/)
    expect(all({ ...full, 'blob': 0, 'stuck blob': 0 })).toMatch(/^refused: a tear of 20 pixels .* of two outputs/)
    expect(decide([out(0.4, { 'carried blob': 60 }), out(1.6, { ...full, 'blob': 0, 'stuck blob': 0 })]).why).toMatch(/^refused: a tear of 65 pixels .* of one output/)
    expect(decide([out(0.4, { 'carried blob': 60 }), out(1.6, { 'carried blob': 60, 'border blob': 17 })]).why).toMatch(/^refused: a drawing of 60/)
  })
  it('at the end: a patch, then dragged, then WHOLE, then nothing to gain', () => {
    expect(one({ 'blob': 101, 'made up': 0.5, 'moved': 0 }, [50, 50]).why).toMatch(/^refused: a patch/)
    expect(one({ 'made up': 0.5, 'moved': 0 }, [50, 50]).why).toMatch(/^refused: 100\.0% of the motions/)
    expect(one({ 'made up': 0.5, 'moved': 0 }, [50, 49]).why).toBe('refused: made up 50.00% of the frame, over 1.0%')
    expect(one({ moved: 0 }, [49, 49]).why).toBe('refused: it changes 0.00% of the picture, under 0.5%: nothing to gain')
  })
  it('the door line follows any refusal whose scores carry a lasting drawing, and only those', () => {
    const r = decide([out(0.4, { 'carried blob': 60 }), out(1.6, { 'carried blob': 60, 'blob': 200 })])
    expect(r.lines).toEqual(['moved ruled out: a patch of 200 made up pixels in a 15 px window, over 100', DOOR])
    expect(one({ blob: 200 }).lines).toEqual(['moved ruled out: a patch of 200 made up pixels in a 15 px window, over 100'])
    // over CARRIED, not at it (cli:460 `made['carried lasting'] > CARRIED`): a lasting drawing of 50 adds no door line
    const at = decide([out(0.4, { 'carried blob': 50 }), out(1.6, { 'carried blob': 50, 'blob': 101 })])
    expect(at.scores['carried lasting']).toBe(50)
    expect(at.lines).toEqual(['moved ruled out: a patch of 101 made up pixels in a 15 px window, over 100'])
  })
})

describe('the stop', () => {
  it('at the first crossing: the rest of the batch and every later batch are dropped, their drag too', () => {
    const g = gateOf(100)
    expect(g.feed([out(0.4, {}, [1, 10]), out(0.8, { 'carried blob': 5 })])).toBe(false)
    expect(g.feed([out(1.2, { blob: 101 }, [2, 10]), out(1.6, { 'stuck blob': 500 }, [40, 40]), out(2.4, { 'made up': 1 })])).toBe(true)
    expect(g.stopped).toBe(true)
    expect(g.feed([out(2.8, { blob: 900 }, [9, 9])])).toBe(true)
    const r = g.end()
    expect(r.stop).toBe(2)
    expect(r.rows.map((x) => x.t)).toEqual([0.4, 0.8, 1.2])
    expect(r.scores).toMatchObject({ 'judged': 20, 'dragged': 0.15, 'blob': 101, 'stuck blob': 0, 'made up': 0, 'carried blob': 5 })
    expect(r.why).toBe('refused: a patch of 101 made up pixels in a 15 px window, over 100')
  })
  it('patchOf is the stop: undefined under every bound', () => {
    const row: Row = { ...zero, 't': 0.4, 'blob': 100, 'stuck blob': 100, 'torn blob': 64, 'torn twice': 16, 'carried lasting': 50, 'border blob': 16 }
    expect(patchOf(row)).toBeUndefined()
    expect(patchOf({ ...row, 'torn twice': 17 })).toMatch(/^a tear of 17/)
  })
  it('a non whole output with no counts is an error, never a pass', () => {
    expect(() => gateOf(10).feed([{ t: 0.4 }])).toThrow('no counts')
  })
})

describe("Python's numbers", () => {
  it("'.nf' and '.n%': an exact half to the even digit, as Python writes it (toFixed takes the larger)", () => {
    // every expected string is Python 3's own (f'{x:.nf}', f'{x:.n%}')
    expect(pyFixed(0.125, 2)).toBe('0.12')
    expect(pyFixed(0.375, 2)).toBe('0.38')
    expect(pyFixed(0.25, 1)).toBe('0.2')
    expect(pyFixed(0.5, 0)).toBe('0')
    expect(pyFixed(2.5, 0)).toBe('2')
    expect(pyFixed(1.005, 2)).toBe('1.00')
    expect(pyPercent(0.00125, 2)).toBe('0.12%')
    expect(pyPercent(0.0125, 1)).toBe('1.2%')
    // 49 of 400 judged: 0.1225 times 100 is 12.25 exactly in doubles
    expect(pyPercent(49 / 400, 1)).toBe('12.2%')
    expect(one({}, [49, 400]).why).toBe('refused: 12.2% of the motions are taken back by the next frame, over 10%')
    expect(pyPercent(0.1, 0)).toBe('10%')
    expect(pyPercent(0.005, 1)).toBe('0.5%')
  })
  it("sum(): Neumaier's compensated sum (Python 3.12 on), not a running sum", () => {
    const v = [3.124503711315896e-10, 0.3061710596084595, 6.268057739511335e-10]
    // Python: sum(v) / 3 == 0.10205702018257186; a running sum gives ...189
    expect(pySum(v) / 3).toBe(0.10205702018257186)
    expect(decide(v.map((x, i) => out(0.4 * (i + 1), { 'made up': x }))).scores['made up']).toBe(0.10205702018257186)
    expect(pySum([])).toBe(0)
  })
})

/** Every refusal of a moved attempt in the seven runs (1884 to 1890 at ab37ef6), with numbers that give its words
 * under Python's own format, found in Python from the words, as the runs keep no score of a refused attempt: a count
 * as printed; dragged, the least judged count from 50 whose dragged count is refused and prints so; nothing to gain,
 * the float32 of the printed share. */
type Refusal = { run: string, shot: number, words: string } & Partial<Record<'blob' | 'stuck blob' | 'carried lasting' | 'dragged' | 'judged' | 'moved', number>>
const REFUSALS = JSON.parse(readFileSync(join(import.meta.dirname, 'refusals.json'), 'utf8')) as Refusal[]

describe('the reference words of every refusal in the seven runs', () => {
  it('90 refusals, 82 distinct, in 5 forms', () => {
    expect(REFUSALS.length).toBe(90)
    expect(new Set(REFUSALS.map((r) => r.words)).size).toBe(82)
  })
  it.each(REFUSALS.map((r) => [`${r.run} ${r.shot}`, r] as const))('%s', (_, r) => {
    const outputs = r.blob !== undefined ? [out(0.4, { blob: r.blob })]
      : r['stuck blob'] !== undefined ? [out(0.4, { 'stuck blob': r['stuck blob'] })]
      : r['carried lasting'] !== undefined ? [out(0.4, { 'carried blob': r['carried lasting'] }), out(1.6, { 'carried blob': r['carried lasting'] })]
      : r.dragged !== undefined ? [out(0.4, {}, [r.dragged, r.judged!])]
      : [out(0.4, { moved: r.moved! })]
    const d = decide(outputs)
    expect(d.lines).toEqual([r.words, ...(r['carried lasting'] !== undefined ? [DOOR] : [])])
    expect(d.why).toBe(r.words.replace('moved ruled out: ', 'refused: '))
  })
})

// The reference's own rows (web/tools/analysis.py gate, design 4.2; the reader is gate-golden.ts): every instant of
// the attempt in order (`outputs`), the rows of the instants between source frames (stopped, and with no stop when
// the stop fired), each `dragged` call at the output it closes on (`drags`), the scores, the stop row, the words.
const never: Rules = { stop: () => undefined, end: REFERENCE.end }
const COUNTS = ['made up', 'moved', 'repetition', 'blob', 'ghost', 'ghost blob', 'stuck', 'stuck blob', 'torn blob', 'carried blob', 'border blob', 'held back', 'held back twice'] as const satisfies readonly (keyof Counts)[]
const countsOf = (r: Row) => Object.fromEntries(COUNTS.map((k) => [k, r[k]])) as Counts
/** The attempt as the card would hand it over: every instant, a row's counts where the reference made a row (matched
 * by the instant's very double), the (dragged, judged) of the call that closed at it. */
const handed = (c: GateCase): Output[] => {
  const byT = new Map(fullRows(c).map((r) => [r.t, r]))
  const drag = new Map(c.drags.map((d) => [d.output, [d.dragged, d.judged] as const]))
  // counts only, as a card hands them: never the reference's own running values (`torn twice`, `carried lasting`)
  const outputs = c.outputs.map((o, i): Output => ({ t: o.t, drag: drag.get(i), counts: byT.has(o.t) ? countsOf(byT.get(o.t)!) : undefined }))
  // every row found its instant, and no `dragged` call points past the instants
  expect(outputs.filter((o) => o.counts).length, 'rows matched to instants').toBe(byT.size)
  expect(Math.max(-1, ...drag.keys())).toBeLessThan(outputs.length)
  return outputs
}
const running = (rows: readonly Row[]) => rows.map((r) => [r.t, r['torn twice'], r['carried lasting']])

describe.skipIf(!GATE_CASES.length)('the golden gate rows of the reference (CADENCE_GOLDEN/gate)', () => {
  it.each(GATE_CASES)('%s: the stop, the scores, the verdict and the words', (name) => {
    const c = caseOf(name)
    const outputs = handed(c)
    // in batches of 7, as the card returns them: a batch may hold rows past the stop
    const g = gateOf(c.count)
    for (let i = 0; i < outputs.length && !g.feed(outputs.slice(i, i + 7)); i += 7);
    const d = g.end()
    expect(d.stop ?? null).toBe(c.stop)
    expect(running(d.rows)).toEqual(running(c.rows))
    for (const key of ['made up', 'moved', 'dragged', 'judged', 'blob', 'stuck blob', 'torn blob', 'torn twice', 'carried lasting', 'border blob'] as const) expect(d.scores[key], key).toBe(c.scores[key])
    expect(d.verdict).toBe(c.mode)
    // choose's lines after the order's own (cli:413, 457-464): none when converted
    expect(d.lines).toEqual(c.why.slice(1))
    expect(d.lines[0] ?? null).toBe(c.reason)
    // `problem` is null for nothing to gain (cli:415 decides it after `problem`): the words are the reason's
    expect(d.why).toBe(c.reason === null ? 'moved' : `refused: ${c.reason.replace(/^moved ruled out: /, '')}`)
    if (c.problem !== null) expect(d.why).toBe(`refused: ${c.problem}`)
    // the same attempt with no stop (the rows step 9 measures the bands on): the running values and the scores
    if (!c.unstopped) return
    const whole = gateOf(c.count, never)
    whole.feed(outputs)
    const w = whole.end()
    expect(running(w.rows)).toEqual(running(c.unstopped.rows))
    for (const key of ['made up', 'moved', 'dragged', 'judged', 'blob', 'stuck blob', 'torn blob', 'torn twice', 'carried lasting', 'border blob'] as const) expect(w.scores[key], `unstopped ${key}`).toBe(c.unstopped.scores[key])
    expect(w.why).toBe(`refused: ${c.unstopped.problem}`)
  })
})
