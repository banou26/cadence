/// <reference types="node" />
import type { Input, Judged, Policy } from '../../src/gate/policy.ts'
import type { Record as Film } from '../../src/record/index.ts'
import type { Values } from '../../src/play/setting.ts'
import type { Hand } from '../readings.ts'

import { describe, expect, it } from 'vite-plus/test'

import { CHECKS, decide, DEFAULT, TODAY } from '../../src/gate/policy.ts'
import { choicesOf, decidedShots, decideShot, greyedWhy, isValue, loaded, offered, playOf, presetOf, settingLine, settingOf, START, stored, WORDS } from '../../src/play/setting.ts'
import { attemptOf, parse, policyOf } from '../../src/record/index.ts'
import { recordText } from '../cases.ts'
import { POLICIES } from '../gate/policy-golden.ts'
import { rng } from '../gate/policy-model.ts'
import { REAL_GOLDEN, realCases, realInputs, realOf } from '../gate/policy-real.ts'
import { handRecord, recordsOf } from '../readings.ts'

// flags1 F2: the page's values decided on a record's readings (src/play/setting.ts), by hand and on the landed
// converter's 283 real attempts made into records ($CADENCE_POLICY_GOLDEN/real, tests/readings.ts).

const all = (act: 'keep' | 'skip' | 'shot', deep = 8, heldShare = Infinity): Policy => ({ ...DEFAULT, ...Object.fromEntries(CHECKS.map((c) => [c, act])), edgeDeep: deep, heldShare })
const each = (p: Policy, fallback = true): Values => ({ value: 'each', acts: Object.fromEntries(CHECKS.map((c) => [c, p[c]])) as Values['acts'], deep: p.edgeDeep, fallback })
const values = (value: Values['value']): Values => ({ ...START, value })

/** A small attempt: 3 frames, outputs -0.4 to 2; `carried` in the output at 1.2; a fault, if given, at 0.4. */
const small = (o: { carried?: number, fault?: string } = {}) => {
  const ts = [-0.4, 0, 0.4, 0.8, 1.2, 1.6, 2]
  const counts = (t: number) => ({ 'made up': 0, 'moved': 0.3, 'repetition': 0, 'blob': 0, 'ghost': 0, 'ghost blob': 0, 'stuck': 0, 'stuck blob': 0, 'torn blob': 0, 'carried blob': t === 1.2 ? o.carried ?? 0 : 0, 'border blob': 0, 'held back': 0, 'held back twice': 0 })
  const inputs: Input[] = ts.map((t) => ({ t, ...(t !== Math.floor(t) && { counts: counts(t) }), ...(t === 0.4 && o.fault !== undefined && { fault: o.fault }) }))
  return { count: 3, tau: 0, inputs }
}

describe('the page\'s values (no golden)', () => {
  it('the values in the select\'s order, skip first and recommended; keep never "perfect" alone', () => {
    expect(START).toEqual({ value: 'skip', acts: { edge: 'skip', blob: 'skip', stuck: 'skip', torn: 'skip', carried: 'skip', dragged: 'skip' }, deep: 8, fallback: true })
    expect(Object.entries(WORDS)).toEqual([
      ['skip', 'Skip wrong frames (recommended)'],
      ['whole', 'Whole shot original if a frame is wrong'],
      ['keep', 'Converted wherever it can be, wrong frames shown'],
      ['none', 'No conversion'],
      ['record', 'The record\'s own'],
      ['each', 'Each check'],
    ])
  })

  it('each value as decided: skip is DEFAULT, keep every check keep with no fallback, each the panel\'s, the record\'s its policy', () => {
    const r = parse(JSON.stringify(handRecord()))
    expect(settingOf(r, values('skip'))).toEqual({ kind: 'policy', policy: DEFAULT })
    expect(settingOf(r, values('keep'))).toEqual({ kind: 'policy', policy: all('keep') })
    expect(settingOf(r, values('whole'))).toEqual({ kind: 'whole' })
    expect(settingOf(r, values('none'))).toEqual({ kind: 'none' })
    expect(settingOf(r, values('record'))).toEqual({ kind: 'policy', policy: DEFAULT })
    const panel: Values = { value: 'each', acts: { ...START.acts, carried: 'shot', edge: 'keep' }, deep: 12, fallback: false }
    expect(settingOf(r, panel)).toEqual({ kind: 'policy', policy: { ...DEFAULT, carried: 'shot', edge: 'keep', edgeDeep: 12, heldShare: Infinity } })
    // a record the readings cannot decide again plays its own, but none
    const old = parse(recordText('ep'))
    expect(settingOf(old, values('skip'))).toEqual({ kind: 'own' })
    expect(settingOf(old, values('none'))).toEqual({ kind: 'none' })
  })

  it('stored and loaded: the values as they were, the fallback off comes back off; anything else gives the start', () => {
    const panel: Values = { value: 'each', acts: { ...START.acts, dragged: 'keep' }, deep: 3, fallback: false }
    for (const v of [START, panel, values('whole'), values('keep'), values('none'), values('record')]) expect(loaded(stored(v))).toEqual(v)
    expect(stored(panel)).toBe('{"value":"each","acts":{"edge":"skip","blob":"skip","stuck":"skip","torn":"skip","carried":"skip","dragged":"keep"},"deep":3,"fallback":false}')
    // a Policy stored as JSON (Infinity written as null) is not the page's values
    for (const text of [null, '', '{', '[]', JSON.stringify(DEFAULT), JSON.stringify({ ...panel, fallback: null }), JSON.stringify({ ...panel, deep: 0 }),
      JSON.stringify({ ...panel, deep: 33 }), JSON.stringify({ ...panel, deep: 2.5 }), JSON.stringify({ ...panel, value: 'perfect' }),
      JSON.stringify({ ...panel, acts: { ...panel.acts, edge: 'drop' } }), JSON.stringify({ ...panel, acts: { edge: 'skip' } }), JSON.stringify({ ...panel, extra: 1 })]) {
      expect(loaded(text)).toEqual(START)
    }
    // the depth's two ends come back
    for (const deep of [1, 32]) expect(loaded(stored({ ...panel, deep }))).toEqual({ ...panel, deep })
  })

  it('a value is one of the page\'s own: a name every object has (toString, constructor, __proto__) is not, and loads as the start', () => {
    const r = parse(JSON.stringify(handRecord()))
    for (const value of ['toString', 'constructor', '__proto__', 'hasOwnProperty', 'valueOf']) {
      expect(isValue(value)).toBe(false)
      const text = stored(START).replace('"value":"skip"', `"value":"${value}"`)
      expect(loaded(text)).toEqual(START)
      expect(decidedShots(r, loaded(text)).numbers).toEqual(decidedShots(r, START).numbers)
    }
    for (const value of Object.keys(WORDS)) expect(isValue(value)).toBe(true)
    expect([isValue(undefined), isValue(1), isValue('perfect')]).toEqual([false, false, false])
  })

  it('a fault under a setting that holds nothing refuses the shot with its words; under whole the shot is original; under skip it is held', () => {
    const a = small({ fault: 'the dragged pair is missing' })
    // decide itself throws there (policy.ts): decideShot does not
    expect(() => decide(a, a.inputs, all('keep'))).toThrow('the output at 0.4: the dragged pair is missing')
    for (const p of [all('keep'), all('shot'), TODAY]) {
      expect(decideShot(a, p)).toEqual({ verdict: 'repeat', why: 'refused: the output at 0.4: the dragged pair is missing', held: [], fell: false })
    }
    expect(decideShot(a, 'whole')).toEqual({ verdict: 'repeat', why: 'refused: the output at 0.4: the dragged pair is missing', held: [], fell: false })
    const skip = decideShot(a, DEFAULT)
    expect([skip.verdict, skip.held.map((h) => [h.t, h.check, h.why])]).toEqual(['moved', [[0.4, 'fault', 'the dragged pair is missing']]])
  })

  it('whole: two decides; the reference\'s shot on every check converts a drawing carried once, whole does not', () => {
    const once = small({ carried: 51 })
    expect(decide(once, once.inputs, all('shot')).verdict).toBe('moved')
    expect(decide(once, once.inputs, all('skip')).held.map((h) => h.t)).toEqual([1.2])
    expect(decideShot(once, 'whole')).toEqual({
      verdict: 'repeat', held: [], fell: false,
      why: 'refused: an output a check finds wrong, the first: a drawing of 51 pixels moved though the frames show it holding still, in a 15 px window of this output, over 50',
    })
    expect(decideShot(small(), 'whole')).toEqual({ verdict: 'moved', why: 'moved', held: [], fell: false })
  })

  it('the decided shots of a record: a converted shot refused keeps its words, a refused attempt that converts is moved from its tried', () => {
    const r = parse(JSON.stringify(handRecord()))
    const skip = decidedShots(r, START)
    expect(skip.shots.map((s) => s.verdict)).toEqual(['repeat', 'moved', 'repeat'])
    // decide's words are the reference's
    expect(skip.shots[1]!.moved!.held).toEqual(r.shots[1]!.moved!.held)
    expect(skip.shots[0]!.why).toBe('refused: made up 5.00% of the frame, over 1.0%')
    expect(skip.numbers).toEqual({ tried: 2, converted: 1, skipped: 12, fellBack: 0 })
    // whole: the 12 at the edge make shot 1 original, with the first one's words
    const whole = decidedShots(r, values('whole'))
    expect(whole.shots.map((s) => s.verdict)).toEqual(['repeat', 'repeat', 'repeat'])
    // (its shot half refuses it first: the edge at shot)
    expect(whole.shots[1]).toEqual({ frames: [28, 138], first: 69, outputs: 278, verdict: 'repeat', why: `refused: ${r.shots[1]!.moved!.held![0]!.why}` })
    // keep: shot 1 converted with nothing held, the 12 shown
    const keep = decidedShots(r, values('keep'))
    expect(keep.shots[1]!.moved!.held).toEqual([])
    expect(keep.numbers).toEqual({ tried: 2, converted: 1, skipped: 0, fellBack: 0, shown: 12 })
    // shot 0 was refused for what was made up: keep refuses it too; with a lighter reading it converts from its tried
    const light = handRecord()
    const tried = (light.shots[0] as { tried: { readings: { outputs: unknown[][] } } }).tried
    tried.readings.outputs = tried.readings.outputs.map(([c]) => [c === 0 ? 0 : [0.005, 0.3, 0, 0, 0, 0, 0]])
    // (parsed without the self-check: the record's own policy converts it too)
    const lr = parse(JSON.stringify(light), false)
    const t = decidedShots(lr, values('keep')).shots[0]!
    expect([t.verdict, t.moved?.tau, t.moved?.lead, t.moved?.tracks]).toEqual(['moved', 0.01, 0, lr.shots[0]!.tried!.tracks])
    // none: nothing converted, every shot as the record cut it
    const none = decidedShots(r, values('none'))
    expect(none.shots.map((s) => [s.frames, s.first, s.outputs, s.verdict])).toEqual(r.shots.map((s) => [s.frames, s.first, s.outputs, 'repeat']))
    expect(none.numbers).toEqual({ tried: 2, converted: 0, skipped: 0, fellBack: 0 })
  })

  it('the records greyed and why: no readings, a policy that changes pixels, a held_run; none still offered there', () => {
    // (a record of another policy would hold other outputs: those below are parsed without the self-check)
    const grey = (change: (h: Hand) => void, check = true) => {
      const h = handRecord()
      change(h)
      return parse(JSON.stringify(h), check)
    }
    const cases: [Film, string][] = [
      [parse(recordText('ep')), 'it carries no readings'],
      [parse(recordText('tb')), 'it carries no readings'],
      [grey((h) => { h.policy!.held_run = 1000 }), 'its policy falls back on a run of held outputs'],
      [grey((h) => { h.policy!.fill = 'neighbour' }), 'its policy fills the edge from the neighbouring frames'],
      [grey((h) => { h.policy!.ends = true }), 'its policy holds the track at its end knots'],
    ]
    for (const [r, why] of cases) {
      expect(greyedWhy(r)).toBe(why)
      expect(choicesOf(r)).toEqual(['record', 'none'])
      for (const v of ['skip', 'whole', 'keep', 'record', 'each'] as const) expect(decidedShots(r, values(v))).toEqual({ shots: r.shots })
      expect(decidedShots(r, values('none')).shots.every((s) => s.verdict !== 'moved' && !s.moved)).toBe(true)
      // (the setting's numbers are of readings it does not read here)
      expect(decidedShots(r, values('none')).numbers).toBeUndefined()
      expect(settingLine(r, START)).toBe('setting: the record\'s own')
      expect(settingLine(r, values('none'))).toBe('setting: no conversion')
    }
    const r = parse(JSON.stringify(handRecord()))
    expect(greyedWhy(r)).toBeUndefined()
    // the record's own value only for a record of another policy
    expect(choicesOf(r)).toEqual(['skip', 'whole', 'keep', 'none', 'each'])
    const other = grey((h) => { h.policy!.edge_deep = 4 }, false)
    expect(choicesOf(other)).toEqual(['skip', 'whole', 'keep', 'none', 'record', 'each'])
    const kept = grey((h) => { h.policy = { ...h.policy, edge: 'keep', blob: 'keep', stuck: 'keep', torn: 'keep', carried: 'keep', dragged: 'keep', held_share: 1 } }, false)
    expect(choicesOf(kept)).toEqual(['skip', 'whole', 'keep', 'none', 'each'])
    // every check at keep holds nothing, so neither its fallback nor its edge's depth decides: keep is its own
    const keptToo = grey((h) => { h.policy = { ...h.policy, edge: 'keep', blob: 'keep', stuck: 'keep', torn: 'keep', carried: 'keep', dragged: 'keep', held_share: 0.5, edge_deep: 4, drag_everywhere: true } }, false)
    expect(choicesOf(keptToo)).toEqual(['skip', 'whole', 'keep', 'none', 'each'])
    expect(settingLine(keptToo, values('keep'))).toBe('setting: converted wherever it can be, wrong frames shown')
    expect(settingLine(keptToo, START)).toBe('setting: skip wrong frames (not the record\'s own)')
  })

  /** The hand record with a bare block 5 px deep at output 10 (DEFAULT, from 8 px, does not hold it), under `policy`'s
   * changes; its held list made decide's under its own policy, so it passes the self-check. */
  const fivePx = (policy: Hand['policy'] = {}) => {
    const h = handRecord()
    h.policy = { ...h.policy, ...policy }
    const s1 = h.shots[1]!.moved! as { readings: { outputs: unknown[][] }, held: unknown[] }
    s1.readings.outputs[10] = [[0, 0.3, 0, 0, 0, 0, 0], [80, 158, 5], []]
    const raw = parse(JSON.stringify(h), false)
    s1.held = decideShot(attemptOf(raw, raw.shots[1]!)!, policyOf(raw.policy!)).held.map(({ k, t, why }) => ({ k, t, why }))
    return parse(JSON.stringify(h))
  }

  it('the record\'s own value on a record of another policy (the edge from 4 px) plays that policy, not skip\'s', () => {
    const r = fivePx({ edge_deep: 4 })
    expect(r.shots[1]!.moved!.held!.map((h) => h.k)).toEqual([10, 142, 145, 147, 150, 152, 153, 154, 155, 157, 158, 159, 160])
    expect(choicesOf(r)).toEqual(['skip', 'whole', 'keep', 'none', 'record', 'each'])
    const own = decidedShots(r, values('record')), skip = decidedShots(r, START)
    r.shots.forEach((s, i) => {
      const a = attemptOf(r, s)
      if (!a) return expect(own.shots[i]).toBe(s)
      const d = decideShot(a, policyOf(r.policy!))
      expect([own.shots[i]!.verdict, own.shots[i]!.moved?.held]).toEqual([d.verdict, d.verdict === 'moved' ? d.held.map(({ k, t, why }) => ({ k, t, why })) : undefined])
    })
    expect(own.shots[1]!.moved!.held).toEqual(r.shots[1]!.moved!.held)
    expect(skip.shots[1]!.moved!.held!.length).toBe(12)
    expect([own.numbers, skip.numbers]).toEqual([{ tried: 2, converted: 1, skipped: 13, fellBack: 0 }, { tried: 2, converted: 1, skipped: 12, fellBack: 0 }])
    expect(settingLine(r, values('record'), own.numbers)).toBe('setting: the record\'s own: shots converted 1 of 2 tried, frames skipped 13, shots over the skip limit 0')
    expect(settingLine(r, START, skip.numbers)).toBe('setting: skip wrong frames: shots converted 1 of 2 tried, frames skipped 12, shots over the skip limit 0 (not the record\'s own)')
  })

  it('wrong frames shown are counted at the panel\'s depth: the edge at keep from 4 px shows the block 5 px deep too', () => {
    const r = fivePx()
    expect(r.shots[1]!.moved!.held!.length).toBe(12)
    const at = (deep: number) => decidedShots(r, { value: 'each', acts: { ...START.acts, edge: 'keep' }, deep, fallback: true }).numbers
    expect([at(4), at(8)]).toEqual([{ tried: 2, converted: 1, skipped: 0, fellBack: 0, shown: 13 }, { tried: 2, converted: 1, skipped: 0, fellBack: 0, shown: 12 }])
  })

  it('the setting\'s line: its words and numbers, wrong frames shown when a check is at keep, the record\'s own named when it is not', () => {
    const r = parse(JSON.stringify(handRecord()))
    const line = (v: Values) => settingLine(r, v, decidedShots(r, v).numbers)
    expect(line(START)).toBe('setting: skip wrong frames: shots converted 1 of 2 tried, frames skipped 12, shots over the skip limit 0')
    expect(line(values('keep'))).toBe('setting: converted wherever it can be, wrong frames shown: shots converted 1 of 2 tried, frames skipped 0, wrong frames shown 12 (not the record\'s own)')
    expect(line(values('whole'))).toBe('setting: whole shot original if a frame is wrong: shots converted 0 of 2 tried, frames skipped 0 (not the record\'s own)')
    expect(line(values('none'))).toBe('setting: no conversion (not the record\'s own)')
    expect(line(values('record'))).toBe('setting: the record\'s own: shots converted 1 of 2 tried, frames skipped 12, shots over the skip limit 0')
    // a check at keep that holds nothing here: the 12 every check at skip would hold, the setting skips
    expect(line({ value: 'each', acts: { ...START.acts, dragged: 'keep' }, deep: 8, fallback: true })).toBe('setting: Skip (Frame edge, Made-up pixels, Stuck pixels, Torn pixels, Carried drawing), Show (Motion taken back), frame edge from 8 px, original if over 50% skipped: shots converted 1 of 2 tried, frames skipped 12, shots over the skip limit 0, wrong frames shown 0 (not the record\'s own)')
    const panel: Values = { value: 'each', acts: { ...START.acts, edge: 'keep' }, deep: 8, fallback: true }
    expect(line(panel)).toBe('setting: Skip (Made-up pixels, Stuck pixels, Torn pixels, Carried drawing, Motion taken back), Show (Frame edge), frame edge from 8 px, original if over 50% skipped: shots converted 1 of 2 tried, frames skipped 0, shots over the skip limit 0, wrong frames shown 12 (not the record\'s own)')
  })
})

// ---- the 283 real attempts as records

const RECORDS = REAL_GOLDEN ? recordsOf(REAL_GOLDEN) : []
if (!RECORDS.length) console.log('setting.test.ts: CADENCE_POLICY_GOLDEN is not set (or holds no real/): the 283 attempts are not decided')

/** What a decision says, with its rows by instant only (the dropped counts are 0 in the packed rows). */
const said = (d: Judged) => ({
  verdict: d.verdict, why: d.why, lines: d.lines, stop: d.stop, at: d.at, refuse: d.refuse, scores: d.scores, run: d.run, local: d.local, fell: d.fell,
  held: d.held.map((h) => [h.k, h.t, h.check, h.why]), rows: d.rows.map((x) => x.t), aside: d.aside.map((x) => x.t),
})

describe.skipIf(!RECORDS.length)('the page\'s values on the 283 real attempts (CADENCE_POLICY_GOLDEN/real)', () => {
  const films = RECORDS.map((x) => ({ ...x, film: parse(x.json) }))
  const attempts = films.flatMap(({ film }) => film.shots.flatMap((s) => {
    const a = attemptOf(film, s)
    return a ? [{ film, shot: s, a }] : []
  }))

  it('seven records, 283 attempts, each passes the self-check at parse; each attempt\'s readings give the file\'s decision', () => {
    expect([films.length, attempts.length, films.reduce((n, f) => n + f.film.attempts!, 0)]).toEqual([7, 283, 283])
    const names = films.flatMap((f) => f.names).sort()
    expect(names).toEqual(realCases(REAL_GOLDEN))
    let words = 0
    for (const f of films) {
      let i = 0
      for (const s of f.film.shots) {
        const a = attemptOf(f.film, s)
        if (!a) continue
        const r = realOf(REAL_GOLDEN, f.names[i++]!)
        const d = decide(a, a.inputs, DEFAULT)
        expect([r.shot, d.verdict]).toEqual([r.shot, r.decision.mode])
        expect(d.held.map((h) => [h.t, h.why])).toEqual(r.decision.held.map((h) => [h.t, h.why]))
        words += d.held.length
      }
    }
    expect(words).toBe(2585)
    console.log(`the 283 packed: ${films.map((f) => `${f.run.split('-')[0]} ${f.json.length} bytes`).join(', ')}`)
  })

  it('the packed readings decide as the full files do: the 11 policies of policies.json on every attempt and 2,000 random (policy, attempt) pairs', () => {
    const full = realCases(REAL_GOLDEN).map((name) => realInputs(realOf(REAL_GOLDEN, name)))
    expect(full.length).toBe(attempts.length)
    // the files and the records list the attempts in the same order: by run, then by frame
    const byName = new Map(realCases(REAL_GOLDEN).map((name, j) => [name, full[j]!]))
    const pairs = films.flatMap((f) => f.names).map((name, j) => ({ full: byName.get(name)!, packed: attempts[j]!.a, name }))
    let n = 0
    const differ: string[] = []
    const check = (p: Policy, j: number) => {
      const { full: x, packed: y, name } = pairs[j]!
      expect([x.count, x.tau, x.inputs.map((o) => o.t)]).toEqual([y.count, y.tau, y.inputs.map((o) => o.t)])
      if (JSON.stringify(said(decide(x, x.inputs, p))) !== JSON.stringify(said(decide(y, y.inputs, p)))) differ.push(`${name} ${JSON.stringify(p)}`)
      n++
    }
    const policies: Policy[] = [TODAY, ...Object.values(POLICIES)]
    expect(policies.length).toBe(11)
    for (const p of policies) pairs.forEach((_, j) => check(p, j))
    const r = rng(20261212)
    const acts = ['keep', 'skip', 'shot'] as const
    for (let k = 0; k < 2000; k++) {
      const pick = () => acts[Math.floor(r() * 3)]!
      const p: Policy = {
        edge: pick(), blob: pick(), stuck: pick(), torn: pick(), carried: pick(), dragged: pick(), edgeDeep: 1 + Math.floor(r() * 32),
        heldShare: [Infinity, 0.5, r()][Math.floor(r() * 3)]!, dragEverywhere: r() < 0.3,
      }
      check(p, Math.floor(r() * pairs.length))
    }
    expect([n, differ]).toEqual([11 * 283 + 2000, []])
  }, 120_000)

  it('the counts under each value: skip 241 (915 skipped, 20 by the fallback), whole 179, keep 266 (2,573 shown), shot on every check 181', () => {
    const sum = (v: Values) => {
      const ns = films.map((f) => decidedShots(f.film, v).numbers!)
      return Object.fromEntries((['tried', 'converted', 'skipped', 'fellBack', 'shown'] as const).map((k) => [k, ns.reduce((a, x) => a + (x[k] ?? 0), 0)]))
    }
    expect(sum(START)).toEqual({ tried: 283, converted: 241, skipped: 915, fellBack: 20, shown: 0 })
    expect(sum(values('whole'))).toEqual({ tried: 283, converted: 179, skipped: 0, fellBack: 0, shown: 0 })
    expect(sum(values('keep'))).toEqual({ tried: 283, converted: 266, skipped: 0, fellBack: 0, shown: 2573 })
    expect(sum(each(all('shot')))).toEqual({ tried: 283, converted: 181, skipped: 0, fellBack: 0, shown: 0 })
    expect(sum(values('none'))).toEqual({ tried: 283, converted: 0, skipped: 0, fellBack: 0, shown: 0 })
    // under the record's own policy the decided shots are the record's
    for (const f of films) {
      const own = decidedShots(f.film, values('record')).shots
      expect(own.map((s) => [s.verdict, s.moved?.held?.map((h) => [h.k, h.t, h.why])])).toEqual(f.film.shots.map((s) => [s.verdict, s.moved?.held?.map((h) => [h.k, h.t, h.why])]))
    }
  })

  it('whole never converts a shot where every check at skip holds an output, and converts only what shot on every check does', () => {
    let whole = 0, shot = 0
    for (const { a } of attempts) {
      const w = decideShot(a, 'whole').verdict === 'moved', s = decide(a, a.inputs, all('shot')).verdict === 'moved'
      if (w) expect(decide(a, a.inputs, all('skip')).held).toEqual([])
      if (w) expect(s).toBe(true)
      whole += +w
      shot += +s
    }
    expect([whole, shot]).toEqual([179, 181])
  })

  it('the values stored and loaded give the same decisions; with the fallback off no shot falls back', () => {
    const off = each(DEFAULT, false)
    const back = loaded(stored(off))
    expect(back).toEqual(off)
    for (const f of films) {
      const a = decidedShots(f.film, off), b = decidedShots(f.film, back)
      expect(b).toEqual(a)
      expect(b.numbers!.fellBack).toBe(0)
    }
    // the fallback on: the 20
    expect(films.reduce((n, f) => n + decidedShots(f.film, loaded(stored(each(DEFAULT, true)))).numbers!.fellBack, 0)).toBe(20)
  })

  it('a fault in a real attempt under keep, shot on every check and whole: refused with its words, never a throw', () => {
    const { a } = attempts.find(({ a }) => decide(a, a.inputs, all('keep')).verdict === 'moved')!
    const k = a.inputs.findIndex((o) => o.t !== Math.floor(o.t))
    const faulty = { ...a, inputs: a.inputs.map((o, j) => (j === k ? { ...o, fault: 'a call closes with no pair' } : o)) }
    const why = `refused: the output at ${a.inputs[k]!.t}: a call closes with no pair`
    for (const s of [all('keep'), all('shot'), 'whole'] as const) expect(decideShot(faulty, s)).toEqual({ verdict: 'repeat', why, held: [], fell: false })
    expect(decideShot(faulty, DEFAULT).held.some((h) => h.check === 'fault')).toBe(true)
  })

  it('the self-check is red on a real record with one reading changed and with a tried removed', () => {
    const f = films[0]!
    const raw = JSON.parse(f.json) as Hand
    const i = raw.shots.findIndex((s) => s.verdict === 'moved')
    const outs = (raw.shots[i]!.moved!.readings as { outputs: unknown[][] }).outputs
    const k = outs.findIndex((o) => o[0] !== 0)
    outs[k] = [(outs[k]![0] as number[]).map((v, j) => (j === 2 ? 101 : v)), ...outs[k]!.slice(1)]
    expect(() => parse(JSON.stringify(raw))).toThrow(`record: its readings do not give its decision at shot ${i}: the readings hold output ${k}, the record does not`)
    const lost = JSON.parse(f.json) as Hand
    const j = lost.shots.findIndex((s) => s.tried)
    delete lost.shots[j]!.tried
    expect(() => parse(JSON.stringify(lost))).toThrow(`record: the record counts ${f.film.attempts} attempts where ${f.film.attempts! - 1} shots carry readings`)
  })
})

// flags1 F3: what the player plays under the page's values (playOf), the values as a record offers them, the presets
// the panel shows
describe('the values the player plays under (F3)', () => {
  it('a value the select does not offer for a record plays as its first choice: skip, or the record\'s own for one greyed', () => {
    const r = parse(JSON.stringify(handRecord()))
    expect(offered(r, values('record'))).toEqual(START)
    expect(offered(r, values('keep'))).toEqual(values('keep'))
    const old = parse(recordText('ep'))
    expect(offered(old, START)).toEqual(values('record'))
    expect(offered(old, values('keep'))).toEqual(values('record'))
    expect(offered(old, values('none'))).toEqual(values('none'))
    // the panel's own acts stay as they were
    const panel: Values = { value: 'each', acts: { ...START.acts, edge: 'keep' }, deep: 3, fallback: false }
    expect(offered(old, panel)).toEqual({ ...panel, value: 'record' })
  })

  it('the presets the panel shows: skip is the start\'s acts, keep every check keep with no fallback; the others none', () => {
    expect(presetOf('skip')).toEqual({ acts: START.acts, deep: 8, fallback: true })
    expect(presetOf('keep')).toEqual({ acts: { edge: 'keep', blob: 'keep', stuck: 'keep', torn: 'keep', carried: 'keep', dragged: 'keep' }, deep: 8, fallback: false })
    for (const v of ['whole', 'none', 'record', 'each'] as const) expect(presetOf(v)).toBeUndefined()
    // a preset as the panel's values decides as its value
    const r = parse(JSON.stringify(handRecord()))
    for (const v of ['skip', 'keep'] as const) expect(decidedShots(r, { value: 'each', ...presetOf(v)! }).shots).toEqual(decidedShots(r, values(v)).shots)
  })

  it('each shot as decided, by its first frame; an entry the record does not hold as it is, not converted under none', () => {
    const r = parse(JSON.stringify(handRecord()))
    for (const v of ['skip', 'keep', 'whole', 'none'] as const) {
      const p = playOf(r, values(v))
      expect(p.values).toEqual(values(v))
      expect(p.shots).toEqual(decidedShots(r, values(v)).shots)
      expect(r.shots.map(p.of)).toEqual(p.shots)
    }
    const entry = { frames: [9000, 9100] as [number, number], first: 22500, outputs: 250, verdict: 'moved' as const, moved: r.shots[1]!.moved! }
    expect(playOf(r, START).of(entry)).toBe(entry)
    expect(playOf(r, values('none')).of(entry)).toEqual({ frames: [9000, 9100], first: 22500, outputs: 250, verdict: 'repeat', why: 'no conversion' })
    // a greyed record: its own shots, the value its own
    const old = parse(recordText('ep'))
    expect(playOf(old, START).values.value).toBe('record')
    expect(old.shots.map(playOf(old, START).of)).toEqual(old.shots)
  })
})
