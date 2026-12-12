/// <reference types="node" />
// (The verification of F2's repair, adopted by the lead 2026-12-12.) The verifier's own fears about the repaired
// setting.ts and the record's self-check: what a value is, the tau rule, the held words, when two policies are alike.
import type { Policy } from '../../src/gate/policy.ts'
import type { Values } from '../../src/play/setting.ts'
import type { Hand } from '../readings.ts'

import { describe, expect, it } from 'vite-plus/test'

import { CHECKS, decide, DEFAULT } from '../../src/gate/policy.ts'
import { choicesOf, decidedShots, decideShot, isValue, loaded, settingLine, START, stored } from '../../src/play/setting.ts'
import { attemptOf, parse, policyOf, selfCheck } from '../../src/record/index.ts'
import { recordText } from '../cases.ts'
import { rng } from '../gate/policy-model.ts'
import { REAL_GOLDEN } from '../gate/policy-real.ts'
import { handRecord, recordsOf } from '../readings.ts'

const RECORDS = REAL_GOLDEN ? recordsOf(REAL_GOLDEN) : []
const ACTS = ['keep', 'skip', 'shot'] as const
type RP = NonNullable<Hand['policy']>

/** a record policy (record form) from a decide policy */
const back = (p: Policy, o: { edge_deep?: number, held_share?: number, drag_everywhere?: boolean } = {}): RP => ({
  edge: p.edge, blob: p.blob, stuck: p.stuck, torn: p.torn, carried: p.carried, dragged: p.dragged,
  edge_deep: o.edge_deep ?? p.edgeDeep, fill: 'own', ends: false, held_share: o.held_share ?? (p.heldShare === Infinity ? 1 : p.heldShare),
  held_run: 1e9, drag_everywhere: o.drag_everywhere ?? p.dragEverywhere,
})
const said = (r: ReturnType<typeof decidedShots>) => r.shots.map((s) => [s.verdict, s.why, s.moved?.held?.map((h) => [h.k, h.why])])

describe('the verification of F2: hand cases (no golden)', () => {
  it('isValue and loaded: every own key, nothing inherited, nothing that only looks alike', () => {
    for (const v of ['skip', 'whole', 'keep', 'none', 'record', 'each']) expect(isValue(v)).toBe(true)
    for (const v of ['Skip', 'skip ', '', 'propertyIsEnumerable', 'isPrototypeOf', '__defineGetter__', 'toLocaleString']) expect(isValue(v)).toBe(false)
    const t = stored(START).replace('"value":"skip"', '"value":"isPrototypeOf"')
    expect(loaded(t)).toEqual(START)
  })

  it('the tau rule accepts the bounds and a null readings tau; a real record without readings still parses', () => {
    const h = handRecord()
    ;(h.shots[0] as { tried: { tau: number } }).tried.tau = 0
    expect(() => parse(JSON.stringify(h), false)).not.toThrow()
    const g = handRecord()
    ;(g.shots[0] as { tried: { tau: number } }).tried.tau = 1
    expect(() => parse(JSON.stringify(g), false)).not.toThrow()
    for (const set of ['ep', 'ys', 'tb', 'ep-default'] as const) expect(() => parse(recordText(set))).not.toThrow()
  })

  it('a held word compared: a record whose why differs only by trailing space is refused; equal words pass', () => {
    const h = handRecord()
    const held = (h.shots[1]!.moved as { held: { why: string }[] }).held
    expect(selfCheck(parse(JSON.stringify(h)))).toEqual([])
    held[3]!.why += ' '
    expect(() => parse(JSON.stringify(h))).toThrow('for other words')
  })

  it('edge keep from 4 px vs keep: the line says alike, the numbers shown differ (a numbers matter, not a decision)', () => {
    const h = handRecord()
    const s1 = h.shots[1]!.moved! as { readings: { outputs: unknown[][] }, held: unknown[] }
    s1.readings.outputs[10] = [[0, 0.3, 0, 0, 0, 0, 0], [80, 158, 5], []]
    h.policy = { ...h.policy, edge: 'keep', blob: 'keep', stuck: 'keep', torn: 'keep', carried: 'keep', dragged: 'keep', edge_deep: 4 }
    s1.held = []
    const r = parse(JSON.stringify(h))
    expect(choicesOf(r)).toEqual(['skip', 'whole', 'keep', 'none', 'each'])
    const keep = decidedShots(r, { ...START, value: 'keep' })
    const own = decidedShots(r, { ...START, value: 'record' })
    expect(said(keep)).toEqual(said(own))
    console.log('f2-verify shown under keep', keep.numbers, 'under the record\'s own', own.numbers, settingLine(r, { ...START, value: 'keep' }, keep.numbers))
  })
})

describe('the verification of F2: same reads drag_everywhere at dragged skip, and the edge depth at edge shot (hand)', () => {
  it('DEFAULT with drag_everywhere is another policy; the edge at shot from 4 px is not from 8 px', () => {
    const grey = (p: Partial<RP>) => {
      const h = handRecord()
      h.policy = { ...h.policy, ...p }
      return parse(JSON.stringify(h), false)
    }
    const everywhere = grey({ drag_everywhere: true })
    expect(choicesOf(everywhere)).toEqual(['skip', 'whole', 'keep', 'none', 'record', 'each'])
    expect(settingLine(everywhere, START)).toBe('setting: skip wrong frames (not the record\'s own)')
    const shot4 = grey({ edge: 'shot', edge_deep: 4 })
    const panel8: Values = { value: 'each', acts: { ...START.acts, edge: 'shot' }, deep: 8, fallback: true }
    expect(settingLine(shot4, panel8).endsWith('(not the record\'s own)')).toBe(true)
    expect(settingLine(shot4, { ...panel8, deep: 4 }).endsWith('(not the record\'s own)')).toBe(false)
  })
})

describe.skipIf(!RECORDS.length)('f2-verify: policies alike as decided, on the 283', () => {
  it('DEFAULT with drag_everywhere decides otherwise than skip on some real attempt (so the term matters on data)', () => {
    const fs = RECORDS.map((x) => parse(JSON.stringify({ ...JSON.parse(x.json), policy: { ...JSON.parse(x.json).policy, drag_everywhere: true } }), false))
    const differ = fs.reduce((n, f) => n + f.shots.filter((s) => {
      const a = attemptOf(f, s)
      return a && JSON.stringify(decideShot(a, DEFAULT)) !== JSON.stringify(decideShot(a, { ...DEFAULT, dragEverywhere: true }))
    }).length, 0)
    console.log(`f2-verify: DEFAULT with drag_everywhere differs from skip on ${differ} of 283`)
    expect(differ).toBeGreaterThan(0)
  })

  const base = RECORDS.map((x) => JSON.parse(x.json) as Hand)
  const film = (p: RP) => base.map((b) => parse(JSON.stringify({ ...b, policy: p }), false))

  it('when the line says the panel IS the record\'s own, every decided shot equals the record\'s own; when choices drop record, skip or keep equal it', () => {
    const r = rng(1212)
    const pick = () => ACTS[Math.floor(r() * 3)]!
    let alike = 0, lineDiffer = 0
    const bad: string[] = []
    for (let k = 0; k < 40; k++) {
      const acts = Object.fromEntries(CHECKS.map((c) => [c, k < 4 ? (['keep', 'skip', 'shot', 'skip'] as const)[k] : pick()])) as Values['acts']
      const deep = 1 + Math.floor(r() * 16), fallback = r() < 0.5
      const v: Values = { value: 'each', acts, deep, fallback }
      const p: Policy = { ...acts, edgeDeep: deep, heldShare: fallback ? 0.5 : Infinity, dragEverywhere: false }
      const skips = CHECKS.some((c) => p[c] === 'skip')
      // the fields decide does not read here, changed
      const rp = back(p, {
        edge_deep: p.edge === 'keep' ? 1 + Math.floor(r() * 32) : deep,
        held_share: skips ? (fallback ? 0.5 : 1) : r(),
        drag_everywhere: p.dragged === 'skip' ? false : r() < 0.5,
      })
      const fs = film(rp)
      const line = settingLine(fs[0]!, v)
      const differ = line.includes('(not the record\'s own)')
      if (differ) lineDiffer++
      else alike++
      const panel = fs.map((f) => said(decidedShots(f, v)))
      const own = fs.map((f) => said(decidedShots(f, { ...v, value: 'record' })))
      if (!differ && JSON.stringify(panel) !== JSON.stringify(own)) bad.push(`${JSON.stringify(rp)} line ${line}`)
      // held_share 1 with a check at skip and the fallback off: decide alike (no share is over 1), the line differs
      if (differ && skips && !fallback) expect(JSON.stringify(panel)).toBe(JSON.stringify(own))
    }
    console.log(`f2-verify: alike by the line ${alike}, said to differ ${lineDiffer}`)
    expect(bad).toEqual([])
    expect(alike).toBeGreaterThan(10)
  }, 300_000)

  it('choicesOf drops record only when skip or keep decides every attempt as the record\'s own policy does', () => {
    const r = rng(7)
    const bad: string[] = []
    let dropped = 0
    for (let k = 0; k < 30; k++) {
      const share = [0, 0.5, 1, r()][Math.floor(r() * 4)]!
      const rp: RP = k < 15
        ? { ...back({ ...DEFAULT, edge: 'keep', blob: 'keep', stuck: 'keep', torn: 'keep', carried: 'keep', dragged: 'keep' }), edge_deep: 1 + Math.floor(r() * 32), held_share: share, drag_everywhere: r() < 0.5 }
        : { ...back(DEFAULT), drag_everywhere: false, held_share: k % 2 ? 0.5 : share, edge_deep: k % 3 ? 8 : 1 + Math.floor(r() * 32) }
      const fs = film(rp)
      if (choicesOf(fs[0]!).includes('record')) continue
      dropped++
      const p = policyOf(fs[0]!.policy!)
      const atts = fs.flatMap((f) => f.shots.flatMap((s) => {
        const a = attemptOf(f, s)
        return a ? [a] : []
      }))
      const keepAll = { ...DEFAULT, edge: 'keep', blob: 'keep', stuck: 'keep', torn: 'keep', carried: 'keep', dragged: 'keep', heldShare: Infinity } as Policy
      const eq = (q: Policy) => atts.every((a) => JSON.stringify(decideShot(a, q)) === JSON.stringify(decideShot(a, p)))
      if (!eq(DEFAULT) && !eq(keepAll)) bad.push(JSON.stringify(rp))
    }
    console.log(`f2-verify: record dropped from the choices ${dropped} of 30`)
    expect(bad).toEqual([])
  }, 300_000)

  it('every real attempt passes the self-check with the words compared, under its own policy', () => {
    const fs = RECORDS.map((x) => parse(x.json))
    expect(fs.flatMap(selfCheck)).toEqual([])
    // and the decided words are those the record carries, for each moved shot (the setting plays decide's words)
    for (const f of fs) for (const s of f.shots) if (s.moved) {
      const a = attemptOf(f, s)!
      expect(decide(a, a.inputs, DEFAULT).held.map((h) => [h.k, h.why])).toEqual((s.moved.held ?? []).map((h) => [h.k, h.why]))
    }
  })
})
