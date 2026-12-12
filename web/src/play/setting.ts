/** What the page plays where a check finds an output wrong (the owner, 11 Dec 2026: "users can choose to have frame
 * perfect, or skipped frames, or whole scene discarded"; flags1 design A1, A4, A5): the page's values, what each
 * decides, and a record's shots decided again on its readings, with the setting's numbers and line. Pure: no DOM, no
 * worker. The page stores its VALUES, never a Policy (JSON writes a fallback of Infinity as null). */

import type { Act, Check, Held as Holds, Input, Policy } from '../gate/policy.ts'
import type { Record as Film, Shot } from '../record/index.ts'

import { CHECKS, decide, DEFAULT, skips } from '../gate/policy.ts'
import { attemptOf, policyLine, policyOf, undecidable } from '../record/index.ts'

/** The select's values, in its order: `skip` (DEFAULT, the start), `whole` (the whole shot original if any check finds
 * an output wrong), `keep` (every check keep: converted wherever it can be, wrong frames shown), `none` (no
 * conversion), `record` (the record's own policy), `each` (the panel's acts, depth and fallback). */
export type Value = 'skip' | 'whole' | 'keep' | 'none' | 'record' | 'each'
export const WORDS: Readonly<Record<Value, string>> = {
  skip: 'Skip wrong frames (recommended)',
  whole: 'Whole shot original if a frame is wrong',
  keep: 'Converted wherever it can be, wrong frames shown',
  none: 'No conversion',
  record: 'The record\'s own',
  each: 'Each check',
}
/** Whether `x` is one of the page's values (for `?setting=` and the stored text): its own keys only, never a name
 * every object has (`toString`, `constructor`, `__proto__`). */
export const isValue = (x: unknown): x is Value => typeof x === 'string' && Object.hasOwn(WORDS, x)
const LINE: Readonly<Record<Exclude<Value, 'each'>, string>> = {
  skip: 'skip wrong frames', whole: 'whole shot original if a frame is wrong', keep: 'converted wherever it can be, wrong frames shown',
  none: 'no conversion', record: 'the record\'s own',
}

/** What the page stores: the value, and the panel's six acts, the edge's depth (1 to 32 px) and the fallback (on: the
 * original when over half of the outputs between source frames are skipped). The panel's are read under `each` only. */
export type Values = { value: Value, acts: Readonly<Record<Check, Act>>, deep: number, fallback: boolean }
export const START: Values = { value: 'skip', acts: { edge: 'skip', blob: 'skip', stuck: 'skip', torn: 'skip', carried: 'skip', dragged: 'skip' }, deep: DEFAULT.edgeDeep, fallback: true }

const allOf = (act: Act): Policy => ({ ...(Object.fromEntries(CHECKS.map((c) => [c, act])) as Record<Check, Act>), edgeDeep: DEFAULT.edgeDeep, heldShare: Infinity, dragEverywhere: false })
const KEEP = allOf('keep'), SHOT = allOf('shot'), SKIP = allOf('skip')

/** A setting as decided: a policy for decide; `whole`; `none`; or `own`, the record's decisions as they are (a record
 * `undecidable` names, under any value but none). */
export type Setting = { kind: 'policy', policy: Policy } | { kind: 'whole' } | { kind: 'none' } | { kind: 'own' }
export const settingOf = (r: Film, v: Values): Setting => {
  if (v.value === 'none') return { kind: 'none' }
  if (undecidable(r)) return { kind: 'own' }
  switch (v.value) {
    case 'skip': return { kind: 'policy', policy: DEFAULT }
    case 'keep': return { kind: 'policy', policy: KEEP }
    case 'whole': return { kind: 'whole' }
    case 'record': return { kind: 'policy', policy: policyOf(r.policy!) }
    case 'each': return { kind: 'policy', policy: { ...v.acts, edgeDeep: v.deep, heldShare: v.fallback ? DEFAULT.heldShare : Infinity, dragEverywhere: false } }
  }
}

/** Whether two policies decide alike, by what decide reads (policy.ts): the fallback only where a check skips (else
 * nothing is held), the edge's depth only where the edge is not keep, `dragEverywhere` only where dragged is skip. */
const same = (p: Policy, q: Policy) => {
  const read = (x: Policy) => [x.edge === 'keep' ? 0 : x.edgeDeep, skips(x) ? x.heldShare : Infinity, x.dragged === 'skip' && x.dragEverywhere]
  const [a, b] = [read(p), read(q)]
  return CHECKS.every((c) => p[c] === q[c]) && a.every((v, j) => v === b[j])
}

/** One attempt as decide takes it: its frames' count, tau in codes, its outputs in order. */
export type Attempt = { count: number, tau: number, inputs: readonly Input[] }
export type Decided = { verdict: 'moved' | 'repeat', why: string, held: Holds[], fell: boolean }

/** One attempt under a policy or `whole`, never throwing for a fault: where an input has a fault and the policy holds
 * nothing (keep, shot, a panel with no check at skip) the shot is refused with the fault's words (decide would throw);
 * a policy that skips holds that output, as decide does. `whole` is two decides: the shot converts only when shot on
 * every check converts it AND every check at skip, with no fallback, holds nothing; so it shows no output any check at
 * skip would hold (the reference's shot on every check can: its carried check reads two frame pairs). */
export const decideShot = (a: Attempt, p: Policy | 'whole'): Decided => {
  if (p === 'whole') {
    const shot = decideShot(a, SHOT)
    if (shot.verdict !== 'moved') return shot
    const held = decide(a, a.inputs, SKIP).held
    if (!held.length) return shot
    return { verdict: 'repeat', why: `refused: ${held.length === 1 ? 'an output' : `${held.length} outputs`} a check finds wrong, the first: ${held[0]!.why}`, held: [], fell: false }
  }
  const fault = skips(p) ? undefined : a.inputs.find((o) => o.fault !== undefined)
  if (fault) return { verdict: 'repeat', why: `refused: the output at ${fault.t}: ${fault.fault}`, held: [], fell: false }
  const d = decide(a, a.inputs, p)
  return { verdict: d.verdict, why: d.why, held: d.held, fell: d.fell }
}

/** The setting's own numbers over the record's attempts: tried, converted, outputs skipped in the converted shots, the
 * attempts the fallback made original, and when any check is at keep the outputs that every check at skip (no
 * fallback, the same depth) would hold in the shots converted and the setting shows. */
export type Numbers = { tried: number, converted: number, skipped: number, fellBack: number, shown?: number }

const notConverted = (s: Shot, why: string): Shot => ({ frames: s.frames, first: s.first, outputs: s.outputs, verdict: 'repeat', why })

/** The record's shots under the page's values, for the queue (qshotOf). An attempt is decided again: one that converts
 * is a moved Shot with the held list in the record's form (from `tried` for an attempt the record refused), one that
 * does not a repeat with the decision's words; a shot not attempted is as the record has it. `none`: no shot moved. A
 * record `undecidable` names: its own shots (no numbers). */
export const decidedShots = (r: Film, v: Values): { shots: Shot[], numbers?: Numbers } => {
  const s = settingOf(r, v)
  if (s.kind === 'own') return { shots: r.shots }
  if (s.kind === 'none') {
    const shots = r.shots.map((x) => (x.verdict === 'moved' ? notConverted(x, 'no conversion') : x))
    return { shots, ...(!undecidable(r) && { numbers: { tried: r.attempts!, converted: 0, skipped: 0, fellBack: 0 } }) }
  }
  const p = s.kind === 'whole' ? 'whole' : s.policy
  const keeps = p !== 'whole' && CHECKS.some((c) => p[c] === 'keep')
  const n: Numbers = { tried: 0, converted: 0, skipped: 0, fellBack: 0, ...(keeps && { shown: 0 }) }
  const shots = r.shots.map((x): Shot => {
    const a = attemptOf(r, x)
    if (!a) return x
    n.tried++
    const d = decideShot(a, p)
    if (d.fell) n.fellBack++
    if (d.verdict !== 'moved') return notConverted(x, d.why)
    n.converted++
    n.skipped += d.held.length
    if (keeps) {
      const mine = new Set(d.held.map((h) => h.k))
      n.shown! += decide(a, a.inputs, { ...SKIP, edgeDeep: (p as Policy).edgeDeep }).held.filter((h) => !mine.has(h.k)).length
    }
    const m = x.moved ?? x.tried!
    return { frames: x.frames, first: x.first, outputs: x.outputs, verdict: 'moved', moved: { tau: m.tau, tracks: m.tracks, lead: m.lead, held: d.held.map(({ k, t, why }) => ({ k, t, why })) } }
  })
  return { shots, numbers: n }
}

/** Why the setting cannot decide the record again (it is greyed, and plays its own decisions), or undefined. */
export const greyedWhy = (r: Film) => undecidable(r)

/** The values the select offers for a record: a greyed one its own and none; else the four, the record's own only when
 * its policy is neither skip's nor keep's, and the panel. */
export const choicesOf = (r: Film): Value[] => {
  if (undecidable(r)) return ['record', 'none']
  const p = policyOf(r.policy!)
  const another = !same(p, DEFAULT) && !same(p, KEEP)
  return ['skip', 'whole', 'keep', 'none', ...(another ? ['record' as const] : []), 'each']
}

/** The values a record plays under: those given when the select offers their value for it, else its first choice
 * (skip; the record's own for one greyed). The panel's acts, depth and fallback stay as given. */
export const offered = (r: Film, v: Values): Values => {
  const choices = choicesOf(r)
  return choices.includes(v.value) ? v : { ...v, value: choices[0]! }
}

/** The acts, depth and fallback a preset value is, for the panel to show (skip: DEFAULT's; keep: every check keep, no
 * fallback); undefined for a value that is no set of acts. */
export const presetOf = (value: Value): Omit<Values, 'value'> | undefined =>
  value === 'skip' ? { acts: START.acts, deep: START.deep, fallback: START.fallback }
    : value === 'keep' ? { acts: Object.fromEntries(CHECKS.map((c) => [c, 'keep'])) as Record<Check, Act>, deep: KEEP.edgeDeep, fallback: false }
      : undefined

/** What the player plays under the page's values (flags1 A4): the values as the record offers them (`offered`), its
 * shots and the setting's numbers (`decidedShots`), and `of`: a shot of the player's timeline as decided, the record's
 * by its first frame; an entry of a record that grows, which the record does not hold, as it is (under none, not
 * converted). */
export const playOf = (r: Film, v: Values) => {
  const values = offered(r, v)
  const { shots, numbers } = decidedShots(r, values)
  const by = new Map(shots.map((s) => [s.frames[0], s]))
  const of = (s: Shot): Shot => by.get(s.frames[0]) ?? (values.value === 'none' && s.verdict === 'moved' ? notConverted(s, 'no conversion') : s)
  return { values, shots, numbers, of }
}

/** The page's line for the setting: its words, its numbers when given, `wrong frames shown` when a check is at keep,
 * and for a record that can be decided again, `(not the record's own)` when what plays is not its policy. */
export const settingLine = (r: Film, v: Values, n?: Numbers) => {
  const s = settingOf(r, v)
  if (s.kind === 'own') return 'setting: the record\'s own'
  const differ = undecidable(r) || (s.kind === 'policy' && same(s.policy, policyOf(r.policy!))) ? '' : ' (not the record\'s own)'
  if (s.kind === 'none') return `setting: no conversion${differ}`
  const words = v.value === 'each' && s.kind === 'policy' ? policyLine(policyBack(s.policy)) : LINE[v.value as Exclude<Value, 'each'>]
  const numbers = n ? `: shots converted ${n.converted} of ${n.tried} tried, outputs skipped ${n.skipped}, original by the setting ${n.fellBack}${n.shown === undefined ? '' : `, wrong frames shown ${n.shown}`}` : ''
  return `setting: ${words}${numbers}${differ}`
}

/** A decide policy in the record's form, for its words (`policyLine`): the own fill, no end hold, no held run. */
const policyBack = (p: Policy): NonNullable<Film['policy']> => ({
  edge: p.edge, blob: p.blob, stuck: p.stuck, torn: p.torn, carried: p.carried, dragged: p.dragged, edge_deep: p.edgeDeep,
  fill: 'own', ends: false, held_share: Math.min(p.heldShare, 1), held_run: 1e9, drag_everywhere: p.dragEverywhere,
})

/** The page's values as stored (one localStorage key). */
export const stored = (v: Values) => JSON.stringify({ value: v.value, acts: Object.fromEntries(CHECKS.map((c) => [c, v.acts[c]])), deep: v.deep, fallback: v.fallback })

const ACTS: readonly string[] = ['keep', 'skip', 'shot']
const isObject = (x: unknown, keys: readonly string[]): x is { [k: string]: unknown } =>
  typeof x === 'object' && x !== null && !Array.isArray(x) && Object.keys(x).length === keys.length && keys.every((k) => k in x)

/** The page's values from their stored text; anything else (none, not JSON, a field missing, unknown or out of range)
 * gives START. */
export const loaded = (text: string | null | undefined): Values => {
  let x: unknown
  try {
    x = JSON.parse(text ?? '')
  } catch {
    return START
  }
  if (!isObject(x, ['value', 'acts', 'deep', 'fallback']) || !isObject(x.acts, CHECKS)) return START
  const acts = x.acts
  if (!isValue(x.value) || !CHECKS.every((c) => ACTS.includes(acts[c] as string))) return START
  if (!(Number.isInteger(x.deep) && (x.deep as number) >= 1 && (x.deep as number) <= 32) || typeof x.fallback !== 'boolean') return START
  return { value: x.value as Value, acts: Object.fromEntries(CHECKS.map((c) => [c, acts[c]])) as Record<Check, Act>, deep: x.deep as number, fallback: x.fallback }
}
