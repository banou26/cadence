/** The record: what a tracker and a gate decided about a range of a video, enough to show it as the converter would
 * (render1 spec 3.2). JSON. Version 1 is written by the reference's tools/record.py and covers the range whole; version
 * 2 (analysis1 spec 6.1) may have gaps: the tab's analyst writes it a shot at a time, and a frame no shot covers is not
 * analysed and plays at its source's timing. */

import type { Counts } from '../gate/moved.ts'
import type { Policy as Decides, Input } from '../gate/policy.ts'
import type { Fraction } from './timeline.ts'
import type { Model, Track } from './track.ts'

import { callsOf } from '../gate/drag.ts'
import { decide } from '../gate/policy.ts'
import { instantsOf, nearest, stepOf, timeOf } from './timeline.ts'
import { moves } from './track.ts'

export type { Track } from './track.ts'

export type Verdict = 'moved' | 'layers' | 'repeat'

/** An output of a moved shot that the reference's policy held (`cli.held_of`): shown as its nearest source frame,
 * unmoved, the picture a shot not converted shows there. `k`: the output's index in the shot (0 is its first, the
 * timeline's `first`); `t`: its instant in the shot's frames, the double the reference wrote (`held`), which must be
 * output k's (`instantsOf`); `why`: the reference's words (`held why`). */
export type Held = { k: number, t: number, why: string }

export type Act = 'keep' | 'skip' | 'shot'

/** The policy a reference's record was made under, as its run's run.json keeps it (`cli.Policy`, its keys as written):
 * what a moved shot does with an output each check finds wrong, the edge's depth and fill, the hold at the end knots,
 * and the fallback. */
export type Policy = {
  edge: Act, blob: Act, stuck: Act, torn: Act, carried: Act, dragged: Act
  edge_deep: number
  fill: 'own' | 'neighbour'
  ends: boolean
  held_share: number
  held_run: number
  drag_everywhere: boolean
}

export const CHECKS = ['edge', 'blob', 'stuck', 'torn', 'carried', 'dragged'] as const

/** One output's readings, measured under the reference's DEFAULT whatever the run's policy (flags1 design A2): its
 * counts [made up, moved, blob, stuck blob, torn blob, carried blob, border blob], 0 at a whole instant (it has no
 * row); then, when the edge can flag, its bare block [most, count, depth] (0 for none) and its fill pieces [side,
 * depth, reading (px, null where it cannot be read), mismatch (codes)]. The counts no verdict reads are not carried. */
export type Reading = readonly [counts: readonly number[] | 0, bare?: readonly [number, number, number] | 0, pieces?: readonly (readonly [number, number, number | null, number])[]]
/** An attempt's readings: the seam's noise in codes (null where the file has none), one reading an output of the shot
 * in order, and each change of source frame [m, judged, taken back] (decide reads it at the output its call closes on). */
export type Readings = {
  tau: number | null, outputs: readonly Reading[], changes: readonly (readonly [number, number, number])[]
  /** Only the tab can have a faulty pair or have measured just the mismatch. */
  faults?: readonly (readonly [number, string])[]
  seam?: 'unsearched'
}
/** A shot whose moved attempt its record's policy refused: that attempt's tracks and readings, so another policy can
 * convert it. */
export type Tried = { tau: number, tracks: Track[], lead: number, readings: Readings }

export type Shot = {
  /** the shot's first and last frame, as indices of the range (inclusive) */
  frames: [number, number]
  /** the global index of the shot's first output and how many it has (a check: the timeline derives both) */
  first: number
  outputs: number
  /** what the gate decided; only 'moved' is converted, anything else is shown at source timing (the tab writes
   * 'repeat' for every shot it does not convert, with its reason in `why`) */
  verdict: Verdict
  /** version 2: the stage that ended the shot, in the reference's words (short, long, still, stopped, none, slow,
   * under, layers first, moved, or the gate's reason) */
  why?: string
  /** present when the verdict is 'moved' */
  moved?: {
    /** the shot's noise threshold in [0, 1] units, the double evaluate.noise returned */
    tau: number
    /** every track of the shot in the tracker's order (the readings are made in this order) */
    tracks: Track[]
    /** the index in `tracks` of the track the picture moves with */
    lead: number
    /** the outputs the policy held, in order (none: every output moved, and every record made before 11 Dec) */
    held?: Held[]
    /** (flags1) the attempt's readings, in a record that counts its attempts */
    readings?: Readings
  }
  /** (flags1) on a shot not moved: its moved attempt, which the record's policy refused */
  tried?: Tried
}

/** The frames a tab's verdicts were made on: another decode of the same file is another record (a verdict holds for
 * the frames it read). */
export type Decode = { codec: string, hardware: boolean, repair: string }

export type Record = {
  kind: 'cadence-record'
  version: 1 | 2
  /** who decided: the reference's commit and run folder, or the tab's engine and the version of its analysis */
  made: { by: 'reference' | 'tab', commit: string, run: string }
  /** first: the range's first frame in the file; size: [H, W] */
  media: { name: string, first: number, frames: number, size: [number, number] }
  /** version 2, made by the tab */
  decode?: Decode
  /** the policy of the measurements, absent on older records */
  policy?: Policy
  /** (flags1) how many shots were attempted: exactly the shots that carry readings (`moved.readings` or `tried`) */
  attempts?: number
  fpsIn: Fraction
  fpsOut: Fraction
  /** the shots in order, each covering its frames; version 1 covers 0 .. frames - 1 with no gap */
  shots: Shot[]
}

const MODELS: Model[] = ['identity', 'translation', 'similarity', 'homography']

const fail = (why: string): never => {
  throw new Error(`record: ${why}`)
}

type Json = { [key: string]: unknown }

const object = (x: unknown, what: string, keys: string[], optional: string[] = []): Json => {
  if (typeof x !== 'object' || x === null || Array.isArray(x)) fail(`${what} is not an object`)
  const o = x as Json
  for (const k of Object.keys(o)) if (!keys.includes(k) && !optional.includes(k)) fail(`${what} has an unknown field ${k}`)
  for (const k of keys) if (!(k in o)) fail(`${what} has no ${k}`)
  return o
}

const integer = (x: unknown, what: string) => (Number.isSafeInteger(x) ? (x as number) : fail(`${what} is not an integer`))
const finite = (x: unknown, what: string) => (typeof x === 'number' && Number.isFinite(x) ? x : fail(`${what} is not a finite number`))
const text = (x: unknown, what: string) => (typeof x === 'string' ? x : fail(`${what} is not a string`))
const pair = (x: unknown, what: string): [number, number] =>
  (Array.isArray(x) && x.length === 2 ? [integer(x[0], what), integer(x[1], what)] : fail(`${what} is not a pair`))

/** A moved shot's held outputs against its own outputs: each an output of the shot (0 <= k < outputs), at output k's
 * instant to the bit, in order and once. Throws with plain words. */
const checkHeld = (shot: Shot, what: string, step?: Fraction) => {
  const held = shot.moved?.held
  if (!held) return
  const ts = step && instantsOf(shot.frames[0], shot.first, shot.outputs, step)
  held.forEach((h, j) => {
    if (!(h.k >= 0 && h.k < shot.outputs)) fail(`${what}: held output ${h.k} is not one of its ${shot.outputs} outputs`)
    if (j && h.k <= held[j - 1]!.k) fail(`${what}: held output ${h.k} ${h.k === held[j - 1]!.k ? 'is held twice' : `comes after ${held[j - 1]!.k}`}`)
    if (ts && h.t !== ts[h.k]) fail(`${what}: held output ${h.k} at ${h.t} where its instant is ${ts[h.k]}`)
  })
}

const ACTS = ['keep', 'skip', 'shot']
const POLICY = [...CHECKS, 'edge_deep', 'fill', 'ends', 'held_share', 'held_run', 'drag_everywhere']

const parsePolicy = (x: unknown): Policy => {
  const p = object(x, 'policy', POLICY)
  for (const c of CHECKS) if (!ACTS.includes(p[c] as string)) fail(`policy.${c} ${String(p[c])}: one of ${ACTS.join(', ')}`)
  const deep = integer(p.edge_deep, 'policy.edge_deep')
  if (deep < 1) fail(`policy.edge_deep ${deep}: at least 1`)
  if (p.fill !== 'own' && p.fill !== 'neighbour') fail(`policy.fill ${String(p.fill)}: own or neighbour`)
  const share = finite(p.held_share, 'policy.held_share')
  if (!(share >= 0 && share <= 1)) fail(`policy.held_share ${share}: from 0 to 1`)
  for (const k of ['ends', 'drag_everywhere'] as const) if (typeof p[k] !== 'boolean') fail(`policy.${k} is not a boolean`)
  return {
    ...(Object.fromEntries(CHECKS.map((c) => [c, p[c] as Act])) as Pick<Policy, (typeof CHECKS)[number]>),
    edge_deep: deep, fill: p.fill as Policy['fill'], ends: p.ends as boolean, held_share: share,
    held_run: integer(p.held_run, 'policy.held_run'), drag_everywhere: p.drag_everywhere as boolean,
  }
}

/** The policy in a few words, for the page's line about the record: the act of each check (one word when all agree),
 * the edge's depth, and the fallback's share. */
export const policyLine = (p: Policy) => {
  const acts = new Set(CHECKS.map((c) => p[c]))
  const checks = acts.size === 1 ? `every check ${p.edge}` : CHECKS.map((c) => `${c} ${p[c]}`).join(', ')
  return `${checks}, the edge from ${p.edge_deep} px, ${p.held_share < 1 ? `the shot original past ${Math.round(p.held_share * 100)}% skipped` : 'no shot original for skips'}`
}

/** A moved attempt's tau, tracks (9 finite doubles a frame, or the identity) and a lead that moves. */
const movedOf = (m: Json, i: number, [a, b]: [number, number], size: [number, number]) => {
  if (!Array.isArray(m.tracks) || !m.tracks.length) fail(`shot ${i} has no tracks`)
  const n = b - a + 1
  const tracks = (m.tracks as unknown[]).map((y, j): Track => {
    const t = object(y, `shot ${i} track ${j}`, ['model', 'support'], ['matrices'])
    const model = t.model as Model
    if (!MODELS.includes(model)) fail(`shot ${i} track ${j} model ${String(t.model)}`)
    const track: Track = { model, support: finite(t.support, `shot ${i} track ${j} support`), size, frames: n }
    if (model === 'identity') {
      if ('matrices' in t) fail(`shot ${i} track ${j}: the identity carries no matrices`)
    } else {
      const values = t.matrices
      if (!Array.isArray(values) || values.length !== 9 * n) fail(`shot ${i} track ${j}: ${9 * n} doubles expected`)
      track.matrices = Float64Array.from(values as unknown[], (v) => finite(v, `shot ${i} track ${j} matrix`))
    }
    return track
  })
  const lead = integer(m.lead, `shot ${i} lead`)
  if (!(lead >= 0 && lead < tracks.length) || !moves(tracks[lead]!)) fail(`shot ${i}: its lead ${lead} does not name a track that moves`)
  const tau = finite(m.tau, `shot ${i} tau`)
  if (!(tau >= 0 && tau <= 1)) fail(`shot ${i} tau ${tau}: from 0 to 1`)
  return { tau, tracks, lead }
}

/** An attempt's readings beside its shot's tau: the readings' tau, where it is not null, is the shot's in codes
 * (cli.py's seam reads `evaluate.noise * 255`). decide reads the readings' tau; the tab's own gate the shot's times 255. */
const withTau = <T extends { tau: number }>(m: T, readings: Readings, i: number) => {
  if (readings.tau !== null && Math.abs(readings.tau - m.tau * 255) > 1e-9) fail(`shot ${i} readings tau ${readings.tau} where the shot's tau is ${m.tau * 255} codes`)
  return { ...m, readings }
}

const list = (x: unknown, what: string) => (Array.isArray(x) ? (x as unknown[]) : fail(`${what} is not a list`))

/** An attempt's readings in their form, one an output of the shot. Where its changes close is checked against the
 * shot's instants by `inputsOf`. */
const readingsOf = (x: unknown, what: string, outputs: number): Readings => {
  const r = object(x, what, ['tau', 'outputs', 'changes'], ['faults', 'seam'])
  if ('seam' in r && r.seam !== 'unsearched') fail(`${what} seam must be unsearched when given`)
  let previous = -1
  const faults = 'faults' in r ? list(r.faults, `${what} faults`).map((f, j): [number, string] => {
    const at = `${what} fault ${j}`
    const pair = list(f, at)
    if (pair.length !== 2) fail(`${at} is not an output and its words`)
    const k = integer(pair[0], at), words = text(pair[1], at)
    if (k <= previous || k >= outputs || !words.trim()) fail(`${at} needs its own output in order and the fault's words`)
    previous = k
    return [k, words]
  }) : undefined
  const tau = r.tau === null ? null : finite(r.tau, `${what} tau`)
  const outs = list(r.outputs, `${what} outputs`)
  if (outs.length !== outputs) fail(`${what}: ${outs.length} outputs where the shot has ${outputs}`)
  const numbers = (y: unknown, n: number) => Array.isArray(y) && y.length === n && y.every((v) => typeof v === 'number' && Number.isFinite(v))
  return {
    tau, ...(faults && { faults }), ...(r.seam === 'unsearched' && { seam: 'unsearched' as const }),
    outputs: outs.map((y, k): Reading => {
      const at = `${what} output ${k}`
      const o = list(y, at)
      if (o.length < 1 || o.length > 3) fail(`${at}: 1 to 3 readings`)
      const [c, bare, pieces] = o
      if (c !== 0 && !numbers(c, 7)) fail(`${at}: its counts are 7 numbers or 0`)
      if (o.length < 2) return [c as Reading[0]]
      if (bare !== 0 && !(numbers(bare, 3) && (bare as number[]).every(Number.isSafeInteger))) fail(`${at}: its bare block is 3 integers or 0`)
      if (o.length < 3) return [c as Reading[0], bare as Reading[1]]
      const ps = Array.isArray(pieces) ? (pieces as unknown[]) : fail(`${at}: its pieces are not a list`)
      ps.forEach((p, j) => {
        const q = p as unknown[]
        if (!(Array.isArray(q) && q.length === 4 && numbers([q[0], q[1], q[3]], 3) && (q[2] === null || numbers([q[2]], 1)))) fail(`${at} piece ${j} is not [side, depth, reading, mismatch]`)
        if (![0, 1, 2, 3].includes(q[0] as number)) fail(`${at} piece ${j}: side ${String(q[0])} is not 0 to 3`)
      })
      return [c as Reading[0], bare as Reading[1], ps as Reading[2]]
    }),
    changes: list(r.changes, `${what} changes`).map((y, j) => {
      if (!(Array.isArray(y) && y.length === 3 && y.every(Number.isSafeInteger))) fail(`${what} change ${j} is not three integers`)
      return y as [number, number, number]
    }),
  }
}

/** decide's inputs from an attempt's readings, at the shot's instants in its `count` frames: each instant; between
 * source frames its counts, those no verdict reads (repetition, ghost, ghost blob, stuck, held back, held back twice)
 * filled with 0; its edge where a reading is; each change's (taken back, judged) at the output its call closes on (the
 * first of frame m + 1 after two of frame m). Throws with plain words: counts at a whole instant or none between, a
 * change no output closes, two closing at one. */
export const inputsOf = (r: Readings, instants: readonly number[], count: number, what = 'the readings'): Input[] => {
  const ns = instants.map((t) => nearest(t, count))
  const at = new Map(callsOf(ns).map((k) => [ns[k - 1]!, k]))
  const drag = new Map<number, [number, number]>()
  const faults = new Map(r.faults)
  for (const [m, judged, taken] of r.changes) {
    const k = at.get(m)
    if (k === undefined) fail(`${what}: no output closes the change from frame ${m}`)
    if (drag.has(k!)) fail(`${what}: two changes close at output ${k}`)
    if (faults.has(k!)) fail(`${what}: a change and a fault at output ${k}`)
    drag.set(k!, [taken, judged])
  }
  return instants.map((t, k): Input => {
    const [c, bare, pieces] = r.outputs[k]!
    const whole = t === Math.floor(t)
    if (whole && c !== 0) fail(`${what} output ${k} at ${t} shows a source frame and has counts`)
    if (!whole && c === 0) fail(`${what} output ${k} at ${t} lies between source frames and has no counts`)
    const counts: Counts | undefined = c === 0 ? undefined : {
      'made up': c[0]!, 'moved': c[1]!, 'repetition': 0, 'blob': c[2]!, 'ghost': 0, 'ghost blob': 0, 'stuck': 0,
      'stuck blob': c[3]!, 'torn blob': c[4]!, 'carried blob': c[5]!, 'border blob': c[6]!, 'held back': 0, 'held back twice': 0,
    }
    const edge = bare || pieces?.length
      ? { bare: bare || [0, 0, 0] as const, pieces: (pieces ?? []).map(([side, depth, reading, mismatch]) => ({ side: side as 0 | 1 | 2 | 3, depth, reading, mismatch, ...(r.seam === 'unsearched' && { searched: false }) })) }
      : undefined
    return { t, ...(faults.has(k) && { fault: faults.get(k)! }), ...(drag.has(k) && { drag: drag.get(k)! }), ...(counts && { counts }), ...(edge && { edge }) }
  })
}

/** The record's policy as decide takes it (src/gate/policy.ts): the six acts, the edge's depth, the fallback's share,
 * the changes read alone everywhere. The fill, the end hold and `held_run` are not decide's (see `undecidable`). */
export const policyOf = (p: Policy): Decides => ({
  edge: p.edge, blob: p.blob, stuck: p.stuck, torn: p.torn, carried: p.carried, dragged: p.dragged,
  edgeDeep: p.edge_deep, heldShare: p.held_share, dragEverywhere: p.drag_everywhere,
})

/** A page policy in the record's form. The own fill, no end hold or limit on a run of held frames. */
export const policyBack = (p: Decides): Policy => ({
  edge: p.edge, blob: p.blob, stuck: p.stuck, torn: p.torn, carried: p.carried, dragged: p.dragged, edge_deep: p.edgeDeep,
  fill: 'own', ends: false, held_share: Math.min(p.heldShare, 1), held_run: 1e9, drag_everywhere: p.dragEverywhere,
})

/** Why the record's readings cannot decide it again under another policy, or undefined when they can: it carries no
 * readings; its policy changes pixels away from those the readings were measured on (the neighbours' fill, the end
 * hold); or it sets cli's `held_run`, which decide does not port. Such a record plays its own decisions only, and its
 * readings are neither checked nor read. */
export const undecidable = (r: Pick<Record, 'attempts' | 'policy'>): string | undefined =>
  r.attempts === undefined || !r.policy ? 'it carries no readings'
    : r.policy.fill !== 'own' ? 'its policy fills the edge from the neighbouring frames'
    : r.policy.ends ? 'its policy holds the track at its end knots'
    : r.policy.held_run < 1e9 ? 'its policy falls back on a run of held outputs'
    : undefined

/** An attempted shot of a record that can be decided again: its frames' count, tau in codes (0 for none) and decide's
 * inputs. Undefined for a shot not attempted, or in a record `undecidable` names. */
export const attemptOf = (r: Record, shot: Shot) => {
  const readings = shot.moved?.readings ?? shot.tried?.readings
  if (!readings || undecidable(r)) return undefined
  const count = shot.frames[1] - shot.frames[0] + 1
  const ts = instantsOf(shot.frames[0], shot.first, shot.outputs, stepOf(r.fpsIn, r.fpsOut))
  return { count, tau: readings.tau ?? 0, inputs: inputsOf(readings, ts, count, `shot ${r.shots.indexOf(shot)} readings`) }
}

/** The record proves its readings (flags1 design A2): under its own policy, decide on every attempt gives the record's
 * verdict and, on a moved shot, exactly its held outputs with their words (the setting plays decide's words). One line
 * a shot that does not; none for a record that
 * `undecidable` names (it is not decided again). */
export const selfCheck = (r: Record): string[] => {
  if (undecidable(r)) return []
  const policy = policyOf(r.policy!)
  return r.shots.flatMap((shot, i) => {
    const a = attemptOf(r, shot)
    if (!a) return []
    const says = (why: string) => [`its readings do not give its decision at shot ${i}: ${why}`]
    let d
    try {
      d = decide(a, a.inputs, policy)
    } catch (error) {
      return says(error instanceof Error ? error.message : String(error))
    }
    if (d.verdict !== shot.verdict) return says(`${d.verdict} where the record has ${shot.verdict}`)
    if (d.verdict !== 'moved') return []
    const mine = new Map(d.held.map((h) => [h.k, h.why])), theirs = new Map((shot.moved!.held ?? []).map((h) => [h.k, h.why]))
    const extra = [...mine.keys()].find((k) => !theirs.has(k)), lost = [...theirs.keys()].find((k) => !mine.has(k))
    const other = [...mine].find(([k, why]) => theirs.has(k) && theirs.get(k) !== why)
    return extra !== undefined && (lost === undefined || extra < lost) ? says(`the readings hold output ${extra}, the record does not`)
      : lost !== undefined ? says(`the record holds output ${lost}, the readings do not`)
      : other ? says(`the readings hold output ${other[0]} for other words`)
      : []
  })
}

/** One shot of a record. Without `step` there is no timeline's check (a golden case holds one shot): a held output is
 * then checked to be an output of the shot, in order and once, but not against its instant. */
export const parseShot = (x: unknown, i: number, size: [number, number], step?: Fraction): Shot => {
  const s = object(x, `shot ${i}`, ['frames', 'first', 'outputs', 'verdict'], ['moved', 'why', 'tried'])
  const [a, b] = pair(s.frames, `shot ${i} frames`)
  const verdict = s.verdict as Verdict
  if (verdict !== 'moved' && verdict !== 'layers' && verdict !== 'repeat') fail(`shot ${i} verdict ${String(verdict)}`)
  const shot: Shot = { frames: [a, b], first: integer(s.first, `shot ${i} first`), outputs: integer(s.outputs, `shot ${i} outputs`), verdict }
  if ('why' in s) shot.why = text(s.why, `shot ${i} why`)
  if ((verdict === 'moved') !== ('moved' in s)) fail(`shot ${i}: a moved shot has its tracks, and only a moved one`)
  if (verdict === 'moved' && 'tried' in s) fail(`shot ${i}: a moved shot has no tried`)
  if ('tried' in s) {
    const t = object(s.tried, `shot ${i} tried`, ['tau', 'tracks', 'lead', 'readings'])
    shot.tried = withTau(movedOf(t, i, [a, b], size), readingsOf(t.readings, `shot ${i} tried readings`, shot.outputs), i)
  }
  if (verdict === 'moved') {
    const m = object(s.moved, `shot ${i} moved`, ['tau', 'tracks', 'lead'], ['held', 'readings'])
    shot.moved = movedOf(m, i, [a, b], size)
    if ('held' in m) {
      if (!Array.isArray(m.held)) fail(`shot ${i} held is not a list`)
      shot.moved.held = (m.held as unknown[]).map((y, j): Held => {
        const h = object(y, `shot ${i} held ${j}`, ['k', 't', 'why'])
        return { k: integer(h.k, `shot ${i} held ${j} k`), t: finite(h.t, `shot ${i} held ${j} t`), why: text(h.why, `shot ${i} held ${j} why`) }
      })
      checkHeld(shot, `shot ${i}`, step)
    }
    if ('readings' in m) shot.moved = withTau(shot.moved, readingsOf(m.readings, `shot ${i} readings`, shot.outputs), i)
  }
  return shot
}

/** A shot's first output and count in a range of `frames` frames, as the timeline gives them whatever the other shots
 * are: the outputs whose nearest frame is in it (render.nearest), and in the shot that ends the range every one before
 * its end (episode._instants). Equal to `outputsOf` on a whole cut list. */
export const outputsIn = (a: number, b: number, frames: number, step: Fraction) => {
  const [p, q] = step
  const before = (t: number, n: number) => Math.floor(t + 0.5) < n
  let k = Math.max(0, Math.floor(((a - 0.5) * q) / p) - 2)
  while (before(timeOf(k, step), a)) k++
  let end = k
  while (timeOf(end, step) < b + 1 && (b === frames - 1 || before(timeOf(end, step), b + 1))) end++
  return { first: k, outputs: end - k }
}

/** A record from its JSON: the kind, the version (1 or 2; any other throws `unknown record version`), shots in order
 * that do not overlap and, in version 1, cover the range with no gap; `first` and `outputs` as the timeline derives them
 * (else a record of another rate or cut list); moved shots with their tracks (9 finite doubles a frame, or the
 * identity) and a `lead` that moves; a moved shot's held outputs each an output of it at its own instant, in order and
 * once; the policy as run.json keeps it. A record with neither (made before 11 Dec) reads as it always did. Unknown
 * fields throw, so a later version is never half understood. A track's matrices are a Float64Array: every double as
 * written. A record that counts its `attempts` carries the readings of each (a moved shot's `moved.readings`, a refused
 * one's `tried`), each checked in plain words, and with `check` (the page's) it must pass `selfCheck`: its first failure
 * is thrown. */
export const parse = (json: string, check = true): Record => {
  const r = object(JSON.parse(json), 'the record', ['kind', 'version', 'made', 'media', 'fpsIn', 'fpsOut', 'shots'], ['decode', 'policy', 'attempts'])
  if (r.kind !== 'cadence-record') fail(`kind ${String(r.kind)}`)
  if (r.version !== 1 && r.version !== 2) throw new Error(`unknown record version ${String(r.version)}`)
  const version = r.version
  if (version === 1 && 'decode' in r) fail('a version 1 record has no decode')
  const made = object(r.made, 'made', ['by', 'commit', 'run'])
  if (made.by !== 'reference' && made.by !== 'tab') fail(`made by ${String(made.by)}`)
  const media = object(r.media, 'media', ['name', 'first', 'frames', 'size'])
  const size = pair(media.size, 'media.size')
  const frames = integer(media.frames, 'media.frames')
  const fpsIn = pair(r.fpsIn, 'fpsIn'), fpsOut = pair(r.fpsOut, 'fpsOut')
  if (!Array.isArray(r.shots) || (version === 1 && !r.shots.length)) fail('no shots')
  const step = stepOf(fpsIn, fpsOut)
  let next = 0
  const shots = (r.shots as unknown[]).map((x, i): Shot => {
    const shot = parseShot(x, i, size)
    const [a, b] = shot.frames
    if ((version === 1 ? a !== next : a < next) || b < a || b >= frames) fail(`shot ${i} covers ${a} .. ${b} where ${next} was next`)
    next = b + 1
    const want = outputsIn(a, b, frames, step)
    if (shot.first !== want.first || shot.outputs !== want.outputs) {
      fail(`shot ${i}: outputs ${shot.first} + ${shot.outputs} where the timeline gives ${want.first} + ${want.outputs}`)
    }
    checkHeld(shot, `shot ${i}`, step)
    return shot
  })
  if (version === 1 && next !== frames) fail(`the shots cover ${next} frames of ${frames}`)
  let decode: Decode | undefined
  if ('decode' in r) {
    const d = object(r.decode, 'decode', ['codec', 'hardware', 'repair'])
    if (typeof d.hardware !== 'boolean') fail('decode.hardware is not a boolean')
    decode = { codec: text(d.codec, 'decode.codec'), hardware: d.hardware as boolean, repair: text(d.repair, 'decode.repair') }
  }
  const record: Record = {
    kind: 'cadence-record', version,
    made: { by: made.by as 'reference' | 'tab', commit: text(made.commit, 'made.commit'), run: text(made.run, 'made.run') },
    media: { name: text(media.name, 'media.name'), first: integer(media.first, 'media.first'), frames, size },
    ...(decode && { decode }),
    ...('policy' in r && { policy: parsePolicy(r.policy) }),
    ...('attempts' in r && { attempts: integer(r.attempts, 'attempts') }),
    fpsIn, fpsOut, shots,
  }
  checkAttempts(record, step)
  if (check) {
    const bad = selfCheck(record)
    if (bad.length) fail(bad[0]!)
  }
  return record
}

/** The count of attempts against the shots that carry readings (a lost `tried` cannot pass for a shot never
 * attempted), every moved shot's readings, the policy beside them, and each attempt's readings against its instants. */
const checkAttempts = (r: Record, step: Fraction) => {
  const tried = r.shots.flatMap((s, i) => (s.moved?.readings ?? s.tried ? [i] : []))
  if (r.attempts === undefined) {
    if (tried.length) fail(`shot ${tried[0]} carries readings in a record that does not count its attempts`)
    return
  }
  if (r.attempts < 0) fail(`attempts ${r.attempts} is not a count`)
  const bare = r.shots.findIndex((s) => s.moved && !s.moved.readings)
  if (bare >= 0) fail(`shot ${bare} is moved and carries no readings, in a record that counts its attempts`)
  if (tried.length !== r.attempts) fail(`the record counts ${r.attempts} attempts where ${tried.length === 1 ? '1 shot carries' : `${tried.length} shots carry`} readings`)
  if (!r.policy) fail('a record with readings names its policy')
  for (const i of tried) {
    const s = r.shots[i]!
    const readings = s.moved?.readings ?? s.tried!.readings
    if ((readings.faults || readings.seam) && (r.made.by !== 'tab' || r.version !== 2)) fail(`shot ${i}: only a tab record can carry faults or an unsearched seam`)
    inputsOf(readings, instantsOf(s.frames[0], s.first, s.outputs, step), s.frames[1] - s.frames[0] + 1, `shot ${i} readings`)
  }
}

/** A record as JSON that `parse` gives back equal: a track's doubles as numbers (each prints as the shortest text
 * that reads back to its bits). */
const tracksOf = (tracks: Track[]) => tracks.map((t) => ({ model: t.model, support: t.support, ...(t.matrices && { matrices: Array.from(t.matrices) }) }))

export const stringify = (r: Record) => JSON.stringify({
  ...r,
  shots: r.shots.map((s) => ({
    ...s,
    ...(s.moved && { moved: { ...s.moved, tracks: tracksOf(s.moved.tracks) } }),
    ...(s.tried && { tried: { ...s.tried, tracks: tracksOf(s.tried.tracks) } }),
  })),
})

/** The frames the record's shots cover, as ranges [a, b] (inclusive) in order, touching shots joined. */
export const analysed = (r: Record): [number, number][] => {
  const out: [number, number][] = []
  for (const { frames: [a, b] } of r.shots) {
    const last = out.at(-1)
    if (last && last[1] + 1 === a) last[1] = b
    else out.push([a, b])
  }
  return out
}

/** The record with one more shot, whole, in its place among the others (version 2: the tab's record grows a shot at a
 * time). A shot that overlaps one the record holds, or whose outputs are not the timeline's, throws. */
export const withShot = (r: Record, shot: Shot): Record => {
  const [a, b] = shot.frames
  if (a < 0 || b < a || b >= r.media.frames) fail(`a shot of ${a} .. ${b} in ${r.media.frames} frames`)
  const want = outputsIn(a, b, r.media.frames, stepOf(r.fpsIn, r.fpsOut))
  if (shot.first !== want.first || shot.outputs !== want.outputs) fail(`a shot of ${a} .. ${b}: outputs ${shot.first} + ${shot.outputs} where the timeline gives ${want.first} + ${want.outputs}`)
  checkHeld(shot, `a shot of ${a} .. ${b}`, stepOf(r.fpsIn, r.fpsOut))
  let i = 0
  while (i < r.shots.length && r.shots[i]!.frames[0] < a) i++
  const before = r.shots[i - 1], after = r.shots[i]
  if ((before && before.frames[1] >= a) || (after && after.frames[0] <= b)) fail(`a shot of ${a} .. ${b} overlaps one the record holds`)
  const readings = shot.moved?.readings ?? shot.tried?.readings
  if (r.attempts !== undefined && shot.moved && !readings) fail(`a shot of ${a} .. ${b} is moved without readings`)
  const attempted = r.attempts !== undefined && readings ? { attempts: r.attempts + 1 } : {}
  return { ...r, ...attempted, version: 2, shots: [...r.shots.slice(0, i), shot, ...r.shots.slice(i)] }
}
