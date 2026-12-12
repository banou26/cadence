/** The record: what a tracker and a gate decided about a range of a video, enough to show it as the converter would
 * (render1 spec 3.2). JSON. Version 1 is written by the reference's tools/record.py and covers the range whole; version
 * 2 (analysis1 spec 6.1) may have gaps: the tab's analyst writes it a shot at a time, and a frame no shot covers is not
 * analysed and plays at its source's timing. */

import type { Fraction } from './timeline.ts'
import type { Model, Track } from './track.ts'

import { instantsOf, stepOf, timeOf } from './timeline.ts'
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
  }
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
  /** the policy a reference's run was made under (none: a run made before 11 Dec, or the tab's record) */
  policy?: Policy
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

const policyOf = (x: unknown): Policy => {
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
  return `${checks}, the edge from ${p.edge_deep} px, ${p.held_share < 1 ? `the original past ${Math.round(p.held_share * 100)}% held` : 'no fallback'}`
}

/** One shot of a record. Without `step` there is no timeline's check (a golden case holds one shot): a held output is
 * then checked to be an output of the shot, in order and once, but not against its instant. */
export const parseShot = (x: unknown, i: number, size: [number, number], step?: Fraction): Shot => {
  const s = object(x, `shot ${i}`, ['frames', 'first', 'outputs', 'verdict'], ['moved', 'why'])
  const [a, b] = pair(s.frames, `shot ${i} frames`)
  const verdict = s.verdict as Verdict
  if (verdict !== 'moved' && verdict !== 'layers' && verdict !== 'repeat') fail(`shot ${i} verdict ${String(verdict)}`)
  const shot: Shot = { frames: [a, b], first: integer(s.first, `shot ${i} first`), outputs: integer(s.outputs, `shot ${i} outputs`), verdict }
  if ('why' in s) shot.why = text(s.why, `shot ${i} why`)
  if ((verdict === 'moved') !== ('moved' in s)) fail(`shot ${i}: a moved shot has its tracks, and only a moved one`)
  if (verdict === 'moved') {
    const m = object(s.moved, `shot ${i} moved`, ['tau', 'tracks', 'lead'], ['held'])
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
    shot.moved = { tau: finite(m.tau, `shot ${i} tau`), tracks, lead }
    if ('held' in m) {
      if (!Array.isArray(m.held)) fail(`shot ${i} held is not a list`)
      shot.moved.held = (m.held as unknown[]).map((y, j): Held => {
        const h = object(y, `shot ${i} held ${j}`, ['k', 't', 'why'])
        return { k: integer(h.k, `shot ${i} held ${j} k`), t: finite(h.t, `shot ${i} held ${j} t`), why: text(h.why, `shot ${i} held ${j} why`) }
      })
      checkHeld(shot, `shot ${i}`, step)
    }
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
 * written. */
export const parse = (json: string): Record => {
  const r = object(JSON.parse(json), 'the record', ['kind', 'version', 'made', 'media', 'fpsIn', 'fpsOut', 'shots'], ['decode', 'policy'])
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
  return {
    kind: 'cadence-record', version,
    made: { by: made.by as 'reference' | 'tab', commit: text(made.commit, 'made.commit'), run: text(made.run, 'made.run') },
    media: { name: text(media.name, 'media.name'), first: integer(media.first, 'media.first'), frames, size },
    ...(decode && { decode }),
    ...('policy' in r && { policy: policyOf(r.policy) }),
    fpsIn, fpsOut, shots,
  }
}

/** A record as JSON that `parse` gives back equal: a track's doubles as numbers (each prints as the shortest text
 * that reads back to its bits). */
export const stringify = (r: Record) => JSON.stringify({
  ...r,
  shots: r.shots.map((s) => ({
    ...s,
    ...(s.moved && { moved: { ...s.moved, tracks: s.moved.tracks.map((t) => ({ model: t.model, support: t.support, ...(t.matrices && { matrices: Array.from(t.matrices) }) })) } }),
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
  return { ...r, version: 2, shots: [...r.shots.slice(0, i), shot, ...r.shots.slice(i)] }
}
