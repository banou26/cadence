/** The record: what a tracker and a gate decided about a range of a video, enough to show it as the converter would
 * (spec 3.2). JSON, version 1, written by the reference's tools/record.py; later by the tab's own engine. */

import type { Fraction } from './timeline.ts'
import type { Model, Track } from './track.ts'

import { outputsOf, stepOf } from './timeline.ts'
import { moves } from './track.ts'

export type { Track } from './track.ts'

export type Verdict = 'moved' | 'layers' | 'repeat'

export type Shot = {
  /** the shot's first and last frame, as indices of the range (inclusive) */
  frames: [number, number]
  /** the global index of the shot's first output and how many it has (a check: the timeline derives both) */
  first: number
  outputs: number
  /** what the gate decided; only 'moved' is converted in this slice, anything else is shown repeated */
  verdict: Verdict
  /** present when the verdict is 'moved' */
  moved?: {
    /** the shot's noise threshold in [0, 1] units, the double evaluate.noise returned */
    tau: number
    /** every track of the shot in the tracker's order (the readings are made in this order) */
    tracks: Track[]
    /** the index in `tracks` of the track the picture moves with */
    lead: number
  }
}

export type Record = {
  kind: 'cadence-record'
  version: 1
  /** who decided: the reference's commit and run folder, later the tab's own engine and its version */
  made: { by: 'reference' | 'tab', commit: string, run: string }
  /** first: the range's first frame in the file; size: [H, W] */
  media: { name: string, first: number, frames: number, size: [number, number] }
  fpsIn: Fraction
  fpsOut: Fraction
  /** every shot of the range in order, covering frames 0 .. frames - 1 with no gap */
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

/** One shot of a record, without the timeline's check (a golden case holds one). */
export const parseShot = (x: unknown, i: number, size: [number, number]): Shot => {
  const s = object(x, `shot ${i}`, ['frames', 'first', 'outputs', 'verdict'], ['moved'])
  const [a, b] = pair(s.frames, `shot ${i} frames`)
  const verdict = s.verdict as Verdict
  if (verdict !== 'moved' && verdict !== 'layers' && verdict !== 'repeat') fail(`shot ${i} verdict ${String(verdict)}`)
  const shot: Shot = { frames: [a, b], first: integer(s.first, `shot ${i} first`), outputs: integer(s.outputs, `shot ${i} outputs`), verdict }
  if ((verdict === 'moved') !== ('moved' in s)) fail(`shot ${i}: a moved shot has its tracks, and only a moved one`)
  if (verdict === 'moved') {
    const m = object(s.moved, `shot ${i} moved`, ['tau', 'tracks', 'lead'])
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
  }
  return shot
}

/** A record from its JSON: the kind, the version (any other throws `unknown record version`), shots that cover the
 * range in order, `first` and `outputs` as the timeline derives them (else a record of another rate or cut list),
 * moved shots with their tracks (9 finite doubles a frame, or the identity) and a `lead` that moves. Unknown fields
 * throw, so a later version is never half understood. A track's matrices are a Float64Array: every double as written. */
export const parse = (json: string): Record => {
  const r = object(JSON.parse(json), 'the record', ['kind', 'version', 'made', 'media', 'fpsIn', 'fpsOut', 'shots'])
  if (r.kind !== 'cadence-record') fail(`kind ${String(r.kind)}`)
  if (r.version !== 1) throw new Error(`unknown record version ${String(r.version)}`)
  const made = object(r.made, 'made', ['by', 'commit', 'run'])
  if (made.by !== 'reference' && made.by !== 'tab') fail(`made by ${String(made.by)}`)
  const media = object(r.media, 'media', ['name', 'first', 'frames', 'size'])
  const size = pair(media.size, 'media.size')
  const frames = integer(media.frames, 'media.frames')
  const fpsIn = pair(r.fpsIn, 'fpsIn'), fpsOut = pair(r.fpsOut, 'fpsOut')
  if (!Array.isArray(r.shots) || !r.shots.length) fail('no shots')
  let next = 0
  const shots = (r.shots as unknown[]).map((x, i): Shot => {
    const shot = parseShot(x, i, size)
    const [a, b] = shot.frames
    if (a !== next || b < a) fail(`shot ${i} covers ${a} .. ${b} where ${next} was next`)
    next = b + 1
    return shot
  })
  if (next !== frames) fail(`the shots cover ${next} frames of ${frames}`)
  const timeline = outputsOf(shots.map((s) => s.frames), stepOf(fpsIn, fpsOut))
  shots.forEach((s, i) => {
    const want = timeline[i]!
    if (s.first !== want.first || s.outputs !== want.outputs) {
      fail(`shot ${i}: outputs ${s.first} + ${s.outputs} where the timeline gives ${want.first} + ${want.outputs}`)
    }
  })
  return {
    kind: 'cadence-record', version: 1,
    made: { by: made.by as 'reference' | 'tab', commit: text(made.commit, 'made.commit'), run: text(made.run, 'made.run') },
    media: { name: text(media.name, 'media.name'), first: integer(media.first, 'media.first'), frames, size },
    fpsIn, fpsOut, shots,
  }
}
