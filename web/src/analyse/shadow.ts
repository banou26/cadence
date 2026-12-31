/** The tab's own chains, tracks, order and gate of a shot, after the arithmetic check: the analysis that decides it.
 *
 * The reads, on a frame source of its own (its own decoder, held by the player's word):
 * - the scan's read, before this, gave the scout its half precision luma. A caller may keep it, with the float32 luma;
 * - the second makes what is missing: live, the float32 luma alone. The chains and tracks read it rounded to half, and
 *   the alignments read it at full precision;
 * - the third keeps only the frames the evidence needs. Native analysis retains their I420 bytes and expands up
 *   to 24 pictures at once, including the stationary RGB check. Otherwise it keeps their RGBA bytes. */

import type { Gpu } from '../device.ts'
import type { Attempt, Cost, Device, Frames, Make, MovedShot, Store } from '../gate/attempt.ts'
import type { Costs } from '../gate/card.ts'
import type { Held, Judged } from '../gate/policy.ts'
import type { Feed, FrameSource, Kind } from '../source/index.ts'
import type { RetainedPlanes, Scanned } from '../source/i420.ts'
import type { Scouted } from '../scout/index.ts'
import type { Track } from '../record/track.ts'
import type { Shot } from '../record/index.ts'
import type { Chain, LinkPair } from '../link/chains.ts'
import type { TrackPair } from '../link/solve.ts'

import { mapAsync, onSubmittedWorkDone } from '@banou/ponyfill/webgpu'
import { nextTask } from '../completion.ts'
import { bind, caught, pipeline, storage, uniform } from '../device.ts'
import { H, IDENTITY, LONGEST as SCOUT_LONGEST, MOST_MOVING, MOST_TRACKS, W } from '../host.ts'
import { cardOn, matrixWords } from '../link/card.ts'
import { chains, inverse, INVALID_MATRIX, REF, rigidOf, shareOf, supportOf } from '../link/chains.ts'
import { alignmentTimes } from '../link/measure.ts'
import { estimateOf, identityTrack, keptOf, TRACKS } from '../link/solve.ts'
import { tracksOn } from '../link/tracks.ts'
import { runs } from '../record/track.ts'
import { takesFiner } from '../record/timeline.ts'
import { standardCalls } from '../gate/drag.ts'
import { lumaParams, repairOf, rowOf, UNIT, units16 } from '../source/host.ts'
import { sameKind, stages } from '../source/decode.ts'
import { frameSource } from '../source/index.ts'
import { smallPicture, sourceSize, type Size } from '../source/size.ts'
import { packReadings, pairsVerified } from '../record/readings.ts'
import { attempt, attemptBytes, inputOf, kindOf } from '../gate/attempt.ts'
import { NO_GRID, NO_NOISE, orderOn, tabTable } from '../gate/evidence.ts'
import { AUTO_CARRY } from '../gate/holds.ts'
import { apartOf, apartShare, AUTO_SHARE, colourMotion, extraAttempt, isGraphic, leadOf, looksOf, orderOf, SAMPLE, sharesOf, sharesPlan, speedOf, stepBetween, stepOf } from '../gate/order.ts'
import { AUTO } from '../gate/policy.ts'
import { matrixOf, moves } from '../record/track.ts'
import { packerFor } from '../gate/submits.ts'
import { chainsValue, h64, tapHashes, tapOn, tapRead, tapStage, tapTaken, tapTrackOps, trackValue } from '../stages.ts'
import arithmetic from '../wgsl/arithmetic.wgsl?raw'
import luma32Wgsl from '../wgsl/luma32.wgsl?raw'

const CELLS = 32400
const CHUNK = 24
const COLOUR_UPLOADS = 8
/** The raw grids and settled regions share this allowance. Read overflow in pieces no larger than this. */
const CELL_BYTES = 64 * 1024 * 1024

/** (wire3, the review of 5c6c457, 6) The pairs whose cells are read (`sizes[q]` bytes, 0: none), in order, cut in
 * pieces of at most `cap` bytes (a pair larger than `cap` alone). */
export const piecesOf = (sizes: number[], cap: number) => {
  const out: number[][] = []
  let cur: number[] = [], at = 0
  sizes.forEach((n, q) => {
    if (!n) return
    if (cur.length && at + n > cap) { out.push(cur); cur = []; at = 0 }
    cur.push(q)
    at += n
  })
  if (cur.length) out.push(cur)
  return out
}

/** Copy one candidate from a mapped buffer, in words. Each cell covers sixteen points. */
export const cellWeights = (counts: Uint32Array, start: number) => {
  const weights = new Float32Array(CELLS)
  for (let i = 0; i < CELLS; i++) weights[i] = counts[start + i]! / 16
  return weights
}

/** Take ownership of the scout's counts. Keep whole pairs on the device up to the budget,
 * copying only overflow candidates into independent host arrays. Release after the final follow. */
export const scoutCells = async (
  device: GPUDevice, pairs: { candidates: { support: number }[] }[], cells: (GPUBuffer | undefined)[],
  held: () => Promise<void>, budget = CELL_BYTES,
) => {
  const buffers = cells.slice()
  const drop = (q: number) => {
    buffers[q]?.destroy()
    buffers[q] = undefined
  }
  const host = new Map<number, Float32Array[]>()
  const destroy = () => {
    while (buffers.length) buffers.pop()?.destroy()
    host.clear()
  }
  let room = budget
  try {
    const sizes = pairs.map(({ candidates }, q) => {
      const buffer = buffers[q]
      if (!buffer || candidates.length < 2) return 0
      // Pruning can leave the final candidates in a larger allocation.
      const used = candidates.length * CELLS * 4
      if (buffer.size < used) throw new Error('Incomplete candidate grids.')
      if (buffer.size > room) return used
      room -= buffer.size
      return 0
    })
    for (const piece of piecesOf(sizes, Math.min(CELL_BYTES, device.limits.maxBufferSize))) {
      await held()
      const size = piece.reduce((x, q) => x + sizes[q]!, 0)
      const staging = device.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })
      try {
        const e = device.createCommandEncoder()
        let at = 0
        for (const q of piece) {
          e.copyBufferToBuffer(buffers[q]!, 0, staging, at, sizes[q]!)
          at += sizes[q]!
        }
        device.queue.submit([e.finish()])
        await mapAsync(staging, device.queue, GPUMapMode.READ)
        const words = new Uint32Array(staging.getMappedRange())
        at = 0
        for (const q of piece) {
          host.set(q, pairs[q]!.candidates.map((_, k) => cellWeights(words, at / 4 + k * CELLS)))
          at += sizes[q]!
          drop(q)
        }
      } finally {
        staging.destroy()
      }
    }
    const get = (q: number, k: number) => {
      const buffer = buffers[q]
      if (buffer) return { buffer, support: pairs[q]!.candidates[k]!.support }
      const weights = host.get(q)?.[k]
      if (!weights) throw new Error('Missing candidate grid.')
      return weights
    }
    return { get, room, destroy }
  } catch (error) {
    destroy()
    throw error
  }
}

/** At 1080p, 240 frames at both precisions and 360 frames at float32 alone each take 2,985,984,000 bytes. */
export const LONGEST = 240
export const linkable = (frames: number, single = false) => frames <= (single ? SCOUT_LONGEST : LONGEST)

/** Similar average travel can hide a moving part. Keep both motions if the evidence could distinguish
 * them on at least as many steps as it takes to establish a track. */
export const mayJoin = (a: Track, b: Track) => apartOf(a, b).apart.length < TRACKS.CHAIN

const directlyAligned = (apart: readonly number[], aligned: ReadonlySet<number>) => {
  let confirmed = 0
  for (const n of apart) if (aligned.has(n) && ++confirmed >= TRACKS.CHAIN) return true
  return false
}

/** When every sample favours stationary detail, a coarse move across redraws needs
 * as many direct, distinguishable matches as it takes to establish a motion track. */
export const stationaryConflict = (
  tracks: Track[], plan: ReturnType<typeof sharesPlan>, aligned: ReadonlySet<number>,
  fronts: { track: number, got: { sides: { proven: number, follows: number }[] }[] }[],
) => {
  const still = plan.others.find(({ track }) => tracks[track]!.model === 'identity')
  if (!still || still.picks.length < TRACKS.CHAIN) return false
  if (directlyAligned(still.apart, aligned)) return false
  const sample = fronts.find(({ track }) => track === still.track)
  return !!sample && sample.got.length === still.picks.length && sample.got.every(({ sides }) => {
    // apartOf selects the step from n to n + 1. The previous drawing may be a redraw or a rest.
    const { proven, follows } = sides[1]!
    return proven >= IDENTITY * W * H && proven > follows
  })
}

/** A join can only take one of its inputs' picks per pair. Include every
 * eligible rigid chain, even those that may fail their later motion checks. */
export const canLead = (pairs: LinkPair[], chains: Chain<number>[], rigid: { support: number, rigid: boolean }[]) => {
  if (rigid.some((r) => r.rigid && r.support >= IDENTITY)) return true
  const picks = new Map<number, number>()
  for (const [i, chain] of chains.entries()) {
    if (!rigid[i]!.rigid || rigid[i]!.support < REF.SUPPORT) continue
    for (const [q, k] of chain.picks) {
      const prior = picks.get(q), support = pairs[q]!.supports
      if (prior === undefined || support[k]! > support[prior]!) picks.set(q, k)
    }
  }
  return supportOf(pairs, picks) >= IDENTITY
}

/** Preserve chain indices for the estimate. Only a rigid chain can need its regions.
 * Live checks can call a weak chain after an ordinary lead has qualified. */
export const moveRegions = (
  chains: Chain<number>[], rigid: { support: number, rigid: boolean }[], local: boolean, take: (r: number) => number,
) => {
  const transferred = new Map<number, number>()
  const least = local ? REF.WEAK : REF.SUPPORT
  return chains.map((c, i) => {
    const regions = new Map<number, number>()
    if (rigid[i]!.rigid && rigid[i]!.support >= least) {
      for (const [q, r] of c.regions) {
        if (!transferred.has(r)) transferred.set(r, take(r))
        regions.set(q, transferred.get(r)!)
      }
    }
    return { states: c.states, picks: c.picks, regions }
  })
}

/** Recheck weak rigid chains only after an ordinary lead qualifies. A chain split by rounding can fall
 * below the support threshold on one card. Such a track can supply evidence against a pan, never the pan. */
export const secondaryOf = async (
  tracks: Track[], rigid: { support: number, rigid: boolean }[], solve: (i: number) => Promise<Track | undefined>,
) => {
  const secondary: Track[] = []
  if (orderOf(tracks, () => []).order[0] !== 'moved') return secondary
  const lead = tracks[leadOf(tracks)!]!
  for (const [i, c] of rigid.entries()) {
    if (!c.rigid || c.support < REF.WEAK || c.support >= REF.SUPPORT) continue
    const t = await solve(i)
    if (t && moves(t) && !mayJoin(lead, t)) secondary.push(t)
  }
  return secondary
}

/** episode._brief of a track: its model, support, holds, px a frame and largest step at the frame's centre. */
export const briefOf = (t: Track) => {
  const ms = t.matrices ? Array.from({ length: t.frames }, (_, n) => Array.from(t.matrices!.subarray(9 * n, 9 * n + 9))) : [[1, 0, 0, 0, 1, 0, 0, 0, 1]]
  const seen = ms.map((m) => { const v = inverse(m), d = v[6]! * 959.5 + v[7]! * 539.5 + v[8]!; return [(v[0]! * 959.5 + v[1]! * 539.5 + v[2]!) / d, (v[3]! * 959.5 + v[4]! * 539.5 + v[5]!) / d] })
  // (pin1) the root of a sum of products, not Math.hypot (implementation-approximated)
  const length = (dx: number, dy: number) => Math.sqrt(dx * dx + dy * dy)
  const steps = seen.length > 1 ? seen.slice(1).map((p, n) => length(p[0]! - seen[n]![0]!, p[1]! - seen[n]![1]!)) : [0]
  const r2 = (x: number) => Math.round(x * 100) / 100
  return { model: t.model, support: Math.round(t.support * 1e4) / 1e4, holds: t.matrices ? runs(t).length : 1, 'px per frame': r2(steps.reduce((a, b) => a + b, 0) / steps.length), 'largest step': r2(Math.max(...steps)) }
}

/** The stage that ends a shot by the tab's own account (spec 1.1): no moving track, too slow, too little support, the
 * shares over the limit (AUTO_SHARE live, else IDENTITY; layers first: source timing in the tab), `still` a drawing
 * that contradicts the camera move, or on to the moved attempt; `unreadable` a refused read
 * or invalid motion evidence for this shot;
 * `failed` the card's work could not run (an error of the card, its words kept: never a result made of what it read
 * back then); (wire3) `left` given up: the viewer sought away, or the analysis stopped; `weak` a shot Auto refuses
 * whose lead is too slow or weak for an extra attempt in any mode (src/gate/order.ts `extraAttempt`). */
type Stage = 'none' | 'slow' | 'under' | 'layers' | 'moved' | 'weak' | 'still' | 'unreadable' | 'failed' | 'long' | 'left'

/** The live linking's margin (src/link/chains.ts `chains`): a nearly tied seed within 0.1% of the frame may extend its
 * chain once. Not an order rule; kept from 12 Dec. */
export const LINK_MARGIN = 0.001
/** The bytes of a float32 luma frame: the unit of the gate's room. */
export const F32_FRAME = W * H * 4
/** The words of a fourth read whose frames came in another kind than the third read's. */
export const ANOTHER_KIND = 'the fourth read\'s frames came in another kind than the third read\'s'

/** How the tab's gate of a shot ended (every end but `judged` plays the shot as the original, its words kept): `judged`
 * by the policy; `behind` not run, since it would not end before the shot is due (`GateAsk.inTime`);
 * `deadline` the shot came due while it ran; `left` the viewer sought away or the analysis stopped; `failed` an error of
 * the card, the engine or the read; `unreadable` the fourth read refused or short; `kind` its frames in another kind. */
export type GateEnd = 'judged' | 'behind' | 'deadline' | 'left' | 'failed' | 'unreadable' | 'kind'
/** The tab's own gate of a shot the order sent on: its end, verdict and words (`why`: 'moved', `refused: <the
 * reference's words>`, or `not judged: <words>`); under the policy (src/gate/policy.ts AUTO) every output held with
 * its instant, check and words, and whether it fell back;
 * the outputs scored, those of them with a row (between source frames) and every output between source frames up to
 * the stop, as counts; the third read's kind (every frame of the fourth read was of it when `judged`: a frame of
 * another ends the gate as `kind`); its moving tracks and the source frames read with a proof; the
 * float32 frames of room it asked; its bytes estimated before it ran and reported after; what it cost. */
export type Gated = {
  end: GateEnd, verdict: 'moved' | 'repeat', why: string,
  /** The tab's own tracks and readings, only after the whole attempt was judged. */
  entry?: Shot,
  held: Omit<Held, 'row'>[], fell: boolean,
  outputs: number, rows: number, between: number,
  kind: Kind, moving: number, proofs: number, room: number, bytes: { estimate: number, reported: number }, cost?: Cost,
}
/** What the caller gives for the gate of a shot: the instants of its outputs (shot-local, `instantsOf`);
 * `inTime(kind)` whether the gate would end before the shot is due; `due()` false once the shot is due (the deadline,
 * asked before each range and submit); and `room(frames)`, asked before the attempt allocates anything: the caller makes
 * room for that many float32 frames and gives back the function that returns it, called on every end. */
export type GateAsk = {
  span: Pick<Shot, 'frames' | 'first' | 'outputs' | 'step'>
  instants: readonly number[]
  /** A shorter target for each GPU submission while sharing the device with a video element. */
  submitMs?: number
  inTime: (kind: { count: number, moving: number, proofs: number }) => boolean
  due: () => boolean
  room: (frames: number) => () => void
}
/** The shot as linked, for its gate: what the order judged (the very tracks, the lead, tau), the third read's kind, the blocks
 * near a graphic to keep in place, and from how many px on a held drawing that is carried counts (`MovedShot.carry`). */
export type Linked = { tracks: Track[], lead: number, tau: number, kind: Kind, zone?: Uint32Array, carry?: number }

type HistoryFrame = Parameters<Store['putFromCard']>[1]

/** (slice 6, step 8b; tabgate1 design 2.2 (7)) The fourth read as the gate's frames (src/gate/attempt.ts `Frames`): a
 * range [from, to) of the shot is read on the shadow's frame source (`read` the file's frames first .. last, each frame
 * handed to `each` as an RGBA buffer or its conversion; false when the source refused it), each frame copied at once into the
 * engine's store by `putFromCard` (frame number less `first`), its kind checked against the third read's: else
 * ANOTHER_KIND. The read is raced against `ended()`, asked every `every` ms: once true, the range is given up (its
 * source is closed by `abandon`, any late frames go nowhere) and the attempt, no longer wanted, ends there. */
export const fourthRead = (o: {
  read: (first: number, last: number, each: (n: number, rgba: HistoryFrame, kind: Kind) => void, queue: boolean) => Promise<boolean>
  first: number, kind: Kind, ended: () => boolean, abandon: () => void, every?: number
}): Frames => ({
  range: async (from, to, store, queue) => {
    let open = true, other = false, put = 0
    const each = (n: number, rgba: HistoryFrame, kd: Kind) => {
      if (!open || o.ended()) return
      if (!sameKind(kd, o.kind)) { other = true; return }
      store.putFromCard(n - o.first, rgba)
      put++
    }
    const reading = o.read(o.first + from, o.first + to - 1, each, queue)
    let timer: ReturnType<typeof setInterval> | undefined
    const ended = new Promise<'ended'>((r) => { timer = setInterval(() => { if (o.ended()) r('ended') }, o.every ?? 50) })
    try {
      const got = await Promise.race([reading, ended])
      if (got === 'ended' || o.ended()) {
        open = false
        o.abandon()
        return 'given up while its frames were read'
      }
      if (!got) return 'the fourth read was refused'
      if (other) return ANOTHER_KIND
      if (put !== to - from) return `the fourth read gave ${put} of its ${to - from} frames`
      return undefined
    } finally {
      open = false
      clearInterval(timer)
    }
  },
})

/** The gate's end and words of an attempt (`late`: it ended because the shot came due). */
export const gatedOf = (r: Attempt, late: boolean): Pick<Gated, 'end' | 'verdict' | 'why' | 'held' | 'fell' | 'outputs' | 'rows' | 'between'> => {
  const none = { held: [], fell: false, outputs: 0, rows: 0, between: 0 }
  if (r.stage === 'judged') {
    return {
      end: 'judged', verdict: r.verdict, why: r.why, held: (r.held ?? []).map(({ k, t, check, why }) => ({ k, t, check, why })),
      fell: !!(r.decision as Judged | undefined)?.fell, outputs: r.outputs.length, rows: r.outputs.filter((x) => x.row).length,
      between: r.outputs.filter((x) => x.t !== Math.floor(x.t)).length,
    }
  }
  if (r.stage === 'left' && late) return { end: 'deadline', verdict: 'repeat', why: 'not judged: the shot came due before its gate ended', ...none }
  const end: GateEnd = r.stage === 'unreadable' && r.words === ANOTHER_KIND ? 'kind' : r.stage
  return { end, verdict: 'repeat', why: r.why, ...none }
}

const entryOf = (span: GateAsk['span'], shot: MovedShot, r: Attempt): Shot => {
  const { count, tau, lead, tracks, zone } = shot
  if (r.outputs.length !== span.outputs) throw new Error(`gate: judged ${r.outputs.length} outputs of ${span.outputs}`)
  const readings = packReadings(count, tau * 255, r.outputs.map((o) => inputOf(o, true)))
  if (takesFiner(span.step) && pairsVerified(readings)) {
    const changes: [number, number, number][] = []
    for (const k of standardCalls(r.outputs.map((o) => o.n), span.first)) {
      const pair = r.outputs[k]!.read.drag
      if (!pair) throw new Error(`gate: missing 60 fps reversal at output ${k}`)
      if (pair[1]) changes.push([r.outputs[k - 2]!.n, pair[1], pair[0]])
    }
    readings.changes60 = changes
  }
  const tried = { tau, lead, tracks, readings, zone }
  const held = r.held!.map(({ k, t, why }) => ({ k, t, why }))
  return r.verdict === 'moved'
    ? { ...span, why: r.why, verdict: 'moved', moved: { ...tried, held } }
    : { ...span, why: r.why, verdict: 'repeat', tried }
}

/** (slice 6, step 8b) The tab's gate of one shot (`count` frames, the file's frame `first` its frame 0), as linked
 * (`m`), on `g`: the deadline and the time guard first (`ask.due`, `ask.inTime`: not run, nothing asked), then the room
 * asked (`ask.room`) for the bytes the attempt will allocate (src/gate/attempt.ts `attemptBytes`, over F32_FRAME,
 * rounded up), the attempt under the policy AUTO on the fourth read (`read`, `abandon`: `fourthRead`), `wanted`
 * and the deadline asked before each range and submit, `pace` the player's word, `costs` the device's; the room given
 * back on every end. Never throws but what `ask` throws. `make` and `every`: tests. */
export const gateShot = async (o: {
  g: Gpu, count: number, first: number, m: Linked, ask: GateAsk, wanted: () => boolean,
  sourceSize?: Size,
  read: Parameters<typeof fourthRead>[0]['read'], abandon: () => void,
  pace?: () => Promise<void> | undefined, costs?: Costs, make?: Make, every?: number,
}): Promise<Gated> => {
  const { m, ask, count } = o
  const shot: MovedShot = { tracks: m.tracks, lead: m.lead, tau: m.tau, count, instants: ask.instants, firstOutput: ask.span.first, zone: m.zone, carry: m.carry }
  const k = kindOf(shot)
  const d: Device = m.kind.native
    ? { g: o.g, source: 'reference', table: units16(), sourceSize: o.sourceSize }
    : { g: o.g, source: 'tab', repair: repairOf(m.kind) }
  const options = { fill: 'own' as const, policy: AUTO, submitMs: ask.submitMs, card: { readingsOnly: true, byStrength: true } }
  const estimate = attemptBytes(d, shot, options).bytes
  const room = Math.ceil(estimate / F32_FRAME)
  const kept = { kind: m.kind, moving: k.moving, proofs: k.proofs, room: 0, bytes: { estimate, reported: 0 } }
  const not = (end: GateEnd, words: string): Gated => ({ ...kept, end, verdict: 'repeat', why: `not judged: ${words}`, held: [], fell: false, outputs: 0, rows: 0, between: 0 })
  let late = false
  const want = () => {
    if (!o.wanted()) return false
    if (ask.due()) return true
    late = true
    return false
  }
  if (!want()) return late ? not('deadline', 'the shot came due before its gate ended') : not('left', 'no longer wanted')
  if (!ask.inTime({ count, moving: k.moving, proofs: k.proofs })) return not('behind', 'its gate would not end before the shot is due')
  const frames = fourthRead({ read: o.read, first: o.first, kind: m.kind, ended: () => !want(), abandon: o.abandon, ...(o.every !== undefined && { every: o.every }) })
  const give = ask.room(room)
  try {
    const r = await attempt(d, shot, frames, { ...options, wanted: want, ...(o.pace && { pace: o.pace }), ...(o.costs && { costs: o.costs }), ...(o.make && { make: o.make }) })
    const measured = { room, bytes: { estimate, reported: r.cost.bytes }, cost: r.cost }
    const result = { ...kept, ...gatedOf(r, late), ...measured }
    if (r.stage !== 'judged') return result
    try {
      return { ...result, entry: entryOf(ask.span, shot, r) }
    } catch (error) {
      return { ...not('failed', error instanceof Error ? error.message : String(error)), ...measured }
    }
  } finally {
    give()
  }
}

type Shadowed = {
  a: number, b: number, stage: Stage, reason: string, tracks: ReturnType<typeof briefOf>[], tau?: number, shares?: number[],
  secondary?: { track: ReturnType<typeof briefOf>, share: number }[],
  /** The unrounded values the order checked, for comparing measured margins on the host. */
  order?: { fastest: number, support: number, share: number }
  /** Auto's refusal for independent motion, when a live custom limit requested a full gate anyway. */
  autoRefusal?: string
  /** A verified camera move declined only for independent motion. No pixels or GPU handles. */
  deferred?: Linked
  /** (slice 6, step 8b) for an order 'moved': the lead's index, the third read's kind, and the gate when it was asked */
  lead?: number, kind?: Kind, gate?: Gated,
  /** ms of each part, the frames each read read, the frames kept at most (float32 and half luma; RGBA) */
  ms: Record<'cells' | 'read2' | 'chains' | 'tracks' | 'read3' | 'order', number>, frames: { read2: number, read3: number, kept: number }
  longestGpu: number
  /** (wire3) the cards' submits, and how many of them waited on the player's word first (all) */
  paced: { submits: number, paced: number }
  /** (wire3, the profile) a stage's submits, their wait (ms from a submit to its work done, maps included), their time
   * on the card's clock, the bytes read back; a read's decode, copy, check and luma (ms) and its frames; the tracks' ops
   * by kind (wall) */
  cost?: Record<string, Record<string, number>>
}

/** (wire3, the review of 5c6c457, 5) Every buffer of the lists let go, the lists emptied. A list may have holes: a
 * read refused at a frame hands on the frames after it that passed (a hole at the refused one), and a hole spread into
 * a loop made the cleanup throw: the shot counted failed where it was unreadable, 17 frames (141 MB) left behind. */
export const release = (...lists: ({ destroy: () => void } | undefined)[][]) => {
  for (const l of lists) {
    for (const x of l) x?.destroy()
    l.length = 0
  }
}

/** The stage of the order's verdict. `layers` names the kind of shot, by its reason: with layers switched off
 * (cli.AUTO_LAYERS) its order is `repeat` and its reason still ends so. */
export const stageOf = (order: string[], reason: string): Stage =>
  order[0] === 'moved' ? 'moved' : reason.endsWith(' over one moving track') ? 'layers' : reason.startsWith('no moving track was found') ? 'none' : reason.startsWith('nothing moves faster') ? 'slow' : 'under'

/** (wire3, cut 2) A shot's luma kept from the first read, frame by frame: half precision (the scout's) and float32. */
export type Kept = { f16: GPUBuffer[], f32: (GPUBuffer | undefined)[] }

/** Free targets shared by serial sections of a single long shot. Their contents
 * are invalid. The scanner owns and destroys the buffers left in these lists. */
export type SectionBuffers = { luma: GPUBuffer[], colour: GPUBuffer[] }

const LEFT = new Error('given up: the viewer sought away, or the analysis stopped')

/** GPU work estimates for one device. They can outlive an individual shot's readers and buffers. */
export const timingFor = (alignmentMs?: number) => ({
  costs: {} as Costs, alignments: alignmentTimes(alignmentMs), perRow: {} as Record<string, number>, packer: packerFor(),
})

/** Judge shots on the caller's device, waiting on the player before reads. The harness can measure the unmodified
 * order. A local decision reads the share as cli.shares does, with no sampling of its own (samplings1, 19
 * Dec 2026). What it adds: the linking's margin (LINK_MARGIN), the `mayJoin` test before two tracks join, the weak
 * secondary tracks in the share, native colour, at most MOST_TRACKS tracks for the frame checks, the colour check,
 * and, live (an `independentLimit` given), the check of stationary detail against the camera motion. */
export const shadowOn = async (g: Gpu, feed: Feed, gate: () => Promise<void> | undefined, options: {
  native?: boolean, local?: boolean, timing?: ReturnType<typeof timingFor>
  signal?: AbortSignal
  /** Link through the native float32 pass and read colour only on request. */
  direct?: boolean
  playing?: () => boolean
  independentLimit?: () => number | undefined
  spare?: SectionBuffers
  /** Cache verified native planes only until this judgment finishes. */
  keepInputBytes?: number
  scanned?: Map<number, Scanned>
} = {}) => {
  const { native = false, local = false } = options
  const { device } = g
  const lumaPipe = options.direct ? undefined : await pipeline(device, 'luma32', arithmetic + '\n' + luma32Wgsl)
  const rows = new Map<string, GPUBuffer>()
  const rowBuffer = (kind: Kind) => {
    const row = rowOf(kind.format, kind.matrix)
    const key = kind.native ? 'native' : row.join()
    if (!rows.has(key)) rows.set(key, uniform(device, lumaParams(row, kind.native)))
    return rows.get(key)!
  }
  // The next wait may belong to a newer display request. Check the shot again
  // after each wait, including waits inside a cached range.
  let linking: (() => boolean) | undefined
  const pace = (): Promise<void> | undefined => {
    if (!linking) return gate()
    if (!linking()) throw LEFT
    return gate()?.then(pace)
  }
  const held = () => pace() ?? Promise.resolve()
  // what the source's frame on the card is wanted for: its float32 luma (second read), its bytes (third)
  let sink: ((n: number, rgba: GPUBuffer, kind: Kind) => void) | undefined
  // A fourth read given up closes its source at once. The next read opens another.
  let live: { src: FrameSource } | undefined
  const openSource = async () => {
    const me = {} as { src: FrameSource }
    me.src = await frameSource(g, feed, {
      gate: pace, playing: options.playing, native, luma: options.direct ? 'float32' : undefined, spareLuma32: options.spare?.luma,
      keepInputBytes: options.keepInputBytes, scanned: options.scanned, signal: options.signal,
      onCard: (n, rgba, kind) => { if (live === me) sink?.(n, rgba, kind) },
    })
    live = me
    return me.src
  }
  const source = async () => live?.src ?? await openSource()
  const closeSource = () => {
    const old = live
    live = undefined
    old?.src.close()
  }
  await openSource()
  const unit = lumaPipe && storage(device, UNIT)
  const { costs, alignments, perRow, packer } = options.timing ?? timingFor()
  let longestGpu = 0

  /** (wire3, cut 2) a frame's float32 luma (`_measure`'s, src/wgsl/luma32.wgsl) from its RGBA on the card, in a submit
   * of its own made at once (the source writes its next frame over `rgba` after) */
  const luma32 = (rgba: GPUBuffer, kind: Kind) => {
    if (!lumaPipe || !unit) throw new Error('Direct linking does not convert RGBA luma.')
    const l = storage(device, W * H * 4)
    const enc = device.createCommandEncoder()
    const pass = enc.beginComputePass()
    pass.setPipeline(lumaPipe)
    pass.setBindGroup(0, bind(device, lumaPipe, [rgba, unit, rowBuffer(kind), l]))
    pass.dispatchWorkgroups(Math.min(65535, Math.ceil(W * H / 256)), Math.ceil(W * H / 256 / 65535))
    pass.end()
    device.queue.submit([enc.finish()])
    return l
  }

  /** Read file frames a .. b in bounded chunks. A native float32 read returns only luma. Other
   * reads give each RGBA buffer to the callback before reuse. A refused chunk rejects the shot. */
  const readShot = async (a: number, b: number, each: 'float32' | ((k: number, rgba: GPUBuffer, kind: Kind) => void), luma?: GPUBuffer[], took?: (ms: Record<string, number>) => void) => {
    const mode = each === 'float32' ? 'float32' : luma ? undefined : 'card'
    sink = each === 'float32' ? undefined : (n, rgba, kind) => each(n - a, rgba, kind)
    try {
      const reader = await source()
      for (let x = a; x <= b; x += CHUNK) {
        await held()
        const got = await reader.range(x, Math.min(b, x + CHUNK - 1), mode)
        took?.(got.ms)
        if (got.verdict === 'refused') return false
        luma?.push(...got.luma)
      }
      return true
    } finally {
      sink = undefined
    }
  }

  /** The tab's own chains, tracks and order of the shot a .. b (`base` the file's first frame number) from its scout's
   * seeds (asked with `keep`: its cells are let go here), inside validation, out-of-memory and internal error scopes,
   * the device's uncaught errors watched meanwhile (src/device.ts `caught`): an error of the card there ends the shot's
   * linking, its words kept (and added to the device's uncaptured errors: the scopes also catch what other work on the
   * device does meanwhile). (wire3) `wanted` is asked before each submit and read: once false, the
   * shot's linking ends there, `left` (a seek or a stop then waits for one submit, not for the shot); (wire3, cut 2)
   * `kept`: borrow both precisions from the first read. With 'float32' the caller has released that read and reserved
   * room for just the full precision frames. */
  const judge = async (a: number, b: number, base: number, s: Scouted, wanted: () => boolean = () => true, kept?: Kept | 'float32', ask?: GateAsk): Promise<Shadowed> => {
    linking = wanted
    const { value: got, thrown, errors } = await caught(g, () => linked(a, b, base, s, kept)).finally(() => { linking = undefined })
    if (errors.length) {
      return { a, b, stage: 'failed', reason: `could not run: ${errors[0]!.split('\n')[0]}`, tracks: [], ms: got?.ms ?? { cells: 0, read2: 0, chains: 0, tracks: 0, read3: 0, order: 0 }, frames: got?.frames ?? { read2: 0, read3: 0, kept: 0 }, longestGpu, paced: got?.paced ?? { submits: 0, paced: 0 } }
    }
    if (thrown === LEFT) return { a, b, stage: 'left', reason: LEFT.message, tracks: [], ms: { cells: 0, read2: 0, chains: 0, tracks: 0, read3: 0, order: 0 }, frames: { read2: 0, read3: 0, kept: 0 }, longestGpu, paced: { submits: 0, paced: 0 } }
    if (thrown !== undefined) throw thrown
    const { moved, ...sh } = got!
    if (!moved || !ask) return sh
    return { ...sh, gate: await gated(a, b, base, moved, ask, wanted) }
  }

  /** (slice 6, step 8b) The gate of a shot the order sent on, after its linking let go of everything it read: on the
   * shadow's frame source, closed on abandonment even while a read is blocked. */
  const gated = (a: number, b: number, base: number, m: Linked, ask: GateAsk, wanted: () => boolean) => gateShot({
    g, count: b - a + 1, first: base + a, m, ask, wanted, pace: gate, costs, sourceSize: sourceSize(feed.config),
    read: async (first, last, each, queue) => {
      const src = await source()
      sink = each
      try {
        const got = await src.range(first, last, queue && options.direct ? 'gate' : 'card', options.direct ? each : undefined)
        return got.verdict === 'frames'
      } finally {
        if (sink === each) sink = undefined
      }
    },
    abandon: closeSource,
  })

  const linked = async (a: number, b: number, base: number, s: Scouted, input?: Kept | 'float32'): Promise<Shadowed & { moved?: Linked }> => {
    const count = b - a + 1
    const ms = { cells: 0, read2: 0, chains: 0, tracks: 0, read3: 0, order: 0 }
    const frames = { read2: 0, read3: 0, kept: 0 }
    const paced = { submits: 0, paced: 0 }
    const tally = (x: { submits: number, paced: number }) => { paced.submits += x.submits; paced.paced += x.paced }
    const cost: Record<string, Record<string, number>> = {}
    const add = (stage: string, x: Record<string, unknown>, keys: string[]) => {
      const c = (cost[stage] ??= {})
      for (const k of keys) if (typeof x[k] === 'number') c[k] = (c[k] ?? 0) + (x[k] as number)
    }
    const CARD = ['submits', 'gpuMs', 'waitMs', 'readBytes']
    const out = (stage: Stage, reason: string, more: Partial<Shadowed> & { moved?: Linked } = {}): Shadowed & { moved?: Linked } => ({ a, b, stage, reason, tracks: [], ms, frames, longestGpu, paced, cost, ...more })
    const single = input === 'float32'
    const kept = single ? undefined : input
    if (!linkable(count, single)) {
      for (const c of s.cells ?? []) c?.destroy()
      return out('long', `${count} frames, over ${single ? SCOUT_LONGEST : LONGEST}: too much luma to keep on the card`)
    }
    const pairs = s.pairs!, tau = s.noise!.tau, stride = s.stride!
    let t0 = performance.now()
    const cells = await scoutCells(device, pairs, s.cells ?? [], held)
    ms.cells = performance.now() - t0

    t0 = performance.now()
    const complete = (buffers: readonly (GPUBuffer | undefined)[]) => buffers.length === count && !buffers.includes(undefined)
    const own = !(kept && complete(kept.f16) && complete(kept.f32))
    const f16: GPUBuffer[] = own ? [] : [...kept!.f16], f32s: GPUBuffer[] = own ? [] : kept!.f32.map((x) => x!)
    const free = () => {
      if (!own) { f16.length = 0; f32s.length = 0; return }
      if (single && native && options.spare) {
        for (const frame of f32s) if (frame) options.spare.luma.push(frame)
        f32s.length = 0
      }
      release(f16, f32s)
    }
    try {
      if (own) {
        const direct = single && native
        const ok = await readShot(base + a, base + b, direct ? 'float32' : (k, rgba, kind) => {
          f32s[k]?.destroy()
          f32s[k] = luma32(rgba, kind)
        }, direct ? f32s : single ? undefined : f16, (t) => add('read2', t, ['decode', 'copy', 'check', 'luma', 'wall']))
        frames.read2 = count
        ms.read2 = performance.now() - t0
        if (!ok || (!single && !complete(f16)) || !complete(f32s)) {
          return out('unreadable', 'the second read was refused')
        }
      }
      frames.kept = count
      if (tapOn()) tapStage('luma32', { frames: await tapHashes(device, f32s) })

      // the chains (link1) over the linked frames, then the tracks (link3) over every frame
      await held()
      t0 = performance.now()
      const linkPairs = pairs.map((p) => ({ matrices: p.candidates.map((x) => x.matrix), supports: p.candidates.map((x, k) => (k ? shareOf(x.support) : NaN)) }))
      const trackPairs: TrackPair[] = pairs.map((p, q) => ({ matrices: linkPairs[q]!.matrices, models: p.candidates.map((x) => x.model), supports: linkPairs[q]!.supports.map((v, k) => (k ? v : shareOf(p.candidates[0]!.support))) }))
      const luma = single ? f32s : f16
      const linked = Array.from({ length: pairs.length + 1 }, (_, q) => luma[q * stride]!)
      const chainCard = await cardOn(g, linked, tau, cells.get, undefined, pace, single, cells.room, false)
      let released = false
      let tracks: Track[]
      let aligned: ReadonlySet<number> | undefined
      let secondary: Track[] = []
      try {
        const ch = await chains(chainCard, linkPairs, stride === 1 && !s.noise!.stepped, REF.CHAIN, local ? LINK_MARGIN : 0, tapOn())
        if (tapOn()) tapStage('chains', chainsValue(ch))
        const scratch = new Float32Array(18)
        const rigid = await rigidOf(chainCard, linkPairs, ch.merged, tapOn() ? undefined : (m) => matrixWords(m, scratch))
        // The last region passes may still read the counts if no chain needed an ownership reading.
        if (rigid.length && rigid.every((r) => !r.owned.length)) await chainCard.flushQueued()
        cells.destroy()
        if (tapOn()) tapStage('rigid', rigid)
        ms.chains = performance.now() - t0
        longestGpu = Math.max(longestGpu, chainCard.stats.longestGpu)
        await held()
        t0 = performance.now()
        const eligible = rigid.some((r) => r.rigid && r.support >= REF.SUPPORT)
        // A coarse solve must still distinguish no track from a weak one.
        // Only the former can request a closer look on consecutive pictures.
        if (!tapOn() && (!eligible || (local && stride === 1 && !canLead(linkPairs, ch.merged, rigid)))) {
          cost.tracks = Object.fromEntries(CARD.map((key) => [key, 0]))
          cost.tracksOps = {}
          if (eligible) return out('under', `no moving track can reach ${100 * IDENTITY}% of the frame`)
          const still = identityTrack(trackPairs, count)
          const { order, reason } = orderOf([still], () => [])
          return out(stageOf(order, reason), reason, { tracks: [briefOf(still)] })
        }
        const zero = new Float32Array(CELLS)
        const card = await cardOn(g, luma, tau, () => zero, undefined, pace, single, 0, false)
        try {
          const merged = moveRegions(ch.merged, rigid, local, (r) => chainCard.transferTo(r, card))
          // Drop unused regions and vote uniforms before allocating the alignment buffers.
          chainCard.destroy()
          released = true
          const tr = await tracksOn(g, card, luma, (q) => f32s[q]!, tau, pace, alignments)
          // (the stage tap) every op of the tracks kept, with the alignment's last sums read after each measure
          const ops = tapOn() ? tapTrackOps(tr.ops, async () => h64((await tapRead(device, [tr.align.sums]))[0]!))
            : local && options.independentLimit ? { ...tr.ops, canSkipSample: tr.canSkipSample } : tr.ops
          const SUB = ['tracks.votes', 'tracks.asked', 'tracks.refined', 'tracks.measure', 'tracks.search', 'tracks.solve.in', 'tracks.solve.out']
          try {
            const source = sourceSize(feed.config)
            const timing = local && options.independentLimit ? (s.noise!.stepped ? 'stepped' : 'continuous') : undefined
            const fine = timing === 'continuous' && stride === 1 && smallPicture(source) ? source : undefined
            if (tapOn()) {
              if (fine) tapStage('fineSteps', fine)
              if (timing) tapStage('stepped', timing === 'stepped')
            }
            const fullFrame = timing === 'continuous' && stride > 1 ? () => {
              if (tapOn()) tapStage('zoomFrame', true)
              return card.put(new Float32Array(CELLS).fill(1))
            } : undefined
            const est = await estimateOf(ops, trackPairs, merged, rigid, stride, count, local ? { mayJoin, source: fine, fullFrame, timing, most: MOST_MOVING } : {})
            tracks = est.tracks
            if (tapOn()) {
              tapTaken(...SUB)
              tapStage('tracks', { tracks: tracks.map(trackValue), tests: est.kept.map((k) => k.tests), held: est.held, identity: est.identity })
            }
            if (local && tracks.length > MOST_TRACKS) return out('long', 'too many tracks for the frame checks', { tracks: tracks.map(briefOf) })
            if (local) {
              const lead = leadOf(tracks)
              if (lead !== undefined) aligned = est.kept.find((k) => k.track === tracks[lead])!.solved.aligned
              const done = est.kept.map((k) => k.matrices)
              secondary = await secondaryOf(tracks, rigid, async (i) => {
                const r = await keptOf(ops, trackPairs, merged[i]!, stride, count, done, rigid[i]!.support)
                if (r.kept) done.push(r.kept.matrices)
                return r.kept?.track
              })
              if (tapOn()) {
                tapTaken(...SUB)
                tapStage('secondary', { tracks: secondary.map(trackValue) })
              }
            }
          } finally {
            longestGpu = Math.max(longestGpu, tr.align.stats.longestGpu, card.stats.longestGpu)
            tally(tr.align.stats)
            add('tracks', tr.align.stats, CARD)
            add('tracksOps', tr.stats.opsMs, Object.keys(tr.stats.opsMs))
            tr.destroy()
          }
        } finally {
          tally(card.stats)
          add('tracks', card.stats, CARD)
          card.destroy()
        }
      } finally {
        tally(chainCard.stats)
        add('chains', chainCard.stats, CARD)
        if (!released) chainCard.destroy()
        ms.tracks = performance.now() - t0
      }
      free()

      // the order: the shares asked only where the reference asks them
      const NEED = new Error('the shares')
      let first
      try {
        first = orderOf(tracks, () => { throw NEED })
      } catch (error) {
        if (error !== NEED) throw error
      }
      const briefs = tracks.map(briefOf)
      if (first) {
        if (tapOn()) tapStage('order', { early: true, order: first.order, reason: first.reason })
        return out(stageOf(first.order, first.reason), first.reason, { tracks: briefs })
      }

      // the third read: the frames tau and the evidence read, their bytes kept
      await held()
      t0 = performance.now()
      // (wire3, Part B 4) cli.shares one port with the harness's (src/gate/order.ts): its plan says what to read
      const checked = tracks.concat(secondary)
      const plan = sharesPlan(checked, count)
      if (tapOn()) tapStage('plan', plan)
      const live = local && !!options.independentLimit, lead = leadOf(tracks)!
      const looks = live ? looksOf(tracks[lead]!) : []
      const want = new Set([...plan.frames, ...looks.flat()])
      const lo = Math.min(...want), hi = Math.max(...want)
      const bytes = new Map<number, GPUBuffer>()
      const raw = new Map<number, Uint8Array | RetainedPlanes>()
      let digests: Map<number, string> | undefined
      const planes = (await source()).planes
      if (local && !planes) return out('unreadable', 'native colour is unavailable', { tracks: briefs })
      // A conversion submits immediately. Do not hide it among the timed passes of the colour checks.
      let pending = 0, since = performance.now()
      const drain = async () => {
        if (pending) {
          await onSubmittedWorkDone(device.queue)
          pending = 0
          await held()
        }
        since = performance.now()
      }
      const uploaded = async (retained = false) => {
        pending++
        if (retained && pending === COLOUR_UPLOADS) await drain()
        else if (options.playing?.() && performance.now() - since >= 2) {
          await nextTask()
          await held()
          since = performance.now()
        }
      }
      const targets = options.spare?.colour ?? []
      const drop = (keep?: ReadonlySet<number>) => {
        for (const [q, buffer] of bytes) if (!keep?.has(q)) {
          if (planes) targets.push(buffer)
          else buffer.destroy()
          bytes.delete(q)
        }
        // A completed batch can lend its targets to the next batch on this queue.
        // Only a long shot keeps idle storage between sections.
        if (!options.spare) {
          const needed = (keep?.size ?? 0) - bytes.size
          while (targets.length > needed) targets.pop()!.destroy()
        }
      }
      let kind: Kind | undefined, mixed = false
      const sample = (q: number, kd: Kind) => {
        if (!want.has(q)) return false
        if (kind && !sameKind(kind, kd)) mixed = true
        kind ??= kd
        return true
      }
      try {
        const took = (t: Record<string, number>) => add('read3', t, ['decode', 'copy', 'check', 'luma', 'wall'])
        let ok3 = true
        if (planes) {
          // Borrow immutable scan slots. Otherwise keep at most the filtered
          // picture per sample and expand at most eight triples at a time.
          const t = stages()
          for (let q = lo; q <= hi; q += CHUNK) {
            await held()
            const got = await planes.read(base + a + q, base + a + Math.min(hi, q + CHUNK - 1), async (n, data, _row, kd) => {
              const f = n - base - a
              if (!sample(f, kd)) return
              const saved = feed.holds?.(n, data) ? data : planes.retain?.(data) ?? data.slice()
              const prior = raw.get(f)
              raw.set(f, saved)
              if (prior && !(prior instanceof Uint8Array)) prior.destroy()
              if (!(saved instanceof Uint8Array)) await uploaded(true)
              if (tapOn()) {
                // Cached pictures can all arrive in one task. Let queued playback messages run between fingerprints.
                (digests ??= new Map()).set(f, h64(data))
                await new Promise<void>((resolve) => setTimeout(resolve, 0))
                await held()
              }
            }, t)
            if (got.verdict !== 'frames') { ok3 = false; break }
          }
          await drain()
          t.wall = performance.now() - t0
          took(t)
        } else {
          ok3 = await readShot(base + a + lo, base + a + hi, (k, rgba, kd) => {
            const q = k + lo
            if (!sample(q, kd)) return
            const copy = storage(device, W * H * 4)
            const enc = device.createCommandEncoder()
            enc.copyBufferToBuffer(rgba, 0, copy, 0, W * H * 4)
            device.queue.submit([enc.finish()])
            bytes.set(q, copy)
          }, undefined, took)
        }
        frames.read3 = hi - lo + 1
        frames.kept = Math.max(frames.kept, want.size)
        ms.read3 = performance.now() - t0
        if (tapOn()) tapStage('planes3', { frames: [...digests ?? []].sort(([x], [y]) => x - y) })
        if (!ok3 || (planes ? raw : bytes).size !== want.size) return out('unreadable', 'the third read was refused', { tracks: briefs })
        if (mixed) return out('unreadable', 'the shot\'s frames came in two kinds', { tracks: briefs })

        await held()
        t0 = performance.now()
        const still = plan.others.find(({ track }) => checked[track]!.model === 'identity')
        // A disputed camera move must still face the full-detail stationary check.
        const smooth = live && aligned && still && directlyAligned(still.apart, aligned) && planes?.foreground
        const periodic = live ? (smooth ? 'filtered' : 'plain') : undefined
        const takeUploads = () => {
          const n = pending
          pending = 0
          return n
        }
        const o = await orderOn(g, planes ? units16() : tabTable(repairOf(kind!)), { tab: !planes, pace, perRow, packer, periodic, takeUploads })
        try {
          let convert = smooth || planes?.convert
          const frame = (q: number) => bytes.get(q)!
          const expand = async (required: ReadonlySet<number>) => {
            await held()
            if (!convert) return
            since = performance.now()
            for (const q of required) {
              if (bytes.has(q)) continue
              if (pending === COLOUR_UPLOADS) await drain()
              const target = targets.pop() ?? storage(device, W * H * 8)
              bytes.set(q, target)
              const saved = raw.get(q)!
              if (saved instanceof Uint8Array) convert(saved, target)
              else saved.convert(target)
              await uploaded()
            }
            if (!g.timestamps) await drain()
          }
          const pairs = new Set(plan.pairs.flatMap((n) => [n, n + 1]))
          await expand(pairs)
          const proveMotion = live && !!options.direct && !tapOn()
          const { noise: sampled, shares, fronts } = await sharesOf(checked, plan, o, frame, (picks) => {
            if (planes) {
              const keep = new Set(picks.flatMap((n) => [n - 1, n, n + 1]))
              // Use spare slots for already expanded pictures needed by the final colour check.
              if (local && !smooth) for (const q of pairs) {
                if (keep.size >= 3 * SAMPLE) break
                if (bytes.has(q)) keep.add(q)
              }
              drop(keep)
              return expand(keep)
            }
            return held()
          }, proveMotion && !smooth)
          // Measure each noise threshold on the pictures it judges. Changing
          // filters invalidates the expanded pixels, but keeps the verified bytes.
          let noise = sampled
          if (smooth) {
            drop()
            convert = planes.convert
            await expand(pairs)
            noise = await o.noise(frame, plan.pairs, plan.pairs.map((n) => stepOf(checked[plan.most]!, n)), proveMotion)
          }
          // Enlarged to twice its size or more, a faint line is too soft for the check of still graphics below, and a single
          // pixel of the video covers what the closer look for a carried drawing counts. It keeps the reference's bounds.
          const { width, height } = sourceSize(feed.config)
          const large = live && 2 * width > W && 2 * height > H, limit = large ? AUTO_SHARE : IDENTITY
          if (tapOn()) {
            tapStage('tau', noise)
            tapStage('shares', { shares, fronts, ...(live && { limit }), ...(smooth && { sampled }) })
          }
          const done = orderOf(checked, () => shares, undefined, limit)
          longestGpu = Math.max(longestGpu, o.stats.longestGpu)
          const v = { fastest: Math.max(...tracks.filter(moves).map(speedOf)), support: tracks[lead]!.support, share: apartShare(shares, checked, lead).share }
          const details = {
            tracks: briefs, tau: noise.tau, shares: shares.slice(0, tracks.length), order: v,
            ...(secondary.length && { secondary: secondary.map((t, i) => ({ track: briefOf(t), share: shares[tracks.length + i]! })) }),
          }
          if (tapOn()) tapStage('order', { v, order: done.order, reason: done.reason })
          const autoRefusal = done.order[0] !== 'moved' ? done.reason : undefined
          const declined = (deferred?: Linked) => out(stageOf(done.order, done.reason), done.reason, { ...details, deferred })
          const defer = !!autoRefusal && !(live && extraAttempt(v, options.independentLimit?.()))
          if (defer && !live) return declined()
          // no motion limit can recover a weak lead
          if (defer && !extraAttempt(v, 1)) return out('weak', 'camera motion too slow or weak to verify', details)
          if (live && aligned && stationaryConflict(checked, plan, aligned, fronts)) {
            return out('still', 'stationary detail contradicts the camera motion', details)
          }
          if (local && !noise.motion) {
            drop(pairs)
            await expand(pairs)
            const stationary = tracks[plan.most]!.model === 'identity' ? noise.tau : undefined
            const motion = await colourMotion(o, frame, plan.pairs, stationary)
            longestGpu = Math.max(longestGpu, o.stats.longestGpu)
            if (!motion) return out('still', 'the sampled colours show too little motion', details)
          }
          // A graphic over the picture is kept in place.
          const seen = await o.graphic(frame, looks, (n, m) => stepBetween((q) => matrixOf(tracks[lead]!, q), n, m), (batch) => {
            const keep = new Set(batch.flat())
            drop(keep)
            return expand(keep)
          })
          longestGpu = Math.max(longestGpu, o.stats.longestGpu)
          const zone = isGraphic(seen) ? seen.zone : undefined
          if (tapOn()) tapStage('graphic', { looks, pixels: seen.pixels, lasting: seen.lasting, zone })
          const moved = { tracks, lead, tau: noise.tau, kind: kind!, zone, carry: large ? AUTO_CARRY : undefined }
          if (defer) return declined(moved)
          return out('moved', done.reason, { ...details, autoRefusal, lead, kind: kind!, moved })
        } catch (error) {
          if (!(error instanceof Error) || (error !== NO_NOISE && error !== NO_GRID)) throw error
          return out('unreadable', error.message, { tracks: briefs })
        } finally {
          ms.order = performance.now() - t0
          tally(o.stats)
          // (speed-ev) one evidence a shot: its longest submit and those over twice the aim are the shot's own
          add('order', o.stats, [...CARD, 'bands', 'over', 'longestGpu', 'long'])
          o.destroy()
        }
      } finally {
        drop()
        for (const saved of raw.values()) if (!(saved instanceof Uint8Array)) saved.destroy()
      }
    } catch (error) {
      if (error !== INVALID_MATRIX) throw error
      return out('unreadable', 'the motion check produced an invalid matrix')
    } finally {
      cells.destroy()
      free()
    }
  }

  const destroy = () => {
    closeSource()
    unit?.destroy()
    for (const r of rows.values()) r.destroy()
  }
  // Feed.holds expires at the shot boundary, even if the caller retains this analyser.
  const judgeShot: typeof judge = options.keepInputBytes || options.scanned ? (...args) => judge(...args).finally(closeSource) : judge
  return { judge: judgeShot, gated, luma32, destroy, costs }
}
