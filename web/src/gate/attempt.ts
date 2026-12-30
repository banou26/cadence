/** One moved attempt of a shot on the gate's card (slice 6, step 8a; tabgate1 design 2.2 (6), (7), (12) to (15)): its
 * outputs made by the engine in order, each with its rows on the card (src/gate/card.ts), in batches; each batch's rows
 * fed in order to the host's rules (src/gate/moved.ts `gateOf`), which alone decide: the
 * stop, then the scores' words. This file holds no rule of its own.
 *
 * What goes in: the device and how its engine reads frames (`Device`: the engine and the card are made here for the
 * attempt, their pipelines once a device as before, and every buffer they make is destroyed before it returns, whatever
 * happened); the shot (its tracks, lead, tau, length and the instants of its outputs); the frames, from a provider asked
 * for ranges of the shot's frames in order (`Frames`); and the options: `stop`, `wanted` (asked before each
 * range and each submit: false ends the attempt there as 'left'), `pace` (the player's word before each submit), the
 * costs (kept by the caller across attempts).
 *
 * What comes out (`Attempt`): the stage ('judged', 'left', 'failed', 'unreadable'); when judged, the decision of the
 * rules as the reference gives it (verdict, words, choose's lines with the door line, the stop row and every row up to
 * it, the scores), every output scored in order with its place k, instant t, source frame n, the card's read, its
 * dragged pair where a call closes and its row where it has one (an instant between source frames), and the place of
 * the stop; what it cost. `stop: false` scores every output (the card sends every batch; the decision is still the
 * stopped one, made from the same rows, and `unstopped` is the rules' end of every row): the stop changes nothing on the
 * card but that no batch is sent after it. Any error of the card, the engine or the provider ends as 'failed' with its
 * words, never an error that escapes and never a verdict: a plan beyond the engine's capacity, a pass
 * that did not cover its rows, a card error the device's scopes caught or one it raised meanwhile, and a dragged call
 * whose pair did not come back (moved.ts would read it as (0, 0)).
 *
 * With `policy` (src/gate/policy.ts) the decision is policy.ts `decide`'s and every output is scored whatever the rows
 * say: the batches stop only where a check the policy sets to 'shot' fired on the outputs so far and that stop is the
 * whole attempt's (`causal`). The result carries the held outputs, and each output its row as decided (its running
 * values those of the outputs shown) and why it is held. A dragged pair missing where a call closes, or given where none
 * does, is then a fault of that output: a policy that holds outputs holds it with those words (its pair unread) and
 * judges the shot; one that holds none (TODAY) fails the attempt as without a policy. A whole instant has no row. It is
 * held in the same way when a graphic over it could not be kept in place: a camera on twos moves there too. */

import type { Gpu, Pace } from '../device.ts'
import type { Moved, Plan } from '../render/host.ts'
import type { Engine, Source } from '../render/index.ts'
import type { Track } from '../record/track.ts'
import type { Repair } from '../source/host.ts'
import type { Size } from '../source/size.ts'
import type { Costs, GateCard, Job, Read } from './card.ts'
import type { Shot } from './follows.ts'
import type { Decision, Output, Row } from './moved.ts'
import type { Held, Input, Judged, Policy } from './policy.ts'

import { caught } from '../device.ts'
import { FAR, planOf } from '../render/host.ts'
import { engine, engineBytes, LAYERS } from '../render/index.ts'
import { curveOf, IDENTITY, readingOf, sample } from '../record/track.ts'
import { nearest } from '../record/timeline.ts'
import { cardBytes, countsOf, gateOn, MOST_OUTPUTS, ownOf } from './card.ts'
import { callsOf, spreadOf, standardCalls } from './drag.ts'
import { movingOf } from './follows.ts'
import { carries, othersOf } from './holds.ts'
import { BORDER, gateOf, REFERENCE } from './moved.ts'
import { causal, CHECKS, decide, skips } from './policy.ts'

/** The frames a range holds at most (design 2.2 (7)): with frames up to L in the store's 32 layers, the outputs still
 * to make read frames from L - 23 on, and a range of c frames overwrites those up to L + c - 32. */
export const RANGE = 8

/** The shot as the gate judges it: every track (the lead and every other moving one are read), the lead's index, tau,
 * the shot's frames and the instants of its outputs in order (shot-local times, whole ones and those past the ends
 * too: every output's place k counts), the blocks near a graphic to keep in place, and `carry` (src/gate/follows.ts). */
export type MovedShot = { tracks: Track[], lead: number, tau: number, count: number, instants: readonly number[], firstOutput?: number, zone?: Uint32Array, carry?: number }

/** The engine's store as a provider fills it: frame n into layer n mod LAYERS, from host bytes (`put`) or from a buffer
 * on this device (`putFromCard`, with the conversion in the same submission when supplied). */
export type Store = Pick<Engine, 'put' | 'putFromCard' | 'source'>
/** The frames of the shot. `range` is asked for frames [from, to) in order, from 0, at most RANGE at a
 * time, each range once: it puts every one into the store before it returns undefined, or returns the words of why
 * it cannot (the attempt ends 'unreadable', the shot repeats). It may throw: the attempt fails. Nothing else of the
 * attempt is encoded while a range is read. When `queue` is true, the next operation is a timed batch
 * on this queue. One submission per native picture can share the first readback. */
export type Frames = { range: (from: number, to: number, store: Store, queue: boolean) => Promise<string | undefined> }

/** The device and how its engine reads frames: 'reference' (uint16, through `table`) or 'tab' (bytes, put right by
 * `repair`, which the proofs need too). */
export type Device = { g: Gpu, source: Source, table?: Float32Array, repair?: Repair, sourceSize?: Size }

/** One output scored, in order: its place k among the attempt's outputs, its instant, its source frame, what the card
 * read, the (dragged, judged) of the call that closes there (where one does), and its row (an instant between source
 * frames; with its running values `torn twice` and `carried lasting` as the rules made them). */
export type Scored = {
  k: number, t: number, n: number, read: Read, drag?: readonly [number, number], row?: Row
  /** with a policy: why the output is held (its check and the reference's words), and its fault (a dragged pair) */
  held?: Pick<Held, 'check' | 'why'>, fault?: string, pairFault?: true
}

/** The policy's input for an output, also the source for the tab's saved readings. */
export const inputOf = ({ k, t, read, drag, fault, pairFault }: Scored, measureEdge: boolean): Input => {
  if (measureEdge && !read.pieces) throw new Error(`gate: output ${k} has no seam reading`)
  return {
    t, ...(measureEdge && { edge: { bare: read.bare, pieces: read.pieces! } }),
    ...(drag && { drag }), ...(t !== Math.floor(t) && { counts: countsOf(ownOf(read)) }),
    ...(fault !== undefined && { fault }), ...(pairFault && { pairFault }),
  }
}

/** What an attempt cost: the card's awaited submits, batches, outputs made (a stopped attempt's last batch makes some
 * after the stop), proofs and dragged calls, ms on the card's clock by kind and summed, the longest readback wait
 * and the longest single GPU submission, every piece encoded and the longest of each kind. Count the engine's and
 * card's retained buffers including reusable timestamp and result reads. Temporary overflow staging lasts only
 * through their own read. Also report the ranges and frames read and the wall ms. */
export type Cost = {
  submits: number, batches: number, outputs: number, proofs: number, calls: number,
  ms: Record<string, number>, cardMs: number, pieces: Record<string, number>, encoded: Record<string, number>,
  longestOf: Record<string, number>, longestWall: number, longestGpu: number,
  bytes: number, engineBytes: number, cardBytes: number, ranges: number, frames: number, wallMs: number,
}

export type Stage = 'judged' | 'left' | 'failed' | 'unreadable'
export type Attempt = {
  stage: Stage
  /** 'moved' only when judged so; anything not judged repeats */
  verdict: 'moved' | 'repeat'
  /** the decision's `why` ('moved' or `refused: <the reference's words>`), else `not judged: <words>` */
  why: string
  /** why it was not judged: the error, the refused range, or what ended it */
  words?: string
  /** the rules' decision of the rows up to the stop (judged only) */
  decision?: Decision
  /** with `stop: false`: the rules' end of every row, as if no stop fired */
  unstopped?: Decision
  /** every output scored, in order (judged only): up to the stop's output with `stop`, all with `stop: false` */
  outputs: Scored[]
  /** with a policy: every output held, in order (judged only) */
  held?: Held[]
  /** where the stop fired: its row, and that row's output and instant */
  stop?: { row: number, k: number, t: number }
  cost: Cost
}

export type Seen = { k0: number, reads: Read[], card: GateCard, engine: Engine }
/** What the attempt makes its engine and card with (tests give made-up ones). */
export type Make = { engine: typeof engine, card: typeof gateOn }
export type Options = {
  /** How the renderer fills thin strips. Older measurements use the neighbouring frames. */
  fill?: Moved['fill']
  /** With own fill, run the whole search unless explicitly measuring the mismatch alone. */
  seam?: 'full' | 'unsearched'
  /** judge by this policy (policy.ts `decide`) instead of the reference's rules */
  policy?: Policy
  /** false: every output scored (measurement; never in play). Under a policy the decision is still the stopped one: the
   * outputs after a 'shot' check's stop carry no row, and there is no `unstopped` */
  stop?: boolean
  /** Asked after compilation and before each range and submit. False ends the attempt there ('left'). */
  wanted?: () => boolean
  /** the player's word before each submit; a throw of it ends the attempt as 'left' */
  pace?: Pace
  /** Optional upper limit on the estimated milliseconds of work grouped into one submit. */
  submitMs?: number
  /** the card's measured costs, kept by the caller across attempts */
  costs?: Costs
  /** the engine's plan slots (32, the player's, by default) */
  slots?: number
  /** The card's work bands, proof instrumentation and whether the caller needs diagnostic buffers. */
  card?: { band?: number, proofs?: boolean, readingsOnly?: boolean, byStrength?: boolean }
  /** tests: output k does not ride in a batch whose first output is k0 */
  cut?: (k0: number, k: number) => boolean
  /** tests: after each batch came back, before the next range is read */
  seen?: (s: Seen) => Promise<void>
  make?: Make
}

/** The end of an attempt by `wanted` or by the player's word: not an error. */
class Left extends Error {}
const said = (x: unknown) => (x instanceof Error ? x.message : typeof x === 'string' ? x : JSON.stringify(x))

/** The frames an output's plan reads, lowest and highest: frame n, the fill's candidates, the readings' frames, and
 * frame n's neighbours in the shot, which its follows and its proof read. */
export const framesOf = (plan: Plan, count: number) => {
  let lo = plan.n, hi = plan.n
  const include = (m: number) => {
    lo = Math.min(lo, m)
    hi = Math.max(hi, m)
  }
  for (const { m } of plan.borderHistory ?? plan.candidates) include(m)
  for (const { frame } of plan.readings) include(frame)
  if (plan.kept) for (const { m } of plan.kept.beside) include(m)
  for (const m of [plan.n - 1, plan.n + 1]) if (m >= 0 && m < count) include(m)
  return [lo, hi] as const
}
/** No output at t or after reads a frame under this (render/host.ts planOf: candidates within FAR of t, the brackets,
 * frame n's neighbours). */
export const lowOf = (t: number, count: number) => Math.max(0, Math.min(Math.ceil(t - FAR), nearest(t, count) - 1, Math.min(Math.max(Math.floor(t), 0), count - 1)))

const MAKE: Make = { engine, card: gateOn }

/** What a shot costs the gate, by its kind: its moving tracks, and the source frames whose outputs read a proof
 * (src/gate/holds.ts `carriedAt`: an instant strictly between source frames and strictly inside the shot, whose lead
 * carries some pixel CARRY px or more). From the tracks alone: no plan is made. */
export const kindOf = (shot: MovedShot) => {
  const moving = movingOf(shot.tracks)
  const lead = shot.tracks[shot.lead]
  const proofs = new Set<number>()
  if (lead) {
    const curve = curveOf(lead)
    for (const t of shot.instants) {
      if (t === Math.floor(t) || !(t > 0 && t < shot.count - 1)) continue
      const n = nearest(t, shot.count)
      if (!proofs.has(n) && carries(readingOf(lead, n, sample(lead, t, curve)), shot.carry)) proofs.add(n)
    }
  }
  return { moving: moving.length, others: othersOf(shot.lead, moving).length, proofs: proofs.size }
}

/** The bytes `attempt(d, shot, frames, opt)` allocates, from the sizes alone, before anything is made: its engine's
 * (`opt.slots`) and its card's (the shot's moving tracks; the proof's buffers when some output reads a proof and
 * `opt.card.proofs` is not false). EQUAL to the `cost.bytes` it reports when every output is made (a judged attempt with
 * no stop); an upper bound when it ends sooner. */
export const attemptBytes = (d: Pick<Device, 'g' | 'source'>, shot: MovedShot, opt: Pick<Options, 'slots' | 'card' | 'fill'> = {}) => {
  const k = kindOf(shot)
  const engine = engineBytes(d.source, opt.slots)
  const card = cardBytes({ timestamps: d.g.timestamps, readingsOnly: opt.card?.readingsOnly, moving: k.moving, spread: spreadOf(shot.instants), seam: opt.fill === 'own', ...(k.proofs && opt.card?.proofs !== false && { proof: { tab: d.source === 'tab', others: k.others } }) })
  return { bytes: engine + card, engineBytes: engine, cardBytes: card }
}

const costOf = (card: GateCard | undefined, e: Engine | undefined, ranges: number, frames: number, wallMs: number): Cost => {
  const st = card?.stats
  const ms = { ...st?.ms } as Record<string, number>
  return {
    submits: st?.submits ?? 0, batches: st?.batches ?? 0, outputs: st?.outputs ?? 0, proofs: st?.proofs ?? 0, calls: st?.calls ?? 0,
    ms, cardMs: Object.values(ms).reduce((s, x) => s + x, 0), pieces: { ...st?.pieces } as Record<string, number>,
    encoded: { ...st?.encoded } as Record<string, number>, longestOf: { ...st?.longestOf } as Record<string, number>,
    longestWall: st?.longestWall ?? 0, longestGpu: st?.longestGpu ?? 0,
    bytes: (e?.bytes ?? 0) + (card?.bytes ?? 0), engineBytes: e?.bytes ?? 0, cardBytes: card?.bytes ?? 0, ranges, frames, wallMs,
  }
}

/** A policy's decision as the attempt gives it: every output up to the stop's (all with `stop: false`), each with its
 * row as decided and why it is held. */
const judgedBy = (d: Judged, scored: Scored[], stopping: boolean) => {
  const rows = new Map<number, Row>(d.rows.map((r) => [r.t, r]))
  const why = new Map(d.held.map((h) => [h.t, h]))
  for (const h of d.held) if (h.row) rows.set(h.t, h.row)
  const kept = stopping && d.at !== undefined ? scored.slice(0, d.at + 1) : scored
  const outputs = kept.map((o): Scored => {
    const h = why.get(o.t), row = rows.get(o.t)
    return { ...o, ...(row && { row }), ...(h && { held: { check: h.check, why: h.why } }) }
  })
  const at = d.at === undefined ? undefined : scored[d.at]!
  return { decision: d as Decision, outputs, held: d.held, ...(at && { stop: { row: d.stop!, k: at.k, t: at.t } }) }
}

/** One moved attempt of `shot` on `d`'s device, its frames from `frames`. Never throws. */
export const attempt = async (d: Device, shot: MovedShot, frames: Frames, opt: Options = {}): Promise<Attempt> => {
  const t0 = performance.now()
  const make = opt.make ?? MAKE
  const stopping = opt.stop !== false
  const wanted = opt.wanted ?? (() => true)
  const { count, instants, tau } = shot
  const N = instants.length
  let e: Engine | undefined, card: GateCard | undefined, ranges = 0, read = 0
  // what is kept of the run once it ends, for the cost (the card's stats and bytes before it is destroyed)
  let cost: Cost | undefined

  const ask = () => {
    if (!wanted()) throw new Left('no longer wanted')
  }
  const run = async () => {
    if (!(Number.isInteger(count) && count >= 1)) throw new Error(`gate: a shot of ${count} frames`)
    // no output, no row: the rules would find nothing wrong and say 'moved' of a shot never judged
    if (!N) throw new Error('gate: a shot with no outputs')
    if (instants.some((t, i) => !Number.isFinite(t) || (i > 0 && !(t > instants[i - 1]!)))) throw new Error('gate: the instants are not in order')
    if (!shot.tracks[shot.lead]) throw new Error(`gate: no track ${shot.lead} to lead`)
    const moved = {
      tracks: shot.tracks, lead: shot.lead, tau, curves: shot.tracks.map((t) => curveOf(t)), count,
      fill: opt.fill, measureEdge: opt.fill === 'own', zone: shot.zone, readingsOnly: opt.card?.readingsOnly,
    }
    const ns = instants.map((t) => nearest(t, count))
    // the outputs a dragged call closes at (ev:561-562): each must come back with its pair, and no other
    const spread = spreadOf(instants), closing = new Set(callsOf(ns, spread))
    const standard = spread === 2 && shot.firstOutput !== undefined ? standardCalls(ns, shot.firstOutput) : undefined
    const copied = new Set<number>()
    const lead = moved.tracks[moved.lead]!
    if (standard && moved.readingsOnly && lead.model === 'translation') {
      // An identity read shows exactly its prepared drawing, without a border or a filter.
      const original = (k: number) => {
        const a = readingOf(lead, ns[k]!, sample(lead, instants[k]!, moved.curves[moved.lead]!))
        return IDENTITY.every((v, i) => a[i] === v)
      }
      const same = (k: number) => ns[k - 1] === ns[k] && original(k - 1) && original(k)
      for (const k of standard) {
        if (closing.has(k) || !closing.has(k - 1) || !same(k) || !same(k - 2) || !same(k - 4)) continue
        standard.delete(k)
        copied.add(k)
      }
    }
    const g: Shot = { tracks: shot.tracks, count, carry: shot.carry }
    // the rules: `s` stops (the reference's verdict), `all` takes every row when nothing stops
    const policy = opt.policy
    const s = gateOf(count)
    const all = stopping ? s : gateOf(count, { stop: () => undefined, end: REFERENCE.end })
    // under a policy: every output as moved, in order; asked after each batch only when a stop there is final
    const inputs: Input[] = [], judging = { count, tau: tau * 255, tracks: shot.tracks, lead: shot.lead }
    const holds = policy !== undefined && skips(policy)
    const asks = policy !== undefined && stopping && causal(policy) && CHECKS.some((c) => policy[c] === 'shot')
    const scored: Scored[] = []
    // each scored output's row index (an instant between source frames), in `all`'s rows
    const rowOf: (number | undefined)[] = []
    let rows = 0

    try {
      e = await make.engine(d.g, d.source, d.table, opt.slots, undefined, ask)
      if (d.source === 'tab') e.setColour(d.repair)
      card = await make.card(d.g, e, {
        beforeAllocate: ask,
        costs: opt.costs, submitMs: opt.submitMs, spread, standardCalls: standard,
        primaryCalls: standard ? closing : undefined, seam: moved.measureEdge ? opt.seam ?? 'full' : undefined,
        band: opt.card?.band, proofs: opt.card?.proofs, readingsOnly: opt.card?.readingsOnly, byStrength: opt.card?.byStrength, repair: d.repair, sourceSize: d.sourceSize,
        pace: async () => {
          ask()
          if (!opt.pace) return
          try {
            await opt.pace()
          } catch (error) {
            throw new Left(`the player's word: ${said(error)}`)
          }
          ask()
        },
      })
      const plans: ({ job: Job, lo: number, hi: number } | undefined)[] = []
      const planAt = (j: number) => {
        let p = plans[j]
        if (!p) {
          const plan = planOf(moved, instants[j]!, false, ns[j + 1] ?? count)
          const [lo, hi] = framesOf(plan, count)
          plans[j] = p = { job: { plan, tau, shot: g, k: j }, lo, hi }
        }
        return p
      }
      // the store holds frames [max(0, L - LAYERS), L)
      let L = 0
      while (scored.length < N) {
        const k = scored.length
        // the lowest frame an output still to make reads: planned ahead while a later output could read lower
        let keep = Infinity
        for (let j = k; j < N && lowOf(instants[j]!, count) < keep; j++) keep = Math.min(keep, planAt(j).lo)
        const next = planAt(k)
        // End on a whole range unless we reach the shot end or output k needs the partial range.
        const limit = Math.min(count, keep + LAYERS)
        const whole = limit - (limit - L) % RANGE
        const through = limit === count || next.hi >= whole ? limit : whole
        const uploading = L < through && d.g.timestamps && d.source === 'reference' && !!opt.card?.readingsOnly
        while (L < through) {
          const c = Math.min(RANGE, through - L)
          ask()
          const why = await frames.range(L, L + c, e, d.g.timestamps && L + c === through)
          ranges++
          if (why !== undefined) {
            // a range the provider gave up because the attempt was no longer wanted ends it as such, not as unreadable
            ask()
            return { stage: 'unreadable' as const, words: why }
          }
          read += c
          L += c
        }
        if (next.hi >= L || next.lo < L - LAYERS) throw new Error(`gate: output ${k} (t ${instants[k]}) reads frames ${next.lo} to ${next.hi}, which the store's ${LAYERS} layers cannot hold with frame ${keep} still to read`)
        const jobs: Job[] = []
        for (let j = k; j < N && jobs.length < MOST_OUTPUTS; j++) {
          if (j > k && opt.cut?.(k, j)) break
          const p = planAt(j)
          if (p.hi >= L || p.lo < L - LAYERS) break
          jobs.push(p.job)
        }
        const reads = await card.batch(jobs, uploading)
        if (!reads.length || reads.length > jobs.length) throw new Error(`gate: a batch of ${jobs.length} outputs gave ${reads.length}`)
        const fed: Input[] = []
        for (const read of reads) {
          // The card returns the first part of its offer. Use the same position
          // for the instant, the motion pair and the compact record.
          const j = scored.length, t = instants[j]!, whole = t === Math.floor(t)
          const primary = closing.has(j), duplicate = copied.has(j)
          const r = duplicate ? { ...read, drag: scored[j - 1]!.drag } : read
          const expected = primary || standard?.has(j) || duplicate
          const pairFault = duplicate && read.drag ? `gate: unexpected pair at shared output ${j}`
            : expected && !r.drag ? `gate: output ${j} (t ${t}): a dragged call closes there and the card gave no pair; it is never judged as (0, 0)`
            : !expected && r.drag ? `gate: output ${j} (t ${t}): the card gave a dragged pair where no call closes`
            : undefined
          const fault = pairFault ?? (holds && whole && (r.doubtMost ?? 0) > BORDER
            ? `a moving picture torn at its edge: ${r.doubtMost} pixels that no other frame shows, in one window of a whole instant, over ${BORDER}` : undefined)
          if (fault !== undefined && !holds) throw new Error(fault)
          const output: Scored = { k: j, t, n: ns[j]!, read: r, ...(primary && r.drag && { drag: r.drag }), ...(fault !== undefined && { fault }) }
          if (whole && pairFault) output.pairFault = true
          scored.push(output)
          rowOf.push(whole ? undefined : rows++)
          fed.push(inputOf(output, moved.measureEdge))
        }
        let stopped = false
        if (policy) {
          inputs.push(...fed)
          stopped = asks && decide(judging, inputs, policy).at !== undefined
        } else {
          stopped = s.feed(fed as Output[])
          if (all !== s) all.feed(fed as Output[])
        }
        for (let j = k; j < k + reads.length; j++) plans[j] = undefined
        await opt.seen?.({ k0: k, reads, card, engine: e })
        if (stopped && stopping) break
      }
      if (policy) return { stage: 'judged' as const, ...judgedBy(decide(judging, inputs, policy), scored, stopping) }
      const decision = s.end()
      const unstopped = stopping ? undefined : all.end()
      // the stop's output: the one whose row the stop fired on
      const at = decision.stop === undefined ? undefined : rowOf.indexOf(decision.stop)
      const kept = stopping && at !== undefined ? scored.slice(0, at + 1) : scored
      const rowsOf = all.rows
      const outputs = kept.map((o, i) => (rowOf[i] === undefined ? o : { ...o, row: rowsOf[rowOf[i]!]! }))
      return {
        stage: 'judged' as const, decision, ...(unstopped && { unstopped }), outputs,
        ...(at !== undefined && { stop: { row: decision.stop!, k: scored[at]!.k, t: scored[at]!.t } }),
      }
    } finally {
      cost = costOf(card, e, ranges, read, 0)
      card?.destroy()
      e?.destroy()
    }
  }

  // the scopes themselves may fail (a lost device): that too is 'failed', never an error that escapes
  const { value, thrown, errors } = await caught(d.g, run).catch((error: unknown) => ({ value: undefined, thrown: undefined, errors: [said(error)] }))
  const spent = { ...(cost ?? costOf(undefined, undefined, ranges, read, 0)), wallMs: performance.now() - t0 }
  const not = (stage: Stage, words: string): Attempt => ({ stage, verdict: 'repeat', why: `not judged: ${words}`, words, outputs: [], cost: spent })
  if (errors.length) return not('failed', `the card: ${errors.join('; ')}`)
  if (thrown instanceof Left) return not('left', thrown.message)
  if (thrown !== undefined) return not('failed', said(thrown))
  const v = value!
  if (v.stage === 'unreadable') return not('unreadable', v.words)
  return { ...v, verdict: v.decision.verdict, why: v.decision.why, cost: spent }
}
