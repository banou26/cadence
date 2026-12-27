// pin1, step 1: the host's tracks replayed in node on what a record of tools/stages-shots.ts holds. The card's answers
// (every vote, hold, share, refined place, measure and search, as tracks.asked, tracks.refined, tracks.measure and
// tracks.search hold them, in their order; a record made before tracks.asked holds the votes' calls in tracks.votes) are given back to the host's own code (src/link/solve.ts estimateOf, then
// the secondary tracks as src/analyse/shadow.ts makes them, the plan and the order), from the stages before them
// (candidates, chains, rigid, shot). Every value the host makes is then compared, in the order the host makes it, with
// the record's: the questions it asks the card (their matrices), the least squares' inputs and outputs, the tracks,
// the plan and the order. Run on the machine that made a record, a replay that agrees everywhere shows that node
// computes what that browser computed; run on another machine, it shows whether that processor computes the same.
//
// usage: node tools/stages-replay.ts <records> [--out <file.json>] [--shots <id>,...] [--locate <other records>] [--plant]
//   prints, for each shot, the first host value apart from the record (or "agrees") and writes every shot's outputs
//   (the solve's outputs, the tracks, the order) as JSON with each number's bits, so that two machines' files compare.
//   --locate: for each shot, the first note where the other folder's record of it parts from this one in the order
//   the host worked, and whether the card's answer or the host's question differs there.
//   --plant: a negative control: the first measure's answer one ulp off; every shot that measures must then part.
import { readFileSync, writeFileSync } from 'node:fs'
import { registerHooks } from 'node:module'
import { fileURLToPath } from 'node:url'

import type { Chain, State } from '../src/link/chains.ts'
import type { TrackOps, TrackPair } from '../src/link/solve.ts'
import type { Matrix, Track } from '../src/record/track.ts'
import type { ShotRecord } from './stages-compare.ts'

import { f32, MOST_MOVING, MOST_TRACKS } from '../src/host.ts'
import { join, merge, shareOf } from '../src/link/chains.ts'
import { apartShare, leadOf, orderOf, sharesPlan, speedOf } from '../src/gate/order.ts'
import { moves } from '../src/record/track.ts'
import { firstDifference, load, stagesOf } from './stages-compare.ts'

if (import.meta.main) {
  // Both the diagnostic recorder and the solver import shaders through the arithmetic mode.
  registerHooks({
    resolve(spec, ctx, nextResolve) {
      const q = spec.indexOf('?')
      if (q <= 0) return nextResolve(spec, ctx)
      const r = nextResolve(spec.slice(0, q), ctx)
      return { url: r.url + spec.slice(q), format: 'module', shortCircuit: true }
    },
    load(url, ctx, nextLoad) {
      const q = url.indexOf('?')
      if (q <= 0) return nextLoad(url, ctx)
      const text = url.endsWith('?raw') ? readFileSync(fileURLToPath(url.slice(0, q)), 'utf8') : ''
      return { format: 'module', source: `export default ${JSON.stringify(text)}`, shortCircuit: true }
    },
  })
}
const { askTap, canonical, tapForget, tapStage, tapStop, tapTaken, tapTrackOps, trackValue } = await import('../src/stages.ts')
const { estimateOf, keptOf } = await import('../src/link/solve.ts')

/** A value of the canonical text (src/stages.ts canonical) back as the value: the tagged numbers, undefined, bigints,
 * Maps and Sets, and the listed typed arrays. A typed array written as its length and hash stays that object. */
export const decode = (x: unknown): unknown => {
  if (Array.isArray(x)) return x.map(decode)
  if (!x || typeof x !== 'object') return x
  const o = x as Record<string, unknown>
  const keys = Object.keys(o)
  if (keys.length === 1 && keys[0]!.startsWith('$')) {
    const k = keys[0]!, v = o[k]
    if (k === '$n') return Number(v === '-0' ? '-0' : v)
    if (k === '$undefined') return undefined
    if (k === '$bigint') return BigInt(v as string)
    if (k === '$Map') return new Map((v as [unknown, unknown][]).map(([a, b]) => [decode(a), decode(b)]))
    if (k === '$Set') return new Set((v as unknown[]).map(decode))
    if (k === '$gpu') return { gpu: v }
    if (Array.isArray(v)) {
      const make = (globalThis as unknown as Record<string, { from: (a: unknown[]) => unknown } | undefined>)[k.slice(1)]
      if (make) return make.from(v.map(decode))
    }
    return x
  }
  return Object.fromEntries(keys.map((k) => [k, decode(o[k])]))
}

/** A shot's stages by key (`name`, `name#2`): the JSON of each as written (decode gives its values). */
export const stagesByKey = (r: ShotRecord) => {
  const json = new Map<string, unknown>()
  for (const s of stagesOf(r)) json.set(s.key, JSON.parse(s.text))
  return json
}

type Follow = { p0: number, k0: number, kept: boolean, ends: { forward: string, backward: string }, steps: { q: number, state: string }[], chain: { states: Map<number, State>, picks: Map<number, number>, regions: number[] } }
type Region = string

/** The merged chains as src/link/chains.ts made them, rebuilt from the chains stage: each kept follow's picks in the
 * order they were found (its seed, then each step that moved, in order: the stage sorts a Map's entries by their text,
 * and src/link/solve.ts reads the picks' order where two neighbours are equally near), an end retry joined to its chain,
 * then merged by the host's own merge. Throws where the rebuilt chains are not the recorded ones. */
export const mergedOf = (stage: { follows: Follow[], kept: unknown[], merged: unknown[], agrees: unknown[] }, pairs: { matrices: Matrix[], supports: number[] }[]) => {
  const kept: Chain<Region>[] = []
  const numeric = <V>(m: Map<number, V>) => new Map([...m].sort((a, b) => a[0] - b[0]))
  for (const f of stage.follows) {
    if (!f.kept) continue
    const order = [f.p0, ...f.steps.filter((s) => s.state === 'move').map((s) => s.q)]
    const picks = new Map(order.map((q) => [q, f.chain.picks.get(q)!]))
    if (picks.size !== f.chain.picks.size || [...f.chain.picks].some(([q, k]) => picks.get(q) !== k)) throw new Error(`the follow from ${f.p0} ${f.k0}: its picks are not its seed and its moves`)
    const regions = new Map(f.chain.regions.map((q) => [q, `r${q}`]))
    const chain: Chain<Region> = { states: numeric(f.chain.states), picks, regions }
    const retry = f.ends.forward === '' || f.ends.backward === ''
    if (retry) {
      const at = kept.findIndex((c) => c.picks.get(f.p0) === f.k0)
      if (at < 0) throw new Error(`the retry from ${f.p0} ${f.k0} has no chain`)
      kept[at] = join(kept[at]!, chain)
    } else kept.push(chain)
  }
  const agrees: { i: number, j: number, agree: boolean }[] = []
  const merged = merge(kept, pairs.map((p) => ({ matrices: p.matrices, supports: p.supports })), agrees)
  const view = (c: Chain<Region>) => ({ states: c.states, picks: c.picks, regions: [...c.regions.keys()] })
  const text = (cs: Chain<Region>[]) => canonical(cs.map(view))
  if (text(kept) !== canonical(stage.kept) || text(merged) !== canonical(stage.merged) || canonical(agrees) !== canonical(stage.agrees)) {
    throw new Error('the rebuilt chains are not the recorded ones')
  }
  return merged
}

export type Apart = { at: number, stage: string, index: number, path: string, text: string }
export type Replayed = {
  /** the host's values compared, in the order the host made them */
  compared: number
  /** each value apart from the record, in that order (the first is the first host value apart) */
  apart: Apart[]
  /** where the replay could not go on (the host asked another question than the record holds) */
  broken?: string
  /** every note of the tracks' sub-stages in the order the host made it: its run (1, or 2 for the secondary tracks),
   * its stage and its index there */
  trace: { run: number, stage: string, index: number }[]
  /** each run's votes the host read (src/stages.ts tapTrackOps `tracks.votes`), sorted: a function of the shot */
  votes: unknown[][]
  /** the outputs: every solve's corrections and matrices, the tracks, the secondary tracks, the plan, the order */
  outputs: { solves: unknown[], tracks: unknown, secondary: unknown, plan: unknown, order: unknown, words?: unknown }
}

const SUB = ['tracks.votes', 'tracks.asked', 'tracks.refined', 'tracks.measure', 'tracks.search', 'tracks.solve.in', 'tracks.solve.out']
/** The sub-stages that hold the card's answers to the host's calls, in the order of the calls. */
const ASKED = ['tracks.asked', 'tracks.refined', 'tracks.measure', 'tracks.search']

/** A record's notes of the tracks' sub-stages, a run apart: those before the `tracks` stage, then those after it (the
 * secondary tracks; a sub-stage with nothing noted in a run is not posted, so the keys alone do not tell the run).
 * `legacy`: the record was made before `tracks.asked` (its `tracks.votes` holds the calls in order, as tracks.asked
 * does now): its tracks.votes is read as tracks.asked, and the host's read votes have nothing to compare with. */
export const runsOf = (r: ShotRecord) => {
  const ordered = stagesOf(r)
  const legacy = !ordered.some((s) => s.name === 'tracks.asked')
  const cut = ordered.findIndex((s) => s.key === 'tracks')
  const runs = [ordered.slice(0, cut), ordered.slice(cut + 1)].map((part) => {
    const notes = (name: string) => { const s = part.find((x) => x.name === name); return (s ? JSON.parse(s.text) : []) as Record<string, unknown>[] }
    const run = Object.fromEntries(SUB.map((s) => [s, notes(s)]))
    if (legacy) { run['tracks.asked'] = run['tracks.votes']!; run['tracks.votes'] = [] }
    return run
  })
  return { runs, legacy }
}

/** One ulp above a double (a positive or negative finite one). */
export const ulpUp = (x: number) => {
  const b = new DataView(new ArrayBuffer(8))
  b.setFloat64(0, x)
  const u = b.getBigUint64(0)
  b.setBigUint64(0, x === 0 ? 1n : x > 0 ? u + 1n : u - 1n)
  return b.getFloat64(0)
}

/** Replays a shot's tracks on its record's card answers. `plant` (a negative control): the first measure's first
 * matrix answered one ulp off in its x translation, so that the host's later values must part from the record's. */
export const replayShot = async (r: ShotRecord, plant = false): Promise<Replayed> => {
  // (dynamic: these import shader text, which node reads only once the hooks below are in place)
  const { mayJoin, secondaryOf } = await import('../src/analyse/shadow.ts')
  const { lossInvs } = await import('../src/link/measure.ts')
  const raw = stagesByKey(r)
  const get = (k: string) => decode(raw.get(k)) as never
  const shot = get('shot') as { count: number }
  const cands = get('candidates') as { stride: number, pairs: { candidates: { matrix: Matrix, model: string, support: number }[] }[] }
  const n = shot.count, stride = cands.stride
  const linkPairs = cands.pairs.map((p) => ({ matrices: p.candidates.map((x) => x.matrix), supports: p.candidates.map((x, k) => (k ? shareOf(x.support) : NaN)) }))
  const trackPairs: TrackPair[] = cands.pairs.map((p, q) => ({ matrices: linkPairs[q]!.matrices, models: p.candidates.map((x) => x.model), supports: linkPairs[q]!.supports.map((v, k) => (k ? v : shareOf(p.candidates[0]!.support))) }))
  const merged = mergedOf(get('chains'), linkPairs)
  const rigid = get('rigid') as { support: number, rigid: boolean }[]
  // a live shot's record (one refused for its number of tracks ends there, without secondary ones)
  const local = raw.has('secondary') || (raw.get('tracks') as { tracks: unknown[] }).tracks.length > MOST_TRACKS

  const { runs, legacy } = runsOf(r)
  let run = runs[0]!
  const next = Object.fromEntries(SUB.map((s) => [s, 0]))
  const out: Replayed = { compared: 0, apart: [], trace: [], votes: [], outputs: { solves: [], tracks: null, secondary: null, plan: null, order: null } }
  let at = 0
  const compare = (stage: string, index: number, mine: unknown, theirs: unknown) => {
    out.compared++
    const d = firstDifference(JSON.parse(canonical(mine)), theirs)
    if (d.path !== undefined) out.apart.push({ at, stage, index, path: d.path, text: d.text! })
    at++
  }
  class Broken extends Error {}
  const take = (stage: string, op?: string) => {
    const list = run[stage]!, i = next[stage]!++
    const e = list[i] as Record<string, unknown> | undefined
    if (!e) throw new Broken(`${stage}: the host asked a question more than the record holds (${list.length})`)
    if (op && e.op !== op) throw new Broken(`${stage}[${i}]: the host asked ${op}, the record holds ${String(e.op)}`)
    return decode(e) as { out: unknown, sums?: string }
  }
  // the tap, on, makes the notes the browser made. Before each op of the card, every note made since the op before
  // (that op's, then any least squares solved after it, in that order) is posted, so that the notes come back in the
  // order the host made them
  const posted: { seq: number, stage: string, text: string }[] = []
  let from = 1
  const flush = () => tapTaken(...SUB)
  let sums = ''
  let planted = 0
  const ops: TrackOps<Region> = {
    vote: async () => take('tracks.asked', 'vote').out as number[],
    votes: async () => take('tracks.asked', 'votes').out as number[][],
    strict: async () => take('tracks.asked', 'strict').out as number[],
    holds: async () => take('tracks.asked', 'holds').out as number,
    redrawnShare: async () => take('tracks.asked', 'redrawnShare').out as number,
    refined: async (jobs) => jobs.map(() => take('tracks.refined').out as Matrix),
    measure: async () => {
      const e = take('tracks.measure')
      sums = e.sums ?? ''
      const got = e.out as Matrix[]
      if (plant && planted++ === 0) got[0]![2] = ulpUp(got[0]![2]!)
      return got
    },
    search: async () => {
      const e = take('tracks.search').out as { reach: number, best: [number, number], found: Matrix[] } | null
      return e && { ...e, cells: 'cells' }
    },
    carry: () => 'carried',
    heldOf: async () => 'held',
    times: () => 'times',
  }
  const noted = tapTrackOps(ops, async () => sums)
  const flushing = Object.fromEntries(Object.entries(noted).map(([k, f]) => [k, (...a: unknown[]) => {
    flush()
    return (f as (...x: unknown[]) => unknown)(...a)
  }])) as unknown as TrackOps<Region>
  askTap({ type: 'diagnostic-stages', on: true }, (m) => { if (m.type === 'diagnostic-stage') posted.push({ seq: m.seq, stage: m.stage, text: m.text }) })
  tapForget()
  /** Takes the last notes, waits for the tap's posts (it hashes first, so they come in any order: an end stage is
   * posted last, and every stage from the run's first to it awaited) and compares every note with the record's. */
  const compareRun = async () => {
    flush()
    tapStage('replay.end', from)
    let end: number | undefined
    for (let t = 0; ; t++) {
      end ??= posted.find((p) => p.stage === 'replay.end')?.seq
      if (end !== undefined && posted.length === end - from + 1) break
      if (t > 10000) throw new Error('the tap did not post every note')
      await new Promise((f) => setTimeout(f, 1))
    }
    const all = posted.splice(0).sort((a, b) => a.seq - b.seq)
    from = end + 1
    const seen = Object.fromEntries(SUB.map((s) => [s, 0]))
    const check = (stage: string, v: unknown) => {
      const i = seen[stage]!++
      const theirs = run[stage]![i]
      if (theirs === undefined) { out.apart.push({ at: at++, stage, index: i, path: '.', text: 'not in the record' }); return }
      compare(stage, i, decode(v), theirs)
    }
    // the votes the host read: the browser posts them once a run, sorted (the replay posts before each call); a
    // legacy record has none to compare with. They are not a step of the host's order (tracks.asked is)
    const read: unknown[] = []
    for (const p of all) {
      if (p.stage === 'replay.end') continue
      for (const v of JSON.parse(p.text) as unknown[]) {
        if (p.stage === 'tracks.votes') { read.push(v); continue }
        out.trace.push({ run: run === runs[0] ? 1 : 2, stage: p.stage, index: seen[p.stage]! })
        if (p.stage === 'tracks.solve.out') out.outputs.solves.push(v)
        check(p.stage, v)
      }
    }
    // (as the parsed canonical text: its JSON is that text again, so it sorts as the tap sorted)
    out.votes.push(read.map((v) => [JSON.stringify(v), v] as const).sort((x, y) => (x[0] < y[0] ? -1 : x[0] > y[0] ? 1 : 0)).map(([, v]) => v))
    if (!legacy) for (const v of out.votes.at(-1)!) check('tracks.votes', v)
    for (const s of SUB) if (seen[s]! < run[s]!.length) out.apart.push({ at: at++, stage: s, index: seen[s]!, path: '.', text: `the record holds ${run[s]!.length - seen[s]!} more` })
  }
  try {
    let tracks: Track[]
    let secondary: Track[] = []
    try {
      const fine = raw.has('fineSteps') ? get('fineSteps') : undefined
      const fullFrame = raw.has('zoomFrame') ? () => 'frame' : undefined
      const timing = raw.has('stepped') ? (get('stepped') ? 'stepped' : 'continuous') : undefined
      const est = await estimateOf(flushing, trackPairs, merged, rigid, stride, n, local ? { mayJoin, source: fine, fullFrame, timing, most: MOST_MOVING } : {})
      tracks = est.tracks
      await compareRun()
      const value = { tracks: tracks.map(trackValue), tests: est.kept.map((k) => k.tests), held: est.held, identity: est.identity }
      out.outputs.tracks = value
      compare('tracks', 0, value, raw.get('tracks'))
      if (raw.has('secondary')) {
        run = runs[1]!
        for (const s of SUB) next[s] = 0
        const done = est.kept.map((k) => k.matrices)
        secondary = await secondaryOf(tracks, rigid, async (i) => {
          const k = await keptOf(flushing, trackPairs, merged[i]!, stride, n, done, rigid[i]!.support)
          if (k.kept) done.push(k.kept.matrices)
          return k.kept?.track
        })
        await compareRun()
        const value2 = { tracks: secondary.map(trackValue) }
        out.outputs.secondary = value2
        compare('secondary', 0, value2, raw.get('secondary'))
      }
    } catch (error) {
      if (!(error instanceof Broken)) throw error
      out.broken = error.message
      return out
    }
    const checked = tracks.concat(secondary)
    if (raw.has('plan')) {
      const plan = sharesPlan(checked, n)
      out.outputs.plan = plan
      compare('plan', 0, plan, raw.get('plan'))
    }
    // the order as src/analyse/shadow.ts makes it: early (no shares asked), or on the record's shares
    const recorded = raw.get('order') as { early?: boolean } | undefined
    if (recorded) {
      let order: unknown
      if (recorded.early) {
        const first = orderOf(tracks, () => { throw new Error('the record\'s order was early, the replay\'s asks the shares') })
        order = { early: true, order: first.order, reason: first.reason }
      } else {
        const { shares, limit } = get('shares') as { shares: number[], limit?: number }
        const done = orderOf(checked, () => shares, undefined, limit)
        const lead = leadOf(tracks)!
        const v = { fastest: Math.max(...tracks.filter(moves).map(speedOf)), support: tracks[lead]!.support, share: apartShare(shares, checked, lead).share }
        order = { v, order: done.order, reason: done.reason }
      }
      out.outputs.order = order
      compare('order', 0, order, recorded)
    }
    out.outputs.words = cardWords(get('noise') as { tau: number }, lossInvs)
    return out
  } finally {
    tapStop()
  }
}

/** The words the host makes for the tracks' card from the shot's tau (no card answer in them): the loss inverses of
 * every alignment (src/link/measure.ts lossInvs: _measure at tau, 6 steps; _refined at tau / 2 and _search at tau / f,
 * f = 2, 1, 10 steps), the card's uniform (src/link/card.ts params: tau, 2 tau, (4 + 2 16 / 9) tau^2) and the held
 * pass's (src/link/tracks.ts heldOf: 1 / tau, tau^2), each as the f32 the card reads. A COPY of the library's
 * expressions (tau * tau as there), not a call of them: the card's uniform is made inside src/link/card.ts cardOn. */
export const cardWords = ({ tau }: { tau: number }, lossInvs: (scale: number, iters: number) => number[]) => ({
  measure: lossInvs(tau, 6), refined: lossInvs(tau / 2, 10), search2: lossInvs(tau / 2, 10), search1: lossInvs(tau / 1, 10),
  card: [tau, 2 * tau, (4 + 2 * 16 / 9) * (tau * tau)].map(f32), held: [1 / tau, tau * tau].map(f32),
})

type Note = Record<string, unknown>
/** A note of the tracks' sub-stages as the questions the host asked the card and their answers. A grouped read
 * (`votes`, `strict`) is one question a job answered (the card's grouping follows its measured time, so one browser
 * may answer a trailing job in the group that another asks again alone, or never asks: `trailing`, past the jobs the
 * host required); a measure call is one question (a chunk's
 * chosen points are its jobs' union, so a job's answer depends on its chunk). */
export const questionsOf = (stage: string, e: Note): { key: string, answer: unknown, trailing?: boolean }[] => {
  const k = (...x: unknown[]) => JSON.stringify(x)
  const out = e.out as unknown[]
  if (stage === 'tracks.asked') {
    const jobs = e.jobs as Note[] | undefined
    if (e.op === 'vote') return [{ key: k('vote', e.q, e.m, e.base), answer: e.out }]
    if (e.op === 'votes') return out.map((a, i) => ({ key: k('vote', jobs![i]!.q, jobs![i]!.m, jobs![i]!.base), answer: a, trailing: i >= (e.required as number) }))
    if (e.op === 'strict') return out.map((a, i) => ({ key: k('strict', e.kind, jobs![i]!.q, jobs![i]!.m), answer: a, trailing: i >= (e.required as number) }))
    if (e.op === 'holds') return [{ key: k('strict', 'held', e.q, e.m), answer: e.out }]
    if (e.op === 'redrawnShare') return [{ key: k('strict', 'share', e.q, e.m), answer: e.out }]
  }
  if (stage === 'tracks.refined') return [{ key: k('refined', e.q, e.m, e.model), answer: e.out }]
  if (stage === 'tracks.measure') return [{ key: k('measure', e.model, e.jobs), answer: { out: e.out, sums: e.sums } }]
  if (stage === 'tracks.search') return [{ key: k('search', e.q, e.start, e.others, e.model), answer: e.out }]
  throw new Error(`no questions in ${stage} ${String(e.op)}`)
}

/** Where two records of one shot part first IN THE ORDER THE HOST WORKED (the trace of A's replay): the first
 * question A's host asked whose answer differs in B's record (`card`: the same question, another answer), a question
 * B never asked, or a least squares whose inputs or outputs differ though every answer before it was the same
 * (`host`: that would be the host's arithmetic). Up to it, the host had the same inputs on both sides. */
export const locate = (trace: Replayed['trace'], a: ShotRecord, b: ShotRecord) => {
  const A = runsOf(a).runs as Record<string, Note[]>[], B = runsOf(b).runs as Record<string, Note[]>[]
  // B's answers by question, each run apart, in the order B asked them
  const answers = B.map((run) => {
    const m = new Map<string, unknown[]>()
    for (const stage of ASKED) for (const e of run[stage]!) for (const { key, answer } of questionsOf(stage, e)) m.set(key, [...(m.get(key) ?? []), answer])
    return m
  })
  for (const [k, t] of trace.entries()) {
    const x = A[t.run - 1]![t.stage]![t.index]!
    const op = typeof x.op === 'string' ? x.op : null
    if (t.stage === 'tracks.solve.in' || t.stage === 'tracks.solve.out') {
      const y = B[t.run - 1]![t.stage]![t.index]
      if (y === undefined) return { at: k, ...t, side: 'missing in B', text: '', op }
      const d = firstDifference(x, y)
      if (d.path !== undefined) return { at: k, ...t, side: 'host', text: d.text!, op }
      continue
    }
    for (const { key, answer, trailing } of questionsOf(t.stage, x)) {
      const queue = answers[t.run - 1]!.get(key)
      // a trailing answer of a grouped read was not asked for: B may never have needed it
      if (!queue?.length && trailing) continue
      if (!queue?.length) return { at: k, ...t, side: 'host', text: 'a question B never asked', op }
      const theirs = queue.shift()
      const d = firstDifference(answer, theirs)
      // a measure's answer: the matrices, and the h64 of the last step's workgroup sums of its LAST chunk of 4 jobs
      // (src/link/tracks.ts measure; the tap reads the sums after the call). Where the job apart lies in that chunk,
      // equal sums and other matrices place it in the card's last step pass, which solves and updates on those sums;
      // in an earlier chunk the tap read nothing of its sums
      const job = t.stage === 'tracks.measure' ? /^\.out\[(\d+)\]/.exec(d.path ?? '') : null
      const chunks = Math.ceil(((x.jobs as unknown[] | undefined)?.length ?? 0) / 4)
      const chunk = job ? Math.floor(Number(job[1]) / 4) + 1 : 0
      const sums = !job ? '' : `; job ${job[1]}, in chunk ${chunk} of ${chunks}: ${chunk === chunks ? `the last step's sums ${(answer as Note).sums === (theirs as Note).sums ? 'equal' : 'differ'}` : 'its sums not read'}`
      if (d.path !== undefined) return { at: k, ...t, side: 'card', text: d.text! + sums, op }
    }
  }
  return null
}

/** Every number of a value as the hex of its 64 bits (so that two machines' outputs compare as text). */
export const bitsOf = (v: unknown): unknown => {
  if (typeof v === 'number') {
    const b = new DataView(new ArrayBuffer(8))
    b.setFloat64(0, v)
    return b.getBigUint64(0).toString(16).padStart(16, '0')
  }
  if (Array.isArray(v)) return v.map(bitsOf)
  if (v && typeof v === 'object') return Object.fromEntries(Object.entries(v).map(([k, x]) => [k, bitsOf(x)]))
  return v
}

if (import.meta.main) {
  const args = process.argv.slice(2)
  const value = (name: string) => {
    const i = args.indexOf(name)
    return i >= 0 ? args.splice(i, 2)[1] : undefined
  }
  const outFile = value('--out')
  const against = value('--locate')
  const plant = args.includes('--plant')
  const only = value('--shots')?.split(',')
  const [dir] = args
  if (!dir) {
    console.error('usage: node tools/stages-replay.ts <records> [--out <file.json>] [--shots <id>,...] [--locate <other records>] [--plant]')
    process.exit(2)
  }
  const all: Record<string, unknown> = {}
  const others = against ? load(against) : undefined
  for (const [id, r] of load(dir)) {
    if (only && !only.includes(id)) continue
    if (r.error || !r.stages?.some((s) => s.stage === 'tracks')) { console.log(`${id}: no tracks in the record`); continue }
    const got = await replayShot(r, plant)
    const first = got.apart[0]
    console.log(`${id}: ${got.compared} host values; ${got.broken ? `BROKEN ${got.broken}; ` : ''}${first ? `${got.apart.length} apart, the first: ${first.stage}[${first.index}]${first.path} ${first.text}` : 'agrees'}`)
    if (others) {
      const o = others.get(id)
      const where = o && !o.error ? locate(got.trace, r, o) : undefined
      console.log(`   against ${against}: ${where === undefined ? 'no record' : where === null ? 'the same notes' : `first apart at note ${where.at}: ${where.stage}[${where.index}] (run ${where.run}${where.op ? `, ${where.op}` : ''}), in what the ${where.side === 'card' ? 'card answered' : where.side === 'host' ? 'host asked' : where.side}: ${where.text}`}`)
    }
    all[id] = { compared: got.compared, apart: got.apart, broken: got.broken ?? null, outputs: bitsOf(got.outputs) }
  }
  if (outFile) writeFileSync(outFile, JSON.stringify({ node: process.version, v8: process.versions.v8, arch: process.arch, shots: all }, null, 1) + '\n')
}
