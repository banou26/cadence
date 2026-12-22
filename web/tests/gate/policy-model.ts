// A line-for-line model of the reference's REAL code on level-free rows (written by the review of policy.ts,
// policy1-review, 2026-12-12): evaluate-GE.py `made_up` with its hold (pending, flush, unshow, put, the write delay,
// `taken` kept until the next change), cli-GE.py `_attempt` (problem, edged, the fallback, nothing to gain) and
// `choose` (the first attempt with no change read alone, the second with `local` only when the first converts over the
// share dragged). The words are copied from cli-GE.py by hand, not imported from policy.ts, so the model is
// independent of the port. Only those of `border blob` are the tab's own: the reference counts it for a front layer, the
// tab for a graphic kept in place. It equals the real default run (meta.json D) on 283 of 283
// (policy-model.test.ts), where held_share 1.0 never fires. The fallback is cli._fallback with the lead's count (12 Dec
// 2026), not the reference's: the outputs between source frames (at no whole instant) held, over `heldShare` of all of
// them; an output held at a whole instant is in neither number (the reference counts every output in both), and the
// words name that count. Its `held_run` is not modelled. Faults (Input.fault) are the tab's own and not modelled.
import type { Counts, Row } from '../../src/gate/moved.ts'
import type { Act, Edge, Input, Policy } from '../../src/gate/policy.ts'

import { callsOf } from '../../src/gate/drag.ts'
import { IDENTITY } from '../../src/host.ts'
import { pyFixed, pyPercent, pySum } from '../../src/gate/moved.ts'
import { nearest } from '../../src/record/timeline.ts'

const BLOB = 100, TORN = 16, TORN_ONCE = 64, CARRIED = 50, BORDER = 16, DRAGGED = 0.1, JUDGED = 50, WHOLE = 0.01
const DRAG_JUDGED = 10, PERSIST = 24, WINDOW = 15, BARE = 15, BARE_WINDOW = 15, OFF = 1.0, SEEN = 1.0
const CHECKS = ['edge', 'blob', 'stuck', 'torn', 'carried', 'dragged'] as const

type P = Policy
const on = (p: P | null, name: string, act: string) => p === null || (p as Record<string, unknown>)[name] === act

// cli._patch(made, False, policy)
export const _patch = (made: Record<string, number>, policy: P | null): string | null => {
  const o = (n: string) => on(policy, n, 'shot')
  if (o('blob') && made['blob']! > BLOB) return `a patch of ${made['blob']} made up pixels in a ${WINDOW} px window, over ${BLOB}`
  if (o('stuck') && made['stuck blob']! > BLOB) return `a patch of ${made['stuck blob']} pixels held in place though the frames show them moving, in a ${WINDOW} px window, over ${BLOB}`
  if (o('torn') && made['torn twice']! > TORN) return `a tear of ${made['torn twice']} pixels held in place though a frame shows them moving and nothing near them holds, in a ${WINDOW} px window of two outputs within ${PERSIST} frames, over ${TORN}`
  if (o('torn') && made['torn blob']! > TORN_ONCE) return `a tear of ${made['torn blob']} pixels held in place though a frame shows them moving and nothing near them holds, in a ${WINDOW} px window of one output, over ${TORN_ONCE}`
  if (o('carried') && made['carried lasting']! > CARRIED) return `a drawing of ${made['carried lasting']} pixels moved though the frames show it holding still, in a ${WINDOW} px window, over ${CARRIED} in two frame pairs or more`
  if (o('torn') && made['border blob']! > BORDER) return `a moving picture torn at its edge: ${made['border blob']} pixels that no other frame shows, in a ${WINDOW} px window, over ${BORDER}`
  return null
}
// cli._held(row, policy)
export const _held = (row: Row, policy: P): string | null => {
  const o = (n: string) => on(policy, n, 'skip')
  if (o('blob') && row['blob'] > BLOB) return `a patch of ${row['blob']} made up pixels in a ${WINDOW} px window of this output, over ${BLOB}`
  if (o('stuck') && row['stuck blob'] > BLOB) return `a patch of ${row['stuck blob']} pixels held in place though the frames show them moving, in a ${WINDOW} px window of this output, over ${BLOB}`
  if (o('torn') && row['torn blob'] > TORN_ONCE) return `a tear of ${row['torn blob']} pixels held in place though a frame shows them moving and nothing near them holds, in a ${WINDOW} px window of this output, over ${TORN_ONCE}`
  if (o('torn') && row['torn twice'] > TORN) return `a tear of ${row['torn twice']} pixels held in place though a frame shows them moving, in a ${WINDOW} px window of this output and of one shown within ${PERSIST} frames, over ${TORN}`
  if (o('carried') && row['carried blob'] > CARRIED) return `a drawing of ${row['carried blob']} pixels moved though the frames show it holding still, in a ${WINDOW} px window of this output, over ${CARRIED}`
  if (o('torn') && row['border blob'] > BORDER) return `a moving picture torn at its edge: ${row['border blob']} pixels that no other frame shows, in a ${WINDOW} px window of this output, over ${BORDER}`
  return null
}
// cli._taken
export const _taken = (taken: number, judged: number) => judged >= DRAG_JUDGED && taken > DRAGGED * judged
  ? `${taken} of the ${judged} motions at this change of frame are taken back by the next frame, over ${pyPercent(DRAGGED, 0)}` : null
// cli.edge
export const edge = (e: Edge, tau: number, deep: number): string | null => {
  const [most, count, depth] = e.bare
  if (most > BARE && depth >= deep) return `${most} pixels in a ${BARE_WINDOW} px square at the frame's edge (${count} in all, ${depth} px deep) that no frame of the shot shows, in one output, over ${BARE}`
  const hit = e.pieces.filter((q) => q.depth >= deep && q.reading !== null && q.reading > OFF && q.mismatch > SEEN * tau)
  if (!hit.length) return null
  let q = hit[0]!
  for (const x of hit) if (x.reading! > q.reading!) q = x
  return `a frame filled in at the ${['left', 'right', 'top', 'bottom'][q.side]} edge, ${q.depth} px deep, sits ${pyFixed(q.reading!, 1)} px off the frame it continues at the seam, in one output, over ${pyFixed(OFF, 1)} px`
}

const lasting_ = (peak: Map<number, number>, n: number, lasting: number) => {
  let v = lasting
  for (const [m, x] of peak) if (Math.abs(m - n) >= 2) v = Math.max(v, Math.min(peak.get(n)!, x))
  return v
}
type St = { tears: [number, number][], twice: number, peak: Map<number, number>, lasting: number }

export type Made = {
  rows: Row[], aside: Row[], held: number[], why: string[], drag: [number, number], twice: number, lasting: number,
  asMoved?: { madeUp: number, moved: number, rows: number }, scores: Record<string, number>, flagged: Map<number, string>
}

/** evaluate-GE.made_up with hold, on level-free rows. */
export const madeUp = (count: number, outs: readonly Input[], pol: P, local: boolean, check: boolean, tau: number): Made => {
  const holding = CHECKS.some((c) => pol[c] === 'skip')
  const takenBack = holding && pol.dragged === 'skip' && (pol.dragEverywhere || local)
  const flagged = new Map<number, string>()
  const edged = () => (pol.edge === 'shot' ? flagged.values().next().value ?? null : null)
  const stop = (row: Row) => check && (_patch(row as unknown as Record<string, number>, pol) ?? edged())
  const hold = (t: number, row: Row | null): string | null => {
    const e = pol.edge === 'skip' ? flagged.get(t) : undefined
    if (e !== undefined) return e
    return row !== null ? _held(row, pol) : null
  }
  let st: St = { tears: [], twice: 0, peak: new Map(), lasting: 0 }
  const running = (s: St, t: number, n: number, tear: number, blob: number): St => {
    const crossed = s.tears.filter(([u]) => t - u <= PERSIST)
    const mark = new Map(s.peak)
    mark.set(n, Math.max(mark.get(n) ?? 0, blob))
    let twice = s.twice
    for (const [, v] of crossed) twice = Math.max(twice, Math.min(tear, v))
    return { tears: [...crossed, [t, tear]], twice, peak: mark, lasting: lasting_(mark, n, s.lasting) }
  }
  const rows: Row[] = [], aside: Row[] = [], holds: number[] = [], reasons: string[] = [], marked = new Set<number>()
  let pending: { t: number, n: number, row: Row | null }[] = []
  let shown: { t: number, n: number, tear: number, blob: number }[] = []
  let taken: { m: number, why: string } | null = null
  const drag: [number, number] = [0, 0]
  let last: number[] = []
  const flush = () => {
    for (const x of pending) {
      if (marked.has(x.t)) continue
      if (x.row) rows.push(x.row)
    }
    pending = []
  }
  const unshow = (gone: Set<number>) => {
    shown = shown.filter((x) => !gone.has(x.t))
    st = { tears: [], twice: 0, peak: new Map(), lasting: 0 }
    for (const x of shown) st = running(st, x.t, x.n, x.tear, x.blob)
  }
  const put = (t: number, why: string, row: Row | null) => {
    holds.push(t)
    reasons.push(why)
    marked.add(t)
    if (row) aside.push(row)
  }
  for (let k = 0; k < outs.length; k++) {
    const o = outs[k]!, t = o.t
    if (o.edge) {
      const why = edge(o.edge, tau, pol.edgeDeep)
      if (why) flagged.set(t, why)
    }
    const n = nearest(t, count)
    last = [...last, n].slice(-3)
    if (last.length === 3 && last[0] === last[1] && last[1] !== last[2]) {
      const here = o.drag ?? [0, 0]
      drag[0] += here[0]
      drag[1] += here[1]
      if (holding && takenBack) {
        const why = _taken(here[0], here[1])
        taken = why ? { m: last[1]!, why } : null
        if (taken) {
          const tk = taken
          const gone = new Set(pending.filter((x) => x.n === tk.m && x.row !== null && !marked.has(x.t)).map((x) => x.t))
          for (const x of pending) if (gone.has(x.t)) put(x.t, tk.why, x.row)
          if (gone.size) unshow(gone)
        }
      }
    }
    if (holding && pending.length && pending.at(-1)!.n !== n) flush()
    if (t === Math.floor(t)) {
      if (holding) {
        const why = hold(t, null)
        if (why) {
          put(t, why, null)
          pending.push({ t, n, row: null })
          continue
        }
        pending.push({ t, n, row: null })
      }
      continue
    }
    const c = o.counts as Counts
    const state = running(st, t, n, c['torn blob'], c['carried blob'])
    const row: Row = {
      't': t, 'made up': c['made up'], 'moved': c.moved, 'repetition': c.repetition, 'blob': c.blob, 'ghost': c.ghost,
      'ghost blob': c['ghost blob'], 'stuck': c.stuck, 'stuck blob': c['stuck blob'], 'torn blob': c['torn blob'],
      'torn twice': state.twice, 'carried blob': c['carried blob'], 'carried lasting': state.lasting,
      'border blob': c['border blob'], 'held back': c['held back'], 'held back twice': c['held back twice'],
    }
    if (holding) {
      pending.push({ t, n, row })
      if (stop(row)) {
        st = state
        break
      }
      const why = hold(t, row) ?? (taken && (n === taken.m || n === taken.m + 1) ? taken.why : null)
      if (why) {
        put(t, why, row)
        continue
      }
    }
    st = state
    shown.push({ t, n, tear: c['torn blob'], blob: c['carried blob'] })
    if (!holding) {
      rows.push(row)
      if (stop(row)) break
    }
  }
  flush()
  const mean = (key: keyof Row) => pySum(rows.map((r) => r[key] as number)) / Math.max(rows.length, 1)
  const most = (key: keyof Row) => rows.reduce((a, r) => Math.max(a, r[key] as number), 0)
  const scores: Record<string, number> = {
    'made up': mean('made up'), 'moved': mean('moved'), 'dragged': drag[0] / Math.max(drag[1], 1), 'judged': drag[1],
    'blob': most('blob'), 'stuck blob': most('stuck blob'), 'torn blob': most('torn blob'), 'torn twice': st.twice,
    'carried blob': most('carried blob'), 'carried lasting': st.lasting, 'border blob': most('border blob'),
  }
  const order = holds.map((_, i) => i).sort((a, b) => holds[a]! - holds[b]!)
  const out: Made = {
    rows, aside, held: order.map((i) => holds[i]!), why: order.map((i) => reasons[i]!), drag, twice: st.twice,
    lasting: st.lasting, scores, flagged,
  }
  if (holding) {
    const every = [...rows, ...aside]
    out.asMoved = {
      madeUp: pySum(every.map((r) => r['made up'])) / Math.max(every.length, 1),
      moved: pySum(every.map((r) => r.moved)) / Math.max(every.length, 1), rows: every.length,
    }
  }
  return out
}

/** cli.problem(made, pol), shares None */
const problem = (made: Made, pol: P) => {
  const patch = _patch(made.scores, pol)
  if (patch) return patch
  if (pol.dragged === 'shot' && made.scores.judged! >= JUDGED && made.scores.dragged! > DRAGGED) return `${pyPercent(made.scores.dragged!, 1)} of the motions are taken back by the next frame, over ${pyPercent(DRAGGED, 0)}`
  const whole = made.asMoved ? made.asMoved.madeUp : made.scores['made up']!
  return whole > WHOLE ? `made up ${pyPercent(whole, 2)} of the frame, over ${pyPercent(WHOLE, 1)}` : null
}

/** cli._fallback(made['held'], drawn, pol) with the lead's count (see the head of this file): the held outputs between
 * source frames, over `heldShare` of the outputs between source frames. */
const _fallback = (held: readonly number[], outs: readonly Input[], pol: P) => {
  const between = outs.filter((o) => o.t !== Math.floor(o.t)).length
  if (!between) return null
  const marked = new Set(held.filter((t) => t !== Math.floor(t))).size
  return marked > pol.heldShare * between ? `${marked} of its ${between} outputs between source frames held, over ${pyPercent(pol.heldShare, 0)}` : null
}

/** cli._attempt for one moved piece (check True): problem, edged, the fallback, then nothing to gain. */
export const attemptOf = (count: number, outs: readonly Input[], pol: P, local: boolean, tau: number) => {
  const made = madeUp(count, outs, pol, local, true, tau)
  const edged = pol.edge === 'shot' ? made.flagged.values().next().value ?? null : null
  let wrong = problem(made, pol) ?? edged ?? _fallback(made.held, outs, pol)
  if (!wrong) {
    const m0 = 0.0 + made.scores.moved! * made.rows.length, m1 = made.asMoved ? made.asMoved.rows : made.rows.length
    if (m1 && m0 / m1 < IDENTITY) wrong = `it changes ${pyPercent(m0 / m1, 2)} of the picture, under ${pyPercent(IDENTITY, 1)}: nothing to gain`
  }
  return { made, wrong }
}

/** cli.choose for a moved order (mode 'auto'): the verdict, choose's lines after the order's reason, the held instants
 * with their words, and the made of the attempt kept. */
export const chooseOf = (count: number, outs: readonly Input[], pol: P, tau = 0) => {
  let a = attemptOf(count, outs, pol, false, tau), second = false
  if (a.wrong === null && pol.dragged === 'skip' && !pol.dragEverywhere && a.made.scores.judged! >= JUDGED && a.made.scores.dragged! > DRAGGED) {
    a = attemptOf(count, outs, pol, true, tau)
    second = true
  }
  const lines = a.wrong === null ? [] : [`moved ruled out: ${a.wrong}`, ...(a.made.lasting > CARRIED ? ['layers are switched off: the held drawing is not tried under layers'] : [])]
  return { verdict: a.wrong === null ? 'moved' as const : 'repeat' as const, lines, held: a.made.held.map((t, i) => [t, a.made.why[i]!] as const), made: a.made, second }
}
// ---- random shots
export const rng = (seed: number) => () => {
  seed |= 0
  seed = (seed + 0x6D2B79F5) | 0
  let t = Math.imul(seed ^ (seed >>> 15), 1 | seed)
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296
}
const ACTS: Act[] = ['keep', 'skip', 'shot']
export const randomShot = (r: () => number) => {
  const count = 4 + Math.floor(r() * 24), first = Math.floor(r() * 5)
  const ts: number[] = []
  for (let k = 0; ; k++) {
    const t = k * 0.4 - first
    if (t < -0.5) continue
    if (t >= count - 0.5) break
    ts.push(t)
  }
  const ns = ts.map((t) => nearest(t, count))
  const closing = new Set(callsOf(ns))
  const pick = (p: number, lo: number, hi: number) => (r() < p ? lo + Math.floor(r() * (hi - lo + 1)) : 0)
  const outs: Input[] = ts.map((t, k) => {
    const whole = t === Math.floor(t)
    const counts: Counts = {
      'made up': r() < 0.1 ? r() * 0.05 : r() * 0.004, 'moved': r() < 0.15 ? r() * 0.01 : 0.002 + r() * 0.3, 'repetition': 0,
      'blob': pick(0.05, 90, 130), 'ghost': 0, 'ghost blob': 0, 'stuck': 0, 'stuck blob': pick(0.05, 90, 130),
      'torn blob': pick(0.25, 5, 80), 'carried blob': pick(0.25, 30, 70), 'border blob': pick(0.08, 10, 22),
      'held back': 0, 'held back twice': 0,
    }
    const judged = Math.floor(r() * 40)
    const drag: [number, number] | undefined = closing.has(k) ? [Math.floor(r() * r() * judged * 0.4), judged] : undefined
    const edge = r() < 0.06 ? { bare: [10 + Math.floor(r() * 15), 30, 1 + Math.floor(r() * 12)] as [number, number, number], pieces: [] } : undefined
    return { t, ...(drag && { drag }), ...(!whole && { counts }), ...(edge && { edge }) }
  })
  return { count, outs }
}
export const randomPolicy = (r: () => number): Policy => ({
  edge: ACTS[Math.floor(r() * 3)]!, blob: ACTS[Math.floor(r() * 3)]!, stuck: ACTS[Math.floor(r() * 3)]!,
  torn: ACTS[Math.floor(r() * 3)]!, carried: ACTS[Math.floor(r() * 3)]!, dragged: ACTS[Math.floor(r() * 3)]!,
  edgeDeep: 1 + Math.floor(r() * 12), heldShare: Infinity, dragEverywhere: r() < 0.3,
})

