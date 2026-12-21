/** The chains (analysis1 spec 2.3, slice 3): tracks._chains of the reference at 2d1ec49 (its _follow, _fit, _speeds,
 * _agree, _join, _merge, _owned, _rigid), every decision on the host in doubles, over what the card measures (`Ops`:
 * src/link/card.ts on the card, a replay of the reference's own answers in the node tests). The contract, function by
 * function, with every tie and number width: out/agents/link1/browser.md. Functions and plain data. */

import type { Matrix } from '../seeds/host.ts'

import { f32, power } from '../host.ts'
import { IDENTITY_MATRIX, shift } from '../seeds/host.ts'

/** The reference's constants of the chains, by name (tracks.py and the defaults of its functions). */
export const REF = {
  CELL: 4,
  SEED: 0.004,
  CHAIN: 3,
  SUPPORT: 0.001,
  GAP: 4, // _follow's gap: redraws in a row
  STILL: 8, // _follow's still: pairs without a move
  AGREE_GAP: 10, // _agree's gap
  RATIO: 0.8, // _rigid's ratio
  KEEP: 0.9, // the region of a picked pair: max(region * 0.9, decisive)
  SLIVER: 0.1, // the region's least: max(1, 0.1 * the seed's decisive sum)
  POINTS: 518400,
}

export type State = 'hold' | 'move' | 'redraw'
export const HOLD: State = 'hold', MOVE: State = 'move', REDRAW: State = 'redraw'

/** A track followed from one seed: per pair its state, the candidate of each move, the region of the pair's first
 * frame (an `R` of the ops: a card buffer, or the host's array). Maps keep the reference's insertion order. */
export type Chain<R> = { states: Map<number, State>, picks: Map<number, number>, regions: Map<number, R> }

/** One linked pair as the chains read it: its candidates' matrices (0 the identity) and supports (float32 shares). */
export type LinkPair = { matrices: Matrix[], supports: number[] }

/** A reading asked of the card on pair q: the region of frame q (`seen`), the motion `base` (the identity when null)
 * against each of `ms`. Its answer per motion: _vote's four numbers. */
export type Ask<R> = { seen: R, base: Matrix | null, ms: Matrix[] }
export type Question<R> = { q: number, region: R, asks: Ask<R>[] }
export type Answer = { sum: number, answers: number[][][] }

/** What the card does for the chains. Regions are handles the card keeps; `ask` is the one read-back of a pair: the
 * f32 sum of `region` and every ask's numbers. */
export type Ops<R> = {
  /** pair q's candidate k's decisive cells as a region, and their sum */
  decisive: (q: number, k: number) => R
  decisiveSum: (q: number, k: number) => number
  /** tracks._carry(region, m, enter): `enter` (0 by default) where the place is not inside */
  carry: (region: R, m: Matrix, enter?: number) => R
  /** max(region * f32(0.9), decisive(q, k)) */
  keep: (region: R, q: number, k: number) => R
  ask: (q: number, region: R, asks: Ask<R>[]) => Promise<Answer>
  /** On a fast card, answer the current question and the possible next ones in the same read. Regions made
   * inside predict are temporary. Only the numerical answers survive the read. */
  ahead?: { room: () => number, ask: (now: Question<R>, predict: () => Question<R>[]) => Promise<Answer[]> }
  /** _owned's counts in order, with the card choosing its batch size. */
  owned: (asks: { q: number, own: Matrix, others: Matrix[], hold: boolean }[]) => Promise<[number, number][]>
  /** Keep only these regions after a follow. The implementation owns their storage until transfer or disposal. */
  settle: (kept: R[]) => Promise<void>
}

/** A step of a follow as the reference took it: what the tests compare (the tool's `steps`). */
export type Step = {
  q: number, step: 1 | -1, expected: number[], ones: boolean, tol: number, wide: number, off: Map<number, number>,
  cands: number[], m: Matrix, vote: number[], speeds?: number[], back?: number[], explains?: number[], state: State | 'snap back',
}
export type Followed<R> = { chain: Chain<R>, steps: Step[], ends: { forward: string, backward: string } }

const H = 1080, W = 1920
const SIZE: [number, number] = [H, W]
const CORNERS = [[0, 0], [W - 1, 0], [0, H - 1], [W - 1, H - 1]] as const
const maxAbs = (v: number[]) => v.reduce((a, x) => Math.max(a, Math.abs(x)), 0)
const dot = (a: number[], b: number[]) => a.reduce((s, x, i) => s + x * b[i]!, 0)
const sub = (a: number[], b: number[]) => a.map((x, i) => x - b[i]!)

/** A singular or non-finite motion cannot locate a drawing in this shot. */
export const INVALID_MATRIX = new Error('Invalid matrix entry.')

/** Gaussian elimination with partial pivoting in doubles. Reject a singular system before division. */
export const solve = (a: number[][], b: number[]): number[] => {
  const n = b.length
  const m = a.map((row, i) => [...row, b[i]!])
  for (let c = 0; c < n; c++) {
    let p = c
    for (let r = c + 1; r < n; r++) if (Math.abs(m[r]![c]!) > Math.abs(m[p]![c]!)) p = r
    if (m[p]![c] === 0 || !Number.isFinite(m[p]![c])) throw INVALID_MATRIX
    ;[m[c], m[p]] = [m[p]!, m[c]!]
    for (let r = c + 1; r < n; r++) {
      const f = m[r]![c]! / m[c]![c]!
      for (let k = c; k <= n; k++) m[r]![k] = m[r]![k]! - f * m[c]![k]!
    }
  }
  const x = Array.from({ length: n }, () => 0)
  for (let r = n - 1; r >= 0; r--) {
    let s = m[r]![n]!
    for (let k = r + 1; k < n; k++) s -= m[r]![k]! * x[k]!
    x[r] = s / m[r]![r]!
  }
  return x
}

/** tracks._motion: the homography taking the screen corners to corners + `s` (`_from_corners`, its m22 1). */
export const motionOf = (s: number[]): Matrix => {
  const rows: number[][] = [], rhs: number[] = []
  CORNERS.forEach(([u, v], i) => {
    const x = u + s[2 * i]!, y = v + s[2 * i + 1]!
    rows.push([u, v, 1, 0, 0, 0, -x * u, -x * v], [0, 0, 0, u, v, 1, -y * u, -y * v])
    rhs.push(x, y)
  })
  return [...solve(rows, rhs), 1]
}

/** A 3 x 3 inverse by Gauss-Jordan with partial pivoting in doubles. Reject a zero or non-finite pivot. */
export const inverse = (m: Matrix): Matrix => {
  const a = [0, 1, 2].map((r) => [m[3 * r]!, m[3 * r + 1]!, m[3 * r + 2]!, ...[0, 1, 2].map((c) => (c === r ? 1 : 0))])
  for (let c = 0; c < 3; c++) {
    let p = c
    for (let r = c + 1; r < 3; r++) if (Math.abs(a[r]![c]!) > Math.abs(a[p]![c]!)) p = r
    ;[a[c], a[p]] = [a[p]!, a[c]!]
    const d = a[c]![c]!
    if (d === 0 || !Number.isFinite(d)) throw INVALID_MATRIX
    for (let k = 0; k < 6; k++) a[c]![k] = a[c]![k]! / d
    for (let r = 0; r < 3; r++) {
      if (r === c) continue
      const f = a[r]![c]!
      for (let k = 0; k < 6; k++) a[r]![k] = a[r]![k]! - f * a[c]![k]!
    }
  }
  return a.flatMap((row) => row.slice(3))
}

export const mul = (a: Matrix, b: Matrix): Matrix =>
  [0, 1, 2].flatMap((r) => [0, 1, 2].map((c) => a[3 * r]! * b[c]! + a[3 * r + 1]! * b[3 + c]! + a[3 * r + 2]! * b[6 + c]!))

/** tracks._finer(m, f): S m S^-1 with S = [[f, 0, (f - 1) / 2], [0, f, (f - 1) / 2], [0, 0, 1]]. */
export const finer = (m: Matrix, f: number): Matrix => {
  const t = (f - 1) / 2
  const s: Matrix = [f, 0, t, 0, f, t, 0, 0, 1]
  return mul(mul(s, m), inverse(s))
}

/** numpy.polyfit(x, y, deg) for columns y (each a vector of 8): the Vandermonde columns scaled to unit norm, least
 * squares by Householder QR in doubles (numpy: LAPACK gelsd), then unscaled; coefficients from the highest power down. */
export const polyfit = (x: number[], ys: number[][], deg: number): number[][] => {
  const order = deg + 1
  // (pin1) the powers by ordered products: deg is 1 or 2 where fit calls it, so each is xi, or xi xi correctly rounded
  const a = x.map((xi) => Array.from({ length: order }, (_, j) => power(xi, deg - j)))
  const scale = Array.from({ length: order }, (_, j) => Math.sqrt(a.reduce((s, row) => s + row[j]! * row[j]!, 0)))
  for (const row of a) for (let j = 0; j < order; j++) row[j] = row[j]! / scale[j]!
  const n = x.length, cols = ys[0]!.length
  const r = a.map((row) => [...row])
  const qt = ys.map((y) => [...y])
  for (let k = 0; k < order; k++) {
    let norm = 0
    for (let i = k; i < n; i++) norm += r[i]![k]! * r[i]![k]!
    norm = Math.sqrt(norm)
    if (norm === 0) continue
    const alpha = r[k]![k]! > 0 ? -norm : norm
    const v = Array.from({ length: n }, (_, i) => (i < k ? 0 : r[i]![k]!))
    v[k] = v[k]! - alpha
    const vv = v.reduce((s, t) => s + t * t, 0)
    if (vv === 0) continue
    for (let j = k; j < order; j++) {
      let s = 0
      for (let i = k; i < n; i++) s += v[i]! * r[i]![j]!
      for (let i = k; i < n; i++) r[i]![j] = r[i]![j]! - (2 * s / vv) * v[i]!
    }
    for (let c = 0; c < cols; c++) {
      let s = 0
      for (let i = k; i < n; i++) s += v[i]! * qt[i]![c]!
      for (let i = k; i < n; i++) qt[i]![c] = qt[i]![c]! - (2 * s / vv) * v[i]!
    }
  }
  const coef = Array.from({ length: order }, () => Array.from({ length: cols }, () => 0))
  for (let c = 0; c < cols; c++) {
    for (let j = order - 1; j >= 0; j--) {
      let s = qt[j]![c]!
      for (let k = j + 1; k < order; k++) s -= r[j]![k]! * coef[k]![c]!
      coef[j]![c] = s / r[j]![j]!
    }
  }
  return coef.map((row, j) => row.map((v) => v / scale[j]!))
}

/** tracks._fit: the motion expected at pair q from the moves, and whether it moves on ones there. */
export const fit = (moves: Map<number, number[]>, q: number, states?: Map<number, State>, most = 2): { expected: number[], ones: boolean } => {
  const keys = [...moves.keys()].sort((a, b) => a - b)
  const before = keys.filter((p) => p < q).slice(-most)
  const after = keys.filter((p) => p > q).slice(0, most)
  const near = [...before, ...after]
  let ones = before.length > 0 && after.length > 0
  if (!ones && near.length > 1) {
    ones = true
    for (let p = near[0]!; p < near.at(-1)!; p++) if (!near.includes(p) && states?.get(p) !== REDRAW) { ones = false; break }
  }
  if (!ones) return { expected: moves.get(before.length ? before.at(-1)! : after[0]!)!, ones: false }
  const coef = polyfit(near, near.map((p) => moves.get(p)!), Math.min(before.length && after.length ? 2 : 1, near.length - 1))
  // sum(c * q ** k for k, c in enumerate(coef[::-1])): from 0, the constant first
  const low = [...coef].reverse()
  const out = Array.from({ length: 8 }, () => 0)
  // (pin1) q a pair's index and k <= 2: q^k by products is exact
  low.forEach((c, k) => { for (let i = 0; i < 8; i++) out[i] = out[i]! + c[i]! * power(q, k) })
  return { expected: out, ones }
}

const keyOf = (q: number, c: number) => `${q} ${c}`

const endOf = (q: number, n: number, misses: number, last: number) => {
  if (q < 0 || q >= n) return 'edge'
  if (misses >= REF.GAP) return 'redraws'
  if (Math.abs(q - last) > REF.STILL) return 'still'
  return ''
}

/** A speed change keeps at least a quarter of the travel along the prior step.
 * Test the remaining displacement at every corner against the sideways tolerance. */
export const followsDirection = (step: number[], prior: number[], tolerance: number) => {
  const along = dot(step, prior) / Math.max(dot(prior, prior), 1e-9)
  return along >= 0.25 && maxAbs(step.map((x, i) => x - along * prior[i]!)) < tolerance
}

const planOf = (pairs: LinkPair[], q: number, used: Set<string>, strict: boolean, moves: Map<number, number[]>, states: Map<number, State>) => {
  const { expected, ones } = fit(moves, q, states)
  // the move nearest q (no two at equal distance: each pass has moves on one side of q)
  let nk = -1
  for (const p of moves.keys()) if (nk < 0 || Math.abs(p - q) < Math.abs(nk - q)) nk = p
  const nearest = moves.get(nk)!
  const big = maxAbs(expected)
  const tol = 1 + 0.05 * big, wide = 2 + big
  const expectedMotion = motionOf(expected)
  const cs = pairs[q]!.matrices
  const off = new Map<number, number>()
  for (let c = 1; c < cs.length; c++) if (!used.has(keyOf(q, c))) off.set(c, maxAbs(sub(shift(cs[c]!), expected)))
  // the one nearest candidate (a stable sort: of equal distances the lowest c)
  let first = -1
  for (const [c, v] of off) if (first < 0 || v < off.get(first)!) first = c
  const close = first >= 0 && off.get(first)! < (ones || strict ? tol : wide)
  // _speeds, made speculatively beside the votes it decides between (strict only, the nearest not close)
  const speedsAsk = first >= 0 && !close && strict && followsDirection(shift(cs[first]!), nearest, tol)
  const back: number[] = []
  for (let c = 1; c < cs.length; c++) if (dot(shift(cs[c]!), expected) < -0.5 * dot(expected, expected)) back.push(c)
  const ms = [close || speedsAsk ? cs[first]! : expectedMotion, ...(speedsAsk ? [expectedMotion] : []), ...back.map((c) => cs[c]!)]
  return { q, expected, ones, tol, wide, off, cs, first, close, speedsAsk, expectedMotion, back, ms, slots: 1 + ms.length + Number(speedsAsk) }
}
type Plan = ReturnType<typeof planOf>
type Reading = { plan: Plan, answer: Answer, next?: Map<State, Reading> }

// An optional branch can collapse even when the move actually measured is sound.
// Leave the next pair to the ordinary read if this branch is ever selected.
const predicted = <T>(compute: () => T) => {
  try {
    return compute()
  } catch (error) {
    if (error !== INVALID_MATRIX) throw error
    return undefined
  }
}

const questionOf = <R>(ops: Ops<R>, step: 1 | -1, region: R, plan: Plan): Question<R> => {
  const seen = step === 1 ? region : ops.carry(region, inverse(plan.expectedMotion))
  const asks: Ask<R>[] = [{ seen, base: null, ms: plan.ms }]
  if (plan.speedsAsk) asks.push({ seen, base: plan.expectedMotion, ms: [plan.cs[plan.first]!] })
  return { q: plan.q, region, asks }
}

const advance = <R>(ops: Ops<R>, step: 1 | -1, region: R, q: number, motion: Matrix, pick?: number) => {
  if (step === -1) region = ops.carry(region, inverse(motion))
  if (pick !== undefined) region = ops.keep(region, q, pick)
  return { here: region, next: step === 1 ? ops.carry(region, motion) : region }
}

/** tracks._follow: the chain from candidate k0 of pair p0, forwards then backwards.
 * A retry at an existing end follows only its outward direction. */
export const follow = async <R>(ops: Ops<R>, pairs: LinkPair[], p0: number, k0: number, used: Set<string>, strict: boolean, outward?: 1 | -1): Promise<Followed<R>> => {
  const moves = new Map<number, number[]>([[p0, shift(pairs[p0]!.matrices[k0]!)]])
  const states = new Map<number, State>([[p0, MOVE]]), picks = new Map<number, number>([[p0, k0]])
  const regions = new Map<number, R>([[p0, ops.decisive(p0, k0)]])
  const least = Math.max(1.0, REF.SLIVER * ops.decisiveSum(p0, k0))
  const steps: Step[] = []
  const ends = { forward: '', backward: '' }
  for (const step of [1, -1] as const) {
    if (outward && outward !== step) continue
    let region = step === 1 ? ops.carry(ops.decisive(p0, k0), pairs[p0]!.matrices[k0]!) : ops.decisive(p0, k0)
    let q = p0 + step, misses = 0, last = p0
    let why = ''
    let pending: Reading | undefined
    const read = async (): Promise<Reading> => {
      const plan = planOf(pairs, q, used, strict, moves, states)
      const now = questionOf(ops, step, region, plan)
      const room = ops.ahead?.room() ?? 0
      const alone = async () => ({ plan, answer: await ops.ask(q, region, now.asks) })
      if (!ops.ahead || room < plan.slots + 2) return alone()

      // Spend the three optional questions on one path after two matching steps.
      // At a possible change, test the alternatives for just the next pair.
      const previous = states.get(q - step)
      const canMove = plan.close || plan.speedsAsk
      const repeats = previous === states.get(q - 2 * step) &&
        ((previous === MOVE && plan.close) || (previous === HOLD && !canMove))
      // Index zero is the current pair. Each prediction gets the same index for
      // its temporary region and for the answer that can use it.
      const branches: { parent: number, state: State, plan: Plan, motion: Matrix, pick?: number }[] = []
      let slots = plan.slots
      for (const state of [HOLD, REDRAW, MOVE] as const) {
        if (repeats && state !== previous) continue
        if (state === MOVE && !canMove) continue
        let here = plan, path = moves, history = states
        let parent = 0
        const limit = repeats ? 3 : 1
        for (let n = 0; n < limit; n++) {
          const at = here.q
          if (endOf(at + step, pairs.length, state === REDRAW ? misses + 1 : 0, state === MOVE ? at : last)) break
          const pick = state === MOVE ? here.first : undefined
          const motion = state === HOLD ? IDENTITY_MATRIX : state === MOVE ? here.cs[here.first]! : here.expectedMotion
          if (state === MOVE) path = new Map(path).set(at, shift(motion))
          history = new Map(history).set(at, state)
          const next = predicted(() => planOf(pairs, at + step, used, strict, path, history))
          if (!next || next.ms.some((m) => m.some((x) => !Number.isFinite(f32(x))))) break
          if (slots + next.slots > room) break
          slots += next.slots
          parent = branches.push({ parent, state, plan: next, motion, pick })
          if (state === MOVE ? !next.close : next.close || next.speedsAsk) break
          here = next
        }
      }
      if (!branches.length) return alone()
      const answers = await ops.ahead.ask(now, () => predicted(() => {
        const inputs = [region]
        return branches.map((b) => {
          const r = advance(ops, step, inputs[b.parent]!, b.plan.q - step, b.motion, b.pick)
          inputs.push(r.next)
          return questionOf(ops, step, r.next, b.plan)
        })
      }) ?? [])
      const rows: Reading[] = [{ plan, answer: answers[0]! }]
      for (let i = 1; i < answers.length; i++) {
        const b = branches[i - 1]!
        const row = { plan: b.plan, answer: answers[i]! }
        const parent = rows[b.parent]!
        parent.next ??= new Map()
        parent.next.set(b.state, row)
        rows.push(row)
      }
      return rows[0]!
    }
    for (;;) {
      why = endOf(q, pairs.length, misses, last)
      if (why) break
      const current: Reading = pending ?? await read()
      const { expected, ones, tol, wide, off, cs, first, close, speedsAsk, expectedMotion, back } = current.plan
      const { sum, answers } = current.answer
      if (!(sum > least)) { why = 'sliver'; break }
      let cands: number[] = []
      let speeds: number[] | undefined
      if (close) cands = [first]
      else if (speedsAsk) {
        speeds = answers[1]![0]!
        if (speeds[2]! < 1 / 3 && speeds[3]! >= 0.1) cands = [first]
      }
      const vote = cands.length || !speedsAsk ? answers[0]![0]! : answers[0]![1]!
      const m = cands.length ? cs[cands[0]!]! : expectedMotion
      const explains = answers[0]!.slice(speedsAsk ? 2 : 1).map((v) => v[1]!)
      const rec: Step = { q, step, expected, ones, tol, wide, off, cands, m, vote, ...(speeds && { speeds }), state: REDRAW }
      steps.push(rec)
      let motion: Matrix
      if (vote[2]! >= 0.5 && vote[0]! >= 0.75) {
        states.set(q, HOLD)
        motion = IDENTITY_MATRIX
        misses = 0
      } else if (cands.length && vote[1]! >= 0.5) {
        states.set(q, MOVE)
        picks.set(q, cands[0]!)
        motion = m
        misses = 0
        last = q
        moves.set(q, shift(motion))
      } else {
        rec.back = back
        if (back.length) {
          rec.explains = explains
          if (Math.max(...explains) >= Math.max(0.5, vote[1]!)) {
            rec.state = 'snap back'
            why = 'snap back'
            break
          }
        }
        states.set(q, REDRAW)
        motion = expectedMotion
        misses++
      }
      rec.state = states.get(q)!
      pending = current.next?.get(rec.state)
      const r = advance(ops, step, region, q, motion, picks.get(q))
      regions.set(q, r.here)
      region = r.next
      q += step
    }
    ends[step === 1 ? 'forward' : 'backward'] = why
  }
  // the states after the last move (and before the first) go, unless they are redraws that reach the shot's end
  for (const [down, edge] of [[true, pairs.length - 1], [false, 0]] as const) {
    const order = [...states.keys()].sort((a, b) => (down ? b - a : a - b))
    const cut = order.slice(0, order.findIndex((q) => states.get(q) === MOVE))
    if (cut.length && (cut[0] !== edge || cut.some((q) => states.get(q) !== REDRAW))) for (const q of cut) states.delete(q)
  }
  const sorted = new Map([...states.entries()].sort((a, b) => a[0] - b[0]))
  return { chain: { states: sorted, picks, regions }, steps, ends }
}

/** tracks._agree: whether two chains follow one track. */
export const agree = <R>(a: Chain<R>, b: Chain<R>, pairs: LinkPair[], gap = REF.AGREE_GAP) => {
  const shifts = (c: Chain<R>) => new Map([...c.picks].map(([q, k]) => [q, shift(pairs[q]!.matrices[k]!)]))
  const ma = shifts(a), mb = shifts(b)
  const both = [...ma.keys()].filter((q) => mb.has(q))
  if (both.length) {
    const ok = both.map((q) => maxAbs(sub(ma.get(q)!, mb.get(q)!)) < 1 + 0.05 * maxAbs(ma.get(q)!))
    return ok.filter(Boolean).length / ok.length >= 0.8
  }
  const lo = (m: Map<number, number[]>) => Math.min(...m.keys())
  const [first, later] = lo(ma) < lo(mb) ? [ma, mb] : [mb, ma]
  if (lo(later) - Math.max(...first.keys()) > gap) return false
  const q = lo(later)
  const { expected, ones } = fit(first, q)
  return maxAbs(sub(later.get(q)!, expected)) < 2 + (ones || later.has(q + 1) ? 0.1 : 1.0) * maxAbs(expected)
}

/** tracks._join: two chains as one, a's states first; the pairs between them redraws. */
export const join = <R>(a: Chain<R>, b: Chain<R>): Chain<R> => {
  const all = [...a.states.keys(), ...b.states.keys()]
  const states = new Map<number, State>()
  for (let q = Math.min(...all); q <= Math.max(...all); q++) states.set(q, REDRAW)
  for (const [q, s] of b.states) states.set(q, s)
  for (const [q, s] of a.states) states.set(q, s)
  const picks = new Map<number, number>()
  for (const [q, s] of states) if (s === MOVE) picks.set(q, (a.picks.has(q) ? a.picks : b.picks).get(q)!)
  const regions = new Map(b.regions)
  for (const [q, r] of a.regions) regions.set(q, r)
  return { states, picks, regions }
}

/** tracks._merge: chains that follow one track joined, the stronger first. */
export const merge = <R>(chains: Chain<R>[], pairs: LinkPair[], log?: { i: number, j: number, agree: boolean }[]) => {
  const out = [...chains]
  for (let i = out.length - 1; i >= 0; i--) {
    for (let j = out.length - 1; j > i; j--) {
      const ok = agree(out[i]!, out[j]!, pairs)
      log?.push({ i, j, agree: ok })
      if (ok) out[i] = join(out[i]!, out.splice(j, 1)[0]!)
    }
  }
  return out
}

/** The seeds of the chains: every candidate but the identity with support at least SEED, as (support, p, k) sorted
 * descending (Python's reverse sort of the tuples: of equal supports the later pair first, then the later candidate). */
export const seedsOf = (pairs: LinkPair[]) => {
  const out: [number, number, number][] = []
  pairs.forEach((p, q) => p.supports.forEach((s, k) => { if (k && s >= REF.SEED) out.push([s, q, k]) }))
  return out.sort((x, y) => y[0] - x[0] || y[1] - x[1] || y[2] - x[2])
}

export type Chained<R> = { kept: Chain<R>[], merged: Chain<R>[], follows: (Followed<R> & { p0: number, k0: number, kept: boolean })[], agrees: { i: number, j: number, agree: boolean }[] }

/** tracks._chains: strongest seeds first. A chain needs CHAIN moves and more moves than redraws.
 * With a support margin a nearly tied seed at a broken end can extend its own chain once. */
export const chains = async <R>(ops: Ops<R>, pairs: LinkPair[], strict: boolean, moves = REF.CHAIN, margin = 0): Promise<Chained<R>> => {
  const used = new Set<string>()
  const kept: Chain<R>[] = []
  const ends = new Map<string, { index: number, step: 1 | -1 }>()
  const follows: Chained<R>['follows'] = []
  for (const [support, p, k] of seedsOf(pairs)) {
    const key = keyOf(p, k)
    const end = ends.get(key)
    if (used.has(key) && !end) continue
    const f = await follow(ops, pairs, p, k, used, strict, end?.step)
    used.add(key)
    const redraws = [...f.chain.states.values()].filter((s) => s === REDRAW).length
    const ok = f.chain.picks.size >= moves && f.chain.picks.size > redraws
    if (ok) {
      for (const [q, c] of f.chain.picks) used.add(keyOf(q, c))
      if (end) kept[end.index] = join(kept[end.index]!, f.chain)
      else {
        // Small changes in support can give the first pick to a seed whose trend loses the
        // track. Only retry a run of redraws. A sliver, stop or reversal still ends the chain.
        if (margin > 0) {
          const steps = [...f.chain.states.keys()]
          for (const step of [-1, 1] as const) {
            if ((step < 0 ? f.ends.backward : f.ends.forward) !== 'redraws') continue
            const q = step < 0 ? Math.min(...steps) : Math.max(...steps)
            const c = f.chain.picks.get(q)
            if (q === p || !pairs[q + step] || c === undefined) continue
            if (support - pairs[q]!.supports[c]! <= margin) ends.set(keyOf(q, c), { index: kept.length, step })
          }
        }
        kept.push(f.chain)
      }
    }
    await ops.settle(ok ? [...f.chain.regions.values()] : [])
    follows.push({ ...f, p0: p, k0: k, kept: ok })
  }
  const agrees: Chained<R>['agrees'] = []
  return { kept, merged: merge(kept, pairs, agrees), follows, agrees }
}

/** Exact sum of doubles (Python's math.fsum, Shewchuk's partials). */
export const fsum = (xs: number[]) => {
  const partials: number[] = []
  for (let x of xs) {
    let i = 0
    for (let y of partials) {
      if (Math.abs(x) < Math.abs(y)) [x, y] = [y, x]
      const hi = x + y
      const lo = y - (hi - x)
      if (lo) partials[i++] = lo
      x = hi
    }
    partials.length = i
    partials.push(x)
  }
  let n = partials.length, hi = 0
  if (n) {
    hi = partials[--n]!
    while (n > 0) {
      const x = hi, y = partials[--n]!
      hi = x + y
      const lo = y - (hi - x)
      if (lo) {
        if (n > 0 && ((lo < 0 && partials[n - 1]! < 0) || (lo > 0 && partials[n - 1]! > 0))) {
          const y2 = lo * 2, x2 = hi + y2
          if (y2 === x2 - hi) hi = x2
        }
        break
      }
    }
  }
  return hi
}

/** tracks._support: the supports of a chain's picks summed exactly, over the number of pairs. */
export const supportOf = (pairs: LinkPair[], picks: Map<number, number>) => fsum([...picks].map(([q, k]) => pairs[q]!.supports[k]!)) / pairs.length

/** A support as torch's mean of a bool mask over the 518,400 points makes it: the count times f32(1 / 518400). */
export const shareOf = (count: number) => f32(count * f32(1 / REF.POINTS))

/** numpy's median (the mean of the two middle values of an even count; NaN of none). */
const medianOf = (xs: number[]) => {
  if (!xs.length) return NaN
  const s = [...xs].sort((a, b) => a - b), h = s.length >> 1
  return s.length % 2 ? s[h]! : (s[h - 1]! + s[h]!) / 2
}

/** What estimate asks of a merged chain before it solves it: its support and, when that reaches SUPPORT, _rigid:
 * the median of _owned over its steps at least RATIO times the median over its holds (rigid when it never holds).
 * `others[q]`: the picks at q of the other chains, in their order. All chains share one run of timed batches. */
export const rigidOf = async <R>(ops: Ops<R>, pairs: LinkPair[], merged: Chain<R>[]) => {
  const asks = merged.flatMap((chain) => {
    const others = (q: number) => merged.filter((c) => c !== chain && c.picks.has(q)).map((c) => pairs[q]!.matrices[c.picks.get(q)!]!)
    const moves = new Map([...chain.picks].map(([q, k]) => [q, shift(pairs[q]!.matrices[k]!)]))
    return [...chain.states].map(([q, state]) => {
      const own = state === MOVE ? pairs[q]!.matrices[chain.picks.get(q)!]! : motionOf(fit(moves, q).expected)
      return { q, own, others: others(q), hold: state === HOLD }
    })
  })
  const counts = asks.length ? await ops.owned(asks) : []
  let next = 0
  return merged.map((chain) => {
    const owned = [...chain.states.keys()].map((q) => {
      const pair = counts[next++]!
      return { q, value: f32(pair[0] / Math.max(pair[1], 1)), counts: pair }
    })
    const held = owned.filter((o) => chain.states.get(o.q) === HOLD).map((o) => o.value)
    const steps = owned.filter((o) => chain.states.get(o.q) !== HOLD).map((o) => o.value)
    return { support: supportOf(pairs, chain.picks), rigid: !held.length || medianOf(steps) >= REF.RATIO * medianOf(held), owned }
  })
}

export { SIZE }
