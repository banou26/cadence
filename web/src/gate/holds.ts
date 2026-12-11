/** What the host gives the gate's holds proof and `carried` (slice 6, step 6; evaluate._holds ev:397-408, evaluate.carried
 * ev:411-433, made_up ev:591-597): which outputs read a proof (`carriedAt`: the reference makes `_holds` of frame n only
 * where some pixel an output of n shows is moved CARRY px or more), the lead's CARRY integers of an output, the records
 * the evidence's entries read for a frame's proof, and which proofs a batch runs before which output (`holdsBefore`,
 * `holdsAhead`). Pure: no card. */

import type { Matrix } from '../record/track.ts'
import type { Plan } from '../render/host.ts'
import type { Shot } from './follows.ts'

import { H, W } from '../host.ts'
import { isTranslation, normalized, readingOf } from '../record/track.ts'
import { rectOf, separable } from '../render/host.ts'
import { recordOf } from './evidence.ts'
import { farAt, farOf, stepOf } from './follows.ts'
import { CH, CW, GRID } from './order.ts'

/** evaluate.CARRY */
export const CARRY = 3
/** How far under CARRY ** 2 the corners of a move that is not separable must stay for the host to say no pixel is
 * carried: the reference's doubles are within 1e-12 of the true square, so this is wide; a shot nearer the bound gets a
 * proof it may not read, which changes nothing. */
const MARGIN = 1e-3

/** The lead's reading of frame n at the output (ev:424): M(n) inv(sample(lead, t)), the matrix the plan's lead move is. */
export const leadReading = (shot: Shot, plan: Plan): Matrix => readingOf(shot.tracks[plan.leadTrack]!, plan.n, plan.samples[plan.leadTrack]!)

/** The corners of the region of the frame an affine `a` shows (render.shows: its positions within the outer pixel centres,
 * widened by twice its 1e-6, and by `wider`): the frame's rectangle clipped by the four half-planes (Sutherland and
 * Hodgman), convex. */
const shownRegion = (a: Matrix, [h, w]: [number, number], wider = 0) => {
  const e = 2e-6 + wider
  let poly: [number, number][] = [[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]]
  const at = (r: number, [x, y]: [number, number]) => (a[3 * r]! * x + a[3 * r + 1]! * y + a[3 * r + 2]!) / a[8]!
  for (const [r, bound, sign] of [[0, -e, 1], [0, w - 1 + e, -1], [1, -e, 1], [1, h - 1 + e, -1]] as const) {
    const f = (p: [number, number]) => sign * (at(r, p) - bound)
    const out: [number, number][] = []
    poly.forEach((p, i) => {
      const q = poly[(i + 1) % poly.length]!
      const fp = f(p), fq = f(q)
      if (fp >= 0) out.push(p)
      if ((fp >= 0) !== (fq >= 0)) {
        const s = fp / (fp - fq)
        out.push([p[0] + s * (q[0] - p[0]), p[1] + s * (q[1] - p[1])])
      }
    })
    poly = out
    if (!poly.length) break
  }
  return poly
}

/** The homography terms a lead's reading may carry and still be judged by its affine part: the reference's similarity
 * readings carry 1e-21 to 1e-11 there, from its own doubles. */
const NEAR_AFFINE = 1e-6

/** evaluate.carried's `out.any()` (ev:426-427): whether some pixel the lead shows (render.shows) lies CARRY px or more
 * from where it reads. Exact for a separable `a` (`farOf`'s integers over the rectangle it shows); for an affine one,
 * no when every corner of the region it shows lies under CARRY ** 2 by MARGIN (the square of an affine displacement is
 * convex, so no pixel of that convex region lies farther than its farthest corner), else yes. A homography whose terms
 * move a position by q = (|a6| (w - 1) + |a7| (h - 1)) / |a8| under NEAR_AFFINE of itself is judged by its affine
 * part: a shown pixel's position lies within 2 (w + h) q / (1 - q) of the affine one, so the region is widened and the
 * bound lowered by that; else yes. Never no where the reference says yes. */
export const carries = (a: Matrix, [h, w]: [number, number] = [H, W]) => {
  if (separable(a)) {
    const [x0, x1, y0, y1] = rectOf(a, [h, w])
    if (x0 === x1 || y0 === y1) return false
    const { cols, rows } = farOf(a, [h, w], CARRY * CARRY)
    let most = 0, least = Infinity
    for (let x = x0; x < x1; x++) most = Math.max(most, cols[x]!)
    for (let y = y0; y < y1; y++) least = Math.min(least, rows[y]!)
    return most >= least
  }
  const q = (Math.abs(a[6]!) * (w - 1) + Math.abs(a[7]!) * (h - 1)) / Math.abs(a[8]!)
  if (!(q < NEAR_AFFINE)) return true
  const off = 2 * (w + h) * q / (1 - q)
  const affine: Matrix = [a[0]!, a[1]!, a[2]!, a[3]!, a[4]!, a[5]!, 0, 0, a[8]!]
  return shownRegion(affine, [h, w], off).some(([x, y]) => farAt(affine, x, y, (CARRY - off) ** 2 - MARGIN))
}

/** Whether the reference reads frame n's proof for this output (ev:592-593): an instant strictly between source frames
 * and strictly inside the shot (`0 < t < count - 1`: not past either end, where the frame is on both sides of t), whose
 * lead carries some pixel CARRY px or more (`carries`). Elsewhere `carried` is all false, proof or none. */
export const carriedAt = (shot: Shot, plan: Plan) =>
  plan.t !== Math.floor(plan.t) && plan.t > 0 && plan.t < shot.count - 1 && carries(leadReading(shot, plan))

/** The lead's CARRY integers of an output (as `farOf` gives them: W columns, then H rows), or undefined when its reading
 * is not separable (the card then decides per pixel in float32, class 2). */
export const carryWords = (a: Matrix) => {
  if (!separable(a)) return undefined
  const { cols, rows } = farOf(a, [H, W], CARRY * CARRY)
  const out = new Uint32Array(W + H)
  out.set(cols, 0)
  out.set(rows, W)
  return out
}

/** The neighbours of frame n the proof reads (ev:404-405): 0 for n - 1, 1 for n + 1, those inside the shot. */
export const sidesOf = (n: number, count: number) => [n - 1, n + 1].flatMap((m, s) => (m >= 0 && m < count ? [s] : []))

// ---- the evidence's records of a frame's proof (src/wgsl/evidence.wgsl `plan`), in f32 words

/** A record and its positions' block (evidence.ts `recordOf`: 32 words, then 4 W + 4 H where separable). */
const RECORD = 32
const BLOCK = 4 * W + 4 * H
/** The identity's record (the front of `layers.evidence` with no front track: what holds still) and its block first. */
export const IDENTITY_AT = 0
const FIRST_JOB = RECORD + BLOCK
/** One job's words with `others` moving tracks besides the lead: per side the lead's step and each other's, each with
 * room for its block. */
export const jobWords = (others: number) => 2 * (1 + others) * (RECORD + BLOCK)
export const jobAt = (job: number, others: number) => FIRST_JOB + job * jobWords(others)
/** The record of side s's r-th step (0 the lead's, then the others' in track order). */
export const recordAt = (job: number, others: number, s: number, r: number) => jobAt(job, others) + (s * (1 + others) + r) * RECORD
/** The plan buffer's words for `jobs` jobs. */
export const planWords = (jobs: number, others: number) => jobAt(jobs, others)

/** A record at `at` of the words `f` (and `u`, their view), its block at `blockAt` of them, which is `offset` + blockAt
 * in the buffer they are written to: the record names its block by that. */
const put = (f: Float32Array, u: Uint32Array, at: number, blockAt: number, offset: number, m: Matrix) => {
  const r = recordOf(m)
  f.set(r.words, at)
  if (r.block) {
    u[at + 29] = offset + blockAt
    f.set(r.block, blockAt)
  }
}

/** The identity's record and block, at IDENTITY_AT. */
export const identityRecord = () => {
  const f = new Float32Array(FIRST_JOB)
  put(f, new Uint32Array(f.buffer), 0, RECORD, IDENTITY_AT, [1, 0, 0, 0, 1, 0, 0, 0, 1])
  return f
}

/** Frame n's records for job `job`: for each neighbour m (n - 1, n + 1, those in the shot) the step M(m) M(n)^-1 of the
 * lead and then of each other moving track (`_step(k, m, n)`, ev:407; layers._step of the back, ev:403), to be written
 * at jobAt(job, others). */
export const jobRecords = (shot: Shot, lead: number, others: number[], n: number, job: number) => {
  const O = others.length
  const words = new Float32Array(jobWords(O))
  const u = new Uint32Array(words.buffer)
  const at = jobAt(job, O)
  ;[n - 1, n + 1].forEach((m, s) => {
    if (m < 0 || m >= shot.count) return
    ;[lead, ...others].forEach((k, r) => {
      const o = recordAt(job, O, s, r) - at
      const blockAt = 2 * (1 + O) * RECORD + (s * (1 + O) + r) * BLOCK
      put(words, u, o, blockAt, at, stepOf(shot.tracks[k]!, n, m))
    })
  })
  return words
}

/** Whether the lead's step from frame n to each present neighbour is a translation (geometry.warp then runs rows, then
 * columns; else per pixel in one pass), by side. */
export const plainSides = (shot: Shot, lead: number, n: number) =>
  [n - 1, n + 1].map((m) => m >= 0 && m < shot.count && isTranslation(normalized(stepOf(shot.tracks[lead]!, n, m))))

/** The cells of one side as cellMedians leaves them (3 x 27 x 48 pairs of median and count, from `at`) checked against the
 * pixels holdsLight counted for the lighting (`ok`): every channel of a cell counts the same pixels, and the cells
 * together count them all. A cell pass that did not run on some cells reads 0 there (the cells are cleared first), so
 * the sum falls short; the error says what was found. */
export const cellsCheck = (cells: Float32Array, at: number, ok: number) => {
  const n = CW * CH
  let sum = 0
  for (let k = 0; k < n; k++) {
    const c = cells[at + 2 * k + 1]!
    for (let ch = 1; ch < 3; ch++) if (cells[at + 2 * (ch * n + k) + 1] !== c) return `cell ${k} counts ${c} and ${cells[at + 2 * (ch * n + k) + 1]} in channel ${ch}`
    sum += c
  }
  return sum === ok ? undefined : `the cells count ${sum} pixels of the lighting's ${ok}`
}
/** The words of one side's cells (median and count of each cell and channel). */
export const CELLS = 2 * GRID

// ---- which proofs a batch runs

/** A source frame's proof in a batch: half 1 the lighting's cells (read back with the submit it ends in), half 2 the
 * evidence's bits, the told test and the plane; `cut` (half 1 only) when its half 2 follows in the same batch, so the
 * submit ends after it and the host finishes the cells before half 2 is encoded. */
export type Hold = { n: number, half: 1 | 2, cut?: boolean }

/** For each output in order, the proofs to run before it: where it reads a proof (`carried`) and the plane holds
 * another frame, its frame's half 2, with its half 1 first (and the submit cut between) where that frame's cells are
 * not known. `plane`: the frame the plane holds as the batch starts (undefined: none, or not known). The outputs of a
 * shot come in order of their source frames, so one plane serves: a frame's proof is made just before its first output
 * that reads it, after every output of the frames before. */
export const holdsBefore = (outputs: readonly { n: number, carried: boolean }[], plane: number | undefined, known: (n: number) => boolean): Hold[][] => {
  let at = plane
  return outputs.map((o) => {
    if (!o.carried || o.n === at) return []
    at = o.n
    return known(o.n) ? [{ n: o.n, half: 2 }] : [{ n: o.n, half: 1, cut: true }, { n: o.n, half: 2 }]
  })
}

/** The half 1 of the frames that outputs after a batch read the proof of (in order, each once), whose cells are not
 * known and not made in the batch: made ahead, at the batch's end, so that the next batch need not wait for them. */
export const holdsAhead = (later: readonly { n: number, carried: boolean }[], known: (n: number) => boolean, made: ReadonlySet<number>): Hold[] => {
  const seen = new Set(made)
  const out: Hold[] = []
  for (const o of later) {
    if (!o.carried || seen.has(o.n) || known(o.n)) continue
    seen.add(o.n)
    out.push({ n: o.n, half: 1 })
  }
  return out
}

/** The other moving tracks the proof reads besides the lead (ev:591: every moving track that is not the lead, in order). */
export const othersOf = (lead: number, moving: number[]) => moving.filter((k) => k !== lead)
