/** The cut finder's host (analysis1 spec 2.1, slice 2): episode.cuts of the reference as it is at 41e39a5 (a flat-topped
 * peak offered whole; follow1, out/agents/review-steady1/browser.md), its rules on
 * the host and the state it carries from frame to frame, over measurements made elsewhere (src/analyse/cuts-gpu.ts on
 * the card; a replay of the reference's own answers in the node tests). Functions and plain data. A change of the
 * reference's rule is an edit of one function here and the golden cases made again (web/tools/analysis.py cuts).
 *
 * A frame's measurements (episode.py): the small frame (the mean of each 4 x 4 block, 270 x 480, rounded to 16 bits),
 * its luma at 135 x 240 less the 9 x 9 mean (`_luma`), the textured blocks of the 16 x 30 grid of 8 x 8 blocks
 * (`_textured`). A pair's (`_judge`): the three highest peaks of the phase correlation within FAR and their tops (the
 * points within 2 of a peak that reach TOP of its height), the block scores of the identity and of every shift within a
 * pixel of a peak or of a top, each block explained when it reaches MATCH. */

import { EXP_SCALE } from '../baked.ts'

/** Every constant of episode.cuts, by the reference's own name (src/cadence/episode.py, 41e39a5). */
export const REF = {
  SMALL: [270, 480],
  BLOCK: 8,
  PEAKS: 3,
  TOP: 0.9,
  FAR: 40,
  FLAT: 2 / 255,
  MATCH: 0.8,
  CUT: 0.75,
  TELLS: 0.1,
  AROUND: 9,
  ZOOMS: [-0.05, -0.025, 0.025, 0.05],
  TWO: 0.05,
  GOES: 0.12,
  BEFORE: 0.1,
  REACH: 3,
  MOVES: 40,
  CELLS: [6, 8],
  CODES: 12,
  LAID: 0.25,
  TRAIL: 12,
  STEADY: 6,
  HITS: 2,
  COVER: [0.1, 0.75],
  HOLD: 0.25,
  CALM: 6,
  STAYS: 0.6,
  LUMA: [0.2126, 0.7152, 0.0722],
} as const

/** The luma's grid (half the small frame) and the block grid (BLOCK x BLOCK blocks of it; avg_pool2d drops the 7 rows
 * past the 16th block). */
export const LH = 135, LW = 240
export const GH = Math.floor(LH / REF.BLOCK), GW = Math.floor(LW / REF.BLOCK)
export const BLOCKS = GH * GW
export const f32 = Math.fround

/** torch.linspace(-1, 1, k) as its CUDA kernel makes it: a float32 step, the first half from -1 and the second from 1,
 * each point one fused multiply-add (its product exact in doubles, one rounding; the plain products differ on 92 to 98
 * of 240). */
export const linspace = (k: number) => {
  const step = f32(2 / (k - 1))
  const half = Math.floor(k / 2)
  return Float32Array.from({ length: k }, (_, i) => (i < half ? f32(-1 + step * i) : f32(1 - step * (k - i - 1))))
}
/** `_zoomed`'s grid at a log scale (the linspace times float32 exp(scale)) where grid_sample reads it: unnormalized
 * (align_corners) and clipped to the border; the 240 columns, then the 135 rows. */
export const gridOf = (scale: number) => {
  // (pin1) the f32 of exp(scale) baked (src/baked.ts EXP_SCALE, tools/bake.ts): Math.exp is implementation-approximated
  const e = EXP_SCALE[String(scale)]
  if (e === undefined) throw new RangeError(`no zoom of scale ${scale} is baked (tools/bake.ts SCALES)`)
  return { cols: linspace(LW).map((v) => f32(v * e)), rows: linspace(LH).map((v) => f32(v * e)) }
}
export const placesOf = (scale: number) => {
  const un = (g: number, size: number) => Math.min(size - 1, Math.max(f32(f32(f32(g + 1) / 2) * (size - 1)), 0))
  const { cols, rows } = gridOf(scale)
  return Float32Array.from([...cols.map((v) => un(v, LW)), ...rows.map((v) => un(v, LH))])
}

/** The luma weights as the reference makes them on the card: torch.tensor(LUMA) / 65535 in float32. */
export const WEIGHTS = REF.LUMA.map((w) => f32(f32(w) / 65535))

/** A mask of the block grid: one byte a block, 0 or 1, row major. */
export type Mask = Uint8Array
/** A shift of the luma's grid: rows, columns. */
export type Shift = [number, number]
/** A motion: log scale, rows, columns. */
export type Motion = [number, number, number]

/** How a pair was judged: episode.Pair, field for field (null where the reference has None). */
export type Pair = {
  tells: number
  unexplained: number
  cut: boolean
  back: number
  alone: [number, number] | null
  lead: Shift | null
  led: number
  x: number | null
  motion: Motion | null
  before: number | null
  at: number | null
  layout: number | null
  cover: number | null
  since: number | null
  lost: number | null
  calm: number | null
  kept: number | null
}

/** What `_judge` hands the frames after it (episode `step`): the shift that moves the most still blocks and those
 * blocks, the blocks that can tell, and those no motion explains. */
export type Step = { shift: Shift | null, moved: Mask | null, tells: Mask, missed: Mask }

/** A pair's measurements on the card: the peaks (within FAR, highest first), their tops (`_peaks` at 41e39a5: each kept
 * peak's points of its 5 x 5, wrapped, that reach TOP of its height, row major, peak by peak), the shifts offered
 * (`_offer`), per shift the blocks that reach MATCH (one bit per block, low bit first), and the blocks textured in both frames. */
export type Measured = Zoomed & { tops: Shift[], tells: Mask }

/** torch's mean of a bool mask on the card, as the reference reads it back: the count times float32 1 / total, rounded
 * to float32 (MeanOps' factor; the rounded quotient differs, 411 of 480 blocks by an ulp). */
export const mean = (count: number, total: number) => f32(count * f32(1 / total))
export const count = (m: Mask) => {
  let s = 0
  for (let i = 0; i < m.length; i++) s += m[i]!
  return s
}
const and = (a: Mask, b: Mask) => {
  const out = new Uint8Array(BLOCKS)
  for (let i = 0; i < BLOCKS; i++) out[i] = a[i]! & b[i]!
  return out
}
const not = (a: Mask) => {
  const out = new Uint8Array(BLOCKS)
  for (let i = 0; i < BLOCKS; i++) out[i] = 1 - a[i]!
  return out
}
const same = (p: Shift, q: Shift) => p[0] === q[0] && p[1] === q[1]

/** `_round`: the nine shifts within a pixel of a peak, rows outer. */
export const round = (p: Shift): Shift[] => [-1, 0, 1].flatMap((dy) => [-1, 0, 1].map((dx): Shift => [p[0] + dy, p[1] + dx]))

/** `_offer`'s shifts: every peak's nine, then every top's nine (41e39a5: a flat top's highest point moves with a code of
 * noise, so the whole top is offered), then the identity, each once, in order. */
export const offerOf = (peaks: Shift[], tops: Shift[]): Shift[] => {
  const out: Shift[] = []
  for (const s of [...peaks.flatMap(round), ...tops.flatMap(round), [0, 0] as Shift]) if (!out.some((o) => same(o, s))) out.push(s)
  return out
}

const indexOf = (offered: Shift[], s: Shift) => offered.findIndex((o) => same(o, s))
const WORDS = BLOCKS / 32
// Expand a four-bit group to four flag bytes in memory order on either endian host.
const flags = new Uint32Array(16)
const bytes = new Uint8Array(flags.buffer)
for (let i = 0; i < flags.length; i++) {
  for (let bit = 0; bit < 4; bit++) bytes[4 * i + bit] = (i >> bit) & 1
}

// Combine the card's packed rows before expanding the one mask the trail needs.
const matches = (bits: Uint32Array, rows?: number[]) => {
  const packed = new Uint32Array(WORDS)
  const count = rows?.length ?? bits.length / WORDS
  for (let s = 0; s < count; s++) {
    const at = (rows ? rows[s]! : s) * WORDS
    if (at < 0 || at + WORDS > bits.length) throw new Error('Missing cut measurement')
    for (let i = 0; i < WORDS; i++) packed[i]! |= bits[at + i]!
  }
  const words = new Uint32Array(BLOCKS / 4)
  for (let i = 0; i < WORDS; i++) {
    let word = packed[i]!
    for (let j = 0; j < 8; j++, word >>>= 4) words[8 * i + j] = flags[word & 15]!
  }
  return new Uint8Array(words.buffer)
}

const atRest = ({ ok, offered }: Zoomed) => matches(ok, [indexOf(offered, [0, 0])])
const around = ({ ok, offered }: Zoomed, p: Shift) => matches(ok, round(p).map((s) => indexOf(offered, s)))

/** `_judge`: a pair's numbers and its step from its measurements. */
export const judgeOf = (m: Measured, back = 1): { pair: Pair, step: Step } => {
  const { peaks, ok, tells } = m
  const shifts = peaks.filter((p) => !same(p, [0, 0]))
  const still = and(tells, not(atRest(m)))
  // The identity cannot contribute to a move after removing the blocks it explains.
  // Only the unexplained count also considers shifts around a peak's flat top.
  const led = peaks.length ? around(m, peaks[0]!) : undefined
  const moved = shifts.map((p) => and(still, p === peaks[0] ? led! : around(m, p)))
  const missed = and(tells, not(matches(ok)))
  const n = count(tells)
  const share = mean(n, BLOCKS)
  const unexplained = count(missed) / Math.max(n, 1)
  const sizes = moved.map(count)
  const k = sizes.length ? sizes.indexOf(Math.max(...sizes)) : -1
  return {
    pair: { ...blank(), tells: share, unexplained, cut: share >= REF.TELLS && unexplained >= REF.CUT, back, lead: peaks[0] ?? null, led: led ? count(and(tells, led)) / Math.max(n, 1) : 0 },
    step: { shift: k < 0 ? null : shifts[k]!, moved: k < 0 ? null : moved[k]!, tells, missed },
  }
}

export const blank = (): Pair => ({
  tells: 0, unexplained: 0, cut: false, back: 1, alone: null, lead: null, led: 0, x: null, motion: null, before: null,
  at: null, layout: null, cover: null, since: null, lost: null, calm: null, kept: null,
})

/** `_alone`: of `own` (a's textured blocks, under the scene), the share no offered shift explains. */
export const aloneOf = (own: Mask, ok: Uint32Array) => count(and(own, not(matches(ok)))) / Math.max(count(own), 1)

/** One zoom of `_motion`: its peaks, offered shifts and their blocks that reach MATCH. */
export type Zoomed = { peaks: Shift[], offered: Shift[], ok: Uint32Array }

/** `_motion`: of the moving blocks (textured in both, not explained by the identity at scale 1), the share explained at
 * scale 1 or under the zoom that explains the most moving blocks, counting only blocks two-dimensional in both frames
 * (`two`: min(_two(a), _two(b)) >= TWO); and the one motion that explains the most of them. `zooms[0]` is scale 1,
 * then ZOOMS in order. */
export const motionOf = (tells: Mask, two: Mask, zooms: Zoomed[]): { x: number, motion: Motion | null } => {
  const scales = [0, ...REF.ZOOMS]
  const first = zooms[0]!
  const moving = and(tells, not(atRest(first)))
  const good = and(moving, two)
  const wholes: Mask[] = [], counts: number[] = [], motions: Motion[] = []
  zooms.forEach((z, j) => {
    // (41e39a5) a zoom's whole takes every shift offered, the tops' included (x rises); the one motion, the peaks alone
    wholes.push(and(tells, matches(z.ok)))
    for (const p of z.peaks) {
      counts.push(count(and(good, around(z, p))))
      motions.push([scales[j]!, p[0], p[1]])
    }
  })
  const moves = wholes.slice(1).map((w) => count(and(w, moving)))
  const zoom = wholes[1 + moves.indexOf(Math.max(...moves))]!
  const explained = wholes[0]!
  for (let i = 0; i < BLOCKS; i++) explained[i]! |= zoom[i]!
  const x = count(and(explained, good)) / Math.max(count(moving), 1)
  return { x, motion: counts.length ? motions[counts.indexOf(Math.max(...counts))]! : null }
}

/** `_share`: of the moving blocks of c to d (textured in both, the identity under MATCH), the share the motion explains
 * (d zoomed by its scale, its shift's nine), or null under MOVES of them. */
export const shareOf = async (pair: Measured, motion: Motion, measure: (shifts: Shift[]) => Promise<Uint32Array>) => {
  const moving = and(pair.tells, not(atRest(pair)))
  const n = count(moving)
  if (n < REF.MOVES) return null
  const shifts = round([motion[1], motion[2]])
  const rows = motion[0] === 0 ? shifts.map((s) => indexOf(pair.offered, s)) : undefined
  const found = rows && rows.every((r) => r >= 0) ? matches(pair.ok, rows) : matches(await measure(shifts))
  return count(and(moving, found)) / n
}

/** `_layout` and the colour test of `_peeled`: a frame's cells of mean colour, 3 x 6 x 8 (channel, row, column). */
export type Cells = Float32Array

/** `_layout`: the share of the CELLS cells whose 8 bit codes stay within CODES in every channel. */
export const layoutOf = (a: Cells, b: Cells) => {
  const cells = REF.CELLS[0] * REF.CELLS[1]
  let stay = 0
  for (let i = 0; i < cells; i++) {
    let most = 0
    for (let c = 0; c < 3; c++) most = Math.max(most, Math.abs(f32(a[c * cells + i]! - b[c * cells + i]!)))
    if (most <= REF.CODES) stay++
  }
  return mean(stay, cells)
}

/** `_peeled`'s `kept`: of a's cells the scene covers half of (`weights`), the share whose colours stay within CODES. */
export const keptOf = (a: Cells, weights: Uint8Array, b: Cells) => {
  const cells = REF.CELLS[0] * REF.CELLS[1]
  let stay = 0, of = 0
  for (let i = 0; i < cells; i++) {
    let most = 0
    for (let c = 0; c < 3; c++) most = Math.max(most, Math.abs(f32(a[c * cells + i]! - b[c * cells + i]!)))
    if (most <= REF.CODES && weights[i]) stay++
    of += weights[i]!
  }
  return f32(stay / Math.max(of, 1))
}

// CPython's set of tuples of small ints, as `_overlay`'s `max` walks it: the first of the maxima in the set's order.
const M64 = (1n << 64n) - 1n
const P1 = 11400714785074694791n, P2 = 14029467366897019727n, P5 = 2870177450012600261n
const intHash = (x: number) => BigInt.asUintN(64, BigInt(x === -1 ? -2 : x))
/** hash((a, b)) of CPython 3.8 on (xxHash's lanes), as an unsigned 64 bit word. */
export const tupleHash = (t: number[]) => {
  let acc = P5
  for (const v of t) {
    acc = (acc + intHash(v) * P2) & M64
    acc = ((acc << 31n) | (acc >> 33n)) & M64
    acc = (acc * P1) & M64
  }
  acc = (acc + (BigInt(t.length) ^ (P5 ^ 3527539n))) & M64
  return acc === M64 ? 1546275796n : acc
}

/** The order CPython iterates a set built by adding `items` one by one (setobject.c: linear probes of 9, perturbation
 * by 5 bits, the table grown four times its use when 3/5 full). */
export const setOrder = (items: number[][]): number[][] => {
  type Entry = { key: number[], hash: bigint } | undefined
  let table: Entry[] = Array(8).fill(undefined)
  let used = 0
  const place = (t: Entry[], e: { key: number[], hash: bigint }, check: boolean) => {
    const mask = BigInt(t.length - 1)
    let perturb = e.hash
    let i = e.hash & mask
    for (;;) {
      const probes = i + 9n <= mask ? 9 : 0
      for (let j = 0; j <= probes; j++) {
        const at = Number(i) + j
        const here = t[at]
        if (!here) {
          t[at] = e
          return true
        }
        if (check && here.hash === e.hash && here.key.every((v, k) => v === e.key[k])) return false
      }
      perturb >>= 5n
      i = (i * 5n + 1n + perturb) & mask
    }
  }
  for (const key of items) {
    if (!place(table, { key, hash: tupleHash(key) }, true)) continue
    used++
    if (used * 5 >= (table.length - 1) * 3) {
      let size = 8
      while (size <= used * 4) size *= 2
      const next: Entry[] = Array(size).fill(undefined)
      for (const e of table) if (e) place(next, e, false)
      table = next
    }
  }
  return table.filter((e) => e !== undefined).map((e) => e.key)
}

/** `_overlay`: the blocks of a steady overlay over the pairs of the trail, or null. */
export const overlayOf = (trail: Step[]): Mask | null => {
  const near = (p: Shift | null, q: number[]) => p !== null && Math.max(Math.abs(p[0] - q[0]!), Math.abs(p[1] - q[1]!)) <= 1
  const shifts: Shift[] = []
  const score = (q: number[]) => {
    let n = 0
    for (const s of trail) if (near(s.shift, q)) n++
    return n
  }
  let most = 0, best: number[] | undefined, tied = false
  for (const { shift } of trail) {
    if (!shift || shifts.some((p) => same(p, shift))) continue
    shifts.push(shift)
    const votes = score(shift)
    if (votes > most) { best = shift; most = votes; tied = false }
    else if (votes === most) tied = true
  }
  if (!best || most < REF.STEADY) return null
  // The reference's set iteration order decides only ties. Repeated shifts still vote.
  if (tied) best = setOrder(shifts).find((q) => score(q) === most)!
  const hits = new Uint8Array(BLOCKS)
  for (const s of trail) {
    if (!near(s.shift, best)) continue
    for (let i = 0; i < BLOCKS; i++) hits[i]! += s.moved![i]!
  }
  const mask = new Uint8Array(BLOCKS)
  for (let i = 0; i < BLOCKS; i++) {
    if (hits[i]! < REF.HITS) continue
    const r = Math.floor(i / GW), c = i % GW
    const left = Math.max(c - 1, 0), right = Math.min(c + 1, GW - 1)
    for (let y = Math.max(r - 1, 0); y <= Math.min(r + 1, GH - 1); y++) {
      for (let x = left; x <= right; x++) mask[y * GW + x] = 1
    }
  }
  const share = mean(count(mask), BLOCKS)
  return REF.COVER[0] <= share && share <= REF.COVER[1] ? mask : null
}

/** The measurements the state needs, of frames named by their index in the range; each answers as the reference's
 * function of the same name answers for those frames' lumas (and small frames, for `layout` and `cells`). */
export type Ops = {
  /** The live worker needs the verdict and leading shift. Diagnostics need all measurements. */
  decisionsOnly?: boolean
  /** frame n read (its small frame, luma and textured blocks made): its textured blocks */
  frame: (n: number) => Promise<Mask>
  judge: (a: number, b: number, back: number) => Promise<{ pair: Pair, step: Step }>
  alone: (a: number, b: number, scene?: Mask) => Promise<number>
  motion: (a: number, b: number) => Promise<{ x: number, motion: Motion | null }>
  share: (c: number, d: number, motion: Motion) => Promise<number | null>
  layout: (a: number, b: number) => Promise<number>
  cells: (a: number, scene: Mask) => Promise<{ colours: Cells, weights: Uint8Array }>
  /** the frames the state still refers to: every other one may be dropped */
  keep: (alive: number[]) => void
}

/** What `cuts` carries from frame to frame: the frame before, the last rich one (its frames held then: `behind`), how
 * many frames back it lies, the four frames held, the trail of steps, the pairs in a row the scene held, and the last
 * frame whose scene showed (`stage`). */
export type State = {
  n: number
  prev: number | null
  last: number | null
  since: number
  held: number[]
  behind: number[]
  trail: Step[]
  calm: number
  stage: { n: number, own: Mask } | null
}

export const start = (): State => ({ n: 0, prev: null, last: null, since: 0, held: [], behind: [], trail: [], calm: 0, stage: null })

/** `_goes`: a called cut judged against frame n - back is no cut where the camera's motion goes on across it. */
export const goes = async (pair: Pair, n: number, held: Set<number>, ops: Ops): Promise<Pair> => {
  const a = n - pair.back
  const layout = await ops.layout(a, n)
  if (ops.decisionsOnly && layout < REF.LAID) return { ...pair, layout }
  const { x, motion } = await ops.motion(a, n)
  let before: number | null = null, at: number | null = null
  for (let j = 0; j < (motion !== null && x >= REF.GOES ? REF.REACH : 0); j++) {
    if (!held.has(a - j - 1)) break
    if ((before = await ops.share(a - j - 1, a - j, motion!)) !== null) {
      at = j + 1
      break
    }
  }
  const mended = x >= REF.GOES && before !== null && before >= REF.BEFORE && layout >= REF.LAID
  return { ...pair, cut: !mended, x, motion, before, at, layout }
}

/** `_peeled`: under a steady overlay, a cut where the scene changes: judged against the last frame whose scene showed. */
export const peeled = async (pair: Pair, n: number, scene: Mask, stage: { n: number }, step: Step, calm: number, ops: Ops): Promise<Pair> => {
  const a = stage.n
  const { tells, missed } = a === n - 1 ? step : (await ops.judge(a, n, 1)).step
  const told = count(and(tells, scene)), area = count(scene)
  const lost = told >= REF.TELLS * area ? count(and(missed, scene)) / told : Math.min(await ops.alone(a, n, scene), await ops.alone(n, a, scene))
  let kept: number | null = null
  // Lost detail still sets the next calm count, even if this pair cannot change its verdict.
  if (lost >= REF.CUT && calm >= REF.CALM && (!ops.decisionsOnly || (!pair.cut && pair.x === null))) {
    const ca = await ops.cells(a, scene), cb = await ops.cells(n, scene)
    kept = keptOf(ca.colours, ca.weights, cb.colours)
  }
  const cut = pair.cut || (pair.x === null && kept !== null && kept < REF.STAYS)
  return { ...pair, cut, cover: 1 - area / BLOCKS, since: n - a, lost, calm, kept }
}

/** One frame of `cuts`: frame `state.n` (the range's first is 0) judged; its pair (none for the first), whether a shot
 * starts at it (the first frame's does), its rich share, and the state for the next frame. The verdict is final: no
 * later frame changes it. */
export const step = async (state: State, ops: Ops): Promise<{ state: State, pair: Pair | null, cut: boolean, rich: number }> => {
  const { n, prev, last, since, held, behind, trail, calm: calm0, stage } = state
  const own = await ops.frame(n)
  const rich = mean(count(own), BLOCKS)
  let pair: Pair | null = null, step: Step | null = null
  if (prev !== null) ({ pair, step } = await ops.judge(prev, n, 1))
  // `_judged`: a pair too flat to tell, judged against the last frame that could; two rich frames still unable, alone
  if (pair && pair.tells < REF.TELLS && rich >= REF.TELLS && last !== null) {
    if (since > 1) pair = (await ops.judge(last, n, since)).pair
    if (pair.tells < REF.TELLS) {
      const alone: [number, number] = [await ops.alone(last, n), await ops.alone(n, last)]
      pair = { ...pair, cut: Math.min(...alone) >= REF.CUT, alone }
    }
  }
  if (n && pair!.cut && pair!.alone === null) pair = await goes(pair!, n, new Set([...held, ...behind]), ops)
  const mask = trail.length >= REF.STEADY ? overlayOf(trail) : null
  const scene = mask && not(mask)
  const told = scene ? count(and(own, scene)) : 0, area = scene ? count(scene) : 0
  const shows = scene !== null && told >= REF.TELLS * area
  if (shows && stage !== null) pair = await peeled(pair!, n, scene, stage, step!, calm0, ops)
  const calm = scene === null || (shows && (pair!.lost === null || pair!.lost >= REF.HOLD)) ? 0 : calm0 + 1
  const nextStage = shows ? { n, own } : scene !== null ? stage : null
  const nextTrail = n ? [...trail, step!].slice(-REF.TRAIL) : trail
  const nextHeld = [...held.filter((k) => k > n - 4), n]
  const isRich = rich >= REF.TELLS
  const next: State = {
    n: n + 1, prev: n, last: isRich ? n : last, since: isRich ? 1 : since + 1, held: nextHeld,
    behind: isRich ? nextHeld : behind, trail: nextTrail, calm, stage: nextStage,
  }
  ops.keep([...new Set([...next.held, ...next.behind, ...(next.last === null ? [] : [next.last]), ...(next.stage ? [next.stage.n] : [])])])
  return { state: next, pair, cut: n === 0 || pair!.cut, rich }
}
