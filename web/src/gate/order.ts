/** The order of the modes (analysis1 spec 2.4, 2.5, slice 5; order1): what the reference decides after the tracks and
 * before any attempt, on the host in doubles as cli.py and layers.py decide it (at ab37ef6, which changed none of
 * them since the runs' 2d1ec49): `cli._speed`, `cli._lead`, the frames `cli.shares` samples, its median, `cli._apart`,
 * `cli._order` with its reason, and `layers.noise`'s threshold from its eight 30th percentiles. What a sampled frame's
 * evidence counts is the card's (src/gate/evidence.ts, src/wgsl/evidence.wgsl). */

import type { Matrix, Track } from '../record/track.ts'

import { clip, f32, H, IDENTITY, median, SUPPORT, W } from '../host.ts'
import { apply, corners, farthest, IDENTITY as EYE, inv3, matrixOf, moves, mul, runs } from '../record/track.ts'

/** cli.SLOW, cli.SPAN, evaluate.SAMPLE */
export const SLOW = 0.5
export const SPAN = 8
export const SAMPLE = 8
/** cli.AUTO_LAYERS, the owner's rule of 7 Dec 2026: off, 'auto' plays a shot that holds still in part as the original
 * (its reason prefixed `layers are switched off: `, the share kept). On gives back the order as it was. */
export const AUTO_LAYERS = false
/** The part of the frame that may hold still or move on a track of its own in a shot live Auto converts: the owner's
 * answer of 22 Dec 2026, 3%. The reference's bound is IDENTITY, and so is live Auto's for a video of up to half the
 * analysis raster's width or height. */
export const AUTO_SHARE = 0.03
/** Whether what keeps its place over the moving picture (src/gate/evidence.ts `graphic`) is a graphic, which live Auto keeps in
 * place: over 2,000 pixels, or over 256 that stand for longer (`longOf`). In 28 shots of eight episodes the credits, lyrics, captions,
 * titles and black bars had 2,200 or more, and a small logo can have 300. A sleeve or a cape that rests for a moment mostly has fewer
 * and moves on sooner, and keeping it in place would tear its edge or hold pictures. */
export const isGraphic = ({ pixels, lasting }: { pixels: number, lasting: number }) => pixels > 2000 || lasting > 256
/** The step of a track from frame n to n + 1 (M(n + 1) M(n)^-1). */
export const stepOf = (track: Track, n: number) => mul(matrixOf(track, n + 1), inv3(matrixOf(track, n)))

/** Whether a shot that Auto leaves original may still have the frame checks, under a motion limit of Keep or the viewer's
 * own: only with a lead clearly over the order's bounds, 0.6 px a frame and 0.6% of the frame. Not measured. */
export const extraAttempt = (v: { fastest: number, support: number, share: number }, limit?: number) =>
  limit !== undefined && v.fastest >= SLOW + 0.1 && v.support >= IDENTITY + 0.001 && Math.fround(v.share) <= Math.fround(limit)

/** cli._speed: the track's fastest travel at the frame's corners over SPAN frames (the whole shot when shorter), px a
 * frame. */
export const speedOf = (track: Track) => {
  const k = Math.min(SPAN, track.frames - 1)
  // (pin1) the largest square, then its root: the root is correctly rounded and so does not decrease, so the root of
  // the largest square is the largest root (ECMA-262 leaves Math.hypot implementation-approximated). Unlike Math.hypot,
  // a square overflows above about 1e154, and an infinite difference with a NaN gives NaN (hypot: Infinity); the
  // differences seen are a few px
  let fastest = -Infinity
  for (let n = 0; n + k < track.frames; n++) {
    fastest = Math.max(fastest, farthest(mul(matrixOf(track, n + k), inv3(matrixOf(track, n))), track.size))
  }
  return (fastest === -Infinity ? fastest : Math.sqrt(fastest)) / k
}

/** cli._lead: the moving track of most support (the first of equals), or undefined. */
export const leadOf = (tracks: Track[]) => {
  let lead: number | undefined
  tracks.forEach((t, i) => { if (moves(t) && (lead === undefined || t.support > tracks[lead]!.support)) lead = i })
  return lead
}

/** (pin1) The largest square of a corner's distance between the two tracks' steps, at each frame 1 .. frames - 2 (in
 * that order): what apartOf holds against 1 (the host word stores these squares). The operands seen are far from the
 * squares' limits (about 1e-154 to 1e154). */
export const farOf = (lead: Track, other: Track) => {
  const out: number[] = []
  for (let n = 1; n < lead.frames - 1; n++) {
    const a = stepOf(lead, n), b = stepOf(other, n)
    let far = 0
    for (const c of corners(lead.size)) {
      const [ax, ay] = apply(a, c), [bx, by] = apply(b, c)
      const dx = ax - bx, dy = ay - by
      far = Math.max(far, dx * dx + dy * dy)
    }
    out.push(far)
  }
  return out
}

/** The frames 1 .. count - 2 where the two tracks' steps lie a pixel or more apart at a corner, and the ones
 * cli.shares samples: every len // SAMPLE-th, SAMPLE at most. */
export const apartOf = (lead: Track, other: Track) => {
  const apart: number[] = []
  // (pin1) the squares against 1: a correctly rounded root is at least 1 exactly where its square is
  farOf(lead, other).forEach((far, i) => { if (far >= 1) apart.push(i + 1) })
  const every = Math.max(1, Math.trunc(apart.length / SAMPLE))
  return { apart, picks: apart.filter((_, i) => i % every === 0).slice(0, SAMPLE) }
}

/** The front's mean over the frame as torch takes it of a float mask: its count times float32(1 / N). */
export const meanOf = (count: number, pixels: number) => f32(count * f32(1 / pixels))

/** A positive result proves that episode.still would find motion in at least one RGB pair. Test the pairs
 * already decoded for noise. When the noise was measured on a moving track, eight codes is the largest
 * possible stationary threshold. Only a close result needs a second measurement. */
export const colourMotion = async <F>(card: {
  outside: (frame: (q: number) => F, pairs: number[], tau: number) => Promise<number[]>
  noise: (frame: (q: number) => F, pairs: number[], steps: Matrix[]) => Promise<{ tau: number }>
}, frame: (q: number) => F, pairs: number[], stationary?: number) => {
  const check = async (tau: number) => (await card.outside(frame, [...new Set(pairs)], tau)).some((n) => meanOf(n, W * H) > SUPPORT)
  if (stationary !== undefined) return check(stationary)
  if (await check(8 / 255)) return true
  const { tau } = await card.noise(frame, pairs, pairs.map(() => EYE))
  return tau < 8 / 255 && check(tau)
}

/** statistics.median of the sampled frames' means (0 when none). */
export const shareOf = (seen: number[]) => (seen.length ? median(seen) : 0)

/** cli._apart: the largest share of the tracks other than the lead (the first of equals), and what that track does. */
export const apartShare = (shares: number[], tracks: Track[], lead: number): { share: number, does: string } => {
  let best: number | undefined
  shares.forEach((s, i) => { if (i !== lead && (best === undefined || s > shares[best]!)) best = i })
  if (best === undefined) return { share: 0, does: 'holds still' }
  return { share: shares[best]!, does: moves(tracks[best]!) ? 'moves on a track of its own' : 'holds still' }
}

/** Python's format of a float with `digits` decimals ('f'), and of a share as a percent ('%'). */
const fixed = (x: number, digits: number) => x.toFixed(digits)
const percent = (x: number, digits: number) => `${(x * 100).toFixed(digits)}%`

type Order = { order: string[], reason: string }

/** cli._order in 'auto': the modes to try and the reason, the shares asked only where the reference asks them, and
 * asked with `layers` off too (the reason keeps the share). `limit` bounds the share (the reference's: IDENTITY). */
export const orderOf = (tracks: Track[], carried: () => number[], layers = AUTO_LAYERS, limit = IDENTITY): Order => {
  const lead = leadOf(tracks)
  if (lead === undefined) return { order: ['repeat'], reason: 'no moving track was found' }
  const fastest = Math.max(...tracks.filter(moves).map(speedOf))
  if (fastest < SLOW) {
    return { order: ['repeat'], reason: `nothing moves faster than ${fixed(fastest, 2)} px a frame, under ${SLOW}: nothing to gain (under a quarter of a pixel between two outputs)` }
  }
  if (tracks[lead]!.support < IDENTITY) {
    return { order: ['repeat'], reason: `no moving track carries ${percent(IDENTITY, 1)} of the frame (at most ${percent(tracks[lead]!.support, 2)})` }
  }
  const { share, does } = apartShare(carried(), tracks, lead)
  if (share < limit) return { order: ['moved', 'repeat'], reason: `${percent(share, 2)} of the frame ${does}, under ${percent(limit, 1)}: one moving image` }
  const held = `${percent(share, 2)} of the frame ${does} over one moving track`
  if (!layers) return { order: ['repeat'], reason: `layers are switched off: ${held}` }
  return { order: ['layers', 'repeat'], reason: held }
}

/** layers.noise's frames: torch.linspace(0, count - 2, pairs).long() as the host's float32 kernel makes it. */
export const noisePairs = (count: number, pairs = 8) => {
  const stop = count - 2
  const step = f32(stop / (pairs - 1))
  return Array.from({ length: pairs }, (_, i) => Math.trunc(i < pairs / 2 ? f32(i * step) : f32(stop - f32((pairs - 1 - i) * step))))
}

/** The rank torch.kthvalue takes of `count` values (the 30th percentile: int(0.3 count) + 1, from 1). */
export const rankOf = (count: number) => Math.trunc(0.3 * count) + 1

/** layers.noise from its eight 30th percentiles: 3.6 times their median, within 3 to 8 codes. */
export const noiseOf = (lows: number[]) => clip(3.6 * median(lows), 3 / 255, 8 / 255)

/** Median of the first len float32 values, preserving the input and averaging an even pair in doubles. */
export const medianOf = (values: Float32Array, len: number) => {
  if (len <= 0) return 0
  const v = values.slice(0, len)
  const mid = len >> 1
  // Typed sort places NaN last and negative zero first among equal zeros.
  for (let i = 0; i < len; i++) {
    if (Number.isNaN(v[i]) || Object.is(v[i], -0)) {
      v.sort()
      return len & 1 ? v[mid]! : 0.5 * (v[mid - 1]! + v[mid]!)
    }
  }
  const upper = selectAt(v, mid)
  if (len & 1) return upper
  // The lower partition is unordered. Its maximum is the other middle value.
  let lower = v[0]!
  for (let i = 1; i < mid; i++) lower = Math.max(lower, v[i]!)
  return 0.5 * (lower + upper)
}

/** The k-th smallest float32 value, counting from one as in torch.kthvalue. Preserves the input. */
export const kth = (values: Float32Array, k: number) => selectAt(Float32Array.from(values), k - 1)

const selectAt = (v: Float32Array, want: number) => {
  let lo = 0, hi = v.length - 1
  while (lo < hi) {
    const mid = (lo + hi) >> 1
    const a = v[lo]!, b = v[mid]!, c = v[hi]!
    const pivot = a < b ? (b < c ? b : a < c ? c : a) : (a < c ? a : b < c ? c : b)
    let i = lo, j = hi
    while (i <= j) {
      while (v[i]! < pivot) i++
      while (v[j]! > pivot) j--
      if (i <= j) { const t = v[i]!; v[i] = v[j]!; v[j] = t; i++; j-- }
    }
    if (want <= j) hi = j
    else if (want >= i) lo = i
    else return v[want]!
  }
  return v[want]!
}

/** layers.OFF, DRAWN; the lighting's cells (layers.CELL: 40 px, 48 x 27, three channels) */
export const OFF = 24 / 255
export const DRAWN = 0.02
export const CW = 48
export const CH = 27
export const GRID = 3 * CW * CH
/** layers.lighting's last steps on the host, from the card's cell medians and counts (3 x 27 x 48 pairs): a cell with
 * no more than a fifth of its 1600 pixels counted is NaN, a NaN takes its channel's median over the cells (the lower
 * middle; 0 when none), then each cell the median of its 3 x 3 cells, the edge repeated. */
export const finished = (cells: Float32Array, at = 0) => {
  const n = CW * CH
  const med = new Float32Array(GRID)
  for (let c = 0; c < 3; c++) {
    const valid: number[] = []
    for (let k = 0; k < n; k++) {
      const count = cells[at + 2 * (c * n + k) + 1]!
      const v = count > 320 ? cells[at + 2 * (c * n + k)]! : NaN
      med[c * n + k] = v
      if (!Number.isNaN(v)) valid.push(v)
    }
    valid.sort((a, b) => a - b)
    const whole = valid.length ? valid[(valid.length - 1) >> 1]! : 0
    for (let k = 0; k < n; k++) if (Number.isNaN(med[c * n + k]!)) med[c * n + k] = whole
  }
  const out = new Float32Array(GRID)
  for (let c = 0; c < 3; c++) {
    for (let y = 0; y < CH; y++) {
      for (let x = 0; x < CW; x++) {
        const nine: number[] = []
        for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
          nine.push(med[c * n + Math.min(CH - 1, Math.max(0, y + dy)) * CW + Math.min(CW - 1, Math.max(0, x + dx))]!)
        }
        nine.sort((a, b) => a - b)
        out[c * n + y * CW + x] = nine[4]!
      }
    }
  }
  return out
}

/** layers._evidence's front count from the four counts of the card and the redrawn shares beside them: `alone` (the
 * front moves) decides each neighbour's `proves` from what it shows redrawn, else both prove. */
export const frontOf = (c: ArrayLike<number>, alone: boolean) => {
  if (!alone) return { count: c[3]!, proves: [true, true] }
  const rp = c[4]! / Math.max(c[5]!, 1), rn = c[6]! / Math.max(c[7]!, 1)
  const pp = rp <= Math.max(rn, DRAWN), pn = rn <= Math.max(rp, DRAWN)
  return { count: c[(pp ? 1 : 0) + (pn ? 2 : 0)]!, proves: [pp, pn], redrawn: [rp, rn] }
}

/** M(m) M(n)^-1 of a track's matrices (a step from frame n to frame m). */
export const stepBetween = (ms: (q: number) => Matrix, n: number, m: number): Matrix => mul(ms(m), inv3(ms(n)))

/** Two frames of a shot that live Auto compares to find a graphic. */
export type Look = readonly [number, number]
/** The looks at a shot (src/gate/evidence.ts `graphic`), 30 at most: each begins where the last one ended, or later when the camera
 * rested, and one more ends after the move, to see a text that comes just before the end and stays. The two frames lie 4 apart or more,
 * since a drawing can be held for three, or as far as a shorter shot goes, and so far that the lead carried the corner that moves most
 * by 2.5 px. */
export const looksOf = (lead: Track) => {
  const held = runs(lead), looks: Look[] = []
  const every = Math.min(Math.max(4, Math.ceil(lead.frames / 30)), lead.frames - 1), last = Math.min(held.at(-1)![0] + every, lead.frames - 1)
  const far = (n: number, m: number) => farthest(stepBetween((q) => matrixOf(lead, q), n, m), lead.size) >= 2.5 ** 2
  for (let m = every, ended = 0; m <= last; m++) {
    if (m < last && (m < ended + every || !far(ended, m))) continue
    let n = m - every
    while (n >= 0 && !far(n, m)) n--
    if (n < 0) continue
    looks.push([n, m])
    ended = m
  }
  if (lead.model === 'translation') return looks
  // Near its centre a zoom or a turn moves the picture less. A look then takes four steps of the lead, which on threes are 12 frames,
  // also over a rest.
  const steps = (n: number, m: number) => held.filter(([first]) => first > n && first <= m).length
  return looks.map(([n, m], k): Look => {
    while (k > 0 && steps(n, m) < 4) n = looks[--k]![0]
    return [n, m]
  })
}
/** Whether no rest of the camera lies between two successive looks. */
const near = (a?: Look, b?: Look) => a && b && b[0] < a[1] + 4
/** A bit for the first of two successive looks that show a graphic without a third: they cover half a second, or they lie beside a
 * cut or a rest of the camera, which can hide the rest of a caption. Drawings often stand for a shorter time. 0 for a single look. */
export const lastingOf = (looks: readonly Look[]) => looks.reduce((bits, look, k) => {
  const next = looks[k + 1]
  return next && (next[1] - look[0] >= 12 || !near(looks[k - 1], look) || !near(next, looks[k + 2])) ? bits | (1 << k) : bits
}, 0)
/** For two, three and four looks in a row a bit for the first of them where they cover 16 frames, or 12 beside a cut or a rest: longer
 * than a part of a drawing mostly stands for. All 0 in a shot too short for that. */
export const longOf = (looks: readonly Look[]) => [2, 3, 4].map((count) => looks.reduce((bits, look, k) => {
  const last = looks[k + count - 1]
  return last && last[1] - look[0] >= (near(looks[k - 1], look) && near(last, looks[k + count]) ? 16 : 12) ? bits | (1 << k) : bits
}, 0)) as [number, number, number]

/** (wire3, Part B 4) cli.shares, one port for the shadow and the harness: what it reads (the plan: the lead, tau's
 * track (most support, the first of equals), tau's pairs, each other track's sampled frames, and the frames all of
 * them read), then tau and every other track's share on the card's evidence (src/gate/evidence.ts `orderOn`), the lead
 * 1, a track with no sampled frame 0. `frame(q)` the shot's frame q on the card; `held` waited on before each track's
 * evidence (the player's word). One entry for each track but the lead, on every path, the live one too (samplings1,
 * 19 Dec 2026: the two more samplings of 13 Dec, where the lead rests and where a moving track steps, are gone;
 * DESIGN.md 4.5). */
export const sharesPlan = (tracks: Track[], count: number) => {
  const lead = leadOf(tracks)
  if (lead === undefined) throw new Error('cli.shares: no lead')
  let most = 0
  tracks.forEach((t, i) => { if (t.support > tracks[most]!.support) most = i })
  const pairs = noisePairs(count)
  const others = tracks.flatMap((t, i) => (i === lead ? [] : [{ track: i, ...apartOf(tracks[lead]!, t) }]))
  const frames = new Set<number>([...pairs.flatMap((n) => [n, n + 1]), ...others.flatMap((o) => o.picks.flatMap((n) => [n - 1, n, n + 1]))])
  return { lead, most, pairs, others, frames }
}
/** One centre and the competing track to compare against the lead at that frame. */
export type FrontSample = { n: number, moving: boolean, step: (n: number, m: number) => Matrix }
export type Evidence<F, N extends { tau: number }, P extends { count: number }> = {
  noise: (frame: (q: number) => F, pairs: number[], steps: Matrix[], proveMotion?: boolean) => Promise<N>
  fronts: (frame: (q: number) => F, picks: FrontSample[], back: (n: number, m: number) => Matrix, thr: number) => Promise<P[]>
}
/** Check neighbouring centres together, then restore each track's own sampling order and medians. */
export const sharesOf = async <F, N extends { tau: number }, P extends { count: number }>(
  tracks: Track[], plan: ReturnType<typeof sharesPlan>, card: Evidence<F, N, P>, frame: (q: number) => F, held?: (picks: readonly number[]) => Promise<void>,
  proveMotion = false,
) => {
  const noise = await card.noise(frame, plan.pairs, plan.pairs.map((n) => stepOf(tracks[plan.most]!, n)), proveMotion)
  const shares: number[] = tracks.map((_, i) => (i === plan.lead ? 1 : 0))
  const fronts: { track: number, got: P[], seen: number[] }[] = []
  const back = tracks[plan.lead]!
  const centres = tracks.map(() => new Set<number>())
  for (const { track, picks } of plan.others) for (const n of picks) centres[track]!.add(n)
  const pending = centres.flatMap((set, track) => {
    if (!set.size) return []
    const front = tracks[track]!
    const moving = moves(front)
    const step = (n: number, m: number) => stepBetween((q) => matrixOf(front, q), n, m)
    return Array.from(set, (n) => ({ n, track, moving, step }))
  })
  pending.sort((a, b) => a.n - b.n)
  const readings = tracks.map(() => new Map<number, P>())
  for (let i = 0; i < pending.length; i += SAMPLE) {
    const batch = pending.slice(i, i + SAMPLE)
    await held?.(batch.map(({ n }) => n))
    const more = await card.fronts(frame, batch, (n, m) => stepBetween((q) => matrixOf(back, q), n, m), noise.tau)
    if (more.length !== batch.length) throw new Error('Incomplete front counts.')
    batch.forEach(({ n, track }, j) => readings[track]!.set(n, more[j]!))
  }
  for (const o of plan.others) {
    if (!o.picks.length) continue
    const saved = readings[o.track]!
    const got = o.picks.map((n) => saved.get(n)!)
    const seen = got.map((p) => meanOf(p.count, W * H))
    // sharesPlan gives a track one entry, so this is its median (a share starts at 0, a median of means is never
    // under 0); only a plan made by hand (tests/gate/order.test.ts) has more entries for a track, and keeps the largest
    shares[o.track] = Math.max(shares[o.track]!, shareOf(seen))
    fronts.push({ track: o.track, got, seen })
  }
  return { noise, shares, fronts }
}
