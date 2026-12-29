/** The host's numbers of the seeds (tracks._seeds, _noise, _pairs and reach at the snapshot), made with the reference's
 * operations and roundings: doubles where it holds doubles, float32 where it rounds. */

import { HANN } from '../baked.ts'
import { f32, LEAST, MOVES, POINTS, share } from '../host.ts'

/** The 41 scales of tracks._zooms, math.exp(0.01 k) for k = -20 .. 20 as Python gives them (tests/golden/constants.json
 * holds the same reprs; Math.exp need not round alike). */
export const SCALES = [
  0.8187307530779818, 0.8269591339433623, 0.835270211411272, 0.8436648165963837, 0.8521437889662113, 0.8607079764250578,
  0.8693582353988059, 0.8780954309205613, 0.8869204367171575, 0.8958341352965282, 0.9048374180359595, 0.9139311852712282,
  0.9231163463866358, 0.9323938199059483, 0.9417645335842487, 0.951229424500714, 0.9607894391523232, 0.9704455335485082,
  0.9801986733067553, 0.9900498337491681, 1.0, 1.010050167084168, 1.0202013400267558, 1.030454533953517, 1.0408107741923882,
  1.0512710963760241, 1.0618365465453596, 1.0725081812542165, 1.0832870676749586, 1.0941742837052104, 1.1051709180756477,
  1.1162780704588713, 1.1274968515793757, 1.1388283833246218, 1.1502737988572274, 1.1618342427282831, 1.1735108709918103,
  1.1853048513203654, 1.1972173631218102, 1.2092495976572515, 1.2214027581601699,
]

/** (pin1, step 5c; step 5b's verifier V5) pairs.wgsl's numbers of a tau, the ONE copy: src/seeds/index.ts writes its
 * uniform of them (pairBytes), and the kernel words' harness takes the same for its model and its uniform */
export const pairNumbers = (tau: number) => ({ t1: f32(tau), t2: f32(2 * tau), tt: f32(tau * tau), inv: f32(1 / tau),
  told: f32((4 + 2 * 16 / 9) * (tau * tau)), four: f32(4 / 255), t3: f32(3 * tau) })
/** pairs.wgsl's struct Pair: k, kept, cells; the numbers of a tau with the zero (+0) at byte 40 and a one; the band's
 * cell rows and whether slot zero still holds the identity from a previous pass. */
export const pairBytes = (tau: number, k: number, kept: number, cells: boolean, band: [number, number] = [0, 135], reuseIdentity = false) => {
  const d = new DataView(new ArrayBuffer(64))
  const n = pairNumbers(tau)
  ;[k, kept, cells ? 1 : 0, reuseIdentity ? 1 : 0].forEach((v, i) => d.setUint32(4 * i, v, true))
  ;[n.t1, n.t2, n.tt, n.inv, n.told, n.four, 0, 1, n.t3].forEach((v, i) => d.setFloat32(16 + 4 * i, v, true))
  d.setUint32(52, band[0], true)
  d.setUint32(56, band[1], true)
  return new Uint8Array(d.buffer)
}

/** Windows of a half resolution frame (tracks._windows(540, 960)): rows, columns, peaks kept, least height. 24 of them,
 * 64 peak slots a pair in this order. */
export type Window = { r0: number, h: number, c0: number, w: number, count: number, least: number }
export const WINDOWS: Window[] = (() => {
  const h = 540, w = 960
  const out: Window[] = [{ r0: 0, h, c0: 0, w, count: 4, least: 0.02 }]
  for (let k = 0; k < 7; k++) out.push({ r0: Math.floor(k * h / 8), h: h / 4, c0: 0, w, count: 3, least: 0.03 })
  for (let k = 0; k < 7; k++) out.push({ r0: 0, h, c0: Math.floor(k * w / 8), w: w / 4, count: 3, least: 0.03 })
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) out.push({ r0: i * h / 4, h: h / 2, c0: j * w / 4, w: w / 2, count: 2, least: 0.04 })
  return out
})()
const SLOT_MINIMUM = WINDOWS.flatMap((w) => Array.from({ length: w.count }, () => w.least))
export const SLOTS = SLOT_MINIMUM.length

/** torch.hann_window(n, periodic=False) by torch's own steps on the host: the cosine in doubles of the float32 argument
 * f32(k) f32(2 pi / (n - 1)), rounded, then times -0.5 plus 0.5 in float32. The card's cosine is another routine: up to
 * about a hundred entries of a length differ by one unit in the last place (class 2, spec 4.3). (pin1) Baked
 * (src/baked.ts, made by tools/bake.ts by these steps: Math.cos is implementation-approximated): a length baked there
 * only. */
export const hann = (n: number) => {
  const t = HANN[n]
  if (!t) throw new RangeError(`no Hann window of length ${n} is baked (tools/bake.ts LENGTHS)`)
  return new Float32Array(t)
}

export type Model = 'identity' | 'translation' | 'similarity'
/** A matrix of full resolution pixels, 9 doubles, row major. */
export type Matrix = number[]
export type Seed = { model: Model, matrix: Matrix }

export const IDENTITY_MATRIX: Matrix = [1, 0, 0, 0, 1, 0, 0, 0, 1]
export const translation = (dx: number, dy: number): Matrix => [1, 0, dx, 0, 1, dy, 0, 0, 1]

const RIGHT = 1919, BOTTOM = 1079
const CORNERS = [[0, 0], [RIGHT, 0], [0, BOTTOM], [RIGHT, BOTTOM]] as const

// Keep the separate roundings at the near and far edges, even for a translation.
const translationShift = (dx: number, dy: number) => {
  const left = 0 + dx, top = 0 + dy
  const right = RIGHT + dx - RIGHT, bottom = BOTTOM + dy - BOTTOM
  return [left, top, right, top, left, bottom, right, bottom]
}

/** tracks._shift: where a motion moves the four screen corners, 8 numbers, in doubles. */
export const shift = (m: Matrix) => {
  if (m[0] === 1 && m[1] === 0 && m[3] === 0 && m[4] === 1 && m[6] === 0 && m[7] === 0 && m[8] === 1) {
    return translationShift(m[2]!, m[5]!)
  }
  const out: number[] = []
  for (const [x, y] of CORNERS) {
    const d = x * m[6]! + y * m[7]! + m[8]!
    out.push((x * m[0]! + y * m[1]! + m[2]!) / d - x, (x * m[3]! + y * m[4]! + m[5]!) / d - y)
  }
  return out
}

const near = (a: number[], b: number[], within: number) => {
  for (let i = 0; i < a.length; i++) if (!(Math.abs(a[i]! - b[i]!) < within)) return false
  return true
}

/** tracks._dedupe: indices to keep, 0 first, then by falling score (equal scores in index order), each no closer than
 * `within` px (the largest corner difference) to one kept before it. */
export const dedupe = (ms: Matrix[], score: number[], within = 0.6) => {
  const shifts = ms.map(shift)
  const keep = [0]
  const order = Array.from({ length: ms.length - 1 }, (_, i) => i + 1).sort((a, b) => score[b]! - score[a]! || a - b)
  for (const k of order) if (!keep.some((j) => near(shifts[k]!, shifts[j]!, within))) keep.push(k)
  return keep
}

/** A pair's 64 slots: (dx, dy, height) in half resolution pixels, float32, in WINDOWS' order. */
export type Slot = [number, number, number]

/** tracks._seeds for one pair from its 64 slots and its zoom (full resolution): the identity, the translations whose
 * height is at least their window's least (2 dx, 2 dy full resolution pixels), deduplicated within 0.6 px and at most
 * 11, then the zoom unless it lies within 0.6 px of one kept. In that order. */
export const seedsOf = (slots: Slot[], zoom: Matrix, most = 12): Seed[] => {
  // There are at most 64 slots. Moving only lower scores keeps ties in slot order.
  const order: number[] = []
  for (let i = 0; i < slots.length; i++) {
    const score = slots[i]![2]
    if (!(score >= SLOT_MINIMUM[i]!)) continue
    let p = order.length
    while (p && slots[order[p - 1]!]![2] < score) {
      order[p] = order[p - 1]!
      p--
    }
    order[p] = i
  }
  const seeds: Seed[] = [{ model: 'identity', matrix: IDENTITY_MATRIX }]
  const shifts = [shift(IDENTITY_MATRIX)]
  for (const i of order) {
    if (seeds.length === most) break
    const dx = 2 * slots[i]![0], dy = 2 * slots[i]![1]
    const delta = translationShift(dx, dy)
    if (shifts.some((s) => near(delta, s, 0.6))) continue
    shifts.push(delta)
    seeds.push({ model: 'translation', matrix: translation(dx, dy) })
  }
  const first = seeds.slice(0, most)
  const z = shift(zoom)
  if (!first.some((_, i) => near(shifts[i]!, z, 0.6))) first.push({ model: 'similarity', matrix: zoom })
  return first
}

/** A moving candidate on the card: (a, b, tx, c, d, ty), its matrix about the frame's centre in units of half the
 * frame's width, the same at every level (spec 4.0). A point (u, v) = ((x - cx) / s, (y - cy) / s) of frame a lies in
 * frame b at (a u + b v + tx, c u + d v + ty); (s, cx, cy) is (960, 959.5, 539.5) at full resolution. */
export type Six = [number, number, number, number, number, number]

export const sixOf = (m: Matrix): Six => {
  const [a, b, x, c, d, y] = m as [number, number, number, number, number, number]
  return [a, b, (x - 959.5 + 959.5 * a + 539.5 * b) / 960, c, d, (y - 539.5 + 959.5 * c + 539.5 * d) / 960].map(f32) as Six
}

export const matrixOf = ([a, b, tx, c, d, ty]: Six): Matrix =>
  [a, b, 960 * tx + 959.5 - 959.5 * a - 539.5 * b, c, d, 960 * ty + 539.5 - 959.5 * c - 539.5 * d, 0, 0, 1]

/** The zoom seed's start: the zoom of scale `k` about the quarter frame's centre followed by the shift (dx, dy) its
 * surface found, in quarter resolution pixels (tracks._zooms: m[:2, 2] += m[:2, :2] @ shift). */
export const zoomStart = (k: number, dx: number, dy: number): Six => [k, 0, k * dx / 240, 0, k, k * dy / 240].map(f32) as Six

/** The first of the largest of the 41 heights (torch.argmax). */
export const best = (heights: number[]) => heights.reduce((b, v, i) => (v > heights[b]! ? i : b), 0)

/** tracks._cover on a table of counts: `table[p]` is how many points have exactly the candidates of the bits of p (bit k:
 * c_k). Greedy from the identity, K - 1 steps, the first of the largest gain each; ended at the first gain whose share
 * is under `least`. The steps (candidate, gain as a count) and the indices kept, ascending. */
export const cover = (table: ArrayLike<number>, k: number, least = LEAST) => {
  let taken = 1
  const steps: [number, number][] = []
  const gains = new Float64Array(k)
  for (let step = 0; step < k - 1; step++) {
    gains.fill(0)
    // Uncovered patterns are exactly the nonempty subsets of the remaining bits.
    // These are whole counts of at most POINTS, so summing in reverse is exact.
    const left = ((1 << k) - 1) & ~taken
    for (let p = left; p; p = (p - 1) & left) {
      const c = table[p]!
      if (!c) continue
      for (let bits = p; bits; bits &= bits - 1) gains[31 - Math.clz32(bits & -bits)]! += c
    }
    let b = 0
    for (let j = 1; j < k; j++) if (gains[j]! > gains[b]!) b = j
    steps.push([b, gains[b]!])
    if (b === 0) {
      while (steps.length < k - 1) steps.push([0, 0])
      break
    }
    taken |= 1 << b
  }
  const end = steps.findIndex(([, g]) => share(g, POINTS) < least)
  const kept = steps.slice(0, end < 0 ? steps.length : end).map(([b]) => b)
  return { steps, keep: [...new Set([0, ...kept])].sort((a, b) => a - b) }
}

/** The pruning's choice (tracks._pairs 416 to 418): the first of least support among the candidates after the
 * identity, when its support (a count) is under LEAST; else undefined. */
export const weakest = (supports: number[]) => {
  let w = 0
  for (let k = 1; k < supports.length; k++) if (w === 0 || supports[k]! < supports[w]!) w = k
  return w && share(supports[w]!, POINTS) < LEAST ? w : undefined
}

/** Whether a pick moves: its first cover step's gain (a count of POINTS) is at least MOVES. */
export const moves = (gain: number) => share(gain, POINTS) >= MOVES

/** torch.quantile's rank of q = 0.995 in a list of n: f32(0.995) (n - 1) in doubles; and the integer form the card uses
 * (exact in 32 bits: 16693330 = 4075 * 4096 + 2130). */
export const rank = (n: number) => {
  const r = f32(0.995) * (n - 1)
  return { rank: r, lo: Math.floor(r), hi: Math.ceil(r) }
}
export const rankInt = (n: number) => {
  const k = n - 1
  const k1 = k >>> 12, k0 = k & 4095
  const c1 = 4075, c0 = 2130
  const t = c1 * k0 + c0 * k1 + ((c0 * k0) >>> 12)
  const lo = c1 * k1 + (t >>> 12)
  return { lo, hi: (t & 4095) === 0 && ((c0 * k0) & 4095) === 0 ? lo : lo + 1 }
}

// a + b rounded once to float32 (a the exact double product of two float32): the double sum s and its exact error e
// (TwoSum) decide the side of a float32 tie, which rounding s a second time would not see
const view = new DataView(new ArrayBuffer(4))
const step32 = (x: number, up: boolean) => {
  if (x === 0) return up ? 1e-45 : -1e-45
  view.setFloat32(0, x)
  view.setInt32(0, view.getInt32(0) + ((x > 0) === up ? 1 : -1))
  return view.getFloat32(0)
}
export const sumToF32 = (a: number, b: number) => {
  const s = a + b
  const bb = s - a
  const e = (a - (s - bb)) + (b - bb)
  const r = f32(s)
  if (e === 0 || r === s) return r
  const other = step32(r, r < s)
  if ((r + other) / 2 !== s) return r
  return e > 0 ? Math.max(r, other) : Math.min(r, other)
}

/** torch.quantile(x, 0.995) from the list's length and its two order statistics (float32): the weight w = f32(rank -
 * lo) and torch's fused lerp, rounded once. */
export const quantile = (n: number, vlo: number, vhi: number) => {
  const { rank: r, lo } = rank(n)
  const w = f32(r - lo)
  const d = f32(vhi - vlo)
  return w < 0.5 ? sumToF32(w * d, vlo) : sumToF32(-d * f32(1 - w), vhi)
}

/** tracks.reach: the sum over the pairs that hold a moving candidate of its largest support (a count, as a float32
 * share), over the number of linked pairs. The shares are float32 and at most 360: their sum in doubles is exact, as
 * math.fsum's. */
export const reachOf = (best: (number | undefined)[]) => {
  let sum = 0
  for (const c of best) if (c !== undefined) sum += share(c, POINTS)
  return sum / best.length
}
