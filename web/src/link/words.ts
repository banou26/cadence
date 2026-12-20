/** (pin1, step 2) The `words` entry of exactOf (src/link/exact.ts), in REPORT mode: the pinned functions of
 * src/wgsl/arithmetic.wgsl run on the card from that very file (with src/wgsl/words.wgsl, one case a thread) on made-up
 * cases, their words compared with the host's exact model (src/link/pinned.ts). What differs is returned beside the
 * check's verdict; it changes nothing (a card whose words differ keeps its analysis; refusing is a later step).
 *
 * The cases, and what a card gives where it is not the model (each family's `why`):
 * - `round`: pmul and padd of drawn operands (round toward zero, up or down differ on about half of them) and of exact
 *   ties (1 + j 2^-12)(1 + k 2^-12) and 1 + 2^-24 + ... (ties away from zero, or to odd, differ there);
 * - `zero`: pin, pin3 and pin4 of nonzero values (a zero that is not +0, as -0, sets their sign bit: the barrier is an
 *   OR, pin1 step 5c);
 * - `fuse`: padd(pmul(a, b), c) with c = -RN(a b) and near it (fused through the barrier: the product's error, not 0),
 *   and prcp, divN (a Newton step fused gives other bits, as they are not correctly rounded), and (step 3) luma16P (a
 *   channel's product fused with the sum after it);
 * - `regroup`: padd(padd(a, b), -a) with b far under a (regrouped or the zero folded: b itself), twoSumP and twoProdP
 *   (their low parts come out 0 or wrong), fmaExact (round to odd needs every low part);
 * - `divide`, `root`, `count`, `place`: divCR (drawn, near midpoints, a zero numerator), pinSqrt, divOdd over the
 *   kernels' divisors (step 3: the transform's window counts too), samplePositionP over the kernels' ends, and (step 3)
 *   wholeP, a whole number made an f32 by its bits: each against its model to the bit;
 * - `fused`: fmaP in mix4P, the map's bilinear read and the region carry, on operands where a
 *   product rounded before its sum gives another word than the fused step. In the mode 'card' (the default) fmaP is
 *   the card's own fma: a word apart here says that this card's own fused step is not a true one. In the mode 'exact'
 *   it is fmaExact: the family then holds the emulation's chains, and the kernels do not use the card's own fma (its
 *   control, cardFma, still runs and is reported apart);
 * - `barrier` (pin1, step 5c): the shapes where a compiler may fold a pinned operation away and so put two barriers next
 *   to each other (a sum's first steps from the literal 0.0, alone and in a loop of 16; x * 1.0; x - 0.0; normal.wgsl's
 *   lanes times 1.0), on operands where the product before, fused into the sum after, gives another word. With the
 *   barrier an OR one barrier stays; a word apart here says that this card's compiler passed even that;
 * - `subnormal` (its own count; WGSL 15.7.2 lets a card flush): pmul with a subnormal result, padd of subnormals, pin
 *   and pinSqrt of a subnormal;
 * - `control` (reported only, not held): a * b + c, (a + b) - a, a / b, sqrt, fma and prod(a, b) + c unpinned, against
 *   each operation rounded alone (a / b and sqrt correctly rounded; fma rounded once).
 * No infinity or NaN is made or given (WGSL's finite math assumption); zeros are compared without their sign. */

import type { Fused } from '../wgsl/arithmetic.ts'

import * as P from './pinned.ts'

const f = Math.fround
const { bitsOf, ofBits } = P

export type Family = 'round' | 'zero' | 'fuse' | 'regroup' | 'divide' | 'root' | 'count' | 'place' | 'fused' | 'barrier' | 'subnormal' | 'control'
export type Case = { op: number, args: number[], family: Family, want: [number, number] }

/** the op codes of src/wgsl/words.wgsl */
export const OP = {
  pmul: 0, padd: 1, pin: 2, pin3: 3, pin4: 4, twoSumP: 5, twoProdP: 6, prcp: 7, divN: 8, divCR: 9, divOdd: 10, pinSqrt: 11,
  fmaExact: 12, samplePositionP: 13, mulAdd: 14, addSub: 15, wholeP: 16, luma16P: 17,
  cubic: 18, rsqrtCR: 19, lossWeight: 20, mulAdd4: 21, mulAdd3: 22,
  bilinear: 23, energy: 24, placeSimilarity: 25, sumSquares: 26, halfP: 27, bilinearMap: 28,
  firstTwo: 29, loopFromZero: 30, timesOne: 31, minusZero: 32, normalLane: 33,
  update: 34, pairedDivision: 35, coordinate: 36, weightedLoss: 37, patchMean: 38, carry: 39,
  plainMulAdd: 100, plainAddSub: 101, cardDiv: 102, cardSqrt: 103, cardFma: 104, prodAdd: 105,
} as const

/** (pin1, step 4) align.wgsl's cubic weights (A = -0.75) at x in [1, 2] and in [0, 1], each operation pinned */
export const cubicFar = (x: number) => P.padd(P.pmul(P.padd(P.pmul(P.padd(P.pmul(-0.75, x), 3.75), x), -6), x), 3)
export const cubicNear = (x: number) => P.padd(P.pmul(P.pmul(P.padd(P.pmul(1.25, x), -2.25), x), x), 1)

/** (pin1, step 5) pairs.wgsl's place under a similarity (x a whole number; 1 / 960 the f32's bits): u, then sx */
export const INV960 = P.ofBits(0x3a888889)
export const placeSimilarity = (x: number, a: number, b: number, tx: number, v: number) => {
  const u = P.pmul(P.padd(P.wholeP(x), -959.5), INV960)
  return [P.padd(P.pmul(960, P.padd(P.padd(P.pmul(a, u), P.pmul(b, v)), tx)), 959.5), u] as [number, number]
}
/** (pin1, step 5b) a fused step: fmaP of arithmetic.wgsl as the model knows it (one rounding, fmaExact's value), or, for
 * an imagined card that splits its fma, a product and a sum each rounded */
export type Step = (a: number, b: number, c: number) => number
export const FUSED_STEP: Step = P.fmaExact
export const SPLIT_STEP: Step = (a, b, c) => P.padd(P.pmul(a, b), c)
/** (pin1, step 5b) mix4P's chain (the first corner's product, then three fused steps) on biP's weights at (ix, iy) of a
 * 1920 x 1080 frame, the fourth corner the first's value (words.wgsl op 23): its value and the south-east weight */
export const mix4Chain = (step: Step, ix: number, iy: number, nw: number, ne: number, sw: number): [number, number] => {
  const w = P.biP(ix, iy, 1920, 1080)
  return [step(nw, w.se, step(sw, w.sw, step(ne, w.ne, P.pmul(nw, w.nw)))), w.se]
}
/** (pin1, step 5b) maps.wgsl's bilinear chain at (ix, iy), as maps.wgsl writes it (each weight a product of differences
 * from the floors, the value times it, then three fused steps), the fourth corner minus the first (words.wgsl op 28):
 * its value and the sum after the second fused step */
export const mapsChain = (step: Step, ix: number, iy: number, v00: number, v01: number, v10: number): [number, number] => {
  const fx = Math.floor(ix), fy = Math.floor(iy)
  const west = P.padd(P.padd(fx, 1), -ix), east = P.padd(ix, -fx), north = P.padd(P.padd(fy, 1), -iy), south = P.padd(iy, -fy)
  const two = step(v10, P.pmul(west, south), step(v01, P.pmul(east, north), P.pmul(v00, P.pmul(west, north))))
  return [step(-v00, P.pmul(east, south), two), two]
}

/** (pin1, step 5c) the family `barrier` (words.wgsl ops 29 to 33), each shape's two words: as the model rounds them
 * (each operation alone, in order), or (`passed`) as a card gives them whose compiler folds the operation between two
 * barriers, cancels the two and fuses the product before into the sum after (one rounding, fmaExact's value) */
export const barrierShape = (op: number, x: number[], passed = false): [number, number] => {
  // (op 33's e is the sums' lanes y and w, which give no word)
  const [a = 0, b = 0, c = 0, d = 0] = x
  const fold = (p: number, q: number, s: number, folded: number) => (passed ? P.fmaExact(p, q, s) : folded)
  switch (op) {
    // (a) a sum's two first steps from the literal 0.0
    case OP.firstTwo: return [fold(a, a, P.pmul(b, b), P.padd(P.padd(0, P.pmul(a, a)), P.pmul(b, b))), 0]
    // (b) the same in a loop of 16 (pairs.wgsl decisive's), over a, b, c, d in turn
    case OP.loopFromZero: {
      const v = [a, b, c, d]
      let s = fold(a, a, P.pmul(b, b), P.padd(P.padd(0, P.pmul(a, a)), P.pmul(b, b)))
      for (let p = 2; p < 16; p++) s = P.padd(s, P.pmul(v[p % 4]!, v[p % 4]!))
      return [s, 0]
    }
    // (c) a product times the literal 1.0, then a sum; (d) a product plus the literal -0.0, then a sum
    case OP.timesOne: return [fold(a, b, c, P.padd(P.pmul(P.pmul(a, b), 1), c)), 0]
    case OP.minusZero: return [fold(a, b, c, P.padd(P.padd(P.pmul(a, b), -0), c)), 0]
    // (e) normal.wgsl addTranslation's first line, x = a, y = b, w = c, the sums (d, e, d, e): its lanes z and x
    case OP.normalLane: { const t = P.pmul(a, c); return [fold(a, c, d, P.padd(d, P.pmul(t, 1))), P.padd(d, P.pmul(t, a))] }
    default: throw new Error(`no barrier op ${op}`)
  }
}

/** (pin1, step 5c) what the family `barrier` says, `apart` of `cases` differing */
export const barrierSays = (cases: number, apart: number) =>
  apart === 0
    ? `no barrier was passed on the ${cases} cases where a compiler may fold an operation between two`
    : `this card's compiler passed the barrier where an operation between two is folded (${apart} of ${cases} cases apart)`

const half16 = new DataView(new ArrayBuffer(2))
/** (pin1, step 5) halfP: an f32 in [0, 65504] to half precision bits, to nearest even (as a word: an f32 of those bits) */
export const halfWord = (x: number) => { half16.setFloat16(0, x); return P.ofBits(half16.getUint16(0)) }

const NAMES = Object.fromEntries(Object.entries(OP).map(([k, v]) => [v, k])) as Record<number, string>

/** the model's two words of a case (as f32 values; a second word 0 where the op gives one) */
export const modelOf = (op: number, x: number[]): [number, number] => {
  const [a = 0, b = 0, c = 0, d = 0, e = 0] = x
  switch (op) {
    case OP.pmul: return [P.pmul(a, b), 0]
    case OP.padd: return [P.padd(a, b), 0]
    case OP.pin: return [a, 0]
    case OP.pin3: return [a, c]
    case OP.pin4: return [b, d]
    case OP.twoSumP: { const t = P.twoSumP(a, b); return [t.hi, t.lo] }
    case OP.twoProdP: { const t = P.twoProdP(a, b); return [t.hi, t.lo] }
    case OP.prcp: return [P.prcp(a), 0]
    case OP.divN: return [P.divN(a, b), 0]
    case OP.divCR: return [P.divCR(a, b), 0]
    case OP.divOdd: return [P.divOdd(a, bitsOf(b)), 0]
    case OP.pinSqrt: return [P.pinSqrt(a), 0]
    case OP.fmaExact: return [P.fmaExact(a, b, c), 0]
    case OP.samplePositionP: return [P.samplePositionP(bitsOf(a) | 0, b, c, d, e), 0]
    case OP.mulAdd: return [P.padd(P.pmul(a, b), c), 0]
    case OP.addSub: return [P.padd(P.padd(a, b), -a), 0]
    case OP.wholeP: return [P.wholeP(bitsOf(a)), 0]
    case OP.luma16P: return [P.luma16P(bitsOf(a), bitsOf(b), [c, d, e]), 0]
    case OP.cubic: return [cubicFar(a), cubicNear(b)]
    case OP.rsqrtCR: return [P.divCR(1, P.pinSqrt(a)), 0]
    case OP.lossWeight: { const g = P.padd(1, P.pmul(a, a)); return [P.divCR(1, P.pmul(g, g)), g] }
    case OP.mulAdd4: return [P.padd(b, P.pmul(e, b)), P.padd(d, P.pmul(e, d))]
    case OP.mulAdd3: return [P.padd(a, P.pmul(a, d)), P.padd(c, P.pmul(c, d))]
    case OP.bilinear: case OP.carry: { const w = P.biP(a, b, 1920, 1080); return [P.mix4P(w, c, d, e, c), w.se] }
    case OP.energy: { const q = P.pmul(a, b); return [P.divCR(P.pmul(a, a), P.padd(1, P.pmul(q, q))), q] }
    case OP.placeSimilarity: return placeSimilarity(bitsOf(a), b, c, d, e)
    case OP.sumSquares: { const dd = P.padd(a, -b); return [P.padd(c, P.pmul(dd, dd)), dd] }
    case OP.halfP: return [halfWord(a), 0]
    case OP.bilinearMap: return mapsChain(FUSED_STEP, a, b, c, d, e)
    case OP.firstTwo: case OP.loopFromZero: case OP.timesOne: case OP.minusZero: case OP.normalLane: return barrierShape(op, x)
    case OP.update: {
      const q = P.dfAdd(P.dfMul(P.df(a, b), P.df(c, d)), P.df(e))
      return [q.hi, q.lo]
    }
    case OP.pairedDivision: {
      const q = P.dfDiv(P.df(a, b), P.df(c, d))
      return [q.hi, q.lo]
    }
    case OP.coordinate: {
      const q = P.dfDiv(P.dfMulF(P.df(a, b), 2), P.df(c), d)
      const grid = P.dfAdd(q, P.df(-1)).hi
      return [grid, P.pmul(P.pmul(P.padd(grid, 1), 0.5), c)]
    }
    case OP.weightedLoss: {
      const r = P.padd(P.padd(a, b), -c), q = P.pmul(r, d), g = P.padd(1, P.pmul(q, q))
      return [r, P.divCR(e, P.pmul(g, g))]
    }
    case OP.patchMean: {
      const mean = (s: number, v: number) => {
        for (let i = 0; i < 8; i++) s = P.padd(s, v)
        return P.divOdd(s, 9)
      }
      return [mean(a, b), mean(c, d)]
    }
    case OP.plainMulAdd: return [P.padd(P.pmul(a, b), c), 0]
    case OP.plainAddSub: return [P.padd(P.padd(a, b), -a), 0]
    case OP.cardDiv: return [f(a / b), 0]
    case OP.cardSqrt: return [f(Math.sqrt(a)), 0]
    case OP.cardFma: return [P.fmaRef(a, b, c), 0]
    case OP.prodAdd: return [P.padd(P.pmul(a, b), c), 0]
    default: throw new Error(`no op ${op}`)
  }
}

/** a seeded generator of u32 words (xorshift32), so every device gets the same cases */
const generator = (seed: number) => {
  let s = seed >>> 0 || 1
  return () => {
    s ^= s << 13; s >>>= 0
    s ^= s >>> 17
    s ^= s << 5; s >>>= 0
    return s
  }
}

let made: Case[] | undefined

/** The cases (about 4,096), made once a worker. */
export const wordCases = (): Case[] => (made ??= buildCases())

/** The cases made again (a test's question: the host's time to make them, the first visit's share). */
export const buildCases = (): Case[] => {
  const next = generator(20261220)
  const r = (lo: number, hi: number, signed = true) => {
    const e = lo + (next() % (hi - lo + 1))
    return ofBits((((signed ? next() & 0x80000000 : 0) | ((e + 127) << 23) | (next() & 0x7fffff)) >>> 0))
  }
  const out: Case[] = []
  const add = (op: number, family: Family, ...args: number[]) => out.push({ op, args, family, want: modelOf(op, args) })
  // round
  for (let k = 0; k < 224; k++) add(OP.pmul, 'round', r(-40, 40), r(-40, 40))
  for (let k = 0; k < 32; k++) add(OP.pmul, 'round', f(1 + (1 + (next() % 2047)) * 2 ** -12), f(1 + (1 + (next() % 2047)) * 2 ** -12))
  for (let k = 0; k < 224; k++) { const a = r(-40, 40); add(OP.padd, 'round', a, r(-40, 40)) }
  for (let k = 0; k < 32; k++) { const a = ofBits((0x3f800000 | (next() & 0x7fffff)) >>> 0); add(OP.padd, 'round', a, (next() & 1 ? 1 : -1) * 2 ** -24) }
  // zero
  for (const v of [1, -1, 0.5, 3, f(0.1), 2 ** -126, f(2 ** 127 * 1.5), -(2 ** -100)]) add(OP.pin, 'zero', v)
  for (let k = 0; k < 8; k++) add(OP.pin3, 'zero', r(-20, 20), r(-20, 20), r(-20, 20))
  for (let k = 0; k < 8; k++) add(OP.pin4, 'zero', r(-20, 20), r(-20, 20), r(-20, 20), r(-20, 20))
  // fuse
  for (let k = 0; k < 256; k++) {
    const a = r(-30, 30), b = r(-30, 30), p = P.pmul(a, b)
    add(OP.mulAdd, 'fuse', a, b, k % 2 ? -p : -ofBits(bitsOf(p) + (next() % 5) - 2))
  }
  for (let k = 0; k < 224; k++) add(OP.prcp, 'fuse', r(-60, 60))
  for (const m of [1.0014485120773315, f(1 + 2 ** -23), f(2 - 2 ** -23), 1.5]) for (const e of [-125, 0, 125]) add(OP.prcp, 'fuse', f(m * P.twoTo(e)))
  for (let k = 0; k < 128; k++) add(OP.divN, 'fuse', r(-30, 30), r(-30, 30))
  // regroup
  for (let k = 0; k < 128; k++) { const a = r(-20, 20); add(OP.addSub, 'regroup', a, f(r(-60, -30) * Math.abs(a))) }
  for (let k = 0; k < 256; k++) { const a = r(-40, 40); add(OP.twoSumP, 'regroup', a, f(r(-40, 0) * Math.abs(a))) }
  for (let k = 0; k < 256; k++) add(OP.twoProdP, 'regroup', r(-40, 40), r(-40, 40))
  for (let k = 0; k < 192; k++) {
    const a = r(-25, 25), b = r(-25, 25), p = P.pmul(a, b)
    add(OP.fmaExact, 'regroup', a, b, k % 3 === 0 ? -p : k % 3 === 1 ? f(r(-25, 25) * Math.abs(p)) : -ofBits((bitsOf(p) & 0xffffff00) >>> 0))
  }
  // fmaExact on double rounding cases: a = 1 + x, b = (1 - x) 2^s, c of odd significand, a b + c just under a midpoint
  for (let k = 0; k < 64; k++) {
    const j = 1 + (next() % 361), s = (next() % 41) - 20, x = j * 2 ** -23
    add(OP.fmaExact, 'regroup', f(1 + x), f((1 - x) * P.twoTo(s)), ofBits((((s + 24 + 127) << 23) | ((next() & 0x7ffffe) | 1)) >>> 0))
  }
  // Draw all 384 to preserve the other inputs. Reserve 20 slots for the barrier and 24 for the links.
  for (let k = 0; k < 384; k++) { const a = r(-64, 63), b = r(-64, 63); if (k < 340) add(OP.divCR, 'divide', a, b) }
  // near a midpoint, as tools/pinned-proofs.ts makes them, here in doubles (every product under 2^48, exact): b odd,
  // a 2^24 = (2Q + 1) b + d with d = +-1, so a / b lies 1 / (2 b) ulp from a midpoint
  const M = 0x1000000
  const mulMod = (x: number, y: number) => (x * y) % M
  for (let k = 0; k < 120; k++) {
    const b = (next() & 0x7fffff) | 0x800001
    let inv = b
    for (let t = 0; t < 5; t++) inv = mulMod(inv, (M + 2 - mulMod(b, inv)) % M)
    const d = k % 2 ? 1 : -1
    const q2 = mulMod((M - d) % M, inv) + M
    const a = (q2 * b + d) / M
    if (Number.isInteger(a) && a >= 2 ** 23 && a < 2 ** 24) add(OP.divCR, 'divide', (k % 4 < 2 ? 1 : -1) * a * 2 ** -20, b * 2 ** -23)
  }
  // the two pairs of 10^7 near a midpoint whose q1 lies an ulp above (divCR's downward move; the review of 7a9e771)
  for (const [a, b] of [[0xb94be14f, 0x315529cb], [0xcba2fa37, 0xc831f4db]]) add(OP.divCR, 'divide', ofBits(a!), ofBits(b!))
  for (const b of [1, -3, f(0.1), 2 ** -126, f(2 ** 126 * 1.5)]) add(OP.divCR, 'divide', 0, b)
  // count: divOdd over the kernels' divisors (their odd parts and some powers of two)
  for (const n of [1, 2, 3, 4, 6, 9, 5, 12, 25, 45, 60, 81, 257, 32400, 63, 49]) {
    for (let k = 0; k < 16; k++) add(OP.divOdd, 'count', r(-30, 30), ofBits(n))
  }
  // root
  for (let k = 0; k < 224; k++) add(OP.pinSqrt, 'root', r(-126, 127, false))
  for (const v of [1, 2, 4, f(2 - 2 ** -23), f(4 - 2 ** -21), 2 ** -126, f(2 ** 127 * (2 - 2 ** -23)), 0]) add(OP.pinSqrt, 'root', v)
  // place: samplePositionP on the kernels' ends
  for (const end of [1919, 1079, 959, 539]) {
    for (let k = 0; k < 48; k++) {
      const i = next() % (end + 1)
      const dx = k === 0 ? 0 : k === 1 ? 0.25 : r(-20, 8), dy = k % 3 === 0 ? 0 : r(-40, -2)
      add(OP.samplePositionP, 'place', ofBits(i), dx, dy, end, f(1 / end))
    }
  }
  // subnormal
  for (let k = 0; k < 24; k++) add(OP.pmul, 'subnormal', r(-80, -64), r(-80, -64))
  for (let k = 0; k < 24; k++) add(OP.padd, 'subnormal', ofBits(1 + (next() & 0x3fffff)), ofBits(1 + (next() & 0x3fffff)))
  for (let k = 0; k < 8; k++) add(OP.pin, 'subnormal', ofBits(1 + (next() & 0x7fffff)))
  for (let k = 0; k < 24; k++) add(OP.pinSqrt, 'subnormal', ofBits(1 + (next() & 0x7fffff)))
  // control
  for (let k = 0; k < 64; k++) { const a = r(-25, 25), b = r(-25, 25); add(OP.plainMulAdd, 'control', a, b, -P.pmul(a, b)) }
  for (let k = 0; k < 64; k++) { const a = r(-20, 20); add(OP.plainAddSub, 'control', a, f(r(-60, -30) * Math.abs(a))) }
  for (let k = 0; k < 64; k++) add(OP.cardDiv, 'control', r(-30, 30), r(-30, 30))
  for (let k = 0; k < 64; k++) add(OP.cardSqrt, 'control', r(-60, 60, false))
  for (let k = 0; k < 64; k++) { const a = r(-25, 25), b = r(-25, 25); add(OP.cardFma, 'control', a, b, -P.pmul(a, b)) }
  for (let k = 0; k < 64; k++) { const a = r(-25, 25), b = r(-25, 25); add(OP.prodAdd, 'control', a, b, -P.pmul(a, b)) }
  // (pin1, step 3) last, so that every case before is drawn as before. luma16P: its products and sums, fused or regrouped, give other bits; the channels as two words (green
  // under 0x7f80, so that the word read as an f32 is finite), the weights drawn and the BT.709 row of the 16 bit read
  for (let k = 0; k < 96; k++) {
    const g = k === 0 ? 0x7f7f : next() % 0x7f80, rg = ((k === 0 ? 0xffff : next() & 0xffff) | (g << 16)) >>> 0
    const w = k % 2 ? [r(-20, -14, false), r(-20, -14, false), r(-20, -14, false)] : [0.2126, 0.7152, 0.0722].map((x) => f(f(x) * f(1 / 65535)))
    add(OP.luma16P, 'fuse', ofBits(rg), ofBits(k === 0 ? 0xffff : next() & 0xffff), ...w)
  }
  // (pin1, step 3) the counts of the transform's windows (h w: 2^8 2025, 2^6 2025) and of an 8 x 8 window of maps.wgsl
  for (const n of [518400, 129600, 64]) {
    for (let k = 0; k < 16; k++) add(OP.divOdd, 'count', r(-30, 30), ofBits(n))
  }
  // (pin1, step 3) wholeP: whole numbers made f32 by bits, every 16 bit channel's range and up to 2^23 - 1
  for (const n of [0, 1, 2, 255, 256, 65535, 65536, 0x7fffff]) add(OP.wholeP, 'count', ofBits(n))
  for (let k = 0; k < 56; k++) add(OP.wholeP, 'count', ofBits(k % 2 ? next() & 0xffff : next() & 0x7fffff))
  // (pin1 step 4, step 3's verifier P7) divOdd by counts whose odd part is near its bound of 2^16: a card or a text that
  // keeps one factor 2 in the odd part gives other words here (the kernels' divisors cannot show it)
  for (const n of [2 * 65535, 4 * 65535, 16 * 49999, 2 * 40001]) {
    for (let k = 0; k < 16; k++) add(OP.divOdd, 'count', r(-30, 30), ofBits(n))
  }
  // (pin1, step 4) the combinations align.wgsl and normal.wgsl make of the named functions: the cubic weights (a product
  // fused with the sum after it, or a step regrouped, moves them; t with full bits, and t as a place's bits below its
  // integer), 1 / sqrt as divCR of pinSqrt (the solve's scaling), the loss weight 1 / (1 + q^2)^2, and the normal
  // equations' sums of products in pin4 and the bicubic taps' in pin3 (fused lane by lane, they give other words)
  for (let k = 0; k < 48; k++) {
    const t = k % 2 ? ofBits((0x3f800000 | (next() & 0x7fffff)) >>> 0) - 1 : f(f(1 + (next() % 959) + (next() & 0xffffff) / 2 ** 24) % 1)
    add(OP.cubic, 'fuse', k % 4 < 2 ? P.padd(t, 1) : P.padd(2, -t), t)
  }
  for (let k = 0; k < 32; k++) add(OP.rsqrtCR, 'root', r(-60, 60, false))
  for (let k = 0; k < 32; k++) add(OP.lossWeight, 'divide', r(-10, 6))
  for (let k = 0; k < 32; k++) add(OP.mulAdd4, 'fuse', r(-20, 20), r(-20, 20), r(-20, 20), r(-20, 20), r(-20, 0))
  for (let k = 0; k < 16; k++) add(OP.mulAdd3, 'fuse', r(-20, 20), r(-20, 20), r(-20, 20), r(-20, 0))
  // (pin1, step 5) the combinations pairs.wgsl, identity.wgsl and interval.wgsl make of the named functions, in the 22
  // cases left under 4,096: the bilinear read biP and mix4P (a split fma, or a weight fused, gives other words; half
  // precision corners and full ones), the energy r^2 / (1 + q^2) (a card's own division or a fused 1 + q^2), the place
  // under a similarity (products fused with the sums after them), a sum of squares, and halfP (subnormal and normal halves)
  // (pin1, step 5b) the first 8 cases of `fused`: fmaP as the kernels use it, mix4P's chain (4, op 23:
  // pairs.wgsl and interval.wgsl) and maps.wgsl's bilinear chain (4, op 28), each drawn until a product rounded before
  // its sum gives another word than the fused step (so all 8 tell a split fma apart). They are drawn from a generator of
  // their own, and the 56 words the step 5 cases drew here are drawn and dropped, so that every case after them is
  // drawn as before.
  const until = (make: () => number[], apart: (x: number[]) => boolean) => { for (;;) { const x = make(); if (apart(x)) return x } }
  {
    const own = generator(20261235)
    const at = (n: number) => f((own() % n) + (own() & 0xffffff) / 2 ** 24)
    const draw = (step: (s: Step, x: number[]) => [number, number], make: () => number[]) =>
      until(make, (x) => step(FUSED_STEP, x)[0] !== step(SPLIT_STEP, x)[0])
    for (let k = 0; k < 4; k++) {
      // half precision corners (a frame's luma) and full ones (the means of pairs.wgsl)
      const corner = () => (k % 2 ? ofBits((0x3f000000 | (own() & 0x7fffff)) >>> 0) : f((own() % 0x3c01) * 2 ** -14))
      add(OP.bilinear, 'fused', ...draw((st, [a = 0, b = 0, c = 0, d = 0, e = 0]) => mix4Chain(st, a, b, c, d, e), () => [at(959), at(539), corner(), corner(), corner()]))
    }
    for (let k = 0; k < 4; k++) {
      // a high-passed map's values: signed, full significands (maps.wgsl's zoom reads one of 480 x 270)
      const value = () => ofBits(((own() & 0x80000000) | ((115 + (own() % 11)) << 23) | (own() & 0x7fffff)) >>> 0)
      add(OP.bilinearMap, 'fused', ...draw((st, [a = 0, b = 0, c = 0, d = 0, e = 0]) => mapsChain(st, a, b, c, d, e), () => [at(479), at(269), value(), value(), value()]))
    }
    for (let k = 0; k < 56; k++) next()
  }
  // the energy and the sum of squares drawn until the fused form gives another word (most draws do not: a fused 1 + q^2
  // or c + d^2 moves the last bit only where d^2's rounding crosses one of the sum's)
  for (let k = 0; k < 6; k++) {
    add(OP.energy, 'divide', ...until(() => [r(-12, -3, false), r(5, 7, false)], ([a = 0, b = 0]) => {
      const q = P.pmul(a, b)
      return P.divCR(P.pmul(a, a), P.padd(1, P.pmul(q, q))) !== P.divCR(P.pmul(a, a), P.fmaRef(q, q, 1))
    }))
  }
  for (let k = 0; k < 4; k++) add(OP.placeSimilarity, 'fuse', ofBits(next() % 1920), f(1 + r(-8, -5)), r(-10, -6), r(-12, -7), f(r(-1, -1) - 0.25))
  for (let k = 0; k < 2; k++) {
    add(OP.sumSquares, 'fuse', ...until(() => [r(-2, -1, false), r(-4, -3, false), r(-6, -2, false)], ([a = 0, b = 0, c = 0]) => {
      const d = P.padd(a, -b)
      return P.padd(c, P.pmul(d, d)) !== P.fmaRef(d, d, c)
    }))
  }
  add(OP.halfP, 'round', ofBits((0x33000000 | (next() & 0x7fffff)) >>> 0))
  add(OP.halfP, 'round', r(-6, -1, false))
  // (pin1, step 5c) the family `barrier`, from a generator of its own: 4 cases a shape, each drawn until a card
  // that passes the barrier there gives another first word than the model
  {
    const own = generator(20261236)
    const g = (lo: number, hi: number, signed = true) =>
      ofBits((((signed ? own() & 0x80000000 : 0) | ((lo + (own() % (hi - lo + 1)) + 127) << 23) | (own() & 0x7fffff)) >>> 0))
    /** a, b of a product, c of the product's size (its exponent, a drawn sign and significand) */
    const product = () => { const a = g(-4, 1), b = g(-4, 1); return [a, b, ofBits(((bitsOf(g(-2, 2)) & 0x807fffff) | (bitsOf(P.pmul(a, b)) & 0x7f800000)) >>> 0)] }
    const shapes: [number, () => number[]][] = [
      [OP.firstTwo, () => [g(-8, -7), g(-8, -7)]],
      [OP.loopFromZero, () => [g(-8, -7), g(-8, -7), g(-8, -7), g(-8, -7)]],
      [OP.timesOne, product],
      [OP.minusZero, product],
      [OP.normalLane, () => [g(-9, -3), g(-9, -3), g(-3, -1, false), g(-12, -4), g(-12, -4)]],
    ]
    for (const [op, make] of shapes) {
      for (let k = 0; k < 4; k++) add(op, 'barrier', ...until(make, (x) => barrierShape(op, x)[0] !== barrierShape(op, x, true)[0]))
    }
  }
  for (const last of [1919, 1079, 239, 134]) {
    const a = r(-4, 6), b = P.pmul(a, r(-28, -26)), c = r(-2, 4), d = P.pmul(c, r(-28, -26))
    add(OP.update, 'regroup', a, b, c, d, r(-4, 6))
    add(OP.pairedDivision, 'divide', a, b, c, d)
    const x = f(last * (0.5 + r(-4, -3)))
    add(OP.coordinate, 'place', x, P.pmul(x, r(-28, -26)), last, f(1 / last))
    add(OP.weightedLoss, 'divide', r(-2, -1, false), r(-11, -7), r(-2, -1, false), r(2, 6, false), r(-8, -1, false))
    add(OP.patchMean, 'count', r(-1, -1, false), r(-24, -20, false), r(-16, -8, false), r(-2, -1, false))
    // Fractions in [0, 1) make the carry's weights exactly those of biP at this position.
    add(OP.carry, 'fused', ...until(() => Array.from({ length: 5 }, () => r(-4, -1, false)), (values) => {
      const [x0, y0, nw, ne, sw] = values as [number, number, number, number, number]
      return mix4Chain(FUSED_STEP, x0, y0, nw, ne, sw)[0] !== mix4Chain(SPLIT_STEP, x0, y0, nw, ne, sw)[0]
    }))
  }
  return out
}

/** the cases as words.wgsl reads them: 8 u32 a case */
export const caseWords = (cases: Case[]) => {
  const out = new Uint32Array(8 * cases.length)
  cases.forEach((c, i) => {
    out[8 * i] = c.op
    c.args.forEach((v, k) => { out[8 * i + 1 + k] = bitsOf(v) })
  })
  return out
}

/** what the words entry reports: how many words differ from the model (the held families), how many of the subnormal
 * family and of the controls, and the first few with their cases */
export type WordsReport = {
  ran: boolean, cases: number, differ: number, subnormal: number, controls: number, families: Partial<Record<Family, number>>,
  /** the controls that differ, by op */
  controlOps: Record<string, number>, first: string[], why?: string,
  /** (pin1, step 5b) the family `fused` in the session's mode: its cases, how many differ, and what that says */
  fused: { mode: Fused, cases: number, apart: number, says: string },
  /** (pin1, step 5c) the family `barrier`: its cases, how many differ, and what that says */
  barrier: { cases: number, apart: number, says: string },
}

/** (pin1, step 5b) what the family `fused` says in a mode, `apart` of `cases` differing */
export const fusedSays = (mode: Fused, cases: number, apart: number) =>
  mode === 'card'
    ? apart === 0 ? `this card's own fused step is a true one on the ${cases} cases` : `this card's own fused step is not a true one (${apart} of ${cases} cases apart)`
    : apart === 0 ? `the fused step is emulated (fmaExact): the kernels do not use the card's own fma (its control is reported apart)` : `the emulated fused step is not the model's (${apart} of ${cases} cases apart)`

const sameWord = (got: number, want: number) => got === want || ((got & 0x7fffffff) === 0 && (want & 0x7fffffff) === 0)

/** the card's words (2 u32 a case) against the model, in the mode of the switch the words were compiled in */
export const wordsReport = (cases: Case[], got: Uint32Array, mode: Fused = 'card'): WordsReport => {
  let differ = 0, subnormal = 0, controls = 0
  const families: Partial<Record<Family, number>> = {}
  const controlOps: Record<string, number> = {}
  const first: string[] = []
  cases.forEach((c, i) => {
    const w0 = bitsOf(c.want[0]), w1 = bitsOf(c.want[1])
    if (sameWord(got[2 * i]!, w0) && sameWord(got[2 * i + 1]!, w1)) return
    families[c.family] = (families[c.family] ?? 0) + 1
    if (c.family === 'control') {
      controls++
      controlOps[NAMES[c.op]!] = (controlOps[NAMES[c.op]!] ?? 0) + 1
      return
    }
    if (c.family === 'subnormal') subnormal++
    else differ++
    if (first.length < 6) {
      const hex = (u: number) => `0x${(u >>> 0).toString(16).padStart(8, '0')}`
      first.push(`${c.family} ${NAMES[c.op]}(${c.args.map((v) => hex(bitsOf(v))).join(', ')}): ${hex(got[2 * i]!)} ${hex(got[2 * i + 1]!)}, not ${hex(w0)} ${hex(w1)}`)
    }
  })
  const fusedCases = cases.filter((c) => c.family === 'fused').length, apart = families.fused ?? 0
  const barrierCases = cases.filter((c) => c.family === 'barrier').length, passed = families.barrier ?? 0
  return { ran: true, cases: cases.length, differ, subnormal, controls, families, controlOps, first, fused: { mode, cases: fusedCases, apart, says: fusedSays(mode, fusedCases, apart) },
    barrier: { cases: barrierCases, apart: passed, says: barrierSays(barrierCases, passed) } }
}
