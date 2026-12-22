// pin1, step 2: the cases of the proofs of the pinned functions (harness/pinned-model.ts): seeded generators, the cases
// made near a midpoint, the kernels' divisors, and the references the model is held to beside Math.fround. Used by
// tools/pinned-proofs.ts (the whole proofs) and tests/pinned-model.test.ts (their quick forms).
import * as P from '../harness/pinned-model.ts'

const f = Math.fround
const { bitsOf, ofBits } = P

/** A seeded generator of u32 words (xorshift128), so a chunk run again draws the same cases. */
export const words32 = (seed: number) => {
  let x = (seed ^ 0x9e3779b9) >>> 0 || 1, y = 362436069, z = 521288629, w = Math.imul(seed, 2654435761) >>> 0 || 88675123
  const next = () => {
    const t = (x ^ (x << 11)) >>> 0
    x = y; y = z; z = w
    w = (w ^ (w >>> 19) ^ t ^ (t >>> 8)) >>> 0
    return w
  }
  for (let i = 0; i < 8; i++) next()
  return next
}

/** A random f32 of unbiased exponent in [lo, hi] (normal), 23 random bits, either sign. */
export const randomF32 = (next: () => number, lo: number, hi: number, signed = true) => {
  const e = lo + (next() % (hi - lo + 1))
  const sign = signed ? next() & 0x80000000 : 0
  return ofBits((sign | ((e + 127) << 23) | (next() & 0x7fffff)) >>> 0)
}

/** f32 values as the words compare them: zeros equal whatever their sign (WGSL 15.7.2 lets a card ignore it), NaN
 * equal to NaN. */
export const same = (a: number, b: number) => a === b || (Number.isNaN(a) && Number.isNaN(b))
/** bit-equal, NaN to NaN */
export const sameBits = (a: number, b: number) => (Number.isNaN(a) && Number.isNaN(b)) || bitsOf(a) === bitsOf(b)

/** What divCR promises: a / b rounded to nearest at f32's precision as if the exponent had no bound, then a result
 * under 2^-126 flushed to a zero of its sign; a subnormal operand is taken as a zero (divCR reads the bits of normal
 * numbers). Above the range: an infinity. (IEEE differs only for quotients under 2^-126: it rounds them on the
 * subnormal grid, so a quotient in [2^-126 - 2^-150, 2^-126) is 2^-126 there and a zero here.) */
export const divExpected = (a: number, b: number) => {
  const flush = (x: number) => (x !== 0 && Math.abs(x) < 2 ** -126 ? (x < 0 ? -0 : 0) : x)
  const x = flush(a), y = flush(b)
  const q = x / y
  if (!Number.isFinite(q) || q === 0 || Math.abs(q) >= 2 ** -126) return f(q)
  // the double quotient scaled by 2^64 (exact) is rounded at 24 bits with no subnormal grid
  return flush(f(q * 2 ** 64) * 2 ** -64)
}

/** The ulp of the binade of an exact positive value x (2^-149 under 2^-126). */
export const ulpOf = (x: number) => {
  let e = Math.floor(Math.log2(x))
  if (P.twoTo(e) > x) e--
  if (P.twoTo(e + 1) <= x) e++
  return P.twoTo(Math.max(e, -126) - 23)
}

/** The odd parts of every whole count the kernels divide by (pin1 plan, "Means of whole counts"): maps.wgsl 54,
 * gate.wgsl 652 and small.wgsl 192 (9 x 9 windows clipped: rows and columns 1 to 9), maps.wgsl 70, pairs.wgsl 87 to
 * 88 and vote.wgsl 167 (3 x 3 windows clipped), small.wgsl's constants (5, 257, 9, 12, 45, 60), and fft.wgsl 201's
 * h w = 135 x 240 (odd part 2025, which the plan gives to divCR). */
export const DIVISORS = (() => {
  const odd = (n: number) => { while (n % 2 === 0) n /= 2; return n }
  const s = new Set<number>()
  for (let r = 1; r <= 9; r++) for (let c = 1; c <= 9; c++) s.add(odd(r * c))
  for (const n of [5, 257, 9, 12, 45, 60, 135 * 240]) s.add(odd(n))
  return [...s].sort((a, b) => a - b)
})()

/** A pair a / b whose exact quotient lies d / (2 b) ulp from a midpoint between two f32 (b's significand odd, d odd):
 * with b and a integers of 24 bits, a 2^24 = (2Q + 1) b + d for a quotient in [1, 2) (2Q + 1 in [2^24, 2^25)) and
 * a 2^25 = (2Q + 1) b + d in [1/2, 1) (2Q + 1 in [2^24, 2^25) again). Exponents in [-30, 30], signs drawn. Undefined
 * when a falls outside 24 bits or 2Q + 1 outside its range. */
export const nearMidpoint = (next: () => number, d: number): [number, number] | undefined => {
  const b = BigInt((next() & 0x7fffff) | 0x800001)
  const low = (next() & 1) === 1
  const M = low ? 1n << 25n : 1n << 24n
  let inv = b
  for (let i = 0; i < 6; i++) inv = (inv * (2n - b * inv)) % M
  inv = ((inv % M) + M) % M
  const D = BigInt(d)
  const r = (((-D * inv) % M) + M) % M
  const odd = low ? r : r + M
  if (odd < 1n << 24n || odd >= 1n << 25n) return undefined
  const num = odd * b + D
  if (num % M !== 0n) return undefined
  const a = num / M
  if (a < 0x800000n || a > 0xffffffn) return undefined
  const ea = (next() % 61) - 30, eb = (next() % 61) - 30
  const A = Number(a) * P.twoTo(ea - 23), B = Number(b) * P.twoTo(eb - 23)
  return [next() & 1 ? -A : A, next() & 1 ? -B : B]
}

/** samplePosition of arithmetic.wgsl on an exact card: every + - * and / correctly rounded to nearest, every fma
 * rounded once, 1.0 / end the f32 of the quotient. samplePositionP must give its bits. */
export const samplePositionRef = (i: number, dx: number, dy: number, end: number) => {
  const clamp1 = (x: number) => Math.min(Math.max(x, -1), 1)
  const a = f(f(2 * i) - end)
  const sum = P.fmaRef(2, dx, a)
  const tail = P.fmaRef(2, dy, P.fmaRef(2, dx, f(a - sum)))
  const q = clamp1(f(sum / end))
  const r = f(P.fmaRef(-q, end, sum) + tail)
  const h = f(r / end)
  const g = f(q + clamp1(P.fmaRef(f(1 / end), P.fmaRef(-h, end, r), h)))
  const shifted = P.fmaRef(1, clamp1(g), 1)
  return P.fmaRef(shifted, f(end * 0.5), 0)
}

