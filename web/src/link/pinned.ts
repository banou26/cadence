/** The exact host model of the pinned functions of src/wgsl/arithmetic.wgsl (pin1, step 2): each function written
 * again operation by operation, as a card that rounds every f32 + - * alone to nearest (ties to even) and keeps
 * subnormals computes it. It is what the cards are held to (src/link/words.ts, the `words` entry of exactOf).
 *
 * Why Math.fround after one double operation is the f32 result (ECMA-262, read 20 Dec 2026 in the draft of 17 Dec
 * 2026: 6.1.6.1 "the Number value for x" is roundTiesToEven to binary64; 6.1.6.1.4, .5 and .7 Number::multiply,
 * divide and add round the exact result so; 21.3.2.17 Math.fround converts to binary32 with roundTiesToEven; 21.3.2.33
 * Math.sqrt returns the Number value of the exact root). Two f32 operands a and b (24 bit significands):
 * - a * b: the exact product has at most 48 significant bits and lies in the double range, so the double product is
 *   exact and fround rounds it once;
 * - a + b, a - b: when the exponents are at most 29 apart the exact sum has at most 53 bits and the double is exact;
 *   further apart the smaller operand is under 2^-6 ulp of the larger, so the exact sum and its double lie on the
 *   same side of every f32 midpoint (a midpoint is half an ulp away) and both round to the same f32;
 * - a / b and sqrt(a): the exact result is never an f32 midpoint (a midpoint has 25 significant bits with the last
 *   one set: m b = a would give a an odd factor of 25 bits; m^2 = a an odd square of 49 bits), and it lies at least
 *   about 2^-50 of its size from one, while the double is within 2^-53 of it: the double is on the same side of every
 *   midpoint, so fround rounds it as the exact value. (This is the condition 53 >= 2 * 24 + 2 on the precisions.)
 *   tools/pinned-proofs.ts also checks Math.fround(a / b) and Math.fround(Math.sqrt(x)) against BigInt rationals.
 * A fused multiply-add is NOT one of these: a * b + c in doubles rounds a 48 bit product plus c to 53 bits, then to
 * 24. So `fmaRef` is a BigInt rational, rounded once. Plain numbers and functions; no dependency. */

const buf = new ArrayBuffer(4)
const F = new Float32Array(buf)
const U = new Uint32Array(buf)

/** the bits of an f32 value */
export const bitsOf = (x: number) => { F[0] = x; return U[0]! }
/** the f32 value of 32 bits */
export const ofBits = (u: number) => { U[0] = u >>> 0; return F[0]! }

const f = Math.fround
/** pin: the barrier (an OR with a uniform +0; pin1, step 5c: an XOR before) is the identity on the value */
export const pin = (x: number) => x
export const pmul = (a: number, b: number) => f(a * b)
export const padd = (a: number, b: number) => f(a + b)

/** A planted fault for the proofs (tools/pinned-proofs.ts and their red runs); never set outside them. */
export const plant = { name: '' }

/** A pair hi + lo (struct Two of arithmetic.wgsl). */
export type Two = { hi: number, lo: number }

/** Knuth's two-sum, six pinned operations: hi + lo = a + b exactly (round to nearest, no overflow). */
export const twoSumP = (a: number, b: number): Two => {
  const s = padd(a, b)
  const bv = padd(s, -a)
  const av = padd(s, -bv)
  if (plant.name === 'twosum-fast') return { hi: s, lo: padd(b, -bv) }
  return { hi: s, lo: padd(padd(a, -av), padd(b, -bv)) }
}

/** Veltkamp's split by 4097 = 2^12 + 1: hi of 12 bits, lo of 12 bits with its sign; four pinned operations. */
export const splitP = (a: number): Two => {
  const c = pmul(4097, a)
  const hi = padd(c, -padd(c, -a))
  return { hi, lo: padd(a, -hi) }
}

/** Dekker's product with b's split given: thirteen pinned operations. */
export const twoProdS = (a: number, b: number, sb: Two): Two => {
  const p = pmul(a, b)
  const x = splitP(a)
  const e3 = padd(padd(padd(pmul(x.hi, sb.hi), -p), pmul(x.hi, sb.lo)), pmul(x.lo, sb.hi))
  const e = plant.name === 'twoprod-no-lolo' ? e3 : padd(e3, pmul(x.lo, sb.lo))
  return { hi: p, lo: e }
}

/** Dekker's product: hi + lo = a b exactly (no overflow, and the error term not under 2^-126): 17 pinned operations. */
export const twoProdP = (a: number, b: number): Two => twoProdS(a, b, splitP(b))

/** The start of the reciprocal: the host's f32 of 32/99, -144/99, 210/99 (their bits, as arithmetic.wgsl writes them). */
export const C1 = ofBits(0x3ea57eb5), C2 = ofBits(0xbfba2e8c), C3 = ofBits(0x4007c1f0)

/** prcp: a reciprocal, deterministic, not correctly rounded. b = m 2^(e - 127), m in [1, 2): a quadratic start (error
 * T3(2m - 3) / 99), two Newton steps, then the exponent by bits. Twelve pinned operations. Zero or subnormal b: an
 * infinity of b's sign; an infinite b: a zero; NaN: NaN; |b| over about 2^126 (a result under 2^-126): a zero, flushed
 * by bits. */
export const prcp = (b: number): number => {
  const u = bitsOf(b)
  const e = (u >>> 23) & 0xff
  const m = ofBits(((u & 0x7fffff) | 0x3f800000) >>> 0)
  let y = padd(pmul(padd(pmul(C1, m), C2), m), C3)
  y = padd(y, pmul(y, padd(1, -pmul(m, y))))
  if (plant.name !== 'prcp-one-step') y = padd(y, pmul(y, padd(1, -pmul(m, y))))
  const yb = bitsOf(y)
  const ex = (yb >>> 23) - (e - 127)
  const sign = (u & 0x80000000) >>> 0
  let out = (sign | (ex << 23) | (yb & 0x7fffff)) >>> 0
  if (e === 0) out = (sign | 0x7f800000) >>> 0
  else if (e === 255) out = (u & 0x7fffff) !== 0 ? 0x7fc00000 : sign
  else if (ex <= 0) out = sign
  return ofBits(out)
}

/** divN: a / b as a times prcp(b): thirteen pinned operations, deterministic, not correctly rounded. */
export const divN = (a: number, b: number) => pmul(a, prcp(b))

/** The paired arithmetic of double.wgsl. Each intermediate is rounded as in the shader. */
export const df = (hi: number, lo = 0): Two => ({ hi, lo })
const fastTwoSum = (a: number, b: number) => {
  const s = padd(a, b)
  return df(s, padd(b, -padd(s, -a)))
}
export const dfNeg = (a: Two) => df(-a.hi, -a.lo)
export const dfAdd = (a: Two, b: Two) => {
  const s = twoSumP(a.hi, b.hi), t = twoSumP(a.lo, b.lo)
  const u = fastTwoSum(s.hi, padd(s.lo, t.hi))
  return fastTwoSum(u.hi, padd(u.lo, t.lo))
}
export const dfSub = (a: Two, b: Two) => dfAdd(a, dfNeg(b))
export const dfMul = (a: Two, b: Two) => {
  const t = twoProdP(a.hi, b.hi)
  return fastTwoSum(t.hi, padd(t.lo, padd(pmul(a.hi, b.lo), pmul(a.lo, b.hi))))
}
export const dfMulF = (a: Two, b: number) => {
  const t = twoProdP(a.hi, b)
  return fastTwoSum(t.hi, padd(t.lo, pmul(a.lo, b)))
}

/** Four terms using one reciprocal. The divisor and the combined quotient retain both parts. */
export const dfDiv = (a: Two, b: Two, inv = prcp(b.hi)) => {
  const q1 = pmul(a.hi, inv)
  const r1 = dfSub(a, dfMulF(b, q1))
  const q2 = pmul(r1.hi, inv)
  const r2 = dfSub(r1, dfMulF(b, q2))
  const q = dfAdd(fastTwoSum(q1, q2), df(pmul(r2.hi, inv)))
  const r3 = dfSub(a, dfMul(b, q))
  return dfAdd(q, df(pmul(r3.hi, inv)))
}

/** divCR: a / b correctly rounded (to nearest, ties never occur), with no card division. On the significands ma, mb in
 * [1, 2): y = prcp(mb), q = ma y, one remainder by Dekker's product, q1 = q + r y (within an ulp), then the exact
 * remainder r1 of q1 against the midpoints q1 +- ulp/2 (mb ulp / 2 made by bits; half of that below a power of two),
 * one ulp moved by bits; the exponent by bits. 49 pinned operations. Zero or subnormal a: a zero (subnormals are
 * flushed by bits); a quotient under 2^-126: a zero; at or over 2^128: an infinity; IEEE's results for infinities and
 * NaN (0/0 and inf/inf NaN). Signs by bits. */
export const divCR = (a: number, b: number): number => {
  const ua = bitsOf(a), ub = bitsOf(b)
  const ea = (ua >>> 23) & 0xff, eb = (ub >>> 23) & 0xff
  const sign = ((ua ^ ub) & 0x80000000) >>> 0
  const ma = ofBits(((ua & 0x7fffff) | 0x3f800000) >>> 0)
  const mb = ofBits(((ub & 0x7fffff) | 0x3f800000) >>> 0)
  const sb = splitP(mb)
  const y = prcp(mb)
  const q = pmul(ma, y)
  const t = twoProdS(q, mb, sb)
  const r = padd(padd(ma, -t.hi), -t.lo)
  const q1 = plant.name === 'divcr-no-correction' ? q : padd(q, pmul(r, y))
  const t1 = twoProdS(q1, mb, sb)
  const r1 = padd(padd(ma, -t1.hi), -t1.lo)
  const qb = bitsOf(q1)
  const eq = (qb >>> 23) & 0xff
  const h = ofBits((((eq - 24) << 23) | (ub & 0x7fffff)) >>> 0)
  const hLow = (qb & 0x7fffff) === 0 ? ofBits((((eq - 25) << 23) | (ub & 0x7fffff)) >>> 0) : h
  let qf = qb
  if (plant.name !== 'divcr-no-move') {
    if (r1 > h) qf = qb + 1
    else if (r1 < -hLow && plant.name !== 'divcr-no-down') qf = qb - 1
  }
  const ex = ((qf >>> 23) & 0xff) + ea - eb
  let out = (sign | (ex << 23) | (qf & 0x7fffff)) >>> 0
  if (ex >= 255) out = (sign | 0x7f800000) >>> 0
  else if (ex <= 0) out = sign
  const aNaN = ea === 255 && (ua & 0x7fffff) !== 0, bNaN = eb === 255 && (ub & 0x7fffff) !== 0
  const aInf = ea === 255 && !aNaN, bInf = eb === 255 && !bNaN
  if (aNaN || bNaN || (aInf && bInf) || (ea === 0 && eb === 0)) out = 0x7fc00000
  else if (aInf || (eb === 0 && ea !== 0)) out = (sign | 0x7f800000) >>> 0
  else if (bInf || ea === 0) out = sign
  return ofBits(out)
}

/** divOdd: s / n for a whole count n whose odd part o is under 2^16, correctly rounded, in integers alone (no f32
 * operation): n = o 2^k; the significand shifted so that the quotient has 24 bits, divided by o in two u32 steps,
 * rounded to nearest (o odd: no tie), then 2^k taken from the exponent. A zero or subnormal s: a zero of its sign
 * (flushed by bits); a quotient under 2^-126: a zero; an infinite or NaN s: s; n = 0: s / 0 as IEEE gives it. */
export const divOdd = (s: number, n: number): number => {
  const b = bitsOf(s)
  const e = (b >>> 23) & 0xff
  const sign = (b & 0x80000000) >>> 0
  const k0 = n === 0 ? 32 : 31 - Math.clz32(n & -n)
  // the planted fault of step 3's verifier (P7): one factor 2 left in the odd part
  const k = plant.name === 'divodd-even-part' && n !== 0 ? Math.max(k0, 1) - 1 : k0
  const o = (n >>> Math.min(k, 31)) >>> 0
  const L = 32 - Math.clz32(o)
  const m = ((b & 0x7fffff) | 0x800000) >>> 0
  const sh = m >= ((o << (24 - L)) >>> 0) ? L - 1 : L
  const qa = Math.floor(m / o), ra = m % o
  const rb = (ra << sh) >>> 0
  const q0 = ((qa << sh) >>> 0) + Math.floor(rb / o)
  const rem = rb % o
  const q = plant.name === 'divodd-truncate' ? q0 : (2 * rem > o ? q0 + 1 : q0)
  const ex = e - sh - k - 1 + (q >>> 23)
  let out = (sign | (ex << 23) | (q & 0x7fffff)) >>> 0
  if (ex <= 0) out = sign
  if (e === 0) out = sign
  if (e === 255) out = b
  if (n === 0) out = e === 0 || (e === 255 && (b & 0x7fffff) !== 0) ? 0x7fc00000 : (sign | 0x7f800000) >>> 0
  return ofBits(out)
}

/** q^2 for q < 2^26 as two u32 limbs [hi, lo] (13 bit halves, as small.wgsl's againstSquare). */
export const squareLimbs = (q: number): [number, number] => {
  const qh = q >>> 13, ql = q & 0x1fff
  const hh = qh * qh, mid = 2 * qh * ql, ll = ql * ql
  const lo1 = (ll + ((mid & 0x7ffff) << 13)) >>> 0
  const lo = (lo1 + ((hh & 0x3f) << 26)) >>> 0
  const hi = ((hh >>> 6) + (mid >>> 19) + (lo1 < ll ? 1 : 0) + (lo < lo1 ? 1 : 0)) >>> 0
  return [hi, lo]
}

/** The most moves of pinSqrt's walk (its loop bound in arithmetic.wgsl). */
export const WALK = 4

/** pinSqrt: the square root correctly rounded, the card's root never used. x = mx 2^(2h), mx in [1, 4) (a subnormal x
 * normalized by its leading zeros first): a start of pinned Newton steps for 1/sqrt(mx) from the integer seed
 * 0x5f375a86, s = mx y with one correction, then the walk: the root's significand C moved while mx lies past a
 * midpoint, the midpoints squared exactly in integer limbs ((2C +- 1)^2 against mx 2^48); no midpoint is ever a root.
 * Zero: x; a negative x: NaN; infinity or NaN: x. 19 pinned operations and the walk. Returns the root and the walk's
 * moves. */
export const pinSqrtWalk = (x: number): [number, number] => {
  const b = bitsOf(x)
  const e = (b >>> 23) & 0xff
  const frac = b & 0x7fffff
  let X = (frac | 0x800000) >>> 0
  let E = e - 127
  if (e === 0) {
    const lz = Math.clz32(frac) - 8
    X = (frac << lz) >>> 0
    E = -126 - lz
  }
  const p = E & 1
  const X2 = (X << p) >>> 0
  const mx = ofBits((((127 + p) << 23) | (X & 0x7fffff)) >>> 0)
  let y = ofBits((0x5f375a86 - (bitsOf(mx) >>> 1)) >>> 0)
  const hx = pmul(0.5, mx)
  for (let k = 0; k < 3; k++) y = pmul(y, padd(1.5, -pmul(hx, pmul(y, y))))
  let s = pmul(mx, y)
  s = padd(s, pmul(pmul(0.5, y), padd(mx, -pmul(s, s))))
  let C = ((Math.min(Math.max(bitsOf(s), 0x3f800000), 0x3fffffff) & 0x7fffff) | 0x800000) >>> 0
  const xh = X2 >>> 7, xl = (X2 << 25) >>> 0
  let moves = 0
  for (let k = 0; k < (plant.name === 'sqrt-no-walk' ? 0 : WALK); k++) {
    const [uh, ul] = squareLimbs(2 * C + 1)
    if (xh > uh || (xh === uh && xl > ul)) { C++; moves++; continue }
    if (C > 0x800000) {
      const [dh, dl] = squareLimbs(2 * C - 1)
      if (xh < dh || (xh === dh && xl < dl)) { C--; moves++; continue }
    }
    break
  }
  let out = ((((127 + (E >> 1)) << 23) | (C & 0x7fffff))) >>> 0
  if ((b & 0x7fffffff) === 0) out = b
  else if (b >>> 31) out = 0x7fc00000
  else if (e === 255) out = b
  return [ofBits(out), moves]
}
export const pinSqrt = (x: number) => pinSqrtWalk(x)[0]

/** RO(a + b): a + b rounded to odd (the neighbour whose last bit is 1 when a + b is not an f32), from two-sum. */
export const roundOddP = (a: number, b: number): number => {
  const s = twoSumP(a, b)
  const u = bitsOf(s.hi)
  if (s.lo === 0 || (u & 1) === 1) return s.hi
  return ofBits((s.lo > 0) === (s.hi > 0) ? u + 1 : u - 1)
}

/** fmaExact: a b + c rounded once (Boldo and Melquiond's emulation by rounding to odd): (ph, pl) = a b exactly,
 * (th, tl) = c + ph exactly, v = RO(tl + pl), the result th + v. 30 pinned operations. Its domain: no overflow, and
 * Dekker's error term of a b not under 2^-126. */
export const fmaExact = (a: number, b: number, c: number): number => {
  const p = twoProdP(a, b)
  const t = twoSumP(c, p.hi)
  const v = plant.name === 'fma-round-nearest' ? padd(t.lo, p.lo) : roundOddP(t.lo, p.lo)
  return padd(t.hi, v)
}

/** samplePositionP: arithmetic.wgsl's samplePosition with each operation pinned: the quotients by divCR, the
 * remainders fma(-q, end, sum) and fma(-h, end, r) by Dekker's product (exact: the remainder of a correctly rounded
 * quotient is an f32, and sum - p is exact by Sterbenz; a clipped q gives p = end exactly), 2 x as x + x, the last
 * correction fma(1 / end, ., h) by fmaExact with 1 / end the host's f32 (`inv`). */
export const samplePositionP = (i: number, dx: number, dy: number, end: number, inv: number): number => {
  const clamp1 = (x: number) => Math.min(Math.max(x, -1), 1)
  const a = padd(f(2 * i), -end)
  const sum = padd(padd(dx, dx), a)
  const tail = padd(padd(dy, dy), padd(padd(dx, dx), padd(a, -sum)))
  const q = clamp1(divCR(sum, end))
  const t = twoProdP(q, end)
  const r = padd(padd(padd(sum, -t.hi), -t.lo), tail)
  const h = divCR(r, end)
  const u = twoProdP(h, end)
  const inner = padd(padd(r, -u.hi), -u.lo)
  const g = padd(q, clamp1(fmaExact(inv, inner, h)))
  const shifted = padd(clamp1(g), 1)
  return pmul(shifted, pmul(end, 0.5))
}

/** (pin1, step 3) wholeP: n (under 2^23) as an f32, exactly: 2^23 + n by its bits, less 2^23. One pinned operation. */
export const wholeP = (n: number) => padd(ofBits((0x4b000000 | n) >>> 0), -8388608)

/** (pin1, step 3) luma16P: arithmetic.wgsl's luma16 with each operation pinned: the 16 bit channels of rg (red low,
 * green high) and ba (blue low) made f32 by wholeP, each times its weight rounded alone, then (red + green) + blue. */
export const luma16P = (rg: number, ba: number, w: readonly [number, number, number]) => {
  const red = pmul(wholeP(rg & 0xffff), w[0])
  const green = pmul(wholeP(rg >>> 16), w[1])
  const blue = pmul(wholeP(ba & 0xffff), w[2])
  return padd(padd(red, green), blue)
}

/** (pin1, step 5) biP: grid_sample's bilinear corners and weights at a place already clipped to [0, w - 1] x [0, h - 1]
 * (struct Bi of arithmetic.wgsl): the differences from the floors and the four products, each rounded alone. */
export type Bi = { x0: number, y0: number, x1: number, y1: number, nw: number, ne: number, sw: number, se: number }
export const biP = (ix: number, iy: number, w: number, h: number): Bi => {
  const fx = Math.floor(ix), fy = Math.floor(iy)
  const west = padd(padd(fx, 1), -ix), east = padd(ix, -fx), north = padd(padd(fy, 1), -iy), south = padd(iy, -fy)
  return { x0: fx, y0: fy, x1: Math.min(fx + 1, w - 1), y1: Math.min(fy + 1, h - 1), nw: pmul(west, north), ne: pmul(east, north), sw: pmul(west, south), se: pmul(east, south) }
}
/** (pin1, step 5) mix4P: the first corner's product rounded alone, then three fmaExact, as grid_sample accumulates */
export const mix4P = (b: Bi, nw: number, ne: number, sw: number, se: number) =>
  fmaExact(se, b.se, fmaExact(sw, b.sw, fmaExact(ne, b.ne, pmul(nw, b.nw))))

// ---------------------------------------------------------------------------------------------------------------
// exact references in BigInt rationals

/** An f32 (or any double that is a multiple of 2^-149 under 2^128) as an integer count of 2^-149. */
export const big149 = (x: number): bigint => {
  if (x === 0) return 0n
  const b = new DataView(new ArrayBuffer(8))
  b.setFloat64(0, x)
  const hi = b.getUint32(0), lo = b.getUint32(4)
  const e = ((hi >>> 20) & 0x7ff) - 1075
  let m = (BigInt(hi & 0xfffff) << 32n) | BigInt(lo)
  if (((hi >>> 20) & 0x7ff) !== 0) m |= 1n << 52n
  const shift = e + 149
  const v = shift >= 0 ? m << BigInt(shift) : m >> BigInt(-shift)
  if (shift < 0 && (v << BigInt(-shift)) !== m) throw new Error(`${x} is not a multiple of 2^-149`)
  return x < 0 ? -v : v
}

/** The f32 nearest to n 2^-s (ties to even; subnormals kept; over the range an infinity). */
export const roundBig = (n: bigint, s: number): number => {
  if (n === 0n) return 0
  const neg = n < 0n
  const a = neg ? -n : n
  // value = a 2^-s; find the f32 exponent: a has `len` bits
  const len = a.toString(2).length
  // the value's exponent E: 2^E <= value < 2^(E + 1), E = len - 1 - s; the ulp 2^(max(E, -126) - 23)
  const E = len - 1 - s
  const ulpExp = Math.max(E, -126) - 23
  // a 2^-s / 2^ulpExp = a 2^(-s - ulpExp)
  const sh = -s - ulpExp
  let q: bigint
  if (sh >= 0) {
    q = a << BigInt(sh)
  } else {
    const d = BigInt(-sh)
    q = a >> d
    const rem = a - (q << d)
    const half = 1n << (d - 1n)
    if (rem > half || (rem === half && (q & 1n) === 1n)) q += 1n
  }
  // q 2^ulpExp, q at most 2^24: exact in a double, f of it an infinity only past the range
  const out = f(Number(q) * twoTo(ulpExp))
  return neg ? -out : out
}

/** 2^k exactly for an integer k (a double), with no `**` of a variable */
export const twoTo = (k: number): number => {
  let out = 1
  let x = k >= 0 ? 2 : 0.5
  let n = Math.abs(k)
  while (n > 0) {
    if (n & 1) out *= x
    x *= x
    n = Math.floor(n / 2)
  }
  return out
}

/** The true fma: a b + c exact, rounded once to the nearest f32 (ties to even). */
export const fmaRef = (a: number, b: number, c: number): number =>
  roundBig(big149(a) * big149(b) + (big149(c) << 149n), 298)

/** a / b exact, rounded once (b nonzero): the check of Math.fround(a / b) by rationals. */
export const divRef = (a: number, b: number): number => {
  const A = big149(a), B = big149(b)
  // a / b = A / B; scaled by 2^S: floor(A 2^S / B) with a sticky bit
  const S = 400
  const n = (A << BigInt(S)) / B
  const exact = n * B === (A << BigInt(S))
  // a sticky bit below the last place: 2n + (inexact)
  return roundBig(2n * n + (exact ? 0n : (A < 0n) !== (B < 0n) ? -1n : 1n), S + 1)
}

/** sqrt(x) exact, rounded once (x >= 0): the check of Math.fround(Math.sqrt(x)). */
export const sqrtRef = (x: number): number => {
  const X = big149(x) << 451n // x 2^600: an even power
  // the integer root by Newton's steps from above
  let r = 1n << BigInt(Math.ceil(X.toString(2).length / 2))
  for (;;) {
    const next = (r + X / r) >> 1n
    if (next >= r) break
    r = next
  }
  while (r * r > X) r -= 1n
  while ((r + 1n) * (r + 1n) <= X) r += 1n
  const exact = r * r === X
  return roundBig(2n * r + (exact ? 0n : 1n), 301)
}
