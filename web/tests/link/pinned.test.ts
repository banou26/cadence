/// <reference types="node" />
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterEach, describe, expect, it } from 'vite-plus/test'

import * as P from '../../src/link/pinned.ts'
import { DIVISORS, divExpected, nearMidpoint, randomF32, samplePositionRef, same, sameBits, ulpOf, words32 } from '../../tools/pinned-cases.ts'

// (pin1, step 2) The quick forms of the proofs of the pinned functions (src/wgsl/arithmetic.wgsl) on their exact host
// model (src/link/pinned.ts): seconds here, the whole proofs in tools/pinned-proofs.ts (web/NOTES.md, 20 Dec 2026).
// Each check is also run with a planted fault in its subject, and must then fail.

const f = Math.fround
const { bitsOf, ofBits } = P

afterEach(() => { P.plant.name = '' })

it('keeps four-term division within the startup bound with both high and low parts present', () => {
  const next = words32(66123)
  const pair = () => {
    const a = randomF32(next, -14, 14)
    return P.df(a, P.pmul(a, randomF32(next, -29, -26)))
  }
  let largest = 0, lost = 0
  for (let i = 0; i < 65_536; i++) {
    const a = pair(), b = pair()
    const actual = P.dfDiv(a, b)
    const ref = (a.hi + a.lo) / (b.hi + b.lo)
    largest = Math.max(largest, Math.abs((actual.hi + actual.lo - ref) / ref))
    if (Math.abs((actual.hi - ref) / ref) > 2 ** -44) lost++
  }
  expect(largest).toBeLessThanOrEqual(2 ** -44)
  expect(lost).toBeGreaterThan(65_000)
})

/** divCR pairs whose q1 lies an ulp above the quotient (the downward move): the two that tools/pinned-proofs.ts's
 * divcr-midpoints found in 10^7 (the review of 7a9e771), as the bits of a and b */
const DOWN = [[0xb94be14f, 0x315529cb], [0xcba2fa37, 0xc831f4db]].map(([a, b]) => [ofBits(a!), ofBits(b!)] as const)

/** odd parts near divOdd's bound (2^16) */
const LARGE_ODD = [40001, 49999, 65535]

/** the count of cases that fail each check, for the checks below */
const checks = {
  prcp: () => {
    let worst = 0
    for (let k = 0; k < 1 << 23; k += 97) {
      const b = ofBits((0x3f800000 | k) >>> 0)
      worst = Math.max(worst, Math.abs(P.prcp(b) - 1 / b) / ulpOf(1 / b))
    }
    return worst > 1.2 ? 1 : 0
  },
  divCR: () => {
    const next = words32(1)
    let off = 0
    for (let k = 0; k < 100_000; k++) {
      const a = randomF32(next, -64, 63), b = randomF32(next, -64, 63)
      if (!sameBits(P.divCR(a, b), divExpected(a, b))) off++
    }
    for (let k = 0; k < 20_000;) {
      const pair = nearMidpoint(next, 2 * (next() % 256) - 255)
      if (!pair) continue
      k++
      if (!sameBits(P.divCR(pair[0], pair[1]), f(pair[0] / pair[1]))) off++
    }
    // the review of 7a9e771 (P3): the only pairs of 10^7 near a midpoint that need the downward move (q1 an ulp above)
    for (const [a, b] of DOWN) if (!sameBits(P.divCR(a, b), f(a / b))) off++
    return off
  },
  divOdd: () => {
    const next = words32(2)
    let off = 0
    for (const o of DIVISORS) {
      for (let k = 0; k < 4096; k++) {
        const s = randomF32(next, -100, 100), n = o * P.twoTo(next() % 5)
        if (!sameBits(P.divOdd(s, n), f(s / n))) off++
      }
    }
    // (pin1 step 4, step 3's verifier P7) odd parts near divOdd's bound of 2^16, times 2 to 2^4: one factor 2 kept in the
    // odd part makes it 2^16 or more there, and its shifted remainder leaves 32 bits (none of the kernels' divisors does)
    for (const o of LARGE_ODD) {
      for (let k = 0; k < 1024; k++) {
        const s = randomF32(next, -100, 100), n = o * P.twoTo(1 + (next() % 4))
        if (!sameBits(P.divOdd(s, n), f(s / n))) off++
      }
    }
    return off
  },
  pinSqrt: () => {
    let off = 0
    for (let m = 0; m < 1 << 23; m += 61) {
      for (const e of [127, 128, 1, 254]) if (!sameBits(P.pinSqrt(ofBits(((e << 23) | m) >>> 0)), f(Math.sqrt(ofBits(((e << 23) | m) >>> 0))))) off++
      if (m && !sameBits(P.pinSqrt(ofBits(m)), f(Math.sqrt(ofBits(m))))) off++
    }
    return off
  },
  fmaExact: () => {
    const next = words32(3)
    let off = 0
    for (let k = 0; k < 20_000; k++) {
      const a = randomF32(next, -30, 30), b = randomF32(next, -30, 30), p = f(a * b)
      const c = k % 3 === 0 ? -p : k % 3 === 1 ? randomF32(next, -30, 30) : -ofBits(bitsOf(p) + (next() % 5) - 2)
      if (!same(P.fmaExact(a, b, c), P.fmaRef(a, b, c))) off++
    }
    // the double rounding cases (tools/pinned-proofs.ts fma-cancel)
    for (let j = 1; j < 362; j++) {
      const x = j * 2 ** -23, s = (j % 41) - 20
      const a = f(1 + x), b = f((1 - x) * P.twoTo(s)), c = ofBits((((s + 24 + 127) << 23) | ((j * 2654435761) & 0x7ffffe) | 1) >>> 0)
      if (!same(P.fmaExact(a, b, c), P.fmaRef(a, b, c))) off++
    }
    return off
  },
  twoSumP: () => {
    const next = words32(4)
    let off = 0
    for (let k = 0; k < 20_000; k++) {
      const a = randomF32(next, -60, 60), b = f(randomF32(next, -40, 2) * Math.abs(a))
      const t = P.twoSumP(a, b)
      if (P.big149(t.hi) + P.big149(t.lo) !== P.big149(a) + P.big149(b)) off++
    }
    return off
  },
  twoProdP: () => {
    const next = words32(5)
    let off = 0
    for (let k = 0; k < 20_000; k++) {
      const a = randomF32(next, -50, 50), b = randomF32(next, -50, 50)
      const t = P.twoProdP(a, b)
      if ((P.big149(t.hi) + P.big149(t.lo)) << 149n !== P.big149(a) * P.big149(b)) off++
    }
    return off
  },
}

describe('the pinned functions on their model', () => {
  it('prcp: within 1.2 ulp over a 97th of all mantissas', () => expect(checks.prcp()).toBe(0))
  it('divCR: Math.fround(a / b) on 100,000 drawn pairs and 20,000 pairs near a midpoint', () => expect(checks.divCR()).toBe(0))
  it('divOdd: correctly rounded for every divisor of the kernels', () => expect(checks.divOdd()).toBe(0))
  it('pinSqrt: Math.fround(Math.sqrt(x)) at both parities, the extreme exponents and subnormals', () => expect(checks.pinSqrt()).toBe(0))
  it('fmaExact: the true fma (BigInt) on drawn, cancelling and double rounding triples', () => expect(checks.fmaExact()).toBe(0))
  it('twoSumP and twoProdP: the sum and the product recovered exactly (BigInt)', () => {
    expect(checks.twoSumP()).toBe(0)
    expect(checks.twoProdP()).toBe(0)
  })

  const plants: [string, keyof typeof checks][] = [['prcp-one-step', 'prcp'], ['divcr-no-move', 'divCR'], ['divcr-no-down', 'divCR'], ['divcr-no-correction', 'divCR'],
    ['divodd-truncate', 'divOdd'], ['divodd-even-part', 'divOdd'], ['sqrt-no-walk', 'pinSqrt'], ['fma-round-nearest', 'fmaExact'], ['twosum-fast', 'twoSumP'],
    ['twoprod-no-lolo', 'twoProdP']]
  it.for(plants)('a planted fault (%s) makes its check fail', ([plant, check]) => {
    P.plant.name = plant
    expect(checks[check]()).toBeGreaterThan(0)
  })

  it('divCR at zero, the signs, the extreme normals, subnormals, infinities and NaN', () => {
    const v = [0, -0, 2 ** -149, 2 ** -126, -(2 ** -126), 1, -3, f(2 ** 127 * (2 - 2 ** -23)), Infinity, -Infinity, NaN]
    for (const a of v) for (const b of v) expect(sameBits(P.divCR(a, b), divExpected(a, b)), `${a} / ${b}`).toBe(true)
    // the quotient IEEE rounds up to 2^-126 on its subnormal grid is a zero here (divExpected's contract)
    expect(P.divCR(f(2 - 2 ** -23), 2 ** 127)).toBe(0)
    expect(f(f(2 - 2 ** -23) / 2 ** 127)).toBe(2 ** -126)
  })

  it('divOdd at zero, subnormals and a zero count', () => {
    expect(P.divOdd(0, 9)).toBe(0)
    expect(P.divOdd(2 ** -140, 3)).toBe(0)
    expect(P.divOdd(f(1.5 * 2 ** -125), 3)).toBe(2 ** -126)
    expect(P.divOdd(f(1.5 * 2 ** -125), 6)).toBe(0)
    expect(P.divOdd(-2, 0)).toBe(-Infinity)
    expect(P.divOdd(0, 0)).toBeNaN()
  })

  it('(step 3) wholeP: every n under 2^23 exactly', () => {
    let off = 0
    for (let n = 0; n < 1 << 23; n++) if (P.wholeP(n) !== n) off++
    expect(off).toBe(0)
    expect(sameBits(P.wholeP(0), 0)).toBe(true)
  })

  it('(step 3) luma16P: luma16 to the bit, luma16 modelled with its fma (BigInt), drawn channels and weights', () => {
    // luma16: red = fma(R, wr, +0), ..., then fma(1, fma(1, red, green), blue), each fma rounded once
    const luma16 = (r: number, g: number, b: number, w: readonly number[]) =>
      P.fmaRef(1, P.fmaRef(1, P.fmaRef(r, w[0]!, 0), P.fmaRef(g, w[1]!, 0)), P.fmaRef(b, w[2]!, 0))
    const next = words32(8)
    const row = (w: number[]) => [w[0]!, w[1]!, w[2]!] as const
    const rows = [row([0.2126, 0.7152, 0.0722].map((x) => f(f(x) * f(1 / 65535)))), row([0.299, 0.587, 0.114].map((x) => f(x / 65535)))]
    let off = 0
    for (let k = 0; k < 40_000; k++) {
      const r = next() & 0xffff, g = next() & 0xffff, b = next() & 0xffff
      const w = k % 3 === 2 ? [randomF32(next, -20, 0, false), randomF32(next, -20, 0, false), randomF32(next, -20, 0, false)] as const : rows[k % 2]!
      if (!sameBits(P.luma16P(r | (g << 16), b, w), luma16(r, g, b, w))) off++
    }
    for (const [r, g, b] of [[0, 0, 0], [65535, 65535, 65535], [65535, 0, 0], [0, 0, 1]]) {
      if (!sameBits(P.luma16P(r! | (g! << 16), b!, rows[0]!), luma16(r!, g!, b!, rows[0]!))) off++
    }
    expect(off).toBe(0)
  })

  it('(step 5) biP and mix4P: the old bi and mix4 modelled with mix4\'s true fma (BigInt), to the bit; and the read in doubles', () => {
    // bi: (ex - ix) (ey - iy) and the others, each rounded; mix4: fma(nw, w, +0), then three fma, each rounded once
    const mix4 = (ix: number, iy: number, v: readonly number[]) => {
      const fx = Math.floor(ix), fy = Math.floor(iy), ex = f(fx + 1), ey = f(fy + 1)
      const w = [f(f(ex - ix) * f(ey - iy)), f(f(ix - fx) * f(ey - iy)), f(f(ex - ix) * f(iy - fy)), f(f(ix - fx) * f(iy - fy))]
      return P.fmaRef(v[3]!, w[3]!, P.fmaRef(v[2]!, w[2]!, P.fmaRef(v[1]!, w[1]!, P.fmaRef(v[0]!, w[0]!, 0))))
    }
    const next = words32(9)
    let off = 0, worst = 0
    for (let k = 0; k < 40_000; k++) {
      const ix = k % 7 === 0 ? next() % 960 : f((next() % 959) + (next() & 0xffffff) / 2 ** 24), iy = k % 5 === 0 ? next() % 540 : f((next() % 539) + (next() & 0xffffff) / 2 ** 24)
      const v = [0, 1, 2, 3].map((i) => (k % 11 === i ? 0 : k % 2 ? randomF32(next, -24, -1, false) : f((next() % 0x3c01) * 2 ** -14)))
      const b = P.biP(ix, iy, 960, 540)
      const got = P.mix4P(b, v[0]!, v[1]!, v[2]!, v[3]!)
      if (!sameBits(got, mix4(ix, iy, v))) off++
      const fx = ix - Math.floor(ix), fy = iy - Math.floor(iy)
      worst = Math.max(worst, Math.abs(got - (v[0]! * (1 - fx) * (1 - fy) + v[1]! * fx * (1 - fy) + v[2]! * (1 - fx) * fy + v[3]! * fx * fy)))
    }
    expect(off).toBe(0)
    expect(worst).toBeLessThan(1e-6)
    expect(P.biP(959, 539, 960, 540)).toEqual({ x0: 959, y0: 539, x1: 959, y1: 539, nw: 1, ne: 0, sw: 0, se: 0 })
  })

  it('pinSqrt at zero, a negative, an infinity', () => {
    expect(sameBits(P.pinSqrt(-0), -0)).toBe(true)
    expect(P.pinSqrt(0)).toBe(0)
    expect(P.pinSqrt(-1)).toBeNaN()
    expect(P.pinSqrt(Infinity)).toBe(Infinity)
  })

  it('divCR needs its downward move on the two fixed pairs alone (without it the quick check sees only them)', () => {
    for (const [a, b] of DOWN) expect(sameBits(P.divCR(a, b), f(a / b)), `${a} / ${b}`).toBe(true)
    P.plant.name = 'divcr-no-down'
    for (const [a, b] of DOWN) expect(sameBits(P.divCR(a, b), f(a / b)), `${a} / ${b}`).toBe(false)
  })

  it('prcp\'s start: its constants are the f32 of 32/99, -144/99 and 210/99, in the model and in arithmetic.wgsl', () => {
    const want = [32 / 99, -144 / 99, 210 / 99].map((x) => bitsOf(f(x)))
    expect([P.C1, P.C2, P.C3].map(bitsOf)).toEqual(want)
    const wgsl = readFileSync(join(import.meta.dirname, '..', '..', 'src', 'wgsl', 'arithmetic.wgsl'), 'utf8')
    const body = /\nfn prcp\(b: f32, z: f32\) -> f32 \{\n([\s\S]*?)\n\}\n/.exec(wgsl)?.[1]
    expect(body, 'prcp is not in arithmetic.wgsl').toBeDefined()
    expect([...body!.matchAll(/bitcast<f32>\((0x[0-9a-f]{8})u\)/g)].map((m) => Number(m[1]))).toEqual(want)
  })

  it('prcp moves the exponent by bits: each exponent gives the reciprocal of 1 and of 1.5 scaled', () => {
    for (let e = -125; e <= 125; e++) {
      expect(P.prcp(P.twoTo(e))).toBe(P.twoTo(-e))
      expect(P.prcp(f(1.5 * P.twoTo(e)))).toBe(P.prcp(1.5) * P.twoTo(-e))
    }
    expect(P.prcp(2 ** 127)).toBe(0)
    expect(P.prcp(-(2 ** -140))).toBe(-Infinity)
  })

  it('samplePositionP: samplePosition on an exact card (every end of the kernels, i drawn)', () => {
    const next = words32(6)
    let off = 0
    for (const end of [1919, 1079, 959, 539]) {
      for (let k = 0; k < 2000; k++) {
        const i = next() % (end + 1), dx = k % 7 === 0 ? 0 : randomF32(next, -30, 9), dy = k % 3 === 0 ? 0 : randomF32(next, -40, -1)
        if (!sameBits(P.samplePositionP(i, dx, dy, end, f(1 / end)), samplePositionRef(i, dx, dy, end))) off++
      }
    }
    expect(off).toBe(0)
  })

  it('the premise: Math.fround of a double / and sqrt is the exact result rounded once (BigInt); of a * b + c it is not', () => {
    const next = words32(7)
    for (let k = 0; k < 2000; k++) {
      const pair = nearMidpoint(next, 2 * (next() % 8) - 7) ?? [randomF32(next, -126, 127), randomF32(next, -126, 127)]
      expect(sameBits(f(pair[0] / pair[1]), P.divRef(pair[0], pair[1]))).toBe(true)
      expect(sameBits(f(Math.sqrt(Math.abs(pair[0]))), P.sqrtRef(Math.abs(pair[0])))).toBe(true)
    }
    // a b + c 2^-46 under a midpoint: the double rounds onto it, fround then to the even neighbour
    const a = f(1 + 2 ** -23), b = f(1 - 2 ** -23), c = ofBits(((24 + 127) << 23 | 1) >>> 0)
    expect(f(a * b + c)).not.toBe(P.fmaRef(a, b, c))
    expect(P.fmaExact(a, b, c)).toBe(P.fmaRef(a, b, c))
  })
})
