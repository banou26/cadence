/// <reference types="node" />
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vite-plus/test'

import * as P from '../../src/link/pinned.ts'
import { barrierShape, caseWords, FUSED_STEP, mapsChain, mix4Chain, modelOf, OP, SPLIT_STEP, wordCases, wordsReport, type Case, type Family } from '../../src/link/words.ts'

// (pin1, step 2) The words entry of exactOf (src/link/words.ts) on the host: the cases, their model words, and what
// imagined cards that round, fuse, regroup, flush or take another zero give: each one differs in the family meant to
// catch it.

const f = Math.fround
const { bitsOf, ofBits } = P
const cases = wordCases()

/** the words of a card whose answers are the model's but where `change` says otherwise */
const cardWords = (change: (c: Case) => [number, number] | undefined) => {
  const out = new Uint32Array(2 * cases.length)
  cases.forEach((c, i) => {
    const [w0, w1] = change(c) ?? c.want
    out[2 * i] = bitsOf(w0)
    out[2 * i + 1] = bitsOf(w1)
  })
  return out
}

/** the f32 neighbour of r toward zero, as a card that rounds toward zero gives when r is above the exact x in size */
const towardZero = (x: number) => {
  const r = f(x)
  return Math.abs(r) > Math.abs(x) ? ofBits(bitsOf(r) - 1) : r
}
const isTie = (x: number) => {
  const r = f(x)
  const other = ofBits(bitsOf(r) + (Math.abs(r) > Math.abs(x) ? -1 : 1))
  return r !== x && Math.abs(x - r) === Math.abs(other - x)
}
const subnormal = (x: number) => x !== 0 && Math.abs(x) < 2 ** -126

describe('the words of exactOf, on the host', () => {
  it('about 4,096 cases in every family, the same on every call, as words.wgsl reads them', () => {
    expect(cases.length).toBeGreaterThan(3500)
    expect(cases.length).toBeLessThanOrEqual(4096)
    const families = new Set(cases.map((c) => c.family))
    expect([...families].sort()).toEqual(['barrier', 'control', 'count', 'divide', 'fuse', 'fused', 'place', 'regroup', 'root', 'round', 'subnormal', 'zero'])
    expect(wordCases()).toBe(cases)
    const words = caseWords(cases)
    expect(words.length).toBe(8 * cases.length)
    expect(words[8 * 5]).toBe(cases[5]!.op)
    // no infinity or NaN is given or expected (WGSL's finite math assumption)
    for (const c of cases) for (const v of [...c.args, ...c.want]) expect(Number.isFinite(v), `${c.op} ${c.args.join(", ")}`).toBe(true)
  })

  it('every op of words.wgsl is an op of the model, with the same code', () => {
    const wgsl = readFileSync(join(import.meta.dirname, '..', '..', 'src', 'wgsl', 'words.wgsl'), 'utf8')
    const codes = [...wgsl.matchAll(/case (\d+)u:/g)].map((m) => Number(m[1])).sort((a, b) => a - b)
    expect(codes).toEqual(Object.values(OP).sort((a, b) => a - b))
    for (const c of cases) expect(modelOf(c.op, c.args)).toEqual(c.want)
  })

  it('a card that gives the model\'s words differs nowhere; zeros of either sign are the same word', () => {
    expect(wordsReport(cases, cardWords(() => undefined))).toEqual({ ran: true, cases: cases.length, differ: 0, subnormal: 0, controls: 0, families: {}, controlOps: {}, first: [],
      fused: { mode: 'card', cases: 12, apart: 0, says: 'this card\'s own fused step is a true one on the 12 cases' },
      barrier: { cases: 20, apart: 0, says: 'no barrier was passed on the 20 cases where a compiler may fold an operation between two' } })
    const zeros = cardWords((c) => [c.want[0] === 0 ? -0 : c.want[0], c.want[1] === 0 ? -0 : c.want[1]])
    expect(wordsReport(cases, zeros).differ).toBe(0)
  })

  it('one word an ulp off in any held family is counted and named; a control is counted apart', () => {
    for (const family of ['round', 'zero', 'fuse', 'regroup', 'divide', 'root', 'count', 'place', 'fused', 'barrier', 'subnormal', 'control'] as Family[]) {
      const at = cases.findIndex((c) => c.family === family && c.want[0] !== 0)
      const r = wordsReport(cases, cardWords((c) => (c === cases[at] ? [ofBits(bitsOf(c.want[0]) ^ 1), c.want[1]] : undefined)))
      expect(r.families).toEqual({ [family]: 1 })
      expect([r.differ, r.subnormal, r.controls]).toEqual(family === 'control' ? [0, 0, 1] : family === 'subnormal' ? [0, 1, 0] : [1, 0, 0])
      expect(r.first.length).toBe(family === 'control' ? 0 : 1)
      expect(Object.values(r.controlOps)).toEqual(family === 'control' ? [1] : [])
    }
  })

  // what each imagined card changes, and the family that must see it
  const cards: [string, Family, (c: Case) => [number, number] | undefined][] = [
    ['rounds toward zero', 'round', (c) => {
      const [a = 0, b = 0] = c.args
      if (c.family !== 'round') return undefined
      return [towardZero(c.op === OP.pmul ? a * b : a + b), 0]
    }],
    ['rounds ties away from zero', 'round', (c) => {
      const [a = 0, b = 0] = c.args
      if (c.family !== 'round') return undefined
      const x = c.op === OP.pmul ? a * b : a + b
      return isTie(x) ? [Math.abs(f(x)) > Math.abs(x) ? f(x) : ofBits(bitsOf(f(x)) + 1), 0] : undefined
    }],
    ['takes a zero of -0 (the OR sets each sign bit)', 'zero', (c) => (c.family === 'zero' ? [-Math.abs(c.want[0]), -Math.abs(c.want[1])] : undefined)],
    ['fuses a product with the sum after it', 'fuse', (c) => (c.op === OP.mulAdd ? [P.fmaRef(c.args[0]!, c.args[1]!, c.args[2]!), 0] : undefined)],
    ['fuses the Newton steps of prcp', 'fuse', (c) => {
      if (c.op !== OP.prcp) return undefined
      const b = c.args[0]!
      const u = bitsOf(b), e = (u >>> 23) & 0xff
      const m = ofBits(((u & 0x7fffff) | 0x3f800000) >>> 0)
      let y = P.padd(P.pmul(P.padd(P.pmul(P.C1, m), P.C2), m), P.C3)
      for (let k = 0; k < 2; k++) y = P.fmaRef(y, P.fmaRef(-m, y, 1), y)
      return [ofBits((((u & 0x80000000) | ((((bitsOf(y) >>> 23) - (e - 127)) << 23)) | (bitsOf(y) & 0x7fffff))) >>> 0), 0]
    }],
    ['fuses luma16P\'s green and blue products with the sums after them', 'fuse', (c) => {
      if (c.op !== OP.luma16P) return undefined
      const [rg, ba] = [bitsOf(c.args[0]!), bitsOf(c.args[1]!)]
      const red = P.pmul(P.wholeP(rg & 0xffff), c.args[2]!)
      return [P.fmaRef(P.wholeP(ba & 0xffff), c.args[4]!, P.fmaRef(P.wholeP(rg >>> 16), c.args[3]!, red)), 0]
    }],
    // (pin1 step 4, step 3's verifier P7) the model with its planted fault: one factor 2 left in divOdd's odd part
    ['keeps a factor 2 in divOdd\'s odd part', 'count', (c) => {
      if (c.op !== OP.divOdd) return undefined
      P.plant.name = 'divodd-even-part'
      try { return [P.divOdd(c.args[0]!, bitsOf(c.args[1]!)), 0] } finally { P.plant.name = '' }
    }],
    // (pin1, step 4) the cubic weights' second product fused with the sum after it; the normal sums' products fused
    ['fuses the far cubic weight\'s second product with its sum', 'fuse', (c) => {
      if (c.op !== OP.cubic) return undefined
      const x = c.args[0]!, inner = P.padd(P.pmul(-0.75, x), 3.75)
      return [P.padd(P.pmul(P.fmaRef(inner, x, -6), x), 3), c.want[1]]
    }],
    ['fuses the products of pin4 and pin3 with the sums after them', 'fuse', (c) => {
      const [a = 0, b = 0, cc = 0, d = 0, e = 0] = c.args
      if (c.op === OP.mulAdd4) return [P.fmaRef(e, b, b), P.fmaRef(e, d, d)]
      if (c.op === OP.mulAdd3) return [P.fmaRef(a, d, a), P.fmaRef(cc, d, cc)]
      return undefined
    }],
    // (pin1, step 5) the energy's 1 + q^2 fused, the place's and a square's products fused, halfP rounding toward zero
    ['fuses the energy\'s 1 + q^2', 'divide', (c) => {
      if (c.op !== OP.energy) return undefined
      const q = P.pmul(c.args[0]!, c.args[1]!)
      return [P.divCR(P.pmul(c.args[0]!, c.args[0]!), P.fmaRef(q, q, 1)), q]
    }],
    ['fuses the place\'s products with the sums after them', 'fuse', (c) => {
      if (c.op !== OP.placeSimilarity) return undefined
      const [x = 0, a = 0, b = 0, tx = 0, v = 0] = c.args
      const u = P.pmul(P.padd(P.wholeP(bitsOf(x)), -959.5), ofBits(0x3a888889))
      return [P.fmaRef(960, P.fmaRef(a, u, P.fmaRef(b, v, tx)), 959.5), u]
    }],
    ['fuses a square with the sum after it', 'fuse', (c) => {
      if (c.op !== OP.sumSquares) return undefined
      const d = P.padd(c.args[0]!, -c.args[1]!)
      return [P.fmaRef(d, d, c.args[2]!), d]
    }],
    ['rounds halfP toward zero', 'round', (c) => {
      if (c.op !== OP.halfP) return undefined
      const h = bitsOf(c.want[0]), x = c.args[0]!
      const value = new DataView(new ArrayBuffer(2))
      value.setUint16(0, h)
      return [value.getFloat16(0) > x ? ofBits(h - 1) : c.want[0], 0]
    }],
    ['takes 1 / sqrt by the card\'s own inverseSqrt (here: the root rounded down)', 'root', (c) => (c.op === OP.rsqrtCR ? [P.ofBits(P.bitsOf(c.want[0]) + 1), 0] : undefined)],
    ['regroups (a + b) - a to b', 'regroup', (c) => (c.op === OP.addSub ? [c.args[1]!, 0] : undefined)],
    ['simplifies two-sum (its low part 0)', 'regroup', (c) => (c.op === OP.twoSumP ? [c.want[0], 0] : undefined)],
    ['flushes subnormal results and operands', 'subnormal', (c) => {
      if (c.family !== 'subnormal') return undefined
      if (c.op === OP.pinSqrt) return [0, 0]
      return subnormal(c.want[0]) || c.args.some(subnormal) ? [subnormal(c.want[0]) ? 0 : c.op === OP.padd ? 0 : c.want[0], 0] : undefined
    }],
  ]
  it.for(cards)('a card that %s differs in the family %s', ([, family, change]) => {
    const r = wordsReport(cases, cardWords(change))
    expect(r.families[family]).toBeGreaterThan(0)
    expect(Object.keys(r.families)).toEqual([family])
  })

  // (pin1, step 5b) the family `fused`: fmaP as the kernels use it, mix4P's chain (op 23) and maps.wgsl's bilinear chain
  // (op 28), each case drawn so that a product rounded before its sum gives another word
  it('checks the paired product and quotient and normalization on both axes of both grids', () => {
    const link = (op: number) => cases.filter((c) => c.op === op)
    for (const op of [OP.update, OP.pairedDivision, OP.weightedLoss, OP.patchMean, OP.carry]) expect(link(op)).toHaveLength(4)
    for (const c of [...link(OP.update), ...link(OP.pairedDivision)]) {
      const [a = 0, b = 0, x = 0, y = 0, z = 0] = c.args
      const expected = c.op === OP.update ? (a + b) * (x + y) + z : (a + b) / (x + y)
      expect(Math.abs((c.want[0] + c.want[1] - expected) / expected)).toBeLessThanOrEqual(2 ** -44)
      expect(c.want[1]).not.toBe(0)
    }
    expect(link(OP.coordinate).map((c) => c.args[2])).toEqual([1919, 1079, 239, 134])
    for (const c of link(OP.coordinate)) {
      const [a = 0, b = 0, last = 0] = c.args
      const grid = f((a + b) * 2 / last - 1)
      expect(c.want).toEqual([grid, f(f(grid + 1) * 0.5 * last)])
    }
  })

  const fusedCases = cases.filter((c) => c.family === 'fused')
  const split = (c: Case): [number, number] | undefined => {
    const [a = 0, b = 0, cc = 0, d = 0, e = 0] = c.args
    if (c.op === OP.bilinear || c.op === OP.carry) return mix4Chain(SPLIT_STEP, a, b, cc, d, e)
    if (c.op === OP.bilinearMap) return mapsChain(SPLIT_STEP, a, b, cc, d, e)
    // the control of the card's own fma, unpinned: a card that splits its fma splits it there too
    if (c.op === OP.cardFma) return [P.padd(P.pmul(a, b), cc), 0]
    return undefined
  }

  it('the family fused: four cases of each bilinear, map and carry chain distinguish a split fma', () => {
    expect(fusedCases.map((c) => c.op)).toEqual([OP.bilinear, OP.bilinearMap, OP.carry].flatMap((op) => [op, op, op, op]))
    for (const c of fusedCases) {
      const [a = 0, b = 0, cc = 0, d = 0, e = 0] = c.args
      // the model's word is the chain of fused steps (for op 23, P.mix4P itself), and the split chain's first word another
      expect(c.want).toEqual(c.op === OP.bilinear || c.op === OP.carry ? mix4Chain(FUSED_STEP, a, b, cc, d, e) : mapsChain(FUSED_STEP, a, b, cc, d, e))
      expect(split(c)![0]).not.toBe(c.want[0])
    }
    // no case outside the family runs fmaP: the old step 5 family of the bilinear read is this one now
    expect(cases.filter((c) => c.family !== 'fused' && (c.op === OP.bilinear || c.op === OP.bilinearMap || c.op === OP.carry))).toEqual([])
  })

  it('a card that splits its own fma differs in the family fused and in no other held family (its control too)', () => {
    const r = wordsReport(cases, cardWords(split))
    expect(r.families.fused).toBe(12)
    expect(Object.keys(r.families).filter((f) => f !== 'control')).toEqual(['fused'])
    expect(Object.keys(r.controlOps)).toEqual(['cardFma'])
    expect(r.fused).toEqual({ mode: 'card', cases: 12, apart: 12, says: 'this card\'s own fused step is not a true one (12 of 12 cases apart)' })
  })

  it('in the mode exact the family holds the emulation: the same card gives the model\'s words there', () => {
    // fmaP is fmaExact: no fma of the card in the family's chains; the card's own fma is seen by its control alone
    const r = wordsReport(cases, cardWords((c) => (c.op === OP.cardFma ? split(c) : undefined)), 'exact')
    expect([r.differ, r.families.fused]).toEqual([0, undefined])
    expect(r.fused).toEqual({ mode: 'exact', cases: 12, apart: 0, says: 'the fused step is emulated (fmaExact): the kernels do not use the card\'s own fma (its control is reported apart)' })
    const wrong = wordsReport(cases, cardWords(split), 'exact')
    expect(wrong.fused.says).toBe('the emulated fused step is not the model\'s (12 of 12 cases apart)')
  })

  // (pin1, step 5c) the family `barrier`: the shapes where a compiler may fold a pinned operation away, each case drawn so
  // that a card that then cancels the two barriers and fuses the product before into the sum after gives another word
  const barrierCases = cases.filter((c) => c.family === 'barrier')
  const SHAPE_OPS = [OP.firstTwo, OP.loopFromZero, OP.timesOne, OP.minusZero, OP.normalLane]
  /** an imagined card whose compiler cancels two barriers where an operation between them folds, and fuses: the fused
   * value where a case's shape has a foldable operation (no other case of the words has one) */
  const passes = (c: Case): [number, number] | undefined => (SHAPE_OPS.includes(c.op as never) ? barrierShape(c.op, c.args, true) : undefined)

  it('the family barrier: 20 cases, 4 a shape, each telling a passed barrier apart; the model each operation alone', () => {
    expect(barrierCases.map((c) => c.op)).toEqual(SHAPE_OPS.flatMap((op) => [op, op, op, op]))
    const r = Math.fround
    for (const c of barrierCases) {
      const [a = 0, b = 0, cc = 0, d = 0] = c.args
      expect(passes(c)![0], `${c.op}`).not.toBe(c.want[0])
      // in doubles, Math.fround after each operation, as the kernels write them; the folded operation exact (x 1, x - 0)
      const loop = () => { let s = 0; for (let p = 0; p < 16; p++) { const v = [a, b, cc, d][p % 4]!; s = r(s + r(v * v)) } return s }
      const want = c.op === OP.firstTwo ? r(r(a * a) + r(b * b)) : c.op === OP.loopFromZero ? loop() : c.op === OP.normalLane ? r(d + r(a * cc)) : r(r(a * b) + cc)
      expect(c.want[0], `${c.op}`).toBe(want)
    }
    expect(cases.filter((c) => c.family !== 'barrier' && SHAPE_OPS.includes(c.op as never))).toEqual([])
  })

  it('a card that passes the barrier where an operation between two folds differs in the family barrier and in no other', () => {
    const r = wordsReport(cases, cardWords(passes))
    expect(r.families).toEqual({ barrier: 20 })
    expect(r.differ).toBe(20)
    expect(r.barrier).toEqual({ cases: 20, apart: 20, says: 'this card\'s compiler passed the barrier where an operation between two is folded (20 of 20 cases apart)' })
    expect(r.fused.apart).toBe(0)
  })
})
