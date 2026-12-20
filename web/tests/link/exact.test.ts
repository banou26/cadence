import { describe, expect, it } from 'vite-plus/test'

import { f32 } from '../../src/host.ts'
import { finer, inverse } from '../../src/link/chains.ts'
import { offOf, operands, wordsCode, wordsPipeline } from '../../src/link/exact.ts'
import { fusedLine } from '../../src/wgsl/arithmetic.ts'

// The card's arithmetic check (src/link/exact.ts, link2): what the host calls exact. A card's answers made here as an
// exact card would give them pass; one number off in any of them is caught and named.

const M = finer(inverse([0.999982599445375, -3.511974633532521e-05, 1.735008742563133, 3.511974633532521e-05, 0.999982599445375, -0.0805093411728483, 0, 0, 1]), 0.5 / 4)

/** The answers of an exact card: two-sum, the product and the quotient as (hi, lo) and the fused remainder. */
const exactWords = (pairs: Float32Array) => {
  const n = pairs.length / 3
  const out = new Float32Array(8 * n)
  for (let i = 0; i < n; i++) {
    const a = pairs[3 * i]!, b = pairs[3 * i + 1]!, p = pairs[3 * i + 2]!
    const sh = f32(a + b), ph = f32(a * b), qh = f32(a / b)
    out.set([sh, a + b - sh, ph, a * b - ph, qh, f32(a / b - qh), a * b - p, 0], 8 * i)
  }
  return out
}
const exactPlaces = () => {
  const out = new Float32Array(3 * 32400)
  for (let c = 0; c < 32400; c++) {
    const x = c % 240, y = Math.floor(c / 240)
    const d = ((M[6]! * x) + (M[7]! * y)) + M[8]!
    const sx = (((M[0]! * x) + (M[1]! * y)) + M[2]!) / d, sy = (((M[3]! * x) + (M[4]! * y)) + M[5]!) / d
    const gx = f32(((sx * 2) / 239) - 1), gy = f32(((sy * 2) / 134) - 1)
    out.set([Math.min(Math.max(f32(f32(f32(gx + 1) / 2) * 239), 0), 239), Math.min(Math.max(f32(f32(f32(gy + 1) / 2) * 134), 0), 134), sx >= 0 && sx <= 239 && sy >= 0 && sy <= 134 ? 1 : 0], 3 * c)
  }
  return out
}

describe('the card\'s arithmetic check', () => {
  const pairs = operands()
  it('operands whose sums, products and quotients carry a rounding error', () => {
    let sums = 0, prods = 0
    for (let i = 0; i < pairs.length / 3; i++) {
      const a = pairs[3 * i]!, b = pairs[3 * i + 1]!
      if (f32(a + b) !== a + b) sums++
      if (f32(a * b) !== a * b) prods++
    }
    expect(sums).toBeGreaterThan(32)
    expect(prods).toBeGreaterThan(32)
  })
  it('an exact card passes', () => {
    expect(offOf(pairs, exactWords(pairs), exactPlaces(), M)).toEqual([])
  })
  it.for([4, 5])('rejects a NaN in quotient word %i', (slot) => {
    const words = exactWords(pairs)
    words[slot] = NaN
    expect(offOf(pairs, words, exactPlaces(), M).join()).toContain('a quotient')
  })
  it('a lost low part of a sum, a product or a quotient, an unfused remainder, a place an ulp off: each caught', () => {
    const cases: [number, string][] = [[1, 'a sum'], [3, 'a product'], [5, 'a quotient'], [6, 'a fused multiply-add']]
    for (const [slot, what] of cases) {
      const w = exactWords(pairs)
      // the first pair whose part is not 0, as a driver that simplifies it away gives it
      const i = Array.from({ length: pairs.length / 3 }, (_, k) => k).find((k) => w[8 * k + slot] !== 0)!
      w[8 * i + slot] = 0
      expect(offOf(pairs, w, exactPlaces(), M).join()).toContain(what)
    }
    const p = exactPlaces()
    p[3 * 5000] = f32(p[3 * 5000]! + 2 ** -16)
    expect(offOf(pairs, exactWords(pairs), p, M)).toEqual(['1 places of 32400'])
  })
  it('a place on a near tie (cell 7256 of this matrix: its grid row 2.98e-8 from both f32 neighbours) may round either way', () => {
    const p = exactPlaces()
    // the grid row of cell 7256 in doubles, and the f32 on the far side of it: what an exact card may give
    const x = 7256 % 240, y = Math.floor(7256 / 240)
    const d = ((M[6]! * x) + (M[7]! * y)) + M[8]!
    const gyd = ((((M[3]! * x) + (M[4]! * y)) + M[5]!) / d * 2) / 134 - 1
    const near = f32(gyd), step = Math.abs(near) * 2 ** -23
    const far = [f32(near + step), f32(near - step)].sort((a, b) => Math.abs(a - gyd) - Math.abs(b - gyd))[0]!
    expect(Math.abs(Math.abs(gyd - near) - Math.abs(gyd - far))).toBeLessThan(1e-14)
    p[3 * 7256 + 1] = Math.min(Math.max(f32(f32(f32(far + 1) / 2) * 134), 0), 134)
    expect(p[3 * 7256 + 1]).not.toBe(exactPlaces()[3 * 7256 + 1])
    expect(offOf(pairs, exactWords(pairs), p, M)).toEqual([])
    // (link3) and no third value there: the f32 one ulp beyond either neighbour's place is caught, and the one between
    // the two places (they lie 2 ulps apart; the reviews of b9ab7d3 and b4865c5: looser rules passed)
    const both = [p[3 * 7256 + 1]!, exactPlaces()[3 * 7256 + 1]!].sort((a, b) => a - b)
    const bits = new DataView(new ArrayBuffer(4))
    const ulps = (f: number, by: number) => { bits.setFloat32(0, f); bits.setUint32(0, bits.getUint32(0) + by); return bits.getFloat32(0) }
    expect(ulps(both[0]!, 2)).toBe(both[1])
    for (const beyond of [ulps(both[1]!, 1), ulps(both[0]!, -1), ulps(both[0]!, 1)]) {
      p[3 * 7256 + 1] = beyond
      expect(offOf(pairs, exactWords(pairs), p, M)).toEqual(['1 places of 32400'])
    }
  })
})

describe('the words\' text', () => {
  it('is compiled in the mode it is given (pin1, step 5b): the switch\'s line of that mode, then arithmetic.wgsl', () => {
    for (const mode of ['card', 'exact'] as const) {
      for (const cold of [0, 12345]) {
        const text = wordsCode(mode, cold)
        expect(text.split('\n')[0], `${mode} ${cold}`).toBe(fusedLine(mode))
        expect(text.match(/FUSED_BY_CARD: bool =/g), `${mode} ${cold}: one line`).toHaveLength(1)
        expect(text.includes('fn pinnedWords('), `${mode} ${cold}`).toBe(true)
      }
    }
    expect(wordsCode('card', 0).slice(fusedLine('card').length)).toBe(wordsCode('exact', 0).slice(fusedLine('exact').length))
  })

  // (pin1, step 5c; step 5b's verifier V4) and the words' pipeline makes its module of that text in its own mode: a
  // device that keeps the code it is given (no GPU), each mode and salt on a device of its own
  it('is the module the words\' pipeline makes, in the mode the pipeline is given', async () => {
    for (const mode of ['card', 'exact'] as const) {
      for (const cold of [0, 12345]) {
        const codes: string[] = []
        const device = {
          pushErrorScope: () => {},
          popErrorScope: async () => null,
          createShaderModule: ({ code }: { code: string }) => { codes.push(code); return { getCompilationInfo: async () => ({ messages: [] }) } },
          createComputePipelineAsync: async () => ({}),
        } as unknown as GPUDevice
        await wordsPipeline(device, cold, mode)
        expect(codes, `${mode} ${cold}`).toEqual([wordsCode(mode, cold)])
      }
    }
  })
})
