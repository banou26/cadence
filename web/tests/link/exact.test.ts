import { describe, expect, it, vi } from 'vite-plus/test'

import { f32 } from '../../src/host.ts'
import { finer, inverse } from '../../src/link/chains.ts'
import { exactOf, offOf, operands } from '../../src/link/exact.ts'
import { recorder } from '../render/recorder.ts'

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
  it('reads the projection coefficients once in the JavaScript fallback', () => {
    let loads = 0
    const matrix = new Proxy(M, { get(target, key) { loads++; return Reflect.get(target, key) } })
    expect(offOf(pairs, exactWords(pairs), exactPlaces(), matrix)).toEqual([])
    expect(loads).toBe(9)
  })

  it('uses the optional module for every place and preserves failures and their counts', () => {
    const made = vi.fn()
    const wrap = new Proxy(WebAssembly.Instance, {
      construct(target, args) {
        const instance = Reflect.construct(target, args)
        made(instance.exports)
        return instance
      },
    })
    const words = exactWords(pairs), places = exactPlaces()
    vi.stubGlobal('WebAssembly', { Module: WebAssembly.Module, Instance: wrap })
    try {
      expect(offOf(pairs, words, places)).toEqual([])
      expect(made).not.toHaveBeenCalled()
      expect(offOf(pairs, words, places, M, true)).toEqual([])
      expect(made).toHaveBeenCalledOnce()
      const current = made.mock.calls[0]![0]
      expect(current.memory.buffer.byteLength).toBe(6 * 65536)
      for (const i of [0, 5, 6, 239, 240, 32399]) places[3 * i + i % 3] = NaN
      words[1] = NaN
      expect(offOf(pairs, words, places, M, true)).toEqual(offOf(pairs, words, places))
      places.fill(NaN)
      expect(offOf(pairs, exactWords(pairs), places, M, true)).toEqual(['32400 places of 32400'])
      expect(places.every(Number.isNaN)).toBe(true)
    } finally { vi.unstubAllGlobals() }
  })

  it('keeps the full place check when WebAssembly is unavailable', () => {
    const blocked = vi.fn(function () { throw new Error('No Wasm') })
    const places = exactPlaces(), words = exactWords(pairs)
    vi.stubGlobal('WebAssembly', { Module: blocked })
    try {
      expect(offOf(pairs, words, places, M, true)).toEqual([])
      places[3 * 32399 + 1] = Infinity
      expect(offOf(pairs, words, places, M, true)).toEqual(['1 places of 32400'])
      expect(blocked).toHaveBeenCalled()
    } finally { vi.unstubAllGlobals() }
  })

  it.for([false, true])('a place on a near tie (cell 7256 of this matrix: its grid row 2.98e-8 from both f32 neighbours) may round either way (Wasm %s)', (wasm) => {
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
    expect(offOf(pairs, exactWords(pairs), p, M, wasm)).toEqual([])
    // (link3) and no third value there: the f32 one ulp beyond either neighbour's place is caught, and the one between
    // the two places (they lie 2 ulps apart; the reviews of b9ab7d3 and b4865c5: looser rules passed)
    const both = [p[3 * 7256 + 1]!, exactPlaces()[3 * 7256 + 1]!].sort((a, b) => a - b)
    const bits = new DataView(new ArrayBuffer(4))
    const ulps = (f: number, by: number) => { bits.setFloat32(0, f); bits.setUint32(0, bits.getUint32(0) + by); return bits.getFloat32(0) }
    expect(ulps(both[0]!, 2)).toBe(both[1])
    for (const beyond of [ulps(both[1]!, 1), ulps(both[0]!, -1), ulps(both[0]!, 1)]) {
      p[3 * 7256 + 1] = beyond
      expect(offOf(pairs, exactWords(pairs), p, M, wasm)).toEqual(['1 places of 32400'])
    }
  })
  it('has not run where the device reports an error of its own meanwhile', async () => {
    // the fake card's words are zeros: a check that ran calls it inexact
    const { g } = recorder()
    g.uncaptured.push('an earlier error')
    expect(await exactOf(g)).toMatchObject({ exact: false, ran: true })
    const { queue } = g.device, submit = queue.submit.bind(queue)
    queue.submit = (buffers) => { submit(buffers); g.uncaptured.push('out of memory\nand its trace') }
    expect(await exactOf(g)).toMatchObject({ exact: false, ran: false, why: 'a card error: out of memory' })
  })
})
