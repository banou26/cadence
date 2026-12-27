/// <reference types="node" />
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vite-plus/test'

import { BLURS, EXP_SCALE, HANN, MADE, STEPS_8, TWIDDLES } from '../src/baked.ts'
import { gridOf } from '../src/analyse/cuts.ts'
import { gaussian } from '../src/gate/seam.ts'
import { lossInvs } from '../src/link/measure.ts'
import { hann } from '../src/seeds/host.ts'
import { twiddles } from '../src/seeds/transform.ts'
import { computed, differences, LENGTHS, moduleText, storedTables } from '../tools/bake.ts'

// (pin1, step 1) The host's tables that need Math.cos, Math.sin, Math.exp or a fractional power are stored in
// src/baked.ts (tools/bake.ts), so that no browser's own approximation of them reaches a decision. The stored values
// are held here to the formulas the library used before: on the machine that made them they must all be equal, and on
// any other one every value that differs is listed (that list is a finding about that engine's Math, not a failure of
// the tables: then the test names the engine and the values).

describe('the baked tables', () => {
  it('are what this node computes by the formulas of tools/bake.ts, value for value', async () => {
    const d = differences(await storedTables(), computed())
    const where = `node ${process.version} ${process.arch} (made by node ${MADE.node} ${MADE.arch})`
    expect(d, `${where}: ${d.length} values differ:\n${d.slice(0, 40).map((x) => `${x.table} ${x.key} [${x.i}] stored ${x.stored}, here ${x.now}`).join('\n')}`).toEqual([])
  })

  it('see a planted change: an entry moved one unit, an entry missing, a table missing', async () => {
    const stored = await storedTables()
    const moved = new Float32Array(stored.twiddles[960]!)
    moved[7] = Math.fround(moved[7]! * (1 + 2 ** -23))
    expect(differences({ ...stored, twiddles: { ...stored.twiddles, 960: moved } }, computed()).map((x) => [x.table, x.key, x.i])).toEqual([['twiddles', '960', 7]])
    expect(differences({ ...stored, steps: { ...stored.steps, 6: stored.steps[6]!.slice(0, 5) } }, computed()).map((x) => [x.table, x.key])).toEqual([['steps', '6']])
    expect(differences({ ...stored, zooms: {} }, computed())).toHaveLength(5)
  })

  it('src/baked.ts is the text tools/bake.ts writes', () => {
    const text = readFileSync(join(import.meta.dirname, '..', 'src', 'baked.ts'), 'utf8')
    // the node that made it is named in the text; this one may be another
    const mine = moduleText(computed()).replace(`(node ${process.version}, ${process.arch})`, `(node ${MADE.node}, ${MADE.arch})`)
      .replace(`node: ${JSON.stringify(process.version)}, arch: ${JSON.stringify(process.arch)}`, `node: ${JSON.stringify(MADE.node)}, arch: ${JSON.stringify(MADE.arch)}`)
    expect(text === mine, 'run node tools/bake.ts and commit src/baked.ts').toBe(true)
  })

  it('stores independent transform tables with the exact axes and negative zero', () => {
    const expected = computed().twiddles
    expect(new Set(LENGTHS.map((n) => TWIDDLES[n]!.buffer)).size).toBe(LENGTHS.length)
    for (const n of LENGTHS) {
      const t = TWIDDLES[n]!
      expect(t[1]).toBe(-0)
      if (n % 4) continue
      for (let k = 0; k < 4; k++) {
        const i = k * n / 2
        expect(t[i]).toBe(expected[n]![i])
        expect(t[i + 1]).toBe(expected[n]![i + 1])
      }
    }
  })

  it('hold the factors a butterfly shares: half a circle has the cosine -1, thirds and fifths are conjugates', () => {
    const shared: string[] = []
    for (const n of LENGTHS) {
      const t = TWIDDLES[n]!
      if (n % 2 === 0) expect(t[n], `${n}`).toBe(-1)
      for (const p of [3, 5]) {
        for (let k = 1; n % p === 0 && k < p / 2; k++) {
          const on = 2 * k * n / p, back = 2 * (p - k) * n / p
          expect([t[on], t[on + 1]], `${n}: ${k} of ${p}`).toEqual([t[back], -t[back + 1]!])
          shared.push(`${n} ${k}/${p}`)
        }
      }
    }
    expect(shared).toHaveLength(18)
  })

  it('are what the library reads: twiddles, Hann windows, loss scales, zooms and blurs', () => {
    for (const n of LENGTHS) {
      expect(twiddles(n)).toEqual(TWIDDLES[n])
      expect(hann(n)).toEqual(HANN[n])
    }
    // a fresh copy each call: a caller may write into it
    expect(twiddles(240)).not.toBe(TWIDDLES[240])
    expect(lossInvs(0.02, 6)).toEqual(STEPS_8[6]!.map((s) => Math.fround(1 / (0.02 * s))))
    expect(STEPS_8[10]![0]).toBe(8)
    expect(STEPS_8[10]![9]).toBe(1)
    expect(gridOf(0.025).cols[0]).toBe(Math.fround(-1 * EXP_SCALE['0.025']!))
    const g = gaussian(1.5)
    const sum = Math.fround(BLURS['1.5']![0]! + 2 * BLURS['1.5']!.subarray(1).reduce((s, v) => s + v, 0))
    expect(Array.from(g)).toEqual(Array.from(BLURS['1.5']!, (v) => Math.fround(v / sum)))
    expect(() => twiddles(100)).toThrow(RangeError)
    expect(() => lossInvs(1, 11)).toThrow(RangeError)
    expect(() => gridOf(0.01)).toThrow(RangeError)
    expect(() => gaussian(2)).toThrow(RangeError)
  })
})
