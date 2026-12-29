/// <reference types="node" />
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vite-plus/test'

import { EXPECTED, FIXTURE } from '../harness/host-word-data.ts'
import { hostReport, hostResults, hostWords, SINC_AT } from '../harness/host-word.ts'
import { sinc, taps, tapValues } from '../src/record/track.ts'
import { text, type Fixture } from '../tools/host-word.ts'

// (pin1, step 1) The host word: a fixture of the host's decision arithmetic whose results are stored to the bit. Here,
// in the unit project, which runs on the Mac (arm64) and on the PC (x86-64): equal on both means the two processors'
// engines compute the host's decisions alike. tests/pinned.gpu.test.ts runs the same word in the browser's own engine.

afterEach(() => { vi.restoreAllMocks() })

describe('the host word', () => {
  it('gives the stored results to the bit in this engine', () => {
    const r = hostReport()
    expect(r.why).toBeUndefined()
    expect({ ran: r.ran, differ: r.differ, first: r.first }).toEqual({ ran: true, differ: 0, first: [] })
    expect(r.cases).toBe(EXPECTED.length)
    expect(r.cases).toBeGreaterThan(150)
  })

  it('exercises each operation step 1 changed: the solve, the order, the fit, the tables, the taps, the digits', () => {
    const names = new Set(hostResults().map(([n]) => n.replace(/\[\d+\]$/, '')))
    for (const n of ['solve.rotations', 'solve.x', 'solve.run1', 'order.speed', 'order.apart', 'order.picks', 'fit.3', 'fit.5', 'lossInvs.6', 'lossInvs.10', 'zoom', 'hann.135', 'twiddles.135', 'blur.0.7', 'taps.0.3', 'pyFixed']) {
      expect(names.has(n), n).toBe(true)
    }
    // the order's frames apart: some, not every one (the slower track parts on some steps only)
    const apart = hostResults().filter(([n]) => n.startsWith('order.apart')).length
    expect(apart).toBeGreaterThan(0)
  })

  it('holds the kernel\'s doubles and the corners\' squares, where the float32 taps and the frames apart do not see', () => {
    // (pin1-1, the repair) Math.sin's sinc, or Math.hypot in the frames apart, put back: the word must part
    const stored = (prefix: string) => EXPECTED.filter(([n]) => n.startsWith(`${prefix}[`)).map(([, b]) => b)
    const word = (v: number) => { const d = new DataView(new ArrayBuffer(8)); d.setFloat64(0, v); return d.getBigUint64(0).toString(16).padStart(16, '0') }
    const sines = SINC_AT.map((x) => Math.sin(Math.PI * x) / (Math.PI * x))
    expect(stored('sinc')).toHaveLength(SINC_AT.length)
    expect(sines.map(word).filter((b, i) => b !== stored('sinc')[i]).length).toBeGreaterThan(SINC_AT.length / 2)
    const doubles = stored('taps.0.3.doubles')
    expect(doubles).toHaveLength(8)
    expect(tapValues(0.3, (x) => (x === 0 ? 1 : Math.sin(Math.PI * x) / (Math.PI * x))).map(word)).not.toEqual(doubles)
    const far = stored('order.far')
    expect(far.length).toBeGreaterThan(20)
    const roots = hostResults().filter(([n]) => n.startsWith('order.far[')).map(([, v]) => word(Math.sqrt(v)))
    expect(roots.filter((b, i) => b !== far[i]).length).toBeGreaterThan(far.length / 2)
  })

  it('shares a kernel series only for the same rounded remainder and preserves the eight tap words', () => {
    const fractions = [0, 1e-7, 0.1, 0.3, 0.5 - Number.EPSILON, 0.5, 0.5 + Number.EPSILON, 1 - Number.EPSILON, 1]
    const expected = fractions.map((f) => {
      const raw = Array.from({ length: 8 }, (_, i) => {
        const x = f - (i - 3)
        return Math.abs(x) < 4 ? sinc(x) * sinc(x / 4) : 0
      })
      const sum = raw.reduce((a, b) => a + b, 0)
      return raw.map((v) => v / sum)
    })
    using from = vi.spyOn(Float32Array, 'from')
    for (const [k, f] of fractions.entries()) {
      expect(tapValues(f)).toEqual(expected[k])
      expect(tapValues(f, (x) => sinc(x))).toEqual(expected[k])
      expect(taps(f)).toEqual(new Float32Array(expected[k]!))
    }
    expect(from).not.toHaveBeenCalled()
  })

  it('sees one result off by a bit, and a root one unit off in the engine', () => {
    const planted = EXPECTED.map(([n, b], i): readonly [string, string] => [n, i === 40 ? (BigInt(`0x${b}`) ^ 1n).toString(16).padStart(16, '0') : b])
    const r = hostReport(planted)
    expect(r.differ).toBe(1)
    expect(r.first[0]).toContain(EXPECTED[40]![0])
    // an engine whose root is one unit above (as an approximated hypot could be): the solve and the speed part
    const sqrt = Math.sqrt
    vi.spyOn(Math, 'sqrt').mockImplementation((x) => { const v = sqrt(x); return v === 0 ? v : v * (1 + 2 ** -52) })
    const off = hostReport()
    expect(off.differ).toBeGreaterThan(10)
    expect(off.first.some((f) => f.startsWith('solve.'))).toBe(true)
  })

  it('harness/host-word-data.ts is what tools/host-word.ts writes from its fixture', () => {
    const file = readFileSync(join(import.meta.dirname, '..', 'harness', 'host-word-data.ts'), 'utf8')
    const made = text(JSON.parse(JSON.stringify(FIXTURE)) as Fixture, hostWords()).replace(/\(node [^,]+, [^)]+\)/, file.match(/\(node [^,]+, [^)]+\)/)![0])
    expect(file === made, 'run node tools/host-word.ts --expect and commit the data').toBe(true)
  })
})
