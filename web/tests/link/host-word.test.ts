/// <reference types="node" />
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vite-plus/test'

import { EXPECTED, FIXTURE } from '../../src/link/host-word-data.ts'
import { hostReport, hostResults, hostWords } from '../../src/link/host-word.ts'
import { text, type Fixture } from '../../tools/host-word.ts'

// (pin1, step 1) The host word: a fixture of the host's decision arithmetic whose results are stored to the bit. Here,
// in the unit project, which runs on the Mac (arm64) and on the PC (x86-64): equal on both means the two processors'
// engines compute the host's decisions alike. exactOf runs the same word in the browser's own engine (REPORT mode).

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

  it('src/link/host-word-data.ts is what tools/host-word.ts writes from its fixture', () => {
    const file = readFileSync(join(import.meta.dirname, '..', '..', 'src', 'link', 'host-word-data.ts'), 'utf8')
    const made = text(JSON.parse(JSON.stringify(FIXTURE)) as Fixture, hostWords()).replace(/\(node [^,]+, [^)]+\)/, file.match(/\(node [^,]+, [^)]+\)/)![0])
    expect(file === made, 'run node tools/host-word.ts --expect and commit the data').toBe(true)
  })
})
