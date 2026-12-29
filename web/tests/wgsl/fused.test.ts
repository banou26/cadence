/// <reference types="node" />
import { readdirSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vite-plus/test'

const WEB = join(import.meta.dirname, '..', '..')
const code = (text: string) => text.replace(/\/\/[^\n]*/g, '')

describe('fmaP of arithmetic.wgsl', () => {
  it('keeps the three calls in each filter and uses fmaExact only where named', () => {
    // every call of fmaP, fmaExact and fma in every WGSL file, by the function that holds it
    const dir = join(WEB, 'src', 'wgsl')
    const calls: Record<string, Record<string, number>> = {}
    for (const file of readdirSync(dir).filter((f) => f.endsWith('.wgsl')).sort()) {
      const text = code(readFileSync(join(dir, file), 'utf8'))
      for (const m of text.matchAll(/\bfn\s+(\w+)\s*\(/g)) {
        const i = text.indexOf('{', m.index)
        let depth = 0, end = i
        for (; end < text.length; end++) {
          if (text[end] === '{') depth++
          else if (text[end] === '}' && --depth === 0) break
        }
        for (const c of text.slice(i, end).matchAll(/\b(fmaP|fmaExact|fma)\s*\(/g)) {
          const at = (calls[`${file} ${m[1]}`] ??= {})
          at[c[1]!] = (at[c[1]!] ?? 0) + 1
        }
      }
    }
    // mix4P and the bilinear: three fmaP each, no fmaExact, no fma; samplePositionP: its one fmaExact (its correction is
    // not a fused step of the reference). The other fma calls are arithmetic.wgsl's own (the fused steps the plan names,
    // and pinned operations made by fma)
    expect(calls['arithmetic.wgsl mix4P']).toEqual({ fmaP: 3 })
    expect(calls['maps.wgsl bilinear']).toEqual({ fmaP: 3 })
    // A shift product takes +0 as its addend. Its accumulation rounds separately.
    expect(calls['shift.wgsl shiftProduct']).toEqual({ fmaP: 3 })
    const shift = code(readFileSync(join(dir, 'shift.wgsl'), 'utf8'))
    expect([...shift.matchAll(/\bfmaP\(v\.(\w), w, z, z\)/g)].map((match) => match[1])).toEqual(['x', 'y', 'z'])
    expect(calls['arithmetic.wgsl samplePositionP']).toEqual({ fmaExact: 1 })
    expect(calls['arithmetic.wgsl fmaP']).toEqual({ fma: 1 })
    const exact = Object.entries(calls).filter(([, c]) => c.fmaExact).map(([f]) => f).sort()
    expect(exact).toEqual(['arithmetic.wgsl samplePositionP'])
    const fmaP = Object.entries(calls).filter(([, c]) => c.fmaP).map(([f]) => f).sort()
    expect(fmaP).toEqual(['arithmetic.wgsl mix4P', 'maps.wgsl bilinear', 'shift.wgsl shiftProduct'])
  })
})
