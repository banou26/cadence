/// <reference types="node" />
import { readdirSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterEach, describe, expect, it } from 'vite-plus/test'

import * as P from '../../src/link/pinned.ts'
import { arithmetic, askFused, FUSED, fusedLine, fusedMode } from '../../src/wgsl/arithmetic.ts'

// (pin1, step 5b) THE SWITCH of a fused step (arithmetic.wgsl fmaP): one const, FUSED_BY_CARD, which the host writes in
// one place (src/wgsl/arithmetic.ts) before the file wherever a module is joined; the card's own fma by default.

const WEB = join(import.meta.dirname, '..', '..')
const FILE = readFileSync(join(WEB, 'src', 'wgsl', 'arithmetic.wgsl'), 'utf8')
const code = (text: string) => text.replace(/\/\/[^\n]*/g, '')

afterEach(() => askFused())

describe('the switch of a fused step', () => {
  it('is one const line written before the file, true for the card\'s own fma, false for fmaExact', () => {
    expect(fusedLine('card')).toBe('const FUSED_BY_CARD: bool = true;')
    expect(fusedLine('exact')).toBe('const FUSED_BY_CARD: bool = false;')
    expect(arithmetic('card')).toBe(`const FUSED_BY_CARD: bool = true;\n${FILE}`)
    expect(arithmetic('exact')).toBe(`const FUSED_BY_CARD: bool = false;\n${FILE}`)
    // the file itself declares no FUSED_BY_CARD (a module made from it alone does not compile) and reads it in fmaP only
    expect(code(FILE).match(/FUSED_BY_CARD/g)).toHaveLength(1)
    expect(code(FILE)).toContain('fn fmaP(a: f32, b: f32, c: f32, z: f32) -> f32 {\n  if (FUSED_BY_CARD) { return pin(fma(a, b, c), z); }\n  return fmaExact(a, b, c, z);\n}')
    expect(code(FILE)).not.toMatch(/\boverride\s+FUSED_BY_CARD|var<uniform>[^;]*FUSED/)
  })

  it('takes the card\'s own fma by default, and the mode a session asks until it is asked back', () => {
    expect(FUSED).toBe('card')
    expect(fusedMode()).toBe('card')
    expect(arithmetic().startsWith('const FUSED_BY_CARD: bool = true;\n')).toBe(true)
    askFused('exact')
    expect(fusedMode()).toBe('exact')
    expect(arithmetic().startsWith('const FUSED_BY_CARD: bool = false;\n')).toBe(true)
    askFused()
    expect(fusedMode()).toBe('card')
  })

  it('is the one way the library and the harness join arithmetic.wgsl: no other file imports the file itself', () => {
    const joined: string[] = [], raw: string[] = []
    for (const dir of ['src', 'harness']) {
      for (const path of readdirSync(join(WEB, dir), { recursive: true }) as string[]) {
        if (!path.endsWith('.ts')) continue
        const text = readFileSync(join(WEB, dir, path), 'utf8')
        if (/arithmetic\.wgsl\?raw/.test(text)) raw.push(`${dir}/${path}`)
        if (/import \{ [^}]*\barithmetic\b[^}]* \} from '[./]+(src\/)?wgsl\/arithmetic\.ts'/.test(text)) joined.push(`${dir}/${path}`)
      }
    }
    // the switch's own module, and the kernel words' harness, which plants faults in the file's text and joins it by
    // arithmetic(mode, text)
    expect(raw.sort()).toEqual(['harness/kernels.ts', 'src/wgsl/arithmetic.ts'])
    expect(readFileSync(join(WEB, 'harness', 'kernels.ts'), 'utf8')).toContain("arithmetic(mode, texts?.['arithmetic.wgsl'] ?? text('arithmetic.wgsl', plant))")
    expect(joined.length, 'the scan found no module joined, so it proves nothing').toBeGreaterThan(20)
  })

  it('is the one way to a fused step: mix4P and the bilinear call fmaP three times, and fmaExact only where named', () => {
    // every call of fmaP, fmaExact and fma in every WGSL file, by the function that holds it. A fused step of the
    // reference that called fmaExact or fma itself would keep its own mode whatever the switch says (a mixed session).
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
    // not a fused step of the reference); the words: their fmaExact case, their control of the card's own fma (op 104)
    // and the bilinear's chain as maps.wgsl writes it. The other fma calls are arithmetic.wgsl's own (the fused steps the plan names, and pinned operations made by fma)
    expect(calls['arithmetic.wgsl mix4P']).toEqual({ fmaP: 3 })
    expect(calls['vote.wgsl carry']).toEqual({ fmaP: 3 })
    expect(calls['vote.wgsl arith']).toEqual({ fmaP: 1 })
    expect(calls['maps.wgsl bilinear']).toEqual({ fmaP: 3 })
    expect(calls['arithmetic.wgsl samplePositionP']).toEqual({ fmaExact: 1 })
    expect(calls['arithmetic.wgsl fmaP']).toEqual({ fma: 1, fmaExact: 1 })
    expect(calls['words.wgsl pinnedWords']).toEqual({ fma: 1, fmaExact: 1, fmaP: 6 })
    const exact = Object.entries(calls).filter(([, c]) => c.fmaExact).map(([f]) => f).sort()
    expect(exact).toEqual(['arithmetic.wgsl fmaP', 'arithmetic.wgsl samplePositionP', 'words.wgsl pinnedWords'])
    const fmaP = Object.entries(calls).filter(([, c]) => c.fmaP).map(([f]) => f).sort()
    expect(fmaP).toEqual(['arithmetic.wgsl mix4P', 'maps.wgsl bilinear', 'vote.wgsl arith', 'vote.wgsl carry', 'words.wgsl pinnedWords'])
  })

  it('needs no mode in the model: a true fused step and fmaExact are the same number (the model\'s fmaExact)', () => {
    // in the mode 'card' a card whose fma is a true fma gives a b + c rounded once (fmaRef, BigInt); in the mode 'exact'
    // every card gives fmaExact. The model the kernel words hold both modes to is P.fmaExact: it is fmaRef on every case,
    // among them cases where a product rounded before its sum gives another f32
    let s = 20261236
    const next = () => { s ^= s << 13; s >>>= 0; s ^= s >>> 17; s ^= s << 5; s >>>= 0; return s }
    const r = (lo: number, hi: number) => P.ofBits(((next() & 0x80000000) | ((lo + (next() % (hi - lo + 1)) + 127) << 23) | (next() & 0x7fffff)) >>> 0)
    let split = 0
    for (let k = 0; k < 20000; k++) {
      const a = r(-20, 4), b = r(-20, 4), c = r(-30, 4)
      const fused = P.fmaRef(a, b, c)
      for (const mode of ['card', 'exact'] as const) expect(P.fmaExact(a, b, c), `${mode} ${a} ${b} ${c}`).toBe(fused)
      if (P.padd(P.pmul(a, b), c) !== fused) split++
    }
    expect(split).toBeGreaterThan(1000)
  })
})
