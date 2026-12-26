/// <reference types="node" />
import { readFileSync } from 'node:fs'
import { join, relative } from 'node:path'
import { describe, expect, it } from 'vite-plus/test'

import { APPROXIMATED, closure, countHost, EXACT, specifiers, tokenize } from './host-lint.ts'
import { differences, format, stored, type Counts } from './ratchet.ts'

// pin1 step 0b: the host's decision path uses no function ECMA-262 leaves implementation-approximated and no `**` with an
// operand that is not a literal (a browser's V8 may give other bits than Node's or another browser's). This lint counts
// what is left per file and kind over every file the worker's entry reaches; the counts may only fall (host-counts.json).

const count = (text: string) => countHost(text).counts

describe('the host lint counts each refused construct (one fixture a kind)', () => {
  for (const name of APPROXIMATED) {
    it(`Math.${name}`, () => expect(count(`const y = Math.${name}(x, 2)`)).toEqual({ [`Math.${name}`]: 1 }))
  }
  const refused: [string, string, Record<string, number>][] = [
    ['** with a variable base', 'const y = x ** 2', { '**': 1 }],
    ['** with a variable exponent', 'const y = 2 ** x', { '**': 1 }],
    ['** with an expression for an operand', 'const y = 8 ** (1 - it / 9)', { '**': 1 }],
    ['**= (its left side is never a literal)', 'y **= 2', { '**': 1 }],
    ['** with a parenthesized literal (counted: the lint does not fold)', 'const y = (2) ** 3', { '**': 1 }],
    ['a chain of ** whose top has a variable', 'const y = 2 ** 3 ** x', { '**': 2 }],
    ['Math.random, any member not known exact', 'const y = Math.random()', { 'Math.random': 1 }],
    ['an optional call', 'const y = Math?.sin(x)', { 'Math.sin': 1 }],
    ['Math destructured (an alias hides the call)', 'const { sin } = Math', { 'Math alias': 1 }],
    ['Math indexed by a string', "const y = Math['sin'](x)", { 'Math alias': 1 }],
    ['Math passed on', 'const m = Math', { 'Math alias': 1 }],
    ['a call inside a template substitution', 'const s = `${Math.exp(x)} and ${`${y ** 2}`}`', { 'Math.exp': 1, '**': 1 }],
    ['a call after a division and a non-null assertion', 'const y = a! / 2 + Math.log(b) / c', { 'Math.log': 1 }],
    ['Math through globalThis', 'const y = globalThis.Math.sin(x)', { 'Math.sin': 1 }],
    ['Math through self (a worker\'s global object)', 'const y = self.Math.cos(x)', { 'Math.cos': 1 }],
    ['Math through window', 'const y = window.Math.tan(x)', { 'Math.tan': 1 }],
    ['Math through an optional global', 'const y = globalThis?.Math?.exp(x)', { 'Math.exp': 1 }],
    ['Math through a global, aliased', 'const m = self.Math', { 'Math alias': 1 }],
    ['Math indexed on a global object', "const y = globalThis['Math'].sin(x)", { 'Math alias': 1 }],
  ]
  for (const [name, text, counts] of refused) it(name, () => expect(count(text)).toEqual(counts))

  // (pin1-1, the repair) the specification's list written out here, apart from the lint's own: a member taken out of
  // APPROXIMATED (or put in EXACT) is still refused
  const SPEC = ['acos', 'acosh', 'asin', 'asinh', 'atan', 'atanh', 'atan2', 'cbrt', 'cos', 'cosh', 'exp', 'expm1', 'hypot',
    'log', 'log1p', 'log10', 'log2', 'pow', 'sin', 'sinh', 'tan', 'tanh']
  it('every member ECMA-262 21.3.2 leaves implementation-approximated, as the specification lists them', () => {
    expect(SPEC.filter((name) => (count(`const y = Math.${name}(x, 2)`)[`Math.${name}`] ?? 0) !== 1)).toEqual([])
    expect(SPEC.filter((name) => EXACT.includes(name))).toEqual([])
  })
})

describe('the host lint lets the allowed constructs pass', () => {
  const allowed: [string, string][] = [
    ['** of two literals', 'const y = 2 ** 32 + 2 ** -30 * 10 ** 3'],
    ['the exact members of Math', 'const y = Math.sqrt(Math.abs(Math.floor(Math.ceil(Math.round(Math.trunc(Math.fround(Math.max(Math.min(a, b), Math.PI))))))))'],
    ['words in strings, comments, templates and regular expressions', [
      "const a = 'Math.sin(x) and x ** 2'",
      'const b = "Math.exp(1)"',
      '// Math.hypot(a, b) and x ** y',
      '/* Math.pow(a, b) */',
      'const c = `Math.cos(x) ** 2`',
      'const d = /Math.sin|x ** 2/.test(s)',
      'const e = s.replace(/[/]Math.tan/g, "")',
    ].join('\n')],
    ['a member named Math of another object', 'const y = obj.Math.sin(x) + a.self.Math.cos(x)'],
  ]
  for (const [name, text] of allowed) it(name, () => expect(count(text)).toEqual({}))

  // ECMA-262 21.3.2.33 Math.sqrt: "Return 𝔽(the square root of ℝ(n))", the correctly rounded root, as IEEE 754
  // requires; sin, exp, hypot and the like return "an implementation-approximated Number value". What can be checked here
  // is Node's own V8: its root of each double is the nearest, by exact arithmetic on the two midpoints.
  it('Math.sqrt is correctly rounded in this engine (random and constructed doubles)', () => {
    const view = new DataView(new ArrayBuffer(8))
    const parts = (x: number): [bigint, bigint] => {
      view.setFloat64(0, x)
      const bits = view.getBigUint64(0)
      const e = Number((bits >> 52n) & 0x7ffn)
      const m = bits & 0xfffffffffffffn
      return e === 0 ? [m, -1074n] : [m | 0x10000000000000n, BigInt(e - 1075)]
    }
    // the sign of a * 2^p - b * 2^q, exactly
    const cmp = (a: bigint, p: bigint, b: bigint, q: bigint) => {
      const s = p < q ? p : q
      const l = a << (p - s), r = b << (q - s)
      return l < r ? -1 : l > r ? 1 : 0
    }
    const nearest = (x: number) => {
      const r = Math.sqrt(x)
      const [mr, er] = parts(r)
      const [mx, ex] = parts(x)
      // the midpoints (2 mr +- 1) 2^(er - 1), squared, against x; a root at a power of two has a closer lower midpoint
      const below = (mr & 0xfffffffffffffn) === 0n && er > -1074n ? [4n * mr - 1n, er - 2n] as const : [2n * mr - 1n, er - 1n] as const
      const hi = cmp(mx, ex, (2n * mr + 1n) ** 2n, 2n * (er - 1n))
      const lo = cmp(mx, ex, below[0] ** 2n, 2n * below[1])
      return hi <= 0 && lo >= 0
    }
    let seed = 12345
    const next = () => (seed = (seed * 1103515245 + 12345) >>> 0)
    const xs: number[] = []
    for (let i = 0; i < 100_000; i++) {
      view.setUint32(0, next() & 0x7fefffff)
      view.setUint32(4, next())
      xs.push(view.getFloat64(0))
    }
    // just above and below the squares of doubles and of midpoints
    for (let i = 0; i < 20_000; i++) {
      const r = 1 + next() / 2 ** 32
      for (const s of [r * r, (r + 2 ** -53) * (r + 2 ** -53)]) xs.push(s, s * (1 + 2 ** -52), s * (1 - 2 ** -53), s * 2 ** 600, s * 2 ** -900)
    }
    expect(xs.length).toBeGreaterThan(100_000)
    expect(xs.filter((x) => x > 0 && !nearest(x)).slice(0, 5)).toEqual([])
    // the check itself refuses a root one ulp off
    view.setFloat64(0, Math.sqrt(2))
    view.setBigUint64(0, view.getBigUint64(0) + 1n)
    const off = view.getFloat64(0)
    expect(cmp(...parts(2), (2n * parts(off)[0] - 1n) ** 2n, 2n * (parts(off)[1] - 1n))).toBe(-1)
  })
})

describe('the host lint follows imports', () => {
  it('reads each form of import and marks the type-only ones', () => {
    const text = [
      "import type { A } from './a.ts'",
      "import { b, type C } from './b.ts'",
      "import d, { e } from './d.ts'",
      "import * as f from './f.ts'",
      "import './g.ts'",
      "export * from './h.ts'",
      "export { i } from './i.ts'",
      "export type { J } from './j.ts'",
      "const k = await import('./k.ts')",
      "const w = new Worker(new URL('./l.ts', import.meta.url))",
      'export const m = import.meta.url',
      'export { n }',
    ].join('\n')
    expect(specifiers(tokenize(text))).toEqual([
      { spec: './a.ts', typeOnly: true }, { spec: './b.ts', typeOnly: false }, { spec: './d.ts', typeOnly: false },
      { spec: './f.ts', typeOnly: false }, { spec: './g.ts', typeOnly: false }, { spec: './h.ts', typeOnly: false },
      { spec: './i.ts', typeOnly: false }, { spec: './j.ts', typeOnly: true }, { spec: './k.ts', typeOnly: false },
      { spec: './l.ts', typeOnly: false },
    ])
  })
})

// ---------------------------------------------------------------------------------------------------------------
// the real decision path

const WEB = join(import.meta.dirname, '..')
const ENTRY = join(WEB, 'src', 'stream', 'worker.ts')
const path = closure(ENTRY)
const rel = (f: string) => relative(WEB, f)
const actual = {
  counts: Object.fromEntries(path.files.map((f) => [rel(f), countHost(readFileSync(f, 'utf8')).counts])) as Counts,
  unknown: {},
}
const COUNTS = join(import.meta.dirname, 'host-counts.json')

/** The files of the plan's "Host" decision (pin1 plan, step 1). */
const PLAN = ['link/solve.ts', 'gate/order.ts', 'analyse/shadow.ts', 'link/chains.ts', 'link/tracks.ts', 'link/card.ts',
  'link/measure.ts', 'seeds/align.ts', 'seeds/transform.ts', 'seeds/host.ts', 'analyse/cuts.ts', 'analyse/cuts-gpu.ts',
  'gate/seam.ts', 'gate/follows.ts', 'gate/holds.ts', 'record/track.ts'].map((f) => `src/${f}`)

describe('the decision path from the worker', () => {
  it('is found', () => {
    expect(path.files.length, 'the scan found no file at all, so it proves nothing').toBeGreaterThan(30)
    // (pin1 step 1) the counts reach zero on this path, so the guard is that the scan reads the files' Math at all:
    // every Math member it passes as exact (sqrt, fround, floor, max ...) is a token it saw
    const seen = path.files.reduce((n, f) => n + tokenize(readFileSync(f, 'utf8')).filter((t) => t.k === 'id' && t.v === 'Math').length, 0)
    expect(seen, 'the scan found no Math at all, so it proves nothing').toBeGreaterThan(100)
  })

  it('resolves every local import and checks the only package entry the worker uses', () => {
    expect(path.external).toEqual(['@banou/ponyfill/webgpu'])
    expect(path.missing).toEqual([])
    const waits = readFileSync(new URL(import.meta.resolve('@banou/ponyfill/webgpu')), 'utf8')
    expect(specifiers(tokenize(waits))).toEqual([])
    expect(count(waits)).toEqual({})
  })

  it('holds every file of the plan\'s host decision', () => {
    expect(PLAN.filter((f) => !path.files.map(rel).includes(f))).toEqual([])
  })

  it('counts no more and no fewer than host-counts.json (the ratchet)', () => {
    const s = stored(COUNTS, actual)
    expect(differences(s.counts, actual.counts), `the counts now:\n${format(actual)}`).toEqual([])
  })
})
