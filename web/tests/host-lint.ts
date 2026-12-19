/// <reference types="node" />
import { existsSync, readFileSync, statSync } from 'node:fs'
import { dirname, join, relative, resolve } from 'node:path'

/** The host lint (pin1, step 0b): over the TypeScript that decides (every file the worker's entry reaches by its
 * imports), it counts per file the functions ECMA-262 leaves implementation-approximated, and `**` with an operand that
 * is not a literal, so that a ratchet can only let the counts fall until the decision path holds none. No dependency: a
 * small tokenizer written here (comments, strings, templates and regular expressions are told from code). */

/** ECMA-262 21.3.2 ("implementation-approximated"): a browser may give other bits than another browser or than Node. */
export const APPROXIMATED = ['hypot', 'pow', 'sin', 'cos', 'tan', 'asin', 'acos', 'atan', 'atan2', 'sinh', 'cosh', 'tanh',
  'asinh', 'acosh', 'atanh', 'exp', 'expm1', 'log', 'log1p', 'log2', 'log10', 'cbrt']
/** Exact by the specification: rounding to an integer, sign, extremes, the float32 and float16 roundings (correctly
 * rounded), integer helpers, the constants, and sqrt (ECMA-262 21.3.2.33 returns 𝔽 of the exact root, that is correctly
 * rounded, as IEEE 754 requires; checked in Node on random and constructed doubles, see host-lint.test.ts). Any other
 * Math member (random, a future one) is counted as its own kind. */
export const EXACT = ['abs', 'ceil', 'floor', 'round', 'trunc', 'sign', 'max', 'min', 'fround', 'f16round', 'clz32',
  'imul', 'sqrt', 'PI', 'E', 'LN2', 'LN10', 'LOG2E', 'LOG10E', 'SQRT1_2', 'SQRT2']

/** The names of the global object: `self.Math` in a worker is Math. */
const GLOBALS = ['globalThis', 'self', 'window']

export type Tok ={ k: 'id' | 'num' | 'str' | 'tmpl' | 'regex' | 'op', v: string, line: number }

const PUNCT = ['>>>=', '...', '===', '!==', '**=', '<<=', '>>=', '>>>', '&&=', '||=', '??=', '=>', '==', '!=', '<=', '>=',
  '&&', '||', '??', '?.', '++', '--', '+=', '-=', '*=', '/=', '%=', '&=', '|=', '^=', '**', '<<', '>>']
/** after these a `/` starts a regular expression */
const BEFORE_REGEX = new Set(['return', 'typeof', 'case', 'do', 'else', 'in', 'of', 'new', 'delete', 'void', 'throw',
  'instanceof', 'yield', 'await'])

export const tokenize = (text: string): Tok[] => {
  const out: Tok[] = []
  let i = 0
  let line = 1
  // each open brace: true when it opened a template substitution
  const braces: boolean[] = []
  const template = () => {
    // from just after a backtick or a closing brace of a substitution, to the closing backtick or the next `${`
    const start = i
    while (i < text.length) {
      const c = text[i]!
      if (c === '\\') { i += 2; continue }
      if (c === '\n') line++
      if (c === '`') { i++; out.push({ k: 'tmpl', v: text.slice(start, i - 1), line }); return }
      if (c === '$' && text[i + 1] === '{') {
        out.push({ k: 'tmpl', v: text.slice(start, i), line })
        i += 2
        braces.push(true)
        return
      }
      i++
    }
    throw new Error(`unterminated template at line ${line}`)
  }
  const regexAllowed = () => {
    const p = out[out.length - 1]
    if (!p) return true
    if (p.k === 'num' || p.k === 'str' || p.k === 'tmpl' || p.k === 'regex') return false
    if (p.k === 'id') return BEFORE_REGEX.has(p.v)
    // TypeScript's non-null assertion `x!` ends an operand
    const pp = out[out.length - 2]
    if (p.v === '!' && pp && (pp.k === 'id' || pp.v === ')' || pp.v === ']') && !BEFORE_REGEX.has(pp.v)) return false
    return ![')', ']', '}', '++', '--'].includes(p.v)
  }
  while (i < text.length) {
    const c = text[i]!
    if (c === '\n') { line++; i++; continue }
    if (/\s/.test(c)) { i++; continue }
    if (text.startsWith('//', i)) {
      while (i < text.length && text[i] !== '\n') i++
      continue
    }
    if (text.startsWith('/*', i)) {
      const end = text.indexOf('*/', i + 2)
      for (const ch of text.slice(i, end < 0 ? text.length : end)) if (ch === '\n') line++
      i = end < 0 ? text.length : end + 2
      continue
    }
    if (c === '"' || c === "'") {
      const start = i++
      while (i < text.length && text[i] !== c) {
        if (text[i] === '\\') i++
        else if (text[i] === '\n') throw new Error(`unterminated string at line ${line}`)
        i++
      }
      i++
      out.push({ k: 'str', v: text.slice(start + 1, i - 1), line })
      continue
    }
    if (c === '`') {
      i++
      template()
      continue
    }
    if (c === '{') { braces.push(false); out.push({ k: 'op', v: c, line }); i++; continue }
    if (c === '}') {
      if (braces.pop()) { i++; template(); continue }
      out.push({ k: 'op', v: c, line })
      i++
      continue
    }
    if (/[0-9]/.test(c) || (c === '.' && /[0-9]/.test(text[i + 1] ?? ''))) {
      const m = /^(0[xXoObB][0-9a-fA-F_]+n?|(?:[0-9][0-9_]*\.?[0-9_]*|\.[0-9][0-9_]*)(?:[eE][+-]?[0-9_]+)?n?)/.exec(text.slice(i))!
      out.push({ k: 'num', v: m[0], line })
      i += m[0].length
      continue
    }
    if (/[A-Za-z_$]/.test(c)) {
      const m = /^[A-Za-z0-9_$]+/.exec(text.slice(i))!
      out.push({ k: 'id', v: m[0], line })
      i += m[0].length
      continue
    }
    if (c === '/' && regexAllowed()) {
      const start = i++
      let cls = false
      while (i < text.length) {
        const ch = text[i]!
        if (ch === '\\') { i += 2; continue }
        if (ch === '\n') throw new Error(`unterminated regular expression at line ${line}`)
        if (ch === '[') cls = true
        else if (ch === ']') cls = false
        else if (ch === '/' && !cls) break
        i++
      }
      i++
      while (/[a-z]/.test(text[i] ?? '')) i++
      out.push({ k: 'regex', v: text.slice(start, i), line })
      continue
    }
    const p = PUNCT.find((q) => text.startsWith(q, i)) ?? c
    out.push({ k: 'op', v: p, line })
    i += p.length
  }
  return out
}

// ---------------------------------------------------------------------------------------------------------------
// the closure of imports

export type Edge = { from: string, to: string, typeOnly: boolean, spec: string }

/** the module specifiers a file names: static imports and re-exports (type-only marked), dynamic imports, and
 * new URL('...', import.meta.url) */
export const specifiers = (toks: Tok[]): { spec: string, typeOnly: boolean }[] => {
  const out: { spec: string, typeOnly: boolean }[] = []
  // an import or export clause from toks[j]: `type`?, then names, `{ ... }`, `* as x` joined by commas, then `from 'x'`
  const clause = (j: number) => {
    let typeOnly = false
    if (toks[j]?.v === 'type' && toks[j + 1]?.v !== 'from' && toks[j + 1]?.v !== ',') { typeOnly = true; j++ }
    for (;;) {
      if (toks[j]?.v === '{') {
        let depth = 0
        do {
          if (toks[j]!.v === '{') depth++
          if (toks[j]!.v === '}') depth--
          j++
        } while (depth > 0 && j < toks.length)
      } else if (toks[j]?.v === '*') {
        j += toks[j + 1]?.v === 'as' ? 3 : 1
      } else if (toks[j]?.k === 'id' && toks[j]!.v !== 'from') {
        j++
      }
      if (toks[j]?.v !== ',') break
      j++
    }
    if (toks[j]?.v === 'from' && toks[j + 1]?.k === 'str') out.push({ spec: toks[j + 1]!.v, typeOnly })
  }
  for (let i = 0; i < toks.length; i++) {
    const t = toks[i]!
    const prev = toks[i - 1]
    const next = toks[i + 1]
    if (t.k !== 'id' || prev?.v === '.' || prev?.v === '?.') continue
    if (t.v === 'import' && next?.v === '(' && toks[i + 2]?.k === 'str') out.push({ spec: toks[i + 2]!.v, typeOnly: false })
    else if (t.v === 'import' && next?.k === 'str') out.push({ spec: next.v, typeOnly: false })
    else if (t.v === 'import' && next?.v !== '(' && next?.v !== '.') clause(i + 1)
    else if (t.v === 'export' && (next?.v === '{' || next?.v === '*' || (next?.v === 'type' && ['{', '*'].includes(toks[i + 2]?.v ?? '')))) clause(i + 1)
    else if (t.v === 'URL' && prev?.v === 'new' && next?.v === '(' && toks[i + 2]?.k === 'str' && toks[i + 3]?.v === ',' &&
      toks[i + 4]?.v === 'import' && toks[i + 6]?.v === 'meta') out.push({ spec: toks[i + 2]!.v, typeOnly: false })
  }
  return out
}

const resolveSpec = (from: string, spec: string): string | undefined => {
  if (!spec.startsWith('.')) return undefined
  const bare = spec.replace(/\?.*$/, '')
  const base = resolve(dirname(from), bare)
  // TypeScript resolves './x.js' to './x.ts'
  const ts = base.endsWith('.js') ? `${base.slice(0, -3)}.ts` : base
  for (const p of [base, ts, `${base}.ts`, join(base, 'index.ts')]) if (existsSync(p) && statSync(p).isFile()) return p
  return base
}

export type Closure = { files: string[], edges: Edge[], typeOnly: string[], external: string[], missing: string[], other: string[] }

/** every file reachable from the entry through import statements (type-only imports followed too, and marked) */
export const closure = (entry: string): Closure => {
  const seen = new Set<string>([entry])
  const runtime = new Set<string>([entry])
  const edges: Edge[] = []
  const external = new Set<string>(), missing = new Set<string>(), other = new Set<string>()
  const queue = [entry]
  while (queue.length) {
    const file = queue.shift()!
    let toks: Tok[]
    try {
      toks = tokenize(readFileSync(file, 'utf8'))
    } catch (e) {
      throw new Error(`${file}: ${(e as Error).message}`)
    }
    for (const { spec, typeOnly } of specifiers(toks)) {
      const to = resolveSpec(file, spec)
      if (!to) { external.add(spec); continue }
      if (!existsSync(to)) { missing.add(`${spec} (from ${file})`); continue }
      if (!to.endsWith('.ts')) { other.add(to); continue }
      edges.push({ from: file, to, typeOnly, spec })
      if (!seen.has(to)) { seen.add(to); queue.push(to) }
    }
  }
  // the files reached by runtime edges alone
  let grew = true
  while (grew) {
    grew = false
    for (const e of edges) if (!e.typeOnly && runtime.has(e.from) && !runtime.has(e.to)) { runtime.add(e.to); grew = true }
  }
  const files = [...seen].sort()
  return { files, edges, typeOnly: files.filter((f) => !runtime.has(f)), external: [...external].sort(), missing: [...missing].sort(), other: [...other].sort() }
}

// ---------------------------------------------------------------------------------------------------------------
// the count

export type HostSite = { line: number, kind: string }

/** the approximated uses in one file: Math.<approximated> (and any Math member not known exact), Math used other than
 * as Math.<name> (an alias would hide a call), and ** or **= with an operand that is not a numeric literal */
export const countHost = (text: string): { counts: Record<string, number>, sites: HostSite[] } => {
  const toks = tokenize(text)
  const sites: HostSite[] = []
  const member = (i: number) => toks[i]?.v === '.' || toks[i]?.v === '?.'
  toks.forEach((t, i) => {
    const prev = toks[i - 1], next = toks[i + 1]
    // Math itself, or reached through the global object (globalThis.Math, self.Math in a worker, window.Math)
    const global = member(i - 1) && toks[i - 2]?.k === 'id' && GLOBALS.includes(toks[i - 2]!.v) && !member(i - 3)
    if (t.k === 'id' && t.v === 'Math' && (!member(i - 1) || global)) {
      if ((next?.v === '.' || next?.v === '?.') && toks[i + 2]?.k === 'id') {
        const name = toks[i + 2]!.v
        if (!EXACT.includes(name)) sites.push({ line: t.line, kind: `Math.${name}` })
      } else if (!(prev?.v === 'typeof')) {
        sites.push({ line: t.line, kind: 'Math alias' })
      }
    }
    // an object indexed by the string 'Math' (globalThis['Math']): an alias the lint cannot follow
    if (t.k === 'str' && t.v === 'Math' && prev?.v === '[' && next?.v === ']') sites.push({ line: t.line, kind: 'Math alias' })
    if (t.k === 'op' && t.v === '**=') sites.push({ line: t.line, kind: '**' })
    if (t.k === 'op' && t.v === '**') {
      const left = prev?.k === 'num'
      let j = i + 1
      if (toks[j]?.v === '-' || toks[j]?.v === '+') j++
      const after = toks[j + 1]?.v
      const right = toks[j]?.k === 'num' && !['**', '.', '[', '(', '?.'].includes(after ?? '')
      if (!(left && right)) sites.push({ line: t.line, kind: '**' })
    }
  })
  const counts: Record<string, number> = {}
  for (const s of sites) counts[s.kind] = (counts[s.kind] ?? 0) + 1
  return { counts: Object.fromEntries(Object.entries(counts).sort(([a], [b]) => a.localeCompare(b))), sites }
}

export const relativeTo = (root: string, files: string[]) => files.map((f) => relative(root, f))
