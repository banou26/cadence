/** A typed lint of WGSL arithmetic (pin1, step 0b): it counts, per file and kind, the float operations a compiler may
 * fuse, regroup or approximate, so that a ratchet can only let the counts fall until the pinned files hold none. It
 * knows the type of every name (let, var, const, override, parameters, return types, struct fields, array elements,
 * swizzles, constructors, the built-in functions): integer arithmetic is not counted, and a name whose type it cannot
 * tell is counted as f32 and listed. No dependency: a tokenizer and a small typed walk written here. */

export type Role = 'pinned' | 'audited' | 'library' | 'presentation' | 'virtual'
export type Source = { name: string, text: string }
export type Site = { file: string, line: number, kind: string }
export type FileResult = { counts: Record<string, number>, unknown: string[], sites: Site[] }

/** The named functions of the plan (arithmetic.wgsl, step 2; step 3 added wholeP and luma16P; step 5 the twins biP,
 * mix4P, halfP and lumaP of bi, mix4, half and luma; step 5b fmaP, the one switch of a fused step). A value they return is pinned. Arithmetic inside their own bodies
 * in the library is theirs and is not counted here: lint.test.ts walks those bodies as a pinned file. */
export const NAMED = ['pin', 'pmul', 'padd', 'pin3', 'pin4', 'twoSumP', 'twoProdP', 'prcp', 'divN', 'divCR', 'divOdd',
  'pinSqrt', 'fmaExact', 'samplePositionP', 'wholeP', 'luma16P', 'biP', 'mix4P', 'halfP', 'lumaP', 'fmaP'] as const
/** The barriers themselves: one + - * written as their first argument is pinned there; a pinned first argument is
 * refused (it is no second barrier: an OR with zero twice is one OR; pin1, step 5c: with the XOR of before, two of them
 * cancelled after inlining). The lint cannot see an operation a compiler folds away (padd(0.0, x) on an unrolled loop's
 * first step, pmul(x, 1.0), padd(x, -0.0)), which puts two barriers next to each other: the OR keeps one of them
 * (src/wgsl/arithmetic.wgsl's header; tests/kernels.gpu.test.ts, `barrier`). */
const BARRIERS = new Set(['pin', 'pin3', 'pin4'])
/** (pin1, step 5c) the name the pinned part of arithmetic.wgsl is walked under (tests/wgsl/lint.test.ts): the one text
 * where fmaP's fma is allowed */
export const PINNED_PART = 'arithmetic.wgsl, pinned part'

type Scalar = 'f32' | 'f16' | 'i32' | 'u32' | 'bool' | 'af' | 'ai'
type Ty =
  | { k: 's', s: Scalar }
  | { k: 'v', n: number, s: Scalar }
  | { k: 'm', c: number, r: number, s: Scalar }
  | { k: 'a', e: Ty }
  | { k: 'st', name: string }
  | { k: 'atomic', s: Scalar }
  | { k: 'ptr', e: Ty }
  | { k: 'tex', s: Scalar }
  | { k: 'named', name: string }
  | { k: 'other' }
  | { k: 'u' }

const S = (s: Scalar): Ty => ({ k: 's', s })
const V = (n: number, s: Scalar): Ty => ({ k: 'v', n, s })
const UNKNOWN: Ty = { k: 'u' }
const OTHER: Ty = { k: 'other' }
const F32 = S('f32'), U32 = S('u32'), BOOL = S('bool')

// ---------------------------------------------------------------------------------------------------------------
// tokens

type Tok = { k: 'id' | 'num' | 'op', v: string, line: number }

const OPS = ['<<=', '>>=', '->', '+=', '-=', '*=', '/=', '%=', '&=', '|=', '^=', '<<', '>>', '<=', '>=', '==', '!=', '&&',
  '||', '++', '--']
const NUMBER = /0[xX](?:[0-9a-fA-F]+\.?[0-9a-fA-F]*|\.[0-9a-fA-F]+)(?:[pP][+-]?[0-9]+)?[fhiu]?|(?:[0-9]+\.[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?[fh]?|[0-9]+[eE][+-]?[0-9]+[fh]?|[0-9]+[fhiu]?/y
const IDENT = /[A-Za-z_][A-Za-z0-9_]*/y

export const tokenize = (text: string): Tok[] => {
  const out: Tok[] = []
  let i = 0
  let line = 1
  while (i < text.length) {
    const c = text[i]!
    if (c === '\n') { line++; i++; continue }
    if (c === ' ' || c === '\t' || c === '\r') { i++; continue }
    if (text.startsWith('//', i)) {
      while (i < text.length && text[i] !== '\n') i++
      continue
    }
    if (text.startsWith('/*', i)) {
      let depth = 0
      do {
        if (text.startsWith('/*', i)) { depth++; i += 2 } else if (text.startsWith('*/', i)) { depth--; i += 2 } else {
          if (text[i] === '\n') line++
          i++
        }
      } while (depth > 0 && i < text.length)
      continue
    }
    if (/[0-9]/.test(c) || (c === '.' && /[0-9]/.test(text[i + 1] ?? ''))) {
      NUMBER.lastIndex = i
      const m = NUMBER.exec(text)!
      out.push({ k: 'num', v: m[0], line })
      i += m[0].length
      continue
    }
    if (/[A-Za-z_]/.test(c)) {
      IDENT.lastIndex = i
      const m = IDENT.exec(text)!
      out.push({ k: 'id', v: m[0], line })
      i += m[0].length
      continue
    }
    const op = OPS.find((o) => text.startsWith(o, i)) ?? c
    out.push({ k: 'op', v: op, line })
    i += op.length
  }
  return out
}

const literalType = (v: string): Scalar => {
  const suffix = v[v.length - 1]
  if (/^0[xX]/.test(v)) {
    if (suffix === 'u') return 'u32'
    if (suffix === 'i') return 'i32'
    return /[.pP]/.test(v) ? (suffix === 'f' ? 'f32' : suffix === 'h' ? 'f16' : 'af') : 'ai'
  }
  if (suffix === 'u') return 'u32'
  if (suffix === 'i') return 'i32'
  if (suffix === 'f') return 'f32'
  if (suffix === 'h') return 'f16'
  return /[.eE]/.test(v) ? 'af' : 'ai'
}

// ---------------------------------------------------------------------------------------------------------------
// types

const SCALARS: Record<string, Scalar> = { f32: 'f32', f16: 'f16', i32: 'i32', u32: 'u32', bool: 'bool' }
const SHORT: Record<string, Scalar> = { f: 'f32', h: 'f16', i: 'i32', u: 'u32' }
const TEMPLATED = /^(vec[234]|mat[234]x[234]|array|atomic|ptr|bitcast|texture_\w+)$/

/** The predeclared type a name denotes without a template (vec4f, mat2x2f, f32), or undefined. */
const plainType = (name: string): Ty | undefined => {
  if (SCALARS[name]) return S(SCALARS[name])
  let m = /^vec([234])([fhiu])$/.exec(name)
  if (m) return V(Number(m[1]), SHORT[m[2]!]!)
  m = /^mat([234])x([234])([fh])$/.exec(name)
  if (m) return { k: 'm', c: Number(m[1]), r: Number(m[2]), s: SHORT[m[3]!]! }
  if (/^(sampler|sampler_comparison|texture_external|texture_depth\w*)$/.test(name)) return OTHER
  return undefined
}

const elem = (t: Ty): Scalar | undefined => (t.k === 's' || t.k === 'v' || t.k === 'm' || t.k === 'atomic') ? t.s : undefined
const isFloat = (s: Scalar | undefined) => s === 'f32' || s === 'f16' || s === 'af'
const isInt = (s: Scalar | undefined) => s === 'i32' || s === 'u32' || s === 'ai'
const concrete = (s: Scalar): Scalar => s === 'af' ? 'f32' : s === 'ai' ? 'i32' : s
const withScalar = (t: Ty, s: Scalar): Ty =>
  t.k === 's' ? S(s) : t.k === 'v' ? V(t.n, s) : t.k === 'm' ? { k: 'm', c: t.c, r: t.r, s } : t
const concretize = (t: Ty): Ty => {
  const s = elem(t)
  if (t.k === 'a') return { k: 'a', e: concretize(t.e) }
  return s && (t.k === 's' || t.k === 'v' || t.k === 'm') ? withScalar(t, concrete(s)) : t
}
/** The scalar two operands meet at: a concrete one wins over an abstract one. */
const unify = (a: Scalar, b: Scalar): Scalar => {
  if (a === b) return a
  if (a === 'af' || a === 'ai') return b === 'ai' ? a : b
  if (b === 'af' || b === 'ai') return a
  return a
}

/** The result type of + - * / % on two operands. An unknown operand takes the type of the other when that one is
 * concrete (WGSL converts nothing implicitly but abstract literals). */
const arith = (a: Ty, b: Ty, op: string): Ty => {
  if (a.k === 'u' && b.k === 'u') return UNKNOWN
  if (a.k === 'u') return elem(b) && !(elem(b) === 'af' || elem(b) === 'ai') ? b : UNKNOWN
  if (b.k === 'u') return elem(a) && !(elem(a) === 'af' || elem(a) === 'ai') ? a : UNKNOWN
  const sa = elem(a), sb = elem(b)
  if (!sa || !sb) return UNKNOWN
  const s = unify(sa, sb)
  if (op === '*' && a.k === 'm' && b.k === 'v') return V(a.r, s)
  if (op === '*' && a.k === 'v' && b.k === 'm') return V(b.c, s)
  if (op === '*' && a.k === 'm' && b.k === 'm') return { k: 'm', c: b.c, r: a.r, s }
  if (a.k === 'v' || a.k === 'm') return withScalar(a, s)
  if (b.k === 'v' || b.k === 'm') return withScalar(b, s)
  return S(s)
}

// ---------------------------------------------------------------------------------------------------------------
// the module scope of a file

type Range = [number, number]
type Param = { name: string, ty: Ty }
type FnDecl = { name: string, file: string, params: Param[], ret: Ty | undefined, body: Range }
/** `space`: a var's address space (uniform, storage, private, workgroup), or undefined */
type GlobalDecl = { name: string, file: string, kind: 'var' | 'const' | 'override', ty: Ty | undefined, init: Range | undefined, at: number, space?: string }
type FileDecls = {
  file: string, toks: Tok[],
  fns: Map<string, FnDecl>, globals: Map<string, GlobalDecl>, structs: Map<string, Map<string, Ty>>, aliases: Map<string, Ty>,
}

class Cursor {
  pos = 0
  /** a `>>` of which one `>` closed a template list */
  half = false
  readonly toks: Tok[]
  readonly end: number
  constructor(toks: Tok[], end = toks.length) {
    this.toks = toks
    this.end = end
  }
  get tok(): Tok { return this.pos < this.end ? this.toks[this.pos]! : { k: 'op', v: '<eof>', line: this.toks[this.end - 1]?.line ?? 0 } }
  get v() { return this.tok.v }
  peek(n = 1): string { return this.pos + n < this.end ? this.toks[this.pos + n]!.v : '<eof>' }
  next(): Tok {
    const t = this.tok
    this.pos++
    return t
  }
  eat(v: string): boolean {
    if (this.v === v) { this.pos++; return true }
    return false
  }
  expect(v: string) {
    if (!this.eat(v)) throw new Error(`expected ${v} at line ${this.tok.line}, found ${this.v}`)
  }
  /** one `>` closing a template list, splitting a `>>` or `>=` */
  closeAngle() {
    if (this.half) { this.half = false; this.pos++; return }
    if (this.v === '>>') { this.half = true; return }
    this.expect('>')
  }
  /** skip a balanced group from an opening bracket */
  skipGroup() {
    const open = this.v
    const close = open === '(' ? ')' : open === '[' ? ']' : open === '{' ? '}' : '>'
    let depth = 0
    do {
      const v = this.next().v
      if (v === open) depth++
      else if (v === close) depth--
      else if (open === '<' && v === '>>') depth -= 2
    } while (depth > 0 && this.pos < this.end)
  }
  skipAttributes() {
    while (this.v === '@') {
      this.next()
      this.next()
      if (this.tok.v === '(') this.skipGroup()
    }
  }
}

/** a type expression; a name that is not predeclared stays `named` until a module resolves it */
const parseType = (c: Cursor): Ty => {
  const name = c.next().v
  const plain = plainType(name)
  if (c.v !== '<') return plain ?? { k: 'named', name }
  if (/^vec[234]$/.test(name)) {
    c.next()
    const e = parseType(c)
    c.closeAngle()
    return V(Number(name[3]), elem(e) ?? 'f32')
  }
  if (/^mat[234]x[234]$/.test(name)) {
    c.next()
    const e = parseType(c)
    c.closeAngle()
    return { k: 'm', c: Number(name[3]), r: Number(name[5]), s: elem(e) ?? 'f32' }
  }
  if (name === 'array') {
    c.next()
    const e = parseType(c)
    if (c.eat(',')) {
      // the count: skip to the closing angle at depth 0
      let depth = 0
      while (c.pos < c.end) {
        const v = c.tok.v
        if (depth === 0 && (v === '>' || v === '>>')) break
        if (v === '(') depth++
        if (v === ')') depth--
        c.next()
      }
    }
    c.closeAngle()
    return { k: 'a', e }
  }
  if (name === 'atomic') {
    c.next()
    const e = parseType(c)
    c.closeAngle()
    return { k: 'atomic', s: elem(e) ?? 'u32' }
  }
  if (name === 'ptr') {
    c.next()
    c.next()
    c.expect(',')
    const e = parseType(c)
    if (c.eat(',')) c.next()
    c.closeAngle()
    return { k: 'ptr', e }
  }
  if (name.startsWith('texture_storage')) {
    c.skipGroup()
    return { k: 'tex', s: 'f32' }
  }
  if (name.startsWith('texture_')) {
    c.next()
    const e = parseType(c)
    c.closeAngle()
    return { k: 'tex', s: elem(e) ?? 'f32' }
  }
  c.skipGroup()
  return { k: 'named', name }
}

const matching = (toks: Tok[], open: number): number => {
  let depth = 0
  for (let i = open; i < toks.length; i++) {
    if (toks[i]!.v === '{') depth++
    else if (toks[i]!.v === '}' && --depth === 0) return i
  }
  throw new Error(`no closing brace for line ${toks[open]!.line}`)
}

/** the module-scope declarations of one file; function bodies and initializers are kept as token ranges */
export const declarations = (file: string, text: string): FileDecls => {
  const toks = tokenize(text)
  const d: FileDecls = { file, toks, fns: new Map(), globals: new Map(), structs: new Map(), aliases: new Map() }
  const c = new Cursor(toks)
  const toSemicolon = (): Range => {
    const start = c.pos
    let depth = 0
    while (c.pos < c.end && !(depth === 0 && c.v === ';')) {
      if (c.v === '(' || c.v === '[' || c.v === '{') depth++
      if (c.v === ')' || c.v === ']' || c.v === '}') depth--
      c.next()
    }
    const r: Range = [start, c.pos]
    c.eat(';')
    return r
  }
  while (c.pos < c.end) {
    c.skipAttributes()
    const v = c.v
    if (v === ';') { c.next(); continue }
    if (v === 'struct') {
      c.next()
      const name = c.next().v
      const fields = new Map<string, Ty>()
      c.expect('{')
      while (!c.eat('}')) {
        c.skipAttributes()
        const field = c.next().v
        c.expect(':')
        fields.set(field, parseType(c))
        if (!c.eat(',')) c.eat(';')
      }
      d.structs.set(name, fields)
    } else if (v === 'alias') {
      c.next()
      const name = c.next().v
      c.expect('=')
      d.aliases.set(name, parseType(c))
      c.eat(';')
    } else if (v === 'fn') {
      c.next()
      const name = c.next().v
      c.expect('(')
      const params: Param[] = []
      while (!c.eat(')')) {
        c.skipAttributes()
        const p = c.next().v
        c.expect(':')
        params.push({ name: p, ty: parseType(c) })
        c.eat(',')
      }
      let ret: Ty | undefined
      if (c.eat('->')) {
        c.skipAttributes()
        ret = parseType(c)
      }
      const open = c.pos
      const close = matching(toks, open)
      d.fns.set(name, { name, file, params, ret, body: [open, close] })
      c.pos = close + 1
    } else if (v === 'var' || v === 'const' || v === 'override') {
      const at = c.pos
      c.next()
      const space = v === 'var' && c.v === '<' ? c.peek() : undefined
      if (v === 'var' && c.v === '<') c.skipGroup()
      const name = c.next().v
      const ty = c.eat(':') ? parseType(c) : undefined
      const init = c.eat('=') ? toSemicolon() : (c.eat(';'), undefined)
      d.globals.set(name, { name, file, kind: v, ty, init, at, space })
    } else if (v === 'enable' || v === 'requires' || v === 'diagnostic' || v === 'const_assert') {
      toSemicolon()
    } else {
      throw new Error(`${file}: unexpected ${v} at line ${c.tok.line}`)
    }
  }
  return d
}

// ---------------------------------------------------------------------------------------------------------------
// the walk

/** A value: its type, whether it is a constant expression of literals only, whether a named function made it (pinned),
 * whether it is a one (1 or 1 + x, so that fma(one, a, b) is a sum), the site of its top-level + - * if any, the var it
 * designates (a reference to a var, a pointer to one, or the memory a pointer parameter points to), so that a pinned
 * value stored through `*p` or an out parameter pins that var, `mem`: read as it is from a uniform or storage buffer
 * (a field, an element, a let or a parameter that holds one), and `zf`: the field named `zero` of such a read (or a
 * let or a parameter that holds one), the only zero a named function may take. (pin1 step 4, step 3's verifier V2) The
 * lint cannot tell two fields apart by their values, so it holds the name: `batch.tiny` passed as the zero is refused. */
type Val = { t: Ty, lit: boolean, pinned: boolean, one: boolean, top?: string, ref?: string, mem?: boolean, zf?: boolean, fused?: string,
  /** (pin1, step 5c) a literal zero of either sign, or a constructor of them */
  zero?: boolean }
/** a local; `key` names a var (its pinned flag is shared over passes), `ref` the var a let pointer or a pointer parameter
 * points to */
type Local = { t: Ty, lit: boolean, pinned: boolean, one: boolean, key?: string, ref?: string, mem?: boolean, zf?: boolean }

const val = (t: Ty, extra: Partial<Val> = {}): Val => ({ t, lit: false, pinned: false, one: false, ...extra })
/** the key of the memory a pointer parameter points to */
const pointee = (file: string, fn: string, i: number) => `${file}:${fn}:${i}:pointee`

/** The state shared by the passes: the pinned flags converge over passes (a function's return, a var's assignments, a
 * parameter given a pinned argument anywhere). */
type Shared = {
  returnsPinned: Set<string>, paramPinned: Set<string>, varPinned: Set<string>,
  /** parameters given, somewhere, a value not read from a uniform or storage buffer */
  paramNotMem: Set<string>,
  /** parameters given, somewhere, a value that is not the field `zero` of such a read */
  paramNotZero: Set<string>,
  sites: Map<string, Site & { fn: string }>, unknown: Map<string, Set<string>>,
  calls: Map<string, { file: string, fn: string, line: number, callee: string, at: string }>,
  /** (pin1, step 5c) the vars started from a literal zero, by key: where each is declared */
  zeroVars: Map<string, { line: number, at: number }>,
}

/** kinds of built-in functions that are counted, with the reason (WGSL's accuracy section, from memory: + - * correctly
 * rounded but contractible, / 2.5 ulp, sqrt and the rest inherited or approximate). */
const BUILTIN_KIND: Record<string, string> = {
  sqrt: 'not correctly rounded on every card (WGSL inherits it from 1 / inverseSqrt)',
  inverseSqrt: 'approximate (2 ulp)',
  mix: 'a * (1 - t) + b * t or a + t * (b - a): the card picks the form and may fuse it',
  dot: 'a sum of products in an order and fusion the card picks',
  length: 'sqrt of a dot',
  distance: 'length of a difference',
  normalize: 'a division by a length',
  pow: 'approximate (exp2 of y * log2 x)',
  exp: 'approximate', exp2: 'approximate', log: 'approximate', log2: 'approximate',
  sin: 'approximate', cos: 'approximate', tan: 'approximate', asin: 'approximate', acos: 'approximate',
  atan: 'approximate', atan2: 'approximate', sinh: 'approximate', cosh: 'approximate', tanh: 'approximate',
  asinh: 'approximate', acosh: 'approximate', atanh: 'approximate',
  smoothstep: 'a division and a polynomial the card may fuse',
  fract: 'x - floor(x): rounds to 1.0 for a small negative x, and a card may compute it otherwise',
  cross: 'differences of products the card may fuse',
  determinant: 'sums of products the card may fuse',
  faceForward: 'a dot', reflect: 'a dot and a fused form', refract: 'a dot and a root',
  degrees: 'a product by a rounded constant', radians: 'a product by a rounded constant',
  quantizeToF16: 'a rounding whose direction for a tie the card picks',
  pack2x16float: 'a rounding to half precision whose mode the card picks',
  pack4x8unorm: 'a scale and round', pack4x8snorm: 'a scale and round', pack2x16unorm: 'a scale and round',
  pack2x16snorm: 'a scale and round',
  unpack4x8unorm: 'a division by 255', unpack4x8snorm: 'a division by 127', unpack2x16unorm: 'a division by 65535',
  unpack2x16snorm: 'a division by 32767',
  dpdx: 'derivatives', dpdy: 'derivatives', fwidth: 'derivatives', dpdxCoarse: 'derivatives', dpdyCoarse: 'derivatives',
  dpdxFine: 'derivatives', dpdyFine: 'derivatives', fwidthCoarse: 'derivatives', fwidthFine: 'derivatives',
  textureSample: 'filtering arithmetic', textureSampleLevel: 'filtering arithmetic', textureSampleBias: 'filtering arithmetic',
  textureSampleGrad: 'filtering arithmetic', textureSampleCompare: 'filtering arithmetic',
  textureSampleCompareLevel: 'filtering arithmetic', textureSampleBaseClampToEdge: 'filtering arithmetic',
  textureGather: 'filtering arithmetic', textureGatherCompare: 'filtering arithmetic',
}
/** built-in functions that are exact by definition and not counted: abs, min, max, clamp, sign, saturate, floor, ceil,
 * round, trunc, step (comparisons and moves of bits), ldexp, frexp, modf (exponent moves), select, bitcast,
 * unpack2x16float (a widening), the conversions to integers (truncation); the integer and atomic built-ins. */
const SAME_TYPE = new Set(['abs', 'min', 'max', 'clamp', 'sign', 'saturate', 'floor', 'ceil', 'round', 'trunc', 'step',
  'ldexp', 'countOneBits', 'reverseBits', 'firstLeadingBit', 'firstTrailingBit', 'countLeadingZeros',
  'countTrailingZeros', 'extractBits', 'insertBits', 'dot4U8Packed', 'dot4I8Packed'])

export class WgslLint {
  readonly decls = new Map<string, FileDecls>()
  readonly sources: Source[]
  readonly modules: string[][]
  readonly roles: Record<string, Role>
  constructor(sources: Source[], modules: string[][], roles: Record<string, Role>) {
    this.sources = sources
    this.modules = modules
    this.roles = roles
    for (const s of sources) this.decls.set(s.name, declarations(s.name, s.text))
    for (const m of modules) for (const f of m) if (!this.decls.has(f)) throw new Error(`module names ${f}, which no source gives`)
  }

  run(): Record<string, FileResult> {
    const shared: Shared = {
      returnsPinned: new Set(), paramPinned: new Set(), varPinned: new Set(), paramNotMem: new Set(), paramNotZero: new Set(),
      sites: new Map(), unknown: new Map(), calls: new Map(), zeroVars: new Map(),
    }
    // every file in every module it is compiled in; a file in no module is walked alone
    const units: [string[], string][] = []
    for (const m of this.modules) for (const f of m) if (this.roles[f] !== 'virtual') units.push([m, f])
    for (const s of this.sources) if (this.roles[s.name] !== 'virtual' && !this.modules.some((m) => m.includes(s.name))) units.push([[s.name], s.name])
    let before = ''
    for (let pass = 0; pass < 30; pass++) {
      shared.sites.clear()
      shared.unknown.clear()
      shared.calls.clear()
      for (const [m, f] of units) new Walk(this, m, f, shared).walkFile()
      const now = [...shared.returnsPinned, '|', ...shared.paramPinned, '|', ...shared.varPinned, '|', ...shared.paramNotMem, '|', ...shared.paramNotZero].sort().join(',')
      if (now === before) break
      before = now
    }
    // a function hides arithmetic when its body counts any or it calls one that does (any file)
    const own = new Map<string, number>()
    for (const s of shared.sites.values()) own.set(`${s.file}:${s.fn}`, (own.get(`${s.file}:${s.fn}`) ?? 0) + 1)
    const callees = new Map<string, Set<string>>()
    for (const c of shared.calls.values()) {
      const k = `${c.file}:${c.fn}`
      if (!callees.has(k)) callees.set(k, new Set())
      callees.get(k)!.add(c.callee)
    }
    const hides = new Map<string, boolean>()
    const hidden = (k: string, seen = new Set<string>()): boolean => {
      if (hides.has(k)) return hides.get(k)!
      if (seen.has(k)) return false
      seen.add(k)
      const [file, fn] = k.split(':') as [string, string]
      const named = this.roles[file] === 'library' && (NAMED as readonly string[]).includes(fn)
      const h = !named && ((own.get(k) ?? 0) > 0 || [...callees.get(k) ?? []].some((x) => hidden(x, seen)))
      hides.set(k, h)
      return h
    }
    // a call into a file whose bodies are not counted with the caller's (the library, presentation, a virtual text)
    for (const c of shared.calls.values()) {
      const [cf, cn] = c.callee.split(':') as [string, string]
      if (cf === c.file || this.roles[cf] === 'pinned' || this.roles[cf] === 'audited') continue
      if (this.roles[cf] === 'library' && (NAMED as readonly string[]).includes(cn)) continue
      if (!hidden(c.callee)) continue
      shared.sites.set(`${c.at}:call`, { file: c.file, fn: c.fn, line: c.line, kind: `call ${cn}` })
    }
    const out: Record<string, FileResult> = {}
    for (const s of this.sources) {
      if (this.roles[s.name] === 'virtual') continue
      out[s.name] = { counts: {}, unknown: [...shared.unknown.get(s.name) ?? []].sort(), sites: [] }
    }
    for (const s of shared.sites.values()) {
      const r = out[s.file]
      if (!r) continue
      r.counts[s.kind] = (r.counts[s.kind] ?? 0) + 1
      r.sites.push({ file: s.file, line: s.line, kind: s.kind })
    }
    for (const r of Object.values(out)) {
      r.sites.sort((a, b) => a.line - b.line || a.kind.localeCompare(b.kind))
      r.counts = Object.fromEntries(Object.entries(r.counts).sort(([a], [b]) => a.localeCompare(b)))
    }
    return out
  }
}

class Walk {
  c: Cursor
  scopes: Map<string, Local>[] = []
  fn = ''
  /** the fma calls walked in this function so far (fmaP may hold one) */
  fmas = 0
  /** sites of this walk are recorded (false while typing another file's untyped global) */
  record = true
  readonly toks: Tok[]
  readonly lint: WgslLint
  readonly module: string[]
  readonly file: string
  readonly shared: Shared
  constructor(lint: WgslLint, module: string[], file: string, shared: Shared) {
    this.lint = lint
    this.module = module
    this.file = file
    this.shared = shared
    this.toks = lint.decls.get(file)!.toks
    this.c = new Cursor(this.toks)
    this.order = [lint.decls.get(file)!, ...module.filter((f) => f !== file).map((f) => lint.decls.get(f)!)]
  }

  // ----- names

  /** the declaration files of this module, the walked file first, then the others in order */
  readonly order: FileDecls[]

  unknown(name: string) {
    if (!this.record) return
    if (!this.shared.unknown.has(this.file)) this.shared.unknown.set(this.file, new Set())
    this.shared.unknown.get(this.file)!.add(name)
  }

  resolve(t: Ty, depth = 0): Ty {
    if (depth > 20) return UNKNOWN
    if (t.k === 'named') {
      for (const d of this.order) {
        if (d.structs.has(t.name)) return { k: 'st', name: t.name }
        const a = d.aliases.get(t.name)
        if (a) return this.resolve(a, depth + 1)
      }
      this.unknown(`type ${t.name}`)
      return UNKNOWN
    }
    if (t.k === 'a') return { k: 'a', e: this.resolve(t.e, depth + 1) }
    if (t.k === 'ptr') return { k: 'ptr', e: this.resolve(t.e, depth + 1) }
    return t
  }

  field(struct: string, name: string): Ty | undefined {
    for (const d of this.order) {
      const s = d.structs.get(struct)
      if (s) return s.has(name) ? this.resolve(s.get(name)!) : undefined
    }
    return undefined
  }

  fnDecl(name: string): FnDecl | undefined {
    for (const d of this.order) {
      const f = d.fns.get(name)
      if (f) return f
    }
    return undefined
  }

  typing = new Set<string>()
  global(name: string): Local | undefined {
    for (const d of this.order) {
      const g = d.globals.get(name)
      if (!g) continue
      if (g.kind === 'override') return { t: g.ty ? concretize(this.resolve(g.ty)) : this.initType(g), lit: false, pinned: false, one: false }
      if (g.kind === 'var') {
        const mem = g.space === 'uniform' || g.space === 'storage'
        return { t: g.ty ? this.resolve(g.ty) : this.initType(g), lit: false, pinned: false, one: false, mem }
      }
      // a const: a constant expression; it is of literals only when its initializer is
      const init = this.initVal(g)
      return { t: g.ty ? this.resolve(g.ty) : init.t, lit: init.lit, pinned: false, one: init.one }
    }
    return undefined
  }

  initType(g: GlobalDecl): Ty { return concretize(this.initVal(g).t) }

  initVal(g: GlobalDecl): Val {
    if (!g.init) return val(UNKNOWN)
    const key = `${g.file}:${g.name}`
    if (this.typing.has(key)) return val(UNKNOWN)
    this.typing.add(key)
    try {
      const w = new Walk(this.lint, this.module, g.file, this.shared)
      w.record = false
      w.typing = this.typing
      w.c = new Cursor(w.toks, g.init[1])
      w.c.pos = g.init[0]
      return w.expr()
    } finally {
      this.typing.delete(key)
    }
  }

  lookup(name: string): Local | undefined {
    for (let i = this.scopes.length - 1; i >= 0; i--) {
      const l = this.scopes[i]!.get(name)
      if (l) return l.key ? { ...l, pinned: l.pinned || this.shared.varPinned.has(l.key) } : l
    }
    return this.global(name)
  }

  declare(name: string, l: Local) { this.scopes[this.scopes.length - 1]!.set(name, l) }

  site(kind: string, line: number, at: number): string {
    const key = `${this.file}:${at}:${kind}`
    if (this.record) this.shared.sites.set(key, { file: this.file, fn: this.fn, line, kind })
    return key
  }

  // ----- module scope

  walkFile() {
    const d = this.lint.decls.get(this.file)!
    for (const g of d.globals.values()) {
      if (!g.init) continue
      this.fn = ''
      this.c = new Cursor(this.toks, g.init[1])
      this.c.pos = g.init[0]
      this.scopes = [new Map()]
      this.expr()
    }
    const skip = this.lint.roles[this.file] === 'library'
    for (const f of d.fns.values()) {
      if (skip && (NAMED as readonly string[]).includes(f.name)) continue
      this.fn = f.name
      this.fmas = 0
      this.scopes = [new Map()]
      f.params.forEach((p, i) => {
        const t = this.resolve(p.ty)
        this.declare(p.name, {
          t, lit: false, one: false, pinned: this.shared.paramPinned.has(`${this.file}:${f.name}:${i}`),
          ref: t.k === 'ptr' ? pointee(this.file, f.name, i) : undefined, mem: !this.shared.paramNotMem.has(`${this.file}:${f.name}:${i}`),
          zf: !this.shared.paramNotZero.has(`${this.file}:${f.name}:${i}`),
        })
      })
      this.c = new Cursor(this.toks, f.body[1] + 1)
      this.c.pos = f.body[0]
      this.block()
    }
  }

  // ----- statements

  block() {
    this.c.expect('{')
    this.scopes.push(new Map())
    while (!this.c.eat('}')) this.statement()
    this.scopes.pop()
  }

  statement() {
    const c = this.c
    c.skipAttributes()
    const v = c.v
    if (v === ';') { c.next(); return }
    if (v === '{') return this.block()
    if (v === 'let' || v === 'const' || v === 'var') {
      this.local()
      c.expect(';')
      return
    }
    if (v === 'return') {
      c.next()
      if (c.v !== ';') {
        const r = this.expr()
        if (r.pinned) this.shared.returnsPinned.add(`${this.file}:${this.fn}`)
      }
      c.expect(';')
      return
    }
    if (v === 'if') {
      c.next()
      this.expr()
      this.block()
      while (c.eat('else')) {
        if (c.eat('if')) {
          this.expr()
          this.block()
        } else {
          this.block()
          break
        }
      }
      return
    }
    if (v === 'for') {
      c.next()
      c.expect('(')
      this.scopes.push(new Map())
      if (c.v !== ';') this.simple()
      c.expect(';')
      if (c.v !== ';') this.expr()
      c.expect(';')
      if (c.v !== ')') this.simple()
      c.expect(')')
      this.block()
      this.scopes.pop()
      return
    }
    if (v === 'while') {
      c.next()
      this.expr()
      this.block()
      return
    }
    if (v === 'loop' || v === 'continuing') {
      c.next()
      this.block()
      return
    }
    if (v === 'switch') {
      c.next()
      this.expr()
      c.skipAttributes()
      c.expect('{')
      while (!c.eat('}')) {
        if (c.eat('default')) {
          c.eat(':')
          this.block()
          continue
        }
        c.expect('case')
        do {
          if (!c.eat('default')) this.expr()
        } while (c.eat(',') && c.v !== ':' && c.v !== '{')
        c.eat(':')
        this.block()
      }
      return
    }
    if (v === 'break') {
      c.next()
      if (c.eat('if')) this.expr()
      c.expect(';')
      return
    }
    if (v === 'continue' || v === 'discard') {
      c.next()
      c.expect(';')
      return
    }
    if (v === 'const_assert') {
      c.next()
      this.expr()
      c.expect(';')
      return
    }
    this.simple()
    c.expect(';')
  }

  local() {
    const c = this.c
    const kind = c.next().v
    if (kind === 'var' && c.v === '<') c.skipGroup()
    const at = c.pos
    const name = c.next().v
    const declared = c.eat(':') ? this.resolve(parseType(c)) : undefined
    const init = c.eat('=') ? this.expr() : undefined
    const t = declared ?? (init ? (kind === 'const' ? init.t : concretize(init.t)) : UNKNOWN)
    if (kind === 'var') {
      const key = `${this.file}:${at}`
      if (init?.pinned) this.shared.varPinned.add(key)
      // (pin1, step 5c) a var of f32 started from a literal zero (0.0, vec2f(0.0)): a sum that starts there folds its
      // first step (padd(0.0, x) is x), and puts two barriers next to each other (the call's rule below)
      if (init?.lit && init.zero && isFloat(elem(t))) this.shared.zeroVars.set(key, { line: this.toks[at]!.line, at })
      this.declare(name, { t, lit: false, pinned: false, one: init?.one ?? false, key })
    } else {
      this.declare(name, {
        t, lit: kind === 'const' && (init?.lit ?? false), pinned: init?.pinned ?? false, one: init?.one ?? false,
        ref: t.k === 'ptr' ? init?.ref : undefined, mem: kind === 'let' && (init?.mem ?? false),
        zf: kind === 'let' && (init?.zf ?? false),
      })
    }
  }

  /** an assignment, increment, call or declaration (the parts of a for) */
  simple() {
    const c = this.c
    if (c.v === 'let' || c.v === 'var' || c.v === 'const') return this.local()
    const line = c.tok.line
    if (c.v === '_' && c.peek() === '=') {
      c.next()
      c.next()
      this.expr()
      return
    }
    const lhs = this.unary()
    if (c.v === '++' || c.v === '--') { c.next(); return }
    if (c.v === '=') {
      c.next()
      const r = this.expr()
      // a var assigned a pinned value (whole, a field, a lane, through a pointer) is pinned from then on
      if (r.pinned && lhs.ref) this.shared.varPinned.add(lhs.ref)
      return
    }
    const m = /^([-+*/%&|^]|<<|>>)=$/.exec(c.v)
    if (m) {
      const at = c.pos
      c.next()
      this.expr()
      const t = lhs.t.k === 'ptr' ? lhs.t.e : lhs.t
      if (/^[-+*/%]$/.test(m[1]!) && (t.k === 'u' || isFloat(elem(t)))) this.site(`${m[1]}=`, line, at)
    }
  }

  // ----- expressions

  expr(): Val { return this.binary(0) }

  static LEVELS: string[][] = [['||'], ['&&'], ['|'], ['^'], ['&'], ['==', '!='], ['<', '>', '<=', '>='], ['<<', '>>'], ['+', '-'], ['*', '/', '%']]

  binary(level: number): Val {
    if (level === Walk.LEVELS.length) return this.unary()
    let a = this.binary(level + 1)
    const ops = Walk.LEVELS[level]!
    while (ops.includes(this.c.v)) {
      const tok = this.c.tok
      const at = this.c.pos
      const op = this.c.next().v
      const b = this.binary(level + 1)
      a = this.combine(a, b, op, tok.line, at)
    }
    return a
  }

  combine(a: Val, b: Val, op: string, line: number, at: number): Val {
    const lit = a.lit && b.lit
    if (['==', '!=', '<', '>', '<=', '>=', '&&', '||'].includes(op)) {
      const n = a.t.k === 'v' ? a.t.n : b.t.k === 'v' ? b.t.n : 0
      return val(n ? V(n, 'bool') : BOOL, { lit })
    }
    if (['&', '|', '^', '<<', '>>'].includes(op)) {
      const t = op === '<<' || op === '>>' ? a.t : arith(a.t, b.t, op)
      return val(t, { lit })
    }
    const t = arith(a.t, b.t, op)
    const one = op === '+' ? (this.isOneLiteral(a) || this.isOneLiteral(b)) : false
    if ((t.k === 'u' || isFloat(elem(t))) && !lit) {
      const key = this.site(op, line, at)
      return val(t, { one, top: op === '/' || op === '%' ? undefined : key })
    }
    return val(t, { lit, one: one && !lit })
  }

  /** a literal 1 (or a splat of one): `1 + z` and fma(one, a, b) are sums in disguise */
  isOneLiteral(v: Val): boolean { return v.lit && v.one }

  unary(): Val {
    const c = this.c
    const v = c.v
    if (v === '-' || v === '!' || v === '~') {
      c.next()
      const x = this.unary()
      return { ...x, one: false, top: undefined, mem: false, zf: false, fused: undefined, zero: v === '-' && x.zero }
    }
    if (v === '&') {
      c.next()
      const x = this.unary()
      return val({ k: 'ptr', e: x.t }, { pinned: x.pinned, ref: x.ref })
    }
    if (v === '*') {
      c.next()
      const x = this.unary()
      const pinned = x.pinned || (x.ref !== undefined && this.shared.varPinned.has(x.ref))
      return val(x.t.k === 'ptr' ? x.t.e : UNKNOWN, { pinned, ref: x.ref })
    }
    return this.postfix(this.primary())
  }

  postfix(x: Val): Val {
    const c = this.c
    for (;;) {
      if (c.v === '.') {
        c.next()
        const name = c.next().v
        x = this.member(x, name)
      } else if (c.v === '[') {
        c.next()
        const index = this.expr()
        c.expect(']')
        let t = x.t.k === 'ptr' ? x.t.e : x.t
        t = this.resolve(t)
        const e: Ty = t.k === 'a' ? this.resolve(t.e) : t.k === 'v' ? S(t.s) : t.k === 'm' ? V(t.r, t.s) : UNKNOWN
        // a constant of literals read at a runtime index is a runtime value
        x = val(e, { pinned: x.pinned, lit: x.lit && index.lit, ref: x.ref, mem: x.mem })
      } else {
        return x
      }
    }
  }

  member(x: Val, name: string): Val {
    let t = x.t.k === 'ptr' ? x.t.e : x.t
    t = this.resolve(t)
    const keep = { pinned: x.pinned, ref: x.ref, mem: x.mem }
    if (t.k === 'v' && /^([xyzw]{1,4}|[rgba]{1,4})$/.test(name)) {
      return val(name.length === 1 ? S(t.s) : V(name.length, t.s), { ...keep, lit: x.lit })
    }
    if (t.k === 'st') {
      const f = this.field(t.name, name)
      if (f) return val(f, { ...keep, zf: (x.mem ?? false) && name === 'zero' })
      this.unknown(`${t.name}.${name}`)
      return val(UNKNOWN, keep)
    }
    if (t.k === 'u') return val(UNKNOWN, keep)
    this.unknown(`.${name}`)
    return val(UNKNOWN, keep)
  }

  primary(): Val {
    const c = this.c
    const tok = c.tok
    if (tok.k === 'num') {
      c.next()
      const s = literalType(tok.v)
      return val(S(s), { lit: true, one: Number(tok.v.replace(/[fhiu]$/, '')) === 1, zero: Number(tok.v.replace(/[fhiu]$/, '')) === 0 })
    }
    if (tok.v === '(') {
      c.next()
      const x = this.expr()
      c.expect(')')
      return x
    }
    if (tok.v === 'true' || tok.v === 'false') {
      c.next()
      return val(BOOL, { lit: true })
    }
    if (tok.k !== 'id') throw new Error(`${this.file}: unexpected ${tok.v} at line ${tok.line}`)
    const at = c.pos
    c.next()
    const name = tok.v
    if (name === 'bitcast') {
      c.expect('<')
      const target = this.resolve(parseType(c))
      c.closeAngle()
      const args = this.args()
      return val(target, { lit: args.every((a) => a.lit), pinned: args.some((a) => a.pinned) })
    }
    let tmpl: Ty | undefined
    if (c.v === '<' && TEMPLATED.test(name)) {
      c.pos = at
      tmpl = this.resolve(parseType(c))
    }
    if (c.v === '(') return this.call(name, tok.line, at, tmpl)
    if (tmpl) return val(tmpl)
    const l = this.lookup(name)
    if (l) return val(l.t, { lit: l.lit, pinned: l.pinned, one: l.one, ref: l.key ?? l.ref, mem: l.mem, zf: l.zf })
    this.unknown(name)
    return val(UNKNOWN)
  }

  args(): Val[] {
    const c = this.c
    c.expect('(')
    const out: Val[] = []
    while (!c.eat(')')) {
      out.push(this.expr())
      c.eat(',')
    }
    return out
  }

  call(name: string, line: number, at: number, tmpl: Ty | undefined): Val {
    const user = this.fnDecl(name)
    const named = (NAMED as readonly string[]).includes(name)
    if (user || named) {
      // the first argument of a barrier: one + - * there is pinned; a pinned value there is refused
      const args: Val[] = []
      const c = this.c
      c.expect('(')
      while (!c.eat(')')) {
        const a = this.expr()
        if (args.length === 0 && BARRIERS.has(name)) {
          if (a.top) this.shared.sites.delete(a.top)
          // (pin1, step 5b) fmaP's one fma, written as pin's first argument itself
          if (name === 'pin' && a.fused) this.shared.sites.delete(a.fused)
          if (a.pinned) this.site('pin of pinned', line, at)
        }
        args.push(a)
        c.eat(',')
      }
      // (pin1 step 3, the review's K1) the zero, a named function's last argument, read from a uniform or storage buffer:
      // a zero the compiler knows (an override, a constant, a literal, a private var) lets it fold the barrier's OR;
      // (pin1 step 4) and it is the field named `zero` of that buffer: another field (the verifier's `batch.tiny`) is a
      // value the lint cannot tell from +0
      const zero = args[args.length - 1]
      if (named && zero && !isInt(elem(zero.t)) && !(zero.mem && zero.zf)) this.site('zero not uniform', line, at)
      // (pin1, step 5c) a pinned operation a compiler may fold away, which puts two barriers next to each other: a
      // product by a literal 1, a sum with a literal zero, and a sum whose operand is a var started from a literal zero
      // (counted once, at the var). With the barrier an OR one barrier stays (arithmetic.wgsl's header); the shape is
      // still one compiler away from the next hole. Not seen: a lane of a vector constructor (normal.wgsl's
      // vec4f(b, w, 0.0, 0.0)), and a sum started from a var that holds a zero the lint cannot tell
      if (name === 'pmul' && args.slice(0, 2).some((a) => a.lit && a.one)) this.site('fold times 1', line, at)
      if (name === 'padd' && args.slice(0, 2).some((a) => a.lit && a.zero)) this.site('fold plus 0', line, at)
      if (name === 'padd') {
        for (const a of args.slice(0, 2)) {
          const z0 = a.ref === undefined ? undefined : this.shared.zeroVars.get(a.ref)
          if (z0) this.site('sum from 0.0', z0.line, z0.at)
        }
      }
      if (user) {
        args.forEach((a, i) => {
          if (a.pinned) this.shared.paramPinned.add(`${user.file}:${name}:${i}`)
          if (!a.mem) this.shared.paramNotMem.add(`${user.file}:${name}:${i}`)
          if (!a.zf) this.shared.paramNotZero.add(`${user.file}:${name}:${i}`)
          // a pinned store through an out parameter pins the var given (a pinned var given reaches the parameter as a
          // pinned argument, above)
          if (a.t.k === 'ptr' && a.ref && this.shared.varPinned.has(pointee(user.file, name, i))) this.shared.varPinned.add(a.ref)
        })
        if (this.record) {
          const key = `${this.file}:${at}`
          this.shared.calls.set(key, { file: this.file, fn: this.fn, line, callee: `${user.file}:${name}`, at: key })
        }
      }
      const ret = user?.ret ? this.resolve(user.ret) : named ? NAMED_RETURNS[name] ?? UNKNOWN : OTHER
      const pinned = named || (user !== undefined && this.shared.returnsPinned.has(`${user.file}:${name}`))
      return val(ret, { pinned })
    }
    const args = this.args()
    const lit = args.every((a) => a.lit)
    const t0 = args[0]?.t ?? UNKNOWN
    // constructors
    const plain = plainType(name)
    if (tmpl || plain || name === 'vec2' || name === 'vec3' || name === 'vec4' || name === 'array' || /^mat[234]x[234]$/.test(name)) {
      let t = tmpl ?? plain
      if (!t && /^vec[234]$/.test(name)) t = V(Number(name[3]), concrete(args.reduce<Scalar>((s, a) => unify(s, elem(a.t) ?? s), 'af')))
      if (!t && name === 'array') t = { k: 'a', e: concretize(t0) }
      if (!t) t = UNKNOWN
      const s = elem(t)
      const one = (t.k === 'v' || t.k === 's') && args.length > 0 && args.every((a) => a.one)
      const zero = (t.k === 'v' || t.k === 's') && args.length > 0 && args.every((a) => a.zero)
      const pinned = args.some((a) => a.pinned)
      // an integer converted to a float: it rounds above 2^24, and the rounding is the card's
      if (isFloat(s) && args.length === 1 && isInt(elem(args[0]!.t)) && !args[0]!.lit && (t.k === 's' || t.k === 'v')) {
        this.site('f32 of int', line, at)
      }
      return val(t, { lit, one, pinned, zero })
    }
    for (const d of this.order) {
      if (d.structs.has(name)) return val({ k: 'st', name }, { lit, pinned: args.some((a) => a.pinned) })
      const alias = d.aliases.get(name)
      if (alias) return val(this.resolve(alias), { lit })
    }
    const floaty = args.some((a) => a.t.k === 'u' || isFloat(elem(a.t)))
    if (name === 'fma') {
      if (!floaty) return val(concretizeLike(args))
      const key = this.site(args[0]?.one || args[1]?.one ? 'fma one' : 'fma', line, at)
      // (pin1, step 5b) the one fma a pinned text may hold: the first in fmaP, in the pinned part of arithmetic.wgsl (by
      // its name, PINNED_PART; step 5c: a kernel file that declares its own fmaP and fmaExact is counted), and only where
      // it is pin's first argument itself (the call above drops its site); any other fma, a second one in fmaP, or one
      // wrapped or kept in a let first, is counted. The rule does not see which arm of FUSED_BY_CARD the fma is in, nor
      // the range of an integer inside it: tests/wgsl/switch.test.ts fixes fmaP's whole text in arithmetic.wgsl, and that
      // every fmaP, fmaExact and fma call of the kernels is where it is named
      const allowed = this.fn === 'fmaP' && this.fmas++ === 0 && this.file === PINNED_PART
      return val(concretizeLike(args), { fused: allowed ? key : undefined })
    }
    if (name in BUILTIN_KIND) {
      if (floaty || name.startsWith('unpack') || name.startsWith('texture')) this.site(name, line, at)
      return val(builtinType(name, args) ?? UNKNOWN)
    }
    if (name === 'select') {
      const t = args[0] && args[1] ? (args[0].t.k === 'u' ? args[1].t : args[0].t) : UNKNOWN
      return val(t, { lit, pinned: args.some((a, i) => i < 2 && a.pinned) })
    }
    if (SAME_TYPE.has(name)) return val(concretizeLike(args, name === 'ldexp' ? 1 : args.length), { lit })
    const t = builtinType(name, args)
    if (t) return val(t)
    this.unknown(`${name}()`)
    return val(UNKNOWN)
  }
}

const NAMED_RETURNS: Record<string, Ty> = {
  pin: F32, pmul: F32, padd: F32, pin3: V(3, 'f32'), pin4: V(4, 'f32'), prcp: F32, divN: F32, divCR: F32, divOdd: F32,
  pinSqrt: F32, fmaExact: F32, fmaP: F32, samplePositionP: F32, wholeP: F32, luma16P: F32, twoSumP: { k: 'named', name: 'Two' }, twoProdP: { k: 'named', name: 'Two' },
  biP: { k: 'named', name: 'Bi' }, mix4P: F32, halfP: U32, lumaP: F32,
}

/** the type the first `n` arguments meet at (min, max, clamp, abs and the like) */
const concretizeLike = (args: Val[], n = args.length): Ty => {
  const known = args.slice(0, n).map((a) => a.t).filter((t) => t.k !== 'u')
  if (!known.length) return UNKNOWN
  const shape = known.find((t) => t.k === 'v' || t.k === 'm') ?? known[0]!
  const s = known.reduce<Scalar>((s, t) => unify(s, elem(t) ?? s), elem(known[0]!) ?? 'af')
  return withScalar(shape, s)
}

const builtinType = (name: string, args: Val[]): Ty | undefined => {
  const t0 = args[0]?.t ?? UNKNOWN
  const s0 = elem(t0)
  switch (name) {
    case 'dot': case 'length': case 'distance': case 'determinant': return s0 ? S(concrete(s0)) : UNKNOWN
    case 'all': case 'any': return BOOL
    case 'transpose': return t0.k === 'm' ? { k: 'm', c: t0.r, r: t0.c, s: t0.s } : UNKNOWN
    case 'arrayLength': case 'pack4x8snorm': case 'pack4x8unorm': case 'pack2x16snorm': case 'pack2x16unorm':
    case 'pack2x16float': case 'pack4xI8': case 'pack4xU8': case 'pack4xI8Clamp': case 'pack4xU8Clamp': return U32
    case 'unpack4x8snorm': case 'unpack4x8unorm': return V(4, 'f32')
    case 'unpack2x16snorm': case 'unpack2x16unorm': case 'unpack2x16float': return V(2, 'f32')
    case 'unpack4xI8': return V(4, 'i32')
    case 'unpack4xU8': return V(4, 'u32')
    case 'atomicLoad': case 'atomicAdd': case 'atomicSub': case 'atomicMax': case 'atomicMin': case 'atomicAnd':
    case 'atomicOr': case 'atomicXor': case 'atomicExchange': {
      const p = t0.k === 'ptr' ? t0.e : t0
      return p.k === 'atomic' ? S(p.s) : UNKNOWN
    }
    case 'atomicStore': case 'workgroupBarrier': case 'storageBarrier': case 'textureBarrier': case 'textureStore': return OTHER
    case 'workgroupUniformLoad': return t0.k === 'ptr' ? t0.e : UNKNOWN
    case 'textureLoad': case 'textureSample': case 'textureSampleLevel': case 'textureSampleBias': case 'textureSampleGrad':
    case 'textureGather': case 'textureSampleBaseClampToEdge': return V(4, t0.k === 'tex' ? t0.s : 'f32')
    case 'textureSampleCompare': case 'textureSampleCompareLevel': return F32
    case 'textureDimensions': return V(2, 'u32')
    case 'textureNumLayers': case 'textureNumLevels': case 'textureNumSamples': return U32
    case 'cross': case 'normalize': case 'faceForward': case 'reflect': case 'refract':
    case 'sqrt': case 'inverseSqrt': case 'exp': case 'exp2': case 'log': case 'log2': case 'sin': case 'cos': case 'tan':
    case 'asin': case 'acos': case 'atan': case 'atan2': case 'sinh': case 'cosh': case 'tanh': case 'asinh': case 'acosh':
    case 'atanh': case 'pow': case 'mix': case 'smoothstep': case 'fract': case 'degrees': case 'radians':
    case 'quantizeToF16': case 'dpdx': case 'dpdy': case 'fwidth': case 'dpdxCoarse': case 'dpdyCoarse': case 'dpdxFine':
    case 'dpdyFine': case 'fwidthCoarse': case 'fwidthFine':
      return concretizeLike(args)
    default: return undefined
  }
}

/** lint a set of sources compiled as the given modules */
export const lintWgsl = (sources: Source[], modules: string[][], roles: Record<string, Role>): Record<string, FileResult> =>
  new WgslLint(sources, modules, roles).run()
