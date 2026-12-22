/// <reference types="node" />
import { readdirSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vite-plus/test'

import { differences, format, stored, type Counts } from '../ratchet.ts'
import { fusedLine } from '../../src/wgsl/arithmetic.ts'
import { lintWgsl, NAMED, PINNED_PART } from './lint.ts'
import { AUDITED, LIBRARY, MODULES, NOT_PINNED, PINNED, ROLES, VIRTUAL } from './modules.ts'

// pin1 step 0b: every float + - * in the files that decide goes through a named function that rounds it alone, and
// divisions and roots through exact or deterministic named functions. This lint counts what is left per file and kind;
// the counts may only fall (counts.json).

// A library as arithmetic.wgsl will be after step 2: old functions that hide arithmetic, and named ones whose bodies are
// their own.
const LIB = `
override W: u32 = 1920u;
struct DF { hi: f32, lo: f32 }
fn prod(a: f32, b: f32, zero: f32) -> f32 { return fma(a, b, zero); }
fn div(a: f32, b: f32) -> f32 { return a / b; }
fn hidden(x: f32) -> f32 { return x * 0.5; }
fn plain(x: u32) -> u32 { return x + 1u; }
fn pin(x: f32, z: f32) -> f32 { return bitcast<f32>(bitcast<u32>(x) | bitcast<u32>(z)); }
fn pmul(a: f32, b: f32, z: f32) -> f32 { return pin(a * b, z); }
fn padd(a: f32, b: f32, z: f32) -> f32 { return pin(a + b, z); }
fn pin3(x: vec3f, z: f32) -> vec3f { return bitcast<vec3f>(bitcast<vec3u>(x) | vec3u(bitcast<u32>(z))); }
fn divCR(a: f32, b: f32, z: f32) -> f32 { return pin(a / b, z) * 1.0; }
fn twoSumP(a: f32, b: f32, z: f32) -> DF { let s = padd(a, b, z); return DF(s, a - (s - b)); }
`

const lint = (kernel: string, lib = LIB, name = 'k.wgsl') => {
  const r = lintWgsl([{ name: 'lib.wgsl', text: lib }, { name, text: kernel }], [['lib.wgsl', name]],
    { 'lib.wgsl': 'library', [name]: 'pinned' })
  return { counts: r[name]!.counts, unknown: r[name]!.unknown, lib: r['lib.wgsl']!.counts }
}
/** (pin1, step 5c) a text walked as the pinned part of arithmetic.wgsl (the one place fmaP's fma is allowed, by name) */
const asPart = (text: string) => lint(text, LIB, PINNED_PART)

const f = (params: string, ret: string, body: string) => `fn f(${params}) -> ${ret} { ${body} }`
/** (pin1, step 5b) fmaExact and fmaP as the pinned part of arithmetic.wgsl writes them, the switch a const */
const FMA_EXACT = 'fn fmaExact(a: f32, b: f32, c: f32, z: f32) -> f32 { return padd(pmul(a, b, z), c, z); }\n'
const FMA_P = 'const FUSED_BY_CARD: bool = true;\nfn fmaP(a: f32, b: f32, c: f32, z: f32) -> f32 {\n  if (FUSED_BY_CARD) { return pin(fma(a, b, c), z); }\n  return fmaExact(a, b, c, z);\n}\n'
const ab = (body: string) => f('a: f32, b: f32, z: f32', 'f32', body)

describe('the WGSL lint counts each refused construct (one fixture a kind)', () => {
  const refused: [string, string, Record<string, number>][] = [
    ['a float sum', ab('return a + b;'), { '+': 1 }],
    ['a float difference', ab('return a - b;'), { '-': 1 }],
    ['a float product', ab('return a * b;'), { '*': 1 }],
    ['a plain division', ab('return a / b;'), { '/': 1 }],
    ['a float remainder (a division inside)', ab('return a % b;'), { '%': 1 }],
    ['a sum of vectors of f32', f('a: vec3f, b: vec3f', 'vec3f', 'return a + b;'), { '+': 1 }],
    ['a matrix of f32 times a vector', f('m: mat2x2f, v: vec2f', 'vec2f', 'return m * v;'), { '*': 1 }],
    ['a vector written with a template times a float', f('a: vec4<f32>, b: f32', 'vec4<f32>', 'return a * b;'), { '*': 1 }],
    ['+= on f32', ab('var s = a; s += b; return s;'), { '+=': 1 }],
    ['-= on f32', ab('var s = a; s -= b; return s;'), { '-=': 1 }],
    ['*= on f32', ab('var s = a; s *= b; return s;'), { '*=': 1 }],
    ['/= on f32', ab('var s = a; s /= b; return s;'), { '/=': 1 }],
    ['+= through a pointer to an alias', `alias Sums = array<vec4f, 5>;
      fn f(s: ptr<function, Sums>, a: f32) { (*s)[3].w += a; }`, { '+=': 1 }],
    ['sqrt', ab('return sqrt(a);'), { sqrt: 1 }],
    ['inverseSqrt', ab('return inverseSqrt(a);'), { inverseSqrt: 1 }],
    ['a call of the shared prod', ab('return prod(a, b, z);'), { 'call prod': 1 }],
    ['a call of the shared div', ab('return div(a, b);'), { 'call div': 1 }],
    ['a call of any library function that hides arithmetic', ab('return hidden(a);'), { 'call hidden': 1 }],
    ['fma(1 + z, ...)', ab('return fma(1.0 + z, a, b);'), { 'fma one': 1, '+': 1 }],
    ['fma(vec2f(1.0), ...)', f('a: vec2f, b: vec2f', 'vec2f', 'return fma(vec2f(1.0), a, b);'), { 'fma one': 1 }],
    ['fma with a one through a let', f('a: vec4f, b: vec4f, z: f32', 'vec4f', 'let one = vec4f(1.0 + z); return fma(a, one, b);'),
      { 'fma one': 1, '+': 1 }],
    ['any other fma', ab('return fma(a, b, z);'), { fma: 1 }],
    ['mix', ab('return mix(a, b, z);'), { mix: 1 }],
    ['dot', f('a: vec3f, b: vec3f', 'f32', 'return dot(a, b);'), { dot: 1 }],
    ['length', f('a: vec3f', 'f32', 'return length(a);'), { length: 1 }],
    ['distance', f('a: vec3f, b: vec3f', 'f32', 'return distance(a, b);'), { distance: 1 }],
    ['normalize', f('a: vec3f', 'vec3f', 'return normalize(a);'), { normalize: 1 }],
    ['pow', ab('return pow(a, b);'), { pow: 1 }],
    ['exp', ab('return exp(a);'), { exp: 1 }],
    ['exp2', ab('return exp2(a);'), { exp2: 1 }],
    ['log', ab('return log(a);'), { log: 1 }],
    ['log2', ab('return log2(a);'), { log2: 1 }],
    ['sin', ab('return sin(a);'), { sin: 1 }],
    ['cos', ab('return cos(a);'), { cos: 1 }],
    ['tan', ab('return tan(a);'), { tan: 1 }],
    ['atan2', ab('return atan2(a, b);'), { atan2: 1 }],
    ['smoothstep', ab('return smoothstep(a, b, z);'), { smoothstep: 1 }],
    ['fract', ab('return fract(a);'), { fract: 1 }],
    ['cross', f('a: vec3f, b: vec3f', 'vec3f', 'return cross(a, b);'), { cross: 1 }],
    ['an integer made a float', f('i: u32', 'f32', 'return f32(i);'), { 'f32 of int': 1 }],
    ['a float field of a struct', 'struct P { w: f32, n: u32 } @group(0) @binding(0) var<uniform> p: P;\n' +
      f('', 'f32', 'return p.w * 2.0;'), { '*': 1 }],
    ['a float element of an array', '@group(0) @binding(0) var<storage, read> xs: array<f32>;\n' +
      f('i: u32', 'f32', 'return xs[i] + 1.0;'), { '+': 1 }],
    ['float lanes of a swizzle', f('v: vec4f', 'vec2f', 'return v.xy * v.zw;'), { '*': 1 }],
    ['the return of a user function', 'fn g() -> f32 { return 1.0; }\n' + f('', 'f32', 'return g() * 3.0;'), { '*': 1 }],
    ['an override in what would be a constant expression', 'override K: f32 = 2.0;\n' + f('', 'f32', 'return K * 3.0;'),
      { '*': 1 }],
    ['a module constant made from an override', 'override K: f32 = 2.0;\noverride L = K * 2.0;\n' + f('', 'f32', 'return L;'),
      { '*': 1 }],
    ['a name of unknown type, counted as f32', f('', 'f32', 'return mystery * 2.0;'), { '*': 1 }],
    ['pin of a pinned value, nested', ab('return pin(pmul(a, b, z), z);'), { 'pin of pinned': 1 }],
    ['pin of a pinned value through a let', ab('let p = padd(a, b, z); return pin(p, z);'), { 'pin of pinned': 1 }],
    ['pin of a pinned value through a return', 'fn g(a: f32, b: f32, z: f32) -> f32 { return pmul(a, b, z); }\n' +
      ab('return pin(g(a, b, z), z);'), { 'pin of pinned': 1 }],
    ['pin of a pinned value through a return of a let', 'fn g(a: f32, z: f32) -> f32 { let q = divCR(a, a, z); return q; }\n' +
      ab('let r = g(a, z); return pin(r, z);'), { 'pin of pinned': 1 }],
    ['pin of a pinned value through a var assigned later', ab('var p = 0.0; p = pmul(a, b, z); return pin(p, z);'),
      { 'pin of pinned': 1 }],
    ['pin of a pinned value through a parameter', 'fn g(x: f32, z: f32) -> f32 { return pin(x, z); }\n' +
      ab('return g(pmul(a, b, z), z);'), { 'pin of pinned': 1 }],
    ['pin of a pinned value through a negation', ab('return pin(-pmul(a, b, z), z);'), { 'pin of pinned': 1 }],
    ['pin of a pinned lane', f('v: vec3f, z: f32', 'f32', 'return pin(pin3(v, z).x, z);'), { 'pin of pinned': 1 }],
    ['pin of a pinned field', ab('return pin(twoSumP(a, b, z).hi, z);'), { 'pin of pinned': 1 }],
    ['pin of a pinned array element', ab('var q = array<f32, 2>(0.0, 0.0); q[0] = pmul(a, b, z); return pin(q[0], z);'), { 'pin of pinned': 1 }],
    ['pin of an array element made pinned through an out pointer', 'fn g(p: ptr<function, f32>, a: f32, z: f32) { *p = pmul(a, a, z); }\n' +
      ab('var q = array<f32, 2>(0.0, 0.0); g(&q[1], a, z); return pin(q[1], z);'), { 'pin of pinned': 1 }],
    ['pin of a value made pinned through a let pointer', ab('var v = 0.0; let p = &v; *p = pmul(a, b, z); return pin(v, z);'),
      { 'pin of pinned': 1 }],
    ['pin of a value made pinned through an out pointer', 'fn g(p: ptr<function, f32>, a: f32, z: f32) { *p = pmul(a, a, z); }\n' +
      ab('var v = 0.0; g(&v, a, z); return pin(v, z);'), { 'pin of pinned': 1 }],
    ['pin of a pinned value read through a pointer', ab('var v = pmul(a, b, z); let p = &v; return pin(*p, z);'),
      { 'pin of pinned': 1 }],
    ['pin of a pinned var read through a pointer parameter', 'fn g(p: ptr<function, f32>, z: f32) -> f32 { return pin(*p, z); }\n' +
      ab('var v = 0.0; v = pmul(a, b, z); return g(&v, z);'), { 'pin of pinned': 1 }],
    ['pin of a value stored through a pointer parameter and read back', f('p: ptr<function, f32>, a: f32, b: f32, z: f32', 'f32',
      '*p = pmul(a, b, z); return pin(*p, z);'), { 'pin of pinned': 1 }],
    ['pin of a var whose field was assigned a pinned value',ab('var d = DF(a, b); d.hi = pmul(a, b, z); return pin(d.hi, z);'),
      { 'pin of pinned': 1 }],
    ['pin of a var whose field was assigned a pinned value through a pointer', ab('var d = DF(a, b); let p = &d; ' +
      '(*p).hi = pmul(a, b, z); return pin(d.hi, z);'), { 'pin of pinned': 1 }],
    ['a constant array of literals read at a runtime index', 'const A = array(1.0, 3.0, 5.0);\n' +
      'fn f(i: u32, y: f32) -> f32 { return A[i] * 3.0 + y; }', { '*': 1, '+': 1 }],
    ['a constant vector of literals read at a runtime index', 'const K = vec2f(3.0, 5.0);\n' + f('i: u32', 'f32', 'return K[i] * 7.0;'),
      { '*': 1 }],
    ['a local constant array of literals read at a runtime index', f('i: u32', 'f32', 'const B = array(2.0, 4.0); return B[i] / 3.0;'),
      { '/': 1 }],
    // (pin1 step 3, the review's K1) the zero a named function takes must be read from a uniform or storage buffer: a
    // compiler that knows it folds the barrier's OR, and the operation is plain again
    ['the zero as an override', 'override Z: f32 = 0.0;\n' + ab('return pmul(a, b, Z);'), { 'zero not uniform': 1 }],
    ['the zero as an override through a let and a parameter', 'override Z: f32 = 0.0;\n' +
      'fn g(a: f32, z: f32) -> f32 { return pmul(a, a, z); }\n' + f('a: f32', 'f32', 'let z = Z; return g(a, z);'), { 'zero not uniform': 1 }],
    ['the zero as a literal', ab('return padd(a, b, 0.0);'), { 'zero not uniform': 1 }],
    ['the zero as a module constant', 'const Z = 0.0;\n' + ab('return divCR(a, b, Z);'), { 'zero not uniform': 1 }],
    ['the zero as a private var', 'var<private> Z: f32 = 0.0;\n' + ab('return pin(a * b, Z);'), { 'zero not uniform': 1 }],
    ['the zero negated (-0 flips the sign the barrier gives)', 'struct U { zero: f32 }\n@group(0) @binding(0) var<uniform> u: U;\n' +
      ab('return pmul(a, b, -u.zero);'), { 'zero not uniform': 1 }],
    ['the zero kept in a function var', 'struct U { zero: f32 }\n@group(0) @binding(0) var<uniform> u: U;\n' +
      ab('var y = u.zero; return pmul(a, b, y);'), { 'zero not uniform': 1 }],
    // (pin1 step 4, step 3's verifier V2) another field of the same uniform, and a buffer's element: values the lint
    // cannot tell from +0, so the zero is the field named `zero`
    ['the zero another field of the uniform', 'struct U { tiny: f32, zero: f32 }\n@group(0) @binding(0) var<uniform> u: U;\n' +
      ab('let y = u.tiny; return pmul(a, b, y);'), { 'zero not uniform': 1 }],
    ['the zero another field, through a parameter', 'struct U { tiny: f32, zero: f32 }\n@group(0) @binding(0) var<uniform> u: U;\n' +
      'fn g(a: f32, z: f32) -> f32 { return pmul(a, a, z); }\n' + f('a: f32', 'f32', 'return g(a, u.zero) + g(a, u.tiny);'), { '+': 1, 'zero not uniform': 1 }],
    ['the zero an element of a storage buffer', '@group(0) @binding(0) var<storage, read> zs: array<f32>;\n' +
      f('a: f32', 'f32', 'return pmul(a, a, zs[0]);'), { 'zero not uniform': 1 }],
    // (pin1, step 5c) a kernel file's own fmaP is counted, with or without its own fmaExact beside it: the one fma allowed
    // is in the pinned part of arithmetic.wgsl, by name (step 5b keyed it on a file that holds fmaExact)
    ['a kernel\'s own fmaP, with no fmaExact beside it', FMA_P, { fma: 1 }],
    ['a kernel\'s own fmaP, with its own fmaExact beside it', FMA_EXACT + FMA_P, { fma: 1 }],
    // (pin1, step 5c) a pinned operation a compiler may fold away, which puts two barriers next to each other
    ['a product by a literal 1 before a sum', ab('return padd(pmul(pmul(a, b, z), 1.0, z), a, z);'), { 'fold times 1': 1 }],
    ['a product by a literal 1, first', ab('return pmul(1.0, pmul(a, b, z), z);'), { 'fold times 1': 1 }],
    ['a sum with a literal -0.0', ab('return padd(padd(pmul(a, b, z), -0.0, z), a, z);'), { 'fold plus 0': 1 }],
    ['a sum with a literal 0.0, first', ab('return padd(padd(0.0, pmul(a, b, z), z), a, z);'), { 'fold plus 0': 1 }],
    ['a sum started from 0.0 in a loop', ab('var s = 0.0; for (var i = 0; i < 16; i++) { s = padd(s, pmul(a, b, z), z); } return s;'), { 'sum from 0.0': 1 }],
    ['a sum started from -0.0, the var on the right', ab('var s = -0.0; s = padd(pmul(a, b, z), s, z); s = padd(a, s, z); return s;'), { 'sum from 0.0': 1 }],
    ['a sum started from vec2f(0.0), through a lane', f('a: f32, z: f32', 'f32', 'var s = vec2f(0.0); s = vec2f(padd(s.x, a, z), s.y); return s.x;'), { 'sum from 0.0': 1 }],
  ]
  for (const [name, text, counts] of refused) {
    it(name, () => expect(lint(text).counts).toEqual(counts))
  }

  // (pin1, step 5b) fma is allowed in a pinned text only as fmaP's one call, pin's first argument itself, in the pinned
  // part of arithmetic.wgsl: each way round it is counted there too
  const inPart: [string, string, Record<string, number>][] = [
    ['a bare fma (beside fmaP)', FMA_EXACT + FMA_P + ab('return fma(a, b, z);'), { fma: 1 }],
    ['fma in fmaP outside pin', FMA_EXACT + FMA_P.replace('return pin(fma(a, b, c), z);', 'return fma(a, b, c);'), { fma: 1 }],
    ['a second function with fma in pin', FMA_EXACT + FMA_P + 'fn other(a: f32, b: f32, c: f32, z: f32) -> f32 { return pin(fma(a, b, c), z); }\n', { fma: 1 }],
    ['a second fma in fmaP', FMA_EXACT + FMA_P.replace('return fmaExact(a, b, c, z);', 'return pin(fma(b, a, c), z);'), { fma: 1 }],
    ['fmaP\'s fma kept in a let before pin', FMA_EXACT + FMA_P.replace('return pin(fma(a, b, c), z);', 'let t = fma(a, b, c); return pin(t, z);'), { fma: 1 }],
    ['fmaP\'s fma negated inside pin', FMA_EXACT + FMA_P.replace('return pin(fma(a, b, c), z);', 'return pin(-fma(a, b, c), z);'), { fma: 1 }],
    ['fmaP\'s fma in pin3', FMA_EXACT + FMA_P.replace('return pin(fma(a, b, c), z);', 'return pin3(fma(vec3f(a), vec3f(b), vec3f(c)), z).x;'), { fma: 1 }],
  ]
  for (const [name, text, counts] of inPart) {
    it(`${name}, in the pinned part of arithmetic.wgsl`, () => expect(asPart(text).counts).toEqual(counts))
  }

  it('lists the name whose type it cannot tell', () => {
    expect(lint(f('', 'f32', 'return mystery * 2.0;')).unknown).toEqual(['mystery'])
    expect(lint(f('', 'f32', 'return nothing().x;')).unknown).toEqual(['nothing()'])
  })

  it('takes a name of unknown type beside a concrete integer as that integer (WGSL converts nothing), and lists it', () => {
    // f32 + u32 does not compile, so the name is a u32: listed, not counted
    expect(lint(f('', 'u32', 'return ghost + 1u;'))).toEqual({ counts: {}, unknown: ['ghost'], lib: expect.anything() })
    // beside an abstract literal it may be a float: counted
    expect(lint(f('', 'f32', 'return ghost + 1;'))).toEqual({ counts: { '+': 1 }, unknown: ['ghost'], lib: expect.anything() })
  })
})

describe('the WGSL lint lets the allowed constructs pass', () => {
  const allowed: [string, string][] = [
    ['integer arithmetic (u32, i32 and their vectors)', '@group(0) @binding(0) var<storage, read> xs: array<u32>;\n' +
      f('a: u32, b: i32, v: vec2u, w: vec3i', 'u32',
        'let c = a * 3u + u32(b - 1) % 2u; let d = v.xy * 2u + vec2u(W); let e = w * vec3i(2) - w; var n = 0u; n += c; ' +
        'n *= 2u; n /= 3u; return c / 4u + d.x + u32(e.z) + countOneBits(a) + arrayLength(&xs) + plain(a) + xs[a + 1u] + n;')],
    ['integer arithmetic through struct fields and atomics', 'struct P { n: u32, k: i32 }\n' +
      '@group(0) @binding(0) var<uniform> p: P;\n@group(0) @binding(1) var<storage, read_write> c: array<atomic<u32>>;\n' +
      f('', 'u32', 'return atomicAdd(&c[p.n * 2u], 1u) + atomicLoad(&c[0]) * 3u + u32(p.k - 1) + bitcast<u32>(1.0) + 1u;')],
    ['a constant expression of literals only', 'const A = 2.0 * 3.0;\nconst B: f32 = A / 4.0;\n' +
      f('', 'f32', 'const C = B - 1.0; return C + 1.0 / 960.0;')],
    ['a call of a named function', ab('return padd(pmul(a, b, z), divCR(a, b, z), z);')],
    ['one operation written in a barrier', ab('return pin(a * b, z);')],
    ['one vector operation written in a barrier', f('v: vec3f, s: f32, z: f32', 'vec3f', 'return pin3(v * s, z);')],
    ['exact built-ins', ab('let m = abs(min(max(a, b), clamp(z, 0.0, 1.0))); let s = select(floor(a), round(b), a < b); ' +
      'let t = trunc(ceil(s)); return bitcast<f32>(bitcast<u32>(ldexp(m, 2)) ^ bitcast<u32>(sign(t)));')],
    ['comparisons and negation', f('a: f32, b: f32', 'bool', 'let n = -a; return n < b && a >= -b;')],
    ['a float made from an integer literal', f('', 'f32', 'return f32(3u);')],
    ['unpack2x16float (a widening)', f('w: u32', 'vec2f', 'return unpack2x16float(w);')],
    // (pin1, step 5c) a sum from the uniform zero; a literal 1 that is a term, a literal that is not 1 or 0; a var from
    // 0.0 that no padd reads
    ['a sum started from the uniform zero', 'struct U { zero: f32 }\n@group(0) @binding(0) var<uniform> u: U;\n' +
      f('a: f32', 'f32', 'let z = u.zero; var s = z; for (var i = 0; i < 16; i++) { s = padd(s, pmul(a, a, z), z); } return s;')],
    ['padd(1.0, x), pmul(0.5, x) and a var from 0.0 read by max', ab('var m = 0.0; m = max(m, a); return padd(1.0, pmul(0.5, pmul(m, b, z), z), z);')],
    ['a constant array or vector of literals read at a literal index', 'const A = array(1.0, 3.0);\nconst K = vec2f(3.0, 5.0);\n' +
      f('', 'f32', 'return A[1] * 3.0 + K[0] / 2.0;')],
    ['arithmetic in comments, nested block comments included', 'fn f(a: f32, b: f32) -> f32 {\n  // a * b\n' +
      '  /* x - y /* a / b */ c * d */\n  return a; /* a + b */\n}'],
    ['the zero read from a uniform field, through a let and a parameter', 'struct U { n: u32, zero: f32 }\n' +
      '@group(0) @binding(0) var<uniform> u: U;\nfn g(a: f32, z: f32) -> f32 { return pmul(a, a, z); }\n' +
      f('a: f32', 'f32', 'let z = u.zero; let q = u; return padd(g(a, z), a, q.zero);')],
    ['the zero read from a field of a storage buffer', 'struct U { zero: f32 }\n@group(0) @binding(0) var<storage, read> us: array<U>;\n' +
      f('a: f32', 'f32', 'return pmul(a, a, us[0].zero);')],
  ]
  for (const [name, text] of allowed) {
    it(name, () => expect(lint(text)).toEqual({ counts: {}, unknown: [], lib: expect.anything() }))
  }

  // (pin1, step 5b; step 5c: by the part's name) fmaP's one fma, pin's first argument itself, in the pinned part
  it('fmaP\'s one fma in pin, in the pinned part of arithmetic.wgsl', () => {
    expect(asPart(FMA_EXACT + FMA_P)).toEqual({ counts: {}, unknown: [], lib: expect.anything() })
    expect(asPart(FMA_P)).toEqual({ counts: {}, unknown: [], lib: expect.anything() })
  })

  it('in the library, arithmetic inside a named function is its own; the old functions are counted', () => {
    expect(lint('').lib).toEqual({ '*': 1, '/': 1, fma: 1 })
  })

  it('the pair of twoSumP and twoProdP is arithmetic.wgsl\'s struct Two, read where the call is not declared', () => {
    // (the review of 7a9e771, P7) a library with struct Two and neither function: their fields are f32, no type unknown
    const lib = 'struct Two { hi: f32, lo: f32 }\nfn pin(x: f32, z: f32) -> f32 { return bitcast<f32>(bitcast<u32>(x) | bitcast<u32>(z)); }'
    expect(lint(ab('return twoSumP(a, b, z).hi * twoProdP(a, b, z).lo;'), lib)).toEqual({ counts: { '*': 1 }, unknown: [], lib: {} })
  })

  it('a named function outside the library has no exemption', () => {
    expect(lint('fn pmul(a: f32, b: f32, z: f32) -> f32 { return a * b; }', 'override W: u32 = 1u;').counts).toEqual({ '*': 1 })
  })
})

// ---------------------------------------------------------------------------------------------------------------
// the real shaders

const WEB = join(import.meta.dirname, '..', '..')
const SHADERS = join(WEB, 'src', 'wgsl')
const files = readdirSync(SHADERS).filter((f) => f.endsWith('.wgsl')).sort()
const sources = [...files.map((name) => ({ name, text: readFileSync(join(SHADERS, name), 'utf8') })), ...VIRTUAL]
const results = lintWgsl(sources, MODULES, ROLES)
const COUNTED = [...PINNED, ...AUDITED, ...LIBRARY]
const actual = {
  counts: Object.fromEntries(COUNTED.filter((f) => results[f]).map((f) => [f, results[f]!.counts])) as Counts,
  unknown: Object.fromEntries(COUNTED.filter((f) => results[f]?.unknown.length).map((f) => [f, results[f]!.unknown])),
}
const COUNTS = join(import.meta.dirname, 'counts.json')

describe('the real shaders', () => {
  it('writes each raw alignment coefficient only in back substitution', () => {
    // On Apple the last iteration of the in-place scaling loop could leave the raw brightness step in the job.
    const code = sources.find((s) => s.name === 'align.wgsl')!.text.replace(/\/\/[^\n]*/g, '')
    const writes = code.match(/\bstep\s*\[[^\]]+\]\s*=(?!=)[^;]+;/g)
    expect(writes).toHaveLength(1)
    expect(writes![0]).toContain('divCR(')
  })

  it('are found', () => {
    expect(files.length, 'the scan found no file at all, so it proves nothing').toBeGreaterThan(20)
    const total = Object.values(actual.counts).flatMap((c) => Object.values(c)).reduce((s, n) => s + n, 0)
    expect(total, 'the scan found no operation at all, so it proves nothing').toBeGreaterThan(500)
  })

  it('each is in exactly one list: pinned, audited, the library, or not pinned with its reason', () => {
    const lists = [...PINNED, ...AUDITED, ...LIBRARY, ...Object.keys(NOT_PINNED)]
    expect(files.filter((f) => lists.filter((l) => l === f).length !== 1)).toEqual([])
    expect(lists.filter((f) => !files.includes(f))).toEqual([])
  })

  it('every shader the host imports is in a module the lint compiles', () => {
    const imported = new Set<string>()
    for (const dir of ['src', 'harness']) {
      for (const path of readdirSync(join(WEB, dir), { recursive: true }) as string[]) {
        if (!path.endsWith('.ts')) continue
        for (const m of readFileSync(join(WEB, dir, path), 'utf8').matchAll(/wgsl\/([\w-]+\.wgsl)\?raw/g)) imported.add(m[1]!)
      }
    }
    expect(imported.size, 'the scan found no import at all, so it proves nothing').toBeGreaterThan(20)
    expect([...imported].filter((f) => !MODULES.some((m) => m.includes(f)))).toEqual([])
  })

  it('stores no pin of a pinned value: that one is refused outright', () => {
    expect(Object.entries(actual.counts).filter(([, c]) => c['pin of pinned'])).toEqual([])
  })

  it('counts no more and no fewer than counts.json (the ratchet)', () => {
    const s = stored(COUNTS, actual)
    expect(differences(s.counts, actual.counts), `the counts now:\n${format(actual)}`).toEqual([])
  })

  it('cannot tell the type of no more and no fewer names than counts.json lists', () => {
    const s = stored(COUNTS, actual)
    expect(actual.unknown).toEqual(s.unknown)
  })

  // (pin1 step 3, the review's K1, its plant P9) the zero made an override in a real kernel file: every read of the
  // uniform's zero field replaced. On this Mac the fft words then went 3,726,722 apart; here the lint alone must see it.
  it.for<[string, string]>([['fft.wgsl', 'batch.zero'], ['peaks.wgsl', 'peaks.zero'], ['maps.wgsl', 'size.zero'],
    ['i420.wgsl', 'lumaRow.zero'], ['luma32.wgsl', 'row.zero'], ['small.wgsl', 'pr.zero']])('refuses a zero made an override in %s', ([file, field]) => {
    const planted = sources.map((s) => s.name === file
      ? { name: s.name, text: 'override ZERO_O: f32 = 0.0;\n' + s.text.replaceAll(field, 'ZERO_O') }
      : s)
    expect(sources.find((s) => s.name === file)!.text.includes(field), `${file} reads no ${field}`).toBe(true)
    expect(results[file]!.counts['zero not uniform']).toBeUndefined()
    expect(lintWgsl(planted, MODULES, ROLES)[file]!.counts['zero not uniform']).toBeGreaterThan(0)
  })

  // (pin1 step 4, step 3's verifier V2, its plant I) another field of the same uniform as the zero: passed every test
  // (pin1, step 5c) the sums from 0.0 the step removed (decisive's, lumaHalf's, and ten more), each put back: counted
  it.for<[string, string, string]>([
    ['pairs.wgsl', '    var s = z;\n    for (var p = 0u; p < 16u; p++) {', '    var s = 0.0;\n    for (var p = 0u; p < 16u; p++) {'],
    ['small.wgsl', '  var s = z;\n  for (var dy = 0u; dy < 2u; dy++) {', '  var s = 0.0;\n  for (var dy = 0u; dy < 2u; dy++) {'],
    ['fft.wgsl', '    var s = z;\n    for (var x = 0u; x < batch.w; x += 16u)', '    var s = 0.0;\n    for (var x = 0u; x < batch.w; x += 16u)'],
    ['pairs.wgsl', '  var s = vec2f(z);', '  var s = vec2f(0.0);'],
  ])('refuses a sum from 0.0 put back in %s', ([file, from, to]) => {
    const text = sources.find((s) => s.name === file)!.text
    expect(text.split(from).length, `${file}: ${from}`).toBe(2)
    expect(results[file]!.counts['sum from 0.0']).toBeUndefined()
    const planted = sources.map((s) => (s.name === file ? { name: s.name, text: s.text.replace(from, to) } : s))
    expect(lintWgsl(planted, MODULES, ROLES)[file]!.counts['sum from 0.0']).toBe(1)
  })

  it('refuses another field of the batch as the zero in fft.wgsl', () => {
    const file = 'fft.wgsl'
    const text = sources.find((s) => s.name === file)!.text
    expect(text.includes('let z = batch.zero;'), `${file} reads no batch.zero`).toBe(true)
    const planted = sources.map((s) => (s.name === file ? { name: s.name, text: s.text.replace('let z = batch.zero;', 'let z = batch.tiny;') } : s))
    expect(lintWgsl(planted, MODULES, ROLES)[file]!.counts['zero not uniform']).toBeGreaterThan(0)
  })

  it('knows the named functions of the plan', () => {
    expect([...NAMED]).toEqual(['pin', 'pmul', 'padd', 'pin3', 'pin4', 'twoSumP', 'twoProdP', 'prcp', 'divN', 'divCR', 'divOdd',
      'pinSqrt', 'fmaExact', 'samplePositionP', 'wholeP', 'luma16P', 'biP', 'mix4P', 'halfP', 'lumaP', 'fmaP'])
  })
})

// ---------------------------------------------------------------------------------------------------------------
// (pin1, step 2; the review of 7a9e771, P2) the bodies of the pinned functions themselves. The lint above takes
// arithmetic inside a named function of the library as its own, so here the pinned part of arithmetic.wgsl (from its
// marker to the end) is walked as a PINNED file: each f32 + - * must sit as the first argument of a barrier (pmul and
// padd are pin(a * b, z) and pin(a + b, z)), and no fma, no division, no root or other approximate built-in is left.
// The one site kept: samplePositionP's f32(2 * i), exact for |i| under 2^23 (its domain). Then what the lint does not
// count: no select (one arm must run, as written), no override (the zero is a uniform), and the barriers exactly the OR
// (pin1, step 5c; an XOR before).

const ARITHMETIC = readFileSync(join(SHADERS, 'arithmetic.wgsl'), 'utf8')
const MARKER = '// (pin1, step 2) The pinned functions.'
const BARRIER_LINES = [
  'fn pin(x: f32, z: f32) -> f32 { return bitcast<f32>(bitcast<u32>(x) | bitcast<u32>(z)); }',
  'fn pmul(a: f32, b: f32, z: f32) -> f32 { return pin(a * b, z); }',
  'fn padd(a: f32, b: f32, z: f32) -> f32 { return pin(a + b, z); }',
  'fn pin3(x: vec3f, z: f32) -> vec3f { return bitcast<vec3f>(bitcast<vec3u>(x) | vec3u(bitcast<u32>(z))); }',
  'fn pin4(x: vec4f, z: f32) -> vec4f { return bitcast<vec4f>(bitcast<vec4u>(x) | vec4u(bitcast<u32>(z))); }',
]

/** what is wrong in the pinned part of an arithmetic.wgsl text: the lint's counts there, its unknown names, the refused
 * words, and the barrier lines missing */
const pinnedBodies = (text: string) => {
  const at = text.indexOf(MARKER)
  if (at < 0) return { marker: false }
  const part = text.slice(at)
  // (pin1 step 5) the part before the marker beside it, as the library, so that the twins' names of the file (W, H,
  // FULL_LUMA, struct Bi) resolve; a call into an old function that hides arithmetic is still counted in the part
  // (pin1, step 5b) and the switch's line the host writes before the file (src/wgsl/arithmetic.ts), so that FUSED_BY_CARD
  // resolves
  const r = lintWgsl([{ name: PINNED_PART, text: part }, { name: 'library-head', text: text.slice(0, at) }, { name: 'switch', text: fusedLine('card') }],
    [['switch', 'library-head', PINNED_PART]], { [PINNED_PART]: 'pinned', 'library-head': 'library', switch: 'library' })[PINNED_PART]!
  // fmaP's one fma, pin's first argument itself, is the one fma allowed (the lint holds where it is): taken out once
  const code = part.replace(/\/\/[^\n]*/g, '').replace('return pin(fma(a, b, c), z);', '')
  const lines = part.split('\n')
  return {
    marker: true,
    counts: r.counts,
    sites: r.sites.map((s) => `${s.kind}: ${lines[s.line - 1]!.trim()}`),
    unknown: r.unknown,
    refused: [...code.matchAll(/\b(select|override|fma|sqrt|inverseSqrt|exp2|exp|log2|log|pow)\b/g)].map((m) => m[1]),
    barriers: BARRIER_LINES.filter((l) => !part.includes(l)),
  }
}

describe('the bodies of the pinned functions in arithmetic.wgsl', () => {
  const clean = {
    marker: true, counts: { 'f32 of int': 1 }, sites: ['f32 of int: let a = padd(f32(2 * i), -end, z);'], unknown: [], refused: [], barriers: [],
  }

  it('round each f32 + - * alone through the barrier, with no fma, division, root, select or override', () => {
    expect(pinnedBodies(ARITHMETIC)).toEqual(clean)
  })

  // each planted in the real file (its first place), one at a time: the review's W1, W2, W4 and W5, and the two words the lint does not count
  const plants: [string, string, string][] = [
    ['prcp\'s Newton step unpinned (W1)', 'y = padd(y, pmul(y, padd(1.0, -pmul(m, y, z), z), z), z);', 'y = y + y * (1.0 - m * y);'],
    ['pmul without its barrier (W2)', 'fn pmul(a: f32, b: f32, z: f32) -> f32 { return pin(a * b, z); }', 'fn pmul(a: f32, b: f32, z: f32) -> f32 { return a * b; }'],
    ['pin returning x (W4)', 'fn pin(x: f32, z: f32) -> f32 { return bitcast<f32>(bitcast<u32>(x) | bitcast<u32>(z)); }', 'fn pin(x: f32, z: f32) -> f32 { return x; }'],
    // (pin1, step 5c) the barrier an XOR again: two that meet where an operation is folded cancel
    ['pin an XOR', 'return bitcast<f32>(bitcast<u32>(x) | bitcast<u32>(z)); }', 'return bitcast<f32>(bitcast<u32>(x) ^ bitcast<u32>(z)); }'],
    ['pin4 an XOR', 'bitcast<vec4u>(x) | vec4u', 'bitcast<vec4u>(x) ^ vec4u'],
    ['fmaExact as a true fma (W5)', 'return padd(t.hi, roundOddP(t.lo, p.lo, z), z);', 'return fma(a, b, c);'],
    ['a select in place of if/else', 'if (r1 > h) { qf = qb + 1u; }', 'qf = select(qf, qb + 1u, r1 > h); if (false) { }'],
    ['a card division', 'let h = divCR(r, end, z);', 'let h = r / end;'],
    ['the zero as an override', 'fn pin(x: f32, z: f32) -> f32 {', 'override ZERO: f32 = 0.0;\nfn pin(x: f32, z: f32) -> f32 {'],
    // (pin1 step 5) the twins: mix4P's fma the card's, biP's weight a plain product, lumaP calling the old half
    ['mix4P with a true fma', 'acc = fmaP(ne, b.ne, acc, z);', 'acc = fma(ne, b.ne, acc);'],
    // (pin1, step 5b) the switch: fmaP's fma outside pin, as a plain product and sum (the kernel words' plant of the mode
    // 'card'), a second function with an fma in pin, the switch made an override
    ['fmaP\'s fma outside pin', 'if (FUSED_BY_CARD) { return pin(fma(a, b, c), z); }', 'if (FUSED_BY_CARD) { return fma(a, b, c); }'],
    ['fmaP\'s fma as a plain product and sum', 'if (FUSED_BY_CARD) { return pin(fma(a, b, c), z); }', 'if (FUSED_BY_CARD) { return pin(a * b + c, z); }'],
    ['a second function with an fma in pin', 'fn wholeP(n: u32, z: f32)', 'fn fmaQ(a: f32, b: f32, c: f32, z: f32) -> f32 { return pin(fma(a, b, c), z); }\nfn wholeP(n: u32, z: f32)'],
    ['the switch an override', 'fn fmaP(a: f32', 'override FUSED_BY_CARD: bool = true;\nfn fmaP(a: f32'],
    ['biP with a plain product', 'pmul(west, north, z), pmul(east, north, z)', 'west * north, pmul(east, north, z)'],
    ['lumaP calling the old half', 'unpack2x16float(halfP(bitcast<f32>(word), z)).x', 'unpack2x16float(half(bitcast<f32>(word))).x'],
  ]
  it.for(plants)('refuses %s', ([, from, to]) => {
    expect(ARITHMETIC.includes(from), `the text to plant is not in arithmetic.wgsl: ${from}`).toBe(true)
    expect(pinnedBodies(ARITHMETIC.replace(from, to))).not.toEqual(clean)
  })
})
