import type { Gpu, Power } from '../src/device.ts'

import { bind, open, pipeline, read, scoped, storage, uniform } from '../src/device.ts'
import { exactOf } from '../src/link/exact.ts'
import { EXPECTED } from '../src/link/host-word-data.ts'
import { hostReport } from '../src/link/host-word.ts'
import { buildCases } from '../src/link/words.ts'
import * as P from '../src/link/pinned.ts'
import { arithmetic } from '../src/wgsl/arithmetic.ts'
import wordsWgsl from '../src/wgsl/words.wgsl?raw'

// (pin1, step 2) The pinned functions of arithmetic.wgsl on the card (tests/pinned.gpu.test.ts): exactOf's words entry
// against the exact host model, exactOf's time with and without it on fresh devices, and divCR and pinSqrt against
// another implementation that a test gives as WGSL text (the study's pinDiv and pinSqrt live in the test only).

const gpus = new Map<Power, Promise<Gpu>>()
const gpu = (power: Power) => {
  if (!gpus.has(power)) gpus.set(power, open(power))
  return gpus.get(power)!
}

/** exactOf on the page's device for `power`, words and all. `broken` (a test's question): the words' bind group lacks
 * a binding, an error of the words' pass alone, on a fresh device of its own (closed after it). `planted` (pin1-1, the
 * repair): the host word held against a stored word with its first result one bit off, as another engine would give */
export const pinnedWords = async (power: Power, broken = false, planted = false) => {
  const g = broken ? await open(power) : await gpu(power)
  const stored = planted ? EXPECTED.map(([n, b], i): readonly [string, string] => [n, i ? b : (BigInt(`0x${b}`) ^ 1n).toString(16).padStart(16, '0')]) : EXPECTED
  try {
    const r = await exactOf(g, false, broken ? 'broken' : true, 0, () => hostReport(stored))
    return { power, info: g.info, userAgent: navigator.userAgent, exact: r.exact, ran: r.ran, why: r.why, off: r.off, ms: r.ms, words: r.words, host: r.host, uncaptured: [...g.uncaptured] }
  } finally {
    if (broken) g.device.destroy()
  }
}

/** exactOf's ms on fresh devices (each closed after its check), with the words and without, in turn:
 * - `coldWith`, `coldWithout` (n + 1 each, first): exactOf with every text of the check and of the words new to every
 *   shader cache (exactOf's `cold`: a drawn word written in), as on a first visit. Their first pair is also given apart
 *   (`firstWith`, `firstWithout`): the first fresh devices of this timing, often slower for reasons not the words';
 * - `withWords`, `without` (n each): the same texts every time, so the browser's caches hold them (a later visit);
 * - `cold` (n): the words' module and pipeline alone made from a new text (step 2's first figure);
 * - `casesMs`: the host's time to make the cases once (a first visit's share, not in the times above but the first).
 * The words' cost on a first visit is median(coldWith) - median(coldWithout) + casesMs: that is the figure for the
 * plan's 50 ms stop line. */
export const pinnedTimes = async (power: Power, n: number) => {
  const withWords: number[] = [], without: number[] = [], cold: number[] = [], coldWith: number[] = [], coldWithout: number[] = []
  let info: Gpu['info'] = {}
  const c0 = performance.now()
  buildCases()
  const casesMs = performance.now() - c0
  const fresh = async (words: boolean, salt: number) => {
    const g = await open(power)
    info = g.info
    try {
      const r = await exactOf(g, false, words, salt)
      if (!r.exact) throw new Error(`the check failed on a fresh device: ${r.why}`)
      if (words && !r.words.ran) throw new Error(`the words did not run on a fresh device: ${r.words.why}`)
      return r.ms
    } finally {
      g.device.destroy()
    }
  }
  const drawn = () => 1 + ((Math.random() * (2 ** 32 - 2)) >>> 0)
  for (let k = 0; k < 2 * (n + 1); k++) {
    const words = k % 2 === 0
    ;(words ? coldWith : coldWithout).push(await fresh(words, drawn()))
  }
  for (let k = 0; k < 2 * n; k++) {
    const words = k % 2 === 0
    ;(words ? withWords : without).push(await fresh(words, 0))
  }
  for (let k = 0; k < n; k++) {
    const g = await open(power)
    try {
      const t0 = performance.now()
      // a comment alone is dropped before the driver's compiler (its cache hit at 2.4 ms here): the default word changed
      const code = `${arithmetic()}\n${wordsWgsl}`.replace('vec2u(0xffffffffu)', `vec2u(${(Math.random() * 2 ** 32) >>> 0}u)`)
      if (code === `${arithmetic()}\n${wordsWgsl}`) throw new Error('the words text has no default word to change')
      const module = g.device.createShaderModule({ code })
      await module.getCompilationInfo()
      await g.device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'pinnedWords' } })
      cold.push(performance.now() - t0)
    } finally {
      g.device.destroy()
    }
  }
  return { power, info, casesMs, firstWith: coldWith[0]!, firstWithout: coldWithout[0]!, coldWith, coldWithout, withWords, without, cold }
}

/** a seeded generator of u32 words (xorshift32) */
const generator = (seed: number) => {
  let s = seed >>> 0 || 1
  return () => {
    s ^= s << 13; s >>>= 0
    s ^= s >>> 17
    s ^= s << 5; s >>>= 0
    return s
  }
}

/** `n` inputs of two words each: `div` pairs (a, b) normal with exponents in [-60, 60], signs drawn, so that every
 * quotient is normal (the study's pinDiv falls back to the card's own division outside: a first run with [-64, 63] had
 * 128 of 2^20 quotients under 2^-126, where divCR gives a zero by its contract and the card's division on this Mac
 * missed the correctly rounded subnormal on 19);
 * `sqrt` positive normals over every exponent (the second word 0) */
const inputsOf = (kind: 'div' | 'sqrt', n: number, seed: number) => {
  const next = generator(seed)
  const out = new Uint32Array(2 * n)
  const r = (lo: number, hi: number, signed: boolean) => (((signed ? next() & 0x80000000 : 0) | ((lo + (next() % (hi - lo + 1)) + 127) << 23) | (next() & 0x7fffff)) >>> 0)
  for (let i = 0; i < n; i++) {
    if (kind === 'div') { out[2 * i] = r(-60, 60, true); out[2 * i + 1] = r(-60, 60, true) } else { out[2 * i] = r(-126, 127, false) }
  }
  return out
}

/** Runs `entry` of arithmetic.wgsl + `code` on `n` inputs (binding 0 a uniform: count, then the zero's bits 0;
 * binding 1 the inputs, two words each; binding 2 two words out each: ours, then theirs), and compares: ours against
 * theirs, ours against the host model, theirs against the host's Math.fround of the double operation. */
export const pinnedAgainst = async (power: Power, kind: 'div' | 'sqrt', code: string, entry: string, n: number, seed: number) => {
  const g = await gpu(power)
  const { device } = g
  return scoped(device, `pinned ${entry}`, async () => {
    const pipe = await pipeline(device, `pinned ${entry}`, arithmetic() + '\n' + code, {}, entry)
    const input = inputsOf(kind, n, seed)
    const u = uniform(device, new Uint32Array([n, 0, 0, 0, 0, 0, 0, 0]))
    const inp = storage(device, input), out = storage(device, input.byteLength)
    const e = device.createCommandEncoder()
    const pass = e.beginComputePass()
    pass.setPipeline(pipe)
    pass.setBindGroup(0, bind(device, pipe, [u, inp, out]))
    pass.dispatchWorkgroups(Math.ceil(n / 64))
    pass.end()
    device.queue.submit([e.finish()])
    const got = new Uint32Array(await read(device, out, input.byteLength))
    for (const b of [u, inp, out]) b.destroy()
    let apart = 0, oursOff = 0, theirsOff = 0
    const first: string[] = []
    for (let i = 0; i < n; i++) {
      const a = P.ofBits(input[2 * i]!), b = P.ofBits(input[2 * i + 1]!)
      const want = P.bitsOf(kind === 'div' ? P.divCR(a, b) : P.pinSqrt(a))
      const exact = P.bitsOf(kind === 'div' ? Math.fround(a / b) : Math.fround(Math.sqrt(a)))
      const ours = got[2 * i]!, theirs = got[2 * i + 1]!
      if (ours !== theirs) apart++
      if (ours !== want) oursOff++
      if (theirs !== exact) theirsOff++
      if ((ours !== theirs || ours !== want) && first.length < 6) first.push(`${kind} ${a} ${b}: ours 0x${ours.toString(16)}, theirs 0x${theirs.toString(16)}, model 0x${want.toString(16)}`)
    }
    return { power, info: g.info, kind, n, apart, oursOff, theirsOff, first, uncaptured: [...g.uncaptured] }
  })
}
