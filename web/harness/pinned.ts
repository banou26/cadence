import type { Gpu, Power } from '../src/device.ts'

import { bind, open, pipeline, read, scoped, storage, uniform } from '../src/device.ts'
import { hostReport } from './host-word.ts'
import * as P from './pinned-model.ts'
import { caseWords, wordCases, wordsReport } from './words.ts'
import { arithmetic, fusedMode } from '../src/wgsl/arithmetic.ts'
import wordsWgsl from './words.wgsl?raw'

// The pinned functions of arithmetic.wgsl on the card (tests/pinned.gpu.test.ts), against the exact host model, and
// divCR and pinSqrt against another implementation that a test gives as WGSL text (the study's pinDiv and pinSqrt live
// in the test only).

const gpus = new Map<Power, Promise<Gpu>>()
const gpu = (power: Power) => {
  if (!gpus.has(power)) gpus.set(power, open(power))
  return gpus.get(power)!
}

/** The words of harness/words.wgsl on the card against their exact model, one case a thread, and the host's own decision
 * arithmetic in this browser's engine against its stored results. */
export const pinnedWords = async (power: Power) => {
  const g = await gpu(power)
  const { device } = g
  const words = await scoped(device, 'pinned words', async () => {
    const pipe = await pipeline(device, 'pinned words', arithmetic() + '\n' + wordsWgsl, {}, 'pinnedWords')
    const cases = wordCases(), bytes = 8 * cases.length
    const u = uniform(device, new Uint32Array([cases.length, 0, 0, 0, 0, 0, 0, 0]))
    const input = storage(device, caseWords(cases)), out = storage(device, bytes)
    const e = device.createCommandEncoder()
    const pass = e.beginComputePass()
    pass.setPipeline(pipe)
    pass.setBindGroup(0, bind(device, pipe, [u, input, out]))
    pass.dispatchWorkgroups(Math.ceil(cases.length / 64))
    pass.end()
    device.queue.submit([e.finish()])
    const got = new Uint32Array(await read(device, out, bytes))
    for (const b of [u, input, out]) b.destroy()
    return wordsReport(cases, got, fusedMode())
  })
  return { power, info: g.info, userAgent: navigator.userAgent, words, host: hostReport(), uncaptured: [...g.uncaptured] }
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
