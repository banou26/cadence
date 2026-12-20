/** The card's exact arithmetic, checked before the tab's own linking trusts it (link2, Part A 2). The chains place their points
 * in double-float made of f32 (src/wgsl/vote.wgsl), held exact against two drivers by tricks (an integer XOR barrier,
 * Dekker's product, a four-term division; out/agents/link1/browser.md); the carry's reads need a fused multiply-add. A
 * card or a driver nobody here has tried may break one silently: wrong grid positions, wrong counts, chains that are
 * not the reference's. So at the analyst's start one pass and one read-back: made-up operands whose exact results the
 * host knows in doubles (a sum that cancels, a product, a quotient, a fused multiply-add) and the places of a carry's
 * 32,400 cells under a matrix of a golden shot. (link3) A card that is not exact, or on which the check cannot run,
 * keeps its analysis (the cuts, the scout, the oracle's entries need none of this): only the tab's own linking stays
 * off once a later slice wires it, and the page says why (src/analyse/analyst.ts). Functions and plain data. */

import type { Gpu } from '../device.ts'
import type { Matrix } from '../seeds/host.ts'

import { gpuWait } from '../completion.ts'
import { bind, pipeline, popScopes, storage, uniform } from '../device.ts'
import { f32 } from '../host.ts'
import { arithmetic, fusedMode, type Fused } from '../wgsl/arithmetic.ts'
import voteWgsl from '../wgsl/vote.wgsl?raw'
import wordsWgsl from '../wgsl/words.wgsl?raw'
import { finer, inverse } from './chains.ts'
import { matrixWords } from './card.ts'
import type { HostReport } from './host-word.ts'
import { caseWords, wordCases, wordsReport, type WordsReport } from './words.ts'

const CELLS = 32400

/** The operands (a, b): sums whose rounding error is not zero and some that cancel, products with an error, quotients
 * that do not end, and random ones over the ranges the places meet. */
export const operands = (n = 64) => {
  const fixed: [number, number][] = [
    [1, 2 ** -30], [1 + 2 ** -20, -1], [3, 2 ** -25 + 2 ** -40], [1919, -1918.9999], [f32(0.1), f32(0.2)],
    [1 + 2 ** -12, 1 + 2 ** -12], [f32(1 / 3), 3], [f32(0.9999826), f32(1.735)], [1, 3], [2, 7], [f32(239.5), f32(-0.0805)],
    [-(1 + 2 ** -23), 1 + 2 ** -22],
  ]
  let seed = 7
  const rnd = () => { seed = (seed * 1103515245 + 12345) % 2147483648; return seed / 2147483648 }
  const out = new Float32Array(3 * n)
  for (let i = 0; i < n; i++) {
    const [a, b] = fixed[i] ?? [f32((rnd() - 0.5) * 4000), f32(i % 2 ? (rnd() - 0.5) * 2e-3 : (rnd() + 0.5) * 2000)]
    out.set([a, b, f32(f32(a) * f32(b))], 3 * i)
  }
  return out
}

/** A golden shot's carry (1877-5255, carry 15: link1's near tie) as _carry places it: finer(inv(m), 1/8). */
const MATRIX: Matrix = finer(inverse([0.999982599445375, -3.511974633532521e-05, 1.735008742563133, 3.511974633532521e-05, 0.999982599445375, -0.0805093411728483, 0, 0, 1]), 0.5 / 4)

const bits = new DataView(new ArrayBuffer(4))
/** The next f32 above an f32 value. */
const nextUp = (f: number) => {
  if (f === 0) return 2 ** -149
  bits.setFloat32(0, f)
  const u = bits.getUint32(0)
  bits.setUint32(0, f > 0 ? u + 1 : u - 1)
  return bits.getFloat32(0)
}

/** Where the card's answers are not the exact ones: the first few, as plain words; empty when exact. `words` are the
 * arith entry's eight numbers a pair, `places` the places entry's three a cell. */
export const offOf = (pairs: Float32Array, words: Float32Array, places: Float32Array, m: Matrix = MATRIX) => {
  const off: string[] = []
  const n = pairs.length / 3
  for (let i = 0; i < n; i++) {
    const a = pairs[3 * i]!, b = pairs[3 * i + 1]!, p = pairs[3 * i + 2]!
    const [sh, sl, ph, pl, qh, ql, rem] = Array.from(words.subarray(8 * i, 8 * i + 7))
    if (sh! + sl! !== a + b) off.push(`a sum (${a} + ${b})`)
    if (ph! + pl! !== a * b) off.push(`a product (${a} x ${b})`)
    const quotient = qh! + ql!
    if (!Number.isFinite(quotient) || Math.abs(quotient - a / b) > 2 ** -44 * Math.abs(a / b)) off.push(`a quotient (${a} / ${b})`)
    if (rem !== a * b - p) off.push(`a fused multiply-add (${a} x ${b})`)
  }
  // tracks._sample's places, exact doubles rounded as torch rounds (out/agents/link1/browser.md "Places")
  const w = 240, h = 135
  let cells = 0
  for (let c = 0; c < CELLS; c++) {
    const x = c % w, y = Math.floor(c / w)
    const d = ((m[6]! * x) + (m[7]! * y)) + m[8]!
    const sx = (((m[0]! * x) + (m[1]! * y)) + m[2]!) / d, sy = (((m[3]! * x) + (m[4]! * y)) + m[5]!) / d
    const gx = f32(((sx * 2) / (w - 1)) - 1), gy = f32(((sy * 2) / (h - 1)) - 1)
    const place = (g: number, size: number) => Math.min(Math.max(f32(f32(f32(g + 1) / 2) * (size - 1)), 0), size - 1)
    const inside = sx >= 0 && sx <= w - 1 && sy >= 0 && sy <= h - 1 ? 1 : 0
    // a grid value within a double-float's rounding (2^-44 relative) of the middle of two f32 values may round either
    // way on an exact card (link1's near tie, shot 42's carry 15 cell 7256): there the place of either is taken, and no
    // other (link3: any value was)
    const other = (g: number, f: number) => (g > f ? nextUp(f) : -nextUp(-f))
    const tie = (g: number, f: number) => Math.abs(g - (f + other(g, f)) / 2) <= 2 ** -44 * Math.abs(g)
    const ok = (got: number, g: number, f: number, size: number) => got === place(f, size) || (tie(g, f) && got === place(other(g, f), size))
    const gxd = ((sx * 2) / (w - 1)) - 1, gyd = ((sy * 2) / (h - 1)) - 1
    if (places[3 * c + 2] !== inside || !ok(places[3 * c]!, gxd, gx, w) || !ok(places[3 * c + 1]!, gyd, gy, h)) cells++
  }
  if (cells) off.push(`${cells} places of ${CELLS}`)
  return off
}

/** (pin1, step 1) the host word's report, or not run (not asked, or its own error) */
const hostOf = async (host?: () => HostReport | Promise<HostReport>): Promise<HostReport> => {
  if (!host) return { ran: false, cases: 0, differ: 0, first: [], ms: 0, why: 'not asked' }
  try {
    return await host()
  } catch (error) {
    return { ran: false, cases: 0, differ: 0, first: [], ms: 0, why: String(error) }
  }
}

/** (pin1, step 2) what the words entry gives when it did not run: its reason */
const notRun = (why: string, mode: Fused = fusedMode()): WordsReport =>
  ({ ran: false, cases: 0, differ: 0, subnormal: 0, controls: 0, families: {}, controlOps: {}, first: [], why, fused: { mode, cases: 0, apart: 0, says: 'not run' }, barrier: { cases: 0, apart: 0, says: 'not run' } })

/** The words' pipeline, once a device, made apart from the device's other pipelines: its module is made inside error
 * scopes of its own, pushed and popped around that one call (no other scope can come between), so a driver that does
 * not take words.wgsl leaves no error on the device; that one entry is then reported as not run. */
const wordsPipes = new WeakMap<GPUDevice, Map<Fused, Promise<GPUComputePipeline>>>()
/** The words' text in a mode of the switch (`cold`: the check's salt, else 0). */
export const wordsCode = (mode: Fused, cold: number) =>
  arithmetic(mode) + '\n' + (cold ? salted(wordsWgsl, 'vec2u(0xffffffffu)', `vec2u(${cold}u)`) : wordsWgsl)
/** (tests/link/exact.test.ts holds that the module is made of wordsCode in the mode given) */
export const wordsPipeline = (device: GPUDevice, cold: number, mode: Fused) => {
  // (pin1, step 5b) one a device and mode of the switch: the words run in the mode the session's kernels use
  if (!wordsPipes.has(device)) wordsPipes.set(device, new Map())
  const pipes = wordsPipes.get(device)!
  const known = cold ? undefined : pipes.get(mode)
  if (known) return known
  const code = wordsCode(mode, cold)
  device.pushErrorScope('internal')
  device.pushErrorScope('out-of-memory')
  device.pushErrorScope('validation')
  const module = device.createShaderModule({ label: 'exact words', code })
  const scopes = popScopes(device)
  const made = (async () => {
    const errors = [...(await scopes).filter((e) => e !== null).map((e) => e.message),
      ...(await module.getCompilationInfo()).messages.filter((m) => m.type === 'error').map((m) => `${m.lineNum}:${m.linePos} ${m.message}`)]
    if (errors.length) throw new Error(errors[0]!)
    return device.createComputePipelineAsync({ label: 'exact words', layout: 'auto', compute: { module, entryPoint: 'pinnedWords' } })
  })()
  if (cold) return made
  pipes.set(mode, made)
  made.catch(() => pipes.delete(mode))
  return made
}

/** `text` with its one `from` made `to` (a test's question, `cold`: a text no shader cache has seen) */
const salted = (text: string, from: string, to: string) => {
  if (text.split(from).length !== 2) throw new Error(`the text to make new has not one ${from}`)
  return text.replace(from, to)
}

/** (pin1, step 2) The words' pass, after the check's verdict: its own buffers, encoder, submit and read-back, all made
 * inside error scopes of its own that are pushed and popped with no wait between (no other scope can come between),
 * so an error that the words alone raise (a refused bind group or submit, an out-of-memory on their buffers, an
 * internal error) is caught there, stays off the device's uncaught errors and is reported as `words.ran` false: the
 * check's verdict is made before and never reads it. `broken` (a test's question): the bind group lacks a binding. */
const wordsPass = async (g: Gpu, pipe: GPUComputePipeline, broken: boolean, mode: Fused): Promise<WordsReport> => {
  const { device } = g
  const cases = wordCases()
  const bytes = 8 * cases.length
  const seen = g.uncaptured.length
  const made: GPUBuffer[] = []
  let staging: GPUBuffer | undefined, mapped: Promise<void> | undefined, thrown: unknown
  device.pushErrorScope('internal')
  device.pushErrorScope('out-of-memory')
  device.pushErrorScope('validation')
  try {
    // the cases, their words and their uniform (the zero written as the bits 0x00000000)
    const input = storage(device, caseWords(cases))
    made.push(input)
    const out = storage(device, bytes)
    made.push(out)
    const u = uniform(device, new Uint32Array([cases.length, 0, 0, 0, 0, 0, 0, 0]))
    made.push(u)
    staging = device.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })
    made.push(staging)
    const e = device.createCommandEncoder()
    const pass = e.beginComputePass()
    pass.setPipeline(pipe)
    pass.setBindGroup(0, bind(device, pipe, broken ? [u, input] : [u, input, out]))
    pass.dispatchWorkgroups(Math.ceil(cases.length / 64))
    pass.end()
    e.copyBufferToBuffer(out, 0, staging, 0, bytes)
    device.queue.submit([e.finish()])
    mapped = gpuWait(device, staging.mapAsync(GPUMapMode.READ))
    // a map refused or aborted (its buffers destroyed below) is answered by the scopes or the catch below
    mapped.catch(() => undefined)
  } catch (error) {
    thrown = error
  }
  const scopes = popScopes(device)
  const why = (x: unknown) => notRun(`its pass: ${(x instanceof Error ? x.message : String(x)).split('\n')[0]}`)
  try {
    const errors = (await scopes).filter((e): e is GPUError => e !== null).map((e) => e.message)
    if (errors.length) return why(errors[0])
    if (thrown !== undefined) return why(thrown)
    await mapped
    const late = g.uncaptured.slice(seen)
    if (late.length) return why(late[0])
    const got = new Uint32Array(staging!.getMappedRange().slice(0))
    staging!.unmap()
    return wordsReport(cases, got, mode)
  } catch (error) {
    return why(error)
  } finally {
    for (const b of made) b.destroy()
  }
}

/** The check on the card: one submit, one read-back. `plain` (a test's question) takes the XOR barrier out of the
 * double-float, as the shader was before link1 found the drivers simplifying through it; `broken` adds a line no
 * compiler takes (a driver that does not compile the module): the check then throws. Whatever it made on the device
 * is released whether it ends or throws.
 * (pin1, step 2) `words` (in REPORT mode): the pinned functions of arithmetic.wgsl on the card against their exact
 * model (src/link/words.ts), in a pass and a read-back of their own after the check's (wordsPass). It changes nothing
 * else: `exact`, `why` and `off` are made before it and as before; a words pipeline that cannot be made, or a words
 * pass that the card refuses, is reported (`words.ran` false, its reason) and leaves no error on the device. `words`
 * false (a test's question) leaves the entry out, to time it; 'broken' (a test's question) breaks the words' pass.
 * `cold` (a test's question, to time a first visit): a nonzero u32 written into the check's two entries and into the
 * words' default word, so that no shader cache has seen their texts; the arithmetic is the same (the check's words
 * are ORed with the other entry's uniform field, which is 0 there; the words' default arm is never taken).
 * (pin1, step 1) `host` (in REPORT mode): the host word (src/link/host-word.ts hostReport, given by the caller: its
 * fixture reaches the tracks and the order, which the play page's analyst loads only with the shadow), a fixture of
 * the host's decision arithmetic run by this engine against its stored results; it changes nothing else, and its time
 * is in `ms`. Not given: reported as not run. */
export const exactOf = async (g: Gpu, plain: boolean | 'broken' | 'fault' = false, withWords: boolean | 'broken' = true, cold = 0, host?: () => HostReport | Promise<HostReport>) => {
  const t0 = performance.now()
  const { device } = g
  let code = arithmetic() + '\n' + voteWgsl
  if (plain === true) code = code.replace(/fn opaque\(x: f32\) -> f32 \{[^}]*\}/, 'fn opaque(x: f32) -> f32 { return x; }')
  if (plain === 'broken') code += '\nfn broken( {'
  if (cold) {
    code = salted(code, 'fn arith(@builtin(global_invocation_id) g: vec3u) {\n  if (g.x >= pr.count) { return; }',
      `fn arith(@builtin(global_invocation_id) g: vec3u) {\n  if (g.x >= (pr.count | (pr.hold & ${cold}u))) { return; }`)
    code = salted(code, 'let cells = pr.hold == 1u;', `let cells = (pr.hold | (pr.count & ${cold}u)) == 1u;`)
  }
  // asked first: its scopes are pushed and popped before the others' pipelines push theirs
  const mode = fusedMode()
  const asked = withWords ? wordsPipeline(device, cold, mode).catch((error: unknown) => error instanceof Error ? error : new Error(String(error))) : undefined
  const [arith, places] = await Promise.all([pipeline(device, 'exact arith', code, {}, 'arith'), pipeline(device, 'exact places', code, {}, 'places')])
  const got = await asked
  const pairs = operands()
  const n = pairs.length / 3
  const params = (count: number, hold: number) => {
    const d = new DataView(new ArrayBuffer(48))
    ;[count, 0, hold, 0].forEach((v, i) => d.setUint32(4 * i, v, true))
    ;[0, 0, 0, 0, 0, 1].forEach((v, i) => d.setFloat32(16 + 4 * i, v, true))
    return uniform(device, new Uint8Array(d.buffer))
  }
  const input = storage(device, pairs), mats = storage(device, matrixWords(MATRIX))
  const words = storage(device, n * 32), at = storage(device, CELLS * 12)
  const u1 = params(n, 0), u2 = params(0, 1)
  const staging = device.createBuffer({ size: n * 32 + CELLS * 12, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })
  const made = [staging, input, mats, words, at, u1, u2]
  // (wire2, H7) an error of the card during the check (a refused submit, an out-of-memory, an internal error, one the
  // device recorded uncaught meanwhile) means the check did not run: its read-back would be zeros, read as "not exact".
  // `fault` (a test): an input destroyed before the submit. (wire3, the review of 5c6c457: the page's line said "could
  // not run" twice) its words are the card's error alone: the page says that the check could not run
  const seen = g.uncaptured.length
  device.pushErrorScope('internal')
  device.pushErrorScope('out-of-memory')
  device.pushErrorScope('validation')
  let data = new ArrayBuffer(0), thrown: unknown
  try {
    if (plain === 'fault') input.destroy()
    const e = device.createCommandEncoder()
    const pass = e.beginComputePass()
    pass.setPipeline(arith)
    pass.setBindGroup(0, bind(device, arith, [u1, undefined, undefined, undefined, input, undefined, undefined, undefined, words]))
    pass.dispatchWorkgroups(Math.ceil(n / 64))
    pass.setPipeline(places)
    pass.setBindGroup(0, bind(device, places, [u2, undefined, undefined, mats, undefined, undefined, undefined, undefined, at]))
    pass.dispatchWorkgroups(Math.ceil(CELLS / 256))
    pass.end()
    e.copyBufferToBuffer(words, 0, staging, 0, n * 32)
    e.copyBufferToBuffer(at, 0, staging, n * 32, CELLS * 12)
    device.queue.submit([e.finish()])
    await gpuWait(device, staging.mapAsync(GPUMapMode.READ))
    data = staging.getMappedRange().slice(0)
    staging.unmap()
  } catch (error) {
    thrown = error
  } finally {
    for (const b of made) b.destroy()
  }
  const scoped = (await popScopes(device)).filter((e): e is GPUError => e !== null).map((e) => e.message)
  const errors = [...g.uncaptured.slice(seen), ...scoped]
  g.uncaptured.push(...scoped)
  if (errors.length) return { exact: false, ran: false, why: `a card error: ${errors[0]!.split('\n')[0]}`, off: [] as string[], ms: performance.now() - t0, words: notRun('a card error in the check'), host: await hostOf(host) }
  if (thrown !== undefined) throw thrown
  const off = offOf(pairs, new Float32Array(data, 0, n * 8), new Float32Array(data, n * 32, CELLS * 3))
  const verdict = { exact: off.length === 0, ran: true, why: off.length ? `the card's arithmetic is not exact (${off.slice(0, 3).join('; ')}${off.length > 3 ? `; ${off.length - 3} more` : ''})` : undefined, off }
  const report = !withWords ? notRun('not asked') : got instanceof Error ? notRun(`its pipeline: ${got.message.split('\n')[0]}`)
    : await wordsPass(g, got!, withWords === 'broken', mode)
  // (pin1, step 1) the host word, in the engine at hand: reported beside the card's words, nothing refused
  const hosted = await hostOf(host)
  return { ...verdict, ms: performance.now() - t0, words: report, host: hosted }
}
