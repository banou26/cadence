/** The card's exact arithmetic, checked before the tab's own linking trusts it (link2, Part A 2). The chains place their points
 * in double-float made of f32 (src/wgsl/vote.wgsl), held exact against two drivers by tricks (an integer XOR barrier,
 * Dekker's product, a four-term division; out/agents/link1/browser.md); the carry's reads need a fused multiply-add. A
 * card or a driver nobody here has tried may break one silently: wrong grid positions, wrong counts, chains that are
 * not the reference's. So at the start one pass and one read-back: made-up operands whose exact results the host knows
 * in doubles (a sum that cancels, a product, a quotient, a fused multiply-add) and the places of a carry's 32,400 cells
 * under a matrix of a golden shot. On a card that is not exact, or on which the check cannot run, nothing is linked and
 * the video plays as it is. Functions and plain data. */

import type { Gpu } from '../device.ts'
import type { Matrix } from '../seeds/host.ts'

import { mapAsync } from '@banou/ponyfill/webgpu'
import { bind, pipeline, popScopes, storage, uniform } from '../device.ts'
import { f32 } from '../host.ts'
import arithmetic from '../wgsl/arithmetic.wgsl?raw'
import voteWgsl from '../wgsl/vote.wgsl?raw'
import { finer, inverse } from './chains.ts'
import { matrixWords } from './card.ts'
import checkPlaces from './places.wasm?url&inline'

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

// Check every cell with the ordinary rounding. Only disagreements need
// the slower tie rule. Keep the same check on all cells without Wasm.
const differentPlaces = (places: Float32Array, m: Matrix) => {
  if (places.length !== CELLS * 3 || m[6] !== 0 || m[7] !== 0 || m[8] !== 1) return
  if (new Uint8Array(Uint16Array.of(1).buffer)[0] !== 1) return
  try {
    const code = Uint8Array.from(atob(checkPlaces.split(',')[1]!), (c) => c.charCodeAt(0))
    const { memory, different } = new WebAssembly.Instance(new WebAssembly.Module(code)).exports as {
      memory: WebAssembly.Memory, different: (...args: number[]) => number,
    }
    new Float32Array(memory.buffer).set(places)
    return new Uint32Array(memory.buffer, 0, different(m[0]!, m[1]!, m[2]!, m[3]!, m[4]!, m[5]!))
  } catch {
    return
  }
}

const w = 240, h = 135

// For a float32 coordinate g, the smallest positive g + 1 is 2^-24.
// Halving the rounded sum is exact, so scale by half the extent.
const place = (g: number, last: number) => Math.min(Math.max(f32(f32(g + 1) * (last / 2)), 0), last)

// Within the double-float error of a midpoint, either neighbour may
// be correct. Check the other only when the nearer one disagrees.
const ok = (got: number, g: number, last: number) => {
  const f = f32(g)
  if (got === place(f, last)) return true
  const other = g > f ? nextUp(f) : -nextUp(-f)
  return Math.abs(g - (f + other) / 2) <= 2 ** -44 * Math.abs(g) && got === place(other, last)
}

/** Where the card's answers are not the exact ones: the first few, as plain words; empty when exact. `words` are the
 * arith entry's eight numbers a pair, `places` the places entry's three a cell. With Wasm enabled,
 * check the same affine places there first and examine any differences here. */
export const offOf = (pairs: Float32Array, words: Float32Array, places: Float32Array, m: Matrix = MATRIX, wasm = false) => {
  const off: string[] = []
  const n = pairs.length / 3
  for (let i = 0; i < n; i++) {
    const a = pairs[3 * i]!, b = pairs[3 * i + 1]!, p = pairs[3 * i + 2]!
    const j = 8 * i
    if (words[j]! + words[j + 1]! !== a + b) off.push(`a sum (${a} + ${b})`)
    if (words[j + 2]! + words[j + 3]! !== a * b) off.push(`a product (${a} x ${b})`)
    const quotient = words[j + 4]! + words[j + 5]!
    if (!Number.isFinite(quotient) || Math.abs(quotient - a / b) > 2 ** -44 * Math.abs(a / b)) off.push(`a quotient (${a} / ${b})`)
    if (words[j + 6] !== a * b - p) off.push(`a fused multiply-add (${a} x ${b})`)
  }
  const differences = wasm ? differentPlaces(places, m) : undefined
  const count = differences ? differences.length : CELLS
  if (count === 0) return off
  const xx = m[0]!, xy = m[1]!, tx = m[2]!, yx = m[3]!, yy = m[4]!, ty = m[5]!
  const ax = m[6]!, ay = m[7]!, d0 = m[8]!
  let cells = 0
  for (let i = 0; i < count; i++) {
    const c = differences ? differences[i]! : i
    const x = c % w, y = Math.floor(c / w)
    const d = ((ax * x) + (ay * y)) + d0
    const u = (xx * x + xy * y) + tx, v = (yx * x + yy * y) + ty
    const sx = d === 1 ? u : u / d, sy = d === 1 ? v : v / d
    const inside = sx >= 0 && sx <= w - 1 && sy >= 0 && sy <= h - 1 ? 1 : 0
    const gxd = ((sx * 2) / (w - 1)) - 1, gyd = ((sy * 2) / (h - 1)) - 1
    if (places[3 * c + 2] !== inside || !ok(places[3 * c]!, gxd, w - 1) || !ok(places[3 * c + 1]!, gyd, h - 1)) cells++
  }
  if (cells) off.push(`${cells} places of ${CELLS}`)
  return off
}

/** The check on the card: one submit, one read-back. `plain` (a test's question) takes the XOR barrier out of the
 * double-float, as the shader was before link1 found the drivers simplifying through it. Whatever it made on the device
 * is released whether it ends or throws. */
export const exactOf = async (g: Gpu, plain: boolean | 'fault' = false, wasm = false) => {
  const t0 = performance.now()
  const { device } = g
  let code = arithmetic + '\n' + voteWgsl
  if (plain === true) code = code.replace(/fn opaque\(x: f32\) -> f32 \{[^}]*\}/, 'fn opaque(x: f32) -> f32 { return x; }')
  const [arith, places] = await Promise.all([pipeline(device, 'exact arith', code, {}, 'arith'), pipeline(device, 'exact places', code, {}, 'places')])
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
    await mapAsync(staging, device.queue, GPUMapMode.READ)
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
  if (errors.length) return { exact: false, ran: false, why: `a card error: ${errors[0]!.split('\n')[0]}`, off: [] as string[], ms: performance.now() - t0 }
  if (thrown !== undefined) throw thrown
  const off = offOf(pairs, new Float32Array(data, 0, n * 8), new Float32Array(data, n * 32, CELLS * 3), MATRIX, wasm)
  return { exact: off.length === 0, ran: true, why: off.length ? `the card's arithmetic is not exact (${off.slice(0, 3).join('; ')}${off.length > 3 ? `; ${off.length - 3} more` : ''})` : undefined, off, ms: performance.now() - t0 }
}
