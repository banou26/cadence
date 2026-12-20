import type { Gpu, Power } from '../src/device.ts'

import { bind, open, pipeline, read, scoped, storage, uniform } from '../src/device.ts'
import { f16bits, f32, H, POINTS, positions, W } from '../src/host.ts'
import { WEIGHTS } from '../src/analyse/cuts.ts'
import { identityGrid, matrixWords, voteBytes } from '../src/link/card.ts'
import { operands } from '../src/link/exact.ts'
import * as P from '../src/link/pinned.ts'
import { measureCall, measureConstants, measureJob, putMeasureState } from '../src/link/measure.ts'
import { lossInvs } from '../src/loss.ts'
import { callData, iterData, LEVELS, type Level } from '../src/seeds/align.ts'
import { hann, IDENTITY_MATRIX, pairBytes, pairNumbers, SCALES, WINDOWS } from '../src/seeds/host.ts'
import { permutation, PLACES, SHAPES, twiddles, zoomPlaces } from '../src/seeds/transform.ts'
import { BT709, lumaParams, UNIT } from '../src/source/host.ts'
import alignWgsl from '../src/wgsl/align.wgsl?raw'
import arithmeticWgsl from '../src/wgsl/arithmetic.wgsl?raw'
import doubleWgsl from '../src/wgsl/double.wgsl?raw'
import fftWgsl from '../src/wgsl/fft.wgsl?raw'
import i420Wgsl from '../src/wgsl/i420.wgsl?raw'
import yuvWgsl from '../src/wgsl/yuv.wgsl?raw'
import identityWgsl from '../src/wgsl/identity.wgsl?raw'
import intervalWgsl from '../src/wgsl/interval.wgsl?raw'
import luma32Wgsl from '../src/wgsl/luma32.wgsl?raw'
import mapsWgsl from '../src/wgsl/maps.wgsl?raw'
import measureWgsl from '../src/wgsl/measure.wgsl?raw'
import normalWgsl from '../src/wgsl/normal.wgsl?raw'
import pairsWgsl from '../src/wgsl/pairs.wgsl?raw'
import peaksWgsl from '../src/wgsl/peaks.wgsl?raw'
import smallWgsl from '../src/wgsl/small.wgsl?raw'
import tracksWgsl from '../src/wgsl/tracks.wgsl?raw'
import voteWgsl from '../src/wgsl/vote.wgsl?raw'
import { arithmetic, fusedMode, type Fused } from '../src/wgsl/arithmetic.ts'
import * as M from './kernel-model.ts'
import * as L from './link-model.ts'

// (pin1, step 3) The pinned kernels' words (tests/kernels.gpu.test.ts): each kernel as the library compiles it
// (arithmetic.wgsl, a newline, the kernel's file, the library's constants: src/seeds/transform.ts, src/source/i420.ts,
// src/analyse/shadow.ts, src/analyse/cuts-gpu.ts) runs on made-up inputs with the uniforms the library writes (the zero
// the bits 0x00000000), and EVERY word it writes is compared with the host model of harness/kernel-model.ts, which is
// written operation by operation on src/link/pinned.ts. A planted fault replaces a text of one source file (a test's
// question: the words must then differ). Also the kernels' cost by kind (kernelCost), for any texts of the kernel files.

/** the sources a module is made of, by file name, and a planted fault: `from` replaced by `to` in `file` */
export type Plant = { file: string, from: string, to: string }
const SOURCES: Record<string, string> = {
  'arithmetic.wgsl': arithmeticWgsl, 'fft.wgsl': fftWgsl, 'peaks.wgsl': peaksWgsl, 'maps.wgsl': mapsWgsl,
  'i420.wgsl': yuvWgsl + '\n' + i420Wgsl, 'luma32.wgsl': luma32Wgsl, 'small.wgsl': smallWgsl, 'normal.wgsl': normalWgsl, 'align.wgsl': alignWgsl,
  'pairs.wgsl': pairsWgsl, 'identity.wgsl': identityWgsl, 'interval.wgsl': intervalWgsl,
  'double.wgsl': doubleWgsl, 'measure.wgsl': measureWgsl, 'vote.wgsl': voteWgsl, 'tracks.wgsl': tracksWgsl,
}
/** the text of a source, planted */
const text = (file: string, plant?: Plant) => {
  const t = SOURCES[file]!
  if (!plant || plant.file !== file) return t
  if (!t.includes(plant.from)) throw new Error(`the plant's text is not in ${file}: ${plant.from}`)
  return t.replace(plant.from, plant.to)
}
/** (pin1, step 5b) arithmetic.wgsl as the library joins it (src/wgsl/arithmetic.ts: the switch's line in `mode`, then
 * the file), planted or given */
const lib = (mode: Fused, plant?: Plant, texts?: Record<string, string>) => arithmetic(mode, texts?.['arithmetic.wgsl'] ?? text('arithmetic.wgsl', plant))
export { lib as kernelArithmetic }
/** a kernel's module as the library joins it */
const moduleOf = (file: string, mode: Fused, plant?: Plant, texts?: Record<string, string>) => lib(mode, plant, texts) + '\n' + (texts?.[file] ?? text(file, plant))
/** align.wgsl's module as src/seeds/align.ts joins it: arithmetic.wgsl, normal.wgsl, align.wgsl */
const alignModule = (mode: Fused, plant?: Plant, texts?: Record<string, string>) =>
  [lib(mode, plant, texts), texts?.['normal.wgsl'] ?? text('normal.wgsl', plant), texts?.['align.wgsl'] ?? text('align.wgsl', plant)].join('\n')

const gpus = new Map<Power, Promise<Gpu>>()
const gpu = (power: Power) => {
  if (!gpus.has(power)) gpus.set(power, open(power))
  return gpus.get(power)!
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
/** an f32 of full significand in +-[2^lo, 2^(hi + 1)) */
const drawn = (next: () => number, lo: number, hi: number) =>
  P.ofBits(((next() & 0x80000000) | ((lo + (next() % (hi - lo + 1)) + 127) << 23) | (next() & 0x7fffff)) >>> 0)

/** words compared, stage by stage: how many, how many apart, how many the card wrote as -0 (the review's K6: where pmul's
 * -0, which prod(a, b, +0) gave as +0, reaches an output word), the first few apart */
type Tally = { stages: Record<string, { words: number, apart: number, negativeZeros: number }>, first: string[] }
const tally = (): Tally => ({ stages: {}, first: [] })
const compare = (t: Tally, stage: string, got: ArrayBufferLike, want: Float32Array | Uint32Array) => {
  const g = new Uint32Array(got, 0, want.length)
  const w = want instanceof Float32Array ? new Uint32Array(want.buffer, want.byteOffset, want.length) : want
  let apart = 0, negativeZeros = 0
  for (let i = 0; i < w.length; i++) {
    if (g[i] === 0x80000000) negativeZeros++
    if (g[i] === w[i]) continue
    apart++
    if (t.first.length < 8) t.first.push(`${stage}[${i}]: 0x${g[i]!.toString(16)}, the model 0x${w[i]!.toString(16)}`)
  }
  const totals = t.stages[stage] ??= { words: 0, apart: 0, negativeZeros: 0 }
  totals.words += w.length
  totals.apart += apart
  totals.negativeZeros += negativeZeros
}
const result = (g: Gpu, kernel: string, t: Tally, extra: Record<string, unknown> = {}) => {
  const words = Object.values(t.stages).reduce((s, x) => s + x.words, 0)
  const apart = Object.values(t.stages).reduce((s, x) => s + x.apart, 0)
  return { kernel, power: g.power, info: g.info, words, apart, stages: t.stages, first: t.first, ...extra, uncaptured: [...g.uncaptured] }
}

/** one pass of dispatches, submitted */
type Dispatch = [GPUComputePipeline, (GPUBuffer | undefined)[], number, number?, number?]
const resources = (bindings: Record<number, GPUBuffer>) => {
  const list: (GPUBuffer | undefined)[] = []
  for (const [index, buffer] of Object.entries(bindings)) list[Number(index)] = buffer
  return list
}
const run = (device: GPUDevice, list: Dispatch[], query?: { set: GPUQuerySet, at: number }) => {
  const e = device.createCommandEncoder()
  const pass = e.beginComputePass(query ? { timestampWrites: { querySet: query.set, beginningOfPassWriteIndex: query.at, endOfPassWriteIndex: query.at + 1 } } : undefined)
  for (const [pipe, resources, x, y = 1, z = 1] of list) {
    pass.setPipeline(pipe)
    pass.setBindGroup(0, bind(device, pipe, resources))
    pass.dispatchWorkgroups(x, y, z)
  }
  pass.end()
  device.queue.submit([e.finish()])
}
const readAll = (device: GPUDevice, b: GPUBuffer, bytes: number) => read(device, b, bytes)

// ---------------------------------------------------------------------------------------------------------------
// the uniforms, as the library writes them

/** fft.wgsl's Batch (src/seeds/transform.ts batch, src/analyse/cuts-gpu.ts batchOf) */
const batchData = (h: number, w: number, mapW: number, inverse: boolean) => {
  const d = new DataView(new ArrayBuffer(32))
  ;[h, w, w / 2 + 1, mapW, inverse ? 1 : 0].forEach((v, i) => d.setUint32(4 * i, v, true))
  d.setFloat32(20, 0, true)
  d.setFloat32(24, f32(1 / (h * w)), true)
  d.setFloat32(28, f32(1e-12), true)
  return new Uint8Array(d.buffer)
}
const itemsData = (list: M.Item[]) => {
  const data = new Uint32Array(8 * list.length)
  list.forEach((it, i) => data.set([it.map, it.r0, it.c0, it.mean, it.a, it.b, it.out, 0], 8 * i))
  return data
}
/** peaks.wgsl's Peaks (src/seeds/transform.ts peaksUniform) */
const peaksData = (h: number, w: number, count: number) => {
  const d = new DataView(new ArrayBuffer(48))
  ;[h, w, count, Math.ceil(h * w / 2048)].forEach((v, i) => d.setUint32(4 * i, v, true))
  ;[0, f32(-1e-9), w / 2, h / 2, w / 3, h / 3].forEach((v, i) => d.setFloat32(16 + 4 * i, v, true))
  return new Uint8Array(d.buffer)
}
const peakSizes = (h: number, w: number, count: number): M.PeakSizes =>
  ({ h, w, count, tiny: f32(-1e-9), halfW: f32(w / 2), halfH: f32(h / 2), thirdW: f32(w / 3), thirdH: f32(h / 3) })
/** maps.wgsl's Size (src/seeds/transform.ts size) */
const sizeData = (w: number, h: number, count = 0, first = 0) => {
  const d = new DataView(new ArrayBuffer(32))
  d.setUint32(0, w, true)
  d.setUint32(4, h, true)
  d.setUint32(8, count, true)
  d.setFloat32(12, 0, true)
  d.setUint32(16, first, true)
  return new Uint8Array(d.buffer)
}
const tablesOf = (n: number): M.Tables => ({ perm: permutation(n), tw: twiddles(n), hann: hann(n) })

// ---------------------------------------------------------------------------------------------------------------
// the words

/** fft.wgsl: windowMeans, rowsForward, cols, crossCols and rowsInverse on 2 K windows of 135 x 240 (the cut finder's
 * size: rows of 240 = 2^4 3 5 points, columns of 135 = 3^3 5, so every radix) in made-up maps; B is A moved by (5, -3)
 * pixels with a little noise, so that the surfaces have a peak; one window of each side is all zeros and one constant.
 * Then divOdd(s, n) against divCR(s, f32(n)) on 2^16 sums for the windows' counts and two with odd parts near 2^16. */
const fftWords = async (g: Gpu, mode: Fused, plant?: Plant) => {
  const { device } = g
  const h = 135, w = 240, bins = w / 2 + 1, mapW = 260, mapH = 150, K = 24
  const code = moduleOf('fft.wgsl', mode, plant)
  const pipe = (entry: string, n: number) => pipeline(device, `kernel words ${entry} ${n}`, code, { N: n }, entry)
  const means = await pipe('windowMeans', 960), rowsP = await pipe('rowsForward', w), colsP = await pipe('cols', h)
  const crossP = await pipe('crossCols', h), inverseP = await pipe('rowsInverse', w)
  const next = generator(20261221)
  const size = mapW * mapH
  const maps = new Float32Array(4 * size)
  for (let i = 0; i < size; i++) maps[i] = drawn(next, -12, -2)
  for (let y = 0; y < mapH; y++) for (let x = 0; x < mapW; x++) maps[size + y * mapW + x] = f32(maps[((y - 3 + mapH) % mapH) * mapW + (x + 5) % mapW]! + drawn(next, -16, -10))
  maps.fill(0.0625, 3 * size, 4 * size)
  const list: M.Item[] = []
  for (let side = 0; side < 2; side++) {
    for (let k = 0; k < K; k++) {
      const map = k === K - 2 ? 2 * size : k === K - 1 ? 3 * size : side * size
      list.push({ map, r0: (7 * k) % (mapH - h + 1), c0: (13 * k) % (mapW - w + 1), mean: side * K + k, a: 0, b: 0, out: side * K + k })
    }
  }
  const pairs = Array.from({ length: K }, (_, k): M.Item => ({ map: 0, r0: 0, c0: 0, mean: 0, a: k, b: K + k, out: k }))
  const rows = tablesOf(w), cols = tablesOf(h)
  const fb = uniform(device, batchData(h, w, mapW, false)), ib = uniform(device, batchData(h, w, w, true))
  const items = storage(device, itemsData(list)), pairItems = storage(device, itemsData(pairs))
  const mapsB = storage(device, maps), meansB = storage(device, 2 * K * 4)
  const spec = storage(device, 2 * K * h * bins * 8), cross = storage(device, K * h * bins * 8), surface = storage(device, K * h * w * 4)
  const t = { rows: { perm: storage(device, rows.perm), tw: storage(device, rows.tw), hann: storage(device, rows.hann) }, cols: { perm: storage(device, cols.perm), tw: storage(device, cols.tw), hann: storage(device, cols.hann) } }
  const all = [fb, ib, items, pairItems, mapsB, meansB, spec, cross, surface, ...Object.values(t.rows), ...Object.values(t.cols)]
  try {
    const out = tally()
    const b: M.Batch = { h, w, mapW }
    const mm = new Float32Array(2 * K)
    run(device, [[means, [fb, items, undefined, undefined, mapsB, undefined, undefined, undefined, undefined, undefined, undefined, meansB], 2 * K]])
    M.windowMeans(maps, list, b, mm)
    compare(out, 'windowMeans', await readAll(device, meansB, 2 * K * 4), mm)
    run(device, [[rowsP, [fb, items, t.rows.perm, t.rows.tw, mapsB, meansB, t.cols.hann, t.rows.hann, spec], h, 2 * K]])
    const sm = new Float32Array(2 * K * h * bins * 2)
    M.rowsForward(maps, mm, list, b, rows, cols, sm)
    compare(out, 'rowsForward', await readAll(device, spec, sm.byteLength), sm)
    run(device, [[colsP, [fb, items, t.cols.perm, t.cols.tw, undefined, undefined, undefined, undefined, spec], bins, 2 * K]])
    M.cols(list, b, cols, sm)
    compare(out, 'cols', await readAll(device, spec, sm.byteLength), sm)
    run(device, [[crossP, [ib, pairItems, t.cols.perm, t.cols.tw, undefined, undefined, undefined, undefined, cross, spec, spec], bins, K]])
    const cm = new Float32Array(K * h * bins * 2)
    M.crossCols(pairs, b, cols, sm, sm, cm, f32(1e-12))
    compare(out, 'crossCols', await readAll(device, cross, cm.byteLength), cm)
    run(device, [[inverseP, [ib, pairItems, t.rows.perm, t.rows.tw, undefined, undefined, undefined, undefined, cross, undefined, undefined, surface], h, K]])
    const um = new Float32Array(K * h * w)
    M.rowsInverse(pairs, b, rows, cm, um, f32(1 / (h * w)))
    compare(out, 'rowsInverse', await readAll(device, surface, um.byteLength), um)
    return result(g, 'fft', out, { odd: await oddAgainstCR(g, mode, plant) })
  } finally {
    for (const x of all) x.destroy()
  }
}

/** divOdd(s, n) and divCR(s, f32(n)) on the card for the windows' counts n: both are the correctly rounded quotient */
const oddAgainstCR = async (g: Gpu, mode: Fused, plant?: Plant) => {
  const { device } = g
  const code = moduleOf('fft.wgsl', mode, plant) + `
struct OddParams { count: u32, n: u32, p1: u32, p2: u32, zero: f32, q0: f32, q1: f32, q2: f32 }
@group(0) @binding(0) var<uniform> op: OddParams;
@group(0) @binding(1) var<storage, read> oddIn: array<f32>;
@group(0) @binding(2) var<storage, read_write> oddOut: array<u32>;
@compute @workgroup_size(64)
fn oddAgainst(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= op.count) { return; }
  oddOut[2u * g.x] = bitcast<u32>(divOdd(oddIn[g.x], op.n));
  oddOut[2u * g.x + 1u] = bitcast<u32>(divCR(oddIn[g.x], wholeP(op.n, op.zero), op.zero));
}`
  const pipe = await pipeline(device, 'kernel words oddAgainst', code, { N: 960 }, 'oddAgainst')
  const count = 1 << 16
  const next = generator(20261222)
  const out: Record<string, { apart: number, oddOff: number, crOff: number }> = {}
  // (pin1 step 4) and counts whose odd part is near divOdd's bound (2^16), where one factor 2 kept in the odd part shows
  for (const n of [32400, 129600, 518400, 2 * 65535, 16 * 49999]) {
    const s = Float32Array.from({ length: count }, () => drawn(next, -20, 19))
    const u = uniform(device, new Uint32Array([count, n, 0, 0, 0, 0, 0, 0]))
    const inp = storage(device, s), res = storage(device, 8 * count)
    run(device, [[pipe, [u, inp, res], count / 64]])
    const got = new Uint32Array(await readAll(device, res, 8 * count))
    let apart = 0, oddOff = 0, crOff = 0
    for (let i = 0; i < count; i++) {
      const want = P.bitsOf(Math.fround(s[i]! / n))
      if (got[2 * i] !== got[2 * i + 1]) apart++
      if (got[2 * i] !== want) oddOff++
      if (got[2 * i + 1] !== want) crOff++
    }
    out[n] = { apart, oddOff, crOff }
    for (const x of [u, inp, res]) x.destroy()
  }
  return out
}

/** peaks.wgsl: tiles and merge on made-up surfaces: smooth bumps at fractional centres (so every vertex has low bits)
 * over noise, a peak by each edge and corner (the shift folded past w and h), one past a third (far), equal heights, a
 * flat zero surface and one under -1; 8 of 135 x 240 with count 4 and 3 of 270 x 480 with count 1 (the scale search);
 * and 4,096 drawn surfaces of 4 x 4 with count 4. A vertex's last bits reach a slot only where they cross a rounding of
 * x + vx + w/2, whose ulp is 2^8 or more times vx's on the library's sizes: at w = 4 it is a few times, so the
 * 32,768 vertices there show a quotient or a sum of the vertex done otherwise (a few on the large surfaces would not). */
const peaksWords = async (g: Gpu, mode: Fused, plant?: Plant) => {
  const { device } = g
  const code = moduleOf('peaks.wgsl', mode, plant)
  const tilesP = await pipeline(device, 'kernel words tiles', code, {}, 'tiles')
  const mergeP = await pipeline(device, 'kernel words merge', code, {}, 'merge')
  const next = generator(20261223)
  const surfaceOf = (h: number, w: number, kind: number) => {
    const s = new Float32Array(h * w)
    if (kind === 6) return s
    if (kind === 7) return s.fill(-1.5)
    if (kind === 8) { for (let i = 0; i < s.length; i++) s[i] = drawn(next, -4, -1); return s }
    for (let i = 0; i < s.length; i++) s[i] = drawn(next, -9, -6)
    const bumps: [number, number, number][] = kind === 5
      ? [[40, 60, 0.5], [90, 180, 0.5]]
      : [[h / 2 + 0.3 * kind, w / 2 - 0.37, 0.9], [0.4, w - 0.6 - kind, 0.7], [h - 0.45, 1.2 + kind, 0.6], [h / 2, 0.31, 0.65], [2.2, w / 3 + 20.4, 0.8]]
    for (const [cy, cx, a] of bumps) {
      for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
          const dy = Math.min(Math.abs(y - cy), h - Math.abs(y - cy)), dx = Math.min(Math.abs(x - cx), w - Math.abs(x - cx))
          if (dx < 4 && dy < 4) s[y * w + x] = kind === 5 ? a : f32(s[y * w + x]! + a * Math.exp(-(dx * dx + dy * dy) / 2.3))
        }
      }
    }
    return s
  }
  const out = tally()
  for (const [h, w, count, kinds] of [[135, 240, 4, [0, 1, 2, 3, 4, 5, 6, 7]], [270, 480, 1, [0, 3, 7]], [4, 4, 4, Array<number>(4096).fill(8)]] as const) {
    const n = kinds.length, size = h * w, tiles = Math.ceil(size / 2048)
    const surfaces = new Float32Array(n * size)
    kinds.forEach((k, i) => surfaces.set(surfaceOf(h, w, k), i * size))
    const u = uniform(device, peaksData(h, w, count))
    const list = storage(device, new Uint32Array(Array.from({ length: n }, (_, i) => [i, i * count, 0, 0]).flat()))
    const sb = storage(device, surfaces), best = storage(device, n * tiles * 4 * 8), slots = storage(device, n * count * 16)
    try {
      run(device, [[tilesP, [u, list, sb, best], tiles, n]])
      const s = peakSizes(h, w, count)
      const bm = new Uint32Array(n * tiles * 4 * 2)
      for (let i = 0; i < n; i++) M.tiles(surfaces, i * size, s, i, bm)
      const bg = new Uint32Array(await readAll(device, best, bm.byteLength))
      // a rank past `count` is never written: compare the ranks written
      const written = (a: Uint32Array) => Uint32Array.from({ length: n * tiles * count * 2 }, (_, k) => a[(Math.floor(k / (2 * count)) * 4 + Math.floor(k / 2) % count) * 2 + (k % 2)]!)
      compare(out, `tiles ${h}x${w}`, written(bg).buffer, written(bm))
      run(device, [[mergeP, [u, list, sb, best, slots], n]])
      const sm = new Float32Array(n * count * 4)
      for (let i = 0; i < n; i++) M.merge(surfaces, i * size, s, i, bm, sm, i * count)
      compare(out, `merge ${h}x${w}`, await readAll(device, slots, sm.byteLength), sm)
    } finally {
      for (const x of [u, list, sb, best, slots]) x.destroy()
    }
  }
  return result(g, 'peaks', out)
}

/** maps.wgsl: halveFrame, halveMap, both highpasses, means and 5 of the 41 zoomed maps on a made-up frame of half
 * precision luma (W x H, values 0 to 1, zeros and subnormal halves among them, a flat block) */
const mapsWords = async (g: Gpu, mode: Fused, plant?: Plant) => {
  const { device } = g
  const code = moduleOf('maps.wgsl', mode, plant)
  const entry = (e: string) => pipeline(device, `kernel words ${e}`, code, {}, e)
  const halveFrameP = await entry('halveFrame'), halveMapP = await entry('halveMap'), highpassP = await entry('highpass')
  const meansP = await entry('means'), zoomedP = await entry('zoomed')
  const next = generator(20261224)
  const frame = new Uint32Array(W * H / 2)
  const halfBits = () => { const r = next() % 16; return r === 0 ? 0 : r === 1 ? next() % 0x400 : next() % 0x3c01 }
  for (let i = 0; i < frame.length; i++) frame[i] = (halfBits() | (halfBits() << 16)) >>> 0
  for (let y = 100; y < 140; y++) for (let x = 100; x < 140; x++) frame[y * W / 2 + x] = 0x38003800
  const places = zoomPlaces()
  const sizes = { full: uniform(device, sizeData(W, H)), half: uniform(device, sizeData(960, 540)), quarter: uniform(device, sizeData(480, 270)) }
  const frameB = storage(device, frame), half = storage(device, 960 * 540 * 4), quarter = storage(device, 480 * 270 * 4)
  const highH = storage(device, 960 * 540 * 4), highQ = storage(device, 480 * 270 * 4), mean = storage(device, W * H * 4)
  const moved = storage(device, SCALES.length * 129600 * 4), placesB = storage(device, places)
  const scales = [0, 7, 20, 33, 40]
  const zoomOne = scales.map((j) => uniform(device, sizeData(480, 270, SCALES.length, j)))
  const all = [...Object.values(sizes), frameB, half, quarter, highH, highQ, mean, moved, placesB, ...zoomOne]
  try {
    run(device, [
      [halveFrameP, [frameB, undefined, half, sizes.full], 960 / 16, Math.ceil(540 / 16)],
      [halveMapP, [undefined, half, quarter, sizes.quarter], 480 / 16, Math.ceil(270 / 16)],
      [highpassP, [undefined, half, highH, sizes.half], 960 / 16, Math.ceil(540 / 16)],
      [highpassP, [undefined, quarter, highQ, sizes.quarter], 480 / 16, Math.ceil(270 / 16)],
      [meansP, [frameB, undefined, mean, sizes.full], W / 16, Math.ceil(H / 16)],
      ...scales.map((_, k): Dispatch => [zoomedP, [undefined, highQ, moved, zoomOne[k], placesB], 480 / 16, Math.ceil(270 / 16), 1]),
    ])
    const out = tally()
    const hm = M.halveFrame(frame, W, H)
    compare(out, 'halveFrame', await readAll(device, half, hm.byteLength), hm)
    const qm = M.halveMap(hm, 480, 270)
    compare(out, 'halveMap', await readAll(device, quarter, qm.byteLength), qm)
    const hh = M.highpass(hm, 960, 540)
    compare(out, 'highpass 960x540', await readAll(device, highH, hh.byteLength), hh)
    const hq = M.highpass(qm, 480, 270)
    compare(out, 'highpass 480x270', await readAll(device, highQ, hq.byteLength), hq)
    const m3 = M.means3(frame, W, H)
    compare(out, 'means', await readAll(device, mean, m3.byteLength), m3)
    const mv = await readAll(device, moved, SCALES.length * 129600 * 4)
    for (const j of scales) compare(out, `zoomed ${j}`, mv.slice(j * 129600 * 4, (j + 1) * 129600 * 4), M.zoomed(hq, 480, 270, places, SCALES.length, j))
    return result(g, 'maps', out)
  } finally {
    for (const x of all) x.destroy()
  }
}

/** luma16P where the luma is made: luma32.wgsl (16 bit words and bytes), i420.wgsl (linkLuma, and scan's half
 * precision), small.wgsl's lumaHalf (the cut finder's), each on a made-up frame; and luma16 against luma16P on 2^20
 * drawn words in one kernel */
const lumaWords = async (g: Gpu, mode: Fused, plant?: Plant) => {
  const { device } = g
  const next = generator(20261225)
  const out = tally()
  const row16 = lumaParams(BT709, true), row8 = lumaParams(BT709)
  const w16 = [row16[0]!, row16[1]!, row16[2]!] as const
  // luma32.wgsl
  {
    const pipe = await pipeline(device, 'kernel words luma32', moduleOf('luma32.wgsl', mode, plant), {}, 'main')
    const words = new Uint32Array(2 * W * H).map(() => next())
    for (let i = 1; i < words.length; i += 2) words[i] = (words[i]! | 0xffff0000) >>> 0
    const bytes = new Uint32Array(W * H).map(() => next())
    const unit = storage(device, UNIT), frame = storage(device, W * H * 4)
    for (const [name, data, row] of [['luma32 words', words, row16], ['luma32 bytes', bytes, row8]] as const) {
      const rgba = storage(device, data), u = uniform(device, row)
      run(device, [[pipe, [rgba, unit, u, frame], Math.min(65535, Math.ceil(W * H / 256)), Math.ceil(W * H / 256 / 65535)]])
      const want = new Float32Array(W * H)
      for (let i = 0; i < W * H; i++) want[i] = name === 'luma32 words' ? P.luma16P(data[2 * i]!, data[2 * i + 1]!, w16) : M.lumaBytes(data[i]!, row, UNIT)
      compare(out, name, await readAll(device, frame, W * H * 4), want)
      rgba.destroy(); u.destroy()
    }
    unit.destroy(); frame.destroy()
  }
  // i420.wgsl
  {
    const code = moduleOf('i420.wgsl', mode, plant)
    const link = await pipeline(device, 'kernel words I420 link', code, { TEN: 0 }, 'linkLuma')
    const scan = await pipeline(device, 'kernel words I420 scan', code, { TEN: 0 }, 'scan')
    const planes = new Uint8Array(W * H * 3 / 2).map(() => next() & 0xff)
    const input = storage(device, planes), row = uniform(device, row16), rgba = storage(device, W * H * 8)
    const f32s = storage(device, W * H * 4), halves = storage(device, W * H * 2)
    run(device, [[link, [input, undefined, row, f32s], Math.ceil(W / 32), Math.ceil(H / 16)], [scan, [input, rgba, row, halves], Math.ceil(W / 32), Math.ceil(H / 16)]])
    const lm = new Float32Array(W * H), hm = new Uint32Array(W * H / 2)
    for (let y = 0; y < H; y++) {
      for (let x2 = 0; x2 < W / 2; x2++) {
        const [a, b, c, d] = M.i420Pair(planes, W, H, x2, y)
        const i = y * W + 2 * x2
        lm[i] = P.luma16P(a, b, w16)
        lm[i + 1] = P.luma16P(c, d, w16)
        hm[i >>> 1] = (f16bits(lm[i]!) | (f16bits(lm[i + 1]!) << 16)) >>> 0
      }
    }
    compare(out, 'i420 linkLuma', await readAll(device, f32s, W * H * 4), lm)
    compare(out, 'i420 scan', await readAll(device, halves, W * H * 2), hm)
    for (const x of [input, row, rgba, f32s, halves]) x.destroy()
  }
  // small.wgsl's lumaHalf (src/analyse/cuts-gpu.ts paramsOf: the zero, then the weights)
  {
    const SH = 270, SW = 480, LH = 135, LW = 240, SMALL_WORDS = 194400
    const pipe = await pipeline(device, 'kernel words lumaHalf', moduleOf('small.wgsl', mode, plant), {}, 'lumaHalf')
    const small = new Uint32Array(SMALL_WORDS).map(() => next())
    const d = new DataView(new ArrayBuffer(128))
    ;[0, 0, 0, 0, ...WEIGHTS].forEach((v, i) => d.setFloat32(16 + 4 * i, v, true))
    const p = uniform(device, new Uint8Array(d.buffer)), sb = storage(device, small), thumb = storage(device, (LH * LW + 3 * 54 * 96) * 4)
    run(device, [[pipe, [p, sb, undefined, undefined, undefined, undefined, thumb], Math.ceil(LW / 16), Math.ceil(LH / 16)]])
    const code16 = (ch: number, y: number, x: number) => { const i = (ch * SH + y) * SW + x; return (small[i >>> 1]! >>> (16 * (i & 1))) & 0xffff }
    const wc = [WEIGHTS[0]!, WEIGHTS[1]!, WEIGHTS[2]!] as const
    const tm = new Float32Array(LH * LW)
    for (let y = 0; y < LH; y++) {
      for (let x = 0; x < LW; x++) {
        let s = 0
        for (let dy = 0; dy < 2; dy++) for (let dx = 0; dx < 2; dx++) s = P.padd(s, P.luma16P((code16(0, 2 * y + dy, 2 * x + dx) | (code16(1, 2 * y + dy, 2 * x + dx) << 16)) >>> 0, code16(2, 2 * y + dy, 2 * x + dx), wc))
        tm[y * LW + x] = P.pmul(s, 0.25)
      }
    }
    compare(out, 'small lumaHalf', await readAll(device, thumb, tm.byteLength), tm)
    for (const x of [p, sb, thumb]) x.destroy()
  }
  // luma16 (the old function, kept for the renderer's files) against luma16P, one kernel, 2^20 drawn words
  const code = moduleOf('luma32.wgsl', mode, plant) + `
@group(0) @binding(4) var<storage, read> againstIn: array<u32>;
@group(0) @binding(5) var<storage, read_write> againstOut: array<u32>;
@compute @workgroup_size(64)
fn lumaAgainst(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x;
  let w = vec3f(row.r, row.g, row.b);
  againstOut[2u * i] = bitcast<u32>(luma16(againstIn[2u * i], againstIn[2u * i + 1u], w, row.zero));
  againstOut[2u * i + 1u] = bitcast<u32>(luma16P(againstIn[2u * i], againstIn[2u * i + 1u], w, row.zero));
}`
  const pipe = await pipeline(device, 'kernel words lumaAgainst', code, {}, 'lumaAgainst')
  const n = 1 << 20
  const words = new Uint32Array(2 * n).map(() => next())
  words.set([0, 0, 0xffffffff, 0xffffffff, 0xffff, 0, 0xffff0000, 0], 0)
  const row = uniform(device, row16), inp = storage(device, words), res = storage(device, 8 * n)
  run(device, [[pipe, [undefined, undefined, row, undefined, inp, res], n / 64]])
  const got = new Uint32Array(await readAll(device, res, 8 * n))
  let apart = 0, off = 0
  for (let i = 0; i < n; i++) {
    if (got[2 * i] !== got[2 * i + 1]) apart++
    if (got[2 * i + 1] !== P.bitsOf(P.luma16P(words[2 * i]!, words[2 * i + 1]!, w16))) off++
  }
  for (const x of [row, inp, res]) x.destroy()
  return result(g, 'luma', out, { against: { cases: n, apart, off } })
}

// ---------------------------------------------------------------------------------------------------------------
// (pin1, step 4) align.wgsl and normal.wgsl

/** a made-up level of w x h: smooth texture (two waves and a ridge) with drawn noise of full significand, values about
 * 0.2 to 0.8; B is A read at a zoom of 1.012 about the centre and moved by (1.37, -0.61) level pixels, plus other noise */
const levelPair = (next: () => number, w: number, h: number) => {
  const base = (x: number, y: number) => 0.5 + 0.18 * Math.sin(0.061 * x + 0.037 * y) + 0.12 * Math.cos(0.083 * y - 0.029 * x) + 0.05 * Math.sin(0.4 * x) * Math.cos(0.31 * y)
  const la = new Float32Array(w * h), lb = new Float32Array(w * h)
  const cx = (w - 1) / 2, cy = (h - 1) / 2
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      la[y * w + x] = f32(base(x, y) + 0.01 * (P.ofBits(0x3f800000 | (next() & 0x7fffff)) - 1.5))
      lb[y * w + x] = f32(base(cx + (x - cx) / 1.012 - 1.37, cy + (y - cy) / 1.012 + 0.61) + 0.01 * (P.ofBits(0x3f800000 | (next() & 0x7fffff)) - 1.5))
    }
  }
  return { la, lb }
}
/** a job's six numbers near the identity, every word of full significand, then its offset and bit */
const jobNear = (next: () => number, similarity: boolean, bit: number) => {
  const small = (scale: number) => f32(scale * (P.ofBits(0x3f800000 | (next() & 0x7fffff)) - 1.5))
  return similarity
    ? [f32(1 + small(0.02)), small(0.01), small(0.01), small(0.01), f32(1 + small(0.02)), small(0.01), 0, bit]
    : [1, 0, small(0.02), 0, 1, small(0.02), 0, bit]
}

/** the solve's inputs on their own: `jobs` jobs of `blocks` partial sums each whose total is a scaled diagonal dominant
 * matrix (so the Cholesky stays real) with drawn diagonals over 2^-2 .. 2^8 and drawn right sides. `wide` (pin1 step 5,
 * step 4's review K2): one diagonal over 2^10 .. 2^14 and one over 2^-11 .. 2^-10, 2^20 or more apart, so that the
 * damping (1e-6 of the diagonals' mean) is of the small diagonal's size and the mean's last bit shows there */
const solveInputs = (next: () => number, model: number, jobs: number, blocks: number, wide = false) => {
  const m = model === 1 ? 5 : 3
  const partial = new Float32Array(jobs * blocks * 20)
  const u = () => P.ofBits(0x3f800000 | (next() & 0x7fffff)) - 1.5
  for (let j = 0; j < jobs; j++) {
    const diag = Array.from({ length: m }, (_, a) => (wide && a === j % m ? drawn(next, 10, 13) : wide && a === (j + 1) % m ? drawn(next, -11, -11) : drawn(next, -2, 7)))
    const total = new Float64Array(20)
    let k = 0
    for (let a = 0; a < m; a++) for (let c = a; c < m; c++) total[k++] = a === c ? Math.abs(diag[a]!) : 0.3 * u() * Math.sqrt(Math.abs(diag[a]! * diag[c]!))
    for (let a = 0; a < m; a++) total[15 + a] = drawn(next, -6, 4)
    for (let b = 0; b < blocks; b++) for (let i = 0; i < 20; i++) partial[(j * blocks + b) * 20 + i] = f32(total[i]! * [0.5, 0.3125, 0.1875][b % 3]!)
  }
  return partial
}

/** align.wgsl, as src/seeds/align.ts compiles it and writes its uniforms (callData, iterData): the zoom (sums and solve,
 * ten steps at the quarter level on every point, then ten at the half level on every 7th; 3 jobs), the refinements
 * (load from candidates, ten steps on a chosen list of 30,000 points in pieces of 8 blocks, store; 12 jobs, translation
 * then similarity), and the solve on its own (512 jobs of made-up sums, both models). Every word of the partial sums
 * after each sums pass, the jobs after each solve, the marks and jobs of load and the candidates after store, against
 * harness/kernel-model.ts. What catches what: the drawn levels and places give every cubic weight, tap and product full
 * significands (a fused weight or a regrouped sum moves words); the loss weight 1 / g^2 at every point, and the
 * 4,096 + 300 solves' roots and quotients (a card's own division or root is not correctly rounded on some). */
const alignWords = async (g: Gpu, mode: Fused, plant?: Plant) => {
  const { device } = g
  const code = alignModule(mode, plant)
  const pipe = (entry: string) => pipeline(device, `kernel words align ${entry}`, code, {}, entry)
  const sumsP = await pipe('sums'), solveP = await pipe('solve'), loadP = await pipe('load'), storeP = await pipe('store')
  const next = generator(20261227)
  const out = tally()
  const made: GPUBuffer[] = []
  const keep = <T extends GPUBuffer>(b: T) => { made.push(b); return b }
  const none = keep(storage(device, 16))
  const callOf = (level: Level, model: 'translation' | 'similarity', every: number, weighted: boolean, jobs: number, blocks: number): M.AlignCall => {
    const l = LEVELS[level]
    return { w: l.w, h: l.h, model: model === 'similarity' ? 1 : 0, every, weighted, blocks, s: l.s, cx: l.cx, cy: l.cy, invS: f32(1 / l.s), damp: f32(1e-6), tiny: f32(1e-12) }
  }
  /** ten steps of a call: each sums pass (in pieces of `piece` blocks) and solve on the card and in the model, compared */
  const steps = async (name: string, c: M.AlignCall, level: Level, model: 'translation' | 'similarity', maps: M.AlignMaps, bufs: { la: GPUBuffer, lb: GPUBuffer, points: GPUBuffer, marks: GPUBuffer, header: GPUBuffer },
    jobsB: GPUBuffer, jobs: Float32Array, count: number, piece: number) => {
    const u = keep(uniform(device, callData(level, model, c.every, c.weighted, count, c.blocks)))
    const partialB = keep(storage(device, count * c.blocks * 20 * 4))
    const partial = new Float32Array(count * c.blocks * 20)
    const invs = lossInvs(2 / 255, 10)
    for (let it = 0; it < 10; it++) {
      const list: Dispatch[] = []
      for (let first = 0; first < c.blocks; first += piece) {
        const n = Math.min(piece, c.blocks - first)
        const itB = keep(uniform(device, iterData(invs[it]!, it, first)))
        list.push([sumsP, [u, itB, bufs.la, bufs.lb, bufs.points, bufs.marks, jobsB, partialB, bufs.header], n, count])
        M.alignSums(c, maps, jobs, count, invs[it]!, it, first, n, partial)
      }
      run(device, list)
      compare(out, `${name} sums ${it}`, await readAll(device, partialB, partial.byteLength), partial)
      const itB = keep(uniform(device, iterData(invs[it]!, it, 0)))
      run(device, [[solveP, [u, itB, undefined, undefined, undefined, undefined, jobsB, partialB], count]])
      M.alignSolve(c, jobs, count, it, partial)
      compare(out, `${name} solve ${it}`, await readAll(device, jobsB, jobs.byteLength), jobs)
    }
  }
  try {
    // the zoom: Q then H, 3 jobs (the library runs one a pair; a call takes several)
    {
      const q = levelPair(next, 480, 270), hh = levelPair(next, 960, 540)
      const jobs = Float32Array.from([0, 1, 2].flatMap(() => jobNear(next, true, 0)))
      const jobsB = keep(storage(device, jobs))
      const qB = { la: keep(storage(device, q.la)), lb: keep(storage(device, q.lb)), points: none, marks: none, header: none }
      const hB = { la: keep(storage(device, hh.la)), lb: keep(storage(device, hh.lb)), points: none, marks: none, header: none }
      await steps('zoom Q', callOf('Q', 'similarity', 1, false, 3, Math.ceil(480 * 270 / 1024)), 'Q', 'similarity', q, qB, jobsB, jobs, 3, 1 << 20)
      await steps('zoom H', callOf('H', 'similarity', 7, false, 3, Math.ceil(Math.ceil(960 * 540 / 7) / 1024)), 'H', 'similarity', hh, hB, jobsB, jobs, 3, 1 << 20)
    }
    // the refinements: a chosen list in raster order, each job its own bit; load, ten steps, store
    for (const model of ['translation', 'similarity'] as const) {
      const { w, h } = LEVELS.H
      const maps = levelPair(next, w, h)
      const mask = new Uint32Array(w * h)
      for (let i = 0; i < mask.length; i++) if (next() % 9 === 0) mask[i] = 1 << (next() % 12)
      const length = 30000
      const picked = new Set<number>()
      while (picked.size < length) picked.add(next() % (w * h))
      const points = Uint32Array.from([...picked].sort((a, b) => a - b))
      const K = 12
      const cands = Float32Array.from(Array.from({ length: K }, (_, k) => jobNear(next, model === 'similarity', 0).slice(0, 6).concat([f32(0.25 * k), f32(-0.5 * k)])).flat())
      const which = Uint32Array.from({ length: K }, (_, k) => ((K - 1 - k) | (k << 16)) >>> 0)
      const bufs = { la: keep(storage(device, maps.la)), lb: keep(storage(device, maps.lb)), points: keep(storage(device, points)), marks: keep(storage(device, 4 * length)),
        header: keep(storage(device, Uint32Array.of(length, 1, length, 0))) }
      const maskB = keep(storage(device, mask)), candsB = keep(storage(device, cands)), whichB = keep(storage(device, which)), jobsB = keep(storage(device, 8 * 4 * K))
      const blocks = Math.ceil(length / 1024)
      const c = callOf('H', model, 0, true, K, blocks)
      const lu = keep(uniform(device, callData('H', 'translation', 0, true, K, 0)))
      run(device, [[loadP, [lu, undefined, undefined, undefined, bufs.points, maskB, jobsB, undefined, bufs.header, undefined, bufs.marks, undefined, undefined, undefined, candsB, whichB], Math.ceil(Math.max(K, length) / 64)]])
      const loaded = M.alignLoad(w, h, points, length, mask, cands, which)
      compare(out, `refine ${model} load marks`, await readAll(device, bufs.marks, 4 * length), loaded.marks)
      compare(out, `refine ${model} load jobs`, await readAll(device, jobsB, 8 * 4 * K), loaded.jobs)
      const jobs = loaded.jobs
      await steps(`refine ${model}`, c, 'H', model, { ...maps, points, marks: loaded.marks, length }, bufs, jobsB, jobs, K, 8)
      run(device, [[storeP, [lu, undefined, undefined, undefined, undefined, undefined, jobsB, undefined, undefined, undefined, undefined, undefined, undefined, undefined, candsB, whichB], 1]])
      M.alignStore(jobs, cands, which)
      compare(out, `refine ${model} store`, await readAll(device, candsB, cands.byteLength), cands)
    }
    // Exercise the ten updates in one compute pass like a live fit. A readback
    // between updates can hide the intermittent loss of the brightness scale.
    for (const model of ['translation', 'similarity'] as const) {
      const blocks = 73
      const c = callOf('H', model, 7, false, 1, blocks)
      const u = keep(uniform(device, callData('H', model, 7, false, 1, blocks)))
      const jobs = new Float32Array([1, 0, 0, 0, 1, 0, 0.25, 0])
      const jobsB = keep(storage(device, jobs))
      const list: Dispatch[] = []
      const size = model === 'similarity' ? 5 : 3
      for (let it = 0; it < 10; it++) {
        const partial = new Float32Array(blocks * 20)
        for (let b = 0; b < blocks; b++) {
          let k = b * 20
          for (let a = 0; a < size; a++) {
            partial[k] = a === size - 1 ? 960 : 1 + a
            k += size - a
          }
          partial[b * 20 + 15 + size - 1] = (it - 3) / 128
        }
        const itB = keep(uniform(device, iterData(1, it, 0)))
        list.push([solveP, [u, itB, undefined, undefined, undefined, undefined, jobsB, keep(storage(device, partial))], 1])
        M.alignSolve(c, jobs, 1, it, partial)
      }
      run(device, list)
      compare(out, `brightness ${model}`, await readAll(device, jobsB, jobs.byteLength), jobs)
    }
    // the solve alone: 512 jobs of made-up sums a model, 3 blocks; then 512 whose diagonals are 2^20 or more apart (K2)
    for (const wide of [false, true]) {
      for (const model of ['translation', 'similarity'] as const) {
        const count = 512, blocks = 3
        const c = callOf('H', model, 0, true, count, blocks)
        const partial = solveInputs(next, c.model, count, blocks, wide)
        const jobs = Float32Array.from(Array.from({ length: count }, (_, j) => jobNear(next, model === 'similarity', j % 12)).flat())
        const u = keep(uniform(device, callData('H', model, 0, true, count, blocks)))
        const jobsB = keep(storage(device, jobs)), partialB = keep(storage(device, partial))
        for (const it of [0, 5]) {
          const itB = keep(uniform(device, iterData(1, it, 0)))
          // Identical inputs can give one bad update in tens of thousands on Metal.
          // Keep each pass small and check every result before reusing its buffer.
          const repeats = wide && it === 0 && g.info.vendor === 'apple' ? 512 : 1
          const expected = jobs.slice()
          M.alignSolve(c, expected, count, it, partial)
          for (let repeat = 0; repeat < repeats; repeat++) {
            if (repeat) device.queue.writeBuffer(jobsB, 0, jobs)
            run(device, [[solveP, [u, itB, undefined, undefined, undefined, undefined, jobsB, partialB], count]])
            compare(out, `solve ${wide ? 'wide ' : ''}${model} ${it}`, await readAll(device, jobsB, jobs.byteLength), expected)
          }
          jobs.set(expected)
        }
      }
    }
    return result(g, 'align', out)
  } finally {
    for (const b of made) b.destroy()
  }
}

/** normal.wgsl alone (addTranslation, addSimilarity, writeNormal) in a kernel of its own: 512 blocks of 1,024 drawn
 * samples (x, y, u, v, w, r) a model, every eleventh weight 0, the sums of each block against the model */
const normalWords = async (g: Gpu, mode: Fused, plant?: Plant) => {
  const { device } = g
  const code = [lib(mode, plant), text('normal.wgsl', plant), `
struct NormalWords { blocks: u32, p0: u32, p1: u32, p2: u32, zero: f32, q0: f32, q1: f32, q2: f32 }
@group(0) @binding(0) var<uniform> nw: NormalWords;
@group(0) @binding(1) var<storage, read> samples: array<f32>;
@group(0) @binding(2) var<storage, read_write> partial: array<f32>;
@compute @workgroup_size(128)
fn normalWords(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
  let z = nw.zero;
  var sums: NormalSums;
  for (var k = 0u; k < PER; k++) {
    let i = ((group.x * LANES + lane) * PER + k) * 6u;
    if (samples[i + 4u] == 0.0) { continue; }
    if (group.y == 1u) {
      addSimilarity(&sums, samples[i], samples[i + 1u], samples[i + 2u], samples[i + 3u], samples[i + 4u], samples[i + 5u], z);
    } else {
      addTranslation(&sums, samples[i], samples[i + 1u], samples[i + 4u], samples[i + 5u], z);
    }
  }
  writeNormal(sums, lane, (group.y * nw.blocks + group.x) * 20u, z);
}`].join('\n')
  const pipe = await pipeline(device, 'kernel words normal', code, {}, 'normalWords')
  const next = generator(20261228)
  const blocks = 512
  const samples = new Float32Array(blocks * 1024 * 6)
  for (let i = 0; i < blocks * 1024; i++) {
    samples.set([drawn(next, -9, -3), drawn(next, -9, -3), drawn(next, -2, 0), drawn(next, -2, 0), i % 11 === 0 ? 0 : Math.abs(drawn(next, -3, -1)), drawn(next, -8, -2)], 6 * i)
  }
  const u = uniform(device, new Uint32Array([blocks, 0, 0, 0, 0, 0, 0, 0])), sb = storage(device, samples), pb = storage(device, 2 * blocks * 20 * 4)
  try {
    run(device, [[pipe, [u, sb, pb], blocks, 2]])
    const want = new Float32Array(2 * blocks * 20)
    for (let model = 0; model < 2; model++) {
      for (let b = 0; b < blocks; b++) {
        const lanes = Array.from({ length: 128 }, () => new Float32Array(20))
        for (let lane = 0; lane < 128; lane++) {
          for (let k = 0; k < 8; k++) {
            const i = ((b * 128 + lane) * 8 + k) * 6
            const [x, y, uu, v, w, r] = samples.subarray(i, i + 6) as unknown as number[]
            if (w === 0) continue
            if (model === 1) M.addSimilarity(lanes[lane]!, x!, y!, uu!, v!, w!, r!)
            else M.addTranslation(lanes[lane]!, x!, y!, w!, r!)
          }
        }
        want.set(M.writeNormal(lanes), (model * blocks + b) * 20)
      }
    }
    const out = tally()
    compare(out, 'normal sums', await readAll(device, pb, want.byteLength), want)
    return result(g, 'normal', out)
  } finally {
    for (const x of [u, sb, pb]) x.destroy()
  }
}

// ---------------------------------------------------------------------------------------------------------------
// (pin1, step 5) pairs.wgsl, identity.wgsl and interval.wgsl

/** pairs.wgsl's Pair and its numbers as src/seeds/index.ts pairUniform writes them (the zero at byte 40: +0): the
 * library's own (src/seeds/host.ts pairBytes, pairNumbers), the one copy the uniform and the model's inputs take */
const pairData = pairBytes
/** identity.wgsl's Params as src/seeds/index.ts bounds writes them (the zero at byte 16: +0) */
const boundData = (tau: number, q: number) => {
  const d = new DataView(new ArrayBuffer(32))
  ;[f32(tau), f32(tau), f32(tau * tau), f32(1 / tau), 0].forEach((v, i) => d.setFloat32(4 * i, v, true))
  d.setUint32(20, q, true)
  return new Uint8Array(d.buffer)
}
/** pairs.wgsl's Cands as src/seeds/index.ts candsData and writeAlive write them */
const candsBytes = (cands: M.PairCand[], kept: number[], alive: number[]) => {
  const data = new ArrayBuffer(13 * 32 + 64 + 64)
  const f = new Float32Array(data), u = new Uint32Array(data)
  cands.forEach((c, k) => f.set([...c.six, c.model, 0], 8 * k))
  kept.forEach((v, i) => { u[104 + i] = v })
  alive.forEach((v, i) => { u[120 + i] = v })
  return new Uint8Array(data)
}

/** a made-up pair of W x H frames of half precision luma (two a word): a texture of waves and blocks with drawn noise;
 * B is A moved by (dx, dy) pixels ((3.25, -1.5): one translation explains most points and the others do not) */
export const framePair = (next: () => number, dx = 3.25, dy = -1.5) => {
  const blocks = Float32Array.from({ length: 240 * 135 }, () => (next() % 1000) / 1000 - 0.5)
  const tex = (x: number, y: number) => 0.45 + 0.15 * Math.sin(0.13 * x + 0.09 * y) + 0.1 * Math.cos(0.31 * y - 0.23 * x) +
    0.15 * blocks[Math.min(134, Math.max(0, Math.floor(y / 8))) * 240 + Math.min(239, Math.max(0, Math.floor(x / 8)))]!
  const noise = () => 0.003 * ((next() % 2001) / 1000 - 1)
  const half = (v: number) => f16bits(Math.min(1, Math.max(0, v)))
  const fa = new Uint32Array(W * H / 2), fb = new Uint32Array(W * H / 2)
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x += 2) {
      fa[(y * W + x) >>> 1] = (half(tex(x, y) + noise()) | (half(tex(x + 1, y) + noise()) << 16)) >>> 0
      fb[(y * W + x) >>> 1] = (half(tex(x - dx, y - dy) + noise()) | (half(tex(x + 1 - dx, y - dy) + noise()) << 16)) >>> 0
    }
  }
  // a dark corner of zeros and subnormal halves, and a flat block
  for (let y = 0; y < 40; y++) for (let x = 0; x < 80; x += 2) { fa[(y * W + x) >>> 1] = (next() % 0x400) | ((next() % 2) << 16); fb[(y * W + x) >>> 1] = (next() % 0x400) | ((next() % 3) << 16) }
  for (let y = 500; y < 560; y++) for (let x = 1000; x < 1100; x += 2) { fa[(y * W + x) >>> 1] = 0x38003800; fb[(y * W + x) >>> 1] = 0x38003800 }
  return { fa, fb }
}
/** the candidates: the identity, the translation that explains B, one a little off, and two similarities near the
 * identity whose six numbers have full significands (one moves places out by the left and top edges) */
const pairCands = (next: () => number): M.PairCand[] => {
  const small = (scale: number) => f32(scale * (P.ofBits(0x3f800000 | (next() & 0x7fffff)) - 1.5))
  return [
    { six: [1, 0, 0, 0, 1, 0], model: 0 },
    { six: [1, 0, f32(3.25 / 960), 0, 1, f32(-1.5 / 960)], model: 1 },
    { six: [1, 0, f32((3.25 + small(0.6)) / 960), 0, 1, f32((-1.5 + small(0.6)) / 960)], model: 1 },
    { six: [f32(1 + small(0.004)), small(0.002), f32(3.1 / 960 + small(0.0004)), small(0.002), f32(1 + small(0.004)), f32(-1.6 / 960 + small(0.0004))], model: 2 },
    { six: [f32(0.998 + small(0.002)), small(0.003), f32(-0.004 + small(0.001)), small(0.003), f32(1.001 + small(0.002)), f32(-0.003 + small(0.001))], model: 2 },
  ]
}

/** the model's words of the pairs' kernels, made once (the same on both adapters) */
let pairsModel: ReturnType<typeof makePairsModel> | undefined
const makePairsModel = () => {
  const next = generator(20261229)
  const { fa, fb } = framePair(next)
  const cands = pairCands(next)
  const fullB = Float32Array.from({ length: W * H }, (_, i) => (i % 97 === 0 ? P.ofBits((0x33000000 + (next() % 0x5800000)) >>> 0) : P.ofBits((0x3e000000 | (next() & 0xffffff)) >>> 0)))
  const fullWords = new Uint32Array(W * H / 2)
  for (let i = 0; i < W * H; i += 2) fullWords[i >>> 1] = (f16bits(fullB[i]!) | (f16bits(fullB[i + 1]!) << 16)) >>> 0
  const tau = 3 / 255
  const xs = new Float32Array([...positions(W), ...positions(H)])
  const ranges = M.prepare(fb, W, H, false), around = M.prepare(fb, W, H, true), aroundFull = M.prepare(fullWords, W, H, true)
  const inputs = (table: Uint32Array): M.PairInputs => ({ fa, xs, around: table, w: W, h: H, cands, ...pairNumbers(tau) })
  const alive = [0, 1, 2, 3, 4], kept = [0, 1, 4]
  const bandsOf: [number, number][] = [[0, 68], [68, 135]]
  const energy = new Float32Array(alive.length * 32400), table = new Uint32Array(1 << alive.length)
  for (const [r0, r1] of bandsOf) M.energies(inputs(ranges), alive, r0, r1, energy, table)
  const counts = new Uint32Array(16), mask = new Uint32Array(POINTS), cells = new Uint32Array(kept.length * 32400)
  let winners = 0
  for (const [r0, r1] of bandsOf) winners += M.decisive(inputs(around), alive, kept, r0, r1, energy, counts, mask, cells)
  const gainCounts = new Uint32Array(16), rb = new Uint32Array(POINTS)
  for (const [r0, r1] of bandsOf) {
    M.gains(inputs(ranges), r0, r1, gainCounts)
    M.rbest(inputs(ranges), r0, r1, rb)
  }
  const ok = M.okKeys(rb, f32(3 * tau))
  return { fa, fb, fullB, cands, tau, xs, alive, kept, bandsOf, ranges, around, aroundFull, energy, table, counts, winners, mask, cells, gainCounts, rb, ok, ranks: M.ranks(ok.count),
    edge: decisiveEdge(inputs, bandsOf) }
}

/** (pin1, step 5 repair, review K1) decisive on made-up inputs where every cell's sum of squares lies on told: two kept
 * candidates, the identity (read at x + 1, y + 1 through made-up positions) and the translation by 0 (read at x, y),
 * at whole places, so each reading is one corner of the means table; A's luma and B's ranges 0 (r = 0, no point
 * decides alone); the energies given, 1 and 3, so the identity wins every cell. The identity's means are drawn
 * differences d (the translation's are 0), the 16th of each cell chosen so that the cell's sum of the d^2 in point
 * order is told itself (no point kept: 0) or the f32 above it (16 points kept), alternately, and of a few draws the one
 * where the sum in reverse order and the sum with fused squares also cross told. So a reordered or a fused sum moves the
 * mask, the cells' counts and the counts. */
const decisiveEdge = (base: (table: Uint32Array) => M.PairInputs, bandsOf: [number, number][]) => {
  const next = generator(20261233)
  const around = new Uint32Array(2 * W * H)
  // told as the pair's own inputs hold it: pairNumbers, the one copy the uniform pairData writes takes too
  const own = base(around), told = own.told
  const forward = (d: number[]) => d.reduce((s, x) => P.padd(s, P.pmul(x, x)), 0)
  const reverse = (d: number[]) => d.reduceRight((s, x) => P.padd(s, P.pmul(x, x)), 0)
  const fused = (d: number[]) => d.reduce((s, x) => P.fmaExact(x, x, s), 0)
  const fa = new Uint32Array(W * H / 2)
  const xs = new Float32Array([...Array.from({ length: W }, (_, x) => Math.min(x + 1, W - 1)), ...Array.from({ length: H }, (_, y) => Math.min(y + 1, H - 1))])
  const cands: M.PairCand[] = [{ six: [1, 0, 0, 0, 1, 0], model: 0 }, { six: [1, 0, 0, 0, 1, 0], model: 1 }]
  let hit = 0, reversed = 0, fusedOff = 0
  for (let cell = 0; cell < 32400; cell++) {
    const want = P.ofBits(P.bitsOf(told) + (cell % 2))
    let pick: { d: number[], score: number } | undefined
    for (let tries = 0; tries < 8 && pick?.score !== 3; tries++) {
      const d = Array.from({ length: 15 }, () => f32(Math.sqrt(told / 16) * (0.4 + 0.6 * (next() % 4096) / 4096) * (next() % 2 ? 1 : -1)))
      const s15 = forward(d), guess = f32(Math.sqrt(Math.max(told - s15, 0)))
      for (let k = -40; k <= 40 && pick?.score !== 3; k++) {
        const x = P.ofBits(P.bitsOf(guess) + k)
        if (P.padd(s15, P.pmul(x, x)) !== want) continue
        const all = [...d, x], kept = want > told
        const score = (reverse(all) > told !== kept ? 1 : 0) + (fused(all) > told !== kept ? 2 : 0)
        if (!pick || score > pick.score) pick = { d: all, score }
      }
    }
    if (!pick) continue
    hit++
    if (pick.score & 1) reversed++
    if (pick.score & 2) fusedOff++
    const cy = Math.floor(cell / 240), cx = cell % 240
    pick.d.forEach((d, pt) => {
      const i = 4 * cy + Math.floor(pt / 4), j = 4 * cx + pt % 4
      around[W * H + (2 * i + 1) * W + 2 * j + 1] = P.bitsOf(d)
    })
  }
  const energy = new Float32Array(2 * 32400).fill(1, 0, 32400).fill(3, 32400)
  const alive = [0, 1], kept = [0, 1]
  const inputs: M.PairInputs = { ...own, fa, xs, cands }
  const counts = new Uint32Array(16), mask = new Uint32Array(POINTS), cells = new Uint32Array(2 * 32400)
  let winners = 0
  for (const [r0, r1] of bandsOf) winners += M.decisive(inputs, alive, kept, r0, r1, energy, counts, mask, cells)
  return { fa, xs, cands, around, energy, alive, kept, counts, mask, cells, winners, hit, reversed, fused: fusedOff }
}

/** pairs.wgsl as src/seeds/index.ts compiles it (no constants: FULL_LUMA off) and dispatches it, on a made-up pair of
 * frames and five candidates (the identity, two translations, two similarities), tau 3/255: prepRange and prepAround (and
 * prepAround with FULL_LUMA on drawn f32 frames, halfP's two arms), energies and decisive (alive 0 to 4, kept 0, 1 and 4,
 * cells on) in the library's two bands of cell rows, decisive again on made-up means whose cells' sums of squares lie
 * on told (decisiveEdge: a reordered or fused sum there), gains and rbest in the same bands, okKeys and ranks. Every word
 * written against harness/kernel-model.ts. What catches what: the drawn frames and places give every bilinear weight,
 * corner and product full significands (a split or fused fma, a regrouped sum moves words), r > 0 at most points (a
 * plain quotient in the energies), the 3 x 3 sums of halves (a regrouped mean or a plain quotient by 4, 6 or 9) */
const pairsWords = async (g: Gpu, mode: Fused, plant?: Plant) => {
  const { device } = g
  const m = (pairsModel ??= makePairsModel())
  const code = moduleOf('pairs.wgsl', mode, plant)
  const entry = (e: string, constants: Record<string, number> = {}) => pipeline(device, `kernel words pairs ${e} ${JSON.stringify(constants)}`, code, constants, e)
  const prepRangeP = await entry('prepRange'), prepAroundP = await entry('prepAround'), prepFullP = await entry('prepAround', { FULL_LUMA: 1 })
  const energiesP = await entry('energies'), decisiveP = await entry('decisive'), gainsP = await entry('gains'), rbestP = await entry('rbest')
  const okKeysP = await entry('okKeys'), ranksP = await entry('ranks')
  const made: GPUBuffer[] = []
  const keep = <T extends GPUBuffer>(b: T) => { made.push(b); return b }
  const out = tally()
  try {
    const faB = keep(storage(device, m.fa)), fbB = keep(storage(device, m.fb)), fullB = keep(storage(device, m.fullB)), xsB = keep(storage(device, m.xs))
    const u0 = keep(uniform(device, pairData(m.tau, 5, 0, false)))
    const ranges = keep(storage(device, 2 * W * H * 4)), around = keep(storage(device, 2 * W * H * 4)), aroundFull = keep(storage(device, 2 * W * H * 4))
    run(device, [
      [prepRangeP, [u0, undefined, fbB, undefined, undefined, ranges], W / 32, Math.ceil(H / 16)],
      [prepAroundP, [u0, undefined, fbB, undefined, undefined, around], W / 32, Math.ceil(H / 16)],
      [prepFullP, [u0, undefined, fullB, undefined, undefined, aroundFull], W / 32, Math.ceil(H / 16)],
    ])
    compare(out, 'prepRange', await readAll(device, ranges, W * H * 4), m.ranges)
    compare(out, 'prepAround', await readAll(device, around, 2 * W * H * 4), m.around)
    compare(out, 'prepAround full', await readAll(device, aroundFull, 2 * W * H * 4), m.aroundFull)
    // energies and decisive, in the two bands
    const candsB = keep(storage(device, candsBytes(m.cands, m.kept, m.alive)))
    const energy = keep(storage(device, 5 * 32400 * 4)), table = keep(storage(device, 4 << 5))
    const span = Math.floor(256 / 5)
    run(device, m.bandsOf.map((band): Dispatch => [energiesP, [keep(uniform(device, pairData(m.tau, 5, 0, false, band))), faB, undefined, xsB, candsB, ranges, energy, table],
      Math.ceil((band[1] - band[0]) * 240 / span)]))
    compare(out, 'energies', await readAll(device, energy, 5 * 32400 * 4), m.energy)
    compare(out, 'energies table', await readAll(device, table, 4 << 5), m.table)
    const sup = keep(storage(device, 64)), mask = keep(storage(device, POINTS * 4)), cells = keep(storage(device, 3 * 32400 * 4))
    run(device, m.bandsOf.map((band): Dispatch => [decisiveP, [keep(uniform(device, pairData(m.tau, 5, 3, true, band))), faB, undefined, xsB, candsB, around, energy, sup, mask, cells],
      60, band[1] - band[0]]))
    compare(out, 'decisive counts', await readAll(device, sup, 64), m.counts)
    compare(out, 'decisive mask', await readAll(device, mask, POINTS * 4), m.mask)
    compare(out, 'decisive cells', await readAll(device, cells, 3 * 32400 * 4), m.cells)
    // decisive on the made-up means whose cells' sums of squares lie on told (review K1)
    const e = m.edge
    const eFa = keep(storage(device, e.fa)), eXs = keep(storage(device, e.xs)), eCands = keep(storage(device, candsBytes(e.cands, e.kept, e.alive)))
    const eAround = keep(storage(device, e.around)), eEnergy = keep(storage(device, e.energy))
    const eSup = keep(storage(device, 64)), eMask = keep(storage(device, POINTS * 4)), eCells = keep(storage(device, 2 * 32400 * 4))
    run(device, m.bandsOf.map((band): Dispatch => [decisiveP, [keep(uniform(device, pairData(m.tau, 2, 2, true, band))), eFa, undefined, eXs, eCands, eAround, eEnergy, eSup, eMask, eCells],
      60, band[1] - band[0]]))
    compare(out, 'decisive edge counts', await readAll(device, eSup, 64), e.counts)
    compare(out, 'decisive edge mask', await readAll(device, eMask, POINTS * 4), e.mask)
    compare(out, 'decisive edge cells', await readAll(device, eCells, 2 * 32400 * 4), e.cells)
    // the noise's gains and rbest in the bands, then okKeys and ranks
    const gainsB = keep(storage(device, 64)), rb = keep(storage(device, POINTS * 4))
    run(device, m.bandsOf.flatMap((band): Dispatch[] => {
      const u = keep(uniform(device, pairData(m.tau, 5, 0, false, band)))
      return [[gainsP, [u, faB, undefined, xsB, candsB, ranges, undefined, gainsB], 60, Math.ceil(4 * (band[1] - band[0]) / 16)],
        [rbestP, [u, faB, undefined, xsB, candsB, ranges, undefined, undefined, rb], 15, Math.ceil((band[1] - band[0]) / 16)]]
    }))
    compare(out, 'gains', await readAll(device, gainsB, 64), m.gainCounts)
    compare(out, 'rbest', await readAll(device, rb, POINTS * 4), m.rb)
    const count = keep(storage(device, 16)), keys = keep(storage(device, POINTS * 4)), state = keep(storage(device, 512))
    run(device, [[okKeysP, [u0, undefined, undefined, undefined, undefined, undefined, undefined, count, rb, undefined, keys], 60, 34],
      [ranksP, [undefined, undefined, undefined, undefined, undefined, undefined, undefined, count, undefined, undefined, undefined, state], 1]])
    compare(out, 'okKeys', await readAll(device, keys, POINTS * 4), m.ok.keys)
    compare(out, 'okKeys count', await readAll(device, count, 4), Uint32Array.of(m.ok.count))
    const st = new Uint32Array(await readAll(device, state, 512))
    compare(out, 'ranks', Uint32Array.of(st[1]!, st[65]!).buffer, Uint32Array.from(m.ranks))
    return result(g, 'pairs', out, { decisive: Array.from(m.counts.subarray(0, 3)), winners: m.winners, gains: Array.from(m.gainCounts.subarray(0, 5)), ok: m.ok.count,
      edge: { hit: e.hit, reversed: e.reversed, fused: e.fused, winners: e.winners, decisive: Array.from(e.counts.subarray(0, 2)) },
      mix4: await mix4Against(g, mode, plant) })
  } finally {
    for (const b of made) b.destroy()
  }
}

/** mix4 (the old function, its true fma, kept for the other callers) against mix4P in one kernel, on 2^20 drawn places and
 * corners: on a card whose fma is a true fma they are the same bits */
const mix4Against = async (g: Gpu, mode: Fused, plant?: Plant) => {
  const { device } = g
  const code = lib(mode, plant) + `
struct AgainstParams { count: u32, p0: u32, p1: u32, p2: u32, zero: f32, q0: f32, q1: f32, q2: f32 }
@group(0) @binding(0) var<uniform> ap: AgainstParams;
@group(0) @binding(1) var<storage, read> againstIn: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> againstOut: array<u32>;
@compute @workgroup_size(64)
fn mix4Against(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= ap.count) { return; }
  let p = againstIn[2u * g.x];
  let v = againstIn[2u * g.x + 1u];
  againstOut[2u * g.x] = bitcast<u32>(mix4(bi(p.x, p.y), v.x, v.y, v.z, v.w, ap.zero));
  againstOut[2u * g.x + 1u] = bitcast<u32>(mix4P(biP(p.x, p.y, ap.zero), v.x, v.y, v.z, v.w, ap.zero));
}`
  const pipe = await pipeline(device, 'kernel words mix4Against', code, {}, 'mix4Against')
  const n = 1 << 20
  const next = generator(20261230)
  const data = new Float32Array(8 * n)
  for (let i = 0; i < n; i++) {
    const corner = () => (i % 2 ? P.ofBits((0x3e000000 | (next() & 0xffffff)) >>> 0) : (next() % 0x3c01) * 2 ** -14)
    data.set([f32((next() % 1919) + (next() & 0xffffff) / 2 ** 24), f32((next() % 1079) + (next() & 0xffffff) / 2 ** 24), 0, 0, corner(), corner(), corner(), corner()], 8 * i)
  }
  const u = uniform(device, new Uint32Array([n, 0, 0, 0, 0, 0, 0, 0])), inp = storage(device, data), res = storage(device, 8 * n)
  run(device, [[pipe, [u, inp, res], n / 64]])
  const got = new Uint32Array(await readAll(device, res, 8 * n))
  let apart = 0, off = 0
  for (let i = 0; i < n; i++) {
    if (got[2 * i] !== got[2 * i + 1]) apart++
    const b = P.biP(data[8 * i]!, data[8 * i + 1]!, W, H)
    if (got[2 * i + 1] !== P.bitsOf(P.mix4P(b, data[8 * i + 4]!, data[8 * i + 5]!, data[8 * i + 6]!, data[8 * i + 7]!))) off++
  }
  for (const x of [u, inp, res]) x.destroy()
  return { cases: n, apart, off }
}

/** identity.wgsl with interval.wgsl as src/seeds/index.ts and src/scout/index.ts compile them (arithmetic.wgsl,
 * interval.wgsl, identity.wgsl): reading (r0 at every point under the identity's positions and its count over tau) and
 * bound (the cells' energies and the points they count), with Params as the seeds' bounds write them, on two made-up
 * pairs (B moved by (3.25, -1.5), and by (0.375, -0.25), where many cells' energies lie near 2 tau^2). What catches what: the identity's positions
 * have low bits (every weight a full product), the ranges are drawn halves (a split fma moves r0), and r0 > 0 at most
 * points (a plain quotient or a fused 1 + q^2 moves a cell's energy, which the count sees only near 2 tau^2: the r0
 * words and the count are both compared) */
let identityModel: ReturnType<typeof makeIdentityModel> | undefined
const makeIdentityModel = () => {
  const m = (pairsModel ??= makePairsModel())
  const near = framePair(generator(20261231), 0.375, -0.25)
  const tau = 3 / 255
  const pairs = [[m.fa, m.fb], [near.fa, near.fb]].map(([a, b]) => {
    const r = M.identityReading(a!, b!, W, H, m.xs, f32(tau))
    return { a: a!, b: b!, r0: r.r0, over: r.over, bound: M.identityBound(r.r0, f32(tau), f32(tau * tau), f32(1 / tau)) }
  })
  return { pairs, edge: edgeCells(tau) }
}
/** a made-up r0 for the bound alone, every cell's energy on its threshold: two points r1 (drawn, under tau) and r2 (over
 * tau), the rest 0, with r2 the f32 near the root of r1's and r2's terms summing to tau^2 whose energy (the model's) is
 * 2 tau^2 itself (not counted: 1 point, r2's) or the f32 above it (counted: 16), alternately. A term one ulp off (a
 * plain quotient, a fused 1 + q^2) moves the energy an ulp and the cell's count by 15. */
const edgeCells = (tau: number) => {
  const next = generator(20261232)
  const t = f32(tau), tt = f32(tau * tau), inv = f32(1 / tau), limit = P.pmul(2, tt)
  const term = (r: number) => { const q = P.pmul(r, inv); return P.divCR(P.pmul(r, r), P.padd(1, P.pmul(q, q))) }
  const r0 = new Float32Array(POINTS)
  let hit = 0
  for (let cell = 0; cell < 32400; cell++) {
    const gy = Math.floor(cell / 240), gx = cell % 240
    const r1 = f32(t * (0.3 + 0.7 * (next() % 4096) / 4096))
    const e1 = term(r1), want = P.ofBits(P.bitsOf(limit) + (cell % 2))
    const E = tt - e1, guess = f32(Math.sqrt(E / (1 - E / (t * t))))
    let best = guess, gap = Infinity
    for (let d = -12; d <= 12; d++) {
      const r2 = P.ofBits(P.bitsOf(guess) + d)
      const energy = P.padd(P.padd(P.padd(0, e1), term(r2)), tt)
      const g = Math.abs(P.bitsOf(energy) - P.bitsOf(want))
      if (g < gap) { gap = g; best = r2 }
    }
    if (gap === 0) hit++
    r0[(4 * gy) * 960 + 4 * gx] = r1
    r0[(4 * gy) * 960 + 4 * gx + 1] = best
  }
  return { r0, hit, bound: M.identityBound(r0, t, tt, inv) }
}
const identityWords = async (g: Gpu, mode: Fused, plant?: Plant) => {
  const { device } = g
  const model = (identityModel ??= makeIdentityModel()), ms = model.pairs
  const code = [lib(mode, plant), text('interval.wgsl', plant), text('identity.wgsl', plant)].join('\n')
  const readingP = await pipeline(device, 'kernel words identity reading', code, {}, 'reading')
  const boundP = await pipeline(device, 'kernel words identity bound', code, {}, 'bound')
  const xs = storage(device, pairsModel!.xs), r0 = storage(device, POINTS * 4), fails = storage(device, 16), bs = storage(device, 16)
  const out = tally()
  try {
    for (const [q, m] of ms.entries()) {
      const a = storage(device, m.a), b = storage(device, m.b), p = uniform(device, boundData(3 / 255, q))
      run(device, [[readingP, [a, b, p, xs, r0, fails], 960 / 16, Math.ceil(540 / 16)], [boundP, [undefined, undefined, p, undefined, r0, bs], 240 / 16, Math.ceil(135 / 16)]])
      compare(out, `reading ${q}`, await readAll(device, r0, POINTS * 4), m.r0)
      for (const x of [a, b, p]) x.destroy()
    }
    // the bound alone on the made-up r0 whose cells' energies lie on the threshold (slot 2)
    const edge = storage(device, model.edge.r0), p2 = uniform(device, boundData(3 / 255, 2))
    run(device, [[boundP, [undefined, undefined, p2, undefined, edge, bs], 240 / 16, Math.ceil(135 / 16)]])
    edge.destroy(); p2.destroy()
    const counts = new Uint32Array(await readAll(device, fails, 8)), bounds = new Uint32Array(await readAll(device, bs, 12))
    compare(out, 'reading counts', counts.buffer, Uint32Array.from(ms.map((m) => m.over)))
    compare(out, 'bound counts', bounds.buffer, Uint32Array.from([...ms.map((m) => m.bound), model.edge.bound]))
    return result(g, 'identity', out, { over: ms.map((m) => m.over), bound: [...ms.map((m) => m.bound), model.edge.bound], edgeHit: model.edge.hit })
  } finally {
    for (const x of [xs, r0, fails, bs]) x.destroy()
  }
}

// ---------------------------------------------------------------------------------------------------------------
// (pin1, step 5c) the barrier's shapes (harness/kernel-model.ts barrierWords): each in an entry point of its own, written
// with the library's named functions as the kernels write them, the zero the uniform's field. THIS TEXT IS NOT IN THE
// LINT'S LIST (tests/wgsl/lint.test.ts reads src/wgsl/*.wgsl only), so it may hold the written pin of a pinned product
// that the lint refuses in a kernel file (shape pin-of-pinned).

const BARRIER_ENTRIES: Record<M.BarrierShape, string> = { 'first-two': 'barrierFirstTwo', loop16: 'barrierLoop', 'times-one': 'barrierTimesOne',
  'minus-zero': 'barrierMinusZero', 'normal-lane': 'barrierNormalLane', 'pin-of-pinned': 'barrierPinOfPinned' }
const BARRIER_WGSL = `
struct BarrierParams { count: u32, p0: u32, p1: u32, p2: u32, zero: f32, q0: f32, q1: f32, q2: f32 }
@group(0) @binding(0) var<uniform> bp: BarrierParams;
@group(0) @binding(1) var<storage, read> barrierIn: array<f32>;
@group(0) @binding(2) var<storage, read_write> barrierOut: array<u32>;
fn barrierAt(i: u32, k: u32) -> f32 { return barrierIn[16u * i + k]; }
fn barrierPut(i: u32, v: vec4f) {
  barrierOut[4u * i] = bitcast<u32>(v.x);
  barrierOut[4u * i + 1u] = bitcast<u32>(v.y);
  barrierOut[4u * i + 2u] = bitcast<u32>(v.z);
  barrierOut[4u * i + 3u] = bitcast<u32>(v.w);
}
// (a) a sum's two first steps from the literal 0.0
@compute @workgroup_size(64)
fn barrierFirstTwo(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= bp.count) { return; }
  let z = bp.zero;
  let d0 = barrierAt(g.x, 0u);
  let d1 = barrierAt(g.x, 1u);
  barrierPut(g.x, vec4f(padd(padd(0.0, pmul(d0, d0, z), z), pmul(d1, d1, z), z), 0.0, 0.0, 0.0));
}
// (b) the same as pairs.wgsl decisive's loop of 16 from 0.0
@compute @workgroup_size(64)
fn barrierLoop(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= bp.count) { return; }
  let z = bp.zero;
  var s = 0.0;
  for (var p = 0u; p < 16u; p++) {
    let d = barrierAt(g.x, p);
    s = padd(s, pmul(d, d, z), z);
  }
  barrierPut(g.x, vec4f(s, 0.0, 0.0, 0.0));
}
// (c) a product times the literal 1.0, then a sum
@compute @workgroup_size(64)
fn barrierTimesOne(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= bp.count) { return; }
  let z = bp.zero;
  let a = barrierAt(g.x, 0u);
  let b = barrierAt(g.x, 1u);
  let c = barrierAt(g.x, 2u);
  barrierPut(g.x, vec4f(padd(pmul(pmul(a, b, z), 1.0, z), c, z), 0.0, 0.0, 0.0));
}
// (d) a product plus the literal -0.0, then a sum
@compute @workgroup_size(64)
fn barrierMinusZero(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= bp.count) { return; }
  let z = bp.zero;
  let a = barrierAt(g.x, 0u);
  let b = barrierAt(g.x, 1u);
  let c = barrierAt(g.x, 2u);
  barrierPut(g.x, vec4f(padd(padd(pmul(a, b, z), -0.0, z), c, z), 0.0, 0.0, 0.0));
}
// (e) normal.wgsl addTranslation's first line, as written there
@compute @workgroup_size(64)
fn barrierNormalLane(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= bp.count) { return; }
  let z = bp.zero;
  let x = barrierAt(g.x, 0u);
  let y = barrierAt(g.x, 1u);
  let w = barrierAt(g.x, 2u);
  let s = vec4f(barrierAt(g.x, 3u), barrierAt(g.x, 4u), barrierAt(g.x, 5u), barrierAt(g.x, 6u));
  let a = pmul(x, w, z);
  let b = pmul(y, w, z);
  barrierPut(g.x, pin4(s + pin4(vec4f(a, a, a, b) * vec4f(x, y, 1.0, y), z), z));
}
// (f) a written pin of a pinned product, then a sum
@compute @workgroup_size(64)
fn barrierPinOfPinned(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= bp.count) { return; }
  let z = bp.zero;
  let a = barrierAt(g.x, 0u);
  let b = barrierAt(g.x, 1u);
  let c = barrierAt(g.x, 2u);
  barrierPut(g.x, vec4f(padd(pin(pmul(a, b, z), z), c, z), 0.0, 0.0, 0.0));
}`
/** the cases a shape, drawn once (the same on both adapters) */
export const BARRIER_CASES = 16384
let barrierModel: ReturnType<typeof M.barrierCases>[] | undefined

/** the barrier's shapes, each in an entry point of its own on BARRIER_CASES drawn cases where the fused form is another
 * f32 than the model's: every word against the model, and how many equal the fused form (`fused`: a count of this card,
 * written, not held; where it is the cases, this card's compiler cancelled the two barriers and fused) */
const barrierWords = async (g: Gpu, mode: Fused, plant?: Plant) => {
  const { device } = g
  const code = lib(mode, plant) + '\n' + BARRIER_WGSL
  const cases = (barrierModel ??= M.BARRIER_SHAPES.map((shape, k) => M.barrierCases(shape, BARRIER_CASES, 20261240 + k)))
  const out = tally()
  const shapes: Record<string, { cases: number, apart: number, fused: number, draws: number }> = {}
  const u = uniform(device, new Uint32Array([BARRIER_CASES, 0, 0, 0, 0, 0, 0, 0]))
  const res = storage(device, 4 * M.BARRIER_WORDS * BARRIER_CASES)
  try {
    for (const c of cases) {
      const pipe = await pipeline(device, `kernel words barrier ${c.shape}`, code, {}, BARRIER_ENTRIES[c.shape])
      const inp = storage(device, c.inputs)
      run(device, [[pipe, [u, inp, res], BARRIER_CASES / 64]])
      const got = await readAll(device, res, 4 * M.BARRIER_WORDS * BARRIER_CASES)
      inp.destroy()
      compare(out, c.shape, got, c.model)
      const words = new Uint32Array(got), fusedBits = new Uint32Array(c.fused.buffer), word = M.BARRIER_FUSED_WORD[c.shape]
      let fused = 0
      for (let i = 0; i < c.n; i++) if (words[i * M.BARRIER_WORDS + word] === fusedBits[i * M.BARRIER_WORDS + word]) fused++
      shapes[c.shape] = { cases: c.n, apart: out.stages[c.shape]!.apart, fused, draws: c.draws }
    }
    return result(g, 'barrier', out, { shapes })
  } finally {
    u.destroy()
    res.destroy()
  }
}

/** Run the actual point selection, two iterations of the sums and the double-float solve. Compare every
 * block, including those that have to overwrite earlier data with zero, then the state and next job. */
const measureWords = async (g: Gpu, mode: Fused, plant?: Plant) => {
  const { device } = g, out = tally()
  const code = [lib(mode, plant), ...['double.wgsl', 'normal.wgsl', 'measure.wgsl'].map((f) => text(f, plant))].join('\n')
  const make = (entry: string) => pipeline(device, `measure ${entry}`, code, {}, entry)
  const [unite, rowCounts, rowScan, scan, listRows, sums, step] = await Promise.all(
    (['unite', 'rowCounts', 'rowScan', 'scan', 'listRows', 'sums', 'step'] as const).map(make))
  const buffers: GPUBuffer[] = []
  const keep = (b: GPUBuffer) => { buffers.push(b); return b }
  const store = (data: ArrayBufferView | number) => keep(storage(device, data))
  const param = (data: ArrayBufferView) => keep(uniform(device, data))
  const next = generator(0x5d6d)
  const w = 113, h = 77, size = w * h
  const { la, lb } = levelPair(next, w, h)
  const matrices = [
    [1, 0, 1.37223, 0, 1, -0.61113, 0, 0, 1],
    [1.01135, -0.00217, 0.71246, 0.00217, 1.01135, -1.13273, 0.0000317, -0.0000293, 1.0000011],
  ]
  const weights = Float32Array.from({ length: 2 * size }, (_, i) =>
    i % size % 11 === 0 ? 0.05 : next() % 4 === 0 ? 0 : Math.abs(drawn(next, -5, -1)))
  const chosen = Uint32Array.from(Array.from({ length: size }, (_, i) => i)
    .filter((i) => Math.max(weights[i]!, weights[i + size]!) > f32(0.05)))
  const constants = measureConstants({ w, h })
  try {
    const a = store(la), b = store(lb), maps = store(weights), consts = store(constants)
    const points = store(size * 4), header = store(16), marks = store(size * 4), rows = store(34 * h * 4)
    const partial = store(new Float32Array(2 * 128 * 20).fill(41))
    const part = param(new Uint32Array(4))
    for (const model of ['translation', 'similarity'] as const) {
      const u = param(measureCall({ w, h }, model, 2, 1))
      let state: Float32Array = new Float32Array(40)
      let jobs: Float32Array = new Float32Array(40)
      matrices.forEach((m, j) => {
        jobs.set(new Float32Array(measureJob(m, 0.00123, 17.25, j * size, w, 1, 0, 0).buffer), j * 20)
        putMeasureState(state, 20 * j, m)
        state[20 * j + 18] = jobs[20 * j + 9]!
      })
      const jobsB = store(jobs), stateB = store(state)
      const segments = Math.ceil(h * 16 / 64)
      run(device, [
        [unite!, resources({ 0: u, 4: jobsB, 5: maps, 8: marks }), Math.ceil(w / 16), Math.ceil(h / 16)],
        [rowCounts!, resources({ 0: u, 8: marks, 9: rows }), segments],
        [rowScan!, resources({ 0: u, 9: rows }), Math.ceil(h / 64)],
        [scan!, resources({ 0: u, 7: header, 9: rows }), 1],
        [listRows!, resources({ 0: u, 3: points, 7: header, 8: marks, 9: rows }), segments],
      ])
      compare(out, model + ' header', await read(device, header, 12), new Uint32Array([chosen.length, 1, chosen.length]))
      compare(out, model + ' chosen', await read(device, points, chosen.byteLength), chosen)
      for (const inv of [40.5, 0]) {
        const name = model + (inv ? ' first' : ' second')
        const expected = L.measureSums(w, h, model === 'similarity', la, lb, chosen, jobs, weights)
        run(device, [[sums!, resources({ 0: u, 1: a, 2: b, 3: points, 4: jobsB, 5: maps, 6: partial, 7: header, 14: part }), 128, 2]])
        compare(out, name + ' sums', await read(device, partial, expected.byteLength), expected)
        const nextInv = param(new Float32Array([inv, 0, 0, 0]))
        run(device, [[step!, resources({ 0: u, 6: partial, 10: jobsB, 11: stateB, 12: consts, 13: nextInv }), 2]])
        ;({ state, jobs } = L.measureStep(model === 'similarity', expected, state, jobs, constants, inv))
        compare(out, name + ' state', await read(device, stateB, state.byteLength), state)
        compare(out, name + ' jobs', await read(device, jobsB, jobs.byteLength), jobs)
      }
    }
    // A tiny projective term times a short translation can have a normal high and low
    // part even though the products used to recover the low part are subnormal.
    const level = { w: W, h: H }
    const tiny = [[1.1e-7, 1.2e-23], [1e-6, 2e-23], [1.27e-6, -2e-23]] as const
    const small = new Float32Array(tiny.length * 128 * 20)
    const start = new Float32Array(tiny.length * 20)
    tiny.forEach(([dy, k], j) => {
      const at = j * 128 * 20
      small[at] = small[at + 3] = small[at + 5] = 1
      small[at + 16] = dy
      putMeasureState(start, 20 * j, [1, 0, 0, 0, 1, 0, k, 0, 1])
    })
    const constants2 = measureConstants(level)
    const u = param(measureCall(level, 'translation', tiny.length, 8))
    const jobs = new Float32Array(start.length), jobsB = store(jobs), stateB = store(start)
    run(device, [[step!, resources({ 0: u, 6: store(small), 10: jobsB, 11: stateB, 12: store(constants2),
      13: param(new Float32Array(4)) }), tiny.length]])
    const expected = L.measureStep(false, small, start, jobs, constants2, 0)
    compare(out, 'small projective update', await read(device, stateB, start.byteLength), expected.state)
    compare(out, 'small projective jobs', await read(device, jobsB, jobs.byteLength), expected.jobs)
    return result(g, 'measure', out)
  } finally {
    for (const buffer of buffers) buffer.destroy()
  }
}

const voteModule = (mode: Fused, plant?: Plant) => [lib(mode, plant), text('double.wgsl', plant), text('vote.wgsl', plant)].join('\n')

/** Keep the real frame width and dispatch a few rows of the independent workgroups. The reductions
 * still traverse the full grid. Unvisited parts are zero, as for groups with no weights. */
const voteWords = async (g: Gpu, mode: Fused, plant?: Plant) => {
  const { device } = g, out = tally(), next = generator(0x6a29)
  const code = voteModule(mode, plant)
  const pipe = (entry: string) => pipeline(device, entry, code, {}, entry)
  const buffers: GPUBuffer[] = []
  const keep = (b: GPUBuffer) => { buffers.push(b); return b }
  const store = (data: ArrayBufferView | number) => keep(storage(device, data))
  const tau = 0.011735
  const param = (p: Parameters<typeof voteBytes>[1]) => keep(uniform(device, voteBytes(tau, p)))
  const check = async (stage: string, b: GPUBuffer, expected: Float32Array | Uint32Array) =>
    compare(out, stage, await read(device, b, expected.byteLength), expected)
  const send = async (entry: string, bindings: Record<number, GPUBuffer>, x: number, y = 1) =>
    run(device, [[await pipe(entry), resources(bindings), x, y]])
  try {
    const { fa, fb } = framePair(next)
    const skew = [1.000235, 0.002718, 1.7531, -0.002718, 0.99987, -0.5119, 0.000021, -0.00007, 1.0000012]
    const matrices = [IDENTITY_MATRIX, [1.00132, 0, 2.31117, 0, 0.999721, 0.4192, 0, 0, 1], skew].map((m) => matrixWords(m))
    const mats = store(Float32Array.from(matrices.flatMap((v) => Array.from(v))))
    const axes = store(2 * 960 * 16)
    const cells = 240 * 135, rows = 3
    const weights = Float32Array.from({ length: cells }, (_, i) => i < 4 || i % 17 === 0 ? 0 : Math.abs(drawn(next, -9, -1)))
    const region = store(weights), counts = store(32), sums = store(32), parts = store(8100 * 7 * 4)
    const base = { 1: store(fa), 2: store(fb), 3: mats, 18: axes }
    const mask = { count: 3, axes: 3 }
    const u = param(mask)
    await send('prepareAxes', { 0: u, 3: mats, 18: axes }, 15, 2)
    const prepared = new Float32Array(960 * 2 * 4)
    for (let k = 0; k < 2; k++) for (let j = 0; j < 960; j++) {
      const p = L.project(matrices[k]!, 2 * j, 2 * Math.min(539, j))
      prepared.set([p.x, p.y, +p.insideX, +p.insideY], 4 * (960 * k + j))
    }
    await check('axes', axes, prepared)
    const expected = L.votes(fa, fb, matrices, weights, tau, rows)
    const grid = keep(uniform(device, identityGrid))
    for (const hold of [0, 1]) {
      const p = param({ ...mask, hold })
      await send('zero', { 0: param({ count: 1 }), 6: counts }, 1)
      await send('vote', { ...base, 0: p, 4: region, 5: parts, 6: counts, 19: grid }, 60, rows)
      await check('vote sums ' + hold, parts, expected.parts)
      await check('vote counts ' + hold, counts, expected.counts)
      await send('reduce', { 0: p, 5: parts, 7: sums }, 1, 7)
      await send('total', { 0: p, 4: region, 7: sums }, 1)
      await check('reduce and total ' + hold, sums, expected.sums)
      await send('zero', { 0: param({ count: 1 }), 6: counts }, 1)
      await send('owned', { ...base, 0: p, 6: counts }, 60, rows)
      await check('owned ' + hold, counts, expected.owned[hold]!)
    }
    const cellMatrix = matrices[2]!, cell = store(cellMatrix), dest = store(cells * 12)
    await send('places', { 0: param({ hold: 1 }), 3: cell, 8: dest }, Math.ceil(cells / 256))
    const places = new Float32Array(cells * 3)
    for (let i = 0; i < cells; i++) {
      const p = L.project(cellMatrix, i % 240, Math.floor(i / 240), 240, 135)
      places.set([p.x, p.y, +(p.insideX && p.insideY)], i * 3)
    }
    await check('places', dest, places)
    await send('carry', { 0: param({ p2: 1 }), 3: cell, 4: region, 8: dest }, 15, 9)
    await check('carry', dest, L.carry(cellMatrix, weights, 1))
    const packed = Uint32Array.from(weights, () => next() % 17)
    const other = Float32Array.from(packed, (v) => v / 16), raw = store(packed)
    const kept = weights.map((v, i) => Math.max(P.pmul(v, f32(0.9)), other[i]!))
    await send('fromCounts', { 0: u, 1: raw, 8: dest }, Math.ceil(cells / 256))
    await check('fromCounts', dest, other)
    await send('keepCounts', { 0: u, 1: raw, 4: region, 8: dest }, Math.ceil(cells / 256))
    await check('keepCounts', dest, kept)
    await send('keep', { 0: u, 4: region, 8: dest, 9: store(other) }, Math.ceil(cells / 256))
    await check('keep', dest, kept)
    const pairs = operands(4096), words = new Float32Array(4096 * 8)
    for (let i = 0; i < 4096; i++) {
      const a = pairs[i * 3]!, b = pairs[i * 3 + 1]!
      const s = P.twoSumP(a, b), p = P.dfMulF(P.df(a), b), q = P.dfDiv(P.df(a), P.df(b))
      words.set([s.hi, s.lo, p.hi, p.lo, q.hi, q.lo, P.fmaExact(a, b, -pairs[3 * i + 2]!), P.twoProdP(a, b).lo], 8 * i)
    }
    await send('arith', { 0: param({ count: 4096 }), 4: store(pairs), 8: dest }, 64)
    await check('arith', dest, words)
    return result(g, 'vote', out)
  } finally {
    for (const buffer of buffers) buffer.destroy()
  }
}

/** Compare track decisions on a strip of cells. Include packed mask rows across word boundaries,
 * partial coverage at the image edge and a one-point cost table that exposes individual quotients. */
const tracksWords = async (g: Gpu, mode: Fused, plant?: Plant) => {
  const { device } = g, out = tally(), next = generator(0x98647)
  const code = voteModule(mode, plant) + '\n' + text('tracks.wgsl', plant)
  const pipe = (entry: string) => pipeline(device, 'tracks ' + entry, code, {}, entry)
  const buffers: GPUBuffer[] = []
  const keep = (b: GPUBuffer) => { buffers.push(b); return b }
  const store = (data: ArrayBufferView | number) => keep(storage(device, data))
  const tau = 0.012713
  const param = (p: Parameters<typeof voteBytes>[1]) => keep(uniform(device, voteBytes(tau, p)))
  const check = async (stage: string, b: GPUBuffer, expected: Float32Array | Uint32Array) =>
    compare(out, stage, await read(device, b, expected.byteLength), expected)
  const send = async (entry: string, bindings: Record<number, GPUBuffer>, x: number, y = 1) =>
    run(device, [[await pipe(entry), resources(bindings), x, y]])
  try {
    const { fa, fb } = framePair(next)
    // Include low half-floats next to large ones so regrouping the 4 by 4 sum changes its last bits.
    for (let k = 0; k < 12 * W; k += 5) fa[k] = (next() & 0x3ff) | 0x3b930000
    const a = store(fa), b = store(fb), u = param({})
    const dest = store(W * 32 * 4)
    for (const scale of [1, 2, 4]) {
      await send(scale === 4 ? 'quarter' : 'level', { 0: param({ hold: +(scale === 1) }), 1: a, 8: dest }, W / scale / 16, 2)
      await check('level ' + scale, dest, L.pooled(fa, scale, 32))
    }
    const qa = L.pooled(fa, 4, 270), qb = L.pooled(fb, 4, 270)
    const a4 = store(qa), b4 = store(qb)
    const reach = 8, side = 2 * reach + 1, inv = f32(1 / (2 * tau))
    for (const count of [1, 1591]) {
      const pts = new Int32Array(4 * count)
      for (let i = 0; i < count; i++) {
        const x = next() % 480, y = next() % 270
        pts.set([x, y, x + 2, y - 3], i * 4)
      }
      const win = keep(uniform(device, new Int32Array([reach, count, 0, 0])))
      await send('cost', { 0: param({ p2: inv }), 11: a4, 12: b4, 13: store(pts), 14: dest, 15: win }, side, side)
      await check('cost ' + count, dest, L.costs(qa, qb, pts, reach, inv))
    }
    const weights = Float32Array.from({ length: 32400 }, (_, i) => i % 17 ? Math.abs(drawn(next, -4, -1)) : 0)
    const region = store(weights), other = weights.slice().reverse()
    await send('times', { 0: u, 4: region, 8: dest, 9: store(other) }, Math.ceil(weights.length / 256))
    await check('times', dest, weights.map((v, i) => P.pmul(v, other[i]!)))
    const mat = (d: number) => matrixWords([1, 0, 3.25 + d, 0, 1, -1.5 + d, 0, 0, 1])
    const axes = store(3 * 960 * 16)
    const prepare = async (matrices: Float32Array[]) => {
      const mats = store(Float32Array.from(matrices.flatMap((v) => Array.from(v))))
      const bits = (1 << matrices.length) - 1
      await send('prepareAxes', { 0: param({ axes: bits }), 3: mats, 18: axes }, 15, matrices.length)
      return { 1: a, 2: b, 3: mats, 18: axes }
    }
    const diagonal = [-0.25, 0, 0.25].map(mat)
    const strict = await prepare(diagonal)
    await send('strict', { ...strict, 0: param({ keep: 0.1, axes: 7 }), 4: region, 5: dest }, 60, 4)
    await check('strict', dest, L.strict(fa, fb, diagonal, weights, tau, 4))
    const pair = [matrixWords(IDENTITY_MATRIX), mat(0)]
    const base = await prepare(pair)
    const free = L.free(fa, fb, pair, tau, 16)
    await send('free', { ...base, 0: param({ axes: 3 }), 10: dest }, 60, 1)
    await check('free', dest, free.mask)
    const packed = store(POINTS / 8)
    await send('packFree', { 4: region, 10: dest, 16: packed }, 4)
    const bits = new Uint32Array(free.mask.length / 32), shares = new Float32Array(960)
    const maps = new Float32Array(4 * POINTS)
    const cuts = new Int32Array([0, 4659, 10045, 0])
    for (let i = 0; i < free.mask.length; i++) {
      const cell = Math.floor(i / (4 * 960)) * 240 + Math.floor((i % 960) / 4)
      if (!free.mask[i] || weights[cell]! <= 0.5) continue
      bits[i >> 5] = bits[i >> 5]! | (1 << (i & 31))
      shares[cell] = shares[cell]! + 1 / 16
      const third = i < cuts[1]! ? 1 : i < cuts[2]! ? 2 : 3
      maps[i] = maps[third * POINTS + i] = 1
    }
    await check('packed free', packed, bits)
    const split = store(maps.byteLength), fractions = store(32400 * 4)
    await send('splitFree', { 0: u, 8: fractions, 15: keep(uniform(device, cuts)), 16: packed, 17: split }, 8)
    await check('free weights', fractions, shares)
    for (let i = 0; i < 4; i++) {
      const want = maps.subarray(i * POINTS, i * POINTS + free.mask.length)
      compare(out, 'free map ' + i, await read(device, split, want.byteLength, i * POINTS * 4), want)
    }
    // The second free pass gets the same frame pair with just the shifted transform.
    await send('free', { ...base, 0: param({ hold: 1, count: 1, mats: 1 }), 10: dest }, 60, 1)
    await check('free remaining', dest, free.remaining)
    // Repeat with identical inputs to make the stationary track win some cells.
    for (const [name, frame] of [['moving', fb], ['stationary', fa]] as const) {
      const cells = 1024
      await send('held', { ...base, 0: param({ axes: 3, p2: 1 / tau, p3: tau * tau }), 2: name === 'stationary' ? a : b, 8: dest }, cells / 64)
      await check('held ' + name, dest, L.held(fa, frame, pair, tau, cells))
    }
    return result(g, 'tracks', out)
  } finally {
    for (const buffer of buffers) buffer.destroy()
  }
}

const WORDS = {
  fft: fftWords, peaks: peaksWords, maps: mapsWords, luma: lumaWords, align: alignWords, normal: normalWords,
  pairs: pairsWords, identity: identityWords, barrier: barrierWords, measure: measureWords, vote: voteWords, tracks: tracksWords,
}
export type Kernel = keyof typeof WORDS

/** a pinned kernel's words on `power`'s card against the model (a planted fault in one source, a test's question), its
 * module joined in `mode` of arithmetic.wgsl's switch (the session's by default): the model is the same in both */
export const kernelWords = async (power: Power, kernel: Kernel, plant?: Plant, mode: Fused = fusedMode()) => {
  const g = await gpu(power)
  return { mode, ...await scoped(g.device, `kernel words ${kernel} ${mode}`, () => WORDS[kernel](g, mode, plant)) }
}

// ---------------------------------------------------------------------------------------------------------------
// the cost

/** The seeds' transform, peaks and maps kinds of one frame and one pair (src/seeds/transform.ts frame and pair, at the
 * library's sizes: the 24 windows by shape and the quarter, the 41 scales), each kind in a compute pass of its own with
 * timestamps, its dispatches REPS times over (Chrome quantizes a timestamp to about 0.1 ms, longer than one merge),
 * `runs` times; `texts` the kernel files' texts (the library's by default), arithmetic.wgsl the library's. (pin1, step
 * 5b repair, review K4) `apart` (the default): each kind's submit is awaited before the next kind's, so that no kind's
 * stamps hold another's work (on this Mac's GPU, kinds submitted back to back overlap: NOTES.md); `reverse`: the kinds
 * in the other order. Returns the
 * GPU's ms of each kind once (a pass / REPS) in each run. Inputs are drawn values; the cost does not depend on them but
 * where a root's walk or a peak's neighbourhood does. */
export const REPS = 8
export const kernelCost = async (power: Power, runs: number, texts: Record<string, string> = {}, mode: Fused = fusedMode(), apart = true, reverse = false) => {
  const g = await gpu(power)
  const { device } = g
  if (!g.timestamps) return { power, info: g.info, timestamps: false, apart, reverse, kinds: {} as Record<string, number[]> }
  return scoped(device, 'kernel cost', async () => {
    const fftCode = moduleOf('fft.wgsl', mode, undefined, texts), mapsCode = moduleOf('maps.wgsl', mode, undefined, texts), peaksCode = moduleOf('peaks.wgsl', mode, undefined, texts)
    const salt = `cost ${Object.keys(texts).length ? 'given' : 'library'} ${mode}`
    const fft = (entry: string, n: number) => pipeline(device, `${salt} ${entry} ${n}`, fftCode, { N: n }, entry)
    const maps = (entry: string) => pipeline(device, `${salt} ${entry}`, mapsCode, {}, entry)
    const peak = (entry: string) => pipeline(device, `${salt} ${entry}`, peaksCode, {}, entry)
    const next = generator(20261226)
    const made: GPUBuffer[] = []
    const keep = <T extends GPUBuffer>(b: T) => { made.push(b); return b }
    const frame = keep(storage(device, new Uint32Array(W * H / 2).map(() => (next() % 0x3c01) | ((next() % 0x3c01) << 16))))
    const half = keep(storage(device, 960 * 540 * 4)), quarter = keep(storage(device, 480 * 270 * 4))
    const highH = keep(storage(device, Float32Array.from({ length: 960 * 540 }, () => drawn(next, -12, -2))))
    const highQ = keep(storage(device, Float32Array.from({ length: 480 * 270 }, () => drawn(next, -12, -2))))
    const sizes = { full: keep(uniform(device, sizeData(W, H))), half: keep(uniform(device, sizeData(960, 540))), quarter: keep(uniform(device, sizeData(480, 270))), zoom: keep(uniform(device, sizeData(480, 270, SCALES.length))) }
    const places = keep(storage(device, zoomPlaces())), moved = keep(storage(device, SCALES.length * 129600 * 4))
    const tables = new Map<number, { perm: GPUBuffer, tw: GPUBuffer, hann: GPUBuffer }>()
    const tab = (n: number) => {
      if (!tables.has(n)) tables.set(n, { perm: keep(storage(device, permutation(n))), tw: keep(storage(device, twiddles(n))), hann: keep(storage(device, hann(n))) })
      return tables.get(n)!
    }
    const kinds: Record<string, Dispatch[]> = { halveFrame: [], halveMap: [], highpass: [], zoomed: [], windowMeans: [], rowsForward: [], cols: [], crossCols: [], rowsInverse: [], tiles: [], merge: [],
      'zoom Q': [], 'zoom H': [], refine: [], prepRange: [], prepAround: [], energies: [], decisive: [], gains: [], rbest: [], reading: [], bound: [] }
    // halveFrame reads the uniform at binding 3 only since step 3: an older text's layout has no binding there
    const halveBody = /fn halveFrame[\s\S]*?\n}\n/.exec(mapsCode)?.[0] ?? ''
    kinds.halveFrame!.push([await maps('halveFrame'), [frame, undefined, half, halveBody.includes('size.') ? sizes.full : undefined], 960 / 16, Math.ceil(540 / 16)])
    kinds.halveMap!.push([await maps('halveMap'), [undefined, half, quarter, sizes.quarter], 480 / 16, Math.ceil(270 / 16)])
    kinds.highpass!.push([await maps('highpass'), [undefined, half, keep(storage(device, 960 * 540 * 4)), sizes.half], 960 / 16, Math.ceil(540 / 16)])
    kinds.highpass!.push([await maps('highpass'), [undefined, quarter, keep(storage(device, 480 * 270 * 4)), sizes.quarter], 480 / 16, Math.ceil(270 / 16)])
    kinds.zoomed!.push([await maps('zoomed'), [undefined, highQ, moved, sizes.zoom, places], 480 / 16, Math.ceil(270 / 16), SCALES.length])
    const means = keep(storage(device, 25 * 4)), movedMeans = keep(storage(device, SCALES.length * 4))
    // the frame's windows by shape and the quarter, then the pair's 24 inverses, and the 41 scales
    const forward = async (h: number, w: number, mapW: number, list: M.Item[], map: GPUBuffer, meansB: GPUBuffer) => {
      const u = keep(uniform(device, batchData(h, w, mapW, false))), items = keep(storage(device, itemsData(list)))
      const spec = keep(storage(device, list.length * h * (w / 2 + 1) * 8))
      kinds.windowMeans!.push([await fft('windowMeans', 960), [u, items, undefined, undefined, map, undefined, undefined, undefined, undefined, undefined, undefined, meansB], list.length])
      kinds.rowsForward!.push([await fft('rowsForward', w), [u, items, tab(w).perm, tab(w).tw, map, meansB, tab(h).hann, tab(w).hann, spec], h, list.length])
      kinds.cols!.push([await fft('cols', h), [u, items, tab(h).perm, tab(h).tw, undefined, undefined, undefined, undefined, spec], w / 2 + 1, list.length])
      return spec
    }
    const inverse = async (h: number, w: number, n: number, spec: GPUBuffer, count: number) => {
      const u = keep(uniform(device, batchData(h, w, w, true)))
      const items = keep(storage(device, itemsData(Array.from({ length: n }, (_, i) => ({ map: 0, r0: 0, c0: 0, mean: 0, a: i, b: i, out: i })))))
      const cross = keep(storage(device, n * h * (w / 2 + 1) * 8)), surface = keep(storage(device, n * h * w * 4))
      kinds.crossCols!.push([await fft('crossCols', h), [u, items, tab(h).perm, tab(h).tw, undefined, undefined, undefined, undefined, cross, spec, spec], w / 2 + 1, n])
      kinds.rowsInverse!.push([await fft('rowsInverse', w), [u, items, tab(w).perm, tab(w).tw, undefined, undefined, undefined, undefined, cross, undefined, undefined, surface], h, n])
      const tilesN = Math.ceil(h * w / 2048)
      const pu = keep(uniform(device, peaksData(h, w, count)))
      const pitems = keep(storage(device, new Uint32Array(Array.from({ length: n }, (_, i) => [i, i * count, 0, 0]).flat())))
      const best = keep(storage(device, n * tilesN * 4 * 8)), slots = keep(storage(device, n * count * 16))
      kinds.tiles!.push([await peak('tiles'), [pu, pitems, surface, best], tilesN, n])
      kinds.merge!.push([await peak('merge'), [pu, pitems, surface, best, slots], n])
    }
    for (const [shape, s] of SHAPES.entries()) {
      const list = WINDOWS.flatMap((w, i) => (PLACES[i]!.shape === shape ? [{ map: 0, r0: w.r0, c0: w.c0, mean: i, a: 0, b: 0, out: PLACES[i]!.slot }] : []))
      const spec = await forward(s.h, s.w, 960, list, highH, means)
      await inverse(s.h, s.w, list.length, spec, WINDOWS.find((_, i) => PLACES[i]!.shape === shape)!.count)
    }
    await forward(270, 480, 480, [{ map: 0, r0: 0, c0: 0, mean: 24, a: 0, b: 0, out: 0 }], highQ, means)
    const zoomSpec = await forward(270, 480, 480, Array.from({ length: SCALES.length }, (_, j) => ({ map: j * 129600, r0: 0, c0: 0, mean: j, a: 0, b: 0, out: j })), moved, movedMeans)
    await inverse(270, 480, SCALES.length, zoomSpec, 1)
    // (pin1, step 4) the zoom (one job: ten steps of sums and solve on every point of the quarter level, and on every 7th
    // of the half level) and a refinement (12 jobs, ten steps on 65,536 chosen points), as src/seeds/align.ts dispatches them
    {
      const alignCode = alignModule(mode, undefined, texts)
      const align = (entry: string) => pipeline(device, `${salt} align ${entry}`, alignCode, {}, entry)
      const sumsP = await align('sums'), solveP = await align('solve')
      const none = keep(storage(device, 16))
      const invs = lossInvs(2 / 255, 10)
      const its = invs.map((inv, it) => keep(uniform(device, iterData(inv, it, 0))))
      const tenSteps = (kind: string, level: Level, model: 'translation' | 'similarity', every: number, count: number, blocks: number, la: GPUBuffer, lb: GPUBuffer,
        points: GPUBuffer, marks: GPUBuffer, header: GPUBuffer) => {
        const u = keep(uniform(device, callData(level, model, every, every === 0, count, blocks)))
        const jobs = keep(storage(device, Float32Array.from(Array.from({ length: count }, (_, j) => jobNear(next, model === 'similarity', j % 12)).flat())))
        const partial = keep(storage(device, count * blocks * 20 * 4))
        for (const it of its) {
          kinds[kind]!.push([sumsP, [u, it, la, lb, points, marks, jobs, partial, header], blocks, count])
          kinds[kind]!.push([solveP, [u, it, undefined, undefined, undefined, undefined, jobs, partial], count])
        }
      }
      const q = levelPair(next, 480, 270), hh = levelPair(next, 960, 540)
      const qa = keep(storage(device, q.la)), qb = keep(storage(device, q.lb)), ha = keep(storage(device, hh.la)), hb = keep(storage(device, hh.lb))
      tenSteps('zoom Q', 'Q', 'similarity', 1, 1, Math.ceil(480 * 270 / 1024), qa, qb, none, none, none)
      tenSteps('zoom H', 'H', 'similarity', 7, 1, Math.ceil(Math.ceil(960 * 540 / 7) / 1024), ha, hb, none, none, none)
      const length = 65536
      const points = keep(storage(device, Uint32Array.from({ length }, (_, i) => Math.floor(i * 960 * 540 / length))))
      const marks = keep(storage(device, Uint32Array.from({ length }, () => next() & 0xfff)))
      const header = keep(storage(device, Uint32Array.of(length, 1, length, 0)))
      tenSteps('refine', 'H', 'similarity', 0, 12, length / 1024, ha, hb, points, marks, header)
    }
    // (pin1, step 5) the pairs' kinds of one pair of five candidates (alive 0 to 4, decisive on three kept) in the library's
    // two bands, the noise's gains and rbest, and the bound's reading and bound, as src/seeds/index.ts dispatches them
    {
      const pairsCode = moduleOf('pairs.wgsl', mode, undefined, texts)
      const pe = (e: string) => pipeline(device, `${salt} pairs ${e}`, pairsCode, {}, e)
      const idCode = [lib(mode, undefined, texts), texts['interval.wgsl'] ?? intervalWgsl, texts['identity.wgsl'] ?? identityWgsl].join('\n')
      const ie = (e: string) => pipeline(device, `${salt} identity ${e}`, idCode, {}, e)
      const pn = generator(20261229)
      const { fa, fb } = framePair(pn)
      const cands = pairCands(pn)
      const tau = 3 / 255, bandsOf: [number, number][] = [[0, 68], [68, 135]]
      const faB = keep(storage(device, fa)), fbB = keep(storage(device, fb)), xsB = keep(storage(device, new Float32Array([...positions(W), ...positions(H)])))
      const candsB = keep(storage(device, candsBytes(cands, [0, 1, 4], [0, 1, 2, 3, 4])))
      const around = keep(storage(device, 2 * W * H * 4)), energy = keep(storage(device, 5 * 32400 * 4)), table = keep(storage(device, 4 << 5))
      const sup = keep(storage(device, 64)), mask = keep(storage(device, POINTS * 4)), cellsB = keep(storage(device, 3 * 32400 * 4))
      const gainsB = keep(storage(device, 64)), rb = keep(storage(device, POINTS * 4))
      // prepare reads the pair's uniform only since step 5: an older text's layout has no binding there
      const prepBody = /fn prepare[\s\S]*?\n}\n/.exec(pairsCode)?.[0] ?? ''
      const u0 = keep(uniform(device, pairData(tau, 5, 0, false)))
      const prepU = prepBody.includes('pair.') ? u0 : undefined
      kinds.prepRange!.push([await pe('prepRange'), [prepU, undefined, fbB, undefined, undefined, around], W / 32, Math.ceil(H / 16)])
      kinds.prepAround!.push([await pe('prepAround'), [prepU, undefined, fbB, undefined, undefined, around], W / 32, Math.ceil(H / 16)])
      const energiesP = await pe('energies'), decisiveP = await pe('decisive'), gainsP = await pe('gains'), rbestP = await pe('rbest')
      for (const band of bandsOf) {
        const u = keep(uniform(device, pairData(tau, 5, 0, false, band))), u3 = keep(uniform(device, pairData(tau, 5, 3, true, band)))
        kinds.energies!.push([energiesP, [u, faB, undefined, xsB, candsB, around, energy, table], Math.ceil((band[1] - band[0]) * 240 / Math.floor(256 / 5))])
        kinds.decisive!.push([decisiveP, [u3, faB, undefined, xsB, candsB, around, energy, sup, mask, cellsB], 60, band[1] - band[0]])
        kinds.gains!.push([gainsP, [u, faB, undefined, xsB, candsB, around, undefined, gainsB], 60, Math.ceil(4 * (band[1] - band[0]) / 16)])
        kinds.rbest!.push([rbestP, [u, faB, undefined, xsB, candsB, around, undefined, undefined, rb], 15, Math.ceil((band[1] - band[0]) / 16)])
      }
      const p = keep(uniform(device, boundData(tau, 0))), r0 = keep(storage(device, POINTS * 4)), fails = keep(storage(device, 16)), bs = keep(storage(device, 16))
      kinds.reading!.push([await ie('reading'), [faB, fbB, p, xsB, r0, fails], 960 / 16, Math.ceil(540 / 16)])
      kinds.bound!.push([await ie('bound'), [undefined, undefined, p, undefined, r0, bs], 240 / 16, Math.ceil(135 / 16)])
    }
    const names = reverse ? Object.keys(kinds).reverse() : Object.keys(kinds)
    const set = device.createQuerySet({ type: 'timestamp', count: 2 * names.length })
    const resolved = keep(device.createBuffer({ size: 16 * names.length, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC }))
    const ms: Record<string, number[]> = Object.fromEntries(names.map((n) => [n, []]))
    try {
      for (let r = 0; r < runs + 1; r++) {
        for (const [k, name] of names.entries()) {
          run(device, Array.from({ length: REPS }, () => kinds[name]!).flat(), { set, at: 2 * k })
          if (apart) await device.queue.onSubmittedWorkDone()
        }
        const e = device.createCommandEncoder()
        e.resolveQuerySet(set, 0, 2 * names.length, resolved, 0)
        device.queue.submit([e.finish()])
        const stamps = new BigUint64Array(await read(device, resolved, 16 * names.length))
        // the first run warms the pipelines and caches: not kept
        if (r > 0) names.forEach((name, k) => ms[name]!.push(Number(stamps[2 * k + 1]! - stamps[2 * k]!) / 1e6 / REPS))
      }
    } finally {
      set.destroy()
      for (const b of made) b.destroy()
    }
    return { power, info: g.info, timestamps: true, apart, reverse, kinds: ms, uncaptured: [...g.uncaptured] }
  })
}
