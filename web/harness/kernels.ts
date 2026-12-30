import type { Gpu, Power } from '../src/device.ts'

import { bind, open, pipeline, read, scoped, storage, uniform } from '../src/device.ts'
import { f16bits, f32, H, POINTS, positions, W } from '../src/host.ts'
import { WEIGHTS } from '../src/analyse/cuts.ts'
import { BLOCK_DEPTH, BLOCK_DONE, BOXED, DONE, MOST, RESULT_WORDS } from '../src/gate/card.ts'
import { CALL_WORDS, DETAIL_ROWS, GROUP, R, RECORD, SPECTRUM_BYTES, STRIDE, TEXTURED, TEXTURED_PIXELS, TILE, TILES } from '../src/gate/drag.ts'
import { holdsShader } from '../src/gate/evidence.ts'
import { identityRecord } from '../src/gate/holds.ts'
import { moveOf } from '../src/render/host.ts'
import { writeMove } from '../src/render/index.ts'
import { renderShader } from '../src/render/shaders.ts'
import { zoomWeights } from '../src/render/weights.ts'
import * as P from './pinned-model.ts'
import { matrixWords } from '../src/link/card.ts'
import { inverse } from '../src/link/chains.ts'
import { dfWords } from '../src/link/measure.ts'
import { lossInvs } from '../src/loss.ts'
import { callData, iterData, LEVELS, type Level } from '../src/seeds/align.ts'
import { hann, pairBytes, pairNumbers, SCALES } from '../src/seeds/host.ts'
import { linePairs, permutation, twiddles, zoomPlaces } from '../src/seeds/transform.ts'
import { BT709, lumaParams, UNIT } from '../src/source/host.ts'
import alignWgsl from '../src/wgsl/align.wgsl?raw'
import arithmeticWgsl from '../src/wgsl/arithmetic.wgsl?raw'
import dragWgsl from '../src/wgsl/drag.wgsl?raw'
import fftWgsl from '../src/wgsl/fft.wgsl?raw'
import gateWgsl from '../src/wgsl/gate.wgsl?raw'
import shiftWgsl from '../src/wgsl/shift.wgsl?raw'
import i420Wgsl from '../src/wgsl/i420.wgsl?raw'
import yuvWgsl from '../src/wgsl/yuv.wgsl?raw'
import identityWgsl from '../src/wgsl/identity.wgsl?raw'
import intervalWgsl from '../src/wgsl/interval.wgsl?raw'
import luma32Wgsl from '../src/wgsl/luma32.wgsl?raw'
import mapsWgsl from '../src/wgsl/maps.wgsl?raw'
import measureWgsl from '../src/wgsl/measure.wgsl?raw'
import normalWgsl from '../src/wgsl/normal.wgsl?raw'
import pairsWgsl from '../src/wgsl/pairs.wgsl?raw'
import peakAxis from '../src/wgsl/peak-axis.wgsl?raw'
import peaksWgsl from '../src/wgsl/peaks.wgsl?raw'
import selectWgsl from '../src/wgsl/select.wgsl?raw'
import smallWgsl from '../src/wgsl/small.wgsl?raw'
import voteWgsl from '../src/wgsl/vote.wgsl?raw'
import * as M from './kernel-model.ts'
import measureReference from './measure-reference.wgsl?raw'

// (pin1, step 3) The pinned kernels' words (tests/kernels.gpu.test.ts): each kernel as the library compiles it
// (arithmetic.wgsl, a newline, the kernel's file, the library's constants: src/seeds/transform.ts, src/source/i420.ts,
// src/analyse/shadow.ts, src/analyse/cuts-gpu.ts) runs on made-up inputs with the uniforms the library writes (the zero
// the bits 0x00000000), and EVERY word it writes is compared with the host model of harness/kernel-model.ts, which is
// written operation by operation on harness/pinned-model.ts. A planted fault replaces a text of one source file (a test's
// question: the words must then differ).

/** the sources a module is made of, by file name, and a planted fault: `from` replaced by `to` in `file` */
export type Plant = { file: string, from: string, to: string }
const SOURCES: Record<string, string> = {
  'arithmetic.wgsl': arithmeticWgsl, 'fft.wgsl': fftWgsl, 'peak-axis.wgsl': peakAxis, 'peaks.wgsl': peaksWgsl, 'maps.wgsl': mapsWgsl,
  'i420.wgsl': yuvWgsl + '\n' + i420Wgsl, 'luma32.wgsl': luma32Wgsl, 'small.wgsl': smallWgsl, 'normal.wgsl': normalWgsl, 'align.wgsl': alignWgsl, 'measure.wgsl': measureWgsl,
  'pairs.wgsl': pairsWgsl, 'identity.wgsl': identityWgsl, 'interval.wgsl': intervalWgsl, 'vote.wgsl': voteWgsl,
  'drag.wgsl': dragWgsl, 'select.wgsl': selectWgsl,
}
/** the text of a source, planted */
const text = (file: string, plant?: Plant) => {
  const t = SOURCES[file]!
  if (!plant || plant.file !== file) return t
  if (!t.includes(plant.from)) throw new Error(`the plant's text is not in ${file}: ${plant.from}`)
  return t.replace(plant.from, plant.to)
}
/** a kernel's module as the library joins it */
const moduleOf = (file: string, plant?: Plant) => {
  const files = file === 'fft.wgsl' || file === 'peaks.wgsl' ? ['arithmetic.wgsl', 'peak-axis.wgsl', file] : ['arithmetic.wgsl', file]
  return files.map((name) => text(name, plant)).join('\n')
}
/** align.wgsl's module as src/seeds/align.ts joins it: arithmetic.wgsl, normal.wgsl, align.wgsl */
const alignModule = (plant?: Plant) => [text('arithmetic.wgsl', plant), text('normal.wgsl', plant), text('align.wgsl', plant)].join('\n')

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
type Dispatch = [GPUComputePipeline, (GPUBuffer | GPUTextureView | undefined)[], number, number?, number?]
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
const fftWords = async (g: Gpu, plant?: Plant) => {
  const { device } = g
  const h = 135, w = 240, bins = M.binsOf(w), mapW = 260, mapH = 150, K = 24
  const code = moduleOf('fft.wgsl', plant)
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
    run(device, [[rowsP, [fb, items, t.rows.perm, t.rows.tw, mapsB, meansB, t.cols.hann, t.rows.hann, spec], linePairs(h), 2 * K]])
    const sm = new Float32Array(2 * K * h * bins * 2)
    M.rowsForward(maps, mm, list, b, rows, cols, sm)
    compare(out, 'rowsForward', await readAll(device, spec, sm.byteLength), sm)
    run(device, [[colsP, [fb, items, t.cols.perm, t.cols.tw, undefined, undefined, undefined, undefined, spec], linePairs(bins), 2 * K]])
    M.cols(list, b, cols, sm)
    compare(out, 'cols', await readAll(device, spec, sm.byteLength), sm)
    run(device, [[crossP, [ib, pairItems, t.cols.perm, t.cols.tw, undefined, undefined, undefined, undefined, cross, spec, spec], linePairs(bins), K]])
    const cm = new Float32Array(K * h * bins * 2)
    M.crossCols(pairs, b, cols, sm, sm, cm, f32(1e-12))
    compare(out, 'crossCols', await readAll(device, cross, cm.byteLength), cm)
    run(device, [[inverseP, [ib, pairItems, t.rows.perm, t.rows.tw, undefined, undefined, undefined, undefined, cross, undefined, undefined, surface], linePairs(h), K]])
    const um = new Float32Array(K * h * w)
    M.rowsInverse(pairs, b, rows, cm, um, f32(1 / (h * w)))
    compare(out, 'rowsInverse', await readAll(device, surface, um.byteLength), um)
    for (const width of [480, 960]) await longRowWords(device, out, code, width)
    await scaleColumnWords(device, out, code)
    await scalePeakWords(device, out, code)
    await reversalWords(device, out, code, plant)
    await repeatedRows(device, out, code, plant)
    await acrossWords(device, out, code, plant)
    await sparsePeakWords(device, out, code, plant)
    await directionalWords(device, out, code, plant)
    return result(g, 'fft', out, { odd: await oddAgainstCR(g, plant) })
  } finally {
    for (const x of all) x.destroy()
  }
}

// The longer rows have more than one butterfly per lane. Include a nonzero
// unpaired last row and the spare bin beyond the Nyquist frequency.
const longRowWords = async (device: GPUDevice, out: Tally, code: string, w: number) => {
  const h = 3, mapW = w + 3, next = generator(w)
  const shape = { h, w, mapW }
  const rows = tablesOf(w), cols = tablesOf(135)
  cols.hann = cols.hann.slice(30, 30 + h)
  const list = [{ map: 0, r0: 0, c0: 3, mean: 0, a: 0, b: 0, out: 0 }]
  const maps = Float32Array.from({ length: h * mapW }, () => drawn(next, -12, -2))
  const means = Float32Array.of(drawn(next, -10, -6))
  maps.fill(means[0]!, mapW, mapW * 2)
  const bins = Float32Array.from({ length: h * M.binsOf(w) * 2 }, () => drawn(next, -8, 0))
  const want = new Float32Array(bins.length), real = new Float32Array(h * w)
  const pipe = (entry: string) => pipeline(device, `kernel words ${entry} ${w}`, code, { N: w, LANES: w < 540 ? 64 : 128 }, entry)
  const forward = await pipe('rowsForward'), inverse = await pipe('rowsInverse')
  const fb = uniform(device, batchData(h, w, mapW, false)), ib = uniform(device, batchData(h, w, w, true))
  const items = storage(device, itemsData(list)), perm = storage(device, rows.perm), tw = storage(device, rows.tw)
  const input = storage(device, maps), mean = storage(device, means), hy = storage(device, cols.hann), hx = storage(device, rows.hann)
  const spec = storage(device, want.byteLength), cross = storage(device, bins), surface = storage(device, real.byteLength)
  try {
    run(device, [
      [forward, [fb, items, perm, tw, input, mean, hy, hx, spec], linePairs(h)],
      [inverse, [ib, items, perm, tw, undefined, undefined, undefined, undefined, cross, undefined, undefined, surface], linePairs(h)],
    ])
    M.rowsForward(maps, means, list, shape, rows, cols, want)
    M.rowsInverse(list, shape, rows, bins, real, f32(1 / (h * w)))
    compare(out, `rowsForward ${w}`, await readAll(device, spec, want.byteLength), want)
    compare(out, `rowsInverse ${w}`, await readAll(device, surface, real.byteLength), real)
  } finally {
    for (const buffer of [fb, ib, items, perm, tw, input, mean, hy, hx, spec, cross, surface]) buffer.destroy()
  }
}

// The two complex lines in a workgroup occupy one pair of bins.
// Compare the fused stages in both directions with the ordinary model.
const reversalWords = async (device: GPUDevice, out: Tally, fft: string, plant?: Plant) => {
  const code = fft + '\n' + text('drag.wgsl', plant) + `
@compute @workgroup_size(64)
fn checkTile(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let base = wg.x * TS + li;
  var v: mat4x4f;
  for (var k = 0u; k < 4u; k++) { v[k] = spec[base + k * LANES]; }
  let values = tileTransform(li, v, wg.x % 2u == 1u);
  for (var k = 0u; k < 4u; k++) { spec[base + k * LANES] = values[k]; }
}`
  const pipe = await pipeline(device, 'kernel words reversal', code, { N: TILE }, 'checkTile')
  const n = 32, next = generator(TILE)
  const values = Float32Array.from({ length: n * TILE * 4 }, () => drawn(next, -15, 3))
  const tables = tablesOf(TILE)
  const u = uniform(device, batchData(TILE, TILE, W, false)), tw = storage(device, tables.tw), span = storage(device, values)
  try {
    run(device, [[pipe, [u, undefined, undefined, tw, undefined, undefined, undefined, undefined, span], n]])
    for (let i = 0; i < n; i++) {
      const item = { map: 0, r0: 0, c0: 0, mean: 0, a: 0, b: 0, out: i }
      M.cols([item], { h: TILE, w: 2, mapW: 2 }, tables, values, i % 2 === 1)
    }
    compare(out, 'reversal', await readAll(device, span, values.byteLength), values)
  } finally {
    for (const b of [u, tw, span]) b.destroy()
  }
}

// A and B can name the same detail rows. C always packs two different rows of one map.
const repeatedRows = async (device: GPUDevice, out: Tally, fft: string, plant?: Plant) => {
  const code = counting(fft + '\n' + text('drag.wgsl', plant), ['detail'])
  const make = (entry: string) => pipeline(device, `kernel words ${entry}`, code, { N: TILE, GROUP: 1 }, entry)
  const ab = await make('dragRowsAB'), c = await make('dragRowsC')
  const next = generator(158), slot = W * TILE
  const detail = Float32Array.from({ length: 3 * slot }, () => drawn(next, -10, -2))
  detail.copyWithin(slot, 0, slot)
  const poison = new Uint32Array(2 * SPECTRUM_BYTES / 4).fill(0x7fc01234)
  const b: GPUBuffer[] = []
  b[0] = uniform(device, batchData(TILE, TILE, W, false))
  b[3] = storage(device, twiddles(TILE))
  b[6] = storage(device, hann(TILE))
  b[7] = storage(device, hann(TILE))
  b[12] = uniform(device, new Uint32Array(16))
  b[13] = storage(device, detail)
  b[14] = storage(device, poison.byteLength)
  b[17] = storage(device, RECORD * 4)
  b[18] = storage(device, CALL_WORDS * 4)
  b[19] = storage(device, 4)
  const collect = async (mode: number, other?: number) => {
    const last = other === undefined
    const params = new Uint32Array(16)
    params.set([0, 1, slot, other ?? slot, slot])
    params[10] = mode
    device.queue.writeBuffer(b[12]!, 0, params)
    device.queue.writeBuffer(b[14]!, 0, poison)
    device.queue.writeBuffer(b[19]!, 0, new Uint32Array(1))
    run(device, [[last ? c : ab, b, last ? TILE / 4 : TILE / 2]])
    const reads = TILE * TILE * (last || (mode !== 0 && other === slot) ? 1 : 2)
    compare(out, 'detail row reads', await readAll(device, b[19]!, 4), Uint32Array.of(reads))
    const result = new Uint32Array(await readAll(device, b[14]!, (last ? 1 : 2) * SPECTRUM_BYTES))
    if (result.includes(poison[0]!)) throw new Error('Unwritten reversal row')
    return result
  }
  try {
    for (const other of [slot, 0, 2 * slot, undefined]) {
      const full = await collect(0, other)
      for (const mode of [1, 2]) compare(out, 'packed reversal rows', (await collect(mode, other)).buffer, full)
    }
  } finally { b.forEach(v => v.destroy()) }
}

// Check the live second inverse against the full surface in raster order.
// Exercise both wrap directions, duplicate rows, an offset in the records and a negative maximum.
const acrossWords = async (device: GPUDevice, out: Tally, fft: string, plant?: Plant) => {
  const code = fft + '\n' + text('drag.wgsl', plant) + `
@compute @workgroup_size(64)
fn checkAcross(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let y = 2u * wg.x;
  let rows = fourRows(y);
  var v: mat4x4f;
  for (var k = 0u; k < 4u; k++) {
    for (var e = 0u; e < 4u; e++) {
      let x = li + k * LANES;
      v[k][e] = spec[((wg.y * TS + rows[e]) * TS + x) / 4u][x % 4u];
    }
  }
  saveAcross(wg.y, y, li, v);
}`
  const pipe = await pipeline(device, 'kernel words across', code, { N: TILE }, 'checkAcross')
  const area = TILE * TILE, next = generator(TILE + 1)
  const values = Float32Array.from({ length: area * 2 }, (_, i) => {
    const x = drawn(next, -15, 3)
    return i < area ? x : -Math.abs(x)
  })
  const records = new Uint32Array(RECORD * 3)
  const expected = new Float32Array(values.length)
  for (const [tile, centres] of [[0, 255, 0], [127, 128, 129]].entries()) {
    const base = tile * area
    expected.fill(-Infinity, base, base + 4096)
    for (let i = 0; i < area; i++) {
      const x = i % TILE, y = Math.floor(i / TILE)
      const at = base + Math.floor(y % 128 / 2) * 64 + x % 64
      expected[at] = Math.max(expected[at]!, values[base + i]! / area)
    }
    for (const [q, centre] of centres.entries()) {
      records[(tile + 1) * RECORD + 21 + q] = centre * TILE + q
      for (let d = 0; d < 3; d++) {
        const row = (centre + d + TILE - 1) % TILE
        const at = base + 4096 + (3 * q + d) * TILE
        for (let x = 0; x < TILE; x++) expected[at + x] = values[base + row * TILE + x]! / area
      }
    }
  }
  const params = new Uint32Array(16)
  params[0] = 1
  const buffers: GPUBuffer[] = []
  buffers[0] = uniform(device, batchData(TILE, TILE, W, false))
  buffers[8] = storage(device, values)
  buffers[12] = uniform(device, new Uint8Array(params.buffer))
  buffers[15] = storage(device, expected.byteLength)
  buffers[17] = storage(device, records)
  try {
    run(device, [[pipe, buffers, TILE / 4, 2]])
    compare(out, 'across', await readAll(device, buffers[15], expected.byteLength), expected)
  } finally {
    buffers.forEach((b) => b.destroy())
  }
}

// Keep the circular predecessor independent of how the GPU divides a tile between workgroups.
const directionalWords = async (device: GPUDevice, out: Tally, fft: string, plant?: Plant) => {
  const code = fft + '\n' + text('drag.wgsl', plant)
  const pipe = await pipeline(device, 'kernel words directions', code, { N: TILE, GROUP }, 'dragSpan')
  const next = generator(7432), area = TILE * TILE
  const data = Float32Array.from({ length: W * TILE }, () => ((next() % 33) - 16) / 32)
  const surface = Float32Array.from({ length: GROUP * area }, () => (next() % 65536) / 65536 - 0.5)
  const params = new Uint32Array(16)
  const first = TILES - GROUP, ring = 2 * W * DETAIL_ROWS
  params.set([first, GROUP, 0, ring, 0, TILES * RECORD])
  new Float32Array(params.buffer)[7] = 0.125
  const records = new Uint32Array(2 * TILES * RECORD)
  const b: GPUBuffer[] = []
  b[12] = uniform(device, params)
  b[13] = storage(device, 3 * W * DETAIL_ROWS * 4)
  device.queue.writeBuffer(b[13], 4 * (ring + W * (DETAIL_ROWS - TILE)), data)
  b[15] = storage(device, surface)
  b[16] = storage(device, GROUP * TILE * 3 * 8)
  b[17] = storage(device, records)
  b[18] = storage(device, CALL_WORDS * 4)
  const directions: [number, number][] = [[0, 0]]
  for (let i = -8; i < 8; i++) directions.push([8, i], [-8, -i], [i, -8], [-i, 8])
  // Tile 97 in the third ring slot. The measured displacement normalizes to (2, -8).
  directions.splice(GROUP - 1, 0, [47, -128])
  try {
    for (let start = 0; start < directions.length; start += GROUP) {
      const batch = directions.slice(start, start + GROUP)
      const want = new Float32Array(3 * batch.length)
      const live = start > 0
      params[1] = batch.length
      params[10] = Number(live)
      device.queue.writeBuffer(b[12], 0, params)
      records.fill(0)
      batch.forEach(([vx, vy], j) => {
        const offset = (TILES + first + j) * RECORD
        records[offset + R.count] = Number(live)
        records[offset + R.index + j % 3] = ((vy + TILE) % TILE) * TILE + (vx + TILE) % TILE
        const scale = Math.max(1, Math.abs(vx), Math.abs(vy))
        const dx = Math.trunc(vx * 8 / scale), dy = Math.trunc(vy * 8 / scale)
        let count = 0, tells = 0, peak = -Infinity
        for (let p = 0; p < area; p++) {
          const x = p % TILE, y = Math.floor(p / TILE), base = j * STRIDE
          const d = data[base + y * W + x]!
          const before = data[base + ((y - dy + TILE) % TILE) * W + (x - dx + TILE) % TILE]!
          if (Math.abs(d) > 0.125) {
            count++
            if (2 * Math.abs(d - before) > Math.abs(d)) tells++
          }
          if (!live || p < 16 * TILE) peak = Math.max(peak, surface[j * area + p]!)
        }
        want.set([count, tells, peak], 3 * j)
      })
      device.queue.writeBuffer(b[17], 0, records)
      run(device, [[pipe, b, 16, batch.length]])
      const raw = await readAll(device, b[16], b[16].size)
      const f = new Float32Array(raw), u = new Uint32Array(raw), got = new Float32Array(want.length)
      for (let j = 0; j < batch.length; j++) {
        let count = 0, tells = 0, peak = -Infinity
        for (let k = 0; k < 16; k++) {
          const i = (j * TILE + k) * 6
          peak = Math.max(peak, f[i]!)
          count += u[i + 1]! & 65535
          tells += u[i + 1]! >>> 16
        }
        got.set([count, tells, peak], 3 * j)
      }
      compare(out, 'directions', got.buffer, want)
    }
  } finally { b.forEach((v) => v.destroy()) }
}

// Inverse rows of isolated impulses. A live pass must ignore stale values in lanes it did not write.
// Cover a tie at the origin, a taller peak across the wrap, both sign bits of the lane mask and an empty tile.
const sparsePeakWords = async (device: GPUDevice, out: Tally, fft: string, plant?: Plant) => {
  const code = counting(fft + '\n' + text('drag.wgsl', plant), [], 'tileTransform')
  const make = (entry: string) => pipeline(device, `kernel words ${entry}`, code, { N: TILE, GROUP }, entry)
  const inverse = await make('dragInverse'), tops = await make('dragTops'), merge = await make('dragMerge')
  const tiles = 4, pairs = TILE / 4 + 1, tw = twiddles(TILE)
  const spectrum = new Float32Array(tiles * pairs * TILE * 4)
  const pulse = (tile: number, x: number, y: number, height: number) => {
    for (let b = 0; b <= TILE / 2; b++) {
      const pair = b >> 1, t = 2 * (b * x % TILE)
      const slot = pair === pairs - 1 ? (pairs - 1) * TILE + y : ((pair >> 1) * TILE + y) * 2 + (pair & 1)
      const at = 4 * (tile * pairs * TILE + slot) + 2 * (b & 1)
      spectrum[at] = height * TILE * tw[t]!
      spectrum[at + 1] = height * TILE * tw[t + 1]!
    }
  }
  for (const y of [0, 4, 128, 255]) pulse(0, 0, y, 0.25)
  pulse(1, 0, 0, 0.25)
  pulse(1, 255, 255, 0.5)
  pulse(1, 31, 127, 0.2)
  pulse(1, 63, 128, 0.15)
  for (const y of [0, 2, 252]) pulse(2, 0, y, 0.125)
  // Both are below threshold. Only the first lies within the rounding margin.
  pulse(3, 0, 6, 0.125 * 1023 / 1024)
  pulse(3, 0, 10, 0.125 * 1022 / 1024)
  const collect = async (mode: 0 | 1 | 2) => {
    const params = new Uint32Array(16)
    params.set([1, tiles])
    new Float32Array(params.buffer)[8] = 0.125
    params[10] = mode
    const b: GPUBuffer[] = []
    b[0] = uniform(device, batchData(TILE, TILE, W, false))
    b[3] = storage(device, tw)
    b[12] = uniform(device, params)
    b[14] = storage(device, spectrum)
    b[15] = storage(device, new Float32Array(tiles * TILE * TILE).fill(2))
    b[16] = storage(device, new Uint32Array(tiles * TILE * 6).fill(0xffffffff))
    b[17] = storage(device, (tiles + 1) * RECORD * 4)
    b[18] = storage(device, CALL_WORDS * 4)
    try {
      const peak = b.map((buffer, i) => i === 12 || i >= 15 ? buffer : undefined)
      b[19] = storage(device, 4)
      const final = peak.slice()
      final[15] = undefined
      run(device, [[inverse, b, TILE / 4, tiles], [tops, peak, 8, mode === 1 ? 1 : 8, tiles], [merge, final, tiles]])
      const data = await readAll(device, b[17], (tiles + 1) * RECORD * 4)
      const u = new Uint32Array(data), f = new Float32Array(data)
      const kept: number[] = []
      for (let j = 0; j < tiles; j++) {
        const at = (j + 1) * RECORD
        kept.push(u[at + R.count]!)
        for (let q = 0; q < 3; q++) if (f[at + q]! >= 0.125) kept.push(u[at + q]!, u[at + R.index + q]!)
      }
      const coverage = new Uint32Array(await readAll(device, b[18], CALL_WORDS * 4))
      if (kept.length !== 22 || !coverage.slice(3, 6).every((v) => v === tiles)) throw new Error('incomplete reversal peaks')
      // The four tiles require three, two, three and one groups of four rows.
      const groups = mode === 1 ? 9 : tiles * TILE / 4
      compare(out, 'inverse groups', await readAll(device, b[19], 4), Uint32Array.of(groups * 64))
      if (mode === 1) {
        const after = new Uint32Array(await readAll(device, b[16], b[16].size))
        const cleared = Array.from({ length: tiles }, (_, j) => after[(j + 1) * TILE * 6 - 2]!)
        compare(out, 'reset bounds', Uint32Array.from(cleared).buffer, new Uint32Array(tiles))
      }
      return Uint32Array.from(kept)
    } finally { b.forEach((v) => v.destroy()) }
  }
  const expected = await collect(0)
  compare(out, 'sparse peaks', (await collect(1)).buffer, expected)
  compare(out, 'dense peaks', (await collect(2)).buffer, expected)

  // An observed 0.25 at the origin is a valid initial lower bound.
  // The remote 0.5 must still win. Retain all three neighbourhoods
  // including the two far weaker ones. Row 90 cannot affect either.
  spectrum.fill(0)
  pulse(0, 0, 0, 0.25)
  pulse(0, 0, 10, 0.0625)
  pulse(0, 0, 180, 0.03125)
  pulse(0, 0, 70, 0.5)
  pulse(0, 0, 90, 0.015625)
  const params = new Uint32Array(16), record = new Uint32Array(RECORD)
  params[1] = 1
  params[10] = 1
  record[R.count] = 1
  record.set([0, 10 * TILE, 180 * TILE], R.index)
  const slots = new Float32Array(TILE * 6)
  slots[slots.length - 2] = 0.25
  const b: GPUBuffer[] = []
  b[0] = uniform(device, batchData(TILE, TILE, W, false))
  b[3] = storage(device, tw)
  b[12] = uniform(device, params)
  b[14] = storage(device, spectrum)
  b[15] = storage(device, new Float32Array(TILE * TILE).fill(2))
  b[16] = storage(device, slots)
  b[17] = storage(device, record)
  b[18] = storage(device, CALL_WORDS * 4)
  b[19] = storage(device, 4)
  try {
    run(device, [[inverse, b, TILE / 4, 1]])
    const surface = new Float32Array(await readAll(device, b[15], b[15].size))
    const published = new Float32Array(await readAll(device, b[16], b[16].size))
    const calls = new Uint32Array(await readAll(device, b[19], 4))[0]!
    const high = Math.max(...surface.subarray(0, 16 * TILE))
    const rows = [17, 20, 23].map((y) => surface[y * TILE]!)
    const answer = Float32Array.of(calls, high, published[slots.length - 2]!, ...rows)
    compare(out, 'second inverse', answer.buffer, Float32Array.of(7 * 64, 0.5, 0.5, 0.25, 0.0625, 0.03125))
  } finally { b.forEach((v) => v.destroy()) }
}

// The live search retains one peak per row pair. Compare to the entire inverse
// with wrapped neighbours, ties, the last row pair and a peak past the distance limit.
const scalePeakWords = async (device: GPUDevice, out: Tally, code: string) => {
  const h = 270, w = 480, length = M.binsOf(w), n = 8
  const shape = { h, w, mapW: w }, rows = tablesOf(w), next = generator(20261230)
  const list = Array.from({ length: n }, (_, i): M.Item => ({ map: 0, r0: 0, c0: 0, mean: 0, a: i, b: i, out: i }))
  const bins = new Float32Array(n * h * length * 2)
  // A pulse is a shifted inverse row. Neighbouring amplitudes give an asymmetric vertex.
  const pulse = (item: number, y: number, x: number, height: number) => {
    for (let k = 0; k <= w / 2; k++) {
      const at = ((item * h + y) * length + k) * 2
      const angle = k * x % w
      bins[at] = height * rows.tw[angle * 2]!
      bins[at + 1] = height * rows.tw[angle * 2 + 1]!
    }
  }
  // Leave item zero flat. Item one ties within and across several row pairs.
  for (const y of [2, 3, 128, 268]) pulse(1, y, 33, 1)
  for (const [i, [x, y]] of ([[479, 269], [0, 0], [160, 86], [161, 200], [97, 1]] as const).entries()) {
    pulse(i + 2, y, x, 1)
    pulse(i + 2, (y + 1) % h, x, 0.75)
    pulse(i + 2, (y + h - 1) % h, x, 0.25)
  }
  for (let k = (n - 1) * h * length * 2; k < bins.length; k++) bins[k] = drawn(next, -3, 2)
  const pipe = (entry: string) => pipeline(device, entry, code, { N: w, LANES: 64 }, entry)
  const inverse = await pipe('scaleRows'), peak = await pipe('scalePeak')
  const u = uniform(device, batchData(h, w, w, true))
  const perm = storage(device, rows.perm), tw = storage(device, rows.tw), input = storage(device, bins)
  const scratch = storage(device, n * h * 4), slots = storage(device, 112 * 16)
  try {
    const fields = [u, undefined, perm, tw, undefined, undefined, undefined, undefined, input, undefined, undefined, scratch]
    run(device, [[inverse, fields, h / 2, n], [peak, [...fields, slots], n]])
    const full = new Float32Array(n * w * h)
    M.rowsInverse(list, shape, rows, bins, full, f32(1 / (w * h)))
    const size = peakSizes(h, w, 1), kept = new Uint32Array(n * 64 * 8)
    const expected = new Float32Array(112 * 4)
    for (let i = 0; i < n; i++) {
      M.tiles(full, i * h * w, size, i, kept)
      M.merge(full, i * h * w, size, i, kept, expected, i + 64)
    }
    compare(out, 'scalePeak', await readAll(device, slots, expected.byteLength), expected)
  } finally {
    for (const item of [u, perm, tw, input, scratch, slots]) item.destroy()
  }
}

// Exercise all five rows per lane, including the partial fifth, with two maps and a shared first spectrum.
const scaleColumnWords = async (device: GPUDevice, out: Tally, code: string) => {
  const h = 270, w = 32, bins = M.binsOf(w)
  const next = generator(20261229)
  const a = Float32Array.from({ length: 2 * h * bins * 2 }, () => drawn(next, -12, -2))
  const b = Float32Array.from(a, () => drawn(next, -12, -2))
  const want = new Float32Array(b.length)
  const cols = tablesOf(h)
  const pairs = [0, 1].map((k) => ({ map: 0, r0: 0, c0: 0, mean: 0, a: 1, b: k, out: k }))
  const pipe = await pipeline(device, 'kernel words scaleColumns 270', code, { N: h, LANES: 64 }, 'scaleColumns')
  const u = uniform(device, batchData(h, w, w, true))
  const items = storage(device, itemsData(pairs)), perm = storage(device, cols.perm), tw = storage(device, cols.tw)
  const first = storage(device, a), second = storage(device, b), result = storage(device, want.byteLength)
  try {
    run(device, [[pipe, [u, items, perm, tw, undefined, undefined, undefined, undefined, result, first, second], bins / 2, 2]])
    const shape = { h, w, mapW: w }
    M.cols(pairs, shape, cols, b)
    M.crossCols(pairs, shape, cols, a, b, want, f32(1e-12))
    compare(out, 'scaleColumns', await readAll(device, result, want.byteLength), want)
  } finally {
    for (const buffer of [u, items, perm, tw, first, second, result]) buffer.destroy()
  }
}

/** divOdd(s, n) and divCR(s, f32(n)) on the card for the windows' counts n: both are the correctly rounded quotient */
const oddAgainstCR = async (g: Gpu, plant?: Plant) => {
  const { device } = g
  const code = moduleOf('fft.wgsl', plant) + `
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
 * flat zero surface and one under -1; 8 of 135 x 240 with count 4, two- and three-peak bands, five scale searches and a last-tile winner;
 * and 4,096 drawn surfaces of 4 x 8 with count 4 (tiles wants widths that are multiples of 8). A vertex's last bits reach
 * a slot only where they cross a rounding of x + vx + w/2, whose ulp is 2^8 or more times vx's on the library's sizes: at
 * a side of 4 it is a few times, so the 32,768 vertices there show a quotient or a sum of the vertex done otherwise (a few
 * on the large surfaces would not). */
const peaksWords = async (g: Gpu, plant?: Plant) => {
  const { device } = g
  const code = moduleOf('peaks.wgsl', plant)
  const tilesP = await pipeline(device, 'kernel words tiles', code, {}, 'tiles')
  const mergeP = await pipeline(device, 'kernel words merge', code, {}, 'merge')
  const next = generator(20261223)
  const surfaceOf = (h: number, w: number, kind: number) => {
    const s = new Float32Array(h * w)
    if (kind === 9) {
      s[s.length - 1] = 0.7
      s[0] = 0.5
      s[45 * w + 10] = 0.5
      s[88 * w + 32] = 0.5
      return s
    }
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
  for (const [h, w, count, kinds] of [
    [135, 240, 4, [0, 1, 2, 3, 4, 5, 6, 7]], [270, 480, 1, [0, 3, 5, 6, 7]], [4, 8, 4, Array<number>(4096).fill(8)],
    [270, 480, 2, [5, 6, 9]], [135, 960, 3, [5, 6, 9]], [540, 960, 4, [9]],
  ] as const) {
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
      compare(out, `tiles ${h}x${w} keep ${count}`, written(bg).buffer, written(bm))
      run(device, [[mergeP, [u, list, sb, best, slots], n]])
      const sm = new Float32Array(n * count * 4)
      for (let i = 0; i < n; i++) M.merge(surfaces, i * size, s, i, bm, sm, i * count)
      compare(out, `merge ${h}x${w} keep ${count}`, await readAll(device, slots, sm.byteLength), sm)
    } finally {
      for (const x of [u, list, sb, best, slots]) x.destroy()
    }
  }
  return result(g, 'peaks', out)
}

/** maps.wgsl: halveFrame, halveMap, both highpasses, means and 5 of the 41 zoomed maps on a made-up frame of half
 * precision luma (W x H, values 0 to 1, zeros and subnormal halves among them, a flat block) */
const mapsWords = async (g: Gpu, plant?: Plant) => {
  const { device } = g
  const code = moduleOf('maps.wgsl', plant)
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
      ...scales.map((_, k): Dispatch => [zoomedP, [undefined, highQ, moved, zoomOne[k], placesB], Math.ceil(480 / 64), Math.ceil(270 / 4), 1]),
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

// Include each tie and the adjacent float32 values, especially where the
// signed correction reaches -32768 at the start of the low-word range.
const restoreBoundaries = async (device: GPUDevice, out: Tally, link: GPUComputePipeline, row: GPUBuffer, packed: GPUBuffer, restored: GPUBuffer) => {
  const values: number[] = []
  for (let h = 255; h < 0x3c00; h++) {
    const mid = P.bitsOf((M.halfValue(h) + M.halfValue(h + 1)) / 2)
    for (const bits of [mid - 1, mid, mid + 1]) if (f16bits(P.ofBits(bits)) >= 256) values.push(bits)
  }
  const high = new Uint32Array(values.length / 2), low = new Uint32Array(high.length)
  for (const [i, bits] of values.entries()) {
    const shift = (i & 1) * 16
    high[i >> 1]! |= f16bits(P.ofBits(bits)) << shift
    low[i >> 1]! |= (bits & 65535) << shift
  }
  device.queue.writeBuffer(packed, 0, high)
  device.queue.writeBuffer(packed, W * H * 2, low)
  run(device, [[link, [packed, undefined, row, restored], W / 32, Math.ceil(values.length / (16 * W))]])
  compare(out, 'luma correction boundaries', await read(device, restored, values.length * 4), Uint32Array.from(values))
}

// The cut pass writes either just the scout's halves or the halves followed by
// one extra word per pair. Check both parts independently of the restoring shader.
const restoredLumaWords = async (device: GPUDevice, out: Tally, plant?: Plant) => {
  const code = moduleOf('i420.wgsl', plant)
  const n = W * H, smallWords = n / 16 * 3 / 2
  const next = generator(12984), params = lumaParams(BT709, true)
  const weights = [params[0]!, params[1]!, params[2]!] as const
  for (const depth of [8, 10, 16] as const) {
    const made: GPUBuffer[] = []
    const keep = (b: GPUBuffer) => { made.push(b); return b }
    const key = depth === 16 ? 'RGB' : `I420 ${depth}`
    const make = (entry: string) => pipeline(device, `kernel words ${key} ${entry}`, code, { TEN: Number(depth === 10) }, entry)
    try {
      const link = await make('linkLuma')
      const row = keep(uniform(device, params))
      const packed = keep(storage(device, new Uint32Array(n).fill(0xdeadbeef)))
      const restored = keep(storage(device, new Uint32Array(n).fill(0xdeadbeef)))
      const want = new Float32Array(n), expected = new Uint32Array(n)
      let ordinary: GPUBuffer | undefined, halves: GPUBuffer | undefined, small: GPUBuffer | undefined
      let colours: Uint32Array
      if (depth === 16) {
        const pairs = await pipeline(device, 'kernel words dark luma', code + `
@compute @workgroup_size(64)
fn rawPairs(@builtin(global_invocation_id) g: vec3u) {
  let k = g.x * 4u;
  storeLuma(2u * g.x, vec4u(planes[k], planes[k + 1u], planes[k + 2u], planes[k + 3u]));
}`, {}, 'rawPairs')
        colours = new Uint32Array(2 * n)
        // Every reachable half below 256, including black, in both halves of a pair.
        for (let i = 0; i < n; i++) {
          const k = (i & 16383) ^ (i >> 14 & 1)
          const r = i < 32768 ? k & 31 : next() >>> 16
          const g = i < 32768 ? k >> 5 & 7 : next() >>> 16
          const b = i < 32768 ? k >> 8 : next() >>> 16
          colours[2 * i] = r | (g << 16)
          colours[2 * i + 1] = b | 0xffff0000
        }
        const input = keep(storage(device, colours))
        run(device, [[pairs, [input, undefined, row, packed], n / 128]])
      } else {
        const cut = await make('cutScan'), rgb = await make('main')
        const data = depth === 10 ? new Uint16Array(n * 3 / 2) : new Uint8Array(n * 3 / 2)
        for (let i = 0; i < data.length; i++) data[i] = next() >>> (32 - depth)
        const mid = 1 << (depth - 1), high = 2 * mid - 1
        data.set([0, high, mid, mid])
        for (let i = n; i < n + n / 4; i += W / 2) {
          data.set([mid, high], i)
          data.set([mid, 0], i + n / 4)
        }
        const input = keep(storage(device, data)), rgba = keep(storage(device, n * 8))
        halves = keep(storage(device, n * 2))
        ordinary = keep(storage(device, n * 4))
        small = keep(storage(device, 3 * smallWords * 4))
        const slot = (i: number) => keep(uniform(device, Uint32Array.of(i, 0, 0, 0)))
        run(device, [
          [rgb, [input, rgba], W / 32, Math.ceil(H / 16)],
          [cut, [input, small, row, halves, slot(0)], W / 64, H / 8],
          [cut, [input, small, row, packed, slot(2)], W / 64, H / 8],
          [link, [input, undefined, row, ordinary], W / 32, Math.ceil(H / 16)],
        ])
        colours = new Uint32Array(await readAll(device, rgba, rgba.size))
        if (colours[0] !== 0 || colours[1] !== 0xffff0000 || colours[2] !== 0xffffffff || colours[3] !== 0xffffffff ||
          (colours[4]! & 65535) !== 0 || (colours[5]! & 65535) !== 65535) throw new Error('missing clipped RGB controls')
      }
      const cells = n / 16, sums = new Uint32Array(3 * cells)
      for (let i = 0; i < n; i++) {
        const rg = colours[2 * i]!, ba = colours[2 * i + 1]!
        want[i] = P.luma16P(rg, ba, weights)
        if (small) {
          const cell = Math.floor(i / (4 * W)) * (W / 4) + ((i % W) >> 2)
          sums[cell]! += rg & 65535
          sums[cell + cells]! += rg >>> 16
          sums[cell + 2 * cells]! += ba & 65535
        }
        const h = f16bits(want[i]!)
        const extra = h < 256 ? (rg & 7) * 32 + ((rg >>> 16) & 1) * 16 + (ba & 15) : P.bitsOf(want[i]!) & 65535
        const shift = (i & 1) * 16, j = i >>> 1
        expected[j]! |= h << shift
        expected[j + n / 2]! |= extra << shift
      }
      run(device, [[link, [packed, undefined, row, restored], W / 32, Math.ceil(H / 16)]])
      if (small && ordinary && halves) {
        const means = new Uint32Array(3 * smallWords)
        for (const [i, sum] of sums.entries()) {
          const value = (sum >> 4) + Number((sum & 15) > 8 || (sum & 31) === 24)
          means[i >> 1]! |= value << ((i & 1) * 16)
        }
        means.copyWithin(2 * smallWords, 0, smallWords)
        compare(out, `${key} cut slots`, await readAll(device, small, small.size), means)
        compare(out, `${key} ordinary link`, await readAll(device, ordinary, ordinary.size), want)
        compare(out, `${key} ordinary half`, await readAll(device, halves, halves.size), expected.subarray(0, n / 2))
      }
      compare(out, `${key} packed luma`, await readAll(device, packed, packed.size), expected)
      compare(out, `${key} restored link`, await readAll(device, restored, restored.size), want)
      if (depth === 16) await restoreBoundaries(device, out, link, row, packed, restored)
    } finally { for (const b of made) b.destroy() }
  }
}

/** luma16P where the luma is made: luma32.wgsl (16 bit words and bytes), i420.wgsl (linkLuma, and scan's half
 * precision), small.wgsl's lumaHalf (the cut finder's), each on a made-up frame; and luma16 against luma16P on 2^20
 * drawn words in one kernel */
const lumaWords = async (g: Gpu, plant?: Plant) => {
  const { device } = g
  const next = generator(20261225)
  const out = tally()
  const row16 = lumaParams(BT709, true), row8 = lumaParams(BT709)
  const w16 = [row16[0]!, row16[1]!, row16[2]!] as const
  // luma32.wgsl
  {
    const pipe = await pipeline(device, 'kernel words luma32', moduleOf('luma32.wgsl', plant), {}, 'main')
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
    const code = moduleOf('i420.wgsl', plant)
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
  await restoredLumaWords(device, out, plant)
  // small.wgsl's lumaHalf (src/analyse/cuts-gpu.ts paramsOf: the zero, then the weights)
  {
    const SH = 270, SW = 480, LH = 135, LW = 240, SMALL_WORDS = 194400
    const pipe = await pipeline(device, 'kernel words lumaHalf', moduleOf('small.wgsl', plant), {}, 'lumaHalf')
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
  const code = moduleOf('luma32.wgsl', plant) + `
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
const alignWords = async (g: Gpu, plant?: Plant) => {
  const { device } = g
  const code = alignModule(plant)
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
        list.push([sumsP, [u, itB, bufs.la, bufs.lb, undefined, bufs.marks, jobsB, partialB, bufs.header], n, count])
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
      const K = 13
      for (let i = 0; i < mask.length; i++) if (next() % 9 === 0) mask[i] = 1 << (next() % K)
      const length = 30000
      const picked = new Set<number>()
      while (picked.size < length) picked.add(next() % (w * h))
      const points = Uint32Array.from([...picked].sort((a, b) => a - b))
      const cands = Float32Array.from(Array.from({ length: K }, (_, k) => jobNear(next, model === 'similarity', 0).slice(0, 6).concat([f32(0.25 * k), f32(-0.5 * k)])).flat())
      const which = Uint32Array.from({ length: K }, (_, k) => ((K - 1 - k) | (k << 16)) >>> 0)
      const bufs = { la: keep(storage(device, maps.la)), lb: keep(storage(device, maps.lb)), points: keep(storage(device, points)), marks: keep(storage(device, 4 * length)),
        header: keep(storage(device, Uint32Array.of(length, 1, length, 0))) }
      const packed = mask.map((v, i) => ((32 - Math.clz32(v)) << 28) | (i & 0x03ffffff))
      const maskB = keep(storage(device, packed)), candsB = keep(storage(device, cands)), whichB = keep(storage(device, which)), jobsB = keep(storage(device, 8 * 4 * K))
      const blocks = Math.ceil(length / 1024)
      const c = callOf('H', model, 0, true, K, blocks)
      const lu = keep(uniform(device, callData('H', 'translation', 0, true, K, 0)))
      run(device, [[loadP, [lu, undefined, undefined, undefined, bufs.points, maskB, jobsB, undefined, bufs.header, undefined, bufs.marks, undefined, undefined, undefined, candsB, whichB], Math.ceil(Math.max(K, length) / 64)]])
      const loaded = M.alignLoad(w, h, points, length, mask, cands, which)
      const packedPoints = points.map((p, i) => (p << 13) | loaded.marks[i]!)
      compare(out, `refine ${model} load marks`, await readAll(device, bufs.marks, 4 * length), packedPoints)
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
    // Three blocks with ordinary then widely separated diagonals. Exercise a full group of eight and a one-block tail.
    for (const [blocks, count, wide] of [[3, 512, false], [3, 512, true], [8, 8, false], [9, 8, false]] as const) {
      const shape = blocks === 3 ? (wide ? 'wide ' : '') : `${blocks} blocks `
      for (const model of ['translation', 'similarity'] as const) {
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
            compare(out, `solve ${shape}${model} ${it}`, await readAll(device, jobsB, jobs.byteLength), expected)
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

/** measure.wgsl's sums, which are not pinned, against the same shader with each term added as soon as it is made, a lane's
 * points in the list's order: the order down the block's rows has to reach every point of any list, and the memory
 * between a term and its addition may not change how a compiler fuses them. The lists: every 31st pixel (its last block
 * is not full), two bands of columns, a row, a column, a block whose last point lies far below the others, one, none,
 * a projective transform and a list using all 128 blocks. Check each update against all 128 additions, a serial solve and
 * the general matrix products, including the low words of the result. */
const measureWords = async (g: Gpu, plant?: Plant) => {
  const { device } = g
  const code = [text('arithmetic.wgsl', plant), text('normal.wgsl', plant), text('measure.wgsl', plant)].join('\n')
  const cut = (text: string, at: string) => {
    const i = text.indexOf(at)
    if (i < 0) throw new Error(`measure.wgsl: no ${at}`)
    return [text.slice(0, i), text.slice(i)] as const
  }
  const [before, block] = cut(code, '  if (count > 0u) {'), [terms, additions] = cut(block, '  workgroupBarrier();\n')
  const term = cut(terms, '      let p = chosen[first + k];')[1].replace('cells[slotOf(k)] = LEFT_OUT; ', '').replace('cells[slotOf(k)] =', 'let t =').replace('    }\n  }\n', '')
  const [open, add] = cut(additions, '    let t = cells[slotOf(k)];\n')
  const [prefix, place] = cut(before, 'fn placeOf(')
  if (place.split('quotientOf(').length !== 3) throw new Error('Expected two coordinate divisions in measure.wgsl')
  const direct = term.replace('la[wg.y * 131072u + first + k]', 'la[job.aOff + p]')
  if (direct === term) throw new Error('Missing sampled luma in measure.wgsl')
  const plain = prefix + place.replaceAll('quotientOf(', 'div(') + open + direct + add.slice(add.indexOf('\n') + 1)
  const general = cut(code, 'fn aboutCentre(')[0] + measureReference
  const steps = [await pipeline(device, 'measure update', code, {}, 'step'), await pipeline(device, 'measure general update', general, {}, 'step')]
  const pipes = [await pipeline(device, 'kernel words measure', code, {}, 'sums'), await pipeline(device, 'kernel words measure plain', plain, {}, 'sums')] as const
  const w = 960, h = 540, n = w * h
  const next = generator(20261233)
  const { la, lb } = levelPair(next, w, h)
  const all = Array.from({ length: n }, (_, p) => p)
  const lists: Record<string, number[]> = {
    every: all.filter((p) => p % 31 === 0),
    bands: all.filter((p) => p % 3 === 0 && (p % w > 700 || (p % w) % 480 < 90)),
    row: all.slice(w * 200, w * 201),
    column: all.filter((p) => p % w === 77),
    far: [...all.slice(5000, 5900), n - 1],
    one: [4321],
    pivot: [4321],
    none: [],
    projective: all.filter((p) => p % 7 === 0),
    full: all.slice(0, 131071),
    last: all.slice(0, 131072),
  }
  const made: GPUBuffer[] = []
  const keep = (b: GPUBuffer) => { made.push(b); return b }
  const out = tally()
  try {
    const a = keep(storage(device, la)), b = keep(storage(device, lb))
    const weights = keep(storage(device, Float32Array.from({ length: 240 * 135 }, () => next() % 5 === 0 ? 0 : f32((next() % 1000) / 1000))))
    // The four pictures share their ranks, including the final partial block.
    const segments = await pipeline(device, 'measure segments', code, {}, 'rowCounts')
    const scan = await pipeline(device, 'measure scan', code, {}, 'scan')
    const gather = await pipeline(device, 'measure samples', code, {}, 'listRows')
    const length = 131072
    const pictures = [lb, la, la.slice().reverse(), lb.slice().reverse()]
    const third = keep(storage(device, pictures[2]!)), fourth = keep(storage(device, pictures[3]!))
    const selected = keep(storage(device, length * 4)), gathered = keep(storage(device, 4 * length * 4))
    const rows = keep(storage(device, (18 * h + 1) * 4)), head = keep(storage(device, 16))
    for (const cell of [4, 1, 2]) {
      const cols = w / cell, height = h / cell
      const grid = new Uint32Array(16)
      grid.set([w, h, 0, 4])
      grid.set([cell, cols], 12)
      const u = keep(uniform(device, grid))
      const flags = Uint32Array.from({ length: cols * height }, (_, i) =>
        Number(cell === 4 || (cell === 1 ? (i % 17 === 0 || i >= n - 19) : i >= cols * (height - 1))))
      const marks = keep(storage(device, flags))
      run(device, [
        [segments, [u, undefined, undefined, undefined, undefined, undefined, undefined, undefined, marks, rows], Math.ceil(height / 4)],
        [scan, [u, undefined, undefined, undefined, undefined, undefined, undefined, head, undefined, rows], 1],
        [gather, [u, b, undefined, selected, undefined, undefined, undefined, undefined, marks, rows,
          undefined, undefined, undefined, undefined, undefined, gathered, a, third, fourth], Math.ceil(h * 16 / 64)],
      ])
      const points = all.filter((p) => flags[Math.floor(p / w / cell) * cols + Math.floor((p % w) / cell)])
      const step = Math.max(1, Math.floor(points.length / 65536))
      const indices = Uint32Array.from(points.filter((_, i) => i % step === 0))
      compare(out, 'sample counts', await readAll(device, head, 12), Uint32Array.of(points.length, step, indices.length))
      compare(out, 'sample indices', await readAll(device, selected, indices.byteLength), indices)
      const expected = new Float32Array(4 * length)
      pictures.forEach((picture, j) => indices.forEach((p, i) => { expected[j * length + i] = picture[p]! }))
      if (cell === 4) compare(out, 'sampled luma', await readAll(device, gathered, expected.byteLength), expected)
      else {
        const got = new Float32Array(await readAll(device, gathered, expected.byteLength))
        for (const at of [0, length, 2 * length, 3 * length]) compare(out, 'partial sampled luma', got.slice(at, at + indices.length).buffer, expected.subarray(at, at + indices.length))
      }
    }
    const part = keep(uniform(device, new Uint32Array(4))), loss = keep(uniform(device, Float32Array.of(120, 0, 0, 0)))
    const c = [w / 2, 0, (w - 1) / 2, 0, w / 2, (h - 1) / 2, 0, 0, 1]
    const constants = keep(storage(device, Float32Array.of(...matrixWords(c), ...matrixWords(inverse(c)), ...dfWords(1e-6), ...dfWords(1e-12), w / 2)))
    for (const [name, list] of Object.entries(lists)) {
      const m = [1.0007, 0.0004, 1.73, -0.0004, 1.0007, 0.61, ...(name === 'projective' ? [0.00015, -0.00003] : [0, 0]), 1]
      const job = new DataView(new ArrayBuffer(80))
      ;[...m, 0.001, 90].forEach((v, i) => job.setFloat32(4 * i, v, true))
      ;[0, 240, 4].forEach((v, i) => job.setUint32(48 + 4 * i, v, true))
      const compact = keep(storage(device, Float32Array.from(list.length ? list : [0], (p) => la[p]!)))
      const jobs = keep(storage(device, new Uint8Array(job.buffer)))
      const chosen = keep(storage(device, Uint32Array.from(list.length ? list : [0]))), head = keep(storage(device, Uint32Array.of(list.length, 1, list.length, 0)))
      for (const model of [0, 1]) {
        const call = new DataView(new ArrayBuffer(64))
        ;[w, h, model, 1].forEach((v, i) => call.setUint32(4 * i, v, true))
        ;[(w - 1) / 2, (h - 1) / 2, 2 / w, 0, 1 / (w - 1), 1 / (h - 1), w - 1, h - 1].forEach((v, i) => call.setFloat32(16 + 4 * i, v, true))
        const u = keep(uniform(device, new Uint8Array(call.buffer)))
        const sums = pipes.map(() => keep(storage(device, 128 * 20 * 4)))
        run(device, pipes.map((pipe, i): Dispatch => [pipe, [u, i ? a : compact, b, chosen, jobs, weights, sums[i], head, undefined, undefined, undefined, undefined, undefined, undefined, part], 128]))
        const want = new Float32Array(await readAll(device, sums[1]!, 128 * 20 * 4))
        if (want.some((v) => v !== 0) !== list.length > 0) throw new Error(`${name}: the plain sums are not those of ${list.length} points`)
        const label = `${name} ${model ? 'similarity' : 'translation'}`
        compare(out, label, await readAll(device, sums[0]!, 128 * 20 * 4), want)
        if (name === 'pivot') {
          // A tie below the first diagonal requires swapping in the earlier of the two rows.
          want.fill(0)
          want.set(model
            ? [0.131, 1, -1, 0.014, -0.62, 3.034, -0.884, 0.2, 0.34, 5.132, 0.54, 0.1, 7.311, 1.45, 11.12]
            : [0.131, 1, -1, 3.034, -0.884, 5.132])
          want.set(model ? [0.01, 0.03, 0.07, 0.11, 0.13] : [0.01, 0.03, 0.07], 15)
          for (const sum of sums) device.queue.writeBuffer(sum, 0, want)
        }
        if (name === 'last') {
          want.fill(0, 0, 127 * 20)
          if (!want.some((v) => v !== 0)) throw new Error('Empty last block')
          for (const sum of sums) device.queue.writeBuffer(sum, 0, want)
        }
        const state = matrixWords(m, new Float32Array(20))
        state[18] = 0.001
        const states = steps.map(() => keep(storage(device, state)))
        const updated = steps.map(() => keep(storage(device, new Uint8Array(job.buffer))))
        run(device, steps.map((pipe, i): Dispatch => [pipe, [u, undefined, undefined, undefined, undefined, undefined,
          sums[i], i ? undefined : head, undefined, undefined, updated[i], states[i], constants, loss], 1]))
        for (const [tag, buffers] of [['state', states], ['job', updated]] as const) {
          compare(out, `${label} ${tag}`, await readAll(device, buffers[0]!, 80), new Uint32Array(await readAll(device, buffers[1]!, 80)))
        }
      }
    }
    return result(g, 'measure', out)
  } finally {
    for (const x of made) x.destroy()
  }
}

/** normal.wgsl alone (addTranslation, addSimilarity, writeNormal) in a kernel of its own: 512 blocks of 1,024 drawn
 * samples (x, y, u, v, w, r) a model, every eleventh weight 0, the sums of each block against the model */
const normalWords = async (g: Gpu, plant?: Plant) => {
  const { device } = g
  const code = [text('arithmetic.wgsl', plant), text('normal.wgsl', plant), `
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
const framePair = (next: () => number, dx = 3.25, dy = -1.5) => {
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
  const proof = new Uint32Array(POINTS)
  for (const [r0, r1] of bandsOf) M.energies(inputs(ranges), alive, r0, r1, energy, table, proof)
  const counts = new Uint32Array(16), mask = new Uint32Array(POINTS), cells = new Uint32Array(kept.length * 32400)
  let winners = 0
  for (const [r0, r1] of bandsOf) winners += M.decisive(inputs(around), alive, kept, r0, r1, energy, counts, mask, cells)
  const gainCounts = new Uint32Array(16), rb = new Uint32Array(POINTS)
  for (const [r0, r1] of bandsOf) {
    M.gains(inputs(ranges), r0, r1, gainCounts)
    M.rbest(inputs(ranges), r0, r1, rb)
  }
  const ok = M.okKeys(rb, f32(3 * tau))
  return { fa, fb, fullB, cands, tau, xs, alive, kept, bandsOf, ranges, around, aroundFull, energy, table, proof, counts, winners, mask, cells, gainCounts, rb, ok, ranks: M.ranks(ok.count),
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
const pairsWords = async (g: Gpu, plant?: Plant) => {
  const { device } = g
  const m = (pairsModel ??= makePairsModel())
  const code = [text('arithmetic.wgsl', plant), text('interval.wgsl', plant), text('pairs.wgsl', plant)].join('\n')
  const entry = (e: string, constants: Record<string, number> = {}) => pipeline(device, `kernel words pairs ${e} ${JSON.stringify(constants)}`, code, constants, e)
  const prepRangeP = await entry('prepRange'), prepAroundP = await entry('prepAround'), prepFullP = await entry('prepAround', { FULL_LUMA: 1 })
  const energiesP = await entry('energies'), directP = await entry('energies', { DIRECT_RANGE: 1 })
  const decisiveP = await entry('decisive'), rbestP = await entry('rbest')
  const okKeysP = await entry('okKeys'), ranksP = await entry('ranks')
  const made: GPUBuffer[] = []
  const keep = <T extends GPUBuffer>(b: T) => { made.push(b); return b }
  const out = tally()
  try {
    const faB = keep(storage(device, m.fa)), fbB = keep(storage(device, m.fb)), fullB = keep(storage(device, m.fullB)), xsB = keep(storage(device, m.xs))
    const u0 = keep(uniform(device, pairData(m.tau, 5, 0, false)))
    const ranges = keep(storage(device, W * H * 4)), around = keep(storage(device, W * H * 4)), aroundFull = keep(storage(device, W * H * 4))
    run(device, [
      [prepRangeP, [u0, undefined, fbB, undefined, undefined, ranges], W / 32, Math.ceil(H / 16)],
      [prepAroundP, [u0, undefined, fbB, undefined, undefined, around], W / 32, Math.ceil(H / 16)],
      [prepFullP, [u0, undefined, fullB, undefined, undefined, aroundFull], W / 32, Math.ceil(H / 16)],
    ])
    compare(out, 'prepRange', await readAll(device, ranges, W * H * 4), m.ranges)
    compare(out, 'prepAround', await readAll(device, around, W * H * 4), m.around.subarray(W * H))
    compare(out, 'prepAround full', await readAll(device, aroundFull, W * H * 4), m.aroundFull.subarray(W * H))
    // energies and decisive, in the two bands
    const candsB = keep(storage(device, candsBytes(m.cands, m.kept, m.alive)))
    const energy = keep(storage(device, 5 * 32400 * 4)), table = keep(storage(device, 4 << 5))
    const mask = keep(storage(device, new Uint32Array(POINTS).fill(0xffffffff)))
    const span = Math.floor(256 / 5)
    run(device, m.bandsOf.map((band): Dispatch => [energiesP, [keep(uniform(device, pairData(m.tau, 5, 0, false, band))), faB, fbB, xsB, candsB, ranges, energy, table, mask],
      Math.ceil((band[1] - band[0]) * 240 / span)]))
    compare(out, 'energies', await readAll(device, energy, 5 * 32400 * 4), m.energy)
    compare(out, 'energies table', await readAll(device, table, 4 << 5), m.table)
    compare(out, 'matches before pruning', await readAll(device, mask, POINTS * 4), m.proof)
    const sup = keep(storage(device, 64)), cells = keep(storage(device, 3 * 32400 * 4))
    run(device, m.bandsOf.map((band): Dispatch => [decisiveP, [keep(uniform(device, pairData(m.tau, 5, 3, true, band))), undefined, undefined, xsB, candsB, around, energy, sup, mask, cells],
      60, band[1] - band[0]]))
    compare(out, 'decisive counts', await readAll(device, sup, 64), m.counts)
    compare(out, 'decisive mask', await readAll(device, mask, POINTS * 4), m.mask.map((v, i) => m.proof[i]! | ((32 - Math.clz32(v)) << 28)))
    compare(out, 'decisive cells', await readAll(device, cells, 3 * 32400 * 4), m.cells)
    // Keep only the previous identity data, with stale winner bits in the mask.
    // A new pass must rebuild the other slots, including the last partial group.
    const nextTable = keep(storage(device, 4 << 5))
    device.queue.writeBuffer(energy, 32400 * 4, new Float32Array(4 * 32400).fill(-1))
    device.queue.writeBuffer(mask, 0, m.proof.map((word) => (word & 1) | 0xf0000000))
    run(device, m.bandsOf.map((band): Dispatch => [energiesP, [keep(uniform(device, pairData(m.tau, 5, 0, false, band, true))),
      faB, fbB, xsB, candsB, ranges, energy, nextTable, mask], Math.ceil((band[1] - band[0]) * 240 / span)]))
    compare(out, 'energies after reuse', await readAll(device, energy, 5 * 32400 * 4), m.energy)
    compare(out, 'table after reuse', await readAll(device, nextTable, 4 << 5), m.table)
    compare(out, 'matches after reuse', await readAll(device, mask, POINTS * 4), m.proof)
    // A single moving candidate left after pruning. Compare direct reads with the
    // prepared pass, including the last partial workgroup and stale winner bits.
    for (const other of [1, 3]) {
      const two = keep(storage(device, candsBytes(m.cands, [], [0, other])))
      const score = async (reuse: boolean) => {
        const histogram = keep(storage(device, 16))
        run(device, m.bandsOf.map((band): Dispatch => [reuse ? directP : energiesP, [keep(uniform(device, pairData(m.tau, 2, 0, false, band, reuse))),
          faB, fbB, xsB, two, ranges, energy, histogram, mask], Math.ceil((band[1] - band[0]) * 240 / (reuse ? 256 : 128))]))
        return [await readAll(device, energy, 2 * 32400 * 4), await readAll(device, histogram, 16), await readAll(device, mask, POINTS * 4)]
      }
      const prepared = await score(false)
      device.queue.writeBuffer(energy, 32400 * 4, new Float32Array(32400).fill(-1))
      device.queue.writeBuffer(mask, 0, m.proof.map((word) => (word & 1) | 0xfffffffe))
      device.queue.writeBuffer(ranges, 0, new Uint32Array(W * H))
      const direct = await score(true)
      device.queue.writeBuffer(ranges, 0, m.ranges)
      for (const [i, part] of ['energy', 'table', 'matches'].entries()) {
        compare(out, `direct ${other} ${part}`, direct[i]!, new Uint32Array(prepared[i]!))
      }
    }
    // decisive on the made-up means whose cells' sums of squares lie on told (review K1)
    const e = m.edge
    const eXs = keep(storage(device, e.xs)), eCands = keep(storage(device, candsBytes(e.cands, e.kept, e.alive)))
    const eAround = keep(storage(device, e.around.subarray(W * H))), eEnergy = keep(storage(device, e.energy))
    const eSup = keep(storage(device, 64)), eMask = keep(storage(device, new Uint32Array(POINTS).fill(3 | (3 << 13)))), eCells = keep(storage(device, 2 * 32400 * 4))
    run(device, m.bandsOf.map((band): Dispatch => [decisiveP, [keep(uniform(device, pairData(m.tau, 2, 2, true, band))), undefined, undefined, eXs, eCands, eAround, eEnergy, eSup, eMask, eCells],
      60, band[1] - band[0]]))
    compare(out, 'decisive edge counts', await readAll(device, eSup, 64), e.counts)
    compare(out, 'decisive edge mask', await readAll(device, eMask, POINTS * 4), e.mask.map((v) => 3 | (3 << 13) | ((32 - Math.clz32(v)) << 28)))
    compare(out, 'decisive edge cells', await readAll(device, eCells, 2 * 32400 * 4), e.cells)
    // Give the identity a visible brightness advantage over both other
    // candidates. Neither a tie nor exactly twice the minimum can elect it.
    const slots = [0, 1, 2]
    const tied = keep(storage(device, candsBytes([...e.cands, e.cands[1]!], slots, slots)))
    const scores = new Float32Array(3 * 32400).fill(3)
    scores.fill(1, 0, 240)
    const bits = 7 | (7 << 13)
    const proof = new Uint32Array(4 * 960).fill(bits)
    const owners = new Uint32Array(proof)
    for (let k = 0; k < 240; k++) {
      scores[32400 + k] = [1, 2, P.ofBits(P.bitsOf(2) + 1)][k % 3]!
      if (k % 3 === 2) for (let i = 0; i < 4; i++) owners.fill(bits | (1 << 28), i * 960 + 4 * k, i * 960 + 4 * k + 4)
    }
    const field = new Float32Array(8 * W)
    for (let y = 1; y < 8; y += 2) for (let x = 1; x < W; x += 2) field[y * W + x] = 1
    device.queue.writeBuffer(eAround, 0, field)
    device.queue.writeBuffer(eMask, 0, proof)
    const winners = keep(storage(device, 64))
    run(device, [[decisiveP, [keep(uniform(device, pairData(m.tau, 3, 3, false, [0, 1]))), undefined, undefined,
      eXs, tied, eAround, keep(storage(device, scores)), winners, eMask, eCells], 60, 1]])
    compare(out, 'decisive thresholds', await readAll(device, eMask, proof.byteLength), owners)
    compare(out, 'decisive winners', await readAll(device, winners, 12), Uint32Array.of(80 * 16, 0, 0))
    // the noise's gains and rbest in the bands, then okKeys and ranks
    const gainsB = keep(storage(device, 64)), rb = keep(storage(device, POINTS * 4))
    run(device, m.bandsOf.map((band): Dispatch => {
      const u = keep(uniform(device, pairData(m.tau, 5, 0, false, band)))
      return [rbestP, [u, faB, undefined, xsB, candsB, ranges, undefined, gainsB, rb], 15, Math.ceil((band[1] - band[0]) / 16)]
    }))
    compare(out, 'gains', await readAll(device, gainsB, 64), m.gainCounts)
    compare(out, 'rbest', await readAll(device, rb, POINTS * 4), m.rb)
    const count = keep(storage(device, 16)), keys = keep(storage(device, POINTS * 4)), state = keep(storage(device, 32))
    run(device, [[okKeysP, [u0, undefined, undefined, undefined, undefined, undefined, undefined, count, rb, undefined, keys], 15, 34],
      [ranksP, [undefined, undefined, undefined, undefined, undefined, undefined, undefined, count, undefined, undefined, undefined, state], 1]])
    compare(out, 'okKeys', await readAll(device, keys, POINTS * 4), m.ok.keys)
    compare(out, 'okKeys count', await readAll(device, count, 4), Uint32Array.of(m.ok.count))
    const st = new Uint32Array(await readAll(device, state, 32))
    compare(out, 'ranks', Uint32Array.of(st[1]!, st[5]!).buffer, Uint32Array.from(m.ranks))
    await quantileWords(device, out, moduleOf('select.wgsl', plant), ranksP)
    return result(g, 'pairs', out, { decisive: Array.from(m.counts.subarray(0, 3)), winners: m.winners, gains: Array.from(m.gainCounts.subarray(0, 5)), ok: m.ok.count,
      edge: { hit: e.hit, reversed: e.reversed, fused: e.fused, winners: e.winners, decisive: Array.from(e.counts.subarray(0, 2)) },
      mix4: await mix4Against(g, plant) })
  } finally {
    for (const b of made) b.destroy()
  }
}

// 0.995f * 400 is just above 398. Force ranks 398 and 399 to split at
// each byte, then tie. Reuse the histograms between lists as playback does.
const quantileWords = async (device: GPUDevice, out: Tally, code: string, ranks: GPUComputePipeline) => {
  const histogram = await pipeline(device, 'paired histogram', code, {}, 'histogram')
  const choose = await pipeline(device, 'paired choice', code, {}, 'choose')
  const values = new Uint32Array(401).fill(0x3a800000)
  const count = storage(device, Uint32Array.of(values.length, 0, 0, 0))
  const keys = storage(device, values.byteLength), hist = storage(device, 2 * 256 * 4), state = storage(device, 32)
  const rounds = [24, 16, 8, 0].map((shift) => uniform(device, Uint32Array.of(values.length, 0, shift, 1)))
  try {
    for (const high of [0x3c9c42a1, 0x3b841837, 0x3b800153, 0x3b800001, 0x3b800000]) {
      values.set([0x3b800000, high, 0x3cc00000], 398)
      device.queue.writeBuffer(keys, 0, values)
      run(device, [
        [ranks, [undefined, undefined, undefined, undefined, undefined, undefined, undefined, count, undefined, undefined, undefined, state], 1],
        ...rounds.flatMap((r): Dispatch[] => [[histogram, [keys, r, hist, state], 64, 2], [choose, [undefined, r, hist, state], 2]]),
      ])
      const words = new Uint32Array(await readAll(device, state, 32))
      compare(out, 'quantile', Uint32Array.of(words[0]!, words[4]!).buffer, values.subarray(398, 400))
    }
  } finally {
    for (const b of [count, keys, hist, state, ...rounds]) b.destroy()
  }
}

/** mix4 (the old function, its true fma, kept for the other callers) against mix4P in one kernel, on 2^20 drawn places and
 * corners: on a card whose fma is a true fma they are the same bits */
const mix4Against = async (g: Gpu, plant?: Plant) => {
  const { device } = g
  const code = text('arithmetic.wgsl', plant) + `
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
    const energies = new Float32Array(POINTS / 16)
    return { a: a!, b: b!, r0: r.r0, over: r.over, energies, bound: M.identityBound(r.r0, f32(tau), f32(tau * tau), f32(1 / tau), energies) }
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
  const energies = new Float32Array(POINTS / 16)
  return { r0, hit, energies, bound: M.identityBound(r0, t, tt, inv, energies) }
}
const identityWords = async (g: Gpu, plant?: Plant) => {
  const { device } = g
  const model = (identityModel ??= makeIdentityModel()), ms = model.pairs
  const code = [text('arithmetic.wgsl', plant), text('interval.wgsl', plant), text('identity.wgsl', plant)].join('\n')
  const residuals = await pipeline(device, 'kernel words identity residuals', code, {}, 'residuals')
  const reading = await pipeline(device, 'kernel words identity reading', code, {}, 'reading')
  const bound = await pipeline(device, 'kernel words identity bound', code, {}, 'bound')
  const check = await pipeline(device, 'kernel words identity cells', code + `
@group(0) @binding(7) var<storage, read_write> cells: array<f32>;
@compute @workgroup_size(64, 4)
fn check(@builtin(global_invocation_id) g: vec3u, @builtin(local_invocation_index) li: u32, @builtin(workgroup_id) w: vec3u) {
  let energy = countCells(r0[g.y * PW + g.x], li);
  if (li < 16u) { cells[w.y * 240u + w.x * 16u + li] = energy; }
}`, {}, 'check')
  const xs = storage(device, pairsModel!.xs), r0 = storage(device, POINTS * 4)
  const picks = storage(device, 16), fails = storage(device, 16), bs = storage(device, 16)
  const energies = storage(device, POINTS / 4), extra = storage(device, 16)
  const out = tally()
  try {
    for (const [q, m] of ms.entries()) {
      const a = storage(device, m.a), b = storage(device, m.b), p = uniform(device, boundData(3 / 255, q))
      run(device, [
        [residuals, [a, b, p, xs, undefined, undefined, r0], 15, 135],
        [reading, [a, b, p, xs, picks], 15, 135],
        [bound, [a, b, p, xs, bs, fails], 15, 135],
      ])
      compare(out, `reading ${q}`, await readAll(device, r0, POINTS * 4), m.r0)
      for (const x of [a, b, p]) x.destroy()
    }
    for (const [q, m] of [...ms, model.edge].entries()) {
      const input = storage(device, m.r0), p = uniform(device, boundData(3 / 255, q))
      run(device, [[check, [undefined, undefined, p, undefined, extra, fails, input, energies], 15, 135]])
      compare(out, `identity energy ${q}`, await readAll(device, energies, energies.size), m.energies)
      input.destroy()
      p.destroy()
    }
    compare(out, 'reading counts', await readAll(device, picks, 8), Uint32Array.from(ms.map((m) => m.over)))
    compare(out, 'bound counts', await readAll(device, bs, 8), Uint32Array.from(ms.map((m) => m.bound)))
    compare(out, 'failures', await readAll(device, fails, 8), Uint32Array.from(ms.map((m) => 2 * m.over)))
    compare(out, 'cell counts', await readAll(device, extra, 12), Uint32Array.from([...ms, model.edge].map((m) => m.bound)))
    return result(g, 'identity', out, { over: ms.map((m) => m.over), bound: [...ms.map((m) => m.bound), model.edge.bound], edgeHit: model.edge.hit })
  } finally {
    for (const x of [xs, r0, picks, fails, bs, energies, extra]) x.destroy()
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
const barrierWords = async (g: Gpu, plant?: Plant) => {
  const { device } = g
  const code = text('arithmetic.wgsl', plant) + '\n' + BARRIER_WGSL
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

const WORDS = { fft: fftWords, peaks: peaksWords, maps: mapsWords, luma: lumaWords, align: alignWords, normal: normalWords, measure: measureWords, pairs: pairsWords, identity: identityWords, barrier: barrierWords }
export type Kernel = keyof typeof WORDS

/** a pinned kernel's words on `power`'s card against the model (a planted fault in one source, a test's question) */
export const kernelWords = async (power: Power, kernel: Kernel, plant?: Plant) => {
  const g = await gpu(power)
  return scoped(g.device, `kernel words ${kernel}`, () => WORDS[kernel](g, plant))
}

/** a module in which every read of the storage arrays `arrays` and every call of the function `called` adds one to a counter */
const counting = (code: string, arrays: string[], called?: string) => {
  const reads = (text: string, name: string) => {
    let out = '', at = 0
    for (const m of text.matchAll(new RegExp(`\\b${name}\\[`, 'g'))) {
      const from = m.index + m[0].length
      let to = from
      for (let depth = 1; depth; to++) depth += text[to] === '[' ? 1 : text[to] === ']' ? -1 : 0
      out += `${text.slice(at, from)}counted(${text.slice(from, to - 1)})]`
      at = to
    }
    return out + text.slice(at)
  }
  const patched = arrays.reduce(reads, code)
  const body = called && new RegExp(`fn ${called}\\([^)]*\\) -> \\w+ \\{`)
  if (body && !body.test(patched)) throw new Error(`no function ${called}`)
  return `${body ? patched.replace(body, (head) => `${head} atomicAdd(&tallied, 1u);`) : patched}
@group(0) @binding(19) var<storage, read_write> tallied: atomic<u32>;
fn counted(i: u32) -> u32 { atomicAdd(&tallied, 1u); return i; }`
}

/** How often some kernels go to memory, or make a place, for each point of their output: the high pass of a half
 * frame, the greatest points of four peaks and of one, a region carried by a matrix that keeps rows and columns apart
 * and by one that does not, the cut finder's small frame and peaks, the drag check's tops and texture count, planar input and live mask windows. */
export const kernelReads = async (power: Power) => {
  const g = await gpu(power)
  const { device } = g
  return scoped(device, 'kernel reads', async () => {
    const made: GPUBuffer[] = []
    const keep = (b: GPUBuffer) => { made.push(b); return b }
    const count = async (code: string, entry: string, resources: Dispatch[1], points: number, x: number, y: number, constants: Record<string, number> = {}) => {
      const tallied = keep(storage(device, 4)), all = [...resources]
      all[19] = tallied
      run(device, [[await pipeline(device, `kernel reads ${entry}`, code, constants, entry), all, x, y]])
      return new Uint32Array(await readAll(device, tallied, 4))[0]! / points
    }
    const zoomReads = async () => {
      const width = 29, height = 21, size = 4 * width * height
      const next = generator(20261229)
      const input = keep(storage(device, Float32Array.from({ length: size }, () => drawn(next, -12, -2))))
      const output = keep(storage(device, size * 4))
      const weights = zoomWeights(), table = new Float32Array(256 + weights.length)
      table.set(weights, 256)
      const fields: Dispatch[1] = []
      fields[1] = keep(storage(device, table))
      fields[5] = input
      fields[6] = output
      const dimensions = { W: width, H: height }
      const direct = await pipeline(device, 'direct zoom', renderShader + `
@compute @workgroup_size(16, 16)
fn directCheck(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= W || g.y >= H) { return; }
  let q = kernelOf(plan.lead, i32(g.x), i32(g.y));
  var acc = vec3f(0.0);
  for (var k = 0; k < 8; k++) {
    var v: array<vec3f, 8>;
    for (var j = 0; j < 8; j++) { v[j] = prod3(pic(q.bx + j - 3, q.by + k - 3), q.wx[j], plan.zero); }
    acc = sum3(acc, prod3(sum8(v, plan.zero), q.wy[k], plan.zero), plan.zero);
  }
  dst[g.y * W + g.x] = vec4f(acc, 0.0);
}`, dimensions, 'directCheck')
      const results = []
      for (const [scale, turn] of [[1.01, 0], [1.25, 0], [1, 0.25]] as const) {
        const data = new ArrayBuffer(16384)
        writeMove(new Uint32Array(data), new Float32Array(data), new Int32Array(data), 8,
          moveOf([scale, -turn, 0.0625, turn, 1, -0.375, 0, 0, 1]))
        fields[3] = keep(storage(device, new Uint32Array(data)))
        run(device, [[direct, fields, 2, 2]])
        const want = new Uint32Array(await readAll(device, output, size * 4))
        device.queue.writeBuffer(output, 0, new Uint32Array(size))
        const reads = await count(counting(renderShader, [], 'pic'), 'zoom', fields, 1, 2, 2, dimensions)
        const got = new Uint32Array(await readAll(device, output, size * 4))
        results.push({ reads, different: want.filter((v, i) => v !== got[i]).length, active: want.some(v => v > 0) })
      }
      return results
    }
    const planeReads = async (ten: number) => {
      const width = 64, height = 8, pixels = width * height
      const code = counting(moduleOf('i420.wgsl'), ['planes'])
      const data = keep(storage(device, pixels * 3 * (ten ? 2 : 1) / 2))
      const row = keep(uniform(device, lumaParams(BT709, true)))
      const small = keep(storage(device, pixels / 16 * 6)), slot = keep(uniform(device, new Uint32Array(4)))
      const frame = keep(storage(device, pixels * 4))
      const block = pixels / 8
      const constants = { W: width, H: height, TEN: ten }
      const cut = await count(code, 'cutScan', [data, small, row, frame, slot], block, 1, 1, constants)
      const output = keep(storage(device, pixels * 4))
      const link = await count(code, 'linkLuma', [data, undefined, row, output], block, 2, 1, constants)
      const restored = await count(code, 'linkLuma', [frame, undefined, row, output], block, 2, 1, constants)
      return { cut, link, restored }
    }
    const patchReads = async () => {
      const width = 48, height = 35, rows = 28
      const data = new Uint32Array(width * height).fill(4)
      // Include the top and bottom rows outside the band and both end columns.
      data[0] = 1
      data[width - 1] = data[2 * width - 1] = 2
      data.fill(8, 34 * width, 34 * width + 3)
      data.fill(16, 2 * width + 14, 2 * width + 18)
      data.fill(32, 33 * width + 29, 33 * width + 34)
      for (let y = 15; y < 19; y++) data.fill(64, y * width + 22, y * width + 26)
      const params = new Uint32Array(16)
      params.set([5, rows])
      const fields: Dispatch[1] = []
      fields[11] = keep(storage(device, data))
      const output = fields[12] = keep(storage(device, RESULT_WORDS * 4))
      fields[14] = keep(uniform(device, params))
      const source = [renderShader, shiftWgsl, gateWgsl].join('\n')
      const reads = await count(counting(source, ['mask', 'fourMasks']), 'gatePatches', fields, 1, 3, 2, { W: width, H: height, BOXED })
      const r = new Uint32Array(await readAll(device, output, RESULT_WORDS * 4))
      return { reads, most: [...r.subarray(MOST, MOST + 7)], depth: r[BLOCK_DEPTH], rows: [r[DONE + 1], r[DONE + 2], r[BLOCK_DONE]] }
    }
    const shiftReads = async () => {
      // Equal colours make the lead residual zero. Only the shared 23 by 23 input needs the neighbour.
      const image = device.createTexture({ size: [W, H, 1], format: 'rgba16uint', usage: GPUTextureUsage.TEXTURE_BINDING })
      try {
        const params = new Uint32Array(16)
        new Float32Array(params.buffer).set([0.01, 0.02, 0.04])
        params[6] = 16
        params[7] = 4
        const fields: Dispatch[1] = []
        fields[0] = keep(uniform(device, params))
        fields[1] = keep(storage(device, 16))
        fields[4] = keep(storage(device, identityRecord()))
        fields[5] = keep(storage(device, 16 * W * 16))
        fields[7] = keep(storage(device, 16 * W * 16))
        fields[14] = keep(storage(device, 16 * W * 4))
        fields[16] = image.createView({ dimension: '2d-array' })
        const result = fields[17] = keep(storage(device, 16))
        const reads = await count(counting(holdsShader, [], 'codeC'), 'holdsShift', fields, 1, 1, 1, { TAB: 0, UNIT16: 1 / 65535, HOLDS: 0, TAG: 0 })
        const [rows, samples] = new Uint32Array(await readAll(device, result, 16))
        return { reads, rows, samples }
      } finally { image.destroy() }
    }
    try {
      const next = generator(20261228)
      const map = keep(storage(device, Float32Array.from({ length: 540 * 960 }, () => drawn(next, -12, -2)))), out = keep(storage(device, 540 * 960 * 4))
      const maps = counting(moduleOf('maps.wgsl'), ['src', 'fours']), peaks = counting(moduleOf('peaks.wgsl'), ['surface', 'fours'])
      const highpass = await count(maps, 'highpass', [undefined, map, out, keep(uniform(device, sizeData(960, 540)))], 540 * 960, 60, 34)
      const item = keep(storage(device, new Uint32Array(4))), best = keep(storage(device, 254 * 4 * 8))
      const tiles = (h: number, w: number, n: number) => count(peaks, 'tiles', [keep(uniform(device, peaksData(h, w, n))), item, map, best], h * w, Math.ceil(h * w / 2048), 1)
      const carried = (m: number[]) => {
        const params = new DataView(new ArrayBuffer(48))
        return count(counting(moduleOf('vote.wgsl'), [], 'project'), 'carry',
          [keep(uniform(device, new Uint8Array(params.buffer))), undefined, undefined, keep(storage(device, matrixWords(m))), map, undefined, undefined, undefined, out], 32400, 15, 9)
      }
      const code = [text('arithmetic.wgsl'), text('interval.wgsl'), text('identity.wgsl')].join('\n')
      const image = keep(storage(device, W * H * 2)), xs = keep(storage(device, new Float32Array([...positions(W), ...positions(H)])))
      const interval = await count(counting(code, [], 'lumaB'), 'reading',
        [image, image, keep(uniform(device, boundData(3 / 255, 0))), xs, keep(storage(device, 16))], 256, 1, 1)
      const cuts = counting(moduleOf('small.wgsl'), ['pairs', 'surface']), none = keep(uniform(device, new Uint8Array(128)))
      const dragCode = [moduleOf('fft.wgsl'), text('drag.wgsl')].join('\n')
      const drag = counting(dragCode, ['fours'])
      const tops = await count(drag, 'dragTops', [undefined, undefined, undefined, undefined, undefined, undefined, undefined, undefined, undefined, undefined, undefined, undefined,
        keep(uniform(device, new Uint8Array(64))), undefined, undefined, map, keep(storage(device, GROUP * 256 * 3 * 8)),
        keep(storage(device, RECORD * 4)), keep(storage(device, CALL_WORDS * 4))], TILE * TILE, 8, 8, { N: TILE, GROUP })
      // Three overlapping tiles qualify on the first strip, never, and on the last pixel.
      const detail = new Float32Array(W * TILE).fill(0.5)
      for (let i = 0; i < TEXTURED_PIXELS; i++) {
        const at = Math.floor(i / STRIDE) * W + i % STRIDE
        detail[at] = 1
        if (i + 1 < TEXTURED_PIXELS) detail[TILE + at] = -1
      }
      detail[(TILE - 1) * W + 2 * TILE - 1] = 1
      const params = new Float32Array(16)
      params[7] = 0.5
      params[9] = TEXTURED
      const fields: GPUBuffer[] = []
      fields[12] = keep(uniform(device, params))
      fields[13] = keep(storage(device, detail))
      fields[17] = keep(storage(device, new Uint32Array(3 * RECORD).fill(1)))
      fields[18] = keep(storage(device, CALL_WORDS * 4))
      const texture = await count(counting(dragCode, ['detail4']), 'dragTexture', fields, 1, 3, 1, { N: TILE, GROUP })
      const marks = new Uint32Array(await readAll(device, fields[17], 3 * RECORD * 4))
      const textureTiles = [0, 1, 2].map(i => marks[i * RECORD + R.count])
      const tilt = new Uint32Array(RECORD)
      tilt[R.index] = 8 * TILE
      fields[15] = keep(storage(device, TILE * TILE * 4))
      fields[16] = keep(storage(device, TILE * 3 * 8))
      fields[17] = keep(storage(device, tilt))
      const direction = await count(counting(dragCode, ['detail', 'detail4']), 'dragSpan', fields, 1, 16, 1, { N: TILE, GROUP })
      const small = await count(cuts, 'smallFull', [none, keep(storage(device, 194400 * 4)), undefined, undefined, keep(storage(device, 1920 * 1080 * 8))], 480 * 270, 15, 17)
      const offered = [none, undefined, undefined, undefined, undefined, undefined, undefined, map, keep(storage(device, 456 * 4))]
      return { interval, highpass, small, tops, texture, textureTiles, direction, planes: [await planeReads(0), await planeReads(1)],
        patch: await patchReads(), shift: await shiftReads(), zoom: await zoomReads(),
        peaks: await count(cuts, 'peaks', offered, 240 * 135, 1, 1), four: await tiles(135, 960, 4), one: await tiles(270, 480, 1),
        apart: await carried([1.01, 0, -0.4, 0, 1.01, 0.3, 0, 0, 1]), turned: await carried([1, 0.01, -0.4, -0.01, 1, 0.3, 0, 0, 1]), uncaptured: [...g.uncaptured] }
    } finally {
      for (const b of made) b.destroy()
    }
  })
}
