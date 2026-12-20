import { afterAll, expect, it } from 'vite-plus/test'

import type { Costs } from '../src/gate/card.ts'
import type { Shot } from '../src/gate/follows.ts'
import type { Plan } from '../src/render/host.ts'
import type { Seed } from '../src/seeds/host.ts'
import type { Submitter } from '../src/submit.ts'

import { cutsOn } from '../src/analyse/cuts-gpu.ts'
import { storage } from '../src/device.ts'
import { BLOCK_DONE, callWordsAt, DETAIL, DONE, gateOn, RESULT_WORDS, RESULTS } from '../src/gate/card.ts'
import { CALL_PASSES, CALL_RAN, DETAIL_ROWS, GROUP } from '../src/gate/drag.ts'
import { H, POINTS, W } from '../src/host.ts'
import { cardOn } from '../src/link/card.ts'
import { exactOf } from '../src/link/exact.ts'
import { alignOn as alignLinks } from '../src/link/measure.ts'
import { tracksOn } from '../src/link/tracks.ts'
import { alignOn as alignSeeds } from '../src/seeds/align.ts'
import { IDENTITY_MATRIX, translation as translationOf } from '../src/seeds/host.ts'
import { matrixOf } from '../src/record/track.ts'
import { pacer } from '../src/pace.ts'
import { engine } from '../src/render/index.ts'
import { scout } from '../src/scout/index.ts'
import { seedsOn } from '../src/seeds/index.ts'
import { submitter, tally } from '../src/submit.ts'
import { BT709, lumaParams } from '../src/source/host.ts'
import { transformOn } from '../src/seeds/transform.ts'
import i420 from '../src/wgsl/i420.wgsl?raw'
import luma32 from '../src/wgsl/luma32.wgsl?raw'
import maps from '../src/wgsl/maps.wgsl?raw'
import { translation } from './render/plans.ts'
import { encode, recorder } from './render/recorder.ts'

// (pin1 step 3, the review's K3) The named functions take the zero from a uniform the host writes. The kernel words
// (tests/kernels.gpu.test.ts) build their own uniforms, so they cannot see what the library writes: here every bind
// group the library makes for a pinned kernel is read back, and the four bytes at the offset of the `zero` field of the
// struct the module declares at that binding must be 0x00000000 (-0 sets the sign of every result the barrier gives).

const SIZES: Record<string, [number, number]> = { f32: [4, 4], u32: [4, 4], i32: [4, 4], vec2f: [8, 8], vec2u: [8, 8], vec3f: [12, 16],
  vec3u: [12, 16], vec4f: [16, 16], vec4u: [16, 16] }

/** binding -> the byte offset of `zero` in the struct of that uniform, for every uniform of the module that has one */
const zeroOffsets = (code: string) => {
  const text = code.replace(/\/\/[^\n]*/g, '')
  const structs = new Map<string, string>()
  for (const m of text.matchAll(/struct\s+(\w+)\s*\{([^}]*)\}/g)) structs.set(m[1]!, m[2]!)
  const out = new Map<number, number>()
  for (const m of text.matchAll(/@group\(0\)\s*@binding\((\d+)\)\s*var<uniform>\s*\w+\s*:\s*(\w+)/g)) {
    const body = structs.get(m[2]!)
    if (!body) continue
    let at = 0
    for (const field of body.split(',').map((f) => f.trim()).filter(Boolean)) {
      const [name, type] = field.split(':').map((s) => s.trim()) as [string, string]
      const size = SIZES[type]
      if (!size) throw new Error(`a field of type ${type} in struct ${m[2]}: add its size`)
      at = Math.ceil(at / size[1]) * size[1]
      if (name === 'zero') {
        out.set(Number(m[1]), at)
        break
      }
      at += size[0]
    }
  }
  return out
}

// (pin1 step 5, step 4's review K3) A new buffer is zero-filled, so a zero the host never wrote reads +0 too. The bytes
// of every ArrayBuffer set through a DataView setter are kept here, and a zero read at a bind group says whether its
// four bytes were set so (`set`): a uniform the host makes as a DataView must set its zero, not leave it.
const setThrough = new WeakMap<ArrayBufferLike, Uint8Array>()
const SETTERS = { setFloat32: 4, setUint32: 4, setInt32: 4, setFloat64: 8, setUint16: 2, setInt16: 2, setUint8: 1, setInt8: 1, setBigUint64: 8, setBigInt64: 8 } as const
const proto = DataView.prototype as unknown as Record<string, (this: DataView, at: number, ...rest: unknown[]) => void>
const ownSetters = Object.fromEntries(Object.keys(SETTERS).map((k) => [k, proto[k]!]))
for (const [name, n] of Object.entries(SETTERS)) {
  proto[name] = function (this: DataView, at: number, ...rest: unknown[]) {
    let mask = setThrough.get(this.buffer)
    if (!mask) setThrough.set(this.buffer, mask = new Uint8Array(this.buffer.byteLength))
    mask.fill(1, this.byteOffset + at, this.byteOffset + at + n)
    return ownSetters[name]!.call(this, at, ...rest)
  }
}
afterAll(() => { for (const [name, own] of Object.entries(ownSetters)) proto[name] = own })

/** a made-up card that keeps the bytes written to each buffer and reads, at each bind group made, the zero the bound
 * pipeline's module declares, and whether the host set it through a DataView */
const watched = (o: Parameters<typeof recorder>[0] = {}) => {
  const r = recorder(o)
  const device = r.device as unknown as GPUDevice
  const bytes = new Map<unknown, Uint8Array>()
  const setBytes = new Map<unknown, Uint8Array>()
  const codeOf = new Map<unknown, string>()
  const layoutOf = new Map<unknown, { label: string, code: string }>()
  const zeros: { label: string, binding: number, bits: number, set: boolean }[] = []
  const pipes: { code: string, constants: Record<string, GPUPipelineConstantValue> }[] = []
  const q = device.queue as unknown as { writeBuffer: (b: GPUBuffer, at: number, data: BufferSource, offset?: number, size?: number) => void }
  const write = q.writeBuffer
  q.writeBuffer = (b, at, data, offset = 0, size) => {
    const per = ArrayBuffer.isView(data) ? (data as unknown as { BYTES_PER_ELEMENT?: number }).BYTES_PER_ELEMENT ?? 1 : 1
    const source = ArrayBuffer.isView(data) ? data.buffer : data
    const from = ArrayBuffer.isView(data) ? data.byteOffset + offset * per : offset
    const length = ArrayBuffer.isView(data) ? (size ?? data.byteLength / per - offset) * per : size ?? data.byteLength - offset
    if (!bytes.has(b)) bytes.set(b, new Uint8Array(b.size))
    bytes.get(b)!.set(new Uint8Array(source, from, length), at)
    if (!setBytes.has(b)) setBytes.set(b, new Uint8Array(b.size))
    const mask = setThrough.get(source)
    setBytes.get(b)!.set(mask ? mask.subarray(from, from + length) : new Uint8Array(length), at)
    write(b, at, data, offset, size)
  }
  const module = device.createShaderModule.bind(device)
  device.createShaderModule = (d) => {
    const m = module(d)
    codeOf.set(m, d.code)
    return m
  }
  const make = device.createComputePipelineAsync.bind(device)
  device.createComputePipelineAsync = async (d) => {
    const p = await make(d)
    pipes.push({ code: codeOf.get(d.compute.module)!, constants: d.compute.constants ?? {} })
    const layout = p.getBindGroupLayout.bind(p)
    p.getBindGroupLayout = (i) => {
      const l = layout(i)
      layoutOf.set(l, { label: d.label!, code: codeOf.get(d.compute.module)! })
      return l
    }
    return p
  }
  const group = device.createBindGroup.bind(device)
  device.createBindGroup = (d) => {
    const info = layoutOf.get(d.layout)
    if (info) {
      const offsets = zeroOffsets(info.code)
      for (const e of d.entries) {
        const at = offsets.get(e.binding)
        if (at === undefined) continue
        const res = e.resource as GPUBufferBinding
        const b = bytes.get(res.buffer)
        const base = (res.offset ?? 0) + at
        const s = setBytes.get(res.buffer)
        zeros.push({ label: info.label, binding: e.binding, bits: b ? new DataView(b.buffer).getUint32(base, true) : -1, set: s ? s.subarray(base, base + 4).every((x) => x === 1) : false })
      }
    }
    return group(d)
  }
  return { ...r, zeros, pipes }
}

const kinds = (zeros: { label: string }[]) => [...new Set(zeros.map((z) => z.label.split(' ').filter((w) => !/^\d+$/.test(w)).join(' ')))].sort()

it('the transform, the maps and the peaks are given the zero +0 in every bind group the library makes', async () => {
  const { g, zeros } = watched()
  const t = await transformOn(g.device)
  const luma = storage(g.device, 16)
  const a = t.frame(luma), b = t.frame(luma)
  const out = t.surfaces()
  encode(g, ...a.jobs, ...b.jobs, ...t.pair(a.frame, b.frame, out), t.means3(luma, storage(g.device, 16)), t.halves(luma, storage(g.device, 16), storage(g.device, 16)))
  const units = t.pairUnits(a.frame, b.frame, out)
  encode(g, ...units.windows.map(([, job]) => job), ...units.scales.map(([, job]) => job), ...t.frameUnits(luma).jobs.map(([, job]) => job))
  expect(kinds(zeros)).toEqual(['cols', 'crossCols', 'halveFrame', 'halveMap', 'highpass', 'means', 'merge', 'rowsForward', 'rowsInverse',
    'tiles', 'windowMeans', 'zoomed'])
  expect(zeros.length).toBeGreaterThan(100)
  expect(zeros.filter((z) => z.bits !== 0)).toEqual([])
})

it('compiles maps.wgsl without FULL_LUMA: its frameAt reads the half precision pair itself (the review\'s K5)', async () => {
  const { g, pipes } = watched()
  await transformOn(g.device)
  const own = pipes.filter((p) => p.code.includes(maps))
  expect(own.length).toBe(5)
  expect(own.filter((p) => 'FULL_LUMA' in p.constants)).toEqual([])
})

it('the cut finder\'s small kernels and transform are given the zero +0 in every bind group it makes', async () => {
  const { g, zeros } = watched()
  const scan = await cutsOn(g)
  const buffer = storage(g.device, 16)
  scan.send(0, { kind: 'rgba16', buffer })
  scan.send(1, { kind: 'rgba16', buffer })
  await scan.ops.frame(0)
  await scan.ops.frame(1)
  scan.destroy()
  expect(kinds(zeros)).toEqual(expect.arrayContaining(['cuts blockScores', 'cuts cols', 'cuts crossCols', 'cuts highpass', 'cuts lumaHalf',
    'cuts peaks', 'cuts rowsForward', 'cuts rowsInverse', 'cuts windowMeans']))
  expect(zeros.filter((z) => z.bits !== 0)).toEqual([])
})

// (pin1 step 4) align.wgsl (the zoom and the refinements) and normal.wgsl, which the links' alignments compile too
it('the zoom, the refinements and their lists are given the zero +0 in every bind group the library makes', async () => {
  const { g, zeros } = watched()
  const al = await alignSeeds(g.device)
  const a = storage(g.device, 16), b = storage(g.device, 16), jobs = storage(g.device, 16), mask = storage(g.device, 16)
  const lists = al.lists()
  encode(g, ...al.everywhere('Q', a, b, jobs, 1, 1, 2 / 255), ...al.everywhere('H', a, b, jobs, 1, 7, 2 / 255))
  for (const model of ['translation', 'similarity'] as const) encode(g, ...al.chosen(model, a, b, lists, jobs, 12, 2 / 255, 30000, 8).flat())
  encode(g, al.union([{ mask, bits: 3 }], lists.marks, lists.rows, lists.points, lists.header), al.loadJobs(a, b, jobs, 12, mask, lists, 30000), al.storeJobs(a, b, jobs, 12))
  al.release()
  expect(kinds(zeros)).toEqual(['clearUnion', 'listRows', 'load', 'rowCounts', 'scan', 'solve', 'store', 'sums', 'uniteJobs'])
  expect(zeros.filter((z) => z.binding !== 0)).toEqual([])
  expect(zeros.filter((z) => z.bits !== 0)).toEqual([])
})

it('the links\' alignments (measure.wgsl with normal.wgsl) are given the zero +0 in every bind group they make', async () => {
  const { g, zeros } = watched({ timestamps: true })
  const al = await alignLinks(g)
  const map = storage(g.device, 16 * 16 * 4)
  const level = { w: 16, h: 16, a: map, b: map }
  for (const model of ['translation', 'similarity'] as const) await al.align(level, [{ m: IDENTITY_MATRIX, map, width: 16, factor: 1, cells: 256 }], model, 0.02, 1)
  al.destroy()
  expect(kinds(zeros)).toEqual(expect.arrayContaining(['measure sums', 'measure step']))
  expect(zeros.length).toBeGreaterThan(1)
  expect(zeros.filter((z) => z.bits !== 0 || !z.set)).toEqual([])
})

it('writes the vote zero for both startup entries, including the negative control', async () => {
  const { g, zeros } = watched()
  await exactOf(g, false, false)
  await exactOf(g, true, false)
  expect(kinds(zeros)).toEqual(['exact arith', 'exact places'])
  expect(zeros).toHaveLength(4)
  expect(zeros.filter((z) => z.bits !== 0 || !z.set)).toEqual([])
})

it('writes the vote zero for both projection grids and every region operation', async () => {
  const { g, zeros } = watched({ timestamps: true })
  const frame = storage(g.device, 16), pair = storage(g.device, 32400 * 4)
  const card = await cardOn(g, [frame, frame], 0.02, (_, k) => k ? new Float32Array(32400) : { buffer: pair, support: 1 })
  const tracks = await tracksOn(g, card, [frame, frame], () => frame, 0.02)
  const m = IDENTITY_MATRIX
  try {
    const seen = card.decisive(0, 1)
    card.keep(seen, 0, 0)
    card.decisive(0, 0)
    card.keep(card.carry(seen, m), 0, 1)
    await card.ask(0, seen, [{ base: null, seen, ms: [m] }])
    await card.owned([{ q: 0, own: m, others: [], hold: false }])
    await card.places(m, true)
    await card.arith(new Float32Array([0.1, 0.2, 0.02]))
    await tracks.ops.holds(0, seen, m)
    tracks.ops.times(seen, await tracks.ops.heldOf(0, m))
    const flush = card.flush
    card.flush = async (reads) => {
      const data = await flush(reads)
      if (data.byteLength === 30 * 540 * 4) new Uint32Array(data).fill(0xffffffff, 0, 64)
      return data
    }
    await tracks.ops.search(0, m, seen, [], 'translation')
    expect(kinds(zeros)).toEqual(expect.arrayContaining(['prepareAxes', 'vote', 'total',
      'reduce', 'owned', 'carry', 'keep', 'keepCounts', 'fromCounts', 'places', 'zero', 'arith', 'tracks strict',
      'tracks held', 'tracks times', 'tracks free', 'tracks quarter', 'tracks level', 'tracks cost', 'tracks splitFree']))
    expect(zeros.filter((z) => z.bits !== 0 || !z.set)).toEqual([])
  } finally {
    tracks.destroy()
    card.destroy()
    frame.destroy()
    pair.destroy()
  }
})

// (pin1 step 4, step 3's verifier V1) the gate's drag compiles fft.wgsl and hands batch.zero to its pinned cmul
it('the gate\'s drag is given the zero +0 in the transform\'s batch at every bind group it makes', async () => {
  const { g, zeros, device } = watched({ timestamps: true, rate: () => 1 })
  const buffers: { size: number, getMappedRange: () => ArrayBuffer }[] = []
  const create = device.createBuffer
  ;(device as unknown as { createBuffer: (d: GPUBufferDescriptor) => unknown }).createBuffer = (d) => {
    const b = create(d)
    buffers.push(b as unknown as typeof buffers[number])
    return b
  }
  const shot: Shot = {
    tracks: [{ model: 'translation', support: 0.5, size: [H, W], frames: 12, matrices: Float64Array.from({ length: 108 }, (_, i) => (i % 9 === 2 ? 2 * Math.floor(i / 9) : [0, 4, 8].includes(i % 9) ? 1 : 0)) }],
    count: 12,
  }
  const job = (n: number, k: number) => {
    const plan: Plan = translation(n)
    return { plan: { ...plan, samples: [matrixOf(shot.tracks[0]!, plan.n), ...plan.samples.slice(1)] }, tau: 0.01, shot, k }
  }
  const e = await engine(g, 'reference', new Float32Array(65536), 32)
  for (let n = 0; n < 12; n++) e.put(n, new Uint16Array(32))
  const before = buffers.length
  const costs: Costs = {
    patches: { rows: H, ms: 0 }, prepare: { rows: 1, ms: 0.1 }, pan: { rows: 1, ms: 0.9 }, masks: { rows: H, ms: 0 }, 'stuck 1+0': { rows: H, ms: 0 },
    rows: { rows: H, ms: 0 }, windows: { rows: H, ms: 0 }, 'follows 1+0': { rows: H, ms: 0 }, heldRows: { rows: H, ms: 0 }, heldColumns: { rows: H, ms: 0 },
    detail: { rows: DETAIL_ROWS, ms: 0.05 }, drag: { rows: GROUP, ms: 0.6 },
  }
  const c = await gateOn(g, e, { costs })
  const words = new Uint32Array(buffers.slice(before).find((b) => b.size === RESULTS * 4)!.getMappedRange())
  ;[true, false, false, true].forEach((fresh, k) => {
    words.set([H, H, H, H, ...(fresh ? [H, H, H] : [0, 0, 0])], k * RESULT_WORDS + DONE)
    words[k * RESULT_WORDS + BLOCK_DONE] = H
    words[k * RESULT_WORDS + DETAIL] = DETAIL_ROWS
  })
  CALL_PASSES.forEach((p, i) => { words[callWordsAt(0) + i] = CALL_RAN[p] })
  await c.batch([job(5, 0), job(5, 1), job(5, 2), job(6, 3)])
  const drag = zeros.filter((z) => z.label.startsWith('drag '))
  expect(kinds(drag)).toEqual(['drag dragAcross', 'drag dragInverse', 'drag dragRowsAB', 'drag dragRowsC', 'drag dragWithin'])
  expect(drag.every((z) => z.binding === 0)).toBe(true)
  expect(zeros.filter((z) => z.bits !== 0)).toEqual([])
  // (pin1 step 5, step 4's review K3) and written: card.ts makes the batch a DataView and sets its zero at offset 20
  expect(drag.filter((z) => !z.set)).toEqual([])
})

it('the luma rows give i420 and luma32 the zero +0 at the offset their structs declare', () => {
  const at = (code: string) => zeroOffsets(code).get(2)!
  expect([at(i420), at(luma32)]).toEqual([16, 16])
  for (const [code, row] of [[i420, lumaParams(BT709, true)], [luma32, lumaParams(BT709)], [luma32, lumaParams(BT709, true)]] as const) {
    expect(new DataView(row.buffer).getUint32(at(code), true)).toBe(0)
  }
})

// (pin1 step 5) the scout compiles interval.wgsl with still.wgsl and with identity.wgsl: the still test's samples and
// counts, the picks' readings and the bound, each given params.zero +0, set by the host
it('the scout\'s still test, readings and bound are given the zero +0, set, in every bind group it makes', async () => {
  const { g, zeros } = watched()
  const s = await scout(g)
  const frames = Array.from({ length: 6 }, () => storage(g.device, 16))
  const r = await s.run(frames)
  expect(r.verdict).toBe('still')
  await s.reading(frames[0]!, frames[1]!)
  expect(kinds(zeros)).toEqual(['bound', 'count', 'reading', 'samples'])
  expect(zeros.filter((z) => z.binding !== 2)).toEqual([])
  expect(zeros.filter((z) => z.bits !== 0 || !z.set)).toEqual([])
})

// (pin1 step 5) the seeds' bound (identity.wgsl and interval.wgsl) at every linked pair
it('the seeds\' bound is given the zero +0, set, in every bind group it makes', async () => {
  const { g, zeros } = watched()
  const engine = await seedsOn(g)
  const frames = Array.from({ length: 4 }, () => storage(g.device, 16))
  const sub = submitter(g, pacer())
  await engine.bounds(frames, [[0, 1], [1, 2], [2, 3]], 4 / 255, sub, tally())
  const own = zeros.filter((z) => z.label === 'reading' || z.label === 'bound')
  expect(kinds(own)).toEqual(['bound', 'reading'])
  expect(own.length).toBe(6)
  expect(zeros.filter((z) => z.bits !== 0 || !z.set)).toEqual([])
})

// (pin1 step 5) pairs.wgsl at every bind group of the seeds: the noise's gains, rbest and keys (with their tables), and
// the pairs' passes (energies, decisive and their tables): `pair.zero`, binding 0, set by pairUniform
it('the pairs\' tables, energies, decisive, gains, rbest and keys are given the zero +0, set, in every bind group', async () => {
  const { g, zeros } = watched()
  const engine = await seedsOn(g)
  const frames = Array.from({ length: 12 }, () => storage(g.device, 16))
  let pass = 0
  const sub: Submitter = {
    ...submitter(g, pacer()),
    readBack: async (_t, entries) => {
      const buffer = new ArrayBuffer(entries.reduce((n, [, size]) => n + size, 0))
      // two alternatives to the identity kept by the cover, then one pruned (tests/seeds/around.test.ts)
      if (pass++ === 0) new Uint32Array(buffer).set([0, 0, 20_000, 0, 20_000])
      else new Uint32Array(buffer).set([20_000, 20_000, 100])
      return buffer
    },
  }
  const seeds: Seed[] = [{ model: 'identity', matrix: IDENTITY_MATRIX }, ...[1, 2, 3].map((x): Seed => ({ model: 'translation', matrix: translationOf(x, 0) }))]
  await engine.pairsPasses(frames, [seeds], [[0, 1]], 4 / 255, false, sub, tally(), undefined, 0)
  pass = 0
  await engine.noise(frames, Array.from({ length: 12 }, () => POINTS), submitter(g, pacer()), tally(), new Map())
  const own = zeros.filter((z) => ['prepRange', 'prepAround', 'energies', 'decisive', 'gains', 'rbest', 'okKeys'].includes(z.label))
  expect(kinds(own)).toEqual(['decisive', 'energies', 'gains', 'okKeys', 'prepAround', 'prepRange', 'rbest'])
  expect(own.filter((z) => z.binding !== 0)).toEqual([])
  expect(zeros.filter((z) => z.bits !== 0 || !z.set)).toEqual([])
})
