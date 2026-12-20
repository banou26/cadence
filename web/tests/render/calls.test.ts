import { describe, expect, it, vi } from 'vite-plus/test'

import { H, W } from '../../src/host.ts'
import type { Rect } from '../../src/render/host.ts'
import { moveOf } from '../../src/render/host.ts'
import { engine, engineBytes, writeMove } from '../../src/render/index.ts'
import { repairOf, units16 } from '../../src/source/host.ts'
import { still, translation, zoom } from './plans.ts'
import { encode, recorder } from './recorder.ts'

// (slice 6, step 3) The player's path through the engine, call by call on a made-up card: every device, queue and
// encoder call with its sizes and a hash of its bytes, in order. Based on dc008d6, with the new shader hashes,
// zoom table and low parts of the moves. tests/render.gpu.test.ts checks what the card computes from them.

const frame = (n: number) => Uint8Array.from({ length: 64 }, (_, i) => (n * 7 + i) & 255)

it('stores 25 UHD drawings in under 400 MiB without cropping the native raster', async () => {
  const { g, made } = recorder()
  const size = { width: 3840, height: 2160 }
  const e = await engine(g, 'i420', units16(), 2, size)
  try {
    expect(e.bytes).toBe(engineBytes('i420', 2, size))
    expect(e.bytes).toBe(made.reduce((s, x) => s + x.bytes, 0))
    expect(e.sides.P.size).toBe(3840 * 2160 * 16)
    expect(made.find((m) => m.kind === 'texture')!.bytes).toBe(25 * 1920 * 1080 * 8)
    for (let n = 0; n < 60; n++) {
      e.putFromCard(n, {} as GPUBuffer)
      for (let k = Math.max(n - 24, 0); k <= n; k++) expect(e.layerOf(k)).toBe(k % 25)
    }
  } finally { e.destroy() }
  expect(made.every((m) => m.destroyed)).toBe(true)
})

it('uses different pipeline constants, aligned uploads and native working buffers per display raster', async () => {
  const { g, calls, made } = recorder()
  for (const [width, height] of [[854, 478], [481, 641], [3840, 2160]] as const) {
    const size = { width, height }
    const start = calls.length
    const display = await engine(g, 'reference', units16(), 2, size)
    try {
      expect(display.bytes).toBe(engineBytes('reference', 2, size))
      expect(display.sides.P.size).toBe(width * height * 16)
      const pitch = Math.ceil(width / 32) * 256
      display.putFromCard(0, { size: pitch * height } as GPUBuffer)
      const lines = calls.slice(start)
      const layers = width === 3840 ? 25 : 32
      expect(display.inStore.length).toBe(layers)
      expect(lines.some((l) => l.includes(` ${width}x${height}x${layers} rgba16uint`))).toBe(true)
      expect(lines.some((l) => l.includes(`"W":${width},"H":${height}`))).toBe(true)
      expect(lines.find((l) => l.startsWith('copyBufferToTexture'))).toContain(` ${pitch} ${height} to `)
    } finally { display.destroy() }
  }
  expect(made.every((m) => m.destroyed)).toBe(true)
})

it('a zoom carries the low parts of its displacements in the space for a translation’s row weights', () => {
  const f = new Float32Array(48)
  const put = (m: ReturnType<typeof moveOf>) => writeMove(new Uint32Array(f.buffer), f, new Int32Array(f.buffer), 8, m)
  const matrix = [1.0015079183, -6.1312323e-7, -1.44223234, 6.33344556e-6, 1.0014460123, -0.8113954520722141, 8.085243021930562e-13, -1.7471667853841849e-13, 1]
  put(moveOf(matrix))
  for (let k = 0; k < 8; k++) {
    const value = matrix[k]! - (k === 0 || k === 4 ? 1 : 0)
    expect(f[8 + 28 + k]! + f[8 + 12 + k]!).toBeCloseTo(value, 14)
  }
  const pan = translation(4).lead
  put(pan)
  expect(f.slice(8 + 12, 8 + 20)).toEqual(pan.y.w)
})

it('the edge mask uses only the spare word of the lead move and clears on the next output', async () => {
  const { g } = recorder()
  const e = await engine(g, 'tab', undefined, 1)
  const target = e.buffer(W * H * 4)
  const writes = vi.spyOn(g.device.queue, 'writeBuffer')
  try {
    for (let n = 0; n < 12; n++) e.put(n, frame(n))
    const plan = translation(4)
    for (const own of [0, 5, 10, 0]) encode(g, e.output({ ...plan, own }, 0.01, target))
    const words = writes.mock.calls.flatMap(([, at, data]) => at === 0 && data instanceof ArrayBuffer ? [new Uint32Array(data)] : [])
    expect(words.map((w) => w[8 + 11])).toEqual([0, 5, 10, 0])
    for (const w of words) {
      w[8 + 11] = 0
      expect(w).toEqual(words[0])
    }
    expect(e.bytes).toBe(engineBytes('tab', 1))
  } finally {
    writes.mockRestore()
    target.destroy()
    e.destroy()
  }
})

it('the half pixel rectangle rides in the judge move only while measuring the edge', async () => {
  const { g } = recorder()
  const e = await engine(g, 'tab', undefined, 1)
  const target = e.buffer(W * H * 4)
  const writes = vi.spyOn(g.device.queue, 'writeBuffer')
  try {
    for (let n = 0; n < 12; n++) e.put(n, frame(n))
    const plan = translation(4)
    const reach: Rect = [0, W - 1, 0, H]
    const candidates = [{ ...plan.candidates[0]!, reach }, ...plan.candidates.slice(1)]
    encode(g, e.output({ ...plan, candidates, own: 5, measureEdge: true }, 0.01, target))
    encode(g, e.output(plan, 0.01, target))
    const words = writes.mock.calls.flatMap(([, at, data]) => at === 0 && data instanceof ArrayBuffer ? [new Uint32Array(data)] : [])
    const judge = 8 + 36 + 4 + 36
    expect(words.map((w) => w[8 + 11])).toEqual([16 | 5, 0])
    expect(words.map((w) => w[judge + 3])).toEqual([1, 0])
    expect(Array.from(words[0]!.slice(judge + 6, judge + 10))).toEqual(reach)
    expect(words[0]![judge + 76 + 3]).toBe(0)
    expect(e.bytes).toBe(engineBytes('tab', 1))
  } finally {
    writes.mockRestore()
    target.destroy()
    e.destroy()
  }
})

it('a gate job writes reach into its own range of the results, and a player job clears the address', async () => {
  const { g } = recorder()
  const e = await engine(g, 'tab', undefined, 1)
  const target = e.buffer(W * H * 4), buffer = e.buffer(1024 * 1024)
  const writes = vi.spyOn(g.device.queue, 'writeBuffer')
  const groups = vi.spyOn(g.device, 'createBindGroup')
  try {
    for (let n = 0; n < 12; n++) e.put(n, frame(n))
    const plan = { ...translation(4), own: 9, measureEdge: true }
    const at = 191688, counter = 2043
    encode(g, e.outputOn(plan, 0.01, 'gate').job)
    encode(g, e.outputOn(plan, 0.01, 'gate', 0, { buffer, at, counter }).job)
    encode(g, e.outputOn(plan, 0.01, 'gate', 0, { buffer: target, at, counter }).job)
    encode(g, e.output(plan, 0.01, target))
    const flags = writes.mock.calls.flatMap(([, at, data]) => at === 0 && data instanceof ArrayBuffer ? [new Uint32Array(data)[8 + 11]!] : [])
    expect(flags.map((x) => [x & 31, (x >>> 5) & 2047, (x >>> 16) * 4])).toEqual([[25, 0, 0], [25, counter, at], [25, counter, at], [25, 0, 0]])
    const refs = groups.mock.calls.flatMap(([g]) => [...g.entries].flatMap((b) => {
      const bound = (b.resource as GPUBufferBinding).buffer
      return bound === buffer || bound === target ? [[b.binding, bound]] : []
    }))
    expect(refs).toEqual([[5, buffer], [5, target], [10, target]])
    expect(() => e.outputOn(plan, 0.01, target, 0, { buffer, at: 1, counter })).toThrow('reach')
    expect(() => e.outputOn(plan, 0.01, target, 0, { buffer, at, counter: 2048 })).toThrow('reach')
  } finally {
    writes.mockRestore()
    groups.mockRestore()
    target.destroy()
    buffer.destroy()
    e.destroy()
  }
})

describe('the player\'s path through the engine, call by call', () => {
  it('the tab\'s frames: a repair, 40 frames into 32 layers, every kind of output, slots past 32, a new shot, destroyed', async () => {
    const { g, calls } = recorder()
    const e = await engine(g, 'tab')
    e.setColour(repairOf({ format: 'NV12', matrix: 'bt709' }))
    const codes = e.buffer(W * H * 4), values = e.buffer(W * H * 8)
    for (let n = 0; n < 40; n++) e.put(n, frame(n))
    const base = 10
    encode(g, e.prepare(5, base))
    encode(g, e.output(translation(5), 0.01, codes, base))
    encode(g, e.u16(translation(5), values, base))
    encode(g, e.output(zoom(5), 0.01, codes, base))
    encode(g, e.output(still(5), 0.01, codes, base))
    encode(g, e.u16(still(5), values, base))
    encode(g, e.repeated(6, codes, false, base))
    encode(g, e.repeated(6, values, true, base))
    for (let k = 0; k < 36; k++) {
      const n = 8 + (k % 10)
      encode(g, e.prepare(n, base))
      encode(g, e.output(translation(n, 1 + k / 8), 0.02, codes, base))
    }
    // two jobs of one submit, as the harness asks a repeated frame's values and codes
    encode(g, e.repeated(7, values, true, base), e.repeated(7, codes, false, base))
    e.forget()
    e.setColour(repairOf({ format: null, matrix: undefined }))
    e.put(0, frame(100))
    encode(g, e.prepare(0))
    encode(g, e.repeated(0, codes))
    for (const b of [codes, values]) b.destroy()
    e.destroy()
    await expect(calls.join('\n') + '\n').toMatchFileSnapshot('./calls/tab.txt')
  })

  it('the reference\'s frames: its table, uint16 frames, a translation and its values, destroyed', async () => {
    const { g, calls } = recorder()
    const table = Float32Array.from({ length: 65536 }, (_, i) => i / 65535)
    const e = await engine(g, 'reference', table)
    const codes = e.buffer(W * H * 4), values = e.buffer(W * H * 8)
    for (let n = 0; n < 12; n++) e.put(n, Uint16Array.from({ length: 32 }, (_, i) => n * 1000 + i))
    encode(g, e.prepare(4))
    encode(g, e.output(translation(4), 0.01, codes))
    encode(g, e.u16(translation(4), values))
    encode(g, e.output(zoom(6), 0.01, codes))
    e.destroy()
    await expect(calls.join('\n') + '\n').toMatchFileSnapshot('./calls/reference.txt')
  })
})
