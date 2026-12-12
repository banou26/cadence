import { describe, expect, it, vi } from 'vite-plus/test'

import { H, W } from '../../src/host.ts'
import type { Rect } from '../../src/render/host.ts'
import { engine, engineBytes } from '../../src/render/index.ts'
import { repairOf } from '../../src/source/host.ts'
import { still, translation, zoom } from './plans.ts'
import { encode, recorder } from './recorder.ts'

// (slice 6, step 3) The player's path through the engine, call by call on a made-up card: every device, queue and
// encoder call with its sizes and a hash of its bytes, in order. The records were taken at dc008d6, before the engine
// was made fit for the analyst (pipelines kept a device, slots a parameter, `putFromCard`, the byte count): the player's
// and the harness's calls must give them again, call for call. What the card computes from them is held by
// tests/render.gpu.test.ts.

const frame = (n: number) => Uint8Array.from({ length: 64 }, (_, i) => (n * 7 + i) & 255)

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
    encode(g, e.outputOn(plan, 0.01, target, 0, { buffer, at, counter }).job)
    encode(g, e.output(plan, 0.01, target))
    const flags = writes.mock.calls.flatMap(([, at, data]) => at === 0 && data instanceof ArrayBuffer ? [new Uint32Array(data)[8 + 11]!] : [])
    expect(flags.map((x) => [x & 31, (x >>> 5) & 2047, (x >>> 16) * 4])).toEqual([[25, counter, at], [25, 0, 0]])
    const refs = groups.mock.calls.flatMap(([g]) => [...g.entries].filter((b) => (b.resource as GPUBufferBinding).buffer === buffer))
    expect(refs.map((b) => b.binding)).toEqual([5])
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

describe('the player\'s path through the engine is the one recorded at dc008d6', () => {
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
