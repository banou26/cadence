import { describe, expect, it, vi } from 'vite-plus/test'

import { H, W } from '../../src/host.ts'
import { tapValues } from '../../src/record/track.ts'
import { moveOf, rectOf, type Plan } from '../../src/render/host.ts'
import { displayEngine, engine, LAYERS, SLOTS } from '../../src/render/index.ts'
import { ZOOM_WORDS, zoomWeights } from '../../src/render/weights.ts'
import { units16 } from '../../src/source/host.ts'
import { still, translation, zoom } from './plans.ts'
import { encode, planWords, recorder } from './recorder.ts'

// (slice 6, step 3) The engine made fit for the analyst's gate (design tabgate1 2.2 (9), (10), (15), 2.4, 3.4): an
// engine per attempt on the analyst's own device, its pipelines made once, everything it made given back, the frames
// it is given already on the card.

const table = Float32Array.from({ length: 65536 }, (_, i) => i / 65535)
const pipelines = (calls: string[]) => calls.filter((c) => c.startsWith('createComputePipelineAsync')).length
const frame = new Uint8Array(64)

it('multiplies a native channel only when the result matches every entry of its colour table', async () => {
  const { g } = recorder()
  const writes = vi.spyOn(g.device.queue, 'writeBuffer')
  const scale = async (values?: Float32Array) => {
    const e = await engine(g, values ? 'reference' : 'tab', values)
    const data = writes.mock.calls.at(-1)![2]
    e.destroy()
    expect(data).toBeInstanceOf(Float32Array)
    return (data as Float32Array)[19]
  }
  try {
    const values = units16().slice()
    expect(await scale(values)).toBe(Math.fround(1 / 65535))
    values[65535] = 0.99
    expect(await scale(values)).toBe(0)
    expect(await scale(table)).toBe(0)
    expect(await scale()).toBe(0)
  } finally {
    writes.mockRestore()
  }
})

it('uploads identical zoom coefficients when the host sine rounds a last bit differently', async () => {
  const reference = zoomWeights()
  vi.resetModules()
  const { zoomWeights: fresh } = await import('../../src/render/weights.ts')
  const sin = Math.sin
  const changed = vi.spyOn(Math, 'sin').mockImplementation((x) => sin(x) * (1 + Number.EPSILON))
  try {
    const actual = fresh()
    expect(actual).not.toBe(reference)
    expect(actual.length).toBe(reference.length)
    expect(actual.every((v, i) => Object.is(v, reference[i]))).toBe(true)
  } finally {
    changed.mockRestore()
  }
})

it('the zoom table follows the normalized weights through the centre and both ends of every interval', () => {
  const table = zoomWeights()
  expect(table).toHaveLength(ZOOM_WORDS)
  expect(zoomWeights()).toBe(table)
  let worst = 0
  for (let i = 0; i <= 16384; i++) {
    const f = i / 16384
    const bin = Math.min(1023, Math.floor(f * 1024))
    const d = f - (bin + 0.5) / 1024
    const weights = tapValues(f)
    for (const [k, want] of weights.entries()) {
      const at = 6 * (8 * bin + k)
      const a = table[at]! + table[at + 1]!, b = table[at + 2]! + table[at + 3]!
      const v = a + d * (b + d * (table[at + 4]! + d * table[at + 5]!))
      worst = Math.max(worst, Math.abs(v - want))
    }
  }
  expect(worst).toBeLessThan(1e-12)
})

describe('the pipelines: made once a device and source', () => {
  it('two engines on one device make the 18 pipelines once; another source makes its own 18', async () => {
    const { g, calls } = recorder()
    await engine(g, 'tab')
    expect(pipelines(calls)).toBe(18)
    await engine(g, 'tab', undefined, 8)
    expect(pipelines(calls)).toBe(18)
    await engine(g, 'reference', table)
    expect(pipelines(calls)).toBe(36)
    await engine(g, 'reference', table)
    expect(pipelines(calls)).toBe(36)
  })

  it('a failed making is forgotten: the next engine on the device makes them and runs', async () => {
    const { g, device, calls } = recorder()
    const make = device.createShaderModule
    let fail = true
    const failing = { messages: [{ type: 'error', lineNum: 1, linePos: 1, message: 'x' }] }
    ;(device as { createShaderModule: (d: GPUShaderModuleDescriptor) => unknown }).createShaderModule = (d) => {
      const m = make(d)
      return fail ? { ...m, getCompilationInfo: async () => failing } : m
    }
    await expect(engine(g, 'tab')).rejects.toThrow('render.wgsl: error 1:1 x')
    fail = false
    const e = await engine(g, 'tab')
    expect(pipelines(calls)).toBe(18)
    e.put(0, frame)
    encode(g, e.prepare(0))
    expect(calls.filter((c) => c.includes('dispatchWorkgroups'))).toHaveLength(2)
  })

  it('another device makes them again', async () => {
    const one = recorder(), two = recorder()
    await engine(one.g, 'tab')
    await engine(two.g, 'tab')
    expect([pipelines(one.calls), pipelines(two.calls)]).toEqual([18, 18])
  })

  it('a second engine binds the first one\'s pipelines and layout', async () => {
    const { g, calls } = recorder()
    const a = await engine(g, 'tab')
    const b = await engine(g, 'tab')
    for (const e of [a, b]) {
      e.put(0, frame)
      encode(g, e.prepare(0))
    }
    const set = calls.filter((c) => c.includes('setPipeline'))
    expect(set.slice(2)).toEqual(set.slice(0, 2))
    const layouts = new Set(calls.filter((c) => c.startsWith('createBindGroup ')).map((c) => c.split(' ')[3]))
    expect(layouts.size).toBe(1)
  })
})

describe('destroy: everything the engine made, nothing else', () => {
  it('every buffer and the texture of this engine, none of another engine\'s or the caller\'s', async () => {
    const { g, made } = recorder()
    const a = await engine(g, 'tab', undefined, 8)
    const mine = made.slice()
    const b = await engine(g, 'tab')
    const theirs = made.slice(mine.length)
    const given = a.buffer(W * H * 4)
    a.destroy()
    expect(mine.length).toBe(1 + 1 + 1 + 5 + 6 + 8 + 1)
    expect(mine.filter((m) => !m.destroyed)).toEqual([])
    expect(theirs.filter((m) => m.destroyed)).toEqual([])
    expect(made.find((m) => m.id === (given as unknown as { id: number }).id)!.destroyed).toBe(false)
    b.destroy()
    expect(made.filter((m) => !m.destroyed).map((m) => m.id)).toEqual([(given as unknown as { id: number }).id])
  })

  it('after it, every use of the card throws, a job made before it too; a second destroy does nothing', async () => {
    const { g, calls } = recorder()
    const e = await engine(g, 'tab')
    e.put(0, frame)
    const job = e.prepare(0)
    e.destroy()
    const count = calls.length
    expect(() => e.put(1, frame)).toThrow('destroyed')
    expect(() => e.putFromCard(1, e.buffer(16))).toThrow('destroyed')
    expect(() => e.setColour(undefined)).toThrow('destroyed')
    expect(() => e.prepare(0)).toThrow('destroyed')
    expect(() => e.output(translation(0), 0.01, e.buffer(16))).toThrow('destroyed')
    expect(() => e.repeated(0, e.buffer(16))).toThrow('destroyed')
    expect(() => encode(g, job)).toThrow('destroyed')
    e.destroy()
    expect(calls.slice(count).filter((c) => !c.startsWith('createBuffer') && !c.startsWith('createCommandEncoder') && !c.startsWith('beginComputePass'))).toEqual([])
  })
})

describe('the bytes an engine holds', () => {
  it('the sum of what it made, at 1,920 x 1,080: 32 slots for the player, 8 for an attempt, the reference\'s frames', async () => {
    for (const [source, slots] of [['tab', SLOTS], ['tab', 8], ['reference', SLOTS]] as const) {
      const { g, made } = recorder()
      const e = await engine(g, source, table, slots)
      expect(e.bytes).toBe(made.reduce((sum, m) => sum + m.bytes, 0))
    }
    const store = W * H * LAYERS * 4, pictures = 5 * W * H * 16, slot = 552_272, small = 1024 + 196_608 + 80 + 6 * 16 + 1648
    expect(store).toBe(265_420_800)
    expect(pictures).toBe(165_888_000)
    const tab = await engine(recorder().g, 'tab')
    expect(tab.bytes).toBe(store + pictures + 32 * slot + small)
    expect(tab.bytes).toBe(449_180_960)
    const attempt = await engine(recorder().g, 'tab', undefined, 8)
    expect(attempt.bytes).toBe(store + pictures + 8 * slot + small)
    expect(attempt.bytes).toBe(435_926_432)
  })
})

describe('writing packed display history', () => {
  it('publishes a layer only after its write and never restores a failed replacement', async () => {
    const { g, made } = recorder()
    const e = await engine(g, 'i420', units16(), 2)
    const write = vi.fn()
    try {
      e.putCells(0, write)
      expect(e.layerOf(0)).toBe(0)
      expect(() => e.putCells(LAYERS, () => {
        expect(() => e.layerOf(0)).toThrow('not in the store')
        expect(() => e.layerOf(LAYERS)).toThrow('not in the store')
        throw new Error('failed upload')
      })).toThrow('failed upload')
      expect(() => e.layerOf(0)).toThrow('not in the store')
      expect(() => e.layerOf(LAYERS)).toThrow('not in the store')
      e.putCells(LAYERS, write)
      expect(e.layerOf(LAYERS)).toBe(0)
      expect(write.mock.calls[1]![0]).toBe(write.mock.calls[0]![0])
    } finally { e.destroy() }
    expect(() => e.putCells(1, write)).toThrow('destroyed')
    expect(made.every((b) => b.destroyed)).toBe(true)
  })

  it('reuses the fixed preparation bindings of each display slot', async () => {
    const { g } = recorder()
    const e = await engine(g, 'i420', units16(), 2)
    const groups = vi.spyOn(g.device, 'createBindGroup')
    try {
      for (let i = 0; i < 10; i++) {
        e.putCells(i, () => {})
        encode(g, e.prepare(i))
      }
      expect(groups).toHaveBeenCalledTimes(4)
    } finally { e.destroy() }
  })
})

describe('putFromCard: a frame already on the card into the store', () => {
  it('copies RGBA bytes into layer n mod 32, 7,680 bytes a row, one frame, in a submit of its own', async () => {
    const { g, calls } = recorder()
    const e = await engine(g, 'tab', undefined, 8)
    const from = e.buffer(W * H * 4)
    const id = (from as unknown as { id: number }).id
    const count = calls.length
    e.putFromCard(37, from)
    const store = calls.find((c) => c.startsWith('createTexture'))!.split(' ')[1]
    expect(calls.slice(count).map((c) => c.replace(/#\d+/g, (x) => (x === `#${id}` ? '#from' : x === store ? '#store' : '#'))))
      .toEqual(['createCommandEncoder #', 'copyBufferToTexture #from 0 7680 1080 to #store [0,0,5] 1920x1080x1', 'finish # of #', 'submit #'])
    expect(e.inStore[5]).toBe(37)
    expect(e.layerOf(37)).toBe(5)
    expect(() => e.layerOf(5)).toThrow('not in the store')
  })

  it('the reference\'s frames: 15,360 bytes a row', async () => {
    const { g, calls } = recorder()
    const e = await engine(g, 'reference', table)
    e.putFromCard(3, e.buffer(W * H * 8))
    expect(calls.find((c) => c.startsWith('copyBufferToTexture'))).toMatch(/ 0 15360 1080 to #\d+ \[0,0,3\] 1920x1080x1$/)
  })

  it('a frame put from the card is read as one put from the host', async () => {
    const { g, calls } = recorder()
    const e = await engine(g, 'tab')
    e.putFromCard(4, e.buffer(W * H * 4))
    encode(g, e.prepare(4))
    expect(() => encode(g, e.prepare(5))).toThrow('frame 5 is not in the store')
    expect(calls.filter((c) => c.includes('dispatchWorkgroups'))).toHaveLength(2)
  })
})

describe('the plan slots and the store\'s layers at their bounds', () => {
  it('slots: 32 by default; 8 for an attempt: 8 jobs written then encoded run, a ninth refuses the first', async () => {
    const { g, made } = recorder()
    const before = made.length
    const e = await engine(g, 'tab', undefined, 8)
    expect(made.slice(before).filter((m) => m.bytes === 552_272)).toHaveLength(8)
    const player = recorder()
    await engine(player.g, 'tab')
    expect(player.made.filter((m) => m.bytes === 552_272)).toHaveLength(32)
    for (let n = 0; n < 12; n++) e.put(n, frame)
    const eight = Array.from({ length: 8 }, (_, n) => e.prepare(n))
    encode(g, ...eight)
    const nine = Array.from({ length: 9 }, (_, n) => e.prepare(n))
    expect(() => encode(g, nine[0]!)).toThrow('more than 8 jobs')
    encode(g, ...nine.slice(1))
    expect(() => encode(g, ...nine.slice(1, 3))).not.toThrow()
  })

  it('the ninth job writes the first one\'s plan buffer', async () => {
    const { g, calls } = recorder()
    const e = await engine(g, 'tab', undefined, 8)
    for (let n = 0; n < 9; n++) e.put(n, frame)
    const count = calls.length
    for (let n = 0; n < 9; n++) e.prepare(n)
    const targets = calls.slice(count).filter((c) => c.startsWith('writeBuffer')).map((c) => c.split(' ')[1])
    expect(new Set(targets.slice(0, 8)).size).toBe(8)
    expect(targets[8]).toBe(targets[0])
  })

  it('the player\'s 32: 32 jobs of one submit run; 33 refuse the first', async () => {
    const { g } = recorder()
    const e = await engine(g, 'tab')
    e.put(0, frame)
    encode(g, ...Array.from({ length: 32 }, () => e.repeated(0, e.buffer(16))))
    const jobs = Array.from({ length: 33 }, () => e.output(still(0), 0, e.buffer(16)))
    expect(() => encode(g, ...jobs)).toThrow('more than 32 jobs')
  })

  it('a uint16 job and a repeated frame\'s job check their slot too: 8 later jobs refuse them, 7 do not', async () => {
    const { g } = recorder()
    const e = await engine(g, 'tab', undefined, 8)
    for (let n = 0; n < 8; n++) e.put(n, frame)
    const kinds = { u16: () => e.u16(translation(1), e.buffer(16)), repeated: () => e.repeated(0, e.buffer(16), true) }
    for (const [kind, make] of Object.entries(kinds)) {
      const kept = make()
      for (let n = 1; n < 8; n++) e.prepare(n)
      expect(() => encode(g, kept), kind).not.toThrow()
      const lost = make()
      for (let n = 0; n < 8; n++) e.prepare(n)
      expect(() => encode(g, lost), kind).toThrow('more than 8 jobs')
    }
  })

  it('a slot count that is not a whole number of at least 1 is refused', async () => {
    for (const slots of [0, -1, 1.5, Number.NaN]) await expect(engine(recorder().g, 'tab', undefined, slots)).rejects.toThrow('plan slots')
  })

  it('layers: frame 32 evicts frame 0 from layer 0, frame 31 keeps layer 31', async () => {
    const { g } = recorder()
    const e = await engine(g, 'tab', undefined, 8)
    for (let n = 0; n <= 32; n++) e.put(n, frame)
    expect(e.layerOf(32)).toBe(0)
    expect(e.layerOf(31)).toBe(31)
    expect(() => e.prepare(0)).toThrow('frame 0 is not in the store (layer 0 holds 32)')
    e.forget()
    expect(() => e.prepare(32)).toThrow('frame 32 is not in the store (layer 0 holds -1)')
  })
})

describe('outputOn: the gate\'s passes read the output\'s own plan', () => {
  it('writes just the preparation header and one packed table for a mixed border', async () => {
    const { g, device } = recorder()
    const e = await engine(g, 'tab', undefined, 1)
    for (let n = 0; n < 3; n++) e.put(n, frame)
    const headers = planWords(device)
    const writes = vi.spyOn(g.device.queue, 'writeBuffer')
    try {
      encode(g, e.prepare(1))
      expect(headers[0]!.byteLength).toBe(16)
      const plan = translation(1)
      const shared = plan.readings[0]!.positions!
      plan.readings[1]!.positions = shared
      encode(g, e.outputOn(plan, 0.01, 'gate').job)
      expect(writes).toHaveBeenCalledTimes(3)
      const [, offset, data, start, length] = writes.mock.calls[1]!
      expect([offset, start, length]).toEqual([12272, 0, 5 * (W + H)])
      const table = data as Float32Array
      const words = headers[1]!
      const reading = 8 + 36 + 24 * 76
      expect(words.length).toBe(reading + 3 * 44)
      expect(words[44 + 3]).toBe(0)
      expect(words[reading + 4]).toBe(W + H)
      expect(words[reading + 44 + 4]).toBe(W + H)
      expect(words[7]).toBe(2 * (W + H))
      expect(table.slice(0, W)).toEqual(plan.candidates[0]!.positions!.xs)
      expect(table.slice(W + H, W + H + W)).toEqual(shared.xs)
      expect(table.slice(words[7]!, words[7]! + 3 * W)).toEqual(plan.sides!.x)
      expect(table.slice(words[7]! + 3 * W, length)).toEqual(plan.sides!.y)
    } finally {
      writes.mockRestore()
      e.destroy()
    }
  })

  it('reuses one host header per engine and queues a clean prefix for each slot', async () => {
    const { g, device } = recorder()
    const a = await engine(g, 'tab', undefined, 8), b = await engine(g, 'tab', undefined, 1)
    const words = planWords(device)
    const writes = vi.spyOn(g.device.queue, 'writeBuffer')
    try {
      for (const e of [a, b]) for (let n = 0; n < 3; n++) e.put(n, frame)
      const pan = translation(1), close = zoom(1)
      const kept = { beside: pan.candidates, zone: new Uint32Array(256).fill(1234) }
      const marked = a.prepare(1, 0, kept)
      const output = a.outputOn({ ...pan, kept }, 0.01, 'gate')
      const plain = a.prepare(1)
      const whole = a.outputOn(still(1), 0.01, 'gate')
      expect(() => a.outputOn(translation(2), 0.01, 'gate')).toThrow('frame 3 is not in the store')
      const next = a.outputOn(close, 0.01, 'gate')
      const fresh = b.outputOn(close, 0.01, 'gate')
      encode(g, marked, output.job, plain, whole.job, next.job, fresh.job)
      const headers = writes.mock.calls.filter(([, at]) => at === 0)
      expect(new Set(headers.slice(0, 5).map((w) => w[2])).size).toBe(1)
      expect(headers[5]![2]).not.toBe(headers[0]![2])
      expect(new Set(headers.map((w) => w[0])).size).toBe(6)
      expect(words.map((w) => w.byteLength)).toEqual([12272, 12272, 16, 176, 7648, 7648])
      expect(words[0]!.at(-1)).toBe(1234)
      expect(words[1]!.at(-1)).toBe(1234)
      expect(words[4]).toEqual(words[5])
    } finally {
      writes.mockRestore()
      a.destroy()
      b.destroy()
    }
  })

  it('reuses gate slots across zoom, pan and whole instants without stale positions', async () => {
    const { g, calls } = recorder()
    const e = await engine(g, 'tab', undefined, 1)
    for (let n = 0; n < 3; n++) e.put(n, frame)
    const written = (plan: ReturnType<typeof zoom>) => {
      const start = calls.length
      encode(g, e.outputOn(plan, 0.01, 'gate').job)
      return calls.slice(start).filter((s) => s.startsWith('writeBuffer')).map((s) => Number(s.split(' ')[3]))
    }
    const cold = written(zoom(1))
    expect(cold).toHaveLength(1)
    expect(written(translation(1))).toHaveLength(2)
    expect(written(zoom(1))).toEqual(cold)
    const whole = translation(1, 0, 0)
    expect(written(whole)).toEqual([4 * (8 + 36)])
    e.forget()
    e.put(1, frame)
    expect(() => written(whole)).toThrow('not in the store')
    expect(() => written({ ...whole, candidates: [] })).toThrow('not in the store')
    e.destroy()
  })

  it('its plan is the slot its job binds, and its check refuses once 8 later jobs took the slot', async () => {
    const { g, calls } = recorder()
    const e = await engine(g, 'tab', undefined, 8)
    for (let n = 0; n < 12; n++) e.put(n, frame)
    const count = calls.length
    const o = e.outputOn(translation(5), 0.01, e.buffer(16))
    const id = (o.plan as unknown as { id: number }).id
    const groups = calls.slice(count).filter((c) => c.startsWith('createBindGroup'))
    expect(groups.length).toBeGreaterThan(3)
    expect(groups.filter((c) => !c.includes(` 3:buffer #${id} `))).toEqual([])
    encode(g, o.job)
    for (let n = 0; n < 7; n++) e.prepare(n)
    expect(() => o.current()).not.toThrow()
    e.prepare(7)
    expect(() => o.current()).toThrow('more than 8 jobs')
    expect(e.slots).toBe(8)
  })
})

describe('what the gate\'s passes read', () => {
  it('the moved picture is P when the lead does not move, else its own buffer; the store\'s view and the border\'s buffers', async () => {
    const e = await engine(recorder().g, 'tab')
    expect(e.sides.tmp).not.toBe(e.sides.v)
    expect(e.movedOf(still(0))).toBe(e.sides.P)
    expect(e.movedOf(translation(0))).toBe(e.sides.moved)
    expect(new Set([e.sides.v, e.sides.n, e.sides.moved, e.sides.P, e.sides.tally, e.sides.store]).size).toBe(6)
  })
})

it('schedules only the requested border checks in the gate', async () => {
  const { g, calls } = recorder()
  const e = await engine(g, 'reference', units16(), 2)
  for (let n = 0; n < 3; n++) e.put(n, frame)
  const names = new Map(calls.flatMap(line => {
    const m = /^createComputePipelineAsync (#\d+) (\S+) /.exec(line)
    return m ? [[m[1]!, m[2]!] as const] : []
  }))
  const send = (plan: Plan) => {
    const start = calls.length
    encode(g, e.outputOn(plan, 0.01, 'gate').job)
    let label = ''
    return calls.slice(start).flatMap(line => {
      if (line.startsWith('  setPipeline ')) label = names.get(line.trim().split(' ')[1]!)!
      return line.startsWith('  dispatchWorkgroups ') && ['clearRefused', 'need', 'judge', 'fill', 'borderA'].includes(label)
        ? [label === 'judge' ? line.trim() : label] : []
    })
  }
  const run = (dx: number, dy: number, own = 0, empty = false) => {
    const p = translation(1, dx, dy)
    return send({ ...p, sides: undefined, sideMatrix: p.lead.r, own, candidates: empty ? [] : p.candidates })
  }
  try {
    expect(run(3.25, 1.25, 0, true)).toEqual(['borderA'])
    expect(run(1.25, -1.25, 15)).toEqual(['borderA'])
    expect(run(-5, 0)).not.toContain('clearRefused')
    expect(run(3.25, -2.5)).toContain('dispatchWorkgroups 60 2 2')
    expect(run(3.25, -1, 4)).toContain('dispatchWorkgroups 34 2 1')
    expect(run(-4.75, 0)).toContain('dispatchWorkgroups 34 2 1')
    expect(run(0, 6.125)).toContain('dispatchWorkgroups 60 2 1')
    const projected = zoom(1)
    expect(send({ ...projected, projectedSides: 2 })).toContain('dispatchWorkgroups 34 1 1')
    expect(send({ ...projected, projectedSides: 9, own: 1 })).toContain('dispatchWorkgroups 60 1 1')
    expect(send({ ...projected, projectedSides: 10, own: 10 })).toEqual(['borderA'])
    expect(send(projected)).toContain('dispatchWorkgroups 60 1 4')
    const p = translation(1, 3, 0)
    for (const a of [[-1, 0, W + 2, 0, 1, 0, 0, 0, 1], [-1, 0, -3, 0, -1, 0, 0, 0, -1]]) {
      const plan = { ...p, lead: moveOf(a), rect: rectOf(a, [H, W]), sides: undefined, sideMatrix: a }
      expect(send(plan)).toContain('dispatchWorkgroups 34 2 1')
      expect(send({ ...plan, own: 2 })).toEqual(['borderA'])
    }
    expect(send({ ...p, own: 5, sideMatrix: p.lead.r })).toContain('dispatchWorkgroups 60 2 2')
    expect(send({ ...p, sides: undefined, rect: undefined })).toContain('dispatchWorkgroups 60 2 4')
    const held = { ...p, own: 2, sides: undefined, sideMatrix: p.lead.r }
    expect(send(held)).toEqual(['borderA'])
    e.put(2 + LAYERS, frame)
    expect(() => send(held)).toThrow(/frame 2 is not in the store/)
  } finally { e.destroy() }
})

it.for([
  { width: 4, height: 100, groups: 2 },
  { width: 1080, height: 1920, groups: 60 },
])('sizes a vertical ring for $width by $height', async ({ width, height, groups }) => {
  const { g, calls } = recorder()
  const e = await engine(g, 'reference', units16(), 2, { width, height })
  try {
    for (let n = 0; n < 3; n++) e.put(n, frame)
    const p = zoom(1)
    const a = [1, 0, -1, 0, 1, 0, 0, 0, 1]
    const plan = { ...p, lead: moveOf(a), inner: undefined, rect: rectOf(a, [height, width]), sideMatrix: a }
    encode(g, e.outputOn(plan, 0.01, 'gate').job)
    expect(calls).toContain(`  dispatchWorkgroups ${groups} 1 1`)
  } finally { e.destroy() }
})

it('finishes prepared frames without a codes pass and binds only the necessary shifts and border candidates', async () => {
  const { g, calls } = recorder()
  const e = await engine(g, 'reference', units16(), 2)
  for (let n = 0; n < 3; n++) e.put(n, frame)
  const names = new Map<string, string>()
  for (const line of calls) {
    const p = /^createComputePipelineAsync (#\d+) (\S+) /.exec(line)
    if (p) names.set(p[1]!, p[2]!)
  }
  const sent = (plan: ReturnType<typeof translation>) => {
    const from = calls.length
    const out = e.outputDirect(plan, 0.02)
    if (out.job) encode(g, out.job)
    return calls.slice(from).flatMap((line) => {
      const m = /^  setPipeline (#\d+)$/.exec(line)
      return m ? [names.get(m[1]!)] : []
    })
  }
  const whole = e.outputDirect(still(1), 0.02)
  expect(whole.job).toBeUndefined()
  expect(whole.moved).toBe(e.sides.P)
  const border = ['clearRefused', 'need', 'judge', 'fill', 'borderA', 'borderB']
  expect(sent(translation(1))).toEqual(['rows', 'columns', ...border])
  expect(calls).toContain('  dispatchWorkgroups 60 8')
  expect(sent(translation(1, 3.5, 0))).toEqual(['columns', ...border])
  expect(() => whole.current()).toThrow(/slot/)
  expect(sent(translation(1, 0, 4.5))).toEqual(['rows', ...border])
  expect(sent({ ...translation(1), candidates: [] })).toEqual(['rows', 'columns', ...border.filter((p) => p !== 'judge')])
  e.destroy()
})

it('finishes compact shifts directly from the prepared drawing or its vertical sums', async () => {
  const { g, calls } = recorder()
  const e = await engine(g, 'i420', units16(), 2)
  for (let n = 0; n < 3; n++) e.putFromCard(n, {} as GPUBuffer)
  expect(e.sides.tmp).toBe(e.sides.v)
  const pipes = new Map(calls.flatMap((line) => {
    const m = /^createComputePipelineAsync (#\d+) (\S+) /.exec(line)
    return m ? [[m[1], m[2]] as const] : []
  }))
  const sent = (p: ReturnType<typeof translation>) => {
    const start = calls.length
    const out = e.outputDirect(p, 0.02)
    if (out.job) encode(g, out.job)
    const seen = calls.slice(start).flatMap((line) => line.startsWith('  setPipeline ') ? [pipes.get(line.split(' ')[3])!] : [])
    return [out.compute, out.moved === e.sides.P, seen.filter((name) => ['rows', 'columns', 'zoom'].includes(name))]
  }
  expect(sent(translation(1))).toEqual([true, false, ['rows']])
  expect(sent(translation(1, -3, 1.25))).toEqual([true, true, []])
  expect(sent(translation(1, 3.75, -2))).toEqual([true, true, []])
  expect(sent(translation(1, -3, 2))).toEqual([true, true, []])
  expect(sent(translation(1, 2e-7, 0))).toEqual([true, true, []])
  expect(sent(still(1))).toEqual([false, true, []])
  expect(sent(zoom(1))).toEqual([true, false, ['zoom']])
  expect(sent({ ...translation(1), kept: { zone: new Uint32Array(256), beside: [] } })).toEqual([true, false, ['rows', 'columns']])
  e.destroy()
})

it('uses the requested rings and both guards on the compact display', async () => {
  const r = recorder()
  const { g, calls } = r
  const e = await displayEngine(g, { width: W, height: H })
  const words = planWords(r.device)
  for (let n = 0; n < 3; n++) e.putCells(n, () => {})
  const names = new Map(calls.flatMap(line => {
    const m = /^createComputePipelineAsync (#\d+) (\S+) /.exec(line)
    return m ? [[m[1]!, m[2]!] as const] : []
  }))
  const send = (plan: Plan) => {
    const start = calls.length
    const result = e.outputDirect(plan, 0.01)
    expect(result.compute).toBe(true)
    encode(g, result.job!)
    let label = ''
    const passes = calls.slice(start).flatMap(line => {
      if (line.startsWith('  setPipeline ')) label = names.get(line.trim().split(' ')[1]!)!
      return line.startsWith('  dispatchWorkgroups ') && ['clearRefused', 'need', 'judge', 'fill', 'borderA', 'borderB'].includes(label)
        ? [label === 'judge' ? line.trim() : label] : []
    })
    return { passes, header: words.at(-1)! }
  }
  const direct = (x: number, y: number, own: number, empty = false) => {
    const p = translation(1, x, y)
    return { ...p, own, sides: undefined, sideMatrix: p.lead.r, candidates: empty ? [] : p.candidates }
  }
  const guard = ['borderA', 'borderB']
  const full = (x: number, count: number) => ['need', `dispatchWorkgroups ${x} 2 ${count}`, 'fill', ...guard]
  try {
    const left = send(direct(-3.25, 0, 0))
    expect(left.passes).toEqual(full(34, 1))
    expect(left.header[6]).toBe(27)
    const both = send(direct(3.25, -2.5, 0))
    expect(both.passes).toEqual(full(60, 2))
    expect(both.header[6]).toBe(107)
    const mixed = send(direct(3.25, -1.25, 4))
    expect(mixed.passes).toEqual(full(34, 1))
    expect(mixed.header[6]).toBe(43)
    const owned = send(direct(1.25, -1.25, 6))
    expect(owned.passes).toEqual(guard)
    expect(owned.header[6]).toBe(11)
    const projected = send(zoom(1))
    expect(projected.passes).toContain('dispatchWorkgroups 60 1 4')
    expect(projected.header[6]).toBe(248)
    const one = direct(-1.25, 0.75, 9, true)
    const held = send(one)
    expect(held.passes).toEqual(guard)
    expect(held.header[6]).toBe(10)
    expect(held.header[19]).toBe(15)
    expect(held.header[5]).toBe(one.readings.length)
    expect(one.own).toBe(9)
    expect(one.sideMatrix).toBe(one.lead.r)
    const open = send({ ...one, own: 0 })
    expect(open.header[6]).toBe(10)
    expect(open.header[19]).toBe(0)
    const partial = send({ ...one, own: 1 })
    expect(partial.passes).toEqual(guard)
    expect(partial.header[6]).toBe(11)
    expect(partial.header[19]).toBe(1)
    const measured = send({ ...one, measureEdge: true })
    expect(measured.header[6]).toBe(11)
    expect(measured.header[19]).toBe(25)
    const supplied = send({ ...one, sides: translation(1).sides })
    expect(supplied.header[6]).toBe(11)
    expect(supplied.header[19]).toBe(9)
    // A slot that held a simplified plan can still need the complete table on its next use.
    expect(send(direct(1.5, 0.75, 0)).passes).toEqual(full(60, 2))
    e.putCells(LAYERS, () => {})
    expect(() => send({ ...one, borderHistory: [{ m: 0 }] })).toThrow(/frame 0 is not in the store/)
    e.putCells(LAYERS + 2, () => {})
    expect(() => send(one)).toThrow(/frame 2 is not in the store/)
  } finally { e.destroy() }
  expect(r.stale).toEqual([])
  expect(r.made.every(b => b.destroyed)).toBe(true)
})
