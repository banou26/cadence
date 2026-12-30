import { describe, expect, it, vi } from 'vite-plus/test'

import { nextTask } from '../../src/completion.ts'
import { storage } from '../../src/device.ts'
import { cardOn, matrixWords } from '../../src/link/card.ts'
import { chains, finer, follow, inverse, mul } from '../../src/link/chains.ts'
import { tracksOn } from '../../src/link/tracks.ts'
import { IDENTITY_MATRIX, translation, type Matrix } from '../../src/seeds/host.ts'
import { askTap, tapStop } from '../../src/stages.ts'
import { recorder, watch } from '../render/recorder.ts'

const cells = () => new Float32Array(32400)

it.for([false, true])('reads live votes from sums alone with the same answers at a nonzero offset, totals %s', async (totals) => {
  const { g, made } = recorder()
  const frame = storage(g.device, 16)
  const run = async (keepParts: boolean) => {
    const card = await cardOn(g, [frame, frame], 0.02, cells, undefined, undefined, false, 0, keepParts)
    try {
      const region = card.put(cells())
      const ask = (count: number) => ({ seen: region, base: null, ms: Array<Matrix>(count).fill(IDENTITY_MATRIX) })
      const queued = card.queue([[ask(1), ask(0)], [ask(2)]].map((asks) => ({ q: 0, region, asks })), totals)
      const sizes = queued.reads.map(([, , size]) => size)
      const slots = totals ? 5 : 3
      expect(sizes).toEqual(Array<number>(keepParts ? 2 : 1).fill(32 * slots))
      const data = new ArrayBuffer(12 + sizes.reduce((a, b) => a + b))
      const words = new Float32Array(data, 12)
      for (let i = 0; i < slots; i++) words.set([4, -0, i, 1, i, 3, 6, 11 + i], 8 * i)
      if (keepParts) new Uint32Array(data, 12 + 32 * slots).fill(39)
      const answers = queued.answers(data, 12)
      words.fill(NaN)
      if (keepParts) expect(card.last.parts[0]![1]!.counts).toEqual(Array<number>(7).fill(39))
      else expect(card.last).toEqual({ parts: [], groups: [] })
      await card.flushQueued()
      return answers
    } finally {
      card.destroy()
    }
  }
  try {
    const live = await run(false)
    expect(live).toEqual(await run(true))
    expect(live[0]!.sum).toBe(totals ? 11 : 0)
    expect(live[1]!.answers[0]![1]).toEqual([-0, totals ? 1 : 0.5, totals ? 0.25 : 0.5, 0.5])
  } finally {
    frame.destroy()
  }
  expect(made.every((b) => b.destroyed)).toBe(true)
})

it.for([true, false])('keeps later vote slots aligned across gaps in a motion list, diagnostics %s', async (keepParts) => {
  const { g } = recorder()
  const frame = storage(g.device, 16)
  const card = await cardOn(g, [frame, frame], 0.02, cells, undefined, undefined, false, 0, keepParts)
  try {
    const region = card.put(cells())
    const sparse = [IDENTITY_MATRIX, IDENTITY_MATRIX]
    Reflect.deleteProperty(sparse, 0)
    const asks = [sparse, [IDENTITY_MATRIX]].map((ms) => ({ seen: region, base: null, ms }))
    const { answers } = card.queue([{ q: 0, region, asks }], false)
    const data = new ArrayBuffer(3 * 64)
    for (let i = 0; i < 3; i++) {
      new Float32Array(data).set([1, i + 1, 0, 0, 1, 0, 1], 8 * i)
      new Uint32Array(data).fill(20 + i, 8 * (i + 3), 8 * (i + 4))
    }
    const result = answers(data)[0]!.answers
    expect(0 in result[0]!).toBe(false)
    expect(result[0]![1]![0]).toBe(2)
    expect(result[1]![0]![0]).toBe(3)
    if (keepParts) expect(card.last.parts[1]![0]!.counts[0]).toBe(22)
    await card.flushQueued()
  } finally {
    card.destroy()
    frame.destroy()
  }
})

it('loans a live vote read to one mapping at a time and retires a failed mapping', async () => {
  const { g, device, made, stale } = recorder({ timestamps: true, rate: () => 1 })
  const frame = storage(g.device, 16)
  const card = await cardOn(g, [frame, frame], 0.02, cells, undefined, undefined, false, 0, false)
  const region = card.put(cells())
  const ask = () => card.ask(0, region, [{ seen: region, base: null, ms: [IDENTITY_MATRIX] }])
  const release = Promise.withResolvers<void>()
  const stopped = new Error('lost')
  const create = device.createBuffer
  const reads: number[] = []
  let fail = false
  device.createBuffer = (desc) => {
    const b = create(desc)
    if (desc.usage & GPUBufferUsage.MAP_READ) {
      const map = b.mapAsync, unmap = b.unmap
      b.mapAsync = async (mode) => {
        reads.push(b.id)
        if (reads.length === 1) await release.promise
        if (fail) throw stopped
        await map(mode)
      }
      b.unmap = () => { new Float32Array(b.getMappedRange()).fill(NaN); unmap() }
    }
    return b
  }
  try {
    const one = ask()
    await nextTask()
    expect(reads).toHaveLength(1)
    const two = await ask()
    expect(two).toEqual({ sum: 0, answers: [[[0, 0, 1, 0]]] })
    expect(reads[0]).not.toBe(reads[1])
    release.resolve()
    expect(await one).toEqual(two)
    expect(await ask()).toEqual(two)
    expect(reads[2]).toBe(reads[1])
    expect(card.stats.readBytes).toBe(3 * (32 + 16))
    fail = true
    await expect(ask()).rejects.toBe(stopped)
    fail = false
    expect(await ask()).toEqual(two)
    expect(reads[4]).not.toBe(reads[3])
    expect(stale).toEqual([])
  } finally {
    release.resolve()
    card.destroy()
    frame.destroy()
  }
  expect(made.every((b) => b.destroyed)).toBe(true)
})

it('prepares one pair of axes per independent transform before each vote, without another submit', async () => {
  const { g, calls, made } = recorder()
  const frame = storage(g.device, 16)
  const card = await cardOn(g, [frame, frame], 0.02, cells)
  const seen = card.put(cells())
  const pan = translation(60.04347559064627, -86.57888495363295)
  const zoom = [1.02, 0, 0.25, 0, 0.98, -0.5, 0, 0, 1]
  const skew = [1, 2 ** -45, 0, 0, 1, 0, 0, 0, 1]
  const perspective = [1, 0, 0, 0, 1, 0, 0, 2 ** -45, 1]
  try {
    await card.ask(0, seen, [
      { seen, base: pan, ms: [skew, zoom] },
      { seen, base: skew, ms: [perspective] },
      { seen, base: null, ms: [skew] },
      { seen, base: zoom, ms: [pan] },
    ])
    expect(calls.map((s) => s.trim()).filter((s) => /^dispatchWorkgroups (15 |60 135 )/.test(s))).toEqual([
      'dispatchWorkgroups 15 3 1', 'dispatchWorkgroups 60 135 2',
      'dispatchWorkgroups 60 135 1',
      'dispatchWorkgroups 60 135 1',
      'dispatchWorkgroups 15 2 1', 'dispatchWorkgroups 60 135 1',
    ])
    expect(card.stats.submits).toBe(1)
    expect(card.stats.reads).toBe(1)
  } finally {
    card.destroy()
    frame.destroy()
  }
  expect(made.filter((b) => !b.destroyed)).toEqual([])
})

it('shares only the two votes for one motion on the same pair and cells', async () => {
  const { g, calls } = recorder()
  const frame = storage(g.device, 16)
  const card = await cardOn(g, [frame, frame, frame], 0.02, cells)
  const region = card.put(cells()), other = card.put(cells())
  const motion = translation(4, 0), base = translation(1, 0)
  const query = (q: number, seen: number, base: Matrix | null, ...ms: Matrix[]) => ({ q, region, asks: [{ seen, base, ms }] })
  const first = query(0, region, null, motion), second = query(0, region, base, motion)
  const run = async (questions: ReturnType<typeof query>[], totals = false) => {
    const start = calls.length
    const queued = card.queue(questions, totals)
    queued.answers(await card.flush(queued.reads))
    return calls.slice(start).filter(s => s.startsWith('  dispatchWorkgroups 60 135 ')).length
  }
  try {
    expect(await run([first, second])).toBe(1)
    expect(await run([first, second], true)).toBe(2)
    expect(await run([second, first])).toBe(2)
    expect(await run([first, first])).toBe(2)
    expect(await run([first, second, second])).toBe(3)
    expect(await run([first, query(1, region, base, motion)])).toBe(2)
    expect(await run([first, query(0, other, base, motion)])).toBe(2)
    expect(await run([first, query(0, region, base, [...motion])])).toBe(2)
    expect(await run([first, query(0, region, base, motion, motion)])).toBe(2)
  } finally {
    card.destroy()
    frame.destroy()
  }
})

it('reduces all seven vote totals independently, one row per total and column per motion', async () => {
  const { g, calls } = recorder()
  const frame = storage(g.device, 16)
  const card = await cardOn(g, [frame, frame], 0.02, cells)
  try {
    const seen = card.put(cells())
    await card.ask(0, seen, [
      { seen, base: null, ms: [translation(1, 0), translation(2, 0)] },
      { seen, base: translation(3, 0), ms: [translation(4, 0)] },
    ])
    expect(calls.filter((s) => s.trim() === 'dispatchWorkgroups 3 7 1')).toHaveLength(1)
  } finally {
    card.destroy()
    frame.destroy()
  }
})

it('lets a draw that started during an upload finish before the synchronous GPU read', async () => {
  const { g, device, made } = recorder({ timestamps: true })
  const frame = storage(g.device, 16)
  const picture = Promise.withResolvers<void>()
  const events: string[] = []
  let drawing = false
  const card = await cardOn(g, [frame, frame], 0.02, cells, undefined, () => drawing ? picture.promise : undefined)
  const create = device.createBuffer
  device.createBuffer = (desc) => {
    const buffer = create(desc)
    if (desc.usage & GPUBufferUsage.MAP_READ) {
      const map = buffer.mapAsync, get = buffer.getMappedRange
      buffer.mapAsync = async (mode) => {
        drawing = true
        events.push('drawing')
        await map(mode)
      }
      buffer.getMappedRange = () => { events.push('read'); return get() }
    }
    return buffer
  }
  card.passOf()
  const result = card.flush([[frame, 0, 4]])
  await new Promise((resolve) => setTimeout(resolve, 0))
  events.push('displayed')
  picture.resolve()
  expect((await result).byteLength).toBe(4)
  expect(events).toEqual(['drawing', 'displayed', 'read'])
  card.destroy()
  frame.destroy()
  expect(made.every((item) => item.destroyed)).toBe(true)
})

it('uploads the used matrix prefix once per submit, including a pass handed to alignment', async () => {
  const { g, device, made } = recorder({ timestamps: true, gap: 1000 })
  const frame = storage(g.device, 16)
  const card = await cardOn(g, [frame, frame], 0.02, cells)
  const writes: Uint8Array[] = []
  const save = device.queue.writeBuffer
  device.queue.writeBuffer = (b, at, data, offset = 0, size) => {
    if (b === card.matsBuffer) {
      expect(at).toBe(0)
      const bytes = ArrayBuffer.isView(data) ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength) : new Uint8Array(data)
      writes.push(bytes.slice(offset, size === undefined ? undefined : offset + size))
    }
    save(b, at, data, offset, size)
  }
  const shift = translation(1 / 3, -0.1)
  const packed = (...ms: Matrix[]) => new Uint8Array(Float32Array.from(ms.flatMap((m) => [...matrixWords(m)])).buffer)
  expect(() => card.matrix(shift.slice(0, 8))).toThrow(/matrix/)
  expect(() => card.matrix([...shift, 1])).toThrow(/matrix/)
  expect(() => card.matrix([...shift.slice(0, 8), NaN])).toThrow(/matrix/)
  expect(() => card.matrix([...shift.slice(0, 8), Number.MAX_VALUE])).toThrow(/matrix/)
  expect(card.matrix(IDENTITY_MATRIX)).toBe(0)
  expect(card.matrix(shift)).toBe(1)
  expect(writes).toHaveLength(0)
  card.passOf()
  expect((await card.flush([[frame, 0, 4]])).byteLength).toBe(4)
  expect(card.stats.timed).toBe(1)
  expect(writes).toEqual([packed(IDENTITY_MATRIX, shift)])
  expect(card.matrix(shift)).toBe(0)
  card.passOf()
  const carry = card.take()
  expect(carry.buffers).toHaveLength(1)
  expect(writes).toEqual([packed(IDENTITY_MATRIX, shift), packed(shift)])
  carry.done()
  await card.flushQueued()
  expect(writes).toHaveLength(2)
  card.destroy()
  frame.destroy()
  expect(made.filter((b) => !b.destroyed)).toEqual([])
})

it.for([true, false])('packs live totals into vote words with moving matrix origins, timestamps %s', async (timestamps) => {
  const r = recorder({ timestamps, rate: () => 1 })
  const labels = watch(r, 0)
  const frame = storage(r.g.device, 16)
  let readSize = 0
  const create = r.device.createCommandEncoder
  r.device.createCommandEncoder = () => {
    const e = create(), copy = e.copyBufferToBuffer
    e.copyBufferToBuffer = (src, from, dst, to, n) => {
      if (src.size === 32 * 32 && !from) {
        readSize = n
        const data = new Float32Array((src as unknown as GPUBuffer).getMappedRange())
        for (let i = 0; i < 4; i++) data.set([4, i, 4 - i, 3, 4, 1, 8, 100 + i], i * 8)
      }
      copy(src, from, dst, to, n)
    }
    return e
  }
  const card = await cardOn(r.g, [frame, frame], 0.02, cells, undefined, undefined, false, 0, false)
  const writes: { at: number, values: Float32Array }[] = []
  const original = r.device.queue.writeBuffer
  r.device.queue.writeBuffer = (buf, at, data, offset, size) => {
    if (buf === card.matsBuffer) writes.push({ at: at / 72, values: new Float32Array(data as ArrayBuffer, offset, size! / 4).slice() })
    original(buf, at, data, offset, size)
  }
  const seed = card.fresh(), one = translation(3.43, -3.5), two = translation(7.2, 1.5)
  const three = [1.01, 0.05, 2, 0.04, 0.99, -3, 0, 0, 1]
  const explicit = translation(-3.5, -2.13)
  const first: number[] = []
  try {
    for (const count of [0, 2, 17, 3]) {
      const at = r.calls.length
      let region = seed
      for (let i = 0; i < count; i++) region = card.carry(region, i % 2 ? one : two)
      const answer = await card.askMany([
        { q: 0, region, asks: [{ seen: region, base: null, ms: [one, two] }] },
        { q: 0, region, asks: [] },
        { q: 0, region, asks: [{ seen: seed, base: explicit, ms: [three] }] },
        { q: 0, region: seed, asks: [{ seen: seed, base: null, ms: [] }] },
      ])
      expect(readSize).toBe(4 * 32)
      expect(answer.map((x) => x.sum)).toEqual([100, 101, 102, 103])
      expect(answer.map((x) => x.answers)).toEqual([
        [[[0, 1, 0.75, 0.125], [0.25, 0.75, 0.75, 0.125]]], [], [[[0.5, 0.5, 0.75, 0.125]]], [[]],
      ])
      const write = writes.at(-1)!
      expect(write.values.length).toBe((count + 5) * 18)
      const row = (i: number) => write.values.slice(18 * (i - write.at), 18 * (i - write.at + 1))
      const sent = labels(at)
      const votes = sent.filter(x => x.label === 'vote')
      expect(votes.map(x => x.words[1])).toEqual([0, 2])
      first.push(votes[0]!.words[3]! + 1)
      expect(row(first.at(-1)!)).toEqual(matrixWords(one))
      expect(row(first.at(-1)! + 1)).toEqual(matrixWords(two))
      expect(row(votes[1]!.words[3]!)).toEqual(matrixWords(explicit))
      expect(row(votes[1]!.words[3]! + 1)).toEqual(matrixWords(three))
      const carries = sent.filter(x => x.label === 'carry')
      expect(carries).toHaveLength(count)
      for (const [i, c] of carries.entries()) {
        expect(row(c.words[3]!)).toEqual(matrixWords(finer(inverse(i % 2 ? one : two), 0.125)))
      }
    }
    expect(new Set(first).size).toBe(1)
    expect(writes).toHaveLength(4)
  } finally {
    card.destroy()
    frame.destroy()
  }
  expect(r.stale).toEqual([])
  expect(r.made.every(x => x.destroyed)).toBe(true)
})

it.for([false, true])('reads all the motions of one question, diagnostic recording %s', async (diagnostic) => {
  const r = recorder({ timestamps: false })
  const sent = watch(r, 0)
  const frame = storage(r.g.device, 16)
  const create = r.device.createCommandEncoder
  let copied = 0
  r.device.createCommandEncoder = () => {
    const enc = create(), copy = enc.copyBufferToBuffer
    enc.copyBufferToBuffer = (src, from, dst, to, n) => {
      if (src.size === 32 * 32 && !from) {
        copied = n
        const words = new Float32Array((src as unknown as GPUBuffer).getMappedRange())
        for (let i = 0; i < 4; i++) words.set([8, i, 4, 1, 4, 1, 8, 73 + i], i * 8)
      }
      copy(src, from, dst, to, n)
    }
    return enc
  }
  if (diagnostic) askTap({ type: 'diagnostic-stages', on: true }, () => {})
  try {
    const card = await cardOn(r.g, [frame, frame], 0.02, cells, undefined, undefined, true, 0, false)
    try {
      const region = card.fresh()
      const moves = [1, 2, 3].map(x => translation(x, 0))
      const answer = await card.ask(0, region, [{ seen: region, base: null, ms: moves }])
      const begin = Number(diagnostic)
      expect(copied).toBe((3 + begin) * 32)
      expect(card.stats.readBytes).toBe(copied)
      expect(answer.sum).toBe(73)
      expect(answer.answers).toEqual([moves.map((_, i) => [(i + begin) / 8, 0.5, 0.25, 0.125])])
      const vote = sent().find(x => x.label === 'vote')!
      expect(vote.words[1]).toBe(begin)
      if (diagnostic) expect(vote.words[3]).toBe(0)
      else expect(vote.words[3]).toBeGreaterThan(0)
    } finally { card.destroy() }
  } finally {
    if (diagnostic) tapStop()
    frame.destroy()
  }
  expect(r.made.every(x => x.destroyed)).toBe(true)
})

it('keeps live matrix uploads contiguous through the carry reserve and takes exactly 1024', async () => {
  const r = recorder(), frame = storage(r.g.device, 16)
  const sent = watch(r, 0)
  const card = await cardOn(r.g, [frame, frame], 0.02, cells, undefined, undefined, false, 0, false)
  try {
    const a = card.matrix(translation(1, 3))
    expect(() => card.matrix([NaN])).toThrow()
    let region = card.fresh()
    for (let i = 0; i < 157; i++) region = card.carry(region, IDENTITY_MATRIX)
    const indices = sent().filter((c) => c.label === 'carry').map((c) => c.words[3]!)
    expect(indices[0]).toBe(a - 1)
    indices.push(a)
    while (indices.length < 1024) indices.push(card.matrix(IDENTITY_MATRIX))
    expect(() => card.matrix(IDENTITY_MATRIX)).toThrow(/more matrices/)
    expect(new Set(indices).size).toBe(1024)
    expect(Math.max(...indices) - Math.min(...indices)).toBe(1023)
    const taken = card.take()
    taken.done()
    expect(card.matrix(IDENTITY_MATRIX)).toBe(a)
    await card.flushQueued()
  } finally {
    card.destroy()
    frame.destroy()
  }
  expect(r.made.every(x => x.destroyed)).toBe(true)
})

it('bounds each card’s immutable vote uniforms and releases overflow after submission', async () => {
  const { g, made } = recorder()
  const frame = storage(g.device, 16)
  const card = await cardOn(g, [frame, frame], 0.02, cells)
  const start = made.length
  const base = card.params({})
  for (const key of ['count', 'slot', 'mats', 'hold', 'keep', 'axes', 'p2', 'p3']) {
    expect(card.params({ [key]: 1 })).not.toBe(base)
  }
  expect(card.params({ slot: 0 })).toBe(base)
  for (let i = 0; i < 512; i++) card.params({ mats: i })
  await card.flushQueued()
  expect(card.params({})).toBe(base)
  expect(made.slice(start).filter((b) => !b.destroyed).length).toBeLessThanOrEqual(192)
  card.destroy()
  frame.destroy()
  expect(made.filter((b) => !b.destroyed)).toEqual([])
})

it('splits the ownership questions before the matrices of a busy pair exceed the buffer', async () => {
  const r = recorder({ timestamps: true, rate: () => 1 })
  const frame = storage(r.g.device, 16)
  const card = await cardOn(r.g, [frame, frame], 0.02, cells)
  const job = { q: 0, own: IDENTITY_MATRIX, others: Array.from({ length: 39 }, () => IDENTITY_MATRIX), hold: false }
  expect(await card.owned(Array.from({ length: 33 }, () => job))).toHaveLength(33)
  expect(card.stats.submits).toBe(3)
  expect(card.stats.awaited).toBe(3)
  card.destroy()
  frame.destroy()
})

it.for([0, 4])('bounds ownership work after a cheap first state, with %i competing motions', async (others) => {
  // A first state with many early exits made the following 32 states look cheaper than they were.
  let states = 0
  const r = recorder({ timestamps: true, rate: (label) => label === 'owned' ? (++states === 1 ? 290 : 500) : 0 })
  const frame = storage(r.g.device, 16)
  const card = await cardOn(r.g, [frame, frame], 0.02, cells)
  const job = (k: number) => ({ q: 0, own: IDENTITY_MATRIX, others: Array<Matrix>(k).fill(IDENTITY_MATRIX), hold: false })
  const jobs = [job(6), ...Array.from({ length: 32 }, () => job(others))]
  try {
    expect(await card.owned(jobs)).toHaveLength(jobs.length)
    expect(states).toBe(33)
    expect(card.stats.ownedLongest).toBeLessThan(100)
    expect(card.stats.submits).toBe(others ? 9 : 5)
  } finally {
    card.destroy()
    frame.destroy()
  }
})

it('skips a proven ownership suffix between batches without reserving answer slots for it', async () => {
  const r = recorder({ timestamps: true, rate: () => 1 })
  const frame = storage(r.g.device, 16)
  const card = await cardOn(r.g, [frame, frame], 0.02, cells, 2)
  const asks = Array.from({ length: 9 }, () => ({ q: 0, own: IDENTITY_MATRIX, others: [], hold: false }))
  try {
    const ends: [number, number][] = []
    const counts = await card.owned(asks, (at, answers) => {
      ends.push([at, answers.length])
      return at === 1 ? 3 : 2
    })
    expect(ends).toEqual([[1, 1], [6, 3]])
    expect(counts).toHaveLength(4)
    expect(card.stats.reads).toBe(3)
    for (const bad of [-1, 0.5, 9]) await expect(card.owned(asks, () => bad)).rejects.toThrow(/skip/)
  } finally {
    card.destroy()
    frame.destroy()
  }
  expect(r.stale).toEqual([])
  expect(r.made.every((b) => b.destroyed)).toBe(true)
})

it('keeps a large state intact and limits later groups without a GPU clock', async () => {
  const { g } = recorder()
  const frame = storage(g.device, 16)
  const card = await cardOn(g, [frame, frame], 0.02, cells)
  const job = { q: 0, own: IDENTITY_MATRIX, others: [], hold: true }
  const large = { ...job, others: Array<Matrix>(23).fill(IDENTITY_MATRIX) }
  try {
    const jobs = [job, large, ...Array.from({ length: 9 }, () => job)]
    expect(await card.owned(jobs)).toHaveLength(jobs.length)
    expect(card.stats.timed).toBe(0)
    expect(card.stats.submits).toBeGreaterThanOrEqual(4)
  } finally {
    card.destroy()
    frame.destroy()
  }
})

describe('strict sums for multiple pairs', () => {
  it.for(['held', 'share'] as const)('reads only the requested strict totals, switching after a %s batch', async (first) => {
    const r = recorder({ timestamps: true, rate: () => 10 })
    const { device } = r.g
    const frame = storage(device, 16)
    const card = await cardOn(r.g, [frame, frame], 0.02, cells)
    const tr = await tracksOn(r.g, card, [frame, frame], () => frame, 0.02)
    const job = { q: 0, region: card.put(cells()), m: IDENTITY_MATRIX }
    const flush = card.flush
    try {
      for (const kind of [first, first === 'held' ? 'share' : 'held', first] as const) {
        const size = kind === 'held' ? 8100 : 16200
        let read = 0
        card.flush = async (requests) => {
          const buffer = await flush(requests)
          expect(requests.map(([, offset, bytes]) => [offset, bytes])).toEqual(requests.map(() => [0, 4 * size]))
          const f = new Float32Array(buffer)
          for (let i = 0; i < requests.length; i++) {
            const n = ++read
            f[i * size] = n
            if (kind === 'held') f[(i + 1) * size - 1] = n
            else {
              f[i * size + 1] = 32
              f[(i + 1) * size - 2] = 1
              f[(i + 1) * size - 1] = 8
            }
          }
          return buffer
        }
        const got = await tr.ops.strict!(Array(20).fill(job), 20, kind)
        expect(got).toEqual(Array.from({ length: 20 }, (_, i) => kind === 'held' ? (i + 1) / 8 : (i + 2) / 40))
      }
    } finally {
      tr.destroy()
      card.destroy()
      frame.destroy()
    }
    expect(r.stale).toEqual([])
    expect(r.made.every(b => b.destroyed)).toBe(true)
  })

  it('reconstructs all nine quarter-pixel positions from three projections, including perspective', async () => {
    const { g } = recorder()
    const frame = storage(g.device, 16)
    const card = await cardOn(g, [frame, frame], 0.02, cells)
    const tr = await tracksOn(g, card, [frame, frame], () => frame, 0.02)
    const m: Matrix = [1.05, -0.05, 0.125, 0.05, 1.05, -3.375, 0.0001, -0.0002, 0.99]
    const written: Matrix[] = []
    const put = card.matrix
    card.matrix = (value) => { written.push(value); return put(value) }
    await tr.ops.strict!([{ q: 0, region: card.put(cells()), m }], 1, 'held')
    expect(written).toHaveLength(3)
    const delta = [-0.25, 0, 0.25]
    for (const [x, dx] of delta.entries()) for (const [y, dy] of delta.entries()) {
      const rows = [...written[x]!.slice(0, 3), ...written[y]!.slice(3, 6), ...written[1]!.slice(6)]
      expect(rows).toEqual(mul(translation(dx, dy), m))
      expect(written[x]!.slice(6)).toEqual(m.slice(6))
    }
    tr.destroy()
    card.destroy()
    frame.destroy()
  })


  it.for(['fast', 'slow', 'no timestamps'])('keeps each sum separate and bounds the group on a %s card', async (kind) => {
    const r = recorder({ timestamps: kind !== 'no timestamps', rate: (label) => label === 'tracks strict' && kind === 'slow' ? 900 : 10 })
    const frame = storage(r.g.device, 16)
    const card = await cardOn(r.g, [frame, frame], 0.02, cells)
    const tr = await tracksOn(r.g, card, [frame, frame], () => frame, 0.02)
    const job = { q: 0, region: card.put(cells()), m: IDENTITY_MATRIX }
    const list = Array.from({ length: 31 }, () => job)
    await expect(tr.ops.strict!([], 1, 'held')).rejects.toThrow(RangeError)
    expect(await tr.ops.strict!(list, 2, 'held')).toHaveLength(2)
    expect(await tr.ops.strict!(list, 31, 'share')).toHaveLength(31)
    expect(card.stats.submits).toBe(kind === 'fast' ? 5 : 33)
    expect(tr.stats.strict).toBe(33)
    expect(tr.stats.holds).toBe(2)
    expect(await tr.ops.strict!(list, 2, 'held')).toHaveLength(kind === 'fast' ? 16 : 2)
    expect(r.made.filter((b) => !b.destroyed && b.bytes === 8100 * 2 * 4)).toHaveLength(kind === 'fast' ? 16 : 1)
    tr.destroy()
    card.destroy()
    frame.destroy()
    expect(r.made.filter((b) => !b.destroyed)).toEqual([])
  })
})

describe('motion votes in one read', () => {
  it.for([10, 600])('groups tracks only where measured fast, leaves the optional vote out when cold (%i ns per group)', async (rate) => {
    const r = recorder({ timestamps: true, rate: (label) => label === 'vote' ? rate : 10 })
    const frame = storage(r.g.device, 16)
    const card = await cardOn(r.g, [frame, frame], 0.02, cells)
    const tr = await tracksOn(r.g, card, [frame, frame], () => frame, 0.02)
    const job = { q: 0, region: card.put(cells()), m: IDENTITY_MATRIX, base: null }
    await expect(tr.ops.votes!([], 1)).rejects.toThrow(RangeError)
    expect(await tr.ops.votes!([job, job], 1)).toHaveLength(1)
    const list = Array.from({ length: 20 }, () => job)
    expect(await tr.ops.votes!(list, list.length)).toHaveLength(20)
    expect(card.stats.submits).toBe(rate === 10 ? 5 : 21)
    expect(await tr.ops.votes!([job, job], 1)).toHaveLength(rate === 10 ? 2 : 1)
    tr.destroy()
    card.destroy()
    frame.destroy()
  })

  it.for(['fast', 'slow', 'no timestamps'])('only looks ahead after three quick standalone votes on the card clock (%s)', async (kind) => {
    let slow = kind === 'slow'
    const r = recorder({ timestamps: kind !== 'no timestamps', rate: (label) => label === 'vote' && slow ? 600 : 10 })
    const frame = storage(r.g.device, 16)
    const card = await cardOn(r.g, [frame, frame], 0.02, cells)
    const region = card.decisive(0, 1)
    const query = { q: 0, region, asks: [{ seen: region, base: null, ms: [IDENTITY_MATRIX] }] }
    for (let i = 0; i < 3; i++) {
      expect(card.ahead!.room()).toBe(0)
      await card.ask(0, region, query.asks)
    }
    expect(card.ahead!.room()).toBe(kind === 'fast' ? 32 : 0)
    if (kind === 'fast') {
      slow = true
      await card.ahead!.ask(query, () => [query, query])
      expect(card.ahead!.room()).toBe(0)
    }
    card.destroy()
    frame.destroy()
  })

  it('submits the live region and releases the temporary grids after a predicted carry collapses', async () => {
    const { g, made } = recorder({ timestamps: true, rate: () => 10 })
    const frame = storage(g.device, 16)
    const card = await cardOn(g, [frame, frame, frame, frame], 0.02, cells)
    const seed = card.decisive(0, 1)
    const ask = () => card.ask(0, seed, [{ seen: seed, base: null, ms: [IDENTITY_MATRIX] }])
    const carry = card.carry
    let collapsed = 0
    card.carry = (r, m) => {
      if (m[0] === 0) collapsed++
      return carry(r, m)
    }
    try {
      for (let i = 0; i < 3; i++) await ask()
      expect(card.ahead!.room()).toBe(32)
      const pairs = [1 / 16384, 0, 0].map((x) => ({
        matrices: [IDENTITY_MATRIX, [x, 0, 0, 0, 1, 0, 0, 0, 1]], supports: [0, 0.1],
      }))
      const result = await follow(card, pairs, 0, 1, new Set(), true)
      expect(result.ends.forward).toBe('sliver')
      expect(collapsed).toBe(1)
      expect(card.bufferOf(seed)).toBeDefined()
      await ask()
      expect(card.stats).toMatchObject({ awaited: 5, reads: 5, asks: 5 })
    } finally {
      card.destroy()
      frame.destroy()
    }
    expect(made.every((b) => b.destroyed)).toBe(true)
  })

  it('pools only the temporary regions after reading the branches, including a newly seen decisive map', async () => {
    const r = recorder({ timestamps: true })
    const frame = storage(r.g.device, 16)
    const card = await cardOn(r.g, [frame, frame], 0.02, cells)
    const seed = card.decisive(0, 1), live = card.carry(seed, IDENTITY_MATRIX)
    const query = (region: number) => ({ q: 0, region, asks: [{ seen: region, base: null, ms: [IDENTITY_MATRIX] }] })
    for (let i = 0; i < 3; i++) await card.ask(0, live, query(live).asks)
    const original = [card.bufferOf(seed), card.bufferOf(live)]
    let allocated = 0
    for (let i = 0; i < 12; i++) {
      let tmp: number[] = []
      const pending = card.ahead!.ask(query(live), () => {
        tmp = [card.carry(live, IDENTITY_MATRIX), card.keep(live, 0, 2 + i)]
        return tmp.map(query)
      })
      for (const id of tmp) expect(card.bufferOf(id)).toBeDefined()
      expect(await pending).toHaveLength(3)
      for (const id of tmp) expect(card.bufferOf(id)).toBeUndefined()
      expect(card.bufferOf(seed)).toBe(original[0])
      expect(card.bufferOf(live)).toBe(original[1])
      const buffers = r.made.filter((b) => b.bytes === 32400 * 4).length
      if (!i) allocated = buffers
      expect(buffers).toBe(allocated)
    }
    expect(allocated).toBe(5)
    expect(card.bufferOf(card.decisive(0, 2))).toBeDefined()
    await card.settle([live])
    expect(await card.region(live)).toHaveLength(32400)
    card.destroy()
    frame.destroy()
    expect(r.made.filter((b) => !b.destroyed)).toEqual([])
  })

  it('uses disjoint totals and motions, checks both limits before encoding and waits once', async () => {
    const r = recorder({ timestamps: true })
    const frame = storage(r.g.device, 16)
    const card = await cardOn(r.g, [frame, frame], 0.02, cells, undefined, () => undefined)
    const region = card.put(cells())
    const question = (n: number) => ({ q: 0, region, asks: [{ seen: region, base: null, ms: Array.from({ length: n }, () => IDENTITY_MATRIX) }] })
    expect(await card.askMany([])).toEqual([])
    await expect(card.askMany([question(16), question(15)])).rejects.toThrow(/slot/)
    await expect(card.askMany([{ q: 0, region, asks: Array.from({ length: 1025 }, () => question(0).asks[0]!) }])).rejects.toThrow(/matrices/)
    expect(r.calls.some((c) => c.startsWith('beginComputePass'))).toBe(false)
    const answers = await card.askMany([question(0), question(15), question(14)])
    expect(answers.map((a) => a.answers[0]!.length)).toEqual([0, 15, 14])
    expect(card.last.groups.map((g) => g[0]!.length)).toEqual([0, 15, 14])
    expect(card.stats).toMatchObject({ submits: 1, reads: 1, awaited: 1, paced: 1, timed: 1, asks: 3, readBytes: 32 * 64 + 16 })
    card.destroy()
    frame.destroy()
    expect(r.made.filter((b) => !b.destroyed)).toEqual([])
  })
})

describe('follows side by side', () => {
  const bytes = 32400 * 4
  /** A card that has answered three quick questions, so that follows may share its reads. */
  const warm = async (rate = () => 10, pace: () => Promise<void> | void = () => {}) => {
    const r = recorder({ timestamps: true, rate: (label) => label === 'vote' ? rate() : 10 })
    const frame = storage(r.g.device, 16)
    const card = await cardOn(r.g, [frame, frame], 0.02, cells, undefined, () => pace() ?? undefined)
    const region = card.put(cells())
    expect(card.beside!.most()).toBe(1)
    for (let i = 0; i < 3; i++) await card.ask(0, region, asksOf(region, 1))
    expect(card.beside!.most()).toBe(4)
    const end = () => {
      card.destroy()
      frame.destroy()
      expect(r.made.filter((b) => !b.destroyed)).toEqual([])
    }
    return { r, card, end }
  }
  const asksOf = (seen: number, n: number) => [{ seen, base: null, ms: Array.from({ length: n }, () => IDENTITY_MATRIX) }]
  /** One follow that asks `n` motions on a region of its own. */
  const start = (card: Awaited<ReturnType<typeof warm>>['card'], n: number) => {
    const own = card.beside!.open(), seed = own.decisive(0, 1)
    return { own, seed, answer: own.ask(0, seed, asksOf(seed, n)) }
  }

  it('answers each its own questions in one wait, a submit each', async () => {
    const { r, card, end } = await warm()
    const before = { ...card.stats }, from = r.calls.length
    const answers = await Promise.all([1, 20, 30].map((n) => start(card, n).answer))
    expect(answers.map((a) => a.answers.map((x) => x.length))).toEqual([[1], [20], [30]])
    expect([card.stats.submits - before.submits, card.stats.paced - before.paced]).toEqual([3, 3])
    expect([card.stats.awaited - before.awaited, card.stats.reads - before.reads]).toEqual([1, 1])
    expect(card.stats.timed - before.timed).toBe(3)
    expect(r.calls.slice(from).filter((c) => c.startsWith('mapAsync'))).toHaveLength(1)
    end()
  })

  it('waits for the one that asks after some steps of its own', async () => {
    const { card, end } = await warm()
    const before = card.stats.awaited
    const later = async () => {
      for (let i = 0; i < 40; i++) await Promise.resolve()
      return start(card, 1).answer
    }
    await Promise.all([start(card, 1).answer, later()])
    expect(card.stats.awaited - before).toBe(1)
    end()
  })

  it('reads each answer and each time from its own submit', async () => {
    let ns = 10
    const { r, card, end } = await warm(() => ns)
    const make = r.device.createBuffer
    // Every number read is its own place, but for the times.
    r.device.createBuffer = (d) => {
      const buffer = make(d), told = buffer.getMappedRange
      if (d.usage & GPUBufferUsage.MAP_READ) buffer.getMappedRange = () => {
        const words = new Float32Array(told()), stamps = [2 * 64, 2 * 64 + 16 + 3 * 64].map((at) => words.slice(at / 4, at / 4 + 4))
        words.forEach((_, i) => { words[i] = i })
        stamps.forEach((w, i) => words.set(w, [2 * 64, 2 * 64 + 16 + 3 * 64][i]! / 4))
        return words.buffer
      }
      return buffer
    }
    const gpu = card.stats.gpuMs, from = r.now()
    // 1 ms for the first, 2 for the second: too slow for predictions, whichever of them says so
    const submit = r.device.queue.submit
    r.device.queue.submit = (c) => { submit(c); ns = 200 }
    const [one, two] = await Promise.all([1, 2].map((n) => start(card, n).answer))
    // the first submit has two slots and its times, 144 bytes
    expect([one!.sum, two!.sum]).toEqual([7, 36 + 7])
    expect(card.stats.gpuMs - gpu).toBeCloseTo(r.now() - from, 9)
    expect(card.stats.longestGpu).toBeGreaterThan(3)
    expect(card.beside!.most()).toBe(1)
    end()
  })

  it('lets no more leave together than fit 12 ms at the last price', async () => {
    let slow = 10
    const { card, end } = await warm(() => slow)
    // 8,100 groups at 617 ns: 5 ms a motion
    slow = 617
    const waits = async (n: number) => {
      const before = card.stats.awaited
      await Promise.all(Array.from({ length: n }, () => start(card, 1).answer))
      return card.stats.awaited - before
    }
    // The first read is priced by the quick ones. The next hold two of 5 ms.
    expect(await waits(4)).toBe(1)
    expect(await waits(4)).toBe(2)
    expect(card.beside!.most()).toBe(1)
    end()
  })

  it('ends one that waits for its read, and asks nothing for it', async () => {
    const { card, end } = await warm()
    const before = card.stats.asks
    const one = start(card, 1), two = start(card, 1)
    const refused = expect(two.answer).rejects.toThrow('over')
    await two.own.settle([])
    await refused
    await one.answer
    expect(card.stats.asks - before).toBe(1)
    expect(() => two.own.carry(two.seed, IDENTITY_MATRIX)).toThrow('over')
    expect(card.bufferOf(two.seed)).toBeUndefined()
    expect(card.bufferOf(one.seed)).toBeDefined()
    end()
  })

  it.for([false, true])('reserves one prediction batch and keeps only adopted regions, shared %s', async (shared) => {
    const r = recorder(), frame = storage(r.g.device, 16)
    const card = await cardOn(r.g, [frame, frame], 0.02, cells, undefined, undefined, false, bytes, false)
    const own = shared ? card.beside!.open() : card
    const seed = own.decisive(0, 1)
    const query = (region: number) => ({ q: 0, region, asks: asksOf(region, 1) })
    try {
      const ahead = own.ahead!
      expect(ahead.adopt).toBeDefined()
      const ids: number[] = []
      const make = () => {
        ids.push(own.carry(seed, IDENTITY_MATRIX), own.keep(seed, 0, 2))
        return ids.slice(-2).map(query)
      }
      await ahead.ask(query(seed), make, true)
      const keep = ids[0]!, spare = ids[1]!, saved = card.bufferOf(keep)
      expect(saved).toBeDefined()
      expect(card.bufferOf(spare)).toBeDefined()
      expect(() => ahead.adopt!(card.beside!.open().decisive(0, 3))).toThrow()
      ahead.adopt!(keep)
      await own.ask(0, keep, asksOf(keep, 1))
      expect(card.bufferOf(keep)).toBe(saved)
      expect(card.bufferOf(spare)).toBeUndefined()
      expect(() => ahead.adopt!(spare)).toThrow()
      await ahead.ask(query(keep), make, true)
      ahead.discard!()
      expect(ids.slice(1).map(card.bufferOf)).toEqual([undefined, undefined, undefined])
      expect(card.bufferOf(keep)).toBe(saved)
      await ahead.ask(query(keep), make, true)
      await own.settle([keep])
      expect(card.bufferOf(keep)).toBe(saved)
      expect(ids.slice(1).every((id) => !card.bufferOf(id))).toBe(true)
    } finally {
      card.destroy()
      frame.destroy()
    }
    expect(r.stale).toEqual([])
    expect(r.made.every((b) => b.destroyed)).toBe(true)
  })

  it.for([false, true])('drops reserved regions on a failed vote read, shared %s', async (shared) => {
    const r = recorder(), frame = storage(r.g.device, 16)
    const card = await cardOn(r.g, [frame, frame], 0.02, cells, undefined, undefined, false, 0, false)
    const own = shared ? card.beside!.open() : card
    const seed = own.decisive(0, 1), lost = new Error('mapping failed')
    const create = r.device.createBuffer
    r.device.createBuffer = (d) => {
      const b = create(d)
      if (d.usage & GPUBufferUsage.MAP_READ) b.mapAsync = () => Promise.reject(lost)
      return b
    }
    let child = -1
    try {
      await expect(own.ahead!.ask({ q: 0, region: seed, asks: asksOf(seed, 1) }, () => {
        child = own.carry(seed, IDENTITY_MATRIX)
        return [{ q: 0, region: child, asks: asksOf(child, 1) }]
      }, true)).rejects.toBe(lost)
      expect(child).toBeGreaterThan(seed)
      expect(card.bufferOf(child)).toBeUndefined()
      expect(card.bufferOf(seed)).toBeDefined()
      await own.settle([])
    } finally {
      card.destroy()
      frame.destroy()
    }
    expect(r.stale).toEqual([])
    expect(r.made.every((b) => b.destroyed)).toBe(true)
  })

  it('rejects a backward redraw when the follow ended while its vote was mapping', async () => {
    const r = recorder(), frame = storage(r.g.device, 16)
    let calls = 0
    const card = await cardOn(r.g, [frame, frame, frame], 0.02, cells, undefined, () => {
      if (++calls === 2) void own.settle([])
      return undefined
    }, false, 0, false)
    const own = card.beside!.open()
    const pairs = [5, 4].map((dx) => ({ matrices: [IDENTITY_MATRIX, translation(dx, 0)], supports: [1, 0.05] }))
    const ask = own.ask
    own.ask = async (q, region, asks) => {
      await ask(q, region, asks)
      return { sum: 50, answers: [[[0, 0, 0, 0]]] }
    }
    try {
      await expect(follow(own, pairs, 1, 1, new Set(), false, -1)).rejects.toThrow(/over/)
      expect(card.stats.submits).toBe(1)
    } finally {
      card.destroy()
      frame.destroy()
    }
    expect(r.stale).toEqual([])
    expect(r.made.every((b) => b.destroyed)).toBe(true)
  })

  it('retires the canceled prediction only after sibling submissions have left', async () => {
    const r = recorder({ timestamps: true, rate: () => 1 }), frame = storage(r.g.device, 16)
    let turn = () => {}
    const card = await cardOn(r.g, [frame, frame], 0.02, cells, undefined, () => { turn(); return undefined }, false, 0, false)
    const own = card.beside!.open(), seed = own.decisive(0, 1)
    const sample = { q: 0, region: seed, asks: asksOf(seed, 1) }
    await card.askMany([sample, sample])
    const before = start(card, 1)
    let child = -1, calls = 0, present = false
    const pending = own.ahead!.ask({ q: 0, region: seed, asks: asksOf(seed, 1) }, () => {
      child = own.carry(seed, IDENTITY_MATRIX)
      return [{ q: 0, region: child, asks: asksOf(child, 1) }]
    }, true)
    turn = () => {
      if (++calls !== 2) return
      void own.settle([])
      present = card.bufferOf(child) !== undefined
    }
    try {
      await Promise.all([before.answer, pending])
      expect(present).toBe(true)
      expect(card.bufferOf(child)).toBeUndefined()
      expect(card.bufferOf(seed)).toBeUndefined()
      expect(() => own.ahead!.adopt!(child)).toThrow(/over/)
    } finally {
      card.destroy()
      frame.destroy()
    }
    expect(r.stale).toEqual([])
    expect(r.made.every((b) => b.destroyed)).toBe(true)
  })

  it('makes the regions of a prediction once and gives them back, read or not', async () => {
    let slow = 10
    const { card, end } = await warm(() => slow)
    slow = 617
    await start(card, 1).answer
    const made: number[][] = [[], [], []]
    // each 10 ms at that price, so that each needs a read of its own
    const [one, two, three] = made.map((ids) => {
      const own = card.beside!.open(), seed = own.decisive(0, 1)
      const now = { q: 0, region: seed, asks: asksOf(seed, 1) }
      const answer = own.ahead!.ask(now, () => {
        ids.push(own.carry(seed, IDENTITY_MATRIX))
        return [{ ...now, region: ids.at(-1)! }]
      })
      return { own, answer }
    })
    const over = expect(three!.answer).rejects.toThrow('over')
    expect(await one!.answer).toHaveLength(2)
    expect(await two!.answer).toHaveLength(2)
    expect(made.map((ids) => ids.length)).toEqual([1, 1, 1])
    const there = () => made.map(([id]) => card.bufferOf(id!) !== undefined)
    expect(there()).toEqual([false, false, true])
    await three!.own.settle([])
    await over
    expect(there()).toEqual([false, false, false])
    end()
  })

  it('keeps the regions of one that ends while its read leaves until it has left', async () => {
    let turn = () => {}
    const { r, card, end } = await warm(undefined, () => turn())
    const one = start(card, 1), two = start(card, 1)
    const buffer = card.bufferOf(two.seed)
    let paces = 0, still: unknown
    // before the second submit of the read
    turn = () => {
      if (++paces !== 2) return
      void two.own.settle([])
      still = card.bufferOf(two.seed)
    }
    await Promise.all([one.answer, two.answer])
    expect(still).toBe(buffer)
    expect(card.bufferOf(two.seed)).toBeUndefined()
    const allocated = r.made.filter((b) => b.bytes === bytes).length
    // the next region takes the buffer back
    expect(card.bufferOf(card.beside!.open().decisive(0, 2))).toBe(buffer)
    expect(r.made.filter((b) => b.bytes === bytes)).toHaveLength(allocated)
    end()
  })

  it('asks the player again after a drawing, before the read leaves', async () => {
    const left = new Error('left'), drawing = Promise.withResolvers<void>()
    let turn: () => Promise<void> | void = () => {}
    const { card, end } = await warm(undefined, () => turn())
    const { submits } = card.stats, one = start(card, 1), refused = expect(one.answer).rejects.toBe(left)
    turn = () => drawing.promise
    await nextTask()
    turn = () => { throw left }
    drawing.resolve()
    await refused
    expect(card.stats.submits).toBe(submits)
    end()
  })

  it('sends nothing of a read whose follows all ended while it waited for a drawing', async () => {
    const drawing = Promise.withResolvers<void>()
    let turn: () => Promise<void> | void = () => {}
    const { r, card, end } = await warm(undefined, () => turn())
    const { submits } = card.stats, both = [start(card, 1), start(card, 2)]
    const over = Promise.all(both.map((x) => expect(x.answer).rejects.toThrow('over')))
    turn = () => drawing.promise
    await nextTask()
    // The shot is given up: its follows end and its buffers go. After that the player has nothing against a submit.
    for (const x of both) await x.own.settle([])
    card.destroy()
    turn = () => {}
    drawing.resolve()
    await over
    expect(card.stats.submits).toBe(submits)
    expect(r.stale).toEqual([])
    end()
  })

  it('answers the others when one cannot make its questions', async () => {
    const { card, end } = await warm()
    const own = card.beside!.open(), seed = own.decisive(0, 1)
    const lost = new Error('lost')
    const failed = expect(own.ahead!.ask({ q: 0, region: seed, asks: asksOf(seed, 1) }, () => { throw lost })).rejects.toBe(lost)
    expect((await start(card, 2).answer).answers[0]).toHaveLength(2)
    await failed
    end()
  })
})

describe('the regions of a follow', () => {
  const bytes = 32400 * 4

  it('writes a grid of the host to a buffer that no queued work reads, and reuses it once that work has left', async () => {
    const { g, made, stale } = recorder()
    const card = await cardOn(g, [], 0.02, cells, undefined, () => undefined)
    const read = new Set<GPUBuffer>()
    for (let q = 0; q < 12; q++) {
      const seed = card.decisive(q, 1), other = card.decisive(q, 2)
      for (const id of [seed, other]) expect(read.has(card.bufferOf(id))).toBe(false)
      const grown = card.keep(seed, q, 2)
      expect(card.decisive(q, 1)).toBe(seed)
      for (const id of [seed, other, grown]) read.add(card.bufferOf(id))
      await card.settle([])
      for (const id of [seed, other, grown]) expect(card.bufferOf(id)).toBeUndefined()
      // The work of three rejected follows leaves with the next read.
      if (q % 3 < 2) continue
      expect(card.stats.submits).toBe((q - 2) / 3)
      await card.flushQueued()
      read.clear()
    }
    expect(made.filter((b) => b.bytes === bytes)).toHaveLength(7)
    expect(card.stats).toMatchObject({ submits: 4, paced: 4, awaited: 4 })
    card.destroy()
    expect(made.filter((b) => !b.destroyed)).toEqual([])
    expect(stale).toEqual([])
  })

  it.for(['the card', 'the host'])('follows over a thousand candidates that lead nowhere, their grids on %s', async (where) => {
    const { g, made } = recorder({ timestamps: true })
    // Pairs in reach of each other hold 102 candidates, each in a direction of its own.
    const motion = (i: number) => translation(300 * Math.cos(Math.PI * i / 51), 300 * Math.sin(Math.PI * i / 51))
    const pairs = Array.from({ length: 200 }, (_, q) => ({ matrices: [IDENTITY_MATRIX, ...Array.from({ length: 6 }, (_, k) => motion(6 * q + k))], supports: [0, ...Array<number>(6).fill(0.01)] }))
    const grids = storage(g.device, 16)
    const card = await cardOn(g, [], 0.02, where === 'the card' ? () => ({ buffer: grids, support: 1600 }) : cells, undefined, () => undefined)
    const { follows, kept } = await chains(card, pairs, true)
    expect([follows.length, kept.length]).toEqual([1200, 0])
    expect(follows.every((f) => !f.steps.length)).toBe(true)
    // Nothing was read. Every 128 of them their work leaves, and never without the player's word.
    expect(card.stats).toMatchObject({ asks: 0, submits: 9, paced: 9, awaited: 9 })
    expect(made.filter((b) => b.bytes === bytes).length).toBeLessThan(140)
    card.destroy()
    grids.destroy()
    expect(made.filter((b) => !b.destroyed)).toEqual([])
  })

  it('borrows the pair counts, expands only a seed and combines other counts directly with the live region', async () => {
    const { g, calls, made } = recorder()
    const pair = storage(g.device, 13 * bytes)
    const card = await cardOn(g, [], 0.02, (_, k) => ({ buffer: pair, support: 8192 + k }))
    const before = calls.length
    const seed = card.decisive(0, 12)
    expect(card.decisive(0, 12)).toBe(seed)
    expect(card.decisiveSum(0, 12)).toBe(8204 / 16)
    const kept = card.keep(seed, 0, 1)
    expect(card.bufferOf(kept)).not.toBe(card.bufferOf(seed))
    expect(made.filter((b) => b.bytes === bytes)).toHaveLength(2)
    expect(calls.slice(before).filter((s) => s.startsWith('  dispatchWorkgroups'))).toEqual(['  dispatchWorkgroups 127 1 1', '  dispatchWorkgroups 127 1 1'])
    expect(calls.slice(before).filter((s) => s.startsWith('writeBuffer') && s.includes(` ${bytes} `))).toEqual([])
    expect(card.stats.submits).toBe(0)
    await card.settle([])
    expect(card.bufferOf(seed)).toBeUndefined()
    expect(card.stats.submits).toBe(0)
    const again = card.decisive(0, 12)
    expect(again).not.toBe(seed)
    await card.settle([again])
    expect(card.stats).toMatchObject({ reads: 1, submits: 1, readBytes: bytes })
    expect(calls.slice(before).filter((s) => s.startsWith('  dispatchWorkgroups'))).toHaveLength(3)
    card.destroy()
    expect(made.filter((b) => !b.destroyed).map((b) => b.bytes)).toEqual([13 * bytes])
    pair.destroy()
  })

  it('discards speculative GPU seed expansions without caching a returned buffer', async () => {
    const { g, made } = recorder()
    const pair = storage(g.device, 3 * bytes)
    const card = await cardOn(g, [], 0.02, () => ({ buffer: pair, support: 64 }))
    const seed = card.decisive(0, 1)
    const query = (region: number) => ({ q: 0, region, asks: [] })
    let temporary = -1
    await card.ahead!.ask(query(seed), () => {
      temporary = card.decisive(0, 2)
      return [query(temporary), query(card.keep(seed, 0, 2))]
    })
    expect(card.bufferOf(temporary)).toBeUndefined()
    expect(card.bufferOf(seed)).toBeDefined()
    const retry = card.decisive(0, 2)
    expect(retry).not.toBe(temporary)
    expect(card.bufferOf(retry)).toBeDefined()
    expect(made.filter((b) => b.bytes === bytes)).toHaveLength(3)
    card.destroy()
    pair.destroy()
    expect(made.filter((b) => !b.destroyed)).toEqual([])
  })

  it('pins only whole regions across follows without a wait, submits their work with the next read and transfers each once', async () => {
    const { g, calls, made } = recorder()
    const pair = storage(g.device, 3 * bytes)
    const card = await cardOn(g, [], 0.02, () => ({ buffer: pair, support: 16 }), undefined, () => undefined, false, 3 * bytes - 1)
    const next = await cardOn(g, [], 0.02, cells)
    const seed = card.decisive(0, 1)
    const first = card.carry(seed, IDENTITY_MATRIX)
    const saved = card.bufferOf(first)
    await card.settle([first, first])
    expect(card.stats).toMatchObject({ submits: 0, paced: 0, reads: 0, readBytes: 0 })
    const second = card.decisive(0, 2)
    const last = card.keep(second, 0, 1)
    const secondBuffer = card.bufferOf(second)
    expect(secondBuffer).not.toBe(saved)
    await card.settle([first, second, last, last])
    expect(card.stats).toMatchObject({ submits: 1, paced: 1, reads: 1, readBytes: bytes })
    await card.settle([])
    const before = calls.length
    const one = card.transferTo(first, next)
    const two = card.transferTo(second, next)
    expect(calls).toHaveLength(before)
    expect(next.bufferOf(one)).toBe(saved)
    expect(next.bufferOf(two)).toBe(secondBuffer)
    expect(card.bufferOf(first)).toBeUndefined()
    const three = card.transferTo(last, next)
    expect(next.bufferOf(three)).toBeDefined()
    expect(calls.slice(before).filter((s) => s.startsWith('writeBuffer') && s.includes(` ${bytes} `))).toHaveLength(1)
    expect(() => card.transferTo(first, next)).toThrow(/settled/)
    expect(() => card.transferTo(last, next)).toThrow(/settled/)
    card.destroy()
    pair.destroy()
    expect(made.filter((b) => !b.destroyed && b.bytes === bytes)).toHaveLength(3)
    next.destroy()
    expect(made.filter((b) => !b.destroyed)).toEqual([])
    for (const b of made) expect(calls.filter((s) => s === `destroy #${b.id}`)).toHaveLength(1)
  })

  it('returns an overflowed host seed to the pool even when the same follow also uses GPU counts', async () => {
    const { g, made } = recorder()
    const pair = storage(g.device, 3 * bytes)
    const weights = cells()
    weights[0] = 0.625
    const card = await cardOn(g, [], 0.02, (_, k) => k === 1 ? weights : { buffer: pair, support: 7 }, undefined, undefined, false, bytes)
    const raw = card.decisive(0, 2), host = card.decisive(0, 1)
    expect(card.decisiveSum(0, 2)).toBe(7 / 16)
    expect(card.decisiveSum(0, 1)).toBe(0.625)
    const buffer = card.bufferOf(host)
    await card.settle([raw, host])
    expect(card.bufferOf(host)).toBeUndefined()
    expect(card.bufferOf(raw)).toBeDefined()
    const retry = card.decisive(0, 1)
    expect(retry).not.toBe(host)
    expect(card.bufferOf(retry)).toBe(buffer)
    expect(await card.region(host)).toHaveLength(32400)
    expect(card.stats).toMatchObject({ reads: 1, readBytes: bytes })
    card.destroy()
    pair.destroy()
    expect(made.filter((b) => !b.destroyed)).toEqual([])
  })

  it('leaves a cancelled follow with no transferable region or ownership of the borrowed counts', async () => {
    const { g, made } = recorder()
    const pair = storage(g.device, 2 * bytes)
    // no room for a region on the card: a settle reads it back
    const card = await cardOn(g, [], 0.02, () => ({ buffer: pair, support: 16 }), undefined, () => { throw new Error('left') }, false, bytes - 1)
    const next = await cardOn(g, [], 0.02, cells)
    const seed = card.decisive(0, 1)
    await expect(card.settle([seed])).rejects.toThrow('left')
    expect(() => card.transferTo(seed, next)).toThrow(/settled/)
    expect(card.stats.submits).toBe(0)
    card.destroy()
    next.destroy()
    expect(made.filter((b) => !b.destroyed).map((b) => b.bytes)).toEqual([2 * bytes])
    pair.destroy()
  })

  it('shares one readback across distinct surviving regions without overlapping their cells', async () => {
    const r = recorder({ timestamps: true })
    const card = await cardOn(r.g, [], 0.02, cells)
    const a = card.put(cells()), b = card.put(cells())
    await card.settle([a, b, a])
    const first = await card.region(a), second = await card.region(b)
    expect(first.buffer === second.buffer).toBe(true)
    expect(second.byteOffset - first.byteOffset).toBe(first.byteLength)
    expect(first.length).toBe(32400)
    expect(second.length).toBe(first.length)
    expect(card.stats.reads).toBe(1)
    card.destroy()
    expect(r.made.filter((b) => !b.destroyed)).toEqual([])
  })

  it('submits what makes a region before another card gets it', async () => {
    const { g, calls, made } = recorder()
    const card = await cardOn(g, [], 0.02, cells, undefined, undefined, false, bytes)
    const next = await cardOn(g, [], 0.02, cells)
    const carried = card.carry(card.decisive(0, 1), IDENTITY_MATRIX)
    // more parameters than the card keeps for the shot: the rest goes with the submit
    for (let i = 0; i < 200; i++) card.params({ mats: i })
    await card.settle([carried])
    expect(card.stats.submits).toBe(0)
    const id = next.carry(card.transferTo(carried, next), IDENTITY_MATRIX)
    expect(card.stats.submits).toBe(1)
    const from = calls.length
    await next.region(id)
    expect(calls.slice(from).filter((c) => c.startsWith('submit'))).toHaveLength(1)
    card.destroy()
    next.destroy()
    expect(made.filter((b) => !b.destroyed)).toEqual([])
  })

  it('releases queued uniforms when the player cancels before a submit', async () => {
    const r = recorder({ timestamps: true })
    const frame = storage(r.g.device, 16)
    const card = await cardOn(r.g, [frame, frame], 0.02, cells, undefined, () => { throw new Error('left') })
    const region = card.carry(card.decisive(0, 1), IDENTITY_MATRIX)
    await expect(card.ask(0, region, [{ seen: region, base: null, ms: [IDENTITY_MATRIX] }])).rejects.toThrow('left')
    card.destroy()
    frame.destroy()
    expect(r.made.filter((b) => !b.destroyed)).toEqual([])
  })
})

it('copies exactly seven vote words per slot, apart from the total and from the mapped view', async () => {
  const { g } = recorder()
  const frame = storage(g.device, 16)
  const card = await cardOn(g, [frame, frame], 0.02, cells)
  try {
    const seen = card.fresh()
    const asks = [{ seen, base: null, ms: [translation(1, 0), translation(2, 0)] }]
    const group = card.queue([{ q: 0, region: seen, asks }])
    const at = 12, data = new ArrayBuffer(at + 3 * 64)
    const sums = new Float32Array(data, at, 24), counts = new Uint32Array(data, at + 96, 24)
    sums.set([37, 1, -0, 2, 3, 4, 5, 6, 100, 8, 9, 10, 11, 12, 13, 14, 999], 7)
    counts.set([31, 32, 33, 34, 35, 36, 37, 200, 41, 42, 43, 44, 45, 46, 0xffffffff, 300], 8)
    using views = vi.spyOn(Uint32Array.prototype, 'subarray')
    const got = group.answers(data, at)
    expect(views).not.toHaveBeenCalled()
    new Uint8Array(data).fill(0)
    expect(got[0]!.sum).toBe(37)
    expect(card.last.parts).toEqual([[
      { sums: [1, -0, 2, 3, 4, 5, 6], counts: [31, 32, 33, 34, 35, 36, 37] },
      { sums: [8, 9, 10, 11, 12, 13, 14], counts: [41, 42, 43, 44, 45, 46, 0xffffffff] },
    ]])
  } finally { card.destroy(); frame.destroy() }
})

it('keeps changing frame and region bindings separate from fixed vote passes', async () => {
  const { g, stale } = recorder()
  const frames = Array.from({ length: 3 }, () => storage(g.device, 16))
  const card = await cardOn(g, frames, 0.02, cells)
  using create = vi.spyOn(g.device, 'createBindGroup')
  try {
    for (const q of [0, 1]) {
      const region = card.fresh()
      create.mockClear()
      await card.ask(q, region, [{ seen: region, base: null, ms: [translation(1 + q, 0)] }])
      const current = create.mock.calls.map(([d]) => [...d.entries].map(e => (e.resource as GPUBufferBinding).buffer))
      expect(current).toHaveLength(q ? 2 : 5)
      expect(current.filter(bindings => bindings.includes(card.bufferOf(region)))).toHaveLength(2)
      expect(current.some(bindings => bindings.includes(frames[q]!) && bindings.includes(frames[q + 1]!))).toBe(true)
    }
    expect(stale).toEqual([])
  } finally { card.destroy(); for (const b of frames) b.destroy() }
})

it('keeps the full parameter tuple when one field outgrows the common vote key', async () => {
  const { g } = recorder()
  const card = await cardOn(g, [], 0.02, cells)
  try {
    const fields = [{}, { hold: 1 }, { count: 1 }, { slot: 1 }, { mats: 1 }, { axes: 1 },
      { count: 64 }, { slot: 64 }, { hold: 2 }, { axes: 65536 }, { axes: -2147483648 },
      { mats: 1024 }, { count: 0.5 }, { slot: 2, hold: 1 }, { slot: 2, hold: 1, p3: 1e-11 }]
    const buffers = fields.map(card.params)
    expect(new Set(buffers).size).toBe(fields.length)
    for (const [i, field] of fields.entries()) expect(card.params(field)).toBe(buffers[i])
  } finally { card.destroy() }
})

it.for([true, false])('charges the gap and measures only the requested final pass with timestamps %s', async (timestamps) => {
  const r = recorder({ timestamps, gap: 31000, rate: () => 250000 })
  const frame = storage(r.g.device, 16)
  const card = await cardOn(r.g, [frame], 0.02, () => new Float32Array(32400))
  card.passOf().dispatchWorkgroups(2)
  card.timeTail()
  card.passOf().dispatchWorkgroups(3)
  expect((await card.flush([[frame, 0, 4]])).byteLength).toBe(4)
  expect(card.stats.lastTail).toBe(timestamps ? 0.75 : -1)
  expect(card.stats.lastGpu).toBe(timestamps ? 1.281 : -1)
  expect(card.stats.timed).toBe(Number(timestamps))
  expect(card.stats.awaited).toBe(1)
  expect(card.stats.readBytes).toBe(timestamps ? 36 : 4)
  card.passOf().dispatchWorkgroups(1)
  await card.flushQueued()
  expect(card.stats.lastTail).toBe(-1)
  expect(card.stats.gpuMs).toBeCloseTo(timestamps ? 1.531 : 0, 9)
  expect(card.stats.longestGpu).toBe(timestamps ? 1.281 : 0)
  expect(card.stats.readBytes).toBe(timestamps ? 52 : 4)
  card.destroy()
  frame.destroy()
  expect(r.made.filter((b) => !b.destroyed)).toEqual([])
})

it('discards out-of-order pass timings and never carries a split into another submission', async () => {
  const r = recorder({ timestamps: true, rate: () => 250000 })
  const create = r.device.createBuffer
  r.device.createBuffer = (desc) => {
    const b = create(desc)
    if ((desc.usage & GPUBufferUsage.MAP_READ) && desc.size === 32) {
      const get = b.getMappedRange
      b.getMappedRange = () => {
        const bytes = get()
        new BigUint64Array(bytes).set([0n, 600000n, 500000n, 750000n])
        return bytes
      }
    }
    return b
  }
  const frame = storage(r.g.device, 16)
  const card = await cardOn(r.g, [frame], 0.02, cells)
  const two = () => {
    card.passOf().dispatchWorkgroups(2)
    card.timeTail()
    card.passOf().dispatchWorkgroups(1)
  }
  two()
  await card.flushQueued()
  expect(card.stats.lastGpu).toBe(0.75)
  expect(card.stats.lastTail).toBe(-1)
  two()
  const carried = card.take()
  r.g.device.queue.submit(carried.buffers)
  carried.done()
  card.passOf().dispatchWorkgroups(1)
  await card.flushQueued()
  expect(card.stats.lastGpu).toBe(0.25)
  expect(card.stats.lastTail).toBe(-1)
  expect(card.stats.readBytes).toBe(48)
  card.destroy()
  frame.destroy()
  expect(r.stale).toEqual([])
  expect(r.made.filter((b) => !b.destroyed)).toEqual([])
})

it.for([false, true])('omits point counters only on the live vote pipelines, full luma %s', async (full) => {
  const r = recorder()
  const { device } = r.g
  const frame = storage(device, 16)
  using build = vi.spyOn(device, 'createComputePipelineAsync')
  for (const details of [true, false, true]) {
    const card = await cardOn(r.g, [frame, frame], 0.02, cells, undefined, undefined, full, 0, details)
    const zero = r.calls.find(line => line.startsWith('createComputePipelineAsync ') && line.includes(' zero '))!.split(' ')[1]
    try {
      const region = card.put(cells())
      const at = r.calls.length
      const m = translation(2, 0)
      await card.ask(0, region, [{ seen: region, base: null, ms: [m] }])
      const batch = card.queue([null, translation(1, 0)].map(base => ({ q: 0, region, asks: [{ seen: region, base, ms: [m] }] })), false)
      batch.answers(await card.flush(batch.reads))
      await card.owned([{ q: 0, own: m, others: [], hold: false }])
      expect(r.calls.slice(at).filter(line => line === `  setPipeline ${zero}`)).toHaveLength(details ? 3 : 1)
    } finally {
      card.destroy()
    }
  }
  for (const entry of ['vote', 'votePair']) {
    const made = build.mock.calls.map(([d]) => d).filter(d => d.label === entry)
    expect(made.map(d => d.compute.constants?.COUNT_POINTS ?? 1)).toEqual([1, 0])
    expect(made.map(d => d.compute.constants?.FULL_LUMA ?? 0)).toEqual([Number(full), Number(full)])
  }
  expect(build.mock.calls).toHaveLength(13)
  frame.destroy()
  expect(r.stale).toEqual([])
  expect(r.made.every(b => b.destroyed)).toBe(true)
})
