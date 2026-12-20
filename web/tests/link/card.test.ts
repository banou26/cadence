import { describe, expect, it } from 'vite-plus/test'

import { storage } from '../../src/device.ts'
import { cardOn, matrixWords } from '../../src/link/card.ts'
import { follow, mul } from '../../src/link/chains.ts'
import { tracksOn } from '../../src/link/tracks.ts'
import { IDENTITY_MATRIX, translation, type Matrix } from '../../src/seeds/host.ts'
import { recorder } from '../render/recorder.ts'

const cells = () => new Float32Array(32400)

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
    expect(r.made.filter((b) => !b.destroyed && b.bytes === 8100 * 3 * 4)).toHaveLength(kind === 'fast' ? 16 : 1)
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
      expect(card.stats).toMatchObject({ submits: 5, reads: 5, asks: 5 })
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

describe('the regions of a follow', () => {
  const bytes = 32400 * 4

  it('reuses the uploaded grids of rejected follows when the borrowed grids fill the budget', async () => {
    const { g, made } = recorder()
    const weights = cells()
    const card = await cardOn(g, [], 0.02, () => weights)
    for (let q = 0; q < 12; q++) {
      const seed = card.decisive(q, 1)
      const grown = card.keep(seed, q, 2)
      expect(card.decisive(q, 1)).toBe(seed)
      expect(card.decisive(q, 2)).not.toBe(grown)
      await card.settle([])
      expect(card.bufferOf(seed)).toBeUndefined()
      expect(card.bufferOf(grown)).toBeUndefined()
    }
    expect(made.filter((b) => b.bytes === bytes)).toHaveLength(3)
    expect(card.stats.submits).toBe(0)
    card.destroy()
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

  it('submits the final carry, pins only whole regions across follows and transfers each once', async () => {
    const { g, calls, made } = recorder()
    const pair = storage(g.device, 3 * bytes)
    const card = await cardOn(g, [], 0.02, () => ({ buffer: pair, support: 16 }), undefined, () => undefined, false, 3 * bytes - 1)
    const next = await cardOn(g, [], 0.02, cells)
    const seed = card.decisive(0, 1)
    const first = card.carry(seed, IDENTITY_MATRIX)
    const saved = card.bufferOf(first)
    await card.settle([first, first])
    expect(card.stats).toMatchObject({ submits: 1, paced: 1, reads: 0, readBytes: 0 })
    const second = card.decisive(0, 2)
    const last = card.keep(second, 0, 1)
    const secondBuffer = card.bufferOf(second)
    expect(secondBuffer).not.toBe(saved)
    await card.settle([first, second, last, last])
    expect(card.stats).toMatchObject({ submits: 2, paced: 2, reads: 1, readBytes: bytes })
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
    const card = await cardOn(g, [], 0.02, () => ({ buffer: pair, support: 16 }), undefined, () => { throw new Error('left') }, false, bytes)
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

  it('drops the unobserved carry of a rejected chain before its buffer is reused', async () => {
    const r = recorder({ timestamps: true })
    const card = await cardOn(r.g, [], 0.02, cells, undefined, () => undefined)
    const seed = card.decisive(0, 1)
    const old = card.carry(seed, IDENTITY_MATRIX)
    const buffer = card.bufferOf(old)
    const before = r.calls.length
    await card.settle([])
    expect(r.calls.slice(before).filter((s) => s.startsWith('writeBuffer'))).toEqual([])
    expect(card.stats.submits).toBe(0)
    expect(card.stats.paced).toBe(0)
    const next = card.put(cells())
    expect(card.bufferOf(next)).toBe(buffer)
    expect(card.bufferOf(seed)).not.toBe(buffer)
    await card.settle([next])
    expect(await card.region(next)).toHaveLength(32400)
    expect(card.stats.submits).toBe(1)
    expect(card.stats.reads).toBe(1)
    expect(card.stats.timed).toBe(0)
    card.destroy()
    expect(r.made.filter((b) => !b.destroyed)).toEqual([])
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
