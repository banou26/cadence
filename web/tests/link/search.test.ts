import { describe, expect, it, vi } from 'vite-plus/test'

import { storage } from '../../src/device.ts'
import { roundEven } from '../../src/host.ts'
import { cardOn } from '../../src/link/card.ts'
import { dfWords, lossInvs, updateOf } from '../../src/link/measure.ts'
import { bandRows, bestOf, costAfter, freePoints, partsOf, pointsOf, reachOf, searchCuts, tooFew, tracksOn } from '../../src/link/tracks.ts'
import { searchOf } from '../../src/link/solve.ts'
import { askTap, tapStop } from '../../src/stages.ts'
import { recorder, watch } from '../render/recorder.ts'

// (wire2, T3: the review of eb93f31) the host's rules of the tracks' card (src/link/tracks.ts `_search`, src/link/
// measure.ts `_align`), with made up numbers, each red under the mutation the review named: no golden folder, no card.

const f32 = Math.fround

describe('the search reads', () => {
  it('counts an insufficient mask without expanding its coordinates', async () => {
    const r = recorder()
    const frame = storage(r.g.device, 16)
    const card = await cardOn(r.g, [frame, frame], 0.02, () => new Float32Array(32400))
    const tr = await tracksOn(r.g, card, [frame, frame], () => frame, 0.02)
    const region = card.put(new Float32Array(32400)), flush = card.flush
    card.flush = async (asked) => {
      const data = await flush(asked)
      const mask = new Uint32Array(data)
      mask.fill(0xffffffff, 0, 62)
      mask[mask.length - 1] = 32767
      return data
    }
    try {
      using arrays = vi.spyOn(Uint16Array.prototype, 'subarray')
      const found = await tr.ops.search(0, [1, 0, 1, 0, 1, 0, 0, 0, 1], region, [], 'translation')
      expect(found).toBeNull()
      expect(tr.stats.free).toEqual([1999])
      expect(arrays).not.toHaveBeenCalled()
    } finally {
      tr.destroy()
      card.destroy()
      frame.destroy()
    }
    expect(r.stale).toEqual([])
  })

  it.for([0, 1, 3, 7, 8, 4])('omits both fits only for a rejected window edge, first minimum %i', async (best) => {
    const r = recorder({ timestamps: true, rate: () => 10 })
    const frame = storage(r.g.device, 16)
    const card = await cardOn(r.g, [frame, frame], 0.02, () => new Float32Array(32400))
    const tr = await tracksOn(r.g, card, [frame, frame], () => frame, 0.02)
    const region = card.put(new Float32Array(32400)), flush = card.flush
    const m = [1, 0, 1, 0, 1, 0, 0, 0, 1]
    card.flush = async (asked) => {
      const data = await flush(asked)
      if (asked[0]![2] === 64800) new Uint32Array(data).fill(0xffffffff, 0, 64)
      else {
        const costs = new Float32Array(data)
        for (let k = 0; k < 9; k++) costs.set([k === best || k === 8 ? 0 : 1, 2048], 2 * k)
      }
      return data
    }
    try {
      await searchOf(tr.ops, 0, m, region, [], 'translation')
      const measured = tr.align.stats.calls
      expect(measured).toBe(best === 4 ? 2 : 0)
      const raw = await tr.ops.search(0, m, region, [], 'translation')
      expect(raw?.best).toEqual([best % 3 - 1, Math.floor(best / 3) - 1])
      expect(tr.align.stats.calls).toBe(measured + 2)
      askTap({ type: 'diagnostic-stages', on: true }, () => {})
      await searchOf(tr.ops, 0, m, region, [], 'translation')
      expect(tr.align.stats.calls).toBe(measured + 4)
    } finally {
      tapStop()
      tr.destroy()
      card.destroy()
      frame.destroy()
    }
    expect(r.stale).toEqual([])
    expect(r.made.filter((b) => !b.destroyed)).toEqual([])
  })

  it.for([[0, 0], [0, 1999], [1, 2000], [600, 2000]] as const)('reads only the packed mask and the final cost table (shift %i, points %i)', async ([dx, count]) => {
    const r = recorder({ timestamps: true, rate: () => 10 })
    const frame = storage(r.g.device, 16)
    const card = await cardOn(r.g, [frame, frame], 0.02, () => new Float32Array(32400))
    const tr = await tracksOn(r.g, card, [frame, frame], () => frame, 0.02)
    const region = card.put(new Float32Array(32400))
    const flush = card.flush, words = 30 * 540
    const reads: number[][] = []
    card.flush = async (asked) => {
      const data = await flush(asked)
      reads.push(asked.map((a) => a[2]))
      if (reads.length === 1) {
        const packed = new Uint32Array(data)
        for (let i = 0; i < count; i++) packed[i >>> 5] = packed[i >>> 5]! | (1 << (i & 31))
      }
      return data
    }
    const m = [1, 0, dx, 0, 1, 0, 0, 0, 1]
    const before = r.calls.length, allocated = r.made.length
    const found = await tr.ops.search(0, m, region, [], 'translation')
    const levels = r.made.slice(allocated)
    const half = levels.filter((b) => b.bytes === 2 * 960 * 540 * 4)
    const full = levels.filter((b) => b.bytes === 2 * 1920 * 1080 * 4)
    expect(half).toHaveLength(count >= 2000 ? 1 : 0)
    expect(half.every((b) => b.destroyed)).toBe(true)
    expect(full).toHaveLength(count >= 2000 ? 1 : 0)
    expect(full.every((b) => !b.destroyed)).toBe(true)
    expect(r.stale).toEqual([])
    tr.destroy()
    card.destroy()
    frame.destroy()
    const work = r.calls.slice(before)
    expect(work.filter((line) => line.startsWith('writeBuffer ') && / (2073600|129600) /.test(line))).toEqual([])
    expect(work.filter((line) => line.startsWith('copyBufferToBuffer ') && line.endsWith(' 2073600'))).toEqual([])
    const split = r.calls.find((line) => line.startsWith('createComputePipelineAsync ') && line.includes(' tracks splitFree '))?.split(' ')[1]
    const events = work.filter((line) => line.startsWith('  setPipeline') || line.startsWith('  dispatchWorkgroups'))
    const quarter = r.calls.find((line) => line.startsWith('createComputePipelineAsync ') && line.includes(' tracks quarter '))?.split(' ')[1]
    expect(events.filter((line) => line === `  setPipeline ${quarter}`)).toHaveLength(count >= 2000 ? 2 : 0)
    const partitions = events.flatMap((line, i) => line === `  setPipeline ${split}` ? [events[i + 1]] : [])
    expect(partitions).toEqual(dx ? ['  dispatchWorkgroups 254 1'] : [])
    expect(reads[0]).toEqual([words * 4])
    expect(tr.stats.free).toEqual([count])
    expect(found !== null).toBe(Boolean(dx))
    const bands = dx === 600 ? 2 : dx ? 1 : 0
    if (dx) expect(reads[1]).toEqual([(2 * reachOf(m) + 1) ** 2 * 8])
    expect(card.stats.submits).toBe(1 + bands)
    expect(card.stats.reads).toBe(dx ? 2 : 1)
    expect(card.stats.timed).toBe(card.stats.submits)
    expect(card.stats.readBytes).toBe(64800 + (dx ? (2 * reachOf(m) + 1) ** 2 * 8 + 16 : 0) + 16 * card.stats.submits)
    expect(r.made.filter((b) => !b.destroyed)).toEqual([])
  })
})

it('charges both conversions once when pricing the rows after a three by three search', async () => {
  const r = recorder({ timestamps: true, gap: 1000, rate: (name) =>
    name === 'tracks quarter' ? 500 : name === 'tracks cost' ? 1000 : 10 })
  const bands = watch(r, 15)
  const frame = storage(r.g.device, 16)
  const card = await cardOn(r.g, [frame, frame], 0.02, () => new Float32Array(32400))
  const tr = await tracksOn(r.g, card, [frame, frame], () => frame, 0.02)
  const region = card.put(new Float32Array(32400))
  const flush = card.flush
  card.flush = async (reads) => {
    const data = await flush(reads)
    if (reads[0]![2] === 64800) new Uint32Array(data).fill(0xffffffff, 0, 563)
    return data
  }
  for (const dx of [1, 217]) await tr.ops.search(0, [1, 0, dx, 0, 1, 0, 0, 0, 1], region, [], 'translation')
  const sent = bands().filter((b) => b.label === 'tracks cost')
  // Two 510-group conversions and the 1 us pass gap cost 0.511 ms.
  // Nine shifts cost 0.009 ms. Charge one extra clock tick on each part.
  expect(sent.map((b) => [b.words[2], b.across, b.down])).toEqual([[0, 3, 3], [0, 111, 42], [42, 111, 43], [85, 111, 26]])
  expect(card.stats.submits).toBe(6)
  expect(card.stats.awaited).toBe(6)
  expect(card.stats.timed).toBe(6)
  expect(card.stats.reads).toBe(4)
  expect(tr.stats.costLongest).toBeCloseTo(0.511 + 42 * 111 * 0.001, 9)
  tr.destroy()
  card.destroy()
  frame.destroy()
  expect(r.stale).toEqual([])
  expect(r.made.filter((b) => !b.destroyed)).toEqual([])
})

it('reuses a single packed buffer and dispatches after both neighbour checks, including on cancellation', async () => {
  const r = recorder()
  const frame = storage(r.g.device, 16)
  const frames = [frame, frame, frame]
  let cancel = false
  const card = await cardOn(r.g, frames, 0.02, () => new Float32Array(32400), undefined, () => {
    if (cancel) throw new Error('cancelled')
  })
  const tr = await tracksOn(r.g, card, frames, () => frame, 0.02)
  const region = card.put(new Float32Array(32400))
  const m = [1, 0, 0, 0, 1, 0, 0, 0, 1]
  const search = () => tr.ops.search(1, m, region, [[m, m, m]], 'translation')
  const live = () => r.made.filter((b) => !b.destroyed && b.bytes === 64800)
  expect(live()).toHaveLength(0)
  expect(await search()).toBeNull()
  const packed = live()
  expect(packed).toHaveLength(1)
  expect(await search()).toBeNull()
  expect(live()).toEqual(packed)
  const labels = new Map<string, string>()
  const passes: string[] = []
  for (const line of r.calls) {
    const p = /^createComputePipelineAsync (#\d+) (?:tracks )?(\w+) layout /.exec(line)
    if (p) labels.set(p[1]!, p[2]!)
    const use = /^  setPipeline (#\d+)$/.exec(line)
    if (use) passes.push(labels.get(use[1]!)!)
  }
  const order = ['prepareAxes', 'free', 'prepareAxes', 'free', 'prepareAxes', 'free', 'packFree']
  expect(passes).toEqual([...order, ...order])
  cancel = true
  await expect(search()).rejects.toThrow('cancelled')
  expect(card.stats).toMatchObject({ reads: 2, submits: 2, readBytes: 2 * 64800 })
  tr.destroy()
  card.destroy()
  frame.destroy()
  expect(r.made.filter((b) => !b.destroyed)).toEqual([])
})

it('visits every set bit in raster order, including bit 31 and both ends of every row', () => {
  const mask = new Uint32Array(30 * 540)
  const ys: number[] = [], xs: number[] = []
  for (let y = 0; y < 540; y++) for (let x = 0; x < 960; x++) {
    if (x > 0 && x < 959 && y > 0 && y < 539 && (x * 43 + y * 37) % 31) continue
    const i = y * 30 + (x >>> 5)
    mask[i] = mask[i]! | (1 << (x & 31))
    ys.push(y)
    xs.push(x)
  }
  const points = freePoints(mask)
  expect(points.ys).toEqual(Uint16Array.from(ys))
  expect(points.xs).toEqual(Uint16Array.from(xs))
  expect(points.ys.buffer).toBe(points.xs.buffer)
  expect(points.ys.buffer.byteLength).toBe(4 * ys.length)
  expect(freePoints(mask.fill(0))).toEqual({ ys: new Uint16Array(), xs: new Uint16Array() })
  expect(() => freePoints(mask.subarray(1))).toThrow(RangeError)
})

it('uses the first key of each later third, preserving raster ties on both axes', () => {
  for (const [cols, rows] of [[960, 4], [3, 540], [13, 13], [32, 32], [1, 3], [3, 1]] as const) {
    const ys: number[] = [], xs: number[] = []
    for (let y = 540 - rows; y < 540; y++) for (let x = 960 - cols; x < 960; x++) {
      ys.push(y)
      xs.push(x)
    }
    for (let drop = 0; drop < 3 && ys.length >= 3; drop++) {
      const [byX, first, second] = searchCuts(Uint16Array.from(ys), Uint16Array.from(xs))
      if (cols === rows && !drop) expect(byX).toBe(0)
      const parts = partsOf(ys, xs)
      for (const [part, indices] of parts.entries()) for (const i of indices) {
        const key = byX ? xs[i]! * 540 + ys[i]! : ys[i]! * 960 + xs[i]!
        if ((key < first! ? 0 : key < second! ? 1 : 2) !== part) throw new Error(`Wrong part at ${i} of ${ys.length}`)
      }
      ys.shift()
      xs.shift()
    }
  }
})

it('retains raster-order rounding when the two axes have equal integer variance', () => {
  // Removing the origin from a 46 by 46 square leaves identical histograms.
  // The ordered sum of squared deviations is slightly greater for x.
  const xs = Uint16Array.from({ length: 2115 }, (_, i) => (i + 1) % 46)
  const ys = Uint16Array.from({ length: 2115 }, (_, i) => Math.floor((i + 1) / 46))
  expect(Array.from(searchCuts(ys, xs))).toEqual([1, 15 * 540 + 16, 30 * 540 + 31, 0])
})

describe('_search on the host', () => {
  it('stops under 2,000 free points, not at 2,000', () => {
    expect(tooFew(1999)).toBe(true)
    expect(tooFew(2000)).toBe(false)
  })
  it('its least cost: a shift whose inside count is exactly half the points counts', () => {
    // n = 10 points: shift 0 counted by 6 (mean 2), shift 1 by exactly 5 (mean 1), shift 2 by 4 (mean 0.5: too few)
    const c = Float32Array.from([12, 6, 5, 5, 2, 4])
    expect(bestOf(c, 10)).toBe(1)
    // the first of equals
    expect(bestOf(Float32Array.from([5, 5, 5, 5]), 10)).toBe(0)
  })
  it('its points: every len // 16384-th, floor not ceil; rounded half to even', () => {
    const n = 2 * 16384 + 1
    const ys = Uint16Array.from({ length: n }, (_, i) => i % 540), xs = Uint16Array.from({ length: n }, (_, i) => i % 960)
    expect(pointsOf(ys, xs, [1, 0, 0, 0, 1, 0, 0, 0, 1]).length / 4).toBe(16385)
    // free point (x 1, y 0): (2 x + 0.5 - 1.5) / 4 = 0.25 and -0.25; a start moved by 1 px: (3.5 - 1.5) / 4 = 0.5 rounds
    // to 0, by 3 px: 1, by 5 px: 1.5 rounds to 2
    const at = (s: number[]) => Array.from(pointsOf(Uint16Array.of(0), Uint16Array.of(1), s))
    expect(at([1, 0, 1, 0, 1, 0, 0, 0, 1])).toEqual([0, 0, 0, 0])
    expect(at([1, 0, 3, 0, 1, 0, 0, 0, 1])).toEqual([0, 0, 1, 0])
    expect(at([1, 0, 5, 0, 1, 0, 0, 0, 1])).toEqual([0, 0, 2, 0])
    expect([roundEven(0.5), roundEven(1.5), roundEven(2.5), roundEven(-0.5), roundEven(-1.5)]).toEqual([0, 2, 2, -0, -2])
  })
  it('packs a full mask in raster order and writes the rounded coordinates directly as signed words', () => {
    const { ys, xs } = freePoints(new Uint32Array(30 * 540).fill(0xffffffff))
    expect(ys.length).toBe(960 * 540)
    expect([ys[959], xs[959], ys[960], xs[960], ys.at(-1), xs.at(-1)]).toEqual([0, 959, 1, 0, 539, 959])
    const pts = pointsOf(ys, xs, [1, 0, -5, 0, 1, 9, 0, 0, 1])
    const stride = Math.floor(ys.length / 16384)
    expect(pts).toBeInstanceOf(Int32Array)
    expect(pts.length).toBe(4 * Math.ceil(ys.length / stride))
    for (let i = 0; i < pts.length / 4; i++) {
      const p = i * stride, x = p % 960, y = Math.floor(p / 960)
      if (pts[4 * i] !== Math.round(x / 2 - 0.25) || pts[4 * i + 1] !== Math.round(y / 2 - 0.25) ||
        pts[4 * i + 2] !== roundEven(x / 2 - 1.5) || pts[4 * i + 3] !== roundEven(y / 2 + 2)) {
        throw new Error(`Wrong sample at ${i} of ${ys.length}`)
      }
    }
  })

  it('its parts: by y when y spreads at least as far as x, in thirds, the first ones longer', () => {
    // y and x spread alike: by y
    const ys = [3, 1, 2, 0], xs = [0, 1, 2, 3]
    expect(partsOf(ys, xs)).toEqual([[3, 1], [2], [0]])
    // x spreads further: by x
    expect(partsOf([0, 0, 1, 1, 0], [4, 0, 3, 1, 2])).toEqual([[1, 3], [4, 2], [0]])
  })
  it('its window: (3 + the largest shift at a corner) / 4, up', () => {
    expect(reachOf([1, 0, 9, 0, 1, -2, 0, 0, 1])).toBe(3)
    expect(reachOf([1, 0, 9.5, 0, 1, 0, 0, 0, 1])).toBe(4)
  })
})

describe('_align on the host', () => {
  it('_update scales by s = max(h, w) / 2: a similarity step about the centre', () => {
    // q = (0, 0, 9.6, 0) on 1920 x 1080: a zoom of 1 + 9.6 / 960 = 1.01 about the centre
    const m = updateOf([0, 0, 9.6, 0], 'similarity', 1920, 1080)
    expect(m[0]).toBeCloseTo(1.01, 12)
    expect(m[2]).toBeCloseTo(-0.01 * 959.5, 9)
  })
  it('a double in double-float: its f32 and the f32 of the rest', () => {
    const [hi, lo] = dfWords(1 / 3)
    expect(hi).toBe(f32(1 / 3))
    expect(lo).toBe(f32(1 / 3 - f32(1 / 3)))
    expect(lo).not.toBe(0)
  })
  it('the loss scale falls from 8 times to once over the steps', () => {
    const invs = lossInvs(0.02, 6)
    expect(invs[0]).toBe(f32(1 / (0.02 * 8)))
    expect(invs[5]).toBe(f32(1 / 0.02))
    expect(invs[2]).toBe(f32(1 / (0.02 * 8 ** (1 - 2 / 5))))
  })
})

// (wire3, the review of 5c6c457, 3) the bands of _search's cost table: a band read as 0 ms (under the clock's step of
// 0.066 ms: the first search of a shot, side 21 over 2,000 points) bounds the next bands all the same
describe('_search\'s bands', () => {
  it('a first band of about 4,096 shifts', () => {
    expect(bandRows(Infinity, 303, 303, 32767)).toBe(13)
    expect(bandRows(Infinity, 5, 303, 32767)).toBe(5)
  })
  it('a band read as 0 ms counts one clock step: a later search of side 303 over 32,767 points goes in bands, not whole', () => {
    const cost = costAfter(Infinity, 0, 21, 21, 2000)
    expect(cost).toBeGreaterThan(0)
    const rows = bandRows(cost, 303, 303, 32767)
    expect(rows).toBeLessThan(303)
    // the band's ms by that bound: at most the aim
    expect(rows * 303 * 32767 * cost).toBeLessThanOrEqual(40)
  })
  it('the slowest cost measured is kept', () => {
    const slow = costAfter(Infinity, 30, 10, 100, 1000)
    expect(costAfter(slow, 1, 10, 100, 1000)).toBe(slow)
    expect(costAfter(slow, 60, 10, 100, 1000)).toBe(2 * slow)
  })
})
