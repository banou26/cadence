import type { Scouted } from '../../src/scout/index.ts'
import type { OrderBands } from '../../src/gate/bands.ts'
import type { FrontSample, Look } from '../../src/gate/order.ts'
import type { Feed } from '../../src/source/decode.ts'

import { describe, expect, it, vi } from 'vite-plus/test'
import { shadowOn, type SectionBuffers } from '../../src/analyse/shadow.ts'
import { AUTO_CARRY } from '../../src/gate/holds.ts'
import { SAMPLE } from '../../src/gate/order.ts'
import { H, W } from '../../src/host.ts'
import { planeWindow } from '../../src/stream/planes.ts'
import { recorder } from '../render/recorder.ts'

const mock = vi.hoisted(() => ({
  estimate: vi.fn(), order: vi.fn(), attempt: vi.fn(), convert: vi.fn(), link: vi.fn(), stats: { submits: 0, paced: 0, longestGpu: 0 },
  foreground: undefined as undefined | ((data: Uint8Array, target: GPUBuffer) => void),
  retain: undefined as undefined | ((data: Uint8Array) => { convert: (target: GPUBuffer) => void, destroy: () => void }),
  noNoise: new Error('Incomplete RGB noise measurement.'),
  noGrid: new Error('Incomplete RGB lighting grid.'),
  // the margin each linking was given (chains' fifth argument)
  margins: [] as unknown[],
  // (samplings1 repair) the weak rigid chains rigidOf finds, and the track keptOf solves each to
  rigid: [] as { support: number, rigid: boolean }[], kept: undefined as unknown,
}))
vi.mock('../../src/link/card.ts', () => ({ cardOn: async () => ({ stats: mock.stats, destroy() {} }) }))
vi.mock('../../src/link/chains.ts', async (load) => ({
  ...await load<typeof import('../../src/link/chains.ts')>(),
  chains: async (...args: unknown[]) => { mock.margins.push(args[4]); return { merged: [] } },
  rigidOf: async () => mock.rigid,
}))
vi.mock('../../src/link/solve.ts', async (load) => ({
  ...await load<typeof import('../../src/link/solve.ts')>(), estimateOf: mock.estimate, keptOf: async () => ({ kept: mock.kept }),
}))
vi.mock('../../src/link/tracks.ts', () => ({
  tracksOn: async () => ({ stats: { opsMs: {} }, align: { stats: mock.stats }, destroy() {} }),
}))
vi.mock('../../src/source/i420.ts', () => ({ i420On: async () => ({
  convert: mock.convert, foreground: mock.foreground, retain: mock.retain, link: async () => mock.link, destroy() {},
}) }))
vi.mock('../../src/gate/evidence.ts', () => ({ orderOn: mock.order, NO_NOISE: mock.noNoise, NO_GRID: mock.noGrid }))
vi.mock('../../src/gate/attempt.ts', async (load) => ({ ...await load<typeof import('../../src/gate/attempt.ts')>(), attempt: mock.attempt }))

/** (bands1) What a test of the order's bounds sets: `front` the count every sampled front gives (the share of the
 * frame on the other tracks is meanOf(front, W * H)); `support` the lead's (the second track's is half of it); `jump`:
 * the lead moves that many px on the steps 1, 5, 9 ... and holds between (a speed of jump / 4 px a frame), the second
 * track `step` / 2 px every frame; `limit` the shadow's independentLimit (the live player's: undefined in Auto, 1 in
 * Keep); `local` (default true); `bands` the shadow's option; (samplings1 repair) `weak`: one weak rigid chain (support
 * 0.0007, under REF.SUPPORT) that solves to a track moving `weak` px a frame, the one track whose fronts count `front`;
 * `graphic`: the pixels that keep their place over the moving picture; `zone`: the blocks near them;
 * `count`: the shot's frames, 40 unless given; `size`: the video's, 1080p unless given; `gate`: the picture checks run. */
type Bounds = {
  front?: number, support?: number, jump?: number, limit?: () => number | undefined, local?: boolean, bands?: OrderBands,
  weak?: number, reuse?: boolean, aligned?: number[], filtered?: boolean, graphic?: number, zone?: Uint32Array, count?: number,
  size?: readonly [number, number], gate?: boolean, behind?: boolean,
}

const run = async (step: number, prefix = 0, end: 'pass' | 'refuse' | 'throw' | 'defer' | 'still' | 'noise' | 'grid' | 'conflict' | 'force' = 'pass', extra = 0, stationary = false, o: Bounds = {}) => {
  const count = o.count ?? 40, base = 101
  const r = recorder()
  Object.assign(r.device, { limits: { maxBufferSize: 1 << 26 } })
  const frames = planeWindow(4, 4 * (count - prefix))
  const stored = Array.from({ length: count }, (_, n) => new Uint8Array(4).fill(n))
  stored.forEach((data, n) => { if (n >= prefix) frames.put(base + n, data, { data }) })
  const decoder = new Uint8Array(4)
  const feed: Feed = {
    config: { codec: '', ...(o.size && { codedWidth: o.size[0], codedHeight: o.size[1] }) }, units: stored.map((_, n) => ({ n, key: !n })), data: async () => decoder,
    planes: () => ({
      close() {}, keyBefore: () => 0, untilClosed: (p) => p,
      range: async (first, last, take) => {
        for (let n = first; n <= last; n++) {
          await take(n, decoder.fill(n), [0, 0, 0], { native: true, format: 'I420', matrix: 'bt709' })
          decoder.fill(255)
        }
        return { verdict: 'frames', rejected: [], failed: [], passes: 1, flushed: [] }
      },
    }),
  }
  const track = { frames: count, support: 0.1, size: [1080, 1920] }
  const pan = (speed: number) => {
    const matrices = new Float64Array(count * 9)
    for (let n = 0; n < count; n++) matrices.set([1, 0, speed * n, 0, 1, 0, 0, 0, 1], n * 9)
    return { ...track, model: 'translation', matrices }
  }
  const others = Array.from({ length: extra }, (_, n) => pan(-2 - n))
  if (stationary) others.push(pan(0))
  const conflict = end === 'conflict' || end === 'force'
  const jumps = (jump: number) => {
    const matrices = new Float64Array(count * 9)
    for (let n = 0; n < count; n++) matrices.set([1, 0, jump * Math.floor((n + 2) / 4), 0, 1, 0, 0, 0, 1], n * 9)
    return { ...track, model: 'translation', matrices }
  }
  const lead = { ...(o.jump ? jumps(o.jump) : pan(step)), ...(o.support !== undefined && { support: o.support }) }
  const second = { ...pan(step / 2), ...(o.support !== undefined && { support: o.support / 2 }) }
  const confirmed = o.aligned ?? (o.jump ? [1, 5, 9] : [1, 2, 3])
  const solved = [second, lead, ...others].map((t) => ({
    track: t, matrices: t.matrices, solved: { aligned: new Set(t === lead ? confirmed : [1, 2, 3]) },
  }))
  mock.estimate.mockResolvedValue({ kept: solved, tracks: o.behind ? [{ ...track, model: 'identity' }, lead, second, ...others] : [lead, { ...track, model: 'identity' }, second, ...others] })
  const weak = o.weak === undefined ? undefined : { ...pan(o.weak), support: 0.0007 }
  mock.rigid = weak ? [{ support: weak.support, rigid: true }] : []
  mock.kept = weak && { track: weak, matrices: [] }
  const uploads = new Map<GPUBuffer, Uint8Array>()
  const spare: SectionBuffers | undefined = o.reuse ? { luma: [], colour: [] } : undefined
  const active = () => r.made.filter((b) => !b.destroyed && b.bytes === 1920 * 1080 * 8)
  const filtered = new Set<GPUBuffer>()
  const readings: boolean[] = []
  mock.convert.mockImplementation((data: Uint8Array, target: GPUBuffer) => {
    expect(active().length).toBeLessThanOrEqual(24)
    filtered.delete(target)
    uploads.set(target, data)
  })
  mock.foreground = o.filtered ? (data, target) => {
    mock.convert(data, target)
    filtered.add(target)
  } : undefined
  const groups: number[] = []
  // (samplings1) each batch of fronts asked: its centres, and whether each is on a moving track
  const asked: [number, boolean][][] = []
  const noiseFrames = new Set<number>()
  const noiseBuffers = new Set<number>()
  const check = (frame: (n: number) => GPUBuffer, indices: number[], offsets: number[]) => {
    const needed = new Set(indices.flatMap((n) => offsets.map((d) => n + d)))
    const kinds = new Set<boolean>()
    const buffers = [...needed].map((n) => {
      const b = frame(n) as GPUBuffer & { id: number }
      kinds.add(filtered.has(b))
      expect(uploads.get(b)?.[0]).toBe(n)
      if (!groups.length) noiseFrames.add(n)
      if (noiseFrames.has(n)) noiseBuffers.add(b.id)
      return b.id
    })
    const live = new Set(active().map((b) => b.id))
    expect(live.size).toBeLessThanOrEqual(24)
    for (const buffer of spare?.colour ?? []) expect(live.delete((buffer as GPUBuffer & { id: number }).id)).toBe(true)
    for (const id of buffers) expect(live.delete(id)).toBe(true)
    for (const id of live) expect(offsets.length === 3 && noiseBuffers.has(id)).toBe(true)
    groups.push(uploads.size)
    expect(kinds.size).toBe(1)
    readings.push(kinds.has(true))
  }
  const looked: Look[] = []
  let waits = 0
  // the pictures converted before the looks for a graphic
  let judged: Uint8Array[] = []
  const graphic = async (frame: (n: number) => GPUBuffer, looks: Look[], step: (n: number, m: number) => number[], ready: (looks: Look[]) => Promise<void>) => {
    judged = [...uploads.values()]
    for (let i = 0; i < looks.length; i += SAMPLE) {
      const batch = looks.slice(i, i + SAMPLE)
      const before = waits
      await ready(batch)
      expect(waits).toBeGreaterThan(before)
      check(frame, batch.flat(), [0])
      for (const [n, m] of batch) expect(step(n, m)[2]).toBeCloseTo(lead.matrices[9 * m + 2]! - lead.matrices[9 * n + 2]!, 9)
    }
    looked.push(...looks)
    return { pixels: o.graphic ?? 0, zone: o.zone }
  }
  mock.order.mockResolvedValue({
    stats: mock.stats, destroy() {}, graphic,
    noise: async (frame: (n: number) => GPUBuffer, pairs: number[]) => {
      check(frame, pairs, [0, 1])
      if (end === 'noise') throw mock.noNoise
      return { tau: readings.at(-1) ? 0.012 : 0.02 }
    },
    fronts: async (frame: (n: number) => GPUBuffer, picks: FrontSample[], _back: unknown, tau: number) => {
      check(frame, picks.map((p) => p.n), [-1, 0, 1])
      expect(tau).toBe(readings.at(-1) ? 0.012 : 0.02)
      asked.push(picks.map((p) => [p.n, p.moving]))
      if (end === 'grid') throw mock.noGrid
      const count = o.front ?? (conflict || ['refuse', 'defer', 'still'].includes(end) ? 80_000 : 0)
      return picks.map((p) => {
        const c = o.weak === undefined || Math.abs(p.step(p.n, p.n + 1)[2]! - o.weak) < 1e-9 ? count : 0
        return { count: c, sides: [{ proven: 0, follows: c }, { proven: c, follows: 0 }] }
      })
    },
    outside: async (frame: (n: number) => GPUBuffer, pairs: number[]) => {
      check(frame, pairs, [0, 1])
      if (end === 'throw') throw new Error('colour interrupted')
      return [end === 'still' ? 0 : 3000]
    },
  })
  const shadow = await shadowOn(r.g, frames.source(feed, base, base, base + count - 1), () => { waits++; return undefined }, {
    local: o.local ?? true, native: true, spare, ...((conflict || end === 'defer' || end === 'still') && { independentLimit: () => end === 'force' ? 1 : undefined }),
    ...(o.limit && { independentLimit: o.limit }), ...(o.bands && { bands: o.bands }),
  })
  const kept = Array<GPUBuffer>(count).fill({} as GPUBuffer)
  const scouted: Scouted = {
    n: count, verdict: 'goes on', pairs: [], stride: 1, waits: 0, submits: 0, awaited: 0, longestSubmit: 0,
    ms: { wall: 0, gpu: {} }, noise: { tau: 0.02, stepped: false, picks: [], moves: [], gains: [], rounds: [] },
  }
  try {
    mock.attempt.mockResolvedValue({ stage: 'left', why: '', outputs: [], cost: { bytes: 0 } })
    const ask = o.gate ? { span: { frames: [0, count - 1] as [number, number], first: 0, outputs: 1 }, instants: [0.4], inTime: () => true, due: () => true, room: () => () => {} } : undefined
    const judge = () => shadow.judge(base, base + count - 1, -base, scouted, undefined, spare ? 'float32' : { f16: kept, f32: kept }, ask)
    mock.link.mockClear()
    const result = await judge()
    if (spare) {
      expect(spare.luma).toHaveLength(count)
      expect(spare.colour.length).toBeGreaterThan(0)
      const targets = new Set([...spare.luma, ...spare.colour])
      expect(targets.size).toBe(count + spare.colour.length)
      expect(await judge()).toMatchObject({ stage: result.stage })
      expect(new Set([...spare.luma, ...spare.colour])).toEqual(targets)
      expect(mock.link).toHaveBeenCalledTimes(count * 2)
    }
    if (!conflict && !['still', 'noise', 'grid'].includes(end) && !extra && !Object.keys(o).length) expect(result.stage).toBe(['refuse', 'defer'].includes(end) ? 'layers' : 'moved')
    return { groups, asked, uploads: [...uploads.values()], judged, stored, result, readings, looked }
  } finally {
    mock.rigid = []
    mock.kept = undefined
    mock.foreground = undefined
    if (spare) for (const b of [...spare.luma, ...spare.colour]) b.destroy()
    expect(active()).toEqual([])
    shadow.destroy()
    for (const b of r.made) expect(r.calls.filter((c) => c === `destroy #${b.id}`)).toHaveLength(1)
  }
}

it('reuses the same targets for the next section without skipping any conversions', async () => {
  const { groups } = await run(2, 0, 'pass', 0, false, { reuse: true })
  expect(groups).toHaveLength(8)
  expect(Math.max(...groups)).toBeLessThanOrEqual(24)
})

it('measures noise for each filter and restores full detail before judging or saving a pan', async () => {
  const { result, readings } = await run(2, 0, 'defer', 0, false, { filtered: true, reuse: true })
  // Each section uses one noise read and two foreground batches, then fresh noise, colour and two batches of looks.
  const one = [true, true, true, false, false, false, false]
  expect(readings).toEqual([...one, ...one])
  expect(result.deferred?.tau).toBe(0.02)
  const regular = await run(2, 0, 'pass', 0, false, { filtered: true })
  expect(regular.readings.every((smooth) => !smooth)).toBe(true)
})

it.for(['noise', 'grid'] as const)('declines only the current shot when %s evidence is incomplete', async (end) => {
  const { result, groups } = await run(2, 0, end)
  expect(result).toMatchObject({ stage: 'unreadable', reason: end === 'noise' ? mock.noNoise.message : mock.noGrid.message })
  expect(result.gate).toBeUndefined()
  expect(groups).toHaveLength(end === 'noise' ? 1 : 2)
})

it.for([0, 4])('borrows only verified scan slots with a mutable decoder prefix of %i', async (prefix) => {
  const { uploads, stored } = await run(2, prefix)
  for (const bytes of uploads) {
    const n = bytes[0]!
    if (n >= prefix) expect(bytes).toBe(stored[n])
    else expect(bytes).toEqual(stored[n])
  }
})

it.for(['pass', 'noise', 'throw'] as const)('compacts only borrowed large pictures and frees every copy on %s', async (end) => {
  const releases: ReturnType<typeof vi.fn>[] = []
  mock.retain = (data) => {
    const saved = data.slice(), destroy = vi.fn()
    releases.push(destroy)
    expect(saved[0]).toBeLessThan(20)
    return { convert: (target) => mock.convert(saved, target), destroy }
  }
  try {
    const pending = run(2, 20, end)
    if (end === 'throw') await expect(pending).rejects.toThrow('colour interrupted')
    else await pending
    expect(releases.length).toBeGreaterThan(0)
    for (const release of releases) expect(release).toHaveBeenCalledOnce()
  } finally { mock.retain = undefined }
})

it('keeps the noise pictures for the colour check when there are no front samples', async () => {
  expect((await run(0.75)).groups).toEqual([16, 16])
})

it('offers only colour-confirmed camera tracks for later checks in the live player', async () => {
  const { result } = await run(2, 0, 'defer')
  expect(result.deferred).toMatchObject({ lead: 0, tau: 0.02, kind: { native: true } })
  expect(result.deferred?.tracks).toHaveLength(3)
  expect(result.gate).toBeUndefined()
  const still = (await run(2, 0, 'still')).result
  expect(still.deferred).toBeUndefined()
  expect(still.stage).toBe('still')
  expect(still.reason).toContain('too little motion')
  expect((await run(2, 0, 'refuse')).result.deferred).toBeUndefined()
})

it.for(['conflict', 'force'] as const)('never offers contradicted camera motion for a live or deferred check (%s)', async (end) => {
  for (const aligned of [[], [2], [2, 35]]) {
    const { result, readings } = await run(18, 0, end, 0, false, { aligned, filtered: true })
    expect(readings.every((smooth) => !smooth)).toBe(true)
    expect(result.stage).toBe('still')
    expect(result.reason).toBe('stationary detail contradicts the camera motion')
    expect(result.deferred).toBeUndefined()
    expect(result.gate).toBeUndefined()
  }
})

it('can recheck eight moving tracks and the identity after a mode change', async () => {
  const { result } = await run(2, 0, 'defer', 6)
  expect(result.deferred?.tracks).toHaveLength(9)
})

it.for([false, true])('declines only the shot beyond the track budget, before its order (extra stationary track %s)', async (stationary) => {
  mock.order.mockClear()
  const { result } = await run(2, 0, 'defer', stationary ? 6 : 7, stationary)
  expect(mock.estimate.mock.lastCall![6]).toMatchObject({ most: 8 })
  expect(mock.order).not.toHaveBeenCalled()
  expect(result.tracks).toHaveLength(10)
  expect(result.reason).toBe('too many tracks for the frame checks')
  expect(result.stage).toBe('long')
  expect(result.deferred).toBeUndefined()
  expect(result.gate).toBeUndefined()
})

it('keeps the final colour pairs in spare slots and releases them on every exit', async () => {
  // The two fronts use the same triples. Each batch adds seven new pictures
  // to the 16 noise pictures. The final colour check needs no more uploads.
  expect((await run(2)).groups).toEqual([16, 23, 30, 30])
  expect((await run(2, 0, 'refuse')).groups).toEqual([16, 23, 30])
  await expect(run(2, 0, 'throw')).rejects.toThrow('colour interrupted')
})

// (bands1, 19 Dec 2026) Auto's margins on the order are 0 (src/analyse/shadow.ts ORDER_BANDS): on the live path (the
// player's measure.ts: local, native, a motion limit asked for, none in Auto) a 'moved' order near one of its three
// bounds goes on to the frame checks in the order's own words. Before, each was refused as stage 'band', "within ...".
const share = (percent: number) => Math.round(percent / 100 * W * H)
const auto = () => undefined

describe('Auto\'s margins on the order at 0, on the live path', () => {
  it.for([0.31, 0.49])('a share of %s percent on another track: moved, in the order\'s words', async (p) => {
    const { result } = await run(2, 0, 'pass', 0, false, { front: share(p), limit: auto })
    expect(result.order!.share).toBeCloseTo(p / 100, 6)
    expect(result).toMatchObject({ stage: 'moved', reason: `${p.toFixed(2)}% of the frame holds still, under 3.0%: one moving image` })
    expect(result.autoRefusal).toBeUndefined()
    expect(result.deferred).toBeUndefined()
  })

  it('the fastest track at 0.51 px a frame: moved', async () => {
    const { result } = await run(0.51, 0, 'pass', 0, false, { limit: auto })
    expect(result.order!.fastest).toBeGreaterThanOrEqual(0.5)
    expect(result.order!.fastest).toBeCloseTo(0.51, 6)
    expect(result).toMatchObject({ stage: 'moved', reason: '0.00% of the frame holds still, under 3.0%: one moving image' })
    expect(result.autoRefusal).toBeUndefined()
  })

  it('the lead\'s support at 0.52%: moved', async () => {
    const { result } = await run(2, 0, 'pass', 0, false, { support: 0.0052, limit: auto })
    expect(result.order!.support).toBe(0.0052)
    expect(result).toMatchObject({ stage: 'moved', reason: '0.00% of the frame holds still, under 3.0%: one moving image' })
    expect(result.autoRefusal).toBeUndefined()
  })

  it('a margin a caller still sets refuses in its own words, stage band', async () => {
    const { result } = await run(2, 0, 'pass', 0, false, { front: share(0.31), local: false, bands: { share: 0.002 } })
    expect(result).toMatchObject({ stage: 'band', reason: 'within 0.2% of 0.5%: 0.31% of the frame holds still, under 0.5%: one moving image' })
  })
})

// The owner's answer of 22 Dec 2026: live Auto converts a shot of which less than 3% holds still or moves on its own.
// A graphic that keeps its place over the moving picture stays there (`zone`).
describe('Auto\'s own limit on the live path', () => {
  // One pixel more: in the reference's 32 bit arithmetic 0.5% and 3% of the pixels lie just under those numbers.
  const at = (percent: number, o: Bounds = {}) => run(2, 0, 'pass', 0, false, { front: share(percent) + 1, limit: auto, ...o })
  const zone = new Uint32Array([3])

  it.for([0, 0.5, 2.99])('a share of %s percent: moved, and the picture checks get the blocks near a graphic', async (p) => {
    const { result, looked } = await at(p, { graphic: 257, zone, gate: true })
    expect(result).toMatchObject({ stage: 'moved', reason: `${p.toFixed(2)}% of the frame holds still, under 3.0%: one moving image` })
    expect(result.autoRefusal).toBeUndefined()
    // and the closer look for a held drawing that is carried
    expect(mock.attempt.mock.lastCall![1]).toMatchObject({ zone, carry: AUTO_CARRY })
    expect(mock.attempt.mock.lastCall![1].zone).toBe(zone)
    // all of the shot, looked at once
    expect(looked).toEqual([...Array.from({ length: 9 }, (_, k) => [4 * k, 4 * k + 4]), [35, 39]])
    // no more pixels than noise makes: no graphic
    await at(p, { graphic: 256, zone, gate: true })
    expect(mock.attempt.mock.lastCall![1].zone).toBeUndefined()
  })

  it('a share of 3 percent: refused as before, and a later mode gets the graphic to keep in place', async () => {
    const { result } = await at(3, { graphic: 257, zone })
    expect(result).toMatchObject({ stage: 'layers', reason: 'layers are switched off: 3.00% of the frame holds still over one moving track' })
    expect(result.deferred!.zone).toBe(zone)
    expect(result.deferred!.carry).toBe(AUTO_CARRY)
    expect((await at(3, { graphic: 256, zone })).result.deferred!.zone).toBeUndefined()
  })

  it('looks along the lead, also where a still track comes first', async () => {
    const { result, looked } = await at(0.5, { graphic: 257, zone, behind: true })
    expect(result).toMatchObject({ stage: 'moved', lead: 1 })
    expect(looked).toHaveLength(10)
  })

  it('looks for no graphic in a shot that no mode converts', async () => {
    const { result, looked } = await at(3, { graphic: 257, zone, support: 0.0055 })
    expect(result).toMatchObject({ stage: 'band', reason: 'camera motion too slow or weak to verify' })
    expect(result.deferred).toBeUndefined()
    expect(looked).toEqual([])
  })

  it.for([[960, 540], [960, 720], [1280, 540], [720, 576], [854, 480], [720, 1280], [176, 144]] as const)('a video of %s by %s: the reference\'s bounds, since a faint line is too soft there to be found and a pixel too large for the closer look', async (size) => {
    for (const filtered of [true, false]) {
      expect((await at(0.49, { size, filtered, gate: true })).result).toMatchObject({ stage: 'moved', reason: '0.49% of the frame holds still, under 0.5%: one moving image' })
      expect(mock.attempt.mock.lastCall![1].carry).toBeUndefined()
      expect((await at(0.5, { size, filtered })).result).toMatchObject({ stage: 'layers', reason: 'layers are switched off: 0.50% of the frame holds still over one moving track' })
      expect((await at(0.5, { size, filtered, limit: () => 1 })).result).toMatchObject({ stage: 'moved', autoRefusal: expect.stringContaining('0.50%') })
    }
  })

  it.for([[962, 542], [1280, 720], [3840, 2160]] as const)('a video of %s by %s: 3 percent, and the closer look', async (size) => {
    expect((await at(2.99, { size, gate: true })).result.stage).toBe('moved')
    expect(mock.attempt.mock.lastCall![1].carry).toBe(AUTO_CARRY)
    expect((await at(3, { size })).result.stage).toBe('layers')
  })

  it('a path without a limit of its own looks for no graphic, and no closer than the reference', async () => {
    for (const o of [{ local: false }, { limit: undefined }]) {
      const { result } = await at(0.5, o)
      expect(result).toMatchObject({ stage: 'layers', reason: 'layers are switched off: 0.50% of the frame holds still over one moving track' })
      const { result: moved, looked } = await at(0.49, { ...o, gate: true })
      expect([moved.stage, looked]).toEqual(['moved', []])
      expect(mock.attempt.mock.lastCall![1].carry).toBeUndefined()
    }
  })
})

// (bands1) The bar of an extra attempt (shadow.ts EXTRA_BAR) keeps the numbers of 12 Dec 2026. A shot Auto refuses
// for its share (a 'layers' order: 3.86% of the frame on other tracks) is offered for a later mode only when its fastest
// track moves 0.6 px a frame and its lead carries 0.6% of the frame; below either, it ends as too slow or weak.
describe('the bar of an extra attempt, unchanged', () => {
  const layers = { front: 80_000 }
  it.for([
    ['the fastest track at 0.55 px a frame', { jump: 2.2 }],
    ['the lead\'s support at 0.55%', { support: 0.0055 }],
  ] as [string, Bounds][])('%s: too slow or weak to verify, not deferred', async ([, bounds]) => {
    for (const limit of [auto, () => 1]) {
      const { result } = await run(bounds.jump ? 0.4 : 2, 0, 'pass', 0, false, { ...layers, ...bounds, limit })
      expect(result.reason).not.toMatch(/^within/)
      expect(result).toMatchObject({ stage: 'band', reason: 'camera motion too slow or weak to verify' })
      expect(result.deferred).toBeUndefined()
      expect(result.autoRefusal).toBeUndefined()
    }
  })
  it.for([
    ['the fastest track at 0.6 px a frame', { jump: 2.4 }],
    ['the lead\'s support at 0.6%', { support: 0.006 }],
  ] as [string, Bounds][])('%s: deferred in Auto, sent on in Keep with Auto\'s refusal', async ([, bounds]) => {
    const step = bounds.jump ? 0.4 : 2
    const { result } = await run(step, 0, 'pass', 0, false, { ...layers, ...bounds, limit: auto })
    expect(result.order!.fastest).toBeGreaterThanOrEqual(0.6)
    expect(result.order!.support).toBeGreaterThanOrEqual(0.006)
    expect(result.stage).toBe('layers')
    expect(result.reason).toMatch(/^layers are switched off: 3\.86% of the frame /)
    expect(result.deferred).toMatchObject({ lead: 0, tau: 0.02 })
    const keep = (await run(step, 0, 'pass', 0, false, { ...layers, ...bounds, limit: () => 1 })).result
    expect(keep).toMatchObject({ stage: 'moved', autoRefusal: result.reason })
    expect(keep.deferred).toBeUndefined()
  })
  // (bands1 repair) A caller's margins on the order do not move the bar: with none at all (`bands: {}`) or with the
  // slow and support margins at 0, a lead at 0.55 px a frame or 0.55% still ends as too slow or weak in Keep.
  it.for([
    ['the fastest track at 0.55 px a frame', { jump: 2.2 }],
    ['the lead\'s support at 0.55%', { support: 0.0055 }],
  ] as [string, Bounds][])('%s with a caller\'s bands: the bar holds', async ([, bounds]) => {
    for (const bands of [{}, { slow: 0, support: 0 }]) {
      const { result } = await run(bounds.jump ? 0.4 : 2, 0, 'pass', 0, false, { ...layers, ...bounds, limit: () => 1, bands })
      expect(result).toMatchObject({ stage: 'band', reason: 'camera motion too slow or weak to verify' })
      expect(result.deferred).toBeUndefined()
    }
  })
  // (bands1 repair) A Custom limit is the share a shot may have: at 3.5% a shot Auto refuses at 3.86% is offered for a
  // later mode, not tried; at 4% it goes on to the frame checks with Auto's refusal.
  it('a Custom limit under the share defers the shot, one over it sends it on', async () => {
    const custom = (limit: number) => run(0.4, 0, 'pass', 0, false, { ...layers, jump: 2.4, limit: () => limit })
    const under = (await custom(0.035)).result
    expect(under.order!.share).toBeGreaterThan(0.035)
    expect(under.stage).toBe('layers')
    expect(under.reason).toMatch(/^layers are switched off: 3\.86% of the frame /)
    expect(under.deferred).toMatchObject({ lead: 0, tau: 0.02 })
    expect(under.gate).toBeUndefined()
    const over = (await custom(0.04)).result
    expect(over).toMatchObject({ stage: 'moved', autoRefusal: under.reason })
    expect(over.deferred).toBeUndefined()
  })
  // (bands1 repair) Where a caller's margin refuses a 'moved' order with a lead too weak for the bar, the shot ends in
  // the margin's own words, not as too slow or weak (no caller does this since 19 Dec 2026: ORDER_BANDS are 0).
  it('a caller\'s margin refuses a moved order with a weak lead in its own words', async () => {
    const { result } = await run(0.4, 0, 'pass', 0, false, { jump: 2.2, limit: () => 1, bands: { slow: 0.1 } })
    expect(result.order!.share).toBe(0)
    expect(result).toMatchObject({
      stage: 'band',
      reason: 'within 0.1 px a frame of 0.5: nothing moves faster than 0.55 px a frame, under 0.5: nothing to gain (under a quarter of a pixel between two outputs)',
    })
    expect(result.deferred).toBeUndefined()
  })
})

// (bands1) The live linking's margin (shadow.ts LINK_MARGIN into src/link/chains.ts `chains`) is 0.001 on the live
// path and 0 elsewhere, whatever margin a caller gives Auto's order.
describe('the linking\'s margin', () => {
  it('0.001 when local, 0 when not, with or without a caller\'s bands', async () => {
    mock.margins.length = 0
    await run(2, 0, 'pass', 0, false, { limit: auto })
    await run(2, 0, 'pass', 0, false, { local: false })
    await run(2, 0, 'pass', 0, false, { limit: auto, bands: { support: 0.004 } })
    await run(2, 0, 'pass', 0, false, { local: false, bands: { support: 0.004 } })
    await run(2, 0, 'pass', 0, false, { limit: auto, bands: {} })
    expect(mock.margins).toEqual([0.001, 0, 0.001, 0, 0.001])
  })
})

// (samplings1 repair, 19 Dec 2026) The live path reads the share as cli.shares reads it: the same frames, the same
// fronts, the same shares as the path that is not local. From 13 to 19 Dec it sampled each moving track twice more,
// where the lead rests and where that track steps (web/NOTES.md, 19 Dec 2026). The lead here moves 8 px on every
// fourth step and rests between, and the second track moves 1 px every frame: the shot those samplings were made for.
describe('the live path\'s share, as the reference path reads it', () => {
  const read = async (o: Bounds) => {
    const { judged, asked, result } = await run(2, 0, 'pass', 0, false, { jump: 8, ...o })
    const frames = [...new Set(judged.map((b) => b[0]!))].sort((x, y) => x - y)
    const fronts = asked.flat()
    return { frames, fronts, moving: fronts.filter(([, moving]) => moving).length, stage: result.stage, shares: result.shares, order: result.order }
  }

  it.for([
    ['local, in Auto (the player)', { local: true, limit: auto }],
    ['local, in Keep', { local: true, limit: () => 1 }],
    ['local, no limit', { local: true }],
  ] as [string, Bounds][])('%s: no second sampling of a track, with a lead that rests', async ([, o]) => {
    const live = await read(o), reference = await read({ local: false })
    expect(reference.stage).toBe('moved')
    // one sampling of each track but the lead: the identity's centres and the second track's, at most eight each
    expect(reference.moving).toBeGreaterThan(0)
    expect(reference.moving).toBeLessThanOrEqual(8)
    expect(reference.fronts.length - reference.moving).toBeLessThanOrEqual(8)
    expect(new Set(reference.fronts.map(([n, moving]) => `${n} ${moving}`)).size).toBe(reference.fronts.length)
    expect(live).toEqual(reference)
  })
})

// (samplings1 repair, 19 Dec 2026) What stays of the extras of 13 Dec: the weak secondary tracks (shadow.ts
// secondaryOf, `cbe746d`) are read in the share on the local path. Without them Tongari 01 at 23652 converts, which the
// reference refuses (web/NOTES.md, 19 Dec 2026). Here only the weak track's fronts count: 3.72% of the frame.
describe('the weak secondary tracks, in the share', () => {
  const words = 'layers are switched off: 3.72% of the frame moves on a track of its own over one moving track'
  it.for([
    ['in Auto (the player)', { limit: auto }],
    ['in Keep', { limit: () => 1 }],
    ['no limit', {}],
  ] as [string, Bounds][])('local, %s: a weak track over the limit is the share Auto refuses', async ([what, o]) => {
    const { result } = await run(2, 0, 'pass', 0, false, { ...o, weak: -7, front: share(3.72) })
    expect(result.secondary).toHaveLength(1)
    expect(result.secondary![0]!.share).toBeGreaterThan(0.03)
    expect(result.shares!.filter((x) => x < 1)).toEqual([0, 0])
    expect(result.order!.share).toBeGreaterThan(0.03)
    // Keep tries the frame checks on a shot Auto refuses for its share, Auto's words kept (src/gate/bands.ts)
    if (what === 'in Keep') expect(result).toMatchObject({ stage: 'moved', autoRefusal: words })
    else expect(result).toMatchObject({ stage: 'layers', reason: words })
    expect(result.gate).toBeUndefined()
  })

  it('not local: no secondary track is looked for, and the same shot is moved', async () => {
    const { result } = await run(2, 0, 'pass', 0, false, { local: false, weak: -7, front: share(3.72) })
    expect(result.secondary).toBeUndefined()
    expect(result.stage).toBe('moved')
  })
})
