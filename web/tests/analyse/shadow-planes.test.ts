import type { Scouted } from '../../src/scout/index.ts'
import type { FrontSample } from '../../src/gate/order.ts'
import type { Feed } from '../../src/source/decode.ts'

import { expect, it, vi } from 'vite-plus/test'
import { shadowOn } from '../../src/analyse/shadow.ts'
import { planeWindow } from '../../src/stream/planes.ts'
import { recorder } from '../render/recorder.ts'

const mock = vi.hoisted(() => ({
  estimate: vi.fn(), order: vi.fn(), convert: vi.fn(), stats: { submits: 0, paced: 0, longestGpu: 0 },
  noNoise: new Error('Incomplete RGB noise measurement.'),
  noGrid: new Error('Incomplete RGB lighting grid.'),
}))
vi.mock('../../src/link/card.ts', () => ({ cardOn: async () => ({ stats: mock.stats, destroy() {} }) }))
vi.mock('../../src/link/chains.ts', async (load) => ({
  ...await load<typeof import('../../src/link/chains.ts')>(), chains: async () => ({ merged: [] }), rigidOf: async () => [],
}))
vi.mock('../../src/link/solve.ts', async (load) => ({
  ...await load<typeof import('../../src/link/solve.ts')>(), estimateOf: mock.estimate,
}))
vi.mock('../../src/link/tracks.ts', () => ({
  tracksOn: async () => ({ stats: { opsMs: {} }, align: { stats: mock.stats }, destroy() {} }),
}))
vi.mock('../../src/source/i420.ts', () => ({ i420On: async () => ({ convert: mock.convert, destroy() {} }) }))
vi.mock('../../src/gate/evidence.ts', () => ({ orderOn: mock.order, NO_NOISE: mock.noNoise, NO_GRID: mock.noGrid }))

const run = async (step: number, prefix = 0, end: 'pass' | 'refuse' | 'throw' | 'defer' | 'still' | 'noise' | 'grid' | 'conflict' | 'force' = 'pass', extra = 0, stationary = false) => {
  const count = 40, base = 101
  const r = recorder()
  Object.assign(r.device, { limits: { maxBufferSize: 1 << 26 } })
  const frames = planeWindow(4, 4 * (count - prefix))
  const stored = Array.from({ length: count }, (_, n) => new Uint8Array(4).fill(n))
  stored.forEach((data, n) => { if (n >= prefix) frames.put(base + n, data, { data }) })
  const decoder = new Uint8Array(4)
  const feed: Feed = {
    config: { codec: '' }, units: stored.map((_, n) => ({ n, key: !n })), data: async () => decoder,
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
  const lead = pan(step), second = pan(step / 2)
  const solved = [second, lead, ...others].map((t) => ({
    track: t, matrices: t.matrices, solved: { aligned: new Set(t === lead && conflict ? [] : [1, 2, 3]) },
  }))
  mock.estimate.mockResolvedValue({ kept: solved, tracks: [lead, { ...track, model: 'identity' }, second, ...others] })
  const uploads = new Map<GPUBuffer, Uint8Array>()
  const active = () => r.made.filter((b) => !b.destroyed && b.bytes === 1920 * 1080 * 8)
  mock.convert.mockImplementation((data: Uint8Array, target: GPUBuffer) => {
    expect(active().length).toBeLessThanOrEqual(24)
    uploads.set(target, data)
  })
  const groups: number[] = []
  const noiseFrames = new Set<number>()
  const noiseBuffers = new Set<number>()
  const check = (frame: (n: number) => GPUBuffer, indices: number[], offsets: number[]) => {
    const needed = new Set(indices.flatMap((n) => offsets.map((d) => n + d)))
    const buffers = [...needed].map((n) => {
      const b = frame(n) as GPUBuffer & { id: number }
      expect(uploads.get(b)?.[0]).toBe(n)
      if (!groups.length) noiseFrames.add(n)
      if (noiseFrames.has(n)) noiseBuffers.add(b.id)
      return b.id
    })
    const live = new Set(active().map((b) => b.id))
    expect(live.size).toBeLessThanOrEqual(24)
    for (const id of buffers) expect(live.delete(id)).toBe(true)
    for (const id of live) expect(offsets.length === 3 && noiseBuffers.has(id)).toBe(true)
    groups.push(uploads.size)
  }
  mock.order.mockResolvedValue({
    stats: mock.stats, destroy() {},
    noise: async (frame: (n: number) => GPUBuffer, pairs: number[]) => {
      check(frame, pairs, [0, 1])
      if (end === 'noise') throw mock.noNoise
      return { tau: 0.02 }
    },
    fronts: async (frame: (n: number) => GPUBuffer, picks: FrontSample[]) => {
      check(frame, picks.map((p) => p.n), [-1, 0, 1])
      if (end === 'grid') throw mock.noGrid
      const count = conflict || ['refuse', 'defer', 'still'].includes(end) ? 20_000 : 0
      return picks.map(() => ({ count, sides: [{ proven: 0, follows: count }, { proven: count, follows: 0 }] }))
    },
    outside: async (frame: (n: number) => GPUBuffer, pairs: number[]) => {
      check(frame, pairs, [0, 1])
      if (end === 'throw') throw new Error('colour interrupted')
      return [end === 'still' ? 0 : 3000]
    },
  })
  const shadow = await shadowOn(r.g, frames.source(feed, base, base, base + count - 1), () => undefined, {
    local: true, native: true, ...((conflict || end === 'defer' || end === 'still') && { independentLimit: () => end === 'force' ? 1 : undefined }),
  })
  const kept = Array<GPUBuffer>(count).fill({} as GPUBuffer)
  const scouted: Scouted = {
    n: count, verdict: 'goes on', pairs: [], stride: 1, waits: 0, submits: 0, awaited: 0, longestSubmit: 0,
    ms: { wall: 0, gpu: {} }, noise: { tau: 0.02, stepped: false, picks: [], moves: [], gains: [], rounds: [] },
  }
  try {
    const result = await shadow.judge(base, base + count - 1, -base, scouted, undefined, { f16: kept, f32: kept })
    if (!conflict && !['still', 'noise', 'grid'].includes(end) && !extra) expect(result.stage).toBe(['refuse', 'defer'].includes(end) ? 'layers' : 'moved')
    return { groups, uploads: [...uploads.values()], stored, result }
  } finally {
    expect(active()).toEqual([])
    shadow.destroy()
    for (const b of r.made) expect(r.calls.filter((c) => c === `destroy #${b.id}`)).toHaveLength(1)
  }
}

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
  const { result } = await run(18, 0, end)
  expect(result.stage).toBe('still')
  expect(result.reason).toBe('stationary detail contradicts the camera motion')
  expect(result.deferred).toBeUndefined()
  expect(result.gate).toBeUndefined()
})

it('can recheck eight moving tracks and the identity after a mode change', async () => {
  const { result } = await run(2, 0, 'defer', 6)
  expect(result.deferred?.tracks).toHaveLength(9)
})

it.for([false, true])('declines only the shot beyond the track or reading budget (extra stationary track %s)', async (stationary) => {
  const { result } = await run(2, 0, 'defer', stationary ? 6 : 7, stationary)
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
