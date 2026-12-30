import type { Gpu } from '../../src/device.ts'
import type { Pace } from '../../src/pace.ts'
import type { Feed } from '../../src/source/decode.ts'
import type { Capture, Scanned } from '../../src/source/i420.ts'
import type { GateAsk, SectionBuffers } from '../../src/analyse/shadow.ts'
import type { Decision, Deferred, Links } from '../../src/stream/measure.ts'
import type { Retained } from '../../src/stream/planes.ts'
import type { CadenceMode } from '../../src/stream/messages.ts'
import type { VideoTrack } from '../../src/stream/mp4.ts'
import type { Window } from '../../src/stream/window.ts'

import { beforeEach, describe, expect, it, vi } from 'vite-plus/test'
import { H, POINTS, W } from '../../src/host.ts'
import { shadowOn } from '../../src/analyse/shadow.ts'
import { askTap, tapSha, tapStop } from '../../src/stages.ts'
import { measureOn, recheck } from '../../src/stream/measure.ts'
import { outputsIn } from '../../src/record/index.ts'
import { checkedAt, instantsOf, stepAt, type PictureRate } from '../../src/record/timeline.ts'
import { append, feedOf, windowOf } from '../../src/stream/window.ts'

const state = vi.hoisted(() => ({
  capture: undefined as ((frame: GPUBuffer, capture?: Capture) => void) | undefined,
  handoff: undefined as ((frames: Map<number, Scanned> | undefined, fresh: number | undefined) => void) | undefined,
  replay: undefined as ((feed: Feed) => Promise<void>) | undefined,
  inspect: undefined as ((feed: Feed) => Promise<void>) | undefined,
  buffers: vi.fn<(spare?: SectionBuffers, keepInputBytes?: number) => void>(),
  reader: vi.fn(),
  cutMode: vi.fn(),
  exact: true, native: true, open: true, live: 0, failAt: -1, fail: false, cuts: new Set<number>(),
  checked: [] as number[][], tracks: [] as { model: string }[], partial: false, end: 'judged', now: -1,
  stop: undefined as 'none' | 'under' | 'layers' | 'unreadable' | 'left' | undefined,
  epoch: 0, playing: true, paused: undefined as boolean | undefined, background: false, ended: false,
  sources: 0, closed: 0, shifts: [] as number[],
  gate: undefined as ((first: number, ask: GateAsk) => void) | undefined,
  mode: 'auto' as CadenceMode, limits: [] as (number | undefined)[], extra: false,
  readers: [] as boolean[], timing: [] as unknown[],
  instants: [] as number[][],
  batchSizes: [] as number[][], covered: 0,
  later: vi.fn(), dispose: vi.fn(), recheckClock: vi.fn(), defer: false, refuseFrom: -1, verifiedBeforeRefusal: 1,
  pieces: false, peak: 0, heldDuringGate: [] as number[], luma: [] as number[][],
  active: true,
  search: undefined as ((frames: number) => { searched: number, searchMs: number, verdict?: string, stride?: number, pairs?: Links }) | undefined,
  closer: [] as Links[],
  /** The most half precision pictures that may be left when a shot is linked: the scan's batch, or an open shot. */
  refuse: false, most: 6,
  read: undefined as ((first: number) => void) | undefined,
  compile: vi.fn(async () => {}),
  closeScout: vi.fn(async () => {}),
  seeds: vi.fn(async () => {}),
  evidence: undefined as ((n: number) => { lead: number[], led: number } | null) | undefined,
}))
vi.mock('../../src/source/decode.ts', async (load) => ({
  ...await load<typeof import('../../src/source/decode.ts')>(), frameReader: state.reader,
}))
vi.mock('../../src/seeds/index.ts', async (load) => ({
  ...await load<typeof import('../../src/seeds/index.ts')>(), seedPipes: state.seeds,
}))
vi.mock('../../src/link/exact.ts', () => ({ exactOf: async () => ({ exact: state.exact }) }))
vi.mock('../../src/stages.ts', async (original) => ({
  ...await original<typeof import('../../src/stages.ts')>(),
  tapHashes: async () => [],
}))
vi.mock('../../src/analyse/compile.ts', () => ({ compileAhead: state.compile, compileScan: async () => {} }))
vi.mock('../../src/analyse/cuts-gpu.ts', () => ({
  AHEAD: 6,
  cutScan: async (...args: unknown[]) => {
    state.cutMode(args[4])
    let start = 0, at = 0, whole = false
    const end = (last: number) => ({ frames: [start, last], whole })
    return {
      restart: (n: number, full: boolean) => { start = at = n; whole = full },
      push: async () => {
        const n = at++
        if (state.fail || n === state.failAt) throw new Error('cut failure')
        if (!state.cuts.has(n)) return { n, pair: state.evidence?.(n) }
        const finished = end(n - 1)
        start = n
        whole = true
        return { n, finished }
      },
      end, idle: async () => {}, destroy: () => {},
    }
  },
}))
vi.mock('../../src/source/index.ts', () => ({
  frameSource: async (_g: unknown, input: Feed, o: {
    ordered?: boolean, capture?: Capture,
    onCut?: (n: number, b: unknown, kind: unknown) => void,
    into?: (n: number, b: Uint8Array, row?: unknown, kind?: unknown, slot?: { data: Uint8Array<ArrayBuffer> }) => void,
  }) => {
    expect(o.ordered).toBe(true)
    if (!o.onCut) await state.replay?.(input)
    const cached = !o.onCut && input.holds ? input.planes?.(input, {}) : undefined
    state.sources++
    // Exchange one writable slot like the native reader. Only the tiny fixture uses a full copy.
    const slot = state.capture && input.config.codedWidth === W ? { data: new Uint8Array(W * H * 3 / 2) } : undefined
    const picture = (n: number, stored: boolean) => {
      if (!stored && o.into) {
        if (slot) {
          slot.data[0] = n
          o.into(n, slot.data, undefined, undefined, slot)
        } else o.into(n, new Uint8Array(6).fill(n))
      }
      const extended = state.capture && o.capture?.extend()
      const size = W * H * (extended ? 4 : 2)
      state.live++
      state.peak = Math.max(state.peak, state.live)
      let alive = true
      const frame = { frame: n, size, destroy: () => { expect(alive).toBe(true); alive = false; state.live-- } }
      try {
        state.capture?.(frame as unknown as GPUBuffer, extended ? o.capture : undefined)
        o.onCut?.(n, {}, { native: true })
        return frame
      } catch (error) {
        frame.destroy()
        throw error
      }
    }
    return {
      covered: (_first: number, last: number) => last < state.covered,
      slide: (_feed: Feed, shift: number) => { state.shifts.push(shift) },
      range: async (a: number, b: number) => {
        state.read?.(a)
        if (!state.open || state.refuse) return { verdict: 'refused', luma: [], flushed: [b] }
        // As src/source/index.ts does: a verified frame reaches `into` and `onCut` as it is decoded. A frame
        // that only a flush gives then refuses the range, and every luma copy is dropped.
        if (a === state.refuseFrom) {
          for (let n = a; n < a + state.verifiedBeforeRefusal; n++) {
            picture(n, false).destroy()
          }
          return { verdict: 'refused', luma: [], flushed: [b] }
        }
        const luma = []
        if (cached) await cached.range(a, b, async (n, bytes) => { o.into?.(n, bytes) })
        try {
          for (let n = a; n <= b; n++) luma.push(picture(n, !!cached))
        } catch (error) {
          for (const f of luma) f.destroy()
          throw error
        }
        return { verdict: 'frames', luma }
      },
      close: () => { cached?.close(); state.closed++ },
    }
  },
}))
vi.mock('../../src/scout/index.ts', () => ({ scout: async (_g: Gpu, pace: Pace) => ({
  destroy: state.closeScout,
  run: async (_frames: unknown, _bound: unknown, o: { deferStill: boolean, closer?: Links }) => {
    expect(o.deferStill).toBe(true)
    state.closer.push(o.closer)
    state.luma.push((_frames as { frame: number }[]).map((x) => x.frame))
    const stages = ['refine', 'zoom Q', 'zoom H', 'picks']
    for (const name of stages) {
      if (!state.batchSizes.length) pace.took(name, 16, 48, true, true)
      for (let i = 0; i < 16; i++) pace.took(name, 16, 0.3, true, true)
    }
    state.batchSizes.push(stages.map((name) => pace.size(name, 120)))
    return { verdict: 'goes on', pairs: [], noise: {}, stride: 1, ...state.search?.((_frames as unknown[]).length) }
  },
}) }))
vi.mock('../../src/analyse/shadow.ts', () => ({
  timingFor: () => ({}),
  shadowOn: vi.fn(async (_g: unknown, feed: Feed, _gate: unknown, options: {
    scanned?: Map<number, Scanned>, timing: unknown, independentLimit: () => number | undefined, spare?: SectionBuffers, keepInputBytes?: number, playing?: () => boolean
  }) => ({
    judge: async (a: number, b: number, offset: number, _s: unknown, _active: unknown, kept: string, ask: GateAsk) => {
      state.buffers(options.spare, options.keepInputBytes)
      state.handoff?.(options.scanned, options.keepInputBytes)
      await state.inspect?.(feed)
      state.readers.push(!!feed.planes)
      state.timing.push(options.timing)
      state.limits.push(options.independentLimit())
      state.instants.push([...ask.instants])
      const { span } = ask
      expect(ask.submitMs).toBe(12)
      state.checked.push([a, b, offset])
      expect(kept).toBe('float32')
      state.heldDuringGate.push(state.live)
      if (!state.pieces) expect(state.live).toBeLessThanOrEqual(state.most + (options.scanned?.size ?? 0))
      const extra = state.extra ? { order: { share: 0.0218 }, autoRefusal: '2.18% of the frame holds still' } : {}
      state.gate?.(a, ask)
      if (state.stop) return { stage: state.stop, reason: state.stop, ...(state.stop === 'layers' && { order: { share: 0.03 } }) }
      if (state.defer) return {
        stage: 'layers', reason: 'independent motion', order: { share: 0.0291 },
        deferred: { tracks: [], lead: 0, tau: 0.02, kind: { native: true, format: 'I420', matrix: 'bt709' } },
      }
      const outputs = Array.from({ length: span.outputs - Number(state.partial) }, () => [0])
      const entry = { ...span, verdict: 'moved', moved: { tracks: state.tracks, tau: 0.03, lead: 0, readings: { outputs } } }
      return { ...extra, stage: 'moved', gate: { entry, end: state.end, verdict: state.end === 'judged' ? 'moved' : 'repeat', outputs: span.outputs, kind: { native: state.native, format: 'I420', matrix: 'bt709' } } }
    },
    gated: (...args: unknown[]) => {
      expect(options.keepInputBytes).toBeUndefined()
      state.recheckClock(options.playing)
      return state.later(feed, ...args)
    },
    destroy: state.dispose,
  })),
}))

const track: VideoTrack = { id: 1, timescale: 90_000, config: { codec: 'avc1.640028', codedWidth: 2, codedHeight: 2 }, defaults: { flags: 0, size: 0, duration: 0 }, lengthSize: 4 }
const group = (start: number, length: number) =>
  Array.from({ length }, (_, i) => ({ time: (start + i) / 24, key: i === 0, data: Uint8Array.of(i) }))

const setup = async (from = 0, receive?: (d: Decision) => void, rate = 1, simd = false, portable = false, pictures?: PictureRate) => {
  const source = state.capture ? { ...track, config: { ...track.config, codedWidth: W, codedHeight: H } } : track
  const s = windowOf(source, from, undefined, pictures)
  if (portable) s.planes = state.reader
  const decisions: Decision[] = []
  const reader = await measureOn({} as Gpu, s, {
    simd, active: () => state.active, yield: () => undefined, decision: (d) => { decisions.push(d); receive?.(d) },
    head: () => ({ rate, epoch: state.epoch, time: state.now, playing: state.playing, mode: state.mode, pieces: state.pieces,
      paused: state.paused, background: state.background, ended: state.ended }),
  })
  return { s, reader, decisions }
}

beforeEach(() => {
  vi.mocked(shadowOn).mockClear()
  state.capture = undefined
  state.handoff = undefined
  state.active = true
  state.failAt = -1
  state.pieces = false
  state.peak = 0
  state.heldDuringGate = []
  state.luma = []
  state.gate = undefined
  state.search = undefined
  state.closer = []
  state.refuse = false
  state.most = 6
  state.read = undefined
  state.stop = undefined
  state.inspect = undefined
  state.replay = undefined
  state.reader.mockReset()
  state.cutMode.mockReset()
  state.buffers.mockReset()
  state.compile.mockReset()
  state.closeScout.mockReset()
  state.seeds.mockReset()
  state.evidence = undefined
  state.epoch = 0
  state.playing = true
  state.paused = undefined
  state.background = false
  state.ended = false
  state.shifts = []
  state.sources = 0
  state.closed = 0
  state.readers = []
  state.timing = []
  state.limits = []
  state.mode = 'auto'
  state.extra = false
  state.defer = false
  state.tracks = []
  state.later.mockReset()
  state.recheckClock.mockClear()
  state.dispose.mockClear()
  state.instants = []
  state.batchSizes = []
  state.covered = 0
  Object.assign(state, { exact: true, native: true, partial: false, now: -1, open: true, end: 'judged', fail: false, live: 0, checked: [], cuts: new Set(), refuseFrom: -1, verifiedBeforeRefusal: 1 })
})

describe('captured scan buffers', () => {
  const half = W * H * 2, full = half * 2, bulk = 4 * 1024 * 1024, cap = 64 * bulk
  const capture = () => {
    const frames: GPUBuffer[] = []
    const live = new Set<GPUBuffer>()
    const raw = new Map<GPUBuffer, GPUBuffer>()
    const offers: number[] = []
    state.capture = (frame, scan) => {
      frames.push(frame)
      scan?.retain(frame, available => {
        offers.push(available)
        if (available < bulk) return
        const buffer = { size: bulk, destroy: () => { expect(live.delete(buffer)).toBe(true) } } as GPUBuffer
        live.add(buffer)
        raw.set(frame, buffer)
        return { buffer, offset: 1024 * 1024, size: W * H * 3 / 2 }
      })
    }
    return { frames, live, raw, offers }
  }

  it('hands off only the completed range, rebases the next shot and drops its pending raw uploads', async () => {
    const { frames, live, raw } = capture()
    const { s, reader } = await setup()
    state.playing = false
    state.cuts.add(15)
    let first = 0
    state.handoff = (items, fresh) => {
      const start = first ? 3 : 0, length = first ? 9 : 15
      expect(items?.size).toBe(length)
      for (let i = 0; i < length; i++) {
        const frame = frames[first + i]!, entry = items!.get(start + i)!
        expect(entry.frame).toBe(frame)
        expect(entry.raw?.buffer).toBe(first && i < 3 ? undefined : raw.get(frame))
      }
      expect(live.size).toBe(first ? 6 : 15)
      expect(fresh).toBe(cap - live.size * bulk)
      // Link consumes one entry. The controller owns the unclaimed remainder.
      const claimed = items!.get(start)!
      items!.delete(start)
      claimed.frame.destroy()
      claimed.raw?.buffer.destroy()
      first += length
    }
    append(s, [...group(0, 12), ...group(12, 12)], true)
    try {
      for (const g of s.groups) await reader.scan(g)
      expect(first).toBe(24)
      expect([state.live, live.size]).toEqual([0, 0])
    } finally { await reader.destroy() }
  })

  it('caps the extended prefix and charges every padded allocation before linking', async () => {
    const { frames, live, offers } = capture()
    const { s, reader } = await setup()
    append(s, group(0, 169), true)
    state.handoff = (items, fresh) => {
      expect(items?.size).toBe(168)
      expect(items?.has(168)).toBe(false)
      expect(live.size).toBe(64)
      expect(fresh).toBe(0)
    }
    try {
      await reader.scan(s.groups[0]!)
      expect(frames.map(f => f.size)).toEqual([...Array(168).fill(full), half])
      expect(offers.slice(0, 64)).toEqual(Array.from({ length: 64 }, (_, i) => cap - i * bulk))
      expect(offers.every(n => n >= 0)).toBe(true)
      expect([state.live, live.size]).toEqual([0, 0])
    } finally { await reader.destroy() }
  })

  it('releases verified uploads of a refused prefix before another packet arrives', async () => {
    const { live, frames, raw } = capture()
    const { s, reader } = await setup()
    Object.assign(state, { playing: false, paused: true, covered: 66, refuseFrom: 18, verifiedBeforeRefusal: 2 })
    append(s, [...group(0, 140), ...group(140, 25)])
    const first = s.groups[0]!
    try {
      await reader.scan(first, undefined, first.last, true)
      expect(state.live).toBe(18)
      expect(raw.size).toBe(20)
      expect(live.has(raw.get(frames[18]!)!)).toBe(false)
      expect(live.has(raw.get(frames[19]!)!)).toBe(false)
      await reader.scan(first, undefined, first.last, true)
      expect(frames.length).toBe(20)
    } finally { await reader.destroy() }
    expect([state.live, live.size]).toEqual([0, 0])
  })

  it('cleans up transferred but unclaimed buffers if the analysis reader fails to open', async () => {
    const { live, raw } = capture()
    const { s, reader } = await setup()
    append(s, group(0, 12), true)
    vi.mocked(shadowOn).mockRejectedValueOnce(new Error('setup refused'))
    try {
      await expect(reader.scan(s.groups[0]!)).rejects.toThrow('setup refused')
      expect(raw.size).toBe(12)
      expect([state.live, live.size]).toEqual([0, 0])
    } finally { await reader.destroy() }
  })

  it('drops pending and earlier uploads on suspension and keeps the suspended range at half precision', async () => {
    const { live, frames } = capture()
    const { s, reader } = await setup()
    append(s, [...group(0, 12), ...group(12, 6)])
    state.read = n => {
      if (n !== 6) return
      expect(live.size).toBe(6)
      reader.pause()
      expect(live.size).toBe(0)
    }
    try {
      await reader.scan(s.groups[0]!)
      expect(frames.map(f => f.size)).toEqual([...Array(6).fill(full), ...Array(6).fill(half)])
      expect([state.live, live.size]).toEqual([12, 0])
    } finally { await reader.destroy() }
    expect([state.live, live.size]).toEqual([0, 0])
  })

  it('drops the whole pending batch if playback cancels before its first verdict', async () => {
    const { live, raw } = capture()
    const { s, reader, decisions } = await setup()
    state.evidence = n => {
      if (n === 5) state.active = false
      return null
    }
    append(s, group(0, 6), true)
    try {
      await reader.scan(s.groups[0]!)
      expect(raw.size).toBe(6)
      expect(decisions).toEqual([])
      expect([state.live, live.size]).toEqual([0, 0])
    } finally { await reader.destroy() }
  })

  it('releases a failed cut batch before the reader closes', async () => {
    const { live, raw } = capture()
    const { s, reader } = await setup()
    state.failAt = 2
    append(s, group(0, 6), true)
    try {
      await expect(reader.scan(s.groups[0]!)).rejects.toThrow('cut failure')
      expect(raw.size).toBe(6)
      expect([state.live, live.size]).toEqual([0, 0])
    } finally { await reader.destroy() }
  })

  it('starts capture after the incomplete prefix and never transfers its discarded pictures', async () => {
    const { frames, live } = capture()
    const { s, reader } = await setup(15)
    state.cuts.add(4)
    append(s, group(0, 18), true)
    state.handoff = (items, fresh) => {
      expect(items?.size).toBe(12)
      for (let i = 6; i < 18; i++) expect(items?.get(i)?.frame).toBe(frames[i])
      expect(fresh).toBe(cap - 12 * bulk)
    }
    try {
      await reader.scan(s.groups[0]!)
      expect(frames.map(f => f.size)).toEqual([...Array(6).fill(half), ...Array(12).fill(full)])
      expect(state.checked.map(([a, b]) => [a, b])).toEqual([[4, 17]])
    } finally { await reader.destroy() }
    expect([state.live, live.size]).toEqual([0, 0])
  })

  it.for(['diagnostic', 'evicted', 'sectioned'])('never transfers opportunistic buffers to %s reads', async mode => {
    const { frames, live } = capture()
    state.pieces = mode === 'sectioned'
    state.playing = false
    const diagnostic = mode === 'diagnostic'
    if (diagnostic) askTap({ type: 'diagnostic-stages', on: true }, () => {})
    const { s, reader } = await setup()
    const count = diagnostic ? 6 : state.pieces ? 366 : 181
    append(s, group(0, count), true)
    state.handoff = (items, fresh) => {
      expect(items).toBeUndefined()
      expect(fresh).toBe(mode === 'evicted' ? cap : 0)
      expect(live.size).toBe(0)
    }
    try {
      await reader.scan(s.groups[0]!)
      expect(state.checked).toHaveLength(state.pieces ? 3 : 1)
      expect(frames.filter(f => f.size === full)).toHaveLength(diagnostic ? 0 : 168)
      expect(frames.slice(168).every(f => f.size === half)).toBe(true)
    } finally { tapStop(); await reader.destroy() }
    expect([state.live, live.size]).toEqual([0, 0])
  })

  it('stops capture when an active display claim evicts the opening of the next shot', async () => {
    const { frames, live } = capture()
    let retained: Retained | undefined
    const { s, reader } = await setup(0, d => { if (!d.first) retained = d.take?.() }, 1, false, true)
    state.playing = false
    state.cuts.add(228)
    append(s, [...group(0, 228), ...group(228, 24), ...group(252, 24)], true)
    try {
      await reader.scan(s.groups[0]!)
      await reader.scan(s.groups[1]!)
      expect(retained).toBeDefined()
      expect(frames.slice(234, 240).every(f => f.size === full)).toBe(true)
      expect(frames.slice(240).map(f => f.size)).toEqual(Array(12).fill(half))
      expect(live.size).toBe(0)
      retained!.release()
      retained = undefined
      await reader.scan(s.groups[2]!)
      expect(frames.slice(240).map(f => f.size)).toEqual(Array(36).fill(half))
      expect(state.checked.map(([a, b]) => [a, b])).toEqual([[0, 227], [228, 275]])
    } finally { retained?.release(); await reader.destroy() }
    expect([state.live, live.size]).toEqual([0, 0])
  })

  it('counts the full size of a different open shot during a retry', async () => {
    const { frames, live } = capture()
    const { s, reader } = await setup()
    state.now = 60
    state.cuts = new Set([311, 317])
    append(s, [...group(0, 311), ...group(311, 6), ...group(317, 49), ...group(366, 24)])
    try {
      for (const g of s.groups) await reader.scan(g)
      expect(frames.slice(-49).every(f => f.size === full)).toBe(true)
      expect(state.live).toBe(49)
      state.playing = false
      state.most = 49
      state.handoff = (items, fresh) => {
        expect(items).toBeUndefined()
        expect(fresh).toBe(0)
        expect(live.size).toBe(0)
      }
      expect(await reader.again(0, 310)).toMatchObject({ reason: 'moved' })
      expect(state.live).toBe(49)
    } finally { await reader.destroy() }
    expect([state.live, live.size]).toEqual([0, 0])
  })
})

describe('a fresh analysis of the player’s stream', () => {
  it.for([false, true])('keeps all cut measurements for diagnostic playback, recording=%s', async (recording) => {
    if (recording) askTap({ type: 'diagnostic-stages', on: true }, () => {})
    try {
      const { reader } = await setup()
      expect(state.cutMode).toHaveBeenCalledExactlyOnceWith(!recording)
      await reader.destroy()
    } finally { tapStop() }
  })

  it('finishes the scout before freeing the open shot or lending the device', async () => {
    const { s, reader } = await setup()
    append(s, [...group(0, 24), ...group(24, 24)])
    await reader.scan(s.groups[0]!)
    expect(state.live).toBe(24)
    const pause = Promise.withResolvers<void>()
    const entered = Promise.withResolvers<void>()
    state.closeScout.mockImplementationOnce(() => { entered.resolve(); return pause.promise })
    const done = reader.destroy()
    try {
      expect(await Promise.race([done.then(() => 'closed'), entered.promise.then(() => 'closing')])).toBe('closing')
      expect(state.live).toBe(24)
    } finally { pause.resolve(); await done }
    expect(state.closeScout).toHaveBeenCalledOnce()
    expect(state.live).toBe(0)
  })

  it('keeps an in-flight check and the remaining sections of that pan on the same measured grid', async () => {
    state.playing = false
    state.pieces = true
    const { s, reader, decisions } = await setup(0, undefined, 1, false, false, 36)
    state.gate = () => { s.pictureRate = 48 }
    state.cuts.add(370)
    append(s, [...group(0, 360), ...group(360, 6), ...group(366, 24)], true)
    for (const g of s.groups) await reader.scan(g)
    expect(decisions.map(d => d.pictureRate)).toEqual([36, 36, 36, 48])
    expect(decisions.map(d => d.checked?.step)).toEqual([[1, 3], [1, 3], [1, 3], [1, 2]])
    expect(state.buffers.mock.calls.map(([, allowance]) => allowance)).toEqual([0, 0, 0, 256 * 1024 * 1024])
    await reader.destroy()
    expect(state.live).toBe(0)
  })

  it.for([36, 48, 60, 120] as const)('finishes a deferred check from the compressed group on the same outputs without the scan reader, %i pictures a second', async (pictures) => {
    state.playing = false
    const { s, reader, decisions } = await setup(0, undefined, 1, false, false, pictures)
    state.defer = true
    state.cuts.add(25)
    append(s, [...group(0, 24), ...group(24, 24)], true)
    await reader.scan(s.groups[0]!)
    await reader.scan(s.groups[1]!)
    await reader.destroy()
    const job = decisions[1]!.deferred!
    expect(job).toMatchObject({ share: 0.0291, reason: 'independent motion', span: { frames: [25, 47], step: checkedAt(stepAt(pictures)) } })
    expect(state.live).toBe(0)
    const before = state.dispose.mock.calls.length
    const { span } = job
    const moved = { ...job.linked, readings: { outputs: Array.from({ length: span.outputs }, () => [0]) } }
    const gate = { end: 'judged', outputs: span.outputs, verdict: 'moved', kind: job.linked.kind,
      entry: { ...span, moved, verdict: 'moved' } }
    state.later.mockResolvedValueOnce(gate)
    const playing = () => false
    const result = await recheck({} as Gpu, s, job, () => true, () => undefined, false, playing)
    expect(state.recheckClock).toHaveBeenCalledWith(playing)
    expect(result).toMatchObject({ ...span, independentShare: 0.0291, autoRefusal: job.reason })
    const [feed, first, last, base, linked, ask] = state.later.mock.calls[0]!
    expect(feed.planes).toBeUndefined()
    expect(feed.holds).toBeUndefined()
    expect([first, last, base]).toEqual([25, 47, -24])
    expect(linked).toBe(job.linked)
    expect(ask.instants).toEqual(state.instants[1])
    expect(state.dispose).toHaveBeenCalledTimes(before + 1)
    expect(state.checked).toHaveLength(2)
    const kind = (k: object) => ({ kind: { ...gate.kind, ...k } }), entry = (e: object) => ({ entry: { ...gate.entry, ...e } })
    const invalid = [
      { end: 'unreadable' }, { entry: undefined }, { verdict: 'repeat' }, { outputs: span.outputs - 1 },
      kind({ native: false }), kind({ format: 'NV12' }), kind({ matrix: 'smpte170m' }), kind({ depth: 10 }),
      entry({ step: [1, 4] }), entry({ frames: [24, 47] }), entry({ frames: [25, 46] }), entry({ first: span.first + 1 }), entry({ outputs: span.outputs - 1 }),
      entry({ moved: { ...moved, readings: { outputs: moved.readings.outputs.slice(1) } } }),
    ]
    for (const part of invalid) {
      state.later.mockResolvedValueOnce({ ...gate, ...part })
      expect(await recheck({} as Gpu, s, job, () => true, () => undefined), JSON.stringify(part)).toBeUndefined()
    }
    expect(state.dispose).toHaveBeenCalledTimes(before + 1 + invalid.length)
    state.later.mockResolvedValueOnce(gate)
    await recheck({} as Gpu, s, job, () => true, () => undefined, true)
    const [verified] = state.later.mock.calls.at(-1)!
    verified.planes(verified, {})
    expect(state.reader).toHaveBeenCalledWith(verified, { simd: true, borrow: true }, 'i420')
  })

  it('does not open a reader when an override is cancelled or its group has gone', async () => {
    const s = windowOf(track, 0)
    append(s, group(0, 24), true)
    const job: Deferred = {
      span: { frames: [0, 23], ...outputsIn(0, 23, 24, [2, 5]) }, share: 0.04, reason: 'independent motion',
      linked: { tracks: [], lead: 0, tau: 0.02, kind: { native: true, format: 'I420', matrix: 'bt709' } },
    }
    expect(await recheck({} as Gpu, s, job, () => false, () => undefined)).toBeUndefined()
    s.groups.length = 0
    expect(await recheck({} as Gpu, s, job, () => true, () => undefined)).toBeUndefined()
    expect(state.later).not.toHaveBeenCalled()
    expect(state.dispose).not.toHaveBeenCalled()
  })

  it.for([
    { mode: { independentPercent: 3 }, limit: 0.03 }, { mode: 'keep' as const, limit: 1 },
  ])('uses the current motion limit $limit during analysis and keeps Auto separate from extra attempts', async ({ mode, limit }) => {
    const { s, reader, decisions } = await setup()
    state.cuts.add(12)
    state.mode = mode
    state.extra = true
    state.gate = () => { state.mode = 'auto'; state.extra = false }
    append(s, group(0, 24), true)
    await reader.scan(s.groups[0]!)
    expect(state.limits).toEqual([limit, undefined])
    expect(decisions[0]?.shot).toBeUndefined()
    expect(decisions[0]?.reason).toContain('2.18%')
    expect(decisions[0]?.checked).toMatchObject({ verdict: 'moved', independentShare: 0.0218 })
    expect(decisions[1]?.shot).toBeDefined()
    await reader.destroy()
  })

  it.for(['playing', 'paused', 'hidden', 'ended', 'waiting', 'unspecified'])('overlaps motion compilation only with a visible pause (%s)', async (kind) => {
    const { s, reader } = await setup()
    state.playing = kind === 'playing'
    state.paused = kind === 'unspecified' ? undefined : !state.playing && kind !== 'waiting'
    state.background = kind === 'hidden'
    state.ended = kind === 'ended'
    state.evidence = () => ({ lead: [0, -1], led: 0.2 })
    const order: string[] = []
    state.seeds.mockImplementation(() => {
      order.push('compile')
      return new Promise(() => {})
    })
    state.search = () => { order.push('search'); return { searched: 0, searchMs: 0, verdict: 'stopped' } }
    state.cuts.add(8)
    append(s, group(0, 16), true)
    await reader.scan(s.groups[0]!)
    await reader.destroy()
    expect(order).toEqual(kind === 'paused' ? ['compile', 'search', 'search'] : ['search', 'search'])
    expect(state.compile).not.toHaveBeenCalled()
  })

  it('waits for a supported nonzero shift before warming a paused search', async () => {
    const { s, reader } = await setup()
    state.playing = false
    state.paused = true
    state.evidence = n => n < 6 ? null : n < 12 ? { lead: [0, 0], led: 1 } : { lead: [1, 0], led: n < 18 ? 0 : 1 }
    state.search = () => ({ searched: 0, searchMs: 0, verdict: 'stopped' })
    append(s, [...group(0, 6), ...group(6, 6), ...group(12, 6), ...group(18, 6)], true)
    for (const g of s.groups) {
      await reader.scan(g)
      expect(state.seeds).toHaveBeenCalledTimes(g.first < 18 ? 0 : 1)
    }
    await reader.destroy()
  })

  it('waits for four consecutive pictures and does not fail a scan on speculative compilation', async () => {
    const { s, reader } = await setup()
    state.playing = false
    state.paused = true
    state.evidence = () => ({ lead: [-1, 0], led: 0.5 })
    state.seeds.mockRejectedValueOnce(new Error('not ready'))
    state.search = () => ({ searched: 0, searchMs: 0, verdict: 'stopped' })
    state.cuts.add(3)
    append(s, [...group(0, 6), ...group(6, 8)], true)
    await reader.scan(s.groups[0]!)
    expect(state.seeds).not.toHaveBeenCalled()
    await reader.scan(s.groups[1]!)
    expect(state.seeds).toHaveBeenCalledTimes(1)
    await reader.destroy()
    expect(state.live).toBe(0)
  })

  it('asks for the programs of the later stages once, as the first shot that passes its search is linked', async () => {
    const { s, reader } = await setup()
    const order: string[] = []
    const verdicts = ['stopped', 'goes on', 'goes on']
    // the shot does not wait for them
    state.compile.mockImplementation(() => { order.push('compile'); return new Promise(() => {}) })
    state.search = () => { order.push(verdicts[0]!); return { searched: 0, searchMs: 0, verdict: verdicts.shift() } }
    state.inspect = async () => { order.push('link') }
    for (const n of [8, 16]) state.cuts.add(n)
    append(s, group(0, 24), true)
    await reader.scan(s.groups[0]!)
    await reader.destroy()
    expect(order).toEqual(['stopped', 'goes on', 'compile', 'link', 'goes on', 'link'])
  })

  it('continues a pan across appends and closes it only at a cut, before end of file', async () => {
    const { s, reader, decisions } = await setup()
    state.cuts.add(14)
    append(s, [...group(0, 8), ...group(8, 8)])
    await reader.scan(s.groups[0]!)
    expect(decisions).toEqual([])
    append(s, group(16, 8))
    await reader.scan(s.groups[1]!)
    expect(decisions[0]?.shot).toMatchObject({ frames: [0, 13], verdict: 'moved' })
    expect(decisions[0]?.shot?.moved?.readings).toBeUndefined()
    expect(s.complete).toBe(false)
    append(s, [], true)
    await reader.scan(s.groups[2]!)
    expect(state.checked).toEqual([[0, 13, -0], [14, 23, -8]])
    expect(state.readers).toEqual([true, true])
    expect(state.timing[0]).toBeDefined()
    expect(state.timing[0]).toBe(state.timing[1])
    expect(state.batchSizes).toEqual([[4, 4, 4, 4], [8, 8, 8, 4]])
    await reader.destroy()
    expect(state.live).toBe(0)
  })

  it('starts mid-shot after a seek and skips the incomplete range', async () => {
    const { s, reader, decisions } = await setup(15)
    state.cuts.add(8)
    append(s, group(0, 16), true)
    await reader.scan(s.groups[0]!)
    expect(decisions.map((r) => r.reason)).toEqual(['partial shot', 'moved'])
    expect(state.checked).toEqual([[8, 15, -0]])
    await reader.destroy()
    expect(state.live).toBe(0)
  })

  it('releases a partial shot on each batch and keeps a cut inside the next batch', async () => {
    const { s, reader, decisions } = await setup(15)
    append(s, [...group(0, 128), ...group(128, 18)], true)
    await reader.scan(s.groups[0]!)
    expect(decisions).toEqual([])
    expect(state.live).toBe(0)
    state.cuts.add(131)
    await reader.scan(s.groups[1]!)
    expect(decisions.map((x) => [x.first, x.last, x.reason])).toEqual([[0, 130, 'partial shot'], [131, 145, 'moved']])
    expect(state.checked).toEqual([[131, 145, -128]])
    await reader.destroy()
    expect(state.live).toBe(0)
  })

  it('can finish checking a playing final shot without spending the next shot’s time', async () => {
    const { s, reader, decisions } = await setup()
    state.cuts.add(12)
    state.now = 0.65
    append(s, group(0, 48), true)
    await reader.scan(s.groups[0]!)
    expect(decisions.map((x) => x.reason)).toEqual(['already playing', 'moved'])
    expect(state.checked).toEqual([[12, 47, -0]])
    expect(decisions[1]?.shot?.frames).toEqual([12, 47])
    await reader.destroy()
    expect(state.live).toBe(0)
  })

  it('leaves the original in place when the final shot is almost over', async () => {
    const { s, reader, decisions } = await setup()
    state.now = 1.4
    append(s, group(0, 48), true)
    await reader.scan(s.groups[0]!)
    expect(decisions.map((x) => x.reason)).toEqual(['already playing'])
    expect(state.checked).toEqual([])
    await reader.destroy()
  })

  it.for([[25, 0], [37, 0.5], [73, 1.5], [145, 2]] as const)('limits a running check on %i frames to %s extra seconds', async ([count, extra]) => {
    const { s, reader, decisions } = await setup()
    state.cuts.add(count)
    state.gate = (a, ask) => {
      if (a) return
      expect(ask.inTime({ count, moving: 1, proofs: 0 })).toBe(true)
      state.now = extra - 0.001
      expect(ask.due()).toBe(true)
      state.now = extra
      expect(ask.due()).toBe(false)
    }
    append(s, group(0, count + 6), true)
    await reader.scan(s.groups[0]!)
    expect(decisions[0]?.shot).toBeUndefined()
    await reader.destroy()
  })

  it('can finish a running check before the next cut without accepting a late start or missing evidence', async () => {
    for (const fault of ['none', 'late start', 'incomplete']) {
      const { s, reader, decisions } = await setup()
      state.now = -0.1
      state.cuts.add(72)
      state.partial = fault === 'incomplete'
      state.gate = (a, ask) => {
        if (a) return
        if (fault === 'late start') state.now = 0
        expect(ask.inTime({ count: 72, moving: 1, proofs: 0 })).toBe(fault !== 'late start')
        state.now = 1.1
      }
      append(s, group(0, 84), true)
      await reader.scan(s.groups[0]!)
      expect(!!decisions[0]?.shot).toBe(fault === 'none')
      expect(state.live).toBe(0)
      await reader.destroy()
    }
  })

  describe('begins only what could be ready in time as a pan', () => {
    // Three pans of 48 frames, at 0, 2 and 4 seconds. The first two show what a pan costs: 47 searched pairs at 20 ms,
    // then 48 frames linked at 50 ms and checked at 60 ms. That is 3.34 s to the last link and 6.22 s to the last
    // picture. The first linking and the first checks also make their programs, so only the second ones count. The
    // third pan can be checked until 4.958 s, a second before its last frame.
    type Case = {
      link?: number, check?: number, rate?: number, final?: boolean, frames?: number, cold?: number, read?: number, pictures?: PictureRate
      searching?: () => void, between?: (s: Window) => void,
      /** What ends the second pan's linking or checks early, and after how many ms more. */
      stopped?: (ask: GateAsk) => number | undefined,
    }
    /** The steps that the shots of the last run were checked at. */
    let steps: unknown[] = []
    const third = async (lead: number, o: Case = {}) => {
      let wall = 0
      steps = []
      const clock = vi.spyOn(performance, 'now').mockImplementation(() => wall)
      const { link = 50, check = 60, frames = 48, cold = 3000 } = o
      const end = 96 + frames
      state.now = -20
      state.cuts = new Set(o.final ? [48, 96] : [48, 96, end])
      state.read = () => { wall += 6 * (o.read ?? 0) }
      state.search = (n) => {
        const searchMs = 20 * (n - 1)
        // the search's own programs are made outside of its time
        wall += searchMs + cold
        o.searching?.()
        return { searched: n - 1, searchMs }
      }
      state.gate = (first, ask) => {
        state.stop = undefined
        state.end = 'judged'
        wall += link * 48 + (first === 0 ? cold : 0)
        const more = first === 48 ? o.stopped?.(ask) : undefined
        if (more !== undefined) {
          wall += more
          return
        }
        expect(ask.inTime({ count: 48, moving: 1, proofs: 0 })).toBe(true)
        const [p, q] = ask.span.step!
        wall += check * 48 * (p === 1 && q === 5 ? 4 / 3 : 1) + (first === 0 ? cold : 0)
      }
      const { s, reader, decisions } = await setup(0, (d) => {
        steps.push(d.checked?.step)
        if (d.first !== 48) return
        state.now = 4 - lead
        o.between?.(s)
      }, o.rate, false, false, o.pictures)
      try {
        append(s, [...group(0, 48), ...group(48, 48), ...group(96, frames), ...(o.final ? [] : group(end, 24))], true)
        for (const g of s.groups) await reader.scan(g)
        const d = decisions[2]!
        expect(d).toMatchObject({ first: 96, last: end - 1 })
        // Only what was left for lack of time can have another chance.
        expect(d.late).toBe(d.reason === 'not enough time' ? true : undefined)
        return d.reason
      } finally {
        clock.mockRestore()
        await reader.destroy()
        expect(state.live).toBe(0)
      }
    }

    it.for([
      { what: 'its pictures are checked just in time', lead: 5.27, reason: 'moved' },
      { what: 'its pictures would be checked too late', lead: 5.25, reason: 'not enough time' },
      { what: 'it is linked just before playback reaches it', lead: 3.35, check: 5, reason: 'moved' },
      { what: 'playback would reach it before it is linked', lead: 3.33, check: 5, reason: 'not enough time' },
      { what: 'at double speed there is just enough time', lead: 11.49, rate: 2, reason: 'moved' },
      { what: 'at double speed there is too little', lead: 11.47, rate: 2, reason: 'not enough time' },
      { what: 'the last shot is linked and checked within itself', lead: 5.27, final: true, reason: 'moved' },
      { what: 'the last shot would run over its own end', lead: 5.25, final: true, reason: 'not enough time' },
      // 24 frames until 4.958 s: 23 pairs, 1.2 s of linking and 1.44 s of checks. None of them may run into the shot.
      { what: 'a shot of one second is ready before it starts', lead: 3.11, frames: 24, reason: 'moved' },
      { what: 'a shot of one second would come too late', lead: 3.09, frames: 24, reason: 'not enough time' },
      // 96 frames until 7.958 s: 47 pairs and 24 more searched, 4.8 s of linking and 5.76 s of checks. The last shot has
      // until a second before its end, any other one until the middle.
      { what: 'a long last shot has until its last second', lead: 9.03, final: true, frames: 96, reason: 'moved' },
      { what: 'a long last shot starts too late even for that', lead: 9.01, final: true, frames: 96, reason: 'not enough time' },
      { what: 'a long shot before a cut has until its middle', lead: 10.01, frames: 96, reason: 'moved' },
      { what: 'a long shot before a cut starts too late', lead: 9.99, frames: 96, reason: 'not enough time' },
    ])('$what', async ({ lead, reason, ...o }) => {
      expect(await third(lead, o)).toBe(reason)
    })

    // The third pan ends at 5.958 s. Its search and linking take 3.34 s and its checks for 120 pictures a second 3.84 s. A pan
    // of 168 frames behind it takes 1.68 s to read, 1.3 s to search and 8.4 s to link: 18.56 s in all.
    const fine = stepAt(120), coarse = stepAt(60)
    it.for([
      { what: 'a long camera move behind it still has its time', lead: 16.61, step: fine },
      { what: 'a long camera move behind it could come too late', lead: 16.59, step: coarse },
      { what: '40 pictures need them as well', lead: 16.61, pictures: 40, step: fine },
      { what: '30 pictures never need them', lead: 24, pictures: 30, step: coarse },
      { what: 'nobody knows what reading takes', lead: 16.61, read: 0, step: coarse },
      { what: 'the video is paused', lead: 0.1, between: () => { state.playing = false }, step: fine },
      { what: 'this computer is too slow to draw so many', lead: 16.61, between: (s: Window) => { s.slowUntil[120] = s.slowUntil[40] = Infinity }, step: coarse },
    ] as const)('checks a pan for 120 pictures a second only if that costs no other its time: $what', async ({ lead, step, ...o }) => {
      expect(await third(lead, { read: 10, pictures: 120, ...o })).toBe('moved')
      // Nothing is known of the first one, which plays right away.
      expect(steps.slice(0, 3)).toEqual([coarse, 'pictures' in o && o.pictures === 30 || 'read' in o ? coarse : fine, step])
    })

    it.for([[30, 2, 5], [36, 1, 3], [48, 1, 2], [60, 2, 5]] as const)('checks %i pictures a second at one step, and has as much time for it as at 60', async ([pictures, ...step]) => {
      expect(await third(5.27, { pictures, read: 10 })).toBe('moved')
      expect(steps.slice(0, 3)).toEqual([step, step, step])
      expect(await third(5.25, { pictures, read: 10 })).toBe('not enough time')
    })

    it('begins anything while the video is paused', async () => {
      expect(await third(0.1, { between: () => { state.playing = false } })).toBe('moved')
    })

    it('leaves three frames to the search, which needs no time for them', async () => {
      expect(await third(0.1, { frames: 3 })).toBe('moved')
    })

    it('counts no stage that a hidden tab interrupted', async () => {
      // Nothing is known after searches that were interrupted.
      expect(await third(0.1, { searching: () => { state.epoch++ } })).toBe('moved')
      // After whole searches the other stages are priced by them: 2.188 s to the last link, 3.196 s to the last picture.
      const stopped = () => { state.epoch++; return undefined }
      expect(await third(2.25, { stopped })).toBe('moved')
      expect(await third(2.23, { stopped })).toBe('not enough time')
    })

    it('learns from a pan that playback reached while it was linked', async () => {
      const stopped = () => {
        state.now = 2
        state.stop = 'left'
        return 0
      }
      // 2.4 s of linking and no end: at least 50 ms a frame. The checks are priced by the search, at 21 ms.
      expect(await third(3.4, { stopped })).toBe('moved')
      expect(await third(3.38, { stopped })).toBe('not enough time')
      // Cut short after 0.24 s it tells nothing. The search prices both stages: 3.196 s to the last picture.
      expect(await third(2.25, { stopped, link: 5 })).toBe('moved')
      expect(await third(2.23, { stopped, link: 5 })).toBe('not enough time')
    })

    it('learns nothing from checks that playback cut short early', async () => {
      const stopped = (ask: GateAsk) => {
        ask.inTime({ count: 48, moving: 1, proofs: 0 })
        state.now = 3
        state.end = 'left'
        return 48
      }
      // the linking counts, at 50 ms a frame, and the search prices the checks
      expect(await third(3.4, { stopped })).toBe('moved')
      expect(await third(3.38, { stopped })).toBe('not enough time')
    })

    it.for([
      // The order comes last, so a layered shot had its whole linking. One without a track ended early and tells nothing.
      { stop: 'layers' as const, enough: 3.4, short: 3.38 }, { stop: 'none' as const, enough: 2.25, short: 2.23 },
    ])('learns the linking only from a shot that went through all of it ($stop)', async ({ stop, enough, short }) => {
      const stopped = () => {
        state.stop = stop
        return 0
      }
      expect(await third(enough, { stopped })).toBe('moved')
      expect(await third(short, { stopped })).toBe('not enough time')
    })
  })

  describe('gives a shot that was left for lack of time another chance', () => {
    // The second shot is left because playback is already inside it. The scan has gone on into the third.
    const left = async (portable = false) => {
      const made = await setup(0, (d) => { if (d.first === 0) state.now = 1.2 }, 1, false, portable)
      state.now = -1
      state.cuts = new Set([24, 72])
      append(made.s, [...group(0, 24), ...group(24, 48), ...group(72, 24), ...group(96, 24)])
      for (const g of made.s.groups) await made.reader.scan(g)
      expect(made.decisions.map((d) => [d.first, d.last, d.reason, d.late])).toEqual([
        [0, 23, 'moved', undefined], [24, 71, 'already playing', true],
      ])
      expect(state.live).toBe(24)
      state.most = 24
      return made
    }

    it.for(['before', 'search', 'linking', 'checks'] as const)('marks a shot that only lacked time (%s)', async (when) => {
      const { s, reader, decisions } = await setup()
      state.now = when === 'before' ? 0 : -1
      state.cuts = new Set([48])
      state.search = () => {
        if (when === 'search') state.now = 0
        return { searched: 47, searchMs: 1 }
      }
      state.gate = (_a, ask) => {
        if (when === 'linking') state.now = 0
        if (when === 'linking') state.stop = 'left'
        if (when !== 'checks') return
        ask.inTime({ count: 48, moving: 1, proofs: 0 })
        state.now = 1
        state.end = 'left'
      }
      append(s, [...group(0, 48), ...group(48, 24)], true)
      for (const g of s.groups.slice(0, 2)) await reader.scan(g)
      expect(decisions[0]).toMatchObject({ first: 0, last: 47, reason: 'already playing', late: true })
      expect(decisions[0]!.shot).toBeUndefined()
      await reader.destroy()
    })

    it.for([['linking', 'pauses'], ['linking', 'jumps back'], ['checks', 'pauses']] as const)('marks it too when the viewer, while its %s still ends, %s', async ([stage, then]) => {
      const { s, reader, decisions } = await setup()
      state.now = -1
      state.cuts = new Set([48])
      state.gate = (first, ask) => {
        if (first) return
        if (stage === 'checks') ask.inTime({ count: 48, moving: 1, proofs: 0 })
        state.now = 1
        expect(ask.due()).toBe(false)
        if (stage === 'checks') state.end = 'left'
        else state.stop = 'left'
        if (then === 'pauses') state.playing = false
        else state.now = -1
      }
      append(s, [...group(0, 48), ...group(48, 24)], true)
      for (const g of s.groups.slice(0, 2)) await reader.scan(g)
      expect(decisions[0]).toMatchObject({ first: 0, last: 47, reason: 'already playing', late: true })
      await reader.destroy()
    })

    it('takes the answer of a search that playback overtook', async () => {
      const { s, reader, decisions } = await setup()
      state.cuts = new Set([48])
      state.search = () => {
        state.now = 0
        return { searched: 47, searchMs: 1, verdict: 'stopped' }
      }
      append(s, [...group(0, 48), ...group(48, 24)], true)
      for (const g of s.groups) await reader.scan(g)
      expect(decisions[0]).toMatchObject({ first: 0, last: 47, reason: 'stopped' })
      expect(decisions[0]!.late).toBeUndefined()
      await reader.destroy()
    })

    it.for([
      { playing: true, now: 0.5, take: true },
      { playing: true, now: -2, take: false },
      { playing: false, now: 0.5, take: false },
    ])('hands off a complete native second look during nearby playback, playing $playing at $now', async ({ playing, now, take }) => {
      const { s, reader } = await left()
      state.now = now
      state.playing = playing
      let retained: Retained | undefined
      const result = await reader.again(24, 71, undefined, (d) => { retained = d.take?.() })
      expect(result?.reason).toBe('moved')
      expect(result?.take?.()).toBeUndefined()
      expect(!!retained).toBe(take)
      if (retained) {
        const { feed, base } = feedOf(s, 24, 71)!
        const fallback = vi.fn()
        const source = retained.pictures(base, fallback)(feed, {})
        const seen: number[] = []
        const read = await source.range(0, 47, async (n, bytes) => {
          expect(bytes[0]).toBe(n)
          seen.push(n)
        })
        expect(seen).toHaveLength(48)
        expect(read.passes).toBe(0)
        expect(fallback).not.toHaveBeenCalled()
        source.close()
        retained.release()
      }
      // The open shot is still accounted for. Display returned every borrowed picture.
      const loans = Array.from({ length: 6 }, () => ({ loan: 0 }))
      expect(loans.reduce((sum, d) => sum + reader.loans.lend(d).length, 0)).toBe(156)
      for (const d of loans) reader.loans.lost(d)
      await reader.destroy()
    })

    it.for(['display', 'early', 'ignored', 'failed', 'native'])('hands a nearby portable second look to the display before releasing unused slots (%s)', async (action) => {
      const { reader } = await left(action !== 'native')
      state.playing = false
      if (action === 'early') state.now = -2
      let retained: Retained | undefined
      const accept = vi.fn((d: Decision) => {
        if (action === 'failed') throw new Error('selection failed')
        if (action !== 'ignored') retained = d.take?.()
      })
      const job = reader.again(24, 71, undefined, accept)
      if (action === 'failed') await expect(job).rejects.toThrow(/selection failed/)
      else {
        const decision = await job
        expect(decision?.take?.()).toBeUndefined()
      }
      expect(accept).toHaveBeenCalledOnce()
      expect(!!retained).toBe(action === 'display')
      if (retained) {
        const src = retained.pictures(24)({ config: track.config, data: vi.fn(), units: [] }, {})
        const seen: number[] = []
        await src.range(0, 47, async (_n, data) => { seen.push(data[0]!) })
        expect(seen).toEqual(Array.from({ length: 48 }, (_, i) => i))
        src.close()
        retained.release()
      }
      const free = Array.from({ length: 8 }, () => reader.loans.lend({ loan: 0 }).length)
      expect(free.reduce((x, y) => x + y)).toBe(action === 'native' ? 156 : 216)
      await reader.destroy()
    })

    it.for(['portable', 'late', 'native'])('uses spare slots on an oversized second look only for a closer portable search (%s)', async (mode) => {
      const portable = mode !== 'native'
      const { reader } = await left(portable)
      state.playing = false
      const decoders = Array.from({ length: portable ? 6 : 4 }, () => ({ loan: 0 }))
      for (const d of decoders) expect(reader.loans.lend(d)).toHaveLength(32)
      state.inspect = async (feed) => {
        if (mode !== 'portable') return expect(feed.holds).toBeUndefined()
        const take = vi.fn(async () => {})
        state.reader.mockReturnValueOnce({ range: take, close: vi.fn() })
        const source = feed.planes!(feed, {})
        const seen: number[] = []
        await source.range(24, 47, async (n, data) => {
          expect(feed.holds?.(n, data)).toBe(true)
          seen.push(data[0]!)
        })
        source.close()
        expect(seen).toEqual(Array.from({ length: 24 }, (_, i) => i + 24))
        expect(take).not.toHaveBeenCalled()
      }
      let kept: Retained | undefined
      const result = await reader.again(24, 71, mode === 'late' ? undefined : [], (d) => { kept = d.take?.() })
      expect(result).toMatchObject({ reason: 'moved' })
      expect(kept).toBeUndefined()
      expect(reader.loans.lend({ loan: 0 })).toHaveLength(portable ? 24 : 28)
      for (const d of decoders) reader.loans.lost(d)
      await reader.destroy()
    })

    it('uses one verified decode for every stage on a second look and releases the planes afterwards', async () => {
      const { reader } = await left()
      state.playing = false
      let retained: Feed | undefined
      state.reader.mockImplementation(() => { throw new Error('second decode') })
      state.inspect = async (feed) => {
        retained = feed
        const src = feed.planes!(feed, {})
        try {
          for (const [a, b] of [[0, 47], [4, 39], [0, 23], [24, 47]] as const) {
            const seen: number[] = []
            const got = await src.range(a, b, async (n, bytes) => {
              expect(feed.holds?.(n, bytes)).toBe(true)
              seen.push(bytes[0]!)
            })
            expect(got.passes).toBe(0)
            expect(seen).toEqual(Array.from({ length: b - a + 1 }, (_, i) => a + i))
          }
        } finally { src.close() }
      }
      const read = vi.fn()
      state.read = read
      expect(await reader.again(24, 71)).toMatchObject({ reason: 'moved' })
      expect(read).toHaveBeenCalledTimes(8)
      expect(state.reader).not.toHaveBeenCalled()
      const src = retained!.planes!(retained!, {})
      await expect(src.range(0, 0, async () => {})).rejects.toThrow(/expired/)
      src.close()
      expect(Array.from({ length: 6 }, () => reader.loans.lend({ loan: 0 }).length)).toEqual([32, 32, 32, 32, 28, 0])
      await reader.destroy()
    })

    it('releases a refused second look and keeps the original packet path when other readers hold the room', async () => {
      const { reader } = await left()
      state.playing = false
      state.refuseFrom = 12
      expect(await reader.again(24, 71)).toBeUndefined()
      state.refuseFrom = -1
      const loans = Array.from({ length: 5 }, () => ({ loan: 0 }))
      expect(loans.map((d) => reader.loans.lend(d).length)).toEqual([32, 32, 32, 32, 28])
      state.inspect = async (feed) => { expect(feed.holds).toBeUndefined() }
      expect(await reader.again(24, 71)).toMatchObject({ reason: 'moved' })
      for (const d of loans) reader.loans.lost(d)
      state.inspect = async (feed) => { expect(feed.holds).toBeDefined() }
      expect(await reader.again(24, 71)).toMatchObject({ reason: 'moved' })
      await reader.destroy()
    })

    it.for([true, false])('does not price the next pan from a second search, with spare slots %s', async (room) => {
      let wall = 0
      const timer = vi.spyOn(performance, 'now').mockImplementation(() => wall)
      try {
        state.search = (n) => ({ searched: n - 1, searchMs: 20 * (n - 1) })
        state.gate = (_a, ask) => {
          wall += 5000
          ask.inTime({ count: 48, moving: 1, proofs: 0 })
          wall += 5000
        }
        const { reader } = await left()
        state.playing = false
        const loans = room ? [] : Array.from({ length: 5 }, () => ({ loan: 0 }))
        for (const d of loans) reader.loans.lend(d)
        state.search = (n) => ({ searched: n - 1, searchMs: 40 * (n - 1) })
        for (let i = 0; i < 2; i++) expect(await reader.again(24, 71)).toMatchObject({ reason: 'moved' })
        for (const d of loans) reader.loans.lost(d)
        state.playing = true
        // By the search alone a second of video takes 1.588 s: 23 pairs, 0.624 s of linking and 0.504 s of checks.
        state.now = 1.4
        expect(reader.ready(72, 95)).toBe(true)
        state.now = 1.42
        expect(reader.ready(72, 95)).toBe(false)
        await reader.destroy()
      } finally {
        timer.mockRestore()
      }
    })

    it.for([true, false])('reports verified planes on a second search, with spare slots %s', async (room) => {
      const { reader } = await left()
      state.playing = false
      const loans = room ? [] : Array.from({ length: 5 }, () => ({ loan: 0 }))
      for (const d of loans) reader.loans.lend(d)
      const planes: string[][] = []
      askTap({ type: 'diagnostic-stages', on: true }, (m) => {
        if (m.type === 'diagnostic-stage' && m.stage === 'planes') planes.push(JSON.parse(m.text).frames)
      })
      try {
        expect(await reader.again(24, 71)).toMatchObject({ reason: 'moved' })
        const expected = await Promise.all(Array.from({ length: 48 }, (_, i) => tapSha(new Uint8Array(6).fill(i))))
        await vi.waitFor(() => expect(planes).toHaveLength(1))
        expect(planes[0]).toEqual(expected)
        expect(state.buffers.mock.calls.at(-1)?.[1]).toBe(0)
      } finally {
        tapStop()
        for (const d of loans) reader.loans.lost(d)
        await reader.destroy()
      }
    })

    it('reads it again from its packets once the video is paused, and leaves the scan where it was', async () => {
      const { s, reader, decisions } = await left()
      expect(reader.ready(24, 71)).toBe(false)
      state.playing = false
      state.active = false
      expect(reader.ready(24, 71)).toBe(false)
      state.active = true
      expect(reader.ready(24, 71)).toBe(true)
      const sources = state.sources, closed = state.closed
      const d = await reader.again(24, 71)
      expect(d).toMatchObject({ first: 24, last: 71, reason: 'moved', shot: { frames: [24, 71], verdict: 'moved' } })
      expect(d!.late).toBeUndefined()
      // Its own 48 pictures, counted from the start of its group.
      expect(state.luma.at(-1)).toEqual(Array.from({ length: 48 }, (_, i) => i))
      expect([state.sources - sources, state.closed - closed]).toEqual([1, 1])
      // Only the open shot's pictures are left, and the decision went to the caller alone.
      expect(state.live).toBe(24)
      expect(decisions).toHaveLength(2)
      append(s, [], true)
      await reader.scan(s.groups[3]!)
      expect(decisions[2]).toMatchObject({ first: 72, last: 119, reason: 'moved' })
      expect(state.luma.at(-1)).toHaveLength(48)
      await reader.destroy()
      expect(state.live).toBe(0)
    })

    it('stops when playback goes on, when the reader refuses, and when the packets are gone', async () => {
      const { s, reader } = await left()
      state.playing = false
      state.gate = () => {
        state.playing = true
        state.stop = 'left'
      }
      expect(await reader.again(24, 71)).toMatchObject({ reason: 'already playing', late: true })
      // Playback goes on while the pictures are read. No more of them are read than the batch under way.
      state.playing = false
      const read: number[] = []
      state.read = (first) => {
        read.push(first)
        if (read.length === 2) state.playing = true
      }
      expect(await reader.again(24, 71)).toBeUndefined()
      expect(read).toHaveLength(2)
      expect(state.live).toBe(24)
      state.read = undefined
      expect(await reader.again(24, 71)).toBeUndefined()
      state.playing = false
      state.gate = undefined
      state.stop = undefined
      state.refuse = true
      expect(await reader.again(24, 71)).toBeUndefined()
      state.refuse = false
      expect(state.live).toBe(24)
      s.groups.splice(0, 2)
      expect(await reader.again(24, 71)).toBeUndefined()
      expect(state.live).toBe(24)
      await reader.destroy()
    })

    it.for([0, 1, 49, 120])('counts %i open half-precision pictures against the input allowance on a retry', async (open) => {
      const { s, reader } = await setup()
      state.now = 1
      const count = 360 - open
      state.cuts.add(count)
      const groups = [...group(0, 120), ...group(120, 120), ...group(240, 120)]
      append(s, open ? [...groups, ...group(360, 24)] : groups, !open)
      for (const g of s.groups) await reader.scan(g)
      expect(state.live).toBe(open)
      state.playing = false
      state.most = open
      expect(await reader.again(0, count - 1)).toMatchObject({ reason: 'moved' })
      expect(state.buffers.mock.calls.at(-1)?.[1]).toBe(Math.min(256 * 1024 * 1024, open * 1920 * 1080 * 2))
      await reader.destroy()
      expect(state.live).toBe(0)
    })

    it('waits until both shots have room', async () => {
      const { s, reader, decisions } = await setup()
      state.now = 1
      state.cuts = new Set([200])
      append(s, [...group(0, 120), ...group(120, 120), ...group(240, 120), ...group(360, 24)])
      for (const g of s.groups) await reader.scan(g)
      expect(decisions.map((d) => [d.first, d.last, d.late])).toEqual([[0, 199, true]])
      state.playing = false
      // 160 pictures of the open shot and 200 of this one are just what one long shot takes.
      expect(state.live).toBe(160)
      expect(reader.ready(0, 199)).toBe(true)
      expect(reader.ready(0, 200)).toBe(false)
      await reader.destroy()
    })
  })

  it.for([true, false])('starts a closer search from untouched verified scan planes, portable=%s', async (portable) => {
    const { s, reader, decisions } = await setup(0, undefined, 1, false, portable)
    const pairs: Links = []
    state.playing = false
    state.stop = 'none'
    state.search = () => ({ searched: 30, searchMs: 1, stride: 2, pairs })
    append(s, group(0, 60), true)
    await reader.scan(s.groups[0]!)
    expect(decisions[0]?.closer).toBe(pairs)
    state.stop = undefined
    state.search = undefined
    let seen = 0
    state.replay = async (feed) => {
      expect(feed.holds).toBeDefined()
      const checked = feed.planes!(feed, {})
      try {
        const result = await checked.range(0, 59, async (n, bytes) => {
          expect(feed.holds?.(n, bytes)).toBe(true)
          expect(bytes[0]).toBe(seen++)
        })
        expect(result.passes).toBe(0)
      } finally { checked.close() }
    }
    const planes: string[][] = []
    askTap({ type: 'diagnostic-stages', on: true }, (m) => {
      if (m.type === 'diagnostic-stage' && m.stage === 'planes') planes.push(JSON.parse(m.text).frames)
    })
    try {
      expect(await reader.again(0, 59, pairs)).toMatchObject({ reason: 'moved' })
      expect(seen).toBe(60)
      const expected = await Promise.all(Array.from({ length: 60 }, (_, i) => tapSha(new Uint8Array(6).fill(i))))
      await vi.waitFor(() => expect(planes).toEqual([expected]))
    } finally { tapStop() }
    state.replay = async (feed) => { expect(feed.holds).toBeUndefined() }
    await reader.again(0, 59, pairs)
    expect(state.live).toBe(0)
    await reader.destroy()
  })

  it.for([60, 168, 169])('keeps the native scan reserve when reclaiming a final second look of %i pictures', async (length) => {
    const { s, reader } = await setup()
    state.playing = false
    state.now = 0
    state.stop = 'none'
    const pairs: Links = []
    state.search = () => ({ searched: 30, searchMs: 1, stride: 2, pairs })
    append(s, group(0, length), true)
    await reader.scan(s.groups[0]!)
    state.stop = undefined
    state.search = undefined
    state.replay = async feed => { expect(!!feed.holds).toBe(length <= 120) }
    let retained: Retained | undefined
    const answer = await reader.again(0, length - 1, pairs, d => { retained = d.take?.() })
    expect(answer?.shot?.frames).toEqual([0, length - 1])
    expect(answer?.take?.()).toBeUndefined()
    expect(!!retained).toBe(length <= 168)
    const loans = Array.from({ length: 6 }, () => ({ loan: 0 }))
    expect(loans.reduce((sum, d) => sum + reader.loans.lend(d).length, 0)).toBe(retained ? 180 - length : 180)
    for (const d of loans) reader.loans.lost(d)
    await reader.destroy()
    if (retained) {
      const { feed, base } = feedOf(s, 0, length - 1)!
      const display = retained.pictures(base)(feed, {})
      const seen: number[] = []
      await display.range(0, length - 1, async (i, bytes) => {
        expect(bytes[0]).toBe(i)
        seen.push(i)
      })
      expect(seen).toHaveLength(length)
      display.close()
      retained.release()
    }
  })

  it.for(['late', 'pause', 'cancel', 'evict'])('reclaims an intact late scan only while its packets and slots are valid (%s)', async (action) => {
    const { s, reader, decisions } = await setup()
    state.now = 10
    append(s, group(0, 60), true)
    await reader.scan(s.groups[0]!)
    expect(decisions[0]?.late).toBe(true)
    state.playing = false
    state.now = 0
    if (action === 'pause') reader.pause()
    if (action === 'evict') s.groups.length = 0
    const hits: boolean[] = []
    state.replay = async (feed) => { hits.push(!!feed.holds) }
    if (action === 'cancel') state.read = (a) => { if (a === 6) state.active = false }
    const result = await reader.again(0, 59)
    expect(!!result?.shot).toBe(action === 'late' || action === 'pause')
    expect(hits).toEqual(action === 'evict' ? [] : [action !== 'pause'])
    expect(state.live).toBe(0)
    if (action === 'cancel') {
      state.active = true
      state.read = undefined
      expect((await reader.again(0, 59))?.shot).toBeDefined()
      expect(hits).toEqual([true, false])
    }
    expect(Array.from({ length: 6 }, () => reader.loans.lend({ loan: 0 }).length)).toEqual([32, 32, 32, 32, 32, 20])
    await reader.destroy()
  })

  it('keeps an outstanding retry local when a new seek uses the same picture numbers', async () => {
    const old = await setup()
    state.now = 10
    append(old.s, group(0, 60), true)
    await old.reader.scan(old.s.groups[0]!)
    expect(old.decisions[0]?.late).toBe(true)
    const fresh = await setup(7.5)
    append(fresh.s, group(0, 60).map((p) => ({ ...p, time: p.time + 7.5, data: Uint8Array.of(99) })), true)
    state.now = 7.5
    state.playing = false
    const started = Promise.withResolvers<void>(), finish = Promise.withResolvers<void>()
    const sources: boolean[] = []
    state.replay = async (feed) => {
      sources.push(!!feed.holds)
      if (sources.length === 1) {
        started.resolve()
        await finish.promise
      } else expect(await feed.data(0)).toEqual(Uint8Array.of(99))
    }
    const publish = vi.fn()
    const pending = old.reader.again(0, 59, undefined, publish)
    try {
      await started.promise
      old.reader.pause()
      expect((await fresh.reader.again(0, 59))?.shot).toBeDefined()
      expect(sources).toEqual([true, false])
      state.active = false
      finish.resolve()
      expect(await pending).toBeUndefined()
      expect(publish).not.toHaveBeenCalled()
      expect(state.live).toBe(0)
    } finally {
      finish.resolve()
      await pending
      await old.reader.destroy()
      await fresh.reader.destroy()
    }
  })

  describe('looks closer at a shot in which it found no camera move', () => {
    const pair = (a: number, still: boolean) => ({ a, b: a + 2, skipped: false, B: 0, candidates: [{ model: 'identity' as const, matrix: [], support: still ? POINTS : 0 }] })
    const pairs = Array.from({ length: 29 }, (_, q) => pair(2 * q, q >= 10))
    const none = async () => {
      const made = await setup()
      state.playing = false
      state.cuts = new Set([60])
      state.stop = 'none'
      state.search ??= () => ({ searched: 49, searchMs: 245, stride: 2, pairs })
      append(made.s, [...group(0, 60), ...group(60, 60)], true)
      for (const g of made.s.groups) await made.reader.scan(g)
      return made
    }

    it('hands on the pairs it was linked by, and searches each step between them once it is asked', async () => {
      const { reader, decisions } = await none()
      expect(decisions[0]).toMatchObject({ first: 0, last: 59, reason: 'none' })
      expect(decisions[0]!.closer).toBe(pairs)
      expect(state.closer).toEqual([undefined, undefined])
      state.search = undefined
      state.stop = undefined
      expect(await reader.again(0, 59, pairs)).toMatchObject({ first: 0, last: 59, reason: 'moved', shot: { frames: [0, 59], verdict: 'moved' } })
      expect(state.closer.at(-1)).toBe(pairs)
      // There is nothing closer than from each picture to the next.
      state.stop = 'none'
      expect((await reader.again(0, 59, pairs))!.closer).toBeUndefined()
      await reader.destroy()
    })

    it.for([
      ['each picture was linked to the next', () => { state.search = () => ({ searched: 59, searchMs: 590, stride: 1, pairs }) }],
      ['a move was found', () => { state.gate = () => { state.stop = 'layers' } }],
    ] as const)('asks for none where %s', async ([, change]) => {
      change()
      const { reader, decisions } = await none()
      expect(decisions.map((d) => d.closer)).toEqual([undefined, undefined])
      await reader.destroy()
    })

    it('begins none that could not be ready in time', async () => {
      const { reader } = await none()
      state.playing = true
      // The second shot has to be ready 1.91 s from here. At 5 ms a pair a pan of 60 pictures takes 0.97 s. The closer look
      // takes 0.71 s for linking and checks and 5 ms for each step that moved, the last step and the threshold's picks at rest
      // (36 in all, 59 where everything moved), and such a pan has to fit behind it.
      state.now = 2.05
      expect(reader.ready(60, 119, pairs)).toBe(true)
      expect(reader.ready(60, 119, Array.from({ length: 30 }, (_, q) => pair(2 * q, false)))).toBe(false)
      await reader.destroy()
    })
  })

  it.for(['reads', 'waits for a hidden page'])('tells what it takes to read on once the shot being read comes too late (%s)', async (what) => {
    let wall = 0
    const timer = vi.spyOn(performance, 'now').mockImplementation(() => wall)
    try {
      const { s, reader, decisions } = await setup()
      expect(reader.lead()).toBeUndefined()
      state.cuts.add(20)
      // A batch of six pictures takes 180 ms. The time of the checks between them is not the reading's.
      state.read = () => {
        wall += 180
        if (what !== 'reads') state.epoch++
      }
      state.gate = () => { wall += 5000 }
      append(s, [...group(0, 48), ...group(48, 48)])
      await reader.scan(s.groups[0]!)
      expect(decisions.map((d) => [d.first, d.last])).toEqual([[0, 19]])
      // The shot since frame 20 begins at 0.83 s.
      state.now = 0.8
      expect(reader.lead()).toBeUndefined()
      state.now = 0.84
      if (what === 'reads') expect(reader.lead()).toEqual({ read: 30, pan: 168 * 30 })
      else expect(reader.lead()).toBeUndefined()
      await reader.destroy()
    } finally {
      timer.mockRestore()
    }
  })

  it.for([[36, 215, 220], [48, 143, 147], [60, 179, 184], [120, 358, 367]] as const)('measures identical instants when the remuxer seeks to a preceding odd frame, %i pictures a second', async ([pictures, ...span]) => {
    state.playing = false
    const { s, reader, decisions } = await setup(3, undefined, 1, false, false, pictures)
    state.cuts.add(7)
    s.zero = 0.059
    append(s, group(65, 80).map((x) => ({ ...x, time: x.time + s.zero! })), true)
    await reader.scan(s.groups[0]!)
    const shot = decisions[1]!.shot!
    expect(shot.frames).toEqual([7, 79])
    // drawings 72 to 144 of the movie, and the last one's own time at its end
    expect([shot.first, shot.outputs]).toEqual(span)
    expect(shot.step).toEqual(checkedAt(stepAt(pictures)))
    expect(state.instants).toEqual([instantsOf(72, shot.first, shot.outputs, shot.step)])
    await reader.destroy()
  })

  it('releases a long shot as soon as it exceeds the limit and keeps the next shot intact', async () => {
    const { s, reader, decisions } = await setup()
    append(s, [...group(0, 360), ...group(360, 6), ...group(366, 24)])
    await reader.scan(s.groups[0]!)
    expect(state.live).toBe(360)
    await reader.scan(s.groups[1]!)
    expect(state.live).toBe(0)
    expect(decisions).toEqual([])
    state.cuts.add(370)
    append(s, [], true)
    await reader.scan(s.groups[2]!)
    expect(decisions.map((x) => [x.first, x.last, x.reason])).toEqual([[0, 369, 'long shot'], [370, 389, 'moved']])
    expect(state.checked).toEqual([[370, 389, -366]])
    await reader.destroy()
    expect(state.live).toBe(0)
  })

  it.for(['cut', 'pause', 'error', 'wait'] as const)('shares temporary buffers only across consecutive sections until %s', async (stop) => {
    state.pieces = true
    state.playing = false
    const { s, reader } = await setup()
    const freeLuma = vi.fn(), freeColour = vi.fn()
    const luma = { destroy: freeLuma } as unknown as GPUBuffer
    const colour = { destroy: freeColour } as unknown as GPUBuffer
    state.buffers.mockImplementationOnce((spare) => {
      expect(spare).toEqual({ luma: [], colour: [] })
      spare!.luma.push(luma)
      spare!.colour.push(colour)
      if (stop === 'error') throw new Error('motion check failed')
      if (stop === 'pause') reader.pause()
    }).mockImplementationOnce((spare) => {
      expect(spare!.luma[0]).toBe(stop === 'pause' ? undefined : luma)
      expect(spare!.colour[0]).toBe(stop === 'pause' ? undefined : colour)
    })
    if (stop === 'cut') state.cuts.add(370)
    append(s, [...group(0, 380), ...group(380, 12)])
    const scanning = reader.scan(s.groups[0]!)
    if (stop === 'error') await expect(scanning).rejects.toThrow('motion check failed')
    else {
      await scanning
      expect(state.buffers).toHaveBeenCalledTimes(stop === 'cut' ? 3 : 2)
    }
    expect(freeLuma).toHaveBeenCalledOnce()
    expect(freeColour).toHaveBeenCalledOnce()
    await reader.destroy()
    expect(state.live).toBe(0)
    expect(freeLuma).toHaveBeenCalledOnce()
    expect(freeColour).toHaveBeenCalledOnce()
  })

  it('waits through frame 359, then releases two cores and finishes the last one at the next cut', async () => {
    state.pieces = true
    state.playing = false
    const { s, reader, decisions } = await setup()
    append(s, [...group(0, 360), ...group(360, 6), ...group(366, 24)])
    await reader.scan(s.groups[0]!)
    expect(decisions).toEqual([])
    expect(state.live).toBe(360)
    await reader.scan(s.groups[1]!)
    expect(decisions.map((d) => [d.first, d.last])).toEqual([[0, 119], [120, 239]])
    expect(state.live).toBe(150)
    expect(state.heldDuringGate).toEqual([270, 150])
    state.cuts.add(370)
    append(s, [], true)
    await reader.scan(s.groups[2]!)
    expect(decisions.map((d) => [d.first, d.last, d.piece?.final])).toEqual([
      [0, 119, false], [120, 239, false], [240, 369, true], [370, 389, undefined],
    ])
    expect(state.checked.map(([a, b]) => [a, b])).toEqual([[0, 143], [96, 263], [216, 369], [370, 389]])
    expect(state.luma.map((f) => f.length)).toEqual([144, 168, 154, 20])
    expect(state.luma[0]!.slice(-48)).toEqual(state.luma[1]!.slice(0, 48))
    expect(state.luma[1]!.slice(-48)).toEqual(state.luma[2]!.slice(0, 48))
    for (const p of decisions.slice(0, 3)) {
      expect([p.take, p.offer, p.deferred]).toEqual([undefined, undefined, undefined])
      expect(p.shot?.frames).toEqual(p.piece!.frames)
      expect(p.piece?.shotStart).toBe(0)
    }
    expect(state.peak).toBeLessThanOrEqual(366)
    await reader.destroy()
    expect(state.live).toBe(0)
  })

  it.for([
    // The second core starts six seconds ahead, three at double speed. With both margins it has 168 frames: 65 pairs
    // searched at 10 ms, and by that price 2.18 s of linking and 1.76 s of checks. Its checks may run for two seconds
    // into it, one at double speed. The 120 frames of the core alone would fit.
    { what: 'normal', rate: 1, reason: 'moved' }, { what: 'fast', reason: 'not enough time' }, { what: 'paused', reason: 'moved' },
    { what: 'changed during', reason: 'moved' }, { what: 'changed after', reason: 'not enough time' },
    // 4.6 s of work in the 5 s until the core has run for two seconds. From the start of its margin it would be 4.4.
    { what: 'timed by its core', rate: 1.6, reason: 'moved' },
  ])('prices the sections of a long shot like any other shot ($what)', async ({ what, rate = 2, reason }) => {
    state.pieces = true
    const { s, reader, decisions } = await setup(0, (d) => {
      if (d.first === 0 && what === 'changed after') state.epoch++
    }, rate)
    state.search = () => {
      if (what === 'changed during') state.epoch++
      return { searched: 40, searchMs: 400 }
    }
    state.gate = (a) => { if (a === 0 && what === 'paused') state.playing = false }
    try {
      append(s, [...group(0, 360), ...group(360, 6), ...group(366, 48)])
      for (const group of s.groups) await reader.scan(group)
      expect(decisions.map((d) => d.reason)).toEqual(['moved', reason])
      expect(state.luma).toHaveLength(reason === 'moved' ? 2 : 1)
    } finally {
      await reader.destroy()
    }
  })

  it.for([[361, 60], [383, 60], [384, 60], [385, 60], [504, 60], [2009, 60], [384, 120], [385, 120], [384, 48], [385, 48], [385, 40], [385, 36], [385, 30]] as const)('uses the true end exactly once at %i frames and %i pictures a second', async ([n, pictures]) => {
    state.playing = false
    state.pieces = true
    const { s, reader, decisions } = await setup(0, undefined, 1, false, false, pictures)
    const packets = Array.from({ length: Math.ceil(n / 120) }, (_, i) => group(i * 120, Math.min(120, n - i * 120))).flat()
    append(s, packets, true)
    for (const g of s.groups) await reader.scan(g)
    expect(decisions.at(-1)?.last).toBe(n - 1)
    expect(decisions.at(-1)?.piece?.end).toBe(true)
    // 40 pictures a second are every third of 120, 36 every second of 72, and 30 every second of 60.
    const step = checkedAt(stepAt(pictures))
    expect(step).toEqual({ 30: [2, 5], 36: [1, 3], 40: [1, 5], 48: [1, 2], 60: [2, 5], 120: [1, 5] }[pictures])
    for (const [i, d] of decisions.entries()) {
      const [a, b] = d.piece!.frames
      const span = outputsIn(a, b, i === decisions.length - 1 ? n : Infinity, step)
      expect(d.shot).toMatchObject({ ...span, step })
      expect(state.instants[i]).toEqual(instantsOf(a, span.first, span.outputs, step))
      expect(d.first).toBe(i * 120)
      expect(d.piece!.index).toBe(i)
      expect(d.piece!.end).toBe(i === decisions.length - 1)
    }
    expect(state.peak).toBeLessThanOrEqual(366)
    expect(state.live).toBe(0)
    await reader.destroy()
  })

  it('never overlaps a published core if disabled during the scan and re-enabled at the cut', async () => {
    state.pieces = true
    state.playing = false
    const { s, reader, decisions } = await setup(0, () => { state.pieces = false })
    append(s, [...group(0, 366), ...group(366, 30)], true)
    state.cuts.add(380)
    await reader.scan(s.groups[0]!)
    expect(state.live).toBe(0)
    state.pieces = true
    await reader.scan(s.groups[1]!)
    expect(decisions.map((d) => [d.first, d.last, d.reason])).toEqual([[0, 119, 'moved'], [120, 379, 'long shot'], [380, 395, 'moved']])
    expect(state.live).toBe(0)
    await reader.destroy()
  })

  it('never starts a partial long shot or reuses luma across a discontinuity', async () => {
    state.pieces = true
    state.playing = false
    const { s, reader, decisions } = await setup()
    append(s, [...group(0, 400), ...group(400, 6), ...group(406, 420)], true)
    await reader.scan(s.groups[0]!)
    expect(decisions.map((d) => d.first)).toEqual([0, 120, 240])
    state.cuts.add(790)
    await reader.scan(s.groups[2]!)
    expect(decisions.slice(3).map((d) => [d.first, d.last, d.reason])).toEqual([[406, 789, 'partial shot'], [790, 825, 'moved']])
    expect(state.checked.at(-1)?.slice(0, 2)).toEqual([790, 825])
    await reader.destroy()
    expect(state.live).toBe(0)
  })

  it('does not defer a rejected piece or let it borrow the next piece’s planes', async () => {
    state.pieces = true
    state.playing = false
    state.defer = true
    const { s, reader, decisions } = await setup(0, () => { state.defer = false })
    append(s, group(0, 361), true)
    await reader.scan(s.groups[0]!)
    expect(decisions.map((d) => d.reason)).toEqual(['independent motion', 'moved', 'moved'])
    expect(decisions.every((d) => !d.deferred && !d.take && !d.offer)).toBe(true)
    await reader.destroy()
    expect(state.live).toBe(0)
  })

  it('judges a cut in the last margin at its actual frame and keeps the next shot whole', async () => {
    state.pieces = true
    state.playing = false
    state.cuts.add(383)
    const { s, reader, decisions } = await setup()
    append(s, [...group(0, 360), ...group(360, 72)], true)
    for (const g of s.groups) await reader.scan(g)
    expect(decisions.map((d) => [d.first, d.last])).toEqual([[0, 119], [120, 239], [240, 382], [383, 431]])
    expect(state.luma.map((f) => f.length)).toEqual([144, 168, 167, 49])
    expect(state.live).toBe(0)
    await reader.destroy()
  })

  it('keeps the first output of the next core when a closed margin reaches the newest buffered frame', async () => {
    state.pieces = true
    state.playing = false
    const { s, reader, decisions } = await setup()
    append(s, [...group(0, 384), ...group(384, 48)])
    await reader.scan(s.groups[0]!)
    expect(s.next).toBe(384)
    expect(decisions.map((d) => d.first)).toEqual([0, 120, 240])
    expect(decisions[2]!.shot).toMatchObject(outputsIn(216, 383, Infinity, [2, 5]))
    expect(decisions[2]!.shot?.outputs).not.toBe(outputsIn(216, 383, 384, [2, 5]).outputs)
    await reader.destroy()
    expect(state.live).toBe(0)
  })

  it.for(['late', 'partial', 'kind', 'deadline'])('never emits a conversion for %s evidence', async (fault) => {
    const { s, reader, decisions } = await setup()
    if (fault === 'late') state.now = 1
    if (fault === 'partial') state.partial = true
    if (fault === 'kind') state.native = false
    if (fault === 'deadline') state.end = 'deadline'
    append(s, group(0, 12), true)
    await reader.scan(s.groups[0]!)
    expect(decisions).toHaveLength(1)
    expect(decisions[0]?.shot).toBeUndefined()
    expect(decisions[0]?.reason).not.toBe('moved')
    await reader.destroy()
    expect(state.live).toBe(0)
  })

  it('leaves a shot with a homography on the video', async () => {
    state.tracks = [{ model: 'homography' }]
    const { s, reader, decisions } = await setup()
    append(s, group(0, 12), true)
    await reader.scan(s.groups[0]!)
    expect(decisions).toEqual([{ first: 0, last: 11, reason: 'unsupported transform' }])
    await reader.destroy()
  })

  it.for(['kept', 'paused', 'cut again', 'no room'])('resumes an opening scan without repeating a batch or inventing a cut (%s)', async action => {
    state.playing = false
    state.paused = true
    state.covered = action === 'no room' ? 5 : 67
    state.cuts = new Set([48, 90])
    const starts: number[] = []
    state.read = n => { starts.push(n) }
    const { s, reader, decisions } = await setup()
    append(s, [...group(0, 140), ...group(140, 25)])
    const first = s.groups[0]!
    await reader.scan(first, undefined, first.last, true)
    const taken = action === 'no room' ? 0 : 66
    expect(starts).toEqual(Array.from({ length: taken / 6 }, (_, i) => 6 * i))
    expect(decisions.map(d => d.last)).toEqual(taken ? [47] : [])
    expect(state.live).toBe(taken ? 18 : 0)
    if (action === 'paused') reader.pause()
    if (action === 'cut again') state.cuts.add(66)
    append(s, group(165, 23).map(p => ({ ...p, key: false })))
    await reader.scan(first)
    expect(starts).toEqual(Array.from({ length: 24 }, (_, i) => 6 * i))
    expect(decisions.map(d => d.last)).toEqual(action === 'cut again' ? [47, 65, 89] : [47, 89])
    expect(state.luma.flat()).toEqual(Array.from({ length: 90 }, (_, i) => i))
    expect(state.shifts).toEqual(action === 'paused' ? [] : [0])
    await reader.destroy()
    expect(state.closed).toBe(state.sources)
    expect(state.live).toBe(0)
  })

  it('propagates cancellation even when the picture check wraps a reader failure', async () => {
    state.playing = false
    state.paused = true
    state.covered = 66
    state.cuts.add(48)
    const { s, reader, decisions } = await setup()
    state.gate = () => {
      reader.pause('dispose')
      state.end = 'failed'
    }
    append(s, [...group(0, 140), ...group(140, 25)])
    const first = s.groups[0]!
    try {
      await expect(reader.scan(first, undefined, first.last, true)).rejects.toMatchObject({ name: 'AbortError' })
      expect(state.checked).toHaveLength(1)
      expect(decisions).toEqual([])
    } finally { await reader.destroy() }
    expect(state.live).toBe(0)
  })

  it('keeps the same reader and cut state on successive advances before ordinary readiness', async () => {
    state.playing = false
    state.paused = true
    state.cuts = new Set([48, 90])
    const { s, reader, decisions } = await setup()
    append(s, [...group(0, 140), ...group(140, 1)])
    const first = s.groups[0]!
    for (const more of [0, 24, 18]) {
      append(s, group(140 + s.pending.length, more).map(p => ({ ...p, key: false })))
      state.covered = 45 + s.pending.length
      await reader.scan(first, undefined, first.last, true)
      expect(decisions.map(d => d.last)).toEqual(more ? [47] : [])
    }
    append(s, group(183, 5).map(p => ({ ...p, key: false })))
    await reader.scan(first)
    expect(decisions.map(d => d.last)).toEqual([47, 89])
    expect(state.luma.flat()).toEqual(Array.from({ length: 90 }, (_, i) => i))
    expect(state.shifts).toEqual([0, 0, 0])
    expect(state.sources).toBe(1)
    await reader.destroy()
    expect(state.live).toBe(0)
  })

  it.for(['end', 'enough packets', 'close'])('keeps a flush-only refusal until the ordinary opening scan (%s)', async action => {
    state.playing = false
    state.paused = true
    state.covered = 66
    state.cuts = new Set([18])
    state.refuseFrom = 18
    const { s, reader, decisions } = await setup()
    append(s, [...group(0, 140), ...group(140, 25)])
    const first = s.groups[0]!
    await reader.scan(first, undefined, first.last, true)
    expect(decisions).toEqual([])
    expect(state.live).toBe(18)
    await reader.scan(first, undefined, first.last, true)
    expect(decisions).toEqual([])
    expect(state.sources).toBe(1)
    if (action === 'end') {
      append(s, [], true)
      await reader.scan(first)
      expect(decisions.map(d => d.last)).toEqual([17])
    } else if (action === 'enough packets') {
      append(s, group(165, 23).map(p => ({ ...p, key: false })))
      await expect(reader.scan(first)).rejects.toThrow('Cannot verify the decoded frames at 18..23.')
      expect(decisions).toEqual([])
    }
    await reader.destroy()
    expect(state.closed).toBe(state.sources)
    expect(state.live).toBe(0)
  })

  it('does not turn an unverified final decode into a complete shot', async () => {
    const { s, reader, decisions } = await setup()
    append(s, group(0, 6), true)
    state.open = false
    await reader.scan(s.groups[0]!)
    await reader.destroy()
    expect(decisions).toEqual([])
  })

  it.for([false, true])('judges a complete shot closed by the first verified frame of a refused final batch (refused: %s)', async (refused) => {
    const { s, reader, decisions } = await setup()
    state.cuts = new Set([18])
    append(s, group(0, 24), true)
    // Batches 0-5, 6-11 and 12-17 are read. At the true end, 18-23 is refused after frame 18, a cut, was verified.
    if (refused) state.refuseFrom = 18
    await reader.scan(s.groups[0]!)
    await reader.destroy()
    expect(state.live).toBe(0)
    // The final shot, 18 to 23, is judged only when its frames were read.
    expect(state.checked.map(([a, b]) => [a, b])).toEqual(refused ? [[0, 17]] : [[0, 17], [18, 23]])
    expect(decisions[0]).toMatchObject({ first: 0, last: 17, reason: 'moved' })
    expect(decisions).toHaveLength(refused ? 1 : 2)
  })

  it.for([0, 1])('preserves a cut failure after %i verified pictures in a refused final batch', async (index) => {
    const { s, reader, decisions } = await setup()
    append(s, group(0, 24), true)
    state.refuseFrom = 18
    state.verifiedBeforeRefusal = 2
    state.cuts.add(18)
    state.failAt = 18 + index
    try {
      await expect(reader.scan(s.groups[0]!)).rejects.toThrow('cut failure')
      expect(decisions).toEqual([])
      expect(state.live).toBe(0)
    } finally { await reader.destroy() }
  })

  it('does not judge a shot closed by a later frame of a refused final batch, whose earlier frames were dropped', async () => {
    const { s, reader, decisions } = await setup()
    state.cuts = new Set([19])
    append(s, group(0, 24), true)
    // At the true end, 18-23 is refused after frames 18 and 19 were verified. The cut at 19 closes 0 to 18,
    // but the refusal dropped frame 18, so that shot has no complete frames to judge.
    Object.assign(state, { refuseFrom: 18, verifiedBeforeRefusal: 2 })
    await reader.scan(s.groups[0]!)
    await reader.destroy()
    expect(state.live).toBe(0)
    expect(state.checked).toEqual([])
    expect(decisions).toEqual([])
  })

  it('still ends the run on a refused batch before the true end, without judging the shot its first frame closed', async () => {
    const { s, reader, decisions } = await setup()
    state.cuts = new Set([18])
    append(s, group(0, 24))
    append(s, group(24, 24))
    state.refuseFrom = 18
    await expect(reader.scan(s.groups[0]!)).rejects.toThrow('Cannot verify the decoded frames at 18..23.')
    await reader.destroy()
    expect(state.checked).toEqual([])
    expect(decisions).toEqual([])
    expect(state.live).toBe(0)
  })

  it('requires exact arithmetic and releases everything after a failed cut scan', async () => {
    state.exact = false
    await expect(setup()).rejects.toThrow(/arithmetic/)
    state.exact = true
    const { s, reader, decisions } = await setup()
    state.fail = true
    append(s, group(0, 24), true)
    await expect(reader.scan(s.groups[0]!)).rejects.toThrow(/cut failure/)
    await reader.destroy()
    expect(decisions).toEqual([])
    expect(state.live).toBe(0)
  })

  it.for(['ending', 'early', 'native', 'next', 'again'])('only lends the tail of a nearby final portable shot (%s)', async (action) => {
    let saved: Retained | undefined
    const { s, reader } = await setup(0, (d) => {
      if (!d.first && action !== 'again') saved = d.take?.()
    }, 1, false, action !== 'native')
    state.playing = false
    state.now = action === 'early' ? -10 : 0
    if (action === 'next') state.cuts.add(235)
    append(s, group(0, action === 'next' ? 240 : 235), true)
    await reader.scan(s.groups[0]!)
    if (action === 'again') await reader.again(0, 234, [], (d) => { saved = d.take?.() })
    await reader.destroy()
    expect(!!saved).toBe(action === 'ending' || action === 'again')
    if (!saved) return
    const { feed, base } = feedOf(s, 0, 234)!
    const r = saved.pictures(base)(feed, {})
    const seen: number[] = []
    await r.range(7, 234, async (_n, bytes) => { seen.push(bytes[0]!) })
    expect(seen).toEqual(Array.from({ length: 228 }, (_, i) => i + 7))
    r.close()
    saved.release()
  })

  it.for([true, false])('decodes only the missing prefix of a WebCodecs shot with the scan verification option (%s)', async (simd) => {
    const { s, reader } = await setup(0, undefined, 1, simd)
    const close = vi.fn()
    const prefixes: number[][] = []
    state.reader.mockReturnValue({
      close,
      range: async (first: number, last: number, take: (n: number, bytes: Uint8Array) => Promise<void>) => {
        prefixes.push([first, last])
        for (let n = first; n <= last; n++) await take(n, new Uint8Array(6).fill(n))
        return { verdict: 'frames' }
      },
    })
    state.inspect = async (feed) => {
      const planes = feed.planes!(feed, {})
      const seen: number[] = []
      const take = async (_n: number, bytes: Uint8Array) => { seen.push(bytes[0]!) }
      await planes.range(21, 26, take)
      await planes.range(200, 203, take)
      await planes.range(0, 1, take)
      expect(seen).toEqual([21, 22, 23, 24, 25, 26, 200, 201, 202, 203, 0, 1])
      planes.close()
    }
    append(s, group(0, 204), true)
    await reader.scan(s.groups[0]!)
    expect(prefixes).toEqual([[21, 23], [0, 1]])
    expect(!!state.reader.mock.calls[0]![1].simd).toBe(simd)
    expect(state.reader.mock.calls[0]![1].borrow).toBe(true)
    expect(close).toHaveBeenCalledOnce()
    await reader.destroy()
  })

  it.for([
    { now: 2.01, rate: 1, playing: true, keep: true },
    { now: 2, rate: 1, playing: true, keep: false },
    { now: 1, rate: 2, playing: true, keep: true },
    { now: 4, rate: 1, playing: false, keep: false },
  ])('hands WebCodecs frames to a display preparing now at $now s and $rate x, playing=$playing', async ({ now, rate, playing, keep }) => {
    let retained: Retained | undefined
    const { s, reader } = await setup(0, (d) => { if (d.first === 120) retained = d.take?.() }, rate)
    state.playing = playing
    state.now = now
    state.cuts = new Set([120, 168])
    append(s, [...group(0, 120), ...group(120, 60)], true)
    await reader.scan(s.groups[0]!)
    await reader.scan(s.groups[1]!)
    await reader.destroy()
    expect(!!retained).toBe(keep)
    if (!retained) return
    const { base, feed } = feedOf(s, 120, 167)!
    const pictures = retained.pictures(base)(feed, {})
    const seen: number[] = []
    await pictures.range(15, 47, async (_, bytes) => { seen.push(bytes[0]!) })
    expect(seen).toEqual(Array.from({ length: 33 }, (_, i) => i + 15))
    pictures.close()
    retained.release()
  })

  it.for(['resume', 'trim', 'continue', 'hide'])('offers a paused shot without pinning its source while the scan advances (%s)', async (action) => {
    let claim: (() => Retained | undefined) | undefined
    const { s, reader } = await setup(0, (d) => {
      if (d.first) return
      expect(d.take).toBeUndefined()
      claim = d.offer?.()
    })
    state.playing = false
    state.now = 0.5
    state.cuts = new Set([48, 84])
    append(s, [...group(0, 72), ...group(72, 72)], true)
    await reader.scan(s.groups[0]!)
    expect(claim).toBeTypeOf('function')
    if (action === 'continue') await reader.scan(s.groups[1]!)
    if (action === 'hide') reader.pause()
    if (action === 'trim') reader.trimSpare()
    const held = claim!()
    expect(!!held).toBe(action === 'resume' || action === 'trim')
    expect(claim!()).toBeUndefined()
    if (held) {
      const { base, feed } = feedOf(s, 0, 47)!
      const pictures = held.pictures(base)(feed, {})
      const seen: number[] = []
      await pictures.range(0, 47, async (_, bytes) => { seen.push(bytes[0]!) })
      expect(seen).toEqual(Array.from({ length: 48 }, (_, i) => i))
      pictures.close()
      held.release()
    }
    await reader.destroy()
  })

  it.for([140, 168, 169])('reuses every verified picture of a %i-frame WebCodecs pan while reserving two scan batches', async (length) => {
    let held: Retained | undefined
    const { s, reader } = await setup(0, (d) => { if (!d.first) held = d.take?.() })
    state.cuts.add(length)
    state.reader.mockImplementation(() => { throw new Error('unexpected prefix read') })
    state.inspect = async (feed) => {
      if (held) return
      const planes = feed.planes!(feed, {})
      const seen: number[] = []
      for (let pass = 0; pass < 3; pass++) {
        seen.length = 0
        await planes.range(0, length - 1, async (n, bytes) => {
          expect(feed.holds?.(n, bytes)).toBe(true)
          seen.push(bytes[0]!)
        })
        expect(seen).toEqual(Array.from({ length }, (_, n) => n))
      }
      planes.close()
    }
    append(s, [...group(0, 180), ...group(180, 24)])
    await reader.scan(s.groups[0]!)
    expect(!!held).toBe(length <= 168)
    held?.release()
    await reader.destroy()
  })

  it('leaves a verified probe with its owner on a scan request after disposal', async () => {
    const s = windowOf(track, 0)
    append(s, [...group(0, 8), ...group(8, 8)])
    const probe = vi.fn()
    const reader = await measureOn({} as Gpu, s, {
      probe, active: () => false, yield: () => undefined, decision: vi.fn(),
      head: () => ({ time: 0, playing: false, epoch: 1, mode: 'auto', rate: 1 }),
    })
    reader.pause('dispose')
    await expect(reader.scan(s.groups[0]!)).rejects.toThrow()
    expect(probe).not.toHaveBeenCalled()
    expect(state.sources).toBe(0)
    await reader.destroy()
  })

  it.for(['scan', 'retry'])('closes a reader that finished opening after disposal without using it (%s)', async kind => {
    const { s, reader } = await setup()
    append(s, [...group(0, 8), ...group(8, 8)])
    const read = vi.fn()
    state.read = read
    const pending = kind === 'scan' ? reader.scan(s.groups[0]!) : reader.again(0, 7)
    reader.pause('dispose')
    await expect(pending).rejects.toThrow('Closed')
    expect(state.sources).toBe(1)
    expect(state.closed).toBe(1)
    expect(read).not.toHaveBeenCalled()
    await reader.destroy()
    expect(state.closed).toBe(1)
  })

  it('reuses one WebCodecs scan source across contiguous groups and closes it on pause or destroy', async () => {
    const { s, reader } = await setup()
    append(s, [...group(0, 8), ...group(8, 8), ...group(16, 8)])
    await reader.scan(s.groups[0]!)
    await reader.scan(s.groups[1]!)
    expect(state.sources).toBe(1)
    expect(state.closed).toBe(0)
    reader.pause()
    expect(state.closed).toBe(1)
    expect(state.shifts).toEqual([8])
    append(s, group(24, 8))
    await reader.scan(s.groups[2]!)
    expect(state.sources).toBe(2)
    expect(state.closed).toBe(1)
    append(s, [], true)
    await reader.destroy()
    expect(state.closed).toBe(2)
    expect(state.live).toBe(0)
  })
})
