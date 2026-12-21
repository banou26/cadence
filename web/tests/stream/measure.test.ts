import type { Gpu } from '../../src/device.ts'
import type { Pace } from '../../src/pace.ts'
import type { Feed } from '../../src/source/decode.ts'
import type { GateAsk, SectionBuffers } from '../../src/analyse/shadow.ts'
import type { Decision, Deferred } from '../../src/stream/measure.ts'
import type { Retained } from '../../src/stream/planes.ts'
import type { CadenceMode } from '../../src/stream/messages.ts'
import type { VideoTrack } from '../../src/stream/mp4.ts'

import { beforeEach, describe, expect, it, vi } from 'vite-plus/test'
import { measureOn, recheck } from '../../src/stream/measure.ts'
import { outputsIn } from '../../src/record/index.ts'
import { instantsOf } from '../../src/record/timeline.ts'
import { hostReport } from '../../src/link/host-word.ts'
import { append, feedOf, windowOf } from '../../src/stream/window.ts'

const state = vi.hoisted(() => ({
  inspect: undefined as ((feed: Feed) => Promise<void>) | undefined,
  buffers: vi.fn<(spare?: SectionBuffers) => void>(),
  reader: vi.fn(),
  exact: true, native: true, open: true, live: 0, fail: false, cuts: new Set<number>(),
  checked: [] as number[][], partial: false, end: 'judged', now: -1,
  stop: undefined as 'under' | 'unreadable' | undefined,
  epoch: 0, playing: true, sources: 0, closed: 0, shifts: [] as number[],
  gate: undefined as ((first: number, ask: GateAsk) => void) | undefined,
  mode: 'auto' as CadenceMode, limits: [] as (number | undefined)[], extra: false,
  readers: [] as boolean[], timing: [] as unknown[],
  instants: [] as number[][],
  batchSizes: [] as number[][],
  later: vi.fn(), dispose: vi.fn(), defer: false, refuseFrom: -1, verifiedBeforeRefusal: 1,
  host: undefined as unknown, exactArgs: [] as unknown[][],
  pieces: false, peak: 0, heldDuringGate: [] as number[], luma: [] as number[][],
}))
vi.mock('../../src/source/decode.ts', async (load) => ({
  ...await load<typeof import('../../src/source/decode.ts')>(), frameReader: state.reader,
}))
vi.mock('../../src/link/exact.ts', () => ({ exactOf: async (...args: unknown[]) => { state.exactArgs.push(args); return { exact: state.exact, host: state.host } } }))
vi.mock('../../src/analyse/cuts-gpu.ts', () => ({
  AHEAD: 6,
  cutScan: async () => {
    let start = 0, at = 0, whole = false
    const end = (last: number) => ({ frames: [start, last], whole })
    return {
      restart: (n: number, full: boolean) => { start = at = n; whole = full },
      push: async () => {
        const n = at++
        if (state.fail) throw new Error('cut failure')
        if (!state.cuts.has(n)) return { n }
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
  frameSource: async (_g: unknown, _f: unknown, o: {
    ordered?: boolean,
    onCard: (n: number, b: unknown, kind: unknown) => void, into?: (n: number, b: Uint8Array) => void,
  }) => {
    expect(o.ordered).toBe(true)
    state.sources++
    return {
      slide: (_feed: Feed, shift: number) => { state.shifts.push(shift) },
      range: async (a: number, b: number) => {
        if (!state.open) return { verdict: 'refused', luma: [], flushed: [b] }
        // As src/source/index.ts does: a verified frame reaches `into` and `onCard` as it is decoded. A frame
        // that only a flush gives then refuses the range, and every luma copy is dropped.
        if (a === state.refuseFrom) {
          for (let n = a; n < a + state.verifiedBeforeRefusal; n++) {
            o.into?.(n, new Uint8Array(6).fill(n))
            o.onCard(n, {}, { native: true })
          }
          return { verdict: 'refused', luma: [], flushed: [b] }
        }
        const luma = []
        for (let n = a; n <= b; n++) {
          o.into?.(n, new Uint8Array(6).fill(n))
          o.onCard(n, {}, { native: true })
          state.live++
          state.peak = Math.max(state.peak, state.live)
          let alive = true
          luma.push({ frame: n, destroy: () => { expect(alive).toBe(true); alive = false; state.live-- } })
        }
        return { verdict: 'frames', luma }
      },
      close: () => { state.closed++ },
    }
  },
}))
vi.mock('../../src/scout/index.ts', () => ({ scout: async (_g: Gpu, pace: Pace) => ({
  run: async (_frames: unknown, _bound: unknown, o: { deferStill: boolean }) => {
    expect(o.deferStill).toBe(true)
    state.luma.push((_frames as { frame: number }[]).map((x) => x.frame))
    const stages = ['refine', 'zoom Q', 'zoom H', 'picks']
    for (const name of stages) {
      if (!state.batchSizes.length) pace.took(name, 16, 48, true, true)
      for (let i = 0; i < 16; i++) pace.took(name, 16, 0.3, true, true)
    }
    state.batchSizes.push(stages.map((name) => pace.size(name, 120)))
    return { verdict: 'goes on', pairs: [], noise: {}, stride: 1 }
  },
}) }))
vi.mock('../../src/analyse/shadow.ts', () => ({
  timingFor: () => ({}),
  shadowOn: async (_g: unknown, feed: Feed, _gate: unknown, options: { timing: unknown, independentLimit: () => number | undefined, spare?: SectionBuffers }) => ({
    judge: async (a: number, b: number, offset: number, _s: unknown, _active: unknown, kept: string, ask: GateAsk) => {
      state.buffers(options.spare)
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
      if (!state.pieces) expect(state.live).toBeLessThanOrEqual(6)
      const extra = state.extra ? { order: { share: 0.0218 }, autoRefusal: '2.18% of the frame holds still' } : {}
      state.gate?.(a, ask)
      if (state.stop) return { stage: state.stop, reason: state.stop }
      if (state.defer) return {
        stage: 'layers', reason: 'independent motion', order: { share: 0.0291 },
        deferred: { tracks: [], lead: 0, tau: 0.02, kind: { native: true, format: 'I420', matrix: 'bt709' } },
      }
      const outputs = Array.from({ length: span.outputs - Number(state.partial) }, () => [0])
      const entry = { ...span, verdict: 'moved', moved: { tracks: [], tau: 0.03, lead: 0, readings: { outputs } } }
      return { ...extra, stage: 'moved', gate: { entry, end: state.end, verdict: 'moved', outputs: span.outputs, kind: { native: state.native, format: 'I420', matrix: 'bt709' } } }
    },
    gated: (...args: unknown[]) => state.later(feed, ...args),
    destroy: state.dispose,
  }),
}))

const track: VideoTrack = { id: 1, timescale: 90_000, config: { codec: 'avc1.640028', codedWidth: 2, codedHeight: 2 }, defaults: { flags: 0, size: 0, duration: 0 }, lengthSize: 4 }
const group = (start: number, length: number) =>
  Array.from({ length }, (_, i) => ({ time: (start + i) / 24, key: i === 0, data: Uint8Array.of(i) }))

const setup = async (from = 0, receive?: (d: Decision) => void, rate = 1) => {
  const s = windowOf(track, from)
  const decisions: Decision[] = []
  const reader = await measureOn({} as Gpu, s, {
    active: () => true, yield: () => undefined, decision: (d) => { decisions.push(d); receive?.(d) },
    head: () => ({ rate, epoch: state.epoch, time: state.now, playing: state.playing, mode: state.mode, pieces: state.pieces }),
  })
  return { s, reader, decisions }
}

beforeEach(() => {
  state.pieces = false
  state.peak = 0
  state.heldDuringGate = []
  state.luma = []
  state.gate = undefined
  state.stop = undefined
  state.inspect = undefined
  state.buffers.mockReset()
  state.epoch = 0
  state.playing = true
  state.shifts = []
  state.sources = 0
  state.closed = 0
  state.readers = []
  state.timing = []
  state.limits = []
  state.mode = 'auto'
  state.extra = false
  state.defer = false
  state.later.mockReset()
  state.dispose.mockClear()
  state.instants = []
  state.batchSizes = []
  Object.assign(state, { host: undefined, exactArgs: [], exact: true, native: true, partial: false, now: -1, open: true, end: 'judged', fail: false, live: 0, checked: [], cuts: new Set(), refuseFrom: -1, verifiedBeforeRefusal: 1 })
})

describe('a fresh analysis of the player’s stream', () => {
  it('gives the card\'s check the host word, and only reports a host word that differs: the analysis as before', async () => {
    // (pin1-1, the repair) REPORT mode: exactOf's `host` refuses nothing
    const run = async () => {
      const { s, reader, decisions } = await setup()
      state.cuts.add(12)
      append(s, group(0, 24), true)
      await reader.scan(s.groups[0]!)
      await reader.destroy()
      return decisions.map((d) => [d.shot?.first, d.reason])
    }
    const plain = await run()
    expect(state.exactArgs).toHaveLength(1)
    expect(state.exactArgs[0]![4]).toBe(hostReport)
    state.host = { ran: true, cases: 211, differ: 3, first: ['solve.x[0]: 0, stored solve.x[0] 1'], ms: 1 }
    expect(await run()).toEqual(plain)
    expect(plain.length).toBeGreaterThan(0)
  })

  it('finishes a deferred check from the compressed group on the same output grid without the scan reader', async () => {
    const { s, reader, decisions } = await setup()
    state.defer = true
    state.cuts.add(25)
    append(s, [...group(0, 24), ...group(24, 24)], true)
    await reader.scan(s.groups[0]!)
    await reader.scan(s.groups[1]!)
    await reader.destroy()
    const job = decisions[1]!.deferred!
    expect(job).toMatchObject({ share: 0.0291, reason: 'independent motion', span: { frames: [25, 47] } })
    expect(state.live).toBe(0)
    const before = state.dispose.mock.calls.length
    const { span } = job
    const moved = { ...job.linked, readings: { outputs: Array.from({ length: span.outputs }, () => [0]) } }
    const gate = { end: 'judged', outputs: span.outputs, verdict: 'moved', kind: job.linked.kind,
      entry: { ...span, moved, verdict: 'moved' } }
    state.later.mockResolvedValueOnce(gate)
    const result = await recheck({} as Gpu, s, job, () => true, () => undefined)
    expect(result).toMatchObject({ ...span, independentShare: 0.0291, autoRefusal: job.reason })
    const [feed, first, last, base, linked, ask] = state.later.mock.calls[0]!
    expect(feed.planes).toBeUndefined()
    expect(feed.holds).toBeUndefined()
    expect([first, last, base]).toEqual([25, 47, -24])
    expect(linked).toBe(job.linked)
    expect(ask.instants).toEqual(state.instants[1])
    expect(state.dispose).toHaveBeenCalledTimes(before + 1)
    expect(state.checked).toHaveLength(2)
    for (const invalid of [{ end: 'unreadable' }, { outputs: span.outputs - 1 }, { kind: { ...gate.kind, depth: 10 } }]) {
      state.later.mockResolvedValueOnce({ ...gate, ...invalid })
      expect(await recheck({} as Gpu, s, job, () => true, () => undefined)).toBeUndefined()
    }
    expect(state.dispose).toHaveBeenCalledTimes(before + 4)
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

  it.for(['same run', 'interrupted', 'seek', 'paused', 'shorter', 'expired', 'final'])(
    'uses the cost of a late pan only for nearby work on the same clock (%s)', async (kind) => {
      const { s, reader, decisions } = await setup()
      state.now = kind === 'expired' ? 0.9 : 0.1
      const count = kind === 'shorter' ? 24 : 72
      state.cuts = new Set([24, 96, 96 + count])
      state.gate = (a, ask) => {
        if (a !== 24) return
        expect(ask.inTime({ count: 72, moving: 1, proofs: 0 })).toBe(true)
        if (kind === 'interrupted') state.epoch++
        state.now = 2.35
      }
      append(s, [...group(0, 96), ...group(96, count), ...(kind === 'final' ? [] : group(96 + count, 72))], true)
      await reader.scan(s.groups[0]!)
      await reader.scan(s.groups[1]!)
      expect(decisions[1]?.shot?.frames).toEqual([24, 95])
      if (kind === 'seek') state.epoch++
      if (kind === 'paused') state.playing = false
      if (kind === 'expired') state.now = 3.96
      if (s.groups[2]) await reader.scan(s.groups[2])
      if (kind === 'same run') {
        expect(decisions[2]?.reason).toBe('not enough time')
        expect(state.checked.map(([a]) => a)).toEqual([24, 168])
      } else {
        expect(decisions[2]?.shot?.frames).toEqual([96, 96 + count - 1])
      }
      await reader.destroy()
      expect(state.live).toBe(0)
    })

  it('a late approval can pass over only one nearby shot, even when the next one also looks too expensive', async () => {
    const { s, reader, decisions } = await setup()
    state.now = 0.25
    state.cuts = new Set([120, 192, 216, 264])
    state.gate = (a, ask) => {
      if (a !== 120) return
      expect(ask.inTime({ count: 72, moving: 1, proofs: 0 })).toBe(true)
      state.now = 6.3
    }
    append(s, group(0, 288), true)
    await reader.scan(s.groups[0]!)
    expect(decisions.map((d) => d.reason)).toEqual(['already playing', 'moved', 'not enough time', 'moved', 'moved'])
    expect(state.checked.map(([a]) => a)).toEqual([120, 216, 264])
    await reader.destroy()
    expect(state.live).toBe(0)
  })

  it.for(['faster', 'slow', 'unreadable', 'unchanged clock'] as const)(
    'reconsiders an overrun after another motion check (%s)', async (kind) => {
      const { s, reader, decisions } = await setup()
      state.now = 0.25
      state.cuts = new Set([120, 240, 264, 336])
      state.gate = (a, ask) => {
        state.stop = undefined
        state.end = 'judged'
        if (a === 120) {
          expect(ask.inTime({ count: 120, moving: 1, proofs: 0 })).toBe(true)
          state.now = 7.01
          state.end = 'left'
          expect(ask.due()).toBe(false)
        } else if (a === 240) {
          state.now += kind === 'slow' ? 1.1 : kind === 'unchanged clock' ? 0 : 0.5
          state.stop = kind === 'unreadable' ? 'unreadable' : 'under'
        }
      }
      append(s, group(0, 372), true)
      await reader.scan(s.groups[0]!)
      expect(decisions[1]?.reason).toBe('already playing')
      expect(decisions[2]?.reason).toBe(kind === 'unreadable' ? 'unreadable' : 'under')
      expect(decisions[3]?.reason).toBe(kind === 'faster' ? 'moved' : 'not enough time')
      expect(decisions[4]?.reason).toBe('moved')
      await reader.destroy()
      expect(state.live).toBe(0)
    })

  it.for(['expired check', 'expired search', 'interrupted', 'final'] as const)(
    'can recover after the running check misses its deadline (%s)', async (kind) => {
      const { s, reader, decisions } = await setup()
      state.now = 1.2
      state.cuts = new Set(kind === 'final' ? [132, 240] : [132, 240, 300, 390])
      state.gate = (a, ask) => {
        if (a !== 132) { state.end = 'judged'; return }
        if (kind !== 'expired search') expect(ask.inTime({ count: 108, moving: 1, proofs: 0 })).toBe(true)
        if (kind === 'interrupted') state.epoch++
        state.now = 7.51
        state.end = 'left'
        expect(ask.due()).toBe(false)
      }
      append(s, group(0, kind === 'final' ? 300 : 420), true)
      await reader.scan(s.groups[0]!)
      expect(decisions[1]?.reason).toBe('already playing')
      expect(decisions[1]?.shot).toBeUndefined()
      expect(decisions[2]?.reason).toBe(kind === 'expired check' ? 'not enough time' : 'moved')
      if (kind !== 'final') expect(decisions[3]?.shot?.frames).toEqual([300, 389])
      await reader.destroy()
      expect(state.live).toBe(0)
    })

  it('measures identical instants when the remuxer seeks to a preceding odd frame', async () => {
    const { s, reader, decisions } = await setup(3)
    state.cuts.add(7)
    s.zero = 0.059
    append(s, group(65, 80).map((x) => ({ ...x, time: x.time + s.zero! })), true)
    await reader.scan(s.groups[0]!)
    const shot = decisions[1]!.shot!
    expect(shot.frames).toEqual([7, 79])
    expect(shot.first).toBe(179)
    expect(state.instants).toEqual([instantsOf(72, 179, shot.outputs, [2, 5])])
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

  it.for(['normal', 'fast', 'paused', 'changed during', 'changed after'] as const)(
    'uses a long section’s measured wall time only on its uninterrupted clock (%s)', async (kind) => {
      state.pieces = true
      let time = 0
      const wall = vi.spyOn(performance, 'now').mockImplementation(() => time)
      const { s, reader, decisions } = await setup(0, (d) => {
        if (d.first === 0 && kind === 'changed after') state.epoch++
      }, kind === 'normal' ? 1 : 2)
      state.gate = (a) => {
        if (a !== 0) return
        time += 4000
        if (kind === 'changed during') state.epoch++
        if (kind === 'paused') state.playing = false
      }
      try {
        append(s, [...group(0, 360), ...group(360, 6), ...group(366, 48)])
        for (const group of s.groups) await reader.scan(group)
        // The second core is six media seconds ahead, three seconds at double speed.
        expect(decisions.map((d) => d.reason)).toEqual(['moved', kind === 'fast' ? 'not enough time' : 'moved'])
        expect(state.luma).toHaveLength(kind === 'fast' ? 1 : 2)
      } finally {
        wall.mockRestore()
        await reader.destroy()
      }
    })

  it.for([361, 383, 384, 385, 504, 2009])('uses the true end exactly once at %i frames', async (n) => {
    state.playing = false
    state.pieces = true
    const { s, reader, decisions } = await setup()
    const packets = Array.from({ length: Math.ceil(n / 120) }, (_, i) => group(i * 120, Math.min(120, n - i * 120))).flat()
    append(s, packets, true)
    for (const g of s.groups) await reader.scan(g)
    expect(decisions.at(-1)?.last).toBe(n - 1)
    expect(decisions.at(-1)?.piece?.end).toBe(true)
    for (const [i, d] of decisions.entries()) {
      const [a, b] = d.piece!.frames
      const span = outputsIn(a, b, i === decisions.length - 1 ? n : Infinity, [2, 5])
      expect(state.instants[i]).toEqual(instantsOf(a, span.first, span.outputs, [2, 5]))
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

  it('decodes only the missing prefix of a WebCodecs shot across repeated analysis reads', async () => {
    const { s, reader } = await setup()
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
      await planes.range(140, 143, take)
      await planes.range(0, 1, take)
      expect(seen).toEqual([21, 22, 23, 24, 25, 26, 140, 141, 142, 143, 0, 1])
      planes.close()
    }
    append(s, group(0, 144), true)
    await reader.scan(s.groups[0]!)
    expect(prefixes).toEqual([[21, 23], [0, 1]])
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

  it('leaves room for the scanner when an imminent WebCodecs pan fills its window', async () => {
    const take = vi.fn()
    const { s, reader } = await setup(0, (d) => { if (!d.first) take(d.take?.()) })
    state.cuts.add(109)
    append(s, group(0, 120), true)
    await reader.scan(s.groups[0]!)
    expect(take).toHaveBeenCalledWith(undefined)
    await reader.destroy()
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
