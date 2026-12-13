import type { Gpu } from '../../src/device.ts'
import type { Pace } from '../../src/pace.ts'
import type { Feed } from '../../src/source/decode.ts'
import type { GateAsk } from '../../src/analyse/shadow.ts'
import type { Decision } from '../../src/stream/measure.ts'
import type { VideoTrack } from '../../src/stream/mp4.ts'

import { beforeEach, describe, expect, it, vi } from 'vite-plus/test'
import { measureOn } from '../../src/stream/measure.ts'
import { instantsOf } from '../../src/record/timeline.ts'
import { append, windowOf } from '../../src/stream/window.ts'

const state = vi.hoisted(() => ({
  exact: true, native: true, open: true, live: 0, fail: false, cuts: new Set<number>(),
  checked: [] as number[][], partial: false, end: 'judged', due: true, now: -1,
  readers: [] as boolean[], timing: [] as unknown[],
  instants: [] as number[][],
  batchSizes: [] as number[][],
}))
vi.mock('../../src/source/decode.ts', () => ({ I420_BYTES: 8, LEAD: 48 }))
vi.mock('../../src/link/exact.ts', () => ({ exactOf: async () => ({ exact: state.exact }) }))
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
    onCard: (n: number, b: unknown, kind: unknown) => void, into?: (n: number, b: Uint8Array) => void,
  }) => ({
    range: async (a: number, b: number) => {
      if (!state.open) return { verdict: 'refused', luma: [], flushed: [b] }
      const luma = []
      for (let n = a; n <= b; n++) {
        o.into?.(n, new Uint8Array(8).fill(n))
        o.onCard(n, {}, { native: true })
        state.live++
        luma.push({ destroy: () => state.live-- })
      }
      return { verdict: 'frames', luma }
    },
    close: () => {},
  }),
}))
vi.mock('../../src/scout/index.ts', () => ({ scout: async (_g: Gpu, pace: Pace) => ({
  run: async (_frames: unknown, _bound: unknown, o: { deferStill: boolean }) => {
    expect(o.deferStill).toBe(true)
    for (const name of ['refine', 'picks']) {
      if (!state.batchSizes.length) pace.took(name, 16, 48, true, true)
      for (let i = 0; i < 16; i++) pace.took(name, 16, 0.3, true, true)
    }
    state.batchSizes.push(['refine', 'picks'].map((name) => pace.size(name, 120)))
    return { verdict: 'goes on', pairs: [], noise: {}, stride: 1 }
  },
}) }))
vi.mock('../../src/analyse/shadow.ts', () => ({
  timingFor: () => ({}),
  shadowOn: async (_g: unknown, feed: Feed, _gate: unknown, options: { timing: unknown }) => ({
    judge: async (a: number, b: number, offset: number, _s: unknown, _active: unknown, kept: string, ask: GateAsk) => {
      state.readers.push(!!feed.planes)
      state.timing.push(options.timing)
      state.instants.push([...ask.instants])
      const { span } = ask
      expect(ask.submitMs).toBe(12)
      state.checked.push([a, b, offset])
      expect(kept).toBe('float32')
      expect(state.live).toBeLessThanOrEqual(6)
      const outputs = Array.from({ length: span.outputs - Number(state.partial) }, () => [0])
      const entry = { ...span, verdict: 'moved', moved: { tracks: [], tau: 0.03, lead: 0, readings: { outputs } } }
      return { stage: 'moved', gate: { entry, end: state.end, verdict: 'moved', outputs: span.outputs, kind: { native: state.native, format: 'I420', matrix: 'bt709' } } }
    },
    destroy: () => {},
  }),
}))

const track: VideoTrack = { id: 1, timescale: 90_000, config: { codec: 'avc1.640028' }, defaults: { flags: 0, size: 0, duration: 0 }, lengthSize: 4 }
const group = (start: number, length: number) =>
  Array.from({ length }, (_, i) => ({ time: (start + i) / 24, key: i === 0, data: Uint8Array.of(i) }))

const setup = async (from = 0) => {
  const s = windowOf(track, from)
  const decisions: Decision[] = []
  const reader = await measureOn({} as Gpu, s, {
    active: () => true, due: (t) => state.due && state.now < t, yield: () => undefined, decision: (d) => decisions.push(d),
  })
  return { s, reader, decisions }
}

beforeEach(() => {
  state.readers = []
  state.timing = []
  state.instants = []
  state.batchSizes = []
  Object.assign(state, { exact: true, native: true, partial: false, due: true, now: -1, open: true, end: 'judged', fail: false, live: 0, checked: [], cuts: new Set() })
})

describe('a fresh analysis of the player’s stream', () => {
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
    expect(state.batchSizes).toEqual([[4, 4], [8, 4]])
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

  it.for(['late', 'partial', 'kind', 'deadline'])('never emits a conversion for %s evidence', async (fault) => {
    const { s, reader, decisions } = await setup()
    if (fault === 'late') state.due = false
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
})
