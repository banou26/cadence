import type { Gpu } from '../../src/device.ts'
import type { ExtScanOptions } from '../../src/source/ext-scan.ts'
import type { VideoTrack } from '../../src/stream/mp4.ts'
import { expect, it, vi } from 'vite-plus/test'
import { askTap, tapStop } from '../../src/stages.ts'
import { measureOn, type Decision } from '../../src/stream/measure.ts'
import { append, windowOf } from '../../src/stream/window.ts'

vi.mock('../../src/stream/engine.ts', () => ({ fastScan: true }))
const mock = vi.hoisted(() => ({ source: vi.fn(), cuts: vi.fn(), analyze: vi.fn(), prepare: vi.fn() }))
vi.mock('../../src/analyse/compile.ts', () => ({ compileScan: async () => {} }))
vi.mock('../../src/analyse/cuts-gpu.ts', () => ({ AHEAD: 6, cutScan: mock.cuts }))
vi.mock('../../src/fast/index.ts', () => ({
  fastPipes: mock.prepare, fastOn: async () => ({ analyze: mock.analyze, destroy() {} }),
}))
vi.mock('../../src/source/ext-scan.ts', () => ({
  canZeroCopy: async () => ({}),
  extScanSource: (_g: Gpu, _feed: unknown, _config: unknown, options: ExtScanOptions) => mock.source(true, options),
}))
vi.mock('../../src/source/index.ts', () => ({
  frameSource: (_g: Gpu, _feed: unknown, options: ExtScanOptions) => mock.source(false, options),
}))

const track: VideoTrack = { id: 1, timescale: 90_000, config: { codec: 'avc1.640028', codedWidth: 1920, codedHeight: 1080 }, defaults: { flags: 0, size: 0, duration: 0 }, lengthSize: 4 }
const rig = async (fault: string, prefix = false) => {
  const stream = windowOf(track, 0)
  append(stream, Array.from({ length: 12 }, (_, i) => ({ time: i / 24, key: i === 0 || (fault === 'boundary' && i === 6), data: Uint8Array.of(i) })), true)
  const group = stream.groups[0]!
  const opened: boolean[] = [], closed: boolean[] = [], frames: number[] = [], decisions: number[] = []
  const bad = new Error(fault)
  mock.prepare.mockReset().mockResolvedValue(undefined)
  mock.analyze.mockClear()
  const stop = () => { throw bad }
  let pos = 0, start = 0, live = 0
  const restart = vi.fn((at: number) => { pos = start = at })
  const finish = (last: number) => ({ frames: [start, last], whole: true })
  mock.cuts.mockImplementation(async () => ({
    restart, idle: async () => {}, destroy() {}, end: finish,
    push: () => {
      const n = pos++
      if (n === 0 && (fault === 'throw' || fault === 'cut' || fault === 'refused cut')) {
        if (fault === 'throw') stop()
        return Promise.reject(bad)
      }
      const finished = n === 3 ? finish(n - 1) : undefined
      if (finished) start = n
      return Promise.resolve({ n, finished })
    },
  }))
  mock.analyze.mockImplementation(async () => {
    if (fault === 'judgment') stop()
    return { why: 'still camera' }
  })
  mock.source.mockImplementation(async (ext: boolean, o: ExtScanOptions) => {
    opened.push(ext)
    if (ext && (fault === 'open' || fault === 'replacement' || (fault === 'boundary' && opened.length === 2))) stop()
    if (!ext && fault === 'replacement') throw new Error('replacement failed')
    if (ext && fault === 'disposed') reader.pause('dispose')
    return {
      close: () => { closed.push(ext) },
      covered: (_a: number, last: number) => last < 6,
      range: async (a: number, b: number) => {
        if (ext) {
          await o.gate?.()
          if (fault === 'paused') { reader.pause(); stop() }
          if (fault === 'invalid') o.onCut(a + 1, () => {}, { native: true, format: 'I420', matrix: 'bt709' })
          if (fault === 'empty') return { verdict: 'refused', luma: [], failed: [b], flushed: [] }
          if (fault === 'startup' || (fault === 'later' && a === 6)) stop()
        }
        const luma = []
        for (let n = a; n <= b; n++) {
          frames.push(n)
          o.onCut(n, () => {}, { native: true, format: 'I420', matrix: 'bt709' })
          if (ext && n === a && fault === 'partial') stop()
          if (ext && n === a && ['refused', 'refused cut', 'flush'].includes(fault)) {
            return { verdict: 'refused', luma: [], failed: [b], flushed: fault === 'flush' ? [b] : [] }
          }
          live++
          luma.push({ size: 32, destroy: () => live-- })
        }
        return { verdict: 'frames', luma }
      },
    }
  })
  const releaseProbe = vi.fn()
  const reader = await measureOn({} as Gpu, stream, {
    releaseProbe,
    active: () => true,
    head: () => {
      if (fault === 'clock') stop()
      return { epoch: 1, time: 0, playing: false, paused: true, mode: 'auto', rate: 1 }
    },
    yield: () => {
      if (fault === 'yield') stop()
      if (fault === 'wait') return Promise.reject(bad)
      if (fault === 'startup') return Promise.resolve()
    },
    decision: (d: Decision) => {
      decisions.push(d.last)
      if (fault === 'report') stop()
    },
  })
  const scan = async () => {
    try {
      if (prefix) await reader.scan(group, undefined, group.last, true)
      await reader.scan(group)
      if (fault === 'boundary') {
        reader.pause()
        await reader.scan(stream.groups[1]!)
      }
    } finally { await reader.destroy() }
  }
  return { scan, opened, closed, frames, decisions, restart, releaseProbe, bad, live: () => live }
}

it.for(['open', 'startup'] as const)('recovers a clean %s failure without discarding the verified prefix', async fault => {
  const r = await rig(fault, true)
  await r.scan()
  expect(r.decisions).toEqual([2, 11])
  expect(r.frames).toEqual(Array.from({ length: 12 }, (_, i) => i))
  expect(r.restart).toHaveBeenCalledOnce()
  expect(r.opened).toEqual([false, true, false])
  expect(r.releaseProbe).not.toHaveBeenCalled()
  expect(r.closed).toEqual(fault === 'open' ? [false, false] : [false, true, false])
  expect(r.live()).toBe(0)
})

it.for(['throw', 'cut', 'refused cut', 'partial', 'later', 'judgment', 'report', 'yield', 'wait', 'clock', 'paused'] as const)('never replays after %s failure', async fault => {
  const r = await rig(fault)
  await expect(r.scan()).rejects.toBe(r.bad)
  expect(r.opened).toEqual([true])
  expect(r.closed).toEqual([true])
  expect(r.decisions).toEqual(['later', 'report'].includes(fault) ? [2] : [])
  expect(r.live()).toBe(0)
})

it('retains a shot across groups when the next external reader cannot open', async () => {
  const r = await rig('boundary')
  await r.scan()
  expect(r.decisions).toEqual([2, 11])
  expect(r.opened).toEqual([true, true, false])
  expect(r.closed).toEqual([true, false])
  expect(r.restart).toHaveBeenCalledOnce()
  expect(r.live()).toBe(0)
})

it('does not retry the replacement reader itself', async () => {
  const r = await rig('replacement')
  await expect(r.scan()).rejects.toThrow('replacement failed')
  expect(r.opened).toEqual([true, false])
  expect(r.frames).toEqual([])
})

it('propagates a rejected first timestamp even if no cut was submitted', async () => {
  const r = await rig('invalid')
  await expect(r.scan()).rejects.toThrow('consecutive native frames')
  expect(r.opened).toEqual([true])
  expect(r.closed).toEqual([true])
})

it.for(['refused', 'empty', 'flush'] as const)('honours the first range verdict (%s)', async fault => {
  const r = await rig(fault)
  if (fault !== 'flush') await expect(r.scan()).rejects.toThrow('Cannot verify')
  else await r.scan()
  expect(r.opened).toEqual([true])
  expect(r.closed).toEqual([true])
  expect(r.decisions).toEqual([])
})

it('closes a reader that opened after disposal without retrying', async () => {
  const r = await rig('disposed')
  await expect(r.scan()).rejects.toMatchObject({ name: 'AbortError' })
  expect(r.opened).toEqual([true])
  expect(r.closed).toEqual([true])
  expect(r.frames).toEqual([])
})

it('keeps using the fast reader after successful startup', async () => {
  const r = await rig('none')
  await r.scan()
  expect(r.opened).toEqual([true])
  expect(r.closed).toEqual([true])
  expect(r.decisions).toEqual([2, 11])
  expect(r.releaseProbe).toHaveBeenCalledOnce()
  expect(r.live()).toBe(0)
})

it('starts compiling motion once before the first decision and can recover from a failed warm-up', async () => {
  const r = await rig('none')
  mock.prepare.mockRejectedValueOnce(r.bad)
  await r.scan()
  expect(mock.prepare).toHaveBeenCalledOnce()
  expect(mock.prepare.mock.invocationCallOrder[0]).toBeLessThan(mock.analyze.mock.invocationCallOrder[0]!)
  expect(r.decisions).toEqual([2, 11])
})

it('uses verified planes when analysis is on a separate adapter', async () => {
  askTap({ type: 'diagnostic-stages', on: false, power: 'low-power', displayPower: 'default' }, () => {})
  try {
    const r = await rig('plain')
    await r.scan()
    expect(r.opened).toEqual([false])
    expect(r.frames).toEqual(Array.from({ length: 12 }, (_, i) => i))
    expect(r.closed).toEqual([false])
    expect(r.live()).toBe(0)
  } finally { tapStop() }
})
