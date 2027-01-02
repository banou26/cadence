import type { GateAsk } from '../../src/analyse/shadow.ts'
import type { Gpu } from '../../src/device.ts'
import type { ExtScanOptions } from '../../src/source/ext-scan.ts'
import type { VideoTrack } from '../../src/stream/mp4.ts'
import { setImmediate as nextTurn } from 'node:timers/promises'
import { expect, it, vi } from 'vite-plus/test'
import { instantsOf } from '../../src/record/timeline.ts'
import { askTap, tapStop } from '../../src/stages.ts'
import { measureOn, type Decision } from '../../src/stream/measure.ts'
import { selectShot } from '../../src/stream/selection.ts'
import { append, windowOf } from '../../src/stream/window.ts'

vi.mock('../../src/stream/engine.ts', () => ({ fastScan: true }))
const mock = vi.hoisted(() => ({ support: vi.fn(async () => ({})), compile: vi.fn(async (..._args: unknown[]) => {}), source: vi.fn(), cuts: vi.fn(), analyze: vi.fn(), prepare: vi.fn(), tracker: vi.fn() }))
vi.mock('../../src/analyse/compile.ts', () => ({ compileScan: async () => {}, compileTextureScan: mock.compile }))
vi.mock('../../src/analyse/cuts-gpu.ts', () => ({ AHEAD: 6, cutScan: mock.cuts }))
vi.mock('../../src/fast/index.ts', () => ({
  fastPipes: mock.prepare, fastOn: mock.tracker,
}))
vi.mock('../../src/source/ext-scan.ts', () => ({
  canZeroCopy: mock.support,
  extScanSource: (_g: Gpu, _feed: unknown, _config: unknown, options: ExtScanOptions) => mock.source(true, options),
}))
vi.mock('../../src/source/index.ts', () => ({
  frameSource: (_g: Gpu, _feed: unknown, options: ExtScanOptions) => mock.source(false, options),
}))

const track: VideoTrack = { id: 1, timescale: 90_000, config: { codec: 'avc1.640028', codedWidth: 1920, codedHeight: 1080 }, defaults: { flags: 0, size: 0, duration: 0 }, lengthSize: 4 }
type Scenario = { prefix?: boolean, enableAt?: number, signal?: AbortSignal, cuts?: number[] }
const rig = async (fault: string, { prefix = false, enableAt, signal, cuts = [3] }: Scenario = {}) => {
  const stream = windowOf(track, 0)
  append(stream, Array.from({ length: enableAt === undefined ? 12 : 402 }, (_, i) => ({ time: i / 24, key: i === 0 || (fault === 'boundary' && i === 6), data: Uint8Array.of(i) })), true)
  const group = stream.groups[0]!
  const opened: boolean[] = [], closed: boolean[] = [], frames: number[] = [], decisions: number[] = []
  const reports: Decision[] = []
  const bad = new Error(fault)
  mock.prepare.mockReset().mockResolvedValue(undefined)
  mock.tracker.mockReset().mockResolvedValue({ analyze: mock.analyze, destroy() {} })
  mock.analyze.mockClear()
  const stop = () => { throw bad }
  let pos = 0, start = 0, live = 0, peak = 0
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
      const finished = cuts.includes(n) ? finish(n - 1) : undefined
      if (finished) start = n
      const pair = fault === 'hints' ? {
        lead: n <= 2 ? [0, 0] : n === 3 ? [-2, 5] : [-7, 9],
        back: n === 6 ? 2 : 1,
        tells: n === 1 ? 0.49 : n === 7 ? 0.09 : 0.7,
        led: n === 8 ? 0.24 : n === 10 ? 0.31 : 0.95,
        unexplained: n === 10 ? 0.64 : 0.04,
        // Of 52 textured blocks, 40 are explained. Subtracting
        // the unexplained share from one rounds the tie down.
        ...(n === 9 || n === 11 ? { tells: Math.fround(52 / 480), led: (n === 9 ? 20 : 21) / 52, unexplained: 12 / 52 } : {}),
      } : undefined
      return Promise.resolve({ n, finished, cut: n === 0 || !!finished, pair })
    },
  }))
  const hints: [number, [number, number]][][] = []
  mock.analyze.mockImplementation(async (luma: GPUBuffer[], ...args: unknown[]) => {
    if (fault === 'judgment') stop()
    if (fault === 'hints' && args[5] instanceof Map) hints.push([...args[5]])
    return { why: luma.length < 5 ? 'short' : 'still camera' }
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
          peak = Math.max(peak, ++live)
          luma.push({ size: 32, destroy: () => live-- })
        }
        return { verdict: 'frames', luma }
      },
    }
  })
  const releaseProbe = vi.fn()
  const display = Promise.withResolvers<void>()
  let waiting = false
  const reader = await measureOn({} as Gpu, stream, {
    signal, releaseProbe,
    active: () => true,
    head: () => {
      if (fault === 'clock') stop()
      return { epoch: 1, time: 0, playing: false, paused: true, mode: 'auto', rate: 1, pieces: enableAt !== undefined && pos >= enableAt }
    },
    yield: () => {
      if (waiting) return display.promise
      if (fault === 'yield') stop()
      if (fault === 'wait') return Promise.reject(bad)
      if (fault === 'startup') return Promise.resolve()
    },
    decision: (d: Decision) => {
      reports.push(d)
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
  const block = () => {
    waiting = true
    return mock.tracker.mock.calls[0]?.[1]?.()
  }
  return { scan, opened, closed, frames, decisions, restart, releaseProbe, bad, reports, hints, peak: () => peak, live: () => live,
    block, dispose: () => reader.pause('dispose'), display }
}

it('releases short opening shots without allocating the motion tracker', async () => {
  const r = await rig('none', { cuts: [1, 3, 6, 10] })
  await r.scan()
  expect(r.reports.map(d => [d.first, d.last, d.reason])).toEqual([
    [0, 0, 'one frame'], [1, 2, 'short'], [3, 5, 'short'], [6, 9, 'short'], [10, 11, 'short'],
  ])
  expect(r.reports.every(d => d.independentShare === undefined && !d.checked && !d.late)).toBe(true)
  expect(mock.prepare).toHaveBeenCalledOnce()
  expect(mock.tracker).not.toHaveBeenCalled()
  expect(r.live()).toBe(0)
})

it('opens on five drawings and lets the tracker clear overlap on later short shots', async () => {
  const r = await rig('none', { cuts: [5, 8] })
  await r.scan()
  expect(r.reports.map(d => d.reason)).toEqual(['still camera', 'short', 'short'])
  expect(mock.tracker).toHaveBeenCalledOnce()
  expect(mock.analyze.mock.calls.map(([, span]) => span.frames)).toEqual([[0, 4], [5, 7], [8, 11]])
  expect(r.live()).toBe(0)
})

it.for([false, true])('keeps only supported cut shifts at each decision, early prefix %s', async prefix => {
  const r = await rig('hints', { cuts: [5], prefix })
  await r.scan()
  const before = [[2, [0, 0]], [4, [-7, 9]]]
  expect(r.hints).toEqual([before, [...before, [10, [-7, 9]], [11, [-7, 9]]]])
})

it('releases a short opening without reporting it after disposal', async () => {
  const r = await rig('none')
  mock.prepare.mockImplementationOnce(async () => r.dispose())
  await expect(r.scan()).rejects.toMatchObject({ name: 'AbortError' })
  expect(r.decisions).toEqual([])
  expect(mock.tracker).not.toHaveBeenCalled()
  expect(r.live()).toBe(0)
})

it.for(['open', 'startup'] as const)('recovers a clean %s failure without discarding the verified prefix', async fault => {
  const r = await rig(fault, { prefix: true })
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
  expect(r.decisions).toEqual(['later', 'report', 'judgment'].includes(fault) ? [2] : [])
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

it.for([66, 222, 366])('catches up from the start of the shot when sections are enabled at drawing %i', async at => {
  const r = await rig('none', { enableAt: at })
  await r.scan()
  // The cut at 3 leaves up to one extra decode batch live during the switch.
  expect(r.peak()).toBeLessThanOrEqual(Math.max(66, at - 3))
  expect(r.live()).toBe(0)
  const sections = r.reports.slice(1)
  expect(sections[0]?.piece).toMatchObject({ frames: [3, 50], core: [3, 38] })
  let next = 3
  for (const [index, d] of sections.entries()) {
    expect(d.piece).toMatchObject({ index, shot: 3, core: [next, d.last], final: d.last === 401 })
    expect(d.first).toBe(next)
    expect(d.reason).toBe('still camera')
    next = d.last + 1
  }
  expect(next).toBe(402)
})

it('keeps an already discarded shot original when sections are enabled', async () => {
  const r = await rig('none', { enableAt: 372 })
  await r.scan()
  expect(r.peak()).toBeLessThanOrEqual(366)
  expect(r.live()).toBe(0)
  expect(r.reports[1]).toMatchObject({ first: 3, last: 401, reason: 'long shot' })
  expect(r.decisions).toEqual([2, 401])
})

it('prepares the fast cut input during the same texture check as decoder selection', async () => {
  const support = Promise.withResolvers<object>()
  mock.support.mockClear().mockReturnValueOnce(support.promise)
  mock.compile.mockClear()
  const reading = rig('none')
  const call = mock.compile.mock.calls[0]
  support.resolve({})
  const r = await reading
  await r.scan()
  expect(mock.support).toHaveBeenCalledOnce()
  expect(call?.[3]).toBe(support.promise)
  expect(r.opened).toEqual([true])
  expect(r.live()).toBe(0)
})

it('cancels a pending texture probe before allocating the cut scanner', async () => {
  const support = Promise.withResolvers<object>()
  mock.support.mockReturnValueOnce(support.promise)
  mock.cuts.mockClear()
  mock.compile.mockClear()
  const controller = new AbortController()
  const result = rig('none', { signal: controller.signal }).then(
    async r => { await r.scan(); return 'opened' },
    (error: unknown) => error,
  )
  try {
    controller.abort()
    expect(await Promise.race([result, nextTurn()])).toBe(controller.signal.reason)
    expect(mock.cuts).not.toHaveBeenCalled()
    expect(mock.compile.mock.calls[0]?.[4]).toBe(controller.signal)
    expect(mock.compile.mock.calls[0]?.[3]).not.toBe(support.promise)
  } finally {
    support.reject(new Error('late failure'))
    await result
  }
})

it('uses planes if the optional texture probe rejects without cancellation', async () => {
  mock.support.mockRejectedValueOnce(new Error('unsupported'))
  const r = await rig('none', { signal: new AbortController().signal })
  await r.scan()
  expect(r.opened).toEqual([false])
  expect(r.decisions).toEqual([2, 11])
  expect(r.live()).toBe(0)
})

it('releases a motion wait on disposal even if display never finishes', async () => {
  const r = await rig('none')
  mock.analyze.mockImplementationOnce(async () => {
    const wait = r.block()
    r.dispose()
    expect(wait).toBeInstanceOf(Promise)
    await wait
  })
  const result = r.scan().catch((error: unknown) => error)
  try {
    expect(await Promise.race([result, nextTurn()])).toMatchObject({ name: 'AbortError' })
    expect(r.live()).toBe(0)
    expect(r.decisions).toEqual([2])
  } finally {
    r.display.resolve()
    await result
  }
})

it('keeps a fast refusal selectable without a deferred reference check', async () => {
  const r = await rig('none')
  const reason = 'layers are switched off: motion outside the camera track'
  mock.analyze.mockImplementationOnce(async (_frames, span: GateAsk['span']) => {
    const times = instantsOf(span.frames[0], span.first, span.outputs, span.step)
    const outputs = times.map(t => [Number.isInteger(t) ? 0 : [0, 0.3, 0, 0, 0, 0, 0]])
    const moved = { tracks: [], lead: 0, tau: 0.02, readings: { tau: 5, outputs, changes: [], directPairs: true } }
    return { why: reason, autoRefusal: reason, independentShare: 0.02, shot: { ...span, verdict: 'moved', moved } }
  })
  await r.scan()
  expect(r.reports.map(d => d.reason)).toEqual(['short', reason])
  expect(r.reports[0]!.independentShare).toBeUndefined()
  expect(r.reports.every(d => !d.shot && !d.deferred)).toBe(true)
  const checked = r.reports[1]!.checked!
  expect(selectShot(checked, 0, 'keep')).toBeDefined()
  expect(selectShot(checked, 0, { independentPercent: 2 })).toBeDefined()
  expect(selectShot(checked, 0, { independentPercent: 1.99 })).toBeUndefined()
})
