import type { Gpu } from '../../src/device.ts'
import type { ExtScanOptions } from '../../src/source/ext-scan.ts'
import type { VideoTrack } from '../../src/stream/mp4.ts'
import { expect, it, vi } from 'vite-plus/test'
import { measureOn, type Decision } from '../../src/stream/measure.ts'
import { append, windowOf } from '../../src/stream/window.ts'

vi.mock('../../src/stream/engine.ts', () => ({ fastScan: true }))
const mock = vi.hoisted(() => ({ source: vi.fn(), cuts: vi.fn(), open: vi.fn() }))
vi.mock('../../src/analyse/compile.ts', () => ({ compileScan: async () => {} }))
vi.mock('../../src/analyse/cuts-gpu.ts', () => ({ AHEAD: 6, cutScan: mock.cuts }))
vi.mock('../../src/fast/index.ts', () => ({ fastOn: mock.open, fastPipes: async () => {} }))
vi.mock('../../src/source/ext-scan.ts', () => ({ canZeroCopy: async () => undefined }))
vi.mock('../../src/source/index.ts', () => ({ frameSource: mock.source }))

const track: VideoTrack = { id: 1, timescale: 90_000, config: { codec: 'avc1.640028', codedWidth: 1920, codedHeight: 1080 }, defaults: { flags: 0, size: 0, duration: 0 }, lengthSize: 4 }
const trial = async (lead: number, rate: number, first: 'normal' | 'partial' | 'interrupted') => {
  let wall = 0, pos = 0, start = 0
  const timer = vi.spyOn(performance, 'now').mockImplementation(() => wall)
  const stream = windowOf(track, 0)
  const clock = { epoch: 1, time: -1.5, playing: true, mode: 'auto' as const, rate }
  const decisions: Decision[] = []
  append(stream, Array.from({ length: 102 }, (_, n) => ({ time: n / 24, key: n === 0, data: Uint8Array.of(n) })), true)
  const finish = (last: number) => ({ frames: [start, last], whole: true })
  mock.cuts.mockImplementation(async () => ({
    restart: (n: number) => { pos = start = n },
    idle: async () => {}, destroy() {}, end: finish,
    push: () => {
      const n = pos++
      const finished = n === 48 || n === 96 ? finish(n - 1) : undefined
      if (finished) start = n
      return Promise.resolve({ n, finished })
    },
  }))
  mock.source.mockImplementation(async (_g: Gpu, _feed: unknown, o: ExtScanOptions) => ({
    close() {},
    range: async (a: number, b: number) => {
      const luma = []
      for (let n = a; n <= b; n++) {
        o.onCut(n, () => {}, { native: true, format: 'I420', matrix: 'bt709' })
        luma.push({ size: 32, destroy() {} })
      }
      wall += (b - a + 1) * 3
      return { verdict: 'frames', luma }
    },
  }))
  mock.open.mockImplementation(async () => {
    wall += 800
    return {
      destroy() {},
      analyze: async (frames: unknown[]) => {
        const initial = decisions.length === 0
        const partial = initial && first === 'partial'
        const msTotal = initial && first !== 'normal' ? 2000 : frames.length * 5
        wall += msTotal
        if (initial && first === 'interrupted') clock.epoch++
        return { why: partial ? 'already playing' : 'still camera', pairs: partial ? 15 : frames.length - 1, stats: { msTotal } }
      },
    }
  })
  try {
    const reader = await measureOn({} as Gpu, stream, {
      active: () => true, head: () => clock, yield: () => undefined,
      decision: (d: Decision) => {
        decisions.push(d)
        if (d.first === 0) clock.time = 2 - lead / 1000
      },
    })
    try {
      await reader.scan(stream.groups[0]!)
      return decisions[1]?.reason
    } finally { await reader.destroy() }
  } finally { timer.mockRestore() }
}

it.for([
  [241, 1, 'normal', 'still camera'],
  [239, 1, 'normal', 'not enough time'],
  [481, 2, 'normal', 'still camera'],
  [479, 2, 'normal', 'not enough time'],
  [100, 1, 'interrupted', 'still camera'],
  [100, 1, 'partial', 'still camera'],
] as const)('prices the next window with %i ms left at %ix after a %s first attempt', async ([lead, rate, first, expected]) => {
  expect(await trial(lead, rate, first)).toBe(expected)
})
