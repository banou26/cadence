import type { Gpu } from '../../src/device.ts'
import type { ExtScanOptions } from '../../src/source/ext-scan.ts'
import type { VideoTrack } from '../../src/stream/mp4.ts'
import { expect, it, vi } from 'vite-plus/test'
import { measureOn, type Decision } from '../../src/stream/measure.ts'
import { append, windowOf } from '../../src/stream/window.ts'

vi.mock('../../src/stream/engine.ts', () => ({ fastScan: true }))
const mock = vi.hoisted(() => ({ source: vi.fn(), cuts: vi.fn(), open: vi.fn() }))
vi.mock('../../src/analyse/compile.ts', () => ({ compileScan: async () => {}, compileTextureScan: async () => {} }))
vi.mock('../../src/analyse/cuts-gpu.ts', () => ({ AHEAD: 6, cutScan: mock.cuts }))
vi.mock('../../src/fast/index.ts', () => ({ fastOn: mock.open, fastPipes: async () => {} }))
vi.mock('../../src/source/ext-scan.ts', () => ({ canZeroCopy: async () => undefined }))
vi.mock('../../src/source/index.ts', () => ({ frameSource: mock.source }))

const track: VideoTrack = { id: 1, timescale: 90_000, config: { codec: 'avc1.640028', codedWidth: 1920, codedHeight: 1080 }, defaults: { flags: 0, size: 0, duration: 0 }, lengthSize: 4 }
type Opening = { at: number, done: number, seek?: boolean, second?: boolean, speedUp?: boolean }
const trial = async (lead: number, rate: number, first: 'normal' | 'partial' | 'interrupted' | 'replay', opening?: Opening) => {
  let wall = 0, pos = 0, start = 0
  const timer = vi.spyOn(performance, 'now').mockImplementation(() => wall)
  const stream = windowOf(track, opening?.seek ? 1 : 0)
  const clock = { epoch: 1, time: opening?.at ?? -1.5, playing: true, pieces: !!opening, mode: 'auto' as const, rate }
  const decisions: Decision[] = []
  append(stream, Array.from({ length: 102 }, (_, n) => ({ time: n / 24, key: n === 0, data: Uint8Array.of(n) })), true)
  const finish = (last: number) => ({ frames: [start, last], whole: true })
  mock.cuts.mockImplementation(async () => ({
    restart: (n: number) => { pos = start = n },
    idle: async () => {}, destroy() {}, end: finish,
    push: () => {
      const n = pos++
      const finished = !opening && (n === 48 || n === 96) ? finish(n - 1) : undefined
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
        if (initial && opening) {
          clock.time = opening.done
          if (opening.speedUp) clock.rate = 2
        }
        if (initial && first === 'interrupted') clock.epoch++
        const late = partial || (initial && first === 'replay')
        return { why: late ? 'already playing' : 'still camera', pairs: partial ? 15 : frames.length - 1, stats: { msTotal } }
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
      return decisions[opening && !opening.second ? 0 : 1]?.reason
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
  [100, 1, 'replay', 'still camera'],
] as const)('prices the next window with %i ms left at %ix after a %s first attempt', async ([lead, rate, first, expected]) => {
  expect(await trial(lead, rate, first)).toBe(expected)
})

it('can finish the first core after its start when a full second remains', async () => {
  // The stub returns a stationary camera only if the solver ran and its result was accepted.
  const run = (opening: Opening, rate = 1) => trial(440, rate, 'normal', opening)
  const entry = { at: 0.14, done: 0.44 }
  expect(await run(entry)).toBe('still camera')
  expect(await run({ ...entry, done: 0.46 })).toBe('already playing')
  expect(await run({ at: 0.46, done: 0.46 })).toBe('already playing')
  expect(await run({ ...entry, seek: true })).toBe('long shot')
  expect(await run(entry, 2)).toBe('already playing')
  expect(await run({ ...entry, speedUp: true })).toBe('already playing')
  expect(await run({ ...entry, second: true })).toBe('already playing')
})
