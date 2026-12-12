import type { Clock, Input, Output } from '../../src/stream/messages.ts'
import type { Decision } from '../../src/stream/measure.ts'
import type { Group, Window } from '../../src/stream/window.ts'
import type { Pictures } from '../../src/stream/planes.ts'

import { afterEach, beforeEach, expect, it, vi } from 'vite-plus/test'
import { outputsIn } from '../../src/record/index.ts'
import { session } from '../../src/stream/run.ts'
import { frameOffset } from '../../src/stream/window.ts'

const mock = vi.hoisted(() => ({
  release: vi.fn(), scan: vi.fn(), open: vi.fn(), begin: vi.fn(), close: vi.fn(), paint: vi.fn(),
  display: vi.fn(), destroyed: vi.fn(), draw: vi.fn(), device: vi.fn(), native: vi.fn(), prime: vi.fn(),
}))

vi.mock('../../src/device.ts', () => ({ open: mock.device }))
vi.mock('../../src/completion.ts', () => ({ checkCompletion: vi.fn() }))
vi.mock('../../src/source/decode.ts', () => ({ nativeFeed: mock.native, LEAD: 48 }))
vi.mock('../../src/stream/decoder.ts', () => ({ decoderFrom: vi.fn(), packetReaders: vi.fn() }))
vi.mock('../../src/stream/mp4.ts', () => ({
  videoTrack: () => ({ config: { codec: 'avc1.640028' }, timescale: 90000 }),
  videoSamples: (_t: unknown, data: ArrayBuffer, offset: number) => [...new Uint8Array(data)].map((n) => ({
    key: n % 24 === 0, time: 10 + n / 24 + offset, data: Uint8Array.of(n),
  })),
}))
vi.mock('../../src/stream/measure.ts', () => ({ measureOn: mock.open }))
vi.mock('../../src/stream/paint.ts', () => ({ paintOn: mock.paint }))

const start: Input = { type: 'start', pts: -10, from: 0, init: new ArrayBuffer(0) }
const fragment = (first: number, count: number): Input => ({
  type: 'fragment', data: Uint8Array.from({ length: count }, (_, i) => i + first).buffer,
})
const clock = (epoch: number, time: number, playing = true): Clock => ({ type: 'clock', epoch, time, playing, rate: 1, mode: 'auto' })
const setup = (pts = start.pts) => {
  const sent: Output[] = []
  const run = session((message) => sent.push(message))
  run.handle({ ...start, pts })
  return { ...run, sent, frames: () => sent.filter((m) => m.type === 'picture') }
}

beforeEach(() => {
  vi.resetAllMocks()
  vi.stubGlobal('VideoDecoder', vi.fn())
  mock.native.mockResolvedValue(true)
  mock.device.mockImplementation(() => {
    const lost = Promise.withResolvers<void>()
    const id = mock.device.mock.calls.length
    return Promise.resolve({ device: {
      lost: lost.promise, addEventListener: vi.fn(), destroy: () => { mock.destroyed(id); lost.resolve() },
    } })
  })
  mock.open.mockImplementation(async (_g: unknown, s: Window, hooks: { decision: (d: Decision) => void }) => ({
    destroy: mock.release,
    scan: async (g: Group, _prepared: unknown, end: number) => {
      await mock.scan(g.first, end)
      const { first, last } = g
      const base = frameOffset(s)
      if (!first) hooks.decision({
        first, last, reason: 'moved',
        shot: { frames: [first, last], verdict: 'moved', ...outputsIn(base, base + last, base + s.next, [2, 5]), moved: {
          tracks: [], lead: 0, tau: 0.02, held: [{ k: 20, t: 8, why: 'edge' }],
        } },
      })
    },
  }))
  mock.paint.mockImplementation(async () => ({ begin: mock.begin, destroy: mock.display }))
  mock.begin.mockImplementation(async () => ({ close: mock.close, draw: mock.draw, prime: mock.prime }))
  mock.draw.mockImplementation(async (k: number) => ({
    from: k / 60, to: (k + 1) / 60, image: { close: vi.fn() },
  }))
})
afterEach(() => vi.unstubAllGlobals())

it('coalesces appends during analysis, releases the scanner at end and still renders buffered video after a seek', async () => {
  const first = Promise.withResolvers<void>()
  mock.scan.mockImplementationOnce(() => first.promise)
  const { handle, sent, frames } = setup()
  handle(clock(1, 0, false))
  handle(fragment(0, 73))
  await vi.waitFor(() => expect(mock.scan).toHaveBeenCalledWith(0, 23))
  handle(fragment(73, 23))
  handle({ type: 'end' })
  expect(sent.filter((m) => m.type === 'received').map((m) => m.bytes)).toEqual([73, 23])
  expect(mock.scan).toHaveBeenCalledOnce()
  first.resolve()
  await vi.waitFor(() => expect(mock.scan).toHaveBeenCalledTimes(2))
  expect(mock.scan.mock.calls).toEqual([[0, 23], [24, 95]])
  expect(mock.release).toHaveBeenCalledOnce()
  expect(mock.destroyed).toHaveBeenCalledExactlyOnceWith(1)
  expect(mock.open).toHaveBeenCalledOnce()
  expect(sent.filter((m) => m.type === 'origin')).toEqual([{ type: 'origin', time: 0 }])
  expect(sent.filter((m) => m.type === 'shot')).toEqual([
    { type: 'shot', start: 0, end: 1, converted: true, reason: 'moved', held: 1, heldOutputs: [20], outputs: 59 },
  ])
  expect(mock.draw).not.toHaveBeenCalled()
  handle(clock(2, 0.5))
  await vi.waitFor(() => expect(frames().length).toBeGreaterThan(0))
  expect(frames().every((m) => m.epoch === 2 && m.to > 0.5)).toBe(true)
  expect(sent.some((m) => m.type === 'original')).toBe(false)
  handle(clock(3, 0.6, false))
  await vi.waitFor(() => expect(mock.close).toHaveBeenCalledOnce())
})

it('closes an image that finished drawing after a seek and silences late errors after failure', async () => {
  const pending = Promise.withResolvers<unknown>()
  mock.draw.mockReturnValueOnce(pending.promise)
  const { handle, fail, frames, sent } = setup()
  handle(clock(1, 0))
  handle(fragment(0, 73))
  await vi.waitFor(() => expect(mock.draw).toHaveBeenCalled())
  handle(clock(2, 2))
  const image = { close: vi.fn() }
  pending.resolve({ from: 0, to: 1 / 60, image })
  await vi.waitFor(() => expect(image.close).toHaveBeenCalledOnce())
  expect(frames()).toEqual([])
  fail(new Error('primary error\ninternal details'))
  fail(new Error('other error'))
  handle(fragment(73, 2))
  expect(mock.display).toHaveBeenCalledOnce()
  expect(sent.filter((m) => m.type === 'original')).toEqual([{ type: 'original', reason: 'primary error' }])
  expect(sent.filter((m) => m.type === 'received')).toHaveLength(1)
})

it('prepares the source before a shot and withholds the pictures until their display window', async () => {
  const { handle, frames, sent } = setup(-9.25)
  handle(clock(1, 0))
  handle(fragment(0, 73))
  await vi.waitFor(() => expect(mock.prime).toHaveBeenCalledWith(44))
  expect(sent.some((m) => m.type === 'origin')).toBe(false)
  expect(mock.draw).not.toHaveBeenCalled()
  expect(frames()).toHaveLength(0)
  handle(clock(1, 0.70))
  await vi.waitFor(() => expect(mock.draw).toHaveBeenCalled())
  expect(mock.prime).toHaveBeenCalledOnce()
})

it('holds the display colour constant across an uninterrupted pan', async () => {
  const { handle } = setup()
  handle({ ...clock(1, 0), colour: 'bt601' })
  handle(fragment(0, 73))
  await vi.waitFor(() => expect(mock.draw).toHaveBeenCalledWith(0, 'bt601'))
  handle({ ...clock(1, 0.5), colour: 'bt709' })
  await vi.waitFor(() => expect(mock.draw).toHaveBeenCalledWith(40, 'bt601'))
  expect(mock.draw.mock.calls.every(([, colour]) => colour === 'bt601')).toBe(true)
})

it('reports missing input or native planes without allocating a graphics device', async () => {
  const empty = setup()
  empty.handle({ type: 'end' })
  await vi.waitFor(() => expect(empty.sent.at(-1)).toMatchObject({ type: 'original' }))
  mock.native.mockResolvedValueOnce(undefined)
  const unsupported = setup()
  unsupported.handle(fragment(0, 73))
  await vi.waitFor(() => expect(unsupported.sent.at(-1)).toMatchObject({
    type: 'original', reason: expect.stringContaining('optional decoder'),
  }))
  expect(mock.device).not.toHaveBeenCalled()
})

it('shows the whole original shot in strict mode if a single output is held', async () => {
  const { handle, sent, frames } = setup()
  handle({ ...clock(1, 0), mode: 'strict' })
  handle(fragment(0, 73))
  await vi.waitFor(() => expect(sent.some((m) => m.type === 'shot')).toBe(true))
  expect(mock.begin).not.toHaveBeenCalled()
  handle({ ...clock(2, 0), mode: 'original' })
  expect(mock.begin).not.toHaveBeenCalled()
  handle({ ...clock(3, 0), mode: 'auto' })
  await vi.waitFor(() => expect(frames().length).toBeGreaterThan(0))
  expect(frames().every((m) => m.epoch === 3)).toBe(true)
  expect(mock.scan).toHaveBeenCalledOnce()
})

it('keeps pixels for just one approved shot, releases them when it ends and seeks back by decoding', async () => {
  const pixels = vi.fn() as unknown as Pictures
  const take = vi.fn(() => pixels)
  mock.open.mockImplementationOnce(async (_g: unknown, _s: unknown, hooks: { decision: (d: Decision) => void }) => ({
    destroy: mock.release,
    scan: async () => {
      for (const first of [0, 12]) {
        hooks.decision({
          first, last: first + 11, reason: 'moved', take,
          shot: { frames: [first, first + 11], verdict: 'moved', first: first * 5 / 2, outputs: 29 },
        })
      }
    },
  }))
  const { handle } = setup()
  handle(clock(1, 0))
  handle(fragment(0, 73))
  await vi.waitFor(() => expect(mock.begin).toHaveBeenCalledOnce())
  expect(take).toHaveBeenCalledOnce()
  expect(mock.begin.mock.calls[0]![2]).toBe(pixels)
  handle(clock(2, 0.6))
  await vi.waitFor(() => expect(mock.begin).toHaveBeenCalledTimes(2))
  expect(mock.begin.mock.calls[1]![2]).toBeUndefined()
  handle(clock(3, 0))
  await vi.waitFor(() => expect(mock.begin).toHaveBeenCalledTimes(3))
  expect(mock.begin.mock.calls[2]![2]).toBeUndefined()
})
