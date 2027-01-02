import type { Clock, Input, Output, Picture } from '../../src/stream/messages.ts'
import type { Decision, Links } from '../../src/stream/measure.ts'
import type { Group, Window } from '../../src/stream/window.ts'
import type { Reading, Shot } from '../../src/record/index.ts'
import type { Feed } from '../../src/source/decode.ts'
import type { Command } from '../../src/stream/ahead.ts'
import type { Pictures } from '../../src/stream/planes.ts'

import { afterEach, beforeEach, expect, it, vi } from 'vite-plus/test'
import { setImmediate as nextTurn } from 'node:timers/promises'
import { outputsIn } from '../../src/record/index.ts'
import { checkedAt, instantsOf, stepAt, timeOf, type PictureRate } from '../../src/record/timeline.ts'
import { curveOf, matrixOf, sample, type Track } from '../../src/record/track.ts'
import { NoAdapter } from '../../src/device.ts'
import { untilAbort } from '../../src/source/decode.ts'
import { attachCadence } from '../../src/stream/index.ts'
import { matchVideo } from '../../src/stream/colour.ts'
import { askTap, tapStop } from '../../src/stages.ts'
import { session } from '../../src/stream/run.ts'
import { UnverifiedPictures } from '../../src/stream/unverified.ts'
import { outputSpan, pieceAt } from '../../src/stream/pieces.ts'
import { selectShot, type PlaybackShot } from '../../src/stream/selection.ts'
import { displayInterval, feedOf, frameOffset, intervalOf, MAX_BYTES } from '../../src/stream/window.ts'

const mock = vi.hoisted(() => ({
  fast: false,
  codec: 'avc1.640028',
  gop: 24,
  size: {} as { codedWidth?: number, codedHeight?: number },
  packet: undefined as Uint8Array | undefined,
  pause: vi.fn(), trimSpare: vi.fn(), release: vi.fn(), scan: vi.fn(), open: vi.fn(), begin: vi.fn(), close: vi.fn(), paint: vi.fn(),
  cells: vi.fn(), display: vi.fn(), destroyed: vi.fn(), draw: vi.fn(), device: vi.fn(), native: vi.fn(), prime: vi.fn(), resume: vi.fn(),
  recheck: vi.fn(), exact: vi.fn(), completion: vi.fn(), portable: vi.fn(), lead: vi.fn(), openKeys: [] as number[],
}))

vi.mock('../../src/stream/engine.ts', () => ({ get fastScan() { return mock.fast } }))
vi.mock('../../src/device.ts', async (original) => ({ ...await original<typeof import('../../src/device.ts')>(), open: mock.device }))
vi.mock('../../src/completion.ts', () => ({ checkCompletion: mock.completion }))
vi.mock('../../src/source/decode.ts', async (original) => ({ ...await original<typeof import('../../src/source/decode.ts')>(), nativeFeed: mock.native }))
vi.mock('../../src/stream/decoder.ts', () => ({ decoderFrom: mock.portable, packetReaders: () => vi.fn() }))
vi.mock('../../src/stream/mp4.ts', () => ({
  videoTrack: () => ({ config: { codec: mock.codec, hardwareAcceleration: 'prefer-software', ...mock.size }, timescale: 90000 }),
  videoSamples: (_t: unknown, data: ArrayBuffer, offset: number) => [...new Uint8Array(data)].map((n) => ({
    key: n % mock.gop === 0, time: 10 + n / 24 + offset, data: mock.packet ?? Uint8Array.of(n), ...(mock.openKeys.includes(n) && { open: true }),
  })),
}))
vi.mock('../../src/stream/measure.ts', () => ({ measureOn: mock.open, recheck: mock.recheck }))
vi.mock('../../src/link/exact.ts', () => ({ exactOf: mock.exact }))
vi.mock('../../src/source/i420.ts', () => ({ compileCells: mock.cells }))
vi.mock('../../src/stream/paint.ts', () => ({ paintOn: mock.paint }))

/** What the painter was last given to draw, and the interval it gives an output of that. */
let painting: { s: Window, shot: PlaybackShot } | undefined
const painted = (k: number) => {
  const { s, shot } = painting!
  return displayInterval(s, k, shot.first, shot.outputs, new Set(shot.moved?.held?.map((h) => h.k)), shot.sourceHolds, shot)
}

const start: Input = { type: 'start', pts: -10, from: 0, init: new ArrayBuffer(0) }
const fragment = (first: number, count: number): Input => ({
  type: 'fragment', data: Uint8Array.from({ length: count }, (_, i) => i + first).buffer,
})
const clock = (epoch: number, time: number, playing = true): Clock => ({ type: 'clock', epoch, time, playing, rate: 1, mode: 'auto', revision: epoch })
const setup = (pts = start.pts, decoderUrl?: string, pictureRate?: PictureRate) => {
  const sent: Output[] = []
  const run = session((message) => sent.push(message))
  run.handle({ ...start, pts, decoderUrl, pictureRate })
  return { ...run, sent, frames: () => sent.filter((m) => m.type === 'picture') }
}

beforeEach(() => {
  vi.resetAllMocks()
  mock.fast = false
  mock.codec = 'avc1.640028'
  mock.gop = 24
  mock.size = {}
  mock.packet = undefined
  mock.openKeys = []
  vi.stubGlobal('VideoDecoder', vi.fn())
  mock.native.mockResolvedValue(true)
  mock.portable.mockResolvedValue({})
  mock.exact.mockResolvedValue({ exact: true })
  mock.completion.mockResolvedValue(undefined)
  mock.device.mockImplementation(() => {
    const lost = Promise.withResolvers<void>()
    const id = mock.device.mock.calls.length
    return Promise.resolve({ uncaptured: [] as string[], device: {
      lost: lost.promise, addEventListener: vi.fn(), destroy: () => { mock.destroyed(id); lost.resolve() },
    } })
  })
  mock.open.mockImplementation(async (_g: unknown, s: Window, hooks: { decision: (d: Decision) => void }) => ({
    destroy: mock.release, pause: mock.pause, lead: mock.lead, trimSpare: mock.trimSpare,
    scan: async (g: Group, _prepared: unknown, end: number, early?: boolean) => {
      if (early) { await mock.scan(g.first, end, true); return }
      await mock.scan(g.first, end)
      const { first, last } = g
      const base = frameOffset(s)
      if (!first) hooks.decision({
        first, last, reason: 'moved',
        shot: { frames: [first, last], verdict: 'moved', ...outputsIn(base, base + last, base + s.next, checkedAt(stepAt(s.pictureRate))), step: checkedAt(stepAt(s.pictureRate)), moved: {
          tracks: [], lead: 0, tau: 0.02, held: [{ k: 20, t: 8, why: 'edge' }],
        } },
      })
    },
  }))
  mock.cells.mockResolvedValue(undefined)
  mock.paint.mockImplementation(async () => ({ begin: mock.begin, destroy: mock.display }))
  mock.begin.mockImplementation(async (s: Window, shot: PlaybackShot) => {
    painting = { s, shot }
    return { close: mock.close, draw: mock.draw, prime: mock.prime, resume: mock.resume, follow: () => false }
  })
  mock.draw.mockImplementation(async (k: number) => ({
    from: k / 60, to: (k + 1) / 60, at: k / 60, until: (k + 1) / 60, notBefore: 0, image: { close: vi.fn() },
  }))
})
afterEach(() => vi.unstubAllGlobals())

/** `untimed`: a video whose surface has no usable timestamp, as in Firefox on Linux, so that only its pixels tell the drawing. */
const playback = async (from: number, rate: number, bufferMs: number, { gap = false, pictureRate, motionBlur = 'off' as const, untimed = false }: { gap?: boolean, pictureRate?: PictureRate, motionBlur?: 'off' | 'light' | 'sphinx30', untimed?: boolean | 'stale' } = {}) => {
  const shown: number[] = [], sent: (Picture & { early: number })[] = []
  const doc = Object.assign(new EventTarget(), { hidden: false })
  const video = Object.assign(new EventTarget(), {
    ownerDocument: doc, currentTime: from, playbackRate: rate, paused: false, seeking: false, ended: false, readyState: 4,
  })
  const canvas = { hidden: true, getContext: () => ({
    transferFromImageBitmap(image: { k: number } | null) { if (image) shown.push(image.k) },
  }) }
  let now = 0, draw: FrameRequestCallback | undefined
  vi.stubGlobal('performance', { now: () => now })
  vi.stubGlobal('navigator', { gpu: {} })
  const drawing = () => Math.floor(video.currentTime * 24 + 1e-6)
  vi.stubGlobal('OffscreenCanvas', function () {})
  vi.stubGlobal('VideoFrame', function () { return { timestamp: Math.round(drawing() * 1e6 / 24), close() {} } })
  let present: VideoFrameRequestCallback | undefined, presented = -1
  if (untimed) {
    Object.assign(video, { requestVideoFrameCallback: (f: VideoFrameRequestCallback) => { present = f; return 1 }, cancelVideoFrameCallback() {} })
    vi.stubGlobal('VideoFrame', function () { return { timestamp: untimed === 'stale' ? Math.max(0, Math.round((drawing() / 24 - 0.1) * 1e6)) : 17, close() {} } })
    // a striped picture, and beside it the same one, or black where it is smeared or another drawing
    vi.stubGlobal('OffscreenCanvas', function () {
      let same = false
      return { getContext: () => ({
        drawImage: (source: object) => { if ('k' in source) same = !('smeared' in source && source.smeared) && source.k === 2.5 * drawing() },
        getImageData: () => ({ data: Uint8ClampedArray.from({ length: 320 * 540 * 4 }, (_, i) => i % 4 === 3 ? 255 : i % 1280 >= 640 && !same ? 0 : i % 8 < 4 ? 40 : 200) }),
      }) }
    })
  }
  vi.stubGlobal('requestAnimationFrame', (fn: FrameRequestCallback) => { draw = fn; return 1 })
  vi.stubGlobal('cancelAnimationFrame', () => { draw = undefined })
  vi.stubGlobal('Worker', function () {
    const worker = { onmessage: (_e: { data: Output }) => {}, postMessage: (data: Input) => run.handle(data), terminate() {} }
    const run = session((data) => {
      if (gap && data.type === 'picture' && data.from >= 3.5 && data.from < 4) return
      if (data.type === 'picture') sent.push({ ...data, early: data.at - video.currentTime })
      worker.onmessage({ data })
    })
    return worker
  })
  const client = attachCadence({
    video: video as unknown as HTMLVideoElement, canvas: canvas as unknown as HTMLCanvasElement,
    workerUrl: '/worker.js', bufferMs, pictureRate, motionBlur,
  })
  client.onOutput({ type: 'init', data: start.init })
  client.onOutput({ type: 'run', pts: -10, from: 0 })
  client.onOutput({ type: 'fragment', data: Uint8Array.from({ length: 240 }, (_, i) => i).buffer })
  client.onOutput({ type: 'end' })
  await nextTurn()
  const tick = async (i: number, hz: number, raw = from + i * rate / hz) => {
    now = i * 1000 / hz
    video.currentTime = raw
    if (present && drawing() !== presented) {
      const report = present
      present = undefined
      presented = drawing()
      report(now, { mediaTime: presented / 24, expectedDisplayTime: now } as VideoFrameCallbackMetadata)
    }
    draw?.(now)
    await nextTurn()
  }
  return { client, canvas, video, shown, sent, tick }
}

const eightSecondPan = (wait?: (k: number) => Promise<void> | undefined, section: boolean | 'two' = false, holds: number[] = [],
  shots: [number, number][] = [[24, 215]], take?: Decision['take']) => {
  mock.open.mockImplementationOnce(async (_g: unknown, s: Window, hooks: { decision: (d: Decision) => void }) => ({
    destroy: mock.release, pause: mock.pause, lead: mock.lead,
    scan: async ({ first: at }: Group) => {
      if (at) return
      const step = checkedAt(stepAt(s.pictureRate))
      mock.draw.mockImplementation(async (k: number, _colour: unknown, blur: string) => {
        if (wait) await wait(k)
        const interval = painted(k)
        return interval && { ...interval, blurred: blur !== 'off', image: { k, smeared: blur !== 'off', close() {} } }
      })
      mock.resume.mockImplementation((shot: PlaybackShot) => { painting!.shot = shot; return 0 })
      for (const index of section === 'two' ? [0, 1] : shots.keys()) {
        const piece = section ? { ...pieceAt(24, index, 215, 'cut', section === 'two' ? 96 : 240)!, shotStart: 1 } : undefined
        const frames = piece?.frames ?? shots[index]!, count = frames[1] - frames[0] + 1, [first, last] = piece?.core ?? frames
        const span = outputsIn(...frames, 240, step), times = instantsOf(frames[0], span.first, span.outputs, step)
        const tracks: NonNullable<Shot['moved']>['tracks'] = section ? [{
          frames: count, support: 1, size: [1080, 1920], model: 'translation',
          matrices: Float64Array.from(Array.from({ length: count }, (_, n) => [1, 0, n, 0, 1, 0, 0, 0, 1]).flat()),
        }] : []
        hooks.decision({ first, last, reason: 'moved', piece, take, shot: {
          frames, ...span, step, verdict: 'moved',
          moved: { tracks, tau: 0.01, lead: 0, held: index ? [] : holds.map((k) => ({ k, t: times[k]!, why: 'edge' })) },
        } })
      }
    },
  }))
}

it.for([
  { hz: 144, rate: 3, from: 0, gap: false },
  { hz: 60, rate: 4, from: 2.004, gap: false },
  { hz: 24, rate: 1, from: 2, gap: false },
  { hz: 24, rate: 1, from: 0, gap: true },
])('keeps the smallest queue usable at $rate x and $hz Hz from $from s', async ({ hz, rate, from, gap }) => {
  eightSecondPan()
  const { client, canvas, video, tick } = await playback(from, rate, 100, { gap })
  let entries = 0, last = 0, visible = false
  for (let i = 0; from + i * rate / hz < 9; i++) {
    await tick(i, hz)
    if (!canvas.hidden) {
      if (!visible) entries++
      last = video.currentTime
    }
    visible = !canvas.hidden
  }
  expect(client.stats().bufferMs).toBe(100)
  expect(client.stats().shown).toBeGreaterThan(30)
  expect(last).toBeGreaterThan(8.8)
  expect(entries).toBe(gap ? 2 : 1)
  client.destroy()
})

it.for([
  { pictures: 30, hz: 60 }, { pictures: 30, hz: 120 }, { pictures: 36, hz: 60 }, { pictures: 36, hz: 144 }, { pictures: 40, hz: 120 },
  { pictures: 40, hz: 144 }, { pictures: 48, hz: 60 }, { pictures: 48, hz: 144 }, { pictures: 48, hz: 240 }, { pictures: 60, hz: 60 },
  { pictures: 60, hz: 240 }, { pictures: 120, hz: 120 }, { pictures: 120, hz: 144 }, { pictures: 120, hz: 240 },
] as const)('shows every output of a pan with its holds once and in order, $pictures pictures a second at $hz Hz', async ({ pictures, hz }) => {
  // a lone hold, one beside a whole drawing, and all the outputs of a drawing
  const holds = [7, 48, 49, 103, 104, 105, 106, 107]
  eightSecondPan(undefined, false, holds)
  const { client, canvas, shown, tick } = await playback(0, 1, 300, { pictureRate: pictures })
  const { first, outputs } = outputsIn(24, 215, 240, stepAt(pictures))
  expect([first, outputs]).toEqual({ 30: [30, 240], 36: [36, 288], 40: [40, 320], 48: [47, 384], 60: [59, 480], 120: [118, 960] }[pictures])
  let hidden = 0, most = 0
  const seen = new Map<number, number>()
  // An eighth of a refresh off the grid of the outputs, so that no tick falls on a boundary.
  for (let i = 0; i / hz < 9.02; i++) {
    await tick(i + 0.125, hz)
    most = Math.max(most, client.stats().queued)
    if (i / hz > 1.01 && i / hz < 8.99 && canvas.hidden) hidden++
    if (!canvas.hidden) seen.set(shown.at(-1)!, (seen.get(shown.at(-1)!) ?? 0) + 1)
  }
  expect(shown).toEqual(Array.from({ length: outputs }, (_, k) => first + k))
  // After the last hold every picture stays for as many refreshes as the others.
  const step = stepAt(pictures), last = first + holds.at(-1)! * checkedAt(step)[0] / step[0]
  const even = [...seen].filter(([k]) => k > last + 1 && k < first + outputs - 1).map(([, n]) => n)
  expect(even.length).toBeGreaterThan(100)
  expect(new Set(even)).toEqual(new Set([Math.floor(hz / pictures), Math.ceil(hz / pictures)]))
  expect(hidden).toBe(0)
  expect(client.stats()).toMatchObject({ pictureRate: pictures, received: outputs, shown: outputs, expired: 0, discarded: 0 })
  expect(mock.paint.mock.calls[0]![4]).toBe(pictures === 120)
  // 300 ms and the tenth of a second that the queue has beside
  expect(most).toBeGreaterThan(0.3 * pictures - 2)
  expect(most).toBeLessThanOrEqual(Math.ceil(0.4 * pictures))
  client.destroy()
})

/** Eight seconds of a pan at `pictures` a second, on a computer that takes `ms(at)` for a picture it begins at that time. */
const drawnIn = async (ms: (at: number) => number, pictures: PictureRate, o: { section?: 'two', holds?: number[], speed?: number } = {}) => {
  const hz = 480, speed = o.speed ?? 1
  const drawing: { due: number, done: () => void }[] = []
  // In fifths of a drawing, the same for every rate.
  const instants: number[] = []
  let now = 0, free = 0, hidden = 0
  eightSecondPan((k) => new Promise<void>((done) => {
    instants.push(k * painting!.shot.step![0])
    // One after the other, without the wait for this loop's next turn.
    const begun = now - free < 1000 / hz ? free : now
    drawing.push({ due: begun + ms(begun / 1000), done })
  }), o.section, o.holds)
  mock.begin.mockReset().mockImplementation(async (s: Window, shot: PlaybackShot) => {
    painting = { s, shot }
    const follow = (next: PlaybackShot) => { painting!.shot = next; return true }
    return { close: mock.close, draw: mock.draw, prime: mock.prime, resume: mock.resume, follow }
  })
  const { client, canvas, sent, tick } = await playback(0, speed, 300, { pictureRate: pictures })
  const sizes: number[] = []
  for (let i = 0; i * speed / hz < 8.99; i++) {
    now = (i + 0.125) * 1000 / hz
    while (drawing[0] && drawing[0].due <= now) {
      const { due, done } = drawing.shift()!
      free = due
      done()
      await nextTurn()
    }
    await tick(i + 0.125, hz)
    if (i * speed / hz > 1.5 && canvas.hidden) hidden++
    if (!sizes.includes(client.plans()[0]?.outputs ?? 0)) sizes.push(client.plans()[0]?.outputs ?? 0)
  }
  const stats = client.stats(), [decision] = client.decisions()
  client.destroy()
  return { hidden, stats, instants, sent, decision, sizes: sizes.filter((n) => n), begun: mock.begin.mock.calls.length, starts: new Set(sent.map((p) => p.notBefore)).size }
}

it.for([
  { pictures: 120, ms: 12, fewer: 480, all: 960, speed: 1, left: 105 }, { pictures: 120, ms: 16, fewer: 480, all: 960, speed: 1, left: 55 },
  { pictures: 120, ms: 3, fewer: 480, all: 960, speed: 4, left: 100 }, { pictures: 120, ms: 30, fewer: 480, all: 960, speed: 0.5, left: 12 },
  { pictures: 40, ms: 28, fewer: 240, all: 320, speed: 1, left: 75 }, { pictures: 40, ms: 32, fewer: 240, all: 320, speed: 1, left: 80 },
] as const)('goes on with $fewer pictures instead of $all within the same pan at $speed x when each takes $ms ms, before any is late', async ({ pictures, ms, fewer, all, speed, left }) => {
  const { hidden, stats, sizes, begun, instants, sent } = await drawnIn(() => ms, pictures, { speed })
  expect(sizes).toEqual([all, fewer])
  // Never back to one already drawn: its drawing can be gone from the card. And none is left out.
  const steps = new Set(instants.slice(1).map((at, i) => at - instants[i]!))
  expect(Math.min(...steps)).toBeGreaterThan(0)
  expect(Math.max(...steps)).toBe(960 / fewer)
  // For the page a pan ends where two pictures do not touch.
  expect(Math.max(...sent.slice(1).map((p, i) => p.from - sent[i]!.to))).toBe(0)
  const first = sent.findIndex((_, i) => i > 0 && instants[i]! - instants[i - 1]! === 960 / fewer)
  expect(sent[first]!.early * 1000).toBeGreaterThan(left)
  expect(sent[first]!.early * 1000).toBeLessThan(150 * Math.min(1, speed))
  expect({ hidden, begun, expired: stats.expired }).toEqual({ hidden: 0, begun: 1, expired: 0 })
  expect(mock.resume).toHaveBeenCalledExactlyOnceWith(painting!.shot, true)
  // Up to the change it shows them all, then every one of the fewer.
  expect(stats.shown).toBeGreaterThan(fewer)
  expect(stats.shown).toBeLessThan(fewer * 1.1)
  expect(painting!.s.slowUntil[pictures]).toBeGreaterThan(60_000)
  expect(painting!.s.slowUntil[pictures]).toBeLessThan(69_000)
})

it.for([
  { rate: 120, ms: 10, hold: 86, previous: 205 },
  { rate: 120, ms: 10, hold: 87, previous: 205 },
  { rate: 40, ms: 32, hold: 77, previous: 65 },
] as const)('keeps a held source copy on screen before changing from $rate beside hold $hold', async ({ rate, ms, hold, previous }) => {
  const { hidden, stats, sent } = await drawnIn(() => ms, rate, { holds: [hold] })
  const at = sent.findIndex(p => p.pictureRate !== rate)
  expect(at).toBeGreaterThan(0)
  expect({ hidden, expired: stats.expired }).toEqual({ hidden: 0, expired: 0 })
  expect((sent[at - 1]!.image as unknown as { k: number }).k).toBe(previous)
  expect(sent[at - 1]!.until).toBeGreaterThanOrEqual(sent[at]!.at)
  const copy = sent.find(p => p.sourceOnly)!
  expect(copy.at).toBe(copy.from)
  expect(copy.until).toBe(copy.to)
  const following = sent[sent.indexOf(copy) + 1]!
  expect(following.from).toBe(copy.to)
  expect(following.holdEnd).toBe(copy.to)
  expect(following.at).toBeGreaterThanOrEqual(copy.to)
  expect(following.to).toBeGreaterThan(copy.to)
})

it.for([120, 40] as const)('never steps back into a hold added by slowing down from %i', async (rate) => {
  const count = 96, step = stepAt(120), trigger = 39 * rate / 24
  const track: Track = { frames: count, support: 1, size: [1080, 1920], model: 'translation',
    matrices: Float64Array.from(Array.from({ length: count }, (_, n) => [1, 0, 15 * Math.floor((n + 2) / 3), 0, 1, 0, 0, 0, 1]).flat()) }
  const curve = curveOf(track)
  const span = outputsIn(0, count - 1, Infinity, step)
  const outputs = instantsOf(0, span.first, span.outputs, step).map((t): Reading => [Number.isInteger(t) ? 0 : [0, 0.3, 0, 0, 0, 0, 0]])
  const checked: Shot = { frames: [0, count - 1], ...span, step, verdict: 'moved', moved: {
    tracks: [track], lead: 0, tau: 0.02, held: [],
    readings: { tau: 5, outputs, changes: [[38, 100, 0], [39, 100, 20]], changes60: [[38, 100, 20], [39, 100, 20]] },
  } }
  mock.open.mockImplementationOnce(async (_g: unknown, _s: Window, hooks: { decision: (d: Decision) => void }) => ({
    destroy: mock.release, pause: mock.pause, lead: mock.lead,
    scan: async (g: Group) => {
      if (!g.first) hooks.decision({ first: 0, last: count - 1, checked, shot: checked, reason: 'moved' })
    },
  }))
  vi.stubGlobal('performance', { now: () => 0 })
  const r = setup(undefined, undefined, rate)
  const tick = (time: number) => r.handle({ ...clock(1, time), joined: 0, bufferMs: 300 })
  mock.resume.mockImplementation((shot: PlaybackShot) => { painting!.shot = shot; return 0 })
  mock.draw.mockImplementation(async (k: number) => {
    const { shot, s } = painting!
    const slot = painted(k)
    if (!slot) return
    if (shot.step![0] === stepAt(rate)[0] && (k + 1) % 5 === 0 && k + 1 >= trigger - 10 && k < trigger) {
      // Successive whole drawings have 160, 140 and 120 ms left to display.
      tick(intervalOf(s, k + 1, shot.step)!.from - (120 + 4 * (trigger - k - 1)) / 1000)
    }
    const t = timeOf(k, shot.step)
    const x = (slot.sourceOnly ? matrixOf(track, slot.frame) : sample(track, t, curve))[2]!
    return { ...slot, image: { k, x, close: vi.fn() } }
  })
  tick(rate === 120 ? 1.33 : 1.15)
  r.handle(fragment(0, 120))
  await nextTurn()
  for (let i = 0; i < 16; i++) { tick(1.53 + i / 48); await nextTurn() }
  const sent = r.frames()
  const change = sent.findIndex((f) => f.pictureRate !== rate)
  expect(change).toBeGreaterThan(0)
  expect(sent[change]?.pictureRate).toBe(rate === 120 ? 60 : 30)
  const x = sent.map((f) => (f.image as unknown as { x: number }).x)
  expect(Math.min(...x.slice(1).map((v, i) => v - x[i]!))).toBeGreaterThanOrEqual(-0.5)
  expect(sent[change]!.from).toBeLessThanOrEqual(sent[change - 1]!.to)
  expect(r.sent.filter((f) => f.type === 'original')).toEqual([])
})

it('gives the rest of a pan to the original where all of the fewer pictures are held', async () => {
  const { sizes, decision } = await drawnIn(() => 12, 120, { holds: Array.from({ length: 480 }, (_, i) => 2 * i) })
  expect(sizes).toEqual([960])
  expect(decision).toMatchObject({ converted: false, reason: 'repeated frame holds' })
  expect(mock.resume).not.toHaveBeenCalled()
})

it('shows one run of pictures where a pan that opens with holds goes on with fewer', async () => {
  // The first picture after the holds begins at 0.6 of the drawing at 120 pictures a second and at 0.7 at 60.
  const { hidden, sizes, starts } = await drawnIn(() => 12, 120, { holds: [0, 1, 2] })
  expect({ hidden, sizes, starts }).toEqual({ hidden: 0, sizes: [960, 480], starts: 1 })
  // The next section goes on with that run, unless the last picture before it is held.
  expect(await drawnIn(() => 12, 120, { section: 'two', holds: [0, 1, 2] })).toMatchObject({ hidden: 0, begun: 1, starts: 1 })
  expect(await drawnIn(() => 12, 120, { section: 'two', holds: [478] })).toMatchObject({ begun: 1, starts: 2 })
})

const bufferedPans = (initial: PictureRate, slow = false, coarse = false) => {
  mock.open.mockImplementationOnce(async (_g: unknown, s: Window, hooks: { decision: (d: Decision) => void }) => ({
    destroy: mock.release, pause: mock.pause, lead: mock.lead,
    scan: async ({ first: group }: Group) => {
      if (group) return
      if (slow && (initial === 120 || initial === 40)) s.slowUntil[initial] = 60_000
      const step = checkedAt(stepAt(coarse ? 60 : initial))
      for (const first of [24, 48, 72]) {
        const last = first + 23
        const span = outputsIn(first, last, Infinity, step)
        const t = timeOf(span.first + 3, step) - first
        const shot: Shot = { frames: [first, last], ...span, step, verdict: 'moved',
          moved: { tracks: [], lead: 0, tau: 0.02, held: [{ k: 3, t, why: 'edge' }] } }
        hooks.decision({ first, last, reason: 'moved', pictureRate: initial, shot })
      }
    },
  }))
  const r = setup(undefined, undefined, initial)
  const plans = () => r.sent.filter((m) => m.type === 'plans').at(-1)?.plans
  const rates = () => plans()?.map((p) => p.effectivePictureRate ?? 60)
  const set = (pictureRate: PictureRate) => r.handle({ type: 'picture-rate', pictureRate })
  return { ...r, plans, rates, set }
}

it.for([
  [120, 30], [120, 40], [120, 60], [40, 120], [30, 60], [60, 30],
] as const)('reuses a buffered %i grid at %i only for untouched shots, including across a seek', async ([before, after]) => {
  actualIntervals()
  const primed = Promise.withResolvers<void>()
  mock.prime.mockReturnValueOnce(primed.promise)
  const r = bufferedPans(before)
  r.handle(clock(1, 0.8))
  r.handle(fragment(0, 121))
  await vi.waitFor(() => expect(mock.prime).toHaveBeenCalledOnce())
  r.set(after)
  expect(r.rates()?.[0]).toBe(before)
  primed.resolve()
  await vi.waitFor(() => expect(r.rates()).toEqual([before, after, after]))
  expect(r.frames().length).toBeGreaterThan(1)
  expect(r.frames().every(p => (p.pictureRate ?? 60) === before)).toBe(true)
  const step = stepAt(after)
  for (const plan of r.plans()!.slice(1)) {
    const first = Math.round(plan.start * 24)
    const full = checkedAt(stepAt(before))
    const k = outputsIn(first, first + 23, Infinity, full).first + 3
    const index = k * full[0] / step[0]
    const expected = outputsIn(first, first + 23, Infinity, step)
    expect(plan.outputs).toBe(expected.outputs)
    expect(plan.heldOutputs).toEqual(Number.isInteger(index) ? [index - expected.first] : [])
  }
  r.handle(clock(2, 0.8))
  await vi.waitFor(() => expect(r.frames().some(p => p.epoch === 2)).toBe(true))
  expect(r.rates()).toEqual([after, after, after])
  expect(r.frames().filter(p => p.epoch === 2).every(p => (p.pictureRate ?? 60) === after)).toBe(true)
  expect(mock.paint.mock.calls.at(-1)![4]).toBe(after === 120)
  expect(r.sent.filter(m => m.type === 'shot')).toHaveLength(3)
  r.fail('stop')
})

it.for([[120, 36], [36, 48], [48, 30], [60, 40], [30, 120]] as const)(
  'preserves the checked %i grid when a new request for %i needs unmeasured poses', async ([before, after]) => {
    const r = bufferedPans(before)
    r.handle(clock(1, 0, false))
    r.handle(fragment(0, 121))
    await vi.waitFor(() => expect(r.plans()).toHaveLength(3))
    r.set(after)
    await nextTurn()
    r.handle(clock(2, 0, false))
    await nextTurn()
    expect(r.rates()).toEqual([before, before, before])
    expect(mock.draw).not.toHaveBeenCalled()
    r.fail('stop')
  })

it.for([[120, 60], [40, 30]] as const)('reopens %i on a checked grid when the fallback to %i expires', async ([rate, lower]) => {
  let now = 0
  vi.stubGlobal('performance', { now: () => now })
  actualIntervals()
  const r = bufferedPans(rate, true)
  r.handle(clock(1, 0, false))
  r.handle(fragment(0, 121))
  await vi.waitFor(() => expect(r.rates()).toEqual([lower, lower, lower]))
  now = 59_999
  r.handle(clock(1, 0.8))
  await vi.waitFor(() => expect(r.frames().length).toBeGreaterThan(1))
  expect(r.rates()).toEqual([lower, lower, lower])
  now++
  r.handle(clock(1, 0.9))
  await vi.waitFor(() => expect(r.rates()).toEqual([lower, rate, rate]))
  expect(r.frames().every(p => (p.pictureRate ?? 60) === lower)).toBe(true)
  r.fail('stop')
})

it.for([[120, 60], [40, 30]] as const)('keeps the reduced %i request at %i after expiry if it was only checked at 60', async ([rate, lower]) => {
  let now = 0
  vi.stubGlobal('performance', { now: () => now })
  const r = bufferedPans(rate, true, true)
  r.handle(clock(1, 0, false))
  r.handle(fragment(0, 121))
  await vi.waitFor(() => expect(r.plans()).toHaveLength(3))
  now = 60_001
  r.handle(clock(2, 0, false))
  await nextTurn()
  expect(r.rates()).toEqual([lower, lower, lower])
  r.fail('stop')
})

it.for([40, 120] as const)('uses full measurements after Auto reduced a 120 check and Keep requests %i', async (rate) => {
  const step = stepAt(120), span = outputsIn(24, 47, 96, step)
  const outputs = Array.from({ length: span.outputs }, (_, i): Reading => {
    const k = i + span.first
    if (!(k % 5)) return [0]
    const counts = [0, 0.3, 0, 0, 0, 0, 0] as const
    return k % 2 ? [counts, [17, 25, 16]] : [counts]
  })
  const checked: Shot = { frames: [24, 47], ...span, step, verdict: 'repeat',
    tried: { tracks: [], lead: 0, tau: 0.02, readings: { tau: 5, outputs, changes: [], changes60: [] } } }
  const shot = selectShot(checked, 0, 'auto')!
  expect(shot.step).toEqual(stepAt(60))
  mock.open.mockImplementationOnce(async (_g: unknown, _s: Window, hooks: { decision: (d: Decision) => void }) => ({
    destroy: mock.release, pause: mock.pause, lead: mock.lead, trimSpare: mock.trimSpare,
    scan: async ({ first }: Group) => {
      if (!first) hooks.decision({ first: 24, last: 47, reason: 'moved', checked, shot })
    },
  }))
  const { handle, sent, fail } = setup(undefined, undefined, 120)
  const plan = () => sent.filter(m => m.type === 'plans').at(-1)?.plans[0]
  handle(clock(1, 0, false))
  handle(fragment(0, 97))
  await nextTurn()
  expect(plan()?.outputs).toBe(60)
  handle({ type: 'picture-rate', pictureRate: 60 })
  handle({ ...clock(2, 0, false), mode: 'keep' })
  await nextTurn()
  expect(plan()?.outputs).toBe(60)
  handle({ type: 'picture-rate', pictureRate: rate })
  await nextTurn()
  expect(plan()).toMatchObject({ outputs: rate, effectivePictureRate: rate })
  handle(clock(3, 0, false))
  await nextTurn()
  expect(plan()?.outputs).toBe(rate === 120 ? 60 : 30)
  expect(mock.recheck).not.toHaveBeenCalled()
  fail('stop')
})

it('gives a shot fewer pictures only while the computer is too slow', async () => {
  let now = 0
  vi.stubGlobal('performance', { now: () => now })
  mock.open.mockImplementationOnce(async (_g: unknown, s: Window, hooks: { decision: (d: Decision) => void }) => ({
    destroy: mock.release, pause: mock.pause, lead: mock.lead,
    scan: async () => {
      s.slowUntil[120] = 60_000
      const step = checkedAt(stepAt(s.pictureRate))
      for (const [i, at] of [0, 59_999, 60_000].entries()) {
        const first = 24 * i, last = first + 23
        now = at
        hooks.decision({ first, last, reason: 'moved', shot: { frames: [first, last], verdict: 'moved', ...outputsIn(first, last, Infinity, step), step, moved: { tracks: [], lead: 0, tau: 0.02 } } })
      }
    },
  }))
  const { handle, sent } = setup(undefined, undefined, 120)
  handle(clock(1, 0, false))
  handle(fragment(0, 73))
  const plans = () => sent.filter((m) => m.type === 'plans').at(-1)?.plans.map((p) => p.outputs)
  await vi.waitFor(() => expect(plans()).toHaveLength(3))
  expect(plans()).toEqual([59, 60, 120])
  expect(sent.filter((m) => m.type === 'shot').map((m) => m.outputs)).toEqual([59, 60, 120])
})

it.for(['holds', 'errors'] as const)('checks retained %s in both the shot event and playback at 30 pictures a second', async (kind) => {
  const step = stepAt(60), span = { frames: [0, 23] as [number, number], ...outputsIn(0, 23, 24, step), step }
  const times = instantsOf(0, span.first, span.outputs, step)
  const retained = times.flatMap((t, k) => k % 2 === 0 && !Number.isInteger(t) ? [k] : [])
  const flags = kind === 'holds' ? retained.slice(0, 13) : []
  const readings = times.map((t, k): Reading => Number.isInteger(t) ? [0] : [
    [kind === 'errors' && retained.includes(k) ? 0.018 : 0, 0.3, 0, 0, 0, 0, 0],
    flags.includes(k) ? [17, 25, 16] : 0,
  ])
  const moved = { tracks: [], lead: 0, tau: 0.02, held: flags.map((k) => ({ k, t: times[k]!, why: 'edge' })) }
  mock.open.mockImplementationOnce(async (_g: unknown, _s: Window, hooks: { decision: (d: Decision) => void }) => ({
    destroy: mock.release, pause: mock.pause, lead: mock.lead,
    scan: async ({ first }: Group) => {
      if (first) return
      hooks.decision({ first: 0, last: 23, reason: 'moved', pictureRate: 30, shot: { ...span, verdict: 'moved', moved },
        checked: { ...span, verdict: 'moved', moved: { ...moved, readings: { tau: 5, outputs: readings, changes: [] } } } })
    },
  }))
  const { handle, sent } = setup(undefined, undefined, 30)
  handle(clock(1, 0, false))
  handle(fragment(0, 73))
  const reason = kind === 'holds' ? '13 of its 24' : 'made up 1.80%'
  await vi.waitFor(() => expect(sent.some((m) => m.type === 'plans')).toBe(true))
  expect(sent.find((m) => m.type === 'shot')).toMatchObject({ converted: false, reason: expect.stringContaining(reason) })
  expect(sent.filter((m) => m.type === 'plans').at(-1)?.plans).toEqual([])
  handle({ ...clock(2, 0, false), mode: 'keep' })
  await vi.waitFor(() => expect(sent.filter((m) => m.type === 'plans').at(-1)?.plans).toHaveLength(1))
})

it.for([[30, 12], [36, 14], [40, 12], [48, 13], [60, 12], [120, 12]] as const)('decides a shot for Strict, Keep and checks of one\'s own by its own readings, %i pictures a second', async ([pictures, bad]) => {
  const { outputs } = outputsIn(0, 23, Infinity, stepAt(pictures))
  mock.open.mockImplementationOnce(async (_g: unknown, s: Window, hooks: { decision: (d: Decision) => void }) => ({
    destroy: mock.release, pause: mock.pause, lead: mock.lead,
    scan: async ({ first }: Group) => {
      if (first) return
      const step = checkedAt(stepAt(s.pictureRate)), span = { frames: [0, 23] as [number, number], ...outputsIn(0, 23, Infinity, step), step }
      const times = instantsOf(0, span.first, span.outputs, step)
      // The rate shows this output of its checks, which has a defect at the edge.
      const readings = times.map((t, k): Reading => Number.isInteger(t) ? [0] : k === bad ? [[0, 0.3, 0, 0, 0, 0, 0], [17, 25, 16]] : [[0, 0.3, 0, 0, 0, 0, 0]])
      const moved = { tracks: [], lead: 0, tau: 0.02, held: [{ k: bad, t: times[bad]!, why: 'edge' }] }
      hooks.decision({ first: 0, last: 23, reason: 'moved', shot: { ...span, verdict: 'moved', moved },
        checked: { ...span, verdict: 'moved', moved: { ...moved, readings: { tau: 5, outputs: readings, changes: [] } } } })
    },
  }))
  const { handle, sent } = setup(undefined, undefined, pictures)
  handle(clock(1, 0, false))
  handle(fragment(0, 73))
  const held = bad * checkedAt(stepAt(pictures))[0] / stepAt(pictures)[0]
  let epoch = 1
  for (const [mode, plans] of [
    ['auto', [[outputs, [held]]]], ['keep', [[outputs, []]]], [{}, [[outputs, [held]]]], [{ edgeDepth: 17 }, [[outputs, []]]], ['strict', []],
  ] as [Clock['mode'], unknown[]][]) {
    handle({ ...clock(++epoch, 0, false), mode })
    await vi.waitFor(() => expect(sent.filter((m) => m.type === 'plans').at(-1)?.revision).toBe(epoch))
    expect(sent.filter((m) => m.type === 'plans').at(-1)?.plans.map((p) => [p.outputs, p.heldOutputs]), JSON.stringify(mode)).toEqual(plans)
  }
})

// Two costly pictures in a row, as where a new drawing has to be prepared, then three cheap ones: 31 ms for the 42 of a drawing.
let next = 0
const uneven = () => [14, 14, 1, 1, 1][next++ % 5]!
it.for([
  { why: 'a fast computer', pictures: 120, ms: () => 3, all: 960 },
  { why: 'one that is just fast enough', pictures: 120, ms: () => 7.5, all: 960 },
  { why: 'a stall of a fifth of a second', pictures: 120, ms: (at: number) => at > 3 && at < 3.05 ? 200 : 4, all: 960 },
  { why: 'the same with pictures of uneven cost', pictures: 120, ms: (at: number) => at > 3 && at < 3.02 ? 200 : uneven(), all: 960 },
  { why: '60 on a slow computer', pictures: 60, ms: () => 18, all: 480 },
  { why: '48 on a slow computer', pictures: 48, ms: () => 23, all: 384 },
  { why: '36 on a slow computer', pictures: 36, ms: () => 30, all: 288 },
  { why: '30 on a slow computer', pictures: 30, ms: () => 36, all: 240 },
] as const)('keeps the pictures a viewer asked for ($why)', async ({ pictures, ms, all }) => {
  expect((await drawnIn(ms, pictures)).sizes).toEqual([all])
})

it('keeps a late pan on screen through a stall while filling the longer buffer', async () => {
  const primed = Promise.withResolvers<void>()
  const pictures = Array.from({ length: 25 }, () => Promise.withResolvers<void>())
  let count = 0
  mock.prime.mockReturnValueOnce(primed.promise)
  eightSecondPan(() => pictures[count++]?.promise)
  const { client, canvas, tick } = await playback(2.68, 1, 500)
  const changes: number[] = []
  let visible = false
  for (let frame = 0; frame <= 120; frame++) {
    // A slow start, then 24 pictures in 240 ms and a 270 ms interruption.
    if (frame === 16) primed.resolve()
    if (frame >= 17 && frame <= 40) pictures[frame - 17]!.resolve()
    if (frame === 67) {
      expect(count).toBe(25)
      expect(client.stats().received).toBe(24)
      pictures[24]!.resolve()
    }
    await tick(frame, 100)
    if (visible === canvas.hidden) changes.push(frame)
    visible = !canvas.hidden
  }
  expect(changes[0]).toBeLessThan(40)
  expect(changes).toHaveLength(1)
  expect(client.stats().visible).toBe(true)
  client.destroy()
})

it.for(['section', 'UHD'])('covers a 315 ms GPU wait at the default buffer target (%s)', async (kind) => {
  if (kind === 'UHD') mock.size = { codedWidth: 3840, codedHeight: 2160 }
  const blocked = Promise.withResolvers<void>()
  const hz = 200
  let frame = 0, stopped = -1
  eightSecondPan((k) => {
    if (k !== 300) return
    stopped = frame
    return blocked.promise
  }, kind === 'section')
  const { client, canvas, tick } = await playback(0, 1, 300)
  let entries = 0, visible = false, peak = 0
  for (; frame < 7 * hz; frame++) {
    if (stopped >= 0 && frame === stopped + 63) blocked.resolve()
    await tick(frame, hz)
    if (!visible && !canvas.hidden) entries++
    visible = !canvas.hidden
    peak = Math.max(peak, client.stats().queued)
  }
  expect(stopped).toBeGreaterThan(4 * hz)
  expect(entries).toBe(1)
  expect(client.stats()).toMatchObject({ bufferMs: 300, visible: true, discarded: 0 })
  expect(peak).toBeLessThanOrEqual(20)
  client.destroy()
})

it.for([300, 534])('keeps a retained 1080p pan visible during a 280 ms wait at output %i', async blockedAt => {
  mock.size = { codedWidth: 1920, codedHeight: 1080 }
  const blocked = Promise.withResolvers<void>()
  let frame = 0, stopped = -1, entries = 0, ahead = 0, visible = false
  eightSecondPan(k => {
    if (k === blockedAt) {
      stopped = frame
      return blocked.promise
    }
  }, false, [], [[48, 215]], () => ({ pictures: vi.fn() as unknown as Pictures, release: vi.fn(), whole: true }))
  const { client, canvas, sent, shown, tick } = await playback(0, 1, 250)
  try {
    for (; frame <= 1820; frame++) {
      if (stopped >= 0 && frame === stopped + 56) blocked.resolve()
      await tick(frame, 200)
      if (!visible && !canvas.hidden) entries++
      visible = !canvas.hidden
      if (stopped < 0 || frame >= stopped + 56) ahead = Math.max(ahead, mock.draw.mock.calls.length - sent.length)
    }
    expect(stopped).toBeGreaterThan(0)
    expect(entries).toBe(1)
    expect(client.stats()).toMatchObject({ discarded: 0, expired: 0 })
    expect(sent).toHaveLength(420)
    expect(shown).toEqual(Array.from({ length: 420 }, (_, i) => 119 + i))
    expect(sent.at(-1)!.to).toBeCloseTo(9, 5)
    expect(sent.every(p => p.early + p.from - p.at <= 0.250001)).toBe(true)
    expect(ahead).toBeGreaterThan(0)
    expect(ahead).toBeLessThanOrEqual(5)
  } finally { blocked.resolve(); client.destroy() }
})

it.for(['partial', 'seek', 'close', 'pause'])('limits the reserve to a whole, joined and active pan (%s)', async why => {
  const release = vi.fn(), later = vi.fn()
  let claims = 0
  eightSecondPan(undefined, false, [], [[24, 95], [96, 167]], () =>
    ({ pictures: vi.fn() as unknown as Pictures, release: claims++ ? later : release, whole: why !== 'partial' }))
  const { handle, frames, fail } = setup()
  handle({ ...clock(1, 0.72), bufferMs: 250 })
  handle(fragment(0, 240))
  handle({ type: 'end' })
  await nextTurn()
  expect(mock.draw).not.toHaveBeenCalled()
  const made: ReturnType<typeof vi.fn>[] = []
  mock.draw.mockImplementation(async (k: number) => {
    const close = vi.fn()
    made.push(close)
    return { ...painted(k), image: { k, close } }
  })
  // Keep both ends of the reserve off the rounded drawing boundary.
  handle({ ...clock(1, 1.251), bufferMs: 250, joined: 24 })
  await nextTurn()
  expect(frames().length).toBeGreaterThan(0)
  const kept = made.slice(frames().length)
  expect(kept.length).toBe(why === 'partial' ? 0 : 5)
  const before = frames().length
  if (why === 'close') fail('closed')
  else handle({ ...clock(why === 'seek' ? 2 : 1, why === 'seek' ? 9.5 : 1.251, false), paused: true, bufferMs: 250 })
  await nextTurn()
  for (const close of kept) expect(close).toHaveBeenCalledOnce()
  expect(frames()).toHaveLength(before)
  if (why !== 'close') fail('closed')
  expect(release).toHaveBeenCalledOnce()
  expect(mock.close).toHaveBeenCalledBefore(release)
  expect(later).toHaveBeenCalledOnce()
  expect(mock.close).toHaveBeenCalledBefore(later)
})

it.for([300, 500])('plays queued pictures during a 400 ms draw stall after resizing to %i ms', async (ms) => {
  const blocked = Promise.withResolvers<void>()
  const hz = 120
  let frame = 0, stopped = -1
  eightSecondPan((k) => {
    if (k !== 300) return
    stopped = frame
    return blocked.promise
  })
  const { client, canvas, tick } = await playback(0, 1, 100)
  let visible = false, entries = 0
  let before: ReturnType<typeof client.stats> | undefined
  for (; frame < 9 * hz; frame++) {
    if (frame === 2 * hz) client.setBufferMs(ms)
    if (stopped >= 0 && frame === stopped + 48) {
      const during = client.stats()
      expect(during.received).toBe(before!.received)
      expect(during.shown).toBeGreaterThan(before!.shown)
      expect(during.visible).toBe(ms === 500)
      expect(during.queued > 0).toBe(ms === 500)
      blocked.resolve()
    }
    await tick(frame, hz)
    if (frame === stopped) before = client.stats()
    if (!visible && !canvas.hidden) entries++
    visible = !canvas.hidden
  }
  expect(stopped).toBeGreaterThan(2 * hz)
  expect(entries).toBe(ms === 500 ? 1 : 2)
  expect(client.stats()).toMatchObject({ bufferMs: ms, runs: 1, visible: true })
  client.destroy()
})

const recheckedPair = (pictures: PictureRate, first = 24, last = 215) => {
  const step = checkedAt(stepAt(pictures))
  const checked = (a: number, b: number): Shot => {
    const span = outputsIn(a, b, 240, step)
    const outputs = Array.from({ length: span.outputs }, (_, i): Reading =>
      [(i + span.first) % 5 ? [0, 0.3, 0, 0, 0, 0, 0] : 0])
    return { frames: [a, b], ...span, step, verdict: 'moved',
      moved: { tracks: [], lead: 0, tau: 0.02, readings: { tau: 5, outputs, changes: [], changes60: [] } } }
  }
  const earlier = checked(first, 29), later = checked(30, last)
  const [opening, rest] = [[first, 29], [30, last]].map(([a, b]) => outputsIn(a!, b!, 240, stepAt(pictures)))
  const pending = Promise.withResolvers<Shot>()
  mock.recheck.mockReturnValue(pending.promise)
  const announce = ({ decision }: { decision: (d: Decision) => void }) => {
    const reason = 'independent motion', share = 0.03
    const linked = { tracks: [], lead: 0, tau: 0.02, kind: { native: true, format: 'I420', matrix: 'bt709' } as const }
    decision({ first, last: 29, reason, deferred: { span: earlier, linked, share, reason } })
    decision({ first: 30, last, reason: 'moved', checked: later, shot: later })
  }
  return { earlier, pending, opening, rest, announce }
}

it.for([
  { rate: 120, large: false, first: 24, last: 215, time: 0.77, ms: 500, drawMs: 18, prefix: [148, 149, 150] },
  { rate: 120, large: true, first: 24, last: 215, time: 0.77, ms: 500, drawMs: 18, prefix: [148, 149, 150] },
  { rate: 120, large: false, first: 24, last: 30, time: 0.8, ms: 500, drawMs: 18, prefix: [148, 149, 150, 151, 152] },
  { rate: 40, large: false, first: 18, last: 215, time: 0.42, ms: 1000, drawMs: 36, prefix: [150, 153, 156, 159, 162, 165, 168] },
] as const)('retains the interrupted grid at $rate through drawing $last after an earlier shot slows down, large $large', async ({
  rate, large, first, last, time, ms, drawMs, prefix,
}) => {
  if (large) mock.size = { codedWidth: 3840, codedHeight: 2160 }
  let now = 0
  vi.stubGlobal('performance', { now: () => now })
  const { pending, earlier, announce } = recheckedPair(rate, first, last)
  mock.open.mockImplementationOnce(async (_g: unknown, _s: Window, hooks: { decision: (d: Decision) => void }) => ({
    destroy: mock.release, pause: mock.pause, lead: mock.lead,
    scan: async ({ first }: Group) => { if (!first) announce(hooks) },
  }))
  const { handle, frames, sent, fail } = setup(undefined, undefined, rate)
  const tick = (time: number) => handle({ ...clock(2, time), mode: 'keep', bufferMs: ms })
  handle(clock(1, time, false))
  handle(fragment(0, 240))
  handle({ type: 'end' })
  await nextTurn()
  mock.draw.mockImplementation(async (k: number) => {
    if (painting!.shot.frames[0] === first) now += drawMs
    return { ...painted(k), image: { k, close: vi.fn() } }
  })
  mock.resume.mockImplementation((shot: PlaybackShot) => { painting!.shot = shot; return 0 })
  const later = () => frames().filter(p => p.join.shot === 30)
  // Compare sample instants in fifths of a source drawing across both rates.
  const index = (p: Picture) => (p.image as unknown as { k: number }).k * 120 / (p.pictureRate ?? 60)
  tick(time)
  await nextTurn()
  expect(later().map(index)).toEqual(prefix)
  expect(mock.recheck).toHaveBeenCalledOnce()
  pending.resolve(earlier)
  await nextTurn()
  expect(mock.resume).toHaveBeenCalledOnce()
  tick(time)
  await nextTurn()
  tick(time + 0.13)
  await nextTurn()
  const pictures = later()
  if (last === 30) expect(pictures).toHaveLength(prefix.length)
  else expect(pictures.length).toBeGreaterThan(prefix.length)
  expect(pictures.map(index)).toEqual(Array.from({ length: pictures.length }, (_, i) => prefix[0] + i * (120 / rate)))
  expect(pictures.every((p, i) => !i || p.from === pictures[i - 1]!.to)).toBe(true)
  expect(pictures.every(p => p.pictureRate === rate)).toBe(true)
  const plans = sent.filter(m => m.type === 'plans').at(-1)!.plans
  expect(plans.map(p => p.effectivePictureRate ?? 60)).toEqual([rate === 120 ? 60 : 30, rate])
  fail('stop')
})

it.for([
  { ms: 500, restart: false, large: false, pictures: 60 },
  { ms: 500, restart: false, large: false, pictures: 40 },
  { ms: 1000, restart: false, large: false, pictures: 60 },
  { ms: 1000, restart: true, large: false, pictures: 60 },
  { ms: 500, restart: false, large: true, pictures: 60 },
] as const)('orders a rechecked pan before a queued shot at $ms ms and $pictures pictures a second, restarting: $restart, large: $large', async ({ ms, restart, large, pictures }) => {
  if (large) mock.size = { codedWidth: 3840, codedHeight: 2160 }
  const { earlier, pending, opening, rest, announce } = recheckedPair(pictures)
  mock.open.mockImplementationOnce(async (_g: unknown, _s: Window, hooks: { decision: (d: Decision) => void }) => ({
    destroy: mock.release, pause: mock.pause, lead: mock.lead,
    scan: async (group: Group) => {
      if (group.first) return
      announce(hooks)
      mock.draw.mockImplementation(async (k: number) => ({ ...painted(k), image: { k, close: vi.fn() } }))
    },
  }))
  const { client, shown, tick } = await playback(0, 1, 300, { pictureRate: pictures })
  await tick(80, 120)
  client.setMode('keep')
  client.setBufferMs(ms)
  for (let i = 81; i <= 102; i++) await tick(i, 120)
  expect(mock.draw.mock.calls[0]![0]).toBe(rest!.first)
  expect(client.stats().queued).toBeGreaterThan(0)
  const prepared = mock.draw.mock.results.slice(client.stats().received)
  expect(prepared).toHaveLength(large ? 5 : 0)
  if (restart) client.setBufferMs(100)
  pending.resolve(earlier)
  await nextTurn()
  // The later shot has been interrupted. A new selection discards its
  // queued prefix, so the next epoch must start it again from the cut.
  const discarded = restart ? client.stats().queued : 0
  if (restart) client.setMode({ independentPercent: 4 })
  for (let i = 103; i <= 1080; i++) await tick(i, 120)
  const total = opening!.outputs + rest!.outputs
  expect(shown).toEqual(Array.from({ length: total }, (_, k) => opening!.first + k))
  expect(client.stats()).toMatchObject({ received: total + discarded, expired: 0, discarded })
  // The worker closes and redraws only the unsent part of the later pan.
  for (const { value } of prepared) expect((await value).image.close).toHaveBeenCalledOnce()
  expect(mock.draw).toHaveBeenCalledTimes(total + discarded + prepared.length)
  client.destroy()
})

it.for(['light', 'sphinx30'] as const)('joins the running pan on its timestamp even when the first whole picture uses %s', async (motionBlur) => {
  eightSecondPan()
  const { client, canvas, sent, shown, tick } = await playback(2.68, 1, 300, { motionBlur })
  try {
    for (let i = 0; i < 90; i++) await tick(i, 60)
    const entries = sent.filter((m) => m.join.pts !== null)
    expect(entries.length).toBeGreaterThan(4)
    expect(entries.every((m) => (m.image as unknown as { smeared: boolean }).smeared && !m.join.unmoved)).toBe(true)
    expect(shown.length).toBeGreaterThan(60)
    expect(canvas.hidden).toBe(false)
  } finally { client.destroy() }
})

it('requests a sharp entry with a fresh presentation and a stale video clock', async () => {
  eightSecondPan()
  const { client, canvas, shown, sent, tick } = await playback(2.68, 1, 300, { motionBlur: 'sphinx30', untimed: 'stale' })
  try {
    for (let i = 0; i < 120; i++) await tick(i, 60)
    expect(canvas.hidden).toBe(false)
    expect(shown.length).toBeGreaterThan(60)
    expect(sent.some((x) => x.join.pts != null && !(x.image as unknown as { smeared: boolean }).smeared)).toBe(true)
    expect((sent.at(-1)!.image as unknown as { smeared: boolean }).smeared).toBe(true)
  } finally { client.destroy() }
})

it('draws with the motion blur of the moment, and plays out what it drew before', async () => {
  eightSecondPan()
  const { client, shown, tick } = await playback(0, 1, 300)
  const drawn = () => mock.draw.mock.calls.length
  const changes: number[] = []
  for (let i = 0; i < 540; i++) {
    if (i === 180 || i === 300 || i === 400) {
      changes.push(drawn())
      expect(client.stats().queued).toBeGreaterThan(10)
      client.setMotionBlur(i === 180 ? 'light' : i === 300 ? 'sphinx30' : 'off')
    }
    await tick(i, 60)
  }
  const [onLight, onSphinx, off] = changes as [number, number, number]
  const blurs = mock.draw.mock.calls.map(([, , blur]) => blur)
  expect(blurs).toEqual([
    ...Array(onLight).fill('off'),
    ...Array(onSphinx - onLight).fill('light'),
    ...Array(off - onSphinx).fill('sphinx30'),
    ...Array(drawn() - off).fill('off'),
  ])
  expect(onSphinx - onLight).toBeGreaterThan(80)
  expect(off - onSphinx).toBeGreaterThan(70)
  expect(shown).toEqual(Array.from({ length: 480 }, (_, i) => 59 + i))
  expect(client.stats()).toMatchObject({ runs: 1, motionBlur: 'off', discarded: 0, expired: 0 })
  client.destroy()
})

it.for([[0, false], [2, false], [0, true]] as const)(
  'draws without motion blur until the page has joined where only the pixels tell the drawing (from %d s, a gap: %s)', async ([from, gap]) => {
    eightSecondPan()
    // after the gap a second of smeared pictures is on its way, too many to compare each in vain
    const { client, canvas, shown, tick } = await playback(from, 1, gap ? 1000 : 300, { gap, motionBlur: 'sphinx30', untimed: true })
    const entered: number[] = []
    let hidden = true
    for (let i = 0; from + i / 60 < 8.9; i++) {
      await tick(i, 60)
      if (hidden && !canvas.hidden) entered.push(shown.at(-1)!)
      hidden = canvas.hidden
    }
    expect(entered).toHaveLength(gap ? 2 : 1)
    // sharp from shortly before each entry until the worker hears of it, and smeared from then on
    const sharp = mock.draw.mock.calls.filter(([, , blur]) => blur === 'off').map(([k]) => k as number)
    const runs = sharp.filter((k, i) => k !== sharp[i - 1]! + 1).map((k) => [k, sharp.filter((x) => x >= k && x < k + 40).length] as const)
    expect(runs).toHaveLength(entered.length)
    runs.forEach(([first, count], i) => {
      expect(entered[i]).toBeGreaterThanOrEqual(first)
      expect(entered[i]).toBeLessThan(first + count)
    })
    expect(sharp.length).toBeLessThan(40 * runs.length)
    expect(shown.length).toBeGreaterThan(330)
    client.destroy()
  })

it('goes from one pan straight into the next where only the pixels tell the drawing', async () => {
  eightSecondPan(undefined, false, [], [[24, 119], [120, 215]])
  const { client, canvas, shown, tick } = await playback(0, 1, 300, { motionBlur: 'light', untimed: true })
  const hidden: number[] = []
  for (let i = 0; i < 530; i++) {
    await tick(i, 60)
    if (shown.length && canvas.hidden) hidden.push(i)
  }
  expect(hidden).toEqual([])
  // The video can show the second pan's first drawing before the clock reaches the cut, and then only a sharp picture tells it.
  const blurs = new Map(mock.draw.mock.calls.map(([k, , blur]) => [k, blur]))
  expect([298, 299, 300, 340].map((k) => blurs.get(k))).toEqual(['light', 'off', 'off', 'light'])
  client.destroy()
})

it('keeps the whole drawing sharp beside a disputed tail even when motion blur is active', async () => {
  const ready = planCores(5, false, 1)
  ready.resolve()
  const { client, tick } = await playback(0, 1, 300, { motionBlur: 'sphinx30' })
  try {
    for (let i = 0; i <= 105; i++) await tick(i, 60)
    const blurOf = new Map(mock.draw.mock.calls.map(([k, , blur]) => [k, blur]))
    expect(blurOf.get(95)).toBe('sphinx30')
    expect(blurOf.get(98)).toBe('off')
    expect(blurOf.get(100)).toBe('off')
  } finally {
    client.destroy()
  }
})

it('transfers ownership of each picture ahead of playback, including source copies', async () => {
  const pictures: { image: ImageBitmap, transfer?: Transferable[], sourceOnly?: boolean }[] = []
  const { handle } = session((m, transfer) => {
    if (m.type === 'picture') pictures.push({ image: m.image, transfer, sourceOnly: m.sourceOnly })
  })
  mock.draw.mockImplementation(async (k: number) => ({
    from: k / 60, to: (k + 1) / 60, at: k / 60, until: (k + 1) / 60, notBefore: 0, image: { close: vi.fn() }, sourceOnly: k === 7,
  }))
  handle(start)
  handle(clock(1, 0))
  handle(fragment(0, 73))
  await vi.waitFor(() => expect(pictures.length).toBeGreaterThan(14))
  expect(pictures.length).toBeLessThanOrEqual(20)
  expect(pictures.some((p) => p.sourceOnly)).toBe(true)
  for (const { image, transfer } of pictures) {
    expect(transfer).toHaveLength(1)
    expect(transfer![0]).toBe(image)
  }
})

it.for([0.5, 1, 2])('buffers a joined pan at %sx without extending an unconfirmed entry', async (rate) => {
  const { handle, frames } = setup()
  const at = 0.1
  handle({ ...clock(1, 0), rate, bufferMs: 450 })
  handle(fragment(0, 73))
  await vi.waitFor(() => expect(frames().length).toBeGreaterThan(7))
  expect(frames().at(-1)!.from).toBeLessThanOrEqual(0.3 * Math.min(1, rate))
  handle({ ...clock(1, at), joined: 0, rate, bufferMs: 450 })
  const target = at + 0.45 * Math.min(1, rate)
  await vi.waitFor(() => expect(frames().at(-1)!.to).toBeGreaterThanOrEqual(target - 0.01))
  const sent = frames()
  expect(sent.at(-1)!.from).toBeLessThanOrEqual(target + 0.01)
  expect(sent.filter((p) => p.to > at).length).toBeLessThan(32)
  expect(sent.every((p, i) => !i || sent[i - 1]!.to === p.from)).toBe(true)
  handle({ ...clock(2, at, false), rate })
  await vi.waitFor(() => expect(mock.close).toHaveBeenCalled())
  expect(frames()).toHaveLength(sent.length)
})

it('stops drawing ahead on a decrease and fills the new target as playback advances', async () => {
  const { handle, frames } = setup()
  const advance = (time: number, bufferMs: number) => handle({ ...clock(1, time), joined: 0, bufferMs })
  advance(0, 600)
  handle(fragment(0, 73))
  await vi.waitFor(() => expect(frames().at(-1)!.to).toBeGreaterThan(0.59))
  const first = frames().length
  advance(0.1, 100)
  await new Promise((resolve) => setTimeout(resolve, 0))
  expect(frames()).toHaveLength(first)
  advance(0.55, 100)
  await vi.waitFor(() => expect(frames().length).toBeGreaterThan(first))
  const sent = frames()
  expect(sent.at(-1)!.from).toBeLessThanOrEqual(0.66)
  expect(sent.every((p, i) => !i || sent[i - 1]!.to === p.from)).toBe(true)
  expect(mock.begin).toHaveBeenCalledOnce()
  expect(mock.close).not.toHaveBeenCalled()
})

it.for([12, 24, 31, 32, 49, 72, 95, 96, 120])('probes a closed AVC group of %i without advancing the scan', async (length) => {
  mock.gop = length
  const { handle, sent } = setup()
  const first = Math.max(32, length + 1)
  handle(fragment(0, first - 1))
  await nextTurn()
  expect(mock.native).not.toHaveBeenCalled()
  handle({ ...clock(1, 0, false), background: true })
  handle(fragment(first - 1, 1))
  await nextTurn()
  expect(mock.native).not.toHaveBeenCalled()
  handle(clock(2, 0, false))
  await nextTurn()
  expect(mock.device).toHaveBeenCalledOnce()
  const [probe, start, , options] = mock.native.mock.calls[0]!
  expect(start).toBe(0)
  expect(options.prefix).toBe(length < 96)
  const count = length < 96 ? first : length
  expect(probe.units).toHaveLength(count)
  expect(probe.stamps.at(-1)).toBe(Math.round((count - 1) * 1e6 / 24))
  expect(mock.open.mock.calls[0]![1].offset).toBeUndefined()
  handle(fragment(first, length + 47 - first))
  await nextTurn()
  expect(mock.scan).not.toHaveBeenCalled()
  expect(sent.some(m => m.type === 'shot')).toBe(false)
  handle(fragment(length + 47, 1))
  await vi.waitFor(() => expect(mock.scan).toHaveBeenCalledOnce())
  expect(mock.scan.mock.calls).toEqual([[0, length - 1]])
  expect(mock.native).toHaveBeenCalledOnce()
  expect(mock.device).toHaveBeenCalledOnce()
})

it('can start a short probe on the first retained key after starting hidden', async () => {
  mock.gop = 40
  mock.packet = new Uint8Array(Math.floor(MAX_BYTES / 80))
  const { handle } = setup()
  handle({ ...clock(1, 0, false), background: true })
  handle(fragment(0, 81))
  await nextTurn()
  expect(mock.native).not.toHaveBeenCalled()
  handle(clock(2, 1, false))
  await nextTurn()
  expect(mock.native).toHaveBeenCalledOnce()
  expect(mock.native.mock.calls[0]![0].units).toHaveLength(41)
  expect(mock.native.mock.calls[0]![3].prefix).toBe(true)
  expect(mock.scan).not.toHaveBeenCalled()
  handle({ type: 'give-end', from: 0, to: 0 })
})

it('releases an opening scan waiting for a display draw at playback end', async () => {
  mock.gop = 140
  const { handle } = setup()
  const drawing = Promise.withResolvers<void>()
  mock.prime.mockReturnValueOnce(drawing.promise)
  try {
    handle({ ...clock(1, 0, false), paused: true })
    handle(fragment(0, 165))
    await nextTurn()
    const hooks = mock.open.mock.calls[0]![2]
    hooks.decision({ first: 0, last: 47, reason: 'moved',
      shot: { frames: [0, 47], verdict: 'moved', first: 0, outputs: 119, moved: {
        tracks: [], lead: 0, tau: 0.02, held: [],
      } },
    })
    handle(clock(2, 0.2))
    await nextTurn()
    expect(mock.prime).toHaveBeenCalledOnce()
    const resumed = vi.fn()
    void hooks.yield().then(resumed)
    await nextTurn()
    expect(resumed).not.toHaveBeenCalled()
    handle({ ...clock(3, 8, false), ended: true })
    await nextTurn()
    expect(resumed).toHaveBeenCalledOnce()
  } finally {
    drawing.resolve()
    await nextTurn()
    handle({ type: 'give-end', from: 0, to: 0 })
  }
})

it('does not skip backwards through retained decisions on a slow replay', async () => {
  mock.gop = 61
  const replay: number[] = []
  mock.open.mockImplementation(async (_g, _s, hooks) => ({
    destroy: mock.release, pause: mock.pause, trimSpare: mock.trimSpare,
    lead: () => replay.length === 1 ? { read: 50, pan: 1000 } : undefined,
    scan: async (g: Group, _prepared: unknown, end: number, early?: boolean) => {
      if (hooks.reported) replay.push(g.first)
      if (early) hooks.decision({ first: 0, last: 5, reason: 'still' })
      if (end === 182) hooks.decision({ first: 6, last: 182, reason: 'still' })
      if (end === 244) hooks.decision({ first: 183, last: 244, reason: 'still' })
    },
  }))
  const { handle, sent } = setup()
  const decisions = () => sent.filter(m => m.type === 'plans').at(-1)?.decisions.map(d =>
    [Math.round(d.start * 24), Math.round(d.end * 24), d.reason])
  try {
    handle({ ...clock(1, 0, false), paused: true })
    handle(fragment(0, 105))
    await nextTurn()
    handle(fragment(105, 140))
    await nextTurn()
    expect(decisions()).toEqual([[0, 6, 'still'], [6, 183, 'still']])
    handle({ ...clock(2, 3, false), background: true })
    handle({ type: 'end' })
    handle({ ...clock(3, 11, false), ended: true })
    await nextTurn()
    handle(clock(4, 3))
    await nextTurn()
    expect(decisions()).toEqual([[0, 6, 'still'], [6, 183, 'still'], [183, 245, 'still']])
    expect(replay).toEqual([0, 61, 122, 183])
  } finally { handle({ type: 'give-end', from: 0, to: 0 }) }
})

it('starts the buffered opening when leaving Original without another append', async () => {
  mock.gop = 140
  const { handle } = setup()
  try {
    handle({ ...clock(1, 0, false), paused: true, mode: 'original' })
    handle(fragment(0, 165))
    await nextTurn()
    expect(mock.scan).not.toHaveBeenCalled()
    handle({ ...clock(2, 0, false), paused: true })
    await nextTurn()
    expect(mock.scan.mock.calls).toEqual([[0, 139, true]])
  } finally { handle({ type: 'give-end', from: 0, to: 0 }) }
})

it('keeps the portable decoder for an approved pan on replay of an unfinished scan', async () => {
  const probe = Promise.withResolvers<boolean>()
  mock.native.mockResolvedValueOnce(false).mockReturnValueOnce(probe.promise)
  const { handle, sent } = setup(-10, '/decoder.wasm')
  try {
    handle({ ...clock(1, 0, false), paused: true })
    handle(fragment(0, 73))
    await nextTurn()
    expect(sent).toContainEqual({ type: 'ready', decoder: 'wasm' })
    expect(sent.filter(m => m.type === 'shot')).toHaveLength(1)
    handle({ ...clock(2, 3, false), background: true })
    handle({ type: 'end' })
    handle({ ...clock(3, 3, false), ended: true })
    await nextTurn()
    handle(clock(4, 0))
    await nextTurn()
    expect(mock.begin).toHaveBeenCalledOnce()
    expect(mock.begin.mock.calls[0]![0].planes).toBeTypeOf('function')
    expect(mock.paint.mock.calls[0]![3]).toBe(false)
    expect(mock.native).toHaveBeenCalledOnce()
    expect(mock.portable).toHaveBeenCalledOnce()
    expect(sent.filter(m => m.type === 'original')).toEqual([])
  } finally {
    probe.resolve(false)
    handle({ type: 'give-end', from: 0, to: 0 })
  }
})

it('limits additional opening scans to complete batches of incoming packets', async () => {
  mock.gop = 140
  const { handle, sent } = setup()
  handle({ ...clock(1, 0, false), paused: true })
  handle(fragment(0, 141))
  await nextTurn()
  expect(mock.scan.mock.calls).toEqual([[0, 139, true]])
  for (let n = 141; n < 188; n++) {
    handle(fragment(n, 1))
    await nextTurn()
    expect(mock.scan).toHaveBeenCalledTimes(n === 187 ? 9 : 1 + Math.floor((n - 140) / 6))
  }
  expect(mock.scan.mock.calls.slice(0, -1)).toEqual(Array.from({ length: 8 }, () => [0, 139, true]))
  expect(mock.scan.mock.calls.at(-1)).toEqual([0, 139])
  expect(sent.filter(m => m.type === 'shot')).toHaveLength(1)
})

it.for(['resume', 'playing', 'unpaused', 'large', 'seek', 'no lead', 'end', 'evicted', 'reject'])('only scans a covered initial AVC group during a visible pause (%s)', async what => {
  mock.gop = what === 'no lead' ? 72 : 140
  if (what === 'large') mock.size = { codedWidth: 3840, codedHeight: 2160 }
  if (what === 'evicted') mock.packet = new Uint8Array(Math.floor(MAX_BYTES / 180))
  if (what === 'reject') mock.native.mockResolvedValueOnce(undefined)
  const { handle, sent } = setup(what === 'seek' ? 0 : -10)
  handle({ ...clock(1, 0, what === 'playing'), paused: what !== 'unpaused' && what !== 'playing' })
  handle(fragment(0, mock.gop + 25))
  await nextTurn()
  const early = ['resume', 'end', 'evicted'].includes(what)
  expect(mock.scan.mock.calls).toEqual(early ? [[0, 139, true]] : [])
  expect(sent.some(m => m.type === 'shot')).toBe(false)
  handle(fragment(mock.gop + 25, 2))
  await nextTurn()
  expect(mock.scan).toHaveBeenCalledTimes(Number(early))
  if (what === 'end') handle({ type: 'end' })
  else handle(fragment(mock.gop + 27, 21))
  await nextTurn()
  if (what === 'reject' || what === 'evicted') {
    expect(mock.scan).toHaveBeenCalledTimes(Number(early))
    expect(sent.some(m => m.type === 'shot')).toBe(false)
  } else {
    expect(mock.scan.mock.calls[Number(early)]).toEqual([0, mock.gop - 1])
    expect(sent.filter(m => m.type === 'shot')).toHaveLength(1)
  }
  handle({ type: 'give-end', from: 0, to: 0 })
  if (what === 'end') expect(mock.destroyed).toHaveBeenCalledExactlyOnceWith(1)
})

it.for(['declined', 'error', 'portable', 'unavailable', '96 packets'])('retries a short AVC probe once with normal input (%s)', async (why) => {
  const borrowed = why === '96 packets'
  const length = borrowed ? 72 : 24
  mock.gop = length
  const first = borrowed ? 96 : 32
  if (why === 'error') mock.native.mockRejectedValueOnce(new Error('no picture'))
  else mock.native.mockResolvedValueOnce(undefined)
  const fallback = why === 'portable', unavailable = why === 'unavailable'
  if (fallback || unavailable) mock.native.mockResolvedValueOnce(undefined)
  const { handle, sent } = setup(-10, unavailable ? undefined : '/decoder.wasm')
  handle(fragment(0, first))
  await nextTurn()
  expect(mock.native).toHaveBeenCalledOnce()
  handle(fragment(first, length + 47 - first))
  await nextTurn()
  expect(mock.native).toHaveBeenCalledOnce()
  expect(mock.portable).not.toHaveBeenCalled()
  expect(mock.device).not.toHaveBeenCalled()
  expect(sent.some(m => m.type === 'original' || m.type === 'ready' || m.type === 'shot')).toBe(false)
  handle(fragment(length + 47, 1))
  await nextTurn()
  expect(mock.native.mock.calls.map(([feed, , , options]) => [feed.units.length, options.prefix])).toEqual([
    [first, true], [length + 48, false],
  ])
  expect(mock.portable).toHaveBeenCalledTimes(Number(fallback))
  expect(mock.scan.mock.calls).toEqual(unavailable ? [] : fallback ? [[0, 23], [24, 47]] : [[0, length - 1]])
  expect(sent.some(m => m.type === 'original')).toBe(unavailable)
})

it.for(['large', 'open key', 'open next'])('keeps a short AVC probe off an ineligible feed (%s)', async (why) => {
  if (why === 'large') mock.size = { codedWidth: 3840, codedHeight: 2160 }
  else mock.openKeys = [why === 'open key' ? 0 : 24]
  const { handle } = setup()
  handle(fragment(0, 40))
  await nextTurn()
  expect(mock.native).not.toHaveBeenCalled()
  handle({ type: 'end' })
  await nextTurn()
  expect(mock.native).toHaveBeenCalledOnce()
})

it.for(['support', 'queue'])('does not let a stalled short AVC probe delay the full probe (%s)', async (why) => {
  mock.size = { codedWidth: 8, codedHeight: 8 }
  const { nativeFeed } = await vi.importActual<typeof import('../../src/source/decode.ts')>('../../src/source/decode.ts')
  const support = Promise.withResolvers<{ supported: boolean }>()
  const decoder = { addEventListener: vi.fn(), configure: vi.fn(), decodeQueueSize: 8, state: 'configured', close: vi.fn() }
  decoder.close.mockImplementation(() => { decoder.state = 'closed' })
  vi.stubGlobal('VideoDecoder', Object.assign(function () { return decoder }, { isConfigSupported: () => support.promise }))
  if (why === 'queue') support.resolve({ supported: true })
  mock.native.mockImplementationOnce(nativeFeed)
  const { handle, sent } = setup()
  handle(fragment(0, 32))
  await nextTurn()
  expect(mock.native).toHaveBeenCalledOnce()
  const signal = mock.native.mock.calls[0]![2] as AbortSignal
  handle(fragment(32, 40))
  await nextTurn()
  expect(signal.aborted).toBe(true)
  expect(decoder.close).toHaveBeenCalledTimes(Number(why === 'queue'))
  expect(mock.native).toHaveBeenCalledTimes(2)
  expect(mock.scan).toHaveBeenCalledOnce()
  support.resolve({ supported: true })
  await nextTurn()
  expect(decoder.configure).toHaveBeenCalledTimes(Number(why === 'queue'))
  expect(sent.filter(m => m.type === 'ready')).toHaveLength(1)
  expect(sent.some(m => m.type === 'original')).toBe(false)
})

it.for(['hidden', 'ended', 'complete', 'evicted', 'stopped', 'large', 'queue'])('interrupts a pending native probe and retries only in the foreground (%s)', async (action) => {
  const large = action === 'large'
  const ended = action === 'ended' || action === 'complete'
  mock.size = large ? { codedWidth: 3840, codedHeight: 2160 } : { codedWidth: 720, codedHeight: 480 }
  if (large) mock.portable.mockRejectedValue(new Error('Decoder unavailable'))
  if (action === 'evicted') mock.packet = new Uint8Array(Math.floor(MAX_BYTES / 96))
  const { nativeFeed } = await vi.importActual<typeof import('../../src/source/decode.ts')>('../../src/source/decode.ts')
  const support = Promise.withResolvers<{ supported: boolean }>()
  const decoder = { addEventListener: vi.fn(), configure: vi.fn(), decodeQueueSize: 8, state: 'configured', close: vi.fn() }
  vi.stubGlobal('VideoDecoder', Object.assign(function () { return decoder }, { isConfigSupported: () => support.promise }))
  if (action === 'queue') support.resolve({ supported: true })
  mock.native.mockImplementationOnce(nativeFeed)
  const { handle, sent, fail } = setup(-10, action === 'queue' ? undefined : '/decoder.wasm')
  handle(fragment(0, 73))
  if (action === 'complete') handle({ type: 'end' })
  await nextTurn()
  expect(mock.native).toHaveBeenCalledOnce()
  expect(decoder.configure).toHaveBeenCalledTimes(Number(action === 'queue'))
  const signal = mock.native.mock.calls[0]![2] as AbortSignal
  if (action === 'evicted') handle(fragment(73, 48))
  else if (action === 'stopped') fail('stop')
  else handle({ ...clock(2, 0, false), background: !ended, ended })
  expect(signal.aborted).toBe(true)
  expect(decoder.close).toHaveBeenCalledTimes(Number(action === 'queue'))
  if (action !== 'evicted') {
    await nextTurn()
    expect(mock.native).toHaveBeenCalledOnce()
    expect(mock.device).not.toHaveBeenCalled()
    handle(clock(3, 0, false))
  }
  await nextTurn()
  const stopped = action === 'stopped'
  expect(mock.native).toHaveBeenCalledTimes(stopped ? 1 : 2)
  expect(mock.portable).toHaveBeenCalledTimes(Number(large))
  if (!stopped) {
    expect(mock.native.mock.calls[1]![2].aborted).toBe(false)
    expect(mock.scan.mock.calls[0]?.[0]).toBe(action === 'evicted' ? 48 : 0)
    expect(sent).toContainEqual({ type: 'ready', decoder: 'webcodecs' })
  }
  support.reject(new Error('late failure'))
  await nextTurn()
  expect(sent.filter((m) => m.type === 'original')).toEqual(stopped ? [{ type: 'original', reason: 'stop' }] : [])
})

const startupGpu = async () => {
  const destroy = vi.fn()
  const device = { lost: Promise.withResolvers<void>().promise, addEventListener: vi.fn(), destroy }
  const requestDevice = vi.fn().mockResolvedValue(device)
  const adapter = { features: new Set(['timestamp-query']), limits: {}, info: {}, requestDevice }
  const requestAdapter = vi.fn().mockResolvedValue(adapter)
  vi.stubGlobal('navigator', { gpu: { requestAdapter } })
  mock.device.mockImplementation((await vi.importActual<typeof import('../../src/device.ts')>('../../src/device.ts')).open)
  return { adapter, device, requestAdapter, requestDevice, destroy }
}

it.for(['ready', 'absent', 'failed', 'unsupported', 'portable', 'both failed'])('discovers an adapter during a configured probe and preserves the first failure (%s)', async what => {
  const { requestAdapter, requestDevice, destroy } = await startupGpu()
  const probe = Promise.withResolvers<boolean>()
  const reader = { close: vi.fn(), slide: vi.fn() }
  if (what === 'absent') requestAdapter.mockResolvedValueOnce(null)
  if (['failed', 'unsupported', 'both failed'].includes(what)) requestAdapter.mockRejectedValueOnce(new Error('graphics'))
  mock.native.mockImplementationOnce(async (_feed, _first, _signal, options) => {
    options.configured?.()
    if (!await probe.promise) return false
    options.keep(reader)
    return true
  })
  const { handle, sent } = setup(-10, what === 'portable' || what === 'both failed' ? '/decoder.wasm' : undefined)
  try {
    handle(fragment(0, 73))
    await nextTurn()
    expect(requestAdapter).toHaveBeenCalledExactlyOnceWith({})
    expect(requestDevice).not.toHaveBeenCalled()
    expect(sent.some(m => m.type === 'ready' || m.type === 'original')).toBe(false)
    probe.resolve(!['unsupported', 'portable', 'both failed'].includes(what))
    await nextTurn()
    const works = !['failed', 'unsupported', 'both failed'].includes(what)
    expect(requestAdapter).toHaveBeenCalledTimes(what === 'absent' ? 2 : 1)
    expect(requestDevice).toHaveBeenCalledTimes(Number(works))
    if (works) expect(sent).toContainEqual({ type: 'ready', decoder: what === 'portable' ? 'wasm' : 'webcodecs' })
    else expect(sent.filter(m => m.type === 'original').map(m => m.reason)).toEqual([what !== 'unsupported' ? 'graphics' :
      'The original colour planes are unavailable. This video needs the optional decoder.'])
    handle({ type: 'give-end', from: 0, to: 0 })
    expect(destroy).toHaveBeenCalledTimes(Number(works))
  } finally { probe.resolve(false) }
})

it.for(['hide', 'retry', 'end', 'close', 'evict'])('releases the verified probe when a pending adapter outlives the group (%s)', async what => {
  if (what === 'evict') mock.packet = new Uint8Array(Math.floor(MAX_BYTES / 96))
  const { requestAdapter, requestDevice, adapter } = await startupGpu()
  const pending = Promise.withResolvers<typeof adapter>()
  if (what === 'retry') requestAdapter.mockResolvedValueOnce(null)
  requestAdapter.mockReturnValueOnce(pending.promise)
  const reader = { close: vi.fn(), slide: vi.fn() }
  mock.native.mockImplementationOnce(async (_feed, _first, _signal, options) => {
    options.configured?.()
    options.keep(reader)
    return true
  })
  const { handle, sent } = setup()
  handle(fragment(0, 73))
  await nextTurn()
  const attempts = what === 'retry' ? 2 : 1
  expect(requestAdapter).toHaveBeenCalledTimes(attempts)
  if (what === 'close') handle({ type: 'give-end', from: 0, to: 0 })
  else if (what === 'evict') handle(fragment(73, 48))
  else handle({ ...clock(2, 0, false), background: what === 'hide' || what === 'retry', ended: what === 'end' })
  expect(reader.close).toHaveBeenCalledOnce()
  await nextTurn()
  expect(requestDevice).toHaveBeenCalledTimes(Number(what === 'evict'))
  if (what === 'hide' || what === 'retry' || what === 'end') {
    handle(clock(3, 0, false))
    await nextTurn()
  }
  const reopened = Number(what !== 'close')
  expect(requestAdapter).toHaveBeenCalledTimes(attempts + reopened)
  expect(requestDevice).toHaveBeenCalledTimes(reopened)
  expect(sent.filter(m => m.type === 'ready')).toHaveLength(reopened)
  pending.resolve(adapter)
  await nextTurn()
  expect(requestAdapter).toHaveBeenCalledTimes(attempts + reopened)
  expect(requestDevice).toHaveBeenCalledTimes(reopened)
  expect(sent.filter(m => m.type === 'ready')).toHaveLength(reopened)
  expect(reader.close).toHaveBeenCalledOnce()
  expect(sent.some(m => m.type === 'original')).toBe(false)
  handle({ type: 'give-end', from: 0, to: 0 })
})

it.for(['end', 'evict', 'hide', 'close', 'discovery'])('retires the fast scanner during a pending texture probe (%s)', async action => {
  mock.fast = true
  if (action === 'evict') mock.packet = new Uint8Array(Math.floor(MAX_BYTES / 96))
  if (action === 'discovery') {
    await startupGpu()
    mock.native.mockImplementationOnce(async (_feed, _first, _signal, options) => {
      options.configured()
      return true
    })
  }
  const probe = Promise.withResolvers<void>()
  const open = mock.open.getMockImplementation()!
  mock.open.mockImplementationOnce(async (...args) => {
    const signal = args[2].signal as AbortSignal | undefined
    await (signal ? untilAbort(signal)(probe.promise) : probe.promise)
    return open(...args)
  })
  const { handle, sent } = setup()
  try {
    handle(fragment(0, 73))
    await nextTurn()
    expect(mock.open).toHaveBeenCalledOnce()
    if (action === 'evict') handle(fragment(73, 48))
    else if (action === 'close') handle({ type: 'give-end', from: 0, to: 0 })
    else handle({ ...clock(2, 0, false), background: action === 'hide', ended: action !== 'hide' })
    await nextTurn()
    expect(mock.open.mock.calls[0]![2].signal?.aborted).toBe(true)
    if (action !== 'discovery') expect(mock.destroyed).toHaveBeenCalledWith(1)
    if (action !== 'close' && action !== 'evict') handle(clock(3, 0, false))
    await nextTurn()
    const replay = Number(action !== 'close')
    expect(mock.open).toHaveBeenCalledTimes(1 + replay)
    expect(sent.filter(m => m.type === 'ready')).toHaveLength(replay)
    if (replay) expect(mock.scan.mock.calls[0]?.[0]).toBe(action === 'evict' ? 48 : 0)
    probe.reject(new Error('late failure'))
    await nextTurn()
    expect(sent.filter(m => m.type === 'ready')).toHaveLength(replay)
    expect(sent.some(m => m.type === 'original')).toBe(false)
  } finally {
    probe.resolve()
    handle({ type: 'give-end', from: 0, to: 0 })
  }
})

it.for(['evict', 'hide', 'reject'])('keeps fallback but binds each new adapter lookup to a closed group (%s)', async phase => {
  mock.gop = 96
  mock.packet = new Uint8Array(Math.floor(MAX_BYTES / 100))
  const { requestAdapter, requestDevice, adapter } = await startupGpu()
  const first = Promise.withResolvers<typeof adapter>()
  const later = Promise.withResolvers<typeof adapter>()
  requestAdapter.mockReturnValueOnce(first.promise).mockReturnValueOnce(later.promise)
  mock.native.mockImplementationOnce(async (_feed, _first, _signal, options) => {
    options.configured()
    return false
  })
  const { handle, sent } = setup(-10, '/decoder.wasm')
  handle(fragment(0, 97))
  await nextTurn()
  expect(mock.portable).toHaveBeenCalledOnce()
  expect(requestAdapter).toHaveBeenCalledOnce()
  expect(requestDevice).not.toHaveBeenCalled()
  if (phase === 'evict') {
    handle(fragment(97, 4))
    await nextTurn()
    expect(requestAdapter).toHaveBeenCalledOnce()
    expect(sent.some(m => m.type === 'ready')).toBe(false)
    handle(fragment(101, 92))
  } else {
    handle({ ...clock(2, 0, false), background: true })
    await nextTurn()
    handle(clock(3, 0, false))
  }
  await nextTurn()
  expect(requestAdapter).toHaveBeenCalledTimes(2)
  handle({ ...clock(4, 0, false), background: true })
  first.resolve(adapter)
  if (phase === 'reject') later.reject(new Error('Retired adapter'))
  else later.resolve(adapter)
  await nextTurn()
  expect(requestDevice).not.toHaveBeenCalled()
  expect(sent.some(m => m.type === 'ready' || m.type === 'original')).toBe(false)
  handle(clock(5, 0, false))
  await nextTurn()
  expect(mock.native).toHaveBeenCalledOnce()
  expect(mock.portable).toHaveBeenCalledOnce()
  expect(requestAdapter).toHaveBeenCalledTimes(3)
  expect(requestDevice).toHaveBeenCalledOnce()
  expect(sent.filter(m => m.type === 'ready')).toEqual([{ type: 'ready', decoder: 'wasm' }])
  expect(mock.scan.mock.calls[0]?.[0]).toBe(phase === 'evict' ? 96 : 0)
  handle({ type: 'give-end', from: 0, to: 0 })
})

it.for(['unsupported', 'hevc', 'large'])('waits for another closed group after eviction during portable setup (%s)', async mode => {
  mock.gop = 96
  mock.packet = new Uint8Array(Math.floor(MAX_BYTES / 100))
  if (mode === 'large') mock.size = { codedWidth: 3840, codedHeight: 2160 }
  if (mode === 'hevc') mock.codec = 'hev1.1.6.L120.90'
  mock.native.mockResolvedValue(false)
  const loading = Promise.withResolvers<object>()
  mock.portable.mockReturnValueOnce(loading.promise)
  const { requestAdapter, requestDevice, adapter } = await startupGpu()
  const pending = Promise.withResolvers<typeof adapter>()
  requestAdapter.mockReturnValueOnce(pending.promise)
  const { handle, sent } = setup(-10, '/decoder.wasm')
  handle(fragment(0, 97))
  await nextTurn()
  expect(mock.portable).toHaveBeenCalledOnce()
  handle(fragment(97, 4))
  loading.resolve({})
  await nextTurn()
  expect(requestAdapter).not.toHaveBeenCalled()
  expect(sent.some(m => m.type === 'ready')).toBe(false)
  handle(fragment(101, 92))
  await nextTurn()
  expect(requestAdapter).toHaveBeenCalledOnce()
  handle({ ...clock(2, 0, false), background: true })
  pending.resolve(adapter)
  await nextTurn()
  expect(requestDevice).not.toHaveBeenCalled()
  handle(clock(3, 0, false))
  await nextTurn()
  expect(mock.portable).toHaveBeenCalledOnce()
  expect(mock.native).toHaveBeenCalledTimes(Number(mode === 'unsupported'))
  expect(requestDevice).toHaveBeenCalledOnce()
  expect(sent.filter(m => m.type === 'ready')).toEqual([{ type: 'ready', decoder: 'wasm' }])
  expect(mock.scan.mock.calls[0]?.[0]).toBe(96)
  handle({ type: 'give-end', from: 0, to: 0 })
})

it.for(['retry', 'device', 'lost'])('drops a late graphics response while hidden after verification (%s)', async phase => {
  const { requestAdapter, requestDevice, adapter, device, destroy } = await startupGpu()
  const pending = Promise.withResolvers<unknown>()
  if (phase === 'retry') requestAdapter.mockResolvedValueOnce(null).mockReturnValueOnce(pending.promise)
  else requestDevice.mockReturnValueOnce(pending.promise)
  mock.native.mockImplementationOnce(async (_feed, _first, _signal, options) => {
    options.configured?.()
    options.keep({ close: vi.fn(), slide: vi.fn() })
    return true
  })
  const { handle, sent } = setup()
  handle(fragment(0, 73))
  await nextTurn()
  expect(requestAdapter).toHaveBeenCalledTimes(phase === 'retry' ? 2 : 1)
  expect(requestDevice).toHaveBeenCalledTimes(Number(phase !== 'retry'))
  handle({ ...clock(1, 0, false), background: true })
  if (phase === 'retry') pending.resolve(adapter)
  else pending.resolve(phase === 'device' ? device : { ...device, lost: Promise.resolve({ reason: 'destroyed' }) })
  await nextTurn()
  expect(requestDevice).toHaveBeenCalledTimes(Number(phase !== 'retry'))
  expect(destroy).toHaveBeenCalledTimes(Number(phase !== 'retry'))
  expect(mock.completion).not.toHaveBeenCalled()
  expect(sent.some(m => m.type === 'ready' || m.type === 'original')).toBe(false)
  handle({ type: 'give-end', from: 0, to: 0 })
})

it.for(['device', 'completion', 'analysis', 'initial group', 'portable'])('can replay when the film ends before the first scan starts (%s)', async (phase) => {
  const opening = Promise.withResolvers<void>()
  const enter = phase === 'device' ? mock.device : phase === 'completion' ? mock.completion : mock.open
  const acquire = enter.getMockImplementation()!
  enter.mockImplementationOnce(async (...args) => {
    await opening.promise
    return acquire(...args)
  })
  if (phase === 'portable') mock.codec = 'hev1.2.4.L90.90'
  const { handle, sent, fail } = setup(-10, '/decoder.wasm')
  const early = phase === 'initial group'
  if (early) mock.gop = 96
  try {
    handle(fragment(0, early ? 97 : 24))
    if (!early) handle({ type: 'end' })
    await vi.waitFor(() => expect(enter).toHaveBeenCalledOnce())
    handle({ ...clock(2, 4, false), ended: true })
    opening.resolve()
    await vi.waitFor(() => expect(mock.destroyed).toHaveBeenCalledWith(1))
    expect(mock.scan).not.toHaveBeenCalled()
    if (phase === 'completion') expect(mock.open).not.toHaveBeenCalled()
    if (early) handle({ type: 'end' })
    handle(clock(3, 0, false))
    await nextTurn()
    expect(mock.scan.mock.calls[0]?.[0]).toBe(0)
    expect(sent.some((m) => m.type === 'shot')).toBe(true)
    expect(sent.some((m) => m.type === 'original')).toBe(false)
    expect(sent.filter((m) => m.type === 'ready')).toHaveLength(1)
  } finally {
    opening.resolve()
    fail('stop')
  }
})

it.for(['scan', 'external', 'hidden', 'ended', 'evicted', 'stopped', 'other', 'changed'])('transfers the verified native decoder once to its own group or closes it (%s)', async (action) => {
  const reader = { slide: vi.fn(), close: vi.fn() }
  if (action === 'evicted') mock.packet = new Uint8Array(Math.floor(MAX_BYTES / 96))
  mock.native.mockImplementation(async (_feed, _first, _signal, options) => {
    options?.keep(reader)
    return true
  })
  const { handle, fail } = setup(-10, '/decoder.wasm')
  handle(fragment(0, 73))
  await vi.waitFor(() => expect(mock.scan).toHaveBeenCalledOnce())
  const [, s, hooks] = mock.open.mock.calls[0]!
  const group = s.groups[0]
  const source = feedOf(s, 0, 23, true)!.feed
  expect(mock.native.mock.calls[0]![0].stamps).toEqual(source.stamps)
  expect(reader.close).not.toHaveBeenCalled()
  if (action === 'external') hooks.releaseProbe()
  if (action === 'hidden') handle({ ...clock(2, 0, false), background: true })
  if (action === 'ended') handle({ ...clock(2, 1, false), ended: true })
  if (action === 'evicted') handle(fragment(73, 48))
  if (action === 'stopped') fail('stop')
  if (action === 'changed') {
    reader.slide.mockImplementationOnce(() => { throw new Error('changed timestamp') })
    expect(() => hooks.probe(group, source)).toThrow('changed timestamp')
  } else if (action === 'scan') {
    expect(hooks.probe(group, source)).toBe(reader)
    expect(reader.slide).toHaveBeenCalledWith(source, 0)
  } else if (action === 'other') expect(hooks.probe(s.groups[1], source)).toBeUndefined()
  expect(hooks.probe(group, source)).toBeUndefined()
  fail('close')
  expect(reader.close).toHaveBeenCalledTimes(Number(action !== 'scan'))
})

it.for([false, true])('only opts into SIMD on native scans when the host allows WASM (%s)', async (enabled) => {
  const { handle, sent } = setup(-10, enabled ? '/decoder.wasm' : undefined)
  handle(fragment(0, 72))
  handle({ type: 'end' })
  await vi.waitFor(() => expect(mock.release).toHaveBeenCalledOnce())
  expect(sent).toContainEqual({ type: 'ready', decoder: 'webcodecs' })
  expect(mock.open.mock.calls[0]![2].simd).toBe(enabled)
  expect(mock.portable).not.toHaveBeenCalled()
})

it.for([
  [1920, 1080, 'webcodecs'], [1920, 800, 'webcodecs'], [720, 480, 'webcodecs'],
  [2560, 1440, 'wasm'], [3840, 2160, 'wasm'], [2160, 3840, 'wasm'], [7680, 4320, 'wasm'],
] as const)('chooses a decoder by the amount of H.264 video to read, %j', async ([codedWidth, codedHeight, decoder]) => {
  mock.size = { codedWidth, codedHeight }
  const { handle, sent } = setup(-10, '/decoder.wasm')
  handle(fragment(0, 72))
  handle({ type: 'end' })
  await vi.waitFor(() => expect(mock.release).toHaveBeenCalledOnce())
  expect(sent).toContainEqual({ type: 'ready', decoder })
  expect(mock.portable).toHaveBeenCalledTimes(Number(decoder === 'wasm'))
  expect(mock.native).toHaveBeenCalledTimes(Number(decoder === 'webcodecs'))
  expect(mock.open.mock.calls[0]![2].simd).toBe(decoder === 'webcodecs')
})

it.for([false, true])('falls back from an unavailable optional decoder only after a verified native read (%s)', async (works) => {
  mock.size = { codedWidth: 3840, codedHeight: 2160 }
  mock.portable.mockRejectedValue(new Error('Decoder unavailable'))
  mock.native.mockResolvedValue(works)
  const { handle, sent } = setup(-10, '/decoder.wasm')
  handle(fragment(0, 72))
  handle({ type: 'end' })
  await vi.waitFor(() => expect(sent.some((p) => p.type === 'ready' || p.type === 'original')).toBe(true))
  expect(mock.portable).toHaveBeenCalledOnce()
  expect(mock.native).toHaveBeenCalledOnce()
  if (works) expect(sent).toContainEqual({ type: 'ready', decoder: 'webcodecs' })
  else {
    expect(sent).toContainEqual({ type: 'original', reason: 'Decoder unavailable' })
    expect(mock.open).not.toHaveBeenCalled()
  }
})

it('does not probe native pictures in a hidden tab after the preferred decoder fails to load', async () => {
  const loading = Promise.withResolvers<never>()
  mock.size = { codedWidth: 3840, codedHeight: 2160 }
  mock.portable.mockReturnValueOnce(loading.promise)
  const { handle } = setup(-10, '/decoder.wasm')
  handle(clock(1, 0))
  handle(fragment(0, 73))
  await vi.waitFor(() => expect(mock.portable).toHaveBeenCalledOnce())
  handle({ ...clock(2, 0, false), background: true })
  loading.reject(new Error('Decoder unavailable'))
  await nextTurn()
  expect(mock.native).not.toHaveBeenCalled()
  expect(mock.device).not.toHaveBeenCalled()
  handle(clock(3, 0))
  handle({ ...clock(4, 0, false), background: true })
  await nextTurn()
  expect(mock.native).not.toHaveBeenCalled()
  expect(mock.device).not.toHaveBeenCalled()
  handle(clock(5, 0))
  await vi.waitFor(() => expect(mock.scan).toHaveBeenCalledOnce())
  expect(mock.native).toHaveBeenCalledOnce()
})

it('probes a retained group when the decoder load outlasts the first group in the window', async () => {
  const loading = Promise.withResolvers<never>()
  mock.size = { codedWidth: 3840, codedHeight: 2160 }
  mock.portable.mockReturnValueOnce(loading.promise)
  // Reuse one payload to overflow the packet budget without allocating it all.
  mock.packet = new Uint8Array(Math.floor(MAX_BYTES / 96))
  const { handle, sent } = setup(-10, '/decoder.wasm')
  handle(fragment(0, 25))
  await vi.waitFor(() => expect(mock.portable).toHaveBeenCalledOnce())
  handle(fragment(25, 95))
  loading.reject(new Error('Decoder unavailable'))
  await nextTurn()
  expect(sent.filter((m) => m.type === 'original')).toEqual([])
  expect(sent).toContainEqual({ type: 'ready', decoder: 'webcodecs' })
  expect(mock.native).toHaveBeenCalledOnce()
  expect(mock.scan.mock.calls[0]?.[0]).toBe(24)
})

it.for(['ready', 'hidden', 'end', 'close', 'evict', 'texture', 'denied', 'portable AVC'])(
  'starts a known portable reader during fast scan preparation (%s)', async action => {
    mock.fast = true
    mock.codec = action === 'portable AVC' ? 'avc1.640028' : 'hvc1.2.4.L120.B0'
    if (action === 'portable AVC') mock.native.mockResolvedValue(false)
    const apple = action === 'texture' || action === 'denied' || action === 'portable AVC'
    vi.stubGlobal('navigator', { hardwareConcurrency: 4 })
    const startDevice = mock.device.getMockImplementation()!
    mock.device.mockImplementationOnce(async () => ({
      ...await startDevice(), adapter: { info: { vendor: apple ? 'apple' : 'amd' } },
    }))
    const opening = Promise.withResolvers<void>()
    const measure = mock.open.getMockImplementation()!
    mock.open.mockImplementationOnce(async (...args) => {
      await opening.promise
      return { ...await measure(...args), extActive: action === 'texture' }
    })
    const posted: Command[] = []
    const terminate = vi.fn()
    const spawn = vi.fn(() => ({ terminate, postMessage: (m: Command) => posted.push(m) }) as unknown as Worker)
    const sent: Output[] = []
    const { handle, fail } = session(m => sent.push(m), spawn)
    try {
      handle({ ...start, decoderUrl: '/decoder.wasm' })
      if (action === 'portable AVC') {
        handle(fragment(0, 24))
        handle({ type: 'end' })
      } else handle(fragment(0, 25))
      await vi.waitFor(() => expect(mock.open).toHaveBeenCalledOnce())
      expect(mock.scan).not.toHaveBeenCalled()
      expect(sent.some(m => m.type === 'ready')).toBe(false)
      expect(spawn).toHaveBeenCalledTimes(Number(action !== 'texture' && action !== 'denied'))
      if (action === 'texture' || action === 'denied') expect(posted).toEqual([])
      else expect(posted).toMatchObject([{ type: 'decode', first: 0, last: 23 }])
      if (action === 'hidden') handle({ ...clock(1, 0, false), background: true })
      if (action === 'end') handle({ ...clock(1, 0, false), ended: true })
      if (action === 'evict') {
        mock.packet = new Uint8Array(Math.ceil(MAX_BYTES / 96))
        handle(fragment(25, 96))
      }
      if (action === 'close') fail('close')
      const cancelled = ['hidden', 'end', 'evict', 'close'].includes(action)
      expect(terminate).toHaveBeenCalledTimes(Number(cancelled))
      if (action === 'evict') fail('stop after eviction')
      opening.resolve()
      await nextTurn()
      if (cancelled) {
        expect(mock.scan.mock.calls.some(([n]) => n === 0)).toBe(false)
      } else {
        expect(mock.scan).toHaveBeenCalledExactlyOnceWith(0, 23)
        expect(spawn).toHaveBeenCalledTimes(Number(action !== 'texture'))
        expect(sent.filter(m => m.type === 'ready')).toHaveLength(1)
      }
    } finally {
      opening.resolve()
      fail('stop')
    }
  },
)

it('closes both portable readers when fast cut preparation fails', async () => {
  mock.fast = true
  mock.codec = 'hvc1.2.4.L120.B0'
  vi.stubGlobal('navigator', { hardwareConcurrency: 8 })
  const opening = Promise.withResolvers<never>()
  mock.open.mockImplementationOnce(() => opening.promise)
  const workers = Array.from({ length: 2 }, () => ({ postMessage: vi.fn(), terminate: vi.fn() }))
  let created = 0
  const sent: Output[] = []
  const { handle, fail } = session(m => sent.push(m), () => workers[created++] as unknown as Worker)
  try {
    handle({ ...start, decoderUrl: '/decoder.wasm' })
    handle(fragment(0, 49))
    await vi.waitFor(() => expect(mock.open).toHaveBeenCalledOnce())
    expect(created).toBe(2)
    opening.reject(new Error('cut preparation failed'))
    await vi.waitFor(() => expect(sent).toContainEqual({ type: 'original', reason: 'cut preparation failed' }))
    expect(sent.some(m => m.type === 'ready')).toBe(false)
    expect(mock.scan).not.toHaveBeenCalled()
    for (const worker of workers) expect(worker.terminate).toHaveBeenCalledOnce()
  } finally {
    fail('stop')
  }
})

it('drains the first large AVC group without waiting for native decoder lookahead', async () => {
  mock.size = { codedWidth: 3840, codedHeight: 2160 }
  const { handle, sent } = setup(-10, '/decoder.wasm')
  handle(fragment(0, 25))
  await vi.waitFor(() => expect(mock.scan).toHaveBeenCalledOnce())
  expect(mock.scan.mock.calls).toEqual([[0, 23]])
  expect(mock.native).not.toHaveBeenCalled()
  expect(sent).toContainEqual({ type: 'ready', decoder: 'wasm' })
})

it('remembers a failed decoder load while waiting for native AVC lookahead', async () => {
  mock.size = { codedWidth: 3840, codedHeight: 2160 }
  mock.portable.mockRejectedValue(new Error('Decoder unavailable'))
  const { handle, sent } = setup(-10, '/decoder.wasm')
  handle(fragment(0, 25))
  await vi.waitFor(() => expect(mock.portable).toHaveBeenCalledOnce())
  handle(fragment(25, 46))
  await nextTurn()
  expect(mock.native).not.toHaveBeenCalled()
  expect(mock.device).not.toHaveBeenCalled()
  handle(fragment(71, 1))
  await vi.waitFor(() => expect(mock.scan).toHaveBeenCalledOnce())
  expect(mock.portable).toHaveBeenCalledOnce()
  expect(mock.native).toHaveBeenCalledOnce()
  expect(sent).toContainEqual({ type: 'ready', decoder: 'webcodecs' })
})

it.for(['HEVC', 'large AVC', 'AVC without WebCodecs', 'native AVC'])('loads the preferred decoder while the first group arrives for %s', async (codec) => {
  if (codec === 'HEVC') mock.codec = 'hvc1.2.4.L120.B0'
  if (codec === 'large AVC') mock.size = { codedWidth: 3840, codedHeight: 2160 }
  if (codec === 'AVC without WebCodecs') vi.stubGlobal('VideoDecoder', undefined)
  const native = codec === 'native AVC'
  const loading = Promise.withResolvers<unknown>()
  mock.portable.mockReturnValueOnce(loading.promise)
  const { handle, sent } = setup(-10, '/decoder.wasm')
  handle(fragment(1, 5))
  await nextTurn()
  expect(mock.portable).not.toHaveBeenCalled()
  handle({ ...clock(1, 0), background: true })
  handle(fragment(24, 12))
  await nextTurn()
  expect(mock.portable).not.toHaveBeenCalled()
  handle(clock(2, 0))
  await nextTurn()
  expect(mock.portable).toHaveBeenCalledTimes(Number(!native))
  handle(fragment(36, 12))
  await nextTurn()
  expect(sent.filter((m) => m.type === 'received')).toHaveLength(3)
  loading.resolve({})
  await nextTurn()
  expect(mock.device).not.toHaveBeenCalled()
  expect(mock.native).not.toHaveBeenCalled()
  handle(fragment(48, 1))
  handle({ type: 'end' })
  await vi.waitFor(() => expect(mock.release).toHaveBeenCalledOnce())
  expect(mock.portable).toHaveBeenCalledTimes(Number(!native))
  expect(sent).toContainEqual({ type: 'ready', decoder: native ? 'webcodecs' : 'wasm' })
})

it.for(['HEVC', 'large AVC'])('defers a failed early load until a verified group is available for %s', async (codec) => {
  if (codec === 'HEVC') mock.codec = 'hvc1.2.4.L120.B0'
  else mock.size = { codedWidth: 3840, codedHeight: 2160 }
  mock.portable.mockRejectedValue(new Error('Decoder unavailable'))
  const { handle, sent } = setup(-10, '/decoder.wasm')
  handle(fragment(0, 12))
  await nextTurn()
  expect(mock.portable).toHaveBeenCalledOnce()
  expect(sent.some((m) => m.type === 'original')).toBe(false)
  expect(mock.native).not.toHaveBeenCalled()
  handle(fragment(12, 60))
  await nextTurn()
  expect(mock.portable).toHaveBeenCalledOnce()
  if (codec === 'HEVC') {
    expect(sent).toContainEqual({ type: 'original', reason: 'Decoder unavailable' })
    expect(mock.device).not.toHaveBeenCalled()
  } else {
    expect(mock.native).toHaveBeenCalledOnce()
    expect(sent).toContainEqual({ type: 'ready', decoder: 'webcodecs' })
  }
})

it.for(['HEVC', 'AVC without WebCodecs'])('scans a closed portable group on the very next key for %s', async (codec) => {
  if (codec === 'HEVC') mock.codec = 'hvc1.2.4.L120.B0'
  else vi.stubGlobal('VideoDecoder', undefined)
  const { handle, sent } = setup(-10, '/decoder.wasm')
  handle(fragment(0, 24))
  expect(mock.device).not.toHaveBeenCalled()
  handle(fragment(24, 1))
  await vi.waitFor(() => expect(mock.scan).toHaveBeenCalledOnce())
  expect(mock.native).not.toHaveBeenCalled()
  expect(sent).toContainEqual({ type: 'ready', decoder: 'wasm' })
  expect(mock.scan.mock.calls).toEqual([[0, 23]])
  handle(fragment(25, 23))
  handle({ type: 'end' })
  await vi.waitFor(() => expect(mock.release).toHaveBeenCalledOnce())
  expect(mock.scan.mock.calls).toEqual([[0, 23], [24, 47]])
})

// After a seek into an open HEVC group the player can hand over that group with a picture lost (BAN-132).
const packets = (...n: number[]): Input => ({ type: 'fragment', data: Uint8Array.from(n).buffer })
const span = (a: number, b: number) => Array.from({ length: b - a }, (_, i) => a + i)
const sought = () => {
  mock.codec = 'hvc1.2.4.L120.B0'
  const sent: Output[] = []
  const run = session((message) => sent.push(message))
  run.handle({ ...start, pts: 0, from: 10, decoderUrl: '/decoder.wasm' })
  return { ...run, sent, frames: () => sent.filter((m) => m.type === 'picture') }
}

it('leaves a sought open group with a lost picture on the original video and converts from the next key', async () => {
  mock.openKeys = [0, 24]
  const { handle, sent, frames } = sought()
  // Picture 2 is lost. Pictures 22 and 23 lead the next open key in decode order.
  handle(packets(0, 1, ...span(3, 22)))
  handle(packets(24, 22, 23, ...span(25, 48)))
  handle(packets(...span(48, 72)))
  handle({ type: 'end' })
  await vi.waitFor(() => expect(mock.release).toHaveBeenCalledOnce())
  const s: Window = mock.open.mock.calls[0]![1]
  const kept = [24, ...span(25, 72)]
  expect(s.origin).toBe(11)
  expect(s.groups.flatMap((g) => g.samples.map((x) => x.data[0]))).toEqual(kept)
  const { feed, base } = feedOf(s, 0, 47)!
  expect(base).toBe(0)
  expect((await Promise.all(feed.units.map((_, i) => feed.data(i)))).map((x) => (x as Uint8Array)[0])).toEqual(kept)
  expect(mock.scan.mock.calls).toEqual([[0, 23], [24, 47]])
  expect(sent.filter((m) => m.type === 'shot').map(({ start, end, converted }) => [start, end, converted])).toEqual([[11, 12, true]])
  const offset = frameOffset(s)
  const shot = outputsIn(offset, offset + 23, offset + s.next, [2, 5])
  mock.draw.mockImplementation(async (k: number) => ({
    ...displayInterval(s, k, shot.first, shot.outputs, new Set()), image: { close: vi.fn() },
  }))
  handle(clock(1, 10.9))
  await vi.waitFor(() => expect(frames().length).toBeGreaterThan(0))
  expect(frames().every((m) => m.from >= 11 && m.to <= 12 && m.join.shot === 0)).toBe(true)
  const plans = sent.filter((m) => m.type === 'plans')
  expect(plans.at(-1)).toMatchObject({ plans: [{ start: 11, end: 12 }], decisions: [{ start: 11, end: 12, converted: true }] })
  expect(plans.every((m) => m.plans.every((p) => p.start >= 11) && m.decisions.every((d) => d.start >= 11))).toBe(true)
  expect(sent.some((m) => m.type === 'original' || m.type === 'origin')).toBe(false)
})

it('reports no complete group when a sought stream ends right after its damaged open group', async () => {
  mock.openKeys = [0]
  const { handle, sent } = sought()
  handle(packets(0, 1, ...span(3, 24)))
  handle({ type: 'end' })
  await vi.waitFor(() => expect(sent.filter((m) => m.type === 'original')).toEqual([
    { type: 'original', reason: 'No complete video group was available.' },
  ]))
  expect(mock.device).not.toHaveBeenCalled()
  expect(sent.some((m) => m.type === 'shot' || m.type === 'picture')).toBe(false)
})

it('still ends the run when an open group after the start of the run has a lost picture', async () => {
  mock.openKeys = [24]
  const { handle, sent } = sought()
  handle(packets(...span(0, 24)))
  handle(packets(24, 25, ...span(27, 48)))
  handle(packets(48))
  await vi.waitFor(() => expect(sent.filter((m) => m.type === 'original')).toEqual([
    { type: 'original', reason: 'The video does not have a continuous 24 fps timeline.', final: true },
  ]))
  expect(sent.some((m) => m.type === 'shot' || m.type === 'picture')).toBe(false)
})

it('passes only the encoded end into the new analysis and releases the first device', async () => {
  const earlier = setup()
  earlier.handle(fragment(48, 72))
  earlier.handle({ type: 'end' })
  await vi.waitFor(() => expect(mock.release).toHaveBeenCalledOnce())
  earlier.handle({ type: 'give-end', from: 2, to: 5 })
  const saved = earlier.sent.find((m) => m.type === 'saved-end')
  expect(saved?.samples).toHaveLength(72)
  expect(saved?.samples[0]!.data).toEqual(Uint8Array.of(48))
  expect(mock.destroyed).toHaveBeenCalledOnce()
  mock.scan.mockClear()
  const next = setup()
  next.handle(fragment(0, 48))
  next.handle({ type: 'restore-end', samples: saved!.samples })
  await vi.waitFor(() => expect(mock.release).toHaveBeenCalledTimes(2))
  expect(mock.scan.mock.calls).toEqual([[0, 119]])
  expect(next.sent.some((m) => m.type === 'original')).toBe(false)
  expect(next.sent.filter((m) => m.type === 'received').map((m) => m.bytes)).toEqual([48, 72])
})

it('finishes the first group with a retained end and reports the actual timeline origin', async () => {
  const { handle, sent } = setup(-9.96)
  handle(fragment(0, 24))
  const samples = Array.from({ length: 24 }, (_, n) => ({ time: 1.04 + n / 24, key: n === 0, data: Uint8Array.of(n) }))
  handle({ type: 'restore-end', samples })
  await vi.waitFor(() => expect(mock.release).toHaveBeenCalledOnce())
  const origins = sent.filter((m) => m.type === 'origin')
  expect(origins).toHaveLength(1)
  expect(origins[0]!.time).toBeCloseTo(0.04, 8)
})

it.for([true, false])('keeps transfers valid for a page with packed packet support %s', (packed) => {
  const sent: Output[] = []
  const { handle } = session((m, transfer = []) => sent.push(structuredClone(m, { transfer })))
  handle(start)
  handle(fragment(0, 48))
  const data = Uint8Array.of(48, 49)
  handle({ type: 'restore-end', samples: [
    { time: 2, key: true, data: data.subarray(0, 1) },
    { time: 2 + 1 / 24, key: false, data: data.subarray(1) },
  ] })
  handle({ type: 'give-end', from: 2, to: 2 + 2 / 24, ...(packed && { packed: true }) })
  if (packed) expect(data.byteLength).toBe(0)
  const saved = sent.find((m) => m.type === 'saved-end')
  expect(saved?.samples.map((p) => p.data[0])).toEqual([48, 49])
  const buffers = saved!.samples.map((p) => p.data.buffer)
  expect(new Set(buffers).size).toBe(packed ? 1 : 2)
  if (!packed) expect(structuredClone(saved, { transfer: buffers })).toEqual({
    type: 'saved-end', samples: [
      { n: 48, time: 2, key: true, data: Uint8Array.of(48) },
      { n: 49, time: 2 + 1 / 24, key: false, data: Uint8Array.of(49) },
    ],
  })
})

it('closes a display source that opens after the session retired, before priming it', async () => {
  const blocked = Promise.withResolvers<void>()
  const open = mock.begin.getMockImplementation()!
  mock.begin.mockImplementationOnce(async (...args) => {
    await blocked.promise
    return open(...args)
  })
  const { handle, frames } = setup()
  handle(clock(1, 0.2))
  handle(fragment(0, 73))
  await vi.waitFor(() => expect(mock.begin).toHaveBeenCalledOnce())
  const signal: AbortSignal = mock.paint.mock.calls[0]![5]
  expect(signal.aborted).toBe(false)
  handle({ type: 'give-end', from: 0, to: 0 })
  expect(signal.aborted).toBe(true)
  expect(mock.display).toHaveBeenCalledOnce()
  blocked.resolve()
  await nextTurn()
  expect(mock.prime).not.toHaveBeenCalled()
  expect(mock.close).toHaveBeenCalledOnce()
  expect(mock.draw).not.toHaveBeenCalled()
  expect(frames()).toEqual([])
})

it.for(['hidden', 'epoch', 'ended', 'cut'])('withdraws a drawing request before the queued render can close its reader (%s)', async action => {
  const pending = Promise.withResolvers<void>()
  mock.draw.mockReturnValueOnce(pending.promise)
  const { handle, frames } = setup()
  handle({ ...clock(1, 0), motionBlur: 'light' })
  handle(fragment(0, 73))
  await vi.waitFor(() => expect(mock.draw).toHaveBeenCalledOnce())
  const drawing: () => boolean = mock.paint.mock.calls[0]![6]
  try {
    expect(drawing()).toBe(true)
    if (action === 'cut') {
      handle(clock(1, 0.99))
      expect(drawing()).toBe(true)
      handle(clock(1, 1))
    } else handle({ ...clock(action === 'hidden' ? 1 : 2, 0.1, action === 'epoch'), background: action === 'hidden', ended: action === 'ended' })
    expect(mock.close).not.toHaveBeenCalled()
    expect(drawing()).toBe(false)
  } finally { pending.resolve() }
  await nextTurn()
  expect(frames().filter(f => f.epoch === 1)).toEqual([])
  if (action === 'hidden') expect(mock.pause).toHaveBeenCalledWith()
})

it('retires a worker even during a blocked scan, transferring the original packets only once', async () => {
  const sent: Output[] = []
  let detached = false
  const blocked = Promise.withResolvers<void>()
  mock.scan.mockReturnValueOnce(blocked.promise)
  const { handle } = session((m, transfer = []) => {
    sent.push(structuredClone(m, { transfer }))
    if (m.type === 'saved-end') detached = m.samples.every((x) => x.data.byteLength === 0)
  })
  handle(start)
  handle(fragment(0, 96))
  handle({ type: 'end' })
  await vi.waitFor(() => expect(mock.scan).toHaveBeenCalledOnce())
  handle({ type: 'give-end', from: 2, to: 4 })
  handle({ type: 'give-end', from: 2, to: 4 })
  expect(mock.destroyed).toHaveBeenCalledOnce()
  expect(mock.pause).toHaveBeenCalledOnce()
  blocked.resolve()
  await new Promise((resolve) => setTimeout(resolve, 0))
  expect(detached).toBe(true)
  const saved = sent.filter((m) => m.type === 'saved-end')
  expect(saved).toHaveLength(1)
  expect(saved[0]!.samples[0]!.data).toEqual(Uint8Array.of(48))
  expect(sent.some((m) => m.type === 'shot' || m.type === 'original')).toBe(false)
})

it('uses enough incoming AVC packets to start WebCodecs without scanning those packets', async () => {
  const { handle } = setup()
  handle(fragment(0, 71))
  expect(mock.scan).not.toHaveBeenCalled()
  handle(fragment(71, 1))
  await vi.waitFor(() => expect(mock.scan).toHaveBeenCalledOnce())
  expect(mock.scan.mock.calls).toEqual([[0, 23]])
  handle(fragment(72, 24))
  await vi.waitFor(() => expect(mock.scan).toHaveBeenCalledTimes(2))
  expect(mock.scan.mock.calls[1]).toEqual([24, 47])
  handle({ type: 'end' })
  await vi.waitFor(() => expect(mock.release).toHaveBeenCalledOnce())
  expect(mock.scan.mock.calls[2]).toEqual([48, 95])
})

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
  pending.resolve({ from: 0, to: 1 / 60, at: 0, until: 1 / 60, image })
  await vi.waitFor(() => expect(image.close).toHaveBeenCalledOnce())
  expect(frames()).toEqual([])
  fail(new Error('primary error\ninternal details'))
  fail(new Error('other error'))
  handle(fragment(73, 2))
  expect(mock.display).toHaveBeenCalledOnce()
  expect(sent.filter((m) => m.type === 'original')).toEqual([{ type: 'original', reason: 'primary error' }])
  expect(sent.filter((m) => m.type === 'received')).toHaveLength(1)
})

const REFUSED = 'The player could not verify the pictures needed for this shot.'

const planCores = (speed: number | undefined, delay: boolean, begin: number, pictures?: PictureRate) => {
  const ready = Promise.withResolvers<void>()
  const add = (index: number, dx: number | undefined): Decision => {
    const p = pieceAt(begin, index, begin + 79, 'cut', 40, 8)!
    const [first, last] = p.core
    const frames = p.frames[1] - p.frames[0] + 1
    const matrices = Float64Array.from(Array.from({ length: frames }, (_, n) => [1, 0, -(dx ?? 0) * n, 0, 1, -3 * n, 0, 0, 1]).flat())
    const step = checkedAt(stepAt(pictures ?? 60))
    const shot: Shot = { frames: p.frames, verdict: 'moved', ...outputSpan(p.frames, 0, false, step), step, moved: {
      tracks: [{ frames, matrices, support: 0.9, size: [270, 480], model: 'translation' }], lead: 0, tau: 0.02,
    } }
    return { first, last, piece: { ...p, shotStart: begin / 24 }, shot: dx === undefined ? undefined : shot,
      reason: dx === undefined ? 'still' : 'moved' }
  }
  mock.open.mockImplementationOnce(async (_g: unknown, _s: Window, hooks: { decision: (d: Decision) => void }) => ({
    destroy: mock.release, pause: mock.pause, lead: mock.lead,
    scan: async (g: Group) => {
      if (g.first) return
      hooks.decision(add(0, 0))
      if (delay) await ready.promise
      hooks.decision(add(1, speed))
    },
  }))
  return ready
}

const twoCores = async (speed: number | undefined, delay: boolean, begin = 0, pictures?: PictureRate) => {
  const ready = planCores(speed, delay, begin, pictures)
  const r = setup(undefined, undefined, pictures)
  const tick = (t: number, epoch = 1, pieces = true) => r.handle({ ...clock(epoch, t), pieces, joined: begin, bufferMs: 300 })
  tick(1.5 + begin / 24)
  r.handle(fragment(0, 169))
  const last = () => r.sent.filter((m) => m.type === 'plans').at(-1)
  await vi.waitFor(() => expect(last()?.decisions).toHaveLength(delay ? 1 : 2))
  return { ...r, tick, last, ready }
}

const disputedSelection = async (rate: 30 | 60, indices: number[], delay = false,
  { incoming = [] as number[], stepped = false, agree = false, mode = 'auto' as Clock['mode'], start = 4.86 } = {}) => {
  const ready = Promise.withResolvers<void>()
  const add = (index: number): Decision => {
    const piece = pieceAt(0, index, 239, 'cut')!
    const frames = piece.frames[1] - piece.frames[0] + 1, step = stepAt(60)
    const span = outputSpan(piece.frames, 0, false, step)
    const place = (n: number) => index && !agree ? 5 * n : stepped ? 15 * Math.floor(n / 3) : 0
    const matrices = Float64Array.from(Array.from({ length: frames }, (_, n) => [1, 0, place(n), 0, 1, 0, 0, 0, 1]).flat())
    const outputs = Array.from({ length: span.outputs }, (_, k): Reading =>
      [(span.first + k) % 5 ? [0, 0.3, 0, 0, 0, 0, 0] : 0])
    const held = (index ? incoming : indices).map((k) => ({ k: k - span.first, t: timeOf(k) - piece.frames[0], why: 'edge' }))
    const checked: Shot = { ...span, frames: piece.frames, step, verdict: 'moved', moved: {
      tracks: [{ frames, matrices, support: 0.9, size: [270, 480], model: 'translation' }], lead: 0, tau: 0.02,
      held, readings: { tau: 5, outputs, changes: [] },
    } }
    return { first: piece.core[0], last: piece.core[1], piece: { ...piece, shotStart: 0 }, shot: checked, checked, reason: 'moved' }
  }
  mock.open.mockImplementationOnce(async (_g: unknown, _s: Window, hooks: { decision: (d: Decision) => void }) => ({
    destroy: mock.release, pause: mock.pause, lead: mock.lead,
    scan: async (g: Group) => {
      if (g.first) return
      hooks.decision(add(0))
      if (delay) await ready.promise
      hooks.decision(add(1))
    },
  }))
  const r = setup(undefined, undefined, rate)
  const tick = (t: number) => r.handle({ ...clock(1, t), mode, pieces: true, joined: 0, bufferMs: 300, motionBlur: 'light' })
  tick(start)
  r.handle(fragment(0, 245))
  const last = () => r.sent.filter((m) => m.type === 'plans').at(-1)
  await vi.waitFor(() => expect(last()?.decisions).toHaveLength(delay ? 1 : 2))
  return { ...r, ready, last, tick }
}

it.for([{ start: 4.61, agree: false }, { start: 4.65, agree: false }, { start: 4.65, agree: true }, { start: 4.61, agree: false, mode: 'keep' as const }])(
  'reserves a preceding pose that would reverse into a late join at $start seconds, agreement $agree, mode $mode', async ({ start, agree, mode }) => {
  mock.resume.mockImplementation((shot: PlaybackShot) => { painting!.shot = shot })
  mock.draw.mockImplementation(async (k: number) => {
    const slot = painted(k)
    return slot && { ...slot, image: { k, close: vi.fn() } }
  })
  const r = await disputedSelection(60, [], true, { stepped: true, start, agree, mode })
  await vi.waitFor(() => expect(mock.draw).toHaveBeenCalledWith(295, 'bt709', expect.any(String)))
  expect(mock.draw.mock.calls.some(([k]) => k >= 296)).toBe(false)
  r.ready.resolve()
  await vi.waitFor(() => expect(r.last()?.decisions).toHaveLength(2))
  expect(r.last()?.plans[0]?.heldOutputs).toEqual(agree ? [] : [296, 297, 298])
  if (!agree) {
    const revised = mock.resume.mock.calls[0]![0] as PlaybackShot
    expect(revised.pendingTail).toBeUndefined()
    expect(revised.moved?.held?.[0]?.why).toContain('step back')
  }
  r.tick(4.8)
  await vi.waitFor(() => expect(r.frames().some((p) => p.from >= 5)).toBe(true))
  const sent = (k: number) => r.frames().filter((p) => 'k' in p.image && p.image.k === k)
  expect(sent(296)).toHaveLength(agree ? 1 : 0)
  const last = sent(295)[0]!
  expect(last.until).toBe(last.to)
})

it('keeps a disputed join on both sections under Keep at 30 fps', async () => {
  const r = await disputedSelection(30, [], false, { mode: 'keep' })
  expect(r.last()?.plans.map((p) => [p.piece, p.heldOutputs])).toEqual([[0, [149]], [1, []]])
})

it.for([false, true])('ignores a neighbor that failed independently on the displayed grid, incoming %s', async (right) => {
  const held = (n: number, count: number) => Array.from({ length: 80 }, (_, k) => n + k * 2).filter((k) => k % 5).slice(0, count)
  const r = await disputedSelection(30, held(0, right ? 60 : 61), false, { incoming: held(300, right ? 61 : 60) })
  expect(r.last()?.decisions[Number(right)]).toMatchObject({ converted: false, reason: expect.stringContaining('61 of its 120') })
  expect(r.last()?.plans.map((p) => p.piece)).toEqual([right ? 0 : 1])
  expect(r.last()?.plans[0]?.heldOutputs).toHaveLength(60)
})

it.for([true, false])('includes the outgoing join in the displayed hold limit, delayed %s', async (delay) => {
  // Exactly 60 of the 120 in-between poses at 30 were held before the join.
  const held = Array.from({ length: 75 }, (_, k) => k * 2).filter((k) => k % 5)
  const r = await disputedSelection(30, held, delay)
  if (delay) {
    expect(r.last()?.plans[0]?.heldOutputs).toContain(1)
    r.ready.resolve()
  }
  await vi.waitFor(() => expect(r.last()?.decisions).toHaveLength(2))
  expect(r.last()?.decisions[0]).toMatchObject({ converted: false, reason: expect.stringContaining('61 of its 120') })
  expect(r.last()?.plans.map((p) => p.piece)).toEqual([1])
})

it('gives the painter all outgoing holds on a disputed join', async () => {
  const r = await disputedSelection(60, [296])
  await vi.waitFor(() => expect(mock.begin).toHaveBeenCalled())
  expect(r.last()?.plans[0]?.heldOutputs).toEqual([296, 297, 298])
  const first = mock.begin.mock.calls[0]![1] as PlaybackShot
  const shot = (mock.resume.mock.lastCall?.[0] ?? first) as PlaybackShot
  if (shot !== first) expect(first.pendingTail).toBe(297)
  expect(shot.moved?.held?.map((h) => h.k)).toEqual([296, 297, 298])
})

it.for([60, 120] as const)('keeps both sides of a disputed boundary sharp at %i fps', async (rate) => {
  planCores(5, false, 0, rate)
  const r = setup(undefined, undefined, rate)
  r.handle({ ...clock(1, 1.5), pieces: true, joined: 0, bufferMs: 300, motionBlur: 'light' })
  r.handle(fragment(0, 169))
  const cut = rate * 40 / 24
  await vi.waitFor(() => expect(mock.draw.mock.calls.some(([k]) => k > cut + 3)).toBe(true))
  const modes = new Map(mock.draw.mock.calls.map(([k, , blur]) => [k, blur]))
  expect(modes.get(cut)).toBe('off')
  expect(modes.get(cut + 1)).toBe('off')
  expect(modes.get(cut + 4)).toBe('light')
})

it('keeps delivering a confirmed long pan at the selected lead while the GPU is busy', async () => {
  const r = await twoCores(1.25, false)
  await nextTurn()
  const before = r.frames()
  expect(before.at(-1)!.from).toBeLessThanOrEqual(1.81)
  expect(mock.draw.mock.lastCall![0] - Math.round(before.at(-1)!.from * 60)).toBe(5)
  const stalled = Promise.withResolvers<void>()
  const drawing = mock.draw.getMockImplementation()!
  mock.draw.mockImplementationOnce(async (...args) => { await stalled.promise; return drawing(...args) })
  r.tick(1.53)
  await nextTurn()
  const submitted = mock.draw.mock.calls.length
  const first = r.frames().length
  expect(first).toBeGreaterThan(before.length)
  expect(r.frames().at(-1)!.from).toBeLessThanOrEqual(1.84)
  r.tick(1.6)
  expect(mock.draw).toHaveBeenCalledTimes(submitted)
  expect(r.frames().length).toBe(before.length + 5)
  expect(r.frames().at(-1)!.to).toBeGreaterThan(1.85)
  r.tick(1.84)
  stalled.resolve()
  await nextTurn()
  const frames = r.frames()
  expect(frames.every((p, i) => !i || frames[i - 1]!.to === p.from)).toBe(true)
  expect(frames.at(-1)!.from).toBeLessThanOrEqual(2.15)
  expect(frames.at(-1)!.to).toBeGreaterThan(2.13)
})

it.for(['epoch', 'expired', 'failed'] as const)('closes untransferred pictures in a long pan once on %s', async (stop) => {
  const r = await twoCores(1.25, false)
  await nextTurn()
  const sent = r.frames()
  const ready = (await Promise.all(mock.draw.mock.results.map((x) => x.value))).filter((p) => p.from > sent.at(-1)!.from)
  expect(ready).toHaveLength(5)
  if (stop === 'failed') r.fail('lost device')
  else if (stop === 'expired') r.tick(3.5)
  else r.tick(1.8, 2, false)
  await nextTurn()
  r.fail('stop')
  expect(r.frames()).toEqual(sent)
  for (const p of ready) expect(p.image.close).toHaveBeenCalledOnce()
})

it('applies buffer changes to finished work without drawing or delivering it twice', async () => {
  const r = await twoCores(1.25, false)
  await nextTurn()
  const before = r.frames().length
  const resize = (bufferMs: number) => r.handle({ ...clock(1, 1.55), pieces: true, joined: 0, bufferMs })
  resize(100)
  await nextTurn()
  expect(r.frames()).toHaveLength(before)
  resize(500)
  expect(r.frames()).toHaveLength(before + 5)
  await nextTurn()
  const frames = r.frames()
  expect(frames.at(-1)!.from).toBeLessThanOrEqual(2.06)
  expect(frames.every((p, i) => !i || frames[i - 1]!.to === p.from)).toBe(true)
  const calls = mock.draw.mock.calls.map(([k]) => k)
  expect(new Set(calls).size).toBe(calls.length)
  r.fail('stop')
})

it.for([true, false])('only draws the tail once a later decision confirms it, delayed %s', async (delay) => {
  const r = await twoCores(1.25, delay)
  if (delay) {
    await vi.waitFor(() => expect(mock.draw).toHaveBeenCalledWith(96, 'bt709', 'off'))
    expect(r.last()?.plans[0]?.heldOutputs).toEqual([97, 98])
    expect(mock.draw.mock.calls.some(([k]) => k >= 97)).toBe(false)
    r.ready.resolve()
  }
  await vi.waitFor(() => expect(r.frames().some((p) => p.from >= 1.75)).toBe(true))
  expect(r.last()?.plans.map((p) => [p.piece, p.heldOutputs])).toEqual([[0, []], [1, []]])
  expect(r.frames().every((p) => p.join.shot === 0 && p.join.cut === undefined)).toBe(true)
  expect(r.frames().map((p) => Math.round(p.from * 60))).toEqual(expect.arrayContaining([97, 98, 99, 100, 101]))
  expect(mock.begin.mock.calls.map((a) => [a[1].frames, a[1].first])).toEqual([[[0, 47], 0], [[32, 79], 99]])
  expect(r.sent.filter((m) => m.type === 'shot').map((p) => [p.outputs, p.piece?.index])).toEqual([[99, 0], [100, 1]])
})

const actualIntervals = () => {
  let window: Window
  mock.begin.mockImplementation(async (s: Window, shot: PlaybackShot) => {
    window = s
    const held = new Set(shot.moved?.held?.map((h) => h.k))
    return {
      close: mock.close, prime: mock.prime, resume: mock.resume, follow: () => false,
      draw: async (k: number) => {
        const slot = displayInterval(s, k, shot.first, shot.outputs, held, shot.sourceHolds, shot)
        return slot && { ...slot, image: { k, close() {} } }
      },
    }
  })
  return () => window
}

it.for([false, true])('gives a confirmed join the same presentation intervals as an unsplit pan, delayed %s', async (delay) => {
  const window = actualIntervals()
  const r = await twoCores(1.25, delay)
  if (delay) {
    await vi.waitFor(() => expect(r.frames().length).toBeGreaterThan(1))
    r.ready.resolve()
  }
  await vi.waitFor(() => expect(r.frames().some((p) => p.to > 1.75)).toBe(true))
  const full = outputSpan([0, 79], 0, false)
  for (const k of [97, 98, 99, 100, 101, 102]) {
    const { frame, ...expected } = displayInterval(window(), k, full.first, full.outputs, new Set())!
    const got = r.frames().find((p) => Math.abs(p.from - expected.from) < 1e-8)
    expect(got, 'frame ' + frame + ', output ' + k).toMatchObject({ ...expected, join: { shot: 0 } })
  }
})

it.for([0.002, 0.012])('keeps the join deadline and reader when the outgoing draw finishes %s s into the next section', async lag => {
  const release = Promise.withResolvers<void>(), blocked = vi.fn()
  const follow = vi.fn((shot: PlaybackShot) => { painting!.shot = shot; return true })
  const open = mock.begin.getMockImplementation()!
  mock.begin.mockImplementation(async (...args) => ({ ...await open(...args), follow }))
  const closed = vi.fn()
  mock.draw.mockImplementation(async (k: number) => {
    const interval = painted(k)
    if (k === 98) { blocked(); await release.promise }
    return interval && { ...interval, image: { k, close: k === 98 ? closed : vi.fn() } }
  })
  const r = await twoCores(1.25, false)
  const join = 40 / 24
  try {
    await vi.waitFor(() => expect(blocked).toHaveBeenCalledOnce())
    expect(painted(98)!.until).toBeCloseTo(join + 1 / 120)
    r.tick(join + lag)
    expect(mock.paint.mock.calls[0]![6]()).toBe(lag < 1 / 120)
  } finally { release.resolve() }
  await vi.waitFor(() => expect(r.frames().some(p => p.from >= 1.75)).toBe(true))
  const delivered = r.frames().filter(p => 'k' in p.image && p.image.k === 98)
  expect(delivered).toHaveLength(lag < 1 / 120 ? 1 : 0)
  expect(closed).toHaveBeenCalledTimes(lag < 1 / 120 ? 0 : 1)
  expect(follow).toHaveBeenCalledOnce()
  expect(mock.begin).toHaveBeenCalledOnce()
  expect(mock.close).not.toHaveBeenCalled()
})

it('hands off a delayed 120 fps section before reducing the rate for an expired whole drawing', async () => {
  let now = 0
  vi.stubGlobal('performance', { now: () => now })
  const release = Promise.withResolvers<void>(), blocked = vi.fn()
  const follow = vi.fn((shot: PlaybackShot) => { painting!.shot = shot; return true })
  const open = mock.begin.getMockImplementation()!
  mock.begin.mockImplementation(async (...args) => ({ ...await open(...args), follow }))
  mock.draw.mockImplementation(async (k: number) => {
    const interval = painted(k)
    // The lead shrinks once at 190. No later output from this section can go on screen.
    if (k === 189) now = 60
    if (k === 194) { blocked(); await release.promise }
    return interval && { ...interval, image: { k, close() {} } }
  })
  const r = await twoCores(1.25, false, 0, 120)
  try {
    await vi.waitFor(() => expect(blocked).toHaveBeenCalledOnce())
    now = 180
    r.tick(1.68)
  } finally { release.resolve() }
  await vi.waitFor(() => expect(r.frames().some(p => p.from >= 1.75)).toBe(true))
  expect(follow).toHaveBeenCalledOnce()
  expect(mock.begin).toHaveBeenCalledOnce()
  expect(mock.close).not.toHaveBeenCalled()
  expect(r.frames().every(p => p.pictureRate === 120)).toBe(true)
})

it('carries the verified display reader across adjacent sections of a pan', async () => {
  const follow = vi.fn(() => true)
  mock.begin.mockImplementation(async () => ({ close: mock.close, draw: mock.draw, prime: mock.prime, resume: mock.resume, follow }))
  const r = await twoCores(1.25, false)
  await vi.waitFor(() => expect(r.frames().some((p) => p.from >= 1.75)).toBe(true))
  expect(follow).toHaveBeenCalledOnce()
  expect(follow).toHaveBeenCalledWith(expect.objectContaining({ first: 99, frames: [32, 79] }))
  expect(mock.begin).toHaveBeenCalledOnce()
  expect(mock.close).not.toHaveBeenCalled()
  expect(r.frames().map((p) => Math.round(p.from * 60))).toEqual(expect.arrayContaining([98, 99, 100]))
})

it.for([true, false])('keeps the source at a two-pixel disagreement, delayed %s', async (delay) => {
  mock.draw.mockImplementation(async (k: number) => ({
    from: k / 60, to: (k + 1) / 60, at: k / 60, until: (k + 1.75) / 60, notBefore: 0, image: { close: vi.fn() },
  }))
  const r = await twoCores(5, delay)
  await vi.waitFor(() => expect(mock.draw).toHaveBeenCalledWith(96, 'bt709', 'off'))
  r.ready.resolve()
  await vi.waitFor(() => expect(mock.begin).toHaveBeenCalledTimes(2))
  expect(mock.draw.mock.calls.some(([k]) => k === 97 || k === 98)).toBe(false)
  // The last picture before the held ones is gone when their time begins.
  expect(r.frames().filter((p) => p.from >= 94 / 60 && p.from < 97 / 60).map((p) => Math.round((p.until - p.to) * 6000) / 100)).toEqual([0.75, 0.75, 0])
  expect(r.last()?.plans.map((p) => p.heldOutputs)).toEqual([[97, 98], [0, 2]])
  const right = mock.begin.mock.calls[1]![1] as Shot
  expect(right.moved?.held?.map((v) => v.k)).toEqual([0, 2])
  expect(right.moved?.held?.map((v) => v.t)).toEqual([99 * 2 / 5 - 32, 101 * 2 / 5 - 32])
  r.tick(1.5, 2, false)
  await vi.waitFor(() => expect(r.last()?.plans).toEqual([]))
  r.tick(1.5, 3, true)
  await vi.waitFor(() => expect(r.last()?.plans.map((p) => p.heldOutputs)).toEqual([[97, 98], [0, 2]]))
  expect(mock.draw.mock.calls.some(([k]) => k === 97 || k === 98)).toBe(false)
  r.fail('stop')
})

it.for([[30, 50, 50, 2], [36, 60, 60, 3], [40, 66, 67, 4], [48, 79, 80, 4], [60, 99, 100, 5], [120, 198, 200, 10]] as const)(
  'counts the pictures of each section at %i a second, and keeps up to two drawings of them ready', async ([pictures, left, right, most]) => {
  mock.draw.mockImplementation(async (k: number) => ({ ...painted(k), image: { close: vi.fn() } }))
  const r = await twoCores(1.25, false, 0, pictures)
  await nextTurn()
  expect(r.sent.filter((m) => m.type === 'shot').map((m) => [m.outputs, m.piece?.index])).toEqual([[left, 0], [right, 1]])
  expect(r.last()?.plans.map((p) => [p.outputs, p.heldOutputs])).toEqual([[left, []], [right, []]])
  // Playback is at 1.5 s, where the first section still has pictures. The page gets those of 300 ms.
  const sent = r.frames().at(-1)!
  expect(sent.from).toBeLessThanOrEqual(1.8)
  expect(sent.to).toBeGreaterThan(1.8 - 1 / 24)
  const ready = (await Promise.all(mock.draw.mock.results.map((x) => x.value))).filter((p) => p.from > sent.from)
  expect(ready).toHaveLength(most)
  r.fail('stop')
})

// The pictures of the last drawing before the join, and those on either side of it that are not a whole drawing. 70 and 85 would
// be one at 60 pictures a second.
it.for([
  { pictures: 36, begin: 8, last: [70, 71], left: [70, 71], right: [], whole: 72 },
  { pictures: 36, begin: 1, last: [60], left: [], right: [0, 1], whole: 63 },
  { pictures: 48, begin: 4, last: [85, 86], left: [85], right: [0], whole: 88 },
  { pictures: 120, begin: 0, last: [193, 194, 195, 196, 197], left: [193, 194, 196, 197], right: [0, 1, 3, 4], whole: 200 },
].flatMap((x) => [{ ...x, delay: true }, { ...x, delay: false }]))(
  'waits for the later section with every picture of a drawing, and holds those between drawings at a bad join, at $pictures a second from drawing $begin, delayed $delay', async ({ pictures, begin, last, left, right, whole, delay }) => {
  const step = stepAt(pictures as PictureRate), first = last.at(-1)! + 1
  const good = await twoCores(1.25, delay, begin, pictures as PictureRate)
  if (delay) {
    await vi.waitFor(() => expect(mock.draw).toHaveBeenCalledWith(last[0]! - 1, 'bt709', 'off'))
    expect(good.last()?.plans[0]?.heldOutputs).toEqual(last.map((k) => k - outputSpan([begin, begin + 39], 0, false, step).first))
    expect(mock.draw.mock.calls.some(([k]) => k >= last[0]!)).toBe(false)
    good.ready.resolve()
  }
  await vi.waitFor(() => expect(mock.draw).toHaveBeenCalledWith(first + 4, 'bt709', 'off'))
  expect(good.last()?.plans.map((p) => [p.piece, p.heldOutputs])).toEqual([[0, []], [1, []]])
  expect(mock.draw.mock.calls.map(([k]) => k)).toEqual(expect.arrayContaining([...last, first, first + 1, first + 2]))
  good.fail('stop')
  mock.draw.mockClear()
  mock.begin.mockClear()
  mock.draw.mockImplementation(async (k: number) => ({
    from: k / pictures, to: (k + 1) / pictures, at: k / pictures, until: (k + 1.75) / pictures, notBefore: 0, image: { close: vi.fn() },
  }))
  const bad = await twoCores(5, delay, begin, pictures as PictureRate)
  bad.ready.resolve()
  await vi.waitFor(() => expect(mock.begin).toHaveBeenCalledTimes(2))
  const next = mock.begin.mock.calls[1]![1] as Shot, from = mock.begin.mock.calls[0]![1].first
  await vi.waitFor(() => expect(mock.draw).toHaveBeenCalledWith(whole, 'bt709', 'off'))
  expect(bad.last()?.plans.map((p) => p.heldOutputs)).toEqual([left.map((k) => k - from), right])
  expect([next.first, next.moved?.held?.map((v) => v.t)]).toEqual([first, right.map((i) => (first + i) * step[0] / step[1] - 32 - begin)])
  // Once more, with both sections known from the start. The picture before the held ones is gone when their time begins.
  mock.draw.mockClear()
  bad.tick(1.5 + begin / 24, 2)
  await vi.waitFor(() => expect(mock.draw).toHaveBeenCalledWith(whole, 'bt709', 'off'))
  expect(last.filter((k) => mock.draw.mock.calls.some(([drawn]) => drawn === k))).toEqual(last.filter((k) => !left.includes(k)))
  const before = bad.frames().find((p) => p.epoch === 2 && Math.round(p.from * pictures) === last[0]! - 1)!
  expect(before.until === before.to).toBe(left.includes(last[0]!))
})

it.for([true, false])('keeps the whole instant at a disputed join following an odd start, delayed %s', async (delay) => {
  const r = await twoCores(5, delay, 1)
  if (delay) {
    await vi.waitFor(() => expect(mock.draw).toHaveBeenCalledWith(98, 'bt709', 'off'))
    expect(r.last()?.plans[0]?.heldOutputs).toEqual([97, 98, 99])
    r.ready.resolve()
  }
  await vi.waitFor(() => expect(mock.begin).toHaveBeenCalledTimes(2))
  expect(r.last()?.plans.map((p) => p.heldOutputs)).toEqual([[97, 99], [0, 1]])
  expect(mock.draw).toHaveBeenCalledWith(100, 'bt709', 'off')
  expect(mock.draw.mock.calls.some(([k]) => k === 99 || k === 101)).toBe(false)
})

it.for([true, false])('respects a disputed tail on a repeated clock reading, delayed %s', async (delay) => {
  const ready = planCores(5, delay, 1)
  actualIntervals()
  const { client, canvas, tick, shown } = await playback(0, 1, 300)
  const last = 40 / 24 - 0.001
  try {
    for (let i = 0; i <= 83; i++) {
      if (i === 76) {
        expect(client.plans()).toHaveLength(delay ? 1 : 2)
        ready.resolve()
      }
      await tick(i, 50, last - (83 - i) * 0.02)
    }
    expect(client.plans().map((p) => p.heldOutputs)).toEqual([[97, 99], [0, 1]])
    expect(shown.at(-1)).toBe(98)
    expect(canvas.hidden).toBe(false)
    // One millisecond before frame 40. A second refresh can predict past
    // the held output 99 into 100 while the media clock has not moved.
    await tick(84, 50, last)
    expect(canvas.hidden).toBe(true)
    await tick(85, 50, 40 / 24 + 0.01)
    expect(canvas.hidden).toBe(true)
    expect(shown).not.toContain(100)
    for (let i = 86; i <= 96; i++) await tick(i, 50)
    expect(shown.at(-1)).toBeGreaterThan(104)
    expect(canvas.hidden).toBe(false)
  } finally {
    client.destroy()
  }
})

it('releases the first core unchanged if the second cannot convert', async () => {
  const r = await twoCores(undefined, true)
  r.ready.resolve()
  await vi.waitFor(() => expect(mock.draw).toHaveBeenCalledWith(98, 'bt709', 'off'))
  expect(r.last()?.plans).toHaveLength(1)
  expect(r.last()?.plans[0]?.heldOutputs).toEqual([])
  expect(mock.begin).toHaveBeenCalledOnce()
})

it('sends a picture that was drawn late for as long as the page can still show it, and goes on with the next', async () => {
  const late = Promise.withResolvers<void>()
  mock.draw.mockImplementation(async (k: number) => {
    if (k === 15) await late.promise
    return { from: k / 60, to: (k + 1) / 60, at: k / 60, until: (k + 1.75) / 60, notBefore: 0, image: { close: vi.fn() } }
  })
  const { handle, frames } = setup()
  handle(clock(1, 0.1))
  handle(fragment(0, 73))
  await vi.waitFor(() => expect(mock.draw).toHaveBeenCalledWith(15, 'bt709', 'off'))
  // Its own time is over, and the page would still show it.
  handle(clock(1, 16.5 / 60))
  late.resolve()
  await vi.waitFor(() => expect(frames().map((p) => Math.round(p.from * 60)).slice(0, 2)).toEqual([15, 16]))
})

// Two approved pans in a row: source frames 0 to 23 (0 s to 1 s) and 24 to 47 (1 s to 2 s).
const twoPans = (take?: Decision['take']) => {
  const firsts: number[] = []
  mock.open.mockImplementationOnce(async (_g: unknown, s: Window, hooks: { decision: (d: Decision) => void }) => ({
    destroy: mock.release, pause: mock.pause, lead: mock.lead,
    scan: async (g: Group) => {
      if (g.first) return
      const base = frameOffset(s)
      for (const [first, last] of [[0, 23], [24, 47]] as const) {
        const span = outputsIn(base + first, base + last, base + s.next, [2, 5])
        firsts.push(span.first)
        hooks.decision({ first, last, reason: 'moved', take: first ? undefined : take, shot: {
          frames: [first, last], verdict: 'moved', ...span, moved: { tracks: [], lead: 0, tau: 0.02 },
        } })
      }
    },
  }))
  return firsts
}

it.for(['prime', 'draw'] as const)('keeps converting the next pan after a refused display %s and retries that shot only after a seek', async (step) => {
  const release = vi.fn()
  const firsts = twoPans(() => ({ pictures: vi.fn() as unknown as Pictures, release }))
  const earlier = (k: number) => k < firsts[1]!
  mock.prime.mockImplementation(async (k: number) => {
    if (step === 'prime' && earlier(k)) throw new UnverifiedPictures(REFUSED)
  })
  mock.draw.mockImplementation(async (k: number) => {
    if (step === 'draw' && earlier(k)) throw new UnverifiedPictures(REFUSED)
    return { from: k / 60, to: (k + 1) / 60, at: k / 60, until: (k + 1) / 60, notBefore: 0, image: { close: vi.fn() } }
  })
  const { handle, sent, frames } = setup()
  const latest = () => sent.filter((m) => m.type === 'plans').at(-1)
  const tries = () => mock[step].mock.calls.filter(([k]) => earlier(k as number)).length
  handle(clock(1, 0.2))
  handle(fragment(0, 96))
  await vi.waitFor(() => expect(tries()).toBe(1))
  await vi.waitFor(() => expect(latest()?.decisions[0]).toMatchObject({ start: 0, converted: false, reason: 'unverified pictures' }))
  expect(mock.close).toHaveBeenCalled()
  // The refused shot's retained pixels are freed at once, after its display source closed.
  expect(release).toHaveBeenCalledOnce()
  expect(mock.close).toHaveBeenCalledBefore(release)
  expect(latest()?.plans.map((p) => p.start)).toEqual([1])
  // Playback reaches the second pan without a seek. The refused pan is not read again in this epoch.
  for (const time of [0.5, 0.9, 1.05, 1.2]) {
    handle(clock(1, time))
    await nextTurn()
  }
  await vi.waitFor(() => expect(frames().some((p) => p.join.shot === 24)).toBe(true))
  expect(frames().every((p) => p.join.shot === 24)).toBe(true)
  expect(release.mock.invocationCallOrder[0]).toBeLessThan(mock.begin.mock.invocationCallOrder[1]!)
  expect(tries()).toBe(1)
  expect(mock.begin).toHaveBeenCalledTimes(2)
  expect(mock.display).not.toHaveBeenCalled()
  expect(sent.some((m) => m.type === 'original')).toBe(false)
  // A seek starts a new epoch, in which the shot is tried again. On the page a seek keeps the revision.
  handle({ ...clock(2, 0.2), revision: 1 })
  await vi.waitFor(() => expect(tries()).toBe(2))
  expect(sent.filter((m) => m.type === 'plans').some((m) => m.plans.length === 2)).toBe(true)
  await vi.waitFor(() => expect(latest()?.decisions[0]).toMatchObject({ converted: false, reason: 'unverified pictures' }))
  expect(sent.some((m) => m.type === 'original')).toBe(false)
})

it('converts a refused shot again after a seek and forgets the refusal there', async () => {
  const firsts = twoPans()
  let refused = 0
  mock.draw.mockImplementation(async (k: number) => {
    if (k < firsts[1]! && !refused++) throw new UnverifiedPictures(REFUSED)
    return { from: k / 60, to: (k + 1) / 60, at: k / 60, until: (k + 1) / 60, notBefore: 0, image: { close: vi.fn() } }
  })
  const { handle, sent, frames } = setup()
  const plans = () => sent.filter((m) => m.type === 'plans')
  handle(clock(1, 0.2))
  handle(fragment(0, 96))
  await vi.waitFor(() => expect(plans().at(-1)?.decisions[0]).toMatchObject({ converted: false, reason: 'unverified pictures' }))
  handle({ ...clock(2, 0.2), revision: 1 })
  await vi.waitFor(() => expect(frames().some((p) => p.epoch === 2 && p.join.shot === 0)).toBe(true))
  expect(plans().at(-1)?.decisions[0]).toMatchObject({ start: 0, converted: true })
  // The shot is selected once in the new epoch, not again on every clock.
  const count = plans().length
  for (const time of [0.25, 0.3, 0.35, 0.4]) {
    handle({ ...clock(2, time), revision: 1 })
    await nextTurn()
  }
  expect(plans().length - count).toBeLessThanOrEqual(1)
  expect(sent.some((m) => m.type === 'original')).toBe(false)
})

it('returns to the original when the graphics device is lost', async () => {
  const lost = Promise.withResolvers<void>()
  mock.device.mockResolvedValueOnce({ device: { lost: lost.promise, addEventListener: vi.fn(), destroy: vi.fn() } })
  const { handle, sent } = setup()
  handle(fragment(0, 73))
  await nextTurn()
  expect(sent.some((m) => m.type === 'original')).toBe(false)
  lost.resolve()
  await nextTurn()
  expect(sent.filter((m) => m.type === 'original')).toEqual([{ type: 'original', reason: 'The graphics device was lost.' }])
})

it('returns to the original on an error of the graphics device, and says which', async () => {
  const addEventListener = vi.fn()
  mock.device.mockResolvedValueOnce({ device: { lost: new Promise(() => {}), addEventListener, destroy: vi.fn() } })
  const { handle, sent } = setup()
  handle(fragment(0, 73))
  await nextTurn()
  addEventListener.mock.calls.find(([type]) => type === 'uncapturederror')![1]({ error: { message: 'Out of memory\nat queue' } })
  expect(sent.filter((m) => m.type === 'original')).toEqual([{ type: 'original', reason: 'The graphics device reported an error: Out of memory' }])
})

it.for(['prime', 'draw'] as const)('still ends the run on any other error from the display %s', async (step) => {
  mock[step].mockRejectedValue(new Error('device failed'))
  const { handle, sent, frames } = setup()
  handle(clock(1, 0.2))
  handle(fragment(0, 73))
  await vi.waitFor(() => expect(sent.filter((m) => m.type === 'original')).toEqual([{ type: 'original', reason: 'device failed' }]))
  expect(mock.display).toHaveBeenCalledOnce()
  expect(frames()).toEqual([])
  handle(clock(1, 0.3))
  await nextTurn()
  expect(mock[step]).toHaveBeenCalledOnce()
})

it('hides the canvas where the pictures of a refused pan stop, and the run goes on', async () => {
  eightSecondPan((k) => k >= 300 ? Promise.reject(new UnverifiedPictures(REFUSED)) : undefined)
  const { client, canvas, video, shown, tick } = await playback(0, 1, 300)
  let entries = 0, last = 0, visible = false
  for (let i = 0; i < 9 * 120; i++) {
    await tick(i, 120)
    if (!canvas.hidden) {
      if (!visible) entries++
      last = video.currentTime
    }
    visible = !canvas.hidden
  }
  expect(entries).toBe(1)
  // The last picture sent, output 299, covers 5 s to 5 s plus one output. The canvas hides at its end.
  expect(Math.max(...shown)).toBe(299)
  expect(last).toBeGreaterThan(4.9)
  expect(last).toBeLessThanOrEqual(5 + 1 / 60 + 1e-9)
  expect(client.decisions()).toEqual([expect.objectContaining({ converted: false, reason: 'unverified pictures' })])
  expect(client.plans()).toEqual([])
  expect(client.stats()).toMatchObject({ runs: 1 })
  client.destroy()
})

it('does not flash the two pictures of a late entry whose pan the display then refused', async () => {
  // Playback is at 2.68 s inside the 8 s pan. Two pictures are sent, then the third read is refused.
  let count = 0
  eightSecondPan(() => ++count < 3 ? undefined : Promise.reject(new UnverifiedPictures(REFUSED)))
  const { client, canvas, shown, tick } = await playback(2.68, 1, 300)
  let entries = 0, visible = false
  for (let i = 0; i < 240; i++) {
    await tick(i, 120)
    if (!canvas.hidden && !visible) entries++
    visible = !canvas.hidden
  }
  expect(count).toBe(3)
  expect(client.stats().received).toBe(2)
  // Without a buffered run the page must not switch surfaces for the pictures already sent.
  expect(entries).toBe(0)
  expect(shown).toEqual([])
  expect(client.decisions()).toEqual([expect.objectContaining({ converted: false, reason: 'unverified pictures' })])
  client.destroy()
})

it('accepts appends while hidden, scans when visible and releases the display GPU before replay', async () => {
  const { handle, sent, frames } = setup()
  handle({ ...clock(1, 0, false), background: true })
  handle(fragment(0, 73))
  handle({ type: 'end' })
  await new Promise((resolve) => setTimeout(resolve, 0))
  expect(sent.filter((m) => m.type === 'received')).toHaveLength(1)
  expect(mock.native).not.toHaveBeenCalled()
  expect(mock.device).not.toHaveBeenCalled()
  handle(clock(2, 0, false))
  await vi.waitFor(() => expect(mock.destroyed).toHaveBeenCalledExactlyOnceWith(1))
  expect(mock.begin).not.toHaveBeenCalled()
  handle(clock(3, 0))
  await vi.waitFor(() => expect(frames().length).toBeGreaterThan(0))
  handle({ ...clock(4, 0.3, false), background: true })
  await vi.waitFor(() => expect(mock.destroyed).toHaveBeenCalledWith(2))
  expect(mock.display).toHaveBeenCalledOnce()
  handle(clock(5, 0.5))
  await vi.waitFor(() => expect(frames().some((p) => p.epoch === 5)).toBe(true))
  handle({ ...clock(6, 3, false), ended: true })
  await vi.waitFor(() => expect(mock.destroyed).toHaveBeenCalledWith(3))
  expect(mock.display).toHaveBeenCalledTimes(2)
  handle(clock(7, 0.2))
  await vi.waitFor(() => expect(frames().some((p) => p.epoch === 7)).toBe(true))
  expect(mock.open).toHaveBeenCalledOnce()
  expect(mock.paint).toHaveBeenCalledTimes(3)
  expect(sent.filter((m) => m.type === 'original')).toEqual([])
})

it('holds the scan between submissions, wakes it on return and releases it at the end even if hidden', async () => {
  const { handle } = setup()
  handle(clock(1, 0))
  handle(fragment(0, 73))
  await vi.waitFor(() => expect(mock.scan).toHaveBeenCalledOnce())
  const hooks = mock.open.mock.calls[0]![2]
  handle({ ...clock(2, 0.2, false), background: true })
  let resumed = false
  const waiting = hooks.yield() as Promise<void>
  expect(waiting).toBeInstanceOf(Promise)
  void waiting.then(() => { resumed = true })
  handle(fragment(73, 24))
  await new Promise((resolve) => setTimeout(resolve, 0))
  expect(resumed).toBe(false)
  expect(mock.scan).toHaveBeenCalledOnce()
  handle(clock(3, 0.2, false))
  await vi.waitFor(() => expect(mock.scan).toHaveBeenCalledTimes(2))
  expect(resumed).toBe(true)
  handle({ ...clock(4, 0.2, false), background: true })
  const paused = hooks.yield()
  handle({ type: 'end' })
  handle({ ...clock(5, 4, false), background: true, ended: true })
  await paused
  await vi.waitFor(() => expect(mock.release).toHaveBeenCalledOnce())
  expect(mock.scan).toHaveBeenCalledTimes(2)
  expect(hooks.active()).toBe(false)
})

it.for(['draw', 'hide', 'close'])('gives display priority through a change of visibility (%s)', async (action) => {
  const { handle, fail } = setup()
  const painting = Promise.withResolvers<void>()
  mock.prime.mockReturnValueOnce(painting.promise)
  handle(clock(1, 0, false))
  handle(fragment(0, 73))
  await nextTurn()
  const hooks = mock.open.mock.calls[0]![2]
  expect(hooks.yield()).toBeUndefined()
  handle({ ...clock(2, 0.2, false), background: true })
  await nextTurn()
  const resumed = vi.fn()
  const waiting = hooks.yield().then(resumed)
  if (action === 'close') {
    fail(new Error('stopped'))
    await expect(waiting).rejects.toThrow('Closed')
    expect(resumed).not.toHaveBeenCalled()
    expect(() => hooks.yield()).toThrow('Closed')
    return
  } else {
    handle(clock(3, 0.2))
    await nextTurn()
    expect(mock.prime).toHaveBeenCalledOnce()
    expect(resumed).not.toHaveBeenCalled()
    if (action === 'hide') handle({ ...clock(4, 0.2, false), background: true })
    painting.resolve()
    await nextTurn()
    if (action === 'hide') {
      expect(resumed).not.toHaveBeenCalled()
      handle(clock(5, 0.2, false))
    }
  }
  await nextTurn()
  expect(resumed).toHaveBeenCalledOnce()
  await waiting
})

it('holds the scan through a foreground draw queued behind an earlier picture', async () => {
  const { handle } = setup()
  const before = Promise.withResolvers<void>(), after = Promise.withResolvers<void>()
  mock.prime.mockReturnValueOnce(before.promise).mockReturnValueOnce(after.promise)
  handle(clock(1, 0.2))
  handle(fragment(0, 73))
  await nextTurn()
  expect(mock.prime).toHaveBeenCalledOnce()
  const hooks = mock.open.mock.calls[0]![2]
  const resumed = vi.fn()
  handle({ ...clock(2, 0.2, false), background: true })
  const waiting = hooks.yield().then(resumed)
  handle(clock(3, 0.2))
  before.resolve()
  await nextTurn()
  const count = mock.prime.mock.calls.length
  const early = resumed.mock.calls.length
  after.resolve()
  await nextTurn()
  expect(count).toBe(2)
  expect(early).toBe(0)
  expect(resumed).toHaveBeenCalledOnce()
  await waiting
})

const pausedAt = (epoch: number, time: number): Clock => ({ ...clock(epoch, time, false), paused: true })

it('uses a finished scan device only when the nearby paused pan starts', async () => {
  vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] })
  try {
    const { handle, frames, sent } = setup(-9.5)
    handle(pausedAt(1, 0))
    handle(fragment(0, 24))
    handle({ type: 'end' })
    await nextTurn()
    expect(mock.release).toHaveBeenCalledOnce()
    expect(mock.destroyed).not.toHaveBeenCalled()
    expect(mock.paint).not.toHaveBeenCalled()
    handle(clock(1, 0.3))
    await nextTurn()
    expect(mock.device).toHaveBeenCalledOnce()
    expect(mock.paint.mock.calls[0]![0]).toBe(mock.open.mock.calls[0]![0])
    expect(frames().length).toBeGreaterThan(0)
    vi.advanceTimersByTime(6000)
    expect(mock.destroyed).not.toHaveBeenCalled()
    handle({ ...clock(2, 0.5, false), background: true })
    await nextTurn()
    expect(mock.destroyed).toHaveBeenCalledExactlyOnceWith(1)
    expect(sent.some((m) => m.type === 'original')).toBe(false)
  } finally { vi.useRealTimers() }
})

it.for(['seek', 'hidden', 'end', 'dispose', 'timeout', 'original', 'stall'])('releases a finished scan device without a painter on %s', async (how) => {
  vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] })
  try {
    const { handle } = setup(-9.5)
    handle(pausedAt(1, 0))
    handle(fragment(0, 24))
    handle({ type: 'end' })
    await nextTurn()
    expect(mock.destroyed).not.toHaveBeenCalled()
    if (how === 'seek') handle(pausedAt(2, 0.15))
    if (how === 'hidden') handle({ ...pausedAt(1, 0), background: true })
    if (how === 'end') handle({ ...pausedAt(1, 0), ended: true })
    if (how === 'dispose') handle({ type: 'give-end', from: 0, to: 0 })
    if (how === 'original') handle({ ...pausedAt(1, 0), mode: 'original', revision: 2 })
    if (how === 'stall') handle(clock(1, 0, false))
    if (how === 'timeout') vi.advanceTimersByTime(3000)
    await nextTurn()
    expect(mock.destroyed).toHaveBeenCalledExactlyOnceWith(1)
    expect(mock.paint).not.toHaveBeenCalled()
    vi.advanceTimersByTime(6000)
    expect(mock.destroyed).toHaveBeenCalledOnce()
    expect(vi.getTimerCount()).toBe(0)
  } finally { vi.useRealTimers() }
})

it.for(['next pan', 'late error'])('discards the offered device before display in the same epoch on %s', async (why) => {
  twoPans()
  const { handle, frames } = setup()
  handle(pausedAt(1, 0))
  handle(fragment(0, 48))
  handle({ type: 'end' })
  await nextTurn()
  expect(mock.release).toHaveBeenCalledOnce()
  expect(mock.destroyed).not.toHaveBeenCalled()
  const device = mock.open.mock.calls[0]![0]
  const time = why === 'next pan' ? 1.1 : 0.1
  if (why === 'next pan') {
    handle(pausedAt(1, time))
    await nextTurn()
    expect(mock.destroyed).toHaveBeenCalledExactlyOnceWith(1)
  } else device.uncaptured.push('delayed scan error')
  expect(mock.paint).not.toHaveBeenCalled()
  handle(clock(1, time))
  await nextTurn()
  expect(mock.device).toHaveBeenCalledTimes(2)
  expect(mock.destroyed).toHaveBeenCalledExactlyOnceWith(1)
  expect(mock.paint.mock.calls[0]![0]).not.toBe(device)
  expect(frames().length).toBeGreaterThan(0)
  expect(frames()[0]!.join.shot).toBe(why === 'next pan' ? 24 : 0)
  handle({ type: 'give-end', from: 0, to: 0 })
  expect(mock.destroyed.mock.calls).toEqual([[1], [2]])
})

it('does not hand off a finished scan device to a display that is opening', async () => {
  const pending = Promise.withResolvers<void>(), cleanup = Promise.withResolvers<void>()
  const open = mock.device.getMockImplementation()!
  mock.device.mockImplementationOnce(open).mockImplementationOnce(async () => {
    const result = await open()
    await pending.promise
    return result
  })
  mock.release.mockReturnValueOnce(cleanup.promise)
  const { handle } = setup()
  handle(clock(1, 0))
  handle(fragment(0, 24))
  handle({ type: 'end' })
  await nextTurn()
  expect(mock.device).toHaveBeenCalledTimes(2)
  expect(mock.paint).not.toHaveBeenCalled()
  handle(pausedAt(1, 0))
  cleanup.resolve()
  await nextTurn()
  expect(mock.destroyed).toHaveBeenCalledExactlyOnceWith(1)
  pending.resolve()
  await nextTurn()
  handle({ type: 'give-end', from: 0, to: 0 })
  expect(mock.destroyed.mock.calls).toEqual([[1], [2]])
})

it.for(['idle', 'adopted'])('stops on a lost finished scan device while %s', async (when) => {
  const lost = Promise.withResolvers<void>(), destroy = vi.fn()
  mock.device.mockResolvedValueOnce({ uncaptured: [], device: { lost: lost.promise, destroy, addEventListener: vi.fn() } })
  const { handle, sent } = setup()
  handle(pausedAt(1, 0))
  handle(fragment(0, 24))
  handle({ type: 'end' })
  await nextTurn()
  if (when === 'adopted') handle(clock(1, 0))
  await nextTurn()
  lost.resolve()
  await nextTurn()
  handle(clock(2, 0.1))
  await nextTurn()
  expect(sent.filter((m) => m.type === 'original')).toEqual([{ type: 'original', reason: 'The graphics device was lost.' }])
  expect(destroy).toHaveBeenCalledOnce()
  expect(mock.device).toHaveBeenCalledOnce()
})

it('uses a fresh display for an approved pan after a scoped error during a buffered recheck', async () => {
  const span = { frames: [24, 47] as [number, number], first: 60, outputs: 59 }
  const linked = { tracks: [], lead: 0, tau: 0.02, kind: { native: true, format: 'I420', matrix: 'bt709' } as const }
  const open = mock.open.getMockImplementation()!
  mock.open.mockImplementationOnce(async (gpu, s, hooks) => {
    const reader = await open(gpu, s, hooks)
    return { ...reader, scan: async (g: Group, ...other: unknown[]) => {
      await reader.scan(g, ...other)
      if (!g.first) hooks.decision({ first: 24, last: 47, reason: 'layers',
        deferred: { span, linked, share: 0.1, reason: 'layers' }, independentShare: 0.1 })
    } }
  })
  mock.recheck.mockImplementationOnce(async (gpu) => { gpu.uncaptured.push('scoped validation error') })
  const { handle, frames } = setup()
  handle({ ...pausedAt(1, 0), mode: 'keep' })
  handle(fragment(0, 73))
  await nextTurn()
  expect(mock.recheck).toHaveBeenCalledOnce()
  handle(pausedAt(2, 0))
  handle({ type: 'end' })
  await nextTurn()
  expect(mock.release).toHaveBeenCalledOnce()
  handle(clock(2, 0))
  await nextTurn()
  expect(mock.paint).toHaveBeenCalledOnce()
  expect(mock.paint.mock.calls[0]![0]).not.toBe(mock.recheck.mock.calls[0]![0])
  expect(mock.destroyed).toHaveBeenCalledExactlyOnceWith(1)
  expect(frames().length).toBeGreaterThan(0)
  handle({ type: 'give-end', from: 0, to: 0 })
})

it('keeps the existing drawing claim across a finished scan device handoff', async () => {
  const release = vi.fn(), take = vi.fn(() => ({ pictures: vi.fn() as unknown as Pictures, release }))
  twoPans(take)
  const { handle, frames } = setup()
  handle(pausedAt(1, 0))
  handle(fragment(0, 48))
  handle({ type: 'end' })
  await nextTurn()
  expect(take).toHaveBeenCalledOnce()
  handle(clock(1, 0))
  await nextTurn()
  expect(frames().length).toBeGreaterThan(0)
  expect(mock.device).toHaveBeenCalledOnce()
  expect(take).toHaveBeenCalledOnce()
  expect(release).not.toHaveBeenCalled()
  handle({ ...clock(2, 0.1, false), background: true })
  await nextTurn()
  expect(release).toHaveBeenCalledOnce()
  expect(mock.close).toHaveBeenCalledBefore(release)
})

it.for(['distant', 'stall', 'original', 'interrupted'])('does not offer a finished scan device when %s', async (why) => {
  const cleanup = Promise.withResolvers<void>()
  mock.release.mockReturnValueOnce(cleanup.promise)
  const { handle } = setup(why === 'distant' ? -7 : -10)
  handle(why === 'stall' ? clock(1, 0, false) : { ...pausedAt(1, 0), mode: why === 'original' ? 'original' : 'auto' })
  handle(fragment(0, 24))
  handle({ type: 'end' })
  await nextTurn()
  if (why === 'interrupted') handle(pausedAt(2, 0.1))
  cleanup.resolve()
  await nextTurn()
  expect(mock.destroyed).toHaveBeenCalledExactlyOnceWith(1)
  expect(mock.paint).not.toHaveBeenCalled()
})

it.for([2999, 3000, 4150])('checks the age of a display offer before its timer runs after %i ms', async (elapsed) => {
  vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] })
  const now = vi.spyOn(performance, 'now').mockReturnValue(100)
  try {
    const { handle } = setup()
    handle(pausedAt(1, 0))
    handle(fragment(0, 24))
    handle({ type: 'end' })
    await nextTurn()
    expect(vi.getTimerCount()).toBe(1)
    now.mockReturnValue(100 + elapsed)
    handle(clock(1, 0))
    await nextTurn()
    expect(mock.device).toHaveBeenCalledTimes(elapsed < 3000 ? 1 : 2)
    expect(mock.destroyed).toHaveBeenCalledTimes(elapsed < 3000 ? 0 : 1)
    expect(vi.getTimerCount()).toBe(0)
    handle({ type: 'give-end', from: 0, to: 0 })
    expect(mock.destroyed).toHaveBeenCalledTimes(mock.device.mock.calls.length)
  } finally {
    now.mockRestore()
    vi.useRealTimers()
  }
})

it.for([false, true])('keeps the finished scan device through the last queued pictures, late cleanup %s', async (late) => {
  const cleanup = Promise.withResolvers<void>()
  if (late) mock.release.mockReturnValueOnce(cleanup.promise)
  const { handle, frames } = setup()
  handle(clock(1, 0))
  handle(fragment(0, 73))
  await nextTurn()
  handle({ type: 'end' })
  await nextTurn()
  expect(mock.release).toHaveBeenCalledOnce()
  expect(mock.destroyed).not.toHaveBeenCalled()
  for (const time of [0.23, 0.47, 0.71, 0.82, 0.93]) {
    handle(clock(1, time))
    await nextTurn()
  }
  expect(mock.close).toHaveBeenCalledOnce()
  expect(frames().at(-1)?.to).toBeGreaterThan(0.93)
  cleanup.resolve()
  await nextTurn()
  expect(mock.destroyed).not.toHaveBeenCalled()
  handle(clock(1, 1))
  await nextTurn()
  expect(mock.destroyed).toHaveBeenCalledExactlyOnceWith(1)
  handle({ type: 'give-end', from: 0, to: 0 })
  expect(mock.destroyed.mock.calls).toEqual([[1], [2]])
})

it('waits to retire a finished scan device while a separate display is drawing', async () => {
  const { handle, frames } = setup()
  handle(clock(1, 0))
  handle(fragment(0, 73))
  await nextTurn()
  expect(frames().length).toBeGreaterThan(0)
  expect(mock.device).toHaveBeenCalledTimes(2)
  handle({ type: 'end' })
  await nextTurn()
  expect(mock.release).toHaveBeenCalledOnce()
  expect(mock.destroyed).not.toHaveBeenCalled()
  handle(clock(1, 1.1))
  await nextTurn()
  expect(mock.destroyed).toHaveBeenCalledExactlyOnceWith(1)
  expect(mock.display).not.toHaveBeenCalled()
  handle({ type: 'give-end', from: 0, to: 0 })
  expect(mock.destroyed.mock.calls).toEqual([[1], [2]])
})

it.for([
  { time: 5, rate: 1, piece: false, held: true },
  { time: 4, rate: 1, piece: false, held: true },
  { time: 3.99, rate: 1, piece: false, held: false },
  { time: 5, rate: 0.5, piece: false, held: false },
  { time: 3, rate: 2, piece: false, held: true },
  { time: 5, rate: 1, piece: true, held: false },
])('bounds a finished scan device by the remaining pan at $time, rate $rate, section $piece', async ({ time, rate, piece, held }) => {
  vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] })
  try {
    const cleanup = Promise.withResolvers<void>()
    mock.release.mockReturnValueOnce(cleanup.promise)
    eightSecondPan(undefined, piece)
    const { handle } = setup()
    handle({ ...clock(1, time), rate, pieces: piece })
    handle(fragment(0, 240))
    handle({ type: 'end' })
    await nextTurn()
    expect(mock.begin).toHaveBeenCalledOnce()
    cleanup.resolve()
    await nextTurn()
    vi.advanceTimersByTime(60_000)
    expect(mock.destroyed).toHaveBeenCalledTimes(held ? 0 : 1)
    handle({ ...clock(1, 9.1), rate, pieces: piece })
    await nextTurn()
    expect(mock.destroyed.mock.calls.filter(([id]) => id === 1)).toHaveLength(1)
    handle({ type: 'give-end', from: 0, to: 0 })
    expect(mock.destroyed.mock.calls).toEqual([[1], [2]])
  } finally { vi.useRealTimers() }
})

it.for(['pause', 'seek', 'hidden', 'stop', 'lost', 'past', 'rate'])('releases a finished scan device on %s even during a draw', async (how) => {
  const blocked = Promise.withResolvers<void>(), lost = Promise.withResolvers<void>()
  const open = mock.device.getMockImplementation()!
  mock.device.mockImplementationOnce(open).mockResolvedValueOnce({ device: {
    lost: lost.promise, addEventListener: vi.fn(), destroy: () => mock.destroyed(2),
  } })
  eightSecondPan(() => blocked.promise)
  const { handle, sent } = setup()
  handle(clock(1, 5))
  handle(fragment(0, 240))
  handle({ type: 'end' })
  await nextTurn()
  expect(mock.draw).toHaveBeenCalled()
  expect(mock.release).toHaveBeenCalledOnce()
  expect(mock.destroyed).not.toHaveBeenCalled()
  if (how === 'pause') handle(pausedAt(1, 5))
  if (how === 'past') handle(clock(1, 9.1))
  if (how === 'rate') handle({ ...clock(1, 5), rate: 0.5 })
  if (how === 'seek') handle(clock(2, 5.1))
  if (how === 'hidden') handle({ ...pausedAt(1, 5), background: true })
  if (how === 'stop') handle({ type: 'give-end', from: 0, to: 0 })
  if (how === 'lost') {
    lost.resolve()
    await nextTurn()
    expect(sent.filter((m) => m.type === 'original')).toEqual([{ type: 'original', reason: 'The graphics device was lost.' }])
  }
  expect(mock.destroyed.mock.calls.filter(([id]) => id === 1)).toHaveLength(1)
  blocked.resolve()
  await nextTurn()
  handle({ type: 'give-end', from: 0, to: 0 })
  expect(mock.destroyed.mock.calls).toEqual([[1], [2]])
})

it('releases a finished scan device only once if disposal wins the cleanup race', async () => {
  const cleanup = Promise.withResolvers<void>()
  mock.release.mockReturnValueOnce(cleanup.promise)
  const { handle } = setup()
  handle(pausedAt(1, 0))
  handle(fragment(0, 24))
  handle({ type: 'end' })
  await nextTurn()
  expect(mock.release).toHaveBeenCalledOnce()
  handle({ type: 'give-end', from: 0, to: 0 })
  cleanup.resolve()
  await nextTurn()
  expect(mock.destroyed).toHaveBeenCalledExactlyOnceWith(1)
})

it('gives back spare picture buffers once a pause finds the scan waiting for more video', async () => {
  const { handle } = setup()
  handle(clock(1, 0))
  handle(fragment(0, 73))
  await vi.waitFor(() => expect(mock.scan).toHaveBeenCalledOnce())
  await nextTurn()
  // A seek or a stall is not a pause.
  handle(clock(2, 0.2, false))
  await nextTurn()
  expect(mock.trimSpare).not.toHaveBeenCalled()
  for (let i = 0; i < 3; i++) handle(pausedAt(3, 0.2))
  await nextTurn()
  handle(pausedAt(4, 0.2))
  await nextTurn()
  expect(mock.trimSpare).toHaveBeenCalledOnce()
  expect(mock.scan).toHaveBeenCalledOnce()
  // Video that arrives during the pause is still scanned, and its spare buffers go afterwards.
  handle(fragment(73, 24))
  await nextTurn()
  expect(mock.scan).toHaveBeenCalledTimes(2)
  expect(mock.trimSpare).toHaveBeenCalledTimes(2)
  expect(mock.trimSpare.mock.invocationCallOrder[1]).toBeGreaterThan(mock.scan.mock.invocationCallOrder[1]!)
  handle(clock(5, 0.2))
  handle(fragment(97, 24))
  await nextTurn()
  expect(mock.scan).toHaveBeenCalledTimes(3)
  expect(mock.trimSpare).toHaveBeenCalledTimes(2)
  handle(pausedAt(6, 0.4))
  await nextTurn()
  expect(mock.trimSpare).toHaveBeenCalledTimes(3)
  expect(mock.pause).not.toHaveBeenCalled()
})

it.for([true, false])('waits for a scan under way before giving back spare buffers, still paused: %s', async (stays) => {
  const scanning = Promise.withResolvers<void>()
  mock.scan.mockReturnValueOnce(scanning.promise)
  const { handle } = setup()
  handle(clock(1, 0))
  handle(fragment(0, 73))
  await vi.waitFor(() => expect(mock.scan).toHaveBeenCalledOnce())
  handle(fragment(73, 24))
  handle(pausedAt(2, 0.2))
  await nextTurn()
  expect(mock.trimSpare).not.toHaveBeenCalled()
  if (!stays) handle(clock(3, 0.2))
  scanning.resolve()
  await vi.waitFor(() => expect(mock.scan).toHaveBeenCalledTimes(2))
  await nextTurn()
  expect(mock.trimSpare.mock.calls.length > 0).toBe(stays)
  if (stays) expect(mock.trimSpare.mock.invocationCallOrder[0]).toBeGreaterThan(mock.scan.mock.invocationCallOrder[1]!)
})

it('leaves the spare buffers to the release of the analysis at the end and in a hidden tab', async () => {
  const { handle, sent } = setup()
  handle(clock(1, 0))
  handle(fragment(0, 73))
  await vi.waitFor(() => expect(mock.scan).toHaveBeenCalledOnce())
  handle({ ...pausedAt(2, 0.2), background: true })
  await nextTurn()
  expect(mock.pause).toHaveBeenCalledOnce()
  expect(mock.trimSpare).not.toHaveBeenCalled()
  handle({ type: 'end' })
  handle(pausedAt(3, 0.2))
  await vi.waitFor(() => expect(mock.release).toHaveBeenCalledOnce())
  handle(clock(4, 0.2))
  handle(pausedAt(5, 0.3))
  await nextTurn()
  expect(mock.trimSpare).not.toHaveBeenCalled()
  expect(mock.release).toHaveBeenCalledOnce()
  expect(sent.some((m) => m.type === 'original')).toBe(false)
})

it('discards a late native success and waits for a fresh probe when a hidden tab returns', async () => {
  const result = Promise.withResolvers<boolean>()
  const close = vi.fn()
  mock.native.mockImplementationOnce(async (_feed, _first, _signal, live) => {
    await result.promise
    live.keep({ close })
    return true
  })
  const { handle } = setup()
  handle(clock(1, 0))
  handle(fragment(0, 73))
  await vi.waitFor(() => expect(mock.native).toHaveBeenCalledOnce())
  handle({ ...clock(2, 0, false), background: true })
  result.resolve(true)
  await new Promise((resolve) => setTimeout(resolve, 0))
  expect(close).toHaveBeenCalledOnce()
  expect(mock.native).toHaveBeenCalledOnce()
  expect(mock.device).not.toHaveBeenCalled()
  handle(clock(3, 0, false))
  await vi.waitFor(() => expect(mock.scan).toHaveBeenCalledOnce())
  expect(mock.native).toHaveBeenCalledTimes(2)
  expect(mock.device).toHaveBeenCalledOnce()
})

it('does not warm a renderer after opening the reader outlasts its shot', async () => {
  const blocked = Promise.withResolvers<void>()
  const open = mock.begin.getMockImplementation()!
  mock.begin.mockImplementationOnce(async (...args) => { await blocked.promise; return open(...args) })
  const { handle, frames } = setup()
  handle(clock(1, 0.2))
  handle(fragment(0, 73))
  try {
    await vi.waitFor(() => expect(mock.begin).toHaveBeenCalledOnce())
    handle(clock(1, 1))
  } finally { blocked.resolve() }
  await vi.waitFor(() => expect(mock.close).toHaveBeenCalledOnce())
  expect(mock.prime).not.toHaveBeenCalled()
  expect(mock.draw).not.toHaveBeenCalled()
  expect(frames()).toEqual([])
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

it('starts the display input alongside the renderer and lets the reader retry a failed preparation', async () => {
  mock.size = { codedWidth: 7680, codedHeight: 4320 }
  mock.cells.mockRejectedValueOnce(new Error('Try on demand'))
  const { handle } = setup(-6)
  handle({ ...clock(1, 0, false), paused: true })
  handle(fragment(0, 73))
  await vi.waitFor(() => expect(mock.prime).toHaveBeenCalledOnce())
  expect(mock.cells).toHaveBeenCalledExactlyOnceWith(mock.paint.mock.calls[0]![0].device,
    { width: 7680, height: 4320 }, { width: 3840, height: 2160 }, undefined)
  expect(mock.cells.mock.invocationCallOrder[0]).toBeLessThan(mock.paint.mock.invocationCallOrder[0]!)
})

it.for([true, false])('honours the host WASM policy for native display reads at 8K (%s)', async (enabled) => {
  mock.size = { codedWidth: 7680, codedHeight: 4320 }
  mock.portable.mockRejectedValue(new Error('Decoder unavailable'))
  const { handle } = setup(-6, enabled ? '/decoder.wasm' : undefined)
  handle({ ...clock(1, 0, false), paused: true })
  handle(fragment(0, 73))
  await vi.waitFor(() => expect(mock.prime).toHaveBeenCalledOnce())
  expect(mock.portable).toHaveBeenCalledTimes(Number(enabled))
  expect(mock.native).toHaveBeenCalledOnce()
  expect(mock.paint.mock.calls[0]![3]).toBe(enabled)
})

const twoUhdPans = (closer?: Promise<void>) => {
  mock.size = { codedWidth: 3840, codedHeight: 2160 }
  const { handle, sent } = setup(-9)
  const confirmations = () => sent.filter(m => m.type === 'plans').filter(m => m.settled)
  const moved = (first: number): Decision => ({ first, last: first + 23, reason: 'moved', shot: {
    frames: [first, first + 23], verdict: 'moved', ...outputsIn(first, first + 23, 48), moved: { tracks: [], lead: 0, tau: 0.02 },
  } })
  const again = vi.fn(async (_a: number, _b: number, _c: Links, apply: (d: Decision) => void) => {
    await closer
    apply(moved(0))
  })
  const original = mock.open.getMockImplementation()!
  mock.open.mockImplementationOnce(async (g: unknown, s: Window, hooks: { decision: (d: Decision) => void }) => ({
    ...await original(g, s, hooks), again, ready: () => true,
    scan: async () => {
      hooks.decision(closer ? { first: 0, last: 23, reason: 'no move', closer: [] } : moved(0))
      hooks.decision(moved(24))
    },
  }))
  return { handle, sent, confirmations, again }
}

it.for(['approved', 'failed'])('waits for a closer search reopened during display preparation (%s)', async outcome => {
  const prime = Promise.withResolvers<void>(), retry = Promise.withResolvers<void>()
  mock.prime.mockReturnValueOnce(prime.promise)
  const { handle, sent, confirmations, again } = twoUhdPans(retry.promise)
  try {
    handle(pausedAt(1, 1.5))
    handle(fragment(0, 48))
    handle({ type: 'end', confirm: true })
    await nextTurn()
    expect(mock.prime).toHaveBeenCalledOnce()
    expect(again).not.toHaveBeenCalled()
    handle(pausedAt(2, 0))
    await nextTurn()
    expect(again).toHaveBeenCalledOnce()
    prime.resolve()
    await nextTurn()
    expect(confirmations()).toEqual([])
    if (outcome === 'failed') retry.reject(new Error('retry failed'))
    else retry.resolve()
    await nextTurn()
    if (outcome === 'failed') {
      expect(sent.at(-1)).toEqual({ type: 'original', reason: 'retry failed' })
      expect(confirmations()).toEqual([])
    } else {
      expect(confirmations().map(m => m.decisions.map(d => d.converted))).toEqual([[true, true]])
    }
  } finally {
    prime.resolve()
    retry.resolve()
    handle({ type: 'give-end', from: 0, to: 0 })
  }
})

it.for(['refused', 'failed'])('settles only after the last UHD display preparation is %s', async outcome => {
  const { handle, sent, confirmations } = twoUhdPans()
  const first = Promise.withResolvers<void>(), second = Promise.withResolvers<void>()
  mock.prime.mockReturnValueOnce(first.promise).mockReturnValueOnce(second.promise)
  try {
    handle(pausedAt(1, 0))
    handle(fragment(0, 48))
    handle({ type: 'end', confirm: true })
    await nextTurn()
    expect(mock.prime).toHaveBeenCalledOnce()
    expect(confirmations()).toEqual([])
    first.reject(new UnverifiedPictures(REFUSED))
    await nextTurn()
    expect(mock.prime).toHaveBeenCalledTimes(2)
    expect(confirmations()).toEqual([])
    second.reject(outcome === 'refused' ? new UnverifiedPictures(REFUSED) : new Error('display failed'))
    await nextTurn()
    if (outcome === 'failed') {
      expect(sent.at(-1)).toEqual({ type: 'original', reason: 'display failed' })
      expect(confirmations()).toEqual([])
    } else {
      expect(confirmations()).toEqual([expect.objectContaining({ plans: [], decisions: [
        expect.objectContaining({ converted: false }), expect.objectContaining({ converted: false }),
      ] })])
    }
  } finally {
    first.resolve()
    second.resolve()
    handle({ type: 'give-end', from: 0, to: 0 })
  }
})

it('prepares a UHD pan during a visible pause without presenting it or reading twice on play', async () => {
  mock.size = { codedWidth: 3840, codedHeight: 2160 }
  const { handle, frames } = setup(-6)
  handle({ ...clock(1, 0, false), paused: true })
  handle(fragment(0, 73))
  await vi.waitFor(() => expect(mock.prime).toHaveBeenCalledOnce())
  expect(mock.paint.mock.calls[0]![1]).toEqual({ width: 3840, height: 2160 })
  expect(mock.draw).not.toHaveBeenCalled()
  expect(frames()).toHaveLength(0)
  handle(clock(1, 0))
  handle(clock(1, 3.8))
  await vi.waitFor(() => expect(frames().length).toBeGreaterThan(0))
  expect(mock.prime).toHaveBeenCalledOnce()
  expect(frames()[0]!.join.cut).toBe(4)
})

it('prepares one cycle before a large cut and sends it only within the selected lead', async () => {
  mock.size = { codedWidth: 7680, codedHeight: 4320 }
  eightSecondPan()
  const { handle, frames, fail } = setup()
  handle({ ...clock(1, 0.65), bufferMs: 300 })
  handle(fragment(0, 240))
  handle({ type: 'end' })
  await nextTurn()
  expect(mock.draw.mock.calls.map(([k]) => k)).toEqual([59, 60, 61])
  expect(frames()).toHaveLength(0)
  handle({ ...clock(1, 0.701), bufferMs: 300 })
  expect(frames()).toHaveLength(1)
  await nextTurn()
  const ready = mock.draw.mock.calls.length - frames().length
  expect(ready).toBeGreaterThan(0)
  expect(ready).toBeLessThanOrEqual(5)
  handle({ ...clock(1, 0.8), bufferMs: 300, recovering: true })
  await nextTurn()
  expect(frames().at(-1)!.from).toBeLessThanOrEqual(1.1)
  expect(mock.draw.mock.calls.length).toBe(frames().length)
  fail('stop')
})

it('never transfers a primed UHD picture during a pause or after backgrounding', async () => {
  mock.size = { codedWidth: 3840, codedHeight: 2160 }
  const { handle, frames } = setup(-9.8)
  const ready = Promise.withResolvers<void>()
  mock.prime.mockReturnValueOnce(ready.promise)
  handle({ ...clock(1, 0, false), paused: true })
  handle(fragment(0, 73))
  await vi.waitFor(() => expect(mock.prime).toHaveBeenCalledOnce())
  handle({ ...clock(2, 0, false), paused: true, background: true })
  ready.resolve()
  await vi.waitFor(() => expect(mock.display).toHaveBeenCalledOnce())
  expect(mock.close).toHaveBeenCalledOnce()
  expect(mock.draw).not.toHaveBeenCalled()
  expect(frames()).toHaveLength(0)
})

it('counts elapsed playback during cold preparation towards the colour wait', async () => {
  const { handle, frames } = setup(-9.15)
  const ready = Promise.withResolvers<void>()
  mock.prime.mockReturnValueOnce(ready.promise)
  const tick = (t: number) => handle({ ...clock(1, t), measuringColour: true })
  tick(0)
  handle(fragment(0, 73))
  await vi.waitFor(() => expect(mock.prime).toHaveBeenCalledOnce())
  tick(0.81)
  ready.resolve()
  await vi.waitFor(() => expect(frames().length).toBeGreaterThan(0))
  expect(frames()[0]!.join.cut).toBeCloseTo(0.85)
})

it('fills the selected buffer before an upcoming cut without relying on an entry confirmation', async () => {
  const { handle, frames } = setup(-9.25)
  const tick = (time: number) => handle({ ...clock(1, time), bufferMs: 500 })
  tick(0.2)
  handle(fragment(0, 73))
  await vi.waitFor(() => expect(mock.prime).toHaveBeenCalledWith(44))
  expect(frames()).toHaveLength(0)
  tick(0.35)
  await vi.waitFor(() => expect(frames().length).toBeGreaterThanOrEqual(5))
  expect(frames()[0]!.join.cut).toBe(0.75)
  tick(0.74)
  await vi.waitFor(() => expect(frames().at(-1)!.to).toBeGreaterThan(1.22))
  const queued = frames()
  expect(queued.at(-1)!.from).toBeLessThanOrEqual(1.24)
  expect(queued.every((p, i) => !i || queued[i - 1]!.to === p.from)).toBe(true)
})

it('can spend more than a second opening a native pan without missing its first drawing', async () => {
  const { handle, frames } = setup(-7.5)
  const ready = Promise.withResolvers<void>()
  mock.prime.mockReturnValueOnce(ready.promise)
  handle(clock(1, 0))
  handle(fragment(0, 73))
  await vi.waitFor(() => expect(mock.scan).toHaveBeenCalledOnce())
  expect(mock.prime).toHaveBeenCalledOnce()
  handle(clock(1, 2))
  ready.resolve()
  await new Promise((resolve) => setTimeout(resolve, 0))
  expect(mock.draw).not.toHaveBeenCalled()
  handle(clock(1, 2.25))
  await vi.waitFor(() => expect(frames().length).toBeGreaterThan(0))
  expect(frames()[0]!.join?.cut).toBe(2.5)
})

it('releases the idle display after a long gap, then reopens it without losing the checked plan', async () => {
  const { handle, frames } = setup()
  handle(clock(1, 0))
  handle(fragment(0, 73))
  await vi.waitFor(() => expect(frames().length).toBeGreaterThan(0))
  handle(clock(1, 1.2))
  await vi.waitFor(() => expect(mock.close).toHaveBeenCalledOnce())
  expect(mock.display).not.toHaveBeenCalled()
  handle(clock(1, 5))
  expect(mock.display).toHaveBeenCalledOnce()
  expect(mock.destroyed).toHaveBeenCalledExactlyOnceWith(2)
  handle(clock(2, 0))
  await vi.waitFor(() => expect(frames().some((p) => p.epoch === 2)).toBe(true))
  expect(mock.paint).toHaveBeenCalledTimes(2)
  expect(mock.scan).toHaveBeenCalledOnce()
})

it('marks only the first drawing as a possible cut and keeps handoff times on later pictures', async () => {
  const { handle, frames } = setup()
  handle(clock(1, 0))
  handle(fragment(0, 73))
  await vi.waitFor(() => expect(frames().length).toBeGreaterThan(6))
  expect(frames()[0]!.join).toEqual({ shot: 0, pts: 0, cut: 0 })
  expect(frames()[1]!.join).toEqual({ shot: 0, pts: null, cut: 0 })
  expect(frames()[2]!.join).toEqual({ shot: 0, pts: null })
  expect(frames()[5]!.join?.pts).toBeCloseTo(2 / 24, 9)
  expect(frames().slice(2).every((p) => p.join?.cut === undefined)).toBe(true)
})

it('never uses an on-canvas hold to enter a pan or confirm a handoff', async () => {
  mock.draw.mockImplementation(async (k: number) => ({
    from: k / 60, to: (k + 1) / 60, at: k / 60, until: (k + 1) / 60, notBefore: 0, sourceOnly: k === 0 || k === 5, unmoved: true, image: { close: vi.fn() },
  }))
  const { handle, frames } = setup()
  handle(clock(1, 0))
  handle(fragment(0, 73))
  await vi.waitFor(() => expect(frames().length).toBeGreaterThan(10))
  expect(frames()[0]!.join).toEqual({ shot: 0, pts: null })
  expect(frames()[5]!.join).toEqual({ shot: 0, pts: null })
  expect(frames()[6]!.join).toEqual({ shot: 0, pts: null })
  expect(frames()[10]!.join.pts).toBeCloseTo(4 / 24, 9)
  expect(frames()[10]!.join.unmoved).toBe(true)
})

it('still requires a matched entry when preparing the display overruns a cut', async () => {
  const { handle, frames } = setup(-9.25)
  const ready = Promise.withResolvers<void>()
  mock.prime.mockReturnValueOnce(ready.promise)
  handle(clock(1, 0))
  handle(fragment(0, 73))
  await vi.waitFor(() => expect(mock.prime).toHaveBeenCalledWith(44))
  handle(clock(1, 0.95))
  ready.resolve()
  await vi.waitFor(() => expect(frames().length).toBeGreaterThan(3))
  expect(frames().every((p) => p.join?.shot === 0 && p.join.cut === undefined)).toBe(true)
  const whole = frames().find((p) => p.join?.pts != null)
  expect(whole?.join?.pts).toBeCloseTo(1, 9)
})

it.for([false, true])('gets ahead only before the page has confirmed a handoff (joined %s)', async (joined) => {
  const { handle, frames } = setup()
  handle(clock(1, 0))
  handle(fragment(0, 73))
  await vi.waitFor(() => expect(frames().length).toBeGreaterThanOrEqual(18))
  mock.draw.mockClear()
  handle({ ...clock(1, 0.49), joined: joined ? 0 : undefined })
  await vi.waitFor(() => expect(mock.draw).toHaveBeenCalled())
  const k = mock.draw.mock.calls[0]![0]
  if (joined) expect(k).toBeLessThan(35)
  else expect(k).toBe(35)
})

it('does not jump over a whole drawing that the page still has time to accept', async () => {
  const { handle, frames } = setup()
  const pending = Promise.withResolvers<void>()
  mock.draw.mockImplementation(async (k: number) => {
    if (k === 5) await pending.promise
    return { from: k / 60, to: (k + 1) / 60, at: k / 60, until: (k + 1) / 60, notBefore: 0, image: { close: vi.fn() } }
  })
  handle(clock(1, 0))
  handle(fragment(0, 73))
  await vi.waitFor(() => expect(mock.draw).toHaveBeenCalledWith(5, 'bt709', 'off'))
  handle(clock(1, 0.092))
  pending.resolve()
  await vi.waitFor(() => expect(frames().length).toBeGreaterThan(6))
  expect(mock.draw.mock.calls.slice(5, 7).map(([k]) => k)).toEqual([5, 6])
})

it('allows for the last missed drawing when repeated slow reads would miss every entry', async () => {
  const { handle, frames } = setup()
  const expired = vi.fn()
  let time = 0
  mock.draw.mockImplementation(async (k: number) => {
    if (!frames().length) {
      time += 0.22
      handle(clock(1, time))
    }
    return { from: k / 60, to: (k + 1) / 60, at: k / 60, until: (k + 1) / 60, notBefore: 0, image: { close: expired } }
  })
  handle(clock(1, 0))
  handle(fragment(0, 73))
  await vi.waitFor(() => expect(mock.draw.mock.calls.length).toBeGreaterThan(1))
  expect(expired).toHaveBeenCalledOnce()
  const entry = frames()[0]!
  expect(entry.from).toBeGreaterThanOrEqual(time)
  expect(entry.from).toBeLessThanOrEqual(0.22 + 0.3)
  expect(entry.join).toEqual({ shot: 0, pts: entry.from })
  handle({ ...clock(1, entry.from), joined: 0 })
  await vi.waitFor(() => expect(frames().at(-1)!.from).toBeGreaterThan(entry.from + 0.25))
  expect(frames()[1]!.from).toBeCloseTo(entry.from + 1 / 60)
})

it.for([1, 2])('keeps the retry inside the queue after a stall longer than the queue at %sx', async (rate) => {
  const { handle, frames } = setup()
  const tick = (time: number) => handle({ ...clock(1, time), rate })
  const pending = Promise.withResolvers<void>()
  const stale = { close: vi.fn() }
  mock.draw.mockImplementationOnce(async () => {
    await pending.promise
    return { from: 0, to: 1 / 60, at: 0, until: 1 / 60, notBefore: 0, image: stale }
  })
  tick(0)
  handle(fragment(0, 73))
  await vi.waitFor(() => expect(mock.draw).toHaveBeenCalledOnce())
  tick(0.556)
  pending.resolve()
  await vi.waitFor(() => expect(stale.close).toHaveBeenCalledOnce())
  expect(frames()).toHaveLength(0)
  tick(0.64)
  await vi.waitFor(() => expect(frames().length).toBeGreaterThan(0))
  expect(frames()[0]!.join?.pts).toBeCloseTo(22 / 24)
  expect(frames().every((p) => p.from <= 0.64 + 0.3)).toBe(true)
})

it('waits for a whole source picture again when restarting inside a checked pan', async () => {
  const { handle, frames } = setup()
  handle(clock(1, 0))
  handle(fragment(0, 73))
  await vi.waitFor(() => expect(frames().length).toBeGreaterThan(0))
  expect(frames()[0]!.join?.cut).toBe(0)
  for (const [epoch, time] of [[2, 0.21], [3, 0.45], [4, 0.13]] as const) {
    handle(clock(epoch, time, false))
    await vi.waitFor(() => expect(mock.close).toHaveBeenCalledTimes(epoch - 1))
    handle(clock(epoch, time))
    const received = () => frames().filter((p) => p.epoch === epoch)
    await vi.waitFor(() => expect(received().length).toBeGreaterThan(1))
    const p = received()[0]!
    expect(p.from).toBeGreaterThanOrEqual(time + 0.08)
    expect(p.from * 12).toBeCloseTo(Math.round(p.from * 12))
    expect(p.from * 60).not.toBeCloseTo(20)
    expect(p.join?.shot).toBe(0)
    expect(p.join?.pts).toBeCloseTo(p.from, 9)
    expect(received()[1]!.join).toEqual({ shot: 0, pts: null })
  }
  expect(mock.scan).toHaveBeenCalledOnce()
})

it.for([
  { why: 'extra reserve', from: 0.41, at: 0.56, ms: 500, want: 45 },
  { why: 'default buffer', from: 0.41, at: 0.56, ms: 300, want: 40 },
  { why: 'less than a cycle extra', from: 0.41, at: 0.56, ms: 350, want: 40 },
  { why: 'fast preparation', from: 0.52, at: 0.56, ms: 500, want: 40 },
  { why: 'held next drawing', from: 0.01, at: 0.16, ms: 500, want: 15 },
  { why: 'short tail', from: 0.57, at: 0.72, ms: 500, want: 50 },
  { why: 'outside the entry window', from: 0.41, at: 0.56, ms: 1000, want: 40, rate: 0.5 },
  { why: 'later seek', from: 0.41, at: 0.56, ms: 500, want: 40, seek: true },
  // The extra cycle is two drawings at 36, 48 and 120 too. At 30 every fourth drawing has an output, at 40 every third.
  { why: 'extra reserve at 120', from: 0.41, at: 0.56, ms: 500, want: 85, pictures: 120 as const },
  { why: 'default buffer at 120', from: 0.41, at: 0.56, ms: 300, want: 75, pictures: 120 as const },
  { why: 'extra reserve at 48', from: 0.41, at: 0.56, ms: 500, want: 36, pictures: 48 as const },
  { why: 'default buffer at 48', from: 0.41, at: 0.56, ms: 300, want: 32, pictures: 48 as const },
  { why: 'extra reserve at 40', from: 0.41, at: 0.54, ms: 500, want: 30, pictures: 40 as const },
  { why: 'default buffer at 40', from: 0.41, at: 0.54, ms: 300, want: 25, pictures: 40 as const },
  { why: 'extra reserve at 36', from: 0.41, at: 0.56, ms: 500, want: 27, pictures: 36 as const },
  { why: 'default buffer at 36', from: 0.41, at: 0.56, ms: 300, want: 24, pictures: 36 as const },
  { why: 'extra reserve at 30', from: 0.41, at: 0.56, ms: 500, want: 25, pictures: 30 as const },
  { why: 'default buffer at 30', from: 0.41, at: 0.56, ms: 300, want: 20, pictures: 30 as const },
])('chooses a reachable whole drawing after late approval ($why)', async ({ from, at, ms, want, rate = 1, seek, pictures = 60 }) => {
  if (pictures !== 60) mock.draw.mockImplementation(async (k: number) => ({ from: k / pictures, to: (k + 1) / pictures, notBefore: 0, image: { close: vi.fn() } }))
  const { handle, frames } = setup(undefined, undefined, pictures as PictureRate)
  const ready = Promise.withResolvers<void>()
  mock.prime.mockReturnValueOnce(ready.promise)
  const tick = (time: number) => handle({ ...clock(2, time), bufferMs: ms, rate })
  if (seek) handle(clock(1, from, false))
  else tick(from)
  handle(fragment(0, 73))
  if (seek) {
    await vi.waitFor(() => expect(mock.scan).toHaveBeenCalled())
    tick(from)
  }
  await vi.waitFor(() => expect(mock.prime).toHaveBeenCalledOnce())
  tick(at)
  ready.resolve()
  await vi.waitFor(() => expect(frames().length).toBeGreaterThan(0))
  expect(mock.draw.mock.calls[0]![0]).toBe(want)
  expect(frames()[0]!.join.pts).toBeCloseTo(want / pictures)
})

// A recheck after a switch to Keep is a first approval. While its pan plays, it gets the same
// extra cycle as a late scan decision with the same times and buffer ('extra reserve' above).
it.for([
  { why: 'during playback', playing: true, want: 45 },
  { why: 'while paused', playing: false, want: 40 },
])('gives a pan approved by a buffered recheck $why the late entry cycle only if it plays', async ({ playing, want }) => {
  // A three second pan (frames 0 to 71, 180 outputs) that Auto defers for independent motion.
  const span = { frames: [0, 71] as [number, number], first: 0, outputs: 180 }
  const reason = 'layers are switched off: 2.91% of the frame moves on a track of its own over one moving track'
  const share = 0.0291
  const linked = { tracks: [], lead: 0, tau: 0.02, kind: { native: true, format: 'I420', matrix: 'bt709' } as const }
  mock.open.mockImplementationOnce(async (_g: unknown, _s: Window, hooks: { decision: (d: Decision) => void }) => ({
    destroy: mock.release, pause: mock.pause, lead: mock.lead,
    scan: async (g: Group) => {
      if (!g.first) hooks.decision({ first: 0, last: 71, reason, independentShare: share, deferred: { span, linked, share, reason } })
    },
  }))
  const outputs = Array.from({ length: span.outputs }, (_, k): Reading => [k % 5 ? [0.03, 0.3, 190, 0, 0, 0, 0] : 0])
  mock.recheck.mockResolvedValue({ ...span, verdict: 'repeat', autoRefusal: reason, independentShare: share,
    tried: { tracks: [], lead: 0, tau: 0.02, readings: { tau: 5, outputs, changes: [] } } })
  const { handle, sent, frames } = setup()
  const latest = () => sent.filter((m) => m.type === 'plans').at(-1)
  handle({ ...clock(1, 0.2), bufferMs: 500 })
  handle(fragment(0, 73))
  await vi.waitFor(() => expect(latest()?.decisions).toHaveLength(1))
  expect(latest()?.plans).toEqual([])
  // The viewer switches to Keep with 2.59 s of the pan left. A recheck keeps no pixels, so preparing
  // the display reads from the key frame. Here it takes 150 ms.
  const ready = Promise.withResolvers<void>()
  mock.prime.mockReturnValueOnce(ready.promise)
  const keep = (time: number, play = true) => handle({ ...clock(2, time, play), mode: 'keep', bufferMs: 500 })
  keep(0.41, playing)
  await vi.waitFor(() => expect(latest()?.plans).toHaveLength(1))
  expect(mock.recheck).toHaveBeenCalledOnce()
  const isPlaying = mock.recheck.mock.calls[0]![6]
  expect(isPlaying?.()).toBe(playing)
  if (!playing) keep(0.41)
  expect(isPlaying()).toBe(true)
  await vi.waitFor(() => expect(mock.prime).toHaveBeenCalledOnce())
  keep(0.56)
  ready.resolve()
  await vi.waitFor(() => expect(frames().length).toBeGreaterThan(0))
  expect(mock.draw.mock.calls[0]![0]).toBe(want)
})

it('joins a playing final pan on an unheld whole source instant after preparing its textures', async () => {
  const { handle, frames } = setup()
  const ready = Promise.withResolvers<void>()
  mock.prime.mockReturnValueOnce(ready.promise)
  mock.open.mockImplementationOnce(async (_g: unknown, _s: Window, hooks: { decision: (d: Decision) => void }) => ({
    destroy: mock.release, pause: mock.pause, lead: mock.lead,
    scan: async () => hooks.decision({
      first: 0, last: 71, reason: 'moved',
      shot: { frames: [0, 71], verdict: 'moved', first: 0, outputs: 180, moved: {
        tracks: [], lead: 0, tau: 0.02, held: [{ k: 35, t: 14, why: 'edge' }],
      } },
    }),
  }))
  handle(clock(1, 0.21))
  handle(fragment(0, 72))
  handle({ type: 'end' })
  await vi.waitFor(() => expect(mock.prime).toHaveBeenCalledOnce())
  handle(clock(1, 0.46))
  ready.resolve()
  await vi.waitFor(() => expect(frames().length).toBeGreaterThan(0))
  expect(mock.draw.mock.calls[0]![0]).toBe(40)
  expect(frames()[0]!.join?.shot).toBe(0)
  expect(frames()[0]!.join?.pts).toBeCloseTo(16 / 24, 9)
  expect(frames()[1]!.join).toEqual({ shot: 0, pts: null })
  expect(frames()[0]!.epoch).toBe(1)
})

it('keeps the earlier handoff when the next cycle would run into trailing holds', async () => {
  const { handle, frames } = setup()
  const ready = Promise.withResolvers<void>()
  mock.prime.mockReturnValueOnce(ready.promise)
  const held = Array.from({ length: 13 }, (_, i) => ({ k: 46 + i, t: (46 + i) * 0.4, why: 'edge' }))
  mock.open.mockImplementationOnce(async (_g: unknown, _s: Window, hooks: { decision: (d: Decision) => void }) => ({
    destroy: mock.release, pause: mock.pause, lead: mock.lead,
    scan: async () => hooks.decision({
      first: 0, last: 23, reason: 'moved',
      shot: { frames: [0, 23], verdict: 'moved', first: 0, outputs: 59, moved: { tracks: [], lead: 0, tau: 0.02, held } },
    }),
  }))
  const tick = (t: number) => handle({ ...clock(1, t), bufferMs: 500 })
  tick(0.41)
  handle(fragment(0, 73))
  await vi.waitFor(() => expect(mock.prime).toHaveBeenCalledOnce())
  tick(0.56)
  ready.resolve()
  await vi.waitFor(() => expect(frames().length).toBeGreaterThan(0))
  expect(mock.draw.mock.calls[0]![0]).toBe(40)
})

const colourWindows = [1 / 24, 1001 / 24000, 1 / 23.976].flatMap(period =>
  [false, true].flatMap(paused => [false, true].map(fast => ({ period, paused, fast }))))
it.for(colourWindows)('matches sparse colour reports at $period s per frame, visible pause $paused, fast $fast', async ({ period, paused, fast }) => {
  mock.fast = fast
  const pixels = 1920 * 1080
  const bytes = new Uint8Array(pixels * 3 / 2).fill(130)
  bytes.fill(88, pixels, pixels * 5 / 4)
  bytes.fill(168, pixels * 5 / 4)
  const time = (n: number) => Math.round(n * period * 1000) / 1000
  mock.open.mockImplementationOnce(async (_g: unknown, _s: Window, hooks: { sample: (time: number, bytes: Uint8Array) => void }) => ({
    destroy: mock.release, pause: mock.pause, lead: mock.lead,
    scan: async () => {
      for (let n = 0; n < 90 * 24; n++) hooks.sample(time(n), bytes)
    },
  }))
  const { handle, sent } = setup()
  handle(paused ? pausedAt(1, 0) : clock(1, 0, false))
  handle(fragment(0, 73))
  await nextTurn()
  const swatches = sent.filter(m => m.type === 'swatch')
  const times = swatches.map(m => m.time)
  const start = paused ? 1 : 3
  expect(times.slice(0, 8)).toEqual((fast ? [0, 2, 3, 5, 6, 9, 12, 15] : [0, 2, 5, 6, 9, 11, 12, 15]).map(n => time(start + n)))
  expect(times.length).toBeLessThanOrEqual(256)
  expect(times.at(-1)).toBeGreaterThan(89.5)
  // A resume near the end of the preparation window still needs two
  // agreeing samples, even if fast playback skips source drawings.
  expect(times.filter(t => t >= 3.2 && t < 4).length).toBeGreaterThanOrEqual(9)
  expect(times.slice(1).every((t, i) => t - times[i]! < (t < 4 ? 0.13 : 0.46))).toBe(true)
  const data = new Uint8ClampedArray(64 * 36 * 4)
  for (let i = 0; i < data.length; i += 4) data.set([210, 131, 55, 255], i)
  vi.stubGlobal('OffscreenCanvas', function () {
    return { getContext: () => ({ drawImage() {}, getImageData: () => ({ data }) }) }
  })
  if (fast) {
    // Playback may start on the drawing after the first sample.
    const report = vi.fn()
    const match = matchVideo({} as HTMLVideoElement, report)
    for (const item of swatches) match.add(item)
    match.present(time(start + 1))
    match.present(time(start + 2))
    expect(report).not.toHaveBeenCalled()
    match.present(time(start + 3))
    expect(report).toHaveBeenCalledExactlyOnceWith('bt709-srgb')
  }
  for (const first of [0, 1440]) for (let phase = 0; phase < 4; phase++) {
    const report = vi.fn()
    const match = matchVideo({} as HTMLVideoElement, report)
    for (const item of swatches) match.add(item)
    for (let n = first + phase; n < first + 96; n += 4) match.present(time(n))
    expect(report).toHaveBeenCalledExactlyOnceWith('bt709-srgb')
  }
  for (let i = 0; i + 8 <= times.length; i++) {
    expect(new Set(times.slice(i, i + 8).map(t => Math.round(t / period) % 8)).size).toBe(8)
  }
})

it('primes a pan but waits for a pending colour measurement before its first draw', async () => {
  const { handle, frames } = setup()
  handle({ ...clock(1, 0.02), measuringColour: true })
  handle(fragment(0, 73))
  await vi.waitFor(() => expect(mock.prime).toHaveBeenCalledOnce())
  expect(frames()).toHaveLength(0)
  expect(mock.draw).not.toHaveBeenCalled()
  handle({ ...clock(1, 0.25), colour: 'bt709-srgb' })
  await vi.waitFor(() => expect(frames().length).toBeGreaterThan(0))
  expect(mock.draw.mock.calls.every(([, colour]) => colour === 'bt709-srgb')).toBe(true)
  expect(frames()[0]!.to).toBeGreaterThan(0.25)
})

it.for([[0.25, 0.2], [0.5, 0.4], [1, 0.8], [2, 0.8]] as const)(
  'bounds the wait for display colour at %sx even if the browser stops reporting frames', async ([rate, limit]) => {
    const { handle } = setup()
    const tick = (t: number) => handle({ ...clock(1, t), rate, measuringColour: true })
    tick(0)
    handle(fragment(0, 73))
    await vi.waitFor(() => expect(mock.begin).toHaveBeenCalledOnce())
    tick(limit - 0.01)
    await new Promise((resolve) => setTimeout(resolve, 0))
    expect(mock.draw).not.toHaveBeenCalled()
    tick(limit + 0.01)
    await vi.waitFor(() => expect(mock.draw).toHaveBeenCalled())
    expect(mock.draw.mock.calls[0]![1]).toBe('bt709')
  },
)

it('holds the display colour constant across an uninterrupted pan', async () => {
  const { handle } = setup()
  handle({ ...clock(1, 0), colour: 'bt601' })
  handle(fragment(0, 73))
  await vi.waitFor(() => expect(mock.draw).toHaveBeenCalledWith(0, 'bt601', 'off'))
  handle({ ...clock(1, 0.5), colour: 'bt709' })
  await vi.waitFor(() => expect(mock.draw).toHaveBeenCalledWith(40, 'bt601', 'off'))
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

it('reports exactly the measured holds and uses the overlay through isolated and repeated holds', async () => {
  const held = [4, 6, 8, 9, 24, 40].map((k) => ({ k, t: k * 0.4, why: 'edge' }))
  mock.open.mockImplementationOnce(async (_g: unknown, _s: Window, hooks: { decision: (d: Decision) => void }) => ({
    destroy: mock.release, pause: mock.pause, lead: mock.lead,
    scan: async () => hooks.decision({ first: 0, last: 23, reason: 'moved', shot: {
      frames: [0, 23], first: 0, outputs: 59, verdict: 'moved', moved: { tracks: [], tau: 0.02, lead: 0, held },
    } }),
  }))
  const { handle, sent } = setup()
  handle(clock(1, 0))
  handle(fragment(0, 73))
  await vi.waitFor(() => expect(mock.begin).toHaveBeenCalledOnce())
  const planned = [4, 6, 8, 9, 24, 40]
  expect(sent.find((m) => m.type === 'shot')).toMatchObject({ held: 6, heldOutputs: [4, 6, 8, 9, 24, 40] })
  expect(sent.find((m) => m.type === 'plans')?.plans[0]?.heldOutputs).toEqual(planned)
  expect(mock.begin.mock.calls[0]![1].moved.held.map((x: { k: number }) => x.k)).toEqual(planned)
  expect(mock.begin.mock.calls[0]![1].sourceHolds).toEqual(new Set(planned))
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

it('switches a measured refusal on and off in the live buffer without rescanning it', async () => {
  const scan = vi.fn()
  mock.open.mockImplementationOnce(async (_g: unknown, _s: Window, hooks: { decision: (d: Decision) => void }) => ({
    destroy: mock.release, pause: mock.pause, lead: mock.lead,
    scan: async () => {
      scan()
      const outputs = Array.from({ length: 59 }, (_, k): Reading => {
        const counts = k % 5 ? [0, 0.3, 0, 0, 0, 0, 0] as const : 0
        return k < 32 ? [counts, [17, 26, 16]] : [counts]
      })
      const checked: Shot = {
        frames: [0, 23], first: 0, outputs: 59, verdict: 'repeat',
        tried: { tau: 0.02, tracks: [], lead: 0, readings: { outputs, tau: 5, changes: [] } },
      }
      hooks.decision({ first: 0, last: 23, reason: 'too many held pictures', checked })
    },
  }))
  const { handle, sent, frames } = setup()
  const latest = () => sent.filter((m) => m.type === 'plans').at(-1)
  handle(clock(1, 0, false))
  handle(fragment(0, 73))
  const refused = [{ start: 0, end: 1, converted: false, reason: 'too many held pictures' }]
  await vi.waitFor(() => expect(latest()).toEqual({ type: 'plans', revision: 1, plans: [], decisions: refused }))
  expect(mock.begin).not.toHaveBeenCalled()
  handle({ ...clock(2, 0, false), mode: { fallback: false } })
  await vi.waitFor(() => expect(latest()?.plans[0]?.heldOutputs).toHaveLength(32))
  expect(mock.begin).not.toHaveBeenCalled()
  handle({ ...clock(3, 0), mode: { edge: 'keep' } })
  await vi.waitFor(() => expect(frames().length).toBeGreaterThan(0))
  expect(latest()).toEqual({
    type: 'plans', revision: 3, plans: [{ start: 0, end: 1, outputs: 59, heldOutputs: [] }],
    decisions: [{ start: 0, end: 1, converted: true, reason: 'moved' }],
  })
  expect(mock.begin.mock.calls[0]![1].moved.held).toEqual([])
  handle(clock(4, 0.1))
  await vi.waitFor(() => expect(latest()).toEqual({ type: 'plans', revision: 4, plans: [], decisions: refused }))
  expect(mock.close).toHaveBeenCalledOnce()
  expect(scan).toHaveBeenCalledOnce()
  expect(sent.filter((m) => m.type === 'shot')).toHaveLength(1)
  expect(sent.find((m) => m.type === 'shot')).toMatchObject({ converted: false, outputs: 0, heldOutputs: [] })
})

it('reports the active limit separately from Auto, including shots without frame checks', async () => {
  const reason = 'layers are switched off: 2.18% of the frame holds still over one moving track'
  const independentShare = 0.0218
  mock.open.mockImplementationOnce(async (_g: unknown, _s: Window, hooks: { decision: (d: Decision) => void }) => ({
    destroy: mock.release, pause: mock.pause, lead: mock.lead,
    scan: async () => {
      const outputs = Array.from({ length: 59 }, (_, k): Reading => [k % 5 ? [0, 0.3, 0, 0, 0, 0, 0] : 0])
      hooks.decision({ first: 0, last: 23, reason, independentShare, checked: {
        frames: [0, 23], first: 0, outputs: 59, verdict: 'moved', independentShare, autoRefusal: reason,
        moved: { tau: 0.02, tracks: [], lead: 0, readings: { outputs, tau: 5, changes: [] } },
      } })
      hooks.decision({ first: 24, last: 47, reason: 'partial shot' })
    },
  }))
  const { handle, sent } = setup()
  const latest = () => sent.filter((m) => m.type === 'plans').at(-1)
  handle({ ...clock(1, 0, false), mode: { independentPercent: 3 } })
  handle(fragment(0, 73))
  await vi.waitFor(() => expect(latest()?.decisions).toHaveLength(2))
  expect(latest()?.plans).toHaveLength(1)
  expect(latest()?.decisions[0]).toMatchObject({ converted: true, reason: 'moved' })
  expect(latest()?.decisions[0]?.independentPercent).toBeCloseTo(2.18)
  expect(latest()?.decisions[1]).toMatchObject({ converted: false, reason: 'partial shot' })
  handle({ ...clock(2, 0, false), mode: { independentPercent: 2 } })
  await vi.waitFor(() => expect(latest()?.decisions[0]?.reason).toContain('2.18% independent motion, over 2%'))
  expect(latest()?.plans).toEqual([])
  handle(clock(3, 0, false))
  await vi.waitFor(() => expect(latest()?.decisions[0]).toMatchObject({ converted: false, reason }))
  expect(latest()?.plans).toEqual([])
  handle({ ...clock(4, 0, false), mode: 'keep' })
  await vi.waitFor(() => expect(latest()?.revision).toBe(4))
  expect(latest()?.decisions[0]).toMatchObject({ converted: true, reason: 'moved' })
  expect(latest()?.plans).toHaveLength(1)
  expect(latest()?.decisions[1]).toMatchObject({ converted: false, reason: 'partial shot' })
  handle(clock(5, 0, false))
  await vi.waitFor(() => expect(latest()?.plans).toEqual([]))
  expect(sent.filter((m) => m.type === 'shot').map((m) => m.converted)).toEqual([false, false])
})

const skippedMotion = (complete = true, scanning?: Promise<void>, pts = start.pts, decoderUrl?: string) => {
  const span = { frames: [0, 23] as [number, number], first: 0, outputs: 59 }
  const reason = 'layers are switched off: 2.91% of the frame moves on a track of its own over one moving track'
  const share = 0.0291
  const linked = { tracks: [], lead: 0, tau: 0.02, kind: { native: true, format: 'I420', matrix: 'bt709' } as const }
  const deferred = { span, linked, share, reason }
  mock.open.mockImplementationOnce(async (_g: unknown, _s: Window, hooks: { decision: (d: Decision) => void }) => ({
    destroy: mock.release, pause: mock.pause, lead: mock.lead, trimSpare: mock.trimSpare,
    scan: async () => {
      mock.scan()
      hooks.decision({ first: 0, last: 23, reason, independentShare: share, deferred })
      await scanning
    },
  }))
  const outputs = Array.from({ length: span.outputs }, (_, k): Reading => [k % 5 ? [0.03, 0.3, 190, 0, 0, 0, 0] : 0])
  const checked = { ...span, verdict: 'repeat', autoRefusal: reason, independentShare: share,
    tried: { tracks: [], lead: 0, tau: 0.02, readings: { tau: 5, outputs, changes: [] } } }
  mock.recheck.mockResolvedValue(checked)
  const { handle, sent } = setup(pts, decoderUrl)
  const latest = () => sent.filter((m) => m.type === 'plans').at(-1)
  handle(clock(1, 0.1, false))
  handle(fragment(0, complete ? 24 : 73))
  if (complete) handle({ type: 'end' })
  return { deferred, checked, handle, sent, latest, reason }
}

it.for([undefined, '/decoder.wasm'])('checks buffered motion on a paused switch to Keep after scanning ends, decoder URL %s', async (url) => {
  const { deferred, handle, sent, latest, reason } = skippedMotion(true, undefined, start.pts, url)
  await vi.waitFor(() => expect(mock.destroyed).toHaveBeenCalledOnce())
  expect(latest()?.decisions[0]).toMatchObject({ converted: false, reason })
  handle({ ...clock(2, 0.1, false), mode: { independentPercent: 2.9 } })
  handle({ ...clock(3, 0.1, false), mode: 'keep', background: true })
  expect(mock.recheck).not.toHaveBeenCalled()
  handle({ ...clock(4, 0.1, false), mode: 'keep' })
  await vi.waitFor(() => expect(latest()?.plans).toHaveLength(1))
  expect(mock.recheck.mock.calls[0]![2]).toBe(deferred)
  expect(mock.exact).toHaveBeenCalledOnce()
  expect(mock.exact).toHaveBeenCalledWith(expect.anything(), false, !!url)
  expect(mock.destroyed).toHaveBeenCalledTimes(2)
  expect(mock.open).toHaveBeenCalledOnce()
  expect(mock.begin).not.toHaveBeenCalled()
  handle(clock(5, 0.1, false))
  await vi.waitFor(() => expect(latest()?.decisions[0]).toMatchObject({ converted: false, reason }))
  handle({ ...clock(6, 0.1), mode: 'keep' })
  await vi.waitFor(() => expect(mock.begin).toHaveBeenCalledOnce())
  expect(mock.recheck).toHaveBeenCalledOnce()
  expect(mock.scan).toHaveBeenCalledOnce()
  expect(mock.completion).toHaveBeenCalledOnce()
  expect(sent.filter((m) => m.type === 'shot' || m.type === 'ready').map((m) => m.type)).toEqual(['ready', 'shot'])
})

it('cancels a pending recheck before retiring its temporary GPU', async () => {
  const { handle } = skippedMotion()
  await vi.waitFor(() => expect(mock.destroyed).toHaveBeenCalledOnce())
  const pending = Promise.withResolvers<void>()
  mock.recheck.mockReturnValueOnce(pending.promise)
  handle({ ...clock(2, 0.1, false), mode: 'keep' })
  await vi.waitFor(() => expect(mock.recheck).toHaveBeenCalledOnce())
  const stopped = vi.fn()
  try {
    const signal: AbortSignal = mock.recheck.mock.calls[0]![7]
    signal.addEventListener('abort', stopped)
    handle({ type: 'give-end', from: 0, to: 0 })
    expect(stopped).toHaveBeenCalledOnce()
    expect(mock.destroyed).toHaveBeenCalledTimes(2)
    expect(stopped.mock.invocationCallOrder[0]).toBeLessThan(mock.destroyed.mock.invocationCallOrder[1]!)
  } finally { pending.resolve() }
  await nextTurn()
  expect(mock.destroyed).toHaveBeenCalledTimes(2)
})

it('discards stale checks and tries a refused read at most once per uninterrupted clock', async () => {
  const { checked, handle, latest } = skippedMotion()
  await vi.waitFor(() => expect(mock.destroyed).toHaveBeenCalledOnce())
  const gate = Promise.withResolvers<unknown>()
  mock.recheck.mockReturnValueOnce(gate.promise).mockResolvedValueOnce(undefined)
  handle({ ...clock(2, 0.1, false), mode: 'keep' })
  await vi.waitFor(() => expect(mock.recheck).toHaveBeenCalledOnce())
  handle(clock(3, 0.1, false))
  gate.resolve(checked)
  await vi.waitFor(() => expect(mock.destroyed).toHaveBeenCalledTimes(2))
  expect(latest()?.plans).toEqual([])
  handle({ ...clock(4, 0.1, false), mode: 'keep' })
  await vi.waitFor(() => expect(mock.destroyed).toHaveBeenCalledTimes(3))
  for (let i = 0; i < 50; i++) handle({ ...clock(4, 0.1, false), mode: 'keep' })
  expect(mock.recheck).toHaveBeenCalledTimes(2)
  expect(latest()?.plans).toEqual([])
  handle({ ...clock(5, 0, false), mode: 'keep' })
  await vi.waitFor(() => expect(latest()?.plans).toHaveLength(1))
  expect(mock.recheck).toHaveBeenCalledTimes(3)
})

it('keeps the completed recheck reason through rate changes, and retries after a seek', async () => {
  const { handle, latest } = skippedMotion(true, undefined, -9)
  await nextTurn()
  mock.recheck.mockResolvedValueOnce(undefined)
  handle({ ...clock(2, 0, false), mode: 'keep' })
  await nextTurn()
  const reason = () => latest()?.decisions[0]?.reason
  expect(reason()).toBe('incomplete motion check')
  for (const pictureRate of [30, 60] as const) {
    handle({ type: 'picture-rate', pictureRate })
    await nextTurn()
    expect(reason()).toBe('incomplete motion check')
    expect(mock.recheck).toHaveBeenCalledOnce()
  }
  handle({ ...clock(3, 0, false), mode: 'keep' })
  await nextTurn()
  expect(mock.recheck).toHaveBeenCalledTimes(2)
  expect(latest()?.plans).toHaveLength(1)
})

it('keeps an in-flight recheck pending through a compatible rate change', async () => {
  const { handle, latest, checked } = skippedMotion(true, undefined, -9)
  await nextTurn()
  const pending = Promise.withResolvers<typeof checked>()
  mock.recheck.mockReturnValueOnce(pending.promise)
  handle({ ...clock(2, 0, false), mode: 'keep' })
  await nextTurn()
  handle({ type: 'picture-rate', pictureRate: 30 })
  await nextTurn()
  expect(latest()?.decisions[0]?.reason).toBe('checking buffered pictures')
  pending.resolve(checked)
  await nextTurn()
  expect(mock.recheck).toHaveBeenCalledOnce()
  expect(latest()?.plans[0]).toMatchObject({ effectivePictureRate: 30, outputs: 30 })
})

it('does not reopen an ended or expired shot or gate on an inexact replacement device', async () => {
  const { handle, latest } = skippedMotion()
  await vi.waitFor(() => expect(mock.destroyed).toHaveBeenCalledOnce())
  const end = latest()!.decisions[0]!.end
  handle({ ...clock(2, end, false), ended: true, mode: 'keep' })
  handle({ ...clock(3, end, false), mode: 'keep' })
  await vi.waitFor(() => expect(latest()?.revision).toBe(3))
  expect(mock.device).toHaveBeenCalledOnce()
  mock.exact.mockResolvedValueOnce({ exact: false })
  handle({ ...clock(4, 0, false), mode: 'keep' })
  await vi.waitFor(() => expect(mock.destroyed).toHaveBeenCalledTimes(2))
  expect(mock.recheck).not.toHaveBeenCalled()
  expect(latest()?.plans).toEqual([])
})

it.for([false, true])('stops reporting a pending check after the clock passes it (seek: %s)', async (seek) => {
  const { checked, handle, latest } = skippedMotion(false)
  const hold = Promise.withResolvers<unknown>()
  mock.recheck.mockReturnValueOnce(hold.promise)
  await vi.waitFor(() => expect(latest()?.decisions).toHaveLength(1))
  handle({ ...clock(2, 0.05, false), mode: 'keep' })
  await vi.waitFor(() => expect(mock.recheck).toHaveBeenCalledOnce())
  expect(mock.device).toHaveBeenCalledOnce()
  expect(mock.exact).not.toHaveBeenCalled()
  expect(latest()?.decisions[0]?.reason).toBe('checking buffered pictures')
  handle({ ...clock(2, 1.2), epoch: seek ? 3 : 2, mode: 'keep' })
  hold.resolve(checked)
  await vi.waitFor(() => expect(latest()?.decisions[0]?.reason).toBe('already playing'))
  expect(latest()?.plans).toEqual([])
  handle({ ...clock(4, 0.01, false), revision: 2, mode: 'keep' })
  await vi.waitFor(() => expect(latest()?.plans).toHaveLength(1))
  expect(mock.recheck).toHaveBeenCalledTimes(2)
  expect(mock.scan).toHaveBeenCalledOnce()
})

it('clears a queued check when playback overtakes the shot before the scanner is free', async () => {
  const scanning = Promise.withResolvers<void>()
  const { handle, latest } = skippedMotion(false, scanning.promise)
  await vi.waitFor(() => expect(latest()?.decisions).toHaveLength(1))
  handle({ ...clock(2, 0, false), mode: 'keep' })
  await vi.waitFor(() => expect(latest()?.decisions[0]?.reason).toBe('checking buffered pictures'))
  handle({ ...clock(2, 1.25), mode: 'keep' })
  scanning.resolve()
  await vi.waitFor(() => expect(latest()?.decisions[0]?.reason).toBe('already playing'))
  expect(mock.recheck).not.toHaveBeenCalled()
})

// Four shots of a second, one a group, that the analysis left because playback was too close.
const missedShots = (o: { count?: number, complete?: boolean, piece?: boolean, closer?: Links } = {}) => {
  // The reader wants 48 pictures beyond a group before it reads it.
  const { count = 145, complete = false } = o
  const order: string[] = []
  const moved = (first: number, last: number): Decision => ({
    first, last, reason: 'moved', shot: { frames: [first, last], verdict: 'moved', ...outputsIn(first, last, Infinity, [2, 5]),
      moved: { tracks: [], lead: 0, tau: 0.02 } },
  })
  const again = vi.fn(async (first: number, last: number, _closer?: Links): Promise<Decision | undefined> => {
    order.push(`again ${first}`)
    return moved(first, last)
  })
  const ready = vi.fn((_first: number, _last: number) => false)
  const released = vi.fn()
  mock.open.mockImplementationOnce(async (_g: unknown, _s: Window, hooks: { decision: (d: Decision) => void }) => ({
    destroy: mock.release, pause: mock.pause, lead: mock.lead, trimSpare: mock.trimSpare, ready,
    again: async (a: number, b: number, links?: Links, receive?: (d: Decision) => void) => {
      const d = await again(a, b, links)
      if (d) receive?.(d)
      released()
      return d
    },
    scan: async (g: Group, _prepared: unknown, end: number) => {
      order.push(`scan ${g.first}`)
      for (let first = g.first; first <= end; first += 24) {
        const last = first + 23, frames: [number, number] = [first, last]
        const piece = { shot: 0, index: first / 24, frames, core: frames, final: last === 95, end: false, shotStart: 0 }
        hooks.decision({ first, last, ...(o.closer ? { reason: 'no move', closer: o.closer } : { reason: 'not enough time', late: true }), ...(o.piece && { piece }) })
      }
    },
  }))
  const { handle, sent } = setup()
  const latest = () => sent.filter((m) => m.type === 'plans').at(-1)
  handle(clock(1, 0.1))
  handle(fragment(0, count))
  if (complete) handle({ type: 'end' })
  // Which shots were asked for, without what a closer look is given.
  const asked = () => again.mock.calls.map(([first, last]) => [first, last])
  return { again, asked, ready, moved, order, handle, sent, latest, released }
}

it.for(['ordinary', 'confirm', 'error'])('confirms a diagnostic end only after the closer search settles (%s)', async mode => {
  const retry = Promise.withResolvers<void>()
  const { handle, ready, again, moved, sent, latest } = missedShots({ count: 96, closer: [] })
  ready.mockImplementation(first => first === 24)
  again.mockImplementationOnce(async (first, last) => { await retry.promise; return moved(first, last) })
  const settled = () => sent.filter(m => m.type === 'plans' && m.settled)
  try {
    handle(pausedAt(2, 0))
    handle(mode === 'ordinary' ? { type: 'end' } : { type: 'end', confirm: true })
    await nextTurn()
    expect(again).toHaveBeenCalledOnce()
    expect(latest()?.decisions).toHaveLength(4)
    expect(settled()).toHaveLength(0)
    if (mode === 'error') retry.reject(new Error('closer search failed'))
    else retry.resolve()
    await nextTurn()
    expect(settled()).toHaveLength(mode === 'confirm' ? 1 : 0)
    if (mode === 'error') expect(sent.at(-1)).toEqual({ type: 'original', reason: 'closer search failed' })
    else expect(latest()?.decisions.map(d => d.converted)).toEqual([false, true, false, false])
    handle(pausedAt(3, 0))
    await nextTurn()
    expect(settled()).toHaveLength(mode === 'confirm' ? 1 : 0)
  } finally {
    retry.resolve()
    handle({ type: 'give-end', from: 0, to: 0 })
  }
})

it.for(['hide', 'strict'])('returns an unopened second look when it leaves the display selection (%s)', async (action) => {
  const { again, ready, moved, handle, latest, released } = missedShots()
  await vi.waitFor(() => expect(latest()?.decisions).toHaveLength(4))
  const release = vi.fn()
  const take = vi.fn(() => ({ release, pictures: vi.fn() }))
  again.mockImplementationOnce(async (a, b) => {
    const shot = moved(a, b).shot!
    shot.moved!.held = [{ k: 20, t: 8, why: 'edge' }]
    shot.moved!.readings = { outputs: Array.from({ length: shot.outputs }, (): Reading => [0]), tau: 5, changes: [] }
    return { first: a, last: b, reason: 'moved', shot, checked: shot, take }
  })
  ready.mockImplementation((a) => a === 24)
  handle(pausedAt(2, 1))
  await vi.waitFor(() => expect(released).toHaveBeenCalledOnce())
  expect(take).toHaveBeenCalledOnce()
  expect(take.mock.invocationCallOrder[0]).toBeLessThan(released.mock.invocationCallOrder[0]!)
  expect(release).not.toHaveBeenCalled()
  expect(latest()?.decisions[1]?.converted).toBe(true)
  expect(mock.begin).not.toHaveBeenCalled()
  handle(action === 'hide' ? { ...pausedAt(3, 1), background: true } : { ...pausedAt(3, 1), mode: 'strict' })
  if (action === 'strict') await vi.waitFor(() => expect(latest()?.decisions[1]?.reason).toBe('edge'))
  await vi.waitFor(() => expect(release).toHaveBeenCalledOnce())
  handle(clock(4, 1))
  await vi.waitFor(() => expect(mock.begin).toHaveBeenCalledOnce())
  expect(mock.begin.mock.calls[0]![2]).toBeUndefined()
  expect(again).toHaveBeenCalledOnce()
})

it('judges shots that came too late once the video is paused, the nearest first and each once a pause', async () => {
  const { again, asked, ready, moved, order, handle, sent, latest } = missedShots()
  await vi.waitFor(() => expect(latest()?.decisions).toHaveLength(4))
  // While the video plays they stay as they are, for as long as they could not be ready.
  handle(clock(1, 0.2))
  expect(again).not.toHaveBeenCalled()
  ready.mockReturnValue(true)
  again.mockImplementationOnce(async (first, last) => { order.push(`again ${first}`); return moved(first, last) })
    .mockImplementationOnce(async (first, last) => { order.push(`again ${first}`); return { first, last, reason: 'already playing', late: true } })
    .mockImplementationOnce(async (first) => { order.push(`again ${first}`); return undefined })
  handle(pausedAt(2, 1))
  await vi.waitFor(() => expect(again).toHaveBeenCalledTimes(3))
  await vi.waitFor(() => expect(mock.trimSpare).toHaveBeenCalled())
  expect(asked()).toEqual([[24, 47], [48, 71], [72, 95]])
  expect(latest()?.decisions.map((d) => [d.converted, d.reason])).toEqual([
    [false, 'not enough time'], [true, 'moved'], [false, 'already playing'], [false, 'not enough time'],
  ])
  expect(latest()?.plans).toHaveLength(1)
  for (let i = 0; i < 20; i++) handle(pausedAt(2, 1))
  await nextTurn()
  expect(again).toHaveBeenCalledTimes(3)
  // Another pause is another chance, for those still without an answer.
  handle(clock(2, 1.1))
  handle(pausedAt(3, 1.5))
  await vi.waitFor(() => expect(again).toHaveBeenCalledTimes(5))
  expect(asked().slice(3)).toEqual([[48, 71], [72, 95]])
  await vi.waitFor(() => expect(latest()?.decisions.map((d) => d.converted)).toEqual([false, true, true, true]))
  // Hosts heard of each shot once. The plans and the decision list carry the change.
  expect(sent.filter((m) => m.type === 'shot')).toHaveLength(4)
  expect(order.slice(0, 2)).toEqual(['scan 0', 'again 24'])
})

it('judges a missed shot after a jump back, but none that has begun to play or is behind', async () => {
  const { again, asked, ready, handle, latest } = missedShots()
  await vi.waitFor(() => expect(latest()?.decisions).toHaveLength(4))
  handle(clock(2, 3.5))
  ready.mockReturnValue(true)
  handle(clock(3, 1.2))
  await vi.waitFor(() => expect(again).toHaveBeenCalledTimes(2))
  expect(asked()).toEqual([[48, 71], [72, 95]])
  await vi.waitFor(() => expect(latest()?.decisions.map((d) => d.converted)).toEqual([false, false, true, true]))
})

it('gives a pan its chance when the viewer pauses inside it, while a second of it is left', async () => {
  const { again, asked, ready, handle, latest } = missedShots()
  await vi.waitFor(() => expect(latest()?.decisions).toHaveLength(4))
  ready.mockImplementation((first) => first === 0)
  handle(pausedAt(2, 0.05))
  await nextTurn()
  expect(again).not.toHaveBeenCalled()
  handle(pausedAt(3, 0))
  await vi.waitFor(() => expect(asked()).toEqual([[0, 23]]))
})

it('takes missed shots before it scans on, and never waits for one that is not ready', async () => {
  const { again, ready, order, handle, latest } = missedShots()
  await vi.waitFor(() => expect(latest()?.decisions).toHaveLength(4))
  ready.mockImplementation((first) => first === 72)
  handle(pausedAt(2, 0))
  await vi.waitFor(() => expect(again).toHaveBeenCalledTimes(1))
  ready.mockImplementation((first) => first !== 72)
  handle(fragment(145, 48))
  await vi.waitFor(() => expect(again).toHaveBeenCalledTimes(6))
  expect(order).toEqual(['scan 0', 'again 72', 'again 0', 'again 24', 'again 48', 'scan 96', 'again 96', 'again 120'])
})

it('looks closer at a shot without a move only once nothing is left to scan, and once a pause', async () => {
  const closer: Links = []
  const { again, moved, ready, order, handle, latest } = missedShots({ closer })
  await vi.waitFor(() => expect(latest()?.decisions).toHaveLength(4))
  again.mockImplementationOnce(async (first, last) => { order.push(`again ${first}`); return { first, last, reason: 'already playing', late: true } })
    .mockImplementationOnce(async (first, last) => { order.push(`again ${first}`); return { first, last, reason: 'stopped' } })
  ready.mockReturnValue(true)
  handle(fragment(145, 48))
  await vi.waitFor(() => expect(again).toHaveBeenCalledTimes(5))
  expect(order).toEqual(['scan 0', 'scan 96', 'again 24', 'again 48', 'again 72', 'again 96', 'again 120'])
  for (const call of again.mock.calls) expect(call[2]).toBe(closer)
  // What was known of a shot stands when the closer look came too late.
  await vi.waitFor(() => expect(latest()?.decisions.map((d) => d.reason)).toEqual(['no move', 'no move', 'stopped', 'moved', 'moved', 'moved']))
  handle(pausedAt(2, 0))
  await vi.waitFor(() => expect(again).toHaveBeenCalledTimes(7))
  expect(again.mock.calls.slice(5)).toEqual([[0, 23, closer], [24, 47, closer]])
  // A second chance can end the same way, and then the closer look comes after it.
  const late = missedShots()
  await vi.waitFor(() => expect(late.latest()?.decisions).toHaveLength(4))
  late.again.mockImplementation(async (first, last, pairs) => (pairs ? moved(first, last) : { first, last, reason: 'no move', closer }))
  late.ready.mockImplementation((first) => first === 48)
  late.handle(pausedAt(2, 0))
  await vi.waitFor(() => expect(late.latest()?.decisions.map((d) => d.converted)).toEqual([false, false, true, false]))
  expect(late.again.mock.calls).toEqual([[48, 71, undefined], [48, 71, closer]])
})

/** A scan that has read its first second when playback is at `at`. A picture takes `read` ms to read there, and a long camera
 * move `pan` ms until it is linked. */
const slowScan = async (lead: { read: number, pan: number } | undefined, at: number, o: {
  change?: Partial<Clock>, seconds?: number, codec?: string, ended?: boolean, undecided?: boolean, through?: number,
} = {}) => {
  const { change, seconds = 10, codec = 'hvc1.2.4.L120.B0', through = 24 * (seconds - 1) } = o
  mock.codec = codec
  const groups: number[] = [], reading = Promise.withResolvers<void>()
  const scan = async (first: number) => {
    groups.push(first)
    if (!first) await reading.promise
  }
  mock.scan.mockImplementation(scan)
  if (o.undecided) mock.open.mockImplementationOnce(async () => ({ destroy: mock.release, pause: mock.pause, lead: mock.lead, scan: (g: Group) => scan(g.first) }))
  const { handle, sent } = setup(start.pts, '/decoder.js')
  handle(clock(1, 0))
  // WebCodecs wants 48 pictures beyond a group before it reads it.
  handle(fragment(0, 73))
  await vi.waitFor(() => expect(groups).toEqual([0]))
  handle(fragment(73, 24 * seconds - 72))
  if (o.ended) handle({ type: 'end' })
  mock.lead.mockReturnValue(lead)
  handle({ ...clock(1, at), ...change })
  reading.resolve()
  await vi.waitFor(() => expect(groups.at(-1)).toBe(through))
  return { handle, groups, decisions: () => sent.filter((m) => m.type === 'plans').at(-1)!.decisions.map((d) => [d.start, d.end, d.reason]) }
}

it.for([
  { what: 'behind playback', at: 3, lead: { read: 50, pan: 4000 }, to: 168 },
  { what: 'ahead of playback with too little time', at: 0.3, lead: { read: 50, pan: 1000 }, to: 48 },
  // It would win six seconds back only after more than six seconds of film.
  { what: 'behind although it reads faster', at: 2, lead: { read: 500 / 24, pan: 5100 }, to: 192 },
  { what: 'behind at double speed', at: 3, rate: 2, lead: { read: 15, pan: 2000 }, to: 168 },
  { what: 'behind with enough of the video left', at: 3, lead: { read: 50, pan: 3000 }, ended: true, to: 144 },
])('skips ahead to where a long camera move has its time ($what)', async ({ at, rate = 1, lead, ended, to }) => {
  const through = ended ? 240 : 216
  const { groups, decisions } = await slowScan(lead, at, { change: { rate }, ended, through })
  // What follows has its time as well, so it leaves out no more.
  expect(groups).toEqual([0, ...Array.from({ length: (through - to) / 24 + 1 }, (_, i) => to + 24 * i)])
  expect(decisions()).toEqual([[0, 1, 'moved'], [1, to / 24, 'skipped to keep up']])
})

it.for([
  { what: 'the video is paused', at: 3, lead: { read: 50, pan: 4000 }, change: { playing: false, paused: true } },
  { what: 'the viewer seeks', at: 3, lead: { read: 50, pan: 4000 }, change: { playing: false } },
  { what: 'nearly all of its time is left', at: 0.15, lead: { read: 50, pan: 1000 } },
  { what: 'reading soon wins the time back', at: 2, lead: { read: 500 / 24, pan: 4900 } },
  { what: 'the shot being read could still be ready', at: 3, lead: undefined },
  { what: 'less of the video would be left than a long camera move needs', at: 3, lead: { read: 50, pan: 4000 }, ended: true },
])('leaves nothing out while $what', async ({ at, lead, change, ended }) => {
  const through = ended ? 240 : 216
  const { groups, decisions } = await slowScan(lead, at, { change, ended, through })
  expect(groups).toEqual(Array.from({ length: through / 24 + 1 }, (_, i) => 24 * i))
  expect(decisions()).toEqual([[0, 1, 'moved']])
})

it('skips to the last loaded second where even that comes too early, and on from there as more is loaded', async () => {
  const { handle, groups, decisions } = await slowScan({ read: 50, pan: 30_000 }, 3, { seconds: 5 })
  expect(groups).toEqual([0, 96])
  handle(fragment(121, 120))
  await vi.waitFor(() => expect(groups).toEqual([0, 96, 216]))
  expect(decisions()).toEqual([[0, 1, 'moved'], [1, 4, 'skipped to keep up'], [4, 9, 'skipped to keep up']])
  // What was left out goes with the packets of its first picture, as a shot does.
  const s: Window = mock.open.mock.calls[0]![1]
  s.groups.splice(0, 2)
  handle(fragment(241, 1))
  await vi.waitFor(() => expect(decisions()).toEqual([[4, 9, 'skipped to keep up']]))
})

it('skips no further than to what the browser can decode by now', async () => {
  const { groups } = await slowScan({ read: 50, pan: 30_000 }, 3, { codec: 'avc1.640028', seconds: 8, through: 120 })
  expect(groups).toEqual([0, 120])
})

it('names all that it left out where no shot had an answer before', async () => {
  const { decisions } = await slowScan({ read: 50, pan: 4000 }, 3, { undecided: true })
  expect(decisions()).toEqual([[0, 7, 'skipped to keep up']])
})

/** Decoders in the background that finish a group at once, and a scan that reads each group from them alone. */
const inBackground = (then: (g: Group, decision: (d: Decision) => void) => Promise<void> | void, again?: () => Promise<void>) => {
  mock.codec = 'hvc1.2.4.L120.B0'
  const workers: { posted: Command[], terminate: ReturnType<typeof vi.fn> }[] = []
  const spawn = () => {
    const posted: Command[] = [], terminate = vi.fn()
    const w = { onmessage: (_e: unknown) => {}, terminate, postMessage: (m: Command) => {
      posted.push(m)
      if (m.type === 'decode') for (let n = m.first; n <= m.last; n++) w.onmessage({ data: { type: 'frame', n, data: new Uint8Array(1) } })
    } }
    workers.push({ posted, terminate })
    return w as unknown as Worker
  }
  const loans = { lend: vi.fn(() => [new Uint8Array(3)]), lost: vi.fn() }
  mock.open.mockImplementationOnce(async (_g: unknown, _s: Window, hooks: { decision: (d: Decision) => void }) => ({
    destroy: mock.release, pause: mock.pause, lead: mock.lead, trimSpare: mock.trimSpare, loans, ready: () => !!again, again,
    scan: async (g: Group, prepared: NonNullable<Feed['planes']>) => {
      const r = prepared({ config: { codec: '' }, units: [], data: async () => new Uint8Array() }, {})
      await r.range(0, g.last - g.first, async () => {})
      r.close()
      await then(g, hooks.decision)
    },
  }))
  const { handle } = session(() => {}, spawn)
  handle({ ...start, decoderUrl: '/decoder.js' })
  return { handle, workers, loans, begun: () => workers.flatMap((w) => w.posted).filter((m) => m.type === 'decode').map((m) => m.first) }
}

const decoderCases = [
  { threads: 5, count: 1, groups: [0, 24, 48, 72], beforeSkip: [0] },
  { threads: 6, count: 2, groups: [0, 48, 24, 72], beforeSkip: [0, 24] },
]

it.for(decoderCases.flatMap((c) => ['paused', 'complete', 'playing', 'busy'].map((when) => ({ ...c, when }))))(
  'recovers idle decoder loans before a second look ($when, $threads threads)',
  async ({ threads, count, when }) => {
    vi.stubGlobal('navigator', { hardwareConcurrency: threads })
    const lost: number[] = []
    const { handle, loans } = inBackground((g, decision) => {
      if (g.first === (when === 'busy' ? 0 : 72)) {
        decision({ first: g.first, last: g.last, reason: 'already playing', late: true })
      }
    }, async () => { lost.push(loans.lost.mock.calls.length) })
    handle(when === 'playing' ? clock(1, 0) : pausedAt(1, 0))
    handle(fragment(0, when === 'complete' ? 96 : 97))
    if (when === 'complete') handle({ type: 'end' })
    await vi.waitFor(() => expect(lost).toHaveLength(1))
    expect(lost).toEqual([when === 'complete' || when === 'paused' ? count : 0])
  },
)

it.for(decoderCases.flatMap((c) => ['in a pause', 'at the end of the video'].map((when) => ({ ...c, when }))))(
  'lets the decoders in the background borrow scan buffers and closes idle ones $when ($threads threads)',
  async ({ threads, count, groups, when }) => {
    vi.stubGlobal('navigator', { hardwareConcurrency: threads })
    const ended = when !== 'in a pause'
    // A shot that came too late keeps the analysis, for a jump back.
    const { handle, workers, loans, begun } = inBackground((g, decision) => {
      if (!g.first) decision({ first: 0, last: 23, reason: 'not enough time', late: true })
    })
    handle(ended ? clock(1, 0) : { ...clock(1, 0, false), paused: true })
    handle(fragment(0, ended ? 96 : 97))
    if (ended) handle({ type: 'end' })
    await vi.waitFor(() => expect(begun()).toEqual(groups))
    await vi.waitFor(() => expect(mock.trimSpare).toHaveBeenCalled())
    expect(mock.release).not.toHaveBeenCalled()
    expect(workers).toHaveLength(count)
    for (const w of workers) {
      expect(w.posted.some((m) => m.type === 'return' && m.data.length === 3)).toBe(true)
      expect(w.terminate).toHaveBeenCalledOnce()
    }
    expect(loans.lost).toHaveBeenCalledTimes(count)
  },
)

it.for(decoderCases)('prepares the groups after a skip in the background ($threads threads)', async ({ threads, beforeSkip }) => {
  vi.stubGlobal('navigator', { hardwareConcurrency: threads })
  const reading = Promise.withResolvers<void>(), read: number[] = []
  const { handle, begun } = inBackground(async (g) => {
    read.push(g.first)
    if (!g.first) await reading.promise
  })
  handle(clock(1, 0))
  handle(fragment(0, 241))
  await vi.waitFor(() => expect(read).toEqual([0]))
  expect(begun()).toEqual(beforeSkip)
  mock.lead.mockReturnValue({ read: 50, pan: 4000 })
  handle(clock(1, 3))
  reading.resolve()
  await vi.waitFor(() => expect(read).toEqual([0, 168, 192, 216]))
  expect(begun().sort((a, b) => a - b)).toEqual([...beforeSkip, 168, 192, 216])
})

it('keeps the analysis while a missed shot could still be judged, and ends it with the video', async () => {
  const { asked, ready, handle, latest } = missedShots({ count: 96, complete: true })
  await vi.waitFor(() => expect(latest()?.decisions).toHaveLength(4))
  // Nothing is left to scan, so the pictures for the scan go back.
  await vi.waitFor(() => expect(mock.trimSpare).toHaveBeenCalled())
  ready.mockReturnValue(true)
  handle(pausedAt(2, 2))
  await vi.waitFor(() => expect(asked()).toEqual([[48, 71], [72, 95]]))
  // The viewer can still jump back to the two shots behind.
  await nextTurn()
  expect(mock.release).not.toHaveBeenCalled()
  handle(clock(3, 0))
  await vi.waitFor(() => expect(asked().slice(2)).toEqual([[0, 23], [24, 47]]))
  // Every shot has its answer, so nothing keeps the analysis.
  await vi.waitFor(() => expect(mock.release).toHaveBeenCalledOnce())
  const other = missedShots({ count: 96, complete: true })
  await vi.waitFor(() => expect(other.latest()?.decisions).toHaveLength(4))
  other.handle({ ...clock(2, 4, false), ended: true })
  await vi.waitFor(() => expect(mock.release).toHaveBeenCalledTimes(2))
  expect(other.again).not.toHaveBeenCalled()
})

it('ends the analysis once the packets of every missed shot are gone', async () => {
  const { again, ready, handle, latest } = missedShots({ count: 96, complete: true })
  await vi.waitFor(() => expect(latest()?.decisions).toHaveLength(4))
  await nextTurn()
  expect(mock.release).not.toHaveBeenCalled()
  const s: Window = mock.open.mock.calls[0]![1]
  s.groups.length = 0
  ready.mockReturnValue(true)
  handle(clock(2, 0))
  await vi.waitFor(() => expect(mock.release).toHaveBeenCalledOnce())
  expect(again).not.toHaveBeenCalled()
})

it('keeps what a second chance found out for the other modes', async () => {
  const { again, ready, handle, latest } = missedShots()
  await vi.waitFor(() => expect(latest()?.decisions).toHaveLength(4))
  const reason = '4.10% of the frame moves on a track of its own over one moving track', share = 0.041
  const found = (first: number, last: number) => {
    const span = { frames: [first, last] as [number, number], ...outputsIn(first, last, Infinity, [2, 5]) }
    const outputs = Array.from({ length: span.outputs }, (_, k): Reading => [(span.first + k) % 5 ? [0.03, 0.3, 190, 0, 0, 0, 0] : 0])
    const checked: NonNullable<Decision['checked']> = { ...span, verdict: 'repeat', autoRefusal: reason, independentShare: share,
      tried: { tracks: [], lead: 0, tau: 0.02, readings: { tau: 5, outputs, changes: [] } } }
    const linked = { tracks: [], lead: 0, tau: 0.02, kind: { native: true, format: 'I420', matrix: 'bt709' } as const }
    return { checked, deferred: { span, linked, share, reason } }
  }
  // Auto refuses both. One was checked in full, the other is checked once a mode asks for it.
  const whole = found(24, 47), open = found(48, 71)
  again.mockImplementation(async (first, last) => {
    if (first === 24) return { first, last, reason, independentShare: share, checked: whole.checked }
    if (first === 48) return { first, last, reason, independentShare: share, deferred: open.deferred }
    return undefined
  })
  mock.recheck.mockResolvedValue(open.checked)
  ready.mockReturnValue(true)
  handle(pausedAt(2, 0))
  await vi.waitFor(() => expect(again).toHaveBeenCalledTimes(4))
  await vi.waitFor(() => expect(latest()?.decisions.map((d) => [d.converted, d.reason])).toEqual([
    [false, 'not enough time'], [false, reason], [false, reason], [false, 'not enough time'],
  ]))
  handle({ ...clock(3, 0, false), mode: 'keep' })
  await vi.waitFor(() => expect(latest()?.decisions.map((d) => d.converted)).toEqual([false, true, true, false]))
  expect(mock.recheck).toHaveBeenCalledOnce()
  expect(mock.recheck.mock.calls[0]![2]).toBe(open.deferred)
})

it('drops the answer for a shot that left the window meanwhile', async () => {
  const { again, moved, ready, handle, latest } = missedShots()
  await vi.waitFor(() => expect(latest()?.decisions).toHaveLength(4))
  const hold = Promise.withResolvers<Decision | undefined>()
  again.mockReturnValueOnce(hold.promise)
  ready.mockImplementation((first) => first === 0)
  handle(pausedAt(2, 0))
  await vi.waitFor(() => expect(again).toHaveBeenCalledOnce())
  const s: Window = mock.open.mock.calls[0]![1]
  s.groups.shift()
  handle(fragment(145, 1))
  const take = vi.fn()
  hold.resolve({ ...moved(0, 23), take })
  await nextTurn()
  await vi.waitFor(() => expect(latest()?.decisions.every((d) => !d.converted)).toBe(true))
  expect(latest()?.plans).toEqual([])
  expect(take).not.toHaveBeenCalled()
})

it.for([undefined, []])('gives the sections of a long shot no second chance, and none to a hidden page', async (closer) => {
  const sections = missedShots({ piece: true, closer })
  await vi.waitFor(() => expect(sections.latest()?.decisions).toHaveLength(4))
  sections.ready.mockReturnValue(true)
  sections.handle(pausedAt(2, 0))
  await vi.waitFor(() => expect(mock.trimSpare).toHaveBeenCalled())
  expect(sections.again).not.toHaveBeenCalled()
  const { again, ready, handle, latest } = missedShots()
  await vi.waitFor(() => expect(latest()?.decisions).toHaveLength(4))
  ready.mockReturnValue(true)
  handle({ ...pausedAt(2, 0), background: true })
  await nextTurn()
  expect(again).not.toHaveBeenCalled()
  handle(pausedAt(3, 0))
  await vi.waitFor(() => expect(again).toHaveBeenCalledTimes(4))
})

it('finishes a check during a pause before giving back spare buffers', async () => {
  const { checked, handle, latest } = skippedMotion(false)
  const hold = Promise.withResolvers<unknown>()
  mock.recheck.mockReturnValueOnce(hold.promise)
  await vi.waitFor(() => expect(latest()?.decisions).toHaveLength(1))
  handle({ ...clock(2, 0.05, false), paused: true, mode: 'keep' })
  await vi.waitFor(() => expect(mock.recheck).toHaveBeenCalledOnce())
  expect(mock.trimSpare).not.toHaveBeenCalled()
  hold.resolve(checked)
  await vi.waitFor(() => expect(mock.trimSpare).toHaveBeenCalled())
  expect(latest()?.plans).toHaveLength(1)
  expect(mock.recheck).toHaveBeenCalledOnce()
  expect(mock.scan).toHaveBeenCalledOnce()
})

it('drops a pending plan if an open group loses the predecessor needed for its leading pictures', async () => {
  const { checked, handle, latest } = skippedMotion(false)
  const hold = Promise.withResolvers<unknown>()
  mock.recheck.mockReturnValueOnce(hold.promise)
  await vi.waitFor(() => expect(latest()?.decisions).toHaveLength(1))
  handle({ ...clock(2, 0, false), mode: 'keep' })
  await vi.waitFor(() => expect(mock.recheck).toHaveBeenCalledOnce())
  const s: Window = mock.open.mock.calls[0]![1]
  // Emulate an eviction exposing an open GOP with two leading pictures.
  const first = s.groups[0]!
  first.samples[0]!.key = false
  first.samples.unshift({ ...first.samples.splice(2, 1)[0]!, key: true, open: true })
  handle(fragment(73, 1))
  hold.resolve(checked)
  await vi.waitFor(() => expect(latest()?.decisions).toEqual([]))
  expect(latest()?.plans).toEqual([])
})

it('can retain two adjacent shots, releases each after display and seeks back by decoding', async () => {
  const a = { pictures: vi.fn() as unknown as Pictures, release: vi.fn() }
  const b = { pictures: vi.fn() as unknown as Pictures, release: vi.fn() }
  const take = vi.fn().mockReturnValueOnce(a).mockReturnValueOnce(b)
  mock.open.mockImplementationOnce(async (_g: unknown, _s: unknown, hooks: { decision: (d: Decision) => void }) => ({
    destroy: mock.release, pause: mock.pause, lead: mock.lead,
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
  expect(take).toHaveBeenCalledTimes(2)
  expect(mock.begin.mock.calls[0]![2]).toBe(a.pictures)
  handle(clock(2, 0.6))
  await vi.waitFor(() => expect(mock.begin).toHaveBeenCalledTimes(2))
  expect(mock.begin.mock.calls[1]![2]).toBe(b.pictures)
  expect(a.release).toHaveBeenCalledOnce()
  expect(b.release).not.toHaveBeenCalled()
  handle(clock(3, 0))
  await vi.waitFor(() => expect(mock.begin).toHaveBeenCalledTimes(3))
  expect(mock.begin.mock.calls[2]![2]).toBeUndefined()
  handle({ ...clock(4, 0), mode: 'original' })
  await vi.waitFor(() => expect(b.release).toHaveBeenCalledOnce())
  expect(a.release).toHaveBeenCalledOnce()
})

it('queues the start of the next pan before the cut without replaying the previous pan', async () => {
  mock.open.mockImplementationOnce(async (_g: unknown, _s: Window, hooks: { decision: (d: Decision) => void }) => ({
    destroy: mock.release, pause: mock.pause, lead: mock.lead,
    scan: async () => {
      for (const first of [0, 12]) {
        hooks.decision({
          first, last: first + 11, reason: 'moved',
          shot: { frames: [first, first + 11], verdict: 'moved', ...outputsIn(first, first + 11, 72, [2, 5]) },
        })
      }
    },
  }))
  const { handle } = setup()
  handle(clock(1, 0.26))
  handle(fragment(0, 73))
  await vi.waitFor(() => expect(mock.draw).toHaveBeenCalledWith(31, 'bt709', 'off'))
  expect(mock.prime.mock.calls).toEqual([[14], [29]])
  handle(clock(1, 0.32))
  await vi.waitFor(() => expect(mock.draw).toHaveBeenCalledWith(35, 'bt709', 'off'))
  const frames = mock.draw.mock.calls.map(([k]) => k)
  expect(frames).toEqual(Array.from({ length: frames.length }, (_, i) => frames[0] + i))
  expect(mock.begin).toHaveBeenCalledTimes(2)
  handle(clock(2, 0))
  await vi.waitFor(() => expect(mock.draw).toHaveBeenCalledWith(0, 'bt709', 'off'))
  expect(mock.begin).toHaveBeenCalledTimes(3)
})

it.for([true, false])('tries a paused pan only when its display starts, pictures available: %s', async (available) => {
  const retained = { pictures: vi.fn() as unknown as Pictures, release: vi.fn() }
  const claim = vi.fn(() => available ? retained : undefined)
  const offer = vi.fn(() => claim)
  mock.open.mockImplementationOnce(async (_g: unknown, _s: Window, hooks: { decision: (d: Decision) => void }) => ({
    destroy: mock.release, pause: mock.pause, lead: mock.lead,
    scan: async () => hooks.decision({
      first: 0, last: 23, reason: 'moved', offer,
      shot: { frames: [0, 23], first: 0, outputs: 59, verdict: 'moved' },
    }),
  }))
  const { handle } = setup()
  handle(clock(1, 0, false))
  handle(fragment(0, 73))
  await vi.waitFor(() => expect(offer).toHaveBeenCalledOnce())
  expect(claim).not.toHaveBeenCalled()
  handle(clock(2, 0.2))
  await vi.waitFor(() => expect(mock.begin).toHaveBeenCalledOnce())
  expect(claim).toHaveBeenCalledOnce()
  expect(mock.begin.mock.calls[0]![2]).toBe(available ? retained.pictures : undefined)
  handle(clock(3, 0.2, false))
  await nextTurn()
  expect(retained.release).toHaveBeenCalledTimes(available ? 1 : 0)
  handle(clock(4, 0.2))
  await vi.waitFor(() => expect(mock.begin).toHaveBeenCalledTimes(2))
  expect(claim).toHaveBeenCalledOnce()
  expect(mock.begin.mock.calls[1]![2]).toBeUndefined()
})

it('keeps the offer if playback pauses during renderer startup', async () => {
  const setupDisplay = Promise.withResolvers<void>()
  mock.paint.mockImplementationOnce(async () => {
    await setupDisplay.promise
    return { begin: mock.begin, destroy: mock.display }
  })
  const held = { pictures: vi.fn() as unknown as Pictures, release: vi.fn() }
  const claim = vi.fn(() => held)
  mock.open.mockImplementationOnce(async (_g: unknown, _s: Window, hooks: { decision: (d: Decision) => void }) => ({
    destroy: mock.release, pause: mock.pause, lead: mock.lead,
    scan: async () => hooks.decision({
      first: 0, last: 23, reason: 'moved', offer: () => claim,
      shot: { frames: [0, 23], first: 0, outputs: 59, verdict: 'moved' },
    }),
  }))
  const { handle } = setup()
  handle(clock(1, 0, false))
  handle(fragment(0, 73))
  await nextTurn()
  handle(clock(2, 0.1))
  await vi.waitFor(() => expect(mock.paint).toHaveBeenCalledOnce())
  handle(clock(3, 0.1, false))
  setupDisplay.resolve()
  await nextTurn()
  expect(claim).not.toHaveBeenCalled()
  expect(mock.begin).not.toHaveBeenCalled()
  handle(clock(4, 0.1))
  await vi.waitFor(() => expect(mock.begin).toHaveBeenCalledOnce())
  expect(mock.begin.mock.calls[0]![2]).toBe(held.pictures)
  expect(claim).toHaveBeenCalledOnce()
})

it('opens a fresh decoder when a paused shot has already given up its first pictures', async () => {
  const pixels = { pictures: vi.fn() as unknown as Pictures, release: vi.fn() }
  mock.open.mockImplementationOnce(async (_g: unknown, _s: Window, hooks: { decision: (d: Decision) => void }) => ({
    destroy: mock.release, pause: mock.pause, lead: mock.lead,
    scan: async () => hooks.decision({
      first: 0, last: 23, reason: 'moved', take: () => pixels,
      shot: { frames: [0, 23], verdict: 'moved', first: 0, outputs: 59 },
    }),
  }))
  const { handle } = setup()
  handle(clock(1, 0))
  handle(fragment(0, 73))
  await vi.waitFor(() => expect(mock.draw).toHaveBeenCalled())
  handle(clock(2, 0.1, false))
  await vi.waitFor(() => expect(pixels.release).toHaveBeenCalledOnce())
  expect(mock.close).toHaveBeenCalledBefore(pixels.release)
  handle(clock(3, 0.1))
  await vi.waitFor(() => expect(mock.begin).toHaveBeenCalledTimes(2))
  expect(mock.begin.mock.calls.map((args) => args[2])).toEqual([pixels.pictures, undefined])
})

const portablePan = () => {
  const pixels = { pictures: vi.fn() as unknown as Pictures, release: vi.fn() }
  const outputs = Array.from({ length: 179 }, (_, k): Reading => {
    const counts = k % 5 ? [0, 0.3, 0, 0, 0, 0, 0] as const : 0
    return k === 20 ? [counts, [17, 26, 16]] : [counts]
  })
  const shot: Shot = {
    frames: [0, 71], verdict: 'moved', first: 0, outputs: 179, moved: {
      tracks: [], lead: 0, tau: 0.02, held: [{ k: 20, t: 8, why: 'edge' }], readings: { outputs, tau: 5, changes: [] },
    },
  }
  mock.open.mockImplementationOnce(async (_g: unknown, s: Window, hooks: { decision: (d: Decision) => void }) => {
    s.planes = vi.fn()
    return {
      destroy: mock.release, pause: mock.pause, lead: mock.lead,
      scan: async (group: Group) => {
        if (!group.first) hooks.decision({ first: 0, last: 71, reason: 'moved', take: () => pixels, shot, checked: shot })
      },
    }
  })
  const run = setup()
  run.handle(clock(1, 0))
  run.handle(fragment(0, 121))
  return { ...run, pixels }
}

it('keeps a portable reader through pause and comparison, with a new handoff and the selected holds', async () => {
  const { handle, frames, pixels } = portablePan()
  await vi.waitFor(() => expect(frames().length).toBeGreaterThan(0))
  mock.resume.mockReturnValue(8)
  handle(clock(2, 0.2, false))
  handle(clock(2, 0.2))
  const first = (epoch: number) => frames().find((p) => p.epoch === epoch)
  await vi.waitFor(() => expect(first(2)).toBeDefined())
  expect(first(2)!.join?.pts).toBeCloseTo(10 / 24, 8)
  expect(mock.resume).toHaveBeenCalledOnce()
  expect(mock.resume.mock.calls[0]![0].moved.held[0].k).toBe(20)
  handle({ ...clock(3, 0.2), mode: 'original' })
  await new Promise((resolve) => setTimeout(resolve, 0))
  expect(first(3)).toBeUndefined()
  expect(pixels.release).not.toHaveBeenCalled()
  handle({ ...clock(4, 0.22), mode: { edge: 'keep' } })
  await vi.waitFor(() => expect(first(4)?.join?.pts).toBeCloseTo(8 / 24, 8))
  expect(mock.resume).toHaveBeenCalledTimes(2)
  expect(mock.resume.mock.calls[1]![0].moved.held).toEqual([])
  expect(mock.begin).toHaveBeenCalledOnce()
  expect(mock.close).not.toHaveBeenCalled()
  handle({ ...clock(5, 0.6, false), background: true })
  await vi.waitFor(() => expect(pixels.release).toHaveBeenCalledOnce())
  expect(mock.close).toHaveBeenCalledBefore(pixels.release)
  expect(mock.display).toHaveBeenCalledOnce()
})

it('releases a paused portable reader when its compressed group leaves the buffer', async () => {
  const { handle, frames, pixels } = portablePan()
  await vi.waitFor(() => expect(frames().length).toBeGreaterThan(0))
  handle(clock(2, 0.2, false))
  await new Promise((resolve) => setTimeout(resolve, 0))
  expect(mock.close).not.toHaveBeenCalled()
  const stream = mock.open.mock.calls[0]![1] as Window
  stream.groups.shift()
  handle(fragment(121, 23))
  await vi.waitFor(() => expect(pixels.release).toHaveBeenCalledOnce())
  expect(mock.close).toHaveBeenCalledBefore(pixels.release)
})

it('starts from compressed video on a backward seek beyond the portable reader’s retained frames', async () => {
  const { handle, frames, pixels } = portablePan()
  await vi.waitFor(() => expect(frames().length).toBeGreaterThan(0))
  handle(clock(1, 1.4))
  await vi.waitFor(() => expect(frames().at(-1)?.from).toBeGreaterThan(1.4))
  mock.resume.mockReturnValue(34)
  handle(clock(2, 0.13))
  await vi.waitFor(() => expect(frames().some((p) => p.epoch === 2)).toBe(true))
  expect(mock.begin).toHaveBeenCalledTimes(2)
  expect(mock.begin.mock.calls[1]![2]).toBeUndefined()
  expect(mock.close).toHaveBeenCalledBefore(pixels.release)
  expect(frames().find((p) => p.epoch === 2)!.join?.pts).toBeLessThan(0.4)
})

it('waits for the renderer to close before freeing an evicted shot', async () => {
  const pending = Promise.withResolvers<unknown>()
  const release = vi.fn()
  const pictures = vi.fn() as unknown as Pictures
  mock.draw.mockReturnValueOnce(pending.promise)
  mock.open.mockImplementationOnce(async (_g: unknown, _s: Window, hooks: { decision: (d: Decision) => void }) => ({
    destroy: mock.release, pause: mock.pause, lead: mock.lead,
    scan: async (g: Group) => {
      if (!g.first) hooks.decision({
        first: 0, last: 23, reason: 'moved', take: () => ({ pictures, release }),
        shot: { frames: [0, 23], verdict: 'moved', first: 0, outputs: 59 },
      })
    },
  }))
  const { handle } = setup()
  handle(clock(1, 0))
  handle(fragment(0, 73))
  await vi.waitFor(() => expect(mock.draw).toHaveBeenCalledOnce())
  const stream = mock.open.mock.calls[0]![1] as Window
  stream.groups.shift()
  handle(fragment(73, 24))
  expect(release).not.toHaveBeenCalled()
  pending.resolve(undefined)
  await vi.waitFor(() => expect(release).toHaveBeenCalledOnce())
  expect(mock.close).toHaveBeenCalledBefore(release)
})

it('releases a waiting scan on entering the background and on session failure', async () => {
  const { handle, fail } = setup()
  handle(fragment(0, 88))
  await vi.waitFor(() => expect(mock.scan).toHaveBeenCalled())
  handle({ ...clock(1, 0, false), background: true })
  handle({ ...clock(1, 0, false), background: true })
  expect(mock.pause).toHaveBeenCalledTimes(1)
  handle(clock(2, 0))
  fail(new Error('failed'))
  expect(mock.pause).toHaveBeenCalledTimes(2)
  expect(mock.pause.mock.calls).toEqual([[], ['dispose']])
})

it.for(['no ask', 'low-power'] as const)('opens the default adapter with no diagnostic ask, the one asked with it (%s)', async (power) => {
  if (power !== 'no ask') askTap({ type: 'diagnostic-stages', on: false, power }, () => {})
  try {
    const { handle } = setup()
    handle(clock(1, 0, false))
    handle(fragment(0, 73))
    await vi.waitFor(() => expect(mock.device).toHaveBeenCalledOnce())
    expect(mock.device).toHaveBeenCalledWith(power === 'no ask' ? 'default' : power)
  } finally {
    tapStop()
  }
})

it('can start analysis when the original video temporarily has no graphics adapter', async () => {
  mock.device.mockRejectedValueOnce(new NoAdapter('no adapter for default'))
  const { handle, sent } = setup()
  handle(clock(1, 0, false))
  handle(fragment(0, 73))
  await nextTurn()
  expect(mock.device.mock.calls).toEqual([['default'], ['default']])
  expect(mock.open).toHaveBeenCalledOnce()
  expect(sent.filter((m) => m.type === 'ready')).toHaveLength(1)
  expect(sent.some((m) => m.type === 'original')).toBe(false)
})

it.for([true, false])('ends on a persistent graphics error, missing adapter: %s', async (missing) => {
  const message = 'no adapter for default'
  mock.device.mockRejectedValue(missing ? new NoAdapter(message) : new Error(message))
  const { handle, sent } = setup()
  handle(fragment(0, 73))
  await nextTurn()
  handle(fragment(73, 24))
  await nextTurn()
  expect(mock.device).toHaveBeenCalledTimes(missing ? 2 : 1)
  expect(mock.open).not.toHaveBeenCalled()
  expect(sent.filter((m) => m.type === 'original')).toEqual([{ type: 'original', reason: message }])
})

it('starts the fast scanner without the scout completion probe', async () => {
  mock.fast = true
  const { handle, sent } = setup()
  handle(fragment(0, 73))
  await nextTurn()
  expect(mock.open).toHaveBeenCalledOnce()
  expect(mock.completion).not.toHaveBeenCalled()
  expect(sent).toContainEqual({ type: 'ready', decoder: 'webcodecs' })
  handle({ type: 'give-end', from: 0, to: 0 })
})

it('probes completion only for the scanner, even after reopening the display', async () => {
  const { handle, frames } = setup()
  handle(clock(1, 0, false))
  handle(fragment(0, 73))
  await nextTurn()
  expect(mock.completion).toHaveBeenCalledOnce()
  expect(mock.completion).toHaveBeenCalledWith(mock.open.mock.calls[0]![0].device)
  handle(clock(2, 0))
  await nextTurn()
  expect(frames().length).toBeGreaterThan(0)
  handle({ ...clock(3, 0.2, false), background: true })
  await nextTurn()
  handle(clock(4, 0.2))
  await nextTurn()
  expect(frames().some((p) => p.epoch === 4)).toBe(true)
  expect(mock.paint).toHaveBeenCalledTimes(2)
  expect(mock.completion).toHaveBeenCalledOnce()
})

it('does not retry a missing display adapter after the scan started', async () => {
  const { handle, sent } = setup()
  handle(clock(1, 0, false))
  handle(fragment(0, 73))
  await nextTurn()
  expect(mock.device).toHaveBeenCalledOnce()
  mock.device.mockRejectedValueOnce(new NoAdapter('no display adapter'))
  handle(clock(1, 0))
  await nextTurn()
  expect(mock.device).toHaveBeenCalledTimes(2)
  expect(mock.begin).not.toHaveBeenCalled()
  expect(sent.filter((m) => m.type === 'original')).toEqual([{ type: 'original', reason: 'no display adapter' }])
})

it.for(['stop', 'resume'] as const)('rechecks the clock before a second adapter request on %s', async (action) => {
  const attempt = Promise.withResolvers<never>()
  mock.device.mockReturnValueOnce(attempt.promise)
  const { handle, fail } = setup()
  handle(fragment(0, 73))
  await nextTurn()
  handle({ ...clock(2, 0, false), background: true })
  attempt.reject(new NoAdapter('no adapter for default'))
  await nextTurn()
  expect(mock.device).toHaveBeenCalledOnce()
  if (action === 'stop') fail('closed')
  else handle(clock(3, 0, false))
  await nextTurn()
  expect(mock.device).toHaveBeenCalledTimes(action === 'stop' ? 1 : 2)
  expect(mock.open).toHaveBeenCalledTimes(action === 'stop' ? 0 : 1)
})

it('opens the default display instead of offering it a finished low-power scan', async () => {
  askTap({ type: 'diagnostic-stages', on: false, power: 'low-power', displayPower: 'default' }, () => {})
  try {
    const { handle, frames, sent } = setup(-9.5)
    handle(pausedAt(1, 0))
    handle(fragment(0, 24))
    handle({ type: 'end' })
    await nextTurn()
    expect(mock.release).toHaveBeenCalledOnce()
    expect(mock.destroyed).toHaveBeenCalledExactlyOnceWith(1)
    expect(mock.paint).not.toHaveBeenCalled()
    handle(clock(1, 0.3))
    await nextTurn()
    expect(mock.device.mock.calls).toEqual([['low-power'], ['default']])
    expect(mock.paint.mock.calls[0]![0]).not.toBe(mock.open.mock.calls[0]![0])
    expect(frames().length).toBeGreaterThan(0)
    expect(sent.some((m) => m.type === 'original')).toBe(false)
  } finally { tapStop() }
})

it('keeps the presented video off the analysis device when the display has a different preference', async () => {
  askTap({ type: 'diagnostic-stages', on: false, power: 'low-power', displayPower: 'default' }, () => {})
  try {
    const { handle, sent } = setup()
    const block = Promise.withResolvers<void>()
    mock.scan.mockReturnValueOnce(block.promise)
    handle(pausedAt(1, 0))
    handle(fragment(0, 24))
    handle({ type: 'end' })
    await nextTurn()
    const scan = mock.open.mock.calls[0]![0].device
    scan.pushErrorScope = vi.fn()
    const frame = () => ({ close: vi.fn(), displayWidth: 1920, displayHeight: 1080 })
    const early = frame()
    handle({ type: 'surface', time: 0, frame: early as unknown as VideoFrame })
    await nextTurn()
    expect(early.close).toHaveBeenCalledOnce()
    expect(scan.pushErrorScope).not.toHaveBeenCalled()
    expect(sent).toContainEqual({ type: 'surface', time: 0, grid: undefined })
    block.resolve()
    await nextTurn()
    handle(clock(1, 0))
    await nextTurn()
    const display = mock.paint.mock.calls[0]![0].device
    display.pushErrorScope = vi.fn()
    const shown = frame()
    handle({ type: 'surface', time: 0.1, frame: shown as unknown as VideoFrame })
    await nextTurn()
    expect(shown.close).toHaveBeenCalledOnce()
    expect(display.pushErrorScope).toHaveBeenCalledWith('validation')
    expect(scan.pushErrorScope).not.toHaveBeenCalled()
  } finally { tapStop() }
})

it('primes a checked opening in the fast worker but keeps its pictures off the paused page', async () => {
  mock.fast = true
  const { handle, frames } = setup()
  handle(pausedAt(1, 0))
  handle(fragment(0, 73))
  await nextTurn()
  expect(mock.prime).toHaveBeenCalledExactlyOnceWith(0)
  expect(mock.draw).not.toHaveBeenCalled()
  expect(frames()).toHaveLength(0)
  handle(clock(1, 0))
  await nextTurn()
  expect(mock.prime).toHaveBeenCalledOnce()
  expect(frames().length).toBeGreaterThan(0)
})

it.for(['hidden', 'stalled', 'original', 'later', 'low-power', 'ended'])('keeps a %s startup out of fast display preparation', async reason => {
  mock.fast = true
  if (reason === 'low-power') askTap({ type: 'diagnostic-stages', on: false, power: 'low-power' }, () => {})
  try {
    const { handle, frames, fail } = setup()
    handle({ ...pausedAt(1, reason === 'later' ? 0.01 : 0), paused: reason !== 'stalled',
      background: reason === 'hidden', ended: reason === 'ended', mode: reason === 'original' ? 'original' : 'auto' })
    handle(fragment(0, 73))
    await nextTurn()
    expect(mock.prime).not.toHaveBeenCalled()
    expect(mock.paint).not.toHaveBeenCalled()
    expect(frames()).toHaveLength(0)
    fail('end')
  } finally { tapStop() }
})

type DisplaySample = (n: number, bytes: Uint8Array) => (() => void) | undefined
const samplePrimedFrames = (reject = false, warm?: Promise<void>) => {
  const pixels = 1920 * 1080
  const bytes = new Uint8Array(pixels * 3 / 2).fill(130)
  bytes.fill(88, pixels, pixels * 5 / 4)
  bytes.fill(168, pixels * 5 / 4)
  mock.prime.mockImplementationOnce(async (_k: number, take?: DisplaySample) => {
    const ready = Array.from({ length: 13 }, (_, n) => take?.(n, bytes))
    // The display reader can reuse its slot as soon as the callback returns.
    bytes.fill(0)
    if (reject) throw new UnverifiedPictures('unverified display')
    for (const publish of ready) publish?.()
    await warm
  })
}

it('matches colour from the first display read when a texture scan supplied no samples', async () => {
  mock.fast = true
  samplePrimedFrames()
  const { handle, sent, frames } = setup()
  handle({ ...pausedAt(1, 0), sampleColour: true })
  handle(fragment(0, 73))
  await nextTurn()
  const swatches = sent.filter(m => m.type === 'swatch')
  expect(swatches.map(m => Math.round(m.time * 24))).toEqual([1, 3, 4, 6, 7, 10])
  expect(Array.from(swatches[0]!.codes.subarray(1, 4))).toEqual([130, 88, 168])
  handle({ ...clock(1, 0), sampleColour: true })
  await nextTurn()
  expect(frames()).toHaveLength(0)
  handle({ ...clock(1, 0.13), sampleColour: true, colour: 'bt709-srgb' })
  await nextTurn()
  expect(frames().length).toBeGreaterThan(0)
  expect(mock.draw.mock.calls.every(([, colour]) => colour === 'bt709-srgb')).toBe(true)
})

const darkOpenings = [0, 2].flatMap(offset => ['black', 'grey', 'first only', 'second only'].map(lead => ({ lead, offset })))
it.for(darkOpenings)('keeps two late colour samples after a $lead opening, offset $offset', async ({ lead, offset }) => {
  mock.fast = true
  const pixels = 1920 * 1080
  const opening = new Uint8Array(pixels * 3 / 2).fill(128)
  opening.fill(lead === 'grey' ? 70 : 16, 0, pixels)
  if (lead === 'grey') opening.fill(140, pixels / 2, pixels)
  const colour = new Uint8Array(opening.length).fill(130)
  colour.fill(88, pixels, pixels * 5 / 4)
  colour.fill(168, pixels * 5 / 4)
  mock.prime.mockImplementationOnce(async (_k: number, take: DisplaySample) => {
    const ready = Array.from({ length: 13 }, (_, n) => {
      const first = offset ? 0 : 1
      const early = lead === 'first only' && n === first || lead === 'second only' && n === first + 2
      return take(n, n >= 10 || early ? colour : opening)
    })
    for (const publish of ready) publish?.()
  })
  const { handle, sent } = setup(start.pts + offset / 24)
  handle({ ...pausedAt(1, 0), sampleColour: true })
  handle(fragment(0, 73))
  await nextTurn()
  const items = sent.filter(m => m.type === 'swatch')
  if (lead === 'grey') expect(items[0]?.neutral).toBe(true)
  expect(items.slice(-2).map(m => Math.round(m.time * 24) - offset)).toEqual(offset ? [11, 12] : [10, 12])
})

it.for(['refused', 'disabled', 'ordinary', 'measured'])('does not publish colour from a %s display read', async reason => {
  mock.fast = reason !== 'ordinary'
  samplePrimedFrames(reason === 'refused')
  const { handle, sent, fail } = setup()
  handle({ ...clock(1, 0.1), sampleColour: reason !== 'disabled', colour: reason === 'measured' ? 'bt601' : undefined })
  handle(fragment(0, 73))
  await nextTurn()
  expect(mock.prime).toHaveBeenCalledOnce()
  expect(sent.filter(m => m.type === 'swatch')).toHaveLength(0)
  fail('end')
})

it.for(['seek', 'hide', 'original', 'dispose'])('drops display samples after a %s while priming', async reason => {
  mock.fast = true
  const ready = Promise.withResolvers<void>()
  let sampled = false
  mock.prime.mockImplementationOnce(async (_k: number, take?: DisplaySample) => {
    const bytes = new Uint8Array(1920 * 1080 * 3 / 2).fill(170)
    const publish = take!(5, bytes)
    sampled = true
    await ready.promise
    publish?.()
  })
  const { handle, sent, fail } = setup()
  handle({ ...pausedAt(1, 0), sampleColour: true })
  handle(fragment(0, 73))
  await vi.waitFor(() => expect(mock.prime).toHaveBeenCalledOnce())
  expect(sampled).toBe(true)
  if (reason === 'dispose') fail('end')
  else handle({ ...pausedAt(reason === 'seek' ? 2 : 1, 0), sampleColour: true,
    background: reason === 'hide', mode: reason === 'original' ? 'original' : 'auto' })
  ready.resolve()
  await nextTurn()
  expect(sent.filter(m => m.type === 'swatch')).toHaveLength(0)
  expect(mock.draw).not.toHaveBeenCalled()
  fail('end')
})

it('lets the colour offer expire if the page never answers', async () => {
  mock.fast = true
  samplePrimedFrames()
  const { handle, sent } = setup()
  const tick = (time: number) => handle({ ...clock(1, time), sampleColour: true })
  tick(0.1)
  handle(fragment(0, 73))
  await vi.waitFor(() => expect(sent.some(m => m.type === 'swatch')).toBe(true))
  expect(mock.draw).not.toHaveBeenCalled()
  tick(0.55)
  await vi.waitFor(() => expect(mock.draw).toHaveBeenCalled())
  expect(mock.draw.mock.calls[0]![1]).toBe('bt709')
})

it('sends verified colour before the first hidden draw finishes', async () => {
  mock.fast = true
  const warm = Promise.withResolvers<void>()
  samplePrimedFrames(false, warm.promise)
  const { handle, sent, fail } = setup()
  handle({ ...pausedAt(1, 0), sampleColour: true })
  handle(fragment(0, 73))
  try {
    await nextTurn()
    expect(sent.filter(m => m.type === 'swatch')).toHaveLength(6)
    expect(mock.draw).not.toHaveBeenCalled()
  } finally { warm.resolve(); fail('end') }
})

it('chooses a fresh colour reference after opening a slow display reader', async () => {
  mock.fast = true
  const opened = Promise.withResolvers<void>()
  const begin = mock.begin.getMockImplementation()!
  mock.begin.mockImplementationOnce(async (...args) => { await opened.promise; return begin(...args) })
  const { handle, fail } = setup()
  const tick = (time: number) => handle({ ...clock(1, time), sampleColour: true })
  tick(0.05)
  handle(fragment(0, 73))
  await vi.waitFor(() => expect(mock.begin).toHaveBeenCalledOnce())
  tick(0.55)
  opened.resolve()
  await vi.waitFor(() => expect(mock.prime).toHaveBeenCalledOnce())
  expect(mock.prime.mock.calls[0]![0]).toBeGreaterThanOrEqual(32)
  fail('end')
})

it('ends the colour wait when the page has declined every outstanding offer', async () => {
  mock.fast = true
  samplePrimedFrames()
  const { handle, sent, fail } = setup()
  handle({ ...pausedAt(1, 0), sampleColour: true })
  handle(fragment(0, 73))
  await nextTurn()
  const swatches = sent.filter(m => m.type === 'swatch')
  expect(swatches.length).toBeGreaterThan(1)
  const tick = (received: number, waiting: boolean) =>
    handle({ ...clock(1, 0.01), sampleColour: true, measuringColour: waiting, sampledThrough: received })
  tick(swatches[0]!.time, false)
  await nextTurn()
  expect(mock.draw).not.toHaveBeenCalled()
  tick(swatches.at(-1)!.time, true)
  await nextTurn()
  expect(mock.draw).not.toHaveBeenCalled()
  tick(swatches.at(-1)!.time, false)
  await nextTurn()
  expect(mock.draw).toHaveBeenCalled()
  fail('end')
})

it('keeps sampling a resumed portable reader without publishing an obsolete colour offer', async () => {
  mock.fast = true
  let take: DisplaySample | undefined
  mock.prime.mockImplementationOnce(async (_k: number, capture?: DisplaySample) => { take = capture })
  const { handle, sent, frames, fail } = portablePan()
  handle({ ...clock(1, 0.01), sampleColour: true })
  await vi.waitFor(() => expect(frames().length).toBeGreaterThan(0))
  expect(take).toBeDefined()
  const picture = new Uint8Array(1920 * 1080 * 3 / 2).fill(170)
  const stale = take!(15, picture)
  expect(stale).toBeDefined()
  mock.resume.mockReturnValue(8)
  handle({ ...clock(2, 0.2, false), sampleColour: true })
  handle({ ...clock(2, 0.2), sampleColour: true })
  await vi.waitFor(() => expect(frames().some(p => p.epoch === 2)).toBe(true))
  expect(mock.begin).toHaveBeenCalledOnce()
  expect(mock.resume).toHaveBeenCalledOnce()
  stale!()
  take!(23, picture)?.()
  expect(sent.filter(m => m.type === 'swatch').map(m => Math.round(m.time * 24))).toEqual([23])
  fail('end')
})

it('collects later display samples when a pending prefix colour check runs out', async () => {
  mock.fast = true
  let take: DisplaySample | undefined
  mock.prime.mockImplementationOnce(async (_k: number, capture?: DisplaySample) => { take = capture })
  const { handle, sent, fail } = setup()
  handle({ ...clock(1, 0.1), sampleColour: true, measuringColour: true })
  handle(fragment(0, 73))
  await vi.waitFor(() => expect(mock.prime).toHaveBeenCalledOnce())
  expect(take).toBeDefined()
  handle({ ...clock(1, 0.2), sampleColour: true, measuringColour: false })
  await vi.waitFor(() => expect(mock.draw).toHaveBeenCalled())
  take!(19, new Uint8Array(1920 * 1080 * 3 / 2).fill(170))?.()
  expect(sent.filter(m => m.type === 'swatch').map(m => Math.round(m.time * 24))).toEqual([19])
  handle({ ...clock(1, 0.35), sampleColour: true, colour: 'bt601' })
  await nextTurn()
  expect(mock.draw.mock.calls.every(([, colour]) => colour === 'bt709')).toBe(true)
  fail('end')
})
