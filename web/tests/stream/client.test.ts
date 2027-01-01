import { afterEach, describe, expect, it, vi } from 'vite-plus/test'
import { outputsIn } from '../../src/record/index.ts'
import { onDrawing, stepAt } from '../../src/record/timeline.ts'
import { attachCadence, CADENCE_BUFFER_MS, CADENCE_MOTION_BLURS, CADENCE_PICTURE_RATES } from '../../src/stream/index.ts'
import type { CadenceEvent, CadenceMotionBlur, CadencePictureRate, Input, Output, Picture } from '../../src/stream/messages.ts'
import { append, displayInterval, intervalOf, timeAt, windowOf } from '../../src/stream/window.ts'

afterEach(() => { vi.unstubAllGlobals(); vi.restoreAllMocks() })

const matchingPixels = () => {
  const pixels = new Uint8ClampedArray(320 * 540 * 4).fill(255)
  for (let i = 0; i < pixels.length; i += 8) pixels.fill(40, i, i + 3)
  return pixels
}

const rig = (supported = true, bufferMs?: number, longShots?: boolean, pictureRate?: CadencePictureRate, motionBlur?: CadenceMotionBlur) => {
  const receive = vi.fn()
  const events: CadenceEvent[] = []
  let report: VideoFrameRequestCallback | undefined
  const present = (mediaTime: number, wall: number, expectedDisplayTime = wall) => {
    const f = report
    report = undefined
    f?.(wall, { mediaTime, expectedDisplayTime } as VideoFrameCallbackMetadata)
    return !!f
  }
  const canvas = { hidden: false, width: 300, height: 150, getContext: () => ({ transferFromImageBitmap: receive }) }
  const doc = Object.assign(new EventTarget(), { hidden: false, pictureInPictureElement: null })
  const video = Object.assign(new EventTarget(), {
    ownerDocument: doc, paused: false, seeking: false, ended: false, currentTime: 0, playbackRate: 1, readyState: 4,
    requestVideoFrameCallback: (f: VideoFrameRequestCallback) => { report = f; return 1 },
    cancelVideoFrameCallback: () => { report = undefined },
  })
  const workers: { postMessage: ReturnType<typeof vi.fn>, terminate: ReturnType<typeof vi.fn>, onmessage: (e: { data: Output }) => void, onerror: () => void }[] = []
  let next: FrameRequestCallback | undefined
  vi.stubGlobal('navigator', { gpu: supported ? {} : null })
  vi.stubGlobal('VideoDecoder', () => {})
  vi.stubGlobal('OffscreenCanvas', () => {})
  vi.stubGlobal('requestAnimationFrame', (f: FrameRequestCallback) => { next = f; return 1 })
  vi.stubGlobal('cancelAnimationFrame', () => { next = undefined })
  vi.stubGlobal('Worker', function () {
    const w = { postMessage: vi.fn(), terminate: vi.fn(), onmessage: vi.fn(), onerror: vi.fn() }
    workers.push(w)
    return w
  })
  const c = attachCadence({
    canvas: canvas as unknown as HTMLCanvasElement, video: video as unknown as HTMLVideoElement,
    workerUrl: '/cadence.js', bufferMs, longShots, pictureRate, motionBlur, onEvent: (e) => events.push(e),
  })
  const inputs = () => workers.at(-1)!.postMessage.mock.calls.map((args) => args[0] as Input)
  const epoch = () => inputs().filter((x) => x.type === 'clock').at(-1)!.epoch
  const start = () => {
    const init = new Uint8Array([1, 4]).buffer
    c.onOutput({ type: 'init', data: init })
    c.onOutput({ type: 'run', from: 0, pts: -10 })
    return init
  }
  type Options = Partial<Pick<Picture, 'epoch' | 'at' | 'until' | 'notBefore' | 'join' | 'sourceOnly' | 'holdEnd' | 'pictureRate'>> & { worker?: typeof workers[number] }
  const picture = (from: number, to: number, {
    epoch: id = epoch(), worker = workers.at(-1)!, at = from, until = to, notBefore = 0, join = { shot: 0, pts: null, cut: from }, sourceOnly, holdEnd, pictureRate: rate = pictureRate,
  }: Options = {}) => {
    const image = { close: vi.fn(), width: 1920, height: 1080 }
    worker.onmessage({ data: { type: 'picture', epoch: id, from, to, at, until, notBefore, join, sourceOnly, holdEnd, pictureRate: rate, image: image as unknown as ImageBitmap } })
    return image
  }
  const tick = (time: number, wall = performance.now()) => {
    video.currentTime = time
    const f = next
    next = undefined
    f?.(wall)
    return !!f
  }
  const enter = (time = 0) => {
    const opening = picture(time, time + 0.02)
    tick(time, 0)
    expect(receive).toHaveBeenCalledExactlyOnceWith(opening)
    receive.mockClear()
  }
  return { c, canvas, video, doc, workers, receive, events, inputs, epoch, start, tick, picture, present, enter }
}

describe('Cadence attached to a host player', () => {
  it('requests preparation during an ordinary pause only, never during a seek or a stall', () => {
    const r = rig()
    r.start()
    const event = (name: string, paused: boolean) => {
      r.video.dispatchEvent(new Event(name))
      expect(r.inputs().at(-1)).toMatchObject({ type: 'clock', playing: false, paused })
    }
    r.video.paused = true
    event('pause', true)
    r.video.seeking = true
    event('seeking', false)
    r.video.seeking = false
    event('waiting', false)
    event('canplay', true)
    r.c.destroy()
  })

  it('resizes the overlay only for a presented picture, including after changing videos', () => {
    const r = rig()
    r.start()
    const old = r.workers[0]!
    for (const [width, height] of [[640, 480], [720, 1280], [3840, 2160]] as const) {
      r.start()
      const before = [r.canvas.width, r.canvas.height]
      const stale = r.picture(0, 0.02, { worker: old })
      expect(stale.close).toHaveBeenCalledOnce()
      Object.assign(r.picture(0, 0.02), { width, height })
      expect([r.canvas.width, r.canvas.height]).toEqual(before)
      r.tick(0)
      expect([r.canvas.width, r.canvas.height]).toEqual([width, height])
      expect(r.canvas.hidden).toBe(false)
    }
    r.c.destroy()
  })

  it('analyses long shots by default and lets the host opt out from the first clock', () => {
    for (const value of [undefined, true, false]) {
      const r = rig(true, 300, value)
      r.start()
      expect(r.c.stats().longShots).toBe(value ?? true)
      expect(r.inputs().at(-1)).toMatchObject({ type: 'clock', pieces: value ?? true, revision: 0 })
      r.c.destroy()
    }
    expect(() => rig(true, 300, 'true' as never)).toThrow(/boolean/)
  })

  it('changes long-shot analysis without replacing the worker or accepting its older plan', () => {
    const r = rig(true, 300, true)
    r.start()
    const first = r.epoch()
    expect(r.inputs().at(-1)).toMatchObject({ type: 'clock', pieces: true, revision: 0 })
    const stale = r.picture(2, 2.04)
    r.c.setLongShots(false)
    expect(stale.close).toHaveBeenCalledOnce()
    expect(r.epoch()).toBeGreaterThan(first)
    expect(r.inputs().at(-1)).toMatchObject({ pieces: false, revision: 1 })
    r.workers[0]!.onmessage({ data: { type: 'plans', revision: 0, plans: [],
      decisions: [{ start: 0, end: 5, reason: 'moved', converted: true, piece: 0 }] } })
    expect(r.c.decisions()).toEqual([])
    const after = r.epoch()
    r.c.setLongShots(false)
    expect(r.epoch()).toBe(after)
    expect(() => r.c.setLongShots(1 as never)).toThrow(/boolean/)
    r.c.setLongShots(true)
    expect(r.workers).toHaveLength(1)
    expect(r.inputs().at(-1)).toMatchObject({ pieces: true, revision: 2 })
    for (const index of [0, 1, 2]) r.workers[0]!.onmessage({ data: {
      type: 'shot', start: 5 * index, end: 5 * index + 5, reason: 'moved', converted: index > 0, outputs: 300,
      held: 1, heldOutputs: [17], piece: { index, final: index === 2, shotStart: 0 },
    } })
    expect(r.c.stats()).toMatchObject({ longShots: true, shots: 1, approved: 1, pieces: 3, held: 3 })
    r.c.destroy()
  })

  it('counts each reported parent once even if its first sections were evicted', () => {
    const r = rig()
    const report = (worker: number, shotStart: number, index: number, final: boolean, converted: boolean) => {
      const start = shotStart + 5 * index
      r.workers[worker]!.onmessage({ data: {
        type: 'shot', start, end: start + 5, reason: converted ? 'moved' : 'partial shot',
        converted, outputs: converted ? 300 : 0, held: 0, heldOutputs: [], piece: { index, final, shotStart },
      } })
    }
    r.start()
    report(0, 0, 0, true, true)
    report(0, 5, 2, true, false)
    report(0, 20, 1, false, true)
    report(0, 20, 2, true, true)
    expect(r.c.stats()).toMatchObject({ shots: 3, approved: 2, pieces: 4 })
    r.start()
    report(1, 20, 2, true, true)
    expect(r.c.stats()).toMatchObject({ shots: 4, approved: 3, pieces: 5 })
    r.c.destroy()
  })

  it('makes no player requests, copies the init and transfers only its own copy of a fragment', () => {
    const r = rig()
    const init = r.start()
    const data = Uint8Array.of(4, 5, 9).buffer
    r.c.onOutput({ type: 'fragment', data })
    r.c.onOutput({ type: 'end' })
    const [a, , b] = r.inputs()
    expect(a).toEqual({ type: 'start', init, from: 0, pts: -10 })
    expect(b).toEqual({ type: 'fragment', data })
    expect(a?.type === 'start' && a.init).not.toBe(init)
    if (b?.type !== 'fragment') throw new Error('missing fragment')
    expect(b.data).not.toBe(data)
    expect(r.workers[0]!.postMessage.mock.calls[2]![1][0]).toBe(b.data)
    expect(r.inputs().map((x) => x.type)).toEqual(['start', 'clock', 'fragment', 'end'])
    expect(r.c.stats()).toMatchObject({ runs: 1, fragments: 1, bytes: 3 })
    r.c.destroy()
  })

  it('shows only a ready picture during its interval, with the source visible on each side', () => {
    const r = rig()
    r.start()
    const pic = r.picture(0.02, 0.04)
    r.tick(0.019)
    expect(r.canvas.hidden).toBe(true)
    r.tick(0.02)
    expect(r.receive).toHaveBeenCalledWith(pic)
    r.tick(0.031)
    expect(r.c.stats()).toMatchObject({ visible: true, shown: 1 })
    r.tick(0.04)
    expect(r.canvas.hidden).toBe(true)
    const late = r.picture(0.01, 0.02)
    expect(late.close).toHaveBeenCalledOnce()
    expect(r.receive).toHaveBeenCalledOnce()
    r.c.destroy()
  })

  it.for([60, 144, 240])('waits out isolated late arrivals and rejoins a buffered pan at %i Hz', (hz) => {
    const r = rig()
    r.start()
    r.enter()
    let next = 3
    for (let i = 1; i < hz; i++) {
      const time = i / hz
      while (next / 60 <= time) {
        const at = next / 60
        r.picture(at, at + 1 / 60, { join: { shot: 0, pts: at } })
        next += 2
      }
      r.tick(time, time * 1000)
      if (time > 0.02) expect(r.canvas.hidden).toBe(true)
    }
    expect(r.receive).not.toHaveBeenCalled()
    vi.stubGlobal('VideoFrame', function () { return { timestamp: 1_000_000, close: vi.fn() } })
    const ready = Array.from({ length: 7 }, (_, i) =>
      r.picture(1 + i / 60, 1 + (i + 1) / 60, { join: { shot: 0, pts: i ? null : 1 } }))
    r.tick(1.002, 1002)
    expect(r.receive).toHaveBeenCalledExactlyOnceWith(ready[0])
    r.tick(1.018, 1018)
    expect(r.receive).toHaveBeenLastCalledWith(ready[1])
    r.c.destroy()
  })

  it('waits for continuous pictures before a late entry when two early arrivals would flash on screen', () => {
    const r = rig()
    let pts = 412.412
    vi.stubGlobal('VideoFrame', function () { return { timestamp: Math.round(pts * 1e6), close: vi.fn() } })
    r.start()
    r.workers[0]!.onmessage({ data: {
      type: 'plans', revision: 0, plans: [{ start: 411.62, end: 420.337, outputs: 522, heldOutputs: [] }], decisions: [],
    } })
    const offer = (from: number, to: number, source: number | null = null) => r.picture(from, to, {
      notBefore: 411.62, join: { shot: 9869, pts: source },
    })
    r.tick(412.369)
    const early = offer(412.4204, 412.4498, pts)
    const pair = offer(412.4372, 412.454)
    r.tick(412.428)
    r.tick(412.446)
    expect(r.canvas.hidden).toBe(true)
    expect(r.receive).not.toHaveBeenCalled()
    r.tick(412.463)
    expect(early.close).toHaveBeenCalledOnce()
    expect(pair.close).toHaveBeenCalledOnce()
    pts = 412.496
    const first = offer(412.5044, 412.5338, pts)
    for (let i = 0; i < 6; i++) offer(412.5212 + i / 60, 412.538 + i / 60)
    r.tick(412.512)
    expect(r.receive).toHaveBeenCalledExactlyOnceWith(first)
    expect(r.canvas.hidden).toBe(false)
    r.c.destroy()
  })

  it('keeps the first matching drawing when its five pictures finish arriving a refresh later', () => {
    const r = rig()
    vi.stubGlobal('VideoFrame', function () { return { timestamp: 1_269_520_000, close: vi.fn() } })
    r.start()
    r.workers[0]!.onmessage({ data: {
      type: 'plans', revision: 0, plans: [{ start: 1268.81, end: 1273.232, outputs: 265, heldOutputs: [] }], decisions: [],
    } })
    const offer = (from: number, to: number, pts: number | null = null) => r.picture(from, to, {
      notBefore: 1268.81, join: { shot: 30421, pts },
    })
    r.tick(1269.521)
    const first = offer(1269.5282, 1269.5569, 1269.52)
    offer(1269.5446, 1269.561)
    r.tick(1269.53)
    expect(r.canvas.hidden).toBe(true)
    offer(1269.561, 1269.5904)
    offer(1269.5778, 1269.603)
    offer(1269.603, 1269.624)
    r.tick(1269.54625)
    expect(r.receive).toHaveBeenCalledExactlyOnceWith(first)
    r.c.destroy()
  })

  it.for(['gap', 'cut', 'hold'])('a late entry cannot borrow pictures beyond a %s', (kind) => {
    const r = rig()
    vi.stubGlobal('VideoFrame', function () { return { timestamp: 1_000_000, close: vi.fn() } })
    r.start()
    r.workers[0]!.onmessage({ data: {
      type: 'plans', revision: 0, plans: [{ start: 0.5, end: 2, outputs: 90, heldOutputs: [] }], decisions: [],
    } })
    r.tick(0.98)
    r.picture(1, 1.025, { notBefore: 0.5, join: { shot: 12, pts: 1 } })
    r.picture(kind === 'gap' ? 1.027 : 1.025, 1.1, {
      notBefore: kind === 'hold' ? 1.025 : 0.5, join: { shot: kind === 'cut' ? 24 : 12, pts: null },
    })
    r.tick(1.01)
    expect(r.canvas.hidden).toBe(true)
    expect(r.receive).not.toHaveBeenCalled()
    r.c.destroy()
  })

  it.for([
    { requested: 30, actual: 120, count: 10, late: 0.006, enough: false },
    { requested: 120, actual: 60, count: 5, late: 0.006, enough: true },
    { requested: 120, actual: 48, count: 4, late: 0.009, enough: true },
    { requested: 60, actual: 36, count: 3, late: 0.011, enough: true },
  ] as const)('uses the queued picture rate of $actual for a late match after requesting $requested', ({ requested, actual, count, late, enough }) => {
    const r = rig(true, undefined, undefined, requested)
    vi.stubGlobal('VideoFrame', function () { return { timestamp: 1_000_000, close: vi.fn() } })
    r.start()
    r.workers[0]!.onmessage({ data: {
      type: 'plans', revision: 0, plans: [{ start: 0.5, end: 2.5, outputs: 2 * actual, heldOutputs: [] }], decisions: [],
    } })
    r.tick(0.98, 980)
    const offer = (i: number) => r.picture(1 + i / actual, 1 + (i + 1) / actual, {
      pictureRate: actual, notBefore: 0.5, join: { shot: 12, pts: i ? null : 1 },
    })
    const first = offer(0)
    for (let i = 1; i < count; i++) offer(i)
    r.tick(1 + late, 1000 + late * 1000)
    expect(r.canvas.hidden).toBe(!enough)
    if (!enough) {
      expect(r.receive).not.toHaveBeenCalled()
      offer(count)
      r.tick(1 + late + 0.001, 1001 + late * 1000)
    }
    expect(r.receive).toHaveBeenCalledExactlyOnceWith(first)
    r.c.destroy()
  })

  it('permits a late whole drawing with continuous coverage through the final picture', () => {
    const r = rig()
    vi.stubGlobal('VideoFrame', function () { return { timestamp: 1_000_000, close: vi.fn() } })
    r.start()
    r.workers[0]!.onmessage({ data: {
      type: 'plans', revision: 0, plans: [{ start: 0.5, end: 1.042, outputs: 32, heldOutputs: [] }], decisions: [],
    } })
    r.tick(0.98)
    const first = r.picture(1, 1.025, { notBefore: 0.5, join: { shot: 12, pts: 1 } })
    r.picture(1.016, 1.042, { notBefore: 0.5, join: { shot: 12, pts: null } })
    r.tick(1.01)
    expect(r.receive).toHaveBeenCalledExactlyOnceWith(first)
    r.c.destroy()
  })

  it('does not flash short islands between holds even with a full queue', () => {
    const r = rig()
    r.start()
    r.enter()
    const offer = (i: number, first: number) => r.picture(i / 60, (i + 1) / 60,
      { notBefore: first / 60, join: { shot: 0, pts: null } })
    offer(3, 3)
    offer(5, 5)
    offer(6, 5)
    offer(7, 5)
    const after = Array.from({ length: 12 }, (_, i) => offer(9 + i, 9))
    for (let i = 2; i < 9; i++) {
      r.tick((i + 0.1) / 60, i * 1000 / 60)
      expect(r.canvas.hidden).toBe(true)
    }
    r.tick(0.151, 151)
    expect(r.receive).toHaveBeenCalledExactlyOnceWith(after[0])
    expect(r.c.stats()).toMatchObject({ shown: 2, expired: 4, queued: 11 })
    r.c.destroy()
  })

  it.for([[60, 1], [120, 2], [240, 4]] as const)('shows every picture of a pan at %i Hz for %i refreshes, whatever the phase', ([hz, each]) => {
    const s = windowOf({
      id: 1, timescale: 90_000, lengthSize: 4, defaults: { duration: 0, size: 0, flags: 0 }, config: { codec: 'avc1.640028' },
    }, 0)
    append(s, Array.from({ length: 36 }, (_, n) => ({ key: !n, time: n / 24, data: Uint8Array.of(n) })), true)
    const { first, outputs } = outputsIn(4, 29, s.next, [2, 5])
    const slots = Array.from({ length: outputs }, (_, i) => displayInterval(s, first + i, first, outputs, new Set())!)
    for (let phase = 1 / 16; phase < 1; phase += 1 / 8) {
      const r = rig()
      r.start()
      const images: unknown[] = [], refreshes = slots.map(() => 0)
      for (let tick = 0; ; tick++) {
        const time = slots[0]!.from + (tick + phase) / hz
        if (time >= slots.at(-1)!.to) break
        while (slots[images.length] && slots[images.length]!.from <= time + 0.2) {
          const p = slots[images.length]!
          images.push(r.picture(p.from, p.to, { ...p, join: { shot: 4, pts: null, ...(!images.length && { cut: p.from }) } }))
        }
        r.tick(time, time * 1000)
        expect(r.canvas.hidden).toBe(false)
        refreshes[images.indexOf(r.receive.mock.lastCall![0])]!++
      }
      // The first picture starts with its drawing, and the last one ends with it.
      expect(refreshes.slice(1, -1)).toEqual(Array(outputs - 2).fill(each))
      r.c.destroy()
    }
  })

  it.for(['steady', 'lagging video', '2x'])('spaces the pictures evenly at 144 Hz, across drawings too (%s)', (caseName) => {
    const s = windowOf({
      id: 1, timescale: 90_000, lengthSize: 4, defaults: { duration: 0, size: 0, flags: 0 }, config: { codec: 'avc1.640028' },
    }, 0)
    append(s, Array.from({ length: 36 }, (_, n) => ({ key: !n, time: n / 24, data: Uint8Array.of(n) })), true)
    const { first, outputs } = outputsIn(24, 29, s.next, [2, 5])
    const r = rig()
    const rate = caseName === '2x' ? 2 : 1
    r.video.playbackRate = rate
    r.start()
    const tick = (i: number) => {
      const time = 1.004 + i / 144
      r.tick(time, time * 1000 / rate)
    }
    for (let i = -6; i < 0; i += rate) tick(i)
    const pictures = Array.from({ length: outputs }, (_, i) => {
      const k = first + i
      const p = displayInterval(s, k, first, outputs, new Set())!
      return r.picture(p.from, p.to, {
        ...p, join: { shot: 24, pts: k % 5 ? null : timeAt(s, p.frame)!, ...(i === 0 && { cut: 1 }) },
      })
    })
    const shown: number[] = []
    for (let i = 0; i < 24; i += rate) {
      if (i % 6 === 0 && (i || caseName === 'lagging video')) {
        const reported = 1 + i / 144 - (caseName === 'lagging video' ? 2 / 24 : 0)
        r.present(reported, (1004 + i * 1000 / 144) / rate)
      }
      tick(i)
      expect(r.canvas.hidden).toBe(false)
      if (r.receive.mock.calls.length > shown.length) shown.push(i)
    }
    expect(r.receive.mock.calls.map(([image]) => image)).toEqual(pictures.slice(0, shown.length))
    // A picture is due every 2.4 refreshes.
    expect(shown).toEqual(rate === 1 ? [0, 2, 4, 7, 9, 11, 14, 16, 19, 21, 23] : [0, 2, 4, 8, 10, 12, 14, 16, 20, 22])
    r.c.destroy()
  })

  const screens = [[30, 60], [30, 120], [30, 144], [30, 240], [36, 60], [36, 120], [36, 144], [36, 240], [40, 120], [40, 144], [40, 240],
    [48, 60], [48, 120], [48, 144], [48, 240], [60, 60], [60, 120], [60, 144], [60, 240], [120, 120], [120, 144], [120, 240]] as const
  const reads = {
    'read in time': (t: number) => t,
    'read up to 4 ms late': (t: number, i: number, speed: number) => t + [0, 4, 1, 3, 2][i % 5]! * speed / 1000,
    'in steps of 10 ms': (t: number) => Math.floor(t * 100) / 100,
  }
  it.for(screens.flatMap(([rate, hz]) => (Object.keys(reads) as (keyof typeof reads)[]).filter((_, i) => !i || (rate < 60 && hz % rate === 0))
    .flatMap((read, i) => (i ? [1, 0.5] : [1]).flatMap((speed) => [0.1, 0.35, 0.6, 0.85].map((phase) => ({ rate, hz, read, speed, phase }))))))(
    'keeps every one of $rate pictures a second for as many refreshes at $hz Hz and $speed x with a clock $read, the first $phase of a refresh into the drawing', ({ rate, hz, read, speed, phase }) => {
    const s = windowOf({
      id: 1, timescale: 90_000, lengthSize: 4, defaults: { duration: 0, size: 0, flags: 0 }, config: { codec: 'avc1.640028' },
    }, 0), step = stepAt(rate)
    append(s, Array.from({ length: 48 }, (_, n) => ({ key: !n, time: n / 24, data: Uint8Array.of(n) })), true)
    const { first, outputs } = outputsIn(24, 40, s.next, step)
    const r = rig(true, undefined, undefined, rate)
    r.video.playbackRate = speed
    r.start()
    const at = (i: number) => 1 + (i + phase) * speed / hz, wall = (i: number) => at(i) * 1000 / speed
    for (let i = -hz / 2; i < 0; i++) r.tick(at(i), wall(i))
    const pictures: unknown[] = [], shown: number[] = []
    for (let i = 0; at(i) < 1.6; i++) {
      for (let k = first + pictures.length; k < first + outputs; k++) {
        const p = displayInterval(s, k, first, outputs, new Set(), undefined, { step })!
        if (p.from > at(i) + 0.3) break
        pictures.push(r.picture(p.from, p.to, { ...p, join: { shot: 24, pts: onDrawing(k, step) ? timeAt(s, p.frame)! : null, ...(k === first && { cut: 1 }) } }))
      }
      const drawing = Math.floor(at(i) * 24)
      if (i && Math.floor(at(i - 1) * 24) < drawing) r.present(drawing / 24, wall(i))
      r.tick(reads[read](at(i), i, speed), wall(i))
      expect(r.canvas.hidden).toBe(false)
      if (r.receive.mock.calls.length > shown.length) shown.push(i)
    }
    expect(r.receive.mock.calls.map(([image]) => image)).toEqual(pictures.slice(0, shown.length))
    // The first one begins with its drawing, up to half a picture before its even place. An uneven clock can take two more, at 36 four.
    const settled = shown.slice(read === 'read in time' ? 1 : rate === 36 ? 5 : 3), stay = settled.slice(1).map((i, n) => i - settled[n]!)
    expect(stay.length).toBeGreaterThan(0.5 * rate - 4)
    expect(new Set(stay)).toEqual(new Set([Math.floor(hz / rate / speed), Math.ceil(hz / rate / speed)]))
    r.c.destroy()
  })

  const clocks = ([[30, 60], [30, 144], [36, 60], [36, 144], [40, 120], [40, 144], [48, 60], [48, 144], [48, 240], [60, 60], [60, 120], [60, 144], [60, 240], [120, 120], [120, 144], [120, 240]] as const)
    .flatMap(([rate, hz]) => [[0, 0], [0, 0.3], [0, 0.6], [16, 0], [40, 0]].map(([step, phase]) => ({ hz, step: step!, phase: phase!, rate })))
  it.for(clocks)('keeps one surface through a pan with held drawings at $hz Hz and a $step ms clock from $phase, $rate pictures a second', ({ hz, step, phase, rate }) => {
    const s = windowOf({
      id: 1, timescale: 90_000, lengthSize: 4, defaults: { duration: 0, size: 0, flags: 0 }, config: { codec: 'avc1.640028' },
    }, 0)
    append(s, Array.from({ length: 48 }, (_, n) => ({
      key: n === 0, time: Math.round(n * 1001 / 24) / 1000, data: Uint8Array.of(n),
    })), true)
    const { first, outputs } = outputsIn(0, 39, s.next, stepAt(rate))
    const held = new Set([4, 6, 8, 9, 11, 14, 17, 19, 20, 21, 29, 32, 34, 44, 46, 54, 58]
      .flatMap((k) => rate === 120 ? [2 * k, 2 * k + 1] : [k]).filter((k) => k < outputs - 1))
    const slots = Array.from({ length: outputs }, (_, i) => displayInterval(s, first + i, first, outputs, held, held, { step: stepAt(rate) })!)
    const r = rig(true, undefined, undefined, rate)
    r.start()
    const source = new Set<unknown>(), times: number[] = []
    let next = 0, originals = 0
    for (let tick = 0; (tick + phase) / hz < timeAt(s, 40)!; tick++) {
      const wall = (tick + phase) * 1000 / hz
      const time = (step ? Math.floor(wall / step) * step : wall) / 1000
      while (slots[next] && slots[next]!.from <= time + 0.2) {
        const slot = slots[next++]!
        const image = r.picture(slot.from, slot.to, {
          ...slot, join: { shot: 0, pts: null, ...(next === 1 && { cut: 0 }) },
        })
        if (slot.sourceOnly) source.add(image)
      }
      r.tick(time, wall)
      times.push(time)
      expect(r.canvas.hidden).toBe(false)
      if (slots.some((p) => p.sourceOnly && p.from <= time && time < p.to)) {
        expect(source.has(r.receive.mock.lastCall?.[0])).toBe(true)
        originals++
      }
    }
    expect(originals).toBeGreaterThan(10)
    // Also none right before a held one, where it cannot wait for another refresh. But at 48 pictures a second the first one of
    // a drawing has only 10 ms beside a held one, and between two refreshes of 60 Hz nobody can see it.
    const unseen = slots.filter((p) => !times.some((t) => p.at <= t && t < p.until)).length
    if (rate < 60 && !step) expect(r.c.stats().expired).toBe(rate === 48 && hz === 60 ? unseen : 0)
    r.tick(timeAt(s, 40)! + 0.01)
    expect(r.canvas.hidden).toBe(true)
    r.c.destroy()
  })

  it('waits for the real clock after a missing source copy, even with a later checked picture ready', () => {
    const r = rig()
    r.start()
    r.enter()
    const prev = r.picture(0.02, 0.05, { join: { shot: 0, pts: null } })
    const next = r.picture(0.066, 0.09, { join: { shot: 0, pts: null }, holdEnd: 0.066 })
    r.tick(0.04, 40)
    expect(r.receive).toHaveBeenLastCalledWith(prev)
    r.tick(0.04, 70)
    expect(r.receive).not.toHaveBeenCalledWith(next)
    expect(r.canvas.hidden).toBe(true)
    r.c.destroy()
  })

  it.for([{ hz: 60, step: 40 }, { hz: 144, step: 40 }, { hz: 165, step: 16 }])(
    'keeps the correct drawing at $hz Hz when presented frames lead a $step ms clock', ({ hz, step }) => {
      const s = windowOf({
        id: 1, timescale: 90_000, lengthSize: 4, defaults: { duration: 0, size: 0, flags: 0 }, config: { codec: 'avc1.640028' },
      }, 0)
      append(s, Array.from({ length: 72 }, (_, n) => ({ key: n === 0, time: n / 24, data: Uint8Array.of(n) })), true)
      const { first, outputs } = outputsIn(16, 50, s.next, [2, 5])
      const held = new Set([4, 8, 9, 12, 15, 17, 19, 20, 22, 24, 33, 38, 43, 48, 64, 68, 72])
      const slots = Array.from({ length: outputs }, (_, i) => displayInterval(s, first + i, first, outputs, held, held)!)
      const r = rig()
      let stamp = 0, sent = 0, reports = 0
      const closed = vi.fn()
      vi.stubGlobal('VideoFrame', function () { return { timestamp: Math.round(stamp * 1e6), close: closed } })
      const pictures = new Map<unknown, typeof slots[number]>()
      r.start()
      for (let tick = 0; tick / hz < 2.12; tick++) {
        const wall = tick * 1000 / hz
        const raw = Math.floor(wall / step) * step / 1000
        while (slots[sent] && slots[sent]!.from <= raw + 0.22) {
          const slot = slots[sent++]!
          const image = r.picture(slot.from, slot.to, {
            ...slot, join: {
              shot: 16, pts: !slot.sourceOnly && (first + sent - 1) % 5 === 0 ? timeAt(s, slot.frame)! : null,
              ...(slot.frame === 16 && { cut: 16 / 24 }),
            },
          })
          pictures.set(image, slot)
        }
        const pts = Math.floor(24 * tick / hz) / 24
        if (stamp !== pts) {
          stamp = pts
          if (r.present(pts, wall)) reports++
        }
        r.tick(raw, wall)
        if (raw < 0.8) continue
        expect(r.canvas.hidden, `video ${raw}, surface ${stamp}, wall ${wall}`).toBe(false)
        const shown = pictures.get(r.receive.mock.lastCall![0])!
        const reached = Math.max(raw, stamp)
        expect(shown.holdEnd ?? 0).toBeLessThanOrEqual(reached)
        if (shown.sourceOnly) expect(shown.frame).toBeGreaterThanOrEqual(Math.round(stamp * 24))
        if (slots.some((p) => p.sourceOnly && p.from <= reached && reached < p.to)) expect(shown.sourceOnly).toBe(true)
      }
      expect(closed.mock.calls.length).toBeGreaterThan(0)
      expect(closed.mock.calls.length).toBeLessThanOrEqual(reports)
      r.c.destroy()
    })

  it.for(['same drawing', 'earlier surface', 'later surface', 'old report', 'missing copy', 'cut', 'missing successor'])(
    'requires both timestamps and an uninterrupted queue to clear a copy (%s)', (kind) => {
      const r = rig()
      const stamp = kind === 'earlier surface' ? 23 / 24 : kind === 'later surface' ? 25 / 24 : 1
      const close = vi.fn()
      vi.stubGlobal('VideoFrame', function () { return { timestamp: Math.round(stamp * 1e6), close } })
      r.start()
      r.enter(0.94)
      const join = { shot: 0, pts: null }
      if (kind !== 'missing copy') r.picture(0.96, 1, { join, sourceOnly: true })
      r.tick(0.958, 958)
      const next = r.picture(kind === 'missing successor' ? 1.004 : 1, 1.03, {
        join: kind === 'cut' ? { shot: 24, pts: null, cut: 1 } : join,
        holdEnd: 1, notBefore: kind === 'cut' ? 1 : 0,
      })
      r.tick(0.998, 998)
      r.present(1, kind === 'old report' ? 953 : 1014)
      r.tick(0.998, 1014.667)
      expect(r.canvas.hidden).toBe(kind !== 'same drawing')
      if (kind === 'same drawing') {
        expect(r.receive).toHaveBeenLastCalledWith(next)
        expect(close).toHaveBeenCalledOnce()
      } else expect(r.receive).not.toHaveBeenCalledWith(next)
      r.c.destroy()
    })

  it.for(['visible', 'queued', 'next copy', 'old surface', 'exact boundary'])(
    'checks a copy when the clock and compositor agree on a rounded picture time (%s)', (kind) => {
      const r = rig()
      const close = vi.fn()
      vi.stubGlobal('VideoFrame', function () { return { timestamp: kind === 'old surface' ? 258_000 : 300_000, close } })
      r.start()
      r.enter(0.26)
      const join = { shot: 0, pts: null }
      const end = kind === 'exact boundary' ? 0.3 : 0.1 + 0.2
      const last = r.picture(0.28, end, { join, sourceOnly: true })
      const next = r.picture(end, 0.32, { join, holdEnd: end, sourceOnly: kind === 'next copy' })
      if (kind !== 'queued') {
        r.tick(0.293, 293)
        expect(r.receive).toHaveBeenLastCalledWith(last)
      }
      expect(r.present(0.3, 300)).toBe(true)
      r.tick(0.3, 300)
      expect(r.canvas.hidden).toBe(kind === 'old surface')
      if (kind === 'old surface') expect(r.receive).not.toHaveBeenCalledWith(next)
      else expect(r.receive).toHaveBeenLastCalledWith(next)
      expect(close).toHaveBeenCalledTimes(kind === 'exact boundary' ? 0 : 1)
      r.c.destroy()
    })

  it.for(['near', 'outside', 'stale', 'gap', 'cut'])(
    'keeps the presentation checks when the media clock equals the report (%s)', (kind) => {
      const r = rig()
      const close = vi.fn()
      vi.stubGlobal('VideoFrame', function () { return { timestamp: 300_000, close } })
      r.start()
      r.enter(0.26)
      const join = { shot: 0, pts: null }
      const end = kind === 'outside' ? 0.3012 : 0.301
      const copy = r.picture(0.28, end, { join, sourceOnly: true })
      r.tick(0.293, 293)
      expect(r.receive).toHaveBeenLastCalledWith(copy)
      const next = r.picture(kind === 'gap' ? 0.303 : end, 0.32, {
        join: kind === 'cut' ? { shot: 7, pts: null, cut: end } : join,
        notBefore: kind === 'cut' ? end : 0, holdEnd: end,
      })
      expect(r.present(0.3, kind === 'stale' ? 255 : 300)).toBe(true)
      r.tick(0.3, 300)
      if (kind === 'near') expect(r.receive).toHaveBeenLastCalledWith(next)
      else expect(r.receive).not.toHaveBeenCalledWith(next)
      expect(close).toHaveBeenCalledTimes(kind === 'near' ? 1 : 0)
      r.c.destroy()
    })

  it('keeps the last checked pose through a rounded presentation with no copy or successor', () => {
    const r = rig()
    r.start()
    r.enter(0.26)
    const pose = r.picture(0.28, 0.1 + 0.2, { join: { shot: 0, pts: null } })
    r.tick(0.293, 293)
    expect(r.receive).toHaveBeenLastCalledWith(pose)
    expect(r.present(0.3, 300)).toBe(true)
    r.tick(0.3, 300)
    expect(r.canvas.hidden).toBe(false)
    r.tick(0.301, 301)
    expect(r.canvas.hidden).toBe(true)
    r.c.destroy()
  })

  it.for(['visible', 'queued', 'expired'])('waits for a delayed report at a rounded copy boundary (%s)', (kind) => {
    let now = 300
    vi.stubGlobal('performance', { now: () => now })
    const close = vi.fn()
    vi.stubGlobal('VideoFrame', function () { return { timestamp: 300_000, close } })
    const r = rig()
    r.start()
    r.enter(0.27)
    const join = { shot: 0, pts: null }
    const end = 0.1 + 0.2
    const last = r.picture(0.29, end, { join, sourceOnly: true })
    const next = r.picture(end, 0.32, { join, holdEnd: end })
    r.tick(kind === 'queued' ? 0.288 : 0.293, 255)
    if (kind === 'queued') expect(r.receive).not.toHaveBeenCalledWith(last)
    expect(r.present(0.3, 273, 310)).toBe(true)
    r.tick(0.3, 273)
    expect(r.receive).toHaveBeenLastCalledWith(last)
    expect(r.canvas.hidden).toBe(false)
    expect(close).not.toHaveBeenCalled()
    now = kind === 'expired' ? 333 : 310
    r.tick(0.3, 310)
    expect(r.canvas.hidden).toBe(kind === 'expired')
    if (kind !== 'expired') expect(r.receive).toHaveBeenLastCalledWith(next)
    else expect(r.receive).not.toHaveBeenCalledWith(next)
    expect(close).toHaveBeenCalledTimes(kind === 'expired' ? 0 : 1)
    r.c.destroy()
  })

  it.for(['next shot', 'last copy', 'same shot'])('respects the exact drawing at a coarse-clock boundary (%s)', (where) => {
    const r = rig()
    vi.stubGlobal('VideoFrame', function () { return { timestamp: 1_000_000, close: vi.fn() } })
    r.start()
    r.picture(0.95, 0.97, { join: { shot: 16, pts: null, cut: 0.95 } })
    r.tick(0.958, 958)
    const last = r.picture(0.97, 1, { sourceOnly: where === 'last copy', join: { shot: 16, pts: null } })
    const shot = where === 'same shot' ? 16 : 24
    const notBefore = shot === 16 ? 0 : 1
    const next = r.picture(1, 1.0125, { sourceOnly: true, notBefore, join: { shot, pts: null } })
    r.picture(1.0125, 1.03, { holdEnd: 1.0125, notBefore, join: { shot, pts: null } })
    r.tick(0.998, 998)
    expect(r.receive).toHaveBeenLastCalledWith(last)
    r.present(1, 1014)
    for (const wall of [1014.667, 1031.33]) {
      r.tick(0.998, wall)
      expect(r.canvas.hidden).toBe(where !== 'same shot')
      if (where === 'same shot') expect(r.receive).toHaveBeenLastCalledWith(next)
      else expect(r.receive).not.toHaveBeenCalledWith(next)
    }
    r.c.destroy()
  })

  it('does not join on an old video surface after the compositor has advanced to a held drawing', () => {
    const r = rig()
    vi.stubGlobal('VideoFrame', function () { return { timestamp: 1_001_000, close: vi.fn() } })
    r.start()
    r.tick(0.99, 990)
    const old = r.picture(1.014, 1.031, { join: { shot: 16, pts: 1.001 }, holdEnd: 1.014 })
    r.picture(1.031, 1.043, { join: { shot: 16, pts: null }, holdEnd: 1.014 })
    r.picture(1.043, 1.064, { join: { shot: 16, pts: null }, sourceOnly: true })
    expect(r.present(1.043, 1043)).toBe(true)
    r.tick(1.03, 1043)
    expect(r.canvas.hidden).toBe(true)
    expect(r.receive).not.toHaveBeenCalledWith(old)
    r.c.destroy()
  })

  it.for([25.7, 26.9, 45, 47.8])('keeps a held drawing when a delayed callback announces the next refresh %s ms after its timestamp', (ahead) => {
    let now = 972 + ahead - 11
    vi.stubGlobal('performance', { now: () => now })
    const r = rig()
    const close = vi.fn()
    vi.stubGlobal('VideoFrame', function () { return { timestamp: 1_000_000, close } })
    r.start()
    r.enter(0.94)
    const join = { shot: 0, pts: null }
    const copy = r.picture(0.96, 1, { join, sourceOnly: true })
    const next = r.picture(1, 1.02, { join, holdEnd: 1 })
    r.tick(0.974, 958)
    expect(r.receive).toHaveBeenLastCalledWith(copy)
    expect(r.present(1, 972, 972 + ahead)).toBe(true)
    r.tick(0.9745, 972)
    expect(r.canvas.hidden).toBe(false)
    expect(r.receive).toHaveBeenLastCalledWith(copy)
    expect(close).not.toHaveBeenCalled()
    now = 972 + ahead
    r.tick(ahead > 42 ? 1.002 : 0.997, now)
    expect(close).toHaveBeenCalledTimes(ahead > 42 ? 0 : 1)
    expect(r.canvas.hidden).toBe(false)
    expect(r.receive).toHaveBeenLastCalledWith(next)
    r.c.destroy()
  })

  it.for([0.991, 0.997])('does not predict entry into a future copy on a repeated clock at %s', (raw) => {
    let now = 1011
    let stamp = 23 / 24
    vi.stubGlobal('performance', { now: () => now })
    const r = rig()
    const close = vi.fn()
    vi.stubGlobal('VideoFrame', function () { return { timestamp: Math.round(stamp * 1e6), close } })
    r.start()
    r.enter(0.94)
    const join = { shot: 0, pts: null }
    const last = r.picture(0.96, 1, { join })
    const copy = r.picture(1, 1.0125, { join, sourceOnly: true })
    r.picture(1.0125, 1.03, { join, holdEnd: 1.0125 })
    r.tick(raw - 0.016, 962)
    r.tick(raw, 978)
    r.present(1, 995, 1022)
    r.tick(raw, 995)
    expect(r.canvas.hidden).toBe(false)
    expect(r.receive).toHaveBeenLastCalledWith(last)
    expect(close).not.toHaveBeenCalled()
    stamp = 1
    now = 1022
    r.tick(raw, now)
    expect(r.receive).toHaveBeenLastCalledWith(copy)
    expect(close).toHaveBeenCalledOnce()
    r.c.destroy()
  })

  it('confirms a delayed report at the first refresh after its scheduled display', () => {
    let now = 1050.3
    vi.stubGlobal('performance', { now: () => now })
    const r = rig()
    const close = vi.fn()
    vi.stubGlobal('VideoFrame', function () { return { timestamp: 1_009_000, close } })
    r.start()
    r.enter(0.96)
    const join = { shot: 0, pts: null }
    const checked = r.picture(0.98, 0.9964, { join })
    r.picture(0.9964, 1.009, { join, sourceOnly: true })
    const next = r.picture(1.009, 1.03, { join, holdEnd: 1.009, sourceOnly: true })
    r.tick(0.98596, 1010)
    r.present(1.009, 1012.2, 1053.6)
    r.tick(0.98613, 1037)
    r.tick(0.98633, 1046)
    expect(r.receive).toHaveBeenLastCalledWith(checked)
    expect(close).not.toHaveBeenCalled()
    now = 1060.4
    r.tick(0.998, 1059.9)
    expect(r.receive).toHaveBeenLastCalledWith(next)
    expect(r.canvas.hidden).toBe(false)
    expect(close).toHaveBeenCalledOnce()
    r.c.destroy()
  })

  it('forgets a pending handoff when playback has already passed the copy', () => {
    let now = 1010
    vi.stubGlobal('performance', { now: () => now })
    const r = rig()
    const read = vi.fn()
    vi.stubGlobal('VideoFrame', function () { read(); return { timestamp: 1_009_000, close() {} } })
    r.start()
    r.enter(0.93)
    const join = { shot: 0, pts: null }
    r.picture(0.95, 0.962, { join, sourceOnly: true })
    r.picture(0.962, 0.976, { join, holdEnd: 0.962 })
    const checked = r.picture(0.976, 1, { join, holdEnd: 0.962 })
    const next = r.picture(1, 1.02, { join, holdEnd: 0.962 })
    r.present(1, 976.4, 1019.7)
    r.tick(0.98, 976.4)
    expect(r.receive).toHaveBeenLastCalledWith(checked)
    now = 1025.5
    r.tick(0.995, 1025.2)
    expect(r.canvas.hidden).toBe(false)
    expect(r.receive).toHaveBeenLastCalledWith(checked)
    expect(read).not.toHaveBeenCalled()
    r.tick(1.005, 1035)
    expect(r.receive).toHaveBeenLastCalledWith(next)
    r.c.destroy()
  })

  it.for(['gap', 'cut', 'expired', 'fast', 'conflict', 'too early'])('rejects an invalid delayed handoff (%s)', (kind) => {
    let now = 1005
    vi.stubGlobal('performance', { now: () => now })
    const r = rig()
    if (kind === 'fast') r.video.playbackRate = 2
    const close = vi.fn()
    vi.stubGlobal('VideoFrame', function () { return { timestamp: kind === 'conflict' ? 958_000 : 1_000_000, close } })
    const late = kind === 'expired' ? 35 : 15
    const wall = now - late, due = now + (kind === 'too early' ? 23 : 12)
    r.start()
    r.enter(0.94)
    const join = { shot: 0, pts: null }
    const copy = r.picture(0.96, 1, { join, sourceOnly: true })
    const next = r.picture(kind === 'gap' ? 1.005 : 1, 1.02, {
      join: kind === 'cut' ? { shot: 24, pts: null, cut: 1 } : join,
      notBefore: kind === 'cut' ? 1 : 0, holdEnd: 1,
    })
    r.tick(0.973, wall - 15)
    r.present(1, wall, due)
    r.tick(0.974, wall)
    expect(r.receive).toHaveBeenLastCalledWith(copy)
    if (kind === 'cut' || kind === 'gap' || kind === 'too early') {
      expect(r.canvas.hidden).toBe(true)
    } else {
      expect(r.canvas.hidden).toBe(false)
      now = due + (kind === 'expired' ? 23 : kind === 'fast' ? 12 : 0)
      r.tick(0.99, now)
      expect(r.canvas.hidden).toBe(true)
      expect(close).toHaveBeenCalledTimes(kind === 'conflict' ? 1 : 0)
    }
    expect(r.receive).not.toHaveBeenCalledWith(next)
    r.c.destroy()
  })

  it.for(['timed', 'untimed'])('a delayed callback cannot extend the deadline for joining on a %s video surface', (kind) => {
    let now = 115
    vi.stubGlobal('performance', { now: () => now })
    const r = rig()
    const pixels = matchingPixels()
    const read = vi.fn(() => ({ data: pixels }))
    vi.stubGlobal('OffscreenCanvas', function () { return { getContext: () => ({ drawImage: vi.fn(), getImageData: read }) } })
    vi.stubGlobal('VideoFrame', function () { return { timestamp: kind === 'timed' ? 1_000_000 : 17, close: vi.fn() } })
    r.start()
    r.picture(1.008, 1.037, { join: { shot: 24, pts: 1 } })
    r.present(kind === 'timed' ? 1.042 : 1, 100, 126)
    if (kind === 'untimed') now = 138
    r.tick(1.006, now)
    expect(read).not.toHaveBeenCalled()
    expect(r.canvas.hidden).toBe(true)
    expect(r.receive).not.toHaveBeenCalled()
    r.c.destroy()
  })

  it('waits for the expected presentation time before leaving a held drawing', () => {
    const r = rig()
    vi.stubGlobal('VideoFrame', function () { return { timestamp: 1_000_000, close: vi.fn() } })
    r.start()
    r.enter(0.94)
    const join = { shot: 0, pts: null }
    const copy = r.picture(0.96, 1, { join, sourceOnly: true })
    const next = r.picture(1, 1.02, { join, holdEnd: 1 })
    r.tick(0.99, 990)
    r.present(1, 995, 1007)
    for (const wall of [995, 1002]) {
      r.tick(0.99, wall)
      expect(r.canvas.hidden).toBe(false)
      expect(r.receive).toHaveBeenLastCalledWith(copy)
    }
    r.tick(0.99, 1007)
    expect(r.receive).toHaveBeenLastCalledWith(next)
    r.c.destroy()
  })

  it.for([0.983, 0.967])('checks a due drawing even after a tiny clock step to %s', (time) => {
    const r = rig()
    vi.stubGlobal('VideoFrame', function () { return { timestamp: 1_000_000, close: vi.fn() } })
    r.start()
    r.enter(0.94)
    const join = { shot: 0, pts: null }
    const copy = r.picture(0.96, 1, { join, sourceOnly: true })
    const next = r.picture(1, 1.02, { join, holdEnd: 1 })
    r.tick(time - 0.001, 984)
    expect(r.receive).toHaveBeenLastCalledWith(copy)
    r.present(1, 995, 1000)
    r.tick(time, 996)
    expect(r.receive).toHaveBeenLastCalledWith(copy)
    r.tick(time, 1000)
    if (time === 0.983) {
      expect(r.receive).toHaveBeenLastCalledWith(next)
      expect(r.canvas.hidden).toBe(false)
    } else {
      expect(r.receive).not.toHaveBeenCalledWith(next)
      expect(r.canvas.hidden).toBe(true)
    }
    r.c.destroy()
  })

  it.for([true, false])('retires a copy at a gap without advancing into the gap (already visible %s)', (visible) => {
    const r = rig()
    vi.stubGlobal('VideoFrame', function () { return { timestamp: 1_000_000, close: vi.fn() } })
    r.start()
    r.enter(0.94)
    const join = { shot: 0, pts: null }
    const copy = r.picture(0.96, 1, { join, sourceOnly: true })
    const later = r.picture(1.01, 1.03, { join, holdEnd: 1 })
    if (visible) r.tick(0.98, 980)
    r.present(1, 1000)
    r.tick(0.99, 1000)
    expect(r.canvas.hidden).toBe(true)
    if (visible) expect(r.receive).toHaveBeenCalledExactlyOnceWith(copy)
    else expect(copy.close).toHaveBeenCalledOnce()
    expect(r.receive).not.toHaveBeenCalledWith(later)
    r.c.destroy()
  })

  it('shows the video if the next drawing has arrived on screen before the worker delivers the hold', () => {
    const r = rig()
    r.start()
    r.enter(0.94)
    const checked = r.picture(0.96, 0.98, { join: { shot: 0, pts: null } })
    r.tick(0.96, 975)
    expect(r.receive).toHaveBeenLastCalledWith(checked)
    r.present(1, 1000)
    r.tick(0.979, 1000)
    expect(r.canvas.hidden).toBe(true)
    const late = r.picture(0.98, 1, { sourceOnly: true, join: { shot: 0, pts: null } })
    r.tick(0.99, 1008)
    expect(late.close).toHaveBeenCalledOnce()
    expect(r.canvas.hidden).toBe(true)
    r.c.destroy()
  })

  it.for([false, true])('expires the outgoing pictures when the compositor reaches a cut (early report %s)', (early) => {
    const r = rig()
    vi.stubGlobal('VideoFrame', function () { return { timestamp: 1_000_000, close: vi.fn() } })
    r.start()
    r.picture(22 / 24, 23 / 24)
    r.tick(0.943, 943)
    const a = r.picture(23 / 24, 23.7 / 24, { join: { shot: 0, pts: null } })
    const b = r.picture(23.4 / 24, 1, { join: { shot: 0, pts: null } })
    r.picture(1, 1 + 0.5 / 24, { join: { cut: 1, shot: 24, pts: null }, notBefore: 1 })
    const opening = r.picture(1 + 0.2 / 24, 1 + 0.9 / 24, { join: { cut: 1, shot: 24, pts: 1 }, notBefore: 1 })
    r.tick(0.951, 970)
    r.present(1, early ? 993 : 1000, 1000)
    if (early) {
      r.tick(0.971, 995)
      expect(r.receive).toHaveBeenLastCalledWith(a)
    }
    r.tick(0.979, 1000)
    expect(r.canvas.hidden).toBe(true)
    if (!early) expect(a.close).toHaveBeenCalledOnce()
    expect(b.close).toHaveBeenCalledOnce()
    r.tick(1.007, 1017)
    expect(r.receive).toHaveBeenLastCalledWith(opening)
    r.c.destroy()
  })

  it('expires the old drawing before resuming when a second presentation overtakes a held copy', () => {
    const r = rig()
    let stamp = 0.958
    vi.stubGlobal('VideoFrame', function () { return { timestamp: Math.round(stamp * 1e6), close: vi.fn() } })
    r.start()
    r.enter(0.94)
    const join = { shot: 0, pts: null }
    r.picture(0.96, 1, { join, sourceOnly: true })
    r.picture(1, 1.02, { join, holdEnd: 1 })
    const old = r.picture(1.02, 1.042, { join, holdEnd: 1 })
    const tail = Array.from({ length: 8 }, (_, i) => r.picture(1.042 + i / 50, 1.042 + (i + 1) / 50, { join, holdEnd: 1 }))
    r.tick(0.98, 980)
    r.tick(0.99, 990)
    r.present(1, 995)
    r.tick(0.99, 995)
    expect(r.canvas.hidden).toBe(true)
    stamp = 1.042
    r.present(stamp, 1042)
    r.tick(1.03, 1042)
    expect(r.receive).not.toHaveBeenCalledWith(old)
    expect(old.close).toHaveBeenCalledOnce()
    r.tick(1.045, 1050)
    expect(r.receive).toHaveBeenLastCalledWith(tail[0])
    r.c.destroy()
  })

  it.for(['alternating', 'delayed'])('requires consecutive agreements to restore holds after %s reports', (kind) => {
    let now = 990
    vi.stubGlobal('performance', { now: () => now })
    const r = rig()
    let stamp = 0.958
    vi.stubGlobal('VideoFrame', function () { return { timestamp: Math.round(stamp * 1e6), close: vi.fn() } })
    r.start()
    r.enter(0.94)
    const join = { shot: 0, pts: null }
    r.picture(0.96, 1, { join, sourceOnly: true })
    r.tick(0.98, 980)
    r.tick(0.99, 990)
    let next = 0
    for (let i = 0; i <= 16; i++) {
      const time = 1 + i / 24
      while (next <= i + 5) {
        const from = 1 + next / 24, to = 1 + (next + 1) / 24
        const sourceOnly = next % 2 === 1
        r.picture(from, to, { join: { shot: 0, pts: sourceOnly ? null : from }, sourceOnly, holdEnd: from })
        next++
      }
      const delayed = kind === 'delayed' && i === 8
      const wrong = kind === 'alternating' ? i < 9 && i % 2 === 0 : !i || delayed
      stamp = wrong ? time - 1 / 24 : time
      if (delayed) {
        // The eighth report expires before display. Seven earlier matches
        // cannot be carried over to the ninth report.
        now = time * 1000 - 11
        expect(r.present(time, now - 35, now + 11)).toBe(true)
        r.tick(time - 0.011, now - 35)
        now += 11
        r.tick(time - 0.004, now)
      } else {
        now = time * 1000 - (kind === 'delayed' ? 8 : 0)
        expect(r.present(time, now)).toBe(true)
        r.tick(i ? time : 0.99, now)
      }
      expect(r.canvas.hidden, `drawing ${i}`).toBe(i < 16)
    }
    r.c.destroy()
  })

  it.for([true, false])('can resume as soon as no disputed holds remain in the queue (%s)', (agrees) => {
    const r = rig()
    let stamp = 0.958
    vi.stubGlobal('VideoFrame', function () { return { timestamp: Math.round(stamp * 1e6), close: vi.fn() } })
    r.start()
    r.enter(0.94)
    const join = { shot: 0, pts: null }
    const copy = r.picture(0.96, 1, { join, sourceOnly: true })
    const slots = Array.from({ length: 14 }, (_, i) => r.picture(1 + i / 50, 1 + (i + 1) / 50, {
      join, sourceOnly: i === 4, holdEnd: i > 4 ? 1.1 : 1,
    }))
    r.tick(0.98, 980)
    r.tick(0.99, 990)
    expect(r.receive).toHaveBeenLastCalledWith(copy)
    r.present(1, 995)
    r.tick(0.99, 995)
    expect(r.canvas.hidden).toBe(true)
    r.tick(1.002, 1002)
    expect(r.canvas.hidden).toBe(true)
    if (agrees) stamp = 1.042
    r.present(1.042, 1042)
    r.tick(1.043, 1043)
    expect(r.canvas.hidden).toBe(true)
    r.tick(1.105, 1105)
    expect(r.canvas.hidden).toBe(false)
    expect(r.receive).toHaveBeenLastCalledWith(slots[5])
    r.c.destroy()
  })

  it.for(['continuous', 'lost first', 'lost middle', 'short', 'next shot', 'stall'])(
    'recovers after the compositor clears a source copy ahead of the clock (%s)', (kind) => {
      const r = rig()
      r.start()
      r.enter(0.94)
      const join = { shot: 0, pts: null }
      const copy = r.picture(0.96, 1, { join, sourceOnly: true })
      r.tick(0.958, 958)
      r.tick(0.998, 998)
      expect(r.receive).toHaveBeenLastCalledWith(copy)
      const options = { join, holdEnd: 1 }
      if (kind !== 'lost first') r.picture(1, 1.015, options)
      if (kind !== 'lost middle') r.picture(1.015, 1.03, options)
      if (kind === 'next shot') options.join = { shot: 24, pts: null }
      const successor = r.picture(1.03, 1.05, options)
      if (kind !== 'short') for (let k = 0; k < 6; k++) r.picture((105 + 2 * k) / 100, (107 + 2 * k) / 100, options)
      r.present(1, 1014)
      for (const wall of [1014.667, 1031.33]) {
        r.tick(0.998, wall)
        expect(r.canvas.hidden).toBe(true)
        expect(r.receive).toHaveBeenLastCalledWith(copy)
      }
      if (kind === 'stall') r.tick(0.998, 1120)
      r.tick(1.038, kind === 'stall' ? 1140 : 1048)
      expect(r.canvas.hidden).toBe(kind !== 'continuous')
      if (kind === 'continuous') expect(r.receive).toHaveBeenLastCalledWith(successor)
      r.c.destroy()
    })

  it('never bridges missing pictures or a cut to qualify a recovery', () => {
    const r = rig()
    r.start()
    r.enter()
    r.tick(0.03, 30)
    vi.stubGlobal('VideoFrame', function () { return { timestamp: 50_000, close: vi.fn() } })
    r.picture(0.05, 0.07, { join: { shot: 0, pts: 0.05 } })
    r.picture(0.1, 0.12, { join: { shot: 0, pts: 0.1 } })
    const cut = r.picture(0.12, 0.14, { notBefore: 0.12, join: { shot: 3, pts: null, cut: 0.12 } })
    r.picture(0.14, 0.20, { notBefore: 0.12, join: { shot: 3, pts: null } })
    r.tick(0.055, 55)
    expect(r.canvas.hidden).toBe(true)
    r.tick(0.105, 105)
    expect(r.canvas.hidden).toBe(true)
    r.tick(0.121, 121)
    expect(r.receive).toHaveBeenCalledExactlyOnceWith(cut)
    r.c.destroy()
  })

  it('matches the current drawing again after an underrun even if there is a long enough queue', () => {
    const r = rig()
    r.start()
    r.enter()
    r.tick(0.04, 40)
    let stamp = 0.14
    vi.stubGlobal('VideoFrame', function () { return { timestamp: stamp * 1e6, close: vi.fn() } })
    const first = r.picture(0.1, 0.12, { join: { shot: 0, pts: 0.1 } })
    for (let i = 6; i < 12; i++) r.picture(i / 50, (i + 1) / 50, { join: { shot: 0, pts: null } })
    r.tick(0.101, 101)
    expect(r.canvas.hidden).toBe(true)
    stamp = 0.1
    r.tick(0.108, 108)
    expect(r.receive).toHaveBeenCalledExactlyOnceWith(first)
    r.c.destroy()
  })

  it('requires a fresh match when the opening after a deliberate hold was also lost', () => {
    const r = rig()
    r.start()
    r.enter()
    r.tick(0.04, 40)
    const resumed = Array.from({ length: 12 }, (_, i) => r.picture((12 + i) / 60, (13 + i) / 60,
      { notBefore: 0.05, join: { shot: 0, pts: i === 3 ? 0.25 : null } }))
    r.tick(0.201, 201)
    expect(r.canvas.hidden).toBe(true)
    vi.stubGlobal('VideoFrame', function () { return { timestamp: 250_000, close: vi.fn() } })
    r.tick(0.252, 252)
    expect(r.receive).toHaveBeenCalledExactlyOnceWith(resumed[3])
    r.c.destroy()
  })

  it.for(['visible', 'stall', 'stale', 'future', 'wrong', 'missing', 'leap', 'cut', 'hold', 'gap', 'disjoint', 'paused', 'reset', 'late'] as const)(
    'follows a drawing still advancing during a repeated clock only with proof (%s)', (kind) => {
      const r = rig()
      const close = vi.fn()
      let surface = 1.083
      if (kind !== 'missing') vi.stubGlobal('VideoFrame', function () { return { timestamp: surface * 1e6, close } })
      const now = vi.spyOn(performance, 'now').mockReturnValue(1084)
      r.start()
      r.enter(0.98)
      const join = { shot: 0, pts: null }
      r.picture(1, 1.02, { join })
      if (kind !== 'gap') r.picture(1.015, 1.042, { join, sourceOnly: kind === 'hold' })
      r.picture(1.042, 1.07, { join })
      r.picture(1.06, 1.083, { join })
      const boundary = kind === 'leap' ? 1.16 : 1.083
      const frame = r.picture(boundary, boundary + 0.02, {
        join: kind === 'cut' ? { shot: 1, pts: boundary } : join, notBefore: kind === 'disjoint' ? 1.042 : 0,
        // The first of two pictures of a drawing is due a little after the drawing itself.
        at: boundary + 0.004,
      })
      const next = r.picture(boundary + 0.01, boundary + 0.042, { join })
      r.tick(1, 1000)
      r.tick(1, 1016)
      r.tick(1, 1033)
      r.tick(1, 1050)
      if (kind === 'wrong') surface = 1.042
      if (kind === 'leap') surface = boundary
      if (kind !== 'stall') r.present(boundary, kind === 'stale' ? 1020 : 1070, kind === 'future' ? 1090 : kind === 'stale' ? 1020 : 1070)
      if (kind === 'paused') r.video.paused = true
      if (kind === 'late') now.mockReturnValue(1120)
      r.tick(1, 1084)
      if (kind === 'visible' || kind === 'reset') {
        expect(r.canvas.hidden).toBe(false)
        expect(r.receive).toHaveBeenLastCalledWith(frame)
        if (kind === 'reset') {
          r.video.dispatchEvent(new Event('waiting'))
          expect(r.canvas.hidden).toBe(true)
          expect(next.close).toHaveBeenCalledOnce()
        } else {
          r.tick(1, 1100)
          expect(r.canvas.hidden).toBe(false)
          expect(r.receive).toHaveBeenLastCalledWith(frame)
          r.tick(1.016, 1116)
          expect(r.canvas.hidden).toBe(false)
          r.tick(1.094, 1194)
          expect(r.receive).toHaveBeenLastCalledWith(next)
        }
      } else {
        expect(r.canvas.hidden).toBe(true)
        expect(r.receive).not.toHaveBeenCalledWith(frame)
      }
      r.c.destroy()
      vi.restoreAllMocks()
    },
  )

  // The clock stands at 1 from 1000 ms. At 1070 ms the video reports the drawing at 1.083, and the overlay goes there.
  const led = (opening = 0.98) => {
    const r = rig()
    const at = { surface: 1.083 }
    vi.stubGlobal('VideoFrame', function () { return { timestamp: at.surface * 1e6, close: () => {} } })
    const now = vi.spyOn(performance, 'now').mockReturnValue(1084)
    r.start()
    r.enter(opening)
    const join = { shot: 0, pts: null }
    r.picture(1, 1.02, { join })
    r.picture(1.015, 1.042, { join })
    r.picture(1.042, 1.07, { join })
    r.picture(1.06, 1.083, { join })
    const frame = r.picture(1.083, 1.103, { join })
    r.picture(1.1, 1.125, { join })
    for (const wall of [1000, 1016, 1033, 1050]) r.tick(1, wall)
    expect(r.canvas.hidden).toBe(false)
    r.present(1.083, 1070)
    r.tick(1, 1084)
    return { ...r, at, now, frame }
  }

  it('lets go of the last confirmed drawing when the video stalls as well', () => {
    const r = led()
    expect(r.receive).toHaveBeenLastCalledWith(r.frame)
    r.tick(1, 1149)
    expect(r.canvas.hidden).toBe(false)
    r.tick(1, 1151)
    expect(r.canvas.hidden).toBe(true)
    r.c.destroy()
    vi.restoreAllMocks()
  })

  it.for([16, 48, 90])('uncovers the next shot when the clock is late and the page misses %i ms at the cut', (gap) => {
    const r = led()
    const go = (wall: number) => {
      r.now.mockReturnValue(wall)
      r.tick(1.002 + (wall - 1117) / 1000, wall)
    }
    // The clock moves again 100 ms behind. The pan ends at 1.125 and the video waits on the next shot.
    r.at.surface = 1.125
    r.now.mockReturnValue(1117)
    r.present(1.125, 1117, 1133)
    go(1117)
    for (let wall = 1117 + gap; wall < 1300; wall += 16) {
      go(wall)
      expect(r.canvas.hidden, `${wall} ms`).toBe(true)
    }
    r.c.destroy()
    vi.restoreAllMocks()
  })

  it.for([16, 48, 90])('uncovers the next shot when the clock runs 100 ms late and the page misses %i ms at the cut', (gap) => {
    const r = rig()
    let surface = 1
    vi.stubGlobal('VideoFrame', function () { return { timestamp: surface * 1e6, close: () => {} } })
    const now = vi.spyOn(performance, 'now')
    const go = (wall: number) => {
      now.mockReturnValue(wall)
      r.tick((wall - 100) / 1000, wall)
    }
    r.start()
    r.enter(0.88)
    const join = { shot: 0, pts: null }
    for (let at = 0.9; at < 1.12; at += 0.02) r.picture(at, at + 0.02, { join })
    for (let wall = 1000; wall <= 1100; wall += 16) go(wall)
    expect(r.canvas.hidden).toBe(false)
    // The clock never stops, so nothing leads the overlay. The pan ends at 1.12 in the video.
    surface = 1.12
    r.present(1.12, 1104, 1104)
    for (let wall = 1104 + gap; wall < 1240; wall += 16) {
      go(wall)
      expect(r.canvas.hidden, `${wall} ms`).toBe(true)
    }
    r.c.destroy()
    vi.restoreAllMocks()
  })

  it('uncovers the next shot although a newer report has replaced that of the cut before its time', () => {
    const r = rig()
    let surface = 1
    vi.stubGlobal('VideoFrame', function () { return { timestamp: surface * 1e6, close: () => {} } })
    const now = vi.spyOn(performance, 'now')
    const go = (wall: number) => {
      now.mockReturnValue(wall)
      r.tick((wall - 100) / 1000, wall)
    }
    r.start()
    r.enter(0.88)
    for (let at = 0.9; at < 1.12; at += 0.02) r.picture(at, at + 0.02, { join: { shot: 0, pts: null } })
    for (let wall = 1000; wall <= 1100; wall += 16) go(wall)
    expect(r.canvas.hidden).toBe(false)
    // The page misses the refresh on which the cut appears. The next one first hears of the drawing after it.
    r.present(1.12, 1104, 1120)
    surface = 1.12
    r.present(1.162, 1152, 1169)
    go(1152)
    expect(r.canvas.hidden).toBe(true)
    r.c.destroy()
    vi.restoreAllMocks()
  })

  it('keeps the end of a pan behind a hold off the next shot when the clock is late', () => {
    const r = rig()
    let surface = 0
    vi.stubGlobal('VideoFrame', function () { return { timestamp: surface * 1e6, close: () => {} } })
    const now = vi.spyOn(performance, 'now')
    r.start()
    r.enter(0.72)
    const join = { shot: 0, pts: null }
    for (let at = 0.74; at < 0.99; at += 0.02) r.picture(at, at + 0.02, { join })
    // A hold from 1 to 1.042, three more drawings of the pan, and the cut at 1.168.
    const edges = [1.042, 1.063, 1.084, 1.105, 1.126, 1.147, 1.168]
    const tail = edges.slice(0, -1).map((at, i) => r.picture(at, edges[i + 1]!, { join, notBefore: 1.042 }))
    const drawings = [0.875, 0.917, 0.958, 1, 1.042, 1.084, 1.126, 1.168, 1.21, 1.252, 1.294]
    for (let wall = 912; wall < 1340; wall += 16) {
      now.mockReturnValue(wall)
      const seen = drawings.filter((at) => at * 1000 <= wall).at(-1)!
      if (seen !== surface) {
        surface = seen
        r.present(seen, wall)
      }
      // The clock runs 170 ms late. It leaves the hold only after the video has cut to the next shot.
      r.tick((wall - 170) / 1000, wall)
      expect(r.canvas.hidden, `${wall} ms`).toBe(wall >= 1000)
    }
    for (const picture of tail) expect(r.receive).not.toHaveBeenCalledWith(picture)
    r.c.destroy()
    vi.restoreAllMocks()
  })

  it('needs a measured step of the clock before it leads the overlay', () => {
    const r = led(0.8)
    expect(r.receive).not.toHaveBeenCalledWith(r.frame)
    r.c.destroy()
    vi.restoreAllMocks()
  })

  it('uses refresh time between coarse media clock readings and stops when the video stalls', () => {
    const r = rig()
    r.start()
    r.tick(0, 0)
    r.picture(0.04, 0.055)
    r.picture(0.055, 0.070)
    r.picture(0.070, 0.081)
    r.tick(0.04, 40)
    r.tick(0.04, 56)
    r.tick(0.04, 73)
    expect(r.c.stats().shown).toBe(3)
    r.tick(0.04, 157)
    expect(r.canvas.hidden).toBe(true)
    vi.stubGlobal('VideoFrame', function () { return { timestamp: 100_000, close: vi.fn() } })
    const future = r.picture(0.10, 0.12, { join: { shot: 0, pts: 0.10 } })
    for (let i = 6; i < 11; i++) r.picture(i / 50, (i + 1) / 50, { join: { shot: 0, pts: null } })
    r.tick(0.04, 210)
    expect(r.c.stats().shown).toBe(3)
    expect(future.close).not.toHaveBeenCalled()
    r.tick(0.11, 219)
    expect(r.c.stats().shown).toBe(4)
    expect(r.receive).toHaveBeenLastCalledWith(future)
    r.c.destroy()
  })

  it('never predicts an advancing clock at load or during a pause', () => {
    const r = rig()
    r.start()
    r.picture(0.01, 0.03)
    r.tick(0, 1)
    r.tick(0, 17)
    r.tick(0, 33)
    expect(r.c.stats().shown).toBe(0)
    r.video.paused = true
    r.video.dispatchEvent(new Event('pause'))
    expect(r.tick(0.02, 49)).toBe(false)
    expect(r.canvas.hidden).toBe(true)
    r.c.destroy()
  })

  it('allows a direct cut only if its first drawing arrived before the video reached it', () => {
    const r = rig()
    r.start()
    const first = r.picture(1, 1.021, { notBefore: 1, join: { shot: 24, pts: null, cut: 1 } })
    r.tick(0.999)
    expect(r.canvas.hidden).toBe(true)
    r.tick(1.011)
    expect(r.receive).toHaveBeenLastCalledWith(first)
    const inner = r.picture(1.045, 1.068, { notBefore: 1, join: { shot: 24, pts: null } })
    r.tick(1.053)
    expect(r.receive).toHaveBeenLastCalledWith(inner)
    r.tick(2.002)
    const late = r.picture(2, 2.02, { notBefore: 2, join: { shot: 48, pts: null, cut: 2 } })
    r.tick(2.01)
    expect(late.close).toHaveBeenCalledOnce()
    expect(r.canvas.hidden).toBe(true)
    vi.stubGlobal('VideoFrame', function () { return { timestamp: 2_083_000, close: vi.fn() } })
    const entry = r.picture(2.091, 2.12, { notBefore: 2, join: { shot: 48, pts: 2.083 } })
    r.tick(2.09)
    expect(r.receive).toHaveBeenLastCalledWith(entry)
    expect(r.c.stats()).toMatchObject({ shown: 3, expired: 1 })
    r.c.destroy()
  })

  it('does not count an expired opening picture as an entry into the pan', () => {
    const r = rig()
    r.start()
    const opening = r.picture(1, 1.021, { notBefore: 1, join: { shot: 24, pts: null, cut: 1 } })
    const middle = r.picture(1.045, 1.068, { notBefore: 1, join: { shot: 24, pts: null } })
    r.tick(1.05)
    expect(r.receive).not.toHaveBeenCalled()
    expect(opening.close).toHaveBeenCalledOnce()
    expect(middle.close).toHaveBeenCalledOnce()
    expect(r.canvas.hidden).toBe(true)
    r.c.destroy()
  })

  it('keeps a queued cut from moving back after the video has already presented that drawing', () => {
    const r = rig()
    vi.stubGlobal('VideoFrame', function () { return { timestamp: 1_000_000, close: vi.fn() } })
    r.start()
    const earlier = r.picture(1, 1.021, { notBefore: 1, join: { shot: 24, pts: null, cut: 1 } })
    const whole = r.picture(1.008, 1.037, { notBefore: 1, join: { shot: 24, pts: 1, cut: 1 } })
    r.present(1, 50)
    r.tick(0.992, 50)
    expect(r.canvas.hidden).toBe(true)
    r.tick(1.003, 61)
    expect(earlier.close).toHaveBeenCalledOnce()
    expect(r.receive).toHaveBeenCalledExactlyOnceWith(whole)
    r.c.destroy()
  })

  it.for([undefined, { shot: 24, pts: 1, cut: 1 }])('falls back if a cached worker of another build sends the pictures (join %j)', (join) => {
    const r = rig()
    r.start()
    const image = { close: vi.fn() }
    // Until alpha.18 a picture said nothing of how long it may stay.
    const stale = { type: 'picture', epoch: r.epoch(), from: 1, to: 1.02, notBefore: 1, join, image }
    r.workers[0]!.onmessage({ data: stale as unknown as Picture })
    expect(image.close).toHaveBeenCalledOnce()
    expect(r.workers[0]!.terminate).toHaveBeenCalledOnce()
    expect(r.c.stats()).toMatchObject({ received: 1, discarded: 1, queued: 0, visible: false })
    expect(r.events.at(-1)).toMatchObject({ type: 'original', reason: expect.stringMatching(/worker/) })
    r.c.destroy()
  })

  it('retries a silent worker once on fresh input with the current time and settings', () => {
    let now = 17
    vi.spyOn(performance, 'now').mockImplementation(() => now)
    const r = rig(true, 250, true, 48, 'sphinx30')
    const init = r.start()
    const arrive = (n: number) => r.c.onOutput({ type: 'fragment', data: new Uint8Array([n]).buffer })
    arrive(1)
    const first = r.workers[0]!
    first.onerror()
    expect(first.terminate).toHaveBeenCalledOnce()
    expect(r.canvas.hidden).toBe(true)
    expect(r.events).toEqual([{ type: 'original', reason: 'The Cadence worker could not run.' }])
    r.video.currentTime = 13.25
    r.video.playbackRate = 1.25
    now += 9999
    arrive(2)
    expect(r.workers).toHaveLength(1)
    now++
    arrive(3)
    expect(r.workers).toHaveLength(2)
    expect(r.inputs()[0]).toEqual({ type: 'start', init, pts: -10, from: 13.25, pictureRate: 48 })
    expect(r.inputs()[1]).toMatchObject({ type: 'clock', time: 13.25, rate: 1.25, bufferMs: 250, motionBlur: 'sphinx30' })
    expect(r.inputs().filter(x => x.type === 'fragment')).toEqual([{ type: 'fragment', data: new Uint8Array([3]).buffer }])
    first.onerror()
    r.workers[1]!.onmessage({ data: { type: 'ready', decoder: 'webcodecs' } })
    now += 1e6
    arrive(4)
    expect(r.events.at(-1)).toMatchObject({ type: 'ready' })
    expect(r.workers).toHaveLength(2)
    expect(r.workers[1]!.terminate).not.toHaveBeenCalled()
    r.c.destroy()
  })

  it('stops after a second load failure and budgets a new retry only on a new run', () => {
    let now = 0
    vi.spyOn(performance, 'now').mockImplementation(() => now)
    const r = rig()
    r.start()
    const next = () => {
      now += 60_000
      r.c.onOutput({ type: 'fragment', data: new ArrayBuffer(2) })
    }
    for (let attempt = 1; attempt <= 2; attempt++) {
      if (attempt === 2) r.c.onOutput({ type: 'run', from: 4, pts: 0 })
      r.workers.at(-1)!.onerror()
      next()
      expect(r.workers).toHaveLength(2 * attempt)
      r.workers.at(-1)!.onerror()
      next()
      next()
      expect(r.workers).toHaveLength(2 * attempt)
    }
    r.c.destroy()
  })

  it.for(['answered', 'finished', 'emptied', 'ended', 'destroyed', 'error', 'encrypted', 'new header'])('does not retry a worker when %s', (why) => {
    let now = 0
    vi.spyOn(performance, 'now').mockImplementation(() => now)
    const r = rig()
    r.start()
    const w = r.workers[0]!
    if (why === 'answered') w.onmessage({ data: { type: 'received', bytes: 0 } })
    if (why === 'finished') r.c.onOutput({ type: 'end' })
    w.onerror()
    if (why === 'destroyed') r.c.destroy()
    if (why === 'ended') r.c.onOutput({ type: 'end' })
    if (why === 'new header') r.c.onOutput({ type: 'init', data: new ArrayBuffer(2) })
    if (why === 'emptied' || why === 'error' || why === 'encrypted') r.video.dispatchEvent(new Event(why))
    now += 60_000
    r.c.onOutput({ type: 'fragment', data: new ArrayBuffer(2) })
    expect(r.workers).toHaveLength(1)
    expect(w.terminate).toHaveBeenCalledOnce()
    r.c.destroy()
  })

  it('starts afresh with the video that arrives after the graphics card failed, ever more rarely', () => {
    let now = 5000
    vi.spyOn(performance, 'now').mockImplementation(() => now)
    const r = rig()
    const init = r.start()
    const arrive = () => { const data = new Uint8Array([7]).buffer; r.c.onOutput({ type: 'fragment', data }); return data }
    const fail = () => r.workers.at(-1)!.onmessage({ data: { type: 'original', reason: 'Out of memory' } })
    r.workers[0]!.onmessage({ data: { type: 'origin', time: 0.042 } })
    r.picture(0, 0.02)
    r.video.currentTime = 31
    for (const [i, wait] of [10_000, 20_000, 40_000].entries()) {
      fail()
      expect(r.workers[i]!.terminate).toHaveBeenCalledOnce()
      expect(r.c.stats()).toMatchObject({ queued: 0, visible: false })
      const posted = r.workers[i]!.postMessage.mock.calls.length
      now += wait - 1
      arrive()
      expect(r.workers, 'too soon').toHaveLength(i + 1)
      expect(r.workers[i]!.postMessage).toHaveBeenCalledTimes(posted)
      now += 1
      const data = arrive()
      expect(r.workers).toHaveLength(i + 2)
      expect(r.inputs()[0]).toEqual({ type: 'start', init, pts: -10, from: 31, zero: 0.042 })
      expect(r.inputs().at(-1)).toEqual({ type: 'fragment', data })
      arrive()
      expect(r.workers, 'one worker is enough').toHaveLength(i + 2)
    }
    expect(r.events).toEqual(Array(3).fill({ type: 'original', reason: 'Out of memory' }))
    // A jump starts a worker at once and forgets the failures before it.
    fail()
    r.c.onOutput({ type: 'run', from: 90, pts: 80 })
    expect(r.workers).toHaveLength(5)
    fail()
    now += 10_000
    arrive()
    expect(r.workers).toHaveLength(6)
    expect(r.inputs()[0]).toMatchObject({ type: 'start', pts: 80 })
    fail()
    r.c.destroy()
    now += 1e9
    arrive()
    expect(r.workers).toHaveLength(6)
  })

  it('keeps the worker of a run that the host starts on hearing of the failure', () => {
    let now = 5000
    vi.spyOn(performance, 'now').mockImplementation(() => now)
    const r = rig()
    r.start()
    vi.spyOn(r.events, 'push').mockImplementationOnce(() => { r.c.onOutput({ type: 'run', from: 90, pts: 80 }); return 0 })
    r.workers[0]!.onmessage({ data: { type: 'original', reason: 'Out of memory' } })
    expect(r.workers).toHaveLength(2)
    now += 1e9
    r.c.onOutput({ type: 'fragment', data: new ArrayBuffer(1) })
    expect(r.workers).toHaveLength(2)
    r.c.destroy()
  })

  it.for(['refused', 'too much waiting', 'emptied'])('leaves the original on screen for good when the video is %s', (why) => {
    let now = 5000
    vi.spyOn(performance, 'now').mockImplementation(() => now)
    const r = rig()
    r.start()
    if (why === 'refused') r.workers[0]!.onmessage({ data: { type: 'original', reason: '30 frames a second', final: true } })
    else if (why === 'emptied') {
      r.workers[0]!.onmessage({ data: { type: 'original', reason: 'Out of memory' } })
      r.video.dispatchEvent(new Event('emptied'))
    } else r.c.onOutput({ type: 'fragment', data: new ArrayBuffer(49 * 1024 * 1024) })
    expect(r.events).toHaveLength(1)
    now += 1e9
    r.c.onOutput({ type: 'fragment', data: new ArrayBuffer(1) })
    expect(r.workers).toHaveLength(1)
    r.c.destroy()
  })

  it('enters a running pan only on the picture actually on the video surface', () => {
    const r = rig()
    const close = vi.fn()
    let pts = 1.042
    vi.stubGlobal('VideoFrame', function (source: unknown) {
      expect(source).toBe(r.video)
      return { timestamp: Math.round(pts * 1e6), close }
    })
    r.start()
    const wrong = r.picture(1.008, 1.037, { join: { shot: 0, pts: 1 } })
    const between = r.picture(1.025, 1.042, { join: { shot: 0, pts: null } })
    const match = r.picture(1.091, 1.120, { join: { shot: 0, pts: 1.083 } })
    const next = r.picture(1.108, 1.125, { join: { shot: 0, pts: null } })
    r.tick(1.014)
    r.tick(1.032)
    expect(r.receive).not.toHaveBeenCalled()
    pts = 1.0831
    r.tick(1.069)
    expect(r.receive).toHaveBeenCalledExactlyOnceWith(match)
    expect(wrong.close).toHaveBeenCalledOnce()
    expect(between.close).toHaveBeenCalledOnce()
    expect(close).toHaveBeenCalled()
    r.tick(1.11)
    expect(r.receive).toHaveBeenLastCalledWith(next)
    r.c.destroy()
  })

  it('requires a fresh handoff for the next pan and after returning to the same one', () => {
    const r = rig()
    vi.stubGlobal('VideoFrame', function () { return { timestamp: 1_000_000, close: vi.fn() } })
    r.start()
    const first = r.picture(1, 1.025, { notBefore: 1, join: { shot: 12, pts: 1 } })
    r.tick(1.01)
    expect(r.receive).toHaveBeenCalledExactlyOnceWith(first)
    const other = r.picture(1.125, 1.15, { notBefore: 1.125, join: { shot: 24, pts: null } })
    r.tick(1.126)
    expect(other.close).toHaveBeenCalledOnce()
    r.video.paused = true
    r.video.dispatchEvent(new Event('pause'))
    r.video.paused = false
    r.video.dispatchEvent(new Event('playing'))
    const skipped = r.picture(1.135, 1.16, { notBefore: 1, join: { shot: 12, pts: null } })
    r.tick(1.14)
    expect(skipped.close).toHaveBeenCalledOnce()
    expect(r.receive).toHaveBeenCalledOnce()
    expect(r.canvas.hidden).toBe(true)
    r.c.destroy()
  })

  it.for(['confirmed', 'adjacent surface', 'late surface', 'absent', 'early', 'stale', 'gap', 'same drawing',
    'too far', 'opening hold', 'different report', 'source copy'] as const)(
    'matches a first drawing as a held predecessor ends (%s)', (kind) => {
      const r = rig()
      let now = 5162
      vi.stubGlobal('performance', { now: () => now })
      const pts = 2.419
      const surface = kind === 'adjacent surface' ? 2.461 : kind === 'late surface' ? 2.335 : pts
      const close = vi.fn()
      vi.stubGlobal('VideoFrame', function () { return { timestamp: Math.round(surface * 1e6), close } })
      r.start()
      r.tick(2.37, 5130)
      const notBefore = kind === 'opening hold' ? pts : 2.377
      const shot = 47
      const holdEnd = kind === 'same drawing' ? 2.423 : pts
      if (kind !== 'gap') r.picture(notBefore, holdEnd, { notBefore, sourceOnly: true, join: { shot, pts: null } })
      r.picture(holdEnd, 2.44, { notBefore, holdEnd, join: { shot, pts: null } })
      const first = r.picture(2.4274, 2.4568, { notBefore, holdEnd, join: { shot, pts }, sourceOnly: kind === 'source copy' })
      r.tick(2.388, now)
      const at = kind === 'stale' ? 5144 : 5162
      if (kind !== 'absent') expect(r.present(kind === 'different report' ? 2.377 : pts, at,
        kind === 'early' ? 5182 : kind === 'stale' ? at : 5170)).toBe(true)
      now = 5179
      r.tick(kind === 'too far' ? 2.397 : 2.41754, 5178.6)
      if (kind === 'confirmed') {
        expect(r.receive).toHaveBeenCalledExactlyOnceWith(first)
        expect(close).toHaveBeenCalledOnce()
        expect(r.inputs().at(-1)).toMatchObject({ type: 'clock', joined: shot })
      } else expect(r.receive).not.toHaveBeenCalled()
      r.c.destroy()
    })

  it.for(['same drawing', 'moved', 'other surface', 'other report', 'no report', 'early', 'stale', 'too far',
    'opening hold', 'later slot', 'gap', 'caught up', 'no plan', 'already joined'] as const)(
    'can hand over during a copy only to the identical checked drawing (%s)', (kind) => {
      const r = rig()
      const shot = 165, pts = 6.924, end = 6.9363
      const notBefore = kind === 'opening hold' ? pts : 6.882
      const now = 5150
      vi.stubGlobal('performance', { now: () => now })
      vi.stubGlobal('VideoFrame', function () {
        return { timestamp: kind === 'other surface' ? 6_965_000 : 6_924_000, close: vi.fn() }
      })
      r.start()
      const late = kind === 'gap' || kind === 'caught up' || kind === 'no plan'
      if (kind !== 'no plan') r.workers[0]!.onmessage({ data: {
        type: 'plans', revision: 0, plans: [{ start: 6.882, end: 11.595, outputs: 282, heldOutputs: [2] }], decisions: [],
      } })
      const opening = { shot, pts: null, cut: notBefore }
      if (!late && kind !== 'opening hold') r.picture(notBefore, pts, { notBefore, join: opening })
      if (!late) r.picture(pts, end, { notBefore, join: { shot, pts: null }, sourceOnly: true })
      const join = { shot, pts, ...(kind !== 'moved' && { unmoved: true as const }) }
      const whole = r.picture(kind === 'later slot' ? end + 0.002 : end, 6.9609, { notBefore, holdEnd: end, join })
      const moved = r.picture(6.9486, 6.965, { notBefore, holdEnd: end, join: { shot, pts: null } })
      if (kind === 'caught up') {
        for (let i = 0; i < 4; i++) r.picture(6.965 + i / 60, 6.965 + (i + 1) / 60, { notBefore, join: { shot, pts: null } })
      }
      r.tick(kind === 'already joined' ? notBefore : 6.875, now - 30)
      r.receive.mockClear()
      const wall = kind === 'stale' ? now - 24 : now
      if (kind !== 'no report') r.present(kind === 'other report' ? 6.965 : pts, wall, kind === 'early' ? now + 9 : wall)
      r.tick(kind === 'too far' ? 6.902 : 6.922, now)
      if (kind === 'same drawing' || kind === 'caught up') {
        expect(r.receive).toHaveBeenCalledExactlyOnceWith(whole)
        expect(r.inputs().at(-1)).toMatchObject({ type: 'clock', joined: shot })
        r.tick(6.929, now + 7)
        expect(r.receive).toHaveBeenCalledTimes(1)
        r.tick(6.953, now + 31)
        expect(r.receive).toHaveBeenLastCalledWith(moved)
      } else expect(r.receive).not.toHaveBeenCalledWith(whole)
      r.c.destroy()
    })

  it('refuses a late start across a hold or without a readable timestamp', () => {
    const r = rig()
    const close = vi.fn()
    let timestamp = 1_000_000
    vi.stubGlobal('VideoFrame', function () { return { timestamp, close } })
    r.start()
    r.picture(1.009, 1.035, { notBefore: 1.009, join: { shot: 0, pts: 1 } })
    r.tick(0.996)
    expect(close).not.toHaveBeenCalled()
    timestamp = NaN
    r.tick(1.015)
    expect(close).toHaveBeenCalledOnce()
    vi.stubGlobal('VideoFrame', function () { throw new Error('unavailable') })
    r.tick(1.022)
    expect(r.receive).not.toHaveBeenCalled()
    expect(r.events).toEqual([])
    r.c.destroy()
  })

  it.for(['due', 'pause', 'seek', 'change', 'replacement', 'late', 'lost', 'destroy'] as const)(
    'rechecks the reported end of the copied drawing between refreshes (%s)', async (kind) => {
      vi.useFakeTimers()
      let now = 5745, stamp = 2_419_000
      vi.stubGlobal('performance', { now: () => now })
      vi.stubGlobal('VideoFrame', function () { return { timestamp: stamp, close: vi.fn() } })
      const r = rig()
      try {
        r.start()
        r.tick(2.38, 5720)
        const shot = 47, notBefore = 2.398, pts = 2.419
        r.picture(notBefore, pts, { notBefore, sourceOnly: true, join: { shot, pts: null } })
        r.picture(pts, 2.44, { notBefore, holdEnd: pts, join: { shot, pts: null } })
        const first = r.picture(2.4274, 2.4568, { notBefore, holdEnd: pts, join: { shot, pts } })
        r.tick(2.4009, 5731.5)
        expect(r.present(pts, 5731.5, 5748.2)).toBe(true)
        r.tick(2.4047, 5744.6)
        expect(r.receive).not.toHaveBeenCalled()
        expect(vi.getTimerCount()).toBe(1)
        now = kind === 'late' ? 5780 : 5749
        if (kind === 'pause') { r.video.paused = true; r.video.dispatchEvent(new Event('pause')) }
        if (kind === 'seek') { r.video.seeking = true; r.video.dispatchEvent(new Event('seeking')) }
        if (kind === 'change') r.c.setMode('keep')
        if (kind === 'replacement') r.present(2.461, 5748, 5764)
        if (kind === 'lost') stamp = 2_461_000
        if (kind === 'destroy') r.c.destroy()
        await vi.advanceTimersByTimeAsync(5)
        expect(vi.getTimerCount()).toBe(0)
        if (kind === 'due') expect(r.receive).toHaveBeenCalledExactlyOnceWith(first)
        else if (kind === 'destroy') expect(r.receive).toHaveBeenCalledExactlyOnceWith(null)
        else expect(r.receive).not.toHaveBeenCalled()
      } finally {
        r.c.destroy()
        vi.useRealTimers()
      }
    })

  it.for([0, 1, 1_201])('can confirm an old surface timestamp of %i only when both presentation and pixels agree', (stamp) => {
    const r = rig()
    vi.stubGlobal('performance', { now: () => 0 })
    const pixels = new Uint8ClampedArray(320 * 540 * 4)
    for (let i = 0; i < pixels.length; i += 4) {
      const v = i % 8 === 0 ? 60 : 130
      pixels.set([v, v, v, 255], i)
    }
    const wrong = pixels.slice()
    for (let i = 0; i < 20; i++) wrong[(3 * 320 + i) * 4] = 180
    const read = vi.fn(() => ({ data: pixels }))
    read.mockReturnValueOnce({ data: wrong })
    const draw = vi.fn()
    vi.stubGlobal('OffscreenCanvas', function () { return { getContext: () => ({ drawImage: draw, getImageData: read }) } })
    const close = vi.fn()
    let timestamp = 0
    vi.stubGlobal('VideoFrame', function () { return { timestamp, close } })
    r.start()
    const p = r.picture(1.004, 1.037, { join: { shot: 0, pts: 1 } })
    r.tick(0.982, 10)
    r.present(0.959, 14)
    r.tick(0.985, 16)
    r.present(1, 17)
    r.tick(0.99, 61)
    timestamp = 1_042_000
    r.present(1, 62)
    r.tick(0.992, 64)
    expect(draw).not.toHaveBeenCalled()
    timestamp = stamp
    r.tick(0.995, 68)
    expect(read).toHaveBeenCalledOnce()
    expect(r.receive).not.toHaveBeenCalled()
    r.tick(1.002, 77)
    expect(r.receive).toHaveBeenCalledExactlyOnceWith(p)
    expect(draw).toHaveBeenCalledTimes(4)
    expect(close).toHaveBeenCalledTimes(6)
    r.c.destroy()
  })

  it('reads the proposed pixels before sampling the live element when the surface timestamp is unusable', () => {
    const r = rig()
    const pixels = matchingPixels()
    const draw = vi.fn()
    vi.stubGlobal('OffscreenCanvas', function () { return { getContext: () => ({ drawImage: draw, getImageData: () => ({ data: pixels }) }) } })
    vi.stubGlobal('VideoFrame', function () { return { timestamp: 17, close: vi.fn() } })
    vi.stubGlobal('performance', { now: () => 117 })
    r.start()
    const pic = r.picture(1.008, 1.037, { join: { shot: 24, pts: 1 } })
    r.present(1, 100, 116.6)
    r.tick(1.006, 116.7)
    expect(draw.mock.calls.map(([source]) => source)).toEqual([pic, r.video])
    expect(r.receive).toHaveBeenCalledExactlyOnceWith(pic)
    r.c.destroy()
  })

  it.for([[17, true], [499_000, true], [501_000, true], [900_000, true], [958_333, false]] as const)('asks for sharp pictures while the surface has no time, not where it lags (%i us)', ([stamp, compares]) => {
    const r = rig(true, undefined, undefined, undefined, 'light')
    let timestamp: number = stamp
    vi.stubGlobal('VideoFrame', function () { return { timestamp, close: vi.fn() } })
    vi.stubGlobal('performance', { now: () => 117 })
    r.start()
    r.picture(1.008, 1.037, { join: { shot: 24, pts: 1 } })
    const smeared = r.picture(1.083, 1.104, { join: { shot: 24, pts: 1.083, blurred: true } })
    r.tick(1.006, 116.7)
    r.c.setMotionBlur('sphinx30')
    expect(r.inputs().at(-1)).toMatchObject({ type: 'clock', motionBlur: 'sphinx30', compares })
    r.tick(1.04, 151)
    expect(smeared.close).toHaveBeenCalledTimes(compares ? 1 : 0)
    timestamp = 1_125_000
    const next = r.picture(1.125, 1.146, { join: { shot: 24, pts: 1.125 } })
    r.tick(1.126, 237)
    expect(r.receive).toHaveBeenLastCalledWith(next)
    expect(r.inputs().at(-1)).toMatchObject({ type: 'clock', joined: 24, compares: false })
    r.c.destroy()
  })

  it.for(['refresh', 'media', 'combined'])('leaves the video visible if the %s deadline passes during the pixel read', (which) => {
    const r = rig()
    const pixels = matchingPixels()
    let now = 117
    const read = vi.fn(() => {
      if (which === 'media') r.video.currentTime = 1.042
      else now = which === 'combined' ? 123.5 : 129
      return { data: pixels }
    })
    vi.stubGlobal('performance', { now: () => now })
    vi.stubGlobal('OffscreenCanvas', function () { return { getContext: () => ({ drawImage: vi.fn(), getImageData: read }) } })
    vi.stubGlobal('VideoFrame', function () { return { timestamp: 17, close: vi.fn() } })
    r.video.playbackRate = 2
    r.start()
    const stale = r.picture(1.008, 1.037, { join: { shot: 24, pts: 1 } })
    r.present(1, 100, 116.6)
    r.tick(which === 'combined' ? 1.007 : 1.006, 116.7)
    expect(read).toHaveBeenCalledOnce()
    expect(r.receive).not.toHaveBeenCalled()
    expect(r.canvas.hidden).toBe(true)
    r.tick(1.051, 140)
    expect(stale.close).toHaveBeenCalledOnce()
    r.c.destroy()
  })

  it('acknowledges only an actual transfer and forgets it on interruption', () => {
    const r = rig()
    r.start()
    r.picture(1, 1.021, { notBefore: 1, join: { shot: 24, pts: null, cut: 1 } })
    r.tick(0.99)
    expect(r.inputs().some((m) => m.type === 'clock' && m.joined === 24)).toBe(false)
    r.tick(1.01)
    expect(r.receive).toHaveBeenCalledOnce()
    expect(r.inputs().at(-1)).toMatchObject({ type: 'clock', joined: 24 })
    r.video.paused = true
    r.video.dispatchEvent(new Event('pause'))
    expect(r.inputs().at(-1)).toMatchObject({ type: 'clock', joined: undefined })
    r.c.destroy()
  })

  it('charges the repeated clock step as well as the pixel read to a fast handoff', () => {
    const r = rig()
    const pixels = matchingPixels()
    vi.stubGlobal('performance', { now: () => 117 })
    vi.stubGlobal('OffscreenCanvas', function () { return { getContext: () => ({ drawImage: vi.fn(), getImageData: () => ({ data: pixels }) }) } })
    vi.stubGlobal('VideoFrame', function () { return { timestamp: 17, close: vi.fn() } })
    r.video.playbackRate = 2
    r.start()
    r.tick(0.954, 83.3)
    r.tick(0.994, 100)
    r.picture(1.008, 1.037, { join: { shot: 24, pts: 1 } })
    r.present(1, 100, 116.6)
    r.tick(0.994, 116.7)
    expect(r.receive).not.toHaveBeenCalled()
    expect(r.canvas.hidden).toBe(true)
    r.c.destroy()
  })

  it('never uses pixels to override the timestamp of an adjacent drawing or a future one', () => {
    const r = rig()
    const read = vi.fn()
    vi.stubGlobal('OffscreenCanvas', function () { read() })
    let timestamp = 959_000
    vi.stubGlobal('VideoFrame', function () { return { timestamp, close: vi.fn() } })
    r.start()
    r.picture(1, 1.037, { join: { shot: 0, pts: 1 } })
    for (const t of [959_000, 1_042_000, 2_000_000, -1, NaN]) {
      timestamp = t
      r.present(1, 30)
      r.tick(1.01, 31)
    }
    expect(read).not.toHaveBeenCalled()
    expect(r.receive).not.toHaveBeenCalled()
    r.c.destroy()
  })

  it('requires the newest report even if its successor is scheduled for a future refresh', () => {
    vi.stubGlobal('performance', { now: () => 0 })
    const pixels = matchingPixels()
    vi.stubGlobal('VideoFrame', function () { return { timestamp: 17, close: vi.fn() } })
    for (const [expected, successor, wall, allowed] of [
      [116.6, 0, 116.7, true],
      [116.6, 133.3, 116.7, false],
      [116.6, 116.6, 116.7, false],
      [116.6, 0, 128, false],
      [1000, 0, 116.7, false],
      [NaN, 0, 116.7, false],
    ] as const) {
      const r = rig()
      const read = vi.fn(() => ({ data: pixels }))
      vi.stubGlobal('OffscreenCanvas', function () { return { getContext: () => ({ drawImage: vi.fn(), getImageData: read }) } })
      r.video.playbackRate = 2
      r.start()
      const pic = r.picture(1.008, 1.037, { notBefore: 1, join: { shot: 24, pts: 1 } })
      r.present(1, 100, expected)
      r.tick(0.984, 100)
      if (successor) r.present(1.042, 116.6, successor)
      expect(read).not.toHaveBeenCalled()
      r.tick(1.006, wall)
      expect(read, String([expected, successor, wall])).toHaveBeenCalledTimes(Number(allowed))
      if (allowed) expect(r.receive).toHaveBeenCalledExactlyOnceWith(pic)
      else expect(r.canvas.hidden).toBe(true)
      r.c.destroy()
    }
  })

  it('limits colour reads on an untimed surface separately for each pan', () => {
    const r = rig()
    vi.stubGlobal('performance', { now: () => 0 })
    const pixels = new Uint8ClampedArray(320 * 540 * 4).fill(255)
    const read = vi.fn(() => ({ data: pixels }))
    vi.stubGlobal('OffscreenCanvas', function () { return { getContext: () => ({ drawImage: vi.fn(), getImageData: read }) } })
    vi.stubGlobal('VideoFrame', function () { return { timestamp: 0, close: vi.fn() } })
    r.start()
    for (let i = 0; i < 12; i++) {
      const time = 1 + i / 12
      r.picture(time, time + 0.03, { join: { shot: 0, pts: time } })
      r.present(time, 100 * i)
      r.tick(time, 100 * i + 1)
    }
    expect(r.receive).not.toHaveBeenCalled()
    expect(read).toHaveBeenCalledTimes(8)
    for (let i = 0; i < pixels.length; i += 8) pixels.fill(40, i, i + 3)
    const next = r.picture(2, 2.03, { join: { shot: 48, pts: 2 } })
    r.present(2, 1200)
    r.tick(2, 1201)
    expect(read).toHaveBeenCalledTimes(9)
    expect(r.receive).toHaveBeenCalledExactlyOnceWith(next)
    r.c.destroy()
  })

  it('distinguishes a visible pause from a hidden tab, native picture-in-picture and the end', () => {
    const r = rig()
    r.start()
    r.video.paused = true
    r.video.dispatchEvent(new Event('pause'))
    expect(r.inputs().at(-1)).toMatchObject({ playing: false, background: false, ended: false })
    r.doc.hidden = true
    r.doc.dispatchEvent(new Event('visibilitychange'))
    expect(r.inputs().at(-1)).toMatchObject({ playing: false, background: true })
    r.doc.hidden = false
    Object.assign(r.doc, { pictureInPictureElement: r.video })
    r.video.dispatchEvent(new Event('enterpictureinpicture'))
    expect(r.inputs().at(-1)).toMatchObject({ playing: false, background: true })
    r.doc.pictureInPictureElement = null
    r.video.dispatchEvent(new Event('leavepictureinpicture'))
    expect(r.inputs().at(-1)).toMatchObject({ background: false })
    r.video.ended = true
    r.video.dispatchEvent(new Event('ended'))
    expect(r.inputs().at(-1)).toMatchObject({ playing: false, ended: true })
    r.c.destroy()
  })

  it('shows each picture at its own even time where the drawing changes, whatever the video reports', () => {
    const r = rig()
    r.start()
    r.enter()
    const last = r.picture(0.025, 0.042, { until: 0.054 })
    const first = r.picture(0.042, 0.069, { at: 0.046, until: 0.075 })
    r.tick(0.03, 30)
    r.present(0.042, 42)
    r.tick(0.044, 44)
    expect(r.receive).toHaveBeenLastCalledWith(last)
    r.tick(0.047, 47)
    expect(r.receive).toHaveBeenLastCalledWith(first)
    r.c.destroy()
  })

  it('still shows a picture whose drawing has just ended, but not beside a hold', () => {
    for (const until of [0.054, 0.042]) {
      const r = rig()
      r.start()
      r.enter()
      const last = r.picture(0.025, 0.042, { until })
      const first = r.picture(0.042, 0.069, { at: 0.046, until: 0.075 })
      r.tick(0.048, 48)
      expect(r.receive).toHaveBeenLastCalledWith(until === 0.054 ? last : first)
      if (until === 0.042) expect(last.close).toHaveBeenCalledOnce()
      r.tick(0.064, 64)
      expect(r.receive).toHaveBeenLastCalledWith(first)
      expect(r.c.stats()).toMatchObject({ shown: until === 0.054 ? 3 : 2, expired: until === 0.054 ? 0 : 1 })
      r.c.destroy()
    }
  })

  it('keeps a picture that is due before its drawing visible until its successor at slow playback', () => {
    const r = rig()
    r.video.playbackRate = 0.25
    r.start()
    r.enter(0.042)
    const shown = r.picture(0.079, 0.110, { at: 0.075, notBefore: 0.042 })
    const following = r.picture(0.099, 0.123, { notBefore: 0.042 })
    for (let i = 0; i < 12; i++) {
      r.tick(0.075 + 0.002 * i, 100 + 8 * i)
      expect(r.canvas.hidden).toBe(false)
      expect(r.receive).toHaveBeenCalledExactlyOnceWith(shown)
    }
    r.tick(0.099, 196)
    expect(r.receive).toHaveBeenLastCalledWith(following)
    r.tick(0.125, 300)
    expect(r.canvas.hidden).toBe(true)
    r.c.destroy()
  })

  it('never covers a held interval or a cut across display rates and coarse clock phases', () => {
    const s = windowOf({
      id: 1, timescale: 90_000, lengthSize: 4, defaults: { duration: 0, size: 0, flags: 0 }, config: { codec: 'avc1.640028' },
    }, 0)
    append(s, Array.from({ length: 60 }, (_, i) => ({
      key: i === 0, time: Math.round(i * 1001 / 24) / 1000, data: Uint8Array.of(i),
    })), true)
    const { first, outputs } = outputsIn(7, 50, s.next, [2, 5])
    const skip = new Set([0, 14, 25, 26, 34, 57, 66, 75, 76, 77, 89, outputs - 1])
    const held = [...skip].map((i) => intervalOf(s, first + i)!)
    const shots = Array.from({ length: outputs }, (_, i) => displayInterval(s, first + i, first, outputs, skip))
      .filter((p) => p !== undefined)
    for (const hz of [45, 60, 90, 120, 144]) for (const rate of [0.25, 0.5, 0.75, 1, 1.5, 2]) for (const phase of [0, 7, 19]) {
      const r = rig()
      r.video.playbackRate = rate
      r.start()
      let next = 0, frame = 0
      for (let tick = 0; tick * rate < hz * 2.4; tick++) {
        const wall = tick * 1000 / hz
        const smooth = wall * rate / 1000
        const t = Math.max(0, Math.floor((wall + phase) / 40) * 40 - phase) * rate / 1000
        while (shots[next] && shots[next]!.from <= t + 0.2) {
          const p = shots[next++]!
          r.picture(p.from, p.to, { at: p.at, until: p.until, notBefore: p.notBefore })
        }
        if (smooth >= (timeAt(s, frame + 1) ?? Infinity)) {
          while (smooth >= (timeAt(s, frame + 1) ?? Infinity)) frame++
          r.present(timeAt(s, frame)!, wall)
        }
        r.tick(t, wall)
        if (t < timeAt(s, 7)! || t >= timeAt(s, 51)! || held.some((p) => p.from <= t && t < p.to)) {
          expect(r.canvas.hidden).toBe(true)
        }
      }
      expect(r.c.stats().shown).toBeGreaterThan(17)
      r.c.destroy()
    }
  })

  it('does not extrapolate past a cut or hold while the element still reports the old time', () => {
    const r = rig()
    r.start()
    r.tick(0, 0)
    r.tick(0.04, 40)
    r.picture(0.05, 0.065, { notBefore: 0.05 })
    const second = r.picture(0.065, 0.083, { notBefore: 0.05 })
    r.tick(0.04, 56)
    r.tick(0.04, 73)
    expect(r.canvas.hidden).toBe(true)
    expect(r.receive).not.toHaveBeenCalled()
    r.tick(0.08, 80)
    expect(r.receive).toHaveBeenCalledWith(second)
    r.c.destroy()
  })

  it.for(['seeking', 'pause', 'waiting', 'ended', 'ratechange', 'visibilitychange'])('hides immediately on %s and discards stale pictures', (name) => {
    const r = rig()
    r.start()
    const id = r.epoch()
    r.picture(0, 0.02)
    const second = r.picture(0.02, 0.04)
    r.tick(0.01)
    expect(r.canvas.hidden).toBe(false)
    if (name === 'pause') r.video.paused = true
    if (name === 'ended') r.video.ended = true
    if (name === 'seeking') r.video.seeking = true
    if (name === 'visibilitychange') r.doc.hidden = true
    const target = name === 'visibilitychange' ? r.doc : r.video
    target.dispatchEvent(new Event(name))
    expect(r.canvas.hidden).toBe(true)
    expect(second.close).toHaveBeenCalledOnce()
    expect(r.picture(1, 1.02, { epoch: id }).close).toHaveBeenCalledOnce()
    expect(r.c.stats().queued).toBe(0)
    r.c.destroy()
  })

  it.for([false, true])('requires a matching confirmation to reuse packets from a finished run (early %s)', (early) => {
    const r = rig()
    r.start()
    const old = r.workers[0]!
    const range = { from: 40.541, to: 58.559 }
    r.c.onOutput({ type: 'end' })
    r.c.onOutput({ type: 'run', from: 0, pts: -10, bufferedEnd: range })
    expect(old.postMessage).toHaveBeenLastCalledWith({ type: 'give-end', packed: true, ...range })
    const confirm = () => r.c.onOutput({ type: 'buffered-end', ...range })
    const data = Uint8Array.of(12, 13)
    const samples = [
      { key: true, time: range.from, data: data.subarray(0, 1) },
      { key: false, time: range.from + 1 / 24, data: data.subarray(1) },
    ]
    r.c.onOutput({ type: 'buffered-end', ...range, to: 61 })
    if (early) confirm()
    const restored = () => r.inputs().filter((x) => x.type === 'restore-end')
    expect(restored()).toEqual([])
    old.onmessage({ data: { type: 'saved-end', samples } })
    expect(old.terminate).toHaveBeenCalledOnce()
    if (!early) expect(restored()).toEqual([])
    confirm()
    confirm()
    expect(restored()).toEqual([{ type: 'restore-end', samples }])
    expect(r.workers[1]!.postMessage).toHaveBeenCalledWith({ type: 'restore-end', samples }, [data.buffer])
    expect(r.events).toEqual([])
    r.c.destroy()
  })

  it.for(['same run', 'offset', 'init', 'destroy', 'timeout', 'unclosed', 'other run'])(
    'drops an inapplicable or stale retained end (%s)', (fault) => {
      vi.useFakeTimers()
      try {
        const r = rig()
        r.start()
        const old = r.workers[0]!
        const range = { from: 5, to: 15 }
        if (fault !== 'unclosed') r.c.onOutput({ type: 'end' })
        r.c.onOutput({ type: 'run', from: fault === 'same run' ? 6 : 0, pts: fault === 'offset' ? -1 : -10, bufferedEnd: range })
        if (fault === 'init') r.start()
        if (fault === 'destroy') r.c.destroy()
        if (fault === 'timeout') vi.advanceTimersByTime(2000)
        if (fault === 'other run') r.c.onOutput({ type: 'run', from: 3, pts: -10 })
        expect(old.terminate).toHaveBeenCalledOnce()
        old.onmessage({ data: { type: 'saved-end', samples: [{ key: true, time: 5, data: Uint8Array.of(1) }] } })
        r.c.onOutput({ type: 'buffered-end', ...range })
        expect(r.inputs().some((m) => m.type === 'restore-end')).toBe(false)
        r.c.destroy()
      } finally { vi.useRealTimers() }
    })

  it('can rejoin the same buffered end again without an ordinary end or a stale picture', () => {
    const r = rig()
    r.start()
    r.c.onOutput({ type: 'end' })
    const range = { from: 40.541, to: 58.559 }
    const saved = { type: 'saved-end' as const, samples: [{ time: 40.541, key: true, data: Uint8Array.of(7) }] }
    for (let i = 0; i < 2; i++) {
      const previous = r.workers.at(-1)!
      r.c.onOutput({ type: 'run', from: 0, pts: -10, bufferedEnd: range })
      expect(r.picture(0, 1, { worker: previous }).close).toHaveBeenCalledOnce()
      previous.onmessage({ data: saved })
      r.c.onOutput({ type: 'buffered-end', ...range })
      expect(r.inputs().filter((x) => x.type === 'restore-end')).toHaveLength(1)
      expect(previous.terminate).toHaveBeenCalledOnce()
    }
    r.c.onOutput({ type: 'end' })
    expect(r.inputs().some((x) => x.type === 'end')).toBe(false)
    r.c.destroy()
  })

  it.for(['early', 'late', 'stale'])('drops a retained end before it exceeds the input budget (%s)', (when) => {
    vi.useFakeTimers()
    try {
      const r = rig()
      r.start()
      const old = r.workers[0]!
      const range = { from: 5, to: 10 }
      r.c.onOutput({ type: 'end' })
      r.c.onOutput({ type: 'run', from: 0, pts: -10, bufferedEnd: range })
      const fill = () => r.c.onOutput({ type: 'fragment', data: new ArrayBuffer(48 * 1024 * 1024) })
      if (when === 'early') fill()
      old.onmessage({ data: { type: 'saved-end', samples: [{ time: 5, key: true, data: Uint8Array.of(1) }] } })
      if (when === 'late') fill()
      if (when === 'stale') vi.advanceTimersByTime(61_000)
      r.c.onOutput({ type: 'buffered-end', ...range })
      expect(r.inputs().some((x) => x.type === 'restore-end')).toBe(false)
      if (when !== 'stale') expect(r.inputs().some((x) => x.type === 'fragment')).toBe(true)
      expect(r.events).toEqual([])
      r.c.destroy()
    } finally { vi.useRealTimers() }
  })

  it('isolates remuxer runs, including callbacks still in flight on the old worker', () => {
    const r = rig()
    r.start()
    const old = r.workers[0]!
    r.c.onOutput({ type: 'run', from: 30, pts: -10 })
    expect(old.terminate).toHaveBeenCalledOnce()
    expect(r.workers).toHaveLength(2)
    expect(r.picture(30, 31, { worker: old }).close).toHaveBeenCalledOnce()
    old.onerror()
    expect(r.events).toEqual([])
    r.picture(30, 31)
    r.tick(30.5)
    expect(r.c.stats().shown).toBe(1)
    r.c.destroy()
    r.c.destroy()
    r.start()
    expect(r.canvas.hidden).toBe(true)
    expect(r.workers[1]!.terminate).toHaveBeenCalledOnce()
    expect(r.workers).toHaveLength(2)
    expect(r.tick(30.6)).toBe(false)
  })

  it('keeps the presentation origin for a seek but never for a different initialization segment', () => {
    const r = rig()
    r.start()
    r.workers[0]!.onmessage({ data: { type: 'origin', time: 0.059 } })
    r.c.onOutput({ type: 'run', from: 22, pts: -10 })
    expect(r.inputs()[0]).toMatchObject({ type: 'start', zero: 0.059 })
    expect(r.events).toEqual([])
    r.start()
    expect(r.inputs()[0]).not.toHaveProperty('zero')
    r.c.destroy()
  })

  it('compares the displayed video only for the active run and forgets the result on a new source', () => {
    const r = rig()
    const drawImage = vi.fn()
    const codes = Array.from({ length: 12 }, (_, i) => [i, 130, 88, 168]).flat()
    const data = Uint8ClampedArray.from(codes, (_, i) => [197, 116, 52, 255][i % 4]!)
    vi.stubGlobal('OffscreenCanvas', function () {
      return { getContext: () => ({ drawImage, getImageData: () => ({ data }) }) }
    })
    const sample = (time: number, run: number) => r.workers[run]!.onmessage({ data: {
      type: 'swatch', time, depth: 8, width: 12, height: 1, codes: Uint16Array.from(codes),
    } })
    r.start()
    sample(1, 0)
    r.c.onOutput({ type: 'run', from: 30, pts: -10 })
    sample(30, 0)
    expect(r.present(30, 100)).toBe(false)
    for (const t of [31, 32]) {
      sample(t, 1)
      expect(r.present(t, t * 1000)).toBe(true)
    }
    expect(drawImage).toHaveBeenCalledTimes(2)
    expect(r.c.stats().displayColour).toBe('bt601')
    expect(r.events).toEqual([])
    r.c.onOutput({ type: 'run', from: 20, pts: -10 })
    expect(r.inputs().at(-1)).toMatchObject({ type: 'clock', colour: 'bt601' })
    r.start()
    expect(r.c.stats().displayColour).toBeUndefined()
    expect(r.inputs().at(-1)).toMatchObject({ type: 'clock', colour: undefined })
    r.c.destroy()
  })

  it('transfers only a time-matched video frame and ignores late colour replies after a seek', () => {
    const r = rig()
    let frameTime = 1
    const close = vi.fn()
    const grid = (values: number[]) => Uint8ClampedArray.from({ length: 48 }, (_, i) => values[i % 4]!)
    const codes = Uint16Array.from(Array.from({ length: 12 }, (_, i) => [i, 130, 88, 168]).flat())
    vi.stubGlobal('OffscreenCanvas', function () {
      return { getContext: () => ({ drawImage: vi.fn(), getImageData: () => ({ data: grid([204, 120, 48, 255]) }) }) }
    })
    vi.stubGlobal('VideoFrame', function () { return { timestamp: frameTime * 1e6, close } })
    r.start()
    const sample = (time: number) => {
      r.workers.at(-1)!.onmessage({ data: { type: 'swatch', time, depth: 8, width: 12, height: 1, codes } })
      expect(r.present(time, time * 1000)).toBe(true)
    }
    const answer = (time: number, run: number) => r.workers[run]!.onmessage({ data: {
      type: 'surface', time, grid: grid([210, 131, 55, 255]),
    } })
    sample(1)
    const first = r.workers[0]!.postMessage.mock.calls.at(-1)!
    expect(first[0]).toMatchObject({ type: 'surface', time: 1 })
    expect(first[1]).toEqual([first[0].frame])
    r.c.onOutput({ type: 'run', from: 20, pts: -10 })
    sample(20)
    expect(r.inputs().some((m) => m.type === 'surface')).toBe(false)
    frameTime = 21
    sample(21)
    answer(1, 0)
    answer(21, 1)
    expect(r.c.stats().displayColour).toBeUndefined()
    frameTime = 22
    sample(22)
    answer(22, 1)
    expect(close).toHaveBeenCalledTimes(4)
    expect(r.c.stats().displayColour).toBe('bt709-srgb')
    expect(r.inputs().at(-1)).toMatchObject({ type: 'clock', colour: 'bt709-srgb' })
    expect(r.events).toEqual([])
    r.c.destroy()
  })

  it('fails open without WebGPU and after a worker error', () => {
    const a = rig(false)
    a.start()
    expect(a.workers).toHaveLength(0)
    expect(a.events).toEqual([{ type: 'original', reason: 'WebGPU is unavailable in this browser.' }])
    expect(a.canvas.hidden).toBe(true)
    a.c.destroy()
    const b = rig()
    b.start()
    const pic = b.picture(2, 3)
    b.workers[0]!.onerror()
    expect(pic.close).toHaveBeenCalledOnce()
    expect(b.canvas.hidden).toBe(true)
    expect(b.events[0]?.type).toBe('original')
    b.c.destroy()
  })

  it('explains a missing decoder separately from a missing worker or display surface', () => {
    for (const key of ['VideoDecoder', 'OffscreenCanvas', 'Worker']) {
      const r = rig()
      vi.stubGlobal(key, undefined)
      r.start()
      expect(r.events).toEqual([{
        type: 'original', reason: key === 'VideoDecoder'
          ? 'WebCodecs video decoding is unavailable. This browser needs the optional decoder.'
          : 'This browser cannot render video on a worker canvas.',
      }])
      expect(r.canvas.hidden).toBe(true)
      expect(r.workers).toHaveLength(0)
      r.c.destroy()
    }
  })

  it('closes the stream on a media error and waits for a fresh init', () => {
    const r = rig()
    r.start()
    const first = r.workers[0]!
    const late = r.picture(1, 2)
    r.video.dispatchEvent(new Event('error'))
    expect(first.terminate).toHaveBeenCalledOnce()
    expect(late.close).toHaveBeenCalledOnce()
    r.c.onOutput({ type: 'run', from: 5, pts: 0 })
    expect(r.workers).toHaveLength(1)
    r.start()
    expect(r.workers).toHaveLength(2)
    r.c.destroy()
  })

  it('does not resume after a protected source has been identified, even on a new init', () => {
    const r = rig()
    r.start()
    r.video.dispatchEvent(new Event('encrypted'))
    r.start()
    expect(r.workers).toHaveLength(1)
    expect(r.events).toEqual([{ type: 'original', reason: expect.stringContaining('Protected') }])
    expect(r.canvas.hidden).toBe(true)
    r.c.destroy()
  })

  it('changes the playback buffer without flushing pictures, decisions, mode or the worker', () => {
    expect(CADENCE_BUFFER_MS).toEqual({ min: 100, default: 300, max: 1000 })
    const r = rig()
    r.start()
    expect(r.c.stats().bufferMs).toBe(300)
    r.c.setMode('keep')
    r.enter()
    const plan = { start: 0, end: 2, outputs: 120, heldOutputs: [] }
    r.workers[0]!.onmessage({ data: { type: 'plans', revision: 1, plans: [plan], decisions: [] } })
    const epoch = r.epoch()
    r.c.setBufferMs(1000)
    expect(r.inputs().at(-1)).toMatchObject({ type: 'clock', bufferMs: 1000, epoch, joined: 0, revision: 1 })
    const pictures = Array.from({ length: 60 }, (_, i) => r.picture(0.02 + i / 60, 0.02 + (i + 1) / 60))
    r.c.setBufferMs(100)
    const count = r.inputs().length
    r.c.setBufferMs(100)
    expect(r.inputs()).toHaveLength(count)
    expect(r.inputs().at(-1)).toMatchObject({ type: 'clock', bufferMs: 100, epoch, joined: 0, revision: 1 })
    expect(r.c.stats()).toMatchObject({ mode: 'keep', visible: true, queued: 60, expired: 0, discarded: 0, bufferMs: 100 })
    expect(r.c.plans()).toEqual([plan])
    for (const [i, picture] of pictures.entries()) {
      r.tick(0.021 + i / 60, 21 + i * 1000 / 60)
      expect(r.receive).toHaveBeenLastCalledWith(picture)
    }
    expect(r.workers).toHaveLength(1)
    expect(r.c.stats()).toMatchObject({ queued: 0, shown: 61, expired: 0, discarded: 0 })
    r.c.setMode({ edge: 'keep' })
    r.start()
    expect(r.inputs().at(-1)).toMatchObject({ type: 'clock', bufferMs: 100 })
    r.c.destroy()
  })

  it('exports a frozen rate list, validates every request and sends a change only once', () => {
    expect(CADENCE_PICTURE_RATES).toEqual([30, 36, 40, 48, 60, 120])
    expect(Object.isFrozen(CADENCE_PICTURE_RATES)).toBe(true)
    const r = rig()
    expect(r.c.stats().pictureRate).toBe(60)
    r.c.setPictureRate(48)
    r.start()
    expect(r.inputs()[0]).toMatchObject({ type: 'start', pictureRate: 48 })
    for (const rate of CADENCE_PICTURE_RATES) {
      const length = r.inputs().length
      r.c.setPictureRate(rate)
      r.c.setPictureRate(rate)
      expect(r.inputs().slice(length)).toEqual([{ type: 'picture-rate', pictureRate: rate }])
      expect(r.c.stats()).toMatchObject({ runs: 1, pictureRate: rate })
    }
    const invalid = [null, '60', {}, true, 0, 29, 36.5, 50, 59.94, 72, 121, Infinity, NaN]
    for (const rate of invalid) {
      expect(() => rig(true, undefined, undefined, rate as never)).toThrow(RangeError)
      expect(() => r.c.setPictureRate(rate as never)).toThrow(RangeError)
    }
    expect(r.c.stats().pictureRate).toBe(120)
    r.c.destroy()
    expect(() => r.c.setPictureRate(undefined as never)).toThrow(RangeError)
    r.c.setPictureRate(30)
    expect(r.c.stats().pictureRate).toBe(120)
  })

  it('keeps queued pictures at their own rate across a live change and starts a fresh run at the requested rate', () => {
    const r = rig(true, 300, true, 120)
    r.start()
    const epoch = r.epoch()
    r.enter()
    expect(r.c.stats().effectivePictureRate).toBe(120)
    const pending = Array.from({ length: 36 }, (_, j) => r.picture(0.02 + j / 120, 0.02 + (j + 1) / 120))
    r.c.setPictureRate(30)
    expect(r.epoch()).toBe(epoch)
    expect(r.c.stats()).toMatchObject({ visible: true, pictureRate: 30, effectivePictureRate: 120, queued: 36, runs: 1 })
    r.tick(0.021, 21)
    expect(r.receive).toHaveBeenCalledWith(pending[0])
    expect(r.c.stats()).toMatchObject({ effectivePictureRate: 120, queued: 35 })
    r.video.dispatchEvent(new Event('seeking'))
    expect(r.c.stats().effectivePictureRate).toBeUndefined()
    for (const image of pending.slice(1)) expect(image.close).toHaveBeenCalledOnce()
    r.picture(0.021, 0.055, { pictureRate: 30 })
    r.video.dispatchEvent(new Event('playing'))
    r.tick(0.021, 22)
    expect(r.c.stats()).toMatchObject({ visible: true, effectivePictureRate: 30 })
    r.c.onOutput({ type: 'run', pts: 0, from: 0 })
    expect(r.inputs()[0]).toMatchObject({ type: 'start', pictureRate: 30 })
    expect(r.c.stats()).toMatchObject({ runs: 2, pictureRate: 30, queued: 0 })
    r.c.destroy()
  })

  it.for([[30, 12], [36, 15], [40, 16], [48, 20], [60, 24], [120, 48]] as const)('makes %i pictures a second when asked, with room for %i of them', ([pictureRate, room]) => {
    const r = rig(true, undefined, undefined, pictureRate)
    r.start()
    expect(r.inputs()[0]).toMatchObject({ type: 'start', ...(pictureRate !== 60 && { pictureRate }) })
    for (let i = 0; i <= room; i++) r.picture(i / pictureRate, (i + 1) / pictureRate)
    expect(r.c.stats()).toMatchObject({ pictureRate, received: room + 1, queued: room, expired: 1 })
    r.c.destroy()
    expect(rig().c.stats().pictureRate).toBe(60)
    for (const other of [24, 90, 240, '120', null]) expect(() => rig(true, undefined, undefined, other as never)).toThrow(RangeError)
  })

  it('validates the initial and live buffer target before changing the queue', () => {
    const r = rig(true, 451)
    r.start()
    r.enter()
    expect(r.inputs().at(-1)).toMatchObject({ type: 'clock', bufferMs: 451 })
    const before = r.inputs().length
    for (const ms of [NaN, Infinity, -1, 0, 99, 1000.1, 1001, 229.5]) {
      expect(() => r.c.setBufferMs(ms)).toThrow(RangeError)
    }
    expect(r.c.stats()).toMatchObject({ visible: true, bufferMs: 451 })
    expect(r.inputs()).toHaveLength(before)
    r.c.destroy()
    r.c.setBufferMs(300)
    expect(r.c.stats().bufferMs).toBe(451)
    expect(() => rig(true, 50)).toThrow(RangeError)
  })

  it('exports frozen motion blur choices, switches live without flushing, and rejects invalid inputs with RangeError', () => {
    expect(CADENCE_MOTION_BLURS).toEqual(['off', 'light', 'sphinx30'])
    expect(Object.isFrozen(CADENCE_MOTION_BLURS)).toBe(true)
    const r = rig()
    r.start()
    expect(r.c.stats().motionBlur).toBe('off')
    expect(r.inputs().at(-1)).toMatchObject({ type: 'clock', motionBlur: 'off' })
    r.enter()
    const queued = [r.picture(0.02, 0.04), r.picture(0.04, 0.06)], epoch = r.epoch()
    r.c.setMotionBlur('light')
    expect(r.inputs().at(-1)).toMatchObject({ type: 'clock', motionBlur: 'light', epoch, joined: 0, revision: 0 })
    const sent = r.inputs().length
    r.c.setMotionBlur('light')
    for (const value of [0, 0.5, 1, NaN, Infinity, '', 'film', 'LIGHT', 'sphinx', null, undefined, {}]) {
      expect(() => r.c.setMotionBlur(value as never)).toThrow(RangeError)
    }
    expect(r.inputs()).toHaveLength(sent)
    r.c.setMotionBlur('sphinx30')
    expect(r.inputs().at(-1)).toMatchObject({ type: 'clock', motionBlur: 'sphinx30', epoch, joined: 0, revision: 0 })
    for (const [i, picture] of queued.entries()) {
      r.tick(0.021 + i / 50, 21 + 20 * i)
      expect(r.receive).toHaveBeenLastCalledWith(picture)
    }
    expect(r.c.stats()).toMatchObject({ motionBlur: 'sphinx30', runs: 1, shown: 3, expired: 0, discarded: 0 })
    r.c.destroy()
    r.c.setMotionBlur('off')
    expect(r.c.stats().motionBlur).toBe('sphinx30')
    expect(() => r.c.setMotionBlur('bad' as never)).toThrow(RangeError)
    expect(rig(true, undefined, undefined, undefined, 'light').c.stats().motionBlur).toBe('light')
    expect(rig(true, undefined, undefined, undefined, 'sphinx30').c.stats().motionBlur).toBe('sphinx30')
    for (const bad of [0, 0.5, 'film', null]) expect(() => rig(true, undefined, undefined, undefined, bad as never)).toThrow(RangeError)
  })

  it('accounts for late arrivals, queue limits and interrupted pictures separately', () => {
    const r = rig()
    r.start()
    r.tick(1)
    const late = r.picture(0.8, 1)
    expect(late.close).toHaveBeenCalledOnce()
    for (let i = 0; i < 24; i++) r.picture(i + 1, i + 2)
    const excess = r.picture(25, 26)
    expect(excess.close).toHaveBeenCalledOnce()
    r.tick(1.01)
    expect(r.c.stats()).toMatchObject({ received: 26, expired: 2, shown: 1, queued: 23, discarded: 0 })
    r.video.paused = true
    r.video.dispatchEvent(new Event('pause'))
    expect(r.c.stats()).toMatchObject({ queued: 0, discarded: 23 })
    r.c.destroy()
  })

  it('compares with the original without losing the active analysis or exchanging stale pictures', () => {
    const r = rig()
    r.start()
    const old = r.epoch()
    r.picture(0, 0.03)
    r.tick(0)
    expect(r.canvas.hidden).toBe(false)
    r.c.setMode('original')
    expect(r.canvas.hidden).toBe(true)
    expect(r.picture(0, 0.03, { epoch: old }).close).toHaveBeenCalledOnce()
    expect(r.inputs().at(-1)).toMatchObject({ type: 'clock', mode: 'original' })
    r.c.onOutput({ type: 'fragment', data: Uint8Array.of(42).buffer })
    r.c.setMode('strict')
    const epoch = r.epoch()
    expect(epoch).toBeGreaterThan(old)
    r.c.setMode('strict')
    expect(r.epoch()).toBe(epoch)
    r.picture(0.02, 0.04)
    r.tick(0.03)
    expect(r.c.stats()).toMatchObject({ mode: 'strict', runs: 1, fragments: 1, shown: 2, visible: true })
    r.c.destroy()
    r.c.setMode('auto')
    expect(r.tick(1)).toBe(false)
  })

  it('tears down even if the presentation context was lost', () => {
    const r = rig()
    r.start()
    r.receive.mockImplementation(() => { throw new Error('Lost') })
    expect(() => r.c.destroy()).not.toThrow()
    expect(r.workers[0]!.terminate).toHaveBeenCalledOnce()
    expect(r.tick(1)).toBe(false)
  })

  it('keeps the current plans separate from the original decisions and rejects stale revisions', () => {
    const r = rig()
    r.start()
    const send = (revision: number) => r.workers[0]!.onmessage({ data: {
      type: 'plans', revision, plans: [{ start: 1, end: 2, outputs: 60, heldOutputs: [12] }],
      decisions: [{ start: 1, end: 2, converted: true, reason: 'moved', independentPercent: 2.18 }],
    } })
    send(0)
    expect(r.c.plans()).toHaveLength(1)
    expect(r.c.decisions()[0]?.independentPercent).toBe(2.18)
    expect(Object.isFrozen(r.c.decisions()[0])).toBe(true)
    const current = r.epoch()
    const mode = { edge: 'shot' as const, edgeDepth: 4 }
    r.c.setMode(mode)
    mode.edgeDepth = 32
    expect(r.c.stats().mode).toEqual({ edge: 'shot', edgeDepth: 4 })
    expect(r.epoch()).toBeGreaterThan(current)
    expect(r.c.plans()).toEqual([])
    expect(r.inputs().at(-1)).toMatchObject({ type: 'clock', mode: { edge: 'shot', edgeDepth: 4 }, revision: 1 })
    send(0)
    expect(r.c.plans()).toEqual([])
    expect(r.c.decisions()).toEqual([])
    send(1)
    const selected = r.epoch()
    r.c.setMode({ edgeDepth: 4, edge: 'shot' })
    expect(r.epoch()).toBe(selected)
    expect(r.c.plans()[0]?.heldOutputs).toEqual([12])
    expect(r.c.decisions()[0]?.converted).toBe(true)
    expect(r.events).toEqual([])
    r.c.onOutput({ type: 'run', from: 30, pts: -10 })
    send(1)
    expect(r.c.plans()).toEqual([])
    expect(r.c.decisions()).toEqual([])
    r.c.destroy()
  })

  it('sends each tolerance to the live worker and accepts both endpoints', () => {
    const r = rig()
    r.start()
    for (const key of ['heldPercent', 'frameErrorPercent', 'shotErrorPercent', 'reversedPercent', 'independentPercent']) {
      for (const value of [0, 3.125, 100]) {
        const mode = { [key]: value, dragEverywhere: value > 0 }
        r.c.setMode(mode)
        expect(r.inputs().at(-1)).toMatchObject({ type: 'clock', mode })
      }
      for (const value of [NaN, Infinity, -1, 101, '3', null]) {
        expect(() => r.c.setMode({ [key]: value })).toThrow(key)
      }
    }
    r.c.destroy()
  })

  it('rejects invalid playback settings before disturbing a playing video', () => {
    const r = rig()
    r.start()
    r.picture(0, 0.1)
    r.tick(0.04)
    const epoch = r.epoch()
    for (const mode of [null, [], 'all', { tear: 'keep' }, { edge: 'discard' }, { edgeDepth: 0 }, { edgeDepth: 33 },
      { edgeDepth: 1.5 }, { fallback: 'no' }, { edgeDepth: NaN }, { heldShare: 0.1 }, { dragEverywhere: 1 }]) {
      expect(() => r.c.setMode(mode as never)).toThrow()
    }
    expect(r.epoch()).toBe(epoch)
    expect(r.c.stats()).toMatchObject({ visible: true, mode: 'auto' })
    r.c.destroy()
  })

  it('counts shots, approvals and holds as running totals of shot events across runs', () => {
    const r = rig()
    r.start()
    const shot: Output = { type: 'shot', start: 1, end: 2, converted: true, reason: 'moved', outputs: 5, held: 1, heldOutputs: [2] }
    r.workers[0]!.onmessage({ data: shot })
    // After a backward seek a fresh run judges the same buffered shot again. The README says it counts again.
    r.c.onOutput({ type: 'run', from: 0.5, pts: -10 })
    expect(r.workers).toHaveLength(2)
    r.workers[1]!.onmessage({ data: shot })
    expect(r.events.filter((e) => e.type === 'shot')).toHaveLength(2)
    expect(r.c.stats()).toMatchObject({ runs: 2, shots: 2, approved: 2, held: 2 })
    r.c.destroy()
  })

  it('gives the host none of the stage tap\'s diagnostics', () => {
    const r = rig()
    r.start()
    r.workers[0]!.onmessage({ data: { type: 'diagnostic-stage', seq: 1, stage: 'shot', hash: 'h', text: '{}', at: 0 } })
    r.workers[0]!.onmessage({ data: { type: 'diagnostic-submit', seq: 1, after: 1, at: 0, where: 'card', kind: 'vote', size: {}, ms: 1, clock: 'gpu' } })
    expect(r.events).toEqual([])
    r.c.destroy()
  })

  it('still rejects invalid targets and options after destroy, and ignores valid ones', () => {
    const r = rig()
    r.start()
    const { bufferMs } = r.c.stats()
    r.c.destroy()
    const sent = r.inputs().length
    expect(() => r.c.setBufferMs(50)).toThrow(RangeError)
    expect(() => r.c.setMode({ edgeDepth: 0 })).toThrow(RangeError)
    r.c.setBufferMs(500)
    r.c.setMode('keep')
    expect(r.c.stats()).toMatchObject({ bufferMs, mode: 'auto' })
    expect(r.inputs()).toHaveLength(sent)
  })
})

it('acknowledges declined grey colour samples and resets their time for a new run', () => {
  const r = rig()
  vi.stubGlobal('OffscreenCanvas', function () {
    return { getContext: () => ({ drawImage() {}, getImageData: () => ({ data: new Uint8ClampedArray(48) }) }) }
  })
  r.start()
  for (const time of [1, 2, 3]) {
    r.workers[0]!.onmessage({ data: {
      type: 'swatch', time, depth: 8, width: 12, height: 1, neutral: true,
      codes: Uint16Array.from(Array.from({ length: 12 }, (_, i) => [i, 60 + i * 10, 128, 128]).flat()),
    } })
    if (time < 3) expect(r.present(time, time * 1000)).toBe(true)
  }
  r.video.dispatchEvent(new Event('canplay'))
  expect(r.inputs().at(-1)).toMatchObject({ type: 'clock', sampledThrough: 3, measuringColour: false })
  r.c.onOutput({ type: 'run', from: 0, pts: -10 })
  const latest = r.inputs().at(-1)
  expect(latest?.type === 'clock' && latest.sampledThrough).toBeUndefined()
  r.c.destroy()
})
