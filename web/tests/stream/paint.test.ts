import type { Gpu } from '../../src/device.ts'

import { afterEach, describe, expect, it, vi } from 'vite-plus/test'
import { setImmediate as nextTurn } from 'node:timers/promises'
import { FAR, MOST_STEPS, sphinxWeight } from '../../src/render/host.ts'
import { directDrawer, drawer, engine, LAYERS, smearer } from '../../src/render/index.ts'
import { checkSlide, I420_BYTES, readerLife } from '../../src/source/decode.ts'
import { BT709, units16 } from '../../src/source/host.ts'
import { i420Layout } from '../../src/source/size.ts'
import { firstReusable, paintOn, requiredRange } from '../../src/stream/paint.ts'
import { planeWindow } from '../../src/stream/planes.ts'
import { outputSpan, pieceAt } from '../../src/stream/pieces.ts'
import { stepAt, timeOf } from '../../src/record/timeline.ts'
import { thinned, type PlaybackShot } from '../../src/stream/selection.ts'
import { UnverifiedPictures } from '../../src/stream/unverified.ts'
import { append, MAX_BYTES, windowOf } from '../../src/stream/window.ts'
import { planWords, recorder } from '../render/recorder.ts'

afterEach(() => vi.unstubAllGlobals())

const recordingDisplay = (events: string[] = [], transfers: number[] = [], targets: number[] = []) => {
  const r = recorder(), { device } = r
  const encoder = device.createCommandEncoder
  const pass = { setPipeline() {}, setBindGroup() {}, draw() { events.push('draw') }, end() {} }
  device.createCommandEncoder = () => ({ ...encoder(), beginRenderPass: () => pass })
  r.g.device.createRenderPipelineAsync = async () => ({ getBindGroupLayout: vi.fn() }) as unknown as GPURenderPipeline
  r.g.device.createSampler = () => ({}) as GPUSampler
  // As in Firefox, so that no look for finished work takes one of the answers a test holds back.
  vi.stubGlobal('navigator', { userAgent: 'Firefox/161.0', gpu: { getPreferredCanvasFormat: () => 'bgra8unorm' } })
  let canvases = 0
  vi.stubGlobal('OffscreenCanvas', function () {
    const slot = canvases++
    return {
      getContext: () => ({ configure() {}, unconfigure() {}, getCurrentTexture: () => { targets.push(slot); return { createView: vi.fn() } } }),
      transferToImageBitmap: () => { transfers.push(slot); events.push('transfer') },
    }
  })
  return r
}

/** A camera that moves a pixel to the left every frame, or two at every second one, so that whole drawings are moved too. */
const pan = (count: number, step = 1) => Float64Array.from(Array.from({ length: count }, (_, n) => [1, 0, n - n % step, 0, 1, 0, 0, 0, 1]).flat())
/** A camera that moves a pixel to the left every frame, or `step` of them. */
const moving = (count: number, step = 1) => Float64Array.from(Array.from({ length: count }, (_, n) => [1, 0, step * n, 0, 1, 0, 0, 0, 1]).flat())
/** How many of the drawings written to the card keep a thin strip of their own at a side (tests/render/calls.test.ts). */
const ownSides = (words: Uint32Array[]) => words.filter((w) => (w[8 + 11]! & 15) > 0).length

/** A display, 1080p unless told otherwise, of a made-up shot of 24 drawings: how it was drawn is counted, not looked at. */
const open = async (more: Partial<NonNullable<PlaybackShot['moved']>> = {},
  { width = 1920, fast = false, drawing, ...span }: { width?: number, fast?: boolean, drawing?: () => boolean } & Partial<Pick<PlaybackShot, 'frames' | 'first' | 'outputs' | 'sourceHolds' | 'step' | 'continues' | 'continuation' | 'previousStep' | 'nextStep' | 'pendingTail'>> = {}) => {
  const events: string[] = []
  const { g, device, calls, made } = recordingDisplay(events)
  const config = { codec: 'avc1', codedWidth: width, codedHeight: 1080 }
  const s = windowOf({ id: 1, timescale: 90000, config, lengthSize: 4, defaults: { duration: 0, size: 0, flags: 0 } }, 0)
  append(s, Array.from({ length: 24 }, (_, n) => ({ time: n / 24, data: Uint8Array.of(n), key: !n })), true)
  const picture = new Uint8Array(width * 1080 * 3 / 2)
  const { untilClosed, abort } = readerLife()
  s.planes = () => ({
    untilClosed, close: abort,
    range: async (a, b, take) => {
      for (let i = a; i <= b; i++) await take(i, picture, BT709, { native: true, format: 'I420', matrix: 'bt709' })
      return { verdict: 'frames', rejected: [], failed: [], passes: 1, flushed: [] }
    },
  })
  const painter = await paintOn(g, { width, height: 1080 }, undefined, false, fast, undefined, drawing)
  const pan = (await painter.begin(s, {
    frames: [0, 23], first: 0, outputs: 60, sourceHolds: new Set(more.held?.map((h) => h.k)), ...span, verdict: 'moved',
    moved: { tau: 0.01, lead: 0, tracks: [{ model: 'identity', size: [1080, 1920], support: 1, frames: 24 }], ...more },
  }))!
  const prepared = (entry = 'prepare') => {
    const id = calls.find((c) => c.includes(` ${entry} layout `))!.split(' ')[1]
    return calls.filter((c) => c === `  setPipeline ${id}`).length
  }
  return { g, device, calls, events, made, painter, pan, prepared }
}

const packedLayers = (calls: string[]) => {
  const layers = new Map<string, number>()
  const groups = new Map<string, number>()
  const written: number[] = []
  for (const line of calls) {
    const view = /^createView (#\d+) of #\d+ (.+)/.exec(line)
    if (view && view[2] !== 'undefined') {
      const { dimension, baseArrayLayer, arrayLayerCount } = JSON.parse(view[2]!)
      if (dimension === '2d' && arrayLayerCount === 1) layers.set(view[1]!, baseArrayLayer)
    }
    const group = /^createBindGroup (#\d+) layout #\d+ 0:buffer #\d+ 1:(#\d+)$/.exec(line)
    if (group && layers.has(group[2]!)) groups.set(group[1]!, layers.get(group[2]!)!)
    const binding = /^  setBindGroup 0 (#\d+)$/.exec(line)
    if (binding && groups.has(binding[1]!)) written.push(groups.get(binding[1]!)!)
  }
  return { written, views: layers.size, bindings: groups.size }
}

describe('the frames for a checked output', () => {
  it('reads the exact lookahead for a fresh pan and advances it by one picture at a time', () => {
    let through = -1
    for (let n = 0; n < 101; n++) {
      const got = requiredRange(n, 101, through)
      if (through === 100) {
        expect(got).toBeUndefined()
        continue
      }
      expect(got).toEqual({ first: through + 1, last: n + FAR })
      through = got!.last
      expect(requiredRange(n, 101, through)).toBeUndefined()
    }
    expect(through).toBe(100)
  })

  it('fills the lookback after a jump and stops at the last required picture', () => {
    expect(requiredRange(87, 120, 30)).toEqual({ first: 87 - FAR, last: 87 + FAR })
    expect(requiredRange(117, 120, 99)).toEqual({ first: 117 - FAR, last: 119 })
  })

  it.for([LAYERS, 2 * FAR + 1])('can restart only with a complete lookback in the %i-layer ring', (layers) => {
    const store = new Int32Array(layers).fill(-1)
    expect(firstReusable(store, -1)).toBe(0)
    for (let n = 0; n < 128; n++) {
      store[n % layers] = n
      expect(firstReusable(store, n)).toBe(n < layers ? 0 : n + 1 - layers + FAR)
    }
    for (let n = 138; n <= 147; n++) store[n % layers] = n
    expect(firstReusable(store, 147)).toBe(138 + FAR)
  })

  it('every restart at or past the limit can complete by reading new pictures only forwards', () => {
    for (const count of [22, 33, 83, 180, 360]) {
      const store = new Int32Array(LAYERS).fill(-1)
      let through = -1
      for (let n = 0; n < count; n += n % 2 === 0 ? 3 : 51) {
        const next = requiredRange(n, count, through)
        if (next) {
          for (let i = next.first; i <= next.last; i++) store[i % LAYERS] = i
          through = next.last
        }
        const first = firstReusable(store, through)
        for (let r = first; r < count; r++) {
          const loaded = store.slice()
          const more = requiredRange(r, count, through)
          if (more) {
            expect(more.first).toBeGreaterThan(through)
            for (let i = more.first; i <= more.last; i++) loaded[i % LAYERS] = i
          }
          for (let i = Math.max(0, r - FAR); i <= Math.min(count - 1, r + FAR); i++) {
            if (loaded[i % LAYERS] !== i) throw new Error(`missing ${i} restarting at ${r} after ${n}`)
          }
        }
      }
    }
  })

  it.for(['display', 'close', 'error', 'sd'])('waits once for a single upload and draw before %s', async (end) => {
    const events: string[] = []
    const { g, device, made } = recordingDisplay(events)
    const size = end === 'sd' ? { width: 640, height: 480 } : { width: 1920, height: 1080 }
    const config = { codec: 'avc1', codedWidth: size.width, codedHeight: size.height }
    const s = windowOf({ id: 1, timescale: 90000, config, lengthSize: 4, defaults: { duration: 0, size: 0, flags: 0 } }, 0)
    append(s, Array.from({ length: 24 }, (_, n) => ({ time: n / 24, data: Uint8Array.of(n), key: !n })), true)
    const bytes = new Uint8Array(size.width * size.height * 3 / 2)
    const { untilClosed, abort } = readerLife()
    s.planes = () => ({
      untilClosed, close: abort,
      range: async (a, b, take) => {
        events.push(`${a}-${b}`)
        const fail = a === 17
        if (!fail) for (let i = a; i <= b; i++) await take(i, bytes, BT709, { native: true, format: 'I420', matrix: 'bt709' })
        return { verdict: fail ? 'refused' : 'frames', rejected: [], failed: fail ? [a] : [], passes: 1, flushed: [] }
      },
    })
    const painter = await paintOn(g, size)
    try {
      const pan = (await painter.begin(s, {
        frames: [0, 23], first: 0, outputs: 60, verdict: 'moved',
        moved: { tau: 0.01, lead: 0, tracks: [{ model: 'identity', size: [1080, 1920], support: 1, frames: 24 }] },
      }))!
      device.queue.onSubmittedWorkDone = async () => { events.push('wait') }
      await pan.prime(0)
      await pan.prime(2)
      // the first preparation also draws once, unseen
      expect(events.splice(0)).toEqual(['0-12', 'wait', 'draw', 'wait', '13-13', 'wait'])
      const fence = Promise.withResolvers<undefined>()
      const started = Promise.withResolvers<void>()
      device.queue.onSubmittedWorkDone = () => {
        events.push('wait')
        started.resolve()
        return fence.promise
      }
      const first = pan.draw(5)
      await started.promise
      const pending = events.slice()
      if (end === 'close') pan.close()
      if (end === 'error') fence.reject(new Error('device failed'))
      else fence.resolve(undefined)
      if (end === 'error') await expect(first).rejects.toThrow('device failed')
      else await first
      expect(pending).toEqual(['14-14', 'draw', 'wait'])
      if (end === 'display' || end === 'sd') {
        expect(events.splice(0)).toEqual([...pending, 'transfer'])
        await pan.draw(6)
        expect(events.splice(0)).toEqual(['draw', 'wait', 'transfer'])
        await pan.draw(10)
        expect(events.splice(0)).toEqual(['15-16', 'wait', 'draw', 'wait', 'transfer'])
        // A refused read has its own type, so the session leaves only this shot original.
        const refused = pan.draw(12)
        await expect(refused).rejects.toThrow('verify')
        await expect(refused).rejects.toBeInstanceOf(UnverifiedPictures)
        expect(events).toEqual(['17-17', 'wait'])
      } else expect(events).toEqual(pending)
    } finally { painter.destroy() }
    expect(made.every((x) => x.destroyed)).toBe(true)
  })

  it.for(['worker', 'fallback', 'jump'])('starts the portable display reader only for the missing prefix (%s)', async (mode) => {
    const { g } = recordingDisplay()
    const size = { width: 640, height: 480 }
    const config = { codec: 'avc1', codedWidth: size.width, codedHeight: size.height }
    const s = windowOf({ id: 1, timescale: 90000, config, lengthSize: 4, defaults: { duration: 0, size: 0, flags: 0 } }, 0)
    append(s, Array.from({ length: 24 }, (_, n) => ({ time: n / 24, data: Uint8Array.of(n), key: !n })), true)
    const bytes = new Uint8Array(size.width * size.height * 3 / 2)
    const cache = planeWindow(bytes.length, bytes.length * 20)
    for (let n = 0; n < 24; n++) cache.put(n, bytes.fill(n))
    const saved = cache.take(0, 23, true)!
    const requests: number[][] = []
    const terminate = vi.fn()
    const spawn = vi.fn(() => {
      if (mode === 'fallback') throw new Error('unavailable')
      const worker = {
        terminate, onmessage: (_e: unknown) => {},
        postMessage: (m: { type: string, first: number, last: number }) => {
          if (m.type !== 'decode') return
          requests.push([m.first, m.last])
          for (let n = m.first; n <= m.last; n++) worker.onmessage({ data: { type: 'frame', n, data: bytes.slice().fill(n) } })
        },
      }
      return worker as unknown as Worker
    })
    const calls: number[][] = []
    s.planes = () => {
      const { untilClosed, abort } = readerLife()
      return {
        untilClosed, close: abort,
        range: async (a, b, take) => {
          calls.push([a, b])
          for (let n = a; n <= b; n++) await take(n, bytes.fill(n), BT709, { native: true, format: 'I420', matrix: 'bt709' })
          return { verdict: 'frames', rejected: [], failed: [], passes: 1, flushed: [] }
        },
      }
    }
    const painter = await paintOn(g, size, spawn)
    try {
      const pan = (await painter.begin(s, {
        frames: [0, 23], first: 0, outputs: 60, verdict: 'moved',
        moved: { tau: 0.01, lead: 0, tracks: [{ model: 'identity', size: [1080, 1920], support: 1, frames: 24 }] },
      }, saved.pictures))!
      expect(spawn).not.toHaveBeenCalled()
      await pan.prime(mode === 'jump' ? 55 : 0)
      expect(spawn).toHaveBeenCalledTimes(mode === 'jump' ? 0 : 1)
      expect(requests).toEqual(mode === 'worker' ? [[0, 8]] : [])
      expect(calls).toEqual(mode === 'fallback' ? [[0, 8]] : [])
      expect(terminate).toHaveBeenCalledTimes(mode === 'worker' ? 1 : 0)
    } finally {
      painter.destroy()
      saved.release()
    }
  })

  it.for(['whole', 'cross', 'join'])('prepares a retained picture during the current large draw (%s)', async (mode) => {
    const events: string[] = [], transfers: number[] = []
    const { g, device } = recordingDisplay(events, transfers)
    const size = { width: 2048, height: 1080 }
    const config = { codec: 'avc1', codedWidth: 640, codedHeight: 360, displayAspectWidth: size.width, displayAspectHeight: size.height }
    const s = windowOf({ id: 1, timescale: 90000, config, lengthSize: 4, defaults: { duration: 0, size: 0, flags: 0 } }, 0)
    const count = mode === 'join' ? 48 : 24
    append(s, Array.from({ length: count }, (_, n) => ({ time: n / 24, data: Uint8Array.of(n), key: !n })), true)
    const bytes = new Uint8Array(640 * 360 * 3 / 2)
    const slots = mode === 'join' ? 40 : mode === 'cross' ? 14 : 32
    const cache = planeWindow(bytes.length, bytes.length * slots)
    for (let n = 0; n < count; n++) cache.put(n, bytes.fill(n))
    const saved = cache.take(0, count - 1, true)!
    const requests: number[][] = []
    s.planes = () => {
      const { untilClosed, abort } = readerLife()
      return {
        untilClosed, close: abort,
        range: async (a, b, take) => {
          requests.push([a, b])
          for (let n = a; n <= b; n++) await take(n, bytes.fill(n), BT709, { native: true, format: 'I420', matrix: 'bt709' })
          return { verdict: 'frames', rejected: [], failed: [], passes: 1, flushed: [] }
        },
      }
    }
    const painter = await paintOn(g, size)
    const first = Promise.withResolvers<undefined>(), second = Promise.withResolvers<undefined>()
    try {
      const k = mode === 'join' ? 76 : 1
      const pan = (await painter.begin(s, {
        frames: [0, count - 1], first: 0, outputs: count * 5 / 2, verdict: 'moved',
        moved: { tau: 0.01, lead: 0, tracks: [{ model: 'identity', size: [1080, 1920], support: 1, frames: count }],
          held: [{ k: k + 2, t: (k + 2) * 0.4, why: 'edge' }] },
      }, saved.pictures))!
      await pan.prime(k)
      events.length = 0
      let waits = 0
      device.queue.onSubmittedWorkDone = () => ++waits === 1 ? first.promise : second.promise
      const current = pan.draw(k)
      await nextTurn()
      expect(events).toEqual(['draw', 'draw'])
      expect(transfers).toEqual([])
      first.resolve(undefined)
      expect(await current).toMatchObject({ frame: mode === 'join' ? 30 : 0 })
      expect(transfers).toEqual([0])
      second.resolve(undefined)
      expect(await pan.draw(k + 1)).toMatchObject({ frame: mode === 'join' ? 31 : 1 })
      expect(events).toEqual(['draw', 'draw', 'transfer', 'transfer'])
      expect(transfers).toEqual([0, 1])
      expect(requests).toEqual(mode === 'cross' ? [[0, 12]] : [])
    } finally {
      first.resolve(undefined)
      second.resolve(undefined)
      painter.destroy()
      saved.release()
    }
  })

  it.for(['pair', 'skip', 'colour', 'shutter', 'resume', 'choice', 'close', 'error', 'buffered', 'refused'] as const)(
    'queues a second large pose without transferring it early (%s)', async (action) => {
      const events: string[] = [], transfers: number[] = []
      const { g, device, made } = recordingDisplay(events, transfers)
      const size = { width: 2048, height: 1080 }
      const config = { codec: 'avc1', codedWidth: size.width, codedHeight: size.height }
      const s = windowOf({ id: 1, timescale: 90000, config, lengthSize: 4, defaults: { duration: 0, size: 0, flags: 0 } }, 0)
      append(s, Array.from({ length: 24 }, (_, n) => ({ time: n / 24, data: Uint8Array.of(n), key: !n })), true)
      const bytes = new Uint8Array(size.width * size.height * 3 / 2)
      const { untilClosed, abort } = readerLife()
      const buffered = vi.fn((n: number) => (action === 'buffered' || action === 'refused') && n === 13)
      s.planes = () => ({
        untilClosed, close: abort, buffered,
        range: async (a, b, take) => {
          events.push(`${a}-${b}`)
          if (action === 'refused' && a === 13) return { verdict: 'refused', rejected: [], failed: [a], passes: 1, flushed: [] }
          for (let i = a; i <= b; i++) await take(i, bytes, BT709, { native: true, format: 'I420', matrix: 'bt709' })
          return { verdict: 'frames', rejected: [], failed: [], passes: 1, flushed: [] }
        },
      })
      const painter = await paintOn(g, size)
      try {
        const matrices = Float64Array.from(Array.from({ length: 24 }, (_, n) => [1, 0, n * 6, 0, 1, 0, 0, 0, 1]).flat())
        const shot: PlaybackShot = {
          frames: [0, 23], first: 0, outputs: 60, verdict: 'moved',
          moved: { tau: 0.01, lead: 0, tracks: [{ model: 'translation', size: [1080, 1920], matrices, support: 1, frames: 24 }],
            held: [{ k: 1, t: 0.4, why: 'unverified camera motion' }, { k: 3, t: 1.2, why: 'edge' }] },
          sourceHolds: new Set([1]),
        }
        const pan = (await painter.begin(s, shot))!
        await pan.prime(0)
        events.length = 0
        const first = Promise.withResolvers<undefined>(), second = Promise.withResolvers<undefined>()
        let waits = 0
        device.queue.onSubmittedWorkDone = () => ++waits === 1 ? first.promise : second.promise
        const drawing = pan.draw(0, 'bt709', action === 'shutter' ? 'light' : 'off')
        await nextTurn()
        expect(events).toEqual(action === 'shutter' ? ['draw'] : ['draw', 'draw'])
        expect(transfers).toEqual([])
        if (action === 'close') pan.close()
        first.resolve(undefined)
        if (action === 'close') {
          expect(await drawing).toBeUndefined()
          second.resolve(undefined)
          expect(transfers).toEqual([])
          return
        }
        expect(await drawing).toMatchObject({ frame: 0, unmoved: true })
        expect(transfers).toEqual([0])
        if (action === 'resume') expect(pan.resume({ ...shot, sourceHolds: new Set() })).toBe(0)
        if (action === 'choice') expect(pan.resume({ ...shot, moved: { ...shot.moved!, held: [] }, sourceHolds: undefined })).toBe(0)
        events.length = 0
        const next = pan.draw(action === 'skip' ? 2 : 1, action === 'colour' ? 'bt601' : 'bt709')
        if (action === 'refused') {
          const refused = expect(next).rejects.toBeInstanceOf(UnverifiedPictures)
          second.resolve(undefined)
          await refused
          expect(transfers).toEqual([0])
          return
        }
        await nextTurn()
        expect(transfers).toEqual([0])
        if (action === 'error') {
          second.reject(new Error('lost device'))
          await expect(next).rejects.toThrow('lost device')
          expect(transfers).toEqual([0])
          return
        }
        second.resolve(undefined)
        if (action === 'resume') {
          expect(await next).toBeUndefined()
          expect(transfers).toEqual([0])
        } else if (action === 'choice') {
          expect(await next).toMatchObject({ frame: 0, unmoved: false })
          expect(events).toEqual(['draw', 'transfer'])
        } else if (action === 'skip') {
          expect(await next).toMatchObject({ frame: 1, unmoved: false })
          expect(events).toEqual(['13-13', 'draw', 'transfer'])
        } else if (action === 'buffered') {
          expect(await next).toMatchObject({ frame: 0, sourceOnly: true, unmoved: true })
          expect(buffered).toHaveBeenCalledWith(13)
          expect(events.splice(0)).toEqual(['13-13', 'draw', 'transfer'])
          expect(await pan.draw(2)).toMatchObject({ frame: 1, unmoved: false })
          expect(events).toEqual(['transfer'])
          expect(transfers).toEqual([0, 1, 0])
        } else {
          expect(await next).toMatchObject({ frame: 0, sourceOnly: true, unmoved: true })
          expect(events).toEqual(action === 'colour' || action === 'shutter' ? ['draw', 'transfer'] : ['transfer'])
          if (action === 'pair') expect(transfers).toEqual([0, 1])
        }
      } finally { painter.destroy() }
      expect(made.every((b) => b.destroyed)).toBe(true)
    })

  it.for([
    { size: { width: 1920, height: 1080 }, coded: 1080, depth: 8, cells: '960x540', row: 7680, bytes: 132_710_400 },
    { size: { width: 1920, height: 1080 }, coded: 1080, depth: 10, cells: '960x540', row: 7680, bytes: 132_710_400 },
    { size: { width: 1279, height: 719 }, coded: 719, depth: 8, cells: '640x360', row: 5120, bytes: 58_982_400 },
    { size: { width: 720, height: 540 }, coded: 480, depth: 8, cells: '360x270', row: 3072, bytes: 24_883_200 },
    { size: { width: 720, height: 540 }, coded: 480, depth: 10, cells: '360x270', row: 3072, bytes: 24_883_200 },
  ] as const)('stores 32 drawings of $size.width by $size.height at $depth bits as 2 by 2 cells', async ({ size, coded, depth, cells, row, bytes }) => {
    const { g, calls, made } = recordingDisplay()
    const { width, height } = size
    const config = { codec: 'avc1', codedWidth: width, codedHeight: coded, displayAspectWidth: width, displayAspectHeight: height }
    const s = windowOf({ id: 1, timescale: 90000, config, depth, lengthSize: 4, defaults: { duration: 0, size: 0, flags: 0 } }, 0)
    append(s, Array.from({ length: 24 }, (_, n) => ({ time: n / 24, data: Uint8Array.of(n), key: !n })), true)
    const picture = new Uint8Array(i420Layout({ width, height: coded }, depth).bytes)
    const { untilClosed, abort } = readerLife()
    s.planes = () => ({
      untilClosed, close: abort,
      range: async (a, b, take) => {
        for (let i = a; i <= b; i++) await take(i, picture, BT709, { native: true, format: 'I420', matrix: 'bt709', depth })
        return { verdict: 'frames', rejected: [], failed: [], passes: 1, flushed: [] }
      },
    })
    const painter = await paintOn(g, size)
    try {
      expect(made.filter((m) => m.kind === 'texture').map((m) => m.bytes)).toEqual([bytes])
      expect(calls.find((c) => c.startsWith('createTexture'))).toContain(` ${cells}x${LAYERS} rg32uint `)
      expect(calls.find((c) => c.includes(' prepare layout '))).toContain('"PACKED_420":1')
      const pan = (await painter.begin(s, {
        frames: [0, 23], first: 0, outputs: 60, verdict: 'moved',
        moved: { tau: 0.01, lead: 0, tracks: [{ model: 'identity', size: [1080, 1920], support: 1, frames: 24 }] },
      }))!
      expect(calls.filter((c) => /^createComputePipelineAsync #\d+ I420/.test(c))).toEqual([expect.stringContaining(' pack420 ')])
      await pan.prime(0)
      expect(calls.some((c) => c.startsWith('copyBufferToTexture'))).toBe(false)
      expect(made.some((m) => m.kind === 'buffer' && m.bytes === row * Math.ceil(height / 2))).toBe(false)
      expect(packedLayers(calls).written).toEqual(Array.from({ length: FAR + 1 }, (_, n) => n))
    } finally { painter.destroy() }
    expect(made.every((x) => x.destroyed)).toBe(true)
  })

  it.for(['canvas', 'history', 'abort'])('settles a failed display immediately even if a sibling is still compiling (%s)', async stage => {
    const { g, made, calls } = recordingDisplay()
    const owner = new AbortController(), resume = Promise.withResolvers<void>()
    const failure = new Error('failed display program'), rejected = vi.fn()
    const render = g.device.createRenderPipelineAsync.bind(g.device)
    const compute = g.device.createComputePipelineAsync.bind(g.device)
    using canvas = vi.spyOn(g.device, 'createRenderPipelineAsync').mockImplementationOnce(async d => {
      if (stage === 'canvas') throw failure
      await resume.promise
      return render(d)
    })
    using history = vi.spyOn(g.device, 'createComputePipelineAsync').mockImplementationOnce(async d => {
      if (stage === 'history') throw failure
      await resume.promise
      return compute(d)
    })
    const work = paintOn(g, undefined, undefined, false, true, owner.signal).then(p => p.destroy(), rejected)
    let at = 0
    try {
      await nextTurn()
      expect(canvas).toHaveBeenCalled()
      expect(history).toHaveBeenCalled()
      if (stage === 'abort') owner.abort()
      await nextTurn()
      expect(rejected).toHaveBeenCalledExactlyOnceWith(stage === 'abort' ? owner.signal.reason : failure)
      expect(made.filter(b => !b.destroyed)).toEqual([])
      at = calls.length
    } finally {
      resume.resolve()
      await work
    }
    await nextTurn()
    expect(calls.slice(at).filter(c => /^(createBuffer|createTexture|writeBuffer|submit) /.test(c))).toEqual([])
    expect(made.filter(b => !b.destroyed)).toEqual([])
  })

  it.for(['canvas', 'history'])('abandons a fast display during %s compilation without allocating late resources', async stage => {
    const { g, made, calls } = recordingDisplay()
    const owner = new AbortController(), resume = Promise.withResolvers<void>()
    const paused = vi.fn()
    const render = g.device.createRenderPipelineAsync.bind(g.device)
    const compute = g.device.createComputePipelineAsync.bind(g.device)
    using _render = vi.spyOn(g.device, 'createRenderPipelineAsync').mockImplementationOnce(async d => {
      if (stage === 'canvas') { paused(); await resume.promise }
      return render(d)
    })
    using _compute = vi.spyOn(g.device, 'createComputePipelineAsync').mockImplementationOnce(async d => {
      if (stage === 'history') { paused(); await resume.promise }
      return compute(d)
    })
    const job = Promise.allSettled([paintOn(g, undefined, undefined, false, true, owner.signal)])
    try { await vi.waitFor(() => expect(paused).toHaveBeenCalledOnce()) }
    finally { owner.abort(); resume.resolve() }
    const at = calls.length
    const [result] = await job
    if (result.status === 'fulfilled') result.value.destroy()
    expect(calls.slice(at).filter(c => /^(createBuffer|createTexture|writeBuffer|submit) /.test(c))).toEqual([])
    expect(result).toMatchObject({ status: 'rejected', reason: { name: 'AbortError' } })
    expect(made.filter(b => !b.destroyed)).toEqual([])
  })

  it('retires a display reader during setup without allocating its resize buffers later', async () => {
    const { g, made } = recordingDisplay()
    const config = { codec: 'avc1', codedWidth: 720, codedHeight: 480 }
    const s = windowOf({ id: 1, timescale: 90000, config, lengthSize: 4, defaults: { duration: 0, size: 0, flags: 0 } }, 0)
    append(s, [{ time: 0, data: Uint8Array.of(0), key: true }], true)
    const close = vi.fn(), range = vi.fn()
    s.planes = () => ({ close, range, untilClosed: p => p })
    const painter = await paintOn(g, { width: 720, height: 540 })
    const compile = g.device.createComputePipelineAsync.bind(g.device)
    const resume = Promise.withResolvers<void>()
    using delayed = vi.spyOn(g.device, 'createComputePipelineAsync').mockImplementationOnce(async d => {
      await resume.promise
      return compile(d)
    })
    const result = Promise.allSettled([painter.begin(s, {
      frames: [0, 0], first: 0, outputs: 1, verdict: 'moved',
      moved: { tau: 0.01, lead: 0, tracks: [{ model: 'identity', size: [1080, 1920], support: 1, frames: 1 }] },
    })])
    try { await vi.waitFor(() => expect(delayed).toHaveBeenCalled()) }
    finally { painter.destroy(); resume.resolve() }
    const before = made.length
    const [outcome] = await result
    expect(made).toHaveLength(before)
    expect(outcome).toMatchObject({ status: 'rejected', reason: { name: 'AbortError' } })
    expect(close).toHaveBeenCalledOnce()
    expect(range).not.toHaveBeenCalled()
    expect(made.every(b => b.destroyed)).toBe(true)
  })

  it.for([true, false])('makes only the canvas passes for playback and keeps all diagnostic outputs, display first %s', async (first) => {
    const { g, calls, made } = recordingDisplay()
    const labels = () => calls.filter((c) => c.startsWith('createComputePipelineAsync ')).map((c) => c.split(' ')[2])
    const common = ['prepare', 'rows', 'columns', 'zoom', 'clearTally', 'clearRefused', 'need', 'judge', 'fill', 'borderA', 'borderB', 'compare', 'label', 'keep']
    const all = [...common, 'codes', 'repeated', 'u16s', 'u16s:repeat']
    const compact = common.filter(name => name !== 'clearRefused')
    expect(compact).toHaveLength(13)
    expect(all).toHaveLength(18)
    for (const display of [first, !first]) {
      const before = labels().length
      for (let i = 0; i < 2; i++) {
        const e = display ? await paintOn(g) : await engine(g, 'i420', units16(), 2)
        e.destroy()
        expect(labels().slice(before)).toEqual(display ? compact : all)
      }
    }
    expect(made.every((b) => b.destroyed)).toBe(true)
  })

  describe('the unseen first draw of a display', () => {
    it('leaves its drawing ready for the first output, and every other drawing is prepared once', async () => {
      const { painter, pan, prepared } = await open()
      try {
        await pan.prime(0)
        expect(prepared()).toBe(1)
        // outputs 0 and 1 show drawing 0, output 2 drawing 1 and output 5 drawing 2
        for (const [k, count] of [[0, 1], [1, 1], [2, 2], [5, 3]] as const) {
          await pan.draw(k)
          expect(prepared(), `output ${k}`).toBe(count)
        }
      } finally { painter.destroy() }
    })

    it.for([1, 6])('omits border candidates only if every exposed side keeps its edge at speed %i', async (speed) => {
      const matrices = pan(24).map((v, i) => i % 9 === 2 ? v * speed : i % 9 === 5 ? Math.floor(i / 9) : v)
      const { device, painter, pan: shown } = await open({ tracks: [{ model: 'translation', size: [1080, 1920], matrices, support: 1, frames: 24 }] })
      const words = planWords(device)
      try {
        await shown.prime(0)
        await shown.draw(1)
        const plans = words.filter(w => w[5] === 2)
        expect(plans).toHaveLength(2)
        expect(ownSides(plans)).toBe(2)
        for (const plan of plans) expect(plan[4]! > 0).toBe(speed === 6)
      } finally { painter.destroy() }
    })

    it('marks a graphic that keeps its place in every drawing it prepares, and mends the outputs between them', async () => {
      const matrices = Float64Array.from(Array.from({ length: 24 }, (_, n) => [1, 0, 3 * n, 0, 1, 0, 0, 0, 1]).flat())
      // Output 2 is held: a copy of the source picture. Output 3 still needs the marks of their drawing.
      const { painter, pan, prepared } = await open({ zone: new Uint32Array(256), held: [{ k: 2, t: 0.8, why: 'made up' }],
        tracks: [{ model: 'translation', size: [1080, 1920], matrices, support: 1, frames: 24 }] })
      try {
        await pan.prime(0)
        expect(['prepare', 'compare', 'label', 'keep'].map(prepared)).toEqual([1, 1, 1, 1])
        await pan.draw(0)
        await pan.draw(2)
        expect(['prepare', 'compare', 'label', 'keep'].map(prepared)).toEqual([2, 2, 2, 1])
        await pan.draw(3)
        expect(['prepare', 'compare', 'label', 'keep'].map(prepared)).toEqual([2, 2, 2, 2])
      } finally { painter.destroy() }
    })

    it('is waited for, and its error ends the preparation', async () => {
      const { device, events, painter, pan } = await open()
      const fence = Promise.withResolvers<undefined>()
      device.queue.onSubmittedWorkDone = () => events.includes('draw') ? fence.promise : Promise.resolve(undefined)
      const done = vi.fn()
      const primed = pan.prime(0).finally(done)
      const failed = expect(primed).rejects.toThrow('device failed')
      while (!events.includes('draw')) await nextTurn()
      await nextTurn()
      expect(done).not.toHaveBeenCalled()
      fence.reject(new Error('device failed'))
      await failed
      expect(events).not.toContain('transfer')
      painter.destroy()
    })
  })

  const shifted = () => [{ model: 'translation' as const, size: [1080, 1920] as [number, number], matrices: moving(24, 12), support: 1, frames: 24 }]

  it.for([30, 36, 40, 48] as const)('uses a checked adjacent section to cover a shutter at %i fps', async (rate) => {
    const step = stepAt(rate)
    const k = rate / 2
    const begin = rate === 48 ? 0 : k
    const span = { step, first: begin, outputs: rate === 48 ? k + 1 : 12 }
    for (const linked of [true, false]) {
      const join = !linked ? {} : rate === 48 ? { continues: 0.55, nextStep: 12 } : { continuation: { notBefore: 0 }, previousStep: 11 }
      const { pan: shown, painter } = await open({ tracks: shifted() }, { ...span, ...join })
      try {
        expect((await shown.draw(k, 'bt709', 'sphinx30'))?.blurred).toBe(linked)
      } finally { painter.destroy() }
    }
  })

  it.for(['light', 'sphinx30'] as const)('keeps a whole fault and the last stationary poses sharp with %s', async (blur) => {
    const { pan: shown, painter } = await open({ tracks: shifted(), held: [{ k: 5, t: 2, why: 'unverified drawing' }] })
    try {
      expect((await shown.draw(4, 'bt709', blur))?.blurred).toBe(true)
      expect((await shown.draw(5, 'bt709', blur))?.blurred).toBe(false)
      expect((await shown.draw(59, 'bt709', blur))?.blurred).toBe(false)
    } finally { painter.destroy() }
  })

  it.for([false, true])('draws a fresh sharp whole instant after a blurred lookahead, fast %s', async (fast) => {
    const rate = fast ? 120 : 60
    const { pan: shown, painter } = await open({ tracks: shifted() }, { fast, width: fast ? 1920 : 2048, step: stepAt(rate), outputs: rate })
    try {
      expect((await shown.draw(4, 'bt709', 'light'))?.blurred).toBe(true)
      expect((await shown.draw(5, 'bt709', 'off'))?.blurred).toBe(false)
    } finally { painter.destroy() }
  })

  it('rechecks the support of a pre-drawn smear after the grid loses every intermediate pose', async () => {
    const tracks = shifted()
    const held = [12, 14].map((k) => ({ k, t: k / 5, why: 'disputed edge' }))
    const { pan: shown, painter } = await open({ tracks, held }, { fast: true, step: stepAt(120), outputs: 120 })
    try {
      expect((await shown.draw(9, 'bt709', 'light'))?.blurred).toBe(true)
      const selection: PlaybackShot = {
        frames: [0, 23], first: 0, outputs: 60, step: stepAt(60), verdict: 'moved', sourceHolds: new Set([6, 7]),
        moved: { tracks, lead: 0, tau: 0.01, held: held.map((h) => ({ ...h, k: h.k / 2 })) },
      }
      expect(shown.resume(selection, true)).toBe(0)
      expect((await shown.draw(5, 'bt709', 'light'))?.blurred).toBe(false)
      expect((await shown.draw(6, 'bt709', 'light'))?.blurred).toBe(false)
    } finally { painter.destroy() }
  })

  it('allocates no images on a failed blur compile, retries it and reuses the programs on the same device', async () => {
    const { g, made } = recordingDisplay()
    const source = g.device.createBuffer({ size: 16, usage: 128 })
    const start = made.length
    const pipelines = vi.spyOn(g.device, 'createRenderPipelineAsync').mockRejectedValueOnce(new Error('compile failed'))
    const make = () => smearer(g, { width: 64, height: 48 }, source)
    try {
      await expect(make()).rejects.toThrow('compile failed')
      expect(made.slice(start)).toEqual([])
      const first = await make()
      first.destroy()
      const count = pipelines.mock.calls.length
      const next = await make()
      next.destroy()
      expect(pipelines).toHaveBeenCalledTimes(count)
    } finally { source.destroy() }
    expect(made.every((b) => b.destroyed)).toBe(true)
  })

  it('creates no extra pipelines, buffers or textures on default off, and smears only when enabled and moving', async () => {
    const matrices = Float64Array.from(Array.from({ length: 24 }, (_, n) => [1, 0, 12 * n, 0, 1, 0, 0, 0, 1]).flat())
    const { calls, events, made, painter, pan } = await open({ held: [{ k: 6, t: 2.4, why: 'made up' }],
      tracks: [{ model: 'translation', size: [1080, 1920], matrices, support: 1, frames: 24 }] })
    const textures = () => made.filter((m) => m.kind === 'texture').length
    const wayBuffers = () => made.filter((m) => m.kind === 'buffer' && m.bytes === 16 + 48 * MOST_STEPS).length
    const smearShaders = () => calls.filter((c) => c.includes(' smear.wgsl ')).length
    const passes = async (k: number, blur?: 'off' | 'light' | 'sphinx30') => {
      events.length = 0
      expect(await pan.draw(k, 'bt709', blur)).toBeDefined()
      return events.filter((e) => e === 'draw').length
    }
    try {
      for (const [k, blur] of [[1], [2, 'off'], [3, 'off']] as const) expect(await passes(k, blur), `output ${k}`).toBe(1)
      expect(textures()).toBe(1)
      expect(wayBuffers()).toBe(0)
      expect(smearShaders()).toBe(0)
      for (const [k, blur] of [[4, 'light'], [5, 'light'], [6, 'light'], [7, 'sphinx30'], [8, 'off'], [9, 'sphinx30']] as const) {
        expect(await passes(k, blur), `output ${k}`).toBe(blur === 'off' ? 1 : 2)
      }
      expect(textures()).toBe(2)
      expect(wayBuffers()).toBe(1)
      expect(smearShaders()).toBe(1)
    } finally { painter.destroy() }
    expect(made.every((x) => x.destroyed)).toBe(true)
  })

  it.for([undefined, new Uint32Array(256)])('smears a held picture with precomputed weights, and marks a graphic that keeps its place', async (zone) => {
    const matrices = Float64Array.from(Array.from({ length: 24 }, (_, n) => [1, 0, 12 * n, 0, 1, 0, 0, 0, 1]).flat())
    const { device, events, painter, pan } = await open({ ...(zone && { zone }), held: [{ k: 6, t: 2.4, why: 'made up' }],
      tracks: [{ model: 'translation', size: [1080, 1920], matrices, support: 1, frames: 24 }] })
    const ways: Float32Array[] = []
    const write = device.queue.writeBuffer
    device.queue.writeBuffer = (b, at, data, offset, size) => {
      if ((b as GPUBuffer).size === 16 + 48 * MOST_STEPS && data instanceof Float32Array) {
        ways.push(data.slice(offset ?? 0, (offset ?? 0) + (size ?? data.length)))
      }
      write(b, at, data, offset, size)
    }
    try {
      await pan.draw(5, 'bt709', 'light')
      await pan.draw(6, 'bt709', 'light')
      await pan.draw(7, 'bt709', 'sphinx30')
    } finally { painter.destroy() }
    // each picture, its marks where there is a graphic, and its smear
    expect(events.filter((e) => e === 'draw')).toHaveLength(zone ? 9 : 6)
    expect(ways).toHaveLength(3)
    expect(ways.map((words) => [...new Uint32Array(words.buffer, 0, 3)])).toEqual([
      [6, 1920, zone ? 1 : 0], [6, 1920, zone ? 16 : 0], [18, 1920, zone ? 1 : 0],
    ])
    // Only plain translations without stationary graphics have an unchecked interior.
    expect(ways.map((words) => new Uint32Array(words.buffer)[3])).toEqual(zone ? [0, 0, 0] : [2, 2, 5])
    // Light row-major dx in base+2 and flat weight 1 in base+3
    for (const words of ways.slice(0, 2)) {
      [1.25, 0.75, 0.25, -0.25, -0.75, -1.25].forEach((x, k) => {
        expect(words[4 + 12 * k + 2]).toBeCloseTo(x, 5)
        expect(words[4 + 12 * k + 3]).toBe(1)
      })
    }
    // Sphinx30 precomputed bell weights in base+3
    for (let k = 0; k < 18; k++) {
      expect(ways[2]![4 + 12 * k + 3]).toBeCloseTo(sphinxWeight((k + 0.5) / 18), 6)
    }
  })

  // Outputs 6 and 7 lie between drawings 2 and 3, 11 and 12 between 4 and 5. A piece can begin and end with one between two.
  it.for([
    { name: 'both pictures between two drawings under sphinx30', held: [6, 7, 11], blur: 'sphinx30' as const, sharp: [5, 6, 7, 8] },
    { name: 'both pictures between two drawings under light', held: [6, 7, 11], blur: 'light' as const, sharp: [5, 6, 7] },
    { name: 'held outside sourceHolds still keeps adjacent drawings sharp', held: [6, 7], sourceHolds: new Set<number>(), blur: 'sphinx30' as const, sharp: [5, 8], skip: [6, 7] },
    { name: 'the only one before the first drawing and the only one after the last', held: [0, 49], blur: 'sphinx30' as const, sharp: [0, 1, 48, 49], piece: true },
  ])('smears no picture on a way that was refused: $name', async ({ held, sourceHolds, blur, sharp, piece, skip }) => {
    const count = piece ? 20 : 24, first = piece ? 4 : 0
    const { events, painter, pan: shown } = await open({ held: held.map((k) => ({ k, t: timeOf(first + k, [2, 5]) - (piece ? 2 : 0), why: 'dragged' })),
      tracks: [{ model: 'translation', size: [1080, 1920], matrices: moving(count, 6), support: 1, frames: count }] },
    { ...(piece && { frames: [2, 21] as [number, number], first, outputs: 50 }), ...(sourceHolds && { sourceHolds }) })
    const still = []
    try {
      for (const k of piece ? [0, 1, 2, 47, 48, 49] : [3, 4, 5, 6, 7, 8, 9, 10, 11, 12]) {
        if (skip?.includes(k)) continue
        events.length = 0
        expect(await shown.draw(first + k, 'bt709', blur)).toBeDefined()
        if (events.filter((e) => e === 'draw').length === 1) still.push(k)
      }
    } finally { painter.destroy() }
    expect(still).toEqual(sharp)
  })

  it.for([true, false])('never relies on the last drawing before it is confirmed, pending %s', async (pending) => {
    const { painter, pan: shown } = await open({
      held: [{ k: 51, t: 20.4, why: 'edge' }],
      tracks: [{ model: 'translation', size: [1080, 1920], matrices: moving(24, 4), support: 1, frames: 24 }],
    }, { pendingTail: pending ? 52 : undefined })
    try {
      expect((await shown.draw(50, 'bt709', 'light'))?.blurred).toBe(!pending)
    } finally { painter.destroy() }
  })

  it('skips the cold draw when the shot ends during supply, leaving warm-up for the next valid request', async () => {
    let active = true
    const { pan: shown, painter, events } = await open({}, { drawing: () => active })
    try {
      const reading = shown.prime(0)
      active = false
      await reading
      expect(events).toEqual([])
      active = true
      await shown.prime(0)
      expect(events).toEqual(['draw'])
    } finally { painter.destroy() }
  })

  it('transfers a sharp first picture without waiting for speculative blur compilation', async () => {
    const { g, events, painter, pan: shown } = await open({
      tracks: [{ model: 'translation', size: [1080, 1920], matrices: moving(24, 4), support: 1, frames: 24 }],
    }, { width: 2048 })
    const making = Promise.withResolvers<GPURenderPipeline>()
    vi.spyOn(g.device, 'createRenderPipelineAsync').mockReturnValue(making.promise)
    const drawing = shown.draw(0, 'bt709', 'light')
    try {
      await nextTurn()
      expect(events).toContain('transfer')
    } finally {
      making.resolve({ getBindGroupLayout: vi.fn() } as unknown as GPURenderPipeline)
      await drawing
      painter.destroy()
    }
  })

  it.for([{ width: 1920, end: 'display' }, { width: 2048, end: 'shot' }, { width: 1920, end: 'request' }] as const)(
    'leaves nothing behind when the $end ends during blur compilation', async ({ width, end }) => {
      let active = true
      const { g, events, made, painter, pan: shown } = await open({ tracks: [{ model: 'translation', size: [1080, 1920], matrices: moving(24, 4), support: 1, frames: 24 }] }, { width, drawing: () => active })
      const making = Promise.withResolvers<GPURenderPipeline>()
      vi.spyOn(g.device, 'createRenderPipelineAsync').mockReturnValue(making.promise)
      const drawing = shown.draw(4, 'bt709', 'light')
      await nextTurn()
      const before = made.length
      if (end === 'shot') shown.close()
      else if (end === 'request') active = false
      else painter.destroy()
      making.resolve({ getBindGroupLayout: vi.fn() } as unknown as GPURenderPipeline)
      expect(await drawing).toBeUndefined()
      expect(events.filter((e) => e === 'draw')).toHaveLength(0)
      expect(made).toHaveLength(before)
      if (end !== 'display') painter.destroy()
      expect(made.every((x) => x.destroyed)).toBe(true)
    })

  // At 30, 36, 40 and 48 pictures a second the output after a whole drawing is of the next one.
  it.for([[60, -1, 1], [60, 0, 1], [60, 0, 2], [30, 0, 1], [36, 0, 1], [40, 0, 1], [48, 0, 1]] as const)(
    'primes motion without sending a picture, at %i a second and %i outputs from a whole drawing, on a track stepping every %i frames', async ([rate, from, on]) => {
    const step = stepAt(rate), k = rate + from
    const events: string[] = []
    const { g, device, made } = recordingDisplay(events)
    const size = { width: 640, height: 360 }
    const config = { codec: 'avc1', codedWidth: size.width, codedHeight: size.height }
    const s = windowOf({ id: 1, timescale: 90000, config, lengthSize: 4, defaults: { duration: 0, size: 0, flags: 0 } }, 0)
    append(s, Array.from({ length: 72 }, (_, n) => ({ time: n / 24, data: Uint8Array.of(n), key: n % 24 === 0 })), true)
    const bytes = new Uint8Array(size.width * size.height * 3 / 2)
    const { untilClosed, abort } = readerLife(), read: number[] = []
    s.planes = () => ({
      untilClosed, close: abort,
      range: async (a, b, take) => {
        read.push(b - a)
        for (let i = a; i <= b; i++) await take(i, bytes, BT709, { native: true, format: 'I420', matrix: 'bt709' })
        return { verdict: 'frames', rejected: [], failed: [], passes: 1, flushed: [] }
      },
    })
    const painter = await paintOn(g, size)
    try {
      const matrices = Float64Array.from(Array.from({ length: 24 }, (_, n) => [1, 0, 6 * Math.floor(n / on), 0, 1, 0, 0, 0, 1]).flat())
      // Drawing 24 is output `rate`.
      const span = outputSpan([24, 47], 0, false, step), next = rate + 1, t = next * step[0] / step[1] - 24
      const pan = (await painter.begin(s, {
        frames: [24, 47], ...span, step, verdict: 'moved',
        moved: { tau: 0.01, lead: 0, tracks: [{ model: 'translation', size: [1080, 1920], matrices, support: 1, frames: 24 }],
          held: [{ k: next - span.first, t, why: 'unverified camera motion' }] },
        sourceHolds: new Set([next - span.first]),
      }))!
      const words = planWords(device)
      const axes = () => words.filter((w) => w.byteLength >= 176 && w.byteLength <= 12272).map((w) => w[6]! & 6)
      await pan.prime(k)
      expect(axes()).toEqual([2])
      expect(events).toEqual(['draw'])
      // A track stepping on twos passes the first drawing at t = 0.5, so even t = 0 needs a warp.
      expect(await pan.draw(k)).toMatchObject({ frame: 24, unmoved: !from && on === 1 })
      expect(events).toEqual(['draw', 'draw', 'transfer'])
      expect(read).toEqual([FAR])
      // The next output has a fractional pose. A source copy must bypass the warp.
      words.length = 0
      expect(await pan.draw(next)).toMatchObject({ frame: 24 + Math.floor(t + 0.5), sourceOnly: true })
      expect(axes()).toEqual([0])
      expect(events.slice(-2)).toEqual(['draw', 'transfer'])
    } finally { painter.destroy() }
    expect(made.every((b) => b.destroyed)).toBe(true)
  })

  it.for([
    { rate: 36, pieces: false, most: 1 }, { rate: 48, pieces: false, most: 1 }, { rate: 60, pieces: false, most: 1 },
    { rate: 120, pieces: false, most: 5 }, { rate: 120, pieces: true, most: 5 },
  ] as const)('has $most pictures on their way at $rate a second and draws each once, late ones too (a section: $pieces)', async ({ rate, pieces, most }) => {
    const events: string[] = [], transfers: number[] = []
    const { g, device, made } = recordingDisplay(events, transfers)
    const size = { width: 320, height: 240 }
    const config = { codec: 'avc1', codedWidth: size.width, codedHeight: size.height }
    const s = windowOf({ id: 1, timescale: 90000, config, lengthSize: 4, defaults: { duration: 0, size: 0, flags: 0 } }, 0, undefined, rate)
    append(s, Array.from({ length: 30 }, (_, n) => ({ time: n / 24, data: Uint8Array.of(n), key: !n })), true)
    const bytes = new Uint8Array(size.width * size.height * 3 / 2)
    const { untilClosed, abort } = readerLife()
    s.planes = () => ({
      untilClosed, close: abort, buffered: () => true,
      range: async (a, b, take) => {
        for (let i = a; i <= b; i++) await take(i, bytes, BT709, { native: true, format: 'I420', matrix: 'bt709' })
        return { verdict: 'frames', rejected: [], failed: [], passes: 1, flushed: [] }
      },
    })
    const painter = await paintOn(g, size, undefined, false, rate === 120)
    try {
      const step = stepAt(s.pictureRate), { first, outputs } = outputSpan([0, 23], 0, false, step)
      const shown = (await painter.begin(s, {
        frames: [0, 23], first, outputs, step, verdict: 'moved',
        moved: { tau: 0.01, lead: 0, tracks: [{ model: 'translation', size: [1080, 1920], matrices: pan(24), support: 1, frames: 24 }],
          held: [{ k: 8, t: 1.6, why: 'edge' }] },
      }, undefined, pieces))!
      await shown.prime(0)
      events.length = 0
      let waiting = 0, together = 0
      device.queue.onSubmittedWorkDone = async () => {
        together = Math.max(together, ++waiting)
        await nextTurn()
        waiting--
      }
      // The held output is never asked for. From the 20th on every seventh comes too late and is left out.
      const drawn = Array.from({ length: outputs }, (_, i) => first + i).filter((_, i) => i !== 8 && (i < 20 || i % 7))
      for (const [i, k] of drawn.entries()) {
        expect((await shown.draw(k))?.frame, `output ${k}`).toBe(Math.floor(k * step[0] / step[1] + 0.5))
        expect(transfers).toHaveLength(i + 1)
        if (i === 19) expect(together).toBe(most)
      }
      expect(waiting).toBe(0)
      expect(events.filter((e) => e === 'draw')).toHaveLength(most === 1 ? drawn.length : outputs - 1)
    } finally { painter.destroy() }
    expect(made.every((x) => x.destroyed)).toBe(true)
  })

  it.for([
    { size: { width: 320, height: 240 }, asked: 120, from: 33, next: 17, used: 2, again: 0 },
    // A large picture has no layer beside the 25 that a drawing needs. The last one ahead took that of drawing 8, which 20 needs.
    { size: { width: 2048, height: 1080 }, asked: 120, from: 100, next: 50, used: 2, again: 21 },
    // The one on its way stands at drawing 12, as output 15 of 30 a second does, but on the other canvas.
    { size: { width: 2048, height: 1080 }, asked: 40, from: 20, next: 15, used: 0, again: 0 },
  ] as const)('goes on with fewer pictures than $asked from output $from, with $used that were on their way, $size.width wide', async ({ size, asked, from, next, used, again }) => {
    const events: string[] = [], transfers: number[] = [], targets: number[] = []
    const { g, made } = recordingDisplay(events, transfers, targets)
    const config = { codec: 'avc1', codedWidth: size.width, codedHeight: size.height }
    const s = windowOf({ id: 1, timescale: 90000, config, lengthSize: 4, defaults: { duration: 0, size: 0, flags: 0 } }, 0)
    const start = asked === 40 ? 240 : 0
    append(s, Array.from({ length: 40 }, (_, n) => ({ time: (start + n) / 24, data: Uint8Array.of(n), key: !n })), true)
    const bytes = new Uint8Array(size.width * size.height * 3 / 2)
    const { untilClosed, abort } = readerLife()
    s.planes = () => ({
      untilClosed, close: abort, buffered: () => true,
      range: async (a, b, take) => {
        for (let i = a; i <= b; i++) await take(i, bytes, BT709, { native: true, format: 'I420', matrix: 'bt709' })
        return { verdict: 'frames', rejected: [], failed: [], passes: 1, flushed: [] }
      },
    })
    const step = stepAt(120), [p, q] = stepAt(asked), canvases = asked === 120 ? 5 : 2
    const painter = await paintOn(g, size, undefined, false, asked === 120)
    try {
      const checked: PlaybackShot = {
        frames: [0, 39], ...outputSpan([0, 39], start, false, step), step, verdict: 'moved',
        moved: { tau: 0.01, lead: 0, tracks: [{ model: 'translation', size: [1080, 1920], matrices: pan(40, 2), support: 1, frames: 40 }] },
      }
      const all = thinned(checked, [p, q]), fewer = thinned(checked, [p + 1, q])
      const shown = (await painter.begin(s, all))!
      for (let k = 0; k < from; k++) expect((await shown.draw(all.first + k))?.frame).toBe(Math.floor(k * p / q + 0.5))
      expect(targets).toEqual(Array.from({ length: from + canvases - 1 }, (_, k) => k % canvases))
      expect(shown.resume({ ...fewer, moved: { ...fewer.moved!, tracks: [...fewer.moved!.tracks] } }, true)).toBeUndefined()
      expect(shown.resume(fewer, true)).toBe(again)
      transfers.length = targets.length = 0
      for (let k = next; k < fewer.outputs; k++) expect((await shown.draw(fewer.first + k))?.frame).toBe(Math.floor(k * (p + 1) / q + 0.5))
      // Each leaves the canvas it was drawn on, those on their way before the change.
      expect(transfers).toEqual(Array.from({ length: fewer.outputs - next }, (_, i) => (asked === 120 ? 2 * (next + i) : i) % canvases))
      expect(targets).toEqual(transfers.slice(used))
    } finally { painter.destroy() }
    expect(made.every((x) => x.destroyed)).toBe(true)
  })

  it.for([false, true])('reopens a section reader after trimming inside its open HEVC group (evict %s)', async evict => {
    const { g, made } = recordingDisplay()
    const size = { width: 320, height: 240 }
    const config = { codec: 'hev1.1.6.L90.90', codedWidth: size.width, codedHeight: size.height }
    const s = windowOf({ id: 1, timescale: 90000, config, lengthSize: 4, defaults: { duration: 0, size: 0, flags: 0 } }, 0)
    append(s, Array.from({ length: 433 }, (_, i) => {
      const n = [8, 6, 7][i - 6] ?? i
      return { time: n / 24, data: Uint8Array.of(n), key: n === 0 || n === 8 || n === 432, open: n === 8 }
    }))
    const bytes = new Uint8Array(size.width * size.height * 3 / 2)
    const opened: number[] = [], slides: number[] = []
    s.planes = feed => {
      const { untilClosed, abort } = readerLife()
      opened.push(feed.stamps![0]!)
      return {
        untilClosed, close: abort,
        slide: (more, removed) => {
          slides.push(removed)
          checkSlide(feed, more, removed, 120)
        },
        range: async (a, b, take) => {
          for (let i = a; i <= b; i++) await take(i, bytes, BT709, { native: true, format: 'I420', matrix: 'bt709' })
          return { verdict: 'frames', rejected: [], failed: [], flushed: [], passes: 1 }
        },
      }
    }
    const shot = (index: number): PlaybackShot => {
      const { frames, core } = pieceAt(8, index, 411, 'cut')!
      const count = frames[1] - frames[0] + 1, step = stepAt(60)
      return { frames, ...outputSpan(core, 0, false, step), step, verdict: 'moved',
        moved: { tau: 0.01, lead: 0, tracks: [{ model: 'translation', size: [1080, 1920], matrices: pan(count), support: 1, frames: count }] } }
    }
    const painter = await paintOn(g, size)
    try {
      const first = shot(0), second = shot(1)
      const shown = (await painter.begin(s, first, undefined, true))!
      await shown.prime(first.first + first.outputs - 1)
      if (evict) append(s, [{ time: 433 / 24, key: false, data: new Uint8Array(MAX_BYTES - 432) }])
      expect(shown.follow(second)).toBe(!evict)
      const next = evict ? (await painter.begin(s, second, undefined, true))! : shown
      expect((await next.draw(second.first))?.frame).toBe(128)
      expect(slides).toEqual(evict ? [] : [0])
      expect(opened).toEqual(Array(evict ? 2 : 1).fill(Math.round(8e6 / 24)))
    } finally { painter.destroy() }
    expect(made.every(x => x.destroyed)).toBe(true)
  })

  it.for([[60, 60, 60, 60], [36, 36, 36, 36], [48, 48, 48, 48], [120, 120, 120, 120], [120, 60, 120, 30]] as const)(
    'reads each drawing once as the decoder and texture ring cross three joins, at %i, %i, %i and %i pictures a second', async (rates) => {
    const { g, device, made, calls } = recordingDisplay()
    const size = { width: 320, height: 240 }
    const config = { codec: 'avc1', codedWidth: size.width, codedHeight: size.height }
    const s = windowOf({ id: 1, timescale: 90000, config, lengthSize: 4, defaults: { duration: 0, size: 0, flags: 0 } }, 0)
    append(s, Array.from({ length: 432 }, (_, n) => ({ time: n / 24, data: Uint8Array.of(n), key: n % 48 === 0 })), true)
    const bytes = new Uint8Array(size.width * size.height * 3 / 2)
    const { untilClosed, abort } = readerLife()
    let base = 0
    const read: number[] = []
    const bases: number[] = []
    s.planes = () => ({
      untilClosed, close: abort,
      slide: (more, removed) => {
        base += removed
        bases.push(base)
        expect(more.stamps?.[0]).toBe(Math.round(base * 1e6 / 24))
      },
      range: async (a, b, take) => {
        for (let i = a; i <= b; i++) {
          read.push(base + i)
          await take(i, bytes, BT709, { native: true, format: 'I420', matrix: 'bt709' })
        }
        return { verdict: 'frames', rejected: [], failed: [], passes: 1, flushed: [] }
      },
    })
    const shot = (index: number): PlaybackShot => {
      const { frames, core } = pieceAt(13, index, 396, 'cut')!
      const count = frames[1] - frames[0] + 1, step = stepAt(rates[index]!)
      return { frames, ...outputSpan(core, 0, false, step), step, verdict: 'moved',
        moved: { tau: 0.01, lead: 0, tracks: [{ model: 'translation', size: [1080, 1920], matrices: pan(count), support: 1, frames: count }] } }
    }
    const words = planWords(device)
    const painter = await paintOn(g, size, undefined, false, rates[0] === 120)
    try {
      const shown = (await painter.begin(s, shot(0), undefined, true))!
      expect(shown.follow(shot(2))).toBe(false)
      for (let i = 0; i < 4; i++) {
        const part = shot(i)
        if (i) expect(shown.follow(part)).toBe(true)
        words.length = 0
        for (let k = part.first; k < part.first + part.outputs; k++) {
          if (k === part.first || k === part.first + part.outputs - 1) {
            expect((await shown.draw(k))?.frame, `section ${i}, output ${k}`).toBe(Math.floor(k * part.step![0] / part.step![1] + 0.5))
          } else await shown.prime(k)
        }
        expect(ownSides(words), `section ${i}`).toBeGreaterThan(0)
        expect(words.some(w => w[4]! > 0), `section ${i}`).toBe(false)
      }
      expect(read).toEqual(Array.from({ length: 384 }, (_, i) => i + 13))
      expect(bases).toEqual([96, 192, 336])
      expect(packedLayers(calls)).toEqual({ written: read.map((_, i) => i % LAYERS), views: LAYERS, bindings: LAYERS })
    } finally { painter.destroy() }
    expect(made.every((x) => x.destroyed)).toBe(true)
  })

  it('reads each drawing once as the decoder and texture ring cross three joins', async () => {
    const events: string[] = []
    const { g, device, made, calls } = recordingDisplay(events)
    const size = { width: 320, height: 240 }
    const config = { codec: 'avc1', codedWidth: size.width, codedHeight: size.height }
    const s = windowOf({ id: 1, timescale: 90000, config, lengthSize: 4, defaults: { duration: 0, size: 0, flags: 0 } }, 0)
    append(s, Array.from({ length: 432 }, (_, n) => ({ time: n / 24, data: Uint8Array.of(n), key: n % 48 === 0 })), true)
    const bytes = new Uint8Array(size.width * size.height * 3 / 2)
    const { untilClosed, abort } = readerLife()
    let base = 0
    const read: number[] = []
    const bases: number[] = []
    s.planes = () => ({
      untilClosed, close: abort,
      slide: (more, removed) => {
        base += removed
        bases.push(base)
        expect(more.stamps?.[0]).toBe(Math.round(base * 1e6 / 24))
      },
      range: async (a, b, take) => {
        for (let i = a; i <= b; i++) {
          read.push(base + i)
          await take(i, bytes, BT709, { native: true, format: 'I420', matrix: 'bt709' })
        }
        return { verdict: 'frames', rejected: [], failed: [], passes: 1, flushed: [] }
      },
    })
    // The two outputs after this whole drawing of a section were refused.
    const refused = (first: number) => 5 * Math.ceil(first / 5) + 20
    const shot = (index: number): PlaybackShot => {
      const { frames, core } = pieceAt(13, index, 396, 'cut')!
      const count = frames[1] - frames[0] + 1, span = outputSpan(core, 0, false)
      const held = [1, 2].map((i) => refused(span.first) + i).map((k) => ({ k: k - span.first, t: timeOf(k, [2, 5]) - frames[0], why: 'dragged' }))
      return { frames, ...span, verdict: 'moved', sourceHolds: new Set(held.map((h) => h.k)),
        moved: { tau: 0.01, lead: 0, held, tracks: [{ model: 'translation', size: [1080, 1920], matrices: moving(count, 4), support: 1, frames: count }] } }
    }
    const words = planWords(device)
    const painter = await paintOn(g, size)
    try {
      const shown = (await painter.begin(s, shot(0), undefined, true))!
      expect(shown.follow(shot(2))).toBe(false)
      for (let i = 0; i < 4; i++) {
        const part = shot(i)
        if (i) expect(shown.follow(part)).toBe(true)
        words.length = 0
        const drawn = [part.first, refused(part.first) + 1, refused(part.first) + 4, part.first + part.outputs - 1], passes: number[] = []
        for (let k = part.first; k < part.first + part.outputs; k++) {
          if (drawn.includes(k)) {
            events.length = 0
            expect((await shown.draw(k, 'bt709', 'sphinx30'))?.frame).toBe(Math.floor(k * 2 / 5 + 0.5))
            passes.push(events.filter((e) => e === 'draw').length)
          } else await shown.prime(k)
        }
        expect(passes, `section ${i}`).toEqual([2, 1, 2, 2])
        expect(ownSides(words), `section ${i}`).toBeGreaterThan(0)
      }
      expect(read).toEqual(Array.from({ length: 384 }, (_, i) => i + 13))
      expect(bases).toEqual([96, 192, 336])
      expect(packedLayers(calls)).toEqual({ written: read.map((_, i) => i % LAYERS), views: LAYERS, bindings: LAYERS })
    } finally { painter.destroy() }
    expect(made.every((x) => x.destroyed)).toBe(true)
  })

  it('ends the run, not only the shot, when the decoder gives another colour depth than the track', async () => {
    const { g, made } = recordingDisplay()
    const s = windowOf({ id: 1, timescale: 90000, config: { codec: 'avc1' }, lengthSize: 4, defaults: { duration: 0, size: 0, flags: 0 } }, 0)
    append(s, Array.from({ length: 24 }, (_, n) => ({ time: n / 24, data: Uint8Array.of(n), key: !n })), true)
    const bytes = new Uint8Array(I420_BYTES)
    const { untilClosed, abort } = readerLife()
    s.planes = () => ({
      untilClosed, close: abort,
      range: async (a, b, take) => {
        for (let i = a; i <= b; i++) await take(i, bytes, BT709, { native: true, format: 'I420', matrix: 'bt709', depth: 10 })
        return { verdict: 'frames', rejected: [], failed: [], passes: 1, flushed: [] }
      },
    })
    const painter = await paintOn(g)
    try {
      const pan = (await painter.begin(s, {
        frames: [0, 23], first: 0, outputs: 60, verdict: 'moved',
        moved: { tau: 0.01, lead: 0, tracks: [{ model: 'identity', size: [1080, 1920], support: 1, frames: 24 }] },
      }))!
      // The decoder's output kind is the same for every shot of the run. This error is not a refusal.
      const primed = pan.prime(0)
      await expect(primed).rejects.toThrow('matching native colour')
      await expect(primed).rejects.not.toBeInstanceOf(UnverifiedPictures)
    } finally { painter.destroy() }
    expect(made.every((x) => x.destroyed)).toBe(true)
  })

  it('restores a canvas configuration lost on transfer, once and only when needed', async () => {
    vi.stubGlobal('navigator', { gpu: { getPreferredCanvasFormat: () => 'bgra8unorm' } })
    vi.stubGlobal('GPUBufferUsage', { UNIFORM: 64, COPY_DST: 8 })
    let configured = false
    const context = {
      configure: vi.fn(() => { configured = true }),
      getConfiguration: () => configured ? {} : null,
      getCurrentTexture: () => {
        if (!configured) throw new Error('Canvas not configured')
        return { createView: vi.fn() }
      },
      unconfigure: () => { configured = false },
    }
    const canvas = { getContext: () => context } as unknown as OffscreenCanvas
    const pass = { setPipeline: vi.fn(), setBindGroup: vi.fn(), draw: vi.fn(), end: vi.fn() }
    const device = {
      createShaderModule: () => ({ getCompilationInfo: async () => ({ messages: [] }) }),
      createRenderPipelineAsync: async () => ({ getBindGroupLayout: vi.fn() }),
      createBuffer: () => ({ destroy: vi.fn() }), createBindGroup: vi.fn(),
      createCommandEncoder: () => ({ beginRenderPass: () => pass, finish: vi.fn() }),
      queue: { submit: vi.fn(), writeBuffer: vi.fn() },
    }
    const d = await drawer({ device } as unknown as Gpu, canvas)
    d.show({} as GPUBuffer)
    configured = false
    d.show({} as GPUBuffer)
    d.show({} as GPUBuffer, 0, 0, 'bt709-srgb')
    d.show({} as GPUBuffer, 5, 0, 'bt709-srgb')
    d.show({} as GPUBuffer, 5, 2, 'bt709-srgb')
    d.show({} as GPUBuffer, 5, 2, 'bt709-srgb')
    d.show({} as GPUBuffer)
    expect(device.queue.writeBuffer.mock.calls.map((x) => Array.from(x[2].slice(2)))).toEqual([
      [0, 0, 0], [0, 0, 3], [5, 0, 3], [5, 2, 3], [0, 0, 0],
    ])
    expect(context.configure).toHaveBeenCalledTimes(2)
    expect(pass.draw).toHaveBeenCalledTimes(7)
    d.unconfigure()
    expect(configured).toBe(false)
  })

  it('gives the live fragment a read-only shader with distinct bindings and no compute passes', async () => {
    vi.stubGlobal('navigator', { gpu: { getPreferredCanvasFormat: () => 'bgra8unorm' } })
    const canvas = { getContext: () => ({ configure: vi.fn(), unconfigure: vi.fn() }) } as unknown as OffscreenCanvas
    let code = ''
    const device = {
      createShaderModule: (desc: GPUShaderModuleDescriptor) => {
        code = desc.code
        return { getCompilationInfo: async () => ({ messages: [] }) }
      },
      createRenderPipelineAsync: async () => ({ getBindGroupLayout: vi.fn() }),
      createBuffer: () => ({ destroy: vi.fn() }),
    }
    const d = await directDrawer({ device } as unknown as Gpu, canvas)
    d.destroy()
    const bindings = [...code.matchAll(/@group\(0\) @binding\((\d+)\)/g)].map((m) => Number(m[1]))
    expect(bindings.sort((a, b) => a - b)).toEqual([0, 1, 2, 3, 4])
    expect(code.match(/@fragment/g)).toHaveLength(1)
    expect(code.includes('override ')).toBe(false)
    expect(code.includes('@compute')).toBe(false)
    expect(code.includes('read_write')).toBe(false)
    expect(code).toContain('codes4(written(')
  })

  it('keeps every possible supplier, even after skipping a run of held outputs', () => {
    for (const count of [4, 32, 101, 360]) {
      for (const stride of [1, 4, 23, 64]) {
        let through = -1
        const store = new Map<number, number>()
        for (let k = 0; k < count * 2.5; k += stride) {
          const t = 0.4 * k
          const n = Math.min(count - 1, Math.round(t))
          const range = requiredRange(n, count, through)
          if (range) {
            expect(range.first).toBeGreaterThan(through)
            expect(range.last).toBeLessThan(count)
            for (let i = range.first; i <= range.last; i++) store.set(i % LAYERS, i)
            through = range.last
          }
          for (let i = Math.max(0, Math.ceil(t - FAR)); i <= Math.min(count - 1, t + FAR); i++) {
            if (store.get(i % LAYERS) !== i) throw new Error(`missing supplier ${i} at ${t}`)
          }
        }
      }
    }
  })
})

it('offers the first and subsequent display reads to the colour sampler after verification', async () => {
  const { pan, painter } = await open()
  const samples: number[] = []
  try {
    await pan.prime(0, (n, bytes) => {
      expect(bytes.length).toBe(I420_BYTES)
      return () => { samples.push(n) }
    })
    expect(samples).toEqual(Array.from({ length: FAR + 1 }, (_, i) => i))
    await pan.draw(5)
    expect(samples).toEqual(Array.from({ length: FAR + 3 }, (_, i) => i))
  } finally {
    painter.destroy()
  }
})
