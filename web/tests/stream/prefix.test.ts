import type { Clock, Output } from '../../src/stream/messages.ts'

import { setImmediate as nextTurn } from 'node:timers/promises'
import { afterEach, expect, it, vi } from 'vite-plus/test'
import { session } from '../../src/stream/run.ts'
import { MAX_BYTES } from '../../src/stream/window.ts'

const mock = vi.hoisted(() => ({
  packet: new Uint8Array(1),
  live: { decoders: 0, pictures: 0, luma: 0 },
}))

vi.mock('../../src/stream/mp4.ts', () => ({
  videoTrack: () => ({
    config: { codec: 'avc1.640028', codedWidth: 8, codedHeight: 8, hardwareAcceleration: 'prefer-software' },
    timescale: 90000,
  }),
  videoSamples: (_: unknown, data: ArrayBuffer) => [...new Uint8Array(data)].map(n => ({
    time: n / 24, key: n === 0 || n === 140 || (n === 180 && mock.packet.length > 1), data: mock.packet,
  })),
}))
vi.mock('../../src/device.ts', async original => ({
  ...await original<typeof import('../../src/device.ts')>(),
  open: async () => {
    const buffers = new Set<{ destroy: () => void }>()
    const lost = Promise.withResolvers<void>()
    return { uncaptured: [], device: {
      queue: { onSubmittedWorkDone: async () => {} }, lost: lost.promise, addEventListener() {},
      createBuffer() {
        const buffer = { destroy: () => { if (buffers.delete(buffer)) mock.live.luma-- } }
        buffers.add(buffer)
        mock.live.luma++
        return buffer
      },
      destroy() {
        for (const buffer of buffers) buffer.destroy()
        lost.resolve()
      },
    } }
  },
}))
vi.mock('../../src/completion.ts', () => ({ checkCompletion: async () => {} }))
vi.mock('../../src/link/exact.ts', () => ({ exactOf: async () => ({ exact: true }) }))
vi.mock('../../src/analyse/compile.ts', () => ({ compileScan: async () => {} }))
vi.mock('../../src/scout/index.ts', () => ({ scout: async () => ({
  run: async () => ({ verdict: 'still' }), destroy: async () => {},
}) }))
vi.mock('../../src/source/i420.ts', () => ({ cutInput: async () => ({
  prepare: (bytes: Uint8Array) => bytes[0], destroy() {},
}) }))
vi.mock('../../src/analyse/cuts-gpu.ts', () => ({
  AHEAD: 6,
  cutScan: async () => {
    let start = 0, whole = true
    const end = (last: number) => ({ frames: [start, last], whole })
    return {
      restart: (first: number, full: boolean) => { start = first; whole = full },
      push: async ({ encode: n }: { encode: number }) => {
        if (n !== 48 || n === start) return { n }
        const finished = end(n - 1)
        start = n
        whole = true
        return { n, finished }
      },
      end, idle: async () => {}, destroy() {},
    }
  },
}))

const released = { decoders: 0, pictures: 0, luma: 0 }

const open = (stall?: 'copy' | 'second copy' | 'queue') => {
  mock.live = { ...released }
  const pending = Promise.withResolvers<void>()
  let stalled = false
  vi.stubGlobal('GPUBufferUsage', { STORAGE: 128, COPY_DST: 8, COPY_SRC: 4 })
  vi.stubGlobal('EncodedVideoChunk', function (chunk: EncodedVideoChunkInit) { return chunk })
  vi.stubGlobal('VideoDecoder', Object.assign(function ({ output }: VideoDecoderInit) {
    mock.live.decoders++
    const block = stall
    stall = undefined
    const decoder = {
      state: 'configured', decodeQueueSize: 0, addEventListener() {}, configure() {}, flush: async () => {},
      decode({ timestamp }: EncodedVideoChunk) {
        const n = Math.round(timestamp * 24 / 1e6)
        if (block === 'queue' && n >= 8) {
          if (++decoder.decodeQueueSize === 8) stalled = true
          return
        }
        let copies = 0
        mock.live.pictures++
        output({
          timestamp, format: 'I420', colorSpace: { matrix: 'bt709', fullRange: false },
          visibleRect: { width: 8, height: 8 }, displayWidth: 8, displayHeight: 8,
          copyTo: async (bytes: Uint8Array, { layout }: VideoFrameCopyToOptions) => {
            if (n === 8 && (block === 'copy' || block === 'second copy' && ++copies === 2)) { stalled = true; await pending.promise }
            bytes.fill(n)
            return layout
          },
          close: () => { mock.live.pictures-- },
        } as unknown as VideoFrame)
      },
      close() { decoder.state = 'closed'; mock.live.decoders-- },
    }
    return decoder
  }, { isConfigSupported: async () => ({ supported: true }) }))
  const sent: Output[] = []
  const { handle } = session(m => sent.push(m))
  let epoch = 0
  const clock = ({ background, ended, playing = false }: Partial<Clock> = {}) => handle({
    type: 'clock', epoch: ++epoch, time: ended ? 188 / 24 : 0, playing, paused: !playing && !ended,
    rate: 1, mode: 'auto', sampleColour: false, revision: 1, background, ended,
  })
  const append = (first: number, length: number) => handle({
    type: 'fragment', data: Uint8Array.from({ length }, (_, i) => first + i).buffer,
  })
  const end = () => handle({ type: 'end' })
  const finish = () => { append(165, 23); end() }
  const shots = () => {
    expect(sent.filter(m => m.type === 'original')).toEqual([])
    return sent.filter(m => m.type === 'shot').map(m => [Math.round(m.start * 24), Math.round(m.end * 24) - 1, m.reason])
  }
  const close = async () => {
    handle({ type: 'give-end', from: 0, to: 0 })
    pending.resolve()
    await nextTurn()
  }
  handle({ type: 'start', init: new ArrayBuffer(0), pts: 0, from: 0 })
  clock()
  append(0, 165)
  return { clock, append, end, finish, shots, close, stalled: () => stalled, unblock: pending.resolve }
}

afterEach(() => {
  vi.unstubAllGlobals()
  mock.packet = new Uint8Array(1)
})

const complete = [[0, 47, 'still'], [48, 187, 'still']]

it.for(['visible', 'hidden', 'ended while hidden'])('finishes the unreported suffix once after a paused prefix (%s)', async state => {
  const run = open()
  try {
    await nextTurn()
    expect(run.shots()).toEqual(complete.slice(0, 1))
    if (state !== 'visible') run.clock({ background: true })
    run.finish()
    if (state === 'ended while hidden') {
      run.clock({ background: true, ended: true })
      await nextTurn()
      run.clock({ ended: true })
      await nextTurn()
    }
    if (state !== 'visible') run.clock({ playing: true })
    await nextTurn()
    expect(run.shots()).toEqual(complete)
    expect({ ...mock.live }).toEqual(released)
  } finally { await run.close() }
})

it('releases the paused prefix when a new key evicts its group before the next group is ready', async () => {
  // Packet 181 evicts the first 140 and leaves a closed group of 40 with a single packet of lookahead.
  mock.packet = new Uint8Array(Math.floor(MAX_BYTES / 180))
  const run = open()
  try {
    await nextTurn()
    expect(run.shots()).toEqual(complete.slice(0, 1))
    expect(mock.live.luma).toBeGreaterThan(0)
    run.append(165, 16)
    await nextTurn()
    expect(run.shots()).toEqual(complete.slice(0, 1))
    expect({ ...mock.live }).toEqual(released)
  } finally { await run.close() }
})

it.for(['copy', 'second copy', 'queue'] as const)('ends playback with a stalled prefix reader and replays before it returns (%s)', async stall => {
  const run = open(stall)
  try {
    await nextTurn()
    expect(run.stalled()).toBe(true)
    expect(run.shots()).toEqual([])
    run.clock({ ended: true })
    await nextTurn()
    expect.soft({ ...mock.live }).toEqual(released)
    run.finish()
    run.clock()
    await nextTurn()
    expect(run.shots()).toEqual(complete)
    run.unblock()
    await nextTurn()
    expect(run.shots()).toEqual(complete)
    expect({ ...mock.live }).toEqual(released)
  } finally { await run.close() }
})

it('replays the open shot when playback ended after the first group but before the next one', async () => {
  const run = open()
  try {
    await nextTurn()
    run.append(165, 23)
    await nextTurn()
    expect(run.shots()).toEqual(complete.slice(0, 1))
    run.clock({ background: true })
    run.end()
    run.clock({ ended: true })
    await nextTurn()
    expect({ ...mock.live }).toEqual(released)
    run.clock({ playing: true })
    await nextTurn()
    expect(run.shots()).toEqual(complete)
    expect({ ...mock.live }).toEqual(released)
  } finally { await run.close() }
})
