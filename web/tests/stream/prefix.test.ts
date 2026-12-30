import type { Feed, FrameReader } from '../../src/source/decode.ts'
import type { Clock, Output } from '../../src/stream/messages.ts'
import type { GateAsk } from '../../src/analyse/shadow.ts'

import { setImmediate as nextTurn } from 'node:timers/promises'
import { afterEach, expect, it, vi } from 'vite-plus/test'
import { session } from '../../src/stream/run.ts'
import { MAX_BYTES } from '../../src/stream/window.ts'

const mock = vi.hoisted(() => ({
  packet: new Uint8Array(1),
  cut: 48, extraCuts: [] as number[], keys: [] as number[],
  hevc: [] as number[], scouted: 0,
  thirdScout: undefined as Promise<void> | undefined,
  moving: false,
  onPicture: undefined as ((n: number) => void) | undefined,
  live: { decoders: 0, pictures: 0, luma: 0 },
}))

vi.mock('../../src/stream/mp4.ts', () => ({
  videoTrack: () => ({
    config: { codec: mock.hevc.length ? 'hev1.1.6.L90.90' : 'avc1.640028', codedWidth: 8, codedHeight: 8, hardwareAcceleration: 'prefer-software' },
    timescale: 90000,
  }),
  videoSamples: (_: unknown, data: ArrayBuffer) => [...new Uint16Array(data)].map(i => {
    const n = mock.hevc[i - 350] ?? i
    return {
      time: n / 24, key: mock.keys.length ? mock.keys.includes(n) : n === 0 || n === 140 || (n === 180 && mock.packet.length > 1),
      open: n === mock.hevc[0], data: mock.hevc.length ? mock.packet.subarray(n, mock.packet.length - 720 + n) : mock.packet,
    }
  }),
}))
vi.mock('../../src/stream/decoder.ts', () => ({
  decoderFrom: async () => ({}),
  packetReaders: () => (feed: Feed): FrameReader => {
    const order = new Uint32Array(feed.units.length)
    feed.units.forEach((u, i) => { order[u.n] = i })
    return {
      close() {}, untilClosed: p => p,
      range: async (first, last, take) => {
        if (first < feed.units[0]!.n) throw new Error('Missing previous key.')
        for (let n = first; n <= last; n++) {
          const sample = await feed.data(order[n]!) as Uint8Array
          // The byte offset identifies the picture without allocating a full packet budget.
          const bytes = new Uint8Array(96)
          bytes[0] = sample.byteOffset
          bytes[1] = sample.byteOffset >>> 8
          await take(n, bytes, [0, 0, 0], { native: true, format: 'I420', matrix: 'bt709' })
        }
        return { verdict: 'frames', rejected: [], failed: [], flushed: [], passes: 1 }
      },
    }
  },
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
vi.mock('../../src/analyse/compile.ts', () => ({ compileScan: async () => {}, compileAhead: async () => {} }))
vi.mock('../../src/scout/index.ts', () => ({ scout: async () => ({
  run: async () => {
    if (++mock.scouted === 3 && mock.thirdScout) await mock.thirdScout
    return mock.moving ? { verdict: 'goes on', pairs: [], noise: {}, stride: 1 } : { verdict: 'still' }
  },
  destroy: async () => {},
}) }))
vi.mock('../../src/analyse/shadow.ts', () => ({
  timingFor: () => ({}),
  shadowOn: async () => ({
    judge: async (a: number, b: number, _offset: unknown, _s: unknown, _active: unknown, _kind: unknown, { span, instants }: GateAsk) => {
      const frames = b - a + 1
      const matrices = Float64Array.from(Array.from({ length: frames }, (_, i) => [1, 0, i * 2, 0, 1, 0, 0, 0, 1]).flat())
      const track = { frames, matrices, support: 1, size: [8, 8], model: 'translation' }
      const outputs = instants.map(t => [Number.isInteger(t) ? 0 : [0, 0.3, 0, 0, 0, 0, 0]])
      const readings = { outputs, tau: 5, changes: [] }
      const entry = { ...span, verdict: 'moved', moved: { tracks: [track], lead: 0, tau: 0.02, readings } }
      return { stage: 'moved', gate: {
        entry, end: 'judged', verdict: 'moved', outputs: span.outputs, kind: { native: true, format: 'I420', matrix: 'bt709' },
      } }
    },
    destroy() {},
  }),
}))
vi.mock('../../src/source/i420.ts', () => ({
  cutInput: async () => ({ prepare: (bytes: Uint8Array) => bytes[0]! + 256 * bytes[1]!, destroy() {} }),
  i420On: async () => ({ convert() {}, destroy() {} }),
}))
vi.mock('../../src/analyse/cuts-gpu.ts', () => ({
  AHEAD: 6,
  cutScan: async () => {
    let start = 0, whole = true
    const end = (last: number) => ({ frames: [start, last], whole })
    return {
      restart: (first: number, full: boolean) => { start = first; whole = full },
      push: async ({ encode: n }: { encode: number }) => {
        mock.onPicture?.(n)
        if (n === start || n !== mock.cut && !mock.extraCuts.includes(n)) return { n }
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

const open = (stall?: 'copy' | 'second copy' | 'queue' | 'first batch' | 'second chance', packets = 165) => {
  mock.live = { ...released }
  const pending = Promise.withResolvers<void>()
  let stalled = false, opened = 0
  vi.stubGlobal('GPUBufferUsage', { STORAGE: 128, COPY_DST: 8, COPY_SRC: 4 })
  vi.stubGlobal('EncodedVideoChunk', function (chunk: EncodedVideoChunkInit) { return chunk })
  vi.stubGlobal('VideoDecoder', Object.assign(function ({ output }: VideoDecoderInit) {
    mock.live.decoders++
    const block = stall === 'second chance' ? ++opened === 2 ? 'copy' : undefined : stall
    if (stall !== 'second chance') stall = undefined
    const decoder = {
      state: 'configured', decodeQueueSize: 0, addEventListener() {}, configure() {}, flush: async () => {},
      decode({ timestamp }: EncodedVideoChunk) {
        const n = timestamp < 4096 ? timestamp : Math.round(timestamp * 24 / 1e6)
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
            if (n === 2 && block === 'first batch') { stalled = true; await pending.promise }
            if (n === 8 && (block === 'copy' || block === 'second copy' && ++copies === 2)) { stalled = true; await pending.promise }
            bytes.fill(n)
            bytes[1] = n >>> 8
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
  const clock = ({ background, ended, playing = false, time, pieces }: Partial<Clock> = {}) => handle({
    type: 'clock', epoch: ++epoch, time: time ?? (ended ? 188 / 24 : 0), playing, paused: !playing && !ended,
    rate: 1, mode: 'auto', sampleColour: false, revision: 1, background, ended, pieces,
  })
  const append = (first: number, length: number) => handle({
    type: 'fragment', data: Uint16Array.from({ length }, (_, i) => first + i).buffer,
  })
  const end = () => handle({ type: 'end' })
  const finish = () => { append(165, 23); end() }
  const shots = (field: 'reason' | 'converted' = 'reason') => {
    expect(sent.filter(m => m.type === 'original')).toEqual([])
    return sent.filter(m => m.type === 'shot').map(m => [Math.round(m.start * 24), Math.round(m.end * 24) - 1, m[field]])
  }
  const decisions = () => sent.filter(m => m.type === 'plans').at(-1)?.decisions.map(d =>
    [Math.round(d.start * 24), Math.round(d.end * 24) - 1, d.reason])
  const close = async () => {
    handle({ type: 'give-end', from: 0, to: 0 })
    pending.resolve()
    await nextTurn()
  }
  handle({ type: 'start', init: new ArrayBuffer(0), pts: 0, from: 0, decoderUrl: mock.hevc.length ? '/decoder.wasm' : undefined })
  clock()
  append(0, packets)
  const rate = (pictureRate: 36 | 48) => handle({ type: 'picture-rate', pictureRate })
  const sections = () => {
    expect(sent.filter(m => m.type === 'original')).toEqual([])
    return sent.filter(m => m.type === 'shot').map(m => [m.piece?.index, m.piece?.final, m.effectivePictureRate])
  }
  const parent = (at: number) => sent.filter(m => m.type === 'shot')[at]?.piece?.shotStart
  return { clock, append, end, finish, shots, decisions, rate, sections, parent, close, stalled: () => stalled, unblock: pending.resolve }
}

afterEach(() => {
  vi.unstubAllGlobals()
  mock.packet = new Uint8Array(1)
  mock.cut = 48
  mock.hevc = []
  mock.scouted = 0
  mock.thirdScout = undefined
  mock.moving = false
  mock.extraCuts = []
  mock.keys = []
  mock.onPicture = undefined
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

it('uses the remaining buffered batches on a second pause without another append', async () => {
  const run = open('first batch')
  try {
    await nextTurn()
    expect(run.stalled()).toBe(true)
    run.clock({ playing: true })
    run.unblock()
    await nextTurn()
    expect(run.shots()).toEqual([])
    run.clock()
    await nextTurn()
    expect(run.shots()).toEqual(complete.slice(0, 1))
    run.finish()
    await nextTurn()
    expect(run.shots()).toEqual(complete)
    expect({ ...mock.live }).toEqual(released)
  } finally { await run.close() }
})

it.for([165, 188].flatMap(packets => [48, 170].flatMap(cut => [true, false].map(playing => ({ cut, packets, playing })))))(
  'replays the open shot after the first group (cut at $cut, $packets packets, playing $playing)', async ({ cut, packets, playing }) => {
    mock.cut = cut
    const run = open(undefined, packets)
    const expected = [[0, cut - 1, cut >= 140 && playing ? 'already playing' : 'still'], [cut, 187, 'still']]
    try {
      await nextTurn()
      if (packets === 165) run.append(165, 23)
      await nextTurn()
      expect(run.shots()).toEqual(cut < 140 ? expected.slice(0, 1) : [])
      run.clock({ background: true })
      run.end()
      run.clock({ ended: true })
      await nextTurn()
      expect({ ...mock.live }).toEqual(released)
      run.clock({ playing })
      await nextTurn()
      expect(run.shots()).toEqual(expected)
      if (playing && cut >= 140) {
        run.clock()
        await nextTurn()
        expect(run.shots()).toEqual(expected)
      }
      expect({ ...mock.live }).toEqual(released)
    } finally { await run.close() }
  })

it.for([false, true])('accounts for the partial shot after a forward skip (replay %s)', async replay => {
  mock.keys = [0, 61, 122, 183]
  mock.extraCuts = [200]
  let now = 0
  vi.stubGlobal('performance', { now: () => now })
  mock.onPicture = () => { now += 50 }
  const run = open(undefined, 109)
  const retained = [[0, 47, 'still'], [48, 121, 'skipped to keep up']]
  try {
    await nextTurn()
    expect(run.shots()).toEqual([[0, 47, 'still']])
    run.clock({ playing: true, time: 3 })
    run.append(109, 122)
    await nextTurn()
    expect(run.decisions()).toEqual(retained)
    if (replay) {
      run.clock({ background: true })
      run.end()
      run.clock({ ended: true })
      await nextTurn()
      expect({ ...mock.live }).toEqual(released)
      run.clock()
    } else {
      run.clock()
      run.end()
    }
    await nextTurn()
    const following = [[122, 199, 'partial shot'], [200, 230, 'still']]
    expect(run.decisions()).toEqual([...retained, ...following])
    expect(run.shots()).toEqual([[0, 47, 'still'], ...following])
    expect({ ...mock.live }).toEqual(released)
  } finally { await run.close() }
})

it.for(['pause', 'end', 'cancel'])('keeps a second chance for a late first shot (%s)', async action => {
  const run = open(action === 'cancel' ? 'second chance' : undefined, 0)
  try {
    run.clock({ playing: true })
    run.append(0, 188)
    run.end()
    await nextTurn()
    const first = [[0, 47, 'already playing'], [48, 187, 'still']]
    expect(run.shots()).toEqual(first)
    expect(run.decisions()).toEqual(first)
    if (action === 'cancel') {
      run.clock()
      await nextTurn()
      expect(run.stalled()).toBe(true)
    }
    if (action !== 'pause') {
      run.clock({ ended: true })
      await nextTurn()
      expect({ ...mock.live }).toEqual(released)
    }
    run.clock()
    await nextTurn()
    expect.soft(run.decisions()).toEqual(complete)
    run.unblock()
    await nextTurn()
    expect(run.decisions()).toEqual(complete)
    expect(run.shots()).toEqual(first)
    expect({ ...mock.live }).toEqual(released)
  } finally { await run.close() }
})

it.for([false, true])('continues with the partial shot left by eviction (replay %s)', async replay => {
  mock.packet = new Uint8Array(Math.floor(MAX_BYTES / 180))
  mock.extraCuts = [160]
  const run = open()
  try {
    await nextTurn()
    expect(run.shots()).toEqual(complete.slice(0, 1))
    run.append(165, 16)
    await nextTurn()
    expect({ ...mock.live }).toEqual(released)
    if (replay) run.clock({ background: true })
    run.append(181, 47)
    run.end()
    if (replay) {
      run.clock({ ended: true })
      await nextTurn()
      run.clock()
    }
    await nextTurn()
    const retained = [[140, 159, 'partial shot'], [160, 227, 'still']]
    expect(run.shots()).toEqual([[0, 47, 'still'], ...retained])
    expect(run.decisions()).toEqual(retained)
    expect({ ...mock.live }).toEqual(released)
  } finally { await run.close() }
})

it.for(['copy', 'queue'] as const)('can interrupt an ordinary scan before its first decision (%s)', async stall => {
  const run = open(stall, 188)
  try {
    await nextTurn()
    expect(run.stalled()).toBe(true)
    expect(run.shots()).toEqual([])
    run.end()
    run.clock({ ended: true })
    await nextTurn()
    expect({ ...mock.live }).toEqual(released)
    run.clock()
    await nextTurn()
    expect(run.shots()).toEqual(complete)
    run.unblock()
    await nextTurn()
    expect(run.shots()).toEqual(complete)
    expect({ ...mock.live }).toEqual(released)
  } finally { await run.close() }
})

it.for(['unchanged', 'disabled', 'evicted', 'evicted and disabled', 'evicted both'])('settles the retained long shot on replay (%s)', async action => {
  const evicted = action.startsWith('evicted'), pieces = !action.endsWith('disabled')
  mock.cut = -1
  mock.keys = evicted ? [0, 61, 122, 183, 244, 305, 366] : [0, 366]
  // Packet 415 evicts only the first 61, keeping the second core and its left margin.
  if (evicted) mock.packet = new Uint8Array(Math.floor(MAX_BYTES / 414))
  const run = open(undefined, 0)
  const before = [[0, 119, false], [120, 239, false]]
  const lost = action === 'evicted both' ? 2 : Number(evicted)
  const last = lost === 2 ? 475 : evicted ? 436 : 413
  try {
    run.clock({ pieces: true })
    run.append(0, 414)
    await nextTurn()
    expect(run.shots('converted')).toEqual(before)
    expect(mock.scouted).toBe(2)
    run.clock({ pieces: true, background: true })
    if (evicted) run.append(414, last - 413)
    run.end()
    run.clock({ pieces: true, background: true, ended: true, time: (last + 1) / 24 })
    await nextTurn()
    expect({ ...mock.live }).toEqual(released)
    run.clock({ pieces })
    await nextTurn()
    const tail = pieces && !evicted ? [[240, 359, false], [360, last, false]] : [[240, last, false]]
    expect(run.shots('converted')).toEqual([...before, ...tail])
    expect(mock.scouted).toBe(pieces && !evicted ? 4 : 2)
    expect(run.decisions()?.map(d => d.slice(0, 2))).toEqual([...before.slice(lost), ...tail].map(d => d.slice(0, 2)))
    expect(run.sections().at(-1)).toEqual([tail.length + 1, true, undefined])
    expect({ ...mock.live }).toEqual(released)
  } finally { await run.close() }
})

it.for([244, 350, 365, 366])('keeps the parent only through the last verified picture when replay starts at %i', async first => {
  mock.cut = -1
  mock.keys = [0, first, 366]
  mock.packet = new Uint8Array(Math.floor(MAX_BYTES / 414))
  const run = open(undefined, 0)
  try {
    run.clock({ pieces: true })
    run.append(0, 414)
    await nextTurn()
    expect(run.shots('converted')).toEqual([[0, 119, false], [120, 239, false]])
    run.clock({ pieces: true, background: true })
    run.append(414, 23)
    run.end()
    run.clock({ pieces: true, ended: true, time: 437 / 24 })
    await nextTurn()
    run.clock({ pieces: true })
    await nextTurn()
    expect(run.shots().at(-1)).toEqual([first, 436, 'partial shot'])
    expect(run.sections().at(-1)).toEqual(first < 366 ? [2, true, undefined] : [undefined, undefined, undefined])
    expect({ ...mock.live }).toEqual(released)
  } finally { await run.close() }
})

it.for([
  { cut: 370, first: 350, keys: [0, 350, 366, 375], count: 423, more: 1 },
  { cut: -1, first: 384, keys: [0, 365, 384, 390], count: 438, more: 366 },
  { cut: 384, first: 384, keys: [0, 365, 384, 390], count: 438, more: 366 },
  { cut: 385, first: 384, keys: [0, 365, 384, 390], count: 438, more: 366 },
  { cut: -1, first: 389, keys: [0, 365, 389, 390], count: 438, more: 366 },
])('retains the verified parent at frame $first through an interrupted section with cut $cut', async ({ cut, first, keys, count, more }) => {
  const scout = Promise.withResolvers<void>()
  mock.thirdScout = scout.promise
  mock.cut = cut
  mock.keys = keys
  mock.packet = new Uint8Array(Math.floor(MAX_BYTES / count))
  const run = open(undefined, 0)
  try {
    run.clock({ pieces: true })
    run.append(0, count)
    await nextTurn()
    expect(mock.scouted).toBe(3)
    expect(run.sections()).toHaveLength(2)
    run.clock({ pieces: true, background: true })
    run.append(count, more)
    run.end()
    run.clock({ pieces: true, ended: true, time: (count + more) / 24 })
    scout.resolve()
    await nextTurn()
    expect({ ...mock.live }).toEqual(released)
    run.clock({ pieces: true })
    await nextTurn()
    const last = cut > first ? cut - 1 : count + more - 1
    expect(run.shots()[2]).toEqual([first, last, 'partial shot'])
    const same = first <= 388 && cut !== first
    expect(run.sections()[2]).toEqual(same ? [2, true, undefined] : [undefined, undefined, undefined])
    if (cut > first) expect(run.shots()[3]?.[0]).toBe(cut)
    expect({ ...mock.live }).toEqual(released)
  } finally { scout.resolve(); await run.close() }
})

it.for([false, true])('keeps a parent across two overlapping retained scans (interrupt again %s)', async interrupt => {
  mock.cut = -1
  mock.keys = [0, 350, 366, 375, 390]
  mock.packet = new Uint8Array(Math.floor(MAX_BYTES / 414))
  const run = open(undefined, 0)
  try {
    run.clock({ pieces: true })
    run.append(0, 414)
    await nextTurn()
    expect(run.sections()).toHaveLength(2)
    run.clock({ pieces: true, ended: true, time: 414 / 24 })
    await nextTurn()
    run.append(414, 9)
    run.clock({ pieces: true })
    await nextTurn()
    expect(run.sections()).toHaveLength(2)
    run.clock({ pieces: true, background: true })
    run.append(423, 342)
    run.end()
    if (interrupt) {
      run.clock({ pieces: true, ended: true, time: 765 / 24 })
      await nextTurn()
    }
    run.clock({ pieces: true })
    await nextTurn()
    expect(run.shots().slice(2)).toEqual([[366, 764, 'partial shot']])
    expect(run.sections().slice(2)).toEqual([[2, true, undefined]])
    expect({ ...mock.live }).toEqual(released)
  } finally { await run.close() }
})

it.for([20, 139, 140, 259, 260, 300, 380, 381, 382])('recovers the unreported parent after interruption with first key %i', async first => {
  const scout = Promise.withResolvers<void>()
  mock.thirdScout = scout.promise
  mock.cut = 10
  mock.extraCuts = [20, 381]
  mock.keys = [0, first, 390]
  mock.packet = new Uint8Array(Math.floor(MAX_BYTES / 438))
  const run = open(undefined, 0)
  try {
    run.clock({ pieces: true })
    run.append(0, 438)
    await nextTurn()
    expect(mock.scouted).toBe(3)
    expect(run.shots().slice(2)).toEqual([])
    run.clock({ pieces: true, background: true })
    run.append(438, 1)
    run.end()
    run.clock({ pieces: true, ended: true, time: 439 / 24 })
    scout.resolve()
    await nextTurn()
    expect({ ...mock.live }).toEqual(released)
    run.clock({ pieces: true })
    await nextTurn()
    if (first <= 380) {
      const index = first < 140 ? 0 : first < 260 ? 1 : 2
      expect(run.shots().slice(2)).toEqual([[first, 380, 'partial shot'], [381, 438, 'still']])
      expect(run.sections()[2]).toEqual([index, true, undefined])
      expect(run.parent(2)).toBe(20 / 24)
    } else {
      expect(run.shots().slice(2)).toEqual([[first, 438, 'partial shot']])
      expect(run.sections()[2]).toEqual([undefined, undefined, undefined])
    }
    expect({ ...mock.live }).toEqual(released)
  } finally { scout.resolve(); await run.close() }
})

it('keeps the original section number when hidden appends evict both earlier cores before reporting', async () => {
  const scout = Promise.withResolvers<void>()
  mock.thirdScout = scout.promise
  mock.cut = 10
  mock.extraCuts = [20, 381]
  mock.keys = [0, 300, 390]
  mock.packet = new Uint8Array(Math.floor(MAX_BYTES / 438))
  const run = open(undefined, 0)
  try {
    run.clock({ pieces: true })
    run.append(0, 438)
    await nextTurn()
    expect(mock.scouted).toBe(3)
    run.clock({ pieces: true, background: true })
    run.append(438, 1)
    run.end()
    run.clock({ pieces: true })
    scout.resolve()
    await nextTurn()
    expect(run.shots().slice(2)).toEqual([[300, 380, 'partial shot'], [381, 438, 'still']])
    expect(run.sections()[2]).toEqual([2, true, undefined])
    expect({ ...mock.live }).toEqual(released)
  } finally { scout.resolve(); await run.close() }
})

it('keeps verified continuity after the viewer turns section analysis off and releases the luma', async () => {
  mock.cut = -1
  mock.keys = [0, 350, 366, 375]
  mock.packet = new Uint8Array(Math.floor(MAX_BYTES / 414))
  const run = open(undefined, 0)
  try {
    run.clock({ pieces: true })
    run.append(0, 414)
    await nextTurn()
    expect(run.sections()).toHaveLength(2)
    run.clock({ pieces: false })
    run.append(414, 9)
    await nextTurn()
    expect(mock.live.luma).toBe(0)
    run.clock({ background: true })
    run.end()
    run.clock({ ended: true, time: 423 / 24 })
    await nextTurn()
    run.clock({ pieces: true })
    await nextTurn()
    expect(run.shots().at(-1)).toEqual([350, 422, 'partial shot'])
    expect(run.sections().at(-1)).toEqual([2, true, undefined])
  } finally { await run.close() }
})

it.for([-1, 390])('reports the retained tail after a hidden append without a playback restart (cut %i)', async cut => {
  mock.cut = cut
  mock.keys = [0, 365, 366]
  mock.packet = new Uint8Array(Math.floor(MAX_BYTES / 414))
  const run = open(undefined, 0)
  try {
    run.clock({ pieces: true })
    run.append(0, 414)
    await nextTurn()
    expect(run.sections()).toHaveLength(2)
    run.clock({ pieces: true, background: true })
    run.append(414, 23)
    run.end()
    run.clock({ pieces: true })
    await nextTurn()
    const tail = cut < 0 ? [[365, 436, 'partial shot']] : [[365, 389, 'partial shot'], [390, 436, 'still']]
    expect(run.shots().slice(2)).toEqual(tail)
    expect(run.decisions()).toEqual(tail)
    expect(run.sections()[2]).toEqual([3, true, undefined])
    expect({ ...mock.live }).toEqual(released)
  } finally { await run.close() }
})

it('keeps a long shot original on foreground return when only its first key was evicted', async () => {
  mock.moving = true
  mock.cut = -1
  mock.keys = [0, 61, 366]
  mock.packet = new Uint8Array(Math.floor(MAX_BYTES / 414))
  const run = open(undefined, 0)
  try {
    run.clock({ pieces: true })
    run.append(0, 414)
    await nextTurn()
    expect(run.shots('converted')).toEqual([[0, 119, true], [120, 239, true]])
    run.clock({ pieces: true, background: true })
    run.append(414, 23)
    run.end()
    run.clock({ pieces: true })
    await nextTurn()
    expect(run.shots('converted').slice(2)).toEqual([[240, 359, false], [360, 436, false]])
    expect(mock.scouted).toBe(2)
    expect({ ...mock.live }).toEqual(released)
  } finally { await run.close() }
})

it('keeps the measured rate on replay of an unfinished pan, then accepts the new rate at the cut', async () => {
  mock.moving = true
  mock.cut = 400
  mock.keys = [0, 366]
  const run = open(undefined, 0)
  try {
    run.rate(36)
    run.clock({ pieces: true })
    run.append(0, 414)
    await nextTurn()
    expect(run.sections()).toEqual([[0, false, 36], [1, false, 36]])
    run.clock({ background: true, pieces: true })
    run.end()
    run.clock({ ended: true, pieces: true, time: 414 / 24 })
    await nextTurn()
    run.rate(48)
    run.clock({ pieces: true })
    await nextTurn()
    expect(run.sections()).toEqual([
      [0, false, 36], [1, false, 36], [2, false, 36], [3, true, 36], [undefined, undefined, 48],
    ])
    expect(mock.scouted).toBe(5)
  } finally { await run.close() }
})

it.for(['both keys', 'evicted', 'one picture', 'interrupted', 'cut', 'gone'])('replays from a retained HEVC key (%s)', async action => {
  mock.hevc = action === 'one picture' ? [365, ...Array.from({ length: 15 }, (_, i) => 350 + i)] : [352, 350, 351, 355, 353, 354]
  mock.keys = [0, mock.hevc[0]!, 366]
  mock.cut = action === 'cut' ? 390 : -1
  mock.packet = new Uint8Array(Math.floor(MAX_BYTES / 367) + 720)
  const seen: number[] = []
  mock.onPicture = n => { seen.push(n) }
  const run = open(undefined, 0)
  try {
    run.clock({ pieces: true })
    run.append(0, 367)
    await nextTurn()
    expect(seen).toEqual(Array.from({ length: 366 }, (_, i) => i))
    expect(run.shots().map(row => row.slice(0, 2))).toEqual([[0, 119], [120, 239]])
    run.clock({ pieces: true, background: true })
    const more = action === 'gone' ? 351 : action === 'both keys' ? 0 : 70
    if (more) run.append(367, more)
    if (action !== 'interrupted') run.end()
    run.clock({ pieces: true, ended: true, time: (367 + more) / 24 })
    await nextTurn()
    expect({ ...mock.live }).toEqual(released)
    seen.length = 0
    run.clock({ pieces: true })
    await nextTurn()
    if (action === 'interrupted') {
      expect(seen).toEqual(Array.from({ length: 14 }, (_, i) => 352 + i))
      expect(run.shots()).toHaveLength(2)
      run.clock({ pieces: true, ended: true })
      await nextTurn()
      seen.length = 0
      run.end()
      run.clock({ pieces: true })
      await nextTurn()
    }
    const first = action === 'gone' ? 366 : action === 'both keys' ? 0 : mock.hevc[0]!
    expect(seen).toEqual(Array.from({ length: 367 + more - first }, (_, i) => first + i))
    if (action !== 'both keys') {
      expect(run.shots()[2]).toEqual([first, action === 'cut' ? 389 : 366 + more, 'partial shot'])
      expect(run.parent(2)).toBe(action === 'gone' ? undefined : 0)
      if (action !== 'gone') expect(run.sections()[2]).toEqual([2, true, undefined])
      if (action === 'cut') expect(run.shots()[3]).toEqual([390, 436, 'still'])
    }
    expect({ ...mock.live }).toEqual(released)
  } finally { await run.close() }
})
