import { afterEach, beforeEach, expect, it, vi } from 'vite-plus/test'

import type { Plan } from '../../src/render/host.ts'

import { player } from '../../src/play/player.ts'
import { nativeRecord } from '../../src/analyse/measured.ts'
import { parse, stringify, withShot } from '../../src/record/index.ts'
import { monotonic } from '../../src/play/clock.ts'
import { START } from '../../src/play/setting.ts'
import { serve, type Out } from '../../src/play/worker.ts'
import { stages } from '../../src/source/decode.ts'
import { recordText } from '../cases.ts'

// The real producer and refresh loop, with an instant decoder and a card that counts every read-back.
const readBack = vi.fn(async () => new ArrayBuffer(4))
const output = vi.fn((_plan: Plan) => undefined)
const range = vi.fn(async () => ({ verdict: 'frames', ms: stages() }))
const closeSource = vi.fn()
const destroyDevice = vi.fn()
const openDevice = vi.fn()
const building = vi.fn(async () => {})
const rendering = vi.fn()
const sourceOptions = vi.fn()
const probe = vi.hoisted(() => vi.fn())
const unconfigure = vi.fn()
let loss: ReturnType<typeof Promise.withResolvers<GPUDeviceLostInfo>>
const nothing = () => undefined
vi.mock('../../src/device.ts', () => ({
  open: async () => {
    openDevice()
    return {
      device: { lost: loss.promise, queue: { onSubmittedWorkDone: async () => {} }, destroy: destroyDevice },
      uncaptured: [],
    }
  },
}))
vi.mock('../../src/play/mkv.ts', async (original) => ({
  ...await original<typeof import('../../src/play/mkv.ts')>(),
  fileBytes: () => ({ size: 0 }),
  feedOfMkv: async (...args: unknown[]) => {
    const { width, height } = (args[4] ?? {}) as { width?: number, height?: number }
    return { config: { codec: 'avc1.640028', codedWidth: width, codedHeight: height }, index: { audio: [] } }
  },
}))
vi.mock('../../src/render/index.ts', () => ({
  engine: async (_g: unknown, format: string, table?: Float32Array) => {
    rendering(format, table?.length)
    await building()
    return { buffer: () => ({ destroy: nothing }), prepare: nothing, repeated: nothing, output, destroy: nothing }
  },
  drawer: async () => ({ unconfigure }),
}))
vi.mock('../../src/source/decode.ts', async (original) => ({
  ...await original<typeof import('../../src/source/decode.ts')>(), nativeFeed: probe,
}))
vi.mock('../../src/source/index.ts', () => ({
  frameSource: async (_g: unknown, _feed: unknown, options: unknown) => {
    sourceOptions(options)
    return { range, close: closeSource }
  },
}))
vi.mock('../../src/submit.ts', () => ({
  submitter: () => ({ group: async () => {}, readBack }),
  tally: () => ({ submits: [], gpu: [] }),
}))

let tick: () => void
beforeEach(() => {
  readBack.mockClear()
  output.mockClear()
  range.mockReset()
  closeSource.mockReset()
  destroyDevice.mockReset()
  openDevice.mockReset()
  building.mockReset()
  rendering.mockClear()
  sourceOptions.mockClear()
  probe.mockReset()
  unconfigure.mockReset()
  loss = Promise.withResolvers<GPUDeviceLostInfo>()
  vi.stubGlobal('VideoDecoder', { isConfigSupported: async () => ({ supported: true }) })
  vi.stubGlobal('requestAnimationFrame', (f: () => void) => { tick = f })
})
afterEach(() => { vi.unstubAllGlobals() })

const open = (clock = monotonic(), record = 'ep-readings') => player({ bytes: { size: 0, read: async () => new Uint8Array() }, record: recordText(record), clock })
const refresh = async () => {
  await new Promise((resolve) => setTimeout(resolve, 0))
  tick()
}

it.for([true, false])('sizes the record player and restores the analysis grid on reload, native %s', async (native) => {
  const record = parse(recordText('ep-readings'))
  const index = {
    codec: 'V_MPEG4/ISO/AVC', priv: Uint8Array.of(1, 100, 0, 40), scale: 1_000_000, width: 640, height: 480, audio: [],
    blocks: Array.from({ length: record.media.frames }, (_, i) => ({ time: Math.round(i * 1001 / 24), key: !i, offset: i, size: 1 })),
  }
  const empty = nativeRecord(index, 'sd.mkv')!
  expect(empty?.media.size).toEqual([480, 640])
  const text = stringify(withShot(empty, record.shots.find((s) => s.moved)!))
  expect(parse(text).shots[0]!.moved!.tracks[0]!.size).toEqual([1080, 1920])
  if (native) probe.mockImplementationOnce(async (feed) => feed)
  const canvas = { width: 1920, height: 1080 } as OffscreenCanvas
  const p = await player({ canvas, bytes: { size: 0, read: async () => new Uint8Array() }, index, record: text })
  try {
    expect(p.local).toBe(native)
    expect([canvas.width, canvas.height]).toEqual([640, 480])
    expect(sourceOptions.mock.calls[0]![0]).toMatchObject({ display: { width: 640, height: 480 } })
  } finally { await p.close() }
})

it.for(['native', 'decoder refused', 'store failed'] as const)('selects a working colour path when opening a video: %s', async (how) => {
  if (how !== 'decoder refused') probe.mockResolvedValueOnce({ config: { codec: 'avc1.640028' } })
  if (how === 'store failed') building.mockRejectedValueOnce(new Error('16 bit store unavailable'))
  const p = await player({ native: true, bytes: { size: 0, read: async () => new Uint8Array() }, record: recordText('ep-readings') })
  try {
    await refresh()
    const native = how === 'native'
    expect(probe).toHaveBeenCalledOnce()
    expect(p.stats().native).toBe(native)
    expect(p.stats().errors).toEqual([])
    expect(rendering.mock.calls).toEqual(how === 'store failed'
      ? [['reference', 65536], ['tab', undefined]] : [native ? ['reference', 65536] : ['tab', undefined]])
    expect(sourceOptions).toHaveBeenCalledOnce()
    const o = sourceOptions.mock.calls[0]![0]
    expect(!!o.onCard).toBe(native)
    expect(!!o.into).toBe(!native)
    expect(range).toHaveBeenCalled()
    expect((range.mock.calls[0] as unknown[])[2]).toBe(native ? 'card' : undefined)
  } finally {
    await p.close()
  }
  expect(destroyDevice).toHaveBeenCalledTimes(how === 'store failed' ? 2 : 1)
})

it('closing during native setup never opens a fallback device', async () => {
  const signal = new AbortController()
  probe.mockResolvedValueOnce({ config: { codec: 'avc1.640028' } })
  building.mockImplementationOnce(async () => { signal.abort(); throw signal.signal.reason })
  await expect(player({ native: true, signal: signal.signal, bytes: { size: 0, read: async () => new Uint8Array() }, record: recordText('ep-readings') })).rejects.toMatchObject({ name: 'AbortError' })
  expect(rendering).toHaveBeenCalledOnce()
  expect(destroyDevice).toHaveBeenCalledOnce()
})

it.for(['same', 'different codec', 'RGBA', 'device recovery'] as const)('locally judged shots require the same native decode: %s', async (how) => {
  const r = parse(recordText('ys-readings'))
  const index = {
    codec: 'V_MPEG4/ISO/AVC', priv: Uint8Array.of(1, 100, 0, how === 'different codec' ? 41 : 40), scale: 1_000_000, width: 1920, height: 1080, audio: [],
    blocks: Array.from({ length: r.media.frames }, (_, i) => ({ time: Math.round(i * 1001 / 24), key: !i, offset: i, size: 1 })),
  }
  const empty = nativeRecord(index, '')!
  const [first, second] = r.shots.filter((s) => s.moved)
  if (how !== 'RGBA') probe.mockResolvedValueOnce({ config: { codec: 'avc1.640028' } })
  if (how === 'device recovery') building.mockRejectedValueOnce(new Error('native unavailable'))
  const p = await player({
    bytes: { size: 0, read: async () => new Uint8Array() }, index, record: stringify(withShot(empty, first!)),
  })
  try {
    p.enter(second!)
    p.set({ ...START, value: 'keep' })
    p.seek(0)
    expect(p.local).toBe(how === 'same')
    const converted = p.plan().filter(([, wants]) => wants === 'convert').map(([a]) => a)
    expect(converted).toEqual(how === 'same' ? [first!.frames[0], second!.frames[0]] : [])
    expect(p.choices.length > 0).toBe(how === 'same')
  } finally {
    await p.close()
  }
})

it('closing interrupts a blocked read before waiting for the producer and frees the device once', async () => {
  const entered = Promise.withResolvers<void>()
  const stuck = Promise.withResolvers<never>()
  const cancel = () => stuck.reject(new DOMException('reader closed', 'AbortError'))
  range.mockImplementationOnce(async () => { entered.resolve(); return stuck.promise })
  closeSource.mockImplementation(cancel)
  const p = await open()
  await entered.promise
  const closing = p.close()
  try {
    expect(closeSource).toHaveBeenCalledOnce()
  } finally {
    cancel()
    await closing
  }
  await p.close()
  expect(p.stats().errors).toEqual([])
  expect(closeSource).toHaveBeenCalledOnce()
  expect(destroyDevice).toHaveBeenCalledOnce()
})

it('losing the device releases the reader even before a new canvas is available', async () => {
  const entered = Promise.withResolvers<void>()
  const stuck = Promise.withResolvers<never>()
  range.mockImplementationOnce(async () => { entered.resolve(); return stuck.promise })
  closeSource.mockImplementation(() => stuck.reject(new DOMException('reader closed', 'AbortError')))
  const p = await open()
  try {
    await entered.promise
    loss.resolve({ reason: 'unknown', message: 'test' })
    expect(await p.lost).toBe('unknown: test')
    expect(closeSource).toHaveBeenCalledOnce()
  } finally {
    stuck.reject(new Error('cleanup'))
    await p.close()
  }
  expect(p.stats().errors).toEqual([])
  expect(closeSource).toHaveBeenCalledOnce()
  expect(destroyDevice).toHaveBeenCalledOnce()
})

it('closing while the store has not answered needs no answer and never starts a read', async () => {
  const store = Promise.withResolvers<void>()
  const p = await player({ bytes: { size: 0, read: async () => new Uint8Array() }, record: recordText('ep-readings'), before: store.promise })
  const closing = p.close()
  try {
    await refresh()
    expect(destroyDevice).toHaveBeenCalledOnce()
  } finally {
    store.resolve()
    await closing
  }
  expect(range).not.toHaveBeenCalled()
})

it('the record sets the edge fill for every plan, including the first trial and a change of setting', async () => {
  // A scheduling delay during the trial would make the queue choose the original before this test sees a plan.
  vi.stubGlobal('performance', { timeOrigin: 0, now: () => 0 })
  for (const record of ['ep', 'ep-readings']) {
    const p = await open(monotonic(), record)
    try {
      p.seek(225_180)
      for (const value of ['skip', 'keep'] as const) {
        output.mockClear()
        if (value === 'keep') p.set({ ...START, value })
        await refresh()
        await refresh()
        expect(p.stats().errors).toEqual([])
        expect(output.mock.calls.length).toBeGreaterThan(1)
        expect(output.mock.calls.some(([plan]) => plan.own !== 0)).toBe(record === 'ep-readings')
        expect(p.stats().setting).not.toContain('edge strips')
      }
    } finally {
      await p.close()
    }
  }
})

it('keeps a shot original across a switch when its trial was too slow', async () => {
  let time = 0
  vi.stubGlobal('performance', { timeOrigin: 0, now: () => time })
  output.mockImplementationOnce(() => undefined).mockImplementationOnce(() => { time += 15 })
  const p = await open(monotonic(), 'ep-readings')
  try {
    p.seek(225_180)
    await refresh()
    await refresh()
    expect(p.stats().fellBack).toContainEqual(expect.objectContaining({ a: 5399, why: 'behind' }))
    output.mockClear()
    p.set({ ...START, value: 'keep' })
    await refresh()
    await refresh()
    expect(p.stats().errors).toEqual([])
    expect(p.stats().fellBack).toContainEqual(expect.objectContaining({ a: 5399, why: 'behind' }))
    expect(output).not.toHaveBeenCalled()
  } finally {
    await p.close()
  }
})

it('holds the play head before deciding the shots, even when that takes time', async () => {
  let wall = 0
  const p = await open(monotonic(() => wall))
  try {
    p.play()
    await refresh()
    expect(p.stats().playing).toBe(true)
    wall += 125
    p.set({ ...START, get value() { wall += 40; return 'keep' as const } })
    expect(p.stats()).toMatchObject({ playing: false, media: 125, buffering: true })
    await refresh()
    expect(p.stats()).toMatchObject({ playing: true, media: 125 })
  } finally {
    await p.close()
  }
})

it('a seek back after the last picture clears the end flag', async () => {
  const p = await open()
  try {
    p.seek(p.duration)
    await refresh()
    expect(p.stats().ended).toBe(true)
    p.seek(0)
    await refresh()
    expect(p.stats().ended).toBe(false)
  } finally {
    await p.close()
  }
})

it('rejects an unsupported codec before reserving a device for the film', async () => {
  vi.stubGlobal('VideoDecoder', { isConfigSupported: async () => ({ supported: false }) })
  await expect(open()).rejects.toThrow('video decoder refuses')
  expect(openDevice).not.toHaveBeenCalled()
})

it.for([true, false])('closing during the codec check never reopens or reports a stale error (supported %s)', async (supported) => {
  const entered = Promise.withResolvers<void>()
  const support = Promise.withResolvers<{ supported: boolean }>()
  vi.stubGlobal('VideoDecoder', { isConfigSupported: () => { entered.resolve(); return support.promise } })
  const messages: Out[] = []
  const handle = serve((m) => { messages.push(m) })
  const opening = handle({ type: 'open', file: new File([], 'ep.mkv'), record: recordText('ep-readings') })
  await entered.promise
  await handle({ type: 'close', id: 1 })
  const last = messages.length
  try {
    expect(messages.at(-1)).toEqual({ type: 'closed', id: 1 })
    support.resolve({ supported })
    await opening
    await new Promise((resolve) => setTimeout(resolve, 0))
    expect(messages.slice(last)).toEqual([])
    expect(range).not.toHaveBeenCalled()
    expect(openDevice).not.toHaveBeenCalled()
  } finally {
    support.resolve({ supported })
    await handle({ type: 'close', id: 2 })
  }
})

it('closing during pipeline compilation releases the device without waiting for the driver', async () => {
  const entered = Promise.withResolvers<void>(), resume = Promise.withResolvers<void>()
  building.mockImplementationOnce(async () => { entered.resolve(); await resume.promise })
  const messages: Out[] = []
  const handle = serve((m) => { messages.push(m) })
  const opening = handle({ type: 'open', file: new File([], 'ep.mkv'), record: recordText('ep-readings'), hold: true })
  await entered.promise
  try {
    await handle({ type: 'close', id: 3 })
    expect(destroyDevice).toHaveBeenCalledOnce()
  } finally {
    resume.resolve()
    await opening
  }
  expect(messages.at(-1)).toEqual({ type: 'closed', id: 3 })
  expect(destroyDevice).toHaveBeenCalledOnce()
  expect(range).not.toHaveBeenCalled()
})

it('a lost player waiting for a canvas stays closed even if the canvas arrives later', async () => {
  const messages: Out[] = []
  const handle = serve((m) => { messages.push(m) })
  const canvas = {} as OffscreenCanvas
  await handle({ type: 'open', file: new File([], 'ep.mkv'), record: recordText('ep-readings'), canvas, hold: true })
  loss.resolve({ reason: 'unknown', message: 'test' })
  await refresh()
  expect(messages.some((m) => m.type === 'lost')).toBe(true)
  await handle({ type: 'close', id: 4 })
  await handle({ type: 'canvas', canvas })
  await refresh()
  expect(openDevice).toHaveBeenCalledOnce()
  expect(destroyDevice).toHaveBeenCalledOnce()
  expect(unconfigure).not.toHaveBeenCalled()
  expect(messages.at(-1)).toEqual({ type: 'closed', id: 4 })
})

it('applies the latest setting received while the device is opening', async () => {
  const messages: Out[] = []
  const handle = serve((m) => { messages.push(m) })
  try {
    const opening = handle({ type: 'open', file: new File([], 'ep.mkv'), record: recordText('ep-readings'), values: START })
    await handle({ type: 'setting', values: { ...START, value: 'whole' } })
    await handle({ type: 'setting', values: { ...START, value: 'none' } })
    await opening
    await handle({ type: 'plan', id: 1 })
    expect(messages.find((m) => m.type === 'error')).toBeUndefined()
    expect(messages.find((m) => m.type === 'opened')?.value).toBe('none')
    const plan = messages.find((m) => m.type === 'plan')!.plan
    expect(plan.length).toBeGreaterThan(0)
    expect(plan.every(([, wants]) => wants === 'source')).toBe(true)
  } finally {
    await handle({ type: 'close', id: 2 })
  }
})

it('ordinary playback, seeks and changes of setting never copy a picture to the host', async () => {
  const p = await open()
  try {
    await refresh()
    p.seek(1200)
    await refresh()
    await refresh()
    for (const value of ['none', 'skip', 'keep', 'whole'] as const) {
      p.set({ ...START, value })
      await refresh()
    }
    expect(p.stats().seeks.filter((s) => s.picture)).toHaveLength(6)
    expect(readBack).not.toHaveBeenCalled()
    expect(await p.peek(5)).toBeUndefined()
  } finally {
    await p.close()
  }
})

it('the rig can request the first picture of one seek and releases it by the next seek', async () => {
  const p = await open()
  try {
    p.seek(1200, true)
    await refresh()
    await refresh()
    expect((await p.peek(1))?.picture).toEqual(p.stats().seeks[1]!.picture)
    expect((await p.peek(1))?.codes.byteLength).toBe(4)
    p.seek(0)
    await refresh()
    await refresh()
    expect(await p.peek(1)).toBeUndefined()
    expect(readBack).toHaveBeenCalledTimes(1)
  } finally {
    await p.close()
  }
})
