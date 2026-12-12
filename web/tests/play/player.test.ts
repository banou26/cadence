import { afterEach, beforeEach, expect, it, vi } from 'vite-plus/test'

import type { Plan } from '../../src/render/host.ts'

import { player } from '../../src/play/player.ts'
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
let loss: ReturnType<typeof Promise.withResolvers<GPUDeviceLostInfo>>
const nothing = () => undefined
vi.mock('../../src/device.ts', () => ({
  open: async () => ({
    device: { lost: loss.promise, queue: { onSubmittedWorkDone: async () => {} }, destroy: destroyDevice },
    uncaptured: [],
  }),
}))
vi.mock('../../src/play/mkv.ts', () => ({
  fileBytes: () => ({ size: 0 }),
  feedOfMkv: async () => ({ config: {}, index: { audio: [] } }),
}))
vi.mock('../../src/render/index.ts', () => ({
  engine: async () => ({ buffer: () => ({ destroy: nothing }), prepare: nothing, repeated: nothing, output, destroy: nothing }),
}))
vi.mock('../../src/source/index.ts', () => ({
  frameSource: async () => ({ range, close: closeSource }),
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
