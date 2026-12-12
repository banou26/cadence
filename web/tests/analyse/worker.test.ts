import type { Options } from '../../src/analyse/analyst.ts'
import type { Out } from '../../src/analyse/worker.ts'
import type { Index } from '../../src/play/mkv.ts'

import { beforeEach, expect, it, vi } from 'vite-plus/test'
import { serve } from '../../src/analyse/worker.ts'

const { opened, close, start, store, written } = vi.hoisted(() => ({
  opened: vi.fn(), close: vi.fn(), start: vi.fn(), store: vi.fn(), written: vi.fn(),
}))

vi.mock('../../src/analyse/store.ts', async (original) => ({
  ...await original<typeof import('../../src/analyse/store.ts')>(), storeOf: store,
}))
vi.mock('../../src/analyse/analyst.ts', () => ({
  analyst: async (o: Options) => {
    start(o)
    await o.known!({ frames: 12, codec: 'avc1.640028', hardware: false })
    o.entry({ frames: [0, 11], first: 0, outputs: 30, verdict: 'repeat', why: 'still' }, -1)
    return { stop: async () => {} }
  },
}))

const file = new File(['video'], 'private.mkv', { lastModified: 12345 })
const index: Index = {
  codec: 'V_MPEG4/ISO/AVC', priv: Uint8Array.of(1, 100, 0, 40), scale: 1_000_000, width: 1920, height: 1080, audio: [],
  blocks: Array.from({ length: 12 }, (_, i) => ({ time: Math.round(i * 1001 / 24), key: !i, offset: i, size: 1 })),
}

beforeEach(() => {
  vi.clearAllMocks()
  store.mockResolvedValue({ open: opened, add: written, close })
})

it('uses the supplied video index, with no reference decisions or filename in the cache', async () => {
  const messages: Out[] = []
  const handle = serve((m) => { messages.push(m) })
  const opening = handle({ type: 'open', file, index: true })
  await handle({ type: 'index', index })
  await opening
  await handle({ type: 'stop', id: 4 })
  expect(messages.map((m) => m.type)).toEqual(['opened', 'entry', 'stopped'])
  expect(start.mock.calls[0]![0]).toMatchObject({ local: { shots: [], media: { name: '' }, attempts: 0 }, oracle: undefined })
  expect(opened).toHaveBeenCalledOnce()
  expect(written).toHaveBeenCalledOnce()
  expect(JSON.stringify(written.mock.calls)).not.toContain(file.name)
  expect(close).toHaveBeenCalledOnce()
})

it('keeps measuring when IndexedDB is unavailable', async () => {
  const messages: Out[] = []
  store.mockRejectedValueOnce(new Error('storage disabled'))
  const handle = serve((m) => { messages.push(m) })
  await handle({ type: 'index', index })
  await handle({ type: 'open', file, index: true })
  await handle({ type: 'stop', id: 9 })
  expect(messages.map((m) => m.type)).toEqual(['opened', 'entry', 'stopped'])
  expect(written).not.toHaveBeenCalled()
})

it('a stop before the index arrives does not wait for it or start a decoder later', { timeout: 2000 }, async () => {
  const messages: Out[] = []
  const handle = serve((m) => { messages.push(m) })
  const opening = handle({ type: 'open', file, index: true })
  const stopping = handle({ type: 'stop', id: 7 })
  await Promise.all([opening, stopping])
  await handle({ type: 'index', index })
  expect(start).not.toHaveBeenCalled()
  expect(messages).toEqual([{ type: 'stopped', id: 7 }])
})
