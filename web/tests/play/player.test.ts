import { afterEach, beforeEach, expect, it, vi } from 'vite-plus/test'

import { player } from '../../src/play/player.ts'
import { START } from '../../src/play/setting.ts'
import { stages } from '../../src/source/decode.ts'
import { recordText } from '../cases.ts'

// The real producer and refresh loop, with an instant decoder and a card that counts every read-back.
const readBack = vi.fn(async () => new ArrayBuffer(4))
const nothing = () => undefined
vi.mock('../../src/device.ts', () => ({
  open: async () => ({
    device: { lost: new Promise(() => {}), queue: { onSubmittedWorkDone: async () => {} }, destroy: nothing },
    uncaptured: [],
  }),
}))
vi.mock('../../src/play/mkv.ts', () => ({
  feedOfMkv: async () => ({ config: {}, index: { audio: [] } }),
}))
vi.mock('../../src/render/index.ts', () => ({
  engine: async () => ({ buffer: () => ({ destroy: nothing }), prepare: nothing, repeated: nothing, output: nothing, destroy: nothing }),
}))
vi.mock('../../src/source/index.ts', () => ({
  frameSource: async () => ({ range: async () => ({ verdict: 'frames', ms: stages() }), close: nothing }),
}))
vi.mock('../../src/submit.ts', () => ({
  submitter: () => ({ group: async () => {}, readBack }),
  tally: () => ({ submits: [], gpu: [] }),
}))

let tick: () => void
beforeEach(() => {
  readBack.mockClear()
  vi.stubGlobal('VideoDecoder', { isConfigSupported: async () => ({ supported: true }) })
  vi.stubGlobal('requestAnimationFrame', (f: () => void) => { tick = f })
})
afterEach(() => { vi.unstubAllGlobals() })

const open = () => player({ bytes: { size: 0, read: async () => new Uint8Array() }, record: recordText('ep-readings') })
const refresh = async () => {
  await new Promise((resolve) => setTimeout(resolve, 0))
  tick()
}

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
