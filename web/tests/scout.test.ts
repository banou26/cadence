import { expect, it } from 'vite-plus/test'

import { storage } from '../src/device.ts'
import { PIXELS } from '../src/host.ts'
import { scout } from '../src/scout/index.ts'
import { recorder } from './render/recorder.ts'

it('makes the lists of the still test only for a run that tests stillness, and only once', async () => {
  const { g, made } = recorder()
  const lists = () => made.filter((m) => m.bytes === 8 * Math.ceil(PIXELS / 7) * 4 || m.bytes === 8 * 256 * 4)
  const s = await scout(g)
  const frames = Array.from({ length: 6 }, () => storage(g.device, 16))
  expect((await s.run(frames, undefined, { deferStill: true })).still).toBeUndefined()
  expect(lists()).toHaveLength(0)
  expect((await s.run(frames)).still?.pairs).toHaveLength(8)
  expect((await s.run(frames)).verdict).toBe('still')
  expect(lists()).toHaveLength(2)
  expect(lists().some((m) => m.destroyed)).toBe(false)
})
