import { expect, it } from 'vite-plus/test'

import { storage } from '../../src/device.ts'
import { alignOn } from '../../src/seeds/align.ts'
import { recorder } from '../render/recorder.ts'

it('uploads one set of immutable steps per scale and block offset until release', async () => {
  const { g, made, calls } = recorder()
  const align = await alignOn(g.device)
  const b = storage(g.device, 16)
  const start = made.length
  const writes = () => calls.filter((line) => line.startsWith('writeBuffer ')).map((s) => s.split(' ').at(-1))
  const zoom = (scale: number) => {
    align.everywhere('Q', b, b, b, 1, 1, scale)
    align.everywhere('H', b, b, b, 1, 7, scale)
  }
  for (let pair = 0; pair < 7; pair++) zoom(2 / 255)
  expect(writes()).toHaveLength(12)
  zoom(3 / 255)
  expect(writes()).toHaveLength(22)
  for (let i = 0; i < 3; i++) {
    // Three pieces at offsets 0, 8 and 16. Only the first shares its step data with the zoom.
    align.chosen('translation', b, b, b, b, b, b, 1, 2 / 255, 17 * 1024)
    align.loadJobs(b, b, b, 1)
    align.storeJobs(b, b, b, 1)
  }
  expect(writes()).toHaveLength(44)
  expect(new Set(writes()).size).toBe(44)
  const first = made.slice(start)
  expect(first.every((u) => !u.destroyed)).toBe(true)
  align.release()
  expect(first.every((u) => u.destroyed)).toBe(true)
  zoom(2 / 255)
  expect(writes().slice(44)).toEqual(writes().slice(0, 12))
  align.release()
  expect(made.slice(start).every((u) => u.destroyed)).toBe(true)
})
