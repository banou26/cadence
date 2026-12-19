import { expect, it } from 'vite-plus/test'

import { storage } from '../../src/device.ts'
import { lossInvs } from '../../src/link/measure.ts'
import { alignOn } from '../../src/seeds/align.ts'
import { encode, fnv, recorder } from '../render/recorder.ts'

it('loads all job weights once per pair, including a partial last group or no points', async () => {
  const { g, calls, made } = recorder()
  const align = await alignOn(g.device)
  const list = align.lists()
  const b = storage(g.device, 16)
  const initial = made.length
  for (const length of [0, 64, 65, 131071]) {
    encode(g, align.loadJobs(b, b, b, 2, b, list, length))
  }
  expect(calls.filter((line) => line.startsWith('  dispatchWorkgroups'))).toEqual([
    '  dispatchWorkgroups 1 1', '  dispatchWorkgroups 1 1',
    '  dispatchWorkgroups 2 1', '  dispatchWorkgroups 2048 1',
  ])
  // Only the shared call uniform is new. The list already has room for the weights.
  expect(made.slice(initial)).toHaveLength(1)
  align.release()
})

it('uploads one set of immutable steps per scale and block offset until release', async () => {
  const { g, made, calls } = recorder()
  const align = await alignOn(g.device)
  const b = storage(g.device, 16)
  const list = align.lists()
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
    align.chosen('translation', b, b, list, b, 1, 2 / 255, 17 * 1024)
    align.loadJobs(b, b, b, 1, b, list, 17 * 1024)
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

it('writes each zoom step\'s loss scale as the alignments read it: lossInvs of ten steps, the step, the offset', async () => {
  // (pin1-1, the repair) f32(1 / (scale 8 ** (1 - it / 9))) from the baked table, at the step's own index
  const { g, calls } = recorder()
  const align = await alignOn(g.device)
  const b = storage(g.device, 16)
  const scale = 2 / 255
  const at = calls.length
  align.everywhere('Q', b, b, b, 1, 1, scale)
  const writes = calls.slice(at).filter((line) => line.startsWith('writeBuffer ')).map((s) => s.split(' ').slice(-2).join(' '))
  const steps = lossInvs(scale, 10).map((inv, it) => {
    const d = new DataView(new ArrayBuffer(16))
    d.setFloat32(0, inv, true)
    d.setUint32(4, it, true)
    d.setUint32(8, 0, true)
    return `16 ${fnv(new Uint8Array(d.buffer))}`
  })
  expect(writes).toHaveLength(11)
  expect(writes.slice(1)).toEqual(steps)
  align.release()
})
