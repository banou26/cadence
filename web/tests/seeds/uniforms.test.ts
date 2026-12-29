import { expect, it, vi } from 'vite-plus/test'

import { storage } from '../../src/device.ts'
import { lossInvs } from '../../src/link/measure.ts'
import { alignOn, SMALL } from '../../src/seeds/align.ts'
import { encode, fnv, recorder, watch } from '../render/recorder.ts'

it('reuses the chosen point capacity for union bits and covers every segment, including the last', async () => {
  const { g, calls } = recorder()
  const align = await alignOn(g.device)
  const list = align.lists()
  const mask = storage(g.device, 16)
  encode(g, align.union([{ bits: 2, mask }, { bits: 4, mask }], list.marks, list.rows, list.points, list.header))
  expect(list.marks.size).toBe(list.points.size)
  expect(list.marks.size).toBe(131072 * 4)
  expect(list.rows.size).toBe((2 + 16) * 540 * 4)
  expect(calls.filter((line) => line.startsWith('  dispatchWorkgroups'))).toEqual([
    '  dispatchWorkgroups 8 34', '  dispatchWorkgroups 8 34', '  dispatchWorkgroups 8 34',
    '  dispatchWorkgroups 135 1', '  dispatchWorkgroups 1 1', '  dispatchWorkgroups 135 1',
  ])
  align.release()
})

it('reads the shared point list once and keeps the packed weights of the pair for every step', async () => {
  const r = recorder()
  const align = await alignOn(r.g.device)
  const list = align.lists(), data = storage(r.g.device, 16)
  using bindings = vi.spyOn(r.device, 'createBindGroup')
  const { steps } = align.chosen('translation', data, data, list, data, 1, 0.01, 30000)
  encode(r.g, align.loadJobs(data, data, data, 1, data, list, 30000), ...steps.flat())
  const groups = bindings.mock.calls.map(([d]) => new Map([...d.entries].map((e) => [e.binding, (e.resource as GPUBufferBinding).buffer])))
  const loads = groups.filter((g) => g.get(4) === list.points)
  expect(loads).toHaveLength(1)
  expect(loads[0]!.get(10)).toBe(list.marks)
  const sums = groups.filter((g) => g.get(8) === list.header && g.has(7))
  expect(sums.length).toBeGreaterThan(0)
  for (const sum of sums) {
    expect(sum.has(4)).toBe(false)
    expect(sum.get(5)).toBe(list.marks)
  }
  align.release()
})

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
  expect(writes()).toHaveLength(3)
  zoom(3 / 255)
  expect(writes()).toHaveLength(4)
  for (let i = 0; i < 3; i++) {
    // Three pieces at offsets 0, 8 and 16. Only the first shares its step data with the zoom.
    align.chosen('translation', b, b, list, b, 1, 2 / 255, 17 * 1024)
    align.loadJobs(b, b, b, 1, b, list, 17 * 1024)
    align.storeJobs(b, b, b, 1)
  }
  expect(writes()).toHaveLength(8)
  expect(new Set(writes()).size).toBe(8)
  const first = made.slice(start)
  expect(first.every((u) => !u.destroyed)).toBe(true)
  align.release()
  expect(first.every((u) => u.destroyed)).toBe(true)
  zoom(2 / 255)
  expect(writes().slice(8)).toEqual(writes().slice(0, 3))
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
  const steps = new Uint8Array(10 * 256)
  lossInvs(scale, 10).forEach((inv, it) => {
    const d = new DataView(new ArrayBuffer(16))
    d.setFloat32(0, inv, true)
    d.setUint32(4, it, true)
    d.setUint32(8, 0, true)
    steps.set(new Uint8Array(d.buffer), it * 256)
  })
  expect(writes).toHaveLength(2)
  expect(writes[1]).toBe(`${steps.length} ${fnv(steps)}`)
  align.release()
})

it('reuses each zoom binding for all ten updates of one pair', async () => {
  const r = recorder()
  const align = await alignOn(r.g.device)
  const b = storage(r.g.device, 16)
  encode(r.g, ...align.everywhere('H', b, b, b, 1, 7, 2 / 255, SMALL))
  expect(r.calls.filter((s) => s.startsWith('createBindGroup '))).toHaveLength(4)
  expect(r.calls.filter((s) => s.startsWith('  dispatchWorkgroups '))).toHaveLength(40)
  align.release()
  b.destroy()
  expect(r.stale).toEqual([])
})

it('in pieces, sends every block of a step once and in order, and solves after the last', async () => {
  const r = recorder()
  const sums = watch(r, 1, true)
  const align = await alignOn(r.g.device)
  const b = storage(r.g.device, 16)
  const list = align.lists()
  // The steps of one run: the blocks sent before each solve, the jobs of each dispatch and the most blocks at once.
  const stepsOf = (run: () => void) => {
    const from = r.calls.length
    run()
    const steps: { it: number, blocks: number[], jobs: number[], most: number }[] = []
    let open = { blocks: [] as number[], jobs: [] as number[], most: 0 }
    let given: number[][] = []
    for (const { label, words, across, down } of sums(from)) {
      const [scale, it, first] = words
      if (label === 'solve') {
        // every piece read the loss scale and the number of the step it belongs to
        expect(given).toEqual(given.map(() => [scale, it]))
        steps.push({ it: it!, ...open })
        open = { blocks: [], jobs: [], most: 0 }
        given = []
      } else {
        given.push([scale!, it!])
        open.blocks.push(...Array.from({ length: across }, (_, x) => first! + x))
        open.jobs.push(down)
        open.most = Math.max(open.most, across)
      }
    }
    expect(open.blocks).toEqual([])
    return steps
  }
  const all = (n: number) => Array.from({ length: n }, (_, i) => i)
  const zoom = (most?: number) => stepsOf(() => encode(r.g, ...align.everywhere('H', b, b, b, 1, 7, 2 / 255, most)))
  const refine = (length: number, units: number, most?: number) =>
    stepsOf(() => encode(r.g, ...align.chosen('similarity', b, b, list, b, 3, 2 / 255, length, units, most).steps.flat()))
  for (const [blocks, run] of [
    [73, zoom],
    // 131,071 points are 128 blocks: at once, and as the pace cuts them by 40 and by 5
    [128, (most?: number) => refine(131071, 1000, most)],
    [128, (most?: number) => refine(131071, 120, most)],
    [128, (most?: number) => refine(131071, 15, most)],
    [1, (most?: number) => refine(1, 1000, most)],
  ] as const) {
    const whole = run(), small = run(SMALL)
    expect(small.map((s) => s.it)).toEqual(all(10))
    for (const s of [...whole, ...small]) expect(s.blocks).toEqual(all(blocks))
    for (const s of small) expect(s.most).toBeLessThanOrEqual(SMALL)
    for (const s of small) expect(s.jobs.every((n) => n === whole[0]!.jobs[0])).toBe(true)
  }
  // a piece of the pace no larger than ours is the same both ways, and says so
  const largest = (length: number, units: number) => align.chosen('similarity', b, b, list, b, 3, 2 / 255, length, units, SMALL).largest
  expect([largest(131071, 1000), largest(131071, 120), largest(131071, 96), largest(131071, 15), largest(32769, 1000), largest(32768, 1000), largest(1, 1000)])
    .toEqual([128, 40, 32, 5, 33, 32, 1])
  align.release()
})
