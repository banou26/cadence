import { expect, it } from 'vite-plus/test'

import type { Seed } from '../../src/seeds/host.ts'
import type { Submitter } from '../../src/submit.ts'

import { storage } from '../../src/device.ts'
import { pacer } from '../../src/pace.ts'
import { IDENTITY_MATRIX, translation } from '../../src/seeds/host.ts'
import { seedsOn } from '../../src/seeds/index.ts'
import { submitter, tally } from '../../src/submit.ts'
import { recorder } from '../render/recorder.ts'

it.for([false, true])('shares ranges and keeps only final cells through a pruning retry (keep %s)', async (keep) => {
  const { g, calls, made } = recorder()
  const engine = await seedsOn(g)
  const frames = [storage(g.device, 16), storage(g.device, 16)]
  const before = made.length
  let pass = 0
  const sub: Submitter = {
    ...submitter(g, pacer()),
    readBack: async (_t, entries) => {
      const buffer = new ArrayBuffer(entries.reduce((n, [, size]) => n + size, 0))
      const words = new Uint32Array(buffer)
      // Keep two alternatives to the identity, then prune one for insufficient support.
      if (pass++ === 0) words[2] = words[4] = 20_000
      else words.set([20_000, 20_000, 100])
      return buffer
    },
  }
  const seeds: Seed[] = [{ model: 'identity', matrix: IDENTITY_MATRIX }]
  for (let x = 1; x <= 5; x++) seeds.push({ model: 'translation', matrix: translation(x, 0) })
  const { cells, result } = await engine.pairsPasses(frames, [seeds], [[0, 1]], 4 / 255, keep, sub, tally(), undefined, 0)
  expect(result[0]).toHaveLength(2)
  // Three candidates reached the last cover. Pruning can only reduce that count.
  expect(cells?.[0]?.size).toBe(keep ? 3 * 32400 * 4 : undefined)
  cells?.[0]?.destroy()

  const names = new Map<string, string>()
  const sent: string[] = []
  const groups: string[] = []
  for (const line of calls) {
    const p = /^createComputePipelineAsync (#\d+) (\S+) /.exec(line)
    if (p) names.set(p[1]!, p[2]!)
    const set = /^  setPipeline (#\d+)$/.exec(line)
    if (set) sent.push(names.get(set[1]!)!)
    if (sent.at(-1) === 'energies' && line.startsWith('  dispatchWorkgroups ')) groups.push(line.trim())
  }
  expect(sent).toEqual(['prepRange', 'energies', 'energies', 'prepAround', 'decisive', 'decisive'])
  // One group takes 42 complete cells with six candidates. The bands contain 68 and 67 rows.
  expect(groups).toEqual(['dispatchWorkgroups 389 1 1', 'dispatchWorkgroups 383 1 1'])
  expect(made.slice(before).filter((x) => !x.destroyed)).toEqual([])
})

it.for(['cover', 'prune'] as const)('releases every cell when only the identity survives %s', async (step) => {
  const { g, made } = recorder()
  const engine = await seedsOn(g)
  const frames = [storage(g.device, 16), storage(g.device, 16)]
  const before = made.length
  let reads = 0
  const sub: Submitter = {
    ...submitter(g, pacer()),
    readBack: async (_t, entries) => {
      const words = new Uint32Array(entries.reduce((n, [, bytes]) => n + bytes / 4, 0))
      if (reads++ === 0 && step === 'prune') words[2] = 20_000
      return words.buffer
    },
  }
  const seeds: Seed[] = [{ model: 'identity', matrix: IDENTITY_MATRIX }, { model: 'translation', matrix: translation(2, 0) }]
  const { cells, result } = await engine.pairsPasses(frames, [seeds], [[0, 1]], 4 / 255, true, sub, tally(), undefined, 0)
  expect(reads).toBe(step === 'prune' ? 2 : 1)
  expect(result[0]).toBeUndefined()
  expect(cells?.[0]).toBeUndefined()
  expect(made.slice(before).filter((b) => !b.destroyed)).toEqual([])
})

it('shares settings, updates both index lists through pruning, then reuses unchanged prefixes', async () => {
  const { g, device, made } = recorder()
  const engine = await seedsOn(g)
  const frames = Array.from({ length: 5 }, () => storage(g.device, 16))
  const candidates = new Set<GPUBuffer>()
  const writes: number[][] = []
  const params = new Set<GPUBuffer>()
  const start = made.length
  const queue = device.queue as unknown as GPUQueue
  const save = queue.writeBuffer.bind(queue)
  queue.writeBuffer = (buffer, offset, data, from, size) => {
    if (buffer.size === 544) {
      candidates.add(buffer)
      if (offset) writes.push([offset, ...Array.from((data as Uint32Array).subarray(from!, from! + size!))])
    } else if (buffer.size === 64 && (buffer.usage & GPUBufferUsage.UNIFORM)) params.add(buffer)
    save(buffer, offset, data, from, size)
  }
  let call = 0
  const sub: Submitter = {
    ...submitter(g, pacer()),
    readBack: async (_t, entries) => {
      const words = new Uint32Array(entries.reduce((n, [, bytes]) => n + bytes / 4, 0))
      if (call === 0) {
        for (let i = 0; i < entries.length; i++) words[i * 16 + 2] = words[i * 16 + 8] = 20000
      } else if (call === 1) {
        for (let i = 0; i < entries.length; i++) words.set([20000, 100, 20000], i * 16)
      } else words.fill(4096)
      call++
      return words.buffer
    },
  }
  const seeds: Seed[] = [{ model: 'identity', matrix: IDENTITY_MATRIX }]
  for (let x = 1; x <= 3; x++) seeds.push({ model: 'translation', matrix: translation(2 * x, 0) })
  const pairs: [number, number][] = [[0, 1], [1, 2], [2, 3], [3, 4]]
  const { result } = await engine.pairsPasses(frames, pairs.map(() => seeds), pairs, 4 / 255, false, sub, tally())
  expect(result.map((x) => x?.length)).toEqual([2, 2, 2, 2])
  expect(candidates.size).toBe(4)
  expect(writes).toEqual([[416, 0, 1, 3], [416, 0, 3], [480, 0, 3], [416, 0, 1]].flatMap((v) => Array.from({ length: 4 }, () => v)))
  expect(params.size).toBeLessThan(16)
  expect(made.slice(start).filter((b) => !b.destroyed)).toEqual([])
})
