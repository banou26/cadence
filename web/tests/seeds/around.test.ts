import { expect, it } from 'vite-plus/test'

import type { Seed } from '../../src/seeds/host.ts'
import type { Submitter } from '../../src/submit.ts'

import { storage } from '../../src/device.ts'
import { pacer } from '../../src/pace.ts'
import { IDENTITY_MATRIX, translation } from '../../src/seeds/host.ts'
import { samplePositions, seedsOn } from '../../src/seeds/index.ts'
import { submitter, tally } from '../../src/submit.ts'
import { recorder } from '../render/recorder.ts'

it.for([false, true])('shares ranges and keeps only final cells through a pruning retry (keep %s)', async (keep) => {
  const { g, calls, made } = recorder()
  const positions = samplePositions(g.device)
  const engine = await seedsOn(g, positions)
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
  engine.destroy()
  expect(made.filter((b) => !b.destroyed)).toHaveLength(keep ? 4 : 3)
  expect(made[0]!.destroyed).toBe(false)
  positions.destroy()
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

it.for([false, true])('shares a cover read only after refinement and retries each reduced set, cells %s', async (keep) => {
  const r = recorder()
  const { device } = r.g
  const engine = await seedsOn(r.g)
  const frames = Array.from({ length: 5 }, () => storage(device, 16))
  const start = r.made.length
  const seeds = [3, 4, 2, 2].map((n) => Array.from({ length: n }, (_, k): Seed =>
    k ? { model: 'translation', matrix: translation(k, 0) } : { model: 'identity', matrix: IDENTITY_MATRIX }))
  const table = (n: number, ...ids: number[]) => {
    const words = new Uint32Array(1 << n)
    for (const k of ids) words[1 << k] = 20000
    return words
  }
  const counts = (...values: number[]) => {
    const words = new Uint32Array(16)
    words.set(values)
    return words
  }
  const matrices = new Float32Array(104)
  for (let k = 0; k < 4; k++) matrices.set([1, 0, 0.125 * k, 0, 1, 0], 8 * k)
  const correct = new Uint32Array(matrices.buffer), wrong = new Uint32Array(104).fill(0x7fc00000)
  const replies = [
    [table(3, 1, 2), table(4, 1, 2, 3), table(2, 1), table(2, 1)],
    [counts(5000, 5000, 5000), counts(5000, 5000, 5000, 5000), counts(5000, 5000), counts(5000, 5000)],
    [Uint32Array.of(64, 1, 64, 0)],
    [table(3, 1, 2), table(4, 1, 3), table(2), table(2, 1),
      counts(8000, 100, 9000), correct, counts(9999, 9999, 9999, 9999), wrong, counts(9999, 9999), wrong, counts(8200, 43333), correct],
    [counts(8300, 21111), correct, counts(8400, 100, 22000), correct],
    [counts(8500, 32222), correct],
  ]
  const sub: Submitter = {
    ...submitter(r.g, pacer()),
    readBack: async (_t, entries) => {
      const blocks = replies.shift()!
      expect(entries.map(([, n]) => n)).toEqual(blocks.map((b) => b.byteLength))
      return Uint32Array.from(blocks.flatMap((b) => [...b])).buffer
    },
  }
  const debug: Record<string, unknown>[] = []
  const got = await engine.pairsPasses(frames, seeds, seeds.map((_, q) => [q, q + 1]), 0.02, keep, sub, tally(), debug, 1)
  expect(replies).toHaveLength(0)
  expect(got.result.map((list) => list?.map((c) => c.support))).toEqual([[8300, 21111], [8500, 32222], undefined, [8200, 43333]])
  expect(got.result.map((list) => list?.[1]?.matrix)).toEqual([translation(240, 0), translation(360, 0), undefined, translation(120, 0)])
  expect(debug.filter((p) => p.pass === 1 && 'prunes' in p).map((p) => p.prunes)).toEqual([
    [[8000, 100, 9000], [8300, 21111]], [[8400, 100, 22000], [8500, 32222]], [], [[8200, 43333]],
  ])
  if (keep) expect(seeds.map((_, q) => got.cells?.[q]?.size)).toEqual([3 * 129600, 3 * 129600, undefined, 2 * 129600])
  for (const cell of got.cells ?? []) cell?.destroy()
  expect(r.stale).toEqual([])
  expect(r.made.slice(start).filter((b) => !b.destroyed)).toEqual([])
  for (const frame of frames) frame.destroy()
})

it('releases speculative cells and the segment if the combined read fails', async () => {
  const r = recorder()
  const engine = await seedsOn(r.g)
  const frames = [storage(r.g.device, 16), storage(r.g.device, 16)]
  const start = r.made.length, stop = new Error('read interrupted')
  const seeds: Seed[] = [{ model: 'identity', matrix: IDENTITY_MATRIX }, { model: 'translation', matrix: translation(3, 0) }]
  const sub: Submitter = {
    ...submitter(r.g, pacer()),
    readBack: async (_t, entries) => {
      if (entries.length > 1) throw stop
      return new Uint32Array(entries[0]![1] / 4).fill(2000).buffer
    },
  }
  await expect(engine.pairsPasses(frames, [seeds], [[0, 1]], 0.02, true, sub, tally(), undefined, 1)).rejects.toBe(stop)
  // The energy table and the final two cell grids are the same size.
  expect(r.made.slice(start).filter((b) => b.bytes === 2 * 129600)).toHaveLength(2)
  expect(r.made.slice(start).filter((b) => !b.destroyed)).toEqual([])
  expect(r.stale).toEqual([])
  for (const frame of frames) frame.destroy()
})

it.for(['lists', 'union', 'counts', 'refine', 'zoom'] as const)('retires alignment uniforms when interrupted at %s on the same scanner', async (at) => {
  const r = recorder()
  const engine = await seedsOn(r.g)
  const frames = [storage(r.g.device, 16), storage(r.g.device, 16)]
  const seeds: Seed[] = [{ model: 'identity', matrix: IDENTITY_MATRIX }, { model: 'translation', matrix: translation(1, 0) }]
  const stop = new Error('interrupted')
  if (at === 'lists') {
    const create = r.g.device.createBuffer.bind(r.g.device)
    let marks = false
    r.g.device.createBuffer = (d) => {
      if (marks) {
        marks = false
        throw stop
      }
      marks = d.size === 131072 * 4
      return create(d)
    }
  }
  try {
    for (let i = 1; i <= 5; i++) {
      let reads = 0
      const before = r.made.length
      const sub: Submitter = {
        ...submitter(r.g, pacer()),
        group: async (name) => {
          if (name === 'union' && at === 'union') throw stop
        },
        fixed: async () => {},
        series: async () => { throw stop },
        readBack: async (_t, entries) => {
          const words = new Uint32Array(entries.reduce((n, [, bytes]) => n + bytes / 4, 0))
          if (at === 'zoom') return words.buffer
          if (reads === 0) words[2] = 20000
          if (reads === 1) words.set([20000, 3000])
          if (reads === 2) {
            if (at === 'counts') throw stop
            words.set([64, 1, 64, 0])
          }
          reads++
          return words.buffer
        },
      }
      const work = at === 'zoom'
        ? engine.seedsFor(frames, [[0, 1]], sub, tally())
        : engine.pairsPasses(frames, [seeds], [[0, 1]], i / 255, true, sub, tally())
      await expect(work).rejects.toBe(stop)
      const fresh = r.made.slice(before)
      if (at === 'lists' || at === 'union' || at === 'counts') expect(fresh.some((b) => b.bytes === 131072 * 4)).toBe(true)
      if (at === 'refine' || at === 'zoom') expect(fresh.some((b) => b.bytes === 10 * 256)).toBe(true)
      // The transform's fixed, per-device settings outlive the first call.
      if (i > 1) expect(fresh.filter((b) => !b.destroyed)).toEqual([])
    }
  } finally {
    for (const frame of frames) frame.destroy()
  }
  expect(r.stale).toEqual([])
})

it.for(['energies', 'bound', 'rbest', 'quantile'] as const)('drops temporary buffers on an interrupted %s pass', async (at) => {
  const r = recorder()
  const engine = await seedsOn(r.g)
  const frames = [storage(r.g.device, 16), storage(r.g.device, 16)]
  const seeds: Seed[] = [{ model: 'identity', matrix: IDENTITY_MATRIX }, { model: 'translation', matrix: translation(1, 0) }]
  const stop = new Error('stopped')
  const sub: Submitter = {
    ...submitter(r.g, pacer()),
    group: async (name) => { if (name === at) throw stop },
    fixed: async () => {},
    series: async () => {},
    readBack: async (_t, entries) => new ArrayBuffer(entries.reduce((n, [, bytes]) => n + bytes, 0)),
  }
  // Warm the scanner's persistent settings before counting temporary buffers.
  for (let i = 0; i < 2; i++) {
    const start = r.made.length
    const work = at === 'energies' ? engine.pairsPasses(frames, [seeds], [[0, 1]], 0.02, true, sub, tally())
      : at === 'bound' ? engine.bounds(frames, [[0, 1]], 0.02, sub, tally())
        : engine.noise(frames, [20000], sub, tally(), new Map())
    await expect(work).rejects.toBe(stop)
    if (i) expect(r.made.slice(start).filter((b) => !b.destroyed)).toEqual([])
  }
  for (const frame of frames) frame.destroy()
  expect(r.stale).toEqual([])
})

it('releases earlier grids if a later motion segment is cancelled', async () => {
  const r = recorder()
  const engine = await seedsOn(r.g)
  const frames = [storage(r.g.device, 16), storage(r.g.device, 16)]
  const seeds: Seed[] = [{ model: 'identity', matrix: IDENTITY_MATRIX }, { model: 'translation', matrix: translation(1, 0) }]
  const linked = Array.from({ length: 65 }, (): [number, number] => [0, 1])
  const stop = new Error('second segment')
  const start = r.made.length
  let groups = 0
  const sub: Submitter = {
    ...submitter(r.g, pacer()),
    group: async (name) => {
      if (name === 'energies' && ++groups === 2) {
        const grids = r.made.slice(start).filter((b) => !b.destroyed && b.bytes === 2 * 129600)
        // 64 retained grids, plus the new segment's energy table.
        expect(grids).toHaveLength(65)
        throw stop
      }
    },
    readBack: async (_t, entries) => {
      const words = new Uint32Array(entries.reduce((n, [, size]) => n + size / 4, 0))
      words.fill(20000)
      return words.buffer
    },
  }
  await expect(engine.pairsPasses(frames, linked.map(() => seeds), linked, 0.02, true, sub, tally(), undefined, 0)).rejects.toBe(stop)
  expect(r.made.slice(start).filter((b) => !b.destroyed)).toEqual([])
  for (const frame of frames) frame.destroy()
})
