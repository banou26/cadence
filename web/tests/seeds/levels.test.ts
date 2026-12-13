import { expect, it } from 'vite-plus/test'

import type { Seed } from '../../src/seeds/host.ts'
import type { Submitter } from '../../src/submit.ts'

import { storage } from '../../src/device.ts'
import { pacer } from '../../src/pace.ts'
import { IDENTITY_MATRIX, translation } from '../../src/seeds/host.ts'
import { seedsOn } from '../../src/seeds/index.ts'
import { submitter, tally } from '../../src/submit.ts'
import { recorder } from '../render/recorder.ts'

it.for(['zoom', 'chosen'])('reuses only the two current source levels in %s refinement', async (mode) => {
  const { g } = recorder()
  const { device } = g
  const names = new Map<GPUBindGroupLayout, string>()
  const compile = device.createComputePipelineAsync.bind(device)
  device.createComputePipelineAsync = async (descriptor) => {
    const p = await compile(descriptor)
    names.set(p.getBindGroupLayout(0), p.label)
    return p
  }
  const engine = await seedsOn(g)
  const frames = Array.from({ length: 8 }, () => storage(device, 16))
  const list: [number, number][] = [[0, 1], [1, 2], [2, 3], [5, 6], [5, 6], [6, 5], [7, 6]]
  const half: number[] = [], quarter: number[] = [], reads: string[][] = []
  const levels = new Map<GPUBuffer, string>()
  const bind = device.createBindGroup.bind(device)
  let refining = mode === 'chosen'
  device.createBindGroup = (descriptor) => {
    if (refining) {
      const buffers: GPUBuffer[] = []
      for (const e of descriptor.entries) buffers[e.binding] = (e.resource as GPUBufferBinding).buffer
      const name = names.get(descriptor.layout)
      if (name === 'halveFrame') {
        const n = frames.indexOf(buffers[0]!)
        half.push(n)
        levels.set(buffers[2]!, 'H' + n)
      } else if (name === 'halveMap') {
        const n = Number(levels.get(buffers[1]!)!.slice(1))
        quarter.push(n)
        levels.set(buffers[2]!, 'Q' + n)
      } else if (name === 'sums') {
        reads.push([levels.get(buffers[2]!)!, levels.get(buffers[3]!)!])
      }
    }
    return bind(descriptor)
  }
  const sub: Submitter = {
    ...submitter(g, pacer()),
    readBack: async (_t, entries) => {
      refining = true
      // Keep one translation in every pair and fit all chosen points in a single piece.
      const words = new Uint32Array(entries.reduce((n, [, size]) => n + size / 4, 0))
      if (mode === 'chosen') words.fill(4096)
      return words.buffer
    },
  }
  if (mode === 'zoom') await engine.seedsFor(frames, list, sub, tally())
  else {
    const seeds: Seed[] = [{ model: 'identity', matrix: IDENTITY_MATRIX }, { model: 'translation', matrix: translation(2, 0) }]
    await engine.pairsPasses(frames, list.map(() => seeds), list, 4 / 255, false, sub, tally(), undefined, 1)
  }
  expect(half).toEqual([0, 1, 2, 3, 5, 6, 7])
  expect(quarter).toEqual(mode === 'zoom' ? half : [])
  expect(levels.size).toBe(mode === 'zoom' ? 4 : 2)
  const passes = mode === 'zoom' ? ['Q', 'H'] : ['H']
  expect(reads).toEqual(list.flatMap(([a, b]) => passes.flatMap((p) => Array.from({ length: 10 }, () => [p + a, p + b]))))
})
