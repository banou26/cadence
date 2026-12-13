import { expect, it } from 'vite-plus/test'

import type { Seed } from '../../src/seeds/host.ts'
import type { Submitter } from '../../src/submit.ts'

import { storage } from '../../src/device.ts'
import { pacer } from '../../src/pace.ts'
import { IDENTITY_MATRIX, translation } from '../../src/seeds/host.ts'
import { seedsOn } from '../../src/seeds/index.ts'
import { submitter, tally } from '../../src/submit.ts'
import { recorder } from '../render/recorder.ts'

it('shares ranges across bands and keeps the mean through a pruning retry on the same pair', async () => {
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
  await engine.pairsPasses(frames, [seeds], [[0, 1]], 4 / 255, false, sub, tally(), undefined, 0)

  const names = new Map<string, string>()
  const sent: string[] = []
  for (const line of calls) {
    const p = /^createComputePipelineAsync (#\d+) (\S+) /.exec(line)
    if (p) names.set(p[1]!, p[2]!)
    const set = /^  setPipeline (#\d+)$/.exec(line)
    if (set) sent.push(names.get(set[1]!)!)
  }
  expect(sent).toEqual(['prepRange', 'energies', 'pattern', 'energies', 'pattern', 'prepAround', 'decisive', 'decisive'])
  expect(made.slice(before).filter((x) => !x.destroyed)).toEqual([])
})
