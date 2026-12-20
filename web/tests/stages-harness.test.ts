import type { Input, Output } from '../src/stream/messages.ts'

import { afterEach, expect, it, vi } from 'vite-plus/test'
import { stagesSession, takeSubmits, tapSubmits } from '../harness/stages.ts'
import { tapOn, tapStage, tapSubmit } from '../src/stages.ts'
import { arithmetic, askFused, fusedLine, fusedMode } from '../src/wgsl/arithmetic.ts'

// a session that, at the end, submits once and decides one shot
vi.mock('../src/stream/run.ts', () => ({
  session: (post: (m: Output) => void) => ({
    handle: (m: Input) => {
      if (m.type !== 'end') return
      if (tapOn()) tapSubmit({ where: 'card', kind: 'during', size: {}, ms: 1, clock: 'gpu' })
      if (tapOn()) tapStage('decision', { first: 0 })
      post({ type: 'shot', start: 0, end: 1, converted: false, reason: 'still', outputs: 0, held: 0, heldOutputs: [] })
    },
  }),
}))

const submit = (kind: string) => { if (tapOn()) tapSubmit({ where: 'evidence', kind, size: {}, ms: 1, clock: 'wall' }) }

afterEach(() => {
  tapSubmits(false)
  takeSubmits()
  askFused()
})

it('keeps the harness log of submits on after a session run with the tap off, and logs none of that session', async () => {
  tapSubmits(true)
  submit('before')
  const off = await stagesSession('', 1, null)
  expect(off.submits).toEqual([])
  submit('after')
  expect(takeSubmits().map((s) => s.kind)).toEqual(['before', 'after'])
})

it('adds the submits of a session run with the tap on to the harness log, and keeps the log on', async () => {
  tapSubmits(true)
  const on = await stagesSession('', 1, { on: true, power: 'default' })
  expect(on.submits.map((s) => s.kind)).toEqual(['during'])
  submit('after')
  expect(takeSubmits().map((s) => s.kind)).toEqual(['during', 'after'])
})

it('leaves the tap off after a session where the harness log was off', async () => {
  await stagesSession('', 1, { on: true, power: 'default' })
  expect(tapOn()).toBe(false)
  expect(takeSubmits()).toEqual([])
})

// (pin1, step 5c; step 5b's verifier V1) the page's mode of the fused step (tests/rig.ts: CADENCE_FUSED, askFused) is
// not the tap's: a stages session (which stops the tap at its start and end) and the harness log of submits (which asks
// the tap without `fused`) leave it as asked
it('keeps the mode of the fused step the page asked through stages sessions and the harness log', async () => {
  for (const mode of ['exact', 'card'] as const) {
    askFused(mode)
    await stagesSession('', 1, null)
    expect(fusedMode(), 'after a session with no ask').toBe(mode)
    await stagesSession('', 1, { on: true, power: 'default' })
    expect(fusedMode(), 'after a session with the tap on').toBe(mode)
    tapSubmits(true)
    expect(fusedMode(), 'with the harness log on').toBe(mode)
    await stagesSession('', 1, { on: true, power: 'low-power' })
    tapSubmits(false)
    expect(fusedMode(), 'after the harness log').toBe(mode)
    expect(arithmetic().startsWith(fusedLine(mode) + '\n')).toBe(true)
  }
})
