/// <reference types="node" />
import type { Output } from '../../src/stream/messages.ts'

import { createHash } from 'node:crypto'
import { expect, it } from 'vite-plus/test'
import { checkCorpusRun, corpusCases, sendClip, verifyClip } from './corpus.ts'

type Clip = Parameters<typeof checkCorpusRun>[0]
type Plans = Extract<Output, { type: 'plans' }>

const data = Uint8Array.of(1, 2, 3)
const moved = { start: 0, end: 1, converted: true, reason: 'moved' }
const refused = { start: 1, end: 2, converted: false, reason: 'no moving track' }
const plan = { start: 0, end: 1, outputs: 60, heldOutputs: [4, 8] }
const pan = { type: 'shot' as const, ...moved, ...plan, held: 2 }
const still = { type: 'shot' as const, ...refused, outputs: 0, held: 0, heldOutputs: [] }
const final = { revision: 1, plans: [plan], decisions: [{ ...moved, independentPercent: 1.25 }, refused] }
const clip: Clip = {
  id: 'a', sha256: createHash('sha256').update(data).digest('hex'), initBytes: 1, pts: 0,
  sizes: [2], decoder: 'webcodecs', shots: [pan, still], final,
}
const ready = { type: 'ready' as const, decoder: clip.decoder }
const receipt = { type: 'received' as const, bytes: 2 }
const provisional: Plans = { type: 'plans', ...final }
const settled: Plans = { ...provisional, settled: true }

const reported = (reference = clip) => {
  const check = checkCorpusRun(reference)
  for (const m of [receipt, { ...ready, decoder: reference.decoder }, ...reference.shots]) expect(check(m)).toBe(false)
  return check
}

it('limits each browser transfer and preserves the clip at chunk boundaries', async () => {
  const bytes = new Uint8Array(17 * 1024 * 1024 + 3)
  const received = new Uint8Array(bytes.length)
  for (let i = 0; i < bytes.length; i += 997) bytes[i] = i % 251 + 1
  bytes[bytes.length - 1] = 7
  let next = 0
  await sendClip(bytes, async ({ offset, chunk }) => {
    expect(offset).toBe(next)
    expect(chunk.buffer.byteLength).toBeLessThanOrEqual(8 * 1024 * 1024)
    await Promise.resolve()
    received.set(chunk, offset)
    next += chunk.length
  })
  expect(next).toBe(bytes.length)
  expect(Buffer.compare(bytes, received)).toBe(0)
})

it('requires the complete local inventory, positive fragment sizes and consecutive shots', () => {
  const check = (cases: Clip[], files = ['a.mp4']) => corpusCases({ version: 2, cases }, files)
  expect(check([clip])).toEqual([clip])
  expect(() => check([])).toThrow(/nonempty/)
  expect(() => corpusCases({ version: 1, cases: [clip] }, ['a.mp4'])).toThrow(/version 2/)
  expect(() => check([clip], [])).toThrow(/Missing/)
  expect(() => check([clip], ['a.mp4', 'b.mp4'])).toThrow(/Unregistered/)
  expect(() => check([clip, clip])).toThrow(/duplicate/)
  expect(() => check([{ ...clip, sizes: [0] }])).toThrow(/fragments/)
  expect(() => check([{ ...clip, shots: [] }])).toThrow(/No reference/)
  expect(() => check([{ ...clip, shots: [pan, { ...still, start: 1.1 }] }])).toThrow(/shot 2/)
  expect(() => verifyClip(clip, Uint8Array.of(1, 2, 4))).toThrow(/Changed MP4/)
  expect(() => verifyClip({ ...clip, sizes: [3] }, data)).toThrow(/fragment lengths/)
})

it('rejects malformed references even when an equally malformed worker would match', () => {
  const check = (change: Partial<Clip['final']>) => corpusCases({ version: 2, cases: [{ ...clip, final: { ...final, ...change } }] }, ['a.mp4'])
  for (const decisions of [[], [moved], [refused, moved], [moved, { ...refused, piece: 1 }]]) {
    expect(() => check({ decisions })).toThrow()
  }
  for (const plans of [[], [plan, plan], [{ ...plan, start: 1 }], [{ ...plan, outputs: 0 }], [{ ...plan, piece: 0 }]]) {
    expect(() => check({ plans })).toThrow()
  }
  for (const heldOutputs of [[-1], [60], [1.1], [1, 1], [2, 1]]) expect(() => check({ plans: [{ ...plan, heldOutputs }] })).toThrow()
  expect(() => check({ revision: 2 })).toThrow()
})

it.for(['webcodecs', 'wasm'] as const)('waits for settlement after a complete intermediate plan with %s', decoder => {
  const accept = reported({ ...clip, decoder })
  expect(accept(provisional)).toBe(false)
  expect(accept(settled)).toBe(true)
  const failed = reported({ ...clip, decoder })
  expect(failed(provisional)).toBe(false)
  expect(() => failed({ type: 'original', reason: 'late failure' })).toThrow(/late failure/)
})

it.for([{ start: 1e-9 }, { end: 1 + 1e-9 }, { reason: 'still' }, { converted: false },
  { outputs: 59 }, { held: 1 }, { heldOutputs: [4, 9] }])('detects a one-field change in %j', change => {
  const accept = checkCorpusRun(clip)
  accept(ready)
  expect(() => accept({ ...pan, ...change })).toThrow(/Shot 1 differs/)
})

it('rejects failed, reordered, duplicate and partial worker runs', () => {
  const accept = (messages: Output[]) => messages.map(checkCorpusRun(clip))
  expect(() => accept([{ ...ready, decoder: 'wasm' }])).toThrow(/decoder/)
  expect(() => accept([pan])).toThrow(/before decoder/)
  expect(() => accept([ready, still])).toThrow(/Shot 1 differs/)
  expect(() => accept([ready, pan, pan])).toThrow(/Shot 2 differs/)
  expect(() => accept([ready, pan, still, still])).toThrow(/Shot 3 differs/)
  expect(() => accept([ready, receipt, pan, settled])).toThrow(/Incomplete/)
  expect(() => accept([ready, pan, still, settled])).toThrow(/Incomplete/)
})

it('compares the late approval, order, reason, percentage, output count and exact holds after a retry', () => {
  const late = { ...plan, start: 1, end: 2, heldOutputs: [] }
  const approved = { ...refused, converted: true, reason: 'moved' }
  const expected = { revision: 1, decisions: [final.decisions[0]!, approved], plans: [plan, late] }
  const [reference] = corpusCases({ version: 2, cases: [{ ...clip, final: expected }] }, ['a.mp4'])
  const accept = reported(reference)
  expect(accept(provisional)).toBe(false)
  expect(accept({ ...settled, ...expected })).toBe(true)
  const changed: Partial<Plans>[] = [
    final, { revision: 2 }, { plans: [] }, { plans: [late, plan] }, { plans: [plan] },
    { plans: [{ ...plan, outputs: 59 }, late] }, { plans: [{ ...plan, heldOutputs: [5, 8] }, late] },
    { decisions: [] }, { decisions: [...expected.decisions].reverse() },
    { decisions: [{ ...expected.decisions[0]!, converted: false }, approved] },
    { decisions: [{ ...moved, independentPercent: 1.26 }, approved] },
    { decisions: [expected.decisions[0]!, { ...approved, reason: 'refused' }] },
  ]
  for (const change of changed) expect(() => reported(reference)({ ...settled, ...expected, ...change })).toThrow()
})
