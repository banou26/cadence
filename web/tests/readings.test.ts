import { expect, it } from 'vite-plus/test'

import type { Input } from '../src/gate/policy.ts'
import type { Readings } from '../src/record/index.ts'

import { inputsOf } from '../src/record/index.ts'
import { packReadings } from '../src/record/readings.ts'
import { instantsOf } from '../src/record/timeline.ts'
import { films } from './cases.ts'

it('keeps only a block or piece that can flag, even at a depth of one pixel', () => {
  const a: Input[] = [{ t: 0, edge: { bare: [15, 80, 20], pieces: [
    { side: 1, depth: 24, mismatch: 4, reading: 1 },
    { side: 0, depth: 20, mismatch: 3, reading: 5 },
    { side: 3, depth: 18, mismatch: 18, reading: null },
    { side: 2, depth: 1, mismatch: 3.001, reading: 1.0001 },
  ] } }, { t: 1, edge: { bare: [16, 24, 1], pieces: [] } }]
  expect(packReadings(2, 3, a)).toEqual({
    tau: 3, outputs: [[0, 0, [[2, 1, 1.0001, 3.001]]], [0, [16, 24, 1], []]], changes: [],
  })
})

it('a displacement never measured stays distinct from an unreadable displacement', () => {
  const a: Input = { t: 0, edge: { bare: [0, 0, 0], pieces: [
    { side: 1, depth: 12, mismatch: 5, reading: null, searched: false },
  ] } }
  const r = packReadings(1, 3, [a])
  expect(r.seam).toBe('unsearched')
  expect(inputsOf(r, [0], 1)).toEqual([a])
})

// Frames 0 to 2. The call of frame 0 closes at output 3 (0.8), that of frame 1 at output 5 (1.6).
const instants = [-0.4, 0, 0.4, 0.8, 1.2, 1.6, 2]
const small = (more: Partial<Readings> = {}): Readings =>
  ({ tau: 3, outputs: instants.map((t) => [Number.isInteger(t) ? 0 : [1, 2, 3, 4, 5, 6, 7]]), changes: [[0, 12, 3]], ...more })

it('leaves out a change in which nothing could be judged', () => {
  const inputs = inputsOf(small(), instants, 3)
  expect(packReadings(3, 3, inputs).changes).toEqual([[0, 12, 3]])
  inputs[3]!.drag = [0, 0]
  expect(packReadings(3, 3, inputs).changes).toEqual([])
})

it('gives each count its name, and a change to the output its call closes on', () => {
  const inputs = inputsOf(small(), instants, 3)
  expect(inputs.map((o) => o.t)).toEqual(instants)
  expect(inputs.map((o) => o.drag)).toEqual([undefined, undefined, undefined, [3, 12], undefined, undefined, undefined])
  expect(inputs[1]).toEqual({ t: 0 })
  expect(inputs[2]!.counts).toEqual({ 'made up': 1, 'moved': 2, 'repetition': 0, 'blob': 3, 'ghost': 0, 'ghost blob': 0, 'stuck': 0,
    'stuck blob': 4, 'torn blob': 5, 'carried blob': 6, 'border blob': 7, 'held back': 0, 'held back twice': 0 })
})

it('a wrong or absent pair keeps its words and gives no pair', () => {
  const inputs = inputsOf(small(), instants, 3).map((o, k) => k === 3 ? { ...o, fault: 'the card gave no pair' } : o)
  const r = packReadings(3, 3, inputs)
  expect([r.changes, r.faults]).toEqual([[], [[3, 'the card gave no pair']]])
  const back = inputsOf(r, instants, 3)[3]!
  expect([back.fault, back.drag]).toEqual(['the card gave no pair', undefined])
})

it('refuses readings that do not fit the instants of the shot', () => {
  const read = (more: Partial<Readings>) => () => inputsOf(small(more), instants, 3)
  expect(read({ changes: [[2, 12, 0]] })).toThrow('no output closes the change from frame 2')
  expect(read({ changes: [[0, 12, 0], [0, 3, 1]] })).toThrow('two changes close at output 3')
  expect(read({ faults: [[3, 'x']] })).toThrow('a change and a fault at output 3')
  expect(read({ outputs: instants.map(() => [0]) })).toThrow('lies between source frames and has no counts')
  expect(read({ outputs: instants.map(() => [[0, 0, 0, 0, 0, 0, 0]]) })).toThrow('shows a source frame and has counts')
})

it('packs the inputs of the 283 attempts of seven episodes back into the reference\'s own readings', () => {
  let attempts = 0
  for (const film of films()) {
    for (const s of film.shots) {
      const r = (s.moved ?? s.tried)?.readings
      if (!r) continue
      attempts++
      const count = s.frames[1] - s.frames[0] + 1
      expect(packReadings(count, r.tau, inputsOf(r, instantsOf(s.frames[0], s.first, s.outputs, [2, 5]), count))).toEqual(r)
    }
  }
  expect(attempts).toBe(283)
})
