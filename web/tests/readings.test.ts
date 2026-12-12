import { describe, expect, it } from 'vite-plus/test'

import type { Input } from '../src/gate/policy.ts'
import type { Record } from '../src/record/index.ts'

import { DEFAULT } from '../src/gate/policy.ts'
import { playOf, START } from '../src/play/setting.ts'
import { attemptOf, inputsOf, parse, policyBack, policyOf, selfCheck, stringify, withShot } from '../src/record/index.ts'
import { packReadings } from '../src/record/readings.ts'
import { REAL_GOLDEN, realCases, realInputs, realOf } from './gate/policy-real.ts'
import { handRecord, packed } from './readings.ts'

const ours = (): Record => {
  const r = parse(JSON.stringify(handRecord()))
  return { ...r, made: { by: 'tab', commit: 'test', run: '' }, version: 2 }
}

describe('the readings kept by the tab', () => {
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

  it('a wrong or absent pair survives saving, and a setting that skips nothing refuses the shot', () => {
    const r = ours()
    const s = r.shots[1]!, a = attemptOf(r, s)!
    const fault = 'the card gave no pair', k = a.inputs.findIndex((o) => o.drag !== undefined)
    const inputs = a.inputs.map((o, i) => i === k ? { ...o, fault } : o)
    const readings = packReadings(a.count, a.tau, inputs)
    expect(readings.changes).toEqual([])
    expect(readings.faults).toEqual([[k, fault]])
    s.moved!.readings = readings
    const saved = parse(stringify(r), false)
    const sent = attemptOf(saved, saved.shots[1]!)!
    expect(sent.inputs[k]!.fault).toBe(fault)
    expect(sent.inputs[k]!.drag).toBeUndefined()
    for (const value of ['keep', 'whole', 'none'] as const) {
      const shot = playOf(saved, { ...START, value }).shots[1]!
      expect(shot.verdict).toBe('repeat')
      if (value !== 'none') expect(shot.why).toContain(fault)
    }
    const held = playOf(saved, START).shots[1]!.moved!.held!
    expect(held.find((h) => h.k === k)?.why).toBe(fault)
    s.moved!.held = held
    expect(selfCheck(parse(stringify(r), true))).toEqual([])
  })

  it('rejects a malformed, duplicate or misplaced fault and a change read both as a fault and a pair', () => {
    const r = ours()
    const s = r.shots[1]!, a = attemptOf(r, s)!
    const k = a.inputs.findIndex((o) => o.drag !== undefined)
    for (const faults of [[[s.outputs, 'x']], [[-1, 'x']], [[3, 'x'], [3, 'y']], [[2, '']], [[0, 5]], [[1]], [[k, 'x']]]) {
      const json = JSON.parse(stringify(r))
      json.shots[1].moved.readings.faults = faults
      expect(() => parse(JSON.stringify(json))).toThrow('fault')
    }
    const json = JSON.parse(stringify(r))
    json.shots[1].moved.readings.seam = 'maybe'
    expect(() => parse(JSON.stringify(json))).toThrow('seam')
    json.shots[1].moved.readings.seam = 'unsearched'
    json.made.by = 'reference'
    expect(() => parse(JSON.stringify(json))).toThrow('tab')
  })

  it('a grown record counts moved and refused attempts even when their shots arrive out of order', () => {
    const r = ours()
    expect(policyOf(policyBack(DEFAULT))).toEqual(DEFAULT)
    let record: Record = { ...r, shots: [], attempts: 0, policy: policyBack(DEFAULT) }
    for (const i of [2, 0, 1]) {
      record = withShot(record, r.shots[i]!)
      expect(record.attempts).toBe(i === 2 ? 0 : i + 1)
      expect(selfCheck(parse(stringify(record), true))).toEqual([])
    }
    expect(record.shots.map((x) => x.frames)).toEqual(r.shots.map((x) => x.frames))
    expect(record.policy?.fill).toBe('own')
    expect(record.policy?.edge_deep).toBe(8)
  })
})

const names = realCases(REAL_GOLDEN)
it.skipIf(!names.length)('packs all 283 real attempts exactly as the reference records do', { timeout: 60_000 }, () => {
  expect(names.length).toBe(283)
  for (const name of names) {
    const r = realOf(REAL_GOLDEN, name)
    const { count, inputs } = realInputs(r)
    expect(packReadings(count, r['level-free'].tau, inputs), name).toEqual(packed(r))
  }
})
