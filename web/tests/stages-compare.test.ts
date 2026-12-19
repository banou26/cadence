import type { ShotRecord } from '../tools/stages-compare.ts'

import { describe, expect, it } from 'vite-plus/test'
import { canonical } from '../src/stages.ts'
import { compareFolders, firstDifference, stagesOf } from '../tools/stages-compare.ts'

const stage = (seq: number, name: string, value: unknown) => ({ seq, stage: name, text: canonical(value), hash: canonical(value) })
const record = (id: string, stages: ReturnType<typeof stage>[], share = 0.5, converted = false): ShotRecord => ({
  job: { id, episode: 'e', first: 1, count: 30, start: 1, end: 2 },
  adapter: { asked: 'default', info: { vendor: 'v', architecture: 'a' } },
  ready: { decoder: 'webcodecs' },
  decision: { start: 1, end: 2, converted, reason: converted ? 'moved' : 'no', independentPercent: share },
  shot: { start: 1, end: 2, converted, reason: converted ? 'moved' : 'no', outputs: 75, held: 1, heldOutputs: [3] },
  stages,
})

describe('the first difference of two stage values', () => {
  it('gives the path of the first value apart and, for numbers, how far', () => {
    const d = firstDifference({ x: [1, 2, { y: 3 }], z: 9 }, { x: [1, 2, { y: 3.5 }], z: 10 })
    expect(d.path).toBe('.x[2].y')
    expect(d.apart).toBe(0.5)
    expect(d.differ).toBe(2)
    expect(d.largest).toEqual({ path: '.z', apart: 1 })
  })

  it('tells minus zero, NaN and the infinities from the numbers they look like', () => {
    const a = JSON.parse(canonical({ v: -0 })), b = JSON.parse(canonical({ v: 0 }))
    const d = firstDifference(a, b)
    expect(d.path).toBe('.v')
    expect(d.text).toContain('-0')
    expect(firstDifference(JSON.parse(canonical([NaN])), JSON.parse(canonical([NaN]))).path).toBeUndefined()
  })

  it('names the first place two values part in shape', () => {
    expect(firstDifference({ a: [1, 2] }, { a: [1, 2, 3] }).shape).toBe('.a: length 2 against 3')
    expect(firstDifference({ a: 1 }, { b: 1 }).shape).toBe('.: keys a against b')
  })
})

describe('two folders of records', () => {
  const one = [stage(1, 'shot', { count: 30 }), stage(2, 'seeds.fft', [1, 2]), stage(3, 'seeds.fft', [3, 4]), stage(4, 'decision', { c: false })]
  const other = [stage(1, 'shot', { count: 30 }), stage(2, 'seeds.fft', [1, 2]), stage(3, 'seeds.fft', [3, 5]), stage(4, 'decision', { c: false })]

  it('numbers a stage that runs twice and finds the first that differs', () => {
    expect(stagesOf(record('s', one)).map((s) => s.key)).toEqual(['shot', 'seeds.fft', 'seeds.fft#2', 'decision'])
    const { rows } = compareFolders(new Map([['s', record('s', one)]]), new Map([['s', record('s', other)]]))
    expect(rows[0]!.first).toBe('seeds.fft#2')
    expect(rows[0]!.how).toContain('[1]: 4 against 5')
  })

  it('gates on a named stage, and only on it', () => {
    const A = new Map([['s', record('s', one)]]), B = new Map([['s', record('s', other)]])
    expect(compareFolders(A, B, ['shot', 'decision']).failed).toEqual([])
    expect(compareFolders(A, B, ['seeds.fft']).failed).toEqual(['s: seeds.fft#2 differs'])
  })

  it('gates on the decision and the share the ordinary messages give, with no stage at all', () => {
    const A = new Map([['s', record('s', [], 0.5)]]), B = new Map([['s', record('s', [], 0.5000001)]])
    expect(compareFolders(A, B, ['@decision']).failed).toEqual([])
    expect(compareFolders(A, B, ['@share']).failed).toEqual(['s: @share differs'])
    expect(compareFolders(A, new Map([['s', record('s', [], 0.5, true)]]), ['@decision', '@plan']).failed).toEqual(['s: @decision differs'])
  })

  it('fails a gate where a named stage or a shot is missing, or a record failed', () => {
    const A = new Map([['s', record('s', one)], ['t', record('t', one)]])
    expect(compareFolders(A, new Map([['s', record('s', [])]]), ['seeds.fft']).failed).toEqual(['s: seeds.fft missing in B', 't: missing in B'])
    const failed = { ...record('s', one), error: 'timeout' }
    expect(compareFolders(new Map([['s', failed]]), new Map([['s', record('s', one)]]), ['shot']).failed).toEqual(['s: A failed: timeout'])
  })
})
