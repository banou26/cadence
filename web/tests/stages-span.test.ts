/// <reference types="node" />
import type { Kept } from '../tools/stages-span.ts'

import { runInNewContext } from 'node:vm'
import { describe, expect, it } from 'vite-plus/test'
import { hashesOf, spanOf } from '../tools/stages-span.ts'

const STEP = 1001 / 24000
// a run of two shots, frames 10..39 and 40..89, as the worker's tap posts them; `start` the time of the first frame
const kept = (cut = 40, timed = true): Kept => {
  const stages: Kept['stages'] = []
  const add = (stage: string, value: unknown) => stages.push({ run: 1, seq: stages.length + 1, stage, text: JSON.stringify(value) })
  add('adapter', {})
  for (const [a, b] of [[10, cut - 1], [cut, 89]] as const) {
    add('shot', { a, b, count: b - a + 1, whole: true, ...(timed && { start: 5 + a * STEP }) })
    add('scout', { verdict: 'moved' })
    add('decision', { first: a, last: b, reason: a === 10 ? 'still' : 'moved' })
  }
  const decisions = [{ start: 5 + 10 * STEP, end: 5 + cut * STEP, reason: 'still' }, { start: 5 + cut * STEP, end: 5 + 90 * STEP, reason: 'moved' }]
  return { stages, plans: { run: 1, decisions } }
}
const AT = 5 + 60 * STEP

describe('the stages of the shot a job asks for', () => {
  it('checks both passes of the selected shot and worker even when their hashes arrive backwards', () => {
    const s = kept()
    const stages = s.stages.map((r) => ({ ...r, hash: 'hash' + r.seq }))
    const first = stages[5]!
    stages[6]!.seq++
    stages.unshift({ ...first, seq: 7, hash: 'second' }, { ...first, run: 2, hash: 'stale' })
    expect(hashesOf({ ...s, stages }, AT, 'scout')).toEqual(['hash6', 'second'])
    stages.shift()
    expect(() => hashesOf({ ...s, stages }, AT, 'scout')).toThrow('Missing stages')
  })

  it('runs in the page from its source text alone', () => {
    const inPage = runInNewContext(`(${String(spanOf)})(s, ${AT}, 50)`, { s: kept() }) as unknown
    expect(JSON.stringify(inPage)).toBe(JSON.stringify(spanOf(kept(), AT, 50)))
  })

  it('finds the shot by the time of its first frame', () => {
    expect(spanOf(kept(), AT, 50)).toEqual({ run: 1, from: 5, to: 7, count: 50 })
  })

  it('finds the shot where this build cuts it at other bounds than the table, and gives its frame count', () => {
    expect(spanOf(kept(36), AT, 50)).toEqual({ run: 1, from: 5, to: 7, count: 54 })
  })

  it('finds the shot of a build whose shot stage has no time by the frame count', () => {
    expect(spanOf(kept(40, false), AT, 50)).toEqual({ run: 1, from: 5, to: 7, count: 50 })
  })

  it('waits for the decision and for every stage before the shot\'s decision', () => {
    expect(spanOf({ ...kept(), plans: null }, AT, 50)).toEqual({ none: true })
    const s = kept()
    expect(spanOf({ ...s, stages: s.stages.filter((r) => r.seq !== 3) }, AT, 50)).toBe(false)
  })
})
