/// <reference types="node" />
import type { ShotRecord } from '../tools/stages-compare.ts'

import { spawnSync } from 'node:child_process'
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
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

  it('refuses a diagnostic stage as a gate, and does not name it as the first stage apart', () => {
    const a = [stage(1, 'shot', { count: 30 }), stage(2, 'tracks.votes', [1]), stage(3, 'tracks.asked', [{ op: 'votes', out: [1, 2] }]), stage(4, 'decision', { c: false })]
    const b = [stage(1, 'shot', { count: 30 }), stage(2, 'tracks.votes', [1]), stage(3, 'tracks.asked', [{ op: 'votes', out: [1] }, { op: 'vote', out: 2 }]), stage(4, 'decision', { c: true })]
    const A = new Map([['s', record('s', a)]]), B = new Map([['s', record('s', b)]])
    expect(() => compareFolders(A, B, ['tracks.votes', 'tracks.asked'])).toThrow(/tracks\.asked is a diagnostic/)
    expect(compareFolders(A, B, ['tracks.votes']).failed).toEqual([])
    expect(compareFolders(A, B).rows[0]!.first).toBe('decision')
  })

  it('leaves out how a dropped follow went and what a weak chain was asked, and nothing else', () => {
    const chains = (steps: number[], keptSteps = [1, 2]) => stage(1, 'chains', { follows: [{ p0: 1, k0: 2, kept: false, steps, ends: { forward: steps.length ? 'still' : 'short' } }, { p0: 3, k0: 1, kept: true, steps: keptSteps }], kept: [7] })
    const rigid = (weak: unknown, strong = true) => stage(2, 'rigid', [{ support: 0.0004, ...weak as object }, { support: 0.0005, rigid: strong, owned: [1] }])
    const against = (b: ReturnType<typeof stage>[]) => compareFolders(new Map([['s', record('s', [chains([4, 5]), rigid({ rigid: true, owned: [1] })])]]), new Map([['s', record('s', b)]]), ['chains', 'rigid'])
    const less = against([chains([]), rigid({ rigid: false, owned: [] })])
    expect([less.failed, less.rows[0]!.first]).toEqual([[], 'none'])
    expect(against([chains([], [1]), rigid({})]).failed).toEqual(['s: chains differs'])
    expect(against([chains([]), rigid({}, false)]).failed).toEqual(['s: rigid differs'])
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
    expect(compareFolders(A, new Map([['s', record('s', [])]]), ['seeds.fft']).failed).toEqual(['s: no stages in B', 's: seeds.fft missing in B', 't: missing in B'])
    const failed = { ...record('s', one), error: 'timeout' }
    expect(compareFolders(new Map([['s', failed]]), new Map([['s', record('s', one)]]), ['shot']).failed).toEqual(['s: A failed: timeout'])
  })

  it('passes a named stage that neither side has: a still shot runs no seeds on either card', () => {
    const still = [stage(1, 'shot', { count: 30 }), stage(2, 'scout', { verdict: 'still' }), stage(3, 'decision', { c: false })]
    const A = new Map([['s', record('s', still)]]), B = new Map([['s', record('s', still)]])
    expect(compareFolders(A, B, ['seeds.fft', 'tracks']).failed).toEqual([])
    const bare = new Map([['s', record('s', [])]])
    expect(compareFolders(bare, bare, ['seeds.fft']).failed).toEqual(['s: no stages in A', 's: no stages in B'])
  })

  it('fails the ordinary gates where a side has no decision to hold', () => {
    const none = (id: string): ShotRecord => ({ ...record(id, [stage(1, 'shot', { count: 30 })]), decision: null, shot: null })
    const A = new Map([['s', none('s')]]), B = new Map([['s', none('s')]])
    expect(compareFolders(A, B, ['@decision', '@share', '@plan']).failed).toEqual(['s: no decision in A', 's: no decision in B'])
    expect(compareFolders(A, new Map([['s', record('s', [])]]), ['@share']).failed).toEqual(['s: no decision in A', 's: @share differs'])
    expect(compareFolders(A, B, ['shot']).failed).toEqual([])
  })
})

describe('the command line', () => {
  const run = (a: ShotRecord, b: ShotRecord, require: string) => {
    const dir = mkdtempSync(join(tmpdir(), 'stages-compare-'))
    try {
      for (const [name, r] of [['A', a], ['B', b]] as const) {
        mkdirSync(join(dir, name))
        writeFileSync(join(dir, name, `${r.job.id}.json`), JSON.stringify(r))
      }
      return spawnSync(process.execPath, [join(import.meta.dirname, '..', 'tools', 'stages-compare.ts'), join(dir, 'A'), join(dir, 'B'), '--require', require], { encoding: 'utf8' })
    } finally {
      rmSync(dir, { recursive: true, force: true })
    }
  }
  const one = [stage(1, 'shot', { count: 30 }), stage(2, 'seeds.fft', [1, 2])]

  it('exits 0 where the named stages agree and 1 where one differs', () => {
    const same = run(record('s', one), record('s', one), 'seeds.fft,@decision')
    expect(same.stdout).toContain('GATE PASSED')
    expect(same.status).toBe(0)
    const apart = run(record('s', one), record('s', [stage(1, 'shot', { count: 30 }), stage(2, 'seeds.fft', [1, 3])]), 'seeds.fft')
    expect(apart.stdout).toContain('GATE FAILED')
    expect(apart.status).toBe(1)
  })
})
