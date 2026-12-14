/// <reference types="node" />
import { spawnSync } from 'node:child_process'
import { existsSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vite-plus/test'

import type { Value } from '../src/play/setting.ts'
import type { Real } from './gate/policy-real.ts'

import { decidedShots, START } from '../src/play/setting.ts'
import { parse, selfCheck } from '../src/record/index.ts'
import { REAL_GOLDEN, realCases, realOf } from './gate/policy-real.ts'
import { packed, recordsOf } from './readings.ts'

// flags1 F1: the readings tools/record.py writes (`packed` in Python, `record --readings`) against the tab's own packing
// (tests/readings.ts, design A2), and the record of the reference episode with its readings (run 1908, ep.mkv).

const TOOL = join(import.meta.dirname, '..', 'tools', 'record.py')
const pack = (args: string[], input?: string) => {
  const r = spawnSync('python3', ['-S', TOOL, 'pack', ...args], { input, encoding: 'utf8', maxBuffer: 64 << 20 })
  if (r.status !== 0) throw new Error(`record.py pack: ${r.stderr}`)
  return r.stdout.trim().split('\n').map((line) => JSON.parse(line) as { name: string, readings: ReturnType<typeof packed> })
}

/** A policy file of 4 outputs (-0.4, 0, 0.4, 0.8): at -0.4 a bare block of 15 and three pieces that cannot flag (no
 * reading, 1.0 px, a mismatch of tau), at 0.4 a block of 16, at 0.8 a piece that can. */
const hand = (tau: number | null): Real => {
  const ts = [-0.4, 0, 0.4, 0.8]
  const row = (t: number, k: number) => ({ t, 'made up': 0.01 * k, 'moved': 0.25, 'repetition': 0.5, 'blob': 1, 'ghost': 0.5, 'ghost blob': 2, 'stuck': 0.5, 'stuck blob': 3, 'torn blob': 4, 'torn twice': 9, 'carried blob': 5, 'carried lasting': 9, 'border blob': 6, 'held back': 0.5, 'held back twice': 0.5 })
  const piece = (side: 0 | 1 | 2 | 3, depth: number, reading: number | null, mismatch: number) => ({ m: 1, side, start: 0, depth, reading, mismatch })
  const edge = (t: number, most: number, pieces: ReturnType<typeof piece>[] = []) => ({ t, bare: { most, count: 2 * most, depth: most ? 3 : 0, deepest: 9 }, pieces })
  return {
    commit: '6ba9f99', run: '1908-hand', shot: 7, frames: [100, 102], count: 3,
    policy: { name: 'default', edge: 'skip', blob: 'skip', stuck: 'skip', torn: 'skip', carried: 'skip', dragged: 'skip', edge_deep: 8, fill: 'own', ends: false, held_share: 0.5, held_run: 1e9, drag_everywhere: false },
    instants: ts,
    'level-free': {
      tau, rows: ts.flatMap((t, k) => (t === Math.floor(t) ? [] : [row(t, k)])),
      edges: [edge(-0.4, 15, [piece(0, 4, null, 9), piece(1, 4, 1, 9), piece(2, 4, 1.5, 2)]), edge(0.4, 16), edge(0.8, 0, [piece(3, 2, 1.5, 2.5)])],
      changes: tau === null ? [[1, 12, 0]] : null,
    },
    decision: { 'mode': 'moved', 'why': [], 'held': [], 'local': false, 'fell back': false, 'fallback': null, 'attempts': [] },
  }
}

describe('the readings tools/record.py writes, against the tab\'s packing (plain python3, no torch)', () => {
  it('a file made by hand: the same readings both ways, value for value', () => {
    for (const tau of [2, null]) {
      const real = hand(tau)
      const [one] = pack(['-'], JSON.stringify(real))
      expect(one!.name).toBe('1908-7')
      expect(one!.readings).toEqual(packed(real))
    }
    // the rule itself, as the design's A2 has it
    expect(packed(hand(2)).outputs).toEqual([[[0, 0.25, 1, 3, 4, 5, 6]], [0], [[0.02, 0.25, 1, 3, 4, 5, 6], [16, 32, 3], []], [[0.03, 0.25, 1, 3, 4, 5, 6], 0, [[3, 2, 1.5, 2.5]]]])
    expect(packed(hand(null)).outputs[0]).toEqual([[0, 0.25, 1, 3, 4, 5, 6], 0, [[2, 4, 1.5, 2]]])
  })

  it('tools/record_test.py passes: the files\' checks against the run, the attempts, the tau, the refusals', () => {
    // (f1-repair: the review's mutants of those checks were red in record_test.py alone, which nothing ran)
    const r = spawnSync('python3', ['-S', join(import.meta.dirname, '..', 'tools', 'record_test.py')], { encoding: 'utf8', maxBuffer: 64 << 20 })
    expect(r.status, r.stderr).toBe(0)
    expect(r.stderr).toMatch(/\nOK( \(skipped=\d+\))?\n$/)
  }, 120_000)

  it.skipIf(!realCases(REAL_GOLDEN).length)('the 283 real files of 7 Dec (CADENCE_POLICY_GOLDEN/real): the same readings both ways, value for value', () => {
    const names = realCases(REAL_GOLDEN)
    expect(names).toHaveLength(283)
    const got = pack([REAL_GOLDEN])
    expect(got.map((x) => x.name)).toEqual(names)
    let outputs = 0
    for (const { name, readings } of got) {
      expect(readings, name).toEqual(packed(realOf(REAL_GOLDEN, name)))
      outputs += readings.outputs.length
    }
    expect(outputs).toBe(65193)
  })
})

// The numbers of each page value on the reference episode's 11 attempts, as the policy files of its run of 7 Dec
// (1898, the same shots frame for frame) give them through tests/readings.ts (out/agents/f1/numbers.ts).
const EP = {
  skip: { tried: 11, converted: 9, skipped: 58, fellBack: 0 },
  whole: { tried: 11, converted: 7, skipped: 0, fellBack: 0 },
  keep: { tried: 11, converted: 9, skipped: 0, fellBack: 0, shown: 58 },
  none: { tried: 11, converted: 0, skipped: 0, fellBack: 0 },
  record: { tried: 11, converted: 9, skipped: 58, fellBack: 0 },
  each: { tried: 11, converted: 9, skipped: 58, fellBack: 0 },
} as const satisfies { [v in Value]: unknown }

const golden = (name: string) => join(import.meta.dirname, 'golden', name)
const READINGS = golden('record-ep-readings.json')

describe.skipIf(!existsSync(READINGS))('the reference episode\'s record with its readings (run 1908, tools/record.py --readings at 6ba9f99)', () => {
  // (a skipped describe's body still runs)
  const there = existsSync(READINGS)
  const r = there ? parse(readFileSync(READINGS, 'utf8')) : parse(readFileSync(golden('record-ep-default.json'), 'utf8'))
  const plain = parse(readFileSync(golden('record-ep-default.json'), 'utf8'))

  it('parses with its self-check on: 11 attempts, 9 moved, 2 refused, each giving its decision', () => {
    expect(selfCheck(r)).toEqual([])
    expect(r.attempts).toBe(11)
    expect(r.shots.filter((s) => s.moved).length).toBe(9)
    expect(r.shots.filter((s) => s.tried).length).toBe(2)
    expect(r.made.run).toBe('1908-20261212-1315-mushoku-tensei-s2-01-0000-whole-episode-6ba9f99-default')
  })

  it('its shots, verdicts, tracks and held outputs are the record made without readings (record-ep-default.json)', () => {
    expect(r.shots.length).toBe(plain.shots.length)
    r.shots.forEach((s, i) => {
      const { tried: _, ...rest } = s
      expect(rest.moved ? { ...rest, moved: { ...rest.moved, readings: undefined } } : rest).toEqual(plain.shots[i]!.moved ? { ...plain.shots[i]!, moved: { ...plain.shots[i]!.moved!, readings: undefined } } : plain.shots[i]!)
    })
    const held = (x: typeof r) => x.shots.flatMap((s, i) => (s.moved?.held ?? []).map((h) => [i, h.k, h.t, h.why]))
    expect(held(r)).toEqual(held(plain))
    expect(held(r)).toHaveLength(58)
  })

  it('under each page value it gives the numbers the reference\'s files give for the episode', () => {
    for (const value of Object.keys(EP) as Value[]) expect(decidedShots(r, { ...START, value }).numbers, value).toEqual(EP[value])
  })

  it.skipIf(!realCases(REAL_GOLDEN).length)('the same numbers as the record built from the 7 Dec files of run 1898, and the same readings shot for shot', () => {
    const built = parse(recordsOf(REAL_GOLDEN).find((x) => x.run.startsWith('1898-'))!.json)
    for (const value of Object.keys(EP) as Value[]) expect(decidedShots(r, { ...START, value }).numbers, value).toEqual(decidedShots(built, { ...START, value }).numbers)
    const readings = (x: typeof r) => x.shots.flatMap((s) => {
      const a = s.moved?.readings ?? s.tried?.readings
      return a ? [[s.frames[1] - s.frames[0], s.verdict, a]] : []
    })
    expect(readings(r)).toEqual(readings(built))
  })
})
