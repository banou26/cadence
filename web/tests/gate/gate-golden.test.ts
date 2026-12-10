/// <reference types="node" />
import type { GateConstants, GateRow } from './gate-golden.ts'

import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterAll, describe, expect, it } from 'vite-plus/test'

import { meanOf } from '../../src/gate/order.ts'
import { caseOf, constantsOf, exactRow, fromHex, fullRows, GATE_CASES, gateCases, ROW_KEYS, tilesOf, tracksOfCase, wordsOf } from './gate-golden.ts'

// float.hex of each, as Python 3 writes it
const DOUBLES: [number, string][] = [
  [0, '0x0.0p+0'], [-0, '-0x0.0p+0'], [1, '0x1.0000000000000p+0'], [0.1, '0x1.999999999999ap-4'],
  [1 / 3, '0x1.5555555555555p-2'], [5e-324, '0x0.0000000000001p-1022'], [Number.MAX_VALUE, '0x1.fffffffffffffp+1023'],
  [-2.5, '-0x1.4000000000000p+1'], [0.0031495948787778616, '0x1.9cd2de0000000p-9'], [Infinity, 'inf'],
]

/** Which key of a row each share and each window's most is (ev:601-605), by the tool's names for the masks. */
const SHARE = { bad: 'made up', apart: 'moved', repetition: 'repetition', ghost: 'ghost', stuck: 'stuck' } as const
const PATCH = { carried: 'carried blob', torn: 'torn blob', bad: 'blob', ghost: 'ghost blob', stuck: 'stuck blob', border: 'border blob' } as const

/** Whether a row crosses a patch bound, as cli._patch reads it for an attempt without layers (cli:299-318). */
const patchFires = (r: GateRow, k: GateConstants) =>
  r.blob > k.BLOB || r['stuck blob'] > k.BLOB || r['torn twice'] > k.TORN || r['torn blob'] > k.TORN_ONCE
  || r['carried lasting'] > k.CARRIED || r['border blob'] > k.BORDER

describe('the gate golden reader on a made-up case', () => {
  const root = mkdtempSync(join(tmpdir(), 'gate-golden-'))
  afterAll(() => rmSync(root, { recursive: true, force: true }))
  const row = {
    't': 0.4, 'made up': 0.1, 'moved': 1 / 3, 'repetition': 0, 'blob': 101, 'ghost': 5e-324, 'ghost blob': 0, 'stuck': 0,
    'stuck blob': 0, 'torn blob': 0, 'torn twice': 0, 'carried blob': 0, 'carried lasting': 0, 'border blob': 0,
    'held back': 0, 'held back twice': 0,
    'hex': { 't': '0x1.999999999999ap-2', 'made up': '0x1.999999999999ap-4', 'moved': '0x1.5555555555555p-2', 'repetition': '0x0.0p+0',
      'ghost': '0x0.0000000000001p-1022', 'stuck': '0x0.0p+0', 'held back': '0x0.0p+0', 'held back twice': '0x0.0p+0' },
  }
  const matrices = new Float64Array(2 * 2 * 9)
  for (let n = 0; n < 2; n++) {
    matrices.set([1, 0, 3.25 * n, 0, 1, -n / 3, 0, 0, 1], 9 * n)
    matrices.set([1, 0, 0, 0, 1, 0, 0, 0, 1], 18 + 9 * n)
  }
  const tiles = Float32Array.from({ length: 2 * 20 }, (_, i) => i / 7)
  mkdirSync(join(root, 'gate', '9999-1'), { recursive: true })
  writeFileSync(join(root, 'gate', '9999-1', 'case.json'), JSON.stringify({
    run: '9999-made-up', shot: 1, frames: [10, 11], count: 2, size: [4, 8], instants: [0, 0.4], 'instants hex': ['0x0.0p+0', '0x1.999999999999ap-2'],
    tau: 0.01, 'tau hex': '0x1.47ae147ae147bp-7', lead: 0,
    tracks: [{ model: 'translation', support: 0.9, moves: true, brief: {} }, { model: 'identity', support: 0.1, moves: false, brief: {} }],
    rows: [row], stop: 0, unstopped: { rows: [row], scores: {}, problem: 'a patch' }, problem: 'a patch', reason: 'moved ruled out: a patch',
    why: ['one moving image', 'moved ruled out: a patch'], mode: 'repeat', drags: [{ output: 1, dragged: 1, judged: 2, tiles: 2, offset: 0 }],
    checks: { briefs: true, reason: true, prefix: true },
  }))
  writeFileSync(join(root, 'gate', '9999-1', 'tracks.f64'), new Uint8Array(matrices.buffer))
  writeFileSync(join(root, 'gate', '9999-1', 'drag.f32'), new Uint8Array(tiles.buffer))

  it('lists the case and gives its rows, stop and words', () => {
    expect(gateCases(root)).toEqual(['9999-1'])
    const c = caseOf('9999-1', root)
    expect(c.rows).toEqual([row])
    expect(c.stop).toBe(0)
    expect(fullRows(c)).toEqual([row])
    expect(wordsOf(c)).toEqual({ problem: 'a patch', reason: 'moved ruled out: a patch', why: ['one moving image', 'moved ruled out: a patch'] })
  })
  it('reads float.hex back to the same doubles', () => {
    for (const [v, h] of DOUBLES) expect(Object.is(fromHex(h), v)).toBe(true)
    expect(Number.isNaN(fromHex('nan'))).toBe(true)
    const c = caseOf('9999-1', root)
    expect(exactRow(c.rows[0]!)).toEqual(row)
    expect(c['instants hex'].map(fromHex)).toEqual(c.instants)
    expect(fromHex(c['tau hex'])).toBe(c.tau)
  })
  it('gives tracks.f64 back as the same matrices and drag.f32 as the same tiles', () => {
    const c = caseOf('9999-1', root)
    const tracks = tracksOfCase('9999-1', c, root)
    expect(tracks.map((t) => [t.model, t.frames, t.size])).toEqual([['translation', 2, [4, 8]], ['identity', 2, [4, 8]]])
    expect(Array.from(tracks[0]!.matrices!)).toEqual(Array.from(matrices.subarray(0, 18)))
    expect(Array.from(tracks[1]!.matrices!)).toEqual(Array.from(matrices.subarray(18)))
    expect(Array.from(tilesOf('9999-1', c.drags[0]!, root))).toEqual(Array.from(tiles))
  })
})

describe.skipIf(!GATE_CASES.length)('the golden gate cases', () => {
  it.for(GATE_CASES)('%s: checks, exact floats, the stop at the first crossing, the stopped rows a prefix', (name) => {
    const k = constantsOf()
    const c = caseOf(name)
    expect(Object.values(c.checks).every((v) => v === true || v === null)).toBe(true)
    expect(c.checks.briefs && c.checks.reason).toBe(true)
    const full = fullRows(c)
    for (const r of [...c.rows, ...full]) {
      expect(Object.keys(r).filter((x) => x !== 'hex').sort()).toEqual([...ROW_KEYS].sort())
      expect(exactRow(r)).toEqual(r)
    }
    const first = full.findIndex((r) => patchFires(r, k))
    expect(c.stop).toBe(first < 0 ? null : first)
    expect(c.rows).toEqual(c.stop === null ? full : full.slice(0, c.stop + 1))
    expect(c.unstopped === null).toBe(c.stop === null)
    expect(c.mode).toBe(c.reason === null ? 'moved' : 'repeat')
    expect(c.why).toEqual(c['run record'].why)
  })
  // (the review of 7f3b287 and e3b5be5) a row dropped or two rows swapped, a mask's count or a score's float changed, a
  // tracks.f64 cut short: each passed the test above
  it.for(GATE_CASES)('%s: the outputs are the instants in order, each row its output, the scores exact, the tracks whole', (name) => {
    const k = constantsOf()
    const c = caseOf(name)
    expect(k.shares).toEqual(Object.keys(SHARE))
    expect(k.patches).toEqual(Object.keys(PATCH))
    expect(c.outputs.map((o) => o.t)).toEqual(c.instants)
    expect(c['instants hex'].map(fromHex)).toEqual(c.instants)
    const between = c.outputs.filter((o) => !Number.isInteger(o.t))
    const full = fullRows(c)
    expect(between.map((o) => o.t)).toEqual(full.map((r) => r.t))
    const pixels = c.size[0] * c.size[1]
    for (const o of c.outputs) {
      const whole = Number.isInteger(o.t)
      // a whole instant reads `bad` alone and no window (ev:567-569)
      expect([o.shares.length, o.patches.length]).toEqual(whole ? [1, 0] : [k.shares.length, k.patches.length])
      // a share is its mask's count over the frame, as torch takes a float32 mean
      o.shares.forEach((h, i) => expect(fromHex(h), `${o.t} ${k.shares[i]}`).toBe(meanOf(o.masks[k.shares[i]!]![0], pixels)))
      // a window's most is no more than the mask holds, and none where the mask is empty
      o.patches.forEach((v, i) => {
        const count = o.masks[k.patches[i]!]![0]
        expect(v <= count && (v > 0) === (count > 0), `${o.t} ${k.patches[i]}`).toBe(true)
      })
    }
    between.forEach((o, i) => {
      const r = exactRow(full[i]!)
      expect(o.shares.map(fromHex)).toEqual(k.shares.map((n) => r[SHARE[n as keyof typeof SHARE]]))
      expect(o.patches).toEqual(k.patches.map((n) => r[PATCH[n as keyof typeof PATCH]]))
    })
    for (const s of [c.scores, ...(c.unstopped ? [c.unstopped.scores] : [])]) {
      for (const [key, h] of Object.entries(s.hex)) if (typeof h === 'string') expect(Object.is(fromHex(h), s[key]), `the score ${key}`).toBe(true)
    }
    const tracks = tracksOfCase(name, c)
    expect(tracks.map((t) => t.matrices!.length)).toEqual(c.tracks.map(() => 9 * c.count))
  })
})
