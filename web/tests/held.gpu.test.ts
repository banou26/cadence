/// <reference types="node" />
import type { Page } from 'playwright'

import { existsSync, readdirSync, readFileSync, rmSync } from 'node:fs'
import { join } from 'node:path'
import { afterAll, beforeAll, describe, expect, it } from 'vite-plus/test'

import { call, openHarness, rig, writeResult } from './rig.ts'

// held1: the player on a golden moved shot (shot 40 of the reference episode, frames 5107 to 5178, 180 outputs at
// 0.4 k - 0.2 in its frames) whose record holds outputs, against the same shot converted with no held output and the
// same shot not converted. Every picture made over the shot is captured as its SHA-256 (the clock at a tenth of real
// time, so that every picture is read back before it is due). A held output's picture must be, to the bit, the
// picture the tab draws for that frame when the shot is not converted; every other output, the picture of the shot
// with no held list.

const GOLDEN = process.env.CADENCE_GOLDEN ?? ''
const have = GOLDEN !== '' && existsSync(join(GOLDEN, 'ep.mkv'))
const POWERS = ['default', 'low-power'] as const
const A = 5107
// the first and the last; 4 (1.4) beside the whole instant 1.0 (k 3); 8 at the whole instant 3.0; two in a row
const HELD = [0, 4, 8, 50, 51, 179]
const FIRST = 12767
const common = { from: 210_000, seconds: 7, rate: 0.1, canvas: false, capture: { from: 212_900, to: 216_100 } }

let page: Page
let close: () => Promise<void>
beforeAll(async () => { if (have) ({ page, close } = await openHarness()) })
afterAll(async () => close?.())

/** The captured pictures of a run: [k0, k1, kind] and the hash. */
const hashes = (label: string) => readdirSync(join(rig().out, 'results', 'hash', label)).sort().map((f) => {
  const [k0, k1, kind] = f.replace('.sha', '').split('-')
  return { k0: Number(k0), k1: Number(k1), kind: kind!, sha: readFileSync(join(rig().out, 'results', 'hash', label, f), 'utf8') }
})

type Run = { final: { errors: string[], totals: { late: number, dropped: number, held: number }, convertedAt: number[] }, settled: { longestSubmit: number, over100: number } }

describe.skipIf(!have).for(POWERS)('a converted shot whose record holds outputs, on %s', (power) => {
  it('shows each held output as the frame the tab draws when the shot is not converted, and every other output as with none', { timeout: 1_200_000 }, async () => {
    const labels = { plain: `held-${power}-plain`, held: `held-${power}-held`, source: `held-${power}-source` }
    for (const l of Object.values(labels)) rmSync(join(rig().out, 'results', 'hash', l), { recursive: true, force: true })
    const run = async (label: string, edit?: { a: number, held?: number[], repeat?: boolean }) => (await call(page, 'playRun', [{ ...common, power, capture: { ...common.capture, label: `hash/${label}` }, ...(edit && { edit }) }], 1_000_000)) as unknown as Run
    const plain = await run(labels.plain)
    const held = await run(labels.held, { a: A, held: HELD })
    const source = await run(labels.source, { a: A, repeat: true })
    writeResult(`held-${power}.json`, { plain: plain.final, held: held.final, source: source.final, settled: [plain.settled, held.settled, source.settled] })
    for (const r of [plain, held, source]) expect(r.final.errors).toEqual([])
    expect(plain.final.convertedAt).toContain(A)
    expect(held.final.convertedAt).toContain(A)
    expect(source.final.convertedAt).not.toContain(A)
    const p = hashes(labels.plain), h = hashes(labels.held), s = hashes(labels.source)
    const inShot = (x: { k0: number }) => x.k0 >= FIRST && x.k0 < FIRST + 180
    const pan = p.filter((x) => inShot(x) && x.kind === 'pan')
    expect(pan).toHaveLength(180)
    // the held run: the held outputs a source picture of one output each, the others pans
    const mine = h.filter(inShot)
    expect(mine.filter((x) => x.kind === 'source').map((x) => [x.k0 - FIRST, x.k1 - x.k0])).toEqual(HELD.map((k) => [k, 1]))
    expect(mine).toHaveLength(180)
    let same = 0, frames = 0
    for (const x of mine) {
      if (x.kind === 'source') {
        // the unconverted shot's picture of the frame shown at that output
        const there = s.find((y) => y.k0 <= x.k0 && x.k0 < y.k1)!
        expect(there.kind).toBe('source')
        expect(x.sha).toBe(there.sha)
        frames++
      } else {
        expect(x.sha).toBe(pan.find((y) => y.k0 === x.k0)!.sha)
        same++
      }
    }
    expect([same, frames]).toEqual([174, 6])
    // a held output at a whole instant is no other picture than its frame moved by a track that moves every frame:
    // the converted output there (k 8, at 3.0) is not asserted equal, only recorded
    writeResult(`held-${power}-whole.json`, { held: mine.find((x) => x.k0 === FIRST + 8)!.sha, converted: pan.find((x) => x.k0 === FIRST + 8)!.sha })
    expect(held.final.totals.held).toBe(6)
    expect(plain.final.totals.held).toBe(0)
    for (const r of [plain, held, source]) expect([r.final.totals.late, r.final.totals.dropped]).toEqual([0, 0])
    // on the integrated GPU every submit under 100 ms
    if (power === 'low-power') for (const r of [plain, held, source]) expect(r.settled.longestSubmit).toBeLessThan(100)
  })
})

// The reference episode's own record under the default (tools/record.py on run 1908, tests/golden/record-ep-default.json):
// shot 45 (frames 5399 to 5517, 297 outputs from 13497) holds its outputs 44 and 59 for real. Its tracks are the old
// record's, so every other output is the old record's picture, and the two held ones the shot's unconverted pictures.
describe.skipIf(!have)('the reference episode\'s record under the default, on default', () => {
  it('shows the two outputs of shot 45 its record holds as their frames, and every other output as before', { timeout: 1_200_000 }, async () => {
    const recordText = readFileSync(join(import.meta.dirname, 'golden', 'record-ep-default.json'), 'utf8')
    const first = 13497, count = 297, A45 = 5399
    const window = { from: 222_000, seconds: 9, rate: 0.1, canvas: false, power: 'default' as const }
    const capture = { from: 225_100, to: 230_200 }
    const labels = ['real-plain', 'real-default', 'real-source']
    for (const l of labels) rmSync(join(rig().out, 'results', 'hash', l), { recursive: true, force: true })
    const run = async (label: string, more: object) => (await call(page, 'playRun', [{ ...window, capture: { ...capture, label: `hash/${label}` }, ...more }], 1_000_000)) as unknown as Run
    const plain = await run('real-plain', {})
    const real = await run('real-default', { recordText })
    const source = await run('real-source', { edit: { a: A45, repeat: true } })
    writeResult('held-real.json', { plain: plain.final, real: real.final, source: source.final })
    for (const r of [plain, real, source]) expect(r.final.errors).toEqual([])
    expect(real.final.convertedAt).toContain(A45)
    const inShot = (x: { k0: number }) => x.k0 >= first && x.k0 < first + count
    const p = hashes('real-plain').filter(inShot), h = hashes('real-default').filter(inShot), s = hashes('real-source')
    expect(p.filter((x) => x.kind === 'pan')).toHaveLength(count)
    expect(h).toHaveLength(count)
    expect(h.filter((x) => x.kind === 'source').map((x) => x.k0 - first)).toEqual([44, 59])
    for (const x of h) {
      const want = x.kind === 'source' ? s.find((y) => y.k0 <= x.k0 && x.k0 < y.k1)! : p.find((y) => y.k0 === x.k0)!
      expect([x.k0, x.sha]).toEqual([x.k0, want.sha])
    }
    expect(real.final.totals.held).toBe(2)
    for (const r of [plain, real, source]) expect([r.final.totals.late, r.final.totals.dropped]).toEqual([0, 0])
  })
})
