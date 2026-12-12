/// <reference types="node" />
import type { Judged, Policy } from '../../src/gate/policy.ts'
import type { Real } from './policy-real.ts'

import { describe, expect, it } from 'vite-plus/test'

import { DEFAULT, decide } from '../../src/gate/policy.ts'
import { IDENTITY } from '../../src/host.ts'
import { decideShot, presetOf } from '../../src/play/setting.ts'
import { chooseOf } from './policy-model.ts'
import { REAL_GOLDEN, realCases, realInputs, realOf } from './policy-real.ts'

// decide under DEFAULT against the LANDED converter's real run of every moved attempt of runs 1898 to 1904 under its
// default (tools/analysis.py `policy`, $CADENCE_POLICY_GOLDEN/real/<attempt>/policy-default.json): the verdict, choose's
// reason lines after the order's, every held output with its words, the fallback, the second attempt.

const NAMES = realCases(REAL_GOLDEN)
if (!NAMES.length) console.log('policy-real.test.ts: CADENCE_POLICY_GOLDEN is not set (or holds no real/): the real runs are not compared')

it.skipIf(!NAMES.length)('checking only the seam mismatch loses no holds on the recorded attempts', { timeout: 120_000 }, () => {
  const policies: (Policy | 'whole')[] = [
    DEFAULT, 'whole', { ...DEFAULT, ...presetOf('keep')!.acts, heldShare: Infinity },
    ...[1, 4, 5, 12, 16].map((edgeDeep) => ({ ...DEFAULT, edgeDeep })),
  ]
  const totals = policies.map(() => ({ moved: 0, held: 0, fell: 0 }))
  const lost: string[] = []
  for (const name of NAMES) {
    const a = realInputs(realOf(REAL_GOLDEN, name))
    const inputs = a.inputs.map((o) => o.edge ? {
      ...o, edge: { ...o.edge, pieces: o.edge.pieces.map((p) => ({ ...p, reading: null, searched: false })) },
    } : o)
    policies.forEach((policy, i) => {
      const full = decideShot(a, policy), simple = decideShot({ ...a, inputs }, policy)
      const t = totals[i]!
      if (simple.fell) t.fell++
      if (simple.verdict !== 'moved') return
      t.moved++
      t.held += simple.held.length
      const kept = new Set(simple.held.map((h) => h.k))
      if (full.verdict !== 'moved' || full.held.some((h) => !kept.has(h.k))) lost.push(`${name}, setting ${i}`)
    })
  }
  expect(lost).toEqual([])
  expect(totals[0]).toEqual({ moved: 241, held: 978, fell: 20 })
  expect(totals[1]!.moved).toBe(176)
  expect(totals[2]!.moved).toBe(266)
  expect(totals[3]).toEqual({ moved: 234, held: 1867, fell: 23 })
  expect(totals[4]).toEqual({ moved: 236, held: 1335, fell: 21 })
  expect(totals[5]).toEqual({ moved: 240, held: 1154, fell: 20 })
  expect(totals[6]).toEqual({ moved: 242, held: 920, fell: 19 })
  expect(totals[7]).toEqual({ moved: 242, held: 879, fell: 19 })
})

/** The check of a held output from the reference's words (cli._held, _taken, edge). */
const checkOf = (why: string) => /^\d+ of the \d+ motions at this change of frame/.test(why) ? 'changes'
  : /^\d+ pixels in a \d+ px square at the frame's edge|^a frame filled in at the /.test(why) ? 'edge'
  : why.startsWith('a drawing of ') ? 'carried'
  : /^a patch of \d+ pixels held in place/.test(why) ? 'stuck'
  : /^a patch of \d+ made up pixels/.test(why) ? 'blob'
  : /^a tear of |^a moving drawing torn/.test(why) ? 'torn'
  : `unknown: ${why}`
const TAB: Record<string, string> = { dragged: 'changes', edge: 'edge', carried: 'carried', stuck: 'stuck', blob: 'blob', torn: 'torn' }
/** nothing to gain of the attempt decide kept, as cli._attempt reads it (the shown rows' change over every row). */
const noGain = (d: Judged) => d.rows.length + d.aside.length > 0 && (0 + d.scores.moved * d.rows.length) / (d.rows.length + d.aside.length) < IDENTITY

describe('the reader of a real run (no golden)', () => {
  // 3 frames, outputs at -0.4, 0, ..., 2: calls close at 0.8 (from frame 0) and at 1.6 (from frame 1)
  const ts = [-0.4, 0, 0.4, 0.8, 1.2, 1.6, 2]
  const row = (t: number) => ({ 't': t, 'made up': 0, 'moved': 0.3, 'repetition': 0, 'blob': t === 1.2 ? 101 : 0, 'ghost': 0, 'ghost blob': 0, 'stuck': 0, 'stuck blob': 0, 'torn blob': 0, 'torn twice': 99, 'carried blob': 0, 'carried lasting': 99, 'border blob': 0, 'held back': 0, 'held back twice': 0 })
  const bare = (depth: number, deepest: number) => ({ most: 40, count: 60, depth, deepest })
  const real = (changes: [number, number, number][]): Real => ({
    commit: 'x', run: 'r', shot: 1, frames: [0, 2], count: 3, policy: {} as Real['policy'], instants: ts,
    'level-free': {
      tau: null, rows: ts.filter((t) => t !== Math.floor(t)).map(row), changes,
      edges: ts.map((t) => ({ t, bare: t === 0.4 ? bare(3, 12) : t === 2 ? bare(9, 9) : { most: 0, count: 0, depth: 0, deepest: 0 }, pieces: t === 1.2 ? [{ m: 2, side: 3 as const, start: 0, depth: 9, reading: 2.5, mismatch: 4 }] : [] })),
    },
    decision: { 'mode': 'moved', 'why': [], 'held': [], 'local': false, 'fell back': false, 'fallback': null, 'attempts': [] },
  })
  it('the counts, the edge with the bare block\'s own depth (not the deepest pixel), the pair where the change closes', () => {
    const { count, tau, inputs } = realInputs(real([[0, 12, 3]]))
    expect([count, tau, inputs.map((o) => o.t)]).toEqual([3, 0, ts])
    expect(inputs.map((o) => o.drag)).toEqual([undefined, undefined, undefined, [3, 12], undefined, undefined, undefined])
    expect(inputs.map((o) => o.counts !== undefined)).toEqual(ts.map((t) => t !== Math.floor(t)))
    // the running values of the row are not read: decide makes them on the outputs it shows
    expect(inputs[2]!.counts).not.toHaveProperty('torn twice')
    expect(inputs[2]!.edge).toEqual({ bare: [40, 60, 3], pieces: [] })
    expect(inputs[4]!.edge).toEqual({ bare: [0, 0, 0], pieces: [{ side: 3, depth: 9, reading: 2.5, mismatch: 4 }] })
    // a lone sliver 12 px deep beside a block 3 px deep is not held at 8 px; the block 9 px deep at the whole instant 2 is
    const d = decide({ count, tau }, inputs, DEFAULT)
    expect(d.held.map((h) => [h.t, h.check])).toEqual([[1.2, 'edge'], [2, 'edge']])
  })
  it('a change with no call closing on it is an error', () => {
    expect(() => realInputs(real([[2, 12, 3]]))).toThrow('no call closes the change from frame 2')
  })
})

describe.skipIf(!NAMES.length)('decide against the landed converter\'s real runs under DEFAULT (CADENCE_POLICY_GOLDEN/real)', () => {
  it('283 attempts, each run under the landed DEFAULT', () => {
    expect(NAMES.length).toBe(283)
    for (const name of NAMES) {
      const r = realOf(REAL_GOLDEN, name)
      expect([name, r.policy]).toEqual([name, {
        name: 'default', edge: 'skip', blob: 'skip', stuck: 'skip', torn: 'skip', carried: 'skip', dragged: 'skip',
        edge_deep: 8, fill: 'own', ends: false, held_share: 0.5, held_run: 10 ** 9, drag_everywhere: false,
      }])
    }
  })

  it('every attempt: the verdict, the reason lines, every held output with its words, the fallback, the second attempt', () => {
    let moved = 0, fell = 0, fellConvert = 0, fellNoGain = 0, gain = 0, held = 0
    const by: Record<string, number> = {}, byTab: Record<string, number> = {}
    const differ: string[] = [], model: string[] = []
    for (const name of NAMES) {
      const r = realOf(REAL_GOLDEN, name), real = r.decision
      const { count, tau, inputs } = realInputs(r)
      const d = decide({ count, tau }, inputs, DEFAULT)
      // the order's line (cli._order) is the reference's first: the tab does not make it
      expect([name, real.why[0]!.endsWith('one moving image')]).toEqual([name, true])
      const why = real.mode === 'moved' ? 'moved' : `refused: ${real.why[1]!.replace(/^moved ruled out: /, '')}`
      const moves = real.attempts.filter(([m]) => m === 'moved')
      const got = {
        verdict: d.verdict, why: d.why, lines: d.lines,
        held: d.held.map((h) => [h.t, h.t === Math.floor(h.t), h.why]),
        fell: d.fell, fallback: d.fell ? d.why.replace(/^refused: /, '') : null, local: d.local, second: d.local,
        written: d.verdict === 'repeat' ? ['repeat', inputs.length] : null,
      }
      const want = {
        verdict: real.mode, why, lines: real.why.slice(1),
        held: real.held.map((h) => [h.t, h.whole, h.why]),
        fell: real['fell back'], fallback: real.fallback, local: real.local, second: moves.length === 2,
        written: real.mode === 'repeat' ? real.attempts.at(-1) : null,
      }
      // every attempt wrote every output (no check at 'shot': no stop)
      expect([name, real.attempts.every(([, n]) => n === inputs.length)]).toEqual([name, true])
      if (JSON.stringify(got) !== JSON.stringify(want)) differ.push(`${name}: ${JSON.stringify(got)}\n  AGAINST ${JSON.stringify(want)}`)
      // the model of the real code (policy-model.ts) on the same inputs
      const m = chooseOf(count, inputs, DEFAULT, tau)
      const mine = { verdict: m.verdict, lines: m.lines, held: m.held.map(([t, w]) => [t, t === Math.floor(t), w]), second: m.second }
      if (JSON.stringify(mine) !== JSON.stringify({ verdict: want.verdict, lines: want.lines, held: want.held, second: want.second })) model.push(name)
      if (real.mode === 'moved') {
        moved++
        for (const h of real.held) by[checkOf(h.why)] = (by[checkOf(h.why)] ?? 0) + 1
        for (const h of d.held) byTab[TAB[h.check] ?? h.check] = (byTab[TAB[h.check] ?? h.check] ?? 0) + 1
        held += real.held.length
      } else if (real['fell back']) {
        fell++
        if (noGain(d)) fellNoGain++
        else fellConvert++
      } else if (real.why[1]!.endsWith(': nothing to gain')) gain++
    }
    console.log(`the real runs under DEFAULT: ${NAMES.length - differ.length} of ${NAMES.length} equal; ${moved} moved (held ${held}: ${JSON.stringify(by)}), ${fell} with the fallback's words (${fellConvert} would convert, ${fellNoGain} have nothing to gain anyway), ${gain} with nothing to gain; the model: ${NAMES.length - model.length} equal${differ.length ? `\n${differ.join('\n')}` : ''}${model.length ? `\nthe model differs: ${model.join(', ')}` : ''}`)
    expect(differ).toEqual([])
    expect(model).toEqual([])
    expect([moved, fell, fellConvert, fellNoGain, gain, held]).toEqual([241, 20, 12, 8, 22, 915])
    expect(by).toEqual({ changes: 540, edge: 238, carried: 86, stuck: 48, blob: 3 })
    expect(byTab).toEqual(by)
  })
})
