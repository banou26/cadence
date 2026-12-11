/// <reference types="node" />
import type { Browser, Page } from 'playwright'
import type { attemptCase } from '../../harness/gate.ts'

import { chromium } from 'playwright'
import { afterAll, beforeAll, describe, expect, it } from 'vite-plus/test'

import { MOST_OUTPUTS } from '../../src/gate/card.ts'
import { rig, writeResult } from '../rig.ts'
import { caseOf, GATE_CASES } from './gate-golden.ts'
import { allowed, ATTEMPTS, decisionAgainst, decisionOf, dragsOf, verdictOf, wordsOfCase } from './gate-verdict.ts'

// (slice 6, step 8a) One moved attempt as the product runs it (src/gate/attempt.ts, through harness/gate.ts
// `attemptCase`): its engine and card made for it, its frames the case's golden frames from a provider in ranges of 8,
// its rows fed to the host's rules batch after batch, against the reference's gate (web/tools/analysis.py gate). Each
// subset case twice: every output scored (`stop: false`) and stopped as play runs it. Held: every row in its class as
// tests/gate/gate-verdict.ts says (`verdictOf`, `dragsOf`: every dragged pair the reference's, none explained here
// since no tile is read), the attempt's own decision (stopped, and unstopped) the reference's stop, rows' running
// values, scores, lines and words (`decisionAgainst`), the stop's place, the stopped attempt's outputs exactly those up
// to the reference's stop; the bytes the attempt allocated reported and the most alive at once beside them; nothing
// left allocated (the device's error scopes: the attempt runs inside them and any error is its 'failed'; and a ledger
// of every buffer, texture and query set made on the device); and on the integrated GPU every submit under 100 ms.
// The awaited submits an output are PRINTED beside the line of tests/gate/gate.gpu.test.ts (`allowed`), not held here
// (the lead, 2026-12-12): that line is a rate, met by an attempt of a few hundred outputs on a card whose costs are
// learned and which nobody shares; a shot of 23 outputs cannot meet it (three batches are 0.13 an output already, and
// a kind of moving tracks not yet measured goes in pieces of its own), and on a shared card the same attempt read
// 0.12, 0.18 and 0.24. It stays held where it means something: on the six timed attempts of gate.gpu.test.ts, which
// run this same product code, and whose line one awaited submit an output or a dragged call would cross many times.

const ALL = process.env.CADENCE_GATE_ALL === '1'
const SUBSET = GATE_CASES.filter((n) => caseOf(n).masks)
/** On the integrated GPU, as tests/gate/gate.gpu.test.ts by default: a translation with proofs and one without. */
const LOW = ALL ? ['1903-812', '1899-629', '1898-342', '1901-319'] : ['1903-812', '1898-342']
/** The costs warmed first, as an analyst's are after its first attempts (gate.gpu.test.ts holds its lines after 16
 * comparing cases): the shortest case of each kind of moving tracks the subset has (one translation, a similarity, two
 * translations, a translation and a similarity) and a translation with proofs. Their rows are held as every case's;
 * their awaited submits printed only. */
const WARM = ['1898-342', '1903-812', '1899-629', '1901-319', '1902-213']
/** What a batch's staging and the card's query set add beside the bytes the attempt counts (16 bytes a piece of 512,
 * the results' 10,752 words; 8 bytes a stamp of 1,024). */
const TRANSIENT = 65_536

let browser: Browser, page: Page
beforeAll(async () => {
  const { cdp, url } = rig()
  browser = await chromium.connectOverCDP(cdp, { timeout: 20_000 })
  page = await (browser.contexts()[0] ?? await browser.newContext()).newPage()
  await page.goto(`${url}/harness/gate.html`, { timeout: 30_000 })
  await page.waitForFunction(() => 'gate' in window, undefined, { timeout: 30_000 })
})
afterAll(async () => { await page?.close(); await browser?.close() })

type Result = Awaited<ReturnType<typeof attemptCase>>
const evaluate = async (power: string, name: string, stop: boolean) =>
  await page.evaluate(([p, n, s]) => (window as unknown as { gate: { attemptCase: (p: string, n: string, s: boolean) => Promise<unknown> } }).gate.attemptCase(p, n, s), [power, name, stop] as const) as Result

/** One attempt of a case held: its rows, its decision, the stop's place, the bytes, what it left; the awaited submits an
 * output printed beside `allowed`. */
const held = (power: string, name: string, r: Result, stop: boolean) => {
  const c = caseOf(name)
  const cost = r.cost
  const words = wordsOfCase(c)
  console.log(`attempt ${name} on ${power}${stop ? ', stopped' : ', every output'}: ${r.stage}${r.words ? ` (${r.words})` : ''}, ${r.verdict}: ${r.why}; stop ${r.stop ? `row ${r.stop.row} at output ${r.stop.k} (t ${r.stop.t})` : '-'} (the reference's ${c.stop ?? '-'}, ${c['stopped outputs']} outputs); ${r.reads.length} outputs scored, ${cost.outputs} made in ${cost.batches} batches (${(cost.outputs / Math.max(1, cost.batches)).toFixed(1)} a batch), ${cost.ranges} ranges of ${cost.frames} frames; awaited submits ${cost.submits} (${(cost.submits / Math.max(1, cost.outputs)).toFixed(3)} an output, the line ${allowed(Math.max(1, cost.outputs), cost.proofs, cost.calls).toFixed(3)}, ${power === 'default' && !stop && [...ATTEMPTS, '1901-288'].includes(name) ? 'held on this case in gate.gpu.test.ts' : 'held nowhere for this attempt'}), proofs ${cost.proofs}, calls ${cost.calls}; card ${cost.cardMs.toFixed(1)} ms, wall ${(cost.wallMs / 1000).toFixed(1)} s; longest submit ${cost.longestWall.toFixed(1)} ms (card ${cost.longestGpu.toFixed(1)}); bytes ${cost.bytes} (engine ${cost.engineBytes}, card ${cost.cardBytes}), the most alive at once ${r.alive.peak}, ${r.alive.made} made, ${r.alive.left} left (${r.alive.leftBytes} bytes); the masks cost after it ${r.masks ? `${r.masks.rows} rows, ${r.masks.seen.map((x) => x.toFixed(2)).join(' ')} ms` : '-'}`)
  expect([r.stage, r.words, r.uncaptured]).toEqual(['judged', undefined, []])
  // nothing left allocated; the bytes counted are what the attempt held (beside a batch's staging and the query set)
  expect([r.alive.left, r.alive.leftBytes]).toEqual([0, 0])
  expect(cost.bytes).toBeGreaterThan(0)
  expect(r.alive.peak).toBeGreaterThanOrEqual(cost.bytes)
  expect(r.alive.peak - cost.bytes).toBeLessThanOrEqual(TRANSIENT)
  // the outputs scored: every one, or exactly those up to the reference's stop
  const m = stop ? c['stopped outputs'] : c.instants.length
  expect(r.reads.map((x) => x.k)).toEqual(Array.from({ length: m }, (_, k) => k))
  expect(r.reads.map((x) => x.t)).toEqual(c.instants.slice(0, m))
  expect(cost.outputs).toBeGreaterThanOrEqual(m)
  // every row in its class: the case cut at the stop when stopped (its rows the stopped ones), whole else
  const cut = stop ? { ...c, outputs: c.outputs.slice(0, m), unstopped: null, drags: c.drags.filter((d) => d.output < m) } : c
  const v = verdictOf(cut, r.reads)
  const g = dragsOf(cut, r.reads)
  for (const x of [...v.exact, ...v.over, ...g.exact, ...g.off.map((x) => `dragged at output ${x.k}: (${x.card.join(', ')}) against (${x.golden.join(', ')})`)].slice(0, 30)) console.log(`  ${x}`)
  expect([v.exact, v.over, g.exact]).toEqual([[], [], []])
  expect(g.off).toEqual([])
  // each output's row where the instant lies between frames, its t the output's
  const between = r.reads.filter((x) => x.t !== Math.floor(x.t)).map((x) => x.k)
  expect(r.rows.map((x) => x.k)).toEqual(between)
  expect(r.rows.every((x) => x.row.t === c.instants[x.k])).toBe(true)
  // the attempt's own decision: the reference's verdict, stop, running values, scores, lines and words
  const d = decisionAgainst(c, 'stopped', r.decision!, c.rows, c.scores, c.stop, words.stopped, true)
  const u = stop ? undefined : decisionAgainst(c, 'unstopped', r.unstopped!, c.unstopped?.rows ?? c.rows, c.unstopped?.scores ?? c.scores, null, words.unstopped ?? { why: words.stopped.why }, true)
  for (const x of [...d.exact, ...d.loose, ...(u ? [...u.exact, ...u.loose] : [])]) console.log(`  ${x}`)
  expect([r.verdict, r.decision!.verdict, r.why]).toEqual([c.mode, c.mode, words.stopped.why])
  expect(d.exact).toEqual([])
  if (u) expect(u.exact).toEqual([])
  expect(r.stop && [r.stop.row, r.stop.k, r.stop.t]).toEqual(c.stop === null ? undefined : [c.stop, c['stopped outputs'] - 1, c.rows[c.stop]!.t])
  if (!stop) {
    // the rows of the whole attempt through the rules as gate.gpu.test.ts feeds them (batches of 7): the same verdict
    const x = decisionOf(c, r.reads, true)
    expect([x.exact, x.verdict, x.why, x.stop]).toEqual([[], r.decision!.verdict, r.decision!.why, r.decision!.stop])
  }
  if (power === 'low-power') expect(cost.longestWall).toBeLessThan(100)
}

describe.skipIf(!SUBSET.length)('the costs warmed on default', () => {
  it.for(WARM.filter((n) => SUBSET.includes(n)))('%s, every output scored', { timeout: 1_800_000 }, async (name) => {
    const r = await evaluate('default', name, false)
    writeResult(`attempt-warm-${name}.json`, { ...r, reads: undefined, rows: undefined })
    held('default', name, r, false)
  })
})

describe.skipIf(!SUBSET.length).for(['default', 'low-power'] as const)('the attempt on %s', (power) => {
  it.for(SUBSET.filter((n) => power === 'default' || LOW.includes(n)))('%s', { timeout: 1_800_000 }, async (name) => {
    const all = await evaluate(power, name, false)
    writeResult(`attempt-${name}-${power}.json`, { ...all, reads: undefined, rows: undefined })
    held(power, name, all, false)
    const stopped = await evaluate(power, name, true)
    writeResult(`attempt-${name}-${power}-stopped.json`, { ...stopped, reads: undefined, rows: undefined })
    held(power, name, stopped, true)
    // the stop sends no batch past the one that holds it: the card made at most a batch of outputs past the stop's
    const c = caseOf(name)
    if (c.stop === null) expect(stopped.cost.outputs).toBe(all.cost.outputs)
    else expect(stopped.cost.outputs - c['stopped outputs']).toBeLessThan(MOST_OUTPUTS)
  })
})
