/// <reference types="node" />
import type { Browser, Page } from 'playwright'
import type { gateCase } from '../../harness/gate.ts'

import { chromium } from 'playwright'
import { afterAll, beforeAll, describe, expect, it } from 'vite-plus/test'

import { H } from '../../src/host.ts'
import { rig, writeResult } from '../rig.ts'
import { caseOf, GATE_CASES } from './gate-golden.ts'
import { verdictOf } from './gate-verdict.ts'

// (slice 6, step 4) The gate's border and whole-frame rows on the card (src/gate/card.ts, src/wgsl/gate.wgsl) against the
// reference's gate (web/tools/analysis.py gate), fed its uint16 frames, tracks, tau and instants: for every output the
// counts of bad, ghost and apart and the window maxima of bad and ghost, so the rows `made up`, `blob`, `ghost`, `ghost
// blob` and `moved` (shares through their hex); for the outputs whose masks the case stores, bad, ghost and apart bit for
// bit, and the window maxima made again on the host from the card's own masks. On a translation lead every one is the
// reference's; on another lead (positions in float32 where the reference has doubles, class 2) bad, ghost and their
// blobs still are, and apart's differing pixels are printed with where they lie, within BOUND a mask and a count
// (tests/gate/gate-verdict.ts). Each pass's ms an output and the awaited submits an output printed. The 16 subset cases
// on the 5090; on the integrated GPU two named (CADENCE_GATE_ALL=1: all 16 there too). Then three cases with every pass
// cut in bands of BAND rows, where a measured pass would run whole, so that the band edges are held to the bits too.

const ALL = process.env.CADENCE_GATE_ALL === '1'
const SUBSET = GATE_CASES.filter((n) => caseOf(n).masks)
// a translation first, then a similarity: the order the work was proven in
const NAMED = ['1898-342', '1899-629']
const ORDERED = [...NAMED.filter((n) => SUBSET.includes(n)), ...SUBSET.filter((n) => !NAMED.includes(n))]
const on = (power: string) => (ALL || power === 'default' ? ORDERED : ORDERED.filter((n) => NAMED.includes(n)))
/** (the review of 89b8971, 2) Rows a band at most in the banded cases: under the 15 rows of a window, so that every
 * window crosses a band edge, and 1,080 = 83 x 13 + 1, so that the last band is one row. */
const BAND = 13
// a translation with the most outputs of bad and ghost pixels (24 and 9, blob up to 75), and the named two
const BANDED = ['1898-342', '1899-629', '1901-731']

let browser: Browser, page: Page
beforeAll(async () => {
  const { cdp, url } = rig()
  browser = await chromium.connectOverCDP(cdp, { timeout: 20_000 })
  page = await (browser.contexts()[0] ?? await browser.newContext()).newPage()
  await page.goto(`${url}/harness/gate.html`, { timeout: 30_000 })
  await page.waitForFunction(() => 'gate' in window, undefined, { timeout: 30_000 })
})
afterAll(async () => { await page?.close(); await browser?.close() })

type Result = Awaited<ReturnType<typeof gateCase>>
const evaluate = async (power: string, name: string, compare = true, band?: number) =>
  await page.evaluate(([p, n, c, b]) => (window as unknown as { gate: { gateCase: (p: string, n: string, o: undefined, c: boolean, b?: number) => Promise<unknown> } }).gate.gateCase(p, n, undefined, c, b), [power, name, compare, band] as const) as Result

describe('the subset', () => {
  it('names golden cases with stored masks, the two named among them', () => {
    expect(SUBSET.length).toBeGreaterThan(0)
    expect(NAMED.filter((n) => !SUBSET.includes(n))).toEqual([])
    expect(BANDED.filter((n) => !SUBSET.includes(n))).toEqual([])
  })
})

const judged = (power: string, name: string, r: Result, band?: number) => {
  const c = caseOf(name)
  expect(r.uncaptured).toEqual([])
  expect(r.outputs).toBe(c.instants.length)
  // bad, ghost and their blobs exact on every lead; apart within BOUND on a lead that is not a translation
  const v = verdictOf(c, r.reads, r.compared)
  const masks = r.compared.map((s) => ({ k: s.k, ...s.differ }))
  const cost = r.cost
  const per = (kind: string) => (cost.ms[kind] ?? 0) / r.outputs
  console.log(`gate ${name} on ${power}${band ? ` in bands of ${band} rows` : ''} (${c.tracks[c.lead!]!.model} lead): ${r.outputs} outputs in ${(r.ms / 1000).toFixed(1)} s; off ${v.exact.length} where none may be, apart off ${v.loose.length} (largest ${Math.max(0, ...v.loose.map((x) => x.pixels))} pixels); stored masks ${masks.length}, differing pixels bad ${masks.reduce((s, m) => s + m.bad, 0)} ghost ${masks.reduce((s, m) => s + m.ghost, 0)} apart ${masks.reduce((s, m) => s + m.apart, 0)}`)
  console.log(`  ms an output: prepare ${per('prepare').toFixed(3)} output ${(per('pan') + per('zoom') + per('still')).toFixed(3)} masks ${per('masks').toFixed(3)} rows ${per('rows').toFixed(3)} windows ${per('windows').toFixed(3)}; awaited submits ${cost.submits} (${(cost.submits / r.outputs).toFixed(3)} an output) in ${cost.batches} batches (${(r.outputs / cost.batches).toFixed(1)} outputs a batch); longest submit ${cost.longestWall.toFixed(1)} ms (card ${cost.longestGpu.toFixed(1)}); bytes ${cost.bytes}`)
  for (const line of [...v.exact, ...v.loose.map((x) => x.line)].slice(0, 30)) console.log(`  ${line}`)
  for (const s of r.compared) {
    for (const m of ['bad', 'ghost', 'apart'] as const) if (s.differ[m]) console.log(`  output ${s.k} ${m}: ${s.differ[m]} pixels differ, at ${s.where[m].slice(0, 12).map(([x, y, val]) => `(${x}, ${y}) ours ${val}`).join(', ')}`)
  }
  expect(v.exact).toEqual([])
  expect(v.over).toEqual([])
  return r.cost
}

describe.skipIf(!SUBSET.length).for(['default', 'low-power'] as const)('the border and whole-frame rows on %s', (power) => {
  it.for(on(power))('%s', { timeout: 1_800_000 }, async (name) => {
    const r = await evaluate(power, name)
    writeResult(`gate-${name}-${power}.json`, r)
    const cost = judged(power, name, r)
    if (power === 'low-power') expect(cost.longestWall).toBeLessThan(100)
  })
})

describe.skipIf(!SUBSET.length).for(['default', 'low-power'] as const)('the passes in bands of BAND rows on %s', (power) => {
  it.for(BANDED.filter((n) => SUBSET.includes(n) && (ALL || power === 'default' || NAMED.includes(n))))('%s', { timeout: 1_800_000 }, async (name) => {
    const r = await evaluate(power, name, true, BAND)
    writeResult(`gate-${name}-${power}-bands.json`, r)
    const cost = judged(power, name, r, BAND)
    // the bands did run: each pass of every output in ceil(1,080 / BAND) pieces
    const bands = Math.ceil(H / BAND)
    expect([cost.encoded.masks, cost.encoded.rows, cost.encoded.windows]).toEqual([r.outputs * bands, r.outputs * bands, r.outputs * bands])
    if (power === 'low-power') expect(cost.longestWall).toBeLessThan(100)
  })
})

// The batches as an attempt runs them (none cut at a stored output, the store's 32 layers the only other bound), after
// the cases above warmed the card's costs: the awaited submits an output, and the longest submit
describe.skipIf(!SUBSET.includes('1901-288'))('the batches of an attempt', () => {
  it.for(['default', 'low-power'] as const)('1901-288 (823 outputs) on %s: awaited submits an output', { timeout: 1_800_000 }, async (power) => {
    if (power === 'low-power' && !ALL) return
    const r = await evaluate(power, '1901-288', false)
    writeResult(`gate-batches-1901-288-${power}.json`, { ...r, reads: undefined })
    expect(r.uncaptured).toEqual([])
    const c = r.cost
    const per = (kind: string) => ((c.ms[kind] ?? 0) / r.outputs).toFixed(3)
    console.log(`batches 1901-288 on ${power}: ${r.outputs} outputs in ${(r.ms / 1000).toFixed(1)} s, ${c.batches} batches (${(r.outputs / c.batches).toFixed(1)} outputs a batch), ${c.submits} awaited submits (${(c.submits / r.outputs).toFixed(3)} an output); longest submit ${c.longestWall.toFixed(1)} ms (card ${c.longestGpu.toFixed(1)}); ms an output: prepare ${per('prepare')} output ${per('pan')} masks ${per('masks')} rows ${per('rows')} windows ${per('windows')}`)
    expect(r.outputs).toBe(caseOf('1901-288').instants.length)
    if (power === 'default') expect(c.submits / r.outputs).toBeLessThan(0.25)
  })
})
