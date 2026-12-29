/// <reference types="node" />
import type { Browser, Page } from 'playwright'
import type { gateCase, madeUp } from '../../harness/gate.ts'

import { chromium } from 'playwright'
import { afterAll, beforeAll, describe, expect, it } from 'vite-plus/test'

import { DETAIL_ROWS, TILES } from '../../src/gate/drag.ts'
import { countsOf, ownOf } from '../../src/gate/card.ts'
import { AUTO_CARRY, CARRY } from '../../src/gate/holds.ts'
import { AUTO, DEFAULT, decide } from '../../src/gate/policy.ts'
import { seamCutoff, startsOf } from '../../src/gate/seam.ts'
import { H, W } from '../../src/host.ts'
import { NEAR32 } from '../../src/render/host.ts'
import { nearest } from '../../src/record/timeline.ts'
import { onBoth, POWERS, rig, writeResult } from '../rig.ts'
import { EDGE_SHOTS } from '../cases.ts'
import { fit, scenes } from './seam-fit.ts'
import { REAL_GOLDEN, realInputs, realOf } from './policy-real.ts'
import { DRAGGED, JUDGED } from '../../src/gate/moved.ts'
import { flipLine, NEAR } from './drag-compare.ts'
import { caseOf, GATE_CASES } from './gate-golden.ts'
import { allowed, ATTEMPTS, carriedAlone, decisionOf, dragsOf, SUBMITS, verdictOf } from './gate-verdict.ts'
import { followsOf, stuckInOf, stuckOf } from './follows-model.ts'
import { MADE_UP, madeUpAnswer, madeUpAt, TWO, twoAnswer, twoAt } from './made-up.ts'

// (slice 6, steps 4 and 5) The gate's rows on the card (src/gate/card.ts, src/wgsl/gate.wgsl) against the reference's
// gate (web/tools/analysis.py gate), fed its uint16 frames, tracks, tau and instants: for every output the counts of
// bad, ghost, apart, stuck and torn and the window maxima of bad, ghost, stuck and torn, so the rows `made up`, `blob`,
// `ghost`, `ghost blob`, `moved`, `stuck`, `stuck blob` and `torn blob` (shares through their hex); for the outputs
// whose masks the case stores, those five masks bit for bit, and the window maxima made again on the host from the
// card's own masks; for every source frame each moving track's strict, may and lone (count and SHA-256). On a
// translation every one is the reference's; on another track (positions in float32 where the reference has doubles,
// class 2) the differences are printed and bounded (tests/gate/gate-verdict.ts). Each pass's ms an output and the
// awaited submits an output printed. The 16 subset cases on the 5090; on the integrated GPU three named
// (CADENCE_GATE_ALL=1: all 16 there too). Then cases with every pass cut in bands of BAND rows, where a measured pass
// would run whole, so that the band edges are held to the bits too; and the made-up case of torn (tests/gate/made-up.ts)
// on both adapters, whole and in bands.
// (step 6) Every source frame's holds proof (count and SHA-256) and carried (counts, masks, `carried blob`), held as
// tests/gate/gate-verdict.ts says; then THE VERDICT from the card's own rows: every output's counts with the case's
// `dragged` pairs through the host's rules (decisionOf: moved.ts gateOf), to the stop row, the running values, the
// scores, the verdict and the words, stopped and unstopped. And what a proof costs: its passes' ms a proof, and the
// awaited submits it adds a proof against a card that makes none.
// (step 8a) Every case is one attempt of the product's src/gate/attempt.ts (harness/gate.ts `gateCase`, every output
// scored), which must leave nothing allocated.
// (step 7) Every `dragged` call the card makes (src/wgsl/drag.wgsl) against the case's: at the same outputs, and every
// tile's peaks against drag.f32 (tests/gate/drag-compare.ts): every peak whose decisions differ printed with how close
// the reference's tile sat to the bound that turned; the distribution over every call of the subset at the end. THE
// VERDICT now comes from the card alone: its rows and its own pairs. (The review of step 7, 1) No bound of 2 a call: a
// turned peak fails unless float32 explains it (drag-compare.ts `nearOf`), where placed alike every height, `there` and
// most of across lies within NEAR of the reference's, and a pair read without its tiles (an attempt's batches) is the
// reference's or one a comparing run of the case explained.

const ALL = process.env.CADENCE_GATE_ALL === '1'
const SUBSET = GATE_CASES.filter((n) => caseOf(n).masks)
// (step 6) the translation that carried refuses at 51, then the one at 52, then a similarity with proofs; then step 5's
// named: a translation, and a translation with stuck pixels and two moving tracks
const NAMED = ['1903-812', '1899-672', '1899-629', '1898-342', '1901-319']
// on the integrated GPU (every piece its own submit), the named but 1899-672 (234 frames, 44 proofs); (step 7) by
// default the two quickest, a translation with proofs and one without, the others with CADENCE_GATE_ALL=1 (the file
// took 28 minutes at step 6)
const LOW = ALL ? ['1903-812', '1899-629', '1898-342', '1901-319'] : ['1903-812', '1898-342']
const ORDERED = [...NAMED.filter((n) => SUBSET.includes(n)), ...SUBSET.filter((n) => !NAMED.includes(n))]
const on = (power: string) => (ALL || power === 'default' ? ORDERED : ORDERED.filter((n) => LOW.includes(n)))
/** (the review of 89b8971, 2) Rows a band at most in the banded cases: under the 15 rows of a window, so that every
 * window crosses a band edge, and 1,080 = 83 x 13 + 1, so that the last band is one row. */
const BAND = 13
// a translation with the most outputs of bad and ghost pixels (24 and 9, blob up to 75, 4 proofs), step 5's named three
// (1899-629: 7 proofs of a similarity) and (step 6) 1903-812's 18 proofs, on the 5090 only
// (step 7) by default the first three on the 5090 and 1898-342 on the integrated GPU, the rest with CADENCE_GATE_ALL=1
const BANDED = ALL ? ['1898-342', '1899-629', '1901-731', '1901-319', '1903-812'] : ['1898-342', '1899-629', '1901-731']
const BANDED_LOW = ALL ? ['1898-342', '1899-629', '1901-319'] : ['1898-342']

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
it.for([['default', BAND], ['low-power', undefined]] as const)('keeps every motion flag after selecting neighbours on %s', { timeout: 180_000 }, async ([power, band]) => {
  const r = await page.evaluate(([p, b]) => window.gate.selectedMotion(p, b), [power, band] as const)
  expect(r.uncaptured).toEqual([])
  expect(r.dilation[0]).toBeGreaterThan(0)
  expect(r.dilation[1]).toBe(0)
  expect(r.full[0]!.torn).toBeGreaterThan(0)
  expect(r.full[2]!.stuck).toBeGreaterThan(0)
  expect(r.full[2]!.torn).toBeGreaterThan(0)
  expect(r.full[2]!.torn).toBeLessThan(r.full[2]!.stuck)
  expect(r.equal).toBe(true)
  expect(r.live).toEqual(r.full)
})

it.for(POWERS)('checks all stuck and torn pixels inside the mask pass on %s', { timeout: 120_000 }, async (power) => {
  const r = await page.evaluate(([p, band]) => window.gate.selectedMotion(p, band, 'pan'),
    [power, power === 'default' ? BAND : undefined] as const)
  expect(r.uncaptured).toEqual([])
  expect(r.proofs).toBe(1)
  expect(r.full[1]).toMatchObject({ stuck: 60, torn: 57 })
  expect(r.equal).toBe(true)
  expect(r.live).toEqual(r.full)
  expect([r.follows, r.stuck]).toEqual([0, 0])
})

it.for(['rest', 'graphic'] as const)('keeps every motion mask across a %s on a single track', { timeout: 120_000 }, async (mode) => {
  const r = await page.evaluate(m => window.gate.selectedMotion('default', 123, m), mode)
  expect(r.uncaptured).toEqual([])
  expect(r.protected).toBe(mode === 'graphic' ? 2 : 0)
  expect(r.proofs).toBe(1)
  expect(r.checks).toBeGreaterThan(0)
  expect([r.follows, r.stuck]).toEqual([0, 0])
  expect(r.equal).toBe(true)
  expect(r.live).toEqual(r.full)
})

it.for(POWERS)('keeps stuck pixels when a second track is too slow to tear on %s', { timeout: 120_000 }, async (power) => {
  const r = await page.evaluate(([p, band]) => window.gate.selectedMotion(p, band, p === 'default' ? 'last' : 'slow'),
    [power, power === 'default' ? BAND : undefined] as const)
  expect(r.uncaptured).toEqual([])
  expect(r.dilation[0]).toBeGreaterThan(0)
  expect(r.dilation[1]).toBe(0)
  expect(r.full[2]!.stuckMost).toBe(120)
  expect(r.full[2]!.torn).toBe(0)
  expect(r.equal).toBe(true)
  expect(r.live).toEqual(r.full)
  const inputs = r.live.map((read, i) => ({ t: [0.4, 0.6, 1.4][i]!, counts: countsOf(ownOf(read)) }))
  const held = decide({ count: 3 }, inputs, AUTO)
  expect(held.held.map((h) => h.check)).toEqual(['stuck', 'stuck'])
  expect(held.verdict).toBe('repeat')
  expect(decide({ count: 3 }, inputs, { ...AUTO, stuck: 'keep' }).verdict).toBe('moved')
})

it.for(POWERS)('isolates a possible tear from held pixels of its own track only on %s', { timeout: 120_000 }, async (power) => {
  const { full, live, equal, uncaptured } = await page.evaluate(p => window.gate.isolatedTracks(p), power)
  expect(uncaptured).toEqual([])
  expect(full.dilation.every(n => n >= Math.ceil(H / 125))).toBe(true)
  expect(live.dilation).toEqual([0, 0])
  expect(live.held).toBe(0x80)
  expect(live.bars[0]).toBe(0x80)
  expect(live.bars[1]! & 8).toBe(8)
  expect(live.lone).toEqual([4, 4])
  expect(full.lone).toEqual([4, 0])
  expect(full.torn).toEqual([true, false])
  expect(live.torn).toEqual(full.torn)
  expect(live.row).toEqual(full.row)
  expect(equal).toBe(true)
})

it.for(POWERS)('matches both axes and separate lighting across partial workgroups on %s', { timeout: 90_000 }, async (power) => {
  const { full, live, display, uncaptured } = await page.evaluate((p) => window.gate.diagonalChecks(p), power)
  expect(uncaptured).toEqual([])
  expect([full.frame, live.frame]).toEqual([1, 1])
  for (const pieces of [full.warp, live.shifts]) expect(pieces).toBeGreaterThanOrEqual(2 * Math.ceil(H / 123))
  expect([full.shifts, live.warp]).toEqual([0, 0])
  expect(live.prepared).toBe(full.prepared)
  expect(live.moved).toBe(display)
  expect(full.lighting).toHaveLength(2)
  expect(full.lighting[0]).not.toBe(full.lighting[1])
  expect(live.lighting).toEqual(full.lighting)
  expect(live.holds).toEqual(full.holds)
  expect(live.holds[0]).toBeGreaterThan(0)
  expect(live.row).toEqual(full.row)
})

it.for(POWERS)('keeps all three channels at the end of a shift tile on %s', { timeout: 90_000 }, async (power) => {
  const { full, live, display, uncaptured } = await page.evaluate((p) => window.gate.diagonalChecks(p, 'colour'), power)
  expect(uncaptured).toEqual([])
  expect(live.shifts).toBeGreaterThan(0)
  expect(live.prepared).toBe(full.prepared)
  expect(live.moved).toBe(display)
  expect(live.lighting).toEqual(full.lighting)
  expect(live.holds).toEqual(full.holds)
  expect(live.row).toEqual(full.row)
})

it.for(POWERS)('shares samples across translation tracks on partial bands on %s', { timeout: 120_000 }, async (power) => {
  for (const kind of ['many', 'hold'] as const) {
    const { full, live, uncaptured } = await page.evaluate(([p, k]) => window.gate.diagonalChecks(p, k), [power, kind] as const)
    expect(uncaptured).toEqual([])
    expect(full.tracks).toBeGreaterThan(0)
    if (kind === 'many') expect(full.tracks! >>> 28).toBeGreaterThan(0)
    expect(live.lighting).toEqual(full.lighting)
    expect(live.flags).toBe(full.flags)
    expect(live.mask).toBe(full.mask)
    expect(live.row).toEqual(full.row)
    expect(live.holds).toEqual(full.holds)
  }
})

it.for(POWERS)('makes a moved neighbour only where its answer counts, on %s', { timeout: 120_000 }, async (power) => {
  const r = await page.evaluate((p) => window.gate.followReads(p), power)
  expect(r.uncaptured).toEqual([])
  expect(r.told).toBeGreaterThan(0)
  expect(r.stuck).toBeGreaterThan(0)
  expect(r.torn).toBeGreaterThan(0)
  expect(r.made).toBeGreaterThan(r.told)
  // all but a pattern of 30 rows stands still under both explanations
  expect(r.made).toBeLessThan(r.pixels / 100)
  for (const { once, twice, missing } of r.brackets) {
    expect(once + twice).toBe(r.pixels)
    expect(once).toBeGreaterThan(r.pixels / 2)
    expect(twice).toBeGreaterThan(0)
    expect(missing).toBe(0)
  }
})

it.for(POWERS)('proves stationary patches against every moving track on %s', { timeout: 120_000 }, async (power) => {
  const r = await page.evaluate((p) => window.gate.heldPatches(p), power)
  expect(r.uncaptured).toEqual([])
  const held = { frame: 1, bits: [0, 0, 1, 1, 1, 0] }
  expect(r.results).toEqual([
    held,
    { frame: 1, bits: [0, 0, 0, 0, 0, 0] },
    { frame: 1, bits: [0, 0, 1, 0, 0, 0] },
    held,
  ])
})

it.for(POWERS)('counts a held drawing from the floor of its shot on, under a pan and a turn, on %s', { timeout: 120_000 }, async (power) => {
  const { results: [pan, panRef, turn, turnRef], uncaptured } = await page.evaluate((p) => window.gate.carriedLines(p), power)
  expect(uncaptured).toEqual([])
  // 48 lines, of which 1.6 px change two columns
  expect(pan!.pixels).toBe(48 * 2 * 1080)
  expect(pan!.least).toBeCloseTo(1.6, 9)
  for (const r of [pan!, panRef!, turn!, turnRef!]) expect(r.checked).toBe(r.pixels)
  expect(pan!.follows).toBe(0)
  expect(turnRef!.follows).toBeGreaterThan(0)
  expect(panRef!.pixels).toBe(0)
  for (const [{ pixels, least }, floor] of [[turn!, AUTO_CARRY], [turnRef!, CARRY]] as const) {
    expect(pixels).toBeGreaterThan(1000)
    expect(least).toBeGreaterThanOrEqual(floor)
    expect(least).toBeLessThan(floor + 0.2)
  }
})

it.for(POWERS)('live reversals require at least 656 textured pixels and a qualifying peak on %s', { timeout: 60_000 }, async (power) => {
  const r = await page.evaluate((p) => window.gate.mixedTiles(p), power)
  expect(r.live).toHaveLength(6)
  expect(r.grids[0]).toHaveLength(2)
  expect(r.grids[1]).toEqual(r.grids[0])
  expect(r.grids[0]![0]).not.toBe(r.grids[0]![1])
  expect(r.uncaptured).toEqual([])
  expect(r.errors).toBe(0)
  expect(r.edge.map(({ count, skipped }) => [count, skipped])).toEqual([[655, true], [656, false]])
  for (const { peak } of r.edge) expect(peak).toBeGreaterThan(0.08)
  expect(r.noPeak).toBeGreaterThan(0)
  expect(r.discarded).toBeGreaterThan(0)
  expect(r.omitted).toBeLessThan(TILES)
  expect(r.full[2]!.drag![1]).toBeGreaterThan(0)
  expect(r.live).toEqual(r.full)
})

it.for(POWERS)('distinguishes a diagonal step from its reversal in every tile on %s', { timeout: 60_000 }, async (power) => {
  for (const kind of ['continuous', 'reversed'] as const) {
    const r = await page.evaluate(([p, motion]) => window.gate.mixedTiles(p, motion), [power, kind] as const)
    expect(r.uncaptured).toEqual([])
    expect(r.errors).toBe(0)
    expect(r.omitted).toBe(0)
    expect(r.live).toEqual(r.full)
    expect(r.full[2]!.drag).toEqual([kind === 'reversed' ? TILES : 0, TILES])
  }
})

it.for(POWERS)('the half pixel gap on every side on %s', { timeout: 300_000 }, async (power) => {
  const r = await page.evaluate((p) => window.gate.bareStrips(p), power)
  writeResult(`bare-strips-${power}.json`, r)
  expect(r.uncaptured).toEqual([])
  expect(r.passes).toBeGreaterThan(0)
  expect(r.patches).toEqual(r.results)
  const strip = (depth: number, along = H) => [depth * 15, depth * along, depth]
  expect(r.results).toEqual([
    strip(7), strip(8), strip(8), strip(7, W), strip(8, W), strip(0),
    strip(0), [15, H, 0], strip(7),
  ])
})

it.for(POWERS)('a filled strip read once across batches on %s', { timeout: 300_000 }, async (power) => {
  const r = await page.evaluate((p) => window.gate.seamStrips(p), power)
  const live = await page.evaluate((p) => window.gate.seamStrips(p, true), power)
  expect(live).toEqual(r)
  expect(r.uncaptured).toEqual([])
  expect(r.results.map((x) => x.pairs)).toEqual([0, 1, 1])
  for (const [i, { read }] of r.results.entries()) {
    expect(read.bare).toEqual([0, 0, 0])
    expect(read.pieces).toEqual(Array.from({ length: i ? 17 : 0 }, (_, j) => ({
      m: 1, side: 0, start: Math.min(1016, j * 64), depth: i === 1 ? 8 : 12,
      reading: null, mismatch: 0, searched: true,
    })))
  }
})

it.for(POWERS)('known shifts at the seam on %s', { timeout: 300_000 }, async (power) => {
  for (const source of ['reference', 'tab'] as const) {
    const r = await page.evaluate(([p, s]) => window.gate.seamPatterns(p, s), [power, source] as const)
    expect(r.uncaptured).toEqual([])
    expect(r.fits.length).toBe(scenes.length)
    expect(r.packed).toHaveLength(2)
    for (const pixel of r.packed) expect(pixel).toBeGreaterThan(0)
    let omitted = 0, measured = 0
    for (const [i, got] of r.fits.entries()) {
      const expected = fit(scenes[i]!, source === 'tab')
      const where = `${source} scene ${i}`
      expect([got.searched, got.cover], where).toEqual([true, expected.cover])
      expect(Math.abs(got.mismatch - expected.mismatch), where).toBeLessThan(0.01)
      expect(got.reading === null, where).toBe(expected.reading === null)
      if (expected.reading !== null) expect(Math.abs(got.reading! - expected.reading), where).toBeLessThan(0.05)
      for (const j of startsOf(0).keys()) {
        const at = 4 * j
        const want = got.full.slice(at, at + 4)
        if (want[0]! < seamCutoff(scenes[i]!.tau)) {
          want[1] = -2
          omitted++
        } else measured++
        expect(got.live.slice(at, at + 4), `${where} piece ${j}`).toEqual(want)
        if (i === 0) expect(got.short![at + 3], `${where} missing final shift`).toBe(-(j + 1))
      }
    }
    expect(omitted).toBeGreaterThan(0)
    expect(measured).toBeGreaterThan(0)
  }
})

onBoth('the open edge', (power) => {
  it.for(EDGE_SHOTS)('%s %i against %s, every gap and every hold at three depths', { timeout: 1_800_000 }, async ([set, shot, name]) => {
    const r = await page.evaluate(([p, s, n]) => window.gate.edgeCase(p, s, n), [power, set, shot] as const)
    writeResult(`gate-edge-${name}-${power}.json`, r)
    expect(r.uncaptured).toEqual([])
    expect([r.stage, r.words, r.alive.left, r.alive.leftBytes]).toEqual(['judged', undefined, 0, 0])
    const reference = realOf(REAL_GOLDEN, name)
    const { count, tau, inputs } = realInputs(reference)
    const { cost, reads } = r
    expect(reads.map((x) => x.t)).toEqual(inputs.map((o) => o.t))
    expect(reads.filter((x) => x.fault)).toEqual([])
    expect(reads.map((x) => x.read.bare)).toEqual(inputs.map((o) => o.edge!.bare))
    const pairs = new Set<string>()
    let worst = 0, shift = 0
    for (const { k, t, read } of reads) {
      const pieces = reference['level-free'].edges[k]!.pieces
      const which = (p: typeof pieces[number]) => [p.m, p.side, p.start, p.depth]
      expect(read.pieces?.map(which), `reach at ${t}`).toEqual(pieces.map(which))
      read.pieces!.forEach((p, i) => {
        pairs.add(`${nearest(t, count)}/${p.m}/${p.side}`)
        const want = pieces[i]!.reading
        expect(p.searched).toBe(true)
        expect(p.reading === null, `reading at ${t}, piece ${i}`).toBe(want === null)
        if (want !== null) {
          const error = Math.abs(p.reading! - want)
          expect(error, `shift at ${t}, piece ${i}`).toBeLessThanOrEqual(0.050000001)
          shift = Math.max(shift, error)
        }
        const difference = Math.abs(p.mismatch - pieces[i]!.mismatch)
        expect(difference, `mismatch at ${t}, piece ${i}`).toBeLessThanOrEqual(0.010000001)
        worst = Math.max(worst, difference)
      })
    }
    // Most bands are foreseen from the motion, also those of a frame that the card then refuses at the edge: 50 of the 248
    // of 1903-0.
    expect(r.pairs).toBeGreaterThanOrEqual(pairs.size)
    expect(r.pairs).toBeLessThanOrEqual(1.3 * pairs.size)
    const measured = reads.map(({ t, read }) => ({
      t, drag: read.drag, ...(t !== Math.floor(t) && { counts: countsOf(ownOf(read)) }),
      edge: { bare: read.bare, pieces: [] },
    }))
    const bare = inputs.map((o) => ({ ...o, edge: { bare: o.edge!.bare, pieces: [] } }))
    const unsearched = inputs.map((o) => ({ ...o, edge: {
      bare: o.edge!.bare, pieces: o.edge!.pieces.map((p) => ({ ...p, reading: null, searched: false })),
    } }))
    const withSeams = measured.map((o, k) => ({ ...o, edge: { ...o.edge, pieces: reads[k]!.read.pieces! } }))
    const withoutSearch = withSeams.map((o) => ({ ...o, edge: {
      bare: o.edge.bare, pieces: o.edge.pieces.map((p) => ({ ...p, reading: null, searched: false })),
    } }))
    for (const edgeDeep of [5, 8, 12]) {
      const policy = { ...DEFAULT, edgeDeep }
      const want = decide({ count, tau }, bare, policy), got = decide({ count, tau }, measured, policy)
      const summary = (d: typeof want) => [d.verdict, d.why, d.held.map((h) => [h.k, h.check, h.why])]
      expect(summary(got), `${edgeDeep} px`).toEqual(summary(want))
      const cheap = decide({ count, tau }, unsearched, policy), unfit = decide({ count, tau }, withoutSearch, policy)
      const full = decide({ count, tau }, inputs, policy), joined = decide({ count, tau }, withSeams, policy)
      const decisions = (d: typeof want) => [d.verdict, d.why, d.held.map((h) => [h.k, h.check])]
      expect(decisions(unfit), `mismatches at ${edgeDeep} px`).toEqual(decisions(cheap))
      expect(decisions(joined), `seams at ${edgeDeep} px`).toEqual(decisions(full))
      if (edgeDeep === DEFAULT.edgeDeep) expect([r.verdict, r.why, r.held]).toEqual(summary(joined))
    }
    console.log(`open edge ${name} on ${power}, ${cost.outputs} outputs, ${r.pairs} bands for ${pairs.size} needed, mismatch within ${worst.toFixed(3)}, shift within ${shift.toFixed(4)} px, ${(cost.submits / cost.outputs).toFixed(3)} submits per output, ${(cost.cardMs / count).toFixed(2)} ms per frame, longest wait ${cost.longestWall.toFixed(2)} ms`)
    // the card's own time: beside other jobs the page heard of 74 ms of work after 175
    if (power === 'low-power') expect(cost.longestGpu).toBeLessThan(100)
  })
})

const evaluate = async (power: string, name: string, compare = true, band?: number, bare = false) =>
  await page.evaluate(([p, n, c, b, x]) => (window as unknown as { gate: { gateCase: (p: string, n: string, o: undefined, c: boolean, b?: number, x?: boolean) => Promise<unknown> } }).gate.gateCase(p, n, undefined, c, b, x), [power, name, compare, band, bare] as const) as Result
const HOLD_KINDS = ['warpRows', 'holdsLight', 'holdsShift', 'cellMedians', 'holdsGrid', 'pairBits', 'holdsBits']
/** The proofs' ms a proof made, on the card's clock. */
const proofMs = (cost: Result['cost']) => HOLD_KINDS.reduce((s, k) => s + (cost.ms[k] ?? 0), 0) / Math.max(1, cost.proofs)
/** The verdict from the card's own rows (decisionOf), printed; on a lead whose moving tracks are all translations every
 * part of it the reference's, else the stop, the verdict and the words. */
const decided = (name: string, r: Result) => {
  const c = caseOf(name)
  const d = decisionOf(c, r.reads, true)
  const near = Math.abs(c.scores.dragged - DRAGGED) < 0.01 && c.scores.judged >= JUDGED
  console.log(`  the verdict from the card alone (its rows and its dragged pairs): ${d.verdict} (the reference's ${c.mode}), stop row ${d.stop ?? '-'} (the reference's ${c.stop ?? '-'}): ${d.why}${d.unstopped ? `; unstopped: ${d.unstopped}` : ''}; dragged ${d.dragged} of ${d.judged} judged (the reference's ${c.scores.dragged} of ${c.scores.judged})${near ? ' NEAR THE 10% BOUND' : ''}${d.loose.length ? `; moved: ${d.loose.join('; ')}` : ''}`)
  for (const line of d.exact.slice(0, 20)) console.log(`  ${line}`)
  expect(d.exact).toEqual([])
  // (the review of step 6, 3) a case the reference refused by carried: the card's carried refuses it alone (no dragged
  // pair), as the reference's words say; with it emptied (an empty proof) the rows would convert it
  const a = carriedAlone(c, r.reads)
  if (a) {
    console.log(`  by carried alone: ${a.carried.verdict}, stop row ${a.carried.stop ?? '-'}: ${a.carried.why}; with carried empty: ${a.empty.verdict}: ${a.empty.why}`)
    expect([a.carried.verdict, a.carried.stop, a.carried.why]).toEqual([c.mode, c.stop, d.why])
  }
  return d
}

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
  // (step 8a) the attempt destroyed every buffer, texture and query set it made
  expect(r.alive.left).toBe(0)
  expect(r.outputs).toBe(c.instants.length)
  // bad, ghost and their blobs exact on every lead; apart within BOUND on a lead that is not a translation
  const v = verdictOf(c, r.reads, r.compared, r.follows, r.holds)
  const masks = r.compared.map((s) => ({ k: s.k, ...s.differ }))
  const cost = r.cost
  const per = (kind: string) => (cost.ms[kind] ?? 0) / r.outputs
  const sum = (m: keyof typeof masks[number]) => masks.reduce((s, x) => s + x[m], 0)
  const moving = c.tracks.flatMap((t, i) => (t.moves ? [`${i} ${t.model}`] : []))
  console.log(`gate ${name} on ${power}${band ? ` in bands of ${band} rows` : ''} (${c.tracks[c.lead!]!.model} lead; moving ${moving.join(', ')}): ${r.outputs} outputs in ${(r.ms / 1000).toFixed(1)} s; off ${v.exact.length} where none may be, off within a bound ${v.loose.length} (largest ${Math.max(0, ...v.loose.map((x) => x.pixels))} pixels); stored masks ${masks.length}, differing pixels bad ${sum('bad')} ghost ${sum('ghost')} apart ${sum('apart')} stuck ${sum('stuck')} torn ${sum('torn')}; follows of ${r.follows.length} frames; stuck in ${r.reads.filter((x) => x.stuck).length} outputs (blob up to ${Math.max(...r.reads.map((x) => x.stuckMost))}), torn in ${r.reads.filter((x) => x.torn).length}`)
  console.log(`  ms an output: prepare ${per('prepare').toFixed(3)} output ${(per('pan') + per('zoom') + per('still')).toFixed(3)} masks ${per('masks').toFixed(3)} stuck ${per('stuck').toFixed(3)} rows ${per('rows').toFixed(3)} windows ${per('windows').toFixed(3)}; a source frame: follows ${((cost.ms.follows ?? 0) / r.follows.length).toFixed(3)} held rows ${((cost.ms.heldRows ?? 0) / r.follows.length).toFixed(3)} columns ${((cost.ms.heldColumns ?? 0) / r.follows.length).toFixed(3)}; awaited submits ${cost.submits} (${(cost.submits / r.outputs).toFixed(3)} an output) in ${cost.batches} batches (${(r.outputs / cost.batches).toFixed(1)} outputs a batch); longest submit ${cost.longestWall.toFixed(1)} ms (card ${cost.longestGpu.toFixed(1)}); bytes ${cost.bytes}`)
  // the largest difference within a bound, by what differs (the first word of its line)
  const largest = new Map<string, number>()
  for (const x of v.loose) largest.set(x.line.split(' ')[0]!, Math.max(largest.get(x.line.split(' ')[0]!) ?? 0, x.pixels))
  console.log(`  largest within a bound: ${[...largest].map(([k, p]) => `${k} ${p}`).join(', ') || 'none'}; the longest piece of each kind (ms): ${Object.entries(cost.longestOf).map(([k, ms]) => `${k} ${ms.toFixed(1)}`).join(', ')}`)
  console.log(`  proofs: ${r.holds.length} read back (the reference's ${c.holds.length}; made ${cost.proofs}), ${proofMs(cost).toFixed(3)} ms a proof (${HOLD_KINDS.map((k) => `${k} ${((cost.ms[k] ?? 0) / Math.max(1, cost.proofs)).toFixed(3)}`).join(' ')}); carried in ${r.reads.filter((x) => x.carried).length} outputs (blob up to ${Math.max(0, ...r.reads.map((x) => x.carriedMost))}); proof bytes ${JSON.stringify(cost.proofBytes)}`)
  for (const line of [...v.exact, ...v.loose.map((x) => x.line)].slice(0, 40)) console.log(`  ${line}`)
  for (const s of r.compared) {
    for (const m of ['bad', 'ghost', 'apart', 'stuck', 'torn', 'carried'] as const) if (s.differ[m]) console.log(`  output ${s.k} ${m}: ${s.differ[m]} pixels differ, at ${s.where[m].slice(0, 12).map(([x, y, val]) => `(${x}, ${y}) ours ${val}`).join(', ')}`)
  }
  expect(v.exact).toEqual([])
  expect(v.over).toEqual([])
  dragged(power, name, r, band)
  decided(name, r)
  return r.cost
}

/** (step 7) Every call the card made over the cases, and every peak that turned, for the distribution at the end. */
const CALLS: { name: string, power: string, band?: number, k: number, card: readonly [number, number], golden: readonly [number, number] }[] = []
const FLIPS: { name: string, power: string, band?: number, k: number, line: string, why: string[], near: boolean }[] = []
/** The pairs of calls whose every turned peak float32 explained in a comparing run, `name k dragged judged`: the only
 * pairs other than the reference's a run that reads no tiles may give. */
const EXPLAINED = new Set<string>()
/** The card's calls of a case against the reference's: at the same outputs; comparing, every tile's peaks against
 * drag.f32, each one that turned printed and held to float32's explanation, the values placed alike within NEAR; without
 * the tiles, each pair the reference's or one explained before. */
const dragged = (power: string, name: string, r: Result, band?: number) => {
  const c = caseOf(name)
  const g = dragsOf(c, r.reads)
  for (const x of g.calls) CALLS.push({ name, power, band, k: x.k, card: x.card, golden: x.golden })
  const off = g.off
  const flips = r.drags.flatMap((d) => d.compared?.flips.map((f) => ({ k: d.k, f })) ?? [])
  const places = r.drags.reduce((s, d) => s + (d.compared?.places ?? 0), 0)
  const most = r.drags.reduce((m, d) => ({ tops: Math.max(m.tops, d.compared?.most.tops ?? 0), there: Math.max(m.there, d.compared?.most.there ?? 0), across: Math.max(m.across, d.compared?.most.across ?? 0) }), { tops: 0, there: 0, across: 0 })
  const cost = r.cost
  console.log(`  dragged: ${g.calls.length} calls (the reference's ${c.drags.length}), ${off.length} differ (${off.map((x) => `output ${x.k} (${x.card.join(', ')}) against (${x.golden.join(', ')})`).join('; ') || 'none'}); tiles compared in ${r.drags.filter((d) => d.compared).length} calls: ${flips.length} peaks turned, ${places} peaks at another place; largest differences where placed alike: height ${most.tops.toExponential(2)}, there ${most.there.toExponential(2)}, most of across ${most.across.toExponential(2)}; ms: detail ${((cost.ms.detail ?? 0) / r.outputs).toFixed(3)} an output, a call ${((cost.ms.drag ?? 0) / Math.max(1, cost.calls)).toFixed(3)} (${cost.calls} calls); drag bytes ${JSON.stringify(cost.dragBytes)}`)
  for (const { k, f } of flips) {
    const line = `output ${k} ${flipLine(f)}`
    FLIPS.push({ name, power, band, k, line, why: f.why, near: f.near })
    console.log(`  TURNED ${line}`)
  }
  expect(g.exact).toEqual([])
  // comparing, every call's tiles were read, each side's peaks sum to its pair, and no peak turned that float32 does not
  // explain
  const compared = new Map(r.drags.flatMap((d) => (d.compared ? [[d.k, d.compared] as const] : [])))
  if (r.drags.length) {
    expect(r.drags.length).toBe(c.drags.length)
    for (const d of r.drags) expect([d.k, d.compared?.card, d.compared?.golden]).toEqual([d.k, [...d.card], d.golden && [...d.golden]])
  }
  expect(flips.filter(({ f }) => !f.near).map(({ k, f }) => `output ${k} ${flipLine(f)}`)).toEqual([])
  expect(Math.max(most.tops, most.there, most.across)).toBeLessThanOrEqual(NEAR)
  for (const x of off) if (compared.has(x.k)) EXPLAINED.add(`${name} ${x.k} ${x.card.join(' ')}`)
  expect(off.filter((x) => !EXPLAINED.has(`${name} ${x.k} ${x.card.join(' ')}`)).map((x) => `output ${x.k} (${x.card.join(', ')}) against (${x.golden.join(', ')})`)).toEqual([])
}

onBoth('the border and whole-frame rows', (power) => {
  it.for(on(power))('%s', { timeout: 1_800_000 }, async (name) => {
    const r = await evaluate(power, name)
    writeResult(`gate-${name}-${power}.json`, r)
    const cost = judged(power, name, r)
    if (power === 'low-power') expect(cost.longestGpu).toBeLessThan(100)
  })
})

onBoth('the passes in bands of BAND rows', (power) => {
  it.for(BANDED.filter((n) => SUBSET.includes(n) && (power === 'default' || BANDED_LOW.includes(n))))('%s', { timeout: 1_800_000 }, async (name) => {
    const r = await evaluate(power, name, true, BAND)
    writeResult(`gate-${name}-${power}-bands.json`, r)
    const cost = judged(power, name, r, BAND)
    // the bands did run: each pass of every output, and of every source frame, in ceil(1,080 / BAND) pieces
    const bands = Math.ceil(H / BAND)
    expect([cost.encoded.masks, cost.encoded.stuck, cost.encoded.rows, cost.encoded.windows]).toEqual([1, 1, 1, 1].map(() => r.outputs * bands))
    expect([cost.encoded.follows, cost.encoded.heldRows, cost.encoded.heldColumns]).toEqual([1, 1, 1].map(() => r.follows.length * bands))
    // (step 6) each proof's plane in as many pieces, and a proof for every frame the reference made one for
    expect(cost.encoded.holdsBits ?? 0).toBe(cost.proofs * bands)
    expect(cost.proofs).toBeGreaterThanOrEqual(caseOf(name).holds.length)
    // (step 7) each output's detail in bands of its DETAIL_ROWS, each call's tiles in pieces of at most BAND
    expect(cost.encoded.detail).toBe(r.outputs * Math.ceil(DETAIL_ROWS / BAND))
    expect(cost.encoded.drag ?? 0).toBeGreaterThanOrEqual(cost.calls * Math.ceil(TILES / BAND))
    if (power === 'low-power') expect(cost.longestGpu).toBeLessThan(100)
  })
})

/** The difference of two runs (with proofs, with none) moves with the machine's load: 0.17 to 0.29 a proof over three
 * runs of the same code, once -0.02. So it is printed as a measurement and held only to a coarse line: a proof with an
 * awaited submit of its own read 0.8 before the grid was made on the card and is caught by it; its lightest reading,
 * 0.39, is NOT (the review of 7e0f2d9). The bound that binds is `allowed`, on an attempt's own batches: there one
 * awaited submit a proof is caught on 1903-812 and 1901-616 even at 0.39 (the lead, 2026-12-11 and 12). */
const PROOF_ALONE = 0.5

// The batches as an attempt runs them (none cut at a stored output, the store's 32 layers the only other bound), after
// the cases above warmed the card's costs: the awaited submits an output and the longest submit, and every row judged
describe.skipIf(!SUBSET.includes('1901-288'))('the batches of an attempt', () => {
  it.for(POWERS)('1901-288 (823 outputs) on %s: awaited submits an output', { timeout: 1_800_000 }, async (power) => {
    if (power === 'low-power' && !ALL) return
    const r = await evaluate(power, '1901-288', false)
    writeResult(`gate-batches-1901-288-${power}.json`, { ...r, reads: undefined })
    expect(r.uncaptured).toEqual([])
    expect(r.alive.left).toBe(0)
    const c = r.cost
    const per = (kind: string) => ((c.ms[kind] ?? 0) / r.outputs).toFixed(3)
    console.log(`batches 1901-288 on ${power}: ${r.outputs} outputs in ${(r.ms / 1000).toFixed(1)} s, ${c.batches} batches (${(r.outputs / c.batches).toFixed(1)} outputs a batch), ${c.submits} awaited submits (${(c.submits / r.outputs).toFixed(3)} an output); longest submit ${c.longestWall.toFixed(1)} ms (card ${c.longestGpu.toFixed(1)}); ms an output: prepare ${per('prepare')} output ${per('pan')} follows ${per('follows')} held ${per('heldRows')} ${per('heldColumns')} masks ${per('masks')} stuck ${per('stuck')} rows ${per('rows')} windows ${per('windows')}; proofs ${c.proofs}, ${proofMs(c).toFixed(3)} ms a proof; bytes ${c.bytes}`)
    expect(r.outputs).toBe(caseOf('1901-288').instants.length)
    const v = verdictOf(caseOf('1901-288'), r.reads)
    for (const line of v.exact.slice(0, 20)) console.log(`  ${line}`)
    expect([v.exact, v.over]).toEqual([[], []])
    dragged(power, '1901-288', r)
    decided('1901-288', r)
    // held to the flat SUBMITS, with no allowance for its 9 proofs and 328 calls (`allowed` would give 0.123): the long
    // attempt is the one the rate was set on, and it reads 0.060 to 0.069 on a calm card (0.113 on a loaded one)
    if (power === 'default') expect(c.submits / r.outputs).toBeLessThan(SUBMITS)
  })

  it.for(ATTEMPTS.filter((n) => SUBSET.includes(n)))('%s on default: its rows in an attempt\'s batches', { timeout: 1_800_000 }, async (name) => {
    const r = await evaluate('default', name, false)
    expect(r.uncaptured).toEqual([])
    expect(r.alive.left).toBe(0)
    // a batch makes one frame's passes on its first output at most: the other frames' ran on a later output of one
    // (none would mean the path is not run)
    const c = caseOf(name)
    const frames = new Set(c.outputs.map((o) => nearest(o.t, c.count))).size
    const later = frames - r.cost.batches
    const v = verdictOf(c, r.reads)
    console.log(`attempt ${name}: ${r.outputs} outputs in ${r.cost.batches} batches (${(r.outputs / r.cost.batches).toFixed(1)} outputs a batch), ${frames} source frames, at least ${later} of them on a later output of a batch; off ${v.exact.length} where none may be, within a bound ${v.loose.length}, over ${v.over.length}; awaited submits ${(r.cost.submits / r.outputs).toFixed(3)} an output (allowed ${allowed(r.outputs, r.cost.proofs, r.cost.calls).toFixed(3)}); proofs ${r.cost.proofs}, calls ${r.cost.calls}`)
    for (const line of [...v.exact, ...v.over].slice(0, 20)) console.log(`  ${line}`)
    expect(later).toBeGreaterThan(0)
    expect([v.exact, v.over]).toEqual([[], []])
    dragged('default', name, r)
    decided(name, r)
    expect(r.cost.submits / r.outputs).toBeLessThan(allowed(r.outputs, r.cost.proofs, r.cost.calls))
  })

  // (step 6) What the proofs cost in awaited submits: an attempt's batches with proofs against the same card's costs
  // with none (`bare`, carried read as nothing: never in play), the difference over the proofs made, printed and held
  // to PROOF_ALONE. The awaited submits an output of the run with the proofs stay under `allowed`.
  it.for(['1899-672', '1903-812', '1901-616'].filter((n) => SUBSET.includes(n)))('%s on default: the awaited submits a proof adds', { timeout: 1_800_000 }, async (name) => {
    const bare = await evaluate('default', name, false, undefined, true)
    const r = await evaluate('default', name, false)
    const proofs = r.cost.proofs
    const added = (r.cost.submits - bare.cost.submits) / Math.max(1, proofs)
    console.log(`proof cost ${name}: ${r.outputs} outputs, ${proofs} proofs, ${proofMs(r.cost).toFixed(3)} ms a proof; awaited submits ${r.cost.submits} (${(r.cost.submits / r.outputs).toFixed(3)} an output) against ${bare.cost.submits} with none (${(bare.cost.submits / r.outputs).toFixed(3)}): ${added.toFixed(3)} a proof; batches ${r.cost.batches} against ${bare.cost.batches}; longest submit ${r.cost.longestWall.toFixed(1)} ms (card ${r.cost.longestGpu.toFixed(1)})`)
    expect(proofs).toBeGreaterThanOrEqual(caseOf(name).holds.length)
    expect(added).toBeLessThan(PROOF_ALONE)
    expect(r.cost.submits / r.outputs).toBeLessThan(allowed(r.outputs, proofs, r.cost.calls))
  })
})

// The made-up case of torn (tests/gate/made-up.ts): no golden attempt has a torn pixel, so torn's rule is held here, on
// an answer stated by hand and made again by the model (tests/gate/follows-model.ts): each output's stuck and torn
// pixels, counts and windows, and its frame's strict, may and lone pixels. Whole, and in bands of BAND rows (the held
// block's dilation reaches 6 rows across the band edge at 533).
type MadeUp = Awaited<ReturnType<typeof madeUp>>
const madeUpOf = async (power: string, band?: number, two = false) =>
  await page.evaluate(([p, b, t]) => (window as unknown as { gate: { madeUp: (p: string, b: number | undefined, t: boolean) => Promise<unknown> } }).gate.madeUp(p, b, t), [power, band, two] as const) as MadeUp
describe('the made-up case of torn', () => {
  const frames = [0, 1, 2].map((k) => ({ w: W, h: H, v: Float64Array.from({ length: W * H }, (_, i) => madeUpAt(k, i % W, Math.floor(i / W))) }))
  const list = (m: Uint8Array | undefined) => (m ? Array.from(m.keys()).filter((i) => m[i]) : [])
  it.for([['default', undefined], ['low-power', undefined], ['default', BAND], ['low-power', BAND]] as const)('on %s, bands %s', { timeout: 600_000 }, async ([power, band]) => {
    const r = await madeUpOf(power, band)
    writeResult(`gate-made-up-${power}${band ? '-bands' : ''}.json`, { ...r, outputs: r.outputs.map((o) => ({ t: o.t, read: o.read, counts: [o.stuck.length, o.torn.length, o.strict.length, o.may.length, o.lone.length] })) })
    expect(r.uncaptured).toEqual([])
    const answer = madeUpAnswer(W)
    for (const o of r.outputs) {
      const want = answer[o.t as 0.4 | 1.4]
      const n = Math.round(o.t)
      const f = followsOf(frames, n, { [n - 1]: [-MADE_UP.speed, 0], [n + 1]: [MADE_UP.speed, 0] }, Math.fround(MADE_UP.tau))
      console.log(`made-up t ${o.t} on ${power}${band ? ` in bands of ${band}` : ''}: stuck ${o.read.stuck} (blob ${o.read.stuckMost}), torn ${o.read.torn} (blob ${o.read.tornMost}); frame ${n}: strict ${o.strict.length}, may ${o.may.length}, lone ${o.lone.length} (the model's ${list(f.strict).length}, ${list(f.may).length}, ${list(f.lone).length}); NEAR ${NEAR32}`)
      expect([o.stuck, o.torn]).toEqual([want.stuck, want.torn])
      expect([o.read.stuck, o.read.torn, o.read.stuckMost, o.read.tornMost]).toEqual([want.stuck.length, want.torn.length, want.stuckMost, want.tornMost])
      expect([o.strict, o.may, o.lone]).toEqual([list(f.strict), list(f.may), list(f.lone)])
    }
    if (band) expect([r.encoded.follows, r.encoded.stuck]).toEqual([2 * Math.ceil(H / band), 2 * Math.ceil(H / band)])
  })
})

// (the review of step 5, findings 3 and 4) The made-up case of two tracks at the frame's edge (tests/gate/made-up.ts):
// the switch (a made-up border pixel strictly followed by B is stuck judged on frame n's own pixel, not on the image
// the border holds there) and torn across tracks (L's lone pixels torn only where B too moves them far, inside frame n
// and over NEAR), as stated by hand; every stuck pixel, and each track's strict, may and lone, as the model makes them
// (tests/gate/follows-model.ts, the made-up pixels of the border given by hand). Whole and in bands of BAND rows.
describe('the made-up case of two tracks at the edge', () => {
  const list = (m: Uint8Array | undefined) => (m ? Array.from(m.keys()).filter((i) => m[i]) : [])
  const want = twoAnswer(W)
  // the model's, made once when first asked
  let made: { follows: ReturnType<typeof followsOf>[], model: ReturnType<typeof stuckOf> } | undefined
  const modelOf = () => {
    if (made) return made
    const frames = [0, 1, 2].map((k) => ({ w: W, h: H, v: Float64Array.from({ length: W * H }, (_, i) => twoAt(k, i % W, Math.floor(i / W)) / 65535) }))
    const tau = Math.fround(TWO.tau)
    const follows = [0, 1].map((s) => followsOf(frames, 1, { 0: s ? [0, -TWO.speed] : [-TWO.speed, 0], 2: s ? [0, TWO.speed] : [TWO.speed, 0] }, tau))
    return made = { follows, model: stuckOf(stuckInOf(frames[1]!, { 0: [-2.4, 0], 1: [0, -2.4] }, 0, tau, new Set(want.bad)), { 0: follows[0]!, 1: follows[1]! }) }
  }
  it.for([['default', undefined], ['low-power', undefined], ['default', BAND], ['low-power', BAND]] as const)('on %s, bands %s', { timeout: 600_000 }, async ([power, band]) => {
    const r = await madeUpOf(power, band, true)
    writeResult(`gate-made-up-two-${power}${band ? '-bands' : ''}.json`, { ...r, outputs: r.outputs.map((o) => ({ t: o.t, read: o.read, counts: [o.bad.length, o.stuck.length, o.torn.length, ...o.follows.flatMap((f) => [f.strict.length, f.may.length, f.lone.length])] })) })
    expect(r.uncaptured).toEqual([])
    const [o] = r.outputs
    const { follows, model } = modelOf()
    const has = (l: number[], i: number) => l.includes(i)
    console.log(`made-up two on ${power}${band ? ` in bands of ${band}` : ''}: bad ${o!.bad.length} (${o!.bad.join(' ')}), stuck ${o!.read.stuck} (the model's ${list(model.stuck).length}; ${want.stuck.map((i) => has(o!.stuck, i) ? 1 : 0).join('')} at the border's), torn ${o!.read.torn} (blob ${o!.read.tornMost}): ${o!.torn.map((i) => `(${i % W}, ${Math.floor(i / W)})`).join(' ')}; strict, may, lone ${o!.follows.map((f) => [f.strict.length, f.may.length, f.lone.length].join(' ')).join('; ')} (the model's ${follows.map((f) => [list(f.strict), list(f.may), list(f.lone)].map((x) => x.length).join(' ')).join('; ')})`)
    // by hand
    expect([o!.bad, o!.ghost]).toEqual([want.bad, []])
    expect([want.stuck.filter((i) => !has(o!.stuck, i)), want.notStuck.filter((i) => has(o!.stuck, i))]).toEqual([[], []])
    expect(has(o!.stuck, want.switched)).toBe(true)
    expect(o!.torn).toEqual(want.torn)
    expect([o!.read.torn, o!.read.tornMost]).toEqual([4, 4])
    // by the model
    expect(o!.follows.map((f) => [f.strict, f.may, f.lone])).toEqual(follows.map((f) => [list(f.strict), list(f.may), list(f.lone)]))
    expect(o!.stuck).toEqual(list(model.stuck))
    expect(o!.read.stuck).toBe(o!.stuck.length)
  })
})

// (step 7) The distribution over every call the card made against the reference's (the cases above, unbanded and banded,
// both adapters, the attempts): how many calls differ by how much in (dragged, judged), and why each turned peak turned.
// The bound held per call is DRAG_BOUND (2 of each, the design's stop).
describe.skipIf(!SUBSET.length)('the dragged calls over the subset', () => {
  it('the distribution of the differences, every turned peak', () => {
    const by = new Map<string, number>()
    for (const x of CALLS) {
      const key = `${x.card[0] - x.golden[0]} ${x.card[1] - x.golden[1]}`
      by.set(key, (by.get(key) ?? 0) + 1)
    }
    const runs = new Set(CALLS.map((x) => `${x.name} ${x.power} ${x.band ?? ''}`)).size
    console.log(`dragged over the subset: ${CALLS.length} calls in ${runs} runs; (difference in dragged, in judged): ${[...by].sort((a, b) => b[1] - a[1]).map(([k, n]) => `(${k.replace(' ', ', ')}) ${n}`).join(', ')}; largest |difference| dragged ${Math.max(0, ...CALLS.map((x) => Math.abs(x.card[0] - x.golden[0])))}, judged ${Math.max(0, ...CALLS.map((x) => Math.abs(x.card[1] - x.golden[1])))} (each turned peak explained by float32 or the case fails)`)
    const why = new Map<string, number>()
    for (const f of FLIPS) why.set(`${f.why.join(', ') || 'none'}${f.near ? '' : ' NOT EXPLAINED'}`, (why.get(`${f.why.join(', ') || 'none'}${f.near ? '' : ' NOT EXPLAINED'}`) ?? 0) + 1)
    console.log(`turned peaks: ${FLIPS.length}, by what turned: ${[...why].map(([k, n]) => `${k} ${n}`).join('; ') || 'none'}`)
    for (const f of FLIPS) console.log(`  ${f.name} on ${f.power}${f.band ? ` in bands of ${f.band}` : ''}: ${f.line}`)
    writeResult('gate-dragged.json', { calls: CALLS, flips: FLIPS })
    expect(CALLS.length).toBeGreaterThan(0)
  })
})
