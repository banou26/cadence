/// <reference types="node" />
import type { Browser, Page } from 'playwright'
import type { gateCase, madeUp } from '../../harness/gate.ts'

import { chromium } from 'playwright'
import { afterAll, beforeAll, describe, expect, it } from 'vite-plus/test'

import { H, W } from '../../src/host.ts'
import { NEAR32 } from '../../src/render/host.ts'
import { nearest } from '../../src/record/timeline.ts'
import { rig, writeResult } from '../rig.ts'
import { caseOf, GATE_CASES } from './gate-golden.ts'
import { carriedAlone, decisionOf, verdictOf } from './gate-verdict.ts'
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

const ALL = process.env.CADENCE_GATE_ALL === '1'
const SUBSET = GATE_CASES.filter((n) => caseOf(n).masks)
// (step 6) the translation that carried refuses at 51, then the one at 52, then a similarity with proofs; then step 5's
// named: a translation, and a translation with stuck pixels and two moving tracks
const NAMED = ['1903-812', '1899-672', '1899-629', '1898-342', '1901-319']
// on the integrated GPU (every piece its own submit), the named but 1899-672 (234 frames, 44 proofs)
const LOW = ['1903-812', '1899-629', '1898-342', '1901-319']
const ORDERED = [...NAMED.filter((n) => SUBSET.includes(n)), ...SUBSET.filter((n) => !NAMED.includes(n))]
const on = (power: string) => (ALL || power === 'default' ? ORDERED : ORDERED.filter((n) => LOW.includes(n)))
/** (the review of 89b8971, 2) Rows a band at most in the banded cases: under the 15 rows of a window, so that every
 * window crosses a band edge, and 1,080 = 83 x 13 + 1, so that the last band is one row. */
const BAND = 13
// a translation with the most outputs of bad and ghost pixels (24 and 9, blob up to 75, 4 proofs), step 5's named three
// (1899-629: 7 proofs of a similarity) and (step 6) 1903-812's 18 proofs, on the 5090 only
const BANDED = ['1898-342', '1899-629', '1901-731', '1901-319', '1903-812']
const BANDED_LOW = ['1898-342', '1899-629', '1901-319']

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
const evaluate = async (power: string, name: string, compare = true, band?: number, bare = false) =>
  await page.evaluate(([p, n, c, b, x]) => (window as unknown as { gate: { gateCase: (p: string, n: string, o: undefined, c: boolean, b?: number, x?: boolean) => Promise<unknown> } }).gate.gateCase(p, n, undefined, c, b, x), [power, name, compare, band, bare] as const) as Result
const HOLD_KINDS = ['holdsFrame', 'warpRows', 'warpColumns', 'holdsLight', 'cellMedians', 'holdsGrid', 'pairBits', 'holdsTold', 'holdsBits']
/** The proofs' ms a proof made, on the card's clock. */
const proofMs = (cost: Result['cost']) => HOLD_KINDS.reduce((s, k) => s + (cost.ms[k] ?? 0), 0) / Math.max(1, cost.proofs)
/** The verdict from the card's own rows (decisionOf), printed; on a lead whose moving tracks are all translations every
 * part of it the reference's, else the stop, the verdict and the words. */
const decided = (name: string, r: Result) => {
  const c = caseOf(name)
  const d = decisionOf(c, r.reads)
  console.log(`  the verdict from the card's rows: ${d.verdict} (the reference's ${c.mode}), stop row ${d.stop ?? '-'} (the reference's ${c.stop ?? '-'}): ${d.why}${d.unstopped ? `; unstopped: ${d.unstopped}` : ''}${d.loose.length ? `; moved on a track that is not a translation: ${d.loose.join('; ')}` : ''}`)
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
  decided(name, r)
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
  it.for(BANDED.filter((n) => SUBSET.includes(n) && (ALL || power === 'default' || BANDED_LOW.includes(n))))('%s', { timeout: 1_800_000 }, async (name) => {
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
    if (power === 'low-power') expect(cost.longestWall).toBeLessThan(100)
  })
})

/** (the review of step 5, 2) The cases judged again in an attempt's batches: they cross source frames, so a frame's
 * passes run on a later output of a batch, read its own records there (frameAt of k > 0), and borrow `sums` between
 * the windows of the output before and the dilation (the comparing runs cut a batch at each source frame and never run
 * that path). The two-track case with stuck pixels, and the two whose stuck rows the reviewer's stale-frame mutant
 * moved (1902-162 by 130 differences, 1901-616 by 65). */
const ATTEMPTS = ['1901-319', '1902-162', '1901-616', '1903-812', '1899-672']
/** The awaited submits an output past which this step stops (a round trip costs 3.7 to 5.9 ms in play), and (step 6) a
 * proof past which it stops. An attempt's batches may take SUBMITS an output and PROOF a proof more (the review of step
 * 6, 2): a shot with a proof every source frame (2.5 outputs a frame) is allowed 0.1 an output more by the proofs. */
const SUBMITS = 0.1
const PROOF = 0.25
const allowed = (outputs: number, proofs: number) => SUBMITS + PROOF * proofs / outputs
/** The difference of two runs (with proofs, with none) moves with the machine's load: 0.17 to 0.29 a proof over three
 * runs of the same code, once -0.02. So it is printed as a measurement and held only to the line that a proof with an
 * awaited submit of its own would cross (0.8 before the grid was made on the card, 0.39 at the least); the bound that
 * binds in play is `allowed`, on an attempt's own batches (the lead, 2026-12-11). */
const PROOF_ALONE = 0.5

// The batches as an attempt runs them (none cut at a stored output, the store's 32 layers the only other bound), after
// the cases above warmed the card's costs: the awaited submits an output and the longest submit, and every row judged
describe.skipIf(!SUBSET.includes('1901-288'))('the batches of an attempt', () => {
  it.for(['default', 'low-power'] as const)('1901-288 (823 outputs) on %s: awaited submits an output', { timeout: 1_800_000 }, async (power) => {
    if (power === 'low-power' && !ALL) return
    const r = await evaluate(power, '1901-288', false)
    writeResult(`gate-batches-1901-288-${power}.json`, { ...r, reads: undefined })
    expect(r.uncaptured).toEqual([])
    const c = r.cost
    const per = (kind: string) => ((c.ms[kind] ?? 0) / r.outputs).toFixed(3)
    console.log(`batches 1901-288 on ${power}: ${r.outputs} outputs in ${(r.ms / 1000).toFixed(1)} s, ${c.batches} batches (${(r.outputs / c.batches).toFixed(1)} outputs a batch), ${c.submits} awaited submits (${(c.submits / r.outputs).toFixed(3)} an output); longest submit ${c.longestWall.toFixed(1)} ms (card ${c.longestGpu.toFixed(1)}); ms an output: prepare ${per('prepare')} output ${per('pan')} follows ${per('follows')} held ${per('heldRows')} ${per('heldColumns')} masks ${per('masks')} stuck ${per('stuck')} rows ${per('rows')} windows ${per('windows')}; proofs ${c.proofs}, ${proofMs(c).toFixed(3)} ms a proof; bytes ${c.bytes}`)
    expect(r.outputs).toBe(caseOf('1901-288').instants.length)
    const v = verdictOf(caseOf('1901-288'), r.reads)
    for (const line of v.exact.slice(0, 20)) console.log(`  ${line}`)
    expect([v.exact, v.over]).toEqual([[], []])
    decided('1901-288', r)
    if (power === 'default') expect(c.submits / r.outputs).toBeLessThan(SUBMITS)
  })

  it.for(ATTEMPTS.filter((n) => SUBSET.includes(n)))('%s on default: its rows in an attempt\'s batches', { timeout: 1_800_000 }, async (name) => {
    const r = await evaluate('default', name, false)
    expect(r.uncaptured).toEqual([])
    // a batch makes one frame's passes on its first output at most: the other frames' ran on a later output of one
    // (none would mean the path is not run)
    const c = caseOf(name)
    const frames = new Set(c.outputs.map((o) => nearest(o.t, c.count))).size
    const later = frames - r.cost.batches
    const v = verdictOf(c, r.reads)
    console.log(`attempt ${name}: ${r.outputs} outputs in ${r.cost.batches} batches (${(r.outputs / r.cost.batches).toFixed(1)} outputs a batch), ${frames} source frames, at least ${later} of them on a later output of a batch; off ${v.exact.length} where none may be, within a bound ${v.loose.length}, over ${v.over.length}; awaited submits ${(r.cost.submits / r.outputs).toFixed(3)} an output (allowed ${allowed(r.outputs, r.cost.proofs).toFixed(3)}); proofs ${r.cost.proofs}`)
    for (const line of [...v.exact, ...v.over].slice(0, 20)) console.log(`  ${line}`)
    expect(later).toBeGreaterThan(0)
    expect([v.exact, v.over]).toEqual([[], []])
    decided(name, r)
    expect(r.cost.submits / r.outputs).toBeLessThan(allowed(r.outputs, r.cost.proofs))
  })

  // (step 6) What the proofs cost in awaited submits: an attempt's batches with proofs against the same card's costs
  // with none (`bare`, carried read as nothing: never in play), the difference over the proofs made; past PROOF a proof
  // this step stops. The awaited submits an output with the proofs stay under SUBMITS.
  it.for(['1899-672', '1903-812', '1901-616'].filter((n) => SUBSET.includes(n)))('%s on default: the awaited submits a proof adds', { timeout: 1_800_000 }, async (name) => {
    const bare = await evaluate('default', name, false, undefined, true)
    const r = await evaluate('default', name, false)
    const proofs = r.cost.proofs
    const added = (r.cost.submits - bare.cost.submits) / Math.max(1, proofs)
    console.log(`proof cost ${name}: ${r.outputs} outputs, ${proofs} proofs, ${proofMs(r.cost).toFixed(3)} ms a proof; awaited submits ${r.cost.submits} (${(r.cost.submits / r.outputs).toFixed(3)} an output) against ${bare.cost.submits} with none (${(bare.cost.submits / r.outputs).toFixed(3)}): ${added.toFixed(3)} a proof; batches ${r.cost.batches} against ${bare.cost.batches}; longest submit ${r.cost.longestWall.toFixed(1)} ms (card ${r.cost.longestGpu.toFixed(1)})`)
    expect(proofs).toBeGreaterThanOrEqual(caseOf(name).holds.length)
    expect(added).toBeLessThan(PROOF_ALONE)
    expect(r.cost.submits / r.outputs).toBeLessThan(allowed(r.outputs, proofs))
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
