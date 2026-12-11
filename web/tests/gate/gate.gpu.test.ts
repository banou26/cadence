/// <reference types="node" />
import type { Browser, Page } from 'playwright'
import type { gateCase } from '../../harness/gate.ts'

import { chromium } from 'playwright'
import { afterAll, beforeAll, describe, expect, it } from 'vite-plus/test'

import { ownOf } from '../../src/gate/card.ts'
import { meanOf } from '../../src/gate/order.ts'
import { rig, writeResult } from '../rig.ts'
import { caseOf, exactRow, fromHex, fullRows, GATE_CASES } from './gate-golden.ts'

// (slice 6, step 4) The gate's border and whole-frame rows on the card (src/gate/card.ts, src/wgsl/gate.wgsl) against the
// reference's gate (web/tools/analysis.py gate), fed its uint16 frames, tracks, tau and instants: for every output the
// counts of bad, ghost and apart and the window maxima of bad and ghost, so the rows `made up`, `blob`, `ghost`, `ghost
// blob` and `moved` (shares through their hex); for the outputs whose masks the case stores, bad, ghost and apart bit for
// bit, and the window maxima made again on the host from the card's own masks. On a translation lead every one is the
// reference's; on another lead (positions in float32 where the reference has doubles, class 2) the differing pixels are
// printed with where they lie, within BOUND a mask. Each pass's ms an output and the awaited submits an output printed.
// The 16 subset cases on the 5090; on the integrated GPU two named (CADENCE_GATE_ALL=1: all 16 there too).

const ALL = process.env.CADENCE_GATE_ALL === '1'
const SUBSET = GATE_CASES.filter((n) => caseOf(n).masks)
// a translation first, then a similarity: the order the work was proven in
const NAMED = ['1898-342', '1899-629']
const ORDERED = [...NAMED.filter((n) => SUBSET.includes(n)), ...SUBSET.filter((n) => !NAMED.includes(n))]
const on = (power: string) => (ALL || power === 'default' ? ORDERED : ORDERED.filter((n) => NAMED.includes(n)))
/** On a lead that is not a translation: at most this many pixels of a mask may differ, and a count or maximum by as much. */
const BOUND = 16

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
const evaluate = async (power: string, name: string, compare = true) =>
  await page.evaluate(([p, n, c]) => (window as unknown as { gate: { gateCase: (p: string, n: string, o: undefined, c: boolean) => Promise<unknown> } }).gate.gateCase(p, n, undefined, c), [power, name, compare] as const) as Result

describe('the subset', () => {
  it('names golden cases with stored masks, the two named among them', () => {
    expect(SUBSET.length).toBeGreaterThan(0)
    expect(NAMED.filter((n) => !SUBSET.includes(n))).toEqual([])
  })
})

describe.skipIf(!SUBSET.length).for(['default', 'low-power'] as const)('the border and whole-frame rows on %s', (power) => {
  it.for(on(power))('%s', { timeout: 1_800_000 }, async (name) => {
    const c = caseOf(name)
    const r = await evaluate(power, name)
    writeResult(`gate-${name}-${power}.json`, r)
    expect(r.uncaptured).toEqual([])
    expect(r.outputs).toBe(c.instants.length)
    const exact = c.tracks[c.lead!]!.model === 'translation'
    // every output against the reference's counts, shares (by their hex) and window maxima
    const off: string[] = []
    let worst = 0
    const differ = (what: string, k: number, ours: number, theirs: number) => {
      if (ours === theirs) return
      off.push(`${what} of output ${k} (t ${c.outputs[k]!.t}): ${ours} against ${theirs}`)
      worst = Math.max(worst, Math.abs(ours - theirs))
    }
    for (const read of r.reads) {
      const o = c.outputs[read.k]!
      expect(read.t).toBe(o.t)
      differ('bad count', read.k, read.bad, o.masks.bad![0])
      differ('made up share', read.k, meanOf(read.bad, 1920 * 1080), fromHex(o.shares[0]!))
      if (o.t === Math.floor(o.t)) continue
      differ('apart count', read.k, read.apart, o.masks.apart![0])
      differ('moved share', read.k, meanOf(read.apart, 1920 * 1080), fromHex(o.shares[1]!))
      differ('ghost count', read.k, read.ghost, o.masks.ghost![0])
      differ('ghost share', read.k, meanOf(read.ghost, 1920 * 1080), fromHex(o.shares[3]!))
      differ('blob', read.k, read.badMost, o.patches[2]!)
      differ('ghost blob', read.k, read.ghostMost, o.patches[3]!)
    }
    // the rows themselves: the case's rows with no stop, one an output between frames, in order
    const rows = fullRows(c).map(exactRow)
    const between = r.reads.filter((x) => x.t !== Math.floor(x.t))
    expect(between.map((x) => x.t)).toEqual(rows.map((x) => x.t))
    const rowsOff = between.flatMap((x, i) => {
      const own = ownOf(x)
      return (['made up', 'moved', 'blob', 'ghost', 'ghost blob'] as const).filter((k) => own[k] !== rows[i]![k]).map((k) => `${k} of row ${i}: ${own[k]} against ${rows[i]![k]}`)
    })
    const masks = r.compared.map((s) => ({ k: s.k, ...s.differ }))
    const cost = r.cost
    const per = (kind: string) => (cost.ms[kind] ?? 0) / r.outputs
    console.log(`gate ${name} on ${power} (${c.tracks[c.lead!]!.model} lead): ${r.outputs} outputs in ${(r.ms / 1000).toFixed(1)} s; counts off ${off.length} (largest ${worst}), rows off ${rowsOff.length}; stored masks ${masks.length}, differing pixels bad ${masks.reduce((s, m) => s + m.bad, 0)} ghost ${masks.reduce((s, m) => s + m.ghost, 0)} apart ${masks.reduce((s, m) => s + m.apart, 0)}`)
    console.log(`  ms an output: prepare ${per('prepare').toFixed(3)} output ${(per('pan') + per('zoom') + per('still')).toFixed(3)} masks ${per('masks').toFixed(3)} rows ${per('rows').toFixed(3)} windows ${per('windows').toFixed(3)}; awaited submits ${cost.submits} (${(cost.submits / r.outputs).toFixed(3)} an output) in ${cost.batches} batches (${(r.outputs / cost.batches).toFixed(1)} outputs a batch); longest submit ${cost.longestWall.toFixed(1)} ms (card ${cost.longestGpu.toFixed(1)}); bytes ${cost.bytes}`)
    for (const line of [...off, ...rowsOff].slice(0, 30)) console.log(`  ${line}`)
    for (const s of r.compared) {
      for (const m of ['bad', 'ghost', 'apart'] as const) if (s.differ[m]) console.log(`  output ${s.k} ${m}: ${s.differ[m]} pixels differ, at ${s.where[m].slice(0, 12).map(([x, y, v]) => `(${x}, ${y}) ours ${v}`).join(', ')}`)
    }
    // the card's window maxima are those of its own masks
    for (const s of r.compared) expect([s.k, s.windows.bad[0], s.windows.ghost[0]]).toEqual([s.k, s.windows.bad[1], s.windows.ghost[1]])
    expect(r.compared.length).toBe(c.masks!.outputs.length)
    if (exact) {
      expect(off).toEqual([])
      expect(rowsOff).toEqual([])
      expect(masks.filter((m) => m.bad || m.ghost || m.apart)).toEqual([])
    } else {
      expect(worst).toBeLessThanOrEqual(BOUND)
      for (const m of masks) expect([m.k, Math.max(m.bad, m.ghost, m.apart) <= BOUND]).toEqual([m.k, true])
    }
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
