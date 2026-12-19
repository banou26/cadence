/// <reference types="node" />
import type { Browser, Page } from 'playwright'
import type { Shot } from '../../src/record/index.ts'
import type { sameInputs, shadowGate } from '../../harness/shadow.ts'

import { existsSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { chromium } from 'playwright'
import { afterAll, beforeAll, describe, expect, it } from 'vite-plus/test'

import { decide, DEFAULT } from '../../src/gate/policy.ts'
import { attemptOf, inputsOf, outputsIn, parse, stringify } from '../../src/record/index.ts'
import { replayInput } from './replay.ts'
import { rig, writeResult } from '../rig.ts'

// (wire2) The tab's own analysis in shadow (src/analyse/shadow.ts) on a shot of the reference episode's own file
// ($CADENCE_GOLDEN/ep.mkv) read as the analyst reads it, on both adapters (harness/shadow.ts): every frame's float32
// luma rounds to the half precision luma of the same read, bit for bit; the shot's chains, tracks and order end where
// the reference's run 1877 ends it on its own frames. Shot 204 (frames 20782 to 20795: the identity 0.1153 and a
// translation 0.0978 of 12 holds, "0.32% of the frame holds still, under 0.5%: one moving image", a moved attempt; on
// the tab's frames the reference's own analysis gives the same: analysis1 spec 3); on the 5090 also shot 43 (frames
// 5303 to 5350: the identity 0.0266 and a translation 0.0198, "8.51% of the frame holds still over one moving track",
// with layers switched off as at e5e9bb3 "layers are switched off: " before it, the order `repeat`, the stage `layers`).

const GOLDEN = process.env.CADENCE_GOLDEN ?? ''
const have = GOLDEN !== '' && existsSync(join(GOLDEN, 'ep.mkv'))

type Brief = { model: string, support: number, holds: number }
type Result = {
  lumaOff: number, frames: number, verdict?: string, uncaptured: string[], passes: number, wall: number,
  judged: { stage: string, reason: string, tracks: Brief[], tau?: number, shares?: number[], frames: { read2: number, read3: number, kept: number }, longestGpu: number, paced: { submits: number, paced: number } },
}

let browser: Browser, page: Page
beforeAll(async () => {
  if (!have) return
  const { cdp, url } = rig()
  browser = await chromium.connectOverCDP(cdp, { timeout: 20_000 })
  page = await (browser.contexts()[0] ?? await browser.newContext()).newPage()
  await page.goto(`${url}/harness/shadow.html`, { timeout: 30_000 })
  await page.waitForFunction(() => 'shadow' in window, undefined, { timeout: 30_000 })
})
afterAll(async () => { if (have) { await page?.close(); await browser?.close() } })

describe.skipIf(!have)('independent native motion estimates', () => {
  for (const [tag, first] of [['ys', 4925], ['wi', 30417], ['yn', 6907], ['rz', 10249], ['rz', 28982], ['wi', 13104], ['wi', 29142], ['tg', 23652], ['tg', 27244]] as const) {
    const file = `${tag}.mkv`
    it.skipIf(!existsSync(join(GOLDEN, file)))(`${tag} from ${first}`, { timeout: 300_000 }, async () => {
      const record = parse(readFileSync(join(import.meta.dirname, '../golden', `record-${tag}-readings.json`), 'utf8'))
      const shot = record.shots.find((s) => s.frames[0] === first)!
      const r = await page.evaluate(([f, [a, b], n]) => (window.shadow.shadowGate as typeof shadowGate)('default', f, a, b, n, true), [file, shot.frames, record.media.frames] as const)
      writeResult(`local-motion-${tag}-${first}.json`, r)
      if (!('judged' in r) || !r.judged) throw new Error(JSON.stringify(r))
      expect(r.uncaptured).toEqual([])
      expect(r.alive.leftBytes).toBe(0)
      // (samplings1, 19 Dec 2026) the share read as cli.shares reads it, with no sampling of its own: ys 4925 stays
      // over 0.5% at the reference's own 3.67%; yn 6907 (0.42%) and wi 30417 (0.044%, 32 held) are moved below, as the
      // reference converts them
      if (tag === 'ys') {
        expect(r.judged.stage).toBe('layers')
        expect(r.judged.order!.share).toBeGreaterThan(0.03)
        expect(r.judged.gate).toBeUndefined()
      } else if (tag === 'rz' && first === 28982) {
        const attempt = attemptOf(record, shot)!
        const expected = decide(attempt, attempt.inputs, DEFAULT)
        expect(shot.verdict).toBe('repeat')
        expect(expected.held).toHaveLength(98)
        expect(r.judged.gate).toMatchObject({ end: 'judged', verdict: 'repeat', why: expected.why, fell: true })
        expect(r.judged.gate!.held.map((h) => h.k)).toEqual(expected.held.map((h) => h.k))
      } else if (tag === 'tg') {
        expect(['layers', 'band']).toContain(r.judged.stage)
        expect(r.judged.order!.share).toBeGreaterThanOrEqual(0.003)
        expect(r.judged.gate).toBeUndefined()
      } else {
        if (tag === 'wi' && first === 30417) expect(shot.moved!.held).toHaveLength(32)
        expect(r.judged.stage).toBe('moved')
        expect(r.judged.gate).toMatchObject({ end: 'judged', verdict: 'moved', kind: { native: true } })
        expect(r.judged.gate!.held.map((h) => h.k)).toEqual(shot.moved!.held?.map((h) => h.k) ?? [])
      }
    })
  }
})

describe.skipIf(!have)('the player and gate read the same native planes', () => {
  for (const [tag, first] of [['ys', 11600], ['rz', 7741], ['wi', 0], ['yn', 132], ['tg', 17507]] as const) {
    const file = `${tag}.mkv`
    it.skipIf(!existsSync(join(GOLDEN, file)))(`every accepted frame of ${tag} from ${first}`, { timeout: 120_000 }, async () => {
      const record = parse(readFileSync(join(import.meta.dirname, '../golden', `record-${tag}-readings.json`), 'utf8'))
      const input = replayInput(record, [first])
      const json = stringify(input)
      const r = await page.evaluate(([f, text]) => (window.shadow.sameInputs as typeof sameInputs)(f, text), [file, json] as const)
      writeResult(`native-inputs-${tag}.json`, r)
      const count = input.shots[0]!.frames[1] - first + 1
      expect(r).toMatchObject({ gate: 'judged', native: true, seen: count, played: count, off: [], errors: [] })
    })
  }
})

const shadowTab = async (power: string, a: number, b: number, fault: boolean | 'uncaught' | 'gone' | 'reread' | 'float32' = false) => await page.evaluate(([p, x, y, f]) => (window as unknown as { shadow: { shadowTab: (p: string, file: string, a: number, b: number, f: boolean | 'uncaught' | 'gone' | 'reread' | 'float32') => Promise<unknown> } }).shadow.shadowTab(p, 'ep.mkv', x, y, f), [power, a, b, fault] as const) as Result

// (wire3, the review of 5c6c457, 10: the test of 240 checked only the constant) a shot of 241 frames reaches the
// shadow's judge: it is `long`, not linked, and its scout's kept cells are all let go
describe.skipIf(!have)('the shadow\'s longest shot, through its judge', () => {
  it('241 frames: long, nothing linked, every cell let go', { timeout: 120_000 }, async () => {
    const r = await page.evaluate(() => (window as unknown as { shadow: { shadowLong: (p: string, n: number) => Promise<unknown> } }).shadow.shadowLong('default', 241)) as { judged: { stage: string, reason: string }, cells: number, freed: number, uncaptured: string[] }
    expect(r.judged.stage).toBe('long')
    expect(r.judged.reason).toMatch(/^241 frames, over 240/)
    expect(r.freed).toBe(r.cells)
    expect(r.uncaptured).toEqual([])
  })
})

describe.skipIf(!have).for(['default', 'low-power'] as const)('the shadow on %s', (power) => {
  // (bands1, 19 Dec 2026) Auto's margins on the order are 0 (shadow.ts ORDER_BANDS): its share 0.31% on the tab's own
  // numbers is under 0.5%, so the order is 'moved' in its own words, as the reference's
  it('shot 204: the float32 luma, the tracks, tau and the order: moved', { timeout: 600_000 }, async () => {
    const r = await shadowTab(power, 20782, 20795)
    writeResult(`shadow-204-${power}.json`, r)
    expect(r.uncaptured).toEqual([])
    expect(r.frames).toBe(14)
    expect(r.lumaOff).toBe(0)
    const j = r.judged
    expect(j.stage).toBe('moved')
    expect(j.reason).toMatch(/^0\.\d\d% of the frame holds still, under 0\.5%: one moving image$/)
    expect(j.tracks.map((t) => t.model)).toEqual(['identity', 'translation'])
    expect(Math.abs(j.tracks[1]!.support - 0.0978)).toBeLessThanOrEqual(0.002)
    expect(j.tracks[1]!.holds).toBe(12)
    expect(j.tau).toBeGreaterThanOrEqual(3 / 255)
    expect(j.shares![1]).toBe(1)
    expect(j.shares![0]).toBeLessThan(0.005)
    // what each read kept: the shot's luma from the first read (wire3, cut 2: no second read), then only the frames tau
    // and the evidence read (third)
    expect(j.frames.read2).toBe(0)
    expect(j.frames.kept).toBe(14)
    // (wire3, the review of 5c6c457, 7) every submit of the chains, the tracks and the order waited on the player's word
    expect(j.paced.submits).toBeGreaterThan(20)
    expect(j.paced.paced).toBe(j.paced.submits)
    // (the shadow's own passes of the player's word, counted by the harness: the cards' and its reads')
    expect(r.passes).toBeGreaterThan(j.paced.submits)
    if (power === 'low-power') expect(j.longestGpu).toBeLessThan(100)
  })

  // (wire2, H2) an error of the card while a shot is linked ends that shot's linking, its words kept: here a buffer the
  // card copies from is destroyed (a validation error), so its read-back would have been zeros
  it('an error of the card ends the shot\'s linking: "could not run", never a result made of zeros', { timeout: 600_000 }, async () => {
    const r = await shadowTab(power, 20782, 20795, true)
    writeResult(`shadow-fault-${power}.json`, r)
    expect(r.judged.stage).toBe('failed')
    expect(r.judged.reason).toMatch(/^could not run: /)
    expect(r.judged.tracks).toEqual([])
    expect(r.uncaptured.length).toBeGreaterThan(0)
  })

  // (wire3, the review of 5c6c457, 2) an error the device records uncaught while the shot is linked (an internal error
  // outside the scopes, an earlier submit's error delivered late, the device's loss) ends it too
  it.skipIf(power === 'low-power')('an error recorded uncaught meanwhile ends the shot\'s linking: "could not run"', { timeout: 600_000 }, async () => {
    const r = await shadowTab(power, 20782, 20795, 'uncaught')
    writeResult(`shadow-uncaught-${power}.json`, r)
    expect(r.judged.stage).toBe('failed')
    expect(r.judged.reason).toBe('could not run: an error recorded uncaught')
    expect(r.judged.tracks).toEqual([])
  })

  // (wire3, the review of 5c6c457, 9) a shot no longer wanted (the viewer sought away, the analysis stopped) is given up
  // at the shadow's next submit or read, its buffers let go, no card error: here from its 30th pass of the player's word
  it.skipIf(power === 'low-power')('a shot no longer wanted is given up at its next submit: left', { timeout: 600_000 }, async () => {
    const r = await shadowTab(power, 20782, 20795, 'gone')
    writeResult(`shadow-gone-${power}.json`, r)
    expect(r.judged.stage).toBe('left')
    expect(r.judged.reason).toMatch(/^given up: /)
    expect(r.passes).toBe(30)
    expect(r.uncaptured).toEqual([])
  })

  // (wire3, the review of 7af19b1, B7) the shot linked from the first read's kept luma and from a second read of its
  // own (the fallback): the same stage, reason, tracks' briefs (rounded), tau and shares (the harness's first read, not
  // the analyst's onCard)
  it.skipIf(power === 'low-power')('shot 43 from the luma kept by its first read and from a second read: the same stage, reason, tracks\' briefs, tau and shares', { timeout: 600_000 }, async () => {
    const kept = await shadowTab(power, 5303, 5350)
    const again = await shadowTab(power, 5303, 5350, 'reread')
    const single = await shadowTab(power, 5303, 5350, 'float32')
    writeResult(`shadow-reread-${power}.json`, { kept, again, single })
    expect(kept.judged.frames.read2).toBe(0)
    for (const r of [again, single]) {
      expect(r.uncaptured).toEqual([])
      expect(r.judged.frames.read2).toBe(48)
      for (const k of ['stage', 'reason', 'tracks', 'tau', 'shares'] as const) expect(r.judged[k]).toEqual(kept.judged[k])
    }
  })

  it.skipIf(power === 'low-power')('shot 43: the shares send it over one moving track, layers switched off: its stage layers', { timeout: 600_000 }, async () => {
    const r = await shadowTab(power, 5303, 5350)
    writeResult(`shadow-43-${power}.json`, r)
    expect(r.uncaptured).toEqual([])
    expect(r.lumaOff).toBe(0)
    expect(r.judged.stage).toBe('layers')
    expect(r.judged.reason).toMatch(/^layers are switched off: \d+\.\d\d% of the frame holds still over one moving track$/)
    expect(r.judged.tracks.map((t) => t.model)).toEqual(['identity', 'translation'])
  })
})

// (slice 6, step 8b) The tab's own gate of a shot in the shadow (shadow.ts `gateShot`), as the analyst asks it, on two
// golden shots of the reference episode (run 1898's gate cases, out/agents/wire3/golden/gate): 1898-40 (frames 5107 to
// 5178, a translation of 1.45 px a frame, 0.03% held still; the reference converts it) and 1898-116 (frames 13468 to
// 13516, 1.04 px a frame, 0.00%; the reference refuses it: nothing to gain). On the tab's own frames and tracks the
// verdict may rightly differ (tabgate1 design 4.4): PRINTED, not asserted. Asserted, the invariants: the gate judged
// the shot, with a verdict and a reason; every output scored (the policy DEFAULT stops nowhere) at the record's
// instants, a row for each output between source frames; the fourth read's frames of the third read's kind; the room
// asked for the bytes the attempt took, estimated before it ran EQUAL to those it reported, and given back once;
// nothing the gate made left alive; on the integrated GPU every submit under 100 ms.
const GATED: [string, number, number][] = [['1898-40', 5107, 5178], ['1898-116', 13468, 13516]]
const F32 = 1920 * 1080 * 4
type Gate = {
  entry?: Shot
  end: string, verdict: string, why: string, held: { k: number, t: number, check: string, why: string }[], fell: boolean, outputs: number, rows: number, between: number,
  kind: unknown, moving: number, proofs: number, room: number, bytes: { estimate: number, reported: number },
  cost: { submits: number, outputs: number, batches: number, proofs: number, calls: number, ranges: number, frames: number, cardMs: number, wallMs: number, longestWall: number, longestGpu: number, bytes: number, engineBytes: number, cardBytes: number },
}
type GateResult = {
  instants: number[], uncaptured: string[], wall: number,
  judged: { stage: string, reason: string, kind?: unknown, lead?: number, tau?: number, shares?: number[], gate?: Gate },
  room: { frames: number, before: number, dropped: number, alive: number, given: number, left?: string[] }[], alive: { before: number, peak: number, left: number, leftBytes: number, what: string[] },
  costs: string[],
}
describe.skipIf(!have).for(['default', 'low-power'] as const)('(step 8b) the gate in the shadow on %s', (power) => {
  for (const [name, a, b] of GATED) {
    it(`${name}: judged, the invariants held, the verdict printed`, { timeout: 900_000 }, async () => {
      const r = await page.evaluate(([p, x, y]) => (window as unknown as { shadow: { shadowGate: (p: string, file: string, a: number, b: number, frames: number) => Promise<unknown> } }).shadow.shadowGate(p, 'ep.mkv', x, y, 34092), [power, a, b] as const) as GateResult
      writeResult(`shadow-gate-${name}-${power}.json`, r)
      const ref = JSON.parse(readFileSync(join(GOLDEN, 'gate', name, 'case.json'), 'utf8')) as { mode: string, reason: string | null, why: string[], instants: number[] }
      const j = r.judged, gt = j.gate
      const c = gt?.cost
      console.log(`gate ${name} on ${power}: order ${j.stage} (${j.reason}); gate ${gt?.end}: ${gt?.verdict}: ${gt?.why}; the reference: ${ref.mode}${ref.reason ? ` (${ref.reason})` : ''}; held ${gt?.held.length} (${[...new Set(gt?.held.map((h) => h.check))].join(' ')}), fell ${gt?.fell}; outputs ${gt?.outputs}, between source frames ${gt?.between}, rows ${gt?.rows}; moving ${gt?.moving}, frames with a proof ${gt?.proofs}; room ${gt?.room} float32 frames (${r.room.map((x) => `alive before ${x.before}, let go ${x.dropped}, alive when it allocated ${x.alive}, given back ${x.given}`).join('; ')}); bytes estimated ${gt?.bytes.estimate}, reported ${gt?.bytes.reported} (engine ${c?.engineBytes}, card ${c?.cardBytes}); the device's bytes before the judge ${r.alive.before}, at most during it ${r.alive.peak}, left ${r.alive.left} (${r.alive.leftBytes} bytes); awaited submits ${c?.submits} (${c ? (c.submits / Math.max(1, c.outputs)).toFixed(3) : '-'} an output), batches ${c?.batches}, proofs ${c?.proofs}, calls ${c?.calls}, ranges ${c?.ranges} of ${c?.frames} frames; card ${c?.cardMs.toFixed(1)} ms, gate wall ${c ? (c.wallMs / 1000).toFixed(1) : '-'} s (${c ? (c.wallMs / (b - a + 1)).toFixed(1) : '-'} ms a frame), the judge ${(r.wall / 1000).toFixed(1)} s; longest submit ${c?.longestWall.toFixed(1)} ms (card ${c?.longestGpu.toFixed(1)})`)
      console.log(`gate ${name} on ${power}: left by the judge: ${JSON.stringify(r.alive.what)}; left by the gate: ${JSON.stringify(r.room.map((x) => x.left))}; the device's costs: ${r.costs.length} kinds`)
      expect(r.uncaptured).toEqual([])
      expect(j.stage).toBe('moved')
      expect(gt).toBeDefined()
      // a verdict and a reason
      expect([gt!.end, gt!.verdict === 'moved' || gt!.verdict === 'repeat']).toEqual(['judged', true])
      expect(gt!.why).toMatch(gt!.verdict === 'moved' ? /^moved$/ : /^refused: ./)
      // every output scored at the record's instants, a row for each between source frames
      expect(r.instants).toEqual(ref.instants)
      expect(gt!.outputs).toBe(r.instants.length)
      expect(gt!.between).toBe(r.instants.filter((t) => t !== Math.floor(t)).length)
      expect(gt!.rows).toBe(gt!.between)
      const entry = gt!.entry!
      const saved = entry.moved?.readings ?? entry.tried!.readings
      const span = outputsIn(a, b, 34092, [2, 5])
      expect([entry.frames, entry.first, entry.outputs, entry.verdict]).toEqual([[a, b], span.first, span.outputs, gt!.verdict])
      const count = b - a + 1
      const replay = decide({ count, tau: saved.tau! }, inputsOf(saved, r.instants, count), DEFAULT)
      expect([replay.verdict, replay.why, replay.fell]).toEqual([gt!.verdict, gt!.why, gt!.fell])
      expect(replay.held.map(({ k, t, check, why }) => ({ k, t, check, why }))).toEqual(gt!.held)
      // the fourth read's frames of the third read's kind
      expect(gt!.kind).toEqual(j.kind)
      // the room: the bytes estimated before, reported after, equal; asked once and given back once
      expect(gt!.bytes.reported).toBe(gt!.bytes.estimate)
      expect(gt!.room).toBe(Math.ceil(gt!.bytes.estimate / F32))
      expect(r.room.map((x) => [x.frames, x.given])).toEqual([[gt!.room, 1]])
      // nothing the gate made left alive when it gave its room back; (the review of 8b) nothing the judge made left
      // once the shadow is let go (src/link/tracks.ts settles its last uniforms)
      expect(r.room.map((x) => x.left)).toEqual([[]])
      expect(r.alive.what).toEqual([])
      // (the review of 8b, 7) the gate's card learned into the costs the shadow keeps for its device
      expect(r.costs.length).toBeGreaterThan(0)
      if (power === 'low-power') expect(c!.longestWall).toBeLessThan(100)
    })
  }
})
