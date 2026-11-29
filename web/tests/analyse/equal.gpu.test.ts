/// <reference types="node" />
import type { Browser, Page } from 'playwright'

import { existsSync, readdirSync, readFileSync, rmSync } from 'node:fs'
import { join } from 'node:path'
import { chromium } from 'playwright'
import { afterAll, beforeAll, describe, expect, it } from 'vite-plus/test'

import { rig, writeResult } from '../rig.ts'

// The player taking the record the analyst grows (analysis1 spec 6.3): with the oracle, a converted shot shows the
// outputs the player shows today from the whole record, code for code (every picture made from 212.9 s to 219 s, the
// moved shot 40 and the shots after it, its SHA-256 through the player's capture), and a stretch the analyst has not
// reached plays at source timing.

const GOLDEN = process.env.CADENCE_GOLDEN ?? ''
const have = GOLDEN !== '' && existsSync(join(GOLDEN, 'ep.mkv')) && existsSync(join(GOLDEN, 'oracle-ep.json'))

let browser: Browser, page: Page
beforeAll(async () => {
  if (!have) return
  const { cdp, url } = rig()
  browser = await chromium.connectOverCDP(cdp, { timeout: 20_000 })
  page = await (browser.contexts()[0] ?? await browser.newContext()).newPage()
  await page.goto(`${url}/tests/analyse/page/index.html`, { timeout: 30_000 })
  await page.waitForFunction(() => 'cadence' in window, undefined, { timeout: 30_000 })
})
afterAll(async () => { if (have) { await page.close(); await browser.close() } })

type Run = { player: { final: { convertedAt: number[], fellBack: unknown[], entries: { taken: number, kept: number, pending: number }, totals: { late: number, dropped: number } } }, entries: { i: number }[], failures: Record<string, string | undefined> }
const run = async (plan: Record<string, unknown>) =>
  (await page.evaluate((p) => (window as unknown as { cadence: { aheadRun: (x: unknown) => Promise<unknown> } }).cadence.aheadRun(p), plan)) as Run

const hashes = (label: string) => {
  const dir = join(rig().out, 'results', 'hash', label)
  return Object.fromEntries(readdirSync(dir).sort().map((f) => [f, readFileSync(join(dir, f), 'utf8')]))
}

describe.skipIf(!have)('the player on the record the analyst grows', () => {
  it('shows every output of a converted shot as from the whole record, code for code', { timeout: 900_000 }, async () => {
    for (const label of ['whole', 'grown']) rmSync(join(rig().out, 'results', 'hash', label), { recursive: true, force: true })
    // the clock at a tenth of real time: every picture is read back before it is due (the play's decisions unchanged)
    const common = { from: 205_000, seconds: 14, rate: 0.1, pause: 3000, capture: { from: 212_900, to: 219_000 } }
    const whole = await run({ ...common, player: 'record-ep.json', noAnalyst: true, capture: { ...common.capture, label: 'hash/whole' } })
    const grown = await run({ ...common, player: 'grow', capture: { ...common.capture, label: 'hash/grown' } })
    writeResult('equal-whole.json', whole)
    writeResult('equal-grown.json', grown)
    expect(whole.failures).toEqual({})
    expect(grown.failures).toEqual({})
    expect(whole.player.final.convertedAt).toEqual([5107])
    expect(grown.player.final.convertedAt).toEqual([5107])
    expect(grown.player.final.entries.taken).toBeGreaterThan(0)
    const a = hashes('whole'), b = hashes('grown')
    expect(Object.keys(a).filter((k) => k.includes('-pan.')).length).toBe(180)
    expect(Object.keys(b)).toEqual(Object.keys(a))
    expect(b).toEqual(a)
    expect([grown.player.final.totals.late, grown.player.final.totals.dropped]).toEqual([0, 0])
  })
})
