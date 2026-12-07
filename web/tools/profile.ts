// (wire3) The profile of the tab's own linking: shots of a file linked one after another as the analyst links them
// (harness/shadow.ts `shadowShots`: the first read, the scout with its kept cells, the shadow's judge), on one adapter,
// with nothing else in the tab: per shot the shadow's account and its cost by stage (each card's submits, their wait,
// their time on the card's clock, the bytes read back; the reads' decode, copy, check, luma; the tracks' ops by kind).
// Writes $CADENCE_OUT/results/profile-<name>.json as it goes; with the file `trips`, what an awaited submit costs
// (harness/shadow.ts roundTrips, `<shots>` the count). Run only through rig/run.sh:
//   rig/run.sh node tools/profile.ts <default | low-power> <file under the golden folder> <name> <shots: a JSON file of [a, b]>
import { readFileSync } from 'node:fs'
import { chromium } from 'playwright'

import { rig } from '../tests/rig.ts'

const [power, file, name, list] = process.argv.slice(2)
if (!power || !file || !name || !list) throw new Error('usage: tools/profile.ts <power> <file> <name> <shots.json> (file `trips`: harness/shadow.ts roundTrips, `list` its count)')
const { cdp, url } = rig()
const browser = await chromium.connectOverCDP(cdp, { timeout: 20_000 })
const page = await (browser.contexts()[0] ?? await browser.newContext()).newPage()
await page.goto(`${url}/harness/shadow.html`, { timeout: 30_000 })
await page.waitForFunction(() => 'shadow' in window, undefined, { timeout: 30_000 })
const t0 = performance.now()
const trips = file === 'trips'
const shots = trips ? [] : JSON.parse(readFileSync(list, 'utf8')) as [number, number][]
const r = trips ? await page.evaluate(([p, n]) => (window as unknown as { shadow: { roundTrips: (...a: unknown[]) => Promise<unknown> } }).shadow.roundTrips(p, n), [power, Number(list)] as const) : await page.evaluate(([p, f, s, o]) => (window as unknown as { shadow: { shadowShots: (...a: unknown[]) => Promise<unknown> } }).shadow.shadowShots(p, f, s, o), [power, file, shots, `profile-${name}.json`] as const)
console.log(JSON.stringify({ ...(r as object), seconds: Math.round((performance.now() - t0) / 1000) }))
await page.close()
await browser.close()
