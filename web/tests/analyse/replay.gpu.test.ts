/// <reference types="node" />
import type { recordGate } from '../../harness/shadow.ts'

import { existsSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { chromium } from 'playwright'
import { expect, it } from 'vite-plus/test'

import { attemptOf, attemptsOf, parse, stringify } from '../../harness/record.ts'
import { decide, DEFAULT } from '../../src/gate/policy.ts'
import { recordOf } from '../cases.ts'
import { rig, writeResult } from '../rig.ts'

// CADENCE_REPLAY selects an entire file, or a list of shot starts in it. Both names are relative to CADENCE_GOLDEN.
const golden = process.env.CADENCE_GOLDEN
const config = process.env.CADENCE_REPLAY
const { file, record, starts, native = false } = config
  ? JSON.parse(config) as { file: string, record: string, starts?: number[], native?: boolean }
  : { file: 'ep.mkv', record: '', starts: [20782] }
const have = !!config || (!!golden && existsSync(join(golden, file)))

it.skipIf(!have)('the tab gate with the record’s tracks and tau fixed, its readings decided again', { timeout: config ? 3_600_000 : 180_000 }, async () => {
  const film = attemptsOf(config ? parse(readFileSync(join(golden!, record), 'utf8')) : recordOf('ep-readings'), starts)
  const { shots } = film
  const json = stringify(film)
  const { cdp, url } = rig()
  const browser = await chromium.connectOverCDP(cdp, { timeout: 20_000 })
  try {
    const page = await (browser.contexts()[0] ?? await browser.newContext()).newPage()
    try {
      await page.goto(`${url}/harness/shadow.html`, { timeout: 30_000 })
      await page.waitForFunction(() => 'shadow' in window, undefined, { timeout: 30_000 })
      const out = await page.evaluate(([name, text, planes]) =>
        (window.shadow.recordGate as typeof recordGate)('default', name, text, planes), [file, json, native] as const)
      writeResult('record-gate.json', out)
      expect(out.uncaptured).toEqual([])
      expect(out.results.filter((r) => r.end !== 'judged')).toEqual([])
      const measured = parse(out.measured)
      expect(measured.shots).toHaveLength(shots.length)
      for (const [i, s] of measured.shots.entries()) {
        const ref = shots[i]!
        const a = ref.moved ?? ref.tried!, b = s.moved ?? s.tried!
        expect(s.frames).toEqual(ref.frames)
        expect(b.tracks).toEqual(a.tracks)
        expect(b.lead).toBe(a.lead)
        expect(b.tau).toBe(a.tau)
        if (native) expect(out.results[i]).toMatchObject({ kind: { format: 'I420', native: true } })
        if (!config) expect(s.verdict).toBe(ref.verdict)
        // the readings as they were packed give the gate's own decision
        const again = attemptOf(measured, s), d = decide(again, again.inputs, DEFAULT)
        expect(d.verdict).toBe(s.verdict)
        if (s.moved) expect(d.held.map(({ k, t, why }) => ({ k, t, why }))).toEqual(s.moved.held ?? [])
      }
    } finally {
      await page.close()
    }
  } finally {
    await browser.close()
  }
})
