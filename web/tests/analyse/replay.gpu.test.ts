/// <reference types="node" />
import type { recordGate } from '../../harness/shadow.ts'

import { existsSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { chromium } from 'playwright'
import { expect, it } from 'vite-plus/test'

import { parse, stringify } from '../../src/record/index.ts'
import { rig, writeResult } from '../rig.ts'
import { replayInput } from './replay.ts'

// CADENCE_REPLAY selects an entire file, or a list of shot starts in it. Both names are relative to CADENCE_GOLDEN.
const golden = process.env.CADENCE_GOLDEN
const config = process.env.CADENCE_REPLAY
const { file, record, starts, native = false } = config
  ? JSON.parse(config) as { file: string, record: string, starts?: number[], native?: boolean }
  : { file: 'ep.mkv', record: '', starts: [20782] }
const have = !!config || (!!golden && existsSync(join(golden, file)))

it.skipIf(!have)('the tab gate with the record’s tracks and tau fixed, its readings decided again', { timeout: config ? 3_600_000 : 180_000 }, async () => {
  const original = parse(readFileSync(config ? join(golden!, record) : join(import.meta.dirname, '../golden/oracle-ep-readings.json'), 'utf8'))
  const input = replayInput(original, starts)
  const { shots } = input
  const json = stringify(input)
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
      expect(measured.attempts).toBe(shots.length)
      for (const [i, s] of measured.shots.entries()) {
        const ref = shots[i]!
        const a = ref.moved ?? ref.tried!, b = s.moved ?? s.tried!
        expect(s.frames).toEqual(ref.frames)
        expect(b.tracks).toEqual(a.tracks)
        expect(b.lead).toBe(a.lead)
        expect(b.tau).toBe(a.tau)
        if (native) expect(out.results[i]).toMatchObject({ kind: { format: 'I420', native: true } })
        if (!config) expect(s.verdict).toBe(ref.verdict)
      }
    } finally {
      await page.close()
    }
  } finally {
    await browser.close()
  }
})
