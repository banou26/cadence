/// <reference types="node" />
import type { Page } from 'playwright'

import { existsSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterAll, beforeAll, describe, expect, it } from 'vite-plus/test'

import { call, openHarness, writeResult } from '../rig.ts'

let page: Page, close: () => Promise<void>
beforeAll(async () => { ({ page, close } = await openHarness()) })
afterAll(async () => close?.())

// SHA-256 of packed I420, episode.COLOUR's rgb48le with a fourth channel of 65535 and both precisions of luma.
const samples = JSON.parse(readFileSync(join(import.meta.dirname, '../golden/i420.json'), 'utf8')) as [string, number, string, string, string, string][]

describe.for(['default', 'low-power'] as const)('native colour on %s', (power) => {
  it('reproduces the reference throughout a 1080p pattern, including the first and last rows', async () => {
    const r = await call(page, 'planeSamples', [power])
    expect(r.uncaptured).toEqual([])
    expect(r.frames).toEqual([[0, '6c154f159163f186017f3d80699a2de5e143b85d0bd2a83c7c5e5fda5307f65d', 'f6fee6aca3c2b1786d9cbc041d3555568ead1249af600dc870ef605e5d83448e']])
  })
  for (const tag of new Set(samples.map(([file]) => file))) {
    const file = `${tag}.mkv`
    const want = samples.filter(([t]) => t === tag).map(([, ...row]) => row)
    it.skipIf(!process.env.CADENCE_GOLDEN || !existsSync(join(process.env.CADENCE_GOLDEN, file)))(`${file} supplies the reference's planes and RGB values`, async () => {
      const r = await call(page, 'planeSamples', [power, file, want[0]![0], want.length])
      writeResult(`i420-${tag}-${power}.json`, r)
      expect(r.uncaptured).toEqual([])
      expect(r.frames).toEqual(want)
    })
  }
})
