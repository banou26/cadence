import { afterAll, beforeAll, describe, expect, it } from 'vite-plus/test'

import type { Page } from 'playwright'

import { call, chromeCommandLine, openHarness, rig, writeResult } from './rig.ts'

// The rig's own proof, before any shader: both adapters of this machine are real hardware, the Chrome under test is
// muted and on the nested compositor, and one compute pass gives exact integers on each.

let page: Page
let close: () => Promise<void>

beforeAll(async () => {
  ({ page, close } = await openHarness())
})
afterAll(async () => close?.())

describe('the rig', () => {
  it('runs a muted Chrome on the nested compositor, never the owner\'s', () => {
    const args = chromeCommandLine()
    expect(args).toContain('--mute-audio')
    expect(args).toContain('--ozone-platform=wayland')
    expect(args.some((a) => a.startsWith('--user-data-dir=') && a.includes(rig().out))).toBe(true)
    expect(process.env.CADENCE_RIG_SOCKET).toBeTruthy()
    expect(process.env.CADENCE_RIG_SOCKET).not.toBe('wayland-1')
  })

  it('runs Chrome as a viewer\'s, with no WebGPU developer features unless CADENCE_DEVELOPER=1 asks', () => {
    expect(chromeCommandLine().includes('--enable-webgpu-developer-features')).toBe(process.env.CADENCE_DEVELOPER === '1')
  })
})

describe('the adapters', () => {
  it('default is the NVIDIA card and low-power the AMD part, neither a fallback, both with timestamps', async () => {
    const answer = await call(page, 'adapters', [])
    writeResult('adapters.json', answer)
    const [high, low] = answer.adapters
    expect(high && 'info' in high && high.info.vendor).toBe('nvidia')
    expect(low && 'info' in low && low.info.vendor).toBe('amd')
    for (const a of answer.adapters) {
      if (!('info' in a)) throw new Error(`${a.power}: ${a.error}`)
      expect(a.info.isFallbackAdapter).toBe(false)
      expect(a.features).toContain('timestamp-query')
      expect(a.uncaptured).toEqual([])
    }
  })

  it.for(['default', 'low-power'] as const)('one compute pass on %s gives every integer exactly', async (power) => {
    const answer = await call(page, 'trivial', [power])
    writeResult(`trivial-${power}.json`, answer)
    expect(answer.wrong).toBe(0)
    expect(answer.count).toBe(1 << 20)
    expect(answer.uncaptured).toEqual([])
  })
})
