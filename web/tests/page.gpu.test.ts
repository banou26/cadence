/// <reference types="node" />
import type { Browser, Page } from 'playwright'

import { existsSync, realpathSync } from 'node:fs'
import { join } from 'node:path'
import { chromium } from 'playwright'
import { afterAll, beforeAll, describe, expect, it } from 'vite-plus/test'

import { NO_ADAPTER, NO_WEBGPU } from '../src/play/say.ts'
import { rig, writeResult } from './rig.ts'

// The owner's page (/play/) where it cannot go on (band1): a browser with no WebGPU (the owner's Firefox on Linux), one
// that gives no adapter, a file it cannot read, a record of another file. Each gets one plain sentence and no stack, and
// no worker is left running where nothing can be done. The files by their paths over CDP, as the picker gives them.

const GOLDEN = process.env.CADENCE_GOLDEN ?? ''
const have = GOLDEN !== '' && existsSync(join(GOLDEN, 'ep.mkv'))

let browser: Browser
beforeAll(async () => { if (have) browser = await chromium.connectOverCDP(rig().cdp, { timeout: 20_000 }) })
afterAll(async () => { if (have) await browser.close() })

/** The page with `init` run before its script, the workers it makes counted (and ended when it ends them). */
const open = async (init?: () => void) => {
  const p = await (browser.contexts()[0] ?? await browser.newContext()).newPage()
  await p.addInitScript(() => {
    const made: Worker[] = []
    let ended = 0
    const Original = window.Worker
    window.Worker = class extends Original {
      constructor(url: string | URL, options?: WorkerOptions) {
        super(url, options)
        made.push(this)
      }

      override terminate() {
        ended++
        super.terminate()
      }
    }
    ;(window as unknown as { workers: unknown }).workers = { made: () => made.length, ended: () => ended }
  })
  if (init) await p.addInitScript(init)
  await p.goto(`${rig().url}/play/?sink=none`)
  await p.waitForFunction(() => document.readyState === 'complete')
  return p
}
const give = async (p: Page, files: string[]) => {
  const cdp = await p.context().newCDPSession(p)
  const { root } = await cdp.send('DOM.getDocument')
  const { nodeId } = await cdp.send('DOM.querySelector', { nodeId: root.nodeId, selector: '#file' })
  await cdp.send('DOM.setFileInputFiles', { nodeId, files })
}
const until = async (p: Page, sel: string, re: RegExp, ms = 60_000) => {
  const t = Date.now()
  let text = ''
  while (Date.now() - t < ms) {
    text = (await p.locator(sel).textContent()) ?? ''
    if (re.test(text)) return text
    await p.waitForTimeout(200)
  }
  return text
}

/** The workers made and not ended. */
const running = async (p: Page) => p.evaluate(() => {
  const w = (window as unknown as { workers: { made: () => number, ended: () => number } }).workers
  return w.made() - w.ended()
})
/** After a sentence: no worker left, the chooser shown with the sentence, and another file plays (follow1). */
const usableAfter = async (p: Page, sentence: string) => {
  expect(await running(p)).toBe(0)
  expect(await p.locator('#drop').isVisible()).toBe(true)
  expect(await p.locator('#say').textContent()).toBe(sentence)
  expect(await p.locator('#player').isVisible()).toBe(false)
  await give(p, [realpathSync(`${GOLDEN}/ep.mkv`)])
  expect(await until(p, '#numbers', /^ready$|outputs due/)).toMatch(/^ready$|outputs due/)
  expect(await p.locator('#player').isVisible()).toBe(true)
}

describe.skipIf(!have)('the owner\'s page where it cannot go on', () => {
  it('a browser with no WebGPU: one plain sentence, no stack, no worker started', { timeout: 120_000 }, async () => {
    const p = await open(() => { Object.defineProperty(Navigator.prototype, 'gpu', { get: () => undefined, configurable: true }) })
    try {
      expect(await p.evaluate(() => 'gpu' in navigator && navigator.gpu !== undefined)).toBe(false)
      await give(p, [realpathSync(`${GOLDEN}/ep.mkv`)])
      const said = await until(p, '#say', /\S/)
      expect(said).toBe(NO_WEBGPU)
      expect(await p.evaluate(() => (window as unknown as { workers: { made: () => number } }).workers.made())).toBe(0)
      expect(await p.locator('#player').isHidden()).toBe(true)
    } finally {
      await p.close()
    }
  })

  it('a browser whose WebGPU gives no adapter: one plain sentence, no worker started', { timeout: 120_000 }, async () => {
    const p = await open(() => { GPU.prototype.requestAdapter = async () => null })
    try {
      await give(p, [realpathSync(`${GOLDEN}/ep.mkv`)])
      expect(await until(p, '#say', /\S/)).toBe(NO_ADAPTER)
      expect(await p.evaluate(() => (window as unknown as { workers: { made: () => number } }).workers.made())).toBe(0)
    } finally {
      await p.close()
    }
  })

  it('a file it cannot read: one plain sentence that says what to choose, no stack', { timeout: 120_000 }, async () => {
    const p = await open()
    try {
      // the reference's table of values: no video at all
      await give(p, [realpathSync(`${GOLDEN}/to_float.f32`)])
      const line = await until(p, '#numbers', /Matroska|stopped/)
      writeResult('page-unreadable.json', { line })
      expect(line).toBe('"to_float.f32" cannot be read as a Matroska video: choose the episode\'s .mkv file.')
      await usableAfter(p, line)
    } finally {
      await p.close()
    }
  })

  // a video the browser's decoder refuses, made for real: H.264 High 10 (`ffmpeg -f lavfi -i testsrc2=size=640x360:rate=
  // 24000/1001 -t 3 -c:v libx264 -pix_fmt yuv420p10le -profile:v high10 hi10.mkv`, in $CADENCE_GOLDEN)
  it.skipIf(!existsSync(join(GOLDEN, 'hi10.mkv')))('a video the browser cannot decode: one plain sentence, no worker left, another file plays after', { timeout: 180_000 }, async () => {
    const p = await open()
    try {
      await give(p, [realpathSync(`${GOLDEN}/hi10.mkv`)])
      const line = await until(p, '#numbers', /decode|stopped|Matroska/)
      writeResult('page-refused.json', { line })
      expect(line).toMatch(/^This browser cannot decode the video of "hi10\.mkv" \(avc1\.\w+\): open it in Chrome or Edge on a machine that decodes it in hardware\.$/)
      await usableAfter(p, line)
    } finally {
      await p.close()
    }
  })

  it('the film\'s end: paused there, the button says Play, the time no further than the film\'s length', { timeout: 180_000 }, async () => {
    const p = await open()
    try {
      await give(p, [realpathSync(`${GOLDEN}/ep.mkv`)])
      await until(p, '#numbers', /^ready$|outputs due/)
      const length = await until(p, '#time', /\d+:\d+ \/ \d+:\d+/)
      // a click on the bar's last hundredth, then Play: 14 s of film left at most
      const box = (await p.locator('#seek').boundingBox())!
      await p.mouse.click(box.x + box.width * 0.995, box.y + box.height / 2)
      await p.waitForTimeout(1500)
      await p.click('#toggle')
      await p.waitForTimeout(25_000)
      const time = (await p.locator('#time').textContent()) ?? ''
      writeResult('page-end.json', { length, time, toggle: await p.locator('#toggle').textContent() })
      const [now, all] = time.split(' / ')
      expect(now).toBe(all)
      expect(await p.locator('#toggle').textContent()).toBe('Play')
    } finally {
      await p.close()
    }
  })

  // a lost device made for real (follow1): Chrome's GPU process crashed under a playing film, once (the player is started
  // again where it was) and again (this Chrome then gives no adapter: one sentence, the chooser shown, no worker left).
  // Opt-in (CADENCE_GPU_CRASH=1), run alone: after the second crash this browser has no GPU for the rest of the rig's run.
  it.skipIf(!process.env.CADENCE_GPU_CRASH)('the GPU process crashed under a playing film: started again once; when it cannot be, one plain sentence', { timeout: 180_000 }, async () => {
    const p = await open()
    try {
      await give(p, [realpathSync(`${GOLDEN}/ep.mkv`), join(import.meta.dirname, 'golden', 'record-ep.json')])
      await until(p, '#numbers', /^ready$|outputs due/)
      await p.click('#toggle')
      await p.waitForTimeout(4000)
      const cdp = await browser.newBrowserCDPSession()
      await cdp.send('Browser.crashGpuProcess')
      const once = await until(p, '#numbers', /GPU lost and started again 1;/, 30_000)
      await p.waitForTimeout(3000)
      const played = (await p.locator('#time').textContent()) ?? ''
      await cdp.send('Browser.crashGpuProcess')
      const twice = await until(p, '#numbers', /GPU lost and started again 2;|GPU stopped/, 30_000)
      writeResult('page-lost.json', { once, played, twice })
      expect(once).toMatch(/late 0 .*GPU lost and started again 1;/)
      expect(played).not.toMatch(/^0:0[0-3] /)
      if (!/started again 2;/.test(twice)) {
        expect(twice).toBe('The GPU stopped answering and the page could not start it again: reload the page.')
        expect(await running(p)).toBe(0)
        expect(await p.locator('#drop').isVisible()).toBe(true)
      }
    } finally {
      await p.close()
    }
  })

  // held1: the reference's record of the episode under the default given with it: the page names its run and policy and
  // counts the outputs held (shot 45 holds two, 225.9 and 226.1 s into the film)
  it('the episode with its record under the default: the run and the policy said, the two held outputs of shot 45 counted', { timeout: 180_000 }, async () => {
    const p = await open()
    try {
      await give(p, [realpathSync(`${GOLDEN}/ep.mkv`), join(import.meta.dirname, 'golden', 'record-ep-default.json')])
      await until(p, '#numbers', /^ready$|outputs due/)
      // to 224 s (shot 44), then 8 s of play
      await p.evaluate(() => {
        const bar = document.getElementById('seek') as HTMLInputElement
        bar.value = '224000'
        bar.dispatchEvent(new Event('change'))
      })
      await p.waitForTimeout(1500)
      await p.click('#toggle')
      const line = await until(p, '#numbers', /outputs held 2\)/, 30_000)
      writeResult('page-held.json', { line })
      expect(line).toMatch(/shots converted \d+ \(outputs held 2\), fallen back 0, /)
      expect(line).toContain('record: run 1908-20261212-1315-mushoku-tensei-s2-01-0000-whole-episode-6ba9f99-default, made under the policy every check skip, the edge from 8 px, the original past 50% held; ')
      expect(line).toMatch(/late 0 /)
    } finally {
      await p.close()
    }
  })

  it('a record of another file given with the episode: said, not used; the episode is analysed', { timeout: 120_000 }, async () => {
    const p = await open()
    try {
      await give(p, [realpathSync(`${GOLDEN}/ep.mkv`), join(import.meta.dirname, 'golden', 'record-ys.json')])
      const line = await until(p, '#numbers', /analysis/)
      writeResult('page-other-record.json', { line })
      expect(line).toMatch(/^.*"record-ys\.json" is not used: it is the record of "[^"]+", not of "[^"]+\.mkv"; analysis: /)
    } finally {
      await p.close()
    }
  })
})
