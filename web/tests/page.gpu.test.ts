/// <reference types="node" />
import type { Browser, Page } from 'playwright'

import type { Values } from '../src/play/setting.ts'

import { existsSync, readdirSync, readFileSync, realpathSync, rmSync } from 'node:fs'
import { join } from 'node:path'
import { chromium } from 'playwright'
import { afterAll, beforeAll, describe, expect, it } from 'vite-plus/test'

import { timelineOf } from '../src/play/queue.ts'
import { NO_ADAPTER, NO_WEBGPU } from '../src/play/say.ts'
import { loaded, playOf, presetOf, settingLine, START, WORDS } from '../src/play/setting.ts'
import { parse } from '../src/record/index.ts'
import { call, openHarness, rig, writeResult } from './rig.ts'

// The owner's page (/play/) where it cannot go on (band1): a browser with no WebGPU (the owner's Firefox on Linux), one
// that gives no adapter, a file it cannot read, a record of another file. Each gets one plain sentence and no stack, and
// no worker is left running where nothing can be done. The files by their paths over CDP, as the picker gives them.

const GOLDEN = process.env.CADENCE_GOLDEN ?? ''
const have = GOLDEN !== '' && existsSync(join(GOLDEN, 'ep.mkv'))

let browser: Browser
beforeAll(async () => { if (have) browser = await chromium.connectOverCDP(rig().cdp, { timeout: 20_000 }) })
afterAll(async () => { if (have) await browser.close() })

/** The page with `init` run before its script, the workers it makes counted (and ended when it ends them). */
const open = async (init?: () => void, query = '') => {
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
  await p.goto(`${rig().url}/play/?sink=none${query}`)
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

  it('finishing a slow record read cannot close the next film', { timeout: 120_000 }, async () => {
    const p = await open()
    try {
      await p.evaluate(() => {
        File.prototype.text = function () {
          return this.name === 'slow.json'
            ? new Promise((resolve) => window.addEventListener('finish', () => resolve('{}'), { once: true }))
            : Blob.prototype.text.call(this)
        }
        const files = new DataTransfer()
        for (const name of ['old.mkv', 'slow.json']) files.items.add(new File([], name))
        document.dispatchEvent(new DragEvent('drop', { dataTransfer: files }))
      })
      await give(p, [realpathSync(`${GOLDEN}/ep.mkv`), READINGS])
      await p.locator('#settingbox').waitFor()
      await p.evaluate(() => window.dispatchEvent(new Event('finish')))
      await p.waitForTimeout(500)
      expect(await p.locator('#settingbox').isVisible()).toBe(true)
      expect(await p.evaluate(() => (window as unknown as { workers: { ended: () => number } }).workers.ended())).toBe(0)
      expect(await running(p)).toBe(1)
      const chooser = p.waitForEvent('filechooser')
      await p.click('#open')
      await (await chooser).setFiles(READINGS)
      expect(await until(p, '#say', /No video file/)).toMatch(/No video file/)
      expect(await p.locator('#say').isVisible()).toBe(true)
      expect(await p.locator('#player').isVisible()).toBe(true)
      expect(await running(p)).toBe(1)
      await give(p, [realpathSync(`${GOLDEN}/ep.mkv`), READINGS])
      await expect.poll(() => p.evaluate(() => (window as unknown as { workers: { ended: () => number } }).workers.ended())).toBe(1)
      await p.locator('#settingbox').waitFor()
      expect(await p.locator('#say').textContent()).toBe('')
      expect(await p.locator('#filename').textContent()).toBe(readings.media.name)
      expect(await running(p)).toBe(1)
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
      // A click within a thumb's radius of the right edge seeks to the end itself, where Play means replay.
      const duration = await p.locator('#seek').evaluate((el: HTMLInputElement) => Number(el.max))
      await seekPage(p, duration - 8000)
      await p.waitForFunction((before) => {
        const [here, end] = document.getElementById('time')!.textContent!.split(' / ')
        return here !== end && here !== before
      }, length.split(' / ')[0], { timeout: 15_000 })
      const start = await p.locator('#time').textContent()
      expect(await p.locator('#toggle').textContent()).toBe('Play')
      await p.click('#toggle')
      await p.waitForFunction(() => document.getElementById('toggle')!.textContent === 'Play', undefined, { timeout: 25_000 })
      const time = (await p.locator('#time').textContent()) ?? ''
      writeResult('page-end.json', { length, start, time, toggle: await p.locator('#toggle').textContent() })
      const [now, all] = time.split(' / ')
      expect(now).toBe(all)
      expect(await p.locator('#toggle').textContent()).toBe('Play')
      await p.click('#toggle')
      expect(await until(p, '#time', /^0:0[1-9] \/ /, 15_000)).toMatch(/^0:0[1-9] \/ /)
      expect(await p.locator('#toggle').textContent()).toBe('Pause')
      await p.click('#toggle')
      await p.locator('#seek').press('End')
      expect(await until(p, '#time', /^(\d+:\d+) \/ \1$/, 15_000)).toBe(time)
      await p.click('#toggle')
      expect(await until(p, '#time', /^0:0[1-9] \/ /, 15_000)).toMatch(/^0:0[1-9] \/ /)
      expect(await p.locator('#toggle').textContent()).toBe('Pause')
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
      const line = await until(p, '#numbers', /frames skipped 2\)/, 30_000)
      writeResult('page-held.json', { line })
      expect(line).toMatch(/shots converted \d+ \(frames skipped 2\), shots the player kept original 0, /)
      expect(line).toContain('record: run 1908-20261212-1315-mushoku-tensei-s2-01-0000-whole-episode-6ba9f99-default, made with Skip for every check, frame edge from 8 px, original if over 50% skipped; ')
      expect(line).toMatch(/late 0 /)
    } finally {
      await p.close()
    }
  })

  it('a record of another file given with the episode: said, not used; the episode is analysed', { timeout: 120_000 }, async () => {
    const p = await open()
    try {
      await give(p, [realpathSync(`${GOLDEN}/ep.mkv`), join(import.meta.dirname, 'golden', 'record-ys.json')])
      const line = await until(p, '#numbers', /; analysis: /)
      writeResult('page-other-record.json', { line })
      expect(line).toMatch(/^.*"record-ys\.json" is not used: it is the record of "[^"]+", not of "[^"]+\.mkv"; the reference's analysis: run 1908-.+; analysis: /)
      expect(await p.locator('#setting option').allTextContents()).toEqual(['skip', 'whole', 'keep', 'none', 'each'].map((v) => WORDS[v as keyof typeof WORDS]))
    } finally {
      await p.close()
    }
  })

  it('the episode alone applies the chosen setting to shot 45 as it arrives and when reopened', { timeout: 180_000 }, async () => {
    const p = await open(undefined, '&setting=whole')
    const frame = readings.shots[45]!.frames[0]
    const shot = async () => (await planOf(p) as ReturnType<typeof want>).find((s) => s[0] === frame)
    const files = [realpathSync(`${GOLDEN}/ep.mkv`)]
    try {
      await give(p, files)
      await p.locator('#settingbox').waitFor()
      expect(await p.locator('#setting').inputValue()).toBe('whole')
      await seekPage(p, 214_000)
      const original = want({ ...START, value: 'whole' })[45]
      await expect.poll(shot, { interval: 500, timeout: 90_000 }).toEqual(original)
      const lines = [await text(p)]
      for (const value of ['skip', 'keep'] as const) {
        await p.selectOption('#setting', value)
        const v = { ...START, value }
        await expect.poll(shot, { timeout: 10_000 }).toEqual(want(v)[45])
        lines.push(await until(p, '#numbers', value === 'skip' ? /^setting: skip wrong frames/ : /^setting: converted wherever/, 10_000))
      }
      expect(lines[1]).toMatch(/frames skipped [1-9]\d*, shots over the skip limit/)
      expect(lines[2]).toMatch(/wrong frames shown [1-9]\d*/)
      await p.reload()
      await give(p, files)
      await p.locator('#settingbox').waitFor()
      expect(await p.locator('#setting').inputValue()).toBe('whole')
      await expect.poll(shot, { timeout: 20_000 }).toEqual(original)
      writeResult('page-analysed-settings.json', { lines, reopened: await text(p) })
    } finally {
      await p.close()
    }
  })

  it('the controls fit a narrow window and work by keyboard without storage', { timeout: 120_000 }, async () => {
    const p = await open(() => {
      Storage.prototype.getItem = Storage.prototype.setItem = () => { throw new Error('storage blocked') }
    }, '&setting=keep')
    try {
      await p.setViewportSize({ width: 320, height: 720 })
      const fits = async () => expect(await p.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true)
      await fits()
      await give(p, [realpathSync(`${GOLDEN}/ep.mkv`), READINGS])
      await p.locator('#settingbox').waitFor()
      expect(await p.locator('#setting').inputValue()).toBe('keep')
      await p.locator('#each summary').press('Space')
      expect(await p.locator('#fallback').isVisible()).toBe(true)
      expect(await p.locator('#act-edge').inputValue()).toBe('keep')
      expect(await p.locator('#fallback').isChecked()).toBe(false)
      await p.locator('#fallback').press('Space')
      expect(await p.locator('#fallback').isChecked()).toBe(true)
      expect(await p.locator('#setting').inputValue()).toBe('each')
      expect(await p.locator('#toggle').textContent()).toBe('Play')
      expect(await planOf(p)).toEqual(want({ ...START, ...presetOf('keep'), value: 'each', fallback: true }))
      for (const width of [320, 390, 768, 1024, 1280]) {
        await p.setViewportSize({ width, height: 800 })
        await fits()
        expect(await p.locator('#seek').evaluate((el) => el.clientWidth)).toBeGreaterThanOrEqual(100)
      }
      await p.selectOption('#setting', 'whole')
      await p.locator('#deep').fill('33')
      await p.locator('#deep').press('Tab')
      expect(await p.locator('#deep').inputValue()).toBe('8')
      expect(await p.locator('#setting').inputValue()).toBe('whole')
      await p.locator('#each summary').press('Space')
      await p.selectOption('#setting', 'each')
      expect(await p.locator('#fallback').isVisible()).toBe(true)
      await p.click('#canvas')
      await p.keyboard.press('Space')
      expect(await p.locator('#toggle').textContent()).toBe('Pause')
      await p.locator('#seek').press('Space')
      expect(await p.locator('#toggle').textContent()).toBe('Play')
      await p.locator('#volume').press('Space')
      expect(await p.locator('#toggle').textContent()).toBe('Pause')
      await p.locator('#deep').press('Space')
      expect(await p.locator('#toggle').textContent()).toBe('Pause')
    } finally {
      await p.close()
    }
  })

  // flags1 F3: the setting "Wrong frames" on the reference episode with its readings (tests/golden/record-ep-readings.json,
  // run 1908 under the default: shot 45 skips its outputs 44 and 59, 225.9 and 226.1 s into the film), switched while
  // the film plays: after each switch the shots as setting.ts decides them, the play's counts from the switch, late 0.
  // The player's own fallbacks (behind: its timing) are its own, never compared with the setting's numbers
  it('the setting switched while the film plays: skip, keep, whole, none and back; paused; the panel; kept across a reload; ?setting=', { timeout: 300_000 }, async () => {
    const files = [realpathSync(`${GOLDEN}/ep.mkv`), READINGS]
    const lines: Record<string, string> = {}
    const p = await open()
    // A player that falls behind at that very shot shows it at source timing and skips nothing. Play it again then.
    const skipped = async () => {
      let line = ''
      for (let tries = 0; tries < 3 && !/frames skipped 2\)/.test(line); tries++) {
        if (tries) await seekPage(p, 224_000)
        line = await until(p, '#numbers', /frames skipped 2\)/, 30_000)
      }
      return line
    }
    try {
      await p.evaluate(() => localStorage.removeItem('cadence-setting'))
      await p.reload()
      await p.waitForFunction(() => document.readyState === 'complete')
      await give(p, files)
      await until(p, '#numbers', /^ready$|outputs due/)
      expect(await p.locator('#settingbox').isVisible()).toBe(true)
      expect(await p.locator('#setting option').allTextContents()).toEqual(['skip', 'whole', 'keep', 'none', 'each'].map((v) => WORDS[v as keyof typeof WORDS]))
      expect(await p.locator('#setting').inputValue()).toBe('skip')
      expect(await p.locator('#each').isVisible()).toBe(true)
      expect(await planOf(p)).toEqual(want(START))
      await seekPage(p, 224_000)
      await p.waitForTimeout(1500)
      await p.click('#toggle')
      lines.skip = await skipped()
      expect(lines.skip.startsWith(`${heading(START)}; `)).toBe(true)
      expect(lines.skip).toMatch(/shots converted \d+ \(frames skipped 2\), shots the player kept original \d+/)
      await p.waitForTimeout(3000)
      const before = dueIn(await text(p))
      // keep: shot 45 converted whole, nothing skipped; the counts from the switch
      for (const value of ['keep', 'whole', 'none'] as const) {
        await p.selectOption('#setting', value)
        const v = { ...START, value, ...presetOf(value) }
        await until(p, '#numbers', new RegExp(`^${escape(heading(v))}; `), 10_000)
        await p.waitForTimeout(2000)
        lines[value] = await text(p)
        expect(await planOf(p), value).toEqual(want(v))
        expect(lines[value], value).toMatch(/\(frames skipped 0\), shots the player kept original \d+/)
        expect(lines[value], value).toMatch(/late 0 /)
        expect(dueIn(lines[value]), value).toBeLessThan(before)
        expect(JSON.parse((await p.evaluate(() => localStorage.getItem('cadence-setting')))!)).toMatchObject({ value })
      }
      expect(lines.none).toMatch(/shots converted 0 \(frames skipped 0\)/)
      // back to skip, then the viewer's seek to 224 s: the counts go on (a seek is not a switch), the two skipped again
      await p.selectOption('#setting', 'skip')
      await until(p, '#numbers', new RegExp(`^${escape(heading(START))}; `), 10_000)
      await p.waitForTimeout(1500)
      expect(await planOf(p)).toEqual(want(START))
      const due = dueIn(await text(p))
      await seekPage(p, 224_000)
      lines.back = await skipped()
      expect(dueIn(lines.back)).toBeGreaterThan(due)
      expect(lines.back).toMatch(/late 0 /)
      // paused: the switch made, the film stays paused where it was
      await p.click('#toggle')
      await p.waitForTimeout(800)
      const at = await p.locator('#time').textContent()
      await p.selectOption('#setting', 'keep')
      await p.waitForTimeout(2500)
      expect(await planOf(p)).toEqual(want({ ...START, value: 'keep', ...presetOf('keep') }))
      expect(await p.locator('#toggle').textContent()).toBe('Play')
      expect(await p.locator('#time').textContent()).toBe(at)
      // the panel: touching it makes the value its own, from the acts it showed (keep's)
      await p.click('#each summary')
      await p.selectOption('#act-edge', 'skip')
      const each: Values = { value: 'each', acts: { ...presetOf('keep')!.acts, edge: 'skip' }, deep: 8, fallback: false }
      await p.waitForTimeout(1500)
      expect(await p.locator('#setting').inputValue()).toBe('each')
      expect(await planOf(p)).toEqual(want(each))
      lines.each = await text(p)
      expect(lines.each.startsWith(`${heading(each)}; `)).toBe(true)
      // kept across a reload
      await p.reload()
      await p.waitForFunction(() => document.readyState === 'complete')
      expect(loaded(await p.evaluate(() => localStorage.getItem('cadence-setting')))).toEqual(each)
      await give(p, files)
      await until(p, '#numbers', /^ready$|outputs due/)
      expect(await p.locator('#setting').inputValue()).toBe('each')
      expect(await planOf(p)).toEqual(want(each))
    } finally {
      writeResult('page-setting.json', { lines })
      await p.close()
    }
    // ?setting= for this load only: the stored values stay
    const q = await open(undefined, '&setting=none')
    try {
      await give(q, files)
      await until(q, '#numbers', /^ready$|outputs due/)
      expect(await q.locator('#setting').inputValue()).toBe('none')
      expect(await planOf(q)).toEqual(want({ ...START, value: 'none' }))
      expect(JSON.parse((await q.evaluate(() => localStorage.getItem('cadence-setting')))!)).toMatchObject({ value: 'each' })
    } finally {
      await q.evaluate(() => localStorage.removeItem('cadence-setting'))
      await q.close()
    }
  })
})

const READINGS = join(import.meta.dirname, 'golden', 'record-ep-readings.json')
const readings = parse(readFileSync(READINGS, 'utf8'))
/** The shots as the player must play them under `v`: [first frame, wants, kind, held outputs (global)], gaps aside. */
const want = (v: Values, film = readings) => timelineOf({ ...film, shots: playOf(film, v).shots }).shots.filter((s) => !s.gap).map((s) => [s.a, s.wants, s.kind, [...(s.held ?? [])]])
const heading = (v: Values) => { const x = playOf(readings, v); return settingLine(readings, x.values, x.numbers) }
const escape = (s: string) => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
const text = async (p: Page) => (await p.locator('#numbers').textContent()) ?? ''
const dueIn = (line: string) => Number(/outputs due (\d+)/.exec(line)?.[1] ?? Number.NaN)
const planOf = async (p: Page) => p.evaluate(() => (window as unknown as { cadencePage: { plan: () => Promise<unknown> } }).cadencePage.plan())

describe.skipIf(!have)('the measured library', () => {
  for (const tag of ['lh', 'ys', 'rz', 'yn', 'wi', 'tg']) {
    const path = join(GOLDEN, `${tag}.mkv`)
    it.skipIf(!existsSync(path))(`${tag} alone opens with the measured plan and responds to a setting change`, { timeout: 120_000 }, async () => {
      const film = parse(readFileSync(join(import.meta.dirname, 'golden', `record-${tag}-readings.json`), 'utf8'))
      const p = await open(undefined, '&setting=skip')
      try {
        await give(p, [realpathSync(path)])
        await p.locator('#settingbox').waitFor({ timeout: 30_000 })
        expect(await running(p)).toBe(1)
        expect(await p.locator('#setting').inputValue()).toBe('skip')
        expect(await planOf(p)).toEqual(want(START, film))
        const line = await until(p, '#numbers', /record: run /)
        expect(line).toContain(`record: run ${film.made.run},`)
        await p.selectOption('#setting', 'whole')
        expect(await until(p, '#numbers', /^setting: whole/)).toMatch(/^setting: whole/)
        expect(await planOf(p)).toEqual(want({ ...START, value: 'whole' }, film))
        writeResult(`page-library-${tag}.json`, { line, whole: await text(p) })
      } finally {
        await p.evaluate(() => localStorage.removeItem('cadence-setting'))
        await p.close()
      }
    })
  }
})

const seekPage = async (p: Page, ms: number) => p.evaluate((to) => {
  const bar = document.getElementById('seek') as HTMLInputElement
  bar.value = String(to)
  bar.dispatchEvent(new Event('change'))
}, ms)

// flags1 F3: the pictures after a switch, through the player's capture at a tenth of real time (as tests/held.gpu.test.ts
// proves a held output's picture): from 222 s under one value, switched in shot 44 at 223.6 s, before any picture of
// shot 45 (frames 5399 to 5517, outputs 13497 to 13793) is made. Under skip its outputs 44 and 59 are skipped: each must
// be, to the bit, the picture of its frame when the shot is not converted (whole); every other output the pan keep makes.
describe.skipIf(!have).for(['default', 'low-power'] as const)('the pictures after a switch of the setting, on %s', (power) => {
  let page: Page
  let close: () => Promise<void>
  beforeAll(async () => { ({ page, close } = await openHarness()) })
  afterAll(async () => close?.())

  it('a skipped output is its frame\'s unconverted picture, every other output keep\'s pan; the shots as setting.ts decides', { timeout: 1_500_000 }, async () => {
    const recordText = readFileSync(READINGS, 'utf8')
    const first = 13497, count = 297, A45 = 5399
    const window = { from: 222_000, seconds: 9, rate: 0.1, canvas: false, power, recordText }
    const capture = { from: 225_100, to: 230_200 }
    const value = (v: 'skip' | 'keep' | 'whole'): Values => ({ ...START, value: v, ...presetOf(v) })
    type Run = { final: { errors: string[], totals: { late: number, dropped: number, held: number }, convertedAt: number[], switched: number }, settled: { longestSubmit: number, longestGpu: number, worst: (number | string)[][] }, switched: { at: number, media: number }[], shots: unknown }
    const runs = { keep: ['skip', 'keep'], skip: ['keep', 'skip'], whole: ['skip', 'whole'] } as const
    const out: Record<string, Run> = {}
    for (const [label, [from, to]] of Object.entries(runs)) {
      const l = `switch-${power}-${label}`
      rmSync(join(rig().out, 'results', 'hash', l), { recursive: true, force: true })
      out[label] = (await call(page, 'playRun', [{ ...window, capture: { ...capture, label: `hash/${l}` }, values: value(from), switches: [{ at: 223_600, values: value(to) }] }], 1_400_000)) as unknown as Run
    }
    writeResult(`page-switch-${power}.json`, Object.fromEntries(Object.entries(out).map(([k, r]) => [k, { final: { totals: r.final.totals, convertedAt: r.final.convertedAt, switched: r.final.switched, errors: r.final.errors }, settled: r.settled.longestSubmit, longestGpu: r.settled.longestGpu, worst: r.settled.worst, switched: r.switched }])))
    for (const [label, r] of Object.entries(out)) {
      expect(r.final.errors, label).toEqual([])
      expect(r.switched, label).toHaveLength(1)
      expect(r.switched[0]!.media, label).toBeLessThan(224_000)
      expect(r.final.switched, label).toBeGreaterThan(1)
      expect(r.shots, label).toEqual(want(value(label as 'skip' | 'keep' | 'whole')))
      expect([r.final.totals.late, r.final.totals.dropped], label).toEqual([0, 0])
      // the card's own time: beside other jobs the page heard of 7 ms of work after 126
      if (power === 'low-power') expect(r.settled.longestGpu, label).toBeLessThan(100)
      expect(r.settled.longestGpu, label).toBeGreaterThan(0)
    }
    expect(out.keep!.final.convertedAt).toContain(A45)
    expect(out.skip!.final.convertedAt).toContain(A45)
    expect(out.whole!.final.convertedAt).not.toContain(A45)
    const hashes = (label: string) => readdirSync(join(rig().out, 'results', 'hash', `switch-${power}-${label}`)).sort().map((f) => {
      const [k0, k1, kind] = f.replace('.sha', '').split('-')
      return { k0: Number(k0), k1: Number(k1), kind: kind!, sha: readFileSync(join(rig().out, 'results', 'hash', `switch-${power}-${label}`, f), 'utf8') }
    })
    const inShot = (x: { k0: number }) => x.k0 >= first && x.k0 < first + count
    const keep = hashes('keep').filter(inShot), skip = hashes('skip').filter(inShot), whole = hashes('whole')
    const indexes = Array.from({ length: count }, (_, k) => first + k)
    expect(keep.map((x) => x.k0)).toEqual(indexes)
    expect(skip.map((x) => x.k0)).toEqual(indexes)
    expect(keep.every((x) => x.kind === 'pan')).toBe(true)
    expect(skip.filter((x) => x.kind === 'source').map((x) => x.k0 - first)).toEqual([44, 59])
    for (const x of skip) {
      const there = x.kind === 'source' ? whole.find((y) => y.k0 <= x.k0 && x.k0 < y.k1)! : keep.find((y) => y.k0 === x.k0)!
      expect([x.k0, there.kind === 'source' ? 'source' : 'pan', x.sha]).toEqual([x.k0, x.kind === 'source' ? 'source' : 'pan', there.sha])
    }
    expect([out.skip!.final.totals.held, out.keep!.final.totals.held, out.whole!.final.totals.held]).toEqual([2, 0, 0])
  })
})
