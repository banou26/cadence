/// <reference types="node" />
import type { Browser, Page } from 'playwright'

import { strict as assert } from 'node:assert'
import { spawn } from 'node:child_process'
import { once } from 'node:events'
import { existsSync } from 'node:fs'
import { homedir } from 'node:os'
import { resolve } from 'node:path'
import { chromium, webkit } from 'playwright'
import { selectVideo } from '../../tools/select-video.ts'
import { checkScenes, installedChecks } from './scenes.ts'
import { checkSizes } from './sizes.ts'

const { root, clip, engine, player, sizes, scenes } = installedChecks(process.argv.slice(2))
const cdp = process.env.CADENCE_RIG_CDP
if (cdp && engine !== 'chromium') throw new Error('The desktop rig provides Chromium only.')
if (process.platform === 'linux' && !cdp) throw new Error('On Linux run the check through rig/run.sh.')

// A module loaded from the built example, never an import of the source tree.
const server = spawn(process.execPath, [resolve(root, 'start.mjs'), '0'], { stdio: ['ignore', 'pipe', 'inherit'] })
const stopped = once(server, 'exit')
let browser: Browser | undefined

const check = async (page: Page, origin: string, fallback: boolean) => {
  const errors: string[] = []
  const files = new Set<string>()
  page.on('pageerror', (e) => errors.push(e.message))
  page.on('request', (request) => {
    const url = new URL(request.url())
    if (url.protocol === 'blob:' || url.protocol === 'data:') return
    if (url.origin !== origin || /\.(json|mp4|mkv)$/i.test(url.pathname)) errors.push('Unexpected request to ' + url.pathname)
    files.add(url.pathname)
  })
  // A subtitle worker can share Vite's worker- prefix.
  await page.addInitScript(() => {
    const paths: string[] = []
    Object.assign(window, { cadenceWorkers: paths })
    window.Worker = new Proxy(Worker, {
      construct(target, args: ConstructorParameters<typeof Worker>) {
        if (args[1]?.name === 'Cadence') paths.push(new URL(args[0], location.href).pathname)
        return new target(...args)
      },
    })
  })
  const workerPaths = () => page.evaluate(() => (window as Window & { cadenceWorkers?: string[] }).cadenceWorkers)
  if (fallback) await page.addInitScript(() => { Object.defineProperty(navigator, 'gpu', { value: null }) })
  await page.goto(origin)
  await selectVideo(page, clip)
  const video = page.locator('video').first()
  const layer = page.locator('canvas[data-video-layer]')
  const visible = page.locator('.summary .showing', { hasText: 'Cadence on screen' })
  const original = page.locator('.summary', { hasText: 'Original on screen' })
  await page.waitForFunction(() => (document.querySelector('video')?.readyState ?? 0) >= 2)
  const play = () => video.evaluate(async (v: HTMLVideoElement) => { v.muted = true; await v.play() })
  const source = await video.evaluate((v: HTMLVideoElement) => v.currentSrc)
  const details = page.locator('details.details')
  await details.locator('summary').click()
  assert.match(await details.innerText(), /Source frames dropped/)
  await play()
  if (fallback) {
    await page.waitForFunction(() => (document.querySelector('video')?.currentTime ?? 0) > 2)
    assert.match(await page.locator('.summary').innerText(), /WebGPU/)
    assert.match(await details.locator('p').innerText(), /original player/)
    assert.equal(await layer.isHidden(), true)
    assert(await original.isVisible())
    assert.deepEqual(await workerPaths(), [])
    assert(![...files].some((f) => /cadence-video|\/(?:(?:fast|reference)-)?worker-/.test(f)))
  } else {
    await page.waitForFunction(() => (document.querySelector('video')?.currentTime ?? 0) > 0.5)
    const advanced = page.locator('details.advanced')
    await advanced.locator('summary').click()
    const buffer = advanced.getByRole('slider', { name: 'Playback buffer' })
    assert.equal(await buffer.inputValue(), '300')
    await buffer.press('Home')
    assert.equal(await buffer.inputValue(), '100')
    await buffer.press('End')
    assert.equal(await buffer.inputValue(), '1000')
    assert.match(await advanced.innerText(), /60 frames ahead.*475 MiB/)
    const buffered = await video.evaluate((v: HTMLVideoElement) => v.buffered.end(v.buffered.length - 1))
    assert(buffered < 41, 'Expected a seek outside the initial buffer.')
    for (const [at, first] of [[41, 54.555], [1, 17.017]] as const) {
      await video.evaluate((v: HTMLVideoElement, t) => { v.pause(); v.currentTime = t }, at)
      await page.waitForFunction(() => {
        const v = document.querySelector('video')
        return v && !v.seeking && v.readyState >= 2
      })
      assert(await layer.isHidden())
      await play()
      await layer.waitFor({ state: 'visible', timeout: 25_000 })
      const t = await video.evaluate((v: HTMLVideoElement) => v.currentTime)
      assert(t >= first - 0.06 && t < first + 2, 'Unexpected presentation time ' + t)
      const colours = await layer.evaluate((c: HTMLCanvasElement) => {
        const row = document.createElement('canvas')
        row.width = c.width
        row.height = 1
        const ctx = row.getContext('2d')!
        ctx.drawImage(c, 0, -550)
        return new Set(ctx.getImageData(0, 0, c.width, 1).data).size
      })
      assert(colours > 20, 'Empty overlay')
      await visible.waitFor({ timeout: 1500 })
      if (at === 41) {
        await buffer.fill('500')
        assert.equal(await layer.isVisible(), true)
        assert.match(await advanced.innerText(), /30 frames ahead.*237 MiB/)
      }
      assert.equal(await buffer.inputValue(), '500')
      await page.getByRole('button', { name: 'Original', exact: true }).click()
      assert(await layer.isHidden())
      await original.waitFor({ timeout: 1500 })
      await page.getByRole('button', { name: at === 41 ? 'Strict' : 'Auto', exact: true }).click()
      await layer.waitFor({ state: 'visible', timeout: 2000 })
      assert(await video.evaluate((v: HTMLVideoElement, src) => !v.paused && v.currentSrc === src, source))
      console.log('Seek', at, 'first checked picture at', t, 'distinct byte values in one row', colours)
    }
    await page.waitForFunction(() => (document.querySelector('video')?.currentTime ?? 0) > 17.4)
    await video.evaluate((v: HTMLVideoElement) => v.pause())
    const decision = page.locator('.shot-reason')
    await decision.filter({ hasText: 'Selected shot · Paused' }).waitFor({ timeout: 2500 })
    assert(await original.isVisible())
    assert.match(await details.locator('p').innerText(), /Current checks · moved · Independent motion [\d.]+%/)
    assert.match(await page.locator('.summary').innerText(), /WebGPU analysis · (WebAssembly|WebCodecs) decoder/)
    await page.getByRole('button', { name: 'Original', exact: true }).click()
    await decision.filter({ hasText: 'Original mode' }).waitFor({ timeout: 2500 })
    await page.getByRole('button', { name: 'Custom', exact: true }).click()
    const checks = page.getByRole('region', { name: 'Frame checks' })
    assert.equal(await buffer.inputValue(), '500')
    await advanced.getByRole('button', { name: 'Reset' }).click()
    assert.equal(await buffer.inputValue(), '300')
    const paths = await workerPaths()
    assert(paths && paths.length === 1 && files.has(paths[0]!), 'Expected exactly one Cadence worker')
    assert.match(paths[0]!, /\/(?:reference-)?worker-.*\.js$/)
    const reference = paths[0]!.includes('/reference-worker-')
    if (process.env.CADENCE_EXPECT_WORKER) assert.equal(reference ? 'reference' : 'fast', process.env.CADENCE_EXPECT_WORKER)
    assert.equal(await checks.getByRole('combobox').count(), reference ? 8 : 4)
    const percent = (label: string) => checks.getByRole('spinbutton', { name: label + ' (%)', exact: true })
    const limits = ['Frame error', 'Shot error', 'Independent motion', 'Skipped frames']
    if (reference) limits.push('Reversed motion')
    assert.equal(await checks.getByRole('spinbutton').count(), limits.length)
    for (const label of limits) {
      await percent(label).fill('3')
      assert.equal(await percent(label).inputValue(), '3')
    }
    const fine = percent(reference ? 'Reversed motion' : 'Independent motion')
    await fine.fill('3.25')
    assert.equal(await fine.inputValue(), '3.25')
    await fine.fill('')
    assert.equal(await fine.inputValue(), '')
    const reversals = checks.getByRole('checkbox', { name: /Check reversals/ })
    const wholeShot = checks.getByRole('checkbox', { name: /Keep the original shot/ })
    assert.equal(await reversals.count(), Number(reference))
    if (reference) await reversals.uncheck()
    await wholeShot.uncheck()
    assert(await percent('Skipped frames').isDisabled())
    await checks.getByRole('status').waitFor()
    const all = checks.getByRole('combobox', { name: 'All checks' })
    await all.selectOption('keep')
    await checks.getByRole('status').waitFor()
    if (reference) {
      assert(await reversals.isDisabled())
      assert(await percent('Reversed motion').isDisabled())
    }
    assert(await percent('Frame error').isDisabled())
    assert(await percent('Shot error').isEnabled())
    const check = checks.getByRole('combobox', { name: reference ? 'Gaps at the frame edge' : 'Reversed motion' })
    await check.selectOption('shot')
    assert.equal(await all.inputValue(), '')
    const depth = checks.getByRole('combobox', { name: 'Edge depth' })
    assert.equal(await depth.count(), Number(reference))
    if (reference) {
      assert.equal(await depth.inputValue(), '16')
      await depth.selectOption('11')
      assert.equal(await depth.inputValue(), '11')
    }
    await checks.getByRole('button', { name: 'Reset to Auto defaults' }).click()
    assert.equal(await all.inputValue(), 'skip')
    if (reference) assert.equal(await depth.inputValue(), '16')
    assert(await wholeShot.isChecked())
    if (reference) assert(await reversals.isChecked())
    for (const label of limits) assert.equal(await percent(label).inputValue(), '')
    assert(await checks.getByRole('status').isHidden())
    await page.getByRole('button', { name: /Replay shot · 0:17/ }).click({ timeout: 5000 })
    await page.waitForFunction(() => {
      const v = document.querySelector('video')
      return v?.paused && !v.seeking && v.currentTime < 17 && v.readyState >= 2
    })
    assert(await layer.isHidden())
    await play()
    await layer.waitFor({ state: 'visible', timeout: 5000 })
    await visible.waitFor({ timeout: 1500 })
    assert(await video.evaluate((v: HTMLVideoElement, src) => v.currentSrc === src && v.currentTime < 19.6, source))
    console.log('Replayed a checked pan with custom settings on the same video.')
    const kept = await video.evaluate((v: HTMLVideoElement) =>
      Array.from({ length: v.buffered.length }, (_, i) => [v.buffered.start(i), v.buffered.end(i)] as const)
        .some(([a, b]) => a <= 41 && b >= 56.557))
    assert(kept, 'The earlier seek should have retained the final buffered range.')
    await video.evaluate((v: HTMLVideoElement) => { v.pause(); v.currentTime = 41 })
    await page.waitForFunction(() => {
      const v = document.querySelector('video')
      return v && !v.seeking && v.readyState >= 2
    })
    assert(await layer.isHidden())
    await play()
    await layer.waitFor({ state: 'visible', timeout: 20_000 })
    assert(await video.evaluate((v: HTMLVideoElement, src) =>
      v.currentSrc === src && v.currentTime >= 54.50 && v.currentTime < 56.557, source))
    await visible.waitFor({ timeout: 1500 })
    console.log('Checked the pan again on a buffered return to 41 seconds.')
  }
  const quality = await video.evaluate((v: HTMLVideoElement) => {
    const q = v.getVideoPlaybackQuality()
    return { dropped: q.droppedVideoFrames, total: q.totalVideoFrames }
  })
  assert.deepEqual(errors, [])
  console.log(fallback ? 'Original' : 'Live', quality, [...files])
}

try {
  const bytes = await Promise.race([once(server.stdout, 'data'), stopped, new Promise<never>((_, reject) => {
    setTimeout(() => reject(new Error('Example server timed out.')), 10_000).unref()
  })])
  const address = String(bytes[0]).match(/http:\/\/127\.0\.0\.1:\d+/)?.[0]
  if (!address) throw new Error('The example did not start.')
  browser = cdp ? await chromium.connectOverCDP(cdp)
    : engine === 'webkit' ? await webkit.launch({ headless: true })
    : await chromium.launch({ channel: 'chromium', headless: true, args: ['--mute-audio'] })
  const context = browser.contexts()[0] ?? await browser.newContext()
  if (player) {
    for (const fallback of [false, true]) {
      const page = await context.newPage()
      try { await check(page, address, fallback) } finally { await page.close() }
    }
  }
  if (sizes) await checkSizes(context, address, resolve(clip), sizes)
  if (scenes) {
    const local = resolve(homedir(), '.local/share/cadence/regressions')
    const directory = player ? process.env.CADENCE_CLIPS ?? (existsSync(local) ? local : undefined) : clip
    if (directory) await checkScenes(context, address, directory, scenes)
  }
} finally {
  server.kill()
  await stopped
  await browser?.close()
}
