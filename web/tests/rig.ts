/// <reference types="node" />
import type { BrowserContext, Page } from 'playwright'
import type { Power } from '../src/device.ts'

import { spawn } from 'node:child_process'
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { createServer } from 'node:net'
import { tmpdir } from 'node:os'
import { basename, dirname, join } from 'node:path'
import { chromium, firefox, webkit } from 'playwright'
import { describe, expect } from 'vite-plus/test'

// What a gpu test needs: in the `gpu` project, from rig/run.sh, the Chrome it started (over CDP) and the dev server's
// address; in the `gpu-local` project (CADENCE_GPU_LOCAL=1, a machine without the rig), a dev server and Playwright's
// own Chromium, WebKit or Firefox, headless and muted, started here for each harness opened. Both: where results go (CADENCE_OUT).
// Every call into the page carries a deadline, so a page that never answers fails the test instead of hanging it.

const need = (name: string) => {
  const value = process.env[name]
  if (!value) throw new Error(`${name} is unset: run the gpu tests through rig/run.sh (npm run test:gpu), or with CADENCE_GPU_LOCAL=1 and CADENCE_OUT (npm run test:gpu-local)`)
  return value
}

export const rig = () => ({ cdp: need('CADENCE_RIG_CDP'), url: need('CADENCE_RIG_URL'), pid: need('CADENCE_RIG_PID'), out: need('CADENCE_OUT') })
/** Whether the harness is this process's own (the `gpu-local` project) rather than the rig's. */
export const local = () => process.env.CADENCE_GPU_LOCAL === '1' && !process.env.CADENCE_RIG_CDP

/** The graphics cards a check runs on: the rig's two, or the only one of a machine without the rig. */
export const POWERS: readonly Power[] = local() ? ['default'] : ['default', 'low-power']
/** A suite on both cards at once: each goes through the checks in turn, at its own pace. What it holds to the page's clock
 * belongs in a plain suite: the other card's work in the page counts into that. */
export const onBoth = (name: string, checks: (power: Power) => void) =>
  // The outer suite keeps two such suites that follow each other apart, the inner one a card's checks. Vitest 4.1 forgets
  // the flag of `describe.concurrent.for`, not the option.
  describe(name, () => {
    describe.for(POWERS)('on %s', { concurrent: true }, (power) => { describe.sequential('in turn', () => checks(power)) })
  })

// Chrome rewrites its own title, so /proc holds its arguments joined by spaces, not NULs
export const chromeCommandLine = () => readFileSync(`/proc/${rig().pid}/cmdline`, 'utf8').split(/[\0 ]/).filter(Boolean)

const deadline = <T>(label: string, ms: number, promise: Promise<T>) =>
  Promise.race([promise, new Promise<never>((_, reject) => setTimeout(() => reject(new Error(`${label}: no answer in ${ms} ms`)), ms))])

/** The dev server of `gpu-local`: `vp dev` on a free port of 127.0.0.1, in a process group of its own. */
const devServer = async () => {
  const port = await new Promise<number>((resolve, reject) => {
    const s = createServer()
    s.once('error', reject)
    s.listen(0, '127.0.0.1', () => {
      const p = (s.address() as { port: number }).port
      s.close(() => resolve(p))
    })
  })
  const web = join(import.meta.dirname, '..')
  const server = spawn(join(web, 'node_modules', '.bin', 'vp'), ['dev', '--host', '127.0.0.1', '--port', String(port), '--strictPort'], { cwd: web, detached: true, stdio: 'ignore' })
  const stop = async () => {
    if (server.exitCode !== null) return
    const exited = new Promise((resolve) => server.once('exit', resolve))
    process.kill(-server.pid!, 'SIGTERM')
    await deadline('dev server stop', 10_000, exited).catch(() => process.kill(-server.pid!, 'SIGKILL'))
  }
  const url = `http://127.0.0.1:${port}`
  for (let i = 0; ; i++) {
    if (await fetch(`${url}/harness/`).then((r) => r.ok, () => false)) return { url, stop }
    if (i === 300 || server.exitCode !== null) {
      await stop()
      throw new Error(`the dev server did not start on ${url}`)
    }
    await new Promise((resolve) => setTimeout(resolve, 100))
  }
}

/** Playwright's Firefox gives its pages a card only by what its profile says from the start. */
const openFirefox = async () => {
  const profile = mkdtempSync(join(tmpdir(), 'cadence-firefox-'))
  const prefs = { 'dom.webgpu.enabled': true, 'dom.webgpu.allow-in-parent': true, 'gfx.webgpu.ignore-blocklist': true, 'media.volume_scale': '0.0' }
  writeFileSync(join(profile, 'user.js'), Object.entries(prefs).map((x) => `user_pref(${x.map((v) => JSON.stringify(v)).join()});\n`).join(''))
  const context = await firefox.launchPersistentContext(profile, { headless: true })
  return { context, close: async () => { await context.close(); rmSync(profile, { recursive: true, force: true, maxRetries: 9 }) } }
}

export const openHarness = async (): Promise<{ page: Page, close: () => Promise<void> }> => {
  const engine = process.env.CADENCE_ENGINE ?? 'chromium'
  if (engine !== 'chromium' && !(local() && ['webkit', 'firefox'].includes(engine))) throw new Error('Choose chromium, or webkit or firefox with gpu-local.')
  const own = local() ? await devServer() : undefined
  const url = own?.url ?? rig().url
  let opened: { close: () => Promise<void> } | undefined
  try {
    let context: BrowserContext
    if (engine === 'firefox') ({ context } = opened = await openFirefox())
    else {
      const browser = !own ? await deadline('connectOverCDP', 20_000, chromium.connectOverCDP(rig().cdp, { timeout: 20_000 }))
        : engine === 'webkit' ? await webkit.launch({ headless: true })
        : await chromium.launch({ channel: 'chromium', headless: true, args: ['--mute-audio'] })
      opened = browser
      context = browser.contexts()[0] ?? await browser.newContext()
    }
    const page = await context.newPage()
    if (engine === 'webkit') await page.addInitScript(() => {
      document.addEventListener('play', (e) => {
        if (e.target instanceof HTMLMediaElement) { e.target.muted = true; e.target.volume = 0 }
      }, true)
    })
    const errors: string[] = []
    page.on('pageerror', (error) => errors.push(String(error)))
    await page.goto(`${url}/harness/`, { timeout: 30_000 })
    await page.waitForFunction(() => 'cadence' in window, undefined, { timeout: 30_000 })
    if (errors.length) throw new Error(`harness: ${errors.join('; ')}`)
    // CADENCE_TAP=1: the stage tap's per-submit log of every harness entry, written to results/submits/ on close
    const tapped = process.env.CADENCE_TAP === '1'
    if (tapped) await page.evaluate(() => window.cadence.tapSubmits(true))
    // the dev server is detached in a group of its own: a throw before its stop would leave it running after vitest
    const close = async () => {
      try {
        if (tapped) writeResult(`submits/${basename(expect.getState().testPath ?? 'harness')}-${Date.now()}.json`, await page.evaluate(() => window.cadence.takeSubmits()))
      } finally {
        try {
          await page.close()
        } finally {
          try {
            await opened?.close()
          } finally {
            await own?.stop()
          }
        }
      }
    }
    return { page, close }
  } catch (error) {
    await opened?.close().catch(() => {})
    await own?.stop()
    throw error
  }
}

type Entries = Window['cadence']

/** Calls a harness entry in the page with a deadline and returns its JSON answer. */
export const call = <K extends keyof Entries>(page: Page, name: K, args: Parameters<Entries[K]>, ms = 60_000) =>
  deadline(`${String(name)}`, ms, page.evaluate(([n, a]) => (window.cadence[n as K] as (...x: unknown[]) => unknown)(...(a as unknown[])), [name, args] as const)) as Promise<Awaited<ReturnType<Entries[K]>>>

export const writeResult = (name: string, value: unknown) => {
  const file = join(need('CADENCE_OUT'), 'results', name)
  mkdirSync(dirname(file), { recursive: true })
  writeFileSync(file, JSON.stringify(value, null, 1))
}
