/// <reference types="node" />
import type { Browser, Page } from 'playwright'

import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { chromium } from 'playwright'

// What a gpu test needs from rig/run.sh: the Chrome it started (over CDP), the dev server's address, where results go.
// Every call into the page carries a deadline, so a page that never answers fails the test instead of hanging it.

const need = (name: string) => {
  const value = process.env[name]
  if (!value) throw new Error(`${name} is unset: run the gpu tests through rig/run.sh (npm run test:gpu)`)
  return value
}

export const rig = () => ({ cdp: need('CADENCE_RIG_CDP'), url: need('CADENCE_RIG_URL'), pid: need('CADENCE_RIG_PID'), out: need('CADENCE_OUT') })

// Chrome rewrites its own title, so /proc holds its arguments joined by spaces, not NULs
export const chromeCommandLine = () => readFileSync(`/proc/${rig().pid}/cmdline`, 'utf8').split(/[\0 ]/).filter(Boolean)

const deadline = <T>(label: string, ms: number, promise: Promise<T>) =>
  Promise.race([promise, new Promise<never>((_, reject) => setTimeout(() => reject(new Error(`${label}: no answer in ${ms} ms`)), ms))])

export const openHarness = async (): Promise<{ browser: Browser, page: Page, close: () => Promise<void> }> => {
  const { cdp, url } = rig()
  const browser = await deadline('connectOverCDP', 20_000, chromium.connectOverCDP(cdp, { timeout: 20_000 }))
  const context = browser.contexts()[0] ?? await browser.newContext()
  const page = await context.newPage()
  const errors: string[] = []
  page.on('pageerror', (error) => errors.push(String(error)))
  await page.goto(`${url}/harness/`, { timeout: 30_000 })
  await page.waitForFunction(() => 'cadence' in window, undefined, { timeout: 30_000 })
  if (errors.length) throw new Error(`harness: ${errors.join('; ')}`)
  return { browser, page, close: async () => { await page.close(); await browser.close() } }
}

type Entries = Window['cadence']

/** Calls a harness entry in the page with a deadline and returns its JSON answer. */
export const call = <K extends keyof Entries>(page: Page, name: K, args: Parameters<Entries[K]>, ms = 60_000) =>
  deadline(`${String(name)}`, ms, page.evaluate(([n, a]) => (window.cadence[n as K] as (...x: unknown[]) => unknown)(...(a as unknown[])), [name, args] as const)) as Promise<Awaited<ReturnType<Entries[K]>>>

export const writeResult = (name: string, value: unknown) => {
  const dir = join(rig().out, 'results')
  mkdirSync(dir, { recursive: true })
  writeFileSync(join(dir, name), JSON.stringify(value, null, 1))
}
