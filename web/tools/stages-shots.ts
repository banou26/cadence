// pin1: decide listed shots with the video PAUSED in a built example player, one page a shot, and keep for each a
// record: the adapter, the browser's version, the build's identity, the decision, share and plan as the library's
// ordinary messages give them (so a build without the stage tap is recorded too), and with the tap on every stage of
// the shot (src/stages.ts) and every submit of its link card and evidence. Resumable: a shot with a record is skipped;
// a shot that fails or times out leaves `<id>.json.failed` with what was seen, and is tried again on the next run.
//
// usage (from web/, for playwright): node tools/stages-shots.ts <build dir> <jobs.json> <out dir> <label> [ids...]
//   <build dir>: the example's `start.mjs` and its built `dist/` (examples/media-player after `npm run build`).
//   Records go to <out dir>/<label>/<id>.json (tools/stages-compare.ts reads two such folders).
// env: TAP=1 (default) asks the worker for the tap; TAP=0 asks nothing (the build as a viewer runs it) unless
//   POWER asks an adapter. POWER=default|low-power: the adapter the worker opens (a build without the tap opens the
//   default one whatever is asked). BEFORE=1.5: seconds of seek before the shot (a job's `before` wins). WAIT=240:
//   seconds to wait for the shot's decision. VIDEOS=<dir>: read each job's file by its base name there. EPISODE=<name>:
//   only that episode's jobs. HOLD=<file:file>: stop between shots while one exists (exit 75).
// Inside the PC rig (rig/run.sh sets CADENCE_RIG_CDP) it drives the rig's Chrome; elsewhere it launches Playwright's
// own Chromium or CADENCE_ENGINE=webkit, headless and muted. Exit 3 when a shot of this run failed.
import type { Browser, BrowserContext } from 'playwright'

import { spawn } from 'node:child_process'
import { createHash } from 'node:crypto'
import { once } from 'node:events'
import { existsSync, mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from 'node:fs'
import { basename, join, relative, resolve } from 'node:path'
import { chromium, webkit } from 'playwright'
import { measurementError, spanOf } from './stages-span.ts'

type Job = { id: string, episode: string, video: string, start: number, end: number, count: number, before?: number }
type Seen = {
  stages: { run: number, seq: number, stage: string, hash: string, text: string }[]
  submits: { run: number, after: number, [k: string]: unknown }[]
  plans: { run: number, decisions: { start: number, end: number, converted: boolean, reason: string, independentPercent?: number }[], plans: unknown[] } | null
  shots: { run: number, start: number, end: number, [k: string]: unknown }[]
  originals: { run: number, reason: string }[]
  ready: { run: number, decoder: string } | null
  runs: number
  worker: string | null
}
declare global { interface Window { __stages: Seen } }

const sha = (data: Uint8Array | string) => createHash('sha256').update(data).digest('hex')
const files = (dir: string): string[] => readdirSync(dir).flatMap((n) => {
  const p = join(dir, n)
  return statSync(p).isDirectory() ? files(p) : [p]
})
/** The build's identity: the SHA-256 over its dist/ (each file's path and bytes, in path order). */
const treeOf = (dist: string) => {
  const h = createHash('sha256')
  for (const f of files(dist).sort()) h.update(relative(dist, f) + '\0').update(readFileSync(f))
  return h.digest('hex')
}

const [app, jobsFile, outDir, label, ...ids] = process.argv.slice(2)
if (!label) {
  console.error('usage: node tools/stages-shots.ts <build dir> <jobs.json> <out dir> <label> [ids...]')
  process.exit(2)
}
const TAP = process.env.TAP !== '0'
const POWER = process.env.POWER === 'low-power' ? 'low-power' : 'default'
const BEFORE = Number(process.env.BEFORE ?? 1.5), WAIT = Number(process.env.WAIT ?? 240)
const holds = (process.env.HOLD ?? '').split(':').filter(Boolean)
const dist = join(resolve(app!), 'dist')
const tree = treeOf(dist)
const jobs = (JSON.parse(readFileSync(jobsFile!, 'utf8')) as Job[])
  .filter((j) => (!ids.length || ids.includes(j.id)) && (!process.env.EPISODE || j.episode === process.env.EPISODE))
const dir = resolve(outDir!, label)
mkdirSync(dir, { recursive: true })
const cdp = process.env.CADENCE_RIG_CDP
const engine = process.env.CADENCE_ENGINE ?? 'chromium'
if (engine !== 'chromium' && !(engine === 'webkit' && !cdp)) throw new Error('Choose chromium, or webkit outside the desktop rig.')
if (!jobs.length || ids.some((id) => !jobs.some((j) => j.id === id))) throw new Error('No matching job for the requested shot or episode')
const videoOf = (job: Job) => (process.env.VIDEOS ? join(process.env.VIDEOS, basename(job.video)) : job.video)
const workerOf = (url: string | null) => {
  if (!url) return null
  const file = join(dist, new URL(url).pathname)
  if (!existsSync(file)) return { url, sha256: null, tap: null }
  const bytes = readFileSync(file)
  return { name: relative(dist, file), sha256: sha(bytes), tap: bytes.includes('diagnostic-stages') }
}

const server = spawn(process.execPath, [join(resolve(app!), 'start.mjs'), '0'], { stdio: ['ignore', 'pipe', 'inherit'] })
const stopped = once(server, 'exit')
let browser: Browser | undefined, code = 0, failures = 0
try {
  const [line] = await once(server.stdout!, 'data') as [Buffer]
  const origin = /http:\/\/127\.0\.0\.1:\d+/.exec(line.toString())![0]
  browser = cdp ? await chromium.connectOverCDP(cdp)
    : engine === 'webkit' ? await webkit.launch({ headless: true })
    : await chromium.launch({ channel: 'chromium', headless: true, args: ['--mute-audio'] })
  const context: BrowserContext = cdp ? (browser.contexts()[0] ?? await browser.newContext()) : await browser.newContext({ viewport: { width: 1600, height: 900 } })
  for (const job of jobs) {
    const file = join(dir, job.id + '.json')
    if (existsSync(file)) {
      const saved = JSON.parse(readFileSync(file, 'utf8'))
      if (saved.build?.tree !== tree || saved.tap !== TAP || saved.power !== POWER || (saved.engine ?? 'chromium') !== engine) {
        throw new Error(`Use a new label for a different build, engine, stage setting or adapter (${job.id})`)
      }
      if (!measurementError(saved, TAP)) continue
    }
    if (holds.some((h) => existsSync(h))) { console.log('paused before', job.id, ': hold'); code = 75; break }
    const video = videoOf(job)
    if (!existsSync(video)) { console.error('missing source for', job.id); failures++; continue }
    const began = Date.now()
    const page = await context.newPage()
    const errors: string[] = []
    page.on('pageerror', (e) => errors.push(e.message))
    page.on('crash', () => errors.push('crash'))
    await page.addInitScript(({ tap, power }) => {
      const seen: Seen = window.__stages = { stages: [], submits: [], plans: null, shots: [], originals: [], ready: null, runs: 0, worker: null }
      window.Worker = new Proxy(Worker, {
        construct(T, args: [string | URL, WorkerOptions?]) {
          const w = Reflect.construct(T, args) as Worker
          if (args[1]?.name !== 'Cadence') return w
          const run = ++seen.runs
          seen.worker = String(new URL(args[0], location.href))
          if (tap || power !== 'default') w.postMessage({ type: 'diagnostic-stages', on: tap, power })
          w.addEventListener('message', ({ data: m }) => {
            if (m.type === 'diagnostic-stage') seen.stages.push({ run, seq: m.seq, stage: m.stage, hash: m.hash, text: m.text })
            else if (m.type === 'diagnostic-submit') seen.submits.push({ run, ...m })
            else if (m.type === 'plans') seen.plans = { run, ...m }
            else if (m.type === 'shot') seen.shots.push({ run, ...m })
            else if (m.type === 'ready') seen.ready = { run, decoder: m.decoder }
            else if (m.type === 'original') seen.originals.push({ run, reason: m.reason })
          })
          return w
        },
      })
      document.addEventListener('play', (e) => { if (e.target instanceof HTMLMediaElement) { e.target.muted = true; e.target.volume = 0 } }, true)
    }, { tap: TAP, power: POWER })
    let result: Record<string, unknown>
    const at = (job.start + job.end) / 2
    const seekTo = Math.max(0, job.start - (job.before ?? BEFORE))
    try {
      await page.goto(origin)
      const pageAdapter = await page.evaluate(async (power) => {
        const a = await navigator.gpu?.requestAdapter(power === 'default' ? {} : { powerPreference: 'low-power' })
        if (!a) return null
        const out: Record<string, unknown> = {}
        for (const k in a.info) { const v = (a.info as unknown as Record<string, unknown>)[k]; if (typeof v !== 'function') out[k] = v }
        return out
      }, POWER)
      await page.locator('input[type=file]').first().waitFor({ state: 'attached' })
      if (cdp) {
        // Playwright over CDP refuses files over 50 MB; the rig's Chrome is on this machine and reads the path itself
        const s = await context.newCDPSession(page)
        const { root } = await s.send('DOM.getDocument', { depth: 0 })
        const { nodeId } = await s.send('DOM.querySelector', { nodeId: root.nodeId, selector: 'input[type=file]' })
        await s.send('DOM.setFileInputFiles', { nodeId, files: [resolve(video)] })
        await s.detach()
      } else await page.locator('input[type=file]').first().setInputFiles(resolve(video))
      await page.waitForFunction(() => (document.querySelector('video')?.readyState ?? 0) >= 2, null, { timeout: 120_000 })
      await page.evaluate((t) => { const v = document.querySelector('video')!; v.muted = true; v.volume = 0; v.pause(); v.currentTime = t }, seekTo)
      await page.waitForFunction((at) => {
        const s = window.__stages
        return s.originals.length > 0 || !!s.plans?.decisions.some((d) => d.start <= at && at < d.end && d.reason !== 'checking buffered pictures')
      }, at, { timeout: WAIT * 1000, polling: 250 })
      // with the tap: the shot's stages from its 'shot' to its 'decision', every one arrived (tools/stages-span.ts)
      const found = TAP
        ? await page.waitForFunction(`(${String(spanOf)})(window.__stages, ${at}, ${job.count})`, null, { timeout: 120_000, polling: 250 })
          .then((h) => h.jsonValue() as Promise<{ none: true } | { run: number, from: number, to: number, count: number }>)
        : { none: true as const }
      const got = await page.evaluate(() => ({ ...window.__stages, time: document.querySelector('video')?.currentTime, userAgent: navigator.userAgent }))
      const decision = got.plans?.decisions.find((d) => d.start <= at && at < d.end) ?? null
      const shot = decision ? got.shots.filter((s) => s.run === got.plans!.run && s.start === decision.start).at(-1) ?? null : null
      const span = 'from' in found ? found : null
      const problem = measurementError({ decision, originals: got.originals, stages: span ? got.stages : [] }, TAP)
      if (problem) throw new Error(problem)
      const adapter = got.stages.find((r) => r.stage === 'adapter' && r.run === (span?.run ?? got.plans?.run))
      result = {
        job, label, tap: TAP, power: POWER, engine, seekTo, browser: browser.version(), userAgent: got.userAgent,
        build: { tree, worker: workerOf(got.worker) }, pageAdapter, adapter: adapter ? JSON.parse(adapter.text) : null, ready: got.ready,
        decision, shot, span, ...(span && span.count !== job.count && { bounds: { table: job.count, shot: span.count } }), decisions: got.plans?.decisions ?? [], originals: got.originals, runs: got.runs,
        stages: span ? got.stages.filter((r) => r.run === span.run && r.seq >= span.from && r.seq <= span.to).map(({ seq, stage, hash, text }) => ({ seq, stage, hash, text })) : [],
        submits: span ? got.submits.filter((r) => r.run === span.run && r.after >= span.from && r.after < span.to) : [],
        errors, seconds: (Date.now() - began) / 1000, at: new Date().toISOString(),
      }
    } catch (error) {
      const seen = await page.evaluate(() => window.__stages).catch(() => null)
      result = {
        job, label, tap: TAP, power: POWER, seekTo, error: String(error).split('\n')[0], errors, seconds: (Date.now() - began) / 1000,
        seen: seen && { ...seen, stages: seen.stages.map(({ run, seq, stage, hash }) => ({ run, seq, stage, hash })) },
      }
      failures++
    } finally {
      await page.close().catch(() => {})
    }
    writeFileSync(file + ('error' in result ? '.failed' : ''), JSON.stringify(result))
    const d = result.decision as { converted: boolean, independentPercent?: number, reason: string } | null | undefined
    const a = result.adapter as { info?: { vendor?: string, architecture?: string } } | null | undefined
    const vendor = a?.info ? `${a.info.vendor} ${a.info.architecture}` : (result.pageAdapter as { vendor?: string } | null)?.vendor ?? '-'
    console.log(new Date().toISOString(), job.id, label, POWER, TAP ? 'tap' : 'no tap', vendor, (result.ready as { decoder?: string } | null)?.decoder ?? '-',
      'error' in result ? `FAILED ${String(result.error)}` : `${d?.converted} ${d?.independentPercent} | ${d?.reason} | ${(result.stages as unknown[]).length} stages`, `${String(result.seconds)} s`)
  }
} finally {
  await browser?.close().catch(() => {})
  server.kill()
  await stopped
}
process.exit(code || (failures ? 3 : 0))
