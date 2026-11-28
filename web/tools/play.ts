// Drives the player in the rig's Chrome (harness/player.ts playRun) and samples, beside it, the memory of the rig's
// Chrome processes: each one's resident memory by its type, the 5090's memory of each (nvidia-smi) and the AMD part's
// (amdgpu's drm-memory-vram in each process's fdinfo). Writes $CADENCE_OUT/results/<label>.json. Run only through
// rig/run.sh: node tools/play.ts <label> '<plan as JSON>' [minutes]
import { execFileSync } from 'node:child_process'
import { appendFileSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'

import { rawPage } from './cdp.ts'

const [label, planText, minutes] = process.argv.slice(2)
if (!label || !planText) throw new Error("usage: node tools/play.ts <label> '<plan>' [minutes]")
const cdp = process.env.CADENCE_RIG_CDP!, url = process.env.CADENCE_RIG_URL!, browser = Number(process.env.CADENCE_RIG_PID), out = process.env.CADENCE_OUT!

const children = () => {
  const parent = new Map<number, number>()
  for (const d of readdirSync('/proc')) {
    if (!/^\d+$/.test(d)) continue
    try {
      const stat = readFileSync(`/proc/${d}/stat`, 'utf8')
      parent.set(Number(d), Number(stat.slice(stat.lastIndexOf(')') + 2).split(' ')[1]))
    } catch { /* gone */ }
  }
  const mine = new Set([browser])
  for (let grew = true; grew;) {
    grew = false
    for (const [p, pp] of parent) if (!mine.has(p) && mine.has(pp)) { mine.add(p); grew = true }
  }
  return [...mine]
}

const typeOf = (pid: number) => {
  try {
    const cmd = readFileSync(`/proc/${pid}/cmdline`, 'utf8')
    return /--type=([\w-]+)/.exec(cmd)?.[1] ?? 'browser'
  } catch { return 'gone' }
}
const rss = (pid: number) => {
  try { return Number(/VmRSS:\s+(\d+)/.exec(readFileSync(`/proc/${pid}/status`, 'utf8'))?.[1] ?? 0) / 1024 } catch { return 0 }
}
const vram = (pid: number) => {
  let mb = 0
  try {
    for (const fd of readdirSync(`/proc/${pid}/fdinfo`)) {
      try {
        const info = readFileSync(`/proc/${pid}/fdinfo/${fd}`, 'utf8')
        if (!info.includes('amdgpu')) continue
        const m = /drm-memory-vram:\s+(\d+)\s*KiB/.exec(info)
        if (m) mb = Math.max(mb, Number(m[1]) / 1024)
      } catch { /* closed */ }
    }
  } catch { /* gone */ }
  return mb
}
const nvidia = () => {
  try {
    return new Map(execFileSync('nvidia-smi', ['--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'], { encoding: 'utf8' })
      .trim().split('\n').filter(Boolean).map((l) => l.split(',').map((x) => Number(x.trim())) as [number, number]))
  } catch { return new Map<number, number>() }
}
const others = () => {
  try {
    const mine = new Set(children())
    return execFileSync('nvidia-smi', ['--query-compute-apps=pid,process_name', '--format=csv,noheader'], { encoding: 'utf8' }).trim().split('\n')
      .filter((l) => l && !mine.has(Number(l.split(',')[0]))).length
  } catch { return -1 }
}

type Sample = { t: number, rss: Record<string, number>, nvidia: Record<string, number>, amd: Record<string, number>, otherJobs: number, load: string }
const samples: Sample[] = []
const t0 = Date.now()
const sample = () => {
  const s: Sample = { t: Math.round((Date.now() - t0) / 1000), rss: {}, nvidia: {}, amd: {}, otherJobs: others(), load: readFileSync('/proc/loadavg', 'utf8').split(' ').slice(0, 3).join(' ') }
  const nv = nvidia()
  for (const pid of children()) {
    const type = typeOf(pid)
    s.rss[type] = Math.round((s.rss[type] ?? 0) + rss(pid))
    if (nv.has(pid)) s.nvidia[type] = (s.nvidia[type] ?? 0) + nv.get(pid)!
    const v = vram(pid)
    if (v) s.amd[type] = Math.round((s.amd[type] ?? 0) + v)
  }
  samples.push(s)
  // on the disk at once: a run that never ends keeps what it measured
  appendFileSync(join(out, 'results', `${label}-memory.jsonl`), JSON.stringify(s) + '\n')
}
mkdirSync(join(out, 'results'), { recursive: true })
sample()
const timer = setInterval(sample, 10_000)

const page = await rawPage(cdp, `${url}/harness/`)
let result: unknown, error: string | undefined
try {
  result = await page.call('playRun', [JSON.parse(planText)], Number(minutes ?? 40) * 60_000)
} catch (e) {
  error = String(e)
}
sample()
clearInterval(timer)
await page.close()
mkdirSync(join(out, 'results'), { recursive: true })
writeFileSync(join(out, 'results', `${label}.json`), JSON.stringify({ label, error, result, memory: samples }, null, 1))
console.log(error ? `FAILED: ${error}` : `done: results/${label}.json`)
process.exit(error ? 1 : 0)
