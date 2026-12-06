// The analyst measured (ahead1): each run named below drives tests/analyse/page in the rig's Chrome (aheadRun) while
// the memory of the rig's Chrome processes is sampled beside it every 2 s (resident memory by process type, the 5090's
// memory of each by nvidia-smi, the AMD part's VRAM by amdgpu's fdinfo), with the machine's load and the other compute
// jobs on the 5090. Writes $CADENCE_OUT/results/ahead-<run>.json per run and ahead-<stamp>.json for all, and prints
// one table. Run only through rig/run.sh:
//   rig/run.sh node tools/ahead.ts <run>... (names below; `all` for every one; `<run>:<json>` merges into its plan)
import { execFileSync } from 'node:child_process'
import { appendFileSync, existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'

import { entryOf } from '../src/analyse/oracle.ts'
import { parse, stringify } from '../src/record/index.ts'
import { rawPage } from './cdp.ts'

const MIN = 60_000
const EP = { file: 'ep.mkv', oracle: 'oracle-ep.json' }, LH = { file: 'lh.mkv', oracle: 'oracle-lh.json' }, YN = { file: 'yn.mkv', oracle: 'oracle-yn.json' }
const SEEKS = [30_000, 215_000, 862_000, 245_000, 600_000, 1_000_000, 120_000, 1_015_000, 400_000, 1_300_000, 700_000, 60_000, 950_000, 500_000, 1_200_000, 300_000, 1_100_000, 800_000, 150_000, 1_400_000]
/** each run: its plan for aheadRun and the minutes it may take */
const RUNS: Record<string, { plan: Record<string, unknown>, minutes: number }> = {
  // the analyst alone, the play head held at 0: its speed with nothing beside it, each stage's cost
  'alone-paused': { plan: { ...EP, pause: 300_000, seconds: 0 }, minutes: 8 },
  // beside the player playing the whole reference record (the player takes no entry): what each costs the other
  'beside-ep-10min': { plan: { ...EP, player: 'record-ep.json', seconds: 600 }, minutes: 14 },
  'player-ep-10min': { plan: { ...EP, player: 'record-ep.json', seconds: 600, noAnalyst: true }, minutes: 14 },
  // the player's lead halved: is a second needed between an entry and its shot's first output?
  'lead-30': { plan: { ...EP, player: 'record-ep.json', seconds: 600, noAnalyst: true, ptune: { lead: 30 } }, minutes: 14 },
  // a plain viewing from the first frame, the player making from the record the analyst grows (part B)
  'view-ep': { plan: { ...EP, player: 'grow', store: true, dump: true }, minutes: 30 },
  // the page opened again (the same browser, its store): converts from the first frame
  'reload-ep': { plan: { ...EP, player: 'grow', store: true, seconds: 300 }, minutes: 8 },
  'view-lh-10min': { plan: { ...LH, player: 'grow', seconds: 600 }, minutes: 14 },
  'player-lh-10min': { plan: { ...LH, player: 'record-lh1878.json', seconds: 600, noAnalyst: true }, minutes: 14 },
  'open-yn-0': { plan: { ...YN, player: 'grow', seconds: 180 }, minutes: 6 },
  'open-yn-3': { plan: { ...YN, player: 'grow', seconds: 180, pause: 3000 }, minutes: 6 },
  'open-yn-10': { plan: { ...YN, player: 'grow', seconds: 180, pause: 10_000 }, minutes: 6 },
  'open-ep-0': { plan: { ...EP, player: 'grow', seconds: 300 }, minutes: 8 },
  'open-ep-3': { plan: { ...EP, player: 'grow', seconds: 300, pause: 3000 }, minutes: 8 },
  'open-ep-10': { plan: { ...EP, player: 'grow', seconds: 300, pause: 10_000 }, minutes: 8 },
  // twenty seeks with the analyst and without it
  'seeks-ep': { plan: { ...EP, player: 'grow', seeks: SEEKS, after: 6000 }, minutes: 8 },
  'seeks-ep-beside': { plan: { ...EP, player: 'record-ep.json', seeks: SEEKS, after: 6000 }, minutes: 8 },
  'seeks-ep-none': { plan: { ...EP, player: 'record-ep.json', seeks: SEEKS, after: 6000, noAnalyst: true }, minutes: 8 },
  // the analyst's memory over one shot of 360 frames (shot 40 on, joined into one), alone
  'memory-360': { plan: { ...EP, join: [5107, 5466], from: 200_000, pause: 120_000, seconds: 0 }, minutes: 4 },
  // the integrated AMD part (it draws the owner's desktop): the analyst must end itself early
  'amd-view': { plan: { ...EP, player: 'grow', power: 'low-power', seconds: 60, canvas: false }, minutes: 4 },
  'amd-beside': { plan: { ...EP, player: 'record-ep.json', power: 'low-power', seconds: 60, canvas: false }, minutes: 4 },
  'amd-none': { plan: { ...EP, player: 'record-ep.json', power: 'low-power', seconds: 60, canvas: false, noAnalyst: true }, minutes: 4 },
  // ahead2: what the analyst takes from the player. The start: Log Horizon's first 20 s, Play at once, the player making
  // from the record the analyst grows; steady play: the reference episode from 200 s for 60 s, the player playing the
  // whole record (its work the same whatever the analyst posts) while the analyst reads ahead of it. Each with
  // `{"cores": n}` (the rig's Chrome held to n cores by taskset), `{"noAnalyst": true}` (the player alone) and
  // `{"cut": "reads" | "scout" | "nocheck"}` (the analyst cut down)
  'start-lh': { plan: { ...LH, player: 'grow', seconds: 20 }, minutes: 3 },
  'steady-ep': { plan: { ...EP, player: 'record-ep.json', from: 200_000, seconds: 60 }, minutes: 4 },
  // the analyst alone on the H.264 file, its stages (the checker's: Yani Neko 1.2 x at calm)
  'alone-yn': { plan: { ...YN, pause: 120_000, seconds: 0 }, minutes: 4 },
  // the GPU process's memory through a shot of 360 frames and the minute of short shots after it (is it given back?)
  'memory-after': { plan: { ...EP, join: [5107, 5466], from: 200_000, pause: 180_000, seconds: 0 }, minutes: 5 },
  // (wire2) a plain viewing from the first frame, the player making from the record the analyst grows, with
  // `{"shadow": true}` (the tab's own chains, tracks and order beside the oracle) or not: five minutes of play, and the
  // whole episode
  'view-ep-5min': { plan: { ...EP, player: 'grow', seconds: 300 }, minutes: 9 },
  'view-lh-5min': { plan: { ...LH, player: 'grow', seconds: 300 }, minutes: 9 },
  'view-ep-whole': { plan: { ...EP, player: 'grow' }, minutes: 32 },
  'view-lh-whole': { plan: { ...LH, player: 'grow' }, minutes: 32 },
  // the analyst alone over the whole file, the play head held at 0, until it has analysed every frame
  'alone-lh-whole': { plan: { ...LH, pause: 6_000_000, seconds: 0, untilDone: true }, minutes: 105 },
  'alone-ep-whole': { plan: { ...EP, pause: 6_000_000, seconds: 0, untilDone: true }, minutes: 105 },
}

/** `all`: every measure of the report, in this order (one rig session: the store carries from view-ep to reload-ep) */
const ALL = ['alone-paused', 'view-ep', 'reload-ep', 'player-ep-10min', 'view-lh-10min', 'player-lh-10min', 'open-yn-0', 'open-yn-3', 'open-yn-10', 'seeks-ep', 'seeks-ep-none', 'memory-360', 'amd-view', 'amd-none']
/** `pass2`: ahead2's measures, the arms of each one after another so that they meet like loads: the start (Log
 * Horizon's first 20 s) on 1, 2, 4 and all cores, the player alone, beside the analyst told to yield and as before
 * (no yield); steady play (60 s from 200 s) the same; the analyst alone on both files; the memory after a long shot */
const PASS2 = [
  ...[1, 2, 4, 0].flatMap((c) => ['{"noAnalyst":true}', '{}', '{"yield":"none"}'].map((arm) => `start-lh:${JSON.stringify({ ...(c && { cores: c }), ...JSON.parse(arm) })}`)),
  ...[1, 2, 4, 0].flatMap((c) => ['{"noAnalyst":true}', '{}', '{"yield":"none"}'].map((arm) => `steady-ep:${JSON.stringify({ ...(c && { cores: c }), ...JSON.parse(arm) })}`)),
  'alone-paused', 'alone-yn', 'memory-after',
]
/** `wire2`: the shadow's cost in a real play, five minutes from the first frame on both files on 1, 2, 4 and all cores,
 * the arms with the shadow on and off alternated (the first arm's side alternated too); `wire2-whole`: both whole
 * episodes with the shadow on */
const WIRE2 = [EP, LH].flatMap((_, e) => [1, 2, 4, 0].flatMap((c, k) => ((k + e) % 2 ? [true, false] : [false, true])
  .map((on) => `${e ? 'view-lh-5min' : 'view-ep-5min'}:${JSON.stringify({ ...(c && { cores: c }), ...(on && { shadow: true }) })}`)))
const WIRE2_WHOLE = ['view-ep-whole:{"shadow":true}', 'view-lh-whole:{"shadow":true}']
const args = process.argv.slice(2)
if (!args.length) throw new Error(`usage: node tools/ahead.ts <run>... of ${Object.keys(RUNS).join(' ')} | all`)
const cdp = process.env.CADENCE_RIG_CDP!, url = process.env.CADENCE_RIG_URL!, browser = Number(process.env.CADENCE_RIG_PID), out = process.env.CADENCE_OUT!
mkdirSync(join(out, 'results'), { recursive: true })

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
  return mine
}
const typeOf = (pid: number) => {
  try { return /--type=([\w-]+)/.exec(readFileSync(`/proc/${pid}/cmdline`, 'utf8'))?.[1] ?? 'browser' } catch { return 'gone' }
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
        const m = info.includes('amdgpu') && /drm-memory-vram:\s+(\d+)\s*KiB/.exec(info)
        if (m) mb = Math.max(mb, Number(m[1]) / 1024)
      } catch { /* closed */ }
    }
  } catch { /* gone */ }
  return mb
}
const smi = () => {
  try {
    return execFileSync('nvidia-smi', ['--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'], { encoding: 'utf8' })
      .trim().split('\n').filter(Boolean).map((l) => l.split(',').map((x) => Number(x.trim())) as [number, number])
  } catch { return [] }
}
const games = () => { try { return execFileSync('pgrep', ['-f', 'steamapp[s]/common'], { encoding: 'utf8' }).trim().split('\n').filter(Boolean).length } catch { return 0 } }
const episodes = () => { try { return execFileSync('pgrep', ['-f', 'cadence[.]episode'], { encoding: 'utf8' }).trim().split('\n').filter(Boolean).length } catch { return 0 } }

/** The rig's Chrome held to its last `cores` cores (all: every core): each process of it and each of its threads, again
 * at every sample for the processes started since (a process's children start with its own mask). */
const ALL_CORES = Number(execFileSync('nproc', ['--all'], { encoding: 'utf8' }).trim())
const coresOf = (n?: number) => (n && n < ALL_CORES ? `${ALL_CORES - n}-${ALL_CORES - 1}` : `0-${ALL_CORES - 1}`)
const pin = (list: string, pids: Iterable<number>) => {
  for (const pid of pids) {
    try { execFileSync('taskset', ['-a', '-p', '-c', list, String(pid)], { stdio: 'ignore' }) } catch { /* gone */ }
  }
}
/** CPU ms of each thread of a process, by the thread's name (the GPU process's main thread serves every worker's
 * device and its frames' copyTo: is it the one that is full?) */
const TICK = 1000 / 100
const threads = (pid: number) => {
  const by: Record<string, number> = {}
  try {
    for (const t of readdirSync(`/proc/${pid}/task`)) {
      try {
        const stat = readFileSync(`/proc/${pid}/task/${t}/stat`, 'utf8')
        const name = stat.slice(stat.indexOf('(') + 1, stat.lastIndexOf(')'))
        const f = stat.slice(stat.lastIndexOf(')') + 2).split(' ')
        by[name] = (by[name] ?? 0) + (Number(f[11]) + Number(f[12])) * TICK
      } catch { /* gone */ }
    }
  } catch { /* gone */ }
  return by
}

type Sample = { t: number, load: number, otherJobs: number, games: number, episodes: number, rss: Record<string, number>, nvidia: Record<string, number>, amd: Record<string, number>, cpu: Record<string, Record<string, number>> }
const sampler = (label: string, cores?: string) => {
  const samples: Sample[] = []
  const pinned = new Set<number>()
  const t0 = Date.now()
  const take = () => {
    const mine = children()
    const nv = smi()
    if (cores) pin(cores, [...mine].filter((p) => !pinned.has(p)))
    for (const p of mine) pinned.add(p)
    const s: Sample = { t: Math.round((Date.now() - t0) / 1000), load: Number(readFileSync('/proc/loadavg', 'utf8').split(' ')[0]), otherJobs: nv.filter(([p]) => !mine.has(p)).length, games: games(), episodes: episodes(), rss: {}, nvidia: {}, amd: {}, cpu: {} }
    const of = new Map(nv)
    for (const pid of mine) {
      const type = typeOf(pid)
      s.rss[type] = Math.round((s.rss[type] ?? 0) + rss(pid))
      if (of.has(pid)) s.nvidia[type] = (s.nvidia[type] ?? 0) + of.get(pid)!
      const v = vram(pid)
      if (v) s.amd[type] = Math.round((s.amd[type] ?? 0) + v)
      // the CPU ms of each thread so far, of the GPU process and the renderers (the workers are their threads)
      if (type === 'gpu-process' || type === 'renderer') {
        const by = threads(pid), into = (s.cpu[type] ??= {})
        for (const [k, x] of Object.entries(by)) into[k] = Math.round((into[k] ?? 0) + x)
      }
    }
    samples.push(s)
    appendFileSync(join(out, 'results', `ahead-${label}-memory.jsonl`), JSON.stringify(s) + '\n')
  }
  take()
  const timer = setInterval(take, 2000)
  return { samples, stop: () => { clearInterval(timer); take() } }
}

/** Each thread's CPU over the run, as a share of one core, the busiest first (a thread's time counted from the first
 * sample it is in to the last; a renderer's threads of one name summed). */
const busiest = (memory: Sample[]) => {
  const out: Record<string, [string, number][]> = {}
  const wall = Math.max(1, (memory.at(-1)!.t - memory[0]!.t) * 1000)
  for (const type of ['gpu-process', 'renderer']) {
    const first: Record<string, number> = {}, last: Record<string, number> = {}
    for (const m of memory) for (const [k, x] of Object.entries(m.cpu[type] ?? {})) { first[k] ??= x; last[k] = Math.max(last[k] ?? 0, x) }
    out[type] = Object.keys(last).map((k) => [k, Math.round(((last[k]! - first[k]!) / wall) * 1000) / 1000] as [string, number]).sort((a, b) => b[1] - a[1]).slice(0, 6)
  }
  return out
}

/** A hold file of CADENCE_HOLD (the lead measuring): no run starts while one exists, and a run stops within 2 s of one
 * appearing (ahead2: the rig's own watch did not stop Chrome on 2026-11-30, its group not known yet when it started) */
const holds = (process.env.CADENCE_HOLD ?? '').split(':').filter(Boolean)
const heldBy = () => holds.find((f) => existsSync(f))

type Result = Record<string, any>
const rows: string[][] = []
const all: Result[] = []
const q = (xs: number[], f: number) => { const s = [...xs].sort((a, b) => a - b); return s.length ? s[Math.min(s.length - 1, Math.floor(f * s.length))]! : NaN }
const f1 = (x: unknown) => (typeof x === 'number' && Number.isFinite(x) ? x.toFixed(1) : '-')

for (const arg of args.flatMap((a) => (a === 'all' ? ALL : a === 'pass2' ? PASS2 : a === 'wire2' ? WIRE2 : a === 'wire2-whole' ? WIRE2_WHOLE : [a]))) {
  const [name, extra] = [arg.split(':')[0]!, arg.includes(':') ? arg.slice(arg.indexOf(':') + 1) : undefined]
  const run = RUNS[name]
  if (!run) throw new Error(`no run ${name}`)
  const plan = { ...run.plan, ...(extra && JSON.parse(extra) as Record<string, unknown>) }
  if (heldBy()) { console.log(`${heldBy()} exists: no more runs`); process.exit(6) }
  const label = extra ? `${name}-${Date.now()}` : name
  // every process of the rig's Chrome on its cores for this run (and back on all of them after)
  const cores = coresOf(plan.cores as number | undefined)
  pin(cores, children())
  const sam = sampler(label, cores)
  const page = await rawPage(cdp, `${url}/tests/analyse/page/index.html`)
  let result: Result | undefined, error: string | undefined
  let watch: ReturnType<typeof setInterval> | undefined
  const stopped = new Promise<never>((_, reject) => { watch = setInterval(() => { const h = heldBy(); if (h) reject(new Error(`${h} appeared`)) }, 2000) })
  try {
    result = await Promise.race([page.call('aheadRun', [plan], run.minutes * MIN), stopped]) as Result
  } catch (e) {
    error = String(e)
  }
  clearInterval(watch)
  stopped.catch(() => undefined)
  sam.stop()
  await page.close()
  pin(coresOf(), children())
  const memory = sam.samples
  const gpuMiB = memory.map((s) => s.nvidia['gpu-process'] ?? 0), amdMiB = memory.map((s) => s.amd['gpu-process'] ?? 0)
  const summary = {
    run: name, plan, error,
    load: [Math.min(...memory.map((s) => s.load)), Math.max(...memory.map((s) => s.load))],
    otherJobs: [Math.min(...memory.map((s) => s.otherJobs)), Math.max(...memory.map((s) => s.otherJobs))],
    games: Math.max(...memory.map((s) => s.games)), episodes: Math.max(...memory.map((s) => s.episodes)),
    gpuProcessMiB: [Math.min(...gpuMiB), Math.max(...gpuMiB)], amdMiB: [Math.min(...amdMiB), Math.max(...amdMiB)],
    // the GPU process's MiB at the run's end (before the page closed): what it kept of its peak
    gpuProcessEndMiB: gpuMiB.at(-2) ?? gpuMiB.at(-1),
    cores,
    // the busiest threads of the GPU process and of the renderers over the run: share of one core (CPU ms over wall ms)
    threads: busiest(memory),
  }
  // the store's record against the reference's, shot by shot (the oracle's entries)
  if (result?.stored?.length) {
    const golden = process.env.CADENCE_GOLDEN!
    const oracle = parse(readFileSync(join(golden, String(plan.oracle)), 'utf8'))
    const kept = parse(result.stored[0].record as string)
    const differ = kept.shots.filter((x) => {
      const o = oracle.shots.find((y) => y.frames[0] === x.frames[0] && y.frames[1] === x.frames[1])
      return !o || stringify({ ...kept, shots: [x] }) !== stringify({ ...kept, shots: [entryOf(o, x.why === 'unreadable')] })
    }).map((x) => x.frames)
    Object.assign(summary, { store: { shots: kept.shots.length, of: oracle.shots.length, differ, unreadable: kept.shots.filter((x) => x.why === 'unreadable').map((x) => x.frames) } })
    result.stored = undefined
  }
  writeFileSync(join(out, 'results', `ahead-${label}.json`), JSON.stringify({ summary, result, memory }, null, 1))
  all.push({ summary, result })
  const a = result?.analyst?.stats, p = result?.player?.final
  const leads = (result?.analyst?.samples ?? []).filter((s: Result) => s.head > 0 || p).map((s: Result) => s.lead as number)
  // media time analysed over the time the analyst worked: from its ready to its last sample, less its idle time
  const last = result?.analyst?.samples.at(-1)?.wall ?? 0
  const working = a ? Math.max(1, last - a.ready - a.spent.idle) : 0
  const speed = a ? (a.frames.analysed * 1001 / 24) / working : NaN
  rows.push([
    name, a?.info?.vendor ?? p?.info?.vendor ?? '-', `${summary.load[0]}-${summary.load[1]}`, `${summary.otherJobs[0]}-${summary.otherJobs[1]}`,
    f1(speed), a ? `${a.perFrame.read}/${a.perFrame.copy}/${a.perFrame.check}` : '-', a ? `${a.perFrame.scout}/${a.perFrame.seedsGpu}` : '-',
    a ? `${a.perFrame.scanGpu}/${a.perFrame.scanReader}/${a.perFrame.link}/${a.perFrame.attempt}/${a.perFrame.again}` : '-',
    leads.length ? `${f1(q(leads, 0.1))}/${f1(q(leads, 0.5))}/${f1(leads.at(-1))}` : '-', a ? `${a.counts.entries} (${a.counts.moved} moved)` : '-',
    p ? `${p.converted.length}/${p.fellBack.length}` : '-', p ? `${p.totals.late}/${p.totals.dropped}` : '-',
    `${summary.gpuProcessMiB[1]}${summary.amdMiB[1] ? ` amd ${summary.amdMiB[1]}` : ''}`,
    p ? `${p.loop}/${p.stages.read}/${p.stages.copy}/${p.stages.check}/${p.stages.make}` : '-',
    p?.slack ? `${p.slack.start.p1 ?? '-'}/${p.slack.steady.p1 ?? '-'}/${f1(p.slack.least)}` : '-',
    summary.cores, (summary.threads['gpu-process'] ?? []).slice(0, 2).map(([k, x]) => `${k} ${x}`).join(', '),
    result?.ended ? `${f1(result.ended.wall / 1000 - result.playWall / 1000)} s` : '-',
    a?.shadow && a.shadow.why !== 'off' ? `${a.shadow.why} ${a.shadow.shots}: ${Object.entries(a.shadow.stages).map(([k, x]) => `${k} ${String(x)}`).join(' ')}; ${String(a.perFrame.shadow)} ms a frame` : '-',
    error ? `ERROR ${error.slice(0, 60)}` : '',
  ])
  console.log(`${name}: ${error ? `FAILED ${error}` : 'done'}`)
  if (heldBy()) { console.log(`${heldBy()} exists: no more runs`); break }
}
writeFileSync(join(out, 'results', `ahead-${Date.now()}.json`), JSON.stringify(all, null, 1))
const head = ['run', 'gpu', 'load', 'other jobs', 'speed x play', 'read/copy/check ms', 'scout/seeds GPU ms', 'scan GPU/reader, waits link/attempt, read again ms', 'lead s p10/p50/last', 'entries', 'converted/fell back', 'late/dropped', 'GPU process MiB', 'player loop/read/copy/check/make ms', 'slack p1 start/steady, least ms', 'cores', 'GPU process busiest threads', 'ended after Play', 'shadow', '']
const table = [head, ...rows]
const width = head.map((_, i) => Math.max(...table.map((r) => (r[i] ?? '').length)))
for (const r of table) console.log(r.map((c, i) => (c ?? '').padEnd(width[i]!)).join('  '))
process.exit(rows.some((r) => r.at(-1)) ? 1 : 0)
