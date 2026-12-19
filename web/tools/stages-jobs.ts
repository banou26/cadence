// pin1: the list of shots that tools/stages-shots.ts decides, paused, one page a shot: a base list (the machine2
// study's 26), named extra shots, then shots picked from a table of shots by a SEEDED generator (SEED below; no
// Math.random), spread over the episodes in turn, none twice, none under 24 or over 360 frames.
//
// usage: node tools/stages-jobs.ts --table <table.tsv> --videos <episodes.json> --total <n> --out <jobs.json>
//          [--base <jobs.json>] [--named <episode>:<first>-<last>,...] [--seed <n>]
// The table has a row a shot with the columns `episode`, `lib frames` (first-last), `lib start s` and `lib end s` (the
// plays' table). The episodes file maps each episode to { video, codec }: the path of its file on this machine. Keep it,
// and the list written, outside git: both hold paths of the owner's files.
import { readFileSync, writeFileSync } from 'node:fs'

/** The seed of the pick: a list made again with the same inputs is the same list. */
export const SEED = 20261220

/** One shot of the table. `first` and `last` are frames of the episode, `start` and `end` its seconds. */
export type Row = { episode: string, first: number, last: number, count: number, start: number, end: number }
/** One job of tools/stages-shots.ts (the machine2 study's form): `start` and `end` the shot's seconds, `before` the
 * seconds of the seek before it (default there 1.5). */
export type Job = {
  id: string, set: string, episode: string, codec?: string, video?: string, start: number, end: number, first: number, count: number,
  before?: number, [more: string]: unknown,
}
export type Episodes = Record<string, { video: string, codec?: string }>

export const parseTable = (text: string): Row[] => {
  const [head, ...lines] = text.split('\n').filter((l) => l.trim())
  const cols = head!.split('\t')
  const at = (name: string) => {
    const i = cols.indexOf(name)
    if (i < 0) throw new Error(`the table has no column ${name}`)
    return i
  }
  const [e, f, s, t] = [at('episode'), at('lib frames'), at('lib start s'), at('lib end s')]
  return lines.map((line) => {
    const v = line.split('\t')
    const m = /^(\d+)-(\d+)$/.exec(v[f]!)
    if (!m) throw new Error(`frames ${v[f]}: not first-last`)
    const first = Number(m[1]), last = Number(m[2])
    return { episode: v[e]!, first, last, count: last - first + 1, start: Number(v[s]), end: Number(v[t]) }
  })
}

const idOf = (r: Pick<Row, 'episode' | 'first' | 'last'>) => `${r.episode}-${r.first}-${r.last}`

/** The job of shot `<episode>:<first>-<last>` of the table, its file from `episodes`. */
export const jobOf = (rows: Row[], episodes: Episodes, named: string, set: string): Job => {
  const m = /^([\w-]+):(\d+)-(\d+)$/.exec(named)
  if (!m) throw new Error(`${named}: not <episode>:<first>-<last>`)
  const r = rows.find((x) => x.episode === m[1] && x.first === Number(m[2]) && x.last === Number(m[3]))
  if (!r) throw new Error(`${named}: no such shot in the table`)
  return withVideo({ id: idOf(r), set, episode: r.episode, start: r.start, end: r.end, first: r.first, count: r.count }, episodes)
}

const withVideo = (job: Job, episodes: Episodes): Job => {
  const e = episodes[job.episode]
  if (!e) throw new Error(`episode ${job.episode} is not in the episodes file`)
  const { id, set, episode, ...rest } = job
  return { id, set, episode, codec: e.codec ?? job.codec, video: e.video, ...rest }
}

/** A 32-bit generator (mulberry32): the same seed gives the same numbers in [0, 1) on every machine. */
export const generator = (seed: number) => {
  let a = seed >>> 0
  return () => {
    a = (a + 0x6d2b79f5) >>> 0
    let t = a
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

/** `n` shots of the table, none of `taken` (by episode and frames), none twice, from 24 to 360 frames: the episodes
 * in turn (sorted by name), each turn a shot drawn by the seeded generator from what is left of that episode. */
export const pick = (rows: Row[], taken: Pick<Job, 'id'>[], n: number, seed: number) => {
  const used = new Set(taken.map((j) => j.id))
  const left = new Map<string, Row[]>()
  for (const r of rows) {
    if (r.count < 24 || r.count > 360 || used.has(idOf(r))) continue
    used.add(idOf(r))
    left.set(r.episode, [...(left.get(r.episode) ?? []), r])
  }
  const episodes = [...left.keys()].sort()
  const random = generator(seed)
  const out: Row[] = []
  for (let turn = 0; out.length < n; turn++) {
    const open = episodes.filter((e) => left.get(e)!.length)
    if (!open.length) throw new Error(`the table has ${out.length} shots left to pick, not ${n}`)
    const list = left.get(episodes[turn % episodes.length]!)!
    if (!list.length) continue
    out.push(list.splice(Math.floor(random() * list.length), 1)[0]!)
  }
  return out
}

/** The list: `base` (its files from `episodes`), then each named shot not in it, then seeded shots up to `total`. */
export const jobsOf = (rows: Row[], episodes: Episodes, base: Job[], named: string[], total: number, seed: number) => {
  const jobs = base.map((j) => withVideo(j, episodes))
  for (const n of named) {
    const job = jobOf(rows, episodes, n, 'named')
    if (!jobs.some((j) => j.id === job.id)) jobs.push(job)
  }
  if (jobs.length > total) throw new Error(`${jobs.length} shots listed before the pick, over ${total}`)
  for (const r of pick(rows, jobs, total - jobs.length, seed)) {
    jobs.push(withVideo({ id: idOf(r), set: 'random', episode: r.episode, start: r.start, end: r.end, first: r.first, count: r.count }, episodes))
  }
  return jobs
}

if (import.meta.main) {
  const args = process.argv.slice(2)
  const opt = (name: string) => {
    const i = args.indexOf(`--${name}`)
    return i >= 0 ? args[i + 1] : undefined
  }
  const table = opt('table'), videos = opt('videos'), total = Number(opt('total')), out = opt('out')
  if (!table || !videos || !out || !(total > 0)) {
    console.error('usage: node tools/stages-jobs.ts --table <table.tsv> --videos <episodes.json> --total <n> --out <jobs.json> [--base <jobs.json>] [--named e:a-b,...] [--seed <n>]')
    process.exit(2)
  }
  const rows = parseTable(readFileSync(table, 'utf8'))
  const base = opt('base') ? JSON.parse(readFileSync(opt('base')!, 'utf8')) as Job[] : []
  const named = (opt('named') ?? '').split(',').filter(Boolean)
  const seed = opt('seed') ? Number(opt('seed')) : SEED
  const jobs = jobsOf(rows, JSON.parse(readFileSync(videos, 'utf8')) as Episodes, base, named, total, seed)
  writeFileSync(out, JSON.stringify(jobs, null, 1) + '\n')
  const by = (key: (j: Job) => string) => Object.entries(Object.groupBy(jobs, key)).map(([k, v]) => `${k} ${v!.length}`).join(', ')
  console.log(`${jobs.length} shots (seed ${seed}) written to ${out}: ${by((j) => j.set)}; ${by((j) => j.episode)}`)
}
