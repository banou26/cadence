// Drives harness entries in the rig's Chrome and writes each answer, with the card's state beside it, to
// $CADENCE_OUT/results/<label>-<step>.json. Run only through rig/run.sh: npm run measure -- <plan> [label]
import { existsSync, readFileSync } from 'node:fs'
import { execFileSync } from 'node:child_process'

import { call, openHarness, rig, writeResult } from '../tests/rig.ts'
import { rawPage } from './cdp.ts'

type Step = [string, keyof Window['cadence'], unknown[], number]

const SAMPLES = [0, 180, 360, 540, 720, 900, 1080, 1260, 1440, 1500, 1620, 1800, 1980, 2160, 2340, 2520, 2700, 2880, 3060, 3240, 3420, 3600, 3780, 3960, 4140]
const SYNTH = [0, 1, 24, 47]

const plans: Record<string, Step[]> = {
  probe: [
    ['adapters', 'adapters', [], 60_000],
    ['support', 'support', [], 60_000],
    ...(['no-preference', 'prefer-hardware', 'prefer-software'] as const).flatMap((accel): Step[] => [
      [`formats-ep-${accel}`, 'formats', ['ep', accel, 240], 120_000],
      [`formats-synth-hevc10-${accel}`, 'formats', ['synth-hevc10', accel, 48], 60_000],
      [`formats-synth-h264-${accel}`, 'formats', ['synth-h264', accel, 48], 60_000],
    ]),
    ...(['prefer-hardware', 'prefer-software'] as const).flatMap((accel): Step[] => [
      [`ways-synth-hevc10-${accel}`, 'ways', ['synth-hevc10', accel, SYNTH, 'default', 100, 48], 300_000],
      [`ways-synth-h264-${accel}`, 'ways', ['synth-h264', accel, SYNTH, 'default', 100, 48], 300_000],
    ]),
    ['ways-ep-prefer-hardware', 'ways', ['ep', 'prefer-hardware', SAMPLES, 'default'], 900_000],
    ['ways-ep-prefer-hardware-low-power', 'ways', ['ep', 'prefer-hardware', [0, 1500, 2880], 'low-power'], 600_000],
  ],
  rate: [
    ['adapters', 'adapters', [], 60_000],
    ['rate-alone', 'rate', ['ep', 'prefer-hardware', 4316, {}, 3], 900_000],
    ['rate-canvas', 'rate', ['ep', 'prefer-hardware', 4316, { canvas: true }, 3], 900_000],
    ['rate-load2', 'rate', ['ep', 'prefer-hardware', 1000, { loadMs: 2 }, 2], 900_000],
    ['rate-load20', 'rate', ['ep', 'prefer-hardware', 1000, { loadMs: 20 }, 2], 900_000],
    ['rate-canvas-load20', 'rate', ['ep', 'prefer-hardware', 1000, { canvas: true, loadMs: 20 }, 2], 900_000],
    ['rate-load2-low-power', 'rate', ['ep', 'prefer-hardware', 1000, { loadMs: 2, power: 'low-power' }, 2], 900_000],
    ['rate-load20-low-power', 'rate', ['ep', 'prefer-hardware', 500, { loadMs: 20, power: 'low-power' }, 2], 900_000],
  ],
}

const CASES = [19, 191, 339, 47, 63]
plans.cases = (['default', 'low-power'] as const).flatMap((power) => CASES.map((shot): Step => [`case-${shot}-${power}`, 'scoutCase', [shot, power, 2], 600_000]))

// Timings (spec 5): per adapter and shot, rounds of a warm-up and three runs, kept only when the 5090 carries no other
// job before and after the round (the AMD part is never shared). Every run carries the GPU clock of its passes.
const TIMED = [9, 0, 113, 47, 63, 44, 334, 41, 6]
const held = () => (process.env.CADENCE_HOLD ?? '').split(':').some((file) => file && existsSync(file))
const quiet = () => cardState().jobs.length === 0 && !held()
  && !execFileSync('sh', ['-c', "pgrep -f 'cadence[.]episode|steamapp[s]/common' || true"], { encoding: 'utf8' }).trim()
const timing = async (page: Parameters<typeof call>[0], label: string, wait: number) => {
  for (const power of ['default', 'low-power'] as const) {
    for (const shot of TIMED) {
      const rounds: unknown[] = []
      let kept: unknown
      const until = Date.now() + wait * 1000
      while (!kept && Date.now() < until) {
        const before = cardState()
        const ok = power === 'low-power' || quiet()
        if (!ok) {
          await new Promise((resolve) => setTimeout(resolve, 2000))
          continue
        }
        const answer = await call(page, 'scoutCase', [shot, power, 4], 600_000)
        const after = cardState()
        const clean = power === 'low-power' || quiet()
        rounds.push({ before, after, clean, walls: answer.walls, differences: answer.differences })
        if (clean) kept = answer
      }
      // no quiet round in the wait: one round on the busy card, an upper bound and named one
      const busy = kept ? null : { before: cardState(), answer: await call(page, 'scoutCase', [shot, power, 4], 600_000), after: cardState() }
      writeResult(`${label}-${power}-${shot}.json`, { shot, power, kept: kept ?? null, busy, rounds, quietFound: !!kept })
      console.log(`${power} ${shot}: ${kept ? 'quiet' : 'NO QUIET ROUND'}`)
    }
  }
}

// The measured pace against the first pass's way (every group of passes in one submit, never awaited) on the 5090, in
// the same page: per shot, `rounds` rounds of both arms one after the other, each a warm-up and three runs, the card's
// state before and after each arm; then the measured pace alone on the AMD part, where `whole` would make submits of a
// second.
const paceAB = async (page: Parameters<typeof call>[0], label: string, rounds: number) => {
  for (const shot of TIMED) {
    const arms: unknown[] = []
    for (let round = 0; round < rounds; round++) {
      for (const paced of round % 2 ? ['measured', 'whole'] as const : ['whole', 'measured'] as const) {
        const before = cardState()
        const quietBefore = quiet()
        const answer = await call(page, 'scoutCase', [shot, 'default', 4, paced], 600_000)
        arms.push({ round, paced, before, after: cardState(), clean: quietBefore && quiet(), walls: answer.walls, submits: answer.submits,
          awaited: answer.awaited, longestSubmits: answer.longestSubmits, differences: answer.differences, info: answer.info })
      }
    }
    const amd = await call(page, 'scoutCase', [shot, 'low-power', 4, 'measured'], 600_000)
    writeResult(`${label}-${shot}.json`, { shot, arms, amd })
    console.log(`pace ${shot}: ${arms.filter((a) => (a as { clean: boolean }).clean).length} of ${arms.length} arms on a quiet card`)
  }
}

// The scout with its seeds timed (seeds1, spec 11), golden shots on the reference's luma: on the 5090 a warm-up and three
// runs a shot, taken when the card shows no other compute process, no game and no episode run before and after (else
// one round on the busy card, an upper bound and named one); on the AMD part a warm-up and one run.
const SEED_TIMED = [42, 41, 334, 474, 9, 113, 44, 6, 0, 99, 5]
const seedTiming = async (page: Parameters<typeof call>[0], label: string, wait: number) => {
  for (const power of ['default', 'low-power'] as const) {
    for (const shot of SEED_TIMED) {
      const until = Date.now() + wait * 1000
      while (power === 'default' && !quiet() && Date.now() < until) await new Promise((resolve) => setTimeout(resolve, 2000))
      const before = cardState()
      const quietBefore = power === 'low-power' || quiet()
      const answer = await call(page, 'seedsShot', [shot, power, power === 'default' ? 4 : 2], 3_000_000)
      const after = cardState()
      const clean = power === 'low-power' || (quietBefore && quiet())
      writeResult(`${label}-${power}-${shot}.json`, { shot, power, clean, before, after, answer })
      console.log(`${power} ${shot}: ${clean ? 'quiet' : 'BUSY CARD'}`)
    }
  }
}

// the owed measurement: every shot of the reference's table scouted on the luma the tab gets, the frames of the
// shots in <set.json> (a list of { shot }) written for the reference's first stage; CADENCE_WAY names the way in (host).
// The page posts gigabytes, so it is driven over plain CDP, with no playwright connected (tools/cdp.ts).
const luma = async (label: string, set: string, way: string) => {
  const rows = readFileSync(`${process.env.CADENCE_GOLDEN}/table.jsonl`, 'utf8').trim().split('\n').map((line) => JSON.parse(line))
  const shots = rows.map((r) => ({ shot: r.shot, first: r.frames[0], n: r.n }))
  const store = (JSON.parse(readFileSync(set, 'utf8')) as { shot: number }[]).map((r) => r.shot)
  const page = await rawPage(rig().cdp, `${rig().url}/harness/`)
  const before = cardState()
  const t0 = Date.now()
  const answer = await page.call('tabLuma', ['ep-all', shots, store, label, way, process.env.CADENCE_SEEDS === '1'], 7_200_000) as { decoded: number, stored: number, rows: unknown[], seconds: number }
  writeResult(`${label}.json`, { before, after: cardState(), seconds: (Date.now() - t0) / 1000, answer })
  console.log(`luma: ${answer.decoded} frames, ${answer.stored} stored, ${answer.rows.length} shots in ${answer.seconds.toFixed(0)} s`)
  await page.close()
}

// the episode's shots from the reference's table, in calls of a few shots each
const table = () => {
  const rows = readFileSync(`${process.env.CADENCE_GOLDEN}/table.jsonl`, 'utf8').trim().split('\n').map((line) => JSON.parse(line))
  const shots = rows.map((r) => ({ shot: r.shot, first: r.frames[0], n: r.n }))
  const steps: Step[] = []
  const seeds = process.env.CADENCE_SEEDS === '1'
  const power = process.env.CADENCE_POWER === 'low-power' ? 'low-power' : 'default'
  const only = process.env.CADENCE_SHOTS ? new Set(process.env.CADENCE_SHOTS.split(',').map(Number)) : undefined
  const chosen = only ? shots.filter((s) => only.has(s.shot)) : shots
  for (let i = 0; i < chosen.length; i += 8) steps.push([`table-${String(i).padStart(3, '0')}`, 'scoutTable', [chosen.slice(i, i + 8), power, seeds], 1_800_000])
  return steps
}

const cardState = () => {
  const apps = execFileSync('nvidia-smi', ['--query-compute-apps=pid,used_memory', '--format=csv,noheader'], { encoding: 'utf8' })
  const jobs = apps.trim().split('\n').filter(Boolean).map((line) => {
    const pid = line.split(',')[0]!.trim()
    let args = ''
    try {
      args = readFileSync(`/proc/${pid}/cmdline`, 'utf8').replaceAll('\0', ' ').slice(0, 90)
    } catch {}
    return `${line.trim()} ${args}`
  }).filter((job) => /python|ffmpeg|\.exe/.test(job))
  return { at: new Date().toISOString(), load: readFileSync('/proc/loadavg', 'utf8').trim(), jobs }
}

// a plan written out as JSON (a list of [name, entry, args, ms]), named by CADENCE_PLAN: the patterns of the frames
const fromFile = () => JSON.parse(readFileSync(process.env.CADENCE_PLAN!, 'utf8')) as Step[]

const [plan = 'probe', label = plan, only] = process.argv.slice(2)
if (plan === 'luma') {
  await luma(label, only!, process.env.CADENCE_WAY ?? 'host')
  process.exit(0)
}
const steps = plan === 'table' ? table() : plan === 'file' ? fromFile() : ['timing', 'pace', 'seeds'].includes(plan) ? [] : plans[plan]
if (!steps) throw new Error(`no plan ${plan}: ${Object.keys(plans).join(', ')}`)
const { page, close } = await openHarness()
if (['timing', 'pace', 'seeds'].includes(plan)) {
  await (plan === 'timing' ? timing(page, label, Number(only ?? 900)) : plan === 'seeds' ? seedTiming(page, label, Number(only ?? 120)) : paceAB(page, label, Number(only ?? 4)))
  await close()
  process.exit(0)
}
const consoleLines: string[] = []
page.on('console', (message) => consoleLines.push(`${message.type()} ${message.text()}`))
let failed = 0
for (const [name, entry, args, ms] of steps) {
  if (only && !name.includes(only)) continue
  const before = cardState()
  const t0 = Date.now()
  try {
    const answer = await call(page, entry, args as never, ms)
    writeResult(`${label}-${name}.json`, { name, entry, args, before, after: cardState(), seconds: (Date.now() - t0) / 1000, answer })
    console.log(`${name}: done in ${((Date.now() - t0) / 1000).toFixed(1)} s`)
  } catch (error) {
    failed++
    writeResult(`${label}-${name}.json`, { name, entry, args, before, after: cardState(), error: String(error) })
    console.log(`${name}: FAILED ${String(error).slice(0, 300)}`)
    if (String(error).includes('no answer')) break
  }
}
writeResult(`${label}-console.txt`, consoleLines)
await close()
process.exit(failed ? 1 : 0)
