import { execFileSync } from 'node:child_process'
import { existsSync } from 'node:fs'
import { mkdir, readdir, writeFile } from 'node:fs/promises'

/**
 * Every run's outputs sit in a folder of their own, numbered in the order the runs started, so what is new
 * is always the highest number: test/out/runs/<NNN>-<date>-<time>-<label>. Each holds a run.json saying
 * what produced it: the commit, whether the source had uncommitted changes, the command and its knobs.
 */
export const RUNS = 'test/out/runs'

const pad = (n: number) => String(n).padStart(2, '0')

/** Create the next numbered run folder for `label` and describe the run in its run.json. */
export async function nextRunFolder(label: string, details: Record<string, unknown> = {}): Promise<string> {
  await mkdir(RUNS, { recursive: true })
  const now = new Date(), stamp = `${now.getFullYear()}-${pad(now.getMonth() + 1)}-${pad(now.getDate())}-${pad(now.getHours())}${pad(now.getMinutes())}`
  const git = (...args: string[]) => { try { return execFileSync('git', args, { encoding: 'utf8' }).trim() } catch { return '' } }
  for (;;) {
    const taken = (await readdir(RUNS)).map(name => Number(name.slice(0, 3))).filter(Number.isFinite)
    const folder = `${RUNS}/${String(Math.max(0, ...taken) + 1).padStart(3, '0')}-${stamp}-${label}`
    // Two runs starting together race for a number; the loser takes the next one.
    try { await mkdir(folder) } catch { continue }
    const knobs = Object.fromEntries(['NORMALIZE', 'RIM_BAND', 'PEEL', 'RELEASE', 'CEL_SOLVE', 'PROMOTE', 'GROW', 'DRIFT', 'MATTE', 'HOLD', 'RIGID'].filter(k => process.env[k] !== undefined).map(k => [k, process.env[k]]))
    await writeFile(`${folder}/run.json`, JSON.stringify({
      label, started: now.toISOString(), commit: git('rev-parse', '--short', 'HEAD'),
      uncommitted: git('status', '--porcelain', '--', 'src', 'tests').split('\n').filter(line => line && !line.startsWith('??')).map(line => line.slice(3)),
      command: process.argv.slice(1).join(' '), knobs, ...details,
    }, null, 1))
    return folder
  }
}

/** The newest run folder that holds `file`, for checkers reading a run's exports. */
export async function latestRunFolder(file: string): Promise<string | undefined> {
  if (!existsSync(RUNS)) return undefined
  for (const name of (await readdir(RUNS)).sort().reverse()) if (existsSync(`${RUNS}/${name}/${file}`)) return `${RUNS}/${name}`
  return undefined
}
