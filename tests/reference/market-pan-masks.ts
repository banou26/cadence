import { spawnSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { closeSync, cpSync, existsSync, lstatSync, mkdirSync, openSync, readFileSync, readdirSync, symlinkSync, writeFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

// Usage (one heavy slot holds every stage, the GPU ones included):
//   work/bin/heavy node --import tsx tests/reference/market-pan-masks.ts run [fresh dir]
//   node --import tsx tests/reference/market-pan-masks.ts compare <fresh dir>
// Makes market-pan's animated masks end to end from the raw inputs (labeler-cache frames, the solved camera and atlas,
// the change map motion/changes.bin) into a fresh tree, then compares every output with the committed candidates and
// the intermediates they were made from, and prints the differences.
// The fresh dir (default work/reference/market-pan/repro/run-<date>-<time>) is a copy of the repo's shape: src/ and
// tests/ copied from the working tree (CODE=<git revision> takes them from that commit instead), the inputs and the two
// model environments linked in, the SAM tools (tests/reference/sam/) copied to novel/wildcard/tools/, where they find the
// shot from their own place, and every stage run with the fresh dir as its working directory,
// so each driver runs unchanged and writes only inside it. Nothing else of work/reference is there: no label or
// reference can be read by any stage.
// Stages, in order (STAGES=<comma list> runs some; the recipes are the committed candidates' own, see `recipes`):
//   roi       tests/reference/novel-seg.ts roi: the world boxes the segmenter looks at
//   infer     tests/reference/novel-seg-infer.ts on the GPU: isnet540f (540 px tiles, mirrored too), isnet720
//   seg       tests/reference/novel-seg.ts masks: novel/seg/w/h0s50 (the recommended segmenter masks) and w/h35s50
//             (the vote-gated hole fill the ensemble votes with)
//   evidence  tests/reference/novel-wild.ts evidence: dense change schedule, transient points
//   crops     tests/reference/sam/crops.py with PAD=100: the stabilized world crops SAM tracks
//   discover  tests/reference/sam/discover_d2.py d2 on the GPU: the tracking run d2 (the version that made it)
//   layer     tests/reference/novel-wild.ts layer with CARVE=1: novel/wildcard/final-carve
//   ensemble  tests/reference/ensemble-layer.ts: framed/v/v20
//   compare   every output against work/reference/market-pan/<same path>; also runs alone
// REUSE=gpu links the committed segmenter maps and d2 logits in place of infer and discover, so the CPU stages are
// tested on the committed GPU outputs.
// Writes run.json (code, environment, stages with commands and exit codes), logs/<stage>.log, compare.json.
const repo = fileURLToPath(new URL('../..', import.meta.url)), shot = 'work/reference/market-pan', committed = `${repo}${shot}`
const [action = 'run', dirArgument] = process.argv.slice(2)

/** The committed candidates' recipes: the knobs each was made with (novel/seg/tools/best.env, the ensemble's header). */
type Recipe = { name: string; knobs: Record<string, string> }
const recipes: { infer: Recipe[]; seg: Recipe[]; layer: Record<string, string>; ensemble: Record<string, string> } = {
  infer: [{ name: 'isnet540f', knobs: { MODEL: 'isnet', SIDE: '540', FLIP: '1' } }, { name: 'isnet720', knobs: { MODEL: 'isnet', SIDE: '720', FLIP: '0' } }],
  seg: [
    { name: 'h0s50', knobs: { PROPAGATE: '1', PROPAGATE_TOLERANCE: '8', CLOSE: '2', GROW_STILL: '1', HOLES: '0', SPECKS: '50', VOTE_Q: '0.5', VOTE: '0.4', GROW: '1' } },
    { name: 'h35s50', knobs: { PROPAGATE: '1', PROPAGATE_TOLERANCE: '8', CLOSE: '2', GROW_STILL: '1', HOLES: '600', HOLE_VOTE: '0.35', SPECKS: '50', VOTE_Q: '0.5', VOTE: '0.4', GROW: '1' } },
  ],
  layer: { CARVE: '1' },
  // framed/v/v20: final-k's knobs with the objects chosen by the segmenter's character share and the framed step at its
  // default votes of 0.2 (framed/v/final is the same at 0.3, which freed a drawing). final-k itself was made before the
  // small hole step took its scenery colour from the frame (the code at 18d8934).
  ensemble: { PROP_KIND: 'seg', SAM_THRESH: '-2', SAM_STRICT: '0', VOTE_WITH: `${shot}/novel/seg/w/h35s50,${shot}/novel/wildcard/final-carve`, HOLES: '100', RAMP_ALPHA: '0.3', OBJECTS: 'character', FRAMED: '1' },
}
const allStages = ['roi', 'infer', 'seg', 'evidence', 'crops', 'discover', 'layer', 'ensemble', 'compare']

const sha256 = (path: string) => createHash('sha256').update(readFileSync(path)).digest('hex')
const text = (command: string, args: string[]) => spawnSync(command, args, { encoding: 'utf8' }).stdout?.trim() ?? ''
const stamp = () => new Date().toISOString().replace(/[-:]/g, '').replace('T', '-').slice(0, 13)

/** The fresh tree: code, linked inputs and environments, copied SAM tools. */
const prepare = (root: string) => {
  if (existsSync(`${root}/run.json`)) throw new Error(`${root} already holds a run; give a fresh dir`)
  mkdirSync(`${root}/logs`, { recursive: true })
  const code = process.env.CODE ?? 'worktree'
  if (code === 'worktree') for (const path of ['src', 'tests', 'package.json', 'tsconfig.json']) cpSync(`${repo}${path}`, `${root}/${path}`, { recursive: true })
  else {
    const extract = spawnSync('bash', ['-c', `set -o pipefail; git -C "${repo}" archive --format=tar "${code}" src tests package.json tsconfig.json | tar -x -C "${root}"`], { encoding: 'utf8' })
    if (extract.status !== 0) throw new Error(`git archive ${code}: ${extract.stderr}`)
  }
  const data = `${root}/${shot}`
  mkdirSync(`${data}/novel/seg`, { recursive: true }); mkdirSync(`${data}/novel/wildcard/tools`, { recursive: true })
  for (const input of ['camera', 'motion', 'labeler-cache']) symlinkSync(`${committed}/${input}`, `${data}/${input}`)
  for (const env of ['novel/seg/env', 'novel/wildcard/env']) symlinkSync(`${committed}/${env}`, `${data}/${env}`)
  const tools = ['common.py', 'crops.py', 'discover_d2.py']
  for (const tool of tools) cpSync(`${root}/tests/reference/sam/${tool}`, `${data}/novel/wildcard/tools/${tool}`)
  // A driver still naming the repo's own work folder would write the committed results, not the fresh ones.
  for (const driver of ['tests/reference/novel-seg.ts', 'tests/reference/novel-seg-infer.ts', 'tests/reference/novel-wild.ts', 'tests/reference/ensemble-layer.ts', ...tools.map(t => `${shot}/novel/wildcard/tools/${t}`)])
    if (readFileSync(`${root}/${driver}`, 'utf8').includes(`${repo}work`)) throw new Error(`${driver} names ${repo}work, so it would not stay in the fresh tree`)
  const head = text('git', ['-C', repo, 'rev-parse', 'HEAD'])
  // Not trimmed: a status line starts with its two status columns, and trimming ate the first line's leading space.
  const changed = code === 'worktree' ? (spawnSync('git', ['-C', repo, 'status', '--porcelain', '--', 'src', 'tests'], { encoding: 'utf8' }).stdout ?? '').split('\n').filter(Boolean) : []
  return {
    code, head, changed,
    changedSha256: Object.fromEntries(changed.map(line => line.slice(3)).filter(path => existsSync(`${root}/${path}`) && !lstatSync(`${root}/${path}`).isDirectory()).map(path => [path, sha256(`${root}/${path}`)])),
    tools: Object.fromEntries(tools.map(t => [t, sha256(`${data}/novel/wildcard/tools/${t}`)])),
    inputs: { camera: sha256(`${committed}/camera/camera.json`), atlas: sha256(`${committed}/camera/atlas.json`), changes: sha256(`${committed}/motion/changes.bin`) },
    node: process.version,
    gpu: text('nvidia-smi', ['--query-gpu=name,driver_version', '--format=csv,noheader']),
  }
}

type Stage = { stage: string; command: string[]; knobs: Record<string, string>; exit: number | null; seconds: number }
/** Runs one command of a stage in the fresh tree, knobs on top of a clean environment, output to logs/<log>.log. */
const step = (root: string, stages: Stage[], stage: string, log: string, command: string[], knobs: Record<string, string> = {}) => {
  const base = Object.fromEntries(['PATH', 'HOME', 'USER', 'LANG', 'TZ', 'TMPDIR', 'XDG_RUNTIME_DIR', 'CUDA_VISIBLE_DEVICES'].filter(k => process.env[k] !== undefined).map(k => [k, process.env[k] as string]))
  // At most 6 CPU threads for the numerical libraries (a thread count moves no elementwise result).
  Object.assign(base, { OMP_NUM_THREADS: '6', MKL_NUM_THREADS: '6', OPENBLAS_NUM_THREADS: '6' })
  const fd = openSync(`${root}/logs/${log}.log`, 'w'), began = performance.now()
  console.log(`${stage}: ${Object.entries(knobs).map(([k, v]) => `${k}=${v} `).join('')}${command.join(' ')}`)
  const result = spawnSync(command[0], command.slice(1), { cwd: root, env: { ...base, PICTURES: `${root}/pictures`, ...knobs }, stdio: ['ignore', fd, fd] })
  closeSync(fd)
  const entry = { stage, command, knobs, exit: result.status, seconds: Math.round((performance.now() - began) / 100) / 10 }
  stages.push(entry)
  writeFileSync(`${root}/stages.json`, JSON.stringify(stages, null, 1))
  if (result.status !== 0) throw new Error(`${stage} (${log}) exited ${result.status}${result.error ? `: ${result.error.message}` : ''}, see ${root}/logs/${log}.log`)
  console.log(`  done in ${entry.seconds} s`)
}

const runAll = (root: string) => {
  const setup = prepare(root), stages: Stage[] = []
  const wanted = new Set((process.env.STAGES ?? allStages.join(',')).split(','))
  const reuse = process.env.REUSE === 'gpu'
  writeFileSync(`${root}/run.json`, JSON.stringify({ started: new Date().toISOString(), argv: process.argv.slice(1), reuse, stages: [...wanted], recipes, ...setup }, null, 1))
  const node = [process.execPath, '--import', 'tsx'], py = `${shot}/novel/wildcard/env/py`, data = `${root}/${shot}`
  if (wanted.has('roi')) step(root, stages, 'roi', 'roi', [...node, 'tests/reference/novel-seg.ts', 'roi'])
  if (wanted.has('infer') && reuse) for (const { name } of recipes.infer) symlinkSync(`${committed}/novel/seg/${name}`, `${data}/novel/seg/${name}`)
  else if (wanted.has('infer')) for (const { name, knobs } of recipes.infer)
    step(root, stages, 'infer', `infer-${name}`, [...node, 'tests/reference/novel-seg-infer.ts', name, '0', '116'], { ...knobs, GPU: '1', LD_LIBRARY_PATH: `${data}/novel/seg/env/cuda/lib:/run/opengl-driver/lib` })
  const soft = recipes.infer.map(r => `${shot}/novel/seg/${r.name}`).join(',')
  if (wanted.has('seg')) for (const { name, knobs } of recipes.seg) step(root, stages, 'seg', `seg-${name}`, [...node, 'tests/reference/novel-seg.ts', 'masks', soft, `${shot}/novel/seg/w/${name}`, '0', '116'], knobs)
  if (wanted.has('evidence')) step(root, stages, 'evidence', 'evidence', [...node, 'tests/reference/novel-wild.ts', 'evidence'])
  if (wanted.has('crops')) step(root, stages, 'crops', 'crops', [py, `${shot}/novel/wildcard/tools/crops.py`], { PAD: '100' })
  if (wanted.has('discover') && reuse) symlinkSync(`${committed}/novel/wildcard/d2`, `${data}/novel/wildcard/d2`)
  else if (wanted.has('discover')) step(root, stages, 'discover', 'discover-d2', [py, `${shot}/novel/wildcard/tools/discover_d2.py`, 'd2'])
  if (wanted.has('layer')) step(root, stages, 'layer', 'layer-final-carve', [...node, 'tests/reference/novel-wild.ts', 'layer', 'd2', 'final-carve', '0', '116'], recipes.layer)
  if (wanted.has('ensemble')) step(root, stages, 'ensemble', 'ensemble-framed-v20', [...node, 'tests/reference/ensemble-layer.ts', `${shot}/framed/v/v20`, '0', '116'], recipes.ensemble)
  if (wanted.has('compare')) compare(root)
}

type Row = { what: string; kind: string; files: number; identical: number; differ: number; missing: number; detail: string; frames?: Record<string, number> }
const list = (dir: string, pattern: RegExp) => existsSync(dir) ? readdirSync(dir).filter(f => pattern.test(f)).sort((a, b) => Number(a.match(/\d+/)?.[0] ?? 0) - Number(b.match(/\d+/)?.[0] ?? 0) || a.localeCompare(b)) : []
const same = (a: Buffer, b: Buffer) => a.length === b.length && a.equals(b)
/** JSON paths whose values differ, timings and command lines left out. */
const jsonDiff = (a: unknown, b: unknown, path = ''): string[] => {
  const skip = new Set(['seconds', 'peak_gpu_gb', 'peak_rss_gb', 'command'])
  if (typeof a !== 'object' || typeof b !== 'object' || a === null || b === null) return a === b ? [] : [`${path || '.'}: ${JSON.stringify(a)} against ${JSON.stringify(b)}`.slice(0, 200)]
  const keys = new Set([...Object.keys(a), ...Object.keys(b)])
  return [...keys].filter(k => !skip.has(k)).flatMap(k => jsonDiff((a as Record<string, unknown>)[k], (b as Record<string, unknown>)[k], `${path}.${k}`))
}

/** Every file of `pattern` in a fresh folder against the committed one of the same path, by `kind`. */
const compareFolder = (root: string, folder: string, pattern: RegExp, kind: 'bytes' | 'mask' | 'map' | 'logits' | 'json', label: string): Row => {
  const fresh = `${root}/${shot}/${folder}`, old = `${committed}/${folder}`
  const files = list(fresh, pattern), row: Row = { what: `${folder}/${label}`, kind, files: files.length, identical: 0, differ: 0, missing: 0, detail: '' }
  if (existsSync(fresh) && lstatSync(fresh).isSymbolicLink()) { row.detail = 'reused (linked from the committed folder)'; return row }
  if (!existsSync(fresh)) { row.missing = list(old, pattern).length; row.detail = 'not made'; return row }
  const notes: string[] = [], frames: Record<string, number> = {}
  let pixels = 0, added = 0, removed = 0, bytes = 0, largest = 0, values = 0, signs = 0, signs2 = 0
  for (const f of files) {
    if (!existsSync(`${old}/${f}`)) { row.missing++; continue }
    const a = readFileSync(`${fresh}/${f}`), b = readFileSync(`${old}/${f}`)
    if (same(a, b)) { row.identical++; continue }
    const changes = kind === 'json' ? jsonDiff(JSON.parse(a.toString()), JSON.parse(b.toString())) : []
    if (kind === 'json' && !changes.length) { row.identical++; notes.push(`${f}: equal but for timings and the command line`); continue }
    row.differ++
    if (kind === 'mask' && a.length === b.length) {
      let n = 0
      for (let i = 0; i < a.length; i++) if ((a[i] !== 0) !== (b[i] !== 0)) { n++; if (a[i]) added++; else removed++ }
      pixels += n; frames[f.match(/\d+/)?.[0] ?? f] = n
    } else if (kind === 'map' && a.length === b.length) {
      for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) { bytes++; largest = Math.max(largest, Math.abs(a[i] - b[i])) }
    } else if (kind === 'logits' && a.length === b.length) {
      const x = new Float16Array(a.buffer, a.byteOffset, a.length / 2), y = new Float16Array(b.buffer, b.byteOffset, b.length / 2)
      for (let i = 0; i < x.length; i++) if (x[i] !== y[i]) { values++; largest = Math.max(largest, Math.abs(x[i] - y[i])); if ((x[i] > 0) !== (y[i] > 0)) signs++; if ((x[i] > -2) !== (y[i] > -2)) signs2++ }
    } else if (kind === 'json') notes.push(`${f}: ${changes.slice(0, 6).join('; ')}`)
    else notes.push(`${f}: ${a.length} bytes against ${b.length}`)
  }
  row.missing += list(old, pattern).filter(f => !files.includes(f)).length
  if (kind === 'mask' && row.differ) { row.frames = frames; notes.unshift(`${pixels} pixels differ (${added} animated only in the fresh run, ${removed} only in the committed one), frames ${Object.entries(frames).map(([t, n]) => `${t}:${n}`).slice(0, 12).join(' ')}${Object.keys(frames).length > 12 ? ' ...' : ''}`) }
  if (kind === 'map' && row.differ) notes.unshift(`${bytes} bytes differ, by at most ${largest}`)
  if (kind === 'logits' && row.differ) notes.unshift(`${values} logits differ, by at most ${largest.toFixed(3)}; the side of 0 differs at ${signs}, the side of -2 at ${signs2}`)
  row.detail = notes.join(' | ')
  return row
}

const compare = (root: string) => {
  const crops = existsSync(`${root}/${shot}/novel/wildcard/crops.json`) ? JSON.parse(readFileSync(`${root}/${shot}/novel/wildcard/crops.json`, 'utf8')).crops.length : 0
  const rows: Row[] = [
    compareFolder(root, 'novel/seg', /^roi\.json$/, 'json', 'roi.json'),
    compareFolder(root, 'novel/seg', /^union-count\.bin$/, 'bytes', 'union-count.bin'),
    ...recipes.infer.map(r => compareFolder(root, `novel/seg/${r.name}`, /^f\d+\.(mean|max|seen)\.bin$/, 'map', 'f*.{mean,max,seen}.bin')),
    ...recipes.seg.flatMap(r => [compareFolder(root, `novel/seg/w/${r.name}`, /^f\d+\.mask\.bin$/, 'mask', 'f*.mask.bin'), compareFolder(root, `novel/seg/w/${r.name}`, /^knobs\.json$/, 'json', 'knobs.json')]),
    compareFolder(root, 'novel/wildcard', /^(schedule|ever|transient|transient-ever)\.bin$/, 'bytes', '{schedule,ever,transient,transient-ever}.bin'),
    compareFolder(root, 'novel/wildcard', /^(seeds|transient|crops)\.json$/, 'json', '{seeds,transient,crops}.json'),
    ...Array.from({ length: crops }, (_, c) => [
      compareFolder(root, `novel/wildcard/crop${c}/frames`, /^\d+\.jpg$/, 'bytes', '*.jpg'),
      compareFolder(root, `novel/wildcard/crop${c}`, /^valid\.npy$/, 'bytes', 'valid.npy'),
      compareFolder(root, `novel/wildcard/d2/crop${c}`, /^obj\d+\.f16$/, 'logits', 'obj*.f16'),
      compareFolder(root, `novel/wildcard/d2/crop${c}`, /^meta\.json$/, 'json', 'meta.json'),
    ]).flat(),
    compareFolder(root, 'novel/wildcard/final-carve', /^f\d+\.mask\.bin$/, 'mask', 'f*.mask.bin'),
    compareFolder(root, 'novel/wildcard/final-carve', /^run\.json$/, 'json', 'run.json'),
    compareFolder(root, 'framed/v/v20', /^f\d+\.mask\.bin$/, 'mask', 'f*.mask.bin'),
    compareFolder(root, 'framed/v/v20', /^knobs\.json$/, 'json', 'knobs.json'),
  ]
  const width = Math.max(...rows.map(r => r.what.length))
  console.log(`\n${'what'.padEnd(width)}  files  same  differ  missing  detail`)
  for (const r of rows) console.log(`${r.what.padEnd(width)}  ${String(r.files).padStart(5)}  ${String(r.identical).padStart(4)}  ${String(r.differ).padStart(6)}  ${String(r.missing).padStart(7)}  ${r.detail}`)
  const candidates = ['novel/seg/w/h0s50', 'novel/wildcard/final-carve', 'framed/v/v20']
  console.log('')
  for (const c of candidates) {
    const r = rows.find(row => row.what === `${c}/f*.mask.bin`)
    console.log(`${c}: ${!r || !r.files ? 'not made' : r.identical === r.files && !r.missing ? 'every mask byte for byte identical' : `${r.differ} of ${r.files} masks differ${r.missing ? `, ${r.missing} missing` : ''}`}`)
  }
  writeFileSync(`${root}/compare.json`, JSON.stringify({ compared: new Date().toISOString(), rows }, null, 1))
  // A reproduction that differs fails: masks, maps, logits and binaries must match (a JSON file may gain a knob later).
  const failing = rows.filter(r => r.kind !== 'json' && (r.differ || r.missing))
  if (failing.length) { console.log(`\nFAILED: ${failing.map(r => r.what).join(', ')}`); process.exitCode = 1 }
}

if (action === 'run') runAll(resolve(dirArgument ?? `${committed}/repro/run-${stamp()}`))
else if (action === 'compare' && dirArgument) compare(resolve(dirArgument))
else { console.error('usage: market-pan-masks.ts run [fresh dir] | compare <fresh dir>'); process.exit(1) }
