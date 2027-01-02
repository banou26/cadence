/// <reference types="node" />
import type { BrowserContext, Page } from 'playwright'
import type { Input, Output } from '../../src/stream/messages.ts'

import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { mkdtempSync, readdirSync, rmSync } from 'node:fs'
import { homedir, tmpdir } from 'node:os'
import { resolve } from 'node:path'
import { apply, inv3, mul } from '../../src/record/track.ts'
import { readScene } from '../../tools/scene.ts'
import { selectVideo } from '../../tools/select-video.ts'
import { hashesOf, spanOf, type Hashed } from '../../tools/stages-span.ts'

type Steps = [pair: number, dx: number, dy: number][]
type Scene = {
  id: string, sha256: string, start: number, end: number, mode: 'Keep' | 'Auto',
  outputs: number, held?: number | number[], buffer?: number, afterAuto?: boolean, reason?: string | RegExp,
  /** Only the second search, from each picture to the next, finds the camera move. */
  closer?: true,
  sourceOriginMs?: number,
  check?: { stage: string, hashes: string[], steps?: Steps } | { steps: Steps },
  cores?: [endMs: number, outputs: number, held?: number[]][],
}

// Original timestamps in ms. Only the test knows which shot to look for.
const cases: Scene[] = [
  { id: 'megami-stop', start: 194778, end: 199157, mode: 'Auto', outputs: 263, sourceOriginMs: 0,
    sha256: 'f4406ad9b15cf0d5ef83c8bd1cd47b13fc7300415db5754c615d0754c3256717',
    check: { steps: [[39, 0, -4.33], [40, 0, -1.48], [41, 0, 0], [43, 0, 0]] } },
  { id: 'rezero-return', start: 426927, end: 431848, mode: 'Auto', outputs: 295, closer: true, sourceOriginMs: 0,
    sha256: '91d17ac97d74a90fa76fe9c2a1b2ea663756e46dbaab8a2ef4e1d51e4da2450d',
    check: { steps: [[102, 0.03, 0.54], [103, -0.34, 0.98], [105, -0.84, 2.74], [107, -0.53, 2.95], [108, 0.65, 2.70]] } },
  { id: 'rezero-fade', start: 811270, end: 811936, mode: 'Auto', outputs: 40, sourceOriginMs: 0,
    sha256: 'eecf3bdbbc29f5e0361014557a381c8a56a27762878250d1d2e7b6109c3f45de',
    check: { steps: [[0, 7.63, 9.52], [1, 7.43, 9.40], [2, 2.42, 9.55], [10, 3.49, 12.46]] } },
  { id: 'megami-turn', start: 201785, end: 203620, mode: 'Auto', outputs: 110, sourceOriginMs: 0,
    held: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20, 22, 24, 25, 27, 30, 32, 50, 52, 55, 57, 60, 62, 65,
      67, 70, 72, 75, 77, 80, 82, 85, 87, 90, 92, 95, 97, 100, 102, 105, 107],
    sha256: 'd7667a96736a118be3ffbae1a9c9a1d54a3f8a488ab39e11d2b8191d627f1984',
    check: { steps: [[2, 2.54, -8.80], [7, -1.54, 1.74]] } },
  { id: 'wistoria-rest', start: 246872, end: 248623, mode: 'Auto', outputs: 105, sourceOriginMs: 0,
    sha256: 'feb95c7f73f7f1e0faa295fd1f8b332fbceba1f357ea98089aec2fa1f286d965',
    check: { steps: [[23, 0, 0], [24, 2.42, -2.03]] } },
  { id: 'note-rest', start: 495537, end: 500041, mode: 'Auto', outputs: 270, sourceOriginMs: 0,
    sha256: '65a5921ffc3ba8ea3b4029c1aa9ebfbff9c642a67e0c17bd391912553badd83f',
    check: { steps: [[104, 1.15, 1.70], [106, 0, 0]] } },
  { id: 'youjo-turn', start: 530322, end: 532323, mode: 'Auto', outputs: 120, sourceOriginMs: 0,
    sha256: '5cb93debba7b3c7a6940c43091cbfdf881c2b8be6cf6d6dda11ed6b4643b3b09',
    check: { steps: [[13, -0.44, -4.50], [15, 0.20, 2.09], [18, -0.07, -1.04]] } },
  { id: 'wistoria-turn', start: 262012, end: 267642, mode: 'Auto', outputs: 338, sourceOriginMs: 0,
    sha256: '671e58efacad78cc6bd80f4e2d46f2f99fc98d6bdf75629eccffb321ccb6d427',
    check: { steps: [[65, 0.87, 0.34], [66, 0.98, 0.01], [67, -0.01, -0.28], [85, -1.03, 1.51], [86, -1.19, 1.99], [87, -0.47, 0.54]] } },
  { id: 'slime-turn', start: 204037, end: 204621, mode: 'Auto', outputs: 35, sourceOriginMs: 0,
    sha256: 'fa866268e1942ca938f5a0d957d91c1434810a9c6a00ad92c4236c67ef903788',
    check: { steps: [[4, -0.13, -10.93], [5, -6.09, 1.96], [7, -0.69, -4.16]] } },
  { id: 'megami-tilt', start: 386261, end: 389764, mode: 'Auto', outputs: 210, sourceOriginMs: 0,
    sha256: 'a4d101eb590436fc65d2b2f4d7972a12de80f6008017286e97785079f6839a2b',
    check: { steps: [[10, 1.38, 8.07], [47, 0.11, 8.74], [51, 0.18, 7.46], [81, -0.5, 10.4]] } },
  { id: 'mushoku-step', start: 1273732, end: 1277486, mode: 'Auto', outputs: 225,
    held: [87, 88, 89, 90, 91, 92, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 109, 111, 112],
    sha256: '75296587af0d7d7b932bdbeb192034bdf20f08fa807880d4c8b4e9e2c155ffbf' },
  { id: 'tongari-start', start: 605397, end: 608150, mode: 'Auto', outputs: 165,
    held: [0, 1, 2, 4, 5, 6, 7, 9, 10, 11, 12, 14, 15, 16, 17, 19, 20, 21, 22, 24, 25, 26],
    sha256: '18358113d2179a2d8ec90395c95f503c85a29ff51a7808428d77e08fd2ae1ae8' },
  { id: 'youjo-end', start: 483817, end: 485861, mode: 'Auto', outputs: 123, held: [121, 122],
    sha256: '54289826184addc7a339c7e43489dc92a58eb225597bbc50d2f4cdb9fb1e94e1' },
  { id: 'note-still', start: 510885, end: 519394, mode: 'Auto', outputs: 510, held: [0, 1, 2],
    sha256: '65b06b345f74156b411ee72551f754976dc8a7560018ccbe8135af067a8335f3' },
  { id: 'note-zoom', start: 405614, end: 415457, mode: 'Auto', outputs: 590,
    sha256: 'a3d3a4df59976158c6c6664fe66d21cdccb6aeaf7a14509a88fcebf74518c08f',
    check: { steps: [[16, -2.79, 1.45], [118, -1.42, 5.25], [132, -1.32, -0.82], [166, -1.13, -0.16], [208, -0.93, -1.59]] } },
  { id: 'nia-camera', start: 78583, end: 88375, mode: 'Keep', outputs: 0, afterAuto: true,
    reason: 'stationary detail contradicts the camera motion',
    sha256: 'c989f6496ebec665194943c140d4c9c63496a7c7e0731c0f580f1818375ea17e' },
  { id: 'mushoku-cut', start: 225183, end: 230147, mode: 'Auto', outputs: 297, sourceOriginMs: 0,
    sha256: '45dfb1cd383e411e2b2474ec3a7aad9415e34cfd4ce5ede1d30d03148c781fae' },
  { id: 'log-handoff', start: 221096, end: 225809, mode: 'Auto', outputs: 282,
    held: [12, 14, 17, 22, 27, 29, 32, 34, 37, 39, 42, 44, 47, 52, 57, 59, 62, 64, 67, 69, 70, 71, 72, 74, 75, 76,
      77, 79, 80, 81, 82, 84, 85, 86, 87, 89, 90, 91, 92, 94, 95, 96, 97, 99, 100, 101, 102, 104, 105, 106, 107, 109,
      110, 111, 112, 114, 115, 116, 117, 119, 120, 121, 122, 124, 127, 142, 222],
    sha256: 'a8569f0f70917ef6b4970ee0b3ffd125de72fa3646e7629972dcad027f93af22' },
  { id: 'long-credits', start: 5005, end: 15933, mode: 'Auto', outputs: 655,
    cores: [[5005, 299], [10010, 300], [15933, 355]],
    sha256: '380dab784072839cd1a0f16b598459e332bfe0d20d5a9fb161e3b9846185be71' },
  { id: 'refine-repeat', start: 1042708, end: 1044085, mode: 'Auto', outputs: 83, held: [18, 19, 20, 22, 23, 24, 25, 27],
    sha256: '87aa12d508268a2d6af1070a91a4dab82e21e9fc25294bce3d80a66e1837211e',
    check: { steps: [[7, 25.96, -6.10], [8, 11.69, 12.50]], stage: 'pairs.refine', hashes: [
      '269bc3f1824d3cdc814be1009c89f49e622614bb475032801513835fd4b05877',
      '19f9a2b4b1ff1ffce1e3dee0a823ae5e9261927eb18807ae1edcb3c05c1fa7ff',
    ] } },
  { id: 'zoom-repeat', start: 1279238, end: 1284743, mode: 'Auto', outputs: 330,
    sha256: '3e40c733da2c2073cac0edae4492fa22f2ea0964ebb2f48b74cf56eb86025c1c',
    check: { stage: 'seeds.zoom', hashes: [
      '3c1214aa0c343d526ae75768d41b4834de42a8f839f9907ce18a2a6352a14adb',
      '4daf8c5fb32895ad8f2a20c82e9153fbc7cb36aed539826b0afe5e2cfb235921',
    ] } },
  { id: 'over-pan', start: 1003212, end: 1009176, mode: 'Auto', outputs: 357,
    sha256: '99bf2bfc380687947ea518ff0681e13c4bec12eb64ea31eebe79434c3ccf5b6b' },
  { id: 'over-holds', start: 1215132, end: 1222097, mode: 'Auto', outputs: 418, held: 98,
    sha256: 'ddacee5663016b057dd3a95bb3f3c23d343d853cdd163e13f0601ac6e25557c4' },
  { id: 'over-short', start: 336336, end: 338547, mode: 'Keep', outputs: 133, afterAuto: true,
    sha256: 'e65c79bdfda8b8f5960652da53b0a29030888abb0b74e2575551fa43582d77ec' },
  { id: 'over-brief', start: 355063, end: 358525, mode: 'Keep', outputs: 0, afterAuto: true,
    reason: 'stationary detail contradicts the camera motion',
    sha256: 'd34b6121cee5be4b32a5fd8c7668a0a90fe316240354ce502adb44878df9699d' },
  { id: 'over-late', start: 1284034, end: 1289540, mode: 'Keep', outputs: 330,
    sha256: '7076f07527514741d0f867173c95d754e82ab0c3d978e7ce92582f5009332eca' },
  { id: 'over-long', start: 986820, end: 999249, mode: 'Keep', outputs: 745,
    sha256: '2497b256698567181739aa31781e2a28caf3d94d326015532d2219e07f8027b1' },
  { id: 'over-buffer', start: 558517, end: 563480, mode: 'Keep', outputs: 297, buffer: 500,
    sha256: '3938e476da604d8d80874d6756a6c0a9fa2986413d3a8585c2c68409ddda16ee' },
  { id: 'over-resume', start: 1138430, end: 1152903, mode: 'Auto', outputs: 867,
    sha256: '59352cc652d220cbce7535626b13f968edc0a626ead73438ba1f86fa4e37ab12' },
  { id: 'yanineko-pan', start: 261553, end: 264306, mode: 'Auto', outputs: 165,
    sha256: 'ade10345cf5976f621e43c9ab05792383af415c25e3d557b93b26a4841860f69' },
  { id: 'youjo-detail', start: 1369411, end: 1372623, mode: 'Auto', outputs: 192,
    sha256: 'd89af1ec52f052eb46c8dbb4a6786520412b83bf380c047c2d137320241191f7' },
  { id: 'tongari-detail', start: 986486, end: 990741, mode: 'Auto', outputs: 255,
    sha256: '5355b38d600769876663e2920df700c3be740eb628861ec564cd9844c9127684' },
  { id: 'rezero-speck', start: 861403, end: 863614, mode: 'Auto', outputs: 132,
    sha256: '24a8aaa66a91ce7f18b28afd2f85eb1038844e9af673345a250d977da8445807' },
  { id: 'over-credits', start: 76827, end: 79037, mode: 'Auto', outputs: 133,
    held: [0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 27],
    sha256: 'b195a384451f0f2c46390eb75505c9ee4c59cc437c6b2e0a50103936c175da49' },
  { id: 'rezero-pan', start: 908867, end: 910035, mode: 'Auto', outputs: 70,
    held: [0, 1, 2, 4, 5, 6, 7, 9, 10, 11, 12, 14, 15, 16, 17, 19, 21],
    sha256: '77a766f4d463d4321b954f9cf1a1446e981a534f4a878138b258f0006a976519' },
  { id: 'slime-ease', start: 301635, end: 307891, mode: 'Auto', outputs: 375, closer: true,
    sha256: 'e312465f2cb9d62d0c34ec81265d9a3223f770225fdfb2bcd67350669416134d' },
  { id: 'rezero-sway', start: 377794, end: 382758, mode: 'Auto', outputs: 298, closer: true,
    sha256: 'c7120a05611812d8bb448828fd5b52b9bb8c790897bbe1e1f3f9c087730dc13d',
    check: { steps: [[68, 16.17, 9.92], [69, 13.32, 10.89], [70, 12.12, 10.66], [71, 11.05, 7.91]] } },
]

/** On a machine full of other work the film can play slower. Every deadline then has more real time, and the same pictures
 * still have to come at the same times of the film. */
export const SPEED = Number(process.env.CADENCE_SPEED ?? 1)

/** Check which Cadence asset the installed player used across all of its seeks. */
export const installedEngine = (paths: readonly string[] | undefined, files: ReadonlySet<string>) => {
  const asset = paths?.[0]
  assert(asset && new Set(paths).size === 1 && files.has(asset), 'Expected one Cadence worker URL across all runs')
  assert.match(asset, /\/(?:reference-)?worker-.*\.js$/)
  return asset.includes('/reference-worker-') ? 'reference' : 'fast'
}

/** Select suites for an installed player. An empty list runs every default case, undefined skips that suite. */
export const installedChecks = (args: string[]) => {
  const only = args[0]?.startsWith('--') ? args[0] : undefined
  if (only && !['--player', '--sizes', '--scenes'].includes(only)) throw new Error('Unknown check ' + only)
  const [root, clip, engine = 'chromium', ...ids] = args.slice(only ? 1 : 0)
  if (!root || !clip) throw new Error('Pass the built example directory and ' + (only === '--scenes' ? 'the private scene directory.' : 'the synthetic live.mkv from clip.py.'))
  if (engine !== 'chromium' && engine !== 'webkit') throw new Error('Choose chromium or webkit.')
  if (only === '--player' && ids.length) throw new Error('The player check takes no case IDs.')
  return {
    root, clip, engine, player: !only || only === '--player',
    sizes: only === '--sizes' ? ids : only ? undefined : [],
    scenes: !only || only === '--scenes' ? ids : undefined,
  }
}

declare global {
  interface Window {
    scenePlans?: Extract<Output, { type: 'plans' }>
    sceneError?: string
    sceneTrace?: Hashed
    scenePictures: { from: number, to: number, at: number, received: number, shown?: number }[]
    sceneImages: WeakMap<ImageBitmap, Window['scenePictures'][number]>
    panSamples: number[][]
  }
}

/** A capture only protects playback once a case actually replays it. Ignore unrelated files. */
export const checkArchive = (ids: string[], files: string[]) => {
  const clips = new Set(files.filter((file) => /\.mkv$/i.test(file)))
  const seen = new Set<string>()
  const missing = []
  for (const id of ids) {
    assert(!seen.has(id), 'Duplicate scene ' + id)
    seen.add(id)
    if (!clips.delete(id + '.mkv')) missing.push(id + '.mkv')
  }
  const problems = []
  if (missing.length) problems.push('Missing clips ' + missing.join(', '))
  if (clips.size) problems.push('Unregistered clips ' + [...clips].join(', '))
  assert(!problems.length, problems.join('\n'))
}

const casesFor = (directory: string, ids: string[]) => {
  if (!ids.length) {
    checkArchive(cases.map((s) => s.id), readdirSync(directory))
    return cases
  }
  for (const id of ids) assert(cases.some((s) => s.id === id), 'Unknown scene ' + id)
  return cases.filter((s) => ids.includes(s.id))
}

const clipFor = (file: string, scene: Scene) => {
  const clip = readScene(file)
  assert.equal(clip.sha256, scene.sha256, scene.id + ' has an unexpected source name, timestamps or video packets')
  assert(scene.start >= clip.from && scene.start < scene.end && scene.end <= clip.to, scene.id + ' is outside the clip')
  return clip
}

/** A clip starting on an odd drawing swaps the two- and three-picture slots.
 * Model a seek into the source, expressing its first video timestamp on the clip's clock. */
export const sourceTimeline = (fromMs: number, originMs?: number) => {
  if (originMs === undefined || fromMs === originMs) return
  assert(Number.isFinite(originMs) && originMs < fromMs, 'Invalid source origin')
  const from = (fromMs - originMs) / 1000
  return { from, zero: -from }
}

/** Check one complete shot or one named core. Only the clip clock can differ from the worker by a millisecond.
 * Within a single report every section boundary and its corresponding plan must agree exactly. */
export const sceneDecision = ({ decisions, plans }: Pick<Extract<Output, { type: 'plans' }>, 'decisions' | 'plans'>,
  start: number, end: number, piece?: number) => {
  const byStart = (a: { start: number }, b: { start: number }) => a.start - b.start
  const parts = decisions.filter(d => d.end > start + 0.002 && d.start < end - 0.002).sort(byStart)
  const first = parts[0], last = parts.at(-1)
  assert(first && last && Math.abs(first.start - start) < 0.002 && Math.abs(last.end - end) < 0.002,
    'Missing complete shot ' + JSON.stringify(decisions))
  const overlaps = (d: { start: number, end: number }) => {
    assert(Number.isFinite(d.start) && Number.isFinite(d.end) && d.start < d.end, 'Invalid interval ' + JSON.stringify(d))
    return d.end > first.start && d.start < last.end
  }
  assert.equal(decisions.filter(overlaps).length, parts.length, 'Unexpected overlapping decisions')
  if (piece !== undefined) assert.equal(parts.length, 1, 'Expected one section')
  for (const [i, d] of parts.entries()) {
    if (i) assert.equal(d.start, parts[i - 1]!.end, 'Gap or overlap between sections')
    if (parts.length > 1 || d.piece !== undefined || piece !== undefined) assert.equal(d.piece, piece ?? i, 'Unexpected section number')
    assert.equal(d.converted, first.converted, 'Mixed piece verdicts ' + JSON.stringify(parts))
    assert.notEqual(d.reason, 'checking buffered pictures', 'Pending decision')
  }
  const selected = plans.filter(overlaps).sort(byStart)
  assert.equal(selected.length, first.converted ? parts.length : 0, 'Unexpected plan count ' + JSON.stringify(selected))
  let outputs = 0
  const heldOutputs: number[] = []
  for (const [i, p] of selected.entries()) {
    const d = parts[i]!
    assert(p.start === d.start && p.end === d.end && p.piece === d.piece, 'Mismatched plan ' + JSON.stringify(p))
    assert(Number.isSafeInteger(p.outputs) && p.outputs > 0 && Number.isSafeInteger(outputs + p.outputs), 'Invalid output count')
    let previous = -1
    for (const k of p.heldOutputs) {
      assert(Number.isInteger(k) && k > previous && k < p.outputs, 'Invalid held output ' + k)
      heldOutputs.push(outputs + k)
      previous = k
    }
    outputs += p.outputs
  }
  const shot = { ...first, end: last.end }
  const plan = selected[0] && { ...selected[0], end: last.end, outputs, heldOutputs }
  return { shot, plan }
}

/** Check delivery and visible intervals separately from the plan the worker announced.
 * Clip boundaries and the player's remuxed timestamps can differ by a millisecond.
 * Opening holds must use the video element. Start the entry allowance at the first eligible output. */
export const checkPlayback = (start: number, end: number, outputs: number, joined: boolean,
  visible: number[][], pictures: Window['scenePictures'], running = false, held: readonly number[] = []) => {
  const during = pictures.filter((p) => p.to > start + 0.002 && p.from < end - 0.002)
  if (!outputs) assert.equal(during.length, 0, 'Worker sent pictures for a shot that should stay original')
  if (visible.length !== (outputs ? 1 : 0)) {
    const gaps = visible.slice(0, -1).map(([, until]) => {
      const previous = during.findLast((p) => p.at <= until!)
      const next = during.find((p) => p.at > until!)
      return { until, availableThrough: previous?.to, nextAt: next?.at,
        waitMs: next && previous && Math.round(next.received - previous.received) }
    })
    assert.fail('Unexpected overlay intervals ' + JSON.stringify({ visible, delivered: during.length, gaps }))
  }
  if (!outputs) return
  const [first, last = end] = visible[0]!
  const entered = during.find((p) => p.shown !== undefined)?.shown
  let opening = 0
  while (held[opening] === opening) opening++
  const enterBy = start + opening * (end - start) / outputs + 0.5
  if (first! > enterBy || entered === undefined || entered > enterBy || last < end - 0.15) {
    const late = during.filter((p) => p.at > p.to)
    const waits = during.slice(1).map((p, i) => ({ at: p.at, ms: Math.round(p.received - during[i]!.received) }))
    const slowest = waits.sort((a, b) => b.ms - a.ms).slice(0, 3)
    assert.fail('Incomplete pan ' + JSON.stringify({ visible, entered, delivered: during.length, late: late.length,
      first: during[0], last: during.at(-1), slowest }))
  }
  if (!joined) return
  assert(running || first! >= start - 0.05, 'Overlay began in the refused part of the shot')
  assert.equal(during.length, outputs, `Worker delivered ${during.length} of ${outputs} pictures across the join`)
  let through = start
  for (const p of during) {
    assert(p.from <= through + 0.002 && p.to > through, 'Delivery gap or duplicate at ' + through)
    through = p.to
  }
  assert(Math.abs(through - end) <= 0.002, 'Incomplete final section')
}

if (import.meta.main) {
  const dir = process.env.CADENCE_CLIPS ?? resolve(homedir(), '.local/share/cadence/regressions')
  const ids = process.argv.slice(2)
  for (const scene of casesFor(dir, ids)) {
    const { id, title, from, to, frames } = clipFor(resolve(dir, scene.id + '.mkv'), scene)
    console.log(`${id}\t${from}..${to} ms\t${frames} frames\t${JSON.stringify(title)}`)
  }
}

/** The synthetic camera in clip.py advances 6 of 1920 columns per drawing.
 * At 800 columns the next in-between advances one, and 40 drawings advance 100. */
export const checkPan = (samples: number[][]) => {
  assert.equal(samples.length, 3, 'Missing pictures for the synthetic pan')
  for (const shift of [1, 100]) {
    const a = samples[0]!, b = samples[shift === 1 ? 1 : 2]!
    const error = (distance: number) => {
      let sum = 0
      for (let y = 0; y < 18; y++) for (let x = 4; x < 695; x++) {
        const i = 800 * y + x
        sum += Math.abs(a[i + distance]! - b[i]!)
      }
      return sum
    }
    const expected = error(shift)
    const other = Math.min(error(0), error(shift - 1), error(shift + 1))
    assert(expected < other * 0.8, `Incorrect pan distance or blank picture at ${shift} columns (residuals ${expected}, ${other})`)
  }
}

// A wrong path can pass every colour check, which uses that same path.
const checkSteps = (trace: Hashed, at: number, steps: Steps) => {
  const span = spanOf(trace, at, 0)
  assert(span && 'from' in span)
  const read = (name: string) => {
    const stage = trace.stages.find((s) => s.run === span.run && s.seq >= span.from && s.seq <= span.to && s.stage === name)
    assert(stage, 'Missing ' + name)
    return JSON.parse(stage.text, (_, v) => v?.$n === '-0' ? 0 : v)
  }
  const { matrices } = read('tracks').tracks[read('plan').lead] as { matrices: number[] }
  const frame = (q: number) => matrices.slice(9 * q, 9 * q + 9)
  for (const [q, dx, dy] of steps) {
    const [x, y] = apply(mul(frame(q + 1), inv3(frame(q))), [960, 540])
    assert(Math.hypot(x - 960 - dx, y - 540 - dy) < 1, 'Wrong camera step at pair ' + q + ': ' + [x - 960, y - 540])
  }
}

/** Observe the installed worker from its first message. Only the example's own files may be requested. */
export const observePlayback = async (page: Page, origin: string,
  { trace = false, raster, timeline }: { trace?: boolean, raster?: readonly [number, number], timeline?: ReturnType<typeof sourceTimeline> } = {}) => {
  const errors: string[] = []
  page.on('pageerror', (e) => errors.push(e.message))
  await page.route('**/*', (route) => {
    const url = new URL(route.request().url())
    if (url.origin === origin && route.request().method() === 'GET') return route.continue()
    errors.push('Unexpected request to ' + url.pathname)
    return route.abort()
  })
  await page.addInitScript(({ trace, sample, timeline }) => {
    window.scenePictures = []
    window.panSamples = []
    window.sceneImages = new WeakMap()
    window.Worker = new Proxy(Worker, {
      construct(target, args: ConstructorParameters<typeof Worker>) {
        const worker = new target(...args)
        if (args[1]?.name === 'Cadence') {
          if (timeline) {
            const post = worker.postMessage.bind(worker)
            worker.postMessage = (message: Input, options?: Transferable[] | StructuredSerializeOptions) => {
              if (message.type === 'start') {
                worker.postMessage = post
                message = { ...message, ...timeline }
              }
              post(message, Array.isArray(options) ? { transfer: options } : options)
            }
          }
          const kept: Hashed | undefined = trace ? { stages: [], plans: null } : undefined
          if (kept) worker.postMessage({ type: 'diagnostic-stages', on: true })
          worker.addEventListener('message', ({ data }: MessageEvent<Output>) => {
            if (data.type === 'picture') {
              const at = document.querySelector('video')!.currentTime
              const picture = { from: data.from, to: data.to, at, received: performance.now() }
              window.sceneImages.set(data.image, picture)
              window.scenePictures.push(picture)
              if (sample && (window.panSamples.length === 1 ||
                (data.join.pts !== null && [78, 118].includes(Math.round(data.join.pts * 24000 / 1001))))) {
                const c = new OffscreenCanvas(800, 18).getContext('2d', { willReadFrequently: true })!
                if (sample === 'portrait') {
                  c.translate(0, 18)
                  c.rotate(-Math.PI / 2)
                  c.drawImage(data.image, 0, 0, 18, 800)
                } else c.drawImage(data.image, 0, 0, 800, 18)
                window.panSamples.push(Array.from(c.getImageData(0, 0, 800, 18).data.filter((_, i) => i % 4 === 1)))
              }
            }
            if (data.type === 'original') window.sceneError = data.reason
            if (kept && data.type === 'diagnostic-stage') {
              const { seq, stage, text, hash } = data
              kept.stages.push({ run: 1, seq, stage, hash, text: ['shot', 'decision', 'tracks', 'plan'].includes(stage) ? text : '' })
            }
            if (data.type === 'plans') {
              window.scenePlans = data
              if (kept) {
                kept.plans = { run: 1, decisions: [...data.decisions] }
                window.sceneTrace = kept
              }
            }
          })
        }
        return worker
      },
    })
  }, { trace, sample: raster && (raster[1] > raster[0] ? 'portrait' : 'landscape'), timeline })
  return errors
}

/** Check the selected interval in the installed player. Synthetic inputs start at zero.
 * Archived inputs use the saved timestamp of their first video picture. */
export const replay = async (page: Page, origin: string, file: string, scene: Omit<Scene, 'sha256'>,
  clip: { from: number }, raster?: readonly [number, number]) => {
  const start = (scene.start - clip.from) / 1000, end = (scene.end - clip.from) / 1000
  const errors = await observePlayback(page, origin, {
    trace: !!scene.check, raster, timeline: sourceTimeline(clip.from, scene.sourceOriginMs),
  })
  await page.goto(origin)
  await selectVideo(page, file)
  await page.waitForFunction(() => (document.querySelector('video')?.readyState ?? 0) >= 2)
  const video = page.locator('video').first()
  await video.evaluate((v: HTMLVideoElement, speed) => { v.muted = true; v.pause(); v.playbackRate = speed }, SPEED)
  if (scene.buffer) {
    const advanced = page.locator('details.advanced')
    await advanced.locator('summary').click()
    await advanced.getByRole('slider', { name: 'Playback buffer' }).fill(String(scene.buffer))
  }
  const decision = async (revision: number, a = start, b = end, piece?: number) => {
    await page.waitForFunction(({ a, b, at, revision, closer }) => {
      const p = window.scenePlans
      if (window.sceneError) return true
      if (p?.revision !== revision) return false
      const done = (d: { reason: string, converted: boolean }) => d.reason !== 'checking buffered pictures' && (d.converted || !closer)
      const exact = p.decisions.find((d) => Math.abs(d.start - a) < 0.002 && Math.abs(d.end - b) < 0.002 && done(d))
      if (exact) return true
      const span = p.decisions.filter((d) => d.end > a + 0.002 && d.start < b - 0.002 && done(d))
        .sort((x, y) => x.start - y.start)
      if (!span.length || Math.abs(span[0]!.start - a) >= 0.002 || Math.abs(span.at(-1)!.end - b) >= 0.002) return false
      for (let i = 1; i < span.length; i++) if (Math.abs(span[i]!.start - span[i - 1]!.end) >= 0.002) return false
      return span.some((d) => d.start <= at && at < d.end)
    }, { a, b, at: (a + b) / 2, revision, closer: scene.closer }, { timeout: 90_000 })
    const { plans, error } = await page.evaluate(() => ({ plans: window.scenePlans, error: window.sceneError }))
    assert(!error && plans, error ?? 'No worker decisions')
    assert.equal(plans.revision, revision, 'Unexpected selection revision')
    return sceneDecision(plans, a, b, piece)
  }
  // Include switching on an already checked shot, where a deferred motion can otherwise return.
  if (scene.afterAuto) {
    const auto = await decision(0)
    assert(!auto.shot.converted && !auto.plan, 'Auto should keep the original')
  }
  if (scene.mode === 'Keep') await page.getByRole('button', { name: 'Keep', exact: true }).click()
  let reason = 'long shot'
  if (scene.cores) {
    const parts = scene.cores
    const verify = async (revision: number, enabled: boolean) => {
      let outputs = 0
      // Wait for the final decision first. Only then are both sides of each join known.
      for (let i = parts.length - 1; i >= 0; i--) {
        const [to, count, held = []] = parts[i]!
        const from = i ? parts[i - 1]![0] : clip.from
        const { shot, plan } = await decision(revision, (from - clip.from) / 1000, (to - clip.from) / 1000, i)
        assert.equal(shot.converted, enabled && count > 0, JSON.stringify(shot))
        assert.equal(plan?.outputs ?? 0, enabled ? count : 0)
        if (plan) {
          assert.deepEqual(plan.heldOutputs, held)
          if (from >= scene.start) outputs += plan.outputs
        }
      }
      assert.equal(outputs, enabled ? scene.outputs : 0)
    }
    await verify(0, true)
    const advanced = page.locator('details.advanced')
    await advanced.locator('summary').click()
    const toggle = advanced.getByRole('checkbox', { name: 'Analyze long shots in sections' })
    await toggle.uncheck()
    await verify(1, false)
    await toggle.check()
    await verify(2, true)
  } else {
    const { shot, plan } = await decision(scene.mode === 'Keep' ? 1 : 0)
    reason = shot.reason
    assert.equal(shot.converted, scene.outputs > 0, JSON.stringify(shot))
    assert.equal(plan?.outputs ?? 0, scene.outputs)
    if (Array.isArray(scene.held)) assert.deepEqual(plan?.heldOutputs, scene.held)
    else assert.equal(plan?.heldOutputs.length ?? 0, scene.held ?? 0)
    if (scene.reason instanceof RegExp) assert.match(shot.reason, scene.reason)
    else if (scene.reason) assert.equal(shot.reason, scene.reason)
    if (scene.check) {
      // Hashes arrive asynchronously. Wait for the complete range belonging to this shot and this worker.
      const at = (start + end) / 2
      await page.waitForFunction(`window.sceneTrace && (${String(spanOf)})(window.sceneTrace, ${at}, 0)?.to`, null, { timeout: 10_000 })
      const trace = await page.evaluate(() => window.sceneTrace!)
      if (scene.check.steps) checkSteps(trace, at, scene.check.steps)
      if ('stage' in scene.check) assert.deepEqual(hashesOf(trace, at, scene.check.stage), scene.check.hashes, scene.check.stage + ' changed')
    }
  }

  const visible = await video.evaluate(async (v: HTMLVideoElement, { start, end, speed }) => {
    const layer = document.querySelector<HTMLCanvasElement>('canvas[data-video-layer]')!
    // Visibility alone cannot identify the first picture after a cut between two pans.
    const context = layer.getContext('bitmaprenderer')!
    const transfer = context.transferFromImageBitmap.bind(context)
    context.transferFromImageBitmap = (image) => {
      transfer(image)
      const picture = image && window.sceneImages.get(image)
      if (picture) picture.shown = v.currentTime
    }
    const spans: number[][] = []
    const observe = () => {
      const t = v.currentTime
      if (layer.hidden) {
        if (spans.at(-1)?.length === 1) spans.at(-1)!.push(t)
      } else if (spans.at(-1)?.length !== 1) spans.push([t])
    }
    const watch = new MutationObserver(observe)
    watch.observe(layer, { attributes: true, attributeFilter: ['hidden'] })
    try {
      await v.play()
      observe()
      await new Promise<void>((done, fail) => {
        const timer = setTimeout(() => fail(new Error('Playback stalled')), 45_000 / speed)
        const check = () => {
          if (v.error) fail(new Error(v.error.message))
          else if (v.currentTime >= end) done()
          else if (v.ended) fail(new Error('Clip ended early'))
          else return requestAnimationFrame(check)
          clearTimeout(timer)
        }
        check()
      })
    } finally { watch.disconnect() }
    return spans.filter(([a, b = end]) => a! < end - 0.05 && b > start + 0.05)
  }, { start, end, speed: SPEED })
  assert.equal(await page.evaluate(() => window.sceneError), undefined)
  const running = scene.cores?.some(([to, count]) => to === scene.start && count > 0)
  checkPlayback(start, end, scene.outputs, !!scene.cores || !!raster, visible, await page.evaluate(() => window.scenePictures),
    running, Array.isArray(scene.held) ? scene.held : [])
  if (raster) {
    checkPan(await page.evaluate(() => window.panSamples))
    const sizes = await video.evaluate((v: HTMLVideoElement) => {
      const layer = document.querySelector<HTMLCanvasElement>('canvas[data-video-layer]')!
      return { overlay: [layer.width, layer.height], aspect: v.videoWidth / v.videoHeight }
    })
    assert.deepEqual(sizes.overlay, raster)
    assert(Math.abs(sizes.aspect - raster[0] / raster[1]) < 0.002, 'Overlay would stretch the video')
  }
  assert.deepEqual(errors, [])
  console.log(scene.id, scene.afterAuto ? 'Auto to Keep' : scene.mode, reason, scene.outputs, 'outputs, overlay intervals', visible)
}

// The SD encode gives a different motion estimate despite showing the same drawings.
// Generate it from the verified clip so the archive needs only one copy of this shot.
const replayAnamorphic = async (page: Page, origin: string, file: string, scene: Scene, clip: { from: number }) => {
  const directory = mkdtempSync(resolve(tmpdir(), 'cadence-anamorphic-'))
  try {
    const output = resolve(directory, 'short.mkv')
    execFileSync('ffmpeg', [
      '-v', 'error', '-nostdin', '-threads', '2', '-i', file, '-map', '0:v:0', '-map_metadata', '-1', '-filter_threads', '1',
      '-vf', 'scale=720:480:flags=lanczos:in_color_matrix=bt709:out_color_matrix=bt601,setsar=32/27',
      '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '18', '-threads', '2', '-pix_fmt', 'yuv420p', '-g', '24', '-bf', '3',
      '-color_range', 'tv', '-colorspace', 'smpte170m', '-color_trc', 'smpte170m', '-color_primaries', 'smpte170m', output,
    ], { timeout: 60_000 })
    // Different encoder versions can rule out the motion earlier. All must deliver zero pictures.
    await replay(page, origin, output, { ...scene, id: scene.id + '-sd', afterAuto: true, reason: undefined }, clip)
  } finally { rmSync(directory, { recursive: true, force: true }) }
}

/** Replay real reports serially in the installed example. A requested case can never silently skip. */
export const checkScenes = async (context: Pick<BrowserContext, 'newPage'>, origin: string, directory: string, ids: string[]) => {
  for (const scene of casesFor(directory, ids)) {
    const variants: ('direct' | 'switch' | 'anamorphic')[] = ['direct']
    if (scene.afterAuto) variants.push('switch')
    if (scene.id === 'nia-camera') variants.push('anamorphic')
    for (const variant of variants) {
      const page = await context.newPage()
      try {
        const file = resolve(directory, scene.id + '.mkv')
        const clip = clipFor(file, scene)
        if (variant === 'anamorphic') await replayAnamorphic(page, origin, file, scene, clip)
        else await replay(page, origin, file, { ...scene, afterAuto: variant === 'switch' }, clip)
      } catch (error) {
        throw new Error(scene.id + ' ' + variant + ' failed', { cause: error })
      } finally { await page.close() }
    }
  }
}
