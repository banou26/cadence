// Optional frozen-market diagnostic: node --import tsx tests/regional-switch-causes.ts
import assert from 'node:assert/strict'
import { execFile, spawn } from 'node:child_process'
import { createHash } from 'node:crypto'
import { readFile, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { promisify } from 'node:util'
import { CV_8UC3, INTER_AREA, Mat, initOpenCV, matFromArray, resize } from '@banou/opencv-wasm'
import { groupMotionHistories } from '../src/motion-groups.ts'
import { analyzeMotionPair, analyzeRegionalTimingFrame, type RegionalObservation, type RegionalSupportPair, type RegionalTracks } from '../src/regions.ts'
import { measureDrawingEvent } from '../src/timing.ts'
import type { MotionGrid } from '../src/regional-types.ts'
import type { AnalysisFrame } from '../src/types.ts'

type Snapshot = { source: string; decode: string; width: number; height: number; frameCount: number;
  tracks: RegionalTracks; grids: { frame: number; grids: MotionGrid[] }[] }
const root = fileURLToPath(new URL('../', import.meta.url)), output = join(root, 'test/out/layers-market-pan/diagnostics')
const input = join(output, 'regional-identity-audit.json')
const hash = (value: string | Uint8Array) => createHash('sha256').update(value).digest('hex')
if (process.argv.length > 2) throw new Error('Expected: node --import tsx tests/regional-switch-causes.ts')
const encoded = await readFile(input).catch(cause => { throw new Error(`Optional frozen market snapshot unavailable: ${input}`, { cause }) })
const snapshot = JSON.parse(encoded.toString()) as Snapshot, { tracks, width, height } = snapshot
// Reproduce the rejected experiment whose remaining switches this probe investigates.
const tracksHash = hash(JSON.stringify(tracks)), grouped = groupMotionHistories(tracks, { proximityWeight: .25 })
const labels = new Map(grouped.families.flatMap(group => group.regionIds.map(id => [id, group.id] as const)))
const characterIds = new Set([2, 3, 4, 5, 6, 7, 8, 9, 13])
const observations = tracks.frames.map(frame => new Map(frame.observations.map(observation => [observation.id, observation])))
const fine = snapshot.grids.map(pair => pair.grids.reduce((a, b) => a.cellSize < b.cellSize ? a : b))
const pair = (frame: number): RegionalSupportPair => ({ frame, flow: { width, height }, grids: [fine[frame]] })
const transitions = new Map<string, { a: number; b: number; samples: { frame: number; cell: number; target: number; from: number; to: number }[] }>()
const rawTransitions = new Map<string, number>()
for (let frame = 0; frame < tracks.frames.length - 1; frame++) {
  const targetOwners = new Map(tracks.frames[frame + 1].observations.flatMap(observation => observation.cells.map(cell => [cell, observation.id] as const)))
  for (const one of tracks.frames[frame].observations) if (characterIds.has(one.id)) for (const cell of one.cells) {
    const geometry = fine[frame].cells[cell], x = geometry.x + geometry.width / 2 + one.dx, y = geometry.y + geometry.height / 2 + one.dy
    if (x < 0 || y < 0 || x >= width || y >= height) continue
    const target = Math.floor(y / tracks.cellSize) * fine[frame].columns + Math.floor(x / tracks.cellSize), other = targetOwners.get(target)
    if (other === undefined || !characterIds.has(other)) continue
    const [a, b] = [one.id, other].sort((a, b) => a - b), key = `${a}:${b}`
    if (a !== b) rawTransitions.set(key, (rawTransitions.get(key) ?? 0) + 1)
    if (labels.get(one.id) === labels.get(other)) continue
    const item = transitions.get(key) ?? { a, b, samples: [] }
    item.samples.push({ frame, cell, target, from: one.id, to: other }); transitions.set(key, item)
  }
}
const ordered = [...transitions.values()].sort((a, b) => b.samples.length - a.samples.length)
const blockingPairs = new Map<string, typeof grouped.comparisons[number]>()
const boundaries = ordered.map(boundary => {
  const one = grouped.families.find(group => group.regionIds.includes(boundary.a))!, other = grouped.families.find(group => group.regionIds.includes(boundary.b))!
  const blockers = grouped.comparisons.filter(comparison => comparison.status !== 'compatible'
    && ((one.regionIds.includes(comparison.a) && other.regionIds.includes(comparison.b)) || (one.regionIds.includes(comparison.b) && other.regionIds.includes(comparison.a))))
  for (const comparison of blockers) blockingPairs.set(`${comparison.a}:${comparison.b}`, comparison)
  return { ...boundary, count: boundary.samples.length, blockers }
})
// Exhaust this tiny nine-region control to bound what ordering alone can repair.
// This proxy-optimal partition is not an inferred object partition or a proposed output.
const ids = [...characterIds], count = 1 << ids.length, compatible = new Set(grouped.comparisons
  .filter(comparison => comparison.status === 'compatible').map(comparison => `${comparison.a}:${comparison.b}`))
const best = new Int32Array(count), pick = new Int32Array(count)
for (let mask = 1; mask < count; mask++) {
  const first = mask & -mask
  for (let subset = mask; subset; subset = (subset - 1) & mask) {
    if (!(subset & first)) continue
    let valid = true, preserved = 0
    for (let a = 0; a < ids.length; a++) if (subset >> a & 1) for (let b = a + 1; b < ids.length; b++) if (subset >> b & 1) {
      const key = `${ids[a]}:${ids[b]}`
      if (!compatible.has(key)) valid = false
      preserved += rawTransitions.get(key) ?? 0
    }
    if (valid && preserved + best[mask ^ subset] >= best[mask]) { best[mask] = preserved + best[mask ^ subset]; pick[mask] = subset }
  }
}
const optimum: number[][] = []
for (let remaining = count - 1; remaining; remaining ^= pick[remaining]) {
  optimum.push(ids.filter((_, index) => pick[remaining] >> index & 1))
}
const orderingOnlyControl = { rawRegionTransitions: [...rawTransitions.values()].reduce((sum, value) => sum + value, 0),
  minimumSwitches: [...rawTransitions.values()].reduce((sum, value) => sum + value, 0) - best[count - 1], partition: optimum,
  meaning: 'Exact proxy minimum over compatible partitions of these nine manually selected regions, with all other regions untouched. A lower bound on label switches, not verified segmentation.' }
const requests = new Map<number, Set<number>>(), centers = new Set<number>()
const intervals = (id: number) => tracks.frames.filter(frame => frame.observations.some(observation => observation.id === id)).map(frame => frame.frame)
const blockers = [...blockingPairs.values()].map(comparison => {
  const outliers = tracks.frames.flatMap(({ frame }) => {
    const one = observations[frame].get(comparison.a), other = observations[frame].get(comparison.b)
    if (!one || !other) return []
    const error = Math.hypot(one.dx - other.dx, one.dy - other.dy)
    if (error <= grouped.options.tolerance) return []
    centers.add(frame)
    for (const near of [frame - 1, frame, frame + 1]) if (near >= 1 && near < tracks.frameCount - 1) {
      const ids = requests.get(near) ?? new Set<number>([1]); ids.add(comparison.a); ids.add(comparison.b); requests.set(near, ids)
    }
    return [{ frame, error }]
  })
  return { ...comparison, observedFrames: { a: intervals(comparison.a), b: intervals(comparison.b) }, outliers }
})
assert(centers.size > 0 && centers.size <= 10, 'This bounded audit expects at most ten distinct veto frames')
const needed = [...new Set([...requests.keys()].flatMap(frame => [frame, frame + 1]))].sort((a, b) => a - b)

async function decode(): Promise<Map<number, AnalysisFrame>> {
  const { stdout } = await promisify(execFile)('ffprobe', ['-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=width,height', '-of', 'json', snapshot.source])
  const info = (JSON.parse(stdout) as { streams: { width: number; height: number }[] }).streams[0]
  assert(info && info.width > 0 && info.height > 0, 'Source video geometry unavailable')
  const frameBytes = info.width * info.height * 3, result = new Map<number, AnalysisFrame>()
  const child = spawn('ffmpeg', ['-v', 'error', '-i', snapshot.source, '-vf', `select=${needed.map(frame => `eq(n\\,${frame})`).join('+')}`,
    '-fps_mode', 'passthrough', '-f', 'rawvideo', '-pix_fmt', 'bgr24', 'pipe:1'], { stdio: ['ignore', 'pipe', 'pipe'] })
  let stderr = '', spawnError: Error | undefined, pending: Buffer = Buffer.alloc(0), index = 0
  child.stderr.on('data', (chunk: Buffer) => { stderr = (stderr + chunk.toString()).slice(-65536) })
  child.on('error', (error: Error) => { spawnError = error })
  const closed = new Promise<number | null>(resolve => { child.on('close', code => { resolve(code) }) })
  try {
    for await (const part of child.stdout) {
      pending = Buffer.concat([pending, part as Buffer])
      while (pending.length >= frameBytes) {
        assert(index < needed.length, 'Decoder returned extra selected frames')
        using source = matFromArray(info.height, info.width, CV_8UC3, pending.subarray(0, frameBytes))
        using small = new Mat()
        resize(source, small, { width, height }, 0, 0, INTER_AREA)
        result.set(needed[index++], { width, height, data: small.data.slice() }); pending = pending.subarray(frameBytes)
      }
    }
    assert.equal(await closed, 0, spawnError?.message ?? stderr)
    assert.equal(pending.length, 0); assert.equal(result.size, needed.length)
    return result
  } finally { if (child.exitCode === null && child.signalCode === null) child.kill('SIGKILL'); await closed }
}

const quantiles = (values: number[]) => {
  const sorted = [...values].sort((a, b) => a - b)
  return [.0, .1, .5, .9, 1].map(fraction => sorted[Math.round(fraction * (sorted.length - 1))])
}
function distribution(frame: number, observation: RegionalObservation) {
  const cells = observation.cells.map(index => ({ index, ...fine[frame].cells[index] }))
  return { cells, cellCount: cells.length, acceptedPixels: cells.reduce((sum, cell) => sum + cell.accepted, 0),
    quantiles: { dx: quantiles(cells.map(cell => cell.dx!)), dy: quantiles(cells.map(cell => cell.dy!)),
      coverage: quantiles(cells.map(cell => cell.coverage)), withinCellSpread: quantiles(cells.map(cell => cell.spread!)) } }
}
function mask(frame: number, observation: RegionalObservation, upper = false): Uint8Array {
  const data = new Uint8Array(width * height)
  for (const index of observation.cells) {
    const cell = fine[frame].cells[index]
    if (upper && cell.y + cell.height > height / 2) continue
    for (let y = cell.y; y < cell.y + cell.height; y++) data.fill(255, y * width + cell.x, y * width + cell.x + cell.width)
  }
  return data
}
await initOpenCV()
const frames = await decode(), photometry = []
// The old snapshot has no source-file hash. Reproduce its measured fine grids
// at every judged veto before associating today's decoded pixels with them.
for (const frame of centers) {
  const measured = analyzeMotionPair(frames.get(frame)!, frames.get(frame + 1)!, frame, { cellSizes: [tracks.cellSize] })
  assert.deepEqual(measured.grids[0], fine[frame], `Pair ${frame}: source decode does not reproduce the frozen motion evidence`)
}
for (const [frame, ids] of [...requests].sort(([a], [b]) => a - b)) {
  const a = frames.get(frame)!, b = frames.get(frame + 1)!, background = observations[frame].get(1)!
  const current = analyzeRegionalTimingFrame(a, b, pair(frame), tracks.frames[frame].observations, {
    previous: { pair: pair(frame - 1), observations: tracks.frames[frame - 1].observations }, groupIds: tracks.groups.map(group => group.id),
  })
  const regions = [...ids].sort((a, b) => a - b).map(id => {
    const observation = observations[frame].get(id)
    if (!observation) return { id, absent: true }
    const support = { width, height, mask: mask(frame, observation) }
    const own = measureDrawingEvent(a, b, support, observation)
    const camera = id === 1 ? own : measureDrawingEvent(a, b, support, background)
    return { id, motion: { dx: observation.dx, dy: observation.dy, spread: observation.spread },
      distribution: distribution(frame, observation), timing: current.observations.find(item => item.id === id)!.event,
      directSourceSupport: { ownTranslation: own, backgroundTranslation: camera } }
  })
  const upperBackground = measureDrawingEvent(a, b, { width, height, mask: mask(frame, background, true) }, background)
  photometry.push({ frame, vetoFrame: centers.has(frame), moduloThree: frame % 3, regions, upperBackground })
  console.log(`Pair ${frame}: ${regions.map(region => `${region.id}:${'timing' in region ? region.timing?.status : 'absent'}`).join(' ')}; upper background ${upperBackground.status}`)
}
assert.equal(hash(JSON.stringify(tracks)), tracksHash, 'Frozen tracks were mutated')
const report = { schema: 'cadence-regional-switch-causes', schemaVersion: 1, completedAt: new Date().toISOString(),
  mode: 'historical-rejected-proximity-experiment',
  input, inputSha256: hash(encoded), source: snapshot.source, sourceSha256: hash(await readFile(snapshot.source)),
  verification: { reproducedVetoFineGrids: [...centers].sort((a, b) => a - b), originalSnapshotSourceHashAvailable: false },
  decoder: snapshot.decode, selectedDecodedFrames: needed, analysis: { width, height }, options: grouped.options,
  coreSha256: hash(await readFile(join(root, 'src/motion-groups.ts'))), auditSha256: hash(await readFile(fileURLToPath(import.meta.url))),
  limitations: [
    'Character IDs are manually inspected for this frozen 320px decode only. Region boundaries are coarse support, not certified object masks.',
    'Cell-center transport is a label-switch proxy, not validated physical correspondence. Frozen motion and support are never changed.',
    'Timing is the actual regional timing kernel, including ambiguity refusals. Direct source-support photometry bypasses its prior ownership gate only as an explicit diagnostic.',
    'Direct source support is selected from current accepted flow and can miss changes. Held does not certify unchanged art; changed may reflect occlusion or registration.',
    'Background translation is a diagnostic alternate fit, never substituted for a character motion estimate. The upper-half group1 control excludes people in this shot but is not hand-labeled pixel truth.',
    'Redraw-periodic flow is a hypothesis to check against source appearance, not proof from frame cadence. Distinct motion or occlusion remain possible.',
  ], families: grouped.families, characterRegionIds: [...characterIds], characterSwitches: boundaries.reduce((sum, boundary) => sum + boundary.count, 0),
  boundaries, blockers, orderingOnlyControl, vetoFrames: [...centers].sort((a, b) => a - b), photometry }
const path = join(output, 'regional-switch-causes.json')
await writeFile(path, JSON.stringify(report, null, 2) + '\n')
console.log(`Switch-cause diagnostic: ${path}`)
