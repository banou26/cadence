// Full-shot candidate audit: node --import tsx tests/vector-scenes.ts
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { readFile, writeFile } from 'node:fs/promises'
import { basename, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { initOpenCV } from '@banou/opencv-wasm'
import { estimateDenseMotion, poolMotion } from '../src/flow.ts'
import { analysisFrame, discoverFrames, readFrameSnapshot } from '../src/io.ts'
import { groupMotionHistories } from '../src/motion-groups.ts'
import { REGIONAL_SCALES, trackRegionalMotion } from '../src/regions.ts'
import { estimateVectorCandidates, poolVectorCandidates } from '../src/vector-candidates.ts'
import { groupVectorCandidates } from '../src/vector-layers.ts'
import type { DenseMotion, MotionGrid } from '../src/regional-types.ts'
import type { RegionalSupportSequence } from '../src/regions.ts'
import type { AnalysisFrame } from '../src/types.ts'
import type { VectorLayerGroups } from '../src/vector-layers.ts'

assert.equal(process.argv.length, 2, 'Expected: node --import tsx tests/vector-scenes.ts')
const root = fileURLToPath(new URL('../', import.meta.url))
const output = join(root, 'test/out/layers-market-pan/diagnostics/vector-scenes.json')
const names = ['street-busy', 'market-pan', 'cart-parallax', 'long-pan', 's1-day-pan', 's1-day-busy']
const analysisWidth = 320, cellSize = 8
const hash = (value: string | Uint8Array) => createHash('sha256').update(value).digest('hex')
const codeFiles = ['tests/vector-scenes.ts', 'src/vector-candidates.ts', 'src/vector-layers.ts', 'src/vector-modes.ts',
  'src/flow.ts', 'src/regions.ts', 'src/motion-groups.ts', 'src/io.ts', 'src/types.ts',
  'src/regional-types.ts', 'package-lock.json']
const codeHashes: { file: string; sha256: string }[] = []
for (const file of codeFiles) codeHashes.push({ file, sha256: hash(await readFile(join(root, file))) })
const referenceBytes = await readFile(join(root, 'test/reference/scenes.json'))
const reference = JSON.parse(referenceBytes.toString()) as {
  fps: string; scenes: { name: string; frameCount: number; frames: { file: string; sha256: string }[] }[]
}

const counts = () => ({ acceptedPixels: 0, edgeAcceptedPixels: 0, supportedCells: 0,
  coherentCells: 0, mixedCells: 0, edgeSupportedCells: 0, unsupportedCells: 0 })
function accumulate(out: ReturnType<typeof counts>, flow: DenseMotion, grid: MotionGrid): void {
  for (const [p, value] of flow.valid.entries()) if (value) {
    out.acceptedPixels++
    const x = p % flow.width, y = Math.floor(p / flow.width)
    if (x < 17 || y < 17 || x >= flow.width - 17 || y >= flow.height - 17) out.edgeAcceptedPixels++
  }
  for (const cell of grid.cells) {
    if (cell.dx === null) { out.unsupportedCells++; continue }
    out.supportedCells++
    if (cell.coherent) out.coherentCells++; else out.mixedCells++
    if (cell.x === 0 || cell.y === 0 || cell.x + cell.width === flow.width || cell.y + cell.height === flow.height) out.edgeSupportedCells++
  }
}

function resultHash(result: VectorLayerGroups): string {
  const fingerprint = createHash('sha256').update(JSON.stringify({ groups: result.groups, tracks: result.tracks }))
  for (const frame of result.frames) {
    fingerprint.update(new Uint8Array(frame.labels.buffer, frame.labels.byteOffset, frame.labels.byteLength))
    fingerprint.update(frame.confidence)
    fingerprint.update(JSON.stringify(frame.observations))
  }
  return fingerprint.digest('hex')
}

function audit(sequence: RegionalSupportSequence, result: VectorLayerGroups) {
  const confidence = { missing: 0, tentative: 0, coherentMultiPair: 0, ambiguous: 0, unassigned: 0 }
  const keys = ['missing', 'tentative', 'coherentMultiPair', 'ambiguous', 'unassigned'] as const
  const owners = sequence.pairs.map(pair => new Int32Array(pair.grids[0].cells.length).fill(-1))
  const ids = new Set(result.groups.map(group => group.id))
  const groupSamples = result.groups.map(group => ({ id: group.id, samples: 0, coherentSamples: 0, frames: 0 }))
  let supported = 0, assigned = 0, mixedAssigned = 0, borderAssigned = 0
  assert.equal(ids.size, result.groups.length)
  assert.equal(result.frames.length, sequence.pairs.length)
  for (const [id, track] of result.tracks.entries()) {
    assert.equal(track.id, id)
    if (track.group !== null) assert(ids.has(track.group))
    let previous = -1
    for (const sample of track.samples) {
      assert(sample.frame > previous); previous = sample.frame
      const cell = sequence.pairs[sample.frame].grids[0].cells[sample.cell]
      assert(cell && cell.dx !== null && cell.dy !== null)
      assert.equal(owners[sample.frame][sample.cell], -1, 'A candidate must belong to exactly one trajectory')
      owners[sample.frame][sample.cell] = id
      assert.equal(sample.dx, cell.dx); assert.equal(sample.dy, cell.dy); assert.equal(sample.coherent, cell.coherent)
    }
  }
  const activeGroupsPerPair: number[] = []
  for (const [frame, pair] of sequence.pairs.entries()) {
    const cells = pair.grids[0].cells, out = result.frames[frame], observed = new Set<number>()
    assert.equal(out.frame, frame)
    assert.equal(out.labels.length, cells.length); assert.equal(out.confidence.length, cells.length)
    for (const [index, cell] of cells.entries()) {
      const label = out.labels[index], code = out.confidence[index]
      assert(code <= 4); confidence[keys[code]]++
      assert.equal(owners[frame][index] >= 0, cell.dx !== null, 'All supported candidates must survive trajectory construction')
      assert.equal(code === 0, cell.dx === null, 'Unknown cells cannot acquire confidence')
      assert.equal(label >= 0, code === 1 || code === 2, 'Confidence must agree with assignment')
      if (cell.dx !== null) supported++
      if (label < 0) continue
      assert(ids.has(label)); assigned++
      const track = result.tracks[owners[frame][index]]
      assert.equal(label, track.group, 'Track labels must use fixed scene-level IDs')
      if (code === 2) {
        assert(cell.coherent)
        assert(track.samples.filter(sample => sample.consensus).length >= result.options.minimumOverlap)
      }
      groupSamples[label].samples++
      if (cell.coherent) groupSamples[label].coherentSamples++; else mixedAssigned++
      if (cell.x === 0 || cell.y === 0 || cell.x + cell.width === sequence.width || cell.y + cell.height === sequence.height) borderAssigned++
    }
    for (const observation of out.observations) {
      assert(ids.has(observation.id))
      assert.equal(observation.strongCells, observation.cells.filter(cell => out.confidence[cell] === 2).length)
      for (const cell of observation.cells) {
        assert(!observed.has(cell)); observed.add(cell)
        assert.equal(out.labels[cell], observation.id)
      }
      groupSamples[observation.id].frames++
    }
    assert.equal(observed.size, out.labels.filter(label => label >= 0).length, 'Observation lists must conserve labeled cells')
    activeGroupsPerPair.push(out.observations.length)
  }
  assert.equal(result.tracks.reduce((sum, track) => sum + track.samples.length, 0), supported)
  assert.equal(assigned + confidence.ambiguous + confidence.unassigned, supported)
  const total = sequence.pairs.reduce((sum, pair) => sum + pair.grids[0].cells.length, 0)
  return { confidence, supported, assigned, mixedAssigned, borderAssigned,
    assignedCellFraction: assigned / total, candidateAssignmentFraction: assigned / Math.max(1, supported),
    unusedProfiles: groupSamples.filter(group => group.samples === 0).length,
    activeGroupsPerPair, groupSamples: groupSamples.sort((a, b) => b.samples - a.samples || a.id - b.id),
    checks: { candidateConservation: true, noUnsupportedLabels: true, confidencePartition: true,
      fixedSceneIds: true, observationsConserveLabels: true } }
}

await initOpenCV()
const started = performance.now(), scenes = []
for (const name of names) {
  const sceneStarted = performance.now(), expected = reference.scenes.find(scene => scene.name === name)
  assert(expected, `Missing source reference for ${name}`)
  const paths = await discoverFrames(join(root, 'work/shots', name))
  assert.equal(paths.length, expected.frameCount)
  const frames: AnalysisFrame[] = [], sources: { file: string; sha256: string; analysisSha256: string }[] = []
  for (const [index, path] of paths.entries()) {
    const snapshot = await readFrameSnapshot(path)
    assert.equal(basename(path), expected.frames[index].file)
    assert.equal(snapshot.sha256, expected.frames[index].sha256, `${name} source ${index}`)
    const frame = analysisFrame(snapshot.frame, analysisWidth)
    frames.push(frame); sources.push({ file: basename(path), sha256: snapshot.sha256, analysisSha256: hash(frame.data) })
    if (index === 0 || (index + 1) % 40 === 0) console.log(`${name}: decode ${index + 1}/${paths.length}`)
  }
  const times = { decode: performance.now() - sceneStarted, strictEstimation: 0, candidateEstimation: 0,
    strictGrouping: 0, candidateGrouping: 0, repeatGrouping: 0 }
  const { width, height } = frames[0]
  assert(frames.every(frame => frame.width === width && frame.height === height))
  const strict: RegionalSupportSequence = { width, height, frameCount: frames.length, pairs: [] }
  const proposed: RegionalSupportSequence = { width, height, frameCount: frames.length, pairs: [] }
  const strictCounts = counts(), candidateCounts = counts()
  for (let frame = 0; frame < frames.length - 1; frame++) {
    let tick = performance.now()
    const measured = estimateDenseMotion(frames[frame], frames[frame + 1])
    const grids = REGIONAL_SCALES.map(size => poolMotion(measured, size))
    accumulate(strictCounts, measured, grids.at(-1)!)
    strict.pairs.push({ frame, flow: { width, height }, grids })
    times.strictEstimation += performance.now() - tick
    tick = performance.now()
    const candidates = estimateVectorCandidates(frames[frame], frames[frame + 1])
    const grid = poolVectorCandidates(candidates, cellSize)
    accumulate(candidateCounts, candidates, grid)
    proposed.pairs.push({ frame, flow: { width, height }, grids: [grid] })
    times.candidateEstimation += performance.now() - tick
    if (frame === 0 || (frame + 1) % 40 === 0) console.log(`${name}: motion pairs ${frame + 1}/${frames.length - 1}`)
  }
  for (const [index, frame] of frames.entries()) assert.equal(hash(frame.data), sources[index].analysisSha256, 'Estimators cannot mutate shared analysis pixels')
  let tick = performance.now()
  const tracks = trackRegionalMotion(strict), history = groupMotionHistories(tracks)
  times.strictGrouping = performance.now() - tick
  for (const [index, frame] of tracks.frames.entries()) assert.deepEqual(
    frame.observations.flatMap(observation => observation.cells).sort((a, b) => a - b),
    history.frames[index].observations.flatMap(observation => observation.cells).sort((a, b) => a - b),
    'Strict family grouping must conserve its assigned support')
  tick = performance.now()
  const grouped = groupVectorCandidates(proposed)
  times.candidateGrouping = performance.now() - tick
  const checks = audit(proposed, grouped), groupedSha256 = resultHash(grouped)
  tick = performance.now()
  assert.equal(resultHash(groupVectorCandidates(proposed)), groupedSha256, 'Whole-scene IDs/results must be deterministic')
  times.repeatGrouping = performance.now() - tick
  const totalCells = proposed.pairs.reduce((sum, pair) => sum + pair.grids[0].cells.length, 0)
  const strictAssigned = history.frames.reduce((sum, frame) => sum + frame.observations.reduce((n, observation) => n + observation.cells.length, 0), 0)
  const summary = { scene: name, width, height, frameCount: frames.length, pairCount: frames.length - 1,
    sources, sourceFingerprint: hash(JSON.stringify(sources)), totalCells, timingMilliseconds: times,
    elapsedMilliseconds: performance.now() - sceneStarted,
    strict: { raw: strictCounts, regions: tracks.groups.length, families: history.families.length,
      assigned: strictAssigned, assignedCellFraction: strictAssigned / totalCells },
    candidates: { raw: candidateCounts, tracks: grouped.tracks.length, profiles: grouped.groups.length,
      groups: grouped.groups, resultSha256: groupedSha256, ...checks,
      checks: { ...checks.checks, deterministicIdsAndResults: true, unchangedAnalysisPixels: true, sourceHashesMatch: true } } }
  scenes.push(summary)
  console.log(`${name}: strict ${summary.strict.families} families, ${(100 * summary.strict.assignedCellFraction).toFixed(1)}% assigned; candidates ${grouped.groups.length} profiles, ${(100 * checks.assignedCellFraction).toFixed(1)}% assigned, ${checks.confidence.ambiguous} ambiguous; ${(summary.elapsedMilliseconds / 1000).toFixed(2)}s`)
}
for (const entry of codeHashes) assert.equal(hash(await readFile(join(root, entry.file))), entry.sha256, `Code changed during audit: ${entry.file}`)
const report = { schema: 'cadence-vector-candidate-scenes', schemaVersion: 2, status: 'complete',
  completedAt: new Date().toISOString(), elapsedMilliseconds: performance.now() - started,
  analysisWidth, cellSize, sourceFps: reference.fps, referenceSha256: hash(referenceBytes), codeHashes,
  settings: { flowWindow: 25, levels: 4, roundTrip: 1.5, textureFraction: .005,
    groupingTolerance: .75, minimumOverlap: 4, modeRadius: .75, minimumModeCells: 4, strictScales: REGIONAL_SCALES, workers: 1 },
  meaning: 'Candidate coverage and implementation invariants only, NOT ownership or segmentation accuracy. No hole filling, source artwork extraction, or interpolation is performed. Both estimators receive identical decoded/resized 8-bit analysis pixels. Reflected edges and grain can produce false candidates. Stable IDs mean deterministic scene models, not proven character identities. Cell fractions count grid cells equally, including partial bottom-row cells.',
  confidenceCodes: { 0: 'missing measurement', 1: 'tentative assignment', 2: 'coherent multi-pair assignment', 3: 'ambiguous', 4: 'unassigned' },
  edgeMetrics: 'edgeAcceptedPixels counts pixels within the strict default 17px patch margin; edgeSupportedCells/borderAssigned count cells touching the image boundary.',
  scenes }
await writeFile(output, JSON.stringify(report, null, 2) + '\n')
console.log(`Six-scene candidate audit: ${output}`)
