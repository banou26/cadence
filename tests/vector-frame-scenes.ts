// Full-shot frame-local audit: node --import tsx tests/vector-frame-scenes.ts
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { readFile, writeFile } from 'node:fs/promises'
import { basename, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { initOpenCV } from '@banou/opencv-wasm'
import { analysisFrame, discoverFrames, readFrameSnapshot } from '../src/io.ts'
import { estimateVectorCandidates, poolVectorCandidates } from '../src/vector-candidates.ts'
import { groupFrameVectors } from '../src/vector-frame-groups.ts'
import type { RegionalSupportSequence } from '../src/regions.ts'
import type { AnalysisFrame } from '../src/types.ts'

assert.equal(process.argv.length, 2, 'Expected: node --import tsx tests/vector-frame-scenes.ts')
const root = fileURLToPath(new URL('../', import.meta.url))
const output = join(root, 'test/out/layers-market-pan/diagnostics/vector-frame-scenes.json')
const names = ['street-busy', 'market-pan', 'cart-parallax', 'long-pan', 's1-day-pan', 's1-day-busy']
const analysisWidth = 320, cellSize = 8, tolerance = .75
const hash = (value: string | Uint8Array) => createHash('sha256').update(value).digest('hex')
const codeFiles = ['tests/vector-frame-scenes.ts', 'src/vector-frame-groups.ts', 'src/vector-candidates.ts',
  'src/vector-modes.ts', 'src/flow.ts', 'src/io.ts', 'src/types.ts', 'src/regional-types.ts', 'package-lock.json']
const codeHashes: { file: string; sha256: string }[] = []
for (const file of codeFiles) codeHashes.push({ file, sha256: hash(await readFile(join(root, file))) })
const referenceBytes = await readFile(join(root, 'test/reference/scenes.json'))
const reference = JSON.parse(referenceBytes.toString()) as {
  fps: string; scenes: { name: string; frameCount: number; frames: { file: string; sha256: string }[] }[]
}
let old: { sha256: string; scenes: { scene: string; sourceFingerprint: string; candidates: {
  supported: number; assigned: number; candidateAssignmentFraction: number; resultSha256: string
} }[] } | undefined
try {
  const bytes = await readFile(join(root, 'test/out/layers-market-pan/diagnostics/vector-scenes.json'))
  old = { sha256: hash(bytes), scenes: JSON.parse(bytes.toString()).scenes }
} catch (error) {
  if (!(error instanceof Error && 'code' in error && error.code === 'ENOENT')) throw error
}

type Result = ReturnType<typeof groupFrameVectors>
function resultHash(result: Result): string {
  const fingerprint = createHash('sha256').update(JSON.stringify({ width: result.width, height: result.height,
    frameCount: result.frameCount, cellSize: result.cellSize, options: result.options }))
  for (const frame of result.frames) {
    fingerprint.update(new Uint8Array(frame.labels.buffer, frame.labels.byteOffset, frame.labels.byteLength))
    fingerprint.update(frame.confidence)
    fingerprint.update(JSON.stringify({ frame: frame.frame, observations: frame.observations }))
  }
  return fingerprint.digest('hex')
}

function audit(sequence: RegionalSupportSequence, result: Result) {
  const confidence = { missing: 0, mixed: 0, coherent: 0 }, keys = ['missing', 'mixed', 'coherent'] as const
  let supported = 0, assigned = 0, borderAssigned = 0, maximumVelocityError = 0
  const perFrame: { frame: number; supported: number; assigned: number; modes: number; largestMode: number }[] = []
  assert.equal(result.frames.length, sequence.pairs.length)
  assert.equal(result.frameCount, sequence.frameCount, 'Do not invent a final outgoing pair')
  assert.equal(result.width, sequence.width); assert.equal(result.height, sequence.height)
  assert.equal(result.cellSize, cellSize)
  assert.equal(result.options.tolerance, tolerance)
  for (const [frameIndex, pair] of sequence.pairs.entries()) {
    const cells = pair.grids[0].cells, out = result.frames[frameIndex], observed = new Set<number>()
    const ids = new Set(out.observations.map(observation => observation.id))
    assert.equal(out.frame, pair.frame)
    assert.equal(out.labels.length, cells.length); assert.equal(out.confidence.length, cells.length)
    assert.equal(ids.size, out.observations.length, 'Mode IDs must be unique within each frame')
    let frameSupported = 0, frameAssigned = 0
    for (const [index, cell] of cells.entries()) {
      const label = out.labels[index], code = out.confidence[index], candidate = cell.dx !== null && cell.dy !== null
      assert(code <= 2); confidence[keys[code]]++
      assert.equal(label >= 0, candidate, 'Every candidate must receive a group; missing measurements stay missing')
      assert.equal(code, candidate ? cell.coherent ? 2 : 1 : 0, 'Confidence cannot change candidate membership')
      if (candidate) { supported++; frameSupported++ }
      if (label < 0) { assert.equal(label, -1); continue }
      assert(ids.has(label)); assigned++; frameAssigned++
      if (cell.x === 0 || cell.y === 0 || cell.x + cell.width === sequence.width || cell.y + cell.height === sequence.height) borderAssigned++
    }
    for (const observation of out.observations) {
      assert(observation.cells.length > 0)
      assert(Number.isFinite(observation.dx) && Number.isFinite(observation.dy))
      assert.equal(observation.strongCells, observation.cells.filter(cell => out.confidence[cell] === 2).length)
      for (const index of observation.cells) {
        assert(!observed.has(index)); observed.add(index)
        assert.equal(out.labels[index], observation.id)
        const cell = cells[index]
        assert(cell.dx !== null && cell.dy !== null)
        const error = Math.hypot(cell.dx - observation.dx, cell.dy - observation.dy)
        maximumVelocityError = Math.max(maximumVelocityError, error)
        assert(error <= tolerance + 1e-9, `Mode ${observation.id} at frame ${pair.frame} exceeds velocity radius`)
      }
    }
    assert.equal(observed.size, frameAssigned, 'Observations must conserve every labeled cell exactly once')
    assert.equal(frameAssigned, frameSupported)
    perFrame.push({ frame: pair.frame, supported: frameSupported, assigned: frameAssigned,
      modes: out.observations.length, largestMode: Math.max(0, ...out.observations.map(observation => observation.cells.length)) })
  }
  assert.equal(assigned, supported)
  const totalCells = sequence.pairs.reduce((sum, pair) => sum + pair.grids[0].cells.length, 0)
  const modeCounts = perFrame.map(frame => frame.modes).sort((a, b) => a - b)
  const at = (quantile: number) => modeCounts[Math.floor((modeCounts.length - 1) * quantile)] ?? 0
  const histogram: Record<number, number> = {}
  for (const count of modeCounts) histogram[count] = (histogram[count] ?? 0) + 1
  return { confidence, totalCells, supported, assigned, borderAssigned, maximumVelocityError,
    assignedCellFraction: assigned / Math.max(1, totalCells),
    candidateAssignmentFraction: supported ? assigned / supported : null,
    perFrameModeCounts: { minimum: at(0), median: at(.5), p90: at(.9), maximum: at(1), histogram }, perFrame,
    checks: { exactCandidateConservation: true, noUnsupportedLabels: true, unchangedConfidence: true,
      boundedVelocityRadius: true, observationsConserveLabels: true } }
}

function compareRefinement(baseline: Result, refined: Result) {
  let additionalModes = 0, splitParentGroups = 0, cellsLeavingLargestChild = 0
  const perFrame = []
  for (const [index, old] of baseline.frames.entries()) {
    const current = refined.frames[index], parents = new Map<number, Map<number, number>>()
    assert.deepEqual(current.confidence, old.confidence, 'Refinement cannot change measurement confidence')
    for (const [cell, parent] of old.labels.entries()) {
      assert.equal(current.labels[cell] >= 0, parent >= 0, 'Refinement cannot add or remove assigned measurements')
      if (parent < 0) continue
      if (!parents.has(parent)) parents.set(parent, new Map())
      const children = parents.get(parent)!, label = current.labels[cell]
      children.set(label, (children.get(label) ?? 0) + 1)
    }
    for (const observation of current.observations) assert.equal(
      new Set(observation.cells.map(cell => old.labels[cell])).size, 1, 'Subtle refinement cannot merge separate baseline modes')
    let detached = 0, split = 0
    for (const children of parents.values()) {
      if (children.size > 1) split++
      detached += [...children.values()].reduce((sum, count) => sum + count, 0) - Math.max(...children.values())
    }
    const added = current.observations.length - old.observations.length
    assert(added >= 0)
    additionalModes += added; splitParentGroups += split; cellsLeavingLargestChild += detached
    perFrame.push({ frame: current.frame, baselineModes: old.observations.length, refinedModes: current.observations.length,
      additionalModes: added, splitParentGroups: split, cellsLeavingLargestChild: detached })
  }
  return { additionalModes, splitParentGroups, cellsLeavingLargestChild, perFrame,
    meaning: 'Counts compare partitions, not numeric IDs. cellsLeavingLargestChild counts candidates outside each baseline mode largest refined subgroup; this is not a semantic accuracy metric.' }
}

// A future mismatch, rapid reversal, short observation, or mixed cell cannot erase a current arrow.
const velocities = [6, -6, 6, -6, 0], control: RegionalSupportSequence = {
  width: 32, height: 8, frameCount: velocities.length + 1,
  pairs: velocities.map((velocity, frame) => ({ frame, flow: { width: 32, height: 8 }, grids: [{
    cellSize, columns: 4, rows: 1, cells: [velocity, null, velocity, -velocity].map((dx, cell) => ({
      x: cell * cellSize, y: 0, width: cellSize, height: cellSize, dx, dy: dx === null ? null : 0,
      accepted: dx === null ? 0 : 64, coverage: dx === null ? 0 : 1, spread: dx === null ? null : 2,
      coherent: false,
    })),
  }] })),
}
const controlBefore = hash(JSON.stringify(control)), controlResult = groupFrameVectors(control, { tolerance, splitDistantRegions: false })
audit(control, controlResult)
assert.equal(hash(JSON.stringify(control)), controlBefore)
for (const frame of controlResult.frames) {
  assert.equal(frame.labels[0], frame.labels[2], 'Disconnected equal vectors must group together')
  assert.equal(frame.labels[1], -1)
  if (velocities[frame.frame] === 0) assert.equal(frame.labels[0], frame.labels[3])
  else assert.notEqual(frame.labels[0], frame.labels[3], 'Rapid reversal must retain separate current directions')
}
const easing = [0, .15, .6, 1.4, 3, 1.4, .6, .15, 0, -.15, -.6, 0]
const eased: RegionalSupportSequence = { ...control, frameCount: easing.length + 1,
  pairs: easing.map((dx, frame) => ({ ...control.pairs[0], frame,
    grids: [{ ...control.pairs[0].grids[0], cells: control.pairs[0].grids[0].cells.map((cell, index) => ({
      ...cell, dx: index === 1 ? null : dx, dy: index === 1 ? null : dx / 2,
      coherent: index === 0, spread: index === 1 ? null : index === 0 ? 0 : 2,
    })) }],
  })),
}
const easedBefore = hash(JSON.stringify(eased)), easedResult = groupFrameVectors(eased, { tolerance, splitDistantRegions: false })
audit(eased, easedResult)
assert.equal(hash(JSON.stringify(eased)), easedBefore)
for (const frame of easedResult.frames) {
  assert.equal(frame.observations.length, 1, 'Changing speed, direction and stops cannot fragment matching current vectors')
  assert(Math.abs(frame.observations[0].dx - easing[frame.frame]) < 1e-12)
  assert(Math.abs(frame.observations[0].dy - easing[frame.frame] / 2) < 1e-12)
  assert.equal(frame.labels[0], frame.labels[2]); assert.equal(frame.labels[0], frame.labels[3])
  assert.equal(frame.confidence[0], 2); assert.equal(frame.confidence[2], 1)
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
  const times = { decode: performance.now() - sceneStarted, candidateEstimation: 0, grouping: 0, repeatGrouping: 0, baselineGrouping: 0 }
  const { width, height } = frames[0]
  assert(frames.every(frame => frame.width === width && frame.height === height))
  const input: RegionalSupportSequence = { width, height, frameCount: frames.length, pairs: [] }
  let tick = performance.now()
  for (let frame = 0; frame < frames.length - 1; frame++) {
    const candidates = estimateVectorCandidates(frames[frame], frames[frame + 1])
    input.pairs.push({ frame, flow: { width, height }, grids: [poolVectorCandidates(candidates, cellSize)] })
    if (frame === 0 || (frame + 1) % 40 === 0) console.log(`${name}: motion pairs ${frame + 1}/${frames.length - 1}`)
  }
  times.candidateEstimation = performance.now() - tick
  for (const [index, frame] of frames.entries()) assert.equal(hash(frame.data), sources[index].analysisSha256, 'Estimator cannot mutate shared analysis pixels')
  const inputSha256 = hash(JSON.stringify(input))
  tick = performance.now()
  const result = groupFrameVectors(input, { tolerance, splitSubtleMotion: true, splitDistantRegions: false })
  times.grouping = performance.now() - tick
  const checks = audit(input, result), resultSha256 = resultHash(result)
  tick = performance.now()
  assert.equal(resultHash(groupFrameVectors(input, { tolerance, splitDistantRegions: false })), resultSha256, 'Frame-local grouping must be deterministic')
  times.repeatGrouping = performance.now() - tick
  tick = performance.now()
  const baseline = groupFrameVectors(input, { tolerance, splitSubtleMotion: false, splitDistantRegions: false })
  times.baselineGrouping = performance.now() - tick
  const baselineChecks = audit(input, baseline), refinement = compareRefinement(baseline, result)
  assert.equal(hash(JSON.stringify(input)), inputSha256, 'Grouping cannot mutate raw grids')
  const sourceFingerprint = hash(JSON.stringify(sources))
  const previous = old?.scenes.find(scene => scene.scene === name && scene.sourceFingerprint === sourceFingerprint)
  if (previous) assert.equal(previous.candidates.supported, checks.supported, 'Compare identical candidate coverage, not a changed estimator')
  const summary = { scene: name, width, height, frameCount: frames.length, pairCount: frames.length - 1,
    sources, sourceFingerprint, inputSha256, resultSha256, timingMilliseconds: times,
    elapsedMilliseconds: performance.now() - sceneStarted, ...checks,
    checks: { ...checks.checks, deterministicResults: true, unchangedRawGrids: true, unchangedAnalysisPixels: true, sourceHashesMatch: true },
    baseline: { resultSha256: resultHash(baseline), splitSubtleMotion: false, ...baselineChecks }, refinement,
    previousHistoryGrouping: previous ? { reportSha256: old!.sha256, resultSha256: previous.candidates.resultSha256,
      supported: previous.candidates.supported, assigned: previous.candidates.assigned,
      candidateAssignmentFraction: previous.candidates.candidateAssignmentFraction,
      recoveredCandidateAssignments: checks.assigned - previous.candidates.assigned } : null }
  scenes.push(summary)
  console.log(`${name}: ${checks.assigned}/${checks.supported} candidates assigned; modes per frame ${checks.perFrameModeCounts.minimum}/${checks.perFrameModeCounts.median}/${checks.perFrameModeCounts.maximum} min/median/max (baseline ${baselineChecks.perFrameModeCounts.minimum}/${baselineChecks.perFrameModeCounts.median}/${baselineChecks.perFrameModeCounts.maximum}); ${refinement.cellsLeavingLargestChild} candidates split from dominant siblings; ${(summary.elapsedMilliseconds / 1000).toFixed(2)}s`)
}
for (const entry of codeHashes) assert.equal(hash(await readFile(join(root, entry.file))), entry.sha256, `Code changed during audit: ${entry.file}`)
const report = { schema: 'cadence-vector-frame-scenes', schemaVersion: 2, status: 'complete',
  completedAt: new Date().toISOString(), elapsedMilliseconds: performance.now() - started,
  analysisWidth, cellSize, sourceFps: reference.fps, referenceSha256: hash(referenceBytes), codeHashes,
  settings: { flowWindow: 25, levels: 4, roundTrip: 1.5, textureFraction: .005, groupingTolerance: tolerance, splitSubtleMotion: true, splitDistantRegions: false, workers: 1 },
  meaning: 'Per-frame motion candidates only, NOT artwork layers, stable identities, ownership, or segmentation accuracy. Every existing candidate is grouped regardless of confidence or motion at other times; unsupported cells remain unknown. No hole filling, extraction, or interpolation. Mode counts are per-frame distributions, never a count of scene layers. Source pixels are decoded/resized 8-bit analysis inputs, not exact browser float-resize parity.',
  confidenceCodes: { 0: 'missing measurement', 1: 'mixed candidate', 2: 'coherent candidate' },
  controls: { rapidReversalPreserved: true, disconnectedEqualVelocitiesGrouped: true,
    mixedOnlyCandidatesAssigned: true, easedVelocityAndStopsFollowCurrentFrame: true,
    mixedAndCoherentCandidatesGroupTogether: true, unknownCellsPreserved: true, unchangedRawInput: true }, scenes }
await writeFile(output, JSON.stringify(report, null, 2) + '\n')
console.log(`Six-scene frame-local audit: ${output}`)
