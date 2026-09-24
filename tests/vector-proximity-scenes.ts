// Spatial on/off audit: node --import tsx tests/vector-proximity-scenes.ts
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { readFile, writeFile } from 'node:fs/promises'
import { basename, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { initOpenCV } from '@banou/opencv-wasm'
import { analysisFrame, discoverFrames, readFrameSnapshot } from '../src/io.ts'
import { estimateVectorCandidates, poolVectorCandidates } from '../src/vector-candidates.ts'
import { groupFrameVectors } from '../src/vector-frame-groups.ts'
import type { MotionGrid } from '../src/regional-types.ts'
import type { RegionalSupportSequence } from '../src/regions.ts'
import type { AnalysisFrame } from '../src/types.ts'

assert.equal(process.argv.length, 2, 'Expected: node --import tsx tests/vector-proximity-scenes.ts')
const root = fileURLToPath(new URL('../', import.meta.url)), directory = join(root, 'test/out/layers-market-pan/diagnostics')
const hash = (value: string | Uint8Array) => createHash('sha256').update(value).digest('hex')
const inputBytes = await readFile(join(directory, 'vector-character-motion.json'))
const input = JSON.parse(inputBytes.toString()) as {
  sources: { file: string; sha256: string }[]
  results: { width: number; sourcePair: number; grid?: MotionGrid }[]
}
const files = ['tests/vector-proximity-scenes.ts', 'src/vector-frame-groups.ts', 'src/vector-proximity.ts',
  'src/vector-modes.ts', 'src/vector-candidates.ts', 'src/flow.ts', 'src/io.ts', 'src/regional-types.ts', 'src/types.ts', 'package-lock.json']
const codeHashes = []
for (const file of files) codeHashes.push({ file, sha256: hash(await readFile(join(root, file))) })
const rois = { actorsLeft: [256, 580, 580, 1020], actorRight: [1310, 472, 1504, 697], wall: [450, 80, 1000, 430] } as const
const tolerance = .75, proximityGap = 4
type Groups = ReturnType<typeof groupFrameVectors>
const settings = (splitDistantRegions: boolean) => ({ tolerance, proximityGap, splitSubtleMotion: true, splitDistantRegions })
function resultHash(result: Groups): string {
  const fingerprint = createHash('sha256').update(JSON.stringify(result.options))
  for (const frame of result.frames) {
    fingerprint.update(new Uint8Array(frame.labels.buffer, frame.labels.byteOffset, frame.labels.byteLength))
    fingerprint.update(frame.confidence); fingerprint.update(JSON.stringify(frame.observations))
  }
  return fingerprint.digest('hex')
}
function distribution(values: number[]) {
  const sorted = [...values].sort((a, b) => a - b), histogram: Record<number, number> = {}
  for (const value of sorted) histogram[value] = (histogram[value] ?? 0) + 1
  const at = (q: number) => sorted[Math.floor((sorted.length - 1) * q)] ?? 0
  return { minimum: at(0), median: at(.5), p90: at(.9), maximum: at(1), histogram }
}
function compare(sequence: RegionalSupportSequence, baseline: Groups, spatial: Groups) {
  assert.equal(spatial.frames.length, baseline.frames.length)
  let supported = 0, relabeled = 0, additionalGroups = 0
  const perFrame = []
  for (const [frame, old] of baseline.frames.entries()) {
    const current = spatial.frames[frame], grid = sequence.pairs[frame].grids[0], observed = new Set<number>()
    assert.deepEqual(current.confidence, old.confidence, 'Spatial grouping cannot change measurement confidence')
    assert.deepEqual(current.observations[0], old.observations[0], 'Dominant background ID, cells, representative and counts must remain exact')
    let frameSupported = 0, frameRelabeled = 0
    for (const [index, cell] of grid.cells.entries()) {
      assert.equal(current.labels[index] >= 0, cell.dx !== null, 'Every candidate must survive, and missing cells remain unknown')
      assert.equal(current.labels[index] === 0, old.labels[index] === 0, 'No cell may enter or leave the dominant background')
      assert.equal(current.confidence[index], cell.dx === null ? 0 : cell.coherent ? 2 : 1)
      if (cell.dx !== null) frameSupported++
      if (current.labels[index] !== old.labels[index]) frameRelabeled++
    }
    for (const observation of current.observations) {
      const parent = old.observations.find(group => group.id === observation.motionId)
      assert(parent, 'Every spatial group has an existing motion parent')
      assert.equal(observation.dx, parent.dx); assert.equal(observation.dy, parent.dy)
      assert.equal(observation.strongCells, observation.cells.filter(cell => grid.cells[cell].coherent).length)
      assert(observation.cells.length > 0)
      for (const cell of observation.cells) {
        assert(!observed.has(cell)); observed.add(cell)
        assert.equal(current.labels[cell], observation.id)
        assert.equal(old.labels[cell], parent.id, 'Proximity cannot merge or cross existing motion families')
        assert(Math.hypot(grid.cells[cell].dx! - observation.dx, grid.cells[cell].dy! - observation.dy) <= tolerance + 1e-9)
      }
    }
    assert.equal(observed.size, frameSupported)
    const added = current.observations.length - old.observations.length
    assert(added >= 0)
    supported += frameSupported; relabeled += frameRelabeled; additionalGroups += added
    perFrame.push({ frame: old.frame, baselineGroups: old.observations.length, spatialGroups: current.observations.length,
      additionalGroups: added, relabeledCandidates: frameRelabeled, supported: frameSupported,
      backgroundCells: old.observations[0]?.cells.length ?? 0,
      backgroundSha256: hash(JSON.stringify(old.observations[0] ?? null)) })
  }
  return { supported, assigned: supported, relabeledCandidates: relabeled, additionalGroups,
    baselineGroupCounts: distribution(perFrame.map(frame => frame.baselineGroups)),
    spatialGroupCounts: distribution(perFrame.map(frame => frame.spatialGroups)), perFrame,
    checks: { allCandidatesConserved: true, unknownCellsUnchanged: true, confidenceUnchanged: true,
      dominantBackgroundExactlyUnchanged: true, velocityRepresentativesUnchanged: true, velocityRadiusBounded: true,
      noMotionFamilyMerges: true, observationCellsPartitionLabels: true } }
}

function components(cells: number[], grid: MotionGrid): number[][] {
  const remaining = new Set(cells), result: number[][] = []
  for (const first of cells) {
    if (!remaining.delete(first)) continue
    const component = [first]
    for (let cursor = 0; cursor < component.length; cursor++) {
      const index = component[cursor], x = index % grid.columns, y = Math.floor(index / grid.columns)
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        if ((!dx && !dy) || x + dx < 0 || x + dx >= grid.columns || y + dy < 0 || y + dy >= grid.rows) continue
        const next = (y + dy) * grid.columns + x + dx
        if (remaining.delete(next)) component.push(next)
      }
    }
    result.push(component.sort((a, b) => a - b))
  }
  return result.sort((a, b) => b.length - a.length || a[0] - b[0])
}
function gap(a: number[], b: number[], grid: MotionGrid): number {
  let minimum = Infinity
  for (const one of a) for (const two of b) {
    const c = grid.cells[one], d = grid.cells[two]
    const dx = Math.max(0, Math.max(c.x, d.x) - Math.min(c.x + c.width, d.x + d.width))
    const dy = Math.max(0, Math.max(c.y, d.y) - Math.min(c.y + c.height, d.y + d.height))
    minimum = Math.min(minimum, Math.max(dx, dy))
  }
  return minimum / grid.cellSize
}
function connectivityGap(parts: number[][], grid: MotionGrid): number {
  if (parts.length < 2) return 0
  const joined = new Set([0]), pending = new Set(parts.map((_, index) => index).slice(1))
  let required = 0
  while (pending.size) {
    let nearest = -1, distance = Infinity
    for (const one of joined) for (const two of pending) {
      const candidate = gap(parts[one], parts[two], grid)
      if (candidate < distance) { nearest = two; distance = candidate }
    }
    required = Math.max(required, distance); joined.add(nearest); pending.delete(nearest)
  }
  return required
}
function footprint(cells: number[], grid: MotionGrid, scale: number) {
  const selected = cells.map(index => grid.cells[index])
  return { count: cells.length, cells,
    sourceBounds: { x: Math.min(...selected.map(cell => cell.x)) * scale,
      y: Math.min(...selected.map(cell => cell.y)) * scale,
      right: Math.max(...selected.map(cell => cell.x + cell.width)) * scale,
      bottom: Math.max(...selected.map(cell => cell.y + cell.height)) * scale } }
}

const results = []
for (const saved of input.results.filter(result => result.grid && result.sourcePair >= 80)) {
  const grid = saved.grid!, before = hash(JSON.stringify(grid)), width = saved.width
  const height = Math.max(...grid.cells.map(cell => cell.y + cell.height)), scale = 1920 / width
  const sequence = { width, height, frameCount: 2, pairs: [{ frame: 0, flow: { width, height }, grids: [grid] }] }
  const baseline = groupFrameVectors(sequence, settings(false)), spatial = groupFrameVectors(sequence, settings(true))
  const comparison = compare(sequence, baseline, spatial), output = baseline.frames[0], refined = spatial.frames[0]
  assert.equal(resultHash(groupFrameVectors(sequence, settings(true))), resultHash(spatial))
  const select = (roi: readonly number[]) => grid.cells.flatMap((cell, index) => {
    const x = (cell.x + cell.width / 2) * scale, y = (cell.y + cell.height / 2) * scale
    return cell.dx !== null && x >= roi[0] && x < roi[2] && y >= roi[1] && y < roi[3] ? [index] : []
  })
  const left = select(rois.actorsLeft), right = select(rois.actorRight), wall = select(rois.wall)
  const wallCounts = new Map<number, number>()
  for (const cell of wall) wallCounts.set(output.labels[cell], (wallCounts.get(output.labels[cell]) ?? 0) + 1)
  const backgroundId = [...wallCounts].sort((a, b) => b[1] - a[1])[0]?.[0] ?? -1
  const backgroundCells = output.observations.find(group => group.id === backgroundId)?.cells ?? []
  const shared = output.observations.flatMap(group => {
    const leftCells = left.filter(cell => output.labels[cell] === group.id)
    const rightCells = right.filter(cell => output.labels[cell] === group.id)
    if (group.id === backgroundId || !leftCells.length || !rightCells.length) return []
    const parts = components(group.cells, grid), leftParts = components(leftCells, grid), rightParts = components(rightCells, grid)
    const leftLabels = [...new Set(leftCells.map(cell => refined.labels[cell]))]
    const rightLabels = [...new Set(rightCells.map(cell => refined.labels[cell]))]
    const separated = leftLabels.every(label => !rightLabels.includes(label))
    if (group.id === 1) assert(separated, 'Distant supported actor regions must no longer share a spatial group')
    if (group.id === 1 && [94, 103].includes(saved.sourcePair)) {
      assert.equal(leftLabels.length, 1, 'Nearby fragments of the left actor group remain together')
      assert.equal(rightLabels.length, 1, 'Nearby fragments of the right actor remain together')
    }
    return [{ id: group.id, dx: group.dx, dy: group.dy, count: group.cells.length,
      spatialLeftLabels: leftLabels, spatialRightLabels: rightLabels, separated,
      left: footprint(leftCells, grid, scale), right: footprint(rightCells, grid, scale),
      minimumActorGapCellsLinf: gap(leftCells, rightCells, grid),
      leftMinimumConnectivityGapCellsLinf: connectivityGap(leftParts, grid),
      rightMinimumConnectivityGapCellsLinf: connectivityGap(rightParts, grid),
      components: parts.map(cells => ({ ...footprint(cells, grid, scale),
        leftCells: cells.filter(cell => leftCells.includes(cell)).length,
        rightCells: cells.filter(cell => rightCells.includes(cell)).length })) }]
  })
  assert.equal(hash(JSON.stringify(grid)), before, 'Footprint diagnosis must not mutate source vectors')
  assert.equal(output.labels.filter(label => label >= 0).length, grid.cells.filter(cell => cell.dx !== null).length)
  results.push({ width, height, sourcePair: saved.sourcePair,
    outputFramesAt60: { first: Math.ceil(saved.sourcePair * 60 * 1001 / 24000), last: Math.ceil((saved.sourcePair + 1) * 60 * 1001 / 24000) - 1 },
    backgroundId, backgroundCellCount: backgroundCells.length, backgroundCellsSha256: hash(JSON.stringify(backgroundCells)),
    groupCount: output.observations.length, spatialGroupCount: refined.observations.length,
    baselineSha256: resultHash(baseline), spatialSha256: resultHash(spatial), comparison,
    gridSha256: before, sharedActorGroups: shared })
  console.log(JSON.stringify({ width, pair: saved.sourcePair, shared: shared.map(group => ({ id: group.id,
    left: group.left.count, right: group.right.count, betweenGapLinf: group.minimumActorGapCellsLinf,
    internalLeftGapLinf: group.leftMinimumConnectivityGapCellsLinf, internalRightGapLinf: group.rightMinimumConnectivityGapCellsLinf,
    components: group.components.map(component => component.count) })) }))
}
const targetFixtures = results.filter(result => [94, 103].includes(result.sourcePair))
assert.deepEqual(targetFixtures.map(result => `${result.width}:${result.sourcePair}`).sort(), ['320:103', '320:94', '640:103', '640:94'])
for (const fixture of targetFixtures) {
  const actors = fixture.sharedActorGroups.find(group => group.id === 1)
  assert(actors, `Missing shared actor parent in width${fixture.width} pair${fixture.sourcePair}`)
  assert(actors.left.count > 0 && actors.right.count > 0, 'Both actor fixtures must contain actual shared-parent samples')
  assert(actors.separated)
  assert.equal(actors.spatialLeftLabels.length, 1); assert.equal(actors.spatialRightLabels.length, 1)
}
const referenceBytes = await readFile(join(root, 'test/reference/scenes.json'))
const reference = JSON.parse(referenceBytes.toString()) as {
  fps: string; scenes: { name: string; frameCount: number; frames: { file: string; sha256: string }[] }[]
}
const priorAudit = JSON.parse(await readFile(join(directory, 'vector-frame-scenes.json'), 'utf8')) as {
  scenes: { scene: string; inputSha256: string; sourceFingerprint: string; perFrame: { modes: number }[] }[]
}
const sceneNames = ['street-busy', 'market-pan', 'cart-parallax', 'long-pan', 's1-day-pan', 's1-day-busy']
const scenes = [], analysisWidth = 320, started = performance.now()
await initOpenCV()
for (const name of sceneNames) {
  const sceneStarted = performance.now(), expected = reference.scenes.find(scene => scene.name === name)
  assert(expected, `Missing reference for ${name}`)
  const paths = await discoverFrames(join(root, 'work/shots', name))
  assert.equal(paths.length, expected.frameCount)
  const frames: AnalysisFrame[] = [], sources: { file: string; sha256: string; analysisSha256: string }[] = []
  for (const [index, path] of paths.entries()) {
    const snapshot = await readFrameSnapshot(path), frame = analysisFrame(snapshot.frame, analysisWidth)
    assert.equal(basename(path), expected.frames[index].file)
    assert.equal(snapshot.sha256, expected.frames[index].sha256, `${name} source${index}`)
    frames.push(frame); sources.push({ file: basename(path), sha256: snapshot.sha256, analysisSha256: hash(frame.data) })
    if (index === 0 || (index + 1) % 40 === 0) console.log(`${name}: decode ${index + 1}/${paths.length}`)
  }
  const { width, height } = frames[0]
  const sequence: RegionalSupportSequence = { width, height, frameCount: frames.length, pairs: [] }
  const timing = { decode: performance.now() - sceneStarted, estimation: 0, baselineGrouping: 0, spatialGrouping: 0, repeatedSpatialGrouping: 0 }
  let tick = performance.now()
  for (let frame = 0; frame < frames.length - 1; frame++) {
    const flow = estimateVectorCandidates(frames[frame], frames[frame + 1])
    sequence.pairs.push({ frame, flow: { width, height }, grids: [poolVectorCandidates(flow, 8)] })
    if (frame === 0 || (frame + 1) % 40 === 0) console.log(`${name}: motion pairs ${frame + 1}/${frames.length - 1}`)
  }
  timing.estimation = performance.now() - tick
  for (const [index, frame] of frames.entries()) assert.equal(hash(frame.data), sources[index].analysisSha256)
  const rawSha256 = hash(JSON.stringify(sequence)), sourceFingerprint = hash(JSON.stringify(sources))
  const prior = priorAudit.scenes.find(scene => scene.scene === name && scene.sourceFingerprint === sourceFingerprint)
  if (prior) assert.equal(rawSha256, prior.inputSha256, 'Compare the same frozen candidate input')
  tick = performance.now()
  const baseline = groupFrameVectors(sequence, settings(false))
  timing.baselineGrouping = performance.now() - tick
  if (prior) assert.deepEqual(baseline.frames.map(frame => frame.observations.length), prior.perFrame.map(frame => frame.modes), 'Disabling proximity preserves prior subtle-motion grouping')
  tick = performance.now()
  const spatial = groupFrameVectors(sequence, settings(true))
  timing.spatialGrouping = performance.now() - tick
  const spatialSha256 = resultHash(spatial), checks = compare(sequence, baseline, spatial)
  tick = performance.now()
  assert.equal(resultHash(groupFrameVectors(sequence, settings(true))), spatialSha256, 'Spatial output must be deterministic')
  timing.repeatedSpatialGrouping = performance.now() - tick
  assert.equal(hash(JSON.stringify(sequence)), rawSha256)
  scenes.push({ scene: name, width, height, frameCount: frames.length, pairCount: sequence.pairs.length,
    sources, sourceFingerprint, rawSha256, baselineSha256: resultHash(baseline), spatialSha256,
    timingMilliseconds: timing, elapsedMilliseconds: performance.now() - sceneStarted, ...checks,
    checks: { ...checks.checks, rawGridsUnchanged: true, sourcePixelsUnchanged: true, sourceHashesMatch: true,
      deterministicOutput: true, baselineMatchesPriorAudit: Boolean(prior) } })
  console.log(`${name}: ${checks.supported}/${checks.supported} candidates retained, background exactly unchanged; groups ${checks.baselineGroupCounts.minimum}/${checks.baselineGroupCounts.median}/${checks.baselineGroupCounts.maximum} -> ${checks.spatialGroupCounts.minimum}/${checks.spatialGroupCounts.median}/${checks.spatialGroupCounts.maximum}; ${checks.relabeledCandidates} relabeled`)
}
for (const entry of codeHashes) assert.equal(hash(await readFile(join(root, entry.file))), entry.sha256, `Code changed during audit: ${entry.file}`)
await writeFile(join(directory, 'vector-proximity-scenes.json'), JSON.stringify({
  schema: 'cadence-vector-proximity-scenes', schemaVersion: 2, completedAt: new Date().toISOString(),
  elapsedMilliseconds: performance.now() - started, inputSha256: hash(inputBytes), codeHashes,
  sourceFps: reference.fps, referenceSha256: hash(referenceBytes), sources: input.sources, rois,
  settings: { ...settings(true), analysisWidth, cellSize: 8 },
  meaning: 'Diagnostic footprints of motion proposals, not pixel silhouettes or ground-truth ownership. Fixed late-shot actor boxes annotate evidence only; production grouping receives no ROIs. Background identity in fixture annotations is the modal wall label; the exact preservation contract covers dominant group0, not semantic classification. Gap fields suffixed Linf measure empty cell widths in Chebyshev distance; production proximity uses Euclidean rectangle distance. Tiny families without two supported anchors may remain shared, and are reported rather than claimed resolved.',
  checks: { rawGridsUnchanged: true, allCandidatesRetained: true, dominantBackgroundExactlyUnchanged: true,
    distantSupportedActorsSeparated: true, nearbyActorFragmentsRetained: true }, results, scenes,
}, null, 2) + '\n')
