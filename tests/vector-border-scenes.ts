// Six-shot regression for observed-pixel border-motion refinement.
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { readFile, writeFile } from 'node:fs/promises'
import { basename, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { initOpenCV } from '@banou/opencv-wasm'
import { analysisFrame, discoverFrames, readFrameSnapshot } from '../src/io.ts'
import { estimateVectorCandidates, poolVectorCandidates } from '../src/vector-candidates.ts'
import { groupFrameVectors } from '../src/vector-frame-groups.ts'
import { refineVectorBorders } from '../src/vector-border.ts'
import type { VectorBorderScore } from '../src/vector-border.ts'
import type { AnalysisFrame } from '../src/types.ts'
import type { RegionalSupportSequence } from '../src/regions.ts'

assert.equal(process.argv.length, 2)
const root = fileURLToPath(new URL('../', import.meta.url)), directory = join(root, 'test/out/layers-market-pan/diagnostics')
const hash = (value: string | Uint8Array) => createHash('sha256').update(value).digest('hex')
type EvidenceFrame = Omit<AnalysisFrame, 'data'> & { data: Uint8Array | Float32Array }
function filtered(frame: AnalysisFrame): EvidenceFrame {
  const weights = [1, 4, 6, 4, 1], data = new Float32Array(frame.data.length)
  for (let y = 2; y < frame.height - 2; y++) for (let x = 2; x < frame.width - 2; x++) for (let c = 0; c < 3; c++) {
    let sum = 0
    for (let j = -2; j <= 2; j++) for (let i = -2; i <= 2; i++) sum += frame.data[((y + j) * frame.width + x + i) * 3 + c] * weights[i + 2] * weights[j + 2]
    data[(y * frame.width + x) * 3 + c] = sum / 256
  }
  return { ...frame, data }
}
function checkScore(a: EvidenceFrame, b: EvidenceFrame, box: { x: number; y: number; width: number; height: number },
  original: { dx: number; dy: number }, reference: { dx: number; dy: number }, margin: number, measured: VectorBorderScore) {
  const velocities = [original, reference], errors = velocities.map(() => ({ absolute: 0, square: 0 }))
  let pixels = 0, candidateVisible = 0
  for (let y = Math.max(margin, box.y); y < Math.min(a.height - margin, box.y + box.height); y++) {
    for (let x = Math.max(margin, box.x); x < Math.min(a.width - margin, box.x + box.width); x++) {
      const supported = velocities.map(v => x + v.dx >= margin && x + v.dx <= b.width - 1 - margin && y + v.dy >= margin && y + v.dy <= b.height - 1 - margin)
      if (supported[0]) candidateVisible++
      if (!supported.every(Boolean)) continue
      pixels++
      for (const [index, v] of velocities.entries()) {
        const qx = x + v.dx, qy = y + v.dy, x0 = Math.floor(qx), y0 = Math.floor(qy), fx = qx - x0, fy = qy - y0
        for (let c = 0; c < 3; c++) {
          const sample = (px: number, py: number) => b.data[(py * b.width + px) * 3 + c]
          const x1 = Math.min(b.width - 1, x0 + 1), y1 = Math.min(b.height - 1, y0 + 1)
          const value = (sample(x0, y0) * (1 - fx) + sample(x1, y0) * fx) * (1 - fy)
            + (sample(x0, y1) * (1 - fx) + sample(x1, y1) * fx) * fy
          const error = a.data[(y * a.width + x) * 3 + c] - value
          errors[index].absolute += Math.abs(error); errors[index].square += error * error
        }
      }
    }
  }
  assert.equal(pixels, measured.compared); assert.equal(candidateVisible, measured.candidateVisible)
  for (const [index, model] of [measured.candidate, measured.reference].entries()) {
    assert(Math.abs(errors[index].absolute / (pixels * 3 || 1) - model.mae) < 1e-8)
    assert(Math.abs(errors[index].square / (pixels * 3 || 1) - model.mse) < 1e-8)
  }
}
const codeFiles = ['tests/vector-border-scenes.ts', 'src/vector-border.ts', 'src/vector-candidates.ts', 'src/vector-frame-groups.ts',
  'src/vector-proximity.ts', 'src/vector-modes.ts', 'src/flow.ts', 'src/io.ts', 'src/regional-types.ts', 'package-lock.json']
const codeHashes = []
for (const file of codeFiles) codeHashes.push({ file, sha256: hash(await readFile(join(root, file))) })
const referenceBytes = await readFile(join(root, 'test/reference/scenes.json'))
const reference = JSON.parse(referenceBytes.toString()) as { scenes: { name: string; frameCount: number; frames: { file: string; sha256: string }[] }[] }
const prior = JSON.parse(await readFile(join(directory, 'vector-proximity-scenes.json'), 'utf8')) as {
  scenes: { scene: string; sourceFingerprint: string; rawSha256: string }[]
}
const names = ['street-busy', 'market-pan', 'cart-parallax', 'long-pan', 's1-day-pan', 's1-day-busy']
const scenes = [], started = performance.now()
await initOpenCV()
for (const name of names) {
  const tick = performance.now(), expected = reference.scenes.find(scene => scene.name === name)!
  const paths = await discoverFrames(join(root, 'work/shots', name)), frames: AnalysisFrame[] = [], sources = []
  assert(expected); assert.equal(paths.length, expected.frameCount)
  for (const [index, path] of paths.entries()) {
    const snapshot = await readFrameSnapshot(path), frame = analysisFrame(snapshot.frame, 320)
    assert.equal(basename(path), expected.frames[index].file); assert.equal(snapshot.sha256, expected.frames[index].sha256)
    frames.push(frame); sources.push({ file: basename(path), sha256: snapshot.sha256, analysisSha256: hash(frame.data) })
  }
  const { width, height } = frames[0], sequence: RegionalSupportSequence = { width, height, frameCount: frames.length, pairs: [] }
  const perFrame = []
  for (let frame = 0; frame < frames.length - 1; frame++) {
    const a = frames[frame], b = frames[frame + 1], flow = estimateVectorCandidates(a, b), grid = poolVectorCandidates(flow, 8)
    const rawSha256 = hash(JSON.stringify(grid)), flowHash = hash(new Uint8Array(flow.vectors.buffer)), validHash = hash(flow.valid)
    const one = { width, height, frameCount: 2, pairs: [{ frame: 0, flow: { width, height }, grids: [grid] }] }
    const rawGroups = groupFrameVectors(one).frames[0]
    const coarse = groupFrameVectors(one, { splitSubtleMotion: false, splitDistantRegions: false }).frames[0]
    const interior = (index: number) => {
      const c = grid.cells[index]
      return Math.min(c.x, c.x + c.dx!) >= 16 && Math.min(c.y, c.y + c.dy!) >= 16
        && Math.max(c.x + c.width, c.x + c.width + c.dx!) <= width - 16
        && Math.max(c.y + c.height, c.y + c.height + c.dy!) <= height - 16
    }
    const protectedCells = new Set<number>(), remaining = new Set(coarse.observations.flatMap(group => group.cells))
    while (remaining.size) {
      const first = remaining.values().next().value!, cells = [first]
      remaining.delete(first)
      for (let cursor = 0; cursor < cells.length; cursor++) {
        const cell = cells[cursor], x = cell % grid.columns, y = Math.floor(cell / grid.columns)
        for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
          if (x + dx < 0 || x + dx >= grid.columns || y + dy < 0 || y + dy >= grid.rows) continue
          const next = (y + dy) * grid.columns + x + dx
          if (coarse.labels[next] === coarse.labels[first] && remaining.delete(next)) cells.push(next)
        }
      }
      if (cells.some(index => grid.cells[index].coherent && interior(index))) for (const cell of cells) protectedCells.add(cell)
    }
    const refined = refineVectorBorders(a, b, grid), corrections = new Map(refined.corrections.map(correction => [correction.cell, correction]))
    assert.equal(corrections.size, refined.corrections.length)
    assert.deepEqual(refineVectorBorders(a, b, grid), refined)
    if (corrections.size) {
      assert.deepEqual(refined.grid.refinement, { originalCells: grid.cells, correctedCells: [...corrections.keys()] })
      assert.notEqual(refined.grid.refinement!.originalCells, grid.cells)
    } else assert.equal(refined.grid.refinement, undefined)
    const refinedGroups = groupFrameVectors({ ...one, pairs: [{ ...one.pairs[0], grids: [refined.grid] }] }).frames[0]
    const refinedCoarse = groupFrameVectors({ ...one, pairs: [{ ...one.pairs[0], grids: [refined.grid] }] }, { splitSubtleMotion: false, splitDistantRegions: false }).frames[0]
    const untouchedPartition = (groups: typeof rawGroups) => groups.observations
      .map(group => group.cells.filter(cell => !corrections.has(cell)).toSorted((a, b) => a - b))
      .filter(cells => cells.length).sort((a, b) => a[0] - b[0])
    assert.deepEqual(untouchedPartition(refinedCoarse), untouchedPartition(coarse), `Coarse partition changed in ${name} pair${frame}`)
    const partitionChanges = rawGroups.observations.flatMap(group => {
      const cells = group.cells.filter(cell => !corrections.has(cell)).toSorted((a, b) => a - b)
      if (!cells.length) return []
      const afterIds = new Set(cells.map(cell => refinedGroups.labels[cell]))
      const after = refinedGroups.observations.filter(group => afterIds.has(group.id)).map(group => ({
        id: group.id, cells: group.cells.filter(cell => !corrections.has(cell)).toSorted((a, b) => a - b),
      }))
      if (after.length === 1 && JSON.stringify(after[0].cells) === JSON.stringify(cells)) return []
      return [{ beforeId: group.id, containsDominant: group.id === 0,
        coherentInteriorWitnesses: cells.filter(cell => grid.cells[cell].coherent && interior(cell)).length,
        affectedCoherentCells: cells.filter(cell => grid.cells[cell].coherent).length,
        affectedWeakCells: cells.filter(cell => !grid.cells[cell].coherent).length,
        before: cells.map(cell => ({ cell, ...grid.cells[cell], interior: interior(cell) })), after }]
    })
    assert.equal(partitionChanges.length, 0, `Approved unchanged-cell partition changed in ${name} pair${frame}`)
    for (const [before, after] of [[coarse, refinedCoarse], [rawGroups, refinedGroups]]) {
      assert.deepEqual(before.confidence, after.confidence)
      assert.equal(after.observations.length, before.observations.filter(group => group.id === 0 || group.cells.some(cell => !corrections.has(cell))).length)
      for (const group of before.observations) {
        const cells = (group.id === 0 ? [...new Set([...group.cells, ...corrections.keys()])] : group.cells.filter(cell => !corrections.has(cell))).sort((a, b) => a - b)
        const actual = after.observations.find(value => value.id === group.id)
        if (!cells.length) { assert.equal(actual, undefined); continue }
        assert.deepEqual(actual, { ...group, cells, strongCells: cells.filter(cell => grid.cells[cell].coherent).length })
      }
      for (const [cell, id] of before.labels.entries()) {
        assert.equal(after.labels[cell], corrections.has(cell) ? 0 : id)
        if (id < 0) continue
        const group = after.observations.find(group => group.id === after.labels[cell])!, vector = refined.grid.cells[cell]
        assert(Math.hypot(vector.dx! - group.dx, vector.dy! - group.dy) <= .75 + 1e-9)
      }
    }
    let descriptorFrames: EvidenceFrame[] | undefined
    let measured = 0
    for (const [cell, old] of grid.cells.entries()) {
      const replacement = refined.grid.cells[cell], correction = corrections.get(cell)
      assert.equal(old.dx !== null, replacement.dx !== null)
      assert.equal(rawGroups.labels[cell] >= 0, refinedGroups.labels[cell] >= 0)
      assert.equal(rawGroups.confidence[cell], refinedGroups.confidence[cell])
      if (rawGroups.labels[cell] === 0) assert.equal(refinedGroups.labels[cell], 0, 'Dominant support must keep its identity')
      if (coarse.labels[cell] === 0) assert.equal(refinedCoarse.labels[cell], 0)
      if (old.dx !== null) measured++
      if (!correction) { assert.deepEqual(replacement, old); continue }
      assert(old.dx !== null && old.dy !== null && !interior(cell) && !protectedCells.has(cell))
      assert.deepEqual(correction.original, { dx: old.dx, dy: old.dy })
      assert.deepEqual(correction.replacement, { dx: coarse.observations[0].dx, dy: coarse.observations[0].dy })
      assert.deepEqual(replacement, { ...old, ...correction.replacement })
      assert.equal(refinedGroups.labels[cell], 0, 'A corrected cell must join the dominant approved group')
      assert.equal(refinedCoarse.labels[cell], 0)
      assert.equal(correction.footprint.compared, correction.footprint.candidateVisible)
      for (const [score, minimum, maximum] of [[correction.footprint, 8, 4], [correction.context, 32, 8]] as const) {
        assert(score.compared >= minimum && score.reference.mae <= maximum)
        assert(score.candidate.mae - score.reference.mae >= .5)
        assert(score.reference.mae <= score.candidate.mae * .5 && score.reference.mse <= score.candidate.mse * .5)
      }
      const receipts = [{ measurements: [correction.footprint, correction.context], margin: correction.filterRadius ?? 0 }]
      if (correction.filterRadius) {
        assert.equal(correction.filterRadius, 2); assert(correction.rawFootprint && correction.rawContext)
        assert.equal(correction.rawFootprint.compared, correction.rawFootprint.candidateVisible)
        assert(correction.rawFootprint.reference.mae > 4)
        for (const [score, minimum, maximum] of [[correction.rawFootprint, 8, Infinity], [correction.rawContext, 32, 8]] as const) {
          assert(score.compared >= minimum && score.reference.mae <= maximum && score.candidate.mae - score.reference.mae >= .5)
          assert(score.reference.mae <= score.candidate.mae * .5 && score.reference.mse <= score.candidate.mse * .5)
        }
        receipts.push({ measurements: [correction.rawFootprint, correction.rawContext], margin: 0 })
        descriptorFrames ??= [filtered(a), filtered(b)]
      } else { assert.equal(correction.rawFootprint, undefined); assert.equal(correction.rawContext, undefined) }
      const boxes = [{ x: old.x, y: old.y, width: old.width, height: old.height },
        { x: Math.floor(old.x + old.width / 2 - 12), y: Math.floor(old.y + old.height / 2 - 12), width: 24, height: 24 }]
      for (const receipt of receipts) for (const [index, measurement] of receipt.measurements.entries()) {
        const [sampleA, sampleB] = receipt.margin ? descriptorFrames! : [a, b]
        checkScore(sampleA, sampleB, boxes[index], correction.original, correction.replacement, receipt.margin, measurement)
      }
    }
    assert.equal(hash(JSON.stringify(grid)), rawSha256); assert.equal(hash(new Uint8Array(flow.vectors.buffer)), flowHash); assert.equal(hash(flow.valid), validHash)
    assert.equal(hash(a.data), sources[frame].analysisSha256); assert.equal(hash(b.data), sources[frame + 1].analysisSha256)
    sequence.pairs.push({ frame, flow: { width, height }, grids: [grid] })
    perFrame.push({ frame, measured, protectedCells: protectedCells.size, baselineModes: rawGroups.observations.length,
      refinedModes: refinedGroups.observations.length, rawSha256, refinedSha256: hash(JSON.stringify(refined.grid)), corrections: refined.corrections,
      partitionChanges })
    if (partitionChanges.some(change => change.containsDominant || change.coherentInteriorWitnesses > 0)) {
      console.log(`${name} pair${frame}: REVIEW ${partitionChanges.length} partition changes affect a dominant or coherent-interior group`)
    }
    if (frame === 0 || (frame + 1) % 40 === 0) console.log(`${name}: checked ${frame + 1}/${frames.length - 1}`)
  }
  const rawSha256 = hash(JSON.stringify(sequence)), sourceFingerprint = hash(JSON.stringify(sources))
  const previous = prior.scenes.find(scene => scene.scene === name)!
  assert(previous); assert.equal(previous.sourceFingerprint, sourceFingerprint); assert.equal(previous.rawSha256, rawSha256)
  const correctedCells = perFrame.reduce((sum, frame) => sum + frame.corrections.length, 0)
  const descriptorCorrectedCells = perFrame.reduce((sum, frame) => sum + frame.corrections.filter(correction => correction.filterRadius).length, 0)
  const measured = perFrame.reduce((sum, frame) => sum + frame.measured, 0)
  scenes.push({ scene: name, width, height, frameCount: frames.length, measured, correctedCells, descriptorCorrectedCells,
    correctedPairs: perFrame.filter(frame => frame.corrections.length).length,
    partitionChangedPairs: perFrame.filter(frame => frame.partitionChanges.length).length,
    protectedPartitionChangedPairs: perFrame.filter(frame => frame.partitionChanges.some(change => change.containsDominant || change.coherentInteriorWitnesses > 0)).map(frame => frame.frame),
    changedModeCounts: perFrame.filter(frame => frame.baselineModes !== frame.refinedModes).map(frame => ({ frame: frame.frame, before: frame.baselineModes, after: frame.refinedModes })),
    sources, sourceFingerprint, rawSha256, elapsedMilliseconds: performance.now() - tick, perFrame })
  console.log(`${name}: ${correctedCells}/${measured} candidates corrected; all coverage and protected interior-group vectors unchanged`)
}
const market = scenes.find(scene => scene.scene === 'market-pan')!
for (const [frame, cells] of [[16, [400, 440, 480]], [17, [560]], [19, [800, 801]], [40, [280]], [46, [760, 800]], [52, [760]]] as const) {
  const corrections = market.perFrame[frame].corrections.map(correction => correction.cell)
  assert(cells.every(cell => corrections.includes(cell)), 'Diagnosed native false strips must actually be corrected')
}
for (const frame of [0, 20, 94, 103, 100, 106, 101, 107]) assert.equal(market.perFrame[frame].corrections.length, 0)
for (const entry of codeHashes) assert.equal(hash(await readFile(join(root, entry.file))), entry.sha256)
await writeFile(join(directory, 'vector-border-scenes.json'), JSON.stringify({
  schema: 'cadence-vector-border-scenes', completedAt: new Date().toISOString(), codeHashes, referenceSha256: hash(referenceBytes),
  elapsedMilliseconds: performance.now() - started, settings: { analysisWidth: 320, cellSize: 8, workers: 1 },
  meaning: 'A derived vector grid corrects explicitly reported border candidates only. Frozen original grid provenance preserves exact original grouping IDs and motion models; only listed corrections transfer into dominant0. Empty groups may disappear without renumbering remaining IDs. Original vectors, frames, measurement coverage, confidence, every unreported vector and every coherent-interior-supported connected component vector remain unchanged. Components use8-neighbor connectivity within frozen coarse mode labels. Coarse and approved grouping both retain the entire unchanged-cell partition and original model values, and every refined vector remains within its0.75pixel model radius. This audit does not assert semantic ownership, WebCodecs decoder equivalence, or constant IDs across frames.',
  checks: { rawBaselineHashesMatch: true, sourceHashesMatch: true, sourcePixelsUnchanged: true, rawGridsAndFlowUnchanged: true,
    finiteCoverageAndConfidenceUnchanged: true, interiorSupportedComponentVectorsUnchanged: true, allPartitionChangesReported: true,
    coarseAndApprovedUncorrectedPartitionsUnchanged: true, dominantIdentityPreserved: true, correctionsHaveObservedEvidence: true,
    rawAndFilteredScoresIndependentlyVerified: true, descriptorOnlyAfterStrongRawEvidence: true,
    exactUnchangedIdsAndMotionModels: true, frozenOriginalGridProvenance: true, velocityRadiusPreserved: true,
    unreportedCellsUnchanged: true, tenAcceptedFalseStripsCorrected: true, approvedMarketControlsUnchanged: true, deterministicRefinement: true }, scenes,
}, null, 2) + '\n')
