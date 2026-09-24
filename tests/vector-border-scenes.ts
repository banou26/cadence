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
import type { AnalysisFrame } from '../src/types.ts'
import type { RegionalSupportSequence } from '../src/regions.ts'

assert.equal(process.argv.length, 2)
const root = fileURLToPath(new URL('../', import.meta.url)), directory = join(root, 'test/out/layers-market-pan/diagnostics')
const hash = (value: string | Uint8Array) => createHash('sha256').update(value).digest('hex')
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
    const protectedCells = new Set(coarse.observations.filter(group => group.cells.some(index => grid.cells[index].coherent && interior(index))).flatMap(group => group.cells))
    const refined = refineVectorBorders(a, b, grid), corrections = new Map(refined.corrections.map(correction => [correction.cell, correction]))
    assert.equal(corrections.size, refined.corrections.length)
    assert.deepEqual(refineVectorBorders(a, b, grid), refined)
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
  const measured = perFrame.reduce((sum, frame) => sum + frame.measured, 0)
  scenes.push({ scene: name, width, height, frameCount: frames.length, measured, correctedCells,
    correctedPairs: perFrame.filter(frame => frame.corrections.length).length,
    partitionChangedPairs: perFrame.filter(frame => frame.partitionChanges.length).length,
    protectedPartitionChangedPairs: perFrame.filter(frame => frame.partitionChanges.some(change => change.containsDominant || change.coherentInteriorWitnesses > 0)).map(frame => frame.frame),
    changedModeCounts: perFrame.filter(frame => frame.baselineModes !== frame.refinedModes).map(frame => ({ frame: frame.frame, before: frame.baselineModes, after: frame.refinedModes })),
    sources, sourceFingerprint, rawSha256, elapsedMilliseconds: performance.now() - tick, perFrame })
  console.log(`${name}: ${correctedCells}/${measured} candidates corrected; all coverage and protected interior-group vectors unchanged`)
}
const market = scenes.find(scene => scene.scene === 'market-pan')!
for (const [frame, cells] of [[16, [400, 440, 480]], [17, [560]], [19, [800, 801]]] as const) {
  const corrections = market.perFrame[frame].corrections.map(correction => correction.cell)
  assert(cells.every(cell => corrections.includes(cell)), 'Diagnosed native false strips must actually be corrected')
}
for (const frame of [0, 20, 94, 103, 100, 106, 101, 107]) assert.equal(market.perFrame[frame].corrections.length, 0)
for (const entry of codeHashes) assert.equal(hash(await readFile(join(root, entry.file))), entry.sha256)
await writeFile(join(directory, 'vector-border-scenes.json'), JSON.stringify({
  schema: 'cadence-vector-border-scenes', completedAt: new Date().toISOString(), codeHashes, referenceSha256: hash(referenceBytes),
  elapsedMilliseconds: performance.now() - started, settings: { analysisWidth: 320, cellSize: 8, workers: 1 },
  meaning: 'A derived vector grid corrects explicitly reported border candidates only. Original vectors, frames, measurement coverage, confidence, every unreported vector and every coherent-interior-supported coarse mode vector remain unchanged. Accepted correction batches must preserve the entire uncorrected-cell partition in both coarse and approved grouping, modulo non-dominant ID renumbering. Dominant0 support retains its ID and only explicitly corrected cells may join it. Unsafe regrouping must cause the implementation to abstain. This audit does not assert semantic ownership or constant IDs across frames.',
  checks: { rawBaselineHashesMatch: true, sourceHashesMatch: true, sourcePixelsUnchanged: true, rawGridsAndFlowUnchanged: true,
    finiteCoverageAndConfidenceUnchanged: true, interiorSupportedModeVectorsUnchanged: true, allPartitionChangesReported: true,
    coarseAndApprovedUncorrectedPartitionsUnchanged: true, dominantIdentityPreserved: true, correctionsHaveObservedEvidence: true,
    unreportedCellsUnchanged: true, sixKnownFalseStripsCorrected: true, approvedMarketControlsUnchanged: true, deterministicRefinement: true }, scenes,
}, null, 2) + '\n')
