// Diagnose the late-shot hooded character without changing motion estimation or grouping.
import { createHash } from 'node:crypto'
import assert from 'node:assert/strict'
import { readFile, writeFile } from 'node:fs/promises'
import { basename, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { initOpenCV } from '@banou/opencv-wasm'
import { analysisFrame, discoverFrames, readFrameSnapshot } from '../src/io.ts'
import { estimateVectorCandidates, poolVectorCandidates } from '../src/vector-candidates.ts'
import { groupFrameVectors } from '../src/vector-frame-groups.ts'
import type { DenseMotion, MotionGrid } from '../src/regional-types.ts'

const root = fileURLToPath(new URL('../', import.meta.url)), hash = (value: Uint8Array | string) => createHash('sha256').update(value).digest('hex')
const files = ['tests/vector-character-motion.ts', 'src/vector-candidates.ts', 'src/vector-frame-groups.ts', 'src/vector-modes.ts']
const codeHashes = []
for (const file of files) codeHashes.push({ file, sha256: hash(await readFile(join(root, file))) })
const retainedPairs = new Set([94, 95, 100, 101, 103, 104, 106, 107])
const earlyPairs = new Set([0, 20])
const movingControls = new Set([94, 100, 103, 106]), heldControls = new Set([95, 101, 104, 107])
const output = join(root, 'test/out/layers-market-pan/diagnostics/vector-character-motion.json')
let previous: { results: { width: number; sourcePair: number; groupings: unknown }[] } | undefined
try { previous = JSON.parse(await readFile(output, 'utf8')) }
catch (error) { if (!(error instanceof Error && 'code' in error && error.code === 'ENOENT')) throw error }
const rois = { character: [1310, 472, 1504, 697], head: [1353, 483, 1410, 548], torso: [1355, 548, 1415, 677],
  door: [1690, 362, 1880, 700], wall: [450, 80, 1000, 430], canvas: [1524, 390, 1590, 630] } as const
const median = (values: number[]) => { const sorted = [...values].sort((a, b) => a - b), mid = sorted.length >> 1; return sorted.length ? sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2 : null }
function summary(vectors: { dx: number; dy: number }[], background?: { dx: number; dy: number }) {
  const dx = median(vectors.map(vector => vector.dx)), dy = median(vectors.map(vector => vector.dy))
  const quantiles = (values: number[]) => { const sorted = values.sort((a, b) => a - b); return [0, .1, .5, .9, 1].map(q => sorted[Math.floor((sorted.length - 1) * q)] ?? null) }
  return { count: vectors.length, dx, dy, dxQuantiles: quantiles(vectors.map(vector => vector.dx)),
    dyQuantiles: quantiles(vectors.map(vector => vector.dy)),
    deviationQuantiles: dx === null || dy === null ? [] : quantiles(vectors.map(vector => Math.hypot(vector.dx - dx, vector.dy - dy))),
    residualQuantiles: background ? quantiles(vectors.map(vector => Math.hypot(vector.dx - background.dx, vector.dy - background.dy))) : [] }
}
function samples(flow: DenseMotion, grid: MotionGrid, roi: readonly number[]) {
  const [x0, y0, x1, y1] = roi.map(value => value * flow.width / 1920)
  const cells = grid.cells.flatMap((cell, index) => cell.dx !== null && cell.dy !== null
    && cell.x + cell.width / 2 >= x0 && cell.x + cell.width / 2 < x1
    && cell.y + cell.height / 2 >= y0 && cell.y + cell.height / 2 < y1
    ? [{ index, x: cell.x, y: cell.y, dx: cell.dx, dy: cell.dy, coherent: cell.coherent, accepted: cell.accepted, spread: cell.spread }] : [])
  const pixels: { dx: number; dy: number }[] = []
  for (let y = Math.ceil(y0); y < y1; y++) for (let x = Math.ceil(x0); x < x1; x++) {
    const index = y * flow.width + x
    if (flow.valid[index]) pixels.push({ dx: flow.vectors[index * 2], dy: flow.vectors[index * 2 + 1] })
  }
  return { cells, pixels }
}
await initOpenCV()
const pairNumbers = [...earlyPairs, ...Array.from({ length: 36 }, (_, index) => index + 80)]
const frameNumbers = [...new Set(pairNumbers.flatMap(frame => [frame, frame + 1]))]
const allPaths = await discoverFrames(join(root, 'work/shots/market-pan'))
const paths = frameNumbers.map(frame => allPaths[frame]), frames = []
for (const path of paths) frames.push(await readFrameSnapshot(path))
const results = [], controls = [], earlyControls = []
for (const width of [320, 640]) {
  const prepared = new Map(frames.map((frame, index) => [frameNumbers[index], analysisFrame(frame.frame, width)]))
  for (const sourcePair of pairNumbers) {
    const flow = estimateVectorCandidates(prepared.get(sourcePair)!, prepared.get(sourcePair + 1)!), grid = poolVectorCandidates(flow, 8)
    const roiData = Object.entries(rois).map(([name, roi]) => ({ name, ...samples(flow, grid, roi) }))
    const background = roiData.find(roi => roi.name === 'wall')!, backgroundSummary = summary(background.cells)
    const center = { dx: backgroundSummary.dx ?? 0, dy: backgroundSummary.dy ?? 0 }
    const gridHash = hash(JSON.stringify(grid))
    let baselineLabels: Int32Array | undefined
    const inspectGroups = (tolerance: number, splitSubtleMotion: boolean) => {
      const grouped = groupFrameVectors({ width: flow.width, height: flow.height, frameCount: 2,
        pairs: [{ frame: 0, flow: { width: flow.width, height: flow.height }, grids: [grid] }] }, { tolerance, splitSubtleMotion, splitDistantRegions: false }).frames[0]
      const observed = new Set<number>()
      for (const [index, cell] of grid.cells.entries()) {
        assert.equal(grouped.labels[index] >= 0, cell.dx !== null, 'All candidates survive; unknown cells stay unknown')
        assert.equal(grouped.confidence[index], cell.dx === null ? 0 : cell.coherent ? 2 : 1)
      }
      for (const observation of grouped.observations) for (const index of observation.cells) {
        assert(!observed.has(index)); observed.add(index)
        assert.equal(grouped.labels[index], observation.id)
        assert(Math.hypot(grid.cells[index].dx! - observation.dx, grid.cells[index].dy! - observation.dy) <= tolerance + 1e-9)
      }
      assert.equal(observed.size, grid.cells.filter(cell => cell.dx !== null).length)
      assert.equal(hash(JSON.stringify(grid)), gridHash, 'Grouping cannot mutate saved raw vectors')
      if (tolerance === .75 && earlyPairs.has(sourcePair)) {
        if (!splitSubtleMotion) baselineLabels = grouped.labels.slice()
        else assert.deepEqual(grouped.labels, baselineLabels, 'Early boundary artifacts cannot split the baseline partition')
      }
      const bgCounts = new Map<number, number>()
      for (const cell of background.cells) { const label = grouped.labels[cell.index]; bgCounts.set(label, (bgCounts.get(label) ?? 0) + 1) }
      const backgroundId = [...bgCounts].sort((a, b) => b[1] - a[1])[0]?.[0] ?? -1
      return { tolerance, modes: grouped.observations.length, backgroundId,
        regions: roiData.map(roi => ({ name: roi.name, candidates: roi.cells.length,
          nonBackground: roi.cells.filter(cell => grouped.labels[cell.index] !== backgroundId).length,
          labels: roi.cells.map(cell => ({ cell: cell.index, group: grouped.labels[cell.index] })) })) }
    }
    const groupings = [.75, .25, .1, .05].map(tolerance => inspectGroups(tolerance, false))
    const refined = inspectGroups(.75, true)
    assert.deepEqual(inspectGroups(.75, true), refined, 'Subtle-motion refinement must be deterministic')
    const old = previous?.results.find(result => result.width === width && result.sourcePair === sourcePair)
    if (old) assert.deepEqual(groupings, old.groupings, 'Disabled refinement must preserve the saved baseline')
    if (earlyPairs.has(sourcePair)) earlyControls.push({ width, sourcePair, baselineModes: groupings[0].modes,
      refinedModes: refined.modes, completePartitionUnchanged: true })
    if (retainedPairs.has(sourcePair)) {
      const roi = (name: string) => refined.regions.find(region => region.name === name)!
      assert(roi('character').candidates > 0 && roi('wall').candidates > 0 && roi('door').candidates > 0)
      assert.equal(roi('wall').nonBackground, 0, 'Stationary wall control must stay together')
      assert.equal(roi('door').nonBackground, 0, 'Stationary door control must stay together')
      if (movingControls.has(sourcePair)) {
        assert.equal(roi('head').nonBackground, roi('head').candidates, 'Observed moving head must separate')
        assert(roi('character').nonBackground >= roi('character').candidates * .8, 'Recover at least 80% of this coarse character box')
        if (width === 320) assert.equal(refined.modes, 2, 'The low-resolution moving fixture should retain two motion proposals')
      }
      if (heldControls.has(sourcePair)) {
        assert.equal(refined.modes, 1, 'Held artwork must not split because of grain')
        for (const region of refined.regions) assert.equal(region.nonBackground, 0)
      }
      controls.push({ width, sourcePair, moving: movingControls.has(sourcePair),
        character: roi('character'), stationaryWall: roi('wall'), stationaryDoor: roi('door'),
        ambiguousCanvasEvidence: { candidates: roi('canvas').candidates, nonBackground: roi('canvas').nonBackground }, passed: true })
    }
    const regions = roiData.map(roi => ({ name: roi.name, cells: roi.cells,
      cellSummary: summary(roi.cells, center), pixelSummary: summary(roi.pixels, center) }))
    const result = { width, sourcePair, pan: flow.pan, regions, groupings, refined,
      grid: retainedPairs.has(sourcePair) || earlyPairs.has(sourcePair) ? grid : undefined }
    results.push(result)
    const character = regions.find(roi => roi.name === 'character')!
    console.log(JSON.stringify({ width, pair: sourcePair, bg: [center.dx, center.dy], character: character.cellSummary,
      groups: groupings.map(group => ({ radius: group.tolerance, count: group.modes, separate: group.regions.find(roi => roi.name === 'character')!.nonBackground })) }))
  }
}
for (const entry of codeHashes) assert.equal(hash(await readFile(join(root, entry.file))), entry.sha256, `Code changed during diagnostic: ${entry.file}`)
await writeFile(output, JSON.stringify({
  schema: 'cadence-vector-character-motion', completedAt: new Date().toISOString(), codeHashes, rois,
  roiUnits: 'Full-resolution source pixels; fixed late-shot diagnostic boxes, not production masks or exact silhouettes. Early pairs test the full-frame partition, not these late-shot boxes.',
  baseline: 'groupings explicitly disable splitSubtleMotion; refined enables it at tolerance .75. Both disable splitDistantRegions to isolate the subtle-motion regression. Existing baseline records must match exactly before overwrite.',
  checks: { allCandidatesConserved: true, unknownCellsUnchanged: true, rawGridsUnchanged: true,
    velocityRadiusBounded: true, confidenceUnchanged: true, deterministicRefinement: true,
    heldAndMovingControlsPassed: true, earlyBoundaryPartitionUnchanged: true, baselineUnchanged: true },
  limitations: 'The 640px canvas ROI gains non-background classifications near the raised hand. These may be optical-flow leakage into canvas, and are not an ownership pass; thin staff/fold details remain visually ambiguous. Counts are reported explicitly rather than excused. This is a candidate grouping diagnostic, not a pixel-perfect layer extraction claim.',
  sources: frames.map((frame, index) => ({ file: basename(paths[index]), sha256: frame.sha256 })), controls, earlyControls, results,
}, null, 2) + '\n')
