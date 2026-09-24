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
const paths = (await discoverFrames(join(root, 'work/shots/market-pan'))).slice(80, 117), frames = []
for (const path of paths) frames.push(await readFrameSnapshot(path))
const results = []
for (const width of [320, 640]) {
  const prepared = frames.map(frame => analysisFrame(frame.frame, width))
  for (let index = 0; index < prepared.length - 1; index++) {
    const flow = estimateVectorCandidates(prepared[index], prepared[index + 1]), grid = poolVectorCandidates(flow, 8)
    const roiData = Object.entries(rois).map(([name, roi]) => ({ name, ...samples(flow, grid, roi) }))
    const background = roiData.find(roi => roi.name === 'wall')!, backgroundSummary = summary(background.cells)
    const center = { dx: backgroundSummary.dx ?? 0, dy: backgroundSummary.dy ?? 0 }
    const groupings = [.75, .25, .1, .05].map(tolerance => {
      const grouped = groupFrameVectors({ width: flow.width, height: flow.height, frameCount: 2,
        pairs: [{ frame: 0, flow: { width: flow.width, height: flow.height }, grids: [grid] }] }, { tolerance }).frames[0]
      const bgCounts = new Map<number, number>()
      for (const cell of background.cells) { const label = grouped.labels[cell.index]; bgCounts.set(label, (bgCounts.get(label) ?? 0) + 1) }
      const backgroundId = [...bgCounts].sort((a, b) => b[1] - a[1])[0]?.[0] ?? -1
      return { tolerance, modes: grouped.observations.length, backgroundId,
        regions: roiData.map(roi => ({ name: roi.name, candidates: roi.cells.length,
          nonBackground: roi.cells.filter(cell => grouped.labels[cell.index] !== backgroundId).length,
          labels: roi.cells.map(cell => ({ cell: cell.index, group: grouped.labels[cell.index] })) })) }
    })
    const regions = roiData.map(roi => ({ name: roi.name, cells: roi.cells,
      cellSummary: summary(roi.cells, center), pixelSummary: summary(roi.pixels, center) }))
    const result = { width, sourcePair: index + 80, pan: flow.pan, regions, groupings,
      grid: retainedPairs.has(index + 80) ? grid : undefined }
    results.push(result)
    const character = regions.find(roi => roi.name === 'character')!
    console.log(JSON.stringify({ width, pair: index + 80, bg: [center.dx, center.dy], character: character.cellSummary,
      groups: groupings.map(group => ({ radius: group.tolerance, count: group.modes, separate: group.regions.find(roi => roi.name === 'character')!.nonBackground })) }))
  }
}
for (const entry of codeHashes) assert.equal(hash(await readFile(join(root, entry.file))), entry.sha256, `Code changed during diagnostic: ${entry.file}`)
await writeFile(join(root, 'test/out/layers-market-pan/diagnostics/vector-character-motion.json'), JSON.stringify({
  schema: 'cadence-vector-character-motion', completedAt: new Date().toISOString(), codeHashes, rois,
  roiUnits: 'Full-resolution source pixels; fixed late-shot diagnostic boxes, not production masks or exact silhouettes.',
  sources: frames.map((frame, index) => ({ file: basename(paths[index]), sha256: frame.sha256 })), results,
}, null, 2) + '\n')
