import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { readFile, writeFile } from 'node:fs/promises'
import { resolve } from 'node:path'
import { CV_32FC2, Mat, RANSAC, estimateAffine2D, estimateAffinePartial2D, initOpenCV, matFromArray } from '@banou/opencv-wasm'
import { groupMotionHistories, type MotionHistoryComparison, type MotionHistoryGroups } from '../src/motion-groups.ts'
import type { RegionalTracks } from '../src/regions.ts'
import type { MotionGrid } from '../src/regional-types.ts'

// Replays frozen evidence only. This experiment does not change the extraction pipeline.
const directory = resolve('test/out/layers-market-pan/diagnostics')
const names = ['identity-audit', 'market-pan', 'cart-parallax', 'long-pan', 's1-day-pan', 's1-day-busy', 'street-busy']
const parameters = { fitThreshold: .25, minimumInlierFraction: .75, minimumInliers: 32, minimumSpanFraction: .5,
  minimumRun: 8, displacementFloor: .5, noiseMultiplier: 2, contributionNoiseMultiplier: 4, minimumContributions: 3 }
type Pair = { frame: number; grids: MotionGrid[] }
type Snapshot = { tracks: RegionalTracks; families?: MotionHistoryGroups; motionHistory?: MotionHistoryGroups;
  grids?: Pair[]; motion?: { pairs: Pair[] } }
type Step = { frame: number; dx: number; dy: number }
type Camera = { frame: number; matrix: number[]; samples: number; inliers: number; fraction: number; spanX: number; spanY: number }
type Family = MotionHistoryGroups['families'][number]
type Comparison = MotionHistoryComparison & { runs: ReturnType<typeof summarizeRuns> }

function median(values: number[]): number {
  values.sort((a, b) => a - b)
  return (values[(values.length - 1) >> 1] + values[values.length >> 1]) / 2
}

function fitCamera(frame: number, grid: MotionGrid, method: 'similarity' | 'affine'): Camera | null {
  const cells = grid.cells.filter(c => c.coherent && c.dx !== null && c.dy !== null)
  if (cells.length < parameters.minimumInliers) return null
  const before = matFromArray(cells.length, 1, CV_32FC2, cells.flatMap(c => [c.x + c.width / 2, c.y + c.height / 2]))
  const after = matFromArray(cells.length, 1, CV_32FC2, cells.flatMap(c => [c.x + c.width / 2 + c.dx!, c.y + c.height / 2 + c.dy!]))
  const mask = new Mat()
  let matrix: Mat | undefined
  try {
    matrix = (method === 'similarity' ? estimateAffinePartial2D : estimateAffine2D)(before, after, mask, RANSAC, parameters.fitThreshold, 2000, .99, 10)
    if (matrix.empty()) return null
    const inliers = cells.filter((_, index) => mask.data[index])
    const x = inliers.map(c => c.x + c.width / 2), y = inliers.map(c => c.y + c.height / 2)
    return { frame, matrix: [...matrix.data64F], samples: cells.length, inliers: inliers.length,
      fraction: inliers.length / cells.length, spanX: Math.max(...x) - Math.min(...x), spanY: Math.max(...y) - Math.min(...y) }
  } finally { matrix?.delete(); mask.delete(); after.delete(); before.delete() }
}

function summarizeRuns(steps: Step[]) {
  const runs: Step[][] = []
  for (const step of [...steps].sort((a, b) => a.frame - b.frame)) {
    if (!runs.length || runs.at(-1)!.at(-1)!.frame !== step.frame - 1) runs.push([])
    runs.at(-1)!.push(step)
  }
  return runs.map(run => {
    const sum = run.reduce((s, p) => [s[0] + p.dx, s[1] + p.dy], [0, 0])
    const mx = median(run.map(p => p.dx)), my = median(run.map(p => p.dy))
    const noise = 1.4826 * median(run.map(p => Math.hypot(p.dx - mx, p.dy - my)))
    const largest = run.reduce((a, b) => Math.hypot(a.dx, a.dy) > Math.hypot(b.dx, b.dy) ? a : b)
    let x = 0, y = 0, excursion = 0, from = 0, to = 0
    const prefixes = [[0, 0]]
    for (const step of run) {
      x += step.dx; y += step.dy
      for (const [index, [px, py]] of prefixes.entries()) {
        const distance = Math.hypot(x - px, y - py)
        if (distance > excursion) { excursion = distance; from = index; to = prefixes.length }
      }
      prefixes.push([x, y])
    }
    const vx = prefixes[to][0] - prefixes[from][0], vy = prefixes[to][1] - prefixes[from][1]
    const contributions = excursion ? run.slice(from, to).filter(p =>
      (p.dx * vx + p.dy * vy) / excursion > parameters.contributionNoiseMultiplier * noise).length : 0
    return { first: run[0].frame, last: run.at(-1)!.frame, count: run.length, sum,
      endpoint: Math.hypot(...sum), excursion, noise, contributions,
      withoutLargestEndpoint: Math.hypot(sum[0] - largest.dx, sum[1] - largest.dy), largest,
      budget: parameters.displacementFloor + parameters.noiseMultiplier * noise * Math.sqrt(run.length) }
  })
}

function compare(tracks: RegionalTracks, grids: Map<number, MotionGrid>, cameras?: Map<number, Camera>, reliableOnly = false) {
  const histories = new Map(tracks.groups.map(g => [g.id, new Map<number, Step>()]))
  for (const { frame, observations } of tracks.frames) {
    const camera = cameras?.get(frame), grid = grids.get(frame)!
    if (cameras && (!camera || (reliableOnly && !reliable(camera, tracks)))) continue
    for (const observation of observations) {
      let { dx, dy } = observation
      if (camera) {
        const m = camera.matrix
        // Pool residuals after compensation. Subtracting regional medians leaves scale bias.
        const residuals = observation.cells.map(index => {
          const c = grid.cells[index], x = c.x + c.width / 2, y = c.y + c.height / 2
          return { dx: c.dx! - ((m[0] - 1) * x + m[1] * y + m[2]), dy: c.dy! - (m[3] * x + (m[4] - 1) * y + m[5]) }
        })
        dx = median(residuals.map(r => r.dx)); dy = median(residuals.map(r => r.dy))
      }
      histories.get(observation.id)!.set(frame, { frame, dx, dy })
    }
  }
  return (pair: MotionHistoryComparison): Comparison => {
    const steps: Step[] = []
    for (const [frame, one] of histories.get(pair.a)!) {
      const other = histories.get(pair.b)!.get(frame)
      if (other) steps.push({ frame, dx: one.dx - other.dx, dy: one.dy - other.dy })
    }
    return { ...pair, runs: summarizeRuns(steps) }
  }
}

function reliable(camera: Camera, tracks: RegionalTracks): boolean {
  return camera.fraction >= parameters.minimumInlierFraction && camera.inliers >= parameters.minimumInliers
    && camera.spanX >= tracks.width * parameters.minimumSpanFraction && camera.spanY >= tracks.height * parameters.minimumSpanFraction
}

function veto(pair: Comparison): boolean {
  return pair.runs.some(r => r.count >= parameters.minimumRun && r.excursion > r.budget && r.contributions >= parameters.minimumContributions)
}

function refine(original: Family[], comparisons: Comparison[], reject: (pair: Comparison) => boolean): Family[] {
  const key = (a: number, b: number) => `${Math.min(a, b)},${Math.max(a, b)}`
  const blocked = new Set(comparisons.filter(reject).map(p => key(p.a, p.b))), result: Family[] = []
  // Never rerun the global union: removing an early merge can enable a new incorrect one.
  for (const family of original) {
    const groups = family.regionIds.map(id => [id])
    const candidates = comparisons.filter(p => family.regionIds.includes(p.a) && family.regionIds.includes(p.b) && !blocked.has(key(p.a, p.b)))
      .sort((a, b) => a.error! - b.error! || b.overlap - a.overlap || a.a - b.a || a.b - b.b)
    for (const pair of candidates) {
      const a = groups.find(g => g.includes(pair.a))!, b = groups.find(g => g.includes(pair.b))!
      if (a === b || a.some(one => b.some(other => blocked.has(key(one, other))))) continue
      a.push(...b); b.length = 0
    }
    result.push(...groups.filter(g => g.length).map(g => {
      const regionIds = g.sort((a, b) => a - b)
      return { id: regionIds[0], regionIds }
    }))
  }
  return result.sort((a, b) => a.id - b.id)
}

function nativeMemberships(tracks: RegionalTracks, families: Family[]) {
  const observations = tracks.frames.find(f => f.frame === 84)?.observations ?? []
  const familyOf = new Map(families.flatMap(f => f.regionIds.map(id => [id, f.id])))
  const columns = Math.ceil(tracks.width / tracks.cellSize)
  return [{ label: 'central-party', bounds: [48, 104, 112, 170] }, { label: 'right-hooded-figure', bounds: [222, 79, 252, 118] }].map(roi => ({ ...roi,
    measured: observations.map(o => ({ region: o.id, family: familyOf.get(o.id), cells: o.cells.filter(cell => {
      const x = cell % columns * tracks.cellSize + tracks.cellSize / 2, y = Math.floor(cell / columns) * tracks.cellSize + tracks.cellSize / 2
      return x >= roi.bounds[0] && y >= roi.bounds[1] && x < roi.bounds[2] && y < roi.bounds[3]
    }) })).filter(o => o.cells.length) }))
}

await initOpenCV()
const scenes = []
for (const name of names) {
  const input = await readFile(resolve(directory, `regional-${name}.json`), 'utf8'), snapshot = JSON.parse(input) as Snapshot
  const tracks = snapshot.tracks, original = snapshot.motionHistory ?? snapshot.families!
  const pairs = snapshot.grids ?? snapshot.motion!.pairs
  const grids = new Map(pairs.map(p => [p.frame, p.grids.find(g => g.cellSize === tracks.cellSize)!]))
  assert.ok([...grids.values()].every(Boolean), `${name}: missing original fine grid`)
  assert.deepEqual(groupMotionHistories(tracks).families, original.families, `${name}: original grouping changed`)
  const familyOf = new Map(original.families.flatMap(f => f.regionIds.map(id => [id, f.id])))
  const comparisons = original.comparisons.filter(p => p.status === 'compatible' && familyOf.get(p.a) === familyOf.get(p.b))
  const raw = comparisons.map(compare(tracks, grids)), experiments = []
  assert.deepEqual(refine(original.families, raw, () => false), original.families, `${name}: zero-veto replay changed`)
  for (const method of ['similarity', 'affine'] as const) {
    const cameras = new Map([...grids].flatMap(([frame, grid]) => {
      const camera = fitCamera(frame, grid, method)
      return camera ? [[frame, camera] as const] : []
    }))
    const residual = comparisons.map(compare(tracks, grids, cameras)), confident = comparisons.map(compare(tracks, grids, cameras, true))
    const refined = refine(original.families, confident, veto)
    const newFamilyOf = new Map(refined.flatMap(f => f.regionIds.map(id => [id, f.id])))
    assert.deepEqual(refined.flatMap(f => f.regionIds).sort((a, b) => a - b), [...familyOf.keys()].sort((a, b) => a - b))
    assert.ok(refined.every(f => new Set(f.regionIds.map(id => familyOf.get(id))).size === 1), 'Cross-family merge')
    const changedFamilies = original.families.filter(f => new Set(f.regionIds.map(id => newFamilyOf.get(id))).size > 1)
      .map(f => ({ original: f.regionIds, partitions: refined.filter(p => familyOf.get(p.id) === f.id).map(p => p.regionIds) }))
    experiments.push({ method, reliableFrames: [...cameras.values()].filter(c => reliable(c, tracks)).length,
      cameraModels: [...cameras.values()], familyCount: refined.length, changedFamilies,
      vetoes: confident.filter(veto).map(p => ({ a: p.a, b: p.b, runs: p.runs })),
      comparisons: residual.map((p, index) => ({ a: p.a, b: p.b, raw: raw[index].runs, compensated: p.runs, reliable: confident[index].runs })) })
    console.log(`${name} ${method}: ${original.families.length} -> ${refined.length} families; ${changedFamilies.length} partitions changed`)
  }
  scenes.push({ name, inputSha256: createHash('sha256').update(input).digest('hex'), width: tracks.width, height: tracks.height,
    originalFamilies: original.families, ...(name === 'identity-audit' ? { measuredAtSource84: nativeMemberships(tracks, original.families) } : {}), experiments })
}
await writeFile(resolve(directory, 'regional-affine-drift-audit.json'), JSON.stringify({ status: 'diagnostic-only', parameters, limitations: [
  'Motion compatibility is not semantic object identity. This experiment can fragment one character into sublayers.',
  'A dominant similarity or affine fit is not guaranteed to describe the background.',
  'Low-confidence fits break contiguous runs; preserving a scene by refusal is not proof that its motion was recovered.',
  'Radial MAD is an uncalibrated noise estimate, not a probability. Temporal correlation and estimator bias remain possible.',
  'Native320 family1 already contains central region7 and right-carriage regions11/14 before completion; family9 contains regions9/12.',
  'Refinement only splits existing families and never changes measured support, source images, production defaults or published previews.',
], scenes }, null, 2) + '\n')
