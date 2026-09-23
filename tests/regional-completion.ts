// Optional cached-scene audit: node --import tsx tests/regional-completion.ts
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { readFile, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { completeMotionSupport, type MotionCompletion, type MotionCompletionOptions } from '../src/motion-completion.ts'
import { groupMotionHistories, type MotionHistoryGroups } from '../src/motion-groups.ts'
import { regionalFineGrid, type RegionalSupportSequence, type RegionalTracks } from '../src/regions.ts'
import type { MotionGrid } from '../src/regional-types.ts'

type GridPair = { frame: number; grids: MotionGrid[] }
type Snapshot = { tracks: RegionalTracks; source: unknown; decode?: string; families?: MotionHistoryGroups;
  motionHistory?: MotionHistoryGroups; grids?: GridPair[]; motion?: { pairs: GridPair[] } }
const root = fileURLToPath(new URL('../', import.meta.url)), output = join(root, 'test/out/layers-market-pan/diagnostics')
const names = ['market-pan-320', 'market-pan', 'cart-parallax', 'long-pan', 's1-day-pan', 's1-day-busy', 'street-busy']
const categories = ['measured', 'holes', 'border', 'blocked', 'unknown'] as const
const axes = [[1, 0], [0, 1], [1, 1], [1, -1]] as const
const hash = (value: string | Uint8Array) => createHash('sha256').update(value).digest('hex')
const totals = () => ({ measured: 0, holes: 0, border: 0, blocked: 0, unknown: 0 })
const runs: { name: string; options: MotionCompletionOptions }[] = [
  { name: 'default', options: {} },
  { name: 'shorter-distance', options: { maxHoleDistance: 3, maxBorderDistance: 3 } },
  { name: 'wider-clearance', options: { competitorClearance: 3 } },
  { name: 'no-extra-clearance', options: { competitorClearance: 0 } },
  { name: 'longer-border', options: { maxBorderDistance: 12 } },
  { name: 'longer-border-no-extra-clearance', options: { maxBorderDistance: 12, competitorClearance: 0 } },
]

function validate(sequence: RegionalSupportSequence, families: MotionHistoryGroups, result: MotionCompletion) {
  const cells = totals(), area = totals(), outermostCells = totals(), outermostArea = totals(), perFrame = []
  assert.deepEqual(result.frames.map(frame => frame.frame), sequence.pairs.map(pair => pair.frame))
  assert(result.frames.every(frame => frame.frame < sequence.frameCount - 1), 'No inference on the final no-pair frame')
  const { maxHoleDistance, maxBorderDistance, competitorClearance } = result.options
  const limit = Math.max(maxHoleDistance, maxBorderDistance)
  let minimumClearance = Infinity, partialCellSamples = 0, inferredPartialCellSamples = 0
  for (const [index, frame] of result.frames.entries()) {
    const grid = regionalFineGrid(sequence.pairs[index]), original = families.frames[index], owners = new Map<number, number>()
    const proposed = new Map<number, { id: number; kind: 'holes' | 'border' }>()
    assert.deepEqual(frame.observations.map(o => ({ id: o.id, cells: o.measuredCells })),
      [...original.observations].sort((a, b) => a.id - b.id).map(o => ({ id: o.id, cells: [...o.cells].sort((a, b) => a - b) })), 'Measured family cells changed')
    for (const observation of original.observations) for (const cell of observation.cells) {
      assert(!owners.has(cell), 'Original support is multiply owned'); owners.set(cell, observation.id)
    }
    const informative = (cell: number) => {
      const value = grid.cells[cell]
      return value.accepted > 0 || value.coherent || value.dx !== null || value.dy !== null
    }
    const blocked = grid.cells.flatMap((_, cell) => !owners.has(cell) && informative(cell) ? [cell] : [])
    const blockedSet = new Set(blocked)
    const distance = (a: number, b: number) => Math.max(Math.abs(a % grid.columns - b % grid.columns),
      Math.abs(Math.floor(a / grid.columns) - Math.floor(b / grid.columns)))
    const nearest = (cell: number, seeds: number[]) => seeds.reduce((best, seed) => Math.min(best, distance(cell, seed)), Infinity)
    const ray = (cell: number, dx: number, dy: number) => {
      for (let step = 1; step <= limit; step++) {
        const x = cell % grid.columns + dx * step, y = Math.floor(cell / grid.columns) + dy * step
        if (x < 0 || y < 0 || x >= grid.columns || y >= grid.rows) return { id: -3, distance: step }
        const next = y * grid.columns + x, id = owners.get(next)
        if (id !== undefined) return { id, distance: step }
        if (blockedSet.has(next)) return { id: -2, distance: step }
      }
      return { id: -1, distance: Infinity }
    }
    for (const observation of frame.observations) {
      const competitors = [...blocked, ...[...owners].filter(([, id]) => id !== observation.id).map(([cell]) => cell)]
      for (const [kind, entries] of [['holes', observation.holeCells], ['border', observation.borderCells]] as const) for (const cell of entries) {
        assert(Number.isSafeInteger(cell) && cell >= 0 && cell < grid.cells.length, 'Inferred cell outside the lattice')
        assert(!owners.has(cell) && !proposed.has(cell), 'Inference overlaps measured or inferred support')
        assert(!informative(cell), 'Inference consumes an unassigned informative-flow blocker')
        const seedDistance = nearest(cell, observation.measuredCells), competitorDistance = nearest(cell, competitors)
        assert(competitorDistance > seedDistance + competitorClearance, 'Inferred support violates competing evidence clearance')
        minimumClearance = Math.min(minimumClearance, competitorDistance - seedDistance)
        let bracketed = false, edge = false
        for (const [dx, dy] of axes) {
          const a = ray(cell, dx, dy), b = ray(cell, -dx, -dy), span = Math.max(a.distance, b.distance)
          if (a.id >= 0 && b.id >= 0) {
            assert(a.id === observation.id && b.id === observation.id, 'Conflicting original bracketing seeds')
            if (span <= maxHoleDistance) bracketed = true
          }
          if (span <= maxBorderDistance && ((a.id === observation.id && b.id === -3) || (b.id === observation.id && a.id === -3))) edge = true
        }
        assert(kind === 'holes' ? bracketed : edge && !bracketed, 'Completion reason lacks original seeds or boundary evidence')
        proposed.set(cell, { id: observation.id, kind })
      }
    }
    const frameCells = totals(), frameArea = totals()
    for (const [cell, geometry] of grid.cells.entries()) {
      const kind = owners.has(cell) ? 'measured' : proposed.get(cell)?.kind ?? (blockedSet.has(cell) ? 'blocked' : 'unknown')
      frameCells[kind]++; frameArea[kind] += geometry.width * geometry.height
      if (cell % grid.columns === 0 || cell % grid.columns === grid.columns - 1
        || cell < grid.columns || cell >= grid.columns * (grid.rows - 1)) {
        outermostCells[kind]++; outermostArea[kind] += geometry.width * geometry.height
      }
      if (geometry.width * geometry.height !== result.cellSize ** 2) { partialCellSamples++; if (proposed.has(cell)) inferredPartialCellSamples++ }
    }
    assert.deepEqual(frameCells, frame.counts, 'Reported completion counts differ')
    assert.equal(Object.values(frameArea).reduce((sum, value) => sum + value, 0), sequence.width * sequence.height, 'Partial-cell area accounting failed')
    for (const category of categories) { cells[category] += frameCells[category]; area[category] += frameArea[category] }
    perFrame.push({ frame: frame.frame, cells: frameCells, area: frameArea })
  }
  const totalArea = sequence.width * sequence.height * result.frames.length
  const inferredArea = area.holes + area.border, outermostInferred = outermostArea.holes + outermostArea.border
  return { cells, area, totalArea, outermostCells, outermostArea,
    outermostInferredAreaFraction: outermostInferred / Object.values(outermostArea).reduce((sum, value) => sum + value, 0),
    holeFractionOfInferredArea: inferredArea ? area.holes / inferredArea : null,
    borderFractionOfInferredArea: inferredArea ? area.border / inferredArea : null,
    measuredAreaFraction: area.measured / totalArea, blockedAreaFraction: area.blocked / totalArea, unknownAreaFraction: area.unknown / totalArea,
    inferredAreaFraction: (area.holes + area.border) / totalArea, remainingUnassignedAreaFraction: (area.blocked + area.unknown) / totalArea,
    minimumCompetitorClearance: Number.isFinite(minimumClearance) ? minimumClearance : null,
    partialCellSamples, inferredPartialCellSamples, perFrame }
}

function characterExposure(tracks: RegionalTracks, sequence: RegionalSupportSequence, result: MotionCompletion) {
  // These broad envelopes deliberately include adjacent scenery; they are review controls, not ground truth.
  return [{ name: 'central-figures', ids: [2, 3, 4, 5, 6, 7, 8, 9, 13] }, { name: 'right-carriage-area', ids: [10, 11, 12, 14] }].map(guard => {
    let envelopeFrames = 0, envelopeArea = 0, inferredCells = 0, inferredArea = 0
    const byFamily: Record<number, number> = {}
    for (const [index, frame] of tracks.frames.entries()) {
      const grid = regionalFineGrid(sequence.pairs[index])
      const cells = frame.observations.filter(observation => guard.ids.includes(observation.id)).flatMap(observation => observation.cells.map(cell => grid.cells[cell]))
      if (!cells.length) continue
      envelopeFrames++
      const left = Math.min(...cells.map(cell => cell.x)), top = Math.min(...cells.map(cell => cell.y))
      const right = Math.max(...cells.map(cell => cell.x + cell.width)), bottom = Math.max(...cells.map(cell => cell.y + cell.height))
      envelopeArea += (right - left) * (bottom - top)
      for (const observation of result.frames[index].observations) for (const cell of [...observation.holeCells, ...observation.borderCells]) {
        const geometry = grid.cells[cell], x = geometry.x + geometry.width / 2, y = geometry.y + geometry.height / 2
        if (x < left || x >= right || y < top || y >= bottom) continue
        inferredCells++; inferredArea += geometry.width * geometry.height; byFamily[observation.id] = (byFamily[observation.id] ?? 0) + 1
      }
    }
    return { name: guard.name, regionIds: guard.ids, envelopeFrames, envelopeArea, inferredCells, inferredArea, byFamily }
  })
}

if (process.argv.length > 2) throw new Error('Expected: node --import tsx tests/regional-completion.ts')
const corePath = join(root, 'src/motion-completion.ts'), coreHash = hash(await readFile(corePath)), scenes = []
for (const name of names) {
  const input = join(output, name === 'market-pan-320' ? 'regional-identity-audit.json' : `regional-${name}.json`)
  const encoded = await readFile(input).catch(cause => { throw new Error(`Optional cached scene unavailable: ${input}. Restore the local frozen report; this audit does not decode footage.`, { cause }) })
  const snapshot = JSON.parse(encoded.toString()) as Snapshot, { tracks } = snapshot, pairs = snapshot.grids ?? snapshot.motion?.pairs
  assert(pairs && tracks, `${name}: missing cached tracks or motion grids`)
  const sequence: RegionalSupportSequence = { width: tracks.width, height: tracks.height, frameCount: tracks.frameCount,
    pairs: pairs.map(pair => ({ frame: pair.frame, flow: { width: tracks.width, height: tracks.height }, grids: [regionalFineGrid(pair)] })) }
  const families = groupMotionHistories(tracks), frozen = snapshot.families ?? snapshot.motionHistory
  assert(frozen, `${name}: missing original motion families`)
  assert.deepEqual(families.families, frozen.families, `${name}: completion must start from unchanged motion-only families`)
  assert.deepEqual(families.frames, frozen.frames, `${name}: original measured support changed`)
  const originalHash = hash(JSON.stringify({ tracks, sequence, families })), results = []
  for (const run of runs) {
    const started = performance.now(), completed = completeMotionSupport(sequence, families, run.options), milliseconds = performance.now() - started
    const metrics = validate(sequence, families, completed)
    results.push({ name: run.name, options: completed.options, milliseconds, ...metrics,
      characterExposure: name === 'market-pan-320' ? characterExposure(tracks, sequence, completed) : null })
    console.log(`${name} ${run.name}: ${metrics.cells.measured} measured + ${metrics.cells.holes} hole + ${metrics.cells.border} border cells; `
      + `${(metrics.inferredAreaFraction * 100).toFixed(2)}% inferred area; ${milliseconds.toFixed(1)} ms`)
  }
  const disabled = completeMotionSupport(sequence, families, { maxHoleDistance: 0, maxBorderDistance: 0 })
  assert(disabled.frames.every(frame => frame.counts.holes === 0 && frame.counts.border === 0), 'Disabled completion inferred cells')
  validate(sequence, families, disabled)
  assert.equal(hash(JSON.stringify({ tracks, sequence, families })), originalHash, `${name}: raw inputs mutated`)
  scenes.push({ name, input, sha256: hash(encoded), inputHash: originalHash, source: snapshot.source, decode: snapshot.decode ?? null,
    width: tracks.width, height: tracks.height, frameCount: tracks.frameCount, familyCount: families.families.length, results,
    checks: { motionOnlyBaseline: true, originalInputsUnchanged: true, measuredIdsAndCellsPreserved: true, informativeBlockersPreserved: true,
      inferredDisjoint: true, originalSeedsOnly: true, competitorClearance: true, actualCellAreas: true, finalNoPairFrameAbsent: true, disableWorks: true } })
}
assert.equal(hash(await readFile(corePath)), coreHash, 'Completion implementation changed during this run; rerun the audit')
const path = join(output, 'regional-completion-check.json')
await writeFile(path, JSON.stringify({ schema: 'cadence-regional-completion-diagnostics', schemaVersion: 1, completedAt: new Date().toISOString(),
  coreSha256: coreHash, auditSha256: hash(await readFile(fileURLToPath(import.meta.url))),
  limitations: [
    'Structural invariants and geometric inference coverage, not recovered layers or pixel-accurate ownership.',
    'Inferred cells contain no new measured motion and must not become tracking, timing, or future completion seeds.',
    'Background and character regions may already share motion families. Preserving observed labels does not certify their semantic correctness.',
    'Market320 character envelopes use manually inspected region IDs and include adjacent background. Exposure is a review counter, not an error rate.',
    'Zero inferred character-envelope cells does not imply complete background coverage. Low-evidence interiors, sky and borders can remain unknown.',
    'All wholly unobserved objects remain ambiguous; competing observed-family clearance cannot protect objects with no accepted evidence.',
    'Coverage uses actual analysis-cell area, including the half-height final row at 320x180. It is not source-pixel accuracy; cells are counted per frame.',
    'Nondefault runs are sensitivity controls, not recommended settings. Comparing coverage totals does not imply one inferred-cell set contains another.',
    'Reported timings cover completion only; cached report parsing, flow estimation, video decode and rendering are excluded.',
  ], scenes }, null, 2) + '\n')
console.log(`Completion diagnostic summary: ${path}`)
