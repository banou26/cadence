// Optional cached-scene audit: node --import tsx tests/regional-completion.ts
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { readFile, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { completeMotionSupport, type MotionCompletion, type MotionCompletionOptions } from '../src/motion-completion.ts'
import { groupMotionHistories, type MotionHistoryGroups } from '../src/motion-groups.ts'
import { regionalFineGrid, type RegionalSupportSequence, type RegionalTracks } from '../src/regions.ts'
import type { MotionCell, MotionGrid } from '../src/regional-types.ts'

type GridPair = { frame: number; grids: MotionGrid[] }
type Snapshot = { tracks: RegionalTracks; source: unknown; decode?: string; families?: MotionHistoryGroups;
  motionHistory?: MotionHistoryGroups; grids?: GridPair[]; motion?: { pairs: GridPair[] } }
const root = fileURLToPath(new URL('../', import.meta.url)), output = join(root, 'test/out/layers-market-pan/diagnostics')
const names = ['market-pan-320', 'market-pan', 'cart-parallax', 'long-pan', 's1-day-pan', 's1-day-busy', 'street-busy']
const categories = ['measured', 'motion', 'holes', 'border', 'blocked', 'unknown'] as const
const inferredKinds = ['motion', 'holes', 'border'] as const
const hash = (value: string | Uint8Array) => createHash('sha256').update(value).digest('hex')
const totals = () => ({ measured: 0, motion: 0, holes: 0, border: 0, blocked: 0, unknown: 0 })
const runs: { name: string; options: MotionCompletionOptions }[] = [
  { name: 'default', options: {} },
  { name: 'shorter-distance', options: { maxHoleDistance: 3, maxBorderDistance: 3 } },
  { name: 'wider-clearance', options: { competitorClearance: 3 } },
  { name: 'no-extra-clearance', options: { competitorClearance: 0 } },
  { name: 'longer-border', options: { maxBorderDistance: 12 } },
  { name: 'longer-border-no-extra-clearance', options: { maxBorderDistance: 12, competitorClearance: 0 } },
]

/** Independent convex-hull containment, including a two-seed line segment. */
function inLocalHull(cell: number, seeds: number[], columns: number, radius: number) {
  const points = seeds.map(seed => [seed % columns - cell % columns, Math.floor(seed / columns) - Math.floor(cell / columns)] as const)
    .filter(([x, y]) => Math.max(Math.abs(x), Math.abs(y)) <= radius).sort((a, b) => a[0] - b[0] || a[1] - b[1])
  if (points.length < 2) return false
  type Point = (typeof points)[number]
  const cross = (a: Point, b: Point, c: Point) => (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
  const side = (ordered: Point[]) => {
    const hull: Point[] = []
    for (const p of ordered) {
      while (hull.length > 1 && cross(hull[hull.length - 2], hull[hull.length - 1], p) <= 0) hull.pop()
      hull.push(p)
    }
    return hull.slice(0, -1)
  }
  const hull = [...side(points), ...side([...points].reverse())], origin = [0, 0] as const
  if (hull.length === 2) return cross(hull[0], hull[1], origin) === 0
    && hull[0][0] * hull[1][0] + hull[0][1] * hull[1][1] <= 0
  return hull.every((point, i) => cross(point, hull[(i + 1) % hull.length], origin) >= 0)
}

function validate(sequence: RegionalSupportSequence, families: MotionHistoryGroups, result: MotionCompletion) {
  const cells = totals(), area = totals(), outermostCells = totals(), outermostArea = totals(), perFrame = []
  assert.deepEqual(result.frames.map(frame => frame.frame), sequence.pairs.map(pair => pair.frame))
  assert(result.frames.every(frame => frame.frame < sequence.frameCount - 1), 'No inference on the final no-pair frame')
  const { maxHoleDistance, maxBorderDistance, competitorClearance } = result.options
  const limit = Math.max(maxHoleDistance, maxBorderDistance)
  const fits = (cell: MotionCell, velocity: { dx: number; dy: number }) => cell.coherent && cell.accepted > 0
    && cell.dx !== null && cell.dy !== null && cell.spread !== null && Number.isFinite(cell.spread) && cell.spread <= 1
    && cell.spread >= 0
    && Math.hypot(cell.dx - velocity.dx, cell.dy - velocity.dy) <= families.options.tolerance
  const informative = (cell: MotionCell) => cell.coherent || cell.dx !== null || cell.dy !== null
  const contexts = new Map(sequence.pairs.map((pair, index) => [pair.frame, {
    grid: regionalFineGrid(pair),
    observations: new Map(families.frames[index].observations.map(observation => [observation.id, observation])),
    owners: new Map(families.frames[index].observations.flatMap(observation => observation.cells.map(cell => [cell, observation.id] as const))),
  }]))
  // Follow original family translations only; completed labels never enter these witnesses.
  const temporal = (frame: number, cell: number, id: number) => {
    const source = contexts.get(frame)!, geometry = source.grid.cells[cell]
    let witnesses = 0
    for (const direction of [-1, 1]) {
      let x = geometry.x + geometry.width / 2, y = geometry.y + geometry.height / 2
      for (let step = 1; step <= 2; step++) {
        const targetFrame = frame + step * direction, target = contexts.get(targetFrame)
        const transport = contexts.get(direction > 0 ? targetFrame - 1 : targetFrame)?.observations.get(id)
        const targetVelocity = target?.observations.get(id)
        if (!target || !transport) break
        x += direction * transport.dx; y += direction * transport.dy
        if (x < 0 || y < 0 || x >= sequence.width || y >= sequence.height) break
        const projected = Math.floor(y / result.cellSize) * result.columns + Math.floor(x / result.cellSize)
        const owner = target.owners.get(projected), value = target.grid.cells[projected]
        if (owner !== undefined && owner !== id) return { consistent: false, witnesses }
        if (owner === undefined && informative(value)) {
          if (!value.coherent) return { consistent: false, witnesses }
          if (!targetVelocity) break
          if (!fits(value, targetVelocity)) return { consistent: false, witnesses }
        }
        if (owner !== undefined || informative(value)) witnesses++
      }
    }
    return { consistent: true, witnesses }
  }
  let minimumClearance = Infinity, minimumMotionWitnesses = Infinity, partialCellSamples = 0, inferredPartialCellSamples = 0
  for (const [index, frame] of result.frames.entries()) {
    const grid = regionalFineGrid(sequence.pairs[index]), original = families.frames[index], owners = new Map<number, number>()
    const proposed = new Map<number, { id: number; kind: (typeof inferredKinds)[number] }>()
    assert.deepEqual(frame.observations.map(o => ({ id: o.id, cells: o.measuredCells })),
      [...original.observations].sort((a, b) => a.id - b.id).map(o => ({ id: o.id, cells: [...o.cells].sort((a, b) => a - b) })), 'Measured family cells changed')
    for (const observation of original.observations) for (const cell of observation.cells) {
      assert(!owners.has(cell), 'Original support is multiply owned'); owners.set(cell, observation.id)
    }
    const distance = (a: number, b: number) => Math.max(Math.abs(a % grid.columns - b % grid.columns),
      Math.abs(Math.floor(a / grid.columns) - Math.floor(b / grid.columns)))
    const nearest = (cell: number, seeds: number[]) => seeds.reduce((best, seed) => Math.min(best, distance(cell, seed)), Infinity)
    for (const observation of frame.observations) {
      const competitors = [...owners].filter(([, id]) => id !== observation.id).map(([cell]) => cell)
      const velocity = contexts.get(frame.frame)!.observations.get(observation.id)!
      const contradictory = observation.motionCells.length ? grid.cells.flatMap((value, cell) =>
        !owners.has(cell) && informative(value) && (!fits(value, velocity) || !temporal(frame.frame, cell, observation.id).consistent) ? [cell] : []) : []
      for (const [kind, entries] of [['motion', observation.motionCells], ['holes', observation.holeCells], ['border', observation.borderCells]] as const) for (const cell of entries) {
        assert(Number.isSafeInteger(cell) && cell >= 0 && cell < grid.cells.length, 'Inferred cell outside the lattice')
        assert(!owners.has(cell) && !proposed.has(cell), 'Inference overlaps measured or inferred support')
        const evidence = temporal(frame.frame, cell, observation.id)
        assert(evidence.consistent, 'Inference contradicts transported original evidence')
        if (kind === 'motion') {
          assert(fits(grid.cells[cell], velocity), 'Motion association lacks compatible coherent flow')
          const seedDistance = nearest(cell, observation.measuredCells), competitorDistance = Math.min(nearest(cell, competitors), nearest(cell, contradictory))
          assert(seedDistance <= 2 && competitorDistance > seedDistance + competitorClearance, 'Motion association lacks unique local original support')
          assert(evidence.witnesses > 0, 'Motion association lacks an independent matching pair')
          minimumMotionWitnesses = Math.min(minimumMotionWitnesses, evidence.witnesses)
          minimumClearance = Math.min(minimumClearance, competitorDistance - seedDistance)
        } else {
          assert(!informative(grid.cells[cell]), 'Geometry consumes unassigned motion evidence')
        }
        proposed.set(cell, { id: observation.id, kind })
      }
    }
    const motionOwners = new Map([...proposed].filter(([, value]) => value.kind === 'motion').map(([cell, value]) => [cell, value.id]))
    const blocked = grid.cells.flatMap((value, cell) => !owners.has(cell) && !motionOwners.has(cell) && informative(value) ? [cell] : [])
    const blockedSet = new Set(blocked), evidenceOwners = new Map([...owners, ...motionOwners])
    for (const observation of frame.observations) {
      if (!observation.holeCells.length && !observation.borderCells.length) continue
      const allowed = grid.cells.map((_, cell) => evidenceOwners.has(cell) ? evidenceOwners.get(cell) === observation.id
        : !blockedSet.has(cell) && temporal(frame.frame, cell, observation.id).consistent)
      // Independent breadth layers verify original-seed reach and prohibit diagonal corner cuts.
      const reach = new Int16Array(grid.cells.length).fill(-1)
      let frontier = new Set(observation.measuredCells)
      for (const cell of frontier) reach[cell] = 0
      for (let step = 1; step <= limit && frontier.size; step++) {
        const next = new Set<number>()
        for (const cell of frontier) for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
          const x = cell % grid.columns, y = Math.floor(cell / grid.columns), nx = x + dx, ny = y + dy
          if ((!dx && !dy) || nx < 0 || ny < 0 || nx >= grid.columns || ny >= grid.rows) continue
          const target = ny * grid.columns + nx
          if (!allowed[target] || reach[target] >= 0 || (dx && dy && (!allowed[y * grid.columns + nx] || !allowed[ny * grid.columns + x]))) continue
          reach[target] = step; next.add(target)
        }
        frontier = next
      }
      const competitors = [...blocked, ...[...evidenceOwners].filter(([, id]) => id !== observation.id).map(([cell]) => cell)]
      for (const [kind, entries] of [['holes', observation.holeCells], ['border', observation.borderCells]] as const) for (const cell of entries) {
        const seedDistance = reach[cell], competitorDistance = nearest(cell, competitors)
        assert(seedDistance > 0 && seedDistance <= limit, 'Geometry lacks an original-seeded admissible path')
        assert(competitorDistance > seedDistance + competitorClearance, 'Geometry violates competing evidence clearance')
        minimumClearance = Math.min(minimumClearance, competitorDistance - seedDistance)
        const hole = seedDistance <= maxHoleDistance && inLocalHull(cell, observation.measuredCells, grid.columns, maxHoleDistance)
        const x = cell % grid.columns, y = Math.floor(cell / grid.columns)
        const edge = seedDistance <= maxBorderDistance && Math.min(x + 1, grid.columns - x, y + 1, grid.rows - y) <= maxBorderDistance
        assert(kind === 'holes' ? hole : edge && !hole, 'Geometry lacks local original-seed hull or bounded edge evidence')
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
  const inferredArea = area.motion + area.holes + area.border, outermostInferred = outermostArea.motion + outermostArea.holes + outermostArea.border
  return { cells, area, totalArea, outermostCells, outermostArea,
    outermostInferredAreaFraction: outermostInferred / Object.values(outermostArea).reduce((sum, value) => sum + value, 0),
    holeFractionOfInferredArea: inferredArea ? area.holes / inferredArea : null,
    borderFractionOfInferredArea: inferredArea ? area.border / inferredArea : null,
    motionFractionOfInferredArea: inferredArea ? area.motion / inferredArea : null,
    measuredAreaFraction: area.measured / totalArea, blockedAreaFraction: area.blocked / totalArea, unknownAreaFraction: area.unknown / totalArea,
    inferredAreaFraction: inferredArea / totalArea, remainingUnassignedAreaFraction: (area.blocked + area.unknown) / totalArea,
    minimumCompetitorClearance: Number.isFinite(minimumClearance) ? minimumClearance : null,
    minimumMotionWitnesses: Number.isFinite(minimumMotionWitnesses) ? minimumMotionWitnesses : null,
    partialCellSamples, inferredPartialCellSamples, perFrame }
}

function characterExposure(tracks: RegionalTracks, sequence: RegionalSupportSequence, result: MotionCompletion) {
  // These broad envelopes deliberately include adjacent scenery; they are review controls, not ground truth.
  return [{ name: 'central-figures', ids: [2, 3, 4, 5, 6, 7, 8, 9, 13] }, { name: 'right-carriage-area', ids: [10, 11, 12, 14] }].map(guard => {
    let envelopeFrames = 0, envelopeArea = 0, inferredCells = 0, inferredArea = 0
    const byFamily: Record<number, number> = {}, byKind = { motion: 0, holes: 0, border: 0 }
    for (const [index, frame] of tracks.frames.entries()) {
      const grid = regionalFineGrid(sequence.pairs[index])
      const cells = frame.observations.filter(observation => guard.ids.includes(observation.id)).flatMap(observation => observation.cells.map(cell => grid.cells[cell]))
      if (!cells.length) continue
      envelopeFrames++
      const left = Math.min(...cells.map(cell => cell.x)), top = Math.min(...cells.map(cell => cell.y))
      const right = Math.max(...cells.map(cell => cell.x + cell.width)), bottom = Math.max(...cells.map(cell => cell.y + cell.height))
      envelopeArea += (right - left) * (bottom - top)
      for (const observation of result.frames[index].observations) for (const [kind, entries] of [
        ['motion', observation.motionCells], ['holes', observation.holeCells], ['border', observation.borderCells],
      ] as const) for (const cell of entries) {
        const geometry = grid.cells[cell], x = geometry.x + geometry.width / 2, y = geometry.y + geometry.height / 2
        if (x < left || x >= right || y < top || y >= bottom) continue
        inferredCells++; inferredArea += geometry.width * geometry.height; byKind[kind]++
        byFamily[observation.id] = (byFamily[observation.id] ?? 0) + 1
      }
    }
    return { name: guard.name, regionIds: guard.ids, envelopeFrames, envelopeArea, inferredCells, inferredArea, byFamily, byKind }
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
  let defaultCompletion: MotionCompletion | undefined
  for (const run of runs) {
    const started = performance.now(), completed = completeMotionSupport(sequence, families, run.options), milliseconds = performance.now() - started
    if (run.name === 'default') defaultCompletion = completed
    const metrics = validate(sequence, families, completed)
    results.push({ name: run.name, options: completed.options, milliseconds, ...metrics,
      characterExposure: name === 'market-pan-320' ? characterExposure(tracks, sequence, completed) : null })
    console.log(`${name} ${run.name}: ${metrics.cells.measured} measured + ${metrics.cells.motion} motion + ${metrics.cells.holes} hole + ${metrics.cells.border} border cells; `
      + `${(metrics.inferredAreaFraction * 100).toFixed(2)}% inferred area; ${milliseconds.toFixed(1)} ms`)
  }
  const disabled = completeMotionSupport(sequence, families, { maxHoleDistance: 0, maxBorderDistance: 0 })
  assert(disabled.frames.every(frame => frame.counts.holes === 0 && frame.counts.border === 0), 'Disabled geometry inferred cells')
  assert(defaultCompletion)
  const motionAssignments = (value: MotionCompletion) => value.frames.map(frame => ({ frame: frame.frame,
    observations: frame.observations.map(observation => ({ id: observation.id, cells: observation.motionCells })) }))
  assert.deepEqual(motionAssignments(disabled), motionAssignments(defaultCompletion), 'Geometry settings affected independent motion associations')
  validate(sequence, families, disabled)
  assert.equal(hash(JSON.stringify({ tracks, sequence, families })), originalHash, `${name}: raw inputs mutated`)
  scenes.push({ name, input, sha256: hash(encoded), inputHash: originalHash, source: snapshot.source, decode: snapshot.decode ?? null,
    width: tracks.width, height: tracks.height, frameCount: tracks.frameCount, familyCount: families.families.length, results,
    checks: { motionOnlyBaseline: true, originalInputsUnchanged: true, measuredIdsAndCellsPreserved: true, remainingMotionBlockersPreserved: true,
      inferredDisjoint: true, originalSeededPathsWithoutCornerCuts: true, localOriginalSeedHulls: true, competitorClearance: true,
      motionAssociationsHaveIndependentWitnesses: true, transportedContradictionVeto: true,
      actualCellAreas: true, finalNoPairFrameAbsent: true, geometryDisableWorks: true, motionIndependentOfGeometry: true } })
}
assert.equal(hash(await readFile(corePath)), coreHash, 'Completion implementation changed during this run; rerun the audit')
const path = join(output, 'regional-completion-check.json')
await writeFile(path, JSON.stringify({ schema: 'cadence-regional-completion-diagnostics', schemaVersion: 2, completedAt: new Date().toISOString(),
  coreSha256: coreHash, auditSha256: hash(await readFile(fileURLToPath(import.meta.url))),
  limitations: [
    'Structural invariants and geometric inference coverage, not recovered layers or pixel-accurate ownership.',
    'Motion cells associate existing coherent flow with a family; holes and borders have no measured vector. Neither category changes original tracking, timing or seed reach.',
    'Background and character regions may already share motion families. Preserving observed labels does not certify their semantic correctness.',
    'Market320 character envelopes use manually inspected region IDs and include adjacent background. Exposure is a review counter, not an error rate.',
    'Zero inferred character-envelope cells does not imply complete background coverage. Low-evidence interiors, sky and borders can remain unknown.',
    'All wholly unobserved objects remain ambiguous; competing observed-family clearance cannot protect objects with no accepted evidence.',
    'Sparse accepted samples without a vector remain unknown, not contradictory motion. Geometry may infer their owner but cannot certify it.',
    'Temporal checks inspect only the two neighboring frame pairs in each direction, and stop at unavailable family history or frame exits.',
    'Coverage uses actual analysis-cell area, including the half-height final row at 320x180. It is not source-pixel accuracy; cells are counted per frame.',
    'Nondefault runs are sensitivity controls, not recommended settings. Comparing coverage totals does not imply one inferred-cell set contains another.',
    'Reported timings cover completion only; cached report parsing, flow estimation, video decode and rendering are excluded.',
  ], scenes }, null, 2) + '\n')
console.log(`Completion diagnostic summary: ${path}`)
