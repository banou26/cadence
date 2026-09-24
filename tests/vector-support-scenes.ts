// Frozen support completion audit: node --import tsx tests/vector-support-scenes.ts
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { readFile, writeFile } from 'node:fs/promises'
import { basename, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { initOpenCV } from '@banou/opencv-wasm'
import { analysisFrame, discoverFrames, readFrameSnapshot } from '../src/io.ts'
import { estimateVectorCandidates, poolVectorCandidates } from '../src/vector-candidates.ts'
import { groupFrameVectors } from '../src/vector-frame-groups.ts'
import { completeFrameVectorSupport } from '../src/vector-support.ts'
import { refineVectorBorders } from '../src/vector-border.ts'
import type { MotionGrid } from '../src/regional-types.ts'
import type { FrameVectorGroups } from '../src/vector-frame-groups.ts'
import type { RegionalSupportSequence } from '../src/regions.ts'
import type { AnalysisFrame } from '../src/types.ts'

assert.equal(process.argv.length, 2)
const root = fileURLToPath(new URL('../', import.meta.url)), directory = join(root, 'test/out/layers-market-pan/diagnostics')
const hash = (value: string | Uint8Array) => createHash('sha256').update(value).digest('hex')
const inputBytes = await readFile(join(directory, 'vector-character-motion.json'))
const input = JSON.parse(inputBytes.toString()) as {
  sources: { file: string; sha256: string }[]
  results: { width: number; sourcePair: number; grid?: MotionGrid }[]
}
const files = ['tests/vector-support-scenes.ts', 'src/vector-support.ts', 'src/vector-frame-groups.ts',
  'src/vector-proximity.ts', 'src/vector-modes.ts', 'src/vector-candidates.ts', 'src/vector-border.ts', 'src/flow.ts',
  'src/io.ts', 'src/types.ts', 'src/regional-types.ts', 'package-lock.json']
const codeHashes = []
for (const file of files) codeHashes.push({ file, sha256: hash(await readFile(join(root, file))) })

function neighbors(index: number, grid: MotionGrid): number[] {
  const x = index % grid.columns, y = Math.floor(index / grid.columns), result = []
  for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
    if ((!dx && !dy) || x + dx < 0 || x + dx >= grid.columns || y + dy < 0 || y + dy >= grid.rows) continue
    result.push((y + dy) * grid.columns + x + dx)
  }
  return result
}
function unknownComponents(grid: MotionGrid, labels: Int32Array) {
  const seen = new Set<number>(), result = []
  for (let first = 0; first < labels.length; first++) {
    if (labels[first] >= 0 || seen.has(first)) continue
    const cells = [first], boundary = new Map<number, Set<number>>(), touching = new Set<string>()
    const distances = new Map<number, number>(), queue: number[] = []
    seen.add(first)
    for (let cursor = 0; cursor < cells.length; cursor++) {
      const index = cells[cursor], x = index % grid.columns, y = Math.floor(index / grid.columns)
      if (x === 0) touching.add('left')
      if (y === 0) touching.add('top')
      if (x === grid.columns - 1) touching.add('right')
      if (y === grid.rows - 1) touching.add('bottom')
      for (const next of neighbors(index, grid)) {
        const label = labels[next]
        if (label >= 0) {
          if (!boundary.has(label)) boundary.set(label, new Set())
          boundary.get(label)!.add(next)
          if (!distances.has(index)) { distances.set(index, 1); queue.push(index) }
        } else if (!seen.has(next)) { seen.add(next); cells.push(next) }
      }
    }
    for (let cursor = 0; cursor < queue.length; cursor++) for (const next of neighbors(queue[cursor], grid)) {
      if (labels[next] >= 0 || distances.has(next)) continue
      distances.set(next, distances.get(queue[cursor])! + 1); queue.push(next)
    }
    const boundaryOwners = [...boundary].sort((a, b) => a[0] - b[0]).map(([label, support]) => {
      const samples = [...support].sort((a, b) => a - b)
      return { label, cells: samples, count: samples.length,
        coherentCount: samples.filter(cell => grid.cells[cell].coherent).length,
        rowSpan: 1 + Math.max(...samples.map(cell => Math.floor(cell / grid.columns))) - Math.min(...samples.map(cell => Math.floor(cell / grid.columns))),
        columnSpan: 1 + Math.max(...samples.map(cell => cell % grid.columns)) - Math.min(...samples.map(cell => cell % grid.columns)),
        totalOwnerSupport: labels.filter(owner => owner === label).length }
    })
    const x = cells.map(index => index % grid.columns), y = cells.map(index => Math.floor(index / grid.columns))
    result.push({ cells: cells.sort((a, b) => a - b), count: cells.length, frameEdges: [...touching].sort(),
      boundsCells: { x: Math.min(...x), y: Math.min(...y), width: Math.max(...x) - Math.min(...x) + 1, height: Math.max(...y) - Math.min(...y) + 1 },
      boundaryOwners, maxReachCells: distances.size ? Math.max(...distances.values()) : null,
      category: boundary.size === 0 ? 'orphan' : boundary.size > 1 ? 'mixed' : touching.size ? 'single-owner-border' : 'single-owner-enclosed' })
  }
  return result.sort((a, b) => b.count - a.count || a.cells[0] - b.cells[0])
}
// Independently verify edge proposals with direct coordinate distances rather
// than the implementation's distance transforms; only frozen measured cells vote.
function legacyBorder(grid: MotionGrid, frame: FrameVectorGroups['frames'][number], reach: number) {
  const raw = frame.labels, proposals = new Map<number, Set<number>>()
  const qualified = new Map<string, number>(), distanceCache = new Map<string, { own: number; other: number }>()
  function distances(cell: number, owner: number) {
    const key = `${cell}:${owner}`, cached = distanceCache.get(key)
    if (cached) return cached
    const x = cell % grid.columns, y = Math.floor(cell / grid.columns)
    const result = { own: Infinity, other: Infinity }
    for (const [witness, label] of raw.entries()) {
      if (label < 0) continue
      const distance = Math.max(Math.abs(x - witness % grid.columns), Math.abs(y - Math.floor(witness / grid.columns)))
      if (label === owner) result.own = Math.min(result.own, distance)
      else result.other = Math.min(result.other, distance)
    }
    distanceCache.set(key, result)
    return result
  }
  function propose(cell: number, owner: number) {
    if (!proposals.has(cell)) proposals.set(cell, new Set())
    proposals.get(cell)!.add(owner)
  }
  const edges = [
    { name: 'left', lines: grid.rows, depth: grid.columns, start: (line: number) => line * grid.columns, stride: 1 },
    { name: 'right', lines: grid.rows, depth: grid.columns, start: (line: number) => (line + 1) * grid.columns - 1, stride: -1 },
    { name: 'top', lines: grid.columns, depth: grid.rows, start: (line: number) => line, stride: grid.columns },
    { name: 'bottom', lines: grid.columns, depth: grid.rows, start: (line: number) => (grid.rows - 1) * grid.columns + line, stride: -grid.columns },
  ]
  for (const edge of edges) {
    const rays: { prefix: number[]; owner: number; coherent: boolean }[] = []
    for (let line = 0; line < edge.lines; line++) {
      const prefix = []
      for (let step = 0; step <= reach && step < edge.depth; step++) {
        const cell = edge.start(line) + step * edge.stride, label = raw[cell]
        if (label < 0) { prefix.push(cell); continue }
        rays.push({ prefix, owner: label, coherent: frame.confidence[cell] === 2 }); break
      }
    }
    if (rays.length < Math.ceil(edge.lines / 2)) continue
    const votes = new Map<number, number>()
    for (const ray of rays) votes.set(ray.owner, (votes.get(ray.owner) ?? 0) + 1)
    const winner = [...votes].sort((a, b) => b[1] - a[1] || a[0] - b[0])[0]
    if (!winner || winner[1] < rays.length * .9 || rays.filter(ray => ray.owner === winner[0] && ray.coherent).length < 3) continue
    qualified.set(edge.name, winner[0])
    for (const ray of rays) if (ray.owner === winner[0]) for (const cell of ray.prefix) propose(cell, ray.owner)
  }
  for (const component of unknownComponents(grid, raw)) {
    if (component.category !== 'single-owner-border') continue
    const owner = component.boundaryOwners[0].label
    if (!component.frameEdges.some(edge => qualified.get(edge) === owner)) continue
    if (!component.cells.every(cell => {
      const distance = distances(cell, owner)
      return distance.own <= reach && distance.other > distance.own + 1
    })) continue
    for (const cell of component.cells) propose(cell, owner)
  }
  const expected = new Int32Array(raw.length).fill(-1)
  for (const [cell, owners] of proposals) {
    const permitted = []
    for (const owner of owners) {
      const distance = distances(cell, owner)
      if (distance.other > distance.own + 1) permitted.push(owner)
    }
    if (permitted.length === 1) expected[cell] = permitted[0]
  }
  return expected
}

function edgeEvidence(grid: MotionGrid, frame: FrameVectorGroups['frames'][number]) {
  const sizes = new Map(frame.observations.map(group => [group.id, group.cells.length]))
  const edges = [
    { name: 'left', cells: Array.from({ length: grid.rows }, (_, row) => row * grid.columns) },
    { name: 'right', cells: Array.from({ length: grid.rows }, (_, row) => (row + 1) * grid.columns - 1) },
    { name: 'top', cells: Array.from({ length: grid.columns }, (_, column) => column) },
    { name: 'bottom', cells: Array.from({ length: grid.columns }, (_, column) => (grid.rows - 1) * grid.columns + column) },
  ]
  return edges.map(edge => {
    const observed = edge.cells.map(cell => frame.labels[cell]).filter(label => label >= 0), counts = new Map<number, number>()
    for (const owner of observed) counts.set(owner, (counts.get(owner) ?? 0) + 1)
    const touching = [...counts].map(([id, edgeCells]) => ({ id, edgeCells, measuredCells: sizes.get(id)! }))
      .sort((a, b) => b.measuredCells - a.measuredCells || a.id - b.id)
    return { ...edge, observedCells: observed.length, touching }
  })
}
function edgeWinner(touching: ReturnType<typeof edgeEvidence>[number]['touching'], policy: 'guarded-largest' | 'majority' | 'unanimous') {
  const byVotes = touching.toSorted((a, b) => b.edgeCells - a.edgeCells || a.id - b.id), winner = byVotes[0]
  const measured = touching.reduce((sum, owner) => sum + owner.edgeCells, 0)
  const qualified = winner && winner.edgeCells / measured >= (policy === 'unanimous' ? 1 : .75) ? winner.id : -1
  return qualified >= 0 || policy !== 'guarded-largest' ? qualified : touching[0]?.id ?? -1
}
function expectedBorder(grid: MotionGrid, frame: FrameVectorGroups['frames'][number], reach: number,
  fallback = legacyBorder(grid, frame, reach), policy: 'guarded-largest' | 'majority' | 'unanimous' = 'guarded-largest') {
  const expected = fallback.slice(), proposals = new Map<number, Set<number>>()
  if (!reach) return expected
  for (const edge of edgeEvidence(grid, frame)) {
    const owner = edgeWinner(edge.touching, policy)
    if (owner < 0) continue
    for (const cell of edge.cells) if (frame.labels[cell] < 0) {
      if (!proposals.has(cell)) proposals.set(cell, new Set())
      proposals.get(cell)!.add(owner)
    }
  }
  // Direct observed-edge agreement has priority over weaker inward ray votes.
  // Current corner conflicts use the same original size rule; older policies abstained.
  const sizes = new Map(frame.observations.map(group => [group.id, group.cells.length]))
  for (const [cell, owners] of proposals) expected[cell] = policy === 'guarded-largest'
    ? [...owners].sort((a, b) => sizes.get(b)! - sizes.get(a)! || a - b)[0]
    : owners.size === 1 ? owners.values().next().value! : -1
  if (policy === 'guarded-largest') {
    const previous = expectedBorder(grid, frame, reach, fallback, 'majority')
    for (const [cell, owner] of previous.entries()) if (owner >= 0) expected[cell] = owner
  }
  return expected
}

function expectedHoles(grid: MotionGrid, labels: Int32Array, measuredSizes?: Map<number, number>) {
  const holes = new Int32Array(labels.length).fill(-1)
  for (const component of unknownComponents(grid, labels)) {
    if (component.frameEdges.length || !component.boundaryOwners.length || (!measuredSizes && component.boundaryOwners.length !== 1)) continue
    const winner = component.boundaryOwners.map(owner => owner.label).sort((a, b) =>
      (measuredSizes?.get(b) ?? 0) - (measuredSizes?.get(a) ?? 0) || a - b)[0]
    for (const cell of component.cells) holes[cell] = winner
  }
  return holes
}

function holeClosure(grid: MotionGrid, initial: Int32Array, measuredSizes: Map<number, number>) {
  const labels = initial.slice(), holes = new Int32Array(labels.length).fill(-1), passAdditions = []
  for (;;) {
    const additions = expectedHoles(grid, labels, measuredSizes)
    let added = 0
    for (const [cell, owner] of additions.entries()) if (owner >= 0) { labels[cell] = owner; holes[cell] = owner; added++ }
    passAdditions.push(added)
    if (!added) return { holes, passAdditions }
  }
}

function groupsHash(groups: FrameVectorGroups) {
  const fingerprint = createHash('sha256').update(JSON.stringify(groups.options))
  for (const frame of groups.frames) {
    fingerprint.update(new Uint8Array(frame.labels.buffer, frame.labels.byteOffset, frame.labels.byteLength))
    fingerprint.update(frame.confidence); fingerprint.update(JSON.stringify(frame.observations))
  }
  return fingerprint.digest('hex')
}
function audit(sequence: RegionalSupportSequence, groups: FrameVectorGroups) {
  const before = groupsHash(groups), complete = completeFrameVectorSupport(groups)
  const holesOnly = completeFrameVectorSupport(groups, { fillEdges: false })
  const edgesOnly = completeFrameVectorSupport(groups, { fillHoles: false })
  const disabled = completeFrameVectorSupport(groups, { fillHoles: false, fillEdges: false })
  const zeroReach = completeFrameVectorSupport(groups, { edgeReach: 0 })
  assert.deepEqual(completeFrameVectorSupport(groups), complete, 'Completion must be deterministic')
  const perFrame = [], totals = { measured: 0, holes: 0, border: 0, unknown: 0 }
  const legacyTotals = { measured: 0, holes: 0, border: 0, unknown: 0 }
  const previousTotals = { measured: 0, holes: 0, border: 0, unknown: 0 }
  const unanimousTotals = { measured: 0, holes: 0, border: 0, unknown: 0 }
  for (const [frameIndex, raw] of groups.frames.entries()) {
    const grid = sequence.pairs[frameIndex].grids[0], output = complete.frames[frameIndex]
    const measuredSizes = new Map(raw.observations.map(group => [group.id, group.cells.length]))
    const rawHoles = expectedHoles(grid, raw.labels), oldBorder = legacyBorder(grid, raw, complete.options.edgeReach)
    const rawLargestHoles = expectedHoles(grid, raw.labels, measuredSizes)
    const border = expectedBorder(grid, raw, complete.options.edgeReach, oldBorder)
    const edgeLabels = Int32Array.from(raw.labels, (label, cell) => label >= 0 ? label : border[cell])
    const { holes, passAdditions } = holeClosure(grid, edgeLabels, measuredSizes)
    const previousBorder = expectedBorder(grid, raw, complete.options.edgeReach, oldBorder, 'majority')
    const previousHoles = holeClosure(grid, Int32Array.from(raw.labels, (label, cell) => label >= 0 ? label : previousBorder[cell]), measuredSizes).holes
    const unanimousBorder = expectedBorder(grid, raw, complete.options.edgeReach, oldBorder, 'unanimous')
    const unanimousHoles = expectedHoles(grid, Int32Array.from(raw.labels, (label, cell) => label >= 0 ? label : unanimousBorder[cell]))
    const mixedHoleDecisions = unknownComponents(grid, edgeLabels).filter(component => !component.frameEdges.length && component.boundaryOwners.length > 1).map(component => {
      const touching = component.boundaryOwners.map(owner => ({ id: owner.label, measuredCells: measuredSizes.get(owner.label)!, touchingCells: owner.count }))
        .sort((a, b) => b.measuredCells - a.measuredCells || a.id - b.id)
      assert(touching.every(owner => owner.measuredCells > 0))
      return { cells: component.cells, count: component.count, boundsCells: component.boundsCells, touching,
        winner: touching[0].id, tiedLargest: touching.filter(owner => owner.measuredCells === touching[0].measuredCells).map(owner => owner.id) }
    })
    const counts = { measured: 0, holes: 0, border: 0, unknown: 0 }, ids = new Set(raw.observations.map(group => group.id))
    const legacyCounts = { measured: 0, holes: 0, border: 0, unknown: 0 }, changes = { added: 0, removed: 0, reassigned: 0 }
    const previousCounts = { measured: 0, holes: 0, border: 0, unknown: 0 }
    const retargeted: { cell: number; before: number; after: number; beforeProvenance: number; afterProvenance: number }[] = []
    const addedCells: { cell: number; owner: number; provenance: number }[] = []
    const unanimousCounts = { measured: 0, holes: 0, border: 0, unknown: 0 }
    const observed = new Set<number>()
    assert.deepEqual(disabled.frames[frameIndex].labels, raw.labels, 'Disabled completion must preserve exact raw labels')
    assert.deepEqual(zeroReach.frames[frameIndex], holesOnly.frames[frameIndex], 'Zero reach disables every edge rule, not enclosed holes')
    assert.deepEqual(output.observations.map(group => group.id), raw.observations.map(group => group.id))
    assert.equal(output.frame, raw.frame)
    for (const [cell, label] of raw.labels.entries()) {
      const expectedLabel = label >= 0 ? label : border[cell] >= 0 ? border[cell] : holes[cell]
      const provenance = label >= 0 ? 1 : border[cell] >= 0 ? 3 : holes[cell] >= 0 ? 2 : 0
      const previousLabel = label >= 0 ? label : previousBorder[cell] >= 0 ? previousBorder[cell] : previousHoles[cell]
      const previousProvenance = label >= 0 ? 1 : previousBorder[cell] >= 0 ? 3 : previousHoles[cell] >= 0 ? 2 : 0
      if (label >= 0) legacyCounts.measured++
      else if (rawHoles[cell] >= 0) legacyCounts.holes++
      else if (oldBorder[cell] >= 0) legacyCounts.border++
      else legacyCounts.unknown++
      if (label >= 0) previousCounts.measured++
      else if (previousBorder[cell] >= 0) previousCounts.border++
      else if (previousHoles[cell] >= 0) previousCounts.holes++
      else previousCounts.unknown++
      if (label >= 0) unanimousCounts.measured++
      else if (unanimousBorder[cell] >= 0) unanimousCounts.border++
      else if (unanimousHoles[cell] >= 0) unanimousCounts.holes++
      else unanimousCounts.unknown++
      if (previousLabel < 0 && expectedLabel >= 0) { changes.added++; addedCells.push({ cell, owner: expectedLabel, provenance }) }
      if (previousLabel >= 0 && expectedLabel < 0) changes.removed++
      if (previousLabel >= 0 && expectedLabel >= 0 && previousLabel !== expectedLabel) changes.reassigned++
      if (previousLabel >= 0 && (previousLabel !== expectedLabel || previousProvenance !== provenance)) {
        retargeted.push({ cell, before: previousLabel, after: expectedLabel, beforeProvenance: previousProvenance, afterProvenance: provenance })
      }
      assert.equal(output.labels[cell], expectedLabel, `Frozen geometry mismatch at frame${raw.frame} cell${cell}`)
      assert.equal(output.provenance[cell], provenance)
      assert.equal(holesOnly.frames[frameIndex].labels[cell], label >= 0 ? label : rawLargestHoles[cell])
      assert.equal(edgesOnly.frames[frameIndex].labels[cell], label >= 0 ? label : border[cell])
      assert(!(holes[cell] >= 0 && border[cell] >= 0), 'Hole filling cannot overwrite an edge inference')
      if (provenance === 0) counts.unknown++
      if (provenance === 1) counts.measured++
      if (provenance === 2) counts.holes++
      if (provenance === 3) counts.border++
      if (output.labels[cell] >= 0) assert(ids.has(output.labels[cell]), 'Completion cannot introduce identities')
    }
    for (const observation of output.observations) {
      assert(ids.has(observation.id))
      for (const [cells, code] of [[observation.holeCells, 2], [observation.borderCells, 3]] as const) for (const cell of cells) {
        assert(!observed.has(cell)); observed.add(cell)
        assert.equal(raw.labels[cell], -1)
        assert.equal(output.labels[cell], observation.id); assert.equal(output.provenance[cell], code)
      }
    }
    assert.equal(observed.size, counts.holes + counts.border)
    assert.deepEqual(output.counts, counts)
    assert.equal(Object.values(counts).reduce((sum, count) => sum + count, 0), raw.labels.length)
    const stalled = { openToFrame: 0, competingEnclosed: 0, unobservedEnclosed: 0 }
    for (const component of unknownComponents(grid, output.labels)) {
      assert(component.frameEdges.length > 0 || component.boundaryOwners.length === 0, 'Every enclosed hole touching measured identities must be filled at the fixed point')
      if (component.frameEdges.length) stalled.openToFrame += component.count
      else if (component.boundaryOwners.length > 1) stalled.competingEnclosed += component.count
      else { assert.equal(component.boundaryOwners.length, 0); stalled.unobservedEnclosed += component.count }
    }
    assert.equal(Object.values(stalled).reduce((sum, count) => sum + count, 0), counts.unknown)
    for (const key of ['measured', 'holes', 'border', 'unknown'] as const) totals[key] += counts[key]
    for (const key of ['measured', 'holes', 'border', 'unknown'] as const) legacyTotals[key] += legacyCounts[key]
    for (const key of ['measured', 'holes', 'border', 'unknown'] as const) previousTotals[key] += previousCounts[key]
    for (const key of ['measured', 'holes', 'border', 'unknown'] as const) unanimousTotals[key] += unanimousCounts[key]
    assert.equal(changes.removed, 0, 'The new edge rule retains every formerly assigned cell')
    assert.equal(changes.reassigned, 0, 'Extension-only completion must preserve all prior inferred owners')
    assert.equal(retargeted.length, 0, 'Extension-only completion must also preserve prior inference provenance')
    for (const decision of mixedHoleDecisions) for (const cell of decision.cells) {
      assert.equal(output.labels[cell], decision.winner); assert.equal(output.provenance[cell], 2)
    }
    perFrame.push({ frame: raw.frame, ...counts, legacy: legacyCounts, unanimous: unanimousCounts, previous: previousCounts,
      changes, retargeted, addedCells, mixedHoleDecisions, holePassAdditions: passAdditions, stalled,
      edgeDecisions: edgeEvidence(grid, raw).map(({ name, cells, observedCells, touching }) => ({ name, observedCells, touching,
        winner: edgeWinner(touching, 'guarded-largest'), previousWinner: edgeWinner(touching, 'majority'),
        usedLargestFallback: edgeWinner(touching, 'majority') < 0 && edgeWinner(touching, 'guarded-largest') >= 0,
        previousUnknownCells: cells.filter(cell => raw.labels[cell] < 0 && previousBorder[cell] < 0 && previousHoles[cell] < 0),
        remainingUnknownCells: cells.filter(cell => output.labels[cell] < 0),
        measuredCells: cells.filter(cell => raw.labels[cell] >= 0).map(cell => ({ cell, id: raw.labels[cell] })) })),
      labelsSha256: hash(new Uint8Array(output.labels.buffer, output.labels.byteOffset, output.labels.byteLength)),
      provenanceSha256: hash(output.provenance) })
  }
  assert.equal(groupsHash(groups), before, 'All option combinations must leave input groups unchanged')
  return { complete, summary: { ...totals, legacy: legacyTotals, unanimous: unanimousTotals, previous: previousTotals,
    changes: { added: perFrame.reduce((sum, frame) => sum + frame.changes.added, 0),
      removed: perFrame.reduce((sum, frame) => sum + frame.changes.removed, 0),
      reassigned: perFrame.reduce((sum, frame) => sum + frame.changes.reassigned, 0) }, perFrame, checks: {
    rawMeasuredLabelsUnchanged: true, inputGroupsUnchanged: true, noNewIds: true,
    provenanceMatchesIndependentGeometry: true, holesUseFinalEdgeGeometry: true, edgesUseOnlyOriginalMeasurements: true,
    qualifyingMeasuredEdgeMajorityPreserved: true, largestTouchingFallbackSimultaneousAndPrioritized: true,
    priorBoundedEdgeOwnersPreserved: true, allPriorInferredOwnersAndProvenancePreserved: true,
    minorityMeasuredIdsPreserved: true, cornersUseOriginalSizeAndIdTieBreak: true,
    holeClosureAtFixedPoint: true, unresolvedReasonsAccountForAllUnknownCells: true,
    mixedHoleWinnerUsesTouchingIdsOnly: true, winnerUsesOriginalMeasuredSizeAndIdTieBreak: true,
    allPriorInferenceRetargetsRecorded: true,
    observationsPartitionAdditions: true, exactDisabledNoop: true, zeroReachDisablesEdges: true, deterministicOutput: true,
  } } }
}
const results = []
for (const saved of input.results.filter(result => result.grid)) {
  const grid = saved.grid!, before = hash(JSON.stringify(grid)), width = saved.width
  const height = Math.max(...grid.cells.map(cell => cell.y + cell.height))
  const sequence = { width, height, frameCount: 2, pairs: [{ frame: 0, flow: { width, height }, grids: [grid] }] }
  const grouped = groupFrameVectors(sequence), output = grouped.frames[0]
  const checked = audit(sequence, grouped)
  const components = unknownComponents(grid, output.labels)
  const categories: Record<string, { components: number; cells: number }> = {}
  for (const component of components) {
    categories[component.category] ??= { components: 0, cells: 0 }
    categories[component.category].components++; categories[component.category].cells += component.count
  }
  assert.equal(components.reduce((sum, component) => sum + component.count, 0), output.labels.filter(label => label < 0).length)
  assert.equal(hash(JSON.stringify(grid)), before)
  results.push({ width, height, sourcePair: saved.sourcePair, gridSha256: before,
    totalCells: grid.cells.length, measuredCells: output.labels.filter(label => label >= 0).length,
    groups: output.observations.map(group => ({ id: group.id, cells: group.cells.length })), categories, components,
    completion: checked.summary, additions: checked.complete.frames[0].observations })
  console.log(JSON.stringify({ width, pair: saved.sourcePair, categories, completed: checked.complete.frames[0].counts,
    largest: components.slice(0, 4).map(component => ({ count: component.count, category: component.category,
      reach: component.maxReachCells, boundary: component.boundaryOwners.map(owner => [owner.label, owner.count, owner.coherentCount]) })) }))
}
const fixtures = results.filter(result => [0, 20, 94, 103].includes(result.sourcePair))
assert.deepEqual(fixtures.map(result => `${result.width}:${result.sourcePair}`).sort(),
  ['320:0', '320:103', '320:20', '320:94', '640:0', '640:103', '640:20', '640:94'])
for (const fixture of fixtures) {
  assert(fixture.measuredCells > 0 && fixture.completion.holes > 0 && fixture.completion.border > 0)
  if (fixture.width === 320 && [0, 20].includes(fixture.sourcePair)) {
    assert.equal(fixture.completion.unknown, 0, 'The early single-owner market fixtures must complete all winding border pockets')
  }
  if ([94, 103].includes(fixture.sourcePair)) {
    const mixedHoles = fixture.components.filter(component => component.category === 'mixed' && !component.frameEdges.length)
    assert(mixedHoles.length > 0, 'The moving fixtures must actually exercise mixed-owner enclosed gaps')
    for (const component of mixedHoles) {
      const winner = component.boundaryOwners.map(owner => owner.label).sort((a, b) =>
        fixture.groups.find(group => group.id === b)!.cells - fixture.groups.find(group => group.id === a)!.cells || a - b)[0]
      const filled = new Set(fixture.additions.find(group => group.id === winner)!.holeCells)
      for (const cell of component.cells) assert(filled.has(cell), 'An originally enclosed mixed hole must use the largest touching measured group')
    }
  }
}

const referenceBytes = await readFile(join(root, 'test/reference/scenes.json'))
const reference = JSON.parse(referenceBytes.toString()) as {
  fps: string; scenes: { name: string; frameCount: number; frames: { file: string; sha256: string }[] }[]
}
const previous = JSON.parse(await readFile(join(directory, 'vector-proximity-scenes.json'), 'utf8')) as {
  scenes: { scene: string; sourceFingerprint: string; rawSha256: string; spatialSha256: string }[]
}
const borderBytes = await readFile(join(directory, 'vector-border-scenes.json'))
const borderBaseline = JSON.parse(borderBytes.toString()) as {
  scenes: { scene: string; perFrame: { refinedSha256: string; corrections: { cell: number }[] }[] }[]
}
const sceneNames = ['street-busy', 'market-pan', 'cart-parallax', 'long-pan', 's1-day-pan', 's1-day-busy']
const reviewedSupport: { scene: string; frame: number; cells: number[]; provenance: number }[] = [
  { scene: 'street-busy', frame: 64, cells: [638, 678, 718, 758, 796, 797, 798, 836, 837, 876, 877, 878], provenance: 2 },
  { scene: 'long-pan', frame: 130, cells: [882, 883, 884, 885, 886, 887, 888, 889, 890, 891, 892, 893, 894, 909, 916], provenance: 3 },
  { scene: 'long-pan', frame: 126, cells: [918], provenance: 3 },
]
const scenes = [], started = performance.now(), analysisWidth = 320
await initOpenCV()
for (const name of sceneNames) {
  const sceneStarted = performance.now(), expected = reference.scenes.find(scene => scene.name === name)
  assert(expected, `Missing source reference for ${name}`)
  const paths = await discoverFrames(join(root, 'work/shots', name))
  assert.equal(paths.length, expected.frameCount)
  const frames: AnalysisFrame[] = [], sources: { file: string; sha256: string; analysisSha256: string }[] = []
  for (const [index, path] of paths.entries()) {
    const snapshot = await readFrameSnapshot(path), frame = analysisFrame(snapshot.frame, analysisWidth)
    assert.equal(basename(path), expected.frames[index].file)
    assert.equal(snapshot.sha256, expected.frames[index].sha256)
    frames.push(frame); sources.push({ file: basename(path), sha256: snapshot.sha256, analysisSha256: hash(frame.data) })
    if (index === 0 || (index + 1) % 40 === 0) console.log(`${name}: decode ${index + 1}/${paths.length}`)
  }
  const { width, height } = frames[0]
  const sequence: RegionalSupportSequence = { width, height, frameCount: frames.length, pairs: [] }
  const refinedSequence: RegionalSupportSequence = { ...sequence, pairs: [] }
  const timing = { decode: performance.now() - sceneStarted, estimation: 0, refinement: 0, grouping: 0, completionAndIndependentAudit: 0 }
  let tick = performance.now()
  for (let frame = 0; frame < frames.length - 1; frame++) {
    const flow = estimateVectorCandidates(frames[frame], frames[frame + 1])
    sequence.pairs.push({ frame, flow: { width, height }, grids: [poolVectorCandidates(flow, 8)] })
    if (frame === 0 || (frame + 1) % 40 === 0) console.log(`${name}: motion pairs ${frame + 1}/${frames.length - 1}`)
  }
  timing.estimation = performance.now() - tick
  for (const [index, frame] of frames.entries()) assert.equal(hash(frame.data), sources[index].analysisSha256)
  const rawSha256 = hash(JSON.stringify(sequence)), sourceFingerprint = hash(JSON.stringify(sources))
  const prior = previous.scenes.find(scene => scene.scene === name && scene.sourceFingerprint === sourceFingerprint)
  assert(prior, `Missing approved spatial baseline for ${name}`)
  assert.equal(rawSha256, prior.rawSha256, 'Completion receives the identical raw candidate input')
  tick = performance.now()
  const rawGrouped = groupFrameVectors(sequence), spatialSha256 = groupsHash(rawGrouped)
  timing.grouping = performance.now() - tick
  assert.equal(spatialSha256, prior.spatialSha256, 'Approved proximity grouping must be unchanged before completion')
  tick = performance.now()
  const expectedBorderSequence = borderBaseline.scenes.find(scene => scene.scene === name)!
  assert.equal(expectedBorderSequence.perFrame.length, sequence.pairs.length)
  let refinedCells = 0
  for (const [frame, pair] of sequence.pairs.entries()) {
    const refined = refineVectorBorders(frames[frame], frames[frame + 1], pair.grids[0])
    assert.equal(hash(JSON.stringify(refined.grid)), expectedBorderSequence.perFrame[frame].refinedSha256, 'Current editor border-refined candidate input must match its approved audit')
    assert.deepEqual(refined.corrections.map(correction => correction.cell), expectedBorderSequence.perFrame[frame].corrections.map(correction => correction.cell))
    refinedCells += refined.corrections.length
    refinedSequence.pairs.push({ ...pair, grids: [refined.grid] })
  }
  timing.refinement = performance.now() - tick
  tick = performance.now()
  const grouped = groupFrameVectors(refinedSequence), refinedSpatialSha256 = groupsHash(grouped)
  timing.grouping += performance.now() - tick
  const refinedSha256 = hash(JSON.stringify(refinedSequence))
  tick = performance.now()
  const rawChecked = audit(sequence, rawGrouped), checked = audit(refinedSequence, grouped)
  for (const fixture of reviewedSupport.filter(fixture => fixture.scene === name)) for (const cell of fixture.cells) {
    assert.equal(grouped.frames[fixture.frame].labels[cell], -1, 'Reviewed support must genuinely be inferred, not a measured fixture')
    assert.equal(checked.complete.frames[fixture.frame].labels[cell], 1, 'The reviewed foreground owner must remain selected')
    assert.equal(checked.complete.frames[fixture.frame].provenance[cell], fixture.provenance)
  }
  timing.completionAndIndependentAudit = performance.now() - tick
  assert.equal(hash(JSON.stringify(sequence)), rawSha256)
  assert.equal(hash(JSON.stringify(refinedSequence)), refinedSha256)
  for (const [index, frame] of frames.entries()) assert.equal(hash(frame.data), sources[index].analysisSha256)
  scenes.push({ scene: name, width, height, frameCount: frames.length, pairCount: sequence.pairs.length,
    sources, sourceFingerprint, rawSha256, spatialSha256, refinedSha256, refinedSpatialSha256, refinedCells,
    unrefined: rawChecked.summary, timingMilliseconds: timing,
    elapsedMilliseconds: performance.now() - sceneStarted, ...checked.summary,
    checks: { ...checked.summary.checks, rawGridsUnchanged: true, sourcePixelsUnchanged: true,
      sourceHashesMatch: true, approvedSpatialGroupingUnchanged: true, approvedBorderRefinedInputUnchanged: true } })
  const { measured, holes, border, unknown } = checked.summary
  console.log(`${name}: ${measured} measured unchanged; ${holes} hole and ${border} edge inferences; ${unknown} unresolved`)
}
for (const fixture of reviewedSupport) {
  const result = scenes.find(scene => scene.scene === fixture.scene)!.perFrame[fixture.frame]
  assert(result && result.previous.measured > 0)
  assert(!result.retargeted.some(change => fixture.cells.includes(change.cell)), 'Reviewed foreground support must not be retargeted by the guarded fallback')
}
const market25 = scenes.find(scene => scene.scene === 'market-pan')!.perFrame[25]
assert.equal(market25.unknown, 0, 'The native market25 contested right edge must close completely')
assert.deepEqual(market25.addedCells, [
  { cell: 119, owner: 0, provenance: 3 }, { cell: 799, owner: 0, provenance: 3 },
  { cell: 839, owner: 0, provenance: 3 }, { cell: 877, owner: 0, provenance: 2 },
  { cell: 878, owner: 0, provenance: 2 }, { cell: 879, owner: 0, provenance: 3 },
], 'The previously unknown native market25 cells must actually exercise extension-only completion')
for (const entry of codeHashes) assert.equal(hash(await readFile(join(root, entry.file))), entry.sha256)
await writeFile(join(directory, 'vector-support-scenes.json'), JSON.stringify({
  schema: 'cadence-vector-support-scenes', schemaVersion: 8, completedAt: new Date().toISOString(), inputSha256: hash(inputBytes), codeHashes,
  borderBaselineSha256: hash(borderBytes),
  elapsedMilliseconds: performance.now() - started, referenceSha256: hash(referenceBytes), sourceFps: reference.fps,
  settings: { analysisWidth, cellSize: 8, fillHoles: true, fillEdges: true, edgeReach: 8, workers: 1 },
  sources: input.sources, meaning: 'Main six-scene totals use approved border-refined groups; unrefined retains the raw-group control. Previous counts and changes compare against the original75percent edge rule plus largest-touching-hole closure on the SAME groups, not rejected largest-edge trials. Every prior majority-edge and bounded-fallback assignment is preserved. New largest-touching proposals can fill only cells that remained unknown under the previous edge rule; qualifying75percent edge proposals still take precedence. Otherwise the touching group with the largest ORIGINAL whole-frame measured cell count wins, ties choosing the lowest ID. Competing proposals at previously unknown corners use the frozen-size rule. Empty edges retain bounded raw fallback, and measured minorities never change. EdgeDecisions records proposal votes and original sizes; actual assignments preserve the old map before adding new support. AddedCells records every new inference, and retargeted must be empty. The largest-touching enclosed-hole rule is unchanged. Inferred area and boundary perimeter do not determine global size, and unrelated groups are ineligible. HolePassAdditions includes the final zero pass. Completion is geometric inference, not verified pixel ownership. Disabled and zero-reach controls are checked. No inferred edge can qualify another edge.',
  checks: { rawGridsUnchanged: true, allUnknownCellsAccountedFor: true, measuredLabelsUnchanged: true,
    provenanceMatchesFrozenGeometry: true, edgesBeforeHoles: true, allEightFixturesPresent: true,
    oldAndNewRulesComparedOnSameGroups: true, rawAndCurrentRefinedPipelinesAudited: true,
    reviewedStreetCloakAndLongPanSupportPreserved: true, priorOwnersAndProvenancePreserved: true,
    market25ContestedEdgeActuallyCompleted: true }, results, scenes,
}, null, 2) + '\n')
