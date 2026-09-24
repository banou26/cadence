// Real-footage fragment inference audit: node --import tsx tests/vector-fragment-scenes.ts
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { readFile, writeFile } from 'node:fs/promises'
import { basename, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { CV_8UC3, FONT_HERSHEY_SIMPLEX, LINE_AA, initOpenCV, matFromArray, putText } from '@banou/opencv-wasm'
import { analysisFrame, discoverFrames, readFrameSnapshot, writePreview } from '../src/io.ts'
import { estimateVectorCandidates, poolVectorCandidates } from '../src/vector-candidates.ts'
import { refineVectorBorders } from '../src/vector-border.ts'
import { groupFrameVectors, type FrameVectorGroups } from '../src/vector-frame-groups.ts'
import { completeFrameVectorSupport } from '../src/vector-support.ts'
import { trackFrameVectorIdentities } from '../src/vector-identities.ts'
import { mergeFrameVectorFragments, type FrameVectorFragments } from '../src/vector-fragments.ts'
import type { RegionalSupportSequence } from '../src/regions.ts'
import type { AnalysisFrame } from '../src/types.ts'

assert.equal(process.argv.length, 2)
const root = fileURLToPath(new URL('../', import.meta.url)), directory = join(root, 'test/out/layers-market-pan/diagnostics')
const hash = (value: string | Uint8Array) => createHash('sha256').update(value).digest('hex')
const baselineBytes = await readFile(join(directory, 'vector-identity-scenes.json'))
const baseline = JSON.parse(baselineBytes.toString()) as { scenes: {
  scene: string; frameCount: number; sourceFingerprint: string; rawSha256: string; refinedSha256: string
  groupsSha256: string; identitiesSha256: string; sources: { file: string; sha256: string; analysisSha256: string }[]
  perFrame: { frame: number; completedLabelsSha256: string; completedProvenanceSha256: string }[]
}[] }
// Historical receipt is fixed so regenerating this producer never requires its own old output.
const rejectedTrial = { driverCommit: 'b698b62', completedAt: '2026-09-24T15:46:35.323Z',
  reportSha256: '1fa61cf69f0dd18cd025674813344aa5d552d0e4a1a366d730dff8dc63441035', scenes: [
    { scene: 'street-busy', mergeCount: 52, changedCells: 90 }, { scene: 'market-pan', mergeCount: 29, changedCells: 166 },
    { scene: 'cart-parallax', mergeCount: 9, changedCells: 13 }, { scene: 'long-pan', mergeCount: 84, changedCells: 136 },
    { scene: 's1-day-pan', mergeCount: 11, changedCells: 13 }, { scene: 's1-day-busy', mergeCount: 10, changedCells: 12 },
  ],
  rejection: 'The first partial rule moved long-pan128 background strips into the near trunk. Shared-observed-pixel alignment favors background for8of9cells. The original raw groups were already mixed, but a display merge must not turn that uncertainty into near-trunk ownership.' }
const previousAccepted = { driverCommit: '08cbf76', changedCells: 297, scenes: [
  { scene: 'street-busy', cells: 53, transfersSha256: '1375c7ea1a0e65710c5d18937b118fc954c6d640ca42c0ef14280983048305f8' },
  { scene: 'market-pan', cells: 166, transfersSha256: 'c1f27384e1f2313742e4b91c986689f6fb72b55c4c7c8b3fa293dbdce8344828' },
  { scene: 'cart-parallax', cells: 13, transfersSha256: '83d6e59e5124ae884d363ba08d74a365fb28e074d11a1b5520e6190d9186d942' },
  { scene: 'long-pan', cells: 45, transfersSha256: 'a74f0f87eb7932797e7f6c30dbbf125a07782261ae5b8c6f18a000abd3d5ba25' },
  { scene: 's1-day-pan', cells: 12, transfersSha256: '00747c3e9fec429628b26e9b1addca8176a1e43e205cb07811c3d3fbf3915bfd' },
  { scene: 's1-day-busy', cells: 8, transfersSha256: 'd14ecaf10c97ffe649cb7e564eed46f61277be2f85e4e29778e1328b985009cf' },
] }
const previousLocalMerges = { driverCommit: 'a770c46', completedAt: '2026-09-24T16:15:19.690Z', changedCells: 305,
  reportSha256: 'b6fd13f2fd8518863f352ea9a23f323be562a9f39a94873ab54e8dd596a1489a', scenes: [
    { scene: 'street-busy', cells: 55, transfersSha256: 'b842d6923fbd3eabdde970ab44f88c96f0cd157c94361768b1e7204a5cdbe7a1' },
    { scene: 'market-pan', cells: 170, transfersSha256: 'b9bcc39bdeabe111ec78c1bb3616f7825b2a8788eb77c69cd440445aaee467ff' },
    { scene: 'cart-parallax', cells: 15, transfersSha256: '3c43d9377a0659671bfdfebf4c1db447caaa4a3f6fbb04b317c9e20517ac2975' },
    ...previousAccepted.scenes.filter(scene => ['long-pan', 's1-day-pan', 's1-day-busy'].includes(scene.scene)),
  ] }
const previousTemporalMerges = { driverCommit: '5deb0af', completedAt: '2026-09-24T16:33:03.217Z', changedCells: 340,
  reportSha256: '98404b1b02b6a985ca48cbe012a8c2548cd6a1d6c5b505391a9785432a627f41', scenes: [
    previousLocalMerges.scenes.find(scene => scene.scene === 'street-busy')!,
    { scene: 'market-pan', cells: 198, transfersSha256: 'ee7ffb723792385ff8aec6fa0cc0e4a86e9d990a5a1658c5ec0f79b8ce4a260e' },
    previousLocalMerges.scenes.find(scene => scene.scene === 'cart-parallax')!,
    { scene: 'long-pan', cells: 52, transfersSha256: '262a2493fba8407b6a01bf58314103c72495ea609b5281c26426a05364d3528c' },
    ...previousLocalMerges.scenes.filter(scene => ['s1-day-pan', 's1-day-busy'].includes(scene.scene)),
] }
const previousEnclosureMerges = { driverCommit: 'f35e57a', completedAt: '2026-09-24T16:52:20.585Z', changedCells: 362,
  reportSha256: 'c6df40232b23f334eac9ff5a4efdaba6e6ee627b98bae5c5970cb0f449d6c101', scenes: previousTemporalMerges.scenes.map(scene => scene.scene === 'market-pan'
    ? { scene: 'market-pan', cells: 220, transfersSha256: 'c52c18233dc4d82982b9602eb11daa836de50c4e2314b2010450d1c4dec04d81' } : scene) }
const rejectedObservedBoundaryTrial = { driverCommit: 'dd605cf', completedAt: '2026-09-24T16:07:54.304Z',
  reportSha256: '1821d152a80f63bea06ab39ac6178b0b8e7dc6b755f6b25c2a45601178601712', changedCells: 309,
  rejection: 'The half-observed-boundary rule repaired market82 but also moved cart27 stationary forearm cells743,744,783,784 into an adjacent moving sleeve. Identical observed pixels favor stationary motion by more than95percent; they must remain separate.' }
const files = ['tests/vector-fragment-scenes.ts', 'src/vector-fragments.ts', 'src/vector-identities.ts',
  'src/vector-support.ts', 'src/vector-frame-groups.ts', 'src/vector-proximity.ts', 'src/vector-modes.ts',
  'src/vector-candidates.ts', 'src/vector-border.ts', 'src/flow.ts', 'src/io.ts', 'package-lock.json']
const codeHashes = []
for (const file of files) codeHashes.push({ file, sha256: hash(await readFile(join(root, file))) })
function groupsHash(groups: FrameVectorGroups) {
  const fingerprint = createHash('sha256').update(JSON.stringify(groups.options))
  for (const frame of groups.frames) {
    fingerprint.update(new Uint8Array(frame.labels.buffer, frame.labels.byteOffset, frame.labels.byteLength))
    fingerprint.update(frame.confidence); fingerprint.update(JSON.stringify(frame.observations))
  }
  return fingerprint.digest('hex')
}
function adjacent(cell: number, columns: number, rows: number) {
  const x = cell % columns, y = Math.floor(cell / columns), result = []
  for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
    if ((!dx && !dy) || x + dx < 0 || x + dx >= columns || y + dy < 0 || y + dy >= rows) continue
    result.push({ cell: (y + dy) * columns + x + dx, side: dx === 0 ? dy < 0 ? 'top' : 'bottom' : dy === 0 ? dx < 0 ? 'left' : 'right' : null })
  }
  return result
}
function components(labels: Int32Array, columns: number, rows: number) {
  const seen = new Set<number>(), result = []
  for (const [cell, id] of labels.entries()) {
    if (id <= 0 || seen.has(cell)) continue
    const cells = [cell]; seen.add(cell)
    for (let i = 0; i < cells.length; i++) for (const next of adjacent(cells[i], columns, rows)) {
      if (labels[next.cell] === id && !seen.has(next.cell)) { seen.add(next.cell); cells.push(next.cell) }
    }
    result.push({ id, cells: cells.sort((a, b) => a - b) })
  }
  return result
}
function evidence(cells: number[], owner: number, raw: Int32Array, columns: number, rows: number) {
  const inside = new Set(cells), boundary = new Set<number>(), sides = new Set<string>(), counts = new Map<number, Set<number>>()
  let cardinalEdges = 0, ownerCardinalEdges = 0, backgroundCardinalEdges = 0
  for (const cell of cells) for (const next of adjacent(cell, columns, rows)) {
    if (inside.has(next.cell)) continue
    boundary.add(next.cell)
    if (!counts.has(raw[next.cell])) counts.set(raw[next.cell], new Set())
    counts.get(raw[next.cell])!.add(next.cell)
    if (next.side) {
      cardinalEdges++
      if (raw[next.cell] === owner) { ownerCardinalEdges++; sides.add(next.side) }
      if (raw[next.cell] === 0) backgroundCardinalEdges++
    }
  }
  return { boundaryCells: boundary.size, ownerCells: counts.get(owner)?.size ?? 0, sides: [...sides].sort(),
    cardinalEdges, ownerCardinalEdges, backgroundCardinalEdges,
    neighbors: [...counts].sort((a, b) => a[0] - b[0]).map(([id, cells]) => ({ id, count: cells.size })) }
}
function observedFit(a: AnalysisFrame, b: AnalysisFrame, cells: number[], dx: number, dy: number) {
  let absolute = 0, squared = 0, count = 0
  const columns = Math.ceil(a.width / 8)
  for (const cell of cells) for (let y = Math.floor(cell / columns) * 8; y < Math.min(a.height, (Math.floor(cell / columns) + 1) * 8); y++) {
    for (let x = cell % columns * 8; x < Math.min(a.width, (cell % columns + 1) * 8); x++) {
      const xx = x + dx, yy = y + dy, left = Math.floor(xx), top = Math.floor(yy), fx = xx - left, fy = yy - top
      assert(left >= 0 && top >= 0 && left + 1 < b.width && top + 1 < b.height, 'Every comparison uses the identical fully observed footprint')
      for (let channel = 0; channel < 3; channel++) {
        const sample = b.data[(top * b.width + left) * 3 + channel] * (1 - fx) * (1 - fy)
          + b.data[(top * b.width + left + 1) * 3 + channel] * fx * (1 - fy)
          + b.data[((top + 1) * b.width + left) * 3 + channel] * (1 - fx) * fy
          + b.data[((top + 1) * b.width + left + 1) * 3 + channel] * fx * fy
        const difference = a.data[(y * a.width + x) * 3 + channel] - sample
        absolute += Math.abs(difference); squared += difference * difference; count++
      }
    }
  }
  return { pixels: count / 3, meanAbsoluteCodes: absolute / count, meanSquaredCodes: squared / count }
}
type Review = { scene: string; frame: number; changes: number; newlyEligible: number; temporal: number; addedCells: number; columns: number; rows: number; before: Int32Array; after: Int32Array; merged: Uint8Array }
type FragmentMerge = FrameVectorFragments['frames'][number]['merges'][number]
const newFallback = (merge: FragmentMerge) => merge.reason === 'clipped'
  || Boolean(merge.temporal?.some(item => item.mode === 'attachment' || item.mode === 'association'))
const reportedFrames = [{ output: 42, source: 16 }, { output: 57, source: 22 }, { output: 65, source: 25 },
  { output: 71, source: 28 }, { output: 94, source: 37 }]
for (const frame of reportedFrames) assert.equal(frame.source, Math.floor(frame.output * 24000 / 1001 / 60))
const reviewCandidates: Review[] = [], newlyEligibleReviews: Review[] = [], protectedReviews: Review[] = [], scenes = [], started = performance.now()
await initOpenCV()
for (const expected of baseline.scenes) {
  const name = expected.scene, paths = await discoverFrames(join(root, 'work/shots', name)), frames: AnalysisFrame[] = [], sources = []
  assert.equal(paths.length, expected.frameCount)
  for (const [index, path] of paths.entries()) {
    const snapshot = await readFrameSnapshot(path), frame = analysisFrame(snapshot.frame, 320)
    assert.equal(basename(path), expected.sources[index].file); assert.equal(snapshot.sha256, expected.sources[index].sha256)
    frames.push(frame); sources.push({ file: basename(path), sha256: snapshot.sha256, analysisSha256: hash(frame.data) })
  }
  assert.equal(hash(JSON.stringify(sources)), expected.sourceFingerprint)
  const { width, height } = frames[0], sequence: RegionalSupportSequence = { width, height, frameCount: frames.length, pairs: [] }
  const refinedSequence: RegionalSupportSequence = { ...sequence, pairs: [] }
  for (let frame = 0; frame < frames.length - 1; frame++) {
    const grid = poolVectorCandidates(estimateVectorCandidates(frames[frame], frames[frame + 1]), 8)
    sequence.pairs.push({ frame, flow: { width, height }, grids: [grid] })
    refinedSequence.pairs.push({ frame, flow: { width, height }, grids: [refineVectorBorders(frames[frame], frames[frame + 1], grid).grid] })
  }
  assert.equal(hash(JSON.stringify(sequence)), expected.rawSha256)
  assert.equal(hash(JSON.stringify(refinedSequence)), expected.refinedSha256)
  const groups = groupFrameVectors(refinedSequence), support = completeFrameVectorSupport(groups), identities = trackFrameVectorIdentities(groups)
  assert.equal(groupsHash(groups), expected.groupsSha256)
  assert.equal(hash(JSON.stringify(identities)), expected.identitiesSha256)
  const supportHash = hash(JSON.stringify(support)), identityHash = hash(JSON.stringify(identities)), tick = performance.now()
  const derived = mergeFrameVectorFragments(groups, support, identities), milliseconds = performance.now() - tick
  assert.deepEqual(mergeFrameVectorFragments(groups, support, identities), derived)
  const disabled = mergeFrameVectorFragments(groups, support, identities, { enabled: false })
  const history = new Map<number, Set<number>>()
  for (const frame of identities.frames) for (const item of frame.observations) {
    if (!history.has(item.trackId)) history.set(item.trackId, new Set())
    history.get(item.trackId)!.add(frame.frame)
  }
  const perFrame: { frame: number; changedCells: number; changedMeasuredCells: number; newlyEligibleBoundaryCells: number;
    temporalCells: number; addedCells: number; merges: AuditMerge[]; beforeTrackLabelsSha256: string; afterTrackLabelsSha256: string }[] = []
  function inspectTemporalWitness(frame: number, witnessFrame: number, cells: number[], hostTrack: number, childTrack: number, association: boolean) {
    const side = witnessFrame < frame ? -1 : 1
    const nearest = [...history.get(hostTrack)!].filter(other => (other - frame) * side > 0 && Math.abs(other - frame) <= 12)
      .sort((a, b) => Math.abs(a - frame) - Math.abs(b - frame)).slice(0, 3)
    assert(nearest.includes(witnessFrame), 'A temporal donor must be among the three nearest original host observations on its side')
    let dx = 0, dy = 0
    for (let step = Math.min(frame, witnessFrame); step < Math.max(frame, witnessFrame); step++) {
      const camera = groups.frames[step].observations.find(group => group.id === 0)
      assert(camera && Number.isFinite(camera.dx) && Number.isFinite(camera.dy), 'Temporal donors cannot cross missing camera evidence')
      dx += camera.dx * side; dy += camera.dy * side
    }
    const witness = groups.frames[witnessFrame], witnessMapping = new Map(identities.frames[witnessFrame].observations.map(item => [item.groupId, item.trackId]))
    const host = witness.observations.find(group => witnessMapping.get(group.id) === hostTrack)!
    const eligible = association ? components(witness.labels, derived.columns, derived.rows).filter(component => {
      if (witnessMapping.get(component.id) !== childTrack || component.cells.length > derived.options.maxCells * 4
        || host.cells.length < component.cells.length * 4 || component.cells.some(cell => witness.confidence[cell] !== 2
          || cell % derived.columns === 0 || cell % derived.columns === derived.columns - 1
          || cell < derived.columns || cell >= (derived.rows - 1) * derived.columns)) return false
      const observed = history.get(childTrack)!
      let first = witnessFrame, last = witnessFrame
      while (observed.has(first - 1)) first--
      while (observed.has(last + 1)) last++
      if (last - first + 1 > derived.options.maxRun) return false
      const check = evidence(component.cells, host.id, witness.labels, derived.columns, derived.rows)
      const child = witness.observations.find(group => group.id === component.id)!
      const dominant = witness.observations.find(group => group.id === 0)
      const motionContradiction = dominant && Math.hypot(host.dx - dominant.dx, host.dy - dominant.dy) > groups.options.tolerance
        && Math.hypot(child.dx - dominant.dx, child.dy - dominant.dy) * 2 < Math.hypot(child.dx - host.dx, child.dy - host.dy)
      return check.neighbors.every(item => item.id === -1 || item.id === host.id)
        && check.ownerCells >= check.boundaryCells * .75 && check.sides.length === 4
        && check.ownerCardinalEdges >= check.cardinalEdges * .9
        && Math.hypot(child.dx - host.dx, child.dy - host.dy) <= groups.options.tolerance && !motionContradiction
    }) : []
    const covered: number[] = [], hostCells: number[] = [], projections = []
    const enclosed: { groupId: number; hostGroupId: number; cells: number[]; currentCells: number[] }[] = []
    for (const cell of cells) {
      const left = cell % derived.columns * derived.cellSize, top = Math.floor(cell / derived.columns) * derived.cellSize
      const x = (left + Math.min(width, left + derived.cellSize)) / 2 + dx
      const y = (top + Math.min(height, top + derived.cellSize)) / 2 + dy
      assert(x >= 0 && x < width && y >= 0 && y < height, 'Every projected candidate center must remain observed')
      const target = Math.floor(y / 8) * derived.columns + Math.floor(x / 8), rawId = witness.labels[target]
      const track = rawId < 0 ? -1 : witnessMapping.get(rawId)!
      assert(track <= 0 || track === hostTrack || track === childTrack, 'A third measured foreground track vetoes the whole temporal donor')
      if (track === hostTrack && witness.confidence[target] === 2) { covered.push(cell); hostCells.push(cell) }
      else if (association && track === childTrack) {
        const component = eligible.find(component => component.cells.includes(target))
        if (component) {
          let record = enclosed.find(item => item.cells[0] === component.cells[0])
          if (!record) { record = { groupId: component.id, hostGroupId: host.id, cells: component.cells, currentCells: [] }; enclosed.push(record) }
          record.currentCells.push(cell); covered.push(cell)
        }
      }
      projections.push({ cell, target, group: rawId, track, confidence: witness.confidence[target] })
    }
    return { frame: witnessFrame, cells: covered, hostCells, enclosed, projections }
  }
  type ConnectedEvidence = ReturnType<typeof evidence> & {
    cells: number[]; backgroundNeighbors: number; measuredBoundaryCells: number; enclosed: boolean; partial: boolean;
    expanded: boolean; expandedGeometry: boolean; clippedGeometry: boolean; attachmentGeometry: boolean; associationGeometry: boolean;
    previousBoundaryCoverageSatisfied: boolean; motion?: { childDominant: number; childHost: number; hostDominant: number };
    motionContradiction: boolean; hostMeasuredCells: number;
    temporalEvidence?: { mode: NonNullable<FragmentMerge['temporal']>[number]['mode']; witnesses: ReturnType<typeof inspectTemporalWitness>[]; commonCells: number[] }
  }
  type AuditMerge = FrameVectorFragments['frames'][number]['merges'][number] & {
    connectedEvidence: ConnectedEvidence[]; newlyEligibleBoundaryRule: boolean
  }
  for (const [index, output] of derived.frames.entries()) {
    const raw = groups.frames[index], completed = support.frames[index], mapping = new Map(identities.frames[index].observations.map(item => [item.groupId, item.trackId]))
    assert.equal(hash(new Uint8Array(completed.labels.buffer)), expected.perFrame[index].completedLabelsSha256)
    assert.equal(hash(completed.provenance), expected.perFrame[index].completedProvenanceSha256)
    const before = Int32Array.from(completed.labels, id => id < 0 ? -1 : mapping.get(id)!)
    assert.deepEqual(disabled.frames[index].trackLabels, before)
    assert.deepEqual(disabled.frames[index].merges, []); assert(disabled.frames[index].merged.every(value => value === 0))
    const rawComponents = components(raw.labels, derived.columns, derived.rows)
    const completeComponents = components(completed.labels, derived.columns, derived.rows), changed = new Set<number>(), merges: AuditMerge[] = []
    for (const merge of output.merges) {
      assert(merge.fromGroupId > 0 && merge.toGroupId > 0 && merge.fromGroupId !== merge.toGroupId)
      assert.equal(merge.fromTrackId, mapping.get(merge.fromGroupId)); assert.equal(merge.toTrackId, mapping.get(merge.toGroupId))
      const host = raw.observations.find(group => group.id === merge.toGroupId)!
      assert(host && history.get(merge.toTrackId)!.size >= 2)
      const completeComponent = completeComponents.find(component => component.cells.includes(merge.cells[0]))!
      assert.deepEqual(merge.cells, completeComponent.cells, 'A merge may transfer only its original connected completed component')
      assert.deepEqual(merge.measuredCells, merge.cells.filter(cell => raw.labels[cell] === merge.fromGroupId))
      assert(merge.measuredCells.length > 0 && merge.cells.length <= merge.measuredCells.length * 4)
      const observed = history.get(merge.fromTrackId)!, connectedEvidence: ConnectedEvidence[] = []
      let first = index, last = index
      while (observed.has(first - 1)) first--
      while (observed.has(last + 1)) last++
      assert.equal(merge.runLength, last - first + 1); assert(merge.runLength <= derived.options.maxRun)
      for (const component of rawComponents.filter(component => component.id === merge.fromGroupId && merge.measuredCells.includes(component.cells[0]))) {
        assert(component.cells.every(cell => merge.measuredCells.includes(cell)))
        const expanded = component.cells.length > derived.options.maxCells * 4
        assert(component.cells.length <= derived.options.maxCells * (expanded ? 8 : 4)
          && host.cells.length >= component.cells.length * (expanded ? 2 : 4))
        const borderSides = new Set<string>()
        for (const cell of component.cells) {
          if (cell % derived.columns === 0) borderSides.add('left')
          if (cell % derived.columns === derived.columns - 1) borderSides.add('right')
          if (cell < derived.columns) borderSides.add('top')
          if (cell >= (derived.rows - 1) * derived.columns) borderSides.add('bottom')
        }
        if (!newFallback(merge)) assert.equal(borderSides.size, 0, 'Original stages remain interior-only')
        const check = evidence(component.cells, merge.toGroupId, raw.labels, derived.columns, derived.rows)
        assert.deepEqual(check.neighbors.filter(item => item.id > 0).map(item => item.id), [merge.toGroupId])
        const enclosed = check.neighbors.every(item => item.id === -1 || item.id === merge.toGroupId)
          && check.ownerCells >= check.boundaryCells * .75 && check.sides.length === 4 && check.ownerCardinalEdges >= check.cardinalEdges * .9
        const backgroundNeighbors = check.neighbors.find(item => item.id === 0)?.count ?? 0
        const measuredBoundaryCells = check.ownerCells + backgroundNeighbors
        const partial = component.cells.length <= derived.options.maxCells && measuredBoundaryCells >= check.boundaryCells * .5
          && check.sides.length >= 2 && check.ownerCells >= backgroundNeighbors * 2
        const temporalProof = merge.temporal?.find(item => item.cells.length === component.cells.length
          && item.cells.every((cell, i) => cell === component.cells[i]))
        const temporalGeometry = component.cells.length > derived.options.maxCells && measuredBoundaryCells >= check.boundaryCells * .5
          && check.sides.length >= 2 && check.ownerCells >= backgroundNeighbors * 2
        const child = raw.observations.find(group => group.id === component.id)!, dominant = raw.observations.find(group => group.id === 0)
        const expandedGeometry = expanded && component.cells.every(cell => raw.confidence[cell] === 2)
          && check.ownerCells >= check.boundaryCells * .8 && check.sides.length === 4
          && check.ownerCardinalEdges >= check.cardinalEdges * .9 && check.backgroundCardinalEdges === 0
          && Math.hypot(child.dx - host.dx, child.dy - host.dy) <= groups.options.tolerance
        const coherentNearMotion = component.cells.every(cell => raw.confidence[cell] === 2)
          && Math.hypot(child.dx - host.dx, child.dy - host.dy) <= groups.options.tolerance
        const strongAttachment = !expanded && component.cells.length > derived.options.maxCells && coherentNearMotion && check.ownerCells >= check.boundaryCells * .75
          && check.ownerCardinalEdges >= check.cardinalEdges * .8 && check.sides.length === 4
        const clippedGeometry = !expanded && coherentNearMotion && borderSides.size === 1
          && check.neighbors.every(item => item.id === -1 || item.id === merge.toGroupId)
          && check.ownerCells >= check.boundaryCells * .75 && check.ownerCardinalEdges >= check.cardinalEdges * .9
          && ['left', 'right', 'top', 'bottom'].every(side => borderSides.has(side) || check.sides.includes(side))
        const attachmentGeometry = !expanded && coherentNearMotion && (borderSides.size === 1
          ? measuredBoundaryCells >= check.boundaryCells * .5 && check.sides.length >= 2 && check.ownerCells >= backgroundNeighbors * 2
          : borderSides.size === 0 && strongAttachment)
        const associationGeometry = borderSides.size === 0 && strongAttachment
        assert(newFallback(merge) ? merge.reason === 'clipped' ? clippedGeometry
          : temporalProof?.mode === 'attachment' ? attachmentGeometry : temporalProof?.mode === 'association' && associationGeometry
          : expanded ? temporalProof && expandedGeometry : enclosed || partial || (temporalProof && temporalGeometry),
          'Every transfer must be justified by original measured neighbors, never completed enclosure')
        const previousBoundaryCoverageSatisfied = enclosed || check.ownerCells >= check.boundaryCells * .5
        const motion = dominant ? { childDominant: Math.hypot(child.dx - dominant.dx, child.dy - dominant.dy),
          childHost: Math.hypot(child.dx - host.dx, child.dy - host.dy), hostDominant: Math.hypot(host.dx - dominant.dx, host.dy - dominant.dy) } : undefined
        const motionContradiction = (!previousBoundaryCoverageSatisfied || Boolean(temporalProof) || newFallback(merge)) && motion !== undefined
          && motion.hostDominant > groups.options.tolerance && motion.childDominant * 2 < motion.childHost
        assert.equal(motionContradiction, false, 'A weak-coverage partial merge cannot contradict clear original dominant-like motion')
        let temporalEvidence: ConnectedEvidence['temporalEvidence']
        if (temporalProof) {
          assert(newFallback(merge) ? attachmentGeometry || associationGeometry : expanded ? expandedGeometry : !enclosed && !partial && temporalGeometry,
            'Temporal evidence extends larger partials or strongly enclosed larger fragments, never existing local decisions')
          assert.equal(temporalProof.witnesses.length, 2)
          const [a, b] = temporalProof.witnesses
          assert(a.frame < b.frame, 'Temporal witnesses must be distinct and chronological')
          if (temporalProof.mode === 'bracketed' || temporalProof.mode === 'association') assert(a.frame < index && b.frame > index)
          else if (temporalProof.mode === 'attachment') {
            assert(attachmentGeometry)
            assert((a.frame < index && b.frame < index) || (a.frame > index && b.frame > index)
              || (a.frame < index && b.frame > index))
          }
          else if (temporalProof.mode === 'enclosure') {
            assert(expandedGeometry, 'Same-side established-track support is exclusive to the expanded near-enclosure branch')
            assert((a.frame < index && b.frame < index) || (a.frame > index && b.frame > index))
          }
          else {
            assert.equal(temporalProof.mode, 'birth')
            assert.equal(expanded, false, 'Birth remains exclusive to the original smaller-fragment branch')
            assert(a.frame > index && b.frame > index)
            assert.equal(Math.min(...history.get(merge.fromTrackId)!), index)
            assert.equal(Math.min(...history.get(merge.toTrackId)!), index)
          }
          const witnesses = temporalProof.witnesses.map(witness => {
            const association = temporalProof.mode === 'association'
            const inspection = inspectTemporalWitness(index, witness.frame, component.cells, merge.toTrackId, merge.fromTrackId, association)
            assert.deepEqual(witness.cells, inspection.cells)
            if (association) {
              assert.deepEqual(witness.hostCells, inspection.hostCells, 'Direct host measurements are separately labeled from association support')
              assert.deepEqual(witness.enclosed, inspection.enclosed, 'Association proof names complete independently enclosed raw donor components and exact projected current cells')
            } else {
              assert.equal(witness.hostCells, undefined); assert.equal(witness.enclosed, undefined)
            }
            return inspection
          })
          const commonCells = witnesses[0].cells.filter(cell => witnesses[1].cells.includes(cell))
          assert.deepEqual(temporalProof.commonCells, commonCells)
          assert(commonCells.length >= component.cells.length * .75, 'Both raw donors must support the same three quarters of candidate cells')
          temporalEvidence = { mode: temporalProof.mode, witnesses, commonCells }
        }
        connectedEvidence.push({ cells: component.cells, ...check, backgroundNeighbors, measuredBoundaryCells, enclosed, partial, expanded, expandedGeometry,
          clippedGeometry, attachmentGeometry, associationGeometry,
          previousBoundaryCoverageSatisfied, motion, motionContradiction, temporalEvidence, hostMeasuredCells: host.cells.length })
      }
      assert.equal(connectedEvidence.reduce((sum, component) => sum + component.cells.length, 0), merge.measuredCells.length)
      const temporalCount = connectedEvidence.filter(component => component.temporalEvidence).length
      assert.equal(merge.temporal?.length ?? 0, temporalCount)
      assert.equal(merge.reason, temporalCount ? 'temporal' : merge.reason === 'clipped' && connectedEvidence.every(component => component.clippedGeometry)
        ? 'clipped' : connectedEvidence.every(component => component.enclosed) ? 'enclosed' : 'partial')
      assert(!output.merges.some(other => other.fromGroupId === merge.toGroupId), 'Derived transfers cannot form merging chains')
      for (const cell of merge.cells) {
        assert(!changed.has(cell)); changed.add(cell)
        assert.equal(completed.labels[cell], merge.fromGroupId); assert.equal(output.trackLabels[cell], merge.toTrackId)
      }
      merges.push({ ...merge, connectedEvidence, newlyEligibleBoundaryRule: connectedEvidence.some(item => !item.previousBoundaryCoverageSatisfied) })
    }
    for (const [cell, label] of before.entries()) {
      assert.equal(output.merged[cell], Number(changed.has(cell)))
      if (!changed.has(cell)) assert.equal(output.trackLabels[cell], label)
      else assert(label > 0 && output.trackLabels[cell] > 0 && output.trackLabels[cell] !== label)
      if (completed.labels[cell] <= 0) assert.equal(output.trackLabels[cell], label, 'Dominant-group0 and unknown labels are immutable; this is not semantic background proof')
    }
    const newlyEligible = merges.filter(item => item.newlyEligibleBoundaryRule).reduce((sum, item) => sum + item.cells.length, 0)
    const temporal = merges.filter(item => item.reason === 'temporal').reduce((sum, item) => sum + item.cells.length, 0)
    const addedCells = merges.filter(newFallback).reduce((sum, item) => sum + item.cells.length, 0)
    const record = { frame: index, changedCells: changed.size, changedMeasuredCells: merges.reduce((sum, item) => sum + item.measuredCells.length, 0),
      newlyEligibleBoundaryCells: newlyEligible, temporalCells: temporal, addedCells, merges,
      beforeTrackLabelsSha256: hash(new Uint8Array(before.buffer)), afterTrackLabelsSha256: hash(new Uint8Array(output.trackLabels.buffer)) }
    perFrame.push(record)
    if ((name === 'long-pan' && index === 128) || (name === 'cart-parallax' && index === 27)) protectedReviews.push({ scene: name, frame: index, changes: changed.size, newlyEligible, temporal, addedCells,
      columns: derived.columns, rows: derived.rows, before, after: output.trackLabels.slice(), merged: output.merged.slice() })
    const requested = reportedFrames.some(frame => frame.source === index)
    if ((name === 'market-pan' && (requested || [49, 67, 79, 82, 115].includes(index))) || changed.size > 0) {
      const candidate = { scene: name, frame: index, changes: changed.size, newlyEligible, temporal, addedCells, columns: derived.columns, rows: derived.rows,
        before, after: output.trackLabels.slice(), merged: output.merged.slice() }
      if (name === 'market-pan') { if (requested || [49, 67, 79, 82, 115].includes(index) || addedCells > 0) reviewCandidates.push(candidate) }
      else {
        const prior = reviewCandidates.findIndex(item => item.scene === name)
        if (prior < 0) reviewCandidates.push(candidate)
        else if (changed.size > reviewCandidates[prior].changes) reviewCandidates[prior] = candidate
        const previousNew = newlyEligibleReviews.findIndex(item => item.scene === name)
        const score = addedCells * 1000000 + temporal * 1000 + newlyEligible
        if (score > 0 && (previousNew < 0 || score > newlyEligibleReviews[previousNew].addedCells * 1000000
          + newlyEligibleReviews[previousNew].temporal * 1000 + newlyEligibleReviews[previousNew].newlyEligible)) {
          if (previousNew < 0) newlyEligibleReviews.push(candidate)
          else newlyEligibleReviews[previousNew] = candidate
        }
      }
    }
  }
  if (name === 'market-pan') {
    for (const [frame, cells, reason, mode] of [[16, [719, 759, 799, 839], 'temporal', 'attachment'],
      [22, [599], 'clipped', undefined],
      [25, [594, 595, 596, 597, 598, 599, 634, 635, 636, 637, 638, 639], 'clipped', undefined],
      [28, [555, 556, 594, 595, 596, 597, 633, 634, 635, 636, 637], 'temporal', 'attachment'],
      [37, [587, 588, 628, 629, 668, 669, 670, 710, 711, 752, 792, 832], 'temporal', 'association']] as const) {
      const matches = derived.frames[frame].merges.filter(merge => merge.measuredCells.includes(cells[0]))
      assert.equal(matches.length, 1, `Missing requested output-frame repair at native source${frame}`)
      assert.deepEqual(matches[0].measuredCells, cells); assert.equal(matches[0].reason, reason)
      assert.equal(matches[0].temporal?.[0].mode, mode)
    }
    assert.equal(derived.frames[22].merged[839], 0, 'The weakly attached lower edge cell has no trustworthy host donors and stays separate')
    const association37 = derived.frames[37].merges.find(merge => merge.cells.includes(587))!.temporal![0]
    assert.deepEqual(association37.witnesses.map(witness => witness.frame), [34, 40])
    assert.equal(association37.commonCells.length, 12)
    assert.deepEqual(association37.witnesses.map(witness => witness.hostCells!.length), [8, 6])
    for (const [frame, fromId, toId, count] of [[76, 2, 1, 12], [79, 2, 1, 10], [82, 2, 1, 12], [82, 3, 4, 4], [85, 2, 1, 16], [115, 2, 1, 1]]) {
      const matches = derived.frames[frame].merges.filter(item => item.fromGroupId === fromId && item.toGroupId === toId)
      assert.equal(matches.length, 1, `Missing concrete market${frame} interior-fragment repair`)
      assert.equal(matches[0].measuredCells.length, count)
    }
    assert.deepEqual(derived.frames[115].merges.find(item => item.fromGroupId === 2)!.measuredCells, [589])
    const head = perFrame[82].merges.find(item => item.fromGroupId === 3 && item.toGroupId === 4)!
    assert.deepEqual(head.measuredCells, [389, 390, 428, 429]); assert.equal(head.reason, 'partial')
    assert.equal(head.newlyEligibleBoundaryRule, true)
    assert.deepEqual(head.connectedEvidence[0].neighbors, [{ id: -1, count: 5 }, { id: 0, count: 3 }, { id: 4, count: 6 }])
    assert.equal(head.connectedEvidence[0].measuredBoundaryCells, 9)
    for (const [frame, cells, mode] of [[49, [582, 583, 584, 622, 623, 624, 663, 664, 703, 704, 741, 742, 743, 744, 781, 782, 783, 784, 822, 823, 824, 864], 'enclosure'],
      [67, [695, 696, 735, 736, 775, 776, 777, 815, 816, 817, 857], 'bracketed'],
      [79, [388, 389, 390, 428, 429, 430, 431, 469], 'birth']] as const) {
      const matches = derived.frames[frame].merges.filter(merge => merge.cells.includes(cells[0]))
      assert.equal(matches.length, 1, `Missing concrete market${frame} temporal fragment repair`)
      assert.deepEqual(matches[0].cells, cells); assert.equal(matches[0].reason, 'temporal')
      assert.equal(matches[0].temporal?.length, 1); assert.equal(matches[0].temporal![0].mode, mode)
    }
    assert.equal(groups.frames[49].labels[903], 0)
    assert.equal(derived.frames[49].trackLabels[903], 0); assert.equal(derived.frames[49].merged[903], 0)
    const enclosed49 = perFrame[49].merges.find(merge => merge.cells.includes(582))!
    assert.equal(enclosed49.connectedEvidence.length, 1)
    assert.equal(enclosed49.connectedEvidence[0].expandedGeometry, true)
    assert.equal(enclosed49.connectedEvidence[0].ownerCells, 25); assert.equal(enclosed49.connectedEvidence[0].boundaryCells, 30)
    assert.equal(enclosed49.connectedEvidence[0].ownerCardinalEdges, 24); assert.equal(enclosed49.connectedEvidence[0].cardinalEdges, 26)
    assert.equal(enclosed49.connectedEvidence[0].backgroundCardinalEdges, 0)
    assert.deepEqual(enclosed49.temporal![0].witnesses.map(item => item.frame), [52, 55])
    assert.equal(enclosed49.temporal![0].commonCells.length, 18)
    const left = groups.frames[109].observations.find(group => group.id === 2)!
    assert.equal(left.cells.length, 8)
    const leftTrack = identities.frames[109].observations.find(item => item.groupId === 2)!.trackId
    for (const cell of left.cells) { assert.equal(derived.frames[109].trackLabels[cell], leftTrack); assert.equal(derived.frames[109].merged[cell], 0) }
    for (const frame of [94, 103]) assert.equal(derived.frames[frame].merges.length, 0, 'Separated actor fixtures must remain unchanged')
  }
  let protectedStrip, protectedForearm
  if (name === 'cart-parallax') {
    const cells = [743, 744, 783, 784], frame = 27
    const original = groups.frames[frame].observations.find(item => item.id === 31)!
    const host = groups.frames[frame].observations.find(item => item.id === 3)!
    const dominant = groups.frames[frame].observations.find(item => item.id === 0)!
    const identity = identities.frames[frame].observations.find(item => item.groupId === 31)!
    assert(original && host && dominant && identity)
    for (const cell of cells) {
      assert(original.cells.includes(cell)); assert.equal(groups.frames[frame].confidence[cell], 2)
      assert.equal(derived.frames[frame].merged[cell], 0); assert.equal(derived.frames[frame].trackLabels[cell], identity.trackId)
    }
    const fits = cells.map(cell => ({ cell,
      original: observedFit(frames[frame], frames[frame + 1], [cell], original.dx, original.dy),
      host: observedFit(frames[frame], frames[frame + 1], [cell], host.dx, host.dy),
      dominant: observedFit(frames[frame], frames[frame + 1], [cell], dominant.dx, dominant.dy) }))
    for (const fit of fits) assert(fit.original.meanAbsoluteCodes < fit.host.meanAbsoluteCodes * .05)
    const motion = { childDominant: Math.hypot(original.dx - dominant.dx, original.dy - dominant.dy),
      childHost: Math.hypot(original.dx - host.dx, original.dy - host.dy), hostDominant: Math.hypot(host.dx - dominant.dx, host.dy - dominant.dy) }
    assert(motion.hostDominant > groups.options.tolerance && motion.childDominant * 2 < motion.childHost)
    protectedForearm = { frame, cells, fits, motion, originalTrackPreserved: true,
      meaning: 'A separately visible stationary forearm next to a moving sleeve. Photometry is a regression control, not a production input to the geometry-only merger.' }
  }
  if (name === 'long-pan') {
    const cells = [186, 226, 266, 306, 346, 626, 665, 666, 706], frame = 128
    const group = groups.frames[frame].observations.find(item => item.id === 3)!
    const identity = identities.frames[frame].observations.find(item => item.groupId === 3)!
    assert(group && identity && group.cells.length === 20)
    assert.equal(derived.frames[frame].merges.length, 0, 'The reviewed near-trunk background strips must not be merged')
    for (const cell of cells) {
      assert(group.cells.includes(cell)); assert.equal(derived.frames[frame].merged[cell], 0)
      assert.equal(derived.frames[frame].trackLabels[cell], identity.trackId)
    }
    const background = groups.frames[frame].observations.find(item => item.id === 0)!, trunk = groups.frames[frame].observations.find(item => item.id === 1)!
    const fits = cells.map(cell => ({ cell,
      background: observedFit(frames[frame], frames[frame + 1], [cell], background.dx, background.dy),
      trunk: observedFit(frames[frame], frames[frame + 1], [cell], trunk.dx, trunk.dy) }))
    for (const fit of fits.slice(0, 5)) assert(fit.background.meanAbsoluteCodes < fit.trunk.meanAbsoluteCodes * .5)
    assert.equal(fits.filter(fit => fit.background.meanAbsoluteCodes < fit.trunk.meanAbsoluteCodes).length, 8)
    protectedStrip = { frame, cells, fits, units: '8bitBGR codes on identical64observed pixels per cell, bilinear A-to-B comparison',
      originalTrackPreserved: true, noDerivedMerges: true }
  }
  assert.equal(groupsHash(groups), expected.groupsSha256); assert.equal(hash(JSON.stringify(support)), supportHash)
  assert.equal(hash(JSON.stringify(identities)), identityHash)
  assert.equal(hash(JSON.stringify(sequence)), expected.rawSha256); assert.equal(hash(JSON.stringify(refinedSequence)), expected.refinedSha256)
  for (const [index, frame] of frames.entries()) assert.equal(hash(frame.data), sources[index].analysisSha256)
  const changedCells = perFrame.reduce((sum, frame) => sum + frame.changedCells, 0), mergeCount = perFrame.reduce((sum, frame) => sum + frame.merges.length, 0)
  const previousTransfers = perFrame.flatMap(frame => frame.merges.filter(merge => !newFallback(merge) && merge.reason !== 'temporal' && !merge.newlyEligibleBoundaryRule)
    .flatMap(merge => merge.cells.map(cell => [frame.frame, cell, merge.fromGroupId, merge.toGroupId, merge.fromTrackId, merge.toTrackId])))
    .sort((a, b) => a[0] - b[0] || a[1] - b[1])
  const accepted = previousAccepted.scenes.find(scene => scene.scene === name)!
  assert.equal(previousTransfers.length, accepted.cells)
  assert.equal(hash(JSON.stringify(previousTransfers)), accepted.transfersSha256, 'Every previously accepted derived transfer must retain its exact source and target group/track')
  const previousLocalTransfers = perFrame.flatMap(frame => frame.merges.filter(merge => !newFallback(merge) && merge.reason !== 'temporal')
    .flatMap(merge => merge.cells.map(cell => [frame.frame, cell, merge.fromGroupId, merge.toGroupId, merge.fromTrackId, merge.toTrackId])))
    .sort((a, b) => a[0] - b[0] || a[1] - b[1])
  const localAccepted = previousLocalMerges.scenes.find(scene => scene.scene === name)!
  assert.equal(previousLocalTransfers.length, localAccepted.cells)
  assert.equal(hash(JSON.stringify(previousLocalTransfers)), localAccepted.transfersSha256, 'All305local-stage transfers must survive unchanged before temporal additions')
  const previousTemporalTransfers = perFrame.flatMap(frame => frame.merges.filter(merge => !newFallback(merge) && !merge.connectedEvidence.some(item => item.expanded))
    .flatMap(merge => merge.cells.map(cell => [frame.frame, cell, merge.fromGroupId, merge.toGroupId, merge.fromTrackId, merge.toTrackId])))
    .sort((a, b) => a[0] - b[0] || a[1] - b[1])
  const temporalAccepted = previousTemporalMerges.scenes.find(scene => scene.scene === name)!
  assert.equal(previousTemporalTransfers.length, temporalAccepted.cells)
  assert.equal(hash(JSON.stringify(previousTemporalTransfers)), temporalAccepted.transfersSha256,
    'All340previous transfers must retain their exact source and target group/track before larger-enclosure additions')
  const previousEnclosureTransfers = perFrame.flatMap(frame => frame.merges.filter(merge => !newFallback(merge))
    .flatMap(merge => merge.cells.map(cell => [frame.frame, cell, merge.fromGroupId, merge.toGroupId, merge.fromTrackId, merge.toTrackId])))
    .sort((a, b) => a[0] - b[0] || a[1] - b[1])
  const enclosureAccepted = previousEnclosureMerges.scenes.find(scene => scene.scene === name)!
  assert.equal(previousEnclosureTransfers.length, enclosureAccepted.cells)
  assert.equal(hash(JSON.stringify(previousEnclosureTransfers)), enclosureAccepted.transfersSha256,
    'All362previous transfers must preserve exact source and target group/track before clipped and association fallback')
  const previousTransferComparison = { retained: previousEnclosureTransfers.length, added: changedCells - previousEnclosureTransfers.length, lost: 0, retargeted: 0,
    transfersSha256: enclosureAccepted.transfersSha256, original340TransfersSha256: temporalAccepted.transfersSha256, original305TransfersSha256: localAccepted.transfersSha256,
    original297TransfersSha256: accepted.transfersSha256 }
  scenes.push({ scene: name, width, height, frameCount: frames.length, pairCount: perFrame.length, sourceFingerprint: expected.sourceFingerprint,
    groupsSha256: expected.groupsSha256, identitiesSha256: identityHash, supportSha256: supportHash, milliseconds,
    options: derived.options, mergeCount, changedCells, perFrame, protectedStrip, protectedForearm, previousTransferComparison,
    checks: { allFrozenInputsUnchanged: true, approvedSourceAndGroupHashes: true,
      approvedCompletedSupportAndIdentityHashes: true, deterministic: true, disabledNoop: true, exactRecordedChangeScope: true,
      independentMeasuredBoundaryEvidence: true, partialBoundaryAtLeastHalfObserved: true, partialHostOutvotesBackgroundTwoToOne: true,
      weakCoverageMotionVeto: true, allPreviousDerivedTransfersPreservedExactly: true,
      temporalRawCoherentWitnessesAndDistinctAssociationEvidence: true, temporalCommonCoverageAndWitnessModes: true,
      expandedNearEnclosureAndRawMotionEvidence: true,
      clippedVisibleEnclosureAndAllCoherentMotion: true, smallAttachmentRawDonorsOnly: true,
      associationDonorComponentsIndependentlyEnclosed: true, all362PreviousAssignmentsRetainedExactly: true,
      temporalRunAndObservedHostEvidence: true, noDominantOrUnknownChanges: true,
      noNewIdentities: true, noMergeChains: true, measuredAndInferredAttachmentScopesVerified: true } })
  console.log(`${name}: ${mergeCount} component merges; ${changedCells} derived cells; ${milliseconds.toFixed(1)}ms; all upstream bytes unchanged`)
}

const reviewSelections = [...reviewCandidates.filter(item => item.scene === 'market-pan'), ...protectedReviews,
  ...newlyEligibleReviews.sort((a, b) => b.addedCells - a.addedCells || b.temporal - a.temporal || b.newlyEligible - a.newlyEligible).slice(0, 2)]
const reviews = reviewSelections.filter((item, index) => reviewSelections.findIndex(other => other.scene === item.scene && other.frame === item.frame) === index)
const panelWidth = 640, panelHeight = 360, rowHeight = 392, sheetWidth = panelWidth * 3, sheetHeight = rowHeight * reviews.length
const sheet = new Uint8Array(sheetWidth * sheetHeight * 3).fill(22)
function color(id: number) {
  if (id === 0) return [220, 150, 70]
  const hue = (id * .61803398875) % 1 * 6, f = hue - Math.floor(hue), a = Math.round(220 * (1 - f)) + 35, b = Math.round(220 * f) + 35
  const rgb = [[255, b, 35], [a, 255, 35], [35, 255, b], [35, a, 255], [b, 35, 255], [255, 35, a]][Math.floor(hue) % 6]
  return [rgb[2], rgb[1], rgb[0]]
}
for (const [row, item] of reviews.entries()) {
  const snapshot = await readFrameSnapshot(join(root, 'work/shots', item.scene, `f${String(item.frame).padStart(5, '0')}.png`))
  assert.equal(snapshot.sha256, baseline.scenes.find(scene => scene.scene === item.scene)!.sources[item.frame].sha256)
  const source = analysisFrame(snapshot.frame, panelWidth)
  assert.equal(source.height, panelHeight)
  for (let panel = 0; panel < 3; panel++) for (let y = 0; y < panelHeight; y++) for (let x = 0; x < panelWidth; x++) {
    const cell = Math.floor(y / 2 / 8) * item.columns + Math.floor(x / 2 / 8), id = (panel === 1 ? item.before : item.after)[cell]
    const tint = color(Math.max(0, id)), opacity = panel && id >= 0 ? id === 0 ? .22 : .48 : 0
    for (let channel = 0; channel < 3; channel++) sheet[((row * rowHeight + 32 + y) * sheetWidth + panel * panelWidth + x) * 3 + channel]
      = Math.round(source.data[(y * panelWidth + x) * 3 + channel] * (1 - opacity) + tint[channel] * opacity)
  }
}
using image = matFromArray(sheetHeight, sheetWidth, CV_8UC3, sheet)
for (const [row, item] of reviews.entries()) for (const [panel, title] of ['Source', 'Original tracked support', 'Derived fragment membership'].entries()) {
  putText(image, `${item.scene} ${item.frame} | ${title}${panel === 2 ? ` | ${item.changes} cells (+${item.addedCells})` : ''}`,
    { x: panel * panelWidth + 8, y: row * rowHeight + 22 }, FONT_HERSHEY_SIMPLEX, .53, [240, 240, 240, 0], 1, LINE_AA)
}
for (const entry of codeHashes) assert.equal(hash(await readFile(join(root, entry.file))), entry.sha256)
await writePreview(join(directory, 'vector-fragment-review.png'), sheetWidth, sheetHeight, image.data.slice())
await writeFile(join(directory, 'vector-fragment-scenes.json'), JSON.stringify({ schema: 'cadence-vector-fragment-scenes', schemaVersion: 7,
  completedAt: new Date().toISOString(), elapsedMilliseconds: performance.now() - started, codeHashes, baselineSha256: hash(baselineBytes),
  rejectedTrial, previousAccepted, previousLocalMerges, previousTemporalMerges, previousEnclosureMerges, rejectedObservedBoundaryTrial,
  reportedFrames, remainingReportedFragment: { scene: 'market-pan', source: 22, cells: [839],
    reason: 'The one-cell lower edge fragment has only one measured host side and later projected cells belong to a different original track; it is not silently merged.' },
  fallbackMeaning: 'All362previous transfers remain exactly fingerprinted, alongside earlier340,305and297receipts. New fallbacks run after those stages and never rewrite their decisions. Clipped components of at most20coherent raw cells require one touched edge, strict measured enclosure on every visible side, a4xhost, compatible motion and no motion contradiction. Smaller attachment candidates require compatible coherent motion plus strong interior enclosure or original partial geometry at a single edge; two original host donors cover the same75percent of candidate cells, including same-side observations. Association mode is bracketed only: each direct-host pixel is recorded separately from child-track pixels inside an independently strictly enclosed original raw donor component. Those donor components must independently pass size20,host4x,short-run,coherence,motion,all4sides,75percent unique hostboundary and90percent hostcardinal thresholds, with no other known owner. No merged or completed label supplies temporal evidence. Every target center remains on-screen and foreign measured tracks veto the witness. Source16,22head,25,28and37 correspond to reported output42,57,65,71and94; source22lowercell839 remains unresolved rather than bypassing evidence. These remain inferred coarse memberships, not pixel-perfect semantic masks.',
  previousStageMeaning: 'Derived component-local display membership, not a modification of measured vectors, original groups, completed support or tracked identities. Every transfer has independent original-neighbor and temporal-run evidence recorded. Original dominant-group0 and unknown labels never change; this does not prove semantic background preservation because erroneous motion groups can already contain background pixels. Partial candidates require at least half their boundary to be observed and twice as many measured host neighbors as dominant-group0 neighbors. Unknowns abstain from owner votes, but mostly missing boundaries still refuse. NewlyEligibleBoundaryRule flags decisions that failed the previous host-only50percent boundary gate. Weak-coverage and temporal candidates must not contradict strong dominant-compatible child motion. Original temporal additions retain local geometry guards for components larger than5and no larger than20cells; donors bracket the current frame, except simultaneously first-observed host/child tracks may use two future donors. Expanded components larger than20and no larger than40cells require a host at least twice their size, all-coherent raw child cells, at least80percent measured host boundary, all4cardinal sides, at least90percent host cardinal contacts, no cardinal dominant contacts, and child-host motion within the group tolerance. Expanded candidates additionally require the same raw temporal evidence; if bracketing is unavailable, enclosure mode may use two chronological donors on the same side. Every temporal path requires two original coherent host footprints covering the same75percent of current cells after camera alignment. Donors cannot cross missing camera evidence or contain a third foreground track, and never use completed or derived labels. All340previous assignments are independently fingerprinted and retained exactly, including target group and track IDs; earlier305and297receipts remain checked too. Rejected long-pan128 and cart27 ownership contradictions are rechecked from identical observed source pixels. Market49checks the22cell near-enclosure extension with untouched adjacent dominant cell903;67lower11cells and79head8cells preserve the previous temporal paths;82and115preserve prior screenshot repairs, and109retains the independent left actor. These geometric and temporal checks do not establish semantic ownership of small independently animated objects without labeled footage; visual review is required before promoting output.',
  review: { file: 'vector-fragment-review.png', rows: reviews.map(({ scene, frame, changes, newlyEligible, temporal, addedCells }) => ({ scene, frame, changes, newlyEligible, temporal, addedCells })) }, scenes,
}, null, 2) + '\n')
