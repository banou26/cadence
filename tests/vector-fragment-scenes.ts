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
import { mergeFrameVectorFragments } from '../src/vector-fragments.ts'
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
  let cardinalEdges = 0, ownerCardinalEdges = 0
  for (const cell of cells) for (const next of adjacent(cell, columns, rows)) {
    if (inside.has(next.cell)) continue
    boundary.add(next.cell)
    if (!counts.has(raw[next.cell])) counts.set(raw[next.cell], new Set())
    counts.get(raw[next.cell])!.add(next.cell)
    if (next.side) {
      cardinalEdges++
      if (raw[next.cell] === owner) { ownerCardinalEdges++; sides.add(next.side) }
    }
  }
  return { boundaryCells: boundary.size, ownerCells: counts.get(owner)?.size ?? 0, sides: [...sides].sort(),
    cardinalEdges, ownerCardinalEdges, neighbors: [...counts].sort((a, b) => a[0] - b[0]).map(([id, cells]) => ({ id, count: cells.size })) }
}
type Review = { scene: string; frame: number; changes: number; columns: number; rows: number; before: Int32Array; after: Int32Array; merged: Uint8Array }
const reviewCandidates: Review[] = [], scenes = [], started = performance.now()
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
  const perFrame = []
  for (const [index, output] of derived.frames.entries()) {
    const raw = groups.frames[index], completed = support.frames[index], mapping = new Map(identities.frames[index].observations.map(item => [item.groupId, item.trackId]))
    assert.equal(hash(new Uint8Array(completed.labels.buffer)), expected.perFrame[index].completedLabelsSha256)
    assert.equal(hash(completed.provenance), expected.perFrame[index].completedProvenanceSha256)
    const before = Int32Array.from(completed.labels, id => id < 0 ? -1 : mapping.get(id)!)
    assert.deepEqual(disabled.frames[index].trackLabels, before)
    assert.deepEqual(disabled.frames[index].merges, []); assert(disabled.frames[index].merged.every(value => value === 0))
    const rawComponents = components(raw.labels, derived.columns, derived.rows)
    const completeComponents = components(completed.labels, derived.columns, derived.rows), changed = new Set<number>(), merges = []
    for (const merge of output.merges) {
      assert(merge.fromGroupId > 0 && merge.toGroupId > 0 && merge.fromGroupId !== merge.toGroupId)
      assert.equal(merge.fromTrackId, mapping.get(merge.fromGroupId)); assert.equal(merge.toTrackId, mapping.get(merge.toGroupId))
      const host = raw.observations.find(group => group.id === merge.toGroupId)!
      assert(host && history.get(merge.toTrackId)!.size >= 2)
      const completeComponent = completeComponents.find(component => component.cells.includes(merge.cells[0]))!
      assert.deepEqual(merge.cells, completeComponent.cells, 'A merge may transfer only its original connected completed component')
      assert.deepEqual(merge.measuredCells, merge.cells.filter(cell => raw.labels[cell] === merge.fromGroupId))
      assert(merge.measuredCells.length > 0 && merge.cells.length <= merge.measuredCells.length * 4)
      const observed = history.get(merge.fromTrackId)!, connectedEvidence = []
      let first = index, last = index
      while (observed.has(first - 1)) first--
      while (observed.has(last + 1)) last++
      assert.equal(merge.runLength, last - first + 1); assert(merge.runLength <= derived.options.maxRun)
      for (const component of rawComponents.filter(component => component.id === merge.fromGroupId && merge.measuredCells.includes(component.cells[0]))) {
        assert(component.cells.every(cell => merge.measuredCells.includes(cell)))
        assert(component.cells.length <= derived.options.maxCells * 4 && host.cells.length >= component.cells.length * 4)
        assert(component.cells.every(cell => cell % derived.columns > 0 && cell % derived.columns < derived.columns - 1
          && Math.floor(cell / derived.columns) > 0 && Math.floor(cell / derived.columns) < derived.rows - 1))
        const check = evidence(component.cells, merge.toGroupId, raw.labels, derived.columns, derived.rows)
        assert.deepEqual(check.neighbors.filter(item => item.id > 0).map(item => item.id), [merge.toGroupId])
        const enclosed = check.neighbors.every(item => item.id === -1 || item.id === merge.toGroupId)
          && check.ownerCells >= check.boundaryCells * .75 && check.sides.length === 4 && check.ownerCardinalEdges >= check.cardinalEdges * .9
        const partial = component.cells.length <= derived.options.maxCells && check.ownerCells >= check.boundaryCells * .5 && check.sides.length >= 2
        assert(enclosed || partial, 'Every transfer must be justified by original measured neighbors, never completed enclosure')
        connectedEvidence.push({ cells: component.cells, ...check, enclosed, partial, hostMeasuredCells: host.cells.length })
      }
      assert.equal(connectedEvidence.reduce((sum, component) => sum + component.cells.length, 0), merge.measuredCells.length)
      assert.equal(merge.reason, connectedEvidence.every(component => component.enclosed) ? 'enclosed' : 'partial')
      assert(!output.merges.some(other => other.fromGroupId === merge.toGroupId), 'Derived transfers cannot form merging chains')
      for (const cell of merge.cells) {
        assert(!changed.has(cell)); changed.add(cell)
        assert.equal(completed.labels[cell], merge.fromGroupId); assert.equal(output.trackLabels[cell], merge.toTrackId)
      }
      merges.push({ ...merge, connectedEvidence })
    }
    for (const [cell, label] of before.entries()) {
      assert.equal(output.merged[cell], Number(changed.has(cell)))
      if (!changed.has(cell)) assert.equal(output.trackLabels[cell], label)
      else assert(label > 0 && output.trackLabels[cell] > 0 && output.trackLabels[cell] !== label)
      if (completed.labels[cell] <= 0) assert.equal(output.trackLabels[cell], label, 'Background and unknown cells are immutable')
    }
    const record = { frame: index, changedCells: changed.size, changedMeasuredCells: merges.reduce((sum, item) => sum + item.measuredCells.length, 0), merges,
      beforeTrackLabelsSha256: hash(new Uint8Array(before.buffer)), afterTrackLabelsSha256: hash(new Uint8Array(output.trackLabels.buffer)) }
    perFrame.push(record)
    if ((name === 'market-pan' && [85, 115].includes(index)) || changed.size > 0) {
      const candidate = { scene: name, frame: index, changes: changed.size, columns: derived.columns, rows: derived.rows,
        before, after: output.trackLabels.slice(), merged: output.merged.slice() }
      if (name === 'market-pan') { if ([85, 115].includes(index)) reviewCandidates.push(candidate) }
      else {
        const prior = reviewCandidates.findIndex(item => item.scene === name)
        if (prior < 0) reviewCandidates.push(candidate)
        else if (changed.size > reviewCandidates[prior].changes) reviewCandidates[prior] = candidate
      }
    }
  }
  if (name === 'market-pan') {
    for (const [frame, fromId, toId, count] of [[76, 2, 1, 12], [79, 2, 1, 10], [82, 2, 1, 12], [85, 2, 1, 16], [115, 2, 1, 1]]) {
      const matches = derived.frames[frame].merges.filter(item => item.fromGroupId === fromId && item.toGroupId === toId)
      assert.equal(matches.length, 1, `Missing concrete market${frame} interior-fragment repair`)
      assert.equal(matches[0].measuredCells.length, count)
    }
    assert.deepEqual(derived.frames[115].merges.find(item => item.fromGroupId === 2)!.measuredCells, [589])
    const left = groups.frames[109].observations.find(group => group.id === 2)!
    assert.equal(left.cells.length, 8)
    const leftTrack = identities.frames[109].observations.find(item => item.groupId === 2)!.trackId
    for (const cell of left.cells) { assert.equal(derived.frames[109].trackLabels[cell], leftTrack); assert.equal(derived.frames[109].merged[cell], 0) }
    for (const frame of [94, 103]) assert.equal(derived.frames[frame].merges.length, 0, 'Separated actor fixtures must remain unchanged')
  }
  assert.equal(groupsHash(groups), expected.groupsSha256); assert.equal(hash(JSON.stringify(support)), supportHash)
  assert.equal(hash(JSON.stringify(identities)), identityHash)
  assert.equal(hash(JSON.stringify(sequence)), expected.rawSha256); assert.equal(hash(JSON.stringify(refinedSequence)), expected.refinedSha256)
  for (const [index, frame] of frames.entries()) assert.equal(hash(frame.data), sources[index].analysisSha256)
  const changedCells = perFrame.reduce((sum, frame) => sum + frame.changedCells, 0), mergeCount = perFrame.reduce((sum, frame) => sum + frame.merges.length, 0)
  scenes.push({ scene: name, width, height, frameCount: frames.length, pairCount: perFrame.length, sourceFingerprint: expected.sourceFingerprint,
    groupsSha256: expected.groupsSha256, identitiesSha256: identityHash, supportSha256: supportHash, milliseconds,
    options: derived.options, mergeCount, changedCells, perFrame, checks: { allFrozenInputsUnchanged: true, approvedSourceAndGroupHashes: true,
      approvedCompletedSupportAndIdentityHashes: true, deterministic: true, disabledNoop: true, exactRecordedChangeScope: true,
      independentMeasuredBoundaryEvidence: true, temporalRunAndObservedHostEvidence: true, noBackgroundOrUnknownChanges: true,
      noNewIdentities: true, noMergeChains: true, measuredAndInferredAttachmentScopesVerified: true } })
  console.log(`${name}: ${mergeCount} component merges; ${changedCells} derived cells; ${milliseconds.toFixed(1)}ms; all upstream bytes unchanged`)
}

const reviews = [...reviewCandidates.filter(item => item.scene === 'market-pan'),
  ...reviewCandidates.filter(item => item.scene !== 'market-pan').sort((a, b) => b.changes - a.changes).slice(0, 2)]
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
  putText(image, `${item.scene} ${item.frame} | ${title}${panel === 2 ? ` | ${item.changes} cells` : ''}`,
    { x: panel * panelWidth + 8, y: row * rowHeight + 22 }, FONT_HERSHEY_SIMPLEX, .53, [240, 240, 240, 0], 1, LINE_AA)
}
for (const entry of codeHashes) assert.equal(hash(await readFile(join(root, entry.file))), entry.sha256)
await writePreview(join(directory, 'vector-fragment-review.png'), sheetWidth, sheetHeight, image.data.slice())
await writeFile(join(directory, 'vector-fragment-scenes.json'), JSON.stringify({ schema: 'cadence-vector-fragment-scenes', schemaVersion: 1,
  completedAt: new Date().toISOString(), elapsedMilliseconds: performance.now() - started, codeHashes, baselineSha256: hash(baselineBytes),
  meaning: 'Derived component-local display membership, not a modification of measured vectors, original groups, completed support or tracked identities. Every transfer has independent original-neighbor and temporal-run evidence recorded. No background or unknown cell changes. Native market controls exercise enclosed and nearly enclosed fragments while retaining the independent left actor at109. These geometric checks do not establish semantic ownership of small independently animated objects without labeled footage; visual review is required before promoting output.',
  review: { file: 'vector-fragment-review.png', rows: reviews.map(({ scene, frame, changes }) => ({ scene, frame, changes })) }, scenes,
}, null, 2) + '\n')
