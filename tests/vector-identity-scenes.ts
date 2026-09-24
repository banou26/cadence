// Frozen display-identity audit: node --import tsx tests/vector-identity-scenes.ts
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { readFile, writeFile } from 'node:fs/promises'
import { basename, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { initOpenCV } from '@banou/opencv-wasm'
import { analysisFrame, discoverFrames, readFrameSnapshot } from '../src/io.ts'
import { estimateVectorCandidates, poolVectorCandidates } from '../src/vector-candidates.ts'
import { refineVectorBorders } from '../src/vector-border.ts'
import { groupFrameVectors, type FrameVectorGroups } from '../src/vector-frame-groups.ts'
import { completeFrameVectorSupport } from '../src/vector-support.ts'
import { trackFrameVectorIdentities } from '../src/vector-identities.ts'
import type { RegionalSupportSequence } from '../src/regions.ts'
import type { AnalysisFrame } from '../src/types.ts'

assert.equal(process.argv.length, 2)
const root = fileURLToPath(new URL('../', import.meta.url)), directory = join(root, 'test/out/layers-market-pan/diagnostics')
const hash = (value: string | Uint8Array) => createHash('sha256').update(value).digest('hex')
const referenceBytes = await readFile(join(root, 'test/reference/scenes.json'))
const reference = JSON.parse(referenceBytes.toString()) as {
  fps: string; scenes: { name: string; frameCount: number; frames: { file: string; sha256: string }[] }[]
}
const supportBytes = await readFile(join(directory, 'vector-support-scenes.json'))
const supportBaseline = JSON.parse(supportBytes.toString()) as {
  schemaVersion: number; scenes: {
    scene: string; sourceFingerprint: string; rawSha256: string; spatialSha256: string
    refinedSha256: string; refinedSpatialSha256: string
    perFrame: { frame: number; labelsSha256: string; provenanceSha256: string }[]
  }[]
}
assert(supportBaseline.schemaVersion >= 8, 'Require the approved extension-only support baseline')
const files = ['tests/vector-identity-scenes.ts', 'src/vector-identities.ts', 'src/vector-support.ts',
  'src/vector-frame-groups.ts', 'src/vector-proximity.ts', 'src/vector-modes.ts', 'src/vector-candidates.ts',
  'src/vector-border.ts', 'src/flow.ts', 'src/io.ts', 'src/types.ts', 'src/regional-types.ts', 'package-lock.json']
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

function audit(groups: FrameVectorGroups) {
  const before = groupsHash(groups), completion = completeFrameVectorSupport(groups)
  const start = performance.now(), identities = trackFrameVectorIdentities(groups)
  const milliseconds = performance.now() - start
  assert.deepEqual(trackFrameVectorIdentities(groups), identities, 'Display identities must be deterministic')
  assert.equal(groupsHash(groups), before, 'Tracking cannot change labels, confidence, observations or velocity representatives')
  assert.deepEqual(completeFrameVectorSupport(groups), completion, 'Tracking cannot change inferred support either')
  const summaries = new Map<number, { id: number; firstFrame: number; lastFrame: number; observations: number }>()
  const perFrame = [], columns = Math.ceil(groups.width / groups.cellSize)
  assert.equal(identities.frames.length, groups.frames.length)
  for (const [index, frame] of groups.frames.entries()) {
    const tracked = identities.frames[index], seen = new Set<number>()
    assert.equal(tracked.frame, frame.frame)
    assert.deepEqual(tracked.observations.map(item => item.groupId), frame.observations.map(group => group.id).sort((a, b) => a - b))
    const observations = frame.observations.map(group => {
      const identity = tracked.observations.find(item => item.groupId === group.id)!
      assert(Number.isSafeInteger(identity.trackId) && identity.trackId >= 0)
      assert(!seen.has(identity.trackId), 'Different frame-local groups cannot share a display identity')
      seen.add(identity.trackId)
      assert.equal(identity.trackId === 0, group.id === 0, 'Held foreground must not acquire the dominant-background identity')
      const prior = summaries.get(identity.trackId)
      assert.equal(identity.previousFrame, prior?.lastFrame ?? null)
      if (prior) {
        if (identity.trackId !== 0) {
          assert(frame.frame - prior.lastFrame - 1 <= identities.options.maxGap)
          assert(identity.score !== null && Number.isFinite(identity.score) && identity.score >= 0 && identity.score <= 1)
        }
        prior.lastFrame = frame.frame; prior.observations++
      } else {
        assert.equal(identity.score, null)
        summaries.set(identity.trackId, { id: identity.trackId, firstFrame: frame.frame, lastFrame: frame.frame, observations: 1 })
      }
      const xs = group.cells.map(cell => cell % columns), ys = group.cells.map(cell => Math.floor(cell / columns))
      return { ...identity, motionId: group.motionId, count: group.cells.length, strongCells: group.strongCells,
        dx: group.dx, dy: group.dy, cells: [...group.cells],
        centroidCells: { x: xs.reduce((sum, x) => sum + x + .5, 0) / xs.length, y: ys.reduce((sum, y) => sum + y + .5, 0) / ys.length },
        boundsCells: { x: Math.min(...xs), y: Math.min(...ys), width: Math.max(...xs) - Math.min(...xs) + 1, height: Math.max(...ys) - Math.min(...ys) + 1 } }
    })
    const expectedDormant = [...summaries.values()].filter(track => track.id !== 0 && !seen.has(track.id)
      && frame.frame - track.lastFrame <= identities.options.maxGap).map(track => track.id).sort((a, b) => a - b)
    assert.deepEqual(tracked.dormantTrackIds, expectedDormant, 'Every unexpired missing foreground identity must remain dormant')
    perFrame.push({ frame: frame.frame, observations, dormantTrackIds: tracked.dormantTrackIds,
      completedLabelsSha256: hash(new Uint8Array(completion.frames[index].labels.buffer)),
      completedProvenanceSha256: hash(completion.frames[index].provenance) })
  }
  assert.deepEqual(identities.tracks, [...summaries.values()].sort((a, b) => a.id - b.id))
  return { milliseconds, options: identities.options, identitiesSha256: hash(JSON.stringify(identities)),
    tracks: identities.tracks, perFrame, checks: { groupsByteIdentical: true, completionByteIdentical: true,
      deterministic: true, exactOneToOneMapping: true, independentTrackAndDormancySummary: true, dominantIdentityPreserved: true } }
}

function marketControls(result: ReturnType<typeof audit>, width: number, cellSize: number) {
  const columns = Math.ceil(width / cellSize)
  const actor = (frame: number, role: 'left' | 'right') => {
    const candidates = result.perFrame[frame].observations.filter(group => group.groupId > 0).map(group => ({ group,
      count: group.cells.filter(cell => {
        const x = (cell % columns + .5) * cellSize, y = (Math.floor(cell / columns) + .5) * cellSize
        return role === 'left' ? x >= 32 && x < 112 && y >= 96 && y < 180 : x >= 208 && x < 256 && y >= 64 && y < 128
      }).length })).filter(item => item.count >= (role === 'left' ? 8 : 20)).sort((a, b) => b.count - a.count)
    assert.equal(candidates.length, 1, `Expected exactly one nonempty ${role} actor region at market${frame}`)
    return candidates[0].group
  }
  const leftFrames = [88, 91, 94, 97, 103, 109], rightFrames = [88, 91, 94, 97, 100, 103, 106, 109]
  const left = leftFrames.map(frame => ({ frame, ...actor(frame, 'left') }))
  const right = rightFrames.map(frame => ({ frame, ...actor(frame, 'right') }))
  assert.equal(new Set(left.map(item => item.trackId)).size, 1, 'The left actor must retain identity through five missing pairs and shrinking support')
  assert.equal(new Set(right.map(item => item.trackId)).size, 1, 'The right actor must retain identity across alternating frame-local IDs')
  assert.notEqual(left[0].trackId, right[0].trackId, 'Distant actors must not exchange identities')
  assert.deepEqual([actor(94, 'left').groupId, actor(94, 'right').groupId], [1, 2])
  assert.deepEqual([actor(109, 'left').groupId, actor(109, 'right').groupId], [2, 1], 'The fixture must actually exercise the local-ID swap')
  assert.deepEqual([actor(103, 'left').count, actor(109, 'left').count], [49, 8])
  const earlierCells = new Set(actor(103, 'left').cells)
  assert(actor(109, 'left').cells.every(cell => earlierCells.has(cell)))
  for (const frame of [89, 90, 92, 93, 95, 96, 98, 99, 101, 102, 104, 105, 107, 108, 110]) {
    assert.equal(result.perFrame[frame].observations.length, 1, 'Held fixtures contain background only; tracking must not manufacture actor masks')
    assert.equal(result.perFrame[frame].observations[0].groupId, 0)
    for (const trackId of [left[0].trackId, right[0].trackId]) assert(result.perFrame[frame].dormantTrackIds.includes(trackId))
  }
  for (const frame of [100, 106]) assert(result.perFrame[frame].dormantTrackIds.includes(left[0].trackId))
  const compact = (items: typeof left) => items.map(({ frame, groupId, trackId, count, previousFrame, score, centroidCells, boundsCells }) =>
    ({ frame, groupId, trackId, count, previousFrame, score, centroidCells, boundsCells }))
  console.log(JSON.stringify({ marketControls: { left: compact(left), right: compact(right) } }))
  return { left: compact(left), right: compact(right), checks: { stableAcrossHolds: true,
    localIdSwapDoesNotSwapIdentity: true, fiveMissingPairsRetained: true, subsetShrinkRetained: true, noHeldMasksInvented: true } }
}

const sceneNames = ['street-busy', 'market-pan', 'cart-parallax', 'long-pan', 's1-day-pan', 's1-day-busy']
const scenes = [], started = performance.now()
await initOpenCV()
for (const name of sceneNames) {
  const expected = reference.scenes.find(scene => scene.name === name)!, baseline = supportBaseline.scenes.find(scene => scene.scene === name)!
  assert(expected && baseline)
  const paths = await discoverFrames(join(root, 'work/shots', name)), frames: AnalysisFrame[] = [], sources = []
  assert.equal(paths.length, expected.frameCount)
  for (const [index, path] of paths.entries()) {
    const snapshot = await readFrameSnapshot(path), frame = analysisFrame(snapshot.frame, 320)
    assert.equal(basename(path), expected.frames[index].file); assert.equal(snapshot.sha256, expected.frames[index].sha256)
    frames.push(frame); sources.push({ file: basename(path), sha256: snapshot.sha256, analysisSha256: hash(frame.data) })
  }
  const { width, height } = frames[0], sourceFingerprint = hash(JSON.stringify(sources))
  assert.equal(sourceFingerprint, baseline.sourceFingerprint)
  const sequence: RegionalSupportSequence = { width, height, frameCount: frames.length, pairs: [] }
  const refinedSequence: RegionalSupportSequence = { ...sequence, pairs: [] }
  for (let frame = 0; frame < frames.length - 1; frame++) {
    const grid = poolVectorCandidates(estimateVectorCandidates(frames[frame], frames[frame + 1]), 8)
    sequence.pairs.push({ frame, flow: { width, height }, grids: [grid] })
    refinedSequence.pairs.push({ frame, flow: { width, height }, grids: [refineVectorBorders(frames[frame], frames[frame + 1], grid).grid] })
  }
  const rawSha256 = hash(JSON.stringify(sequence)), refinedSha256 = hash(JSON.stringify(refinedSequence))
  assert.equal(rawSha256, baseline.rawSha256); assert.equal(refinedSha256, baseline.refinedSha256)
  const rawGroups = groupFrameVectors(sequence), groups = groupFrameVectors(refinedSequence)
  const rawGroupsSha256 = groupsHash(rawGroups), groupsSha256 = groupsHash(groups)
  assert.equal(rawGroupsSha256, baseline.spatialSha256); assert.equal(groupsSha256, baseline.refinedSpatialSha256)
  const current = audit(groups), unrefined = audit(rawGroups)
  for (const [index, frame] of current.perFrame.entries()) {
    assert.equal(frame.completedLabelsSha256, baseline.perFrame[index].labelsSha256, 'Approved support labels must remain exactly unchanged')
    assert.equal(frame.completedProvenanceSha256, baseline.perFrame[index].provenanceSha256)
  }
  const controls = name === 'market-pan' ? marketControls(current, width, groups.cellSize) : undefined
  assert.equal(hash(JSON.stringify(sequence)), rawSha256); assert.equal(hash(JSON.stringify(refinedSequence)), refinedSha256)
  assert.equal(groupsHash(rawGroups), rawGroupsSha256); assert.equal(groupsHash(groups), groupsSha256)
  for (const [index, frame] of frames.entries()) assert.equal(hash(frame.data), sources[index].analysisSha256)
  scenes.push({ scene: name, width, height, frameCount: frames.length, pairCount: sequence.pairs.length, sources, sourceFingerprint,
    rawSha256, refinedSha256, rawGroupsSha256, groupsSha256, ...current, controls,
    unrefined: { ...unrefined, perFrame: undefined },
    checks: { ...current.checks, sourcePixelsUnchanged: true, approvedRawAndRefinedGroupsUnchanged: true, approvedCompletionUnchanged: true } })
  console.log(`${name}: ${current.tracks.length} scene identities; ${current.perFrame.length} pairs; ${current.milliseconds.toFixed(1)}ms tracking; input/support unchanged`)
}
for (const entry of codeHashes) assert.equal(hash(await readFile(join(root, entry.file))), entry.sha256)
await writeFile(join(directory, 'vector-identity-scenes.json'), JSON.stringify({
  schema: 'cadence-vector-identity-scenes', schemaVersion: 1, completedAt: new Date().toISOString(),
  elapsedMilliseconds: performance.now() - started, codeHashes, referenceSha256: hash(referenceBytes),
  supportBaselineSha256: hash(supportBytes), sourceFps: reference.fps,
  meaning: 'Temporal scene-local display identities are metadata only. Every measured vector, raw group, completed label and provenance value matches the approved support audit. Foreground absent from a held-frame motion partition remains dormant, not painted into the dominant group. Per-frame observations include original measured-cell footprints for independent inspection. Market88..110 explicitly exercises on3s timing, five missing pairs, a49-to8cell subset, changing pan velocity and opposite frame-local actor IDs. Six-scene invariants do not prove semantic identity in arbitrary crossings, prolonged occlusion or newly entering objects.',
  scenes,
}, null, 2) + '\n')
