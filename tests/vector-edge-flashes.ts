// Inspect reported transient edge groups without changing inference or publishing a preview.
import assert from 'node:assert/strict'
import { execFileSync, spawn } from 'node:child_process'
import { createHash } from 'node:crypto'
import { readFile, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { CV_8UC3, INTER_AREA, Mat, initOpenCV, matFromArray, resize } from '@banou/opencv-wasm'
import { analysisFrame, discoverFrames, readFrameSnapshot } from '../src/io.ts'
import { estimateVectorCandidates, poolVectorCandidates } from '../src/vector-candidates.ts'
import { groupFrameVectors } from '../src/vector-frame-groups.ts'
import { completeFrameVectorSupport } from '../src/vector-support.ts'
import { refineVectorBorders } from '../src/vector-border.ts'
import type { AnalysisFrame } from '../src/types.ts'

assert.equal(process.argv.length, 2)
const root = fileURLToPath(new URL('../', import.meta.url))
const clip = 'test/media/5dcf6038-bf63-488a-9ded-3b50893bcd10-market-pan.mp4'
const hash = (value: string | Uint8Array) => createHash('sha256').update(value).digest('hex')
const reported = [42, 43, 48, 181, 101, 117, 131], sourceFps = 24000 / 1001, outputFps = 60
const mapping = reported.map(outputFrame => ({ outputFrame, sourcePair: Math.floor(outputFrame / outputFps * sourceFps) }))
const alternateSourcePairs = [42, 43, 48, 101]
const targets = [...new Set([...mapping.map(entry => entry.sourcePair), ...alternateSourcePairs])].sort((a, b) => a - b)
const pairs = [...new Set(targets.flatMap(pair => [pair - 1, pair, pair + 1]))].sort((a, b) => a - b)
const indices = [...new Set(pairs.flatMap(pair => [pair, pair + 1]))].sort((a, b) => a - b)
const codeFiles = ['tests/vector-edge-flashes.ts', 'src/vector-candidates.ts', 'src/vector-frame-groups.ts',
  'src/vector-proximity.ts', 'src/vector-modes.ts', 'src/vector-support.ts', 'src/vector-border.ts', 'src/flow.ts', 'src/io.ts']
const codeHashes = []
for (const file of codeFiles) codeHashes.push({ file, sha256: hash(await readFile(join(root, file))) })
const historicalCommit = '488b156', historicalFiles = []
for (const file of ['src/vector-candidates.ts', 'src/vector-frame-groups.ts', 'src/vector-proximity.ts', 'src/vector-modes.ts', 'src/flow.ts']) {
  const sha256 = hash(execFileSync('git', ['show', `${historicalCommit}:${file}`], { cwd: root }))
  assert.equal(hash(await readFile(join(root, file))), sha256, `Raw motion/grouping changed since the approved pre-completion build: ${file}`)
  historicalFiles.push({ file, sha256 })
}
const clipSha256 = hash(await readFile(join(root, clip)))
await initOpenCV()

async function decodeClip(): Promise<Map<number, AnalysisFrame>> {
  const frames = new Map<number, AnalysisFrame>(), bytesPerFrame = 1920 * 1080 * 3
  const frameBytes = Buffer.alloc(bytesPerFrame), wanted = indices.map(index => `eq(n\\,${index})`).join('+')
  const child = spawn('ffmpeg', ['-hide_banner', '-loglevel', 'error', '-nostdin', '-i', join(root, clip),
    '-vf', `select=${wanted}`, '-fps_mode', 'passthrough', '-f', 'rawvideo', '-pix_fmt', 'bgr24', 'pipe:1'],
  { stdio: ['ignore', 'pipe', 'pipe'] })
  let stderr = '', used = 0, frameIndex = 0
  child.stderr.on('data', (chunk: Buffer) => { stderr = (stderr + chunk.toString()).slice(-65536) })
  const closed = new Promise<number | null>((resolve, reject) => { child.on('error', reject); child.on('close', resolve) })
  for await (const chunk of child.stdout) {
    let offset = 0
    while (offset < chunk.length) {
      const count = Math.min(bytesPerFrame - used, chunk.length - offset)
      chunk.copy(frameBytes, used, offset, offset + count); used += count; offset += count
      if (used !== bytesPerFrame) continue
      assert(frameIndex < indices.length, 'Decoder emitted an unexpected frame')
      using source = matFromArray(1080, 1920, CV_8UC3, frameBytes), target = new Mat()
      resize(source, target, { width: 320, height: 180 }, 0, 0, INTER_AREA)
      frames.set(indices[frameIndex++], { width: 320, height: 180, data: target.data.slice() }); used = 0
    }
  }
  assert.equal(await closed, 0, stderr)
  assert.equal(used, 0); assert.equal(frameIndex, indices.length)
  return frames
}
const exact = await decodeClip(), native = new Map<number, AnalysisFrame>(), sources = []
const paths = await discoverFrames(join(root, 'work/shots/market-pan'))
for (const index of indices) {
  const snapshot = await readFrameSnapshot(paths[index])
  native.set(index, analysisFrame(snapshot.frame, 320)); sources.push({ frame: index, sha256: snapshot.sha256 })
}
function inspectPair(source: string, sourcePair: number, a: AnalysisFrame, b: AnalysisFrame) {
    const aHash = hash(a.data), bHash = hash(b.data), flow = estimateVectorCandidates(a, b), grid = poolVectorCandidates(flow, 8)
    const sequence = { width: a.width, height: a.height, frameCount: 2,
      pairs: [{ frame: 0, flow: { width: a.width, height: a.height }, grids: [grid] }] }
    const rawSha256 = hash(JSON.stringify(grid)), grouped = groupFrameVectors(sequence)
    const baseline = groupFrameVectors(sequence, { splitSubtleMotion: false })
    const completed = completeFrameVectorSupport(grouped), raw = grouped.frames[0], support = completed.frames[0]
    const groupedBefore = hash(JSON.stringify(grouped))
    assert.deepEqual(completeFrameVectorSupport(grouped), completed)
    assert.equal(hash(JSON.stringify(grouped)), groupedBefore)
    for (const [cell, label] of raw.labels.entries()) {
      assert.equal(label >= 0, grid.cells[cell].dx !== null)
      assert.equal(support.provenance[cell] === 1, label >= 0)
      if (label >= 0) assert.equal(support.labels[cell], label)
    }
    const summarize = (groupFrame: typeof raw, completedFrame: typeof support, gridUsed = grid) => groupFrame.observations.map(group => {
      const addition = completedFrame.observations.find(observation => observation.id === group.id)!
      const cells = group.cells.map(index => {
        const cell = gridUsed.cells[index], cx = cell.x + cell.width / 2, cy = cell.y + cell.height / 2
        const depth = Math.min(cell.x / 8, cell.y / 8, (a.width - cell.x - cell.width) / 8, (a.height - cell.y - cell.height) / 8)
        return { index, x: cell.x, y: cell.y, width: cell.width, height: cell.height, dx: cell.dx, dy: cell.dy,
          coherent: cell.coherent, depthCells: depth, interiorBoth: cx >= 16 && cy >= 16 && cx < a.width - 16 && cy < a.height - 16
            && cx + group.dx >= 16 && cy + group.dy >= 16 && cx + group.dx < a.width - 16 && cy + group.dy < a.height - 16 }
      })
      const xs = cells.map(cell => cell.x), ys = cells.map(cell => cell.y)
      return { id: group.id, motionId: group.motionId, dx: group.dx, dy: group.dy,
        measured: cells.length, coherent: cells.filter(cell => cell.coherent).length,
        interiorBoth: cells.filter(cell => cell.interiorBoth).length, edgeBandCells: cells.filter(cell => cell.depthCells < 2).length,
        bounds: { x: Math.min(...xs), y: Math.min(...ys), right: Math.max(...cells.map(cell => cell.x + cell.width)), bottom: Math.max(...cells.map(cell => cell.y + cell.height)) },
        holes: addition.holeCells, edge: addition.borderCells, cells }
    })
    const groups = summarize(raw, support)
    const refinement = refineVectorBorders(a, b, grid)
    const verifiedGroups = groupFrameVectors({ ...sequence, pairs: [{ ...sequence.pairs[0], grids: [refinement.grid] }] })
    const verifiedSupport = completeFrameVectorSupport(verifiedGroups).frames[0], verified = verifiedGroups.frames[0]
    for (const [cell, label] of verified.labels.entries()) {
      assert.equal(label >= 0, raw.labels[cell] >= 0)
      assert.equal(verified.confidence[cell], raw.confidence[cell])
      assert.equal(verifiedSupport.provenance[cell] === 1, label >= 0)
      if (label >= 0) assert.equal(verifiedSupport.labels[cell], label)
    }
    assert.equal(hash(JSON.stringify(grid)), rawSha256)
    assert.equal(hash(a.data), aHash); assert.equal(hash(b.data), bHash)
    const record = { source, sourcePair, target: targets.includes(sourcePair), rawSha256, frameHashes: [aHash, bHash],
      pan: flow.pan, baselineModes: baseline.frames[0].observations.length, modes: groups.length, counts: support.counts,
      grid, rawLabels: Array.from(raw.labels), completedLabels: Array.from(support.labels), groups,
      verified: { corrections: refinement.corrections, gridSha256: hash(JSON.stringify(refinement.grid)),
        rawLabels: Array.from(verified.labels), completedLabels: Array.from(verifiedSupport.labels),
        counts: verifiedSupport.counts, groups: summarize(verified, verifiedSupport, refinement.grid) } }
    console.log(JSON.stringify({ source, pair: sourcePair, pan: flow.pan, baselineModes: record.baselineModes,
      modes: groups.map(group => ({ id: group.id, dx: group.dx, dy: group.dy, measured: group.measured,
        edge: group.edge.length, holes: group.holes.length, interior: group.interiorBoth, bounds: group.bounds })),
      verified: { corrected: refinement.corrections.map(correction => correction.cell),
        groups: record.verified.groups.map(group => ({ id: group.id, measured: group.measured, edge: group.edge.length, holes: group.holes.length })) } }))
    return record
}
const results: ReturnType<typeof inspectPair>[] = []
for (const [source, frames] of [['uploaded-mp4', exact], ['native-png', native]] as const) {
  for (const sourcePair of pairs) results.push(inspectPair(source, sourcePair, frames.get(sourcePair)!, frames.get(sourcePair + 1)!))
}
for (const source of ['uploaded-mp4', 'native-png']) for (const sourcePair of [40, 46, 52]) {
  const result = results.find(result => result.source === source && result.sourcePair === sourcePair)
  assert(result && result.groups.length > 0 && result.counts.measured > 0, 'All newly reported fixtures must actually be inspected')
}
const temporal = results.filter(result => result.target).map(result => {
  const before = results.find(other => other.source === result.source && other.sourcePair === result.sourcePair - 1)!
  const after = results.find(other => other.source === result.source && other.sourcePair === result.sourcePair + 1)!
  return { source: result.source, sourcePair: result.sourcePair,
    groups: result.groups.filter(group => group.id !== 0).map(group => ({ id: group.id,
      neighboringSameScreenCells: group.cells.map(cell => ({ cell: cell.index, dx: cell.dx, dy: cell.dy,
        before: { label: before.rawLabels[cell.index], dx: before.grid.cells[cell.index].dx, dy: before.grid.cells[cell.index].dy },
        after: { label: after.rawLabels[cell.index], dx: after.grid.cells[cell.index].dx, dy: after.grid.cells[cell.index].dy } })) })) }
})
for (const entry of codeHashes) assert.equal(hash(await readFile(join(root, entry.file))), entry.sha256)
assert.equal(hash(await readFile(join(root, clip))), clipSha256)
await writeFile(join(root, 'test/out/layers-market-pan/diagnostics/vector-edge-flashes.json'), JSON.stringify({
  schema: 'cadence-vector-edge-flashes', completedAt: new Date().toISOString(), codeHashes,
  source: { clip, sha256: clipSha256, sourceFps, outputFps, frameCount: 117, width: 1920, height: 1080 },
  mapping, alternateSourcePairInterpretation: alternateSourcePairs, nativeSources: sources,
  historicalRawGrouping: { commit: historicalCommit, files: historicalFiles, identicalToCurrent: true },
  meaning: 'Zero-based output-frame mapping is floor(outputFrame / 60 * 24000/1001). Uploaded MP4 is decoded by FFmpeg to BGR8 then resized with OpenCV INTER_AREA like the editor; WebCodecs color conversion may differ. Native PNG controls use the existing 16-bit analysisFrame path. Frame-local IDs are not persistent identities. Neighbor samples are fixed screen cells, not material tracks. Non-background measured groups exist before support completion; additions are reported separately.',
  checks: { sourcePixelsUnchanged: true, rawGridsUnchanged: true, measuredLabelsUnchanged: true,
    completionDeterministic: true, codeHashesFrozen: true, historicalRawGroupingUnchanged: true,
    verificationCoverageAndConfidenceUnchanged: true, allSixNewFixtureInputsPresent: true }, results, temporal,
}, null, 2) + '\n')
