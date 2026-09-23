// Optional real-footage regression: node --import tsx tests/regional-scenes.ts [--no-video]
import assert from 'node:assert/strict'
import { execFile } from 'node:child_process'
import { createHash } from 'node:crypto'
import { readFile, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { promisify } from 'node:util'
import { runRegionalScene } from '../src/regional-run.ts'

const args = process.argv.slice(2)
if (args.length > 1 || (args.length === 1 && args[0] !== '--no-video')) {
  throw new Error('Expected: node --import tsx tests/regional-scenes.ts [--no-video]')
}
const root = fileURLToPath(new URL('../', import.meta.url))
const output = join(root, 'test/out/layers-market-pan/diagnostics')
const names = ['street-busy', 'market-pan', 'cart-parallax', 'long-pan', 's1-day-pan', 's1-day-busy']
const reference = JSON.parse(await readFile(join(root, 'test/reference/scenes.json'), 'utf8')) as {
  fps: string; scenes: { name: string; frames: { file: string; sha256: string }[] }[]
}
const clock = /^(\d+)\/(\d+)$/.exec(reference.fps)
assert(clock, 'Source reference must provide a rational frame clock')
const fps = { numerator: Number(clock[1]), denominator: Number(clock[2]) }
const scenes = []
for (const name of names) {
  const expected = reference.scenes.find(scene => scene.name === name)
  assert(expected, `Missing source reference: ${name}`)
  const started = performance.now()
  const report = await runRegionalScene({
    source: join(root, 'work/shots', name), output, analysisWidth: 640, workers: 4,
    video: !args.includes('--no-video') && ['street-busy', 'market-pan'].includes(name),
    progress: message => {
      if (message.startsWith('Motion-history') || /^(Decode|Motion pairs|Drawing evidence|Review) (1|\d*0)\//.test(message)) {
        console.log(`${name}: ${message}`)
      }
    },
  })
  const { tracks, motionHistory: history } = report
  assert.deepEqual(report.source.frames, expected.frames.map(({ file, sha256 }) => ({ file, sha256 })), `${name}: source hashes`)
  assert.deepEqual(report.source.fps, fps, `${name}: source clock`)
  assert.equal(report.source.clockOrigin, 'matching-source-reference-manifest', `${name}: clock provenance`)
  assert.deepEqual(history.families.flatMap(family => family.regionIds).sort((a, b) => a - b),
    tracks.groups.map(group => group.id).sort((a, b) => a - b), `${name}: region membership partition`)
  assert.deepEqual(history.frames.map(frame => frame.frame), tracks.frames.map(frame => frame.frame))
  const comparisons = new Map(history.comparisons.map(comparison => [`${comparison.a}:${comparison.b}`, comparison]))
  for (const family of history.families) for (let a = 0; a < family.regionIds.length; a++) {
    for (let b = a + 1; b < family.regionIds.length; b++) {
      assert.equal(comparisons.get(`${family.regionIds[a]}:${family.regionIds[b]}`)?.status, 'compatible',
        `${name}: family ${family.id} contains an unverified pair`)
    }
  }
  for (const [index, frame] of history.frames.entries()) {
    assert.deepEqual(frame.observations.flatMap(observation => observation.cells).sort((a, b) => a - b),
      tracks.frames[index].observations.flatMap(observation => observation.cells).sort((a, b) => a - b),
      `${name}: frame ${frame.frame} support conservation`)
  }
  if (report.files.video) {
    const { stdout } = await promisify(execFile)('ffprobe', [
      '-v', 'error', '-count_frames', '-select_streams', 'v:0', '-show_entries',
      'stream=width,height,nb_read_frames,r_frame_rate', '-of', 'json', join(output, report.files.video),
    ])
    assert.deepEqual(JSON.parse(stdout).streams[0], { width: report.review.width, height: report.review.height,
      r_frame_rate: reference.fps, nb_read_frames: String(report.source.frameCount) }, `${name}: review video clock and geometry`)
  }
  const rejectionCounts = { compatible: 0, different: 0, 'insufficient-overlap': 0 }
  for (const comparison of history.comparisons) rejectionCounts[comparison.status]++
  const footprints = report.grouping.frames.map(frame => frame.assignedCellFootprintFraction)
  const summary = {
    scene: name, runId: report.runId, files: report.files, elapsedMilliseconds: performance.now() - started,
    execution: report.execution, source: { frameCount: report.source.frameCount, fps: report.source.fps,
      clockOrigin: report.source.clockOrigin, frames: report.source.frames,
      fingerprint: createHash('sha256').update(JSON.stringify(report.source.frames)).digest('hex') },
    regions: tracks.groups.length, families: history.families.length,
    mergedFamilies: history.families.filter(family => family.regionIds.length > 1).length,
    singletonFamilies: history.families.filter(family => family.regionIds.length === 1).length,
    maximumFamilySpread: history.frames.reduce((maximum, frame) =>
      frame.observations.reduce((value, observation) => Math.max(value, observation.spread), maximum), 0),
    comparisons: rejectionCounts,
    support: { cellSamples: report.grouping.assignedSampleCount,
      meanCellFootprintFraction: footprints.reduce((sum, value) => sum + value, 0) / footprints.length,
      minimumCellFootprintFraction: Math.min(...footprints), maximumCellFootprintFraction: Math.max(...footprints) },
    checks: { sourceHashesMatch: true, sourceClockMatches: true, regionPartition: true,
      exactSupportConserved: true, completeLinkCompatibility: true, videoClockMatches: report.files.video ? true : null },
  }
  scenes.push(summary)
  console.log(`${name}: ${summary.regions} regions -> ${summary.families} families; all diagnostic invariants pass`)
}
const summary = { schema: 'cadence-regional-scene-diagnostics', schemaVersion: 1, status: 'complete',
  completedAt: new Date().toISOString(), analysisWidth: 640, workers: 4,
  meaning: 'Regression invariants, not ground-truth layer ownership or segmentation accuracy. Footprint is coarse cell area; unsupported pixels stay unsupported.',
  scenes }
const path = join(output, 'regional-scenes.json')
await writeFile(path, JSON.stringify(summary, null, 2) + '\n')
console.log(`Six-scene diagnostic summary: ${path}`)
