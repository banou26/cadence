import assert from 'node:assert/strict'
import { execFile } from 'node:child_process'
import { createHash } from 'node:crypto'
import { writeFileSync } from 'node:fs'
import { mkdir, mkdtemp, readFile, readdir, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { before, test } from 'node:test'
import { promisify } from 'node:util'
import { CV_16UC3, encodeImage, initOpenCV, matFromArray } from '@banou/opencv-wasm'
import { runRegionalScene } from '../src/regional-run.ts'

before(async () => { await initOpenCV() })

async function temporary(run: (directory: string) => Promise<void>): Promise<void> {
  const directory = await mkdtemp(join(tmpdir(), 'cadence-regional-run-'))
  try { await run(directory) } finally { await rm(directory, { recursive: true, force: true }) }
}

async function scene(directory: string, count = 6) {
  const source = join(directory, 'tiny-shot'), output = join(directory, 'diagnostics')
  await mkdir(source)
  await mkdir(output)
  const identities = []
  for (let frame = 0; frame < count; frame++) {
    const pixels = new Uint16Array(80 * 64 * 3)
    for (let y = 0; y < 64; y++) for (let x = 0; x < 80; x++) {
      const worldX = x + frame
      const hash = (Math.imul(Math.floor(worldX / 4) + 1, 73856093) ^ Math.imul(Math.floor(y / 4) + 1, 19349663)) >>> 0
      for (let c = 0; c < 3; c++) pixels[(y * 80 + x) * 3 + c] = (30 + hash % 190) * 257 + (worldX + y + c) % 71
    }
    using image = matFromArray(64, 80, CV_16UC3, pixels)
    const encoded = encodeImage('.png', image), file = `f${String(frame).padStart(5, '0')}.png`
    await writeFile(join(source, file), encoded)
    identities.push({ file, sha256: createHash('sha256').update(encoded).digest('hex') })
  }
  return { source, output, identities }
}

test('regional disk adapter preserves sources and unrelated outputs while reporting every analysis stage', async () => {
  await temporary(async directory => {
    const { source, output, identities } = await scene(directory)
    await writeFile(join(output, 'unrelated.txt'), 'leave this alone')
    await writeFile(join(output, 'regional-tiny-shot.mp4'), 'old video')
    const report = await runRegionalScene({ source, output, analysisWidth: 80, fps: { numerator: 24, denominator: 1 }, video: false })
    assert.equal(report.schema, 'cadence-regional-motion')
    assert.equal(report.source.frameCount, 6)
    assert.deepEqual(report.source.frames, identities)
    assert.deepEqual(report.source.fps, { numerator: 24, denominator: 1 })
    assert.equal(report.source.clockOrigin, 'explicit')
    assert.deepEqual(report.analysis.sourcePixelsPerAnalysisPixel, { x: 1, y: 1 })
    assert.equal(report.motion.pairs.length, 5)
    assert.equal(report.tracks.frames.length, 5)
    assert.equal(report.motionHistory.frames.length, 5)
    assert.equal(report.completion.frames.length, 5)
    assert.deepEqual(report.completion.options, { maxHoleDistance: 6, maxBorderDistance: 6, competitorClearance: 2, fillIsolated: true, bridgeTemporal: true })
    assert.deepEqual(report.motionHistory.options, { tolerance: .75, minimumOverlap: 4, proximityWeight: 0 })
    assert.deepEqual(report.motionHistory.families.flatMap(family => family.regionIds).sort((a, b) => a - b),
      report.tracks.groups.map(group => group.id).sort((a, b) => a - b))
    for (const frame of report.motionHistory.frames) {
      assert.deepEqual(report.completion.frames[frame.frame].observations.map(o => ({ id: o.id, cells: o.measuredCells })),
        frame.observations.map(o => ({ id: o.id, cells: o.cells })))
      assert.deepEqual(frame.observations.flatMap(observation => observation.cells).sort((a, b) => a - b),
        report.tracks.frames[frame.frame].observations.flatMap(observation => observation.cells).sort((a, b) => a - b))
    }
    assert.equal(report.timing.frames.length, 5)
    assert.equal(report.grouping.trackCount, report.tracks.tracks.length)
    assert.equal(report.grouping.unassignedTrackCount, report.tracks.tracks.filter(track => track.group === null).length)
    assert.equal(report.grouping.sampleCount, report.tracks.tracks.reduce((sum, track) => sum + track.samples.length, 0))
    assert.equal(report.grouping.unassignedSampleCount, report.tracks.tracks.filter(track => track.group === null).reduce((sum, track) => sum + track.samples.length, 0))
    assert.equal(report.grouping.assignedSampleCount + report.grouping.unassignedSampleCount, report.grouping.sampleCount)
    assert.equal(report.grouping.frames.reduce((sum, frame) => sum + frame.coherentCells, 0), report.grouping.sampleCount)
    assert.equal(report.grouping.frames.reduce((sum, frame) => sum + frame.assignedCells, 0), report.grouping.assignedSampleCount)
    for (const frame of report.grouping.frames) {
      assert.equal(frame.visibleGroups, frame.events.held + frame.events.changed + frame.events.unknown)
      assert.equal(frame.visibleGroups + frame.unobservedGroups, report.timing.frames[frame.frame].observations.length)
      assert(frame.assignedCellFootprintFraction >= 0 && frame.assignedCellFootprintFraction <= frame.coherentCellFootprintFraction)
    }
    assert.deepEqual(report.motion.pairs.map(pair => pair.frame), [0, 1, 2, 3, 4])
    for (const pair of report.motion.pairs) {
      assert.equal(pair.support.total, 80 * 64)
      assert.deepEqual(pair.grids.map(grid => grid.cellSize), [96, 48, 24, 12, 8])
      assert(!('flow' in pair))
      assert(!('vectors' in pair))
      assert(!('valid' in pair))
    }
    assert.equal(report.files.video, null)
    assert.equal(await readFile(join(output, 'regional-tiny-shot.mp4'), 'utf8'), 'old video')
    assert.equal(await readFile(join(output, 'unrelated.txt'), 'utf8'), 'leave this alone')
    assert.deepEqual(JSON.parse(await readFile(join(output, report.files.report), 'utf8')), report)
    assert.deepEqual(JSON.parse(await readFile(join(output, report.files.status), 'utf8')), {
      runId: report.runId, status: 'complete', report: report.files.report, video: null,
    })
    for (const identity of identities) {
      assert.equal(createHash('sha256').update(await readFile(join(source, identity.file))).digest('hex'), identity.sha256)
    }
    assert((await readdir(output, { withFileTypes: true })).every(entry => entry.isFile()))
  })
})

test('regional video keeps the full source clock including the terminal frame', async () => {
  await temporary(async directory => {
    const { source, output } = await scene(directory, 3)
    const report = await runRegionalScene({ source, output, analysisWidth: 80, fps: { numerator: 24000, denominator: 1001 } })
    assert.equal(report.review.frameCount, 3)
    assert.equal(report.timing.frames.length, 2)
    assert.equal(report.files.video, 'regional-tiny-shot.mp4')
    assert.match(report.review.originalDisplay, /8-bit.*lossily/)
    assert.match(report.review.grouping, /motion-history families/)
    assert.equal(report.grouping.assignedSampleCount, 0, 'a short shot cannot silently promote short tracklets into groups')
    assert.equal(report.grouping.unassignedSampleCount, report.grouping.sampleCount)
    const { stdout } = await promisify(execFile)('ffprobe', [
      '-v', 'error', '-count_frames', '-select_streams', 'v:0', '-show_entries',
      'stream=width,height,nb_read_frames,r_frame_rate', '-of', 'json', join(output, report.files.video!),
    ])
    assert.deepEqual(JSON.parse(stdout).streams[0], { width: 160, height: 160, r_frame_rate: '24000/1001', nb_read_frames: '3' })
  })
})

test('a source changed during rendering refuses and marks the run incomplete', async () => {
  await temporary(async directory => {
    const { source, output } = await scene(directory, 3)
    await writeFile(join(output, 'regional-tiny-shot.mp4'), 'previous video')
    await writeFile(join(output, 'regional-tiny-shot.json'), '{"runId":"previous"}')
    let changed = false
    await assert.rejects(runRegionalScene({
      source, output, analysisWidth: 80,
      progress: message => {
        if (!changed && message === 'Review 1/3') {
          changed = true
          writeFileSync(join(source, 'f00001.png'), 'changed source')
        }
      },
    }), /Source frame changed/)
    assert(changed)
    assert.equal(await readFile(join(output, 'regional-tiny-shot.mp4'), 'utf8'), 'previous video')
    assert.equal(await readFile(join(output, 'regional-tiny-shot.json'), 'utf8'), '{"runId":"previous"}')
    assert.equal(JSON.parse(await readFile(join(output, 'regional-tiny-shot-run.json'), 'utf8')).status, 'incomplete')
    assert.deepEqual((await readdir(output)).sort(), ['regional-tiny-shot-run.json', 'regional-tiny-shot.json', 'regional-tiny-shot.mp4'])
  })
})

test('invalid regional run options refuse without creating output directories or files', async () => {
  await temporary(async directory => {
    const output = join(directory, 'diagnostics')
    await mkdir(output)
    const source = join(directory, 'absent')
    await assert.rejects(runRegionalScene({ source, output: directory, video: false }), /existing aligned\/ or diagnostics\//)
    await assert.rejects(runRegionalScene({ source, output, analysisWidth: 63, video: false }), /Analysis width/)
    await assert.rejects(runRegionalScene({ source, output, fps: { numerator: 0, denominator: 1 }, video: false }), /positive rational/)
    await assert.rejects(runRegionalScene({ source, output, motion: { cellSizes: [] }, video: false }), /pooling scale/)
    assert.deepEqual(await readdir(output), [])
  })
})
