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

async function fixture(run: (source: string, output: string, hashes: string[]) => Promise<void>): Promise<void> {
  const directory = await mkdtemp(join(tmpdir(), 'cadence-regional-parallel-'))
  try {
    const source = join(directory, 'parallel-shot'), output = join(directory, 'diagnostics')
    await mkdir(source)
    await mkdir(output)
    const hashes: string[] = []
    for (let frame = 0; frame < 8; frame++) {
      const data = new Uint16Array(128 * 96 * 3)
      for (let y = 0; y < 96; y++) for (let x = 0; x < 128; x++) {
        const worldX = x + frame
        const hash = (Math.imul(Math.floor(worldX / 4) + 1, 73856093) ^ Math.imul(Math.floor(y / 4) + 1, 19349663)) >>> 0
        for (let c = 0; c < 3; c++) data[(y * 128 + x) * 3 + c] = (30 + hash % 190) * 257 + (worldX + y + c) % 71
      }
      using image = matFromArray(96, 128, CV_16UC3, data)
      const encoded = encodeImage('.png', image)
      hashes.push(createHash('sha256').update(encoded).digest('hex'))
      await writeFile(join(source, `f${String(frame).padStart(5, '0')}.png`), encoded)
    }
    await run(source, output, hashes)
  } finally {
    await rm(directory, { recursive: true, force: true })
  }
}

async function videoPixels(path: string): Promise<Buffer> {
  const { stdout } = await promisify(execFile)('ffmpeg', [
    '-v', 'error', '-i', path, '-f', 'rawvideo', '-pix_fmt', 'bgr24', 'pipe:1',
  ], { encoding: 'buffer', maxBuffer: 16 * 1024 * 1024 })
  return stdout
}

function semanticReport(report: Awaited<ReturnType<typeof runRegionalScene>>) {
  const { runId: _runId, execution: _execution, ...semantic } = report
  return semantic
}

test('parallel scene analysis and video pixels match the serial result exactly', { timeout: 120_000 }, async () => {
  await fixture(async (source, output, hashes) => {
    await writeFile(join(output, 'unrelated.txt'), 'untouched')
    const options = { source, output, analysisWidth: 96, fps: { numerator: 24000, denominator: 1001 } }
    const serial = await runRegionalScene({ ...options, workers: 0 })
    const serialPixels = await videoPixels(join(output, serial.files.video!))
    const singleWorker = await runRegionalScene({ ...options, workers: 1 })
    const singleWorkerPixels = await videoPixels(join(output, singleWorker.files.video!))
    const parallel = await runRegionalScene({ ...options, workers: 2 })
    const parallelPixels = await videoPixels(join(output, parallel.files.video!))
    assert.equal(serial.execution.workers, 0)
    assert.equal(singleWorker.execution.workers, 1)
    assert.equal(parallel.execution.workers, 2)
    assert(serial.motion.pairs.some(pair => pair.support.accepted > 0), 'fixture must exercise real supported flow')
    assert(serial.tracks.groups.length > 0, 'fixture must exercise grouped timing, not only unknown cells')
    assert(serial.timing.frames.some(frame => frame.observations.some(o => o.event.status === 'held')),
      'fixture must exercise appearance timing, not only unobserved groups')
    assert.deepEqual(semanticReport(parallel), semanticReport(serial))
    assert.deepEqual(semanticReport(singleWorker), semanticReport(serial))
    assert.equal(serialPixels.length, serial.review.width * serial.review.height * 3 * serial.source.frameCount)
    assert.deepEqual(parallelPixels, serialPixels)
    assert.deepEqual(singleWorkerPixels, serialPixels)
    assert.deepEqual(parallel.source.frames.map(frame => frame.sha256), hashes)
    assert.deepEqual(JSON.parse(await readFile(join(output, parallel.files.report), 'utf8')), parallel)
    assert.equal(await readFile(join(output, 'unrelated.txt'), 'utf8'), 'untouched')
    for (const [index, hash] of hashes.entries()) {
      assert.equal(createHash('sha256').update(await readFile(join(source, `f${String(index).padStart(5, '0')}.png`))).digest('hex'), hash)
    }
    assert((await readdir(output, { withFileTypes: true })).every(entry => entry.isFile()))
  })
})

test('parallel rendering still rejects sources changed after analysis without replacing completed results', { timeout: 120_000 }, async () => {
  await fixture(async (source, output) => {
    await writeFile(join(output, 'regional-parallel-shot.mp4'), 'previous video')
    await writeFile(join(output, 'regional-parallel-shot.json'), '{"runId":"previous"}')
    let changed = false
    await assert.rejects(runRegionalScene({
      source, output, analysisWidth: 96, workers: 2,
      progress: message => {
        if (!changed && message === 'Review 1/8') {
          changed = true
          writeFileSync(join(source, 'f00001.png'), 'changed source')
        }
      },
    }), /Source frame changed/)
    assert(changed)
    assert.equal(await readFile(join(output, 'regional-parallel-shot.mp4'), 'utf8'), 'previous video')
    assert.equal(await readFile(join(output, 'regional-parallel-shot.json'), 'utf8'), '{"runId":"previous"}')
    assert.equal(JSON.parse(await readFile(join(output, 'regional-parallel-shot-run.json'), 'utf8')).status, 'incomplete')
    assert.deepEqual((await readdir(output)).sort(), [
      'regional-parallel-shot-run.json', 'regional-parallel-shot.json', 'regional-parallel-shot.mp4',
    ])
  })
})

test('a late source edit is rejected before a prefetched video can be published', { timeout: 120_000 }, async () => {
  await fixture(async (source, output) => {
    await writeFile(join(output, 'regional-parallel-shot.mp4'), 'previous video')
    await writeFile(join(output, 'regional-parallel-shot.json'), '{"runId":"previous"}')
    let changed = false
    await assert.rejects(runRegionalScene({
      source, output, analysisWidth: 96, workers: 2,
      progress: message => {
        if (!changed && message === 'Review 8/8') {
          changed = true
          writeFileSync(join(source, 'f00000.png'), 'changed an already-rendered source')
        }
      },
    }), /Source frame changed/)
    assert(changed)
    assert.equal(await readFile(join(output, 'regional-parallel-shot.mp4'), 'utf8'), 'previous video')
    assert.equal(await readFile(join(output, 'regional-parallel-shot.json'), 'utf8'), '{"runId":"previous"}')
    assert.equal(JSON.parse(await readFile(join(output, 'regional-parallel-shot-run.json'), 'utf8')).status, 'incomplete')
    assert((await readdir(output)).every(file => !file.includes('.partial.')))
  })
})

test('analysis without video also verifies sources again before publishing its report', { timeout: 120_000 }, async () => {
  await fixture(async (source, output) => {
    await writeFile(join(output, 'regional-parallel-shot.json'), '{"runId":"previous"}')
    let changed = false
    await assert.rejects(runRegionalScene({
      source, output, analysisWidth: 96, workers: 2, video: false,
      progress: message => {
        if (!changed && message === 'Drawing evidence 7/7') {
          changed = true
          writeFileSync(join(source, 'f00000.png'), 'changed after analysis')
        }
      },
    }), /Source frame changed/)
    assert(changed)
    assert.equal(await readFile(join(output, 'regional-parallel-shot.json'), 'utf8'), '{"runId":"previous"}')
    assert.equal(JSON.parse(await readFile(join(output, 'regional-parallel-shot-run.json'), 'utf8')).status, 'incomplete')
    assert.deepEqual((await readdir(output)).sort(), ['regional-parallel-shot-run.json', 'regional-parallel-shot.json'])
  })
})

test('parallel analysis failures propagate without replacing existing review artifacts', { timeout: 120_000 }, async () => {
  await fixture(async (source, output) => {
    await writeFile(join(output, 'regional-parallel-shot.mp4'), 'previous video')
    await writeFile(join(output, 'regional-parallel-shot.json'), '{"runId":"previous"}')
    await assert.rejects(runRegionalScene({
      source, output, analysisWidth: 96, workers: 2, video: false, motion: { window: 6 },
    }), /Flow window must be odd/)
    assert.equal(await readFile(join(output, 'regional-parallel-shot.mp4'), 'utf8'), 'previous video')
    assert.equal(await readFile(join(output, 'regional-parallel-shot.json'), 'utf8'), '{"runId":"previous"}')
    assert.deepEqual((await readdir(output)).sort(), ['regional-parallel-shot.json', 'regional-parallel-shot.mp4'])
  })
})
