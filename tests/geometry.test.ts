import assert from 'node:assert/strict'
import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { before, test } from 'node:test'
import { CV_16UC3, IMREAD_UNCHANGED, decodeImage, encodeImage, initOpenCV, matFromArray } from '@banou/opencv-wasm'
import { analyzeScene } from '../src/consensus.ts'
import { extractScene } from '../src/extract.ts'
import { analysisFrame } from '../src/io.ts'
import type { AnalysisFrame } from '../src/types.ts'

before(async () => { await initOpenCV() })

test('downsampled analysis support covers the entire native pixel cell, including final row and column', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'cadence-geometry-'))
  try {
    const source = join(directory, 'source'), output = join(directory, 'diagnostics')
    await mkdir(source)
    await mkdir(output)
    const width = 192, height = 144
    const pixels = new Uint16Array(width * height * 3)
    for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
      const cellX = Math.floor(x / 8), cellY = Math.floor(y / 8)
      const hash = (Math.imul(cellX + 1, 73856093) ^ Math.imul(cellY + 1, 19349663)) >>> 0
      const value = 40 + hash % 170
      for (let c = 0; c < 3; c++) pixels[(y * width + x) * 3 + c] = value * 257 + c
    }
    using original = matFromArray(height, width, CV_16UC3, pixels)
    const encoded = encodeImage('.png', original)
    for (let frame = 0; frame < 3; frame++) await writeFile(join(source, `f0000${frame}.png`), encoded)
    const result = await extractScene({ source, output, analysisWidth: width / 2, video: false })
    assert.equal(result.analysis.width, width / 2)
    assert.equal(result.layers.length, 0)
    using plate = decodeImage(await readFile(join(output, result.background.file)), IMREAD_UNCHANGED)
    assert.deepEqual([plate.cols, plate.rows], [width, height])
    const rgba = plate.data16U
    for (let p = 0; p < width * height; p++) {
      assert.equal(rgba[p * 4 + 3], 65535, `Unsupported native pixel (${p % width}, ${Math.floor(p / width)})`)
      for (let c = 0; c < 3; c++) assert.equal(rgba[p * 4 + c], pixels[p * 3 + c])
    }
    assert(result.review.every(frame => frame.unknown === 0 && frame.over30 === 0 && frame.meanError === 0))
  } finally {
    await rm(directory, { recursive: true, force: true })
  }
})

test('fractional analysis motion does not leave full-height holes when another native donor is visible', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'cadence-geometry-pan-'))
  try {
    const source = join(directory, 'source'), output = join(directory, 'diagnostics')
    await mkdir(source)
    await mkdir(output)
    const width = 256, height = 192, count = 12
    const analysis: AnalysisFrame[] = []
    for (let frame = 0; frame < count; frame++) {
      const pixels = new Uint16Array(width * height * 3)
      for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
        const worldX = x + frame
        const value = Math.round(128 + 40 * Math.sin(worldX * .13) * Math.sin(y * .17)
          + 30 * Math.sin(worldX * .23 + y * .12))
        for (let c = 0; c < 3; c++) pixels[(y * width + x) * 3 + c] = value * 257 + c
      }
      using image = matFromArray(height, width, CV_16UC3, pixels)
      await writeFile(join(source, `f${String(frame).padStart(5, '0')}.png`), encodeImage('.png', image))
      analysis.push(analysisFrame({ width, height, data: pixels }, width / 2))
    }
    const result = await extractScene({ source, output, analysisWidth: width / 2, video: false })
    assert.deepEqual(result.motion.map(pose => [pose.x, pose.y]), Array.from({ length: count }, (_, i) => [i, 0]))
    using plate = decodeImage(await readFile(join(output, result.background.file)), IMREAD_UNCHANGED)
    assert.deepEqual([plate.cols, plate.rows], [width + count - 1, height])
    const alpha = plate.data16U
    // Exclude the genuinely under-observed atlas extremes. Each checked column
    // is visible in at least four sources, including newly revealed right pixels.
    for (let x = 3; x <= width + count - 5; x++) {
      let observed = 0
      for (let y = 8; y < height - 8; y++) if (alpha[(y * plate.cols + x) * 4 + 3]) observed++
      assert(observed > 0, `Full-height unsupported column at world x=${x}, despite >=4 original observations`)
    }
    const scene = await analyzeScene(analysis, result.motion.map(pose => ({
      ...pose, x: pose.subpixelEstimate[0] / 2, y: pose.subpixelEstimate[1] / 2,
    })))
    let rescued = 0
    for (let y = 8; y < height - 8; y++) for (let x = 3; x <= width + count - 5; x++) {
      const ax = Math.floor(x / 2 - scene.origin[0]), ay = Math.floor(y / 2 - scene.origin[1])
      if (ax < 0 || ay < 0 || ax >= scene.width || ay >= scene.height) continue
      const p = ay * scene.width + ax, preferred = scene.donor[p]
      if (!scene.support[p] || preferred < 0) continue
      const fx = x - result.motion[preferred].x, fy = y - result.motion[preferred].y
      if (fx >= 0 && fy >= 0 && fx < width && fy < height) continue
      const target = (y * plate.cols + x) * 4
      if (!alpha[target + 3]) continue
      rescued++
      const value = Math.round(128 + 40 * Math.sin(x * .13) * Math.sin(y * .17)
        + 30 * Math.sin(x * .23 + y * .12))
      for (let c = 0; c < 3; c++) assert.equal(alpha[target + c], value * 257 + c)
    }
    assert(rescued > 0, 'Fixture must exercise a preferred donor outside native bounds, recovered from an unclamped alternative')
    assert(result.review.every(frame => frame.over30 === 0))
  } finally {
    await rm(directory, { recursive: true, force: true })
  }
})
