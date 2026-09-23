import assert from 'node:assert/strict'
import { before, test } from 'node:test'
import { CV_64FC1, Mat, initOpenCV } from '@banou/opencv-wasm'
import { segmentLayer } from '../src/segmentation.ts'
import type { FrameMotion, LayerRegion, SceneAnalysis, SourceFrame } from '../src/types.ts'

before(async () => { await initOpenCV() })

function flatFixture(): { frame: SourceFrame; region: LayerRegion; scene: SceneAnalysis; motion: FrameMotion } {
  const width = 80, height = 64
  const data = new Uint16Array(width * height * 3)
  const mask = new Uint8Array(width * height)
  const residual = new Uint8Array(width * height)
  const background = new Uint8Array(width * height * 3)
  const support = new Uint8Array(width * height)
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    const foreground = x >= 25 && x < 55 && y >= 14 && y < 50
    const color = foreground ? [31, 43, 147] : [180, 186, 192]
    const p = y * width + x
    for (let c = 0; c < 3; c++) {
      data[p * 3 + c] = color[c] * 257 + c
      background[p * 3 + c] = [180, 186, 192][c]
    }
    if (x >= 16 && x < 64 && y >= 8 && y < 56) mask[p] = 255
    if (x >= 33 && x < 47 && y >= 22 && y < 42) residual[p] = 255
    if (!foreground || residual[p]) support[p] = 255
  }
  const region: LayerRegion = { id: 1, box: [16, 8, 48, 48], mask, pixels: 48 * 48 }
  const scene: SceneAnalysis = {
    width, height, origin: [0, 0], background,
    support, donor: new Int32Array(width * height),
    sampleCount: new Uint16Array(width * height), residuals: [residual], regions: [region],
    noise: 0, threshold: 12,
  }
  return { frame: { width, height, data }, scene, region,
    motion: { x: 0, y: 0, inliers: 40, tracked: 40, accepted: true, error: 0 } }
}

test('flat-color source segmentation recovers the seeded silhouette without changing RGB', () => {
  const { frame, scene, region, motion } = flatFixture()
  const saved = frame.data.slice()
  const cutout = segmentLayer(frame, 0, frame.width, frame.height, motion, scene, region)
  assert(cutout)
  assert.equal(cutout.method, 'source-grabcut-clear-background-seeds')
  assert.deepEqual(cutout.box, [25, 14, 30, 36])
  assert.equal(cutout.pixels, 30 * 36)
  for (let y = 0; y < 36; y++) for (let x = 0; x < 30; x++) {
    const p = (y * 30 + x) * 4
    const source = ((y + 14) * frame.width + x + 25) * 3
    assert.deepEqual(cutout.rgba.subarray(p, p + 3), saved.subarray(source, source + 3))
    assert.equal(cutout.rgba[p + 3], 65535)
  }
  assert.deepEqual(frame.data, saved)
})

test('fresh GrabCut models do not reuse stale covariance data from the WASM allocator', () => {
  const { frame, scene, region, motion } = flatFixture()
  for (let iteration = 0; iteration < 12; iteration++) {
    // GrabCut initializes an EMPTY model. Allocating its shape without clearing
    // it makes GMM read stale coefficients before GC_INIT_WITH_MASK takes effect.
    const stale = new Mat(1, 65, CV_64FC1)
    stale.data64F.fill(1)
    stale.delete()
    const cutout = segmentLayer(frame, 0, frame.width, frame.height, motion, scene, region)
    assert(cutout)
    assert.deepEqual(cutout.box, [25, 14, 30, 36])
    assert.equal(cutout.pixels, 30 * 36)
  }
})

test('a region fully explained by observed background does not fabricate a foreground', () => {
  const { frame, scene, region, motion } = flatFixture()
  scene.residuals[0].fill(0)
  scene.support.fill(255)
  for (let i = 0; i < frame.data.length; i++) frame.data[i] = scene.background[i] * 257
  assert.equal(segmentLayer(frame, 0, frame.width, frame.height, motion, scene, region), null)
})
