import assert from 'node:assert/strict'
import { before, test } from 'node:test'
import { initOpenCV } from '@banou/opencv-wasm'
import { estimateMaskedPairMotion, estimateMotion, estimatePairMotion, MotionEstimationError } from '../src/motion.ts'
import type { AnalysisFrame } from '../src/types.ts'

before(async () => { await initOpenCV() })

function texture(seed = 7): AnalysisFrame {
  const width = 240
  const height = 180
  const data = new Uint8Array(width * height * 3)
  let state = seed
  const random = () => { state = (Math.imul(state, 1664525) + 1013904223) >>> 0; return state >>> 24 }
  for (let y = 0; y < height; y += 6) for (let x = 0; x < width; x += 6) {
    const value = random()
    for (let dy = 0; dy < 6; dy++) for (let dx = 0; dx < 6; dx++) {
      const offset = ((y + dy) * width + x + dx) * 3
      data.fill(value, offset, offset + 3)
    }
  }
  return { width, height, data }
}

function translate(frame: AnalysisFrame, x: number, y: number): AnalysisFrame {
  const data = new Uint8Array(frame.data.length)
  for (let yy = 0; yy < frame.height; yy++) for (let xx = 0; xx < frame.width; xx++) {
    const sx = xx - x
    const sy = yy - y
    if (sx < 0 || sx >= frame.width || sy < 0 || sy >= frame.height) continue
    const source = (sy * frame.width + sx) * 3
    data.set(frame.data.subarray(source, source + 3), (yy * frame.width + xx) * 3)
  }
  return { ...frame, data }
}

function close(actual: number, expected: number, tolerance = 0.08): void {
  assert.ok(Math.abs(actual - expected) < tolerance, `${actual} != ${expected}`)
}

test('WASM tracking maps rightward artwork motion back to first-frame coordinates', () => {
  const original = texture()
  const saved = original.data.slice()
  const result = estimateMotion([original, translate(original, 3, -2), translate(original, 6, -4)])
  close(result[1].x, -3)
  close(result[1].y, 2)
  close(result[2].x, -6)
  close(result[2].y, 4)
  assert.ok(result.every(frame => frame.accepted))
  assert.deepEqual(original.data, saved)
})

test('static artwork under changed low-amplitude grain remains stationary', () => {
  const original = texture()
  const noisy = { ...original, data: original.data.map((v, i) => Math.max(0, Math.min(255, v + (i * 11 % 7) - 3))) }
  const motion = estimatePairMotion(original, noisy)
  assert.equal(motion.accepted, true)
  close(motion.x, 0)
  close(motion.y, 0)
})

test('localized independently moving artwork does not replace the background motion', () => {
  const background = texture()
  const first = { ...background, data: background.data.slice() }
  const next = translate(background, -4, 1)
  const object = texture(85)
  for (let y = 55; y < 115; y++) for (let x = 80; x < 140; x++) {
    const offset = (y * background.width + x) * 3
    first.data.set(object.data.subarray(offset, offset + 3), offset)
    next.data.set(object.data.subarray(offset, offset + 3), offset + 7 * 3)
  }
  const motion = estimatePairMotion(first, next)
  assert.equal(motion.accepted, true)
  close(motion.x, 4)
  close(motion.y, -1)
})

test('blank frames are refused, not reported as verified zero motion', () => {
  const blank = { width: 128, height: 96, data: new Uint8Array(128 * 96 * 3) }
  assert.equal(estimatePairMotion(blank, blank).accepted, false)
  assert.throws(() => estimateMotion([blank, blank]), (error: unknown) => {
    assert.ok(error instanceof MotionEstimationError)
    assert.equal(error.frameIndex, 1)
    assert.ok(Number.isNaN(error.estimate.x))
    return true
  })
})

test('unrelated scene textures are refused', () => {
  assert.equal(estimatePairMotion(texture(7), texture(98)).accepted, false)
})

test('unsupported zoom and rotation are not mislabeled as translations', () => {
  const original = texture()
  for (const [scale, angle] of [[1.025, 0], [1, 0.025]]) {
    const data = new Uint8Array(original.data.length)
    const cx = original.width / 2
    const cy = original.height / 2
    for (let y = 0; y < original.height; y++) for (let x = 0; x < original.width; x++) {
      const sx = Math.round((Math.cos(angle) * (x - cx) + Math.sin(angle) * (y - cy)) / scale + cx)
      const sy = Math.round((-Math.sin(angle) * (x - cx) + Math.cos(angle) * (y - cy)) / scale + cy)
      if (sx < 0 || sy < 0 || sx >= original.width || sy >= original.height) continue
      const offset = (sy * original.width + sx) * 3
      data.set(original.data.subarray(offset, offset + 3), (y * original.width + x) * 3)
    }
    assert.equal(estimatePairMotion(original, { ...original, data }).accepted, false)
  }
})

test('masked tracking follows local artwork independently of the dominant background', () => {
  const first = texture()
  const second = translate(first, -4, 0)
  const object = texture(91)
  const mask = new Uint8Array(first.width * first.height)
  for (let y = 35; y < 145; y++) for (let x = 60; x < 180; x++) {
    const offset = (y * first.width + x) * 3
    first.data.set(object.data.subarray(offset, offset + 3), offset)
    second.data.set(object.data.subarray(offset, offset + 3), offset + 3 * 3)
    mask[y * first.width + x] = 255
  }
  const result = estimateMaskedPairMotion(first, second, mask)
  assert.equal(result.accepted, true)
  close(result.x, -3)
  close(result.y, 0)
})

test('empty and thin layer masks cannot borrow unmasked background evidence', () => {
  const original = texture()
  const next = translate(original, -4, 0)
  const mask = new Uint8Array(original.width * original.height)
  assert.equal(estimateMaskedPairMotion(original, next, mask).accepted, false)
  for (let y = 20; y < 140; y++) for (let x = 70; x < 80; x++) mask[y * original.width + x] = 255
  assert.equal(estimateMaskedPairMotion(original, next, mask).accepted, false)
  assert.throws(() => estimateMaskedPairMotion(original, next, new Uint8Array(1)), RangeError)
})

test('progress reports accepted cumulative placements and refuses malformed frames', () => {
  const original = texture()
  const progress: number[] = []
  estimateMotion([original, translate(original, 2, 0)], index => progress.push(index))
  assert.deepEqual(progress, [0, 1])
  assert.throws(() => estimateMotion([]), RangeError)
  assert.throws(() => estimatePairMotion(original, { ...original, data: new Uint8Array(3) }), RangeError)
})
