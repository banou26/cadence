import assert from 'node:assert/strict'
import test from 'node:test'
import { analyzeScene } from '../src/consensus.ts'
import type { AnalysisFrame, FrameMotion } from '../src/types.ts'

const motion = (x = 0, y = 0): FrameMotion => ({ x, y, inliers: 100, tracked: 100, error: 0, accepted: true })
function scene(count = 12, width = 80, height = 48): AnalysisFrame[] {
  return Array.from({ length: count }, () => ({ width, height, data: new Uint8Array(width * height * 3).fill(190) }))
}
function box(frame: AnalysisFrame, x: number, y: number, w: number, h: number, color: number): void {
  for (let yy = y; yy < y + h; yy++) for (let xx = x; xx < x + w; xx++) {
    frame.data.fill(color, (yy * frame.width + xx) * 3, (yy * frame.width + xx) * 3 + 3)
  }
}

test('stable noisy footage produces source donors, not averaged artwork', async () => {
  const frames = scene()
  for (let t = 0; t < frames.length; t++) for (let p = 0; p < frames[t].data.length; p++) frames[t].data[p] += (p * 7 + t * 3) % 5 - 2
  const result = await analyzeScene(frames, frames.map(() => motion()))
  assert.equal(result.regions.length, 0)
  assert.equal(result.support.reduce((a, b) => a + b, 0), 80 * 48)
  assert.equal(new Set(result.donor).size, 1, 'Compatible grain samples should use a coherent source time')
  for (let p = 0; p < result.donor.length; p++) {
    assert.deepEqual(result.background.subarray(p * 3, p * 3 + 3), frames[result.donor[p]].data.subarray(p * 3, p * 3 + 3))
  }
})

test('translation aligns a static plate without inventing animation groups', async () => {
  const frames = scene(8), moves = frames.map((_, t) => motion(-t, 0))
  for (let t = 0; t < frames.length; t++) for (let y = 0; y < 48; y++) for (let x = 0; x < 80; x++) {
    const value = ((x - t + 100) * 3 + y * 7) % 230
    frames[t].data.fill(value, (y * 80 + x) * 3, (y * 80 + x) * 3 + 3)
  }
  const result = await analyzeScene(frames, moves)
  assert.deepEqual(result.origin, [-7, 0]); assert.equal(result.width, 87)
  assert.equal(result.regions.length, 0)
  assert.equal(result.sampleCount[0], 1); assert.equal(result.support[0], 0)
  assert.equal(result.sampleCount[10], 8); assert.equal(result.support[10], 1)
})

test('never-revealed interior of a changing object is not a background donor', async () => {
  const frames = scene()
  for (let t = 0; t < frames.length; t++) {
    box(frames[t], 24, 12, 24, 24, t < 6 ? 35 : 75)
    box(frames[t], 30, 18, 12, 12, 110)
  }
  const result = await analyzeScene(frames, frames.map(() => motion()))
  assert.equal(result.regions.length, 1)
  const center = 24 * result.width + 36
  assert.equal(result.regions[0].mask[center], 255)
  assert.equal(result.support[center], 0); assert.equal(result.donor[center], -1)
  assert.equal(result.support[2 * result.width + 2], 1)
})

test('separate changing objects form independent groups and clear reveals can restore a plate', async () => {
  const frames = scene(12, 120, 64)
  for (let t = 0; t < 6; t++) { box(frames[t], 16, 16, 16, 24, 25); box(frames[t], 88, 16, 16, 24, 75) }
  const result = await analyzeScene(frames, frames.map(() => motion()))
  assert.equal(result.regions.length, 2)
  for (const x of [24, 96]) {
    const p = 24 * result.width + x
    assert.equal(result.support[p], 1); assert.ok(result.donor[p] >= 6)
    assert.equal(result.background[p * 3], 190)
  }
})

test('invalid scene geometry is rejected', async () => {
  await assert.rejects(analyzeScene(scene(2), [motion(), motion()]), /At least three/)
  await assert.rejects(analyzeScene(scene(3), [motion(), motion(NaN), motion()]), /Invalid/)
})

test('a spatially coherent one-frame drawing is not discarded by a temporal vote cutoff', async () => {
  const frames = scene()
  box(frames[5], 24, 12, 24, 24, 25)
  const result = await analyzeScene(frames, frames.map(() => motion()))
  assert.equal(result.regions.length, 1)
  assert.equal(result.residuals[5][24 * 80 + 36], 255)
  assert.equal(result.support[24 * 80 + 36], 1)
})

test('dominant foreground appearance cannot override repeated independently clear background', async () => {
  const frames = scene()
  for (let t = 0; t < 9; t++) box(frames[t], 24, 12, 24, 24, 25)
  const result = await analyzeScene(frames, frames.map(() => motion()))
  const p = 24 * 80 + 36
  assert.equal(result.regions.length, 1)
  assert.equal(result.support[p], 1)
  assert.ok(result.donor[p] >= 9)
  assert.equal(result.background[p * 3], 190)
})

test('nested changing parts cannot be emitted as overlapping group identities', async () => {
  const frames = scene(12, 120, 96)
  for (let t = 0; t < frames.length; t++) {
    box(frames[t], 20, 12, 80, 72, t < 6 ? 30 : 75)
    box(frames[t], 26, 18, 68, 60, 110)
    box(frames[t], 52, 40, 16, 16, t < 6 ? 15 : 55)
  }
  const result = await analyzeScene(frames, frames.map(() => motion()))
  assert.equal(result.regions.length, 1)
  assert.equal(result.regions[0].mask[48 * 120 + 60], 255)
})

test('a small coherent one-frame drawing survives undilated evidence gating', async () => {
  const frames = scene()
  box(frames[5], 24, 12, 4, 4, 25)
  const result = await analyzeScene(frames, frames.map(() => motion()))
  assert.equal(result.regions.length, 1)
  assert.equal(result.residuals[5].reduce((a, b) => a + (b ? 1 : 0), 0), 12)
})

test('dilation cannot promote tiny isolated evidence into an animation layer', async () => {
  const frames = scene()
  box(frames[5], 24, 12, 3, 3, 25)
  const result = await analyzeScene(frames, frames.map(() => motion()))
  assert.equal(result.regions.length, 0)
})

test('subpixel edge mixtures are treated as registration uncertainty, not drawing evidence', async () => {
  const frames = scene()
  for (const frame of frames) {
    box(frame, 24, 8, 1, 32, 40); box(frame, 25, 8, 1, 32, 80); box(frame, 26, 8, 1, 32, 140)
  }
  box(frames[5], 23, 8, 1, 32, 115); box(frames[5], 24, 8, 1, 32, 60)
  box(frames[5], 25, 8, 1, 32, 110); box(frames[5], 26, 8, 1, 32, 165)
  const result = await analyzeScene(frames, frames.map(() => motion()))
  assert.equal(result.regions.length, 0)
})
