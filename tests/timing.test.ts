import assert from 'node:assert/strict'
import test from 'node:test'
import { initOpenCV } from '@banou/opencv-wasm'
import { measureDrawingEvent, summarizeTiming } from '../src/timing.ts'
import type { AnalysisFrame } from '../src/types.ts'
import type { DrawingEvent, TimingSupport } from '../src/regional-types.ts'

await initOpenCV()
function frame(width = 64, height = 48): AnalysisFrame {
  const data = new Uint8Array(width * height * 3).fill(130)
  for (let y = 10; y < height - 10; y++) for (let x = 12; x < width - 12; x++) {
    const value = 50 + Math.floor(x / 5) % 3 * 25 + Math.floor(y / 7) % 2 * 30
    data.fill(value, (y * width + x) * 3, (y * width + x) * 3 + 3)
  }
  return { width, height, data }
}
function support(a: AnalysisFrame): TimingSupport {
  const mask = new Uint8Array(a.width * a.height)
  for (let y = 8; y < a.height - 8; y++) for (let x = 10; x < a.width - 10; x++) mask[y * a.width + x] = 255
  return { width: a.width, height: a.height, mask }
}
function shift(a: AnalysisFrame, dx: number, dy: number, grain = 0): AnalysisFrame {
  const b = { ...a, data: new Uint8Array(a.data.length).fill(130) }
  for (let y = 0; y < a.height; y++) for (let x = 0; x < a.width; x++) {
    const sx = x - dx, sy = y - dy
    if (sx < 0 || sy < 0 || sx >= a.width || sy >= a.height) continue
    for (let c = 0; c < 3; c++) {
      const q = (y * a.width + x) * 3 + c
      const noise = grain ? ((q * 1664525 + 1013904223) >>> 0) % (2 * grain + 1) - grain : 0
      b.data[q] = Math.max(0, Math.min(255, a.data[(sy * a.width + sx) * 3 + c] + noise))
    }
  }
  return b
}
function redraw(a: AnalysisFrame, value: number): AnalysisFrame {
  const b = { ...a, data: a.data.slice() }
  for (let y = 18; y < 30; y++) for (let x = 24; x < 38; x++) b.data.fill(value, (y * a.width + x) * 3, (y * a.width + x) * 3 + 3)
  return b
}
function fractionalShift(a: AnalysisFrame, dx: number, dy: number): AnalysisFrame {
  const b = { ...a, data: new Uint8Array(a.data.length).fill(130) }
  for (let y = 1; y < a.height - 1; y++) for (let x = 1; x < a.width - 1; x++) {
    const sx = x - dx, sy = y - dy, xx = Math.floor(sx), yy = Math.floor(sy), fx = sx - xx, fy = sy - yy
    if (xx < 0 || yy < 0 || xx >= a.width - 1 || yy >= a.height - 1) continue
    for (let c = 0; c < 3; c++) {
      const q = (yy * a.width + xx) * 3 + c
      b.data[(y * a.width + x) * 3 + c] = Math.round(
        (a.data[q] * (1 - fx) + a.data[q + 3] * fx) * (1 - fy) +
        (a.data[q + a.width * 3] * (1 - fx) + a.data[q + a.width * 3 + 3] * fx) * fy)
    }
  }
  return b
}

test('translated held artwork stays held under grain', () => {
  const a = frame(), b = shift(a, 3, -2, 4)
  const result = measureDrawingEvent(a, b, support(a), { dx: 3, dy: -2 })
  assert.equal(result.status, 'held', JSON.stringify(result)); assert.ok(result.compared > 500)
})

test('genuine redraw is detected after its translation', () => {
  const a = frame(), b = shift(redraw(a, 210), -2, 1, 2)
  const result = measureDrawingEvent(a, b, support(a), { dx: -2, dy: 1 })
  assert.equal(result.status, 'changed', JSON.stringify(result)); assert.ok(result.changed >= 100)
})

test('a wrong rigid fit is unknown rather than a fictitious drawing change', () => {
  const a = frame(), b = shift(a, 3, 0)
  const result = measureDrawingEvent(a, b, support(a), { dx: 2, dy: 0 })
  assert.equal(result.status, 'unknown'); assert.equal(result.reason, 'nearby-translation-explains-mismatch')
})

test('offscreen or masked-out observations cannot become held evidence', () => {
  const a = frame(), s = support(a)
  assert.equal(measureDrawingEvent(a, a, s, { dx: 60, dy: 0 }).status, 'unknown')
  const targetMask = new Uint8Array(a.width * a.height)
  assert.equal(measureDrawingEvent(a, a, { ...s, targetMask }, { dx: 0, dy: 0 }).status, 'unknown')
})

test('uniform real color changes cannot be estimated away as temporal noise', () => {
  const a = frame(); a.data.fill(90)
  const b = { ...a, data: new Uint8Array(a.data.length).fill(100) }
  assert.equal(measureDrawingEvent(a, b, support(a), { dx: 0, dy: 0 }).status, 'changed')
})

test('mixed on-two/on-three boundaries and complete hold lengths retain their phase', () => {
  const a = frame(), drawings = [redraw(a, 30), redraw(a, 180), redraw(a, 230), redraw(a, 50)]
  const ids = [0, 0, 1, 1, 1, 2, 2, 3, 3, 3]
  const frames = ids.map((id, t) => shift(drawings[id], t, 0, 1))
  const events = frames.slice(1).map((b, i) => ({ frame: i + 1,
    event: measureDrawingEvent(frames[i], b, support(a), { dx: 1, dy: 0 }) }))
  const result = summarizeTiming(events)
  assert.deepEqual(result.changeFrames, [2, 5, 7]); assert.deepEqual(result.unknownFrames, [])
  assert.deepEqual(result.holdLengthHistogram, { 2: 1, 3: 1 })
})

test('unknown intervals and missing frame pairs censor rather than bridge hold lengths', () => {
  const event = (status: DrawingEvent['status']): DrawingEvent => ({ status, compared: 100, changed: 0,
    changedFraction: 0, error: 0, noise: 0, reason: 'test' })
  const summary = summarizeTiming([{ frame: 1, event: event('changed') }, { frame: 2, event: event('unknown') },
    { frame: 3, event: event('held') }, { frame: 4, event: event('changed') }, { frame: 6, event: event('changed') }])
  assert.deepEqual(summary.holdLengthHistogram, {}); assert.deepEqual(summary.unknownFrames, [2])
})

test('invalid timing inputs throw', () => {
  const a = frame()
  assert.throws(() => measureDrawingEvent(a, a, support(a), { dx: NaN, dy: 0 }), /Invalid/)
  assert.throws(() => measureDrawingEvent(a, a, support(a), { dx: 0, dy: 0 }, { noiseFloor: -1 }), /Invalid/)
  assert.throws(() => measureDrawingEvent(a, a, null as unknown as TimingSupport, { dx: 0, dy: 0 }), /requires/)
})

test('a subpixel-sampled held drawing is not declared redrawn', () => {
  const a = frame(), b = fractionalShift(a, 2.5, -.5)
  const result = measureDrawingEvent(a, b, support(a), { dx: 2.5, dy: -.5 })
  assert.notEqual(result.status, 'changed', JSON.stringify(result))
})

test('a small explicitly occluded patch does not become change evidence', () => {
  const a = frame(), b = { ...a, data: a.data.slice() }, targetMask = new Uint8Array(a.width * a.height).fill(255)
  for (let y = 20; y < 25; y++) for (let x = 28; x < 33; x++) {
    const p = y * a.width + x
    b.data.fill(250, p * 3, p * 3 + 3); targetMask[p] = 0
  }
  const result = measureDrawingEvent(a, b, { ...support(a), targetMask }, { dx: 0, dy: 0 })
  assert.equal(result.status, 'held', JSON.stringify(result))
})

test('one noisier exposure is not confused with a redraw', () => {
  const a = frame(), b = shift(a, 2, 1, 8)
  const result = measureDrawingEvent(a, b, support(a), { dx: 2, dy: 1 })
  assert.equal(result.status, 'held', JSON.stringify(result)); assert.ok(result.noise! > 0)
})

test('unknown or excessive noise cannot certify held artwork', () => {
  const a = frame()
  const result = measureDrawingEvent(a, a, support(a), { dx: 0, dy: 0 }, { noiseFloor: 10 })
  assert.equal(result.status, 'unknown'); assert.equal(result.reason, 'noise-exceeds-analysis-range')
})
