import assert from 'node:assert/strict'
import test from 'node:test'
import { compareDrawings, type DrawingSample } from '../src/drawings.ts'

const drawing = (frame = 0, value = 100): DrawingSample => ({
  frame, box: [0, 0, 10, 10], rgba: Uint16Array.from({ length: 400 }, (_, i) => i % 4 === 3 ? 65535 : value * 257),
})

test('held drawing tolerates grain without changing source pixels', () => {
  const a = drawing(), b = drawing(1, 103)
  assert.equal(compareDrawings(a, b).same, true)
  assert.equal(a.rgba[0], 100 * 257)
})

test('drawing change and silhouette change start a new state', () => {
  assert.equal(compareDrawings(drawing(), drawing(1, 125)).same, false)
  const b = drawing(1)
  for (let p = 0; p < 10; p++) b.rgba[p * 4 + 3] = 0
  assert.equal(compareDrawings(drawing(), b).same, false)
})

test('offscreen entry cannot reuse a cropped drawing from common overlap alone', () => {
  const a = drawing(), b = drawing(1)
  a.box = [5, 0, 5, 10]
  a.rgba = a.rgba.slice(0, 200)
  assert.equal(compareDrawings(a, b).same, false)
})

test('layer-local placement is used for comparison', () => {
  const a = drawing(), b = drawing(1)
  b.box[0] = 100
  assert.equal(compareDrawings(a, b).same, false)
})

const wideDrawing = (width: number, frame: number): DrawingSample => ({
  frame, box: [0, 0, width, 20],
  rgba: Uint16Array.from({ length: width * 20 * 4 }, (_, i) => i % 4 === 3 ? 65535 : 100 * 257),
})

test('a newly visible strip smaller than one percent cannot reuse a clipped home', () => {
  const clipped = wideDrawing(200, 0), revealed = wideDrawing(201, 1)
  const comparison = compareDrawings(clipped, revealed)
  assert(comparison.maskDisagreement < .01)
  assert.equal(comparison.compared, 4000)
  assert.equal(comparison.same, false)
})

test('a single new opaque pixel inside unchanged bounds starts a new state', () => {
  const previous = wideDrawing(200, 0), current = wideDrawing(200, 1)
  previous.rgba[(10 * 200 + 100) * 4 + 3] = 0
  assert.equal(compareDrawings(previous, current).same, false)
  assert.equal(compareDrawings(current, previous).same, false)
})

test('a small genuine drawing change is not swallowed by a global changed fraction', () => {
  const previous = wideDrawing(200, 0), current = wideDrawing(200, 1)
  const pixel = (10 * 200 + 100) * 4
  current.rgba[pixel] = 180 * 257
  const comparison = compareDrawings(previous, current)
  assert.equal(comparison.changed, 1)
  assert.equal(comparison.maskDisagreement, 0)
  assert.equal(comparison.same, false)
})
