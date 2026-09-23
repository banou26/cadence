import assert from 'node:assert/strict'
import { before, test } from 'node:test'
import { initOpenCV } from '@banou/opencv-wasm'
import { renderRegionalReview, type RegionalObservation } from '../src/regional-render.ts'
import type { DrawingEvent, MotionCell } from '../src/regional-types.ts'
import type { SourceFrame } from '../src/types.ts'

before(async () => { await initOpenCV() })

function source(width = 128, height = 96): SourceFrame {
  return { width, height, data: Uint16Array.from({ length: width * height * 3 }, (_, i) => (i * 293 + 17) % 65536) }
}
function cell(x: number, y: number, coherent = true): MotionCell {
  return { x, y, width: 16, height: 16, dx: coherent ? 2 : null, dy: coherent ? 0 : null,
    accepted: coherent ? 200 : 0, coverage: coherent ? .8 : 0, spread: coherent ? .1 : null, coherent }
}
function event(status: DrawingEvent['status']): DrawingEvent {
  return { status, compared: 100, changed: status === 'changed' ? 30 : 0, changedFraction: status === 'changed' ? .3 : 0,
    error: 2, noise: 1, reason: 'test evidence' }
}
const cells = [cell(8, 8), cell(24, 8), cell(40, 32), cell(8, 48, false)]
const observations: RegionalObservation[] = [
  { id: 8, cells: [0, 1], dx: 2, dy: 0, event: event('held') },
  { id: 3, cells: [2], dx: -2, dy: 1, event: event('changed') },
]

test('regional review leaves every original pixel unchanged and does not mutate inputs', () => {
  const frame = source(), original = frame.data.slice()
  const copiedCells = structuredClone(cells), copiedObservations = structuredClone(observations)
  const rendered = renderRegionalReview(frame, 64, 64, cells, observations, 4)
  assert.equal(rendered.width, frame.width * 2)
  assert.equal(rendered.height, frame.height + 96)
  assert.equal(rendered.data.length, rendered.width * rendered.height * 3)
  assert.deepEqual(frame.data, original)
  assert.deepEqual(cells, copiedCells)
  assert.deepEqual(observations, copiedObservations)
  let changedRight = 0
  for (let y = 0; y < frame.height; y++) for (let x = 0; x < frame.width; x++) for (let c = 0; c < 3; c++) {
    const expected = Math.round(original[(y * frame.width + x) * 3 + c] / 257)
    assert.equal(rendered.data[(y * rendered.width + x) * 3 + c], expected)
    if (rendered.data[(y * rendered.width + frame.width + x) * 3 + c] !== expected) changedRight++
  }
  assert(changedRight > 100)
})

test('group ID colors and rendered output are independent of observation order', () => {
  const frame = source()
  const first = renderRegionalReview(frame, 64, 64, cells, observations, 4)
  const second = renderRegionalReview(frame, 64, 64, cells, [...observations].reverse(), 4)
  assert.deepEqual(first, second)
})

test('unknown and occluded cells receive no colored fill', () => {
  const frame = { width: 64, height: 64, data: new Uint16Array(64 * 64 * 3).fill(100 * 257) }
  const unsupported = [cell(0, 0, false), cell(16, 0)]
  const hidden: RegionalObservation[] = [{ id: 1, cells: [1], dx: 2, dy: 0, status: 'occluded', event: event('unknown') }]
  const rendered = renderRegionalReview(frame, 64, 64, unsupported, hidden, 0)
  for (const x of [2, 18]) {
    const p = (2 * rendered.width + frame.width + x) * 3
    assert.deepEqual(rendered.data.slice(p, p + 3), new Uint8Array([100, 100, 100]))
  }
  const marker = (8 * rendered.width + frame.width + 8) * 3
  assert.equal(rendered.data[marker], rendered.data[marker + 1])
  assert.equal(rendered.data[marker + 1], rendered.data[marker + 2])
})

test('motion-history review reuses one color across disconnected support without filling the gap', () => {
  const frame = { width: 128, height: 96, data: new Uint16Array(128 * 96 * 3).fill(100 * 257) }
  const support = [cell(0, 64), cell(16, 64, false), cell(32, 64)]
  const families = [{ id: 1, cells: [0, 2], dx: 0, dy: 0, regionIds: [1, 7] }]
  const rendered = renderRegionalReview(frame, 128, 96, support, families, 0, 'motion-history')
  const at = (x: number, y: number, right = true) => {
    const p = (y * rendered.width + (right ? frame.width : 0) + x) * 3
    return rendered.data.slice(p, p + 3)
  }
  assert.deepEqual(at(2, 78), at(34, 78))
  assert.notDeepEqual(at(2, 78), new Uint8Array([100, 100, 100]))
  assert.deepEqual(at(18, 78), new Uint8Array([100, 100, 100]))
  for (let y = 0; y < frame.height; y++) for (let x = 0; x < frame.width; x++) {
    assert.deepEqual(at(x, y, false), new Uint8Array([100, 100, 100]))
  }
  const local = renderRegionalReview(frame, 128, 96, support,
    [{ ...families[0], event: event('held') }], 0)
  assert.notDeepEqual(rendered.data.subarray(frame.height * rendered.width * 3),
    local.data.subarray(frame.height * local.width * 3), 'family footer must not reuse drawing timing labels')
})

test('conflicting track ownership is displayed as unknown instead of selecting one ID', () => {
  const frame = { width: 64, height: 64, data: new Uint16Array(64 * 64 * 3).fill(100 * 257) }
  const duplicate = [
    { id: 1, cells: [0], dx: 2, dy: 0, event: event('held') },
    { id: 2, cells: [0], dx: 2, dy: 0, event: event('held') },
  ]
  const rendered = renderRegionalReview(frame, 64, 64, [cell(0, 0)], duplicate, 0)
  const p = (2 * rendered.width + frame.width + 2) * 3
  assert.deepEqual(rendered.data.slice(p, p + 3), new Uint8Array([100, 100, 100]))
})

test('output dimensions are even and the footer is stable on odd-sized sources', () => {
  const frame = source(65, 67)
  const result = renderRegionalReview(frame, 64, 64, [], [], 0)
  assert.equal(result.width, 130)
  assert.equal(result.height, 164)
  assert.equal(result.width % 2, 0)
  assert.equal(result.height % 2, 0)
})

test('invalid frame geometry, cells, references and duplicate IDs are rejected', () => {
  assert.throws(() => renderRegionalReview({ width: 64, height: 64, data: new Uint16Array(1) }, 64, 64, [], [], 0), /geometry/)
  assert.throws(() => renderRegionalReview(source(), 64, 64, [cell(60, 0)], [], 0), /inside/)
  assert.throws(() => renderRegionalReview(source(), 64, 64, cells, [{ ...observations[0], cells: [99] }], 0), /invalid motion cell/)
  assert.throws(() => renderRegionalReview(source(), 64, 64, cells, [observations[0], observations[0]], 0), /distinct/)
})
