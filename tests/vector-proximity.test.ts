import assert from 'node:assert/strict'
import test from 'node:test'
import { groupFrameVectors } from '../src/vector-frame-groups.ts'
import { spatialIslands } from '../src/vector-proximity.ts'
import type { RegionalSupportSequence } from '../src/regions.ts'
import type { MotionCell } from '../src/regional-types.ts'

const columns = 40, rows = 16
const rectangle = (x: number, y: number, width = 3, height = 3) => Array.from({ length: width * height },
  (_, index) => (y + Math.floor(index / width)) * columns + x + index % width)
const left = rectangle(4, 5), right = rectangle(30, 5)
function scene(edit: (cell: MotionCell, index: number) => void = () => {}): RegionalSupportSequence {
  const width = columns * 8, height = rows * 8
  const cells = Array.from({ length: columns * rows }, (_, index) => {
    const cell: MotionCell = { x: index % columns * 8, y: Math.floor(index / columns) * 8,
      width: 8, height: 8, dx: left.includes(index) || right.includes(index) ? 2 : 0, dy: 0,
      accepted: 64, coverage: 1, coherent: true, spread: 0 }
    edit(cell, index); return cell
  })
  return { width, height, frameCount: 2, pairs: [{ frame: 0, flow: { width, height },
    grids: [{ cellSize: 8, columns, rows, cells }] }] }
}

function check(input: RegionalSupportSequence, options: Parameters<typeof groupFrameVectors>[1] = {}) {
  const original = structuredClone(input)
  const before = groupFrameVectors(input, { ...options, splitDistantRegions: false })
  const after = groupFrameVectors(input, { ...options, splitDistantRegions: true })
  assert.deepEqual(input, original)
  assert.deepEqual(after, groupFrameVectors(input, { ...options, splitDistantRegions: true }))
  for (const frame of after.frames) {
    const baseline = before.frames[frame.frame], raw = input.pairs[frame.frame].grids[0].cells
    assert.deepEqual(frame.observations[0], baseline.observations[0], 'Dominant mask, ID and motion stay exact')
    assert.deepEqual(frame.confidence, baseline.confidence)
    assert.deepEqual(frame.observations.map(group => group.id), frame.observations.map((_, id) => id))
    const seen = new Set<number>()
    for (const group of frame.observations) {
      const parent = baseline.observations[group.motionId]
      assert.equal(group.dx, parent.dx); assert.equal(group.dy, parent.dy)
      assert.equal(group.strongCells, group.cells.filter(index => raw[index].coherent).length)
      for (const index of group.cells) {
        assert(!seen.has(index)); seen.add(index)
        assert.equal(frame.labels[index], group.id)
        assert.equal(baseline.labels[index], group.motionId)
        assert(Math.hypot(raw[index].dx! - group.dx, raw[index].dy! - group.dy) <= after.options.tolerance + 1e-9)
      }
    }
    for (const [index, cell] of raw.entries()) {
      assert.equal(seen.has(index), cell.dx !== null)
      assert.equal(frame.labels[index] >= 0, cell.dx !== null)
      assert.equal(frame.labels[index] === 0, baseline.labels[index] === 0)
    }
  }
  return { before: before.frames[0], after: after.frames[0] }
}

test('distant foreground patches split without changing the dominant mask or parent velocity', () => {
  const { before, after } = check(scene())
  assert.equal(before.observations.length, 2)
  assert.equal(after.observations.length, 3)
  assert.equal(after.labels[left[0]], 1); assert.equal(after.labels[right[0]], 2)
  assert.equal(after.observations[2].motionId, 1)
})

test('loose proximity permits four empty cells within a foreground region', () => {
  for (const gap of [0, 1, 3, 4, 5]) {
    const near = rectangle(7 + gap, 5)
    const { after } = check(scene((cell, index) => { if (near.includes(index)) cell.dx = 2 }))
    assert.equal(after.labels[left[0]] === after.labels[near[0]], gap <= 4)
    assert.notEqual(after.labels[right[0]], after.labels[left[0]])
  }
})

test('changing the foreground gap controls separation without changing the background', () => {
  const near = rectangle(10, 5), input = scene((cell, index) => { if (near.includes(index)) cell.dx = 2 })
  assert.notEqual(check(input, { proximityGap: 2 }).after.labels[left[0]], check(input, { proximityGap: 2 }).after.labels[near[0]])
  const { after } = check(input, { proximityGap: 3 })
  assert.equal(after.labels[left[0]], after.labels[near[0]])
})

test('tiny coherent fragments cannot chain together to bridge distant actors', () => {
  const fragments = Array.from({ length: 10 }, (_, i) => 6 * columns + 9 + i * 2)
  const { after } = check(scene((cell, index) => { if (fragments.includes(index)) cell.dx = 2 }))
  assert.equal(after.observations.length, 3)
  assert.notEqual(after.labels[left[0]], after.labels[right[0]])
  for (const index of fragments) assert([after.labels[left[0]], after.labels[right[0]]].includes(after.labels[index]))
})

test('a continuous mixed-confidence trail cannot bridge supported actors', () => {
  const trail = rectangle(7, 6, 23, 1)
  const { after } = check(scene((cell, index) => { if (trail.includes(index)) { cell.dx = 2; cell.coherent = false } }))
  assert.equal(after.observations.length, 3)
  assert.notEqual(after.labels[left[0]], after.labels[right[0]])
  for (const index of trail) assert.equal(after.confidence[index], 1)
})

test('without two supported anchors a group remains intact, including weak-only candidates', () => {
  for (const weak of [right, [...left, ...right]]) {
    const { before, after } = check(scene((cell, index) => { if (weak.includes(index)) cell.coherent = false }))
    assert.deepEqual(after, before)
  }
  const { before, after } = check(scene((cell, index) => { if (right.slice(2).includes(index)) cell.dx = 0 }))
  assert.deepEqual(after, before)
})

test('other existing IDs stay fixed and the larger spatial child retains its parent ID', () => {
  const extra = rectangle(15, 11, 2, 2), extendedRight = rectangle(30, 5, 4, 4)
  const { before, after } = check(scene((cell, index) => {
    if (extendedRight.includes(index)) cell.dx = 2
    if (extra.includes(index)) cell.dx = -3
  }))
  assert.equal(before.observations.length, 3); assert.equal(after.observations.length, 4)
  assert.equal(after.labels[right[0]], 1); assert.equal(after.labels[left[0]], 3)
  assert.deepEqual(after.observations[2], before.observations[2])
})

test('unknown cells stay unknown even between anchors merged by proximity', () => {
  const { after } = check(scene((cell, index) => {
    if (index % 40 === 10) { cell.dx = null; cell.dy = null; cell.coherent = false; cell.accepted = 0; cell.coverage = 0 }
  }))
  assert.equal(after.labels[210], -1); assert.equal(after.confidence[210], 0)
})

test('disconnected pieces of the dominant group never get split by foreground proximity', () => {
  const { before, after } = check(scene((cell, index) => {
    if (index % columns >= 14 && index % columns <= 25) {
      cell.dx = null; cell.dy = null; cell.coherent = false; cell.accepted = 0; cell.coverage = 0
    }
  }))
  assert.equal(after.observations.length, before.observations.length + 1)
  assert.equal(after.labels[0], 0); assert.equal(after.labels[columns - 1], 0)
})

test('diagonal gaps use Euclidean footprint distance rather than axis-aligned boxes', () => {
  const grid = scene().pairs[0].grids[0], a = rectangle(2, 2), b = rectangle(8, 8)
  assert.equal(spatialIslands([...a, ...b], grid, 4).length, 2, 'Diagonal gap is sqrt(3^2 + 3^2), above four')
  assert.equal(spatialIslands([...a, ...b], grid, Math.sqrt(18)).length, 1)
})

test('spatial children inherit the bounded parent model rather than refitting subset medians', () => {
  const { before, after } = check(scene((cell, index) => {
    if (left.includes(index)) cell.dx = index === left[0] ? 1.3 : 2.5
    if (right.includes(index)) cell.dx = 1.8
  }), { splitSubtleMotion: false })
  assert(after.observations.length > before.observations.length)
  assert.equal(after.observations[1].dx, before.observations[1].dx)
})

test('touching bounding boxes cannot join distant cell support', () => {
  const input = scene(), grid = input.pairs[0].grids[0]
  const upperL = [...rectangle(3, 2, 25, 1), ...rectangle(3, 3, 1, 11)]
  const lowerL = [...rectangle(12, 13, 23, 1), ...rectangle(34, 2, 1, 11)]
  const parts = spatialIslands([...upperL, ...lowerL], grid, 4)
  assert.equal(parts.length, 2)
})

test('diagonally adjacent cells connect but the last cell of a row does not wrap to the next row', () => {
  const grid = scene().pairs[0].grids[0]
  assert.equal(spatialIslands([1, 42, 83, 124, 165, 206], grid, 0).length, 1)
  assert.equal(spatialIslands([37, 38, 39, 40, 41, 42], grid, 0).length, 2)
})

test('easing and direction changes remain frame-local after proximity separation', () => {
  const input = scene(), pair = input.pairs[0]
  input.pairs = [-2, 0, 2].map((pan, frame) => {
    const next = structuredClone(pair); next.frame = frame
    for (const cell of next.grids[0].cells) cell.dx! += pan
    return next
  })
  input.frameCount = 4
  const output = groupFrameVectors(input)
  for (const frame of output.frames) {
    assert.equal(frame.observations.length, 3)
    assert.notEqual(frame.labels[left[0]], frame.labels[right[0]])
    assert.equal(frame.observations[0].dx, frame.frame * 2 - 2)
  }
  check(input)
})

test('defaults enable loose splitting and option validation rejects invalid settings', () => {
  const input = scene(), output = groupFrameVectors(input)
  assert.equal(output.options.splitDistantRegions, true); assert.equal(output.options.proximityGap, 4)
  assert.equal(output.frames[0].observations.length, 3)
  for (const proximityGap of [-1, 17, NaN, Infinity]) assert.throws(() => groupFrameVectors(input, { proximityGap }), RangeError)
  assert.throws(() => groupFrameVectors(input, { splitDistantRegions: 1 as unknown as boolean }), TypeError)
})
