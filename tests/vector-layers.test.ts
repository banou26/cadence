import assert from 'node:assert/strict'
import test from 'node:test'
import { groupVectorCandidates as groupCandidates, type VectorGroupingOptions } from '../src/vector-layers.ts'
import type { RegionalSupportSequence } from '../src/regions.ts'

type Velocity = number | [number, number] | null
// Isolate temporal grouping controls from the separately tested mode estimator.
const groupVectorCandidates = (input: RegionalSupportSequence, options: VectorGroupingOptions = {}) => groupCandidates(input, { modeRadius: 0, ...options })
function scene(histories: Velocity[][], weak: number[] = [], cellSize = 64): RegionalSupportSequence {
  const count = Math.max(...histories.map(h => h.length)), width = histories.length * cellSize
  return { width, height: cellSize, frameCount: count + 1,
    pairs: Array.from({ length: count }, (_, frame) => ({ frame, flow: { width, height: cellSize }, grids: [{
      cellSize, columns: histories.length, rows: 1,
      cells: histories.map((history, cell) => {
        const value = history[frame] ?? null, [dx, dy] = Array.isArray(value) ? value : [value, value === null ? null : 0]
        return { x: cell * cellSize, y: 0, width: cellSize, height: cellSize, dx, dy,
          accepted: value === null ? 0 : cellSize * cellSize, coverage: value === null ? 0 : 1,
          spread: value === null ? null : weak.includes(cell) ? 2 : 0, coherent: value !== null && !weak.includes(cell) }
      }),
    }] })),
  }
}

test('direct grouping joins disconnected candidates with matching changing velocities', () => {
  const motion = [0, 1, 2, 0, -2, -1], input = scene([motion, Array(6).fill(null), motion, Array(6).fill(3)])
  const result = groupVectorCandidates(input)
  assert.equal(result.groups.length, 2)
  for (const frame of result.frames) {
    assert.equal(frame.labels[0], frame.labels[2])
    assert.notEqual(frame.labels[0], frame.labels[3])
    assert.equal(frame.labels[1], -1)
    assert.equal(frame.confidence[1], 0)
  }
})

test('equal average speed with different drawing cadence does not merge', () => {
  const result = groupVectorCandidates(scene([[0, 2, 0, 2, 0, 2], [2, 0, 2, 0, 2, 0]]))
  assert.equal(result.groups.length, 2)
  assert.notEqual(result.frames[0].labels[0], result.frames[0].labels[1])
})

test('one reliable contradiction cannot disappear in a long shared hold', () => {
  const a = Array(24).fill(0), b = [...Array(23).fill(0), 1]
  const result = groupVectorCandidates(scene([a, b]))
  assert.equal(result.groups.length, 2)
  for (const frame of result.frames) assert.notEqual(frame.labels[0], frame.labels[1])
})

test('motion envelopes prevent tolerance-chain merging and mark the bridge ambiguous', () => {
  const result = groupVectorCandidates(scene([Array(6).fill(0), Array(6).fill(.6), Array(6).fill(1.2)]))
  assert.equal(result.groups.length, 2)
  for (const frame of result.frames) {
    assert(frame.labels[0] >= 0 && frame.labels[2] >= 0)
    assert.notEqual(frame.labels[0], frame.labels[2])
    assert.equal(frame.labels[1], -1)
    assert.equal(frame.confidence[1], 3)
  }
})

test('mixed candidates can attach but cannot create or expand motion profiles', () => {
  const result = groupVectorCandidates(scene([Array(6).fill(0), Array(6).fill(.4), Array(6).fill(.9)], [1, 2]))
  assert.equal(result.groups.length, 1)
  for (const frame of result.frames) {
    assert.equal(frame.labels[0], frame.labels[1])
    assert.equal(frame.confidence[0], 2)
    assert.equal(frame.confidence[1], 1)
    assert.equal(frame.labels[2], -1)
    assert.equal(frame.confidence[2], 4)
  }
  const weakOnly = groupVectorCandidates(scene([Array(6).fill(0)], [0]))
  assert.equal(weakOnly.groups.length, 0)
  assert(weakOnly.frames.every(frame => frame.labels[0] === -1 && frame.confidence[0] === 4))
})

test('mixed support cannot extend a profile into unobserved times', () => {
  const result = groupVectorCandidates(scene([[0, 0, 0, 0, null, null], Array(6).fill(0)], [1]))
  assert.equal(result.groups[0].observedPairs, 4)
  assert(result.frames.slice(0, 4).every(frame => frame.confidence[1] === 1))
  assert(result.frames.slice(4).every(frame => frame.labels[1] === -1 && frame.confidence[1] === 4))
})

test('a weak displacement cannot concatenate two reliable artwork histories', () => {
  const input = scene([[0, 0, 8, null, null], [null, null, null, 0, 0]], [], 8)
  input.pairs[2].grids[0].cells[0].coherent = false
  input.pairs[2].grids[0].cells[0].spread = 2
  const result = groupVectorCandidates(input)
  assert.equal(result.groups.length, 0)
  assert.deepEqual(result.tracks.map(track => track.samples.length), [2, 1, 2])
})

test('combined profile bounds cannot silently reject their own admitted samples', () => {
  const result = groupVectorCandidates(scene([Array(4).fill([0, 0]), Array(4).fill([.6, 0]), Array(4).fill([.3, .6])]))
  assert.equal(result.groups.length, 2, 'Combined rectangle diameter exceeds tolerance')
  assert(result.frames.every(frame => [...frame.confidence].every(code => code !== 4)))
})

test('a short coincident profile cannot make a fully explained trajectory ambiguous', () => {
  const result = groupVectorCandidates(scene([Array(10).fill(0), [1, 1, 1, 1, 0, 0, 0, 0, null, null]]))
  assert(result.frames.every(frame => frame.confidence[0] === 2))
})

test('a short held observation compatible with two distinct histories stays ambiguous', () => {
  const input = scene([Array(8).fill(0), [2, 2, 2, 2, 0, 0, 0, 0], [null, null, null, null, 0, 0, 0, 0]], [2])
  const result = groupVectorCandidates(input)
  assert(result.frames.slice(4).every(frame => frame.labels[2] === -1 && frame.confidence[2] === 3))
})

test('short candidates may attach tentatively without a minimum-area discard', () => {
  const result = groupVectorCandidates(scene([Array(6).fill(0), [null, 0, null, null, null, null]]))
  assert.equal(result.frames[1].labels[0], result.frames[1].labels[1])
  assert.equal(result.frames[1].confidence[1], 1)
})

test('unknown and insufficient observations remain candidates, never assumed stationary', () => {
  const result = groupVectorCandidates(scene([[0, null, 0, null], [null, null, null, null]]))
  assert.equal(result.groups.length, 0)
  assert.deepEqual(result.frames.map(frame => [...frame.confidence]), [[4, 0], [0, 0], [4, 0], [0, 0]])
  assert.equal(result.tracks.length, 2)
  const last = groupVectorCandidates(scene([[0]]))
  assert.equal(last.frames.length, 1)
  assert.equal(last.frameCount, 2, 'No invented final outgoing pair')
})

test('tracking advects positions instead of comparing stationary screen cells', () => {
  const input = scene([[8, null, null, null], [null, 8, null, null], [null, null, 8, null], [null, null, null, 8]], [], 8)
  const result = groupVectorCandidates(input)
  assert.equal(result.tracks.length, 1)
  assert.deepEqual(result.tracks[0].samples.map(sample => sample.cell), [0, 1, 2, 3])
  assert.equal(result.groups.length, 1)
  assert(result.frames.every((frame, index) => frame.confidence[index] === 2))
})

test('converging cell trajectories do not arbitrarily choose a surviving identity', () => {
  const input = scene([[8, null], [null, 0], [-8, null]], [], 8)
  const result = groupVectorCandidates(input, { minimumOverlap: 2 })
  assert.equal(result.tracks.length, 3)
  assert(result.tracks.every(track => track.samples.length === 1))
})

test('candidate confidence is separate from labels and observations partition only assigned cells', () => {
  const input = scene([Array(6).fill(0), Array(6).fill(.3), Array(6).fill(null)], [1])
  const before = structuredClone(input), result = groupVectorCandidates(input)
  assert.deepEqual(result, groupVectorCandidates(input))
  assert.deepEqual(input, before)
  for (const frame of result.frames) {
    assert.deepEqual(frame.observations.flatMap(o => o.cells), [0, 1])
    assert.equal(frame.observations[0].strongCells, 1)
    assert.equal(frame.observations[0].dx, .15)
  }
  result.frames[0].labels.fill(50)
  result.tracks[0].samples[0].dx = 100
  assert.deepEqual(input, before)
})

test('invalid options, pair ordering and cell geometry are rejected', () => {
  const input = scene([Array(4).fill(0)])
  for (const tolerance of [0, -1, NaN, Infinity]) assert.throws(() => groupVectorCandidates(input, { tolerance }), RangeError)
  for (const minimumOverlap of [0, 1, 1.5, NaN]) assert.throws(() => groupVectorCandidates(input, { minimumOverlap }), RangeError)
  for (const modeRadius of [-1, NaN, Infinity]) assert.throws(() => groupCandidates(input, { modeRadius }), RangeError)
  for (const minimumModeCells of [0, 1.5, NaN, Infinity]) assert.throws(() => groupCandidates(input, { minimumModeCells }), RangeError)
  for (const mutate of [
    (s: RegionalSupportSequence) => { s.width = 0 },
    (s: RegionalSupportSequence) => { s.pairs[0].frame = 1 },
    (s: RegionalSupportSequence) => { s.pairs[0].grids.push(s.pairs[0].grids[0]) },
    (s: RegionalSupportSequence) => { s.pairs[0].grids[0].cellSize = 0 },
    (s: RegionalSupportSequence) => { s.pairs[0].grids[0].cells[0].x = 1 },
    (s: RegionalSupportSequence) => { s.pairs[0].grids[0].cells[0].dx = NaN },
    (s: RegionalSupportSequence) => { s.pairs[0].grids[0].cells[0].dy = null },
  ]) {
    const invalid = structuredClone(input); mutate(invalid)
    assert.throws(() => groupVectorCandidates(invalid), RangeError)
  }
})

test('default consensus groups supported noisy velocities without changing raw candidate measurements', () => {
  const histories = Array.from({ length: 8 }, (_, cell) => Array.from({ length: 8 }, (_, frame) =>
    (cell < 4 ? 0 : 3) + (cell % 4 - 1.5) * .12 + (frame % 2 ? .1 : -.1)))
  const input = scene(histories), before = structuredClone(input), result = groupCandidates(input)
  assert.equal(result.groups.length, 2)
  assert.deepEqual(input, before)
  for (const frame of result.frames) {
    assert.equal(new Set(frame.labels.slice(0, 4)).size, 1)
    assert.equal(new Set(frame.labels.slice(4)).size, 1)
    assert(frame.labels[0] >= 0 && frame.labels[4] >= 0)
    assert.notEqual(frame.labels[0], frame.labels[4])
  }
  for (const track of result.tracks) for (const sample of track.samples) {
    assert.equal(sample.dx, histories[sample.cell][sample.frame])
    assert.equal(sample.coherent, true)
    assert.equal(sample.consensus, true)
  }
  assert(result.tracks.some(track => track.samples.some(sample => sample.dx !== sample.modelDx)))
})

test('sub-threshold velocity modes remain raw candidates instead of fabricated layer seeds', () => {
  const input = scene([Array(6).fill(0), Array(6).fill(0), Array(6).fill(0)])
  const result = groupCandidates(input)
  assert.equal(result.groups.length, 0)
  assert(result.frames.every(frame => [...frame.confidence].every(code => code === 4)))
  assert(result.tracks.every(track => track.samples.every(sample => sample.coherent && !sample.consensus)))
  assert.equal(groupCandidates(input, { minimumModeCells: 3 }).groups.length, 1)
})
