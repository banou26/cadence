import assert from 'node:assert/strict'
import test from 'node:test'
import { initOpenCV } from '@banou/opencv-wasm'
import {
  analyzeRegionalTimingFrame, finishRegionalTiming, trackRegionalMotion,
  type RegionalMotionSequence, type RegionalObservation, type RegionalPair,
} from '../src/regions.ts'
import type { DenseMotion, MotionGrid } from '../src/regional-types.ts'
import type { AnalysisFrame } from '../src/types.ts'

await initOpenCV()
function grid(width: number, height: number, size: number, velocity: (cell: number) => number | null): MotionGrid {
  const columns = Math.ceil(width / size), rows = Math.ceil(height / size)
  return { cellSize: size, columns, rows, cells: Array.from({ length: columns * rows }, (_, i) => {
    const dx = velocity(i), x = i % columns * size, y = Math.floor(i / columns) * size
    return { x, y, width: Math.min(size, width - x), height: Math.min(size, height - y), dx, dy: dx === null ? null : 0,
      coherent: dx !== null, accepted: dx === null ? 0 : size * size, coverage: dx === null ? 0 : 1, spread: dx === null ? null : 0 }
  }) }
}
function sequence(pairCount: number, columns: number, velocity: (pair: number, cell: number) => number | null,
  coarse?: (pair: number) => number): RegionalMotionSequence {
  const width = columns * 8, height = 8
  const flow: DenseMotion = { width, height, vectors: new Float32Array(width * height * 2), valid: new Uint8Array(width * height),
    roundTrip: new Float32Array(width * height), pan: { dx: 0, dy: 0, response: 0, used: false } }
  return { width, height, frameCount: pairCount + 1, pairs: Array.from({ length: pairCount }, (_, frame) => ({
    frame, flow, grids: [grid(width, height, 8, cell => velocity(frame, cell)),
      ...(coarse ? [grid(width, height, width, () => coarse(frame))] : [])],
  })) }
}
const track = (input: RegionalMotionSequence, options = {}) => trackRegionalMotion(input, { minimumCells: 1, ...options })
function observation(id: number, cells: number[], dx = 0): RegionalObservation { return { id, cells, dx, dy: 0, spread: 0 } }
function appearance(width = 32, height = 24, value = 100): AnalysisFrame {
  return { width, height, data: new Uint8Array(width * height * 3).fill(value) }
}
function timingPair(frame: number, missing: number[] = []): RegionalPair {
  const flow: DenseMotion = { width: 32, height: 24, vectors: new Float32Array(32 * 24 * 2), valid: new Uint8Array(32 * 24),
    roundTrip: new Float32Array(32 * 24), pan: { dx: 0, dy: 0, response: 0, used: false } }
  return { frame, flow, grids: [grid(32, 24, 8, cell => missing.includes(cell) ? null : 0)] }
}

test('whole motion histories keep on-two and on-three groups separate during shared holds', () => {
  const two = [0, .75, 0, .75, 0, .75], three = [0, 0, .9, 0, 0, .9]
  const result = track(sequence(6, 6, (frame, cell) => cell < 2 ? two[frame] : cell < 4 ? three[frame] : 0), { tolerance: .25 })
  assert.equal(result.groups.length, 3)
  assert.equal(result.frames[0].observations.length, 3)
  assert.ok(result.frames[0].observations.every(o => o.dx === 0))
  assert.deepEqual(result.groups.map(g => g.trackIds), [[0, 1], [2, 3], [4, 5]])
})

test('coarse pooling cannot override opposed fine-cell motion', () => {
  const result = track(sequence(4, 2, (_, cell) => cell ? -.6 : .6, () => 0))
  assert.equal(result.groups.length, 2)
  assert.notEqual(result.tracks[0].group, result.tracks[1].group)
})

test('component-wide bounds prevent a chain of individually compatible velocities merging', () => {
  const result = track(sequence(4, 3, (_, cell) => cell * .6))
  assert.equal(result.groups.length, 2)
  assert.notEqual(result.tracks[0].group, result.tracks[2].group)
})

test('unsupported gaps start new tracks instead of inventing uninterrupted identity', () => {
  const result = track(sequence(9, 1, frame => frame === 4 ? null : 0))
  assert.equal(result.tracks.length, 2)
  assert.deepEqual(result.tracks.map(t => t.samples.map(s => s.frame)), [[0, 1, 2, 3], [5, 6, 7, 8]])
  assert.notEqual(result.tracks[0].group, result.tracks[1].group)
  assert.deepEqual(result.frames[4].observations, [])
})

test('short-lived tracks remain explicitly unresolved', () => {
  const result = track(sequence(3, 3, () => 0))
  assert.deepEqual(result.groups, [])
  assert.ok(result.tracks.length > 0 && result.tracks.every(t => t.group === null))
})

test('default spatial support reports tiny stable fragments as unresolved, not layers', () => {
  const tiny = trackRegionalMotion(sequence(6, 3, () => 0))
  assert.equal(tiny.groups.length, 0); assert.ok(tiny.tracks.every(t => t.group === null))
  const enough = trackRegionalMotion(sequence(6, 4, () => 0))
  assert.equal(enough.groups.length, 1); assert.equal(enough.groups[0].trackIds.length, 4)
})

test('positive forward displacement advects material to the right cell', () => {
  const result = track(sequence(4, 4, () => 8))
  assert.deepEqual(result.tracks[0].samples.map(s => s.cell), [0, 1, 2, 3])
  assert.deepEqual(result.tracks[0].samples.map(s => s.x), [4, 12, 20, 28])
})

test('many-to-one cell collisions refuse material continuity', () => {
  const input = sequence(5, 2, (frame, cell) => frame === 0 && cell === 0 ? 8 : 0)
  const result = track(input)
  assert.equal(result.tracks[0].samples.length, 1)
  assert.equal(result.tracks[1].samples.length, 1)
  assert.ok(result.tracks.some(t => t.samples[0].frame === 1 && t.samples[0].cell === 1))
})

test('motion grouping is deterministic without mutating the supplied poolings', () => {
  const input = sequence(6, 4, (_, cell) => cell < 2 ? .2 : -.2)
  const before = structuredClone(input)
  assert.deepEqual(track(input), track(input)); assert.deepEqual(input, before)
})

test('nonfinite coherent velocities are rejected', () => {
  assert.throws(() => track(sequence(5, 3, () => NaN)), /finite|Invalid|coherent/i)
})

test('redraw pixels rejected by current flow remain in independent timing support', () => {
  const a = appearance(), b = appearance(), previous = timingPair(0), current = timingPair(1, [5])
  for (let y = 8; y < 16; y++) for (let x = 8; x < 16; x++) b.data.fill(220, (y * 32 + x) * 3, (y * 32 + x) * 3 + 3)
  const before = [observation(1, [4, 5, 6])], now = [observation(1, [4, 6])]
  const result = analyzeRegionalTimingFrame(a, b, current, now, { previous: { pair: previous, observations: before }, groupIds: [1] })
  assert.equal(result.observations[0].event.status, 'changed')
  assert.ok(result.observations[0].event.changed >= 36)
})

test('first-pair support selected by the judged flow cannot certify held', () => {
  const a = appearance(), result = analyzeRegionalTimingFrame(a, a, timingPair(0), [observation(1, [4, 5, 6])])
  assert.equal(result.observations[0].event.status, 'unknown')
  assert.equal(result.observations[0].event.reason, 'no-independent-prior-support')
})

test('missing groups and competing ownership produce explicit unknown timing', () => {
  const a = appearance(), previous = { pair: timingPair(0), observations: [observation(1, [4, 5, 6])] }
  const missing = analyzeRegionalTimingFrame(a, a, timingPair(1), [], { previous, groupIds: [1] })
  assert.equal(missing.observations[0].event.reason, 'group-unobserved')
  const competing = analyzeRegionalTimingFrame(a, a, timingPair(1), [observation(1, [4, 6]), observation(2, [5])], { previous, groupIds: [1, 2] })
  assert.equal(competing.observations[0].event.reason, 'transported-support-conflicts-with-another-group')
  const summary = finishRegionalTiming([{ frame: 0, observations: [] }, missing], [1])
  assert.deepEqual(summary.groups[0].timing.unknownFrames, [1, 2])
})
