import assert from 'node:assert/strict'
import test from 'node:test'
import { groupFrameVectors } from '../src/vector-frame-groups.ts'
import type { RegionalSupportSequence } from '../src/regions.ts'

type Vector = number | [number, number] | null
function sequence(frames: Vector[][], mixed: number[] = []): RegionalSupportSequence {
  const width = frames[0].length * 8, height = 8
  return { width, height, frameCount: frames.length + 1, pairs: frames.map((vectors, frame) => ({ frame,
    flow: { width, height }, grids: [{ cellSize: 8, columns: vectors.length, rows: 1,
      cells: vectors.map((value, index) => {
        const [dx, dy] = Array.isArray(value) ? value : [value, value === null ? null : 0]
        return { x: index * 8, y: 0, width: 8, height: 8, dx, dy,
          accepted: value === null ? 0 : 64, coverage: value === null ? 0 : 1,
          spread: value === null ? null : mixed.includes(index) ? 2 : 0,
          coherent: value !== null && !mixed.includes(index) }
      }),
    }],
  })) }
}

function check(input: RegionalSupportSequence, radius = .75) {
  const before = structuredClone(input), output = groupFrameVectors(input, { tolerance: radius, splitDistantRegions: false })
  assert.deepEqual(input, before, 'Grouping cannot change input vectors or confidence')
  assert.equal(output.frames.length, input.pairs.length)
  for (const frame of output.frames) {
    const raw = input.pairs[frame.frame].grids[0].cells, seen = new Set<number>()
    assert.deepEqual(frame.observations.map(group => group.id), frame.observations.map((_, id) => id))
    for (const group of frame.observations) for (const cell of group.cells) {
      assert(!seen.has(cell)); seen.add(cell)
      assert.equal(frame.labels[cell], group.id)
      assert(Math.hypot(raw[cell].dx! - group.dx, raw[cell].dy! - group.dy) <= radius + 1e-9)
    }
    for (const [index, cell] of raw.entries()) {
      assert.equal(frame.labels[index] >= 0, cell.dx !== null)
      assert.equal(seen.has(index), cell.dx !== null)
      assert.equal(frame.confidence[index], cell.dx === null ? 0 : cell.coherent ? 2 : 1)
    }
  }
  return output
}

test('all available vectors are grouped, including mixed, isolated and one-pair observations', () => {
  const result = check(sequence([[0, null, .1, 5, -5, 0]], [2, 3, 4]))
  assert.equal(result.frames[0].observations.length, 3)
  assert.equal(result.frames[0].labels[0], result.frames[0].labels[5])
  assert.equal(result.frames[0].labels[0], result.frames[0].labels[2])
  assert.equal(result.frames[0].labels[1], -1)
})

test('weak-only and singleton candidates have groups without changing measurement quality', () => {
  assert.equal(check(sequence([[2]], [0])).frames[0].observations.length, 1)
  const result = check(sequence([[1, 1.1, .9]], [0, 1, 2]))
  assert.equal(result.frames[0].observations.length, 1)
  assert.equal(result.frames[0].observations[0].strongCells, 0)
  assert.deepEqual([...result.frames[0].confidence], [1, 1, 1])
})

test('disconnected same-speed vectors group together without a proximity requirement', () => {
  const result = check(sequence([[2, null, -2, null, null, 2, -2, null, 2]]))
  assert.equal(result.frames[0].observations.length, 2)
  assert.deepEqual(result.frames[0].observations[0].cells, [0, 5, 8])
})

test('easing, holds and direction reversals do not change frame support or require a constant speed', () => {
  const speeds = [0, -.15, -.6, -1.4, -3, -1.4, -.6, -.15, 0, .15, .6, 0]
  const result = check(sequence(speeds.map(dx => [[dx, dx / 2], [dx, dx / 2], null, [dx, dx / 2]]), [3]))
  for (const [index, frame] of result.frames.entries()) {
    assert.equal(frame.observations.length, 1)
    assert.equal(frame.observations[0].dx, speeds[index])
    assert.equal(frame.observations[0].dy, speeds[index] / 2)
    assert.deepEqual([...frame.labels], [0, 0, -1, 0])
  }
})

test('changing preceding and following motions cannot remove or relabel the current first pass', () => {
  const current: Vector[] = [0, .2, .1, 4, 4.1, null]
  const a = sequence([Array(6).fill(0), current, Array(6).fill(0)])
  const b = sequence([Array(6).fill(-20), current, [null, null, null, null, null, null]])
  assert.deepEqual(check(a).frames[1], check(b).frames[1])
})

test('nearby direction and speed share a group, while distinct 2D motion remains separate', () => {
  const result = check(sequence([[[3, 0], [3.2, .1], [-3, 0], [-2.9, -.1], [0, 3], [.1, 2.8], [0, 0]]]))
  assert.equal(result.frames[0].observations.length, 4)
  const labels = result.frames[0].labels
  assert.equal(labels[0], labels[1]); assert.equal(labels[2], labels[3]); assert.equal(labels[4], labels[5])
  assert.equal(new Set([labels[0], labels[2], labels[4], labels[6]]).size, 4)
})

test('velocity chains cannot exceed the final median radius', () => {
  const result = check(sequence([[0, .6, 1.2, 1.8, 2.4, 3, 3.6, 4.2]]))
  assert(result.frames[0].observations.length > 1)
  assert.equal(check(sequence([[0, .6, 1.2]])).frames[0].observations.length, 1, 'Radius is not pairwise diameter')
})

test('points excluded by density-mode refinement still receive a bounded group', () => {
  const vectors: Vector[] = [...Array(12).fill([.01, .01]), [.74, .74], [1.48, 1.48], [-.74, -.74]]
  const result = check(sequence([vectors]))
  assert.equal(result.frames[0].labels.filter(label => label >= 0).length, vectors.length)
})

test('clustering is deterministic and independent of the spatial permutation of velocities', () => {
  const vectors: Vector[] = [0, .6, 1.2, 1.8, 2.4, 0, .6, 1.2, [-2, .3], [-2.1, .2], null]
  const groups = (values: Vector[]) => {
    const result = check(sequence([values]))
    assert.deepEqual(result, groupFrameVectors(sequence([values]), { splitDistantRegions: false }))
    return result.frames[0].observations.map(group => ({ dx: group.dx, dy: group.dy,
      vectors: group.cells.map(cell => JSON.stringify(values[cell])).sort() }))
  }
  assert.deepEqual(groups(vectors), groups([...vectors].reverse()))
  assert.deepEqual(groups(vectors), groups([...vectors.slice(4), ...vectors.slice(0, 4)]))
})

test('empty frames stay unknown and no outgoing evidence is invented for the last source frame', () => {
  const result = check(sequence([[null, null]]))
  assert.equal(result.frameCount, 2)
  assert.equal(result.frames.length, 1)
  assert.equal(result.frames[0].observations.length, 0)
  assert.deepEqual([...result.frames[0].labels], [-1, -1])
})

test('frame grouping validates geometry, radius and finite candidate measurements', () => {
  const input = sequence([[0, 0]])
  for (const tolerance of [0, -1, NaN, Infinity]) assert.throws(() => groupFrameVectors(input, { tolerance }), RangeError)
  for (const mutate of [
    (s: RegionalSupportSequence) => { s.frameCount = 0 },
    (s: RegionalSupportSequence) => { s.pairs[0].frame = 1 },
    (s: RegionalSupportSequence) => { s.pairs[0].grids = [] },
    (s: RegionalSupportSequence) => { s.pairs[0].grids[0].cells[0].x = 1 },
    (s: RegionalSupportSequence) => { s.pairs[0].grids[0].cells[0].dx = Infinity },
    (s: RegionalSupportSequence) => { s.pairs[0].grids[0].cells[0].dy = null },
    (s: RegionalSupportSequence) => { s.pairs[0].grids[0].cells[0].accepted = 0 },
  ]) {
    const invalid = structuredClone(input); mutate(invalid)
    assert.throws(() => groupFrameVectors(invalid), RangeError)
  }
})
