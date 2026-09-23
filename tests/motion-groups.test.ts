import assert from 'node:assert/strict'
import test from 'node:test'
import { groupMotionHistories } from '../src/motion-groups.ts'
import type { RegionalTracks } from '../src/regions.ts'

type Velocity = number | [number, number] | null
function scene(histories: Velocity[][]): RegionalTracks {
  const count = Math.max(0, ...histories.map(h => h.length))
  return { width: 800, height: 8, frameCount: Math.max(2, count + 1), cellSize: 8, tracks: [],
    groups: histories.map((_, i) => ({ id: i + 1, trackIds: [] })),
    frames: Array.from({ length: count }, (_, frame) => ({ frame,
      observations: histories.flatMap((h, i) => {
        const value = h[frame]
        if (value === null || value === undefined) return []
        const [dx, dy] = Array.isArray(value) ? value : [value, 0]
        return [{ id: i + 1, cells: [i * 20], dx, dy, spread: 0 }]
      }),
    })),
  }
}
const members = (input: RegionalTracks, tolerance = .75) => groupMotionHistories(input, { tolerance }).families.map(f => f.regionIds)
function place(input: RegionalTracks, cells: number[][]): RegionalTracks {
  for (const frame of input.frames) for (const observation of frame.observations) {
    observation.cells = [...cells[observation.id - 1]]
  }
  return input
}

test('proximity prioritizes a nearby fragment over a slightly better distant motion match', () => {
  const input = place(scene([Array(4).fill(0), Array(4).fill(.6), Array(4).fill(1.15)]), [[0], [1], [20]])
  const result = groupMotionHistories(input, { proximityWeight: .5 })
  assert.deepEqual(result.families.map(f => f.regionIds), [[1, 2], [3]])
  const nearby = result.comparisons.find(c => c.a === 1 && c.b === 2)!
  const distant = result.comparisons.find(c => c.a === 2 && c.b === 3)!
  assert(nearby.error! > distant.error!)
  assert.equal(nearby.distanceCells, 1)
  assert.equal(distant.distanceCells, 19)
  assert(nearby.score! < distant.score!)
  assert.equal(nearby.score, nearby.error! - .75 * .5 * (1 - 1 / 4))
  assert(nearby.error! - nearby.score! <= .75 * .5)
  assert.equal(distant.score, distant.error)
  assert.equal(result.comparisons.find(c => c.a === 1 && c.b === 3)?.status, 'different')
})

test('zero proximity weight exactly restores velocity-first candidate ordering', () => {
  const input = place(scene([Array(4).fill(0), Array(4).fill(.6), Array(4).fill(1.15)]), [[0], [1], [20]])
  const result = groupMotionHistories(input, { proximityWeight: 0 })
  assert.deepEqual(groupMotionHistories(input), result, 'Default grouping must reproduce motion-only behavior, including nearby confounds')
  assert.deepEqual(result.families.map(f => f.regionIds), [[1], [2, 3]])
  for (const comparison of result.comparisons) {
    assert.equal(comparison.distanceCells, null)
    assert.equal(comparison.score, comparison.status === 'compatible' ? comparison.error : null)
  }
})

test('proximity is a bounded priority, not a hard distance or motion gate', () => {
  const distant = groupMotionHistories(place(scene([Array(4).fill(0), Array(4).fill(.2)]), [[0], [99]]), { proximityWeight: .5 })
  assert.deepEqual(distant.families.map(f => f.regionIds), [[1, 2]])
  assert.equal(distant.comparisons[0].distanceCells, 99)
  assert.equal(distant.comparisons[0].score, distant.comparisons[0].error)
  const conflicting = groupMotionHistories(place(scene([Array(4).fill(0), Array(4).fill(1)]), [[0], [1]]),
    { proximityWeight: 4 })
  assert.deepEqual(conflicting.families.map(f => f.regionIds), [[1], [2]])
  assert.equal(conflicting.comparisons[0].status, 'different')
  assert.equal(conflicting.comparisons[0].distanceCells, null)
  assert.equal(conflicting.comparisons[0].score, null)
})

test('opt-in experimental proximity leaves remote background proposal order motion-only', () => {
  const input = place(scene([Array(4).fill(0), Array(4).fill(.6), Array(4).fill(1.15)]), [[0], [4], [20]])
  const before = groupMotionHistories(input), after = groupMotionHistories(input, { proximityWeight: .25 })
  assert.equal(before.options.proximityWeight, 0)
  assert.equal(after.options.proximityWeight, .25)
  assert.deepEqual(after.families, before.families)
  assert.deepEqual(after.frames, before.frames)
  for (const pair of after.comparisons) if (pair.status === 'compatible') assert.equal(pair.score, pair.error)
})

test('proximity uses both support footprints instead of one nearby background edge', () => {
  const input = place(scene([Array(4).fill(0), Array(4).fill(.2)]), [Array.from({ length: 10 }, (_, i) => i), [10]])
  const result = groupMotionHistories(input, { proximityWeight: .25 })
  assert.equal(result.comparisons[0].distanceCells, 5.5)
  assert.deepEqual(result.families.map(f => f.regionIds), [[1, 2]])
})

test('support proximity does not mistake coincident centroids for touching fragments', () => {
  const input = place(scene([Array(4).fill(0), Array(4).fill(.2)]), [[0, 10], [4, 6]])
  assert.equal(groupMotionHistories(input, { proximityWeight: .25 }).comparisons[0].distanceCells, 4)
  const diagonal = place(scene([Array(4).fill(0), Array(4).fill(.2)]), [[0], [12]])
  diagonal.width = 80; diagonal.height = 80
  assert.equal(groupMotionHistories(diagonal, { proximityWeight: .25 }).comparisons[0].distanceCells, Math.sqrt(5))
})

test('one spatial outlier frame does not dominate the proximity prior', () => {
  const input = place(scene([Array(5).fill(0), Array(5).fill(.2)]), [[0], [1]])
  input.frames[2].observations[1].cells = [99]
  assert.equal(groupMotionHistories(input, { proximityWeight: .25 }).comparisons[0].distanceCells, 1)
})

test('proximity uses actual partial-cell centers and is translation and scale invariant', () => {
  const input = place(scene([Array(4).fill(0), Array(4).fill(.2)]), [[1], [2]])
  input.width = 22
  const result = groupMotionHistories(input, { proximityWeight: .25 })
  assert.equal(result.comparisons[0].distanceCells, 7 / 8)
  const translated = structuredClone(input)
  translated.width += 16
  for (const frame of translated.frames) for (const observation of frame.observations) {
    observation.cells = observation.cells.map(cell => cell + 2)
  }
  assert.deepEqual(groupMotionHistories(translated, { proximityWeight: .25 }).comparisons, result.comparisons)
  const scaled = structuredClone(input)
  scaled.width *= 2; scaled.height *= 2; scaled.cellSize *= 2
  for (const frame of scaled.frames) for (const observation of frame.observations) {
    observation.dx *= 2; observation.dy *= 2
  }
  const enlarged = groupMotionHistories(scaled, { tolerance: 1.5, proximityWeight: .25 })
  assert.deepEqual(enlarged.families, result.families)
  assert.equal(enlarged.comparisons[0].distanceCells, result.comparisons[0].distanceCells)
  assert.equal(enlarged.comparisons[0].score, result.comparisons[0].score! * 2)
})

test('disconnected regions merge through matching acceleration, stops, and reversal', () => {
  const input = scene([[0, 1, 2, 0, -2, -1], [.1, 1.1, 2.1, .1, -1.9, -.9], [-1, -1, -1, -1, -1, -1]])
  const result = groupMotionHistories(input)
  assert.deepEqual(result.families, [{ id: 1, regionIds: [1, 2] }, { id: 3, regionIds: [3] }])
  assert.equal(result.comparisons[0].overlap, 6)
  assert.equal(result.comparisons[0].status, 'compatible')
  assert.deepEqual(result.frames[0].observations[0].cells, [0, 20])
  assert.deepEqual(result.frames[0].observations[0].regionIds, [1, 2])
})

test('equal average velocity with different timing does not merge', () => {
  assert.deepEqual(members(scene([[0, 2, 0, 2], [2, 0, 2, 0]])), [[1], [2]])
})

test('opposed motion and vertical disagreement stay separate', () => {
  assert.deepEqual(members(scene([[1, 1, 1, 1], [-1, -1, -1, -1]])), [[1], [2]])
  assert.deepEqual(members(scene([Array(4).fill([0, 1]), Array(4).fill([0, -1])])), [[1], [2]])
})

test('one observed contradiction cannot be averaged away by a long shared hold', () => {
  const input = scene([Array(40).fill(0), [...Array(39).fill(0), 1]])
  const result = groupMotionHistories(input)
  assert.equal(result.comparisons[0].error, .025)
  assert.equal(result.comparisons[0].maximum, 1)
  assert.equal(result.comparisons[0].status, 'different')
  assert.deepEqual(result.families.map(f => f.regionIds), [[1], [2]])
})

test('unknown observations are absent evidence rather than stationary samples', () => {
  const input = scene([[1, 1, 1, 1, null, null, null, null], [null, null, null, null, 1, 1, 1, 1]])
  const result = groupMotionHistories(input)
  assert.deepEqual(result.comparisons, [{ a: 1, b: 2, overlap: 0, error: null, maximum: null,
    status: 'insufficient-overlap', distanceCells: null, score: null }])
  assert.deepEqual(result.families.map(f => f.regionIds), [[1], [2]])
  assert.deepEqual(result.frames[0].observations.map(o => o.regionIds), [[1]])
})

test('minimum overlap counts simultaneous observations, not scene duration', () => {
  const input = scene([[1, 1, 1, 1, 1, 1], [null, 1, null, 1, null, 1]])
  assert.equal(groupMotionHistories(input).comparisons[0].status, 'insufficient-overlap')
  assert.deepEqual(groupMotionHistories(input, { minimumOverlap: 3 }).families[0].regionIds, [1, 2])
})

test('complete-link grouping refuses a compatible bridge between contradictory histories', () => {
  const result = groupMotionHistories(scene([Array(4).fill(0), Array(4).fill(.6), Array(4).fill(1.2)]))
  assert.deepEqual(result.families.map(f => f.regionIds), [[1, 2], [3]])
  assert.equal(result.comparisons.find(c => c.a === 1 && c.b === 3)?.status, 'different')
})

test('a long bridge cannot merge histories that never shared sufficient evidence', () => {
  const result = groupMotionHistories(scene([
    [0, 0, 0, 0, null, null, null, null], Array(8).fill(0), [null, null, null, null, 0, 0, 0, 0],
  ]))
  assert.deepEqual(result.families.map(f => f.regionIds), [[1, 2], [3]])
  assert.equal(result.comparisons.find(c => c.a === 1 && c.b === 3)?.status, 'insufficient-overlap')
})

test('deterministic output is independent of group, frame, observation, and cell ordering', () => {
  const input = scene([Array(4).fill(0), Array(4).fill(.2), Array(4).fill(1.5)])
  for (const frame of input.frames) frame.observations[0].cells.push(1, 2)
  const reordered = structuredClone(input)
  reordered.groups.reverse(); reordered.frames.reverse()
  for (const frame of reordered.frames) {
    frame.observations.reverse()
    for (const observation of frame.observations) observation.cells.reverse()
  }
  assert.deepEqual(groupMotionHistories(input), groupMotionHistories(reordered))
})

test('support is conserved exactly with no filled cells or mutation of source data', () => {
  const input = scene([[0, 1, 2, 3], [.1, 1.1, 2.1, 3.1], [9, 9, 9, 9]])
  const before = structuredClone(input), result = groupMotionHistories(input)
  assert.deepEqual(input, before)
  for (const frame of result.frames) {
    assert.deepEqual(frame.observations.flatMap(o => o.cells).sort((a, b) => a - b),
      input.frames[frame.frame].observations.flatMap(o => o.cells).sort((a, b) => a - b))
  }
  result.families[0].regionIds[0] = 50
  result.frames[0].observations[0].cells[0] = 50
  assert.deepEqual(input, before)
})

test('family summaries weight supported cells and preserve constituent dispersion', () => {
  const input = scene([Array(4).fill(0), Array(4).fill(.5)])
  for (const frame of input.frames) {
    frame.observations[0].cells.push(1, 2)
    frame.observations[1].spread = .2
  }
  const result = groupMotionHistories(input)
  assert.equal(result.frames[0].observations[0].dx, 0)
  assert.equal(result.frames[0].observations[0].spread, .7)
})

test('family observations contain only currently observed constituents', () => {
  const input = scene([[0, 0, 0, 0, null], [0, 0, 0, 0, 0]])
  const result = groupMotionHistories(input)
  assert.deepEqual(result.families, [{ id: 1, regionIds: [1, 2] }])
  assert.deepEqual(result.frames[4].observations[0].regionIds, [2])
  assert.deepEqual(result.frames[4].observations[0].cells, [20])
})

test('singleton IDs and entirely unobserved regions are retained', () => {
  const input = scene([[1, 1, 1, 1], [null, null, null, null]])
  input.groups[1].id = 42
  const result = groupMotionHistories(input)
  assert.deepEqual(result.families, [{ id: 1, regionIds: [1] }, { id: 42, regionIds: [42] }])
  assert.deepEqual(result.frames[0].observations[0], { ...input.frames[0].observations[0], regionIds: [1] })
  assert.deepEqual(groupMotionHistories(scene([])).families, [])
})

test('invalid grouping options are rejected', () => {
  const input = scene([Array(4).fill(0)])
  for (const tolerance of [0, -1, NaN, Infinity]) assert.throws(() => groupMotionHistories(input, { tolerance }), RangeError)
  for (const minimumOverlap of [0, 1, 1.5, NaN, Infinity]) assert.throws(() => groupMotionHistories(input, { minimumOverlap }), RangeError)
  for (const proximityWeight of [-1, 4.1, NaN, Infinity]) assert.throws(() => groupMotionHistories(input, { proximityWeight }), RangeError)
  for (const proximityWeight of [0, .5, 4]) assert.equal(groupMotionHistories(input, { proximityWeight }).options.proximityWeight, proximityWeight)
})

test('malformed geometry, identities, frames, observations, and cell ownership are rejected', () => {
  const invalid: ((input: RegionalTracks) => void)[] = [
    input => { input.width = 0 }, input => { input.height = NaN }, input => { input.frameCount = 1 },
    input => { input.cellSize = .5 }, input => { input.groups[1].id = input.groups[0].id },
    input => { input.groups[0].id = -1 }, input => { input.frames[0].frame = input.frameCount - 1 },
    input => { input.frames[1].frame = 0 }, input => { input.frames[0].observations[0].id = 900 },
    input => { input.frames[0].observations.push(input.frames[0].observations[0]) },
    input => { input.frames[0].observations[0].dx = NaN }, input => { input.frames[0].observations[0].dy = Infinity },
    input => { input.frames[0].observations[0].spread = -1 }, input => { input.frames[0].observations[0].cells = [] },
    input => { input.frames[0].observations[0].cells.push(0) }, input => { input.frames[0].observations[1].cells = [0] },
    input => { input.frames[0].observations[0].cells = [100] }, input => { input.frames[0].observations[0].cells = [.5] },
  ]
  for (const modify of invalid) {
    const input = scene([Array(4).fill(0), Array(4).fill(.1)])
    modify(input); assert.throws(() => groupMotionHistories(input), RangeError)
  }
})
