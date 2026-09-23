import assert from 'node:assert/strict'
import test from 'node:test'
import { motionComparisonEvidence } from '../src/motion-evidence.ts'
import { groupMotionHistories } from '../src/motion-groups.ts'
import { finishRegionalTiming, type RegionalAnalysis, type RegionalTracks } from '../src/regions.ts'
import type { DrawingEvent } from '../src/regional-types.ts'

function fixture(histories: (number | null)[][]): RegionalTracks {
  const count = Math.max(...histories.map(h => h.length))
  return { width: histories.length * 8, height: 8, frameCount: count + 1, cellSize: 8, tracks: [],
    groups: histories.map((_, id) => ({ id, trackIds: [] })),
    frames: Array.from({ length: count }, (_, frame) => ({ frame,
      observations: histories.flatMap((h, id) => h[frame] == null ? [] : [{ id, cells: [id], dx: h[frame]!, dy: 0, spread: 0 }]),
    })) }
}
function timing(tracks: RegionalTracks, statuses: DrawingEvent['status'][][]): RegionalAnalysis {
  return finishRegionalTiming(tracks.frames.map(frame => ({ frame: frame.frame,
    observations: frame.observations.map(observation => ({ ...observation,
      event: { status: statuses[observation.id][frame.frame], compared: 64, changed: 0,
        changedFraction: 0, error: 0, noise: 0, reason: 'test-event' },
    })),
  })), tracks.groups.map(g => g.id))
}

test('raw motion veto remains a veto even when both regions report a redraw', () => {
  const tracks = fixture([[0, 0, 0, 0, 0], [0, 0, 1, 0, 0]])
  const history = groupMotionHistories(tracks), events = timing(tracks,
    [['held', 'held', 'changed', 'held', 'held'], ['held', 'held', 'changed', 'held', 'held']])
  const originals = structuredClone({ tracks, history, events })
  const evidence = motionComparisonEvidence(tracks, history, events)
  assert.equal(evidence.pairCount, 1)
  assert.deepEqual(evidence.comparisons[0], { a: 0, b: 1, familyA: 0, familyB: 1, error: .2, maximum: 1, tolerance: .75,
    samples: tracks.frames.map(({ frame }) => ({ frame, dxA: 0, dyA: 0, dxB: frame === 2 ? 1 : 0, dyB: 0,
      error: frame === 2 ? 1 : 0, veto: frame === 2,
      eventA: frame === 2 ? 'changed' : 'held', eventB: frame === 2 ? 'changed' : 'held' })),
  })
  assert.deepEqual({ tracks, history, events }, originals)
})

test('a genuine one-frame motion disagreement stays visible without redraw evidence', () => {
  const tracks = fixture([[0, 0, 0, 0], [0, 1, 0, 0]])
  const history = groupMotionHistories(tracks), events = timing(tracks, [Array(4).fill('held'), Array(4).fill('held')])
  const row = motionComparisonEvidence(tracks, history, events).comparisons[0]
  assert.equal(row.samples[1].veto, true)
  assert.equal(row.samples[1].eventA, 'held')
  assert.equal(row.samples[1].eventB, 'held')
})

test('missing motion pairs and appearance observations are not synthesized', () => {
  const tracks = fixture([[0, 0, 0, 0, 0], [0, null, 1, 0, 0]])
  const history = groupMotionHistories(tracks)
  const absent = motionComparisonEvidence(tracks, history).comparisons[0]
  assert.deepEqual(absent.samples.map(s => s.frame), [0, 2, 3, 4])
  assert(absent.samples.every(s => s.eventA === null && s.eventB === null))
  const events = timing(tracks, [Array(5).fill('held'), Array(5).fill('unknown')])
  events.frames = events.frames.filter(f => f.frame !== 2)
  const partial = motionComparisonEvidence(tracks, history, events).comparisons[0]
  assert.equal(partial.samples[0].eventB, 'unknown')
  assert.equal(partial.samples[1].eventB, null)
})

test('same-cadence independent regions never become one family through this diagnostic', () => {
  const tracks = fixture([Array(6).fill(0), [0, 1, 0, 0, 1, 0]])
  const history = groupMotionHistories(tracks)
  const events = timing(tracks, Array(2).fill(['held', 'changed', 'held', 'held', 'changed', 'held']))
  const row = motionComparisonEvidence(tracks, history, events).comparisons[0]
  assert.notEqual(row.familyA, row.familyB)
  assert.deepEqual(row.samples.filter(s => s.veto).map(s => s.frame), [1, 4])
})

test('eight-row pages and ordering are deterministic and only raw veto pairs appear', () => {
  const tracks = fixture(Array.from({ length: 6 }, (_, i) => Array(4).fill(i)))
  const history = groupMotionHistories(tracks)
  const one = motionComparisonEvidence(tracks, history), two = motionComparisonEvidence(tracks, history, undefined, 1)
  assert.equal(one.pairCount, 15)
  assert.equal(one.comparisons.length, 8)
  assert.equal(two.comparisons.length, 7)
  assert.deepEqual(one.comparisons.slice(0, 5).map(p => [p.a, p.b]), [[0, 1], [1, 2], [2, 3], [3, 4], [4, 5]])
  history.comparisons.reverse(); tracks.frames.reverse()
  assert.deepEqual(motionComparisonEvidence(tracks, history), one)
  for (const page of [-1, .5, 2, NaN, Infinity]) assert.throws(() => motionComparisonEvidence(tracks, history, undefined, page), RangeError)
  assert.throws(() => motionComparisonEvidence({ ...tracks, width: 1 }, history), /geometry/)
  const compatible = fixture([Array(4).fill(0), Array(4).fill(.1)])
  assert.deepEqual(motionComparisonEvidence(compatible, groupMotionHistories(compatible)), { pairCount: 0, comparisons: [] })
})
