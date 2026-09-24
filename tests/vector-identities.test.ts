import assert from 'node:assert/strict'
import test from 'node:test'
import type { FrameVectorGroups } from '../src/vector-frame-groups.ts'
import { trackFrameVectorIdentities } from '../src/vector-identities.ts'
import { completeFrameVectorSupport } from '../src/vector-support.ts'

type Item = { id: number; x: number; y: number; width?: number; height?: number; dx?: number; dy?: number; weak?: boolean }
type Frame = { items: Item[]; camera?: [number, number] }

function fixture(frames: Frame[], columns = 32, rows = 12): FrameVectorGroups {
  return {
    width: columns * 8, height: rows * 8, cellSize: 8, frameCount: frames.length + 1,
    options: { tolerance: .75, splitSubtleMotion: true, splitDistantRegions: true, proximityGap: 4 },
    frames: frames.map((spec, frame) => {
      const labels = new Int32Array(columns * rows), confidence = new Uint8Array(labels.length).fill(2)
      for (const item of spec.items) {
        assert(item.id > 0)
        for (let y = item.y; y < item.y + (item.height ?? 2); y++) for (let x = item.x; x < item.x + (item.width ?? 2); x++) {
          assert(x >= 0 && x < columns && y >= 0 && y < rows)
          const cell = y * columns + x
          assert.equal(labels[cell], 0)
          labels[cell] = item.id; confidence[cell] = item.weak ? 1 : 2
        }
      }
      const observations = [...new Set(labels)].sort((a, b) => a - b).map(id => {
        const item = spec.items.find(item => item.id === id), cells = [...labels.keys()].filter(index => labels[index] === id)
        return { id, motionId: id, cells, dx: id === 0 ? spec.camera?.[0] ?? 0 : item?.dx ?? 0,
          dy: id === 0 ? spec.camera?.[1] ?? 0 : item?.dy ?? 0, strongCells: cells.filter(index => confidence[index] === 2).length }
      })
      return { frame, labels, confidence, observations }
    }),
  }
}

function check(input: FrameVectorGroups, options: Parameters<typeof trackFrameVectorIdentities>[1] = {}) {
  const before = structuredClone(input), support = completeFrameVectorSupport(input)
  const result = trackFrameVectorIdentities(input, options)
  assert.deepEqual(input, before, 'Tracking cannot change measured labels, cells, velocities or confidence')
  assert.deepEqual(completeFrameVectorSupport(input), support, 'Identity association must not change completed support')
  assert.deepEqual(result, trackFrameVectorIdentities(input, options), 'The same sequence must produce deterministic identities')
  assert.equal(result.frames.length, input.frames.length)
  for (const [index, frame] of result.frames.entries()) {
    assert.equal(frame.frame, index)
    assert.deepEqual(frame.observations.map(group => group.groupId).sort((a, b) => a - b),
      input.frames[index].observations.map(group => group.id).sort((a, b) => a - b))
    assert.equal(new Set(frame.observations.map(group => group.trackId)).size, frame.observations.length,
      'One frame cannot assign two local groups to the same track')
    for (const group of frame.observations) {
      assert(Number.isSafeInteger(group.trackId) && group.trackId >= 0)
      if (group.groupId === 0) assert.equal(group.trackId, 0, 'The dominant group keeps its existing identity')
      else assert.notEqual(group.trackId, 0)
      assert(group.previousFrame === null || Number.isSafeInteger(group.previousFrame) && group.previousFrame < index)
      assert(group.score === null || Number.isFinite(group.score))
      assert(!frame.dormantTrackIds.includes(group.trackId), 'A visible track cannot also be dormant')
    }
    assert(!frame.dormantTrackIds.includes(0), 'Held foreground cannot steal the pinned dominant identity')
  }
  return result
}

function observation(result: ReturnType<typeof trackFrameVectorIdentities>, frame: number, groupId: number) {
  const match = result.frames[frame].observations.find(group => group.groupId === groupId)
  assert(match, `Missing frame ${frame}, group ${groupId}`)
  return match
}

test('tracking leaves measurements and completion unchanged and pins the dominant identity', () => {
  const input = fixture([{ items: [{ id: 8, x: 3, y: 3, weak: true }] }, { items: [] }])
  const result = check(input)
  const actor = observation(result, 0, 8)
  assert.equal(actor.previousFrame, null); assert.equal(actor.score, null)
  assert(result.frames[1].dormantTrackIds.includes(actor.trackId))
  assert.equal(result.frames[1].observations.length, 1, 'A hold does not fabricate foreground masks or observations')
})

test('on-2s and on-3s drawings recover the same identity after background-only holds', () => {
  const input = fixture([
    { items: [{ id: 1, x: 3, y: 3 }] }, { items: [] },
    { items: [{ id: 9, x: 3, y: 3 }] }, { items: [] }, { items: [] },
    { items: [{ id: 4, x: 3, y: 3 }] },
  ])
  const result = check(input), id = observation(result, 0, 1).trackId
  assert.equal(observation(result, 2, 9).trackId, id)
  assert.equal(observation(result, 2, 9).previousFrame, 0)
  assert.equal(observation(result, 5, 4).trackId, id)
  assert.equal(observation(result, 5, 4).previousFrame, 2)
  for (const frame of [1, 3, 4]) assert(result.frames[frame].dormantTrackIds.includes(id))
  const track = result.tracks.find(track => track.id === id)!
  assert.equal(track.firstFrame, 0); assert.equal(track.lastFrame, 5); assert.equal(track.observations, 3)
})

test('dormant footprints follow each camera step through acceleration and reversal', () => {
  const input = fixture([
    { items: [{ id: 3, x: 10, y: 3, dx: 200, dy: 100 }], camera: [-16, 0] },
    { items: [], camera: [-24, 0] }, { items: [], camera: [0, 0] },
    { items: [], camera: [16, 0] }, { items: [], camera: [64, 0] },
    { items: [{ id: 8, x: 15, y: 3, dx: -100, dy: 50 }], camera: [0, 0] },
  ])
  const result = check(input)
  assert.equal(observation(result, 5, 8).trackId, observation(result, 0, 3).trackId,
    'The camera moved +40 pixels; neither stale constant speed nor the redraw vector predicts the return position')
})

test('redraw vector direction and magnitude are not a rigid position extrapolation', () => {
  const input = fixture([
    { items: [{ id: 1, x: 5, y: 3, dx: 96, dy: -64 }] },
    { items: [{ id: 4, x: 5, y: 3, dx: -96, dy: 64 }] },
  ])
  const result = check(input)
  assert.equal(observation(result, 1, 4).trackId, observation(result, 0, 1).trackId)
})

test('distant actors with equal vectors retain separate identities when local IDs swap', () => {
  const input = fixture([
    { items: [{ id: 5, x: 2, y: 3, dx: 1 }, { id: 17, x: 23, y: 3, dx: 1 }] },
    { items: [] },
    { items: [{ id: 17, x: 2, y: 3, dx: 1 }, { id: 5, x: 23, y: 3, dx: 1 }] },
  ])
  const result = check(input), left = observation(result, 0, 5).trackId, right = observation(result, 0, 17).trackId
  assert.notEqual(left, right)
  assert.equal(observation(result, 2, 17).trackId, left)
  assert.equal(observation(result, 2, 5).trackId, right)
})

test('a smaller contained fragment retains its dormant identity after five missing pairs', () => {
  const input = fixture([
    { items: [{ id: 1, x: 2, y: 2, width: 7, height: 7 }, { id: 2, x: 23, y: 3, width: 3, height: 5 }] },
    ...Array.from({ length: 5 }, () => ({ items: [] })),
    { items: [{ id: 2, x: 3, y: 3, width: 2, height: 4 }, { id: 1, x: 23, y: 3, width: 3, height: 5 }] },
  ])
  const result = check(input)
  assert.equal(observation(result, 6, 2).trackId, observation(result, 0, 1).trackId,
    'A 49-cell drawing shrinks to an 8-cell contained detection; intersection-over-union alone must not sever it')
  assert.equal(observation(result, 6, 1).trackId, observation(result, 0, 2).trackId)
})

test('global one-to-one association avoids consuming a track needed by another nearby observation', () => {
  const input = fixture([
    { items: [{ id: 1, x: 4, y: 3, width: 1 }, { id: 2, x: 7, y: 3, width: 1 }] },
    { items: [{ id: 8, x: 5, y: 3, width: 1 }, { id: 9, x: 2, y: 3, width: 1 }] },
  ])
  const result = check(input, { matchRadius: 3 })
  assert.equal(observation(result, 1, 9).trackId, observation(result, 0, 1).trackId)
  assert.equal(observation(result, 1, 8).trackId, observation(result, 0, 2).trackId)
})

test('only one fragment can inherit a prior identity in the same frame', () => {
  const input = fixture([
    { items: [{ id: 5, x: 5, y: 3, width: 4, height: 3 }] },
    { items: [{ id: 7, x: 5, y: 3, width: 2, height: 3 }, { id: 8, x: 8, y: 3, width: 1, height: 3 }] },
  ])
  const result = check(input), previous = observation(result, 0, 5).trackId
  assert.equal(result.frames[1].observations.filter(group => group.trackId === previous).length, 1)
})

test('a distant new object cannot reuse a nearby but nonoverlapping dormant identity', () => {
  const input = fixture([
    { items: [{ id: 1, x: 2, y: 3 }] }, { items: [] },
    { items: [{ id: 1, x: 23, y: 3 }] },
  ])
  const result = check(input)
  assert.notEqual(observation(result, 2, 1).trackId, observation(result, 0, 1).trackId)
})

test('maxGap counts absent pairs rather than the difference between observation frames', () => {
  const make = (missing: number) => fixture([
    { items: [{ id: 3, x: 3, y: 3 }] }, ...Array.from({ length: missing }, () => ({ items: [] })),
    { items: [{ id: 8, x: 3, y: 3 }] },
  ])
  for (const gap of [0, 2, 24]) {
    const within = check(make(gap), { maxGap: gap })
    assert.equal(observation(within, gap + 1, 8).trackId, observation(within, 0, 3).trackId)
    const expired = check(make(gap + 1), { maxGap: gap })
    assert.notEqual(observation(expired, gap + 2, 8).trackId, observation(expired, 0, 3).trackId)
  }
})

test('dormant identities disappear as soon as no future frame can legally reacquire them', () => {
  for (const maxGap of [0, 2]) {
    const input = fixture([
      { items: [{ id: 3, x: 3, y: 3 }] },
      ...Array.from({ length: maxGap + 1 }, () => ({ items: [] })),
      { items: [{ id: 8, x: 3, y: 3 }] },
    ])
    const result = check(input, { maxGap }), id = observation(result, 0, 3).trackId
    for (let frame = 1; frame <= maxGap; frame++) assert(result.frames[frame].dormantTrackIds.includes(id))
    assert(!result.frames[maxGap + 1].dormantTrackIds.includes(id), 'This completed empty pair exceeds the absent-pair budget')
    assert.notEqual(observation(result, maxGap + 2, 8).trackId, id)
    assert.equal(result.tracks.find(track => track.id === id)!.lastFrame, 0, 'Track history remains recorded after expiry')
  }
})

test('sparse local identities and reordered observation arrays do not change association', () => {
  const input = fixture([
    { items: [{ id: 23, x: 2, y: 3 }, { id: 4, x: 20, y: 3 }] },
    { items: [{ id: 8, x: 2, y: 3 }, { id: 19, x: 20, y: 3 }] },
  ])
  const expected = check(input)
  for (const frame of input.frames) {
    frame.observations.reverse()
    for (const group of frame.observations) group.cells.reverse()
  }
  const reordered = check(input)
  assert.deepEqual(reordered, expected)
})

test('zero and fractional match radii are valid and zero does not join displaced regions', () => {
  const input = fixture([
    { items: [{ id: 3, x: 3, y: 3 }] }, { items: [{ id: 8, x: 3, y: 3 }] },
    { items: [{ id: 1, x: 8, y: 3 }] },
  ])
  for (const matchRadius of [0, .5]) {
    const result = check(input, { matchRadius })
    assert.equal(observation(result, 1, 8).trackId, observation(result, 0, 3).trackId)
    assert.notEqual(observation(result, 2, 1).trackId, observation(result, 0, 3).trackId)
  }
})

test('a completely unmeasured pair does not create a dominant or foreground observation', () => {
  const input = fixture([
    { items: [{ id: 3, x: 3, y: 3 }] }, { items: [] }, { items: [{ id: 8, x: 3, y: 3 }] },
  ])
  input.frames[1].labels.fill(-1); input.frames[1].confidence.fill(0); input.frames[1].observations = []
  const result = check(input)
  assert.deepEqual(result.frames[1].observations, [])
  assert.equal(observation(result, 2, 8).trackId, observation(result, 0, 3).trackId)
})

test('identity options reject invalid gap and radius values', () => {
  const input = fixture([{ items: [] }])
  for (const maxGap of [-1, .5, 121, NaN, Infinity]) assert.throws(() => trackFrameVectorIdentities(input, { maxGap }), RangeError)
  for (const matchRadius of [-1, 17, NaN, Infinity]) assert.throws(() => trackFrameVectorIdentities(input, { matchRadius }), RangeError)
})

test('tracking rejects malformed geometry and observations instead of silently inventing identities', () => {
  for (const edit of [
    (input: FrameVectorGroups) => { input.frameCount++ },
    (input: FrameVectorGroups) => { input.frames[0].frame = 1 },
    (input: FrameVectorGroups) => { input.frames[0].labels = new Int32Array(1) },
    (input: FrameVectorGroups) => { input.frames[0].observations.push(input.frames[0].observations[1]) },
    (input: FrameVectorGroups) => { input.frames[0].observations[1].cells.push(input.frames[0].observations[1].cells[0]) },
    (input: FrameVectorGroups) => { input.frames[0].observations[1].dx = NaN },
    (input: FrameVectorGroups) => { input.frames[0].labels[0] = -1 },
    (input: FrameVectorGroups) => { input.frames[0].confidence[0] = 0 },
  ]) {
    const input = fixture([{ items: [{ id: 3, x: 3, y: 3 }] }]); edit(input)
    assert.throws(() => trackFrameVectorIdentities(input), RangeError)
  }
})
