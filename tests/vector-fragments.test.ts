import assert from 'node:assert/strict'
import test from 'node:test'
import type { FrameVectorGroups } from '../src/vector-frame-groups.ts'
import type { FrameVectorIdentities } from '../src/vector-identities.ts'
import { mergeFrameVectorFragments } from '../src/vector-fragments.ts'
import { completeFrameVectorSupport, type FrameVectorSupport } from '../src/vector-support.ts'

type Grid = number[][]
const grid = (columns = 11, rows = 11): Grid => Array.from({ length: rows }, (_, y) =>
  Array.from({ length: columns }, (_, x) => x === 0 || y === 0 || x === columns - 1 || y === rows - 1 ? 0 : 1))
const paint = (input: Grid, id: number, x: number, y: number, width = 1, height = 1) => {
  for (let j = y; j < y + height; j++) for (let i = x; i < x + width; i++) input[j][i] = id
  return input
}

function headFragment(): Grid {
  const raw = grid(13, 13)
  for (const [x, y] of [[5, 4], [6, 4], [4, 5], [5, 5]]) raw[y][x] = 2
  for (const [x, y] of [[4, 3], [7, 3], [3, 4]]) raw[y][x] = 0
  for (const [x, y] of [[5, 3], [6, 3], [4, 4], [7, 4], [3, 5]]) raw[y][x] = -1
  return raw
}

function largePartial(columns = 15, rows = 13, width = 3): Grid {
  const raw = paint(grid(columns, rows), 2, 5, 5, width, 2)
  raw[5][5 + width] = 0
  return raw
}

const partialCells = (columns = 15, width = 3) =>
  Array.from({ length: 2 }, (_, y) => Array.from({ length: width }, (_, x) => (5 + y) * columns + 5 + x)).flat()

function expandedEnclosure(width = 6, height = 4) {
  const columns = width + 9, rows = height + 12
  const host = paint(grid(columns, rows).map(row => row.map(() => 0)), 1, 3, 3, width + 3, height + 6)
  const current = paint(structuredClone(host), 2, 4, 5, width, height)
  current[4][3] = 0
  const cells = Array.from({ length: height }, (_, y) =>
    Array.from({ length: width }, (_, x) => (5 + y) * columns + 4 + x)).flat()
  const absent = structuredClone(host)
  for (const cell of cells) absent[Math.floor(cell / columns)][cell % columns] = -1
  return { columns, rows, host, current, absent, cells }
}

function clippedFragment(partial = false, width = 1, height = 4) {
  const columns = 15, rows = 15
  const host = grid(columns, rows).map(row => row.map(() => 1)); host[0][0] = 0
  const current = paint(structuredClone(host), 2, columns - width, 5, width, height)
  if (partial) { current[5 + height][columns - 1] = 0; current[5 + height][columns - 2] = 0 }
  const cells = Array.from({ length: height }, (_, y) =>
    Array.from({ length: width }, (_, x) => (5 + y) * columns + columns - width + x)).flat()
  return { columns, host, current, cells }
}

function associatedFragment() {
  const host = grid(15, 13), current = largePartial(), donor = paint(structuredClone(host), 2, 5, 5, 2)
  const empty = host.map(row => row.map(() => 0)), cells = partialCells()
  return { host, current, donor, empty, cells }
}

function compatibleFixture(inputs: Grid[]) {
  const input = fixture(inputs)
  for (const frame of input.groups.frames) for (const group of frame.observations) {
    group.dx = group.id === 0 ? 0 : group.id === 1 ? 1 : 1.2
    group.dy = 0
  }
  return input
}

function fixture(inputs: Grid[]) {
  const rows = inputs[0].length, columns = inputs[0][0].length
  const groups: FrameVectorGroups = {
    width: columns * 8, height: rows * 8, frameCount: inputs.length + 1, cellSize: 8,
    options: { tolerance: .75, splitSubtleMotion: true, splitDistantRegions: true, proximityGap: 4 },
    frames: inputs.map((input, frame) => {
      assert.equal(input.length, rows); assert(input.every(row => row.length === columns))
      const labels = Int32Array.from(input.flat()), confidence = Uint8Array.from(labels, id => id < 0 ? 0 : 2)
      const observations = [...new Set(labels)].filter(id => id >= 0).sort((a, b) => a - b).map(id => {
        const cells = [...labels.keys()].filter(cell => labels[cell] === id)
        return { id, motionId: id, cells, dx: id, dy: -id, strongCells: cells.length }
      })
      return { frame, labels, confidence, observations }
    }),
  }
  const tracks = new Map<number, FrameVectorIdentities['tracks'][number]>()
  const identities: FrameVectorIdentities = {
    width: groups.width, height: groups.height, cellSize: groups.cellSize, frameCount: groups.frameCount,
    options: { maxGap: 24, matchRadius: 3 },
    frames: groups.frames.map(frame => ({ frame: frame.frame, dormantTrackIds: [], observations: frame.observations.map(group => {
      const trackId = group.id === 0 ? 0 : group.id + 20, previous = tracks.get(trackId)
      const previousFrame = previous?.lastFrame ?? null
      if (previous) { previous.lastFrame = frame.frame; previous.observations++ }
      else tracks.set(trackId, { id: trackId, firstFrame: frame.frame, lastFrame: frame.frame, observations: 1 })
      return { groupId: group.id, trackId, previousFrame, score: previousFrame === null ? null : 1 }
    }) })),
    tracks: [],
  }
  identities.tracks = [...tracks.values()].sort((a, b) => a.id - b.id)
  const support = completeFrameVectorSupport(groups, { fillEdges: false, fillHoles: false })
  return { groups, support, identities }
}

function infer(support: FrameVectorSupport, frame: number, cell: number, id: number) {
  const output = support.frames[frame]
  assert.equal(output.labels[cell], -1)
  output.labels[cell] = id; output.provenance[cell] = 2
  output.counts.unknown--; output.counts.holes++
  output.observations.find(group => group.id === id)!.holeCells.push(cell)
}

function check(input: ReturnType<typeof fixture>, options: Parameters<typeof mergeFrameVectorFragments>[3] = {}) {
  const before = structuredClone(input)
  const result = mergeFrameVectorFragments(input.groups, input.support, input.identities, options)
  assert.deepEqual(input, before, 'Fragment display assignment must preserve every source payload')
  assert.deepEqual(result, mergeFrameVectorFragments(input.groups, input.support, input.identities, options))
  assert.equal(result.frames.length, input.groups.frames.length)
  for (const [index, frame] of result.frames.entries()) {
    const source = input.support.frames[index], map = new Map(input.identities.frames[index].observations.map(item => [item.groupId, item.trackId]))
    const changed = new Set<number>()
    assert.equal(frame.frame, index); assert.equal(frame.trackLabels.length, source.labels.length)
    assert.equal(frame.merged.length, source.labels.length)
    for (const merge of frame.merges) {
      assert(merge.cells.length > 0); assert(merge.measuredCells.length > 0)
      assert.notEqual(merge.fromGroupId, 0); assert.notEqual(merge.toGroupId, 0)
      assert.equal(merge.fromTrackId, map.get(merge.fromGroupId)); assert.equal(merge.toTrackId, map.get(merge.toGroupId))
      for (const cell of merge.cells) {
        assert(!changed.has(cell), 'A cell cannot be merged twice')
        changed.add(cell)
        assert.equal(source.labels[cell], merge.fromGroupId)
        assert.equal(frame.trackLabels[cell], merge.toTrackId)
      }
      for (const cell of merge.measuredCells) {
        assert.equal(input.groups.frames[index].labels[cell], merge.fromGroupId)
        assert(merge.cells.includes(cell))
      }
    }
    for (const [cell, label] of source.labels.entries()) {
      assert.equal(frame.merged[cell], changed.has(cell) ? 1 : 0)
      if (!changed.has(cell)) assert.equal(frame.trackLabels[cell], label < 0 ? -1 : map.get(label))
    }
  }
  return result
}

test('an enclosed transient singleton takes the host display identity without changing measurements', () => {
  const input = fixture([paint(grid(), 2, 5, 5), grid()])
  input.groups.frames[0].confidence[60] = 1
  input.groups.frames[0].observations.find(group => group.id === 2)!.strongCells = 0
  const result = check(input), merge = result.frames[0].merges[0]
  assert.equal(result.frames[0].merges.length, 1)
  assert.deepEqual(merge.cells, [60]); assert.equal(merge.reason, 'enclosed')
  assert.equal(merge.fromTrackId, 22); assert.equal(merge.toTrackId, 21); assert.equal(merge.runLength, 1)
})

test('strict measured enclosure permits a larger drawing fragment within the bounded cap', () => {
  const result = check(fixture([paint(grid(15, 15), 2, 5, 5, 4, 3), grid(15, 15)]))
  assert.equal(result.frames[0].merges.length, 1)
  assert.equal(result.frames[0].merges[0].measuredCells.length, 12)
  assert.equal(result.frames[0].merges[0].reason, 'enclosed')
  assert.equal(check(fixture([paint(grid(19, 19), 2, 5, 5, 7, 3), grid(19, 19)])).frames[0].merges.length, 0)
})

test('larger enclosure needs nearly complete cardinal contact, not only a favorable unique perimeter', () => {
  const raw = paint(grid(15, 15), 2, 5, 5, 4, 3)
  raw[4][5] = -1; raw[8][8] = -1
  assert.equal(check(fixture([raw, grid(15, 15)])).frames[0].merges.length, 0)
  const diagonalGaps = paint(grid(15, 15), 2, 5, 5, 4, 3)
  diagonalGaps[4][4] = -1; diagonalGaps[8][9] = -1
  assert.equal(check(fixture([diagonalGaps, grid(15, 15)])).frames[0].merges[0].reason, 'enclosed')
})

test('a partially enclosed singleton may merge while unknown and background neighbors remain unchanged', () => {
  const raw = paint(grid(), 2, 5, 5)
  raw[4][5] = -1; raw[4][6] = 0
  const result = check(fixture([raw, grid()])), merge = result.frames[0].merges[0]
  assert.equal(merge.reason, 'partial'); assert.equal(merge.toGroupId, 1)
  assert.equal(result.frames[0].trackLabels[4 * 11 + 5], -1)
  assert.equal(result.frames[0].trackLabels[4 * 11 + 6], 0)
})

test('partial enclosure needs a clear host margin over measured dominant support', () => {
  const shapes = [
    { cells: [[5, 3], [5, 4], [5, 5], [5, 6], [5, 7]], boundary: 16, background: 7 },
    { cells: [[5, 3], [4, 4], [5, 4], [5, 5]], boundary: 14, background: 5 },
  ]
  for (const shape of shapes) {
    const raw = grid(13, 13), boundary = new Set<number>()
    for (const [x, y] of shape.cells) raw[y][x] = 2
    for (const [x, y] of shape.cells) for (let j = y - 1; j <= y + 1; j++) for (let i = x - 1; i <= x + 1; i++) {
      if (raw[j][i] !== 2) boundary.add(j * 13 + i)
    }
    assert.equal(boundary.size, shape.boundary)
    const rightSide = [...boundary].sort((a, b) => b % 13 - a % 13 || a - b).slice(0, shape.background)
    for (const cell of rightSide) raw[Math.floor(cell / 13)][cell % 13] = 0
    assert.equal([...boundary].filter(cell => raw[Math.floor(cell / 13)][cell % 13] === 1).length, 9)
    assert.equal(check(fixture([raw, grid(13, 13)])).frames[0].merges.length, 0,
      `Nine host neighbors against ${shape.background} dominant neighbors remain a contested parallax boundary`)
  }
})

test('a small partial fragment with a clear host majority may retain a quarter dominant boundary', () => {
  const raw = paint(grid(), 2, 5, 5)
  raw[4][6] = 0; raw[6][6] = 0
  const merge = check(fixture([raw, grid()])).frames[0].merges[0]
  assert.equal(merge.reason, 'partial'); assert.equal(merge.toGroupId, 1)
  assert.deepEqual(merge.cells, [60])
})

test('a four-cell head cap can merge with six host, three dominant and five unknown boundary cells', () => {
  const input = fixture([headFragment(), grid(13, 13)])
  for (const [id, dx, dy] of [[0, -1.464976, -.000918], [1, -1.567703, .080572], [2, -1.109880, .650382]]) {
    Object.assign(input.groups.frames[0].observations.find(group => group.id === id)!, { dx, dy })
  }
  const result = check(input), merge = result.frames[0].merges[0]
  assert.equal(result.frames[0].merges.length, 1)
  assert.equal(merge.reason, 'partial'); assert.equal(merge.toGroupId, 1)
  assert.deepEqual(merge.measuredCells, [57, 58, 69, 70])
})

test('unknown neighbors abstain only while at least half the partial boundary is measured', () => {
  const exactlyHalf = headFragment()
  exactlyHalf[3][4] = -1; exactlyHalf[3][7] = -1
  assert.equal(check(fixture([exactlyHalf, grid(13, 13)])).frames[0].merges.length, 1,
    'Six host and one dominant neighbor provide exactly seven of fourteen measured boundary cells')
  const mostlyUnknown = structuredClone(exactlyHalf); mostlyUnknown[5][7] = -1
  assert.equal(check(fixture([mostlyUnknown, grid(13, 13)])).frames[0].merges.length, 0,
    'A five-to-one ownership margin cannot replace the missing eight of fourteen boundary witnesses')
})

test('abstaining unknown neighbors never relax the two-to-one host margin over dominant support', () => {
  const raw = headFragment(); raw[5][3] = 0
  assert.equal(check(fixture([raw, grid(13, 13)])).frames[0].merges.length, 0,
    'Six host and four dominant neighbors are measured but remain an ambiguous boundary')
})

test('weak partial support cannot absorb a stationary occluder into clearly different host motion', () => {
  const raw = paint(grid(13, 13), 2, 5, 5, 2, 2)
  for (const [x, y] of [[4, 4], [5, 4], [6, 4], [7, 4], [4, 7], [7, 7]]) raw[y][x] = -1
  raw[5][7] = 0; raw[6][7] = 0
  const input = fixture([raw, grid(13, 13)])
  for (const [id, dx, dy] of [[0, .023973, -.005184], [1, .127956, 1.385148], [2, .005730, -.012650]]) {
    Object.assign(input.groups.frames[0].observations.find(group => group.id === id)!, { dx, dy })
  }
  assert.equal(check(input).frames[0].merges.length, 0,
    'Four host, two dominant and six unknown neighbors cannot override the independent stationary motion')
})

test('motion safeguards on newly admitted weak support do not alter established strong partial or enclosed merges', () => {
  for (const partial of [false, true]) {
    const raw = paint(grid(), 2, 5, 5)
    if (partial) { raw[4][6] = 0; raw[6][6] = 0 }
    const input = fixture([raw, grid()])
    for (const group of input.groups.frames[0].observations) {
      group.dx = 0; group.dy = group.id === 1 ? 1.4 : 0
    }
    const merge = check(input).frames[0].merges[0]
    assert.equal(merge.reason, partial ? 'partial' : 'enclosed')
    assert.deepEqual(merge.cells, [60])
  }
})

test('larger partial fragments need bilateral raw host witnesses rather than a raised static cap', () => {
  const input = fixture([grid(15, 13), largePartial(), grid(15, 13)])
  const result = check(input), merge = result.frames[1].merges[0]
  assert.equal(merge.reason, 'temporal'); assert.deepEqual(merge.measuredCells, partialCells())
  assert.equal(merge.temporal?.length, 1)
  assert.equal(merge.temporal![0].mode, 'bracketed')
  assert.deepEqual(merge.temporal![0].witnesses.map(witness => witness.frame), [0, 2])
  assert.deepEqual(merge.temporal![0].commonCells, partialCells())
})

test('a newly born host and fragment can use two of the next three measured observations', () => {
  const weak = grid(15, 13)
  for (const cell of partialCells()) weak[Math.floor(cell / 15)][cell % 15] = -1
  const result = check(fixture([largePartial(), weak, grid(15, 13), grid(15, 13)])), merge = result.frames[0].merges[0]
  assert.equal(merge.reason, 'temporal'); assert.equal(merge.temporal![0].mode, 'birth')
  assert.deepEqual(merge.temporal![0].witnesses.map(witness => witness.frame), [2, 3])
  assert.deepEqual(merge.temporal![0].commonCells, partialCells())
})

test('two separate seventy-five-percent witnesses must agree on the same current cells', () => {
  const before = grid(15, 13), after = grid(15, 13), cells = partialCells(15, 4)
  for (const cell of cells.slice(0, 2)) before[Math.floor(cell / 15)][cell % 15] = -1
  for (const cell of cells.slice(-2)) after[Math.floor(cell / 15)][cell % 15] = -1
  assert.equal(check(fixture([before, largePartial(15, 13, 4), after])).frames[1].merges.length, 0)
})

test('mixed-confidence host labels are not temporal measured witnesses', () => {
  const input = fixture([grid(15, 13), largePartial(), grid(15, 13)])
  for (const cell of partialCells().slice(0, 2)) input.groups.frames[0].confidence[cell] = 1
  input.groups.frames[0].observations.find(group => group.id === 1)!.strongCells -= 2
  assert.equal(check(input).frames[1].merges.length, 0)
})

test('completed donor support cannot stand in for original raw temporal witnesses', () => {
  const donor = () => {
    const raw = grid(15, 13)
    for (const cell of partialCells()) raw[Math.floor(cell / 15)][cell % 15] = -1
    return raw
  }
  const input = fixture([donor(), largePartial(), donor()])
  for (const frame of [0, 2]) for (const cell of partialCells()) infer(input.support, frame, cell, 1)
  assert.equal(check(input).frames[1].merges.length, 0)
})

test('a foreign foreground track invalidates a donor despite enough remaining host overlap', () => {
  const before = grid(15, 13); before[5][5] = 3
  assert.equal(check(fixture([before, largePartial(), grid(15, 13)])).frames[1].merges.length, 0)
})

test('the same child track in an earlier held drawing is not mistaken for an unrelated foreground owner', () => {
  const before = grid(15, 13); before[5][5] = 2
  const held = grid(15, 13).map(row => row.map(() => 0))
  const result = check(fixture([before, held, largePartial(), grid(15, 13)])), merge = result.frames[2].merges[0]
  assert.equal(merge.reason, 'temporal')
  assert.equal(merge.temporal![0].commonCells.length, 5)
  assert(!merge.temporal![0].commonCells.includes(5 * 15 + 5))
})

test('temporal support sums every intervening camera step through a reversal', () => {
  const empty = () => grid(25, 13).map(row => row.map(() => 0))
  const host = (x: number, child = false) => {
    const raw = paint(empty(), 1, x, 3, 7, 7)
    if (child) { paint(raw, 2, x + 2, 5, 3, 2); raw[5][x + 5] = 0 }
    return raw
  }
  const input = fixture([host(2), empty(), host(8, true), empty(), host(2)])
  for (const [frame, dx] of [32, 16, -24, -24, 0].entries()) {
    Object.assign(input.groups.frames[frame].observations.find(group => group.id === 0)!, { dx, dy: 0 })
  }
  const merge = check(input).frames[2].merges[0]
  assert.equal(merge.reason, 'temporal'); assert.equal(merge.temporal![0].commonCells.length, 6)
  assert.deepEqual(merge.temporal![0].witnesses.map(witness => witness.frame), [0, 4])
  const missing = fixture([host(2), empty().map(row => row.map(() => -1)), host(8, true), empty(), host(2)])
  for (const [frame, dx] of [32, 16, -24, -24, 0].entries()) {
    const dominant = missing.groups.frames[frame].observations.find(group => group.id === 0)
    if (dominant) Object.assign(dominant, { dx, dy: 0 })
  }
  assert.equal(check(missing).frames[2].merges.length, 0, 'An unmeasured camera interval cannot supply a guessed alignment')
})

test('a donor projecting any candidate cell offscreen is rejected even when the remaining fraction is sufficient', () => {
  const before = grid(15, 13).map(row => row.map(() => 1)); before[0][14] = 0
  const input = fixture([before, largePartial(15, 13, 4), grid(15, 13)])
  Object.assign(input.groups.frames[0].observations.find(group => group.id === 0)!, { dx: 48, dy: 0 })
  assert.equal(check(input).frames[1].merges.length, 0)
})

test('temporal witnesses cannot search past the nearest three active host observations', () => {
  const invalid = () => {
    const raw = grid(15, 13)
    for (const cell of partialCells()) raw[Math.floor(cell / 15)][cell % 15] = -1
    return raw
  }
  const input = fixture([grid(15, 13), invalid(), invalid(), invalid(), largePartial(), grid(15, 13)])
  assert.equal(check(input).frames[4].merges.length, 0)
})

test('raw temporal evidence is bounded to twelve pairs including its endpoints', () => {
  for (const gap of [12, 13]) {
    const input = fixture([grid(15, 13), ...Array.from({ length: gap - 1 }, () => grid(15, 13).map(row => row.map(() => 0))),
      largePartial(), grid(15, 13)])
    assert.equal(check(input).frames[gap].merges.length, gap === 12 ? 1 : 0)
  }
})

test('one-sided evidence is not a birth exception for an older host or older child', () => {
  const past = grid(15, 13)
  for (const cell of partialCells()) past[Math.floor(cell / 15)][cell % 15] = -1
  assert.equal(check(fixture([past, largePartial(), grid(15, 13), grid(15, 13)])).frames[1].merges.length, 0)
  const olderChild = grid(15, 13).map(row => row.map(() => 0)); olderChild[2][2] = 2
  const input = fixture([olderChild, largePartial(), grid(15, 13), grid(15, 13)])
  assert.equal(check(input, { maxRun: 2 }).frames[1].merges.length, 0)
})

test('all new temporal merges reject dominant-compatible independent motion even with strong current contact', () => {
  const input = fixture([grid(15, 13), largePartial(), grid(15, 13)])
  for (const group of input.groups.frames[1].observations) { group.dx = 0; group.dy = group.id === 1 ? 1.4 : 0 }
  assert.equal(check(input).frames[1].merges.length, 0)
})

test('new temporal candidates cannot block an already accepted static host assignment', () => {
  const backdrop = () => grid(21, 15).map(row => row.map(id => id === 1 ? 3 : id))
  const previous = paint(backdrop(), 1, 4, 4, 3, 3)
  const current = paint(backdrop(), 1, 4, 4, 3, 3)
  paint(current, 2, 5, 5); paint(current, 1, 12, 5, 3, 2); current[5][15] = 0
  const result = check(fixture([previous, backdrop(), current, backdrop()]))
  const merges = result.frames[2].merges
  assert.equal(merges.length, 1); assert.equal(merges[0].reason, 'enclosed')
  assert.equal(merges[0].fromGroupId, 2); assert.equal(merges[0].toGroupId, 1)
  assert.equal(result.frames[2].trackLabels[5 * 21 + 12], 21)
})

test('expanded near-enclosure accepts coherent raw bilateral support with a host between two and four times larger', () => {
  const { host, current, cells } = expandedEnclosure()
  const input = compatibleFixture([host, current, host]), frame = input.groups.frames[1]
  const hostArea = frame.observations.find(group => group.id === 1)!.cells.length
  assert(hostArea >= cells.length * 2 && hostArea < cells.length * 4)
  const merge = check(input).frames[1].merges[0]
  assert.equal(merge.reason, 'temporal'); assert.deepEqual(merge.measuredCells, cells)
  assert.equal(merge.temporal![0].mode, 'bracketed')
  assert.deepEqual(merge.temporal![0].witnesses.map(witness => witness.frame), [0, 2])
})

test('expanded strong enclosure can corroborate an ongoing host from two raw observations on either side', () => {
  const { host, current, absent, cells } = expandedEnclosure()
  for (const [frames, index, witnesses] of [
    [[absent, current, host, host], 1, [2, 3]],
    [[host, host, current, absent], 2, [0, 1]],
  ] as [Grid[], number, number[]][]) {
    const merge = check(compatibleFixture(frames)).frames[index].merges[0]
    assert.equal(merge.reason, 'temporal'); assert.deepEqual(merge.measuredCells, cells)
    assert.equal(merge.temporal![0].mode, 'enclosure')
    assert.deepEqual(merge.temporal![0].witnesses.map(witness => witness.frame), witnesses)
    assert.deepEqual(merge.temporal![0].commonCells, cells)
  }
})

test('expanded enclosure prefers bilateral evidence over closer one-sided witnesses', () => {
  const { host, current, absent } = expandedEnclosure()
  const input = compatibleFixture([host, absent, absent, current, host, host])
  const merge = check(input).frames[3].merges[0]
  assert.equal(merge.temporal![0].mode, 'bracketed')
  assert.deepEqual(merge.temporal![0].witnesses.map(witness => witness.frame), [0, 4])
})

test('expanded enclosure cannot absorb independently moving actors despite complete raw donor overlap', () => {
  const { host, current } = expandedEnclosure()
  const input = compatibleFixture([host, current, host])
  input.groups.frames[1].observations.find(group => group.id === 2)!.dx = 3
  assert.equal(check(input).frames[1].merges.length, 0)
})

test('expanded enclosure requires every original child cell to have coherent motion', () => {
  const { host, current, cells } = expandedEnclosure()
  const input = compatibleFixture([host, current, host])
  input.groups.frames[1].confidence[cells[0]] = 1
  input.groups.frames[1].observations.find(group => group.id === 2)!.strongCells--
  assert.equal(check(input).frames[1].merges.length, 0)
})

test('expanded enclosure rejects cardinal dominant contact and insufficient measured enclosure', () => {
  const { host, current } = expandedEnclosure()
  const cardinalDominant = structuredClone(current); cardinalDominant[4][4] = 0
  const weakCardinal = structuredClone(current); paint(weakCardinal, -1, 4, 4, 3)
  const weakPerimeter = structuredClone(current)
  for (const [x, y] of [[10, 4], [3, 9], [10, 9], [4, 4], [5, 4]]) weakPerimeter[y][x] = -1
  for (const candidate of [cardinalDominant, weakCardinal, weakPerimeter]) {
    assert.equal(check(compatibleFixture([host, candidate, host])).frames[1].merges.length, 0)
  }
})

test('expanded enclosure retains an absolute eight-times-maxCells bound', () => {
  for (const [width, height, accepted] of [[10, 4, true], [7, 6, false]] as const) {
    const { columns, rows, cells } = expandedEnclosure(width, height)
    const host = grid(columns, rows), current = paint(structuredClone(host), 2, 4, 5, width, height)
    current[4][3] = 0
    const result = check(compatibleFixture([host, current, host])).frames[1]
    assert.equal(result.merges.length, Number(accepted), `Fragment size ${cells.length}`)
  }
})

test('expanded enclosure requires the current raw host to be at least twice its size', () => {
  const { host, current, cells, columns } = expandedEnclosure()
  const adjacent = new Set<number>()
  for (const cell of cells) for (let y = -1; y <= 1; y++) for (let x = -1; x <= 1; x++) adjacent.add(cell + y * columns + x)
  for (const hostSize of [cells.length * 2, cells.length * 2 - 1]) {
    const candidate = structuredClone(current)
    let count = candidate.flat().filter(id => id === 1).length
    for (let cell = 0; cell < candidate.length * columns && count > hostSize; cell++) {
      if (candidate[Math.floor(cell / columns)][cell % columns] !== 1 || adjacent.has(cell)) continue
      candidate[Math.floor(cell / columns)][cell % columns] = 0; count--
    }
    assert.equal(count, hostSize)
    assert.equal(check(compatibleFixture([host, candidate, host])).frames[1].merges.length, Number(hostSize >= cells.length * 2))
  }
})

test('expanded enclosure still needs two independent raw donor observations', () => {
  const { host, current, absent } = expandedEnclosure()
  assert.equal(check(compatibleFixture([absent, current, host])).frames[1].merges.length, 0)
})

test('expanded same-side witnesses must share seventy-five percent of the same current cells', () => {
  const { host, current, absent, cells, columns } = expandedEnclosure()
  const first = structuredClone(host), second = structuredClone(host)
  for (const cell of cells.slice(0, 6)) first[Math.floor(cell / columns)][cell % columns] = -1
  for (const cell of cells.slice(-6)) second[Math.floor(cell / columns)][cell % columns] = -1
  assert.equal(check(compatibleFixture([absent, current, first, second])).frames[1].merges.length, 0)
})

test('expanded enclosure does not introduce a same-side exception for weakly enclosed original-sized fragments', () => {
  const { host, current, absent } = expandedEnclosure(3, 2)
  current[4][4] = 0; current[4][5] = -1; current[4][6] = -1
  assert.equal(check(compatibleFixture([absent, current, host, host])).frames[1].merges.length, 0)
})

test('strict enclosure can close at one clipped edge using only the visible measured boundary', () => {
  for (const [width, height] of [[1, 1], [3, 4]]) {
    const { host, current, cells } = clippedFragment(false, width, height)
    const merge = check(compatibleFixture([current, host])).frames[0].merges[0]
    assert.equal(merge.reason, 'clipped'); assert.equal(merge.temporal, undefined)
    assert.deepEqual(merge.measuredCells, cells); assert.equal(merge.toGroupId, 1)
  }
})

test('clipped strict enclosure treats each image edge symmetrically', () => {
  const { host, current } = clippedFragment(false, 1, 1)
  const transpose = (raw: Grid) => raw[0].map((_, x) => raw.map(row => row[x]))
  for (const transform of [
    (raw: Grid) => structuredClone(raw),
    (raw: Grid) => raw.map(row => row.slice().reverse()),
    transpose,
    (raw: Grid) => transpose(raw).reverse(),
  ]) {
    const merge = check(compatibleFixture([transform(current), transform(host)])).frames[0].merges[0]
    assert.equal(merge.reason, 'clipped'); assert.equal(merge.measuredCells.length, 1)
  }
})

test('clipped strict enclosure neither invents outside votes nor accepts a corner', () => {
  const { host, current, columns } = clippedFragment(false, 1, 1)
  const unknown = structuredClone(current)
  unknown[4][columns - 1] = -1; unknown[6][columns - 1] = -1
  assert.equal(check(compatibleFixture([unknown, host])).frames[0].merges.length, 0,
    'The clipped right edge cannot replace missing top and bottom measured contacts')
  const corner = paint(structuredClone(host), 2, columns - 1, 0)
  assert.equal(check(compatibleFixture([corner, host])).frames[0].merges.length, 0)
})

test('clipped strict enclosure still requires coherent compatible motion and a unique observed host', () => {
  const { host, current, cells, columns } = clippedFragment(false, 1, 1)
  const weak = compatibleFixture([current, host]); weak.groups.frames[0].confidence[cells[0]] = 1
  weak.groups.frames[0].observations.find(group => group.id === 2)!.strongCells--
  assert.equal(check(weak).frames[0].merges.length, 0)
  const independent = compatibleFixture([current, host])
  independent.groups.frames[0].observations.find(group => group.id === 2)!.dx = 3
  assert.equal(check(independent).frames[0].merges.length, 0)
  const thirdOwner = structuredClone(current); thirdOwner[4][columns - 2] = 3
  assert.equal(check(compatibleFixture([thirdOwner, host])).frames[0].merges.length, 0)
})

test('clipped enclosure retains its observed-run and host-history restrictions', () => {
  const { host, current } = clippedFragment(false, 1, 1)
  assert.equal(check(compatibleFixture([current])).frames[0].merges.length, 0)
  const sustained = check(compatibleFixture([current, structuredClone(current), host]))
  assert(sustained.frames.every(frame => frame.merges.length === 0))
  assert.equal(check(compatibleFixture([current, host]), { enabled: false }).frames[0].merges.length, 0)
})

test('clipped enclosure retains the twenty-cell cap and four-times-host area requirement', () => {
  const tooLarge = clippedFragment(false, 3, 7)
  assert.equal(check(compatibleFixture([tooLarge.current, tooLarge.host])).frames[0].merges.length, 0)
  const { host, current, cells, columns } = clippedFragment(false, 3, 4)
  const adjacent = new Set<number>()
  for (const cell of cells) for (let y = -1; y <= 1; y++) for (let x = -1; x <= 1; x++) {
    if (cell % columns + x >= 0 && cell % columns + x < columns) adjacent.add(cell + y * columns + x)
  }
  for (const size of [cells.length * 4, cells.length * 4 - 1]) {
    const candidate = structuredClone(current)
    let area = candidate.flat().filter(id => id === 1).length
    for (let cell = 0; cell < candidate.length * columns && area > size; cell++) {
      if (candidate[Math.floor(cell / columns)][cell % columns] !== 1 || adjacent.has(cell)) continue
      candidate[Math.floor(cell / columns)][cell % columns] = 0; area--
    }
    assert.equal(area, size)
    assert.equal(check(compatibleFixture([candidate, host])).frames[0].merges.length, Number(size >= cells.length * 4))
  }
})

test('clipped partial support requires two raw observations even for a four-cell fragment', () => {
  const { host, current, cells } = clippedFragment(true)
  const oneWitness = check(compatibleFixture([host, current]))
  assert.equal(oneWitness.frames[1].merges.length, 0)
  const merge = check(compatibleFixture([host, current, host, host])).frames[1].merges[0]
  assert.equal(merge.reason, 'temporal'); assert.deepEqual(merge.measuredCells, cells)
  assert.equal(merge.temporal![0].mode, 'attachment')
  assert.deepEqual(merge.temporal![0].witnesses.map(witness => witness.frame), [0, 2])
})

test('clipped partial support permits bounded same-side attachment from original coherent donors', () => {
  const { host, current, cells, columns } = clippedFragment(true)
  const absent = structuredClone(host)
  for (const cell of cells) absent[Math.floor(cell / columns)][cell % columns] = -1
  for (const [frames, index, witnesses] of [
    [[absent, current, host, host], 1, [2, 3]],
    [[host, host, current, absent], 2, [0, 1]],
  ] as [Grid[], number, number[]][]) {
    const merge = check(compatibleFixture(frames)).frames[index].merges[0]
    assert.equal(merge.temporal![0].mode, 'attachment')
    assert.deepEqual(merge.temporal![0].witnesses.map(witness => witness.frame), witnesses)
    assert.deepEqual(merge.temporal![0].commonCells, cells)
  }
})

test('clipped partial support cannot substitute unknowns or a one-sided contact for measured enclosure', () => {
  const { host, current, columns } = clippedFragment(true, 1, 1)
  current[4][columns - 1] = -1; current[4][columns - 2] = -1
  assert.equal(check(compatibleFixture([host, current, host, host])).frames[1].merges.length, 0)
})

test('strong medium enclosure can attach to an ongoing host using two same-side raw witnesses', () => {
  const current = largePartial(), host = grid(15, 13), absent = structuredClone(host), cells = partialCells()
  for (const cell of cells) absent[Math.floor(cell / 15)][cell % 15] = -1
  for (const [frames, index, witnesses] of [
    [[absent, current, host, host], 1, [2, 3]],
    [[host, host, current, absent], 2, [0, 1]],
  ] as [Grid[], number, number[]][]) {
    const merge = check(compatibleFixture(frames)).frames[index].merges[0]
    assert.equal(merge.reason, 'temporal'); assert.deepEqual(merge.measuredCells, cells)
    assert.equal(merge.temporal![0].mode, 'attachment')
    assert.deepEqual(merge.temporal![0].witnesses.map(witness => witness.frame), witnesses)
  }
})

test('medium attachment never relaxes coherence motion or two independent raw witnesses', () => {
  const current = largePartial(), host = grid(15, 13), absent = structuredClone(host), cells = partialCells()
  for (const cell of cells) absent[Math.floor(cell / 15)][cell % 15] = -1
  assert.equal(check(compatibleFixture([absent, current, host])).frames[1].merges.length, 0)
  const weak = compatibleFixture([absent, current, host, host]); weak.groups.frames[1].confidence[cells[0]] = 1
  weak.groups.frames[1].observations.find(group => group.id === 2)!.strongCells--
  assert.equal(check(weak).frames[1].merges.length, 0)
  const independent = compatibleFixture([absent, current, host, host])
  independent.groups.frames[1].observations.find(group => group.id === 2)!.dx = 3
  assert.equal(check(independent).frames[1].merges.length, 0)
  const foreign = structuredClone(host); foreign[5][5] = 3
  assert.equal(check(compatibleFixture([absent, current, foreign, foreign])).frames[1].merges.length, 0)
})

test('medium attachment needs both a three-quarters host perimeter and four-fifths cardinal contact', () => {
  const host = grid(15, 13), cells = partialCells(15, 4), absent = structuredClone(host)
  for (const cell of cells) absent[Math.floor(cell / 15)][cell % 15] = -1
  const weakCardinal = largePartial(15, 13, 4)
  weakCardinal[4][5] = -1; weakCardinal[4][6] = -1
  const weakBoundary = largePartial(15, 13, 4)
  for (const [x, y] of [[4, 4], [9, 4], [4, 7], [9, 7]]) weakBoundary[y][x] = -1
  for (const candidate of [weakCardinal, weakBoundary]) {
    assert.equal(check(compatibleFixture([absent, candidate, host, host])).frames[1].merges.length, 0)
  }
})

test('same-side attachment still requires a common three-quarters of the identical current cells', () => {
  const current = largePartial(15, 13, 4), host = grid(15, 13), absent = structuredClone(host), cells = partialCells(15, 4)
  for (const cell of cells) absent[Math.floor(cell / 15)][cell % 15] = -1
  const first = structuredClone(host), second = structuredClone(host)
  for (const cell of cells.slice(0, 2)) first[Math.floor(cell / 15)][cell % 15] = -1
  for (const cell of cells.slice(-2)) second[Math.floor(cell / 15)][cell % 15] = -1
  assert.equal(check(compatibleFixture([absent, current, first, second])).frames[1].merges.length, 0)
})

test('association records raw enclosed donor components separately from direct host pixels', () => {
  const { donor, empty, current, cells } = associatedFragment()
  const result = check(compatibleFixture([donor, empty, current, empty, donor])), merge = result.frames[2].merges[0]
  assert.equal(merge.reason, 'temporal'); assert.deepEqual(merge.measuredCells, cells)
  const proof = merge.temporal![0]
  assert.equal(proof.mode, 'association'); assert.deepEqual(proof.commonCells, cells)
  assert.deepEqual(proof.witnesses.map(witness => witness.frame), [0, 4])
  for (const witness of proof.witnesses) {
    assert.deepEqual(witness.cells, cells)
    assert.deepEqual(witness.hostCells, cells.filter(cell => ![80, 81].includes(cell)))
    assert.deepEqual(witness.enclosed, [{ groupId: 2, hostGroupId: 1, cells: [80, 81], currentCells: [80, 81] }])
  }
})

test('association requires a past and future observation rather than two same-side enclosures', () => {
  const { host, donor, empty, current, cells } = associatedFragment(), absent = structuredClone(host)
  for (const cell of cells) absent[Math.floor(cell / 15)][cell % 15] = -1
  assert.equal(check(compatibleFixture([absent, empty, current, empty, donor, empty, donor])).frames[2].merges.length, 0)
  assert.equal(check(compatibleFixture([donor, empty, donor, empty, current, empty, absent])).frames[4].merges.length, 0)
})

test('a donor that only becomes enclosed after another merge is not association evidence', () => {
  const { donor, empty, current } = associatedFragment()
  donor[5][4] = 0
  const result = check(compatibleFixture([donor, empty, current, empty, donor]))
  assert.equal(result.frames[0].merges[0].reason, 'partial')
  assert.equal(result.frames[4].merges[0].reason, 'partial')
  assert.equal(result.frames[2].merges.length, 0,
    'Earlier and later inferred memberships cannot turn an originally partial component into strict raw donor enclosure')
})

test('completed donor holes never substitute for missing raw association enclosure', () => {
  const { donor, empty, current } = associatedFragment()
  donor[4][5] = -1; donor[4][6] = -1
  const input = compatibleFixture([donor, empty, current, empty, donor])
  for (const frame of [0, 4]) for (const cell of [65, 66]) infer(input.support, frame, cell, 1)
  assert.equal(check(input).frames[2].merges.length, 0)
})

test('association rejects an entire donor component with weak or independently moving cells', () => {
  const { donor, empty, current } = associatedFragment()
  const weak = compatibleFixture([donor, empty, current, empty, donor])
  weak.groups.frames[0].confidence[80] = 1
  weak.groups.frames[0].observations.find(group => group.id === 2)!.strongCells--
  assert.equal(check(weak).frames[2].merges.length, 0)
  const independent = compatibleFixture([donor, empty, current, empty, donor])
  independent.groups.frames[0].observations.find(group => group.id === 2)!.dx = 3
  assert.equal(check(independent).frames[2].merges.length, 0)
})

test('association refuses donor motion that agrees with the dominant layer against its apparent host', () => {
  const { donor, empty, current } = associatedFragment()
  const input = compatibleFixture([donor, empty, current, empty, donor])
  input.groups.frames[0].observations.find(group => group.id === 2)!.dx = .3
  assert.equal(check(input).frames[2].merges.length, 0,
    'A child-host velocity gap below tolerance cannot overrule stronger independent dominant-layer agreement')
})

test('association tests the full raw donor component rather than only its projected subset', () => {
  const { donor, empty, current } = associatedFragment()
  paint(donor, 2, 5, 3, 7, 3)
  assert.equal(check(compatibleFixture([donor, empty, current, empty, donor])).frames[2].merges.length, 0,
    'The twenty-one-cell connected raw donor exceeds the bounded association component size')
  const { donor: split } = associatedFragment()
  split[4][4] = 2; split[3][3] = 2; split[2][2] = 2; split[1][1] = 2; split[0][0] = 2
  split[0][14] = 0
  assert.equal(check(compatibleFixture([split, empty, current, empty, split])).frames[2].merges.length, 0,
    'A diagonal connection to the image edge makes the entire original eight-connected donor ineligible')
})

test('association rejects third owners both on a donor boundary and inside the projected footprint', () => {
  const { donor, empty, current } = associatedFragment()
  for (const [x, y] of [[4, 5], [7, 5]]) {
    const foreign = structuredClone(donor); foreign[y][x] = 3
    assert.equal(check(compatibleFixture([foreign, empty, current, empty, foreign])).frames[2].merges.length, 0)
  }
})

test('association donor enclosure requires the original host to be four times larger and the child run to be short', () => {
  const { host, donor, empty, current, cells } = associatedFragment()
  const sustained = compatibleFixture([donor, structuredClone(donor), empty, empty, current, empty, donor])
  assert.equal(check(sustained).frames[4].merges.length, 0)
  const adjacent = new Set<number>()
  for (const cell of cells) for (let y = -1; y <= 1; y++) for (let x = -1; x <= 1; x++) adjacent.add(cell + y * 15 + x)
  for (const size of [cells.length * 4, cells.length * 4 - 1]) {
    const smallHost = paint(structuredClone(host), 2, 5, 5, 3, 2)
    let area = smallHost.flat().filter(id => id === 1).length
    for (let cell = 0; cell < smallHost.length * 15 && area > size; cell++) {
      if (smallHost[Math.floor(cell / 15)][cell % 15] !== 1 || adjacent.has(cell)) continue
      smallHost[Math.floor(cell / 15)][cell % 15] = -1; area--
    }
    assert.equal(area, size)
    assert.equal(check(compatibleFixture([smallHost, empty, current, empty, smallHost])).frames[2].merges.length,
      Number(size >= cells.length * 4))
  }
})

test('association cannot count weak direct host cells toward the current shared coverage', () => {
  const { donor, empty, current, cells } = associatedFragment()
  const input = compatibleFixture([donor, empty, current, empty, donor])
  for (const frame of [0, 4]) {
    for (const cell of cells.filter(cell => ![80, 81].includes(cell))) input.groups.frames[frame].confidence[cell] = 1
    input.groups.frames[frame].observations.find(group => group.id === 1)!.strongCells -= 4
  }
  assert.equal(check(input).frames[2].merges.length, 0)
})

test('association witnesses must corroborate the same three-quarters of the current component', () => {
  const { host, donor, empty } = associatedFragment(), current = paint(structuredClone(host), 2, 5, 5, 3, 4)
  current[5][8] = 0
  const before = structuredClone(donor), after = structuredClone(donor)
  paint(before, -1, 5, 7, 3); paint(after, -1, 5, 8, 3)
  assert.equal(check(compatibleFixture([before, empty, current, empty, after])).frames[2].merges.length, 0,
    'Each raw donor supports nine of twelve cells, but their common support only contains six')
})

test('expanded candidates cannot retarget a host of an already accepted spatial merge', () => {
  const backdrop = () => grid(29, 19).map(row => row.map(id => id === 1 ? 3 : id))
  const donor = paint(backdrop(), 1, 3, 4, 3, 3)
  const current = paint(structuredClone(donor), 2, 4, 5)
  paint(current, 1, 15, 6, 6, 4); current[5][14] = 0
  const result = check(compatibleFixture([donor, current, donor]), { maxRun: 3 }).frames[1]
  assert.equal(result.merges.length, 1)
  assert.equal(result.merges[0].fromGroupId, 2); assert.equal(result.merges[0].toGroupId, 1)
  assert.equal(result.merges[0].reason, 'enclosed')
  assert.equal(result.trackLabels[6 * 29 + 15], 21)
})

test('expanded candidates cannot use an already accepted temporal source as their host', () => {
  const backdrop = () => grid(31, 20).map(row => row.map(id => id === 1 ? 3 : id))
  const donor = paint(backdrop(), 1, 16, 4, 9, 10)
  const current = paint(structuredClone(donor), 2, 17, 6, 6, 4)
  current[5][16] = 0
  paint(current, 1, 4, 5, 3, 2); current[5][7] = 0
  const result = check(compatibleFixture([donor, current, donor]), { maxRun: 3 }).frames[1]
  assert.equal(result.merges.length, 1)
  assert.equal(result.merges[0].fromGroupId, 1); assert.equal(result.merges[0].toGroupId, 3)
  assert.equal(result.merges[0].reason, 'temporal')
  assert.equal(result.trackLabels[6 * 31 + 17], 22)
})

test('partial fragments above maxCells are not hidden by the larger strict-enclosure cap', () => {
  const raw = paint(grid(15, 15), 2, 5, 5, 3, 2)
  paint(raw, -1, 5, 4, 3)
  assert.equal(check(fixture([raw, grid(15, 15)])).frames[0].merges.length, 0)
})

test('foreground islands surrounded by dominant support never merge into group zero', () => {
  const raw = grid().map(row => row.map(() => 0))
  paint(raw, 2, 5, 5)
  assert.equal(check(fixture([raw, raw.map(row => row.map(() => 0))])).frames[0].merges.length, 0)
  const dominantIsland = paint(grid(), 0, 5, 5)
  assert.equal(check(fixture([dominantIsland, grid()])).frames[0].merges.length, 0)
})

test('ambiguous foreground boundaries do not pick the globally larger nearby layer', () => {
  const raw = paint(grid(), 2, 5, 5)
  paint(raw, 3, 6, 4, 3, 3)
  assert.equal(check(fixture([raw, grid()])).frames[0].merges.length, 0)
})

test('diagonal or one-sided contact is not partial enclosure', () => {
  const raw = grid().map(row => row.map(() => -1))
  paint(raw, 1, 1, 1, 3, 8); paint(raw, 2, 4, 5)
  const next = structuredClone(raw); next[5][4] = -1
  assert.equal(check(fixture([raw, next])).frames[0].merges.length, 0)
})

test('a clipped entering component with incompatible motion stays separate despite its surrounding foreground host', () => {
  const raw = grid().map(row => row.map(() => 1))
  paint(raw, 2, 0, 5)
  const next = raw.map(row => row.map(() => 1))
  assert.equal(check(fixture([raw, next])).frames[0].merges.length, 0)
})

test('a host must be at least four times larger than the proposed measured fragment', () => {
  const raw = grid().map(row => row.map(() => -1))
  paint(raw, 2, 5, 5); paint(raw, 1, 4, 5); paint(raw, 1, 5, 6); paint(raw, 1, 4, 6)
  const next = structuredClone(raw); next[5][5] = -1
  assert.equal(check(fixture([raw, next])).frames[0].merges.length, 0)
})

test('a one-observation host does not provide temporal evidence for absorption', () => {
  assert.equal(check(fixture([paint(grid(), 2, 5, 5)])).frames[0].merges.length, 0)
})

test('consecutive observations protect sustained independent motion, including the first frame of the run', () => {
  const raw = paint(grid(), 2, 5, 5)
  const input = fixture([raw, structuredClone(raw), grid()])
  assert(check(input).frames.every(frame => frame.merges.length === 0))
  const allowed = check(input, { maxRun: 2 })
  assert.equal(allowed.frames[0].merges[0].runLength, 2)
  assert.equal(allowed.frames[1].merges[0].runLength, 2)
})

test('a rogue may recur on threes without its total observation count blocking the repair', () => {
  const raw = paint(grid(), 2, 5, 5)
  const result = check(fixture([raw, grid(), grid(), structuredClone(raw)]))
  assert.equal(result.frames[0].merges.length, 1); assert.equal(result.frames[3].merges.length, 1)
  assert.equal(result.frames[0].merges[0].runLength, 1); assert.equal(result.frames[3].merges[0].runLength, 1)
})

test('remote components sharing one local identity keep their original display assignment', () => {
  const raw = paint(grid(19, 15), 2, 5, 5)
  paint(raw, 2, 12, 4, 5, 5)
  const result = check(fixture([raw, grid(19, 15)]))
  assert.equal(result.frames[0].merges.length, 1)
  assert.deepEqual(result.frames[0].merges[0].measuredCells, [5 * 19 + 5])
  assert.equal(result.frames[0].trackLabels[4 * 19 + 12], 22)
})

test('frozen proposals cannot create an A-to-B-to-C absorption chain', () => {
  const background = () => grid(19, 15).map(row => row.map(id => id === 1 ? 3 : id))
  const raw = paint(background(), 1, 4, 4, 3, 3)
  paint(raw, 2, 5, 5); paint(raw, 1, 12, 5)
  const recurringHost = paint(background(), 1, 4, 4, 3, 3)
  const result = check(fixture([raw, background(), recurringHost]))
  assert.equal(result.frames[0].trackLabels[5 * 19 + 5], 22, 'A cannot join B while another B component is absorbed into C')
  assert.equal(result.frames[0].trackLabels[5 * 19 + 12], 23)
  assert.equal(result.frames[0].merges.length, 1)
})

test('inferred enclosure cannot replace absent measured neighboring support', () => {
  const raw = paint(grid(), 2, 5, 5)
  for (let y = 4; y <= 6; y++) for (let x = 4; x <= 6; x++) if (x !== 5 || y !== 5) raw[y][x] = -1
  const input = fixture([raw, grid()])
  for (let y = 4; y <= 6; y++) for (let x = 4; x <= 6; x++) if (x !== 5 || y !== 5) infer(input.support, 0, y * 11 + x, 1)
  assert.equal(check(input).frames[0].merges.length, 0)
})

test('bounded same-owner completed attachments follow the measured component', () => {
  const raw = paint(grid(), 2, 5, 5); raw[5][6] = -1
  const input = fixture([raw, grid()]); infer(input.support, 0, 5 * 11 + 6, 2)
  const merge = check(input).frames[0].merges[0]
  assert.deepEqual(merge.measuredCells, [60]); assert.deepEqual(merge.cells, [60, 61])
})

test('a large inferred attachment cannot magnify one measured rogue into an unbounded merge', () => {
  const raw = paint(grid(15, 11), 2, 5, 5); paint(raw, -1, 6, 5, 4)
  const input = fixture([raw, grid(15, 11)])
  for (let x = 6; x <= 9; x++) infer(input.support, 0, 5 * 15 + x, 2)
  assert.equal(check(input).frames[0].merges.length, 0)
})

test('completed bridges between measured anchors proposing different hosts are left intact', () => {
  const raw = grid(15, 11)
  paint(raw, 3, 8, 1, 6, 9); paint(raw, 2, 4, 5); paint(raw, 2, 10, 5)
  paint(raw, -1, 5, 5, 5)
  const input = fixture([raw, grid(15, 11).map(row => row.map((id, x) => id === 1 && x >= 8 ? 3 : id))])
  for (let x = 5; x <= 9; x++) infer(input.support, 0, 5 * 15 + x, 2)
  assert.equal(check(input).frames[0].merges.length, 0)
})

test('disabling fragments preserves exact mapped support including unknown cells', () => {
  const raw = paint(grid(), 2, 5, 5); raw[2][2] = -1
  const result = check(fixture([raw, grid()]), { enabled: false })
  assert(result.frames.every(frame => frame.merges.length === 0))
})

test('sparse local IDs and reordered observations do not change fragment decisions', () => {
  const input = fixture([paint(grid(), 2, 5, 5), grid()])
  const remap = (id: number) => id === 1 ? 47 : id === 2 ? 103 : id
  for (const frame of input.groups.frames) {
    frame.labels = Int32Array.from(frame.labels, remap)
    for (const group of frame.observations) { group.id = remap(group.id); group.motionId = group.id }
  }
  for (const frame of input.support.frames) {
    frame.labels = Int32Array.from(frame.labels, remap)
    for (const group of frame.observations) group.id = remap(group.id)
  }
  for (const frame of input.identities.frames) for (const group of frame.observations) group.groupId = remap(group.groupId)
  const expected = check(input)
  for (const frame of input.groups.frames) { frame.observations.reverse(); for (const group of frame.observations) group.cells.reverse() }
  for (const frame of input.support.frames) frame.observations.reverse()
  for (const frame of input.identities.frames) frame.observations.reverse()
  input.identities.tracks.reverse()
  assert.deepEqual(check(input), expected)
  assert.equal(expected.frames[0].merges[0].toGroupId, 47)
})

test('invalid options and incompatible payload geometry or identity mappings are rejected', () => {
  for (const maxCells of [0, 17, .5, NaN, Infinity]) assert.throws(() => check(fixture([grid(), grid()]), { maxCells }))
  for (const maxRun of [0, 5, .5, NaN, Infinity]) assert.throws(() => check(fixture([grid(), grid()]), { maxRun }))
  assert.throws(() => check(fixture([grid(), grid()]), { enabled: 1 as unknown as boolean }))
  const mismatch = fixture([grid(), grid()]); mismatch.support.width++
  assert.throws(() => check(mismatch))
  const missing = fixture([paint(grid(), 2, 5, 5), grid()]); missing.identities.frames[0].observations.pop()
  assert.throws(() => check(missing))
  const duplicated = fixture([grid(), grid()]); duplicated.identities.frames[0].observations[1].trackId = 0
  assert.throws(() => check(duplicated))
  for (const tolerance of [0, -1, NaN, Infinity]) {
    const input = fixture([grid(), grid()]); input.groups.options.tolerance = tolerance
    assert.throws(() => check(input))
  }
  for (const value of [NaN, Infinity, -Infinity]) for (const coordinate of ['dx', 'dy'] as const) {
    const input = fixture([grid(), grid()]); input.groups.frames[0].observations[0][coordinate] = value
    assert.throws(() => check(input))
  }
})
