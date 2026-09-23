import assert from 'node:assert/strict'
import test from 'node:test'
import { completeMotionSupport, completeMotionSupportFrames, type MotionCompletionOptions } from '../src/motion-completion.ts'
import type { MotionHistoryGroups } from '../src/motion-groups.ts'
import type { MotionCell } from '../src/regional-types.ts'
import type { RegionalSupportSequence } from '../src/regions.ts'

function scene(lines: string[], trimX = 0, trimY = 0) {
  const columns = lines[0].length, rows = lines.length, cellSize = 8
  assert(lines.every(line => line.length === columns))
  const width = columns * cellSize - trimX, height = rows * cellSize - trimY
  const seeds = new Map<number, number[]>(), cells: MotionCell[] = []
  for (const [y, line] of lines.entries()) for (const [x, char] of [...line].entries()) {
    const index = y * columns + x, measured = /[ABC]/.test(char), blocked = /[XSMU]/.test(char)
    const id = char.charCodeAt(0) - 65
    if (measured) seeds.set(id, [...seeds.get(id) ?? [], index])
    const w = Math.min(cellSize, width - x * cellSize), h = Math.min(cellSize, height - y * cellSize)
    cells.push({ x: x * cellSize, y: y * cellSize, width: w, height: h,
      dx: char === 'U' ? 0 : measured || char === 'X' || char === 'M' ? id : null,
      dy: measured || char === 'X' || char === 'M' || char === 'U' ? 0 : null,
      accepted: measured || blocked ? char === 'S' ? 1 : w * h : 0,
      coverage: measured || blocked ? char === 'S' ? 1 / (w * h) : 1 : 0,
      spread: measured || char === 'X' || char === 'U' ? 0 : char === 'M' ? 9 : null, coherent: measured || char === 'X' || char === 'U' })
  }
  const sequence: RegionalSupportSequence = { width, height, frameCount: 2,
    pairs: [{ frame: 0, flow: { width, height }, grids: [{ cellSize, columns, rows, cells }] }] }
  const families: MotionHistoryGroups = { width, height, frameCount: 2, cellSize,
    options: { tolerance: .75, minimumOverlap: 4, proximityWeight: 0 }, comparisons: [],
    families: [...seeds.keys()].map(id => ({ id, regionIds: [id] })),
    frames: [{ frame: 0, observations: [...seeds].map(([id, cells]) => ({ id, regionIds: [id], cells, dx: id, dy: 0, spread: 0 })) }] }
  return { sequence, families }
}
function finish(lines: string[], options?: MotionCompletionOptions) {
  const { sequence, families } = scene(lines)
  return completeMotionSupport(sequence, families, options).frames[0]
}
function series(layouts: string[][]) {
  const inputs = layouts.map(lines => scene(lines)), first = inputs[0]
  for (const input of inputs) {
    assert.equal(input.sequence.width, first.sequence.width)
    assert.equal(input.sequence.height, first.sequence.height)
  }
  const frameCount = inputs.length + 1
  return {
    sequence: { ...first.sequence, frameCount, pairs: inputs.map((input, frame) => ({ ...input.sequence.pairs[0], frame })) },
    families: { ...first.families, frameCount,
      families: [...new Map(inputs.flatMap(input => input.families.families.map(family => [family.id, family] as const))).values()],
      frames: inputs.map((input, frame) => ({ ...input.families.frames[0], frame })),
    },
  }
}

test('same-family brackets fill bounded holes without altering observed support or motion', () => {
  const input = scene(['AAAAA', 'A...A', 'A...A', 'A...A', 'AAAAA']), before = structuredClone(input)
  const result = completeMotionSupport(input.sequence, input.families)
  assert.deepEqual(result.frames[0].counts, { measured: 16, motion: 0, holes: 9, border: 0, isolated: 0, blocked: 0, unknown: 0 })
  assert.deepEqual(result.frames[0].observations[0].measuredCells, input.families.frames[0].observations[0].cells)
  assert.deepEqual(input, before)
  result.frames[0].observations[0].measuredCells[0] = 999
  assert.deepEqual(input, before)
})

test('distant support cannot fill an unlimited featureless interior', () => {
  const result = finish(['A.......A'], { maxHoleDistance: 3, maxBorderDistance: 0 })
  assert.equal(result.counts.holes, 0)
  assert.equal(result.counts.unknown, 7)
})

test('all four borders and corners reach the actual edge from bounded original seeds', () => {
  const result = finish(['.....', '.AAA.', '.AAA.', '.AAA.', '.....'])
  assert.deepEqual(result.counts, { measured: 9, motion: 0, holes: 0, border: 16, isolated: 0, blocked: 0, unknown: 0 })
  const bounded = finish(['...A...'], { maxHoleDistance: 0, maxBorderDistance: 2 })
  assert.deepEqual(bounded.observations[0].borderCells, [1, 2, 4, 5])
  assert.equal(bounded.counts.unknown, 2)
})

test('partial edge cells remain valid geometry rather than fixed full-size tiles', () => {
  const { sequence, families } = scene(['...', '.A.', '...'], 3, 4)
  const result = completeMotionSupport(sequence, families)
  assert.equal(result.width, 21); assert.equal(result.height, 20)
  assert.deepEqual(result.frames[0].observations[0].borderCells, [0, 1, 2, 3, 5, 6, 7, 8])
  const area = result.frames[0].observations[0].borderCells.reduce((sum, p) => {
    const cell = sequence.pairs[0].grids[0].cells[p]
    return sum + cell.width * cell.height
  }, 0)
  assert.equal(area, result.width * result.height - 64)
})

test('competing families leave a clearance band instead of assigning the nearest family everywhere', () => {
  const result = finish(['.........', 'A.......B', '.........'], { maxBorderDistance: 6, competitorClearance: 2 })
  assert.deepEqual(result.observations.map(o => o.borderCells), [[0, 1, 2, 10, 11, 18, 19, 20], [6, 7, 8, 15, 16, 24, 25, 26]])
  assert.equal(result.counts.holes, 0)
  assert.equal(result.counts.unknown, 9)
  const tie = finish(['A.B'], { competitorClearance: 0 })
  assert.equal(tie.counts.unknown, 1, 'equal distance is ambiguous even with zero extra clearance')
})

test('a farther competing hull does not override uniquely nearer measured support', () => {
  const result = finish(['...B...', '.......', '..A.A..', '.......', '...B...'], { competitorClearance: 0 })
  assert(result.observations.find(o => o.id === 0)!.holeCells.includes(17))
  assert(!result.observations.find(o => o.id === 1)!.holeCells.includes(17))
})

test('border completion uses nearby ownership rather than a distant enclosing bracket', () => {
  const rows = Array.from({ length: 15 }, () => Array<string>(15).fill('.'))
  rows[3][7] = 'A'; rows[1][2] = 'B'; rows[1][12] = 'B'
  for (const maxHoleDistance of [0, 6]) {
    const result = finish(rows.map(row => row.join('')), { maxHoleDistance, maxBorderDistance: 6, competitorClearance: 2 })
    assert(result.observations.find(o => o.id === 0)!.borderCells.includes(22))
  }
})

test('contradictory coherent-unassigned and mixed measurements remain protected competitors', () => {
  for (const blocker of ['X', 'M']) {
    const result = finish([`A..${blocker}..A`], { competitorClearance: 2 })
    assert.deepEqual(result.counts, { measured: 2, motion: 0, holes: 0, border: 0, isolated: 0, blocked: 1, unknown: 4 })
  }
})

test('border paths cannot jump over contradictory unassigned measurements', () => {
  const result = finish(['..X.A'], { competitorClearance: 0 })
  assert(!result.observations[0].borderCells.includes(0))
  assert(!result.observations[0].borderCells.includes(1))
})

test('sparse accepted pixels without a motion estimate remain fillable uncertainty', () => {
  const input = scene(['A..S..A']), before = structuredClone(input)
  const result = completeMotionSupport(input.sequence, input.families).frames[0]
  assert.deepEqual(result.counts, { measured: 2, motion: 0, holes: 5, border: 0, isolated: 0, blocked: 0, unknown: 0 })
  assert(result.observations[0].holeCells.includes(3))
  assert.deepEqual(input, before)
})

test('irregular local hulls fill holes without requiring collinear opposite seeds', () => {
  const result = finish(['.......', '.A.....', '.....A.', '.......', '.......', '..A....', '.......'],
    { maxHoleDistance: 4, maxBorderDistance: 0 })
  assert(result.observations[0].holeCells.includes(24))
  assert(!result.observations[0].holeCells.includes(0))
  const isolated = finish(['.......', '.......', '.......', '...A...', '.......', '.......', '.......'],
    { maxBorderDistance: 0 })
  assert.equal(isolated.counts.holes, 0, 'one seed is not an interior ownership disk')
})

test('nearby compatible unassigned flow needs independent temporal confirmation', () => {
  const input = series(Array.from({ length: 3 }, () => ['A.U....'])), before = structuredClone(input)
  const result = completeMotionSupport(input.sequence, input.families, { maxHoleDistance: 0, maxBorderDistance: 0 })
  for (const frame of result.frames) {
    assert.deepEqual(frame.observations[0].measuredCells, [0])
    assert.deepEqual(frame.observations[0].motionCells, [2])
    assert.deepEqual(frame.counts, { measured: 1, motion: 1, holes: 0, border: 0, isolated: 0, blocked: 0, unknown: 5 })
  }
  assert.deepEqual(input, before)
  const single = finish(['A.U....'], { maxHoleDistance: 0, maxBorderDistance: 0 })
  assert.equal(single.counts.motion, 0)
  assert(!single.observations[0].motionCells.includes(2))
})

test('coherent flags cannot promote cells with no accepted samples or invalid dispersion', () => {
  for (const corrupt of [(cell: MotionCell) => { cell.accepted = 0; cell.coverage = 0 },
    (cell: MotionCell) => { cell.spread = -1 }]) {
    const input = series(Array.from({ length: 3 }, () => ['A.U....']))
    for (const pair of input.sequence.pairs) corrupt(pair.grids[0].cells[2])
    const result = completeMotionSupport(input.sequence, input.families)
    assert(result.frames.every(frame => !frame.observations[0].motionCells.includes(2)))
  }
})

test('equidistant measured families do not claim compatible unassigned flow', () => {
  const input = series(Array.from({ length: 3 }, () => ['A.U.B']))
  const result = completeMotionSupport(input.sequence, input.families, { competitorClearance: 0 })
  for (const frame of result.frames) {
    assert(!frame.observations.some(o => [...o.motionCells, ...o.holeCells, ...o.borderCells].includes(2)))
    assert.deepEqual(frame.observations.map(o => o.measuredCells), [[0], [4]])
  }
})

test('compatible unassigned cells still respect nearby contradictory motion clearance', () => {
  const input = series(Array.from({ length: 3 }, () => ['AUX..']))
  const result = completeMotionSupport(input.sequence, input.families)
  for (const frame of result.frames) {
    assert(!frame.observations[0].motionCells.includes(1), 'matching motion is not permission to swallow adjacent competing evidence')
    assert(![...frame.observations[0].holeCells, ...frame.observations[0].borderCells].includes(1))
  }
})

test('a held-redraw cycle cannot alternate an unassigned character into background support', () => {
  const input = series([['A.U...'], ['A.U...'], ['A.X...'], ['A.U...'], ['A.U...']])
  const result = completeMotionSupport(input.sequence, input.families)
  for (const frame of result.frames) {
    assert(!frame.observations.some(o => [...o.motionCells, ...o.holeCells, ...o.borderCells].includes(2)),
      `frame ${frame.frame} must retain the nearby redraw contradiction`)
    assert.deepEqual(frame.observations[0].measuredCells, [0])
  }
})

test('temporal confirmation and veto follow transported positions instead of fixed cells', () => {
  for (const redraw of [false, true]) {
    const input = series([['.A.U.....'], ['..A.U....'], [redraw ? '...A.X...' : '...A.U...']])
    for (const pair of input.sequence.pairs) for (const cell of pair.grids[0].cells) if (cell.dx === 0) cell.dx = 8
    for (const frame of input.families.frames) frame.observations[0].dx = 8
    const result = completeMotionSupport(input.sequence, input.families)
    for (const frame of result.frames) {
      assert.equal(frame.observations[0].motionCells.includes(frame.frame + 3), !redraw)
      if (redraw) assert(![...frame.observations[0].holeCells, ...frame.observations[0].borderCells].includes(frame.frame + 3))
    }
  }
})

test('future entering foreground vetoes geometric border extension over its position', () => {
  const input = series([['A....'], ['A...B'], ['A...B']])
  const result = completeMotionSupport(input.sequence, input.families)
  assert(!result.frames[0].observations[0].borderCells.includes(4))
  assert.deepEqual(result.frames[1].observations.find(o => o.id === 1)!.measuredCells, [4])
})

test('an absent target family does not hide another observed owner at the transported position', () => {
  const input = series([['A....'], ['....B'], ['....B']])
  const result = completeMotionSupport(input.sequence, input.families)
  assert(!result.frames[0].observations[0].borderCells.includes(4))
  assert.deepEqual(result.frames[1].observations.find(o => o.id === 1)!.measuredCells, [4])
})

test('matched motion is traversable but cannot restart the original-seed growth radius', () => {
  const input = series(Array.from({ length: 3 }, () => ['A.U........']))
  const result = completeMotionSupport(input.sequence, input.families,
    { maxHoleDistance: 0, maxBorderDistance: 3, competitorClearance: 0 })
  for (const frame of result.frames) {
    assert.deepEqual(frame.observations[0].motionCells, [2])
    assert.deepEqual(frame.observations[0].borderCells, [1, 3])
    assert.equal(frame.counts.unknown, 7)
  }
})

test('a diagonal blocked corner cannot be crossed by inferred support', () => {
  const result = finish(['AX.', 'X..', '...'], { competitorClearance: 0 })
  assert.deepEqual(result.observations[0].holeCells, [])
  assert.deepEqual(result.observations[0].borderCells, [])
  assert.equal(result.counts.blocked, 2)
})

test('incremental completion preserves full-scene temporal context and matches the collected result', () => {
  const input = series(Array.from({ length: 3 }, () => ['A.U....']))
  const expected = completeMotionSupport(input.sequence, input.families)
  assert.deepEqual([...completeMotionSupportFrames(input.sequence, input.families)], expected.frames)
  assert(expected.frames.every(frame => frame.observations[0].motionCells.includes(2)))
})

test('completion categories partition support exactly without changing measured cells', () => {
  const input = series(Array.from({ length: 3 }, () => ['AU......B', '.S...X...', 'A.......B']))
  const before = structuredClone(input), result = completeMotionSupport(input.sequence, input.families)
  for (const frame of result.frames) {
    const cells = frame.observations.flatMap(o => [...o.measuredCells, ...o.motionCells, ...o.holeCells, ...o.borderCells, ...o.isolatedCells])
    assert.equal(new Set(cells).size, cells.length)
    for (const observation of frame.observations) {
      assert.deepEqual(observation.measuredCells,
        input.families.frames[frame.frame].observations.find(o => o.id === observation.id)!.cells)
    }
    assert.equal(cells.length, frame.counts.measured + frame.counts.motion + frame.counts.holes + frame.counts.border + frame.counts.isolated)
    assert.equal(cells.length + frame.counts.blocked + frame.counts.unknown, result.columns * result.rows)
    assert(Object.values(frame.counts).every(count => Number.isSafeInteger(count) && count >= 0))
  }
  assert.deepEqual(input, before)
  input.sequence.pairs.reverse(); input.families.frames.reverse(); input.families.families.reverse()
  for (const frame of input.families.frames) {
    frame.observations.reverse()
    for (const observation of frame.observations) observation.cells.reverse()
  }
  assert.deepEqual(completeMotionSupport(input.sequence, input.families), result)
})

test('newly inferred holes never become seeds for another wave', () => {
  const result = finish(['.......', '.A.A...', '.......'], { maxHoleDistance: 1, maxBorderDistance: 0 })
  assert.deepEqual(result.observations[0].holeCells, [9])
  assert.equal(result.counts.border, 0)
  assert.equal(result.counts.unknown, 18)
})

test('diagonal brackets work without wrapping rows across the frame boundary', () => {
  assert.deepEqual(finish(['A..', '...', '..A'], { maxBorderDistance: 0 }).observations[0].holeCells, [4])
  assert.equal(finish(['..A', '...', 'A..'], { maxHoleDistance: 0, maxBorderDistance: 0 }).counts.holes, 0)
})

test('each completion path can be disabled without disabling the other', () => {
  const lines = ['.....', '.AAA.', '.A.A.', '.AAA.', '.....']
  assert.equal(finish(lines, { maxHoleDistance: 0 }).counts.holes, 0)
  assert.equal(finish(lines, { maxBorderDistance: 0 }).counts.border, 0)
  assert.equal(finish(lines, { maxHoleDistance: 0, maxBorderDistance: 0, fillIsolated: false }).counts.unknown, 17)
})

test('isolated empty and sparse cells are plugged by their enclosing completed family', () => {
  for (const center of ['.', 'S']) {
    const input = scene(['AAA', `A${center}A`, 'AAA']), before = structuredClone(input)
    const result = completeMotionSupport(input.sequence, input.families, { maxHoleDistance: 0, maxBorderDistance: 0 })
    assert.deepEqual(result.frames[0].observations[0].isolatedCells, [4])
    assert.equal(result.frames[0].counts.isolated, 1)
    assert.equal(result.frames[0].counts.unknown, 0)
    assert.deepEqual(input, before)
  }
})

test('isolated fill refuses measured motion, conflicting sides and diagonal competitors', () => {
  for (const lines of [['AAA', 'AXA', 'AAA'], ['AAA', 'AMA', 'AAA'], ['AAA', 'AUA', 'AAA'],
    ['AAA', 'A.B', 'AAA'], ['BAA', 'A.A', 'AAA'], ['XAA', 'A.A', 'AAA'], ['AAA', 'A..', 'AAA']]) {
    assert.equal(finish(lines, { maxHoleDistance: 0, maxBorderDistance: 0 }).counts.isolated, 0)
  }
})

test('isolated fill uses completed neighbors but never a newly plugged cell or missing frame edge', () => {
  const result = finish(['.....', '.AAA.', '.A.A.', '.AAA.', '.....'], { maxHoleDistance: 0, maxBorderDistance: 1 })
  assert.deepEqual(result.observations[0].isolatedCells, [12])
  const gap = finish(['AAAAAA', 'AA..AA', 'AAAAAA'], { maxHoleDistance: 0, maxBorderDistance: 0 })
  assert.equal(gap.counts.isolated, 0)
  assert.equal(finish(['A.A', 'AAA'], { maxHoleDistance: 0, maxBorderDistance: 0 }).counts.isolated, 0)
})

test('isolated no-vector holes retain neighboring redraw contradictions', () => {
  const input = series([['AAA', 'A.A', 'AAA'], ['AAA', 'AXA', 'AAA'], ['AAA', 'A.A', 'AAA']])
  const result = completeMotionSupport(input.sequence, input.families, { maxHoleDistance: 0, maxBorderDistance: 0 })
  assert(result.frames.every(frame => frame.counts.isolated === 0))
})

test('absent families and terminal frames do not acquire invented support', () => {
  const input = scene(['...', '...'])
  assert.deepEqual(completeMotionSupport(input.sequence, input.families).frames[0].counts,
    { measured: 0, motion: 0, holes: 0, border: 0, isolated: 0, blocked: 0, unknown: 6 })
  const empty = completeMotionSupport({ ...input.sequence, pairs: [] }, { ...input.families, frames: [] })
  assert.deepEqual(empty.frames, [])
  input.sequence.pairs[0].frame = 1; input.families.frames[0].frame = 1
  assert.throws(() => completeMotionSupport(input.sequence, input.families), RangeError)
})

test('family, observation and cell ordering do not affect completion', () => {
  const input = scene(['AAA......BBB', '............', 'AAA......BBB']), before = completeMotionSupport(input.sequence, input.families)
  input.families.families.reverse()
  input.families.frames[0].observations.reverse()
  for (const o of input.families.frames[0].observations) o.cells.reverse()
  assert.deepEqual(completeMotionSupport(input.sequence, input.families), before)
})

test('invalid options, mismatched grids and ambiguous measured ownership refuse', () => {
  const input = scene(['A.A'])
  assert.throws(() => completeMotionSupport(input.sequence, input.families, { fillIsolated: 1 as unknown as boolean }), TypeError)
  for (const key of ['maxHoleDistance', 'maxBorderDistance', 'competitorClearance']) {
    for (const n of [-1, .5, NaN, Infinity, 33]) {
      assert.throws(() => completeMotionSupport(input.sequence, input.families, { [key]: n }), RangeError)
    }
  }
  for (const mutate of [
    (i: typeof input) => { i.families.width++ },
    (i: typeof input) => { i.sequence.pairs.push(i.sequence.pairs[0]) },
    (i: typeof input) => { i.families.frames[0].observations[0].cells.push(0) },
    (i: typeof input) => { i.families.frames[0].observations[0].cells.push(99) },
    (i: typeof input) => { i.sequence.pairs[0].grids[0].cells[0].accepted = -1 },
    (i: typeof input) => { i.sequence.pairs[0].grids[0].cells[0].width = 9 },
    (i: typeof input) => { i.families.frames = [] },
  ]) {
    const bad = structuredClone(input); mutate(bad)
    assert.throws(() => completeMotionSupport(bad.sequence, bad.families), RangeError)
  }
})
