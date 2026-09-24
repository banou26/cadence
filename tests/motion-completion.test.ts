import assert from 'node:assert/strict'
import test from 'node:test'
import { completeMotionSupport, completeMotionSupportFrames, completeMotionSupportSteps, type MotionCompletionOptions } from '../src/motion-completion.ts'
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
function series(layouts: string[][], trimX = 0, trimY = 0) {
  const inputs = layouts.map(lines => scene(lines, trimX, trimY)), first = inputs[0]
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

test('terminal border closure extends frozen temporal anchors once without making new donors', () => {
  const input = series([['A.....AA..'], ['A.....AA..'], ['A.........']]), before = structuredClone(input)
  const result = completeMotionSupport(input.sequence, input.families, { maxHoleDistance: 0, maxBorderDistance: 1, fillIsolated: false })
  const last = result.frames[2].observations[0]
  assert.deepEqual(last.temporalCells, [5, 6, 7, 8])
  assert.deepEqual(last.terminalBorderCells, [4, 9])
  assert.deepEqual(last.borderCells, [1, 4, 9])
  assert(!last.borderCells.includes(3), 'new border cells cannot restart the one-cell reach')
  assert(result.frames.every(f => f.observations.every(o => !o.temporalCells.includes(4) && !o.temporalCells.includes(9))),
    'terminal borders cannot manufacture temporal donor evidence')
  assert.deepEqual(input, before)
})

test('terminal border closure needs temporal anchors and respects disabled borders and temporal repair', () => {
  const input = series([['A.....AA..'], ['A.....AA..'], ['A.........']])
  for (const options of [{ maxBorderDistance: 0 }, { maxBorderDistance: 1, bridgeTemporal: false }]) {
    const result = completeMotionSupport(input.sequence, input.families, { ...options, maxHoleDistance: 0, fillIsolated: false })
    assert(result.frames.every(f => f.observations.every(o => !o.terminalBorderCells?.length)))
  }
  assert.equal(finish(['...A...'], { maxHoleDistance: 0, maxBorderDistance: 2 }).counts.unknown, 2,
    'spatial border inference alone cannot restart its original seed radius')
})

test('terminal border closure preserves foreign-family clearance and unassigned measured motion', () => {
  const competing = series([['A.....AA..'], ['A.....AA..'], ['A...B.....']])
  const options = { maxHoleDistance: 0, maxBorderDistance: 1, fillIsolated: false }
  const frame = completeMotionSupport(competing.sequence, competing.families, options).frames[2]
  assert(!frame.observations.some(o => o.terminalBorderCells?.includes(6)), 'foreign owner is too close')
  assert.deepEqual(frame.observations.find(o => o.id === 1)!.measuredCells, [4])
  const motion = series([['A.....AA..'], ['A.....AA..'], ['A........U']])
  const last = completeMotionSupport(motion.sequence, motion.families, options).frames[2]
  assert(!last.observations.some(o => o.terminalBorderCells?.includes(9) || o.motionCells.includes(9)),
    'compatible raw motion is not a no-vector border gap')
  assert.equal(last.counts.blocked, 1)
})

test('terminal border closure cannot bypass an earlier raw-motion contradiction', () => {
  const input = series([['A.....AA.X'], ['A.....AA..'], ['A.........']])
  const last = completeMotionSupport(input.sequence, input.families,
    { maxHoleDistance: 0, maxBorderDistance: 2, fillIsolated: false }).frames[2].observations[0]
  assert(![...last.borderCells, ...last.temporalCells].includes(9))
})

test('terminal border closure cannot expand an interior temporal island', () => {
  const donor = ['A..........', '...........', '...........', '.....AA....', '...........', '...........', '...........']
  const last = [...donor]; last[3] = '...........'
  const input = series([donor, donor, last])
  const frame = completeMotionSupport(input.sequence, input.families,
    { maxHoleDistance: 0, maxBorderDistance: 1, fillIsolated: false }).frames[2].observations[0]
  assert.deepEqual(frame.temporalCells, [38, 39])
  assert(!frame.terminalBorderCells?.length)
})

test('same-family brackets fill bounded holes without altering observed support or motion', () => {
  const input = scene(['AAAAA', 'A...A', 'A...A', 'A...A', 'AAAAA']), before = structuredClone(input)
  const result = completeMotionSupport(input.sequence, input.families)
  assert.deepEqual(result.frames[0].counts, { measured: 16, motion: 0, holes: 9, border: 0, isolated: 0, temporal: 0, blocked: 0, unknown: 0 })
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
  assert.deepEqual(result.counts, { measured: 9, motion: 0, holes: 0, border: 16, isolated: 0, temporal: 0, blocked: 0, unknown: 0 })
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
    assert.deepEqual(result.counts, { measured: 2, motion: 0, holes: 0, border: 0, isolated: 0, temporal: 0, blocked: 1, unknown: 4 })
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
  assert.deepEqual(result.counts, { measured: 2, motion: 0, holes: 5, border: 0, isolated: 0, temporal: 0, blocked: 0, unknown: 0 })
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
    assert.deepEqual(frame.counts, { measured: 1, motion: 1, holes: 0, border: 0, isolated: 0, temporal: 0, blocked: 0, unknown: 5 })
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
    const cells = frame.observations.flatMap(o => [...o.measuredCells, ...o.motionCells, ...o.holeCells, ...o.borderCells, ...o.isolatedCells, ...o.temporalCells])
    assert.equal(new Set(cells).size, cells.length)
    for (const observation of frame.observations) {
      assert.deepEqual(observation.measuredCells,
        input.families.frames[frame.frame].observations.find(o => o.id === observation.id)!.cells)
    }
    assert.equal(cells.length, frame.counts.measured + frame.counts.motion + frame.counts.holes + frame.counts.border + frame.counts.isolated + frame.counts.temporal)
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
  const gap = finish(['AAAAAA', 'AA..AA', 'AAAAAA'], { maxHoleDistance: 0, maxBorderDistance: 0, bridgeTemporal: false })
  assert.equal(gap.counts.isolated, 0)
  assert.equal(finish(['A.A', 'AAA'], { maxHoleDistance: 0, maxBorderDistance: 0 }).counts.isolated, 0)
  const input = series(Array.from({ length: 3 }, () => ['AAAAA', 'AUUUA', 'AU.UA', 'AUUUA', 'AAAAA']))
  const associated = completeMotionSupport(input.sequence, input.families, { maxHoleDistance: 0, maxBorderDistance: 0 })
  assert(associated.frames.every(frame => frame.observations[0].isolatedCells.includes(12)))
  assert(associated.frames.every(frame => [7, 11, 13, 17].every(p => frame.observations[0].motionCells.includes(p))))
})

test('isolated no-vector holes retain neighboring redraw contradictions', () => {
  const input = series([['AAA', 'A.A', 'AAA'], ['AAA', 'AXA', 'AAA'], ['AAA', 'A.A', 'AAA']])
  const result = completeMotionSupport(input.sequence, input.families, { maxHoleDistance: 0, maxBorderDistance: 0 })
  assert(result.frames.every(frame => frame.counts.isolated === 0))
})

const temporalOnly = { maxHoleDistance: 0, maxBorderDistance: 0, fillIsolated: false }

test('terminal narrow pockets close frozen empty strips without creating temporal donors', () => {
  const lines = ['AAAAA', 'AA.AA', 'AA.AA', 'AA.AA', 'AAAAA']
  const input = series([lines, lines, lines]), before = structuredClone(input)
  const result = completeMotionSupport(input.sequence, input.families, { ...temporalOnly, fillIsolated: true })
  for (const frame of result.frames) {
    assert.deepEqual(frame.observations[0].pocketCells, [7, 12, 17])
    assert.deepEqual(frame.observations[0].isolatedCells, [7, 12, 17])
    assert.deepEqual(frame.observations[0].temporalCells, [], 'final pockets cannot become donors')
  }
  assert.deepEqual(input, before)
  for (const options of [{ bridgeTemporal: false }, { fillIsolated: false }]) {
    const control = completeMotionSupport(input.sequence, input.families, { ...temporalOnly, fillIsolated: true, ...options })
    assert(control.frames.every(f => !f.observations[0].pocketCells?.length && f.counts.isolated === 0))
  }
  assert.deepEqual(finish(['AAAAAA', 'A....A', 'AAAAAA'], { ...temporalOnly, fillIsolated: true }).observations[0].pocketCells,
    [7, 8, 9, 10], 'horizontal and four-cell strips use the same rule')
})

test('terminal pockets reject broad, oversized, open and competing gaps', () => {
  for (const lines of [
    ['AAAAAAA', 'A.....A', 'AAAAAAA'],
    ['AAAAAA', 'AA..AA', 'AA..AA', 'AAAAAA'],
    ['AAAAA', 'AA.AA', 'AA.AA', 'AA.AA'],
    ['AAAAA', 'AA.AA', 'AA.AA', 'AA.AA', 'ABAAA'],
    ['AAAAA', 'AA.AA', 'AABAA', 'AA.AA', 'AAAAA'],
    ['AAAAA', 'AA.AA', 'AAUAA', 'AA.AA', 'AAAAA'],
    ['AAAAA', 'AA.AA', 'AAXAA', 'AA.AA', 'AAAAA'],
  ]) {
    const result = finish(lines, { ...temporalOnly, fillIsolated: true })
    assert(result.observations.every(o => !o.pocketCells?.length))
  }
})

test('one contradiction vetoes the whole narrow pocket, not only its affected cell', () => {
  const lines = ['AAAAA', 'AA.AA', 'AA.AA', 'AA.AA', 'AAAAA']
  for (const contradiction of ['AAXAA', 'AABAA']) {
    const changed = [...lines]; changed[2] = contradiction
    for (const layouts of [[changed, lines, lines], [lines, lines, changed]]) {
      const input = series(layouts)
      const result = completeMotionSupport(input.sequence, input.families, { ...temporalOnly, fillIsolated: true })
      assert(result.frames.every(f => f.observations.every(o => !o.pocketCells?.length)))
    }
  }
})

function distantSeedPocket() {
  const empty: string[] = Array.from({ length: 9 }, (_, y) => y === 4 ? 'A....U....B..' : '.............')
  const donor = [...empty]
  donor[3] = '....AAA......'; donor[4] = 'A...A.A...B..'; donor[5] = '....AAA......'
  return { input: series([donor, donor, empty]), cell: 4 * 13 + 5 }
}

test('a frozen complete ring can associate a matching singleton far from its original seed', () => {
  const { input, cell } = distantSeedPocket(), before = structuredClone(input)
  const result = completeMotionSupport(input.sequence, input.families, { ...temporalOnly, fillIsolated: true })
  const observation = result.frames[2].observations[0]
  assert(observation.pocketCells?.includes(cell))
  assert(observation.motionCells.includes(cell))
  assert(!observation.enclosedCells?.includes(cell), 'the earlier original-seed margin still refuses this cell')
  assert.deepEqual(input, before)
  input.sequence.pairs.reverse(); input.families.frames.reverse()
  assert.deepEqual(completeMotionSupport(input.sequence, input.families, { ...temporalOnly, fillIsolated: true }), result)
  const control = completeMotionSupport(input.sequence, input.families, { ...temporalOnly, fillIsolated: true, competitorClearance: 5 })
  assert(control.frames.every(f => f.observations.every(o => !o.pocketCells?.includes(cell))))
})

test('a coherent singleton still needs valid matching flow, a full ring and an uncontradicted history', () => {
  for (const change of ['mixed', 'incompatible', 'missing-ring', 'past-redraw', 'nonfinite', 'no-samples']) {
    const { input, cell } = distantSeedPocket()
    if (change === 'missing-ring') {
      for (const pair of input.sequence.pairs) {
        const p = cell - 14, raw = pair.grids[0].cells[p]
        Object.assign(raw, { accepted: 0, coverage: 0, coherent: false, dx: null, dy: null, spread: null })
      }
      for (const frame of input.families.frames) frame.observations[0].cells = frame.observations[0].cells.filter(p => p !== cell - 14)
    } else if (change === 'nonfinite') input.families.frames[2].observations[0].dx = NaN
    else {
      const raw = input.sequence.pairs[change === 'past-redraw' ? 0 : 2].grids[0].cells[cell]
      if (change === 'mixed') raw.coherent = false
      else if (change === 'no-samples') raw.accepted = 0
      else Object.assign(raw, { accepted: 64, coverage: 1, coherent: true, dx: 12, dy: 0, spread: 0 })
    }
    const result = completeMotionSupport(input.sequence, input.families, { ...temporalOnly, fillIsolated: true })
    assert(!result.frames[2].observations[0].pocketCells?.includes(cell), change)
  }
})

test('coherent pocket clearance protects the enclosing ring, not only its center', () => {
  const lines = ['.......', '.......', '..AAA..', '..AUA.B', '..AAA..', '.......', '.......']
  const result = finish(lines, { ...temporalOnly, fillIsolated: true })
  const center = 3 * 7 + 3
  assert.equal(result.counts.blocked, 1, 'the center is three cells from B, but its enclosing ring is only two')
  assert(result.observations.every(o => !o.motionCells.includes(center) && !o.pocketCells?.includes(center)))
})

function enclosureScene(center = '.') {
  const horizontal = ['A....', '.A.A.', '.A.A.', '.A.A.', '.....']
  const vertical = ['A....', '.AAA.', '.....', '.AAA.', '.....']
  const empty = ['A....', '.....', `..${center}..`, '.....', '.....']
  return series([horizontal, vertical, empty, vertical, horizontal])
}

test('final one-cell enclosures use a frozen completed ring, not a new donor or seed', () => {
  for (const center of ['.', 'U']) {
    const input = enclosureScene(center), before = structuredClone(input)
    const result = completeMotionSupport(input.sequence, input.families, { ...temporalOnly, fillIsolated: true })
    const middle = result.frames[2], observation = middle.observations[0]
    assert.deepEqual(observation.enclosedCells, [12])
    assert((center === 'U' ? observation.motionCells : observation.isolatedCells).includes(12))
    assert(!observation.temporalCells.includes(12), 'the center has no positive frozen temporal donor')
    assert.equal(middle.counts.blocked, 0)
    assert.deepEqual(input, before)
    assert(result.frames.every(frame => frame.observations.every(o => !o.temporalCells.includes(12))), 'final closures must never become donors')
    for (const disabled of [{ bridgeTemporal: false }, { fillIsolated: false }]) {
      const control = completeMotionSupport(input.sequence, input.families, { ...temporalOnly, fillIsolated: true, ...disabled })
      assert(!control.frames[2].observations[0].enclosedCells)
      assert(!control.frames[2].observations[0].motionCells.includes(12))
      assert(!control.frames[2].observations[0].isolatedCells.includes(12))
    }
    const stepFrames = [...completeMotionSupportSteps(input.sequence, input.families, { ...temporalOnly, fillIsolated: true })]
      .filter(frame => frame !== null)
    assert.deepEqual(stepFrames, result.frames)
    input.sequence.pairs.reverse(); input.families.frames.reverse()
    assert.deepEqual(completeMotionSupport(input.sequence, input.families, { ...temporalOnly, fillIsolated: true }), result)
  }
})

test('terminal enclosure rejects incompatible flow, missing ring cells and distant redraws', () => {
  for (const center of ['X', 'M']) {
    const input = enclosureScene(center)
    const result = completeMotionSupport(input.sequence, input.families, { ...temporalOnly, fillIsolated: true })
    assert(!result.frames[2].observations[0].enclosedCells?.includes(12))
  }
  for (const adjacent of [11, 6]) {
    const input = enclosureScene('U')
    for (const pair of input.sequence.pairs) {
      const cell = pair.grids[0].cells[adjacent]
      Object.assign(cell, { accepted: 0, coverage: 0, coherent: false, dx: null, dy: null, spread: null })
    }
    for (const frame of input.families.frames) frame.observations[0].cells = frame.observations[0].cells.filter(p => p !== adjacent)
    assert(!completeMotionSupport(input.sequence, input.families, { ...temporalOnly, fillIsolated: true })
      .frames[2].observations[0].enclosedCells?.includes(12), 'even a diagonal unresolved neighbor prevents coherent promotion')
  }
  const input = enclosureScene('U'), last = scene(['A....', '.....', '..X..', '.....', '.....'])
  input.sequence.frameCount = input.families.frameCount = 9
  for (let frame = 5; frame <= 7; frame++) {
    const next = frame === 7 ? last : scene(['A....', '.....', '.....', '.....', '.....'])
    input.sequence.pairs.push({ ...next.sequence.pairs[0], frame })
    input.families.frames.push({ ...next.families.frames[0], frame })
  }
  const result = completeMotionSupport(input.sequence, input.families, { ...temporalOnly, fillIsolated: true })
  assert(!result.frames[2].observations[0].enclosedCells?.includes(12), 'a later redraw still vetoes an apparently unanimous local ring')
})

test('one-frame empty regions bridge from both neighbors without changing any input or original category', () => {
  const full = ['AAAAA', 'AAAAA', 'AAAAA', 'AAAAA', 'AAAAA'], gap = ['AAAAA', 'A...A', 'A...A', 'A...A', 'AAAAA']
  const input = series([full, gap, full]), before = structuredClone(input)
  const result = completeMotionSupport(input.sequence, input.families, temporalOnly)
  assert.deepEqual(result.frames.map(frame => frame.counts.temporal), [0, 9, 0])
  assert.deepEqual(result.frames[1].observations[0].temporalCells, [6, 7, 8, 11, 12, 13, 16, 17, 18])
  assert.equal(result.frames[1].counts.unknown, 0)
  assert.deepEqual(input, before)
  const disabled = completeMotionSupport(input.sequence, input.families, { ...temporalOnly, bridgeTemporal: false })
  assert.equal(disabled.frames[1].counts.unknown, 9)
  for (const [i, frame] of result.frames.entries()) for (const [j, observation] of frame.observations.entries()) {
    const { temporalCells: _, ...original } = observation
    const { temporalCells: __, ...unchanged } = disabled.frames[i].observations[j]
    assert.deepEqual(original, unchanged)
  }
})

test('temporal donors can include bounded spatial completion without consuming the temporal output', () => {
  const full = ['AAAAA', 'A...A', 'A...A', 'A...A', 'AAAAA'], gap = ['.....', '.....', '..A..', '.....', '.....']
  const input = series([full, gap, full])
  const result = completeMotionSupport(input.sequence, input.families, { maxHoleDistance: 2, maxBorderDistance: 0, fillIsolated: false })
  assert.equal(result.frames[1].counts.temporal, 24)
  assert.equal(result.frames[1].counts.holes, 0)
})

test('long gap runs use distant spatial donors without needing temporal fills as evidence', () => {
  const input = series([['AAAAA'], ...Array.from({ length: 46 }, () => ['A...A']), ['AAAAA']])
  const result = completeMotionSupport(input.sequence, input.families, temporalOnly)
  assert.deepEqual(result.frames.map(frame => frame.counts.temporal), [0, ...Array(46).fill(3), 0])
  const disabled = completeMotionSupport(input.sequence, input.families, { ...temporalOnly, bridgeTemporal: false })
  assert(disabled.frames.slice(1, -1).every(frame => frame.counts.unknown === 3))
  input.sequence.pairs.reverse(); input.families.frames.reverse()
  assert.deepEqual(completeMotionSupport(input.sequence, input.families, temporalOnly), result)
})

test('a distant contradiction or missing motion breaks a long gap instead of being skipped', () => {
  for (const interruption of ['A.X.A', 'A.B.A', 'A.M.A', 'missing', 'motion']) {
    const input = series([['AAAAA'], ...Array.from({ length: 9 }, () => ['A...A']), ['AAAAA']])
    if (interruption === 'missing') { input.sequence.pairs.splice(5, 1); input.families.frames.splice(5, 1) }
    else if (interruption === 'motion') input.families.frames[5].observations[0].dx = NaN
    else {
      const other = scene([interruption])
      input.sequence.pairs[5] = { ...other.sequence.pairs[0], frame: 5 }
      input.families.frames[5] = { ...other.families.frames[0], frame: 5 }
      for (const family of other.families.families) if (!input.families.families.some(f => f.id === family.id)) input.families.families.push(family)
    }
    const result = completeMotionSupport(input.sequence, input.families, temporalOnly)
    assert(result.frames.every(frame => frame.observations.every(o => !o.temporalCells.includes(2))))
  }
})

test('whole-scene preprocessing yields cancellation checkpoints before final frames', () => {
  const input = series([['AAAAA'], ['A...A'], ['A...A'], ['AAAAA']])
  const steps = [...completeMotionSupportSteps(input.sequence, input.families, temporalOnly)]
  assert.deepEqual(steps.slice(0, 12), Array(12).fill(null))
  assert.deepEqual(steps.slice(12), completeMotionSupport(input.sequence, input.families, temporalOnly).frames)
})

test('compatible rejected flow beyond the local radius gains identity from frozen scene donors', () => {
  const input = series([['A...A...'], ...Array.from({ length: 12 }, () => ['A...U...']), ['A...A...']])
  const before = structuredClone(input), result = completeMotionSupport(input.sequence, input.families, temporalOnly)
  assert(result.frames.slice(1, -1).every(frame => frame.observations[0].motionCells.includes(4)))
  assert(result.frames.every(frame => frame.counts.blocked === 0))
  assert(result.frames.every(frame => frame.observations[0].temporalCells.length === 0))
  assert.deepEqual(input, before)
  const disabled = completeMotionSupport(input.sequence, input.families, { ...temporalOnly, bridgeTemporal: false })
  assert(disabled.frames.slice(1, -1).every(frame => frame.counts.blocked === 1))
})

test('leading coherent motion with two spatial donors removes false barriers without resetting geometric reach', () => {
  const input = series([['A.U.....'], ['A.......'], ['A.......']])
  const options = { maxHoleDistance: 0, maxBorderDistance: 3, fillIsolated: false }
  const baseline = completeMotionSupport(input.sequence, input.families, { ...options, bridgeTemporal: false })
  assert.equal(baseline.frames[0].counts.blocked, 1)
  assert(baseline.frames.slice(1).every(frame => frame.observations[0].borderCells.includes(2)))
  const result = completeMotionSupport(input.sequence, input.families, options)
  assert.deepEqual(result.frames[0].observations[0].motionCells, [2])
  assert.deepEqual(result.frames[0].observations[0].borderCells, [1, 3])
  assert.equal(result.frames[0].counts.temporal, 0)
  assert.equal(result.frames[0].counts.unknown, 4)
})

test('matching unassigned motion is not its own scene-wide family witness', () => {
  const input = series(Array.from({ length: 5 }, () => ['A...U...']))
  const result = completeMotionSupport(input.sequence, input.families)
  assert(result.frames.every(frame => frame.counts.blocked === 1 && !frame.observations[0].motionCells.includes(4)))
})

test('scene donors cannot weaken the original seed-relative spatial separation guard', () => {
  for (const competitor of ['X', 'B']) {
    const input = series([['A.A.....'], [`A.U..${competitor}..`], ['A.A.....']])
    const result = completeMotionSupport(input.sequence, input.families, temporalOnly)
    assert(!result.frames[1].observations[0].motionCells.includes(2), 'distance 3 clears a fixed radius of 2 but not seed distance 2 plus clearance 2')
  }
})

test('a nearby donor cannot hide a later redraw, even when its raw motion has the same family label', () => {
  for (const target of ['U', '.']) for (const labelled of [false, true]) {
    const input = series([['A...A...'], [`A...${target}...`], ...Array.from({ length: 5 }, () => ['A...A...'])])
    const redraw = input.sequence.pairs[6].grids[0].cells[4]
    redraw.dx = 3
    if (!labelled) input.families.frames[6].observations[0].cells = [0]
    const result = completeMotionSupport(input.sequence, input.families, temporalOnly)
    assert(!result.frames[1].observations[0].motionCells.includes(4))
    assert(!result.frames[1].observations[0].temporalCells.includes(4))
    assert.deepEqual(result.frames[6].observations[0].measuredCells, labelled ? [0, 4] : [0], 'veto must not rewrite original labels')
  }
})

test('a supported motion association cannot unlock geometry over a later changing drawing', () => {
  const input = series([['A.U.....'], ...Array.from({ length: 4 }, () => ['A.......']), ['A..X....']])
  const result = completeMotionSupport(input.sequence, input.families, { maxHoleDistance: 0, maxBorderDistance: 3, fillIsolated: false })
  assert.deepEqual(result.frames[0].observations[0].motionCells, [2])
  assert.deepEqual(result.frames[0].observations[0].borderCells, [1], 'cell 3 has a distant raw contradiction, even though its association neighbor is stable')
})

test('a missing future family velocity cannot hide a reached foreign owner beyond nearby donors', () => {
  for (const target of ['U', '.']) {
    const input = series([['A...A...'], [`A...${target}...`], ...Array.from({ length: 4 }, () => ['A...A...']), ['....B...']])
    const result = completeMotionSupport(input.sequence, input.families, temporalOnly)
    assert(!result.frames[1].observations[0].motionCells.includes(4))
    assert(!result.frames[1].observations[0].temporalCells.includes(4))
  }
})

test('scene-wide motion association refuses redraw interruptions and foreign footprint edges', () => {
  for (const middle of ['A...X...', 'A...M...', 'A...B...']) {
    const input = series([['A...A...'], ['A...U...'], [middle], ['A...U...'], ['A...A...']])
    const result = completeMotionSupport(input.sequence, input.families, temporalOnly)
    assert(result.frames.every(frame => frame.observations.every(o => !o.motionCells.includes(4))))
  }
  const input = series([['A..BA...'], ['A...U...'], ['A...AA..']])
  for (const pair of input.sequence.pairs) for (const cell of pair.grids[0].cells) if (cell.dx === 0) cell.dx = 2
  for (const frame of input.families.frames) frame.observations.find(o => o.id === 0)!.dx = 2
  const result = completeMotionSupport(input.sequence, input.families, temporalOnly)
  assert(!result.frames[1].observations[0].motionCells.includes(4))
})

test('first-frame and leading-run gaps need two future spatial witnesses and no earlier barrier', () => {
  for (const length of [1, 4]) {
    const input = series([...Array.from({ length }, () => ['A...A']), ['AAAAA'], ['AAAAA']])
    const result = completeMotionSupport(input.sequence, input.families, temporalOnly)
    assert.deepEqual(result.frames.map(frame => frame.counts.temporal), [...Array(length).fill(3), 0, 0])
  }
  for (const layouts of [[['A...A'], ['AAAAA']],
    [['A.X.A'], ['A...A'], ['AAAAA'], ['AAAAA']]]) {
    const input = series(layouts), result = completeMotionSupport(input.sequence, input.families, temporalOnly)
    assert(result.frames.every(frame => frame.observations.every(o => !o.temporalCells.includes(2))))
  }
  const missing = series([['A...A'], ['A...A'], ['AAAAA'], ['AAAAA']])
  missing.sequence.pairs.shift(); missing.families.frames.shift()
  assert(completeMotionSupport(missing.sequence, missing.families, temporalOnly).frames.every(frame => frame.counts.temporal === 0))
})

test('true trailing gaps require two frozen past donors and no future barrier', () => {
  for (const target of ['.', 'U']) for (const length of [1, 4]) {
    const input = series([['A...A...'], ['A...A...'], ...Array.from({ length }, () => [`A...${target}...`])])
    const result = completeMotionSupport(input.sequence, input.families, temporalOnly)
    assert(result.frames.slice(2).every(frame => (target === '.' ? frame.observations[0].temporalCells : frame.observations[0].motionCells).includes(4)))
    assert.deepEqual(completeMotionSupport(input.sequence, input.families, { ...temporalOnly, bridgeTemporal: false }).frames
      .slice(2).map(frame => frame.counts.temporal), Array(length).fill(0))
  }
  for (const layouts of [
    [['A...A...'], ['A.......']],
    [['A...A...'], ['A...A...'], ['A.......'], ['A...X...']],
    [['A...A...'], ['A...A...'], ['A.......'], ['A...B...']],
    [['A...A...'], ['A...X...'], ['A.......']],
  ]) {
    const input = series(layouts)
    assert(completeMotionSupport(input.sequence, input.families, temporalOnly).frames
      .every(frame => !frame.observations[0].temporalCells.includes(4)))
  }
  const missing = series([['A...A...'], ['A...A...'], ['A.......'], ['A.......']])
  missing.sequence.pairs.pop(); missing.families.frames.pop()
  assert(completeMotionSupport(missing.sequence, missing.families, temporalOnly).frames.every(frame => frame.counts.temporal === 0),
    'a missing final pair is not the true scene endpoint')
})

test('trailing gaps refuse nonfinite current velocity without changing measured support', () => {
  for (const coordinate of ['dx', 'dy'] as const) for (const value of [NaN, Infinity, -Infinity]) {
    const input = series([['A...A...'], ['A...A...'], ['A.......']])
    input.families.frames[2].observations[0][coordinate] = value
    const result = completeMotionSupport(input.sequence, input.families, temporalOnly)
    assert.deepEqual(result.frames[2].observations[0].temporalCells, [])
    assert.deepEqual(result.frames[2].observations[0].measuredCells, [0])
  }
})

test('partially clipped history is traversable but only fully visible frames can anchor an exit', () => {
  const full = ['AAAAA', 'AAAAA', 'AAAAA']
  const make = (reentry = false) => {
    const input = series([full, full, full, ['.AAAA', 'AAAAA', 'AAAAA'], full, ...(reentry ? [full] : [])])
    for (const [i, pair] of input.sequence.pairs.entries()) {
      const dx = reentry && i === 4 ? 8 : -8, dy = i === 1 ? -.2 : i === 2 || i === 3 ? .1 : 0
      for (const cell of pair.grids[0].cells) if (cell.coherent) { cell.dx = dx; cell.dy = dy }
      Object.assign(input.families.frames[i].observations[0], { dx, dy })
    }
    return input
  }
  const input = make(), result = completeMotionSupport(input.sequence, input.families, temporalOnly)
  assert(result.frames[3].observations[0].temporalCells.includes(0), 'two full past donors remain reachable beyond a clipped intermediate frame')
  const one = make()
  one.sequence.pairs.shift(); one.families.frames.shift()
  assert(!completeMotionSupport(one.sequence, one.families, temporalOnly).frames[2].observations[0].temporalCells.includes(0),
    'a partial same-label footprint cannot substitute for the missing second full donor')
  for (const conflict of ['foreign', 'raw']) {
    const bad = make(), cell = bad.sequence.pairs[2].grids[0].cells[1]
    if (conflict === 'foreign') {
      bad.families.families.push({ id: 1, regionIds: [1] })
      bad.families.frames[2].observations[0].cells = bad.families.frames[2].observations[0].cells.filter(p => p !== 1)
      bad.families.frames[2].observations.push({ id: 1, regionIds: [1], cells: [1], dx: -8, dy: .1, spread: 0 })
    } else cell.dx = 8
    assert(!completeMotionSupport(bad.sequence, bad.families, temporalOnly).frames[3].observations[0].temporalCells.includes(0),
      'a conflict in the still-visible clipped footprint must veto completion')
  }
  const returns = make(true)
  assert(!completeMotionSupport(returns.sequence, returns.families, temporalOnly).frames[3].observations[0].temporalCells.includes(0),
    'a viewport departure followed by reentry is not an uninterrupted endpoint')
})

test('a full donor cannot hide a later contradiction in a clipped visible footprint', () => {
  const input = series([['AAA', 'AAA'], ['A.A', 'AAA'], ['AAA', 'AAA'], ['ABA', 'AAA']])
  for (const [i, pair] of input.sequence.pairs.entries()) {
    const dy = i === 2 ? -.1 : 0
    for (const cell of pair.grids[0].cells) if (cell.dx === 0) cell.dy = dy
    input.families.frames[i].observations.find(o => o.id === 0)!.dy = dy
  }
  assert(!completeMotionSupport(input.sequence, input.families, temporalOnly).frames[1].observations[0].temporalCells.includes(1))
})

test('temporal bridge follows separate previous and current velocities, including acceleration', () => {
  const input = series([['.A.A.....'], ['..A......'], ['....A.A..']])
  for (const [i, pair] of input.sequence.pairs.entries()) {
    const dx = i === 0 ? 8 : 16
    for (const cell of pair.grids[0].cells) if (cell.coherent) cell.dx = dx
    input.families.frames[i].observations[0].dx = dx
  }
  const result = completeMotionSupport(input.sequence, input.families, temporalOnly)
  assert.deepEqual(result.frames[1].observations[0].temporalCells, [4])
})

test('temporal bridge requires the full shifted footprint, not only a matching center', () => {
  for (const foreign of ['A', '.', 'B']) {
    const input = series([[`${foreign}AAA.`], ['A.A..'], ['AAAA.']])
    for (const pair of input.sequence.pairs) for (const cell of pair.grids[0].cells) if (cell.dx === 0) cell.dx = 2
    for (const frame of input.families.frames) frame.observations.find(o => o.id === 0)!.dx = 2
    const result = completeMotionSupport(input.sequence, input.families, temporalOnly)
    assert.equal(result.frames[1].observations[0].temporalCells.includes(1), foreign === 'A',
      'the center agrees in all cases, but any unknown or foreign overlapped sliver prevents a full-cell claim')
  }
})

test('temporal projection uses actual partial cell dimensions and never counts clipped donors', () => {
  for (const clipped of [false, true]) {
    const input = series([['AAA', 'AAA', 'AAA'], ['AAA', 'AAA', 'AA.'], ['AAA', 'AAA', 'AAA']], 3, 4)
    if (clipped) {
      for (const pair of input.sequence.pairs) for (const cell of pair.grids[0].cells) if (cell.coherent) cell.dx = 2
      for (const frame of input.families.frames) frame.observations[0].dx = 2
    }
    const result = completeMotionSupport(input.sequence, input.families, temporalOnly)
    assert.equal(result.frames[1].observations[0].temporalCells.includes(8), !clipped)
  }
})

test('temporal bridge never overwrites raw motion or nearby competing evidence', () => {
  for (const middle of ['AXAAA', 'AMAAA', 'AUAAA', 'A.BAA']) {
    const input = series([['AAAAA'], [middle], ['AAAAA']])
    const result = completeMotionSupport(input.sequence, input.families, { ...temporalOnly, competitorClearance: 0 })
    assert.equal(result.frames[1].counts.temporal, 0)
  }
  const input = series([['AAAAAAA'], ['A...B..'], ['AAAAAAA']])
  const result = completeMotionSupport(input.sequence, input.families, temporalOnly)
  assert(!result.frames[1].observations[0].temporalCells.includes(2), 'configured clearance still applies')
})

test('temporal bridge retains a contradiction two pairs away', () => {
  const input = series([['AAXAA'], ['AAAAA'], ['AA.AA'], ['AAAAA'], ['AAAAA']])
  const result = completeMotionSupport(input.sequence, input.families, temporalOnly)
  assert.equal(result.frames[2].counts.temporal, 0)
})

test('missing pair keys, missing family, nonfinite velocities and endpoints refuse temporal inference', () => {
  const layouts = [['AAAAA'], ['AA.AA'], ['AAAAA']]
  for (const kind of ['pair', 'family', 'velocity']) {
    const input = series(layouts)
    if (kind === 'pair') { input.sequence.pairs.shift(); input.families.frames.shift() }
    if (kind === 'family') { input.families.frames[1].observations = []; input.sequence.pairs[1].grids[0].cells.forEach(cell => {
      cell.coherent = false; cell.dx = null; cell.dy = null; cell.accepted = 0; cell.coverage = 0
    }) }
    if (kind === 'velocity') input.families.frames[0].observations[0].dx = NaN
    const result = completeMotionSupport(input.sequence, input.families, temporalOnly)
    assert(result.frames.every(frame => frame.counts.temporal === 0))
  }
  const input = series([['AA.AA'], ['AAAAA'], ['AA.AA']])
  assert(completeMotionSupport(input.sequence, input.families, temporalOnly).frames.every(frame => frame.counts.temporal === 0))
})

test('temporal comparison uses family IDs rather than frame-local label indices', () => {
  const input = series([['A......BBBBB'], ['.......BB.BB'], ['.......BBBBB']])
  for (const pair of input.sequence.pairs) for (const cell of pair.grids[0].cells) if (cell.dx === 1) cell.dx = 0
  for (const frame of input.families.frames) frame.observations.find(o => o.id === 1)!.dx = 0
  input.families.frames[0].observations.reverse()
  const result = completeMotionSupport(input.sequence, input.families, temporalOnly)
  assert.equal(result.frames[1].observations[0].id, 1)
  assert.deepEqual(result.frames[1].observations[0].temporalCells, [9])
  input.sequence.pairs.reverse(); input.families.frames.reverse()
  assert.deepEqual(completeMotionSupport(input.sequence, input.families, temporalOnly), result)
  assert.deepEqual([...completeMotionSupportFrames(input.sequence, input.families, temporalOnly)], result.frames)
})

test('two converging candidate families cannot both claim the same temporal gap', () => {
  const input = series([['AA.....BB'], ['A.......B'], ['BB.....AA']])
  for (const pair of input.sequence.pairs) for (const cell of pair.grids[0].cells) if (cell.coherent) cell.dx = cell.dx === 0 ? 24 : -24
  for (const frame of input.families.frames) for (const observation of frame.observations) observation.dx = observation.id === 0 ? 24 : -24
  const result = completeMotionSupport(input.sequence, input.families, temporalOnly)
  assert(result.frames[1].observations.every(o => !o.temporalCells.includes(4)))
})

test('absent families and terminal frames do not acquire invented support', () => {
  const input = scene(['...', '...'])
  assert.deepEqual(completeMotionSupport(input.sequence, input.families).frames[0].counts,
    { measured: 0, motion: 0, holes: 0, border: 0, isolated: 0, temporal: 0, blocked: 0, unknown: 6 })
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
  assert.throws(() => completeMotionSupport(input.sequence, input.families, { bridgeTemporal: 1 as unknown as boolean }), TypeError)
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
