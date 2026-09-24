import assert from 'node:assert/strict'
import test from 'node:test'
import { refineVectorBorders } from '../src/vector-border.ts'
import { groupFrameVectors } from '../src/vector-frame-groups.ts'
import { completeFrameVectorSupport } from '../src/vector-support.ts'
import type { MotionGrid } from '../src/regional-types.ts'
import type { AnalysisFrame } from '../src/types.ts'

type Motion = { dx: number; dy: number }

function image(width: number, height: number, value?: (x: number, y: number, c: number) => number): AnalysisFrame {
  let seed = 8239
  const data = new Uint8Array(width * height * 3)
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) for (let c = 0; c < 3; c++) {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0
    data[(y * width + x) * 3 + c] = value ? value(x, y, c) : 20 + (seed >>> 24) % 180
  }
  return { width, height, data }
}

const coverage = (x: number, left: number, right: number) => Math.max(0, Math.min(x + .5, right) - Math.max(x - .5, left))

function intervalImage(width: number, height: number, left: number, right: number): AnalysisFrame {
  return image(width, height, x => 20 + 100 * coverage(x, left, right))
}

function translate(a: AnalysisFrame, motion: Motion): AnalysisFrame {
  const b = image(a.width, a.height)
  for (let y = 0; y < a.height; y++) for (let x = 0; x < a.width; x++) {
    const tx = x + motion.dx, ty = y + motion.dy
    if (tx < 0 || tx >= a.width || ty < 0 || ty >= a.height) continue
    for (let c = 0; c < 3; c++) b.data[(ty * a.width + tx) * 3 + c] = a.data[(y * a.width + x) * 3 + c]
  }
  return b
}

function fixture(motion: Motion = { dx: -2, dy: 0 }, cellSize = 8) {
  const columns = 12, rows = 10, width = columns * cellSize, height = rows * cellSize
  const a = image(width, height), b = translate(a, motion)
  const grid: MotionGrid = { columns, rows, cellSize, cells: Array.from({ length: columns * rows }, (_, index) => ({
    x: index % columns * cellSize, y: Math.floor(index / columns) * cellSize,
    width: cellSize, height: cellSize, ...motion,
    accepted: cellSize * cellSize, coverage: 1, spread: 0, coherent: true,
  })) }
  return { a, b, grid }
}

function setMotion(grid: MotionGrid, column: number, row: number, motion: Motion): number {
  const index = row * grid.columns + column
  Object.assign(grid.cells[index], motion)
  return index
}

function movingPatch(a: AnalysisFrame, b: AnalysisFrame, motion: Motion, left: number, top: number, right: number, bottom: number) {
  for (let y = top; y < bottom; y++) for (let x = left; x < right; x++) for (let c = 0; c < 3; c++) {
    const value = (x * 37 + y * 19 + c * 71) % 256, tx = x + motion.dx, ty = y + motion.dy
    a.data[(y * a.width + x) * 3 + c] = value
    if (tx >= 0 && tx < b.width && ty >= 0 && ty < b.height) b.data[(ty * b.width + tx) * 3 + c] = value
  }
}

function grouped(a: AnalysisFrame, grid: MotionGrid, options: Parameters<typeof groupFrameVectors>[1] = {}) {
  return groupFrameVectors({ width: a.width, height: a.height, frameCount: 2,
    pairs: [{ frame: 0, flow: { width: a.width, height: a.height }, grids: [grid] }] }, options)
}

function run(a: AnalysisFrame, b: AnalysisFrame, grid: MotionGrid) {
  const original = structuredClone({ a, b, grid }), result = refineVectorBorders(a, b, grid)
  assert.deepEqual({ a, b, grid }, original, 'Refinement must not mutate source pixels or measured input vectors')
  assert.notEqual(result.grid, grid)
  assert.notEqual(result.grid.cells, grid.cells)
  assert.equal(result.grid.cells.length, grid.cells.length)
  const corrected = new Set(result.corrections.map(correction => correction.cell))
  assert.equal(corrected.size, result.corrections.length, 'Each cell may be corrected at most once')
  if (corrected.size) {
    assert(result.grid.refinement)
    assert.deepEqual(result.grid.refinement.originalCells, grid.cells)
    assert.deepEqual([...result.grid.refinement.correctedCells].sort((x, y) => x - y), [...corrected].sort((x, y) => x - y))
  } else assert.equal(result.grid.refinement, undefined)
  for (const [index, cell] of result.grid.cells.entries()) {
    const { dx, dy, ...quality } = cell, { dx: oldDx, dy: oldDy, ...oldQuality } = grid.cells[index]
    assert.deepEqual(quality, oldQuality, 'Geometry, confidence and measured coverage must not be promoted')
    assert.equal(dx !== null && dy !== null, oldDx !== null && oldDy !== null)
    if (!corrected.has(index)) assert.deepEqual(cell, grid.cells[index])
  }
  for (const correction of result.corrections) {
    const cell = grid.cells[correction.cell]
    assert.deepEqual(correction.original, { dx: cell.dx, dy: cell.dy })
    assert.deepEqual(correction.replacement, { dx: result.grid.cells[correction.cell].dx, dy: result.grid.cells[correction.cell].dy })
    assert.equal(correction.footprint.compared, correction.footprint.candidateVisible)
    for (const score of [correction.footprint, correction.context]) {
      assert(score.reference.mae <= score.candidate.mae * .5)
      assert(score.reference.mse <= score.candidate.mse * .5)
      assert(score.candidate.mae - score.reference.mae >= .5)
    }
    if (correction.filterRadius !== undefined) {
      assert.equal(correction.filterRadius, 2)
      assert(correction.rawFootprint && correction.rawContext)
      assert.equal(correction.rawFootprint.compared, correction.rawFootprint.candidateVisible)
      for (const score of [correction.rawFootprint, correction.rawContext]) {
        assert(score.reference.mae <= score.candidate.mae * .5)
        assert(score.reference.mse <= score.candidate.mse * .5)
        assert(score.candidate.mae - score.reference.mae >= .5)
      }
      assert(correction.rawFootprint.reference.mae > 4, 'Filtering is only a fallback for the raw absolute footprint cap')
      assert(correction.rawContext.reference.mae <= 8)
      assert(correction.footprint.compared <= correction.rawFootprint.compared)
    }
  }
  for (const options of [{}, { splitSubtleMotion: false, splitDistantRegions: false }]) {
    const before = grouped(a, grid, options).frames[0], after = grouped(a, result.grid, options).frames[0]
    assert.deepEqual(after.confidence, before.confidence)
    for (const [index, label] of before.labels.entries()) {
      assert.equal(after.labels[index], corrected.has(index) ? 0 : label, 'Only verified cells may move to the existing background group')
    }
    for (const group of after.observations) {
      const originalGroup = before.observations.find(value => value.id === group.id)!
      assert(originalGroup)
      assert.equal(group.dx, originalGroup.dx); assert.equal(group.dy, originalGroup.dy)
      assert.equal(group.motionId, originalGroup.motionId)
      assert.equal(group.strongCells, group.cells.filter(index => grid.cells[index].coherent).length)
    }
  }
  return result
}

test('observed pixels correct biased border-only modes on all four edges and several cell sizes', () => {
  for (const cellSize of [8, 12, 24]) for (const [column, row, motion, biased] of [
    [0, 4, { dx: -2, dy: 0 }, { dx: -4, dy: 0 }],
    [11, 4, { dx: 2, dy: 0 }, { dx: 4, dy: 0 }],
    [5, 0, { dx: 0, dy: -2 }, { dx: 0, dy: -4 }],
    [5, 9, { dx: 0, dy: 2 }, { dx: 0, dy: 4 }],
  ] as const) {
    const { a, b, grid } = fixture(motion, cellSize), index = setMotion(grid, column, row, biased)
    const result = run(a, b, grid)
    assert.deepEqual(result.corrections.map(correction => correction.cell), [index])
    assert.deepEqual(result.corrections[0].replacement, motion)
    assert.equal(result.corrections[0].footprint.reference.mae, 0)
    assert.equal(result.corrections[0].context.reference.mae, 0)
  }
})

test('known subpixel translation of a sharp step uses an explicitly observed filtered fallback', () => {
  const { grid } = fixture({ dx: -2.5, dy: 0 })
  const a = intervalImage(96, 80, 5.5, Infinity), b = intervalImage(96, 80, 3, Infinity)
  const index = setMotion(grid, 0, 4, { dx: -4, dy: 0 }), result = run(a, b, grid)
  assert.deepEqual(result.corrections.map(correction => correction.cell), [index])
  const correction = result.corrections[0]
  assert.equal(correction.filterRadius, 2)
  assert.equal(correction.rawFootprint!.reference.mae, 12.5)
  assert.equal(correction.rawFootprint!.compared, 32)
  assert.equal(correction.footprint.compared, 16)
  assert(Math.abs(correction.footprint.reference.mae - 3.90625) < 1e-6)
  assert.equal(result.grid.cells[index].dx, -2.5)
})

test('filtered fallback cannot use reflected kernels or too few fully observed footprint centers', () => {
  const { grid } = fixture({ dx: -2.5, dy: 0 })
  const a = intervalImage(96, 80, 5.5, Infinity), b = intervalImage(96, 80, 3, Infinity)
  setMotion(grid, 0, 4, { dx: -6, dy: 0 })
  assert.deepEqual(run(a, b, grid).corrections, [])
})

test('one- and two-pixel genuine subpixel outlines cannot be erased by a filtered background fit', () => {
  for (const lineWidth of [1, 2]) {
    const { grid } = fixture({ dx: -2.5, dy: 0 }), actualDx = -4.25
    const a = intervalImage(96, 80, 5.5, 5.5 + lineWidth)
    const b = intervalImage(96, 80, 5.5 + actualDx, 5.5 + lineWidth + actualDx)
    const index = setMotion(grid, 0, 4, { dx: actualDx, dy: 0 }), result = run(a, b, grid)
    assert.deepEqual(result.corrections, [])
    assert.equal(result.grid.cells[index].dx, actualDx)
  }
})

test('blurring an aliased periodic texture cannot resolve tied raw motion evidence', () => {
  const { grid } = fixture({ dx: -2.5, dy: 0 })
  const periodic = (shift: number) => image(96, 80, x => {
    let value = 0
    for (let start = -8.5; start < 104; start += 2) value += coverage(x, start + shift, start + 1 + shift)
    return 20 + 100 * value
  })
  setMotion(grid, 0, 4, { dx: -4, dy: 0 })
  assert.deepEqual(run(periodic(0), periodic(-2.5), grid).corrections, [])
})

test('missing candidates remain missing and weak corrected candidates retain their quality', () => {
  const { a, b, grid } = fixture(), index = setMotion(grid, 0, 4, { dx: -4, dy: 0 })
  Object.assign(grid.cells[index], { accepted: 8, coverage: .125, spread: 2.5, coherent: false })
  Object.assign(grid.cells[0], { dx: null, dy: null, accepted: 0, coverage: 0, spread: null, coherent: false })
  const result = run(a, b, grid)
  assert.deepEqual(result.corrections.map(correction => correction.cell), [index])
  assert.deepEqual(result.grid.cells[0], grid.cells[0])
  assert.equal(result.grid.cells[index].coherent, false)
})

test('a genuine one-pair border object keeps its own translation without temporal evidence', () => {
  const { a, b, grid } = fixture(), motion = { dx: -4, dy: 0 }
  const index = setMotion(grid, 0, 4, motion)
  movingPatch(a, b, motion, 0, 24, 16, 56)
  const result = run(a, b, grid)
  assert.deepEqual(result.corrections, [])
  assert.equal(result.grid.cells[index].dx, -4)
})

test('the reference cannot win by moving the distinguishing entering-object pixels offscreen', () => {
  const { grid } = fixture({ dx: 2, dy: 0 }), width = grid.columns * grid.cellSize, height = grid.rows * grid.cellSize
  const a = image(width, height, (x, _y, c) => x + c * 40), b = translate(a, { dx: 2, dy: 0 })
  const index = setMotion(grid, 11, 4, { dx: -2, dy: 0 })
  // The shared footprint favors background exactly, but only the candidate can
  // see the two rightmost source pixels of this entering, independently moving object.
  for (let y = 24; y < 56; y++) for (let x = width - 2; x < width; x++) for (let c = 0; c < 3; c++) {
    a.data[(y * width + x) * 3 + c] = x - 4 + c * 40
    assert.equal(a.data[(y * width + x) * 3 + c], b.data[(y * width + x - 2) * 3 + c])
  }
  for (let x = width - 8; x < width - 2; x++) {
    const offset = (32 * width + x) * 3
    assert.equal(a.data[offset], b.data[offset + 2 * 3])
    assert.equal(a.data[offset] - b.data[offset - 2 * 3], 4)
  }
  const result = run(a, b, grid)
  assert.deepEqual(result.corrections, [])
  assert.equal(result.grid.cells[index].dx, -2)
})

test('an interior-supported connected component protects its border cells even when background fits better', () => {
  for (const rows of [[4], [3, 4, 5]]) {
    const { a, b, grid } = fixture(), alternate = { dx: -4, dy: 0 }
    for (let column = 0; column <= 5; column++) setMotion(grid, column, 4, alternate)
    for (const row of rows) setMotion(grid, 5, row, alternate)
    assert.deepEqual(run(a, b, grid).corrections, [])
  }
})

test('one interior witness protects connected border evidence through mixed and diagonal cells', () => {
  for (const path of [[[0, 4], [1, 4], [2, 4], [3, 4]], [[0, 1], [1, 2], [2, 3], [3, 4]]]) {
    const { a, b, grid } = fixture()
    for (const [step, [column, row]] of path.entries()) {
      const index = setMotion(grid, column, row, { dx: -4, dy: 0 })
      if (step > 0 && step < path.length - 1) Object.assign(grid.cells[index], { coherent: false, spread: 2.5 })
    }
    assert.deepEqual(run(a, b, grid).corrections, [])
  }
})

test('a distant real actor with the same velocity does not protect an isolated false border patch', () => {
  const { a, b, grid } = fixture(), alternate = { dx: -4, dy: 0 }
  const border = setMotion(grid, 0, 4, alternate), actor = setMotion(grid, 7, 4, alternate)
  movingPatch(a, b, alternate, 48, 24, 72, 56)
  const result = run(a, b, grid)
  assert.deepEqual(result.corrections.map(correction => correction.cell), [border])
  assert.equal(result.grid.cells[border].dx, -2)
  assert.deepEqual(result.grid.cells[actor], grid.cells[actor])
})

test('an isolated genuine border object is retained even with a same-speed interior actor elsewhere', () => {
  const { a, b, grid } = fixture(), alternate = { dx: -4, dy: 0 }
  const border = setMotion(grid, 0, 4, alternate), actor = setMotion(grid, 7, 4, alternate)
  movingPatch(a, b, alternate, 0, 24, 16, 56)
  movingPatch(a, b, alternate, 48, 24, 72, 56)
  const result = run(a, b, grid)
  assert.deepEqual(result.corrections, [])
  assert.deepEqual(result.grid.cells[border], grid.cells[border])
  assert.deepEqual(result.grid.cells[actor], grid.cells[actor])
})

test('isolated geometric interior cells are never changed, including weak cells', () => {
  for (const coherent of [false, true]) {
    const { a, b, grid } = fixture(), index = setMotion(grid, 5, 4, { dx: -4, dy: 0 })
    Object.assign(grid.cells[index], { coherent, spread: coherent ? 0 : 2 })
    assert.deepEqual(run(a, b, grid).corrections, [])
  }
})

test('verified corrections preserve untouched weak remnants that global reclustering would merge', () => {
  const { a, b, grid } = fixture(), leftRows = [2, 3, 4], lowerRows = [6, 7, 8]
  for (const row of leftRows) setMotion(grid, 0, row, { dx: -4, dy: 0 })
  for (const row of lowerRows) setMotion(grid, 0, row, { dx: -5.6, dy: 0 })
  const first = setMotion(grid, 5, 3, { dx: -4.6, dy: 0 }), second = setMotion(grid, 7, 6, { dx: -5, dy: 0 })
  for (const index of [first, second]) Object.assign(grid.cells[index], { coherent: false, spread: 2.5 })
  const labels = (input: MotionGrid) => grouped(a, input, { splitSubtleMotion: false, splitDistantRegions: false }).frames[0].labels
  const before = labels(grid)
  assert.notEqual(before[first], before[second])
  const proposal = structuredClone(grid)
  for (const row of [...leftRows, ...lowerRows]) setMotion(proposal, 0, row, { dx: -2, dy: 0 })
  const after = labels(proposal)
  assert.equal(after[first], after[second], 'The fixture must expose indirect regrouping, not merely ID renumbering')
  const result = run(a, b, grid)
  assert.deepEqual(result.corrections.map(correction => correction.cell).sort((x, y) => x - y),
    [...leftRows, ...lowerRows].map(row => row * grid.columns).sort((x, y) => x - y))
  const frozen = labels(result.grid)
  assert.equal(frozen[first], before[first]); assert.equal(frozen[second], before[second])
  assert.notEqual(frozen[first], frozen[second])
})

test('removing an empty corrected group preserves surviving sparse IDs and completed-support colors', () => {
  const { a, b, grid } = fixture()
  for (const row of [2, 3, 4]) setMotion(grid, 0, row, { dx: -4, dy: 0 })
  const actorCells = [4, 5].map(row => setMotion(grid, 7, row, { dx: 2, dy: 0 }))
  movingPatch(a, b, { dx: 2, dy: 0 }, 48, 24, 72, 56)
  const original = grouped(a, grid).frames[0]
  assert.equal(original.labels[actorCells[0]], 2)
  const result = run(a, b, grid), groups = grouped(a, result.grid), frame = groups.frames[0]
  assert.equal(result.corrections.length, 3)
  assert.deepEqual(frame.observations.map(group => group.id), [0, 2])
  assert.deepEqual(frame.observations.find(group => group.id === 2), original.observations.find(group => group.id === 2))
  const completed = completeFrameVectorSupport(groups).frames[0]
  for (const index of actorCells) assert.equal(completed.labels[index], 2)
})

test('custom tight radii retain verified candidates separately without changing other original groups', () => {
  const { a, b, grid } = fixture()
  for (const [index, cell] of grid.cells.entries()) cell.dx = index % 2 ? -1.8 : -2.2
  const corrected = [setMotion(grid, 0, 4, { dx: -4, dy: 0 }), setMotion(grid, 1, 4, { dx: -4, dy: 0 })]
  const result = run(a, b, grid)
  assert.equal(result.corrections.length, 2)
  const options = { tolerance: .1 }, before = grouped(a, grid, options).frames[0], after = grouped(a, result.grid, options).frames[0]
  for (const [index, label] of before.labels.entries()) {
    if (!corrected.includes(index)) assert.equal(after.labels[index], label)
    else assert(after.labels[index] > 2)
  }
  for (const group of after.observations) for (const index of group.cells) {
    const cell = result.grid.cells[index]
    assert(Math.hypot(cell.dx! - group.dx, cell.dy! - group.dy) <= .1 + 1e-9)
  }
})

test('refinement provenance survives transport without aliasing the original cells or allowing repeated refinement', () => {
  const { a, b, grid } = fixture(), index = setMotion(grid, 0, 4, { dx: -4, dy: 0 }), result = run(a, b, grid)
  const transported = JSON.parse(JSON.stringify(result.grid)) as MotionGrid
  assert.deepEqual(grouped(a, transported), grouped(a, result.grid))
  assert.throws(() => refineVectorBorders(a, b, result.grid), /unrefined/)
  assert.throws(() => refineVectorBorders(a, b, transported), /unrefined/)
  result.grid.refinement!.originalCells[index].dx = -100
  assert.equal(grid.cells[index].dx, -4)
  assert.equal(result.grid.cells[index].dx, -2)
})

test('grouping rejects forged provenance that changes quality, missingness, geometry or unlisted vectors', () => {
  const { a, b, grid } = fixture(), index = setMotion(grid, 0, 4, { dx: -4, dy: 0 }), result = run(a, b, grid)
  for (const mutate of [
    (g: MotionGrid) => { g.refinement!.originalCells.pop() },
    (g: MotionGrid) => { g.refinement!.correctedCells.push(index) },
    (g: MotionGrid) => { g.refinement!.correctedCells = [g.cells.length] },
    (g: MotionGrid) => { g.refinement!.correctedCells = [-1] },
    (g: MotionGrid) => { g.refinement!.correctedCells = [index + .5] },
    (g: MotionGrid) => { g.refinement!.correctedCells = [] },
    (g: MotionGrid) => { g.refinement!.originalCells[0].dx = -3 },
    (g: MotionGrid) => { g.refinement!.originalCells[0].x = 1 },
    (g: MotionGrid) => { g.refinement!.originalCells[0].coverage = .5 },
    (g: MotionGrid) => { g.refinement!.originalCells[0].accepted = 8 },
    (g: MotionGrid) => { g.refinement!.originalCells[0].spread = 2 },
    (g: MotionGrid) => { g.refinement!.originalCells[0].coherent = false },
    (g: MotionGrid) => { g.refinement!.originalCells[index].dx = null },
    (g: MotionGrid) => { g.refinement!.originalCells[index].dy = Infinity },
    (g: MotionGrid) => { g.refinement!.originalCells[index].dx = g.cells[index].dx },
  ]) {
    const invalid = structuredClone(result.grid); mutate(invalid)
    assert.throws(() => grouped(a, invalid), RangeError)
  }
})

test('the largest mode cannot act as a reference without enough coherent interior observations', () => {
  const { a, b, grid } = fixture()
  setMotion(grid, 0, 4, { dx: -4, dy: 0 })
  for (const cell of grid.cells) { cell.coherent = false; cell.spread = 2 }
  for (let row = 3; row <= 4; row++) for (let column = 4; column <= 8; column++) {
    Object.assign(grid.cells[row * grid.columns + column], { coherent: true, spread: 0 })
  }
  assert.deepEqual(run(a, b, grid).corrections, [])
})

test('flat ties and repeated-pattern ties do not reinterpret border vectors', () => {
  for (const pattern of [() => 64, (x: number) => x % 2 ? 180 : 40]) {
    const { grid } = fixture(), a = image(96, 80, pattern), b = translate(a, { dx: -2, dy: 0 })
    setMotion(grid, 0, 4, { dx: -4, dy: 0 })
    assert.deepEqual(run(a, b, grid).corrections, [])
  }
})

test('a large relative improvement is insufficient when the reference still fails to explain the footprint', () => {
  const { grid } = fixture(), a = image(96, 80, x => 50 + x * 4 % 160), b = translate(a, { dx: -2, dy: 0 })
  for (let i = 0; i < b.data.length; i++) b.data[i] -= 5
  setMotion(grid, 0, 4, { dx: -4, dy: 0 })
  assert.deepEqual(run(a, b, grid).corrections, [])
})

test('correct footprint evidence alone does not override a disagreeing wider context', () => {
  const { a, b, grid } = fixture(), index = setMotion(grid, 0, 4, { dx: -4, dy: 0 })
  const alternate = translate(a, { dx: -4, dy: 0 })
  for (let y = 24; y < 48; y++) for (let x = 0; x < 16; x++) {
    if (y >= 32 && y < 40 && x < 6) continue
    for (let c = 0; c < 3; c++) b.data[(y * b.width + x) * 3 + c] = alternate.data[(y * b.width + x) * 3 + c]
  }
  const result = run(a, b, grid)
  assert.deepEqual(result.corrections, [])
  assert.equal(result.grid.cells[index].dx, -4)
})

test('too little observed footprint support cannot authorize a correction', () => {
  const { a, b, grid } = fixture({ dx: 0, dy: 0 })
  setMotion(grid, 0, 0, { dx: -7, dy: -7 })
  assert.deepEqual(run(a, b, grid).corrections, [])
})

test('empty and single-mode grids have no corrections', () => {
  const { a, b, grid } = fixture()
  assert.deepEqual(run(a, b, grid).corrections, [])
  for (const cell of grid.cells) Object.assign(cell, { dx: null, dy: null, accepted: 0, coverage: 0, spread: null, coherent: false })
  assert.deepEqual(run(a, b, grid).corrections, [])
})

test('border refinement rejects mismatched source geometry and malformed vector measurements', () => {
  const { a, b, grid } = fixture()
  for (const invalid of [
    { ...b, width: b.width - 1 }, { ...b, height: b.height - 1 },
    { ...b, data: b.data.subarray(1) }, { ...b, width: NaN },
  ]) assert.throws(() => refineVectorBorders(a, invalid, grid), RangeError)
  const malformed = structuredClone(grid); malformed.cells[0].dx = Infinity
  assert.throws(() => refineVectorBorders(a, b, malformed), RangeError)
})
