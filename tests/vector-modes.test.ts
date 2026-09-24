import assert from 'node:assert/strict'
import test from 'node:test'
import type { MotionGrid } from '../src/regional-types.ts'
import { poolVectorModes } from '../src/vector-modes.ts'

type Sample = { dx: number | null; dy?: number | null; coherent?: boolean }
function grid(samples: Sample[]): MotionGrid {
  return { cellSize: 8, columns: samples.length, rows: 1, cells: samples.map((sample, index) => ({
    x: index * 8, y: 0, width: 8, height: 8, dx: sample.dx, dy: sample.dy ?? (sample.dx === null ? null : 0),
    accepted: sample.dx === null ? 0 : 64, coverage: sample.dx === null ? 0 : 1,
    spread: sample.dx === null ? null : .1, coherent: sample.coherent ?? sample.dx !== null,
  })) }
}
const velocities = (values: number[], coherent = true) => values.map(dx => ({ dx, coherent }))

test('a noisy coherent velocity mode becomes one robust median proposal', () => {
  const input = grid(velocities([1.8, 1.9, 2, 2.1, 2.2, 2.05, 1.95]))
  const result = poolVectorModes(input)
  assert.ok(result.cells.every(cell => cell.coherent && cell.dx === 2 && cell.dy === 0))
  assert.deepEqual(result.cells.map(cell => [cell.accepted, cell.coverage, cell.spread]),
    input.cells.map(cell => [cell.accepted, cell.coverage, cell.spread]))
})

test('supported modes group disconnected cells without merging distinct velocities', () => {
  const input = grid(velocities([1.9, -2, 2.1, -1.9, 2, -2.1, 2, -2]))
  const result = poolVectorModes(input)
  assert.deepEqual(result.cells.map(cell => cell.dx), [2, -2, 2, -2, 2, -2, 2, -2])
  assert.ok(result.cells.every(cell => cell.coherent))
})

test('isolated outliers remain measured candidates instead of seeding tiny modes', () => {
  const input = grid([...velocities([0, .1, -.1, 0, 4, 4.1]), { dx: null }])
  const result = poolVectorModes(input)
  assert.ok(result.cells.slice(0, 4).every(cell => cell.coherent && cell.dx === 0))
  assert.deepEqual(result.cells.slice(4, 6).map(cell => [cell.dx, cell.coherent]), [[4, false], [4.1, false]])
  assert.deepEqual(result.cells[6], input.cells[6])
})

test('weak vectors neither seed a mode nor shift the coherent mode median', () => {
  const weak = grid(velocities(Array(12).fill(2), false))
  assert.deepEqual(poolVectorModes(weak), weak)
  const input = grid([...velocities([0, .1, -.1, 0]), ...velocities(Array(12).fill(.5), false)])
  const result = poolVectorModes(input)
  assert.ok(result.cells.slice(0, 4).every(cell => cell.coherent && cell.dx === 0))
  assert.deepEqual(result.cells.slice(4), input.cells.slice(4))
})

test('a chain of intermediate candidates cannot grow an unbounded velocity mode', () => {
  const input = grid(velocities([0, 0, 0, 0, .5, 1, 1.5, 2, 2, 2, 2]))
  const result = poolVectorModes(input)
  assert.notEqual(result.cells[0].dx, result.cells.at(-1)!.dx)
  for (const [index, cell] of result.cells.entries()) if (cell.coherent) {
    assert.ok(Math.hypot(cell.dx! - input.cells[index].dx!, cell.dy! - input.cells[index].dy!) <= .75)
  }
})

test('mode radius uses both velocity components and handles negative bin boundaries', () => {
  const input = grid([
    { dx: -.74, dy: -.76 }, { dx: -.76, dy: -.74 }, { dx: -.73, dy: -.77 }, { dx: -.77, dy: -.73 },
    { dx: -.75, dy: 2 }, { dx: -.75, dy: 2 }, { dx: -.75, dy: 2 }, { dx: -.75, dy: 2 },
  ])
  const result = poolVectorModes(input)
  assert.deepEqual(result.cells.map(cell => [cell.dx, cell.dy]), [
    [-.75, -.75], [-.75, -.75], [-.75, -.75], [-.75, -.75], [-.75, 2], [-.75, 2], [-.75, 2], [-.75, 2],
  ])
})

test('mode grouping is deterministic, clones cells, and leaves its raw input unchanged', () => {
  const input = grid(velocities([.8, .9, 1, 1.1, -2, -2.1, -1.9, -2])), before = structuredClone(input)
  const result = poolVectorModes(input)
  assert.deepEqual(result, poolVectorModes(input)); assert.deepEqual(input, before)
  assert.notEqual(result, input); assert.notEqual(result.cells, input.cells)
  for (const [index, cell] of result.cells.entries()) assert.notEqual(cell, input.cells[index])
})

test('mode options reject invalid values and honor custom minimum support', () => {
  const input = grid(velocities([1, 1]))
  assert.ok(poolVectorModes(input).cells.every(cell => !cell.coherent))
  assert.ok(poolVectorModes(input, { minimumCells: 2 }).cells.every(cell => cell.coherent))
  for (const tolerance of [0, -1, NaN, Infinity]) assert.throws(() => poolVectorModes(input, { tolerance }), /Invalid/)
  for (const minimumCells of [0, -1, 1.5, Infinity]) assert.throws(() => poolVectorModes(input, { minimumCells }), /Invalid/)
})

test('nonfinite or inconsistent measurements cannot enter mode grouping', () => {
  assert.throws(() => poolVectorModes(grid(velocities([NaN]))), /measurement/)
  assert.throws(() => poolVectorModes(grid([{ dx: null, coherent: true }])), /measurement/)
  const input = grid(velocities([0])); input.cells[0].dy = null
  assert.throws(() => poolVectorModes(input), /measurement/)
  assert.throws(() => poolVectorModes({ ...input, columns: 2 }), /grid/)
})
