import assert from 'node:assert/strict'
import test from 'node:test'
import { groupFrameVectors } from '../src/vector-frame-groups.ts'
import type { RegionalSupportSequence } from '../src/regions.ts'
import type { MotionCell } from '../src/regional-types.ts'

const patch = [140, 141, 142, 180, 181, 182, 220, 221, 222]
function scene(edit: (cell: MotionCell, index: number) => void, columns = 40, rows = 10): RegionalSupportSequence {
  const width = columns * 8, height = rows * 8
  const cells: MotionCell[] = Array.from({ length: columns * rows }, (_, index) => {
    const cell: MotionCell = { x: index % columns * 8, y: Math.floor(index / columns) * 8, width: 8, height: 8,
      dx: Math.sin(index * 37) * .004, dy: Math.cos(index * 29) * .004,
      accepted: 64, coverage: 1, spread: .01, coherent: true }
    edit(cell, index); return cell
  })
  return { width, height, frameCount: 2, pairs: [{ frame: 0, flow: { width, height },
    grids: [{ cellSize: 8, columns, rows, cells }] }] }
}

function check(input: RegionalSupportSequence, splitSubtleMotion = true) {
  const before = structuredClone(input), output = groupFrameVectors(input, { splitSubtleMotion, splitDistantRegions: false })
  assert.deepEqual(input, before)
  assert.deepEqual(output, groupFrameVectors(input, { splitSubtleMotion, splitDistantRegions: false }))
  const frame = output.frames[0], raw = input.pairs[0].grids[0].cells, seen = new Set<number>()
  assert.equal(output.options.splitSubtleMotion, splitSubtleMotion)
  for (const group of frame.observations) for (const index of group.cells) {
    assert(!seen.has(index)); seen.add(index)
    assert.equal(frame.labels[index], group.id)
    assert(Math.hypot(raw[index].dx! - group.dx, raw[index].dy! - group.dy) <= output.options.tolerance + 1e-9)
  }
  for (const [index, cell] of raw.entries()) {
    assert.equal(frame.labels[index] >= 0, cell.dx !== null)
    assert.equal(seen.has(index), cell.dx !== null)
    assert.equal(frame.confidence[index], cell.dx === null ? 0 : cell.coherent ? 2 : 1)
  }
  return frame
}

test('small coherent local motion separates from a tight dominant motion below the broad radius', () => {
  const input = scene((cell, index) => { if (patch.includes(index)) { cell.dx! += .09; cell.dy! -= .06 } })
  const before = check(input, false), after = check(input)
  assert.equal(before.observations.length, 1)
  assert.equal(after.observations.length, 2)
  for (const index of patch) assert.notEqual(after.labels[index], after.labels[0])
})

test('subtle motion detection follows a changing pan, including stops and reversal', () => {
  for (const [dx, dy] of [[-4, .2], [-1, .1], [0, 0], [.2, -.1], [3, -1]]) {
    const input = scene((cell, index) => {
      cell.dx! += dx; cell.dy! += dy
      if (patch.includes(index)) { cell.dx! -= .08; cell.dy! += .07 }
    })
    assert.equal(check(input).observations.length, 2)
  }
})

test('a changing drawing may have different head and torso vectors without requiring a compact rigid mode', () => {
  const input = scene((cell, index) => {
    if (!patch.includes(index)) return
    cell.dx = -.08; cell.dy = index < 180 ? -.10 : index < 220 ? .04 : .17
  })
  const result = check(input)
  assert.equal(result.observations.length, 2)
  for (const index of patch) assert.notEqual(result.labels[index], result.labels[0])
})

test('isolated residuals and unsupported pairs remain assigned without creating a false moving region', () => {
  for (const indices of [[0, 99, 250, 399], [140, 141]]) {
    const input = scene((cell, index) => { if (indices.includes(index)) cell.dx! += .15 })
    assert.equal(check(input).observations.length, 1)
  }
})

test('three diagonally touching coherent cells provide local support without dropping any candidate', () => {
  const input = scene((cell, index) => { if ([140, 179, 218].includes(index)) cell.dx! += .15 })
  assert.equal(check(input).observations.length, 2)
  assert.equal(check(input).labels.filter(label => label >= 0).length, 400)
})

test('row boundaries cannot connect otherwise isolated residual support', () => {
  const input = scene((cell, index) => { if ([39, 40, 41].includes(index)) cell.dx! += .15 })
  assert.equal(check(input).observations.length, 1)
})

test('border-only excursions cannot seed a subtle group, but remain assigned', () => {
  for (const edge of ['left', 'right', 'top', 'bottom']) {
    const input = scene(cell => {
      if (edge === 'left' && cell.x < 16 || edge === 'right' && cell.x >= 304
        || edge === 'top' && cell.y < 16 || edge === 'bottom' && cell.y >= 64) cell.dx! += .2
    })
    assert.equal(check(input).observations.length, 1)
  }
})

test('a component with interior witnesses can retain all its measured cells up to the border', () => {
  const input = scene(cell => { if (cell.x < 64 && cell.y >= 24 && cell.y < 48) cell.dx! += .2 })
  const result = check(input)
  assert.equal(result.observations.length, 2)
  assert.equal(result.labels[120], result.labels[124])
  assert.notEqual(result.labels[120], result.labels[139])
})

test('witness footprints must remain interior after translation as well as before it', () => {
  const input = scene(cell => {
    cell.dx! -= 8
    if (cell.x < 24 && cell.y >= 24 && cell.y < 48) cell.dx! += .2
  })
  assert.equal(check(input).observations.length, 1)
})

test('a barely over-threshold patch is insufficient evidence for a new subtle motion group', () => {
  const input = scene((cell, index) => { if (patch.includes(index)) cell.dx! += .04 })
  assert.equal(check(input).observations.length, 1)
})

test('large border errors cannot promote a component with only weak interior witnesses', () => {
  const input = scene(cell => {
    if (cell.x < 24 && cell.y >= 24 && cell.y < 48) cell.dx! += cell.x < 16 ? .2 : .04
  })
  assert.equal(check(input).observations.length, 1)
})

test('mixed vectors can follow supported neighbors but cannot manufacture the required coherent support', () => {
  const weak = scene((cell, index) => {
    if (!patch.includes(index)) return
    cell.dx! += .15; cell.coherent = false; cell.spread = 2
  })
  assert.equal(check(weak).observations.length, 1)
  const supported = scene((cell, index) => {
    if (patch.includes(index) || [183, 399].includes(index)) cell.dx! += .15
    if ([183, 399].includes(index)) { cell.coherent = false; cell.spread = 2 }
  })
  const result = check(supported)
  assert.equal(result.labels[183], result.labels[182])
  assert.equal(result.labels[399], result.labels[0])
  assert.equal(result.confidence[183], 1)
})

test('disconnected supported regions with equal subtle motion share a motion proposal', () => {
  const input = scene((cell, index) => {
    if (patch.includes(index) || [271, 272, 273].includes(index)) cell.dy! -= .2
  })
  const result = check(input)
  assert.equal(result.observations.length, 2)
  assert.equal(result.labels[140], result.labels[272])
})

test('the noise floor scales with analysis resolution and does not flag the same small held-frame error', () => {
  for (const scale of [1, 2]) {
    const columns = 40 * scale, moving = (index: number) => {
      const x = index % columns, y = Math.floor(index / columns)
      return x >= 20 * scale && x < 23 * scale && y >= 3 * scale && y < 6 * scale
    }
    for (const magnitude of [.02, .09]) {
      const input = scene((cell, index) => {
        cell.dx! *= scale; cell.dy! *= scale
        if (moving(index)) cell.dx! += magnitude * scale
      }, columns, 10 * scale)
      assert.equal(check(input).observations.length, magnitude === .02 ? 1 : 2)
    }
  }
})

test('noisy stationary fields, smooth gradients, rotation and scale do not acquire spurious refinement groups', () => {
  let state = 1024
  const random = () => { state = (Math.imul(state, 1664525) + 1013904223) >>> 0; return (state + 1) / 4294967297 }
  const normal = () => Math.sqrt(-2 * Math.log(random())) * Math.cos(2 * Math.PI * random())
  const edits = [
    (cell: MotionCell) => { cell.dx = normal() * .03; cell.dy = normal() * .03 },
    (cell: MotionCell) => { cell.dx = cell.x / 1000; cell.dy = 0 },
    (cell: MotionCell) => { cell.dx = -(cell.y - 40) / 200; cell.dy = (cell.x - 160) / 200 },
    (cell: MotionCell) => { cell.dx = (cell.x - 160) / 200; cell.dy = (cell.y - 40) / 200 },
  ]
  for (const edit of edits) {
    const input = scene(edit)
    assert.deepEqual(check(input).labels, check(input, false).labels)
  }
})

test('unknown cells and short insufficient groups never become subtle-motion evidence', () => {
  const input = scene((cell, index) => {
    if (patch.includes(index)) { cell.dx = null; cell.dy = null; cell.coherent = false; cell.accepted = 0; cell.coverage = 0; cell.spread = null }
  })
  assert.equal(check(input).observations.length, 1)
  assert.equal(check(scene(cell => { cell.dx = .12 }, 3, 1)).observations.length, 1)
})
