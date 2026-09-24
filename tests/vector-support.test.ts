import assert from 'node:assert/strict'
import test from 'node:test'
import { completeFrameVectorSupport } from '../src/vector-support.ts'
import type { FrameVectorGroups } from '../src/vector-frame-groups.ts'

function groups(rows: string[], mixed: number[] = []): FrameVectorGroups {
  assert(rows.every(row => row.length === rows[0].length))
  const labels = Int32Array.from(rows.join(''), name => name === '.' ? -1 : name.charCodeAt(0) - 65)
  return { width: rows[0].length * 8, height: rows.length * 8, frameCount: 2, cellSize: 8,
    options: { tolerance: .75, splitSubtleMotion: true, splitDistantRegions: true, proximityGap: 4 },
    frames: [{ frame: 0, labels, confidence: Uint8Array.from(labels, (label, index) => label < 0 ? 0 : mixed.includes(index) ? 1 : 2),
      observations: [...new Set(labels)].filter(id => id >= 0).sort().map(id => ({ id, motionId: id, dx: id + .2, dy: -.3,
        cells: [...labels.keys()].filter(index => labels[index] === id),
        strongCells: [...labels.keys()].filter(index => labels[index] === id && !mixed.includes(index)).length })) }],
  }
}

function assertHoleFixedPoint(labels: Int32Array, columns: number) {
  const rows = labels.length / columns, visited = new Set<number>()
  for (const [seed, label] of labels.entries()) {
    if (label >= 0 || visited.has(seed)) continue
    const cells = [seed], boundary = new Set<number>()
    let edge = false
    visited.add(seed)
    for (let cursor = 0; cursor < cells.length; cursor++) {
      const index = cells[cursor], x = index % columns, y = Math.floor(index / columns)
      edge ||= x === 0 || x === columns - 1 || y === 0 || y === rows - 1
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        const nx = x + dx, ny = y + dy
        if (nx < 0 || nx >= columns || ny < 0 || ny >= rows) continue
        const next = ny * columns + nx
        if (labels[next] >= 0) boundary.add(labels[next])
        else if (!visited.has(next)) { visited.add(next); cells.push(next) }
      }
    }
    assert(edge || boundary.size === 0, 'No enclosed component with an existing boundary owner may remain after convergence')
  }
}

function check(input: FrameVectorGroups, options: Parameters<typeof completeFrameVectorSupport>[1] = {}) {
  const before = structuredClone(input), result = completeFrameVectorSupport(input, options), frame = result.frames[0]
  assert.deepEqual(input, before, 'Raw observations, vectors, labels and confidence are immutable')
  assert.deepEqual(result, completeFrameVectorSupport(input, options))
  const ids = input.frames[0].observations.map(group => group.id), raw = input.frames[0].labels
  assert.deepEqual(frame.observations.map(group => group.id), ids)
  const seen = new Set<number>(), counts = [0, 0, 0, 0]
  for (const [index, label] of frame.labels.entries()) {
    const reason = frame.provenance[index]
    counts[reason]++
    if (raw[index] >= 0) { assert.equal(label, raw[index]); assert.equal(reason, 1) }
    else assert.notEqual(reason, 1)
    if (label >= 0) assert(ids.includes(label))
    assert.equal(reason === 0, label < 0)
  }
  for (const observation of frame.observations) for (const [key, reason] of [['holeCells', 2], ['borderCells', 3]] as const) {
    for (const index of observation[key]) {
      assert(!seen.has(index)); seen.add(index)
      assert.equal(frame.provenance[index], reason); assert.equal(frame.labels[index], observation.id)
    }
  }
  assert.equal(seen.size, counts[2] + counts[3])
  assert.deepEqual(frame.counts, { measured: counts[1], holes: counts[2], border: counts[3], unknown: counts[0] })
  if (options.fillHoles !== false) assertHoleFixedPoint(frame.labels, Math.ceil(input.width / input.cellSize))
  return frame
}

test('a fully enclosed hole inherits its unique surrounding layer, regardless of hole area', () => {
  const input = groups(['AAAAAAA', 'A.....A', 'A.....A', 'A.....A', 'AAAAAAA'])
  const frame = check(input)
  assert.equal(frame.counts.holes, 15); assert.equal(frame.counts.border, 0); assert.equal(frame.counts.unknown, 0)
  assert(frame.labels.every(label => label === 0))
})

test('foreground holes fill their existing spatial identity, not automatically the dominant ID', () => {
  const frame = check(groups(['AAAAAAA', 'ABBBBBA', 'AB...BA', 'ABBBBBA', 'AAAAAAA']))
  assert.deepEqual(frame.observations[1].holeCells, [16, 17, 18])
  assert.equal(frame.labels[17], 1)
})

test('mixed-owner holes choose the largest measured boundary layer, including diagonal contact', () => {
  for (const rows of [['AAAAA', 'A...A', 'A.B.A', 'A...A', 'AAAAA'], ['BAA', 'A.A', 'AAA']]) {
    const frame = check(groups(rows))
    assert.equal(frame.counts.unknown, 0)
    assert(frame.counts.holes > 0)
    assert(frame.observations.find(group => group.id === 0)!.holeCells.every(index => frame.labels[index] === 0))
    assert.equal(frame.observations.find(group => group.id === 1)!.holeCells.length, 0)
  }
})

test('mixed holes rank original frame-wide support rather than boundary votes or coherence', () => {
  const input = groups(['AAAAAAAAA', 'AAAAAAAAA', 'AABBBBBAA', 'AAB...BAA', 'AAB...BAA',
    'AAA...BAA', 'AABBBBBAA', 'AAAAAAAAA', 'AAAAAAAAA'])
  for (const index of input.frames[0].observations[0].cells) input.frames[0].confidence[index] = 1
  input.frames[0].observations[0].strongCells = 0
  const frame = check(input, { fillEdges: false })
  assert.equal(frame.counts.holes, 9)
  assert.equal(frame.observations[0].holeCells.length, 9, 'A has more measured cells even though almost all hole neighbors are B')
  assert.equal(frame.observations[1].holeCells.length, 0)
})

test('an unrelated larger layer cannot win a mixed hole without touching its boundary', () => {
  const input = groups(['AAAAAAAAA', 'AAAAAAAAA', 'AAABBBAAA', 'AAAB.CAAA', 'AAABBBAAA', 'AAAAAAAAA'])
  const frame = check(input, { fillEdges: false })
  assert(input.frames[0].observations[0].cells.length > input.frames[0].observations[1].cells.length)
  assert.equal(frame.labels[31], 1)
  assert.deepEqual(frame.observations[1].holeCells, [31])
  assert.equal(frame.observations[0].holeCells.length, 0)
})

test('equal measured support chooses the lowest existing sparse ID independently of observation order', () => {
  const input = groups(['ZZZCCC', 'Z....C', 'Z....C', 'Z....C', 'ZZZCCC'])
  const expected = check(input, { fillEdges: false })
  assert.equal(input.frames[0].observations[0].cells.length, input.frames[0].observations[1].cells.length)
  assert.equal(expected.counts.holes, 12)
  assert.equal(expected.observations.find(group => group.id === 2)!.holeCells.length, 12)
  input.frames[0].observations.reverse()
  const reordered = check(input, { fillEdges: false })
  assert.deepEqual(reordered.labels, expected.labels)
  assert.deepEqual(reordered.provenance, expected.provenance)
})

test('earlier inferred area cannot change the largest measured layer for a later hole', () => {
  const rows = Array.from({ length: 9 }, () => Array(15).fill('Z'))
  for (let y = 1; y <= 7; y++) for (let x = 1; x <= 7; x++) rows[y][x] = 'A'
  for (let y = 2; y <= 6; y++) for (let x = 2; x <= 6; x++) rows[y][x] = '.'
  for (let y = 2; y <= 6; y++) for (let x = 9; x <= 13; x++) rows[y][x] = 'B'
  for (let y = 3; y <= 5; y++) for (let x = 10; x <= 12; x++) rows[y][x] = '.'
  rows[2][9] = 'A'
  for (let x = 0; x < 12; x++) rows[8][x] = 'B'
  const input = groups(rows.map(row => row.join(''))), frame = check(input, { fillEdges: false })
  assert.equal(input.frames[0].observations.find(group => group.id === 0)!.cells.length, 25)
  assert.equal(input.frames[0].observations.find(group => group.id === 1)!.cells.length, 27)
  assert.equal(frame.observations.find(group => group.id === 0)!.holeCells.length, 25)
  assert.equal(frame.observations.find(group => group.id === 1)!.holeCells.length, 9)
  assert.equal(frame.labels[4 * 15 + 11], 1, 'A would have grown to 50 cells, but its measured support is still only 25')
})

test('a diagonal escape to the frame edge is not an enclosed hole', () => {
  const frame = check(groups(['.AAAA', 'A.AAA', 'AA.AA', 'AAAAA', 'AAAAA']), { fillEdges: false })
  assert.equal(frame.counts.holes, 0); assert.equal(frame.counts.unknown, 3)
})

test('a winding single-owner edge pocket fills from its original boundary, not inferred enclosures', () => {
  for (const fillHoles of [false, true]) {
    const frame = check(groups(['.AAAA', 'A.AAA', 'AA.AA', 'AAAAA', 'AAAAA']), { fillHoles })
    assert.equal(frame.counts.holes, 0)
    assert.equal(frame.counts.border, 3)
    assert.equal(frame.counts.unknown, 0)
    assert.equal(frame.provenance[12], 3, 'No straight edge ray reaches the deep pocket cell')
  }
})

test('a mixed winding pocket fills only after the independent edge pass encloses it', () => {
  const input = groups(['.AAAA', 'A.AAA', 'AA.AA', 'AAABA', 'AAAAA'])
  const frame = check(input)
  assert.equal(frame.labels[12], 0)
  assert.equal(frame.provenance[12], 2)
  assert.equal(frame.labels[18], 1, 'The measured minority is never overwritten')
  const noHoles = check(input, { fillHoles: false })
  assert.equal(noHoles.labels[12], -1); assert.equal(noHoles.provenance[12], 0)
  const noEdges = check(input, { fillEdges: false })
  assert.equal(noEdges.labels[12], -1); assert.equal(noEdges.provenance[12], 0)
})

test('all four edges extend a broadly supported layer without changing measurements', () => {
  const frame = check(groups(['...AAA...', '...AAA...', 'AAAAAAAAA', 'AAAAAAAAA', 'AAAAAAAAA', '...AAA...', '...AAA...']))
  assert.equal(frame.counts.border, 24); assert.equal(frame.counts.unknown, 0)
  assert.equal(frame.counts.holes, 0)
})

test('one measured edge owner fills that entire edge, including sparse and weak support', () => {
  for (const mixed of [[], [4]]) {
    const input = groups(['....A....', ...Array(8).fill('.........')], mixed)
    const frame = check(input, { edgeReach: 1 })
    assert.deepEqual([...frame.labels.slice(0, 9)], Array(9).fill(0))
    assert.equal(frame.counts.measured, 1); assert.equal(frame.counts.border, 8)
    assert.equal(frame.counts.holes, 0); assert.equal(frame.counts.unknown, 72)
    assert.equal(input.frames[0].confidence[4], mixed.length ? 1 : 2)
    assert(frame.labels.slice(9).every(label => label === -1), 'New corner fills cannot qualify other empty edges')
  }
})

test('the largest touching layer completes a mixed edge while measured minorities remain intact', () => {
  for (const mixed of [[], [0, 4, 8, 11]]) {
    const input = groups(['A...A...A..B', ...Array(5).fill('............')], mixed)
    const frame = check(input, { edgeReach: 1 })
    assert.deepEqual([...frame.labels.slice(0, 12)], [...Array(11).fill(0), 1])
    assert.equal(frame.provenance[11], 1, 'The measured minority remains its own layer')
    assert.equal(input.frames[0].confidence[11], mixed.length ? 1 : 2)
    for (const index of [1, 2, 3, 5, 6, 7, 9, 10]) assert.equal(frame.provenance[index], 3)
    for (const options of [{ fillEdges: false }, { edgeReach: 0 }]) {
      assert.deepEqual(check(input, options).labels, input.frames[0].labels)
    }
  }
})

test('mixed edges complete even below 75 percent or tied at 50 percent of edge measurements', () => {
  for (const edge of ['A...A......B', 'A..........B', 'A.A.A.A.A.BB']) {
    const input = groups([edge, ...Array(5).fill('.'.repeat(edge.length))]), frame = check(input, { edgeReach: 1 })
    for (let index = 0; index < edge.length; index++) {
      assert.equal(frame.labels[index], input.frames[0].labels[index] < 0 ? 0 : input.frames[0].labels[index])
    }
  }
})

test('an existing 75 percent edge majority is retained despite a larger frame-wide rival', () => {
  const input = groups(['A...A...A..B', '...BBBBBB...', ...Array(5).fill('............')])
  for (const index of input.frames[0].observations[1].cells) input.frames[0].confidence[index] = 1
  input.frames[0].observations[1].strongCells = 0
  const frame = check(input, { edgeReach: 1 })
  assert.equal(input.frames[0].observations[0].cells.length, 3)
  assert.equal(input.frames[0].observations[1].cells.length, 7)
  for (let index = 0; index < 12; index++) {
    assert.equal(frame.labels[index], index === 11 ? 1 : 0)
    assert.equal(frame.provenance[index], [0, 4, 8, 11].includes(index) ? 1 : 3)
  }
})

test('frame-wide measured size resolves an edge blocked by competing sub-75-percent votes', () => {
  const input = groups(['A....A.....B', '...BBBBBB...', ...Array(5).fill('............')])
  const frame = check(input, { edgeReach: 1 })
  assert.equal(input.frames[0].observations[0].cells.length, 2)
  assert.equal(input.frames[0].observations[1].cells.length, 7)
  for (let index = 0; index < 12; index++) {
    assert.equal(frame.labels[index], [0, 5].includes(index) ? 0 : 1)
    assert.equal(frame.provenance[index], [0, 5, 11].includes(index) ? 1 : 3)
  }
})

test('an unrelated larger interior layer cannot claim an edge it never touches', () => {
  const input = groups(['A....B...', '..CCCCCC.', '..CCCCCC.', ...Array(4).fill('.........')])
  const frame = check(input, { edgeReach: 1 })
  assert.equal(input.frames[0].observations[2].cells.length, 12)
  assert.deepEqual([...frame.labels.slice(0, 9)], [0, 0, 0, 0, 0, 1, 0, 0, 0])
})

test('equal-size edge candidates use the lowest sparse ID regardless of observations or edge order', () => {
  const input = groups(['Z....C...', ...Array(4).fill('.........')])
  const expected = check(input, { edgeReach: 1 })
  assert.deepEqual([...expected.labels.slice(0, 9)], [25, 2, 2, 2, 2, 2, 2, 2, 2])
  input.frames[0].observations.reverse()
  const reordered = check(input, { edgeReach: 1 })
  assert.deepEqual(reordered.labels, expected.labels)
  assert.deepEqual(reordered.provenance, expected.provenance)
})

test('corner winners use original measured size rather than earlier inferred edge area', () => {
  const input = groups(['..A..', '.....', 'B....', '.....', 'B.A..', '.....', '..A..', '.....', '.....'])
  const frame = check(input, { edgeReach: 1, fillHoles: false })
  assert.equal(input.frames[0].observations[0].cells.length, 3)
  assert.equal(input.frames[0].observations[1].cells.length, 2)
  assert.equal(frame.labels[0], 0, 'The long left edge cannot enlarge B before its conflict with the top A edge')
  assert.equal(frame.labels[5], 1)
  assert(frame.labels.slice(0, 5).every(label => label === 0))
  for (const index of [9, 14, 19, 24, 29, 34, 39, 44, 41, 42, 43]) {
    assert.equal(frame.labels[index], -1, 'Inferred corners never qualify originally empty bottom or right edges')
  }
})

test('new contested-edge expansion preserves prior bounded foreground support', () => {
  const input = groups([...Array(9).fill('AAAAAABBBB'), 'AAAAABBB..'])
  const frame = check(input)
  assert.equal(input.frames[0].observations[0].cells.length, 59)
  assert.equal(input.frames[0].observations[1].cells.length, 39)
  assert.equal(frame.labels[98], 1, 'The larger bottom-edge fallback cannot replace B inferred by the existing right-edge ray')
  assert.equal(frame.provenance[98], 3)
  assert.deepEqual(frame.counts, { measured: 98, holes: 0, border: 2, unknown: 0 })
})

test('a prior single-edge corner owner outranks a newly eligible competing edge', () => {
  const input = groups([...Array(9).fill('AAAAAABBBB'), 'AAAAABBB..'])
  const frame = check(input)
  assert.equal(frame.labels[99], 1, 'Right edge already establishes B; the previously blocked bottom edge must not retarget its corner')
  assert.equal(frame.provenance[99], 3)
  const disabled = check(input, { fillEdges: false })
  assert.equal(disabled.labels[99], -1)
})

test('a unanimous edge overrides weaker inward-ray proposals from a different interior layer', () => {
  const input = groups(['.....A......', '.BBBBBBBBBB.', ...Array(6).fill('............')])
  const frame = check(input, { fillHoles: false })
  assert(frame.labels.slice(0, 12).every(label => label === 0))
  assert(frame.labels.slice(13, 23).every(label => label === 1), 'The conflicting interior measurements remain intact')
})

test('mixed edges choose an existing owner while completely unmeasured edges need independent fallback support', () => {
  const mixed = check(groups(['A...B', ...Array(4).fill('.....')]), { edgeReach: 1 })
  assert.deepEqual([...mixed.labels.slice(1, 4)], [0, 0, 0])
  const empty = check(groups(['.....', '.....', '..A..', '.....', '.....']), { edgeReach: 1 })
  assert.equal(empty.counts.border, 0); assert.equal(empty.counts.holes, 0)
})

test('competing edge owners resolve corners deterministically before filling the enclosed interior', () => {
  const input = groups(['..A..', '.....', 'B...C', '.....', '..D..'])
  const frame = check(input, { edgeReach: 1 })
  for (const [corner, owner] of [[0, 0], [4, 0], [20, 1], [24, 2]]) {
    assert.equal(frame.labels[corner], owner); assert.equal(frame.provenance[corner], 3)
  }
  assert.deepEqual([...frame.labels.slice(0, 5)], [0, 0, 0, 0, 0])
  assert.deepEqual([...frame.labels.slice(20, 25)], [1, 3, 3, 3, 2])
  assert.equal(frame.counts.border, 12); assert.equal(frame.counts.holes, 9)
  assert.equal(frame.labels[12], 0, 'The now enclosed mixed hole uses the same frozen-size tie rule')
})

test('hole filling runs after edge completion while preserving separate inference provenance', () => {
  const input = groups(['..A..', '.....', 'A...A', '.....', '..A..'])
  const completed = check(input, { edgeReach: 1 })
  assert(completed.labels.every(label => label === 0))
  assert.deepEqual(completed.counts, { measured: 4, border: 12, holes: 9, unknown: 0 })
  for (const index of [6, 7, 8, 11, 12, 13, 16, 17, 18]) assert.equal(completed.provenance[index], 2)
  const edgesOnly = check(input, { fillHoles: false, edgeReach: 1 })
  assert.deepEqual(edgesOnly.counts, { measured: 4, border: 12, holes: 0, unknown: 9 })
  for (const options of [{ fillEdges: false }, { edgeReach: 0 }]) {
    const disabled = check(input, options)
    assert.deepEqual(disabled.labels, input.frames[0].labels)
    assert.equal(disabled.counts.border, 0); assert.equal(disabled.counts.holes, 0)
  }
})

test('repeated hole completion fills a mixed interior but retains the measured minority on a qualified edge', () => {
  const input = groups(['AA.BA..', '.......', '.......', 'A.....A', '.......', '.......', '...A...'], [3])
  const frame = check(input, { edgeReach: 1 })
  assert.equal(frame.labels[3], 1); assert.equal(frame.provenance[3], 1)
  assert.deepEqual(frame.counts, { measured: 7, border: 17, holes: 25, unknown: 0 })
  assert.equal(frame.labels[24], 0, 'Only previously unknown cells inherit the larger boundary layer')
})

test('hole completion reaches a fixed point across single and mixed owners without consuming open components', () => {
  const enclosed = check(groups(['AAAAAAAAAAA', 'A..AAA..ABA', 'A..AAA..ABA', 'AAAAAAAAAAA',
    'A.........A', 'A....B....A', 'A.........A', 'AAAAAAAAAAA']), { fillEdges: false })
  assert.equal(enclosed.counts.holes, 34)
  assert.equal(enclosed.counts.unknown, 0, 'The lower mixed component inherits the larger measured layer A')
  const open = check(groups(['.AAAA', 'A.AAA', 'AA.AA', 'AAAAA', 'AAAAA']), { fillEdges: false })
  assert.equal(open.counts.holes, 0); assert.equal(open.counts.unknown, 3)
})

test('an entirely unknown frame and isolated sparse patches cannot claim the viewport', () => {
  for (const patch of ['.', 'A', 'AA', 'AAA']) {
    const rows = Array.from({ length: 20 }, (_, y) => y === 10 ? `.${patch}`.padEnd(20, '.') : '.'.repeat(20))
    const frame = check(groups(rows))
    assert.equal(frame.counts.holes, 0); assert.equal(frame.counts.border, 0)
  }
})

test('edge rays stop at the first measured label and cannot overwrite another layer', () => {
  const frame = check(groups(Array.from({ length: 10 }, (_, y) => y === 5 ? '..B..AAA' : '..AAAAAA')))
  assert.equal(frame.labels[42], 1)
  assert.equal(frame.labels[40], -1, 'No expansion across the minority first-anchor layer')
  assert.equal(frame.labels[41], -1)
  assert.equal(frame.labels[0], 0)
})

test('a rival at the clearance boundary prevents edge filling nearby', () => {
  const rows = Array.from({ length: 10 }, (_, y) => y === 5 ? '..BAAAAA' : '..AAAAAA')
  const frame = check(groups(rows))
  assert.equal(frame.labels[4 * 8], -1, 'Rival Chebyshev distance equals the owner distance')
  assert.equal(frame.labels[3 * 8 + 1], -1, 'Rival distance equals owner distance plus one')
  assert.equal(frame.labels[0], 0, 'Farther uncontested rays can still expand')
})

test('bounded fallback accepts 90 percent ownership but refuses broader competition', () => {
  const make = (rivalRows: number) => groups(Array.from({ length: 10 }, (_, y) => `..${(y >= 10 - rivalRows ? 'B' : 'A').repeat(6)}`))
  assert.equal(check(make(1)).labels[0], 0)
  const refused = check(make(2))
  assert.equal(refused.labels[4 * 8], -1, 'Over ten percent rival votes disables the left-edge fallback')
  assert.equal(refused.counts.border, 4, 'Independent unanimous top and bottom edges still complete')
})

test('bounded fallback needs anchors on half the edge lines and three coherent winning anchors', () => {
  const make = (lines: number) => groups(Array.from({ length: 8 }, (_, y) => y > 0 && y <= lines ? '..AAAAAA..' : '..........'))
  assert.equal(check(make(3), { edgeReach: 2 }).labels[10], -1)
  assert.equal(check(make(4), { edgeReach: 2 }).labels[10], 0)
  const weak = make(6)
  for (const index of weak.frames[0].observations[0].cells) weak.frames[0].confidence[index] = 1
  assert.equal(check(weak).counts.border, 0)
  weak.frames[0].confidence[12] = 2; weak.frames[0].confidence[22] = 2
  assert.equal(check(weak).counts.border, 0)
  weak.frames[0].confidence[32] = 2
  assert(check(weak).counts.border > 0)
})

test('edge reach bounds the inward fallback, not the length of a unanimous edge', () => {
  const input = groups(Array(8).fill('.....AAAAA'))
  const bounded = check(input, { edgeReach: 4 })
  assert.equal(bounded.counts.border, 10, 'The unanimous top and bottom edges complete their full length')
  assert.equal(bounded.labels[10], -1, 'The unsupported left side is deeper than the fallback reach')
  assert.equal(check(input, { edgeReach: 5 }).counts.border, 40)
  assert.equal(check(input, { edgeReach: 0 }).counts.border, 0)
})

test('enclosed inferences cannot create new edge votes or confidence', () => {
  const input = groups(['..AAAAAA', '..A...AA', '..A...AA', '..A...AA', '..AAAAAA', '........', '........', '........'])
  const withHoles = check(input, { edgeReach: 2 }), noHoles = check(input, { fillHoles: false, edgeReach: 2 })
  assert(withHoles.counts.holes > 0)
  assert.deepEqual(withHoles.observations.map(o => o.borderCells), noHoles.observations.map(o => o.borderCells))
})

test('turning both passes off exactly preserves raw labels with measured provenance', () => {
  const input = groups(['..AAAAA', '..A..AA', '..AAAAA', '..AAAAA'])
  const frame = check(input, { fillHoles: false, fillEdges: false })
  assert.deepEqual(frame.labels, input.frames[0].labels)
  assert.equal(frame.counts.holes, 0); assert.equal(frame.counts.border, 0)
})

test('partial last cells use the same topology without inventing an extra row or column', () => {
  const input = groups(['AAA..', 'AAA..', 'AAA..', 'AAA..', 'AAA..'])
  input.width -= 3; input.height -= 2
  const frame = check(input)
  assert.equal(frame.labels.length, 25); assert.equal(frame.counts.border, 10)
})

test('rotating the input preserves ownership and inference reasons regardless of edge order', () => {
  let rows = ['...AAAAAAA', '..AAAAAAAA', '..AAA.AAAA', '..AAAAAAAA', '..AAAAA.AA', '..AAAAAAAA', '..AAAAABBB', '...AAAABBB']
  const rotate = <T>(values: T[][]): T[][] => values[0].map((_, x) => values.map(row => row[x]).reverse())
  let previous = check(groups(rows))
  for (let turn = 0; turn < 4; turn++) {
    const columns = rows[0].length
    const matrix = (values: ArrayLike<number>) => rows.map((_, y) => Array.from(values).slice(y * columns, (y + 1) * columns))
    const expectedLabels = rotate(matrix(previous.labels)).flat(), expectedReasons = rotate(matrix(previous.provenance)).flat()
    rows = rotate(rows.map(row => [...row])).map(row => row.join(''))
    previous = check(groups(rows))
    assert.deepEqual([...previous.labels], expectedLabels)
    assert.deepEqual([...previous.provenance], expectedReasons)
  }
})

test('completion is frame-local and never fabricates an outgoing final frame', () => {
  const input = groups(['..AAA', '..AAA', '..AAA', '..AAA'])
  const previous = structuredClone(input.frames[0]), next = structuredClone(input.frames[0])
  input.frames = [previous, { ...next, frame: 1 }]; input.frameCount = 3
  const result = completeFrameVectorSupport(input)
  assert.equal(result.frames.length, 2)
  assert.deepEqual(result.frames[0].labels, result.frames[1].labels)
})

test('malformed grouping geometry, identities, support and settings are rejected', () => {
  for (const edgeReach of [-1, .5, 33, NaN, Infinity]) assert.throws(() => completeFrameVectorSupport(groups(['AAA']), { edgeReach }), RangeError)
  assert.throws(() => completeFrameVectorSupport(groups(['AAA']), { fillHoles: 1 as unknown as boolean }), TypeError)
  for (const edit of [
    (input: FrameVectorGroups) => { input.width = 0 },
    (input: FrameVectorGroups) => { input.frameCount = 3 },
    (input: FrameVectorGroups) => { input.frames[0].frame = 1 },
    (input: FrameVectorGroups) => { input.frames[0].labels = new Int32Array(1) },
    (input: FrameVectorGroups) => { input.frames[0].observations.push(input.frames[0].observations[0]) },
    (input: FrameVectorGroups) => { input.frames[0].observations[0].cells.push(0) },
    (input: FrameVectorGroups) => { input.frames[0].labels[0] = 5 },
    (input: FrameVectorGroups) => { input.frames[0].confidence[0] = 0 },
    (input: FrameVectorGroups) => { input.frames[0].labels[1] = -2 },
  ]) {
    const input = groups(['A.A', 'AAA']); edit(input)
    assert.throws(() => completeFrameVectorSupport(input), RangeError)
  }
})
