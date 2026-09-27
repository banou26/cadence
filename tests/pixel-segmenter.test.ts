import assert from 'node:assert/strict'
import { test } from 'node:test'
import { initOpenCV } from '@banou/opencv-wasm'
import { closeMask, colourClasses, dropSpecks, fillHoles, plateByVote, pointFrames, quantile, resolvePlates, timelinePieces, type ColourClass, type Piece } from '../src/pixel-segmenter.ts'

await initOpenCV()

const piece = (from: number, to: number, vote: number, color: [number, number, number]): Piece => ({ from, to, frames: to - from + 1, vote, color })
const grey = (v: number): [number, number, number] => [v, v, v]

test('a timeline is cut at its changes and where the point is unseen, each piece voted and coloured by its frames', () => {
  const seen = [1, 1, 1, 1, 0, 1, 1], split = [0, 0, 1, 0, 0, 0, 1]
  const votes = [255, 51, 102, 102, 0, 204, 0], colors = [10, 10, 10, 20, 20, 20, 90, 90, 90, 100, 100, 100, 0, 0, 0, 50, 50, 50, 60, 60, 60]
  const pieces = timelinePieces(7, seen, split, votes, colors)
  assert.deepEqual(pieces.map(p => [p.from, p.to, p.frames]), [[0, 1, 2], [2, 3, 2], [5, 5, 1], [6, 6, 1]])
  assert.deepEqual(pieces[0].color, [15, 15, 15])
  assert.ok(Math.abs(pieces[0].vote - 0.6) < 1e-9)
  // The median of the frames' values instead of their mean: 255 and 51 over two frames, the rank rule takes the upper.
  assert.ok(Math.abs(timelinePieces(7, seen, split, votes, colors, 0.5)[0].vote - 1) < 1e-9)
  assert.equal(quantile([3, 1, 2], 0), 1)
  assert.equal(quantile([3, 1, 2], 0.5), 2)
})

test('pieces within the tolerance share a colour class, voted by their frames', () => {
  const classes = colourClasses([piece(0, 3, 0.2, grey(100)), piece(4, 4, 0.9, grey(30)), piece(5, 6, 0.8, grey(110))], 12)
  assert.equal(classes.length, 2)
  assert.deepEqual(classes[0].members, [0, 2])
  assert.ok(Math.abs(classes[0].vote - (0.2 * 4 + 0.8 * 2) / 6) < 1e-9)
  assert.equal(colourClasses([piece(0, 3, 0.2, grey(100)), piece(5, 6, 0.8, grey(113))], 12).length, 2)
})

test('the plate is the least voted colour under the vote, none when the network calls every colour drawing', () => {
  const classes = (votes: number[]): ColourClass[] => votes.map((vote, i) => ({ color: grey(40 * i), frames: 3, vote, members: [i] }))
  assert.equal(plateByVote(classes([0.9, 0.1, 0.7]), 0.4), 1)
  assert.equal(plateByVote(classes([0.9, 0.5, 0.7]), 0.4), -1)
  assert.equal(plateByVote(classes([0.3]), 0.4), 0)
  assert.equal(plateByVote(classes([0.45]), 0.4), -1)
  assert.equal(plateByVote([], 0.4), -1)
})

test('a point shows a drawing on the frames of every class but the plate, and each frame carries its class vote', () => {
  const pieces = [piece(0, 2, 0.1, grey(200)), piece(3, 4, 0.9, grey(20)), piece(6, 7, 0.1, grey(205))], classes = colourClasses(pieces, 12)
  const { label, vote } = pointFrames(9, pieces, classes, plateByVote(classes, 0.4))
  assert.deepEqual([...label], [0, 0, 0, 1, 1, 0, 0, 0, 0])
  assert.deepEqual([...vote], [25, 25, 25, 229, 229, 0, 25, 25, 0])
  assert.deepEqual([...pointFrames(9, pieces, classes, -1).label], [1, 1, 1, 1, 1, 0, 1, 1, 0])
})

test('a bridged gap takes the colour that continues the known scenery as its plate, one point after another', () => {
  // A 4 by 2 grid. Row 0: K known scenery (grey 100); A and B change between about 100 and 30, both voted drawing, the
  // scenery a little less; F changes too but its least voted colour (160) continues nothing. Row 1: S shows only 100
  // (one colour, never decided here), V is 100 and 30 but even its least voted colour is over the vote bound.
  const width = 4, height = 2, index = Int32Array.from([-1, 0, 1, 2, 3, 4, -1, -1]), points = [1, 2, 3, 4, 5]
  const two = (a: number, b: number, va: number, vb: number): ColourClass[] => [{ color: grey(a), frames: 5, vote: va, members: [0] }, { color: grey(b), frames: 5, vote: vb, members: [1] }]
  const classes = [two(100, 30, 0.6, 0.95), two(104, 30, 0.7, 0.9), two(160, 30, 0.5, 0.9), [{ color: grey(100), frames: 10, vote: 0.6, members: [0] }], two(100, 30, 0.92, 0.95)]
  const options = { seed: 0.25, tolerance: 8, vote: 0.9 }, run = (plates: Int16Array, known: Uint8Array, list = classes) => {
    const knownColor = new Float32Array(width * height * 3)
    known.forEach((v, a) => { if (v) knownColor.set(grey(100), a * 3) })
    return resolvePlates(width, height, index, points, list, plates, known, knownColor, options)
  }
  const plates = Int16Array.from([-1, -1, -1, -1, -1]), known = Uint8Array.from([1, 0, 0, 0, 0, 0, 0, 0])
  assert.equal(run(plates, known), 2)
  assert.deepEqual([...plates], [0, 0, -1, -1, -1])
  assert.deepEqual([...known], [1, 1, 1, 0, 0, 0, 0, 0])
  // Without the chain's start nothing is decided: no known point touches the gap.
  assert.equal(run(Int16Array.from([-1, -1, -1, -1, -1]), new Uint8Array(8)), 0)
  // A changing point whose own plate is voted under the seed is known too, and passes its colour on.
  const seeded = Int16Array.from([0, -1, -1, -1, -1])
  assert.equal(run(seeded, new Uint8Array(8), [two(100, 30, 0.1, 0.95), ...classes.slice(1)]), 1)
  assert.equal(seeded[1], 0)
})

test('with any class, the plate is the colour that continues the known scenery even when the network bridges it hardest', () => {
  // A 2 by 1 grid: K known scenery (grey 100) beside a point that shows the scenery (voted 0.8, the network bridging a
  // gap between figures) and a passing figure's colour voted less (0.7).
  const index = Int32Array.from([-1, 0]), classes: ColourClass[][] = [[{ color: grey(101), frames: 20, vote: 0.8, members: [0] }, { color: grey(30), frames: 5, vote: 0.7, members: [1] }]]
  const run = (anyClass: boolean) => {
    const plates = Int16Array.from([-1]), knownColor = new Float32Array(6)
    knownColor.set(grey(100), 0)
    resolvePlates(2, 1, index, [1], classes, plates, Uint8Array.from([1, 0]), knownColor, { seed: 0.25, tolerance: 8, vote: 0.9, anyClass })
    return plates[0]
  }
  assert.equal(run(false), -1, 'the least voted colour (30) continues nothing')
  assert.equal(run(true), 0)
})

/** A 2 px tent (a [1 2 1] / 4 blur along each axis) of a hard mask, the soft edge of a real frame. */
const tent = (hard: Float32Array, width: number, height: number) => {
  const rows = new Float32Array(hard.length), out = new Float32Array(hard.length), at = (v: Float32Array, x: number, y: number) => v[Math.min(height - 1, Math.max(0, y)) * width + Math.min(width - 1, Math.max(0, x))]
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) rows[y * width + x] = (at(hard, x - 1, y) + 2 * at(hard, x, y) + at(hard, x + 1, y)) / 4
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) out[y * width + x] = (at(rows, x, y - 1) + 2 * at(rows, x, y) + at(rows, x, y + 1)) / 4
  return out
}

test('a hole the figure frames is filled only where the network votes drawing, the gap it bridges stays plate', () => {
  // A ring figure (outline 20 on a 200 background) framing a 6 by 6 gap, rendered soft. An arm redrawn on threes
  // covers the gap's left half on frames 3 to 5, so the gap's points change; the network votes the figure 0.9 and
  // the gap 0.2 (it half bridges it). A second ring frames a flat fill of the figure's own (colour 150) that the
  // network is unsure of (0.35) and that the arm also crosses. The per point rule leaves both as holes on frame 0.
  const width = 34, height = 14, frames = 9, size = width * height
  const ring = (x0: number, inner: number) => (x: number, y: number) => x >= x0 && x < x0 + inner + 4 && y >= 2 && y < 2 + inner + 4 && !(x >= x0 + 2 && x < x0 + inner + 2 && y >= 4 && y < inner + 4)
  const gapRing = ring(2, 6), fillRing = ring(18, 6), inGap = (x: number, y: number) => x >= 4 && x < 10 && y >= 4 && y < 10, inFill = (x: number, y: number) => x >= 20 && x < 26 && y >= 4 && y < 10
  const arm = (t: number) => (x: number, y: number) => t >= 3 && t <= 5 && ((x >= 4 && x < 7) || (x >= 20 && x < 23)) && y >= 4 && y < 10
  const color = new Float32Array(frames * size), vote = new Uint8Array(frames * size)
  for (let t = 0; t < frames; t++) {
    const value = new Float32Array(size)
    for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
      const p = y * width + x, ink = gapRing(x, y) || fillRing(x, y) || arm(t)(x, y)
      value[p] = ink ? 20 : inFill(x, y) ? 150 : 200
      vote[t * size + p] = ink ? 230 : inGap(x, y) ? 51 : inFill(x, y) ? 89 : 10
    }
    color.set(tent(value, width, height), t * size)
  }
  // Every point's timeline, cut where its colour moves by over 10 codes (a dense change), then the per point labels.
  const label = new Uint8Array(frames * size), own = new Uint8Array(frames * size)
  for (let p = 0; p < size; p++) {
    const seen = new Uint8Array(frames).fill(1), split = new Uint8Array(frames), votes = new Uint8Array(frames), colors = new Float32Array(frames * 3)
    for (let t = 0; t < frames; t++) {
      votes[t] = vote[t * size + p]; colors.fill(color[t * size + p], t * 3, t * 3 + 3)
      if (t && Math.abs(color[t * size + p] - color[(t - 1) * size + p]) > 10) split[t] = 1
    }
    const pieces = timelinePieces(frames, seen, split, votes, colors), classes = colourClasses(pieces, 12), frame = pointFrames(frames, pieces, classes, plateByVote(classes, 0.4))
    for (let t = 0; t < frames; t++) { label[t * size + p] = frame.label[t]; own[t * size + p] = frame.vote[t] }
  }
  const mask = label.slice(0, size), votes0 = own.slice(0, size), gapPoint = 5 * width + 6, fillPoint = 5 * width + 22
  assert.equal(mask[gapPoint], 0)
  assert.equal(mask[fillPoint], 0)
  const blind = fillHoles(mask, width, height, 100)
  assert.equal(blind[gapPoint], 1, 'the blind fill drags the framed gap into the figure')
  const ruled = fillHoles(mask, width, height, 100, votes0.map(v => Number(v >= 0.3 * 254)))
  assert.equal(ruled[gapPoint], 0, 'the gap the network votes under the threshold stays plate')
  assert.equal(ruled[fillPoint], 1, 'the figure\'s own fill it is unsure of joins')
  let gapTaken = 0, fillTaken = 0
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) { const p = y * width + x; if (inGap(x, y) && ruled[p]) gapTaken++; if (inFill(x, y) && ruled[p]) fillTaken++ }
  assert.ok(gapTaken <= 8, `the gap's inner pixels stay out, its soft rim aside (${gapTaken} of 36 taken)`)
  assert.equal(fillTaken, 36)
  // The background round the figure is one large component and never a hole.
  assert.equal(ruled[0], 0)
  assert.equal(fillHoles(mask, width, height, 30)[fillPoint], 0, 'a hole over the area limit stays open')
})

test('a closing fills a crack, and with a vote map only where it allows', () => {
  const width = 12, height = 9, mask = new Uint8Array(width * height)
  for (let y = 1; y < 8; y++) for (let x = 1; x < 11; x++) if (x !== 6) mask[y * width + x] = 1
  const crack = 4 * width + 6
  assert.equal(closeMask(mask, width, height, 1)[crack], 1)
  const allow = new Uint8Array(width * height).fill(1)
  allow[crack] = 0
  const ruled = closeMask(mask, width, height, 1, allow)
  assert.equal(ruled[crack], 0)
  assert.equal(ruled[3 * width + 6], 1)
  assert.deepEqual(closeMask(mask, width, height, 0), mask)
})

test('specks up to the area limit are dropped, larger parts kept whole', () => {
  const width = 10, height = 6, mask = new Uint8Array(width * height)
  mask[1 * width + 1] = 1
  mask[1 * width + 4] = 1; mask[2 * width + 5] = 1
  for (let y = 2; y < 6; y++) for (let x = 7; x < 10; x++) mask[y * width + x] = 1
  const kept = dropSpecks(mask, width, height, 2)
  assert.equal(kept[1 * width + 1], 0)
  assert.equal(kept[1 * width + 4] + kept[2 * width + 5], 0, 'a diagonal pair is one 8-connected speck')
  assert.equal(kept.reduce((s, v) => s + v, 0), 12)
  assert.equal(dropSpecks(mask, width, height, 0).reduce((s, v) => s + v, 0), 15)
})
