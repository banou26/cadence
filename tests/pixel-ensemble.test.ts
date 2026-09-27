import assert from 'node:assert/strict'
import { test } from 'node:test'
import { agreement, carvePlate, characterShare, colourClasses, combineVotes, dropSpecks, erode, holeBlends, outsideRings, plateClass, propagatePlate, rampGrow, redrawShare, sceneryColoured, type Piece } from '../src/pixel-ensemble.ts'

const piece = (frames: number, color: [number, number, number], seg: number, sam: number): Piece => ({ from: 0, to: frames - 1, frames, seg, sam, color })

test('colour classes group pieces within the tolerance and weight votes by frames', () => {
  const classes = colourClasses([piece(10, [100, 100, 100], 0.2, 0), piece(5, [108, 95, 104], 0.8, 1), piece(3, [200, 50, 50], 1, 1)], 12)
  assert.equal(classes.length, 2)
  assert.deepEqual(classes[0].members, [0, 1])
  assert.ok(Math.abs(classes[0].seg - (0.2 * 10 + 0.8 * 5) / 15) < 1e-9)
  assert.ok(Math.abs(classes[0].sam - 5 / 15) < 1e-9)
  assert.equal(colourClasses([piece(10, [100, 100, 100], 0, 0), piece(5, [113, 100, 100], 0, 0)], 12).length, 2)
})

test('the plate is the least voted class under the vote, and none when every class is voted a drawing', () => {
  const snow = piece(40, [230, 230, 235], 0.1, 0), robe = piece(20, [120, 30, 30], 0.95, 1)
  const classes = colourClasses([robe, snow], 12)
  assert.deepEqual(classes[plateClass(classes, 'mean', 0.5)].color, snow.color)
  assert.equal(plateClass(colourClasses([robe, piece(10, [60, 20, 20], 0.9, 0.9)], 12), 'mean', 0.5), -1)
  // A class the segmenter bridges and the tracker leaves out averages under the vote.
  assert.equal(plateClass(colourClasses([piece(30, [110, 80, 50], 0.85, 0.05), robe], 12), 'mean', 0.5), 0)
  assert.equal(plateClass(colourClasses([piece(30, [110, 80, 50], 0.85, 0.05), robe], 12), 'seg', 0.5), -1)
  assert.equal(combineVotes(0.8, 0.2, 'min'), 0.2)
  assert.equal(combineVotes(0.8, 0.2, 'max'), 0.8)
})

test('agreement tells both drawing, both plate and a split', () => {
  assert.equal(agreement(0.9, 0.9, 0.4, 0.5), 'drawing')
  assert.equal(agreement(0.1, 0.2, 0.4, 0.5), 'plate')
  assert.equal(agreement(0.9, 0.1, 0.4, 0.5), 'split')
  assert.equal(agreement(0.1, 0.9, 0.4, 0.5), 'split')
  // Hysteresis: a loose tracker bridging a gap the strict one leaves out is plate when the segmenter agrees.
  assert.equal(agreement(0.1, 0.9, 0.4, 0.5, 0.1), 'plate')
  assert.equal(agreement(0.9, 0.9, 0.4, 0.5, 0.1), 'drawing')
  const classes = colourClasses([{ ...piece(10, [1, 1, 1], 0, 1), strict: 0 }, { ...piece(10, [2, 2, 2], 0, 1), strict: 1 }], 12)
  assert.equal(classes[0].strict, 0.5)
})

test('the plate grows from the known plate into disputed points of its colour, within the tolerance and the reach', () => {
  // A row: known plate at x 0, disputed points of the plate's colour drifting 3 codes a step at x 1 to 4, a disputed
  // point of another colour at x 5, a disputed plate coloured point at x 6 cut off by it.
  const width = 7, known = new Uint8Array(width), color = new Float32Array(width * 3)
  known[0] = 1; color.set([100, 100, 100], 0)
  const colours: number[][][] = [[], [[103, 100, 100]], [[106, 100, 100]], [[109, 100, 100]], [[112, 100, 100]], [[40, 40, 40]], [[100, 100, 100]]]
  const chosen = propagatePlate(width, 1, known, color, a => colours[a], 4)
  assert.deepEqual([...chosen], [-1, 0, 0, 0, 0, -1, -1])
  // Two candidates: the one continuing the plate is chosen.
  const two = propagatePlate(2, 1, Uint8Array.from([1, 0]), Float32Array.from([100, 100, 100, 0, 0, 0]), a => (a === 1 ? [[20, 20, 20], [101, 99, 100]] : []), 4)
  assert.equal(two[1], 1)
  // Reach: only two steps from the known plate.
  assert.deepEqual([...propagatePlate(width, 1, known, color, a => colours[a], 4, 2)], [-1, 0, 0, -1, -1, -1, -1])
  // Tolerance: a 3 code step is too far at 2.
  assert.deepEqual([...propagatePlate(width, 1, known, color, a => colours[a], 2)], [-1, -1, -1, -1, -1, -1, -1])
})

/** A frame rendered soft: the drawing (colour `ink`) covers the columns in `spans` (continuous, px) over `scenery`, the coverage filtered by a tent 2 px wide. */
const softFrame = (width: number, height: number, spans: [number, number][], ink: number, scenery: number) => {
  const alpha = new Float64Array(width), rgba = new Uint8Array(width * height * 4)
  for (let x = 0; x < width; x++) {
    // Coverage of [x, x + 1) by the spans, filtered by a tent of half width 1: sampled finely.
    let sum = 0, weight = 0
    for (let s = -1; s <= 1; s += 0.01) {
      const w = 1 - Math.abs(s), c = x + 0.5 + s
      sum += w * Number(spans.some(([a, b]) => c >= a && c < b)); weight += w
    }
    alpha[x] = sum / weight
  }
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    const v = Math.round(alpha[x] * ink + (1 - alpha[x]) * scenery), p = (y * width + x) * 4
    rgba[p] = v; rgba[p + 1] = v; rgba[p + 2] = v; rgba[p + 3] = 255
  }
  return { alpha, rgba }
}

test('the edge step takes the anti-aliased ramp and leaves the scenery beside it', () => {
  const width = 30, height = 5, { alpha, rgba } = softFrame(width, height, [[10, 18]], 40, 220)
  const mask = new Uint8Array(width * height)
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) mask[y * width + x] = Number(alpha[x] >= 0.9)
  const grown = rampGrow(mask, rgba, width, height, { reach: 2, window: 2, minAlpha: 0.2, residual: 6, contrast: 30 })
  for (let x = 0; x < width; x++) {
    const y = 2, want = alpha[x] >= 0.2
    assert.equal(grown[y * width + x], Number(want), `column ${x} alpha ${alpha[x].toFixed(2)}`)
  }
})

test('the edge step never fills a framed gap: its middle shows the scenery, and only its blends join', () => {
  // Two drawings 5 px apart: the gap's middle pixel is the scenery's own colour.
  const width = 32, height = 5, { alpha, rgba } = softFrame(width, height, [[6, 13], [18, 25]], 40, 220)
  const mask = new Uint8Array(width * height)
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) mask[y * width + x] = Number(alpha[x] >= 0.9)
  const options = { reach: 2, window: 2, minAlpha: 0.2, residual: 6, contrast: 30 }
  const middle = 2 * width + 15
  assert.ok(alpha[15] < 0.05)
  assert.equal(rampGrow(mask, rgba, width, height, options)[middle], 0)
  // With the scenery behind estimated, the gap's blends join and its middle still does not.
  const behind = new Float32Array(width * height * 3).fill(220)
  const grown = rampGrow(mask, rgba, width, height, options, behind)
  assert.equal(grown[middle], 0)
  for (const x of [13, 17]) assert.equal(grown[2 * width + x], Number(alpha[x] >= 0.2), `column ${x} alpha ${alpha[x].toFixed(2)}`)
})

test('the edge step takes its scenery from farther out, never from a pixel as near the mask', () => {
  // Ink left of x 8, scenery of 130 beyond, one light speck of 220 on the first ring: the 130 pixel beside the speck is
  // the scenery itself, not a blend of the ink and the speck.
  const width = 20, height = 5, rgba = new Uint8Array(width * height * 4), mask = new Uint8Array(width * height)
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    const p = y * width + x, v = x < 8 ? 40 : x === 8 && y === 0 ? 220 : 130
    mask[p] = Number(x < 8); rgba.set([v, v, v, 255], p * 4)
  }
  const grown = rampGrow(mask, rgba, width, height, { reach: 1, window: 2, minAlpha: 0.2, residual: 6, contrast: 30 })
  assert.equal(grown[1 * width + 8], 0)
})

test('outside rings count 8-connected steps from the mask', () => {
  const mask = new Uint8Array(25)
  mask[12] = 1
  const ring = outsideRings(mask, 5, 5, 1)
  assert.equal(ring[12], 0)
  assert.equal(ring[6], 1)
  assert.equal(ring[0], 255)
})

test('specks under the area go, larger pieces stay', () => {
  const width = 20, height = 10, mask = new Uint8Array(width * height)
  mask[1 * width + 1] = 1; mask[1 * width + 2] = 1
  for (let y = 4; y < 9; y++) for (let x = 10; x < 15; x++) mask[y * width + x] = 1
  const kept = dropSpecks(mask, width, height, 5)
  assert.equal(kept[1 * width + 1], 0)
  assert.equal(kept[6 * width + 12], 1)
})

test('the redraw share counts transient points inside the eroded mask only', () => {
  const width = 30, height = 30, square = new Uint8Array(width * height)
  for (let y = 5; y < 25; y++) for (let x = 5; x < 25; x++) square[y * width + x] = 1
  const inside = erode(square, width, height, 3), ring = square.map((v, p) => v & (1 - inside[p]))
  // A drawing: its whole mask is transient at one frame. Scenery framed by a figure: transient only along its edge.
  assert.equal(redrawShare([square, square], [new Uint8Array(width * height), square], width, height, 3, 10), 1)
  assert.equal(redrawShare([square, square], [ring, ring], width, height, 3, 10), 0)
  assert.equal(inside[15 * width + 15], 1)
  assert.equal(inside[5 * width + 5], 0)
  assert.equal(inside[8 * width + 8], 1)
})

test('the carve frees pixels of the scenery colour behind them', () => {
  const rgba = Uint8Array.from([220, 220, 220, 255, 40, 40, 40, 255, 220, 220, 220, 255]), mask = Uint8Array.from([1, 1, 1])
  const behind = Float32Array.from([222, 219, 220, 222, 219, 220, Number.NaN, Number.NaN, Number.NaN])
  assert.deepEqual([...carvePlate(mask, rgba, behind, 6)], [0, 1, 1])
})

test('a small hole gives its blends to the mask and keeps its middle; a pixel outside every hole is left alone', () => {
  // Two drawings 5 px apart joined above and below, so the gap is a hole; soft columns as in the edge step's tests.
  const width = 32, height = 9, { alpha, rgba } = softFrame(width, height, [[6, 13], [18, 25]], 40, 220)
  const mask = new Uint8Array(width * height)
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) mask[y * width + x] = Number(alpha[x] >= 0.9 || ((y === 0 || y === height - 1) && x >= 6 && x < 25))
  const behind = new Float32Array(width * height * 3).fill(220), options = { reach: 3, window: 2, minAlpha: 0.2, residual: 6, contrast: 30 }
  const out = holeBlends(mask, rgba, width, height, options, behind, 100)
  const y = 4
  assert.equal(out[y * width + 15], 0)
  for (const x of [13, 17]) assert.equal(out[y * width + x], Number(alpha[x] >= 0.2), `column ${x} alpha ${alpha[x].toFixed(2)}`)
  // Outside the hole nothing changes, the outer ramp included (the edge step's job).
  const gap = (x: number) => x > 6 && x < 24 && alpha[x] < 0.9
  for (let yy = 0; yy < height; yy++) for (let x = 0; x < width; x++) if (yy === 0 || yy === height - 1 || !gap(x)) assert.equal(out[yy * width + x], mask[yy * width + x], `pixel ${x},${yy}`)
  assert.ok(rampGrow(mask, rgba, width, height, options).some((v, p) => v !== mask[p] && !gap(p % width)))
  // A hole larger than the area is left alone: its blend at x 12 joins only under the larger area.
  assert.ok(alpha[12] >= 0.2 && alpha[12] < 0.9)
  assert.equal(out[y * width + 12], 1)
  assert.equal(holeBlends(mask, rgba, width, height, options, behind, 10)[y * width + 12], 0)
})

/** A soft frame in colour: each span covers its columns with its colour over `scenery`, coverage filtered by a tent 2 px wide; rows in `bars` are covered by `barColor` across [from, to). */
const softColour = (width: number, height: number, spans: { from: number; to: number; color: number[] }[], scenery: number[], bars: { rows: number[]; from: number; to: number; color: number[] }) => {
  const rgba = new Uint8Array(width * height * 4), alpha = new Float64Array(width * height)
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    const onBar = bars.rows.includes(y)
    let a = 0, c = [0, 0, 0]
    if (onBar && x >= bars.from && x < bars.to) { a = 1; c = bars.color } else {
      let sum = 0, weight = 0
      const mix = [0, 0, 0]
      for (let s = -1; s <= 1; s += 0.01) {
        const w = 1 - Math.abs(s), at = x + 0.5 + s, span = spans.find(sp => at >= sp.from && at < sp.to)
        weight += w
        if (span) { sum += w; for (let k = 0; k < 3; k++) mix[k] += w * span.color[k] }
      }
      a = sum / weight; c = sum ? mix.map(v => v / sum) : [0, 0, 0]
    }
    alpha[y * width + x] = a
    for (let k = 0; k < 3; k++) rgba[(y * width + x) * 4 + k] = Math.round(a * c[k] + (1 - a) * scenery[k])
    rgba[(y * width + x) * 4 + 3] = 255
  }
  return { rgba, alpha }
}

test('a small hole never gains a pixel of the scenery it shows, even when the scenery estimated behind it is another colour', () => {
  // market-pan frame 70, the gap between the woman's leg and her sword: snow round her and in the gap, a tan leg, a
  // sword with a bright edge, and the scenery behind estimated from the nearest certain plate, a grey across the figure.
  const width = 70, height = 14, snow = [225, 221, 218], tan = [170, 140, 110], edge = [250, 248, 245], dark = [40, 35, 30]
  const spans = [{ from: 26, to: 34, color: tan }, { from: 38.5, to: 41, color: edge }, { from: 41, to: 47, color: dark }]
  const { rgba, alpha } = softColour(width, height, spans, snow, { rows: [0, 1, height - 2, height - 1], from: 26, to: 47, color: dark })
  const mask = Uint8Array.from(alpha, a => Number(a >= 0.9))
  const behind = new Float32Array(width * height * 3)
  for (let p = 0; p < width * height; p++) behind.set([150, 150, 150], p * 3)
  const options = { reach: 3, window: 2, minAlpha: 0.3, residual: 10, contrast: 30 }
  const snowy = (p: number) => Math.max(...snow.map((v, k) => Math.abs(rgba[p * 4 + k] - v))) <= 4
  const gap = [...mask.keys()].filter(p => !mask[p] && p % width > 30 && p % width < 43 && Math.floor(p / width) > 1 && Math.floor(p / width) < height - 2)
  assert.ok(gap.some(snowy), 'the gap shows snow')
  // Before the fix the hole step took the estimate as the scenery, and a snow pixel read as a blend of the bright edge
  // and the grey estimate.
  const holes = Uint8Array.from(mask, (_, p) => Number(gap.includes(p)))
  const unfixed = rampGrow(mask, rgba, width, height, options, behind, holes)
  assert.ok(gap.some(p => snowy(p) && unfixed[p]), 'the estimate alone lets snow in')
  const out = holeBlends(mask, rgba, width, height, options, behind, 200)
  for (const p of gap) if (snowy(p)) assert.equal(out[p], 0, `snow pixel ${p % width},${Math.floor(p / width)} joined`)
  // The leg's own rim is still a blend of the leg and the snow the gap shows, so it joins.
  const rim = gap.filter(p => alpha[p] >= 0.4 && p % width < 36)
  assert.ok(rim.length > 0)
  for (const p of rim) assert.equal(out[p], 1, `rim pixel ${p % width} alpha ${alpha[p].toFixed(2)}`)
})

test('the scenery colour test needs `rank` scenery pixels of the colour, and never counts the mask\'s rim as scenery', () => {
  const width = 60, height = 20, rgba = new Uint8Array(width * height * 4), mask = new Uint8Array(width * height)
  const put = (x: number, y: number, c: number[]) => rgba.set([...c, 255], (y * width + x) * 4)
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) put(x, y, [200, 200, 200])
  // The mask: a block at x 20 to 39 of fill 100, and inside it a patch of 200 (the scenery's colour).
  for (let y = 5; y < 15; y++) for (let x = 20; x < 40; x++) { mask[y * width + x] = 1; put(x, y, x < 25 ? [200, 200, 200] : [100, 100, 100]) }
  const options = { clear: 2, radius: 30, rank: 20, tolerance: 8 }
  const plain = sceneryColoured(mask, rgba, width, height, options)
  assert.equal(plain[10 * width + 22], 1)
  assert.equal(plain[10 * width + 30], 0)
  // Only a few scenery pixels of the fill's colour: under `rank`, the fill is not the scenery's colour.
  for (let i = 0; i < 5; i++) put(2 + i, 1, [100, 100, 100])
  assert.equal(sceneryColoured(mask, rgba, width, height, options)[10 * width + 30], 0)
  for (let i = 0; i < 25; i++) put(2 + i, 1, [100, 100, 100])
  assert.equal(sceneryColoured(mask, rgba, width, height, options)[10 * width + 30], 1)
  // A rim of the fill's colour hugging the mask (1 px out) is within `clear` and is not scenery.
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) if (!mask[y * width + x]) put(x, y, [200, 200, 200])
  for (let x = 18; x < 42; x++) { put(x, 4, [100, 100, 100]); put(x, 15, [100, 100, 100]) }
  assert.equal(sceneryColoured(mask, rgba, width, height, options)[10 * width + 30], 0)
  assert.equal(sceneryColoured(mask, rgba, width, height, { ...options, clear: 0 })[10 * width + 30], 1)
})

test('the character share counts the mask pixels the segmenter calls a character, and skips the ones it did not see', () => {
  const masks = [Uint8Array.from([1, 1, 0, 1]), Uint8Array.from([1, 0, 0, 0])]
  const votes = [[0.9, 0.2, 1, Number.NaN], [0.5, 1, 1, 1]]
  assert.equal(characterShare(masks, (t, i) => votes[t][i]), 2 / 3)
  assert.equal(characterShare([new Uint8Array(4)], () => 1), 0)
  assert.equal(characterShare([Uint8Array.from([1])], () => 0.49), 0)
})

test('the scenery colour test reads its palette `radius` round the tile in every direction, all three channels, from `clear` px out', () => {
  // One tile column: the mask fills rows 32 to 47, the tile the query sits in, so every palette pixel lies above or below.
  const width = 16, height = 64, rgba = new Uint8Array(width * height * 4), mask = new Uint8Array(width * height)
  const put = (x: number, y: number, c: number[]) => rgba.set([...c, 255], (y * width + x) * 4)
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) { put(x, y, [30, 30, 30]); if (y >= 32 && y < 48) mask[y * width + x] = 1 }
  for (let y = 10; y < 20; y++) for (let x = 0; x < width; x++) put(x, y, [100, 100, 200])
  const options = { clear: 2, radius: 30, rank: 20, tolerance: 8 }, query = 40 * width + 8
  put(8, 40, [100, 100, 200])
  assert.equal(sceneryColoured(mask, rgba, width, height, options)[query], 1)
  // Red and green alike, blue 150 codes off: not the scenery's colour.
  put(8, 40, [100, 100, 50])
  assert.equal(sceneryColoured(mask, rgba, width, height, options)[query], 0)
  // A colour found only on the ring exactly `clear` px out (row 30, two steps above the mask) is the rim, not scenery.
  put(8, 40, [180, 60, 60])
  for (let x = 0; x < width; x++) put(x, 30, [180, 60, 60])
  assert.equal(sceneryColoured(mask, rgba, width, height, { ...options, rank: 1 })[query], 0)
  assert.equal(sceneryColoured(mask, rgba, width, height, { ...options, rank: 1, clear: 1 })[query], 1)
})
