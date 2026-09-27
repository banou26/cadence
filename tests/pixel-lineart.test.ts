import assert from 'node:assert/strict'
import { test } from 'node:test'
import { decideDefaults, decideRegion, evidenceDefaults, freeRegions, inkMap, lineRegions, plateDefaults, plateSample, regionDefaults, regionEvidence, worldPlate, type Decision, type RegionEvidence } from '../src/pixel-lineart.ts'

// Small RGBA pictures painted from a function of the pixel.
const paint = (width: number, height: number, colour: (x: number, y: number) => number[]) => {
  const rgba = new Uint8Array(width * height * 4)
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    const c = colour(x, y), p = y * width + x
    rgba.set([c[0], c[1], c[2], 255], p * 4)
  }
  return rgba
}
const wall = [200, 198, 195], grey = [150, 150, 152], dark = [40, 35, 30]
const labelAt = (labels: Int32Array, width: number, x: number, y: number) => labels[y * width + x]

test('ink is a thin dark stroke, never a dark fill', () => {
  // A 2 px dark line at x 10..11 and a 12 px dark fill from x 24 on, over a pale wall.
  const width = 40, height = 12, rgba = paint(width, height, x => (x === 10 || x === 11 || x >= 24 ? dark : wall))
  const ink = inkMap(rgba, width, height)
  assert.equal(ink[5 * width + 10], 1)
  assert.equal(ink[5 * width + 11], 1)
  assert.equal(ink[5 * width + 30], 0, 'the middle of a wide dark fill is not ink')
  assert.equal(ink[5 * width + 5], 0)
})

test('ink separates two fills of one colour, and a colour step separates two fills', () => {
  const width = 40, height = 12
  const inked = paint(width, height, x => (x === 19 || x === 20 ? dark : wall))
  const a = lineRegions(inked, inkMap(inked, width, height), width, height)
  assert.notEqual(labelAt(a.labels, width, 5, 5), labelAt(a.labels, width, 35, 5))
  assert.equal(labelAt(a.labels, width, 5, 5), labelAt(a.labels, width, 15, 8), 'a fill is one region')
  // No ink, a 50 code step between the wall and a grey fill.
  const stepped = paint(width, height, x => (x < 20 ? wall : grey)), none = new Uint8Array(width * height)
  const b = lineRegions(stepped, none, width, height)
  assert.notEqual(labelAt(b.labels, width, 5, 5), labelAt(b.labels, width, 35, 5))
  // A sharp 10 code step: within the spread of either side, but over the step a neighbour may take.
  const sharp = paint(width, height, x => (x < 20 ? wall : wall.map(v => v - 10)))
  const c = lineRegions(sharp, none, width, height)
  assert.notEqual(labelAt(c.labels, width, 5, 5), labelAt(c.labels, width, 35, 5))
  const d = lineRegions(sharp, none, width, height, { ...regionDefaults, step: 10 })
  assert.equal(labelAt(d.labels, width, 5, 5), labelAt(d.labels, width, 35, 5), 'premise: a step within the limit joins')
})

test('a slow gradient does not chain a fill into the scenery: the region keeps within its spread', () => {
  // 3 codes a pixel from the wall to 90 codes darker: every step joins, the far end lies 90 codes from the start.
  const width = 31, height = 6, rgba = paint(width, height, x => wall.map(v => v - 3 * x)), none = new Uint8Array(width * height)
  const loose = lineRegions(rgba, none, width, height, { ...regionDefaults, spread: 255 })
  assert.equal(labelAt(loose.labels, width, 0, 3), labelAt(loose.labels, width, 30, 3), 'premise: steps alone chain the gradient')
  const r = lineRegions(rgba, none, width, height)
  assert.notEqual(labelAt(r.labels, width, 0, 3), labelAt(r.labels, width, 30, 3))
})

test('the trapped ball: a 1 px break in a line does not merge the fills on its two sides', () => {
  // A vertical ink line at x 20 with a 1 px gap at y 10; the same wall colour on both sides.
  const width = 40, height = 21, rgba = paint(width, height, (x, y) => (x === 20 && y !== 10 ? dark : wall))
  const ink = Uint8Array.from({ length: width * height }, (_, p) => Number(p % width === 20 && Math.floor(p / width) !== 10))
  const open = lineRegions(rgba, ink, width, height, { ...regionDefaults, ball: 0 })
  assert.equal(labelAt(open.labels, width, 5, 3), labelAt(open.labels, width, 35, 3), 'premise: with no ball the break merges them')
  const r = lineRegions(rgba, ink, width, height)
  assert.notEqual(labelAt(r.labels, width, 5, 3), labelAt(r.labels, width, 35, 3))
  // The pixels next to the line join their own side's fill: the growth reaches them.
  assert.equal(labelAt(r.labels, width, 19, 3), labelAt(r.labels, width, 5, 3))
  assert.equal(labelAt(r.labels, width, 21, 3), labelAt(r.labels, width, 35, 3))
})

test('the growth toward the ink takes a pixel only within the step and the spread of the fill', () => {
  // A wall fill left of an ink line at x 20, with the column next to the line a blend 40 codes darker (the ramp of a
  // blurred line): the growth must not take the ramp into the fill.
  const width = 30, height = 12, rgba = paint(width, height, x => (x === 20 ? dark : x === 19 ? wall.map(v => v - 40) : wall))
  const ink = Uint8Array.from({ length: width * height }, (_, p) => Number(p % width === 20))
  const r = lineRegions(rgba, ink, width, height)
  assert.ok(labelAt(r.labels, width, 19, 5) > 0)
  assert.notEqual(labelAt(r.labels, width, 19, 5), labelAt(r.labels, width, 5, 5))
  // Premise: a column next to the line of the fill's own colour does join.
  const plain = paint(width, height, x => (x === 20 ? dark : wall))
  assert.equal(labelAt(lineRegions(plain, ink, width, height).labels, width, 19, 5), labelAt(lineRegions(plain, ink, width, height).labels, width, 5, 5))
})

test('the spread holds on every channel, not on one', () => {
  // A slow gradient in one channel only, 3 codes a pixel over 30 px: each channel alone must stop the chain.
  const width = 31, height = 6, none = new Uint8Array(width * height)
  for (let c = 0; c < 3; c++) {
    const rgba = paint(width, height, x => wall.map((v, k) => (k === c ? v - 3 * x : v)))
    const r = lineRegions(rgba, none, width, height)
    assert.notEqual(labelAt(r.labels, width, 0, 3), labelAt(r.labels, width, 30, 3), `channel ${c}`)
  }
})

test('no region wraps across the end of a row', () => {
  // Pixel (width - 1, y) and pixel (0, y + 1) are neighbours in memory only. Three pictures, one for each flood.
  const width = 10, height = 8, rgba = paint(width, height, () => wall)
  const inkAt = (columns: number[]) => Uint8Array.from({ length: width * height }, (_, p) => Number(columns.includes(p % width)))
  // Every pixel a seed (no ball): the first flood. Column 0 lies apart from the fill beyond the ink at column 1.
  const a = lineRegions(rgba, inkAt([1]), width, height, { ...regionDefaults, ball: 0 })
  assert.notEqual(labelAt(a.labels, width, 0, 4), labelAt(a.labels, width, 5, 4))
  // With the ball, column 0 is no seed, and the fill's growth reaches the row's end (x 9) first: the growth.
  const b = lineRegions(rgba, inkAt([1]), width, height)
  assert.ok(labelAt(b.labels, width, 0, 4) > 0)
  assert.notEqual(labelAt(b.labels, width, 0, 4), labelAt(b.labels, width, 5, 4))
  // Columns 0 and 9 both next to ink, so neither is a seed nor reached by the growth: the last flood.
  const c = lineRegions(rgba, inkAt([1, 8]), width, height)
  assert.ok(labelAt(c.labels, width, 0, 4) > 0 && labelAt(c.labels, width, 9, 4) > 0)
  assert.notEqual(labelAt(c.labels, width, 0, 4), labelAt(c.labels, width, 9, 4))
})

test('regions stay inside the active pixels', () => {
  const width = 20, height = 10, rgba = paint(width, height, () => wall), none = new Uint8Array(width * height)
  const active = Uint8Array.from({ length: width * height }, (_, p) => Number(p % width < 12))
  const r = lineRegions(rgba, none, width, height, regionDefaults, active)
  assert.equal(labelAt(r.labels, width, 15, 5), 0)
  assert.ok(labelAt(r.labels, width, 5, 5) > 0)
})

test('region evidence counts the mask, the open scenery, the world plate, the palette and the vote', () => {
  // One region of 10 x 10: the left 6 columns in the mask, the right 4 out, the last two over 2 px from the mask.
  const width = 20, height = 10, rgba = paint(width, height, () => wall), labels = new Int32Array(width * height)
  const mask = new Uint8Array(width * height), plate = new Float32Array(width * height * 3).fill(Number.NaN)
  const vote = new Float32Array(width * height).fill(Number.NaN), scenic = new Uint8Array(width * height)
  for (let y = 0; y < height; y++) for (let x = 0; x < 10; x++) {
    const p = y * width + x
    labels[p] = 1
    if (x < 6) mask[p] = 1
  }
  for (let y = 0; y < height; y++) {
    // Column 0: plate matches; column 1: plate 30 codes off; column 2: 15 off (neither); column 3 scenic; column 4 voted.
    plate.set(wall, (y * width) * 3); plate.set(wall.map(v => v - 30), (y * width + 1) * 3); plate.set(wall.map(v => v - 15), (y * width + 2) * 3)
    scenic[y * width + 3] = 1; vote[y * width + 4] = 0.25; vote[y * width + 5] = 0.75
    // A pixel outside the mask with a plate and a vote counts only as outside.
    plate.set(wall, (y * width + 8) * 3); vote[y * width + 8] = 1
  }
  const [, e] = regionEvidence(labels, 1, mask, rgba, width, height, plate, vote, scenic, { match: 10, mismatch: 20, clear: 2 })
  assert.deepEqual(e, { inside: 60, outside: 40, open: 20, known: 30, match: 10, mismatch: 10, scenic: 10, voteSum: 10, voted: 20 })
})

const evidence = (e: Partial<RegionEvidence>): RegionEvidence => ({ inside: 100, outside: 0, open: 0, known: 0, match: 0, mismatch: 0, scenic: 0, voteSum: 50, voted: 100, ...e })

test('a region whose world shows a drawing over the plate stays, whatever else says background', () => {
  const e = evidence({ known: 40, match: 10, mismatch: 30, scenic: 100, voteSum: 0, outside: 500, open: 50 })
  assert.equal(decideRegion({ ...e, mismatch: 15, match: 25 }), 'world', 'premise: with fewer mismatches the world frees it')
  assert.equal(decideRegion(e), 'keep')
  assert.equal(decideRegion({ ...e, mismatch: 20 }), 'continuity', 'exactly half mismatching is not over the share')
  // A thin highlight strip of a few pixels: three known, two of them mismatching, is enough to keep it.
  const strip = evidence({ inside: 12, voted: 12, voteSum: 1, scenic: 12, known: 3, mismatch: 2 })
  assert.equal(decideRegion(strip), 'keep')
  assert.equal(decideRegion({ ...strip, known: 2 }), 'palette', 'premise: with too few known the palette frees it')
})

test('the world frees a region whose world points show the plate, under its vote', () => {
  assert.equal(decideRegion(evidence({ known: 20, match: 12, voteSum: 49 })), 'world')
  assert.equal(decideRegion(evidence({ known: 20, match: 11, voteSum: 49 })), 'keep', 'under the match share')
  assert.equal(decideRegion(evidence({ known: 7, match: 7, voteSum: 49 })), 'keep', 'too few known')
  assert.equal(decideRegion(evidence({ known: 20, match: 12, voteSum: 50 })), 'keep', 'the vote is not under the gate')
})

test('continuity needs the region to reach the open scenery, not a crack in the mask', () => {
  const e = evidence({ outside: 200, open: 1, voteSum: 30 })
  assert.equal(decideRegion(e), 'continuity')
  assert.equal(decideRegion({ ...e, open: 0 }), 'keep')
  assert.equal(decideRegion({ ...e, outside: 99 }), 'keep', 'less outside than inside')
  assert.equal(decideRegion({ ...e, outside: 19, inside: 10, voted: 10, voteSum: 3 }), 'keep', 'under the outside minimum')
  assert.equal(decideRegion({ ...e, voteSum: 35 }), 'keep', 'the vote is not under the gate')
})

test('the palette frees a region of the scenery colour only under its low vote, so a grey fill of a wall-like grey stays', () => {
  // The armored man's shoulder plate on market-pan: the scenery's grey, a segmenter vote of 0.24 to 0.29.
  const plateLike = evidence({ scenic: 100, voteSum: 26 })
  assert.equal(decideRegion(plateLike), 'keep')
  assert.equal(decideRegion({ ...plateLike, voteSum: 19 }), 'palette')
  assert.equal(decideRegion({ ...plateLike, voteSum: 19, scenic: 49 }), 'keep', 'under the palette share')
  const small = evidence({ inside: 11, voted: 11, voteSum: 1, scenic: 11 })
  assert.equal(decideRegion(small), 'keep', 'a strip under the palette minimum stays')
  assert.equal(decideRegion({ ...small, inside: 12, scenic: 12 }), 'palette')
})

test('a region too small or unseen by the segmenter is kept, and a cue left out of the list never frees', () => {
  assert.equal(decideRegion(evidence({ inside: 3, voted: 3, voteSum: 0, scenic: 3 })), 'keep')
  assert.equal(decideRegion(evidence({ voted: 3, voteSum: 0, scenic: 100 })), 'keep')
  const e = evidence({ known: 20, match: 20, voteSum: 0, scenic: 100 })
  assert.equal(decideRegion(e), 'world')
  assert.equal(decideRegion(e, { ...decideDefaults, cues: ['palette'] }), 'palette')
  assert.equal(decideRegion(e, { ...decideDefaults, cues: [] }), 'keep')
})

test('a freed region leaves the mask but its anti-aliased rim stays with the drawing', () => {
  // A wall gap 6 px wide between two dark strokes; its outer columns are blends 12 codes darker (the ramp's last step,
  // near enough to join the gap's region).
  const width = 12, height = 10
  const rgba = paint(width, height, x => (x < 2 || x > 9 ? dark : x === 3 || x === 8 ? wall.map(v => v - 12) : wall))
  const labels = new Int32Array(width * height), mask = new Uint8Array(width * height).fill(1)
  for (let y = 0; y < height; y++) for (let x = 3; x <= 8; x++) labels[y * width + x] = 1
  for (let y = 0; y < height; y++) labels[y * width + 2] = 2
  const decisions: Decision[] = ['keep', 'world', 'keep']
  const { mask: out, freed } = freeRegions(mask, labels, decisions, rgba, width, height)
  assert.equal(out[5 * width + 5], 0, 'the gap leaves the mask')
  assert.equal(out[5 * width + 3], 1, 'the ramp stays')
  assert.equal(out[5 * width + 8], 1, 'the ramp stays')
  assert.equal(out[5 * width + 2], 1, 'a kept region stays')
  assert.equal(out[5 * width + 0], 1, 'ink stays')
  assert.equal(freed.world, 40)
  assert.deepEqual({ ...freed, world: 0 }, { keep: 0, world: 0, continuity: 0, palette: 0 })
  // Only mask pixels are freed: a pixel already off stays off and is not counted.
  const partial = mask.slice(); partial[5 * width + 5] = 0
  assert.equal(freeRegions(partial, labels, decisions, rgba, width, height).freed.world, 39)
})

test('the world plate is the per channel median of the admitted samples, and none under the frame minimum', () => {
  // Two points over five frames: point 0 admitted on frames 0, 1, 3 and 4, point 1 on two frames only.
  const samples = new Uint8Array(2 * 5 * 3), admitted = new Uint8Array(2 * 5)
  const put = (r: number, t: number, c: number[]) => { samples.set(c, (r * 5 + t) * 3); admitted[r * 5 + t] = 1 }
  put(0, 0, [10, 100, 7]); put(0, 1, [30, 90, 5]); put(0, 3, [20, 80, 9]); put(0, 4, [40, 70, 1])
  samples.set([255, 255, 255], (0 * 5 + 2) * 3)
  put(1, 0, [1, 1, 1]); put(1, 1, [3, 3, 3])
  const plate = worldPlate(samples, admitted, 2, 5, 3)
  assert.deepEqual(Array.from(plate.subarray(0, 3)), [25, 85, 6], 'the sample left out (255) does not count')
  assert.ok(Number.isNaN(plate[3]) && Number.isNaN(plate[4]) && Number.isNaN(plate[5]))
  assert.deepEqual(Array.from(worldPlate(samples, admitted, 2, 5, 2).subarray(3, 6)), [2, 2, 2])
})

test('a sample enters the plate only clear of the mask and showing the colour both priors agree on', () => {
  const rgba = Uint8Array.from([...wall, 255]), far = Uint8Array.of(255), agreed = Float32Array.from(wall)
  assert.equal(plateSample(far, rgba, 0, agreed, 0), true)
  assert.equal(plateSample(Uint8Array.of(plateDefaults.clear), rgba, 0, agreed, 0), false, 'within clear px of the mask')
  assert.equal(plateSample(Uint8Array.of(plateDefaults.clear + 1), rgba, 0, agreed, 0), true)
  assert.equal(plateSample(far, rgba, 0, Float32Array.of(Number.NaN, Number.NaN, Number.NaN), 0), false, 'no agreed colour')
  const off = (d: number) => Float32Array.from(wall.map((v, c) => (c === 2 ? v + d : v)))
  assert.equal(plateSample(far, rgba, 0, off(plateDefaults.agree), 0), true)
  assert.equal(plateSample(far, rgba, 0, off(plateDefaults.agree + 1), 0), false, 'one channel over agree')
  assert.equal(plateSample(far, rgba, 0, Float32Array.of(0, 0, 0), 0, { ...plateDefaults, agree: Infinity }), true, 'Infinity drops the check')
  assert.equal(plateSample(far, rgba, 0, Float32Array.of(Number.NaN, Number.NaN, Number.NaN), 0, { ...plateDefaults, agree: Infinity }), true)
})

test('a drawing the mask misses on four frames does not become the plate, so the world keeps it where the mask holds it', () => {
  // One world point over nine frames: the wall on 0 to 2 (the mask leaves it), then a pale grey drawing on 3 to 8 that
  // the mask misses on 3 to 6 and holds on 7 and 8. The priors agree the point's plate is the wall.
  const T = 9, samples = new Uint8Array(T * 3), agreed = Float32Array.from(wall)
  const shows = (t: number) => (t < 3 ? wall : grey), held = (t: number) => t >= 7
  const admit = (options = plateDefaults) => Uint8Array.from({ length: T }, (_, t) => {
    samples.set(shows(t), t * 3)
    return Number(plateSample(Uint8Array.of(held(t) ? 0 : 255), Uint8Array.from([...shows(t), 255]), 0, agreed, 0, options))
  })
  const matches = (plate: Float32Array) => Math.max(...grey.map((v, c) => Math.abs(v - plate[c]))) <= evidenceDefaults.match
  const before = worldPlate(samples, admit({ ...plateDefaults, agree: Infinity }), 1, T, plateDefaults.frames)
  assert.equal(matches(before), true, 'premise: from the mask alone the plate is the drawing, which the held frames then match')
  const after = worldPlate(samples, admit(), 1, T, plateDefaults.frames)
  assert.deepEqual(Array.from(after), wall)
  assert.equal(matches(after), false)
})
