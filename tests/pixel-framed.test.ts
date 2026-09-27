import assert from 'node:assert/strict'
import { test } from 'node:test'
import { framedDefaults, freeFramed } from '../src/pixel-framed.ts'

// A soft frame in colour: figure spans over snow, their coverage filtered by a tent 2 px wide (frames are soft), and a
// mask that bridges the gap between them, as the object priors do.
const snow = [225, 221, 218], ink = [40, 35, 30], stocking = [232, 226, 220]
type Span = { from: number; to: number; color: number[] }
const render = (width: number, height: number, rows: (y: number) => Span[]) => {
  const rgba = new Uint8Array(width * height * 4), alpha = new Float64Array(width * height)
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    let sum = 0, weight = 0
    const mix = [0, 0, 0], spans = rows(y)
    for (let s = -1; s <= 1; s += 0.01) {
      const w = 1 - Math.abs(s), at = x + 0.5 + s, span = spans.find(sp => at >= sp.from && at < sp.to)
      weight += w
      if (span) { sum += w; for (let k = 0; k < 3; k++) mix[k] += w * span.color[k] }
    }
    const a = sum / weight, p = y * width + x
    alpha[p] = a
    for (let k = 0; k < 3; k++) rgba[p * 4 + k] = Math.round(a * (sum ? mix[k] / sum : 0) + (1 - a) * snow[k])
    rgba[p * 4 + 3] = 255
  }
  return { rgba, alpha }
}
// Two legs (ink outline, a stocking fill of nearly the snow's colour on the right leg) joined by the body above, with
// a 7 px gap of snow between them; snow all round. The mask is the silhouette with the gap bridged.
const width = 90, height = 60, body = 12
const legs = (y: number): Span[] => y < body ? [{ from: 30, to: 60, color: ink }]
  : [{ from: 30, to: 42, color: ink }, { from: 49, to: 51, color: ink }, { from: 51, to: 58, color: stocking }, { from: 58, to: 60, color: ink }]
const { rgba, alpha } = render(width, height, legs)
const mask = new Uint8Array(width * height)
for (let y = 0; y < height; y++) for (let x = 29; x < 61; x++) mask[y * width + x] = 1
const inGap = (p: number) => { const x = p % width, y = Math.floor(p / width); return y >= body && x >= 42 && x < 49 }
const votes = (gap: number, figure: number) => Float32Array.from({ length: width * height }, (_, p) => (inGap(p) ? gap : figure))

test('a gap the mask bridges is freed where it shows the snow and the segmenter votes background; its rim, the legs and a snow coloured fill stay', () => {
  const { mask: out, freed } = freeFramed(mask, rgba, width, height, votes(0.05, 0.95))
  assert.ok(freed > 0)
  for (let p = 0; p < mask.length; p++) {
    if (!mask[p]) continue
    const x = p % width, y = Math.floor(p / width)
    if (inGap(p) && alpha[p] < 0.02) assert.equal(out[p], 0, `gap snow at ${x},${y} stays`)
    // The anti-aliased rim is a blend of ink and snow, which is not the snow's colour: it stays with the drawing.
    if (alpha[p] >= 0.1) assert.equal(out[p], 1, `figure pixel ${x},${y} alpha ${alpha[p].toFixed(2)} freed`)
  }
  // The stocking is within 8 codes of the snow, but the segmenter calls it a character.
  assert.equal(out[30 * width + 54], 1)
})

test('a scenery coloured piece the segmenter calls a character stays, and so does one it did not see', () => {
  assert.equal(freeFramed(mask, rgba, width, height, votes(0.6, 0.95)).freed, 0)
  assert.equal(freeFramed(mask, rgba, width, height, votes(Number.NaN, 0.95)).freed, 0)
  // Seen at a few pixels only (under `minSeen`): no evidence, it stays.
  const few = votes(Number.NaN, 0.95)
  let marked = 0
  for (let p = 0; p < few.length && marked < 5; p++) if (inGap(p) && alpha[p] < 0.02) { few[p] = 0.05; marked++ }
  assert.equal(freeFramed(mask, rgba, width, height, few).freed, 0)
  assert.ok(freeFramed(mask, rgba, width, height, few, { ...framedDefaults, minSeen: 5 }).freed > 0)
  // Under the vote it goes; at the vote it stays (0.25 is exact in a float).
  const quarter = { ...framedDefaults, vote: 0.25 }
  assert.ok(freeFramed(mask, rgba, width, height, votes(0.24, 0.95), quarter).freed > 0)
  assert.equal(freeFramed(mask, rgba, width, height, votes(0.25, 0.95), quarter).freed, 0)
})

test('a pixel showing its own world point\'s plate counts as the scenery\'s colour where the frame shows none of it nearby', () => {
  // The gap shows a colour the frame shows nowhere else (a patch of the plate hidden round the figure).
  const patch = [120, 150, 190], image = rgba.slice(), plate = new Float32Array(width * height * 3).fill(Number.NaN)
  for (let p = 0; p < mask.length; p++) if (inGap(p) && alpha[p] < 0.02) { image.set(patch, p * 4); plate.set(patch, p * 3) }
  const vote = votes(0.05, 0.95)
  assert.equal(freeFramed(mask, image, width, height, vote).freed, 0)
  const withPlate = freeFramed(mask, image, width, height, vote, framedDefaults, plate)
  assert.ok(withPlate.freed > 0)
  // A plate 20 codes off is not this pixel's plate.
  const off = plate.map(v => v + 20)
  assert.equal(freeFramed(mask, image, width, height, vote, framedDefaults, off).freed, 0)
})

test('a strip of the scenery\'s colour thinner than the opening stays: a gap that thin shows only a ramp', () => {
  // A 1 px strip of snow coloured pixels inside the mask, the segmenter voting background on it.
  const image = rgba.slice(), strip = (p: number) => p % width === 35 && Math.floor(p / width) >= 20 && Math.floor(p / width) < 40
  for (let p = 0; p < mask.length; p++) if (strip(p)) image.set(snow, p * 4)
  const vote = Float32Array.from({ length: width * height }, (_, p) => (strip(p) || inGap(p) ? 0.05 : 0.95))
  const open = freeFramed(mask, image, width, height, vote).mask, bare = freeFramed(mask, image, width, height, vote, { ...framedDefaults, open: 0 }).mask
  assert.equal(open[30 * width + 35], 1)
  assert.equal(bare[30 * width + 35], 0)
  // The 7 px gap is wide enough and goes either way.
  assert.equal(open[30 * width + 45], 0)
})

test('a piece showing its own plate is freed under the plate vote, a piece only coloured like the scenery nearby is not', () => {
  const plate = new Float32Array(width * height * 3).fill(Number.NaN)
  for (let p = 0; p < mask.length; p++) if (inGap(p)) plate.set(snow, p * 3)
  const loose = { ...framedDefaults, plateVote: 0.6 }
  assert.ok(freeFramed(mask, rgba, width, height, votes(0.5, 0.95), loose, plate).freed > 0)
  assert.equal(freeFramed(mask, rgba, width, height, votes(0.5, 0.95), framedDefaults, plate).freed, 0)
  assert.equal(freeFramed(mask, rgba, width, height, votes(0.5, 0.95), loose).freed, 0)
})

// A block of ink with pieces showing their own world point's plate, a grey the frame shows nowhere else near them.
const grey = [150, 150, 150]
const block = (w: number, h: number, inMask: (x: number, y: number) => boolean, shows: (x: number, y: number) => boolean) => {
  const image = new Uint8Array(w * h * 4), m = new Uint8Array(w * h), plate = new Float32Array(w * h * 3).fill(Number.NaN)
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const p = y * w + x
    m[p] = Number(inMask(x, y))
    image.set([...(shows(x, y) ? grey : m[p] ? ink : snow), 255], p * 4)
    if (shows(x, y)) plate.set(grey, p * 3)
  }
  return { image, m, plate }
}

test('a strip of its own plate thinner than the opening stays too: the own plate pieces are opened like the others', () => {
  const w = 40, h = 40, inMask = (x: number, y: number) => x >= 5 && x < 35 && y >= 5 && y < 35
  const vote = new Float32Array(w * h)
  const thin = block(w, h, inMask, (x, y) => x === 20 && y >= 10 && y < 30), wide = block(w, h, inMask, (x, y) => x >= 18 && x < 23 && y >= 10 && y < 30)
  assert.equal(freeFramed(thin.m, thin.image, w, h, vote, framedDefaults, thin.plate).mask[20 * w + 20], 1)
  assert.equal(freeFramed(wide.m, wide.image, w, h, vote, framedDefaults, wide.plate).mask[20 * w + 20], 0)
})

test('the own plate test looks inside the mask only, so pieces never join through the scenery round it', () => {
  // Two plate pieces at the mask's edges, joined outside the mask by scenery of the same grey: the left one voted
  // background, the right one, larger, voted character. Joined, their mean vote would keep both.
  const w = 60, h = 20, inMask = (x: number, y: number) => (x >= 5 && x < 25) || (x >= 35 && x < 55)
  const { image, m, plate } = block(w, h, inMask, (x, y) => y >= 6 && y < 14 && x >= 12 && x < 51)
  const vote = Float32Array.from({ length: w * h }, (_, p) => (!m[p] ? Number.NaN : p % w < 30 ? 0 : 1))
  const out = freeFramed(m, image, w, h, vote, framedDefaults, plate).mask
  assert.equal(out[10 * w + 18], 0)
  assert.equal(out[10 * w + 44], 1)
})
