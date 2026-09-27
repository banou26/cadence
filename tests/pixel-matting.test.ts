import { test } from 'node:test'
import assert from 'node:assert/strict'
import { betweenParts, dilateSquare, drawnFill, erodeSquare, fillDefaults, fillEvidence, fillHoles, freeMatted, keepFills, mattingDefaults, type FillEvidence } from '../src/pixel-matting.ts'

const W = 40, H = 32
const at = (x: number, y: number) => y * W + x
const count = (m: Uint8Array) => m.reduce((s, v) => s + Number(v !== 0), 0)

// A figure with two legs (columns 10 to 14 and 20 to 24) under a torso (rows 5 to 9); the mask bridges the gap between
// the legs (columns 15 to 19, rows 10 to 25), which shows background. To its right, spill beside the silhouette (columns
// 25 to 32, rows 12 to 20), also background. ToonOut votes (bit 4) over both.
const scene = (options: { ramp?: number; votes?: (x: number, y: number) => number } = {}) => {
  const mask = new Uint8Array(W * H), alpha = new Uint8Array(W * H).fill(255), evidence = new Uint8Array(W * H)
  for (let y = 5; y <= 25; y++) for (let x = 10; x <= 24; x++) mask[at(x, y)] = 1
  for (let y = 12; y <= 20; y++) for (let x = 25; x <= 32; x++) { mask[at(x, y)] = 1; alpha[at(x, y)] = 0 }
  for (let y = 10; y <= 25; y++) for (let x = 15; x <= 19; x++) alpha[at(x, y)] = x === 15 || x === 19 ? options.ramp ?? 0 : 0
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (mask[at(x, y)]) evidence[at(x, y)] = options.votes ? options.votes(x, y) : 4
  return { mask, alpha, evidence }
}
const freedIn = (before: Uint8Array, after: Uint8Array, x0: number, x1: number, y0: number, y1: number) => {
  let n = 0
  for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) if (before[at(x, y)] && !after[at(x, y)]) n++
  return n
}

test('the gap between two legs leaves the mask, deeper than the core only, and nothing is ever added', () => {
  const { mask, alpha, evidence } = scene(), { mask: out, freed } = freeMatted(mask, alpha, evidence, W, H)
  // Columns 15 to 19, rows 10 to 22: row 23 onwards lies within 3 px of the mask's bottom edge (row 25).
  assert.equal(freedIn(mask, out, 15, 19, 10, 22), 65)
  assert.equal(freedIn(mask, out, 15, 19, 23, 25), 0)
  assert.equal(freed, 65)
  for (let p = 0; p < mask.length; p++) assert.ok(out[p] <= mask[p])
})

test('the rim ramp keeps its alpha and stays with the drawing', () => {
  const { mask, alpha, evidence } = scene({ ramp: 100 }), { mask: out } = freeMatted(mask, alpha, evidence, W, H)
  assert.equal(freedIn(mask, out, 15, 15, 10, 22), 0)
  assert.equal(freedIn(mask, out, 19, 19, 10, 22), 0)
  assert.equal(freedIn(mask, out, 16, 18, 10, 22), 39)
  // Just under the threshold, the same pixels are background.
  const low = scene({ ramp: mattingDefaults.alpha - 1 })
  assert.equal(freedIn(low.mask, freeMatted(low.mask, low.alpha, low.evidence, W, H).mask, 15, 15, 10, 22), 13)
  const high = scene({ ramp: mattingDefaults.alpha })
  assert.equal(freedIn(high.mask, freeMatted(high.mask, high.alpha, high.evidence, W, H).mask, 15, 15, 10, 22), 0)
})

test('background beside a silhouette stays: a freed pixel needs drawing on both sides', () => {
  const { mask, alpha, evidence } = scene(), { mask: out } = freeMatted(mask, alpha, evidence, W, H)
  assert.equal(freedIn(mask, out, 25, 32, 12, 20), 0)
  // The reach bounds it: at 3 only the gap's middle column (3 px from both legs) is between them, at 2 none is.
  assert.equal(freedIn(mask, freeMatted(mask, alpha, evidence, W, H, { ...mattingDefaults, between: 3 }).mask, 15, 19, 10, 22), 13)
  assert.equal(freedIn(mask, freeMatted(mask, alpha, evidence, W, H, { ...mattingDefaults, between: 2 }).mask, 15, 19, 10, 22), 0)
})

test('only the selected hole vote frees, spread by grow', () => {
  const none = scene({ votes: () => 0 })
  assert.equal(freeMatted(none.mask, none.alpha, none.evidence, W, H).freed, 0)
  const colour = scene({ votes: () => 1 })
  assert.equal(freeMatted(colour.mask, colour.alpha, colour.evidence, W, H).freed, 0)
  assert.equal(freeMatted(colour.mask, colour.alpha, colour.evidence, W, H, { ...mattingDefaults, evidence: 1 }).freed, 65)
  const middle = scene({ votes: x => (x === 17 ? 4 : 0) })
  assert.equal(freeMatted(middle.mask, middle.alpha, middle.evidence, W, H).freed, 65)
  assert.equal(freeMatted(middle.mask, middle.alpha, middle.evidence, W, H, { ...mattingDefaults, grow: 1 }).freed, 39)
  assert.equal(freeMatted(middle.mask, middle.alpha, middle.evidence, W, H, { ...mattingDefaults, grow: 0 }).freed, 13)
})

test('the rim of a hole an earlier step freed may go, since the core is measured on the filled mask', () => {
  const { mask, alpha, evidence } = scene()
  for (let y = 14; y <= 16; y++) for (let x = 16; x <= 18; x++) mask[at(x, y)] = 0
  const { mask: out, freed } = freeMatted(mask, alpha, evidence, W, H)
  assert.equal(out[at(15, 15)], 0)
  assert.equal(out[at(17, 13)], 0)
  assert.equal(freed, 65 - 9)
})

test('drawing is alpha at least draw: legs matted exactly at the threshold still frame the gap', () => {
  const at128 = scene(), below = scene()
  for (let y = 5; y <= 25; y++) for (let x = 10; x <= 24; x++) {
    if (x >= 15 && x <= 19 && y >= 10) continue
    at128.alpha[at(x, y)] = mattingDefaults.draw
    below.alpha[at(x, y)] = mattingDefaults.draw - 1
  }
  assert.equal(freeMatted(at128.mask, at128.alpha, at128.evidence, W, H).freed, 65)
  assert.equal(freeMatted(below.mask, below.alpha, below.evidence, W, H).freed, 0, 'premise: under the threshold nothing is drawing')
})

test('fillHoles lets an empty pocket out through any side of the image, left and right included', () => {
  const m = new Uint8Array(W * H).fill(1)
  // A pocket touching only the left border, one touching only the right border, and a true hole.
  for (let y = 10; y <= 12; y++) for (let x = 0; x <= 2; x++) m[at(x, y)] = 0
  for (let y = 20; y <= 22; y++) for (let x = W - 3; x < W; x++) m[at(x, y)] = 0
  m[at(20, 15)] = 0
  const f = fillHoles(m, W, H)
  assert.equal(f[at(0, 11)], 0)
  assert.equal(f[at(2, 11)], 0)
  assert.equal(f[at(W - 1, 21)], 0)
  assert.equal(f[at(W - 3, 21)], 0)
  assert.equal(f[at(20, 15)], 1)
})

test('fillHoles fills what no 4-connected path reaches, erodeSquare counts the outside as empty', () => {
  const m = new Uint8Array(W * H)
  for (let y = 2; y <= 8; y++) for (let x = 2; x <= 8; x++) m[at(x, y)] = Number(!(x >= 4 && x <= 6 && y >= 4 && y <= 6))
  // An opening through corners only ((4, 4) to (3, 3) to (2, 2) to the outside) leaves (5, 5) a hole.
  m[at(3, 3)] = 0; m[at(2, 2)] = 0
  assert.equal(fillHoles(m, W, H)[at(5, 5)], 1)
  m[at(8, 5)] = 0; m[at(7, 5)] = 0
  assert.equal(fillHoles(m, W, H)[at(5, 5)], 0)
  const full = new Uint8Array(W * H).fill(1), e = erodeSquare(full, W, H, 2)
  assert.equal(e[at(1, 10)], 0)
  assert.equal(e[at(2, 10)], 1)
  assert.equal(count(dilateSquare(Uint8Array.from({ length: W * H }, (_, p) => Number(p === at(10, 10))), W, H, 2)), 25)
})

test('betweenParts marks a pixel only with drawing on both sides of one row or one column', () => {
  const d = new Uint8Array(W * H)
  d[at(5, 10)] = 1; d[at(15, 10)] = 1; d[at(20, 3)] = 1; d[at(20, 12)] = 1
  const b = betweenParts(d, W, H, 10)
  assert.equal(b[at(10, 10)], 1)
  assert.equal(b[at(5, 10)], 0)
  assert.equal(b[at(20, 8)], 1)
  assert.equal(b[at(16, 10)], 0)
  assert.equal(betweenParts(d, W, H, 4)[at(10, 10)], 0)
})

// Fills for the fill rule: a 12 x 6 picture, all in the mask. Fill 1 (columns 0 to 4) is a pale armour fill whose lower
// rows the matting freed; fill 2 (columns 6 to 11) a gap it freed whole; column 5 is ink (label 0).
const FW = 12, FH = 6, pale = [205, 200, 196]
const fills = () => {
  const n = FW * FH, labels = new Int32Array(n), mask = new Uint8Array(n).fill(1), rgba = new Uint8Array(n * 4), plate = new Float32Array(n * 3).fill(Number.NaN)
  for (let p = 0; p < n; p++) { const x = p % FW; labels[p] = x < 5 ? 1 : x > 5 ? 2 : 0; rgba.set([...pale, 255], p * 4) }
  const freed = mask.slice()
  for (let p = 0; p < n; p++) { const x = p % FW, y = (p - x) / FW; if ((x < 5 && y >= 4) || x > 5 || (x === 5 && y === 2)) freed[p] = 0 }
  // The scenery colour test says yes on the gap's left half only.
  const scenic = Uint8Array.from({ length: n }, (_, p) => Number(p % FW >= 6 && p % FW < 9))
  return { labels, mask, rgba, plate, freed, scenic }
}

test('fill evidence counts the fill mask pixels, the freed ones, the world plate and the scenery colour', () => {
  const { labels, mask, rgba, plate, freed, scenic } = fills()
  // Fill 1: plate known on its top row, the wall 30 codes off on three of its five pixels, the pale colour on one, 15
  // codes off (neither) on one.
  for (let x = 0; x < 5; x++) plate.set(x < 3 ? pale.map(v => v - 30) : x === 3 ? pale : pale.map(v => v - 15), x * 3)
  mask[5 * FW + 0] = 0
  scenic[4 * FW + 1] = 1; scenic[0] = 1
  const [, one, two] = fillEvidence(labels, 2, mask, freed, rgba, plate, scenic)
  assert.deepEqual(one, { inside: 29, freed: 9, known: 5, match: 1, mismatch: 3, scenic: 1 }, 'scenery colour counts on freed pixels only')
  assert.deepEqual(two, { inside: 36, freed: 36, known: 0, match: 0, mismatch: 0, scenic: 18 })
  // Exactly the tolerances: within match is a match, exactly mismatch is no mismatch.
  plate.set(pale.map(v => v - fillDefaults.mismatch), 0); plate.set(pale.map(v => v - fillDefaults.match), 4 * 3)
  const again = fillEvidence(labels, 2, mask, freed, rgba, plate, scenic)[1]
  assert.equal(again.mismatch, 2)
  assert.equal(again.match, 2)
})

test('a fill goes back when its world says drawing or the matting freed under half of it', () => {
  const e = (x: Partial<FillEvidence>): FillEvidence => ({ inside: 100, freed: 100, known: 0, match: 0, mismatch: 0, scenic: 0, ...x })
  assert.equal(drawnFill(e({})), false)
  assert.equal(drawnFill(e({ freed: 49 })), true, 'cut through one paint')
  assert.equal(drawnFill(e({ freed: 50 })), false, 'exactly the whole share stays freed')
  assert.equal(drawnFill(e({ known: 3, mismatch: 2 })), true)
  assert.equal(drawnFill(e({ known: 4, mismatch: 2 })), false, 'exactly half mismatching is not over the share')
  assert.equal(drawnFill(e({ known: 2, mismatch: 2 })), false, 'too few known')
})

test('keepFills gives back the pale fill the matting cut, keeps the gap it freed whole, and never adds a pixel', () => {
  const { labels, mask, rgba, plate, freed, scenic } = fills()
  const evidence = fillEvidence(labels, 2, mask, freed, rgba, plate, scenic)
  const { mask: out, restored } = keepFills(mask, freed, labels, evidence, rgba, plate)
  for (let y = 4; y < FH; y++) for (let x = 0; x < 5; x++) assert.equal(out[y * FW + x], 1, 'the armour comes back')
  for (let y = 0; y < FH; y++) for (let x = 6; x < FW; x++) assert.equal(out[y * FW + x], 0, 'the gap stays freed')
  assert.equal(out[2 * FW + 5], 0, 'an ink pixel with no plate stays as the matting left it')
  assert.equal(restored, 10)
  for (let p = 0; p < mask.length; p++) assert.ok(freed[p] <= out[p] && out[p] <= mask[p])
  // An ink pixel whose own plate differs goes back; a wall plate over the gap makes it a drawing too.
  plate.set(pale.map(v => v - 21), (2 * FW + 5) * 3)
  for (let x = 6; x < 9; x++) plate.set(pale.map(v => v - 40), x * 3)
  const again = keepFills(mask, freed, labels, fillEvidence(labels, 2, mask, freed, rgba, plate, scenic), rgba, plate)
  assert.equal(again.mask[2 * FW + 5], 1)
  assert.equal(again.mask[3 * FW + 8], 1)
  assert.equal(again.restored, 10 + 1 + 36)
  // A pixel the mask never held is not added, even in a drawn fill.
  const holed = mask.slice(); holed[5 * FW + 1] = 0
  const f2 = freed.slice(); f2[5 * FW + 1] = 0
  assert.equal(keepFills(holed, f2, labels, fillEvidence(labels, 2, holed, f2, rgba, plate, scenic), rgba, plate).mask[5 * FW + 1], 0)
})
