import test from 'node:test'
import assert from 'node:assert/strict'
import { channelDifference, erodeSquare, growUnreliable, heldOverBackdrop, insertSorted, keptObjects, priorWithoutWalls, redrawnPixels, residualMask, rimMatte, selectMedian, sortedMedian, trustedPoint, unreliableEvidence } from '../src/pixel-street.ts'

const W = 96, H = 64

/** A soft synthetic frame: every pixel is a tent weighted mean (half width 1 px, so 2 px across) of `scene` around its centre. */
const render = (scene: (x: number, y: number) => number[]) => {
  const out = new Float32Array(W * H * 3)
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    let total = 0
    const sum = [0, 0, 0]
    for (let j = -3; j <= 3; j++) for (let i = -3; i <= 3; i++) {
      const u = i / 3, v = j / 3, w = (1 - Math.abs(u)) * (1 - Math.abs(v))
      if (w <= 0) continue
      const c = scene(x + .5 + u, y + .5 + v)
      for (let k = 0; k < 3; k++) sum[k] += w * c[k]
      total += w
    }
    for (let k = 0; k < 3; k++) out[(y * W + x) * 3 + k] = sum[k] / total
  }
  return out
}
/** A textured backdrop sliding left by `slide` px: soft vertical bands. */
const backdrop = (slide: number) => (x: number, y: number) => {
  const v = 90 + 50 * Math.sin((x + slide) / 3.1) + 10 * Math.sin(y / 5)
  return [v, v * .8, v * .6]
}
const disc = (cx: number, cy: number, r: number, color: number[], behind: (x: number, y: number) => number[]) =>
  (x: number, y: number) => (x - cx) ** 2 + (y - cy) ** 2 <= r * r ? color : behind(x, y)
/** Coverage of the disc at each pixel, measured with the same tent as `render`. */
const coverage = (cx: number, cy: number, r: number) => {
  const white = render(disc(cx, cy, r, [1, 1, 1], () => [0, 0, 0])), out = new Float32Array(W * H)
  for (let p = 0; p < out.length; p++) out[p] = white[p * 3]
  return out
}

test('selectMedian takes the middle value, or the mean of the two middle values', () => {
  assert.equal(selectMedian(Float32Array.from([5, 1, 9, 3, 7]), 5), 5)
  assert.equal(selectMedian(Float32Array.from([4, 1, 3, 2]), 4), 2.5)
  assert.equal(selectMedian(Float32Array.from([8, 2, 100, 6, 4, 0]), 5), 6)
  assert.ok(Number.isNaN(selectMedian(new Float32Array(3), 0)))
})

test('redrawnPixels: a drawing held on screen over a sliding backdrop is no redraw, a moved one is', () => {
  const dark = [240, 230, 220]
  const a = render(disc(40, 30, 12, dark, backdrop(0))), held = render(disc(40, 30, 12, dark, backdrop(3.5)))
  const moved = render(disc(47, 30, 12, dark, backdrop(3.5))), behind = render(backdrop(3.5))
  // the screen changes a lot on a hold (the backdrop slid), so the backdrop test is what keeps it quiet
  assert.ok([...channelDifference(a, held)].filter(v => v > 8).length > 500)
  assert.equal(redrawnPixels(a, held, behind, W, H).count, 0)
  assert.ok(redrawnPixels(a, moved, behind, W, H).count > 50)
})

test('residualMask keeps a soft rim with its drawing, and drops grain and specks', () => {
  const flat = () => [100, 100, 100], frame = render(disc(40, 30, 12, [20, 20, 20], flat)), behind = render(flat)
  const residual = channelDifference(frame, behind), cover = coverage(40, 30, 12)
  // grain: an isolated 40 px line of 6 codes (between low and high, over minArea), and a bright 3x3 speck (over high, under minArea)
  for (let x = 50; x < 90; x++) residual[56 * W + x] = 6
  for (let y = 5; y < 8; y++) for (let x = 80; x < 83; x++) residual[y * W + x] = 30
  const { mask } = residualMask(residual, new Uint8Array(W * H).fill(1), new Uint8Array(W * H), W, H)
  for (let p = 0; p < W * H; p++) {
    if (cover[p] >= .06) assert.equal(mask[p], 1, `rim pixel ${p % W},${p / W | 0} at coverage ${cover[p].toFixed(2)} left out`)
    if (cover[p] === 0) assert.equal(mask[p], 0, `background pixel ${p % W},${p / W | 0} taken`)
  }
})

test('residualMask lets the prior decide where the background is unknown', () => {
  const residual = new Float32Array(W * H), known = new Uint8Array(W * H).fill(1), prior = new Uint8Array(W * H)
  for (let y = 10; y < 20; y++) for (let x = 10; x < 20; x++) { known[y * W + x] = 0; prior[y * W + x] = 1 }
  const { mask } = residualMask(residual, known, prior, W, H)
  assert.equal(mask.reduce((s, v) => s + v, 0), 100)
})

test('rimMatte unmixes a soft rim over a textured backdrop so the drawing moves without its background', () => {
  const color = [200, 60, 40], frame = render(disc(40, 30, 12, color, backdrop(0))), behind = render(backdrop(0)), cover = coverage(40, 30, 12)
  const inside = new Float32Array(W * H)
  // distance to the mask's edge, the mask being every pixel the disc touches
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    if (cover[y * W + x] <= 0) continue
    let d = Infinity
    for (let j = -4; j <= 4; j++) for (let i = -4; i <= 4; i++) {
      const u = x + i, v = y + j
      if (u < 0 || v < 0 || u >= W || v >= H || cover[v * W + u] <= 0) d = Math.min(d, Math.hypot(i, j))
    }
    inside[y * W + x] = Math.min(d, 5)
  }
  const { color: c, alpha } = rimMatte(frame, behind, inside, W, H)
  // the drawing over a different backdrop: what a held drawing must look like once the backdrop slid
  const moved = render(backdrop(4)), truth = render(disc(40, 30, 12, color, backdrop(4)))
  let worst = 0
  for (let p = 0; p < W * H; p++) {
    for (let k = 0; k < 3; k++) worst = Math.max(worst, Math.abs(alpha[p] * c[p * 3 + k] + (1 - alpha[p]) * moved[p * 3 + k] - truth[p * 3 + k]))
  }
  assert.ok(worst < 12, `recomposed over the slid backdrop, worst ${worst.toFixed(1)} codes`)
})

const lumaOf = (bgr: Float32Array) => Float32Array.from({ length: bgr.length / 3 }, (_, p) => .0722 * bgr[p * 3] + .7152 * bgr[p * 3 + 1] + .2126 * bgr[p * 3 + 2])
const discMask = (cx: number, cy: number, r: number) => Uint8Array.from({ length: W * H }, (_, p) => Number(((p % W) + .5 - cx) ** 2 + (((p / W) | 0) + .5 - cy) ** 2 <= r * r))

test('keptObjects keeps a redrawn object, drops scenery, and causally only from the frame its share is reached', () => {
  const figure = discMask(40, 30, 14), empty = new Uint8Array(W * H)
  // prompt points: the figure's interior is redrawn at frame 2 only; frames 0 and 1 carry none
  const redrawn = figure.map((v, p) => v && (p % 3 === 0) ? 1 : 0)
  const prompts = [empty, empty, redrawn, empty]
  const kept = keptObjects([figure, figure, figure, figure], prompts, W, H, { erosion: 2, minimum: 50 })
  assert.deepEqual([...kept.keep], [1, 1, 1, 1])
  assert.ok(kept.share > .25 && kept.share < .4)
  const causal = keptObjects([figure, figure, figure, figure], prompts, W, H, { erosion: 2, minimum: 50, causal: true })
  assert.deepEqual([...causal.keep], [0, 0, 1, 1])
  // scenery a prompt spilled onto: prompt points only on its outline, which the erosion removes
  const outline = figure.map((v, p) => v && !erodeSquare(figure, W, H, 1)[p] ? 1 : 0)
  assert.deepEqual([...keptObjects([figure], [outline], W, H, { erosion: 2, minimum: 50 }).keep], [0])
  assert.deepEqual([...keptObjects([figure], [outline], W, H, { erosion: 0, minimum: 50 }).keep], [1])
  // too small after the erosion (about 30 px left of a 5 px disc): no share at all
  assert.ok(erodeSquare(discMask(40, 30, 5), W, H, 2).reduce((s, v) => s + v, 0) > 10)
  assert.equal(keptObjects([discMask(40, 30, 5)], [discMask(40, 30, 5)], W, H, { erosion: 2, minimum: 50 }).share, 0)
})

test('erodeSquare removes what a square of the radius does not fit in', () => {
  const box = new Uint8Array(W * H)
  for (let y = 10; y < 20; y++) for (let x = 10; x < 30; x++) box[y * W + x] = 1
  const inner = erodeSquare(box, W, H, 2)
  assert.equal(inner.reduce((s, v) => s + v, 0), 6 * 16)
  assert.equal(inner[12 * W + 12], 1)
  assert.equal(inner[11 * W + 12], 0)
})

test('trustedPoint trusts the atlas ends when the few frames that see them were clear, not a covered point', () => {
  // an atlas end seen by 3 frames, all clear: trusted although under the 6 frames the middle of the atlas needs
  assert.equal(trustedPoint(3, 3, 1), true)
  // the middle of the atlas, seen by 100 frames, clear in 5 (a drawing stood there in the rest): not trusted
  assert.equal(trustedPoint(5, 100, 1), false)
  assert.equal(trustedPoint(6, 100, 1), true)
  // an end seen by 4 frames, clear in 1: under half
  assert.equal(trustedPoint(1, 4, 1), false)
  assert.equal(trustedPoint(0, 0, 0), false)
  // the clear frames disagree
  assert.equal(trustedPoint(50, 100, 3), false)
})

test('insertSorted and sortedMedian keep a running median equal to the median of the samples so far', () => {
  const samples = [7, 3, 9, 1, 5, 5, 8, 2, 6, 4], sorted = new Float32Array(samples.length)
  let n = 0
  for (let i = 0; i < samples.length; i++) {
    n = insertSorted(sorted, n, samples[i])
    assert.equal(sortedMedian(sorted, n), selectMedian(Float32Array.from(samples.slice(0, i + 1)), i + 1))
  }
  assert.deepEqual([...sorted], [1, 2, 3, 4, 5, 5, 6, 7, 8, 9])
  assert.ok(Number.isNaN(sortedMedian(sorted, 0)))
})

test('unreliableEvidence: a drawing held on screen seeds, backdrop the step explains is a wall, flat backdrop is neither', () => {
  const dark = [30, 40, 50], slide = 3.5
  const before = render(disc(40, 30, 12, dark, backdrop(0))), frame = render(disc(40, 30, 12, dark, backdrop(slide)))
  // the disc gets a textured face so it is not flat: stripes that hold still on screen
  const striped = (behind: (x: number, y: number) => number[]) => (x: number, y: number) => (x - 40) ** 2 + (y - 30) ** 2 <= 144 ? (Math.floor(x / 3) % 2 ? [200, 200, 200] : dark) : behind(x, y)
  const a = lumaOf(render(striped(backdrop(0)))), b = lumaOf(render(striped(backdrop(slide))))
  const all = new Uint8Array(W * H).fill(1)
  // frame t is b; backdrop(slide) at x is backdrop(0) at x + slide, so the neighbour a is read at x + slide
  const state = unreliableEvidence(b, [{ luma: a, dx: slide, dy: 0 }], all, W, H)
  const inside = discMask(40, 30, 9), outside = discMask(40, 30, 16).map(v => 1 - v)
  let seeds = 0, walls = 0, stripesInside = 0
  for (let p = 0; p < W * H; p++) {
    if (inside[p]) { stripesInside++; if (state[p] === 2) seeds++; assert.notEqual(state[p], 1) }
    if (outside[p] && state[p] === 1) walls++
    if (outside[p]) assert.notEqual(state[p], 2)
  }
  assert.ok(seeds > stripesInside / 4, `seeds ${seeds} of ${stripesInside}`)
  assert.ok(walls > 500, `walls ${walls}`)
  // flat backdrop (sky) gives no evidence: it neither changed on screen nor differs from where the step reads it
  const flat = () => [80, 80, 80], flatFrame = lumaOf(render(disc(40, 30, 12, dark, flat))), sky = unreliableEvidence(flatFrame, [{ luma: flatFrame, dx: slide, dy: 0 }], all, W, H)
  assert.equal(outside.reduce((s, v, p) => s + Number(v && sky[p] > 0), 0), 0)
  // the untextured disc over the sliding backdrop: farther inside than the slide its flat face gives nothing (flat held =
  // flat moved), while within the slide of its edge the step reads the backdrop and the pixel seeds
  const plain = unreliableEvidence(lumaOf(frame), [{ luma: lumaOf(before), dx: slide, dy: 0 }], all, W, H)
  assert.equal(discMask(40, 30, 6).reduce((s, v, p) => s + Number(v && plain[p] > 0), 0), 0)
  const ring = discMask(40, 30, 11).map((v, p) => v && !discMask(40, 30, 8.5)[p] && p % W > 40 ? 1 : 0)
  assert.ok(ring.reduce((s, v, p) => s + Number(v && plain[p] === 2), 0) > 10)
})

test('growUnreliable floods unreliable pixels from the drawing, stops at walls, and stays inside the prior', () => {
  const mask = new Uint8Array(W * H), state = new Uint8Array(W * H), unreliable = new Uint8Array(W * H)
  // a drawing at x 10..19, unreliable plate everywhere in rows 0..H, a wall column at x 40
  for (let y = 0; y < H; y++) { for (let x = 10; x < 20; x++) mask[y * W + x] = 1; for (let x = 0; x < W; x++) unreliable[y * W + x] = 1; state[y * W + 40] = 1 }
  const free = mask.slice()
  growUnreliable(free, state, unreliable, W, H)
  assert.equal(free[5 * W + 39], 1)
  assert.equal(free[5 * W + 41], 0)
  // inside a prior that ends at x 30: the flood stops there (flat sky at the atlas ends stays backdrop)
  const allowed = Uint8Array.from({ length: W * H }, (_, p) => Number(p % W < 30))
  const inside = mask.slice(), added = growUnreliable(inside, state, unreliable, W, H, allowed)
  assert.equal(inside[5 * W + 29], 1)
  assert.equal(inside[5 * W + 31], 0)
  assert.equal(added, H * 20)
  // a seed joins the mask even outside the prior, and grows only inside it
  const seeded = mask.slice(), seedState = state.slice()
  seedState[5 * W + 60] = 2
  growUnreliable(seeded, seedState, unreliable, W, H, allowed)
  assert.equal(seeded[5 * W + 60], 1)
  assert.equal(seeded[5 * W + 61], 0)
})

test('keptObjects with hold evidence drops an object that slides with the backdrop or shows no evidence', () => {
  const figure = discMask(40, 30, 14), empty = new Uint8Array(W * H), prompts = [figure, figure, figure]
  const some = figure.map((v, p) => v && p % 7 === 0 ? 1 : 0), fewer = figure.map((v, p) => v && p % 29 === 0 ? 1 : 0)
  const options = { erosion: 2, minimum: 50 }
  // held on screen more than sliding: a drawing
  assert.deepEqual([...keptObjects([figure, figure, figure], prompts, W, H, { ...options, held: [some, some, some], backdrop: [fewer, fewer, fewer] }).keep], [1, 1, 1])
  // sliding more than held (the sky), or no evidence either way: not a held drawing
  assert.deepEqual([...keptObjects([figure, figure, figure], prompts, W, H, { ...options, held: [fewer, fewer, fewer], backdrop: [some, some, some] }).keep], [0, 0, 0])
  assert.deepEqual([...keptObjects([figure, figure, figure], prompts, W, H, { ...options, held: [empty, empty, empty], backdrop: [empty, empty, empty] }).keep], [0, 0, 0])
  // causal: held evidence arrives at frame 1 only, so the object counts from frame 1
  const late = keptObjects([figure, figure, figure], prompts, W, H, { ...options, causal: true, held: [empty, some, empty], backdrop: [empty, empty, fewer] })
  assert.deepEqual([...late.keep], [0, 1, 1])
})

test('priorWithoutWalls takes the backdrop the frames show sliding out of a prior that spilled onto it', () => {
  const prior = Uint8Array.from([1, 1, 1, 0, 1]), state = Uint8Array.from([0, 1, 2, 1, 0])
  assert.deepEqual([...priorWithoutWalls(prior, state)], [1, 0, 1, 0, 1])
  // a prior over a drawing held on screen and the textured backdrop beside it: only the drawing is left
  const dark = [30, 40, 50], slide = 3.5
  const striped = (behind: (x: number, y: number) => number[]) => (x: number, y: number) => (x - 40) ** 2 + (y - 30) ** 2 <= 144 ? (Math.floor(x / 3) % 2 ? [200, 200, 200] : dark) : behind(x, y)
  const a = lumaOf(render(striped(backdrop(0)))), b = lumaOf(render(striped(backdrop(slide))))
  const spilled = discMask(40, 30, 20), walls = unreliableEvidence(b, [{ luma: a, dx: slide, dy: 0 }], new Uint8Array(W * H).fill(1), W, H)
  const kept = priorWithoutWalls(spilled, walls), ring = spilled.map((v, p) => v && !discMask(40, 30, 14)[p] ? 1 : 0)
  const ringKept = ring.reduce((s, v, p) => s + (v & kept[p]), 0), ringAll = ring.reduce((s, v) => s + v, 0)
  assert.ok(ringKept < ringAll / 2, `ring kept ${ringKept} of ${ringAll}`)
  assert.equal(discMask(40, 30, 9).reduce((s, v, p) => s + Number(v && !kept[p]), 0), 0)
})

test('heldOverBackdrop finds a flat drawing the colour of the backdrop behind it, and never the sliding backdrop', () => {
  // a flat disc the colour of the backdrop's mid value, held on screen while the backdrop slides behind it
  const slide = 3.5, mid = [90, 72, 54], all = new Uint8Array(W * H).fill(1)
  const before = render(disc(40, 30, 12, mid, backdrop(0))), frame = render(disc(40, 30, 12, mid, backdrop(slide)))
  const found = heldOverBackdrop(frame, before, render(backdrop(slide)), render(backdrop(0)), all)
  const inside = discMask(40, 30, 10), outside = discMask(40, 30, 14).map(v => 1 - v)
  const hit = inside.reduce((s, v, p) => s + (v & found[p]), 0), total = inside.reduce((s, v) => s + v, 0)
  assert.ok(hit > total / 3, `found ${hit} of ${total}`)
  assert.equal(outside.reduce((s, v, p) => s + (v & found[p]), 0), 0)
  // over a flat backdrop nothing can be told apart: the backdrop would not have changed either
  const flat = () => [80, 80, 80], flatBefore = render(disc(40, 30, 12, mid, flat)), flatFrame = render(disc(40, 30, 12, mid, flat))
  assert.equal(heldOverBackdrop(flatFrame, flatBefore, render(flat), render(flat), all).reduce((s, v) => s + v, 0), 0)
  // only where both renders are trusted
  assert.equal(heldOverBackdrop(frame, before, render(backdrop(slide)), render(backdrop(0)), new Uint8Array(W * H)).reduce((s, v) => s + v, 0), 0)
})
