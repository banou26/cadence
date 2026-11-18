import test from 'node:test'
import assert from 'node:assert/strict'
import { otherFrames } from './reference/street-framed.ts'
import { ENCLOSED, GROWN, SEED, SPECK, channelDifference, dilateSquare, effectReach, erodeSquare, freeFramed, growUnreliable, heldOverBackdrop, insertSorted, keptObjects, priorWithoutWalls, redrawnPixels, residualMask, rimBand, rimMatte, selectMedian, sortedMedian, trustedPoint, unlikePlate, unreliableEvidence, worldAgreement } from '../src/pixel-street.ts'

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

/** A backdrop textured both ways (forest-like), sliding left by `slide` px. */
const forest = (slide: number) => (x: number, y: number) => {
  const v = 90 + 45 * Math.sin((x + slide) / 2.3) + 30 * Math.sin(y / 2.9 + (x + slide) / 5)
  return [v, v * .8, v * .6]
}
/** A striped ring held on screen at (48, 32), radii 13 to 21, whose hole shows the forest slid by `slide`. */
const ringScene = (slide: number) => (x: number, y: number) => {
  const r = Math.hypot(x - 48, y - 32)
  return r >= 13 && r <= 21 ? (Math.floor(x / 3) % 2 ? [200, 200, 200] : [30, 40, 50]) : forest(slide)(x, y)
}
/** Frames 0 to 12 of the ring scene, the forest sliding 3 px a frame; frame t and the others as worldAgreement reads them. */
const ringShot = (t: number, skip = [t, t + 1]) => {
  const here = render(ringScene(3 * t))
  const others = Array.from({ length: 13 }, (_, s) => s).filter(s => !skip.includes(s)).map(s => ({ image: Uint8Array.from(render(ringScene(3 * s)), v => Math.round(v)), dx: 3 * (t - s), dy: 0 }))
  return { here, others }
}
const radiusOf = (p: number) => Math.hypot((p % W) + .5 - 48, ((p / W) | 0) + .5 - 32)

test('worldAgreement: backdrop framed by a held drawing is seen where its world point went, the drawing where it stands', () => {
  const { here, others } = ringShot(6), select = discMask(48, 32, 23), { world, held, informative, textured, visible } = worldAgreement(here, others, select, W, H)
  let hole = 0, holeBackdrop = 0, ring = 0, ringHeld = 0
  for (let p = 0; p < W * H; p++) {
    const r = radiusOf(p)
    assert.ok(informative[p] <= visible[p])
    if (r <= 10) { hole++; if (world[p] >= 2 && world[p] > 2 * held[p]) holeBackdrop++; assert.ok(visible[p] >= 6, `hole pixel on ${visible[p]} frames`) }
    if (r >= 15 && r <= 19 && textured[p] && informative[p] >= 2) { ring++; if (held[p] >= 2) ringHeld++; assert.equal(world[p], 0, `ring pixel ${p % W},${(p / W) | 0} seen at its world point`) }
  }
  assert.ok(holeBackdrop > .7 * hole, `hole ${holeBackdrop} of ${hole}`)
  assert.ok(ring > 100, `judged ring pixels ${ring}`)
  assert.ok(ringHeld > .7 * ring, `ring pixels seen held ${ringHeld} of ${ring}`)
  // nothing outside select is judged
  assert.equal(informative.reduce((s, v, p) => s + Number(v > 0 && !select[p]), 0), 0)
})

test('worldAgreement judges no flat patch: one odd pixel does not make it textured, a quarter of it does', () => {
  const flat = new Float32Array(W * H * 3).fill(100), select = new Uint8Array(W * H), c = 20 * W + 20
  select[c] = 1
  const other = [{ image: new Uint8Array(W * H * 3).fill(100), dx: 5, dy: 0 }]
  flat.fill(200, c * 3, c * 3 + 3)
  assert.equal(worldAgreement(flat, other, select, W, H).textured[c], 0)
  for (const q of [c - 1, c + 1, c - W, c + W, c - W - 1, c + W + 1]) flat.fill(200, q * 3, q * 3 + 3)
  assert.equal(worldAgreement(flat, other, select, W, H).textured[c], 1)
  // a flat patch whose colour another frame shows at its world point and not at its screen place: not judged at all
  const plain = new Float32Array(W * H * 3).fill(100), elsewhere = new Uint8Array(W * H * 3).fill(100)
  for (let y = 15; y < 26; y++) for (let x = 15; x < 26; x++) elsewhere.fill(150, (y * W + x) * 3, (y * W + x) * 3 + 3)
  const coincidence = worldAgreement(plain, [{ image: elsewhere, dx: 10, dy: 0 }], select, W, H)
  assert.equal(coincidence.world[c], 0)
  assert.equal(coincidence.informative[c], 0)
  // a patch whose world point on the other frame lies partly past its edge is not seen there
  const edge = new Uint8Array(W * H), e = 20 * W + W - 8, stripes = Float32Array.from({ length: W * H * 3 }, (_, k) => ((k / 3 | 0) % W) % 2 ? 200 : 0)
  edge[e] = 1
  assert.equal(worldAgreement(stripes, [{ image: new Uint8Array(W * H * 3).fill(100), dx: 1, dy: 0 }], edge, W, H).visible[e], 1)
  assert.equal(worldAgreement(stripes, [{ image: new Uint8Array(W * H * 3).fill(100), dx: 3, dy: 0 }], edge, W, H).visible[e], 0)
})

test('freeFramed frees the backdrop a held ring frames and keeps the ring whole, rims included', () => {
  const { here, others } = ringShot(6), mask = discMask(48, 32, 23), agreement = worldAgreement(here, others, mask, W, H)
  const { mask: kept, freed } = freeFramed(mask, agreement, here, W, H)
  const ring = coverage(48, 32, 21), inner = coverage(48, 32, 13)
  let hole = 0, holeFreed = 0
  for (let p = 0; p < W * H; p++) {
    const r = radiusOf(p), cover = ring[p] - inner[p]
    if (cover > .02) assert.equal(freed[p], 0, `ring pixel ${p % W},${(p / W) | 0} (coverage ${cover.toFixed(2)}) freed`)
    if (r <= 10) { hole++; holeFreed += Number(freed[p] > 0) }
    assert.equal(kept[p], mask[p] & Number(!freed[p]))
  }
  assert.ok(holeFreed > .9 * hole, `hole freed ${holeFreed} of ${hole}`)
})

/** Agreement counts for freeFramed, set by hand: everything textured, on screen on 90 frames, informative on 10, seen at its world point on 1. */
const counts = () => ({ informative: new Uint8Array(W * H).fill(10), world: new Uint8Array(W * H).fill(1), held: new Uint8Array(W * H), textured: new Uint8Array(W * H).fill(1), visible: new Uint8Array(W * H).fill(90) })
const fill = (map: Uint8Array, x0: number, x1: number, y0: number, y1: number, v = 1) => { for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) map[y * W + x] = v }

test('freeFramed: a lone coincidence or a weak region frees nothing, a region of agreement does, held evidence outweighs it', () => {
  const mask = new Uint8Array(W * H).fill(1), here = new Float32Array(W * H * 3).fill(90)
  const a = counts()
  // two pixels seen at their world point on 6 frames, a region of 9 seen on 3 frames only, a region of 9 with one seen on 5
  fill(a.world, 10, 12, 10, 11, 6)
  fill(a.world, 20, 23, 10, 13, 3)
  fill(a.world, 40, 43, 10, 13, 3)
  a.world[12 * W + 42] = 5
  const r = freeFramed(mask, a, here, W, H)
  assert.equal(r.freed[10 * W + 10], 0)
  assert.equal(r.freed[11 * W + 21], 0)
  assert.equal(r.freed[11 * W + 41], SEED)
  // at an atlas end only 4 frames show the patch: seen on 2 of them is enough there
  fill(a.visible, 20, 23, 10, 13, 4)
  fill(a.world, 20, 23, 10, 13, 2)
  assert.equal(freeFramed(mask, a, here, W, H).freed[11 * W + 21], SEED)
  // seen at its screen place as often as at its world point: a held drawing
  fill(a.held, 40, 43, 10, 13, 3)
  assert.equal(freeFramed(mask, a, here, W, H).freed[11 * W + 41], 0)
})

test('freeFramed spreads through flat pixels of one colour the trusted plate agrees with, never into a drawing or a kept pixel', () => {
  // rows 5 to 9 and 21 to 25 are masked, textured and undecided, so the band 10 to 20 is not enclosed by backdrop
  const mask = new Uint8Array(W * H), here = new Float32Array(W * H * 3).fill(90), a = counts()
  fill(mask, 0, 80, 5, 26)
  fill(a.world, 0, 4, 10, 21, 5)
  // x 4 on: flat (not textured), undecided
  fill(a.textured, 4, 80, 10, 21, 0)
  const at = (r: ReturnType<typeof freeFramed>, x: number) => Number(r.freed[15 * W + x] > 0)
  assert.equal(freeFramed(mask, a, here, W, H).freed[15 * W + 2], SEED)
  assert.equal(freeFramed(mask, a, here, W, H).freed[15 * W + 20], GROWN)
  assert.equal(freeFramed(mask, a, here, W, H).mask[15 * W + 20], 0)
  const open = freeFramed(mask, a, here, W, H)
  assert.equal(at(open, 27), 1)
  assert.equal(at(open, 28), 0, 'reach 24 from the seeds')
  // a drawing column (textured, informative, never seen at its world point) stops it
  const b = counts(); b.world.set(a.world); b.textured.set(a.textured); fill(b.textured, 12, 13, 10, 21); fill(b.world, 12, 13, 10, 21, 0)
  const inked = freeFramed(mask, b, here, W, H)
  assert.equal(at(inked, 11), 1)
  assert.equal(at(inked, 12), 0)
  assert.equal(at(inked, 13), 0)
  // a colour step over 6 codes stops it
  const stepped = here.slice()
  for (let y = 10; y < 21; y++) for (let x = 15; x < 80; x++) stepped.fill(110, (y * W + x) * 3, (y * W + x) * 3 + 3)
  assert.equal(at(freeFramed(mask, a, stepped, W, H), 14), 1)
  assert.equal(at(freeFramed(mask, a, stepped, W, H), 15), 0)
  // the trusted plate disagreeing stops it; the same residual where the plate is not trusted does not
  const residual = new Float32Array(W * H), trusted = new Uint8Array(W * H)
  fill(trusted, 0, 80, 10, 21)
  for (let y = 10; y < 21; y++) for (let x = 9; x < 11; x++) residual[y * W + x] = 30
  assert.equal(at(freeFramed(mask, a, here, W, H, { residual, trusted }), 8), 1)
  assert.equal(at(freeFramed(mask, a, here, W, H, { residual, trusted }), 9), 0)
  assert.equal(at(freeFramed(mask, a, here, W, H, { residual, trusted: new Uint8Array(W * H) }), 9), 1)
  // a kept pixel column (an effect) is never freed and stops it
  const keep = new Uint8Array(W * H)
  fill(keep, 6, 7, 10, 21)
  const k = freeFramed(mask, a, here, W, H, { keep })
  assert.equal(at(k, 5), 1)
  assert.equal(at(k, 6), 0)
  assert.equal(at(k, 7), 0)
  // pixels outside the mask never join
  assert.equal(open.freed[30 * W + 2], 0)
})

test('freeFramed frees a flat region enclosed by backdrop that growth could not reach, never one inside its ink', () => {
  // a flat 20 x 7 region, 40 codes darker than its surroundings (a soft edge growth cannot cross), in a masked block
  const mask = new Uint8Array(W * H), here = new Float32Array(W * H * 3).fill(90), a = counts()
  fill(mask, 20, 60, 8, 26)
  fill(a.world, 20, 60, 8, 26, 6)
  fill(a.world, 30, 50, 14, 21, 1)
  fill(a.textured, 30, 50, 14, 21, 0)
  for (let y = 14; y < 21; y++) for (let x = 30; x < 50; x++) here.fill(50, (y * W + x) * 3, (y * W + x) * 3 + 3)
  const r = freeFramed(mask, a, here, W, H)
  assert.equal(r.freed[17 * W + 40], ENCLOSED)
  assert.equal(r.enclosed, 140)
  // the same region inside an ink outline (drawing pixels around it): a fill of the drawing, kept
  const b = counts(); b.world.set(a.world); b.textured.set(a.textured)
  fill(b.world, 29, 51, 13, 22, 0)
  fill(b.world, 30, 50, 14, 21, 1)
  const inked = freeFramed(mask, b, here, W, H)
  assert.equal(inked.freed[17 * W + 40], 0)
  assert.equal(inked.enclosed, 0)
  // ink along one long side only (20 of its 54 border pixels): backdrop share is enough, the ink share is over 0.15
  const side = counts(); side.world.set(a.world); side.textured.set(a.textured)
  fill(side.world, 30, 50, 13, 14, 0)
  assert.equal(freeFramed(mask, side, here, W, H).freed[17 * W + 40], 0)
  assert.equal(freeFramed(mask, side, here, W, H, { inked: .4 }).freed[17 * W + 40], ENCLOSED)
  // too large a region is never freed this way
  assert.equal(freeFramed(mask, a, here, W, H, { largest: 100 }).freed[17 * W + 40], 0)
  // a flat masked region with only unmasked pixels round it and no freed one: nothing ties it to backdrop evidence
  const alone = new Uint8Array(W * H)
  fill(alone, 70, 80, 30, 40)
  const c = counts()
  fill(c.textured, 70, 80, 30, 40, 0)
  assert.equal(freeFramed(alone, c, here, W, H).freed[35 * W + 75], 0)
})

test('freeFramed drops a small piece the freeing cut off unless it holds a drawing pixel', () => {
  const mask = new Uint8Array(W * H), here = new Float32Array(W * H * 3).fill(90), a = counts()
  fill(mask, 10, 40, 10, 40)
  fill(a.world, 10, 40, 10, 40, 5)
  // a 4 x 4 island that is textured and informative but seen at its world point once: undecided, not grown into
  fill(a.world, 20, 24, 20, 24, 1)
  const r = freeFramed(mask, a, here, W, H)
  assert.equal(r.freed[21 * W + 21], SPECK)
  assert.equal(r.mask[21 * W + 21], 0)
  assert.equal(r.specks, 16)
  // one pixel of it never seen at its world point: a drawing, the piece stays
  a.world[22 * W + 22] = 0
  const s = freeFramed(mask, a, here, W, H)
  assert.equal(s.mask[21 * W + 21], 1)
  assert.equal(s.specks, 0)
  // a small piece nowhere near freed pixels is not the freeing's leftover and stays
  const apart = mask.slice(), b = counts()
  b.world.set(a.world)
  fill(apart, 60, 64, 50, 54)
  assert.equal(freeFramed(apart, b, here, W, H).mask[51 * W + 61], 1)
})

test('the framed step for mask t never reads frame t + 1, the frame the interpolation test predicts from it', () => {
  const read = otherFrames(40)
  assert.equal(read.includes(41), false)
  assert.equal(read.includes(40), false)
  assert.ok(read.includes(39) && read.includes(42) && read.includes(0) && read.includes(99))
  assert.equal(read.length, 98)
  assert.deepEqual(otherFrames(98), Array.from({ length: 98 }, (_, s) => s))
  assert.equal(otherFrames(40, 3).some(s => s > 40 && s <= 43), false)
})

test('dilateSquare grows a mask by a square of the radius', () => {
  const one = new Uint8Array(W * H)
  one[20 * W + 30] = 1
  const grown = dilateSquare(one, W, H, 3)
  assert.equal(grown.reduce((s, v) => s + v, 0), 49)
  assert.equal(grown[23 * W + 33], 1)
  assert.equal(grown[24 * W + 30], 0)
  assert.equal(grown[20 * W + 26], 0)
})

test('effectReach keeps what changes on both of the last two pairs and its halo, not a drawing redrawn once', () => {
  const recent = new Uint8Array(W * H), before = new Uint8Array(W * H)
  // an effect: redrawn in both pairs, a few px apart; a drawing: redrawn in the recent pair only
  fill(recent, 20, 26, 20, 26); fill(before, 22, 28, 21, 27)
  fill(recent, 70, 80, 20, 30)
  const reach = effectReach(recent, before, W, H, 8, 10)
  assert.equal(reach[23 * W + 23], 1)
  assert.equal(reach[23 * W + 36], 1, 'the halo within the reach')
  assert.equal(reach[23 * W + 40], 0)
  assert.equal(reach[25 * W + 75], 0, 'a drawing redrawn on one pair only')
})

test('unlikePlate keeps what the frame shows off a plate that knows the point, and so freeFramed never frees it', () => {
  const residual = Float32Array.from([0, 12, 12.5, 40, 40]), known = Uint8Array.from([1, 1, 1, 1, 0])
  assert.deepEqual([...unlikePlate(residual, known)], [0, 0, 1, 1, 0])
  assert.deepEqual([...unlikePlate(residual, known, 30)], [0, 0, 0, 1, 0])
  // a line two pixels wide through a region the world agreement calls backdrop: the patch vote frees it, the check keeps it
  const mask = new Uint8Array(W * H), here = new Float32Array(W * H * 3).fill(90), a = counts(), line = new Float32Array(W * H), plateKnows = new Uint8Array(W * H).fill(1)
  fill(mask, 0, 40, 0, 20)
  fill(a.world, 0, 40, 0, 20, 5)
  for (let y = 0; y < 20; y++) for (let x = 20; x < 22; x++) line[y * W + x] = 30
  const loose = freeFramed(mask, a, here, W, H), kept = freeFramed(mask, a, here, W, H, { keep: unlikePlate(line, plateKnows) })
  assert.equal(loose.mask[10 * W + 20], 0)
  assert.equal(kept.mask[10 * W + 20], 1)
  assert.equal(kept.mask[10 * W + 21], 1)
  assert.equal(kept.freed[10 * W + 19], SEED)
  assert.equal(kept.freed[10 * W + 22], SEED)
})

test('rimBand puts back the freed pixels next to a kept one and leaves the rest freed', () => {
  // a kept drawing column at x 10 to 11, freed backdrop from x 12 to 19
  const mask = new Uint8Array(W * H), freed = new Uint8Array(W * H)
  fill(mask, 10, 12, 5, 15); fill(freed, 12, 20, 5, 15, GROWN)
  const one = rimBand(mask, freed, W, H)
  assert.equal(one.mask[10 * W + 12], 1)
  assert.equal(one.freed[10 * W + 12], 0)
  assert.equal(one.mask[10 * W + 13], 0)
  assert.equal(one.freed[10 * W + 13], GROWN)
  assert.equal(one.back, 10)
  assert.equal(mask[10 * W + 12], 0, 'the input is not changed')
  const two = rimBand(mask, freed, W, H, 2)
  assert.equal(two.mask[10 * W + 13], 1)
  assert.equal(two.back, 20)
  // pixels never freed stay out, freed pixels far from the kept mask stay freed
  assert.equal(two.mask[10 * W + 9], 0)
  assert.equal(two.mask[20 * W + 12], 0)
})
