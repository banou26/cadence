import test from 'node:test'
import assert from 'node:assert/strict'
import { initOpenCV } from '@banou/opencv-wasm'
import { Mark, dragMarks, fillUnknown, firstOutput, leaveUnknown, uncomposite, gridAt, outputCount, overPremultiplied, overStraight, pathAt, placeImage, sourceTime, type Position } from '../src/pixel-render60.ts'

test('24 to 60: every fifth output frame is an even source frame, and the frames hold 3, 2, 3, 2 outputs', () => {
  assert.equal(outputCount(117), 293)
  assert.equal(outputCount(100), 250)
  const shown = new Map<number, number>()
  for (let k = 0; k < outputCount(117); k++) {
    const s = sourceTime(k)
    assert.equal(s.exact, k % 5 === 0)
    if (s.exact) assert.equal(s.frame, k * 2 / 5)
    assert.ok(Math.abs(s.time - k * .4) < 1e-12 && s.fraction >= 0 && s.fraction < 1)
    shown.set(s.frame, (shown.get(s.frame) ?? 0) + 1)
  }
  assert.equal(shown.size, 117)
  for (let n = 0; n < 116; n++) assert.equal(shown.get(n), n % 2 ? 2 : 3)
})

test('a source frame first shows at the output instant at or right after it starts', () => {
  for (let n = 1; n < 117; n++) {
    const k = firstOutput(n)
    assert.equal(sourceTime(k).frame, n)
    assert.equal(sourceTime(k - 1).frame, n - 1)
  }
})

const noisy: Position[] = Array.from({ length: 12 }, (_, i) => ({ dx: -21.3 * i + Math.sin(i * 7.1) * .4, dy: Math.cos(i * 3.3) * .6 }))

test('pathAt returns every sample unchanged at its own frame', () => {
  for (let i = 0; i < noisy.length; i++) assert.deepEqual(pathAt(noisy, i), noisy[i])
})

test('pathAt reproduces a steady pan and a steadily accelerating one between samples', () => {
  const steady = Array.from({ length: 8 }, (_, i) => ({ dx: 11.5 * i - 3, dy: -.25 * i }))
  const accelerating = Array.from({ length: 8 }, (_, i) => ({ dx: .8 * i * i - 20 * i, dy: .1 * i * i }))
  for (const t of [.4, 1.2, 3.6, 5.8, 6.4]) {
    const p = pathAt(steady, t)
    assert.ok(Math.abs(p.dx - (11.5 * t - 3)) < 1e-9 && Math.abs(p.dy + .25 * t) < 1e-9)
  }
  // Catmull-Rom's central tangents are exact on a quadratic, so the interior segments follow it exactly.
  for (const t of [1.2, 2.4, 3.6, 4.8, 5.2]) {
    const p = pathAt(accelerating, t)
    assert.ok(Math.abs(p.dx - (.8 * t * t - 20 * t)) < 1e-9 && Math.abs(p.dy - .1 * t * t) < 1e-9, `t ${t}: ${p.dx}`)
  }
  // The end segments are not: the one sided tangent at 0 is -19.2 where the slope is -20.
  assert.ok(Math.abs(pathAt(accelerating, .5).dx - (.8 * .25 - 10)) > 1e-3)
})

test('pathAt keeps the velocity continuous through a sample and continues straight past the ends', () => {
  const h = 1e-6
  for (const i of [1, 4, 9]) {
    const left = (pathAt(noisy, i).dx - pathAt(noisy, i - h).dx) / h, right = (pathAt(noisy, i + h).dx - pathAt(noisy, i).dx) / h
    assert.ok(Math.abs(left - right) < 1e-3, `sample ${i}: ${left} against ${right}`)
  }
  const n = noisy.length, end = { dx: noisy[n - 1].dx - noisy[n - 2].dx, dy: noisy[n - 1].dy - noisy[n - 2].dy }
  const past = pathAt(noisy, n - 1 + .6)
  assert.ok(Math.abs(past.dx - (noisy[n - 1].dx + .6 * end.dx)) < 1e-9 && Math.abs(past.dy - (noisy[n - 1].dy + .6 * end.dy)) < 1e-9)
  assert.deepEqual(pathAt([{ dx: 3, dy: 4 }], 2.5), { dx: 3, dy: 4 })
})

test('gridAt blends two frames linearly, copies a frame at a whole time and clamps at the ends', () => {
  const frames = [[0, 10], [4, 30], [8, 20]]
  assert.deepEqual(Array.from(gridAt(frames, 1)), [4, 30])
  assert.deepEqual(Array.from(gridAt(frames, .5)), [2, 20])
  assert.deepEqual(Array.from(gridAt(frames, 1.25)), [5, 27.5])
  assert.deepEqual(Array.from(gridAt(frames, 2.6)), [8, 20])
  assert.deepEqual(Array.from(gridAt(frames, -1)), [0, 10])
})

test('placeImage moves an image by whole and fractional pixels with the cubic, borders as asked', async () => {
  await initOpenCV()
  const w = 16, h = 8, ramp = new Float32Array(w * h * 3)
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) for (let c = 0; c < 3; c++) ramp[(y * w + x) * 3 + c] = 10 * x + y + c
  const whole = placeImage(ramp, w, h, 3, 3, 2, w, h, 'constant')
  assert.equal(whole[(4 * w + 7) * 3], ramp[(2 * w + 4) * 3])
  assert.equal(whole[(1 * w + 7) * 3], 0)
  const replicated = placeImage(ramp, w, h, 3, 3, 0, w, h, 'replicate')
  assert.equal(replicated[(1 * w + 1) * 3], ramp[(1 * w) * 3])
  // A fractional shift reads the ramp in between: OpenCV's cubic (a = -0.75, positions on a 1/32 px table) follows a
  // ramp of 10 codes a pixel within a few hundredths of a pixel.
  const fractional = placeImage(ramp, w, h, 3, 2.4, 0, w, h, 'replicate')
  for (const x of [5, 8, 11]) assert.ok(Math.abs(fractional[(4 * w + x) * 3] - (10 * (x - 2.4) + 4)) < .4, `${fractional[(4 * w + x) * 3]}`)
  const rgba = new Float32Array(4 * 4 * 4).fill(.5)
  const placed = placeImage(rgba, 4, 4, 4, 1, 1, 8, 8, 'constant')
  assert.equal(placed[(2 * 8 + 2) * 4 + 3], .5)
  assert.equal(placed[(7 * 8 + 7) * 4 + 3], 0)
})

test('overPremultiplied lays premultiplied color over the scene, alpha clamped and near zero skipped', () => {
  const out = Float32Array.from([100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100])
  const layer = Float32Array.from([30, 60, 90, .5, 200, 200, 200, 1.2, 50, 50, 50, 5e-4, 0, 0, 0, 0])
  const alpha = new Float32Array(4)
  overPremultiplied(out, layer, alpha)
  assert.deepEqual(Array.from(out), [80, 110, 140, 200, 200, 200, 100, 100, 100, 100, 100, 100])
  assert.deepEqual(Array.from(alpha), [.5, 1, 0, 0])
})

test('overStraight mixes straight color by alpha', () => {
  const out = Float32Array.from([100, 100, 100, 40, 40, 40])
  overStraight(out, Float32Array.from([200, 0, 100, 9, 9, 9]), Float32Array.from([.25, 0]))
  assert.deepEqual(Array.from(out), [125, 75, 100, 40, 40, 40])
})

test('a screen held drawing over a sliding backdrop: exact at source instants, held between, never mixed', async () => {
  await initOpenCV()
  const w = 24, h = 6, n = w * h, frames = 4, step = 11.5, atlasWidth = 80
  const atlas = new Float32Array(atlasWidth * h * 3)
  for (let y = 0; y < h; y++) for (let x = 0; x < atlasWidth; x++) for (let c = 0; c < 3; c++) atlas[(y * atlasWidth + x) * 3 + c] = 120 + 60 * Math.sin(x / 2.3 + c)
  const path = Array.from({ length: frames }, (_, i) => ({ dx: -step * i, dy: 0 }))
  // One drawing on frames 0 and 1, another on 2 and 3, each a block of flat color held on screen.
  const drawing = (f: number) => {
    const color = new Float32Array(n * 3).fill(f < 2 ? 30 : 220), alpha = new Float32Array(n)
    for (let y = 1; y < 5; y++) for (let x = 8; x < 14; x++) alpha[y * w + x] = 1
    return { color, alpha }
  }
  const render = (k: number) => {
    const s = sourceTime(k), p = pathAt(path, s.time), out = placeImage(atlas, atlasWidth, h, 3, p.dx, p.dy, w, h, 'replicate'), d = drawing(s.frame)
    overStraight(out, d.color, d.alpha)
    return out
  }
  for (let k = 0; k < outputCount(frames); k++) {
    const s = sourceTime(k), out = render(k), inside = (2 * w + 10) * 3
    assert.equal(out[inside], s.frame < 2 ? 30 : 220)
    if (s.exact) {
      const direct = placeImage(atlas, atlasWidth, h, 3, path[s.frame].dx, 0, w, h, 'replicate')
      overStraight(direct, drawing(s.frame).color, drawing(s.frame).alpha)
      assert.deepEqual(out, direct)
    }
  }
  // Between frames 1 and 2 the backdrop has slid part of a step while the drawing stayed.
  const k = 3, s = sourceTime(k), outside = (2 * w + 20) * 3, expected = placeImage(atlas, atlasWidth, h, 3, -step * s.time, 0, w, h, 'replicate')
  assert.ok(s.fraction > 0)
  assert.ok(Math.abs(render(k)[outside] - expected[outside]) < 1e-4)
})

test('dragMarks finds background a layer carries, copied or through a translucent effect, and not its own drawing', () => {
  const w = 40, h = 20, n = w * h, texture = (x: number) => 100 + 40 * Math.sin(x / 1.7)
  const source = new Float32Array(n * 3), then = new Float32Array(n * 3), now = new Float32Array(n * 3), alpha = new Float32Array(n)
  // Columns 2 to 11: the layer copies the background. 14 to 23: a glow over it, 60% background. 26 to 35: an opaque
  // drawing whose texture runs the other way. Rows 16 to 19 are outside the layer: columns under 20 show the
  // background, the rest a drawing the layer left out. The background slides 4.6 px by the instant.
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const p = y * w + x, b = texture(x), inside = y < 16
    const region = !inside ? '' : x >= 2 && x <= 11 ? 'copy' : x >= 14 && x <= 23 ? 'glow' : x >= 26 && x <= 35 ? 'drawing' : ''
    const v = region === 'copy' ? b : region === 'glow' ? .6 * b + 80 : region === 'drawing' ? 60 + 50 * Math.cos(y / 1.3) : !inside && x >= 20 ? 20 : b
    then.fill(b, p * 3, p * 3 + 3); now.fill(texture(x + 4.6), p * 3, p * 3 + 3); source.fill(v, p * 3, p * 3 + 3)
    alpha[p] = region ? 1 : 0
  }
  const { marks } = dragMarks(source, then, now, alpha, w, h)
  const at = (x: number, y: number) => marks[y * w + x], shows = (x: number) => Math.abs(texture(x) - texture(x + 4.6)) > 12
  for (let y = 3; y < 13; y++) {
    for (const x of [5, 6, 7, 8, 17, 18, 19, 20]) assert.equal(at(x, y), shows(x) ? Mark.dragged : Mark.layer, `column ${x} row ${y}`)
    for (let x = 29; x <= 32; x++) assert.equal(at(x, y), Mark.layer)
  }
  assert.ok([5, 6, 7, 8, 17, 18, 19, 20].some(shows))
  assert.equal(at(10, 18), Mark.none)
  assert.equal(at(30, 18), Mark.missed)
  // The same layer moving with its background drags nothing.
  assert.equal(dragMarks(source, then, then, alpha, w, h).counts.dragged, 0)
  // A drawing whose texture runs against the background's (luma correlation -1) is the layer's own, never dragged.
  const inverse = source.slice()
  for (let y = 0; y < 16; y++) for (let x = 2; x <= 11; x++) inverse.fill(240 - texture(x), (y * w + x) * 3, (y * w + x) * 3 + 3)
  const against = dragMarks(inverse, then, now, alpha, w, h).marks
  for (let y = 3; y < 13; y++) for (const x of [5, 6, 7, 8]) assert.equal(against[y * w + x], Mark.layer, `inverse column ${x} row ${y}`)
  // A rim pixel of the drawing under the layer alpha is neither layer nor missed.
  alpha[5 * w + 30] = .3
  assert.equal(dragMarks(source, then, now, alpha, w, h).marks[5 * w + 30], Mark.none)
})

test('fillUnknown keeps what the background knows and takes the source where nothing covers it', () => {
  const behind = Float32Array.from([10, 20, 30, 10, 20, 30, 10, 20, 30, 10, 20, 30, 0, 0, 0])
  const fallback = Float32Array.from([200, 200, 200, 200, 200, 200, 200, 200, 200, 90, 90, 90, 7, 8, 9])
  const known = Float32Array.from([1, 1 - 1e-7, .25, -.1, 0])
  assert.equal(fillUnknown(behind, known, fallback), 3)
  assert.deepEqual(Array.from(behind), [10, 20, 30, 10, 20, 30, 152.5, 155, 157.5, 90, 90, 90, 7, 8, 9])
  assert.throws(() => fillUnknown(new Float32Array(6), new Float32Array(1), new Float32Array(6)), RangeError)
})

test('a layer over a background filled from its own frame is never called dragged: those pixels are unknown', () => {
  // The street render's case: the atlas never saw the backdrop under the layer, so the fill takes it from the frame,
  // the frame follows that "background" exactly, and the background moved by the instant.
  const w = 30, h = 12, n = w * h, texture = (x: number) => 100 + 40 * Math.sin(x / 1.7)
  const source = new Float32Array(n * 3), now = new Float32Array(n * 3), alpha = new Float32Array(n).fill(1), known = new Float32Array(n).fill(1)
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const p = y * w + x; source.fill(texture(x), p * 3, p * 3 + 3); now.fill(texture(x + 4.6), p * 3, p * 3 + 3); if (x >= 15) known[p] = 0 }
  const then = source.slice(), { marks, counts } = dragMarks(source, then, now, alpha, w, h)
  const dragged = (from: number, to: number) => { let c = 0; for (let y = 0; y < h; y++) for (let x = from; x < to; x++) c += Number(marks[y * w + x] === Mark.dragged); return c }
  const unknownBefore = dragged(15, w)
  assert.ok(unknownBefore > 0 && dragged(0, 15) > 0)
  const out = leaveUnknown(marks, counts, known)
  assert.equal(dragged(15, w), 0)
  assert.ok(dragged(0, 15) > 0)
  assert.equal(out.unknown, 15 * h)
  assert.equal(out.dragged + out.layer + out.missed + out.unknown, counts.dragged + counts.layer + counts.missed)
})

test('uncomposite takes a translucent layer back out of the frame, so a fill from it does not draw the layer twice', () => {
  // Three pixels: a glow at alpha 0.4 over a backdrop of 50, the layer absent, and a nearly opaque drawing.
  const behind = [50, 60, 70], color = Float32Array.from([200, 210, 220, 0, 0, 0, 30, 30, 30]), alpha = Float32Array.from([.4, 0, .99])
  const frame = new Float32Array(9)
  for (let c = 0; c < 3; c++) { frame[c] = .4 * color[c] + .6 * behind[c]; frame[3 + c] = 90; frame[6 + c] = .99 * 30 + .01 * 180 }
  const out = uncomposite(frame.slice(), color, alpha)
  for (let c = 0; c < 3; c++) assert.ok(Math.abs(out[c] - behind[c]) < 1e-3, `channel ${c}: ${out[c]}`)
  assert.deepEqual(Array.from(out.subarray(3)), Array.from(frame.subarray(3)))
  // The layer laid back over what it leaves is the frame again.
  const again = out.slice()
  overStraight(again, color, alpha)
  for (let k = 0; k < 3; k++) assert.ok(Math.abs(again[k] - frame[k]) < 1e-3)
})
