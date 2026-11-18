import test from 'node:test'
import assert from 'node:assert/strict'
import { blendVotes, blendWindows, effectFields, fitBlend, glowWindows, leastAlpha, showThrough, solveGlow, type BlendFit, type Window } from '../src/pixel-effects.ts'

const W = 160, H = 120, N = W * H

/**
 * A textured backdrop sliding left by `slide` px, like painted foliage: waves of 5 to 9 px in several directions and
 * phases, so inside a 7 px window the texture is not a ramp along one axis and every channel has texture of its own.
 */
const backdrop = (slide = 0) => {
  const out = new Float32Array(N * 3)
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const u = x + slide, p = y * W + x, v = 25 * Math.sin(u / 1.1) + 18 * Math.sin(y / 1.4 + u / 2.9) + 14 * Math.sin(u / .83 - y / 1.3 + 1)
    out[p * 3] = 75 + v + 8 * Math.sin(y / 1.2 + u / 1.7)
    out[p * 3 + 1] = 55 + .75 * v + 6 * Math.cos(u / 1.5 - y / 2.2)
    out[p * 3 + 2] = 40 + .5 * v + 5 * Math.sin((u + y) / 1.9)
  }
  return out
}
/** A soft glow's alpha: a Gaussian of `sigma` px peaking at `peak` round (cx, cy). */
const glowAlpha = (cx: number, cy: number, sigma: number, peak: number) =>
  Float32Array.from({ length: N }, (_, p) => { const x = p % W, y = p / W | 0; return peak * Math.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * sigma * sigma)) })
/** Deterministic grain of about +-1 code. */
const grain = (p: number, c: number) => Math.sin(p * 12.9898 + c * 78.233) * 43758.5453 % 1
type Blend = 'over' | 'add' | 'screen'
/** The frame: backdrop `behind` under a light of colour `colour` (BGR) at strength `alpha`, by `blend`, with grain. */
const compose = (behind: Float32Array, alpha: Float32Array, colour: number[], blend: Blend = 'over') => {
  const out = new Float32Array(N * 3)
  for (let p = 0; p < N; p++) for (let c = 0; c < 3; c++) {
    const b = behind[p * 3 + c], a = alpha[p], light = a * colour[c]
    const v = blend === 'over' ? a * colour[c] + (1 - a) * b : blend === 'add' ? b + light : 255 - (255 - b) * (255 - light) / 255
    out[p * 3 + c] = Math.min(255, v) + grain(p, c)
  }
  return out
}
const everywhere = new Uint8Array(N).fill(1)
const inBox = (x0: number, y0: number, size: number) => { const out: number[] = []; for (let y = y0; y < y0 + size; y++) for (let x = x0; x < x0 + size; x++) out.push(y * W + x); return out }

test('fitBlend recovers a constant alpha over effect and ranks alpha over first', () => {
  const behind = backdrop(), frame = compose(behind, new Float32Array(N).fill(.4), [60, 170, 250])
  const fit = fitBlend(frame, behind, inBox(40, 40, 9))
  assert.ok(Math.abs(fit.over.alpha - .4) < .02, `alpha ${fit.over.alpha}`)
  fit.over.colour.forEach((v, c) => assert.ok(Math.abs(v - [60, 170, 250][c]) < 6, `colour ${fit.over.colour}`))
  assert.ok(fit.over.rms < 1.5 && fit.add.rms > 3 * fit.over.rms && fit.screen.rms > 3 * fit.over.rms, `rms ${fit.over.rms} ${fit.add.rms} ${fit.screen.rms}`)
  // One alpha for all channels: the per channel slopes agree.
  assert.ok(Math.max(...fit.slopes) - Math.min(...fit.slopes) < .05, `slopes ${fit.slopes}`)
  // The alpha pools every channel's texture, so a channel with none (flat blue) does not blind it.
  const flatBlue = behind.map((v, k) => k % 3 === 0 ? 60 : v), fitted = fitBlend(compose(flatBlue, new Float32Array(N).fill(.4), [60, 170, 250]), flatBlue, inBox(40, 40, 9))
  assert.ok(Math.abs(fitted.over.alpha - .4) < .02, `alpha with a flat blue ${fitted.over.alpha}`)
})

test('fitBlend ranks additive and screen light first when the frame was made so', () => {
  const behind = backdrop()
  const add = fitBlend(compose(behind, new Float32Array(N).fill(.5), [40, 90, 120], 'add'), behind, inBox(40, 40, 9))
  assert.ok(add.add.rms < add.over.rms + .05 && add.add.rms < add.screen.rms / 3, `add ${add.add.rms} over ${add.over.rms} screen ${add.screen.rms}`)
  const screen = fitBlend(compose(behind, new Float32Array(N).fill(.8), [60, 170, 250], 'screen'), behind, inBox(40, 40, 9))
  assert.ok(screen.screen.rms < screen.over.rms / 3 && screen.screen.rms < screen.add.rms / 3, `screen ${screen.screen.rms} over ${screen.over.rms} add ${screen.add.rms}`)
})

test('glowWindows flags a soft glow over the backdrop and blendVotes names its blend', () => {
  const behind = backdrop(), alpha = glowAlpha(80, 60, 30, .7)
  for (const blend of ['over', 'add', 'screen'] as Blend[]) {
    const frame = compose(behind, alpha, blend === 'over' ? [60, 170, 250] : blend === 'add' ? [30, 80, 140] : [60, 170, 250], blend)
    const { windows, columns, rows } = blendWindows(frame, behind, everywhere, W, H)
    const keep = glowWindows(windows, columns, rows, { rms: 6 }), votes = blendVotes(windows, keep)
    const kept = keep.reduce((s, v) => s + v, 0), best = Math.max(votes.over, votes.add, votes.screen)
    assert.ok(kept > 50, `${blend}: kept ${kept}`)
    assert.equal(votes[blend], best, `${blend}: votes ${JSON.stringify(votes)}`)
  }
  // Nothing is flagged far from the glow, where the frame is the backdrop.
  const frame = compose(behind, alpha, [60, 170, 250]), { windows, columns, rows } = blendWindows(frame, behind, everywhere, W, H), keep = glowWindows(windows, columns, rows)
  windows.forEach((w, k) => { if (Math.hypot(w.x - 80, w.y - 60) > 100) assert.equal(keep[k], 0, `window at ${w.x}, ${w.y}`) })
})

test('glowWindows leaves out opaque drawings, shadows, flat backdrop and small groups', () => {
  const behind = backdrop()
  // An opaque drawing: the frame does not follow the backdrop at all.
  const opaque = compose(behind, new Float32Array(N).fill(1), [200, 200, 210])
  let fit = blendWindows(opaque, behind, everywhere, W, H)
  assert.equal(glowWindows(fit.windows, fit.columns, fit.rows).reduce((s, v) => s + v, 0), 0)
  // A flat pale drawing: its alpha over fit is near 1 within the grain, and grain alone can take it under 0.97.
  const pale = new Float32Array(N * 3)
  for (let p = 0; p < N; p++) for (let c = 0; c < 3; c++) pale[p * 3 + c] = 200 + 1.5 * grain(p, c) + .04 * behind[p * 3 + c]
  fit = blendWindows(pale, behind, everywhere, W, H)
  assert.ok(glowWindows(fit.windows, fit.columns, fit.rows, { shown: 0 }).reduce((s, v) => s + v, 0) > 0)
  assert.equal(glowWindows(fit.windows, fit.columns, fit.rows).reduce((s, v) => s + v, 0), 0)
  // A shadow: translucent, but darker than the backdrop.
  const shadow = compose(behind, glowAlpha(80, 60, 30, .6), [5, 5, 8])
  fit = blendWindows(shadow, behind, everywhere, W, H)
  assert.equal(glowWindows(fit.windows, fit.columns, fit.rows).reduce((s, v) => s + v, 0), 0)
  // Weak texture (a spread of about 5 codes) shows through a faint glow, but too little to fit reliably.
  const weak = backdrop().map((v, k) => 60 + (v - 60) / 5), weakFrame = compose(weak, glowAlpha(80, 60, 30, .25), [60, 170, 250])
  fit = blendWindows(weakFrame, weak, everywhere, W, H)
  assert.ok(glowWindows(fit.windows, fit.columns, fit.rows, { texture: 0 }).reduce((s, v) => s + v, 0) > 0)
  assert.equal(glowWindows(fit.windows, fit.columns, fit.rows).reduce((s, v) => s + v, 0), 0)
  // Flat backdrop: nothing conditions the fit.
  const flat = new Float32Array(N * 3).fill(60), flatFrame = compose(flat, glowAlpha(80, 60, 30, .6), [60, 170, 250])
  fit = blendWindows(flatFrame, flat, everywhere, W, H)
  assert.equal(glowWindows(fit.windows, fit.columns, fit.rows).reduce((s, v) => s + v, 0), 0)
  // A translucent patch the size of a few windows is a coincidence, not a glow.
  const patch = new Float32Array(N)
  for (const p of inBox(100, 30, 9)) patch[p] = .5
  fit = blendWindows(compose(behind, patch, [60, 170, 250]), behind, everywhere, W, H)
  assert.ok(glowWindows(fit.windows, fit.columns, fit.rows, { group: 1 }).reduce((s, v) => s + v, 0) > 0)
  assert.equal(glowWindows(fit.windows, fit.columns, fit.rows).reduce((s, v) => s + v, 0), 0)
})

test('solveGlow gives each pixel its alpha under a smooth colour, and the layer slides the backdrop under the glow', () => {
  const behind = backdrop(), alpha = glowAlpha(80, 60, 30, .7), colour = [60, 170, 250], frame = compose(behind, alpha, colour)
  const { windows, columns, rows } = blendWindows(frame, behind, everywhere, W, H), keep = glowWindows(windows, columns, rows)
  const field = effectFields(windows, keep, columns, rows, W, H, 3, 7, 12), solved = solveGlow(frame, behind, field, everywhere, W)
  let n = 0, error = 0, exact = 0
  for (let p = 0; p < N; p++) {
    if (!solved.decided[p]) continue
    n++; error += Math.abs(solved.alpha[p] - alpha[p])
    for (let c = 0; c < 3; c++) exact = Math.max(exact, Math.abs(solved.alpha[p] * solved.colour[p * 3 + c] + (1 - solved.alpha[p]) * behind[p * 3 + c] - frame[p * 3 + c]))
  }
  assert.ok(n > 2000, `decided ${n}`)
  assert.ok(error / n < .03, `mean alpha error ${error / n}`)
  // The straight colour gives the frame back over its own backdrop.
  assert.ok(exact < .01, `rebuild ${exact}`)
  // Held over the backdrop slid 11 px, the layer is right where an opaque layer carries the old backdrop.
  const slid = backdrop(11), truth = compose(slid, alpha, colour)
  let opaqueBad = 0, glowBad = 0
  for (let p = 0; p < N; p++) {
    if (!solved.decided[p]) continue
    let eo = 0, eg = 0
    for (let c = 0; c < 3; c++) {
      eo = Math.max(eo, Math.abs(frame[p * 3 + c] - truth[p * 3 + c]))
      eg = Math.max(eg, Math.abs(solved.alpha[p] * solved.colour[p * 3 + c] + (1 - solved.alpha[p]) * slid[p * 3 + c] - truth[p * 3 + c]))
    }
    opaqueBad += Number(eo > 12); glowBad += Number(eg > 12)
  }
  assert.ok(opaqueBad > 500 && glowBad < opaqueBad / 20, `over 12 codes: opaque ${opaqueBad}, glow ${glowBad}`)
})

test('solveGlow leaves a drawing next to the glow opaque', () => {
  const behind = backdrop(), alpha = glowAlpha(80, 60, 30, .7), frame = compose(behind, alpha, [60, 170, 250])
  // A pale drawing standing in the glow's reach (x 96 to 104): its change points toward white, not the glow's colour.
  for (let y = 40; y < 80; y++) for (let x = 96; x < 104; x++) { const p = y * W + x; frame[p * 3] = 215; frame[p * 3 + 1] = 210; frame[p * 3 + 2] = 205 }
  const { windows, columns, rows } = blendWindows(frame, behind, everywhere, W, H), keep = glowWindows(windows, columns, rows)
  const solved = solveGlow(frame, behind, effectFields(windows, keep, columns, rows, W, H, 3, 7, 12), everywhere, W)
  let inDrawing = 0
  for (let y = 40; y < 80; y++) for (let x = 96; x < 104; x++) inDrawing += solved.decided[y * W + x]
  assert.equal(inDrawing, 0)
  // The glow itself is decided: its centre, and most of its core outside the drawing.
  assert.equal(solved.decided[60 * W + 80], 1, 'the glow centre is decided')
  let core = 0, coreDecided = 0
  for (let y = 40; y < 80; y++) for (let x = 60; x < 96; x++) { core++; coreDecided += solved.decided[y * W + x] }
  assert.ok(coreDecided > .9 * core, `core decided ${coreDecided} of ${core}`)
})

test('effectFields weights each colour by its alpha, and keeps a light brighter than the code range', () => {
  const fit = (alpha: number, colour: number[]) => ({ n: 49, texture: 100, behind: [40, 40, 40], over: { alpha, colour, rms: 1 }, add: { light: [0, 0, 0], rms: 9 }, screen: { light: [0, 0, 0], rms: 9 }, slopes: [0, 0, 0] })
  // A strong window and a faint one with a poorly pinned colour, at the same grid node.
  const windows: Window[] = [{ i: 10, j: 10, x: 33, y: 33, fit: fit(.8, [60, 170, 250]) }, { i: 10, j: 10, x: 33, y: 33, fit: fit(.05, [900, 900, 900]) }]
  let field = effectFields(windows, Uint8Array.of(1, 1), 40, 30, W, H, 3, 7, 12)
  const at = (33 * W + 33) * 3
  ;[60, 170, 250].forEach((v, c) => assert.ok(Math.abs(field.colour[at + c] - v) < 60, `colour ${field.colour.slice(at, at + 3)}`))
  assert.ok(Math.abs(field.alpha[33 * W + 33] - .425) < 1e-3 && field.weight[33 * W + 33] > .5)
  // A red of 600 codes survives into the field (the solve then raises alpha until the stored colour fits).
  field = effectFields([{ i: 10, j: 10, x: 33, y: 33, fit: fit(.3, [40, 180, 600]) }], Uint8Array.of(1), 40, 30, W, H, 3, 7, 12)
  assert.ok(Math.abs(field.colour[at + 2] - 600) < 1, `red ${field.colour[at + 2]}`)
  assert.ok(field.weight[100 * W + 150] < 1e-3, 'no field far from every window')
})

test('solveGlow leaves pixels far from the effect, and pixels it does not change, as they are', () => {
  const behind = backdrop(), alpha = glowAlpha(40, 60, 20, .7)
  // To the right the backdrop is flat (x 114 on, y 10 to 50), so no window there can say anything, and a patch of
  // the glow's own colour at half strength (x 120 to 130, y 20 to 40) would fit the glow exactly with little evidence near
  // saying it is the glow.
  for (let y = 10; y < 50; y++) for (let x = 114; x < W; x++) for (let c = 0; c < 3; c++) behind[(y * W + x) * 3 + c] = 60
  const frame = compose(behind, alpha, [60, 170, 250])
  for (let y = 20; y < 40; y++) for (let x = 120; x < 130; x++) for (let c = 0; c < 3; c++) frame[(y * W + x) * 3 + c] = .5 * behind[(y * W + x) * 3 + c] + .5 * [60, 170, 250][c]
  // A drawing the colour of the backdrop inside the glow's reach (x 66 to 74): the frame there is the backdrop.
  for (let y = 50; y < 70; y++) for (let x = 66; x < 74; x++) for (let c = 0; c < 3; c++) frame[(y * W + x) * 3 + c] = behind[(y * W + x) * 3 + c]
  const { windows, columns, rows } = blendWindows(frame, behind, everywhere, W, H), keep = glowWindows(windows, columns, rows)
  const solved = solveGlow(frame, behind, effectFields(windows, keep, columns, rows, W, H, 3, 7, 12), everywhere, W)
  let far = 0, flat = 0
  for (let y = 20; y < 40; y++) for (let x = 120; x < 130; x++) far += solved.decided[y * W + x]
  for (let y = 50; y < 70; y++) for (let x = 66; x < 74; x++) flat += solved.decided[y * W + x]
  assert.equal(far, 0)
  assert.equal(flat, 0)
  assert.ok(solved.decided.reduce((n, v) => n + v, 0) > 1000, 'the glow itself is decided')
})

test('a light brighter than the code range raises alpha until the colour fits', () => {
  assert.equal(leastAlpha(100, 100), 0)
  assert.ok(Math.abs(leastAlpha(155, 55) - .5) < 1e-9)
  assert.ok(Math.abs(leastAlpha(20, 80) - .75) < 1e-9)
  // Alpha over with a red of 600 codes (a light alpha over with a colour in range cannot give): the stored colour stays
  // in range, alpha rises to the least that fits, and the frame is still rebuilt exactly.
  const behind = backdrop(), alpha = glowAlpha(80, 60, 30, .35), frame = new Float32Array(N * 3), hot = [40, 180, 600]
  for (let p = 0; p < N; p++) for (let c = 0; c < 3; c++) frame[p * 3 + c] = Math.min(255, alpha[p] * hot[c] + (1 - alpha[p]) * behind[p * 3 + c])
  const { windows, columns, rows } = blendWindows(frame, behind, everywhere, W, H), keep = glowWindows(windows, columns, rows)
  const solved = solveGlow(frame, behind, effectFields(windows, keep, columns, rows, W, H, 3, 7, 12), everywhere, W)
  let n = 0
  for (let p = 0; p < N; p++) {
    if (!solved.decided[p]) continue
    n++
    for (let c = 0; c < 3; c++) {
      assert.ok(solved.colour[p * 3 + c] <= 255 + 1e-3)
      assert.ok(solved.alpha[p] >= leastAlpha(frame[p * 3 + c], behind[p * 3 + c]) - 1e-6)
      assert.ok(Math.abs(solved.alpha[p] * solved.colour[p * 3 + c] + (1 - solved.alpha[p]) * behind[p * 3 + c] - frame[p * 3 + c]) < .05)
    }
  }
  assert.ok(n > 1000, `decided ${n}`)
})

test("solveGlow's strength source reads the alpha field instead of the projection", () => {
  const behind = backdrop(), alpha = glowAlpha(80, 60, 30, .7), frame = compose(behind, alpha, [60, 170, 250])
  const { windows, columns, rows } = blendWindows(frame, behind, everywhere, W, H), keep = glowWindows(windows, columns, rows)
  const field = effectFields(windows, keep, columns, rows, W, H, 3, 7, 12)
  field.alpha.fill(.9)
  const solved = solveGlow(frame, behind, field, everywhere, W, { from: 'strength' })
  let n = 0
  for (let p = 0; p < N; p++) if (solved.decided[p]) { n++; assert.ok(solved.alpha[p] >= .9 - 1e-6) }
  assert.ok(n > 1000, `decided ${n}`)
})

/** A window fit that passes every gate of glowWindows (texture 100, alpha 0.5 so 5 codes of texture show, rms 1, 20 codes of light). */
const passing = (): BlendFit => ({ n: 49, texture: 100, behind: [60, 60, 60], over: { alpha: .5, colour: [100, 100, 100], rms: 1 }, add: { light: [20, 20, 20], rms: 1.2 }, screen: { light: [20, 20, 20], rms: 1.3 }, slopes: [.5, .5, .5] })

test('blendWindows fits a window only when enough of it is usable', () => {
  const behind = backdrop(), frame = compose(behind, new Float32Array(N).fill(.4), [60, 170, 250]), use = new Uint8Array(N)
  // Usable up to x 80: the window at x 75 has 6 of its 7 columns (42 of 49 px, over the 0.8 fill), the one at x 78 has 3.
  for (let p = 0; p < N; p++) use[p] = Number(p % W <= 80)
  const { windows } = blendWindows(frame, behind, use, W, H)
  assert.ok(windows.length > 0)
  assert.equal(Math.max(...windows.map(w => w.i)), 25)
  for (const w of windows) assert.ok(w.fit.n >= 40, `window ${w.i}, ${w.j} fitted on ${w.fit.n} px`)
})

test('glowWindows groups windows 8-connected, so a glow along a diagonal is one group', () => {
  // Twelve windows touching only at their corners: one group of 12 when diagonals connect, twelve groups of 1 otherwise.
  const diagonal: Window[] = Array.from({ length: 12 }, (_, k) => ({ i: k, j: k, x: 3 + 3 * k, y: 3 + 3 * k, fit: passing() }))
  assert.equal(glowWindows(diagonal, 20, 20).reduce((s, v) => s + v, 0), 12)
  // Eleven in a row are one group too small.
  const row: Window[] = Array.from({ length: 11 }, (_, k) => ({ i: k, j: 2, x: 3 + 3 * k, y: 9, fit: passing() }))
  assert.equal(glowWindows(row, 20, 20).reduce((s, v) => s + v, 0), 0)
})

test('blendVotes counts a tie when the best two blends fit within 3%, after the penalty on alpha over', () => {
  const window = (over: number, add: number, screen: number): Window => {
    const fit = passing()
    return { i: 0, j: 0, x: 3, y: 3, fit: { ...fit, over: { ...fit.over, rms: over }, add: { ...fit.add, rms: add }, screen: { ...fit.screen, rms: screen } } }
  }
  const keep = Uint8Array.of(1)
  // Alpha over at 1 code is 1.1 once penalised, the same as additive light at 1.1: a tie.
  assert.deepEqual({ ...blendVotes([window(1, 1.1, 5)], keep), slopes: [] }, { over: 0, add: 0, screen: 0, tie: 1, slopes: [] })
  // Additive at 1.05 is 5% under alpha over's penalised 1.1: additive wins, although alpha over fits better unpenalised.
  assert.deepEqual({ ...blendVotes([window(1, 1.05, 5)], keep), slopes: [] }, { over: 0, add: 1, screen: 0, tie: 0, slopes: [] })
  // Alpha over at 1 against additive at 1.2: alpha over wins.
  assert.deepEqual({ ...blendVotes([window(1, 1.2, 5)], keep), slopes: [] }, { over: 1, add: 0, screen: 0, tie: 0, slopes: [] })
})

/** A field that says the effect's colour is `colour` everywhere, with full weight. */
const fieldOf = (colour: number[]) => ({ colour: Float32Array.from({ length: N * 3 }, (_, k) => colour[k % 3]), alpha: new Float32Array(N).fill(.5), weight: new Float32Array(N).fill(1) })

test('solveGlow leaves a pixel the effect covers almost fully (alpha over 0.98) opaque', () => {
  // Alpha from 0.90 at x 0 to 1 at x 159, over the textured backdrop.
  const behind = backdrop(), alpha = Float32Array.from({ length: N }, (_, p) => .9 + .1 * (p % W) / (W - 1)), colour = [60, 170, 250]
  const solved = solveGlow(compose(behind, alpha, colour), behind, fieldOf(colour), everywhere, W)
  let strong = 0, weak = 0, weakDecided = 0
  for (let p = 0; p < N; p++) {
    if (alpha[p] >= .995) strong += solved.decided[p]
    if (alpha[p] <= .96) { weak++; weakDecided += solved.decided[p] }
  }
  assert.equal(strong, 0)
  assert.ok(weakDecided > .9 * weak, `alpha under 0.96: ${weakDecided} of ${weak} decided`)
})

test('solveGlow says nothing where the effect colour is within 8 codes of the backdrop', () => {
  // The frame is the backdrop with grain, and the field's colour is the backdrop plus 3 codes: a projection on a
  // difference that small reads the grain as alpha.
  const behind = backdrop(), frame = Float32Array.from(behind, (v, k) => v + grain(k / 3 | 0, k % 3))
  const field = { colour: Float32Array.from(behind, v => v + 3), alpha: new Float32Array(N).fill(.5), weight: new Float32Array(N).fill(1) }
  assert.equal(solveGlow(frame, behind, field, everywhere, W).decided.reduce((n, v) => n + v, 0), 0)
  // Control: a colour 60 codes off the backdrop at alpha 0.3 over the same backdrop is decided nearly everywhere.
  const far = { ...field, colour: Float32Array.from(behind, v => v + 60) }, lit = Float32Array.from(frame, v => v + 18)
  assert.ok(solveGlow(lit, behind, far, everywhere, W).decided.reduce((n, v) => n + v, 0) > .95 * N)
})

test('showThrough measures the share of the backdrop texture the frame shows', () => {
  const behind = backdrop(), colour = [60, 170, 250]
  const over = compose(behind, new Float32Array(N).fill(.4), colour), shown = showThrough(over, behind, everywhere, W, 60 * W + 80)
  assert.ok(Math.abs(shown.slope - .6) < .05, `slope ${shown.slope}`)
  assert.ok(shown.spread > 10, `spread ${shown.spread}`)
  const flat = Float32Array.from({ length: N * 3 }, (_, k) => [120, 120, 125][k % 3] + grain(k / 3 | 0, k % 3)), none = showThrough(flat, behind, everywhere, W, 60 * W + 80)
  assert.ok(Math.abs(none.slope) < .05, `flat slope ${none.slope}`)
  // Only usable pixels count: a neighbourhood with one usable pixel has no spread.
  const one = new Uint8Array(N)
  one[60 * W + 80] = 1
  assert.equal(showThrough(over, behind, one, W, 60 * W + 80).spread, 0)
})

test('solveGlow keeps a flat drawing opaque where the backdrop texture it would show is absent', () => {
  // The backdrop's texture runs along the line from the drawing's colour D away from the effect's colour C, so at every
  // pixel the flat drawing is exactly alpha over C with alpha t / (1 + t): one pixel alone cannot tell it from a glow.
  const C = [150, 170, 200], D = [120, 130, 140], behind = new Float32Array(N * 3)
  for (let p = 0; p < N; p++) {
    const x = p % W, y = p / W | 0, t = 1.2 + .9 * Math.sin(x / 1.3 + y / 2.1) * Math.cos(y / 1.7 - x / 3.1)
    for (let c = 0; c < 3; c++) behind[p * 3 + c] = D[c] + t * (D[c] - C[c])
  }
  // Left half (x under 80): the flat drawing. Right half: a real translucent effect of alpha 0.45 over the same backdrop.
  const frame = new Float32Array(N * 3)
  for (let p = 0; p < N; p++) for (let c = 0; c < 3; c++) frame[p * 3 + c] = (p % W < 80 ? D[c] : .45 * C[c] + .55 * behind[p * 3 + c]) + grain(p, c)
  // Over a flat backdrop (y 100 on), the same effect has no texture to show, so the rule cannot speak there.
  for (let p = 100 * W; p < N; p++) for (let c = 0; c < 3; c++) { behind[p * 3 + c] = 70; frame[p * 3 + c] = .45 * C[c] + .55 * 70 + grain(p, c) }
  const solved = solveGlow(frame, behind, fieldOf(C), everywhere, W)
  let drawing = 0, drawingN = 0, effect = 0, effectN = 0, flat = 0, flatN = 0
  for (let y = 4; y < H - 4; y++) for (let x = 4; x < W - 4; x++) {
    if (x > 74 && x < 86) continue
    const p = y * W + x
    if (y >= 104) { flatN++; flat += solved.decided[p] }
    else if (y < 96 && x < 80) { drawingN++; drawing += solved.decided[p] }
    else if (y < 96) { effectN++; effect += solved.decided[p] }
  }
  assert.equal(drawing, 0, `flat drawing decided ${drawing} of ${drawingN}`)
  assert.ok(effect > .95 * effectN, `effect decided ${effect} of ${effectN}`)
  assert.ok(flat > .95 * flatN, `effect over flat backdrop decided ${flat} of ${flatN}`)
  // Without the rule every drawing pixel would pass as an effect: the residual test alone cannot see it.
  const loose = solveGlow(frame, behind, fieldOf(C), everywhere, W, { visible: Infinity })
  let passed = 0
  for (let y = 4; y < 96; y++) for (let x = 4; x < 75; x++) passed += loose.decided[y * W + x]
  assert.ok(passed > .9 * 92 * 71, `without the rule ${passed} drawing pixels decided`)
})

test('solveGlow keeps a strong streaky effect: the backdrop texture it lets through is too faint to demand', () => {
  // Alpha 0.85 to 0.95 changing from pixel to pixel (a flame's streaks) over the textured backdrop: only 5 to 15% of the
  // backdrop's texture (under 4 codes) shows, and the streaks move the local slope more than that, so the rule must not
  // judge these pixels by it.
  const behind = backdrop(), colour = [60, 170, 250], alpha = Float32Array.from({ length: N }, (_, p) => .9 + .05 * grain(p, 7))
  const frame = compose(behind, alpha, colour), solved = solveGlow(frame, behind, fieldOf(colour), everywhere, W)
  let decided = 0, n = 0, shownUnder = 0, sampled = 0, slopeUnder = 0
  for (let y = 4; y < H - 4; y++) for (let x = 4; x < W - 4; x++) {
    const p = y * W + x
    n++; decided += solved.decided[p]
    if (p % 7) continue
    const shown = showThrough(frame, behind, everywhere, W, p)
    sampled++; shownUnder += Number((1 - alpha[p]) * shown.spread < 4); slopeUnder += Number(shown.slope < .5 * (1 - alpha[p]))
  }
  assert.ok(decided > .98 * n, `decided ${decided} of ${n}`)
  assert.ok(shownUnder > .9 * sampled, `texture shown under 4 codes at ${shownUnder} of ${sampled}`)
  // The slope alone would throw many of them out.
  assert.ok(slopeUnder > .03 * sampled, `slope under half of 1 - alpha at ${slopeUnder} of ${sampled}`)
})

test('solveGlow reads the rule over the window the backdrop sweeps in one step where the backdrop round a pixel is flat', () => {
  // Stripes of 12 px: textured backdrop, then flat. Left of x 80 a flat drawing that is exactly alpha 0.3 over the
  // effect's colour on the flat stripes, right of it the effect itself at alpha 0.3.
  const C = [60, 170, 250], textured = backdrop(), behind = new Float32Array(N * 3), frame = new Float32Array(N * 3)
  const flatStripe = (x: number) => x % 24 >= 12
  for (let p = 0; p < N; p++) for (let c = 0; c < 3; c++) {
    const x = p % W, b = flatStripe(x) ? 70 : textured[p * 3 + c]
    behind[p * 3 + c] = b
    frame[p * 3 + c] = (x < 80 ? .3 * C[c] + .7 * 70 : .3 * C[c] + .7 * b) + grain(p, c)
  }
  const count = (decided: Uint8Array, keep: (x: number) => boolean) => {
    let n = 0, hit = 0
    for (let y = 4; y < H - 4; y++) for (let x = 4; x < W - 4; x++) if (keep(x)) { n++; hit += decided[y * W + x] }
    return { n, hit }
  }
  // The middle of each flat stripe, 3 px or more from the textured ones, so the 5 x 5 window sees no texture.
  const inner = (x: number) => flatStripe(x) && x % 24 >= 15 && x % 24 <= 20
  const swept = solveGlow(frame, behind, fieldOf(C), everywhere, W, { slide: { x: -11.5, y: 0 } }).decided
  const local = solveGlow(frame, behind, fieldOf(C), everywhere, W).decided
  const drawing = count(swept, x => x < 76 && inner(x)), drawingLocal = count(local, x => x < 76 && inner(x))
  assert.equal(drawing.hit, 0, `drawing over flat stripes decided ${drawing.hit} of ${drawing.n}`)
  assert.ok(drawingLocal.hit > .9 * drawingLocal.n, `without the slide ${drawingLocal.hit} of ${drawingLocal.n}`)
  const effect = count(swept, x => x >= 96 && inner(x))
  assert.ok(effect.hit > .95 * effect.n, `effect over flat stripes decided ${effect.hit} of ${effect.n}`)
  // Pixels whose own window has texture keep its verdict: the effect right of the drawing, within one step of it.
  const near = count(swept, x => x >= 82 && x < 92 && !flatStripe(x))
  assert.ok(near.hit > .95 * near.n, `effect beside the drawing decided ${near.hit} of ${near.n}`)
})

test('solveGlow keeps a pixel opaque where the plate does not know the backdrop within one step of it', () => {
  // The effect at alpha 0.4 everywhere over the textured backdrop; the plate knows nothing in columns 70 to 79.
  const behind = backdrop(), colour = [60, 170, 250], frame = compose(behind, new Float32Array(N).fill(.4), colour)
  const known = Uint8Array.from({ length: N }, (_, p) => Number(p % W < 70 || p % W >= 80))
  const solved = solveGlow(frame, behind, fieldOf(colour), everywhere, W, { slide: { x: -11.5, y: .1 }, known }).decided
  let near = 0, far = 0, farN = 0
  for (let y = 4; y < H - 4; y++) for (let x = 4; x < W - 4; x++) {
    const p = y * W + x
    if (x >= 58 && x < 92) near += solved[p]
    else if (x < 56 || x >= 94) { farN++; far += solved[p] }
  }
  assert.equal(near, 0, `decided within one step of the unknown columns: ${near}`)
  assert.ok(far > .95 * farN, `decided further away: ${far} of ${farN}`)
  // Without the slide there is no step to look along, and the rule says nothing.
  const still = solveGlow(frame, behind, fieldOf(colour), everywhere, W, { known }).decided
  let stillNear = 0
  for (let y = 4; y < H - 4; y++) for (let x = 58; x < 70; x++) stillNear += still[y * W + x]
  assert.ok(stillNear > .95 * (H - 8) * 12, `without the slide ${stillNear}`)
})
