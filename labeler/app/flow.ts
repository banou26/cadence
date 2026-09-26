import type { Offset } from './propagate.ts'

/** A frame's pixels as the labeller keeps them: 8-bit RGBA, row after row. */
type Pixels = { width: number; height: number; rgba: Uint8ClampedArray | Uint8Array }

export type FlowOptions = {
  /** How far from the camera's shift a pixel may have moved between the two drawings, each way. */
  reach: number
  /** Half the side of the square patch compared around each pixel. */
  patch: number
  /** Added to a patch's mean squared difference per pixel of displacement, so a flat patch stays put. */
  stay: number
  /** How far round the layer's box the new drawing is looked for. */
  margin: number
  /** A pixel whose colour moved no more than this from the plain copy's keeps the plain copy's label. */
  keep: number
  /** A match adds the layer where the plain copy has none only where its patch fits at most this share of the plain copy's cost. */
  gain: number
}
export const flowDefaults: FlowOptions = { reach: 8, patch: 2, stay: 1.5, margin: 24, keep: 16, gain: .5 }

/**
 * `layer` on frame `to`, found from its labels on frame `from`: every pixel near the layer looks for where its patch
 * came from on `from` (within `reach` of where the camera alone puts it, and within `reach` of the layer's own
 * motion when it walks), and takes the label found there. Where the change map says the world point held, the plain
 * copy stands. `shift` carries `to`'s pixel (x, y) to `from`'s (x + shift.x, y + shift.y); `held`, when given, is 1
 * for a pixel of `to` whose world point did not change densely, so its label is copied without matching.
 * Returns a mask over `to`: 1 where the layer is, and the layer's own motion that was found.
 */
export function flowLayer(from: Pixels, fromLabels: Uint8Array, to: Pixels, shift: Offset, layer: number, held?: Uint8Array, options: FlowOptions = flowDefaults) {
  const { width, height } = to, out = new Uint8Array(width * height)
  // The box of the layer on `to`, where the camera alone would put it, grown by the margin.
  let x0 = width, y0 = height, x1 = -1, y1 = -1
  for (let y = 0; y < height; y++) {
    const sy = y + shift.y
    if (sy < 0 || sy >= height) continue
    for (let x = 0; x < width; x++) {
      const sx = x + shift.x
      if (sx < 0 || sx >= width || fromLabels[sy * width + sx] !== layer) continue
      if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y
    }
  }
  if (x1 < 0) return { mask: out, motion: { x: 0, y: 0 } }
  const m = options.margin
  x0 = Math.max(0, x0 - m); y0 = Math.max(0, y0 - m); x1 = Math.min(width - 1, x1 + m); y1 = Math.min(height - 1, y1 + m)
  const copy = (x: number, y: number) => { const sx = x + shift.x, sy = y + shift.y; return sx >= 0 && sy >= 0 && sx < width && sy < height && fromLabels[sy * width + sx] === layer ? 1 : 0 }
  // Only what changed is matched: the box of the pixels that did not hold, grown by a patch.
  let cx0 = width, cy0 = height, cx1 = -1, cy1 = -1
  for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
    const p = y * width + x
    if (held?.[p]) { out[p] = copy(x, y); continue }
    if (x < cx0) cx0 = x; if (x > cx1) cx1 = x; if (y < cy0) cy0 = y; if (y > cy1) cy1 = y
  }
  if (cx1 < 0) return { mask: out, motion: { x: 0, y: 0 } }
  const motion = layerMotion(from, fromLabels, to, shift, layer, { x0, y0, x1, y1 })
  x0 = Math.max(x0, cx0 - options.patch); y0 = Math.max(y0, cy0 - options.patch); x1 = Math.min(x1, cx1 + options.patch); y1 = Math.min(y1, cy1 + options.patch)
  const displacements: Offset[] = [], r = options.reach
  for (let dy = -r; dy <= r; dy++) for (let dx = -r; dx <= r; dx++) displacements.push({ x: dx, y: dy })
  if (Math.abs(motion.x) > r || Math.abs(motion.y) > r)
    for (let dy = -r; dy <= r; dy++) for (let dx = -r; dx <= r; dx++) displacements.push({ x: motion.x + dx, y: motion.y + dy })
  // Per displacement, the patch's mean squared difference at every pixel of the box through a summed-area table;
  // each pixel keeps the displacement that fits best and takes the label there.
  const bw = x1 - x0 + 1, bh = y1 - y0 + 1, best = new Float32Array(bw * bh).fill(Infinity), label = new Uint8Array(bw * bh), still = new Float32Array(bw * bh)
  const sq = new Float64Array(bw * bh), table = new Float64Array((bw + 1) * (bh + 1)), k = options.patch
  for (const d of displacements) {
    const ox = shift.x + d.x, oy = shift.y + d.y, penalty = options.stay * Math.hypot(d.x, d.y)
    for (let y = 0; y < bh; y++) {
      const ty = y + y0, sy = ty + oy
      for (let x = 0; x < bw; x++) {
        const tx = x + x0, sx = tx + ox, i = y * bw + x
        if (sx < 0 || sy < 0 || sx >= width || sy >= height) { sq[i] = 65025; continue }
        const a = (ty * width + tx) * 4, b = (sy * width + sx) * 4
        const e0 = to.rgba[a] - from.rgba[b], e1 = to.rgba[a + 1] - from.rgba[b + 1], e2 = to.rgba[a + 2] - from.rgba[b + 2]
        sq[i] = (e0 * e0 + e1 * e1 + e2 * e2) / 3
      }
    }
    for (let y = 0; y < bh; y++) {
      let row = 0
      for (let x = 0; x < bw; x++) { row += sq[y * bw + x]; table[(y + 1) * (bw + 1) + x + 1] = table[y * (bw + 1) + x + 1] + row }
    }
    for (let y = 0; y < bh; y++) {
      const ya = Math.max(0, y - k), yb = Math.min(bh, y + k + 1), sy = y + y0 + oy
      for (let x = 0; x < bw; x++) {
        const xa = Math.max(0, x - k), xb = Math.min(bw, x + k + 1)
        const sum = table[yb * (bw + 1) + xb] - table[ya * (bw + 1) + xb] - table[yb * (bw + 1) + xa] + table[ya * (bw + 1) + xa]
        const cost = sum / ((yb - ya) * (xb - xa)) + penalty, i = y * bw + x
        if (!d.x && !d.y) still[i] = cost
        if (cost >= best[i]) continue
        const sx = x + x0 + ox
        best[i] = cost
        label[i] = sx >= 0 && sy >= 0 && sx < width && sy < height && fromLabels[sy * width + sx] === layer ? 1 : 0
      }
    }
  }
  // The plain copy stands where the pixel itself did not change, and the layer is only added where a patch fits much
  // better than staying put: at the edge between a held figure and a redrawn neighbour a patch straddles both, and
  // its best fit drags one's label onto the other (market-pan's woman beside the girl, frames 59 and 77). Taking the
  // layer away needs no such fit: scenery a drawing moved off was hidden on the frame before, so nothing fits it well.
  for (let y = 0; y < bh; y++) for (let x = 0; x < bw; x++) {
    const tx = x + x0, ty = y + y0, p = ty * width + tx, i = y * bw + x
    if (held?.[p]) continue
    const plain = copy(tx, ty), sx = tx + shift.x, sy = ty + shift.y
    let moved = 255
    if (sx >= 0 && sy >= 0 && sx < width && sy < height) {
      const a = p * 4, b = (sy * width + sx) * 4
      moved = Math.max(Math.abs(to.rgba[a] - from.rgba[b]), Math.abs(to.rgba[a + 1] - from.rgba[b + 1]), Math.abs(to.rgba[a + 2] - from.rgba[b + 2]))
    }
    out[p] = moved <= options.keep || (label[i] && !plain && best[i] > options.gain * still[i]) ? plain : label[i]
  }
  return { mask: out, motion }
}

/**
 * The layer's own motion between the two frames, beyond the camera's, as `flowLayer` displaces: `to`'s pixel (x, y)
 * shows what `from` had at (x + shift.x + d.x, y + shift.y + d.y). The displacement within `reach` each way that best
 * fits the layer's inner pixels, each pixel's difference capped so a redrawn limb does not outweigh a held body.
 */
export function layerMotion(from: Pixels, fromLabels: Uint8Array, to: Pixels, shift: Offset, layer: number, box: { x0: number; y0: number; x1: number; y1: number }, reach = 24): Offset {
  const { width, height } = to, points: number[] = []
  for (let y = Math.max(1, box.y0); y <= Math.min(height - 2, box.y1); y++) for (let x = Math.max(1, box.x0); x <= Math.min(width - 2, box.x1); x++) {
    const sx = x + shift.x, sy = y + shift.y
    if (sx < 2 || sy < 2 || sx >= width - 2 || sy >= height - 2) continue
    const q = sy * width + sx
    if (fromLabels[q] === layer && fromLabels[q - 2] === layer && fromLabels[q + 2] === layer && fromLabels[q - 2 * width] === layer && fromLabels[q + 2 * width] === layer) points.push(q)
  }
  if (!points.length) return { x: 0, y: 0 }
  // Every few inner pixels are enough to place a whole figure.
  const step = Math.max(1, Math.floor(points.length / 3000)), sample = points.filter((_, i) => i % step === 0)
  let best = Infinity, motion = { x: 0, y: 0 }
  for (let dy = -reach; dy <= reach; dy++) for (let dx = -reach; dx <= reach; dx++) {
    let cost = 0
    for (const q of sample) {
      const sx = q % width, sy = (q - sx) / width, tx = sx - shift.x - dx, ty = sy - shift.y - dy
      if (tx < 0 || ty < 0 || tx >= width || ty >= height) { cost += 40; continue }
      const a = q * 4, b = (ty * width + tx) * 4
      cost += Math.min(40, Math.max(Math.abs(from.rgba[a] - to.rgba[b]), Math.abs(from.rgba[a + 1] - to.rgba[b + 1]), Math.abs(from.rgba[a + 2] - to.rgba[b + 2])))
    }
    cost += sample.length * .02 * Math.hypot(dx, dy)
    if (cost < best) { best = cost; motion = { x: dx, y: dy } }
  }
  return motion
}

/**
 * 1 for each pixel of a frame whose world point held between the two frames of a change map pair: nothing within
 * `margin` of it changed densely (5 or more of a 3x3, so the camera's one pixel phase lines do not count). `offset` is
 * the frame's whole-pixel place on the atlas grid, `changes` the pair's packed bits in atlas order.
 */
export function heldMask(changes: Uint8Array, offset: Offset, width: number, height: number, atlasWidth: number, atlasHeight: number, margin = 1) {
  const bit = (u: number, v: number) => { if (u < 0 || v < 0 || u >= atlasWidth || v >= atlasHeight) return 1; const a = v * atlasWidth + u; return (changes[a >> 3] >> (7 - (a & 7))) & 1 }
  const dense = new Uint8Array(width * height), out = new Uint8Array(width * height)
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    const u = x + offset.x, v = y + offset.y
    let n = 0
    for (let j = -1; j <= 1; j++) for (let i = -1; i <= 1; i++) n += bit(u + i, v + j)
    dense[y * width + x] = Number(n >= 5)
  }
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    let still = 1
    for (let j = -margin; j <= margin && still; j++) for (let i = -margin; i <= margin; i++) {
      const xx = x + i, yy = y + j
      if (xx >= 0 && yy >= 0 && xx < width && yy < height && dense[yy * width + xx]) { still = 0; break }
    }
    out[y * width + x] = still
  }
  return out
}
