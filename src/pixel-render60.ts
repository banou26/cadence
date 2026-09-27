// Rendering extracted layers at another frame rate: every layer moves along its own path, resampled in time, while
// each drawing is held on the animator's timing. Everything works on plain arrays: BGR floats in 8-bit code units,
// three channels a pixel, or premultiplied BGRA with alpha 0..1.
import { BORDER_CONSTANT, BORDER_REPLICATE, CV_32FC3, CV_32FC4, CV_64FC1, INTER_CUBIC, Mat, WARP_INVERSE_MAP, matFromArray, warpAffine } from '@banou/opencv-wasm'

/** Source and output frame rates, whole frames per second (24 and 60 by default). */
export type Cadence = { source: number; output: number }

/** Where a layer's image origin sits on the output grid at one source frame. */
export type Position = { dx: number; dy: number }

const standard: Cadence = { source: 24, output: 60 }

/**
 * Where output frame `k` falls on the source clock, computed on integers so a source instant is found exactly:
 * `frame` is the source frame showing (the one that started last), `fraction` how far into it, `exact` whether the
 * output instant is that source frame's own instant (at 24 to 60, every fifth output frame, on even source frames).
 */
export const sourceTime = (k: number, cadence: Cadence = standard) => {
  const numerator = k * cadence.source, frame = Math.floor(numerator / cadence.output), rest = numerator - frame * cadence.output
  return { frame, fraction: rest / cadence.output, time: frame + rest / cadence.output, exact: rest === 0 }
}

/** How many output frames cover `frames` source frames: every output instant before the source's end. */
export const outputCount = (frames: number, cadence: Cadence = standard) => Math.ceil(frames * cadence.output / cadence.source)

/** The first output frame showing source frame `frame`: the output instant at or right after that frame starts. */
export const firstOutput = (frame: number, cadence: Cadence = standard) => Math.ceil(frame * cadence.output / cadence.source)

const tangent = (path: readonly Position[], i: number): Position => {
  const n = path.length
  if (n < 2) return { dx: 0, dy: 0 }
  if (i === 0) return { dx: path[1].dx - path[0].dx, dy: path[1].dy - path[0].dy }
  if (i === n - 1) return { dx: path[n - 1].dx - path[n - 2].dx, dy: path[n - 1].dy - path[n - 2].dy }
  return { dx: (path[i + 1].dx - path[i - 1].dx) / 2, dy: (path[i + 1].dy - path[i - 1].dy) / 2 }
}

/**
 * A path sampled once per source frame, read at source time `t`: a cubic through every sample with Catmull-Rom
 * tangents (central differences, one sided at the two ends). At a whole `t` it returns that frame's sample unchanged,
 * so a render there matches the source frame's own place; between samples the velocity is continuous. A steady pan is
 * reproduced exactly everywhere, a steadily accelerating one only between interior samples: the one sided tangent at
 * each end is off by half the acceleration. Before the first sample and after the last the path continues in a
 * straight line at its end tangent.
 */
export const pathAt = (path: readonly Position[], t: number): Position => {
  const n = path.length
  if (!n) throw new RangeError('A path needs at least one sample')
  if (t <= 0 || t >= n - 1) {
    const end = t <= 0 ? 0 : n - 1, m = tangent(path, end), s = t - end
    return s === 0 ? { ...path[end] } : { dx: path[end].dx + m.dx * s, dy: path[end].dy + m.dy * s }
  }
  const i = Math.floor(t), f = t - i
  if (f === 0) return { ...path[i] }
  const a = path[i], b = path[i + 1], ma = tangent(path, i), mb = tangent(path, i + 1)
  const f2 = f * f, f3 = f2 * f, h00 = 2 * f3 - 3 * f2 + 1, h10 = f3 - 2 * f2 + f, h01 = -2 * f3 + 3 * f2, h11 = f3 - f2
  return { dx: h00 * a.dx + h10 * ma.dx + h01 * b.dx + h11 * mb.dx, dy: h00 * a.dy + h10 * ma.dy + h01 * b.dy + h11 * mb.dy }
}

/**
 * Per frame values (a lighting drift grid) at source time `t`: linear between the two frames around it, a copy of the
 * frame's own values at a whole `t`, the first or last frame's outside the samples. Float64, so a whole `t` loses
 * nothing to rounding.
 */
export const gridAt = (frames: readonly ArrayLike<number>[], t: number): Float64Array => {
  if (!frames.length) throw new RangeError('A grid needs at least one frame')
  const last = frames.length - 1, clamped = Math.max(0, Math.min(last, t)), i = Math.floor(clamped), f = clamped - i
  const a = frames[i]
  if (f === 0 || i === last) return Float64Array.from(a)
  const b = frames[i + 1], out = new Float64Array(a.length)
  for (let k = 0; k < out.length; k++) out[k] = (1 - f) * a[k] + f * b[k]
  return out
}

/**
 * An image drawn onto a `width` x `height` grid with its pixel (0, 0) at (`x0`, `y0`), which may be fractional:
 * OpenCV's cubic warp, the kernel every export here is rebuilt with. `channels` 3 is BGR, 4 premultiplied BGRA. Outside
 * the image, 'replicate' repeats its edge (an opaque plate) and 'constant' is transparent zero (a layer).
 */
export const placeImage = (data: Float32Array, imageWidth: number, imageHeight: number, channels: 3 | 4, x0: number, y0: number, width: number, height: number, border: 'replicate' | 'constant'): Float32Array => {
  if (data.length !== imageWidth * imageHeight * channels) throw new RangeError('Image data must match its size and channels')
  using source = matFromArray(imageHeight, imageWidth, channels === 4 ? CV_32FC4 : CV_32FC3, data), warped = new Mat()
  using transform = matFromArray(2, 3, CV_64FC1, [1, 0, -x0, 0, 1, -y0])
  warpAffine(source, warped, transform, { width, height }, INTER_CUBIC | WARP_INVERSE_MAP, border === 'replicate' ? BORDER_REPLICATE : BORDER_CONSTANT, [0, 0, 0, 0])
  return warped.data32F.slice()
}

/**
 * The background where the extraction knows it and the source frame where it does not, in place: each BGR pixel of
 * `behind` mixed toward `fallback` by how little of it the background layer covers, `known` 0..1 (the layer's alpha
 * placed on the grid, clamped). A point no source frame showed as background has nothing to render from, so the caller
 * passes the source frame moved with the background, and at the source frame's own instant a pixel nothing covers is
 * that frame's pixel exactly. Within 1e-6 of 1 counts as known, since the cubic's weights sum to 1 only to rounding.
 * Returns how many pixels took any of `fallback`.
 */
export const fillUnknown = (behind: Float32Array, known: Float32Array, fallback: Float32Array) => {
  if (behind.length !== known.length * 3 || fallback.length !== behind.length) throw new RangeError('Background, coverage and fallback must share the grid')
  let filled = 0
  for (let p = 0; p < known.length; p++) {
    const k = Math.max(0, known[p])
    if (k >= 1 - 1e-6) continue
    filled++
    for (let c = 0; c < 3; c++) behind[p * 3 + c] = k * behind[p * 3 + c] + (1 - k) * fallback[p * 3 + c]
  }
  return filled
}

/**
 * What a frame shows behind a translucent layer, in place: where the layer's straight BGR `color` covers a pixel with
 * `alpha` between 0 and `limit` (0.98), the frame there is alpha * color + (1 - alpha) * behind, so behind is
 * (frame - alpha * color) / (1 - alpha), clamped to 0..255. Pixels the layer leaves alone keep the frame; nearly opaque
 * ones keep it too, since dividing by so little 1 - alpha multiplies the frame's noise. `fillUnknown` takes its fallback
 * from a frame that way, or a translucent effect over a point no frame showed as backdrop would be drawn twice: once in
 * the fallback and once by the layer over it.
 */
export const uncomposite = (frame: Float32Array, color: Float32Array, alpha: Float32Array, limit = .98) => {
  if (frame.length !== alpha.length * 3 || color.length !== frame.length) throw new RangeError('Frame, color and alpha must share the grid')
  for (let p = 0; p < alpha.length; p++) {
    const a = alpha[p]
    if (a <= 0 || a > limit) continue
    for (let c = 0; c < 3; c++) frame[p * 3 + c] = Math.max(0, Math.min(255, (frame[p * 3 + c] - a * color[p * 3 + c]) / (1 - a)))
  }
  return frame
}

/**
 * Premultiplied BGRA `layer` over BGR `out`, in place, the way the scene driver's exports are rebuilt
 * (tests/pixel-recompose.ts): alpha clamped to 0..1, pixels under 1e-3 alpha left alone. `alphaOut`, when given,
 * keeps the largest alpha each pixel received.
 */
export const overPremultiplied = (out: Float32Array, layer: Float32Array, alphaOut?: Float32Array) => {
  const size = out.length / 3
  if (layer.length !== size * 4) throw new RangeError('The layer must be BGRA on the same grid')
  for (let p = 0; p < size; p++) {
    const a = Math.min(1, Math.max(0, layer[p * 4 + 3]))
    if (a < 1e-3) continue
    for (let c = 0; c < 3; c++) out[p * 3 + c] = layer[p * 4 + c] + (1 - a) * out[p * 3 + c]
    if (alphaOut) alphaOut[p] = Math.max(alphaOut[p], a)
  }
}

/** Straight BGR `color` with `alpha` over BGR `out`, in place: alpha * color + (1 - alpha) * out, as street-busy's layers are rebuilt. */
export const overStraight = (out: Float32Array, color: Float32Array, alpha: Float32Array) => {
  if (color.length !== out.length || alpha.length * 3 !== out.length) throw new RangeError('Color and alpha must be on the same grid')
  for (let p = 0; p < alpha.length; p++) {
    const a = alpha[p]
    if (a <= 0) continue
    for (let c = 0; c < 3; c++) out[p * 3 + c] = a * color[p * 3 + c] + (1 - a) * out[p * 3 + c]
  }
}

/**
 * Options of `dragMarks`: the window radius (3, so 7 x 7), the luma correlation over which the frame follows the
 * background's texture (0.6), the change in codes over which carrying the background shows (12), and the alpha a
 * layer pixel needs (0.5).
 */
export type DragOptions = { radius?: number; follows?: number; visible?: number; layerAlpha?: number }

/** What `dragMarks` found per pixel. */
export const Mark = { none: 0, layer: 1, dragged: 2, missed: 3 } as const

const lumaOf = (bgr: Float32Array) => {
  const out = new Float64Array(bgr.length / 3)
  for (let p = 0; p < out.length; p++) out[p] = .0722 * bgr[p * 3] + .7152 * bgr[p * 3 + 1] + .2126 * bgr[p * 3 + 2]
  return out
}

/** Per pixel, the luma correlation of `a` and `b` over a (2 r + 1)^2 window clipped to the grid, 0 where either is flat. */
const windowCorrelation = (a: Float64Array, b: Float64Array, width: number, height: number, r: number) => {
  // Summed area tables of a, b, a^2, b^2 and ab, one row and column of zeros ahead.
  const W = width + 1, tables = Array.from({ length: 5 }, () => new Float64Array(W * (height + 1)))
  const [sa, sb, saa, sbb, sab] = tables
  const add = (t: Float64Array, q: number, value: number) => { t[q] = value + t[q - 1] + t[q - W] - t[q - W - 1] }
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    const p = y * width + x, q = (y + 1) * W + x + 1, u = a[p], v = b[p]
    add(sa, q, u); add(sb, q, v); add(saa, q, u * u); add(sbb, q, v * v); add(sab, q, u * v)
  }
  const correlation = new Float32Array(width * height)
  for (let y = 0; y < height; y++) {
    const y0 = Math.max(0, y - r), y1 = Math.min(height, y + r + 1)
    for (let x = 0; x < width; x++) {
      const x0 = Math.max(0, x - r), x1 = Math.min(width, x + r + 1), n = (y1 - y0) * (x1 - x0)
      const box = (t: Float64Array) => t[y1 * W + x1] - t[y0 * W + x1] - t[y1 * W + x0] + t[y0 * W + x0]
      const ma = box(sa) / n, mb = box(sb) / n, va = Math.max(0, box(saa) / n - ma * ma), vb = Math.max(0, box(sbb) / n - mb * mb)
      correlation[y * width + x] = va > 1e-6 && vb > 1e-6 ? (box(sab) / n - ma * mb) / Math.sqrt(va * vb) : 0
    }
  }
  return correlation
}

/**
 * What a moving layer does to the background at an in-between instant, per pixel of the source frame the layer's
 * drawing comes from, all on that `width` x `height` grid. `source` is the frame, `behindThen` the background layer
 * rendered at that frame, `behindNow` the background at the in-between instant seen from the layer (placed where it is
 * then, less how far the layer itself moved), `alpha` the layer's coverage. A layer pixel (alpha at least `layerAlpha`)
 * is `dragged` when the frame there follows the background's texture (luma correlation over the window at least
 * `follows`), so the layer carries background, copied or
 * seen through a translucent effect, and the background under it changed by over `visible` codes by the instant, so
 * carrying it shows; any other layer pixel is `layer`. A pixel outside the layer (alpha 0) that the background misses
 * by over `visible` codes is `missed`: drawing the layer left out. Background that holds still under the layer
 * (`behindNow` equal to `behindThen`) is never dragged.
 */
export const dragMarks = (source: Float32Array, behindThen: Float32Array, behindNow: Float32Array, alpha: Float32Array, width: number, height: number, options: DragOptions = {}) => {
  const { radius = 3, follows = .6, visible = 12, layerAlpha = .5 } = options, marks = new Uint8Array(alpha.length)
  if (alpha.length !== width * height || source.length !== alpha.length * 3) throw new RangeError('Images must share the grid')
  const differs = (a: Float32Array, b: Float32Array, p: number) => Math.max(Math.abs(a[p * 3] - b[p * 3]), Math.abs(a[p * 3 + 1] - b[p * 3 + 1]), Math.abs(a[p * 3 + 2] - b[p * 3 + 2]))
  const correlation = windowCorrelation(lumaOf(source), lumaOf(behindThen), width, height, radius)
  const counts = { layer: 0, dragged: 0, missed: 0 }
  for (let p = 0; p < alpha.length; p++) {
    if (alpha[p] >= layerAlpha) {
      if (correlation[p] >= follows && differs(behindThen, behindNow, p) > visible) { marks[p] = Mark.dragged; counts.dragged++ }
      else { marks[p] = Mark.layer; counts.layer++ }
    } else if (alpha[p] <= 0 && differs(source, behindThen, p) > visible) { marks[p] = Mark.missed; counts.missed++ }
  }
  return { marks, counts }
}

/**
 * `dragMarks`' marks and counts with every pixel where the background is not known (`known` under 1, within 1e-6)
 * taken out, in place, and counted as `unknown`. Where the background layer never saw a point, whatever stands in
 * for it (the source frame, by `fillUnknown`) is the frame itself, so the texture test would match the frame against
 * itself and call the layer dragged: nothing about dragging can be measured there.
 */
export const leaveUnknown = (marks: Uint8Array, counts: { layer: number; dragged: number; missed: number }, known: Float32Array) => {
  if (known.length !== marks.length) throw new RangeError('Marks and coverage must share the grid')
  const out = { ...counts, unknown: 0 }
  for (let p = 0; p < marks.length; p++) {
    if (!marks[p] || known[p] >= 1 - 1e-6) continue
    out[marks[p] === Mark.dragged ? 'dragged' : marks[p] === Mark.layer ? 'layer' : 'missed']--
    out.unknown++
    marks[p] = Mark.none
  }
  return out
}
