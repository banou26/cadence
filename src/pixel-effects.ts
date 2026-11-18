// Light effects (a glow, a flare, a fire trail) lying over a known backdrop, as semi-transparent layers. The backdrop
// under the effect is known (a sliding plate), so each pixel gives frame = blend(effect, backdrop); one pixel cannot give
// both an effect's strength and its colour, so the effect's colour is taken from windows where the backdrop has texture
// (the texture under a translucent effect shows through it, which pins the blend) and held smooth across the effect.
// Everything works on plain arrays: BGR floats in 8-bit code units, three channels a pixel.

/** The three blends a light effect can use, fitted to one window of pixels. */
export type BlendFit = {
  /** Pixels fitted. */
  n: number
  /** Mean over the channels of the backdrop's variance in the window (codes squared): how well it conditions a fit. */
  texture: number
  /** Mean backdrop colour. */
  behind: number[]
  /** Alpha over: frame = alpha * colour + (1 - alpha) * behind, one alpha for all channels. */
  over: { alpha: number; colour: number[]; rms: number }
  /** Additive light: frame = behind + light. */
  add: { light: number[]; rms: number }
  /** Screen: frame = 255 - (255 - behind) * (255 - light) / 255, light 0 to 255 per channel. */
  screen: { light: number[]; rms: number }
  /** A free line per channel (frame = slope * behind + offset): alpha over gives three equal slopes 1 - alpha. */
  slopes: number[]
}

/**
 * Least squares fits of the frame against the backdrop over `pixels` (indices), under alpha over, additive and screen
 * blends, each effect held constant over the window. Rms values are per channel sample, in codes.
 */
export const fitBlend = (frame: Float32Array, behind: Float32Array, pixels: ArrayLike<number>): BlendFit => {
  const n = pixels.length, mF = [0, 0, 0], mB = [0, 0, 0]
  for (let k = 0; k < n; k++) for (let c = 0; c < 3; c++) { mF[c] += frame[pixels[k] * 3 + c]; mB[c] += behind[pixels[k] * 3 + c] }
  for (let c = 0; c < 3; c++) { mF[c] /= n; mB[c] /= n }
  const sff = [0, 0, 0], sbb = [0, 0, 0], sfb = [0, 0, 0], tfb = [0, 0, 0], tbb = [0, 0, 0], tff = [0, 0, 0]
  for (let k = 0; k < n; k++) {
    const p = pixels[k]
    for (let c = 0; c < 3; c++) {
      const f = frame[p * 3 + c], b = behind[p * 3 + c], df = f - mF[c], db = b - mB[c]
      sff[c] += df * df; sbb[c] += db * db; sfb[c] += df * db
      tff[c] += (f - 255) ** 2; tbb[c] += (b - 255) ** 2; tfb[c] += (f - 255) * (b - 255)
    }
  }
  const slope = (sfb[0] + sfb[1] + sfb[2]) / Math.max(1e-9, sbb[0] + sbb[1] + sbb[2]), alpha = 1 - slope
  let overSse = 0, addSse = 0, screenSse = 0
  const colour = [0, 0, 0], light = [0, 0, 0], screenLight = [0, 0, 0], slopes = [0, 0, 0]
  for (let c = 0; c < 3; c++) {
    overSse += sff[c] - 2 * slope * sfb[c] + slope * slope * sbb[c]
    colour[c] = (mF[c] - slope * mB[c]) / (Math.abs(alpha) < 1e-6 ? 1e-6 : alpha)
    light[c] = mF[c] - mB[c]
    addSse += sff[c] - 2 * sfb[c] + sbb[c]
    // Screen: frame - 255 = s (behind - 255) with s = 1 - light / 255 in 0..1.
    const s = Math.max(0, Math.min(1, tfb[c] / Math.max(1e-9, tbb[c])))
    screenLight[c] = 255 * (1 - s)
    screenSse += tff[c] - 2 * s * tfb[c] + s * s * tbb[c]
    slopes[c] = sfb[c] / Math.max(1e-9, sbb[c])
  }
  const rms = (sse: number) => Math.sqrt(Math.max(0, sse) / (3 * n))
  return {
    n, texture: (sbb[0] + sbb[1] + sbb[2]) / (3 * n), behind: mB,
    over: { alpha, colour, rms: rms(overSse) }, add: { light, rms: rms(addSse) }, screen: { light: screenLight, rms: rms(screenSse) }, slopes,
  }
}

/** Options of `blendWindows`: square windows of `size` (7) px every `stride` (3) px, a window fitted only when `fill` (0.8) of it is usable. */
export type WindowOptions = { size?: number; stride?: number; fill?: number }
/** One window of `blendWindows`: its grid place (column `i`, row `j`), its centre and its fit. */
export type Window = { i: number; j: number; x: number; y: number; fit: BlendFit }

/**
 * Blend fits over a grid of windows: window (i, j) covers `size` px from (i * stride, j * stride), and is fitted over the
 * pixels `use` marks (1: in the layer and over a backdrop the plate knows) when they fill enough of it. Returns the
 * fitted windows and the grid's columns and rows.
 */
export const blendWindows = (frame: Float32Array, behind: Float32Array, use: Uint8Array, width: number, height: number, options: WindowOptions = {}) => {
  const { size = 7, stride = 3, fill = .8 } = options, columns = Math.floor((width - size) / stride) + 1, rows = Math.floor((height - size) / stride) + 1
  const windows: Window[] = [], pixels = new Int32Array(size * size), least = Math.ceil(fill * size * size)
  for (let j = 0; j < rows; j++) for (let i = 0; i < columns; i++) {
    const x0 = i * stride, y0 = j * stride
    let n = 0
    for (let y = y0; y < y0 + size; y++) for (let x = x0; x < x0 + size; x++) if (use[y * width + x]) pixels[n++] = y * width + x
    if (n < least) continue
    windows.push({ i, j, x: x0 + (size - 1) / 2, y: y0 + (size - 1) / 2, fit: fitBlend(frame, behind, pixels.subarray(0, n)) })
  }
  return { windows, columns, rows }
}

/** Options of `glowWindows`. */
export type GlowOptions = {
  /** Least backdrop texture (codes squared, 36) for a window to say anything. */
  texture?: number
  /** Least backdrop texture that shows through (codes, 3): (1 - alpha) times the backdrop's spread. A flat opaque drawing
   * over textured backdrop fits alpha near 1 within its grain, and grain alone moves that alpha off 1. */
  shown?: number
  /** Most rms of the best fitting blend (codes, 4): the frame must follow the backdrop's texture under the effect. */
  rms?: number
  /** Least mean luma the effect adds (codes, 6): light, not a shadow. */
  brighter?: number
  /** Least windows in an 8-connected group on the grid (12): a glow covers many windows, a coincidence few. */
  group?: number
}

const luma = (c: ArrayLike<number>) => .0722 * c[0] + .7152 * c[1] + .2126 * c[2]

/**
 * Which windows show a light effect over the backdrop: textured enough, the frame following the backdrop's texture
 * under some blend (the best of alpha over, additive and screen within `rms`) with at least `shown` codes of that
 * texture showing through, brightened by at least `brighter` in luma, and in a group of at least `group` such windows
 * (8-connected on the grid). Returns one flag per window.
 */
export const glowWindows = (windows: Window[], columns: number, rows: number, options: GlowOptions = {}) => {
  const { texture = 36, shown = 3, rms = 4, brighter = 6, group = 12 } = options
  const flags = new Uint8Array(windows.length), at = new Int32Array(columns * rows).fill(-1)
  windows.forEach((w, k) => {
    const f = w.fit
    if (f.texture < texture || (1 - f.over.alpha) * Math.sqrt(f.texture) < shown || Math.min(f.over.rms, f.add.rms, f.screen.rms) > rms || luma(f.add.light) < brighter) return
    flags[k] = 1; at[w.j * columns + w.i] = k
  })
  const seen = new Uint8Array(windows.length)
  for (let k = 0; k < windows.length; k++) {
    if (!flags[k] || seen[k]) continue
    const members = [k]
    seen[k] = 1
    for (let m = 0; m < members.length; m++) {
      const { i, j } = windows[members[m]]
      for (let dj = -1; dj <= 1; dj++) for (let di = -1; di <= 1; di++) {
        const ii = i + di, jj = j + dj
        if (ii < 0 || jj < 0 || ii >= columns || jj >= rows) continue
        const q = at[jj * columns + ii]
        if (q >= 0 && !seen[q]) { seen[q] = 1; members.push(q) }
      }
    }
    if (members.length < group) for (const q of members) flags[q] = 0
  }
  return flags
}

/**
 * Which blend the windows flagged by `keep` agree with: each votes for the blend that fits it with the lowest rms, alpha
 * over's rms raised by `penalty` (10%) first, since it has one more parameter and holds additive light as its case
 * alpha = 0, and a tie when the best two are within `tie` (3%) of each other. Also the median per channel slopes (alpha
 * over gives three equal slopes, additive light slopes of 1, screen slopes that differ by channel as 1 - light / 255).
 */
export const blendVotes = (windows: Window[], keep: Uint8Array, penalty = .1, tie = .03) => {
  const votes = { over: 0, add: 0, screen: 0, tie: 0 }, slopes: number[][] = [[], [], []]
  windows.forEach((w, k) => {
    if (!keep[k]) return
    const f = w.fit, ranked = ([['over', f.over.rms * (1 + penalty)], ['add', f.add.rms], ['screen', f.screen.rms]] as const).slice().sort((a, b) => a[1] - b[1])
    if (ranked[1][1] - ranked[0][1] <= tie * ranked[1][1]) votes.tie++
    else votes[ranked[0][0]]++
    for (let c = 0; c < 3; c++) slopes[c].push(f.slopes[c])
  })
  const median = (v: number[]) => { if (!v.length) return NaN; const s = v.slice().sort((a, b) => a - b); return s[s.length >> 1] }
  return { ...votes, slopes: slopes.map(median) }
}

/**
 * The effect held smooth across it: each kept window's alpha over alpha and colour spread with a Gaussian of `sigma` px
 * on the window grid and read back bilinearly at every pixel. The colour is weighted by the window's alpha (a faint
 * window pins its colour poorly) and may exceed the code range (a light brighter than alpha over with a colour in range
 * can give); `weight` is the spread count of kept windows, so a pixel far from every kept window has weight near 0 and
 * no field.
 */
export const effectFields = (windows: Window[], keep: Uint8Array, columns: number, rows: number, width: number, height: number, stride: number, size: number, sigma = 12) => {
  const g = columns * rows, num = new Float32Array(g * 3), byAlpha = new Float32Array(g), strength = new Float32Array(g), count = new Float32Array(g)
  windows.forEach((w, k) => {
    if (!keep[k]) return
    const q = w.j * columns + w.i, a = Math.max(0, Math.min(1, w.fit.over.alpha))
    for (let c = 0; c < 3; c++) num[q * 3 + c] += a * Math.max(0, w.fit.over.colour[c])
    byAlpha[q] += a; strength[q] += a; count[q] += 1
  })
  const s = sigma / stride, reach = Math.ceil(3 * s), kernel = Array.from({ length: 2 * reach + 1 }, (_, d) => Math.exp(-((d - reach) ** 2) / (2 * s * s)))
  const blur = (data: Float32Array, channels: number) => {
    const tmp = new Float32Array(data.length), out = new Float32Array(data.length)
    for (let j = 0; j < rows; j++) for (let i = 0; i < columns; i++) for (let c = 0; c < channels; c++) {
      let v = 0
      for (let d = -reach; d <= reach; d++) { const ii = i + d; if (ii >= 0 && ii < columns) v += kernel[d + reach] * data[(j * columns + ii) * channels + c] }
      tmp[(j * columns + i) * channels + c] = v
    }
    for (let j = 0; j < rows; j++) for (let i = 0; i < columns; i++) for (let c = 0; c < channels; c++) {
      let v = 0
      for (let d = -reach; d <= reach; d++) { const jj = j + d; if (jj >= 0 && jj < rows) v += kernel[d + reach] * tmp[(jj * columns + i) * channels + c] }
      out[(j * columns + i) * channels + c] = v
    }
    return out
  }
  const bn = blur(num, 3), ba = blur(byAlpha, 1), bs = blur(strength, 1), bc = blur(count, 1), half = (size - 1) / 2
  const colour = new Float32Array(width * height * 3), alpha = new Float32Array(width * height), weight = new Float32Array(width * height)
  for (let y = 0; y < height; y++) {
    const gy = Math.max(0, Math.min(rows - 1.001, (y - half) / stride)), j = Math.floor(gy), fy = gy - j
    for (let x = 0; x < width; x++) {
      const gx = Math.max(0, Math.min(columns - 1.001, (x - half) / stride)), i = Math.floor(gx), fx = gx - i, p = y * width + x
      const q = [j * columns + i, j * columns + i + 1, (j + 1) * columns + i, (j + 1) * columns + i + 1], f = [(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy]
      let n = 0, da = 0, sa = 0
      for (let k = 0; k < 4; k++) { n += f[k] * bc[q[k]]; da += f[k] * ba[q[k]]; sa += f[k] * bs[q[k]] }
      weight[p] = n
      if (n <= 1e-6 || da <= 1e-9) continue
      alpha[p] = sa / n
      for (let c = 0; c < 3; c++) { let v = 0; for (let k = 0; k < 4; k++) v += f[k] * bn[q[k] * 3 + c]; colour[p * 3 + c] = v / da }
    }
  }
  return { colour, alpha, weight }
}

/** Options of `solveGlow`. */
export type SolveOptions = {
  /** Where each pixel's alpha comes from: 'colour' projects the frame on the colour field, 'strength' reads the alpha field. */
  from?: 'colour' | 'strength'
  /** Least field weight (0.05) for a pixel to be near enough to the effect's evidence. */
  weight?: number
  /** Most residual (largest channel, codes, 6) of the frame against the colour field's projection: the pixel must change toward the effect's colour. */
  residual?: number
  /** Alpha range decided (0.02 to 0.98): fainter is not the effect, stronger is opaque and left as it is. */
  faint?: number; opaque?: number
  /** The show-through rule (`showThrough` over the usable pixels within `radius`, 2 px): where the backdrop's texture would
   * show by at least `visible` (4 codes, 1 - alpha times its local spread), the frame's texture must follow it with a slope
   * of at least `follow` (0.5) times 1 - alpha, else the pixel is a flat drawing and stays opaque. */
  radius?: number; visible?: number; follow?: number
  /** The backdrop's step per frame (px). Where the backdrop round a pixel is too flat for the rule, the pixel still shows
   * the texture one step away while the backdrop slides under its layer, so the rule is read again over the window swept
   * one step either way. None by default. */
  slide?: { x: number; y: number }
  /** Where the plate knows the backdrop (1), with `slide`: a pixel whose backdrop within one step either way is a point
   * no frame showed stays opaque, since nothing is known of what would slide in under it (a renderer can only fill it
   * from the frame, which there shows the drawing that always covered it). */
  known?: Uint8Array
}

/**
 * The least alpha a straight colour in the code range can have at a pixel whose frame is `f` over backdrop `b` (one
 * channel each): a channel brightened by the effect needs alpha >= (f - b) / (255 - b), one darkened alpha >= (b - f) / b.
 */
export const leastAlpha = (f: number, b: number) => f > b ? (f - b) / Math.max(1e-6, 255 - b) : f < b ? (b - f) / Math.max(1e-6, b) : 0

/**
 * How the frame's texture round pixel `p` follows the backdrop's: over the pixels `use` marks within `radius` px (and
 * `reach` px further along each axis, for a window swept along a slide), the slope of the frame's deviations from their
 * mean on the backdrop's (the three channels pooled), and the backdrop's spread (rms per channel sample, codes). Under
 * alpha over with an effect smooth at that scale the slope is 1 - alpha, since the effect lets that share of the
 * backdrop's texture through; an opaque flat drawing gives 0 whatever its colour, while one pixel alone can match a
 * blend by coincidence (a flat grey on the line between the backdrop and the effect's colour). A slope of 0 is returned
 * where the backdrop has no texture.
 */
export const showThrough = (frame: Float32Array, behind: Float32Array, use: Uint8Array, width: number, p: number, radius = 2, reach = { x: 0, y: 0 }) => {
  const height = use.length / width, px = p % width, py = (p - px) / width, sf = [0, 0, 0], sb = [0, 0, 0], sfb = [0, 0, 0], sbb = [0, 0, 0]
  const rx = radius + Math.ceil(Math.abs(reach.x)), ry = radius + Math.ceil(Math.abs(reach.y))
  let n = 0
  for (let y = Math.max(0, py - ry); y <= Math.min(height - 1, py + ry); y++) for (let x = Math.max(0, px - rx); x <= Math.min(width - 1, px + rx); x++) {
    const q = y * width + x
    if (!use[q]) continue
    n++
    for (let c = 0; c < 3; c++) { const f = frame[q * 3 + c], b = behind[q * 3 + c]; sf[c] += f; sb[c] += b; sfb[c] += f * b; sbb[c] += b * b }
  }
  if (!n) return { slope: 0, spread: 0 }
  let cov = 0, variance = 0
  for (let c = 0; c < 3; c++) { cov += sfb[c] - sf[c] * sb[c] / n; variance += sbb[c] - sb[c] * sb[c] / n }
  return { slope: variance > 1e-6 ? cov / variance : 0, spread: Math.sqrt(Math.max(0, variance) / (3 * n)) }
}

/**
 * Per pixel strength of a light effect over the backdrop, as straight colour plus alpha. Where `use` is 1 and the fields
 * are near (weight), the frame is projected on the colour field, alpha_c = (frame - behind).(colour - behind) /
 * |colour - behind|^2, and the pixel is the effect only when that projection explains it within `residual` (a drawing
 * next to a glow changes toward another colour). Its alpha is alpha_c or the alpha field's (`from`), raised to the least
 * alpha a colour in range can give (`leastAlpha`, per channel), since the layer's colour cannot exceed 255 while the
 * effect's light can. Decided where that alpha lies in faint..opaque; the straight colour is the one that gives the
 * frame exactly over this backdrop, (frame - (1 - alpha) * behind) / alpha, clipped to 0..255. A pixel is left opaque
 * when the backdrop's texture it would show is absent from the frame round it (`showThrough`, the options' show-through
 * rule): the per pixel projection alone decides the thin lines where a flat drawing's colour happens to lie between the
 * backdrop's edges and the effect's colour. Where the backdrop round the pixel is flat, the rule is read over the window
 * the backdrop's `slide` sweeps in one step, when given, and a pixel stays opaque where a backdrop point the plate does
 * not know (`known`) lies within that step. `width` is the image's, the arrays' row length. Returns alpha, colour and the
 * decided flags.
 */
export const solveGlow = (frame: Float32Array, behind: Float32Array, field: { colour: Float32Array; alpha: Float32Array; weight: Float32Array }, use: Uint8Array, width: number, options: SolveOptions = {}) => {
  const { from = 'colour', weight = .05, residual = 6, faint = .02, opaque = .98, radius = 2, visible = 4, follow = .5, slide, known } = options, n = use.length
  const height = n / width, rx = slide ? Math.ceil(Math.abs(slide.x)) : 0, ry = slide ? Math.ceil(Math.abs(slide.y)) : 0
  /** Whether a point the plate does not know lies within one step of p. */
  const unknownNear = (p: number) => {
    if (!slide || !known) return false
    const px = p % width, py = (p - px) / width
    for (let y = Math.max(0, py - ry); y <= Math.min(height - 1, py + ry); y++) for (let x = Math.max(0, px - rx); x <= Math.min(width - 1, px + rx); x++) if (!known[y * width + x]) return true
    return false
  }
  const alpha = new Float32Array(n), colour = new Float32Array(n * 3), decided = new Uint8Array(n)
  for (let p = 0; p < n; p++) {
    if (!use[p] || field.weight[p] < weight) continue
    let dot = 0, norm = 0
    for (let c = 0; c < 3; c++) { const g = field.colour[p * 3 + c] - behind[p * 3 + c]; dot += (frame[p * 3 + c] - behind[p * 3 + c]) * g; norm += g * g }
    if (norm < 64) continue
    const projected = Math.max(0, Math.min(1, dot / norm))
    let e = 0
    for (let c = 0; c < 3; c++) e = Math.max(e, Math.abs(frame[p * 3 + c] - (projected * field.colour[p * 3 + c] + (1 - projected) * behind[p * 3 + c])))
    if (e > residual) continue
    let a = from === 'colour' ? projected : Math.max(0, Math.min(1, field.alpha[p]))
    for (let c = 0; c < 3; c++) a = Math.max(a, leastAlpha(frame[p * 3 + c], behind[p * 3 + c]))
    if (a < faint || a > opaque || unknownNear(p)) continue
    let shown = showThrough(frame, behind, use, width, p, radius)
    if (slide && (1 - a) * shown.spread < visible) shown = showThrough(frame, behind, use, width, p, radius, slide)
    if ((1 - a) * shown.spread >= visible && shown.slope < follow * (1 - a)) continue
    decided[p] = 1; alpha[p] = a
    for (let c = 0; c < 3; c++) colour[p * 3 + c] = Math.max(0, Math.min(255, (frame[p * 3 + c] - (1 - a) * behind[p * 3 + c]) / a))
  }
  return { alpha, colour, decided }
}
