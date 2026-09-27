// Layer rules for a follow shot (street-busy): one backdrop painting slides behind drawings that hold still on screen
// between redraws. Everything here works on plain arrays: BGR floats in 8-bit code units, three channels a pixel.

/** The median of the first `n` values of `values`, by selection; reorders them. NaN when `n` is 0. */
export const selectMedian = (values: Float32Array, n: number): number => {
  if (n <= 0) return NaN
  const select = (k: number) => {
    let lo = 0, hi = n - 1
    while (lo < hi) {
      const pivot = values[(lo + hi) >> 1]
      let i = lo, j = hi
      while (i <= j) {
        while (values[i] < pivot) i++
        while (values[j] > pivot) j--
        if (i <= j) { const x = values[i]; values[i] = values[j]; values[j] = x; i++; j-- }
      }
      if (k <= j) hi = j
      else if (k >= i) lo = i
      else return values[k]
    }
    return values[k]
  }
  return n % 2 ? select(n >> 1) : (select(n / 2 - 1) + select(n / 2)) / 2
}

/** Largest channel difference between two BGR images at every pixel. */
export const channelDifference = (a: Float32Array, b: Float32Array): Float32Array => {
  const out = new Float32Array(a.length / 3)
  for (let p = 0; p < out.length; p++) out[p] = Math.max(Math.abs(a[p * 3] - b[p * 3]), Math.abs(a[p * 3 + 1] - b[p * 3 + 1]), Math.abs(a[p * 3 + 2] - b[p * 3 + 2]))
  return out
}

/**
 * Pixels a redraw changed between two neighbouring frames of a shot whose drawings hold still on screen: the pixel
 * changed on screen by over `tolerance` codes AND frame `next` does not show the background there either (`behind` is
 * the background rendered at `next`), kept only where the whole 3x3 agrees, so a rim the sliding background changes
 * does not count. A pair with (almost) none is a hold of every drawing. Returns the mask and its count.
 */
export const redrawnPixels = (previous: Float32Array, next: Float32Array, behind: Float32Array, width: number, height: number, tolerance = 8) => {
  const screen = channelDifference(previous, next), background = channelDifference(next, behind), raw = new Uint8Array(width * height)
  for (let p = 0; p < raw.length; p++) raw[p] = Number(screen[p] > tolerance && background[p] > tolerance)
  const mask = new Uint8Array(width * height)
  let count = 0
  for (let y = 1; y < height - 1; y++) for (let x = 1; x < width - 1; x++) {
    const p = y * width + x
    let all = 1
    for (let dy = -1; dy <= 1 && all; dy++) for (let dx = -1; dx <= 1; dx++) if (!raw[p + dy * width + dx]) { all = 0; break }
    if (all) { mask[p] = 1; count++ }
  }
  return { mask, count }
}

/** Options of `residualMask`. */
export type ResidualMaskOptions = { high?: number; low?: number; minArea?: number }

/**
 * The animated mask of one frame from its residual against the background (largest channel difference, codes):
 * seeds over `high` (10), grown through 4-connected pixels over `low` (4), so an anti-aliased rim joins its drawing
 * while grain alone never starts a piece; pieces under `minArea` (24) px are dropped. Where the background is not
 * known (`known` 0) the pixel follows `prior` (1 animated) and seeds growth like a high residual.
 */
export const residualMask = (residual: Float32Array, known: Uint8Array, prior: Uint8Array, width: number, height: number, options: ResidualMaskOptions = {}) => {
  const { high = 10, low = 4, minArea = 24 } = options, n = width * height, mask = new Uint8Array(n), stack: number[] = []
  for (let p = 0; p < n; p++) if (known[p] ? residual[p] > high : prior[p]) { mask[p] = 1; stack.push(p) }
  const neighbours = (p: number, visit: (q: number) => void) => {
    const x = p % width
    if (x > 0) visit(p - 1)
    if (x < width - 1) visit(p + 1)
    if (p >= width) visit(p - width)
    if (p < n - width) visit(p + width)
  }
  while (stack.length) neighbours(stack.pop()!, q => { if (!mask[q] && known[q] && residual[q] > low) { mask[q] = 1; stack.push(q) } })
  const seen = new Uint8Array(n)
  let dropped = 0
  for (let s = 0; s < n; s++) {
    if (!mask[s] || seen[s]) continue
    const piece = [s]
    seen[s] = 1
    for (let i = 0; i < piece.length; i++) neighbours(piece[i], q => { if (mask[q] && !seen[q]) { seen[q] = 1; piece.push(q) } })
    if (piece.length < minArea) { for (const p of piece) mask[p] = 0; dropped += piece.length }
  }
  return { mask, dropped }
}

/**
 * Straight color and alpha of a drawing over a known background. `inside` is each masked pixel's distance to the mask's
 * edge (0 outside). Pixels 2 px or more inside are opaque with the frame's color; a rim pixel takes the color of the
 * nearest pixel 2 px or more inside (within `rim` px) and alpha = (frame - behind).(color - behind) / |color - behind|^2,
 * clipped to 0..1; where the two colors are under 8 codes apart the rim cannot be unmixed and stays opaque.
 */
export const rimMatte = (frame: Float32Array, behind: Float32Array, inside: Float32Array, width: number, height: number, rim = 3) => {
  const n = width * height, color = new Float32Array(n * 3), alpha = new Float32Array(n)
  for (let p = 0; p < n; p++) {
    if (inside[p] <= 0) continue
    let from = p, a = 1
    if (inside[p] < 2) {
      const x0 = p % width, y0 = (p / width) | 0
      let best = Infinity
      from = -1
      for (let dy = -rim; dy <= rim; dy++) for (let dx = -rim; dx <= rim; dx++) {
        const x = x0 + dx, y = y0 + dy, d = dx * dx + dy * dy
        if (x < 0 || y < 0 || x >= width || y >= height || d >= best) continue
        if (inside[y * width + x] >= 2) { best = d; from = y * width + x }
      }
      if (from < 0) from = p
      else {
        let dot = 0, norm = 0
        for (let c = 0; c < 3; c++) { const g = frame[from * 3 + c] - behind[p * 3 + c]; dot += (frame[p * 3 + c] - behind[p * 3 + c]) * g; norm += g * g }
        a = norm < 64 ? 1 : Math.max(0, Math.min(1, dot / norm))
        if (a >= .999) from = p
      }
    }
    alpha[p] = a
    for (let c = 0; c < 3; c++) color[p * 3 + c] = frame[from * 3 + c]
  }
  return { color, alpha }
}
