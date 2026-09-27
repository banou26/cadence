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

/** Options of `keptObjects`: `held` and `backdrop`, when given, are per frame maps of certain evidence (1 where a textured
 * pixel holds still on screen while the backdrop's step does not explain it, and the reverse). */
export type KeptObjectOptions = { support?: number; causal?: boolean; erosion?: number; minimum?: number; held?: Uint8Array[]; backdrop?: Uint8Array[] }

/**
 * Which frames of one tracked object count as a drawing. A drawing is redrawn, scenery a tracker spilled onto is not:
 * at each frame the object's share is the part of its mask, eroded by `erosion` (3) px so scenery framed by a figure
 * does not borrow the figure's edge, that the frame's prompt evidence (`prompts`, 1 where a drawing was redrawn) marks;
 * frames where the eroded mask has under `minimum` (200) px have no share. With `held` and `backdrop` the object must
 * also hold still on screen as a drawing does: its eroded masks must carry more held points than points that slide with
 * the backdrop (a tracker that spreads over the sky follows the backdrop, and one with no evidence either way is not a
 * held drawing). Offline the object is kept on every
 * frame when its best share reaches `support` (0.15) and it holds; `causal` decides at frame t from frames up to t only
 * (best share and counts so far), so the decision at t reads nothing after t. Returns the per frame flags, the best
 * share and the held and sliding counts.
 */
export const keptObjects = (masks: Uint8Array[], prompts: Uint8Array[], width: number, height: number, options: KeptObjectOptions = {}) => {
  const { support = .15, causal = false, erosion = 3, minimum = 200, held, backdrop } = options, keep = new Uint8Array(masks.length)
  let share = 0, still = 0, sliding = 0
  for (let t = 0; t < masks.length; t++) {
    const inner = erodeSquare(masks[t], width, height, erosion), evidence = prompts[t]
    let n = 0, hit = 0
    for (let p = 0; p < inner.length; p++) {
      if (!inner[p]) continue
      n++
      if (evidence[p]) hit++
      if (held?.[t][p]) still++
      if (backdrop?.[t][p]) sliding++
    }
    if (n >= minimum) share = Math.max(share, hit / n)
    if (causal) keep[t] = Number(share >= support && (!held || still > sliding))
  }
  if (!causal && share >= support && (!held || still > sliding)) keep.fill(1)
  return { keep, share, held: still, sliding }
}

/** A binary mask eroded by a square of half side `radius` (pixels past the image edge count as set). */
export const erodeSquare = (mask: Uint8Array, width: number, height: number, radius: number) => {
  if (radius <= 0) return mask.slice()
  const rows = new Uint8Array(mask.length), out = new Uint8Array(mask.length)
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    let all = 1
    for (let d = -radius; d <= radius && all; d++) { const xx = x + d; if (xx >= 0 && xx < width && !mask[y * width + xx]) all = 0 }
    rows[y * width + x] = all
  }
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    let all = 1
    for (let d = -radius; d <= radius && all; d++) { const yy = y + d; if (yy >= 0 && yy < height && !rows[yy * width + x]) all = 0 }
    out[y * width + x] = all
  }
  return out
}

/** Options of `trustedPoint`. */
export type TrustOptions = { reliable?: number; share?: number; spread?: number }

/**
 * Whether a backdrop plate point can be trusted. Its value is a median over the frames that showed it clear, so it is
 * trusted when enough of them did: at least `reliable` (6), or at least `share` (0.5) of the frames that show it at all,
 * which is what the ends of a sliding backdrop's atlas get (a few frames see them, often all clear). The clear frames
 * must also agree: `spread` (codes) is their median largest channel distance to the plate, trusted up to `most` (2.5).
 * A point no frame showed clear is never trusted.
 */
export const trustedPoint = (clean: number, seen: number, spread: number, options: TrustOptions = {}) => {
  const { reliable = 6, share = .5, spread: most = 2.5 } = options
  return clean > 0 && clean >= Math.min(reliable, Math.ceil(seen * share)) && spread <= most
}

/**
 * Inserts `value` into the ascending first `n` entries of `sorted` (room for one more is needed); returns n + 1.
 * With `sortedMedian` it keeps a running median over samples arriving in time order (a causal plate).
 */
export const insertSorted = (sorted: Float32Array, n: number, value: number) => {
  let lo = 0, hi = n
  while (lo < hi) { const mid = (lo + hi) >> 1; if (sorted[mid] <= value) lo = mid + 1; else hi = mid }
  sorted.copyWithin(lo + 1, lo, n)
  sorted[lo] = value
  return n + 1
}

/** The median of the ascending first `n` entries of `sorted` (the mean of the middle two when `n` is even); NaN at 0. */
export const sortedMedian = (sorted: Float32Array, n: number) => n <= 0 ? NaN : n % 2 ? sorted[n >> 1] : (sorted[n / 2 - 1] + sorted[n / 2]) / 2

/** One neighbouring frame for `unreliableEvidence`: its luma, and where frame t's pixel (x, y) was on it for the backdrop. */
export type Neighbour = { luma: Float32Array; dx: number; dy: number }

/**
 * Evidence where the backdrop plate cannot be trusted (`candidates` 1), from neighbouring frames alone: a pixel the
 * backdrop's own step explains (within `along` (6) codes of the neighbour read at (x + dx, y + dy), bilinear) while the
 * screen changed there (over `changed` (12) codes) is backdrop, a wall (1); a pixel that holds still on screen (within
 * `held` (4)) while the backdrop's step does not explain it (over `changed`) is a drawing held in front, a seed (2). A
 * wall from any neighbour wins over a seed. The outer 2 px are left undecided (0).
 */
export const unreliableEvidence = (here: Float32Array, neighbours: Neighbour[], candidates: Uint8Array, width: number, height: number, along = 6, held = 4, changed = 12) => {
  const state = new Uint8Array(width * height)
  for (const { luma: other, dx, dy } of neighbours) {
    for (let y = 2; y < height - 2; y++) for (let x = 2; x < width - 2; x++) {
      const p = y * width + x
      if (!candidates[p]) continue
      const sx = x + dx, sy = y + dy, ix = Math.floor(sx), iy = Math.floor(sy), fx = sx - ix, fy = sy - iy
      if (ix < 0 || iy < 0 || ix + 1 >= width || iy + 1 >= height) continue
      const q = iy * width + ix, moved = (1 - fy) * ((1 - fx) * other[q] + fx * other[q + 1]) + fy * ((1 - fx) * other[q + width] + fx * other[q + width + 1])
      const screen = Math.abs(here[p] - other[p]), step = Math.abs(here[p] - moved)
      if (step <= along && screen > changed) state[p] = 1
      else if (screen <= held && step > changed && state[p] !== 1) state[p] = 2
    }
  }
  return state
}

/**
 * Grows a frame's animated mask where the plate cannot be trusted (`unreliable` 1): seeds (`state` 2) join the mask,
 * then the mask floods 4-connected unreliable pixels that are not walls (`state` 1) and, when `allowed` is given, lie
 * inside it (an object prior, so flat backdrop the plate knows too little about, such as sky at the atlas ends, is never
 * flooded). Changes `mask` in place; returns how many pixels it added.
 */
export const growUnreliable = (mask: Uint8Array, state: Uint8Array, unreliable: Uint8Array, width: number, height: number, allowed?: Uint8Array) => {
  const n = width * height, stack: number[] = []
  let added = 0
  for (let p = 0; p < n; p++) if (mask[p] || state[p] === 2) { if (!mask[p]) { mask[p] = 1; added++ } stack.push(p) }
  while (stack.length) {
    const p = stack.pop()!, x = p % width
    for (const q of [x > 0 ? p - 1 : -1, x < width - 1 ? p + 1 : -1, p - width, p + width]) {
      if (q < 0 || q >= n || mask[q] || state[q] === 1 || !unreliable[q] || (allowed && !allowed[q])) continue
      mask[q] = 1; added++; stack.push(q)
    }
  }
  return added
}

/**
 * An object prior with the pixels that slide with the backdrop taken out (`state` 1, a wall of `unreliableEvidence`):
 * where the plate cannot decide, a tracker or segmenter that spilled onto backdrop the neighbouring frames show sliding
 * does not put it in the layer. Returns a new mask.
 */
export const priorWithoutWalls = (prior: Uint8Array, state: Uint8Array) => prior.map((v, p) => v & Number(state[p] !== 1))

/**
 * Pixels that show a drawing held on screen in front of a textured backdrop, even where the drawing is flat and the same
 * colour as the backdrop there (dark cloth over dark forest, which a residual against the plate cannot see): the frame
 * holds still against a neighbouring frame (every channel within `held` (4) codes) while the backdrop the plate renders
 * at the two frames would have changed there (over `changed` (12) codes on some channel), so the pixel cannot be showing
 * the backdrop. `frame` and `other` are the two frames (BGR), `behind` and `behindOther` the backdrop rendered at each,
 * `eligible` 1 where both renders can be trusted. Returns 1 at such pixels.
 */
export const heldOverBackdrop = (frame: Float32Array, other: Float32Array, behind: Float32Array, behindOther: Float32Array, eligible: Uint8Array, held = 4, changed = 12) => {
  const out = new Uint8Array(eligible.length)
  for (let p = 0; p < out.length; p++) {
    if (!eligible[p]) continue
    let screen = 0, slid = 0
    for (let c = 0; c < 3; c++) { screen = Math.max(screen, Math.abs(frame[p * 3 + c] - other[p * 3 + c])); slid = Math.max(slid, Math.abs(behind[p * 3 + c] - behindOther[p * 3 + c])) }
    if (screen <= held && slid > changed) out[p] = 1
  }
  return out
}
