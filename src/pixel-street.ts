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

/** One other frame for `worldAgreement`: its pixels (BGR, 8-bit codes, lighting drift taken out) and where frame t's
 * pixel (x, y) shows the same backdrop point on it, (x + dx, y + dy). */
export type WorldFrame = { image: Uint8Array; dx: number; dy: number }

/** Options of `worldAgreement`. */
export type WorldOptions = { tolerance?: number; distinct?: number; radius?: number; share?: number; apart?: number; texture?: number }

/**
 * How frame t's pixels agree with the backdrop's world point on other frames, patch by patch. The backdrop slides while a
 * drawing holds still on screen, so a patch showing the backdrop is seen again where its world point went, and one showing
 * a held drawing is seen again at the same screen place. A single pixel proves nothing: the shot's drawings share a few
 * flat colours, so a flat pixel of fur finds the same fur at its world point on dozens of frames. So the unit is the
 * patch of half side `radius` (2) around each pixel with `select` set, and only a `textured` patch is judged: at least
 * `texture` (0.25) of it lies over `tolerance` from the patch's mean colour, more than a match may miss (1 - `share`), so
 * a flat stand-in of the patch's main colour cannot match it. For every other frame showing the whole patch at its world
 * point (bilinear, 2 px inside the frame), a pixel matches a reading when it is within `tolerance` (8) codes on every
 * channel; the frame is informative when at least `apart` (0.3) of the patch reads differently at the two places (over
 * `distinct` (12) codes), and of those `world` counts the frames where at least `share` (0.9) of the patch matches at
 * the world point, `held` those where it does at the same screen place; `visible` counts every frame showing the whole
 * patch at its world point. `here` is frame t (BGR floats, drift taken out); counts are capped at 255.
 */
export const worldAgreement = (here: Float32Array, others: WorldFrame[], select: Uint8Array, width: number, height: number, options: WorldOptions = {}) => {
  const { tolerance = 8, distinct = 12, radius = 2, share = .9, apart = .3, texture = .25 } = options
  const n = width * height, informative = new Uint8Array(n), world = new Uint8Array(n), held = new Uint8Array(n), textured = new Uint8Array(n), visible = new Uint8Array(n)
  const side = 2 * radius + 1, area = side * side
  // Rows and columns a patch around a selected pixel can reach.
  let y0 = height, y1 = -1, x0 = width, x1 = -1
  for (let p = 0; p < n; p++) if (select[p]) { const x = p % width, y = (p / width) | 0; y0 = Math.min(y0, y); y1 = Math.max(y1, y); x0 = Math.min(x0, x); x1 = Math.max(x1, x) }
  if (y1 < 0) return { informative, world, held, textured, visible }
  /** Sums of `map` over every patch, by an integral image (0 where the patch leaves the image). */
  const boxSum = (map: Uint8Array) => {
    const iw = width + 1, integral = new Int32Array(iw * (height + 1)), out = new Int32Array(n)
    for (let y = 0; y < height; y++) { let row = 0; for (let x = 0; x < width; x++) { row += map[y * width + x]; integral[(y + 1) * iw + x + 1] = integral[y * iw + x + 1] + row } }
    for (let y = radius; y < height - radius; y++) for (let x = radius; x < width - radius; x++) {
      const a = (y - radius) * iw + x - radius, b = (y + radius + 1) * iw + x + radius + 1
      out[y * width + x] = integral[b] - integral[(y + radius + 1) * iw + x - radius] - integral[(y - radius) * iw + x + radius + 1] + integral[a]
    }
    return out
  }
  for (let p = 0; p < n; p++) {
    if (!select[p]) continue
    const x = p % width, y = (p / width) | 0
    if (x < radius || y < radius || x >= width - radius || y >= height - radius) continue
    const mean = [0, 0, 0]
    for (let j = -radius; j <= radius; j++) for (let i = -radius; i <= radius; i++) for (let c = 0; c < 3; c++) mean[c] += here[((y + j) * width + x + i) * 3 + c] / area
    let away = 0
    for (let j = -radius; j <= radius; j++) for (let i = -radius; i <= radius; i++) {
      const q = ((y + j) * width + x + i) * 3
      if (Math.max(Math.abs(here[q] - mean[0]), Math.abs(here[q + 1] - mean[1]), Math.abs(here[q + 2] - mean[2])) > tolerance) away++
    }
    textured[p] = Number(away >= texture * area)
  }
  const valid = new Uint8Array(n), differ = new Uint8Array(n), slid = new Uint8Array(n), still = new Uint8Array(n)
  const ya = Math.max(0, y0 - radius), yb = Math.min(height - 1, y1 + radius), xa = Math.max(0, x0 - radius), xb = Math.min(width - 1, x1 + radius)
  for (const { image, dx, dy } of others) {
    valid.fill(0); differ.fill(0); slid.fill(0); still.fill(0)
    for (let y = ya; y <= yb; y++) {
      const sy = y + dy, iy = Math.floor(sy), fy = sy - iy
      if (iy < 2 || iy + 1 > height - 3) continue
      for (let x = xa; x <= xb; x++) {
        const sx = x + dx, ix = Math.floor(sx), fx = sx - ix
        if (ix < 2 || ix + 1 > width - 3) continue
        const p = y * width + x, q = iy * width + ix, w00 = (1 - fx) * (1 - fy), w10 = fx * (1 - fy), w01 = (1 - fx) * fy, w11 = fx * fy
        let far = 0, a = 0, b = 0
        for (let c = 0; c < 3; c++) {
          const moved = w00 * image[q * 3 + c] + w10 * image[(q + 1) * 3 + c] + w01 * image[(q + width) * 3 + c] + w11 * image[(q + width + 1) * 3 + c]
          const same = image[p * 3 + c], v = here[p * 3 + c]
          far = Math.max(far, Math.abs(moved - same)); a = Math.max(a, Math.abs(v - moved)); b = Math.max(b, Math.abs(v - same))
        }
        valid[p] = 1; differ[p] = Number(far > distinct); slid[p] = Number(a <= tolerance); still[p] = Number(b <= tolerance)
      }
    }
    const V = boxSum(valid), D = boxSum(differ), S = boxSum(slid), T = boxSum(still)
    for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
      const p = y * width + x
      if (!select[p] || !textured[p] || V[p] < area || visible[p] === 255) continue
      visible[p]++
      if (D[p] < apart * area) continue
      informative[p]++
      if (S[p] >= share * area) world[p]++
      if (T[p] >= share * area) held[p]++
    }
  }
  return { informative, world, held, textured, visible }
}

/** Why `freeFramed` freed a pixel, as its `freed` map stores it (0 kept). */
export const SEED = 1, GROWN = 2, ENCLOSED = 3, SPECK = 4

/**
 * Options of `freeFramed`. `residual` and `trusted`, when given, are the frame's largest channel distance to the whole
 * shot's backdrop plate and where that plate can be trusted; `keep` marks pixels never freed.
 */
export type FreeOptions = { votes?: number; ratio?: number; cluster?: number; strong?: number; strongShare?: number; step?: number; reach?: number; plate?: number; enclosed?: number; inked?: number; largest?: number; minArea?: number; residual?: Float32Array; trusted?: Uint8Array; keep?: Uint8Array }

/**
 * The pixels of a frame's animated mask that show the backdrop, from `worldAgreement`'s counts, and the mask without
 * them. A masked pixel is backdrop when its textured patch was seen at its world point on at least `votes` (2)
 * informative frames and more than `ratio` (2) times as often as at its screen place, and it lies in an 8-connected
 * group of at least `cluster` (8) such pixels one of which was seen at its world point on at least `strong` (5) frames,
 * or on `strongShare` (0.5) of the frames that show its patch at all when that is fewer (the atlas ends, which a few
 * frames see): a flat drawing colour finds itself by coincidence on two or three of the ninety frames that show its world
 * point and lights a pixel and its overlapping patches, framed backdrop is seen again on every frame its world point is
 * open and lights a region; it is drawing when it was seen at its world point on none of 2 or more informative frames
 * (an ink line, a textured fill, a rim mixed with what lies behind). Backdrop then spreads to undecided masked pixels
 * (flat, or never informative) 4-connected to it whose colour in `here` is within `step` (6) codes on every channel of
 * the pixel it spreads from, at most `reach` (24) px, and, where the plate is trusted, whose `residual` is within `plate`
 * (16) codes: the flat part of framed forest goes with its textured part, while an ink outline, a colour edge or a flat
 * fill the plate does not show stops it. A flat region the growth could not enter across a soft edge (dark needles whose
 * only textured pixels are their rims) goes when it is enclosed by backdrop: a 4-connected region of undecided masked
 * pixels, neighbours within `step` of each other, under `largest` (20000) px, whose outer border is at least `enclosed`
 * (0.6) freed or unmasked pixels, touches a freed one, and is at most `inked` (0.15) drawing pixels (a fill inside its ink
 * outline never is). A drawing pixel is never freed. Last, a mask piece under `minArea` (64) px left with no drawing pixel
 * and touching freed pixels goes too. Returns the new mask, the freed map (SEED, GROWN, ENCLOSED or SPECK, 0 where kept)
 * and the counts.
 */
export const freeFramed = (mask: Uint8Array, agreement: ReturnType<typeof worldAgreement>, here: Float32Array, width: number, height: number, options: FreeOptions = {}) => {
  const { votes = 2, ratio = 2, cluster = 8, strong = 5, strongShare = .5, step = 6, reach = 24, plate = 16, enclosed = .6, inked = .15, largest = 20000, minArea = 64, residual, trusted, keep } = options, { informative, world, held, textured, visible } = agreement
  const n = width * height, freed = new Uint8Array(n), drawing = new Uint8Array(n), candidate = new Uint8Array(n)
  for (let p = 0; p < n; p++) {
    if (!mask[p] || keep?.[p]) continue
    if (world[p] >= votes && world[p] > ratio * held[p]) candidate[p] = 1
    else if (textured[p] && informative[p] >= 2 && world[p] === 0) drawing[p] = 1
  }
  const neighbours8 = (p: number) => {
    const x = p % width, out: number[] = []
    for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
      const q = p + dy * width + dx
      if ((dx || dy) && x + dx >= 0 && x + dx < width && q >= 0 && q < n) out.push(q)
    }
    return out
  }
  let queue: number[] = []
  const grouped = new Uint8Array(n)
  for (let s = 0; s < n; s++) {
    if (!candidate[s] || grouped[s]) continue
    const group = [s]
    let best = 0
    grouped[s] = 1
    for (let i = 0; i < group.length; i++) { const p = group[i]; best = Math.max(best, world[p] / Math.min(strong, Math.max(votes, Math.ceil(strongShare * visible[p])))); for (const q of neighbours8(group[i])) if (candidate[q] && !grouped[q]) { grouped[q] = 1; group.push(q) } }
    if (group.length >= cluster && best >= 1) for (const p of group) { freed[p] = SEED; queue.push(p) }
  }
  const seeds = queue.length
  for (let d = 1; d <= reach && queue.length; d++) {
    const next: number[] = []
    for (const p of queue) {
      const x = p % width
      for (const q of [x > 0 ? p - 1 : -1, x < width - 1 ? p + 1 : -1, p - width, p + width]) {
        // a drawing pixel is textured and informative, so this also keeps growth out of every drawing pixel
        if (q < 0 || q >= n || !mask[q] || freed[q] || candidate[q] || keep?.[q] || (textured[q] && informative[q] >= 2)) continue
        if (residual && trusted?.[q] && residual[q] > plate) continue
        let e = 0
        for (let c = 0; c < 3; c++) e = Math.max(e, Math.abs(here[q * 3 + c] - here[p * 3 + c]))
        if (e > step) continue
        freed[q] = GROWN; next.push(q)
      }
    }
    queue = next
  }
  // Flat regions enclosed by backdrop.
  const open = (q: number) => mask[q] && !freed[q] && !drawing[q] && !candidate[q] && !keep?.[q] && !(textured[q] && informative[q] >= 2) && !(residual && trusted?.[q] && residual[q] > plate)
  const region = new Uint8Array(n), mark = new Int32Array(n).fill(-1)
  let enclosedFreed = 0
  for (let s = 0; s < n; s++) {
    if (region[s] || !open(s)) continue
    const piece = [s]
    region[s] = 1
    let border = 0, backdrop = 0, ink = 0, attached = false
    for (let i = 0; i < piece.length; i++) {
      const p = piece[i], x = p % width
      for (const q of [x > 0 ? p - 1 : -1, x < width - 1 ? p + 1 : -1, p - width, p + width]) {
        if (q < 0 || q >= n || region[q] || mark[q] === s) continue
        let e = 0
        for (let c = 0; c < 3; c++) e = Math.max(e, Math.abs(here[q * 3 + c] - here[p * 3 + c]))
        if (open(q) && e <= step) { region[q] = 1; piece.push(q); continue }
        mark[q] = s; border++
        if (freed[q]) { backdrop++; attached = true } else if (!mask[q]) backdrop++
        else if (drawing[q]) ink++
      }
    }
    if (piece.length > largest || !attached || backdrop < enclosed * border || ink > inked * border) continue
    for (const p of piece) freed[p] = ENCLOSED
    enclosedFreed += piece.length
  }
  const out = mask.map((v, p) => v & Number(!freed[p]))
  // Pieces the freeing cut off: small, no drawing pixel, next to freed pixels.
  const seen = new Uint8Array(n)
  let specks = 0
  for (let s = 0; s < n; s++) {
    if (!out[s] || seen[s]) continue
    const piece = [s]
    let touches = false, ink = false
    seen[s] = 1
    for (let i = 0; i < piece.length; i++) {
      const p = piece[i], x = p % width
      if (drawing[p] || keep?.[p]) ink = true
      for (const q of [x > 0 ? p - 1 : -1, x < width - 1 ? p + 1 : -1, p - width, p + width]) {
        if (q < 0 || q >= n) continue
        if (freed[q]) touches = true
        if (out[q] && !seen[q]) { seen[q] = 1; piece.push(q) }
      }
    }
    if (piece.length < minArea && touches && !ink) { for (const p of piece) { out[p] = 0; freed[p] = SPECK } specks += piece.length }
  }
  let total = 0
  for (let p = 0; p < n; p++) total += Number(freed[p] > 0)
  return { mask: out, freed, seeds, enclosed: enclosedFreed, specks, total }
}

/** A binary mask dilated by a square of half side `radius` (a running maximum along rows, then columns). */
export const dilateSquare = (mask: Uint8Array, width: number, height: number, radius: number) => {
  if (radius <= 0) return mask.slice()
  const rows = new Uint8Array(mask.length), out = new Uint8Array(mask.length)
  for (let y = 0; y < height; y++) {
    let last = -Infinity
    for (let x = 0; x < width; x++) { if (mask[y * width + x]) last = x; if (x - last <= radius) rows[y * width + x] = 1 }
    let next = Infinity
    for (let x = width - 1; x >= 0; x--) { if (mask[y * width + x]) next = x; if (next - x <= radius) rows[y * width + x] = 1 }
  }
  for (let x = 0; x < width; x++) {
    let last = -Infinity
    for (let y = 0; y < height; y++) { if (rows[y * width + x]) last = y; if (y - last <= radius) out[y * width + x] = 1 }
    let next = Infinity
    for (let y = height - 1; y >= 0; y--) { if (rows[y * width + x]) next = y; if (next - y <= radius) out[y * width + x] = 1 }
  }
  return out
}

/**
 * Where an effect animated on ones may reach at frame t, so the framed step leaves it alone: pixels within `reach` (32)
 * px of pixels a redraw touched on both of the last two pairs (`recent` for t - 1 to t, `before` for t - 2 to t - 1, each
 * within `touch` (8) px of the other). A glow changes every frame and its faint halo changes too little to count as
 * redrawn, so the reach takes the halo in; a drawing redrawn on twos or threes changes on at most one pair of two.
 */
export const effectReach = (recent: Uint8Array, before: Uint8Array, width: number, height: number, touch = 8, reach = 32) => {
  const a = dilateSquare(recent, width, height, touch), b = dilateSquare(before, width, height, touch)
  return dilateSquare(a.map((v, p) => v & b[p] & (recent[p] | before[p])), width, height, reach)
}

/**
 * The masked pixels the framed step must never free because the frame shows them over `differs` (12, the residual
 * mask's high threshold) codes from a backdrop plate that knows the point (`known`), given the frame's largest channel
 * distance to that plate (`residual`). Such a pixel is not the backdrop on this frame: a drawing, its anti-aliased rim
 * or an effect laid over the backdrop. World agreement is judged on 5 x 5 patches, so a thin line or a rim inside a patch
 * of framed forest is carried by the forest's vote; this is the per pixel check that keeps it.
 */
export const unlikePlate = (residual: Float32Array, known: Uint8Array, differs = 12) => Uint8Array.from(residual, (e, p) => Number(known[p] === 1 && e > differs))

/**
 * A framed step's result with the freed pixels within `radius` (1) px (a square) of a pixel it kept put back, so the
 * anti-aliased rim of a drawing next to freed backdrop stays with the drawing and the rim matte can split it. Returns the
 * mask and the freed map (0 where put back) as new arrays, and how many pixels came back.
 */
export const rimBand = (mask: Uint8Array, freed: Uint8Array, width: number, height: number, radius = 1) => {
  const near = dilateSquare(mask, width, height, radius), out = mask.slice(), left = freed.slice()
  let back = 0
  for (let p = 0; p < mask.length; p++) if (freed[p] && near[p]) { out[p] = 1; left[p] = 0; back++ }
  return { mask: out, freed: left, back }
}
