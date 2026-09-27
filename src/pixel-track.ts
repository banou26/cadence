import { dilateMask, maskDistances } from './pixel-extract.ts'

/**
 * How much of a tracked object is ever redrawn: over the frames, the largest share of its mask, eroded by `erosion`
 * pixels, that is transient on that frame (changed at the pair into the frame and again a few frames later, which is
 * a drawing held on twos or threes). A drawing redraws, so some frame shows much of it transient; scenery a tracker
 * spilled onto only changes where something in front of it moves, which the erosion keeps off. `mask(q)` and
 * `transient(q)` give frame q's planes (`width` by `height`, nonzero where set), `mask` undefined for a frame the
 * object is not tracked on; frames whose eroded mask has under `minimum` pixels are not counted. Returns 0 when no
 * frame counts.
 */
export function redrawShare(frames: number, width: number, height: number, mask: (q: number) => Uint8Array | undefined, transient: (q: number) => Uint8Array, erosion = 3, minimum = 200): number {
  let best = 0
  for (let q = 0; q < frames; q++) {
    const m = mask(q)
    if (!m) continue
    let any = false
    for (let i = 0; i < m.length; i++) if (m[i]) { any = true; break }
    if (!any) continue
    const depth = maskDistances(m, width, height).inside, moving = transient(q)
    let n = 0, hit = 0
    for (let i = 0; i < m.length; i++) if (m[i] && depth[i] > erosion) { n++; if (moving[i]) hit++ }
    if (n >= minimum) best = Math.max(best, hit / n)
  }
  return best
}

/** The tunables of `carveBackground`, each at the value measured on market-pan when unset. */
export type CarveOptions = {
  /** Score above which a pixel starts in the figure (-2). */
  include?: number
  /** Pixels the start is grown by, so the figure's rim is inside it before the carve (2). */
  grow?: number
  /** Score below which a pixel inside the start may be framed background (-1). */
  seed?: number
  /** Score above which a pixel lends its colour to the figure's side of the test (2). */
  sure?: number
  /** Largest channel difference, in codes, at which two colours count as the same (12). */
  tolerance?: number
  /** Pixels within which a flooded pixel finds a colour to match, and the figure colours it must beat (4). */
  radius?: number
  /** Pixels round a hole within which the scenery outside the figure is sampled (40). */
  reach?: number
  /** Pixels round a hole pixel within which the figure's colours are sampled (12). */
  near?: number
  /** Pixels into the start, from its outside, the scenery may flood (3). */
  rim?: number
  /** Score below which a pixel outside the start is scenery the colours are matched against (-6): what the tracker
   * is unsure of just outside the figure may be another drawing it left out. */
  scenery?: number
  /** Share of a hole's pixels that must match the scenery for any of them to be taken (0.5). */
  share?: number
  /** Codes by which a hole pixel's colour must be closer to the scenery's than to the figure's (4). */
  margin?: number
  /** Pixels that stay in the figure whatever their colour (the drawing, by the change evidence). */
  keep?: Uint8Array
}

/**
 * One frame's figure mask, cut to the colour edge. `score` is a tracker's per pixel score (a logit: above 0 is the
 * figure, -Infinity where nothing was tracked), `pixels` the frame, `channels` values a pixel (3 or 4, the first
 * three compared). The tracker's edge is soft and a few pixels off, and it grows over the background a figure frames
 * (between an arm and the body, a leg and a sword), which would travel with the figure. So the figure starts as every
 * pixel scored above `include`, grown by `grow`, its holes filled; what lies outside it is background, and there pixels
 * scored below `scenery` are scenery the colours are matched against. Two cuts follow, each taking a pixel only when its colour is
 * found among the scenery's and is closer to them than to every figure colour (pixels scored above `sure`, 2 px
 * inside) near it; the figure's outline and anti-aliased ramp match neither side and stay, since they belong to the
 * drawing.
 * - The rim: the scenery floods in through 4-connected pixels, at most `rim` pixels deep, matching the scenery
 *   within `radius`. It stops at the outline, and the depth keeps it from running along a dark drawing into another
 *   dark drawing the tracker left out.
 * - Holes: a 4-connected piece of the start scored below `seed` that does not touch the exterior is background the
 *   figure frames where its colours are the scenery's, sampled within `reach` of the piece, closer by `margin` than
 *   the figure's own within `near`, and at least `share` of the piece matches. From those pixels the background floods
 *   on through pixels matching them within `radius`.
 * `keep` pixels always stay. Returns the mask, one byte a pixel, 1 where the figure is.
 */
export function carveBackground(pixels: ArrayLike<number>, channels: number, score: Float32Array, width: number, height: number, options: CarveOptions = {}): Uint8Array {
  const include = options.include ?? -2, grow = options.grow ?? 2, seedBelow = options.seed ?? -1, sure = options.sure ?? 2
  const tolerance = options.tolerance ?? 12, radius = options.radius ?? 4, reach = options.reach ?? 40, near = options.near ?? 12
  const rim = options.rim ?? 3, sceneryBelow = options.scenery ?? -6, share = options.share ?? 0.5, margin = options.margin ?? 4, keep = options.keep
  const size = width * height, core = new Uint8Array(size)
  for (let p = 0; p < size; p++) core[p] = Number(score[p] > include)
  const start = grow > 0 ? dilateMask(core, width, height, grow) : core.slice()
  if (keep) for (let p = 0; p < size; p++) if (keep[p]) start[p] = 1
  // Figure colours: scored above `sure` and 2 px inside the core, off its uncertain edge.
  const depth = maskDistances(core, width, height).inside, figure = new Uint8Array(size)
  for (let p = 0; p < size; p++) figure[p] = Number(score[p] > sure && depth[p] > 2)
  const distance = (p: number, q: number) => {
    const a = p * channels, b = q * channels
    return Math.max(Math.abs(pixels[a] - pixels[b]), Math.abs(pixels[a + 1] - pixels[b + 1]), Math.abs(pixels[a + 2] - pixels[b + 2]))
  }
  /** The closest colour to pixel p among the `set` pixels within r (Infinity when none). */
  const closest = (p: number, set: Uint8Array, r: number) => {
    const x = p % width, y = (p - x) / width
    let best = Infinity
    for (let j = Math.max(0, y - r); j <= Math.min(height - 1, y + r); j++) for (let i = Math.max(0, x - r); i <= Math.min(width - 1, x + r); i++) {
      const q = j * width + i
      if (set[q]) best = Math.min(best, distance(p, q))
    }
    return best
  }
  const neighbours = (p: number, visit: (q: number) => void) => {
    const x = p % width
    if (x > 0) visit(p - 1)
    if (x < width - 1) visit(p + 1)
    if (p >= width) visit(p - width)
    if (p < size - width) visit(p + width)
  }
  // The exterior: what lies outside the start and reaches the frame's border.
  const outside = new Uint8Array(size)
  const border: number[] = []
  for (let p = 0; p < size; p++) {
    const x = p % width
    if (!start[p] && (x === 0 || x === width - 1 || p < width || p >= size - width)) { outside[p] = 1; border.push(p) }
  }
  for (let k = 0; k < border.length; k++) neighbours(border[k], q => { if (!start[q] && !outside[q]) { outside[q] = 1; border.push(q) } })
  // The start's own holes join it: whether they are background is the colour test's to say, like any hole.
  const scenery = new Uint8Array(size)
  for (let p = 0; p < size; p++) { if (!outside[p]) start[p] = 1; scenery[p] = Number(outside[p] && score[p] < sceneryBelow) }
  const inside = maskDistances(start, width, height).inside
  const background = outside.slice(), tried = new Uint8Array(size)
  /** Floods `background` from the pixels queued, through pixels that match `reference` within `radius`. */
  const flood = (queue: number[], reference: Uint8Array, deepest: number) => {
    const push = (q: number) => { if (start[q] && !background[q] && !tried[q] && !keep?.[q] && inside[q] <= deepest) { tried[q] = 1; queue.push(q) } }
    for (const p of queue.splice(0)) neighbours(p, push)
    while (queue.length) {
      const p = queue.pop()!, back = closest(p, reference, radius)
      if (back > tolerance || back >= closest(p, figure, radius)) continue
      background[p] = 1
      neighbours(p, push)
    }
  }
  // The rim.
  const edge: number[] = []
  for (let p = 0; p < size; p++) if (outside[p]) edge.push(p)
  flood(edge, scenery, rim)
  // What the rim flood took joins the exterior, so a piece it reaches is open.
  for (let p = 0; p < size; p++) if (start[p] && background[p]) outside[p] = 1
  // Holes: pieces of the start scored below `seed`, not touching the outside.
  const piece = new Int32Array(size).fill(-1), holes: number[][] = []
  for (let p = 0; p < size; p++) {
    if (piece[p] >= 0 || !start[p] || background[p] || keep?.[p] || !(score[p] < seedBelow)) continue
    const list = [p], id = holes.length
    let open = false
    piece[p] = id
    for (let k = 0; k < list.length; k++) neighbours(list[k], q => {
      if (outside[q]) { open = true; return }
      if (piece[q] >= 0 || keep?.[q] || !(score[q] < seedBelow)) return
      piece[q] = id; list.push(q)
    })
    holes.push(open ? [] : list)
  }
  const reference = new Uint8Array(size), seeds: number[] = []
  for (const list of holes) {
    if (!list.length) continue
    let x0 = width, y0 = height, x1 = -1, y1 = -1
    for (const p of list) { const x = p % width, y = (p - x) / width; x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y) }
    // The scenery's colours round the piece, each once.
    const colours = new Set<number>()
    for (let y = Math.max(0, y0 - reach); y <= Math.min(height - 1, y1 + reach); y++) for (let x = Math.max(0, x0 - reach); x <= Math.min(width - 1, x1 + reach); x++) {
      const q = y * width + x
      if (scenery[q]) colours.add((pixels[q * channels] << 16) | (pixels[q * channels + 1] << 8) | pixels[q * channels + 2])
    }
    const palette = [...colours], found: number[] = []
    for (const p of list) {
      const r = pixels[p * channels], g = pixels[p * channels + 1], b = pixels[p * channels + 2]
      let back = Infinity
      for (const c of palette) { const d = Math.max(Math.abs((c >> 16) - r), Math.abs(((c >> 8) & 255) - g), Math.abs((c & 255) - b)); if (d < back) back = d }
      if (back <= tolerance && back + margin < closest(p, figure, near)) found.push(p)
    }
    if (found.length < share * list.length) continue
    for (const p of found) { reference[p] = 1; background[p] = 1; seeds.push(p) }
  }
  flood(seeds, reference, Infinity)
  const out = new Uint8Array(size)
  for (let p = 0; p < size; p++) out[p] = Number(start[p] && !background[p])
  return out
}
