// Animated masks from two object priors and the change evidence: a segmenter's soft mask and a video tracker's logits
// vote on each colour a world point shows between its changes, and an edge step grows the result into the drawing's
// anti-aliased ramp. The market-pan driver is tests/reference/ensemble-layer.ts.

/**
 * One stretch of a world point's timeline between two dense changes: its frames, each prior's vote (0..1) and its mean
 * colour. `strict` is the tracker's vote at a stricter logit threshold, for `agreement`'s hysteresis (defaults to `sam`).
 */
export type Piece = { from: number; to: number; frames: number; seg: number; sam: number; strict?: number; color: [number, number, number] }

/** The pieces of one point that show one colour: their frames, frame weighted votes and the members' indices. */
export type ColourClass = { color: [number, number, number]; frames: number; seg: number; sam: number; strict: number; members: number[] }

/**
 * A point's pieces grouped by colour, the longest piece first: each piece joins the first class whose colour (the
 * class's longest piece) lies within `tolerance` codes on every channel, else starts a class. Votes are weighted by
 * frames, so a class's vote is the share of its frames each prior calls drawing.
 */
export const colourClasses = (pieces: Piece[], tolerance: number): ColourClass[] => {
  const classes: ColourClass[] = []
  const order = pieces.map((_, i) => i).sort((a, b) => pieces[b].frames - pieces[a].frames || a - b)
  for (const i of order) {
    const piece = pieces[i], match = classes.find(c => Math.max(...c.color.map((v, k) => Math.abs(v - piece.color[k]))) <= tolerance)
    const strict = piece.strict ?? piece.sam
    if (!match) { classes.push({ color: [...piece.color], frames: piece.frames, seg: piece.seg, sam: piece.sam, strict, members: [i] }); continue }
    const n = match.frames + piece.frames
    match.seg = (match.seg * match.frames + piece.seg * piece.frames) / n
    match.sam = (match.sam * match.frames + piece.sam * piece.frames) / n
    match.strict = (match.strict * match.frames + strict * piece.frames) / n
    match.frames = n; match.members.push(i)
  }
  return classes
}

/**
 * How the two priors' votes combine into one: 'mean' (weighted by `weight` toward the segmenter), 'min' (both must say
 * drawing), 'max' (either may), or one prior alone ('seg', 'sam').
 */
export type VoteRule = 'mean' | 'min' | 'max' | 'seg' | 'sam'

/** The combined vote (0..1) of a segmenter vote and a tracker vote under `rule`. */
export const combineVotes = (seg: number, sam: number, rule: VoteRule, weight = 0.5): number =>
  rule === 'mean' ? weight * seg + (1 - weight) * sam : rule === 'min' ? Math.min(seg, sam) : rule === 'max' ? Math.max(seg, sam) : rule === 'seg' ? seg : sam

/**
 * Which colour class of one world point is the plate, or -1 when none is (every class a drawing). The plate is the
 * class with the least combined vote, when that vote is under `vote`: a colour that is not the plate's can only be
 * something drawn over it, so every other class is a drawing whatever its own vote. A point with one class shows one
 * thing over the shot and is the plate under the same test.
 */
export const plateClass = (classes: ColourClass[], rule: VoteRule, vote: number, weight = 0.5): number => {
  let plate = -1, least = Infinity
  classes.forEach((c, i) => { const v = combineVotes(c.seg, c.sam, rule, weight); if (v < least) { least = v; plate = i } })
  return least < vote ? plate : -1
}

/**
 * Which pieces of a point are drawings: its pieces grouped by colour (`colourClasses`), the plate class found by
 * `plateClass`, every piece outside the plate class a drawing.
 */
export const drawingPieces = (pieces: Piece[], tolerance: number, rule: VoteRule, vote: number, weight = 0.5): boolean[] => {
  const classes = colourClasses(pieces, tolerance), plate = plateClass(classes, rule, vote, weight), labels = pieces.map(() => true)
  if (plate >= 0) for (const i of classes[plate].members) labels[i] = false
  return labels
}

/** 8-connected component labels of a binary mask (0 off, 1..n) and each label's area (index 0 unused). */
export const componentLabels = (mask: Uint8Array, width: number, height: number): { labels: Int32Array; areas: number[] } => {
  const labels = new Int32Array(width * height), areas = [0], stack: number[] = []
  for (let start = 0; start < mask.length; start++) {
    if (!mask[start] || labels[start]) continue
    const id = areas.length
    let area = 0
    labels[start] = id; stack.push(start)
    while (stack.length) {
      const p = stack.pop()!, x = p % width, y = (p - x) / width
      area++
      for (let j = -1; j <= 1; j++) for (let i = -1; i <= 1; i++) {
        const xx = x + i, yy = y + j
        if (xx < 0 || yy < 0 || xx >= width || yy >= height) continue
        const q = yy * width + xx
        if (mask[q] && !labels[q]) { labels[q] = id; stack.push(q) }
      }
    }
    areas.push(area)
  }
  return { labels, areas }
}

/** `mask` without its 8-connected components under `area` pixels. */
export const dropSpecks = (mask: Uint8Array, width: number, height: number, area: number): Uint8Array => {
  if (area <= 1) return mask.slice()
  const { labels, areas } = componentLabels(mask, width, height)
  return Uint8Array.from(mask, (v, p) => Number(v !== 0 && areas[labels[p]] >= area))
}

/**
 * Chebyshev rings round a mask: 0 inside, k for a pixel k steps (8-connected) out, up to `reach`; 255 beyond.
 */
export const outsideRings = (mask: Uint8Array, width: number, height: number, reach: number): Uint8Array => {
  const ring = Uint8Array.from(mask, v => (v ? 0 : 255))
  let front: number[] = []
  for (let p = 0; p < mask.length; p++) if (mask[p]) front.push(p)
  for (let k = 1; k <= reach && front.length; k++) {
    const next: number[] = []
    for (const p of front) {
      const x = p % width, y = (p - x) / width
      for (let j = -1; j <= 1; j++) for (let i = -1; i <= 1; i++) {
        const xx = x + i, yy = y + j
        if (xx < 0 || yy < 0 || xx >= width || yy >= height) continue
        const q = yy * width + xx
        if (ring[q] === 255) { ring[q] = k; next.push(q) }
      }
    }
    front = next
  }
  return ring
}

/** The edge step's knobs: see `rampGrow`. */
export type RampOptions = { reach: number; window: number; minAlpha: number; residual: number; contrast: number }

/**
 * A frame mask grown into its anti-aliased ramp, up to `reach` px out. A pixel outside the mask joins it when its colour
 * is a blend of a drawing colour inside the mask and a scenery colour farther out, both within `window` px of it: some
 * such pair, at least `contrast` codes apart (greatest channel), puts it at `minAlpha` or more along the segment from
 * the scenery colour to the drawing colour, with its colour within `residual` codes (greatest channel) of that blend.
 * Farther out means outside the mask on a later ring (`outsideRings`), so a pixel showing the scenery's own colour
 * (alpha near 0) stays out, and the middle of a gap the mask frames on both sides, which has no farther ring to blend
 * with, stays out too. `rgba` is the frame, four bytes a pixel. `behind` (three floats a pixel, NaN where unknown) adds
 * the scenery estimated behind each pixel as one more scenery colour, which lets a gap too narrow to show its scenery
 * still be tested: its blends join, a pixel of the estimate's own colour does not. `only` limits the test to the
 * pixels it marks.
 */
export const rampGrow = (mask: Uint8Array, rgba: Uint8Array, width: number, height: number, options: RampOptions, behind?: Float32Array, only?: Uint8Array): Uint8Array => {
  const { reach, window, minAlpha, residual, contrast } = options, out = mask.slice()
  if (reach <= 0) return out
  const ring = outsideRings(mask, width, height, reach + window)
  const inside: number[] = [], beyond: number[] = []
  for (let p = 0; p < mask.length; p++) {
    const r = ring[p]
    if (r === 0 || r > reach || (only && !only[p])) continue
    const x = p % width, y = (p - x) / width
    inside.length = 0; beyond.length = 0
    for (let j = -window; j <= window; j++) for (let i = -window; i <= window; i++) {
      const xx = x + i, yy = y + j
      if (xx < 0 || yy < 0 || xx >= width || yy >= height) continue
      const q = yy * width + xx
      if (ring[q] === 0) inside.push(q)
      else if (ring[q] > r) beyond.push(q)
    }
    const estimate = behind !== undefined && !Number.isNaN(behind[p * 3])
    if (!inside.length || (!beyond.length && !estimate)) continue
    const c0 = rgba[p * 4], c1 = rgba[p * 4 + 1], c2 = rgba[p * 4 + 2]
    const scenery = beyond.map(b => [rgba[b * 4], rgba[b * 4 + 1], rgba[b * 4 + 2]])
    if (estimate) scenery.push([behind[p * 3], behind[p * 3 + 1], behind[p * 3 + 2]])
    let joined = false
    for (const [s0, s1, s2] of scenery) {
      for (const a of inside) {
        const d0 = rgba[a * 4] - s0, d1 = rgba[a * 4 + 1] - s1, d2 = rgba[a * 4 + 2] - s2
        if (Math.max(Math.abs(d0), Math.abs(d1), Math.abs(d2)) < contrast) continue
        const alpha = ((c0 - s0) * d0 + (c1 - s1) * d1 + (c2 - s2) * d2) / (d0 * d0 + d1 * d1 + d2 * d2)
        if (alpha < minAlpha || alpha > 1) continue
        const off = Math.max(Math.abs(s0 + alpha * d0 - c0), Math.abs(s1 + alpha * d1 - c1), Math.abs(s2 + alpha * d2 - c2))
        if (off <= residual) { joined = true; break }
      }
      if (joined) break
    }
    if (joined) out[p] = 1
  }
  return out
}

/**
 * A tracked object's redraw share: over the frames, the most of its mask (eroded by `erosion` px, a square, so an edge
 * the object shares with a redrawn figure does not count) that is transient at that frame (changed into it and again
 * within a few frames: a drawing held on twos or threes). A drawing redraws, scenery never does, so an object of
 * scenery a prompt spilled onto scores near 0. Frames whose eroded mask has under `minimum` pixels are skipped.
 */
export const redrawShare = (masks: Uint8Array[], transient: Uint8Array[], width: number, height: number, erosion: number, minimum = 200): number => {
  let best = 0
  masks.forEach((mask, t) => {
    const core = erode(mask, width, height, erosion)
    let n = 0, hit = 0
    for (let p = 0; p < core.length; p++) if (core[p]) { n++; if (transient[t][p]) hit++ }
    if (n >= minimum) best = Math.max(best, hit / n)
  })
  return best
}

/** `mask` eroded by a square of `radius` px (a pixel stays when every pixel within `radius` on both axes is set; outside the image counts as unset). */
export const erode = (mask: Uint8Array, width: number, height: number, radius: number): Uint8Array => {
  if (radius <= 0) return mask.slice()
  const rows = new Uint8Array(mask.length), out = new Uint8Array(mask.length)
  for (let y = 0; y < height; y++) {
    let run = 0
    for (let x = 0; x < width; x++) { run = mask[y * width + x] ? run + 1 : 0; if (run >= 2 * radius + 1) rows[y * width + x - radius] = 1 }
  }
  for (let x = 0; x < width; x++) {
    let run = 0
    for (let y = 0; y < height; y++) { run = rows[y * width + x] ? run + 1 : 0; if (run >= 2 * radius + 1) out[(y - radius) * width + x] = 1 }
  }
  return out
}

/** What the two priors say about one colour class: both drawing, both plate, or they disagree. */
export type Agreement = 'drawing' | 'plate' | 'split'

/**
 * A class's agreement: the segmenter's vote against `segVote`, the tracker's against `samVote`. With `strict` (the
 * tracker's vote at a stricter logit threshold) the tracker says plate by that vote instead: a hysteresis, where a loose
 * threshold keeps a drawing's faint parts from being called plate, and a strict one keeps the scenery a loose tracker
 * bridges (a gap a figure frames) from being called a drawing.
 */
export const agreement = (seg: number, sam: number, segVote: number, samVote: number, strict = sam): Agreement =>
  seg >= segVote && sam >= samVote ? 'drawing' : seg < segVote && strict < samVote ? 'plate' : 'split'

/**
 * The plate grown from where it is known into the points the priors disagree on, over a `width` by `height` grid.
 * `known` marks points whose plate colour is known (`color`, three floats a point); `candidates(a)` lists the colours a
 * pending point could have as its plate (its disputed colour classes, three numbers each), empty for every other point.
 * Best first: a pending point next to a known one (8-connected) takes the candidate closest in colour (greatest
 * channel) to that neighbour's plate when within `tolerance`, becomes known with that colour, and offers its own
 * neighbours, up to `reach` steps from the nearest point known at the start (a region the priors dispute far from any
 * known plate is more likely a drawing coloured like the scenery than scenery a prior bridged). A pending point no
 * known plate reaches within `tolerance` keeps -1: its disputed colours are drawings. Returns the chosen candidate per
 * point (-1 none).
 */
export const propagatePlate = (width: number, height: number, known: Uint8Array, color: Float32Array, candidates: (a: number) => number[][], tolerance: number, reach = Infinity): Int16Array => {
  const size = width * height, chosen = new Int16Array(size).fill(-1), done = known.slice(), plate = color.slice(), steps = new Float64Array(size).fill(Infinity)
  for (let a = 0; a < size; a++) if (known[a]) steps[a] = 0
  const buckets: number[][] = Array.from({ length: Math.floor(tolerance) + 1 }, () => [])
  const best = (a: number) => {
    const x = a % width, y = (a - x) / width, list = candidates(a)
    let found = -1, distance = Infinity
    for (let j = -1; j <= 1; j++) for (let i = -1; i <= 1; i++) {
      const xx = x + i, yy = y + j
      if ((!i && !j) || xx < 0 || yy < 0 || xx >= width || yy >= height) continue
      const b = yy * width + xx
      if (!done[b] || steps[b] + 1 > reach) continue
      list.forEach((c, k) => {
        const d = Math.max(Math.abs(c[0] - plate[b * 3]), Math.abs(c[1] - plate[b * 3 + 1]), Math.abs(c[2] - plate[b * 3 + 2]))
        if (d < distance) { distance = d; found = k }
      })
    }
    return { found, distance }
  }
  const offer = (a: number) => {
    const x = a % width, y = (a - x) / width
    for (let j = -1; j <= 1; j++) for (let i = -1; i <= 1; i++) {
      const xx = x + i, yy = y + j
      if ((!i && !j) || xx < 0 || yy < 0 || xx >= width || yy >= height) continue
      const b = yy * width + xx
      if (done[b] || !candidates(b).length) continue
      const { found, distance } = best(b)
      if (found >= 0 && distance <= tolerance) buckets[Math.floor(distance)].push(b)
    }
  }
  for (let a = 0; a < size; a++) if (known[a]) offer(a)
  for (let level = 0; level < buckets.length; level++) {
    while (buckets[level].length) {
      const a = buckets[level].pop()!
      if (done[a]) continue
      const { found, distance } = best(a)
      if (found < 0 || distance > tolerance) continue
      if (Math.floor(distance) > level) { buckets[Math.floor(distance)].push(a); continue }
      done[a] = 1; chosen[a] = found
      const x = a % width, y = (a - x) / width
      for (let j = -1; j <= 1; j++) for (let i = -1; i <= 1; i++) {
        const xx = x + i, yy = y + j
        if (xx >= 0 && yy >= 0 && xx < width && yy < height && done[yy * width + xx]) steps[a] = Math.min(steps[a], steps[yy * width + xx] + 1)
      }
      const c = candidates(a)[found]
      plate[a * 3] = c[0]; plate[a * 3 + 1] = c[1]; plate[a * 3 + 2] = c[2]
      offer(a)
      level = -1
      break
    }
  }
  return chosen
}

/**
 * `mask` without the pixels that show the scenery estimated behind them: within `tolerance` codes (greatest channel) of
 * `behind` (three floats a pixel, NaN where unknown). A pixel of the plate's own colour cannot be a drawing over it,
 * which is what frees scenery a figure frames (snow between the legs) that both priors bridged.
 */
export const carvePlate = (mask: Uint8Array, rgba: Uint8Array, behind: Float32Array, tolerance: number): Uint8Array =>
  Uint8Array.from(mask, (v, p) => {
    if (!v || Number.isNaN(behind[p * 3])) return v
    const d = Math.max(Math.abs(rgba[p * 4] - behind[p * 3]), Math.abs(rgba[p * 4 + 1] - behind[p * 3 + 1]), Math.abs(rgba[p * 4 + 2] - behind[p * 3 + 2]))
    return d <= tolerance ? 0 : 1
  })

/** The scenery colour test's knobs: see `sceneryColoured`. */
export type PaletteOptions = { clear: number; radius: number; rank: number; tolerance: number }

/** The scenery colour test's defaults: the scenery 2 px clear of the mask, 30 px round, 20 pixels within 8 codes. */
export const paletteDefaults: PaletteOptions = { clear: 2, radius: 30, rank: 20, tolerance: 8 }

/**
 * Which pixels show a colour the frame shows as scenery nearby: at least `rank` scenery pixels within `radius` px (a
 * square round the pixel's 16 px tile, so up to 15 px more on some sides) lie within `tolerance` codes of the pixel's
 * colour (greatest channel). Scenery is what lies outside the mask
 * grown by `clear` px, so a drawing's anti-aliased rim never serves as scenery. `rank` over 1 keeps a few stray pixels
 * of a drawing's colour in the scenery (a speck the mask missed) from making the drawing's fill look like scenery. Only
 * the pixels `only` marks are tested (the mask's pixels when it is left out); every other pixel gets 0.
 */
export const sceneryColoured = (mask: Uint8Array, rgba: Uint8Array, width: number, height: number, options: PaletteOptions = paletteDefaults, only?: Uint8Array): Uint8Array => {
  const { clear, radius, rank, tolerance } = options, out = new Uint8Array(width * height), test = only ?? mask
  const near = outsideRings(mask, width, height, clear), tile = 16
  for (let ty = 0; ty < height; ty += tile) for (let tx = 0; tx < width; tx += tile) {
    const queries: number[] = []
    for (let y = ty; y < Math.min(height, ty + tile); y++) for (let x = tx; x < Math.min(width, tx + tile); x++) if (test[y * width + x]) queries.push(y * width + x)
    if (!queries.length) continue
    // The scenery colours round the tile, sorted by red, so a query scans only the entries within its red range.
    const palette: number[] = []
    for (let y = Math.max(0, ty - radius); y < Math.min(height, ty + tile + radius); y++) for (let x = Math.max(0, tx - radius); x < Math.min(width, tx + tile + radius); x++) {
      const q = y * width + x
      if (near[q] > clear) palette.push((rgba[q * 4] << 16) | (rgba[q * 4 + 1] << 8) | rgba[q * 4 + 2])
    }
    if (palette.length < rank) continue
    palette.sort((a, b) => a - b)
    for (const p of queries) {
      const r = rgba[p * 4], g = rgba[p * 4 + 1], b = rgba[p * 4 + 2]
      let lo = 0, hi = palette.length
      const floor = Math.max(0, r - tolerance) << 16
      while (lo < hi) { const mid = (lo + hi) >> 1; if (palette[mid] < floor) lo = mid + 1; else hi = mid }
      let count = 0
      for (let i = lo; i < palette.length && count < rank; i++) {
        const c = palette[i], cr = c >> 16
        if (cr > r + tolerance) break
        if (Math.abs(((c >> 8) & 255) - g) <= tolerance && Math.abs((c & 255) - b) <= tolerance) count++
      }
      if (count >= rank) out[p] = 1
    }
  }
  return out
}

/**
 * The blends inside a mask's small holes: the holes (8-connected components outside the mask, not touching the image
 * border, of at most `maxArea` pixels) are the gaps a figure frames, and a pixel there joins the mask when `rampGrow`
 * (up to `options.reach` px in, with `behind` as the scenery) finds it a blend of the figure's colour and the scenery's.
 * A gap pixel of the scenery's own colour stays out, so a framed gap keeps its middle and gives its anti-aliased rim to
 * the figure. The scenery's own colour is taken from what the frame shows as scenery round the gap (`sceneryColoured`
 * with `palette`), never from `behind` alone: `behind` is an estimate from the nearest plate known for certain, which for
 * a gap inside a figure lies across the figure and can be another colour than the scenery the gap shows.
 */
export const holeBlends = (mask: Uint8Array, rgba: Uint8Array, width: number, height: number, options: RampOptions, behind: Float32Array, maxArea: number, palette: PaletteOptions = paletteDefaults): Uint8Array => {
  const open = Uint8Array.from(mask, v => Number(!v)), { labels, areas } = componentLabels(open, width, height), border = new Set<number>()
  for (let x = 0; x < width; x++) { border.add(labels[x]); border.add(labels[(height - 1) * width + x]) }
  for (let y = 0; y < height; y++) { border.add(labels[y * width]); border.add(labels[y * width + width - 1]) }
  const inHole = Uint8Array.from(labels, l => Number(l > 0 && !border.has(l) && areas[l] <= maxArea))
  const plain = sceneryColoured(mask, rgba, width, height, palette, inHole)
  return rampGrow(mask, rgba, width, height, options, behind, Uint8Array.from(inHole, (v, p) => v & (1 - plain[p])))
}

/**
 * The share of a tracked object's mask pixels, over every frame, that a character segmenter calls a character (its soft
 * vote at least 0.5; `vote(t, i)` is the vote at pixel i of frame t's mask, NaN where the segmenter did not see it, which
 * does not count). The tracker is prompted on the redraws, and a prompt that spills onto scenery tracks an object the
 * segmenter calls background; one under half is not a drawing. 0 when no pixel was seen.
 */
export const characterShare = (masks: Uint8Array[], vote: (t: number, i: number) => number): number => {
  let seen = 0, character = 0
  masks.forEach((mask, t) => {
    for (let i = 0; i < mask.length; i++) {
      if (!mask[i]) continue
      const v = vote(t, i)
      if (Number.isNaN(v)) continue
      seen++
      if (v >= 0.5) character++
    }
  })
  return seen ? character / seen : 0
}
