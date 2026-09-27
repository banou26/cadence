import { CC_STAT_AREA, CC_STAT_HEIGHT, CC_STAT_LEFT, CC_STAT_TOP, CC_STAT_WIDTH, CV_8UC1, MORPH_CLOSE, MORPH_ELLIPSE, Mat, connectedComponentsWithStats, getStructuringElement, matFromArray, morphologyEx } from '@banou/opencv-wasm'

// Animated masks from a pretrained character segmenter's votes and a shot's change map, decided per world point
// (tests/reference/novel-seg.ts drives it on market-pan). A world point that changes has its timeline cut where it
// changes; the pieces are grouped by colour and the colour the segmenter votes least for is the plate, every other
// colour a drawing over it, so a moving edge is exact to the pixel whatever the network's own edge. The network only
// has to say which colour is the plate, and a never changing point, which shows one thing all shot, is decided by its
// vote over the whole shot.

/** A stretch of one world point's frames between two of its changes: its first and last frame, frame count, vote (0 to 1) and mean colour. */
export type Piece = { from: number; to: number; frames: number; vote: number; color: [number, number, number] }

/** One colour a world point shows over the shot: the first piece's colour, the frames and frame weighted vote of every piece within tolerance of it, and those pieces' indices. */
export type ColourClass = { color: [number, number, number]; frames: number; vote: number; members: number[] }

/** The `q` quantile of `values` (0 the least, 1 the greatest), by rank; sorts `values` in place. */
export const quantile = (values: number[], q: number): number => {
  values.sort((x, y) => x - y)
  return values[Math.min(values.length - 1, Math.floor(q * values.length))]
}

/**
 * One world point's timeline cut into pieces over `frames` frames: a piece ends where the point is not seen and a new
 * one starts at every frame t whose `split[t]` is set (the pair (t - 1, t) changed it). `votes[t]` is the segmenter's
 * value at the point on frame t (0 to 255) and `colors[3t..3t+2]` its colour; a piece's vote is the mean of its frames'
 * values, or their `q` quantile when given, and its colour their mean.
 */
export const timelinePieces = (frames: number, seen: ArrayLike<number>, split: ArrayLike<number>, votes: ArrayLike<number>, colors: ArrayLike<number>, q?: number): Piece[] => {
  const pieces: Piece[] = []
  let open: Piece | undefined
  for (let t = 0; t < frames; t++) {
    if (!seen[t]) { open = undefined; continue }
    if (!open || split[t]) { open = { from: t, to: t, frames: 0, vote: 0, color: [0, 0, 0] }; pieces.push(open) }
    open.to = t; open.frames++; open.vote += votes[t] / 255
    for (let c = 0; c < 3; c++) open.color[c] += colors[t * 3 + c]
  }
  for (const piece of pieces) {
    piece.vote = q === undefined ? piece.vote / piece.frames : quantile(Array.from({ length: piece.frames }, (_, i) => votes[piece.from + i] / 255), q)
    piece.color = piece.color.map(v => v / piece.frames) as [number, number, number]
  }
  return pieces
}

/** A point's pieces grouped by colour, greedily: a piece joins the first class whose colour is within `tolerance` (greatest channel difference), else starts one. */
export const colourClasses = (pieces: Piece[], tolerance: number): ColourClass[] => {
  const classes: ColourClass[] = []
  pieces.forEach((piece, i) => {
    const match = classes.find(c => Math.max(...c.color.map((v, k) => Math.abs(v - piece.color[k]))) <= tolerance)
    if (match) { match.vote = (match.vote * match.frames + piece.vote * piece.frames) / (match.frames + piece.frames); match.frames += piece.frames; match.members.push(i) }
    else classes.push({ color: piece.color, frames: piece.frames, vote: piece.vote, members: [i] })
  })
  return classes
}

/**
 * Which colour class of one world point is the plate, -1 for none (every piece is a drawing): the class voted least,
 * when its vote is under `vote`. A colour that is not the plate's can only be something drawn over it, so a point
 * with one class under `vote` is plate all shot, and one whose every class the network calls drawing has no plate.
 */
export const plateByVote = (classes: ColourClass[], vote: number): number => {
  if (!classes.length) return -1
  let plate = 0
  classes.forEach((c, i) => { if (c.vote < classes[plate].vote) plate = i })
  return classes[plate].vote < vote ? plate : -1
}

/**
 * One world point's label and vote on every one of `frames` frames: label 1 where the frame's piece is not in the
 * `plate` class (a drawing shows), and the vote of the class the piece belongs to (0 to 254). Frames in no piece (the
 * point unseen) stay 0 in both.
 */
export const pointFrames = (frames: number, pieces: Piece[], classes: ColourClass[], plate: number): { label: Uint8Array; vote: Uint8Array } => {
  const label = new Uint8Array(frames), vote = new Uint8Array(frames)
  classes.forEach((c, i) => {
    for (const m of c.members) {
      const piece = pieces[m]
      vote.fill(Math.round(c.vote * 254), piece.from, piece.to + 1)
      if (i !== plate) label.fill(1, piece.from, piece.to + 1)
    }
  })
  return { label, vote }
}

/**
 * Knobs of `resolvePlates`: certain scenery is voted under `seed`, a decided class must be within `tolerance` codes of
 * a known plate neighbour and voted under `vote`; with `anyClass` every class under `vote` may be the plate, the one
 * closest in colour to a known neighbour, not only the least voted.
 */
export type ResolveOptions = { seed: number; tolerance: number; vote: number; anyClass?: boolean }

/**
 * Plates for the changing points the vote left without one (the network bridges a gap between two figures and votes
 * every colour there drawing), grown from what is certain, best colour matches first. On a `width` by `height` grid,
 * `index` gives each grid point's changing point (-1 for none) and `points` each changing point's grid index;
 * `classes` and `plates` are the changing points' colour classes and plate classes. `known` marks grid points whose
 * plate colour (`knownColor`, 3 a point) is certain, the never changing scenery; every changing point whose plate class
 * is voted under `seed` joins it. A point with two or more classes and no plate takes its least voted class (under
 * `vote`) as the plate when that colour lies within `tolerance` of a known 8 neighbour, and then is known itself. A
 * point with one class is never decided here. Fills `plates`, `known` and `knownColor` in place and returns how many
 * points it decided. A textured plate (a wagon's planks seen between two figures) breaks the colour chain, and a
 * plate colour that is not the least voted (the network bridges it harder than a figure's passing colour) is only
 * reached with `anyClass`.
 */
export const resolvePlates = (width: number, height: number, index: Int32Array, points: ArrayLike<number>, classes: ColourClass[][], plates: Int16Array, known: Uint8Array, knownColor: Float32Array, options: ResolveOptions): number => {
  const size = width * height, Z = points.length, done = new Uint8Array(Z), { seed, tolerance, vote } = options
  for (let k = 0; k < Z; k++) {
    const plate = plates[k]
    if (plate < 0) continue
    done[k] = 1
    if (classes[k][plate].vote < seed) { const a = points[k]; known[a] = 1; for (let c = 0; c < 3; c++) knownColor[a * 3 + c] = classes[k][plate].color[c] }
  }
  const least = (k: number) => { let m = 0; classes[k].forEach((c, i) => { if (c.vote < classes[k][m].vote) m = i }); return m }
  const buckets: number[][] = Array.from({ length: tolerance + 1 }, () => [])
  const best = (k: number) => {
    const a = points[k], u = a % width
    let found = -1, distance = Infinity
    if (classes[k].length < 2) return { found, distance }
    const only = least(k)
    classes[k].forEach((cl, n) => {
      if ((!options.anyClass && n !== only) || cl.vote >= vote) return
      for (let j = -1; j <= 1; j++) for (let i = -1; i <= 1; i++) {
        const b = a + j * width + i
        if ((i || j) && b >= 0 && b < size && u + i >= 0 && u + i < width && known[b]) {
          let d = 0
          for (let c = 0; c < 3; c++) d = Math.max(d, Math.abs(cl.color[c] - knownColor[b * 3 + c]))
          if (d < distance) { distance = d; found = n }
        }
      }
    })
    return { found, distance }
  }
  const offer = (a: number) => {
    const u = a % width
    for (let j = -1; j <= 1; j++) for (let i = -1; i <= 1; i++) {
      const b = a + j * width + i
      if ((!i && !j) || b < 0 || b >= size || u + i < 0 || u + i >= width) continue
      const k = index[b]
      if (k < 0 || done[k]) continue
      const { found, distance } = best(k)
      if (found >= 0 && distance <= tolerance) buckets[Math.floor(distance)].push(k)
    }
  }
  for (let a = 0; a < size; a++) if (known[a]) {
    const u = a % width
    if ((u > 0 && index[a - 1] >= 0) || (u < width - 1 && index[a + 1] >= 0) || (a >= width && index[a - width] >= 0) || (a + width < size && index[a + width] >= 0)) offer(a)
  }
  let assigned = 0
  for (let level = 0; level <= tolerance; level++) {
    while (buckets[level].length) {
      const k = buckets[level].pop()!
      if (done[k]) continue
      const { found, distance } = best(k)
      if (found < 0 || distance > tolerance) continue
      if (Math.floor(distance) > level) { buckets[Math.floor(distance)].push(k); continue }
      done[k] = 1; assigned++
      plates[k] = found
      const a = points[k]; known[a] = 1
      for (let c = 0; c < 3; c++) knownColor[a * 3 + c] = classes[k][found].color[c]
      offer(a)
      level = 0
    }
  }
  return assigned
}

/** The 8-connected components of a `width` by `height` mask: a label a pixel (0 off the mask) and each label's area and box. */
export const components = (mask: Uint8Array, width: number, height: number) => {
  using source = matFromArray(height, width, CV_8UC1, mask.map(v => v ? 255 : 0)), labels = new Mat(), stats = new Mat(), centroids = new Mat()
  const count = connectedComponentsWithStats(source, labels, stats, centroids, 8), s = stats.data32S, c = stats.cols
  const boxes = Array.from({ length: count }, (_, k) => ({ area: s[k * c + CC_STAT_AREA], x: s[k * c + CC_STAT_LEFT], y: s[k * c + CC_STAT_TOP], width: s[k * c + CC_STAT_WIDTH], height: s[k * c + CC_STAT_HEIGHT] }))
  return { count, labels: labels.data32S.slice(), boxes }
}

/**
 * `mask`'s holes filled where `fillable` allows: a hole is an 8-connected component of the pixels off the mask no
 * larger than `maxArea` px (so the background round a figure, a large component, is never one), and only its pixels
 * with `fillable` set join the mask; without `fillable` the whole hole does. A gap a figure frames (between a leg and a
 * sword) is a hole too, so the blind fill drags it into the figure's layer: `fillable` is where the network votes the
 * pixel drawing and the change map does not show it as the plate.
 */
export const fillHoles = (mask: Uint8Array, width: number, height: number, maxArea: number, fillable?: Uint8Array): Uint8Array => {
  const out = mask.slice(), gaps = components(mask.map(v => Number(!v)), width, height)
  for (let p = 0; p < out.length; p++) if (!mask[p] && gaps.labels[p] > 0 && gaps.boxes[gaps.labels[p]].area <= maxArea && (!fillable || fillable[p])) out[p] = 1
  return out
}

/** `mask` closed by a disc of `radius` px (grown, then shrunk), which fills cracks and pinholes narrower than about twice that; with `fillable`, only the pixels it sets may join. */
export const closeMask = (mask: Uint8Array, width: number, height: number, radius: number, fillable?: Uint8Array): Uint8Array => {
  if (radius <= 0) return mask.slice()
  using source = matFromArray(height, width, CV_8UC1, mask.map(v => v ? 255 : 0)), closed = new Mat(), kernel = getStructuringElement(MORPH_ELLIPSE, { width: 2 * radius + 1, height: 2 * radius + 1 })
  morphologyEx(source, closed, MORPH_CLOSE, kernel)
  const data = closed.data
  return Uint8Array.from(mask, (v, p) => Number(v !== 0 || (data[p] !== 0 && (!fillable || fillable[p] !== 0))))
}

/** `mask` without its 8-connected components of `maxArea` px or less: the specks a pixel's sub-pixel phase or a stray vote leaves on scenery, which a layer would carry as background. */
export const dropSpecks = (mask: Uint8Array, width: number, height: number, maxArea: number): Uint8Array => {
  if (maxArea <= 0) return mask.slice()
  const parts = components(mask, width, height)
  return Uint8Array.from(mask, (v, p) => Number(v !== 0 && parts.boxes[parts.labels[p]].area > maxArea))
}
