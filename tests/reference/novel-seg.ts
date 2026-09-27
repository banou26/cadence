import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import {
  CC_STAT_AREA, CC_STAT_HEIGHT, CC_STAT_LEFT, CC_STAT_TOP, CC_STAT_WIDTH, CV_8UC1, MORPH_ELLIPSE, MORPH_RECT, Mat,
  MORPH_CLOSE, connectedComponentsWithStats, dilate, getStructuringElement, initOpenCV, matFromArray, morphologyEx,
} from '@banou/opencv-wasm'
import { frameOffset, type CameraPath, type WorldAtlas } from '../../src/pixel-drawings.ts'
import { denseChanges, maskDistances } from '../../src/pixel-extract.ts'

// Usage:
//   node --import tsx tests/reference/novel-seg.ts roi
//   node --import tsx tests/reference/novel-seg.ts masks <soft dir>[,<soft dir>...] <out dir> [first] [last]
// Animated masks on market-pan from a pretrained anime character segmenter and the shot's change map, in the world
// through the solved camera. work/reference/market-pan/novel/seg/tools/infer.mts writes the segmenter's soft masks,
// one byte a pixel in frame coordinates (f<t>.mean.bin, f<t>.max.bin, f<t>.seen.bin); several dirs are averaged.
// roi: the world boxes where anything is redrawn (the union of every pair's dense changes, grouped), which the
// segmenter is run on, to novel/seg/roi.json.
// masks: every world point that ever changes has its time series cut where it changes; the pieces are grouped by
// colour, the plate is the colour the segmenter votes least for (when under VOTE), and every other colour is the
// drawing. A point that never changes shows one thing all shot, so it is the drawing on every frame or on none: the
// segmenter's vote over every frame it shows in decides. Connected groups with no changing drawing in them (the
// townspeople) stay plate. Writes f<t>.mask.bin for tests/reference/score-animated.ts.
// Knobs (env):
//   SOFT (mean or max: which of the segmenter's tile merges), MERGE (mean, or min: how several soft dirs combine)
//   VOTE (0.5, the vote a drawing needs), VOTE_Q (unset: a vote is the mean of the frames' values; else that quantile)
//   TOLERANCE (12 codes, the greatest channel difference within one colour class)
//   PLATE_VOTE and GAP (the least voted colour is still the plate under PLATE_VOTE when GAP under the most voted one)
//   RECUR=1 (a colour that comes back after others covered it is the plate where the vote found none; RECUR_VOTE 0.9,
//     RECUR_FRAMES 12)
//   PROPAGATE=1 (the plate grown from certain scenery, SEED 0.25, into changing points by colour, PROPAGATE_TOLERANCE
//     12 codes, PROPAGATE_VOTE 0.9; PROPAGATE_MODE=resolve decides only the points the vote left without a plate)
//   STILL_PLATE (0 = off, else codes: a never changing point this close to the certain scenery round it is plate;
//     STILL_RADIUS 25 px, STILL_HIGH 0.95)
//   SPLIT (dense, or raw to also cut at single pixel changes), RING (1 px round the dense changes counts as changing)
//   MIN_CHANGING (200 changing drawing points a group needs), REACH (0 = off, else px a never changing drawing point
//     may lie from a changing one)
//   HOLES (0 px: enclosed holes up to this area filled), CLOSE (0 px: a closing), GROW (0 px), GROW_STILL=1 (grow onto
//     never changing points only), EDGE=blend (grow into the anti-aliased ramp, EDGE_REACH 2 px, EDGE_TOLERANCE 10)
//   DEBUG='<t>:<x>,<y>;...' prints the pieces of the world points under those frame pixels of frame t.
await initOpenCV()
const ref = 'work/reference/market-pan', seg = `${ref}/novel/seg`, W = 1920, H = 1080, FRAMES = 117
const saved = JSON.parse(readFileSync(`${ref}/camera/camera.json`, 'utf8')), atlas: WorldAtlas = JSON.parse(readFileSync(`${ref}/camera/atlas.json`, 'utf8'))
const camera: CameraPath = { width: W, height: H, positions: saved.positions }
const AW = atlas.width, AH = atlas.height, size = AW * AH, packed = Math.ceil(size / 8)
const env = (key: string, fallback: number) => Number(process.env[key] ?? fallback)

/** The binary components of a `width` by `height` mask with 8 connectivity: a label a pixel (0 off) and each label's area and box. */
export const components = (mask: Uint8Array, width: number, height: number) => {
  using source = matFromArray(height, width, CV_8UC1, mask.map(v => v ? 255 : 0)), labels = new Mat(), stats = new Mat(), centroids = new Mat()
  const count = connectedComponentsWithStats(source, labels, stats, centroids, 8), s = stats.data32S, c = stats.cols
  const boxes = Array.from({ length: count }, (_, k) => ({ area: s[k * c + CC_STAT_AREA], x: s[k * c + CC_STAT_LEFT], y: s[k * c + CC_STAT_TOP], width: s[k * c + CC_STAT_WIDTH], height: s[k * c + CC_STAT_HEIGHT] }))
  return { count, labels: labels.data32S.slice(), boxes }
}
/** `mask` dilated by a disc (or a square) of `radius` px. */
export const grown = (mask: Uint8Array, width: number, height: number, radius: number, square = false) => {
  if (radius <= 0) return mask.slice()
  using source = matFromArray(height, width, CV_8UC1, mask.map(v => v ? 255 : 0)), out = new Mat(), kernel = getStructuringElement(square ? MORPH_RECT : MORPH_ELLIPSE, { width: 2 * radius + 1, height: 2 * radius + 1 })
  dilate(source, out, kernel)
  return out.data.map(v => Number(v !== 0))
}
const changes = () => readFileSync(`${ref}/motion/changes.bin`)
/** Pair (t - 1, t)'s raw change bits unpacked, one byte a world point. */
const rawBits = (all: Buffer, t: number) => {
  const bits = all.subarray((t - 1) * packed, t * packed), out = new Uint8Array(size)
  for (let a = 0; a < size; a++) out[a] = (bits[a >> 3] >> (7 - (a & 7))) & 1
  return out
}

const [stage = 'roi', ...rest] = process.argv.slice(2)
if (stage === 'roi') {
  const all = changes(), count = new Uint8Array(size)
  for (let t = 1; t < FRAMES; t++) { const d = denseChanges(all.subarray((t - 1) * packed, t * packed), AW, AH); for (let a = 0; a < size; a++) count[a] += d[a] }
  // Groups of redrawn points 20 px apart; small groups are the camera's sub-pixel phase along still edges.
  const near = grown(count, AW, AH, 20, true), groups = components(near, AW, AH), held = new Float64Array(groups.count)
  for (let a = 0; a < size; a++) if (count[a]) held[groups.labels[a]]++
  const margin = env('ROI_MARGIN', 120), boxes = []
  for (let k = 1; k < groups.count; k++) {
    if (held[k] < env('ROI_POINTS', 3000)) continue
    const b = groups.boxes[k], x = Math.max(0, b.x - margin), y = Math.max(0, b.y - margin)
    boxes.push({ x, y, width: Math.min(AW, b.x + b.width + margin) - x, height: Math.min(AH, b.y + b.height + margin) - y, points: held[k] })
  }
  writeFileSync(`${seg}/roi.json`, JSON.stringify({ boxes }, null, 1))
  writeFileSync(`${seg}/union-count.bin`, count)
  console.log(boxes)
}

/** A time series cut into pieces: each piece's frames, the segmenter's mean vote (0..1) and its mean colour. */
export type Piece = { from: number; to: number; frames: number; vote: number; color: [number, number, number] }

/** One colour a world point shows over the shot: the pieces within `tolerance` of the first one, their frames and mean vote. */
export type ColourClass = { color: [number, number, number]; frames: number; vote: number; members: number[] }

/** A point's pieces grouped by colour, greedy against each class's first piece (the greatest channel difference). */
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
 * Which colour class of one world point is the plate (-1: none, every piece is the drawing). A point with one class
 * shows one thing all shot and is the plate when its vote is under `vote`. With several, the plate is the class voted
 * least, when that vote is under `vote`, or under `plateVote` and at least `gap` under the class voted most: a colour
 * that is not the plate's can only be something drawn over it.
 */
export const plateByVote = (classes: ColourClass[], vote: number, plateVote = vote, gap = 0): number => {
  if (!classes.length) return -1
  if (classes.length === 1) return classes[0].vote < vote ? 0 : -1
  let plate = 0, most = 0
  classes.forEach((c, i) => { if (c.vote < classes[plate].vote) plate = i; most = Math.max(most, c.vote) })
  const least = classes[plate].vote
  return least < vote || (least < plateVote && most - least >= gap) ? plate : -1
}

/**
 * A frame mask grown into its anti-aliased ramp: a pixel up to `reach` px outside the mask joins it when its colour
 * differs by over `tolerance` (greatest channel) from the scenery just beyond, the mean of the 7x7 window's pixels
 * between `reach` + 0.5 and `reach` + 3 px out. A ramp pixel is a blend of the drawing's edge and the scenery, so
 * it is off the scenery's colour; scenery beside the drawing is not.
 */
const blendEdge = (mask: Uint8Array, rgba: Uint8Array, reach: number, tolerance: number) => {
  const { outside } = maskDistances(mask, W, H), out = mask.slice()
  for (let y = 3; y < H - 3; y++) for (let x = 3; x < W - 3; x++) {
    const p = y * W + x, d = outside[p]
    if (mask[p] || d > reach) continue
    const sum = [0, 0, 0]
    let n = 0
    for (let j = -3; j <= 3; j++) for (let i = -3; i <= 3; i++) {
      const q = p + j * W + i, e = outside[q]
      if (e > reach + 0.5 && e <= reach + 3) { for (let c = 0; c < 3; c++) sum[c] += rgba[q * 4 + c]; n++ }
    }
    if (n < 3) continue
    let far = 0
    for (let c = 0; c < 3; c++) far = Math.max(far, Math.abs(rgba[p * 4 + c] - sum[c] / n))
    if (far > tolerance) out[p] = 1
  }
  return out
}

if (stage === 'masks') {
  const [softDir, outDir, firstText = '0', lastText = String(FRAMES - 1)] = rest, first = Number(firstText), last = Number(lastText)
  const soft = process.env.SOFT ?? 'mean', vote = env('VOTE', 0.5), tolerance = env('TOLERANCE', 12), minChanging = env('MIN_CHANGING', 200)
  const edge = process.env.EDGE ?? 'none', edgeReach = env('EDGE_REACH', 2), edgeTolerance = env('EDGE_TOLERANCE', 10)
  const propagate = process.env.PROPAGATE === '1', plateVote = env('PLATE_VOTE', vote), gap = env('GAP', 0), reach = env('REACH', 0), grow = env('GROW', 0), holes = env('HOLES', 0), margin = 2, T = FRAMES
  mkdirSync(outDir, { recursive: true })
  const boxes: { x: number; y: number; width: number; height: number }[] = JSON.parse(readFileSync(`${seg}/roi.json`, 'utf8')).boxes
  const inRoi = new Uint8Array(size)
  for (const b of boxes) for (let y = b.y; y < b.y + b.height; y++) inRoi.fill(1, y * AW + b.x, y * AW + b.x + b.width)
  // The changing points: every point dense at some pair, and their 1 px ring (a changing patch's own edge).
  const count = readFileSync(`${seg}/union-count.bin`), ring = grown(count.map((v, a) => Number(v > 0 && inRoi[a] === 1)), AW, AH, env('RING', 1), true)
  const zIndex = new Int32Array(size).fill(-1), zPoints: number[] = []
  for (let a = 0; a < size; a++) if (ring[a] && inRoi[a]) { zIndex[a] = zPoints.length; zPoints.push(a) }
  // DEBUG='t:x,y;x,y': print the pieces of the world points under these frame pixels at frame t.
  const debug = new Set<number>()
  if (process.env.DEBUG) {
    const [dt, list] = process.env.DEBUG.split(':'), o = frameOffset(camera, atlas, Number(dt))
    for (const xy of list.split(';')) { const [x, y] = xy.split(',').map(Number); debug.add((y + o.y) * AW + x + o.x) }
  }
  const Z = zPoints.length, split = new Uint8Array(Z * T), all = changes()
  for (let t = 1; t < T; t++) {
    const dense = denseChanges(all.subarray((t - 1) * packed, t * packed), AW, AH), raw = process.env.SPLIT === 'raw' ? rawBits(all, t) : undefined
    for (let k = 0; k < Z; k++) split[k * T + t] = dense[zPoints[k]] | (raw ? raw[zPoints[k]] : 0)
  }
  console.log(`changing points ${Z}`)
  // VOTE_Q: a vote is that quantile of the segmenter's values over the frames instead of their mean (a scenery gap
  // the network bridges in some frames and not others is voted by the frames it does not).
  const close = env('CLOSE', 0), merge = process.env.MERGE ?? 'mean', stillPlate = env('STILL_PLATE', 0)
  const quantile = process.env.VOTE_Q === undefined ? undefined : Number(process.env.VOTE_Q)
  const rIndex = new Int32Array(size).fill(-1)
  let R = 0
  if (quantile !== undefined) for (let a = 0; a < size; a++) if (inRoi[a]) rIndex[a] = R++
  const rS = new Uint16Array(quantile !== undefined ? R * T : 0).fill(65535)
  const quantileOf = (values: number[]) => { values.sort((x, y) => x - y); return values[Math.min(values.length - 1, Math.floor(quantile! * values.length))] }
  const colorSum = new Float32Array(size * 3), sumS = new Float32Array(size), nS = new Uint16Array(size), zS = new Uint8Array(Z * T), zSeen = new Uint8Array(Z * T), zColor = new Uint8Array(Z * T * 3)
  for (let t = 0; t < T; t++) {
    // Several soft dirs (comma separated) are averaged, over the ones whose tiles saw the pixel.
    const dirs = softDir.split(',').filter(d => existsSync(`${d}/f${t}.${soft}.bin`))
    if (!dirs.length) continue
    const S = new Uint8Array(W * H), seen = new Uint8Array(W * H), sum = new Float32Array(W * H)
    for (const d of dirs) {
      const s = readFileSync(`${d}/f${t}.${soft}.bin`), e = readFileSync(`${d}/f${t}.seen.bin`)
      for (let p = 0; p < W * H; p++) if (e[p]) { sum[p] = merge === 'min' ? (seen[p] ? Math.min(sum[p], s[p]) : s[p]) : sum[p] + s[p]; seen[p]++ }
    }
    for (let p = 0; p < W * H; p++) if (seen[p]) S[p] = merge === 'min' ? sum[p] : Math.round(sum[p] / seen[p])
    const rgba = readFileSync(`${ref}/labeler-cache/f${t}.rgba`)
    const o = frameOffset(camera, atlas, t), fx = -camera.positions[t].dx - atlas.x, fy = -camera.positions[t].dy - atlas.y
    for (let y = margin; y < H - margin; y++) for (let x = margin; x < W - margin; x++) {
      const p = y * W + x, a = (y + o.y) * AW + x + o.x
      if (!seen[p] || !inRoi[a]) continue
      sumS[a] += S[p]; nS[a]++
      if (quantile !== undefined) rS[rIndex[a] * T + t] = S[p]
      for (let c = 0; c < 3; c++) colorSum[a * 3 + c] += rgba[p * 4 + c]
    }
    for (let k = 0; k < Z; k++) {
      const a = zPoints[k], u = a % AW, v = (a - u) / AW, xf = u - fx, yf = v - fy, x = u - o.x, y = v - o.y
      if (xf < margin || yf < margin || xf > W - 1 - margin || yf > H - 1 - margin || !seen[y * W + x]) continue
      const i = Math.floor(xf), j = Math.floor(yf), s = xf - i, r = yf - j, q = (j * W + i) * 4
      zSeen[k * T + t] = 1; zS[k * T + t] = S[y * W + x]
      for (let c = 0; c < 3; c++) zColor[(k * T + t) * 3 + c] = Math.round((rgba[q + c] * (1 - s) + rgba[q + 4 + c] * s) * (1 - r) + (rgba[q + W * 4 + c] * (1 - s) + rgba[q + W * 4 + 4 + c] * s) * r)
    }
  }
  // Every changing point's pieces, colour classes and plate class.
  const zPieces: Piece[][] = [], zClasses: ColourClass[][] = [], zPlate = new Int16Array(Z)
  for (let k = 0; k < Z; k++) {
    const pieces: Piece[] = []
    let open: Piece | undefined
    for (let t = 0; t < T; t++) {
      if (!zSeen[k * T + t]) { open = undefined; continue }
      if (!open || split[k * T + t]) { open = { from: t, to: t, frames: 0, vote: 0, color: [0, 0, 0] }; pieces.push(open) }
      open.to = t; open.frames++; open.vote += zS[k * T + t] / 255
      for (let c = 0; c < 3; c++) open.color[c] += zColor[(k * T + t) * 3 + c]
    }
    for (const piece of pieces) {
      piece.vote = quantile === undefined ? piece.vote / piece.frames : quantileOf(Array.from({ length: piece.to - piece.from + 1 }, (_, i) => zS[k * T + piece.from + i] / 255))
      piece.color = piece.color.map(v => v / piece.frames) as [number, number, number]
    }
    zPieces.push(pieces); zClasses.push(colourClasses(pieces, tolerance)); zPlate[k] = plateByVote(zClasses[k], vote, plateVote, gap)
  }
  // Every point's vote over the whole shot (a never changing point shows one thing all shot).
  const stillVote = new Float32Array(size)
  for (let a = 0; a < size; a++) {
    if (!nS[a]) continue
    if (quantile === undefined || rIndex[a] < 0) { stillVote[a] = sumS[a] / nS[a] / 255; continue }
    const values: number[] = [], base = rIndex[a] * T
    for (let t = 0; t < T; t++) if (rS[base + t] !== 65535) values.push(rS[base + t] / 255)
    stillVote[a] = quantileOf(values)
  }
  if (process.env.RECUR === '1') {
    // A point the vote left without a plate whose one colour comes back after other colours covered it (and is voted
    // under RECUR_VOTE over RECUR_FRAMES frames or more) takes that colour as the plate: drawings over a plate change,
    // the plate does not.
    const recurVote = env('RECUR_VOTE', 0.9), recurFrames = env('RECUR_FRAMES', 12)
    let taken = 0
    for (let k = 0; k < Z; k++) {
      if (zPlate[k] >= 0 || zClasses[k].length < 2) continue
      const candidates = zClasses[k].map((c, i) => ({ c, i })).filter(({ c }) => c.vote < recurVote && c.frames >= recurFrames && c.members[c.members.length - 1] - c.members[0] + 1 > c.members.length)
      if (candidates.length === 1) { zPlate[k] = candidates[0].i; taken++ }
    }
    console.log(`plate taken from a recurring colour at ${taken} changing points`)
  }
  if (propagate) {
    // The plate grown from the scenery that is certain (never changing, voted under SEED): a changing point's plate is
    // the class (voted under PROPAGATE_VOTE) closest in colour to a known plate neighbour, within PROPAGATE_TOLERANCE,
    // best matches first; a point no class of which continues the plate keeps its vote's choice.
    const seed = env('SEED', 0.25), propagateVote = env('PROPAGATE_VOTE', 0.9), propagateTolerance = env('PROPAGATE_TOLERANCE', 12)
    const known = new Uint8Array(size), plateColor = new Float32Array(size * 3), done = new Uint8Array(Z)
    for (let a = 0; a < size; a++) if (zIndex[a] < 0 && nS[a] && stillVote[a] < seed) { known[a] = 1; for (let c = 0; c < 3; c++) plateColor[a * 3 + c] = colorSum[a * 3 + c] / nS[a] }
    // resolve: only points the vote left without a plate are decided, by their least voted class alone; the plate the
    // vote found elsewhere (voted under SEED) is known too.
    const resolve = process.env.PROPAGATE_MODE === 'resolve'
    if (resolve) for (let k = 0; k < Z; k++) {
      const plate = zPlate[k]
      if (plate < 0) continue
      done[k] = 1
      if (zClasses[k][plate].vote < seed) { const a = zPoints[k]; known[a] = 1; for (let c = 0; c < 3; c++) plateColor[a * 3 + c] = zClasses[k][plate].color[c] }
    }
    const least = (k: number) => { let m = 0; zClasses[k].forEach((c, i) => { if (c.vote < zClasses[k][m].vote) m = i }); return m }
    const buckets: number[][] = Array.from({ length: propagateTolerance + 1 }, () => [])
    const best = (k: number) => {
      const a = zPoints[k], u = a % AW
      let found = -1, distance = Infinity
      const only = resolve && zClasses[k].length > 1 ? least(k) : -1
      zClasses[k].forEach((cl, i) => {
        if (cl.vote >= propagateVote || (only >= 0 && i !== only) || (resolve && zClasses[k].length < 2)) return
        for (let j = -1; j <= 1; j++) for (let i2 = -1; i2 <= 1; i2++) {
          const b = a + j * AW + i2
          if ((i2 || j) && b >= 0 && b < size && u + i2 >= 0 && u + i2 < AW && known[b]) {
            let d = 0
            for (let c = 0; c < 3; c++) d = Math.max(d, Math.abs(cl.color[c] - plateColor[b * 3 + c]))
            if (d < distance) { distance = d; found = i }
          }
        }
      })
      return { found, distance }
    }
    const offer = (a: number) => {
      const u = a % AW
      for (let j = -1; j <= 1; j++) for (let i = -1; i <= 1; i++) {
        const b = a + j * AW + i
        if ((!i && !j) || b < 0 || b >= size || u + i < 0 || u + i >= AW) continue
        const k = zIndex[b]
        if (k < 0 || done[k]) continue
        const { found, distance } = best(k)
        if (found >= 0 && distance <= propagateTolerance) buckets[Math.floor(distance)].push(k)
      }
    }
    for (let a = 0; a < size; a++) if (known[a]) {
      const u = a % AW
      if ((u > 0 && zIndex[a - 1] >= 0) || (u < AW - 1 && zIndex[a + 1] >= 0) || (a >= AW && zIndex[a - AW] >= 0) || (a + AW < size && zIndex[a + AW] >= 0)) offer(a)
    }
    let assigned = 0, changed = 0
    for (let level = 0; level <= propagateTolerance; level++) {
      while (buckets[level].length) {
        const k = buckets[level].pop()!
        if (done[k]) continue
        const { found, distance } = best(k)
        if (found < 0 || distance > propagateTolerance) continue
        if (Math.floor(distance) > level) { buckets[Math.floor(distance)].push(k); continue }
        done[k] = 1; assigned++
        if (zPlate[k] !== found) changed++
        zPlate[k] = found
        const a = zPoints[k]; known[a] = 1
        for (let c = 0; c < 3; c++) plateColor[a * 3 + c] = zClasses[k][found].color[c]
        offer(a)
        level = Math.min(level, 0)
      }
    }
    console.log(`plate propagated to ${assigned} changing points, ${changed} of them choosing another class than the vote`)
  }
  const zLabel = new Uint8Array(Z * T), zEver = new Uint8Array(Z)
  let multi = 0
  for (let k = 0; k < Z; k++) {
    const pieces = zPieces[k], plate = zPlate[k], labels = pieces.map(() => true)
    if (plate >= 0) for (const i of zClasses[k][plate].members) labels[i] = false
    if (debug.has(zPoints[k])) console.log(`point ${zPoints[k] % AW},${Math.floor(zPoints[k] / AW)}: ${pieces.map((p, i) => `${p.from}-${p.to} vote ${p.vote.toFixed(2)} rgb ${p.color.map(v => v.toFixed(0)).join(',')} ${labels[i] ? 'DRAWING' : 'plate'}`).join(' | ')}`)
    if (new Set(labels).size > 1) multi++
    pieces.forEach((piece, i) => { if (labels[i]) { zLabel.fill(1, k * T + piece.from, k * T + piece.to + 1); zEver[k] = 1 } })
  }
  console.log(`changing points with the plate on some frames and a drawing on others ${multi}`)
  // Never changing points: the segmenter's mean over every frame the point shows in.
  for (const a of debug) if (zIndex[a] < 0) console.log(`point ${a % AW},${Math.floor(a / AW)} never changes: vote ${stillVote[a].toFixed(2)} over ${nS[a]} frames`)
  const still = new Uint8Array(size)
  for (let a = 0; a < size; a++) if (zIndex[a] < 0 && nS[a] && stillVote[a] >= vote) still[a] = 1
  if (stillPlate > 0) {
    // A never changing point the network bridged (a gap between legs, snow framed by a figure) shows the scenery
    // round it: the mean colour of the certain scenery (voted under SEED) within STILL_RADIUS px, a normalised box
    // filter. Such a point voted under STILL_HIGH and within STILL_PLATE codes of it is the plate.
    const seed = env('SEED', 0.25), radius = env('STILL_RADIUS', 25), high = env('STILL_HIGH', 0.95)
    const weight = new Float32Array(size), color = new Float32Array(size * 3)
    for (let a = 0; a < size; a++) if (zIndex[a] < 0 && nS[a] && stillVote[a] < seed) { weight[a] = 1; for (let c = 0; c < 3; c++) color[a * 3 + c] = colorSum[a * 3 + c] / nS[a] }
    const box = (values: Float32Array, channels: number) => {
      const rows = new Float32Array(values.length), out = new Float32Array(values.length)
      for (let y = 0; y < AH; y++) for (let c = 0; c < channels; c++) {
        let run = 0
        for (let x = -radius; x < AW; x++) {
          if (x + radius < AW) run += values[(y * AW + x + radius) * channels + c]
          if (x - radius - 1 >= 0) run -= values[(y * AW + x - radius - 1) * channels + c]
          if (x >= 0) rows[(y * AW + x) * channels + c] = run
        }
      }
      for (let x = 0; x < AW; x++) for (let c = 0; c < channels; c++) {
        let run = 0
        for (let y = -radius; y < AH; y++) {
          if (y + radius < AH) run += rows[((y + radius) * AW + x) * channels + c]
          if (y - radius - 1 >= 0) run -= rows[((y - radius - 1) * AW + x) * channels + c]
          if (y >= 0) out[(y * AW + x) * channels + c] = run
        }
      }
      return out
    }
    const w = box(weight, 1), sum = box(color, 3)
    let cleared = 0
    for (let a = 0; a < size; a++) {
      if (!still[a] || stillVote[a] >= high || w[a] < 1) continue
      let d = 0
      for (let c = 0; c < 3; c++) d = Math.max(d, Math.abs(colorSum[a * 3 + c] / nS[a] - sum[a * 3 + c] / w[a]))
      if (d <= stillPlate) { still[a] = 0; cleared++ }
    }
    console.log(`never changing points cleared as the scenery round them: ${cleared}`)
  }
  const changingFigure = new Uint8Array(size)
  for (let k = 0; k < Z; k++) if (zEver[k]) changingFigure[zPoints[k]] = 1
  if (reach > 0) { const near = grown(changingFigure, AW, AH, reach); for (let a = 0; a < size; a++) still[a] &= near[a] }
  const ever = new Uint8Array(size)
  for (let a = 0; a < size; a++) ever[a] = still[a] | changingFigure[a]
  const groups = components(ever, AW, AH), held = new Float64Array(groups.count)
  for (let a = 0; a < size; a++) if (changingFigure[a]) held[groups.labels[a]]++
  const keep = Uint8Array.from(held, (v, k) => Number(k > 0 && v >= minChanging))
  console.log(`groups ${groups.count - 1}, kept ${keep.reduce((s, v) => s + v, 0)}: ${[...held].map((v, k) => [k, v, groups.boxes[k].area] as const).filter(g => keep[g[0]]).map(g => `${g[1]} changing of ${g[2]}`).join(', ')}`)
  let total = 0
  for (let t = first; t <= last; t++) {
    const o = frameOffset(camera, atlas, t)
    let mask = new Uint8Array(W * H)
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const u = x + o.x, v = y + o.y
      if (u < 0 || v < 0 || u >= AW || v >= AH) continue
      const a = v * AW + u
      if (!keep[groups.labels[a]]) continue
      const k = zIndex[a]
      mask[y * W + x] = k < 0 ? still[a] : zSeen[k * T + t] ? zLabel[k * T + t] : Number(nS[a] > 0 && stillVote[a] >= vote)
    }
    if (holes > 0) {
      const gaps = components(mask.map(v => 1 - v), W, H)
      for (let p = 0; p < W * H; p++) if (!mask[p] && gaps.labels[p] > 0 && gaps.boxes[gaps.labels[p]].area <= holes) mask[p] = 1
    }
    if (close > 0) {
      // A closing (grown then shrunk by `close` px) fills cracks and pinholes narrower than twice that.
      using source = matFromArray(H, W, CV_8UC1, mask.map(v => v ? 255 : 0)), closed = new Mat(), kernel = getStructuringElement(MORPH_ELLIPSE, { width: 2 * close + 1, height: 2 * close + 1 })
      morphologyEx(source, closed, MORPH_CLOSE, kernel)
      mask = closed.data.map(v => Number(v !== 0))
    }
    if (edge === 'blend') mask = blendEdge(mask, readFileSync(`${ref}/labeler-cache/f${t}.rgba`), edgeReach, edgeTolerance)
    if (grow > 0) {
      const wider = grown(mask, W, H, grow)
      // GROW_STILL=1: only never changing points join; a changing point's label is already its colour's.
      if (process.env.GROW_STILL === '1') for (let p = 0; p < W * H; p++) {
        if (!wider[p] || mask[p]) continue
        const x = p % W, y = (p - x) / W, u = x + o.x, v = y + o.y
        if (u >= 0 && v >= 0 && u < AW && v < AH && zIndex[v * AW + u] >= 0) wider[p] = 0
      }
      mask = wider
    }
    for (const v of mask) total += v
    writeFileSync(`${outDir}/f${t}.mask.bin`, mask)
  }
  writeFileSync(`${outDir}/knobs.json`, JSON.stringify({ softDir, soft, recur: process.env.RECUR === '1', recurVote: env('RECUR_VOTE', 0.9), recurFrames: env('RECUR_FRAMES', 12), close, merge, stillPlate, stillRadius: env('STILL_RADIUS', 25), stillHigh: env('STILL_HIGH', 0.95), quantile, propagate, seed: env('SEED', 0.25), propagateVote: env('PROPAGATE_VOTE', 0.9), propagateTolerance: env('PROPAGATE_TOLERANCE', 12), edge, edgeReach, edgeTolerance, vote, plateVote, gap, tolerance, minChanging, reach, grow, holes, split: process.env.SPLIT ?? 'dense', ring: env('RING', 1) }))
  console.log(`wrote ${last - first + 1} masks to ${outDir}, ${total} animated pixels`)
}
