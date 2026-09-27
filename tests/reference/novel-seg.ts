import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { pathToFileURL } from 'node:url'
import { CV_8UC1, MORPH_ELLIPSE, MORPH_RECT, Mat, dilate, getStructuringElement, initOpenCV, matFromArray } from '@banou/opencv-wasm'
import { frameOffset, type CameraPath, type WorldAtlas } from '../../src/pixel-drawings.ts'
import { denseChanges } from '../../src/pixel-extract.ts'
import { closeMask, colourClasses, components, dropSpecks, fillHoles, plateByVote, pointFrames, quantile, resolvePlates, timelinePieces, type ColourClass, type Piece } from '../../src/pixel-segmenter.ts'

// Usage:
//   node --import tsx tests/reference/novel-seg.ts roi
//   node --import tsx tests/reference/novel-seg.ts masks <soft dir>[,<soft dir>...] <out dir> [first] [last]
// Animated masks on market-pan from a pretrained anime character segmenter and the shot's change map, in the world
// through the solved camera (the rules are src/pixel-segmenter.ts). tests/reference/novel-seg-infer.ts writes the
// segmenter's soft masks, one byte a pixel in frame coordinates (f<t>.mean.bin, f<t>.max.bin, f<t>.seen.bin); several
// dirs are averaged. Nothing runs without a stage.
// roi: the world boxes where anything is redrawn (the union of every pair's dense changes, grouped), which the
// segmenter is run on, to novel/seg/roi.json.
// masks: every world point that ever changes is decided per piece of its timeline (`plateByVote`), a point that never
// changes by its vote over the shot; connected groups with no changing drawing in them (the townspeople) stay plate.
// Writes f<t>.mask.bin for tests/reference/score-animated.ts.
// Knobs (env):
//   SOFT (mean or max: which of the segmenter's tile merges), VOTE (0.5, the vote a drawing needs), VOTE_Q (unset: a
//     vote is the mean of the frames' values; else that quantile), TOLERANCE (12 codes, one colour class's reach)
//   PROPAGATE=1 (`resolvePlates`: SEED 0.25, PROPAGATE_TOLERANCE 12 codes, PROPAGATE_VOTE 0.9, PROPAGATE_ANY=1 any class)
//   SPLIT (dense, or raw to also cut at single pixel changes), RING (1 px round the dense changes counts as changing)
//   MIN_CHANGING (200 changing drawing points a group needs)
//   HOLES (0 px: enclosed holes up to this area filled), HOLE_VOTE (unset: the whole hole; else only its pixels whose
//     vote reaches it, the vote of what the pixel shows: its colour class, or a never changing point's vote over the
//     shot; HOLE_SOURCE=frame takes the frame's own soft mask instead), PINHOLES (0 px: holes up to this area filled
//     whatever the vote, after HOLES), CLOSE (0 px: a closing), CLOSE_VOTE (unset:
//     every pixel it adds; else only those voted this or more), GROW (0 px), GROW_STILL=1 (grow onto never changing
//     points only), SPECKS (0 px: last, the mask's components up to this area dropped)
//   DUMP=<dir> writes per frame f<t>.stage.bin (bit 1 the per point label, 2 a changing point seen, 4 added by the
//     hole fill, 8 by the closing, 16 by the growth, 32 a changing point without a plate, 64 its plate resolved, 128 in
//     a kept group) and f<t>.vote.bin (the merged soft mask), and world.bin (per atlas
//     point: the vote over the shot, 0 to 254; 255 where unseen) and f<t>.pvote.bin (the vote of what each pixel shows:
//     a changing point's current colour class, else the shot's) for diagnostics.
//   DEBUG='<t>:<x>,<y>;...' prints the pieces of the world points under those frame pixels of frame t.
const ref = 'work/reference/market-pan', seg = `${ref}/novel/seg`, W = 1920, H = 1080, FRAMES = 117
const env = (key: string, fallback: number) => Number(process.env[key] ?? fallback)

/** `mask` dilated by a disc (or a square) of `radius` px. */
export const grown = (mask: Uint8Array, width: number, height: number, radius: number, square = false) => {
  if (radius <= 0) return mask.slice()
  using source = matFromArray(height, width, CV_8UC1, mask.map(v => v ? 255 : 0)), out = new Mat(), kernel = getStructuringElement(square ? MORPH_RECT : MORPH_ELLIPSE, { width: 2 * radius + 1, height: 2 * radius + 1 })
  dilate(source, out, kernel)
  return out.data.map(v => Number(v !== 0))
}

type Shot = { camera: CameraPath; atlas: WorldAtlas; AW: number; AH: number; size: number; packed: number }
const loadShot = (): Shot => {
  const saved = JSON.parse(readFileSync(`${ref}/camera/camera.json`, 'utf8')), atlas: WorldAtlas = JSON.parse(readFileSync(`${ref}/camera/atlas.json`, 'utf8'))
  const size = atlas.width * atlas.height
  return { camera: { width: W, height: H, positions: saved.positions }, atlas, AW: atlas.width, AH: atlas.height, size, packed: Math.ceil(size / 8) }
}
const changes = () => readFileSync(`${ref}/motion/changes.bin`)

const roi = () => {
  const { AW, AH, size, packed } = loadShot(), all = changes(), count = new Uint8Array(size)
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

const masks = (softDir: string, outDir: string, first: number, last: number) => {
  const { camera, atlas, AW, AH, size, packed } = loadShot(), T = FRAMES, margin = 2
  const soft = process.env.SOFT ?? 'mean', vote = env('VOTE', 0.5), tolerance = env('TOLERANCE', 12), minChanging = env('MIN_CHANGING', 200)
  const propagate = process.env.PROPAGATE === '1', grow = env('GROW', 0), holes = env('HOLES', 0), close = env('CLOSE', 0)
  const q = process.env.VOTE_Q === undefined ? undefined : Number(process.env.VOTE_Q), dump = process.env.DUMP
  const holeVote = process.env.HOLE_VOTE === undefined ? undefined : Number(process.env.HOLE_VOTE), holeSource = process.env.HOLE_SOURCE ?? 'class'
  const closeVote = process.env.CLOSE_VOTE === undefined ? undefined : Number(process.env.CLOSE_VOTE), specks = env('SPECKS', 0), pinholes = env('PINHOLES', 0)
  mkdirSync(outDir, { recursive: true })
  if (dump) mkdirSync(dump, { recursive: true })
  const boxes: { x: number; y: number; width: number; height: number }[] = JSON.parse(readFileSync(`${seg}/roi.json`, 'utf8')).boxes
  const inRoi = new Uint8Array(size)
  for (const b of boxes) for (let y = b.y; y < b.y + b.height; y++) inRoi.fill(1, y * AW + b.x, y * AW + b.x + b.width)
  // The changing points: every point dense at some pair, and their 1 px ring (a changing patch's own edge).
  const count = readFileSync(`${seg}/union-count.bin`), ring = grown(count.map((v, a) => Number(v > 0 && inRoi[a] === 1)), AW, AH, env('RING', 1), true)
  const zIndex = new Int32Array(size).fill(-1), zPoints: number[] = []
  for (let a = 0; a < size; a++) if (ring[a] && inRoi[a]) { zIndex[a] = zPoints.length; zPoints.push(a) }
  const debug = new Set<number>()
  if (process.env.DEBUG) {
    const [dt, list] = process.env.DEBUG.split(':'), o = frameOffset(camera, atlas, Number(dt))
    for (const xy of list.split(';')) { const [x, y] = xy.split(',').map(Number); debug.add((y + o.y) * AW + x + o.x) }
  }
  const Z = zPoints.length, split = new Uint8Array(Z * T), all = changes()
  for (let t = 1; t < T; t++) {
    const dense = denseChanges(all.subarray((t - 1) * packed, t * packed), AW, AH)
    const raw = process.env.SPLIT === 'raw' ? (() => { const bits = all.subarray((t - 1) * packed, t * packed); return (a: number) => (bits[a >> 3] >> (7 - (a & 7))) & 1 })() : undefined
    for (let k = 0; k < Z; k++) split[k * T + t] = dense[zPoints[k]] | (raw ? raw(zPoints[k]) : 0)
  }
  console.log(`changing points ${Z}`)
  const rIndex = new Int32Array(size).fill(-1)
  let R = 0
  if (q !== undefined) for (let a = 0; a < size; a++) if (inRoi[a]) rIndex[a] = R++
  const rS = new Uint16Array(q !== undefined ? R * T : 0).fill(65535)
  const colorSum = new Float32Array(size * 3), sumS = new Float32Array(size), nS = new Uint16Array(size), zS = new Uint8Array(Z * T), zSeen = new Uint8Array(Z * T), zColor = new Uint8Array(Z * T * 3)
  for (let t = 0; t < T; t++) {
    const S = mergedVotes(softDir, soft, t)
    if (!S) continue
    const { votes, seen } = S, rgba = readFileSync(`${ref}/labeler-cache/f${t}.rgba`)
    if (dump) writeFileSync(`${dump}/f${t}.vote.bin`, votes)
    const o = frameOffset(camera, atlas, t), fx = -camera.positions[t].dx - atlas.x, fy = -camera.positions[t].dy - atlas.y
    for (let y = margin; y < H - margin; y++) for (let x = margin; x < W - margin; x++) {
      const p = y * W + x, a = (y + o.y) * AW + x + o.x
      if (!seen[p] || !inRoi[a]) continue
      sumS[a] += votes[p]; nS[a]++
      if (q !== undefined) rS[rIndex[a] * T + t] = votes[p]
      for (let c = 0; c < 3; c++) colorSum[a * 3 + c] += rgba[p * 4 + c]
    }
    for (let k = 0; k < Z; k++) {
      const a = zPoints[k], u = a % AW, v = (a - u) / AW, xf = u - fx, yf = v - fy, x = u - o.x, y = v - o.y
      if (xf < margin || yf < margin || xf > W - 1 - margin || yf > H - 1 - margin || !seen[y * W + x]) continue
      const i = Math.floor(xf), j = Math.floor(yf), s = xf - i, r = yf - j, e = (j * W + i) * 4
      zSeen[k * T + t] = 1; zS[k * T + t] = votes[y * W + x]
      for (let c = 0; c < 3; c++) zColor[(k * T + t) * 3 + c] = Math.round((rgba[e + c] * (1 - s) + rgba[e + 4 + c] * s) * (1 - r) + (rgba[e + W * 4 + c] * (1 - s) + rgba[e + W * 4 + 4 + c] * s) * r)
    }
  }
  // Every changing point's pieces, colour classes and plate class.
  const zPieces: Piece[][] = [], zClasses: ColourClass[][] = [], zPlate = new Int16Array(Z)
  for (let k = 0; k < Z; k++) {
    const pieces = timelinePieces(T, zSeen.subarray(k * T, (k + 1) * T), split.subarray(k * T, (k + 1) * T), zS.subarray(k * T, (k + 1) * T), zColor.subarray(k * T * 3, (k + 1) * T * 3), q)
    zPieces.push(pieces); zClasses.push(colourClasses(pieces, tolerance)); zPlate[k] = plateByVote(zClasses[k], vote)
  }
  // Every point's vote over the whole shot (a never changing point shows one thing all shot).
  const stillVote = new Float32Array(size)
  for (let a = 0; a < size; a++) {
    if (!nS[a]) continue
    if (q === undefined || rIndex[a] < 0) { stillVote[a] = sumS[a] / nS[a] / 255; continue }
    const values: number[] = [], base = rIndex[a] * T
    for (let t = 0; t < T; t++) if (rS[base + t] !== 65535) values.push(rS[base + t] / 255)
    stillVote[a] = quantile(values, q)
  }
  const seed = env('SEED', 0.25)
  let before = zPlate
  if (propagate) {
    const known = new Uint8Array(size), knownColor = new Float32Array(size * 3)
    for (let a = 0; a < size; a++) if (zIndex[a] < 0 && nS[a] && stillVote[a] < seed) { known[a] = 1; for (let c = 0; c < 3; c++) knownColor[a * 3 + c] = colorSum[a * 3 + c] / nS[a] }
    before = zPlate.slice()
    const assigned = resolvePlates(AW, AH, zIndex, zPoints, zClasses, zPlate, known, knownColor, { seed, tolerance: env('PROPAGATE_TOLERANCE', 12), vote: env('PROPAGATE_VOTE', 0.9), anyClass: process.env.PROPAGATE_ANY === '1' })
    console.log(`plate resolved at ${assigned} changing points`)
  }
  const zLabel = new Uint8Array(Z * T), zEver = new Uint8Array(Z), zVote = new Uint8Array(Z * T)
  let multi = 0
  for (let k = 0; k < Z; k++) {
    const pieces = zPieces[k], plate = zPlate[k], { label, vote: own } = pointFrames(T, pieces, zClasses[k], plate)
    zLabel.set(label, k * T); zVote.set(own, k * T)
    if (debug.has(zPoints[k])) console.log(`point ${zPoints[k] % AW},${Math.floor(zPoints[k] / AW)}: ${pieces.map(p => `${p.from}-${p.to} vote ${p.vote.toFixed(2)} rgb ${p.color.map(v => v.toFixed(0)).join(',')} ${label[p.from] ? 'DRAWING' : 'plate'}`).join(' | ')}`)
    if (pieces.some(p => label[p.from]) && pieces.some(p => !label[p.from])) multi++
    if (pieces.some(p => label[p.from])) zEver[k] = 1
  }
  console.log(`changing points with the plate on some frames and a drawing on others ${multi}`)
  for (const a of debug) if (zIndex[a] < 0) console.log(`point ${a % AW},${Math.floor(a / AW)} never changes: vote ${stillVote[a].toFixed(2)} over ${nS[a]} frames`)
  const still = new Uint8Array(size)
  for (let a = 0; a < size; a++) if (zIndex[a] < 0 && nS[a] && stillVote[a] >= vote) still[a] = 1
  if (dump) writeFileSync(`${dump}/world.bin`, Uint8Array.from(stillVote, (v, a) => nS[a] ? Math.round(v * 254) : 255))
  const changingFigure = new Uint8Array(size)
  for (let k = 0; k < Z; k++) if (zEver[k]) changingFigure[zPoints[k]] = 1
  const ever = new Uint8Array(size)
  for (let a = 0; a < size; a++) ever[a] = still[a] | changingFigure[a]
  const groups = components(ever, AW, AH), held = new Float64Array(groups.count)
  for (let a = 0; a < size; a++) if (changingFigure[a]) held[groups.labels[a]]++
  const keep = Uint8Array.from(held, (v, k) => Number(k > 0 && v >= minChanging))
  console.log(`groups ${groups.count - 1}, kept ${keep.reduce((s, v) => s + v, 0)}: ${[...held].map((v, k) => [k, v, groups.boxes[k].area] as const).filter(g => keep[g[0]]).map(g => `${g[1]} changing of ${g[2]}`).join(', ')}`)
  let total = 0
  for (let t = first; t <= last; t++) {
    const o = frameOffset(camera, atlas, t), stage = dump ? new Uint8Array(W * H) : undefined
    let mask: Uint8Array = new Uint8Array(W * H)
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const u = x + o.x, v = y + o.y
      if (u < 0 || v < 0 || u >= AW || v >= AH) continue
      const a = v * AW + u, k = zIndex[a]
      if (stage && k >= 0 && zSeen[k * T + t]) stage[y * W + x] |= 2 | (zPlate[k] < 0 ? 32 : 0) | (before[k] !== zPlate[k] ? 64 : 0)
      if (stage && keep[groups.labels[a]]) stage[y * W + x] |= 128
      if (!keep[groups.labels[a]]) continue
      mask[y * W + x] = k < 0 ? still[a] : zSeen[k * T + t] ? zLabel[k * T + t] : Number(nS[a] > 0 && stillVote[a] >= vote)
    }
    const note = (bit: number) => { if (stage) for (let p = 0; p < W * H; p++) if (mask[p]) stage[p] |= bit }
    // The vote of what each pixel shows on this frame: a changing point's current colour class, else the shot's (or
    // with HOLE_SOURCE=frame the frame's own soft mask).
    const own = new Uint8Array(W * H).fill(255)
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const u = x + o.x, v = y + o.y
      if (u < 0 || v < 0 || u >= AW || v >= AH) continue
      const a = v * AW + u, k = zIndex[a]
      if (k >= 0 && zSeen[k * T + t]) own[y * W + x] = zVote[k * T + t]
      else if (nS[a]) own[y * W + x] = Math.round(stillVote[a] * 254)
    }
    if (dump) writeFileSync(`${dump}/f${t}.pvote.bin`, own)
    const frameVotes = holeSource === 'frame' ? mergedVotes(softDir, soft, t) : undefined
    const fillable = holeVote === undefined ? undefined : frameVotes ? frameVotes.votes.map(v => Number(v >= holeVote * 255)) : own.map(v => Number(v !== 255 && v >= holeVote * 254))
    note(1)
    if (holes > 0) { mask = fillHoles(mask, W, H, holes, fillable); note(4) }
    if (pinholes > 0) mask = fillHoles(mask, W, H, pinholes)
    if (close > 0) { mask = closeMask(mask, W, H, close, closeVote === undefined ? undefined : own.map(v => Number(v !== 255 && v >= closeVote * 254))); note(8) }
    if (grow > 0) {
      const wider = grown(mask, W, H, grow)
      // GROW_STILL=1: only never changing points join; a changing point's label is already its colour's.
      if (process.env.GROW_STILL === '1') for (let p = 0; p < W * H; p++) {
        if (!wider[p] || mask[p]) continue
        const x = p % W, y = (p - x) / W, u = x + o.x, v = y + o.y
        if (u >= 0 && v >= 0 && u < AW && v < AH && zIndex[v * AW + u] >= 0) wider[p] = 0
      }
      mask = wider
      note(16)
    }
    if (specks > 0) mask = dropSpecks(mask, W, H, specks)
    for (const v of mask) total += v
    writeFileSync(`${outDir}/f${t}.mask.bin`, mask)
    if (stage) writeFileSync(`${dump}/f${t}.stage.bin`, stage)
  }
  writeFileSync(`${outDir}/knobs.json`, JSON.stringify({ softDir, soft, close, quantile: q, propagate, seed, propagateVote: env('PROPAGATE_VOTE', 0.9), propagateTolerance: env('PROPAGATE_TOLERANCE', 12), propagateAny: process.env.PROPAGATE_ANY === '1', vote, tolerance, minChanging, grow, growStill: process.env.GROW_STILL === '1', holes, holeVote, holeSource, pinholes, closeVote, specks, split: process.env.SPLIT ?? 'dense', ring: env('RING', 1) }))
  console.log(`wrote ${last - first + 1} masks to ${outDir}, ${total} animated pixels`)
}

/** Frame t's soft masks from every dir that has them, averaged over the dirs whose tiles saw each pixel; undefined when none has the frame. */
const mergedVotes = (softDir: string, soft: string, t: number) => {
  const dirs = softDir.split(',').filter(d => existsSync(`${d}/f${t}.${soft}.bin`))
  if (!dirs.length) return undefined
  const votes = new Uint8Array(W * H), seen = new Uint8Array(W * H), sum = new Float32Array(W * H)
  for (const d of dirs) {
    const s = readFileSync(`${d}/f${t}.${soft}.bin`), e = readFileSync(`${d}/f${t}.seen.bin`)
    for (let p = 0; p < W * H; p++) if (e[p]) { sum[p] += s[p]; seen[p]++ }
  }
  for (let p = 0; p < W * H; p++) if (seen[p]) votes[p] = Math.round(sum[p] / seen[p])
  return { votes, seen }
}

if (import.meta.url === pathToFileURL(process.argv[1]).href) {
  const [stage, ...rest] = process.argv.slice(2)
  await initOpenCV()
  if (stage === 'roi') roi()
  else if (stage === 'masks') {
    const [softDir, outDir, firstText = '0', lastText = String(FRAMES - 1)] = rest
    masks(softDir, outDir, Number(firstText), Number(lastText))
  } else console.log('stages: roi, masks <soft dir>[,<soft dir>...] <out dir> [first] [last]')
}
