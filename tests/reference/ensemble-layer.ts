import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { frameOffset, type CameraPath, type WorldAtlas } from '../../src/pixel-drawings.ts'
import { initOpenCV } from '@banou/opencv-wasm'
import { denseChanges, dilateMask, fillUnknown } from '../../src/pixel-extract.ts'
import { agreement, carvePlate, characterShare, colourClasses, holeBlends, combineVotes, componentLabels, dropSpecks, plateClass, propagatePlate, rampGrow, redrawShare, type ColourClass, type Piece, type VoteRule } from '../../src/pixel-ensemble.ts'
import { framedDefaults, freeFramed } from '../../src/pixel-framed.ts'

// Usage: node --import tsx tests/reference/ensemble-layer.ts <out dir> [first] [last]
// Animated masks on market-pan from two object priors and the change map, in the world through the solved camera
// (src/pixel-ensemble.ts). The priors: the anime segmenter's soft masks (novel/seg, frame coordinates) and the SAM 2.1
// tracker's per object logits (novel/wildcard/<run>, world crops). No label or reference is read.
// - Which tracked objects count (OBJECTS): 'character' (default) keeps an object whose plain redraw share (the change
//   map's transient points, novel/wildcard/transient.bin, inside its mask) reaches SUPPORT and whose mask the segmenter
//   calls a character on at least half its pixels over the shot (src/pixel-ensemble.ts characterShare): a prompt that
//   spilled onto scenery tracks an object the segmenter calls background. 'erosion' is the earlier rule, the redraw share
//   of the mask eroded by EROSION (3) px, which was written after looking at the objects. 'all' keeps every object.
// - A world point that ever changes densely (and its 1 px ring) has its timeline cut at its changes; the pieces are
//   grouped by colour; each colour gets the segmenter's vote (the median soft value per piece, frame weighted) and the
//   tracker's (the share of frames its logit is over SAM_THRESH, and over SAM_STRICT for the plate side).
// - DECIDE=agree (default): a colour both priors call plate is the point's plate (every other colour a drawing); a point
//   whose colours both call drawings has no plate; a point with disputed colours and none agreed takes as plate the
//   disputed colour that continues the neighbouring known plate (PROP_TOL codes, PROP_KIND=seg: only colours the
//   segmenter calls drawing and the tracker plate, the segmenter bridging scenery between figures), else none.
//   DECIDE=vote: the least combined vote (RULE) under VOTE is the plate.
// - A point that never changes shows one thing over the shot and gets the same agreement over every frame showing it.
// - Connected groups with under MIN_CHANGING changing drawing points stay plate (figures never redrawn, the townspeople).
// - Per frame: VOTE_WITH (the majority with other candidates' masks, VETO_PROP=1 keeping this method's propagated plate),
//   CARVE, SPECK, the edge step (RAMP), the blends of small holes (HOLES) and the framed step (FRAMED=1,
//   src/pixel-framed.ts freeFramed: pieces of the scenery's colour the segmenter votes background leave the mask; with
//   FRAMED_PLATE=1 (default) a pixel of its world point's agreed plate colour counts as the scenery's colour too), in that
//   order. PRE_DIR writes the masks before the framed step, PLATE_DUMP the agreed plate (atlas, three floats a point).
// Knobs: SEG_DIRS (comma list, default isnet540f,isnet720), SAM_RUN (d2), SUPPORT (0.15), SAM_THRESH (0), SAM_STRICT
// (SAM_THRESH), SEG_Q (0.5), SEG_VOTE (0.4), SAM_VOTE (0.5), PROP_TOL (10), PROP_REACH (none), PROP_KIND (both|seg|sam),
// LOWS (drawing|plate), DECIDE, RULE (mean|min|max|seg|sam), WEIGHT (0.5), VOTE (0.5), STILL_VOTE (VOTE), TOLERANCE (12),
// MIN_CHANGING (200), SPECK (0), RAMP (0), RAMP_WINDOW (2), RAMP_ALPHA (0.25), RAMP_RESIDUAL (10), RAMP_CONTRAST (30),
// RAMP_BEHIND (1), CARVE (0), PLATE_CLEAR (2), VOTE_WITH, VETO_PROP, HOLES (0), HOLE_REACH (3), OBJECTS, EROSION, FRAMED,
// FRAMED_VOTE (0.2), FRAMED_RANK (20), FRAMED_RADIUS (30), FRAMED_TOL (8), FRAMED_CLEAR (2), FRAMED_PLATE,
// FRAMED_PLATE_TOL (8), FRAMED_MIN_SEEN (8), DEBUG.
// The earlier candidate (work/reference/market-pan/ensemble/v/final-k): PROP_KIND=seg SAM_THRESH=-2 SAM_STRICT=0
// VOTE_WITH=<novel/seg/w/h35s50>,<novel/wildcard/final-carve> HOLES=100 RAMP_ALPHA=0.3 OBJECTS=erosion, before the hole
// step took its scenery colour from the frame. The framed track's candidates add OBJECTS=character FRAMED=1
// (work/reference/market-pan/framed/).
const ref = 'work/reference/market-pan', W = 1920, H = 1080
const env = (key: string, fallback: number) => Number(process.env[key] ?? fallback)
const [outDir, firstText = '0', lastText = '116'] = process.argv.slice(2)
if (!outDir) { console.error('usage: ensemble-layer.ts <out dir> [first] [last]'); process.exit(1) }
const first = Number(firstText), last = Number(lastText)
const segDirs = (process.env.SEG_DIRS ?? `${ref}/novel/seg/isnet540f,${ref}/novel/seg/isnet720`).split(',')
const samRun = `${ref}/novel/wildcard/${process.env.SAM_RUN ?? 'd2'}`, support = env('SUPPORT', 0.15), samThresh = env('SAM_THRESH', 0)
const segQ = env('SEG_Q', 0.5), rule = (process.env.RULE ?? 'mean') as VoteRule, weight = env('WEIGHT', 0.5), vote = env('VOTE', 0.5), stillVote = env('STILL_VOTE', vote)
const tolerance = env('TOLERANCE', 12), minChanging = env('MIN_CHANGING', 200), speck = env('SPECK', 0)
const ramp = { reach: env('RAMP', 0), window: env('RAMP_WINDOW', 2), minAlpha: env('RAMP_ALPHA', 0.25), residual: env('RAMP_RESIDUAL', 10), contrast: env('RAMP_CONTRAST', 30) }
const clock = performance.now(), log = (...text: unknown[]) => console.log(`[${((performance.now() - clock) / 1000).toFixed(1)} s]`, ...text)
mkdirSync(outDir, { recursive: true })

const saved = JSON.parse(readFileSync(`${ref}/camera/camera.json`, 'utf8')), atlas: WorldAtlas = JSON.parse(readFileSync(`${ref}/camera/atlas.json`, 'utf8'))
const camera: CameraPath = { width: W, height: H, positions: saved.positions }
const AW = atlas.width, AH = atlas.height, size = AW * AH, packed = Math.ceil(size / 8), T = camera.positions.length, margin = 2

// Where to look: the segmenter's world boxes (every redrawn group, grown by 120 px), which hold the tracker's crops.
const boxes: { x: number; y: number; width: number; height: number }[] = JSON.parse(readFileSync(`${ref}/novel/seg/roi.json`, 'utf8')).boxes
const rIndex = new Int32Array(size).fill(-1), rPoints: number[] = []
for (const b of boxes) for (let y = b.y; y < b.y + b.height; y++) for (let x = b.x; x < b.x + b.width; x++) { const a = y * AW + x; if (rIndex[a] < 0) { rIndex[a] = rPoints.length; rPoints.push(a) } }
const R = rPoints.length

// The changing points: dense at some pair, and their 1 px ring (a changing patch's own edge).
const changes = readFileSync(`${ref}/motion/changes.bin`), ever = new Uint8Array(size)
const denseAt = (t: number) => denseChanges(changes.subarray((t - 1) * packed, t * packed), AW, AH)
for (let t = 1; t < T; t++) { const d = denseAt(t); for (let a = 0; a < size; a++) ever[a] |= d[a] }
const zIndex = new Int32Array(size).fill(-1), zPoints: number[] = []
for (const a of rPoints) {
  const u = a % AW, v = (a - u) / AW
  let near = 0
  for (let j = -1; j <= 1 && !near; j++) for (let i = -1; i <= 1; i++) { const uu = u + i, vv = v + j; if (uu >= 0 && vv >= 0 && uu < AW && vv < AH && ever[vv * AW + uu]) { near = 1; break } }
  if (near) { zIndex[a] = zPoints.length; zPoints.push(a) }
}
const Z = zPoints.length
const split = new Uint8Array(Z * T)
for (let t = 1; t < T; t++) { const d = denseAt(t); for (let k = 0; k < Z; k++) split[k * T + t] = d[zPoints[k]] }
log(`${R} points in the boxes, ${Z} changing`)


// Per frame: the segmenter's value at every point in the boxes and the changing points' colours; the tracker's vote after
// the objects are chosen, which asks the segmenter.
const S = new Uint8Array(R * T), seen = new Uint8Array(R * T), Q = new Uint8Array(R * T), zColor = new Uint8Array(Z * T * 3), rColor = new Float32Array(R * 3)
for (let t = 0; t < T; t++) {
  const dirs = segDirs.filter(d => existsSync(`${d}/f${t}.mean.bin`))
  const sum = new Float32Array(W * H), count = new Uint8Array(W * H)
  for (const d of dirs) {
    const s = readFileSync(`${d}/f${t}.mean.bin`), e = readFileSync(`${d}/f${t}.seen.bin`)
    for (let p = 0; p < W * H; p++) if (e[p]) { sum[p] += s[p]; count[p]++ }
  }
  const rgba = readFileSync(`${ref}/labeler-cache/f${t}.rgba`), o = frameOffset(camera, atlas, t)
  const fx = -camera.positions[t].dx - atlas.x, fy = -camera.positions[t].dy - atlas.y
  for (let r = 0; r < R; r++) {
    const a = rPoints[r], u = a % AW, v = (a - u) / AW, x = u - o.x, y = v - o.y
    if (x < margin || y < margin || x >= W - margin || y >= H - margin) continue
    const p = y * W + x
    if (!count[p]) continue
    seen[r * T + t] = 1; S[r * T + t] = Math.round(sum[p] / count[p])
    for (let c = 0; c < 3; c++) rColor[r * 3 + c] += rgba[p * 4 + c]
    const k = zIndex[a]
    if (k < 0) continue
    const xf = u - fx, yf = v - fy, i = Math.floor(xf), j = Math.floor(yf), sx = xf - i, sy = yf - j, q = (j * W + i) * 4
    if (i < 0 || j < 0 || i >= W - 1 || j >= H - 1) continue
    for (let c = 0; c < 3; c++) zColor[(k * T + t) * 3 + c] = Math.round((rgba[q + c] * (1 - sx) + rgba[q + 4 + c] * sx) * (1 - sy) + (rgba[q + W * 4 + c] * (1 - sx) + rgba[q + W * 4 + 4 + c] * sx) * sy)
  }
}
// The tracker: each crop's largest logit over the objects kept, quantised (8 a unit, clipped to 127), world crops.
const transientBits = readFileSync(`${ref}/novel/wildcard/transient.bin`), objects = process.env.OBJECTS ?? 'character', erosion = env('EROSION', 3)
type Crop = { x: number; y: number; w: number; h: number; logit: Int8Array }
const crops: Crop[] = [], kept: string[] = [], dropped: string[] = []
for (let c = 0; existsSync(`${samRun}/crop${c}/meta.json`); c++) {
  const meta = JSON.parse(readFileSync(`${samRun}/crop${c}/meta.json`, 'utf8')), w: number = meta.width, h: number = meta.height, plane = w * h
  const logit = new Int8Array(T * plane).fill(-128)
  // Transient points and visibility per frame on the crop's grid, for the redraw share.
  const transient: Uint8Array[] = [], visible: Uint8Array[] = []
  for (let t = 0; t < T; t++) {
    const tr = new Uint8Array(plane), vis = new Uint8Array(plane), o = frameOffset(camera, atlas, t)
    for (let i = 0; i < plane; i++) {
      const u = meta.x + i % w, v = meta.y + Math.floor(i / w), a = v * AW + u, x = u - o.x, y = v - o.y
      tr[i] = (transientBits[t * packed + (a >> 3)] >> (7 - (a & 7))) & 1
      vis[i] = Number(x >= 0 && y >= 0 && x < W && y < H)
    }
    transient.push(tr); visible.push(vis)
  }
  for (let k = 0; k < meta.objects; k++) {
    const b = readFileSync(`${samRun}/crop${c}/obj${k}.f16`), o = new Float16Array(b.buffer, b.byteOffset, b.byteLength / 2)
    const masks = Array.from({ length: T }, (_, t) => Uint8Array.from({ length: plane }, (_, i) => Number(o[t * plane + i] > 0 && visible[t][i] === 1)))
    const share = redrawShare(masks, transient, w, h, objects === 'erosion' ? erosion : 0)
    // The segmenter's vote at the object's pixels: the box point's value at that frame, NaN where it did not see it.
    const character = characterShare(masks, (t, i) => {
      const r = rIndex[(meta.y + Math.floor(i / w)) * AW + meta.x + i % w]
      return r >= 0 && seen[r * T + t] ? S[r * T + t] / 255 : Number.NaN
    })
    const name = `${c}:${k}`, note = `${name} (share ${share.toFixed(2)}, character ${character.toFixed(2)})`
    if (objects !== 'all' && (share < support || (objects === 'character' && character < 0.5))) { dropped.push(note); continue }
    kept.push(note)
    for (let i = 0; i < o.length; i++) { const q = Math.max(-127, Math.min(127, Math.round(o[i] * 8))); if (q > logit[i]) logit[i] = q }
  }
  crops.push({ x: meta.x, y: meta.y, w, h, logit })
}
log(`tracked objects kept ${kept.join(' ')}; left out ${dropped.join(' ') || 'none'}`)
const samAt = (a: number, t: number) => {
  const u = a % AW, v = (a - u) / AW
  let best = -128
  for (const c of crops) if (u >= c.x && v >= c.y && u < c.x + c.w && v < c.y + c.h) best = Math.max(best, c.logit[t * c.w * c.h + (v - c.y) * c.w + u - c.x])
  return best
}
// SAM_STRICT (SAM_THRESH): the stricter logit threshold the tracker's plate vote uses (src/pixel-ensemble.ts agreement).
const samCut = Math.round(samThresh * 8), samStrict = env('SAM_STRICT', samThresh), strictCut = Math.round(samStrict * 8)
for (let t = 0; t < T; t++) for (let r = 0; r < R; r++) {
  if (!seen[r * T + t]) continue
  const logit = samAt(rPoints[r], t)
  Q[r * T + t] = Number(logit > samCut) | (Number(logit > strictCut) << 1)
}
log('priors and colours read')
const quantile = (values: number[], q: number) => { values.sort((x, y) => x - y); return values[Math.min(values.length - 1, Math.floor(q * values.length))] }

// Changing points: pieces and colour classes. DECIDE=vote: the plate is the least combined vote under VOTE (RULE).
// DECIDE=agree (default): a class both priors call plate (segmenter under SEG_VOTE, tracker under SAM_VOTE) decides
// the point's plate (the least combined vote of those); a point whose classes are only drawings to both has none; a
// point with disputed classes and none both call plate is pending, and the plate grown from the known plate by colour
// (PROP_TOL codes, src/pixel-ensemble.ts propagatePlate) decides which disputed class, if any, is its plate.
const decide = process.env.DECIDE ?? 'agree', segVote = env('SEG_VOTE', 0.4), samVote = env('SAM_VOTE', 0.5), propTolerance = env('PROP_TOL', 10), propReach = env('PROP_REACH', Infinity)
// DEBUG='<t>:<x>,<y>;...' prints the pieces and classes of the world points under those pixels of frame t.
const debug = new Set<number>()
if (process.env.DEBUG) { const [dt, list] = process.env.DEBUG.split(':'), o = frameOffset(camera, atlas, Number(dt)); for (const xy of list.split(';')) { const [x, y] = xy.split(',').map(Number); debug.add((y + o.y) * AW + x + o.x) } }
// PROP_KIND: which disputed classes the propagation may make plate: 'both' (default), 'seg' (only those the segmenter
// calls drawing and the tracker plate), 'sam' (only the reverse).
const propKind = process.env.PROP_KIND ?? 'both', lows = process.env.LOWS ?? 'drawing', alsoPlate = new Map<number, number[]>()
const mayTake = (c: { seg: number; sam: number }) => propKind === 'both' || (propKind === 'seg' ? c.seg >= segVote : c.sam >= samVote)
const zPieces: Piece[][] = [], zClasses: ColourClass[][] = [], zPlate = new Int16Array(Z).fill(-1)
const known = new Uint8Array(size), plateColor = new Float32Array(size * 3), pending = new Map<number, number[][]>(), pendingClass = new Map<number, number[]>()
for (let k = 0; k < Z; k++) {
  const a = zPoints[k], r = rIndex[a], pieces: Piece[] = [], segValues: number[][] = []
  let open: Piece | undefined
  for (let t = 0; t < T; t++) {
    if (!seen[r * T + t]) { open = undefined; continue }
    if (!open || split[k * T + t]) { open = { from: t, to: t, frames: 0, seg: 0, sam: 0, strict: 0, color: [0, 0, 0] }; pieces.push(open); segValues.push([]) }
    open.to = t; open.frames++; open.sam += Q[r * T + t] & 1; open.strict! += Q[r * T + t] >> 1; segValues[segValues.length - 1].push(S[r * T + t] / 255)
    for (let c = 0; c < 3; c++) open.color[c] += zColor[(k * T + t) * 3 + c]
  }
  pieces.forEach((piece, i) => { piece.sam /= piece.frames; piece.strict! /= piece.frames; piece.seg = quantile(segValues[i], segQ); piece.color = piece.color.map(v => v / piece.frames) as [number, number, number] })
  const classes = colourClasses(pieces, tolerance)
  zPieces.push(pieces); zClasses.push(classes)
  if (debug.has(a)) console.log(`point ${a % AW},${Math.floor(a / AW)}: ${pieces.map(p => `${p.from}-${p.to} seg ${p.seg.toFixed(2)} sam ${p.sam.toFixed(2)} rgb ${p.color.map(v => v.toFixed(0)).join(',')}`).join(' | ')}\n  classes ${classes.map(c => `[${c.color.map(v => v.toFixed(0)).join(',')}] n ${c.frames} seg ${c.seg.toFixed(2)} sam ${c.sam.toFixed(2)} ${agreement(c.seg, c.sam, segVote, samVote)}`).join(' | ')}`)
  if (decide === 'vote') { zPlate[k] = plateClass(classes, rule, vote, weight); continue }
  const kinds = classes.map(c => agreement(c.seg, c.sam, segVote, samVote, c.strict))
  let plate = -1
  kinds.forEach((kind, i) => { if (kind === 'plate' && (plate < 0 || combineVotes(classes[i].seg, classes[i].sam, 'mean') < combineVotes(classes[plate].seg, classes[plate].sam, 'mean'))) plate = i })
  if (plate >= 0) {
    zPlate[k] = plate; known[a] = 1; plateColor.set(classes[plate].color, a * 3)
    // LOWS=plate: every other class both priors call plate is plate too (a faint shadow, a lighting step), not a drawing.
    if (lows === 'plate') kinds.forEach((kind, i) => { if (kind === 'plate' && i !== plate) alsoPlate.set(k, [...(alsoPlate.get(k) ?? []), i]) })
    continue
  }
  const disputed = kinds.map((kind, i) => (kind === 'split' && mayTake(classes[i]) ? i : -1)).filter(i => i >= 0)
  if (disputed.length) { pending.set(a, disputed.map(i => classes[i].color)); pendingClass.set(a, disputed) }
}
// Points that never change show one thing over the shot: their votes over every frame they show in.
const still = new Uint8Array(size), anyVote = new Uint8Array(size), stillSeg = new Float32Array(R).fill(Number.NaN)
for (let r = 0; r < R; r++) {
  const values: number[] = [], a = rPoints[r]
  let sam = 0, strict = 0
  for (let t = 0; t < T; t++) if (seen[r * T + t]) { values.push(S[r * T + t] / 255); sam += Q[r * T + t] & 1; strict += Q[r * T + t] >> 1 }
  if (!values.length) continue
  const segShot = quantile(values, segQ), samShot = sam / values.length
  stillSeg[r] = segShot
  if (decide === 'vote') { const v = combineVotes(segShot, samShot, rule, weight) >= stillVote ? 1 : 0; anyVote[a] = v; if (zIndex[a] < 0) still[a] = v; continue }
  const kind = agreement(segShot, samShot, segVote, samVote, strict / values.length)
  anyVote[a] = Number(kind !== 'plate')
  if (zIndex[a] >= 0) continue
  if (kind === 'drawing') still[a] = 1
  else if (kind === 'plate') { known[a] = 1; for (let c = 0; c < 3; c++) plateColor[a * 3 + c] = rColor[r * 3 + c] / values.length }
  else { still[a] = 1; if (mayTake({ seg: segShot, sam: samShot })) { pending.set(a, [[0, 1, 2].map(c => rColor[r * 3 + c] / values.length)]); pendingClass.set(a, [-1]) } }
}
// VETO_PROP=1: after VOTE_WITH, a pixel this method made plate by propagation stays plate whatever the others say.
const propagated = new Uint8Array(size), vetoPropagated = process.env.VETO_PROP === '1'
if (decide !== 'vote') {
  const chosen = propagatePlate(AW, AH, known, plateColor, a => pending.get(a) ?? [], propTolerance, propReach)
  let resolved = 0
  for (const [a, list] of pendingClass) {
    const c = chosen[a]
    if (c < 0) continue
    resolved++
    const k = zIndex[a]
    propagated[a] = 1
    if (k < 0) still[a] = 0; else zPlate[k] = list[c]
  }
  log(`${pending.size} points with disputed classes and no agreed plate, ${resolved} of them given a plate by propagation`)
}
const zLabel = new Uint8Array(Z * T), zEver = new Uint8Array(Z)
for (let k = 0; k < Z; k++) {
  const plate = zPlate[k], members = plate >= 0 ? new Set(zClasses[k][plate].members) : new Set<number>()
  for (const i of alsoPlate.get(k) ?? []) for (const m of zClasses[k][i].members) members.add(m)
  zPieces[k].forEach((piece, i) => { if (!members.has(i)) { zLabel.fill(1, k * T + piece.from, k * T + piece.to + 1); zEver[k] = 1 } })
}
const changingFigure = new Uint8Array(size), everDrawing = new Uint8Array(size)
for (let k = 0; k < Z; k++) if (zEver[k]) changingFigure[zPoints[k]] = 1
for (let a = 0; a < size; a++) everDrawing[a] = still[a] | changingFigure[a]
const groups = componentLabels(everDrawing, AW, AH), held = new Float64Array(groups.areas.length)
for (let a = 0; a < size; a++) if (changingFigure[a]) held[groups.labels[a]]++
const keep = Uint8Array.from(held, (v, g) => Number(g > 0 && v >= minChanging))
log(`groups ${groups.areas.length - 1}, kept ${keep.reduce((s, v) => s + v, 0)}`)

// The scenery behind, for the carve and the edge step: the plate colour of the points both priors call plate that lie
// over PLATE_CLEAR px from any point ever called drawing, filled outward to every point from the nearest one.
// VOTE_WITH (comma list of candidate dirs): the frame masks are the majority of those and this method's. HOLES (0 = off,
// else px): blends inside the mask's holes up to that area join (src/pixel-ensemble.ts holeBlends), up to HOLE_REACH
// (3) px in, with the edge step's other knobs.
const voteWith = (process.env.VOTE_WITH ?? '').split(',').filter(Boolean), holes = env('HOLES', 0), holeReach = env('HOLE_REACH', 3)
const plateClear = env('PLATE_CLEAR', 2), carve = env('CARVE', 0)
const plateFill = new Float32Array(size * 3).fill(Number.NaN)
if (carve > 0 || ramp.reach > 0 || holes > 0) {
  await initOpenCV()
  const everNear = dilateMask(everDrawing, AW, AH, plateClear), certain = new Uint8Array(size)
  for (let a = 0; a < size; a++) if (known[a] && !everNear[a]) { certain[a] = 1; plateFill.set(plateColor.subarray(a * 3, a * 3 + 3), a * 3) }
  fillUnknown(plateFill, certain, AW, AH, 3)
}
// FRAMED=1: the framed step, with the segmenter's vote and, FRAMED_PLATE=1, each pixel's world point's agreed plate
// colour. FRAMED_VOTE_FROM: 'piece' (default) takes a pixel's vote from its world point's timeline, the segmenter's median
// over the stretch between changes that holds this frame (over the whole shot for a point that never changes), so a
// frame where the network misreads a figure (cut by the frame's edge, say) does not decide; 'frame' takes this frame's
// value. PIECE_VOTE_DUMP writes the piece vote a frame (one byte a pixel, 255 where none).
const framed = process.env.FRAMED === '1', framedPlate = process.env.FRAMED_PLATE !== '0', preDir = process.env.PRE_DIR
const voteFrom = process.env.FRAMED_VOTE_FROM ?? 'piece', voteDump = process.env.PIECE_VOTE_DUMP
if (voteDump) mkdirSync(voteDump, { recursive: true })
/** The segmenter's vote at world point `a` on frame `t` from its timeline (see FRAMED_VOTE_FROM), NaN where unseen. */
const pieceVote = (a: number, t: number) => {
  const r = rIndex[a]
  if (r < 0 || !seen[r * T + t]) return Number.NaN
  const k = zIndex[a]
  if (k < 0) return stillSeg[r]
  for (const piece of zPieces[k]) if (piece.from <= t && t <= piece.to) return piece.seg
  return Number.NaN
}
const framedOptions = {
  palette: { clear: env('FRAMED_CLEAR', framedDefaults.palette.clear), radius: env('FRAMED_RADIUS', framedDefaults.palette.radius), rank: env('FRAMED_RANK', framedDefaults.palette.rank), tolerance: env('FRAMED_TOL', framedDefaults.palette.tolerance) },
  plateTolerance: env('FRAMED_PLATE_TOL', framedDefaults.plateTolerance), vote: env('FRAMED_VOTE', framedDefaults.vote), plateVote: env('FRAMED_PLATE_VOTE', env('FRAMED_VOTE', framedDefaults.plateVote)), minSeen: env('FRAMED_MIN_SEEN', framedDefaults.minSeen), open: env('FRAMED_OPEN', framedDefaults.open),
}
if (preDir) mkdirSync(preDir, { recursive: true })
if (process.env.PLATE_DUMP) {
  const dump = new Float32Array(size * 3).fill(Number.NaN)
  for (let a = 0; a < size; a++) if (known[a]) dump.set(plateColor.subarray(a * 3, a * 3 + 3), a * 3)
  writeFileSync(process.env.PLATE_DUMP, dump)
}
let total = 0, freedTotal = 0
for (let t = first; t <= last; t++) {
  const o = frameOffset(camera, atlas, t)
  let mask: Uint8Array = new Uint8Array(W * H)
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const u = x + o.x, v = y + o.y
    if (u < 0 || v < 0 || u >= AW || v >= AH) continue
    const a = v * AW + u
    if (!keep[groups.labels[a]]) continue
    const k = zIndex[a], r = rIndex[a]
    mask[y * W + x] = k < 0 ? still[a] : seen[r * T + t] ? zLabel[k * T + t] : anyVote[a]
  }
  const rgba = readFileSync(`${ref}/labeler-cache/f${t}.rgba`), behind = new Float32Array(W * H * 3).fill(Number.NaN)
  if (carve > 0 || ramp.reach > 0 || holes > 0) for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const u = x + o.x, v = y + o.y
    if (u >= 0 && v >= 0 && u < AW && v < AH && rIndex[v * AW + u] >= 0) behind.set(plateFill.subarray((v * AW + u) * 3, (v * AW + u) * 3 + 3), (y * W + x) * 3)
  }
  if (voteWith.length) {
    // VOTE_WITH: the majority of these masks and this method's (at least two of three).
    const others = voteWith.map(d => readFileSync(`${d}/f${t}.mask.bin`))
    const own = mask
    mask = Uint8Array.from(mask, (v, p) => { let n = v ? 1 : 0; for (const m of others) if (m[p]) n++; return Number(2 * n > others.length + 1) })
    if (vetoPropagated) for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const p = y * W + x, u = x + o.x, v = y + o.y
      if (!mask[p] || own[p] || u < 0 || v < 0 || u >= AW || v >= AH || !propagated[v * AW + u]) continue
      mask[p] = 0
    }
  }
  if (carve > 0) mask = carvePlate(mask, rgba, behind, carve)
  if (speck > 0) mask = dropSpecks(mask, W, H, speck)
  if (ramp.reach > 0) mask = rampGrow(mask, rgba, W, H, ramp, process.env.RAMP_BEHIND === '0' ? undefined : behind)
  if (holes > 0) mask = holeBlends(mask, rgba, W, H, { ...ramp, reach: holeReach }, behind, holes)
  if (preDir) writeFileSync(`${preDir}/f${t}.mask.bin`, mask)
  if (framed || voteDump) {
    const vote = new Float32Array(W * H).fill(Number.NaN)
    if (voteFrom === 'frame') {
      const sum = new Float32Array(W * H), count = new Uint8Array(W * H)
      for (const d of segDirs) {
        if (!existsSync(`${d}/f${t}.mean.bin`)) continue
        const s = readFileSync(`${d}/f${t}.mean.bin`), e = readFileSync(`${d}/f${t}.seen.bin`)
        for (let p = 0; p < W * H; p++) if (e[p]) { sum[p] += s[p]; count[p]++ }
      }
      for (let p = 0; p < W * H; p++) if (count[p]) vote[p] = sum[p] / count[p] / 255
    } else for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const u = x + o.x, v = y + o.y
      if (u >= 0 && v >= 0 && u < AW && v < AH) vote[y * W + x] = pieceVote(v * AW + u, t)
    }
    if (voteDump) writeFileSync(`${voteDump}/f${t}.bin`, Uint8Array.from(vote, v => (Number.isNaN(v) ? 255 : Math.round(v * 254))))
    let plate: Float32Array | undefined
    if (framedPlate) {
      plate = new Float32Array(W * H * 3).fill(Number.NaN)
      for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
        const u = x + o.x, v = y + o.y, a = v * AW + u
        if (u >= 0 && v >= 0 && u < AW && v < AH && known[a]) plate.set(plateColor.subarray(a * 3, a * 3 + 3), (y * W + x) * 3)
      }
    }
    if (framed) {
      const result = freeFramed(mask, rgba, W, H, vote, framedOptions, plate)
      mask = result.mask; freedTotal += result.freed
    }
  }
  for (const v of mask) total += v
  writeFileSync(`${outDir}/f${t}.mask.bin`, mask)
}
const knobs = { segDirs, samRun, support, objects, erosion, framed, framedPlate, voteFrom, framedOptions, freedTotal, kept, dropped, samThresh, samStrict, segQ, decide, segVote, samVote, propTolerance, propReach, propKind, lows, rule, weight, vote, stillVote, tolerance, minChanging, speck, ramp, rampBehind: process.env.RAMP_BEHIND !== '0', carve, plateClear, voteWith, vetoPropagated, holes, holeReach, first, last, command: process.argv.slice(1).join(' ') }
writeFileSync(`${outDir}/knobs.json`, JSON.stringify(knobs, null, 1))
log(`wrote ${last - first + 1} masks to ${outDir}, ${total} animated pixels`)
