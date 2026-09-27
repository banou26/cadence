import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { frameOffset, type CameraPath, type WorldAtlas } from '../../src/pixel-drawings.ts'
import { outsideRings, paletteDefaults, sceneryColoured } from '../../src/pixel-ensemble.ts'
import { decideDefaults, decideRegion, evidenceDefaults, freeRegions, inkDefaults, inkMap, lineRegions, plateDefaults, plateSample, regionDefaults, regionEvidence, rimDefaults, worldPlate, type Decision } from '../../src/pixel-lineart.ts'

// Usage: node --import tsx tests/reference/lineart-framed.ts <out dir> [first] [last]
// The framed background of market-pan's animated masks, decided by the drawing's structure (src/pixel-lineart.ts). Reads
// the masks of IN_DIR (framed/v/v20), the frames, the camera and the segmenter's timeline vote a frame (VOTE_DIR,
// framed/v/pvote: one byte a pixel, value / 254, 255 where unseen, written by tests/reference/ensemble-layer.ts
// PIECE_VOTE_DUMP from the segmenter's soft maps). No label or reference is read. Only removes mask pixels.
// - The world plate (src/pixel-lineart.ts plateSample, worldPlate): every world point of the segmenter's boxes
//   (novel/seg/roi.json) gets the median colour over the frames where IN_DIR's mask grown by PLATE_CLEAR (2) px leaves it
//   and the frame shows, within AGREE (12) codes, the colour both object priors agree is the point's plate (AGREED_PLATE,
//   framed/v/plate.f32: ensemble-layer.ts PLATE_DUMP from the run that v20 comes from, three floats an atlas point, NaN
//   where the priors agree on none), when there are at least PLATE_FRAMES (3) of them. AGREE=Infinity is the earlier
//   rule, v20's mask alone. A frame's pixel then has its world point's plate colour, or none. PLATE_OUT=<file> writes the
//   plate (three floats an atlas point, NaN where none) for the matting driver.
// - Per frame: the ink map (INK_RADIUS, INK_THRESHOLD), regions over the mask grown by REACH (40) px (STEP, SPREAD, BALL), each
//   region's evidence (MATCH, MISMATCH, OPEN_CLEAR; the scenery colour test of src/pixel-ensemble.ts at its defaults) and decision
//   (CUES, a comma list of world, continuity, palette; MIN_INSIDE, PROTECT_KNOWN, MIN_KNOWN, DRAWN, WORLD_SHARE, WORLD_VOTE,
//   CONT_SHARE, MIN_OUTSIDE, CONT_VOTE, PALETTE_MIN, PALETTE_SHARE, PALETTE_VOTE), then the rim test (RIM_WINDOW, RIM_TOL).
// FRAMES=<list> processes only those frames of the range (knobs.json lists the frames written). DUMP=<frames> writes, for those frames, each decided region's evidence as JSON lines (<out>/regions-f<t>.jsonl) and the
// region labels (<out>/labels-f<t>.i32).
const ref = 'work/reference/market-pan', W = 1920, H = 1080
const env = (key: string, fallback: number) => Number(process.env[key] ?? fallback)
const [outDir, firstText = '0', lastText = '116'] = process.argv.slice(2)
if (!outDir) { console.error('usage: lineart-framed.ts <out dir> [first] [last]'); process.exit(1) }
const first = Number(firstText), last = Number(lastText)
const inDir = process.env.IN_DIR ?? `${ref}/framed/v/v20`, voteDir = process.env.VOTE_DIR ?? `${ref}/framed/v/pvote`
const clock = performance.now(), log = (...text: unknown[]) => console.log(`[${((performance.now() - clock) / 1000).toFixed(1)} s]`, ...text)
mkdirSync(outDir, { recursive: true })
const saved = JSON.parse(readFileSync(`${ref}/camera/camera.json`, 'utf8')), atlas: WorldAtlas = JSON.parse(readFileSync(`${ref}/camera/atlas.json`, 'utf8'))
const camera: CameraPath = { width: W, height: H, positions: saved.positions }
const AW = atlas.width, AH = atlas.height, T = camera.positions.length
const boxes: { x: number; y: number; width: number; height: number }[] = JSON.parse(readFileSync(`${ref}/novel/seg/roi.json`, 'utf8')).boxes
const rIndex = new Int32Array(AW * AH).fill(-1), rPoints: number[] = []
for (const b of boxes) for (let y = b.y; y < b.y + b.height; y++) for (let x = b.x; x < b.x + b.width; x++) { const a = y * AW + x; if (rIndex[a] < 0) { rIndex[a] = rPoints.length; rPoints.push(a) } }
const R = rPoints.length
const readMask = (t: number) => readFileSync(`${inDir}/f${t}.mask.bin`)
const readFrame = (t: number) => readFileSync(`${ref}/labeler-cache/f${t}.rgba`)

// The world plate (src/pixel-lineart.ts plateSample, worldPlate): per world point of the boxes, the median of the frames
// where the input mask leaves it and the frame shows the colour both priors agree is its plate.
const plateOptions = { clear: env('PLATE_CLEAR', plateDefaults.clear), frames: env('PLATE_FRAMES', plateDefaults.frames), agree: env('AGREE', plateDefaults.agree) }
const agreedFile = process.env.AGREED_PLATE ?? `${ref}/framed/v/plate.f32`, agreedBytes = readFileSync(agreedFile)
const agreed = new Float32Array(agreedBytes.buffer, agreedBytes.byteOffset, agreedBytes.byteLength / 4)
const samples = new Uint8Array(R * T * 3), admitted = new Uint8Array(R * T)
for (let t = 0; t < T; t++) {
  const ring = outsideRings(readMask(t), W, H, plateOptions.clear), rgba = readFrame(t), o = frameOffset(camera, atlas, t)
  for (let r = 0; r < R; r++) {
    const a = rPoints[r], x = (a % AW) - o.x, y = Math.floor(a / AW) - o.y
    if (x < 0 || y < 0 || x >= W || y >= H) continue
    const p = y * W + x
    if (!plateSample(ring, rgba, p, agreed, a * 3, plateOptions)) continue
    admitted[r * T + t] = 1
    for (let c = 0; c < 3; c++) samples[(r * T + t) * 3 + c] = rgba[p * 4 + c]
  }
}
const plateWorld = worldPlate(samples, admitted, R, T, plateOptions.frames)
let platePoints = 0
for (let r = 0; r < R; r++) if (!Number.isNaN(plateWorld[r * 3])) platePoints++
log(`world plate: ${platePoints} of ${R} box points with ${plateOptions.frames} or more admitted frames (agree ${plateOptions.agree})`)
if (process.env.PLATE_OUT) {
  const atlasPlate = new Float32Array(AW * AH * 3).fill(Number.NaN)
  for (let r = 0; r < R; r++) atlasPlate.set(plateWorld.subarray(r * 3, r * 3 + 3), rPoints[r] * 3)
  writeFileSync(process.env.PLATE_OUT, atlasPlate)
}

const ink = { radius: env('INK_RADIUS', inkDefaults.radius), threshold: env('INK_THRESHOLD', inkDefaults.threshold) }
const regions = { step: env('STEP', regionDefaults.step), spread: env('SPREAD', regionDefaults.spread), ball: env('BALL', regionDefaults.ball) }, reach = env('REACH', 40)
const evidence = { match: env('MATCH', evidenceDefaults.match), mismatch: env('MISMATCH', evidenceDefaults.mismatch), clear: env('OPEN_CLEAR', evidenceDefaults.clear) }
const decide = {
  minInside: env('MIN_INSIDE', decideDefaults.minInside), protectKnown: env('PROTECT_KNOWN', decideDefaults.protectKnown), minKnown: env('MIN_KNOWN', decideDefaults.minKnown), drawnShare: env('DRAWN', decideDefaults.drawnShare),
  worldShare: env('WORLD_SHARE', decideDefaults.worldShare), worldVote: env('WORLD_VOTE', decideDefaults.worldVote),
  continuityShare: env('CONT_SHARE', decideDefaults.continuityShare), minOutside: env('MIN_OUTSIDE', decideDefaults.minOutside), continuityVote: env('CONT_VOTE', decideDefaults.continuityVote),
  paletteMin: env('PALETTE_MIN', decideDefaults.paletteMin), paletteShare: env('PALETTE_SHARE', decideDefaults.paletteShare), paletteVote: env('PALETTE_VOTE', decideDefaults.paletteVote),
  cues: (process.env.CUES ?? decideDefaults.cues.join(',')).split(',').filter(Boolean) as Decision[],
}
const rim = { window: env('RIM_WINDOW', rimDefaults.window), tolerance: env('RIM_TOL', rimDefaults.tolerance) }
const dump = new Set((process.env.DUMP ?? '').split(',').filter(Boolean).map(Number))
const totals: Record<Decision, number> = { keep: 0, world: 0, continuity: 0, palette: 0 }
const only = (process.env.FRAMES ?? '').split(',').filter(Boolean).map(Number)
const written: number[] = []
for (let t = first; t <= last; t++) {
  if (only.length && !only.includes(t)) continue
  written.push(t)
  const mask = readMask(t), rgba = readFrame(t), o = frameOffset(camera, atlas, t)
  const plate = new Float32Array(W * H * 3).fill(Number.NaN), vote = new Float32Array(W * H).fill(Number.NaN)
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const u = x + o.x, v = y + o.y
    if (u < 0 || v < 0 || u >= AW || v >= AH) continue
    const r = rIndex[v * AW + u]
    if (r >= 0 && !Number.isNaN(plateWorld[r * 3])) plate.set(plateWorld.subarray(r * 3, r * 3 + 3), (y * W + x) * 3)
  }
  if (existsSync(`${voteDir}/f${t}.bin`)) { const b = readFileSync(`${voteDir}/f${t}.bin`); for (let p = 0; p < W * H; p++) if (b[p] !== 255) vote[p] = b[p] / 254 }
  const active = Uint8Array.from(outsideRings(mask, W, H, reach), v => Number(v <= reach))
  const lines = inkMap(rgba, W, H, ink), { labels, count } = lineRegions(rgba, lines, W, H, regions, active)
  const scenic = sceneryColoured(mask, rgba, W, H, paletteDefaults)
  const found = regionEvidence(labels, count, mask, rgba, W, H, plate, vote, scenic, evidence)
  const decisions = found.map(e => decideRegion(e, decide))
  decisions[0] = 'keep'
  const result = freeRegions(mask, labels, decisions, rgba, W, H, rim)
  for (const k of Object.keys(totals) as Decision[]) totals[k] += result.freed[k]
  writeFileSync(`${outDir}/f${t}.mask.bin`, result.mask)
  if (dump.has(t)) {
    const rows: string[] = []
    const box = new Map<number, number[]>()
    for (let p = 0; p < W * H; p++) {
      const l = labels[p]
      if (!l || found[l].inside < decide.minInside) continue
      const x = p % W, y = (p - x) / W, b = box.get(l)
      if (!b) box.set(l, [x, y, x, y]); else { b[0] = Math.min(b[0], x); b[1] = Math.min(b[1], y); b[2] = Math.max(b[2], x); b[3] = Math.max(b[3], y) }
    }
    for (const [l, b] of box) rows.push(JSON.stringify({ l, box: b, decision: decisions[l], ...found[l] }))
    writeFileSync(`${outDir}/regions-f${t}.jsonl`, rows.join('\n'))
    writeFileSync(`${outDir}/labels-f${t}.i32`, labels)
  }
  if (t % 10 === 0 || dump.has(t)) log(`frame ${t}: ${count} regions, freed world ${result.freed.world}, continuity ${result.freed.continuity}, palette ${result.freed.palette}`)
}
writeFileSync(`${outDir}/knobs.json`, JSON.stringify({ inDir, voteDir, agreedFile, plate: plateOptions, platePoints, ink, regions, reach, evidence, decide, rim, freed: totals, frames: written, command: process.argv.slice(1).join(' ') }, null, 1))
log(`wrote ${written.length} masks (frames ${written.length ? `${written[0]} to ${written[written.length - 1]}` : 'none'}) to ${outDir}, freed world ${totals.world}, continuity ${totals.continuity}, palette ${totals.palette}`)
