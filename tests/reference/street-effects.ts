// Usage: node --import tsx tests/reference/street-effects.ts solve <run folder> <masks dir> <name>
//        node --import tsx tests/reference/street-effects.ts score <run folder> <effects run folder> <name>
//        node --import tsx tests/reference/street-effects.ts flat <run folder> <masks dir> <name>
//        node --import tsx tests/reference/street-effects.ts view <run folder> <t> <x> <y> <w> <h> [slide frames]
// street-busy's light effects (the fire trail of frames 0 to 24, the fireball's halo of 89 to 99, the staff crystal's
// glow) and the pale translucent patches the same tests find (the veil over the bear of 49 to 69, patches by the archer
// at 28, 31 to 33 and 46 to 48, over the forest above the staff at 72, a faint light right of the staff crystal at 88) as
// semi-transparent layers over the sliding backdrop (src/pixel-effects.ts). Effects over drawings (the green glow of 0 to 12, the fireball's body) stay
// opaque: the backdrop is not what lies under them.
// solve: per frame (ONLY picks), from frame t, the run's backdrop (backdrop.png and backdrop.json, drift added; its alpha
//   says where a frame showed it) and mask t alone: blend fits over 7 px windows every 3 px of the layer over a known
//   backdrop, the windows that show a light effect (glowWindows), the blend they agree with (blendVotes), the effect's
//   colour held smooth across them (effectFields) and each pixel's alpha (solveGlow, its show-through rule included).
//   Writes work/reference/street-busy/effects/<name>/f<t>.effect.bin (int32 count, int32 pixel indices, then 16-bit
//   straight BGRA per pixel, the layout of street-extract.ts's layer PNGs) for street-extract.ts extract EFFECTS=<that
//   dir>, and stats.txt (per frame windows, votes, median per channel slopes, decided pixels). VIEW=<t,...> with
//   BOX=x,y,w,h writes pictures: the frame, the solved alpha (grey, glow windows red) and the frame rebuilt over the
//   backdrop SLIDE (4) frames on. Knobs: SIGMA, TEXTURE, RMS, BRIGHTER, GROUP, FROM, RESIDUAL, WEIGHT, VISIBLE, FOLLOW,
//   and SWEEP=0 to leave out the swept window (the show-through rule read over one backdrop step where the backdrop round
//   a pixel is flat, and pixels kept opaque where the plate does not know the backdrop within that step; the step is the
//   plate path's from t - 1 to t, from 0 to 1 at frame 0).
// score: the owner's test (street-extract.ts interp: frame t predicted from layer t - 1 held over the backdrop moved to t,
//   redrawn pixels and 4 px round them and the outer 2 px left out) on both runs, over every scored pixel and over the
//   effect pixels only (those the effects of t - 1 decided), tune and held out pairs apart. The whole frame rows must equal
//   each run's interp.txt, which checks this copy of the test.
// flat: a check independent of the solve's own rule, for decided pixels alpha over cannot produce: under alpha over the
//   frame's local texture is (1 - alpha) times the backdrop's, so a decided pixel where (1 - alpha) times the backdrop's
//   5x5 luma spread (every neighbour) is over 8 codes while the frame's is under 0.35 of that is a flat drawing. Controls:
//   the rule on pure backdrop (outside the mask, plate known, alpha 0) must stay near 0, and on undecided mask pixels
//   over textured backdrop read as alpha 0 (opaque drawings) it must fire. Writes effects/<name>/flat.txt.
// view: a crop of the run's layer t over magenta, and of the layer held over the backdrop slid by k frames (default 4),
//   so what a glow carries shows.
import { mkdirSync, readFileSync, writeFileSync, existsSync } from 'node:fs'
import { BORDER_REPLICATE, CV_32FC3, CV_8UC1, IMREAD_UNCHANGED, INTER_CUBIC, MORPH_ELLIPSE, Mat, WARP_INVERSE_MAP, decodeImage, dilate, getStructuringElement, initOpenCV, matFromArray, warpAffine } from '@banou/opencv-wasm'
import { blendVotes, blendWindows, effectFields, glowWindows, solveGlow } from '../../src/pixel-effects.ts'
import { redrawnPixels } from '../../src/pixel-street.ts'
import { HELD_OUT, HELD_PAIRS, H, N, TUNE, W, frameList, readBgr, streetDir, writeRgb } from './street-common.ts'

await initOpenCV()
const [stage, a1, a2, a3, ...rest] = process.argv.slice(2)
const pictures = '/home/banou/.claude/jobs/db5d2481/tmp/glow'
mkdirSync(pictures, { recursive: true })
type Drift = { cell: number; columns: number; rows: number; frames: number[][] }
type Backdrop = { atlas: { x: number; y: number; width: number; height: number }; path: { dx: number; dy: number }[]; drift: Drift }

// The backdrop as street-extract.ts renders it: the atlas moved with OpenCV's cubic, the drift field added.
const shifted = (image: Float32Array, w: number, h: number, sx: number, sy: number) => {
  using m = matFromArray(h, w, CV_32FC3, image), r = new Mat(), tr = matFromArray(2, 3, 6, [1, 0, sx, 0, 1, sy])
  warpAffine(m, r, tr, { width: W, height: H }, INTER_CUBIC | WARP_INVERSE_MAP, BORDER_REPLICATE)
  return r.data32F.slice()
}
const driftField = (drift: Drift, t: number) => {
  const out = new Float32Array(N * 3), { cell, columns: CX, rows: CY } = drift, d = drift.frames[t]
  for (let y = 0; y < H; y++) {
    const gy = Math.max(0, Math.min(CY - 1.001, (y + .5) / cell - .5)), iy = Math.floor(gy), fy = gy - iy
    for (let x = 0; x < W; x++) {
      const gx = Math.max(0, Math.min(CX - 1.001, (x + .5) / cell - .5)), ix = Math.floor(gx), fx = gx - ix
      const k00 = (iy * CX + ix) * 3, k10 = k00 + 3, k01 = k00 + CX * 3, k11 = k01 + 3, o = (y * W + x) * 3
      for (let c = 0; c < 3; c++) out[o + c] = (1 - fy) * ((1 - fx) * d[k00 + c] + fx * d[k10 + c]) + fy * ((1 - fx) * d[k01 + c] + fx * d[k11 + c])
    }
  }
  return out
}
const readLayer = (file: string) => {
  using decoded = decodeImage(new Uint8Array(readFileSync(file)), IMREAD_UNCHANGED)
  const s = decoded.data16U, n = decoded.cols * decoded.rows, color = new Float32Array(n * 3), alpha = new Float32Array(n)
  for (let p = 0; p < n; p++) { for (let c = 0; c < 3; c++) color[p * 3 + c] = s[p * 4 + c] / 257; alpha[p] = s[p * 4 + 3] / 65535 }
  return { color, alpha }
}
const loadRun = (dir: string) => {
  const info: Backdrop = JSON.parse(readFileSync(`${dir}/backdrop.json`, 'utf8')), image = readLayer(`${dir}/backdrop.png`)
  const at = (t: number) => {
    const sx = -(info.atlas.x + info.path[t].dx), sy = -(info.atlas.y + info.path[t].dy), b = shifted(image.color, info.atlas.width, info.atlas.height, sx, sy), d = driftField(info.drift, t)
    for (let k = 0; k < b.length; k++) b[k] += d[k]
    return b
  }
  const knownAt = (t: number) => {
    const k3 = shifted(Float32Array.from({ length: image.alpha.length * 3 }, (_, k) => image.alpha[k / 3 | 0]), info.atlas.width, info.atlas.height, -(info.atlas.x + info.path[t].dx), -(info.atlas.y + info.path[t].dy))
    return Uint8Array.from({ length: N }, (_, p) => Number(k3[p * 3] >= .99))
  }
  return { info, at, knownAt }
}
const box = () => (process.env.BOX ?? `0,0,${W},${H}`).split(',').map(Number)
/** A crop of an RGB-ordered image builder: `pixel(p)` gives [r, g, b] for frame pixel p. */
const crop = (x0: number, y0: number, w: number, h: number, pixel: (p: number) => number[]) => {
  const out = new Uint8Array(w * h * 3)
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const v = pixel((y0 + y) * W + x0 + x); for (let c = 0; c < 3; c++) out[(y * w + x) * 3 + c] = Math.max(0, Math.min(255, Math.round(v[c]))) }
  return out
}
const side = (w: number, h: number, panels: Uint8Array[]) => {
  const out = new Uint8Array(w * panels.length * h * 3)
  panels.forEach((panel, k) => { for (let y = 0; y < h; y++) out.set(panel.subarray(y * w * 3, (y + 1) * w * 3), (y * w * panels.length + k * w) * 3) })
  return out
}
const bgr = (image: Float32Array, p: number) => [image[p * 3 + 2], image[p * 3 + 1], image[p * 3]]

if (stage === 'solve') {
  const run = loadRun(a1), masks = a2, out = `${streetDir}/effects/${a3}`, views = new Set((process.env.VIEW ?? '').split(',').filter(Boolean).map(Number))
  mkdirSync(out, { recursive: true })
  const size = 7, stride = 3, sigma = Number(process.env.SIGMA ?? 24), lines: string[] = []
  const glow = { texture: Number(process.env.TEXTURE ?? 36), rms: Number(process.env.RMS ?? 4), brighter: Number(process.env.BRIGHTER ?? 6), group: Number(process.env.GROUP ?? 12) }
  const solve = { from: (process.env.FROM ?? 'colour') as 'colour' | 'strength', residual: Number(process.env.RESIDUAL ?? 6), weight: Number(process.env.WEIGHT ?? .05), visible: Number(process.env.VISIBLE ?? 4), follow: Number(process.env.FOLLOW ?? .5), sweep: process.env.SWEEP !== '0' }
  const totals = { over: 0, add: 0, screen: 0, tie: 0 }
  for (const t of frameList()) {
    const frame = readBgr(t), behind = run.at(t), known = run.knownAt(t), mask = readFileSync(`${masks}/f${t}.mask.bin`)
    const use = Uint8Array.from({ length: N }, (_, p) => mask[p] & known[p])
    const { windows, columns, rows } = blendWindows(frame, behind, use, W, H, { size, stride })
    const keep = glowWindows(windows, columns, rows, glow), votes = blendVotes(windows, keep)
    const field = effectFields(windows, keep, columns, rows, W, H, stride, size, sigma), step = run.info.path[Math.max(1, t)], before = run.info.path[Math.max(1, t) - 1]
    const solved = solveGlow(frame, behind, field, use, W, { ...solve, slide: solve.sweep ? { x: step.dx - before.dx, y: step.dy - before.dy } : undefined, known })
    const index: number[] = []
    for (let p = 0; p < N; p++) if (solved.decided[p]) index.push(p)
    const packed = new Uint16Array(index.length * 4)
    index.forEach((p, k) => { for (let c = 0; c < 3; c++) packed[k * 4 + c] = Math.round(solved.colour[p * 3 + c] * 257); packed[k * 4 + 3] = Math.round(solved.alpha[p] * 65535) })
    writeFileSync(`${out}/f${t}.effect.bin`, Buffer.concat([Buffer.from(Int32Array.of(index.length).buffer), Buffer.from(Int32Array.from(index).buffer), Buffer.from(packed.buffer)]))
    let kept = 0, alphaSum = 0
    for (let k = 0; k < keep.length; k++) kept += keep[k]
    for (const p of index) alphaSum += solved.alpha[p]
    for (const k of ['over', 'add', 'screen', 'tie'] as const) totals[k] += votes[k]
    lines.push(`f${t}: windows ${windows.length}, glow ${kept}; votes over ${votes.over} add ${votes.add} screen ${votes.screen} tie ${votes.tie}; median slopes b g r ${votes.slopes.map(v => v.toFixed(3)).join(' ')}; decided ${index.length} px, mean alpha ${(alphaSum / Math.max(1, index.length)).toFixed(3)}`)
    console.log(lines.at(-1))
    if (views.has(t)) {
      const [x0, y0, w, h] = box(), slide = Number(process.env.SLIDE ?? 4), later = run.at(Math.min(99, t + slide)), flagged = new Uint8Array(N)
      windows.forEach((win, k) => { if (keep[k]) flagged[Math.round(win.y) * W + Math.round(win.x)] = 1 })
      const alphaPanel = crop(x0, y0, w, h, p => flagged[p] ? [255, 0, 0] : solved.decided[p] ? [solved.alpha[p] * 255, solved.alpha[p] * 255, solved.alpha[p] * 255] : mask[p] ? [0, 0, 90] : [0, 0, 0])
      // The layer as extract writes it (opaque inside the mask) and with the effect, both held over the backdrop slid on.
      const over = (p: number, withEffect: boolean) => {
        if (!mask[p]) return bgr(later, p)
        const a = withEffect && solved.decided[p] ? solved.alpha[p] : 1, col = withEffect && solved.decided[p] ? bgr(solved.colour, p) : bgr(frame, p), b = bgr(later, p)
        return col.map((v, c) => a * v + (1 - a) * b[c])
      }
      // PANELS picks and orders them (frame, alpha, before, after; all four by default).
      const panels = { frame: () => crop(x0, y0, w, h, p => bgr(frame, p)), alpha: () => alphaPanel, before: () => crop(x0, y0, w, h, p => over(p, false)), after: () => crop(x0, y0, w, h, p => over(p, true)) }
      const chosen = (process.env.PANELS ?? 'frame,alpha,before,after').split(',') as (keyof typeof panels)[]
      await writeRgb(`${pictures}/solve-${a3}-f${t}.png`, w * chosen.length, h, side(w, h, chosen.map(k => panels[k]())))
      console.log(`${pictures}/solve-${a3}-f${t}.png`)
    }
  }
  lines.push(`all: votes over ${totals.over} add ${totals.add} screen ${totals.screen} tie ${totals.tie}`)
  writeFileSync(`${out}/stats.txt`, `${JSON.stringify({ masks, run: a1, size, stride, sigma, glow, solve })}\n${lines.join('\n')}\n`)
}

/** Sparse effect pixels of frame t: indices, 16-bit straight BGRA. */
const readEffect = (dir: string, t: number) => {
  const file = `${dir}/f${t}.effect.bin`
  if (!existsSync(file)) return { index: new Int32Array(0), packed: new Uint16Array(0) }
  const raw = readFileSync(file), count = raw.readInt32LE(0), buffer = raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength)
  return { index: new Int32Array(buffer, 4, count), packed: new Uint16Array(buffer, 4 + 4 * count, 4 * count) }
}

if (stage === 'score') {
  const runs = [a1, a2], loaded = runs.map(loadRun), effects = `${streetDir}/effects/${a3}`, lines: string[] = []
  type Count = { pixels: number; over: number }
  const zero = (): Count => ({ pixels: 0, over: 0 })
  const tallies = runs.map(() => ({ all: { tune: zero(), 'held out': zero(), inside: zero(), outside: zero() }, effect: { tune: zero(), 'held out': zero() } }))
  let effectPixels = 0
  for (const t of process.env.ONLY ? frameList() : HELD_PAIRS) {
    const previous = readBgr(t - 1), frame = readBgr(t), info = loaded[0].info
    const behind = shifted(previous, W, H, -(info.path[t].dx - info.path[t - 1].dx), -(info.path[t].dy - info.path[t - 1].dy))
    const { mask: redraw } = redrawnPixels(previous, frame, behind, W, H)
    using rm = matFromArray(H, W, CV_8UC1, redraw), grown = new Mat(), kernel = getStructuringElement(MORPH_ELLIPSE, { width: 9, height: 9 })
    dilate(rm, grown, kernel)
    const skip = grown.data.slice()
    for (let p = 0; p < N; p++) { const x = p % W, y = p / W | 0; if (x < 2 || y < 2 || x >= W - 2 || y >= H - 2) skip[p] = 1 }
    const effect = new Uint8Array(N)
    for (const p of readEffect(effects, t - 1).index) effect[p] = 1
    const part = TUNE.includes(t) ? 'tune' : HELD_OUT.includes(t) ? 'held out' : null
    const row: string[] = []
    runs.forEach((dir, r) => {
      const b = loaded[r].at(t), { color, alpha } = readLayer(`${dir}/layer/f${t - 1}.png`), here = { all: zero(), effect: zero() }
      for (let p = 0; p < N; p++) {
        if (skip[p]) continue
        let e = 0
        for (let c = 0; c < 3; c++) e = Math.max(e, Math.abs(alpha[p] * color[p * 3 + c] + (1 - alpha[p]) * b[p * 3 + c] - frame[p * 3 + c]))
        const bad = Number(e > 12), where = alpha[p] > 0 ? 'inside' : 'outside'
        here.all.pixels++; here.all.over += bad
        tallies[r].all[where].pixels++; tallies[r].all[where].over += bad
        if (part) { tallies[r].all[part].pixels++; tallies[r].all[part].over += bad }
        if (effect[p]) { here.effect.pixels++; here.effect.over += bad; if (part) { tallies[r].effect[part].pixels++; tallies[r].effect[part].over += bad } }
      }
      if (r === 0) effectPixels += here.effect.pixels
      row.push(`${dir.split('/').at(-1)!.slice(0, 3)}: all ${here.all.over} over 12 of ${here.all.pixels}, effect ${here.effect.over} of ${here.effect.pixels}`)
    })
    lines.push(`${t - 1}->${t} ${row.join(' | ')}`)
    console.log(lines.at(-1))
  }
  const sum = (c: Count, d: Count) => c.over + d.over
  const report = runs.map((dir, r) => {
    const v = tallies[r]
    return `${dir}\n  all scored pixels: inside ${v.all.inside.over} + outside ${v.all.outside.over} = ${v.all.inside.over + v.all.outside.over} over 12 codes (tune ${v.all.tune.over}, held out ${v.all['held out'].over})\n  effect pixels (${effects}, decided at t - 1): ${sum(v.effect.tune, v.effect['held out'])} over 12 of ${v.effect.tune.pixels + v.effect['held out'].pixels} (tune ${v.effect.tune.over} of ${v.effect.tune.pixels}, held out ${v.effect['held out'].over} of ${v.effect['held out'].pixels})`
  }).join('\n')
  writeFileSync(`${effects}/score-${a1.split('/').at(-1)!.slice(0, 3)}-${a2.split('/').at(-1)!.slice(0, 3)}.txt`, `${report}\n\n${lines.join('\n')}\n`)
  console.log(report)
}

if (stage === 'flat') {
  const run = loadRun(a1), masks = a2, effects = `${streetDir}/effects/${a3}`, lines: string[] = []
  const luma = (f: Float32Array) => Float32Array.from({ length: N }, (_, p) => .0722 * f[p * 3] + .7152 * f[p * 3 + 1] + .2126 * f[p * 3 + 2])
  const spread = (l: Float32Array, p: number) => {
    const x = p % W, y = p / W | 0
    let s = 0, s2 = 0, n = 0
    for (let dy = -2; dy <= 2; dy++) for (let dx = -2; dx <= 2; dx++) { const xx = x + dx, yy = y + dy; if (xx < 0 || yy < 0 || xx >= W || yy >= H) continue; const v = l[yy * W + xx]; s += v; s2 += v * v; n++ }
    return Math.sqrt(Math.max(0, s2 / n - (s / n) ** 2))
  }
  const flatAt = (lf: Float32Array, lb: Float32Array, p: number, a: number) => { const sb = (1 - a) * spread(lb, p); return sb > 8 && spread(lf, p) < .35 * sb }
  const all = { decided: 0, flagged: 0, control: 0, controlN: 0, positive: 0, positiveN: 0 }
  for (const t of frameList()) {
    const { index, packed } = readEffect(effects, t)
    if (!index.length) continue
    const lf = luma(readBgr(t)), lb = luma(run.at(t)), mask = readFileSync(`${masks}/f${t}.mask.bin`), known = run.knownAt(t), decided = new Uint8Array(N)
    let flagged = 0, control = 0, controlN = 0, positive = 0, positiveN = 0
    index.forEach((p, k) => { decided[p] = 1; if (flatAt(lf, lb, p, packed[k * 4 + 3] / 65535)) flagged++ })
    for (let p = 5 * W; p < N - 5 * W; p += 97) if (!mask[p] && known[p] && spread(lb, p) > 8) { controlN++; control += Number(flatAt(lf, lb, p, 0)) }
    for (let p = 5 * W; p < N - 5 * W; p += 7) if (mask[p] && known[p] && !decided[p] && spread(lb, p) > 8) { positiveN++; positive += Number(flatAt(lf, lb, p, 0)) }
    all.decided += index.length; all.flagged += flagged; all.control += control; all.controlN += controlN; all.positive += positive; all.positiveN += positiveN
    lines.push(`f${t}: decided ${index.length}, flat under textured backdrop ${flagged} (${(100 * flagged / index.length).toFixed(2)}%); control on pure backdrop ${control} of ${controlN}; undecided mask pixels as alpha 0 ${positive} of ${positiveN}`)
    console.log(lines.at(-1))
  }
  const pct = (a: number, b: number) => (100 * a / Math.max(1, b)).toFixed(2)
  lines.push(`all: decided ${all.decided}, flagged ${all.flagged} (${pct(all.flagged, all.decided)}%); control on pure backdrop ${all.control} of ${all.controlN} (${pct(all.control, all.controlN)}%); undecided mask pixels as alpha 0 ${all.positive} of ${all.positiveN} (${pct(all.positive, all.positiveN)}%)`)
  console.log(lines.at(-1))
  writeFileSync(`${effects}/flat${process.env.ONLY ? `-${process.env.ONLY}` : ''}.txt`, `${lines.join('\n')}\n`)
}

if (stage === 'view') {
  const run = loadRun(a1), t = Number(a2), [x0, y0, w, h] = [a3, ...rest.slice(0, 3)].map(Number), slide = Number(rest[3] ?? 4)
  const { color, alpha } = readLayer(`${a1}/layer/f${t}.png`), later = run.at(Math.min(99, t + slide)), label = a1.split('/').at(-1)!.slice(0, 3)
  const magenta = [255, 0, 255]
  const layer = crop(x0, y0, w, h, p => bgr(color, p).map((v, c) => alpha[p] * v + (1 - alpha[p]) * magenta[c]))
  const held = crop(x0, y0, w, h, p => { const b = bgr(later, p); return bgr(color, p).map((v, c) => alpha[p] * v + (1 - alpha[p]) * b[c]) })
  await writeRgb(`${pictures}/view-${label}-f${t}-${x0}-${y0}.png`, w * 2, h, side(w, h, [layer, held]))
  console.log(`${pictures}/view-${label}-f${t}-${x0}-${y0}.png`)
}
