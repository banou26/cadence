// Usage: node --import tsx tests/reference/street-extract.ts extract <plate name> <masks dir> <label>
//        node --import tsx tests/reference/street-extract.ts rebuild|interp <run folder>
// extract: street-busy as layers, into the next numbered folder under work/reference/street-busy/runs/: the backdrop as
//   one sliding plate in its own coordinates (backdrop.png, 16-bit straight RGBA, alpha 0 where no frame showed it clear;
//   backdrop.json: the atlas, the path and the lighting drift), and the animated layer as a drawing per frame on the
//   frame's grid (layer/f<t>.png, 16-bit straight RGBA). Inside a mask 2 px or more from its edge alpha is 1 and color the
//   frame's; on the rim the color is the nearest interior pixel's (within RIM, 3 px) and alpha the projection of
//   (frame - backdrop) onto (color - backdrop), clipped to 0..1 (1 where the two colors are under 8 codes apart).
//   EFFECTS=<dir> (tests/reference/street-effects.ts solve) then writes the light effects' straight colour and alpha over
//   those at the pixels its f<t>.effect.bin decided, so a glow is semi-transparent over the sliding backdrop.
// rebuild: every frame rebuilt from the run's files alone (backdrop warped with OpenCV's cubic, drift added, the frame's
//   drawing over it), compared with the source per class: backdrop (alpha 0), layer interior (alpha 1 with all 8
//   neighbours 1), layer edge (the rest of the layer). Errors are the largest channel difference in codes.
// interp: the owner's test. For pairs (t - 1, t) where the drawings hold (street-common.ts HELD_PAIRS), frame t is predicted from frame t - 1's
//   drawing held on screen over the backdrop moved to t, and compared with the real frame t: errors inside the held layer
//   are background dragged with the drawings, errors outside are drawing left on the plate. CONTROL=all|none replaces the
//   layer by the whole frame (everything animated) or by nothing. VIEW=<t,...> writes pictures (red: over 12 codes inside
//   the layer, blue: over 12 outside, dimmed frame, black: left out). Every pair of HELD_PAIRS is scored (ONLY=<t,...>
//   picks others) except the frame's outer 2 px (the plate never samples them) and the pixels a redraw touched
//   (redrawnPixels against frame t - 1 moved by the backdrop's step; EXCL=plate against the run's plate) and 4 px round them, since
//   effects and some drawings change on ones; WHOLE=1 skips a pair with HOLD_PIXELS or more redrawn pixels instead.
import { mkdirSync, readFileSync, writeFileSync, readdirSync, existsSync } from 'node:fs'
import { BORDER_REPLICATE, CV_32FC3, CV_8UC1, DIST_L2, IMREAD_UNCHANGED, INTER_CUBIC, MORPH_ELLIPSE, Mat, WARP_INVERSE_MAP, decodeImage, dilate, distanceTransform, getStructuringElement, initOpenCV, matFromArray, warpAffine } from '@banou/opencv-wasm'
import { writeRgba } from '../../src/io.ts'
import { redrawnPixels, rimMatte } from '../../src/pixel-street.ts'
import { FRAMES, HELD_OUT, HELD_PAIRS, H, N, TUNE, W, frameList, pictures, readBgr, streetDir, writeRgb } from './street-common.ts'

await initOpenCV()
const [stage, a1, a2, a3] = process.argv.slice(2)
type Drift = { cell: number; columns: number; rows: number; frames: number[][] }
type Backdrop = { atlas: { x: number; y: number; width: number; height: number }; path: { dx: number; dy: number }[]; drift: Drift }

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
/** The backdrop at frame t, drift added, from the plate's colors (BGR floats on the atlas). */
const backdropAt = (plate: Float32Array, info: Backdrop, t: number) => {
  const b = shifted(plate, info.atlas.width, info.atlas.height, -(info.atlas.x + info.path[t].dx), -(info.atlas.y + info.path[t].dy)), d = driftField(info.drift, t)
  for (let k = 0; k < b.length; k++) b[k] += d[k]
  return b
}
/** A 16-bit straight RGBA PNG (written by writeRgba, BGRA order) as BGR floats in codes and alpha 0..1. */
const readLayer = (file: string) => {
  using decoded = decodeImage(new Uint8Array(readFileSync(file)), IMREAD_UNCHANGED)
  const s = decoded.data16U, n = decoded.cols * decoded.rows, color = new Float32Array(n * 3), alpha = new Float32Array(n)
  for (let p = 0; p < n; p++) { for (let c = 0; c < 3; c++) color[p * 3 + c] = s[p * 4 + c] / 257; alpha[p] = s[p * 4 + 3] / 65535 }
  return { color, alpha, width: decoded.cols, height: decoded.rows }
}
const nextRun = (label: string) => {
  const dir = `${streetDir}/runs`
  mkdirSync(dir, { recursive: true })
  const used = readdirSync(dir).map(n => Number(n.slice(0, 3))).filter(Number.isFinite)
  const stamp = new Date().toISOString().slice(0, 16).replace(/[-:]/g, '').replace('T', '-')
  const folder = `${dir}/${String(Math.max(0, ...used) + 1).padStart(3, '0')}-${stamp}-${label}`
  mkdirSync(`${folder}/layer`, { recursive: true })
  return folder
}

if (stage === 'extract') {
  const plateDir = `${streetDir}/plate/${a1}`, masks = a2, label = a3 ?? 'extract'
  const info = JSON.parse(readFileSync(`${plateDir}/plate.json`, 'utf8')), raw = readFileSync(`${plateDir}/plate.f32`), draw = readFileSync(`${plateDir}/drift.f32`)
  const plate = new Float32Array(raw.buffer, raw.byteOffset, raw.byteLength / 4).slice(), clean = readFileSync(`${plateDir}/clean.u8`)
  const drift = new Float32Array(draw.buffer, draw.byteOffset, draw.byteLength / 4), per = info.rows * info.columns * 3
  const backdrop: Backdrop = { atlas: info.atlas, path: info.path, drift: { cell: info.cell, columns: info.columns, rows: info.rows, frames: Array.from({ length: FRAMES }, (_, t) => Array.from(drift.subarray(t * per, (t + 1) * per))) } }
  const out = nextRun(label), minimum = Number(process.env.CLEAN ?? 2), rim = Number(process.env.RIM ?? 3)
  const AN = info.atlas.width * info.atlas.height, png = new Uint16Array(AN * 4)
  for (let q = 0; q < AN; q++) {
    for (let c = 0; c < 3; c++) png[q * 4 + c] = Math.max(0, Math.min(65535, Math.round(plate[q * 3 + c] * 257)))
    png[q * 4 + 3] = clean[q] >= minimum ? 65535 : 0
  }
  await writeRgba(`${out}/backdrop.png`, info.atlas.width, info.atlas.height, png)
  writeFileSync(`${out}/backdrop.json`, JSON.stringify(backdrop))
  const effects = process.env.EFFECTS
  writeFileSync(`${out}/run.json`, JSON.stringify({ plate: a1, masks, label, rim, clean: minimum, ...(effects ? { effects } : {}), started: new Date().toISOString() }, null, 1))
  // The backdrop as the files carry it (quantised to 16 bits), so the drawings' rims are matted against what a reader rebuilds.
  const stored = Float32Array.from({ length: AN * 3 }, (_, k) => png[(k / 3 | 0) * 4 + k % 3] / 257)
  let layerPixels = 0
  // ONLY limits the drawings written (the interpolation test needs frames HELD_PAIRS - 1, the rebuild those same frames).
  for (const t of frameList()) {
    const frame = readBgr(t), mask = new Uint8Array(readFileSync(`${masks}/f${t}.mask.bin`)), b = backdropAt(stored, backdrop, t)
    using m = matFromArray(H, W, CV_8UC1, mask), dist = new Mat()
    distanceTransform(m, dist, DIST_L2, 5)
    const inside = dist.data32F.slice(), layer = new Uint16Array(N * 4), matte = rimMatte(frame, b, inside, W, H, rim)
    for (let p = 0; p < N; p++) {
      if (!mask[p]) continue
      layerPixels++
      for (let c = 0; c < 3; c++) layer[p * 4 + c] = Math.max(0, Math.min(65535, Math.round(matte.color[p * 3 + c] * 257)))
      layer[p * 4 + 3] = Math.round(matte.alpha[p] * 65535)
    }
    // The effect file: an int32 count, the pixel indices, then 16-bit straight BGRA per pixel.
    if (effects && existsSync(`${effects}/f${t}.effect.bin`)) {
      const raw = readFileSync(`${effects}/f${t}.effect.bin`), count = raw.readInt32LE(0), buffer = raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength)
      const index = new Int32Array(buffer, 4, count), packed = new Uint16Array(buffer, 4 + 4 * count, 4 * count)
      for (let k = 0; k < count; k++) for (let c = 0; c < 4; c++) layer[index[k] * 4 + c] = packed[k * 4 + c]
    }
    await writeRgba(`${out}/layer/f${t}.png`, W, H, layer)
    if (t % 20 === 0) console.log(`f${t} written`)
  }
  console.log(`${out}: ${layerPixels} layer pixels over ${FRAMES} frames`)
}

const loadRun = (dir: string) => {
  const info: Backdrop = JSON.parse(readFileSync(`${dir}/backdrop.json`, 'utf8')), image = readLayer(`${dir}/backdrop.png`)
  return { info, plate: image.color, known: image.alpha }
}
type Tally = { pixels: number; within3: number; within6: number; within12: number }
const tally = (): Tally => ({ pixels: 0, within3: 0, within6: 0, within12: 0 })
const add = (into: Tally, e: number) => { into.pixels++; if (e <= 3) into.within3++; if (e <= 6) into.within6++; if (e <= 12) into.within12++ }
const show = (name: string, v: Tally) => `${name}: ${v.pixels} px, within 3 ${(100 * v.within3 / Math.max(1, v.pixels)).toFixed(2)}%, 6 ${(100 * v.within6 / Math.max(1, v.pixels)).toFixed(2)}%, 12 ${(100 * v.within12 / Math.max(1, v.pixels)).toFixed(2)}%`

if (stage === 'rebuild') {
  const dir = a1, { info, plate, known } = loadRun(dir), totals = { backdrop: tally(), 'layer interior': tally(), 'layer edge': tally(), unknown: tally() }
  const knownAt = (t: number) => shifted(Float32Array.from({ length: known.length * 3 }, (_, k) => known[k / 3 | 0]), info.atlas.width, info.atlas.height, -(info.atlas.x + info.path[t].dx), -(info.atlas.y + info.path[t].dy))
  const perFrame: string[] = [], bands = Array.from({ length: Math.ceil(H / 120) }, tally)
  for (const t of frameList().filter(t => existsSync(`${dir}/layer/f${t}.png`))) {
    const frame = readBgr(t), b = backdropAt(plate, info, t), { color, alpha } = readLayer(`${dir}/layer/f${t}.png`), kn = knownAt(t)
    const frameTally = { backdrop: tally(), 'layer interior': tally(), 'layer edge': tally(), unknown: tally() }
    for (let p = 0; p < N; p++) {
      let e = 0
      for (let c = 0; c < 3; c++) e = Math.max(e, Math.abs(alpha[p] * color[p * 3 + c] + (1 - alpha[p]) * b[p * 3 + c] - frame[p * 3 + c]))
      const x = p % W, y = p / W | 0
      let cls: keyof typeof totals = 'backdrop'
      if (alpha[p] > 0) {
        cls = 'layer interior'
        if (alpha[p] < 1) cls = 'layer edge'
        else for (let dy = -1; dy <= 1 && cls === 'layer interior'; dy++) for (let dx = -1; dx <= 1; dx++) {
          const xx = x + dx, yy = y + dy
          if (xx >= 0 && yy >= 0 && xx < W && yy < H && alpha[yy * W + xx] < 1) { cls = 'layer edge'; break }
        }
      } else if (kn[p * 3] < .99) cls = 'unknown'
      add(totals[cls], e); add(frameTally[cls], e)
      if (cls === 'backdrop') add(bands[Math.floor(y / 120)], e)
    }
    perFrame.push(`f${t} ${show('backdrop', frameTally.backdrop)} | ${show('edge', frameTally['layer edge'])}`)
  }
  const report = Object.entries(totals).map(([k, v]) => show(k, v)).join('\n') + '\nbackdrop by 120 row bands:\n' + bands.map((v, i) => show(`  rows ${i * 120}-${i * 120 + 119}`, v)).join('\n')
  writeFileSync(`${dir}/rebuild.txt`, report + '\n\n' + perFrame.join('\n') + '\n')
  console.log(report)
}

if (stage === 'interp') {
  const dir = a1, control = process.env.CONTROL ?? '', { info, plate } = loadRun(dir), limit = Number(process.env.HOLD_PIXELS ?? 400)
  const views = new Set((process.env.VIEW ?? '').split(',').filter(Boolean).map(Number))
  const totals = { inside: tally(), outside: tally() }, lines: string[] = []
  let dragged = 0, missed = 0, held = 0, rimInside = 0, nextToLayer = 0
  const split = { tune: { inside: tally(), outside: tally() }, 'held out': { inside: tally(), outside: tally() } }
  const pairs = process.env.ONLY ? frameList() : HELD_PAIRS
  for (const t of pairs) {
    const previous = readBgr(t - 1), frame = readBgr(t), b = backdropAt(plate, info, t)
    // Redraws: screen change over 8 codes that the backdrop at t does not explain either, kept where all 3x3 agree. The
    // backdrop there is frame t - 1 moved by the backdrop's step (the frames alone decide what is left out, the same for
    // every candidate); EXCL=plate takes it from the run's own plate instead (the first version of the test).
    const behind = process.env.EXCL === 'plate' ? b : shifted(previous, W, H, -(info.path[t].dx - info.path[t - 1].dx), -(info.path[t].dy - info.path[t - 1].dy))
    const { mask: redraw, count: redrawn } = redrawnPixels(previous, frame, behind, W, H)
    if (redrawn >= limit && process.env.WHOLE === '1') { lines.push(`${t - 1}->${t} redrawn ${redrawn}: skipped`); continue }
    // What a redraw (or an effect animated on ones) touched is no hold: those pixels and EXCLUDE_GROW (4) px round them
    // are left out of the score and counted.
    let excluded = 0
    using rm = matFromArray(H, W, CV_8UC1, redraw), grown = new Mat(), kernel = getStructuringElement(MORPH_ELLIPSE, { width: 2 * Number(process.env.EXCLUDE_GROW ?? 4) + 1, height: 2 * Number(process.env.EXCLUDE_GROW ?? 4) + 1 })
    dilate(rm, grown, kernel)
    const skip = grown.data.slice()
    // The plate never samples a frame's outer 2 px (the cubic's reach), so those are left out too.
    for (let p = 0; p < N; p++) { const x = p % W, y = p / W | 0; if (x < 2 || y < 2 || x >= W - 2 || y >= H - 2) skip[p] = 1 }
    held++
    const part = TUNE.includes(t) ? split.tune : HELD_OUT.includes(t) ? split['held out'] : null
    let { color, alpha } = control ? { color: previous, alpha: new Float32Array(N).fill(control === 'all' ? 1 : 0) } : readLayer(`${dir}/layer/f${t - 1}.png`)
    // HOLD=world moves the held drawings with the backdrop instead of holding them on screen (which transform they follow).
    if (process.env.HOLD === 'world') {
      const sx = -(info.path[t].dx - info.path[t - 1].dx), sy = -(info.path[t].dy - info.path[t - 1].dy), premul = new Float32Array(N * 3), a3 = new Float32Array(N * 3)
      for (let p = 0; p < N; p++) for (let c = 0; c < 3; c++) { premul[p * 3 + c] = color[p * 3 + c] * alpha[p]; a3[p * 3 + c] = alpha[p] }
      const pm = shifted(premul, W, H, sx, sy), am = shifted(a3, W, H, sx, sy)
      color = new Float32Array(N * 3); alpha = new Float32Array(N)
      for (let p = 0; p < N; p++) { const a = Math.max(0, Math.min(1, am[p * 3])); alpha[p] = a < 1e-3 ? 0 : a; for (let c = 0; c < 3; c++) color[p * 3 + c] = a < 1e-3 ? 0 : pm[p * 3 + c] / a }
    }
    const frameTally = { inside: tally(), outside: tally() }, picture = views.has(t) ? new Uint8Array(N * 3) : null
    for (let p = 0; p < N; p++) {
      if (skip[p]) { excluded++; if (picture) { picture[p * 3] = picture[p * 3 + 1] = picture[p * 3 + 2] = 0 } continue }
      let e = 0
      for (let c = 0; c < 3; c++) e = Math.max(e, Math.abs(alpha[p] * color[p * 3 + c] + (1 - alpha[p]) * b[p * 3 + c] - frame[p * 3 + c]))
      const where = alpha[p] > 0 ? 'inside' : 'outside'
      add(totals[where], e); add(frameTally[where], e)
      if (part) add(part[where], e)
      if (e > 12) {
        if (where === 'inside') { dragged++; if (alpha[p] < 1) rimInside++ }
        else { missed++; const x = p % W; if ((x > 0 && alpha[p - 1] > 0) || (x < W - 1 && alpha[p + 1] > 0) || (p >= W && alpha[p - W] > 0) || (p + W < N && alpha[p + W] > 0)) nextToLayer++ }
      }
      if (picture) {
        const g = (frame[p * 3] + frame[p * 3 + 1] + frame[p * 3 + 2]) / 6
        picture[p * 3] = picture[p * 3 + 1] = picture[p * 3 + 2] = g
        if (alpha[p] > 0) picture[p * 3 + 1] = Math.min(255, g + 40)
        if (e > 12) { if (where === 'inside') { picture[p * 3] = 255; picture[p * 3 + 1] = 40; picture[p * 3 + 2] = 40 } else { picture[p * 3] = 40; picture[p * 3 + 1] = 120; picture[p * 3 + 2] = 255 } }
      }
    }
    lines.push(`${t - 1}->${t} redrawn ${redrawn} (excluded ${excluded} px): inside ${frameTally.inside.pixels - frameTally.inside.within12} over 12 of ${frameTally.inside.pixels}, outside ${frameTally.outside.pixels - frameTally.outside.within12} over 12 of ${frameTally.outside.pixels}`)
    if (picture) await writeRgb(`${pictures}/interp-${dir.split('/').filter(Boolean).at(-1)}${control ? `-${control}` : ''}-f${t}.png`, W, H, picture)
  }
  const over = (v: Tally) => v.pixels - v.within12
  const report = `${held} held pairs (redrawn under ${limit} px)${control ? `, control ${control}` : ''}\n${show('inside the held layer', totals.inside)}\n${show('outside it', totals.outside)}\nover 12 codes: inside (background dragged or a wrong rim) ${dragged}, outside (drawing left on the plate or plate error) ${missed}\nof those: inside on the layer's rim (alpha under 1) ${rimInside}, outside touching the layer ${nextToLayer}\ntune pairs ${TUNE.join(' ')}: over 12 inside ${over(split.tune.inside)} outside ${over(split.tune.outside)}; held out pairs ${HELD_OUT.join(' ')}: over 12 inside ${over(split['held out'].inside)} outside ${over(split['held out'].outside)}`
  writeFileSync(`${dir}/interp${control ? `-${control}` : ''}${process.env.HOLD === 'world' ? '-world' : ''}${process.env.EXCL === 'plate' ? '-exclplate' : ''}.txt`, report + '\n\n' + lines.join('\n') + '\n')
  console.log(report)
  console.log(lines.join('\n'))
}
