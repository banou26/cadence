// Usage: node --import tsx tests/reference/street-framed.ts votes <plate name> <masks dir> <t> [x y w h]
// Backdrop left in street-busy's layer: framed between figures and limbs, or spilled onto by a prior where the plate
// never saw the backdrop clear (the atlas left end on frames 0 to 10). Every masked pixel is looked up where its world
// point went on the other frames (src/pixel-street.ts worldAgreement), frame t + 1 never read (the interpolation test
// predicts it from mask t).
// votes: a picture of frame t's masked pixels, green where the world agrees (backdrop), red where it never does on 2 or
//   more informative frames (drawing), grey undecided, into the track's picture folder; crop x y w h, SCALE (2).
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { BORDER_REPLICATE, CV_32FC3, CV_8UC1, IMREAD_UNCHANGED, INTER_CUBIC, MORPH_ELLIPSE, Mat, WARP_INVERSE_MAP, decodeImage, dilate, getStructuringElement, initOpenCV, matFromArray, warpAffine } from '@banou/opencv-wasm'
import { dilateSquare, freeFramed, redrawnPixels, rimBand, trustedPoint, worldAgreement, type WorldFrame } from '../../src/pixel-street.ts'
import { FRAMES, HELD_PAIRS, H, N, W, frameList, readBgr, readRgba, streetDir, writeRgb } from './street-common.ts'

export const framedPictures = '/home/banou/.claude/jobs/db5d2481/tmp/framed/street'
type Step = { dx: number; dy: number }
type PlateInfo = { atlas: { x: number; y: number; width: number; height: number }; cell: number; columns: number; rows: number; path: Step[] }

/** A built plate's path and its per frame lighting drift (frames x rows x columns x 3, codes). */
export const loadDrift = (plateName: string) => {
  const dir = `${streetDir}/plate/${plateName}`, info: PlateInfo = JSON.parse(readFileSync(`${dir}/plate.json`, 'utf8')), raw = readFileSync(`${dir}/drift.f32`)
  return { info, drift: new Float32Array(raw.buffer, raw.byteOffset, raw.byteLength / 4).slice() }
}
/** Frame t's lighting drift at every pixel (bilinear between cell centres, as the plate stage takes it out). */
export const driftField = ({ info, drift }: ReturnType<typeof loadDrift>, t: number) => {
  const { cell, columns: CX, rows: CY } = info, out = new Float32Array(N * 3), base = t * CY * CX * 3
  for (let y = 0; y < H; y++) {
    const gy = Math.max(0, Math.min(CY - 1.001, (y + .5) / cell - .5)), iy = Math.floor(gy), fy = gy - iy
    for (let x = 0; x < W; x++) {
      const gx = Math.max(0, Math.min(CX - 1.001, (x + .5) / cell - .5)), ix = Math.floor(gx), fx = gx - ix, k00 = base + (iy * CX + ix) * 3, k10 = k00 + 3, k01 = k00 + CX * 3, k11 = k01 + 3, o = (y * W + x) * 3
      for (let c = 0; c < 3; c++) out[o + c] = (1 - fy) * ((1 - fx) * drift[k00 + c] + fx * drift[k10 + c]) + fy * ((1 - fx) * drift[k01 + c] + fx * drift[k11 + c])
    }
  }
  return out
}
/** Frame t with its lighting drift taken out, BGR floats. */
export const unlit = (loaded: ReturnType<typeof loadDrift>, t: number) => {
  const f = readBgr(t), d = driftField(loaded, t)
  for (let k = 0; k < f.length; k++) f[k] -= d[k]
  return f
}
/**
 * Every frame with its drift taken out, rounded to 8 bits (what worldAgreement reads for the other frames), cached in
 * work/reference/street-busy/framed/unlit-<plate>/f<t>.u8.
 */
export const unlitFrames = (loaded: ReturnType<typeof loadDrift>, plateName: string) => {
  const dir = `${streetDir}/framed/unlit-${plateName}`
  mkdirSync(dir, { recursive: true })
  return Array.from({ length: FRAMES }, (_, t) => {
    const file = `${dir}/f${t}.u8`
    if (existsSync(file)) return new Uint8Array(readFileSync(file))
    const image = Uint8Array.from(unlit(loaded, t), v => Math.max(0, Math.min(255, Math.round(v))))
    writeFileSync(file, image)
    return image
  })
}
/**
 * The frames a rule for mask t may read: every frame but t and t + 1 (the frame the interpolation test predicts from
 * mask t). FRAMED_SKIP=<k> (1) also leaves out t + 2 to t + k.
 */
export const otherFrames = (t: number, skip = Number(process.env.FRAMED_SKIP ?? 1)) => Array.from({ length: FRAMES }, (_, s) => s).filter(s => s !== t && !(s > t && s <= t + skip))
/** worldAgreement's options from FRAMED_TOL, FRAMED_DISTINCT, FRAMED_RADIUS, FRAMED_SHARE, FRAMED_APART, FRAMED_TEXTURE. */
export const worldOptions = () => {
  const e = process.env, pick = (name: string) => e[name] === undefined ? undefined : Number(e[name])
  return { tolerance: pick('FRAMED_TOL'), distinct: pick('FRAMED_DISTINCT'), radius: pick('FRAMED_RADIUS'), share: pick('FRAMED_SHARE'), apart: pick('FRAMED_APART'), texture: pick('FRAMED_TEXTURE') }
}
/**
 * freeFramed's options from FRAMED_VOTES, FRAMED_RATIO, FRAMED_CLUSTER, FRAMED_STRONG, FRAMED_STEP, FRAMED_REACH,
 * FRAMED_PLATE, FRAMED_ENCLOSED (over 1 turns the enclosed regions off), FRAMED_INKED, FRAMED_LARGEST, FRAMED_MIN_AREA.
 */
export const freeOptions = () => {
  const e = process.env, pick = (name: string) => e[name] === undefined ? undefined : Number(e[name])
  return {
    votes: pick('FRAMED_VOTES'), ratio: pick('FRAMED_RATIO'), cluster: pick('FRAMED_CLUSTER'), strong: pick('FRAMED_STRONG'), step: pick('FRAMED_STEP'), reach: pick('FRAMED_REACH'),
    plate: pick('FRAMED_PLATE'), enclosed: pick('FRAMED_ENCLOSED'), inked: pick('FRAMED_INKED'), largest: pick('FRAMED_LARGEST'), minArea: pick('FRAMED_MIN_AREA'),
  }
}
/**
 * Frame t's largest channel distance to the plate (drift added, OpenCV's cubic as every stage renders it) and where the
 * plate is trusted (seen clear twice, and src/pixel-street.ts trustedPoint with the TRUST=1 defaults).
 */
export const plateResidual = (plateName: string, loaded: ReturnType<typeof loadDrift>, t: number) => {
  const dir = `${streetDir}/plate/${plateName}`, raw = readFileSync(`${dir}/plate.f32`), plate = new Float32Array(raw.buffer, raw.byteOffset, raw.byteLength / 4)
  const clean = readFileSync(`${dir}/clean.u8`), seen = readFileSync(`${dir}/seen.u8`), spread = readFileSync(`${dir}/spread.u8`), { x: ax, y: ay, width: AW, height: AH } = loaded.info.atlas
  const flags = new Float32Array(AW * AH * 3)
  for (let q = 0; q < AW * AH; q++) flags[q * 3] = flags[q * 3 + 1] = flags[q * 3 + 2] = clean[q] >= 2 && trustedPoint(clean[q], seen[q], spread[q] / 4) ? 1 : 0
  const move = (image: Float32Array) => {
    using m = matFromArray(AH, AW, CV_32FC3, image), r = new Mat(), tr = matFromArray(2, 3, 6, [1, 0, -(ax + loaded.info.path[t].dx), 0, 1, -(ay + loaded.info.path[t].dy)])
    warpAffine(m, r, tr, { width: W, height: H }, INTER_CUBIC | WARP_INVERSE_MAP, BORDER_REPLICATE)
    return r.data32F.slice()
  }
  const b = move(plate), f = move(flags), here = unlit(loaded, t), residual = new Float32Array(N), trusted = new Uint8Array(N)
  for (let p = 0; p < N; p++) {
    residual[p] = Math.max(Math.abs(here[p * 3] - b[p * 3]), Math.abs(here[p * 3 + 1] - b[p * 3 + 1]), Math.abs(here[p * 3 + 2] - b[p * 3 + 2]))
    trusted[p] = Number(f[p * 3] > .99)
  }
  return { residual, trusted }
}
/** The other frames as worldAgreement takes them for frame t. */
export const worldFrames = (images: Uint8Array[], path: Step[], t: number): WorldFrame[] => otherFrames(t).map(s => ({ image: images[s], dx: path[s].dx - path[t].dx, dy: path[s].dy - path[t].dy }))

const [stage, a1, a2, a3, ...rest] = process.argv.slice(2)
if (import.meta.url === `file://${process.argv[1]}` && stage === 'votes') {
  await initOpenCV()
  mkdirSync(framedPictures, { recursive: true })
  const loaded = loadDrift(a1), t = Number(a3), mask = new Uint8Array(readFileSync(`${a2}/f${t}.mask.bin`)), images = unlitFrames(loaded, a1)
  const here = unlit(loaded, t), began = performance.now(), { informative, world, held, textured } = worldAgreement(here, worldFrames(images, loaded.info.path, t), mask, W, H, worldOptions())
  console.log(`f${t}: ${((performance.now() - began) / 1000).toFixed(1)} s`)
  const [x0, y0, cw, ch] = rest.length === 4 ? rest.map(Number) : [0, 0, W, H], S = Number(process.env.SCALE ?? (rest.length === 4 ? 2 : 1)), rgba = readRgba(t)
  const out = new Uint8Array(cw * S * ch * S * 3), stride = cw * S
  let green = 0, red = 0, grey = 0
  for (let y = 0; y < ch; y++) for (let x = 0; x < cw; x++) {
    const p = (y0 + y) * W + x0 + x, g = (rgba[p * 4] + rgba[p * 4 + 1] + rgba[p * 4 + 2]) / 3
    let rgb = [rgba[p * 4], rgba[p * 4 + 1], rgba[p * 4 + 2]]
    if (mask[p]) {
      if (world[p] >= 2 && world[p] > 2 * held[p]) { rgb = [g * .4, 120 + g * .5, g * .4]; green++ }
      else if (textured[p] && informative[p] >= 2 && world[p] === 0) { rgb = [120 + g * .5, g * .4, g * .4]; red++ }
      else { rgb = textured[p] ? [100 + g * .3, 100 + g * .3, 60 + g * .3] : [60 + g * .3, 60 + g * .3, 60 + g * .3]; grey++ }
    }
    for (let a = 0; a < S; a++) for (let b = 0; b < S; b++) { const o = ((y * S + a) * stride + x * S + b) * 3; out[o] = rgb[0]; out[o + 1] = rgb[1]; out[o + 2] = rgb[2] }
  }
  const file = `${framedPictures}/votes${process.env.TAG ?? ''}-f${t}-${x0}-${y0}.png`
  await writeRgb(file, stride, ch * S, out)
  console.log(`${file}: backdrop ${green}, drawing ${red}, undecided ${grey}`)
}

if (import.meta.url === `file://${process.argv[1]}` && stage === 'free') {
  // free <plate> <masks dir> <t,...> [x y w h]: frame t's mask after freeFramed, kept pixels tinted red, freed green.
  await initOpenCV()
  mkdirSync(framedPictures, { recursive: true })
  const loaded = loadDrift(a1), images = unlitFrames(loaded, a1)
  for (const t of a3.split(',').map(Number)) {
    const mask = new Uint8Array(readFileSync(`${a2}/f${t}.mask.bin`)), here = unlit(loaded, t)
    const agreement = worldAgreement(here, worldFrames(images, loaded.info.path, t), mask, W, H, worldOptions()), result = freeFramed(mask, agreement, here, W, H, { ...freeOptions(), ...plateResidual(a1, loaded, t) })
    const [x0, y0, cw, ch] = rest.length === 4 ? rest.map(Number) : [0, 0, W, H], S = Number(process.env.SCALE ?? (rest.length === 4 ? 2 : 1)), rgba = readRgba(t)
    const out = new Uint8Array(cw * S * ch * S * 3), stride = cw * S
    for (let y = 0; y < ch; y++) for (let x = 0; x < cw; x++) {
      const p = (y0 + y) * W + x0 + x, rgb = [rgba[p * 4], rgba[p * 4 + 1], rgba[p * 4 + 2]]
      if (result.freed[p]) { rgb[0] *= .5; rgb[1] = 110 + rgb[1] * .5; rgb[2] *= .5 }
      else if (result.mask[p]) { rgb[0] = 90 + rgb[0] * .6; rgb[1] *= .6; rgb[2] *= .6 }
      for (let a = 0; a < S; a++) for (let b = 0; b < S; b++) { const o = ((y * S + a) * stride + x * S + b) * 3; out[o] = rgb[0]; out[o + 1] = rgb[1]; out[o + 2] = rgb[2] }
    }
    const file = `${framedPictures}/free${process.env.TAG ?? ''}-f${t}-${x0}-${y0}.png`
    await writeRgb(file, stride, ch * S, out)
    console.log(`${file}: freed ${result.total} (seeds ${result.seeds}, specks ${result.specks}) of ${mask.reduce((s, v) => s + v, 0)}`)
  }
}

/** A 16-bit straight RGBA PNG as written by street-extract.ts: BGR floats in codes and alpha 0..1. */
const readLayer = (file: string) => {
  using decoded = decodeImage(new Uint8Array(readFileSync(file)), IMREAD_UNCHANGED)
  const s = decoded.data16U, n = decoded.cols * decoded.rows, color = new Float32Array(n * 3), alpha = new Float32Array(n)
  for (let p = 0; p < n; p++) { for (let c = 0; c < 3; c++) color[p * 3 + c] = s[p * 4 + c] / 257; alpha[p] = s[p * 4 + 3] / 65535 }
  return { color, alpha, width: decoded.cols, height: decoded.rows }
}
type RunBackdrop = { atlas: PlateInfo['atlas']; path: Step[]; drift: { cell: number; columns: number; rows: number; frames: number[][] } }
/** A run folder's backdrop at frame t (drift added) and whether its plate knew each pixel (alpha 1), as the test reads them. */
const runBackdrop = (dir: string) => {
  const info: RunBackdrop = JSON.parse(readFileSync(`${dir}/backdrop.json`, 'utf8')), image = readLayer(`${dir}/backdrop.png`), { x: ax, y: ay, width: AW, height: AH } = info.atlas
  const known3 = Float32Array.from({ length: image.alpha.length * 3 }, (_, k) => image.alpha[(k / 3) | 0])
  const move = (a: Float32Array, t: number) => {
    using m = matFromArray(AH, AW, CV_32FC3, a), r = new Mat(), tr = matFromArray(2, 3, 6, [1, 0, -(ax + info.path[t].dx), 0, 1, -(ay + info.path[t].dy)])
    warpAffine(m, r, tr, { width: W, height: H }, INTER_CUBIC | WARP_INVERSE_MAP, BORDER_REPLICATE)
    return r.data32F.slice()
  }
  return (t: number) => {
    const b = move(image.color, t), k = move(known3, t), { cell, columns: CX, rows: CY, frames } = info.drift, d = frames[t], known = new Uint8Array(N)
    for (let y = 0; y < H; y++) {
      const gy = Math.max(0, Math.min(CY - 1.001, (y + .5) / cell - .5)), iy = Math.floor(gy), fy = gy - iy
      for (let x = 0; x < W; x++) {
        const gx = Math.max(0, Math.min(CX - 1.001, (x + .5) / cell - .5)), ix = Math.floor(gx), fx = gx - ix, k00 = (iy * CX + ix) * 3, k10 = k00 + 3, k01 = k00 + CX * 3, k11 = k01 + 3, p = y * W + x
        for (let c = 0; c < 3; c++) b[p * 3 + c] += (1 - fy) * ((1 - fx) * d[k00 + c] + fx * d[k10 + c]) + fy * ((1 - fx) * d[k01 + c] + fx * d[k11 + c])
        known[p] = Number(k[p * 3] > .99)
      }
    }
    return { backdrop: b, known, path: info.path }
  }
}

if (import.meta.url === `file://${process.argv[1]}` && stage === 'split') {
  // split <run before> <run after> <masks dir after>: the owner's test on the pixels the framed step freed (f<t>.freed.bin
  // of the tested frames t - 1), the pixels a redraw touched left out as street-extract.ts interp does: how many were over
  // 12 codes inside the layer before (backdrop dragged) and how many are over 12 outside it after (drawing freed, or a
  // backdrop the plate does not know), split by whether the plate knew the pixel and by why it was freed. VIEW=<t,...>:
  // pictures of frame t - 1, freed pixels red where they were over 12 before, blue where they are after, magenta both,
  // green neither; VIEW_WHY=<k> shows only those freed for reason k (src/pixel-street.ts SEED to SPECK).
  // Also, for the freed pixels over 12 after: whether frame t there is closer to frame t - 1 at the same screen place (a
  // drawing held still, which the step should not have freed) or slid with the backdrop (the backdrop's colour is off),
  // how many lie within 1 to 3 px of the kept mask, and what each candidate guard would change had it kept its pixels:
  // pixels held still from t - 2 to t - 1, within 1 or 2 px of the kept mask, frame t - 1 over 12 or 16 codes off the plate
  // (the masks' resid.bin where the plate knows the point, or plateResidual's trusted plate, PLATE (p4)). These read
  // frame t and are measurements only, never rules.
  await initOpenCV()
  const before = runBackdrop(a1), after = runBackdrop(a2), lines: string[] = [], plateLoaded = loadDrift(process.env.PLATE ?? 'p4')
  const total = { freed: 0, beforeOver: 0, afterOver: 0, afterOverKnown: 0, afterOverUnknown: 0, freedUnknown: 0 }, why = [0, 1, 2, 3, 4].map(() => [0, 0, 0]), shows = [0, 1, 2, 3, 4].map(() => [0, 0, 0]), rim = [0, 0, 0], guards = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10].map(() => [0, 0, 0])
  for (const t of HELD_PAIRS) {
    const freed = readFileSync(`${a3}/f${t - 1}.freed.bin`), previous = readBgr(t - 1), frame = readBgr(t), b0 = before(t), b1 = after(t)
    const step = [b1.path[t].dx - b1.path[t - 1].dx, b1.path[t].dy - b1.path[t - 1].dy]
    using pm = matFromArray(H, W, CV_32FC3, previous), moved = new Mat(), tr = matFromArray(2, 3, 6, [1, 0, -step[0], 0, 1, -step[1]])
    warpAffine(pm, moved, tr, { width: W, height: H }, INTER_CUBIC | WARP_INVERSE_MAP, BORDER_REPLICATE)
    const { mask: redraw } = redrawnPixels(previous, frame, moved.data32F.slice(), W, H)
    using rm = matFromArray(H, W, CV_8UC1, redraw), grown = new Mat(), kernel = getStructuringElement(MORPH_ELLIPSE, { width: 9, height: 9 })
    dilate(rm, grown, kernel)
    // What mask t - 1 may know itself (frames t - 2 and t - 1 only): the pixel held still on screen from t - 2 to t - 1
    // while the backdrop's reading there changed.
    const older = readBgr(t - 2), back = [b1.path[t - 1].dx - b1.path[t - 2].dx, b1.path[t - 1].dy - b1.path[t - 2].dy]
    using om = matFromArray(H, W, CV_32FC3, older), olderMoved = new Mat(), tr2 = matFromArray(2, 3, 6, [1, 0, -back[0], 0, 1, -back[1]])
    warpAffine(om, olderMoved, tr2, { width: W, height: H }, INTER_CUBIC | WARP_INVERSE_MAP, BORDER_REPLICATE)
    const olderSlid = olderMoved.data32F, pastHeld = new Uint8Array(N)
    for (let p = 0; p < N; p++) {
      let still = 0, slid = 0
      for (let c = 0; c < 3; c++) { still = Math.max(still, Math.abs(previous[p * 3 + c] - older[p * 3 + c])); slid = Math.max(slid, Math.abs(previous[p * 3 + c] - olderSlid[p * 3 + c])) }
      pastHeld[p] = Number(still <= 6 && slid > 12)
    }
    const { residual: residualHere, trusted: trustedHere } = plateResidual(process.env.PLATE ?? 'p4', plateLoaded, t - 1)
    const resid = readFileSync(`${a3}/f${t - 1}.resid.bin`), kept = new Uint8Array(readFileSync(`${a3}/f${t - 1}.mask.bin`)), near1 = dilateSquare(kept, W, H, 1), near2 = dilateSquare(kept, W, H, 2), near3 = dilateSquare(kept, W, H, 3)
    const skip = grown.data, movedFrame = moved.data32F, l0 = readLayer(`${a1}/layer/f${t - 1}.png`), l1 = readLayer(`${a2}/layer/f${t - 1}.png`)
    const pair = { freed: 0, beforeOver: 0, afterOver: 0, afterOverUnknown: 0, freedUnknown: 0 }
    const view = (process.env.VIEW ?? '').split(',').map(Number).includes(t) ? new Uint8Array(N * 3) : null, rgba = view ? readRgba(t - 1) : null
    if (view && rgba) for (let p = 0; p < N; p++) for (let c = 0; c < 3; c++) view[p * 3 + c] = rgba[p * 4 + c] * .5
    // VIEW also writes kinds-f<t>.png: frame t - 1 dimmed, freed pixels over 12 after red where they held on screen, blue
    // where they slid, yellow where they are as close to both; freed pixels fine after green.
    const kinds = view ? view.slice() : null
    for (let p = 0; p < N; p++) {
      const x = p % W, y = (p / W) | 0
      if (!freed[p] || skip[p] || x < 2 || y < 2 || x >= W - 2 || y >= H - 2) continue
      let e0 = 0, e1 = 0
      for (let c = 0; c < 3; c++) {
        e0 = Math.max(e0, Math.abs(l0.alpha[p] * l0.color[p * 3 + c] + (1 - l0.alpha[p]) * b0.backdrop[p * 3 + c] - frame[p * 3 + c]))
        e1 = Math.max(e1, Math.abs(l1.alpha[p] * l1.color[p * 3 + c] + (1 - l1.alpha[p]) * b1.backdrop[p * 3 + c] - frame[p * 3 + c]))
      }
      pair.freed++
      // guards: [past held, within 1 px of the kept mask, within 2 px, past held or within 1 px]; each counts freed pixels,
      // over 12 before (they would come back) and over 12 after (they would go)
      const g = [pastHeld[p], near1[p], near2[p], pastHeld[p] | near1[p], Number(resid[p] > 16 && resid[p] < 255), Number(resid[p] > 12 && resid[p] < 255), Number(resid[p] === 255), Number(resid[p] > 12 && resid[p] < 255) | near1[p], Number(resid[p] > 12 && resid[p] < 255) | near1[p] | pastHeld[p], Number(trustedHere[p] && residualHere[p] > 12), Number(trustedHere[p] && residualHere[p] > 16)]
      for (let k = 0; k < g.length; k++) if (g[k]) { guards[k][0]++; if (e0 > 12) guards[k][1]++; if (e1 > 12) guards[k][2]++ }
      why[freed[p]][0]++
      if (e0 > 12) why[freed[p]][1]++
      if (e1 > 12) why[freed[p]][2]++
      // What frame t shows at a freed pixel over 12 after: closer by over 6 codes to frame t - 1 at the same screen place (a
      // drawing the step freed, held still), or to frame t - 1 slid with the backdrop (backdrop whose plate colour is off),
      // or about as close to both (a flat colour, where only the plate's colour is wrong).
      if (kinds && e1 <= 12 && (!process.env.VIEW_WHY || Number(process.env.VIEW_WHY) === freed[p])) { kinds[p * 3] = 40; kinds[p * 3 + 1] = 170; kinds[p * 3 + 2] = 40 }
      if (e1 > 12) {
        let still = 0, slid = 0
        for (let c = 0; c < 3; c++) { still = Math.max(still, Math.abs(frame[p * 3 + c] - previous[p * 3 + c])); slid = Math.max(slid, Math.abs(frame[p * 3 + c] - movedFrame[p * 3 + c])) }
        const kind = still + 6 < slid ? 0 : slid + 6 < still ? 1 : 2
        shows[freed[p]][kind]++; shows[0][kind]++
        if (near1[p]) rim[0]++
        if (near2[p]) rim[1]++
        if (near3[p]) rim[2]++
        if (kinds && (!process.env.VIEW_WHY || Number(process.env.VIEW_WHY) === freed[p])) { const o = p * 3, rgb = [[255, 40, 40], [40, 120, 255], [255, 230, 0]][kind]; for (let c = 0; c < 3; c++) kinds[o + c] = rgb[c] }
      }
      if (view && (!process.env.VIEW_WHY || Number(process.env.VIEW_WHY) === freed[p])) { const o = p * 3; view[o] = e0 > 12 ? 230 : 40; view[o + 1] = e0 <= 12 && e1 <= 12 ? 170 : 40; view[o + 2] = e1 > 12 ? 230 : 40 }
      if (!b1.known[p]) pair.freedUnknown++
      if (e0 > 12) pair.beforeOver++
      if (e1 > 12) { pair.afterOver++; if (!b1.known[p]) pair.afterOverUnknown++ }
    }
    if (view) await writeRgb(`${framedPictures}/split${process.env.TAG ?? ''}-f${t}.png`, W, H, view)
    if (kinds) await writeRgb(`${framedPictures}/kinds${process.env.TAG ?? ''}-f${t}.png`, W, H, kinds)
    total.freed += pair.freed; total.freedUnknown += pair.freedUnknown; total.beforeOver += pair.beforeOver; total.afterOver += pair.afterOver; total.afterOverUnknown += pair.afterOverUnknown; total.afterOverKnown += pair.afterOver - pair.afterOverUnknown
    lines.push(`${t - 1}->${t}: freed and scored ${pair.freed} (plate unknown ${pair.freedUnknown}); over 12 before ${pair.beforeOver}, after ${pair.afterOver} (plate unknown ${pair.afterOverUnknown})`)
  }
  console.log(lines.join('\n'))
  console.log(['', 'seed', 'grown', 'enclosed', 'speck'].map((name, k) => k ? `${name}: ${why[k][0]} scored, over 12 before ${why[k][1]}, after ${why[k][2]}` : '').filter(Boolean).join('\n'))
  console.log(['all', 'seed', 'grown', 'enclosed', 'speck'].map((name, k) => `${name} over 12 after: held on screen (drawing freed) ${shows[k][0]}, slid (backdrop colour off) ${shows[k][1]}, as close to both ${shows[k][2]}`).join('\n'))
  console.log(`over 12 after within 1, 2, 3 px of the kept mask: ${rim.join(', ')}`)
  console.log(['past held', 'within 1 px', 'within 2 px', 'past held or within 1 px', 'residual at t - 1 over 16 (plate known)', 'residual over 12 (known)', 'plate unknown', 'residual over 12 or within 1 px', 'residual over 12, within 1 px or past held', 'residual over 12 where the plate is trusted', 'residual over 16 trusted'].map((name, k) => `guard ${name}: ${guards[k][0]} freed, over 12 before ${guards[k][1]}, after ${guards[k][2]}`).join('\n'))
  console.log(`all: freed and scored ${total.freed} (plate unknown ${total.freedUnknown}); over 12 before (inside) ${total.beforeOver}, after (outside) ${total.afterOver}: plate known ${total.afterOverKnown}, unknown ${total.afterOverUnknown}`)
}

if (import.meta.url === `file://${process.argv[1]}` && stage === 'layers') {
  // layers <run before> <run after> <t,...> [x y w h]: the layer of frame t over flat magenta, before on the left and after
  // on the right, and between them the frame with what the after run no longer carries tinted green; half size for the
  // whole frame, full size (SCALE, 1) for a crop.
  await initOpenCV()
  mkdirSync(framedPictures, { recursive: true })
  const [x0, y0, cw, ch] = rest.length === 4 ? rest.map(Number) : [0, 0, W, H], S = Number(process.env.SCALE ?? (rest.length === 4 ? 1 : .5)), magenta = [255, 0, 255]
  for (const t of a3.split(',').map(Number)) {
    const l0 = readLayer(`${a1}/layer/f${t}.png`), l1 = readLayer(`${a2}/layer/f${t}.png`), rgba = readRgba(t)
    const ow = Math.round(cw * S), oh = Math.round(ch * S), stride = ow * 3 + 8, out = new Uint8Array(stride * oh * 3).fill(255)
    for (let y = 0; y < oh; y++) for (let x = 0; x < ow; x++) {
      const p = (y0 + Math.floor(y / S)) * W + x0 + Math.floor(x / S)
      const put = (k: number, rgb: number[]) => { const o = (y * stride + k * (ow + 4) + x) * 3; for (let c = 0; c < 3; c++) out[o + c] = Math.max(0, Math.min(255, Math.round(rgb[c]))) }
      put(0, [0, 1, 2].map(c => l0.alpha[p] * l0.color[p * 3 + 2 - c] + (1 - l0.alpha[p]) * magenta[c]))
      const gone = l0.alpha[p] - l1.alpha[p]
      put(1, [rgba[p * 4] * (1 - .6 * Math.max(0, gone)), Math.min(255, rgba[p * 4 + 1] + 160 * Math.max(0, gone)), rgba[p * 4 + 2] * (1 - .6 * Math.max(0, gone))])
      put(2, [0, 1, 2].map(c => l1.alpha[p] * l1.color[p * 3 + 2 - c] + (1 - l1.alpha[p]) * magenta[c]))
    }
    const file = `${framedPictures}/layers${process.env.TAG ?? ''}-f${t}${rest.length === 4 ? `-${x0}-${y0}` : ''}.png`
    await writeRgb(file, stride, oh, out)
    let before = 0, after = 0
    for (let p = 0; p < N; p++) { before += l0.alpha[p]; after += l1.alpha[p] }
    console.log(`${file}: layer alpha sum ${before.toFixed(0)} before, ${after.toFixed(0)} after`)
  }
}

if (import.meta.url === `file://${process.argv[1]}` && stage === 'band') {
  // band <masks dir> <new masks dir> [radius]: a framed masks dir with src/pixel-street.ts rimBand applied to every frame
  // (ONLY picks): the freed pixels within radius (1) px of the kept mask put back; resid.bin copied.
  const radius = Number(a3 ?? 1)
  mkdirSync(a2, { recursive: true })
  let total = 0
  for (const t of frameList()) {
    if (!existsSync(`${a1}/f${t}.mask.bin`)) continue
    const result = rimBand(new Uint8Array(readFileSync(`${a1}/f${t}.mask.bin`)), new Uint8Array(readFileSync(`${a1}/f${t}.freed.bin`)), W, H, radius)
    writeFileSync(`${a2}/f${t}.mask.bin`, result.mask)
    writeFileSync(`${a2}/f${t}.freed.bin`, result.freed)
    writeFileSync(`${a2}/f${t}.resid.bin`, readFileSync(`${a1}/f${t}.resid.bin`))
    total += result.back
  }
  console.log(`${a2}: ${total} freed pixels put back within ${radius} px of the kept mask`)
}
