// Usage: node --import tsx tests/reference/street-objects.ts evidence | prior <run> <name> | view <name> <t,...>
// Object priors for street-busy, in SCREEN coordinates: the drawings hold still on screen between redraws, so SAM 2.1
// tracks them on the frames as they are (work/reference/street-busy/objects/tools/discover.py), prompted from the redraws.
// evidence: per pair (t - 1, t) the redrawn pixels (src/pixel-street.ts redrawnPixels, the background being frame t - 1
//   moved by the backdrop's step, so no plate is read) as redrawn.bin (packed bits, frame t at t, frame 0 empty), and at
//   half resolution (960 x 540, a half pixel set when any of its 2 x 2 is) three prompt maps, one byte a pixel a frame:
//   transient.u8 (offline: redrawn into t and again within SPAN (4) frames, the drawing held at t), causal.u8 (redrawn
//   into t and not what any of the PAST (12) frames before showed at the same backdrop point, textured, so vacated
//   backdrop is not taken for a drawing; reads frames up to t only), scenery.u8 (certain backdrop at t: textured, the
//   backdrop's step from t - 1 explains it within 4 codes and holding still does not, all of the 2 x 2; frame 0 uses 1),
//   held.u8 (certain held drawing at t: textured, holding still on screen explains it within 4 codes and the backdrop's
//   step does not, over 12, all of the 2 x 2).
// prior <run> <name>: the tracker's objects (objects/<run>/obj<k>.i8, half resolution logits times 10, T x 540 x 960)
//   kept by src/pixel-street.ts keptObjects (their share of prompt points, SUPPORT 0.15, and more of them held still
//   on screen than sliding with the backdrop, held.u8 against scenery.u8, HOLDS=0 skips that; CAUSAL=1 decides at t from
//   frames up to t) and upsampled to full resolution, as
//   objects/prior-<name>/f<t>.u8 (0 to 255, the largest kept object's probability).
// view: the prior over the frame, for pictures.
import { mkdirSync, readFileSync, writeFileSync, existsSync } from 'node:fs'
import { BORDER_REPLICATE, CV_32FC1, CV_32FC3, INTER_CUBIC, INTER_LINEAR, Mat, WARP_INVERSE_MAP, initOpenCV, matFromArray, resize, warpAffine } from '@banou/opencv-wasm'
import { keptObjects, redrawnPixels } from '../../src/pixel-street.ts'
import { FRAMES, H, N, W, lumaOf, pictures, readBgr, readRgba, streetDir, writeRgb } from './street-common.ts'

await initOpenCV()
const [stage, a1, a2] = process.argv.slice(2)
const out = `${streetDir}/objects`, HW = W / 2, HH = H / 2, HN = HW * HH
mkdirSync(out, { recursive: true })
const path: { dx: number; dy: number }[] = JSON.parse(readFileSync(`${streetDir}/measure/path-refined.json`, 'utf8')).path
/** A float image (1 or 3 channels) moved so out(x, y) = image(x + sx, y + sy), cubic, edges replicated. */
const shifted = (image: Float32Array, channels: 1 | 3, sx: number, sy: number) => {
  using m = matFromArray(H, W, channels === 3 ? CV_32FC3 : CV_32FC1, image), r = new Mat(), tr = matFromArray(2, 3, 6, [1, 0, sx, 0, 1, sy])
  warpAffine(m, r, tr, { width: W, height: H }, INTER_CUBIC | WARP_INVERSE_MAP, BORDER_REPLICATE)
  return r.data32F.slice()
}
/** Frame `from` moved onto frame `to`'s grid along the backdrop's path (where the backdrop point shown at `to` was). */
const along = (image: Float32Array, channels: 1 | 3, from: number, to: number) => shifted(image, channels, path[from].dx - path[to].dx, path[from].dy - path[to].dy)
const half = (mask: Uint8Array, all: boolean) => {
  const o = new Uint8Array(HN)
  for (let y = 0; y < HH; y++) for (let x = 0; x < HW; x++) {
    const p = 2 * y * W + 2 * x, s = mask[p] + mask[p + 1] + mask[p + W] + mask[p + W + 1]
    o[y * HW + x] = Number(all ? s === 4 : s > 0)
  }
  return o
}
const textured = (l: Float32Array, p: number) => Math.max(Math.abs(l[p] - l[p + 1]), Math.abs(l[p] - l[p + W])) > 6

if (stage === 'evidence') {
  const span = Number(process.env.SPAN ?? 4), past = Number(process.env.PAST ?? 12), packed = N / 8
  const redrawn: Uint8Array[] = [new Uint8Array(N)], lumas: Float32Array[] = []
  const bits = new Uint8Array(FRAMES * packed), causal = new Uint8Array(FRAMES * HN), scenery = new Uint8Array(FRAMES * HN), held = new Uint8Array(FRAMES * HN)
  for (let t = 0; t < FRAMES; t++) {
    const frame = readBgr(t), l = lumaOf(frame)
    lumas.push(l)
    if (t > 0) {
      const previous = readBgr(t - 1), { mask, count } = redrawnPixels(previous, frame, along(previous, 3, t - 1, t), W, H)
      redrawn.push(mask)
      for (let p = 0; p < N; p++) if (mask[p]) bits[t * packed + (p >> 3)] |= 1 << (p & 7)
      // Causal prompt points: redrawn, and no earlier frame showed the same thing at this backdrop point.
      const seenBefore = new Uint8Array(N)
      for (let k = 2; k <= past && t - k >= 0; k++) {
        const moved = along(lumas[t - k], 1, t - k, t)
        for (let p = W; p < N - W; p++) if (mask[p] && textured(l, p) && Math.abs(l[p] - moved[p]) <= 4) seenBefore[p] = 1
      }
      causal.set(half(mask.map((v, p) => v & (1 - seenBefore[p])), false), t * HN)
    }
    const n = t > 0 ? t - 1 : 1, moved = along(lumas[n] ?? lumaOf(readBgr(n)), 1, n, t), other = lumas[n] ?? lumaOf(readBgr(n)), sure = new Uint8Array(N), still = new Uint8Array(N)
    for (let y = 1; y < H - 1; y++) for (let x = 1; x < W - 1; x++) {
      const p = y * W + x
      if (!textured(l, p)) continue
      if (Math.abs(l[p] - moved[p]) <= 4 && Math.abs(l[p] - other[p]) > 12) sure[p] = 1
      if (Math.abs(l[p] - other[p]) <= 4 && Math.abs(l[p] - moved[p]) > 12) still[p] = 1
    }
    scenery.set(half(sure, true), t * HN)
    held.set(half(still, true), t * HN)
    if (t >= past + 1) lumas[t - past - 1] = undefined as unknown as Float32Array
    if (t % 10 === 0) console.log(`f${t} evidence`)
  }
  const transient = new Uint8Array(FRAMES * HN)
  for (let t = 1; t < FRAMES; t++) {
    const held = new Uint8Array(N), r = redrawn[t]
    for (let p = 0; p < N; p++) if (r[p]) for (let k = 1; k <= span && t + k < FRAMES; k++) if (redrawn[t + k][p]) { held[p] = 1; break }
    transient.set(half(held, false), t * HN)
  }
  writeFileSync(`${out}/redrawn.bin`, bits)
  writeFileSync(`${out}/transient.u8`, transient)
  writeFileSync(`${out}/causal.u8`, causal)
  writeFileSync(`${out}/scenery.u8`, scenery)
  writeFileSync(`${out}/held.u8`, held)
  writeFileSync(`${out}/evidence.json`, JSON.stringify({ width: HW, height: HH, frames: FRAMES, span, past, path: 'measure/path-refined.json' }))
  const count = (a: Uint8Array) => a.reduce((s, v) => s + v, 0)
  console.log(`transient ${count(transient)}, causal ${count(causal)}, scenery ${count(scenery)}, held ${count(held)} half pixels over ${FRAMES} frames`)
}

/** Half resolution probabilities (0 to 255) up to full resolution, bilinear. */
const upsample = (small: Uint8Array) => {
  using m = matFromArray(HH, HW, CV_32FC1, Float32Array.from(small)), r = new Mat()
  resize(m, r, { width: W, height: H }, 0, 0, INTER_LINEAR)
  return Uint8Array.from(r.data32F, v => Math.max(0, Math.min(255, Math.round(v))))
}

if (stage === 'prior') {
  const run = `${out}/${a1}`, name = a2 ?? a1, meta = JSON.parse(readFileSync(`${run}/meta.json`, 'utf8')), K: number = meta.objects
  const causalMode = process.env.CAUSAL === '1', support = Number(process.env.SUPPORT ?? .15)
  const evidence = new Uint8Array(readFileSync(`${out}/${causalMode ? 'causal' : 'transient'}.u8`))
  // logits times 10 as signed bytes, to probabilities 0 to 255
  const objects = Array.from({ length: K }, (_, k) => { const raw = readFileSync(`${run}/obj${k}.i8`), l = new Int8Array(raw.buffer, raw.byteOffset, raw.byteLength); return Uint8Array.from(l, v => Math.round(255 / (1 + Math.exp(-v / 10)))) })
  const frameMasks = (k: number) => Array.from({ length: FRAMES }, (_, t) => objects[k].subarray(t * HN, (t + 1) * HN).map(v => Number(v >= 128)))
  const promptMaps = Array.from({ length: FRAMES }, (_, t) => evidence.subarray(t * HN, (t + 1) * HN))
  const held = new Uint8Array(readFileSync(`${out}/held.u8`)), scenery = new Uint8Array(readFileSync(`${out}/scenery.u8`)), perFrame = (a: Uint8Array) => Array.from({ length: FRAMES }, (_, t) => a.subarray(t * HN, (t + 1) * HN))
  const holds = process.env.HOLDS === '0' ? {} : { held: perFrame(held), backdrop: perFrame(scenery) }
  const kept = Array.from({ length: K }, (_, k) => keptObjects(frameMasks(k), promptMaps, HW, HH, { support, causal: causalMode, erosion: 3, minimum: 200, ...holds }))
  const dir = `${out}/prior-${name}`
  mkdirSync(dir, { recursive: true })
  const lines: string[] = []
  for (let k = 0; k < K; k++) lines.push(`object ${k}: kept from ${kept[k].keep.indexOf(1) < 0 ? 'never' : `frame ${kept[k].keep.indexOf(1)}`}, best share ${kept[k].share.toFixed(2)}, held ${kept[k].held}, sliding ${kept[k].sliding}`)
  for (let t = 0; t < FRAMES; t++) {
    const small = new Uint8Array(HN)
    for (let k = 0; k < K; k++) if (kept[k].keep[t]) { const o = objects[k].subarray(t * HN, (t + 1) * HN); for (let p = 0; p < HN; p++) if (o[p] > small[p]) small[p] = o[p] }
    writeFileSync(`${dir}/f${t}.u8`, upsample(small))
  }
  writeFileSync(`${dir}/objects.txt`, lines.join('\n') + '\n')
  console.log(lines.join('\n'))
}

if (stage === 'view') {
  const name = a1, frames = (a2 ?? '40,70,90').split(',').map(Number)
  mkdirSync(pictures, { recursive: true })
  for (const t of frames) {
    const rgba = readRgba(t), prior = new Uint8Array(readFileSync(`${out}/prior-${name}/f${t}.u8`)), rgb = new Uint8Array(N * 3)
    for (let p = 0; p < N; p++) {
      const on = prior[p] >= 128
      for (let c = 0; c < 3; c++) rgb[p * 3 + c] = on ? (c === 0 ? Math.min(255, rgba[p * 4] * .5 + 128) : rgba[p * 4 + c] * .5) : rgba[p * 4 + c]
    }
    const small = new Uint8Array(HN * 3)
    for (let y = 0; y < HH; y++) for (let x = 0; x < HW; x++) for (let c = 0; c < 3; c++) small[(y * HW + x) * 3 + c] = rgb[(2 * y * W + 2 * x) * 3 + c]
    await writeRgb(`${pictures}/objects-${name}-f${t}.png`, HW, HH, small)
  }
}
export {}
