// Usage: node --import tsx tests/reference/street-layers.ts plate <name> | masks <plate name> <masks name> | stats <plate name>
// street-busy's backdrop (sky, mountains and forest, one painting sliding about 11.5 px a frame to the left) as a plate in
// its own coordinates, and per frame the animated mask: every pixel the backdrop does not explain.
//
// plate: frames are lined up on the backdrop's path (work/reference/street-busy/measure/path.json, street-measure.ts
//   path; content at frame 50's (x, y) shows at frame t's (x + dx, y + dy)), each moved by its fractional offset with
//   OpenCV's cubic warp, and every atlas point takes the per channel median of the frames showing it, leaving out frames
//   where a prior says something stands in front. Three rounds: the prior is the segmenter's map (SEG, a
//   work/reference/street-busy/seg/<dir>, 0.5, grown 6 px); after each round a per frame lighting drift (median residual
//   on 64 px cells, over pixels the plate explains within 12 codes) is taken out and every pixel over 10 codes off the
//   plate (grown 2 px) joins the prior. Writes work/reference/street-busy/plate/<name>/: plate.f32 (atlas BGR floats),
//   clean.u8 (how many frames showed the point clear, capped 255), spread.u8 (4 x the median largest channel distance of
//   those frames to the plate, 255 where none), drift.f32 (frames x rows x columns x 3), plate.json.
// masks: per frame, the residual against the plate (max channel, drift taken out); animated where it is over HI (10)
//   codes, grown through pixels over LO (4) codes connected to those; pieces under MIN_AREA (24) px dropped; where the
//   plate never saw the point clear (clean under CLEAN, 2), the segmenter's vote over 0.5 decides. Writes
//   work/reference/street-busy/masks/<masks name>/f<t>.mask.bin (1 animated) and f<t>.resid.bin (residual codes, capped
//   255, 255 where unknown).
// stats: the residual's spread on pixels the plate should explain (segmenter under 0.05, well clear of anything else).
// refine <plate name> <masks name>: each frame registered against the plate (translation, Gauss-Newton on luma over the
//   pixels the masks call backdrop, textured, residual under 10 codes, three steps), written as
//   work/reference/street-busy/measure/path-refined.json in path.json's shape; PATH_FILE=<file> makes any stage use it.
import { mkdirSync, readFileSync, writeFileSync, existsSync } from 'node:fs'
import { BORDER_REPLICATE, CV_32FC3, CV_8UC1, INTER_CUBIC, MORPH_ELLIPSE, Mat, WARP_INVERSE_MAP, dilate, getStructuringElement, initOpenCV, matFromArray, warpAffine } from '@banou/opencv-wasm'
import { effectReach, freeFramed, growUnreliable, unlikePlate, heldOverBackdrop, insertSorted, priorWithoutWalls, redrawnPixels, residualMask, selectMedian, sortedMedian, trustedPoint, unreliableEvidence, worldAgreement } from '../../src/pixel-street.ts'
import { freeOptions, loadDrift, unlit, unlitFrames, worldFrames, worldOptions } from './street-framed.ts'
import { FRAMES, H, N, W, frameList, readBgr, streetDir } from './street-common.ts'

await initOpenCV()
const [stage, name = 'p1', second = 'm1'] = process.argv.slice(2)
type Step = { dx: number; dy: number }
const pathFile = process.env.PATH_FILE ?? `${streetDir}/measure/path.json`
const path: Step[] = existsSync(pathFile) ? JSON.parse(readFileSync(pathFile, 'utf8')).path.map((p: Step) => ({ dx: p.dx, dy: p.dy }))
  : Array.from({ length: FRAMES }, (_, t) => ({ dx: -11.51 * (t - 50), dy: 0 }))
// Atlas: point (u, v) shows at frame t's (u + ax + dx(t), v + ay + dy(t)).
let ax = Math.floor(-Math.max(...path.map(p => p.dx))) - 3, ay = Math.floor(-Math.max(...path.map(p => p.dy))) - 3
let AW = Math.ceil(W - 1 - Math.min(...path.map(p => p.dx)) - ax) + 4, AH = Math.ceil(H - 1 - Math.min(...path.map(p => p.dy)) - ay) + 4, AN = AW * AH
const CELL = 64, CX = Math.ceil(W / CELL), CY = Math.ceil(H / CELL)

/** A 3 channel float image moved by a translation: out(x, y) = image(x + sx, y + sy), cubic, edges replicated. */
const shifted = (image: Float32Array, w: number, h: number, sx: number, sy: number, ow: number, oh: number) => {
  using m = matFromArray(h, w, CV_32FC3, image), r = new Mat(), tr = matFromArray(2, 3, 6, [1, 0, sx, 0, 1, sy])
  warpAffine(m, r, tr, { width: ow, height: oh }, INTER_CUBIC | WARP_INVERSE_MAP, BORDER_REPLICATE)
  return r.data32F.slice()
}
/** The plate rendered into frame t's grid. */
export const renderBackdrop = (plate: Float32Array, t: number) => shifted(plate, AW, AH, -(ax + path[t].dx), -(ay + path[t].dy), W, H)
const grow = (mask: Uint8Array, radius: number) => {
  if (radius <= 0) return mask
  using m = matFromArray(H, W, CV_8UC1, mask), r = new Mat(), k = getStructuringElement(MORPH_ELLIPSE, { width: 2 * radius + 1, height: 2 * radius + 1 })
  dilate(m, r, k)
  return r.data.slice()
}
const driftField = (drift: Float32Array, t: number) => {
  const out = new Float32Array(N * 3), base = t * CY * CX * 3
  const col = (x: number) => Math.max(0, Math.min(CX - 1.001, (x + .5) / CELL - .5)), row = (y: number) => Math.max(0, Math.min(CY - 1.001, (y + .5) / CELL - .5))
  for (let y = 0; y < H; y++) {
    const gy = row(y), iy = Math.floor(gy), fy = gy - iy
    for (let x = 0; x < W; x++) {
      const gx = col(x), ix = Math.floor(gx), fx = gx - ix, k00 = base + (iy * CX + ix) * 3, k10 = k00 + 3, k01 = k00 + CX * 3, k11 = k01 + 3, o = (y * W + x) * 3
      for (let c = 0; c < 3; c++) out[o + c] = (1 - fy) * ((1 - fx) * drift[k00 + c] + fx * drift[k10 + c]) + fy * ((1 - fx) * drift[k01 + c] + fx * drift[k11 + c])
    }
  }
  return out
}
const segPrior = (t: number) => {
  const dir = process.env.SEG ?? 'isnet720f', file = `${streetDir}/seg/${dir}/f${t}.mean.bin`
  if (dir === 'none' || !existsSync(file)) return new Uint8Array(N)
  return Uint8Array.from(readFileSync(file), v => Number(v >= 128))
}

/** OBJECTS=<name>: the tracker's object prior (tests/reference/street-objects.ts prior), 1 where an object is at t. */
const objectPrior = (t: number) => {
  const dir = process.env.OBJECTS
  if (!dir) return new Uint8Array(N)
  return Uint8Array.from(readFileSync(`${streetDir}/objects/prior-${dir}/f${t}.u8`), v => Number(v >= 128))
}
const causal = process.env.CAUSAL === '1'

if (stage === 'plate') {
  const out = `${streetDir}/plate/${name}`
  mkdirSync(out, { recursive: true })
  // Round 0's prior: the segmenter, the object prior (OBJECTS, grown OBJ_GROW (4) px), and (HELD=1) textured pixels that
  // hold still on screen across a neighbouring pair while the backdrop's own step does not explain them (a drawing held
  // in front), grown by HELD_GROW (8) px. CAUSAL=1 compares with the frame before only.
  const heldPrior = (t: number) => {
    const out = new Uint8Array(N)
    if (process.env.HELD !== '1') return out
    const lumaAt = (u: number) => { const f = readBgr(u), l = new Float32Array(N); for (let p = 0; p < N; p++) l[p] = .0722 * f[p * 3] + .7152 * f[p * 3 + 1] + .2126 * f[p * 3 + 2]; return l }
    const a = lumaAt(t)
    for (const s of causal ? [t - 1] : [t - 1, t + 1]) {
      if (s < 0 || s >= FRAMES) continue
      const b = lumaAt(s), step = path[s].dx - path[t].dx
      for (let y = 1; y < H - 1; y++) for (let x = 1; x < W - 1; x++) {
        const p = y * W + x, sx = x + step, ix = Math.floor(sx), fx = sx - ix
        if (ix < 0 || ix + 1 >= W) continue
        const moved = (1 - fx) * b[y * W + ix] + fx * b[y * W + ix + 1]
        if (Math.max(Math.abs(a[p] - a[p + 1]), Math.abs(a[p] - a[p + W])) > 6 && Math.abs(a[p] - b[p]) < 3 && Math.abs(a[p] - moved) > 12) out[p] = 1
      }
    }
    return grow(out, Number(process.env.HELD_GROW ?? 8))
  }
  const objGrow = Number(process.env.OBJ_GROW ?? 4), priorMasks = process.env.PRIOR_MASKS
  // PRIOR_MASKS=<masks dir>: round 0's prior is instead a finished candidate's masks (f<t>.mask.bin) grown by PRIOR_GROW
  // (2) px, so backdrop a spilled prior hid on every frame (the atlas left end) and the framed backdrop the masks freed
  // become clear samples; the drift is then measured outside those masks rather than outside the segmenter's vote.
  // PRIOR_UNION=1 keeps the usual prior too, less what the masks' framed step freed (f<t>.freed.bin): a hole the masks
  // left in a drawing (pale fur the residual missed) stays covered, and only the freed backdrop becomes a sample.
  let prior = Array.from({ length: FRAMES }, (_, t) => {
    const usual = () => { const s = grow(segPrior(t), 6), h = heldPrior(t), o = grow(objectPrior(t), objGrow); return s.map((v, p) => v | h[p] | o[p]) }
    if (!priorMasks) return usual()
    const masked = grow(new Uint8Array(readFileSync(`${priorMasks}/f${t}.mask.bin`)), Number(process.env.PRIOR_GROW ?? 2))
    if (process.env.PRIOR_UNION !== '1') return masked
    const freedFile = `${priorMasks}/f${t}.freed.bin`, freed = existsSync(freedFile) ? readFileSync(freedFile) : new Uint8Array(N), other = usual()
    return masked.map((v, p) => v | (other[p] & Number(!freed[p])))
  })
  const firstPrior = prior.slice()
  let drift = new Float32Array(FRAMES * CY * CX * 3), plate = new Float32Array(AN * 3), clean = new Uint8Array(AN), spread = new Uint8Array(AN), seenCount = new Uint8Array(AN)
  const rounds = Number(process.env.ROUNDS ?? 3)
  // CAUSAL=1: the plate frame t sees is built from frames 0 to t only (a running median per point, samples in time order),
  // kept per frame on its aligned grid (aligned[t](i, j) shows atlas (i - ix[t], j - iy[t])): colour times 64 as 16 bits,
  // and the clean count, the seen count and the spread up to t.
  const ix = path.map(p => Math.floor(ax + p.dx)), iy = path.map(p => Math.floor(ay + p.dy))
  const perFrame = causal ? Array.from({ length: FRAMES }, () => ({ color: new Uint16Array(N * 3), clean: new Uint8Array(N), seen: new Uint8Array(N), spread: new Uint8Array(N).fill(255) })) : []
  /** Frame t's plate on its own grid, drift not added, and whether it is known there (clean at least once). */
  const plateInFrame = (t: number) => {
    if (!causal) {
      const knownAtlas = new Float32Array(AN * 3)
      for (let k = 0; k < AN * 3; k++) knownAtlas[k] = clean[k / 3 | 0] > 0 ? 1 : 0
      return { b: renderBackdrop(plate, t), seen: renderBackdrop(knownAtlas, t) }
    }
    const f = perFrame[t], color = Float32Array.from(f.color, v => v / 64), known = new Float32Array(N * 3), sx = -(ax + path[t].dx - ix[t]), sy = -(ay + path[t].dy - iy[t])
    for (let p = 0; p < N; p++) known[p * 3] = known[p * 3 + 1] = known[p * 3 + 2] = f.clean[p] > 0 ? 1 : 0
    return { b: shifted(color, W, H, sx, sy, W, H), seen: shifted(known, W, H, sx, sy, W, H) }
  }
  for (let round = 0; round < rounds; round++) {
    const began = performance.now(), last = round + 1 === rounds
    // Each frame lined up on the atlas's pixel grid, lighting drift taken out.
    const aligned = Array.from({ length: FRAMES }, (_, t) => {
      if (t === FRAMES - 1) console.log(`round ${round}: aligning ${((performance.now() - began) / 1000).toFixed(0)} s`)
      const f = readBgr(t), d = driftField(drift, t), g = new Float32Array(N * 3)
      for (let k = 0; k < g.length; k++) g[k] = f[k] - d[k]
      return shifted(g, W, H, ax + path[t].dx - ix[t], ay + path[t].dy - iy[t], W, H)
    })
    // Per atlas row: every frame's matching row copied side by side (locality), then per point a median by selection.
    const rows = new Float32Array(FRAMES * AW * 3), flags = new Uint8Array(FRAMES * AW), values = new Float32Array(FRAMES)
    const sortedClean = [0, 1, 2].map(() => new Float32Array(FRAMES)), sortedAll = [0, 1, 2].map(() => new Float32Array(FRAMES)), cleanFrames = new Int32Array(FRAMES)
    for (let v = 0; v < AH; v++) {
      flags.fill(0)
      for (let t = 0; t < FRAMES; t++) {
        const y = v + iy[t]
        if (y < 2 || y >= H - 2) continue
        const a = aligned[t], pr = prior[t]
        for (let u = Math.max(0, 2 - ix[t]); u < AW && u + ix[t] < W - 2; u++) {
          const p = y * W + u + ix[t], o = (t * AW + u) * 3
          rows[o] = a[p * 3]; rows[o + 1] = a[p * 3 + 1]; rows[o + 2] = a[p * 3 + 2]
          flags[t * AW + u] = pr[p] ? 2 : 1
        }
      }
      for (let u = 0; u < AW; u++) {
        const q = v * AW + u
        let n = 0, m = 0
        for (let t = 0; t < FRAMES; t++) { const f = flags[t * AW + u]; if (f === 1) n++; if (f) m++ }
        clean[q] = Math.min(255, n); seenCount[q] = Math.min(255, m)
        for (let c = 0; c < 3; c++) {
          let k = 0
          for (let t = 0; t < FRAMES; t++) { const f = flags[t * AW + u]; if (f === 1 || (n === 0 && f)) values[k++] = rows[(t * AW + u) * 3 + c] }
          plate[q * 3 + c] = k ? selectMedian(values, k) : 0
        }
        // Spread: the median over the clean frames of the largest channel distance to the plate (how much they agree).
        let k = 0
        for (let t = 0; t < FRAMES; t++) {
          if (flags[t * AW + u] !== 1) continue
          const o = (t * AW + u) * 3
          values[k++] = Math.max(Math.abs(rows[o] - plate[q * 3]), Math.abs(rows[o + 1] - plate[q * 3 + 1]), Math.abs(rows[o + 2] - plate[q * 3 + 2]))
        }
        spread[q] = k ? Math.min(255, Math.round(4 * selectMedian(values, k))) : 255
        if (!causal) continue
        // The same up to each frame that sees the point: a running median of the clean samples (of every sample while none
        // was clean), written where frame t shows the point.
        let nc = 0, na = 0
        for (let t = 0; t < FRAMES; t++) {
          const f = flags[t * AW + u]
          if (!f) continue
          const o = (t * AW + u) * 3
          for (let c = 0; c < 3; c++) insertSorted(sortedAll[c], na, rows[o + c])
          na++
          if (f === 1) { for (let c = 0; c < 3; c++) insertSorted(sortedClean[c], nc, rows[o + c]); cleanFrames[nc++] = t }
          const y = v + iy[t], p = y * W + u + ix[t], at = perFrame[t], median = [0, 0, 0]
          for (let c = 0; c < 3; c++) { median[c] = nc ? sortedMedian(sortedClean[c], nc) : sortedMedian(sortedAll[c], na); at.color[p * 3 + c] = Math.max(0, Math.min(65535, Math.round(median[c] * 64))) }
          at.clean[p] = Math.min(255, nc); at.seen[p] = Math.min(255, na)
          if (last && nc) {
            for (let i = 0; i < nc; i++) { const r = (cleanFrames[i] * AW + u) * 3; values[i] = Math.max(Math.abs(rows[r] - median[0]), Math.abs(rows[r + 1] - median[1]), Math.abs(rows[r + 2] - median[2])) }
            at.spread[p] = Math.min(255, Math.round(4 * selectMedian(values, nc)))
          }
        }
      }
    }
    console.log(`round ${round}: medians done ${((performance.now() - began) / 1000).toFixed(0)} s`)
    // Drift and the next prior from this round's plate (CAUSAL=1: each frame against its own plate up to it).
    aligned.length = 0
    const nextPrior: Uint8Array[] = [], nextDrift = new Float32Array(FRAMES * CY * CX * 3)
    for (let t = 0; t < FRAMES; t++) {
      const { b, seen } = plateInFrame(t), f = readBgr(t), d = driftField(drift, t)
      const cells: number[][][] = Array.from({ length: CX * CY }, () => [[], [], []])
      const off = new Uint8Array(N), seg = priorMasks ? firstPrior[t] : segPrior(t)
      for (let p = 0; p < N; p++) {
        let e = 0
        for (let c = 0; c < 3; c++) e = Math.max(e, Math.abs(f[p * 3 + c] - d[p * 3 + c] - b[p * 3 + c]))
        // Only a point the plate knows can be called off it; an unknown one stays open to the next round (else it never clears).
        off[p] = Number(e > 10 && seen[p * 3] >= .99)
        if (e < 12 && !seg[p] && seen[p * 3] >= .99) {
          const k = ((p / W | 0) / CELL | 0) * CX + ((p % W) / CELL | 0)
          if (p % 3 === 0) for (let c = 0; c < 3; c++) cells[k][c].push(f[p * 3 + c] - b[p * 3 + c])
        }
      }
      const global = [0, 1, 2].map(c => { const all = cells.flatMap(k => k[c]).sort((a, b) => a - b); return all.length ? all[all.length >> 1] : 0 })
      for (let k = 0; k < CX * CY; k++) for (let c = 0; c < 3; c++) {
        const list = cells[k][c].sort((a, b) => a - b)
        nextDrift[(t * CY * CX + k) * 3 + c] = list.length >= 40 ? list[list.length >> 1] : global[c]
      }
      nextPrior.push(grow(off, 2))
    }
    let covered = 0, never = 0
    for (let q = 0; q < AN; q++) { if (clean[q]) covered++; else never++ }
    console.log(`round ${round}: ${covered} atlas points seen clear, ${never} never (${AW} x ${AH}), ${((performance.now() - began) / 1000).toFixed(0)} s`)
    drift = nextDrift
    if (round + 1 < rounds) prior = nextPrior.map((v, t) => v.map((x, p) => x | firstPrior[t][p]))
  }
  writeFileSync(`${out}/plate.f32`, new Uint8Array(plate.buffer))
  writeFileSync(`${out}/clean.u8`, clean)
  writeFileSync(`${out}/seen.u8`, seenCount)
  writeFileSync(`${out}/spread.u8`, spread)
  writeFileSync(`${out}/drift.f32`, new Uint8Array(drift.buffer))
  if (causal) {
    mkdirSync(`${out}/causal`, { recursive: true })
    for (let t = 0; t < FRAMES; t++) {
      const f = perFrame[t]
      writeFileSync(`${out}/causal/f${t}.color.u16`, new Uint8Array(f.color.buffer))
      writeFileSync(`${out}/causal/f${t}.counts.u8`, Buffer.concat([f.clean, f.seen, f.spread]))
    }
  }
  writeFileSync(`${out}/plate.json`, JSON.stringify({ atlas: { x: ax, y: ay, width: AW, height: AH }, cell: CELL, columns: CX, rows: CY, path, seg: process.env.SEG ?? 'isnet720f', objects: process.env.OBJECTS ?? null, objGrow, priorMasks: priorMasks ?? null, priorGrow: priorMasks ? Number(process.env.PRIOR_GROW ?? 2) : null, priorUnion: process.env.PRIOR_UNION === '1', held: process.env.HELD === '1', heldGrow: Number(process.env.HELD_GROW ?? 8), rounds, causal, grid: causal ? { ix, iy } : null }, null, 1))
}

const lumaOf3 = (f: Float32Array) => { const o = new Float32Array(N); for (let p = 0; p < N; p++) o[p] = .0722 * f[p * 3] + .7152 * f[p * 3 + 1] + .2126 * f[p * 3 + 2]; return o }
const readSeg = (t: number) => {
  const dir = process.env.SEG ?? 'isnet720f', file = `${streetDir}/seg/${dir}/f${t}.mean.bin`
  return dir === 'none' || !existsSync(file) ? new Uint8Array(N) : new Uint8Array(readFileSync(file))
}
/** A built plate, and its own path and atlas made the ones every render uses. */
const loadPlate = (plateName: string) => {
  const dir = `${streetDir}/plate/${plateName}`, raw = readFileSync(`${dir}/plate.f32`), draw = readFileSync(`${dir}/drift.f32`)
  const info = JSON.parse(readFileSync(`${dir}/plate.json`, 'utf8'))
  path.splice(0, path.length, ...info.path.map((p: Step) => ({ dx: p.dx, dy: p.dy })))
  ax = info.atlas.x; ay = info.atlas.y; AW = info.atlas.width; AH = info.atlas.height; AN = AW * AH
  return {
    dir, causal: !!info.causal, grid: info.grid as { ix: number[]; iy: number[] } | null,
    spread: existsSync(`${dir}/spread.u8`) ? new Uint8Array(readFileSync(`${dir}/spread.u8`)) : new Uint8Array(AN),
    seen: existsSync(`${dir}/seen.u8`) ? new Uint8Array(readFileSync(`${dir}/seen.u8`)) : null,
    plate: new Float32Array(raw.buffer, raw.byteOffset, raw.byteLength / 4).slice(),
    clean: new Uint8Array(readFileSync(`${dir}/clean.u8`)),
    drift: new Float32Array(draw.buffer, draw.byteOffset, draw.byteLength / 4).slice(),
  }
}
/**
 * Whether a plate point is unreliable. TRUST=1: src/pixel-street.ts trustedPoint (RELIABLE (6) clean frames, or SHARE
 * (0.5) of the frames that see it, and a spread up to SPREAD (2.5) codes). Otherwise the older rule: fewer than RELIABLE
 * (4) clean frames or a spread over SPREAD (4).
 */
const unreliablePoint = (clean: number, seen: number, spread: number) => {
  if (process.env.TRUST === '1') return !trustedPoint(clean, seen, spread / 4, { reliable: Number(process.env.RELIABLE ?? 6), share: Number(process.env.SHARE ?? .5), spread: Number(process.env.SPREAD ?? 2.5) })
  return spread > 4 * Number(process.env.SPREAD ?? 4) || clean < Number(process.env.RELIABLE ?? 4)
}
/**
 * The plate as frame t sees it: the backdrop on t's grid with the drift added, where the plate knows the point (seen
 * clear CLEAN (2) times) and where it is unreliable. A causal plate (built with CAUSAL=1) gives t its plate from frames
 * 0 to t; otherwise the plate of the whole shot.
 */
const plateAt = (loaded: ReturnType<typeof loadPlate>, t: number) => {
  const minimum = Number(process.env.CLEAN ?? 2), d = driftField(loaded.drift, t)
  let b: Float32Array, known: Float32Array, bad: Float32Array
  if (loaded.causal && process.env.WHOLE_PLATE !== '1') {
    const { ix, iy } = loaded.grid!, raw = readFileSync(`${loaded.dir}/causal/f${t}.color.u16`), counts = readFileSync(`${loaded.dir}/causal/f${t}.counts.u8`)
    const color = new Uint16Array(raw.buffer, raw.byteOffset, raw.byteLength / 2), sx = -(ax + path[t].dx - ix[t]), sy = -(ay + path[t].dy - iy[t])
    const k3 = new Float32Array(N * 3), b3 = new Float32Array(N * 3)
    for (let p = 0; p < N; p++) {
      const clean = counts[p], seen = counts[N + p], spread = counts[2 * N + p]
      k3[p * 3] = k3[p * 3 + 1] = k3[p * 3 + 2] = clean >= minimum ? 1 : 0
      b3[p * 3] = b3[p * 3 + 1] = b3[p * 3 + 2] = seen && unreliablePoint(clean, seen, spread) ? 1 : 0
    }
    b = shifted(Float32Array.from(color, v => v / 64), W, H, sx, sy, W, H); known = shifted(k3, W, H, sx, sy, W, H); bad = shifted(b3, W, H, sx, sy, W, H)
  } else {
    const knownAtlas = new Float32Array(AN * 3), badAtlas = new Float32Array(AN * 3)
    for (let q = 0; q < AN; q++) {
      knownAtlas[q * 3] = knownAtlas[q * 3 + 1] = knownAtlas[q * 3 + 2] = loaded.clean[q] >= minimum ? 1 : 0
      badAtlas[q * 3] = badAtlas[q * 3 + 1] = badAtlas[q * 3 + 2] = unreliablePoint(loaded.clean[q], loaded.seen ? loaded.seen[q] : 255, loaded.spread[q]) ? 1 : 0
    }
    b = renderBackdrop(loaded.plate, t); known = renderBackdrop(knownAtlas, t); bad = renderBackdrop(badAtlas, t)
  }
  for (let k = 0; k < N * 3; k++) b[k] += d[k]
  const ok = new Uint8Array(N), unreliable = new Uint8Array(N)
  for (let p = 0; p < N; p++) { ok[p] = Number(known[p * 3] >= .99); unreliable[p] = Number(bad[p * 3] > .5 || !ok[p]) }
  return { backdrop: b, ok, unreliable }
}
/** Frame t's residual against the plate (max channel), and whether the plate knows the point (seen clear CLEAN times). */
const residual = (loaded: ReturnType<typeof loadPlate>, t: number, frame = readBgr(t)) => {
  const { backdrop: b, ok, unreliable } = plateAt(loaded, t), e = new Float32Array(N)
  for (let p = 0; p < N; p++) {
    let m = 0
    for (let c = 0; c < 3; c++) m = Math.max(m, Math.abs(frame[p * 3 + c] - b[p * 3 + c]))
    e[p] = m
  }
  return { e, ok, unreliable, backdrop: b }
}

if (stage === 'stats') {
  const loaded = loadPlate(name), lines: string[] = []
  for (const t of [10, 30, 50, 70, 90]) {
    const { e, ok } = residual(loaded, t), seg = readFileSync(`${streetDir}/seg/isnet720f/f${t}.mean.bin`), clear = grow(Uint8Array.from(seg, v => Number(v > 12)), 12)
    const list: number[] = []
    for (let p = 0; p < N; p++) if (ok[p] && !clear[p]) list.push(e[p])
    list.sort((a, b) => a - b)
    const q = (f: number) => list[Math.floor(f * (list.length - 1))].toFixed(2)
    lines.push(`f${t}: ${list.length} px clear of figures: residual median ${q(.5)} p90 ${q(.9)} p99 ${q(.99)} p99.9 ${q(.999)}; over 4: ${list.filter(v => v > 4).length}, over 10: ${list.filter(v => v > 10).length}`)
    console.log(lines.at(-1))
  }
}

/**
 * The neighbouring frames the mask rules (WALLS, GROW_UNRELIABLE, HELD_OVER) read around frame t: NEIGHBOURS=<offsets>
 * (default -1,1, which reads t + 1, the frame the interpolation test predicts from mask t); CAUSAL=1 reads t - 1 only.
 */
const neighbourFrames = (t: number) => (causal ? [-1] : (process.env.NEIGHBOURS ?? '-1,1').split(',').map(Number)).map(o => t + o).filter(n => n >= 0 && n < FRAMES)

if (stage === 'masks') {
  const loaded = loadPlate(name), out = `${streetDir}/masks/${second}`
  mkdirSync(out, { recursive: true })
  const HI = Number(process.env.HI ?? 10), LO = Number(process.env.LO ?? 4), MIN_AREA = Number(process.env.MIN_AREA ?? 24)
  let drifts: ReturnType<typeof loadDrift> | undefined, images: Uint8Array[] | undefined
  for (const t of frameList()) {
    // Where the plate does not know the point, the segmenter and the object prior (OBJECTS) decide. WALLS=1: except
    // where the neighbouring frames show the pixel sliding with the backdrop (a wall of unreliableEvidence below), so a
    // prior that spilled onto backdrop the plate knows too little about (the atlas ends) does not put it in the layer.
    const { e, ok, unreliable } = residual(loaded, t), objects = objectPrior(t), seg = segPrior(t), priorHere = seg.map((v, p) => v | objects[p])
    const neighbourLumas = () => neighbourFrames(t).map(n => ({ luma: lumaOf3(readBgr(n)), dx: path[n].dx - path[t].dx, dy: path[n].dy - path[t].dy }))
    const early = process.env.WALLS === '1' ? unreliableEvidence(lumaOf3(readBgr(t)), neighbourLumas(), unreliable, W, H) : null
    const { mask, dropped: removed } = residualMask(e, ok, early ? priorWithoutWalls(priorHere, early) : priorHere, W, H, { high: HI, low: LO, minArea: MIN_AREA })
    // HELD_OVER=1: a pixel the mask left out that holds still on screen against a neighbouring frame (t - 1 only with
    // CAUSAL=1) while the backdrop there would have changed (src/pixel-street.ts heldOverBackdrop, both plate renders
    // trusted) is a held drawing, flat cloth or fur the residual missed; it joins the mask.
    // The owner's interpolation test (street-extract.ts interp) predicts frame t + 1 from mask t, so a rule here reading
    // t + 1 (HELD_OVER, WALLS and GROW_UNRELIABLE with the default NEIGHBOURS) is scored on its own input: on run 031
    // HELD_OVER alone took the test from 511,361 to 412,885 px over 12 codes, and reading t - 2 instead of t + 1 gives
    // 500,254. NEIGHBOURS=-1,-2 is the honest setting.
    let heldOver = 0
    if (process.env.HELD_OVER === '1') {
      const frame = readBgr(t), here = plateAt(loaded, t)
      for (const n of neighbourFrames(t)) {
        const there = plateAt(loaded, n), eligible = here.unreliable.map((v, p) => Number(!v && !there.unreliable[p] && !mask[p]))
        const found = heldOverBackdrop(frame, readBgr(n), here.backdrop, there.backdrop, eligible)
        for (let p = 0; p < N; p++) if (found[p] && !mask[p]) { mask[p] = 1; heldOver++ }
      }
    }
    // GROW_UNRELIABLE=1: where the plate cannot be trusted (unreliablePoint), the residual says nothing, so the neighbouring
    // frames decide (src/pixel-street.ts unreliableEvidence: seeds are drawings held still on screen, walls backdrop the
    // step explains; CAUSAL=1 reads frame t - 1 only), and the mask grows from its drawings through every other
    // unreliable pixel (growUnreliable), only inside the object and segmenter prior grown WITHIN px when WITHIN is set.
    let grownUnreliable = 0
    if (process.env.GROW_UNRELIABLE === '1') {
      const candidates = unreliable.map((v, p) => v & (1 - mask[p]))
      const state = early ?? unreliableEvidence(lumaOf3(readBgr(t)), neighbourLumas(), candidates, W, H)
      const allowed = process.env.WITHIN ? grow(priorHere, Number(process.env.WITHIN)) : undefined
      grownUnreliable = growUnreliable(mask, state, unreliable, W, H, allowed)
    }
    // SEEDS=1: a textured pixel the mask left out that holds still on screen against BOTH neighbouring frames while the
    // backdrop's step explains it against neither is a held drawing's line (the plate there learned the drawing); it
    // joins the mask when its piece reaches MIN_AREA with the mask it touches.
    let seeded = 0
    if (process.env.SEEDS === '1' && t > 0 && t + 1 < FRAMES) {
      const here = lumaOf3(readBgr(t)), votes = new Uint8Array(N)
      for (const n of [t - 1, t + 1]) {
        const other = lumaOf3(readBgr(n)), step = path[n].dx - path[t].dx, stepY = path[n].dy - path[t].dy
        for (let y = 2; y < H - 2; y++) for (let x = 2; x < W - 2; x++) {
          const p = y * W + x
          if (mask[p] || Math.max(Math.abs(here[p] - here[p + 1]), Math.abs(here[p] - here[p + W])) <= 6) continue
          const sx = x + step, sy = y + stepY, ix = Math.floor(sx), iy = Math.floor(sy), fx = sx - ix, fy = sy - iy
          if (ix < 0 || iy < 0 || ix + 1 >= W || iy + 1 >= H) continue
          const q = iy * W + ix, moved = (1 - fy) * ((1 - fx) * other[q] + fx * other[q + 1]) + fy * ((1 - fx) * other[q + W] + fx * other[q + W + 1])
          if (Math.abs(here[p] - other[p]) <= 4 && Math.abs(here[p] - moved) > 12) votes[p]++
        }
      }
      const added: number[] = []
      for (let p = 0; p < N; p++) if (votes[p] === 2) { mask[p] = 1; added.push(p) }
      // pieces (seeds with the mask they touch) under MIN_AREA go again
      const seen = new Uint8Array(N)
      for (const s0 of added) {
        if (seen[s0]) continue
        const piece = [s0]
        seen[s0] = 1
        for (let i = 0; i < piece.length; i++) {
          const p = piece[i], x = p % W
          for (const q of [x > 0 ? p - 1 : -1, x < W - 1 ? p + 1 : -1, p - W, p + W]) if (q >= 0 && q < N && mask[q] && !seen[q]) { seen[q] = 1; piece.push(q) }
        }
        if (piece.length < MIN_AREA) { for (const p of piece) mask[p] = 0 } else seeded += piece.filter(p => votes[p] === 2).length
      }
    }
    // FILL=1: a hole in the mask (background enclosed by it, not touching the frame's edge) is filled when most of it lies
    // where the plate is unreliable (its clean frames disagree by over SPREAD codes, or under RELIABLE of them), or where
    // the segmenter votes over FILL_SEG (0.6) for most of it; framed background the plate knows well stays out.
    let filled = 0
    if (process.env.FILL === '1') {
      const spreadMax = 4 * Number(process.env.SPREAD ?? 4), reliable = Number(process.env.RELIABLE ?? 4), segCut = 255 * Number(process.env.FILL_SEG ?? .6)
      const unreliableAtlas = new Float32Array(AN * 3)
      for (let q = 0; q < AN; q++) unreliableAtlas[q * 3] = unreliableAtlas[q * 3 + 1] = unreliableAtlas[q * 3 + 2] = loaded.spread[q] > spreadMax || loaded.clean[q] < reliable ? 1 : 0
      const unreliable = renderBackdrop(unreliableAtlas, t), soft = readSeg(t), seen = new Uint8Array(N)
      for (let s = 0; s < N; s++) {
        if (mask[s] || seen[s]) continue
        const piece = [s]
        let border = false, bad = 0, voted = 0
        seen[s] = 1
        for (let i = 0; i < piece.length; i++) {
          const p = piece[i], x = p % W, y = p / W | 0
          if (x === 0 || y === 0 || x === W - 1 || y === H - 1) border = true
          if (unreliable[p * 3] > .5 || !ok[p]) bad++
          if (soft[p] > segCut) voted++
          for (const q of [x > 0 ? p - 1 : -1, x < W - 1 ? p + 1 : -1, p - W, p + W]) if (q >= 0 && q < N && !mask[q] && !seen[q]) { seen[q] = 1; piece.push(q) }
        }
        if (!border && (bad > piece.length / 2 || voted > piece.length / 2)) { for (const p of piece) mask[p] = 1; filled += piece.length }
      }
    }
    // FRAMED=1: backdrop left in the mask (framed between figures and limbs, or where a prior spilled onto scenery the
    // plate never saw clear) is freed. Every masked pixel's patch is looked up where its world point went on every other
    // frame but t + 1 (tests/reference/street-framed.ts otherFrames; FRAMED_SKIP=k also leaves out t + 2 to t + k), drift
    // taken out (src/pixel-street.ts worldAgreement), and what shows the backdrop there leaves the mask, with the flat
    // pixels next to it that the trusted plate agrees with (freeFramed). Knobs FRAMED_*; f<t>.freed.bin is written.
    // What an effect animated on ones may reach is never freed (src/pixel-street.ts effectReach on the redraws of the
    // pairs t - 2 to t - 1 and t - 1 to t, FRAMED_TOUCH (8), FRAMED_EFFECT_REACH (32) px; FRAMED_EFFECTS=0 turns it off;
    // frame 0 has no pair before it and no guard). A pixel frame t shows over FRAMED_DIFFERS (12) codes from a plate that
    // knows the point is never freed either (src/pixel-street.ts unlikePlate; FRAMED_DIFFERS=off turns it off).
    let framed = 0, effects = 0, differs = 0
    if (process.env.FRAMED === '1') {
      drifts ??= loadDrift(name)
      images ??= unlitFrames(drifts, name)
      let keep: Uint8Array | undefined
      if (process.env.FRAMED_EFFECTS !== '0' && t >= 1) {
        const redraw = (from: number, to: number, a = readBgr(from), b = readBgr(to)) => redrawnPixels(a, b, shifted(a, W, H, -(path[to].dx - path[from].dx), -(path[to].dy - path[from].dy), W, H), W, H).mask
        const recent = redraw(t - 1, t), touch = Number(process.env.FRAMED_TOUCH ?? 8), reach = Number(process.env.FRAMED_EFFECT_REACH ?? 32)
        // frame 1 has one pair before it: everything it redrew counts
        keep = t >= 2 ? effectReach(recent, redraw(t - 2, t - 1), W, H, touch, reach) : effectReach(recent, recent, W, H, touch, reach)
        effects = keep.reduce((s, v) => s + v, 0)
      }
      if (process.env.FRAMED_DIFFERS !== 'off') {
        const unlike = unlikePlate(e, ok, Number(process.env.FRAMED_DIFFERS ?? 12))
        differs = unlike.reduce((s, v) => s + v, 0)
        keep = keep ? keep.map((v, p) => v | unlike[p]) : unlike
      }
      const here = unlit(drifts, t), agreement = worldAgreement(here, worldFrames(images, path, t), mask, W, H, worldOptions())
      const result = freeFramed(mask, agreement, here, W, H, { ...freeOptions(), residual: e, trusted: ok.map((v, p) => v & (1 - unreliable[p])), keep })
      mask.set(result.mask)
      framed = result.total
      writeFileSync(`${out}/f${t}.freed.bin`, result.freed)
    }
    // The plate never samples a frame's outer 2 px (the cubic's reach), so there the mask follows the pixel 2 px in.
    for (let x = 0; x < W; x++) { mask[x] = mask[W + x] = mask[2 * W + x]; mask[(H - 1) * W + x] = mask[(H - 2) * W + x] = mask[(H - 3) * W + x] }
    for (let y = 0; y < H; y++) { const r = y * W; mask[r] = mask[r + 1] = mask[r + 2]; mask[r + W - 1] = mask[r + W - 2] = mask[r + W - 3] }
    writeFileSync(`${out}/f${t}.mask.bin`, mask)
    writeFileSync(`${out}/f${t}.resid.bin`, Uint8Array.from(e, (v, p) => ok[p] ? Math.min(254, Math.round(v)) : 255))
    let count = 0, unknown = 0
    for (let p = 0; p < N; p++) { count += mask[p]; unknown += 1 - ok[p] }
    console.log(`f${t}: animated ${count} (${(100 * count / N).toFixed(1)}%), plate unknown ${unknown}, specks dropped ${removed}, held over the backdrop ${heldOver}, grown through the unreliable plate ${grownUnreliable}, held seeds ${seeded}, holes filled ${filled}, framed freed ${framed} (effects kept ${effects}, off the plate kept ${differs})`)
  }
}

if (stage === 'refine') {
  const loaded = loadPlate(name), masks = `${streetDir}/masks/${second}`, refined: { t: number; dx: number; dy: number; residual: number; used: number }[] = []
  for (let t = 0; t < FRAMES; t++) {
    const frame = readBgr(t), mask = readFileSync(`${masks}/f${t}.mask.bin`), d = driftField(loaded.drift, t)
    for (let k = 0; k < N * 3; k++) frame[k] -= d[k]
    const f = lumaOf3(frame), original = { ...path[t] }
    let used = 0, rms = 0
    for (let step = 0; step < 3; step++) {
      const b = lumaOf3(renderBackdrop(loaded.plate, t))
      let a11 = 0, a12 = 0, a22 = 0, r1 = 0, r2 = 0, sq = 0
      used = 0
      for (let y = 2; y < H - 2; y++) for (let x = 2; x < W - 2; x++) {
        const p = y * W + x
        if (mask[p]) continue
        const gx = (b[p + 1] - b[p - 1]) / 2, gy = (b[p + W] - b[p - W]) / 2, r = f[p] - b[p]
        if (gx * gx + gy * gy < 4 || Math.abs(r) > 10) continue
        a11 += gx * gx; a12 += gx * gy; a22 += gy * gy; r1 += gx * r; r2 += gy * r; sq += r * r; used++
      }
      const det = a11 * a22 - a12 * a12
      if (used < 1000 || det <= 0) break
      // r = -delta . grad, so delta = -(J^T J)^-1 J^T r
      const ddx = -(a22 * r1 - a12 * r2) / det, ddy = -(a11 * r2 - a12 * r1) / det
      path[t] = { dx: path[t].dx + ddx, dy: path[t].dy + ddy }
      rms = Math.sqrt(sq / used)
    }
    refined.push({ t, dx: path[t].dx, dy: path[t].dy, residual: rms, used })
    if (t % 10 === 0) console.log(`f${t} dx ${original.dx.toFixed(3)} -> ${path[t].dx.toFixed(3)}, dy ${original.dy.toFixed(3)} -> ${path[t].dy.toFixed(3)}, rms ${rms.toFixed(2)} over ${used} px`)
  }
  const n = refined.length, st = refined.reduce((s, p) => s + p.t, 0), sx = refined.reduce((s, p) => s + p.dx, 0)
  const stt = refined.reduce((s, p) => s + p.t * p.t, 0), stx = refined.reduce((s, p) => s + p.t * p.dx, 0)
  const v = (n * stx - st * sx) / (n * stt - st * st), a = (sx - v * st) / n, off = refined.map(p => p.dx - (a + v * p.t))
  writeFileSync(`${streetDir}/measure/path-refined.json`, JSON.stringify({ speed: v, intercept: a, rmsFromLine: Math.sqrt(off.reduce((s, o) => s + o * o, 0) / n), path: refined }, null, 1))
  console.log(`speed ${v.toFixed(4)}, rms from a line ${Math.sqrt(off.reduce((s, o) => s + o * o, 0) / n).toFixed(3)}; offsets ${off.map(o => o.toFixed(2)).join(' ')}`)
  console.log(`dy ${refined.map(p => p.dy.toFixed(2)).join(' ')}`)
}
