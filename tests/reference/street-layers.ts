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
import { residualMask, selectMedian } from '../../src/pixel-street.ts'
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

if (stage === 'plate') {
  const out = `${streetDir}/plate/${name}`
  mkdirSync(out, { recursive: true })
  // Round 0's prior: the segmenter, and (HELD=1) textured pixels that hold still on screen across a neighbouring pair
  // while the backdrop's own step does not explain them (a drawing held in front), grown by HELD_GROW (8) px.
  const heldPrior = (t: number) => {
    const out = new Uint8Array(N)
    if (process.env.HELD !== '1') return out
    const lumaAt = (u: number) => { const f = readBgr(u), l = new Float32Array(N); for (let p = 0; p < N; p++) l[p] = .0722 * f[p * 3] + .7152 * f[p * 3 + 1] + .2126 * f[p * 3 + 2]; return l }
    const a = lumaAt(t)
    for (const s of [t - 1, t + 1]) {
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
  let prior = Array.from({ length: FRAMES }, (_, t) => { const s = grow(segPrior(t), 6), h = heldPrior(t); return s.map((v, p) => v | h[p]) })
  const firstPrior = prior.slice()
  let drift = new Float32Array(FRAMES * CY * CX * 3), plate = new Float32Array(AN * 3), clean = new Uint8Array(AN), spread = new Uint8Array(AN)
  const rounds = Number(process.env.ROUNDS ?? 3)
  for (let round = 0; round < rounds; round++) {
    const began = performance.now()
    // Each frame lined up on the atlas's pixel grid, lighting drift taken out: aligned[t](i, j) shows atlas (i - ix, j - iy).
    const ix = path.map(p => Math.floor(ax + p.dx)), iy = path.map(p => Math.floor(ay + p.dy))
    const aligned = Array.from({ length: FRAMES }, (_, t) => {
      if (t === FRAMES - 1) console.log(`round ${round}: aligning ${((performance.now() - began) / 1000).toFixed(0)} s`)
      const f = readBgr(t), d = driftField(drift, t), g = new Float32Array(N * 3)
      for (let k = 0; k < g.length; k++) g[k] = f[k] - d[k]
      return shifted(g, W, H, ax + path[t].dx - ix[t], ay + path[t].dy - iy[t], W, H)
    })
    // Per atlas row: every frame's matching row copied side by side (locality), then per point a median by selection.
    const rows = new Float32Array(FRAMES * AW * 3), flags = new Uint8Array(FRAMES * AW), values = new Float32Array(FRAMES), all = new Float32Array(FRAMES)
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
        clean[q] = Math.min(255, n)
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
      }
    }
    console.log(`round ${round}: medians done ${((performance.now() - began) / 1000).toFixed(0)} s`)
    // Drift and the next prior from this round's plate.
    aligned.length = 0
    const nextPrior: Uint8Array[] = [], nextDrift = new Float32Array(FRAMES * CY * CX * 3)
    const knownAtlas = new Float32Array(AN * 3)
    for (let k = 0; k < AN * 3; k++) knownAtlas[k] = clean[k / 3 | 0] > 0 ? 1 : 0
    for (let t = 0; t < FRAMES; t++) {
      const b = renderBackdrop(plate, t), f = readBgr(t), seen = renderBackdrop(knownAtlas, t), d = driftField(drift, t)
      const cells: number[][][] = Array.from({ length: CX * CY }, () => [[], [], []])
      const off = new Uint8Array(N), seg = segPrior(t)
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
  writeFileSync(`${out}/spread.u8`, spread)
  writeFileSync(`${out}/drift.f32`, new Uint8Array(drift.buffer))
  writeFileSync(`${out}/plate.json`, JSON.stringify({ atlas: { x: ax, y: ay, width: AW, height: AH }, cell: CELL, columns: CX, rows: CY, path, seg: process.env.SEG ?? 'isnet720f', rounds }, null, 1))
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
    spread: existsSync(`${dir}/spread.u8`) ? new Uint8Array(readFileSync(`${dir}/spread.u8`)) : new Uint8Array(AN),
    plate: new Float32Array(raw.buffer, raw.byteOffset, raw.byteLength / 4).slice(),
    clean: new Uint8Array(readFileSync(`${dir}/clean.u8`)),
    drift: new Float32Array(draw.buffer, draw.byteOffset, draw.byteLength / 4).slice(),
  }
}
/** Frame t's residual against the plate (max channel), and whether the plate knows the point (seen clear CLEAN times). */
const residual = (loaded: ReturnType<typeof loadPlate>, t: number, frame = readBgr(t)) => {
  const b = renderBackdrop(loaded.plate, t), minimum = Number(process.env.CLEAN ?? 2), d = driftField(loaded.drift, t)
  const knownAtlas = new Float32Array(AN * 3)
  for (let k = 0; k < AN * 3; k++) knownAtlas[k] = loaded.clean[k / 3 | 0] >= minimum ? 1 : 0
  const known = renderBackdrop(knownAtlas, t)
  for (let k = 0; k < N * 3; k++) b[k] += d[k]
  const e = new Float32Array(N), ok = new Uint8Array(N)
  for (let p = 0; p < N; p++) {
    let m = 0
    for (let c = 0; c < 3; c++) m = Math.max(m, Math.abs(frame[p * 3 + c] - b[p * 3 + c]))
    e[p] = m; ok[p] = Number(known[p * 3] >= .99)
  }
  return { e, ok, backdrop: b }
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

if (stage === 'masks') {
  const loaded = loadPlate(name), out = `${streetDir}/masks/${second}`
  mkdirSync(out, { recursive: true })
  const HI = Number(process.env.HI ?? 10), LO = Number(process.env.LO ?? 4), MIN_AREA = Number(process.env.MIN_AREA ?? 24)
  for (const t of frameList()) {
    const { e, ok } = residual(loaded, t), { mask, dropped: removed } = residualMask(e, ok, segPrior(t), W, H, { high: HI, low: LO, minArea: MIN_AREA })
    // GROW_UNRELIABLE=1: where the plate cannot be trusted (unknown, or its clean frames disagree by over SPREAD codes, or
    // fewer than RELIABLE of them), the residual says nothing, so the neighbouring frames decide: a textured pixel that
    // holds still on screen against t - 1 or t + 1 while the backdrop's step does not explain it is a held drawing (a
    // seed), one the backdrop's step explains while the screen does not is backdrop (a wall); the mask then grows from
    // its drawings through every other unreliable pixel.
    let grownUnreliable = 0
    if (process.env.GROW_UNRELIABLE === '1') {
      const spreadMax = 4 * Number(process.env.SPREAD ?? 4), reliable = Number(process.env.RELIABLE ?? 4)
      const badAtlas = new Float32Array(AN * 3)
      for (let q = 0; q < AN; q++) badAtlas[q * 3] = badAtlas[q * 3 + 1] = badAtlas[q * 3 + 2] = loaded.spread[q] > spreadMax || loaded.clean[q] < reliable ? 1 : 0
      const bad = renderBackdrop(badAtlas, t), frame = readBgr(t), here = lumaOf3(frame), state = new Uint8Array(N) // 1 wall, 2 seed
      for (const n of [t - 1, t + 1]) {
        if (n < 0 || n >= FRAMES) continue
        const other = lumaOf3(readBgr(n)), step = path[n].dx - path[t].dx, stepY = path[n].dy - path[t].dy
        for (let y = 2; y < H - 2; y++) for (let x = 2; x < W - 2; x++) {
          const p = y * W + x
          if (!(bad[p * 3] > .5 || !ok[p]) || mask[p]) continue
          const sx = x + step, sy = y + stepY, ix = Math.floor(sx), iy = Math.floor(sy), fx = sx - ix, fy = sy - iy
          if (ix < 0 || iy < 0 || ix + 1 >= W || iy + 1 >= H) continue
          const q = iy * W + ix, moved = (1 - fy) * ((1 - fx) * other[q] + fx * other[q + 1]) + fy * ((1 - fx) * other[q + W] + fx * other[q + W + 1])
          const screen = Math.abs(here[p] - other[p]), along = Math.abs(here[p] - moved)
          if (along <= 6 && screen > 12) state[p] = 1
          else if (screen <= 4 && along > 12 && state[p] !== 1) state[p] = 2
        }
      }
      const stack: number[] = []
      for (let p = 0; p < N; p++) if (mask[p] || state[p] === 2) { if (!mask[p]) { mask[p] = 1; grownUnreliable++ } stack.push(p) }
      while (stack.length) {
        const p = stack.pop()!, x = p % W
        for (const q of [x > 0 ? p - 1 : -1, x < W - 1 ? p + 1 : -1, p - W, p + W]) {
          if (q < 0 || q >= N || mask[q] || state[q] === 1 || !(bad[q * 3] > .5 || !ok[q])) continue
          mask[q] = 1; grownUnreliable++; stack.push(q)
        }
      }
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
    // The plate never samples a frame's outer 2 px (the cubic's reach), so there the mask follows the pixel 2 px in.
    for (let x = 0; x < W; x++) { mask[x] = mask[W + x] = mask[2 * W + x]; mask[(H - 1) * W + x] = mask[(H - 2) * W + x] = mask[(H - 3) * W + x] }
    for (let y = 0; y < H; y++) { const r = y * W; mask[r] = mask[r + 1] = mask[r + 2]; mask[r + W - 1] = mask[r + W - 2] = mask[r + W - 3] }
    writeFileSync(`${out}/f${t}.mask.bin`, mask)
    writeFileSync(`${out}/f${t}.resid.bin`, Uint8Array.from(e, (v, p) => ok[p] ? Math.min(254, Math.round(v)) : 255))
    let count = 0, unknown = 0
    for (let p = 0; p < N; p++) { count += mask[p]; unknown += 1 - ok[p] }
    console.log(`f${t}: animated ${count} (${(100 * count / N).toFixed(1)}%), plate unknown ${unknown}, specks dropped ${removed}, grown through the unreliable plate ${grownUnreliable}, held seeds ${seeded}, holes filled ${filled}`)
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
