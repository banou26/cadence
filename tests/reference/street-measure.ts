// Usage: node --import tsx tests/reference/street-measure.ts tiles|path|rows|holds
// Measures street-busy's layers from the cached frames (street-cache.ts); results go to work/reference/street-busy/measure/.
// tiles: per 64 px tile and neighbouring pair, the whole pixel horizontal shift (-32 to 32) and vertical (-2 to 2) that
//   best lines the tile's textured pixels up (mean luma difference), counted over the shot: which parts of the frame
//   hold still on screen (0), slide with the backdrop (-11 to -12) or move some other way.
// path: the backdrop's sub-pixel path, each frame against the middle frame over the rows 120 to 839 (median absolute
//   difference, so figures in front do not pull it), refined at 1/32 px, and how far it is from a constant speed.
// rows: per 8 rows of the bottom band (760 to 1079), the speed that best lines the band up over frames 4 apart, on
//   pixels outside the backdrop's known cover, and a second speed after the first's pixels are taken out.
// holds: per pair, how many pixels change on screen (screen held drawings are still) outside what the backdrop explains.
// moving <masks dir>: on the held pairs (street-common.ts HELD_PAIRS; the masks dir needs frames t - 1), the animated mask's textured pixels that still changed on screen: for each, the whole pixel shift (-30 to 30,
//   -3 to 3) that best matches its 7x7 patch into the next frame. A peak at the backdrop's step is background held in the
//   mask; any other peak is a layer with a transform of its own. Counts per shift, and per 120 px band of rows.
// region y0 y1 [x0 x1]: the horizontal and vertical speed (px a frame) that best lines a region up over frames 20 and
//   40 apart, as the median absolute luma difference after the median signed difference (the lighting drift) is taken out.
import { mkdirSync, writeFileSync, readFileSync, existsSync } from 'node:fs'
import { initOpenCV } from '@banou/opencv-wasm'
import { FRAMES, HELD_PAIRS, H, N, W, lumaOf, pictures, readBgr, readRgba, streetDir, writeRgb } from './street-common.ts'

await initOpenCV()
const stage = process.argv[2] ?? 'tiles', out = `${streetDir}/measure`
mkdirSync(out, { recursive: true })
mkdirSync(pictures, { recursive: true })
const lumas: Float32Array[] = []
const luma = (t: number) => lumas[t] ??= lumaOf(readBgr(t))
/** Bilinear luma at a real position, NaN outside. */
const sample = (f: Float32Array, x: number, y: number) => {
  if (x < 0 || y < 0 || x > W - 1 || y > H - 1) return NaN
  const ix = Math.min(W - 2, Math.floor(x)), iy = Math.min(H - 2, Math.floor(y)), fx = x - ix, fy = y - iy, p = iy * W + ix
  return (1 - fy) * ((1 - fx) * f[p] + fx * f[p + 1]) + fy * ((1 - fx) * f[p + W] + fx * f[p + W + 1])
}
const textured = (f: Float32Array, p: number) => Math.max(Math.abs(f[p] - f[p + 1]), Math.abs(f[p] - f[p + W])) > 3

if (stage === 'tiles') {
  const T = 64, tx = W / T, ty = Math.ceil(H / T), R = 32
  // verdict counts per tile: 0 screen, 1 backdrop, 2 other; and the other shifts seen
  const counts = new Uint16Array(tx * ty * 3), others: number[][] = Array.from({ length: tx * ty }, () => [])
  for (let t = 0; t + 1 < FRAMES; t++) {
    const a = luma(t), b = luma(t + 1)
    for (let j = 0; j < ty; j++) for (let i = 0; i < tx; i++) {
      const px: number[] = []
      for (let y = j * T; y < Math.min(H - 3, (j + 1) * T); y += 2) for (let x = i * T; x < (i + 1) * T && x < W - 1; x += 2) if (textured(a, y * W + x)) px.push(y * W + x)
      if (px.length < 60) continue
      let best = Infinity, bx = 0, by = 0
      const score = (dx: number, dy: number) => {
        let s = 0, n = 0
        for (const p of px) {
          const x = p % W + dx, y = (p / W | 0) + dy
          if (x < 0 || x >= W || y < 0 || y >= H) continue
          s += Math.abs(a[p] - b[y * W + x]); n++
        }
        return n > px.length / 2 ? s / n : Infinity
      }
      for (let dy = -2; dy <= 2; dy++) for (let dx = -R; dx <= R; dx++) { const s = score(dx, dy); if (s < best) { best = s; bx = dx; by = dy } }
      const k = j * tx + i, zero = score(0, 0), slide = Math.min(score(-11, 0), score(-12, 0))
      if (bx === 0 && by === 0 && zero < .8 * slide) counts[k * 3]++
      else if ((bx === -11 || bx === -12) && Math.abs(by) <= 1 && slide < .8 * zero) counts[k * 3 + 1]++
      else if (best < .8 * Math.min(zero, slide)) { counts[k * 3 + 2]++; others[k].push(bx * 10 + by) }
    }
    if (t % 10 === 0) console.log(`pair ${t}`)
  }
  const lines: string[] = ['tile row col: screen backdrop other | other shifts dx(dy) by count']
  for (let k = 0; k < tx * ty; k++) {
    const hist = new Map<number, number>()
    for (const v of others[k]) hist.set(v, (hist.get(v) ?? 0) + 1)
    const top = [...hist].sort((p, q) => q[1] - p[1]).slice(0, 4).map(([v, c]) => `${Math.round(v / 10)}(${v - Math.round(v / 10) * 10})x${c}`).join(' ')
    lines.push(`${k / tx | 0} ${k % tx}: ${counts[k * 3]} ${counts[k * 3 + 1]} ${counts[k * 3 + 2]} | ${top}`)
  }
  writeFileSync(`${out}/tiles.txt`, lines.join('\n') + '\n')
  writeFileSync(`${out}/tiles.bin`, counts)
  // Picture: frame 50 dimmed, each tile tinted red by its screen share, green by backdrop, blue by other.
  const rgba = readRgba(50), rgb = new Uint8Array(N * 3)
  for (let p = 0; p < N; p++) {
    const k = (p / W / T | 0) * tx + (p % W) / T | 0, c = counts.subarray(k * 3, k * 3 + 3), n = Math.max(1, c[0] + c[1] + c[2])
    const g = (rgba[p * 4] + rgba[p * 4 + 1] + rgba[p * 4 + 2]) / 6
    rgb[p * 3] = Math.min(255, g + 200 * c[0] / n); rgb[p * 3 + 1] = Math.min(255, g + 200 * c[1] / n); rgb[p * 3 + 2] = Math.min(255, g + 200 * c[2] / n)
  }
  await writeRgb(`${pictures}/tiles-f50.png`, W, H, rgb)
  console.log(lines.slice(0, 3).join('\n'))
}

if (stage === 'path') {
  // Every frame t against the middle frame m: content at m(x) shows at t(x + d). Pixels: textured in m, rows 120 to 839.
  const m = 50, ref = luma(m), px: number[] = []
  for (let y = 120; y < 840; y += 2) for (let x = 1; x < W - 1; x += 2) if (textured(ref, y * W + x)) px.push(y * W + x)
  const median = (f: Float32Array, dx: number, dy: number) => {
    const d: number[] = []
    for (const p of px) { const v = sample(f, p % W + dx, (p / W | 0) + dy); if (!Number.isNaN(v)) d.push(Math.abs(v - ref[p])) }
    if (d.length < 2000) return Infinity
    d.sort((a, b) => a - b)
    return d[d.length >> 1]
  }
  const path: { t: number; dx: number; dy: number; residual: number }[] = []
  for (let t = 0; t < FRAMES; t++) {
    const f = luma(t), guess = -11.5 * (t - m)
    let bx = guess, by = 0, best = Infinity
    for (let step of [1, .25, 1 / 16, 1 / 64]) {
      const cx = bx, cy = by, span = step === 1 ? 4 : 4 * step
      for (let dy = cy - (step === 1 ? 2 : span); dy <= cy + (step === 1 ? 2 : span) + 1e-9; dy += step) for (let dx = cx - span; dx <= cx + span + 1e-9; dx += step) {
        const s = median(f, dx, dy)
        if (s < best) { best = s; bx = dx; by = dy }
      }
    }
    path.push({ t, dx: bx, dy: by, residual: best })
    if (t % 10 === 0) console.log(`f${t} dx ${bx.toFixed(3)} dy ${by.toFixed(3)} median ${best.toFixed(2)}`)
  }
  // Least squares line through dx(t).
  const n = path.length, st = path.reduce((s, p) => s + p.t, 0), sx = path.reduce((s, p) => s + p.dx, 0)
  const stt = path.reduce((s, p) => s + p.t * p.t, 0), stx = path.reduce((s, p) => s + p.t * p.dx, 0)
  const v = (n * stx - st * sx) / (n * stt - st * st), a = (sx - v * st) / n
  const off = path.map(p => p.dx - (a + v * p.t)), rms = Math.sqrt(off.reduce((s, o) => s + o * o, 0) / n)
  const report = { middle: m, pixels: px.length, speed: v, intercept: a, rmsFromLine: rms, maxFromLine: Math.max(...off.map(Math.abs)), path }
  writeFileSync(`${out}/path.json`, JSON.stringify(report, null, 1))
  console.log(`speed ${v.toFixed(4)} px a frame, rms from a line ${rms.toFixed(3)}, max ${report.maxFromLine.toFixed(3)}; dy range ${Math.min(...path.map(p => p.dy)).toFixed(3)} to ${Math.max(...path.map(p => p.dy)).toFixed(3)}`)
  console.log('offsets from the line: ' + off.map(o => o.toFixed(2)).join(' '))
}

if (stage === 'rows') {
  // Bottom band speeds by 8 row strips: for each strip, pairs (t, t + 4), the speed v in -30 to 30 (0.25 steps) that
  // best explains textured pixels, first over all textured pixels, then over those the first speed does not explain.
  const lines: string[] = []
  const pairs: number[] = []
  for (let t = 2; t + 4 < FRAMES; t += 3) pairs.push(t)
  for (let y0 = 600; y0 < H - 1; y0 += 16) {
    const shares = new Map<number, number>()
    let seen = 0
    for (const t of pairs) {
      const a = luma(t), b = luma(t + 4)
      for (let y = y0; y < Math.min(H - 1, y0 + 16); y += 2) for (let x = 1; x < W - 1; x += 2) {
        const p = y * W + x
        if (!textured(a, p)) continue
        seen++
        for (let v = -30; v <= 30; v += .5) {
          const s = sample(b, x + 4 * v, y)
          if (!Number.isNaN(s) && Math.abs(s - a[p]) < 5) shares.set(v, (shares.get(v) ?? 0) + 1)
        }
      }
    }
    const top = [...shares].sort((p, q) => q[1] - p[1]).slice(0, 6).map(([v, c]) => `${v.toFixed(1)}:${(100 * c / seen).toFixed(1)}%`).join('  ')
    lines.push(`rows ${y0}-${y0 + 15} textured ${seen}  ${top}`)
    console.log(lines.at(-1))
  }
  writeFileSync(`${out}/rows.txt`, lines.join('\n') + '\n')
}

if (stage === 'holds') {
  // Screen change per pair: pixels whose luma moved over 6 codes on screen AND is not explained by the backdrop's step
  // (its own content 11.5 px along). Pairs where only a few such pixels change are holds for every screen held drawing.
  const path = existsSync(`${out}/path.json`) ? JSON.parse(readFileSync(`${out}/path.json`, 'utf8')).path as { dx: number; dy: number }[] : null
  const lines: string[] = []
  let a = luma(0)
  for (let t = 1; t < FRAMES; t++) {
    const b = lumaOf(readBgr(t))
    const sx = path ? path[t].dx - path[t - 1].dx : -11.5, sy = path ? path[t].dy - path[t - 1].dy : 0
    let screen = 0, both = 0
    for (let y = 2; y < H - 2; y++) for (let x = 2; x < W - 2; x++) {
      const p = y * W + x
      if (Math.abs(a[p] - b[p]) <= 6) continue
      screen++
      const s = sample(b, x + sx, y + sy)
      if (Number.isNaN(s) || Math.abs(s - a[p]) > 6) both++
    }
    lines.push(`${t - 1}->${t} screen changed ${screen}  not the backdrop's step either ${both}`)
    a = b
  }
  writeFileSync(`${out}/holds.txt`, lines.join('\n') + '\n')
  console.log(lines.join('\n'))
}

if (stage === 'region') {
  const [y0, y1, x0 = 0, x1 = W] = process.argv.slice(3).map(Number)
  const pairs: [number, number][] = []
  for (let t = 5; t + 40 < FRAMES; t += 10) pairs.push([t, t + 20], [t, t + 40])
  const px: number[] = []
  for (let y = y0; y < y1; y += 2) for (let x = x0; x < x1; x += 2) px.push(y * W + x)
  const cost = (vx: number, vy: number) => {
    let total = 0
    for (const [a, b] of pairs) {
      const fa = luma(a), fb = luma(b), d: number[] = []
      for (const p of px) { const v = sample(fb, p % W + vx * (b - a), (p / W | 0) + vy * (b - a)); if (!Number.isNaN(v)) d.push(v - fa[p]) }
      if (d.length < px.length / 4) return Infinity
      d.sort((u, w) => u - w)
      const mid = d[d.length >> 1], e = d.map(v => Math.abs(v - mid)).sort((u, w) => u - w)
      total += e[e.length >> 1]
    }
    return total / pairs.length
  }
  const rows: string[] = []
  let best = Infinity, bx = 0, by = 0
  for (let vx = -14; vx <= 3.001; vx += .25) { const c = cost(vx, 0); rows.push(`vx ${vx.toFixed(2)} ${c.toFixed(3)}`); if (c < best) { best = c; bx = vx } }
  for (let vx = bx - .25; vx <= bx + .25001; vx += 1 / 32) for (let vy = -.25; vy <= .25001; vy += 1 / 32) { const c = cost(vx, vy); if (c < best) { best = c; bx = vx; by = vy } }
  console.log(rows.join('\n'))
  console.log(`region rows ${y0}-${y1} cols ${x0}-${x1}: best vx ${bx.toFixed(3)} vy ${by.toFixed(3)} median ${best.toFixed(3)}; at 0: ${cost(0, 0).toFixed(3)}; at -11.51: ${cost(-11.51, 0).toFixed(3)}`)
}

if (stage === 'moving') {
  const dir = process.argv[3], shifts = new Map<string, number>(), bands = new Map<string, number>()
  const { readFileSync: read } = await import('node:fs')
  let pixels = 0, pairs = 0
  for (const t of HELD_PAIRS) {
    const prevL = lumaOf(readBgr(t - 1)), nextL = lumaOf(readBgr(t))
    {
      pairs++
      const mask = read(`${dir}/f${t - 1}.mask.bin`)
      for (let y = 8; y < H - 8; y += 2) for (let x = 36; x < W - 36; x += 2) {
        const p = y * W + x
        if (!mask[p] || !textured(prevL, p) || Math.abs(nextL[p] - prevL[p]) <= 8) continue
        let best = Infinity, bx = 0, by = 0
        for (let dy = -3; dy <= 3; dy++) for (let dx = -30; dx <= 30; dx++) {
          let e = 0
          for (let j = -3; j <= 3 && e < best; j++) for (let i = -3; i <= 3; i++) e += Math.abs(prevL[p + j * W + i] - nextL[p + (j + dy) * W + i + dx])
          if (e < best) { best = e; bx = dx; by = dy }
        }
        if (best / 49 > 6) continue
        pixels++
        const key = `${bx},${by}`
        shifts.set(key, (shifts.get(key) ?? 0) + 1)
        const band = `${Math.floor(y / 120) * 120}:${bx}`
        bands.set(band, (bands.get(band) ?? 0) + 1)
      }
    }
  }
  const top = [...shifts].sort((a, b) => b[1] - a[1]).slice(0, 25).map(([k, v]) => `${k}:${v}`).join(' ')
  const lines = [`${pairs} held pairs, ${pixels} changed mask pixels matched within 6 codes; best shifts dx,dy:count`, top]
  for (let y0 = 0; y0 < H; y0 += 120) {
    const row = [...bands].filter(([k]) => k.startsWith(`${y0}:`)).sort((a, b) => b[1] - a[1]).slice(0, 8).map(([k, v]) => `${k.split(':')[1]}:${v}`).join(' ')
    lines.push(`rows ${y0}-${y0 + 119}: ${row}`)
  }
  writeFileSync(`${out}/moving-${dir.split('/').filter(Boolean).at(-1)}.txt`, lines.join('\n') + '\n')
  console.log(lines.join('\n'))
}
