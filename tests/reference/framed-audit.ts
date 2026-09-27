import { existsSync, readFileSync } from 'node:fs'
// Usage: node --import tsx tests/reference/framed-audit.ts
// An audit of the references, not a method: is the background they say the figures frame really background? On each
// key frame (12 to 96 by 12), the pixels framed by every figure (the holes score-animated.ts scores: enclosed by the
// agent labels' figures and the owner's woman) are looked up at their world point on the other key frames (12 to 116)
// where that point lies in open scenery (outside every figure and every hole). A framed pixel that is background
// shows the same colour there; a drawing the labels left out does not. A pixel matches when some pixel of the other
// frame's 3x3 round the world point is within TOL (12) codes in every channel, which allows the camera's sub-pixel
// phase. Per key frame: framed pixels, how many are seen open elsewhere, and of those how many match on most of the
// frames that see them; then each framed region of 200 px or more on its own. Controls, the same test on every tenth
// pixel of two sets whose answer is known: open scenery within 20 px of a figure (background, so it must mostly match)
// and figure pixels over 3 px inside their label (drawing, so where its point is seen open elsewhere it must mostly not).
const ref = 'work/reference/market-pan', W = 1920, H = 1080, tol = Number(process.env.TOL ?? 12)
const atlas = JSON.parse(readFileSync(`${ref}/camera/atlas.json`, 'utf8')), camera = JSON.parse(readFileSync(`${ref}/camera/camera.json`, 'utf8'))
const ox = (t: number) => Math.round(-camera.positions[t].dx - atlas.x), oy = (t: number) => Math.round(-camera.positions[t].dy - atlas.y)
const keys = Array.from({ length: 10 }, (_, i) => 12 * (i + 1)).concat(116).filter(t => existsSync(`${ref}/frames/f${t}.labels.bin`))

/** The pixels outside `inside` that it encloses, 4-connected, not reaching the border of its box, grouped in regions. */
const enclosed = (inside: Uint8Array) => {
  let x0 = W, x1 = 0, y0 = H, y1 = 0
  for (let p = 0; p < W * H; p++) if (inside[p]) { const x = p % W, y = (p - x) / W; x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y) }
  x0 = Math.max(0, x0 - 1); y0 = Math.max(0, y0 - 1); x1 = Math.min(W - 1, x1 + 1); y1 = Math.min(H - 1, y1 + 1)
  const seen = new Uint8Array(W * H), regions: number[][] = []
  for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
    const start = y * W + x
    if (seen[start] || inside[start]) continue
    const stack = [start], list: number[] = []
    let border = false
    seen[start] = 1
    while (stack.length) {
      const q = stack.pop()!, qx = q % W, qy = (q - qx) / W
      list.push(q)
      if (qx === x0 || qx === x1 || qy === y0 || qy === y1) border = true
      for (const [i, j] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
        const xx = qx + i, yy = qy + j
        if (xx < x0 || xx > x1 || yy < y0 || yy > y1) continue
        const r = yy * W + xx
        if (!seen[r] && !inside[r]) { seen[r] = 1; stack.push(r) }
      }
    }
    if (!border) regions.push(list)
  }
  return regions
}

const frames = new Map<number, { rgba: Uint8Array; open: Uint8Array; regions: number[][] }>()
for (const t of keys) {
  const a = readFileSync(`${ref}/frames/f${t}.labels.bin`), of = `${ref}/owner-2026-09-27/frames/f${t}.labels.bin`, o = existsSync(of) ? readFileSync(of) : undefined
  const figure = Uint8Array.from({ length: W * H }, (_, p) => Number(a[p] > 1 || o?.[p] === 2)), regions = enclosed(figure), open = Uint8Array.from(figure, v => 1 - v)
  for (const r of regions) for (const p of r) open[p] = 0
  frames.set(t, { rgba: new Uint8Array(readFileSync(`${ref}/labeler-cache/f${t}.rgba`)), open, regions })
}

/** Of the other key frames showing world point (wx, wy) in open scenery, how many there are and how many match `rgb`. */
const views = (t: number, rgb: ArrayLike<number>, wx: number, wy: number) => {
  let seen = 0, agree = 0
  for (const k of keys) {
    if (k === t) continue
    const other = frames.get(k)!, fx = wx - ox(k), fy = wy - oy(k)
    if (fx < 1 || fy < 1 || fx >= W - 1 || fy >= H - 1 || !other.open[fy * W + fx]) continue
    seen++
    let ok = false
    for (let j = -1; j <= 1 && !ok; j++) for (let i = -1; i <= 1 && !ok; i++) {
      const q = ((fy + j) * W + fx + i) * 4
      ok = Math.abs(other.rgba[q] - rgb[0]) <= tol && Math.abs(other.rgba[q + 1] - rgb[1]) <= tol && Math.abs(other.rgba[q + 2] - rgb[2]) <= tol
    }
    agree += Number(ok)
  }
  return { seen, agree }
}
const pixelViews = (t: number, p: number) => {
  const here = frames.get(t)!, x = p % W, y = (p - x) / W
  return views(t, here.rgba.subarray(p * 4, p * 4 + 3), x + ox(t), y + oy(t))
}

const control = { scenery: { seen: 0, match: 0 }, drawing: { seen: 0, match: 0 } }
for (const t of keys.filter(k => k <= 96)) {
  const here = frames.get(t)!, figure = Uint8Array.from(here.open, (v, p) => Number(!v))
  for (const r of here.regions) for (const p of r) figure[p] = 0
  // Chessboard distance to the figures, and to the scenery, capped at 21.
  const distance = (from: Uint8Array) => {
    const d = Uint8Array.from(from, v => (v ? 0 : 21))
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { const p = y * W + x; let v = d[p]; if (x) v = Math.min(v, d[p - 1] + 1); if (y) { v = Math.min(v, d[p - W] + 1); if (x) v = Math.min(v, d[p - W - 1] + 1); if (x < W - 1) v = Math.min(v, d[p - W + 1] + 1) } d[p] = v }
    for (let y = H - 1; y >= 0; y--) for (let x = W - 1; x >= 0; x--) { const p = y * W + x; let v = d[p]; if (x < W - 1) v = Math.min(v, d[p + 1] + 1); if (y < H - 1) { v = Math.min(v, d[p + W] + 1); if (x < W - 1) v = Math.min(v, d[p + W + 1] + 1); if (x) v = Math.min(v, d[p + W - 1] + 1) } d[p] = v }
    return d
  }
  const toFigure = distance(figure), toScenery = distance(here.open)
  for (let p = 0; p < W * H; p += 10) {
    const set = here.open[p] && toFigure[p] <= 20 ? control.scenery : figure[p] && toScenery[p] > 3 ? control.drawing : undefined
    if (!set) continue
    const v = pixelViews(t, p)
    if (v.seen) { set.seen++; if (v.agree * 2 > v.seen) set.match++ }
  }
}
const share = (c: { seen: number; match: number }) => `${c.match} of ${c.seen} seen open elsewhere match (${(100 * c.match / Math.max(1, c.seen)).toFixed(1)}%)`
console.log(`control, open scenery within 20 px of a figure: ${share(control.scenery)}`)
console.log(`control, figure pixels over 3 px inside their label: ${share(control.drawing)}`)

let allFramed = 0, allSeen = 0, allMatch = 0
for (const t of keys.filter(k => k <= 96)) {
  const here = frames.get(t)!
  let framed = 0, seenOpen = 0, matching = 0
  const lines: string[] = []
  for (const region of here.regions) {
    let rSeen = 0, rMatch = 0
    for (const p of region) {
      const v = pixelViews(t, p)
      if (v.seen) { rSeen++; if (v.agree * 2 > v.seen) rMatch++ }
    }
    framed += region.length; seenOpen += rSeen; matching += rMatch
    if (region.length >= 200) {
      let x0 = W, x1 = 0, y0 = H, y1 = 0
      for (const p of region) { const x = p % W, y = (p - x) / W; x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y) }
      lines.push(`    region ${region.length} px, box ${x0},${y0} to ${x1},${y1}: seen open elsewhere ${rSeen}, matching ${rMatch}`)
    }
  }
  allFramed += framed; allSeen += seenOpen; allMatch += matching
  console.log(`key ${t}: framed ${framed} px, seen open on another key frame ${seenOpen}, matching it ${matching}${seenOpen ? ` (${(100 * matching / seenOpen).toFixed(1)}%)` : ''}`)
  for (const l of lines) console.log(l)
}
console.log(`key frames: framed ${allFramed} px, seen open elsewhere ${allSeen}, matching ${allMatch} (${(100 * allMatch / Math.max(1, allSeen)).toFixed(1)}% of those seen)`)

// The owner's woman on every frame she is labelled (5 to 100): the background she alone frames (score-animated.ts's
// "she frames"), all of it and the part over 2 px from her label, against open scenery on the key frames.
let her = 0, herSeen = 0, herMatch = 0, deep = 0, deepSeen = 0, deepMatch = 0
const herLines: string[] = []
for (let t = 5; t <= 100; t++) {
  const of = `${ref}/owner-2026-09-27/frames/f${t}.labels.bin`
  if (!existsSync(of)) continue
  const o = readFileSync(of), mine = Uint8Array.from(o, v => Number(v === 2)), rgba = new Uint8Array(readFileSync(`${ref}/labeler-cache/f${t}.rgba`))
  const near = new Uint8Array(W * H)
  for (let p = 0; p < W * H; p++) if (mine[p]) { const x = p % W, y = (p - x) / W; for (let j = -2; j <= 2; j++) for (let i = -2; i <= 2; i++) { const xx = x + i, yy = y + j; if (xx >= 0 && yy >= 0 && xx < W && yy < H) near[yy * W + xx] = 1 } }
  let n = 0, s = 0, m = 0
  for (const region of enclosed(mine)) for (const p of region) {
    const x = p % W, y = (p - x) / W, v = views(t, rgba.subarray(p * 4, p * 4 + 3), x + ox(t), y + oy(t)), match = v.seen > 0 && v.agree * 2 > v.seen
    n++; s += Number(v.seen > 0); m += Number(match)
    if (!near[p]) { deep++; deepSeen += Number(v.seen > 0); deepMatch += Number(match) }
  }
  her += n; herSeen += s; herMatch += m
  if (t % 10 === 0) herLines.push(`  f${t}: she frames ${n} px, seen open on a key frame ${s}, matching ${m}`)
}
console.log(`her framed background, frames 5 to 100: ${her} px, seen open on a key frame ${herSeen}, matching ${herMatch} (${(100 * herMatch / Math.max(1, herSeen)).toFixed(1)}%); over 2 px from her ${deep}, seen ${deepSeen}, matching ${deepMatch} (${(100 * deepMatch / Math.max(1, deepSeen)).toFixed(1)}%)`)
for (const l of herLines) console.log(l)
