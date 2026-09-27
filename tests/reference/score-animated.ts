import { existsSync, readFileSync } from 'node:fs'
// Usage: node --import tsx tests/reference/score-animated.ts <candidate dir> [first] [last]
// Animated masks against the references on market-pan: <candidate>/f<t>.mask.bin, one byte a pixel in frame
// coordinates, nonzero where the frame shows any animated layer (anything ever redrawn) rather than the plate.
// Two scores. The owner's woman (work/reference/market-pan/owner-2026-09-27/frames, frames 12 to 97 by default): how
// many of her pixels the mask leaves on the plate, edge (her label changes within the pixel's 3x3) or gross, and of
// the gross how many lie over 5 px inside her label's edge, the only ones certainly wrong (the owner puts the hand
// labels within about 5 px of the true edge, 2026-09-27). Scenery called animated, on the key frames 12, 24, ... 96
// that also have the earlier agent labels of every figure (work/reference/market-pan/frames): mask pixels outside all
// figures, each figure grown by 3 px for the agent labels' 1 to 2 px error; near is within 12 px of a figure, far the
// rest. And the background she frames: pixels outside her label that her label encloses within its box (the gap
// between her leg and her sword), which a layer holding them would drag along with her; the share called animated
// should be 0, and deep counts those over 2 px from her label (her anti-aliased rim, which belongs to her, lies within
// it; the gaps are 3 to 6 px wide, so the owner's 5 px tolerance would erase them). On the key frames the same for the background every figure together frames (the agent labels and her
// label): snow between the girl's boots, gaps between overlapping figures. JSON=1 prints one JSON line of totals last.
const [dir, firstText = '12', lastText = '97'] = process.argv.slice(2), first = Number(firstText), last = Number(lastText)
const ref = 'work/reference/market-pan', W = 1920, H = 1080
const read = (t: number) => { const m = `${dir}/f${t}.mask.bin`; return existsSync(m) ? readFileSync(m) : undefined }
/** `mask` grown by `r` pixels (a square, separable). */
const grow = (mask: Uint8Array, r: number) => {
  const rows = new Uint8Array(W * H), out = new Uint8Array(W * H)
  for (let y = 0; y < H; y++) { let run = -1e9; for (let x = 0; x < W; x++) { if (mask[y * W + x]) run = x; if (x - run <= r) rows[y * W + x] = 1 } run = 1e9; for (let x = W - 1; x >= 0; x--) { if (mask[y * W + x]) run = x; if (run - x <= r) rows[y * W + x] = 1 } }
  for (let x = 0; x < W; x++) { let run = -1e9; for (let y = 0; y < H; y++) { if (rows[y * W + x]) run = y; if (y - run <= r) out[y * W + x] = 1 } run = 1e9; for (let y = H - 1; y >= 0; y--) { if (rows[y * W + x]) run = y; if (run - y <= r) out[y * W + x] = 1 } }
  return out
}
let herTotal = 0, herMissedEdge = 0, herMissedGross = 0, herMissedFar = 0, frames = 0, absent = 0, holes = 0, holesAnimated = 0, holesDeep = 0, holesDeepAnimated = 0
/** The pixels outside `inside` that it encloses: 4-connected, not reaching the border of its box. */
const enclosedBy = (inside: (p: number) => boolean) => {
  let x0 = W, x1 = 0, y0 = H, y1 = 0
  for (let p = 0; p < W * H; p++) if (inside(p)) { const x = p % W, y = (p - x) / W; x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y) }
  x0 = Math.max(0, x0 - 1); y0 = Math.max(0, y0 - 1); x1 = Math.min(W - 1, x1 + 1); y1 = Math.min(H - 1, y1 + 1)
  const seen = new Uint8Array(W * H), out: number[] = []
  for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
    const start = y * W + x
    if (seen[start] || inside(start)) continue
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
        if (seen[r] || inside(r)) continue
        seen[r] = 1; stack.push(r)
      }
    }
    if (!border) out.push(...list)
  }
  return out
}
const rows: string[] = []
for (let t = first; t <= last; t++) {
  const truthFile = `${ref}/owner-2026-09-27/frames/f${t}.labels.bin`
  if (!existsSync(truthFile)) continue
  const truth = readFileSync(truthFile), mask = read(t)
  if (!mask) absent++
  // Within 5 px of a pixel that is not hers: a miss there may be her label's own error.
  const nearOut = grow(truth.map(v => Number(v !== 2)), 5)
  let n = 0, edge = 0, gross = 0, far = 0
  for (let p = 0; p < W * H; p++) {
    if (truth[p] !== 2) continue
    n++
    if (mask?.[p]) continue
    const x = p % W, y = (p - x) / W
    let boundary = false
    for (let j = -1; j <= 1 && !boundary; j++) for (let i = -1; i <= 1; i++) { const xx = x + i, yy = y + j; if (xx >= 0 && yy >= 0 && xx < W && yy < H && truth[yy * W + xx] !== 2) { boundary = true; break } }
    if (boundary) edge++; else { gross++; if (!nearOut[p]) far++ }
  }
  const framed = enclosedBy(p => truth[p] === 2), nearHer = grow(truth.map(v => Number(v === 2)), 2)
  let framedAnimated = 0, deep = 0, deepAnimated = 0
  for (const p of framed) { if (mask?.[p]) framedAnimated++; if (!nearHer[p]) { deep++; if (mask?.[p]) deepAnimated++ } }
  holes += framed.length; holesAnimated += framedAnimated; holesDeep += deep; holesDeepAnimated += deepAnimated
  herTotal += n; herMissedEdge += edge; herMissedGross += gross; herMissedFar += far; frames++
  rows.push(`${String(t).padStart(3)}  woman ${String(n).padStart(6)}  on the plate: edge ${String(edge).padStart(5)}  gross ${String(gross).padStart(5)}  over 5 px in ${String(far).padStart(5)}${mask ? '' : '  (no candidate)'}`)
}
console.log(rows.join('\n'))
console.log(`woman, frames ${frames}${absent ? ` (${absent} without a candidate)` : ''}: ${herTotal} px, left on the plate ${herMissedEdge + herMissedGross} (${(100 * (herMissedEdge + herMissedGross) / Math.max(1, herTotal)).toFixed(2)}%): edge ${herMissedEdge}, gross ${herMissedGross} (over 5 px inside her edge ${herMissedFar}); background she frames called animated ${holesAnimated} of ${holes} (${(100 * holesAnimated / Math.max(1, holes)).toFixed(1)}%), over 2 px from her ${holesDeepAnimated} of ${holesDeep} (${(100 * holesDeepAnimated / Math.max(1, holesDeep)).toFixed(1)}%)`)
let near = 0, far = 0, keyFrames = 0, figures = 0, figuresIn = 0, framedAll = 0, framedAllAnimated = 0
for (let t = 12; t <= 96; t += 12) {
  if (t < first || t > last) continue
  const agent = `${ref}/frames/f${t}.labels.bin`, owner = `${ref}/owner-2026-09-27/frames/f${t}.labels.bin`, mask = read(t)
  if (!existsSync(agent) || !mask) continue
  const a = readFileSync(agent), o = existsSync(owner) ? readFileSync(owner) : undefined, figure = new Uint8Array(W * H), inner = new Uint8Array(W * H)
  for (let p = 0; p < W * H; p++) figure[p] = Number(a[p] > 1 || o?.[p] === 2)
  const grown = grow(figure, 3), around = grow(figure, 12)
  // Other figures' recall, well inside the agent labels (3 px in), so their error does not count.
  const outside = grow(figure.map(v => 1 - v), 3)
  for (let p = 0; p < W * H; p++) inner[p] = Number(a[p] > 2 && !outside[p])
  let n = 0, f = 0, total = 0, taken = 0
  for (let p = 0; p < W * H; p++) {
    if (inner[p]) { total++; if (mask[p]) taken++ }
    if (!mask[p] || grown[p]) continue
    if (around[p]) n++; else f++
  }
  const between = enclosedBy(p => figure[p] === 1)
  let betweenAnimated = 0
  for (const p of between) if (mask[p]) betweenAnimated++
  framedAll += between.length; framedAllAnimated += betweenAnimated
  near += n; far += f; figures += total; figuresIn += taken; keyFrames++
  console.log(`key ${String(t).padStart(3)}  scenery called animated: near ${String(n).padStart(6)}  far ${String(f).padStart(6)}   other figures' inner pixels animated ${(100 * taken / Math.max(1, total)).toFixed(1)}%   framed by the figures ${betweenAnimated} of ${between.length}`)
}
console.log(`key frames ${keyFrames}: scenery called animated near ${near}, far ${far}; other figures' inner pixels animated ${(100 * figuresIn / Math.max(1, figures)).toFixed(2)}% of ${figures}; background the figures frame called animated ${framedAllAnimated} of ${framedAll} (${(100 * framedAllAnimated / Math.max(1, framedAll)).toFixed(1)}%)`)
if (process.env.JSON) console.log(JSON.stringify({ frames, absent, woman: herTotal, womanOnPlate: herMissedEdge + herMissedGross, womanEdge: herMissedEdge, womanGross: herMissedGross, womanFar: herMissedFar, framed: holes, framedAnimated: holesAnimated, framedDeep: holesDeep, framedDeepAnimated: holesDeepAnimated, keyFrames, sceneryNear: near, sceneryFar: far, othersInner: figures, othersAnimated: figuresIn, framedAll, framedAllAnimated }))
