import { copyFile, mkdir, readFile, readdir } from 'node:fs/promises'
import { basename } from 'node:path'
import { IMREAD_UNCHANGED, decodeImage, initOpenCV } from '@banou/opencv-wasm'
import { discoverFrames, readFrame, writePreview, writeRgba } from '../src/io.ts'
import { loadEvidence } from './evidence-dump.ts'

// Usage: node --import tsx tests/pixel-cel-scenery.ts <run folder> ['<options json>']
// How much static scenery a run's exported cels of one layer (0 by default, or 'all') still carry, scored from the
// source frames alone, so two carving rules compare by numbers. Each cel is judged at its middle frame m (a
// pixel out of view at m at the nearest frame of the cel that shows it); each cel pixel with alpha over .5
// covers a world point, sampled bilinearly at the camera's fractional position the way the exports are
// placed. The labels are computed on a world box around the layer, never from the cels, so every run is
// scored against the same labels:
// - STRICT scenery: the point's color at the frame is within `tolerance` codes on every channel of its
//   color in at least `share` of the frames of the whole shot that have it in view. On luma alone a red
//   coat matches the brown wagon bed it walks over (both near luma 50), so channels are compared.
// - SCENERY: the strict points, plus what a flood from them reaches within the same frame through points
//   whose color holds at least `hold` frames around it and changes again before the shot ends. The flood
//   starts only from squares of 2 * seedErode + 1 strict points, since thin strict strips are often a
//   character's dark line matching a dark spoke it covered. The flood reaches scenery a walking character
//   uncovered once, like the wagon canopy between two heads; the walking men's redrawn outlines stop it,
//   and a man who walks in and stops holds to the end, which stops it too (unless `openEnd`).
// - CHARACTER: the rest.
// Options: layer, tolerance, share, rgb (every channel within the tolerance, the default, or luma only),
// grow ('still', the default, or 'color': also within `step` of the neighbor and `tolerance` of the seed),
// seedErode, hold, step, openEnd, dominant (a grown value must also fill this share of the frames of the
// point's longest held value; off by default, since at .7 it drops the canopy gap along with the paused
// walkers), margin, box ([x0, y0, x1, y1] in the atlas), views (drawings, or [drawing, x0, y0, x1, y1,
// scale] to zoom into the cel's grid), out (image prefix), points ([frame, x, y] in frame pixels), every
// (the step of their printed series), dump (a scene dump: adds each point's change events), carve (a folder
// for a copy of the run carved by the labels), carveShift ([dx, dy] for that carve).
await initOpenCV()
const [run, optionsJson = '{}'] = process.argv.slice(2)
if (!run) throw new Error('Usage: pixel-cel-scenery.ts <run folder> [options json]')
const options = JSON.parse(optionsJson)
const layer: number | 'all' = options.layer ?? 0, tolerance: number = options.tolerance ?? 8, share: number = options.share ?? .6
const rgb: boolean = options.rgb ?? true, grow: 'color' | 'still' = options.grow ?? 'still', seedErode: number = options.seedErode ?? 3, dominant: number = options.dominant ?? 0, hold: number = options.hold ?? 12, step: number = options.step ?? 6, openEnd: boolean = options.openEnd ?? false, margin: number = options.margin ?? 48
const repo = new URL('..', import.meta.url).pathname, tag = basename(run).slice(0, 3)
const celsName = (await readdir(run)).find(f => /^pixel-cels-.+\.json$/.test(f))
if (!celsName) throw new Error(`No pixel-cels-<shot>.json in ${run}`)
const cels = JSON.parse(await readFile(`${run}/${celsName}`, 'utf8'))
const { shot, atlas } = cels, positions: { dx: number; dy: number }[] = cels.camera
const paths = await discoverFrames(`${repo}work/shots/${shot}`), frames = paths.length
type Cel = { drawing: number; file: string; first: number; last: number; atlas: { x: number; y: number; width: number; height: number } }
const mine: Cel[] = cels.cels.filter((c: { layer: number }) => layer === 'all' || c.layer === layer)
if (!mine.length) throw new Error(`No cel of layer ${layer} in ${run}`)

// The world box every cel of the layer covers, with a margin, in atlas pixels, unless `box` gives one: two
// runs compare exactly only on the same box, since the growth near its edges depends on it.
const [bx0, by0, bx1, by1]: number[] = options.box ?? [
  Math.max(0, Math.min(...mine.map(c => c.atlas.x)) - margin), Math.max(0, Math.min(...mine.map(c => c.atlas.y)) - margin),
  Math.min(atlas.width, Math.max(...mine.map(c => c.atlas.x + c.atlas.width)) + margin), Math.min(atlas.height, Math.max(...mine.map(c => c.atlas.y + c.atlas.height)) + margin),
]
const bw = bx1 - bx0, bh = by1 - by0, points = bw * bh
// Point major: luma[p * frames + t], NaN where the world point is out of view; color alongside, 8 bits BGR.
const luma = new Float32Array(points * frames).fill(NaN), color = new Uint8Array(points * frames * 3)
for (let t = 0; t < frames; t++) {
  const { width, height, data } = await readFrame(paths[t])
  const ox = atlas.x + positions[t].dx, oy = atlas.y + positions[t].dy
  for (let y = 0; y < bh; y++) {
    const fy = by0 + y + oy
    if (fy < 0 || fy > height - 1) continue
    const y0 = Math.floor(fy), y1 = Math.min(height - 1, y0 + 1), wy = fy - y0
    for (let x = 0; x < bw; x++) {
      const fx = bx0 + x + ox
      if (fx < 0 || fx > width - 1) continue
      const x0 = Math.floor(fx), x1 = Math.min(width - 1, x0 + 1), wx = fx - x0
      const a = (y0 * width + x0) * 3, b = (y0 * width + x1) * 3, c = (y1 * width + x0) * 3, d = (y1 * width + x1) * 3
      const p = y * bw + x, q = (p * frames + t) * 3
      let l = 0
      for (let k = 0; k < 3; k++) {
        const v = ((data[a + k] * (1 - wx) + data[b + k] * wx) * (1 - wy) + (data[c + k] * (1 - wx) + data[d + k] * wx) * wy) / 257
        color[q + k] = Math.round(v)
        l += v * (k === 0 ? .0722 : k === 1 ? .7152 : .2126)
      }
      luma[p * frames + t] = l
    }
  }
}

/** How far point p at frame t is from point q at frame s: in luma, or with `rgb` the largest channel difference. */
const apart = (p: number, t: number, q: number, s: number) => {
  const i = p * frames + t, j = q * frames + s
  if (!rgb) return Math.abs(luma[i] - luma[j])
  return Math.max(Math.abs(color[i * 3] - color[j * 3]), Math.abs(color[i * 3 + 1] - color[j * 3 + 1]), Math.abs(color[i * 3 + 2] - color[j * 3 + 2]))
}
const seen = (p: number, t: number) => !Number.isNaN(luma[p * frames + t])

/** The share of the frames with the point in view whose value is within the tolerance of frame m's. */
const support = (p: number, m: number) => {
  let views = 0, same = 0
  for (let t = 0; t < frames; t++) {
    if (!seen(p, t)) continue
    views++; same += Number(apart(p, m, p, t) <= tolerance)
  }
  return { share: views ? same / views : 0, seen: views, same }
}

/** The consecutive frames around m whose value stays within the tolerance of frame m's. */
const holdOf = (p: number, m: number) => {
  let a = m, b = m, last = frames - 1
  while (a > 0 && seen(p, a - 1) && apart(p, m, p, a - 1) <= tolerance) a--
  while (b < frames - 1 && seen(p, b + 1) && apart(p, m, p, b + 1) <= tolerance) b++
  while (last > b && !seen(p, last)) last--
  return { from: a, to: b, toEnd: b === last }
}

/**
 * How much the value at t dominates the point's other held values: its frames in holds of at least 4
 * frames, over the most frames any one value holds that way. A walker who pauses over the snow and walks
 * on holds less than the snow does after he left; scenery a walker uncovered once holds about as long as
 * anything else there.
 */
const dominance = (p: number, t: number) => {
  const holds: { mid: number; length: number }[] = []
  for (let s = 0; s < frames;) {
    if (!seen(p, s)) { s++; continue }
    let e = s
    while (e + 1 < frames && seen(p, e + 1) && apart(p, s, p, e + 1) <= tolerance) e++
    if (e - s + 1 >= 4) holds.push({ mid: (s + e) >> 1, length: e - s + 1 })
    s = e + 1
  }
  holds.sort((a, b) => b.length - a.length)
  const reps: number[] = [], totals: number[] = []
  for (const h of holds) {
    const k = reps.findIndex(r => apart(p, r, p, h.mid) <= tolerance)
    if (k < 0) { reps.push(h.mid); totals.push(h.length) } else totals[k] += h.length
  }
  const mine = reps.findIndex(r => apart(p, r, p, t) <= tolerance)
  return mine < 0 ? 0 : totals[mine] / Math.max(...totals)
}

// Per frame, every point of the box: bit 2 strict scenery, bit 4 scenery (strict or grown).
const labels = new Map<number, Uint8Array>()
const labelsAt = (t: number) => {
  const known = labels.get(t)
  if (known) return known
  const strict = new Uint8Array(points)
  for (let p = 0; p < points; p++) strict[p] = Number(seen(p, t) && support(p, t).share >= share)
  // The growth starts only where a whole square of 2 * seedErode + 1 is strict: a thin strip of strict
  // pixels is as often a character's line that matches, by chance, a dark line it covered earlier.
  const rows = new Uint8Array(points), sources = new Uint8Array(points), r = seedErode
  for (let y = 0; y < bh; y++) for (let x = 0; x < bw; x++) {
    let all = 1
    for (let k = -r; k <= r && all; k++) all = x + k >= 0 && x + k < bw ? strict[y * bw + x + k] : 0
    rows[y * bw + x] = all
  }
  for (let y = 0; y < bh; y++) for (let x = 0; x < bw; x++) {
    let all = 1
    for (let k = -r; k <= r && all; k++) all = y + k >= 0 && y + k < bh ? rows[(y + k) * bw + x] : 0
    sources[y * bw + x] = all
  }
  const label = new Uint8Array(points), origin = new Int32Array(points), queue = new Int32Array(points)
  let tail = 0
  for (let p = 0; p < points; p++) {
    label[p] = strict[p] ? 6 : 0
    if (sources[p]) { origin[p] = p; queue[tail++] = p }
  }
  const reached = sources.slice()
  for (let head = 0; head < tail; head++) {
    const p = queue[head], x = p % bw
    for (const q of [x > 0 ? p - 1 : -1, x < bw - 1 ? p + 1 : -1, p - bw, p + bw]) {
      if (q < 0 || q >= points || reached[q] || !seen(q, t) || (grow === 'color' && (apart(q, t, p, t) > step || apart(q, t, origin[p], t) > tolerance))) continue
      if (!strict[q]) {
        const h = holdOf(q, t)
        if (h.to - h.from + 1 < hold || (h.toEnd && !openEnd) || (dominant > 0 && dominance(q, t) < dominant)) continue
      }
      reached[q] = 1; label[q] |= 4; origin[q] = origin[p]; queue[tail++] = q
    }
  }
  labels.set(t, label)
  return label
}

/** The frame a cel pixel is judged at: the cel's middle frame, else the nearest frame of the cel with it in view. */
const frameFor = (p: number, cel: Cel, m: number) => {
  if (seen(p, m)) return m
  for (let d = 1; d <= cel.last - cel.first; d++) {
    if (m + d <= cel.last && seen(p, m + d)) return m + d
    if (m - d >= cel.first && seen(p, m - d)) return m - d
  }
  return -1
}

// `fit` is the mean luma difference between the cel's color and the source it was placed over, and `off`
// the same two pixels to the right: a placement error shows as a fit no better than the off one.
type Tally = { pixels: number; strict: number; scenery: number; fit: number; off: number }
const total: Tally = { pixels: 0, strict: 0, scenery: 0, fit: 0, off: 0 }
if (options.carve) { await mkdir(options.carve, { recursive: true }); await copyFile(`${run}/${celsName}`, `${options.carve}/${celsName}`); await copyFile(`${run}/${cels.plate}`, `${options.carve}/${cels.plate}`) }
console.log(`box ${bx0},${by0} to ${bx1},${by1}`)
const views = new Map<number, number[]>((options.views ?? []).map((v: number | number[]) => typeof v === 'number' ? [v, []] : [v[0], v.slice(1)]))
const pct = (n: number, d: number) => `${(100 * n / Math.max(1, d)).toFixed(1)}%`
console.log(`run ${basename(run)}, shot ${shot}, layer ${layer}: ${mine.length} cels; tolerance ${tolerance}, share ${share}, ${grow} growth from strict squares of ${2 * seedErode + 1} through ${hold}-frame holds${dominant ? ` dominating ${dominant}` : ''}${grow === 'color' ? ` in steps of ${step}` : ''}${openEnd ? ', holds to the end included' : ''}; ${rgb ? 'every channel' : 'luma'} compared`)
console.log('cel  frames    mid  pixels   strict  share   scenery  share  character   fit   off')
for (const cel of mine) {
  const m = Math.floor((cel.first + cel.last) / 2), { width: cw, height: ch } = cel.atlas
  using decoded = decodeImage(new Uint8Array(await readFile(`${run}/${cel.file}`)), IMREAD_UNCHANGED)
  if (decoded.cols !== cw || decoded.rows !== ch) throw new Error(`${cel.file} is ${decoded.cols}x${decoded.rows}, the JSON says ${cw}x${ch}`)
  const alpha = decoded.data16U
  // The cel's box plus 24 pixels, for the views. Label bits: 1 cel pixel, 2 strict scenery, 4 scenery.
  const gx0 = Math.max(bx0, cel.atlas.x - 24), gy0 = Math.max(by0, cel.atlas.y - 24)
  const gw = Math.min(bx1, cel.atlas.x + cw + 24) - gx0, gh = Math.min(by1, cel.atlas.y + ch + 24) - gy0
  const grid = new Uint8Array(gw * gh), index = (gx: number, gy: number) => (gy0 + gy - by0) * bw + (gx0 + gx - bx0)
  const tally: Tally = { pixels: 0, strict: 0, scenery: 0, fit: 0, off: 0 }
  for (let gy = 0; gy < gh; gy++) for (let gx = 0; gx < gw; gx++) {
    const u = gx0 + gx - cel.atlas.x, v = gy0 + gy - cel.atlas.y, g = gy * gw + gx, p = index(gx, gy)
    if (!(u >= 0 && v >= 0 && u < cw && v < ch && alpha[(v * cw + u) * 4 + 3] / 65535 > .5)) { if (seen(p, m)) grid[g] = labelsAt(m)[p]; continue }
    const t = frameFor(p, cel, m)
    if (t < 0) continue
    grid[g] = 1 | labelsAt(t)[p]
    tally.pixels++; tally.strict += (grid[g] >> 1) & 1; tally.scenery += (grid[g] >> 2) & 1
    const k = (v * cw + u) * 4, own = (.0722 * alpha[k] + .7152 * alpha[k + 1] + .2126 * alpha[k + 2]) / 257, beside = luma[(p + 2) * frames + t]
    tally.fit += Math.abs(own - luma[p * frames + t]); tally.off += Number.isNaN(beside) ? 0 : Math.abs(own - beside)
  }
  for (const key of ['pixels', 'strict', 'scenery', 'fit', 'off'] as const) total[key] += tally[key]
  const fits = `${(tally.fit / Math.max(1, tally.pixels)).toFixed(1).padStart(5)} ${(tally.off / Math.max(1, tally.pixels)).toFixed(1).padStart(5)}`
  console.log(`D${String(cel.drawing).padStart(2, '0')}  ${`${cel.first}-${cel.last}`.padEnd(8)} ${String(m).padStart(4)} ${String(tally.pixels).padStart(7)} ${String(tally.strict).padStart(8)} ${pct(tally.strict, tally.pixels).padStart(6)} ${String(tally.scenery).padStart(8)} ${pct(tally.scenery, tally.pixels).padStart(6)} ${String(tally.pixels - tally.scenery).padStart(9)} ${fits}`)
  if (options.carve) {
    // A copy of the run whose cels lose what the labels call scenery, looked up `carveShift` pixels away: an
    // aligned carve must score zero and a shifted one must not.
    const [sx, sy]: number[] = options.carveShift ?? [0, 0], carved = alpha.slice()
    for (let v = 0; v < ch; v++) for (let u = 0; u < cw; u++) {
      const ax = cel.atlas.x + u + sx, ay = cel.atlas.y + v + sy
      if (ax < bx0 || ay < by0 || ax >= bx1 || ay >= by1) continue
      const p = (ay - by0) * bw + (ax - bx0), t = frameFor(p, cel, m)
      if (t >= 0 && labelsAt(t)[p] & 4) carved[(v * cw + u) * 4 + 3] = 0
    }
    await writeRgba(`${options.carve}/${cel.file}`, cw, ch, carved)
  }
  const view = views.get(cel.drawing)
  if (!view) continue
  // Side by side: the source at m, then strict scenery blue, grown scenery cyan, character green; outside the
  // cel dimmed, bluish where scenery and reddish where not.
  const [x0 = 0, y0 = 0, x1 = gw, y1 = gh, scale = 2] = view, vw = x1 - x0, vh = y1 - y0
  const iw = vw * 2 * scale, ih = vh * scale, image = new Uint8Array(iw * ih * 3)
  for (let gy = y0; gy < y1; gy++) for (let gx = x0; gx < x1; gx++) {
    const g = gy * gw + gx, q = (index(gx, gy) * frames + m) * 3, s = grid[g], k = (color[q] * .0722 + color[q + 1] * .7152 + color[q + 2] * .2126) * .5
    const src = [color[q], color[q + 1], color[q + 2]]
    const tinted = !(s & 1) ? src.map((c, i) => c * .35 + (s & 4 ? i === 0 ? 50 : 0 : i === 2 ? 50 : 0)) : s & 2 ? [255, 60 + k * .4, 0] : s & 4 ? [230, 220, 0] : [0, 110 + k * .6, 0]
    for (let sy = 0; sy < scale; sy++) for (let sx = 0; sx < scale; sx++) {
      const row = ((gy - y0) * scale + sy) * iw
      image.set(src, (row + (gx - x0) * scale + sx) * 3)
      image.set(tinted, (row + (vw + gx - x0) * scale + sx) * 3)
    }
  }
  const file = `${options.out ?? `${repo}test/out/pixel-cel-scenery`}-${tag}-D${String(cel.drawing).padStart(2, '0')}${view.length ? `-${x0}-${y0}` : ''}.png`
  await writePreview(file, iw, ih, image)
  console.log(`     view ${file} (grid origin ${gx0},${gy0} in the atlas)`)
}

if (options.points?.length) {
  const dumpCamera = options.dump ? JSON.parse(await readFile(`${options.dump}/camera.json`, 'utf8')) : undefined
  const evidence = dumpCamera ? await loadEvidence(options.dump, dumpCamera) : undefined
  const plate = await (async () => {
    using decoded = decodeImage(new Uint8Array(await readFile(`${run}/${cels.plate}`)), IMREAD_UNCHANGED)
    return { data: decoded.data16U.slice(), width: decoded.cols }
  })()
  const every: number = options.every ?? 4
  for (const [t, x, y] of options.points as [number, number, number][]) {
    const ax = Math.round(x - positions[t].dx - atlas.x), ay = Math.round(y - positions[t].dy - atlas.y)
    if (ax < bx0 || ay < by0 || ax >= bx1 || ay >= by1) { console.log(`point ${t} ${x},${y}: outside the layer's box`); continue }
    const p = (ay - by0) * bw + (ax - bx0), l = luma[p * frames + t], s = support(p, t), h = holdOf(p, t), label = labelsAt(t)[p]
    const k = (ay * plate.width + ax) * 4, d = plate.data, pl = d[k + 3] / 65535 > .5 ? (.0722 * d[k] + .7152 * d[k + 1] + .2126 * d[k + 2]) / 257 : NaN
    console.log(`point ${t} ${x},${y} (atlas ${ax},${ay}): luma ${l.toFixed(1)}, matches ${s.same} of ${s.seen} in-view frames (${(100 * s.share).toFixed(0)}%), holds ${h.from}-${h.to}${h.toEnd ? ' (to the end)' : ''} -> ${label & 2 ? 'STRICT SCENERY' : label & 4 ? 'GROWN SCENERY' : 'CHARACTER'}; run plate ${Number.isNaN(pl) ? 'none' : `${pl.toFixed(1)} (${Math.abs(pl - l) <= tolerance ? 'matches' : 'differs'})`}`)
    console.log(`  every ${every} frames from 0: ${Array.from({ length: Math.ceil(frames / every) }, (_, j) => { const v = luma[p * frames + j * every]; return Number.isNaN(v) ? '.' : v.toFixed(0) }).join(' ')}`)
    if (!evidence) continue
    const a = ay * evidence.atlas.width + ax, events: string[] = []
    for (const [pair, e] of evidence.pairs.entries()) {
      const i = e.indices.indexOf(a)
      if (i >= 0) events.push(`${pair}:${e.flags[i]}`)
    }
    console.log(`  change events (pair:flags): ${events.join(' ') || 'none'}`)
  }
}
console.log(`TOTAL ${basename(run)} layer ${layer}: ${mine.length} cels, ${total.pixels} pixels, scenery ${total.scenery} (${pct(total.scenery, total.pixels)}), strict scenery ${total.strict} (${pct(total.strict, total.pixels)}), character ${total.pixels - total.scenery}, fit ${(total.fit / Math.max(1, total.pixels)).toFixed(2)} (off ${(total.off / Math.max(1, total.pixels)).toFixed(2)})`)
