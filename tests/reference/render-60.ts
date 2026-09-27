// Usage: node --import tsx tests/reference/render-60.ts <stage> [shot]
// The extracted layers rendered at 60 fps (src/pixel-render60.ts): every layer moves along its own path, read between
// source frames with a cubic through the samples, and each layer holds the drawing of the source frame showing, so a
// new drawing appears at the first 60 fps instant of its source frame and two drawings are never mixed. Inputs:
//   market-pan: run 090's exports (the scene driver's format, one animated layer over the plate, both on the camera);
//     frames 0 to 4 have no drawing and show the plate alone, as tests/pixel-recompose.ts rebuilds them.
//   street-busy: run 016 (backdrop.png and backdrop.json sliding with their drift, layer/f<t>.png held on screen).
//     Backdrop points no frame showed as backdrop (atlas alpha under 1) have nothing to render from: they take the source
//     frame showing, moved with the backdrop (fillUnknown), so at a source frame's own instant a pixel nothing covers is
//     that frame's pixel. FILL=0 leaves them as street-extract.ts's rebuild has them (black where the atlas is empty).
// MARKET_RUN and STREET_RUN name other runs of the same formats.
// Stages, outputs under work/reference/render/:
//   prepare-market  copies run 090's exports into market-pan/recompose/, where tests/pixel-recompose.ts can rebuild
//                   them with VIEW=<every frame> without writing into the run folder.
//   check-market    the renderer at every source frame against pixel-recompose's rebuild of the copy: its per frame
//                   tallies (pixel-recompose-market-pan.json, error sums included) and its VIEW pictures' middle panel
//                   (the rebuild floored to 8 bits). Control: the same comparison at 0.4 frame later must differ.
//   check-street    the renderer with FILL=0 at every source frame against street-extract.ts's rebuild, written out
//                   again below (streetReference) since that script keeps its rebuild to itself; the reference's own
//                   tallies must reproduce the run's rebuild.txt. Same control. Then the fill: at every source frame the
//                   filled render must equal the unfilled one wherever the atlas knows the backdrop, and the source
//                   wherever the layer is empty and the atlas knows nothing, with the error there before and after.
//   check-marks     how well dragMarks finds dragged background where the answer is known: on street-busy's held
//                   pairs (t - 1, t) of street-common.ts, the drawing of t - 1 held over the backdrop moved to t is
//                   compared with the real frame t (street-extract.ts's interp test: redrawn pixels and 4 px round
//                   them, and the outer 2 px, left out; the redraws against frame t - 1 moved by the backdrop's step, as
//                   that test now takes them), and a layer pixel over 12 codes off is background carried or
//                   a wrong rim. Marks at the full step against it, tune and held out pairs apart, next to two simpler
//                   rules: the frame within 6 codes of the backdrop, and any layer pixel whose backdrop changed.
//   render <shot>   every 60 fps frame into <shot>-60.mkv (lossless RGB H.264) and <shot>-60.mp4 (4:2:0 preview, CRF
//                   12), the source held to 60 beside the render into <shot>-side-by-side.mkv and .mp4, stills at the
//                   in-between instants STILLS (source times, default n + 0.4 for n = 12, 24, ..., 96) and per output
//                   instant the counts of dragMarks into <shot>-60.json. VIDEO=0 skips the videos.
// Marks (dragMarks, on the source frame's grid, shifted with the layer to the nearest pixel): the layer green, layer
// pixels whose frame follows the background's texture while the background moved under them red (background the layer
// carries, dragged), background pixels the backdrop misses at the source frame blue (drawing the layer left out).
import { spawn } from 'node:child_process'
import { copyFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { BORDER_REPLICATE, CV_32FC3, CV_64FC1, CV_8UC1, IMREAD_UNCHANGED, INTER_CUBIC, MORPH_ELLIPSE, Mat, WARP_INVERSE_MAP, decodeImage, dilate, getStructuringElement, initOpenCV, matFromArray, warpAffine } from '@banou/opencv-wasm'
import { discoverFrames, readFrame, writePreview } from '../../src/io.ts'
import { pixelFrame } from '../../src/pixel-frame.ts'
import { renderPlate, type LayerPlate, type PlateDrift } from '../../src/pixel-plate.ts'
import { redrawnPixels } from '../../src/pixel-street.ts'
import { HELD_OUT, HELD_PAIRS, TUNE } from './street-common.ts'
import { Mark, dragMarks, fillUnknown, gridAt, leaveUnknown, uncomposite, outputCount, overPremultiplied, overStraight, pathAt, placeImage, sourceTime, type Position } from '../../src/pixel-render60.ts'

await initOpenCV()
const [stage, shotName = 'market-pan'] = process.argv.slice(2)
const out = 'work/reference/render', marketRun = process.env.MARKET_RUN ?? 'test/out/runs/090-2026-09-27-1644-market-pan-woman-extract-ensemble'
const streetRun = process.env.STREET_RUN ?? 'work/reference/street-busy/runs/016-20260927-0814-final-p3', copy = `${out}/market-pan/recompose`
const pictures = '/home/banou/.claude/jobs/db5d2481/tmp/render'
mkdirSync(`${out}/stills`, { recursive: true })
mkdirSync(pictures, { recursive: true })

type Image = { width: number; height: number; rgba: Float32Array }
/** What a shot renders at one source time: the frame, the animated layer's coverage and the background under it. */
type Rendered = { out: Float32Array; alpha: Float32Array; behind: Float32Array; filled?: number }
type Shot = {
  name: string; frames: number; width: number; height: number
  source: (n: number) => Promise<Float32Array>
  render: (t: number) => Rendered
  /** The background at time t as the animated layer sees it: placed where it is at t, less the layer's own move since frame n. */
  behindFromLayer: (t: number, n: number) => Float32Array
  /** How far the animated layer moved on screen from frame n to time t. */
  layerMove: (t: number, n: number) => Position
  /** Where the background is known at time t (0..1 a pixel); left out when it is known everywhere. */
  known?: (t: number) => Float32Array
}
const minus = (a: Position, b: Position): Position => ({ dx: a.dx - b.dx, dy: a.dy - b.dy })

// market-pan, read exactly as tests/pixel-recompose.ts reads the scene driver's exports.
const loadMarket = async (dir: string): Promise<Shot & { rebuild: (t: number) => Rendered & { known: Uint8Array; celAlpha: Float32Array; planeAlpha: Float32Array } }> => {
  const scene = JSON.parse(readFileSync(`${dir}/pixel-layers-market-pan.json`, 'utf8')), celsFile = JSON.parse(readFileSync(`${dir}/pixel-cels-market-pan.json`, 'utf8'))
  const premultiplied = (file: string): Image => {
    using decoded = decodeImage(new Uint8Array(readFileSync(`${dir}/${file}`)), IMREAD_UNCHANGED)
    const source = decoded.data16U, rgba = new Float32Array(source.length)
    for (let k = 0; k < source.length; k += 4) {
      const a = source[k + 3] / 65535
      for (let c = 0; c < 3; c++) rgba[k + c] = source[k + c] / 257 * a
      rgba[k + 3] = a
    }
    return { width: decoded.cols, height: decoded.rows, rgba }
  }
  const plateImage = premultiplied(celsFile.plate), atlas = celsFile.atlas
  const plate: LayerPlate = { atlas, data: new Float32Array(atlas.width * atlas.height * 3), count: new Uint16Array(atlas.width * atlas.height) }
  for (let a = 0; a < plate.count.length; a++) {
    const alpha = plateImage.rgba[a * 4 + 3]
    if (alpha <= 0) continue
    plate.count[a] = 1
    for (let c = 0; c < 3; c++) plate.data[a * 3 + c] = plateImage.rgba[a * 4 + c] / alpha
  }
  const drift = scene.drift as { cell: number; columns: number; rows: number; frames: number[][] } | undefined
  const driftFrames = drift?.frames.map(f => Float32Array.from(f))
  const width = scene.width as number, height = scene.height as number, positions = celsFile.camera as Position[]
  const planes: { image: Image; atlas: { x: number; y: number }; path: Position[]; backdrop: boolean }[] = []
  for (const plane of scene.sliding ?? []) planes.push({ image: premultiplied(plane.image), atlas: plane.atlas, path: plane.path, backdrop: !!plane.backdrop })
  const cels: { image: Image; x: number; y: number; first: number; last: number }[] = []
  for (const cel of celsFile.cels) cels.push({ image: premultiplied(cel.file), x: cel.atlas.x, y: cel.atlas.y, first: cel.first, last: cel.last })
  const paths = await discoverFrames('work/shots/market-pan'), frames = paths.length
  // The plate at a camera position, its drift read at time t (the recompose's renderPlate with a one position camera).
  const plateAt = (position: Position, t: number) => {
    const at: LayerPlate = driftFrames && drift ? { ...plate, drift: { cell: drift.cell, columns: drift.columns, rows: drift.rows, frames: [Float32Array.from(gridAt(driftFrames, t))] } satisfies PlateDrift } : plate
    return renderPlate(at, { width, height, positions: [position] }, 0)
  }
  const place = (image: Image, x0: number, y0: number) => placeImage(image.rgba, image.width, image.height, 4, x0, y0, width, height, 'constant')
  const full = (t: number) => {
    const frame = Math.max(0, Math.min(frames - 1, Math.floor(t))), position = pathAt(positions, t), rendered = plateAt(position, t)
    const data = rendered.data, known = rendered.known, celAlpha = new Float32Array(width * height), planeAlpha = new Float32Array(width * height)
    const overKnown = (layer: Float32Array, alphaOut?: Float32Array) => {
      overPremultiplied(data, layer, alphaOut)
      for (let p = 0; p < known.length; p++) if (Math.min(1, Math.max(0, layer[p * 4 + 3])) > .999) known[p] = 1
    }
    for (const plane of planes) { const at = pathAt(plane.path, t); overKnown(place(plane.image, at.dx + plane.atlas.x, at.dy + plane.atlas.y), plane.backdrop ? undefined : planeAlpha) }
    const behind = data.slice()
    for (const cel of cels) if (cel.first <= frame && frame <= cel.last) overKnown(place(cel.image, position.dx + atlas.x + cel.x, position.dy + atlas.y + cel.y), celAlpha)
    return { out: data, alpha: celAlpha, behind, known, celAlpha, planeAlpha }
  }
  return {
    name: 'market-pan', frames, width, height,
    source: async n => pixelFrame(await readFrame(paths[n])).data,
    render: full, rebuild: full,
    behindFromLayer: (t, n) => plateAt(minus(pathAt(positions, t), minus(pathAt(positions, t), positions[n])), t).data,
    layerMove: (t, n) => minus(pathAt(positions, t), positions[n]),
  }
}

// street-busy, read as tests/reference/street-extract.ts writes it.
type Drift = { cell: number; columns: number; rows: number; frames: number[][] }
type Backdrop = { atlas: { x: number; y: number; width: number; height: number }; path: Position[]; drift: Drift }
const readLayer = (file: string) => {
  using decoded = decodeImage(new Uint8Array(readFileSync(file)), IMREAD_UNCHANGED)
  const s = decoded.data16U, n = decoded.cols * decoded.rows, color = new Float32Array(n * 3), alpha = new Float32Array(n)
  for (let p = 0; p < n; p++) { for (let c = 0; c < 3; c++) color[p * 3 + c] = s[p * 4 + c] / 257; alpha[p] = s[p * 4 + 3] / 65535 }
  return { color, alpha, width: decoded.cols, height: decoded.rows }
}
/** street-extract.ts's drift field: bilinear between cell centers, each grid index clamped below columns - 1.001. */
const streetDrift = (drift: Drift, grid: ArrayLike<number>, W: number, H: number) => {
  const field = new Float32Array(W * H * 3), { cell, columns: CX, rows: CY } = drift
  for (let y = 0; y < H; y++) {
    const gy = Math.max(0, Math.min(CY - 1.001, (y + .5) / cell - .5)), iy = Math.floor(gy), fy = gy - iy
    for (let x = 0; x < W; x++) {
      const gx = Math.max(0, Math.min(CX - 1.001, (x + .5) / cell - .5)), ix = Math.floor(gx), fx = gx - ix
      const k00 = (iy * CX + ix) * 3, k10 = k00 + 3, k01 = k00 + CX * 3, k11 = k01 + 3, o = (y * W + x) * 3
      for (let c = 0; c < 3; c++) field[o + c] = (1 - fy) * ((1 - fx) * grid[k00 + c] + fx * grid[k10 + c]) + fy * ((1 - fx) * grid[k01 + c] + fx * grid[k11 + c])
    }
  }
  return field
}
const readBgr16 = (t: number, n: number) => {
  const raw = readFileSync(`work/reference/street-busy/cache/f${t}.bgr16`), u16 = new Uint16Array(raw.buffer, raw.byteOffset, raw.byteLength / 2), bgr = new Float32Array(n * 3)
  for (let i = 0; i < bgr.length; i++) bgr[i] = u16[i] / 257
  return bgr
}
const loadStreet = (dir: string, fill = process.env.FILL !== '0'): Shot & { known: (t: number) => Float32Array } => {
  const info: Backdrop = JSON.parse(readFileSync(`${dir}/backdrop.json`, 'utf8')), image = readLayer(`${dir}/backdrop.png`), W = 1920, H = 1080, frames = info.path.length
  const knownPlane = Float32Array.from({ length: image.alpha.length * 3 }, (_, k) => image.alpha[k / 3 | 0])
  let cached: { frame: number; layer: ReturnType<typeof readLayer> } | undefined, cachedSource: { frame: number; bgr: Float32Array } | undefined
  const layerOf = (frame: number) => {
    if (cached?.frame !== frame) cached = { frame, layer: readLayer(`${dir}/layer/f${frame}.png`) }
    return cached.layer
  }
  // The fill's fallback: source frame n with its own translucent layer taken back out (uncomposite; UNCOMPOSITE=0, the
  // control, leaves the layer in and so draws a translucent effect twice).
  const sourceOf = (frame: number) => {
    if (cachedSource?.frame !== frame) { const layer = layerOf(frame), bgr = readBgr16(frame, W * H); cachedSource = { frame, bgr: process.env.UNCOMPOSITE === '0' ? bgr : uncomposite(bgr, layer.color, layer.alpha) } }
    return cachedSource.bgr
  }
  /** The atlas alpha placed where the backdrop is at time t, one value a pixel. */
  const known = (t: number) => {
    const position = pathAt(info.path, t), plane = placeImage(knownPlane, image.width, image.height, 3, info.atlas.x + position.dx, info.atlas.y + position.dy, W, H, 'replicate')
    return Float32Array.from({ length: W * H }, (_, p) => plane[p * 3])
  }
  /** The backdrop at time t; with the fill, what the atlas misses is source frame n moved with the backdrop from n to t. */
  const backdropAt = (t: number, n: number) => {
    const position = pathAt(info.path, t)
    const b = placeImage(image.color, image.width, image.height, 3, info.atlas.x + position.dx, info.atlas.y + position.dy, W, H, 'replicate'), d = streetDrift(info.drift, gridAt(info.drift.frames, t), W, H)
    for (let k = 0; k < b.length; k++) b[k] += d[k]
    if (!fill) return { behind: b, filled: 0 }
    const moved = placeImage(sourceOf(n), W, H, 3, position.dx - info.path[n].dx, position.dy - info.path[n].dy, W, H, 'replicate')
    return { behind: b, filled: fillUnknown(b, known(t), moved) }
  }
  return {
    name: 'street-busy', frames, width: W, height: H, known,
    source: async n => readBgr16(n, W * H),
    render: t => {
      const frame = Math.max(0, Math.min(frames - 1, Math.floor(t))), { behind, filled } = backdropAt(t, frame), layer = layerOf(frame), data = behind.slice()
      overStraight(data, layer.color, layer.alpha)
      return { out: data, alpha: layer.alpha, behind, filled }
    },
    // The drawings hold still on screen, so the layer never moves and sees the backdrop where it is at t.
    behindFromLayer: (t, n) => backdropAt(t, n).behind,
    layerMove: () => ({ dx: 0, dy: 0 }),
  }
}

/** street-extract.ts's rebuild of frame t, written out again from that script (its shifted, driftField and backdropAt). */
const streetReference = (dir: string) => {
  const info: Backdrop = JSON.parse(readFileSync(`${dir}/backdrop.json`, 'utf8')), image = readLayer(`${dir}/backdrop.png`), W = 1920, H = 1080, N = W * H
  const shifted = (source: Float32Array, w: number, h: number, sx: number, sy: number) => {
    using m = matFromArray(h, w, CV_32FC3, source), r = new Mat(), tr = matFromArray(2, 3, CV_64FC1, [1, 0, sx, 0, 1, sy])
    warpAffine(m, r, tr, { width: W, height: H }, INTER_CUBIC | WARP_INVERSE_MAP, BORDER_REPLICATE)
    return r.data32F.slice()
  }
  const knownPlane = Float32Array.from({ length: image.alpha.length * 3 }, (_, k) => image.alpha[k / 3 | 0])
  return (t: number) => {
    const b = shifted(image.color, info.atlas.width, info.atlas.height, -(info.atlas.x + info.path[t].dx), -(info.atlas.y + info.path[t].dy)), d = streetDrift(info.drift, info.drift.frames[t], W, H)
    for (let k = 0; k < b.length; k++) b[k] += d[k]
    const { color, alpha } = readLayer(`${dir}/layer/f${t}.png`), rebuilt = new Float32Array(N * 3)
    for (let p = 0; p < N; p++) for (let c = 0; c < 3; c++) rebuilt[p * 3 + c] = alpha[p] * color[p * 3 + c] + (1 - alpha[p]) * b[p * 3 + c]
    return { rebuilt, alpha, known: shifted(knownPlane, info.atlas.width, info.atlas.height, -(info.atlas.x + info.path[t].dx), -(info.atlas.y + info.path[t].dy)) }
  }
}

const difference = (a: Float32Array, b: Float32Array) => {
  let max = 0, differing = 0
  for (let k = 0; k < a.length; k++) { const d = Math.abs(a[k] - b[k]); if (d > 0) differing++; if (d > max) max = d }
  return { max, differing }
}

if (stage === 'prepare-market') {
  mkdirSync(copy, { recursive: true })
  const cels = JSON.parse(readFileSync(`${marketRun}/pixel-cels-market-pan.json`, 'utf8'))
  for (const file of ['pixel-layers-market-pan.json', 'pixel-cels-market-pan.json', cels.plate, ...cels.cels.map((c: { file: string }) => c.file)]) copyFileSync(`${marketRun}/${file}`, `${copy}/${file}`)
  console.log(`copied ${cels.cels.length + 3} files into ${copy}; now VIEW=${Array.from({ length: 117 }, (_, t) => t).join(',')} node --import tsx tests/pixel-recompose.ts market-pan ${copy}`)
}

if (stage === 'check-market') {
  const shot = await loadMarket(copy), recompose = JSON.parse(readFileSync(`${copy}/pixel-recompose-market-pan.json`, 'utf8'))
  const original = JSON.parse(readFileSync(`${marketRun}/pixel-recompose-market-pan.json`, 'utf8'))
  const { width, height } = shot, classes = ['cel interior', 'cel edge', 'plane rim', 'scene'] as const
  type Tally = { pixels: number; within3: number; within6: number; within12: number; error: number }
  // pixel-recompose.ts's tallies of one frame, from a rebuild and its classes.
  const tallies = (pixels: Float32Array, r: ReturnType<typeof shot.rebuild>, data: Float32Array) => {
    const counts = Object.fromEntries(classes.map(c => [c, { pixels: 0, within3: 0, within6: 0, within12: 0, error: 0 }])) as Record<(typeof classes)[number], Tally>
    let unknown = 0
    for (let y = 8; y < height - 8; y++) for (let x = 8; x < width - 8; x++) {
      const p = y * width + x, q = p * 3
      if (!r.known[p]) { unknown++; continue }
      const kind = r.celAlpha[p] >= .99 ? 'cel interior' : r.celAlpha[p] > .01 ? 'cel edge' : r.planeAlpha[p] > .01 && r.planeAlpha[p] < .99 ? 'plane rim' : 'scene'
      const e = Math.max(Math.abs(pixels[q] - data[q]), Math.abs(pixels[q + 1] - data[q + 1]), Math.abs(pixels[q + 2] - data[q + 2]))
      const t = counts[kind]
      t.pixels++; t.within3 += Number(e <= 3); t.within6 += Number(e <= 6); t.within12 += Number(e <= 12); t.error += e
    }
    return { unknown, classes: counts }
  }
  const lines: string[] = [], summary = { frames: 0, talliesEqual: 0, errorSumsEqual: 0, viewFrames: 0, viewPixelsDiffering: 0, viewMaxDifference: 0, renderAgainstTalliesMaxError: 0, control: { frames: 0, viewPixelsDiffering: 0, viewMaxDifference: 0 } }
  const totalsSame = JSON.stringify(recompose.totals) === JSON.stringify(original.totals)
  for (let n = 0; n < shot.frames; n++) {
    const r = shot.rebuild(n), pixels = await shot.source(n), mine = tallies(pixels, r, r.out), theirs = recompose.perFrame[n]
    let equal = mine.unknown === theirs.unknown, sumsEqual = true
    for (const kind of classes) {
      const a = mine.classes[kind], b = theirs.classes[kind]
      if (a.pixels !== b.pixels || a.within3 !== b.within3 || a.within6 !== b.within6 || a.within12 !== b.within12) equal = false
      if (a.error !== b.error) sumsEqual = false
      summary.renderAgainstTalliesMaxError = Math.max(summary.renderAgainstTalliesMaxError, Math.abs(a.error - b.error))
    }
    summary.frames++; summary.talliesEqual += Number(equal); summary.errorSumsEqual += Number(sumsEqual)
    const view = `${copy}/pixel-recompose-market-pan-${n}.png`
    let viewNote = ''
    if (existsSync(view)) {
      using decoded = decodeImage(new Uint8Array(readFileSync(view)), IMREAD_UNCHANGED)
      // A copy at once: a view of the Mat's memory detaches when a later render grows the WASM heap, and every read of
      // it then gives undefined (the first control, at 0.4, read 0 differences that way).
      const panel = decoded.data.slice(), compare = (data: Float32Array) => {
        let differing = 0, max = 0
        for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
          const p = y * width + x, v = (y * width * 3 + width + x) * 3
          for (let c = 0; c < 3; c++) {
            const d = Math.abs(Math.trunc(Math.max(0, Math.min(255, data[p * 3 + c]))) - panel[v + c])
            if (d !== 0) { differing++; max = Math.max(max, Number.isNaN(d) ? Infinity : d) }
          }
        }
        return { differing, max }
      }
      const at = compare(r.out)
      summary.viewFrames++; summary.viewPixelsDiffering += at.differing; summary.viewMaxDifference = Math.max(summary.viewMaxDifference, at.max)
      viewNote = `, view: ${at.differing} channel values differ (max ${at.max})`
      // The control: the render 0.4 frame later is a different picture, so this comparison can fail.
      if (n % 12 === 0 && n + 1 < shot.frames) {
        const later = compare(shot.render(n + .4).out)
        summary.control.frames++; summary.control.viewPixelsDiffering += later.differing; summary.control.viewMaxDifference = Math.max(summary.control.viewMaxDifference, later.max)
        viewNote += `; control at ${n}.4: ${later.differing} differ (max ${later.max})`
      }
    }
    lines.push(`f${n}${n % 2 ? '' : ' (a 60 fps instant)'}: tallies ${equal ? 'equal' : 'DIFFER'}, error sums ${sumsEqual ? 'equal' : 'differ'}${viewNote}`)
    if (n % 20 === 0) console.log(lines.at(-1))
  }
  const report = { note: 'The renderer at every source frame against tests/pixel-recompose.ts run on a copy of run 090: its per frame tallies against the source (error sums in float64, so equal sums mean equal floats) and its VIEW middle panel (the rebuild truncated to 8 bits).', copyTotalsEqualRun090: totalsSame, ...summary }
  writeFileSync(`${out}/market-pan/check.json`, JSON.stringify(report, null, 1))
  writeFileSync(`${out}/market-pan/check.txt`, lines.join('\n') + '\n')
  console.log(JSON.stringify(report, null, 1))
}

if (stage === 'check-street') {
  const shot = loadStreet(streetRun, false), filledShot = loadStreet(streetRun, true), reference = streetReference(streetRun), W = 1920, H = 1080, N = W * H
  const fillSummary = { frames: 0, changedWhereKnown: 0, emptyPixels: 0, emptyNotSource: 0, emptyOver24Before: 0, emptyOver24After: 0, partialPixels: 0, translucentPixels: 0, translucentOffSource: 0, translucentMaxError: 0 }
  type Tally = { pixels: number; within3: number; within6: number; within12: number }
  const tally = (): Tally => ({ pixels: 0, within3: 0, within6: 0, within12: 0 })
  const add = (into: Tally, e: number) => { into.pixels++; if (e <= 3) into.within3++; if (e <= 6) into.within6++; if (e <= 12) into.within12++ }
  const show = (name: string, v: Tally) => `${name}: ${v.pixels} px, within 3 ${(100 * v.within3 / Math.max(1, v.pixels)).toFixed(2)}%, 6 ${(100 * v.within6 / Math.max(1, v.pixels)).toFixed(2)}%, 12 ${(100 * v.within12 / Math.max(1, v.pixels)).toFixed(2)}%`
  const totals = { backdrop: tally(), 'layer interior': tally(), 'layer edge': tally(), unknown: tally() }
  const saved = readFileSync(`${streetRun}/rebuild.txt`, 'utf8').split('\n'), lines: string[] = []
  const summary = { frames: 0, identical: 0, maxDifference: 0, differing: 0, perFrameLinesMatchingRebuildTxt: 0, control: { frames: 0, maxDifference: 0, differing: 0 } }
  for (let t = 0; t < shot.frames; t++) {
    const frame = await shot.source(t), ref = reference(t), mine = shot.render(t).out, d = difference(mine, ref.rebuilt)
    summary.frames++; summary.identical += Number(d.differing === 0); summary.maxDifference = Math.max(summary.maxDifference, d.max); summary.differing += d.differing
    // The reference's own tallies, in rebuild.txt's classes and wording.
    const frameTally = { backdrop: tally(), 'layer interior': tally(), 'layer edge': tally(), unknown: tally() }
    for (let p = 0; p < N; p++) {
      let e = 0
      for (let c = 0; c < 3; c++) e = Math.max(e, Math.abs(ref.rebuilt[p * 3 + c] - frame[p * 3 + c]))
      const x = p % W, y = p / W | 0, alpha = ref.alpha
      let cls: keyof typeof totals = 'backdrop'
      if (alpha[p] > 0) {
        cls = 'layer interior'
        if (alpha[p] < 1) cls = 'layer edge'
        else for (let dy = -1; dy <= 1 && cls === 'layer interior'; dy++) for (let dx = -1; dx <= 1; dx++) {
          const xx = x + dx, yy = y + dy
          if (xx >= 0 && yy >= 0 && xx < W && yy < H && alpha[yy * W + xx] < 1) { cls = 'layer edge'; break }
        }
      } else if (ref.known[p * 3] < .99) cls = 'unknown'
      add(totals[cls], e); add(frameTally[cls], e)
    }
    const line = `f${t} ${show('backdrop', frameTally.backdrop)} | ${show('edge', frameTally['layer edge'])}`
    summary.perFrameLinesMatchingRebuildTxt += Number(saved.includes(line))
    let control = ''
    if (t % 12 === 0 && t + 1 < shot.frames) {
      const later = difference(shot.render(t + .4).out, ref.rebuilt)
      summary.control.frames++; summary.control.maxDifference = Math.max(summary.control.maxDifference, later.max); summary.control.differing += later.differing
      control = `; control at ${t}.4: ${later.differing} values differ (max ${later.max.toFixed(2)})`
    }
    // The fill at the same instant: only where the atlas misses the backdrop, and there the source where the layer is empty.
    const filled = filledShot.render(t).out, knownAt = filledShot.known(t)
    let changedWhereKnown = 0, empty = 0, notSource = 0, before24 = 0, after24 = 0, partial = 0
    for (let p = 0; p < N; p++) {
      const k = Math.max(0, knownAt[p])
      if (k >= 1 - 1e-6) { for (let c = 0; c < 3; c++) changedWhereKnown += Number(filled[p * 3 + c] !== mine[p * 3 + c]); continue }
      if (ref.alpha[p] > 0) {
        // A translucent layer pixel over backdrop no frame showed: at its own frame the render must be the frame.
        if (k <= 1e-6 && ref.alpha[p] <= .98) {
          let error = 0
          for (let c = 0; c < 3; c++) error = Math.max(error, Math.abs(filled[p * 3 + c] - frame[p * 3 + c]))
          fillSummary.translucentPixels++; fillSummary.translucentOffSource += Number(error > .5); fillSummary.translucentMaxError = Math.max(fillSummary.translucentMaxError, error)
        }
        continue
      }
      if (k > 1e-6) { partial++; continue }
      let before = 0, after = 0
      for (let c = 0; c < 3; c++) { before = Math.max(before, Math.abs(mine[p * 3 + c] - frame[p * 3 + c])); after = Math.max(after, Math.abs(filled[p * 3 + c] - frame[p * 3 + c])) }
      empty++; notSource += Number(after !== 0); before24 += Number(before > 24); after24 += Number(after > 24)
    }
    fillSummary.frames++; fillSummary.changedWhereKnown += changedWhereKnown; fillSummary.emptyPixels += empty; fillSummary.emptyNotSource += notSource
    fillSummary.emptyOver24Before += before24; fillSummary.emptyOver24After += after24; fillSummary.partialPixels += partial
    lines.push(`f${t}${t % 2 ? '' : ' (a 60 fps instant)'}: ${d.differing} values differ (max ${d.max})${control}; fill: ${changedWhereKnown} values changed where known, ${empty} empty px (${notSource} not the source; over 24 codes ${before24} before, ${after24} after), ${partial} partly known`)
    if (t % 20 === 0) console.log(lines.at(-1))
  }
  const totalLines = Object.entries(totals).map(([k, v]) => show(k, v))
  const report = { note: 'The renderer with FILL=0 at every source frame against street-extract.ts\'s rebuild (written out again here), and that reference\'s tallies against the run\'s rebuild.txt. fill: the filled render at the same frames, against the unfilled one where the atlas knows the backdrop (within 1e-6 of alpha 1) and against the source where the layer is empty and the atlas knows nothing (alpha within 1e-6 of 0), and where the layer is translucent (alpha .98 or less) over backdrop the atlas knows nothing of (translucent: off the source by over half a code).', run: streetRun, ...summary, totalsMatchingRebuildTxt: totalLines.filter(l => saved.includes(l)).length, totals: totalLines, fill: fillSummary }
  writeFileSync(`${out}/street-busy/check.json`, JSON.stringify(report, null, 1))
  writeFileSync(`${out}/street-busy/check.txt`, lines.join('\n') + '\n')
  console.log(JSON.stringify(report, null, 1))
}

if (stage === 'check-marks') {
  const shot = loadStreet(streetRun, false), W = shot.width, H = shot.height, N = W * H, path = (JSON.parse(readFileSync(`${streetRun}/backdrop.json`, 'utf8')) as Backdrop).path
  type Score = { truth: number; marked: number; hit: number }
  const rules = ['texture', 'explained', 'moved'] as const, blank = () => Object.fromEntries(rules.map(r => [r, { truth: 0, marked: 0, hit: 0 }])) as Record<(typeof rules)[number], Score>
  const split = { tune: blank(), 'held out': blank() }, lines: string[] = [], interp = readFileSync(`${streetRun}/interp.txt`, 'utf8').split('\n')
  const differs = (a: Float32Array, b: Float32Array, p: number) => Math.max(Math.abs(a[p * 3] - b[p * 3]), Math.abs(a[p * 3 + 1] - b[p * 3 + 1]), Math.abs(a[p * 3 + 2] - b[p * 3 + 2]))
  for (const t of HELD_PAIRS) {
    const previous = await shot.source(t - 1), frame = await shot.source(t), held = shot.render(t - 1), now = shot.behindFromLayer(t, t - 1)
    const predicted = now.slice(), color = new Float32Array(N * 3), alpha = held.alpha
    // The held layer's straight color back from its composite over the backdrop at t - 1.
    for (let p = 0; p < N; p++) if (alpha[p] > 0) for (let c = 0; c < 3; c++) color[p * 3 + c] = (held.out[p * 3 + c] - (1 - alpha[p]) * held.behind[p * 3 + c]) / alpha[p]
    overStraight(predicted, color, alpha)
    // Redraws against frame t - 1 moved by the backdrop's step, as street-extract.ts's interp test takes them (the frames
    // alone decide, the same for every run); the run's own plate there hid the background it drags.
    const { mask } = redrawnPixels(previous, frame, placeImage(previous, W, H, 3, path[t].dx - path[t - 1].dx, path[t].dy - path[t - 1].dy, W, H, 'replicate'), W, H)
    using m = matFromArray(H, W, CV_8UC1, mask), grown = new Mat(), kernel = getStructuringElement(MORPH_ELLIPSE, { width: 9, height: 9 })
    dilate(m, grown, kernel)
    const skip = grown.data.slice(), { marks } = dragMarks(previous, held.behind, now, alpha, W, H)
    const part = TUNE.includes(t) ? split.tune : split['held out'], pair = blank()
    // The control: every layer pixel scored as street-extract.ts's interp test scores it (alpha over 0), whose counts
    // its interp.txt holds per pair.
    let inside = 0, insideOver = 0
    for (let p = 0; p < N; p++) {
      const x = p % W, y = p / W | 0
      if (skip[p] || x < 2 || y < 2 || x >= W - 2 || y >= H - 2) continue
      if (alpha[p] > 0) { inside++; insideOver += Number(differs(predicted, frame, p) > 12) }
      if (alpha[p] < .5) continue
      const truth = differs(predicted, frame, p) > 12, moved = differs(held.behind, now, p) > 12
      const flagged = { texture: marks[p] === Mark.dragged, explained: moved && differs(previous, held.behind, p) <= 6, moved }
      for (const rule of rules) for (const into of [part[rule], pair[rule]]) { into.truth += Number(truth); into.marked += Number(flagged[rule]); into.hit += Number(truth && flagged[rule]) }
    }
    const control = `inside ${insideOver} over 12 of ${inside}`
    lines.push(`${t - 1}->${t}: ${control} (${interp.some(l => l.startsWith(`${t - 1}->${t} `) && l.includes(control)) ? 'as' : 'NOT as'} in interp.txt); ` + rules.map(r => `${r} ${pair[r].hit}/${pair[r].marked} of ${pair[r].truth}`).join(', '))
    console.log(lines.at(-1))
  }
  const describe = (s: Score) => `marked ${s.marked}, of which over 12 off ${s.hit} (precision ${(100 * s.hit / Math.max(1, s.marked)).toFixed(1)}%), finding ${(100 * s.hit / Math.max(1, s.truth)).toFixed(1)}% of ${s.truth}`
  const report = Object.entries(split).map(([name, scores]) => `${name} pairs:\n` + rules.map(r => `  ${r}: ${describe(scores[r])}`).join('\n')).join('\n')
  writeFileSync(`${out}/street-busy/check-marks.txt`, `dragMarks at the full step on street-busy's held pairs (tune ${TUNE.join(' ')}; held out ${HELD_OUT.join(' ')}). Truth: layer pixels (alpha >= .5) where the drawing of t - 1 held over the backdrop at t is over 12 codes off frame t, redraws (against frame t - 1 moved by the backdrop's step) and 4 px round them left out. Rules: texture (dragMarks), explained (frame within 6 codes of the backdrop and the backdrop changed over 12), moved (the backdrop changed over 12).\n${report}\n\n${lines.join('\n')}\n`)
  console.log(report)
}

/** An ffmpeg process taking BGR frames on stdin into a lossless RGB H.264 .mkv and a 4:2:0 preview .mp4. */
const encoder = (base: string, width: number, height: number) => {
  if (process.env.VIDEO === '0') return { write: async (_: Uint8Array) => {}, end: async () => {} }
  const child = spawn('ffmpeg', [
    '-hide_banner', '-loglevel', 'error', '-nostdin', '-y', '-f', 'rawvideo', '-pixel_format', 'bgr24', '-video_size', `${width}x${height}`, '-framerate', '60', '-i', 'pipe:0',
    '-map', '0', '-c:v', 'libx264rgb', '-qp', '0', '-preset', 'veryfast', '-threads', '1', `${base}.mkv`,
    '-map', '0', '-c:v', 'libx264', '-crf', '12', '-preset', 'medium', '-tune', 'animation', '-threads', '1', '-vf', 'scale=out_color_matrix=bt709:out_range=tv',
    '-pix_fmt', 'yuv420p', '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-movflags', '+faststart', `${base}.mp4`,
  ], { stdio: ['pipe', 'ignore', 'pipe'] })
  let stderr = ''
  child.stderr.on('data', (chunk: Buffer) => { stderr += chunk.toString() })
  const closed = new Promise<number | null>(resolve => child.on('close', resolve))
  return {
    write: (frame: Uint8Array) => new Promise<void>((resolve, reject) => child.stdin.write(frame, error => error ? reject(error) : resolve())),
    end: async () => { child.stdin.end(); const code = await closed; if (code !== 0) throw new Error(`ffmpeg ${base}: ${code} ${stderr}`) },
  }
}

if (stage === 'render') {
  const shot = shotName === 'street-busy' ? loadStreet(streetRun) : await loadMarket(marketRun), { width, height, frames } = shot, size = width * height
  const count = outputCount(frames), video = encoder(`${out}/${shot.name}-60`, width, height), side = encoder(`${out}/${shot.name}-side-by-side`, width * 2, height)
  const stills = new Set((process.env.STILLS ?? '12.4,24.4,36.4,48.4,60.4,72.4,84.4,96.4').split(',').filter(Boolean).map(Number))
  const to8 = (data: Float32Array) => Uint8Array.from(data, v => Math.round(Math.max(0, Math.min(255, v))))
  let held: { n: number; source: Float32Array; source8: Uint8Array; alpha: Float32Array; behind: Float32Array; known?: Float32Array } | undefined
  const perOutput: { k: number; time: number; frame: number; exact: boolean; move: Position; filled: number; layer: number; dragged: number; missed: number; unknown: number }[] = []
  const started = performance.now()
  for (let k = 0; k < count; k++) {
    const s = sourceTime(k), n = Math.min(frames - 1, s.frame), rendered = shot.render(s.time), frame8 = to8(rendered.out)
    if (held?.n !== n) {
      const source = await shot.source(n), at = s.exact ? rendered : shot.render(n)
      held = { n, source, source8: to8(source), alpha: at.alpha, behind: at.behind, known: shot.known?.(n) }
    }
    await video.write(frame8)
    const both = new Uint8Array(size * 6)
    for (let y = 0; y < height; y++) { both.set(held.source8.subarray(y * width * 3, (y + 1) * width * 3), y * width * 6); both.set(frame8.subarray(y * width * 3, (y + 1) * width * 3), y * width * 6 + width * 3) }
    await side.write(both)
    // What the layer's move does to the background, on the source frame's grid.
    const move = shot.layerMove(s.time, n), now = s.exact ? held.behind : shot.behindFromLayer(s.time, n), { marks, counts: marked } = dragMarks(held.source, held.behind, now, held.alpha, width, height)
    const counts = held.known ? leaveUnknown(marks, marked, held.known) : { ...marked, unknown: 0 }
    perOutput.push({ k, time: s.time, frame: n, exact: s.exact, move, filled: rendered.filled ?? 0, ...counts })
    const key = Math.round(s.time * 10) / 10
    if (stills.has(key)) {
      const name = `${out}/stills/${shot.name}-t${key.toFixed(1)}`, marked = new Uint8Array(size * 3), sx = Math.round(move.dx), sy = Math.round(move.dy)
      await writePreview(`${name}-render.png`, width, height, frame8)
      // The render dimmed, marks shifted with the layer (to the nearest pixel): layer green, dragged red, missed blue.
      for (let p = 0; p < size; p++) { const g = (frame8[p * 3] + frame8[p * 3 + 1] + frame8[p * 3 + 2]) / 6; marked[p * 3] = marked[p * 3 + 1] = marked[p * 3 + 2] = g }
      for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
        const m = marks[y * width + x], X = x + sx, Y = y + sy
        if (!m || X < 0 || Y < 0 || X >= width || Y >= height) continue
        const q = (Y * width + X) * 3, g = marked[q]
        if (m === Mark.layer) { marked[q + 1] = Math.min(255, g + 70) } else if (m === Mark.dragged) marked.set([40, 40, 255], q)
        else marked.set([255, 120, 40], q)
      }
      await writePreview(`${name}-marked.png`, width, height, marked)
      console.log(`still t=${key}: layer ${counts.layer}, dragged ${counts.dragged}, missed ${counts.missed}, layer moved ${move.dx.toFixed(2)}, ${move.dy.toFixed(2)} px`)
    }
    if (k % 25 === 0) console.log(`k ${k}/${count} t ${s.time.toFixed(1)} (${((performance.now() - started) / 1000).toFixed(0)} s)`)
  }
  await video.end()
  await side.end()
  const between = perOutput.filter(o => !o.exact), sum = (list: typeof perOutput, key: 'dragged' | 'missed' | 'layer' | 'filled' | 'unknown') => list.reduce((a, o) => a + o[key], 0)
  const window = (from: number, to: number) => between.filter(o => o.frame >= from && o.frame <= to)
  writeFileSync(`${out}/${shot.name}-60.json`, JSON.stringify({
    shot: shot.name, source: shot.name === 'street-busy' ? streetRun : marketRun, outputFrames: count, sourceFrames: frames, cadence: '24 to 60, source frame floor(k * 2 / 5) held, paths read with a Catmull-Rom cubic',
    marks: 'dragMarks on the source frame grid: layer pixels (alpha >= .5), dragged (the frame follows the background\'s texture there, luma correlation over 7 x 7 at least 0.6, and the background under the layer changed by over 12 codes by the instant), missed (outside the layer, the background off by over 12 codes)',
    ...(shot.name === 'market-pan' ? { dragNote: 'market-pan\'s animated layer moves with the plate, so the background under it never changes between frames and dragged is 0 whatever the masks hold. Background inside the layer shows in score-animated.ts, not here.' } : {}),
    filled: sum(perOutput, 'filled'), filledNote: 'pixels per output frame whose backdrop the atlas does not know, taken from the source frame moved with the backdrop (FILL=0 turns it off)',
    betweenInstants: between.length, dragged: sum(between, 'dragged'), layer: sum(between, 'layer'), missed: sum(between, 'missed'), unknown: sum(between, 'unknown'),
    unknownNote: 'marked pixels where the atlas does not know the backdrop, left unmarked: the fill takes the background there from the frame itself',
    draggedMeanPerBetweenInstant: sum(between, 'dragged') / Math.max(1, between.length),
    perOutput,
  }))
  console.log(`${count} frames in ${((performance.now() - started) / 1000).toFixed(0)} s; between instants ${between.length}: dragged ${sum(between, 'dragged')}, layer ${sum(between, 'layer')}, missed ${sum(between, 'missed')}; frames 12 to 96 dragged ${sum(window(12, 96), 'dragged')}`)
}
