import { BORDER_CONSTANT, CV_32FC3, CV_32FC4, CV_64FC1, CV_8UC1, DIST_L2, DIST_LABEL_PIXEL, INTER_CUBIC, Mat, WARP_INVERSE_MAP, distanceTransformWithLabels, matFromArray, warpAffine } from '@banou/opencv-wasm'
import type { HeldCel } from './pixel-cels.ts'
import { frameOffset, type CameraPath, type WorldAtlas } from './pixel-drawings.ts'
import type { PixelFrame } from './pixel-frame.ts'
import type { PixelFrameSource } from './pixel-layers.ts'
import { renderPlate, type LayerPlate } from './pixel-plate.ts'
import type { PoolTask } from './pixel-share.ts'

// One layer taken out of a shot whose masks are given (hand labels): its drawings found from the change map, the
// plate solved from every frame where it shows, and each drawing solved against the frames that hold it, all with
// the cubic warp the exports are rendered with (src/pixel-plate.ts renderPlate, and `composeDrawing` here, which
// composites a drawing exactly as tests/pixel-recompose.ts rebuilds it).

/** A rectangle of the world atlas, in atlas pixels. */
export type AtlasBox = { x: number; y: number; width: number; height: number }

/** `image` shifted by (dx, dy) with OpenCV's cubic kernel: output pixel (i, j) reads the input at (i + dx, j + dy), 0 outside. */
function shifted(image: Float32Array, width: number, height: number, channels: 3 | 4, dx: number, dy: number, outWidth: number, outHeight: number): Float32Array {
  using source = matFromArray(height, width, channels === 3 ? CV_32FC3 : CV_32FC4, image), warped = new Mat()
  using transform = matFromArray(2, 3, CV_64FC1, [1, 0, dx, 0, 1, dy])
  warpAffine(source, warped, transform, { width: outWidth, height: outHeight }, INTER_CUBIC | WARP_INVERSE_MAP, BORDER_CONSTANT, [0, 0, 0, 0])
  return warped.data32F.slice()
}

/**
 * One pair's change map made dense: `bits` packs a pair's changed points most significant bit first, row after row of
 * a `width` by `height` grid, and a point counts as changed when `minimum` or more of its 3x3 did. The one pixel lines
 * a camera's sub-pixel phase leaves along still edges are not dense; a redraw's patch is. Points outside the grid
 * count as unchanged.
 */
export function denseChanges(bits: Uint8Array, width: number, height: number, minimum = 5): Uint8Array {
  const size = width * height, plain = new Uint8Array(size), rows = new Uint8Array(size), out = new Uint8Array(size)
  for (let a = 0; a < size; a++) plain[a] = (bits[a >> 3] >> (7 - (a & 7))) & 1
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    const a = y * width + x
    rows[a] = plain[a] + (x > 0 ? plain[a - 1] : 0) + (x < width - 1 ? plain[a + 1] : 0)
  }
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    const a = y * width + x
    out[a] = Number(rows[a] + (y > 0 ? rows[a - width] : 0) + (y < height - 1 ? rows[a + width] : 0) >= minimum)
  }
  return out
}

/**
 * A frame's mask on the atlas grid: frame pixel (x, y) lands on atlas point (x + offset.x, y + offset.y), the frame's
 * whole-pixel place (`frameOffset`). Pixels landing outside the atlas are dropped.
 */
export function maskToAtlas(mask: Uint8Array, width: number, height: number, offset: { x: number; y: number }, atlas: { width: number; height: number }): Uint8Array {
  const out = new Uint8Array(atlas.width * atlas.height)
  for (let y = 0; y < height; y++) {
    const v = y + offset.y
    if (v < 0 || v >= atlas.height) continue
    for (let x = 0; x < width; x++) {
      const u = x + offset.x
      if (mask[y * width + x] && u >= 0 && u < atlas.width) out[v * atlas.width + u] = 1
    }
  }
  return out
}

/** Exact Euclidean distance from every pixel where `from` is nonzero to the nearest pixel where it is zero. */
function distanceTo(from: Uint8Array, width: number, height: number): Float32Array {
  using source = matFromArray(height, width, CV_8UC1, from), distance = new Mat(), labels = new Mat()
  distanceTransformWithLabels(source, distance, labels, DIST_L2, 3, DIST_LABEL_PIXEL)
  return distance.data32F.slice()
}

/** Distance from every pixel to the nearest pixel outside `mask` (inside it) or inside it (outside), exact Euclidean. */
export function maskDistances(mask: Uint8Array, width: number, height: number): { inside: Float32Array; outside: Float32Array } {
  return { inside: distanceTo(mask.map(m => m ? 255 : 0), width, height), outside: distanceTo(mask.map(m => m ? 0 : 255), width, height) }
}

/** `mask` grown by `radius` pixels (a disc, exact distances). */
export function dilateMask(mask: Uint8Array, width: number, height: number, radius: number): Uint8Array {
  return Uint8Array.from(distanceTo(mask.map(m => m ? 0 : 255), width, height), d => Number(d <= radius))
}

/**
 * How many of a layer's world points changed densely across one pair: `dense` is the pair's dense change map on the
 * atlas, `mask` the layer's atlas mask (both frames' labels together); the mask is first eroded by `erosion` pixels,
 * so a change where something behind its edge moved does not count, and only points `visible` marks are counted.
 */
export function changedInside(dense: Uint8Array, mask: Uint8Array, width: number, height: number, erosion: number, visible?: Uint8Array): { inside: number; changed: number } {
  const depth = distanceTo(mask.map(m => m ? 255 : 0), width, height)
  let inside = 0, changed = 0
  for (let a = 0; a < mask.length; a++) {
    if (!mask[a] || depth[a] <= erosion || (visible && !visible[a])) continue
    inside++
    changed += dense[a]
  }
  return { inside, changed }
}

/**
 * Frames `first` to `last` cut into drawings: a drawing holds while none of its pixels change, so a new one starts at
 * every frame t whose pair (t - 1, t) changed at `threshold` or more of the layer's points (`changed[t]`).
 */
export function splitDrawings(first: number, last: number, changed: ArrayLike<number>, threshold: number): { first: number; last: number }[] {
  const out: { first: number; last: number }[] = []
  let start = first
  for (let t = first + 1; t <= last; t++) if (changed[t] >= threshold) { out.push({ first: start, last: t - 1 }); start = t }
  out.push({ first: start, last })
  return out
}

/**
 * Per atlas point, its longest run of consecutive frames that show it (`usable(t)`, 1 where frame t shows the point
 * and nothing is known to cover it) with no dense change between one and the next (`changed(t)` for the pair
 * (t - 1, t)): the value it held longest, the plate's where a drawing passed over it for less time than it stood
 * uncovered. `first` is -1 where no frame shows the point; ties go to the earlier run.
 */
export function longestStretches(frames: number, size: number, usable: (t: number) => Uint8Array, changed: (t: number) => Uint8Array | undefined): { first: Int16Array; last: Int16Array } {
  const run = new Int16Array(size).fill(-1), first = new Int16Array(size).fill(-1), last = new Int16Array(size).fill(-1)
  for (let t = 0; t < frames; t++) {
    const shown = usable(t), change = t > 0 ? changed(t) : undefined
    for (let a = 0; a < size; a++) {
      if (!shown[a]) { run[a] = -1; continue }
      if (run[a] < 0 || change?.[a]) run[a] = t
      if (first[a] < 0 || t - run[a] > last[a] - first[a]) { first[a] = run[a]; last[a] = t }
    }
  }
  return { first, last }
}

/**
 * Whether frames `a` and `b` show the same drawing: at every world point more than `erosion` px inside either frame's
 * mask (`maskA`, `maskB`, frame coordinates) that both frames show, each frame's bilinear value must lie within
 * `tolerance` codes of the range the other takes within half a pixel of that point, on every channel; the camera's
 * sub-pixel phase moves a sharp line by up to that much, a redraw moves it farther. Returns how many points fail
 * with 5 or more of their 3x3 failing too. market-pan's woman: her idle cycle's repeats 0 to 90, different drawings
 * 177 and up.
 */
export function drawingDifference(a: PixelFrame, b: PixelFrame, maskA: Uint8Array, maskB: Uint8Array, camera: CameraPath, atlas: WorldAtlas, ta: number, tb: number, tolerance = 10, erosion = 2): number {
  const { width, height } = camera, place = (t: number) => ({ x: -camera.positions[t].dx - atlas.x, y: -camera.positions[t].dy - atlas.y }), pa = place(ta), pb = place(tb)
  const deepA = maskDistances(maskA, width, height).inside, deepB = maskDistances(maskB, width, height).inside
  // The world box both masks cover.
  let u0 = Infinity, v0 = Infinity, u1 = -Infinity, v1 = -Infinity
  for (const [mask, p] of [[maskA, pa], [maskB, pb]] as const) for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) if (mask[y * width + x]) {
    u0 = Math.min(u0, x + p.x); u1 = Math.max(u1, x + p.x); v0 = Math.min(v0, y + p.y); v1 = Math.max(v1, y + p.y)
  }
  if (!(u1 >= u0)) return 0
  u0 = Math.floor(u0); v0 = Math.floor(v0); u1 = Math.ceil(u1); v1 = Math.ceil(v1)
  const bw = u1 - u0 + 1, bh = v1 - v0 + 1, fail = new Uint8Array(bw * bh)
  const sample = (f: PixelFrame, p: { x: number; y: number }, u: number, v: number, c: number) => {
    const x = u - p.x, y = v - p.y, ix = Math.floor(x), iy = Math.floor(y), fx = x - ix, fy = y - iy
    if (ix < 1 || iy < 1 || ix >= width - 2 || iy >= height - 2) return NaN
    const q = (iy * width + ix) * 3 + c, d = f.data
    return (1 - fx) * (1 - fy) * d[q] + fx * (1 - fy) * d[q + 3] + (1 - fx) * fy * d[q + width * 3] + fx * fy * d[q + width * 3 + 3]
  }
  const deep = (depth: Float32Array, p: { x: number; y: number }, u: number, v: number) => { const x = Math.round(u - p.x), y = Math.round(v - p.y); return x >= 0 && y >= 0 && x < width && y < height && depth[y * width + x] > erosion }
  const offsets = [[0, 0], [-.5, -.5], [.5, -.5], [-.5, .5], [.5, .5], [-.5, 0], [.5, 0], [0, -.5], [0, .5]]
  for (let j = 0; j < bh; j++) for (let i = 0; i < bw; i++) {
    const u = u0 + i, v = v0 + j
    if (!deep(deepA, pa, u, v) && !deep(deepB, pb, u, v)) continue
    let failed = false, shown = true
    for (let c = 0; c < 3 && !failed && shown; c++) for (const [f, p, g, q] of [[a, pa, b, pb], [b, pb, a, pa]] as const) {
      const value = sample(f, p, u, v, c)
      let lo = Infinity, hi = -Infinity
      for (const [du, dv] of offsets) { const s = sample(g, q, u + du, v + dv, c); lo = Math.min(lo, s); hi = Math.max(hi, s) }
      if (!(value >= 0) || !(lo >= 0)) { shown = false; break }
      if (value < lo - tolerance || value > hi + tolerance) { failed = true; break }
    }
    if (failed && shown) fail[j * bw + i] = 1
  }
  let count = 0
  for (let j = 1; j < bh - 1; j++) for (let i = 1; i < bw - 1; i++) {
    if (!fail[j * bw + i]) continue
    let n = 0
    for (let dj = -1; dj <= 1; dj++) for (let di = -1; di <= 1; di++) n += fail[(j + dj) * bw + i + di]
    count += Number(n >= 5)
  }
  return count
}

/**
 * Drawings that show the same cel, grouped: each joins the first group every member of which it matches
 * (`same(i, j)`), else starts its own. An animator's cycle reuses its cels, and solving a reused cel over every
 * frame that holds it sees more sub-pixel phases. Returns, per drawing, its group's index.
 */
export function groupRepeats(count: number, same: (i: number, j: number) => boolean): number[] {
  const groups: number[][] = [], out: number[] = []
  for (let i = 0; i < count; i++) {
    let group = groups.findIndex(members => members.every(j => same(i, j)))
    if (group < 0) { group = groups.length; groups.push([]) }
    groups[group].push(i)
    out.push(group)
  }
  return out
}

/** Where frame t reads the atlas: the crop its cubic taps reach (as src/pixel-plate.ts renders) and the frame's place in it. */
function plateWindow(camera: CameraPath, atlas: WorldAtlas, t: number) {
  const p = camera.positions[t], ox = -(p.dx + atlas.x), oy = -(p.dy + atlas.y)
  const x0 = Math.max(0, Math.floor(ox) - 4), y0 = Math.max(0, Math.floor(oy) - 4)
  const x1 = Math.min(atlas.width, Math.ceil(ox + camera.width) + 4), y1 = Math.min(atlas.height, Math.ceil(oy + camera.height) + 4)
  return { dx: ox - x0, dy: oy - y0, x0, y0, w: x1 - x0, h: y1 - y0 }
}

/** The pixels of frame t the plate is solved from: those whose world point is in its longest stretch at t, 3 px clear of the frame's border. */
export function plateObserved(stretch: { first: Int16Array; last: Int16Array }, camera: CameraPath, atlas: WorldAtlas, t: number): Uint8Array {
  const { width, height } = camera, out = new Uint8Array(width * height), o = frameOffset(camera, atlas, t)
  for (let y = 3; y < height - 3; y++) {
    const row = (y + o.y) * atlas.width + o.x
    for (let x = 3; x < width - 3; x++) { const a = row + x; out[y * width + x] = Number(stretch.first[a] >= 0 && stretch.first[a] <= t && t <= stretch.last[a]) }
  }
  return out
}

/** A crop of the atlas an accumulation touched: `data` holds `channels` values per pixel of the `w` by `h` box at (x0, y0). */
export type AtlasPatch = { x0: number; y0: number; w: number; h: number; channels: number; data: Float32Array }

/** Adds a patch into an atlas-wide accumulation of the same channel count. */
export function addPatch(into: Float32Array, atlasWidth: number, patch: AtlasPatch): void {
  const { x0, y0, w, h, channels, data } = patch
  for (let j = 0; j < h; j++) {
    const row = ((y0 + j) * atlasWidth + x0) * channels, source = j * w * channels
    for (let i = 0; i < w * channels; i++) into[row + i] += data[source + i]
  }
}

/** The patch covering every frame window of frames `range[0]` up to `range[1]`, zeroed. */
function rangePatch(camera: CameraPath, atlas: WorldAtlas, range: [number, number], channels: number): AtlasPatch {
  let x0 = atlas.width, y0 = atlas.height, x1 = 0, y1 = 0
  for (let t = range[0]; t < range[1]; t++) {
    const w = plateWindow(camera, atlas, t)
    x0 = Math.min(x0, w.x0); y0 = Math.min(y0, w.y0); x1 = Math.max(x1, w.x0 + w.w); y1 = Math.max(y1, w.y0 + w.h)
  }
  const w = Math.max(0, x1 - x0), h = Math.max(0, y1 - y0)
  return { x0, y0, w, h, channels, data: new Float32Array(w * h * channels) }
}

/** Adds a window-sized image into a range patch. */
function addWindow(patch: AtlasPatch, window: { x0: number; y0: number; w: number; h: number }, data: Float32Array) {
  const c = patch.channels
  for (let j = 0; j < window.h; j++) {
    const row = ((window.y0 - patch.y0 + j) * patch.w + window.x0 - patch.x0) * c, source = j * window.w * c
    for (let i = 0; i < window.w * c; i++) patch.data[row + i] += data[source + i]
  }
}

/**
 * The plate's right-hand side over frames `range`: per atlas point the adjoint of the cubic render applied to each
 * frame's observed pixels (`plateObserved`), channels 0 to 2, and to the observed mask itself, channel 3 (how much
 * of a frame's view lands there). Channel 3 divides the first three into the start the solve refines.
 */
export async function observePlate(source: PixelFrameSource, camera: CameraPath, atlas: WorldAtlas, stretch: { first: Int16Array; last: Int16Array }, range: [number, number]): Promise<AtlasPatch> {
  const patch = rangePatch(camera, atlas, range, 4), { width, height } = camera
  for (let t = range[0]; t < range[1]; t++) {
    const valid = plateObserved(stretch, camera, atlas, t), pixels = (await source.frame(t)).data, image = new Float32Array(width * height * 4)
    for (let p = 0; p < width * height; p++) if (valid[p]) { image[p * 4] = pixels[p * 3]; image[p * 4 + 1] = pixels[p * 3 + 1]; image[p * 4 + 2] = pixels[p * 3 + 2]; image[p * 4 + 3] = 1 }
    const window = plateWindow(camera, atlas, t)
    addWindow(patch, window, shifted(image, width, height, 4, -window.dx, -window.dy, window.w, window.h))
  }
  return patch
}

/** The plate's normal operator over frames `range` applied to `plate` (atlas BGR): the adjoint of the render of each frame's observed pixels. */
export function plateNormal(plate: Float32Array, camera: CameraPath, atlas: WorldAtlas, stretch: { first: Int16Array; last: Int16Array }, range: [number, number]): AtlasPatch {
  const patch = rangePatch(camera, atlas, range, 3), { width, height } = camera
  for (let t = range[0]; t < range[1]; t++) {
    const valid = plateObserved(stretch, camera, atlas, t), window = plateWindow(camera, atlas, t), crop = new Float32Array(window.w * window.h * 3)
    for (let j = 0; j < window.h; j++) crop.set(plate.subarray(((window.y0 + j) * atlas.width + window.x0) * 3, ((window.y0 + j) * atlas.width + window.x0 + window.w) * 3), j * window.w * 3)
    const rendered = shifted(crop, window.w, window.h, 3, window.dx, window.dy, width, height)
    for (let p = 0; p < width * height; p++) if (!valid[p]) { rendered[p * 3] = 0; rendered[p * 3 + 1] = 0; rendered[p * 3 + 2] = 0 }
    addWindow(patch, window, shifted(rendered, width, height, 3, -window.dx, -window.dy, window.w, window.h))
  }
  return patch
}

/**
 * Unknown values filled from the nearest known pixel (exact Euclidean distance, the labels of OpenCV's distance
 * transform), then, with `relax`, that many Jacobi steps of the 4-neighbour mean over the filled pixels with the
 * known ones held: near the known edge the fill follows a gradient instead of repeating the last value. Returns how
 * many were filled; `values` holds `channels` per pixel and is changed in place.
 */
export function fillUnknown(values: Float32Array, known: Uint8Array, width: number, height: number, channels: number, relax = 0): number {
  using unknown = matFromArray(height, width, CV_8UC1, known.map(k => k ? 0 : 255)), distance = new Mat(), labels = new Mat()
  distanceTransformWithLabels(unknown, distance, labels, DIST_L2, 3, DIST_LABEL_PIXEL)
  const label = labels.data32S.slice(), size = width * height
  let count = 0
  for (let p = 0; p < size; p++) if (label[p] > count) count = label[p]
  const at = new Int32Array(count + 1).fill(-1)
  for (let p = 0; p < size; p++) if (known[p]) at[label[p]] = p
  const filled: number[] = []
  for (let p = 0; p < size; p++) {
    if (known[p]) continue
    const q = at[label[p]]
    if (q < 0) continue
    filled.push(p)
    for (let c = 0; c < channels; c++) values[p * channels + c] = values[q * channels + c]
  }
  const next = new Float32Array(filled.length * channels)
  for (let step = 0; step < relax; step++) {
    for (const [k, p] of filled.entries()) {
      const x = p % width, y = (p - x) / width, around = [x > 0 ? p - 1 : p, x < width - 1 ? p + 1 : p, y > 0 ? p - width : p, y < height - 1 ? p + width : p]
      for (let c = 0; c < channels; c++) next[k * channels + c] = (values[around[0] * channels + c] + values[around[1] * channels + c] + values[around[2] * channels + c] + values[around[3] * channels + c]) / 4
    }
    for (const [k, p] of filled.entries()) for (let c = 0; c < channels; c++) values[p * channels + c] = next[k * channels + c]
  }
  return filled.length
}

export type PlateSolveOptions = {
  /** Conjugate gradient steps. */
  iterations?: number
  /** Pull toward the start per point, against a well seen point's weight of about one per frame. */
  ridge?: number
  /** A point counts as seen when this much of the frames' view lands on it (channel 3 of the observations). */
  seen?: number
  /** Relaxation steps of the fill of what no frame saw (`fillUnknown`). */
  relax?: number
  progress?: (iteration: number, residual: number) => void
}

/**
 * The plate as the least squares solution of `frame = render(plate)` over every frame's observed pixels, with the
 * render's own cubic warp, so that rendering it back is sharp at every sub-pixel phase the camera took. Starts from
 * the adjoint average (the observations' channels 0 to 2 over channel 3), with what no frame saw filled from the
 * nearest seen point (`fillUnknown`), and pulls every point toward that start by `ridge`: a point no frame shows
 * keeps its fill. `normal` applies the operator (`plateNormal` summed over every frame, here or on a pool). Returns
 * the plate with every point marked known, and which points were seen.
 */
export async function solvePlate(atlas: WorldAtlas, observed: Float32Array, normal: (plate: Float32Array) => Promise<Float32Array>, options: PlateSolveOptions = {}): Promise<{ plate: LayerPlate; seen: Uint8Array; filled: number; residuals: number[] }> {
  const n = atlas.width * atlas.height, iterations = options.iterations ?? 12, ridge = options.ridge ?? .02, seenAt = options.seen ?? .5
  const start = new Float32Array(n * 3), seen = new Uint8Array(n)
  for (let a = 0; a < n; a++) {
    const w = observed[a * 4 + 3]
    if (w < seenAt) continue
    seen[a] = 1
    for (let c = 0; c < 3; c++) start[a * 3 + c] = observed[a * 4 + c] / w
  }
  const filled = fillUnknown(start, seen, atlas.width, atlas.height, 3, options.relax ?? 0)
  // Jacobi preconditioned: a point's curvature is about three quarters of its view weight (the squared cubic taps).
  const diagonal = new Float32Array(n * 3), b = new Float32Array(n * 3)
  for (let a = 0; a < n; a++) for (let c = 0; c < 3; c++) { diagonal[a * 3 + c] = .75 * Math.max(0, observed[a * 4 + 3]) + ridge; b[a * 3 + c] = observed[a * 4 + c] + ridge * start[a * 3 + c] }
  const apply = async (x: Float32Array) => { const out = await normal(x); for (let k = 0; k < out.length; k++) out[k] += ridge * x[k]; return out }
  const x = start.slice(), ax = await apply(x), r = new Float32Array(n * 3), z = new Float32Array(n * 3)
  for (let k = 0; k < r.length; k++) { r[k] = b[k] - ax[k]; z[k] = r[k] / diagonal[k] }
  const d = z.slice(), residuals: number[] = []
  let rz = 0
  for (let k = 0; k < r.length; k++) rz += r[k] * z[k]
  for (let i = 0; i < iterations; i++) {
    const q = await apply(d)
    let dq = 0
    for (let k = 0; k < d.length; k++) dq += d[k] * q[k]
    if (!(dq > 0)) break
    const step = rz / dq
    let next = 0, norm = 0
    for (let k = 0; k < d.length; k++) { x[k] += step * d[k]; r[k] -= step * q[k]; z[k] = r[k] / diagonal[k]; next += r[k] * z[k]; norm += r[k] * r[k] }
    residuals.push(Math.sqrt(norm / n))
    options.progress?.(i, residuals[i])
    const beta = next / rz
    rz = next
    for (let k = 0; k < d.length; k++) d[k] = z[k] + beta * d[k]
  }
  for (let k = 0; k < x.length; k++) x[k] = Math.min(255, Math.max(0, x[k]))
  return { plate: { atlas, data: x, count: new Uint16Array(n).fill(1) }, seen, filled, residuals }
}

/**
 * One frame's camera position refined against a solved plate: the sub-pixel shift, within `reach` px, at which the
 * plate rendered with the same cubic warp best matches the frame (least squares, pattern search down to 0.01 px) on
 * textured pixels (a luma step of `texture` codes or more to a neighbour) that `avoid` leaves (atlas points, the
 * layer's own reach) and that are within `limit` codes at the given position, so a character moving over the plate
 * does not pull it. Returns the refined position and the rms residual before and after, in codes.
 */
export function registerFrame(pixels: PixelFrame, plate: LayerPlate, camera: CameraPath, frame: number, avoid?: Uint8Array, options: { reach?: number; texture?: number; limit?: number } = {}) {
  const reach = options.reach ?? .3, texture = options.texture ?? 20, limit = options.limit ?? 20, { width, height } = camera, v = pixels.data, position = camera.positions[frame]
  const render = (dx: number, dy: number) => renderPlate(plate, { ...camera, positions: camera.positions.map((p, i) => i === frame ? { dx: position.dx + dx, dy: position.dy + dy } : p) }, frame).data
  const base = render(0, 0), used = new Uint8Array(width * height), o = frameOffset(camera, plate.atlas, frame)
  const luma = (q: number) => .0722 * v[q] + .7152 * v[q + 1] + .2126 * v[q + 2]
  for (let y = 8; y < height - 8; y++) for (let x = 8; x < width - 8; x++) {
    const p = y * width + x, q = p * 3
    if (avoid?.[(y + o.y) * plate.atlas.width + x + o.x]) continue
    const step = Math.max(Math.abs(luma(q + 3) - luma(q - 3)), Math.abs(luma(q + width * 3) - luma(q - width * 3)))
    if (step < texture) continue
    let e = 0
    for (let c = 0; c < 3; c++) e = Math.max(e, Math.abs(v[q + c] - base[q + c]))
    if (e < limit) used[p] = 1
  }
  const rms = (data: Float32Array) => {
    let sum = 0, n = 0
    for (let p = 0; p < width * height; p++) if (used[p]) { for (let c = 0; c < 3; c++) sum += (v[p * 3 + c] - data[p * 3 + c]) ** 2; n++ }
    return n ? Math.sqrt(sum / (3 * n)) : 0
  }
  const before = rms(base)
  let best = { dx: 0, dy: 0, error: before }
  for (const step of [.1, .05, .02, .01]) for (let moved = true; moved;) {
    moved = false
    for (const [ix, iy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
      const dx = best.dx + ix * step, dy = best.dy + iy * step
      if (Math.abs(dx) > reach + 1e-9 || Math.abs(dy) > reach + 1e-9) continue
      const error = rms(render(dx, dy))
      if (error < best.error - 1e-4) { best = { dx, dy, error }; moved = true }
    }
  }
  return { dx: position.dx + best.dx, dy: position.dy + best.dy, before, after: best.error, pixels: used.reduce((s, u) => s + u, 0) }
}

/** One frame of a drawing's hold as the solve sees it: the frame's window over the drawing's box, what is behind it there, and which pixels count. */
export type DrawingView = { frame: number; ox: number; oy: number; ww: number; wh: number; x0: number; y0: number; back: Float32Array; target: Float32Array; valid: Uint8Array }

/**
 * A frame's view of a drawing's box: the window of frame pixels the box's cubic taps reach (as composeCels places
 * it), the frame minus what is behind it there (`target`), and the pixels that count: known behind, 3 px clear of the
 * frame's border, not in `exclude` (frame coordinates, 1 where something else covers the frame).
 */
export function drawingView(pixels: Float32Array, behind: { data: Float32Array; known: Uint8Array }, camera: CameraPath, atlas: WorldAtlas, box: AtlasBox, frame: number, exclude?: Uint8Array): DrawingView {
  const { width, height } = camera, sx = camera.positions[frame].dx + atlas.x, sy = camera.positions[frame].dy + atlas.y
  const x0 = Math.max(0, Math.floor(box.x + sx) - 2), x1 = Math.min(width, Math.ceil(box.x + box.width + sx) + 2)
  const y0 = Math.max(0, Math.floor(box.y + sy) - 2), y1 = Math.min(height, Math.ceil(box.y + box.height + sy) + 2)
  const ww = Math.max(0, x1 - x0), wh = Math.max(0, y1 - y0), back = new Float32Array(ww * wh * 3), target = new Float32Array(ww * wh * 3), valid = new Uint8Array(ww * wh)
  for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) {
    const p = y * width + x, k = (y - y0) * ww + x - x0
    if (!behind.known[p] || exclude?.[p] || x < 3 || y < 3 || x >= width - 3 || y >= height - 3) continue
    valid[k] = 1
    for (let c = 0; c < 3; c++) { back[k * 3 + c] = behind.data[p * 3 + c]; target[k * 3 + c] = pixels[p * 3 + c] - behind.data[p * 3 + c] }
  }
  return { frame, ox: x0 - sx - box.x, oy: y0 - sy - box.y, ww, wh, x0, y0, back, target, valid }
}

/** Premultiplied color and alpha on the box through a view: `warp(C) - warp(A) * behind` on its valid pixels. */
function viewForward(image: Float32Array, box: AtlasBox, v: DrawingView): Float32Array {
  const w = shifted(image, box.width, box.height, 4, v.ox, v.oy, v.ww, v.wh), out = new Float32Array(v.ww * v.wh * 3)
  for (let k = 0; k < v.ww * v.wh; k++) if (v.valid[k]) for (let c = 0; c < 3; c++) out[k * 3 + c] = w[k * 4 + c] - w[k * 4 + 3] * v.back[k * 3 + c]
  return out
}

/** The adjoint of `viewForward`: a translation's symmetric kernel, warped back by the opposite shift. */
function viewAdjoint(residual: Float32Array, box: AtlasBox, v: DrawingView): Float32Array {
  const image = new Float32Array(v.ww * v.wh * 4)
  for (let k = 0; k < v.ww * v.wh; k++) {
    if (!v.valid[k]) continue
    let a = 0
    for (let c = 0; c < 3; c++) { image[k * 4 + c] = residual[k * 3 + c]; a -= residual[k * 3 + c] * v.back[k * 3 + c] }
    image[k * 4 + 3] = a
  }
  return shifted(image, v.ww, v.wh, 4, -v.ox, -v.oy, box.width, box.height)
}

/**
 * A linear least squares problem over a drawing's box: the unknowns `u` become premultiplied color and alpha
 * through `expand` (linear) plus `constant`, `reduce` is the transpose of `expand`, and every unknown is pulled toward
 * `start` with its `weight`. `diagonal` estimates the curvature of each unknown for the preconditioner.
 */
type Stage = { expand: (u: Float32Array) => Float32Array; reduce: (g: Float32Array) => Float32Array; constant: Float32Array; start: Float32Array; weight: Float32Array; diagonal: Float32Array }

function solveStage(stage: Stage, views: DrawingView[], box: AtlasBox, iterations: number): Float32Array {
  const size = stage.start.length, targets = views.map(v => {
    const offset = viewForward(stage.constant, box, v), out = v.target.slice()
    for (let k = 0; k < out.length; k++) out[k] -= offset[k]
    return out
  })
  const gather = (residuals: Float32Array[]) => {
    const g = new Float32Array(box.width * box.height * 4)
    for (const [i, v] of views.entries()) { const back = viewAdjoint(residuals[i], box, v); for (let k = 0; k < g.length; k++) g[k] += back[k] }
    return stage.reduce(g)
  }
  const apply = (u: Float32Array) => {
    const image = stage.expand(u), out = gather(views.map(v => viewForward(image, box, v)))
    for (let k = 0; k < size; k++) out[k] += stage.weight[k] * u[k]
    return out
  }
  const b = gather(targets)
  for (let k = 0; k < size; k++) b[k] += stage.weight[k] * stage.start[k]
  const x = stage.start.slice(), ax = apply(x), r = new Float32Array(size), z = new Float32Array(size)
  for (let k = 0; k < size; k++) { r[k] = b[k] - ax[k]; z[k] = r[k] / stage.diagonal[k] }
  const d = z.slice()
  let rz = 0
  for (let k = 0; k < size; k++) rz += r[k] * z[k]
  for (let i = 0; i < iterations && rz > 1e-12; i++) {
    const q = apply(d)
    let dq = 0
    for (let k = 0; k < size; k++) dq += d[k] * q[k]
    if (!(dq > 0)) break
    const step = rz / dq
    let next = 0
    for (let k = 0; k < size; k++) { x[k] += step * d[k]; r[k] -= step * q[k]; z[k] = r[k] / stage.diagonal[k]; next += r[k] * z[k] }
    const beta = next / rz
    rz = next
    for (let k = 0; k < size; k++) d[k] = z[k] + beta * d[k]
  }
  return x
}

export type DrawingSolveOptions = {
  /** Mask pixels this close to its edge have their alpha solved; deeper ones hold alpha 1. */
  inner?: number
  /** Pixels this far outside the mask may carry the drawing's antialiased edge; farther ones are empty. */
  outer?: number
  /** An edge pixel's foreground is the pixel at least `depth` inside the mask, within `reach`, whose color line through the plate passes closest to it. */
  depth?: number
  reach?: number
  /** Below this distance between foreground and plate (codes) an edge pixel's alpha stays the mask's. */
  minimumContrast?: number
  /** Pull of alpha toward the foreground's projection, in squared codes per frame: 100 weighs a 0.1 alpha change like a 1 code residual. */
  alphaPrior?: number
  /** Pull of the final color toward alpha times the foreground, per frame, against about 0.75 for each frame's own residual. */
  colorPrior?: number
  iterations?: number
}

/**
 * One drawing solved against the frames that hold it, `frame = warp(C) + (1 - warp(A)) * behind` with the cubic warp
 * `composeDrawing` renders with, in three linear steps on the box:
 * 1. the frames' opaque world image on the box (alpha 1 everywhere): the drawing composited over the plate, sharp.
 * 2. alpha on the mask's edge band (`inner` inside, `outer` outside) with each edge pixel's straight color held to its
 *    foreground (the deep pixel nearby that explains it best in that image, against the plate `plate` on the box),
 *    together with the interior's color at alpha 1: over a behind that never changes the frames only show
 *    `C - A * behind`, and holding the color to a foreground is what makes alpha identifiable there.
 * 3. the color everywhere on the drawing with that alpha held, pulled toward alpha times the foreground by `colorPrior`.
 * `mask` is the drawing's pixels on the box (its frames' labels on the atlas, together). Nothing outside the band
 * carries the drawing. Color is kept within [0, 255 * alpha], alpha within [0, 1].
 */
export function solveDrawing(views: DrawingView[], box: AtlasBox, mask: Uint8Array, plate: Float32Array, options: DrawingSolveOptions = {}): { alpha: Float32Array; color: Float32Array; foreground: Float32Array; start: Float32Array } {
  const inner = options.inner ?? 2, outer = options.outer ?? 2, depth = options.depth ?? 2, reach = options.reach ?? 3.5, contrast = options.minimumContrast ?? 12
  const alphaPrior = options.alphaPrior ?? 100, colorPrior = options.colorPrior ?? .05, iterations = options.iterations ?? 40
  const n = box.width * box.height, count = Math.max(1, views.length), { inside, outside } = maskDistances(mask, box.width, box.height)
  // 1. The world image: color free everywhere, alpha 1.
  const opaque = new Float32Array(n * 4)
  for (let k = 0; k < n; k++) opaque[k * 4 + 3] = 1
  const first = new Float32Array(n * 3)
  for (let k = 0; k < n; k++) for (let c = 0; c < 3; c++) first[k * 3 + c] = plate[k * 3 + c]
  const image = solveStage({
    expand: u => { const out = new Float32Array(n * 4); for (let k = 0; k < n; k++) for (let c = 0; c < 3; c++) out[k * 4 + c] = u[k * 3 + c]; return out },
    reduce: g => { const out = new Float32Array(n * 3); for (let k = 0; k < n; k++) for (let c = 0; c < 3; c++) out[k * 3 + c] = g[k * 4 + c]; return out },
    constant: opaque, start: first, weight: new Float32Array(n * 3).fill(1e-3 * count), diagonal: new Float32Array(n * 3).fill(.75 * count + 1e-3 * count),
  }, views, box, iterations)
  // Each edge pixel's foreground and the alpha that projects it onto the line from the plate to that foreground.
  const role = new Uint8Array(n), foreground = new Float32Array(n * 3), start = new Float32Array(n), span = Math.ceil(reach)
  for (let k = 0; k < n; k++) {
    const band = mask[k] ? inside[k] <= inner : outside[k] <= outer
    role[k] = mask[k] && !band ? 1 : band ? 2 : 0
    if (role[k] === 1) { start[k] = 1; for (let c = 0; c < 3; c++) foreground[k * 3 + c] = image[k * 3 + c] }
    if (role[k] !== 2) continue
    const x = k % box.width, y = (k - x) / box.width
    let best = -1, score = Infinity, alpha = mask[k] ? 1 : 0
    for (let dy = -span; dy <= span; dy++) for (let dx = -span; dx <= span; dx++) {
      const cx = x + dx, cy = y + dy, distance = Math.hypot(dx, dy)
      if (distance > reach || cx < 0 || cy < 0 || cx >= box.width || cy >= box.height) continue
      const f = cy * box.width + cx
      if (!mask[f] || inside[f] < depth) continue
      let dot = 0, norm = 0
      for (let c = 0; c < 3; c++) { const d = image[f * 3 + c] - plate[k * 3 + c]; dot += (image[k * 3 + c] - plate[k * 3 + c]) * d; norm += d * d }
      if (norm < contrast ** 2) continue
      const a = Math.min(1, Math.max(0, dot / norm))
      let miss = 0
      for (let c = 0; c < 3; c++) miss += (image[k * 3 + c] - plate[k * 3 + c] - a * (image[f * 3 + c] - plate[k * 3 + c])) ** 2
      if (miss + distance < score) { score = miss + distance; best = f; alpha = a }
    }
    // No foreground stands out from the plate: alpha is not identifiable, so the pixel keeps the mask's.
    if (best < 0) { role[k] = mask[k] ? 1 : 0; start[k] = mask[k]; if (mask[k]) for (let c = 0; c < 3; c++) foreground[k * 3 + c] = image[k * 3 + c]; continue }
    start[k] = alpha
    for (let c = 0; c < 3; c++) foreground[k * 3 + c] = image[best * 3 + c]
  }
  // 2. Interior color and edge alpha, the edge's color held to alpha times its foreground.
  const interior = new Float32Array(n * 4)
  for (let k = 0; k < n; k++) if (role[k] === 1) interior[k * 4 + 3] = 1
  const unknowns = new Float32Array(n * 4), weight = new Float32Array(n * 4), diagonal = new Float32Array(n * 4).fill(1)
  for (let k = 0; k < n; k++) {
    if (role[k] === 1) for (let c = 0; c < 3; c++) { unknowns[k * 4 + c] = image[k * 3 + c]; weight[k * 4 + c] = 1e-3 * count; diagonal[k * 4 + c] = .75 * count + weight[k * 4 + c] }
    if (role[k] !== 2) continue
    let norm = 0
    for (let c = 0; c < 3; c++) norm += (foreground[k * 3 + c] - plate[k * 3 + c]) ** 2
    unknowns[k * 4 + 3] = start[k]; weight[k * 4 + 3] = alphaPrior * count; diagonal[k * 4 + 3] = .75 * count * norm + weight[k * 4 + 3]
  }
  const solved = solveStage({
    expand: u => {
      const out = new Float32Array(n * 4)
      for (let k = 0; k < n; k++) {
        if (role[k] === 1) for (let c = 0; c < 3; c++) out[k * 4 + c] = u[k * 4 + c]
        else if (role[k] === 2) { const a = u[k * 4 + 3]; for (let c = 0; c < 3; c++) out[k * 4 + c] = a * foreground[k * 3 + c]; out[k * 4 + 3] = a }
      }
      return out
    },
    reduce: g => {
      const out = new Float32Array(n * 4)
      for (let k = 0; k < n; k++) {
        if (role[k] === 1) for (let c = 0; c < 3; c++) out[k * 4 + c] = g[k * 4 + c]
        else if (role[k] === 2) out[k * 4 + 3] = g[k * 4] * foreground[k * 3] + g[k * 4 + 1] * foreground[k * 3 + 1] + g[k * 4 + 2] * foreground[k * 3 + 2] + g[k * 4 + 3]
      }
      return out
    },
    constant: interior, start: unknowns, weight, diagonal,
  }, views, box, iterations)
  // Below the export's floor (tests/pixel-layers-scene.ts writes nothing under 0.004) a pixel carries nothing.
  const alpha = new Float32Array(n)
  for (let k = 0; k < n; k++) { const a = role[k] === 1 ? 1 : role[k] === 2 ? Math.min(1, Math.max(0, solved[k * 4 + 3])) : 0; alpha[k] = a < .004 ? 0 : a }
  // 3. Color on the drawing with alpha held, through the render exactly as tests/pixel-recompose.ts composites: the
  // warped alpha clamped to [0, 1] (the cubic kernel overshoots beside a steep edge) and nothing drawn below 0.001.
  const alphaImage = new Float32Array(n * 4)
  for (let k = 0; k < n; k++) alphaImage[k * 4 + 3] = alpha[k]
  const clamped = views.map(v => {
    const w = shifted(alphaImage, box.width, box.height, 4, v.ox, v.oy, v.ww, v.wh), valid = v.valid.slice(), target = v.target.slice()
    for (let k = 0; k < v.ww * v.wh; k++) {
      const a = Math.min(1, Math.max(0, w[k * 4 + 3]))
      if (a < 1e-3) { valid[k] = 0; continue }
      for (let c = 0; c < 3; c++) target[k * 3 + c] += a * v.back[k * 3 + c]
    }
    return { ...v, back: new Float32Array(v.ww * v.wh * 3), target, valid }
  })
  const guess = new Float32Array(n * 3), colorWeight = new Float32Array(n * 3), colorDiagonal = new Float32Array(n * 3).fill(1)
  for (let k = 0; k < n; k++) {
    if (!(alpha[k] > 0)) continue
    for (let c = 0; c < 3; c++) {
      guess[k * 3 + c] = role[k] === 1 ? solved[k * 4 + c] : alpha[k] * foreground[k * 3 + c]
      colorWeight[k * 3 + c] = colorPrior * count; colorDiagonal[k * 3 + c] = .75 * count + colorWeight[k * 3 + c]
    }
  }
  const final = solveStage({
    expand: u => { const out = new Float32Array(n * 4); for (let k = 0; k < n; k++) if (alpha[k] > 0) for (let c = 0; c < 3; c++) out[k * 4 + c] = u[k * 3 + c]; return out },
    reduce: g => { const out = new Float32Array(n * 3); for (let k = 0; k < n; k++) if (alpha[k] > 0) for (let c = 0; c < 3; c++) out[k * 3 + c] = g[k * 4 + c]; return out },
    constant: new Float32Array(n * 4), start: guess, weight: colorWeight, diagonal: colorDiagonal,
  }, clamped, box, iterations)
  const color = new Float32Array(n * 3)
  for (let k = 0; k < n; k++) if (alpha[k] > 0) for (let c = 0; c < 3; c++) color[k * 3 + c] = Math.min(255 * alpha[k], Math.max(0, final[k * 3 + c]))
  return { alpha, color, foreground, start }
}

/**
 * A drawing composited over what is behind a frame exactly as tests/pixel-recompose.ts rebuilds it from the exports:
 * premultiplied color and alpha resampled with the cubic kernel, alpha clamped to [0, 1], nothing drawn below 0.001.
 * `coverage` is that clamped alpha on the frame grid (0 where nothing was drawn).
 */
export function composeDrawing(behind: { data: Float32Array; known: Uint8Array }, camera: CameraPath, atlas: WorldAtlas, cel: Pick<HeldCel, 'x' | 'y' | 'width' | 'height' | 'alpha' | 'color'>, frame: number): { data: Float32Array; known: Uint8Array; coverage: Float32Array } {
  const { width, height } = camera, sx = camera.positions[frame].dx + atlas.x, sy = camera.positions[frame].dy + atlas.y
  const image = new Float32Array(cel.width * cel.height * 4)
  for (let k = 0; k < cel.width * cel.height; k++) { image[k * 4 + 3] = cel.alpha[k]; for (let c = 0; c < 3; c++) image[k * 4 + c] = cel.color[k * 3 + c] }
  const warped = shifted(image, cel.width, cel.height, 4, -sx - cel.x, -sy - cel.y, width, height)
  const data = behind.data.slice(), known = behind.known.slice(), coverage = new Float32Array(width * height)
  for (let p = 0; p < width * height; p++) {
    const a = Math.min(1, Math.max(0, warped[p * 4 + 3]))
    if (a < 1e-3) continue
    for (let c = 0; c < 3; c++) data[p * 3 + c] = warped[p * 4 + c] + (1 - a) * data[p * 3 + c]
    if (a > .999) known[p] = 1
    coverage[p] = a
  }
  return { data, known, coverage }
}

/** Pixel counts of one class of a rebuild: how many, and how many within 3, 6 and 12 codes on every channel. */
export type RebuildTally = { pixels: number; within3: number; within6: number; within12: number; error: number }

/**
 * A rebuilt frame against the source, per class of pixel as tests/pixel-recompose.ts counts them: inside a drawing
 * (coverage 0.99 or more), on its edge (over 0.01), the rest; 8 px of border and unknown pixels left out. The error
 * is the largest channel difference.
 */
export function scoreRebuild(pixels: Float32Array, rebuilt: { data: Float32Array; known: Uint8Array; coverage: Float32Array }, width: number, height: number): Record<'interior' | 'edge' | 'rest', RebuildTally> {
  const out = { interior: blank(), edge: blank(), rest: blank() }
  for (let y = 8; y < height - 8; y++) for (let x = 8; x < width - 8; x++) {
    const p = y * width + x, q = p * 3
    if (!rebuilt.known[p]) continue
    const t = rebuilt.coverage[p] >= .99 ? out.interior : rebuilt.coverage[p] > .01 ? out.edge : out.rest
    const e = Math.max(Math.abs(pixels[q] - rebuilt.data[q]), Math.abs(pixels[q + 1] - rebuilt.data[q + 1]), Math.abs(pixels[q + 2] - rebuilt.data[q + 2]))
    t.pixels++; t.within3 += Number(e <= 3); t.within6 += Number(e <= 6); t.within12 += Number(e <= 12); t.error += e
  }
  return out
}

const blank = (): RebuildTally => ({ pixels: 0, within3: 0, within6: 0, within12: 0, error: 0 })

/** Adds one tally into another. */
export function addTally(into: RebuildTally, from: RebuildTally): void {
  into.pixels += from.pixels; into.within3 += from.within3; into.within6 += from.within6; into.within12 += from.within12; into.error += from.error
}

/**
 * Pool tasks (src/pixel-pool.ts loads them): the plate's observations and normal operator, and each frame's camera
 * registered against the plate (`registerFrame`, the frames decoded from `paths`), over a range of frames.
 * Given `paths`, `observePlate` decodes each frame of its range itself, one at a time, instead of reading frames the
 * pool shares: a shot's frames as floats are 25 MB each.
 */
export const tasks: Record<string, PoolTask> = {
  observePlate: async ({ camera, atlas, stretch, paths }, range, source) => {
    if (!paths) return observePlate(source, camera, atlas, stretch, range)
    const [{ readFrame }, { pixelFrame }] = await Promise.all([import('./io.ts'), import('./pixel-frame.ts')])
    const files: string[] = paths
    return observePlate({ count: files.length, width: camera.width, height: camera.height, frame: async t => pixelFrame(await readFrame(files[t])) }, camera, atlas, stretch, range)
  },
  plateNormal: async ({ plate, camera, atlas, stretch }, range) => plateNormal(plate, camera, atlas, stretch, range),
  registerFrames: async ({ plate, camera, avoid, paths, options }, range) => {
    const [{ readFrame }, { pixelFrame }] = await Promise.all([import('./io.ts'), import('./pixel-frame.ts')])
    const out = []
    for (let t = range[0]; t < range[1]; t++) out.push(registerFrame(pixelFrame(await readFrame(paths[t])), plate, camera, t, avoid, options))
    return out
  },
}
