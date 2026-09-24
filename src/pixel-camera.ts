import {
  CV_32F, CV_32FC1, INTER_AREA, Mat, BORDER_REPLICATE, GaussianBlur, createHanningWindow, matFromArray, phaseCorrelate, resize,
} from '@banou/opencv-wasm'
import type { Translation } from './pixel-frame.ts'

/** Robust fit of one translation; residual is the robust luma scale after alignment, in 8-bit codes. */
export type TranslationFit = Translation & { residual: number; samples: number; iterations: number }

type Plane = { width: number; height: number; data: Float32Array }

function downsample(plane: Plane, width: number, height: number, sigma: number): Plane {
  using source = matFromArray(plane.height, plane.width, CV_32FC1, plane.data)
  using small = new Mat(), blurred = new Mat()
  if (width === plane.width && height === plane.height) source.copyTo(small)
  else resize(source, small, { width, height }, 0, 0, INTER_AREA)
  if (sigma > 0) GaussianBlur(small, blurred, { width: 0, height: 0 }, sigma, sigma, BORDER_REPLICATE)
  else small.copyTo(blurred)
  return { width, height, data: blurred.data32F.slice() }
}

/** Phase correlation on a reduced copy. It reports the strongest single motion, which need not be the camera. */
export function coarseTranslation(a: Float32Array, b: Float32Array, width: number, height: number, maxSide = 480): Translation & { response: number } {
  const scale = Math.min(1, maxSide / Math.max(width, height))
  const w = Math.max(16, Math.round(width * scale)), h = Math.max(16, Math.round(height * scale))
  const sa = downsample({ width, height, data: a }, w, h, 0), sb = downsample({ width, height, data: b }, w, h, 0)
  using ma = matFromArray(h, w, CV_32FC1, sa.data), mb = matFromArray(h, w, CV_32FC1, sb.data), hann = new Mat()
  createHanningWindow(hann, { width: w, height: h }, CV_32F)
  const phase = phaseCorrelate(ma, mb, hann)
  return { dx: phase.value.x * width / w, dy: phase.value.y * height / h, response: phase.response }
}

function sample(plane: Plane, x: number, y: number): number {
  const x0 = Math.floor(x), y0 = Math.floor(y), fx = x - x0, fy = y - y0, w = plane.width, p = y0 * w + x0, d = plane.data
  return (d[p] * (1 - fx) + d[p + 1] * fx) * (1 - fy) + (d[p + w] * (1 - fx) + d[p + w + 1] * fx) * fy
}

function robustScale(values: Float32Array, count: number): number {
  const histogram = new Uint32Array(2049)
  for (let i = 0; i < count; i++) histogram[Math.min(2048, Math.round(Math.abs(values[i]) * 16))]++
  let cumulative = 0
  for (let i = 0; i < histogram.length; i++) {
    cumulative += histogram[i]
    if (cumulative * 2 >= count) return Math.max(1 / 32, 1.4826 * i / 16)
  }
  return 128
}

/**
 * Inverse-compositional Gauss-Newton on one level. Pixels far from the fitted motion get zero weight,
 * so a second layer lowers the sample count rather than pulling the estimate toward itself.
 */
function refineLevel(a: Plane, b: Plane, start: Translation, maxIterations: number, maxSamples: number, mask?: Plane) {
  const { width, height } = a, margin = 3
  const stride = Math.max(1, Math.floor(Math.sqrt(width * height / maxSamples)))
  const points: number[] = []
  for (let y = margin; y < height - margin; y += stride) for (let x = margin; x < width - margin; x += stride) {
    const p = y * width + x
    if (mask && mask.data[p] < .5) continue
    const gx = (a.data[p + 1] - a.data[p - 1]) / 2, gy = (a.data[p + width] - a.data[p - width]) / 2
    if (gx * gx + gy * gy > 1e-6) points.push(x, y)
  }
  const count = points.length / 2, residuals = new Float32Array(count), inside = new Uint8Array(count), kept = new Float32Array(count)
  let dx = start.dx, dy = start.dy, scale = NaN, iterations = 0, used = 0
  for (; iterations < maxIterations; iterations++) {
    let n = 0
    for (let i = 0; i < count; i++) {
      const x = points[i * 2], y = points[i * 2 + 1], qx = x + dx, qy = y + dy
      inside[i] = Number(qx >= 1 && qy >= 1 && qx <= width - 2 && qy <= height - 2)
      if (!inside[i]) continue
      residuals[i] = sample(b, qx, qy) - a.data[y * width + x]
      kept[n++] = residuals[i]
    }
    used = n
    if (n < 64) break
    scale = robustScale(kept, n)
    let hxx = 0, hxy = 0, hyy = 0, bx = 0, by = 0
    const cutoff = 4 * scale, knee = 1.5 * scale
    for (let i = 0; i < count; i++) {
      if (!inside[i]) continue
      const r = residuals[i], ar = Math.abs(r)
      if (ar > cutoff) continue
      const weight = ar <= knee ? 1 : knee / ar
      const p = points[i * 2 + 1] * width + points[i * 2]
      const gx = (a.data[p + 1] - a.data[p - 1]) / 2, gy = (a.data[p + width] - a.data[p - width]) / 2
      hxx += weight * gx * gx; hxy += weight * gx * gy; hyy += weight * gy * gy
      bx += weight * gx * r; by += weight * gy * r
    }
    const det = hxx * hyy - hxy * hxy
    if (!(Math.abs(det) > 1e-9)) break
    const ux = (hyy * bx - hxy * by) / det, uy = (hxx * by - hxy * bx) / det
    dx -= ux; dy -= uy
    if (Math.hypot(ux, uy) < 1e-3) { iterations++; break }
  }
  return { dx, dy, residual: Number.isFinite(scale) ? scale : NaN, samples: used, iterations }
}

/**
 * Refine the translation from luma A to luma B, coarse to fine. Await initOpenCV first. The start
 * decides which motion is fitted when several layers move; pass the camera's own estimate.
 */
export function refineTranslation(a: Float32Array, b: Float32Array, width: number, height: number, start: Translation,
  options: { maxIterations?: number; maxSamples?: number; coarseSide?: number; mask?: Uint8Array } = {}): TranslationFit {
  if (a.length !== width * height || b.length !== width * height) throw new RangeError('Luma planes must match the frame size')
  const maxIterations = options.maxIterations ?? 30, maxSamples = options.maxSamples ?? 300_000, coarseSide = options.coarseSide ?? 240
  const levels: [Plane, Plane, Plane | undefined][] = []
  let w = width, h = height
  const fullMask = options.mask ? { width, height, data: Float32Array.from(options.mask, v => v ? 1 : 0) } : undefined
  levels.push([downsample({ width, height, data: a }, w, h, .8), downsample({ width, height, data: b }, w, h, .8), fullMask])
  while (Math.max(w, h) / 2 >= coarseSide) {
    w = Math.round(w / 2); h = Math.round(h / 2)
    const [pa, pb, pm] = levels[levels.length - 1]
    levels.push([downsample(pa, w, h, .8), downsample(pb, w, h, .8), pm && downsample(pm, w, h, 0)])
  }
  let fit = { dx: start.dx * levels[levels.length - 1][0].width / width, dy: start.dy * levels[levels.length - 1][0].height / height, residual: NaN, samples: 0, iterations: 0 }
  for (let level = levels.length - 1; level >= 0; level--) {
    const [pa, pb, pm] = levels[level]
    if (level < levels.length - 1) {
      const [previous] = levels[level + 1]
      fit = { ...fit, dx: fit.dx * pa.width / previous.width, dy: fit.dy * pa.height / previous.height }
    }
    fit = refineLevel(pa, pb, fit, maxIterations, maxSamples, pm)
  }
  return fit
}

export type CandidateMotion = TranslationFit & { blocks: number }

/**
 * Distinct rigid motions of one pair, largest block support first. Phase correlation runs per
 * overlapping block of a reduced copy; blocks within `radius` reduced pixels of a cluster median join
 * it, and each cluster with `minimumBlocks` is refined at full resolution on its own blocks only, so a
 * sliding background layer and a static one are fitted separately instead of averaged.
 */
export function candidateMotions(a: Float32Array, b: Float32Array, width: number, height: number,
  options: { maxSide?: number; block?: number; radius?: number; minimumBlocks?: number } = {}): CandidateMotion[] {
  const maxSide = options.maxSide ?? 640, radius = options.radius ?? .75, minimumBlocks = options.minimumBlocks ?? 3
  const scale = Math.min(1, maxSide / Math.max(width, height))
  const w = Math.max(16, Math.round(width * scale)), h = Math.max(16, Math.round(height * scale))
  const block = Math.max(8, Math.min(options.block ?? 64, Math.floor(Math.min(w, h) / 4)))
  const sa = downsample({ width, height, data: a }, w, h, 0), sb = downsample({ width, height, data: b }, w, h, 0)
  const size = block * 2, found: { x: number; y: number; dx: number; dy: number }[] = []
  using hann = new Mat()
  createHanningWindow(hann, { width: size, height: size }, CV_32F)
  const patch = (plane: Plane, x0: number, y0: number) => {
    const out = new Float32Array(size * size)
    for (let y = 0; y < size; y++) out.set(plane.data.subarray((y0 + y) * w + x0, (y0 + y) * w + x0 + size), y * size)
    return out
  }
  for (let y0 = 0; y0 + size <= h; y0 += block) for (let x0 = 0; x0 + size <= w; x0 += block) {
    const pa = patch(sa, x0, y0)
    let mean = 0, square = 0
    for (const v of pa) { mean += v; square += v * v }
    mean /= pa.length
    if (square / pa.length - mean * mean < 9) continue
    using ma = matFromArray(size, size, CV_32FC1, pa), mb = matFromArray(size, size, CV_32FC1, patch(sb, x0, y0))
    const phase = phaseCorrelate(ma, mb, hann)
    if (!(phase.response >= .2) || Math.abs(phase.value.x) > block * .45 || Math.abs(phase.value.y) > block * .45) continue
    found.push({ x: x0, y: y0, dx: phase.value.x, dy: phase.value.y })
  }
  const clusters: { members: typeof found; dx: number; dy: number }[] = []
  const middle = (values: number[]) => { const v = [...values].sort((p, q) => p - q); return v[v.length >> 1] }
  for (const entry of found) {
    const home = clusters.find(c => Math.hypot(c.dx - entry.dx, c.dy - entry.dy) <= radius)
    if (home) { home.members.push(entry); home.dx = middle(home.members.map(m => m.dx)); home.dy = middle(home.members.map(m => m.dy)) }
    else clusters.push({ members: [entry], dx: entry.dx, dy: entry.dy })
  }
  const out: CandidateMotion[] = []
  for (const cluster of clusters.filter(c => c.members.length >= minimumBlocks).sort((p, q) => q.members.length - p.members.length)) {
    const mask = new Uint8Array(width * height)
    for (const m of cluster.members) {
      const x0 = Math.floor(m.x / scale), y0 = Math.floor(m.y / scale), x1 = Math.min(width, Math.ceil((m.x + size) / scale)), y1 = Math.min(height, Math.ceil((m.y + size) / scale))
      for (let y = y0; y < y1; y++) mask.fill(1, y * width + x0, y * width + x1)
    }
    const fit = refineTranslation(a, b, width, height, { dx: cluster.dx / scale, dy: cluster.dy / scale }, { mask })
    if (out.some(o => Math.hypot(o.dx - fit.dx, o.dy - fit.dy) < .15)) continue
    out.push({ ...fit, blocks: cluster.members.length })
  }
  return out
}
