import {
  CV_8UC1, Mat, MORPH_CLOSE, MORPH_ELLIPSE, connectedComponentsWithStats,
  dilate, getStructuringElement, initOpenCV, matFromArray, medianBlur, morphologyEx,
} from '@banou/opencv-wasm'
import type { AnalysisFrame, FrameMotion, LayerRegion, SceneAnalysis } from './types.ts'

const difference = (a: ArrayLike<number>, i: number, b: ArrayLike<number>, j: number) =>
  Math.max(Math.abs(a[i] - b[j]), Math.abs(a[i + 1] - b[j + 1]), Math.abs(a[i + 2] - b[j + 2]))

/** Integer registration is analysis-only. Exporters must use unmodified source pixels. */
export async function analyzeScene(
  frames: AnalysisFrame[], motion: FrameMotion[], progress: (message: string) => void = () => {},
): Promise<SceneAnalysis> {
  if (frames.length < 3 || frames.length !== motion.length) throw new Error('At least three frames and matching motions are required')
  const { width: fw, height: fh } = frames[0]
  if (!Number.isSafeInteger(fw) || !Number.isSafeInteger(fh) || fw < 3 || fh < 3 ||
      frames.some(f => f.width !== fw || f.height !== fh || f.data.length !== fw * fh * 3) ||
      motion.some(m => !Number.isFinite(m.x) || !Number.isFinite(m.y))) throw new Error('Invalid frame geometry or motion')
  await initOpenCV()
  const shifts = motion.map(m => [Math.round(m.x), Math.round(m.y)])
  const origin: [number, number] = [Math.min(...shifts.map(p => p[0])), Math.min(...shifts.map(p => p[1]))]
  const width = fw + Math.max(...shifts.map(p => p[0])) - origin[0]
  const height = fh + Math.max(...shifts.map(p => p[1])) - origin[1]
  if (width * height > 8_000_000) throw new Error('Analysis atlas exceeds the eight-million-pixel safety limit')
  const offsets = shifts.map(p => [p[0] - origin[0], p[1] - origin[1]])
  const noise = estimateNoise(frames, offsets)
  const threshold = Math.max(8, Math.min(20, 3 * noise + 3))
  const n = width * height
  const background = new Uint8Array(n * 3), support = new Uint8Array(n)
  const donor = new Int32Array(n).fill(-1), sampleCount = new Uint16Array(n)
  const frameIds = new Int32Array(frames.length), sourceIds = new Int32Array(frames.length)
  const clusterIds = new Int16Array(frames.length)
  const counts = new Uint16Array(16), centers = new Float64Array(48), first = new Int32Array(16), last = new Int32Array(16)
  progress(`Whole-shot source consensus (${frames.length} frames, noise ${noise}, threshold ${threshold})`)
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const p = y * width + x
      let observations = 0, clusters = 0
      counts.fill(0); centers.fill(0); clusterIds.fill(-1)
      for (let t = 0; t < frames.length; t++) {
        const sx = x - offsets[t][0], sy = y - offsets[t][1]
        if (sx < 0 || sy < 0 || sx >= fw || sy >= fh) continue
        const si = (sy * fw + sx) * 3, data = frames[t].data
        frameIds[observations] = t; sourceIds[observations++] = si
        let best = -1, distance = threshold + 1
        for (let k = 0; k < clusters; k++) {
          const d = difference(data, si, centers, k * 3)
          if (d < distance) { best = k; distance = d }
        }
        if (distance > threshold) {
          if (clusters === counts.length) continue
          best = clusters++; first[best] = t
        }
        const count = ++counts[best]
        clusterIds[observations - 1] = best
        for (let c = 0; c < 3; c++) centers[best * 3 + c] += (data[si + c] - centers[best * 3 + c]) / count
        last[best] = t
      }
      sampleCount[p] = Math.min(65535, observations)
      if (!clusters) continue
      let best = 0
      for (let k = 1; k < clusters; k++) if (counts[k] > counts[best]) best = k
      let nearest = Infinity, source = 0, centerDistance = Infinity
      for (let j = 0; j < observations; j++) {
        const d = difference(frames[frameIds[j]].data, sourceIds[j], centers, best * 3)
        const temporalDistance = Math.abs(frameIds[j] - (frames.length - 1) / 2)
        if (clusterIds[j] === best && d <= threshold && temporalDistance < centerDistance) {
          centerDistance = temporalDistance; nearest = d; source = j
        } else if (centerDistance === Infinity && d < nearest) { nearest = d; source = j }
      }
      const t = frameIds[source]
      background.set(frames[t].data.subarray(sourceIds[source], sourceIds[source] + 3), p * 3)
      if (counts[best] >= Math.max(3, Math.ceil(observations * .15)) && last[best] - first[best] >= 2 && nearest <= threshold) {
        support[p] = 1; donor[p] = t
      }
    }
    if (y % 80 === 0) progress(`Consensus row ${y + 1}/${height}`)
  }
  const votes = new Uint16Array(n), residuals: Uint8Array[] = []
  for (let t = 0; t < frames.length; t++) {
    const raw = new Uint8Array(fw * fh)
    for (let y = 0; y < fh; y++) for (let x = 0; x < fw; x++) {
      const source = y * fw + x, ax = x + offsets[t][0], ay = y + offsets[t][1]
      let d = 255
      // A one-pixel search prevents integer registration error being called new artwork.
      for (let yy = Math.max(0, ay - 1); yy <= Math.min(height - 1, ay + 1); yy++) {
        for (let xx = Math.max(0, ax - 1); xx <= Math.min(width - 1, ax + 1); xx++) {
          const p = yy * width + xx
          if (sampleCount[p]) d = Math.min(d, difference(frames[t].data, source * 3, background, p * 3))
        }
      }
      if (d > threshold) {
        // Area-downsampling changes edge mixtures under subpixel camera motion.
        // A color explained by two adjacent plate samples is not drawing evidence.
        const center = (ay * width + ax) * 3, si = source * 3
        for (let yy = Math.max(0, ay - 1); yy <= Math.min(height - 1, ay + 1) && d > threshold; yy++) {
          for (let xx = Math.max(0, ax - 1); xx <= Math.min(width - 1, ax + 1) && d > threshold; xx++) {
            const q = (yy * width + xx) * 3
            if (!sampleCount[q / 3]) continue
            let dot = 0, length = 0
            for (let c = 0; c < 3; c++) { const v = background[q + c] - background[center + c]; dot += v * (frames[t].data[si + c] - background[center + c]); length += v * v }
            const phase = Math.max(0, Math.min(1, dot / (length || 1)))
            let error = 0
            for (let c = 0; c < 3; c++) error = Math.max(error, Math.abs(frames[t].data[si + c] - background[center + c] - phase * (background[q + c] - background[center + c])))
            d = Math.min(d, error)
          }
        }
        if (d > threshold) raw[source] = 255
      }
    }
    using input = matFromArray(fh, fw, CV_8UC1, raw)
    using filtered = new Mat()
    medianBlur(input, filtered, 3)
    using labels = new Mat()
    using stats = new Mat()
    using centroids = new Mat()
    connectedComponentsWithStats(filtered, labels, stats, centroids, 8)
    const ids = labels.data32S, areas = stats.data32S
    // Gate original evidence, before dilation can turn a few noise pixels into a layer.
    const residual = Uint8Array.from(ids, id => id && areas[id * 5 + 4] >= 12 ? 255 : 0)
    residuals.push(residual)
    for (let y = 0; y < fh; y++) for (let x = 0; x < fw; x++) {
      if (residual[y * fw + x]) votes[(y + offsets[t][1]) * width + x + offsets[t][0]]++
    }
  }
  const union = Uint8Array.from(votes, v => v ? 255 : 0)
  const regions = groupChanges(union, width, height)
  const envelope = new Uint8Array(n)
  for (const region of regions) for (let p = 0; p < n; p++) if (region.mask[p]) envelope[p] = 255
  progress(`${regions.length} animation evidence groups; checking independently exposed background`)
  recoverClearBackground(frames, offsets, envelope, width, height, threshold, background, support, donor)
  return { width, height, origin, background, support, donor, sampleCount, residuals, regions, noise, threshold }
}

function estimateNoise(frames: AnalysisFrame[], offsets: number[][]): number {
  const histogram = new Uint32Array(256), { width, height } = frames[0]
  let count = 0
  for (let t = 1; t < frames.length; t += Math.max(1, Math.floor(frames.length / 16))) {
    const a = frames[t - 1].data, b = frames[t].data
    for (let y = 2; y < height - 2; y += 5) for (let x = 2; x < width - 2; x += 5) {
      const xx = x + offsets[t][0] - offsets[t - 1][0], yy = y + offsets[t][1] - offsets[t - 1][1]
      if (xx < 1 || yy < 1 || xx >= width - 1 || yy >= height - 1) continue
      const p = (y * width + x) * 3, q = (yy * width + xx) * 3
      if (difference(b, p, b, p + 3) > 8 || difference(b, p, b, p + width * 3) > 8) continue
      histogram[difference(a, q, b, p)]++; count++
    }
  }
  if (!count) return 2
  let cumulative = 0
  for (let v = 0; v < histogram.length; v++) {
    cumulative += histogram[v]
    if (cumulative >= count * .3) return Math.min(v, 6)
  }
  return 2
}

function groupChanges(union: Uint8Array, width: number, height: number): LayerRegion[] {
  using source = matFromArray(height, width, CV_8UC1, union)
  using closed = new Mat()
  using expanded = new Mat()
  using kernel = getStructuringElement(MORPH_ELLIPSE, { width: 9, height: 9 })
  using margin = getStructuringElement(MORPH_ELLIPSE, { width: 5, height: 5 })
  morphologyEx(source, closed, MORPH_CLOSE, kernel)
  dilate(closed, expanded, margin)
  // Fill once globally so nested changes cannot become overlapping layer identities.
  const mask = expanded.data.slice(), outside = new Uint8Array(width * height)
  const queue = new Int32Array(width * height)
  let head = 0, tail = 0
  const add = (x: number, y: number) => {
    const p = y * width + x
    if (!outside[p] && !mask[p]) { outside[p] = 1; queue[tail++] = p }
  }
  for (let x = 0; x < width; x++) { add(x, 0); add(x, height - 1) }
  for (let y = 0; y < height; y++) { add(0, y); add(width - 1, y) }
  while (head < tail) {
    const p = queue[head++], x = p % width, y = Math.floor(p / width)
    if (x) add(x - 1, y); if (x + 1 < width) add(x + 1, y)
    if (y) add(x, y - 1); if (y + 1 < height) add(x, y + 1)
  }
  for (let p = 0; p < mask.length; p++) if (!outside[p]) mask[p] = 255
  using filled = matFromArray(height, width, CV_8UC1, mask)
  using labels = new Mat()
  using stats = new Mat()
  using centroids = new Mat()
  const count = connectedComponentsWithStats(filled, labels, stats, centroids, 8)
  const ids = labels.data32S, s = stats.data32S, result: LayerRegion[] = []
  for (let id = 1; id < count; id++) {
    if (s[id * 5 + 4] < 16) continue
    if ((result.length + 1) * width * height > 128_000_000) throw new Error('Animation group masks exceed the 128 MB analysis budget')
    const x = s[id * 5], y = s[id * 5 + 1], w = s[id * 5 + 2], h = s[id * 5 + 3]
    const mask = new Uint8Array(width * height)
    for (let yy = y; yy < y + h; yy++) for (let xx = x; xx < x + w; xx++) {
      const p = yy * width + xx
      if (ids[p] === id) mask[p] = 255
    }
    result.push({ id: result.length + 1, box: [x, y, w, h], mask, pixels: s[id * 5 + 4] })
  }
  return result
}

function recoverClearBackground(
  frames: AnalysisFrame[], offsets: number[][], envelope: Uint8Array,
  width: number, height: number, threshold: number, background: Uint8Array, support: Uint8Array, donor: Int32Array,
): void {
  const n = width * height, seen = new Uint16Array(n), first = new Int32Array(n), last = new Int32Array(n)
  const witness = new Uint8Array(n * 3), witnessFrame = new Int32Array(n).fill(-1), conflict = new Uint8Array(n)
  const { width: fw, height: fh } = frames[0]
  for (let p = 0; p < n; p++) if (envelope[p]) { support[p] = 0; donor[p] = -1 }
  for (let t = 0; t < frames.length; t++) {
    const data = frames[t].data, flat = new Uint8Array(fw * fh)
    for (let y = 1; y < fh - 1; y++) for (let x = 1; x < fw - 1; x++) {
      const p = y * fw + x, q = p * 3
      if (difference(data, q, data, q - 3) <= threshold && difference(data, q, data, q + 3) <= threshold &&
          difference(data, q, data, q - fw * 3) <= threshold && difference(data, q, data, q + fw * 3) <= threshold) flat[p] = 255
    }
    using input = matFromArray(fh, fw, CV_8UC1, flat)
    using labels = new Mat()
    using stats = new Mat()
    using centroids = new Mat()
    const count = connectedComponentsWithStats(input, labels, stats, centroids, 4)
    const ids = labels.data32S, areas = stats.data32S, anchors = new Uint32Array(count)
    for (let y = 0; y < fh; y++) for (let x = 0; x < fw; x++) {
      const p = y * fw + x, a = (y + offsets[t][1]) * width + x + offsets[t][0]
      if (ids[p] && !envelope[a] && support[a] && difference(data, p * 3, background, a * 3) <= threshold) anchors[ids[p]]++
    }
    for (let y = 0; y < fh; y++) for (let x = 0; x < fw; x++) {
      const p = y * fw + x, a = (y + offsets[t][1]) * width + x + offsets[t][0], id = ids[p]
      if (!envelope[a] || !id || anchors[id] < Math.max(8, areas[id * 5 + 4] * .1)) continue
      if (!seen[a]) { witness.set(data.subarray(p * 3, p * 3 + 3), a * 3); witnessFrame[a] = t; first[a] = t }
      else if (difference(data, p * 3, witness, a * 3) > threshold) conflict[a] = 1
      seen[a]++; last[a] = t
    }
  }
  for (let p = 0; p < n; p++) if (envelope[p] && seen[p] >= 3 && last[p] - first[p] >= 2 && !conflict[p]) {
    support[p] = 1; donor[p] = witnessFrame[p]; background.set(witness.subarray(p * 3, p * 3 + 3), p * 3)
  }
}
