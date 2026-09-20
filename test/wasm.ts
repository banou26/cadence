import { createOpenCV, decodeImage, encodeImage, matFromArray, type Mat } from '@banou/opencv'
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

/** The CPU WASM instance shared by the native test scripts. */
export const cv = await createOpenCV()
/** Repository root, independent of the process working directory. */
export const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..')
/** Numeric image storage, held outside WASM so memory growth cannot invalidate it. */
export type Pixels = Uint8Array | Uint16Array | Int32Array | Float32Array | Float64Array
/** Row-major interleaved pixels, in BGR/BGRA order for decoded colour images. */
export interface Raster<T extends Pixels = Pixels> { rows: number; cols: number; channels: number; data: T }
/** Allocate zero-filled image storage; dimensions must be positive integers. */
export function raster<T extends Pixels>(rows: number, cols: number, channels: number,
  ArrayType: { new(length: number): T }): Raster<T> {
  if (![rows, cols, channels].every(n => Number.isSafeInteger(n) && n > 0)) throw new RangeError('Invalid image shape')
  return { rows, cols, channels, data: new ArrayType(rows * cols * channels) }
}
/** Copy native pixels to independent JavaScript storage, packing strided regions when needed. */
export function fromMat(mat: Mat): Raster {
  if (!mat.empty() && !mat.isContinuous()) { using copy = mat.mat_clone(); return fromMat(copy) }
  const data = mat.depth() === cv.CV_8U ? mat.data.slice()
    : mat.depth() === cv.CV_16U ? mat.data16U.slice()
    : mat.depth() === cv.CV_32S ? mat.data32S.slice()
    : mat.depth() === cv.CV_32F ? mat.data32F.slice()
    : mat.depth() === cv.CV_64F ? mat.data64F.slice() : undefined
  if (!data) throw new TypeError(`Unsupported matrix depth ${mat.depth()}`)
  return { rows: mat.rows, cols: mat.cols, channels: mat.channels(), data }
}
/** Copy an image into an owned native Mat; callers must dispose the returned handle. */
export function toMat(image: Raster): Mat {
  const depth = image.data instanceof Uint8Array ? cv.CV_8U : image.data instanceof Uint16Array ? cv.CV_16U
    : image.data instanceof Int32Array ? cv.CV_32S : image.data instanceof Float32Array ? cv.CV_32F : cv.CV_64F
  return matFromArray(cv, image.rows, image.cols, depth + 32 * (image.channels - 1), image.data)
}
/** Run an OpenCV operation with scoped native allocations and return copied pixels. */
export function unary(image: Raster, operation: (src: Mat, dst: Mat) => void): Raster {
  using src = toMat(image), dst = new cv.Mat()
  operation(src, dst)
  return fromMat(dst)
}
/** Run a two-image OpenCV operation without retaining native handles. */
export function binary(a: Raster, b: Raster, operation: (a: Mat, b: Mat, dst: Mat) => void): Raster {
  using ma = toMat(a), mb = toMat(b), dst = new cv.Mat()
  operation(ma, mb, dst)
  return fromMat(dst)
}
/** Decode a local image preserving its original depth, channels and colour order. */
export function readImage(path: string): Raster {
  using mat = decodeImage(cv, readFileSync(path), cv.IMREAD_UNCHANGED)
  return fromMat(mat)
}
/** Encode lossless PNG pixels and create only the containing directory if needed. */
export function writeImage(path: string, image: Raster): void {
  using mat = toMat(image)
  mkdirSync(dirname(path), { recursive: true })
  writeFileSync(path, encodeImage(cv, '.png', mat))
}
/** Copy and transform every component, using typed-array truncation like NumPy astype. */
export function mapImage<T extends Pixels>(image: Raster, ArrayType: { new(length: number): T },
  fn?: (value: number, index: number) => number): Raster<T> {
  const out = raster(image.rows, image.cols, image.channels, ArrayType)
  if (fn) for (let i = 0; i < out.data.length; i++) out.data[i] = fn(image.data[i], i)
  else out.data.set(image.data)
  return out
}
/** Copy a rectangular region, rejecting coordinates outside the source. */
export function crop<T extends Pixels>(image: Raster<T>, x: number, y: number, cols: number, rows: number): Raster<T> {
  if (x < 0 || y < 0 || x + cols > image.cols || y + rows > image.rows) throw new RangeError('Crop outside image')
  const out = raster(rows, cols, image.channels, image.data.constructor as { new(length: number): T })
  for (let row = 0; row < rows; row++) {
    const start = ((y + row) * image.cols + x) * image.channels
    out.data.set(image.data.subarray(start, start + cols * image.channels), row * cols * image.channels)
  }
  return out
}
/** Gaussian filtering with OpenCV's default reflected border. */
export function gaussian(image: Raster, sigma: number): Raster {
  return unary(image, (src, dst) => cv.GaussianBlur(src, dst, { width: 0, height: 0 }, sigma))
}
/** Grayscale conversion followed by float32 Gaussian filtering in the source code range. */
export function smooth(image: Raster, sigma = 2): Raster<Float32Array> {
  const gray = unary(image, (src, dst) => cv.cvtColor(src, dst, cv.COLOR_BGR2GRAY))
  return gaussian(mapImage(gray, Float32Array), sigma) as Raster<Float32Array>
}
/** Resample an image with float32 coordinates and a configurable OpenCV border policy. */
export function remap(image: Raster, mx: Raster<Float32Array>, my: Raster<Float32Array>,
  interpolation = cv.INTER_LINEAR, border = cv.BORDER_CONSTANT, borderValue = 0): Raster {
  using src = toMat(image), x = toMat(mx), y = toMat(my), dst = new cv.Mat()
  cv.remap(src, dst, x, y, interpolation, border, [borderValue, borderValue, borderValue, borderValue])
  return fromMat(dst)
}
/** Translate pixels by (dx,dy), replicating the nearest border pixel. */
export function shift(image: Raster, dx: number, dy: number): Raster {
  const mx = raster(image.rows, image.cols, 1, Float32Array), my = raster(image.rows, image.cols, 1, Float32Array)
  const fx = Math.fround(dx), fy = Math.fround(dy)
  for (let y = 0; y < image.rows; y++) for (let x = 0; x < image.cols; x++) {
    const i = y * image.cols + x; mx.data[i] = x - fx; my.data[i] = y - fy
  }
  return remap(image, mx, my, cv.INTER_LINEAR, cv.BORDER_REPLICATE)
}
/** Label foreground regions with four- or eight-neighbour connectivity. */
export function components(mask: Raster<Uint8Array>, connectivity: 4 | 8 = 4): {
  count: number; labels: Raster<Int32Array>; areas: Int32Array
} {
  using src = toMat(mask), labels = new cv.Mat(), stats = new cv.Mat(), centroids = new cv.Mat()
  const count = cv.connectedComponentsWithStats(src, labels, stats, centroids, connectivity)
  const areas = new Int32Array(count)
  for (let i = 0; i < count; i++) areas[i] = stats.data32S[i * stats.cols + cv.CC_STAT_AREA]
  return { count, labels: fromMat(labels) as Raster<Int32Array>, areas }
}
/** Apply erosion or dilation with a square all-ones kernel and OpenCV's default border. */
export function morphology(mask: Raster<Uint8Array>, size: number, dilate = false): Raster<Uint8Array> {
  const kernel = raster(size, size, 1, Uint8Array); kernel.data.fill(1)
  return binary(mask, kernel, (src, ker, dst) => dilate ? cv.dilate(src, dst, ker) : cv.erode(src, dst, ker)) as Raster<Uint8Array>
}
/** Find squared Euclidean distance and the nearest zero pixel in linear time.
 * Ties prefer the smaller column, then row, matching SciPy's 2D feature transform.
 * An all-foreground image uses SciPy's implicit point at row -1, column 0.
 */
export function distanceTransform(mask: Raster<Uint8Array>): { distance: Float64Array; nearest: Int32Array } {
  const { rows, cols } = mask, count = rows * cols
  const vertical = new Float64Array(count), source = new Int32Array(count)
  const distance = new Float64Array(count), nearest = new Int32Array(count)
  let anyZero = false
  for (let x = 0; x < cols; x++) {
    let last = -rows * 2
    for (let y = 0; y < rows; y++) {
      const i = y * cols + x
      if (!mask.data[i]) { last = y; anyZero = true }
      vertical[i] = last >= 0 ? (y - last) ** 2 : Infinity
      source[i] = last * cols + x
    }
    last = rows * 3
    for (let y = rows - 1; y >= 0; y--) {
      const i = y * cols + x
      if (!mask.data[i]) last = y
      if (last < rows && (last - y) ** 2 < vertical[i]) {
        vertical[i] = (last - y) ** 2; source[i] = last * cols + x
      }
    }
  }
  if (!anyZero) {
    for (let y = 0; y < rows; y++) for (let x = 0; x < cols; x++) {
      distance[y * cols + x] = Math.hypot(y + 1, x); nearest[y * cols + x] = -cols
    }
    return { distance, nearest }
  }
  const v = new Int32Array(cols), z = new Float64Array(cols + 1)
  for (let y = 0; y < rows; y++) {
    const base = y * cols; let k = -1
    for (let q = 0; q < cols; q++) {
      if (!Number.isFinite(vertical[base + q])) continue
      let s = -Infinity
      while (k >= 0) {
        const p = v[k]
        s = ((vertical[base + q] + q * q) - (vertical[base + p] + p * p)) / (2 * (q - p))
        if (s > z[k]) break
        k--
      }
      k++; v[k] = q; z[k] = k ? s : -Infinity; z[k + 1] = Infinity
    }
    let at = 0
    for (let x = 0; x < cols; x++) {
      while (at < k && z[at + 1] < x) at++
      const p = v[at]
      distance[base + x] = Math.sqrt((x - p) ** 2 + vertical[base + p])
      nearest[base + x] = source[base + p]
    }
  }
  return { distance, nearest }
}
/** True when this module is the command-line entry point. */
export function isMain(url: string): boolean { return !!process.argv[1] && fileURLToPath(url) === resolve(process.argv[1]) }
