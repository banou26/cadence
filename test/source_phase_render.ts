/** Premultiplied phase sampling with source observation coverage separate from foreground alpha. */
import { cv, type Raster, raster, mapImage, remap } from './wasm.ts'
import { premultiply } from './plate_alpha.ts'
import { sampleMap } from './reconstruct.ts'

/** A sampled drawing, its local origin, and separate strict source-support masks. */
export interface PhaseSample {
  color: Raster<Float32Array>; alpha: Raster<Float32Array>; sourceValidity: Raster<Float32Array>;
  offset: [number, number]; sourceWhole: Raster<Uint8Array>; opaqueSource: Raster<Uint8Array>; identitySupport: Raster<Uint8Array>
}
/** Sample a 16-bit BGRA drawing at a source-reading phase; physical placement is origin minus phase.
 * Fractional axes expand one pixel to preserve both edges. Integer phases use exact translation.
 */
export function phaseSample(state: Raster, dx = 0, dy = 0): PhaseSample {
  if (!state || !(state.data instanceof Uint16Array) || state.channels !== 4 || state.rows < 1 || state.cols < 1) throw new TypeError('Nonempty uint16 BGRA drawing required')
  if (typeof dx !== 'number' || typeof dy !== 'number' || !Number.isFinite(dx) || !Number.isFinite(dy)) throw new TypeError('Finite numeric sampling phases required')
  const ox = -Math.ceil(dx) || 0, oy = -Math.ceil(dy) || 0, fx = dx + ox, fy = dy + oy
  const { color, alpha } = premultiply(state), validity = raster(state.rows, state.cols, 1, Float32Array); validity.data.fill(1)
  if (!fx && !fy) {
    const whole = raster(state.rows, state.cols, 1, Uint8Array); whole.data.fill(1)
    const opaque = mapImage(alpha, Uint8Array, (_, i) => Number(state.data[i * 4 + 3] === 65535))
    return { color, alpha, sourceValidity: validity, offset: [ox, oy], sourceWhole: whole, opaqueSource: opaque, identitySupport: mapImage(opaque, Uint8Array) }
  }
  const width = state.cols + Number(fx !== 0), height = state.rows + Number(fy !== 0)
  if (Math.max(width, height) >= 32767) throw new RangeError('Drawing exceeds OpenCV remap dimensions')
  const [mx, my] = sampleMap([-fx, -fy], 0, width, 0, height)
  const whole = mapImage(mx, Uint8Array, (x, i) => Number(x >= 0 && my.data[i] >= 0 && x <= state.cols - 1 && my.data[i] <= state.rows - 1))
  const forbidden = remap(mapImage(alpha, Float32Array, (_, i) => Number(state.data[i * 4 + 3] !== 65535)), mx, my, cv.INTER_LINEAR, cv.BORDER_CONSTANT, 1)
  const opaque = mapImage(whole, Uint8Array, (v, i) => Number(!!v && forbidden.data[i] === 0))
  return { color: remap(color, mx, my) as Raster<Float32Array>, alpha: remap(alpha, mx, my) as Raster<Float32Array>, sourceValidity: remap(validity, mx, my) as Raster<Float32Array>,
    offset: [ox, oy], sourceWhole: whole, opaqueSource: opaque, identitySupport: mapImage(whole, Uint8Array, (v, i) => Number(!!v && !!opaque.data[i])) }
}
function valid(image: Raster | undefined, rows: number, cols: number, channels: number, mask = false): boolean {
  return !!image && image.rows === rows && image.cols === cols && image.channels === channels && image.data.length === rows * cols * channels
    && (mask ? image.data instanceof Uint8Array && image.data.every(v => v === 0 || v === 1) : image.data instanceof Float32Array && image.data.every(Number.isFinite))
}
/** Composite a sampled drawing at an integer origin, keeping source coverage independent of scene opacity. */
export function overPhase(color: Raster<Float32Array>, opacity: Raster<Float32Array>, sample: PhaseSample, x: number, y: number): void {
  if (!opacity || !valid(opacity, opacity.rows, opacity.cols, 1) || !valid(color, opacity.rows, opacity.cols, 3) || opacity.data.some(v => v < 0 || v > 1)) throw new TypeError('Matching finite float32 canvas and 0..1 opacity required')
  if (![x, y].every(Number.isSafeInteger) || !sample || !Array.isArray(sample.offset) || sample.offset.length !== 2 || !sample.offset.every(Number.isSafeInteger)) throw new TypeError('Integer placement and phase offset required')
  const alpha = sample.alpha
  if (!alpha || !valid(alpha, alpha.rows, alpha.cols, 1) || !valid(sample.color, alpha.rows, alpha.cols, 3) || !valid(sample.sourceValidity, alpha.rows, alpha.cols, 1)
    || !valid(sample.sourceWhole, alpha.rows, alpha.cols, 1, true) || !valid(sample.opaqueSource, alpha.rows, alpha.cols, 1, true)
    || alpha.data.some(v => v < 0 || v > 1) || sample.sourceValidity.data.some(v => v < 0 || v > 1)) throw new TypeError('Matching finite phase sample fields required')
  x += sample.offset[0]; y += sample.offset[1]
  for (let py = Math.max(0, y); py < Math.min(opacity.rows, y + alpha.rows); py++) for (let px = Math.max(0, x); px < Math.min(opacity.cols, x + alpha.cols); px++) {
    const i = py * opacity.cols + px, j = (py - y) * alpha.cols + px - x, a = alpha.data[j], inverse = Math.fround(1 - a)
    for (let c = 0; c < 3; c++) color.data[i * 3 + c] = sample.color.data[j * 3 + c] + Math.fround(color.data[i * 3 + c] * inverse)
    opacity.data[i] = a + Math.fround(opacity.data[i] * inverse)
  }
}
