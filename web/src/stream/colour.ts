import type { DisplayColour, Swatch } from './messages.js'

/** Compare the actual video drawing and the proposed whole source picture at the same 14,400
 * locations. Small colour rounding differences are expected. Blank or transparent samples cannot
 * confirm a handoff. The caller also checks the compositor's timestamp. */
export const sameDrawing = (video: VideoFrame, image: ImageBitmap) => {
  const w = 160, h = 90
  const c = new OffscreenCanvas(2 * w, h).getContext('2d', { willReadFrequently: true })
  if (!c) return false
  c.imageSmoothingEnabled = false
  // A 12:1 reduction centres every sample between two 4:2:0 row pairs, where
  // chroma filters disagree. Move each half one source row towards the centre.
  const sample = (source: VideoFrame | ImageBitmap, x: number) => {
    c.drawImage(source, 0, 1, 1920, 540, x, 0, w, h / 2)
    c.drawImage(source, 0, 539, 1920, 540, x, h / 2, w, h / 2)
  }
  sample(video, 0)
  sample(image, w)
  const { data } = c.getImageData(0, 0, w * 2, h)
  let sum = 0, off = 0, low = Infinity, high = -Infinity
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const i = (2 * y * w + x) * 4, j = i + w * 4
    if (data[i + 3] !== 255 || data[j + 3] !== 255) return false
    const r = Math.abs(data[i]! - data[j]!)
    const g = Math.abs(data[i + 1]! - data[j + 1]!)
    const b = Math.abs(data[i + 2]! - data[j + 2]!)
    if (Math.max(r, g, b) > 8 && ++off > w * h * 0.001) return false
    sum += r + g + b
    const value = data[i]! + 2 * data[i + 1]! + data[i + 2]!
    low = Math.min(low, value)
    high = Math.max(high, value)
  }
  return high - low > 4 * 24 && sum <= 2 * w * h * 3
}

const minimum = 12
const rgb = (luma: number, cb: number, cr: number, kr: number, kb: number) => {
  const y = (luma - 16) * 255 / 219
  const r = y + (cr - 128) * 510 * (1 - kr) / 224
  const b = y + (cb - 128) * 510 * (1 - kb) / 224
  return [r, (y - kr * r - kb * b) / (1 - kr - kb), b].map((v) => Math.min(255, Math.max(0, v)))
}

// The video surface can interpret BT.709 codes with a 1.96 power curve before presenting in sRGB.
const srgb = (v: number) => {
  const linear = (v / 255) ** 1.96
  return 255 * (linear <= 0.0031308 ? 12.92 * linear : 1.055 * linear ** (1 / 2.4) - 0.055)
}
const usesTransfer = (value?: DisplayColour) => value === 'bt709-srgb' || value === 'bt709-srgb-truncated'

/** Require a substantial majority of same-time pixels that clearly favour one display conversion.
 * Unrelated pictures and close results supply no evidence. */
export const displayColour = ({ codes, depth, neutral }: Swatch, shown: Uint8ClampedArray): DisplayColour | undefined => {
  const scale = depth === 10 ? 4 : 1
  let useful = 0, full = 0, other = 0, low = 0, high = 0
  let curved = 0, plain = 0, curvedLow = 0, curvedHigh = 0
  for (let i = 0; i < codes.length; i += 4) {
    const at = 4 * codes[i]!
    if (shown[at + 3] !== 255) continue
    const y = codes[i + 1]! / scale, u = codes[i + 2]! / scale, v = codes[i + 3]! / scale
    const hd = rgb(y, u, v, 0.2126, 0.0722)
    const sd = rgb(y, u, v, 0.299, 0.114)
    const error = (values: number[]) => values.reduce((s, value, c) => s + Math.abs(value - shown[at + c]!), 0)
    const separation = hd.reduce((s, value, c) => s + Math.abs(value - sd[c]!), 0)
    const a = error(hd), b = error(sd)
    const cut = depth === 10 ? error(rgb(Math.floor(y), Math.floor(u), Math.floor(v), 0.299, 0.114)) : b
    const best = Math.min(b, cut)
    const base = Math.min(a, best), natural = error(hd.map(srgb))
    const dropped = depth === 10 ? error(rgb(y - 0.40, u - 0.51, v - 0.49, 0.2126, 0.0722).map(srgb)) : natural
    const transfer = Math.min(natural, dropped)
    if (transfer <= 9 && base - transfer >= 5) {
      curved++
      if (dropped + 0.5 < natural) curvedLow++
      if (natural + 0.5 < dropped) curvedHigh++
    }
    if (base <= 9 && transfer - base >= 5) plain++
    if (separation < 5 || base > 9) continue
    useful++
    if (best - a > separation / 3) full++
    if (a - best > separation / 3) {
      other++
      if (cut + 0.5 < b) low++
      if (b + 0.5 < cut) high++
    }
  }
  const samples = codes.length / 4
  if (curved >= minimum && curved >= samples / 2 && curved >= 4 * plain) {
    return curvedLow >= minimum && curvedLow > 2 * curvedHigh ? 'bt709-srgb-truncated' : 'bt709-srgb'
  }
  if (neutral || useful < minimum || (curved >= minimum && plain < 4 * curved)) return
  if (full >= 0.8 * useful) return 'bt709'
  if (other >= 0.8 * useful) return low >= minimum && low > high * 2 ? 'bt601-truncated' : 'bt601'
}

/** Compare a few frames already presented by the video element. Nothing is uploaded or persisted.
 * Two agreeing reports are required. Unavailable or unreadable surfaces keep the reference colours. */
export const matchVideo = (video: HTMLVideoElement, send: (value: DisplayColour) => void, probe?: (time: number) => boolean) => {
  let context: OffscreenCanvasRenderingContext2D | null | undefined
  let candidate: DisplayColour | undefined
  let tries = 0, grey = 0, done = false
  let pending: { sample: Swatch, result: DisplayColour | undefined } | undefined
  const queue: Swatch[] = []
  const finish = (value: DisplayColour) => {
    done = true
    queue.length = 0
    context = undefined
    send(value)
  }
  const add = (item: Swatch) => {
    if (done || (item.neutral && grey >= 2)) return
    // Six early samples and one every nine frames cover the 90 s compressed window
    // even if playback starts with a seek into a video already checked while paused.
    if (queue.length === 256) queue.shift()
    queue.push(item)
  }
  const record = (result: DisplayColour | undefined) => {
    if (result && result === candidate) return finish(result)
    if (usesTransfer(result) && usesTransfer(candidate)) return finish('bt709-srgb')
    candidate = result
    if (++tries >= 8) finish('bt709')
  }
  const surface = (time: number, grid?: Uint8ClampedArray) => {
    if (!pending || time !== pending.sample.time) return
    const { sample, result } = pending
    pending = undefined
    const gpu = grid && displayColour(sample, grid)
    record(usesTransfer(gpu) ? gpu : result)
  }
  const present = (time: number) => {
    if (pending !== undefined) return
    while (queue.length && queue[0]!.time < time - 0.0011) queue.shift()
    if (!queue.length || Math.abs(time - queue[0]!.time) > 0.0011) return
    const sample = queue.shift()!
    if (sample.neutral) {
      if (grey >= 2) return
      grey++
    }
    const { width, height } = sample
    try {
      context ??= new OffscreenCanvas(width, height).getContext('2d', { willReadFrequently: true })
      if (!context) return finish('bt709')
      context.imageSmoothingEnabled = false
      context.drawImage(video, 0, 0, width, height)
      const result = displayColour(sample, context.getImageData(0, 0, width, height).data)
      // Hardware video can look different on the screen and on the 2D canvas.
      if ((!result || result === 'bt709') && probe?.(sample.time)) pending = { sample, result }
      else record(result)
    } catch {
      finish('bt709')
    }
  }
  return { add, present, surface, waiting: () => pending !== undefined || queue.length > 0 }
}
