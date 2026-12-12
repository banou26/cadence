import type { DisplayColour, Swatch } from './messages.js'

const minimum = 12
const rgb = (luma: number, cb: number, cr: number, kr: number, kb: number) => {
  const y = (luma - 16) * 255 / 219
  const r = y + (cr - 128) * 510 * (1 - kr) / 224
  const b = y + (cb - 128) * 510 * (1 - kb) / 224
  return [r, (y - kr * r - kb * b) / (1 - kr - kb), b].map((v) => Math.min(255, Math.max(0, v)))
}

/** Require a substantial majority of same-time pixels that clearly favour one matrix. Unrelated pictures,
 * neutral samples and close results supply no evidence. */
export const displayColour = ({ codes, depth }: Swatch, shown: Uint8ClampedArray): DisplayColour | undefined => {
  const scale = depth === 10 ? 4 : 1
  let useful = 0, full = 0, other = 0, low = 0, high = 0
  for (let i = 0; i < codes.length; i += 4) {
    const at = 4 * codes[i]!
    const y = codes[i + 1]! / scale, u = codes[i + 2]! / scale, v = codes[i + 3]! / scale
    const hd = rgb(y, u, v, 0.2126, 0.0722)
    const sd = rgb(y, u, v, 0.299, 0.114)
    const error = (values: number[]) => values.reduce((s, value, c) => s + Math.abs(value - shown[at + c]!), 0)
    const separation = hd.reduce((s, value, c) => s + Math.abs(value - sd[c]!), 0)
    if (separation < 5) continue
    const a = error(hd), b = error(sd)
    const cut = depth === 10 ? error(rgb(Math.floor(y), Math.floor(u), Math.floor(v), 0.299, 0.114)) : b
    const best = Math.min(b, cut)
    if (Math.min(a, best) > 9) continue
    useful++
    if (best - a > separation / 3) full++
    if (a - best > separation / 3) {
      other++
      if (cut + 0.5 < b) low++
      if (b + 0.5 < cut) high++
    }
  }
  if (useful < minimum) return
  if (full >= 0.8 * useful) return 'bt709'
  if (other >= 0.8 * useful) return low >= minimum && low > high * 2 ? 'bt601-truncated' : 'bt601'
}

/** Compare a few frames already presented by the video element. Nothing is uploaded or persisted.
 * Two agreeing reports are required. Unavailable or unreadable surfaces keep the reference colours. */
export const matchVideo = (video: HTMLVideoElement, send: (value: DisplayColour) => void) => {
  let context: OffscreenCanvasRenderingContext2D | null | undefined
  let candidate: DisplayColour | undefined
  let tries = 0, done = false
  const queue: Swatch[] = []
  const finish = (value: DisplayColour) => {
    done = true
    queue.length = 0
    context = undefined
    send(value)
  }
  const add = (item: Swatch) => {
    if (!done && queue.length < 24) queue.push(item)
  }
  const present = (time: number) => {
    while (queue.length && queue[0]!.time < time - 0.0011) queue.shift()
    if (!queue.length || Math.abs(time - queue[0]!.time) > 0.0011) return
    const sample = queue.shift()!
    const { width, height } = sample
    try {
      context ??= new OffscreenCanvas(width, height).getContext('2d', { willReadFrequently: true })
      if (!context) return finish('bt709')
      context.imageSmoothingEnabled = false
      context.drawImage(video, 0, 0, width, height)
      const result = displayColour(sample, context.getImageData(0, 0, width, height).data)
      if (result && result === candidate) return finish(result)
      candidate = result
      if (++tries >= 8) finish('bt709')
    } catch {
      finish('bt709')
    }
  }
  return { add, present, waiting: () => queue.length > 0 }
}
