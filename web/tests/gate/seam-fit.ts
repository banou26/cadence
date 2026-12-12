import { f32, H, unnormalized, W, WHITE } from '../../src/host.ts'

// A small crop of the left side. The tested piece spans rows 64 to 127, safely inside the crop
// through all seven steps and all three blurs. The neighbour's track takes x to x + offset.
export const WIDTH = 96, HEIGHT = 192
type XY = [number, number]
export type Scene = { shift: XY, offset: number, tone: number, tau: number, pattern?: 'flat' | 'lines' }
export const scenes: Scene[] = [
  { shift: [4.25, -3.5], offset: 32, tone: 0, tau: 3 },
  { shift: [4.25, -3.5], offset: 32, tone: 12, tau: 3 },
  { shift: [-5.8, 5.75], offset: 32, tone: -5, tau: 3 },
  { shift: [0, 0], offset: 32, tone: 3, tau: 3 },
  { shift: [3, -2], offset: 32, tone: 0, tau: 3, pattern: 'flat' },
  { shift: [5, 2.5], offset: 32, tone: 10, tau: 3, pattern: 'lines' },
  { shift: [0, 3], offset: -8, tone: 0, tau: 3, pattern: 'lines' },
  { shift: [0, 3], offset: -9, tone: 0, tau: 3, pattern: 'lines' },
  { shift: [4.25, -3.5], offset: 32, tone: 0, tau: 64 },
]

/** A picture in 16 bit codes and its shifted, relit neighbour. A cosine across the edge
 * keeps the slope at the boundary near zero even after padding. */
export const pictures = ({ shift: [dx, dy], offset, tone, pattern }: Scene) => {
  const picture = (right: boolean) => Uint16Array.from({ length: WIDTH * HEIGHT }, (_, i) => {
    const x = i % WIDTH + 0.5 - (right ? offset + dx : 0), y = Math.floor(i / WIDTH) - (right ? dy : 0)
    let value = 122 + (right ? tone : 0)
    if (pattern !== 'flat') value += 32 * Math.sin(y * 0.28) + 9 * Math.cos(y * 0.71)
    if (!pattern) value += 42 * Math.cos(x * 0.38) + 20 * Math.cos(y * 0.61) * Math.cos(x * 0.29)
    return Math.round(value * 257)
  })
  return [picture(false), picture(true)] as const
}

const blur = (img: Uint16Array, sigma: number, tab: boolean) => {
  const r = Math.ceil(sigma * 3)
  const weights = Float32Array.from({ length: r * 2 + 1 }, (_, j) => Math.exp(-((j - r) ** 2) / (2 * sigma * sigma)))
  const total = weights.reduce((s, x) => s + x, 0)
  const clip = (x: number, size: number) => Math.max(0, Math.min(size - 1, x))
  const at = (x: number, y: number) => clip(x, WIDTH) + WIDTH * clip(y, HEIGHT)
  const pass = (values: Float32Array, axis: number) => values.map((_, i) => {
    let sum = 0
    for (let k = -r; k <= r; k++) {
      const j = at(i % WIDTH + (1 - axis) * k, Math.floor(i / WIDTH) + axis * k)
      sum += values[j]! * weights[r + k]!
    }
    return sum / total
  })
  const a = pass(pass(Float32Array.from(img, (v) => tab ? Math.round(v / 257) * WHITE / 65535 : v / 257), 0), 1)
  return (x: number, y: number) => a[at(x, y)]!
}

/** Solve the centred least squares problem in its principal directions, as in seam.Seam.reading.
 * The step is clipped on image axes. The trusted directions apply only to the final reading. */
export const stepOf = (g: [number, number, number], b: XY, d: XY, tau: number) => {
  const [xx, xy, yy] = g, angle = 0.5 * Math.atan2(2 * xy, xx - yy)
  const u = Math.cos(angle), v = Math.sin(angle)
  const radius = Math.hypot(xx - yy, 2 * xy)
  const high = (xx + yy + radius) / 2, low = (xx + yy - radius) / 2
  const bound = Math.max(high * 1e-3, 1e-6)
  const a = high > bound ? (u * b[0] + v * b[1]) / high : 0
  const c = low > bound ? (u * b[1] - v * b[0]) / low : 0
  const clamp = (x: number) => Math.max(-2, Math.min(2, x))
  const next: XY = [f32(d[0] + clamp(v * c - u * a)), f32(d[1] - clamp(v * a + u * c))]
  const trust = 200 * tau * tau
  const reading = high <= trust ? null : low <= trust ? Math.abs(u * next[0] + v * next[1]) : Math.hypot(...next)
  return { next, reading }
}

/** The reference search for one piece, with single precision pictures and sums. */
export const fit = (scene: Scene, tab = false) => {
  const [n, m] = pictures(scene)
  const count = 16 * 64
  const r = new Float32Array(count), gx = new Float32Array(count), gy = new Float32Array(count)
  const level = (sigma: number) => {
    const own = blur(n, sigma, tab), other = blur(m, sigma, tab)
    return ([dx, dy]: XY, gradient = false) => {
      let cover = 0, sum = 0, square = 0, sx = 0, sy = 0
      for (let y = 64; y < 128; y++) for (let x = 0; x < 16; x++) {
        const u = x + dx + scene.offset
        if (u < 0 || u > W - 1) continue
        const a = unnormalized(u, W), b = unnormalized(y + dy, H)
        const i = Math.floor(a), j = Math.floor(b), fx = a - i, fy = b - j
        const row = (k: number) => (1 - fx) * other(i, k) + fx * other(i + 1, k)
        const diff = f32(f32((1 - fy) * row(j) + fy * row(j + 1)) - own(x, y))
        r[cover] = diff
        sum += diff
        square += diff * diff
        if (gradient) {
          sx += gx[cover] = f32((own(x + 1, y) - own(x - 1, y)) / 2)
          sy += gy[cover] = f32((own(x, y + 1) - own(x, y - 1)) / 2)
        }
        cover++
      }
      const size = Math.max(1, cover), mean = f32(sum / size)
      const variance = f32(f32(square / size) - f32(mean * mean))
      return { cover, mean, mx: f32(sx / size), my: f32(sy / size), variance }
    }
  }
  const coarse = level(3)
  let best = Infinity, d: XY = [0, 0], reading: number | null = null
  for (let y = -6; y <= 6; y++) for (let x = -6; x <= 6; x++) {
    const { variance, cover } = coarse([x, y])
    const score = f32(variance * f32(1 + 0.01 * (x * x + y * y)))
    if (cover >= count / 2 && score < best) {
      d = [x, y]
      best = score
    }
  }
  const fine = level(0.7)
  for (const [sample, steps] of [[level(1.5), 3], [fine, 4]] as const) {
    for (let k = 0; k < steps; k++) {
      const { cover, mx, my, mean } = sample(d, true)
      let xx = 0, xy = 0, yy = 0, bx = 0, by = 0
      for (let i = 0; i < cover; i++) {
        const x = f32(gx[i]! - mx), y = f32(gy[i]! - my), v = f32(r[i]! - mean)
        xx += x * x
        xy += x * y
        yy += y * y
        bx += x * v
        by += y * v
      }
      const step = stepOf([f32(xx), f32(xy), f32(yy)], [f32(bx), f32(by)], d, scene.tau)
      d = step.next
      reading = step.reading
    }
  }
  const { cover, mean } = fine([0, 0])
  const mismatch = r.subarray(0, cover).reduce((s, x) => s + Math.abs(x - mean), 0) / Math.max(1, cover)
  return { reading: best === Infinity || cover < count / 2 ? null : reading, mismatch, cover, d }
}
