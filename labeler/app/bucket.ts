import type { BucketOptions, FramePixels, Plate } from './types.ts'

const luma = (rgba: Uint8ClampedArray, p: number) => .2126 * rgba[p * 4] + .7152 * rgba[p * 4 + 1] + .0722 * rgba[p * 4 + 2]

/**
 * Ink: a pixel under `ink` luma at least 20 darker than the brightest pixel within 2 of it, so a line reads as ink
 * while the inside of a dark flat field (a black coat) stays paint the bucket can fill.
 */
export function inkMap(frame: FramePixels, options: BucketOptions): Uint8Array {
  const { width, height, rgba } = frame, out = new Uint8Array(width * height), l = new Float32Array(width * height)
  for (let p = 0; p < l.length; p++) l[p] = luma(rgba, p)
  for (let y = 1; y < height - 1; y++) for (let x = 1; x < width - 1; x++) {
    const p = y * width + x, v = l[p]
    if (v >= options.ink) continue
    let bright = v
    for (let dy = -2; dy <= 2; dy++) for (let dx = -2; dx <= 2; dx++) {
      const xx = x + dx, yy = y + dy
      if (xx < 0 || yy < 0 || xx >= width || yy >= height) continue
      const n = l[yy * width + xx]
      if (n > bright) bright = n
    }
    out[p] = Number(bright - v >= 20)
  }
  return out
}

/**
 * The pixels a click at (x, y) fills: the 4-connected region around it whose colour stays within `tolerance` of the
 * clicked pixel and that no ink crosses, then up to `claim` pixels of its outline (the ramp into its line and the
 * line), so a paint region is taken with its edge. Clicking ink itself fills that connected stretch of ink.
 */
export function bucketFill(frame: FramePixels, ink: Uint8Array, x: number, y: number, options: BucketOptions): Int32Array {
  const { width, height, rgba } = frame, start = y * width + x, seen = new Uint8Array(width * height), out: number[] = []
  if (x < 0 || y < 0 || x >= width || y >= height) return new Int32Array()
  const onInk = ink[start] === 1, r = rgba[start * 4], g = rgba[start * 4 + 1], b = rgba[start * 4 + 2], tol = options.tolerance
  const inside = (p: number) => (ink[p] === 1) === onInk && Math.max(Math.abs(rgba[p * 4] - r), Math.abs(rgba[p * 4 + 1] - g), Math.abs(rgba[p * 4 + 2] - b)) <= (onInk ? tol * 2 : tol)
  const queue = [start]
  seen[start] = 1
  while (queue.length) {
    const p = queue.pop()!, px = p % width
    out.push(p)
    const next = [px > 0 ? p - 1 : -1, px < width - 1 ? p + 1 : -1, p >= width ? p - width : -1, p < width * (height - 1) ? p + width : -1]
    for (const n of next) if (n >= 0 && !seen[n] && inside(n)) { seen[n] = 1; queue.push(n) }
  }
  if (onInk || !options.claim) return Int32Array.from(out)
  // The outline, up to `claim` pixels deep: the anti-aliased ramp darkening from the paint towards its line, then the
  // line's ink itself; once a path has entered ink it takes only ink, so the far side's ramp stays its neighbour's.
  const seedLuma = luma(rgba, start), inked = new Uint8Array(width * height)
  let ring = out
  for (let step = 0; step < options.claim; step++) {
    const grown: number[] = []
    for (const p of ring) {
      const px = p % width
      for (const n of [px > 0 ? p - 1 : -1, px < width - 1 ? p + 1 : -1, p >= width ? p - width : -1, p < width * (height - 1) ? p + width : -1]) {
        if (n < 0 || seen[n]) continue
        if (ink[n]) { seen[n] = 1; inked[n] = 1; grown.push(n) }
        else if (!inked[p] && luma(rgba, n) < seedLuma - 6) { seen[n] = 1; grown.push(n) }
      }
    }
    if (!grown.length) break
    out.push(...grown)
    ring = grown
  }
  return Int32Array.from(out)
}

/**
 * The pixels off the plate: the largest channel difference to the plate where it knows the scenery, -1 where it does
 * not. `offset` maps the frame's pixel (x, y) to the plate's (x + offset.x, y + offset.y).
 */
export function plateDifference(frame: FramePixels, plate: Plate, offset: { x: number; y: number }): Int16Array {
  const { width, height, rgba } = frame, out = new Int16Array(width * height).fill(-1)
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    const u = x + offset.x, v = y + offset.y
    if (u < 0 || v < 0 || u >= plate.width || v >= plate.height) continue
    const a = (v * plate.width + u) * 4, p = (y * width + x) * 4
    if (plate.rgba[a + 3] < 128) continue
    out[y * width + x] = Math.max(Math.abs(rgba[p] - plate.rgba[a]), Math.abs(rgba[p + 1] - plate.rgba[a + 1]), Math.abs(rgba[p + 2] - plate.rgba[a + 2]))
  }
  return out
}

/** The pixels a wand click takes: the 4-connected region off the plate by more than `threshold`, with the unknown plate treated as off it. */
export function wandFill(difference: Int16Array, width: number, height: number, x: number, y: number, threshold: number): Int32Array {
  const start = y * width + x, off = (p: number) => difference[p] < 0 || difference[p] > threshold
  if (x < 0 || y < 0 || x >= width || y >= height || !off(start)) return new Int32Array()
  const seen = new Uint8Array(width * height), out: number[] = [], queue = [start]
  seen[start] = 1
  while (queue.length) {
    const p = queue.pop()!, px = p % width
    out.push(p)
    for (const n of [px > 0 ? p - 1 : -1, px < width - 1 ? p + 1 : -1, p >= width ? p - width : -1, p < width * (height - 1) ? p + width : -1]) {
      if (n >= 0 && !seen[n] && off(n)) { seen[n] = 1; queue.push(n) }
    }
  }
  return Int32Array.from(out)
}
