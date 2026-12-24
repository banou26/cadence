import { WINDOW } from '../src/gate/card.ts'

/** evaluate._patch of a mask (one byte a pixel, row major, w x h): the most pixels in any WINDOW x WINDOW window centred
 * on a pixel of the frame, the window's part past the frame counted as 0 (avg_pool2d's zero padding). */
export const windowMost = (mask: Uint8Array, w: number, h: number) => {
  const half = WINDOW >> 1
  // each row's sums over the window's width, then their sums over its height: one value comes in as one goes out
  const rows = new Uint16Array(w * h), sums = new Uint16Array(w)
  for (let y = 0; y < h; y++) {
    for (let x = -half, s = 0; x < w; x++) {
      if (x + half < w && mask[y * w + x + half]) s++
      if (x > half && mask[y * w + x - half - 1]) s--
      if (x >= 0) rows[y * w + x] = s
    }
  }
  let most = 0
  for (let y = -half; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let s = sums[x]!
      if (y + half < h) s += rows[(y + half) * w + x]!
      if (y > half) s -= rows[(y - half - 1) * w + x]!
      sums[x] = s
      if (y >= 0 && s > most) most = s
    }
  }
  return most
}
