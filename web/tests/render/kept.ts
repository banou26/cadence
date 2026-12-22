import type { Matrix, Track } from '../../src/record/track.ts'

import { around } from '../../src/gate/evidence.ts'
import { H, W } from '../../src/host.ts'
import { curveOf, inv3, sample } from '../../src/record/track.ts'

// A still graphic over a picture that a camera carries, made so that the right picture is known at every instant: waves of
// about 19 px, thin upright strokes whose sides cover half a pixel each, one row of them bright and one dark, and a black
// bar at the top and at the bottom. Beside the dark strokes the picture is near enough to them for a neighbour to lend.

export type Scene = {
  /** How much the camera zooms a frame, beside its 2.5 px each way. */
  zoom?: number
  /** Frames whose picture, not the graphic, is half as bright. */
  dark?: number[]
}
export const FRAMES = 6, BAR = 128
const ROWS = [{ top: 512, level: 0.95 }, { top: 600, level: 0.2 }], HIGH = 32, LEFT = 480, RIGHT = 1440

export const trackOf = ({ zoom = 0 }: Scene): Track => ({
  model: zoom ? 'similarity' : 'translation', support: 1, size: [H, W], frames: FRAMES,
  matrices: Float64Array.from(Array.from({ length: FRAMES }, (_, k) => [1 + zoom * k, 0, 2.5 * k, 0, 1 + zoom * k, 2.5 * k, 0, 0, 1]).flat()),
})

/** How much of a pixel the graphic covers, and how bright the graphic is there. */
export const coverOf = (x: number, y: number): readonly [cover: number, level: number] => {
  if (y < BAR || y >= H - BAR) return [1, 0]
  const row = ROWS.find(({ top }) => y >= top && y < top + HIGH), at = x % 24
  return row && x >= LEFT && x < RIGHT ? [at === 3 ? 1 : at === 2 || at === 4 ? 0.5 : 0, row.level] : [0, 0]
}

/** The picture at an instant, four values of 16 bits a pixel, as bright as at `lit`. */
export const pictureAt = (scene: Scene, t: number, lit = t) => {
  const track = trackOf(scene), m = inv3(sample(track, t, curveOf(track))) as Matrix
  const out = new Uint16Array(W * H * 4), light = scene.dark?.includes(lit) ? 0.5 : 1
  for (let y = 0, i = 0; y < H; y++) for (let x = 0; x < W; x++, i += 4) {
    const [cover, level] = coverOf(x, y)
    // A shift's quarter pixels are exact again, so that all frames agree on them to the bit.
    const u = Math.round((m[0]! * x + m[2]!) * 4096) / 4096, v = Math.round((m[4]! * y + m[5]!) * 4096) / 4096
    const wave = 0.12 * Math.sin(u / 3.4 + v / 7.1) + 0.08 * Math.sin(u / 6.3 - v / 3.3)
    const of = (value: number) => Math.round(65535 * ((1 - cover) * light * value + cover * level))
    out[i] = out[i + 1] = of(0.3 + wave)
    out[i + 2] = of(0.3 + wave / 2)
  }
  return out
}

/** The blocks near the strokes and the bars' inner edges, as the check hands them on. */
export const zoneOf = () => {
  const blocks = new Uint32Array(256)
  const mark = (x: number, y: number) => { const at = (y >> 4) * (W / 16) + (x >> 4); blocks[at >> 5]! |= 1 << (at & 31) }
  for (let x = 0; x < W; x++) for (const y of [BAR - 1, H - BAR]) mark(x, y)
  for (const { top } of ROWS) for (let y = top; y < top + HIGH; y++) for (let x = LEFT; x < RIGHT; x++) if (coverOf(x, y)[0]) mark(x, y)
  return around(blocks)
}
