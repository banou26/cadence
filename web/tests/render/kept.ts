import type { Matrix, Track } from '../../src/record/track.ts'

import { around } from '../../src/gate/evidence.ts'
import { H, W } from '../../src/host.ts'
import { curveOf, inv3, matrixOf, sample } from '../../src/record/track.ts'

// A still graphic over a picture that a camera carries, made so that the right picture is known at every instant: waves of
// about 19 px, thin upright strokes whose sides cover half a pixel each, one row of them bright and one dark, and a black
// bar at the top and at the bottom. Beside the dark strokes the picture is near enough to them for a neighbour to lend.
// Places are those of the analysis raster, whatever the size of the picture.

export type Scene = {
  /** How far the camera moves a frame, each way: 2.5 px unless given. */
  step?: number
  /** It moves only sideways, along the bars. */
  sideways?: boolean
  /** How much it zooms a frame. */
  zoom?: number
  /** Drawn on twos: the camera moves by two steps every second frame. */
  twos?: boolean
  /** Frames whose picture, not the graphic, is darker, and how bright it is there: half unless given. */
  dark?: number[]
  light?: number
  /** How far apart the strokes stand: 24 px unless given. */
  apart?: number
  /** Black bars at the left and right side too, this many px wide. */
  sides?: number
  /** The picture's size as a part of 1920 by 1080, or its width's part and its height's. */
  size?: number | readonly [number, number]
  /** Film grain, new in each frame: how many codes it adds or takes at most. */
  grain?: number
  /** How many times as fine the waves are. */
  fine?: number
}
export const FRAMES = 6
const BAR = 128, ROWS = [{ top: 512, level: 0.95 }, { top: 600, level: 0.2 }], HIGH = 32, LEFT = 480, RIGHT = 1440

const partsOf = ({ size = 1 }: Scene) => (typeof size === 'number' ? [size, size] as const : size)
export const sizeOf = (scene: Scene) => {
  const [wide, high] = partsOf(scene)
  return { width: Math.round(wide * W), height: Math.round(high * H) }
}

export const trackOf = ({ step = 2.5, sideways, zoom = 0, twos }: Scene): Track => ({
  model: zoom ? 'similarity' : 'translation', support: 1, size: [H, W], frames: FRAMES,
  matrices: Float64Array.from(Array.from({ length: FRAMES }, (_, n) => {
    const k = twos ? n - n % 2 : n
    return [1 + zoom * k, 0, step * k, 0, 1 + zoom * k, sideways ? 0 : step * k, 0, 0, 1]
  }).flat()),
})

const covers = new WeakMap<Scene, { cover: Float64Array, level: Float64Array }>()
/** How much of each of a picture's pixels the graphic covers, and how bright the graphic is there. */
export const coverOf = (scene: Scene) => {
  const known = covers.get(scene)
  if (known) return known
  const { width, height } = sizeOf(scene), [wide, high] = partsOf(scene), { sides = 0, apart = 24 } = scene
  const part = (at: number, half: number, from: number, to: number) => Math.max(0, Math.min(at + half, to) - Math.max(at - half, from)) / (2 * half)
  const columns = Array.from({ length: width }, (_, column) => {
    const x = (column + 0.5) / wide - 0.5, across = (at: number, from: number, to: number) => part(at, 0.5 / wide, from, to)
    return { bar: across(x, -Infinity, sides - 0.5) + across(x, W - sides - 0.5, Infinity), stroke: x > LEFT && x < RIGHT ? across(x % apart, 2, 4) : 0 }
  })
  const cover = new Float64Array(width * height), level = new Float64Array(width * height)
  for (let row = 0, i = 0; row < height; row++) {
    const y = (row + 0.5) / high - 0.5, down = (from: number, to: number) => part(y, 0.5 / high, from, to)
    const bar = down(-Infinity, BAR - 0.5) + down(H - BAR - 0.5, Infinity)
    const strokes = ROWS.map(({ top }) => down(top - 0.5, top + HIGH - 0.5)), at = strokes.findIndex((part) => part)
    for (const column of columns) {
      const black = Math.max(bar, column.bar)
      cover[i] = black || (at < 0 ? 0 : strokes[at]! * column.stroke)
      if (!black && at >= 0) level[i] = ROWS[at]!.level
      i++
    }
  }
  const made = { cover, level }
  covers.set(scene, made)
  return made
}

/** The picture under a camera's matrix, four values of 16 bits a pixel, as bright as frame `n`. */
const draw = (scene: Scene, camera: Matrix, n: number, grain = 0) => {
  const { width, height } = sizeOf(scene), [wide, high] = partsOf(scene), { fine = 1 } = scene, m = inv3(camera)
  const out = new Uint16Array(width * height * 4), light = scene.dark?.includes(n) ? scene.light ?? 0.5 : 1, { cover, level } = coverOf(scene)
  // A shift's quarter pixels are exact again, so that all frames agree on them to the bit.
  const placed = (scale: number, at: number, shift: number) => Math.round((scale * at + shift) * 4096) / 4096
  const us = Float64Array.from({ length: width }, (_, column) => placed(m[0]!, (column + 0.5) / wide - 0.5, m[2]!))
  let seed = 7919 * (n + 1)
  for (let row = 0, i = 0; row < height; row++) {
    const v = placed(m[4]!, (row + 0.5) / high - 0.5, m[5]!)
    for (let column = 0; column < width; column++, i++) {
      const u = us[column]!, wave = 0.12 * Math.sin(fine * (u / 3.4 + v / 7.1)) + 0.08 * Math.sin(fine * (u / 6.3 - v / 3.3))
      if (grain) seed = Math.imul(seed, 1664525) + 1013904223
      const speck = grain ? ((seed >>> 16) / 32768 - 1) * grain / 255 : 0
      const shown = (1 - cover[i]!) * light, graphic = cover[i]! * level[i]!
      out[4 * i] = out[4 * i + 1] = Math.round(65535 * Math.max(0, shown * (0.3 + wave) + graphic + speck))
      out[4 * i + 2] = Math.round(65535 * Math.max(0, shown * (0.3 + wave / 2) + graphic + speck))
    }
  }
  return out
}

/** Source frame n, with its grain. */
export const frameAt = (scene: Scene, n: number) => draw(scene, matrixOf(trackOf(scene), n), n, scene.grain)
/** The right picture at an instant, made of frame n. */
export const pictureAt = (scene: Scene, t: number, n: number) => {
  const track = trackOf(scene)
  return draw(scene, sample(track, t, curveOf(track)), n)
}

/** The blocks near the strokes and the bars' inner edges, as the check hands them on. */
export const zoneOf = ({ sides, apart = 24 }: Scene) => {
  const blocks = new Uint32Array(256)
  const mark = (x: number, y: number) => { const at = (y >> 4) * (W / 16) + (x >> 4); blocks[at >> 5]! |= 1 << (at & 31) }
  for (let x = 0; x < W; x++) for (const y of [BAR - 1, H - BAR]) mark(x, y)
  if (sides) for (let y = 0; y < H; y++) for (const x of [sides - 1, W - sides]) mark(x, y)
  for (const { top } of ROWS) for (let y = top; y < top + HIGH; y++) for (let x = LEFT; x < RIGHT; x += apart) mark(x + 3, y)
  return around(blocks)
}
