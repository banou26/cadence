import {
  CC_STAT_AREA, CC_STAT_HEIGHT, CC_STAT_LEFT, CC_STAT_TOP, CC_STAT_WIDTH, CV_32FC1, CV_8UC1, MORPH_CLOSE, MORPH_ELLIPSE, MORPH_RECT,
  Mat, blur, connectedComponentsWithStats, dilate, erode, getStructuringElement, matFromArray, morphologyEx,
} from '@banou/opencv-wasm'
import { CHANGED, INK_HERE, INK_THERE, NEAR, type PairChange } from './pixel-change.ts'
import type { Translation } from './pixel-frame.ts'
import type { Box } from './types.ts'

/** Frame pixel (x, y) shows world point (x - positions[t].dx, y - positions[t].dy). */
export type CameraPath = { width: number; height: number; positions: Translation[] }

/** Integer world rectangle covering every frame of the path. */
export type WorldAtlas = { x: number; y: number; width: number; height: number }

/** Ink appears across the pair: the later frame is darker. */
export const ARRIVE = 1
/** Ink disappears across the pair: the earlier frame is darker. */
export const LEAVE = 2
export const CHANGE = 4

/** A change carries the luma just before and after it (bit VALUED set). */
export const VALUED = 8
/** The change only boiled: a counterpart lies within 1.5 px. */
export const BOILED = 16
/** The value after the change is the pixel's scenery (its median over the shot). */
export const AFTER_SCENERY = 32
/** The value before the change is the pixel's scenery. */
export const BEFORE_SCENERY = 64

/** Held ink (in `drawingInk`'s result) from a quiet change: the pixel re-rendered with nearly its old value. */
export const QUIET = 4

/** Sorted world-atlas indices of one pair's changes, grown to absorb integer placement. */
export type PairEvidence = { indices: Uint32Array; flags: Uint8Array; before?: Uint8Array; after?: Uint8Array }

/** `others`/`othersBackward`, when present, pack per pair the pixels only another rigid layer explains (frame p, then p + 1). */
export type DrawingEvidence = { camera: CameraPath; atlas: WorldAtlas; dilation: number; inkDilation: number; pairs: PairEvidence[]; others?: Uint8Array[]; othersBackward?: Uint8Array[] }

export function cameraPath(width: number, height: number, steps: Translation[]): CameraPath {
  const positions: Translation[] = [{ dx: 0, dy: 0 }]
  for (const step of steps) {
    const last = positions[positions.length - 1]
    positions.push({ dx: last.dx + step.dx, dy: last.dy + step.dy })
  }
  return { width, height, positions }
}

export function worldAtlas(camera: CameraPath, margin = 2): WorldAtlas {
  const xs = camera.positions.map(p => -Math.round(p.dx)), ys = camera.positions.map(p => -Math.round(p.dy))
  const x = Math.min(...xs) - margin, y = Math.min(...ys) - margin
  return { x, y, width: Math.max(...xs) + camera.width + margin - x, height: Math.max(...ys) + camera.height + margin - y }
}

/** Integer atlas offset of a frame: atlas column = x + offset.x, row = y + offset.y. */
export function frameOffset(camera: CameraPath, atlas: WorldAtlas, frame: number): { x: number; y: number } {
  const p = camera.positions[frame]
  return { x: -Math.round(p.dx) - atlas.x, y: -Math.round(p.dy) - atlas.y }
}

/**
 * Merge a pair's two directions into world coordinates. `forward` tests frame `pair` against the next
 * frame, `backward` the next frame against `pair`; each keeps its own frame's pixel grid.
 */
export function pairEvidence(camera: CameraPath, atlas: WorldAtlas, pair: number, forward: PairChange, backward: PairChange, dilation = 1, inkDilation = 0): PairEvidence {
  const { width, height } = camera
  if (forward.width !== width || backward.width !== width || forward.height !== height || backward.height !== height) throw new RangeError('Pair changes must match the camera frame size')
  const a = frameOffset(camera, atlas, pair), b = frameOffset(camera, atlas, pair + 1)
  const left = Math.min(a.x, b.x) - dilation, top = Math.min(a.y, b.y) - dilation
  const w = Math.max(a.x, b.x) + width + dilation - left, h = Math.max(a.y, b.y) + height + dilation - top
  const raw = new Uint8Array(w * h), rawBefore = new Uint8Array(w * h), rawAfter = new Uint8Array(w * h)
  const mark = (change: PairChange, offset: { x: number; y: number }, here: number, there: number, earlier: boolean) => {
    for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
      const p = y * width + x, f = change.flags[p]
      if (!(f & CHANGED)) continue
      const r = (y + offset.y - top) * w + x + offset.x - left
      if (!(raw[r] & VALUED)) { rawBefore[r] = earlier ? change.here[p] : change.there[p]; rawAfter[r] = earlier ? change.there[p] : change.here[p] }
      raw[r] |= CHANGE | VALUED | (f & INK_HERE ? here : 0) | (f & INK_THERE ? there : 0) | (f & NEAR ? BOILED : 0)
    }
  }
  mark(forward, a, LEAVE, ARRIVE, true)
  mark(backward, b, ARRIVE, LEAVE, false)
  // Only the change bit grows: it absorbs integer placement for the brackets. Ink stays where it was
  // measured, or a line leaving one pixel lends its neighbor the ink of a line arriving next to it.
  // Growth absorbs the half-pixel quantization of each frame's world placement. A pixel's own measured
  // ink always wins over ink lent by a neighbor: a line leaving it next to a line arriving must not
  // read as both.
  const grown = raw.slice(), reach = Math.max(dilation, inkDilation)
  if (reach > 0) for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const f = raw[y * w + x]
    if (!f) continue
    for (let yy = Math.max(0, y - reach); yy <= Math.min(h - 1, y + reach); yy++) for (let xx = Math.max(0, x - reach); xx <= Math.min(w - 1, x + reach); xx++) {
      const near = Math.max(Math.abs(yy - y), Math.abs(xx - x)), target = yy * w + xx
      grown[target] |= (near <= dilation ? CHANGE : 0) | (near <= inkDilation && !(raw[target] & (ARRIVE | LEAVE)) ? f & (ARRIVE | LEAVE) : 0) | (raw[target] & (VALUED | BOILED))
    }
  }
  let count = 0
  for (let i = 0; i < grown.length; i++) count += Number(grown[i] !== 0)
  const indices = new Uint32Array(count), flags = new Uint8Array(count), before = new Uint8Array(count), after = new Uint8Array(count)
  let k = 0
  for (let y = 0; y < h; y++) {
    const ay = y + top
    if (ay < 0 || ay >= atlas.height) continue
    for (let x = 0; x < w; x++) {
      const f = grown[y * w + x], ax = x + left
      if (!f || ax < 0 || ax >= atlas.width) continue
      indices[k] = ay * atlas.width + ax; before[k] = rawBefore[y * w + x]; after[k] = rawAfter[y * w + x]; flags[k++] = f
    }
  }
  return { indices: indices.slice(0, k), flags: flags.slice(0, k), before: before.slice(0, k), after: after.slice(0, k) }
}

/** `erode` trims the filled outline; 0 keeps every antialiased edge pixel, which the carve can then trim against the plate. */
export type SilhouetteOptions = {
  closeRadius?: number; minimumArea?: number; erode?: number
  /** 'both' requires ink to arrive at the last change and leave at the next when both exist; 'either' accepts one. */
  inkRule?: 'either' | 'both'
  /** Drop ink whose value recurs outside the drawing's hold, within this many luma codes; 0 disables. */
  recurrence?: number
  /** Drop ink whose bracket is a local minority (see `drawingInk`); radius 0 disables. */
  consistency?: BracketConsistency
  /** Ink components under this many pixels are dropped before closing. */
  minimumInk?: number
  /** Surviving ink spreads this many pixels to absorb half-pixel placement quantization. */
  spread?: number
  /**
   * Leaving ink whose value is the scenery: 'never' (default) keeps it, 'recurring' rejects it when the value
   * also recurs across a different stretch of time, 'known' when the pixel never changed before the frame or
   * its last change revealed the scenery (the value shown now is scenery either way), 'always' whenever it
   * did not boil. A drawing that stood still from the first frame is its own median, so the rejections can
   * cost its outline; on market-pan 'recurring' removes scenery about to be covered but splits a mostly
   * static character off its group.
   */
  sceneryLeaves?: 'never' | 'recurring' | 'known' | 'always'
  /**
   * Leaving ink whose value is the scenery and that did not boil is dropped when its change is at least
   * this many frames away (0 disables). A drawing on twos or threes leaves within a few frames; scenery an
   * effect sweeps over late in the shot would otherwise be ink for every frame before it.
   */
  leaveHorizon?: number
  /**
   * With the frame's own luma, held ink must show the value its bracket measured, within this many codes
   * of the range of its 3x3 neighborhood:
   * a pixel that fades in below the change threshold and then vanishes has one change, and its value
   * just before it is not the value of the frames long before.
   */
  holdTolerance?: number
  /**
   * A change of at most this many luma codes at the pixel's last or next change makes it the drawing's (0
   * disables): a redraw re-renders a drawing's flat shading a few codes off, which is no ink, yet only
   * something being redrawn changes at all. A drawing that stands over half the shot is its pixels' median,
   * so its interior is otherwise lost to the scenery test.
   */
  quietChanges?: number
}

/**
 * Pixels of one frame that belong to a drawing held at that frame. A pixel is ink of the held drawing
 * when ink arrived at its last change before the frame, or leaves at its next change after it. Ink is
 * closed, enclosed holes are filled and small components dropped. Background vacated or about to be
 * covered keeps the other ink sign and stays outside; artwork that never changes is never a drawing.
 */
export type DrawingSilhouette = {
  width: number; height: number; frame: number
  /** 1 inside a silhouette. */
  mask: Uint8Array
  /** Bit ARRIVE: ink from the entry change; bit LEAVE: ink from the exit change. */
  ink: Uint8Array
  components: { area: number; box: Box }[]
}

/**
 * Ink of the drawing held at `frame`. With `recurrence` > 0, ink is dropped where the pixel's current
 * value (luma) also appears before its previous change or after its next one, within that many codes:
 * scenery that a drawing covers and uncovers shows the same value again, a drawing's boiling line does
 * not. Background line art about to be covered by a light drawing carries a drawing's ink signature
 * otherwise.
 */
export type BracketConsistency = { radius: number; fraction: number }

/**
 * `consistency` keeps an ink pixel only where its bracket (last change, next change) holds at least
 * `fraction` of the ink of the dominant bracket within `radius`: every line of one drawing changes at the
 * same redraws, while scenery revealed or about to be covered next to it has a bracket of its own.
 */
export function drawingInk(evidence: DrawingEvidence, frame: number, rule: 'either' | 'both' = 'either', recurrence = 0, consistency?: BracketConsistency, spread = 1, sceneryLeaves: 'never' | 'recurring' | 'known' | 'always' = 'recurring', leaveHorizon = 0,
  hold?: { luma: Uint8Array; tolerance: number }, quietChanges = 0): Uint8Array {
  const range = hold && lumaRange(hold.luma, evidence.camera.width, evidence.camera.height)
  const { camera, atlas, pairs } = evidence, { width, height } = camera, size = width * height
  if (!Number.isInteger(frame) || frame < 0 || frame > pairs.length) throw new RangeError('Frame is outside the evidence')
  const offset = frameOffset(camera, atlas, frame)
  const last = new Uint8Array(size), next = new Uint8Array(size)
  const lastPair = new Int16Array(size).fill(-1), nextPair = new Int16Array(size).fill(-1), current = new Int16Array(size).fill(-1)
  const arrivedValue = new Int16Array(size).fill(-1), leavingValue = new Int16Array(size).fill(-1), lastBefore = new Int16Array(size).fill(-1), nextAfter = new Int16Array(size).fill(-1)
  const visit = (pair: number, each: (p: number, i: number) => void) => {
    const { indices } = pairs[pair]
    for (let i = 0; i < indices.length; i++) {
      const index = indices[i], ay = Math.floor(index / atlas.width), x = index - ay * atlas.width - offset.x, y = ay - offset.y
      if (x >= 0 && y >= 0 && x < width && y < height) each(y * width + x, i)
    }
  }
  for (let pair = 0; pair < frame; pair++) visit(pair, (p, i) => {
    const f = pairs[pair].flags[i]
    last[p] = f; lastPair[p] = pair
    if (f & VALUED && pairs[pair].after) current[p] = pairs[pair].after![i]
    arrivedValue[p] = f & VALUED && pairs[pair].after ? pairs[pair].after![i] : -1
    lastBefore[p] = f & VALUED && pairs[pair].before ? pairs[pair].before![i] : -1
  })
  for (let pair = pairs.length - 1; pair >= frame; pair--) visit(pair, (p, i) => {
    const f = pairs[pair].flags[i]
    next[p] = f; nextPair[p] = pair
    leavingValue[p] = f & VALUED && pairs[pair].before ? pairs[pair].before![i] : -1
    nextAfter[p] = f & VALUED && pairs[pair].after ? pairs[pair].after![i] : -1
  })
  const ink = new Uint8Array(size)
  for (let p = 0; p < size; p++) {
    // Ink that did not merely boil and whose value is the pixel's scenery was revealed or is about to be covered.
    const scenic = !(next[p] & BOILED) && next[p] & BEFORE_SCENERY, distant = leaveHorizon > 0 && nextPair[p] - frame + 1 >= leaveHorizon
    const revealed = !(last[p] & BOILED) && last[p] & AFTER_SCENERY, settled = lastPair[p] < 0 || !!revealed
    const covered = scenic && (sceneryLeaves === 'always' || (sceneryLeaves === 'known' && settled) || distant)
    // The frame must still show what the bracket measured, or the pixel changed without an event.
    const within = (value: number) => value < 0 || (value >= range!.lo[p] - hold!.tolerance && value <= range!.hi[p] + hold!.tolerance)
    const heldIn = !hold || within(arrivedValue[p]), heldOut = !hold || within(leavingValue[p])
    const arrived = revealed || !heldIn ? 0 : last[p] & ARRIVE, leaves = covered || !heldOut ? 0 : next[p] & LEAVE
    ink[p] = rule === 'both' && last[p] & CHANGE && next[p] & CHANGE ? (arrived && leaves ? arrived | leaves : 0) : arrived | leaves
    if (quietChanges > 0) {
      const quietIn = arrivedValue[p] >= 0 && lastBefore[p] >= 0 && Math.abs(arrivedValue[p] - lastBefore[p]) <= quietChanges && heldIn
      const quietOut = leavingValue[p] >= 0 && nextAfter[p] >= 0 && Math.abs(leavingValue[p] - nextAfter[p]) <= quietChanges && heldOut
      if (quietIn || quietOut) ink[p] |= QUIET
    }
  }
  if (consistency && consistency.radius > 0) {
    const code = new Int32Array(size).fill(-1), counts = new Map<number, number>()
    for (let p = 0; p < size; p++) if (ink[p]) {
      const c = (lastPair[p] + 1) * 4096 + nextPair[p] + 1
      code[p] = c; counts.set(c, (counts.get(c) ?? 0) + 1)
    }
    const frequent = [...counts].filter(([, n]) => n >= 50).sort((a, b) => b[1] - a[1]).slice(0, 64).map(([c]) => c)
    const own = new Float32Array(size), best = new Float32Array(size), side = consistency.radius * 2 + 1
    for (const c of frequent) {
      const map = new Float32Array(size)
      for (let p = 0; p < size; p++) map[p] = code[p] === c ? 1 : 0
      using source = matFromArray(height, width, CV_32FC1, map), density = new Mat()
      blur(source, density, { width: side, height: side })
      const d = density.data32F
      for (let p = 0; p < size; p++) { if (d[p] > best[p]) best[p] = d[p]; if (code[p] === c) own[p] = d[p] }
    }
    for (let p = 0; p < size; p++) if (ink[p] && own[p] < consistency.fraction * best[p]) ink[p] = 0
  }
  // Leaving ink on scenery that will be covered: the value is the scenery, did not boil, and recurs across
  // a different stretch of time. A drawing that stood still from the first frame does not bring its old
  // value back after its first redraw, so it keeps its outline.
  const recurring = sceneryLeaves === 'recurring', suspect = new Uint8Array(size)
  if (recurring) for (let p = 0; p < size; p++) suspect[p] = Number(!!(ink[p] & LEAVE) && !(next[p] & BOILED) && !!(next[p] & BEFORE_SCENERY))
  if (recurrence > 0 || recurring) {
    // With no earlier change the current value is the one just before the next change.
    for (let pair = frame; pair < pairs.length; pair++) visit(pair, (p, i) => {
      if (current[p] < 0 && nextPair[p] === pair && pairs[pair].flags[i] & VALUED && pairs[pair].before) current[p] = pairs[pair].before![i]
    })
    const recurs = new Uint8Array(size)
    for (let pair = 0; pair < pairs.length; pair++) {
      const { flags, before, after } = pairs[pair]
      if (!before || !after) continue
      visit(pair, (p, i) => {
        if (!ink[p] || current[p] < 0 || !(flags[i] & VALUED)) return
        const tolerance = Math.max(recurrence, suspect[p] ? 10 : 0)
        if (!tolerance) return
        const earlier = lastPair[p] >= 0 ? pair < lastPair[p] : false, later = nextPair[p] >= 0 ? pair > nextPair[p] : false
        if (earlier && Math.abs(before[i] - current[p]) <= tolerance) recurs[p] = 1
        if (later && Math.abs(after[i] - current[p]) <= tolerance) recurs[p] = 1
      })
    }
    for (let p = 0; p < size; p++) {
      if (recurrence > 0 && recurs[p]) ink[p] = 0
      else if (suspect[p] && recurs[p]) ink[p] &= ~LEAVE
    }
  }
  // Each frame's world placement is quantized to half a pixel, so a pixel may see its neighbor's event.
  // Surviving ink spreads one pixel to cover it; rejected ink is gone before it can spread.
  if (spread > 0) {
    const grown = ink.slice()
    for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
      const f = ink[y * width + x]
      if (!f) continue
      for (let yy = Math.max(0, y - spread); yy <= Math.min(height - 1, y + spread); yy++)
        for (let xx = Math.max(0, x - spread); xx <= Math.min(width - 1, x + spread); xx++) if (!ink[yy * width + xx]) grown[yy * width + xx] |= f
    }
    return grown
  }
  return ink
}

/** Per pixel the least and greatest luma of its 3x3 neighborhood: a held line keeps its value within a pixel as the sampling phase moves. */
function lumaRange(luma: Uint8Array, width: number, height: number): { lo: Uint8Array; hi: Uint8Array } {
  using source = matFromArray(height, width, CV_8UC1, luma), low = new Mat(), high = new Mat(), kernel = getStructuringElement(MORPH_RECT, { width: 3, height: 3 })
  erode(source, low, kernel); dilate(source, high, kernel)
  return { lo: low.data.slice(), hi: high.data.slice() }
}

export function fillEnclosed(mask: Uint8Array, width: number, height: number): Uint8Array {
  const inverse = new Uint8Array(mask.length)
  for (let p = 0; p < mask.length; p++) inverse[p] = mask[p] ? 0 : 255
  using source = matFromArray(height, width, CV_8UC1, inverse), labels = new Mat(), stats = new Mat(), centroids = new Mat()
  const count = connectedComponentsWithStats(source, labels, stats, centroids, 4)
  const touches = new Uint8Array(count), s = stats.data32S, columns = stats.cols
  for (let label = 1; label < count; label++) {
    const left = s[label * columns + CC_STAT_LEFT], top = s[label * columns + CC_STAT_TOP]
    const right = left + s[label * columns + CC_STAT_WIDTH], bottom = top + s[label * columns + CC_STAT_HEIGHT]
    touches[label] = Number(left === 0 || top === 0 || right === width || bottom === height)
  }
  const out = mask.slice(), l = labels.data32S
  for (let p = 0; p < out.length; p++) if (!out[p] && !touches[l[p]]) out[p] = 1
  return out
}

export function drawingSilhouette(evidence: DrawingEvidence, frame: number, options: SilhouetteOptions = {}, luma?: Uint8Array): DrawingSilhouette {
  const closeRadius = options.closeRadius ?? 6, minimumArea = options.minimumArea ?? 800
  if (!Number.isInteger(closeRadius) || closeRadius < 0 || closeRadius > 32 || !Number.isInteger(minimumArea) || minimumArea < 1
    || !Number.isInteger(options.erode ?? 0) || (options.erode ?? 0) < 0 || (options.erode ?? 0) > 8) throw new RangeError('Invalid silhouette options')
  const { width, height } = evidence.camera
  const ink = drawingInk(evidence, frame, options.inkRule, options.recurrence ?? 0, options.consistency ?? { radius: 0, fraction: .3 }, options.spread ?? 1, options.sceneryLeaves ?? 'never', options.leaveHorizon ?? 0,
    luma && { luma, tolerance: options.holdTolerance ?? 12 }, options.quietChanges ?? 0)
  const binary = new Uint8Array(ink.length)
  for (let p = 0; p < ink.length; p++) binary[p] = ink[p] ? 255 : 0
  const minimumInk = options.minimumInk ?? 0
  if (minimumInk > 1) {
    using strokes = matFromArray(height, width, CV_8UC1, binary), labels = new Mat(), stats = new Mat(), centroids = new Mat()
    const count = connectedComponentsWithStats(strokes, labels, stats, centroids, 8), l = labels.data32S, small = new Uint8Array(count)
    for (let label = 1; label < count; label++) small[label] = Number(stats.data32S[label * stats.cols + CC_STAT_AREA] < minimumInk)
    for (let p = 0; p < binary.length; p++) if (small[l[p]]) { binary[p] = 0; ink[p] = 0 }
  }
  using source = matFromArray(height, width, CV_8UC1, binary), closed = new Mat()
  if (closeRadius > 0) {
    using kernel = getStructuringElement(MORPH_ELLIPSE, { width: closeRadius * 2 + 1, height: closeRadius * 2 + 1 })
    morphologyEx(source, closed, MORPH_CLOSE, kernel)
  } else source.copyTo(closed)
  const filled = fillEnclosed(closed.data.map(v => Number(v !== 0)), width, height)
  using solid = matFromArray(height, width, CV_8UC1, filled), labels = new Mat(), stats = new Mat(), centroids = new Mat()
  const shrink = options.erode ?? 0
  if (shrink > 0) {
    using kernel = getStructuringElement(MORPH_ELLIPSE, { width: shrink * 2 + 1, height: shrink * 2 + 1 })
    erode(solid, solid, kernel)
  }
  const count = connectedComponentsWithStats(solid, labels, stats, centroids, 8)
  const keep = new Int32Array(count).fill(-1), components: DrawingSilhouette['components'] = [], s = stats.data32S, columns = stats.cols
  for (let label = 1; label < count; label++) {
    const area = s[label * columns + CC_STAT_AREA]
    if (area < minimumArea) continue
    keep[label] = components.length
    components.push({ area, box: [s[label * columns + CC_STAT_LEFT], s[label * columns + CC_STAT_TOP], s[label * columns + CC_STAT_WIDTH], s[label * columns + CC_STAT_HEIGHT]] })
  }
  const mask = new Uint8Array(width * height), l = labels.data32S
  for (let p = 0; p < mask.length; p++) mask[p] = Number(keep[l[p]] >= 0)
  // A pixel another rigid layer explains on both sides of the frame belongs to that layer, not a drawing.
  const forward = evidence.others?.[frame], backward = frame > 0 ? evidence.othersBackward?.[frame - 1] : undefined
  if (forward || backward) for (let p = 0; p < mask.length; p++) {
    const bit = 128 >> (p & 7), f = forward ? forward[p >> 3] & bit : 1, b = backward ? backward[p >> 3] & bit : 1
    if (f && b) mask[p] = 0
  }
  return { width, height, frame, mask, ink, components }
}
