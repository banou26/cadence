import { ALONE, REACH } from '../../src/gate/follows.ts'
import { NEAR32 } from '../../src/render/host.ts'
import { axisOf, taps } from '../../src/record/track.ts'

// (slice 6, step 5) A model of evaluate._follows (ev:325-347) and evaluate.stuck (ev:350-394, without `still`) in plain
// JavaScript, written from the reference line by line, for src/wgsl/gate.wgsl to be read against and for the made-up
// card case's answer. Masks are one byte a pixel, row major, w x h. The follows of frames moved by whole pixels only:
// there grid_sample reads each pixel at its own place, so a range is the 3 x 3 around it (the card's positions are
// float32 a hair off a whole pixel, which moves no comparison of the made-up case, whose values are 0 and 1).

export type Mask = Uint8Array

/** layers.dilate(mask, r): a pixel set where any pixel of the (2r + 1) square around it is, the part past the frame
 * adding nothing (max_pool2d pads with -inf). */
export const dilate = (m: Mask, w: number, h: number, r = ALONE): Mask => {
  const rows = new Uint8Array(w * h), out = new Uint8Array(w * h)
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let v = 0
      for (let d = -r; d <= r && !v; d++) if (x + d >= 0 && x + d < w) v = m[y * w + x + d]!
      rows[y * w + x] = v
    }
  }
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let v = 0
      for (let d = -r; d <= r && !v; d++) if (y + d >= 0 && y + d < h) v = rows[(y + d) * w + x]!
      out[y * w + x] = v
    }
  }
  return out
}

/** A gray frame (w x h floats; the card's three channels are equal in the made-up case). */
export type Frame = { w: number, h: number, v: Float64Array }
const at = (f: Frame, x: number, y: number) => f.v[Math.min(f.h - 1, Math.max(0, y)) * f.w + Math.min(f.w - 1, Math.max(0, x))]!
/** interval_residual of value `a` against frame b's 3 x 3 around (x, y) (pixels inside it only). */
const residual = (a: number, b: Frame, x: number, y: number) => {
  let lo = Infinity, hi = -Infinity
  for (let dy = -1; dy <= 1; dy++) {
    for (let dx = -1; dx <= 1; dx++) {
      const px = x + dx, py = y + dy
      if (px < 0 || px >= b.w || py < 0 || py >= b.h) continue
      lo = Math.min(lo, b.v[py * b.w + px]!)
      hi = Math.max(hi, b.v[py * b.w + px]!)
    }
  }
  return Math.max(lo - a, 0) + Math.max(a - hi, 0)
}

export type Follows = { strict?: Mask, may?: Mask, lone: Mask, held: Mask }

/** `_follows` of frame n for one moving track whose step to each neighbour m is the whole-pixel shift `steps[m]` (a
 * pixel of frame n at (x, y) lies at (x + dx, y + dy) in frame m). Strict and may only inside the shot (ev:347). */
export const followsOf = (frames: Frame[], n: number, steps: Record<number, [number, number]>, tau: number): Follows => {
  const a = frames[n]!, { w, h } = a, size = w * h
  let out: Mask | undefined, may: Mask | undefined
  const one = new Uint8Array(size), deny = new Uint8Array(size), held = new Uint8Array(size)
  for (const m of [n - 1, n + 1]) {
    if (m < 0 || m >= frames.length) continue
    const b = frames[m]!, [dx, dy] = steps[m]!
    const sure = new Uint8Array(size), hit = new Uint8Array(size)
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const i = y * w + x, v = a.v[i]!
        const here = residual(v, b, x, y)
        const sx = x + dx, sy = y + dy
        const valid = sx >= 0 && sx < w && sy >= 0 && sy < h
        const there = residual(v, b, Math.min(w - 1, Math.max(0, sx)), Math.min(h - 1, Math.max(0, sy)))
        const tells = valid && Math.abs(at(b, sx, sy) - b.v[i]!) > 2 * tau
        const s = here > tau && there <= tau && tells
        sure[i] = s ? 1 : 0
        hit[i] = here > tau && (s || !valid) ? 1 : 0
        if (s) one[i] = 1
        if (tells && !s) deny[i] = 1
        if (tells && here <= tau && there > tau) held[i] = 1
      }
    }
    out = out ? out.map((x, i) => x & sure[i]!) : sure
    may = may ? may.map((x, i) => x & hit[i]!) : hit
  }
  const near = dilate(held, w, h)
  const lone = one.map((x, i) => x & (deny[i]! ^ 1) & (near[i]! ^ 1))
  return 0 < n && n < frames.length - 1 ? { strict: out!, may: may!, lone, held } : { lone, held }
}

/** What evaluate.stuck reads of an output, per pixel: `near` (the judged image within tau of frame n's pixel), and per
 * moving track (the reference's index) `far` (moved REACH px or more), `shows` (inside frame n, render.shows), `over`
 * (frame n moved by the track changes the pixel over 2 tau) and `past` (over NEAR). */
export type StuckIn = { near: Mask, tracks: Record<number, { far: Mask, shows: Mask, over: Mask, past: Mask }> }

/** evaluate.stuck's `found` (ev:372-388) as written: over the tracks of `moving` (with `lone`, the lone masks of every
 * moving track; else the strict ones, which a frame at the shot's ends has none of), the pixels claimed and kept. */
const found = (s: StuckIn, moving: Record<number, Mask>, may: Record<number, Mask> | undefined, lone: boolean): Mask => {
  const out = Uint8Array.from(s.near), claimed = new Uint8Array(out.length)
  for (const [k, mask] of Object.entries(moving)) {
    const t = s.tracks[Number(k)]!
    for (let i = 0; i < out.length; i++) {
      claimed[i] = claimed[i]! | mask[i]!
      if (lone) out[i] = out[i]! & t.far[i]! & t.shows[i]! & t.past[i]!
      else out[i] = out[i]! & (((may ?? moving)[Number(k)]![i]! ^ 1) | (t.far[i]! & t.over[i]!))
    }
  }
  return out.map((x, i) => x & claimed[i]!)
}

/** `fixed` and `torn` of an output (ev:585-586) from its frame's follows by track. */
export const stuckOf = (s: StuckIn, follows: Record<number, Follows>) => {
  const strict: Record<number, Mask> = {}, may: Record<number, Mask> = {}, lone: Record<number, Mask> = {}
  for (const [k, f] of Object.entries(follows)) {
    if (f.strict) strict[Number(k)] = f.strict
    if (f.may) may[Number(k)] = f.may
    lone[Number(k)] = f.lone
  }
  return { stuck: found(s, strict, may, false), torn: found(s, lone, undefined, true) }
}

/** Frame f moved by a translation reading (dx, dy): pixel (x, y) reads f at (x + dx, y + dy) as geometry.warp does, 8
 * Lanczos taps an axis (track.ts `taps`, offsets -3 to 4 from the whole part), the edge repeated, in doubles. */
export const movedBy = (f: Frame, dx: number, dy: number): Float64Array => {
  const { w, h } = f
  const along = (src: Float64Array, d: number, n: number, at: (i: number, j: number) => number, len: number) => {
    const { base, frac, whole } = axisOf(d)
    const wt = taps(frac)
    const out = new Float64Array(src.length)
    for (let j = 0; j < n; j++) {
      for (let i = 0; i < len; i++) {
        let s = 0
        if (whole) s = src[at(Math.min(len - 1, Math.max(0, i + base)), j)]!
        else for (let o = -3; o <= 4; o++) s += wt[o + 3]! * src[at(Math.min(len - 1, Math.max(0, i + base + o)), j)]!
        out[at(i, j)] = s
      }
    }
    return out
  }
  const rows = along(f.v, dx, h, (x, y) => y * w + x, w)
  return along(rows, dy, w, (y, x) => y * w + x, h)
}

/** evaluate.stuck's inputs of an output whose moving tracks are translations, at its instant: `readings` each moving
 * track's (dx, dy) from frame n (the reference's index), `lead` the lead's index. `near` (ev:373) on the image the gate
 * judges: where the lead shows the pixel, frame n moved by the lead and clamped (render.at); off it, where `held` (the
 * pixels made up or ghosts, ev:572) frame n's own pixel, so near, and elsewhere the border's fill, which this model does
 * not make: not near. `shows` as render.shows: the position within the outer pixel centres. */
export const stuckInOf = (f: Frame, readings: Record<number, [number, number]>, lead: number, tau: number, held: Set<number>): StuckIn => {
  const { w, h } = f
  const size = w * h
  const showsOf = ([dx, dy]: [number, number]) => Uint8Array.from({ length: size }, (_, i) => {
    const x = i % w + dx, y = Math.floor(i / w) + dy
    return x >= 0 && x <= w - 1 && y >= 0 && y <= h - 1 ? 1 : 0
  })
  const over = (m: Float64Array, by: number) => Uint8Array.from(m, (v, i) => (Math.abs(v - f.v[i]!) > by ? 1 : 0))
  const tracks: StuckIn['tracks'] = {}
  for (const [k, r] of Object.entries(readings)) {
    const m = movedBy(f, r[0], r[1])
    const far = r[0] * r[0] + r[1] * r[1] >= REACH * REACH ? 1 : 0
    tracks[Number(k)] = { far: new Uint8Array(size).fill(far), shows: showsOf(r), over: over(m, 2 * tau), past: over(m, NEAR32) }
  }
  const moved = movedBy(f, readings[lead]![0], readings[lead]![1]), shown = tracks[lead]!.shows
  const near = Uint8Array.from({ length: size }, (_, i) => (shown[i] ? (Math.abs(Math.min(1, Math.max(0, moved[i]!)) - f.v[i]!) <= tau ? 1 : 0) : held.has(i) ? 1 : 0))
  return { near, tracks }
}

/** The follows word of a pixel as gate.wgsl packs it: track s's strict, may, lone (before the dilation: one and not
 * deny) and held at bits 4s to 4s + 3. */
export const packed = (bits: { strict: number, may: number, lone: number, held: number }[]) =>
  bits.reduce((w, b, s) => w | (b.strict << (4 * s)) | (b.may << (4 * s + 1)) | (b.lone << (4 * s + 2)) | (b.held << (4 * s + 3)), 0) >>> 0

/** gate.wgsl's dilation on follows words: the held bits of the 13 x 13 around a pixel OR'd (a row's 13, then a
 * column's 13 row results), then each lone bit kept only where its track's are clear. */
export const dilatedWords = (words: Uint32Array, w: number, h: number) => {
  const HELD = 0x88888888, ONE = 0x44444444
  const rows = new Uint32Array(w * h), out = new Uint32Array(w * h)
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let s = 0
      for (let d = -ALONE; d <= ALONE; d++) if (x + d >= 0 && x + d < w) s |= words[y * w + x + d]! & HELD
      rows[y * w + x] = s >>> 0
    }
  }
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let near = 0
      for (let d = -ALONE; d <= ALONE; d++) if (y + d >= 0 && y + d < h) near |= rows[(y + d) * w + x]!
      const word = words[y * w + x]!
      out[y * w + x] = ((word & ~ONE) | (word & ONE & ~(near >>> 1))) >>> 0
    }
  }
  return out
}

/** (step 6) evaluate.carried (ev:423-433) of an output whose lead reads frame n by the translation (dx, dy): shown
 * (render.shows: the position within the outer pixel centres, widened by 1e-6), moved CARRY px or more (in doubles),
 * held still by frame n's proof (`holds`), and the judged image over NEAR from frame n's pixel (float32, as torch
 * compares). */
export const carriedOf = (f: Frame, judged: Float64Array, holds: Mask, [dx, dy]: [number, number]): Mask => {
  const { w, h } = f
  const far = dx * dx + dy * dy >= 9
  return Uint8Array.from({ length: w * h }, (_, i) => {
    const x = i % w + dx, y = Math.floor(i / w) + dy
    const shown = x >= -1e-6 && x <= w - 1 + 1e-6 && y >= -1e-6 && y <= h - 1 + 1e-6
    return shown && far && holds[i] && Math.abs(judged[i]! - f.v[i]!) > NEAR32 ? 1 : 0
  })
}

/** (step 6) The holds plane of one pixel as holds.wgsl makes it from each present neighbour's evidence (pairBits: 1
 * proven, 2 follows) and told test (ev:407, over tau under every moving track's step): what holds still, proven by a
 * neighbour and following the lead to none (layers._evidence's front with both neighbours proving), told by every one. */
export const holdsOf = (sides: { proven: boolean, follows: boolean, told: boolean }[]) =>
  sides.some((s) => s.proven) && !sides.some((s) => s.follows) && sides.every((s) => s.told)
