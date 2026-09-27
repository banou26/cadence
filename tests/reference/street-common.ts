// Shared readers for the street- scripts: street-busy's cached frames (tests/reference/street-cache.ts) and small
// image writers for pictures. Frames are 1920 x 1080, 100 of them.
import { fileURLToPath } from 'node:url'
import { readFileSync } from 'node:fs'
import { writePreview } from '../../src/io.ts'

export const root = fileURLToPath(new URL('../..', import.meta.url))
export const streetDir = `${root}work/reference/street-busy`
export const W = 1920, H = 1080, N = W * H, FRAMES = 100
export const pictures = '/home/banou/.claude/jobs/db5d2481/tmp/street'

/** Frame t as BGR floats in 8-bit code units (the 16-bit decode divided by 257). */
export const readBgr = (t: number) => {
  const raw = readFileSync(`${streetDir}/cache/f${t}.bgr16`)
  const u16 = new Uint16Array(raw.buffer, raw.byteOffset, raw.byteLength / 2), out = new Float32Array(N * 3)
  for (let i = 0; i < out.length; i++) out[i] = u16[i] / 257
  return out
}

/** Frame t as 8-bit RGBA, as cached. */
export const readRgba = (t: number) => new Uint8Array(readFileSync(`${streetDir}/cache/f${t}.rgba`))

/** Rec. 709 luma of a BGR float frame. */
export const lumaOf = (bgr: Float32Array) => {
  const out = new Float32Array(bgr.length / 3)
  for (let p = 0; p < out.length; p++) out[p] = .0722 * bgr[p * 3] + .7152 * bgr[p * 3 + 1] + .2126 * bgr[p * 3 + 2]
  return out
}

/** Writes an RGB picture (8 bits, 3 channels a pixel, w x h) as PNG; needs initOpenCV first. */
export const writeRgb = async (path: string, w: number, h: number, rgb: Uint8Array) => {
  const bgr = new Uint8Array(w * h * 3)
  for (let p = 0; p < w * h; p++) { bgr[p * 3] = rgb[p * 3 + 2]; bgr[p * 3 + 1] = rgb[p * 3 + 1]; bgr[p * 3 + 2] = rgb[p * 3] }
  await writePreview(path, w, h, bgr)
}

/** The frames a stage works on: ONLY=<t,t,...> or ONLY=<first>-<last>, every frame by default. */
export const frameList = (): number[] => {
  const only = process.env.ONLY
  if (!only) return Array.from({ length: FRAMES }, (_, t) => t)
  if (/^\d+-\d+$/.test(only)) { const [a, b] = only.split('-').map(Number); return Array.from({ length: b - a + 1 }, (_, i) => a + i) }
  return only.split(',').filter(Boolean).map(Number)
}
/**
 * The held pairs (t - 1, t) the interpolation test uses: every pair where the screen change the backdrop's step does not
 * explain stayed small (street-measure.ts holds), spread over the shot. TUNE are the ones knobs may be tuned on (every
 * other one), HELD_OUT the rest; numbers are reported on both and on all.
 */
export const HELD_PAIRS = [2, 5, 8, 12, 14, 18, 20, 24, 26, 32, 35, 38, 41, 44, 47, 50, 54, 56, 59, 62, 66, 68, 71, 75, 83, 87, 90, 96, 99]
export const TUNE = HELD_PAIRS.filter((_, i) => i % 2 === 0), HELD_OUT = HELD_PAIRS.filter((_, i) => i % 2 === 1)
