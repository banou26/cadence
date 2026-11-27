/** The host's side of the frame source: which luma row a frame's RGBA is read with, and the luma the card makes, made
 * here with the same roundings (rgba.wgsl), for the tests and the checks. */

import { f16bits, f32, H, W } from '../host.ts'

export type Row = [number, number, number]

/** BT.601's luma row and BT.709's. */
export const BT601: Row = [0.299, 0.587, 0.114]
export const BT709: Row = [0.2126, 0.7152, 0.0722]

/** The row a frame's RGBA is read with: the matrix the browser converted it with. Measured in this Chrome (web/NOTES.md,
 * the probe): a hardware frame (format null for HEVC Main 10, NV12 for H.264) is converted with BT.601 whatever its
 * colorSpace says; a software frame (I420) with its own matrix. */
export const rowOf = (format: VideoPixelFormat | null, matrix: VideoMatrixCoefficients | null | undefined): Row =>
  format === 'I420' || format === 'I420A' || format === 'I422' || format === 'I444' ? (matrix === 'bt709' ? BT709 : BT601) : BT601

/** A byte's value c / 255 as the card reads it (one table for every byte). */
export const UNIT = Float32Array.from({ length: 256 }, (_, c) => f32(c / 255))

/** The reference's gain: its 16 bit RGB puts white at 65280 of 65535. */
export const GAIN = f32(65280 / 65535)

/** The half precision bits of pixel i's luma from RGBA bytes, as rgba.wgsl makes them: every product rounded alone, the
 * sums in order, then rounded to half precision, ties to even. */
export const lumaOf = (rgba: Uint8Array, i: number, row: Row) => {
  const r = f32(row[0]), g = f32(row[1]), b = f32(row[2])
  const s = f32(f32(f32(r * UNIT[rgba[4 * i]!]!) + f32(g * UNIT[rgba[4 * i + 1]!]!)) + f32(b * UNIT[rgba[4 * i + 2]!]!))
  return f16bits(f32(GAIN * s))
}

export const FRAME_BYTES = W * H * 4
