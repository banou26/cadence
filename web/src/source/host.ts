/** The host's side of the frame source: which luma row a frame's RGBA is read with, and the luma the card makes, made
 * here with the same roundings (rgba.wgsl), for the tests and the checks. */

import { f16bits, f32, H, W, WHITE } from '../host.ts'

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

let values: Float32Array | undefined
/** The reference's to_float for all 16 bit codes. Torch rounds the reciprocal before the multiply. */
export const units16 = () => values ??= Float32Array.from({ length: 65536 }, (_, n) => n * f32(1 / 65535))

/** Return the native channel multiplier only if it reproduces all 65,536 entries. Zero requests a table lookup. */
export const scale16Of = (table: Float32Array) => {
  if (table.length !== 65536) return 0
  const scale = f32(1 / 65535)
  for (let i = 0; i < table.length; i++) if (!Object.is(table[i], f32(i * scale))) return 0
  return scale
}

/** The reference's gain: its 16 bit RGB puts white at io.WHITE (65283) of 65535. */
export const GAIN = f32(WHITE / 65535)

/** The luma shaders' row for browser RGBA bytes or the reference's 16 bit RGB channels. */
export const lumaParams = (row: Row, native = false) => native
  ? new Float32Array([...BT709.map((w) => f32(w) * f32(1 / 65535)), 1, 0, 1, 0, 0])
  : new Float32Array([...row, GAIN, 0, 0, 0, 0])

/** The half precision bits of pixel i's luma from RGBA bytes, as rgba.wgsl makes them: every product rounded alone, the
 * sums in order, then rounded to half precision, ties to even. */
export const lumaOf = (rgba: Uint8Array, i: number, row: Row) => {
  const r = f32(row[0]), g = f32(row[1]), b = f32(row[2])
  const s = f32(f32(f32(r * UNIT[rgba[4 * i]!]!) + f32(g * UNIT[rgba[4 * i + 1]!]!)) + f32(b * UNIT[rgba[4 * i + 2]!]!))
  return f16bits(f32(GAIN * s))
}

export const FRAME_BYTES = W * H * 4

/** How a delivered frame is put right (spec 5.2): back to Y'CbCr by the matrix the browser converted it with, the
 * planes' offsets added (codes of Y', Cb, Cr), forward by BT.709. Measured in this Chrome (out/agents/render1/spec.md
 * 5.1): a hardware frame is converted with BT.601; a 10 bit hardware frame (format null) is also cut to 8 bits, so its
 * planes sit low by the film's mean of the bits cut; a software frame with its own matrix. Keyed as `rowOf` is. */
export type Repair = { row: Row, offsets: [number, number, number] }

export const repairOf = ({ format, matrix }: { format: VideoPixelFormat | null, matrix: VideoMatrixCoefficients | null | undefined }): Repair => {
  const row = rowOf(format, matrix)
  return { row, offsets: format === null ? [0.40, 0.51, 0.49] : [0, 0, 0] }
}

/** The repair folded in doubles into one 3 x 3 matrix R (rows r, g, b) and one offset o, each then rounded to float32:
 * forward (BT.709) x back (the row's matrix), and forward x (oy / 219, ocb / 224, ocr / 224). */
export const repairMatrix = ({ row, offsets }: Repair) => {
  const [kr, kg, kb] = row
  const back = [[kr, kg, kb], [-kr / (2 * (1 - kb)), -kg / (2 * (1 - kb)), (1 - kb) / (2 * (1 - kb))],
    [(1 - kr) / (2 * (1 - kr)), -kg / (2 * (1 - kr)), -kb / (2 * (1 - kr))]]
  // R' = Y' + 1.5748 Pr, B' = Y' + 1.8556 Pb, G' = (Y' - 0.2126 R' - 0.0722 B') / 0.7152
  const forward = [[1, 0, 1.5748], [1, -0.0722 * 1.8556 / 0.7152, -0.2126 * 1.5748 / 0.7152], [1, 1.8556, 0]]
  const mul = (a: number[][], b: number[][]) => a.map((r) => b[0]!.map((_, j) => r.reduce((s, v, k) => s + v * b[k]![j]!, 0)))
  const m = mul(forward, back)
  const d = [offsets[0] / 219, offsets[1] / 224, offsets[2] / 224]
  const o = forward.map((r) => r.reduce((s, v, k) => s + v * d[k]!, 0))
  return { m: m.map((r) => r.map(f32)), o: o.map(f32) }
}
