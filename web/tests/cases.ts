/// <reference types="node" />
import { existsSync, readFileSync } from 'node:fs'
import { join } from 'node:path'

// The golden cases of moved shots (tools/record.py case) in $CADENCE_GOLDEN/cases/<set>/<shot>/, for the node tests.
// Without $CADENCE_GOLDEN the tests that need them are skipped, and say so.

export const GOLDEN = process.env.CADENCE_GOLDEN ?? ''

/** The 15 golden shots by set, with the run's shot numbers (ep: run 1877, ys: run 1880, both at 2d1ec49; wi: run 1874,
 * Wistoria 826, the case the border repair of 72d69fd was made for: a flash next door left a line along the moved band). */
export const SHOTS: [string, number][] = [
  ['ep', 40], ['ep', 44], ['ep', 45], ['ep', 204], ['ep', 226], ['ep', 246], ['ep', 342], ['ep', 491],
  ['ys', 154], ['ys', 156], ['ys', 157], ['ys', 785], ['ys', 873], ['ys', 73], ['wi', 826],
]

export type Axis = { d: number, base: number, frac: number, whole: boolean }
export type Output = {
  k: number, t: number, thex: string, n: number, other: number | null, r: number[], translation: boolean, x?: Axis, y?: Axis
  /** the frames refused somewhere on the border (since the border repair) */
  fill: [number, number][], refused?: number[], missing: number, unfilled: number, bad: number, ghost: number, fits: number, changed: number
  far: number, guarded: number, u16: string, codes: string
}
export type Case = {
  set: string, shot: number, frames: [number, number], count: number, tau: number, tauhex: string, zoom: boolean
  stored: number[], floats: number[], readings: number[], outputs: Output[]
  record: { frames: [number, number], first: number, outputs: number, moved: { tau: number, lead: number, tracks: { model: string, support: number, matrices?: number[] }[] } }
}

export const folderOf = (set: string, shot: number) => join(GOLDEN, 'cases', set, String(shot))
export const haveCase = (set: string, shot: number) => GOLDEN !== '' && existsSync(join(folderOf(set, shot), 'case.json'))
export const caseOf = (set: string, shot: number) => JSON.parse(readFileSync(join(folderOf(set, shot), 'case.json'), 'utf8')) as Case
export const f64Of = (set: string, shot: number, name: string) => {
  const b = readFileSync(join(folderOf(set, shot), name))
  return new Float64Array(b.buffer, b.byteOffset, b.byteLength / 8)
}
export const f32Of = (set: string, shot: number, name: string) => {
  const b = readFileSync(join(folderOf(set, shot), name))
  return new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4)
}
export const u8Of = (set: string, shot: number, name: string) => new Uint8Array(readFileSync(join(folderOf(set, shot), name)))

export const recordText = (set: string) => readFileSync(join(import.meta.dirname, 'golden', `record-${set}.json`), 'utf8')

/** a double from Python's float.hex() */
export const fromHex = (h: string) => {
  const m = /^(-?)0x([01])\.([0-9a-f]+)p([+-]\d+)$/.exec(h)
  if (!m) throw new Error(`not a hex double: ${h}`)
  const mant = BigInt(`0x${m[2]}${m[3]}`)
  let exp = Number(m[4]) - 4 * m[3]!.length
  // exact: mant * 2^exp, mant under 2^53
  let x = Number(mant)
  while (exp > 0) { x *= 2; exp-- }
  while (exp < 0) { x /= 2; exp++ }
  return m[1] ? -x : x
}

export const bitsOf = (x: number) => {
  const v = new DataView(new ArrayBuffer(8))
  v.setFloat64(0, x, true)
  return v.getBigUint64(0, true)
}
