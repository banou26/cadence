/// <reference types="node" />
import { existsSync, readFileSync } from 'node:fs'
import { join } from 'node:path'

import { parse } from '../harness/record.ts'

// The golden cases of moved shots (tools/record.py case) in $CADENCE_GOLDEN/cases/<set>/<shot>/, for the node tests.
// Without $CADENCE_GOLDEN the tests that need them are skipped, and say so.

export const GOLDEN = process.env.CADENCE_GOLDEN ?? ''

/** The 15 golden shots by set, with the run's shot numbers (ep: run 1877, ys: run 1880, both at 2d1ec49; wi: run 1874,
 * Wistoria 826, the case the border repair of 72d69fd was made for: a flash next door left a line along the moved band). */
export const SHOTS: [string, number][] = [
  ['ep', 40], ['ep', 44], ['ep', 45], ['ep', 204], ['ep', 226], ['ep', 246], ['ep', 342], ['ep', 491],
  ['ys', 154], ['ys', 156], ['ys', 157], ['ys', 785], ['ys', 873], ['ys', 73], ['wi', 826],
]

/** Four attempts with measured edge failures, by run and shot in the saved readings. */
export const EDGE_SHOTS: [string, number, string][] = [
  ['tg-own', 390, '1904-390'], ['wi-own', 0, '1903-0'], ['lh-own', 504, '1899-504'], ['yn-own', 68, '1902-68'],
]
/** The same 15 shots rendered with thin strips kept, plus the four edge cases. */
export const OWN_SHOTS: [string, number][] = [
  ...SHOTS.map(([set, n]): [string, number] => [`${set}-own`, n]),
  ...EDGE_SHOTS.map(([set, n]): [string, number] => [set, n]),
]

export type Axis = { d: number, base: number, frac: number, whole: boolean }
export type Output = {
  k: number, t: number, thex: string, n: number, other: number | null, r: number[], translation: boolean, x?: Axis, y?: Axis
  own?: number, bare?: [number, number, number]
  /** the frames refused somewhere on the border (since the border repair) */
  fill: [number, number][], refused?: number[], missing: number, unfilled: number, bad: number, ghost: number, fits: number, changed: number
  far: number, guarded: number, u16: string, codes: string
}
export type Case = {
  set: string, shot: number, frames: [number, number], count: number, tau: number, tauhex: string, zoom: boolean
  fill?: 'own' | 'neighbour'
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

export const recordOf = (set: string) => parse(readFileSync(join(import.meta.dirname, 'golden', `record-${set}.json`), 'utf8'))
/** What the reference decided on seven episodes, with the readings of its 283 attempts. */
export const films = () => ['ep', 'lh', 'rz', 'tg', 'wi', 'yn', 'ys'].map((set) => recordOf(`${set}-readings`))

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
