/// <reference types="node" />
import type { Track } from '../../src/record/track.ts'

import { existsSync, readdirSync, readFileSync } from 'node:fs'
import { join } from 'node:path'

// The reference's gate of a moved attempt (web/tools/analysis.py gate): case.json (the instants, tau, the tracks'
// briefs, every row of evaluate.made_up stopped and, when the stop fired, unstopped, the scores, the stop row, the
// words, every output's masks, the `_follows`, `_holds` and `dragged` calls), tracks.f64 (every track's matrices in
// order), drag.f32 (every `dragged` call's tiles) and, beside the cases, gate-constants.json (the bounds). Every float
// of a row or score is also under `hex` as Python's float.hex, read back by `fromHex`.

export const GOLDEN = process.env.CADENCE_GOLDEN ?? ''
const folder = (name: string, root: string) => join(root, 'gate', name)
export const gateCases = (root: string): string[] => root && existsSync(join(root, 'gate'))
  ? readdirSync(join(root, 'gate')).filter((n) => existsSync(join(folder(n, root), 'case.json'))).sort()
  : []
export const GATE_CASES: string[] = gateCases(GOLDEN)

/** One instant strictly between source frames, as evaluate.made_up rows it (ev:601-605), with `hex` for its floats. */
export type GateRow = {
  't': number, 'made up': number, 'moved': number, 'repetition': number, 'blob': number, 'ghost': number,
  'ghost blob': number, 'stuck': number, 'stuck blob': number, 'torn blob': number, 'torn twice': number,
  'carried blob': number, 'carried lasting': number, 'border blob': number, 'held back': number,
  'held back twice': number, 'hex': Record<string, string>,
}
export const ROW_KEYS = ['t', 'made up', 'moved', 'repetition', 'blob', 'ghost', 'ghost blob', 'stuck', 'stuck blob',
  'torn blob', 'torn twice', 'carried blob', 'carried lasting', 'border blob', 'held back', 'held back twice'] as const

/** evaluate.made_up's scores without its rows (`worst`, `controls` as the reference returns them). */
export type GateScores = Record<string, unknown> & {
  'noise': number, 'made up': number, 'moved': number, 'dragged': number, 'judged': number, 'blob': number,
  'stuck blob': number, 'torn blob': number, 'torn twice': number, 'carried lasting': number, 'border blob': number,
  'hex': Record<string, string | string[]>,
}

/** A mask as count and SHA-256 of its bool H x W bytes, row major. */
export type Mask = [number, string]
export type GateOutput = {
  t: number, masks: Record<string, Mask>, shares: string[], patches: number[], drag: [number, number],
}
export type GateCase = {
  commit: string, run: string, shot: number, frames: [number, number], count: number, size: [number, number],
  'instants': number[], 'instants hex': string[], 'tau': number, 'tau hex': string,
  tracks: { model: string, support: number, moves: boolean, brief: Record<string, number | string> }[],
  lead: number | null,
  rows: GateRow[], scores: GateScores, stop: number | null,
  unstopped: { rows: GateRow[], scores: GateScores, problem: string | null } | null,
  drag: [number, number][],
  problem: string | null, reason: string | null, why: string[], mode: 'moved' | 'repeat',
  'run record': { mode: string, why: string[], 'made up'?: number, 'moved'?: number },
  outputs: GateOutput[],
  follows: { n: number, tracks: Record<string, { strict?: Mask, may?: Mask, lone: Mask }> }[],
  holds: { n: number, others: number, mask: Mask }[],
  drags: { output: number, dragged: number, judged: number, tiles: number, offset: number }[],
  'stopped outputs': number,
  masks: { outputs: number[], order: string[], bytes: number } | null,
  checks: Record<string, boolean | null>,
}
export type GateConstants = Record<'BLOB' | 'TORN' | 'TORN_ONCE' | 'CARRIED' | 'DRAGGED' | 'JUDGED' | 'WHOLE' | 'SLOW'
  | 'BORDER' | 'IDENTITY' | 'PERSIST' | 'WINDOW' | 'REACH' | 'CARRY' | 'NEAR' | 'ALONE' | 'TILE' | 'PEAKS' | 'PEAK'
  | 'TEXTURED', number> & { commit: string, tile: string[], shares: string[], patches: string[] }

/** A double from Python's float.hex ('0x1.8p+3', '-0x0.0p+0', '0x0.0000000000001p-1022', 'inf', 'nan'), exactly. */
export const fromHex = (s: string): number => {
  if (/^-?inf$/.test(s)) return s.startsWith('-') ? -Infinity : Infinity
  if (s === 'nan') return Number.NaN
  const m = /^(-?)0x([01])\.([0-9a-f]+)p([+-]\d+)$/.exec(s)
  if (!m) throw new Error(`not a float.hex: ${s}`)
  // 1 + 52 bits at most, so the mantissa is exact as a double and the scale by a power of two too
  const v = Number(BigInt(`0x${m[2]}${m[3]}`)) * 2 ** (Number(m[4]) - 4 * m[3]!.length)
  return m[1] ? -v : v
}

/** The row with every float taken from its hex. */
export const exactRow = (r: GateRow): GateRow =>
  ({ ...r, ...Object.fromEntries(Object.entries(r.hex).map(([k, h]) => [k, fromHex(h)])) })

export const caseOf = (name: string, root = GOLDEN) =>
  JSON.parse(readFileSync(join(folder(name, root), 'case.json'), 'utf8')) as GateCase
export const constantsOf = (root = GOLDEN) =>
  JSON.parse(readFileSync(join(root, 'gate-constants.json'), 'utf8')) as GateConstants
export const tracksOfCase = (name: string, c: GateCase, root = GOLDEN): Track[] => {
  const b = readFileSync(join(folder(name, root), 'tracks.f64'))
  // a short file would give a shorter last track without a word (subarray clamps)
  if (b.byteLength !== 72 * c.count * c.tracks.length) throw new Error(`${name}: tracks.f64 holds ${b.byteLength} bytes, not ${c.tracks.length} tracks of ${c.count} matrices`)
  const f64 = new Float64Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength))
  return c.tracks.map((t, i) => ({
    model: t.model as Track['model'], support: t.support, size: c.size, frames: c.count,
    matrices: f64.subarray(9 * c.count * i, 9 * c.count * (i + 1)),
  }))
}
/** One `dragged` call's tiles: 20 float32 a tile, in the order of gate-constants.json's `tile`. */
export const tilesOf = (name: string, d: GateCase['drags'][number], root = GOLDEN): Float32Array => {
  const b = readFileSync(join(folder(name, root), 'drag.f32'))
  return new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)).subarray(d.offset, d.offset + 20 * d.tiles)
}
/** The rows the reference judged with no stop: the unstopped ones when the stop fired, else the rows. */
export const fullRows = (c: GateCase): GateRow[] => c.unstopped?.rows ?? c.rows
/** The reference's words: the patch or score that ruled the attempt out (`problem`), `_attempt`'s reason, choose's `why`. */
export const wordsOf = (c: GateCase) => ({ problem: c.problem, reason: c.reason, why: c.why })
