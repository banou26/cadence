/// <reference types="node" />
import type { Track } from '../../src/record/track.ts'

import { existsSync, readdirSync, readFileSync } from 'node:fs'
import { join } from 'node:path'

// The reference's order of a golden shot (web/tools/analysis.py order): case.json (the tracks' briefs, tau's pairs, the
// frames apart and sampled, every sampled frame's evidence counts, the shares, the order and its reason, the run's own
// record) and tracks.f64 (every track's matrices in order).

export const GOLDEN = process.env.CADENCE_GOLDEN ?? ''
const folder = (name: string) => join(GOLDEN, 'order', name)
export const ORDER_CASES: string[] = GOLDEN && existsSync(join(GOLDEN, 'order'))
  ? readdirSync(join(GOLDEN, 'order')).filter((n) => existsSync(join(folder(n), 'case.json'))).sort()
  : []

export type Pair = { n: number, step: number[], translation: boolean, inside: number, count: number, k: number, low: number }
export type OrderCase = {
  run: string, shot: number, frames: [number, number], n: number, size: [number, number], lead: number | null, tau: number | null,
  tracks: { model: string, support: number, moves: boolean, speed: number | null }[],
  noise: (Pair | { tau: number, track: number })[],
  others: { track: number, apart: number[], picks: number[], share: number, seen: number[] }[],
  picks: { n: number, back: number, front: number | null, thr: number, alone: boolean, count: number, mean: number, sides: { m: number, back: number[], front: number[] }[] }[],
  shares: number[], share: number, near: boolean, order: string[], reason: string, kept: number[],
  run_: never, checks: Record<string, boolean>,
}

export const caseOf = (name: string) => JSON.parse(readFileSync(join(folder(name), 'case.json'), 'utf8')) as OrderCase
export const tracksOfCase = (name: string, c: OrderCase): Track[] => {
  const b = readFileSync(join(folder(name), 'tracks.f64'))
  const f64 = new Float64Array(b.buffer, b.byteOffset, b.byteLength / 8)
  return c.tracks.map((t, i) => ({ model: t.model as Track['model'], support: t.support, size: c.size, frames: c.n, matrices: f64.subarray(9 * c.n * i, 9 * c.n * (i + 1)) }))
}
export const pairsOf = (c: OrderCase) => c.noise.filter((e): e is Pair => 'n' in e)
export const tauOf = (c: OrderCase) => c.noise.find((e): e is { tau: number, track: number } => 'tau' in e)
