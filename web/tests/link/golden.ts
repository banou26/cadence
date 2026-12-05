/// <reference types="node" />
import type { Ask, Ops, LinkPair } from '../../src/link/chains.ts'
import type { Matrix } from '../../src/seeds/host.ts'

import { existsSync, readdirSync, readFileSync } from 'node:fs'
import { join } from 'node:path'

import { f32 } from '../../src/host.ts'
import { REF } from '../../src/link/chains.ts'

// The reference's chains of a golden shot (web/tools/analysis.py link): case.json, arrays.f32 (decisive maps and
// regions by offset in floats), luma.f16 (the linked frames). And the ops of a replay: every measurement answered by
// the reference's own recorded answer, after its inputs are held to the reference's (what the host's logic is tested
// against in node, without a card).

export const GOLDEN = process.env.CADENCE_GOLDEN ?? ''
const folder = (name: string) => join(GOLDEN, 'link', name)
export const CASES: string[] = GOLDEN && existsSync(join(GOLDEN, 'link')) ? readdirSync(join(GOLDEN, 'link')).filter((n) => existsSync(join(folder(n), 'case.json'))).sort() : []

type Vote = { region: number, m: number[], base: number[] | null, vote: number[], sums?: number[], counts?: number[] }
type Explain = { region: number, ms: number[][], values: number[], sums?: number[][], counts?: number[][] }
export type GStep = {
  q: number, step: 1 | -1, sum: number, expected: number[], ones: boolean, nearest: number[], tol: number, wide: number,
  off: Record<string, number>, speeds: { c: number, along: number, across: number, v?: Vote, result?: boolean }[],
  cands: number[], seen: number, v: Vote, back?: number[], explains?: Explain, state: string, region?: number,
}
export type GChain = { states: Record<string, string>, picks: Record<string, number>, regions: Record<string, number> }
export type GFollow = { p0: number, k0: number, used?: boolean, least?: number, steps?: GStep[], ends?: Record<string, { q: number, why: string }>, kept?: boolean, chain?: GChain }
export type GOwned = { q: number, state: string, own: number[], others: number[][], value: number, counts?: [number, number] }
export type Case = {
  commit: string, run: string, shot: number, frames: [number, number], n: number, tau: number, tauhex: string, stepped: boolean,
  stride: number, strict: boolean, linked: number,
  pairs: { a: number, b: number, models: string[], matrices: number[][], supports: number[], counts: number[], decisive: number }[],
  seeds: [number, number, number][], follows: GFollow[], agrees: { i: number, j: number, agree: boolean }[],
  kept: GChain[], merged: GChain[], rigid: { support: number, rigid: boolean, owned: GOwned[] }[],
  carries: { in: number, m: number[], out: number }[], feature: Record<string, unknown>,
}

export const caseOf = (name: string) => JSON.parse(readFileSync(join(folder(name), 'case.json'), 'utf8')) as Case
export const arraysOf = (name: string) => {
  const b = readFileSync(join(folder(name), 'arrays.f32'))
  return new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4)
}
export const pairsOf = (c: Case): LinkPair[] => c.pairs.map((p) => ({ matrices: p.matrices, supports: p.supports }))

const CELLS = 32400
const near = (a: readonly number[], b: readonly number[], tol = 1e-9) => a.length === b.length && a.every((x, i) => Math.abs(x - b[i]!) <= tol * Math.max(1, Math.abs(b[i]!)))

/** The replay's ops over a golden case: regions are offsets into arrays.f32 (or, for one the host made that is not the
 * reference's, a negative id); every input that differs from the reference's is logged in `off`. */
export const replayOf = (c: Case, arrays: Float32Array) => {
  const off: string[] = []
  const made = new Map<number, Float32Array>()
  let fresh = -1
  const cells = (r: number) => (r >= 0 ? arrays.subarray(r, r + CELLS) : made.get(r)!)
  const follows = c.follows.filter((f) => f.steps)
  let fi = -1, si = 0
  const usedCarry = new Set<number>()
  const nan = [NaN, NaN, NaN, NaN]
  const step = () => follows[fi]!.steps![si - 1]!
  const ops: Ops<number> = {
    decisive: (q, k) => c.pairs[q]!.decisive + k * CELLS,
    decisiveSum: (q, k) => {
      // a follow starts here (follow reads its seed's sum once, first)
      fi++
      si = 0
      const f = follows[fi]
      if (!f || f.p0 !== q || f.k0 !== k) off.push(`follow ${fi}: (${q} ${k}) for the reference's (${f?.p0} ${f?.k0})`)
      let s = 0
      for (const v of cells(c.pairs[q]!.decisive + k * CELLS)) s += v
      return s
    },
    carry: (region, m) => {
      const i = c.carries.findIndex((x, j) => !usedCarry.has(j) && x.in === region && near(m, x.m))
      if (i < 0) return fresh--
      usedCarry.add(i)
      return c.carries[i]!.out
    },
    keep: (region, q, k) => {
      const r = cells(region), d = cells(c.pairs[q]!.decisive + k * CELLS)
      const out = Float32Array.from(r, (v, i) => Math.max(f32(v * f32(REF.KEEP)), d[i]!))
      const want = step().region
      if (want !== undefined && cells(want).every((v, i) => v === out[i])) return want
      off.push(`follow ${fi} step ${si - 1}: the kept region is not the reference's`)
      made.set(fresh, out)
      return fresh--
    },
    ask: async (q, region, asks: Ask<number>[]) => {
      const f = follows[fi]!
      const s = f.steps![si]
      if (!s || s.q !== q) {
        // the pass ended on the sliver rule: no step was recorded
        let sum = 0
        for (const v of cells(region)) sum += v
        return { sum, answers: asks.map((a) => a.ms.map(() => nan)) }
      }
      si++
      const tag = `follow ${fi} (${f.p0} ${f.k0}) step ${si - 1} (pair ${q})`
      const [main, speeds] = asks
      if (main!.seen !== s.seen) off.push(`${tag}: the region voted on is not the reference's`)
      if (main!.base !== null) off.push(`${tag}: a base`)
      const answers: number[][][] = [main!.ms.map(() => nan)]
      // the vote: ms[0] the candidate or the trend; with _speeds asked, ms[1] the trend
      const usedVote = s.speeds[0]?.v && !s.speeds[0].result ? 1 : 0
      if (!near(main!.ms[usedVote]!, s.v.m)) off.push(`${tag}: the motion voted is not the reference's`)
      answers[0]![usedVote] = s.v.vote
      if (s.explains) {
        const back = main!.ms.slice(speeds ? 2 : 1)
        if (back.length !== s.explains.ms.length || back.some((m, i) => !near(m, s.explains!.ms[i]!))) off.push(`${tag}: the motions moving back are not the reference's`)
        s.explains.values.forEach((v, i) => { answers[0]![(speeds ? 2 : 1) + i] = [NaN, v, NaN, NaN] })
      }
      if (speeds) {
        const sp = s.speeds[0]
        if (!sp?.v) off.push(`${tag}: _speeds asked where the reference did not vote it`)
        else {
          if (!near(speeds.base as Matrix, sp.v.base!) || !near(speeds.ms[0]!, sp.v.m)) off.push(`${tag}: _speeds' motions`)
          answers.push([sp.v.vote])
        }
      } else if (s.speeds.some((x) => x.v)) off.push(`${tag}: _speeds not asked`)
      return { sum: s.sum, answers }
    },
    owned: async (asks) => {
      const out: [number, number][] = []
      for (const a of asks) {
        const rec = c.rigid.flatMap((r) => r.owned).find((o) => o.q === a.q && near(a.own, o.own) && a.others.length === o.others.length && a.others.every((m, i) => near(m, o.others[i]!)))
        if (!rec?.counts) {
          off.push(`_owned at pair ${a.q}: not the reference's reading`)
          out.push([0, 0])
        } else out.push(rec.counts)
      }
      return out
    },
    settle: async () => undefined,
  }
  return { ops, off, cells }
}

/** A chain as the tool writes it, from the port's. */
export const asG = (ch: { states: Map<number, string>, picks: Map<number, number>, regions: Map<number, number> }): GChain => ({
  states: Object.fromEntries([...ch.states].map(([q, s]) => [String(q), s])),
  picks: Object.fromEntries([...ch.picks].map(([q, k]) => [String(q), k])),
  regions: Object.fromEntries([...ch.regions].map(([q, r]) => [String(q), r])),
})
