/// <reference types="node" />
import type { Chain, State } from '../../src/link/chains.ts'
import type { TrackOps, TrackPair } from '../../src/link/solve.ts'
import type { Matrix } from '../../src/seeds/host.ts'

import { existsSync, readdirSync, readFileSync } from 'node:fs'
import { join } from 'node:path'

import { f32 } from '../../src/host.ts'
import { shift } from '../../src/seeds/host.ts'

// The reference's tracks of a golden shot (web/tools/analysis.py tracks): tracks.json (the events in order, the tracks
// returned), tracks.f32 (regions and cell maps by offset in floats), beside link1's case.json. And the ops of a replay:
// every card measurement answered by the reference's recorded answer once its inputs are found among the recorded
// calls (a region by its values, a matrix within 1e-9), so that the host's logic alone makes the tracks.

export const GOLDEN = process.env.CADENCE_GOLDEN ?? ''
const folder = (name: string) => join(GOLDEN, 'link', name)
export const TRACK_CASES: string[] = GOLDEN && existsSync(join(GOLDEN, 'link')) ? readdirSync(join(GOLDEN, 'link')).filter((n) => existsSync(join(folder(n), 'tracks.json'))).sort() : []

export type Ev = Record<string, unknown> & { fn: string }
export type TracksDoc = { frames: [number, number], n: number, tau: number, stride: number, mode: string, tracks: { model: string, support: number, matrices: number[][] }[], events: Ev[] }
export type LinkCase = { n: number, stride: number, tau: number, pairs: { matrices: number[][], models: string[], supports: number[] }[], merged: { states: Record<string, string>, picks: Record<string, number> }[], rigid: { support: number, rigid: boolean }[] }

export const tracksOf = (name: string) => JSON.parse(readFileSync(join(folder(name), 'tracks.json'), 'utf8')) as TracksDoc
export const linkCaseOf = (name: string) => JSON.parse(readFileSync(join(folder(name), 'case.json'), 'utf8')) as LinkCase
export const blobsOf = (name: string) => {
  const b = readFileSync(join(folder(name), 'tracks.f32'))
  return new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4)
}

const CELLS = 32400
/** A region in the replay: its values, and the reference's blob when it is one. */
export type Cells = { at?: number, v: Float32Array }
const near = (a: readonly number[], b: readonly number[], tol = 1e-9) => a.length === b.length && a.every((x, i) => Math.abs(x - b[i]!) <= tol * Math.max(1, Math.abs(b[i]!)))
const same = (a: Float32Array, b: Float32Array) => { for (let i = 0; i < CELLS; i++) if (a[i] !== b[i]) return false; return true }

/** A Python dict as the tool writes it ({dict: [[k, v], ...]}) as a Map. */
export const dictOf = <V>(x: unknown) => new Map(((x as { dict: [unknown, V][] }).dict).map(([k, v]) => [Number(k), v]))

/** The replay's ops over a golden shot's events. Every call not found is logged in `off`. */
export const replayOf = (doc: TracksDoc, blobs: Float32Array) => {
  const off: string[] = []
  const cells = (at: number): Cells => ({ at, v: blobs.subarray(at, at + CELLS) })
  const used = new Set<Ev>()
  const by = new Map<string, Ev[]>()
  for (const e of doc.events) { const l = by.get(e.fn) ?? []; l.push(e); by.set(e.fn, l) }
  const take = (fn: string, ok: (e: Ev) => boolean, what: string) => {
    const e = (by.get(fn) ?? []).find((x) => !used.has(x) && ok(x))
    if (!e) { off.push(`${fn}: no recorded call for ${what}`); return undefined }
    used.add(e)
    return e
  }
  const regionIs = (r: Cells, at: unknown) => typeof at === 'number' && (r.at === at || same(r.v, blobs.subarray(at, at + CELLS)))
  const m9 = (x: unknown) => x as number[]
  const nan = [NaN, NaN, NaN, NaN]
  // _redrawn's shares, call by call
  const redrawn = (by.get('_redrawn locals') ?? []).map((e) => ({ shares: (e.locals as { shares: number[] }).shares, at: 0 }))
  let redrawnAt = 0
  const ops: TrackOps<Cells> = {
    // The reference recorded only the votes it used. Leave any optional one for the judge to ask for.
    votes: async (jobs, required) => Promise.all(jobs.slice(0, required).map((j) => ops.vote(j.q, j.region, j.m, j.base))),
    vote: async (q, region, m, base) => {
      const e = take('_vote', (x) => x.q === q && near(m9(x.m), m) && (base === null ? x.base === null : x.base !== null && near(m9(x.base), base)) && regionIs(region, x.region), `q ${q}`)
      return e ? e.out as number[] : nan
    },
    strict: async (jobs, required, kind) => Promise.all(jobs.slice(0, required).map((j) => kind === 'held'
      ? ops.holds(j.q, j.region, j.m)
      : ops.redrawnShare(j.q, j.m, j.region))),
    holds: async (q, region, m) => {
      const e = take('_holds', (x) => x.q === q && near(m9(x.m), m) && regionIs(region, x.region), `q ${q}`)
      return e ? e.out as number : NaN
    },
    refined: async (jobs, model) => jobs.map(({ q, region, m }) => {
      const e = take('_refined', (x) => x.q === q && x.model === model && near(m9(x.m), m) && regionIs(region, x.region), `q ${q}`)
      return e ? m9(e.out) : [NaN, 0, 0, 0, NaN, 0, 0, 0, 1]
    }),
    measure: async (jobs, model) => {
      const e = take('_measure', (x) => {
        const qs = x.qs as number[], span = (x.span as number[] | null) ?? qs.map(() => 1), init = x.init as number[][], regs = x.regions as number[]
        return x.model === model && qs.length === jobs.length && jobs.every((j, i) => j.q === qs[i] && j.span === span[i] && near(j.init, init[i]!, 1e-9) && regionIs(j.region, regs[i]))
      }, `${jobs.map((j) => `${j.q}+${j.span}`).join(' ')}`)
      return e ? (e.out as number[][]) : jobs.map(() => [NaN, 0, 0, 0, NaN, 0, 0, 0, 1])
    },
    search: async (q, start, region, _others, model) => {
      const e = take('_search', (x) => x.a === q && x.model === model && near(m9(x.start), start) && regionIs(region, x.region), `q ${q}`)
      if (!e) return null
      // its locals follow it
      const i = doc.events.indexOf(e)
      const loc = doc.events.slice(i + 1).find((x) => x.fn === '_search locals')!.locals as { reach?: number, best?: number, grid?: number[][], m?: number[][][], cells?: { blob: number }, free?: number }
      if (loc.best === undefined || !loc.grid || !loc.m) return null
      return { reach: loc.reach!, best: loc.grid[loc.best] as [number, number], found: loc.m.map((r) => r.flat()), cells: cells(loc.cells!.blob) }
    },
    carry: (region, m, enter) => {
      const e = take('_carry', (x) => near(m9(x.m), m) && (x.enter as number) === (enter ?? 0) && regionIs(region, x.in), 'a carry')
      return e ? cells(e.out as number) : { v: new Float32Array(CELLS).fill(NaN) }
    },
    heldOf: async (q, trend) => {
      const e = take('_decisive', (x) => x.q === q && (x.ms as number[][]).length === 2 && near((x.ms as number[][])[1]!, trend), `q ${q}`)
      if (!e) return { v: new Float32Array(CELLS).fill(NaN) }
      const share = blobs.subarray(e.first as number, (e.first as number) + CELLS)
      return { v: Float32Array.from(share, (s) => f32(1 - s)) }
    },
    times: (a, b) => ({ v: Float32Array.from(a.v, (x, i) => f32(x * b.v[i]!)) }),
    redrawnShare: async (q) => {
      const r = redrawn[redrawnAt]
      if (!r) { off.push(`_redrawn: no recorded share at ${q}`); return NaN }
      const v = r.shares[r.at++]!
      if (r.at === r.shares.length) redrawnAt++
      return v
    },
  }
  return { ops, off, cells, used }
}

/** The pairs of link1's case as the tracks read them. */
export const pairsOfCase = (c: LinkCase): TrackPair[] => c.pairs.map((p) => ({ matrices: p.matrices, models: p.models, supports: p.supports }))

/** The chains estimate solves, from the tool's `_kept` events (their regions the reference's blobs), in order: the
 * merged chains that passed, then the joins. */
export const keptChains = (doc: TracksDoc, blobs: Float32Array): Chain<Cells>[] => doc.events.filter((e) => e.fn === '_kept').map((e) => {
  const c = e.chain as { states: Record<string, string>, picks: Record<string, number>, regions: Record<string, number> }
  return {
    states: new Map(Object.entries(c.states).map(([q, s]) => [Number(q), s as State])),
    picks: new Map(Object.entries(c.picks).map(([q, k]) => [Number(q), k])),
    regions: new Map(Object.entries(c.regions).map(([q, at]) => [Number(q), { at, v: blobs.subarray(at, at + CELLS) }])),
  }
})

/** The corners' largest distance between two matrices (px). */
export const apart = (a: Matrix, b: Matrix) => Math.max(...shift(a).map((v, i) => Math.abs(v - shift(b)[i]!)))
