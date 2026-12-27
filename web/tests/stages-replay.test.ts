/// <reference types="node" />
import { execFileSync } from 'node:child_process'
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { describe, expect, it } from 'vite-plus/test'

import type { Ask, Ops } from '../src/link/chains.ts'
import type { Chain } from '../src/link/chains.ts'
import type { TrackOps } from '../src/link/solve.ts'
import type { Diagnostic } from '../src/stream/messages.ts'
import type { ShotRecord } from '../tools/stages-compare.ts'

import { mayJoin } from '../src/analyse/shadow.ts'
import { MOST_MOVING } from '../src/host.ts'
import { chains, REF, shareOf, supportOf } from '../src/link/chains.ts'
import { estimateOf } from '../src/link/solve.ts'
import { askTap, canonical, chainsValue, tapStage, tapStop, tapTaken, tapTrackOps, trackValue } from '../src/stages.ts'
import { bitsOf, decode, locate, replayShot, ulpUp } from '../tools/stages-replay.ts'

// tools/stages-replay.ts: the host's tracks replayed on a record's card answers. A shot is made here on scripted card
// answers with the tap on, as the worker records it; the replay must then give every host value of the record, a
// planted ulp must part it, and two records must be told apart at the first card answer or host value that differs.

const T = (x: number, y = 0) => [1, 0, x, 0, 1, y, 0, 0, 1]
const SUB = ['tracks.votes', 'tracks.asked', 'tracks.refined', 'tracks.measure', 'tracks.search', 'tracks.solve.in', 'tracks.solve.out']

/** A shot of 17 frames whose 16 pairs move by about `steps` px, its chains and tracks made on scripted answers, recorded. */
const recordOf = async (steps = [2], options: Parameters<typeof estimateOf<number>>[6] = {}): Promise<ShotRecord> => {
  const n = 17
  const pairs = Array.from({ length: n - 1 }, (_, q) => ({ candidates: [
    { matrix: T(0), model: 'identity', support: 400000 },
    ...steps.map((x) => ({ matrix: T(x + 0.01 * q, 0.003 * q), model: 'translation', support: 30000 + 7 * q })),
  ] }))
  const linkPairs = pairs.map((p) => ({ matrices: p.candidates.map((x) => x.matrix), supports: p.candidates.map((x, k) => (k ? shareOf(x.support) : NaN)) }))
  const trackPairs = pairs.map((p, q) => ({ matrices: linkPairs[q]!.matrices, models: p.candidates.map((x) => x.model), supports: linkPairs[q]!.supports.map((v, k) => (k ? v : shareOf(p.candidates[0]!.support))) }))
  const chainOps: Ops<number> = {
    decisive: (q) => q, decisiveSum: () => 100, carry: (r) => r, keep: (r) => r, settle: async () => undefined, owned: async () => [],
    ask: async (_q, _r, asks: Ask<number>[]) => ({ sum: 50, answers: asks.map((a) => a.ms.map(() => [0, 0.9, 0.2, 0.5])) }),
  }
  const posted: Diagnostic[] = []
  askTap({ type: 'diagnostic-stages', on: true }, (m) => posted.push(m))
  try {
    tapStage('shot', { a: 0, b: n - 1, count: n, start: 0, whole: true })
    tapStage('noise', { tau: 0.00457763671875 })
    tapStage('candidates', { verdict: 'pairs', stride: 1, allows: 0, pairs })
    const ch = await chains(chainOps, linkPairs, true, REF.CHAIN, 0)
    tapStage('chains', chainsValue(ch))
    const rigid = ch.merged.map((c) => ({ support: supportOf(linkPairs, c.picks), rigid: true }))
    tapStage('rigid', rigid)
    // the card's answers (with the grouped votes and strict readings the worker's card has): every measure a little
    // off its start, so that the least squares has work to do
    const vote = async (q: number) => [0, 1, 0, 0.5 + q / 100]
    const ops: TrackOps<number> = {
      vote, holds: async () => 1, redrawnShare: async () => 0.1,
      votes: async (jobs) => Promise.all(jobs.map((j) => vote(j.q))),
      strict: async (jobs, _required, kind) => jobs.map((j) => (kind === 'held' ? 1 : 0.1 + j.q / 1000)),
      refined: async (jobs) => jobs.map(({ m }) => m.map((v, i) => (i === 2 ? v + 1e-3 : v))),
      measure: async (jobs) => jobs.map(({ q, span, init }) => init.map((v, i) => (i === 2 ? v + 0.01 * ((q * 7 + span) % 5) : i === 5 ? v - 0.002 * span : v))),
      search: async () => null, carry: (r) => r, heldOf: async (q) => q, times: (_a, b) => b,
    }
    const merged: Chain<number>[] = ch.merged
    const est = await estimateOf(tapTrackOps(ops, async () => '0123456789abcdef'), trackPairs, merged, rigid, 1, n, options)
    tapTaken(...SUB)
    tapStage('tracks', { tracks: est.tracks.map(trackValue), tests: est.kept.map((k) => k.tests), held: est.held, identity: est.identity })
    const stages = () => posted.filter((m) => m.type === 'diagnostic-stage')
    // the tap posts each stage once its text is hashed: all twelve
    for (let t = 0; stages().length < 12 && t < 10000; t++) await new Promise((f) => setTimeout(f, 1))
    return { job: { id: 'made' }, stages: stages().sort((x, y) => x.seq - y.seq).map((m) => ({ seq: m.seq, stage: m.stage, hash: m.hash, text: m.text })) }
  } finally {
    tapStop()
  }
}

/** A copy of a record with one stage's value changed. */
const edited = (r: ShotRecord, stage: string, change: (v: unknown[]) => void): ShotRecord => ({
  ...r, stages: r.stages!.map((s) => {
    if (s.stage !== stage) return s
    const v = JSON.parse(s.text) as unknown[]
    change(v)
    return { ...s, text: JSON.stringify(v), hash: 'edited' }
  }),
})

describe('the replay of a recorded shot', () => {
  it('can replay a record in plain Node without the Vite asset loader', { timeout: 30_000 }, async () => {
    const dir = mkdtempSync(join(tmpdir(), 'cadence-replay-'))
    try {
      writeFileSync(join(dir, 'made.json'), JSON.stringify(await recordOf()))
      const out = join(dir, 'compared.json')
      execFileSync(process.execPath, [join(import.meta.dirname, '../tools/stages-replay.ts'), dir, '--out', out], { timeout: 20_000 })
      const result = JSON.parse(readFileSync(out, 'utf8')).shots.made
      expect(result.compared).toBeGreaterThan(0)
      expect(result.broken).toBeNull()
      expect(result.apart).toEqual([])
    } finally {
      rmSync(dir, { recursive: true, force: true })
    }
  })

  it('decodes the canonical text back to its values', () => {
    const v = { m: new Map([[2, 'move'], [10, 'hold']]), s: new Set([3, 1]), z: -0, n: NaN, i: Infinity, u: undefined, f: Float32Array.of(1.5, -2) }
    const back = decode(JSON.parse(canonical(v))) as typeof v
    expect(canonical(back)).toBe(canonical(v))
    expect(back.m).toBeInstanceOf(Map)
    expect(Object.is(back.z, -0)).toBe(true)
    expect(back.f).toBeInstanceOf(Float32Array)
  })

  it('ulpUp moves a double by one unit in its last place, and bitsOf writes the 64 bits', () => {
    expect(ulpUp(1)).toBe(1 + 2 ** -52)
    expect(ulpUp(-1)).toBe(-1 + 2 ** -53)
    expect(bitsOf([1, { x: -0 }])).toEqual(['3ff0000000000000', { x: '8000000000000000' }])
  })

  it('gives every host value of a record made on the same machine, and parts at a planted ulp', { timeout: 30_000 }, async () => {
    const r = await recordOf()
    expect(r.stages!.map((s) => s.stage)).toEqual(['shot', 'noise', 'candidates', 'chains', 'rigid', 'tracks.votes', 'tracks.asked', 'tracks.refined', 'tracks.measure', 'tracks.solve.in', 'tracks.solve.out', 'tracks'])
    const got = await replayShot(r)
    expect(got.broken).toBeUndefined()
    expect(got.apart).toEqual([])
    expect(got.compared).toBeGreaterThan(10)
    expect(got.outputs.solves.length).toBeGreaterThan(0)
    // the negative control: the first measure one ulp off parts the least squares' inputs and outputs (the tracks'
    // matrices here round to the same values)
    const planted = await replayShot(r, true)
    expect(planted.apart.map((a) => a.stage)).toContain('tracks.solve.in')
    expect(planted.apart.map((a) => a.stage)).toEqual(['tracks.measure', 'tracks.solve.in', 'tracks.solve.out'])
  })

  it('uses the recorded independent motion limit and keeps the reference default for older records', async () => {
    const original = await recordOf()
    const replay = async (limit?: number) => {
      const stages = [...original.stages!]
      stages.push({ seq: stages.length + 1, stage: 'shares', hash: '', text: JSON.stringify({ shares: [0.01, 1], limit }) })
      stages.push({ seq: stages.length + 1, stage: 'order', hash: '', text: '{}' })
      const r = await replayShot({ ...original, stages })
      expect(r.broken).toBeUndefined()
      return r.outputs.order
    }
    expect(await replay(0.03)).toMatchObject({ order: ['moved', 'repeat'], v: { share: 0.01 } })
    expect(await replay()).toMatchObject({ order: ['repeat'], v: { share: 0.01 } })
  })

  it('replays a live shot refused for its number of tracks', { timeout: 30_000 }, async () => {
    const r = await recordOf(Array.from({ length: 11 }, (_, i) => 2 + 5 * i), { mayJoin, most: MOST_MOVING })
    const got = await replayShot(r)
    expect((got.outputs.tracks as { tracks: unknown[] }).tracks).toHaveLength(10)
    expect(got.broken).toBeUndefined()
    expect(got.apart).toEqual([])
  })

  it('locates where two records part in the host\'s order: the card\'s answer, or the host\'s question', { timeout: 30_000 }, async () => {
    const r = await recordOf()
    const { trace } = await replayShot(r)
    expect(locate(trace, r, r)).toBeNull()
    const card = edited(r, 'tracks.measure', (v) => { const m = (v[0] as { out: number[][] }).out[1]!; m[2] = m[2]! + 1e-12 })
    expect(locate(trace, r, card)).toMatchObject({ stage: 'tracks.measure', index: 0, side: 'card' })
    const host = edited(r, 'tracks.measure', (v) => { const m = (v[0] as { jobs: { init: number[] }[] }).jobs[1]!.init; m[2] = m[2]! + 1e-12 })
    expect(locate(trace, r, host)).toMatchObject({ stage: 'tracks.measure', index: 0, side: 'host' })
    // a record replayed with the other's answer moved: the host's values part from it after that answer
    const apart = await replayShot(card)
    expect(apart.apart.length).toBeGreaterThan(0)
  })
})
