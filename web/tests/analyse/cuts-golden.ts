/// <reference types="node" />
import type { Cells, Mask, Motion, Ops, Pair, Shift, Step } from '../../src/analyse/cuts.ts'

import { existsSync, readFileSync } from 'node:fs'
import { join } from 'node:path'

import { BLOCKS } from '../../src/analyse/cuts.ts'

// The cut finder's golden cases (web/tools/analysis.py cuts, from a snapshot of the reference) in
// $CADENCE_GOLDEN/cuts/<set>-<first>/, for the node tests. Without $CADENCE_GOLDEN the tests that need them are skipped.

export const GOLDEN = process.env.CADENCE_GOLDEN ?? ''
/** The six ranges of 2,000 frames: the reference episode over its opening credits, its "alone" run and a moved shot,
 * a steady overlay; Log Horizon's mended pans, its opening credits with an overlay's cut, its long "alone" run. And
 * the checker's (wire1), one the author did not use: Yani Neko (H.264) from 3000, its run's busiest stretch of cuts
 * (71) with a moved shot (3195 to 3308). */
export const RANGES = ['ep-22800', 'ep-19500', 'ep-2500', 'lh-8600', 'lh-2500', 'lh-25000', 'yn-3000']
export const folder = (range: string) => join(GOLDEN, 'cuts', range)
export const have = (range: string) => GOLDEN !== '' && existsSync(join(folder(range), 'range.json'))

export const maskOf = (hex: string): Mask => {
  const out = new Uint8Array(BLOCKS)
  for (let i = 0; i < BLOCKS; i++) out[i] = (parseInt(hex.slice(2 * (i >> 3), 2 * (i >> 3) + 2), 16) >> (i & 7)) & 1
  return out
}
export const hexOf = (m: Mask) => {
  const bytes = new Uint8Array(BLOCKS / 8)
  m.forEach((v, i) => { bytes[i >> 3]! |= v << (i & 7) })
  return Buffer.from(bytes).toString('hex')
}

export type Logged = { fn: string, n: number, a?: number, b?: number, back?: number, pair?: Pair, step?: [Shift | null, string | null, string, string], scene?: string | null, value?: number | null, x?: number, motion?: Motion | null, colours?: number[], weights?: string, shifts?: (Shift | null)[], order?: Shift[], counts?: number[], mask?: string | null }
export type Range = { first: number, count: number, cuts: number[], commit: string }

const lines = <T>(path: string) => readFileSync(path, 'utf8').split('\n').filter(Boolean).map((l) => JSON.parse(l) as T)

export const rangeOf = (range: string) => JSON.parse(readFileSync(join(folder(range), 'range.json'), 'utf8')) as Range
export const pairsOf = (range: string) => lines<Pair & { n: number, offered?: Shift[], offset?: number, peaks?: Shift[], tops?: Shift[] }>(join(folder(range), 'pairs.jsonl'))
export const framesOf = (range: string) => lines<{ n: number, rich: number, own: string }>(join(folder(range), 'frames.jsonl'))
export const callsOf = (range: string) => lines<Logged>(join(folder(range), 'calls.jsonl'))
export const f32File = (range: string, name: string) => {
  const b = readFileSync(join(folder(range), name))
  return new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4)
}

export const stepOf = (s: NonNullable<Logged['step']>): Step => ({ shift: s[0], moved: s[1] === null ? null : maskOf(s[1]), tells: maskOf(s[2]), missed: maskOf(s[3]) })

const keyOf = (fn: string, ...args: unknown[]) => `${fn} ${args.map((a) => (a instanceof Uint8Array ? hexOf(a) : JSON.stringify(a ?? null))).join(' ')}`

/** Ops that answer with the reference's own logged answers: a call the reference never made throws. `used` counts each
 * key asked for. */
export const replay = (range: string) => {
  const calls = callsOf(range)
  const frames = framesOf(range)
  const book = new Map<string, Logged>()
  for (const c of calls) {
    const key = c.fn === 'judge' ? keyOf('judge', c.a, c.b, c.back)
      : c.fn === 'alone' ? keyOf('alone', c.a, c.b, c.scene ?? null)
      : c.fn === 'motion' || c.fn === 'layout' ? keyOf(c.fn, c.a, c.b)
      : c.fn === 'share' ? keyOf('share', c.a, c.b, c.motion)
      : c.fn === 'cells' ? keyOf('cells', c.a, c.scene)
      : undefined
    if (key && !book.has(key)) book.set(key, c)
  }
  const used = new Set<string>()
  const ask = (key: string) => {
    const c = book.get(key)
    if (!c) throw new Error(`the reference never made the call ${key}`)
    used.add(key)
    return c
  }
  const ops: Ops = {
    frame: async (n) => maskOf(frames[n]!.own),
    judge: async (a, b, back) => {
      const c = ask(keyOf('judge', a, b, back))
      return { pair: c.pair!, step: stepOf(c.step!) }
    },
    alone: async (a, b, scene) => ask(keyOf('alone', a, b, scene ? hexOf(scene) : null)).value!,
    motion: async (a, b) => {
      const c = ask(keyOf('motion', a, b))
      return { x: c.x!, motion: c.motion ?? null }
    },
    share: async (c, d, motion) => ask(keyOf('share', c, d, motion)).value ?? null,
    layout: async (a, b) => ask(keyOf('layout', a, b)).value!,
    cells: async (a, scene) => {
      const c = ask(keyOf('cells', a, hexOf(scene)))
      return { colours: Float32Array.from(c.colours!) as Cells, weights: maskOf(c.weights!).slice(0, 48) }
    },
    keep: () => undefined,
  }
  return { ops, used, book, calls, frames }
}
