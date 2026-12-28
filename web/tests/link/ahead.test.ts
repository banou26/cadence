import { describe, expect, it } from 'vite-plus/test'

import type { Answer, LinkPair, Ops, Question } from '../../src/link/chains.ts'
import type { GFollow } from './golden.ts'

import { nextTask } from '../../src/completion.ts'
import { matrixWords } from '../../src/link/card.ts'
import { chains, follow, inverse, INVALID_MATRIX, REF } from '../../src/link/chains.ts'
import { CASES, caseOf, pairsOf } from './golden.ts'

// Region handles depend on the operations that made them. Reordering work cannot change an answer, but using
// another branch's region, motion or base does.
const hash = (value: unknown) => {
  let h = 2166136261
  for (const c of JSON.stringify(value)) h = Math.imul(h ^ c.charCodeAt(0), 16777619)
  return h >>> 0
}
const scripted = ({ q, region, asks }: Question<number>): Answer => ({
  sum: hash([q, region]) % 23 === 0 ? 10 : 50,
  answers: asks.map((a) => a.ms.map((m) => {
    const x = hash([q, region, a.seen, m, a.base])
    return [0.3 + (x % 9) / 10, ((x >>> 5) % 11) / 10, ((x >>> 10) % 7) / 6, ((x >>> 16) % 10) / 10]
  })),
})

// The reference's answers by seed and pair. A sliver ends the pass without a recorded step.
const recorded = ({ q, asks }: Question<number>, f: GFollow): Answer => {
  const s = f.steps!.find((step) => step.q === q)
  const answers = asks.map((a) => a.ms.map(() => [0, 0, 0, 0]))
  if (!s) return { sum: 0, answers }
  const speed = s.speeds[0]
  answers[0]![speed?.v && !speed.result ? 1 : 0] = s.v.vote
  if (answers[1] && speed?.v) answers[1][0] = speed.v.vote
  s.explains?.values.forEach((v, i) => { answers[0]![i + (answers[1] ? 2 : 1)] = [0, v, 0, 0] })
  return { sum: s.sum, answers }
}

const play = async (pairs: LinkPair[], strict: boolean, room: number, follows?: GFollow[], respond = scripted, most = 1, margin = 0) => {
  let current: GFollow | undefined
  let submits = 0, batches = 0, peak = 0, carries = 0, opened = 0, running = 0, together = 0
  const answer = (query: Question<number>) => current ? recorded(query, current) : respond(query)
  const ops: Ops<number> = {
    decisive: (q, k) => hash([q, k]),
    decisiveSum: (q, k) => {
      current = follows?.find((f) => f.p0 === q && f.k0 === k)
      if (follows && !current) throw new Error(`unexpected seed ${q} ${k}`)
      return current ? current.least! / REF.SLIVER : 100
    },
    carry: (r, m) => { carries++; return hash([r, m]) },
    keep: (r, q, k) => hash([r, q, k]),
    ask: async (q, region, asks) => { submits++; return answer({ q, region, asks }) },
    owned: async () => [],
    settle: async () => undefined,
    ahead: room ? {
      room: () => room,
      ask: async (now, predict) => {
        const start = carries
        const queries = [now, ...predict()]
        if (carries - start > 2 * (queries.length - 1)) throw new Error('exceeded the prediction budget')
        const slots = queries.reduce((n, x) => n + 1 + x.asks.reduce((v, a) => v + a.ms.length, 0), 0)
        if (slots > room) throw new Error(`${slots} slots against ${room}`)
        peak = Math.max(peak, queries.length)
        submits++
        batches++
        return queries.map(answer)
      },
    } : undefined,
  }
  // Follows side by side: what they ask before the page is idle is one read, and none is answered once it is settled.
  const waiting: (() => void)[] = []
  let reads = 0
  const open = (): Ops<number> => {
    opened++
    together = Math.max(together, ++running)
    let over = false
    const later = <T>(answer: () => Promise<T>) => new Promise<T>((resolve, reject) => {
      if (!waiting.length) void nextTask().then(() => { reads++; for (const x of waiting.splice(0)) x() })
      waiting.push(() => over ? reject(new Error('settled')) : resolve(answer()))
    })
    return {
      ...ops,
      ask: (...a) => later(() => ops.ask(...a)),
      ahead: ops.ahead && { room: ops.ahead.room, ask: (now, predict) => later(() => ops.ahead!.ask(now, predict)) },
      settle: async () => { over = true; running-- },
    }
  }
  const result = await chains(most > 1 ? { ...ops, beside: { most: () => most, open } } : ops, pairs, strict, REF.CHAIN, margin).catch((error: unknown) => {
    // none goes on beside the one that failed
    expect(running).toBe(1)
    throw error
  })
  expect(running).toBe(0)
  return { result, submits, batches, peak, reads, opened, together }
}

const motion = (dx: number) => [1, 0, dx, 0, 1, 0, 0, 0, 1]

describe('an invalid prediction is not a measurement', () => {
  const scale = (x: number) => [x, 0, 0, 0, 1, 0, 0, 0, 1]
  const run = (ms: number[][], ahead: boolean, choice: 'move' | 'hold' | 'sliver', fault?: Error) => {
    const pairs = ms.map((m) => ({ matrices: [motion(0), m], supports: [0, 0.1] }))
    const answer = ({ asks }: Question<number>) => ({
      sum: choice === 'sliver' ? 0 : 100,
      answers: asks.map((a) => a.ms.map((m) => {
        matrixWords(m)
        return choice === 'move' ? [0, 1, 0, 1] : [1, 0, 1, 1]
      })),
    })
    const ops: Ops<number> = {
      decisive: () => 1, decisiveSum: () => 100,
      carry: (r, m) => {
        if (fault && m === ms[1]) throw fault
        inverse(m)
        return r + 1
      },
      keep: (r) => r,
      ask: async (q, region, asks) => answer({ q, region, asks }),
      ahead: ahead ? { room: () => 32, ask: async (now, predict) => [now, ...predict()].map(answer) } : undefined,
      owned: async () => [], settle: async () => undefined,
    }
    return follow(ops, pairs, 0, 1, new Set(), true)
  }

  it.for([0, 1 / 32768])('a singular carry or extrapolation on the unused move leaves the holds intact (%f)', async (x) => {
    const steps = [scale(1 / 16384), scale(x), scale(x), scale(x)]
    const plain = await run(steps, false, 'hold')
    expect(plain.steps.map((s) => s.state)).toEqual(['hold', 'hold', 'hold'])
    await expect(run(steps, true, 'hold')).resolves.toEqual(plain)
    await expect(run(steps, true, 'move')).rejects.toBe(INVALID_MATRIX)
  })

  it('stops at a sliver before an unrepresentable future vote', async () => {
    const steps = [motion(3), motion(3), motion(-Number.MAX_VALUE)]
    const plain = await run(steps, false, 'sliver')
    expect(plain.ends.forward).toBe('sliver')
    await expect(run(steps, true, 'sliver')).resolves.toEqual(plain)
    await expect(run(steps, true, 'move')).rejects.toBe(INVALID_MATRIX)
  })

  it('still reports a device error from a predicted carry', async () => {
    const lost = new Error('lost device')
    await expect(run([motion(2), motion(2), motion(2)], true, 'hold', lost)).rejects.toBe(lost)
  })
})

describe('reading ahead inside a follow', () => {
  it.for([0, 32])('shares a read across four continuing moves from seed %i and corrects a wrong prediction', async (seed) => {
    const pairs = Array.from({ length: 33 }, (_, q) => ({
      matrices: [motion(0), motion(2)], supports: [0, q === seed ? 0.6 : 0.001],
    }))
    for (const change of [false, true]) {
      const answer = ({ q, asks }: Question<number>): Answer => ({
        sum: 50,
        answers: asks.map((a) => a.ms.map(() => change && q % 7 === 4 ? [1, 0, 1, 1] : [0, 1, 0, 1])),
      })
      const plain = await play(pairs, true, 0, undefined, answer)
      const packed = await play(pairs, true, 32, undefined, answer)
      expect(plain.submits).toBe(32)
      expect(packed.result).toEqual(plain.result)
      // One path of four pictures a read took nine. The shot teaches that a move follows a move.
      if (!change) expect(packed.submits).toBe(5)
      for (const room of [3, 4, 7, 8]) {
        expect((await play(pairs, true, room, undefined, answer)).result).toEqual(plain.result)
      }
    }
  })

  it('limits a run of predicted holds to the same last move as a single read', async () => {
    // a candidate at the end of its reach keeps the follow going
    const pairs = Array.from({ length: 13 }, (_, q) => q === 0 || q === REF.STILL
      ? { matrices: [motion(0), motion(2)], supports: [0, q ? 0 : 0.5] }
      : { matrices: [motion(0)], supports: [0] })
    const answer = ({ asks }: Question<number>): Answer => ({
      sum: 50, answers: asks.map((a) => a.ms.map(() => [1, 0, 1, 1])),
    })
    const plain = await play(pairs, false, 0, undefined, answer)
    const packed = await play(pairs, false, 32, undefined, answer)
    expect(plain.submits).toBe(REF.STILL)
    expect(packed.result).toEqual(plain.result)
    expect(packed.submits).toBe(3)
    expect(packed.result.follows[0]?.ends.forward).toBe('still')
  })

  it.for([true, false])('keeps every state, motion, region, end, used seed and join (strict %s)', async (strict) => {
    const pairs = Array.from({ length: 39 }, (_, q) => ({
      matrices: [motion(0), motion(2 + q % 3), motion(-4), motion(8)],
      supports: [0, 0.1 + q % 5 / 10, 0.2, 0.02],
    }))
    const plain = await play(pairs, strict, 0)
    const packed = await play(pairs, strict, 32)
    expect(packed.result).toEqual(plain.result)
    expect(packed.peak).toBeGreaterThan(4)
    expect(packed.submits).toBeLessThan(0.7 * plain.submits)
    const small = await play(pairs, strict, 2)
    expect(small).toEqual(plain)
  })

  it('takes the likeliest step where there is no room for all', async () => {
    // Holds follow each other in pairs or in threes. So what comes after two of them is open, a hold twice as often.
    const holds = [2, 3, 3], pattern: ('move' | 'hold')[] = []
    for (let i = 0; pattern.length < 60; i++) pattern.push('move', ...Array.from({ length: holds[i % 3]! }, () => 'hold' as const))
    const pairs = pattern.map((_, q) => ({ matrices: [motion(0), motion(2)], supports: [0, q ? 0.001 : 0.6] }))
    const answer = ({ q, asks }: Question<number>): Answer => ({
      sum: 50, answers: asks.map((a) => a.ms.map(() => pattern[q] === 'hold' ? [1, 0, 1, 1] : [0, 1, 0, 1])),
    })
    const plain = await play(pairs, false, 0, undefined, answer), packed = await play(pairs, false, 8, undefined, answer)
    expect(packed.result).toEqual(plain.result)
    expect([plain.submits, packed.submits]).toEqual([61, 23])
  })

  it('settles the follows beside one that fails', async () => {
    const pairs = Array.from({ length: 12 }, () => ({ matrices: [motion(0), motion(2), motion(-3)], supports: [0, 0.2, 0.1] }))
    const lost = new Error('lost device')
    let asked = 0
    const answer = (query: Question<number>) => {
      if (++asked > 6) throw lost
      return scripted(query)
    }
    await expect(play(pairs, true, 0, undefined, answer, 4)).rejects.toBe(lost)
  })

  it('ends every follow, though one of them cannot settle', async () => {
    const pairs = Array.from({ length: 12 }, () => ({ matrices: [motion(0), motion(2), motion(-3)], supports: [0, 0.2, 0.1] }))
    const lost = new Error('lost device'), left = new Error('left'), ended: number[] = []
    let opened = 0
    const ops: Ops<number> = {
      decisive: () => 1, decisiveSum: () => 100, carry: (r) => r, keep: (r) => r, owned: async () => [], settle: async () => undefined,
      ask: async () => { throw lost },
    }
    const open = (): Ops<number> => {
      const id = opened++
      return { ...ops, settle: async () => { ended.push(id); throw left } }
    }
    await expect(chains({ ...ops, beside: { most: () => 4, open } }, pairs, true)).rejects.toBe(left)
    expect([opened, ended]).toEqual([4, [1, 2, 3]])
  })

  it.for([[true, 0], [false, 0], [true, 1], [false, 1]] as const)('keeps all of it with follows side by side, whatever they saw of a track kept meanwhile (strict %s, margin %d)', async ([strict, margin]) => {
    let again = 0, kept = 0, extended = 0
    for (let shot = 0; shot < 24; shot++) {
      const some = (q: number, k: number, n: number) => hash([shot, q, k]) % n
      const pairs = Array.from({ length: 12 + some(0, 0, 20) }, (_, q) => {
        const pan = 2 + some(0, 1, 5)
        return {
          matrices: [motion(0), motion(pan), motion(-pan), motion(pan + some(q, 3, 3)), motion(some(q, 4, 9) - 4)],
          supports: [0, 0.1 + some(q, 5, 9) / 10, some(q, 6, 3) / 100, some(q, 7, 4) / 100, some(q, 8, 5) / 200],
        }
      })
      // Most of the seeds end soon. The pan's own candidates hold on, so its track is kept while others look at them.
      const answer = (query: Question<number>): Answer => {
        const { sum, answers } = scripted(query), pan = pairs[query.q]!.matrices[1]!
        return { sum, answers: answers.map((list, i) => list.map((v, j) => query.asks[i]!.ms[j] === pan && hash([shot, query.q]) % 5 ? [0, 0.9, 0.2, 0.9] : v)) }
      }
      const plain = await play(pairs, strict, 0, undefined, answer, 1, margin)
      for (const room of [0, 32]) {
        const beside = await play(pairs, strict, room, undefined, answer, 4, margin)
        expect(beside.result).toEqual(plain.result)
        expect(beside.reads).toBeLessThan(0.75 * plain.submits)
        expect(beside.together).toBe(4)
        again += beside.opened - plain.result.follows.length
      }
      kept += plain.result.follows.filter((f) => f.kept).length
      extended += plain.result.follows.filter((f) => f.ends.forward === '' || f.ends.backward === '').length
    }
    expect(kept).toBeGreaterThan(24)
    // with a margin a seed at a broken end follows it outward alone
    expect(extended > 0).toBe(margin > 0)
    // some follows were started again after a track took what they had looked at
    expect(again).toBeGreaterThan(24)
  })
})

describe.skipIf(!CASES.length).for(CASES)('the recorded votes of %s by seed and pair', (name) => {
  it('follows the same chain with individual reads and with predictions', async () => {
    const c = caseOf(name), pairs = pairsOf(c), want = c.follows.filter((f) => f.steps)
    const plain = await play(pairs, c.strict, 0, want)
    const packed = await play(pairs, c.strict, 32, want)
    // Map insertion order determines the next merge and the sequence of region reads.
    const ordered = (x: typeof plain.result) => JSON.stringify(x, (_, v) => v instanceof Map ? [...v] : v)
    expect(ordered(packed.result) === ordered(plain.result)).toBe(true)
    expect(packed.submits).toBeLessThanOrEqual(plain.submits)
    if (plain.submits > 30) expect(packed.submits).toBeLessThan(0.8 * plain.submits)
    expect(packed.result.follows.map((f) => [f.p0, f.k0, f.kept])).toEqual(want.map((f) => [f.p0, f.k0, f.kept]))
    packed.result.follows.forEach(({ chain, steps, ends, kept }, i) => {
      const w = want[i]!
      expect(Object.fromEntries(chain.picks)).toEqual(w.chain!.picks)
      if (kept) {
        expect(Object.fromEntries(chain.states)).toEqual(w.chain!.states)
        expect([ends.forward, ends.backward]).toEqual([w.ends!.forward!.why, w.ends!.backward!.why])
      }
      expect(steps.map((s) => [s.q, s.state, s.cands])).toEqual(w.steps!.slice(0, kept ? undefined : steps.length).map((s) => [s.q, s.state, s.cands]))
    })
  })
})
