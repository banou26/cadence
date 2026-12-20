/// <reference types="node" />
import type { TrackOps } from '../src/link/solve.ts'
import type { Diagnostic, DiagnosticAsk } from '../src/stream/messages.ts'

import { createHash } from 'node:crypto'
import { readdirSync, readFileSync, statSync } from 'node:fs'
import { join, relative } from 'node:path'
import { afterEach, describe, expect, it } from 'vite-plus/test'
import { judgeOf } from '../src/link/solve.ts'
import { arithmetic, askFused, fusedLine, fusedMode } from '../src/wgsl/arithmetic.ts'
import { askTap, canonical, h64, kindsText, tapDispatch, tapOn, tapPower, tapSha, tapStage, tapStop, tapSubmit, tapTaken, tapTakenDispatches, tapTrackOps } from '../src/stages.ts'

const sha = (text: string) => createHash('sha256').update(text).digest('hex')
const handle = (tag: string) => ({ [Symbol.toStringTag]: tag, label: String(Math.random()) })
const settled = () => new Promise((resolve) => setTimeout(resolve, 20))

afterEach(() => { tapStop(); askFused() })

describe('the canonical text', () => {
  it('gives equal text for equal values, whatever the order of keys, of a Map or of a Set', () => {
    expect(canonical({ b: 1, a: [2, 'x'] })).toBe(canonical({ a: [2, 'x'], b: 1 }))
    expect(canonical(new Map([[2, 'b'], [1, 'a']]))).toBe(canonical(new Map([[1, 'a'], [2, 'b']])))
    expect(canonical(new Set(['z', 'a']))).toBe(canonical(new Set(['a', 'z'])))
    expect(canonical(Float32Array.from({ length: 300 }, (_, i) => i))).toBe(canonical(Float32Array.from({ length: 300 }, (_, i) => i)))
  })

  it('gives unequal text for unequal values, minus zero, NaN and the infinities included', () => {
    const values: unknown[] = [
      0, -0, NaN, Infinity, -Infinity, '0', '-0', 'NaN', 'Infinity', null, undefined, [undefined], [null], [],
      {}, { a: 0 }, { a: -0 }, [0], [-0], Float32Array.of(0), Float32Array.of(-0), Float64Array.of(0), Int32Array.of(0),
      new Map([[0, 1]]), new Map([[0, -0]]), new Set([0]), new Set(['0']), 1n, '1', true, 'true', 0.1, Math.fround(0.1),
      Float32Array.from({ length: 65 }, () => 0), Float32Array.from({ length: 65 }, (_, i) => (i === 64 ? -0 : 0)),
      Float32Array.from({ length: 66 }, () => 0), Uint8Array.from({ length: 260 }, () => 0),
    ]
    const texts = values.map((v) => canonical(v))
    expect(new Set(texts).size).toBe(values.length)
    expect(texts[1]).not.toBe(texts[0])
    expect(JSON.stringify(-0)).toBe(JSON.stringify(0))
  })

  it('lists a typed array of 64 entries and gives one of 65 as its length and a word of its bytes', () => {
    const short = JSON.parse(canonical(Float32Array.from({ length: 64 }, (_, i) => i / 4)))
    expect(short.$Float32Array).toHaveLength(64)
    const long = Float32Array.from({ length: 65 }, (_, i) => i / 4)
    expect(JSON.parse(canonical(long))).toEqual({ $Float32Array: { n: 65, h64: h64(long) } })
  })

  it('never writes a GPU handle: two handles give the same text', () => {
    expect(canonical({ cells: handle('GPUBuffer') })).toBe(canonical({ cells: handle('GPUBuffer') }))
    expect(canonical({ cells: handle('GPUBuffer') })).not.toContain('label')
  })

  it('refuses a key that could be read as one of its own marks, and a cycle', () => {
    expect(() => canonical({ $Map: [] })).toThrow()
    const loop: Record<string, unknown> = {}
    loop.self = loop
    expect(() => canonical(loop)).toThrow()
  })

  it('reads as JSON, numbers as the shortest text that gives them back', () => {
    const v = { x: 0.1 + 0.2, y: [1e21, 5e-324, Math.fround(1 / 3)], s: 'a "b"' }
    expect(JSON.parse(canonical(v))).toEqual(v)
  })
})

describe('the 64-bit word of a typed array', () => {
  it('is of its bytes: minus zero and zero differ, a view gives the word of the bytes it sees', () => {
    expect(h64(Float32Array.of(-0))).not.toBe(h64(Float32Array.of(0)))
    const whole = Uint8Array.from({ length: 100 }, (_, i) => i)
    expect(h64(whole.subarray(10, 90))).toBe(h64(whole.slice(10, 90)))
    expect(h64(whole)).toMatch(/^[0-9a-f]{16}$/)
  })

  it('changes with each byte, whichever one it is', () => {
    const bytes = new Uint8Array(16)
    const words = new Set([h64(bytes)])
    for (let i = 0; i < bytes.length; i++) {
      const one = bytes.slice()
      one[i] = 1
      words.add(h64(one))
    }
    expect(words.size).toBe(17)
  })
})

describe('the SHA-256 of bytes', () => {
  it('reads a view of shared memory as its bytes, and the bytes when it is called', async () => {
    const shared = new Uint8Array(new SharedArrayBuffer(8)).fill(7)
    const plain = new Uint8Array(8).fill(7)
    const later = tapSha(plain)
    plain.fill(0)
    expect(await tapSha(shared)).toBe(createHash('sha256').update(Buffer.from([7, 7, 7, 7, 7, 7, 7, 7])).digest('hex'))
    expect(await later).toBe(await tapSha(shared))
  })
})

describe('the tap off', () => {
  it('posts nothing, reads nothing of a stage it is given and opens the default adapter', async () => {
    let reads = 0
    const value = new Proxy({}, { get: () => { reads++; return 1 }, ownKeys: () => { reads++; return [] } })
    tapStage('shot', value)
    tapSubmit({ where: 'card', kind: 'vote', size: { motions: 1 }, ms: 1, clock: 'gpu' })
    await settled()
    expect(tapOn()).toBe(false)
    expect(reads).toBe(0)
    expect(tapPower()).toBe('default')
  })

  it('with an ask that leaves it off posts nothing, and opens the adapter asked', async () => {
    const posted: unknown[] = []
    askTap({ type: 'diagnostic-stages', on: false, power: 'low-power' }, (m) => posted.push(m))
    tapStage('shot', { a: 1 })
    tapSubmit({ where: 'card', kind: 'vote', size: { motions: 1 }, ms: 1, clock: 'gpu' })
    await settled()
    expect(tapOn()).toBe(false)
    expect(tapPower()).toBe('low-power')
    expect(posted).toEqual([])
  })

  it('makes the fused step the mode asked for the whole session, and leaves it where none or another is asked', () => {
    // (pin1, step 5b) the worker's one way to the other mode: its diagnostic ask, taken by askTap (src/stream/worker.ts)
    expect(fusedMode()).toBe('card')
    askTap({ type: 'diagnostic-stages', on: false, fused: 'exact' }, () => {})
    expect(fusedMode()).toBe('exact')
    expect(arithmetic().startsWith(fusedLine('exact') + '\n')).toBe(true)
    askTap({ type: 'diagnostic-stages', on: true, fused: 'card' }, () => {})
    expect(fusedMode()).toBe('card')
    // (pin1, step 5c; step 5b's verifier V1) an ask without fused, another value, and tapStop leave the mode as asked
    askTap({ type: 'diagnostic-stages', on: false, fused: 'exact' }, () => {})
    askTap({ type: 'diagnostic-stages', on: false, power: 'low-power' }, () => {})
    expect(fusedMode(), 'an ask without fused leaves the mode').toBe('exact')
    askTap({ type: 'diagnostic-stages', on: false, fused: 'EXACT' } as unknown as DiagnosticAsk, () => {})
    expect(fusedMode(), 'another value leaves the mode').toBe('exact')
    tapStop()
    expect(fusedMode(), 'tapStop leaves the mode').toBe('exact')
    askTap({ type: 'diagnostic-stages', on: true, fused: 'card' }, () => {})
    askTap({ type: 'diagnostic-stages', on: true }, () => {})
    tapStop()
    expect(fusedMode()).toBe('card')
    // a worker's first ask without fused: the default
    askFused()
    askTap({ type: 'diagnostic-stages', on: true }, () => {})
    expect(fusedMode(), 'no ask at all is the default').toBe('card')
  })

  it('is what the worker does with its diagnostic ask, and the only thing', () => {
    const worker = readFileSync(join(import.meta.dirname, '..', 'src', 'stream', 'worker.ts'), 'utf8')
    expect(worker).toContain("if (data.type === 'diagnostic-stages') {\n    askTap(data, (m) => initial.postMessage(m, []))\n  } else")
    expect(worker).not.toMatch(/askFused/)
  })
})

describe('the tap on', () => {
  it('posts each stage with its order, its canonical text and that text\'s SHA-256, and each submit with its own order', async () => {
    const posted: { type: string, seq: number, stage?: string, text?: string, hash?: string }[] = []
    askTap({ type: 'diagnostic-stages', on: true }, (m) => posted.push(m))
    expect(tapOn()).toBe(true)
    expect(tapPower()).toBe('default')
    tapStage('shot', { b: 2, a: 1 })
    tapSubmit({ where: 'evidence', kind: 'noiseDiff', size: { rows: 64 }, ms: 0.5, clock: 'gpu' })
    tapStage('decision', { converted: false })
    await settled()
    const stages = posted.filter((m) => m.type === 'diagnostic-stage').sort((x, y) => x.seq - y.seq)
    expect(stages.map((m) => [m.seq, m.stage])).toEqual([[1, 'shot'], [2, 'decision']])
    expect(stages[0]!.text).toBe('{"a":1,"b":2}')
    for (const m of stages) expect(m.hash).toBe(sha(m.text!))
    expect(posted.filter((m) => m.type === 'diagnostic-submit').map((m) => m.seq)).toEqual([1])
    tapStop()
    expect(tapOn()).toBe(false)
    expect(tapPower()).toBe('default')
  })

  it('posts a stage whose value cannot be written as an error text, and goes on', async () => {
    const posted: Diagnostic[] = []
    askTap({ type: 'diagnostic-stages', on: true }, (m) => posted.push(m))
    const loop: Record<string, unknown> = {}
    loop.self = loop
    tapStage('chains', loop)
    await settled()
    expect(posted[0]!.type === 'diagnostic-stage' && JSON.parse(posted[0]!.text)).toHaveProperty('$error')
  })
})

describe('the tracks\' notes', () => {
  // (pin1-1, the repair) the card groups the votes and strict readings into submits by its measured time
  // (src/link/card.ts quickReadings, votesPerSubmit; src/link/tracks.ts strictPace), so one run reads a trailing answer
  // of a group where another asks it alone, or never asks it. `tracks.votes` holds what the host READ, sorted:
  // a function of the shot. `tracks.asked` holds the calls as the card was asked them: a diagnostic.
  const T = (x: number) => [1, 0, x, 0, 1, 0, 0, 0, 1]
  const answer = (j: { q: number, base: number[] | null }) => [0, 0.9, 0.2, 0.5 + (j.base ? 0.125 : 0) + j.q / 64]
  const held = (j: { q: number, m: number[] }) => 1 + j.q / 8 + j.m[2]! / 64
  /** Ops whose grouped reads answer `group` jobs at once (at least the jobs required), each answer of its question. */
  const opsOf = (group: number): TrackOps<number> => ({
    vote: async (q, _r, m, base) => answer({ q, base }),
    votes: async (jobs, required) => jobs.slice(0, Math.max(required, Math.min(group, jobs.length))).map(answer),
    strict: async (jobs, required, kind) => jobs.slice(0, Math.max(required, Math.min(group, jobs.length))).map((j) => (kind === 'held' ? held(j) : j.q / 16)),
    holds: async (q, _r, m) => held({ q, m }),
    redrawnShare: async (q) => q / 16,
    refined: async (_q, _r, m) => m, measure: async (jobs) => jobs.map((j) => j.init), search: async () => null,
    carry: (r) => r, heldOf: async (q) => q, times: (_a, b) => b,
  })
  /** The host's reads of one step: judgeOf (src/link/solve.ts) off its expected place, then motionsOf's held readings
   * (solve.ts, the pick, its nearest and the candidates read only where the pick held under half its nearest). */
  const notesOf = async (group: number) => {
    const posted: Diagnostic[] = []
    askTap({ type: 'diagnostic-stages', on: true }, (m) => posted.push(m))
    const ops = tapTrackOps(opsOf(group))
    expect(await judgeOf(ops, 3, 0, T(3), Array.from({ length: 8 }, () => 0), 0)).toBe('move')
    const jobs = [{ q: 4, region: 0, m: T(0) }, { q: 5, region: 0, m: T(1) }, { q: 4, region: 0, m: T(2) }, { q: 4, region: 0, m: T(5) }]
    const g = await ops.strict!(jobs, 2, 'held')
    expect(2 * g[0]! < g[1]!).toBe(false)
    const h = g[2] ?? await ops.holds(4, 0, T(2))
    expect(h).toBe(held(jobs[2]!))
    tapTaken('tracks.votes', 'tracks.asked')
    await settled()
    tapStop()
    const text = (s: string) => posted.find((m) => m.type === 'diagnostic-stage' && m.stage === s) as { text: string } | undefined
    return { votes: text('tracks.votes')?.text, asked: text('tracks.asked')?.text }
  }

  it('hold what the host read, whatever the card grouped: one answer a question read, sorted', async () => {
    const alone = await notesOf(1), grouped = await notesOf(16)
    expect(grouped.votes).toBe(alone.votes)
    expect(grouped.asked).not.toBe(alone.asked)
    const read = (JSON.parse(alone.votes!) as unknown[]).map((r) => JSON.stringify(r))
    // judgeOf read two votes, the strict readings three of the four asked; each entry's text (as JSON writes it, the
    // canonical text's keys already sorted) in order
    expect(read.map((r) => (JSON.parse(r) as { op: string }).op).sort()).toEqual(['held', 'held', 'held', 'vote', 'vote'])
    expect(read).toEqual([...read].sort())
  })
})

describe('the per-submit kind log', () => {
  it('names a submit by its kinds in order, a run of one kind once with its count', () => {
    expect(kindsText(['warpRows', 'warpRows', 'warpRows', 'noiseDiff', 'warpRows'])).toBe('warpRows x3+noiseDiff+warpRows')
    expect(kindsText([])).toBe('')
  })

  it('names a card\'s submit by the entry points queued, counts their dispatches and workgroups, and empties the queue', () => {
    const queued = new Map()
    tapDispatch(queued, 'zero', 1)
    tapDispatch(queued, 'vote', 60 * 135 * 2)
    tapDispatch(queued, 'vote', 60 * 135)
    expect(tapTakenDispatches(queued)).toEqual({ kind: 'zero+vote x2', size: { dispatches: 3, workgroups: 1 + 3 * 60 * 135 } })
    expect(queued.size).toBe(0)
    expect(tapTakenDispatches(queued).kind).toBe('copy')
  })
})

// Every use of the tap in the library stands behind the one test of the flag, on its own line or as the block it
// opens: an argument is never made, read back or hashed with the tap off. A call this scan cannot see guarded fails.
describe('every call of the tap in src/ is guarded', () => {
  const ROOT = join(import.meta.dirname, '..', 'src')
  const files = (dir: string): string[] => readdirSync(dir).flatMap((name) => {
    const path = join(dir, name)
    return statSync(path).isDirectory() ? files(path) : path.endsWith('.ts') ? [path] : []
  })
  // every value src/stages.ts exports, but the flag, the adapter asked, the ask itself and a constant: a call, or a
  // helper handed on (`tracks.map(trackValue)`), builds or posts a stage
  const FREE = new Set(['tapOn', 'tapPower', 'askTap', 'tapStop', 'LISTED'])
  const names = [...readFileSync(join(ROOT, 'stages.ts'), 'utf8').matchAll(/^export const (\w+)/gm)].map((m) => m[1]!).filter((n) => !FREE.has(n))
  const CALL = new RegExp(`\\b(${names.join('|')})\\b`)
  const uses = (line: string) => !/^\s*(import|\/\/|\*|\/\*)/.test(line) && CALL.test(line)
  const unguarded = (text: string) => {
    const out: number[] = []
    const open: number[] = []
    let depth = 0
    text.split('\n').forEach((line, i) => {
      if (uses(line) && !/\bif \(tapOn\(\)\)|\btapOn\(\) \?/.test(line.slice(0, line.search(CALL))) && !open.length) out.push(i + 1)
      const opens = /\bif \(tapOn\(\)\) \{\s*$/.test(line)
      for (const c of line) {
        if (c === '{') depth++
        if (c === '}') {
          depth--
          if (open.length && depth < open.at(-1)!) open.pop()
        }
      }
      if (opens) open.push(depth)
    })
    return out
  }

  it('finds the calls it checks, in every file that taps', () => {
    expect(names).toEqual(expect.arrayContaining(['tapStage', 'tapSubmit', 'tapRead', 'h64', 'canonical', 'chainsValue', 'trackValue', 'kindsText', 'tapTrackOps']))
    const calls = files(ROOT).filter((f) => !f.endsWith('stages.ts')).filter((f) => readFileSync(f, 'utf8').split('\n').some(uses))
    expect(calls.map((f) => relative(ROOT, f)).sort()).toEqual([
      'analyse/shadow.ts', 'gate/evidence.ts', 'link/card.ts', 'link/measure.ts', 'link/solve.ts', 'link/tracks.ts', 'scout/index.ts',
      'seeds/index.ts', 'stream/measure.ts', 'stream/run.ts',
    ])
  })

  it('a call outside a guard is refused by the scan', () => {
    expect(unguarded('const a = 1\ntapStage(\'x\', a)\n')).toEqual([2])
    expect(unguarded('if (tapOn()) tapStage(\'x\', 1)\nif (tapOn()) {\n  tapStage(\'y\', 2)\n}\ntapStage(\'z\', 3)\n')).toEqual([5])
    expect(unguarded('const o = tapOn() ? tapTrackOps(ops) : ops\nconst p = on ? tapTrackOps(ops) : ops\n')).toEqual([2])
  })

  it('refuses a stage value built outside a guard, whatever helper of the tap builds it', () => {
    expect(unguarded('(words ??= new Map()).set(p.q, h64(table))\nif (tapOn()) (w ??= new Map()).set(p.q, h64(table))\n')).toEqual([1])
    expect(unguarded('const w = chainsValue(ch)\nif (tapOn()) tapStage(\'chains\', w)\n')).toEqual([1])
    expect(unguarded('const t = tracks.map(trackValue)\nconst k = kindsText(kinds)\nconst c = canonical(v)\n')).toEqual([1, 2, 3])
    expect(unguarded('const power = tapPower()\nif (tapOn()) x()\naskTap(ask, post)\n')).toEqual([])
  })

  // the scan matches the helpers by their names: an import under another name, or of the whole module, would hide a use
  const renamed = (text: string) => [...text.matchAll(/import\s+(?:type\s+)?([^;'"]*?)\s+from\s+'[^']*\/stages\.ts'/g)]
    .some((m) => /\bas\b|\*/.test(m[1]!))

  it('refuses an import of the tap under another name', () => {
    expect(renamed("import { h64, tapOn } from '../stages.ts'\nimport type { Dispatched } from '../stages.ts'\n")).toBe(false)
    expect(renamed("import { h64 as hx } from '../stages.ts'\n")).toBe(true)
    expect(renamed("import {\n  tapOn,\n  h64 as hx,\n} from '../stages.ts'\n")).toBe(true)
    expect(renamed("import * as tap from '../stages.ts'\n")).toBe(true)
    expect(renamed("import { join as j } from 'node:path'\nimport { tapOn } from '../stages.ts'\n")).toBe(false)
  })

  it('has no import of the tap under another name in the library', () => {
    const found = files(ROOT).filter((f) => renamed(readFileSync(f, 'utf8'))).map((f) => relative(ROOT, f))
    expect(found).toEqual([])
  })

  it('has every call of every file of the library guarded', () => {
    const found = files(ROOT).filter((f) => !f.endsWith('stages.ts')).flatMap((f) => unguarded(readFileSync(f, 'utf8')).map((line) => `${relative(ROOT, f)}:${line}`))
    expect(found).toEqual([])
  })
})
