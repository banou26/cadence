/// <reference types="node" />
import { readdirSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it, vi } from 'vite-plus/test'

// (pin1, step 5b) ONE MODE A SESSION: the switch's line (src/wgsl/arithmetic.ts) is written where a module's text is
// joined, and a session may ask the other mode before its first module (the worker's diagnostic ask, the harness's
// askFused). A text joined when its file is imported would keep the mode in force at import, and that session would
// compile it in the other mode than its neighbours. So no module of the library joins arithmetic.wgsl at import, and
// no module names a mode of its own but the words' (src/link/exact.ts, which run in the mode they are given) and the
// kernel words' harness (harness/kernels.ts, which runs every kernel in both modes).

const seen = vi.hoisted(() => ({ importing: true, at: [] as string[] }))

vi.mock('../../src/wgsl/arithmetic.ts', async (original) => {
  const m = await original<typeof import('../../src/wgsl/arithmetic.ts')>()
  return {
    ...m,
    arithmetic: (...args: Parameters<typeof m.arithmetic>) => {
      if (seen.importing) {
        const line = (new Error().stack ?? '').split('\n').slice(2).find((l) => l.includes('/src/') && !l.includes('arithmetic.ts'))
        seen.at.push(line?.match(/\/(src\/[^:?]+)/)?.[1] ?? 'unknown')
      }
      return m.arithmetic(...args)
    },
  }
})

const WEB = join(import.meta.dirname, '..', '..')
// every module of the library but the three workers' entries and the sound's worklet, which set their own scope's
// handler when they are imported (they join no text: the scan below reads them)
const modules = import.meta.glob(['../../src/**/*.ts', '!../../src/**/*.d.ts', '!../../src/stream/worker.ts',
  '!../../src/analyse/worker-entry.ts', '!../../src/play/worker-entry.ts', '!../../src/play/worklet.ts'])

/** the code of a file: comments and strings left out */
const code = (text: string) => text.replace(/\/\*[\s\S]*?\*\//g, '').replace(/\/\/[^\n]*/g, '').replace(/'(?:[^'\\\n]|\\.)*'/g, "''")

describe('one mode a session', () => {
  it('no module of the library joins arithmetic.wgsl when it is imported', async () => {
    const names = Object.keys(modules)
    expect(names.length, 'the glob found no module, so it proves nothing').toBeGreaterThan(80)
    for (const name of names) await modules[name]!()
    seen.importing = false
    expect(seen.at).toEqual([])
  })

  it('names a mode only in the words and in the kernel words\' harness', () => {
    const named: string[] = []
    let calls = 0
    for (const dir of ['src', 'harness']) {
      for (const path of readdirSync(join(WEB, dir), { recursive: true }) as string[]) {
        if (!path.endsWith('.ts') || path === join('wgsl', 'arithmetic.ts')) continue
        const text = code(readFileSync(join(WEB, dir, path), 'utf8'))
        for (const m of text.matchAll(/\barithmetic\(\s*(\)?)/g)) {
          calls++
          if (!m[1]) named.push(`${dir}/${path}`)
        }
      }
    }
    expect(calls, 'the scan found no join, so it proves nothing').toBeGreaterThan(30)
    expect([...new Set(named)].sort()).toEqual(['harness/kernels.ts', 'src/link/exact.ts'])
  })
})
