/// <reference types="node" />
import { spawnSync } from 'node:child_process'
import { join } from 'node:path'
import { expect, it } from 'vite-plus/test'

// tools/record.py makes the saved records and golden cases the tests read. Plain python3, no torch.

const python = (args: string[], input?: string) =>
  spawnSync('python3', ['-S', ...args], { input, encoding: 'utf8', maxBuffer: 64 << 20, cwd: join(import.meta.dirname, '..', 'tools') })

it('passes its own tests: a file against its run, the attempts, the noise, the refusals', { timeout: 120_000 }, () => {
  const r = python(['record_test.py'])
  expect(r.status, r.stderr).toBe(0)
  expect(r.stderr).toMatch(/\nOK( \(skipped=\d+\))?\n$/)
})

it('packs only what can hold an output: a block over 15 pixels, a piece over 1 px and over the noise', () => {
  const row = (t: number, k: number) => ({ t, 'made up': 0.01 * k, 'moved': 0.25, 'repetition': 0.5, 'blob': 1, 'ghost': 0.5, 'ghost blob': 2, 'stuck': 0.5, 'stuck blob': 3, 'torn blob': 4, 'torn twice': 9, 'carried blob': 5, 'carried lasting': 9, 'border blob': 6, 'held back': 0.5, 'held back twice': 0.5 })
  const piece = (side: number, depth: number, reading: number | null, mismatch: number) => ({ m: 1, side, start: 0, depth, reading, mismatch })
  const edge = (t: number, most: number, pieces: ReturnType<typeof piece>[] = []) => ({ t, bare: { most, count: 2 * most, depth: most ? 3 : 0, deepest: 9 }, pieces })
  const pack = (tau: number | null) => {
    const r = python(['record.py', 'pack', '-'], JSON.stringify({
      run: '1908-hand', shot: 7, frames: [100, 102], count: 3, instants: [-0.4, 0, 0.4, 0.8],
      'level-free': {
        tau, rows: [row(-0.4, 0), row(0.4, 2), row(0.8, 3)], changes: tau === null ? [[1, 12, 0]] : null,
        edges: [edge(-0.4, 15, [piece(0, 4, null, 9), piece(1, 4, 1, 9), piece(2, 4, 1.5, 2)]), edge(0.4, 16), edge(0.8, 0, [piece(3, 2, 1.5, 2.5)])],
      },
    }))
    expect(r.status, r.stderr).toBe(0)
    return JSON.parse(r.stdout) as unknown
  }
  const counts = (madeUp: number) => [madeUp, 0.25, 1, 3, 4, 5, 6]
  const rest = [[0], [counts(0.02), [16, 32, 3], []], [counts(0.03), 0, [[3, 2, 1.5, 2.5]]]]
  expect(pack(2)).toEqual({ name: '1908-7', readings: { tau: 2, outputs: [[counts(0)], ...rest], changes: [] } })
  expect(pack(null)).toEqual({ name: '1908-7', readings: { tau: null, outputs: [[counts(0), 0, [[2, 4, 1.5, 2]]], ...rest], changes: [[1, 12, 0]] } })
})
