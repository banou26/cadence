import { describe, expect, it } from 'vite-plus/test'
import { submitsOf, summary } from '../tools/stages-submits.ts'

const submit = (where: string, kind: string, ms: number, rows = 64) => ({ type: 'diagnostic-submit', where, kind, ms, clock: 'gpu', size: { rows } })

describe('the per-submit log', () => {
  it('reads the submits of a record of tools/stages-shots.ts and of a list the harness wrote', () => {
    expect(submitsOf('a.json', { job: { id: 's1' }, submits: [submit('card', 'vote', 3)] })).toEqual([{ from: 's1', ...submit('card', 'vote', 3) }])
    expect(submitsOf('b.json', [submit('evidence', 'warpRows', 2)])).toEqual([{ from: 'b.json', ...submit('evidence', 'warpRows', 2) }])
    expect(submitsOf('c.json', { job: { id: 's2' } })).toEqual([])
  })

  it('names every submit over the bound, and each kind\'s count and longest', () => {
    const all = [
      { from: 'x', ...submit('card', 'zero+vote x2', 168.7) }, { from: 'y', ...submit('card', 'zero+vote x2', 40) },
      { from: 'y', ...submit('evidence', 'warpRows', 134.2, 64) }, { from: 'x', ...submit('evidence', 'warpRows', 100) },
    ]
    const s = summary(all, 100)
    expect(s.over.map((o) => [o.from, o.kind, o.ms])).toEqual([['x', 'zero+vote x2', 168.7], ['y', 'warpRows', 134.2]])
    expect(s.kinds).toEqual([
      { where: 'card', kind: 'zero+vote x2', count: 2, longest: 168.7, over: 1 },
      { where: 'evidence', kind: 'warpRows', count: 2, longest: 134.2, over: 1 },
    ])
  })
})
