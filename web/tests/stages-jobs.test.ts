import type { Job } from '../tools/stages-jobs.ts'

import { afterEach, describe, expect, it, vi } from 'vite-plus/test'
import { generator, jobOf, jobsOf, parseTable, pick, SEED } from '../tools/stages-jobs.ts'

const EPISODES = ['ash', 'birch', 'cedar']
// per episode 40 shots of 20 to 400 frames, back to back at 24000/1001 fps
const table = ['episode\tlib frames\tlib start s\tlib end s\tlib seconds', ...EPISODES.flatMap((e) => {
  let first = 0
  return Array.from({ length: 40 }, (_, i) => {
    const count = 20 + ((i * 37) % 381)
    const row = `${e}\t${first}-${first + count - 1}\t${(first * 1001 / 24000).toFixed(3)}\t${((first + count) * 1001 / 24000).toFixed(3)}\t0`
    first += count
    return row
  })
})].join('\n')
const videos = Object.fromEntries(EPISODES.map((e) => [e, { video: `media/${e}.mkv`, codec: 'h264' }]))

afterEach(() => { vi.restoreAllMocks() })

describe('the table of shots', () => {
  it('reads each shot\'s episode, frames and seconds', () => {
    const rows = parseTable(table)
    expect(rows).toHaveLength(120)
    expect(rows[0]).toEqual({ episode: 'ash', first: 0, last: 19, count: 20, start: 0, end: 0.834 })
  })

  it('makes a job of a named shot from its row, and refuses one the table does not have', () => {
    const rows = parseTable(table)
    const r = rows[3]!
    expect(jobOf(rows, videos, `ash:${r.first}-${r.last}`, 'named')).toEqual({
      id: `ash-${r.first}-${r.last}`, set: 'named', episode: 'ash', codec: 'h264', video: 'media/ash.mkv', start: r.start, end: r.end, first: r.first, count: r.count,
    })
    expect(() => jobOf(rows, videos, 'ash:1-2', 'named')).toThrow()
  })
})

describe('the seeded pick', () => {
  const rows = parseTable(table)
  const base: Job[] = [jobOf(rows, videos, `birch:${rows[45]!.first}-${rows[45]!.last}`, 'study')]

  it('uses no Math.random and gives the same shots for the same seed', () => {
    vi.spyOn(Math, 'random').mockImplementation(() => { throw new Error('Math.random') })
    expect(pick(rows, base, 30, SEED)).toEqual(pick(rows, base, 30, SEED))
    expect(pick(rows, base, 30, SEED + 1)).not.toEqual(pick(rows, base, 30, SEED))
  })

  it('gives the same numbers and shots on every run and machine (mulberry32, checked against a Python one)', () => {
    const random = generator(SEED)
    expect([random(), random(), random()]).toEqual([0.2526622782461345, 0.8215645840391517, 0.3987325429916382])
    expect(pick(rows, base, 6, SEED).map((r) => `${r.episode}-${r.first}-${r.last}`))
      .toEqual(['ash-2255-2300', 'birch-6480-6577', 'cedar-2855-3085', 'ash-4415-4486', 'birch-917-1195', 'cedar-2661-2854'])
  })

  it('picks none twice, none already listed, none under 24 or over 360 frames, spread over the episodes in turn', () => {
    const got = pick(rows, base, 30, SEED)
    expect(got).toHaveLength(30)
    const ids = [base[0]!.id, ...got.map((r) => `${r.episode}-${r.first}-${r.last}`)]
    expect(new Set(ids).size).toBe(31)
    for (const r of got) expect(r.count >= 24 && r.count <= 360).toBe(true)
    expect(got.map((r) => r.episode)).toEqual(Array.from({ length: 30 }, (_, i) => EPISODES[i % 3]))
  })

  it('can pick every shot from 24 to 360 frames not listed, and no more', () => {
    const eligible = rows.filter((r) => r.count >= 24 && r.count <= 360 && `${r.episode}-${r.first}-${r.last}` !== base[0]!.id)
    expect(rows.some((r) => r.count < 24) && rows.some((r) => r.count > 360)).toBe(true)
    const all = pick(rows, base, eligible.length, SEED)
    expect(new Set(all.map((r) => `${r.episode}-${r.first}`))).toEqual(new Set(eligible.map((r) => `${r.episode}-${r.first}`)))
    expect(() => pick(rows, base, eligible.length + 1, SEED)).toThrow()
  })

  it('makes the list: the base, then the named shots not in it, then seeded shots up to the total', () => {
    const named = [`ash:${rows[2]!.first}-${rows[2]!.last}`, `birch:${rows[45]!.first}-${rows[45]!.last}`]
    const jobs = jobsOf(rows, videos, base, named, 10, SEED)
    expect(jobs).toHaveLength(10)
    expect(jobs.map((j) => j.set)).toEqual(['study', 'named', ...Array<string>(8).fill('random')])
    expect(jobs[1]!.id).toBe(`ash-${rows[2]!.first}-${rows[2]!.last}`)
    expect(new Set(jobs.map((j) => j.id)).size).toBe(10)
    expect(jobs.every((j) => j.video === `media/${j.episode}.mkv`)).toBe(true)
  })
})
