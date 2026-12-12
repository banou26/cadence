import { describe, expect, it } from 'vite-plus/test'

import { storage } from '../../src/device.ts'
import { cardOn } from '../../src/link/card.ts'
import { IDENTITY_MATRIX } from '../../src/seeds/host.ts'
import { recorder } from '../render/recorder.ts'

const cells = () => new Float32Array(32400)

describe('motion votes in one read', () => {
  it('uses disjoint totals and motions, checks both limits before encoding and waits once', async () => {
    const r = recorder({ timestamps: true })
    const frame = storage(r.g.device, 16)
    const card = await cardOn(r.g, [frame, frame], 0.02, cells, undefined, () => undefined)
    const region = card.put(cells())
    const question = (n: number) => ({ q: 0, region, asks: [{ seen: region, base: null, ms: Array.from({ length: n }, () => IDENTITY_MATRIX) }] })
    expect(await card.askMany([])).toEqual([])
    await expect(card.askMany([question(16), question(15)])).rejects.toThrow(/slot/)
    await expect(card.askMany([{ q: 0, region, asks: Array.from({ length: 1025 }, () => question(0).asks[0]!) }])).rejects.toThrow(/matrices/)
    expect(r.calls.some((c) => c.startsWith('beginComputePass'))).toBe(false)
    const answers = await card.askMany([question(0), question(15), question(14)])
    expect(answers.map((a) => a.answers[0]!.length)).toEqual([0, 15, 14])
    expect(card.last.groups.map((g) => g[0]!.length)).toEqual([0, 15, 14])
    expect(card.stats).toMatchObject({ submits: 1, reads: 1, awaited: 1, paced: 1, timed: 1, asks: 3, readBytes: 32 * 64 + 16 })
    card.destroy()
    frame.destroy()
    expect(r.made.filter((b) => !b.destroyed)).toEqual([])
  })
})

describe('the regions of a follow', () => {
  it('drops the unobserved carry of a rejected chain before its buffer is reused', async () => {
    const r = recorder({ timestamps: true })
    const card = await cardOn(r.g, [], 0.02, cells, undefined, () => undefined)
    const seed = card.decisive(0, 1)
    const old = card.carry(seed, IDENTITY_MATRIX)
    const buffer = card.bufferOf(old)
    await card.settle([])
    expect(card.stats.submits).toBe(0)
    expect(card.stats.paced).toBe(0)
    const next = card.put(cells())
    expect(card.bufferOf(next)).toBe(buffer)
    expect(card.bufferOf(seed)).not.toBe(buffer)
    await card.settle([next])
    expect(await card.region(next)).toHaveLength(32400)
    expect(card.stats.submits).toBe(1)
    expect(card.stats.reads).toBe(1)
    expect(card.stats.timed).toBe(0)
    card.destroy()
    expect(r.made.filter((b) => !b.destroyed)).toEqual([])
  })

  it('releases queued uniforms when the player cancels before a submit', async () => {
    const r = recorder({ timestamps: true })
    const frame = storage(r.g.device, 16)
    const card = await cardOn(r.g, [frame, frame], 0.02, cells, undefined, () => { throw new Error('left') })
    const region = card.carry(card.decisive(0, 1), IDENTITY_MATRIX)
    await expect(card.ask(0, region, [{ seen: region, base: null, ms: [IDENTITY_MATRIX] }])).rejects.toThrow('left')
    card.destroy()
    frame.destroy()
    expect(r.made.filter((b) => !b.destroyed)).toEqual([])
  })
})
