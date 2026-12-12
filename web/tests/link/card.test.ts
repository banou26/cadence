import { describe, expect, it } from 'vite-plus/test'

import { storage } from '../../src/device.ts'
import { cardOn } from '../../src/link/card.ts'
import { IDENTITY_MATRIX } from '../../src/seeds/host.ts'
import { recorder } from '../render/recorder.ts'

const cells = () => new Float32Array(32400)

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
