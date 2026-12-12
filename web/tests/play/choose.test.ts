/// <reference types="node" />
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vite-plus/test'

import { choose } from '../../src/play/choose.ts'
import { parse } from '../../src/record/index.ts'

// What the owner's page plays for the files a person gives it (src/play/choose.ts, band1).

const golden = (f: string) => readFileSync(join(import.meta.dirname, '..', 'golden', f), 'utf8')
const oracleEp = golden('oracle-ep.json'), recordEp = golden('record-ep.json'), recordYs = golden('record-ys.json')
const ep = parse(recordEp).media.name, ys = parse(recordYs).media.name
const known = [recordEp, recordYs], oracles = [oracleEp]
const json = (name: string, text: string) => ({ name, text })

describe('what the page plays', () => {
  it('the episode alone: the analyst makes its record from the oracle, starting empty', () => {
    expect(parse(oracleEp).media.name).toBe(ep)
    const c = choose([ep], [], known, oracles)
    if (c.video === undefined) throw new Error('no video')
    expect(c.oracle).toBe(oracleEp)
    const r = parse(c.record!)
    expect(r.shots).toEqual([])
    expect(r.made.by).toBe('tab')
    expect(r.media).toEqual(parse(oracleEp).media)
    expect(c.plain).toBeUndefined()
    expect(c.unused).toEqual([])
  })

  it('the episode with its record: the record given plays, and no analyst runs', () => {
    const c = choose(['r.json', ep], [json('r.json', recordEp)], [], oracles)
    expect(c.video === ep && c.record).toBe(recordEp)
    expect(c.video === ep && c.oracle).toBeUndefined()
  })

  it('a record with an uppercase extension is never chosen as the video', () => {
    const c = choose(['r.JSON', ep], [json('r.JSON', recordEp)], [], oracles)
    expect(c.video).toBe(ep)
    expect(c.video === ep && c.record).toBe(recordEp)
  })

  it('an unreadable record leaves the other files usable and says which one failed', () => {
    const c = choose([ep, 'bad.json', 'good.json'], [{ name: 'bad.json', text: undefined }, json('good.json', recordEp)], [], oracles)
    if (c.video === undefined) throw new Error('no video')
    expect(c.record).toBe(recordEp)
    expect(c.unused).toEqual(['Could not read "bad.json"'])
  })

  it('a file with no oracle: a record the page knows of its name', () => {
    const c = choose([ys], [], known, oracles)
    expect(c.video === ys && c.record).toBe(recordYs)
    expect(c.video === ys && c.oracle).toBeUndefined()
  })

  it('a record given wins over the one the page knows', () => {
    const mine = JSON.stringify({ ...JSON.parse(recordYs), made: { by: 'reference', commit: 'mine', run: '' } })
    const c = choose([ys, 'mine.json'], [json('mine.json', mine)], known, oracles)
    expect(c.video === ys && c.record).toBe(mine)
  })

  it('a file the page does not know: the original, and why', () => {
    const c = choose(['mine.mkv'], [], known, oracles)
    expect(c.video === 'mine.mkv' && c.record).toBeUndefined()
    expect(c.video === 'mine.mkv' && c.oracle).toBeUndefined()
    expect(c.video === 'mine.mkv' && c.plain).toBe('"mine.mkv" plays as the original: there is no record of it, and the tab cannot yet judge a shot by itself')
  })

  it('a record of another file, or a .json that is no record: said and not used; the episode is still analysed', () => {
    const c = choose([ep, 'ys.json', 'x.json', 'y.json'], [json('ys.json', recordYs), json('x.json', '{"a": 1}'), json('y.json', 'not json')], known, oracles)
    if (c.video === undefined) throw new Error('no video')
    expect(c.oracle).toBe(oracleEp)
    expect(c.unused).toEqual([
      `"ys.json" is not used: it is the record of "${ys}", not of "${ep}"`,
      '"x.json" is not used: it is not a record of this player',
      '"y.json" is not used: it is not a record of this player (not JSON)',
    ])
  })

  it('no video among the files: one plain sentence', () => {
    expect(choose(['r.json'], [json('r.json', recordEp)], known, oracles)).toEqual({ video: undefined, say: 'No video file among those given: choose the video itself (an .mkv), with its record if you have one.' })
  })
})
