/// <reference types="node" />
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vite-plus/test'

import { endedWith } from '../../src/analyse/weak.ts'
import { endedLine, exactLine, NO_ADAPTER, NO_WEBGPU, recordLine, sayOf, shadowAsked, webgpuMissing } from '../../src/play/say.ts'
import { parse } from '../../src/record/index.ts'
import { recordText } from '../cases.ts'

// What the owner's page says a person when it cannot go on (src/play/say.ts, band1): one plain sentence, no stack.

describe('the page\'s plain sentences', () => {
  it('no WebGPU, or no adapter: said before anything starts', async () => {
    expect(await webgpuMissing(undefined, 'default')).toBe(NO_WEBGPU)
    const none = { requestAdapter: async () => null } as unknown as GPU
    expect(await webgpuMissing(none, 'default')).toBe(NO_ADAPTER)
    const fails = { requestAdapter: async () => { throw new Error('blocked') } } as unknown as GPU
    expect(await webgpuMissing(fails, 'default')).toBe(NO_ADAPTER)
    let asked: unknown
    const one = { requestAdapter: async (o: unknown) => { asked = o; return {} } } as unknown as GPU
    expect(await webgpuMissing(one, 'low-power')).toBeUndefined()
    expect(asked).toEqual({ powerPreference: 'low-power' })
  })

  it('every error the page can meet, as a sentence that says what to do', () => {
    const say = (m: string) => sayOf(m, 'ep.mkv')
    // Firefox's own words, as the owner met them
    expect(say('can\'t access property "requestAdapter", navigator.gpu is undefined\nopen@http://127.0.0.1:4560/src/device.ts:35')).toBe(NO_WEBGPU)
    expect(say('no adapter for default\nopen@x')).toBe(NO_ADAPTER)
    expect(say('mkv: the video track is V_AV1: only HEVC and H.264 are read')).toBe('"ep.mkv" has V_AV1 video, which this page does not read: it plays HEVC and H.264 video in .mkv files.')
    expect(say('mkv: no video track')).toBe('"ep.mkv" has no video track: choose the episode\'s video file.')
    expect(say('mkv: a bad variable length integer\n at x')).toBe('"ep.mkv" cannot be read as a Matroska video: choose the episode\'s .mkv file.')
    expect(say('RangeError: Offset is outside the bounds of the DataView')).toBe('"ep.mkv" cannot be read as a Matroska video: choose the episode\'s .mkv file.')
    expect(say('codec: hev1.2.4.L120.90, which this browser\'s video decoder refuses')).toBe('This browser cannot decode the video of "ep.mkv" (hev1.2.4.L120.90): open it in Chrome or Edge on a machine that decodes it in hardware.')
    expect(say('record: shot 3 overlaps the one before')).toBe('The record given with "ep.mkv" cannot be used (shot 3 overlaps the one before): drop the video alone, or with its own record.')
    expect(say('unknown record version 3')).toBe('The record given with "ep.mkv" cannot be used (unknown record version 3): drop the video alone, or with its own record.')
    expect(say('device lost: destroyed GPU lost again')).toBe('The GPU stopped answering and the page could not start it again: reload the page.')
    // follow1: what the worker posts when the player cannot be started again after a lost device, and an error's name
    expect(say('GPU lost and not started again: no adapter for default')).toBe('The GPU stopped answering and the page could not start it again: reload the page.')
    expect(say('Error: no adapter for default')).toBe(NO_ADAPTER)
    expect(say('something else\n at y')).toBe('The page stopped while playing "ep.mkv" (something else): reload the page and choose the file again.')
    for (const m of ['a\nb\nc', 'mkv: x\n@y']) expect(say(m)).not.toMatch(/\n|@/)
  })
})

// (link3) the card's arithmetic check on the page's line (play/main.ts): shown only when the check failed or could not
// run, never on a card that passed it
describe('the page\'s line on the card\'s arithmetic check', () => {
  it('nothing when the check passed or did not run; that it failed, or could not run, and why, else', () => {
    expect(exactLine(undefined)).toBe('')
    expect(exactLine({ ran: true })).toBe('')
    expect(exactLine({ ran: true, why: 'the card\'s arithmetic is not exact (a sum (1 + 2))' })).toBe('the card\'s arithmetic check failed, so the tab\'s own linking stays off (the card\'s arithmetic is not exact (a sum (1 + 2))); ')
    expect(exactLine({ ran: false, why: 'exact arith: error 452:13 expected' })).toBe('the card\'s arithmetic check could not run, so the tab\'s own linking stays off (exact arith: error 452:13 expected); ')
  })
})

// (wire3, the review of 5c6c457, 8) an analysis ended by its speed with the tab's own analysis on: that analysis's
// time is said, not the GPU's
describe('the page\'s words for an analysis that ended', () => {
  it('the seeds\' cost, its speed: the GPU too slow; its speed with the tab\'s own analysis on: that analysis', () => {
    expect(endedLine('the seeds cost 50.0 ms a frame on the GPU\'s clock, a frame lasts 41.7')).toBe('analysis: off, this GPU is too slow')
    expect(endedLine('its speed was 0.40 and 0.30 of play over two windows')).toBe('analysis: off, this GPU is too slow')
    expect(endedLine('its speed was 0.40 and 0.30 of play over two windows, the tab\'s own analysis on')).toMatch(/^analysis: off, the tab's own analysis \(shadow\) is too slow here/)
    expect(endedLine('the probe did not reach the seeds (stopped)')).toBe('analysis: off (the probe did not reach the seeds (stopped))')
  })
})

// (wire3, the review of 5c6c457, 10) the page's switch of the shadow: off unless `?shadow=1` exactly
describe('the page\'s shadow switch', () => {
  it('off with no query, any other value, or another key; on for shadow=1', () => {
    for (const q of ['', '?power=low-power', '?shadow=0', '?shadow=true', '?shadow=01', '?shadow=', '?shadows=1']) expect(shadowAsked(q)).toBe(false)
    expect(shadowAsked('?shadow=1')).toBe(true)
    expect(shadowAsked('?power=low-power&shadow=1')).toBe(true)
  })
})

// (wire3, the review of 7af19b1, B5) the analyst's words with the page's own `?shadow=1` reach the page's sentence
describe('the analyst\'s end with the shadow on, as the page says it', () => {
  it('its speed with the shadow on (true or every): the tab\'s own analysis; the seeds\' cost: the GPU; off: the GPU', () => {
    const speed = 'its speed was 0.40 and 0.30 of play over two windows'
    expect(endedLine(endedWith(speed, true))).toMatch(/^analysis: off, the tab's own analysis \(shadow\) is too slow here/)
    expect(endedLine(endedWith(speed, false))).toBe('analysis: off, this GPU is too slow')
    expect(endedLine(endedWith('the seeds cost 50.0 ms a frame on the GPU\'s clock, a frame lasts 41.7', true))).toBe('analysis: off, this GPU is too slow')
  })
})

describe('the page\'s words about the record (held1)', () => {
  it('names the run and the policy of a reference\'s record of 11 Dec on, and says nothing of one before', () => {
    const tb = parse(readFileSync(join(import.meta.dirname, '..', 'golden', 'record-tb.json'), 'utf8'))
    expect(recordLine(tb)).toBe('record: run 1905-20261212-1012-tongari-boushi-no-atelier-01-1209-land-ge-default, made under the policy every check skip, the edge from 8 px, the original past 50% held; ')
    expect(recordLine(tb, true)).toMatch(/^the reference's analysis: run 1905-/)
    expect(recordLine(parse(recordText('ep')))).toBe('')
    expect(recordLine(undefined)).toBe('')
  })
})
