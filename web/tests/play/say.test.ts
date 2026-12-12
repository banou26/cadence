/// <reference types="node" />
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vite-plus/test'

import type { Value } from '../../src/play/setting.ts'
import type { Record as Film } from '../../src/record/index.ts'

import { endedWith } from '../../src/analyse/weak.ts'
import { ACT_WORDS, CARRIED_SHOT, CHECK_WORDS, DEEP_WORDS, endedLine, exactLine, FALLBACK_WORDS, NO_ADAPTER, NO_WEBGPU, playLine, recordLine, sayOf, shadowAsked, webgpuMissing } from '../../src/play/say.ts'
import { choicesOf, playOf, settingLine, START, WORDS } from '../../src/play/setting.ts'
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
    expect(recordLine(tb)).toBe('record: run 1905-20261212-1012-tongari-boushi-no-atelier-01-1209-land-ge-default, made with Skip for every check, frame edge from 8 px, original if over 50% skipped; ')
    expect(recordLine(tb, true)).toMatch(/^the reference's analysis: run 1905-/)
    expect(recordLine(parse(recordText('ep')))).toBe('')
    expect(recordLine(undefined)).toBe('')
    expect(recordLine({ made: { by: 'tab', commit: 'shadow', run: '' }, policy: tb.policy })).toBe('')
    expect(recordLine({ ...tb, policy: { ...tb.policy!, edge: 'keep', blob: 'shot', stuck: 'shot', torn: 'shot', carried: 'shot', dragged: 'shot', held_share: 1 } }))
      .toContain('Show (Frame edge), Whole shot original (Made-up pixels, Stuck pixels, Torn pixels, Motion taken back), Shot original if a drawing is carried over two frame pairs, frame edge from 8 px')
  })
})

// flags1 F3: the page's words for the setting and the play. The owner's word for an output the setting does not
// convert is "skipped"; no text a viewer reads says held, policy, gate or fell back, and keep never reads as perfect
describe('the page\'s words for the setting (flags1 F3)', () => {
  const golden = (name: string) => parse(readFileSync(join(import.meta.dirname, '..', 'golden', name), 'utf8'))
  const readings = golden('record-ep-readings.json'), greyed = golden('record-ep-default.json')
  const line = (r: Film, value: Value) => { const p = playOf(r, { ...START, value }); return settingLine(r, p.values, p.numbers) }
  const JARGON = /held|policy|gate|fell back|fallen back|perfect|\b(blob|dragged|carried (keep|shot))\b/i

  it('the reference episode with its readings: each value, its numbers for the whole record, wrong frames shown under keep', () => {
    expect(choicesOf(readings)).toEqual(['skip', 'whole', 'keep', 'none', 'each'])
    expect(line(readings, 'skip')).toBe('setting: skip wrong frames: shots converted 9 of 11 tried, frames skipped 58, shots over the skip limit 0')
    expect(line(readings, 'keep')).toBe('setting: converted wherever it can be, wrong frames shown: shots converted 9 of 11 tried, frames skipped 0, wrong frames shown 58 (not the record\'s own)')
    expect(line(readings, 'whole')).toBe('setting: whole shot original if a frame is wrong: shots converted 7 of 11 tried, frames skipped 0 (not the record\'s own)')
    expect(line(readings, 'none')).toBe('setting: no conversion (not the record\'s own)')
    // the record's own is not offered for a record of skip's: it plays as skip
    expect(line(readings, 'record')).toBe(line(readings, 'skip'))
  })

  it('a record the setting cannot decide again: its own and none offered, and nothing else', () => {
    expect(choicesOf(greyed)).toEqual(['record', 'none'])
    expect(line(greyed, 'skip')).toBe('setting: the record\'s own')
    expect(line(greyed, 'keep')).toBe('setting: the record\'s own')
    expect(line(greyed, 'none')).toBe('setting: no conversion')
  })

  it('the record\'s own listed only for a record of another policy', () => {
    const other = { ...readings, policy: { ...readings.policy!, edge_deep: 4 } }
    expect(choicesOf(other)).toEqual(['skip', 'whole', 'keep', 'none', 'record', 'each'])
    expect(choicesOf({ ...readings, policy: { ...readings.policy!, edge: 'keep', blob: 'keep', stuck: 'keep', torn: 'keep', carried: 'keep', dragged: 'keep' } })).not.toContain('record')
  })

  it('the play\'s numbers: frames skipped and shots left at source timing', () => {
    expect(playLine({ converted: [44, 45], fellBack: [], totals: { held: 2 } })).toBe('shots converted 2 (frames skipped 2), shots the player kept original 0')
    expect(playLine({ converted: [], fellBack: [{ shot: 40, why: 'behind' }, { shot: 41, why: 'unreadable' }], totals: { held: 0 } })).toBe('shots converted 0 (frames skipped 0), shots the player kept original 2 (40: behind, 41: unreadable)')
  })

  it('no word a viewer reads says held, policy, gate, fell back or perfect', () => {
    const texts = [
      ...Object.values(WORDS),
      ...(['skip', 'whole', 'keep', 'none', 'record'] as const).flatMap((v) => [line(readings, v), line(greyed, v)]),
      settingLine(readings, { value: 'each', acts: { ...START.acts, edge: 'keep' }, deep: 4, fallback: true }, playOf(readings, { value: 'each', acts: { ...START.acts, edge: 'keep' }, deep: 4, fallback: true }).numbers),
      settingLine(readings, { value: 'each', acts: START.acts, deep: 4, fallback: false }),
      recordLine(readings), recordLine(readings, true),
      playLine({ converted: [1], fellBack: [{ shot: 1, why: 'behind' }], totals: { held: 3 } }),
      ...Object.values(CHECK_WORDS), ...Object.values(ACT_WORDS), CARRIED_SHOT, DEEP_WORDS, FALLBACK_WORDS,
    ]
    for (const x of texts) expect(x).not.toMatch(JARGON)
  })
})
