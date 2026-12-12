import { afterAll, beforeAll, describe, expect, it } from 'vite-plus/test'

import type { Page } from 'playwright'
import type { SoundEvent } from '../harness/sound-check.ts'

import { existsSync, realpathSync } from 'node:fs'

import { dueOf, timelineOf } from '../src/play/queue.ts'
import { parse } from '../src/record/index.ts'
import { recordText } from './cases.ts'
import { call, openHarness, rig, writeResult } from './rig.ts'

// The sound (sound1) in the rig, which is muted and renders every context to no device: the default track of two
// episodes of different codecs decoded in a worker as the player decodes it, each sample held to ffmpeg's decode of
// the same track ($CADENCE_GOLDEN/sound/<name>.f32 by tools/sound.py; ep.mkv and ys.mkv links to the files).

const GOLDEN = process.env.CADENCE_GOLDEN ?? ''
const POWERS = ['default', 'low-power'] as const
const t = timelineOf(parse(recordText('ep')))
const at = (shot: number, k = 0) => dueOf(t, t.shots[shot]!.first + k)
const OUTPUT = dueOf(t, 1)

let page: Page
let close: () => Promise<void>

beforeAll(async () => {
  for (const file of ['ep.mkv', 'ys.mkv', 'ep-silent.mkv', 'sound/ep.f32', 'sound/ys.f32']) {
    if (!existsSync(`${GOLDEN}/${file}`)) throw new Error(`${file} is missing from $CADENCE_GOLDEN: the .mkv are links to the episodes (ep-silent.mkv: ffmpeg -i ep.mkv -map 0:v:0 -c copy -t 240), sound/ is tools/sound.py's`)
  }
  ({ page, close } = await openHarness())
})
afterAll(async () => close?.())

type Place = { place: number, first: number, at: number, gaps: number, worst: number, snr: number, lag: number, samples: number, stats: { errors: string[] } }

describe('the sound decoded in a worker', () => {
  // Opus by libopus on both sides: equal to float rounding from a seek too, given half a second of pre-roll (the
  // file's 80 ms left up to 7e-3 in the first tenth of a second); AAC by ffmpeg's decoder on both sides: equal
  it.for([
    ['ep', 'Opus', [0, 300.5, 1000.25], 1e-5],
    ['ys', 'AAC', [0, 412.3, 1200.7], 1e-6],
  ] as const)('gives %s\'s %s samples as ffmpeg decodes them, 10 s at three places, each at its sample', async ([name, _codec, places, tolerance]) => {
    const r = await call(page, 'soundSamples', [`${name}.mkv`, name, [...places], 10], 300_000) as { error?: string, jumps: number, results: Place[] }
    writeResult(`sound-samples-${name}.json`, r)
    expect(r.error).toBeUndefined()
    expect(r.jumps).toBe(0)
    for (const p of r.results) {
      expect(p.samples).toBe(10 * (name === 'ep' ? 48000 : 44100))
      expect(p.first).toBe(p.at)
      expect(p.gaps).toBe(0)
      expect(p.stats.errors).toEqual([])
      expect(p.worst).toBeLessThan(tolerance)
      expect(p.snr).toBeGreaterThan(100)
    }
  })

  // check-sound1: the track's last five seconds, asked for ten: they end at ffmpeg's last sample, its padding dropped
  it.for([['ep', 68_252_400, 48000], ['ys', 62_624_768, 44100]] as const)('ends %s at ffmpeg\'s last sample, %i', async ([name, samples, rate]) => {
    const r = await call(page, 'soundSamples', [`${name}.mkv`, name, [samples / rate - 5], 10], 300_000) as { error?: string, results: (Place & { last: number, end: number })[] }
    expect(r.error).toBeUndefined()
    const p = r.results[0]!
    expect(p.end).toBe(samples)
    expect(p.last).toBe(samples)
    expect(p.gaps).toBe(0)
    expect(p.stats.errors).toEqual([])
  })
})

describe('the sound through its output', () => {
  // every sample the worklet gave, tapped after it, at the sample the output said it played at that frame: a sample
  // missing or doubled anywhere misplaces every one after it
  it.for([
    ['ep', 1000.25, 1e-5, { every: 1000, ms: 200 }],
    ['ys', 412.3, 1e-6, undefined],
  ] as const)('plays %s for a minute paused ten times, each sample as ffmpeg decodes it, silence between', async ([name, from, tolerance, block]) => {
    const r = await call(page, 'soundJoins', [{ file: `${name}.mkv`, name, from, seconds: 60, pauses: 10, hold: 250, tolerance, block }], 300_000)
    const stats = r.stats as { errors: string[], jumps: number }
    writeResult(`sound-joins-${name}.json`, r)
    expect(r.failure).toBeUndefined()
    expect(stats.errors).toEqual([])
    expect(stats.jumps).toBe(0)
    expect(r.spans).toBe(11)
    expect(r.compared).toBeGreaterThan(59 * (name === 'ep' ? 48000 : 44100))
    expect(r.over).toBe(0)
    expect(r.worst).toBeLessThan(tolerance)
    expect(r.loud).toBe(0)
    expect(r.underruns).toBe(0)
    expect(r.resumes).toHaveLength(10)
    for (const [stopped, resumed, underrun] of r.resumes) {
      expect(resumed).toBe(stopped)
      expect(underrun).toBe(false)
    }
    if (block) expect(r.blocks).toBeGreaterThanOrEqual(55)
  })
})

describe('the sound over five minutes (check-sound1)', () => {
  // 30 events 9.5 s apart: two pauses of 250 ms, then a seek, and again; the 4th and 9th seeks made while paused. The
  // places sought are spread over the episode, none near its end.
  const events = (() => {
    const out: SoundEvent[] = []
    for (let i = 0; i < 30; i++) {
      const at = 5000 + i * 9500
      if (i % 3 !== 2) { out.push({ at, type: 'stop' }, { at: at + 250, type: 'play' }); continue }
      const to = 20 + ((i * 7919) % 1380) + (i % 5) * 0.137
      if (i === 11 || i === 26) out.push({ at, type: 'stop' }, { at: at + 100, type: 'seek', to }, { at: at + 350, type: 'play' })
      else out.push({ at, type: 'seek', to })
    }
    return out
  })()
  it('plays every sample once at its place across 20 pauses and 10 seeks, the main thread taken, and never clicks', async () => {
    const r = await call(page, 'soundRun', [{ file: 'ep.mkv', name: 'ep', from: 700.25, seconds: 300, events, block: { every: 1000, ms: 200 } }], 600_000)
    writeResult('sound-run-ep.json', r)
    expect(r.failure).toBeUndefined()
    expect((r.stats as { errors: string[] }).errors).toEqual([])
    expect(r.clicks).toBe(0)
    // the first start, one after each pause, and one after each seek (the two made while paused start once)
    expect(r.spans).toBe(1 + 20 + 10 - 2 + 2)
    expect(r.misstarts).toBe(0)
    expect(r.underruns).toBe(0)
    expect(r.compared).toBeGreaterThan(290 * 48000)
    expect(r.over).toBe(0)
    expect(r.worst).toBeLessThan(1e-5)
    expect(r.loud).toBe(0)
  }, 700_000)
})

describe('the sound through a stall of the worker that feeds it (check-sound1)', () => {
  // the player's worker feeds the sound; on a busy 5090 it stalled up to 3 s (24 reads of 0.26 to 1.7 s, the refreshes
  // stopped 2,966 ms): what the worklet holds must outlast it
  it('plays on through 3.5 s of the feeding worker taken, every sample once at its place', async () => {
    const r = await call(page, 'soundRun', [{ file: 'ep.mkv', name: 'ep', from: 300.5, seconds: 20, events: [{ at: 9000, type: 'block', ms: 3500 }] }], 300_000)
    writeResult('sound-stall-ep.json', r)
    expect(r.failure).toBeUndefined()
    expect(r.underruns).toBe(0)
    expect(r.clicks).toBe(0)
    expect(r.spans).toBe(1)
    expect(r.misstarts).toBe(0)
    expect(r.over).toBe(0)
    expect(r.compared).toBeGreaterThan(18 * 48000)
  })
})

type Sounded = { sounding: boolean, underruns: number, spans: number }

describe.for(POWERS)('the player with its sound on %s', (power) => {
  it('shows each output when the sound\'s clock says its time has come, the main thread taken 200 ms of every second', async () => {
    const r = await call(page, 'playRun', [{ power, canvas: power === 'default', from: at(43), seconds: 13, sound: {}, block: { every: 1000, ms: 200 } }], 300_000)
    writeResult(`sound-play-${power}.json`, r)
    const f = r.final
    expect(f.errors).toEqual([])
    expect(r.blocks).toBeGreaterThanOrEqual(12)
    const clock = f.sound!.clock as Sounded
    expect(clock.sounding).toBe(true)
    expect(clock.underruns).toBe(0)
    expect((f.sound!.out as { errors: string[] }).errors).toEqual([])
    expect(f.totals.late).toBe(0)
    expect(f.totals.dropped).toBe(0)
    // the output on the screen is the one due at the sound's time: never more than one output behind it
    expect(f.lag.worst).toBeLessThanOrEqual(OUTPUT + 0.01)
    expect(f.lag.median).toBeGreaterThan(2)
    // the sound and the picture start together: the sound from the start's own sample, and at the first refresh after
    // the clock moved the output on the screen is the one due at the sound's time
    const moved = f.seekLags.at(-1)!
    expect(moved.sample).toBe(Math.round(at(43) * 48))
    expect(moved.sound - moved.picture).toBeLessThanOrEqual(OUTPUT + 0.01)
  })
})

describe('the player\'s clock without the sound', () => {
  it('is the page\'s, as before, when the file has no audio track', async () => {
    const r = await call(page, 'playRun', [{ power: 'default', canvas: true, file: 'ep-silent.mkv', from: at(43), seconds: 8, sound: {} }], 300_000)
    writeResult('sound-none.json', r)
    expect(r.final.errors).toEqual([])
    expect(r.final.sound).toBeUndefined()
    expect(r.final.media).toBeGreaterThan(at(43) + 7000)
    expect(r.final.totals.late).toBe(0)
  })

  it('is the page\'s while the context is suspended (never resumed: the autoplay rule without a click)', async () => {
    const r = await call(page, 'playRun', [{ power: 'default', canvas: true, from: at(43), seconds: 8, sound: { suspended: true } }], 300_000)
    writeResult('sound-suspended.json', r)
    expect(r.final.errors).toEqual([])
    expect(r.soundEnd!.state).toBe('suspended')
    expect((r.final.sound!.clock as Sounded).sounding).toBe(false)
    expect(r.final.media).toBeGreaterThan(at(43) + 7000)
    expect(r.final.totals.late).toBe(0)
  })
})

describe('the player with its sound paused and moved', () => {
  it('stops the sound at a pause and plays it again from the very sample it stopped at, the clock held there', async () => {
    const r = await call(page, 'playRun', [{ power: 'default', canvas: true, from: at(43), sound: {}, pauses: { times: 10, every: 700, hold: 250 } }], 300_000)
    writeResult('sound-pauses.json', r)
    expect(r.final.errors).toEqual([])
    const cycles = r.pause as { media: number, playing: boolean, stopped?: number, resumed?: number }[]
    expect(cycles).toHaveLength(10)
    for (const x of cycles) {
      expect(x.playing).toBe(false)
      expect(x.resumed).toBe(x.stopped)
      expect(Math.abs(x.media - (x.stopped! * 1000) / 48000)).toBeLessThan(0.01)
    }
    expect((r.final.sound!.clock as Sounded).underruns).toBe(0)
  })

  it.for(POWERS)('lands a seek\'s sound on its time, and its picture with it (%s)', async (power) => {
    const seeks = [at(10, 3) + 5, at(44, 40) + 3, at(200, 7) + 9, at(300) + 1, at(540, 11) + 4]
    const r = await call(page, 'playRun', [{ power, canvas: power === 'default', sound: {}, seeks, after: 800 }], 300_000)
    writeResult(`sound-seeks-${power}.json`, r)
    expect(r.final.errors).toEqual([])
    const moved = r.final.seekLags.slice(1) as { sound: number, picture: number, sample?: number }[]
    expect(moved).toHaveLength(seeks.length)
    moved.forEach((m, i) => {
      // the sound's first sample is the seek's, and the output on the screen is the one due at the sound's time
      expect(m.sample).toBe(Math.round(seeks[i]! * 48))
      expect(m.sound - m.picture).toBeLessThanOrEqual(OUTPUT + 0.01)
    })
    expect((r.final.sound!.clock as Sounded).underruns).toBe(0)
  })
})

describe('the speaker\'s volume (check-sound1)', () => {
  it('sets the gain to the volume, to 0 while muted whatever the volume, and back after', async () => {
    // a string, so that the test's own transform leaves the page's import alone
    const r = await page.evaluate(`(async () => {
      const { speaker } = await import('/src/play/speaker.ts')
      const s = await speaker({ rate: 48000, channels: 2, sink: 'none' })
      await s.resume()
      // the gain moves to its target with a 15 ms time constant: 150 ms is ten of them
      const after = async () => { await new Promise((x) => setTimeout(x, 150)); return s.gain.gain.value }
      s.volume(0.5)
      const half = await after()
      s.mute(true)
      const muted = await after()
      s.volume(0.8)
      const mutedStill = await after()
      s.mute(false)
      const back = await after()
      await s.close()
      return { half, muted, mutedStill, back }
    })()`) as { half: number, muted: number, mutedStill: number, back: number }
    expect(r.half).toBeCloseTo(0.5, 3)
    expect(r.muted).toBeLessThan(1e-3)
    expect(r.mutedStill).toBeLessThan(1e-3)
    expect(r.back).toBeCloseTo(0.8, 3)
  })
})

describe('the owner\'s page', () => {
  // wire1: a file the page does not know (no record given, no oracle of its name) plays as the original, with its sound,
  // and the line says why; and a file chosen before the page's script has run (its change event fired with no one
  // listening: the lead met a page that said nothing for ever) is taken when the script starts. The page's script held
  // back until the file is in the input; the episode handed over under a name the page does not know
  it('a file it does not know, chosen before its script ran, plays as the original with its sound', { timeout: 300_000 }, async () => {
    const p = await page.context().newPage()
    const errors: string[] = [], seen: string[] = []
    p.on('console', (m) => { if (m.type() === 'error' || m.type() === 'warning') errors.push(m.text()) })
    try {
      p.on('pageerror', (e) => errors.push(String(e)))
      let release: () => void = () => undefined
      const held = new Promise<void>((r) => { release = r })
      await p.route(/\/play\/main\.ts/, async (route) => { await held; await route.continue() })
      // (a module script holds DOMContentLoaded back: the page is had once its input is parsed)
      await p.goto(`${rig().url}/play/?sink=none`, { waitUntil: 'commit' })
      await p.waitForSelector('#file', { state: 'attached' })
      const cdp = await p.context().newCDPSession(p)
      const { root } = await cdp.send('DOM.getDocument')
      const { nodeId } = await cdp.send('DOM.querySelector', { nodeId: root.nodeId, selector: '#file' })
      await cdp.send('DOM.setFileInputFiles', { nodeId, files: [realpathSync(`${GOLDEN}/ep.mkv`)] })
      // (by plain CDP without a user gesture: playwright's own evaluate gives the page the user's activation, and its
      // sound would start before Play)
      const read = async (expression: string) => ((await cdp.send('Runtime.evaluate', { expression, returnByValue: true, userGesture: false })).result.value) as unknown
      await read(`(() => {
        const input = document.querySelector('#file')
        const named = new DataTransfer()
        named.items.add(new File([input.files[0]], 'mine.mkv'))
        input.files = named.files
      })()`)
      release()
      const text = async () => String(await read(`document.querySelector('#numbers').textContent`))
      for (let i = 0; i < 1200 && !/; sound opus/.test(await text()); i++) {
        await new Promise((r) => setTimeout(r, 100))
        if (i % 50 === 0) seen.push(`${i / 10} s: ${await text()} | ${String(await read(`document.querySelector('#say').textContent`))}`)
      }
      expect(await text()).toMatch(/"mine\.mkv" plays as the original: there is no record of it, and the tab cannot yet judge a shot by itself; sound opus/)
      await p.click('#toggle')
      await p.waitForTimeout(5000)
      const line = await text()
      expect(errors).toEqual([])
      expect(line).toMatch(/late 0 /)
      expect(line).toMatch(/shots converted 0 \(frames skipped 0\), shots the player kept original 0, /)
      // (flags1 F3) no record: no setting offered and none said
      expect(line).not.toMatch(/setting:|edge strips/)
      expect(await read(`document.querySelector('#settingbox').hidden && document.querySelector('#each').hidden`)).toBe(true)
      expect(line).toMatch(/sound opus 48 kHz leads the picture by [\d.]+ ms \(99%: [\d.]+\), underruns 0$/)
    } finally {
      writeResult('page-plain.json', { seen, errors })
      await p.close()
    }
  })

  // band1: a person has always touched the page before Play (the click that opened the file chooser), and with that
  // activation Chrome lets a sound's context run the moment it is made. Before Play nothing reaches the output, the
  // context is not running and the line says so; after the click on Play the sound flows. Every node connected to the
  // output is tapped by an analyser made beside it.
  it('a person who clicked the page before choosing the file hears nothing before Play, and the sound after it', { timeout: 300_000 }, async () => {
    const p = await page.context().newPage()
    try {
      await p.addInitScript(() => {
        const taps: AnalyserNode[] = []
        const contexts: AudioContext[] = []
        const connect = Object.getOwnPropertyDescriptor(AudioNode.prototype, 'connect')!.value as (this: AudioNode, ...a: unknown[]) => unknown
        AudioNode.prototype.connect = function (this: AudioNode, ...a: unknown[]) {
          if (a[0] instanceof AudioDestinationNode) {
            const tap = this.context.createAnalyser()
            tap.fftSize = 2048
            connect.call(this, tap)
            taps.push(tap)
            contexts.push(this.context as AudioContext)
          }
          return connect.apply(this, a)
        } as typeof AudioNode.prototype.connect
        const loudest = () => {
          let m = 0
          const b = new Float32Array(2048)
          for (const t of taps) { t.getFloatTimeDomainData(b); for (const x of b) m = Math.max(m, Math.abs(x)) }
          return m
        }
        let most = 0
        setInterval(() => { most = Math.max(most, loudest()) }, 20)
        ;(window as unknown as { soundTap: unknown }).soundTap = { most: () => { const m = most; most = 0; return m }, taps: () => taps.length, states: () => contexts.map((c) => c.state) }
      })
      await p.goto(`${rig().url}/play/?sink=none`)
      // the person's click on the page (the drop area, as on the way to the file chooser): its sticky activation
      await p.click('#drop', { position: { x: 4, y: 4 } })
      const cdp = await p.context().newCDPSession(p)
      const read = async (expression: string) => ((await cdp.send('Runtime.evaluate', { expression, returnByValue: true })).result.value) as unknown
      expect(await read('navigator.userActivation.hasBeenActive')).toBe(true)
      const { root } = await cdp.send('DOM.getDocument')
      const { nodeId } = await cdp.send('DOM.querySelector', { nodeId: root.nodeId, selector: '#file' })
      await cdp.send('DOM.setFileInputFiles', { nodeId, files: [realpathSync(`${GOLDEN}/ep.mkv`)] })
      const text = async () => String(await read(`document.querySelector('#numbers').textContent`))
      for (let i = 0; i < 1200 && !/; (no )?sound/.test(await text()); i++) await new Promise((r) => setTimeout(r, 100))
      // ten seconds before Play, the sound's samples ready in the worklet
      await read('window.soundTap.most()')
      await p.waitForTimeout(10_000)
      const before = { most: await read('window.soundTap.most()'), taps: await read('window.soundTap.taps()'), states: await read('window.soundTap.states()'), line: await text() }
      await p.click('#toggle')
      await p.waitForTimeout(5000)
      const after = { most: await read('window.soundTap.most()'), states: await read('window.soundTap.states()'), line: await text() }
      writeResult('sound-before-play.json', { before, after })
      expect(before.taps).toBe(1)
      expect(before.most).toBe(0)
      expect(before.states).toEqual(['suspended'])
      expect(before.line).toMatch(/sound opus: waiting for Play$/)
      expect(after.states).toEqual(['running'])
      expect(after.most).toBeGreaterThan(0.01)
      expect(after.line).toMatch(/sound opus 48 kHz leads the picture by/)
    } finally {
      await p.close()
    }
  })

  it('plays the sound after the click on Play, says its lead on the picture, and mutes it', async () => {
    const p = await page.context().newPage()
    try {
      const errors: string[] = []
      p.on('pageerror', (e) => errors.push(String(e)))
      // ?sink=none: the page's sound rendered to no device
      await p.goto(`${rig().url}/play/?sink=none`)
      // the file by its path over CDP (the browser runs here), as the picker gives it: its name finds its record
      const cdp = await p.context().newCDPSession(p)
      const { root } = await cdp.send('DOM.getDocument')
      const { nodeId } = await cdp.send('DOM.querySelector', { nodeId: root.nodeId, selector: '#file' })
      await cdp.send('DOM.setFileInputFiles', { nodeId, files: [realpathSync(`${GOLDEN}/ep.mkv`)] })
      // read by plain CDP without a user gesture (playwright's own reads give the page the user's activation, and with
      // it a context that runs without the click)
      const read = async (expression: string) => ((await cdp.send('Runtime.evaluate', { expression, returnByValue: true, userGesture: false })).result.value) as unknown
      const text = async () => String(await read(`document.querySelector('#numbers').textContent`))
      for (let i = 0; i < 1200 && !/waiting for Play/.test(await text()); i++) await new Promise((r) => setTimeout(r, 100))
      expect(await read('navigator.userActivation.hasBeenActive')).toBe(false)
      expect(await text()).toMatch(/sound opus: waiting for Play$/)
      await p.click('#toggle')
      await p.waitForTimeout(5000)
      const line = await text()
      writeResult('sound-page.json', { line, errors })
      expect(errors).toEqual([])
      expect(line).toMatch(/late 0 /)
      expect(line).toMatch(/sound opus 48 kHz leads the picture by [\d.]+ ms \(99%: [\d.]+\), underruns 0$/)
      await p.click('#mute')
      expect(await p.locator('#mute').textContent()).toBe('Unmute')
      await p.click('#toggle')
      expect(await p.locator('#toggle').textContent()).toBe('Play')
    } finally {
      await p.close()
    }
  })
})
