/// <reference types="node" />
import type { Browser } from 'playwright'

import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { readFileSync, readdirSync } from 'node:fs'
import { join } from 'node:path'
import { FILM_PERIODS } from '../../src/record/timeline.ts'
import { CADENCE_PICTURE_RATES, type CadencePlan, type Input, type Output } from '../../src/stream/messages.ts'
import { boxes, videoSamples, videoTrack } from '../../src/stream/mp4.ts'

type Clip = {
  id: string, sha256: string, initBytes: number, sizes: number[], pts: number,
  decoder: 'webcodecs' | 'wasm', shots: Extract<Output, { type: 'shot' }>[],
  final: Pick<Extract<Output, { type: 'plans' }>, 'revision' | 'plans' | 'decisions'>,
}

const validOutputs = ({ outputs, heldOutputs, effectivePictureRate }: Pick<CadencePlan, 'outputs' | 'heldOutputs' | 'effectivePictureRate'>) =>
  Number.isSafeInteger(outputs) && outputs >= 0 && Array.isArray(heldOutputs) &&
  heldOutputs.every((k, j) => Number.isInteger(k) && k >= 0 && k < outputs && (!j || k > heldOutputs[j - 1]!)) &&
  (effectivePictureRate === undefined || CADENCE_PICTURE_RATES.includes(effectivePictureRate))

/** Every local MP4 must have exactly one nonempty, ordered reference in manifest.json. */
export const corpusCases = ({ version, cases }: { version: number, cases: Clip[] }, files: string[]) => {
  assert(version === 2 && Array.isArray(cases) && cases.length, 'Expected a nonempty version 2 corpus')
  const missing = new Set(files.filter(f => /\.mp4$/i.test(f)))
  for (const { id, initBytes, sizes, pts, decoder, shots, final } of cases) {
    assert(typeof id === 'string' && /^[\w.-]+$/.test(id) && missing.delete(id + '.mp4'), 'Missing, invalid or duplicate case ' + id)
    assert(Array.isArray(sizes) && sizes.length && [initBytes, ...sizes].every(n => Number.isSafeInteger(n) && n > 0) &&
      Number.isFinite(pts) && (decoder === 'wasm' || decoder === 'webcodecs'), 'Invalid fragments or decoder for ' + id)
    assert(Array.isArray(shots) && shots.length, 'No reference shots for ' + id)
    assert(final?.revision === 1 && Array.isArray(final.decisions) && final.decisions.length === shots.length &&
      Array.isArray(final.plans), 'Invalid settled reference for ' + id)
    let active = 0
    for (const [i, s] of shots.entries()) {
      const label = `${id} shot ${i + 1}`
      const piece = s.piece
      assert(s.type === 'shot' && Number.isFinite(s.start) && Number.isFinite(s.end) && s.start < s.end &&
        (!i || shots[i - 1]!.end === s.start) && typeof s.reason === 'string' && validOutputs(s) &&
        s.converted === (s.outputs > 0) && s.held === s.heldOutputs.length, 'Invalid reference for ' + label)
      if (piece !== undefined) assert(Number.isSafeInteger(piece.index) && piece.index >= 0 && typeof piece.final === 'boolean' &&
        Number.isFinite(piece.shotStart) && piece.shotStart <= s.start, 'Invalid section for ' + label)
      const d = final.decisions[i]!
      assert(d.start === s.start && d.end === s.end && d.piece === piece?.index && typeof d.converted === 'boolean' &&
        typeof d.reason === 'string' && (d.independentPercent === undefined || Number.isFinite(d.independentPercent)),
      'Invalid settled decision for ' + label)
      if (d.converted) {
        const p = final.plans[active++]
        assert(p && p.start === d.start && p.end === d.end && p.piece === d.piece && p.outputs > 0 && validOutputs(p),
          'Invalid settled plan for ' + label)
      }
    }
    assert(active === final.plans.length, 'Unexpected settled plans for ' + id)
  }
  assert(!missing.size, 'Unregistered clips ' + [...missing].join(', '))
  return cases
}

const hash = (data: Uint8Array) => createHash('sha256').update(data).digest('hex')

/** Check the immutable clip and its presentation limits independently of the worker's event count. */
export const verifyClip = (clip: Clip, data: Uint8Array<ArrayBuffer>) => {
  assert.equal(hash(data), clip.sha256, 'Changed MP4 for ' + clip.id)
  assert.equal(clip.sizes.reduce((n, bytes) => n + bytes, clip.initBytes), data.length, 'Wrong fragment lengths for ' + clip.id)
  const init = data.slice(0, clip.initBytes).buffer
  const track = videoTrack(init)
  const view = new DataView(init)
  const headerBoxes = boxes(view)
  assert(!headerBoxes.some(b => b.type === 'moof' || b.type === 'mdat'), 'Media in initialization for ' + clip.id)
  const movie = headerBoxes.find(b => b.type === 'moov')!
  assert.equal(boxes(view, movie).filter(b => b.type === 'trak').length, 1, 'Expected only the video track for ' + clip.id)
  let offset = clip.initBytes, first: number | undefined, last = -Infinity
  for (const bytes of clip.sizes) {
    const fragment = data.slice(offset, offset + bytes)
    offset += bytes
    const part = new DataView(fragment.buffer)
    for (const box of boxes(part)) {
      assert(box.type !== 'moov', 'Unexpected initialization in fragment for ' + clip.id)
      if (box.type !== 'moof') continue
      const tracks = boxes(part, box).filter(t => t.type === 'traf')
      assert.equal(tracks.length, 1, 'Expected one track per movie fragment for ' + clip.id)
      const entries = boxes(part, tracks[0])
      const header = entries.find(t => t.type === 'tfhd')
      assert(header && header.end >= header.body + 8 && part.getUint32(header.body + 4) === track.id,
        'Unexpected track in fragment for ' + clip.id)
      assert(entries.some(t => t.type === 'trun' && t.end >= t.body + 8 && part.getUint32(t.body + 4) > 0),
        'Movie fragment without video samples for ' + clip.id)
    }
    const packets = videoSamples(track, fragment.buffer, clip.pts)
    assert(packets.length, 'Fragment without video samples for ' + clip.id)
    for (const p of packets) {
      if (p.key) first ??= p.time
      last = Math.max(last, p.time)
    }
  }
  assert(first === clip.shots[0]!.start && [...FILM_PERIODS, 1 / 24].some(step => last + step === clip.shots.at(-1)!.end),
    'Incomplete reference timeline for ' + clip.id)
}

/** Require all fragment receipts, exact shot messages and the complete selection after retries. */
export const checkCorpusRun = (clip: Clip) => {
  let ready = false, received = 0, shots = 0
  return (m: Output) => {
    if (m.type === 'original') throw new Error(m.reason)
    if (m.type === 'ready') {
      assert(!ready && m.decoder === clip.decoder, 'Unexpected decoder ' + m.decoder)
      ready = true
    }
    if (m.type === 'received') assert.equal(m.bytes, clip.sizes[received++], 'Unexpected fragment receipt')
    if (m.type === 'shot') {
      assert(ready, 'Shot before decoder selection')
      try { assert.deepEqual(m, clip.shots[shots]) } catch (e) { throw new Error(`Shot ${shots + 1} differs\n${String(e)}`) }
      shots++
    }
    if (m.type !== 'plans' || m.settled !== true) return false
    assert(ready && received === clip.sizes.length && shots === clip.shots.length,
      `Incomplete run with ${received} fragments and ${shots} shots`)
    const { revision, decisions, plans } = m
    assert.deepEqual({ revision, decisions, plans }, clip.final)
    return true
  }
}

/** Send the clip in byte order, waiting for each browser transfer to finish. */
export const sendClip = async (media: Uint8Array<ArrayBuffer>,
  send: (part: { offset: number, chunk: Uint8Array<ArrayBuffer> }) => Promise<void>) => {
  // The base64 representation of a large sample can exceed the browser's
  // single message limit. A slice also bounds the backing buffer.
  const step = 8 * 1024 * 1024
  for (let offset = 0; offset < media.length; offset += step) {
    await send({ offset, chunk: media.slice(offset, offset + step) })
  }
}

const replay = async (browser: Browser, clip: Clip, media: Uint8Array<ArrayBuffer>,
  worker: Uint8Array<ArrayBuffer>, wasm: Uint8Array<ArrayBuffer>) => {
  const page = await browser.newPage({ serviceWorkers: 'block' })
  try {
    const origin = 'https://cadence.invalid/'
    const blocked: string[] = []
    await page.context().route('**/*', route => {
      if (route.request().url() === origin && route.request().isNavigationRequest()) return route.fulfill({
        contentType: 'text/html', body: '<!doctype html><title>Cadence</title>',
        headers: { 'Content-Security-Policy': "default-src 'none'; worker-src blob:; connect-src blob:; script-src 'wasm-unsafe-eval' blob:" },
      })
      blocked.push(route.request().url())
      return route.abort()
    })
    await page.goto(origin)
    await page.exposeFunction('check', checkCorpusRun(clip))
    const staged = await page.evaluateHandle(size => new Uint8Array(size), media.length)
    await sendClip(media, part => staged.evaluate((bytes, { offset, chunk }) => bytes.set(chunk, offset), part))
    const { initBytes, pts, sizes } = clip
    await page.evaluate(async ({ media, worker, wasm, initBytes, pts, sizes }) => {
      if (document.visibilityState !== 'visible') throw new Error('Hidden corpus page')
      const check = (window as unknown as { check: (m: Output) => Promise<boolean> }).check
      // Decoder workers load the same module again via import.meta.url.
      const script = URL.createObjectURL(new Blob([worker], { type: 'text/javascript' }))
      const decoderUrl = URL.createObjectURL(new Blob([wasm], { type: 'application/wasm' }))
      const w = new Worker(script, { type: 'module' })
      const send = (message: Input, transfer: Transferable[] = []) => w.postMessage(message, transfer)
      let timer: number | undefined
      try {
        await new Promise<void>((resolve, reject) => {
          timer = window.setTimeout(() => reject(new Error('No settled decision list within 180 seconds')), 180_000)
          document.onvisibilitychange = () => reject(new Error('Corpus page lost visibility'))
          w.onerror = e => reject(new Error(e.message))
          w.onmessageerror = () => reject(new Error('Unreadable worker message'))
          let pending = Promise.resolve(false)
          w.onmessage = ({ data }: MessageEvent<Output>) => {
            if (data.type === 'picture') { data.image.close(); reject(new Error('Picture during pause')); return }
            if (data.type === 'plans' && data.settled !== true) return
            pending = pending.then(() => check(data))
            void pending.then(done => { if (done) resolve() }, reject)
          }
          const init = media.slice(0, initBytes).buffer
          send({ type: 'start', init, pts, from: 0, decoderUrl }, [init])
          send({ type: 'clock', epoch: 1, time: 0, playing: false, paused: true, background: false, ended: false,
            rate: 1, mode: 'auto', revision: 1, sampleColour: false, pieces: true })
          let at = initBytes
          for (const bytes of sizes) {
            const data = media.slice(at, at + bytes).buffer
            send({ type: 'fragment', data }, [data])
            at += bytes
          }
          send({ type: 'end', confirm: true })
        })
      } finally {
        clearTimeout(timer)
        w.terminate()
        URL.revokeObjectURL(script)
        URL.revokeObjectURL(decoderUrl)
      }
    }, { media: staged, worker, wasm, initBytes, pts, sizes })
    assert.deepEqual(blocked, [])
  } finally { await page.close() }
}

if (import.meta.main) {
  const [directory, workerFile, decoderFile, ...extra] = process.argv.slice(2)
  assert(directory && workerFile && decoderFile && !extra.length, 'Pass a corpus directory, worker.js and decoder.wasm')
  const cases = corpusCases(JSON.parse(readFileSync(join(directory, 'manifest.json'), 'utf8')), readdirSync(directory))
  const worker = new Uint8Array(readFileSync(workerFile)), wasm = new Uint8Array(readFileSync(decoderFile))
  const { chromium } = await import('playwright')
  const cdp = process.env.CADENCE_RIG_CDP
  const browser = cdp ? await chromium.connectOverCDP(cdp)
    : await chromium.launch({ channel: 'chromium', headless: true, executablePath: process.env.CHROME, args: ['--mute-audio'] })
  try {
    console.log('Chromium', browser.version(), 'worker', hash(worker), 'decoder', hash(wasm))
    let total = 0
    for (const clip of cases) {
      try {
        const data = new Uint8Array(readFileSync(join(directory, clip.id + '.mp4')))
        verifyClip(clip, data)
        await replay(browser, clip, data, worker, wasm)
        total += clip.shots.length
        console.log(clip.id, clip.decoder, clip.shots.length, 'shots matched')
      } catch (error) { throw new Error('Corpus failed on ' + clip.id, { cause: error }) }
    }
    console.log(cases.length, 'clips and', total, 'shots matched')
  } finally { await browser.close() }
}
