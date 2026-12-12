/** The player's worker (play1): the page posts `open` (the viewer's file or a URL of it, the record, the canvas
 * transferred to the worker) and the controls; the worker posts `opened`, `stats` every half second, `lost` when the
 * device was lost (the player is then started again at the same time), and `error`. */

import type { Bytes, Index } from './mkv.ts'
import type { Player } from './player.ts'
import type { Picture, Tune } from './queue.ts'
import type { Power } from '../device.ts'
import type { Heard } from './speaker.ts'
import type { Shot } from '../record/index.ts'
import type { Mode as YieldMode } from '../analyse/yield.ts'
import type { Value, Values } from './setting.ts'

import { parse, stringify, withShot } from '../record/index.ts'
import { rgbOf } from '../render/host.ts'
import { nativeRecord } from '../analyse/measured.ts'
import { fileBytes, indexOf, plainOf, urlBytes } from './mkv.ts'
import { player } from './player.ts'

export type In =
  /** `hold`: no picture is made before `known` (the analyst's store has answered), or HOLD ms */
  /** With no `record`, try to start a local analysis only when requested and the decode is compatible. */
  /** `values`: the page's values of the setting (src/play/setting.ts; START when absent) */
  | { type: 'open', file?: File, url?: string, record?: string, native?: boolean, local?: boolean, canvas?: OffscreenCanvas, power?: Power, tune?: Partial<Tune>, capture?: { from: number, to: number, label: string }, every?: number, rate?: number, hold?: boolean, yields?: YieldMode, values?: Values }
  /** (flags1 F3) a switch of the setting: every shot decided again and a seek to the play head; `plan`: the shots as
   * they play now, answered by `plan` */
  | { type: 'setting', values: Values } | { type: 'plan', id: number }
  | { type: 'known' }
  /** ahead2: the analyst's end of a channel between the two workers: the player tells it when to hold (posted before
   * `open`; src/analyse/yield.ts) */
  | { type: 'yield', port: MessagePort }
  | { type: 'play' } | { type: 'pause' } | { type: 'seek', ms: number, inspect?: boolean } | { type: 'stats', id: number } | { type: 'close', id: number }
  | { type: 'peek', seek: number } | { type: 'lose' }
  /** an entry of the record the analyst grows (src/analyse): taken where the producer has not reached its frames */
  | { type: 'entry', shot: Shot }
  /** a new canvas, after `lost`: the one before died with the GPU process (its refreshes stop with it) */
  | { type: 'canvas', canvas: OffscreenCanvas }
  /** the worker's end of the sound's worklet port (src/play/speaker.ts), once; and the context's time heard now, every
   * 100 ms or so (undefined while the context does not run) */
  | { type: 'speaker', port: MessagePort } | { type: 'heard', heard?: Heard }

export type Out =
  | { type: 'progress', what: string, done: number }
  /** `choices`: the setting's values the select offers for the record (none for a file with no record), `value` the one
   * played */
  | { type: 'opened', local: boolean, duration: number, outputs: number, info: unknown, sound: Player['sound'], choices: Value[], value: Value }
  | { type: 'plan', id: number, plan: ReturnType<Player['plan']> }
  /** the file's video index, the moment it is read (the page hands it to the analyst) */
  | { type: 'index', index: Index }
  | { type: 'stats', id?: number, stats: ReturnType<Player['stats']>, settled?: Awaited<ReturnType<Player['settled']>>, perShot?: ReturnType<Player['perShot']>, rebuilt?: number }
  /** the device was lost: the player is started again at `at` (ms), playing if it played, on the canvas the page then
   * sends (when it gave one) */
  | { type: 'lost', why: string, at: number }
  | { type: 'closed', id: number }
  | { type: 'peeked', codes?: ArrayBuffer, picture?: { k0: number, k1: number, frame?: number, shot: number } }
  | { type: 'error', message: string }

// a captured picture's codes as they are to the rig's /out/ (driven over plain CDP, the page's posted bodies are not
// kept), one at a time
// one at a time; a label under hash/ posts each picture's SHA-256 only (a comparison of two plays, 8 MB a picture less)
const capture = (label: string) => async (pic: Picture, codes: ArrayBuffer) => {
  const hash = label.startsWith('hash/')
  const name = `${label}/${String(pic.k0).padStart(6, '0')}-${String(pic.k1).padStart(6, '0')}-${pic.kind}.${hash ? 'sha' : 'rgba'}`
  const bytes = label.startsWith('hash/rgb/') ? rgbOf(new Uint32Array(codes)) : codes
  const body = hash ? [...new Uint8Array(await crypto.subtle.digest('SHA-256', bytes))].map((x) => x.toString(16).padStart(2, '0')).join('') : codes
  const r = await fetch(`/out/${name}`, { method: 'POST', body })
  if (!r.ok) throw new Error(`/out/${name}: ${r.status}`)
}

/** The player behind messages: `handle` takes what the page posts, `post` sends the answers. The worker serves it;
 * the rig can serve it on the page's own thread too (to show what a long task there does to a player that is not in a
 * worker). */
/** ms a held player waits for the analyst's store at most */
export const HOLD = 15_000

export const serve = (post: (m: Out, transfer?: Transferable[]) => void) => {
  const controller = new AbortController()
  const { signal } = controller
  let p: Player | undefined
  let timer: ReturnType<typeof setInterval> | undefined
  // what the viewer asked for before the player was open, or before a lost device's player was started again
  let playing = false
  let rebuilt = 0
  let canvasGiven: ((c?: OffscreenCanvas) => void) | undefined
  // the sound's port and what the page heard last: a player started again after a lost device takes them too
  let port: MessagePort | undefined
  let heard: Heard | undefined
  // the entries so far: a player started again after a lost device, or one still opening, has them in its record
  const entries: Shot[] = []
  // the index told once (a player started again after a lost device reads it again)
  let told = false
  // the analyst's store answered (or it is not coming): the producer may start
  const answered = Promise.withResolvers<void>()
  let waiting = true
  let hold: ReturnType<typeof setTimeout> | undefined
  const known = () => {
    waiting = false
    clearTimeout(hold)
    answered.resolve()
  }
  const waitForStore = () => {
    if (waiting) hold ??= setTimeout(known, HOLD)
    return answered.promise
  }
  // the analyst's port, when one runs beside: { hold, late } the moment the player's answer changes
  let analyst: MessagePort | undefined
  // the page's values of the setting: a player started again after a lost device plays under them too
  let values: Values | undefined
  const grown = (record: string) => {
    if (!entries.length) return record
    let r = parse(record)
    for (const e of entries) {
      try { r = withShot(r, e) } catch { /* a shot the record holds already */ }
    }
    return stringify(r)
  }
  // a file with no record: its own index read once, a record that converts nothing made from it
  let plain: { record: string, index: Index } | undefined
  const start = async (m: Extract<In, { type: 'open' }>, bytes: Bytes, at?: number) => {
    const given = entries.length
    const progress = (what: string, done: number) => {
      signal.throwIfAborted()
      post({ type: 'progress', what, done })
    }
    if (!m.record && !plain) {
      const index = await indexOf(bytes, (done) => progress('index', done))
      signal.throwIfAborted()
      const name = m.file?.name ?? m.url ?? 'file'
      const local = m.local && nativeRecord(index, name)
      plain = { record: stringify(local || plainOf(index, name)), index }
    }
    const opening = values
    const q = await player({
      bytes, record: grown(m.record ?? plain!.record), ...(plain && { index: plain.index }), canvas: m.canvas, power: m.power, native: m.native, tune: m.tune,
      capture: m.capture && { from: m.capture.from, to: m.capture.to, take: capture(m.capture.label) },
      signal, progress, rate: m.rate,
      indexed: (index) => { if (!told) { told = true; post({ type: 'index', index }) } },
      ...(m.hold && { before: waitForStore() }),
      ...(analyst && { hold: (hold: boolean, late: number) => analyst?.postMessage({ hold, late }), yields: m.yields }),
      values: opening,
    })
    if (signal.aborted) {
      await q.close()
      return
    }
    if (plain && !q.local) known()
    // the entries that came while it opened
    for (const e of entries.slice(given)) q.enter(e)
    if (at !== undefined) q.seek(at)
    if (values && values !== opening) q.set(values)
    if (port) q.attachSound(port)
    q.heard(heard)
    if (playing) q.play()
    p = q
    void q.lost.then(async (why) => {
      if (!why || signal.aborted || p !== q) return
      const media = q.stats().media
      post({ type: 'lost', why, at: media })
      rebuilt++
      p = undefined
      // not awaited: a read on the lost GPU process may never end
      void q.close().catch(() => undefined)
      const canvas = m.canvas && await new Promise<OffscreenCanvas | undefined>((r) => { canvasGiven = r })
      canvasGiven = undefined
      if (signal.aborted) return
      // a player that cannot be started again after a lost device (Chrome gives no adapter after a second crash of its GPU
      // process): said as the lost GPU it is (follow1: it read "Error: no adapter for default" in the page's line)
      await start({ ...m, canvas }, bytes, media).catch((error: unknown) => {
        if (!signal.aborted) post({ type: 'error', message: `GPU lost and not started again: ${error instanceof Error ? error.message : String(error)}` })
      })
    })
    return q
  }
  return async (m: In) => {
    if (signal.aborted && m.type !== 'close') return
    try {
      if (m.type === 'open') {
        const bytes = m.file ? fileBytes(m.file) : await urlBytes(m.url!)
        if (signal.aborted) return
        values ??= m.values
        const q = await start(m, bytes)
        if (!q || signal.aborted) return
        post({ type: 'opened', local: q.local, duration: q.duration, outputs: q.timeline.shots.at(-1)!.first + q.timeline.shots.at(-1)!.outputs, info: q.stats().info, sound: q.sound, choices: q.choices, value: q.values().value })
        timer = setInterval(() => { if (p) post({ type: 'stats', stats: p.stats(), rebuilt }) }, m.every ?? 500)
      } else if (m.type === 'play') { playing = true; p?.play() }
      else if (m.type === 'pause') { playing = false; p?.pause() }
      else if (m.type === 'lose') p?.lose()
      else if (m.type === 'entry') { entries.push(m.shot); p?.enter(m.shot) }
      else if (m.type === 'known') known()
      else if (m.type === 'yield') analyst = m.port
      else if (m.type === 'canvas') canvasGiven?.(m.canvas)
      else if (m.type === 'speaker') { port = m.port; p?.attachSound(port) }
      else if (m.type === 'heard') { heard = m.heard; p?.heard(heard) }
      else if (m.type === 'seek') p?.seek(m.ms, m.inspect)
      else if (m.type === 'setting') { values = m.values; p?.set(m.values) }
      else if (m.type === 'plan') post({ type: 'plan', id: m.id, plan: p?.plan() ?? [] })
      else if (m.type === 'stats') {
        // while a lost device's player is started again, the answer waits for the new one
        for (let i = 0; !p && !signal.aborted && i < 600; i++) await new Promise((r) => setTimeout(r, 50))
        if (signal.aborted) return
        const q = p!
        const stats = q.stats(), settled = await q.settled()
        if (!signal.aborted) post({ type: 'stats', id: m.id, stats, settled, perShot: q.perShot(), rebuilt })
      }
      else if (m.type === 'peek') {
        const got = await p!.peek(m.seek)
        if (signal.aborted) return
        post({ type: 'peeked', ...got }, got ? [got.codes] : [])
      } else if (m.type === 'close') {
        controller.abort()
        known()
        canvasGiven?.()
        if (timer) clearInterval(timer)
        await p?.close()
        p = undefined
        post({ type: 'closed', id: m.id })
      }
    } catch (error) {
      if (signal.aborted && m.type !== 'close') return
      post({ type: 'error', message: error instanceof Error ? `${error.message}\n${error.stack}` : String(error) })
    }
  }
}
