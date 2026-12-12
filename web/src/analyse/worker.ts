/** The analyst's worker (analysis1 spec 6.3): the page posts `open` (the viewer's file or a URL of it, the oracle) and
 * the play head twice a second, and the file's video index once the player has read it (`index`: the file is walked
 * once); the worker posts each entry the instant its verdict stands (first those the store kept
 * from before), `stats` every `every` ms, `ended` when the analyst ended itself (a weak device), and `error`. Entries
 * are written to the store as they come, one transaction each. */

import type { Bytes, Index } from '../play/mkv.ts'
import type { Power } from '../device.ts'
import type { Shot } from '../record/index.ts'
import type { Analyst } from './analyst.ts'
import type { Head, Tune } from './loop.ts'
import type { Store } from './store.ts'
import type { Stage } from './waits.ts'

import { fileBytes, indexOf, urlBytes } from '../play/mkv.ts'
import { parse, stringify } from '../record/index.ts'
import { analyst } from './analyst.ts'
import { nativeRecord, NATIVE_ANALYSIS } from './measured.ts'
import { emptyOf, keyOf, restoreLocal, storeOf } from './store.ts'

export type In =
  /** `index`: the file's video index comes in an `index` message (the player's), none is read here */
  | { type: 'open', file?: File, url?: string, oracle?: string, power?: Power, native?: boolean, survey?: boolean, waits?: Partial<Record<Stage, number>>, tune?: Partial<Tune>, store?: boolean, every?: number, head?: Head, index?: boolean, cut?: 'reads' | 'scout' | 'nocheck', join?: [number, number], plain?: boolean | 'broken', shadow?: boolean | 'broken' | 'every' }
  | { type: 'index', index: Index }
  /** ahead2: this worker's end of a channel to the player, which says on it when to hold: { hold, late } */
  | { type: 'yield', port: MessagePort }
  /** the play head: media ms, whether it plays, and the player's late and dropped outputs so far */
  | { type: 'head', ms: number, playing: boolean, late?: number }
  | { type: 'stats', id: number, measured?: boolean } | { type: 'stop', id: number }

export type Out =
  /** the store's key and how many entries it kept from before (posted as entries just before it) */
  | { type: 'opened', key?: string, kept: number }
  | { type: 'entry', shot: Shot, i: number, kept?: boolean }
  | { type: 'stats', id?: number, stats: ReturnType<Analyst['stats']>, log?: ReturnType<Analyst['log']>, starts?: ReturnType<Analyst['starts']>, shadowed?: ReturnType<Analyst['shadowed']>, measured?: string, stored?: number }
  | { type: 'ended', why: string }
  | { type: 'stopped', id: number }
  | { type: 'error', message: string }

/** The analyst behind messages: `handle` takes what the page posts, `post` sends the answers. */
export const serve = (post: (m: Out) => void) => {
  let a: Analyst | undefined
  let timer: ReturnType<typeof setInterval> | undefined
  let store: Store | undefined
  let key: string | undefined
  let stored = 0
  let writes: Promise<unknown> = Promise.resolve()
  // what comes before the analyst is open waits for it (opening reads the file's index: seconds)
  let opening: Promise<unknown> = Promise.resolve()
  let opened: () => void = () => undefined
  // the player's index, when the page hands it on
  const source = Promise.withResolvers<Index>()
  const stopped = new Error('stopped before receiving the index')
  void source.promise.catch(() => undefined)
  let last: { hold: boolean, late: number } | undefined
  let listener: ((hold: boolean, late: number) => void) | undefined
  let yielding = false
  return async (m: In) => {
    try {
      if (m.type === 'index') return source.resolve(m.index)
      if (m.type === 'stop') source.reject(stopped)
      if (m.type === 'yield') {
        yielding = true
        // what the player says before the analyst is open is kept for it
        m.port.onmessage = (e: MessageEvent<{ hold: boolean, late: number }>) => { last = e.data; listener?.(e.data.hold, e.data.late) }
        return
      }
      if (m.type !== 'open' && m.type !== 'head') await opening
      if (m.type === 'open') {
        opening = new Promise<void>((r) => { opened = r })
        const bytes: Bytes = m.file ? fileBytes(m.file) : await urlBytes(m.url!)
        const suppliedIndex = m.index ? source.promise : m.oracle === undefined ? indexOf(bytes) : undefined
        const local = m.oracle === undefined ? nativeRecord(await suppliedIndex!, '') : undefined
        if (m.oracle === undefined && !local) throw new Error('the video cannot be measured on the native path')
        const empty = local ?? emptyOf(parse(m.oracle!), undefined)
        if (m.store !== false) store = await storeOf().catch(() => undefined)
        a = await analyst({
          bytes, oracle: m.oracle, local, power: m.power, native: m.native, survey: m.survey, waits: m.waits, tune: m.tune, head: m.head, cut: m.cut, join: m.join, plain: m.plain, shadow: m.shadow,
          // only with a player to hear (its port given before `open`): an analyst held for a word that never comes
          // would never open
          ...(yielding && { listen: (to: (hold: boolean, late: number) => void) => { listener = to; if (last) to(last.hold, last.late) } }), index: suppliedIndex,
          known: async (file) => {
            if (!store) { post({ type: 'opened', kept: 0 }); return [] }
            const version = local ? `${NATIVE_ANALYSIS}-${m.file?.lastModified ?? 0}` : undefined
            let kept
            try {
              key = await keyOf(bytes, file.frames, file.codec, file.hardware, version, empty.policy && m.oracle)
              const saved = await store.open(key)
              kept = local && saved ? restoreLocal(local, saved) : saved
              if (saved && !kept) await store.drop(key)
            } catch {
              key = undefined
              kept = undefined
            }
            // the entries kept first, then `opened`: the page lets the player start at it
            for (const shot of kept?.shots ?? []) post({ type: 'entry', shot, i: -1, kept: true })
            post({ type: 'opened', key, kept: kept?.shots.length ?? 0 })
            return kept?.shots ?? []
          },
          entry: (shot, i) => {
            post({ type: 'entry', shot, i })
            if (store && key) writes = writes.then(async () => {
              if (!key) return
              try {
                await store!.add(key, empty, shot)
                stored++
              } catch {
                key = undefined
              }
            })
          },
          ended: (why) => post({ type: 'ended', why }),
        })
        opened()
        timer = setInterval(() => { if (a) post({ type: 'stats', stats: a.stats(), stored }) }, m.every ?? 500)
      } else if (m.type === 'head') a?.tell({ ms: m.ms, playing: m.playing }, m.late)
      else if (m.type === 'stats') {
        await writes
        post({ type: 'stats', id: m.id, stats: a!.stats(), log: a!.log(), starts: a!.starts(), shadowed: a!.shadowed(), stored,
          ...(m.measured && { measured: stringify(a!.shadowRecord()) }) })
      } else if (m.type === 'stop') {
        if (timer) clearInterval(timer)
        await a?.stop()
        await writes
        store?.close()
        a = undefined
        post({ type: 'stopped', id: m.id })
      }
    } catch (error) {
      opened()
      if (error === stopped) return
      if (m.type === 'open') store?.close()
      post({ type: 'error', message: error instanceof Error ? `${error.message}\n${error.stack}` : String(error) })
    }
  }
}
