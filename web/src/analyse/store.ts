/** The store of the tab's records (analysis1 spec 6.2): IndexedDB on the viewer's own device, one record a file and a
 * decode of it, written after every entry and read once at open, so that a seek back, a pause or a second viewing
 * converts what was analysed. It holds a file's size, a hash of 2 MiB of it, its codec and the verdicts and matrices
 * of its shots: nothing of a person, and nothing here is ever sent anywhere. A record of another version of the
 * analysis is never read: it is deleted at open (a verdict of an older gate is not shown). A record given with the
 * video (made by the reference) is not stored. */

import type { Bytes } from '../play/mkv.ts'
import type { Record, Shot } from '../record/index.ts'

import { parse, stringify, withShot } from '../record/index.ts'

/** The version of the tab's analysis whose records the store keeps (slice 1: the scout and seeds, and the
 * reference's verdicts as the oracle). */
export const ANALYSIS = 'ahead1'

const MIB = 1 << 20

const digest = async (bytes: Uint8Array<ArrayBuffer>) =>
  [...new Uint8Array(await crypto.subtle.digest('SHA-256', bytes))].map((x) => x.toString(16).padStart(2, '0')).join('')

/** SHA-256 of the first and last MiB. Both the library and the cache also check the length of the file. */
export const sampleOf = async (bytes: Bytes) => {
  const first = await bytes.read(0, Math.min(MIB, bytes.size))
  const last = await bytes.read(Math.max(0, bytes.size - MIB), Math.min(MIB, bytes.size))
  const both = new Uint8Array(first.length + last.length)
  both.set(first)
  both.set(last, first.length)
  return digest(both)
}

/** The file, its decode and the version of the analysis. When a measured oracle supplies the entries,
 * include its hash so a different set of readings cannot inherit old decisions. */
export const keyOf = async (bytes: Bytes, frames: number, codec: string, hardware: boolean, analysis = ANALYSIS, oracle?: string) => {
  const sample = await sampleOf(bytes)
  const reference = oracle === undefined ? '' : `:${await digest(new TextEncoder().encode(oracle))}`
  return `${bytes.size}:${frames}:${sample}:${codec}:${hardware ? 'hardware' : 'software'}${reference}:${analysis}`
}

/** The key without its analysis version: the file and its decode. */
const fileOf = (key: string) => key.slice(0, key.lastIndexOf(':') + 1)

/** Recheck a saved local analysis against its readings and the new empty record. A different decoder, policy,
 * analysis version or timeline needs fresh measurements. */
export const restoreLocal = (empty: Record, value: Record): Record | undefined => {
  try {
    const r = parse(stringify(value))
    if (r.attempts === undefined || r.shots.some((s) => s.verdict === 'layers')) return
    const clean = parse(stringify(empty))
    if (stringify({ ...r, shots: [], attempts: 0 }) === stringify(clean)) return r
  } catch {
    // A partial or obsolete entry can be measured again.
  }
}

const done = <T>(r: IDBRequest<T>) => new Promise<T>((resolve, reject) => {
  r.onsuccess = () => resolve(r.result)
  r.onerror = () => reject(r.error ?? new Error('IndexedDB request failed'))
})

/** The store on the browser's IndexedDB (database `cadence`, object store `records`). */
export const storeOf = async (idb: IDBFactory = indexedDB, name = 'cadence') => {
  const request = idb.open(name, 1)
  request.onupgradeneeded = () => request.result.createObjectStore('records')
  const db = await done(request)
  const store = (mode: IDBTransactionMode) => db.transaction('records', mode).objectStore('records')
  return {
    /** The record kept for `key`, read once at open; every record of the same file under another analysis version is
     * deleted first. */
    open: async (key: string): Promise<Record | undefined> => {
      const keys = (await done(store('readonly').getAllKeys())).map(String)
      for (const k of keys) if (k !== key && fileOf(k) === fileOf(key)) await done(store('readwrite').delete(k))
      return (await done(store('readonly').get(key))) as Record | undefined
    },
    /** The record for `key` with one more entry, written at once (one small transaction). */
    add: (key: string, empty: Record, shot: Shot) => new Promise<Record>((resolve, reject) => {
      // read and written in one transaction: two entries in flight cannot lose one another
      const t = db.transaction('records', 'readwrite')
      const s = t.objectStore('records')
      let r: Record | undefined
      const get = s.get(key)
      get.onsuccess = () => {
        try {
          r = withShot((get.result as Record | undefined) ?? empty, shot)
          s.put(r, key)
        } catch (error) {
          t.abort()
          reject(error)
        }
      }
      t.oncomplete = () => resolve(r!)
      t.onerror = () => reject(t.error ?? new Error('IndexedDB transaction failed'))
    }),
    keys: async () => (await done(store('readonly').getAllKeys())).map(String),
    drop: (key: string) => done(store('readwrite').delete(key)),
    close: () => db.close(),
  }
}
export type Store = Awaited<ReturnType<typeof storeOf>>

/** The tab's empty record of a file whose oracle (or given header) is `r`: version 2, no shot, made by this analysis. */
export const emptyOf = (r: Record, decode: Record['decode']): Record => ({
  kind: 'cadence-record', version: 2, made: { by: 'tab', commit: ANALYSIS, run: '' },
  media: r.media, ...(decode && { decode }), fpsIn: r.fpsIn, fpsOut: r.fpsOut, shots: [],
  ...(r.policy && { policy: r.policy }), ...(r.attempts !== undefined && { attempts: 0 }),
})
