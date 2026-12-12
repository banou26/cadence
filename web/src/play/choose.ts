/** What the owner's page plays for the files a person gives it (wire1's rule, made a function by band1 so that a test
 * holds it): the video among them, and its record. A record given with the video (a .json whose media name is the
 * video's) wins, and no analyst runs; else, with the reference's analysis of a file of that name (the oracle), the
 * analyst makes the record as the film plays, starting from an empty one; else a record the page knows of that name;
 * else the file plays as the original, every frame at its own time. A .json given that is no record, or a record of
 * another file, is said and not used. */

import type { Record } from '../record/index.ts'

import { emptyOf, sampleOf } from '../analyse/store.ts'
import { parse, stringify } from '../record/index.ts'
import { fileBytes } from './mkv.ts'

/** A dropped record. Missing text means the browser could not read the file. */
export type Given = { name: string, text: string | undefined }
/** A bundled record, read on demand after checking the video locally. */
export type Edition = { size: number, sample: string, load: () => Promise<{ default: string }>, oracle?: boolean }
/** The chooser and the record reader must agree on which files to open as text. */
export const isRecordFile = (name: string) => name.toLowerCase().endsWith('.json')
export type Choice =
  | { video: undefined, say: string }
  | {
    video: string
    /** the reference's analysis of the file: the analyst runs from it */
    oracle?: string
    /** The same analysis, already checked for the player. */
    reference?: Record
    /** the record the player starts from; none: the file plays as the original */
    record?: string
    /** why it plays as the original */
    plain?: string
    /** the .json files given that are not used, and why, in plain words */
    unused: string[]
  }

/** The media name of a record's text, or why it is no record. */
const nameOf = (text: string): { name: string } | { why: string } => {
  try {
    const r = JSON.parse(text) as { kind?: string, media?: { name?: unknown } }
    if (r.kind !== 'cadence-record' || typeof r.media?.name !== 'string') return { why: 'it is not a record of this player' }
    return { name: r.media.name }
  } catch {
    return { why: 'it is not a record of this player (not JSON)' }
  }
}

/** `files`: the names of the files given and the text of each .json among them; `known`, `oracles`: the records and the
 * reference's analyses the page carries. */
export const choose = (names: string[], given: Given[], known: string[], oracles: string[]): Choice => {
  const video = names.find((n) => !isRecordFile(n))
  if (video === undefined) return { video, say: 'No video file among those given: choose the video itself (an .mkv), with its record if you have one.' }
  const unused: string[] = []
  const records: string[] = []
  for (const g of given) {
    if (g.text === undefined) {
      unused.push(`Could not read "${g.name}"`)
      continue
    }
    const n = nameOf(g.text)
    if ('why' in n) unused.push(`"${g.name}" is not used: ${n.why}`)
    else if (n.name !== video) unused.push(`"${g.name}" is not used: it is the record of "${n.name}", not of "${video}"`)
    else records.push(g.text)
  }
  const named = (r: string) => (JSON.parse(r) as { media?: { name?: string } }).media?.name === video
  const oracle = records.length ? undefined : oracles.find(named)
  const reference = oracle ? parse(oracle) : undefined
  const record = reference ? stringify(emptyOf(reference, undefined)) : [...records, ...known].find(named)
  return {
    video, unused,
    ...(oracle !== undefined && { oracle, reference }),
    ...(record !== undefined ? { record } : { plain: `"${video}" plays as the original: there is no record of it, and the tab cannot yet judge a shot by itself` }),
  }
}

/** A matching record supplied by the viewer wins. Otherwise only try a bundled record when the size and both
 * ends of the file match. The record must still name the video. A failed lookup leaves the original playable. */
export const chooseFiles = async (files: File[], given: Given[], library: readonly Edition[]): Promise<Choice> => {
  const names = files.map((f) => f.name)
  const choice = choose(names, given, [], [])
  if (choice.video === undefined || choice.record !== undefined) return choice
  const video = files.find((f) => f.name === choice.video)!
  const candidates = library.filter((e) => e.size === video.size)
  if (!candidates.length) return choice
  try {
    const sample = await sampleOf(fileBytes(video))
    const edition = candidates.find((e) => e.sample === sample)
    if (!edition) return choice
    const { default: data } = await edition.load()
    return choose(names, given, edition.oracle ? [] : [data], edition.oracle ? [data] : [])
  } catch {
    return { ...choice, plain: `"${video.name}" plays as the original because its built-in record could not be loaded.` }
  }
}
