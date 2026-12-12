/** What the owner's page says a person when it cannot go on (band1): one plain sentence, what happened and what to do,
 * never a stack. The workers post their errors as messages; `sayOf` turns each into its sentence. */

import type { Policy, Record } from '../record/index.ts'

import { CHECKS } from '../record/index.ts'

/** The browser has no WebGPU (Firefox on Linux by default) or gives no adapter: the page starts nothing. */
export const NO_WEBGPU = 'This browser has no WebGPU here, so the page cannot convert the video: open it in Chrome or Edge.'
export const NO_ADAPTER = 'This browser gives the page no graphics adapter (WebGPU is turned off or the GPU is blocked), so it cannot convert the video: open it in Chrome or Edge with hardware acceleration on.'

/** Why WebGPU is missing here, or undefined when an adapter is had. */
export const webgpuMissing = async (gpu: GPU | undefined, power: 'default' | 'low-power'): Promise<string | undefined> => {
  if (!gpu) return NO_WEBGPU
  const adapter = await gpu.requestAdapter(power === 'default' ? {} : { powerPreference: power }).catch(() => null)
  return adapter ? undefined : NO_ADAPTER
}

/** The sentence for an error a worker posted (`message`: its text, maybe with a stack after a newline) about `file`. */
export const sayOf = (message: string, file: string): string => {
  // (an error turned to text by String() begins with its name: "Error: no adapter for default")
  const first = message.split('\n')[0]!.trim().replace(/^Error: /, '')
  const named = `"${file}"`
  if (/navigator\.gpu|requestAdapter/.test(first)) return NO_WEBGPU
  if (/^(no adapter|fallback adapter)/.test(first)) return NO_ADAPTER
  const codec = /^mkv: the video track is (\S+?):/.exec(first)
  if (codec) return `${named} has ${codec[1]} video, which this page does not read: it plays HEVC and H.264 video in .mkv files.`
  if (first.startsWith('mkv: no video track')) return `${named} has no video track: choose the episode's video file.`
  if (/^(mkv:|RangeError)/.test(first)) return `${named} cannot be read as a Matroska video: choose the episode's .mkv file.`
  const refused = /^codec: ([^,]+)/.exec(first)
  if (refused) return `This browser cannot decode the video of ${named} (${refused[1]}): open it in Chrome or Edge on a machine that decodes it in hardware.`
  if (/^(record:|unknown record version)/.test(first)) return `The record given with ${named} cannot be used (${first.replace(/^record: /, '')}): drop the video alone, or with its own record.`
  if (/device (was )?lost|GPU lost/i.test(first)) return 'The GPU stopped answering and the page could not start it again: reload the page.'
  return `The page stopped while playing ${named} (${first.slice(0, 160)}): reload the page and choose the file again.`
}

/** (wire2) The page's switch of the tab's own analysis in shadow: on only for `?shadow=1` exactly (wire3, the review
 * of 5c6c457, 10: held by a test, as the page reads it). */
export const shadowAsked = (search: string) => new URLSearchParams(search).get('shadow') === '1'

/** (wire3, the review of 5c6c457, 8) The page's words for an analysis that ended itself (the analyst's `ended`): the
 * seeds' cost or its speed on this machine is the GPU being too slow; its speed with the tab's own analysis on is that
 * analysis's time, not the GPU's. */
export const endedLine = (why: string) =>
  why.endsWith('the tab\'s own analysis on') ? 'analysis: off, the tab\'s own analysis (shadow) is too slow here: the film plays on at its own timing'
    : /seeds cost|speed/.test(why) ? 'analysis: off, this GPU is too slow' : `analysis: off (${why})`

/** (link3) The page's words on the card's arithmetic check (src/link/exact.ts), from the analyst's stats: nothing on a
 * card whose check passed (or never ran: an analysis the probe ended); else that it failed or could not run, and that
 * the tab's own linking stays off for it. */
export const exactLine = (exact: { why?: string, ran?: boolean } | undefined): string =>
  exact?.why === undefined ? '' : `the card's arithmetic check ${exact.ran === false ? 'could not run' : 'failed'}, so the tab's own linking stays off (${exact.why}); `

/** (held1) The page's words about the record a film plays from: whose decisions they are and, for a reference's run of
 * 11 Dec on, what it was made with (`policyLine`); with the analyst, of the reference's analysis it reads. Empty for a
 * record that says neither (the tab's own, a reference's run of before 11 Dec). */
export const recordLine = (r: Pick<Record, 'made' | 'policy'> | undefined, oracle = false): string =>
  r?.policy === undefined || !r.made.run ? '' : `${oracle ? 'the reference\'s analysis' : 'record'}: run ${r.made.run}, made with ${policyLine(r.policy)}; `

/** (flags1 F3) The play's own numbers on the page's line, counted from the last switch of the setting: the shots
 * converted, the frames skipped in them (the owner's word for an output the setting does not convert), and the shots
 * the player itself showed at source timing, with why (`behind`: its own timing; `unreadable`). */
export const playLine = (s: { converted: readonly unknown[], fellBack: readonly { shot: number, why?: string }[], totals: { held: number } }) =>
  `shots converted ${s.converted.length} (frames skipped ${s.totals.held}), shots the player kept original ${s.fellBack.length}${s.fellBack.length ? ` (${s.fellBack.map((f) => `${f.shot}: ${f.why}`).join(', ')})` : ''}`

/** (flags1 F3) The labels of the panel "Each check": each check, each act, the carried check at `shot` (it reads two
 * frame pairs), the edge's depth and the fallback. */
export const CHECK_WORDS = { edge: 'Frame edge', blob: 'Made-up pixels', stuck: 'Stuck pixels', torn: 'Torn pixels', carried: 'Carried drawing', dragged: 'Motion taken back' } as const
export const ACT_WORDS = { skip: 'Skip', keep: 'Show', shot: 'Whole shot original' } as const
export const CARRIED_SHOT = 'Shot original if a drawing is carried over two frame pairs'
export const DEEP_WORDS = 'Edge from (px)'
export const FALLBACK_WORDS = 'Original when over half are skipped'

/** The same check and action labels as the panel, grouped by action. A carried drawing
 * needs two pairs for the whole shot to stay original, even with every action at shot. */
export const policyLine = (p: Policy) => {
  const words: string[] = []
  for (const act of ['skip', 'keep', 'shot'] as const) {
    const names = CHECKS.filter((c) => p[c] === act && !(c === 'carried' && act === 'shot')).map((c) => CHECK_WORDS[c])
    if (names.length) words.push(names.length === CHECKS.length ? `${ACT_WORDS[act]} for every check` : `${ACT_WORDS[act]} (${names.join(', ')})`)
  }
  if (p.carried === 'shot') words.push(CARRIED_SHOT)
  words.push(`frame edge from ${p.edge_deep} px`)
  if (CHECKS.some((c) => p[c] === 'skip')) words.push(p.held_share < 1 ? `original if over ${Number((p.held_share * 100).toFixed(2))}% skipped` : 'no skip limit')
  return words.join(', ')
}
