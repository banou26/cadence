/// <reference types="node" />
import { existsSync, readFileSync, writeFileSync } from 'node:fs'

/** The ratchet of the two arithmetic lints (pin1, step 0b): the counts per file and kind are stored in a JSON file beside
 * each lint. A count above its stored number is a new unpinned operation; a count below it means the stored number must
 * be lowered in the same commit, so the file always tells the truth. A file with every count at zero is pinned and
 * stays there. CADENCE_RATCHET=lower rewrites the stored file when no count rose (or writes it when there is none). */
export type Counts = Record<string, Record<string, number>>
export type Stored = { counts: Counts, unknown: Record<string, string[]> }

/** every difference between the stored and the measured counts, in words */
export const differences = (stored: Counts, actual: Counts): string[] => {
  const out: string[] = []
  for (const file of [...new Set([...Object.keys(stored), ...Object.keys(actual)])].sort()) {
    const s = stored[file], a = actual[file]
    if (!s) { out.push(`${file}: not stored (a new file is stored with its counts in the same commit)`); continue }
    if (!a) { out.push(`${file}: stored but not scanned (remove it in the same commit)`); continue }
    for (const kind of [...new Set([...Object.keys(s), ...Object.keys(a)])].sort()) {
      const was = s[kind] ?? 0, now = a[kind] ?? 0
      if (now > was) out.push(`${file} ${kind}: ${now}, above the stored ${was} (a new unpinned operation)`)
      if (now < was) out.push(`${file} ${kind}: ${now}, below the stored ${was} (lower the stored number in this commit)`)
    }
  }
  return out
}

/** whether any count rose or appeared, or a name of unknown type appeared (lowering mode refuses to write then) */
const rose = (stored: Stored, actual: Stored) =>
  Object.entries(actual.counts).some(([file, a]) =>
    !stored.counts[file] || Object.entries(a).some(([kind, n]) => n > (stored.counts[file]![kind] ?? 0))) ||
  Object.entries(actual.unknown).some(([file, names]) => names.some((n) => !(stored.unknown[file] ?? []).includes(n)))

const sorted = (c: Counts): Counts => Object.fromEntries(Object.keys(c).sort().map((f) =>
  [f, Object.fromEntries(Object.entries(c[f]!).filter(([, n]) => n > 0).sort(([a], [b]) => a.localeCompare(b)))]))

export const format = (s: Stored): string => {
  const lines = ['{', '  "counts": {']
  const files = Object.keys(s.counts).sort()
  files.forEach((f, i) => lines.push(`    ${JSON.stringify(f)}: ${JSON.stringify(sorted(s.counts)[f]).replaceAll('":', '": ').replaceAll(',"', ', "')}${i < files.length - 1 ? ',' : ''}`))
  lines.push('  },', '  "unknown": {')
  const u = Object.keys(s.unknown).filter((f) => s.unknown[f]!.length).sort()
  u.forEach((f, i) => lines.push(`    ${JSON.stringify(f)}: ${JSON.stringify(s.unknown[f]).replaceAll(',"', ', "')}${i < u.length - 1 ? ',' : ''}`))
  lines.push('  }', '}', '')
  return lines.join('\n')
}

/** the stored counts; in lowering mode (CADENCE_RATCHET=lower, or `lower` given) the file is first rewritten if no count
 * rose and no name of unknown type appeared */
export const stored = (path: string, actual: Stored, lower = process.env.CADENCE_RATCHET === 'lower'): Stored => {
  if (!existsSync(path)) {
    if (lower) writeFileSync(path, format(actual))
    else return { counts: {}, unknown: {} }
  }
  const s = JSON.parse(readFileSync(path, 'utf8')) as Stored
  if (lower && !rose(s, actual)) {
    writeFileSync(path, format(actual))
    return actual
  }
  return s
}
