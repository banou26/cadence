// The record's self-check (flags1 design A2) on record files, for the tool that writes them (tools/record.py
// --readings): parse, then decide under the record's own policy on every attempt. One line a failure; one line a file
// that passes. Exit 1 on any failure, and when no file is given. `-` reads standard input.
//   node tools/selfcheck.ts <record.json>...
import { readFileSync } from 'node:fs'

import { parse, selfCheck, undecidable } from '../src/record/index.ts'

const files = process.argv.slice(2)
if (!files.length) {
  console.error('selfcheck: no record given: node tools/selfcheck.ts <record.json>... (- reads standard input)')
  process.exit(1)
}
let failed = false
for (const file of files) {
  const lines = (() => {
    try {
      const r = parse(readFileSync(file === '-' ? 0 : file, 'utf8'), false)
      const why = undecidable(r)
      if (why) return [`not checked: ${why}`]
      const bad = selfCheck(r)
      if (bad.length) return bad
      const moved = r.shots.filter((s) => s.moved)
      console.log(`${file}: ${r.attempts} attempts, ${moved.length} moved, ${moved.reduce((n, s) => n + (s.moved!.held?.length ?? 0), 0)} held: each gives its decision`)
      return []
    } catch (error) {
      return [(error instanceof Error ? error.message : String(error)).replace(/^record: /, '')]
    }
  })()
  for (const line of lines) console.log(`${file}: ${line}`)
  failed ||= lines.length > 0
}
process.exit(failed ? 1 : 0)
