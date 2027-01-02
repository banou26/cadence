import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { build } from 'vite'

const root = fileURLToPath(new URL('../', import.meta.url))
const fast = readFileSync(new URL(import.meta.resolve('@banou/cadence/fast-worker.js')))
const reference = readFileSync(new URL(import.meta.resolve('@banou/cadence/reference-worker.js')))
assert(fast.equals(readFileSync(new URL(import.meta.resolve('@banou/cadence/worker.js')))))
assert(!reference.equals(fast))

for (const [mode, chosen, other] of [['production', fast, reference], ['fast', fast, reference], ['reference', reference, fast]]) {
  const result = await build({ mode, root, logLevel: 'silent', build: { write: false } })
  const files = [result].flat().flatMap(r => r.output)
  const assets = files.filter(f => f.type === 'asset' && f.fileName.endsWith('.js'))
  const matches = bytes => assets.filter(f => bytes.equals(Buffer.from(f.source)))
  const selected = matches(chosen)
  assert.equal(selected.length, 1, `Wrong worker for ${mode}`)
  assert.equal(matches(other).length, 0, `Unused worker bundled for ${mode}`)
  assert(files.some(f => f.type === 'chunk' && f.code.includes(selected[0].fileName)))
}
