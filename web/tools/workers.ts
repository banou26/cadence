/// <reference types="node" />
import assert from 'node:assert/strict'
import { readFileSync, writeFileSync } from 'node:fs'
import { join, resolve } from 'node:path'
import { build } from 'vite-plus'

const web = resolve(import.meta.dirname, '..')
type Library = { host: string, worker: string }

/** Compile the two entries together, without touching either build directory. */
export const compileLibrary = async (mode: 'production' | 'fast' | 'reference'): Promise<Library> => {
  const built = await build({ mode, root: web, configFile: join(web, 'library/vite.config.ts'), logLevel: 'silent', build: { write: false } })
  const files = (Array.isArray(built) ? built : [built]).flatMap((b) => 'output' in b ? b.output : [])
  const code = (name: string) => {
    const file = files.find((f) => f.fileName === name)
    assert(file?.type === 'chunk' && file.code.length, 'Missing library entry ' + name)
    return file.code
  }
  return { host: code('index.js'), worker: code('worker.js') }
}

/** Only workers with the same host can share a package entry. */
export const referenceWorkerFor = (fast: Library, reference: Library) => {
  assert(fast.host && fast.host === reference.host, 'The two Cadence hosts differ')
  assert(fast.worker && reference.worker && fast.worker !== reference.worker, 'Expected two distinct workers')
  return reference.worker
}

if (import.meta.main) {
  const dist = join(web, 'library/dist')
  const fast = { host: readFileSync(join(dist, 'index.js'), 'utf8'), worker: readFileSync(join(dist, 'worker.js'), 'utf8') }
  const worker = referenceWorkerFor(fast, await compileLibrary('reference'))
  writeFileSync(join(dist, 'reference-worker.js'), worker, { flag: 'wx' })
}
