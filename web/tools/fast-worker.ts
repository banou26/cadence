/// <reference types="node" />
import assert from 'node:assert/strict'
import { readFileSync, writeFileSync } from 'node:fs'
import { join, resolve } from 'node:path'
import { build } from 'vite-plus'

const web = resolve(import.meta.dirname, '..')
type Library = { host: string, worker: string }

/** Compile the two entries together, without touching either build directory. */
export const compileLibrary = async (mode: 'production' | 'fast'): Promise<Library> => {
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
export const fastWorkerFor = (regular: Library, fast: Library) => {
  assert(regular.host && regular.host === fast.host, 'The two Cadence hosts differ')
  assert(regular.worker && fast.worker && regular.worker !== fast.worker, 'Expected two distinct workers')
  return fast.worker
}

if (import.meta.main) {
  const dist = join(web, 'library/dist')
  const regular = { host: readFileSync(join(dist, 'index.js'), 'utf8'), worker: readFileSync(join(dist, 'worker.js'), 'utf8') }
  const worker = fastWorkerFor(regular, await compileLibrary('fast'))
  writeFileSync(join(dist, 'fast-worker.js'), worker, { flag: 'wx' })
}
