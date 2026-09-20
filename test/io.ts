import { createHash } from 'node:crypto'
import { readFileSync, lstatSync } from 'node:fs'
import { join, basename } from 'node:path'
import { type Raster, readImage } from './wasm.ts'
import { realPath, validateResultDirectory } from './result_paths.ts'

/** Require a runtime invariant before consuming or publishing an artifact. */
export function requireValue(condition: unknown, message: string): asserts condition { if (!condition) throw new Error(message) }
/** SHA-256 of the exact bytes in a local artifact. */
export function digest(path: string): string { return createHash('sha256').update(readFileSync(path)).digest('hex') }
/** Verify that every bound input/output still has its recorded bytes. */
export function verify(bindings: Record<string, string>): void { for (const [path, expected] of Object.entries(bindings)) requireValue(digest(path) === expected, `Changed input/output: ${path}`) }
/** Require a safe integer and optional minimum. */
export function integer(value: unknown, minimum?: number): number {
  requireValue(typeof value === 'number' && Number.isSafeInteger(value) && (minimum === undefined || value >= minimum), 'Invalid integer')
  return value
}
/** Read a uint16 PNG with the exact expected channel count. */
export function picture(path: string, channels: number): Raster<Uint16Array> {
  const image = readImage(path)
  requireValue(image.data instanceof Uint16Array && image.channels === channels, `Expected uint16 ${channels}-channel PNG: ${path}`)
  return image as Raster<Uint16Array>
}
/** Validate direct output files while excluding all input paths and existing linked files. */
export function reviewOutputs(output: string, names: string[], protectedPaths: Iterable<string>): Record<string, string> {
  output = validateResultDirectory(output)
  const existing = lstatSync(output, { throwIfNoEntry: false })
  requireValue(!existing || existing.isDirectory(), 'Review output must be a directory')
  const protectedSet = new Set([...protectedPaths].map(p => realPath(p)))
  return Object.fromEntries(names.map(name => {
    requireValue(basename(name) === name, 'Review filenames must be direct children')
    const path = join(output, name), stat = lstatSync(path, { throwIfNoEntry: false })
    requireValue(!stat || !stat.isSymbolicLink(), 'Review output may not be a symlink')
    requireValue(!protectedSet.has(realPath(path)), 'Review output overlaps an input file')
    requireValue(!stat || stat.isFile() && stat.nlink === 1, 'Review output must be a regular unlinked file')
    return [name, path]
  }))
}
/** Bounded cache for decoded drawing images; entries remain JavaScript-owned. */
export function imageCache(capacity = 16): (path: string) => Raster<Uint16Array> {
  const cache = new Map<string, Raster<Uint16Array>>()
  return path => {
    let image = cache.get(path)
    if (image) cache.delete(path); else image = picture(path, 4)
    cache.set(path, image)
    if (cache.size > capacity) cache.delete(cache.keys().next().value!)
    return image
  }
}
