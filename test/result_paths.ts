import { lstatSync, readlinkSync, realpathSync } from 'node:fs'
import { join, resolve, relative, dirname, basename } from 'node:path'
import { ROOT } from './wasm.ts'
/** Stable parent for the existing market-pan results. */
export const RESULT_ROOT = join(ROOT, 'test/out/layers-market-pan')
/** Resolve existing symlinks, including existing parents of files not yet created. */
export function realPath(path: string, links = 0): string {
  path = resolve(path)
  if (links > 40) throw new Error('Too many symbolic links')
  const stat = lstatSync(path, { throwIfNoEntry: false })
  if (stat?.isSymbolicLink()) return realPath(resolve(dirname(path), readlinkSync(path)), links + 1)
  return stat ? realpathSync(path) : dirname(path) === path ? path : join(realPath(dirname(path), links), basename(path))
}
/** Reject the result parent and additional experiment folders inside it. */
export function validateResultDirectory(directory: string): string {
  const path = realPath(directory), rel = relative(realPath(RESULT_ROOT), path)
  if (!rel) throw new Error('Write results in original/, aligned/, or diagnostics/, not the parent')
  if (rel !== '..' && !rel.startsWith('../') && !['original', 'aligned', 'diagnostics'].includes(rel)) throw new Error('Reuse the three result folders; no additional experiment folders')
  return path
}
/** Choose the stable aligned directory for historical parent inputs, otherwise reuse the source. */
export function resultDirectory(source: string, output?: string): string {
  source = realPath(source)
  return validateResultDirectory(output ?? (source === realPath(RESULT_ROOT) ? join(RESULT_ROOT, 'aligned') : source))
}
