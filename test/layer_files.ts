import { isAbsolute, join, relative, extname } from 'node:path'
import { realPath } from './result_paths.ts'
/** A saved state placement, expressed at an integer pixel origin in a source frame. */
export interface Placement { frame: number; state: number; x: number; y: number; error?: number }
/** Saved drawing roster and the source frames using each drawing. */
export interface Layer { layer: number; states: number; files?: string[]; placements: Placement[] }
/** Extraction manifest shared by the Python and TypeScript tools. */
export interface Scene { shot: string; frames: number; size: [number, number]; plate: { file: string; at: [number, number][] }; layers: Layer[] }
/** Resolve declared state PNGs, validating the roster and paths including symlink targets. */
export function statePaths(root: string, layer: Layer): string[] {
  root = realPath(root)
  if (!Number.isSafeInteger(layer.layer) || layer.layer < 1 || !Number.isSafeInteger(layer.states) || layer.states < 0) throw new Error('Positive layer ID and nonnegative state count required')
  const names = layer.files ?? Array.from({ length: layer.states }, (_, i) => `layer-${layer.layer}/state-${String(i).padStart(3, '0')}.png`)
  if (!Array.isArray(names) || names.length !== layer.states) throw new Error('State files must match the declared state count')
  const seen = new Set<string>()
  return names.map(name => {
    if (typeof name !== 'string' || !name) throw new Error('State filename must be a nonempty relative PNG path')
    const path = join(root, name), resolved = realPath(path), rel = relative(root, resolved)
    if (isAbsolute(name) || name.split('/').includes('..') || extname(name).toLowerCase() !== '.png' || !rel || rel.startsWith('../') || isAbsolute(rel)) throw new Error('State path escapes source directory or is not a relative PNG')
    if (seen.has(resolved)) throw new Error('Duplicate state file')
    seen.add(resolved); return path
  })
}
