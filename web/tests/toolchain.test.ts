/// <reference types="node" />
import { readdirSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vite-plus/test'

// The toolchain is the owner's media-player's, pinned exactly: vite-plus ships vite as vite-plus-core and bundles its
// own vitest, and a pin left behind on a bump keeps installing the previous runner. No package here may be one the
// owner's other repositories do not already use, so every version is exact.
const ROOT = join(import.meta.dirname, '..')
const manifest = JSON.parse(readFileSync(join(ROOT, 'package.json'), 'utf8'))
const lock = JSON.parse(readFileSync(join(ROOT, 'package-lock.json'), 'utf8'))

type LockEntry = { name?: string, version: string, dependencies?: Record<string, string>, hasInstallScript?: boolean, optional?: boolean }

const packages = lock.packages as Record<string, LockEntry>
const installed = (pattern: RegExp): [string, LockEntry][] => Object.entries(packages).filter(([path]) => pattern.test(path))

describe('the vite-plus toolchain is pinned as one release', () => {
  const vitePlus = packages['node_modules/vite-plus']!
  const core = `npm:@voidzero-dev/vite-plus-core@${vitePlus.version}`

  it('the vite alias names the core of the installed vite-plus, everywhere npm reads it', () => {
    expect(manifest.devDependencies['vite-plus']).toBe(vitePlus.version)
    expect(manifest.devDependencies.vite).toBe(core)
    expect(manifest.overrides.vite).toBe(core)
    const vites = installed(/(^|\/)node_modules\/vite$/).map(([, entry]) => `${entry.name}@${entry.version}`)
    expect(vites).toEqual([`@voidzero-dev/vite-plus-core@${vitePlus.version}`])
  })

  it('the vitest pin is the vitest vite-plus itself depends on, and one vitest is installed', () => {
    expect(manifest.overrides.vitest).toBe(vitePlus.dependencies?.vitest)
    const copies = installed(/(^|\/)node_modules\/(vitest|@vitest\/[^/]+)$/)
    expect(copies.length, 'the scan found no vitest at all, so it proves nothing').toBeGreaterThan(1)
    expect(copies.filter(([, entry]) => entry.version !== manifest.overrides.vitest).map(([path]) => path)).toEqual([])
  })
})

describe('the manifest and the lock', () => {
  it('names every development dependency at an exact version, and no runtime dependency', () => {
    expect(manifest.dependencies).toBeUndefined()
    const ranged = Object.entries(manifest.devDependencies as Record<string, string>)
      .filter(([, version]) => !/^(npm:@[\w-]+\/[\w-]+@)?\d+\.\d+\.\d+$/.test(version))
    expect(ranged).toEqual([])
  })

  it('records every range the manifest declares, and an installed entry for each', () => {
    const root = packages[''] as unknown as Record<string, Record<string, string> | undefined>
    expect(root.devDependencies).toEqual(manifest.devDependencies)
    const missing = Object.keys(manifest.devDependencies).filter((name) => !packages[`node_modules/${name}`])
    expect(missing).toEqual([])
  })

  // installed with --ignore-scripts; the only entries with a script are fsevents, optional and for macOS
  it('reaches no package with an install script but the optional fsevents', () => {
    const scripted = installed(/./).filter(([, entry]) => entry.hasInstallScript)
    expect(scripted.filter(([path, entry]) => !(path.endsWith('/fsevents') && entry.optional))).toEqual([])
  })
})

// The rig is told where its hold files and results are (CADENCE_HOLD, CADENCE_OUT): a path of one machine's home written
// in a file would make a run on another checkout skip the hold, or name a person in the repository.
describe('the tree', () => {
  it('names no home directory in any file of its own', () => {
    const home = new RegExp(['', 'home', '[a-z]'].join('/'))
    const own = (readdirSync(ROOT, { recursive: true }) as string[])
      .filter((path) => !path.startsWith('node_modules') && !path.endsWith('package-lock.json') && /\.(ts|json|md|sh|py|wgsl|html)$/.test(path))
    expect(own.length, 'the scan found no file at all, so it proves nothing').toBeGreaterThan(20)
    expect(own.filter((path) => home.test(readFileSync(join(ROOT, path), 'utf8')))).toEqual([])
  })
})
