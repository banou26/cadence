import { readFileSync } from 'node:fs'
import { describe, expect, it } from 'vite-plus/test'
import { packedRelease, releasePlan } from '../tools/npm-release.ts'

const name = '@banou/cadence'
const version = '0.1.0-alpha.10'
const previous = '0.1.0-alpha.9'
const integrity = 'sha512-' + 'a'.repeat(86) + '=='
const report = { name, version, integrity, filename: 'banou-cadence-' + version + '.tgz' }

describe('the npm release archive', () => {
  it('routes both standard and explicit fast imports to one file and keeps the reference worker selectable', () => {
    const manifest = JSON.parse(readFileSync(new URL('../library/package.json', import.meta.url), 'utf8'))
    expect(manifest.exports['./worker.js']).toBe('./dist/worker.js')
    expect(manifest.exports['./fast-worker.js']).toBe('./dist/worker.js')
    expect(manifest.exports['./reference-worker.js']).toBe('./dist/reference-worker.js')
  })

  it('checks npm 11 and npm 12 reports against the local version', () => {
    for (const value of [[report], { [name]: report }]) {
      expect(packedRelease(JSON.stringify(value), report)).toEqual(report)
    }
    for (const value of [[], [report, report], [{ ...report, name: 'other' }], [{ ...report, version: previous }],
      [{ ...report, integrity: '' }], [{ ...report, filename: '../other.tgz' }]]) {
      expect(() => packedRelease(JSON.stringify(value), report)).toThrow()
    }
  })

  it('repairs tags after a partial publish and leaves a stable default alone', () => {
    const tags = { alpha: previous, latest: previous }
    const versions = { [version]: { dist: { integrity } } }
    expect(releasePlan({ versions: {}, 'dist-tags': tags }, version, integrity).publish).toBe(true)
    const resume = (alpha: string, latest: string) => releasePlan({ versions, 'dist-tags': { alpha, latest } }, version, integrity)
    expect(resume(version, previous)).toEqual({ publish: false, alpha: false, latest: true })
    expect(resume(previous, version)).toEqual({ publish: false, alpha: true, latest: false })
    expect(resume(version, version)).toEqual({ publish: false, alpha: false, latest: false })
    expect(resume(version, '0.1.0').latest).toBe(false)
    expect(resume(version, '0.1.0-alpha.11').latest).toBe(false)
    expect(() => resume('0.1.0-alpha.11', previous)).toThrow(/newer/)
    expect(() => releasePlan({ versions, 'dist-tags': tags }, version, 'changed')).toThrow(/different bytes/)
    expect(() => releasePlan({ versions, 'dist-tags': tags }, '0.1.0', integrity)).toThrow(/alpha version/)
  })
})
