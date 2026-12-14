/// <reference types="node" />
import assert from 'node:assert/strict'

type Release = { name: string, version: string }
type Dist = { integrity?: string }
type Registry = { versions: Record<string, { dist: Dist }>, 'dist-tags': Record<string, string> }

/** The one tarball npm built. npm 11 returns an array and npm 12 keys the report by package name. */
export const packedRelease = (json: string, { name, version }: Release) => {
  const reports = JSON.parse(json)
  const entries = Array.isArray(reports) ? reports : Object.values(reports)
  assert.equal(entries.length, 1, 'Expected exactly one package')
  const [report] = entries
  assert.equal(report.name, name)
  assert.equal(report.version, version)
  assert.equal(report.filename, name.slice(1).replace('/', '-') + '-' + version + '.tgz')
  assert.match(report.integrity, /^sha512-[A-Za-z0-9+/]{86}==$/)
  return report
}

const sequence = (version: string) => {
  const match = /^(\d+\.\d+\.\d+)-alpha\.(\d+)$/.exec(version)
  return match && { base: match[1], number: Number(match[2]) }
}

/** Retry an interrupted alpha release only with the same bytes. Never move an existing stable
 * default tag, or an alpha tag from a newer version, back to this candidate. */
export const releasePlan = (doc: Registry, version: string, integrity: string) => {
  const candidate = sequence(version)
  assert(candidate, 'Expected an alpha version')
  const tags = doc['dist-tags']
  const current = tags.alpha && sequence(tags.alpha)
  if (current) {
    assert.equal(current.base, candidate.base, 'Review the alpha series before changing it')
    assert(current.number <= candidate.number, 'A newer alpha is already published')
  }
  const existing = doc.versions[version]
  if (existing) assert.equal(existing.dist.integrity, integrity, 'Published version has different bytes')
  const latest = tags.latest && sequence(tags.latest)
  return {
    publish: !existing,
    alpha: tags.alpha !== version,
    latest: !!latest && latest.base === candidate.base && latest.number < candidate.number,
  }
}
