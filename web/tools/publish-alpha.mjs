import assert from 'node:assert/strict'
import { execFileSync, spawnSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { setTimeout as wait } from 'node:timers/promises'

import { releasePlan } from './npm-release.ts'

const [directory, version, expected] = process.argv.slice(2)
const name = '@banou/cadence'
const spec = name + '@' + version
const registry = 'https://registry.npmjs.org'
const manifest = JSON.parse(readFileSync(new URL('../library/package.json', import.meta.url), 'utf8'))
assert.equal(manifest.name, name)
assert.equal(manifest.version, version)
assert.match(version, /^\d+\.\d+\.\d+-alpha\.\d+$/)
assert.equal(process.env.GITHUB_REPOSITORY, 'banou26/cadence')
assert.equal(process.env.GITHUB_REF, 'refs/heads/main')
const archive = resolve(directory, 'banou-cadence-' + version + '.tgz')
const integrity = data => 'sha512-' + createHash('sha512').update(data).digest('base64')
assert.equal(integrity(readFileSync(archive)), expected, 'The build and publish jobs received different archives')
const pkg = JSON.parse(execFileSync('tar', ['xOf', archive, 'package/package.json'], { encoding: 'utf8' }))
assert.equal(pkg.name, name)
assert.equal(pkg.version, version)
assert.equal(pkg.private, undefined)
assert.equal(pkg.repository.url, 'git+https://github.com/banou26/cadence.git')

const npm = (...args) => {
  const result = spawnSync('npm', [...args, '--registry=' + registry], { encoding: 'utf8' })
  if (result.error) throw result.error
  const log = result.stdout + result.stderr
  process.stdout.write(log)
  if (result.status === 0) return
  // A retry can reach npm after its 202 response and before it serves the accepted package.
  if (args[0] === 'publish' && /\b409\b/.test(log) && log.includes('Cannot publish over previously staged version')) return
  throw new Error('npm ' + args[0] + ' failed for ' + spec)
}
const read = async (path, confirming) => {
  let response
  try {
    response = await fetch(registry + path, { cache: 'no-store', signal: AbortSignal.timeout(20_000) })
    if (response.ok) return Buffer.from(await response.arrayBuffer())
  } catch (error) {
    if (!confirming) throw error
    return
  }
  if (confirming && ([404, 408, 429].includes(response.status) || response.status >= 500)) return
  throw new Error('npm registry returned HTTP ' + response.status)
}
const plan = async (confirming = false) => {
  const bytes = await read('/@banou%2fcadence?release=' + version + '&at=' + Date.now(), confirming)
  if (bytes) return releasePlan(JSON.parse(bytes.toString()), version, expected)
}

// npm can accept the publish several minutes before the version and its tarball are both readable.
if ((await plan()).publish) {
  npm('publish', archive, '--ignore-scripts', '--access=public', '--tag=alpha')
}
const deadline = Date.now() + 60 * 60_000
let tagged = false
while (true) {
  const next = await plan(true)
  if (next && !next.publish) {
    const download = await read('/@banou/cadence/-/cadence-' + version + '.tgz', true)
    if (download) {
      assert.equal(integrity(download), expected, 'npm served different bytes')
      if (!next.alpha && !next.latest) break
      if (!tagged) {
        if (next.alpha) npm('dist-tag', 'add', spec, 'alpha')
        if (next.latest) npm('dist-tag', 'add', spec, 'latest')
        tagged = true
      }
    }
  }
  assert(Date.now() < deadline, 'npm has not finished processing this release. Verify the registry before retrying.')
  console.log('Waiting for npm to serve', spec)
  await wait(20_000)
}
console.log('Verified', spec, expected)
