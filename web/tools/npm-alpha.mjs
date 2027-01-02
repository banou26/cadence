import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { copyFileSync, cpSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { pathToFileURL } from 'node:url'
import { build } from 'vite'
import { packedRelease } from './npm-release.ts'

const web = resolve(import.meta.dirname, '..')
const library = join(web, 'library')
const manifest = JSON.parse(readFileSync(join(library, 'package.json'), 'utf8'))
assert.equal(manifest.name, '@banou/cadence')
assert.equal(manifest.private, true)
assert.equal(manifest.repository.url, 'git+https://github.com/banou26/cadence.git')
assert.match(manifest.version, /^\d+\.\d+\.\d+-alpha\.\d+$/)
assert(process.argv.length <= 3, 'Usage: npm run stage:alpha -- [new directory]')
const destination = process.argv[2] && resolve(process.argv[2])
const scratch = mkdtempSync(join(tmpdir(), 'cadence-alpha-'))
const stage = join(scratch, 'package')
const consumer = join(scratch, 'consumer')
const npm = (cwd, ...args) => execFileSync('npm', [...args, '--offline', '--ignore-scripts', '--no-audit', '--no-fund'], { cwd, encoding: 'utf8' })

try {
  const pkg = { ...manifest, publishConfig: { access: 'public', tag: 'alpha' } }
  delete pkg.private
  mkdirSync(stage)
  copyFileSync(join(library, 'README.md'), join(stage, 'README.md'))
  cpSync(join(library, 'dist'), join(stage, 'dist'), { recursive: true })
  writeFileSync(join(stage, 'package.json'), JSON.stringify(pkg, null, 2) + '\n')
  const packed = packedRelease(npm(stage, 'pack', '--json', '--pack-destination', scratch), pkg)
  const files = ['README.md', 'package.json', 'dist/index.js', 'dist/worker.js', 'dist/reference-worker.js', 'dist/index.d.ts', 'dist/messages.d.ts', 'dist/colour.d.ts']
  assert.deepEqual(packed.files.map((f) => f.path).sort(), files.sort())
  const tarball = join(scratch, packed.filename)
  const dry = JSON.parse(npm(stage, 'publish', tarball, '--dry-run', '--tag=alpha', '--access=public', '--json'))
  assert.equal((dry[pkg.name] ?? dry).integrity, packed.integrity)

  mkdirSync(consumer)
  writeFileSync(join(consumer, 'package.json'), '{"private":true,"type":"module"}\n')
  npm(consumer, 'install', '--no-save', '--package-lock=false', tarball)
  const installed = join(consumer, 'node_modules', pkg.name)
  for (const file of files) assert(readFileSync(join(installed, file)).equals(readFileSync(join(stage, file))), file)
  const fastSource = readFileSync(join(installed, 'dist/worker.js'), 'utf8')
  const referenceSource = readFileSync(join(installed, 'dist/reference-worker.js'), 'utf8')
  assert(fastSource && fastSource !== referenceSource, 'Expected distinct Fast and reference workers')
  for (const name of ['source/check', 'link/places']) {
    const bytes = readFileSync(join(web, 'src', name + '.wasm'))
    assert(WebAssembly.validate(bytes), 'Invalid module ' + name)
    const encoded = bytes.toString('base64')
    assert(referenceSource.includes(encoded), 'Missing inline module in the reference worker: ' + name)
    assert.equal(fastSource.includes(encoded), name === 'source/check', 'Unexpected fast worker module set for ' + name)
  }
  execFileSync(process.execPath, ['--input-type=module', '--eval', `
    import assert from 'node:assert/strict'
    import { attachCadence } from '@banou/cadence'
    assert.equal(typeof attachCadence, 'function')
    assert.equal(import.meta.resolve('@banou/cadence/worker.js'), import.meta.resolve('@banou/cadence/fast-worker.js'))
    for (const name of ['worker.js', 'reference-worker.js']) {
      assert.equal(import.meta.resolve('@banou/cadence/' + name), new URL(name, import.meta.resolve('@banou/cadence')).href)
    }
  `], { cwd: consumer, stdio: 'inherit' })
  const entry = join(consumer, 'main.ts')
  writeFileSync(join(consumer, 'asset.d.ts'), "declare module '*?no-inline&url' { const url: string; export default url }\n")
  writeFileSync(entry, `import { attachCadence, type CadenceOptions, type PlaybackOutput } from '@banou/cadence'
import workerUrl from '@banou/cadence/worker.js?no-inline&url'
import fastWorkerUrl from '@banou/cadence/fast-worker.js?no-inline&url'
import referenceWorkerUrl from '@banou/cadence/reference-worker.js?no-inline&url'
export { attachCadence, workerUrl, fastWorkerUrl, referenceWorkerUrl }
export function attach(options: Omit<CadenceOptions, 'workerUrl'>, output: PlaybackOutput, reference = false) {
  const cadence = attachCadence({ ...options, workerUrl: reference ? referenceWorkerUrl : workerUrl })
  cadence.onOutput(output)
  return cadence
}
`)
  execFileSync(join(web, 'node_modules/.bin/tsc'), ['--noEmit', '--strict', '--target', 'esnext', '--module', 'preserve', 'asset.d.ts', 'main.ts'], { cwd: consumer, stdio: 'inherit' })
  // Use a higher inline limit than the worker size so removing ?no-inline fails this check.
  const { output } = await build({
    root: consumer, configFile: false, base: '/demo/', publicDir: false, logLevel: 'error',
    build: { target: 'esnext', assetsInlineLimit: 1_000_000, rolldownOptions: { input: entry, preserveEntrySignatures: 'strict' } },
  })
  const main = output.find((o) => o.type === 'chunk' && o.isEntry)
  assert(main, 'Vite did not build the consumer entry')
  const module = await import(pathToFileURL(join(consumer, 'dist', main.fileName)))
  assert.equal(typeof module.attachCadence, 'function')
  assert.equal(module.fastWorkerUrl, module.workerUrl)
  for (const [name, url] of [['worker.js', module.workerUrl], ['reference-worker.js', module.referenceWorkerUrl]]) {
    const worker = output.find((o) => o.type === 'asset' && '/demo/' + o.fileName === url)
    assert(worker, 'Vite must emit a separate same-origin file for ' + name)
    assert(readFileSync(join(consumer, 'dist', worker.fileName)).equals(readFileSync(join(stage, 'dist', name))), 'Worker bytes changed for ' + name)
  }
  if (destination) {
    mkdirSync(destination)
    cpSync(stage, join(destination, 'package'), { recursive: true })
    copyFileSync(tarball, join(destination, packed.filename))
  }
  console.log('Verified alpha dry run, installed types, ESM and workers', packed.id, packed.integrity, destination ?? '')
} finally {
  rmSync(scratch, { recursive: true, force: true })
}
