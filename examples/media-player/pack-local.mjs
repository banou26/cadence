import { execFileSync } from 'node:child_process'
import { mkdirSync, readFileSync } from 'node:fs'
import { join, resolve } from 'node:path'
import { packedRelease } from '../../web/tools/npm-release.ts'

const example = import.meta.dirname
const web = resolve(example, '../../web')
const dest = join(example, 'packages')
const manifest = (dir) => JSON.parse(readFileSync(join(dir, 'package.json'), 'utf8'))
const run = (cwd, ...args) => execFileSync('npm', args, { cwd, stdio: 'inherit' })

// An explicit player directory supplies its existing build. Never change a sibling checkout.
const inputs = [{
  name: '@banou/cadence', source: join(web, 'library'),
  required: ['dist/index.js', 'dist/worker.js', 'dist/reference-worker.js', 'dist/index.d.ts', 'dist/messages.d.ts'],
}]
if (process.argv[2]) inputs.push({
  name: '@banou/media-player', source: resolve(process.argv[2]),
  required: ['dist/index.js', 'dist/engine/index.js', 'dist/react/components/video-layer.d.ts',
    'dist/volume-normalizer-worklet.js', 'decoder/cadence-video.wasm'],
})

run(web, 'run', 'build:lib')
mkdirSync(dest, { recursive: true })
const archives = inputs.map(({ name, source, required }) => {
  const pkg = manifest(source)
  if (pkg.name !== name) throw new Error('Expected ' + name + ' at ' + source)
  const report = execFileSync('npm', [
    'pack', source, '--offline', '--ignore-scripts', '--json', '--pack-destination', dest,
  ], { cwd: example, encoding: 'utf8' })
  const info = packedRelease(report, pkg)
  const files = new Set(info.files.map((f) => f.path))
  for (const file of files) {
    if (file !== 'decoder/cadence-video.wasm' && /__screenshots__|\.vitest-attachments|\.(mkv|mp4|mov|webm|wav|jpg|png|webp|wasm)$/i.test(file)) {
      throw new Error('Unexpected asset in ' + name + ' at ' + file)
    }
  }
  for (const file of required) if (!files.has(file)) throw new Error(name + ' is missing ' + file)
  return join(dest, info.filename)
})
run(example, 'install', '--ignore-scripts', '--no-save', '--package-lock=false', '--no-audit', '--no-fund', ...archives)
for (const { name, source, required } of inputs) {
  for (const file of required) {
    const installed = readFileSync(join(example, 'node_modules', name, file))
    if (!installed.equals(readFileSync(join(source, file)))) throw new Error('Stale ' + name + '/' + file)
  }
}
