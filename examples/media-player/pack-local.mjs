import { execFileSync } from 'node:child_process'
import { copyFileSync, cpSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'

const example = import.meta.dirname
const web = resolve(example, '../../web')
const host = resolve(process.argv[2] ?? join(example, '../../../media-player'))
const dest = join(example, 'packages')
const manifest = (dir) => JSON.parse(readFileSync(join(dir, 'package.json'), 'utf8'))
const wanted = manifest(example).dependencies

const run = (cwd, name, args) => execFileSync(name, args, { cwd, stdio: 'inherit' })
const build = (bin, args) => run(host, join(host, 'node_modules', '.bin', bin), args)
const pack = (source, directory, required) => {
  const pkg = manifest(source)
  if (!pkg.private) throw new Error('Expected a private test package.')
  const [info] = JSON.parse(execFileSync('npm', [
    'pack', source, '--offline', '--ignore-scripts', '--json', '--pack-destination', directory,
  ], { cwd: directory, encoding: 'utf8' }))
  if (wanted[info.name] !== 'file:packages/' + info.filename) throw new Error('Unexpected package version ' + info.filename)
  const files = new Set(info.files.map((f) => f.path))
  for (const item of required) if (!files.has(item)) throw new Error(info.name + ' is missing ' + item)
  for (const file of files) {
    if (/__screenshots__|\.vitest-attachments|\.(mkv|mp4|mov|webm|wav|jpg|png|webp|wasm)$/i.test(file)) {
      throw new Error('Unexpected asset in ' + info.name + ' at ' + file)
    }
  }
  return info.filename
}

const player = manifest(host)
if (player.name !== '@banou/media-player' || !manifest(join(web, 'library')).private) {
  throw new Error('Use the Cadence checkout and a companion @banou/media-player checkout.')
}
const stage = mkdtempSync(join(tmpdir(), 'cadence-pack-'))
try {
  run(web, 'npm', ['run', 'build:lib'])
  const library = pack(join(web, 'library'), stage, ['dist/index.js', 'dist/worker.js', 'dist/index.d.ts', 'dist/messages.d.ts'])
  const companion = join(stage, 'player')
  const dist = join(companion, 'dist')
  mkdirSync(dist, { recursive: true })
  build('vp', ['build', '-c', 'vite.lib.config.ts', '--outDir', dist, '--emptyOutDir'])
  build('tsc', ['-p', 'tsconfig.lib.json', '--outDir', dist])
  copyFileSync(join(host, 'src/lib/audio/volume-normalizer-worklet.js'), join(dist, 'volume-normalizer-worklet.js'))
  copyFileSync(join(host, 'README.md'), join(companion, 'README.md'))
  cpSync(join(host, 'src/lib'), join(companion, 'src/lib'), { recursive: true })
  const local = { ...player, private: true, version: player.version + '-cadence.0' }
  writeFileSync(join(companion, 'package.json'), JSON.stringify(local, null, 2) + '\n')
  const archive = pack(companion, stage, [
    'dist/index.js', 'dist/engine/index.js', 'dist/react/components/video-layer.d.ts', 'dist/volume-normalizer-worklet.js',
  ])
  mkdirSync(dest, { recursive: true })
  for (const file of [library, archive]) {
    copyFileSync(join(stage, file), join(dest, file))
    console.log('Wrote packages/' + file)
  }
} finally {
  rmSync(stage, { recursive: true, force: true })
}
