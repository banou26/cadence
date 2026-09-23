import { parseCli, usage } from './cli.ts'

const options = parseCli(process.argv.slice(2))

if (!options) {
  console.log(usage)
} else if (options.command === 'regions') {
  const { runRegionalScene } = await import('./regional-run.ts')
  const result = await runRegionalScene({ ...options, progress: console.log })
  console.log(JSON.stringify({ groups: result.tracks.groups.length, tracks: result.tracks.tracks.length,
    report: `${options.output}/${result.files.report}`, video: result.files.video ? `${options.output}/${result.files.video}` : null }, null, 2))
} else {
  const { extractScene } = await import('./extract.ts')
  const result = await extractScene({ ...options, progress: console.log })
  console.log(JSON.stringify({ layers: result.layers.length, states: result.layers.reduce((n, layer) => n + layer.states.length, 0),
    manifest: `${options.output}/ts-layers.json` }, null, 2))
}
