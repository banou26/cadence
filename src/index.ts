import { parseCli, usage } from './cli.ts'
import { extractScene } from './extract.ts'

const options = parseCli(process.argv.slice(2))

if (!options) {
  console.log(usage)
} else {
  const result = await extractScene({ ...options, progress: console.log })
  console.log(JSON.stringify({ layers: result.layers.length, states: result.layers.reduce((n, layer) => n + layer.states.length, 0),
    manifest: `${options.output}/ts-layers.json` }, null, 2))
}
