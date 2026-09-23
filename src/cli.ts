import { parseArgs } from 'node:util'

export const usage = 'Usage: npm run extract -- [source frame directory] [--out existing/diagnostics] [--width 640] [--no-video]\nDefault scene: work/shots/market-pan'

/** Parse CLI options without initializing WASM or starting an extraction. */
export const parseCli = (args: string[]) => {
  const { positionals, values } = parseArgs({
    args,
    allowPositionals: true,
    options: {
      out: { type: 'string', default: 'test/out/layers-market-pan/diagnostics' },
      width: { type: 'string', default: '640' },
      'no-video': { type: 'boolean', default: false },
      help: { type: 'boolean', short: 'h', default: false },
    },
  })
  if (values.help || !positionals.length) return null
  const [command, source = 'work/shots/market-pan'] = positionals
  if (command !== 'extract' || !source || positionals.length > 2) throw new Error('Expected: extract [source frame directory]')
  const width = Number(values.width)
  if (!Number.isInteger(width) || width < 64 || width > 1920) throw new Error('Analysis width must be an integer from 64 to 1920')
  return { source, output: values.out, analysisWidth: width, video: !values['no-video'] }
}
