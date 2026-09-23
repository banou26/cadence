import { parseArgs } from 'node:util'

export const usage = [
  'Usage: npm run extract -- [source frame directory] [--out existing/diagnostics] [--width 640] [--no-video]',
  '       npm run regions -- [source frame directory] [--out existing/diagnostics] [--width 640] [--no-video]',
  'Default scenes: extract = work/shots/market-pan; regions = work/shots/street-busy',
].join('\n')

export type CliOptions = {
  command: 'extract' | 'regions'
  source: string
  output: string
  analysisWidth: number
  video: boolean
}

/** Parse CLI options without initializing WASM or starting an extraction. */
export const parseCli = (args: string[]): CliOptions | null => {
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
  const [command, explicitSource] = positionals
  if (!['extract', 'regions'].includes(command) || explicitSource === '' || positionals.length > 2) {
    throw new Error('Expected: extract [source frame directory] or regions [source frame directory]')
  }
  const source = explicitSource ?? (command === 'regions' ? 'work/shots/street-busy' : 'work/shots/market-pan')
  const width = Number(values.width)
  if (!Number.isInteger(width) || width < 64 || width > 1920) throw new Error('Analysis width must be an integer from 64 to 1920')
  return { command: command as CliOptions['command'], source, output: values.out, analysisWidth: width, video: !values['no-video'] }
}
