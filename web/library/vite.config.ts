import { readFile } from 'node:fs/promises'
import { defineConfig } from 'vite-plus'

/** A kernel's text without its line comments. Every line break stays, so the lines a compiler names are the source's. */
export const withoutComments = (text: string, file: string) => {
  if (text.includes('/*')) throw new Error(`${file} has a block comment. Write it with //.`)
  // the characters that end a line in WGSL, more than `.` stops at
  return text.replace(/\/\/[^\n\v\f\r\x85\u2028\u2029]*/g, '')
}

export default defineConfig(({ mode }) => ({
  publicDir: false,
  plugins: [{
    name: 'kernels-without-comments',
    enforce: 'pre',
    async load(id) {
      if (!id.endsWith('.wgsl?raw')) return
      const file = id.slice(0, -'?raw'.length)
      return `export default ${JSON.stringify(withoutComments(await readFile(file, 'utf8'), file))}`
    },
  }, {
    name: 'standalone-cadence-worker',
    async generateBundle(_, files) {
      // Consumers can copy just worker.js or import it as an asset URL.
      const worker = files['worker.js']
      if (worker?.type !== 'chunk' || worker.imports.length || worker.dynamicImports.length) {
        this.error('The Cadence worker must be one JavaScript file.')
      }
      const license = await readFile(new URL('../LICENSE', import.meta.resolve('@banou/ponyfill/webgpu')), 'utf8')
      worker.code = `/*! @banou/ponyfill\n${license}*/\n${worker.code}`
    },
  }],
  build: {
    target: 'esnext',
    outDir: mode === 'fast' ? 'library/fast-dist' : 'library/dist',
    // Vite leaves the blanks in an ES library.
    rolldownOptions: { output: { minify: true } },
    lib: {
      entry: { index: 'src/stream/index.ts', worker: 'src/stream/worker.ts' },
      formats: ['es'],
      fileName: (_format, name) => `${name}.js`,
    },
  },
}))
