import { defineConfig } from 'vite-plus'

export default defineConfig({
  publicDir: false,
  plugins: [{
    name: 'standalone-cadence-worker',
    generateBundle(_, files) {
      // Consumers can copy just worker.js or import it as an asset URL.
      const worker = files['worker.js']
      if (worker?.type !== 'chunk' || worker.imports.length || worker.dynamicImports.length) {
        this.error('The Cadence worker must be one JavaScript file.')
      }
    },
  }],
  build: {
    target: 'esnext',
    outDir: 'library/dist',
    lib: {
      entry: { index: 'src/stream/index.ts', worker: 'src/stream/worker.ts' },
      formats: ['es'],
      fileName: (_format, name) => `${name}.js`,
    },
  },
})
