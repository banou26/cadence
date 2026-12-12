import { defineConfig } from 'vite-plus'

export default defineConfig({
  publicDir: false,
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
