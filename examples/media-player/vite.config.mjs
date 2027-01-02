import { defineConfig } from 'vite'

export default defineConfig(({ mode }) => mode === 'reference' ? {
  resolve: {
    alias: [{ find: /^@banou\/cadence\/worker\.js(?=\?|$)/, replacement: '@banou/cadence/reference-worker.js' }],
  },
} : {})
