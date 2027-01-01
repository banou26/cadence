import { defineConfig } from 'vite'

export default defineConfig(({ mode }) => mode === 'fast' ? {
  resolve: {
    alias: [{ find: /^@banou\/cadence\/worker\.js(?=\?|$)/, replacement: '@banou/cadence/fast-worker.js' }],
  },
} : {})
