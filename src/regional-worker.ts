import { parentPort } from 'node:worker_threads'
import { initOpenCV } from '@banou/opencv-wasm'
import { expose, transfer } from 'osra'
import { regionalJobs } from './regional-jobs.ts'

if (!parentPort) throw new Error('Regional worker must run inside a worker thread')
await initOpenCV()
expose({
  ...regionalJobs,
  async decode(...args: Parameters<typeof regionalJobs.decode>) {
    const result = await regionalJobs.decode(...args)
    return { ...result, analysis: { ...result.analysis, data: transfer(result.analysis.data) } }
  },
  async review(...args: Parameters<typeof regionalJobs.review>) {
    const result = await regionalJobs.review(...args)
    return { ...result, data: transfer(result.data) }
  },
}, { transport: parentPort })
