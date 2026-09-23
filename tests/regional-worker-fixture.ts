import { parentPort, threadId } from 'node:worker_threads'
import { setTimeout } from 'node:timers/promises'
import { expose, transfer } from 'osra'

const api = {
  async run(index: number, delay: number) { await setTimeout(delay); return { index, threadId } },
  fail() { throw new Error('deliberate worker job failure') },
  exit() { process.exit(17) },
  bytes() { return transfer(new Uint8Array([4, 5, 6])) },
}

/** Test-only Osra worker with controllable completion order and failure modes. */
export type TestWorkerApi = typeof api
if (!parentPort) throw new Error('Test worker requires parentPort')
expose(api, { transport: parentPort })
