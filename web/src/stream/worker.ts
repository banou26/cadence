import type { Input, Output } from './messages.ts'
import type { Command, Decoded } from './ahead.ts'
import type { Portable } from './decoder.ts'

import { decodeGroup } from './ahead.ts'
import { packetReaders } from './decoder.ts'
import { session } from './run.ts'

type Boot = { type: 'decoder', decoder: Portable }
type Scope<I, O> = { postMessage: (m: O, transfer: Transferable[]) => void, onmessage: (e: MessageEvent<I>) => void }

const spawn = (decoder: Portable) => {
  const worker = new Worker(import.meta.url, { type: 'module', name: 'Cadence decoder' })
  try {
    worker.postMessage({ type: 'decoder', decoder } satisfies Boot)
    return worker
  } catch (error) {
    worker.terminate()
    throw error
  }
}

// The same published worker handles both roles, even after the host hashes its filename.
const initial = self as unknown as Scope<Input | Boot, Output>
initial.onmessage = ({ data }) => {
  if (data.type === 'decoder') {
    const { module, description, hevc, depth } = data.decoder
    const scope = self as unknown as Scope<Command, Decoded>
    const readers = packetReaders(module, description, hevc, depth, true)
    const handle = decodeGroup(readers, (m, t) => scope.postMessage(m, t), depth === 10 ? 16 : 32)
    scope.onmessage = (e) => handle(e.data)
  } else {
    const scope = self as unknown as Scope<Input, Output>
    const { handle, fail } = session((message, transfer = []) => scope.postMessage(message, transfer), spawn)
    scope.onmessage = (e) => handle(e.data)
    self.addEventListener('unhandledrejection', (event) => fail(event.reason))
    handle(data)
  }
}
