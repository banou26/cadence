import type { Input, Output } from './messages.ts'

import { session } from './run.ts'

const scope = self as unknown as { postMessage: (m: Output, transfer?: Transferable[]) => void, onmessage: (e: MessageEvent<Input>) => void }
const { handle, fail } = session((message, transfer = []) => scope.postMessage(message, transfer))
scope.onmessage = (e) => handle(e.data)
self.addEventListener('unhandledrejection', (event) => fail(event.reason))
