/** The player's worker: src/play/worker.ts served on the worker's own scope. */

import type { In, Out } from './worker.ts'

import { serve } from './worker.ts'

// the worker's own scope (the DOM's types know only the window's postMessage)
const scope = self as unknown as { postMessage: (m: Out, transfer?: Transferable[]) => void, onmessage: (event: MessageEvent<In>) => void }
const handle = serve((m, transfer = []) => scope.postMessage(m, transfer))
scope.onmessage = (event) => void handle(event.data)
