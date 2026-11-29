/** The analyst's worker: src/analyse/worker.ts served on the worker's own scope. */

import type { In, Out } from './worker.ts'

import { serve } from './worker.ts'

// the worker's own scope (the DOM's types know only the window's postMessage)
const scope = self as unknown as { postMessage: (m: Out) => void, onmessage: (event: MessageEvent<In>) => void }
const handle = serve((m) => scope.postMessage(m))
scope.onmessage = (event) => void handle(event.data)
