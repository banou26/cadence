/** The sound's AudioWorklet (sound1): src/play/out.ts at each render quantum, on the context's audio thread. The page
 * hands it one end of a MessageChannel whose other end is the player's worker: the worker feeds it and it answers
 * there, so neither waits on the page's main thread. */

import type { ToOut } from './out.ts'

import { outOf, render } from './out.ts'

declare const AudioWorkletProcessor: new () => { readonly port: MessagePort }
declare const registerProcessor: (name: string, processor: unknown) => void
declare const currentFrame: number
declare const sampleRate: number

// the one class here: registerProcessor takes nothing else
registerProcessor('cadence-sound', class extends AudioWorkletProcessor {
  o = outOf(sampleRate)
  feed: MessagePort | undefined
  constructor() {
    super()
    this.port.onmessage = (e: MessageEvent<{ port: MessagePort }>) => {
      this.feed = e.data.port
      this.feed.onmessage = (m: MessageEvent<ToOut>) => void this.o.queue.push(m.data)
    }
  }
  process(_inputs: Float32Array[][], outputs: Float32Array[][]) {
    render(this.o, outputs[0]!, currentFrame, (m) => this.feed?.postMessage(m))
    return true
  }
})
