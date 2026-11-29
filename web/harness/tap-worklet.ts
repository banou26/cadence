// A tap (sound1): passes its input through and posts what it heard, 64 quanta at a time, with the context frame of
// the first, so that the rig can hold what the sound's output really gave to what it should have given.

declare const AudioWorkletProcessor: new () => { readonly port: MessagePort }
declare const registerProcessor: (name: string, processor: unknown) => void
declare const currentFrame: number

registerProcessor('cadence-tap', class extends AudioWorkletProcessor {
  frame = -1
  planes: Float32Array[] = []
  n = 0
  on = true
  constructor() {
    super()
    this.port.onmessage = () => { this.on = false }
  }
  process(inputs: Float32Array[][], outputs: Float32Array[][]) {
    const input = inputs[0] ?? [], output = outputs[0]!
    for (let c = 0; c < output.length; c++) output[c]!.set(input[c] ?? new Float32Array(output[c]!.length))
    if (!this.on) return true
    if (this.frame < 0) {
      this.frame = currentFrame
      this.planes = output.map(() => new Float32Array(128 * 64))
      this.n = 0
    }
    for (let c = 0; c < output.length; c++) this.planes[c]!.set(output[c]!, this.n)
    this.n += output[0]!.length
    if (this.n >= 128 * 64) {
      this.port.postMessage({ frame: this.frame, planes: this.planes }, this.planes.map((p) => p.buffer))
      this.frame = -1
    }
    return true
  }
})
