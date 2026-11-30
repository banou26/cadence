/** The sound's way out, on the page's main thread (sound1): an AudioContext at the track's own rate (the browser
 * resamples it to the device), the AudioWorklet of src/play/worklet.ts, a gain for the volume, and the port the
 * player's worker feeds the worklet by. `heard` is the context's time of the sound heard now, from
 * getOutputTimestamp (the context's time at the output device, with the page's clock at that moment), or the
 * context's time less its output latency where that gives nothing; with the page's clock in ms since the time
 * origin common to the page and its worker (performance.timeOrigin + now). The page sends it to the worker every
 * 100 ms: a busy main thread only makes it older, the worker carries it on at the context's rate. */

import type { In, Out } from './worker.ts'

export type Heard = { ctx: number, at: number }

export type SpeakerOptions = {
  rate: number
  channels: number
  /** 'none': rendered to no device (the rig's) */
  sink?: 'none'
  volume?: number
}

export const speaker = async (o: SpeakerOptions) => {
  const ctx = new AudioContext({ sampleRate: o.rate, latencyHint: 'playback', ...(o.sink === 'none' ? { sinkId: { type: 'none' } } : {}) } as AudioContextOptions)
  if (ctx.sampleRate !== o.rate) {
    void ctx.close()
    throw new Error(`the sound's context runs at ${ctx.sampleRate} Hz, not the track's ${o.rate}`)
  }
  await ctx.audioWorklet.addModule(new URL('./worklet.ts', import.meta.url))
  const node = new AudioWorkletNode(ctx, 'cadence-sound', { numberOfInputs: 0, numberOfOutputs: 1, outputChannelCount: [o.channels] })
  const gain = ctx.createGain()
  gain.gain.value = o.volume ?? 1
  node.connect(gain).connect(ctx.destination)
  const channel = new MessageChannel()
  node.port.postMessage({ port: channel.port1 }, [channel.port1])
  let volume = o.volume ?? 1, muted = false
  const set = () => gain.gain.setTargetAtTime(muted ? 0 : volume, ctx.currentTime, 0.015)
  const heard = (): Heard | undefined => {
    if (ctx.state !== 'running') return undefined
    const t = ctx.getOutputTimestamp()
    if (t.contextTime && t.performanceTime) return { ctx: t.contextTime, at: performance.timeOrigin + t.performanceTime }
    return { ctx: Math.max(0, ctx.currentTime - ctx.outputLatency), at: performance.timeOrigin + performance.now() }
  }
  return {
    ctx, node, gain,
    /** the worker's end of the worklet's port: transferred to it once */
    port: channel.port2,
    heard,
    /** the context resumed: call it from the viewer's click (the browser's autoplay rule) */
    resume: () => ctx.resume(),
    /** the context stopped: a person who touched the page before (the click that opened the file chooser) gives it
     * the browser's leave to run the moment it is made; before Play it is not to (band1) */
    suspend: () => ctx.suspend(),
    volume: (v: number) => { volume = v; set() },
    mute: (m: boolean) => { muted = m; set() },
    close: () => ctx.close(),
  }
}
export type Speaker = Awaited<ReturnType<typeof speaker>>

/** The sound of an opened file given its output (the page's and the rig's way): a speaker at the track's rate, its port
 * handed to the player's worker (`post`), and the context's time heard sent there every 100 ms and at each change of
 * the context's state. Nothing when the file has no sound this browser decodes (`why` says why). */
export const soundFor = async (post: (m: In, transfer?: Transferable[]) => void, sound: Extract<Out, { type: 'opened' }>['sound'], o: { sink?: 'none', volume?: number } = {}) => {
  if (!sound || sound.why) return undefined
  const s = await speaker({ rate: sound.rate, channels: sound.channels, sink: o.sink, volume: o.volume })
  post({ type: 'speaker', port: s.port }, [s.port])
  const tell = () => post({ type: 'heard', heard: s.heard() })
  const timer = setInterval(tell, 100)
  s.ctx.onstatechange = tell
  return { ...s, tell, close: () => { clearInterval(timer); return s.close() } }
}
