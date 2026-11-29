// The sound in the rig (sound1). The rig's Chrome is muted (--mute-audio) and every context here renders to no device
// (sinkId 'none') unless a plan asks for the default one: no sound can come from this machine.

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms))

const CONFIGS: Record<string, AudioDecoderConfig> = {
  'opus 48000 2 (OpusHead)': { codec: 'opus', sampleRate: 48000, numberOfChannels: 2, description: Uint8Array.from([0x4f, 0x70, 0x75, 0x73, 0x48, 0x65, 0x61, 0x64, 1, 2, 0x38, 1, 0x80, 0xbb, 0, 0, 0, 0, 0]) },
  'opus 48000 2': { codec: 'opus', sampleRate: 48000, numberOfChannels: 2 },
  'mp4a.40.2 44100 2 (ASC 1210)': { codec: 'mp4a.40.2', sampleRate: 44100, numberOfChannels: 2, description: Uint8Array.from([0x12, 0x10]) },
  'mp4a.40.2 48000 2 (ASC 1190)': { codec: 'mp4a.40.2', sampleRate: 48000, numberOfChannels: 2, description: Uint8Array.from([0x11, 0x90]) },
  'mp4a.40.5 48000 2': { codec: 'mp4a.40.5', sampleRate: 48000, numberOfChannels: 2 },
  'flac 48000 2': { codec: 'flac', sampleRate: 48000, numberOfChannels: 2 },
  'vorbis 48000 2': { codec: 'vorbis', sampleRate: 48000, numberOfChannels: 2 },
  'mp3 48000 2': { codec: 'mp3', sampleRate: 48000, numberOfChannels: 2 },
  'ac-3 48000 6': { codec: 'ac-3', sampleRate: 48000, numberOfChannels: 6 },
  'ec-3 48000 6': { codec: 'ec-3', sampleRate: 48000, numberOfChannels: 6 },
  'pcm-f32 48000 2': { codec: 'pcm-f32', sampleRate: 48000, numberOfChannels: 2 },
}

const supportHere = async () => {
  const out: Record<string, boolean | string> = {}
  for (const [name, config] of Object.entries(CONFIGS)) {
    try {
      out[name] = (await AudioDecoder.isConfigSupported(config)).supported ?? false
    } catch (error) {
      out[name] = String(error)
    }
  }
  return out
}

// the same question asked in a dedicated worker, where the player's decode would run
const supportInWorker = async () => {
  const code = `onmessage = async (e) => { const out = {}; for (const [n, c] of e.data) { try { out[n] = (await AudioDecoder.isConfigSupported(c)).supported } catch (x) { out[n] = String(x) } } postMessage({ out, hasDecoder: typeof AudioDecoder, hasContext: typeof AudioContext }) }`
  const w = new Worker(URL.createObjectURL(new Blob([code], { type: 'text/javascript' })))
  const got = new Promise<unknown>((r) => { w.onmessage = (e) => r(e.data) })
  w.postMessage(Object.entries(CONFIGS))
  const out = await got
  w.terminate()
  return out
}

const COUNTER = `registerProcessor('count', class extends AudioWorkletProcessor {
  constructor() { super(); this.n = 0; this.port.onmessage = () => this.port.postMessage({ frame: currentFrame, time: currentTime, n: this.n, hasPerformance: typeof performance }) }
  process() { this.n++; return true }
})`

/** Whether a context's clock runs here: its time against the page's over `ms`, what it says of its latencies, and an
 * AudioWorklet's quanta. */
const contextClock = async (sink: 'none' | 'default', ms: number) => {
  const ctx = new AudioContext(sink === 'none' ? { sinkId: { type: 'none' } } as AudioContextOptions : { latencyHint: 'playback' })
  const created = ctx.state
  await ctx.audioWorklet.addModule(URL.createObjectURL(new Blob([COUNTER], { type: 'text/javascript' })))
  const node = new AudioWorkletNode(ctx, 'count')
  node.connect(ctx.destination)
  const resumed = await Promise.race([ctx.resume().then(() => 'resumed', (e: unknown) => String(e)), sleep(3000).then(() => 'no answer in 3 s')])
  const ask = () => new Promise<{ frame: number, time: number, n: number, hasPerformance: string }>((r) => { node.port.onmessage = (e) => r(e.data); node.port.postMessage(0) })
  const look = async () => {
    const o = ctx.getOutputTimestamp()
    return { wall: performance.now(), current: ctx.currentTime, out: { contextTime: o.contextTime, performanceTime: o.performanceTime }, worklet: await ask() }
  }
  const a = await look()
  await sleep(ms)
  const b = await look()
  const r = {
    sink, created, resumed, state: ctx.state, sampleRate: ctx.sampleRate, baseLatency: ctx.baseLatency, outputLatency: ctx.outputLatency,
    wallMs: b.wall - a.wall, contextMs: (b.current - a.current) * 1000, workletFrames: b.worklet.frame - a.worklet.frame, quanta: b.worklet.n - a.worklet.n,
    outputMs: ((b.out.contextTime ?? 0) - (a.out.contextTime ?? 0)) * 1000, outputPerfMs: (b.out.performanceTime ?? 0) - (a.out.performanceTime ?? 0),
    // the heard time's lag behind the context's own: currentTime less getOutputTimestamp's contextTime, at b
    heardLagMs: (b.current - (b.out.contextTime ?? 0)) * 1000, perfLagMs: b.wall - (b.out.performanceTime ?? 0),
    workletHasPerformance: b.worklet.hasPerformance, a, b,
  }
  await ctx.close()
  return r
}

export const soundProbe = async (ms = 2000) => ({
  userAgent: navigator.userAgent,
  activation: navigator.userActivation?.hasBeenActive,
  page: await supportHere(),
  worker: await supportInWorker(),
  none: await contextClock('none', ms).catch((e: unknown) => String(e)),
  // the default sink: the rig's Chrome is muted, so nothing is heard; asked only to learn whether its clock runs
  device: await contextClock('default', ms).catch((e: unknown) => String(e)),
})

/** The sound of `file` decoded in a worker at each of `places` (s) for `seconds`, every sample held to ffmpeg's decode
 * (harness/sound-worker.ts). */
export const soundSamples = async (file: string, name: string, places: number[], seconds = 10) => {
  const w = new Worker(new URL('./sound-worker.ts', import.meta.url), { type: 'module' })
  const got = new Promise<unknown>((r) => { w.onmessage = (e) => r(e.data) })
  w.postMessage({ file, name, places, seconds })
  const out = await got
  w.terminate()
  return out
}
