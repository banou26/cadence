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

type OutSays = { type: 'start' | 'stop', epoch: number, frame: number, sample: number, underrun?: boolean }

/** What the sound's output really gave, through the path the player feeds (harness/sound-out-worker.ts, the speaker of
 * src/play/speaker.ts rendered to no device, a tap after its worklet): from `from` s for `seconds`, `pauses` times
 * paused and resumed on the way (each pause `hold` ms), every sample tapped held to ffmpeg's decode at the sample the
 * output said it played at that frame, and silence everywhere else. `block` takes the main thread `ms` of every
 * `every` ms meanwhile. */
export const soundJoins = async (plan: { file: string, name: string, from: number, seconds: number, pauses?: number, hold?: number, block?: { every: number, ms: number }, tolerance?: number }) => {
  const { speaker } = await import('../src/play/speaker.ts')
  const w = new Worker(new URL('./sound-out-worker.ts', import.meta.url), { type: 'module' })
  const says: OutSays[] = []
  let failure: string | undefined
  const track = await new Promise<{ rate: number, channels: number, codec: string }>((resolve) => {
    w.onmessage = (e) => {
      const m = e.data as { type: string, m?: OutSays, message?: string }
      if (m.type === 'track') resolve(e.data)
      if (m.type === 'out') says.push(m.m!)
      if (m.type === 'error') failure = m.message
    }
    w.postMessage({ type: 'open', file: plan.file })
  })
  const s = await speaker({ rate: track.rate, channels: track.channels, sink: 'none' })
  await s.ctx.audioWorklet.addModule(new URL('./tap-worklet.ts', import.meta.url))
  const tap = new AudioWorkletNode(s.ctx, 'cadence-tap', { numberOfInputs: 1, numberOfOutputs: 1, outputChannelCount: [track.channels] })
  s.node.disconnect()
  s.node.connect(tap).connect(s.gain)
  const tapped: { frame: number, planes: Float32Array[] }[] = []
  tap.port.onmessage = (e) => tapped.push(e.data)
  w.postMessage({ type: 'port', port: s.port }, [s.port])
  await s.resume()
  const at = Math.round(plan.from * track.rate)
  w.postMessage({ type: 'seek', at })
  w.postMessage({ type: 'play' })
  let blocks = 0
  const blocker = plan.block && setInterval(() => {
    const t0 = performance.now()
    while (performance.now() - t0 < plan.block!.ms) { /* the main thread taken */ }
    blocks++
  }, plan.block.every)
  const pauses = plan.pauses ?? 0
  const step = (plan.seconds * 1000) / (pauses + 1)
  for (let i = 0; i < pauses; i++) {
    await sleep(step)
    w.postMessage({ type: 'stop' })
    await sleep(plan.hold ?? 300)
    w.postMessage({ type: 'play' })
  }
  await sleep(step)
  if (blocker) clearInterval(blocker)
  w.postMessage({ type: 'stop' })
  await sleep(300)
  tap.port.postMessage('off')
  await sleep(300)
  const stats = await new Promise<unknown>((resolve) => {
    w.onmessage = (e) => { if ((e.data as { type: string }).type === 'stats') resolve((e.data as { stats: unknown }).stats) }
    w.postMessage({ type: 'stats' })
  })
  w.terminate()
  await s.close()
  // the spans the output said it played: [start frame, stop frame, sample at the start]
  const spans: { f0: number, f1: number, s0: number }[] = []
  for (const m of says) {
    if (m.type === 'start') spans.push({ f0: m.frame, f1: Infinity, s0: m.sample })
    else if (spans.length) spans.at(-1)!.f1 = m.frame
  }
  const last = spans.reduce((a, x) => Math.max(a, x.s0 + (Number.isFinite(x.f1) ? x.f1 - x.f0 : 0)), 0)
  const first = spans[0]?.s0 ?? at
  const { urlBytes } = await import('../src/play/mkv.ts')
  const want = await urlBytes(`/golden/sound/${plan.name}.f32`)
  const golden = new Float32Array((await want.read(first * track.channels * 4, (last - first) * track.channels * 4)).slice().buffer)
  const fade = Math.round(track.rate * 0.005)
  const tolerance = plan.tolerance ?? 1e-5
  let compared = 0, faded = 0, silent = 0, loud = 0, worst = 0, over = 0, worstAt = -1
  for (const t of tapped) {
    for (let i = 0; i < t.planes[0]!.length; i++) {
      const f = t.frame + i
      const span = spans.find((x) => f >= x.f0 && f < x.f1)
      if (!span) {
        silent++
        for (const p of t.planes) if (p[i] !== 0) loud++
        continue
      }
      if (f - span.f0 < fade || span.f1 - f <= fade) { faded++; continue }
      const sample = span.s0 + f - span.f0
      for (let c = 0; c < track.channels; c++) {
        const d = Math.abs(t.planes[c]![i]! - golden[(sample - first) * track.channels + c]!)
        if (d > worst) { worst = d; worstAt = sample }
        if (d > tolerance) over++
      }
      compared++
    }
  }
  const stops = says.filter((m) => m.type === 'stop'), starts = says.filter((m) => m.type === 'start')
  return {
    track, failure, blocks, spans: spans.length, compared, faded, silent, loud, worst, worstAt, over,
    seconds: compared / track.rate,
    // where each stop left the output and where the start after it began: equal when it resumes at the same sample
    resumes: stops.slice(0, -1).map((x, i) => [x.sample, starts[i + 1]?.sample, x.underrun]),
    underruns: stops.filter((x) => x.underrun).length,
    joins: Math.floor(compared / (track.codec === 'A_OPUS' ? 960 : 1024)),
    stats, latency: { base: s.ctx.baseLatency, output: s.ctx.outputLatency },
  }
}
