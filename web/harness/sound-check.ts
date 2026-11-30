// The sound's joins and clicks over a long run (check-sound1): the track of /golden/<file> fed to the output as the
// player feeds it (harness/sound-out-worker.ts, the speaker of src/play/speaker.ts rendered to no device), a tap
// after the worklet, and on the way the pauses and seeks of `events`. Every sample tapped is held to ffmpeg's decode
// (/golden/sound/<name>.f32) at the sample the output said it played at that frame; every step between neighbouring
// samples is held to the golden's step at the same place.
//
// A CLICK, defined before looking: a step between two neighbouring samples tapped, on either channel, larger than the
// golden's step between the same two samples by more than `click` (0.02 of full scale, -34 dB). Where either sample is
// outside a span the output said it played (silence, or a span's first sample after a stop), the golden's step there
// is taken as 0: a span must rise from silence and fall back to it within the fades. The codec's own error is 1e-5 or
// less (sound.gpu.test.ts) and a 5 ms raised cosine fade adds at most pi/(2 x 240) x |sample| < 0.0066 to a step at
// 48 kHz: neither comes near 0.02. A fade is not a click; the sound a fade takes from the viewer is counted apart: the
// fades at a pause or a seek (asked for), and those at an underrun (not asked for).

import type { FromOut } from '../src/play/out.ts'

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms))

type Said = Extract<FromOut, { type: 'start' | 'stop' }>

export type SoundEvent = { at: number, type: 'stop' | 'play' } | { at: number, type: 'seek', to: number }
  /** the feeding worker's thread taken `ms` */
  | { at: number, type: 'block', ms: number }

export const soundRun = async (plan: { file: string, name: string, from: number, seconds: number, events: SoundEvent[], block?: { every: number, ms: number }, tolerance?: number, click?: number }) => {
  const { speaker } = await import('../src/play/speaker.ts')
  const { urlBytes } = await import('../src/play/mkv.ts')
  const w = new Worker(new URL('./sound-out-worker.ts', import.meta.url), { type: 'module' })
  const says: Said[] = []
  let failure: string | undefined
  const track = await new Promise<{ rate: number, channels: number, codec: string }>((resolve) => {
    w.onmessage = (e) => {
      const m = e.data as { type: string, m?: Said, message?: string }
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
  const sampleOf = (sec: number) => Math.round(sec * track.rate)
  // what was asked, in order: [kind, sample sought] (a seek's first start must be at its sample)
  const asked: { type: string, sample?: number, wall: number }[] = []
  const t0 = performance.now()
  w.postMessage({ type: 'seek', at: sampleOf(plan.from) })
  asked.push({ type: 'seek', sample: sampleOf(plan.from), wall: 0 })
  w.postMessage({ type: 'play' })
  let blocks = 0
  const blocker = plan.block && setInterval(() => {
    const b0 = performance.now()
    while (performance.now() - b0 < plan.block!.ms) { /* the main thread taken */ }
    blocks++
  }, plan.block.every)
  for (const e of [...plan.events].sort((a, b) => a.at - b.at)) {
    await sleep(Math.max(0, e.at - (performance.now() - t0)))
    if (e.type === 'seek') {
      w.postMessage({ type: 'seek', at: sampleOf(e.to) })
      asked.push({ type: 'seek', sample: sampleOf(e.to), wall: Math.round(performance.now() - t0) })
    } else if (e.type === 'block') {
      w.postMessage({ type: 'block', ms: e.ms })
      asked.push({ type: 'block', wall: Math.round(performance.now() - t0) })
    } else {
      w.postMessage({ type: e.type })
      asked.push({ type: e.type, wall: Math.round(performance.now() - t0) })
    }
  }
  await sleep(Math.max(0, plan.seconds * 1000 - (performance.now() - t0)))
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

  // the spans the output said it played, in order
  const spans: { f0: number, f1: number, s0: number, epoch: number, underrunEnd: boolean }[] = []
  for (const m of says) {
    if (m.type === 'start') spans.push({ f0: m.frame, f1: Infinity, s0: m.sample, epoch: m.epoch, underrunEnd: false })
    else if (spans.length && spans.at(-1)!.f1 === Infinity) { spans.at(-1)!.f1 = m.frame; spans.at(-1)!.underrunEnd = m.underrun }
  }
  // each span's golden samples, one before its first (for the step into it)
  const golden = await urlBytes(`/golden/sound/${plan.name}.f32`)
  const C = track.channels
  const last = tapped.length ? tapped.at(-1)!.frame + tapped.at(-1)!.planes[0]!.length : 0
  const want: Float32Array[] = []
  for (const x of spans) {
    const n = Math.min(x.f1, last) - x.f0
    const from = Math.max(0, x.s0 - 1)
    want.push(new Float32Array((await golden.read(from * C * 4, (n + 1) * C * 4)).slice().buffer))
  }
  const g = (k: number, sample: number, c: number) => want[k]![(sample - Math.max(0, spans[k]!.s0 - 1)) * C + c] ?? 0
  const fade = Math.round(track.rate * 0.005)
  const tolerance = plan.tolerance ?? 1e-5, click = plan.click ?? 0.02
  let compared = 0, faded = 0, fadedUnderrun = 0, silent = 0, loud = 0, worst = 0, over = 0, worstAt = -1
  const clicks: { frame: number, sample?: number, step: number, golden: number }[] = []
  let clickCount = 0, worstExcess = 0
  let k = 0
  const prev = new Float32Array(C)
  let prevSpan = -1, prevSample = -1, prevFrame = -1
  for (const t of tapped) {
    for (let i = 0; i < t.planes[0]!.length; i++) {
      const f = t.frame + i
      while (k < spans.length && spans[k]!.f1 <= f) k++
      const x = spans[k]
      const inSpan = !!x && f >= x.f0 && f < x.f1
      const sample = inSpan ? x!.s0 + f - x!.f0 : -1
      if (!inSpan) {
        silent++
        for (const p of t.planes) if (p[i] !== 0) loud++
      } else if (f - x!.f0 < fade || x!.f1 - f <= fade) {
        faded++
        if (x!.f1 - f <= fade && x!.underrunEnd) fadedUnderrun++
        if (f - x!.f0 < fade && k > 0 && spans[k - 1]!.underrunEnd) fadedUnderrun++
      } else {
        for (let c = 0; c < C; c++) {
          const d = Math.abs(t.planes[c]![i]! - g(k, sample, c))
          if (d > worst) { worst = d; worstAt = sample }
          if (d > tolerance) over++
        }
        compared++
      }
      // the step from the sample before (the tap's frames are contiguous)
      if (prevFrame === f - 1) {
        const same = inSpan && prevSpan === k && prevSample === sample - 1
        for (let c = 0; c < C; c++) {
          const step = Math.abs(t.planes[c]![i]! - prev[c]!)
          const gs = same ? Math.abs(g(k, sample, c) - g(k, sample - 1, c)) : 0
          const excess = step - gs
          if (excess > worstExcess) worstExcess = excess
          if (excess > click) {
            clickCount++
            if (clicks.length < 50) clicks.push({ frame: f, sample: inSpan ? sample : undefined, step, golden: gs })
            break
          }
        }
      }
      for (let c = 0; c < C; c++) prev[c] = t.planes[c]![i]!
      prevSpan = inSpan ? k : -1
      prevSample = sample
      prevFrame = f
    }
  }
  // each start against what it should begin at: the sample the stop before it left (a pause, an underrun), or the
  // sample a seek asked for (the first start of a new epoch)
  const starts: { epoch: number, sample: number, want: number, after: string }[] = []
  const stops = says.filter((m) => m.type === 'stop')
  const seeks = asked.filter((a) => a.type === 'seek')
  let lastStop: Extract<Said, { type: 'stop' }> | undefined
  const seen = new Set<number>()
  for (const m of says) {
    if (m.type === 'stop') { lastStop = m; continue }
    const fresh = !seen.has(m.epoch)
    seen.add(m.epoch)
    // epochs count up from 1, one a seek
    const wantSample = fresh ? seeks[m.epoch - 1]?.sample ?? -1 : lastStop?.sample ?? -1
    starts.push({ epoch: m.epoch, sample: m.sample, want: wantSample, after: fresh ? 'seek' : lastStop?.underrun ? 'underrun' : 'pause' })
  }
  return {
    track, failure, blocks, asked: asked.length, spans: spans.length, compared, faded, fadedUnderrun, silent, loud, worst, worstAt, over,
    seconds: compared / track.rate, tapped: tapped.length * 128 * 64,
    clicks: clickCount, worstExcess, clickList: clicks, click,
    starts, misstarts: starts.filter((x) => x.sample !== x.want).length,
    underruns: stops.filter((x) => x.underrun).length,
    stats, latency: { base: s.ctx.baseLatency, output: s.ctx.outputLatency },
  }
}

/** The hunt for a pause that does not stop the sound (check-sound1): the player's own worker with its sound (to no
 * device), `times` cycles of each kind: (a) paused, a seek, its picture ready, Play, then a pause `r` ms after Play;
 * (b) playing, a seek, then a pause `r` ms after it; `r` spread over the first second. `hold` ms after each pause the
 * worklet's own status (`playing`: it renders a span) and the clock's events are read. */
export const pauseHunt = async (plan: { times: number, hold?: number, file?: string, record?: string }) => {
  const recordEp = (await import('../tests/golden/record-ep.json?raw')).default
  const { soundFor } = await import('../src/play/speaker.ts')
  type In = import('../src/play/worker.ts').In
  type Out = import('../src/play/worker.ts').Out
  type Stats = Extract<Out, { type: 'stats' }>['stats']
  const w = new Worker(new URL('../src/play/worker-entry.ts', import.meta.url), { type: 'module' })
  let id = 0
  const waiting = new Map<number, (m: Out) => void>()
  const listeners: ((m: Out) => void)[] = []
  w.onmessage = (e: MessageEvent<Out>) => {
    const m = e.data
    if (m.type === 'stats' && m.id !== undefined) { waiting.get(m.id)?.(m); waiting.delete(m.id) }
    for (const l of listeners) l(m)
  }
  const send = (m: In, transfer: Transferable[] = []) => w.postMessage(m, transfer)
  const stats = () => new Promise<Stats>((resolve) => { const n = ++id; waiting.set(n, (m) => resolve((m as Extract<Out, { type: 'stats' }>).stats)); send({ type: 'stats', id: n }) })
  const opened = new Promise<Extract<Out, { type: 'opened' }>>((resolve) => listeners.push((m) => { if (m.type === 'opened') resolve(m) }))
  const record = plan.record ? await (await fetch(`/golden/${plan.record}`)).text() : recordEp
  send({ type: 'open', url: `/golden/${plan.file ?? 'ep.mkv'}`, record, power: 'default', every: 1000 })
  const open = await opened
  const speaker = (await soundFor(send, open.sound, { sink: 'none' }))!
  await speaker.resume()
  speaker.tell()
  const hold = plan.hold ?? 300
  const ready = async (n: number) => {
    for (let i = 0; i < 500; i++) {
      const s = await stats()
      if (s.seeks.length >= n && s.seeks[n - 1]!.ready !== undefined) return s
      await sleep(20)
    }
    return undefined
  }
  type Clock = { span?: { frame: number, sample: number, end?: number, endSample?: number }, events: unknown[], sounding: boolean }
  type OutStats = { status?: { playing: boolean, read: number, epoch: number }, errors: string[] }
  const cycles: unknown[] = []
  let seeks = 1, failed = 0
  const look = async (kind: string, r: number, to: number) => {
    await sleep(hold)
    const s = await stats()
    const clock = s.sound?.clock as Clock | undefined, out = s.sound?.out as OutStats | undefined
    // the worklet's status is at most 8 quanta old (21 ms): `hold` after the pause it must not render
    const bad = !!out?.status?.playing || !!s.playing
    if (bad) failed++
    // the clock's log: from the last hold to the output's stop that followed it (when the sound had started), in ms of
    // the page's time: how long the clock ran on before the worker took the output's word that the sound stopped
    const ev = (clock?.events ?? []) as (string | number)[][]
    const h = ev.map((x) => x[1]).lastIndexOf('hold')
    const stop = h >= 0 ? ev.slice(h).find((x) => x[1] === 'stop') : undefined
    const stopAfter = stop ? (stop[0] as number) - (ev[h]![0] as number) : undefined
    cycles.push({ kind, r, to, media: s.media, playing: s.playing, outPlaying: out?.status?.playing, span: clock?.span, sounding: clock?.sounding, stopAfter, ...(bad ? { events: clock?.events } : {}) })
  }
  // the places sought: spread over the episode, in shots of every kind
  const place = (i: number) => Math.round((30 + ((i * 7919) % 1350)) * 1000 + (i % 7) * 13.7)
  for (let i = 0; i < plan.times; i++) {
    // (a) from a pause: a seek, its picture, Play, a pause r ms later
    const r = Math.round(((i * 37) % 100) * 10 + (i % 3) * 3)
    const to = place(i)
    send({ type: 'seek', ms: to })
    seeks++
    await ready(seeks)
    send({ type: 'play' })
    await sleep(r)
    send({ type: 'pause' })
    await look('after play', r, to)
  }
  send({ type: 'play' })
  await sleep(1500)
  for (let i = 0; i < plan.times; i++) {
    // (b) while playing: a seek, a pause r ms after it, then play again
    const r = Math.round(((i * 53) % 100) * 10 + (i % 3) * 3)
    const to = place(i + 1000)
    send({ type: 'seek', ms: to })
    seeks++
    await sleep(r)
    send({ type: 'pause' })
    await look('after seek', r, to)
    send({ type: 'play' })
    await ready(seeks)
    await sleep(700)
  }
  const final = await stats()
  w.terminate()
  await speaker.close()
  return { failed, cycles, final: { errors: final.errors, sound: final.sound, totals: final.totals } }
}

/** The player's clock against a made output latency (check-sound1): the player's own worker with its sound (to no
 * device), the speaker's getOutputTimestamp shifted `latency` s later (a headphone's 150 to 300 ms that the rig's null
 * sink never has), changed to `changes[i].latency` at `changes[i].at` ms of play. Every `every` ms: how far the clock
 * stands behind the sample the worklet renders now (the span's first sample plus the context frames since its first
 * frame, at the context's currentTime when the worker's answer comes), which should be the made latency plus the
 * output's own. The player's lag (the picture against the clock) and its late outputs come with it. */
export const latencyRun = async (plan: { from: number, seconds: number, latency: number, changes?: { at: number, latency: number }[], every?: number, power?: 'default' | 'low-power', record?: string, file?: string, baseMs?: number }) => {
  const recordEp = (await import('../tests/golden/record-ep.json?raw')).default
  const { soundFor } = await import('../src/play/speaker.ts')
  type In = import('../src/play/worker.ts').In
  type Out = import('../src/play/worker.ts').Out
  type Stats = Extract<Out, { type: 'stats' }>['stats']
  const w = new Worker(new URL('../src/play/worker-entry.ts', import.meta.url), { type: 'module' })
  let id = 0
  const waiting = new Map<number, (m: Out) => void>()
  const listeners: ((m: Out) => void)[] = []
  w.onmessage = (e: MessageEvent<Out>) => {
    const m = e.data
    if (m.type === 'stats' && m.id !== undefined) { waiting.get(m.id)?.(m); waiting.delete(m.id) }
    for (const l of listeners) l(m)
  }
  const send = (m: In, transfer: Transferable[] = []) => w.postMessage(m, transfer)
  const stats = () => new Promise<Stats>((resolve) => { const n = ++id; waiting.set(n, (m) => resolve((m as Extract<Out, { type: 'stats' }>).stats)); send({ type: 'stats', id: n }) })
  const opened = new Promise<Extract<Out, { type: 'opened' }>>((resolve) => listeners.push((m) => { if (m.type === 'opened') resolve(m) }))
  const record = plan.record ? await (await fetch(`/golden/${plan.record}`)).text() : recordEp
  send({ type: 'open', url: `/golden/${plan.file ?? 'ep.mkv'}`, record, power: plan.power ?? 'default', every: 1000 })
  const open = await opened
  let latency = plan.latency
  const speaker = (await soundFor(send, open.sound, { sink: 'none' }))!
  // the made latency, on the output's own clock: the context time heard is `latency` s earlier than it says
  const real = speaker.ctx.getOutputTimestamp.bind(speaker.ctx)
  speaker.ctx.getOutputTimestamp = () => {
    const t = real()
    return t.contextTime ? { contextTime: Math.max(1e-6, t.contextTime - latency), performanceTime: t.performanceTime } : t
  }
  const rate = speaker.ctx.sampleRate
  await speaker.resume()
  speaker.tell()
  send({ type: 'seek', ms: plan.from })
  send({ type: 'play' })
  const t0 = performance.now()
  const changes = [...(plan.changes ?? [])]
  const looks: { t: number, latency: number, behind?: number, media: number, outputLatency: number }[] = []
  // the record's first frame's time: sample s is media time s / rate - base (0 for the reference episode)
  const base = plan.baseMs ?? 0
  while (performance.now() - t0 < plan.seconds * 1000) {
    await sleep(plan.every ?? 250)
    const t = performance.now() - t0
    while (changes.length && changes[0]!.at <= t) latency = changes.shift()!.latency
    const s = await stats()
    const now = speaker.ctx.currentTime
    const span = (s.sound?.clock as { span?: { frame: number, sample: number, end?: number } } | undefined)?.span
    // the sample rendered now, in ms of media time
    const rendered = span && span.end === undefined ? ((span.sample + now * rate - span.frame) * 1000) / rate : undefined
    looks.push({ t: Math.round(t), latency, media: s.media, outputLatency: speaker.ctx.outputLatency, ...(rendered === undefined ? {} : { behind: rendered - base - s.media }) })
  }
  const final = await stats()
  w.terminate()
  await speaker.close()
  return { looks, final: { errors: final.errors, totals: final.totals, lag: final.lag, seekLags: final.seekLags, sound: final.sound, refresh: final.refresh }, rate }
}
