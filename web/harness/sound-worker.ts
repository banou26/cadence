// The sound's decode proven in a worker, as the player decodes it (sound1): the viewer's file read by ranges from
// /golden/, its track decoded from each place for `seconds`, and every sample held to ffmpeg's decode of the same track
// (/golden/sound/<name>.f32, interleaved float32, from tools/sound.py). Posts the comparison per place.

import type { Chunk } from '../src/play/sound.ts'

import { indexOf, urlBytes } from '../src/play/mkv.ts'
import { decoding } from '../src/play/sound.ts'
import { trackOf } from '../src/play/track.ts'

type Ask = { file: string, name: string, places: number[], seconds: number }
const scope = self as unknown as { postMessage: (m: unknown) => void, onmessage: (e: MessageEvent<Ask>) => void }

/** The tab's samples against ffmpeg's from sample `at`: the worst and RMS difference, the signal's RMS, and the lag
 * (within 1,000 samples) at which they agree best over the first 4,800, so that a misplaced decode shows as a lag. */
export const compare = (mine: Float32Array[], want: Float32Array, at: number, channels: number) => {
  const n = mine[0]!.length
  let worst = 0, sum = 0, signal = 0, worstAt = -1, over = 0
  for (let i = 0; i < n; i++) {
    for (let c = 0; c < channels; c++) {
      const w = want[i * channels + c]!, d = Math.abs(mine[c]![i]! - w)
      sum += d * d
      signal += w * w
      if (d > worst) { worst = d; worstAt = at + i }
      if (d > 1e-4) over++
    }
  }
  const lagged = (lag: number) => {
    let e = 0
    for (let i = 1000; i < Math.min(n - 1000, 5800); i++) e += Math.abs(mine[0]![i]! - want[(i + lag) * channels]!)
    return e
  }
  let lag = 0, best = Infinity
  for (let l = -1000; l <= 1000; l++) {
    const e = lagged(l)
    if (e < best) { best = e; lag = l }
  }
  const rms = Math.sqrt(sum / (n * channels)), sig = Math.sqrt(signal / (n * channels))
  // the worst difference in each tenth of a second, and in each second
  const worstIn = (span: number) => Array.from({ length: Math.ceil(n / span) }, (_, k) => {
    let w = 0
    for (let i = k * span; i < Math.min(n, (k + 1) * span); i++) for (let c = 0; c < channels; c++) w = Math.max(w, Math.abs(mine[c]![i]! - want[i * channels + c]!))
    return Number(w.toPrecision(3))
  })
  return { samples: n, worst, worstAt, rms, signal: sig, snr: 20 * Math.log10(sig / (rms || 1e-30)), over, lag, tenths: worstIn(Math.round(n / 100)).slice(0, 20), seconds: worstIn(Math.round(n / 10)) }
}

scope.onmessage = async (e) => {
  try {
    const { file, name, places, seconds } = e.data
    const bytes = await urlBytes(`/golden/${file}`)
    const t0 = performance.now()
    const index = await indexOf(bytes)
    const track = trackOf(index)!
    const indexMs = performance.now() - t0
    const want = await urlBytes(`/golden/sound/${name}.f32`)
    const results = []
    for (const place of places) {
      const at = Math.round(place * track.rate)
      const count = Math.round(seconds * track.rate)
      const chunks: Chunk[] = []
      let done: () => void = () => undefined
      const finished = new Promise<void>((r) => { done = r })
      let got = 0
      const d = decoding(track, (o, n) => bytes.read(o, n), (c) => {
        chunks.push(c)
        got = c.at + c.planes[0]!.length - at
        if (got >= count) done()
      })
      d.start(at)
      const d0 = performance.now()
      // pumped in steps, as the player pumps it
      while (got < count) {
        await Promise.race([d.pump(at + got + track.rate), finished])
        if (d.decoded() >= d.end) break
        await new Promise((r) => setTimeout(r, 0))
      }
      const decodeMs = performance.now() - d0
      // the chunks laid end to end: each must begin where the one before ends
      let gaps = 0, expected = at
      const planes = Array.from({ length: track.channels }, () => new Float32Array(count))
      for (const c of chunks) {
        if (c.at !== expected) gaps++
        for (let ch = 0; ch < track.channels; ch++) {
          const p = c.planes[ch]!.subarray(0, Math.max(0, Math.min(c.planes[ch]!.length, at + count - c.at)))
          if (c.at - at < count) planes[ch]!.set(p, c.at - at)
        }
        expected = c.at + c.planes[0]!.length
      }
      const golden = new Float32Array((await want.read(at * track.channels * 4, count * track.channels * 4)).slice().buffer)
      // where the samples given end: never past the track's last sample (ffmpeg's count, its DiscardPadding dropped)
      results.push({ place, at, first: chunks[0]?.at, last: expected, end: d.end, chunks: chunks.length, gaps, decodeMs, ...compare(planes, golden, at, track.channels), stats: d.stats() })
      d.close()
    }
    scope.postMessage({ codec: track.codec, config: { ...track.config, description: undefined }, rate: track.rate, channels: track.channels, packets: track.packets.length, jumps: track.jumps, indexMs, results })
  } catch (error) {
    scope.postMessage({ error: String(error) + (error instanceof Error ? error.stack : '') })
  }
}
