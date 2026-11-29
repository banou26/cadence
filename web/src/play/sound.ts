/** The sound decoded (sound1), in the player's worker: the track's packets (src/play/track.ts) read from the viewer's
 * file and decoded by WebCodecs' AudioDecoder into chunks of planar float samples, each at its place in the track's
 * samples. A decode starts at a sample (`start`: from the packet `preroll` samples before it, the samples before the
 * start dropped) and goes on as far as it is asked (`pump`), never more than `ahead` packets queued in the decoder.
 * An output ends where its packet ends: Chrome's Opus decoder drops a stream's pre-skip from the first output of every
 * new decoder, mid stream too, and keeps that packet's timestamp (measured: 312 samples early after each seek, placed
 * by the timestamp); what a decoder drops is the front of a packet. The packet is the one fed whose span holds the
 * output's timestamp. `jumps` counts outputs that do not begin where the one before ended, after a start. A decoder
 * that fails is made again at the next packet; its error is counted, never thrown. */

import type { FromOut, ToOut } from './out.ts'
import type { Track } from './track.ts'

import { startOf } from './track.ts'

export type Chunk = { at: number, planes: Float32Array[] }

/** Where an output of `n` samples stamped `ts` (us) begins: at the end of the packet fed whose span holds `ts`, less
 * `n` (the packets before it, which gave nothing, are let go; so is it). `fed` holds the packets fed and not yet given
 * out, in order. */
export const place = (fed: { ts: number, end: number }[], ts: number, n: number) => {
  while (fed.length > 1 && fed[1]!.ts <= ts) fed.shift()
  const packet = fed.shift()
  return packet && packet.end - n
}

export const decoding = (track: Track, read: (offset: number, size: number) => Promise<Uint8Array>, out: (c: Chunk, epoch: number) => void, ahead = 16) => {
  const config = track.config!
  const end = (() => {
    const last = track.packets.at(-1)
    return last ? last.sample + last.samples - last.trim : 0
  })()
  let decoder: AudioDecoder | undefined
  let epoch = 0, from = 0, next = 0, placed: number | undefined
  // the packets fed and not yet given out, in order: their timestamps (us) and where they end (samples)
  const fed: { ts: number, end: number }[] = []
  // the sample the packets fed so far end at, and the one the outputs placed so far end at
  let fedEnd = 0, decodedEnd = 0
  // the epoch whose pump runs: one at a time, and an old one ending never lets a second of the new one start
  let pumping: number | undefined
  const stats = { packets: 0, outputs: 0, jumps: 0, errors: [] as string[], samples: 0 }
  const output = (data: AudioData, e: number) => {
    try {
      if (e !== epoch) return
      const n = data.numberOfFrames
      const at = place(fed, data.timestamp, n) ?? Math.round((data.timestamp * track.rate) / 1e6)
      if (placed !== undefined && at !== placed) stats.jumps++
      placed = at + n
      decodedEnd = placed
      stats.outputs++
      // what lies before the start or after the track's end is dropped
      const a = Math.max(at, from), b = Math.min(at + n, end)
      if (b <= a) return
      const planes = Array.from({ length: data.numberOfChannels }, (_, c) => {
        const p = new Float32Array(n)
        data.copyTo(p, { planeIndex: c, format: 'f32-planar' })
        return a === at && b === at + n ? p : p.slice(a - at, b - at)
      })
      stats.samples += b - a
      out({ at: a, planes }, e)
    } finally {
      data.close()
    }
  }
  const make = () => {
    const e = epoch
    // a failed decoder's packets in flight give nothing: the next decoder's outputs are placed by its own
    const d = new AudioDecoder({ output: (x) => output(x, e), error: (x) => { stats.errors.push(String(x)); if (decoder === d) { decoder = undefined; fed.length = 0 } } })
    d.configure(config)
    return d
  }
  const pump = async (until: number) => {
    const e = epoch
    if (pumping === e) return
    pumping = e
    try {
      while (e === epoch && fedEnd < until && next < track.packets.length) {
        decoder ??= make()
        if (decoder.decodeQueueSize >= ahead) {
          await new Promise((r) => decoder!.addEventListener('dequeue', r, { once: true }))
          continue
        }
        const p = track.packets[next++]!
        const bytes = await read(p.offset, p.size)
        if (e !== epoch) break
        const ts = Math.round((p.sample * 1e6) / track.rate)
        fed.push({ ts, end: p.sample + p.samples })
        decoder.decode(new EncodedAudioChunk({ type: 'key', timestamp: ts, duration: Math.round((p.samples * 1e6) / track.rate), data: bytes }))
        stats.packets++
        fedEnd = p.sample + p.samples
      }
      // the stream's end: what the decoder holds is flushed out
      if (e === epoch && next >= track.packets.length && decoder && decoder.state === 'configured') await decoder.flush().catch(() => undefined)
    } finally {
      if (pumping === e) pumping = undefined
    }
  }
  return {
    end,
    /** a decode from sample `at`: what was asked before is dropped */
    start: (at: number) => {
      epoch++
      if (decoder && decoder.state !== 'closed') decoder.close()
      decoder = undefined
      from = Math.max(0, at)
      next = startOf(track, from)
      fedEnd = track.packets[next]?.sample ?? 0
      decodedEnd = fedEnd
      placed = undefined
      fed.length = 0
      pumping = undefined
      return epoch
    },
    pump,
    /** where the decoded samples end (outputs placed so far) */
    decoded: () => decodedEnd,
    epoch: () => epoch,
    stats: () => ({ ...stats, errors: [...stats.errors], queued: decoder?.decodeQueueSize ?? 0 }),
    close: () => { epoch++; if (decoder && decoder.state !== 'closed') decoder.close() },
  }
}
export type Decoding = ReturnType<typeof decoding>

/** The sound fed to the output (src/play/out.ts) over `port`, from the player's worker: decoded from `seek`'s sample
 * on, kept `lead` seconds ahead of where the output reads (pumped at each of its status messages, every 21 ms or so),
 * so that at most `lead` seconds of samples (lead x rate x channels x 4 bytes: 3 MB at 48 kHz in stereo) and the
 * decoder's queue are held; what the output has played it drops. The lead is what the worklet plays on while the
 * player's worker stalls: on a busy 5090 that worker stalled up to 3 s (check-sound1), and 2 s underran there. The
 * output starts once 0.2 s lie ahead, so a longer lead costs a seek nothing. `listen` hears what the output says. */
export const soundOut = (track: Track, read: (offset: number, size: number) => Promise<Uint8Array>, port: MessagePort, lead = 8) => {
  const listeners = new Set<(m: FromOut) => void>()
  let epoch = 0, from = 0, ended = -1
  let status: Extract<FromOut, { type: 'status' }> | undefined
  const post = (m: ToOut, transfer: Transferable[] = []) => port.postMessage(m, transfer)
  const d = decoding(track, read, (c, e) => post({ type: 'data', epoch: e, at: c.at, planes: c.planes }, c.planes.map((p) => p.buffer)))
  const pump = () => {
    const at = status && status.epoch === epoch ? status.read : from
    const e = epoch
    void d.pump(at + lead * track.rate).then(() => {
      if (e === epoch && ended !== e && d.decoded() >= d.end) {
        ended = e
        post({ type: 'end', epoch: e, at: d.end })
      }
    })
  }
  port.onmessage = (event: MessageEvent<FromOut>) => {
    const m = event.data
    if (m.type === 'status') status = m
    if (m.epoch === epoch) pump()
    for (const l of listeners) l(m)
  }
  return {
    /** the sound from sample `at`: what the output holds is dropped (after its fade out) */
    seek: (at: number) => {
      epoch = d.start(at)
      from = at
      status = undefined
      post({ type: 'flush', epoch, at })
      pump()
      return epoch
    },
    play: () => post({ type: 'play' }),
    stop: () => post({ type: 'stop' }),
    listen: (l: (m: FromOut) => void) => { listeners.add(l); return () => listeners.delete(l) },
    epoch: () => epoch,
    stats: () => ({ ...d.stats(), status }),
    /** the decode ended and the output stopped; the port is left open for the next player's sound */
    close: () => { d.close(); post({ type: 'stop' }); port.onmessage = null },
  }
}
export type SoundOut = ReturnType<typeof soundOut>
