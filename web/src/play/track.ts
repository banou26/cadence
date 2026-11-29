/** The sound's track (sound1): the default audio track of the viewer's file (`Index.sound`) as the decoder takes it.
 * Each packet's place is counted in samples from the codec's own durations (an Opus packet's TOC, 1024 an AAC frame, a
 * fixed FLAC block size), so that packets join sample for sample where the file's block times are rounded to the ms;
 * the block time (less the track's CodecDelay) anchors the count at the start and again wherever the two part by more
 * than 2 ms (a gap in the stream). Sample 0 is the file's time 0; an Opus track starts at minus its pre-skip, which the
 * decoder drops. */

import type { Index } from './mkv.ts'

export type Packet = {
  offset: number
  size: number
  /** the first sample it gives, and how many */
  sample: number
  samples: number
  /** samples dropped from its decoded end (the block's DiscardPadding; a negative one, padding at the front, drops
   * nothing) */
  trim: number
}

export type Track = {
  codec: string
  language: string
  name: string
  rate: number
  channels: number
  /** what AudioDecoder is configured with; absent when this slice plays the codec silent, `why` saying so */
  config?: AudioDecoderConfig
  why?: string
  packets: Packet[]
  /** the samples decoded before a seek's time so that it is right there: Opus half a second (after the file's 80 ms
   * SeekPreRoll the first tenth of a second still differs from a decode from the start by up to 7e-3, measured; after
   * half a second by 2e-7), AAC two frames (equal) */
  preroll: number
  /** block times and counted places that parted by more than 2 ms */
  jumps: number
}

/** The samples of an Opus packet at 48 kHz, from its TOC byte and the byte after it (RFC 6716, 3.1). */
export const opusSamples = (toc: number, next: number) => {
  const c = toc >> 3
  const frame = c < 12 ? [480, 960, 1920, 2880][c & 3]! : c < 16 ? [480, 960][c & 1]! : [120, 240, 480, 960][c & 3]!
  const code = toc & 3
  return frame * (code === 0 ? 1 : code === 3 ? next & 0x3f : 2)
}

const AAC_RATES = [96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350]

/** An AudioSpecificConfig's object type, sampling rate and whether it signals SBR (ISO 14496-3, 1.6.2.1). */
export const ascOf = (p: Uint8Array) => {
  let bit = 0
  const bits = (n: number) => {
    let v = 0
    for (let i = 0; i < n; i++, bit++) v = (v << 1) | ((p[bit >> 3]! >> (7 - (bit & 7))) & 1)
    return v
  }
  const type = () => {
    const t = bits(5)
    return t === 31 ? 32 + bits(6) : t
  }
  const rate = () => {
    const i = bits(4)
    return i === 15 ? bits(24) : AAC_RATES[i] ?? 0
  }
  let aot = type()
  const core = rate()
  bits(4)
  let out = core
  const sbr = aot === 5 || aot === 29
  if (sbr) { out = rate(); aot = type() }
  return { aot: sbr ? 5 : aot, core, out }
}

export const trackOf = (index: Index): Track | undefined => {
  const s = index.sound
  if (!s) return undefined
  const t = s.track
  const ns = index.scale
  let rate = t.out || t.rate, channels = t.channels, preroll = 0
  let config: AudioDecoderConfig | undefined, why: string | undefined
  let duration: (head: number) => number | undefined = () => undefined
  if (t.codec === 'A_OPUS') {
    rate = 48000
    channels = t.priv[9] ?? channels
    preroll = Math.max(Math.round((t.preroll * rate) / 1e9), rate / 2)
    config = { codec: 'opus', sampleRate: rate, numberOfChannels: channels, description: t.priv }
    duration = (h) => opusSamples(h >> 8, h & 0xff)
  } else if (t.codec === 'A_AAC' || t.codec.startsWith('A_AAC/')) {
    if (!t.priv.length) why = 'AAC without its AudioSpecificConfig'
    else {
      const a = ascOf(t.priv)
      rate = t.out || a.out || t.rate
      const frame = 1024 * Math.round(rate / (a.core || rate))
      preroll = 2 * frame
      config = { codec: `mp4a.40.${a.aot}`, sampleRate: rate, numberOfChannels: channels, description: t.priv }
      duration = () => frame
    }
  } else if (t.codec === 'A_FLAC') {
    // fLaC, then the STREAMINFO block: its minimum and maximum block size first
    const p = t.priv
    const min = (p[8]! << 8) | p[9]!, max = (p[10]! << 8) | p[11]!
    config = { codec: 'flac', sampleRate: rate, numberOfChannels: channels, description: p }
    if (min === max) duration = () => min
  } else if (t.codec === 'A_MPEG/L3') {
    config = { codec: 'mp3', sampleRate: rate, numberOfChannels: channels }
    duration = () => (rate >= 32000 ? 1152 : 576)
  } else why = `its sound is ${t.codec.replace(/^A_/, '')}, which this player does not decode`
  const packets: Packet[] = []
  let jumps = 0, next = 0
  for (const [i, f] of s.frames.entries()) {
    // a block's time less the track's CodecDelay is the time of its first sample (Matroska 5.1.4.1.20)
    const time = Math.round(((f.time * ns - t.delay) * rate) / 1e9)
    if (i === 0) next = time
    else if (f.lace === 0 && Math.abs(time - next) > rate / 500) { jumps++; next = time }
    const samples = duration(f.head)
    if (samples === undefined && f.lace > 0) { why = `laced ${t.codec} blocks of unknown durations`; config = undefined }
    const n = samples ?? Math.round((((s.frames[i + 1]?.time ?? f.time) - f.time) * ns * rate) / 1e9)
    packets.push({ offset: f.offset, size: f.size, sample: next, samples: n, trim: f.discard && f.discard > 0 ? Math.round((f.discard * rate) / 1e9) : 0 })
    next += n
  }
  return { codec: t.codec, language: t.language, name: t.name, rate, channels, config, why, packets, preroll, jumps }
}

/** The packet a decode for sample `at` starts from: the last whose start lies at least `preroll` before it. */
export const startOf = (t: Track, at: number) => {
  const want = at - t.preroll
  let lo = 0, hi = t.packets.length - 1
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1
    if (t.packets[mid]!.sample <= want) lo = mid
    else hi = mid - 1
  }
  return lo
}
