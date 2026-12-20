/** The viewer's own file (play1, sound1): a Matroska file demuxed in the tab into what the frame source takes (`Feed`):
 * the video track's units in decode order, each with the frame it shows and its key flag, and each unit's bytes on
 * request; and the audio tracks (`Index.audio`), the default one's frames in order (`Index.sound`, laced blocks split).
 * HEVC is handed on as an Annex B stream, as ffmpeg's hevc_mp4toannexb writes it (the parameter sets of the track before
 * the first IRAP unit of a packet, a 4 byte start code before every unit): the stream the frame source was proven on
 * (`tools/clip.py episode`), equal to it byte for byte on the reference episode (tests/play/mkv.test.ts). H.264 is
 * handed on as it is stored, with its avcC as the decoder's description (not measured in this slice). */

import type { Record as Rec } from '../record/index.ts'
import type { Feed, Unit } from '../source/decode.ts'
import type { Fraction } from '../record/timeline.ts'

import { power } from '../host.ts'
import { squarePixels } from '../source/size.ts'

/** Bytes of a file, read where asked: a File in the tab, a ranged fetch in the rig, the disk in node. */
export type Bytes = { size: number, read: (offset: number, length: number) => Promise<Uint8Array> }

export const fileBytes = (file: Blob): Bytes => ({
  size: file.size,
  read: async (offset, length) => new Uint8Array(await file.slice(offset, offset + length).arrayBuffer()),
})

/** Bytes over HTTP ranges (the dev server's /golden/ route). */
export const urlBytes = async (url: string): Promise<Bytes> => {
  const head = await fetch(url, { headers: { Range: 'bytes=0-0' } })
  const size = Number(/\/(\d+)$/.exec(head.headers.get('Content-Range') ?? '')?.[1])
  if (!Number.isFinite(size)) throw new Error(`${url}: no size`)
  return {
    size,
    read: async (offset, length) => {
      const r = await fetch(url, { headers: { Range: `bytes=${offset}-${offset + length - 1}` } })
      if (r.status !== 206) throw new Error(`${url}: ${r.status}`)
      return new Uint8Array(await r.arrayBuffer())
    },
  }
}

/** Reads ahead in blocks, so that many small reads in order cost few. Reads may overlap in time: each block's offset
 * and bytes are set together, once read. */
export const cached = (b: Bytes, block = 16 << 20) => {
  let held: { start: number, bytes: Uint8Array } = { start: 0, bytes: new Uint8Array(0) }
  return async (offset: number, length: number) => {
    let h = held
    if (offset < h.start || offset + length > h.start + h.bytes.length) {
      h = { start: offset, bytes: await b.read(offset, Math.min(b.size - offset, Math.max(length, block))) }
      held = h
    }
    return h.bytes.subarray(offset - h.start, offset - h.start + length)
  }
}

const ID = {
  segment: 0x18538067, cluster: 0x1f43b675, tracks: 0x1654ae6b, trackEntry: 0xae, trackNumber: 0xd7, trackType: 0x83,
  codecId: 0x86, codecPrivate: 0x63a2, info: 0x1549a966, timecodeScale: 0x2ad7b1, timecode: 0xe7, simpleBlock: 0xa3,
  blockGroup: 0xa0, block: 0xa1, referenceBlock: 0xfb, video: 0xe0, pixelWidth: 0xb0, pixelHeight: 0xba,
  displayWidth: 0x54b0, displayHeight: 0x54ba,
  audio: 0xe1, samplingFrequency: 0xb5, outputSamplingFrequency: 0x78b5, channels: 0x9f, bitDepth: 0x6264,
  codecDelay: 0x56aa, seekPreRoll: 0x56bb, flagDefault: 0x88, flagEnabled: 0xb9, language: 0x22b59c, languageBCP47: 0x22b59d,
  name: 0x536e, discardPadding: 0x75a2,
}
const MASTERS = new Set([ID.segment, ID.cluster, ID.tracks, ID.trackEntry, ID.info, ID.blockGroup, ID.video, ID.audio])
const FIELDS = new Set([ID.timecode, ID.timecodeScale, ID.trackNumber, ID.trackType, ID.codecId, ID.codecPrivate, ID.pixelWidth,
  ID.pixelHeight, ID.displayWidth, ID.displayHeight, ID.samplingFrequency, ID.outputSamplingFrequency, ID.channels, ID.bitDepth, ID.codecDelay, ID.seekPreRoll,
  ID.flagDefault, ID.flagEnabled, ID.language, ID.languageBCP47, ID.name, ID.discardPadding])

/** An EBML variable length integer at `at`: its value and length; `id` keeps the marker bit. */
const vint = (b: Uint8Array, at: number, id = false) => {
  const first = b[at]!
  let len = 1
  while (len <= 8 && !(first & (0x80 >> (len - 1)))) len++
  if (len > 8) throw new Error('mkv: a bad variable length integer')
  let v = id ? first : first & (0xff >> len)
  let unknown = v === (0xff >> len)
  for (let i = 1; i < len; i++) {
    v = v * 256 + b[at + i]!
    if (b[at + i] !== 0xff) unknown = false
  }
  return { v, len, unknown: !id && unknown }
}

const uint = (b: Uint8Array) => b.reduce((v, x) => v * 256 + x, 0)
const float = (b: Uint8Array) => {
  const v = new DataView(b.buffer, b.byteOffset, b.length)
  return b.length === 4 ? v.getFloat32(0) : b.length === 8 ? v.getFloat64(0) : 0
}

/** The frames of a laced block (Xiph, fixed size or EBML lacing; `flags` the block's), from its lace header `h` (the
 * bytes after the flags, at least the whole header) and the block's payload size after the flags: each frame's offset
 * from the payload's start and size. */
export const laces = (h: Uint8Array, flags: number, size: number) => {
  const kind = (flags >> 1) & 3
  if (kind === 0) return [{ at: 0, size }]
  const count = h[0]! + 1
  let at = 1
  const sizes: number[] = []
  if (kind === 1) {
    for (let i = 0; i < count - 1; i++) {
      let n = 0
      for (;;) {
        const x = h[at++]
        if (x === undefined) throw new Error('mkv: a lace header longer than read')
        n += x
        if (x !== 255) break
      }
      sizes.push(n)
    }
  } else if (kind === 3) {
    for (let i = 0; i < count - 1; i++) {
      if (at >= h.length) throw new Error('mkv: a lace header longer than read')
      const x = vint(h, at)
      // after the first, each size is a signed difference to the one before (its range's middle is 0)
      sizes.push(i === 0 ? x.v : sizes[i - 1]! + x.v - (power(2, 7 * x.len - 1) - 1))
      at += x.len
    }
  }
  const rest = size - at - sizes.reduce((a, x) => a + x, 0)
  if (kind === 2) {
    if ((size - 1) % count) throw new Error('mkv: a fixed lace that does not divide')
    sizes.push(...Array.from({ length: count - 1 }, () => (size - 1) / count))
  }
  const last = kind === 2 ? (size - 1) / count : rest
  if (last < 0 || sizes.some((x) => x < 0)) throw new Error('mkv: a bad lace')
  sizes.push(last)
  const out: { at: number, size: number }[] = []
  for (const n of sizes) { out.push({ at, size: n }); at += n }
  return out
}

/** An audio track as the file describes it. `delay` and `preroll` are the CodecDelay and SeekPreRoll, in ns; `out`
 * the output sampling frequency where the file gives one (HE-AAC), else 0. */
export type AudioTrack = {
  number: number
  codec: string
  priv: Uint8Array
  rate: number
  out: number
  channels: number
  bits: number
  delay: number
  preroll: number
  default: boolean
  enabled: boolean
  language: string
  name: string
}

/** Where each block of the video track lies, and the track's codec; the audio tracks, and the frames of the one played
 * (the first enabled track flagged default, else the first): each frame's bytes, its first two bytes (`head`: an Opus
 * packet's TOC), its block's time (ticks of `scale` ns; the frames of one laced block share it, `lace` their place in
 * it) and the block's DiscardPadding (ns of the decoded end dropped, on its last frame). */
export type Index = {
  codec: string
  priv: Uint8Array
  width: number
  height: number
  aspect?: number
  blocks: { offset: number, size: number, time: number, key: boolean }[]
  scale: number
  audio: AudioTrack[]
  sound?: { track: AudioTrack, frames: { offset: number, size: number, time: number, lace: number, head: number, discard?: number }[] }
}

const pickAudio = (tracks: AudioTrack[]) => tracks.find((x) => x.enabled && x.default) ?? tracks.find((x) => x.enabled) ?? tracks[0]

/** The file read once in order, element headers only (and the payloads of the few small elements needed). */
export const indexOf = async (b: Bytes, progress?: (done: number) => void): Promise<Index> => {
  const read = cached(b)
  type Track = AudioTrack & { type: number, width: number, height: number, displayWidth?: number, displayHeight?: number }
  const tracks: Track[] = []
  const blocks: Index['blocks'] = []
  const frames: NonNullable<Index['sound']>['frames'] = []
  let scale = 1_000_000, cluster = 0, video = -1, sound = -1
  let track: Track | undefined
  // a block group's block is key unless the group holds a ReferenceBlock
  let group: { offset: number, size: number, time: number, key: boolean } | undefined
  // the sound's frames from a block group's start, and its DiscardPadding (the elements may come in either order)
  let groupFrom = 0, discard = 0
  const block = async (at: number, size: number, simple: boolean) => {
    const h = await read(at, Math.min(size, 16))
    const t = vint(h, 0)
    if (video < 0) {
      video = tracks.find((x) => x.type === 1)?.number ?? -2
      sound = pickAudio(tracks.filter((x) => x.type === 2))?.number ?? -2
    }
    const rel = (h[t.len]! << 24 >> 16) | h[t.len + 1]!
    const flags = h[t.len + 2]!
    const head = t.len + 3
    if (t.v === sound) {
      // a lace header is at most a few hundred bytes (a size a frame, 255 frames at most)
      let lace = await read(at + head, Math.min(size - head, 256))
      let got
      try { got = laces(lace, flags, size - head) } catch {
        lace = await read(at + head, Math.min(size - head, 1 << 16))
        got = laces(lace, flags, size - head)
      }
      for (const [i, f] of got.entries()) {
        const two = await read(at + head + f.at, Math.min(2, f.size))
        frames.push({ offset: at + head + f.at, size: f.size, time: cluster + rel, lace: i, head: ((two[0] ?? 0) << 8) | (two[1] ?? 0) })
      }
      return undefined
    }
    if (t.v !== video) return undefined
    if (flags & 0x06) throw new Error('mkv: laced video blocks are not read')
    return { offset: at + head, size: size - head, time: cluster + rel, key: simple ? (flags & 0x80) !== 0 : true }
  }
  const walk = async (from: number, to: number, parent: number) => {
    let at = from
    while (at < to) {
      const h = await read(at, Math.min(16, b.size - at))
      if (h.length < 2) break
      const id = vint(h, 0, true)
      const size = vint(h, id.len)
      const body = at + id.len + size.len
      const end = size.unknown ? to : body + size.v
      if (parent === ID.segment && id.v === ID.cluster) progress?.(at / b.size)
      if (MASTERS.has(id.v)) {
        if (id.v === ID.trackEntry) {
          track = { number: 0, type: 0, codec: '', priv: new Uint8Array(0), width: 0, height: 0, rate: 8000, out: 0, channels: 1, bits: 0,
            delay: 0, preroll: 0, default: true, enabled: true, language: 'eng', name: '' }
        }
        if (id.v === ID.blockGroup) { group = undefined; groupFrom = frames.length; discard = 0 }
        await walk(body, end, id.v)
        if (id.v === ID.trackEntry && track) tracks.push(track)
        if (id.v === ID.blockGroup && group) blocks.push(group)
        if (id.v === ID.blockGroup && discard && frames.length > groupFrom) frames.at(-1)!.discard = discard
      } else if (id.v === ID.simpleBlock && parent === ID.cluster) {
        const x = await block(body, size.v, true)
        if (x) blocks.push(x)
      } else if (id.v === ID.block && parent === ID.blockGroup) {
        group = await block(body, size.v, false)
      } else if (id.v === ID.referenceBlock && parent === ID.blockGroup) {
        if (group) group.key = false
      } else if (size.v <= 1 << 20 && FIELDS.has(id.v)) {
        const p = (await read(body, size.v)).slice()
        const text = () => new TextDecoder().decode(p).replace(/\0+$/, '')
        if (id.v === ID.timecode && parent === ID.cluster) cluster = uint(p)
        if (id.v === ID.timecodeScale) scale = uint(p)
        if (id.v === ID.discardPadding && parent === ID.blockGroup) discard = p.reduce((v, x) => v * 256 + x, p[0]! & 0x80 ? -1 : 0)
        if (track && parent === ID.trackEntry) {
          if (id.v === ID.trackNumber) track.number = uint(p)
          if (id.v === ID.trackType) track.type = uint(p)
          if (id.v === ID.codecId) track.codec = text()
          if (id.v === ID.codecPrivate) track.priv = p
          if (id.v === ID.codecDelay) track.delay = uint(p)
          if (id.v === ID.seekPreRoll) track.preroll = uint(p)
          if (id.v === ID.flagDefault) track.default = uint(p) !== 0
          if (id.v === ID.flagEnabled) track.enabled = uint(p) !== 0
          if (id.v === ID.language) track.language = text()
          if (id.v === ID.languageBCP47) track.language = text()
          if (id.v === ID.name) track.name = text()
        }
        if (track && parent === ID.video) {
          if (id.v === ID.pixelWidth) track.width = uint(p)
          if (id.v === ID.pixelHeight) track.height = uint(p)
          if (id.v === ID.displayWidth) track.displayWidth = uint(p)
          if (id.v === ID.displayHeight) track.displayHeight = uint(p)
        }
        if (track && parent === ID.audio) {
          if (id.v === ID.samplingFrequency) track.rate = float(p)
          if (id.v === ID.outputSamplingFrequency) track.out = float(p)
          if (id.v === ID.channels) track.channels = uint(p)
          if (id.v === ID.bitDepth) track.bits = uint(p)
        }
      }
      at = end
    }
  }
  await walk(0, b.size, 0)
  const v = tracks.find((x) => x.type === 1)
  if (!v) throw new Error('mkv: no video track')
  progress?.(1)
  const audio = tracks.filter((x) => x.type === 2).map(({ type: _t, width: _w, height: _h, ...a }): AudioTrack => a)
  const played = audio.find((x) => x.number === sound)
  const aspect = (v.displayWidth ?? v.width) / (v.displayHeight ?? v.height)
  return { codec: v.codec, priv: v.priv, width: v.width, height: v.height, ...(aspect !== v.width / v.height && { aspect }),
    blocks, scale, audio, sound: played && { track: played, frames } }
}

/** hvcC's parameter set units as Annex B, and its NAL length size. */
export const hvcc = (p: Uint8Array) => {
  const lengthSize = (p[21]! & 3) + 1
  const arrays = p[22]!
  const out: number[] = []
  let at = 23
  for (let i = 0; i < arrays; i++) {
    at++
    const n = (p[at]! << 8) | p[at + 1]!
    at += 2
    for (let j = 0; j < n; j++) {
      const len = (p[at]! << 8) | p[at + 1]!
      at += 2
      out.push(0, 0, 0, 1, ...p.subarray(at, at + len))
      at += len
    }
  }
  // the codec string from the profile, tier, level and constraints of hvcC
  const space = ['', 'A', 'B', 'C'][p[1]! >> 6]!
  const tier = (p[1]! >> 5) & 1 ? 'H' : 'L'
  const profile = p[1]! & 0x1f
  let compat = 0
  for (let i = 0; i < 32; i++) if (p[2 + (i >> 3)]! & (0x80 >> (i & 7))) compat |= 1 << i
  const constraints = Array.from(p.subarray(6, 12))
  while (constraints.length > 1 && constraints.at(-1) === 0) constraints.pop()
  const codec = `hev1.${space}${profile}.${(compat >>> 0).toString(16).toUpperCase()}.${tier}${p[12]!}.${constraints.map((c) => c.toString(16).toUpperCase()).join('.')}`
  return { extra: Uint8Array.from(out), lengthSize, codec }
}

/** One stored HEVC packet as ffmpeg 9's hevc_mp4toannexb writes it: the track's parameter sets first when the packet
 * holds an IRAP unit, then every unit after a 4 byte start code. */
export const annexB = (packet: Uint8Array, extra: Uint8Array, lengthSize: number) => {
  const nals: Uint8Array[] = []
  let at = 0, irap = false, size = 0
  while (at + lengthSize <= packet.length) {
    let len = 0
    for (let i = 0; i < lengthSize; i++) len = len * 256 + packet[at + i]!
    at += lengthSize
    const nal = packet.subarray(at, at + len)
    at += len
    const type = (nal[0]! >> 1) & 0x3f
    if (type >= 16 && type <= 23) irap = true
    nals.push(nal)
    size += 4 + nal.length
  }
  const out = new Uint8Array(size + (irap ? extra.length : 0))
  let o = 0
  if (irap) { out.set(extra); o = extra.length }
  for (const nal of nals) {
    out.set([0, 0, 0, 1], o)
    out.set(nal, o + 4)
    o += 4 + nal.length
  }
  return out
}

/** WebCodecs' codec string for the AVC configuration in a Matroska track. */
export const avcCodec = (p: Uint8Array) => {
  if (p.length < 4 || p[0] !== 1) throw new Error('mkv: incomplete or unknown AVC configuration')
  return `avc1.${[p[1]!, p[2]!, p[3]!].map((x) => x.toString(16).padStart(2, '0')).join('')}`
}

/** What a Matroska file gives the frame source: its video track's units (the frame each shows: its time at the
 * record's rate, rounded) and their bytes. */
export const feedOfMkv = async (b: Bytes, fpsIn: Fraction, accel: HardwareAcceleration, progress?: (done: number) => void, given?: Index): Promise<Feed & { index: Index }> => {
  // an index read already (the player's, handed to the analyst: the file is walked once)
  const index = given ?? await indexOf(b, progress)
  const units: Unit[] = index.blocks.map((x) => ({ n: Math.round((x.time * index.scale * fpsIn[0]) / (fpsIn[1] * 1e9)), key: x.key }))
  const read = cached(b, 8 << 20)
  const dimensions = { codedWidth: index.width, codedHeight: index.height,
    ...(index.aspect !== undefined && squarePixels(index.width, index.height, index.aspect)) }
  if (index.codec === 'V_MPEGH/ISO/HEVC') {
    const h = hvcc(index.priv)
    return {
      index, units,
      config: { codec: h.codec, hardwareAcceleration: accel, ...dimensions },
      data: async (i) => annexB(await read(index.blocks[i]!.offset, index.blocks[i]!.size), h.extra, h.lengthSize),
    }
  }
  if (index.codec === 'V_MPEG4/ISO/AVC') {
    const p = index.priv
    const codec = avcCodec(p)
    return {
      index, units,
      config: { codec, description: p, hardwareAcceleration: accel, ...dimensions },
      data: async (i) => (await read(index.blocks[i]!.offset, index.blocks[i]!.size)).slice(),
    }
  }
  throw new Error(`mkv: the video track is ${index.codec}: only HEVC and H.264 are read`)
}

const gcd = (a: number, b: number): number => (b ? gcd(b, a % b) : a)
const reduced = ([p, q]: Fraction): Fraction => [p / gcd(p, q), q / gcd(p, q)]

/** The frame rates a video's mean frame time is read as: the nearest, within 0.5% of it (else the mean itself). */
const RATES: Fraction[] = [[24000, 1001], [24, 1], [25, 1], [30000, 1001], [30, 1], [48, 1], [50, 1], [60000, 1001], [60, 1]]

/** A record that converts nothing (wire1): the file played as the original, every frame at its own time, for a file
 * with no record given and no reference analysis known (the tab cannot judge a shot by itself yet). Its frame rate is
 * the video track's mean frame time over all its blocks (a block's time is rounded to the track's ticks). */
export const plainOf = (x: Index, name: string): Rec => {
  const n = x.blocks.length
  let first = Infinity, last = -Infinity
  for (const b of x.blocks) {
    first = Math.min(first, b.time)
    last = Math.max(last, b.time)
  }
  const mean = n > 1 ? ((last - first) * x.scale) / (n - 1) / 1e9 : 1001 / 24000
  const off = ([p, q]: Fraction) => Math.abs(q / p / mean - 1)
  const near = RATES.reduce((x, y) => (off(y) < off(x) ? y : x))
  const fpsIn: Fraction = off(near) < 0.005 ? near : [Math.round(1000 / mean), 1000]
  return {
    kind: 'cadence-record', version: 2, made: { by: 'tab', commit: '', run: '' },
    media: { name, first: 0, frames: n, size: [x.height, x.width] },
    fpsIn, fpsOut: reduced([fpsIn[0] * 5, fpsIn[1] * 2]), shots: [],
  }
}
