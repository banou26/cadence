/** The clear video track in the fragmented MP4 that @banou/media-player appends to MediaSource.
 * A fragment can contain audio, several movie fragments and more than one run per track. */
import type { Sample } from './messages.js'
import { i420Layout, squarePixels } from '../source/size.ts'

type Box = { type: string, start: number, body: number, end: number }
type Defaults = { duration: number, size: number, flags: number }
export type VideoTrack = { id: number, timescale: number, config: VideoDecoderConfig, defaults: Defaults, lengthSize: number, depth?: 8 | 10 }
export type { Sample } from './messages.js'

const fail = (why: string): never => { throw new Error(`Cadence cannot use this stream. ${why}`) }
const text = (v: DataView, i: number) => String.fromCharCode(v.getUint8(i), v.getUint8(i + 1), v.getUint8(i + 2), v.getUint8(i + 3))

/** WebCodecs' name for an HEVC configuration (hvcC): its profile, tier, level and constraints. */
export const hevcCodec = (p: Uint8Array) => {
  const space = ['', 'A', 'B', 'C'][p[1]! >> 6]!
  const tier = (p[1]! >> 5) & 1 ? 'H' : 'L'
  const profile = p[1]! & 0x1f
  let compat = 0
  for (let i = 0; i < 32; i++) if (p[2 + (i >> 3)]! & (0x80 >> (i & 7))) compat |= 1 << i
  const constraints = Array.from(p.subarray(6, 12))
  while (constraints.length > 1 && constraints.at(-1) === 0) constraints.pop()
  return `hev1.${space}${profile}.${(compat >>> 0).toString(16).toUpperCase()}.${tier}${p[12]!}.${constraints.map((c) => c.toString(16).toUpperCase()).join('.')}`
}
/** WebCodecs' name for an AVC configuration (avcC). */
export const avcCodec = (p: Uint8Array) => {
  if (p.length < 4 || p[0] !== 1) fail('Incomplete or unknown AVC configuration.')
  return `avc1.${[p[1]!, p[2]!, p[3]!].map((x) => x.toString(16).padStart(2, '0')).join('')}`
}

const wide = (v: DataView, i: number) => {
  const n = Number(v.getBigUint64(i))
  if (!Number.isSafeInteger(n)) fail('Invalid MP4 offset or time.')
  return n
}
const need = (b: Box, bytes: number) => {
  if (b.body + bytes > b.end) fail(`Incomplete ${b.type} box.`)
}

/** List the complete immediate MP4 boxes inside a file or container, in byte order. */
export const boxes = (v: DataView, parent?: Box, skip = 0) => {
  const end = parent?.end ?? v.byteLength
  const out: Box[] = []
  for (let start = (parent?.body ?? 0) + skip; start < end;) {
    if (end - start < 8) fail('Incomplete MP4 header.')
    const size = v.getUint32(start)
    const body = start + (size === 1 ? 16 : 8)
    if (body > end) fail('Incomplete MP4 size.')
    const last = size === 0 ? end : start + (size === 1 ? wide(v, start + 8) : size)
    if (last < body || last > end) fail('Invalid MP4 box length.')
    if (out.length >= 4096) fail('Too many MP4 boxes.')
    out.push({ type: text(v, start + 4), start, body, end: last })
    start = last
  }
  return out
}

const one = (list: Box[], type: string) => {
  const found = list.filter((b) => b.type === type)
  if (found.length !== 1) fail(`Expected one ${type} box.`)
  return found[0]!
}
const child = (v: DataView, parent: Box, type: string) => one(boxes(v, parent), type)
const version = (v: DataView, b: Box) => {
  need(b, 4)
  const n = v.getUint8(b.body)
  if (n > 1) fail(`Unsupported ${b.type} version.`)
  return n
}
const timedField = (v: DataView, b: Box) => {
  const at = version(v, b) ? 20 : 12
  need(b, at + 4)
  return v.getUint32(b.body + at)
}

// Pixel aspect applies to presentation only. A rotated or cropped track needs a different pixel mapping.
const checkDisplay = (v: DataView, header: Box, details: Box[], width: number, height: number) => {
  const matrix = version(v, header) ? 52 : 40
  need(header, matrix + 44)
  const expected = [65536, 0, 0, 0, 65536, 0, 0, 0, 1 << 30]
  if (expected.some((n, i) => v.getUint32(header.body + matrix + 4 * i) !== n)) fail('Unsupported video display transform.')
  const dw = v.getUint32(header.body + matrix + 36) / 65536
  const dh = v.getUint32(header.body + matrix + 40) / 65536
  let aspect: number | undefined
  let matrix601 = false
  for (const b of details) {
    if (b.type === 'pasp') {
      need(b, 8)
      const w = v.getUint32(b.body), h = v.getUint32(b.body + 4)
      if (!w || !h || aspect !== undefined) fail('Invalid video pixel aspect ratio.')
      aspect = w / h
    } else if (b.type === 'colr') {
      need(b, 10)
      const kind = text(v, b.body)
      if (kind === 'nclx') {
        need(b, 11)
        if (v.getUint8(b.body + 10) & 128) fail('Full range colour is unsupported.')
      } else if (kind !== 'nclc') fail('Unsupported video colour profile.')
      for (const offset of [4, 6, 8]) {
        const code = v.getUint16(b.body + offset)
        if (![1, 2, 5, 6].includes(code)) fail('Live conversion requires SDR BT.709 or BT.601 colour.')
        if (offset === 8 && (code === 5 || code === 6)) matrix601 = true
      }
    } else if (['clap', 'sinf', 'dvcC', 'dvvC', 'mdcv', 'clli'].includes(b.type)) {
      fail(`Unsupported ${b.type} video metadata.`)
    }
  }
  if (!dw || !dh) fail('Invalid video display dimensions.')
  // Some muxers store the unadjusted sample size in tkhd even with a non-square pasp.
  const display = aspect === undefined ? dw * height / dh : width * aspect
  if (display < 0.5 || display > 65535 || (aspect !== undefined && (dw !== width || dh !== height) &&
    Math.abs(display - dw * height / dh) > 1)) fail('Inconsistent video display dimensions.')
  return {
    ...squarePixels(width, height, display / height),
    ...(matrix601 && { colorSpace: { matrix: 'smpte170m' as const, fullRange: false } }),
  }
}

/** Read the decoder configuration and sample defaults without retaining the player's init segment. */
export const videoTrack = (init: ArrayBuffer): VideoTrack => {
  const v = new DataView(init)
  const movie = boxes(v, one(boxes(v), 'moov'))
  const tracks = movie.filter((b) => {
    if (b.type !== 'trak') return false
    const handler = child(v, child(v, b, 'mdia'), 'hdlr')
    need(handler, 12)
    return text(v, handler.body + 8) === 'vide'
  })
  const track = one(tracks, 'trak')
  const display = child(v, track, 'tkhd')
  const id = timedField(v, display)
  const media = child(v, track, 'mdia')
  const timescale = timedField(v, child(v, media, 'mdhd'))
  if (!id || timescale < 1000 || boxes(v, track).some((b) => b.type === 'edts')) fail('Unsupported track timeline.')
  const table = child(v, child(v, media, 'minf'), 'stbl')
  const stsd = child(v, table, 'stsd')
  need(stsd, 8)
  if (v.getUint32(stsd.body + 4) !== 1) fail('Expected a single video format.')
  const entries = boxes(v, stsd, 8)
  if (entries.length !== 1) fail('Expected one video entry.')
  const [entry] = entries
  if (!entry || !['avc1', 'hvc1', 'hev1'].includes(entry.type)) return fail('Live conversion requires H.264 or HEVC video.')
  need(entry, 78)
  const codedWidth = v.getUint16(entry.body + 24), codedHeight = v.getUint16(entry.body + 26)
  const details = boxes(v, entry, 78)
  const hevc = entry.type !== 'avc1'
  const header = one(details, hevc ? 'hvcC' : 'avcC')
  need(header, hevc ? 23 : 7)
  const description = new Uint8Array(init.slice(header.body, header.end))
  const depth = hevc ? (description[17]! & 7) + 8 : 8
  if ((depth !== 8 && depth !== 10) || (hevc && (description[0] !== 1 || (description[16]! & 3) !== 1 ||
    (description[18]! & 7) + 8 !== depth))) return fail('Expected 8 or 10 bit 4:2:0 video.')
  const codec = hevc ? hevcCodec(description) : avcCodec(description)
  try { i420Layout({ width: codedWidth, height: codedHeight }, depth) } catch (e) { return fail((e as Error).message) }
  const config = { codec, description, hardwareAcceleration: 'prefer-software', codedWidth, codedHeight,
    ...checkDisplay(v, display, details, codedWidth, codedHeight) } as const
  const lengthSize = (description[hevc ? 21 : 4]! & 3) + 1
  const trex = one(boxes(v, one(movie, 'mvex')).filter((b) => {
    if (b.type !== 'trex') return false
    need(b, 24)
    return v.getUint32(b.body + 4) === id
  }), 'trex')
  if (v.getUint32(trex.body + 8) !== 1) fail('Unknown sample description.')
  const defaults = { duration: v.getUint32(trex.body + 12), size: v.getUint32(trex.body + 16), flags: v.getUint32(trex.body + 20) }
  return { id, timescale, config, defaults, lengthSize, depth }
}

// The muxer's sync bit alone does not establish random access. A clean random access picture in HEVC
// can have leading pictures that depend on the previous group.
const access = (bytes: Uint8Array, lengthSize: number, hevc: boolean) => {
  for (let i = 0; i + lengthSize < bytes.length;) {
    let size = 0
    for (let k = 0; k < lengthSize; k++) size = 256 * size + bytes[i++]!
    if (!size || i + size > bytes.length) fail('Incomplete video access unit.')
    if (hevc) {
      const type = (bytes[i]! >> 1) & 63
      if (type === 19 || type === 20) return 'closed'
      if (type === 21) return 'open'
    } else if ((bytes[i]! & 31) === 5) return 'closed'
    i += size
  }
  return undefined
}

const cursor = (v: DataView, b: Box, at: number) => () => {
  need(b, at + 4)
  at += 4
  return v.getUint32(b.body + at - 4)
}

// Group eviction must free every byte. Leading pictures at an open HEVC key can be dropped separately after a seek.
const copyPayloads = (data: ArrayBuffer, packets: Sample[], mayDropLeading: boolean) => {
  let separate = mayDropLeading
  for (let i = 0; i < packets.length;) {
    const first = packets[i]!
    if (first.key) separate = mayDropLeading && !!first.open
    const start = first.data.byteOffset
    let end = start + first.data.byteLength, j = i + 1
    while (!separate && j < packets.length && !packets[j]!.key && packets[j]!.data.byteOffset === end) {
      end += packets[j++]!.data.byteLength
    }
    const bytes = data.slice(start, end)
    for (; i < j; i++) {
      const packet = packets[i]!
      packet.data = new Uint8Array(bytes, packet.data.byteOffset - start, packet.data.byteLength)
    }
  }
}

/** The selected track's samples in decode order. Their presentation times are on the video element's clock,
 * in seconds, after applying the SourceBuffer timestamp offset. No audio or container bytes are retained.
 * Keep starting true until a group has established the run's timeline. */
export const videoSamples = (track: VideoTrack, data: ArrayBuffer, pts: number, starting = true): Sample[] => {
  if (!Number.isFinite(pts)) fail('Invalid playback offset.')
  const v = new DataView(data)
  const top = boxes(v)
  const result: Sample[] = []
  const payloads = top.filter((b) => b.type === 'mdat')
  const hevc = !track.config.codec.startsWith('avc1.')
  let remaining = data.byteLength
  for (const moof of top) {
    if (moof.type !== 'moof') continue
    for (const traf of boxes(v, moof)) {
      if (traf.type !== 'traf') continue
      const children = boxes(v, traf)
      const header = cursor(v, one(children, 'tfhd'), 0)
      const flags = header() & 0xffffff
      if (header() !== track.id) continue
      if (children.some((b) => b.type === 'senc')) fail('Encrypted video cannot be converted.')
      const base = flags & 1 ? header() * 2 ** 32 + header() : moof.start
      if (flags & 2 && header() !== 1) fail('Video format changed.')
      const duration = flags & 8 ? header() : track.defaults.duration
      const size = flags & 16 ? header() : track.defaults.size
      const defaults = flags & 32 ? header() : track.defaults.flags
      const time = one(children, 'tfdt')
      const long = version(v, time)
      need(time, long ? 12 : 8)
      let dts = long ? wide(v, time.body + 4) : v.getUint32(time.body + 4)
      let offset = base
      for (const run of children) {
        if (run.type !== 'trun') continue
        const signed = version(v, run) === 1
        const take = cursor(v, run, 0)
        const mask = take() & 0xffffff
        const count = take()
        if (count + result.length > 4096) fail('Too many frames in a single append.')
        if (mask & 1) offset = base + (take() | 0)
        const first = mask & 4 ? take() : defaults
        if (!count) continue
        // Positive sample sizes advance contiguously. Reaching another payload would cross its header.
        const payload = payloads.find((b) => offset >= b.body && offset < b.end)
        for (let i = 0; i < count; i++) {
          const step = mask & 0x100 ? take() : duration
          const bytes = mask & 0x200 ? take() : size
          const f = mask & 0x400 ? take() : i === 0 ? first : defaults
          const shift = mask & 0x800 ? take() : 0
          const stamp = dts + (signed ? shift | 0 : shift)
          if (!step || !bytes || bytes > remaining || !Number.isSafeInteger(stamp) || !payload || offset + bytes > payload.end) {
            fail('Incomplete video sample.')
          }
          const sample = new Uint8Array(data, offset, bytes)
          const point = f & 0x10000 ? undefined : access(sample, track.lengthSize, hevc)
          const packet: Sample = { time: pts + stamp / track.timescale, key: !!point, data: sample }
          if (point === 'open') packet.open = true
          result.push(packet)
          offset += bytes
          remaining -= bytes
          dts += step
        }
      }
    }
  }
  copyPayloads(data, result, hevc && starting)
  return result
}
