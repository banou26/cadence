/** A Matroska file demuxed into what the frame source takes (`Feed`), for the harness: the tests read whole episodes from
 * their files. The video track's units in decode order, each with the frame it shows and its key flag, and each unit's
 * bytes on request. HEVC is handed on as an Annex B stream, as ffmpeg's hevc_mp4toannexb writes it: the parameter sets of
 * the track before the first IRAP unit of a packet, a 4 byte start code before every unit. H.264 is handed on as it is
 * stored, with its avcC as the decoder's description. */

import type { Feed, Unit } from '../src/source/decode.ts'
import type { Fraction } from '../src/record/timeline.ts'

import { squarePixels } from '../src/source/size.ts'
import { avcCodec, hevcCodec } from '../src/stream/mp4.ts'

/** Bytes of a file, read where asked. */
export type Bytes = { size: number, read: (offset: number, length: number) => Promise<Uint8Array> }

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
}
const MASTERS = new Set([ID.segment, ID.cluster, ID.tracks, ID.trackEntry, ID.info, ID.blockGroup, ID.video])
const FIELDS = new Set([ID.timecode, ID.timecodeScale, ID.trackNumber, ID.trackType, ID.codecId, ID.codecPrivate, ID.pixelWidth,
  ID.pixelHeight, ID.displayWidth, ID.displayHeight])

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

/** Where each block of the video track lies, and the track's codec. A block's time is in ticks of `scale` ns. */
export type Index = {
  codec: string
  priv: Uint8Array
  width: number
  height: number
  aspect?: number
  blocks: { offset: number, size: number, time: number, key: boolean }[]
  scale: number
}

/** The file read once in order, element headers only (and the payloads of the few small elements needed). */
const indexOf = async (b: Bytes): Promise<Index> => {
  const read = cached(b)
  type Track = { number: number, type: number, codec: string, priv: Uint8Array, width: number, height: number, displayWidth?: number, displayHeight?: number }
  const tracks: Track[] = []
  const blocks: Index['blocks'] = []
  let scale = 1_000_000, cluster = 0
  let track: Track | undefined
  // a block group's block is key unless the group holds a ReferenceBlock
  let group: Index['blocks'][number] | undefined
  const block = async (at: number, size: number, simple: boolean) => {
    const h = await read(at, Math.min(size, 16))
    const t = vint(h, 0)
    const flags = h[t.len + 2]!, head = t.len + 3
    if (t.v !== tracks.find((x) => x.type === 1)?.number) return undefined
    if (flags & 0x06) throw new Error('mkv: laced video blocks are not read')
    const rel = (h[t.len]! << 24 >> 16) | h[t.len + 1]!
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
      if (MASTERS.has(id.v)) {
        if (id.v === ID.trackEntry) track = { number: 0, type: 0, codec: '', priv: new Uint8Array(0), width: 0, height: 0 }
        if (id.v === ID.blockGroup) group = undefined
        await walk(body, end, id.v)
        if (id.v === ID.trackEntry && track) tracks.push(track)
        if (id.v === ID.blockGroup && group) blocks.push(group)
      } else if (id.v === ID.simpleBlock && parent === ID.cluster) {
        const x = await block(body, size.v, true)
        if (x) blocks.push(x)
      } else if (id.v === ID.block && parent === ID.blockGroup) {
        group = await block(body, size.v, false)
      } else if (id.v === ID.referenceBlock && parent === ID.blockGroup) {
        if (group) group.key = false
      } else if (size.v <= 1 << 20 && FIELDS.has(id.v)) {
        const p = (await read(body, size.v)).slice()
        if (id.v === ID.timecode && parent === ID.cluster) cluster = uint(p)
        if (id.v === ID.timecodeScale) scale = uint(p)
        if (track && parent === ID.trackEntry) {
          if (id.v === ID.trackNumber) track.number = uint(p)
          if (id.v === ID.trackType) track.type = uint(p)
          if (id.v === ID.codecId) track.codec = new TextDecoder().decode(p).replace(/\0+$/, '')
          if (id.v === ID.codecPrivate) track.priv = p
        }
        if (track && parent === ID.video) {
          if (id.v === ID.pixelWidth) track.width = uint(p)
          if (id.v === ID.pixelHeight) track.height = uint(p)
          if (id.v === ID.displayWidth) track.displayWidth = uint(p)
          if (id.v === ID.displayHeight) track.displayHeight = uint(p)
        }
      }
      at = end
    }
  }
  await walk(0, b.size, 0)
  const v = tracks.find((x) => x.type === 1)
  if (!v) throw new Error('mkv: no video track')
  const aspect = (v.displayWidth ?? v.width) / (v.displayHeight ?? v.height)
  return { codec: v.codec, priv: v.priv, width: v.width, height: v.height, ...(aspect !== v.width / v.height && { aspect }), blocks, scale }
}

/** hvcC's parameter set units as Annex B, and its NAL length size. */
const hvcc = (p: Uint8Array) => {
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
  return { extra: Uint8Array.from(out), lengthSize }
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

/** What a Matroska file gives the frame source: its video track's units (the frame each shows: its time at the
 * record's rate, rounded) and their bytes. */
export const feedOfMkv = async (b: Bytes, fpsIn: Fraction, accel: HardwareAcceleration): Promise<Feed & { index: Index }> => {
  const index = await indexOf(b)
  const units: Unit[] = index.blocks.map((x) => ({ n: Math.round((x.time * index.scale * fpsIn[0]) / (fpsIn[1] * 1e9)), key: x.key }))
  const read = cached(b, 8 << 20)
  const dimensions = { codedWidth: index.width, codedHeight: index.height,
    ...(index.aspect !== undefined && squarePixels(index.width, index.height, index.aspect)) }
  if (index.codec === 'V_MPEGH/ISO/HEVC') {
    const h = hvcc(index.priv)
    return {
      index, units,
      config: { codec: hevcCodec(index.priv), hardwareAcceleration: accel, ...dimensions },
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
