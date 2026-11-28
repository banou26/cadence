/** The viewer's own file (play1): a Matroska file demuxed in the tab into what the frame source takes (`Feed`): the
 * video track's units in decode order, each with the frame it shows and its key flag, and each unit's bytes on request.
 * HEVC is handed on as an Annex B stream, as ffmpeg's hevc_mp4toannexb writes it (the parameter sets of the track before
 * the first IRAP unit of a packet, a 4 byte start code before every unit): the stream the frame source was proven on
 * (`tools/clip.py episode`), equal to it byte for byte on the reference episode (tests/play/mkv.test.ts). H.264 is
 * handed on as it is stored, with its avcC as the decoder's description (not measured in this slice). */

import type { Feed, Unit } from '../source/decode.ts'
import type { Fraction } from '../record/timeline.ts'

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

/** Reads ahead in blocks, so that many small reads in order cost few. */
const cached = (b: Bytes, block = 16 << 20) => {
  let start = 0, bytes: Uint8Array = new Uint8Array(0)
  return async (offset: number, length: number) => {
    if (offset < start || offset + length > start + bytes.length) {
      start = offset
      bytes = await b.read(offset, Math.min(b.size - offset, Math.max(length, block)))
    }
    return bytes.subarray(offset - start, offset - start + length)
  }
}

const ID = {
  segment: 0x18538067, cluster: 0x1f43b675, tracks: 0x1654ae6b, trackEntry: 0xae, trackNumber: 0xd7, trackType: 0x83,
  codecId: 0x86, codecPrivate: 0x63a2, info: 0x1549a966, timecodeScale: 0x2ad7b1, timecode: 0xe7, simpleBlock: 0xa3,
  blockGroup: 0xa0, block: 0xa1, referenceBlock: 0xfb, video: 0xe0, pixelWidth: 0xb0, pixelHeight: 0xba,
}
const MASTERS = new Set([ID.segment, ID.cluster, ID.tracks, ID.trackEntry, ID.info, ID.blockGroup, ID.video])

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

/** Where each block of the video track lies, and the track's codec. */
export type Index = {
  codec: string
  priv: Uint8Array
  width: number
  height: number
  blocks: { offset: number, size: number, time: number, key: boolean }[]
  scale: number
}

/** The file read once in order, element headers only (and the payloads of the few small elements needed). */
export const indexOf = async (b: Bytes, progress?: (done: number) => void): Promise<Index> => {
  const read = cached(b)
  const tracks: { number: number, type: number, codec: string, priv: Uint8Array, width: number, height: number }[] = []
  const blocks: Index['blocks'] = []
  let scale = 1_000_000, cluster = 0, video = -1
  let track: (typeof tracks)[number] | undefined
  // a block group's block is key unless the group holds a ReferenceBlock
  let group: { offset: number, size: number, time: number, key: boolean } | undefined
  const block = async (at: number, size: number, simple: boolean) => {
    const h = await read(at, Math.min(size, 16))
    const t = vint(h, 0)
    if (video < 0) video = tracks.find((x) => x.type === 1)?.number ?? -2
    if (t.v !== video) return undefined
    const rel = (h[t.len]! << 24 >> 16) | h[t.len + 1]!
    const flags = h[t.len + 2]!
    if (flags & 0x06) throw new Error('mkv: laced video blocks are not read')
    const head = t.len + 3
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
      } else if (size.v <= 1 << 20 && [ID.timecode, ID.timecodeScale, ID.trackNumber, ID.trackType, ID.codecId, ID.codecPrivate, ID.pixelWidth, ID.pixelHeight].includes(id.v)) {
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
        }
      }
      at = end
    }
  }
  await walk(0, b.size, 0)
  const v = tracks.find((x) => x.type === 1)
  if (!v) throw new Error('mkv: no video track')
  progress?.(1)
  return { codec: v.codec, priv: v.priv, width: v.width, height: v.height, blocks, scale }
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

/** What a Matroska file gives the frame source: its video track's units (the frame each shows: its time at the
 * record's rate, rounded) and their bytes. */
export const feedOfMkv = async (b: Bytes, fpsIn: Fraction, accel: HardwareAcceleration, progress?: (done: number) => void): Promise<Feed & { index: Index }> => {
  const index = await indexOf(b, progress)
  const units: Unit[] = index.blocks.map((x) => ({ n: Math.round((x.time * index.scale * fpsIn[0]) / (fpsIn[1] * 1e9)), key: x.key }))
  const read = cached(b, 8 << 20)
  if (index.codec === 'V_MPEGH/ISO/HEVC') {
    const h = hvcc(index.priv)
    return {
      index, units,
      config: { codec: h.codec, hardwareAcceleration: accel, codedWidth: index.width, codedHeight: index.height },
      data: async (i) => annexB(await read(index.blocks[i]!.offset, index.blocks[i]!.size), h.extra, h.lengthSize),
    }
  }
  if (index.codec === 'V_MPEG4/ISO/AVC') {
    const p = index.priv
    const codec = `avc1.${[p[1]!, p[2]!, p[3]!].map((x) => x.toString(16).padStart(2, '0')).join('')}`
    return {
      index, units,
      config: { codec, description: p, hardwareAcceleration: accel, codedWidth: index.width, codedHeight: index.height },
      data: async (i) => (await read(index.blocks[i]!.offset, index.blocks[i]!.size)).slice(),
    }
  }
  throw new Error(`mkv: the video track is ${index.codec}: only HEVC and H.264 are read`)
}
