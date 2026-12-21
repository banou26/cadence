/// <reference types="node" />
import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { chmodSync, linkSync, mkdirSync, mkdtempSync, rmSync } from 'node:fs'
import { basename, join, resolve } from 'node:path'

type Packet = { pts_time: string, duration_time?: string, flags: string, data_hash: string }
type Probe = {
  packets: Packet[]
  streams: { tags?: { DURATION?: string } }[]
  format: { duration: string, nb_streams: number, tags: Record<string, string> }
}
const ms = (packet: Packet) => Math.round(1000 * Number(packet.pts_time))
const key = (packet: Packet) => packet.flags.includes('K')
const probe = (path: string, interval: string) => JSON.parse(execFileSync('ffprobe', [
  '-v', 'error', '-select_streams', 'v:0', '-read_intervals', interval, '-show_packets', '-show_data_hash', 'sha256',
  '-show_entries', 'packet=pts_time,duration_time,flags,data_hash:stream_tags=DURATION:format=duration,nb_streams:format_tags',
  '-of', 'json', path,
], { encoding: 'utf8', maxBuffer: 4 << 20, timeout: 30_000 })) as Probe

const limit = 30_000

/** Resolve a millisecond of packet rounding against the Matroska video track's own end. */
export const videoEnd = (packetEnd: number, duration?: string) => {
  const match = duration?.match(/^(\d+):([0-5]\d):([0-5]\d(?:\.\d+)?)$/)
  if (!match) return packetEnd
  const end = Math.round((Number(match[1]) * 3600 + Number(match[2]) * 60 + Number(match[3])) * 1000)
  return Math.abs(end - packetEnd) <= 1 ? end : packetEnd
}

// With no following key, prove that the probe reached the end and that at least
// one group was left out. Reordered video can end before the soundtrack.
const tailOf = (path: string, from: number, until: number, { packets, streams, format }: Probe) => {
  assert(Number(format.duration) * 1000 <= until, 'Need a key frame after the scene')
  const [opening] = probe(path, '%+#1').packets
  assert(opening && ms(opening) < from, 'Refusing to save the whole video')
  const last = packets.reduce((a, b) => ms(a) > ms(b) ? a : b)
  assert(Number(last.duration_time) > 0, 'Missing duration of the last video frame')
  return videoEnd(ms(last) + Math.round(Number(last.duration_time) * 1000), streams[0]?.tags?.DURATION)
}

/** Verify the release name, source interval and compressed pictures without depending on the muxer's random ID. */
const fingerprint = (title: string, from: number, to: number, packets: Packet[], offset: number) => {
  const hash = createHash('sha256').update(JSON.stringify([title, from, to]))
  for (const p of packets) {
    assert.match(p.data_hash, /^SHA256:[a-f0-9]{64}$/)
    hash.update(`${ms(p) - offset} ${p.data_hash}\n`)
  }
  return hash.digest('hex')
}

/** Read and validate the source name and time range embedded in a private scene. */
export const readScene = (path: string) => {
  const { packets, format } = probe(resolve(path), '%31')
  assert(format.nb_streams === 1 && packets?.length, 'Expected a single video track')
  const { title, CADENCE_CASE: id, CADENCE_FROM_MS, CADENCE_TO_MS } = format.tags
  const from = Number(CADENCE_FROM_MS), to = Number(CADENCE_TO_MS)
  assert(title && title === basename(title) && id && basename(path) === id + '.mkv', 'Missing or mismatched scene name')
  assert(from >= 0 && to > from && to - from <= limit && Math.abs(Number(format.duration) * 1000 - (to - from)) <= 2,
    'Invalid scene duration')
  assert(packets.length && key(packets[0]!) && ms(packets[0]!) === 0, 'Expected a key frame at zero')
  return { id, title, from, to, frames: packets.length, sha256: fingerprint(title, from, to, packets, 0) }
}

/** Copy the smallest complete keyframe groups around a shot, preserving the original video packets. */
export const saveScene = (directory: string, id: string, source: string, start: number, end: number) => {
  assert.match(id, /^[a-z0-9]+(?:-[a-z0-9]+)*$/)
  assert(start >= 0 && end > start && end - start < limit, 'Give the shot edges in milliseconds, under 30 seconds apart')
  const path = resolve(source)
  const until = start + limit + 1000
  const input = probe(path, `${Math.max(0, start - 1000) / 1000}%${until / 1000}`)
  const { packets } = input
  const first = packets.findLastIndex((p) => key(p) && ms(p) <= Math.max(0, start - 250))
  assert(first >= 0, 'Need a key frame before the scene')
  const from = ms(packets[first]!)
  // In an open group, pictures decoded after the key can be shown before it.
  // End before the first of those pictures, since they need the omitted key.
  let earliest = Infinity, boundary: number | undefined
  for (let i = packets.length - 1; i > first; i--) {
    const p = packets[i]!
    earliest = Math.min(earliest, ms(p))
    if (earliest < end + 250) break
    if (key(p)) boundary = earliest
  }
  const to = boundary ?? tailOf(path, from, until, input)
  assert(to >= end, 'Scene extends past the last video frame')
  assert(from >= 0 && to - from <= limit, 'Choose a shorter scene')
  const expected = packets.slice(first).filter((p) => ms(p) >= from && ms(p) < to)
  const title = basename(path)
  mkdirSync(directory, { recursive: true, mode: 0o700 })
  const temp = mkdtempSync(join(directory, '.capture-'))
  const file = join(temp, id + '.mkv')
  try {
    // A seek can include preroll. A fixed offset into a group can overshoot the next key.
    // Use the bitstream filter only to drop packets outside the probed millisecond interval.
    const seek = Math.max(0, from - 1000)
    const outside = `lt(pts*tb*1000,${from - 0.5})+gte(pts*tb*1000,${to - 0.5})`
    // Audio can fill the initial probe before the first picture. Without the
    // video reorder depth FFmpeg can shift B-frame timestamps during stream copy.
    execFileSync('ffmpeg', [
      '-v', 'error', '-nostdin', '-ss', String(seek / 1000), '-t', String((to - seek + 1000) / 1000),
      '-copyts', '-analyzeduration', '60000000', '-i', path,
      '-map', '0:v:0', '-c', 'copy', '-bsf:v', `noise=amount=0:drop='${outside}'`, '-output_ts_offset', String(-from / 1000),
      '-avoid_negative_ts', 'disabled', '-map_chapters', '-1', '-map_metadata', '-1', '-map_metadata:s', '-1',
      '-metadata', 'title=' + title, '-metadata', 'CADENCE_CASE=' + id,
      '-metadata', 'CADENCE_FROM_MS=' + from, '-metadata', 'CADENCE_TO_MS=' + to, file,
    ], { timeout: 30_000 })
    const actual = readScene(file)
    assert.deepEqual(actual, { id, title, from, to, frames: expected.length, sha256: fingerprint(title, from, to, expected, from) })
    chmodSync(file, 0o600)
    linkSync(file, join(directory, basename(file)))
    return actual
  } finally {
    rmSync(temp, { recursive: true, force: true })
  }
}

if (import.meta.main) {
  const [directory, id, source, start, end] = process.argv.slice(2)
  assert(directory && id && source && start && end, 'Usage: node tools/scene.ts DIRECTORY ID SOURCE START_MS END_MS')
  console.log(saveScene(directory, id, source, Number(start), Number(end)))
}
