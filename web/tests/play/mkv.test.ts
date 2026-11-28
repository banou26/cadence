/// <reference types="node" />
import { closeSync, existsSync, openSync, readFileSync, readSync, statSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vite-plus/test'

import type { Bytes } from '../../src/play/mkv.ts'

import { feedOfMkv } from '../../src/play/mkv.ts'

// The viewer's file demuxed in the tab against the stream the frame source was proven on: the reference episode's
// Matroska file ($CADENCE_VIDEO) against tools/clip.py's Annex B stream of it ($CADENCE_GOLDEN/clips/ep-all.es, made by
// ffmpeg's hevc_mp4toannexb, and its index of every unit's frame and key flag). Skipped without both.

const video = process.env.CADENCE_VIDEO
const clips = process.env.CADENCE_GOLDEN && join(process.env.CADENCE_GOLDEN, 'clips')
const have = !!video && !!clips && existsSync(video) && existsSync(join(clips, 'ep-all.es'))

const diskBytes = (path: string): Bytes => {
  const fd = openSync(path, 'r')
  return {
    size: statSync(path).size,
    read: async (offset, length) => {
      const out = new Uint8Array(length)
      let got = 0
      while (got < length) {
        const n = readSync(fd, out, got, length - got, offset + got)
        if (!n) break
        got += n
      }
      return out.subarray(0, got)
    },
  }
}

describe.skipIf(!have)('the viewer\'s Matroska file', () => {
  it('gives every unit of the reference episode, its frame, key flag and bytes, as ffmpeg\'s Annex B stream has them', async () => {
    const index = JSON.parse(readFileSync(join(clips!, 'ep-all.json'), 'utf8')) as { units: { offset: number, size: number, key: boolean, n: number }[] }
    const feed = await feedOfMkv(diskBytes(video!), [24000, 1001], 'prefer-hardware')
    // the file's own constraint flags (progressive, frame only: 0x90); the harness names the clip hev1.2.4.L120.B0
    expect(feed.config.codec).toBe('hev1.2.4.L120.90')
    expect(feed.units).toEqual(index.units.map((u) => ({ n: u.n, key: u.key })))
    const es = openSync(join(clips!, 'ep-all.es'), 'r')
    let differing = 0
    try {
      for (let i = 0; i < index.units.length; i++) {
        const u = index.units[i]!
        const want = Buffer.alloc(u.size)
        readSync(es, want, 0, u.size, u.offset)
        const got = new Uint8Array(await feed.data(i) as Uint8Array)
        if (got.length !== u.size || !want.equals(got)) differing++
      }
    } finally {
      closeSync(es)
    }
    expect(differing).toBe(0)
  }, 300_000)
})
