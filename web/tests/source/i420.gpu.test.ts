/// <reference types="node" />
import type { Page } from 'playwright'

import { execFileSync } from 'node:child_process'
import { existsSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterAll, beforeAll, expect, it } from 'vite-plus/test'

import { call, onBoth, openHarness, writeResult } from '../rig.ts'

let page: Page, close: () => Promise<void>
beforeAll(async () => { ({ page, close } = await openHarness()) })
afterAll(async () => close?.())

// On WebKit a fresh module could give a different first picture from a warmed one.
// Compare every plane before and after a seek, including the first decode.
const decoder = process.env.CADENCE_DECODER
it.skipIf(!decoder)('matches FFmpeg from the first AVC picture in a fresh portable decoder', async () => {
  const clip = execFileSync('ffmpeg', [
    '-v', 'error', '-nostdin', '-filter_threads', '1', '-f', 'lavfi', '-i', 'testsrc2=s=1920x1080:r=24000/1001,noise=alls=9:allf=t+u:all_seed=19',
    '-frames:v', '6', '-threads', '1', '-c:v', 'libx264', '-preset', 'veryfast', '-x264-params', 'qp=21:8x8dct=0:ref=3',
    '-movflags', 'empty_moov+default_base_moof+frag_keyframe', '-f', 'mp4', '-',
  ], { maxBuffer: 16 << 20 })
  const hashes = execFileSync('ffmpeg', [
    '-v', 'error', '-nostdin', '-threads', '1', '-i', 'pipe:0', '-fps_mode', 'passthrough', '-pix_fmt', 'yuv420p', '-f', 'framehash', '-hash', 'sha256', '-',
  ], { input: clip }).toString().trim().split('\n').filter((s) => !s.startsWith('#')).map((s, n) => [n, s.split(',').at(-1)!.trim()])
  expect(hashes).toHaveLength(6)
  const decoderUrl = new URL('/fresh-decoder.wasm', page.url()).href
  await page.route(decoderUrl, (route) => route.fulfill({ path: decoder!, contentType: 'application/wasm' }))
  const got = await call(page, 'lastPictures', [clip.toString('base64'), undefined, { decoderUrl }])
  expect(got.all).toEqual(hashes)
  expect(got.tail).toEqual(hashes.slice(-4))
})

// SHA-256 of packed I420, episode.COLOUR's rgb48le with a fourth channel of 65535 and both precisions of luma.
const samples = JSON.parse(readFileSync(join(import.meta.dirname, '../golden/i420.json'), 'utf8')) as [string, number, string, string, string, string][]

onBoth('native colour', (power) => {
  it.for([
    [8, 1920, 1080], [10, 1920, 1080], [8, 853, 479], [10, 2417, 1371],
  ] as const)('makes the same small picture and luma directly from checked planes, %j', async ([depth, width, height]) => {
    const got = await call(page, 'compareCutInput', [power, depth, { width, height }])
    expect(got.errors).toEqual([])
    expect(got.direct).toEqual(got.full)
    expect(got.original).toBe(got.full.small)
  })

  const pattern = async (depth: 8 | 10) => {
    const r = await call(page, 'planeSamples', [power, undefined, 0, 1, depth])
    writeResult(`i420-${depth}-bit-${power}.json`, r)
    expect(r.uncaptured).toEqual([])
    expect(r.comparison!.fused).toEqual(r.comparison!.separate)
    expect(r.comparison!.fused.wrong).toBe(0)
    expect(r.comparison!.linkErrors).toEqual({ separate: 0, fused: 0 })
    expect(r.comparison!.linkHashes.fused).toBe(r.comparison!.linkHashes.reference)
    expect(r.comparison!.linkHashes.fused).toBe(r.comparison!.linkHashes.separate)
    expect(r.comparison!.luma).toBe(r.comparison!.linkHashes.reference)
    expect(r.comparison!.other).not.toBe(r.comparison!.fused.rgb)
    expect(r.comparison!.kept).toBe(r.comparison!.fused.rgb)
    expect(r.comparison!.colour).toBe(r.comparison!.fused.rgb)
    return r
  }
  it('keeps all ten bits through the reference colour filter', async () => {
    const r = await pattern(10)
    expect(r.frames).toEqual([[0, '3f1f397fd86c0a75576f891b620e9dbe18d16d3d923e960dd4cf1c5c28f9086b', 'a734bcda28a3ede1468c08ec3808c1b4ad5bdd7fd02b6ea684efbe91d7bda0ab']])
  })
  it('reproduces the reference throughout a 1080p pattern, including the first and last rows', async () => {
    const r = await pattern(8)
    expect(r.frames).toEqual([[0, '6c154f159163f186017f3d80699a2de5e143b85d0bd2a83c7c5e5fda5307f65d', 'f6fee6aca3c2b1786d9cbc041d3555568ead1249af600dc870ef605e5d83448e']])
  })
  for (const tag of new Set(samples.map(([file]) => file))) {
    const file = `${tag}.mkv`
    const want = samples.filter(([t]) => t === tag).map(([, ...row]) => row)
    it.skipIf(!process.env.CADENCE_GOLDEN || !existsSync(join(process.env.CADENCE_GOLDEN, file)))(`${file} supplies the reference's planes and RGB values`, async () => {
      const r = await call(page, 'planeSamples', [power, file, want[0]![0], want.length])
      writeResult(`i420-${tag}-${power}.json`, r)
      expect(r.uncaptured).toEqual([])
      expect(r.frames).toEqual(want)
      expect(r.linked).toEqual(want.map((row) => row[4]))
    })
  }
})
