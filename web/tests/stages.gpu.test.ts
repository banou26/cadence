import type { Page } from 'playwright'
import type { Posted } from '../harness/stages.ts'

import { spawn } from 'node:child_process'
import { existsSync } from 'node:fs'
import { resolve } from 'node:path'
import { afterAll, beforeAll, expect, it } from 'vite-plus/test'
import { firstDifference, stagesOf } from '../tools/stages-compare.ts'
import { call, openHarness, writeResult } from './rig.ts'

// (pin1, step 0) The stage tap (src/stages.ts) on the worker's own session, in the page, over a clip made here with no
// media: a still shot, a pan, a still shot (as tests/stream/clip.py makes its shots: block noise of three sizes, a
// bright bar and a dark band, each shot its own picture). With the tap on the same clip twice gives every stage the
// same words on one card, but the diagnostic `tracks.asked` (pin1-1, the repair: the tracks' calls as the card was asked
// them, grouped by its measured time, src/link/card.ts quickReadings); with it off nothing is posted and the decisions, shares and plans are the tap's. Default
// against low-power is written to results/stages-adapters.json stage by stage, NOT asserted: the cards differ today.

const W = 1920, H = 1080, WIDE = 2304
const SHOTS: [count: number, step: number][] = [[24, 0], [48, 6], [24, 0]]
const PAN = 48
/** The stages that are a diagnostic, not a function of the shot (src/stages.ts tapTrackOps). */
const DIAGNOSTIC = new Set(['tracks.asked'])

/** The stages in the order each first runs in a judged pan (each must be there; a stage that runs only for some
 * shots, as noise.round2, tracks.refined or tracks.search, may come between). */
const ORDER = [
  'shot', 'cuts', 'planes', 'luma16', 'scout', 'seeds.fft', 'seeds.zoom', 'seeds.list', 'noise.round1', 'bounds',
  'pairs.pass', 'pairs.refine', 'noise', 'candidates', 'luma32', 'chains', 'rigid', 'tracks.votes', 'tracks.asked', 'tracks.measure',
  'tracks.solve.in', 'tracks.solve.out', 'tracks', 'secondary', 'plan', 'planes3', 'tau', 'shares', 'order', 'held',
  'decision',
]

const pictureOf = (seed: number, width = WIDE) => {
  let s = seed >>> 0
  const random = () => (s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 2 ** 32
  const image = new Float32Array(width * H)
  for (const [scale, contrast] of [[4, 25], [16, 33], [32, 42]] as const) {
    const bw = Math.ceil(width / scale), bh = Math.ceil(H / scale)
    const blocks = Float32Array.from({ length: bw * bh }, () => (2 * random() - 1) * contrast)
    for (let y = 0; y < H; y++) for (let x = 0; x < width; x++) image[y * width + x]! += blocks[Math.floor(y / scale) * bw + Math.floor(x / scale)]!
  }
  for (let y = 145; y < 540; y++) for (let x = 890; x < 1040; x++) image[y * width + x]! += 37
  for (let y = 664; y < 682; y++) for (let x = 0; x < width; x++) image[y * width + x]! -= 22
  const at = (x: number, y: number) => image[((y + H) % H) * width + ((x + width) % width)]!
  const luma = new Uint8Array(width * H)
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < width; x++) {
      const near = at(x, y - 1) + at(x, y + 1) + at(x - 1, y) + at(x + 1, y)
      luma[y * width + x] = Math.trunc(Math.min(235, Math.max(16, 123 + 0.5 * at(x, y) + 0.125 * near)))
    }
  }
  const chroma = new Uint8Array(2 * (W / 2) * (H / 2))
  chroma.fill(92 + Math.floor(random() * 62), 0, chroma.length / 2)
  chroma.fill(92 + Math.floor(random() * 62), chroma.length / 2)
  return { luma, chroma }
}

/** The clip as a fragmented MP4 (H.264, 24000/1001), base64. */
const clipOf = async (shots = SHOTS) => {
  const ffmpeg = spawn('ffmpeg', ['-v', 'error', '-nostdin', '-f', 'rawvideo', '-s', `${W}x${H}`, '-pix_fmt', 'yuv420p',
    '-framerate', '24000/1001', '-i', '-', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '18', '-g', '48', '-bf', '3',
    '-threads', '2', '-pix_fmt', 'yuv420p', '-color_range', 'tv', '-colorspace', 'bt709', '-color_primaries', 'bt709',
    '-color_trc', 'bt709', '-movflags', 'empty_moov+default_base_moof+frag_keyframe', '-f', 'mp4', '-'], { stdio: ['pipe', 'pipe', 'inherit'] })
  const chunks: Buffer[] = []
  ffmpeg.stdout.on('data', (c: Buffer) => chunks.push(c))
  const done = new Promise<number | null>((resolve) => ffmpeg.on('close', resolve))
  const frame = new Uint8Array(W * H * 3 / 2)
  for (const [k, [count, step]] of shots.entries()) {
    const width = Math.max(WIDE, 64 + (count - 1) * step + W)
    const { luma, chroma } = pictureOf(588 + k, width)
    for (let n = 0; n < count; n++) {
      const x = 64 + n * step
      for (let y = 0; y < H; y++) frame.set(luma.subarray(y * width + x, y * width + x + W), y * W)
      frame.set(chroma, W * H)
      if (!ffmpeg.stdin.write(frame)) await new Promise((resolve) => ffmpeg.stdin.once('drain', resolve))
    }
  }
  ffmpeg.stdin.end()
  if (await done !== 0) throw new Error('ffmpeg could not make the clip')
  return Buffer.concat(chunks).toString('base64')
}

/** The pan's stages: from its 'shot' (PAN frames) to the 'decision' after it. */
const panOf = (p: Posted) => {
  const from = p.stages.findIndex((s) => {
    if (s.stage !== 'shot') return false
    const shot = JSON.parse(s.text) as { count: number, piece?: unknown }
    return shot.count === PAN && !shot.piece
  })
  const to = p.stages.findIndex((s, i) => i > from && s.stage === 'decision')
  return from < 0 || to < 0 ? [] : p.stages.slice(from, to + 1)
}
const plainOf = (p: Posted) => ({ decisions: p.decisions, shots: p.shots })

let page: Page, close: () => Promise<void>, clip: string, on: Posted
let decoderUrl: string | undefined
beforeAll(async () => {
  clip = await clipOf()
  ;({ page, close } = await openHarness())
  if (process.env.CADENCE_ENGINE === 'webkit') {
    const path = process.env.CADENCE_DECODER ?? resolve(import.meta.dirname,
      '../../examples/media-player/node_modules/@banou/media-player/decoder/cadence-video.wasm')
    if (!existsSync(path)) throw new Error('Set CADENCE_DECODER or install the example player for the WebKit stage test.')
    decoderUrl = new URL('/cadence-test-decoder.wasm', page.url()).href
    await page.route(decoderUrl, (route) => route.fulfill({ path, contentType: 'application/wasm' }))
  }
}, 180_000)
afterAll(async () => { await close?.() })

it('with the tap on, the same clip twice gives every stage the same words (but the diagnostic), every stage of the list in its order', async () => {
  on = await call(page, 'stagesSession', [clip, SHOTS.length, { on: true, power: 'default' }, undefined, decoderUrl], 290_000)
  const again = await call(page, 'stagesSession', [clip, SHOTS.length, { on: true, power: 'default' }, undefined, decoderUrl], 290_000)
  writeResult('stages-run.json', { ms: [on.ms, again.ms], stages: on.stages.map(({ seq, stage, hash, text }) => ({ seq, stage, hash, bytes: text.length })), submits: on.submits })
  expect(on.originals).toEqual([])
  expect(again.originals).toEqual([])
  expect(on.shots.map((s) => s.reason)).toHaveLength(SHOTS.length)
  expect(on.stages[0]!.stage).toBe('adapter')
  expect(on.stages.map((s) => s.seq)).toEqual(on.stages.map((_, i) => i + 1))
  const kept = (p: Posted) => p.stages.filter((s) => !DIAGNOSTIC.has(s.stage)).map((s) => [s.stage, s.hash])
  expect(kept(again)).toEqual(kept(on))
  expect(on.stages.some((s) => s.stage === 'tracks.votes') && on.stages.some((s) => DIAGNOSTIC.has(s.stage))).toBe(true)
  const pan = panOf(on).map((s) => s.stage)
  const firsts = ORDER.map((name) => pan.indexOf(name))
  expect(ORDER.filter((_, i) => firsts[i]! < 0), 'stages missing from the pan').toEqual([])
  expect(firsts).toEqual([...firsts].sort((a, b) => a - b))
  expect(on.submits.some((s) => s.where === 'card') && on.submits.some((s) => s.where === 'evidence')).toBe(true)
  for (const s of on.submits) expect(Number.isFinite(s.ms) && s.ms >= 0 && s.kind.length > 0).toBe(true)
}, 600_000)

it('with the tap off, nothing is posted and the decisions, shares and plans are the tap\'s', async () => {
  const off = await call(page, 'stagesSession', [clip, SHOTS.length, null, undefined, decoderUrl], 290_000)
  expect(off.stages).toEqual([])
  expect(off.submits).toEqual([])
  expect(off.originals).toEqual([])
  expect(plainOf(off)).toEqual(plainOf(on))
  expect(on.shots.some((s) => s.converted), 'the pan is converted: the test reaches the frame checks').toBe(true)
}, 600_000)

it('reports default against low-power stage by stage, where the machine has two adapters', async () => {
  const { adapters } = await call(page, 'adapters', [])
  const infos = adapters.map((a) => ('info' in a ? JSON.stringify(a.info) : 'error'))
  if (infos[0] === infos[1]) {
    writeResult('stages-adapters.json', { two: false, adapters })
    return
  }
  const low = await call(page, 'stagesSession', [clip, SHOTS.length, { on: true, power: 'low-power' }, undefined, decoderUrl], 290_000)
  const keyed = (p: Posted) => stagesOf({ job: { id: 'clip' }, stages: p.stages })
  const lows = new Map(keyed(low).map((s) => [s.key, s]))
  const rows = keyed(on).map((s) => {
    const o = lows.get(s.key)
    return { stage: s.key, equal: o?.hash === s.hash, how: !o ? 'missing in low-power' : o.hash === s.hash ? '' : firstDifference(JSON.parse(s.text), JSON.parse(o.text)).text }
  })
  writeResult('stages-adapters.json', { two: true, adapters, default: plainOf(on), lowPower: plainOf(low), stages: rows, first: rows.find((r) => !r.equal) ?? null })
}, 600_000)

it('analyses a continuous 384-frame pan in pieces and leaves the next pan unchanged', async () => {
  const input = await clipOf([[24, 0], [384, 4], [48, 6], [24, 0]])
  const replay = (pieces: boolean) => call(page, 'stagesSession', [
    input, pieces ? 7 : 4, { on: true, power: 'default' }, 480_000, decoderUrl, pieces,
  ], 500_000)
  const off = await replay(false)
  const on = await replay(true)
  const events = (p: Posted) => p.stages.filter((s) => s.stage === 'joint' || s.stage === 'long').map((s) => JSON.parse(s.text) as unknown)
  writeResult('pan-in-pieces.json', { before: plainOf(off), after: plainOf(on), joins: events(on), ms: [off.ms, on.ms] })
  expect(off.originals).toEqual([])
  expect(on.originals).toEqual([])
  expect(off.shots[1]).toMatchObject({ reason: 'long shot', converted: false })
  const cores = on.shots.filter((s) => s.piece)
  expect(cores.map((s) => s.piece!.index)).toEqual([0, 1, 2, 3])
  expect(cores.every((s) => s.converted)).toBe(true)
  expect(cores[0]!.start).toBe(off.shots[1]!.start)
  for (let i = 1; i < cores.length; i++) expect(cores[i]!.start).toBe(cores[i - 1]!.end)
  expect(cores.at(-1)!.end).toBe(off.shots[1]!.end)
  expect(cores.reduce((sum, c) => sum + c.outputs, 0)).toBe(960)
  expect(events(on)).toMatchObject([
    { frame: 144, held: [] }, { frame: 264, held: [] }, { frame: 384, held: [] },
    { first: 24, last: 407, pieces: 4, moved: 4 },
  ])
  expect(on.shots.slice(-2)).toEqual(off.shots.slice(-2))
  expect(on.shots.at(-2)?.converted).toBe(true)
  const following = (p: Posted) => panOf(p).filter((s) => !DIAGNOSTIC.has(s.stage)).map((s) => [s.stage, s.hash])
  expect(following(off).length).toBeGreaterThan(20)
  expect(following(on)).toEqual(following(off))
}, 1_100_000)
