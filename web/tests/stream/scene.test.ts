/// <reference types="node" />
import { execFileSync, spawnSync } from 'node:child_process'
import { linkSync, mkdtempSync, readdirSync, rmSync, statSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { expect, it } from 'vite-plus/test'
import { append, frameOffset, intervalOf, windowOf } from '../../src/stream/window.ts'
import { readScene, saveScene, videoEnd } from '../../tools/scene.ts'
import { checkArchive, checkPan, checkPlayback, checkScenes, installedChecks, installedEngine, sceneDecision, sourceTimeline } from './scenes.ts'

it('accepts new Cadence workers after seeks only when they load the same asset', () => {
  const fast = '/assets/worker-abcd.js', reference = '/assets/reference-worker-efgh.js'
  const loaded = new Set([fast, reference, '/assets/worker-subtitles.js'])
  expect(installedEngine([fast, fast, fast], loaded)).toBe('fast')
  expect(installedEngine([reference, reference], loaded)).toBe('reference')
  for (const paths of [undefined, [], [fast, reference], ['/assets/worker-missing.js'], ['/assets/player.js']]) {
    expect(() => installedEngine(paths, loaded)).toThrow()
  }
})

it('can run the player alone without starting the size or private clip checks', () => {
  const args = ['app', 'live.mkv', 'chromium']
  expect(installedChecks(['--player', ...args])).toEqual({
    root: 'app', clip: 'live.mkv', engine: 'chromium', player: true, sizes: undefined, scenes: undefined,
  })
  expect(installedChecks(['app', 'live.mkv'])).toMatchObject({ engine: 'chromium', player: true, sizes: [], scenes: [] })
  expect(installedChecks([...args, 'pan'])).toMatchObject({ player: true, sizes: [], scenes: ['pan'] })
  expect(installedChecks(['--sizes', ...args, 'hd'])).toMatchObject({ player: false, sizes: ['hd'], scenes: undefined })
  expect(installedChecks(['--scenes', 'app', 'clips', 'webkit', 'pan'])).toMatchObject({
    player: false, clip: 'clips', engine: 'webkit', sizes: undefined, scenes: ['pan'],
  })
  expect(() => installedChecks(['--player', ...args, 'pan'])).toThrow(/case/)
  expect(() => installedChecks(['--unknown', ...args])).toThrow(/Unknown/)
})

it('keeps the source drawing times after a short clip is rebased to zero', () => {
  const track = { id: 1, timescale: 90000, config: { codec: 'avc1' }, defaults: { flags: 0, size: 0, duration: 0 }, lengthSize: 4 }
  const stamps = Array.from({ length: 120 }, (_, n) => 59 + Math.round(n * 1001 / 24))
  const sample = (time: number, i: number) => ({ time: time / 1000, key: !i, data: Uint8Array.of(i) })
  const full = windowOf(track, 0)
  append(full, stamps.map(sample), true)
  for (const first of [64, 65]) {
    const start = stamps[first]!
    const { from, zero } = sourceTimeline(start, stamps[0])!
    const clip = windowOf(track, from, zero)
    append(clip, stamps.slice(first).map((t, i) => sample(t - start, i)), true)
    expect(frameOffset(clip)).toBe(first)
    for (let k = 165; k < 298; k++) {
      const expected = intervalOf(full, k)!
      const actual = intervalOf(clip, k)!
      expect(actual.frame).toBe(expected.frame - first)
      expect(actual.from).toBeCloseTo(expected.from - start / 1000, 9)
      expect(actual.to).toBeCloseTo(expected.to - start / 1000, 9)
    }
  }
  expect(sourceTimeline(1000)).toBeUndefined()
  expect(sourceTimeline(59, 59)).toBeUndefined()
  expect(() => sourceTimeline(1, 2)).toThrow(/origin/)
})

it('checks the in-between as well as the total distance of the synthetic pan', () => {
  const pattern = (offset: number) => Array.from({ length: 800 * 18 }, (_, i) => ((i + offset) * 39) % 251)
  const first = pattern(0)
  checkPan([first, pattern(1), pattern(100)])
  expect(() => checkPan([first, pattern(1)])).toThrow()
  expect(() => checkPan([first, first, pattern(100)])).toThrow()
  expect(() => checkPan([first, pattern(1), pattern(99)])).toThrow()
  const blank = pattern(0).fill(0)
  expect(() => checkPan([blank, blank, blank])).toThrow()
})

it('notices an unregistered clip, a missing clip and a duplicate case without reading media', () => {
  checkArchive(['pan', 'credits'], ['credits.mkv', '.DS_Store', 'pan.mkv'])
  expect(() => checkArchive(['pan'], ['pan.mkv', 'missed.mkv'])).toThrow(/unregistered.*missed\.mkv/i)
  expect(() => checkArchive(['pan', 'lost'], ['pan.mkv'])).toThrow(/missing.*lost\.mkv/i)
  expect(() => checkArchive(['pan', 'pan'], ['pan.mkv'])).toThrow(/duplicate.*pan/i)
})

it('checks the inventory before a full replay and allows an explicit subset', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'cadence-scenes-'))
  const context = { newPage: async () => { throw new Error('opening a page') } }
  try {
    writeFileSync(join(dir, 'new-report.mkv'), '')
    await expect(checkScenes(context, '', dir, [])).rejects.toThrow(/Unregistered clips new-report\.mkv/)
    await expect(checkScenes(context, '', dir, ['nia-camera'])).rejects.toThrow('opening a page')
  } finally {
    rmSync(dir, { recursive: true, force: true })
  }
})

const opening = { start: 0, end: 1.502, piece: 0 }
const closing = { start: 1.502, end: 3.003, piece: 1 }
const moved = { converted: true, reason: 'moved' }
const original = { converted: false, reason: 'still camera' }
const decisions = [{ ...opening, ...moved }, { ...closing, ...moved }]
const leftPlan = { ...opening, outputs: 89, heldOutputs: [0, 88] }
const rightPlan = { ...closing, outputs: 90, heldOutputs: [1, 89] }

it('joins fast sections in time order and checks a named core on its own grid', () => {
  const report = { decisions, plans: [rightPlan, leftPlan] }
  const { shot, plan } = sceneDecision(report, 0, 3.003)
  expect(shot).toMatchObject({ ...moved, start: 0, end: 3.003 })
  expect(plan).toMatchObject({ start: 0, end: 3.003, outputs: 179, heldOutputs: [0, 88, 90, 178] })
  expect(sceneDecision(report, 1.502, 3.003, 1)).toEqual({ shot: decisions[1], plan: rightPlan })
  expect(() => sceneDecision(report, 1.502, 3.003, 0)).toThrow(/section/)
  expect(() => sceneDecision(report, 0, 3.003, 0)).toThrow(/section/)
  const refused = { decisions: [{ ...opening, ...original }, { ...closing, ...original }], plans: [] }
  expect(sceneDecision(refused, 0, 3.003).plan).toBeUndefined()
  expect(() => sceneDecision({ ...refused, plans: [rightPlan] }, 0, 3.003)).toThrow(/plan/)
})

it('rejects independent cuts and incorrect section numbers even when every output and hold adds up', () => {
  for (const [a, b] of [[undefined, undefined], [0, undefined], [0, 0], [0, 2], [1, 2], [0.5, 1.5], [1, 0]]) {
    const report = {
      decisions: [{ ...opening, ...moved, piece: a }, { ...closing, ...moved, piece: b }],
      plans: [{ ...leftPlan, piece: a }, { ...rightPlan, piece: b }],
    }
    expect(() => sceneDecision(report, 0, 3.003)).toThrow(/section/)
  }
})

it('requires a complete decision and one matching plan per converted section', () => {
  for (const plans of [
    [{ ...leftPlan, outputs: 179 }], [leftPlan, leftPlan], [leftPlan, rightPlan, rightPlan],
    [leftPlan, { ...rightPlan, piece: 0 }], [leftPlan, { ...rightPlan, end: 3.002 }],
  ]) expect(() => sceneDecision({ decisions, plans }, 0, 3.003)).toThrow(/plan/)
  for (const change of [{ start: 1.501 }, { start: 1.503 }, { reason: 'checking buffered pictures' }, original]) {
    const report = { decisions: [{ ...opening, ...moved }, { ...closing, ...moved, ...change }], plans: [leftPlan, rightPlan] }
    expect(() => sceneDecision(report, 0, 3.003)).toThrow(/overlap|Pending|Mixed/)
  }
  for (const heldOutputs of [[-1], [89], [1.5], [0, 0], [2, 1]]) {
    const plans = [{ ...leftPlan, heldOutputs }, rightPlan]
    expect(() => sceneDecision({ decisions, plans }, 0, 3.003)).toThrow(/held/)
  }
})

it('checks an unsplit shot against its full plan and excludes touching neighbours', () => {
  const shot = { ...moved, start: 7.924, end: 8.675 }
  const plan = { start: 7.924, end: 8.675, outputs: 45, heldOutputs: [4, 5, 14, 15] }
  const next = { ...original, start: shot.end, end: 9 }
  const report = { decisions: [shot, next], plans: [plan] }
  expect(sceneDecision(report, 7.923, 8.676)).toEqual({ shot, plan })
  expect(() => sceneDecision({ ...report, decisions: [shot, { ...next, start: 8.2 }] }, 7.924, 8.675)).toThrow()
  expect(() => sceneDecision({ ...report, plans: [] }, 7.924, 8.675)).toThrow(/plan/)
  expect(() => sceneDecision({ ...report, plans: [plan, { ...plan, start: 8.674 }] }, 7.924, 8.675)).toThrow(/plan/)
  for (const change of [{ end: 8.674 }, { piece: 0 }, { outputs: 0 }, { outputs: 1.5 }, { heldOutputs: [45] }]) {
    expect(() => sceneDecision({ ...report, plans: [{ ...plan, ...change }] }, 7.924, 8.675)).toThrow()
  }
})

it('detects even a single generated picture in a stationary shot, before the overlay can show it', () => {
  const previous = { from: 0.98, to: 1, at: 0.7, received: 123 }
  const first = { from: 1, to: 1.017, at: 0.71, received: 130 }
  checkPlayback(1, 2, 0, false, [], [previous])
  expect(() => checkPlayback(1, 2, 0, false, [], [previous, first])).toThrow(/original/)
})

it('detects missing pictures at a join even when the overlay stays visible', () => {
  const left = { from: 1, to: 1.02, at: 0.7, received: 123, shown: 1 }
  const right = { from: 1.02, to: 1.04, at: 0.71, received: 130, shown: 1.02 }
  checkPlayback(1, 1.04, 2, true, [[1]], [left, right])
  expect(() => checkPlayback(1, 1.04, 2, true, [[1]], [left])).toThrow(/delivered/)
  // an overlay that already runs before the section checked must belong to a section that converts
  expect(() => checkPlayback(1, 1.04, 2, true, [[0.5]], [left, right])).toThrow(/refused part/)
  checkPlayback(1, 1.04, 2, true, [[0.5]], [left, right], true)
  expect(() => checkPlayback(1, 1.04, 2, true, [[1]], [left, { ...right, from: 1.03 }])).toThrow(/gap/)
})

it('rejects a late handoff even when every picture arrived before its deadline', () => {
  const pictures = Array.from({ length: 282 }, (_, i) => ({
    from: i / 60, to: (i + 1) / 60, at: i / 60 - 0.05, received: i * 1000 / 60,
  }))
  const handoff = (at: number) => pictures.map((p) => ({ ...p, shown: p.from >= at ? p.from : undefined }))
  checkPlayback(0, 4.7, 282, false, [[0.03]], handoff(0.03))
  expect(() => checkPlayback(0, 4.7, 282, false, [[1.86]], handoff(1.86))).toThrow(/Incomplete pan/)
  // The previous shot can leave the canvas visible across a cut.
  expect(() => checkPlayback(0, 4.7, 282, false, [[-1]], handoff(1.86))).toThrow(/Incomplete pan/)
  expect(() => checkPlayback(0, 4.7, 282, false, [[-1]], pictures)).toThrow(/Incomplete pan/)
})

it('times the handoff from the first eligible picture, counting only consecutive opening holds', () => {
  const handoff = (at: number, held: number[]) => {
    const pictures = Array.from({ length: 120 }, (_, i) => ({
      from: i / 60, to: (i + 1) / 60, at: i / 60 - 0.05, received: i * 1000 / 60, shown: i / 60 >= at ? i / 60 : undefined,
    }))
    checkPlayback(0, 2, 120, false, [[at]], pictures.slice(pictures.findIndex((_, i) => !held.includes(i))), false, held)
  }
  handoff(0.54, [0, 1, 2, 4])
  expect(() => handoff(0.54, [0, 2, 3, 4])).toThrow(/Incomplete pan/)
  expect(() => handoff(0.56, [0, 1, 2, 4])).toThrow(/Incomplete pan/)
})

it('resolves the last packet rounding difference only with a matching video track end', () => {
  const tag = '00:00:10.000000000'
  expect(videoEnd(9958 + 41, tag)).toBe(10000)
  expect(videoEnd(9958 + 42, tag)).toBe(10000)
  expect(videoEnd(10001, tag)).toBe(10000)
  expect(videoEnd(9999)).toBe(9999)
  expect(videoEnd(9999, '00:00:12.021000000')).toBe(9999)
  expect(videoEnd(9999, 'invalid')).toBe(9999)
  expect(videoEnd(3_723_009, '01:02:03.010000000')).toBe(3_723_010)
})

const ffmpeg = spawnSync('ffmpeg', ['-hide_banner', '-encoders'], { encoding: 'utf8' })
for (const codec of ['libx264', 'libx265']) {
  it.skipIf(!ffmpeg.stdout?.includes(codec))(`keeps only decodable pictures at both ends of an open ${codec} group`, { timeout: 30_000 }, () => {
    const dir = mkdtempSync(join(tmpdir(), 'cadence-open-'))
    try {
      const source = join(dir, 'open.mkv')
      const options = 'open-gop=1:scenecut=0:keyint=24:b-adapt=0'
      execFileSync('ffmpeg', [
        '-v', 'error', '-nostdin', '-f', 'lavfi', '-i', 'testsrc2=size=128x96:rate=24000/1001:duration=9',
        '-threads', '1', '-c:v', codec, '-preset', 'veryfast', '-bf', '3',
        ...(codec === 'libx265' ? ['-x265-params', options + ':log-level=error:pools=none:frame-threads=1'] : ['-x264-params', options]),
        source,
      ])
      const clip = saveScene(dir, 'case', source, 2420, 4930)
      expect(clip.from).toBe(2002)
      expect(clip.to).toBeGreaterThanOrEqual(5180)
      expect(clip.to).toBeLessThan(6006)
      const decode = (path: string) => execFileSync('ffmpeg', [
        '-v', 'error', '-nostdin', '-threads', '1', '-i', path, '-fps_mode', 'passthrough', '-f', 'rawvideo', '-',
      ], { maxBuffer: 5 << 20 })
      const bytes = 128 * 96 * 3 / 2
      const pictures = decode(join(dir, 'case.mkv'))
      expect(pictures.length).toBe(clip.frames * bytes)
      expect(pictures.equals(decode(source).subarray(48 * bytes, (48 + clip.frames) * bytes))).toBe(true)
    } finally {
      rmSync(dir, { recursive: true, force: true })
    }
  })
}

it.skipIf(!ffmpeg.stdout?.includes('libx264')).for([
  [1, 1875, 55], [2, 1833, 56], [4, 1833, 56],
] as const)('copies groups of %i without skipping the opening packets', { timeout: 30_000 }, ([group, from, frames]) => {
  const dir = mkdtempSync(join(tmpdir(), 'cadence-keys-'))
  try {
    const source = join(dir, 'short.mkv')
    execFileSync('ffmpeg', [
      '-v', 'error', '-nostdin', '-f', 'lavfi', '-i', 'testsrc2=size=128x96:rate=24:duration=7',
      '-threads', '1', '-c:v', 'libx264', '-bf', '3', '-x264-params', `scenecut=0:open-gop=0:keyint=${group}`, source,
    ])
    const clip = saveScene(dir, 'case', source, 2125, 3900)
    expect(clip).toMatchObject({ from, to: 4167, frames, title: 'short.mkv' })
  } finally {
    rmSync(dir, { recursive: true, force: true })
  }
})

it.skipIf(!ffmpeg.stdout?.includes('libx264'))('keeps B-frame timestamps when audio packets come before the video', { timeout: 30_000 }, () => {
  const dir = mkdtempSync(join(tmpdir(), 'cadence-interleave-'))
  try {
    const input = join(dir, 'input.mkv'), source = join(dir, 'late.mkv')
    execFileSync('ffmpeg', [
      '-v', 'error', '-nostdin', '-f', 'lavfi', '-i', 'testsrc2=size=128x96:rate=24:duration=10',
      '-f', 'lavfi', '-i', 'anullsrc=r=48000:cl=mono', '-t', '10', '-threads', '1',
      '-c:v', 'libx264', '-preset', 'ultrafast', '-c:a', 'aac', input,
    ])
    // Buffer video behind the audio and keep its first picture at zero across AAC priming conventions.
    execFileSync('ffmpeg', [
      '-v', 'error', '-nostdin', '-threads', '1', '-i', input, '-filter_threads', '1', '-vf', 'reverse,reverse,setpts=PTS-STARTPTS',
      '-threads', '1', '-bf', '3', '-c:v', 'libx264', '-x264-params', 'scenecut=0:open-gop=0:keyint=48:b-adapt=0',
      '-c:a', 'copy', '-max_interleave_delta', '1000', source,
    ])
    expect(saveScene(dir, 'late-video', source, 6250, 7450)).toMatchObject({ from: 6000, to: 8000, frames: 48 })
  } finally {
    rmSync(dir, { recursive: true, force: true })
  }
})

it.skipIf(!ffmpeg.stdout?.includes('libx264'))('keeps just the requested groups and release name without the directory or extra tracks', () => {
  const dir = mkdtempSync(join(tmpdir(), 'cadence-test-'))
  try {
    const title = '[Group] テスト 01 (1080p) [AB12CD34].mkv'
    const source = join(dir, title), clips = join(dir, 'clips')
    execFileSync('ffmpeg', [
      '-v', 'error', '-nostdin', '-f', 'lavfi', '-i', 'testsrc2=size=128x96:rate=24:duration=10',
      '-f', 'lavfi', '-i', 'anullsrc=r=48000', '-t', '12', '-threads', '1', '-c:v', 'libx264', '-bf', '3',
      '-x264-params', 'scenecut=0:open-gop=0:keyint=48', '-c:a', 'aac', '-metadata', 'title=Short name',
      '-metadata', 'comment=' + dir, '-metadata:s:v', 'title=' + dir, source,
    ])
    const id = 'steady'
    const capture = () => saveScene(clips, id, source, 2850, 5360)
    const clip = capture()
    const file = join(clips, id + '.mkv')
    if (process.platform !== 'win32') expect(statSync(file).mode & 0o777).toBe(0o600)
    expect(clip).toMatchObject({ id, title, frames: 96 })
    expect(clip.from).toBeCloseTo(2000, -2)
    expect(clip.to - clip.from).toBe(4000)
    expect(clip.sha256).toMatch(/^[0-9a-f]{64}$/)
    const tags = execFileSync('ffprobe', ['-v', 'error', '-show_entries', 'format_tags:stream=codec_type:stream_tags', '-of', 'json', file], { encoding: 'utf8' })
    expect(tags).not.toContain(dir)
    expect(JSON.parse(tags).streams).toMatchObject([{ codec_type: 'video' }])
    const extra = join(dir, id + '.mkv')
    execFileSync('ffmpeg', [
      '-v', 'error', '-nostdin', '-i', file, '-map', '0:v:0', '-map', '0:v:0', '-c', 'copy', extra,
    ])
    expect(() => readScene(extra)).toThrow(/single video track/)
    expect(capture).toThrow(/EEXIST/)
    expect(() => saveScene(clips, 'long', source, 0, 30001)).toThrow()
    expect(() => saveScene(clips, 'whole', source, 0, 10000)).toThrow()
    expect(() => saveScene(clips, 'all-groups', source, 400, 10000)).toThrow(/whole/)
    expect(() => saveScene(clips, 'past-end', source, 8300, 10500)).toThrow(/last video frame/)
    expect(() => saveScene(clips, 'one-ms-past', source, 9550, 10001)).toThrow(/last video frame/)
    expect(() => saveScene(clips, '../escape', source, 2000, 3000)).toThrow()
    expect(readdirSync(clips)).toEqual(['steady.mkv'])
    const tail = saveScene(clips, 'ending', source, 9550, 10000)
    expect(tail).toMatchObject({ id: 'ending', title, frames: 48, to: 10000 })
    expect(tail.from).toBeCloseTo(8000, -2)
    expect(tail.to - tail.from).toBeCloseTo(2000, -1)
    const renamed = join(dir, 'different release.mkv')
    linkSync(source, renamed)
    expect(saveScene(clips, 'renamed', renamed, 2850, 5360).sha256).not.toBe(clip.sha256)
    rmSync(source)
    expect(readScene(file)).toEqual(clip)
    expect(readScene(join(clips, 'ending.mkv'))).toEqual(tail)
  } finally {
    rmSync(dir, { recursive: true, force: true })
  }
}, 30_000)
