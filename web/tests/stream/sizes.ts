/// <reference types="node" />
import type { BrowserContext, Page } from 'playwright'
import { strict as assert } from 'node:assert'
import { execFileSync } from 'node:child_process'
import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { selectVideo } from '../../tools/select-video.ts'
import { observePlayback, replay, SPEED } from './scenes.ts'

const cases = [
  { id: 'qcif', size: [176, 144], sd: true, ratio: '12/11', overlay: [192, 144] },
  { id: 'qvga', size: [320, 240], sd: true },
  { id: '240p', size: [426, 240], sd: true },
  { id: 'sd360', size: [480, 360], sd: true },
  { id: 'sd', size: [640, 480], sd: true },
  { id: 'dvd', size: [720, 480], sd: true, ratio: '8/9', overlay: [720, 540] },
  { id: 'pal', size: [720, 576], sd: true, ratio: '16/15', overlay: [768, 576] },
  { id: 'unaligned', size: [854, 478] },
  { id: 'hd', size: [1280, 720] },
  { id: 'portrait', size: [720, 1280], portrait: true },
  { id: 'wide', size: [1920, 800], hevc: true },
  { id: 'uhd', size: [3840, 2160] },
  { id: 'stripes', size: [640, 480], sd: true, stripes: ['black', 'white'] },
  { id: 'faint', size: [640, 480], sd: true, stripes: ['0x707070', '0x909090'] },
  { id: 'fine', size: [480, 360], sd: true, stripes: ['0x6c6c6c', '0x949494'] },
] as const

// Keep these reproducible without storing any of the generated media.
const optional = [
  { id: 'vcd', size: [352, 240], sd: true, ratio: '10/11', overlay: [352, 264] },
  { id: 'palwide', size: [720, 576], sd: true, ratio: '64/45', overlay: [1024, 576] },
  { id: 'anamorphic-hd', size: [1440, 1080], ratio: '4/3', overlay: [1920, 1080] },
  { id: '360p', size: [640, 360], sd: true },
  { id: '540p', size: [960, 540] },
  { id: 'square', size: [800, 800] },
  { id: 'portrait360', size: [360, 640], portrait: true },
  { id: 'cinema', size: [2560, 1080] },
  { id: 'qhd', size: [2560, 1440] },
  { id: '8k', size: [7680, 4320], overlay: [3840, 2160] },
  { id: 'dvd-clock', size: [720, 480], sd: true, ratio: '8/9', overlay: [720, 540] },
  { id: 'hd-clock', size: [1280, 720] },
  { id: 'uhd-clock', size: [3840, 2160] },
  { id: 'remux-clock', size: [1920, 1080], rate: '40M' },
] as const

// A silent audio track still drives the media clock. Removing it, or waiting
// for analysis before Play, hides the delays this case measures.
const checkClock = async (page: Page, origin: string, file: string, id: string, raster: readonly [number, number]) => {
  const errors = await observePlayback(page, origin)
  await page.goto(origin)
  await selectVideo(page, file)
  await page.waitForFunction(() => (document.querySelector('video')?.readyState ?? 0) >= 2)
  const result = await page.locator('video').first().evaluate(async (video: HTMLVideoElement, { width, height, speed }) => {
    video.muted = true
    video.playbackRate = speed
    const layer = document.querySelector<HTMLCanvasElement>('canvas[data-video-layer]')!
    const pans = [[17.017, 19.520], [35.536, 38.539], [54.555, 56.557]] as const
    const seen = pans.map(() => false)
    await video.play()
    const start = video.currentTime, wall = performance.now()
    await new Promise<void>((resolve, reject) => {
      let next = 0
      const limit = setTimeout(() => {
        cancelAnimationFrame(next)
        reject(new Error('Playback stalled'))
      }, 80_000 / speed)
      const tick = () => {
        if (video.error || video.ended) {
          clearTimeout(limit)
          if (video.error) reject(new Error(video.error.message))
          else resolve()
          return
        }
        if (!layer.hidden && layer.width === width && layer.height === height) {
          pans.forEach(([a, b], i) => { if (a + 0.5 < video.currentTime && video.currentTime < b - 0.1) seen[i] = true })
        }
        next = requestAnimationFrame(tick)
      }
      tick()
    })
    const elapsed = (performance.now() - wall) / 1000
    // An overlay that first appears halfway through a pan still counts as
    // visible. Require all planned pictures, including the opening ones.
    const pictures = pans.map(([a, b]) => window.scenePictures.filter((p) => p.to > a + 0.002 && p.from < b - 0.002).length)
    return { elapsed, media: video.currentTime - start, seen, pictures, error: window.sceneError }
  }, { width: raster[0], height: raster[1], speed: SPEED })
  console.log(id, result)
  assert.equal(result.error, undefined)
  assert.deepEqual(errors, [])
  assert.deepEqual(result.seen, [true, true, true])
  assert.deepEqual(result.pictures, [150, 180, 120])
  assert(result.media > 58 && Math.abs(result.elapsed * SPEED - result.media) < 1, 'Playback lost a second on the media clock')
}

/** Check the first synthetic pan and its neighbours at each selected size.
 * Fixed stripes must stay original even when their period equals the camera step.
 * Each optional clock case plays the entire synthetic fixture with audio. */
export const checkSizes = async (context: BrowserContext, origin: string, source: string, ids: string[]) => {
  const directory = mkdtempSync(join(tmpdir(), 'cadence-sizes-'))
  const file = join(directory, 'pan.mkv')
  try {
    const available = ids.length ? [...cases, ...optional] : cases
    for (const id of ids) assert(available.some((c) => c.id === id), 'Unknown size ' + id)
    for (const c of available) {
      if (ids.length && !ids.includes(c.id)) continue
      const large = c.id === '8k'
      const clock = c.id.endsWith('-clock')
      const [w, h] = c.size
      const scale = 'portrait' in c ? `${h}:${w}:flags=lanczos,transpose=clock` : `${w}:${h}:flags=${large || c.id === 'uhd-clock' ? 'bilinear' : 'lanczos'}`
      const matrix = 'sd' in c ? 'smpte170m' : 'bt709'
      const ratio = 'ratio' in c ? c.ratio : '1'
      const colour = clock && matrix !== 'bt709' ? `:in_color_matrix=bt709:out_color_matrix=${matrix}` : ''
      const filters = [`scale=${scale}${colour}`, `setsar=${ratio}`]
      const stripes = 'stripes' in c
      if (stripes) {
        const [dark, light] = c.stripes
        const left = w / 2, top = Math.floor(h / 3)
        const width = Math.round(w / 7), height = Math.round(h / 7)
        filters.push(`drawbox=x=${left}:y=${top}:w=${width}:h=${height}:color=${dark}:t=fill`)
        for (let x = left + 1; x < left + width; x += 2) {
          filters.push(`drawbox=x=${x}:y=${top}:w=1:h=${height}:color=${light}:t=fill`)
        }
      }
      const codec = large ? ['-c:v', 'libx264', '-preset', 'ultrafast', '-pix_fmt', 'yuv420p', '-tune', 'zerolatency'] : 'hevc' in c
        ? ['-c:v', 'libx265', '-preset', 'ultrafast', '-pix_fmt', 'yuv420p10le', '-x265-params', 'log-level=error:pools=1:frame-threads=2:open-gop=0:scenecut=0']
        : ['-c:v', 'libx264', '-preset', 'veryfast', '-pix_fmt', 'yuv420p', '-x264-params', 'open-gop=0:scenecut=0']
      // Filler data pads every second to the full rate, as large as a Blu-ray picture stream gets.
      const quality = 'rate' in c ? ['-b:v', c.rate, '-minrate', c.rate, '-maxrate', c.rate, '-bufsize', c.rate, '-nal-hrd', 'cbr']
        : ['-crf', large ? '20' : '16']
      const input = clock ? ['-i', source, '-t', '58.559', '-map', '0:v:0', '-map', '0:a:0']
        : ['-ss', '14.014', '-i', source, '-t', '6.507']
      execFileSync('ffmpeg', ['-v', 'error', '-nostdin', '-y', '-threads', '2', ...input,
        '-filter_threads', '2', '-vf', filters.join(','), '-c:a', clock ? 'copy' : 'aac', ...codec, '-threads', '2',
        ...quality, '-g', large ? '12' : clock ? '48' : '24', '-bf', large ? '0' : '3',
        '-color_range', 'tv', '-colorspace', matrix, '-color_primaries', matrix, '-color_trc', matrix, file],
      { timeout: 180_000 })
      const page = await context.newPage()
      try {
        if (clock) {
          await checkClock(page, origin, file, c.id, 'overlay' in c ? c.overlay : c.size)
          continue
        }
        await replay(page, origin, file, {
          id: c.id, start: 3003, end: 5506, mode: 'Auto', outputs: stripes ? 0 : 150,
          reason: stripes ? /holds still over one moving track/ : undefined,
        }, { from: 0 }, stripes ? undefined : 'overlay' in c ? c.overlay : c.size)
      } catch (error) {
        throw new Error(`${w} by ${h} playback failed`, { cause: error })
      } finally { await page.close() }
    }
  } finally { rmSync(directory, { recursive: true, force: true }) }
}
