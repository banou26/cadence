import { execFileSync } from 'node:child_process'
import { expect, it } from 'vite-plus/test'
import { i420Layout } from '../../src/source/size.ts'
import { call, openHarness } from '../rig.ts'

const ffmpeg = (args: string[], input?: Uint8Array) =>
  execFileSync('ffmpeg', ['-v', 'error', '-nostdin', ...args], { input, maxBuffer: 120 << 20 })

it('the last closed AVC pictures and a seek back match FFmpeg before and at the stream end', async () => {
  const { page, close } = await openHarness()
  try {
    for (const [count, b, group, limit, width = 1920, height = 1080] of [
      [1, 0, 16], [15, 3, 16], [35, 8, 16], [128, 8, 64, 112], [164, 8, 56, 160], [213, 8, 80, 129],
      [19, 3, 8, undefined, 854, 478], [5, 3, 8, undefined, 3840, 2160],
    ] as const) {
      const expected = limit ? Math.floor((limit - 1) / group) * group : count
      const mp4 = ffmpeg([
        '-f', 'lavfi', '-i', `testsrc2=s=${width}x${height}:r=24000/1001`, '-frames:v', String(count), '-threads', '2',
        '-c:v', 'libx264', '-preset', 'veryfast', '-bf', String(b), '-g', String(group), '-x264-params', 'open-gop=0:scenecut=0:b-adapt=0',
        '-pix_fmt', 'yuv420p', '-color_range', 'tv', '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709',
        '-movflags', 'empty_moov+default_base_moof+frag_keyframe', '-f', 'mp4', '-',
      ])
      const lines = ffmpeg(['-threads', '2', '-i', 'pipe:0', '-fps_mode', 'passthrough', '-pix_fmt', 'yuv420p',
        '-f', 'framehash', '-hash', 'sha256', '-'], mp4).toString().trim().split('\n').filter((line) => !line.startsWith('#'))
      expect(lines).toHaveLength(count)
      const reference = lines.map((line, n) => {
        const fields = line.split(',').map((v) => v.trim())
        expect(Number(fields[4])).toBe(i420Layout({ width, height }).bytes)
        return [n, fields[5]]
      })
      const got = await call(page, 'lastPictures', [mp4.toString('base64'), limit])
      expect(got.all).toEqual(reference.slice(0, expected))
      if (limit) expect(got.after).toEqual(reference.slice(expected))
      expect(got.tail).toEqual(reference.slice(-4))
      if (count === 164 || width !== 1920) {
        const scan = await call(page, 'lastPictures', [mp4.toString('base64'), limit, true])
        expect(scan).toEqual(got)
        const display = await call(page, 'lastPictures', [mp4.toString('base64'), limit, 'display'])
        expect(display).toEqual(got)
      }
    }
  } finally {
    await close()
  }
})
