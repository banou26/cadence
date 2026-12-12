import { execFileSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { expect, it } from 'vite-plus/test'
import { I420_BYTES } from '../../src/source/decode.ts'
import { call, openHarness } from '../rig.ts'

const ffmpeg = (args: string[], input?: Uint8Array) =>
  execFileSync('ffmpeg', ['-v', 'error', '-nostdin', ...args], { input, maxBuffer: 120 << 20 })

it('the final AVC pictures and a seek back into them match native FFmpeg byte for byte', async () => {
  const { page, close } = await openHarness()
  try {
    for (const [count, b] of [[1, 0], [15, 3], [35, 8]] as const) {
      const mp4 = ffmpeg([
        '-f', 'lavfi', '-i', 'testsrc2=s=1920x1080:r=24000/1001', '-frames:v', String(count), '-threads', '2',
        '-c:v', 'libx264', '-preset', 'veryfast', '-bf', String(b), '-g', '16', '-x264-params', 'open-gop=0:scenecut=0:b-adapt=0',
        '-pix_fmt', 'yuv420p', '-color_range', 'tv', '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709',
        '-movflags', 'empty_moov+default_base_moof+frag_keyframe', '-f', 'mp4', '-',
      ])
      const raw = ffmpeg(['-threads', '2', '-i', 'pipe:0', '-fps_mode', 'passthrough', '-pix_fmt', 'yuv420p', '-f', 'rawvideo', '-'], mp4)
      expect(raw.byteLength).toBe(count * I420_BYTES)
      const reference = Array.from({ length: count }, (_, n) =>
        [n, createHash('sha256').update(raw.subarray(n * I420_BYTES, (n + 1) * I420_BYTES)).digest('hex')])
      const got = await call(page, 'lastPictures', [mp4.toString('base64')])
      expect(got.all).toEqual(reference)
      expect(got.tail).toEqual(reference.slice(-4))
    }
  } finally {
    await close()
  }
})
