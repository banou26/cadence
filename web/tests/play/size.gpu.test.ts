/// <reference types="node" />
import { execFileSync } from 'node:child_process'
import { expect, it } from 'vite-plus/test'
import { openHarness } from '../rig.ts'

it('shows a tall drawing and an anamorphic one at their own aspect in the record player', async () => {
  const { page, close } = await openHarness()
  const player = await page.context().newPage()
  try {
    for (const [w, h, sar, width, height] of [[360, 640, '1', 360, 640], [720, 480, '8/9', 720, 540]] as const) {
      const buffer = execFileSync('ffmpeg', ['-v', 'error', '-nostdin', '-f', 'lavfi', '-i', `testsrc2=s=${w}x${h}:r=24`,
        '-vf', 'setsar=' + sar, '-frames:v', '96', '-threads', '2', '-c:v', 'libx264', '-preset', 'veryfast',
        '-pix_fmt', 'yuv420p', '-g', '24', '-f', 'matroska', '-'], { maxBuffer: 8 << 20, timeout: 30_000 })
      await player.goto(new URL('/play/?sink=none', page.url()).href)
      await player.locator('#file').setInputFiles({ name: 'pattern.mkv', mimeType: 'video/x-matroska', buffer })
      await player.waitForFunction(() => document.querySelector('#say')?.textContent ||
        !document.querySelector<HTMLInputElement>('#seek')!.disabled, null, { timeout: 30_000 })
      expect(await player.locator('#say').innerText()).toBe('')
      await player.locator('#toggle').click()
      await player.waitForFunction(() => Number(document.querySelector<HTMLInputElement>('#seek')!.value) >= 350,
        null, { timeout: 30_000 })
      const result = await player.locator('#canvas').evaluate((c: HTMLCanvasElement) => {
        const probe = document.createElement('canvas')
        probe.width = 64
        probe.height = 36
        const ctx = probe.getContext('2d')!
        ctx.drawImage(c, 0, 0, 64, 36)
        const pixels = ctx.getImageData(0, 0, 64, 36).data
        return { w: c.width, h: c.height, aspect: c.clientWidth / c.clientHeight, levels: new Set(pixels).size }
      })
      expect(result).toMatchObject({ w: width, h: height })
      expect(result.aspect).toBeCloseTo(width / height, 2)
      expect(result.levels).toBeGreaterThan(12)
      expect(await player.locator('#numbers').innerText()).toContain('unreadable 0,')
    }
  } finally {
    await player.close()
    await close()
  }
})
