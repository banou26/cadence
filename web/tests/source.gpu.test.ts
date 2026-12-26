import { afterAll, beforeAll, expect, it } from 'vite-plus/test'

import type { Page } from 'playwright'

import { existsSync } from 'node:fs'

import { call, onBoth, openHarness, writeResult } from './rig.ts'

// The frame source (src/source) on the episodes, every frame it reads judged against the reference's own decode (the
// thumbs of tools/clip.py, harness/frames.ts): the luma the card makes equals the host's to the bit, and over the
// patterns that make this Chrome hand over earlier pictures (frames closed unread, then one read; a seek), no wrong
// frame is handed on, on both adapters.

const CLIPS = ['ep-all', 'h264-all']

let page: Page
let close: () => Promise<void>

beforeAll(async () => {
  for (const clip of CLIPS) {
    for (const file of [`${clip}.es`, `${clip}.json`, `${clip}.thumbs`, `${clip}-thumbs.json`]) {
      if (!existsSync(`${process.env.CADENCE_GOLDEN}/clips/${file}`)) {
        throw new Error(`clip ${file} is missing: python3 web/tools/clip.py episode|thumbs <video> $CADENCE_GOLDEN/clips --name ${clip} --frames <n>`)
      }
    }
  }
  ({ page, close } = await openHarness())
})
afterAll(async () => close?.())

onBoth('the source', (power) => {
  it.for([['ep-all', 'prefer-hardware'], ['h264-all', 'prefer-hardware'], ['h264-all', 'prefer-software']] as const)('%s %s: the luma made on the card equals the host\'s, every pixel, and the RGBA kept is the read', async ([clip, accel]) => {
    const answer = await call(page, 'sourceLuma', [clip, accel, power, [400, 401, 2000, 9001]], 120_000)
    writeResult(`source-luma-${clip}-${accel}-${power}.json`, answer)
    expect(answer.uncaptured).toEqual([])
    expect(answer.frames.map((f) => f.verdict)).toEqual(['frames', 'frames', 'frames', 'frames'])
    expect(answer.frames.map((f) => f.differing)).toEqual([0, 0, 0, 0])
    expect(answer.frames.map((f) => f.keptDiffering)).toEqual([0, 0, 0, 0])
  })

  // single frames after runs of 1 to 8 frames closed unread, 400 ranges a run: 13 to 80 of 1,000 such reads are an earlier
  // picture here without the check. One in some 37,000 is that to both reads (web/NOTES.md, 26 December 2026). After such a
  // one the same reads come again, and then none may be wrong: a fault tied to one place would show again.
  it.for(['ep-all', 'h264-all'])('%s, frames read after frames closed unread: the earlier pictures are not handed on', { timeout: 1_200_000 }, async (clip) => {
    const wrongIn = async (name: string) => {
      const answer = await call(page, 'sourceRun', [clip, 'prefer-hardware', power, 'skip', `test-skip-${clip}-${power}`, 400], 590_000)
      writeResult(`source-skip-${clip}-${power}${name}.json`, answer)
      expect(answer.uncaptured).toEqual([])
      const { handedWrong, handedRight, handedHeld, handedUndecided } = answer.judged
      expect(handedWrong + handedRight + handedHeld + handedUndecided).toBe(answer.handed)
      expect(answer.refused).toBeLessThanOrEqual(2)
      return handedWrong
    }
    let wrong = await wrongIn('')
    if (wrong === 1) {
      console.log(`${clip}, ${power}: one earlier picture was handed on, so the same reads come again`)
      wrong = await wrongIn('-again')
    }
    expect(wrong).toBe(0)
  })

  // the hardware H.264 decoder gives the stream's first frame as garbage to the first read of every fresh decoder, and the
  // frames it gives only when flushed as pictures of the group before, to every read: the stream's last frames come only
  // by a flush, so the last range is refused on every path
  it.for([['ep-all', 'prefer-hardware'], ['h264-all', 'prefer-hardware'], ['h264-all', 'prefer-software']] as const)('%s %s, the first frames of a fresh decoder and the last, by a flush: none wrong handed on', async ([clip, accel]) => {
    const answer = await call(page, 'sourceRun', [clip, accel, power, 'ends', `test-ends-${clip}-${accel}-${power}`], 300_000)
    writeResult(`source-ends-${clip}-${accel}-${power}.json`, answer)
    expect(answer.uncaptured).toEqual([])
    expect(answer.judged.handedWrong).toBe(0)
    expect(answer.handed + 24 * answer.refused).toBe(48)
    // the last range (its first frame is the stream's length less 24) is refused
    expect(answer.refusedRanges.at(-1)!).toBeGreaterThan(0)
    expect(answer.flushed).toBeGreaterThan(0)
  })

  it('random seeks: each hands on the right picture or none', { timeout: 600_000 }, async () => {
    const answer = await call(page, 'sourceRun', ['ep-all', 'prefer-hardware', power, 'seek', `test-seek-${power}`], 590_000)
    writeResult(`source-seek-${power}.json`, answer)
    expect(answer.uncaptured).toEqual([])
    expect(answer.judged.handedWrong).toBe(0)
    expect(answer.handed + answer.refused).toBe(40)
  })
})
