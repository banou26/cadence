/// <reference types="node" />
import { readFileSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { describe, expect, it } from 'vite-plus/test'

import { linkable, LONGEST, piecesOf, release, stageOf } from '../../src/analyse/shadow.ts'

// (wire2) With the shadow off a viewer loads no module of it: the modules the owner's page and the analyst's worker
// load by their static imports (a dynamic import is fetched only when it runs) hold none of the shadow's, which the
// analyst reaches by one dynamic import, made only when its option `shadow` is on.

const WEB = resolve(import.meta.dirname, '..', '..')
const staticOf = (file: string) => {
  const text = readFileSync(file, 'utf8')
  return [...text.matchAll(/^import\s+(?!type\b)[^'"]*?from\s+'([^']+)'|^import\s+'([^']+)'/gm)].map((m) => m[1] ?? m[2]!)
}
const graph = (entry: string) => {
  const seen = new Set<string>()
  const walk = (file: string) => {
    if (seen.has(file)) return
    seen.add(file)
    if (!file.endsWith('.ts')) return
    for (const spec of staticOf(file)) if (spec.startsWith('.')) walk(join(dirname(file), spec.replace(/\?raw$/, '')))
  }
  walk(join(WEB, entry))
  return new Set([...seen].map((f) => f.slice(WEB.length + 1)))
}

describe('the shadow, off', () => {
  it('the page and the analyst\'s worker import none of its modules; the analyst imports it only dynamically', () => {
    const shadow = graph('src/analyse/shadow.ts')
    const own = ['src/analyse/shadow.ts', 'src/wgsl/luma32.wgsl', 'src/gate/evidence.ts', 'src/gate/order.ts', 'src/wgsl/evidence.wgsl', 'src/link/tracks.ts', 'src/link/solve.ts']
    for (const f of own) expect(shadow.has(f)).toBe(true)
    for (const entry of ['play/main.ts', 'src/analyse/worker-entry.ts', 'src/play/worker-entry.ts']) {
      const loaded = graph(entry)
      expect(loaded.size).toBeGreaterThan(10)
      expect(own.filter((f) => loaded.has(f))).toEqual([])
    }
    expect(readFileSync(join(WEB, 'src/analyse/analyst.ts'), 'utf8')).toContain('await import(\'./shadow.ts\')')
  })
})

// (layers switched off, cli.AUTO_LAYERS at e5e9bb3) a shot over one moving track is `layers` by its reason, as the
// oracle's `layers first` is: its order is `repeat` with the switch off
describe('the stage of the order', () => {
  it('layers by the reason, with the switch on or off; the other stages as before', () => {
    expect(stageOf(['layers', 'repeat'], '12.00% of the frame holds still over one moving track')).toBe('layers')
    expect(stageOf(['repeat'], 'layers are switched off: 12.00% of the frame holds still over one moving track')).toBe('layers')
    expect(stageOf(['repeat'], 'layers are switched off: 0.50% of the frame moves on a track of its own over one moving track')).toBe('layers')
    expect(stageOf(['moved', 'repeat'], '0.49% of the frame holds still, under 0.5%: one moving image')).toBe('moved')
    expect(stageOf(['repeat'], 'no moving track was found')).toBe('none')
    expect(stageOf(['repeat'], 'nothing moves faster than 0.49 px a frame, under 0.5: nothing to gain (under a quarter of a pixel between two outputs)')).toBe('slow')
    expect(stageOf(['repeat'], 'no moving track carries 0.5% of the frame (at most 0.49%)')).toBe('under')
  })
})

describe('the shadow\'s longest shot', () => {
  it('links a shot of 240 frames, not one of 241 (its two lumas within the GPU process\'s 8 GiB)', () => {
    expect(LONGEST).toBe(240)
    expect(linkable(240)).toBe(true)
    expect(linkable(241)).toBe(false)
  })
})

// (wire3, the review of 5c6c457, 5) the second read's frames let go when a read is refused at a frame and the frames
// after it came: a hole in the list
describe('the shadow\'s frames let go', () => {
  it('every buffer of lists with holes, the lists emptied, nothing thrown', () => {
    let freed = 0
    const b = () => ({ destroy: () => { freed++ } })
    const f16 = [b(), b()]
    const f32s: ({ destroy: () => void } | undefined)[] = []
    f32s[0] = b()
    f32s[2] = b()
    f32s[3] = b()
    expect(() => release(f16, f32s)).not.toThrow()
    expect(freed).toBe(5)
    expect(f16.length + f32s.length).toBe(0)
  })
})

// (wire3, the review of 5c6c457, 6) the scout's cells read back in pieces under a cap (the device's maxBufferSize, 256
// MiB, was passed by one read-back from about 2,072 candidates on)
describe('the cells read back in pieces', () => {
  it('each piece at most the cap, the pairs in order, those without cells left out', () => {
    const sizes = [5, 0, 4, 3, 0, 6, 1]
    const pieces = piecesOf(sizes, 8)
    expect(pieces).toEqual([[0], [2, 3], [5, 6]])
    for (const p of pieces) expect(p.reduce((x, q) => x + sizes[q]!, 0)).toBeLessThanOrEqual(8)
    expect(piecesOf([0, 0], 8)).toEqual([])
  })
  it('a 240-frame shot of 13 candidates a pair: under 256 MiB a piece', () => {
    const sizes = Array.from({ length: 239 }, () => 13 * 32400 * 4)
    const pieces = piecesOf(sizes, 64 * 1024 * 1024)
    expect(pieces.flat()).toEqual(sizes.map((_, q) => q))
    for (const p of pieces) expect(p.length * 13 * 32400 * 4).toBeLessThanOrEqual(64 * 1024 * 1024)
  })
})

// (wire3) the analyst's own copy of the shadow's longest shot (it does not import the shadow) is the shadow's
describe('the analyst\'s copy of the shadow\'s longest shot', () => {
  it('is LONGEST', async () => {
    const { SHADOW_LONGEST } = await import('../../src/analyse/analyst.ts')
    expect(SHADOW_LONGEST).toBe(LONGEST)
  })
})
