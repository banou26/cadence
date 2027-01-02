import type { Gpu, Power } from '../src/device.ts'

import { bind, dispatch, open, pipeline, read, scoped, storage } from '../src/device.ts'
import { compareCutInput, cleanPan, repeatedDetail, sampledReversals, lastPictures, retainedColours, compareHistory, planeGrid, planeSamples, sourceLuma, sourceRun } from './source.ts'
import { contrastTiles, fastPan, flowSums, gateTiles, gateWords } from './fast.ts'
import { renderOwn, renderTime } from './play.ts'
import { renderCanvas, compareBorders, compareDisplayEdges, renderDirect, renderCase, renderFrames, renderKept, renderPositions, renderShutterEnds, renderSmear, renderSmearKept, renderZoom, renderTab, renderTally } from './render.ts'
import { scoutCase } from './scout.ts'
import { pinnedAgainst, pinnedWords } from './pinned.ts'
import { judgedStep, judgedSums, judgedWords } from './judged.ts'
import { kernelReads, kernelWords } from './kernels.ts'
import { stagesSession, takeSubmits, tapSubmits } from './stages.ts'
import { fftLines, normalSums, peakEdges, refinementPoints, refinementWeights, seedsAround, seedsMaps, seedsPass, seedsPeaks, seedsRanks, seedsShot, seedsSurfaces, seedsZooms, zoomOffset } from './seeds.ts'
import trivialWgsl from './trivial.wgsl?raw'

// The page the rig's Chrome opens. Every entry takes and returns JSON, so a test drives it with page.evaluate.

const gpus = new Map<Power, Promise<Gpu>>()
const gpu = (power: Power) => {
  if (!gpus.has(power)) gpus.set(power, open(power))
  return gpus.get(power)!
}

const report = ({ power, info, features, limits, timestamps, uncaptured }: Gpu) =>
  ({ power, info, features, limits, timestamps, uncaptured: [...uncaptured] })

const adapters = async () => {
  const out = []
  for (const power of ['default', 'low-power'] as const) {
    try {
      out.push(report(await gpu(power)))
    } catch (error) {
      out.push({ power, error: String(error) })
    }
  }
  return { userAgent: navigator.userAgent, adapters: out }
}

const trivial = async (power: Power, count = 1 << 20) => {
  const g = await gpu(power)
  const { device } = g
  return scoped(device, 'trivial', async () => {
    const pipe = await pipeline(device, 'trivial', trivialWgsl)
    const buffer = storage(device, count * 4)
    const t0 = performance.now()
    dispatch(device, pipe, bind(device, pipe, [buffer]), [Math.ceil(count / 256)])
    const values = new Uint32Array(await read(device, buffer, count * 4))
    const ms = performance.now() - t0
    buffer.destroy()
    let wrong = 0
    let first = -1
    for (let i = 0; i < count; i++) {
      if (values[i] !== i * 3 + 1) {
        wrong++
        if (first < 0) first = i
      }
    }
    return { info: g.info, count, wrong, first, ms, uncaptured: [...g.uncaptured] }
  })
}

const entries = { contrastTiles, fastPan, flowSums, gateTiles, gateWords, compareCutInput, cleanPan, adapters, trivial, scoutCase, normalSums, refinementPoints, refinementWeights, seedsAround, seedsMaps, fftLines, peakEdges, seedsSurfaces, seedsPeaks, seedsZooms, zoomOffset, seedsShot, seedsPass, seedsRanks, repeatedDetail, sampledReversals, lastPictures, retainedColours, compareHistory, planeGrid, planeSamples, sourceLuma, sourceRun, renderCase, renderFrames, renderKept, renderCanvas, compareBorders, compareDisplayEdges, renderDirect, renderPositions, renderShutterEnds, renderSmear, renderSmearKept, renderZoom, renderTab, renderTally, renderOwn, renderTime, stagesSession, tapSubmits, takeSubmits, pinnedWords, pinnedAgainst, kernelWords, judgedSums, judgedWords, judgedStep, kernelReads }

declare global {
  interface Window {
    cadence: typeof entries
  }
}

window.cadence = entries
