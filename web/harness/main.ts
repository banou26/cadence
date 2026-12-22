import type { Gpu, Power } from '../src/device.ts'

import { bind, dispatch, open, pipeline, read, scoped, storage } from '../src/device.ts'
import { pattern, planned, seekProbe } from './frames.ts'
import { repeatedDetail, sampledReversals, lastPictures, retainedColours, compareHistory, planeGrid, planeSamples, sourceLuma, sourceRun, sourceScout } from './source.ts'
import { tabLuma } from './luma.ts'
import { formats, rate, support, ways } from './probe.ts'
import { play, renderCapture, renderOwn, renderTime } from './play.ts'
import { playRun } from './player.ts'
import { soundJoins, soundProbe, soundSamples } from './sound.ts'
import { latencyRun, pauseHunt, soundRun } from './sound-check.ts'
import { renderCanvas, renderDirect, renderCase, renderFrames, renderKept, renderPositions, renderZoom, renderTab, renderTally } from './render.ts'
import { scoutCase, scoutTable } from './scout.ts'
import { pinnedAgainst, pinnedTimes, pinnedWords } from './pinned.ts'
import { kernelCost, kernelWords } from './kernels.ts'
import { seedsCost } from './seeds-cost.ts'
import { stagesSession, takeSubmits, tapSubmits } from './stages.ts'
import { fftLines, normalSums, peakEdges, refinementWeights, seedsAround, seedsMaps, seedsPass, seedsPeaks, seedsRanks, seedsShot, seedsSurfaces, seedsZooms, zoomOffset } from './seeds.ts'
import trivialWgsl from './trivial.wgsl?raw'
import { askFused as askSwitch, fusedMode, type Fused } from '../src/wgsl/arithmetic.ts'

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

/** (pin1, step 5b) the mode of arithmetic.wgsl's switch for the rest of the page's session (tests/rig.ts asks it from
 * CADENCE_FUSED before any test); undefined goes back to the default. Returns the mode now in force. */
const askFused = (mode?: Fused) => { askSwitch(mode); return fusedMode() }

const entries = { askFused, latencyRun, pauseHunt, soundJoins, soundProbe, soundRun, soundSamples, playRun, adapters, trivial, support, formats, rate, ways, scoutCase, scoutTable, tabLuma, normalSums, refinementWeights, seedsAround, seedsMaps, fftLines, peakEdges, seedsSurfaces, seedsPeaks, seedsZooms, zoomOffset, seedsShot, seedsPass, seedsRanks, pattern, planned, seekProbe, repeatedDetail, sampledReversals, lastPictures, retainedColours, compareHistory, planeGrid, planeSamples, sourceLuma, sourceRun, sourceScout, renderCase, renderFrames, renderKept, renderCanvas, renderDirect, renderPositions, renderZoom, renderTab, renderTally, renderOwn, renderTime, play, renderCapture, stagesSession, tapSubmits, takeSubmits, pinnedWords, pinnedTimes, pinnedAgainst, kernelWords, kernelCost, seedsCost }

declare global {
  interface Window {
    cadence: typeof entries
  }
}

window.cadence = entries
