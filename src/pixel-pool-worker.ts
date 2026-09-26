import { parentPort } from 'node:worker_threads'
import { initOpenCV } from '@banou/opencv-wasm'
import type { PixelFrame } from './pixel-frame.ts'
import { layerPlateDrift, layerPlateSamples, measureDrawingEvidence, sceneSilhouettes, type PixelFrameSource } from './pixel-layers.ts'
import { growSilhouettes, refineSilhouettes } from './pixel-refine.ts'
import { planeCoverCounts, rigidLumaSamples, rigidPlateDrift, rigidPlateSamples } from './pixel-rigid.ts'
import type { PoolTask } from './pixel-share.ts'
import { heldPlateRows, plateShown, stillFrames } from './pixel-still.ts'
import { voteStretches } from './pixel-vote.ts'

// One worker of `pixel-pool.ts`: each task runs a stage over a range of the shared frames.
let source: PixelFrameSource | undefined
const frames = () => { if (!source) throw new Error('The pool has no frames'); return source }

const tasks: Record<string, PoolTask> = {
  ready: async (modules: string[]) => {
    await initOpenCV()
    for (const url of modules) Object.assign(tasks, (await import(url)).tasks)
    return true
  },
  frames: async (input: PixelFrame[]) => {
    source = { count: input.length, width: input[0].width, height: input[0].height, frame: async index => input[index] }
    return true
  },
  evidence: async ({ camera, options }, range) => measureDrawingEvidence(frames(), camera, { ...options, pairs: range }),
  silhouettes: async ({ evidence, options: { check, ...options } }, range) => sceneSilhouettes(evidence, { ...options, ...(check ? { source: frames() } : {}), frames: range }),
  carve: async ({ camera, silhouettes, plate, options }, range) => refineSilhouettes(frames(), camera, silhouettes, plate, { ...options, frames: range }),
  grow: async ({ camera, silhouettes, plate, options }, range) => growSilhouettes(frames(), camera, silhouettes, plate, { ...options, frames: range }),
  layerPlateSamples: async ({ sampling, reference }, range) => layerPlateSamples(frames(), sampling, range, reference),
  layerPlateDrift: async ({ sampling, plate, cell }, range) => layerPlateDrift(frames(), sampling, plate, cell, range),
  rigidPlateSamples: async ({ sampling, reference }, range) => rigidPlateSamples(frames(), sampling, range, reference),
  rigidLumaSamples: async ({ sampling }, range) => rigidLumaSamples(frames(), sampling, range),
  rigidPlateDrift: async ({ sampling, plate, cell }, range) => rigidPlateDrift(frames(), sampling, plate, cell, range),
  planeCounts: async ({ path, others, options }, range) => planeCoverCounts(frames(), path, others, options, range),
  heldPlate: async ({ camera, atlas, options, silhouettes }, range) => heldPlateRows(frames(), camera, atlas, range, options, silhouettes),
  voteStretches: async ({ camera, atlas, options, silhouettes }, range) => voteStretches(frames(), camera, atlas, range, options, silhouettes),
  plateShown: async ({ camera, atlas, options, silhouettes, plate }, range) => plateShown(frames(), camera, atlas, range, plate, options, silhouettes),
  stillCarve: async ({ camera, silhouettes, plate, index, options }, range) => stillFrames(frames(), camera, silhouettes, plate, index, options, range),
}

/** The buffers of a result's own typed arrays, moved to the main thread rather than copied. */
function transferable(value: unknown, out = new Set<ArrayBuffer>()): ArrayBuffer[] {
  if (value && typeof value === 'object') {
    if (ArrayBuffer.isView(value)) { if (value.buffer instanceof ArrayBuffer && value.byteLength === value.buffer.byteLength) out.add(value.buffer) }
    else for (const item of Object.values(value)) transferable(item, out)
  }
  return [...out]
}

parentPort!.on('message', async ({ id, task, input, range }: { id: number; task: string; input: unknown; range: [number, number] }) => {
  try {
    const result = await tasks[task](input, range, source!)
    parentPort!.postMessage({ id, result }, transferable(result))
  } catch (error) {
    parentPort!.postMessage({ id, error: error instanceof Error ? error.stack ?? error.message : String(error) })
  }
})
