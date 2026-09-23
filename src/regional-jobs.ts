import { analysisFrame, readFrame, readFrameSnapshot } from './io.ts'
import { renderRegionalReview } from './regional-render.ts'
import {
  analyzeMotionPair, analyzeRegionalTimingFrame,
  type RegionalObservation, type RegionalOptions, type RegionalSupportPair, type RegionalTimingContext,
} from './regions.ts'
import type { AnalysisFrame } from './types.ts'
import type { MotionCell } from './regional-types.ts'

/** Node job boundaries shared by inline and threaded execution; initialize OpenCV first. */
export const regionalJobs = {
  async decode(path: string, width: number) {
    const { frame, sha256 } = await readFrameSnapshot(path)
    return { width: frame.width, height: frame.height, sha256, analysis: analysisFrame(frame, width) }
  },
  motion(a: AnalysisFrame, b: AnalysisFrame, frame: number, options: Omit<RegionalOptions, 'onProgress'> = {}) {
    const dense = analyzeMotionPair(a, b, frame, options)
    let accepted = 0, roundTripSum = 0
    for (let pixel = 0; pixel < dense.flow.valid.length; pixel++) {
      if (dense.flow.valid[pixel]) { accepted++; roundTripSum += dense.flow.roundTrip[pixel] }
    }
    const total = dense.flow.valid.length
    const pair: RegionalSupportPair = {
      frame, grids: dense.grids, flow: { width: dense.flow.width, height: dense.flow.height },
    }
    return { pair, pan: dense.flow.pan, support: {
      accepted, total, coverage: accepted / total, meanRoundTrip: accepted ? roundTripSum / accepted : null,
    } }
  },
  timing(a: AnalysisFrame, b: AnalysisFrame, pair: RegionalSupportPair, observations: RegionalObservation[], context: RegionalTimingContext) {
    return analyzeRegionalTimingFrame(a, b, pair, observations, context)
  },
  async review(path: string, sha256: string, width: number, height: number, cells: MotionCell[],
    observations: Parameters<typeof renderRegionalReview>[4], frame: number, mode?: Parameters<typeof renderRegionalReview>[6]) {
    return renderRegionalReview(await readFrame(path, sha256), width, height, cells, observations, frame, mode)
  },
}

/** The same four jobs are called directly in serial mode and exposed through Osra in workers. */
export type RegionalWorkerApi = typeof regionalJobs
