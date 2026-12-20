import type { Power } from '../src/device.ts'
import type { CadenceDecision, Diagnostic, Output } from '../src/stream/messages.ts'

import { askTap, tapForget, tapStop } from '../src/stages.ts'
import { session } from '../src/stream/run.ts'

// (pin1, step 0) The stage tap (src/stages.ts) on the worker's own session (src/stream/run.ts), run in this page on a
// fragmented MP4 the test made: started at 0, the clock paused, every fragment given, then the end; what the session
// posts is kept, the pictures let go. `ask`: the diagnostic ask, as tools/stages-shots.ts sends it to the worker before
// the session's first message (null: none, as a viewer's page).

/** What a session posted: the tap's stages and submits, the shots it decided, its last plans, its fallbacks. */
export type Posted = {
  stages: { seq: number, stage: string, hash: string, text: string }[]
  submits: Extract<Diagnostic, { type: 'diagnostic-submit' }>[]
  shots: Extract<Output, { type: 'shot' }>[]
  decisions: CadenceDecision[]
  originals: string[]
  ready?: string
  ms: number
}

export const stagesSession = async (base64: string, shots: number, ask: { on: boolean, power: Power } | null, ms = 240_000,
  decoderUrl?: string, pieces = false): Promise<Posted> => {
  const data = Uint8Array.from(atob(base64), (c) => c.charCodeAt(0)).buffer
  const out: Posted = { stages: [], submits: [], shots: [], decisions: [], originals: [], ms: 0 }
  let wake = () => {}
  const post = (m: Output | Diagnostic) => {
    if (m.type === 'diagnostic-stage') out.stages.push({ seq: m.seq, stage: m.stage, hash: m.hash, text: m.text })
    else if (m.type === 'diagnostic-submit') out.submits.push(m)
    else if (m.type === 'shot') out.shots.push(m)
    else if (m.type === 'plans') out.decisions = m.decisions
    else if (m.type === 'original') out.originals.push(m.reason)
    else if (m.type === 'ready') out.ready = m.decoder
    else if (m.type === 'picture') m.image.close()
    wake()
  }
  tapStop()
  if (ask) askTap({ type: 'diagnostic-stages', ...ask }, post)
  const t0 = performance.now()
  const { handle } = session(post)
  try {
    handle({ type: 'start', init: data, pts: 0, from: 0, decoderUrl })
    handle({ type: 'clock', epoch: 1, time: 0, playing: false, rate: 1, mode: 'auto', revision: 1, ...(pieces && { pieces }) })
    handle({ type: 'fragment', data: data.slice(0) })
    handle({ type: 'end' })
    // every shot decided and, with the tap, every stage posted up to the last shot's decision
    const done = () => out.originals.length > 0 || (out.shots.length >= shots &&
      (!ask?.on || (out.stages.filter((s) => s.stage === 'decision').length >= shots && out.stages.length === Math.max(0, ...out.stages.map((s) => s.seq)))))
    const until = Date.now() + ms
    while (!done()) {
      if (Date.now() > until) throw new Error(`stagesSession: ${out.shots.length} of ${shots} shots and ${out.stages.length} stages in ${ms} ms`)
      await new Promise<void>((resolve) => { wake = resolve; setTimeout(resolve, 250) })
    }
    out.stages.sort((a, b) => a.seq - b.seq)
    return out
  } finally {
    out.ms = performance.now() - t0
    handle({ type: 'give-end', from: 0, to: 0 })
    tapStop()
    // the harness log (CADENCE_TAP=1) goes on, with this session's submits
    if (logging) {
      tapped.push(...out.submits)
      tapSubmits(true)
    }
  }
}

// (pin1) The tap's per-submit log in this page, for every harness entry (tests/rig.ts with CADENCE_TAP=1): each submit
// of the link card and of the evidence kept until taken. The tap makes its stages too, and they are dropped.
const tapped: Extract<Diagnostic, { type: 'diagnostic-submit' }>[] = []
let logging = false
export const tapSubmits = (on: boolean) => {
  logging = on
  if (on) askTap({ type: 'diagnostic-stages', on: true }, (m) => { if (m.type === 'diagnostic-submit') tapped.push(m) })
  else tapStop()
}
export const takeSubmits = () => {
  tapForget()
  return tapped.splice(0)
}
