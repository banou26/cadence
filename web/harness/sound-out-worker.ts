// The sound's feeding in a worker without the picture (sound1): the track of /golden/<file> decoded and fed to the
// output's port as the player feeds it (src/play/sound.ts soundOut); what the output says is passed on to the page.

import type { FromOut } from '../src/play/out.ts'

import { indexOf, urlBytes } from '../src/play/mkv.ts'
import { soundOut } from '../src/play/sound.ts'
import { trackOf } from '../src/play/track.ts'

type Ask = { type: 'open', file: string } | { type: 'port', port: MessagePort } | { type: 'seek', at: number } | { type: 'play' } | { type: 'stop' } | { type: 'stats' }
  /** the worker's own thread taken `ms` (check-sound1: a stall of the player's worker, which feeds the sound) */
  | { type: 'block', ms: number }
const scope = self as unknown as { postMessage: (m: unknown) => void, onmessage: (e: MessageEvent<Ask>) => void }

let bytes: Awaited<ReturnType<typeof urlBytes>> | undefined
let track: ReturnType<typeof trackOf>
let out: ReturnType<typeof soundOut> | undefined
scope.onmessage = async (e) => {
  try {
    const m = e.data
    if (m.type === 'open') {
      bytes = await urlBytes(`/golden/${m.file}`)
      track = trackOf(await indexOf(bytes))!
      scope.postMessage({ type: 'track', rate: track.rate, channels: track.channels, codec: track.codec })
    } else if (m.type === 'port') {
      out = soundOut(track!, (o, n) => bytes!.read(o, n), m.port)
      out.listen((x: FromOut) => { if (x.type !== 'status') scope.postMessage({ type: 'out', m: x }) })
    } else if (m.type === 'seek') out!.seek(m.at)
    else if (m.type === 'play') out!.play()
    else if (m.type === 'stop') out!.stop()
    else if (m.type === 'block') { const t0 = performance.now(); while (performance.now() - t0 < m.ms) { /* the thread taken */ } }
    else scope.postMessage({ type: 'stats', stats: out!.stats() })
  } catch (error) {
    scope.postMessage({ type: 'error', message: String(error) })
  }
}
